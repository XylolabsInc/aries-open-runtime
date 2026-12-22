// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Unified `.mxqpack` (`MXQP` v1/v2) multi-core LLM runtime for Mobilint ARIES (MLA100), supporting
//! `Gemma4` (`E2B`, `E4B`, `12B`), `Llama3` (`A.X-3.1-Light`), `Qwen2_5`, `Qwen3`, and `Qwen3_5`
//! (hybrid Gated DeltaNet) across three backends:
//! - `Device`: live `/dev/aries0` silicon with 4-bank LPDDR4X striping, BAR4 write-combining IMEM
//!   uploads, shared input / contiguous output Bank-0 DDR arenas, and multi-core gang dispatch.
//! - `Mock`: in-memory `MockDevice` validating all relocations, DDR bank layout, and DMA paths.
//! - `CpuSim`: standalone host CPU reference simulator of ARIES `@WEG` W2/W4/W8 weights and
//!   `0xFF44` post-MAC requantization stripes for offline debugging (MLA100 silicon execution
//!   uses the `Device` backend; zero compiler crate dependencies).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use aries_ioctl::{
    ARIES_OPEN_OP_WAIT_DONE, AriesDevice, CoreSelection, CqBatchOp, DmaDirection, LockCoreMode,
    MockDevice,
};
use aries_mxq::{
    ARIES_DRAM_BASE, ARIES_MAX_DDR_BANKS, BlobKind, CoreMode, GemmInputLayout, GemmOutputLayout,
    MxqArchive, RelocGroup, TensorDesc,
};
use aries_rt::quant::unpack_f16_to_f32_into;
use aries_rt::{
    AriesRuntime, DdrAllocation, DdrKeepSwitch, PinnedHostBuffer, SimpleTokenizer,
    core_seq_to_imem_addr, core_seq_to_rmi_base, imem_addr_to_core_seq,
};
use serde::{Deserialize, Serialize};

use crate::archive::{
    EntryKind, FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1, FEATURE_HADAMARD_BLOCK_V1,
    FEATURE_W6_PLANES_V1, HostTensorDtype, MxqPackArchive, W6_A16_CODE_MAX, W6_PLANE_FACTOR,
    validate_subgraph_activations,
};
use crate::error::{ExtRuntimeError, Result};
use crate::schema::ArchFamily;

mod dispatch_trace;
pub(crate) mod m1_probe;
pub use dispatch_trace::DispatchPhase;
pub(crate) use dispatch_trace::DispatchTraceFile;
use dispatch_trace::{
    DispatchRecorder, DispatchTrace, SlotDir, SlotTransfer, TraceContext, TracedDispatch,
};

// Select a specialization at the public inference entry point, before any token or dispatch
// loops. The false specialization compiles out the trace checks and context updates.
macro_rules! run_with_dispatch_trace {
    ($runner:ident, $method:ident($($arg:expr),* $(,)?)) => {
        if $runner.io.as_ref().is_some_and(SharedIoArena::dispatch_trace_enabled) {
            $runner.$method::<true>($($arg),*)
        } else {
            $runner.$method::<false>($($arg),*)
        }
    };
}
pub(crate) use run_with_dispatch_trace;

macro_rules! trace_dispatch {
    ($enabled:ident, $arena:ident, $offset:expr, $site:literal, $shard:expr, $rows:expr, |$trace:ident| $body:block) => {{
        if $enabled
            && let Some(trace) = $arena
                .trace
                .as_ref()
                .filter(|trace| trace.sink.is_enabled())
                .cloned()
        {
            // Keep the sink alive independently of the mutable arena borrow for this dispatch.
            let mut $trace = TracedDispatch::new(
                &trace.sink,
                trace.context.at_offset($offset),
                $site,
                $shard,
                $rows,
            );
            $body
        } else {
            let mut $trace = ();
            $body
        }
    }};
}

// Interleave Cluster 0 (1..=4) and Cluster 1 (6..=9) local cores to spread memory/NoC traffic.
const LOCAL_CORES: [usize; 8] = [1, 6, 2, 7, 3, 8, 4, 9];
pub(crate) const BANK_STRIDE: u64 = 0x1_0000_0000; // 4 GiB per LPDDR4X bank
const ARIES_TILE_OC: usize = 64;
const ARIES_TILE_IC: usize = 64;
const ARIES_POST_MAC_SHIFT_OFFSET: i32 = 23;
const ARIES_POST_MAC_HW_Q7_OFFSET: i32 = 7;
/// Hardware 16-bit activation (`PL_HL_S8S8`) bounds (`V = 256*hi_s8 + lo_s8`).
const ARIES_A16_MIN: i32 = -32_768;
const ARIES_A16_MAX: i32 = 32_639;
/// Signed 30-bit saturating MAC accumulator bounds (`[-2^29, 2^29 - 1]`).
const ARIES_ACC_I30_MIN: i64 = -(1i64 << 29);
const ARIES_ACC_I30_MAX: i64 = (1i64 << 29) - 1;
/// Conservative Cauchy-Schwarz guard (`< 2^29 = 536,870,912`) preventing `i30` saturation.
const ARIES_ACC_I30_GUARD_MAX: f32 = 500_000_000.0;
/// Silicon-verified O16 `byte[496]` shift offset (`exp = byte[496] + nib - 15`).
const ARIES_O16_SHIFT_DELTA: i32 = 8;
const DMA_INIT_CHUNK_BYTES: usize = 32 * 1024 * 1024;
/// Required I/O region alignment and separation for shared Bank-0 buffers (matches compiler
/// Single MXQv7 4 KiB-aligned kind 1/2 I/O regions).
const SHARED_IO_PAGE_ALIGN: usize = 4096;
/// Per-core BAR4 IMEM window size (`0x1_xx80_0000` .. `0x1_xxc0_0000`, 4 MiB before RMI).
const ARIES_IMEM_WINDOW_BYTES: usize = 4 * 1024 * 1024;

/// Compile-time runtime package version and git commit recorded in runner logs and reports.
pub fn runtime_build_info() -> (&'static str, &'static str) {
    (env!("CARGO_PKG_VERSION"), env!("ARIES_RUNTIME_GIT_SHA"))
}

/// Format compiler version and embedded build components from an `.mxq` header and optional
/// `.mxqpack` manifest `xylo_arch.extra` metadata.
pub(crate) fn extract_pack_compiler_info(
    reader: &MxqPackArchive,
    first_mxq_header: Option<&aries_mxq::MxqHeader>,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(arch) = reader.xylo_ext().xylo_arch.as_ref() {
        for key in ["compiler_version", "compiler_commit", "compiler"] {
            if let Some(val) = arch.extra.get(key) {
                let s = val
                    .as_str()
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| val.to_string());
                if !s.is_empty() {
                    parts.push(format!("{key}={s}"));
                }
            }
        }
    }
    if let Some(hdr) = first_mxq_header {
        let ver = hdr.compiler_version_string();
        let comps: Vec<String> = hdr
            .components
            .iter()
            .map(|c| format!("{}@{}", c.name, c.git_rev))
            .collect();
        if comps.is_empty() {
            parts.push(format!("mxqv{} compiler={ver}", hdr.format_version));
        } else {
            parts.push(format!(
                "mxqv{} compiler={ver} ({})",
                hdr.format_version,
                comps.join(",")
            ));
        }
    }
    if parts.is_empty() {
        "unknown".to_string()
    } else {
        parts.join("; ")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackBackend {
    Device(PathBuf),
    Mock,
    /// Host CPU reference simulator matching live MLA100 silicon arithmetic.
    ///
    /// Host-side activations (`expf`, `tanhf`), Gated DeltaNet `softplus` (`lnf`), Gemma 4 audio
    /// query scaling, and shared attention softmax normalizers (`exp`) use deterministic portable
    /// IEEE-754 binary64 arithmetic (`portable_math`) with fixed summation order rather than
    /// platform `libm`. Tested Llama 3, Qwen2.5/3/3.5, and Gemma 4 fixtures produce identical
    /// logits at 0 ULP across Linux x86-64 and macOS arm64.
    CpuSim,
}

#[derive(Debug, Clone)]
pub struct PackLlmOptions {
    pub backend: PackBackend,
    pub num_banks: usize,
    pub timeout_ms: u32,
    pub use_mmap_imem: bool,
    pub shared_io: bool,
    pub max_seq_len: usize,
    pub verbose: bool,
    /// Batched prefill: run one prompt chunk's host work while the NPU executes the next chunk's
    /// projection (two chunks in flight). On by default; logits are bit-identical to the
    /// sequential path either way.
    pub prefill_overlap: bool,
    /// With `prefill_overlap`: how many NPU phases the earlier chunk runs ahead of the later one,
    /// which selects which host phase overlaps which projection (results are identical). `None`
    /// uses the model default: 1 for Qwen/Llama packs, 0 for Gemma 4.
    pub prefill_overlap_lag: Option<usize>,
    /// Add the per-phase dispatch host-time breakdown to generation reports.
    pub dispatch_stats: bool,
    /// Queue per-dispatch JSONL timing records for a background writer on Device and Mock runs.
    pub dispatch_trace: Option<PathBuf>,
    /// `Mock` backend only: simulated execution time of every NPU dispatch in microseconds
    /// (`0` = dispatches complete instantly). Used to measure host/NPU overlap off-device.
    pub mock_exec_us: u32,
    /// Keep a bf16 copy of the host KV cache ([`FlatKvCache::new_compact`]) and read it in the
    /// greedy decode step of generated tokens, which then moves half the KV bytes. Prompt
    /// processing reads the `f32` cache on every path, so prompt logits do not change; logits of
    /// generated tokens change slightly. The copy adds half the `f32` cache's host memory. Off by
    /// default.
    pub kv_compact: bool,
    /// I/O slots for batched prefill (`1` or `2`). `2` asks for a second arena slot and a second
    /// copy of the streams of every eligible single-shard prefill projection, so the two
    /// overlapped prompt chunks each move their activations through their own slot. A
    /// projection is eligible only when none of its variants starts through an IMEM bootstrap
    /// handoff; no current Global8 pack has one, so `2` runs as `1` and logs why.
    pub prefill_slots: usize,
    /// With two slots: leave each phase's last output in its slot and read it while the other
    /// chunk's dispatch runs. Off by default: on an MLA100 such reads run at half speed and
    /// cancel the gain, so every output is read right after its own dispatch.
    pub prefill_slot_defer: bool,
}

impl Default for PackLlmOptions {
    fn default() -> Self {
        Self {
            backend: PackBackend::Device(PathBuf::from("/dev/aries0")),
            num_banks: 4,
            timeout_ms: 5_000,
            use_mmap_imem: true,
            shared_io: true,
            max_seq_len: 2048,
            verbose: false,
            prefill_overlap: true,
            prefill_overlap_lag: None,
            dispatch_stats: false,
            dispatch_trace: None,
            mock_exec_us: 0,
            kv_compact: false,
            prefill_slots: 1,
            prefill_slot_defer: false,
        }
    }
}

impl PackLlmOptions {
    pub(crate) fn create_dispatch_trace_file(&self) -> Result<Option<DispatchTraceFile>> {
        if matches!(self.backend, PackBackend::CpuSim) {
            return Ok(None);
        }
        Ok(self
            .dispatch_trace
            .as_deref()
            .map(DispatchTraceFile::create)
            .transpose()?)
    }
}

#[cfg(test)]
thread_local! {
    /// Device that `open_mock_device` returns instead of a new `MockDevice` (tests only).
    pub(crate) static TEST_MOCK_DEVICE: std::cell::RefCell<Option<Arc<dyn AriesDevice>>> =
        const { std::cell::RefCell::new(None) };
    /// Pause added to the IMEM write preparation of a staged launch (tests only).
    pub(crate) static TEST_IMEM_PREP_PAUSE: std::cell::Cell<std::time::Duration> =
        const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

/// Create the `Mock` backend device, applying the optional simulated dispatch time.
pub(crate) fn open_mock_device(opts: &PackLlmOptions) -> Arc<dyn AriesDevice> {
    #[cfg(test)]
    if let Some(dev) = TEST_MOCK_DEVICE.with(|d| d.borrow().clone()) {
        return dev;
    }
    let mock = MockDevice::new();
    if opts.mock_exec_us > 0 {
        mock.set_exec_model(
            std::time::Duration::from_micros(u64::from(opts.mock_exec_us)),
            true,
        );
    }
    Arc::new(mock)
}

/// Host time spent around NPU dispatches in one phase of a generation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DispatchPhaseReport {
    /// NPU dispatches issued.
    pub dispatches: u64,
    /// Input quantization and device-layout packing.
    pub quant_ms: f64,
    /// Input/output DMA transfers and IMEM bootstrap uploads (`dma_in_ms + imem_ms + dma_out_ms`).
    pub io_ms: f64,
    /// Output dequantization (and on-host argmax over raw outputs).
    pub dequant_ms: f64,
    /// Part of `io_ms`: input DMA writes (including the copy of staged rows into the pinned
    /// buffer). `None` in reports written before the split existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dma_in_ms: Option<f64>,
    /// Part of `io_ms`: IMEM bootstrap uploads and their preparation. `None` in reports written
    /// before the split existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imem_ms: Option<f64>,
    /// Part of `io_ms`: output DMA reads (including the copy of staged outputs out of the arena).
    /// `None` in reports written before the split existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dma_out_ms: Option<f64>,
    /// Host work between batched-prefill NPU phases, by the NPU phase it follows (Qwen/Llama:
    /// after qkv = attention, after o = residual and norm, after gate/up = activation, after
    /// down = residual and the next layer's norm). Dequantization and staging are not included
    /// (`dequant_ms`, `quant_ms`). `None` when the runner does not split it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_phase_ms: Option<[f64; 4]>,
}

/// Per-phase dispatch host-time breakdown of a generation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DispatchReport {
    pub prefill: DispatchPhaseReport,
    pub decode: DispatchPhaseReport,
}

/// Running totals of host time spent around NPU dispatches (see [`DispatchReport`]).
#[derive(Default)]
pub(crate) struct DispatchCounters {
    dispatches: std::sync::atomic::AtomicU64,
    quant_ns: std::sync::atomic::AtomicU64,
    dma_in_ns: std::sync::atomic::AtomicU64,
    imem_ns: std::sync::atomic::AtomicU64,
    dma_out_ns: std::sync::atomic::AtomicU64,
    dequant_ns: std::sync::atomic::AtomicU64,
    host_phase_ns: [std::sync::atomic::AtomicU64; 4],
}

/// Snapshot of [`DispatchCounters`].
#[derive(Clone, Copy, Default)]
pub(crate) struct DispatchTotals {
    dispatches: u64,
    quant_ns: u64,
    dma_in_ns: u64,
    imem_ns: u64,
    dma_out_ns: u64,
    dequant_ns: u64,
    host_phase_ns: [u64; 4],
}

impl DispatchCounters {
    fn add(counter: &std::sync::atomic::AtomicU64, ns: u64) {
        counter.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    }

    fn since(t0: Instant) -> u64 {
        u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    /// Charge `t0..now` to `counter` and return `now`, so back-to-back intervals share their
    /// boundary and no time between them goes uncounted.
    fn charge(counter: &std::sync::atomic::AtomicU64, t0: Instant) -> Instant {
        let now = Instant::now();
        let ns = u64::try_from(now.saturating_duration_since(t0).as_nanos()).unwrap_or(u64::MAX);
        Self::add(counter, ns);
        now
    }

    pub(crate) fn dispatch(&self) {
        Self::add(&self.dispatches, 1);
    }

    pub(crate) fn quant(&self, ns: u64) {
        Self::add(&self.quant_ns, ns);
    }

    pub(crate) fn dma_in_since(&self, t0: Instant) -> Instant {
        Self::charge(&self.dma_in_ns, t0)
    }

    pub(crate) fn imem_since(&self, t0: Instant) -> Instant {
        Self::charge(&self.imem_ns, t0)
    }

    pub(crate) fn dma_out_since(&self, t0: Instant) -> Instant {
        Self::charge(&self.dma_out_ns, t0)
    }

    pub(crate) fn quant_since(&self, t0: Instant) {
        Self::add(&self.quant_ns, Self::since(t0));
    }

    pub(crate) fn dequant_since(&self, t0: Instant) {
        Self::add(&self.dequant_ns, Self::since(t0));
    }

    /// Charge host work since `t0` to batched-prefill host phase `kind` (`0..4`).
    pub(crate) fn host_phase_since(&self, kind: usize, t0: Instant) {
        if let Some(c) = self.host_phase_ns.get(kind) {
            Self::add(c, Self::since(t0));
        }
    }

    pub(crate) fn totals(&self) -> DispatchTotals {
        let get = |c: &std::sync::atomic::AtomicU64| c.load(std::sync::atomic::Ordering::Relaxed);
        DispatchTotals {
            dispatches: get(&self.dispatches),
            quant_ns: get(&self.quant_ns),
            dma_in_ns: get(&self.dma_in_ns),
            imem_ns: get(&self.imem_ns),
            dma_out_ns: get(&self.dma_out_ns),
            dequant_ns: get(&self.dequant_ns),
            host_phase_ns: std::array::from_fn(|i| get(&self.host_phase_ns[i])),
        }
    }
}

impl DispatchTotals {
    /// Phase report for the interval from `earlier` to `self`.
    pub(crate) fn since(self, earlier: Self) -> DispatchPhaseReport {
        let ms = |a: u64, b: u64| a.saturating_sub(b) as f64 / 1e6;
        let dma_in_ms = ms(self.dma_in_ns, earlier.dma_in_ns);
        let imem_ms = ms(self.imem_ns, earlier.imem_ns);
        let dma_out_ms = ms(self.dma_out_ns, earlier.dma_out_ns);
        let host_phase_ms: [f64; 4] =
            std::array::from_fn(|i| ms(self.host_phase_ns[i], earlier.host_phase_ns[i]));
        DispatchPhaseReport {
            dispatches: self.dispatches.saturating_sub(earlier.dispatches),
            quant_ms: ms(self.quant_ns, earlier.quant_ns),
            io_ms: dma_in_ms + imem_ms + dma_out_ms,
            dequant_ms: ms(self.dequant_ns, earlier.dequant_ns),
            dma_in_ms: Some(dma_in_ms),
            imem_ms: Some(imem_ms),
            dma_out_ms: Some(dma_out_ms),
            host_phase_ms: host_phase_ms
                .iter()
                .any(|&v| v > 0.0)
                .then_some(host_phase_ms),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackGenReport {
    pub model_name: String,
    pub arch_family: String,
    pub backend: String,
    pub runtime_version: String,
    pub runtime_commit: String,
    pub pack_compiler: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub generated_ids: Vec<u32>,
    pub generated_text: String,
    pub load_ms: f64,
    pub prefill_ms: f64,
    #[serde(default)]
    pub prefill_npu_ms: f64,
    #[serde(default)]
    pub prefill_host_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub host_ms_per_tok: f64,
    pub npu_ms_per_tok: f64,
    pub ddr_allocated_mib: f64,
    pub last_logits_top5: Vec<(usize, f32)>,
    /// Host time around NPU dispatches during prefill and decode, reported only with
    /// `PackLlmOptions::dispatch_stats` (zero on `CpuSim`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispatch: Option<DispatchReport>,
}

// ============================================================================
// Standalone ARIES @WEG / @PRM Host CPU Reference Simulator
// ============================================================================

#[derive(Clone, Copy)]
struct PostMacParam {
    bias_i24: i32,
    mult_pos: u16,
    mult_neg: u16,
    shift_lo: u8,
    shift_hi: u8,
    base_shift_hw: u8,
}

fn decode_post_mac_params(bytes: &[u8], oc: usize) -> Vec<PostMacParam> {
    let mut out = Vec::with_capacity(oc);
    let blocks = oc.div_ceil(ARIES_TILE_OC);
    for blk in 0..blocks {
        let base = blk * 512;
        if base + 512 > bytes.len() {
            break;
        }
        let base_shift_hw = bytes[base + 496];
        for lane in 0..ARIES_TILE_OC {
            let c = blk * ARIES_TILE_OC + lane;
            if c >= oc {
                break;
            }
            let b0 = i32::from(bytes[base + lane]);
            let b1 = i32::from(bytes[base + 64 + lane]);
            let b2 = i32::from(bytes[base + 128 + lane] as i8);
            let bias_i24 = b0 | (b1 << 8) | (b2 << 16);
            let mult_pos =
                u16::from(bytes[base + 192 + lane]) | (u16::from(bytes[base + 256 + lane]) << 8);
            let mult_neg =
                u16::from(bytes[base + 320 + lane]) | (u16::from(bytes[base + 384 + lane]) << 8);
            let nib_byte = bytes[base + 448 + lane / 2];
            let shift_lo = if lane % 2 == 0 {
                nib_byte & 0x0f
            } else {
                (nib_byte >> 4) & 0x0f
            };
            out.push(PostMacParam {
                bias_i24,
                mult_pos,
                mult_neg,
                shift_lo,
                shift_hi: shift_lo,
                base_shift_hw,
            });
        }
    }
    out
}

#[inline]
fn encode_a16_s8s8_lane(v: i32) -> (i8, i8) {
    let vc = v.clamp(ARIES_A16_MIN, ARIES_A16_MAX);
    let hi = ((vc + 128) >> 8) as i8;
    let lo = (vc - 256 * i32::from(hi)) as i8;
    (hi, lo)
}

#[inline]
fn decode_a16_s8s8_lane(hi: i8, lo: i8) -> i32 {
    256 * i32::from(hi) + i32::from(lo)
}

/// Round `n / d` (`d > 0`) with ties toward positive infinity and clamp to signed 8-bit
/// `[-128, +127]`, matching live MLA100 O8 post-MAC silicon (`g2_01..g2_04`, `g2_13`) and
/// `mxcc-sim` (`AriesVm`). Note: differs from legacy magnitude-first rounding only on exact
/// negative half-integer ties (e.g. `-1 / 2 -> 0` instead of `-1`).
#[inline]
fn rounded_i8(n: i128, d: i128) -> i8 {
    debug_assert!(d > 0);
    let q = n.div_euclid(d) + i128::from(n.rem_euclid(d) >= d - (d >> 1));
    q.clamp(-128, 127) as i8
}

#[inline]
fn requant_fixed(acc: i64, p: PostMacParam) -> i8 {
    let (mult, shift) = if acc < 0 {
        (p.mult_neg, p.shift_hi)
    } else {
        (p.mult_pos, p.shift_lo)
    };
    let eff_base = i32::from(p.base_shift_hw) - ARIES_POST_MAC_SHIFT_OFFSET;
    let bits = 16 + eff_base + i32::from(shift);
    let n = i128::from(acc) * i128::from(mult);
    if bits > 0 {
        rounded_i8(n, 1i128 << bits)
    } else {
        // The hardware shifts right only: a lane exponent below 0 applies no scale.
        n.clamp(-128, 127) as i8
    }
}

#[inline]
fn requant_fixed_o16(acc: i64, p: PostMacParam) -> i32 {
    let (mult, shift) = if acc < 0 {
        (p.mult_neg, p.shift_hi)
    } else {
        (p.mult_pos, p.shift_lo)
    };
    let bits = i32::from(p.base_shift_hw) + i32::from(shift)
        - (ARIES_POST_MAC_HW_Q7_OFFSET + ARIES_O16_SHIFT_DELTA);
    if bits >= 127 {
        return 0;
    }
    let n = i128::from(acc) * i128::from(mult);
    let q = if bits > 0 {
        // O16 adds half before the arithmetic shift, so ties round toward positive infinity.
        (n + (1i128 << (bits - 1))) >> bits
    } else {
        // The hardware shifts right only: a lane exponent below 0 applies no scale.
        n
    };
    q.clamp(i128::from(ARIES_A16_MIN), i128::from(ARIES_A16_MAX)) as i32
}

/// Select the highest-parallelism core mode declared by an `.mxq` archive (`Global8` > `Global4` > `Single`).
fn select_pack_exec_mode(archive: &MxqArchive) -> CoreMode {
    let modes = archive.supported_modes();
    if modes.contains(&CoreMode::Global8) {
        CoreMode::Global8
    } else if modes.contains(&CoreMode::Global4) {
        CoreMode::Global4
    } else {
        CoreMode::Single
    }
}

/// Gather packed `@WEG` bytes for `mode`, borrowing directly for single-blob containers and
/// concatenating multi-bank striped `Global4`/`Global8` weight blobs in ascending bank-address order.
fn collect_weight_bytes_for_mode<'a>(
    archive: &'a MxqArchive,
    mode: CoreMode,
) -> Result<Cow<'a, [u8]>> {
    let bundle = archive
        .bundles
        .first()
        .ok_or_else(|| ExtRuntimeError::Validation("empty MXQ bundle".into()))?;
    let mut matched: Vec<(u64, &_)> = bundle
        .static_blobs
        .iter()
        .filter(|b| b.kind == BlobKind::Weights)
        .filter_map(|b| b.addr_for_mode(mode).map(|addr| (addr, b)))
        .collect();
    if matched.is_empty() {
        matched = bundle
            .static_blobs
            .iter()
            .filter(|b| b.kind == BlobKind::Weights)
            .map(|b| (b.locations.first().map_or(0, |l| l.npu_addr), b))
            .collect();
    }
    if matched.is_empty() {
        return Err(ExtRuntimeError::Validation(
            "MXQ missing Weight blob".into(),
        ));
    }
    if matched.len() == 1 {
        return Ok(Cow::Borrowed(archive.blob_bytes(matched[0].1)));
    }
    matched.sort_by_key(|&(addr, _)| addr);
    let total: usize = matched.iter().map(|(_, b)| b.data_len).sum();
    let mut merged = Vec::with_capacity(total);
    for (_, blob) in matched {
        merged.extend_from_slice(archive.blob_bytes(blob));
    }
    Ok(Cow::Owned(merged))
}

/// Compute `max_o ||W_q[o, :]||_2` directly from packed `@WEG` blob(s) in one sequential pass
/// (row L2 norm is invariant under IC tile bank interleaving; padding channels are zero).
fn max_weight_row_l2_from_archive(
    archive: &MxqArchive,
    mode: CoreMode,
    oc: usize,
    ic: usize,
    w6: bool,
) -> Result<f32> {
    let weg = collect_weight_bytes_for_mode(archive, mode)?;
    if w6 {
        let (h, l) = unpack_aries_w6_planes(&weg, oc, ic)?;
        return Ok(w6_guard_row_l2(&h, &l, oc, ic));
    }
    let oc_blocks = oc.div_ceil(ARIES_TILE_OC);
    let ic_blocks = ic.div_ceil(ARIES_TILE_IC);
    let unit = checked_dimension(
        oc_blocks
            .checked_mul(ic_blocks)
            .and_then(|n| n.checked_mul(512)),
        "@WEG tile size",
    )?;
    if unit == 0 || !weg.len().is_multiple_of(unit) {
        return Err(ExtRuntimeError::Validation(format!(
            "unexpected @WEG size {} for oc={oc}, ic={ic}",
            weg.len()
        )));
    }
    let bits = weg.len() / unit;
    let mut row_sq = vec![0u64; oc];
    match bits {
        8 => {
            let tile_bytes = ARIES_TILE_IC * ARIES_TILE_OC;
            for ob in 0..oc_blocks {
                let oc_base = ob * ARIES_TILE_OC;
                let oc_lim = ARIES_TILE_OC.min(oc - oc_base);
                for ib in 0..ic_blocks {
                    let tile = &weg[(ob * ic_blocks + ib) * tile_bytes..][..tile_bytes];
                    for ii in 0..ARIES_TILE_IC {
                        let row = &tile[ii * ARIES_TILE_OC..][..oc_lim];
                        for (oi, &b) in row.iter().enumerate() {
                            let w = i64::from(b as i8);
                            row_sq[oc_base + oi] += (w * w) as u64;
                        }
                    }
                }
            }
        }
        4 => {
            let tile_bytes = ARIES_TILE_IC * 32;
            for ob in 0..oc_blocks {
                let oc_base = ob * ARIES_TILE_OC;
                let oc_lim = ARIES_TILE_OC.min(oc - oc_base);
                for ib in 0..ic_blocks {
                    let tile = &weg[(ob * ic_blocks + ib) * tile_bytes..][..tile_bytes];
                    for ii in 0..ARIES_TILE_IC {
                        let row32 = &tile[ii * 32..][..32];
                        for (c, &b) in row32.iter().enumerate() {
                            let o0 = 2 * c;
                            if o0 < oc_lim {
                                let lo = i64::from(((b & 0x0f) << 4) as i8 >> 4);
                                row_sq[oc_base + o0] += (lo * lo) as u64;
                            }
                            let o1 = o0 + 1;
                            if o1 < oc_lim {
                                let hi = i64::from((b & 0xf0) as i8 >> 4);
                                row_sq[oc_base + o1] += (hi * hi) as u64;
                            }
                        }
                    }
                }
            }
        }
        2 => {
            let tile_bytes = ARIES_TILE_IC * 16;
            for ob in 0..oc_blocks {
                let oc_base = ob * ARIES_TILE_OC;
                let oc_lim = ARIES_TILE_OC.min(oc - oc_base);
                for ib in 0..ic_blocks {
                    let tile = &weg[(ob * ic_blocks + ib) * tile_bytes..][..tile_bytes];
                    for ii in 0..ARIES_TILE_IC {
                        let row16 = &tile[ii * 16..][..16];
                        for (c, &b) in row16.iter().enumerate() {
                            for k in 0..4 {
                                let oi = 4 * c + k;
                                if oi < oc_lim {
                                    let q = i64::from((((b >> (2 * k)) & 0x03) << 6) as i8 >> 6);
                                    row_sq[oc_base + oi] += (q * q) as u64;
                                }
                            }
                        }
                    }
                }
            }
        }
        other => {
            return Err(ExtRuntimeError::Validation(format!(
                "unsupported ARIES weight bits={other}"
            )));
        }
    }
    let max_sq = row_sq.into_iter().max().unwrap_or(0);
    Ok((max_sq as f64).sqrt() as f32)
}

fn unpack_aries_i8_fc(packed: &[u8], oc: usize, ic: usize, bank_interleave: bool) -> Vec<i8> {
    let oc_blocks = oc.div_ceil(ARIES_TILE_OC);
    let ic_blocks = ic.div_ceil(ARIES_TILE_IC);
    let use_interleave = bank_interleave && ic_blocks >= 2;
    let mut out = vec![0i8; oc * ic];
    for ob in 0..oc_blocks {
        for ib in 0..ic_blocks {
            let dst_ib = if use_interleave {
                let super_tile = ib / 32;
                let base_blk = super_tile * 32;
                let tile_len = (ic_blocks - base_blk).min(32);
                let half = tile_len.div_ceil(2);
                let within = ib - base_blk;
                let mapped = if within % 2 == 0 {
                    within / 2
                } else {
                    half + (within / 2)
                };
                base_blk + mapped
            } else {
                ib
            };
            let tile_base = (ob * ic_blocks + dst_ib) * (ARIES_TILE_IC * ARIES_TILE_OC);
            for ii in 0..ARIES_TILE_IC {
                let ic_idx = ib * ARIES_TILE_IC + ii;
                if ic_idx >= ic {
                    continue;
                }
                let row_off = tile_base + ii * ARIES_TILE_OC;
                for oi in 0..ARIES_TILE_OC {
                    let oc_idx = ob * ARIES_TILE_OC + oi;
                    if oc_idx < oc {
                        out[oc_idx * ic + ic_idx] = packed[row_off + oi] as i8;
                    }
                }
            }
        }
    }
    out
}

fn unpack_aries_w4_fc(packed: &[u8], oc: usize, ic: usize, bank_interleave: bool) -> Vec<i8> {
    let mut i8_tiled = vec![0u8; packed.len() * 2];
    for (row_idx, row32) in packed.as_chunks::<32>().0.iter().enumerate() {
        let base = row_idx * 64;
        for c in 0..32 {
            let b = row32[c];
            let lo = ((b & 0x0f) << 4) as i8 >> 4;
            let hi = (b & 0xf0) as i8 >> 4;
            i8_tiled[base + 2 * c] = lo as u8;
            i8_tiled[base + 2 * c + 1] = hi as u8;
        }
    }
    unpack_aries_i8_fc(&i8_tiled, oc, ic, bank_interleave)
}

fn unpack_aries_w2_fc(packed: &[u8], oc: usize, ic: usize, bank_interleave: bool) -> Vec<i8> {
    let mut i8_tiled = vec![0u8; packed.len() * 4];
    for (row_idx, row16) in packed.as_chunks::<16>().0.iter().enumerate() {
        let base = row_idx * 64;
        for c in 0..16 {
            let b = row16[c];
            for k in 0..4 {
                let bits = (b >> (2 * k)) & 0x03;
                let signed = ((bits << 6) as i8) >> 6;
                i8_tiled[base + 4 * c + k] = signed as u8;
            }
        }
    }
    unpack_aries_i8_fc(&i8_tiled, oc, ic, bank_interleave)
}

/// Split a W6 `@WEG` blob into its two planes' packed layouts. Per 64-output block the blob
/// holds the W4 plane of the K-wide block (`K/64 * 2048` B, packed and bank-interleaved like a
/// W4 projection) immediately followed by its W2 plane (`K/64 * 1024` B).
fn split_w6_weg(weg: &[u8], oc: usize, ic: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    let oc_blocks = oc.div_ceil(ARIES_TILE_OC);
    let ic_blocks = ic.div_ceil(ARIES_TILE_IC);
    let (hb, lb) = (ic_blocks * 2048, ic_blocks * 1024);
    let expected = oc_blocks.checked_mul(hb + lb);
    if expected != Some(weg.len()) {
        return Err(ExtRuntimeError::Validation(format!(
            "unexpected W6 @WEG size {} for oc={oc}, ic={ic} (expected {expected:?})",
            weg.len()
        )));
    }
    let mut hp = Vec::with_capacity(oc_blocks * hb);
    let mut lp = Vec::with_capacity(oc_blocks * lb);
    for blk in weg.chunks_exact(hb + lb) {
        hp.extend_from_slice(&blk[..hb]);
        lp.extend_from_slice(&blk[hb..]);
    }
    Ok((hp, lp))
}

/// Decode a W6 `@WEG` blob into its row-major `[oc, ic]` W4 plane `h` and W2 plane `l`
/// (codes `c = 4h + l`).
fn unpack_aries_w6_planes(weg: &[u8], oc: usize, ic: usize) -> Result<(Vec<i8>, Vec<i8>)> {
    let (hp, lp) = split_w6_weg(weg, oc, ic)?;
    let bank_interleave = ic.div_ceil(ARIES_TILE_IC) * ARIES_TILE_IC >= 128;
    Ok((
        unpack_aries_w4_fc(&hp, oc, ic, bank_interleave),
        unpack_aries_w2_fc(&lp, oc, ic, bank_interleave),
    ))
}

/// `i30` guard norm of a W6 projection: `max_o sqrt(sum_k max(c^2, 16 h^2))` with `c = 4h + l`.
/// With `||q||_2` times this under the guard, every partial sum the MAC forms over
/// `[H | L] . [4q ; q]` stays inside `i30`: any subset of the W4-plane terms `4 h_k q_k`, and
/// the whole W4 plane plus any subset of the W2-plane terms (Cauchy-Schwarz).
fn w6_guard_row_l2(h: &[i8], l: &[i8], oc: usize, ic: usize) -> f32 {
    let mut max_sq = 0u64;
    for (hr, lr) in h.chunks_exact(ic).zip(l.chunks_exact(ic)).take(oc) {
        let mut sq = 0u64;
        for (&hv, &lv) in hr.iter().zip(lr) {
            let h4 = i64::from(W6_PLANE_FACTOR) * i64::from(hv);
            let c = h4 + i64::from(lv);
            sq += (c * c).max(h4 * h4) as u64;
        }
        max_sq = max_sq.max(sq);
    }
    (max_sq as f64).sqrt() as f32
}

struct CpuSimLinear {
    w_q: Vec<i8>,
    params: Vec<PostMacParam>,
    oc: usize,
    ic: usize,
    out_is_16: bool,
}

impl CpuSimLinear {
    /// Decode the subgraph's `@WEG` and `@PRM`. A W6 subgraph (`w6`, from its
    /// `w6_planes_v1` record) keeps rows `[h | l]` of `2 * ic` codes, matching the
    /// `[4q ; q]` input the MAC sees, in the same order.
    fn from_archive(
        archive: &MxqArchive,
        mode: CoreMode,
        oc: usize,
        ic: usize,
        out_is_16: bool,
        w6: bool,
    ) -> Result<Self> {
        let bundle = archive
            .bundles
            .first()
            .ok_or_else(|| ExtRuntimeError::Validation("empty MXQ bundle".into()))?;
        let weg = collect_weight_bytes_for_mode(archive, mode)?;
        let prm_blob = bundle
            .static_blobs
            .iter()
            .find(|b| b.kind == BlobKind::Descriptor && b.addr_for_mode(mode).is_some())
            .or_else(|| {
                bundle
                    .static_blobs
                    .iter()
                    .find(|b| b.kind == BlobKind::Descriptor)
            })
            .ok_or_else(|| ExtRuntimeError::Validation("MXQ missing Param blob".into()))?;
        let prm = archive.blob_bytes(prm_blob);

        let oc_blocks = oc.div_ceil(ARIES_TILE_OC);
        let ic_blocks = ic.div_ceil(ARIES_TILE_IC);
        let unit = checked_dimension(
            oc_blocks
                .checked_mul(ic_blocks)
                .and_then(|n| n.checked_mul(512)),
            "@WEG tile size",
        )?;
        if unit == 0 || !weg.len().is_multiple_of(unit) {
            return Err(ExtRuntimeError::Validation(format!(
                "unexpected @WEG size {} for oc={oc}, ic={ic}",
                weg.len()
            )));
        }
        let bits = weg.len() / unit;
        let bank_interleave = ic_blocks * ARIES_TILE_IC >= 128;
        let (w_q, row_ic) = match bits {
            6 if w6 => {
                let (h, l) = unpack_aries_w6_planes(&weg, oc, ic)?;
                let mut rows = Vec::with_capacity(2 * oc * ic);
                for (hr, lr) in h.chunks_exact(ic).zip(l.chunks_exact(ic)) {
                    rows.extend_from_slice(hr);
                    rows.extend_from_slice(lr);
                }
                (rows, 2 * ic)
            }
            _ if w6 => {
                return Err(ExtRuntimeError::Validation(format!(
                    "W6-plane subgraph has a {bits}-bit sized @WEG ({} B for oc={oc}, ic={ic})",
                    weg.len()
                )));
            }
            8 => (unpack_aries_i8_fc(&weg, oc, ic, bank_interleave), ic),
            4 => (unpack_aries_w4_fc(&weg, oc, ic, bank_interleave), ic),
            2 => (unpack_aries_w2_fc(&weg, oc, ic, bank_interleave), ic),
            other => {
                return Err(ExtRuntimeError::Validation(format!(
                    "unsupported ARIES weight bits={other}"
                )));
            }
        };
        if prm.len() / 512 < oc_blocks {
            return Err(ExtRuntimeError::Validation(format!(
                "@PRM length {} is too small for {oc} output channels",
                prm.len(),
            )));
        }
        let params = decode_post_mac_params(prm, oc);
        if params.iter().any(|p| {
            let eff_shift = if out_is_16 {
                i32::from(p.base_shift_hw) + i32::from(p.shift_lo)
                    - (ARIES_POST_MAC_HW_Q7_OFFSET + ARIES_O16_SHIFT_DELTA)
            } else {
                16 + i32::from(p.base_shift_hw) - ARIES_POST_MAC_SHIFT_OFFSET
                    + i32::from(p.shift_lo)
            };
            eff_shift >= 127
        }) {
            return Err(ExtRuntimeError::Validation(
                "@PRM shift out of range".into(),
            ));
        }
        Ok(Self {
            w_q,
            params,
            oc,
            ic: row_ic,
            out_is_16,
        })
    }

    fn run_i8_into(&self, x_q: &[i8], out_scales: &[f32], inv_ratio: f32, dst: &mut [f32]) {
        let per_ch = out_scales.len() >= self.oc;
        let fallback = out_scales.first().copied().unwrap_or(1.0);
        let ic = self.ic;
        let oc = self.oc;
        let out_is_16 = self.out_is_16;
        let w_q = &self.w_q;
        let params = &self.params;

        // Multithread across rows when matrix is large enough (>= 512K MACs)
        let n_threads = if oc * ic >= 524_288 && !CPU_SIM_SERIAL.with(std::cell::Cell::get) {
            std::thread::available_parallelism()
                .map(|n| n.get().min(10))
                .unwrap_or(1)
        } else {
            1
        };
        // Read once here: the worker threads below do not see this thread's setting.
        let device_order = CPU_SIM_DEVICE_ORDER.with(std::cell::Cell::get);
        if n_threads <= 1 {
            for o in 0..oc {
                let w_row = &w_q[o * ic..(o + 1) * ic];
                let mut acc = i64::from(params[o].bias_i24);
                for k in 0..ic {
                    acc += i64::from(x_q[k]) * i64::from(w_row[k]);
                }
                let os = if per_ch { out_scales[o] } else { fallback };
                dst[o] = if out_is_16 {
                    (requant_fixed_o16(acc, params[o]) as f32) * (os * inv_ratio)
                } else {
                    cpu_sim_o8(requant_fixed(acc, params[o]), os, inv_ratio, device_order)
                };
            }
        } else {
            let chunk = oc.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (ti, dst_chunk) in dst[..oc].chunks_mut(chunk).enumerate() {
                    let o_start = ti * chunk;
                    s.spawn(move || {
                        for (lo, d_val) in dst_chunk.iter_mut().enumerate() {
                            let o = o_start + lo;
                            let w_row = &w_q[o * ic..(o + 1) * ic];
                            let mut acc = i64::from(params[o].bias_i24);
                            for k in 0..ic {
                                acc += i64::from(x_q[k]) * i64::from(w_row[k]);
                            }
                            let os = if per_ch { out_scales[o] } else { fallback };
                            *d_val = if out_is_16 {
                                (requant_fixed_o16(acc, params[o]) as f32) * (os * inv_ratio)
                            } else {
                                cpu_sim_o8(
                                    requant_fixed(acc, params[o]),
                                    os,
                                    inv_ratio,
                                    device_order,
                                )
                            };
                        }
                    });
                }
            });
        }
    }

    fn run_a16_into(&self, x_q: &[i32], out_scales: &[f32], inv_ratio: f32, dst: &mut [f32]) {
        let per_ch = out_scales.len() >= self.oc;
        let fallback = out_scales.first().copied().unwrap_or(1.0);
        let ic = self.ic;
        let oc = self.oc;
        let out_is_16 = self.out_is_16;
        let w_q = &self.w_q;
        let params = &self.params;

        let n_threads = if oc * ic >= 524_288 && !CPU_SIM_SERIAL.with(std::cell::Cell::get) {
            std::thread::available_parallelism()
                .map(|n| n.get().min(10))
                .unwrap_or(1)
        } else {
            1
        };
        if n_threads <= 1 {
            for o in 0..oc {
                let w_row = &w_q[o * ic..(o + 1) * ic];
                let mut dot = 0i64;
                for k in 0..ic {
                    dot = (dot + i64::from(x_q[k]) * i64::from(w_row[k]))
                        .clamp(ARIES_ACC_I30_MIN, ARIES_ACC_I30_MAX);
                }
                let acc = dot + i64::from(params[o].bias_i24);
                let sc = (if per_ch { out_scales[o] } else { fallback }) * inv_ratio;
                dst[o] = if out_is_16 {
                    (requant_fixed_o16(acc, params[o]) as f32) * sc
                } else {
                    f32::from(requant_fixed(acc, params[o])) * sc
                };
            }
        } else {
            let chunk = oc.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (ti, dst_chunk) in dst[..oc].chunks_mut(chunk).enumerate() {
                    let o_start = ti * chunk;
                    s.spawn(move || {
                        for (lo, d_val) in dst_chunk.iter_mut().enumerate() {
                            let o = o_start + lo;
                            let w_row = &w_q[o * ic..(o + 1) * ic];
                            let mut dot = 0i64;
                            for k in 0..ic {
                                dot = (dot + i64::from(x_q[k]) * i64::from(w_row[k]))
                                    .clamp(ARIES_ACC_I30_MIN, ARIES_ACC_I30_MAX);
                            }
                            let acc = dot + i64::from(params[o].bias_i24);
                            let sc = (if per_ch { out_scales[o] } else { fallback }) * inv_ratio;
                            *d_val = if out_is_16 {
                                (requant_fixed_o16(acc, params[o]) as f32) * sc
                            } else {
                                f32::from(requant_fixed(acc, params[o])) * sc
                            };
                        }
                    });
                }
            });
        }
    }
}

// ============================================================================
// Device Allocation, Relocation, and Multi-Core Dispatch
// ============================================================================

pub(crate) struct BankAllocator {
    num_banks: usize,
    cursors: Vec<u64>,
    rr: usize,
    pub(crate) total_allocated: u64,
    /// Attached to every allocation; a runner sets it when teardown cannot confirm that the
    /// device stopped using its DDR.
    keep_switch: DdrKeepSwitch,
}

impl BankAllocator {
    pub(crate) fn new(num_banks: usize) -> Self {
        let nb = num_banks.clamp(1, ARIES_MAX_DDR_BANKS);
        Self {
            num_banks: nb,
            cursors: vec![0u64; nb],
            rr: 0,
            total_allocated: 0,
            keep_switch: DdrKeepSwitch::new(),
        }
    }

    /// The switch attached to every allocation made by this allocator.
    pub(crate) fn keep_switch(&self) -> DdrKeepSwitch {
        self.keep_switch.clone()
    }

    /// Move the per-bank cursors and the round-robin bank to a recorded [`LoadPoint`], so the next
    /// load lands where the runner placed it. Fails if any cursor would move backwards (the
    /// region could then overlap an allocation this allocator already made).
    pub(crate) fn restore(&mut self, point: &LoadPoint) -> Result<()> {
        if point.cursors.len() != self.num_banks || point.rr >= self.num_banks {
            return Err(ExtRuntimeError::Validation(format!(
                "{}: recorded allocator has {} banks (rr {}), this one {}",
                point.base_name,
                point.cursors.len(),
                point.rr,
                self.num_banks
            )));
        }
        if point
            .cursors
            .iter()
            .zip(&self.cursors)
            .any(|(want, have)| want < have)
        {
            return Err(ExtRuntimeError::Validation(format!(
                "{}: recorded cursors {:?} are behind the current {:?}; probe names in load order",
                point.base_name, point.cursors, self.cursors
            )));
        }
        self.cursors.clone_from(&point.cursors);
        self.rr = point.rr;
        Ok(())
    }

    fn alloc_ddr(
        &self,
        dev: &Arc<dyn AriesDevice>,
        aligned: u64,
        fixed: Option<u64>,
    ) -> Result<DdrAllocation> {
        let mut a = DdrAllocation::alloc(dev.clone(), aligned, 16, fixed)?;
        a.attach_keep_switch(self.keep_switch.clone());
        Ok(a)
    }

    fn aligned_span(span: u64) -> Result<u64> {
        span.max(65_536)
            .checked_next_multiple_of(65_536)
            .filter(|&aligned| aligned <= BANK_STRIDE)
            .ok_or_else(|| ExtRuntimeError::Validation(format!("DDR span {span} exceeds one bank")))
    }

    pub(crate) fn alloc_in_bank(
        &mut self,
        dev: &Arc<dyn AriesDevice>,
        preferred_bank: usize,
        span: u64,
    ) -> Result<DdrAllocation> {
        let aligned = Self::aligned_span(span)?;
        let bank = preferred_bank % self.num_banks;
        let cur = self.cursors[bank];
        if cur
            .checked_add(aligned)
            .is_some_and(|end| end <= BANK_STRIDE - (64 * 1024 * 1024))
        {
            let fixed = ARIES_DRAM_BASE + (bank as u64) * BANK_STRIDE + cur;
            if let Ok(a) = self.alloc_ddr(dev, aligned, Some(fixed)) {
                self.cursors[bank] = cur + aligned;
                self.total_allocated += aligned;
                return Ok(a);
            }
        }
        self.alloc(dev, aligned)
    }

    fn alloc_bank0(&mut self, dev: &Arc<dyn AriesDevice>, span: u64) -> Result<DdrAllocation> {
        self.alloc_in_bank(dev, 0, span)
    }

    fn alloc(&mut self, dev: &Arc<dyn AriesDevice>, span: u64) -> Result<DdrAllocation> {
        let aligned = Self::aligned_span(span)?;
        for attempt in 0..self.num_banks {
            let bank = (self.rr + attempt) % self.num_banks;
            let cur = self.cursors[bank];
            if cur
                .checked_add(aligned)
                .is_some_and(|end| end <= BANK_STRIDE - (64 * 1024 * 1024))
            {
                let fixed = ARIES_DRAM_BASE + (bank as u64) * BANK_STRIDE + cur;
                if let Ok(a) = self.alloc_ddr(dev, aligned, Some(fixed)) {
                    self.cursors[bank] = cur + aligned;
                    self.rr = (bank + 1) % self.num_banks;
                    self.total_allocated += aligned;
                    return Ok(a);
                }
            }
        }
        let a = self.alloc_ddr(dev, aligned, None)?;
        let base = a.phy_addr();
        let end = base.checked_add(aligned - 1).ok_or_else(|| {
            ExtRuntimeError::Validation(format!("DDR span at 0x{base:010x} overflows"))
        })?;
        if (base >> 32) != (end >> 32) {
            return Err(ExtRuntimeError::Validation(format!(
                "DDR alloc 0x{base:010x}..0x{end:010x} crosses 4 GiB bank boundary"
            )));
        }
        let bank = base
            .checked_sub(ARIES_DRAM_BASE)
            .map(|rel| (rel / BANK_STRIDE) as usize)
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "DDR alloc 0x{base:010x} below DRAM base 0x{ARIES_DRAM_BASE:010x}"
                ))
            })?;
        if bank >= self.num_banks {
            return Err(ExtRuntimeError::Validation(format!(
                "DDR allocation of {aligned} B landed in bank {bank} (0x{base:010x}), exceeding configured --banks {} physical bank limit",
                self.num_banks
            )));
        }
        self.total_allocated += aligned;
        Ok(a)
    }
}

/// Per-bank resident DDR window `(alloc_phy_base, compiled_win_start, win_len)`.
type BankWindow = (u64, u64, u64);

fn translate_multibank_addr(
    compiled: u64,
    bank_windows: &[Option<BankWindow>; ARIES_MAX_DDR_BANKS],
) -> Result<u64> {
    if compiled < ARIES_DRAM_BASE {
        return Ok(compiled);
    }
    let rel = compiled - ARIES_DRAM_BASE;
    let src_bank = (rel / BANK_STRIDE) as usize;
    let in_bank_off = rel % BANK_STRIDE;
    let (new_base, win_start, win_len) =
        bank_windows
            .get(src_bank)
            .copied()
            .flatten()
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "missing DDR allocation for compiled bank {src_bank} (addr 0x{compiled:010x})"
                ))
            })?;
    let rel_in_win = in_bank_off.checked_sub(win_start).ok_or_else(|| {
        ExtRuntimeError::Validation(format!(
            "compiled DDR address 0x{compiled:010x} precedes bank {src_bank} resident window 0x{win_start:x}"
        ))
    })?;
    if rel_in_win >= win_len {
        return Err(ExtRuntimeError::Validation(format!(
            "compiled DDR address 0x{compiled:010x} exceeds bank {src_bank} resident window [0x{win_start:x}, 0x{:x})",
            win_start.saturating_add(win_len)
        )));
    }
    let dst = new_base.checked_add(rel_in_win).ok_or_else(|| {
        ExtRuntimeError::Validation(format!(
            "relocated DDR address overflow for 0x{compiled:010x}"
        ))
    })?;
    if (dst >> 32) != (new_base >> 32) {
        return Err(ExtRuntimeError::Validation(format!(
            "relocated DDR address 0x{dst:010x} crosses bank boundary from 0x{new_base:010x}"
        )));
    }
    Ok(dst)
}

fn apply_reloc_regions_multibank(
    blob: &mut [u8],
    rg: &RelocGroup,
    bank_windows: &[Option<BankWindow>; ARIES_MAX_DDR_BANKS],
    in_redirect: Option<(u64, u64)>,
    out_redirect: Option<(u64, u64)>,
) -> Result<()> {
    let redirects: Vec<(u64, u64)> = [in_redirect, out_redirect].into_iter().flatten().collect();
    apply_reloc_redirected(blob, rg, bank_windows, &redirects)
}

/// Relocate `blob` like [`apply_reloc_regions_multibank`], with `redirects` as exact
/// `(compiled base, new base)` overrides checked in order before the bank translation.
fn apply_reloc_redirected(
    blob: &mut [u8],
    rg: &RelocGroup,
    bank_windows: &[Option<BankWindow>; ARIES_MAX_DDR_BANKS],
    redirects: &[(u64, u64)],
) -> Result<()> {
    for patch in &rg.patches {
        let (delta_lo, bank_delta) =
            if let Some(&(src, dst)) = redirects.iter().find(|(src, _)| *src == patch.base_addr) {
                (
                    (dst & 0xFFFF_FFFF).wrapping_sub(src & 0xFFFF_FFFF) as u32,
                    ((dst >> 32).wrapping_sub(src >> 32) & 0xF) as u32,
                )
            } else if patch.base_addr >= ARIES_DRAM_BASE {
                let dst = translate_multibank_addr(patch.base_addr, bank_windows)?;
                (
                    (dst & 0xFFFF_FFFF).wrapping_sub(patch.base_addr & 0xFFFF_FFFF) as u32,
                    ((dst >> 32).wrapping_sub(patch.base_addr >> 32) & 0xF) as u32,
                )
            } else {
                continue;
            };
        if delta_lo != 0 {
            for &word_idx in &patch.offset_lists[0] {
                let off = (word_idx as usize).saturating_mul(8);
                if off + 8 <= blob.len() {
                    let cur = u32::from_le_bytes(blob[off..off + 4].try_into().expect("4B"));
                    let upd = cur.wrapping_add(delta_lo);
                    blob[off..off + 4].copy_from_slice(&upd.to_le_bytes());
                }
            }
        }
        if bank_delta != 0 {
            for (list_idx, shift) in [(1usize, 8u32), (2usize, 0u32)] {
                for &word_idx in &patch.offset_lists[list_idx] {
                    let off = (word_idx as usize).saturating_mul(8);
                    if off + 8 <= blob.len() {
                        let cur = u32::from_le_bytes(blob[off..off + 4].try_into().expect("4B"));
                        let nib = ((cur >> shift) & 0xF).wrapping_add(bank_delta) & 0xF;
                        let upd = (cur & !(0xFu32 << shift)) | (nib << shift);
                        blob[off..off + 4].copy_from_slice(&upd.to_le_bytes());
                    }
                }
            }
        }
    }
    Ok(())
}

/// Zero the first 16 BAR4 RMI dwords across all 10 ARIES cores (`0..10`) once at runner startup so
/// stale dynamic-RMI offsets left by earlier jobs cannot shift Single, Global4, or Global8 I/O.
/// Fails closed if either the batched BAR4 write or any fallback register write errors.
fn clear_all_cores_static_rmi(dev: &dyn AriesDevice) -> Result<()> {
    let mut writes = Vec::with_capacity(10 * 16);
    for seq in 0..10 {
        if let Some(base) = core_seq_to_rmi_base(seq) {
            for word in 0..16u64 {
                writes.push((base + word * 4, 0u32));
            }
        }
    }
    match dev.bar4_write_regs_batch(&writes) {
        Ok(true) => return Ok(()),
        Ok(false) => {}
        Err(e) => {
            return Err(ExtRuntimeError::Validation(format!(
                "clearing static RMI via BAR4 batch failed: {e}"
            )));
        }
    }
    for &(addr, val) in &writes {
        dev.reg_write32(addr, val).map_err(|e| {
            ExtRuntimeError::Validation(format!(
                "clearing static RMI register 0x{addr:010x} failed: {e}"
            ))
        })?;
    }
    Ok(())
}

/// Arguments a runner passed to [`SharedIoArena::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArenaArgs {
    pub max_in: usize,
    pub max_out: usize,
    pub use_mmap_imem: bool,
    pub shared_io: bool,
}

/// Allocator state just before a runner loaded one projection, and a digest of what the load put
/// on the device (DDR uploads with their addresses, I/O addresses, DDR spans and IMEM boots).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadPoint {
    pub base_name: String,
    pub cursors: Vec<u64>,
    pub rr: usize,
    pub digest: String,
}

/// Device placement of every projection a runner loads, in load order (see
/// [`trace_pack_placement`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlacementTrace {
    pub arena: Option<ArenaArgs>,
    pub loads: Vec<LoadPoint>,
}

#[derive(Default)]
struct PlacementRecorder {
    trace: PlacementTrace,
    current: Option<sha2::Sha256>,
}

thread_local! {
    static PLACEMENT: std::cell::RefCell<Option<PlacementRecorder>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f` with placement recording on for this thread and return what it recorded.
pub(crate) fn record_placement<T>(f: impl FnOnce() -> T) -> (T, PlacementTrace) {
    /// Turns recording off again even if `f` panics.
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            PLACEMENT.with(|p| *p.borrow_mut() = None);
        }
    }
    PLACEMENT.with(|p| *p.borrow_mut() = Some(PlacementRecorder::default()));
    let off = Off;
    let out = f();
    let rec = PLACEMENT
        .with(|p| p.borrow_mut().take())
        .unwrap_or_default();
    drop(off);
    (out, rec.trace)
}

/// Feed `bytes` into a placement digest behind its length, so adjacent fields cannot run together.
fn digest_field(h: &mut sha2::Sha256, bytes: &[u8]) {
    use sha2::Digest;
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn placement_arena(args: ArenaArgs) {
    PLACEMENT.with(|p| {
        if let Some(rec) = p.borrow_mut().as_mut()
            && rec.trace.arena.is_none()
        {
            rec.trace.arena = Some(args);
        }
    });
}

fn placement_begin(base_name: &str, alloc: &BankAllocator) {
    PLACEMENT.with(|p| {
        if let Some(rec) = p.borrow_mut().as_mut() {
            rec.trace.loads.push(LoadPoint {
                base_name: base_name.to_string(),
                cursors: alloc.cursors.clone(),
                rr: alloc.rr,
                digest: String::new(),
            });
            rec.current = Some(<sha2::Sha256 as sha2::Digest>::new());
        }
    });
}

fn placement_upload(addr: u64, data: &[u8]) {
    PLACEMENT.with(|p| {
        if let Some(h) = p.borrow_mut().as_mut().and_then(|r| r.current.as_mut()) {
            use sha2::Digest;
            h.update(b"upload");
            h.update(addr.to_le_bytes());
            h.update((data.len() as u64).to_le_bytes());
            h.update(data);
        }
    });
}

fn placement_end(proj: &ShardedProj) {
    PLACEMENT.with(|p| {
        let mut guard = p.borrow_mut();
        let Some(rec) = guard.as_mut() else {
            return;
        };
        let Some(mut h) = rec.current.take() else {
            return;
        };
        use sha2::Digest;
        h.update(b"aries-placement-v2");
        h.update([u8::from(proj.shared_io)]);
        h.update((proj.shards.len() as u64).to_le_bytes());
        for sg in &proj.shards {
            digest_field(&mut h, sg.name.as_bytes());
            h.update(sg.in_ddr_addr.to_le_bytes());
            h.update(sg.out_ddr_addr.to_le_bytes());
            // Host-side metadata that shapes what the probe writes and expects.
            digest_field(
                &mut h,
                format!(
                    "{:?} k={} n={} in16={} out16={} in={} out={} in_scale={:08x} w_l2={:08x}",
                    sg.exec_mode,
                    sg.k,
                    sg.n,
                    sg.in_is_16,
                    sg.out_is_16,
                    sg.in_bytes,
                    sg.out_bytes,
                    sg.in_scale.to_bits(),
                    sg.max_w_l2.to_bits()
                )
                .as_bytes(),
            );
            let scales: Vec<u8> = sg.out_scales.iter().flat_map(|v| v.to_le_bytes()).collect();
            digest_field(&mut h, &scales);
            h.update((sg._ddr.len() as u64).to_le_bytes());
            for d in &sg._ddr {
                h.update(d.phy_addr().to_le_bytes());
                h.update(d.byte_size().to_le_bytes());
            }
            h.update((sg.imem_boots.len() as u64).to_le_bytes());
            for (seq, boot) in &sg.imem_boots {
                h.update((*seq as u64).to_le_bytes());
                digest_field(&mut h, boot);
            }
            h.update((sg.prefill_variants.len() as u64).to_le_bytes());
            for v in &sg.prefill_variants {
                digest_field(
                    &mut h,
                    format!(
                        "rows={} {:?} {:?} ksl={} in_row={} out_row={} in={} out={}",
                        v.rows,
                        v.input_layout,
                        v.output_layout,
                        v.k_super_lim,
                        v.in_row_bytes,
                        v.out_row_bytes,
                        v.in_bytes,
                        v.out_bytes
                    )
                    .as_bytes(),
                );
                h.update((v.imem_boots.len() as u64).to_le_bytes());
                for (seq, boot) in &v.imem_boots {
                    h.update((*seq as u64).to_le_bytes());
                    digest_field(&mut h, boot);
                }
            }
        }
        let digest: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if let Some(last) = rec.trace.loads.last_mut() {
            last.digest = digest;
        }
    });
}

fn upload_ddr_init(dev: &dyn AriesDevice, addr: u64, data: &[u8]) -> Result<()> {
    placement_upload(addr, data);
    if data.len() <= 65_536 {
        dev.dma_write_fast(addr, data, 20_000)
            .map_err(|e| ExtRuntimeError::Validation(format!("dma_write_fast(0x{addr:010x}): {e}")))
    } else {
        let mut off = 0usize;
        while off < data.len() {
            let end = (off + DMA_INIT_CHUNK_BYTES).min(data.len());
            dev.dma_write(addr + off as u64, &data[off..end])
                .map_err(|e| {
                    ExtRuntimeError::Validation(format!(
                        "dma_write(0x{:010x}): {e}",
                        addr + off as u64
                    ))
                })?;
            off = end;
        }
        Ok(())
    }
}

#[inline]
fn align_up_4k(n: usize) -> Result<usize> {
    let min_one = n.max(1);
    min_one
        .checked_add(SHARED_IO_PAGE_ALIGN - 1)
        .map(|v| v & !(SHARED_IO_PAGE_ALIGN - 1))
        .ok_or_else(|| ExtRuntimeError::Validation("shared_io 4 KiB alignment overflow".into()))
}

const MAX_EXACT_PIN_SLOTS: usize = 48;
const MAX_EXACT_PIN_TOTAL_BYTES: usize = 32 * 1024 * 1024;
const MAX_FAILED_EXACT_PINS: usize = 64;
/// Per-bank whole-resident DDR cap (`56 MiB` per bank, `224 MiB` across 4 banks) enforced on
/// resident subgraph allocations before allocating device DDR.
const MAX_BANK_RESIDENT_BYTES: u64 = 56 * 1024 * 1024;
/// Per-bank resident cap for packs built before the compiler adopted the 56 MiB budget
/// (2026-12-18). Their 4-core bundles keep a quarter of `lm_head` in one bank (63-150 MiB); they
/// ran on silicon with runtimes f632dec1 and 3713242b, before c563126 added the cap. 512 MiB is
/// about 3.4x the largest listed shard (Qwen3-8B `lm_head_s0`, 149 MiB).
const LEGACY_BANK_RESIDENT_BYTES: u64 = 512 * 1024 * 1024;
/// Setting this to `1` applies the legacy cap to any pack, for local bundles built before the budget.
pub(crate) const LEGACY_BANK_SPAN_ENV: &str = "ARIES_ALLOW_LEGACY_BANK_SPAN";
/// Published `Xylolabs/*-Mobilint-ARIES` 4-core bundles built before the budget whose single-bank
/// `lm_head` shards exceed it (the Qwen3 and Llama ones; the Gemma 4-core shards fit), keyed by the
/// SHA-256 of their first MiB ([`MxqPackArchive::head_fingerprint`]). They load with the legacy cap
/// without any flag.
const LEGACY_BANK_SPAN_PACKS: &[(&str, &str)] = &[
    (
        "1a99e959a21703c592a8d834bf3d457b2f08260ffcd7645bd3940dead13642b9",
        "Xylolabs/Llama-3.1-8B-Instruct-Mobilint-ARIES/llama31_8b_w8a16_4core.mxqpack",
    ),
    (
        "ed931451bd81aa75a400f34aa7ea38a631bfb1b6dd60a322200add30538fd91b",
        "Xylolabs/Llama-3.1-8B-Instruct-Mobilint-ARIES/w8a8/llama31_8b_w8a8_4core.mxqpack",
    ),
    (
        "b38d5b34bb906c042e7c838861cda3823822b7ea641c4f3cb4f37efd7fe0a2e8",
        "Xylolabs/Llama-3.2-1B-Instruct-Mobilint-ARIES/w8a8/llama32_1b_w8a8_4core.mxqpack",
    ),
    (
        "5f02c79b7a695c8ac1ff91d43dcb989a28f1a8d1a98527e72452391b0f6de794",
        "Xylolabs/Llama-3.2-3B-Instruct-Mobilint-ARIES/llama32_3b_w8a16_4core.mxqpack",
    ),
    (
        "eacd39d2cc717d5d869e17d24e1b55e9305b0df4d4b86ec974020057da37419e",
        "Xylolabs/Qwen3-1.7B-Mobilint-ARIES/w8a8/qwen3_1p7b_w8a8_4core.mxqpack",
    ),
    (
        "6153f85f5cd54da3cbafb8c098ebcc8a2bc4f6145c65ce7250b09d728c21b8b7",
        "Xylolabs/Qwen3-4B-Mobilint-ARIES/qwen3_4b_w8a16_4core.mxqpack",
    ),
    (
        "682b7d900f4121ef5e5a42c4efc804c0348b968b0c2cd32744835d8602cfb4c0",
        "Xylolabs/Qwen3-4B-Mobilint-ARIES/w8a8/qwen3_4b_w8a8_4core.mxqpack",
    ),
    (
        "2440bbc6cab1a2fb4013cd78d9ed1226c7340792a69599d3285fca6bd55b17cd",
        "Xylolabs/Qwen3-8B-Mobilint-ARIES/qwen3_8b_w8a16_4core.mxqpack",
    ),
    (
        "5ee14a641ccaf26d0850fd72d111ee935a0b6f247ed454f276098b7dcaa9cfd4",
        "Xylolabs/Qwen3-8B-Mobilint-ARIES/w8a8/qwen3_8b_w8a8_4core.mxqpack",
    ),
];

fn hex32(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Per-bank resident cap for a pack with this head fingerprint: the legacy cap for a published
/// pre-budget pack or under the opt-in variable, else the 56 MiB budget.
fn bank_cap_for(head_fingerprint: &[u8; 32], env_opt_in: bool) -> BankCap {
    let fp = hex32(head_fingerprint);
    if let Some((_, name)) = LEGACY_BANK_SPAN_PACKS.iter().find(|(head, _)| *head == fp) {
        BankCap::Legacy(name)
    } else if env_opt_in {
        BankCap::Legacy(LEGACY_BANK_SPAN_ENV)
    } else {
        BankCap::Budget
    }
}

fn bank_resident_cap(reader: &MxqPackArchive) -> BankCap {
    let opt_in = std::env::var(LEGACY_BANK_SPAN_ENV).is_ok_and(|v| v == "1");
    bank_cap_for(&reader.head_fingerprint(), opt_in)
}

/// Which per-bank resident cap a subgraph load enforces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BankCap {
    /// The 56 MiB budget of packs built since 2026-12-18.
    Budget,
    /// The pre-budget cap, with the reason (published pack name or the opt-in variable).
    Legacy(&'static str),
}

impl BankCap {
    fn per_bank(self) -> u64 {
        match self {
            Self::Budget => MAX_BANK_RESIDENT_BYTES,
            Self::Legacy(_) => LEGACY_BANK_RESIDENT_BYTES,
        }
    }
}

#[derive(Clone, Copy)]
struct WaveRead {
    start: u64,
    exact_len: Option<usize>,
}

/// Registrations per exact-size arena pin above the polled-DMA threshold, from
/// `ARIES_IO_PIN_PARTS`. The default of 1 gives one DMA job per transfer.
/// `0` restores the polled chunks of [`PinnedHostBuffer::new_or_retain`] (`None`).
/// `2..=16` registers that many page-aligned pieces. Any other value warns and uses 1.
fn io_pin_parts_from(raw: Option<&str>) -> Option<usize> {
    match raw.map(str::trim) {
        None | Some("") => Some(1),
        Some("0") => None,
        Some(v) => match v.parse::<usize>() {
            Ok(n) if (1..=16).contains(&n) => Some(n),
            _ => {
                eprintln!(
                    "aries-ext: ignoring ARIES_IO_PIN_PARTS={v:?} (expected 0..=16); using 1"
                );
                Some(1)
            }
        },
    }
}

/// Threads that issue one transfer's DMA jobs, from `ARIES_IO_DMA_THREADS` (unset = 1,
/// `1..=4`). Any other value warns and uses 1.
fn io_dma_threads_from(raw: Option<&str>) -> usize {
    match raw.map(str::trim) {
        None | Some("") => 1,
        Some(v) => match v.parse::<usize>() {
            Ok(n) if (1..=4).contains(&n) => n,
            _ => {
                eprintln!(
                    "aries-ext: ignoring ARIES_IO_DMA_THREADS={v:?} (expected 1..=4); using 1"
                );
                1
            }
        },
    }
}

type PinResult =
    std::result::Result<PinnedHostBuffer, Box<(PinnedHostBuffer, aries_rt::RuntimeError)>>;

/// Exact-size arena pin: `parts` page-aligned registrations when `parts` is set and `len` is
/// above the polled-DMA threshold, otherwise [`PinnedHostBuffer::new_or_retain`]'s policy.
fn pin_exact(
    dev: &Arc<dyn AriesDevice>,
    keep: &DdrKeepSwitch,
    len: usize,
    dir: DmaDirection,
    parts: Option<usize>,
    poll_threshold: usize,
) -> PinResult {
    match parts {
        Some(p) if len > poll_threshold => {
            PinnedHostBuffer::new_split_or_retain(dev.clone(), len, dir, p)
        }
        _ => PinnedHostBuffer::new_or_retain(dev.clone(), len, dir),
    }
    .map(|buf| buf.with_keep_switch(keep.clone()))
}

/// Failure of one arena transfer: a DMA error, or a panic raised while its jobs ran. The host
/// pool joins every job before it propagates a panic, so no job of the transfer is still running
/// when the caller sees either kind.
enum ArenaDmaError {
    Dma(aries_rt::RuntimeError),
    Panic(Box<dyn std::any::Any + Send>),
}

impl std::fmt::Display for ArenaDmaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dma(e) => e.fmt(f),
            Self::Panic(p) => {
                let what = p
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| p.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("non-string payload");
                write!(
                    f,
                    "a DMA job panicked ({what}); the transfer state is unknown"
                )
            }
        }
    }
}

impl std::fmt::Debug for ArenaDmaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

impl ArenaDmaError {
    /// Resume a panic once the caller has marked the arena aborted; a DMA error returns.
    fn resume_panic(self) {
        if let Self::Panic(p) = self {
            std::panic::resume_unwind(p);
        }
    }
}

/// Run one arena transfer, turning a panic inside it into [`ArenaDmaError::Panic`] so the caller
/// poisons the arena before the panic continues.
fn guard_arena_dma(
    f: impl FnOnce() -> aries_rt::Result<()>,
) -> std::result::Result<(), ArenaDmaError> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(res) => res.map_err(ArenaDmaError::Dma),
        Err(p) => Err(ArenaDmaError::Panic(p)),
    }
}

/// Write `buf[..len]` to `addr`; with `threads >= 2` the buffer's registrations go out on up to
/// that many host-pool threads at once. Same bytes and addresses either way.
fn arena_write(
    buf: &PinnedHostBuffer,
    addr: u64,
    len: usize,
    threads: usize,
) -> std::result::Result<(), ArenaDmaError> {
    guard_arena_dma(|| {
        if threads < 2 {
            return buf.write_to_npu(addr, len);
        }
        buf.write_to_npu_with(addr, len, &|n, job| {
            crate::host_simd::parallel_for(n, threads, job);
        })
    })
}

/// Read `len` bytes at `addr` into `buf`, like [`arena_write`].
fn arena_read(
    buf: &mut PinnedHostBuffer,
    addr: u64,
    len: usize,
    threads: usize,
) -> std::result::Result<(), ArenaDmaError> {
    guard_arena_dma(|| {
        if threads < 2 {
            return buf.read_from_npu(addr, len);
        }
        buf.read_from_npu_with(addr, len, &|n, job| {
            crate::host_simd::parallel_for(n, threads, job);
        })
    })
}

#[derive(Clone)]
struct ArenaDispatchTrace {
    sink: Arc<DispatchTrace>,
    context: TraceContext,
}

pub(crate) struct SharedIoArena {
    dev: Arc<dyn AriesDevice>,
    keep: DdrKeepSwitch,
    _in_ddr: DdrAllocation,
    _out_ddr: DdrAllocation,
    in_phy: u64,
    out_phy: u64,
    in_ddr_size: usize,
    out_ddr_size: usize,
    in_pin: PinnedHostBuffer,
    out_pin: PinnedHostBuffer,
    in_exact_pins: BTreeMap<usize, PinnedHostBuffer>,
    out_exact_pins: BTreeMap<usize, PinnedHostBuffer>,
    quarantined_pins: Vec<PinnedHostBuffer>,
    failed_exact_pins: BTreeSet<(bool, usize)>,
    exact_pin_bytes: usize,
    imem_pin: PinnedHostBuffer,
    use_mmap_imem: bool,
    shared_io_enabled: bool,
    aborted_reason: Option<String>,
    counters: Arc<DispatchCounters>,
    /// Core mask of dispatches whose completion has not been confirmed (`0` = none).
    inflight: u32,
    /// Exact-size pins above the polled-DMA threshold are registered as this many page-aligned
    /// pieces (see [`io_pin_parts_from`]); `None` keeps [`PinnedHostBuffer::new_or_retain`]'s
    /// 64 KiB polled chunks.
    pin_parts: Option<usize>,
    /// The driver's polled-DMA threshold, read once (64 KiB when the driver does not report one).
    poll_threshold: usize,
    /// Threads that issue the DMA jobs of one multi-registration transfer
    /// (`ARIES_IO_DMA_THREADS`, `1` = one after another).
    dma_threads: usize,
    /// Second `(input, output)` region pair of the same sizes, for a second prompt chunk in
    /// flight (see [`SharedIoArena::add_second_slot`]).
    slot1: Option<(DdrAllocation, DdrAllocation)>,
    /// I/O ranges of the dispatch in flight, which [`SlotDma`] transfers must stay clear of.
    /// Only an arena with a second slot keeps one, so the one-slot path takes no lock.
    ledger: Option<Arc<Mutex<DispatchLedger>>>,
    trace: Option<ArenaDispatchTrace>,
}

/// Lock `ledger`, recovering it if a panic poisoned the mutex: the fields stay meaningful, and
/// every refusal reads them.
fn lock_ledger(ledger: &Mutex<DispatchLedger>) -> std::sync::MutexGuard<'_, DispatchLedger> {
    ledger.lock().unwrap_or_else(|e| {
        // A panic while the ledger was held leaves its state unknown: treat it as a device
        // fault, so no slot transfer or dispatch follows.
        let mut l = e.into_inner();
        l.poisoned
            .get_or_insert_with(|| "dispatch ledger lock poisoned by a panic".into());
        l.unknown = true;
        l
    })
}

/// Byte ranges the dispatch in flight reads or writes, shared by the arena and [`SlotDma`] so a
/// transfer issued while it runs can never touch them.
#[derive(Default)]
pub(crate) struct DispatchLedger {
    /// A dispatch is in flight whose I/O ranges were not recorded; no slot transfer may run.
    unknown: bool,
    /// Dispatches begun since the last confirmed completion; ranges are recorded only for one.
    begins: u32,
    ranges: Vec<(u64, u64)>,
    /// Set by the first arena or slot-transfer fault; both then refuse all further device work.
    poisoned: Option<String>,
}

impl SharedIoArena {
    /// Physical `(input, output)` DDR bases of the arena.
    #[cfg(test)]
    pub(crate) fn phys(&self) -> (u64, u64) {
        (self.in_phy, self.out_phy)
    }

    pub(crate) fn new(
        dev: &Arc<dyn AriesDevice>,
        alloc: &mut BankAllocator,
        max_in: usize,
        max_out: usize,
        use_mmap_imem: bool,
        shared_io_enabled: bool,
    ) -> Result<Self> {
        placement_arena(ArenaArgs {
            max_in,
            max_out,
            use_mmap_imem,
            shared_io: shared_io_enabled,
        });
        let in_cap = align_up_4k(max_in.max(65_536))?;
        // Reserve 4 KiB alignment padding per shard across an 8-core wave so each shard output
        // sits on its own 4 KiB-aligned, non-overlapping Bank-0 region.
        let out_padded = max_out
            .checked_add(LOCAL_CORES.len() * SHARED_IO_PAGE_ALIGN)
            .ok_or_else(|| ExtRuntimeError::Validation("shared_io out_ddr size overflow".into()))?;
        let out_cap = align_up_4k(out_padded.max(524_288))?;
        let in_ddr = alloc.alloc_bank0(dev, in_cap as u64)?;
        let out_ddr = alloc.alloc_bank0(dev, out_cap as u64)?;
        let in_phy = in_ddr.phy_addr();
        let out_phy = out_ddr.phy_addr();
        if !in_phy.is_multiple_of(SHARED_IO_PAGE_ALIGN as u64)
            || !out_phy.is_multiple_of(SHARED_IO_PAGE_ALIGN as u64)
        {
            return Err(ExtRuntimeError::Validation(format!(
                "shared_io Bank-0 base unaligned (in=0x{in_phy:x}, out=0x{out_phy:x})"
            )));
        }
        let keep = alloc.keep_switch();
        let in_pin = PinnedHostBuffer::new(dev.clone(), in_cap, DmaDirection::ToDevice)?
            .with_keep_switch(keep.clone());
        let out_pin = PinnedHostBuffer::new(dev.clone(), out_cap, DmaDirection::FromDevice)?
            .with_keep_switch(keep.clone());
        let imem_pin = PinnedHostBuffer::new(dev.clone(), 4096, DmaDirection::ToDevice)?
            .with_keep_switch(keep.clone());
        clear_all_cores_static_rmi(dev.as_ref())?;
        Ok(Self {
            dev: dev.clone(),
            keep,
            _in_ddr: in_ddr,
            _out_ddr: out_ddr,
            in_phy,
            out_phy,
            in_ddr_size: in_cap,
            out_ddr_size: out_cap,
            in_pin,
            out_pin,
            in_exact_pins: BTreeMap::new(),
            out_exact_pins: BTreeMap::new(),
            quarantined_pins: Vec::new(),
            failed_exact_pins: BTreeSet::new(),
            exact_pin_bytes: 0,
            imem_pin,
            use_mmap_imem,
            shared_io_enabled,
            aborted_reason: None,
            counters: Arc::default(),
            inflight: 0,
            pin_parts: io_pin_parts_from(std::env::var("ARIES_IO_PIN_PARTS").ok().as_deref()),
            poll_threshold: dev
                .fast_info()
                .ok()
                .flatten()
                .map_or(65_536, |fi| fi.poll_dma_threshold as usize),
            dma_threads: io_dma_threads_from(std::env::var("ARIES_IO_DMA_THREADS").ok().as_deref()),
            slot1: None,
            ledger: None,
            trace: None,
        })
    }

    /// Whether the arena's shared I/O redirect is on.
    pub(crate) fn shared_io_on(&self) -> bool {
        self.shared_io_enabled
    }

    /// Allocate a second input/output region pair of the same sizes in bank 0 and return its
    /// `(input, output)` bases. Call it after every projection is loaded so slot 0 and the
    /// projections keep the placement of a plain load.
    pub(crate) fn add_second_slot(
        &mut self,
        dev: &Arc<dyn AriesDevice>,
        alloc: &mut BankAllocator,
    ) -> Result<(u64, u64)> {
        if let Some(io) = self.slot1_phys() {
            return Ok(io);
        }
        let in_ddr = alloc.alloc_bank0(dev, self.in_ddr_size as u64)?;
        let out_ddr = alloc.alloc_bank0(dev, self.out_ddr_size as u64)?;
        let (in1, out1) = (in_ddr.phy_addr(), out_ddr.phy_addr());
        let bank0 = |a: u64| (a - ARIES_DRAM_BASE) / BANK_STRIDE == 0;
        if !bank0(in1)
            || !bank0(out1)
            || !in1.is_multiple_of(SHARED_IO_PAGE_ALIGN as u64)
            || !out1.is_multiple_of(SHARED_IO_PAGE_ALIGN as u64)
        {
            return Err(ExtRuntimeError::Validation(format!(
                "second I/O slot not 4 KiB-aligned in bank 0 (in=0x{in1:x}, out=0x{out1:x})"
            )));
        }
        self.slot1 = Some((in_ddr, out_ddr));
        self.ledger = Some(Arc::default());
        Ok((in1, out1))
    }

    /// Free the arena's DDR (both slots) now and return the first error; `Drop` then frees
    /// nothing more. Only after the cores are confirmed idle.
    pub(crate) fn try_free_ddr(&mut self) -> Result<()> {
        let mut first: Result<()> = Ok(());
        let slot1 = self.slot1.iter_mut().flat_map(|(i, o)| [i, o]);
        for d in [&mut self._in_ddr, &mut self._out_ddr]
            .into_iter()
            .chain(slot1)
        {
            first = first.and(d.try_free().map_err(ExtRuntimeError::from));
        }
        first
    }

    /// Release the second slot (no projection took a copy), so dispatches keep no ledger.
    /// Returns the bytes actually freed (a region whose free fails is left to `Drop` and not
    /// counted).
    pub(crate) fn drop_second_slot(&mut self) -> u64 {
        self.ledger = None;
        let mut freed = 0u64;
        if let Some((mut i, mut o)) = self.slot1.take() {
            for d in [&mut i, &mut o] {
                if d.try_free().is_ok() {
                    freed = freed.saturating_add(d.byte_size());
                }
            }
        }
        freed
    }

    /// `(input, output)` bytes of each slot.
    pub(crate) fn slot_sizes(&self) -> (u64, u64) {
        (self.in_ddr_size as u64, self.out_ddr_size as u64)
    }

    /// `(input, output)` bases of the second slot, when there is one.
    pub(crate) fn slot1_phys(&self) -> Option<(u64, u64)> {
        self.slot1
            .as_ref()
            .map(|(i, o)| (i.phy_addr(), o.phy_addr()))
    }

    /// Record a dispatch on `core_mask` before submitting it; it stays unconfirmed until a wait
    /// on it succeeds.
    fn begin_dispatch(&mut self, core_mask: u32) {
        self.inflight |= core_mask;
        if let Some(ledger) = &self.ledger {
            let mut l = lock_ledger(ledger);
            l.begins = l.begins.saturating_add(1);
            l.unknown = true;
            l.ranges.clear();
        }
    }

    /// Record the I/O ranges of the dispatch just begun, so slot transfers may run beside it.
    /// Only the sole dispatch begun since the last confirmed completion may be recorded; with
    /// any other one unconfirmed, even on the same cores, the ledger stays unknown and refuses
    /// every slot transfer.
    fn note_dispatch_ranges(&mut self, core_mask: u32, ranges: [(u64, u64); 2]) {
        let Some(ledger) = &self.ledger else {
            return;
        };
        let mut l = lock_ledger(ledger);
        // An empty or saturated range cannot be trusted; the ledger then stays unknown.
        let sound = ranges.iter().all(|&(s, e)| s < e && e != u64::MAX);
        if sound && l.begins == 1 && self.inflight == core_mask {
            l.unknown = false;
            l.ranges.clear();
            l.ranges.extend_from_slice(&ranges);
        }
    }

    fn clear_ledger(&self) {
        if let Some(ledger) = &self.ledger {
            let mut l = lock_ledger(ledger);
            l.begins = 0;
            l.unknown = false;
            l.ranges.clear();
        }
    }

    /// Read `len` bytes at device address `addr` through the arena's output pins. The recorded
    /// interval includes the copy out of the pinned buffer.
    fn read_at(
        &mut self,
        addr: u64,
        len: usize,
        trace: &mut impl DispatchRecorder,
    ) -> Result<Vec<u8>> {
        let t_io = Instant::now();
        let threads = self.dma_threads;
        let res = {
            let (buf, _) = self.out_buf_for_len(len)?;
            arena_read(buf, addr, len, threads).map(|()| buf.as_slice()[..len].to_vec())
        };
        let t_end = self.counters.dma_out_since(t_io);
        match res {
            Ok(bytes) => {
                trace.dma_out(t_io, t_end, len);
                Ok(bytes)
            }
            Err(e) => {
                let msg = format!("output DMA read at 0x{addr:010x} failed: {e}");
                self.mark_aborted(msg.clone());
                e.resume_panic();
                Err(ExtRuntimeError::Validation(msg))
            }
        }
    }

    /// Confirm that every recorded dispatch completed.
    fn end_dispatch(&mut self) {
        self.inflight = 0;
        self.clear_ledger();
    }

    /// Submit `op`. `dispatch_ranges`, when given, are recorded in the slot ledger between
    /// beginning the dispatch and submitting it (see [`Self::note_dispatch_ranges`]).
    fn submit_dispatch(
        &mut self,
        dev: &dyn AriesDevice,
        op: CqBatchOp,
        dispatch_ranges: Option<[(u64, u64); 2]>,
        submit_label: impl FnOnce() -> String,
        npu_ns: &mut u64,
        trace: &mut impl DispatchRecorder,
    ) -> Result<()> {
        let t_submit = Instant::now();
        self.begin_dispatch(op.core_mask);
        if let Some(ranges) = dispatch_ranges {
            self.note_dispatch_ranges(op.core_mask, ranges);
        }
        let msg = match guard_device_call(self, "submit_batch", || dev.submit_batch(&[op])) {
            Ok(1) => {
                let blocking = op.flags & ARIES_OPEN_OP_WAIT_DONE != 0;
                if blocking {
                    self.end_dispatch();
                }
                let t_submit_ret = Instant::now();
                *npu_ns += t_submit_ret.duration_since(t_submit).as_nanos() as u64;
                self.counters.dispatch();
                trace.submitted(op.core_mask, t_submit, t_submit_ret, blocking);
                return Ok(());
            }
            Ok(n) => {
                trace.submit_failed(op.core_mask, t_submit);
                format!("{} returned {n}, expected 1", submit_label())
            }
            Err(e) => {
                trace.submit_failed(op.core_mask, t_submit);
                format!("{}: {e}", submit_label())
            }
        };
        self.mark_aborted(msg.clone());
        Err(ExtRuntimeError::Validation(msg))
    }

    /// A core wait cannot clear a DMA fault. Teardown may unlock cores and free DDR only
    /// when both the dispatch and all DMA jobs are confirmed.
    pub(crate) fn confirm_idle(&mut self, dev: &dyn AriesDevice, timeout_ms: u32) -> bool {
        if self.inflight != 0 {
            // A wait that panics counts as unconfirmed, so the DDR is kept below.
            let idle = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                dev.wait_done(
                    CoreSelection::from_bitmask(self.inflight),
                    wait_timeout_ms(timeout_ms),
                )
                .is_ok()
            }))
            .unwrap_or(false);
            if idle {
                self.end_dispatch();
            } else {
                self.keep.keep_allocated();
            }
        }
        !self.keep.is_set()
    }

    pub(crate) fn counters(&self) -> Arc<DispatchCounters> {
        self.counters.clone()
    }

    pub(crate) fn with_dispatch_trace(
        mut self,
        file: Option<DispatchTraceFile>,
        load_start: Instant,
    ) -> Self {
        self.trace = file.map(|file| ArenaDispatchTrace {
            sink: Arc::new(DispatchTrace::new(file, load_start)),
            context: TraceContext::default(),
        });
        self
    }

    pub(crate) fn write_dispatch_trace_header(&self, pack: &Path) {
        if let Some(trace) = &self.trace {
            trace.sink.write_header(pack);
        }
    }

    pub(crate) fn dispatch_trace_enabled(&self) -> bool {
        self.trace
            .as_ref()
            .is_some_and(|trace| trace.sink.is_enabled())
    }

    pub(crate) fn set_dispatch_context(&mut self, phase: DispatchPhase, token: usize) {
        if let Some(trace) = &mut self.trace {
            trace.context = TraceContext { phase, token };
        }
    }

    pub(crate) fn set_dispatch_token(&mut self, token: usize) {
        if let Some(trace) = &mut self.trace {
            trace.context.token = token;
        }
    }

    fn in_buf_for_len(&mut self, len: usize) -> Result<&mut PinnedHostBuffer> {
        if len == 0 || len == self.in_pin.len() || !self.in_pin.is_pinned() {
            return Ok(&mut self.in_pin);
        }
        let page_len = align_up_4k(len)?;
        if !self.in_exact_pins.contains_key(&len)
            && !self.failed_exact_pins.contains(&(false, len))
            && self.in_exact_pins.len() + self.out_exact_pins.len() < MAX_EXACT_PIN_SLOTS
            && self.exact_pin_bytes.saturating_add(page_len) <= MAX_EXACT_PIN_TOTAL_BYTES
        {
            match pin_exact(
                &self.dev,
                &self.keep,
                len,
                DmaDirection::ToDevice,
                self.pin_parts,
                self.poll_threshold,
            ) {
                Ok(buf) if buf.is_pinned() => {
                    self.exact_pin_bytes += page_len;
                    self.in_exact_pins.insert(len, buf);
                }
                Ok(_) => {
                    if self.failed_exact_pins.len() < MAX_FAILED_EXACT_PINS {
                        self.failed_exact_pins.insert((false, len));
                    }
                }
                Err(boxed) => {
                    let (quarantined, err) = *boxed;
                    self.exact_pin_bytes = self.exact_pin_bytes.saturating_add(page_len);
                    self.quarantined_pins.push(quarantined);
                    let msg = format!(
                        "input DMA pin rollback cleanup failed for {len} B (backing storage retained): {err}"
                    );
                    self.mark_aborted(msg.clone());
                    return Err(ExtRuntimeError::Validation(msg));
                }
            }
        }
        Ok(self.in_exact_pins.get_mut(&len).unwrap_or(&mut self.in_pin))
    }

    fn out_buf_for_len(&mut self, len: usize) -> Result<(&mut PinnedHostBuffer, Option<usize>)> {
        if len == 0 || len == self.out_pin.len() || !self.out_pin.is_pinned() {
            return Ok((&mut self.out_pin, None));
        }
        let page_len = align_up_4k(len)?;
        if !self.out_exact_pins.contains_key(&len)
            && !self.failed_exact_pins.contains(&(true, len))
            && self.in_exact_pins.len() + self.out_exact_pins.len() < MAX_EXACT_PIN_SLOTS
            && self.exact_pin_bytes.saturating_add(page_len) <= MAX_EXACT_PIN_TOTAL_BYTES
        {
            match pin_exact(
                &self.dev,
                &self.keep,
                len,
                DmaDirection::FromDevice,
                self.pin_parts,
                self.poll_threshold,
            ) {
                Ok(buf) if buf.is_pinned() => {
                    self.exact_pin_bytes += page_len;
                    self.out_exact_pins.insert(len, buf);
                }
                Ok(_) => {
                    if self.failed_exact_pins.len() < MAX_FAILED_EXACT_PINS {
                        self.failed_exact_pins.insert((true, len));
                    }
                }
                Err(boxed) => {
                    let (quarantined, err) = *boxed;
                    self.exact_pin_bytes = self.exact_pin_bytes.saturating_add(page_len);
                    self.quarantined_pins.push(quarantined);
                    let msg = format!(
                        "output DMA pin rollback cleanup failed for {len} B (backing storage retained): {err}"
                    );
                    self.mark_aborted(msg.clone());
                    return Err(ExtRuntimeError::Validation(msg));
                }
            }
        }
        Ok(match self.out_exact_pins.get_mut(&len) {
            Some(buf) => (buf, Some(len)),
            None => (&mut self.out_pin, None),
        })
    }

    /// Fallible shutdown path releasing every active and quarantined DMA pin registration.
    ///
    /// Returns `Ok(())` only after every registration has been confirmed unpinned; any buffer
    /// whose `dma_unpin` still fails remains retained in the arena so its backing storage is never
    /// freed while registered on the device.
    pub(crate) fn shutdown(&mut self) -> Result<()> {
        // Taking the sink closes the producer once, even if DMA cleanup needs a retry.
        drop(self.trace.take());
        let mut first_err: Option<String> = None;
        let mut record_err = |label: &str, err: aries_rt::RuntimeError| {
            if first_err.is_none() {
                first_err = Some(format!("{label}: {err}"));
            }
        };
        if let Err(e) = self.in_pin.try_unpin() {
            record_err("in_pin unpin failed", e);
        }
        if let Err(e) = self.out_pin.try_unpin() {
            record_err("out_pin unpin failed", e);
        }
        if let Err(e) = self.imem_pin.try_unpin() {
            record_err("imem_pin unpin failed", e);
        }

        let in_keys: Vec<usize> = self.in_exact_pins.keys().copied().collect();
        for k in in_keys {
            if let Some(buf) = self.in_exact_pins.get_mut(&k) {
                if let Err(e) = buf.try_unpin() {
                    record_err("cached input pin unpin failed", e);
                } else {
                    self.in_exact_pins.remove(&k);
                    self.exact_pin_bytes = self
                        .exact_pin_bytes
                        .saturating_sub(align_up_4k(k).unwrap_or(k));
                }
            }
        }
        let out_keys: Vec<usize> = self.out_exact_pins.keys().copied().collect();
        for k in out_keys {
            if let Some(buf) = self.out_exact_pins.get_mut(&k) {
                if let Err(e) = buf.try_unpin() {
                    record_err("cached output pin unpin failed", e);
                } else {
                    self.out_exact_pins.remove(&k);
                    self.exact_pin_bytes = self
                        .exact_pin_bytes
                        .saturating_sub(align_up_4k(k).unwrap_or(k));
                }
            }
        }

        let mut still_quarantined = Vec::new();
        for mut buf in self.quarantined_pins.drain(..) {
            if let Err(e) = buf.try_unpin() {
                record_err("quarantined pin unpin failed", e);
                still_quarantined.push(buf);
            } else {
                let len = buf.len();
                self.exact_pin_bytes = self
                    .exact_pin_bytes
                    .saturating_sub(align_up_4k(len).unwrap_or(len));
            }
        }
        self.quarantined_pins = still_quarantined;

        if let Some(msg) = first_err {
            self.mark_aborted(msg.clone());
            Err(ExtRuntimeError::Validation(msg))
        } else {
            Ok(())
        }
    }

    fn ensure_usable(&self) -> Result<()> {
        let poisoned = self
            .ledger
            .as_ref()
            .and_then(|l| lock_ledger(l).poisoned.clone());
        if let Some(ref reason) = self.aborted_reason.clone().or(poisoned) {
            return Err(ExtRuntimeError::Validation(format!(
                "runner poisoned after prior device submission fault ({reason}); quiesce/reset device and recreate runner"
            )));
        }
        if self.inflight != 0 {
            return Err(ExtRuntimeError::Validation(format!(
                "a dispatch on cores 0x{:x} is still unconfirmed; no new dispatch may start",
                self.inflight
            )));
        }
        Ok(())
    }

    pub(crate) fn mark_aborted(&mut self, reason: String) {
        if let Some(ledger) = &self.ledger {
            lock_ledger(ledger)
                .poisoned
                .get_or_insert_with(|| reason.clone());
        }
        if self.aborted_reason.is_none() {
            self.aborted_reason = Some(reason);
        }
    }

    fn upload_imem(&mut self, dev: &dyn AriesDevice, imem_addr: u64, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        if bytes.len() > ARIES_IMEM_WINDOW_BYTES {
            return Err(ExtRuntimeError::Validation(format!(
                "IMEM bootstrap length {} exceeds {}-byte per-core IMEM window",
                bytes.len(),
                ARIES_IMEM_WINDOW_BYTES
            )));
        }
        if self.use_mmap_imem {
            match dev.bar4_write_cached(imem_addr, bytes) {
                Ok(true) => return Ok(()),
                Ok(false) => {}
                Err(e) => {
                    let msg = format!("BAR4 IMEM write at 0x{imem_addr:010x} failed: {e}");
                    self.mark_aborted(msg.clone());
                    return Err(ExtRuntimeError::Validation(msg));
                }
            }
        }
        let chunk_cap = self.imem_pin.len();
        if chunk_cap == 0 {
            return Err(ExtRuntimeError::Validation(
                "SharedIoArena imem_pin has zero capacity".into(),
            ));
        }
        let mut offset = 0usize;
        for chunk in bytes.chunks(chunk_cap) {
            let dst = imem_addr.checked_add(offset as u64).ok_or_else(|| {
                ExtRuntimeError::Validation("IMEM upload destination address overflow".into())
            })?;
            self.imem_pin.as_mut_slice()[..chunk.len()].copy_from_slice(chunk);
            if let Err(e) = arena_write(&self.imem_pin, dst, chunk.len(), 1) {
                let msg = format!("IMEM DMA upload at 0x{dst:010x} failed: {e}");
                self.mark_aborted(msg.clone());
                e.resume_panic();
                return Err(ExtRuntimeError::Validation(msg));
            }
            offset = offset
                .checked_add(chunk.len())
                .ok_or_else(|| ExtRuntimeError::Validation("IMEM upload offset overflow".into()))?;
        }
        Ok(())
    }

    fn upload_imem_batch(&mut self, dev: &dyn AriesDevice, writes: &[(u64, &[u8])]) -> Result<()> {
        for &(_, bytes) in writes {
            if bytes.is_empty() {
                return Err(ExtRuntimeError::Validation(
                    "empty IMEM bootstrap payload is not allowed".into(),
                ));
            }
            if (bytes.len() & 3) != 0 || bytes.len() > ARIES_IMEM_WINDOW_BYTES {
                return Err(ExtRuntimeError::Validation(format!(
                    "IMEM bootstrap length {} invalid (must be 4-byte aligned and <= {} B)",
                    bytes.len(),
                    ARIES_IMEM_WINDOW_BYTES
                )));
            }
        }
        if writes.is_empty() {
            return Ok(());
        }
        if self.use_mmap_imem {
            match dev.bar4_write_blocks_batch(writes) {
                Ok(true) => return Ok(()),
                Ok(false) => {}
                Err(e) => {
                    let msg = format!("BAR4 batched IMEM write failed: {e}");
                    self.mark_aborted(msg.clone());
                    return Err(ExtRuntimeError::Validation(msg));
                }
            }
        }
        for &(imem_addr, bytes) in writes {
            self.upload_imem(dev, imem_addr, bytes)?;
        }
        Ok(())
    }

    fn validate_pin_capacity(&self, shards: &[ResidentSubgraph]) -> Result<()> {
        for shard in shards {
            for (pin, len, cap) in [
                ("in_pin", shard.in_bytes, self.in_pin.len()),
                ("out_pin", shard.out_bytes, self.out_pin.len()),
            ] {
                if len > cap {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{}: transfer length {len} exceeds SharedIoArena {pin} capacity {cap}",
                        shard.name
                    )));
                }
            }
        }
        Ok(())
    }

    fn stage_wave(
        &mut self,
        dev: &dyn AriesDevice,
        wave: &[ResidentSubgraph],
        input: &[f32],
        trace: &mut impl DispatchRecorder,
    ) -> Result<(u32, [f32; LOCAL_CORES.len()])> {
        #[cfg(test)]
        if self.trace.is_some() {
            tests::note_m1_row(input);
        }
        // Global8 waves reuse the same output address. Fill only the next shard,
        // after the previous readback and before any staging for this wave.
        if let Some(probe) = trace.m1_probe() {
            probe
                .lock()
                .unwrap()
                .poison(dev, &self.keep, &wave[0], input)?;
        }
        let counters = self.counters.clone();
        let mut core_mask = 0;
        let mut inv_ratios = [1.0; LOCAL_CORES.len()];
        let mut imem_writes: Vec<(u64, &[u8])> = Vec::with_capacity(wave.len().max(2));
        for (idx, shard) in wave.iter().enumerate() {
            let addr = shard.in_ddr_addr;
            let staged = wave[..idx].iter().position(|p| p.in_ddr_addr == addr);
            inv_ratios[idx] = if let Some(prev) = staged {
                inv_ratios[prev]
            } else {
                let max_w_l2 = if shard.in_is_16 {
                    wave[idx..]
                        .iter()
                        .filter(|p| p.in_ddr_addr == addr)
                        .map(|p| p.max_w_l2)
                        .fold(0.0, f32::max)
                } else {
                    0.0
                };
                let (inv_ratio, dma_res) = {
                    let threads = self.dma_threads;
                    let in_buf = self.in_buf_for_len(shard.in_bytes)?;
                    let dst = &mut in_buf.as_mut_slice()[..shard.in_bytes];
                    let t_quant = Instant::now();
                    let inv_ratio = if shard.w6 {
                        quantize_input_dynamic_a16_w6(
                            &input[..shard.k],
                            shard.in_scale,
                            max_w_l2,
                            dst,
                        )
                    } else if shard.in_is_16 {
                        // Use one input and one accumulator guard for every shard reading this address.
                        quantize_input_dynamic_a16(&input[..shard.k], shard.in_scale, max_w_l2, dst)
                    } else {
                        quantize_input_dynamic(input, shard.in_scale, dst)
                    };
                    counters.quant_since(t_quant);
                    let t_io = Instant::now();
                    let res = arena_write(in_buf, addr, shard.in_bytes, threads);
                    let t_end = counters.dma_in_since(t_io);
                    trace.dma_in(t_io, t_end, shard.in_bytes);
                    (inv_ratio, res)
                };
                if let Err(e) = dma_res {
                    let msg = format!("{}: input DMA write failed: {e}", shard.name);
                    self.mark_aborted(msg.clone());
                    e.resume_panic();
                    return Err(ExtRuntimeError::Validation(msg));
                }
                inv_ratio
            };
            if matches!(shard.exec_mode, CoreMode::Global4 | CoreMode::Global8) {
                for &(seq, ref boot) in &shard.imem_boots {
                    let imem_addr = core_seq_to_imem_addr(seq).expect("global core IMEM");
                    imem_writes.push((imem_addr, boot.as_slice()));
                    if seq == 0 || seq == 5 {
                        core_mask |= 1u32 << seq;
                    }
                }
            } else {
                let seq = LOCAL_CORES[idx];
                let imem_addr = core_seq_to_imem_addr(seq).expect("local core IMEM");
                imem_writes.push((imem_addr, shard.imem_boots[0].1.as_slice()));
                core_mask |= 1u32 << seq;
            }
        }
        let t_io = Instant::now();
        self.upload_imem_batch(dev, &imem_writes)?;
        let t_end = counters.imem_since(t_io);
        trace.imem(t_io, t_end);
        Ok((core_mask, inv_ratios))
    }

    fn read_wave_output(
        &mut self,
        wave: &[ResidentSubgraph],
        trace: &mut impl DispatchRecorder,
    ) -> Result<Option<WaveRead>> {
        if !self.shared_io_enabled {
            return Ok(None);
        }
        let start = wave[0].out_ddr_addr;
        let mut end = start;
        for shard in wave {
            if shard.out_ddr_addr < end {
                return Ok(None);
            }
            let Some(shard_end) = shard.out_ddr_addr.checked_add(shard.out_bytes as u64) else {
                return Ok(None);
            };
            end = shard_end;
        }
        let Ok(len) = usize::try_from(end - start) else {
            return Ok(None);
        };
        if len > self.out_pin.len() {
            return Ok(None);
        }
        let t_io = Instant::now();
        let dma_res = {
            let threads = self.dma_threads;
            let (buf, exact_len) = self.out_buf_for_len(len)?;
            arena_read(buf, start, len, threads).map(|()| exact_len)
        };
        let t_end = self.counters.dma_out_since(t_io);
        trace.dma_out(t_io, t_end, len);
        match dma_res {
            Ok(exact_len) => Ok(Some(WaveRead { start, exact_len })),
            Err(e) => {
                let msg = format!("{}: wave output DMA read failed: {e}", wave[0].name);
                self.mark_aborted(msg.clone());
                e.resume_panic();
                Err(ExtRuntimeError::Validation(msg))
            }
        }
    }

    fn read_shard_output(
        &mut self,
        shard: &ResidentSubgraph,
        wave_read: Option<WaveRead>,
        trace: &mut impl DispatchRecorder,
    ) -> Result<&[u8]> {
        let out_cap = self.out_pin.len();
        let data = if let Some(wr) = wave_read {
            // read_wave_output checked the span and each address in the wave.
            let slice = match wr.exact_len {
                Some(len) => self
                    .out_exact_pins
                    .get(&len)
                    .map(PinnedHostBuffer::as_slice)
                    .unwrap_or_else(|| self.out_pin.as_slice()),
                None => self.out_pin.as_slice(),
            };
            shard
                .out_ddr_addr
                .checked_sub(wr.start)
                .and_then(|d| usize::try_from(d).ok())
                .and_then(|off| slice.get(off..))
        } else if shard.out_bytes <= out_cap {
            let t_io = Instant::now();
            let dma_res = {
                let threads = self.dma_threads;
                let (buf, exact_len) = self.out_buf_for_len(shard.out_bytes)?;
                arena_read(buf, shard.out_ddr_addr, shard.out_bytes, threads).map(|()| exact_len)
            };
            let t_end = self.counters.dma_out_since(t_io);
            trace.dma_out(t_io, t_end, shard.out_bytes);
            let exact_len = match dma_res {
                Ok(el) => el,
                Err(e) => {
                    let msg = format!("{}: output DMA read failed: {e}", shard.name);
                    self.mark_aborted(msg.clone());
                    e.resume_panic();
                    return Err(ExtRuntimeError::Validation(msg));
                }
            };
            Some(match exact_len {
                Some(len) => self
                    .out_exact_pins
                    .get(&len)
                    .map(PinnedHostBuffer::as_slice)
                    .unwrap_or_else(|| self.out_pin.as_slice()),
                None => self.out_pin.as_slice(),
            })
        } else {
            None
        };
        data.and_then(|data| data.get(..shard.out_bytes))
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "{}: output range exceeds SharedIoArena out_pin capacity {out_cap}",
                    shard.name,
                ))
            })
    }

    fn validate_pin_capacity_batched(
        &self,
        shards: &[ResidentSubgraph],
        m_rows: usize,
    ) -> Result<()> {
        for shard in shards {
            let var = shard.variant_for_rows(m_rows).ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "{}: missing batched prefill variant for rows={m_rows}",
                    shard.name
                ))
            })?;
            for (pin, len, cap) in [
                ("in_pin", var.in_bytes, self.in_pin.len()),
                ("out_pin", var.out_bytes, self.out_pin.len()),
            ] {
                if len > cap {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{}: batched transfer length {len} (rows={m_rows}) exceeds SharedIoArena {pin} capacity {cap}",
                        shard.name
                    )));
                }
            }
        }
        Ok(())
    }

    fn stage_wave_batched(
        &mut self,
        dev: &dyn AriesDevice,
        wave: &[ResidentSubgraph],
        m_rows: usize,
        rows_valid: usize,
        x_rows: &[f32],
        trace: &mut impl DispatchRecorder,
    ) -> Result<(u32, Vec<Vec<f32>>)> {
        let counters = self.counters.clone();
        let mut inv_ratios: Vec<Vec<f32>> = Vec::with_capacity(wave.len());
        let mut row_major_scratch = Vec::new();
        let mut imem_writes: Vec<(u64, &[u8])> = Vec::with_capacity(wave.len().max(2));
        for (idx, shard) in wave.iter().enumerate() {
            let var = shard.variant_for_rows(m_rows).ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "{}: missing batched prefill variant for rows={m_rows}",
                    shard.name
                ))
            })?;
            let addr = shard.in_ddr_addr;
            let staged = wave[..idx].iter().position(|p| p.in_ddr_addr == addr);
            let ratios = if let Some(prev) = staged {
                inv_ratios[prev].clone()
            } else {
                let max_w_l2 = if shard.in_is_16 {
                    wave[idx..]
                        .iter()
                        .filter(|p| p.in_ddr_addr == addr)
                        .map(|p| p.max_w_l2)
                        .fold(0.0, f32::max)
                } else {
                    0.0
                };
                let (ratios, dma_res) = {
                    let threads = self.dma_threads;
                    let in_buf = self.in_buf_for_len(var.in_bytes)?;
                    let dst = &mut in_buf.as_mut_slice()[..var.in_bytes];
                    let t_quant = Instant::now();
                    let ratios = stage_batched_rows_into(
                        shard,
                        var,
                        rows_valid,
                        x_rows,
                        max_w_l2,
                        dst,
                        &mut row_major_scratch,
                    );
                    counters.quant_since(t_quant);
                    let t_io = Instant::now();
                    let res = arena_write(in_buf, addr, var.in_bytes, threads);
                    let t_end = counters.dma_in_since(t_io);
                    trace.dma_in(t_io, t_end, var.in_bytes);
                    (ratios, res)
                };
                if let Err(e) = dma_res {
                    let msg = format!(
                        "{}: batched(M={m_rows}) input DMA write failed: {e}",
                        shard.name
                    );
                    self.mark_aborted(msg.clone());
                    e.resume_panic();
                    return Err(ExtRuntimeError::Validation(msg));
                }
                ratios
            };
            inv_ratios.push(ratios);
        }
        let core_mask = batched_wave_imem_writes(wave, m_rows, 0, &mut imem_writes)?;
        let t_io = Instant::now();
        self.upload_imem_batch(dev, &imem_writes)?;
        let t_end = counters.imem_since(t_io);
        trace.imem(t_io, t_end);
        Ok((core_mask, inv_ratios))
    }

    fn read_wave_output_batched(
        &mut self,
        wave: &[ResidentSubgraph],
        m_rows: usize,
        trace: &mut impl DispatchRecorder,
    ) -> Result<Option<WaveRead>> {
        if !self.shared_io_enabled {
            return Ok(None);
        }
        let start = wave[0].out_ddr_addr;
        let mut end = start;
        for shard in wave {
            let Some(var) = shard.variant_for_rows(m_rows) else {
                return Ok(None);
            };
            if shard.out_ddr_addr < end {
                return Ok(None);
            }
            let Some(shard_end) = shard.out_ddr_addr.checked_add(var.out_bytes as u64) else {
                return Ok(None);
            };
            end = shard_end;
        }
        let Ok(len) = usize::try_from(end - start) else {
            return Ok(None);
        };
        if len > self.out_pin.len() {
            return Ok(None);
        }
        let t_io = Instant::now();
        let dma_res = {
            let threads = self.dma_threads;
            let (buf, exact_len) = self.out_buf_for_len(len)?;
            arena_read(buf, start, len, threads).map(|()| exact_len)
        };
        let t_end = self.counters.dma_out_since(t_io);
        trace.dma_out(t_io, t_end, len);
        match dma_res {
            Ok(exact_len) => Ok(Some(WaveRead { start, exact_len })),
            Err(e) => {
                let msg = format!(
                    "{}: batched(M={m_rows}) wave output DMA read failed: {e}",
                    wave[0].name
                );
                self.mark_aborted(msg.clone());
                e.resume_panic();
                Err(ExtRuntimeError::Validation(msg))
            }
        }
    }

    fn read_shard_output_batched(
        &mut self,
        shard: &ResidentSubgraph,
        var: &BatchedVariant,
        wave_read: Option<WaveRead>,
        trace: &mut impl DispatchRecorder,
    ) -> Result<&[u8]> {
        let out_cap = self.out_pin.len();
        let data = if let Some(wr) = wave_read {
            let slice = match wr.exact_len {
                Some(len) => self
                    .out_exact_pins
                    .get(&len)
                    .map(PinnedHostBuffer::as_slice)
                    .unwrap_or_else(|| self.out_pin.as_slice()),
                None => self.out_pin.as_slice(),
            };
            shard
                .out_ddr_addr
                .checked_sub(wr.start)
                .and_then(|d| usize::try_from(d).ok())
                .and_then(|off| slice.get(off..))
        } else if var.out_bytes <= out_cap {
            let t_io = Instant::now();
            let dma_res = {
                let threads = self.dma_threads;
                let (buf, exact_len) = self.out_buf_for_len(var.out_bytes)?;
                arena_read(buf, shard.out_ddr_addr, var.out_bytes, threads).map(|()| exact_len)
            };
            let t_end = self.counters.dma_out_since(t_io);
            trace.dma_out(t_io, t_end, var.out_bytes);
            let exact_len = match dma_res {
                Ok(el) => el,
                Err(e) => {
                    let msg = format!("{}: batched output DMA read failed: {e}", shard.name);
                    self.mark_aborted(msg.clone());
                    e.resume_panic();
                    return Err(ExtRuntimeError::Validation(msg));
                }
            };
            Some(match exact_len {
                Some(len) => self
                    .out_exact_pins
                    .get(&len)
                    .map(PinnedHostBuffer::as_slice)
                    .unwrap_or_else(|| self.out_pin.as_slice()),
                None => self.out_pin.as_slice(),
            })
        } else {
            None
        };
        data.and_then(|data| data.get(..var.out_bytes))
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "{}: batched output range ({} B) exceeds SharedIoArena out_pin capacity {out_cap}",
                    shard.name,
                    var.out_bytes,
                ))
            })
    }
}

/// Append the IMEM bootstrap writes of one batched wave (variant `m_rows`) and return the
/// dispatch core mask. Every shard must have a variant for `m_rows`; slot 1 also needs its
/// second-slot boots.
fn batched_wave_imem_writes<'a>(
    wave: &'a [ResidentSubgraph],
    m_rows: usize,
    slot: usize,
    imem_writes: &mut Vec<(u64, &'a [u8])>,
) -> Result<u32> {
    let mut core_mask = 0u32;
    for (idx, shard) in wave.iter().enumerate() {
        let var = shard.variant_for_rows(m_rows).ok_or_else(|| {
            ExtRuntimeError::Validation("no batched variant for these rows".into())
        })?;
        let boots = match slot {
            0 => &var.imem_boots,
            _ => var.slot1_boots.as_ref().ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "{}[prefill_m{m_rows}]: no second-slot boots",
                    shard.name
                ))
            })?,
        };
        if matches!(shard.exec_mode, CoreMode::Global4 | CoreMode::Global8) {
            for &(seq, ref boot) in boots {
                let imem_addr = core_seq_to_imem_addr(seq).expect("global core IMEM");
                imem_writes.push((imem_addr, boot.as_slice()));
                if seq == 0 || seq == 5 {
                    core_mask |= 1u32 << seq;
                }
            }
        } else {
            let seq = LOCAL_CORES[idx];
            let imem_addr = core_seq_to_imem_addr(seq).expect("local core IMEM");
            imem_writes.push((imem_addr, boots[0].1.as_slice()));
            core_mask |= 1u32 << seq;
        }
    }
    Ok(core_mask)
}

struct TraceVariant {
    name: String,
    id: u32,
}

impl From<&aries_mxq::InstructionVariant> for TraceVariant {
    fn from(variant: &aries_mxq::InstructionVariant) -> Self {
        Self {
            name: variant.name.clone(),
            id: variant.variant_idx,
        }
    }
}

struct BatchedVariant {
    trace_variant: Option<TraceVariant>,
    rows: usize,
    input_layout: GemmInputLayout,
    output_layout: GemmOutputLayout,
    k_super_lim: usize,
    in_row_bytes: usize,
    out_row_bytes: usize,
    in_bytes: usize,
    out_bytes: usize,
    imem_boots: Vec<(usize, Vec<u8>)>,
    /// IMEM boots of this variant's second-slot copy (see [`attach_second_slot`]): the same
    /// streams with the input and output pointed at the arena's second slot.
    slot1_boots: Option<Vec<(usize, Vec<u8>)>>,
}

struct ResidentSubgraph {
    name: String,
    one_row_variant: Option<TraceVariant>,
    exec_mode: CoreMode,
    /// The selected M=1 program can use fewer cores than its MXQv8 carrier.
    decode_exec_mode: CoreMode,
    /// Logical input width; a W6 subgraph's device input holds `2k` channels `[4q ; q]`.
    k: usize,
    /// W6 planes (`@MMA.mxcc_sim.w6_planes_v1`): A16 codes `|q| <= 8159`, input `[4q ; q]`.
    w6: bool,
    n: usize,
    in_is_16: bool,
    out_is_16: bool,
    in_bytes: usize,
    out_bytes: usize,
    max_w_l2: f32,
    in_scale: f32,
    out_scales: Vec<f32>,
    _ddr: Vec<DdrAllocation>,
    in_ddr_addr: u64,
    out_ddr_addr: u64,
    imem_boots: Vec<(usize, Vec<u8>)>,
    prefill_variants: Vec<BatchedVariant>,
    cpu_sim: Option<CpuSimLinear>,
    mxq_header: aries_mxq::MxqHeader,
    /// Where each compiled bank landed, kept so a second-slot copy relocates exactly as the load.
    bank_windows: [Option<BankWindow>; ARIES_MAX_DDR_BANKS],
    in_compiled: u64,
    out_compiled: u64,
    /// The arena's second `(input, output)` slot, once [`attach_second_slot`] has run.
    slot1_io: Option<(u64, u64)>,
    _slot1_ddr: Vec<DdrAllocation>,
}

impl ResidentSubgraph {
    #[inline]
    fn dequant_m1(&self, raw: &[u8], inv_ratio: f32, output: &mut [f32]) {
        if self.out_is_16 {
            dequant_o16_into(raw, self.n, &self.out_scales, inv_ratio, output);
        } else {
            dequant_into(raw, &self.out_scales, inv_ratio, output);
        }
    }

    fn max_in_bytes(&self) -> usize {
        self.prefill_variants
            .iter()
            .map(|v| v.in_bytes)
            .fold(self.in_bytes, usize::max)
    }

    fn max_out_bytes(&self) -> usize {
        self.prefill_variants
            .iter()
            .map(|v| v.out_bytes)
            .fold(self.out_bytes, usize::max)
    }

    fn variant_for_rows(&self, rows: usize) -> Option<&BatchedVariant> {
        self.prefill_variants.iter().find(|v| v.rows == rows)
    }
}

fn validate_shared_inputs(shards: &[ResidentSubgraph]) -> Result<()> {
    for (idx, shard) in shards.iter().enumerate() {
        if let Some(other) = shards[..idx].iter().find(|other| {
            shard.in_ddr_addr != 0
                && shard.in_ddr_addr == other.in_ddr_addr
                && (shard.in_is_16 != other.in_is_16
                    || shard.w6 != other.w6
                    || shard.k != other.k
                    || shard.in_bytes != other.in_bytes
                    || shard.in_scale.to_bits() != other.in_scale.to_bits())
        }) {
            return Err(ExtRuntimeError::Validation(format!(
                "{} and {}: incompatible inputs at shared input DDR address 0x{:x}",
                other.name, shard.name, shard.in_ddr_addr,
            )));
        }
    }
    Ok(())
}

pub(crate) struct ShardedProj {
    shards: Vec<ResidentSubgraph>,
    shared_io: bool,
}

/// The CPU simulator's decoded tables for one projection shard: everything its arithmetic reads,
/// for checking an external reimplementation bit for bit.
#[derive(Debug, Clone)]
pub struct CpuSimShardTables {
    pub name: String,
    pub k: usize,
    pub n: usize,
    pub w6: bool,
    pub in_is_16: bool,
    pub out_is_16: bool,
    pub in_scale: f32,
    pub out_scales: Vec<f32>,
    pub max_w_l2: f32,
    /// Weight codes `[n, k]` row-major (`[n, 2k]` for W6 planes).
    pub w_q: Vec<i8>,
    pub bias_i24: Vec<i32>,
    pub mult_pos: Vec<u16>,
    pub mult_neg: Vec<u16>,
    pub shift_lo: Vec<u8>,
    pub shift_hi: Vec<u8>,
    pub base_shift_hw: Vec<u8>,
}

impl ShardedProj {
    pub(crate) fn first_header(&self) -> Option<&aries_mxq::MxqHeader> {
        self.shards.first().map(|s| &s.mxq_header)
    }

    /// Whether the A16 guard is shared across the shards of a wave (`shared_io`).
    pub(crate) fn shared_io(&self) -> bool {
        self.shared_io
    }

    /// The CPU simulator's tables of every shard, in output order (`None` off the simulator).
    pub(crate) fn cpu_sim_tables(&self) -> Option<Vec<CpuSimShardTables>> {
        self.shards
            .iter()
            .map(|sh| {
                let sim = sh.cpu_sim.as_ref()?;
                Some(CpuSimShardTables {
                    name: sh.name.clone(),
                    k: sh.k,
                    n: sh.n,
                    w6: sh.w6,
                    in_is_16: sh.in_is_16,
                    out_is_16: sh.out_is_16,
                    in_scale: sh.in_scale,
                    out_scales: sh.out_scales.clone(),
                    max_w_l2: sh.max_w_l2,
                    w_q: sim.w_q.clone(),
                    bias_i24: sim.params.iter().map(|p| p.bias_i24).collect(),
                    mult_pos: sim.params.iter().map(|p| p.mult_pos).collect(),
                    mult_neg: sim.params.iter().map(|p| p.mult_neg).collect(),
                    shift_lo: sim.params.iter().map(|p| p.shift_lo).collect(),
                    shift_hi: sim.params.iter().map(|p| p.shift_hi).collect(),
                    base_shift_hw: sim.params.iter().map(|p| p.base_shift_hw).collect(),
                })
            })
            .collect()
    }

    pub(crate) fn validate_dims(&self, k: usize, n: usize, name: &str) -> Result<()> {
        let mut outputs = 0usize;
        for shard in &self.shards {
            if shard.k != k {
                return Err(ExtRuntimeError::Validation(format!(
                    "{}: input dimension {}, expected {k}",
                    shard.name, shard.k,
                )));
            }
            outputs = checked_dimension(outputs.checked_add(shard.n), name)?;
        }
        if outputs != n {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: output dimension {outputs}, expected {n}",
            )));
        }
        Ok(())
    }

    fn validate_input_dimensions(&self) -> Result<()> {
        if let Some((first, rest)) = self.shards.split_first() {
            for shard in rest {
                if shard.in_is_16 != first.in_is_16 || shard.w6 != first.w6 {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{}: input activation width differs from {}",
                        shard.name, first.name,
                    )));
                }
                if shard.k != first.k {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{}: input dimension {}, expected {} to match {}",
                        shard.name, shard.k, first.k, first.name,
                    )));
                }
            }
        }
        Ok(())
    }

    fn wave_size(&self) -> usize {
        if self
            .shards
            .iter()
            .any(|s| matches!(s.exec_mode, CoreMode::Global4 | CoreMode::Global8))
        {
            1
        } else {
            LOCAL_CORES.len()
        }
    }

    fn validate_buffers(&self, input_len: usize, output_len: usize) -> Result<usize> {
        self.validate_input_dimensions()?;
        for wave in self.shards.chunks(self.wave_size()) {
            validate_shared_inputs(wave)?;
        }
        let total_n = checked_dimension(
            self.shards
                .iter()
                .try_fold(0usize, |n, shard| n.checked_add(shard.n)),
            "projection output",
        )?;
        if output_len < total_n {
            return Err(ExtRuntimeError::Validation(format!(
                "projection output needs {total_n} elements, got {output_len}"
            )));
        }
        for shard in &self.shards {
            if input_len < shard.k {
                return Err(ExtRuntimeError::Validation(format!(
                    "{}: projection input needs {} elements, got {input_len}",
                    shard.name, shard.k
                )));
            }
        }
        Ok(total_n)
    }

    /// Batched variant rows every shard has, in the first shard's order, without allocating.
    fn common_prefill_rows_iter(&self) -> impl Iterator<Item = usize> + '_ {
        let (first, rest) = self
            .shards
            .split_first()
            .map_or((None, &[][..]), |(f, r)| (Some(f), r));
        first
            .into_iter()
            .flat_map(|f| f.prefill_variants.iter())
            .map(|v| v.rows)
            .filter(move |&rows| rest.iter().all(|s| s.variant_for_rows(rows).is_some()))
    }

    pub(crate) fn max_prefill_rows(&self) -> usize {
        self.common_prefill_rows_iter().max().unwrap_or(1)
    }

    #[cfg(test)]
    pub(crate) fn empty_for_test() -> Self {
        Self {
            shards: Vec::new(),
            shared_io: true,
        }
    }
}

fn validate_shared_batched_inputs(shards: &[ResidentSubgraph], m_rows: usize) -> Result<()> {
    for (idx, shard) in shards.iter().enumerate() {
        let Some(var) = shard.variant_for_rows(m_rows) else {
            return Err(ExtRuntimeError::Validation(format!(
                "{}: missing batched prefill variant for rows={m_rows}",
                shard.name
            )));
        };
        if let Some(other) = shards[..idx].iter().find(|other| {
            let other_var = other.variant_for_rows(m_rows);
            shard.in_ddr_addr != 0
                && shard.in_ddr_addr == other.in_ddr_addr
                && other_var.is_none_or(|ov| {
                    var.input_layout != ov.input_layout
                        || var.k_super_lim != ov.k_super_lim
                        || var.in_row_bytes != ov.in_row_bytes
                        || var.in_bytes != ov.in_bytes
                })
        }) {
            return Err(ExtRuntimeError::Validation(format!(
                "{} and {}: incompatible batched inputs (rows={m_rows}) at shared input DDR address 0x{:x}",
                other.name, shard.name, shard.in_ddr_addr,
            )));
        }
    }
    Ok(())
}

fn validate_imem_boots_for_mode(
    name: &str,
    exec_mode: CoreMode,
    imem_boots: &[(usize, Vec<u8>)],
) -> Result<()> {
    for &(seq, ref boot) in imem_boots {
        if boot.is_empty() || (boot.len() & 3) != 0 || boot.len() > ARIES_IMEM_WINDOW_BYTES {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: core seq {seq} IMEM bootstrap length {} B invalid (must be non-empty, 4-byte aligned, <= {ARIES_IMEM_WINDOW_BYTES} B)",
                boot.len()
            )));
        }
    }
    match exec_mode {
        CoreMode::Single if imem_boots.is_empty() => {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: missing 0xFF14 IMEM bootstrap blob"
            )));
        }
        CoreMode::Global4 if !imem_boots.iter().any(|(seq, _)| *seq == 0) => {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: Global4 subgraph missing Cluster-0 Global 0xFF14 bootstrap (seq 0)"
            )));
        }
        CoreMode::Global8
            if !(imem_boots.iter().any(|(seq, _)| *seq == 0)
                && imem_boots.iter().any(|(seq, _)| *seq == 5)) =>
        {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: Global8 subgraph missing Cluster-0/Cluster-1 Global 0xFF14 bootstraps (seq 0 & 5)"
            )));
        }
        _ => {}
    }
    Ok(())
}

const MIN_IMEM_BOOT_BYTES: usize = 64;

#[derive(Debug, Clone, Copy)]
struct Dma2dWord {
    unit: u8,
    src_reg: u8,
    src_stride_reg: u8,
    chunk_len_reg: u8,
    num_lines_reg: u8,
    dst_reg: u8,
    dst_stride_reg: u8,
    bank_src: u8,
    bank_dst: u8,
}

fn decode_dma_2d_word(hi: u32, lo: u32) -> Option<Dma2dWord> {
    if (hi >> 24) != 0x0c || (lo & 0x0001_0000) != 0 {
        return None;
    }
    let bank_src = ((lo >> 8) & 0xf) as u8;
    let bank_dst = (lo & 0xf) as u8;
    if bank_src == 0 && bank_dst == 0 {
        return None;
    }
    let unit = ((hi >> 21) & 0x7) as u8;
    let src_reg = ((hi >> 15) & 0x3f) as u8;
    let src_stride_reg = ((hi >> 9) & 0x3f) as u8;
    let chunk_len_reg = ((hi >> 3) & 0x3f) as u8;
    let num_lines_reg = (((hi & 0x7) << 3) | (lo >> 29)) as u8;
    let dst_reg = ((lo >> 23) & 0x3f) as u8;
    let dst_stride_reg = ((lo >> 17) & 0x3f) as u8;
    Some(Dma2dWord {
        unit,
        src_reg,
        src_stride_reg,
        chunk_len_reg,
        num_lines_reg,
        dst_reg,
        dst_stride_reg,
        bank_src,
        bank_dst,
    })
}

/// One `DMA_2D` an instruction stream executes, with the register values it executes with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TracedDma {
    word: usize,
    unit: u8,
    bank_src: u8,
    bank_dst: u8,
    src: Option<u32>,
    dst: Option<u32>,
    src_stride: Option<u32>,
    dst_stride: Option<u32>,
    chunk_len: Option<u32>,
    num_lines: Option<u32>,
}

/// Write `v` to register `reg`; `r0` and `r1` stay constant.
fn set_reg(r: &mut [Option<u32>; 64], reg: usize, v: Option<u32>) {
    if reg > 1 {
        r[reg] = v;
    }
}

/// What a traced stream is, which sets where it starts and how it may end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamRole {
    /// IMEM bootstrap: starts at word 0 and ends after it has loaded its stream over itself
    /// (a DMA into the core's IMEM base, then a fence); the next word then comes from the
    /// loaded stream.
    Boot,
    /// Global-core controller or local GEMM stream, traced from `entry` until it halts.
    Stream { entry: usize },
}

/// IMEM bases a bootstrap loads its stream into (global core, local core 0).
const IMEM_SELF_BASES: [u32; 2] = [0x0880_0000, 0x0080_0000];
/// On-chip completion doorbell a local core writes with the bit-16 DMA form.
const SRAM_DONE_DOORBELL: u32 = 0x0081_ffc0;

/// Execute `data` as the NPU would and list every `DMA_2D` with its operands; `Ok` also returns
/// the word after the last one executed. The trace fails closed: an opcode whose register
/// effects are not modelled, a branch it cannot resolve, a revisited word in a bootstrap, a
/// `DMA` control form it does not know, or a stream that does not end the way `role` requires
/// fails the trace, so a caller that needs it refuses what it cannot see.
///
/// Modelled: `MOVI` (`0x20`), `MOVI_PAIR` (`0x24`), `MOV_REG` (`0x2e`), `ALU_IMM` (`0x48` add,
/// shl, shr, mul, and; `0x49` sub), `ALU_REG` (`0x4c` add, mul; `0x4d` sub), `CTRL_77`
/// (`r[hi & 63] = lo`), `BRANCH` (`0x68`, `NOP_STALL` = `0x6800_0040_0000_0000`), `BEQ`/`BLT`
/// (`0x6a`/`0x6b`) and `HALT` (`0x7c`). Known not to write registers: `DYN_DEP`, `DEP`,
/// `SRAM_08`, `MAC`/`VEC`/`SFU_EXEC`, `FENCE`, `GLOBAL_70`. Of the bit-16 `DMA` forms only
/// `DMA_SYNC`, the local doorbell (to [`SRAM_DONE_DOORBELL`]), the global doorbell and the
/// global sync helper are accepted; none touches DDR. A `DMA` with both banks on chip is not a
/// DDR access and is not listed. Registers other than `r0 = 0` and `r1 = 1` start unknown.
fn trace_stream_dmas(
    data: &[u8],
    role: StreamRole,
) -> std::result::Result<(Vec<TracedDma>, usize), String> {
    if !data.len().is_multiple_of(8) {
        return Err(format!("{} B is not whole words", data.len()));
    }
    let words = data.as_chunks::<8>().0;
    let n = words.len();
    let mut r: [Option<u32>; 64] = [None; 64];
    r[0] = Some(0);
    r[1] = Some(1);
    let mut out = Vec::new();
    let mut pc = match role {
        StreamRole::Boot => 0,
        StreamRole::Stream { entry } => entry,
    };
    let mut visited = vec![false; n];
    let mut self_loaded = false;
    let mut steps = 0usize;
    let jump = |lo: u32| -> std::result::Result<usize, String> {
        let t = lo as usize / 8;
        if lo & 7 != 0 || t >= n {
            Err(format!("branch target 0x{lo:x} outside the stream"))
        } else {
            Ok(t)
        }
    };
    loop {
        if pc >= n {
            return Err(format!("runs past the end of the stream ({n} words)"));
        }
        steps += 1;
        if steps > 200_000 {
            return Err("trace exceeds 200000 steps".into());
        }
        if role == StreamRole::Boot {
            if visited[pc] {
                return Err(format!("bootstrap revisits word {pc}"));
            }
            visited[pc] = true;
        }
        let w = &words[pc];
        let lo = u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        let hi = u32::from_le_bytes([w[4], w[5], w[6], w[7]]);
        let op = hi >> 24;
        let rd = (hi & 0x3f) as usize;
        let rs_i = ((hi >> 6) & 0x3f) as usize;
        match op {
            // MAC_EXEC, VEC_EXEC, SFU_EXEC read registers only.
            0x10..=0x1b => pc += 1,
            0x00 | 0x02 | 0x04 | 0x05 | 0x06 | 0x08 | 0x70 => pc += 1,
            0x6c => {
                pc += 1;
                if role == StreamRole::Boot && self_loaded {
                    return Ok((out, pc));
                }
            }
            0x20 => {
                set_reg(&mut r, rd, Some(lo));
                pc += 1;
            }
            0x24 => {
                set_reg(&mut r, rs_i, Some(lo >> 16));
                set_reg(&mut r, rd, Some(lo & 0xffff));
                pc += 1;
            }
            0x2e => {
                let v = r[((lo >> 26) & 0x3f) as usize];
                set_reg(&mut r, rd, v);
                pc += 1;
            }
            0x48 => {
                let sub = (hi >> 20) & 0xf;
                if !matches!(sub, 0x0 | 0x1 | 0x2 | 0x4 | 0x8 | 0x9 | 0xa) {
                    return Err(format!(
                        "ALU_IMM sub-op 0x{sub:x} at word {pc} not modelled"
                    ));
                }
                let v = r[rs_i].map(|x| match sub {
                    0x0 | 0x1 => x.wrapping_add(lo),
                    0x2 => x.wrapping_shl(lo & 31),
                    0x4 => x.wrapping_shr(lo & 31),
                    0x8 | 0x9 => x.wrapping_mul(lo),
                    _ => x & lo,
                });
                set_reg(&mut r, rd, v);
                pc += 1;
            }
            0x49 => {
                let v = r[rs_i].map(|x| x.wrapping_sub(lo));
                set_reg(&mut r, rd, v);
                pc += 1;
            }
            0x4c | 0x4d => {
                let (a, b) = (r[rs_i], r[((hi >> 12) & 0x3f) as usize]);
                let v = match (op, (hi >> 18) & 0x3f, a, b) {
                    (0x4c, 0x00, Some(a), Some(b)) => Some(a.wrapping_add(b)),
                    (0x4c, 0x20, Some(a), Some(b)) => Some(a.wrapping_mul(b)),
                    (0x4d, _, Some(a), Some(b)) => Some(a.wrapping_sub(b)),
                    (0x4c, 0x00 | 0x20, _, _) | (0x4d, _, _, _) => None,
                    _ => return Err(format!("ALU_REG sub-op at word {pc} not modelled")),
                };
                set_reg(&mut r, rd, v);
                pc += 1;
            }
            0x77 => {
                set_reg(&mut r, rd, Some(lo));
                pc += 1;
            }
            0x68 if hi & 0x00ff_ffff == 0x40 && lo == 0 => pc += 1,
            0x68 if hi & 0x00ff_ffff == 0 => pc = jump(lo)?,
            0x6a | 0x6b => {
                let (Some(a), Some(b)) = (r[rs_i], r[rd]) else {
                    return Err(format!("branch at word {pc} on an unknown register"));
                };
                let taken = if op == 0x6a { a == b } else { a < b };
                pc = if taken { jump(lo)? } else { pc + 1 };
            }
            0x7c => {
                if role == StreamRole::Boot {
                    return Err(format!(
                        "bootstrap halts at word {pc} without loading a stream"
                    ));
                }
                return Ok((out, pc + 1));
            }
            0x0c if lo & 0x0001_0000 != 0 => {
                let sync = hi & 0x001f_ffff == 0 && matches!(lo, 0x0001_0000 | 0x0001_0001);
                // Only the destination register field (bits 23-28) may vary.
                let local_bell = hi == 0x0c20_0000
                    && lo & !(0x3f << 23) == 0x0001_0800
                    && r[((lo >> 23) & 0x3f) as usize] == Some(SRAM_DONE_DOORBELL);
                let global_bell = hi == 0x0c00_0000 && lo == 0x0101_0801;
                let global_sync = hi == 0x0c00_0410 && lo == 0x2005_0001;
                if !(sync || local_bell || global_bell || global_sync) {
                    return Err(format!(
                        "DMA control word {hi:08x}_{lo:08x} at word {pc} not decoded"
                    ));
                }
                pc += 1;
            }
            0x0c => {
                if let Some(d) = decode_dma_2d_word(hi, lo) {
                    let t = TracedDma {
                        word: pc,
                        unit: d.unit,
                        bank_src: d.bank_src,
                        bank_dst: d.bank_dst,
                        src: r[d.src_reg as usize],
                        dst: r[d.dst_reg as usize],
                        src_stride: r[d.src_stride_reg as usize],
                        dst_stride: r[d.dst_stride_reg as usize],
                        chunk_len: r[d.chunk_len_reg as usize],
                        num_lines: r[d.num_lines_reg as usize],
                    };
                    if role == StreamRole::Boot
                        && t.bank_dst == 1
                        && t.dst.is_some_and(|a| IMEM_SELF_BASES.contains(&a))
                    {
                        self_loaded = true;
                    }
                    out.push(t);
                }
                pc += 1;
            }
            _ => {
                return Err(format!(
                    "opcode 0x{op:02x} at word {pc} ({hi:08x}_{lo:08x}) not modelled"
                ));
            }
        }
    }
}

/// DDR extent `[start, end)` one side of a DMA touches, or `None` for an on-chip side (bank
/// nibble below 8). DDR bank `b` is nibble `8 + b`; the address is the offset in that bank.
fn traced_ddr_extent(
    bank: u8,
    base: Option<u32>,
    stride: Option<u32>,
    chunk_len: Option<u32>,
    num_lines: Option<u32>,
) -> std::result::Result<Option<(u64, u64)>, String> {
    if bank < 8 {
        return Ok(None);
    }
    let b = usize::from(bank - 8);
    if b >= ARIES_MAX_DDR_BANKS {
        return Err(format!(
            "DDR bank nibble {bank} beyond the {ARIES_MAX_DDR_BANKS} banks"
        ));
    }
    let (Some(base), Some(stride), Some(len), Some(lines)) = (base, stride, chunk_len, num_lines)
    else {
        return Err(format!(
            "DDR bank {b} operand comes from an unknown register"
        ));
    };
    let ddr_bank_start = ARIES_DRAM_BASE + b as u64 * BANK_STRIDE;
    let start = ddr_bank_start + u64::from(base);
    if len == 0 || lines == 0 {
        return Ok(Some((start, start)));
    }
    let end = u64::from(lines - 1)
        .checked_mul(u64::from(stride))
        .and_then(|x| x.checked_add(u64::from(base)))
        .and_then(|x| x.checked_add(u64::from(len)))
        .filter(|&x| x <= BANK_STRIDE)
        .ok_or_else(|| format!("DDR bank {b} extent leaves the bank"))?;
    Ok(Some((start, ddr_bank_start + end)))
}

/// Compare the DMAs a slot-0 stream and its second-slot copy execute. They must be the same
/// transfers in the same order; a DDR extent inside a moved slot-0 region (`(start, end,
/// slot-1 start)`) must move to the same offset of its slot-1 counterpart, one that straddles a
/// region is refused, and any other DDR extent must stay the same and may not reach an
/// instruction stream in `streams` (code that was not moved still runs with the slot-0 I/O).
/// No slot-0 extent may reach `slot1` (the second slot's I/O and stream copies), so slot-1
/// transfers beside a slot-0 dispatch never race it, and no store outside the I/O may reach
/// code. `moved` lists the input slot first, then the output slot, then the streams.
fn check_slot1_trace(
    label: &str,
    orig: &[TracedDma],
    copy: &[TracedDma],
    moved: &[(u64, u64, u64)],
    streams: &[(u64, u64)],
    slot1: &[(u64, u64)],
) -> Result<()> {
    let fail = |m: String| Err(ExtRuntimeError::Validation(format!("{label}: {m}")));
    if orig.len() != copy.len() {
        return fail(format!(
            "{} DMAs against {} in slot 0",
            copy.len(),
            orig.len()
        ));
    }
    for (o, c) in orig.iter().zip(copy) {
        let w = o.word;
        if (
            o.word,
            o.unit,
            o.chunk_len,
            o.num_lines,
            o.src_stride,
            o.dst_stride,
        ) != (
            c.word,
            c.unit,
            c.chunk_len,
            c.num_lines,
            c.src_stride,
            c.dst_stride,
        ) {
            return fail(format!("DMA at word {w} changes shape in the copy"));
        }
        for (is_dst, bo, ao, so, bc, ac) in [
            (false, o.bank_src, o.src, o.src_stride, c.bank_src, c.src),
            (true, o.bank_dst, o.dst, o.dst_stride, c.bank_dst, c.dst),
        ] {
            let ext = |bank, base| {
                traced_ddr_extent(bank, base, so, o.chunk_len, o.num_lines)
                    .map_err(|m| ExtRuntimeError::Validation(format!("{label} word {w}: {m}")))
            };
            match (ext(bo, ao)?, ext(bc, ac)?) {
                (None, None) if (bo, ao) == (bc, ac) => {}
                (Some(eo), Some(ec)) => {
                    // Narrowed scope (review R4-2): no DMA may write into code, slot 0's or any
                    // copy's, so a verified copy cannot change before it runs. A store inside
                    // the slot-0 I/O (`moved[0..2]`, the input and output slots) is data.
                    let io_store = moved
                        .iter()
                        .take(2)
                        .any(|&(s, e, _)| eo.0 >= s && eo.1 <= e);
                    if is_dst
                        && !io_store
                        && streams
                            .iter()
                            .chain(slot1.iter())
                            .any(|&(s, e)| (eo.0 < e && s < eo.1) || (ec.0 < e && s < ec.1))
                    {
                        return fail(format!(
                            "DMA at word {w} stores into a code region at 0x{:010x}",
                            eo.0
                        ));
                    }
                    if slot1.iter().any(|&(s, e)| eo.0 < e && s < eo.1) {
                        return fail(format!(
                            "slot-0 DMA at word {w} reaches second-slot memory at 0x{:010x}",
                            eo.0
                        ));
                    }
                    if let Some(&(s, _, n)) =
                        moved.iter().find(|&&(s, e, _)| eo.0 >= s && eo.1 <= e)
                    {
                        let want = (n + (eo.0 - s), n + (eo.1 - s));
                        if ec != want {
                            return fail(format!(
                                "DMA at word {w} reaches 0x{:010x}, expected the slot-1 0x{:010x}",
                                ec.0, want.0
                            ));
                        }
                    } else if moved.iter().any(|&(s, e, _)| eo.0 < e && s < eo.1) {
                        return fail(format!(
                            "DMA at word {w} straddles a moved region at 0x{:010x}",
                            eo.0
                        ));
                    } else if ec != eo {
                        return fail(format!(
                            "DMA at word {w} moves 0x{:010x} outside the moved regions",
                            eo.0
                        ));
                    } else if streams.iter().any(|&(s, e)| ec.0 < e && s < ec.1) {
                        return fail(format!(
                            "DMA at word {w} reaches instruction stream 0x{:010x} that was not moved",
                            ec.0
                        ));
                    }
                }
                _ => return fail(format!("DMA at word {w} changes its memory in the copy")),
            }
        }
    }
    Ok(())
}

fn validate_strided_ddr_bounds(
    base: u32,
    stride: u32,
    chunk_len: u32,
    num_lines: u32,
    win_start: u64,
    win_limit: u64,
    label: &str,
) -> Result<u64> {
    if chunk_len == 0 || num_lines == 0 {
        return Err(ExtRuntimeError::Validation(format!(
            "{label}: zero transfer length (chunk_len={chunk_len}, num_lines={num_lines})"
        )));
    }
    let last_step = u64::from(num_lines - 1)
        .checked_mul(u64::from(stride))
        .ok_or_else(|| ExtRuntimeError::Validation(format!("{label}: stride*lines overflows")))?;
    let last_start = u64::from(base).checked_add(last_step).ok_or_else(|| {
        ExtRuntimeError::Validation(format!("{label}: strided address overflows"))
    })?;
    let last_end = last_start
        .checked_add(u64::from(chunk_len))
        .ok_or_else(|| ExtRuntimeError::Validation(format!("{label}: strided end overflows")))?;
    if last_end > u64::from(u32::MAX) + 1 {
        return Err(ExtRuntimeError::Validation(format!(
            "{label}: strided extent [0x{base:x}..0x{last_end:x}) wraps 32-bit DDR offset"
        )));
    }
    let win_end = win_start.saturating_add(win_limit);
    if u64::from(base) < win_start || last_end > win_end {
        return Err(ExtRuntimeError::Validation(format!(
            "{label}: strided extent [0x{base:x}..0x{last_end:x}) (stride=0x{stride:x}, len={chunk_len}, lines={num_lines}) exceeds window [0x{win_start:x}..0x{win_end:x})"
        )));
    }
    Ok(last_end)
}

fn extract_bootstrap_target_isa(data: &[u8]) -> Option<(u64, u64)> {
    if data.len() < MIN_IMEM_BOOT_BYTES || (data.len() & 7) != 0 {
        return None;
    }
    let mut r = [0u32; 64];
    r[1] = 1;
    for chunk in data.as_chunks::<8>().0 {
        let lo = u32::from_le_bytes(chunk[0..4].try_into().ok()?);
        let hi = u32::from_le_bytes(chunk[4..8].try_into().ok()?);
        match hi >> 24 {
            0x20 => {
                let rd = (hi & 0x3f) as usize;
                if rd > 1 {
                    r[rd] = lo;
                }
            }
            0x24 => {
                let r_hi = ((hi >> 6) & 0x3f) as usize;
                let r_lo = (hi & 0x3f) as usize;
                if r_hi > 1 {
                    r[r_hi] = lo >> 16;
                }
                if r_lo > 1 {
                    r[r_lo] = lo & 0xffff;
                }
            }
            0x0c => {
                if let Some(d) = decode_dma_2d_word(hi, lo)
                    && d.bank_src == 8
                    && (d.bank_dst == 0 || d.bank_dst == 1)
                {
                    let dst = r[d.dst_reg as usize];
                    let chunk_len = r[d.chunk_len_reg as usize];
                    let num_lines = r[d.num_lines_reg as usize];
                    let src_stride = r[d.src_stride_reg as usize];
                    let dst_stride = r[d.dst_stride_reg as usize];
                    if (dst == 0x0880_0000 || dst == 0x0080_0000)
                        && chunk_len > 0
                        && num_lines > 0
                        && (num_lines == 1 || (src_stride == chunk_len && dst_stride == chunk_len))
                    {
                        let ddr_addr = ARIES_DRAM_BASE + u64::from(r[d.src_reg as usize]);
                        let load_bytes = u64::from(chunk_len) * u64::from(num_lines);
                        return Some((ddr_addr, load_bytes));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn extract_controller_local_loads_isa(data: &[u8]) -> Option<[(u64, u64); 4]> {
    if data.is_empty() || (data.len() & 7) != 0 {
        return None;
    }
    let mut r = [0u32; 64];
    r[1] = 1;
    let mut slots: [Option<(u64, u64)>; 4] = [None; 4];
    for chunk in data.as_chunks::<8>().0 {
        let lo = u32::from_le_bytes(chunk[0..4].try_into().ok()?);
        let hi = u32::from_le_bytes(chunk[4..8].try_into().ok()?);
        match hi >> 24 {
            0x20 => {
                let rd = (hi & 0x3f) as usize;
                if rd > 1 {
                    r[rd] = lo;
                }
            }
            0x24 => {
                let r_hi = ((hi >> 6) & 0x3f) as usize;
                let r_lo = (hi & 0x3f) as usize;
                if r_hi > 1 {
                    r[r_hi] = lo >> 16;
                }
                if r_lo > 1 {
                    r[r_lo] = lo & 0xffff;
                }
            }
            0x0c => {
                if let Some(d) = decode_dma_2d_word(hi, lo)
                    && d.unit == 0
                    && d.bank_src == 8
                    && d.bank_dst == 1
                {
                    let dst = r[d.dst_reg as usize];
                    let chunk_len = r[d.chunk_len_reg as usize];
                    let num_lines = r[d.num_lines_reg as usize];
                    let src_stride = r[d.src_stride_reg as usize];
                    let dst_stride = r[d.dst_stride_reg as usize];
                    if (dst & 0x00ff_ffff) == 0x0080_0000
                        && chunk_len > 0
                        && num_lines > 0
                        && (num_lines == 1 || (src_stride == chunk_len && dst_stride == chunk_len))
                    {
                        let core = (dst >> 24) as usize;
                        if core < 4 {
                            let ddr_addr = ARIES_DRAM_BASE + u64::from(r[d.src_reg as usize]);
                            let load_bytes = u64::from(chunk_len) * u64::from(num_lines);
                            slots[core] = Some((ddr_addr, load_bytes));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Some([slots[0]?, slots[1]?, slots[2]?, slots[3]?])
}

#[allow(clippy::too_many_arguments)]
fn verify_local_gemm_stream_geometry(
    name: &str,
    variant_id: u32,
    expected_rows: u64,
    laddr: u64,
    data: &[u8],
    in_ddr_off: u64,
    in_limit: u64,
    out_ddr_off: u64,
    out_limit: u64,
) -> Result<Vec<(u64, u64)>> {
    if data.len() <= 64 || (data.len() & 7) != 0 {
        return Err(ExtRuntimeError::Validation(format!(
            "{name}: variant id={variant_id} local stream 0x{laddr:010x} invalid length {} B",
            data.len()
        )));
    }
    let n_words = data.len() / 8;
    let word_at = |pc: usize| -> (u32, u32) {
        let off = pc * 8;
        let lo = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
        let hi = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap());
        (hi, lo)
    };
    let mut r = [0u32; 64];
    r[1] = 1;
    let mut pc = 8usize;
    let mut mac_count = 0usize;
    let mut in_loads = 0usize;
    let mut out_stores = 0usize;
    let mut out_intervals: Vec<(u64, u64)> = Vec::new();
    let mut halted = false;

    const MAX_STEPS: usize = 200_000;
    for _ in 0..MAX_STEPS {
        if pc >= n_words {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: variant id={variant_id} local stream 0x{laddr:010x} fell past stream end"
            )));
        }
        let (hi, lo) = word_at(pc);
        let op = hi >> 24;
        if (hi >> 26) == 0b00_0100 {
            let flags = (lo & 0xff) as u8;
            if flags != 0x20 {
                let word = (u64::from(hi) << 32) | u64::from(lo);
                let r1_idx = ((word >> 48) & 0x1f) as usize;
                let m_exec = u64::from(r[r1_idx]);
                if m_exec != expected_rows {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: variant id={variant_id} local stream 0x{laddr:010x} executes MAC_EXEC M={m_exec}, expected rows={expected_rows}"
                    )));
                }
                mac_count += 1;
            }
            pc += 1;
            continue;
        }
        match op {
            0x20 => {
                let rd = (hi & 0x3f) as usize;
                if rd > 1 {
                    r[rd] = lo;
                }
                pc += 1;
            }
            0x24 => {
                let r_hi = ((hi >> 6) & 0x3f) as usize;
                let r_lo = (hi & 0x3f) as usize;
                if r_hi > 1 {
                    r[r_hi] = lo >> 16;
                }
                if r_lo > 1 {
                    r[r_lo] = lo & 0xffff;
                }
                pc += 1;
            }
            0x2e => {
                let rd = (hi & 0x3f) as usize;
                let rs = ((lo >> 26) & 0x3f) as usize;
                if rd > 1 {
                    r[rd] = r[rs];
                }
                pc += 1;
            }
            0x48 => {
                let sub = (hi >> 16) & 0xff;
                let rs = ((hi >> 6) & 0x3f) as usize;
                let rd = (hi & 0x3f) as usize;
                if rd > 1 {
                    r[rd] = match sub {
                        0x00 => r[rs].wrapping_add(lo),
                        0x20 => r[rs].wrapping_shl(lo & 31),
                        0x40 => r[rs].wrapping_shr(lo & 31),
                        _ => r[rd],
                    };
                }
                pc += 1;
            }
            0x68 => {
                let target = (lo as usize) / 8;
                if target >= n_words || (lo & 7) != 0 {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: variant id={variant_id} local stream 0x{laddr:010x} invalid BRANCH target 0x{lo:x}"
                    )));
                }
                pc = target;
            }
            0x6a => {
                let ra = ((hi >> 6) & 0x3f) as usize;
                let rb = (hi & 0x3f) as usize;
                if r[ra] == r[rb] {
                    pc = (lo as usize) / 8;
                } else {
                    pc += 1;
                }
            }
            0x6b => {
                let ra = ((hi >> 6) & 0x3f) as usize;
                let rb = (hi & 0x3f) as usize;
                if r[ra] < r[rb] {
                    pc = (lo as usize) / 8;
                } else {
                    pc += 1;
                }
            }
            0x7c => {
                halted = true;
                break;
            }
            0x0c => {
                if let Some(d) = decode_dma_2d_word(hi, lo) {
                    let chunk_len = r[d.chunk_len_reg as usize];
                    let num_lines = r[d.num_lines_reg as usize];
                    if d.unit == 0 && d.bank_src == 8 && d.bank_dst == 0 {
                        let src = r[d.src_reg as usize];
                        let src_stride = r[d.src_stride_reg as usize];
                        let label = format!(
                            "{name}: variant id={variant_id} local stream 0x{laddr:010x} input DMA_LOAD (rows={expected_rows})"
                        );
                        validate_strided_ddr_bounds(
                            src, src_stride, chunk_len, num_lines, in_ddr_off, in_limit, &label,
                        )?;
                        in_loads += 1;
                    } else if d.unit == 5 && d.bank_src == 0 && d.bank_dst == 8 {
                        let dst = r[d.dst_reg as usize];
                        let dst_stride = r[d.dst_stride_reg as usize];
                        let label = format!(
                            "{name}: variant id={variant_id} local stream 0x{laddr:010x} output DMA_STORE (rows={expected_rows})"
                        );
                        let last_end = validate_strided_ddr_bounds(
                            dst,
                            dst_stride,
                            chunk_len,
                            num_lines,
                            out_ddr_off,
                            out_limit,
                            &label,
                        )?;
                        if num_lines > 1 && dst_stride < chunk_len {
                            return Err(ExtRuntimeError::Validation(format!(
                                "{label}: overlapping lines (dst_stride=0x{dst_stride:x} < chunk_len=0x{chunk_len:x}, lines={num_lines})"
                            )));
                        }
                        if num_lines == 1 || dst_stride == chunk_len {
                            out_intervals.push((u64::from(dst), last_end));
                        } else if num_lines > 65_536 {
                            return Err(ExtRuntimeError::Validation(format!(
                                "{label}: non-contiguous line count {num_lines} exceeds verification cap"
                            )));
                        } else {
                            for line in 0..num_lines {
                                let s = u64::from(dst) + u64::from(line) * u64::from(dst_stride);
                                out_intervals.push((s, s + u64::from(chunk_len)));
                            }
                        }
                        out_stores += 1;
                    }
                }
                pc += 1;
            }
            _ => {
                pc += 1;
            }
        }
    }
    if !halted || mac_count == 0 || in_loads == 0 || out_stores == 0 {
        return Err(ExtRuntimeError::Validation(format!(
            "{name}: variant id={variant_id} local stream 0x{laddr:010x} incomplete execution (halted={halted}, mac={mac_count}, in_dma={in_loads}, out_dma={out_stores})"
        )));
    }
    Ok(out_intervals)
}

/// Pre-load verification for MXQv8 `gemm_variants_v1` archives before allocating or writing DDR:
/// enforces unique `@IVG` mode+row matching per variant ID, matching kind-1/kind-2 relocation
/// coverage, complete bootstrap -> controller -> local instruction chain with exact IMEM bases,
/// executable `MAC_EXEC` row-count & `DMA_2D` bounds matching declared `rows`, and disjoint
/// resident DDR blob ranges. Return the selected decode mode for both CpuSim and device loads.
#[allow(clippy::too_many_arguments)]
fn validate_v8_variants_before_load(
    name: &str,
    archive: &MxqArchive,
    bundle: &aries_mxq::SubgraphBundle,
    exec_mode: CoreMode,
    selected_v8_variant: Option<u32>,
    in_compiled: u64,
    out_compiled: u64,
    in_row_padded: usize,
    out_row_padded: usize,
) -> Result<CoreMode> {
    let mut decode_exec_mode = exec_mode;
    let mut active_variant_ids: BTreeSet<u32> = BTreeSet::new();
    if let Some(vid) = selected_v8_variant {
        active_variant_ids.insert(vid);
    }
    if let Some(ref gv) = archive.graph.gemm_variants {
        for v in &gv.variants {
            active_variant_ids.insert(v.id);
        }
    }

    // Verify all resident DDR blobs (static + all active @INB variants) occupy disjoint ranges.
    let mut ddr_ranges: Vec<(usize, u64, u64)> = Vec::new();
    for blob in &bundle.static_blobs {
        if blob.data_len == 0 {
            continue;
        }
        for addr in blob.addrs_for_mode(exec_mode) {
            if addr >= ARIES_DRAM_BASE {
                let rel = addr - ARIES_DRAM_BASE;
                let bank = (rel / BANK_STRIDE) as usize;
                let start = rel % BANK_STRIDE;
                let end = start.checked_add(blob.data_len as u64).ok_or_else(|| {
                    ExtRuntimeError::Validation(format!("{name}: DDR blob range overflow"))
                })?;
                ddr_ranges.push((bank, start, end));
            }
        }
    }
    for blob in &bundle.instruction_blobs {
        if blob.data_len == 0 {
            continue;
        }
        let selected = match blob.variant_id {
            None => true,
            Some(vid) => active_variant_ids.contains(&vid),
        };
        if !selected {
            continue;
        }
        for addr in blob.addrs_for_mode(exec_mode) {
            if addr >= ARIES_DRAM_BASE {
                let rel = addr - ARIES_DRAM_BASE;
                let bank = (rel / BANK_STRIDE) as usize;
                let start = rel % BANK_STRIDE;
                let end = start.checked_add(blob.data_len as u64).ok_or_else(|| {
                    ExtRuntimeError::Validation(format!("{name}: @INB DDR blob range overflow"))
                })?;
                ddr_ranges.push((bank, start, end));
            }
        }
    }
    ddr_ranges.sort_unstable();
    for pair in ddr_ranges.windows(2) {
        let (b0, s0, e0) = pair[0];
        let (b1, s1, e1) = pair[1];
        if b0 == b1 && e0 > s1 {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: overlapping resident DDR blobs in bank {b0} ([0x{s0:x}..0x{e0:x}) vs [0x{s1:x}..0x{e1:x}))"
            )));
        }
    }

    if let Some(ref gv) = archive.graph.gemm_variants {
        let decode_var = gv.variants.iter().find(|v| v.rows == 1).ok_or_else(|| {
            ExtRuntimeError::Validation(format!(
                "{name}: gemm_variants_v1 missing decode (rows=1) variant"
            ))
        })?;
        if selected_v8_variant != Some(decode_var.id) {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: @IVG decode variant {selected_v8_variant:?} does not match gemm_variants_v1 rows=1 id={}",
                decode_var.id
            )));
        }
        if decode_var.input_layout != GemmInputLayout::RowMajor
            || decode_var.output_layout != GemmOutputLayout::RowMajor
        {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: gemm_variants_v1 decode (rows=1) variant must use row_major input/output layouts"
            )));
        }

        let mode_tables: Vec<&aries_mxq::ModeVariantTable> = bundle
            .variant_tables
            .iter()
            .filter(|vt| vt.mode == Some(exec_mode))
            .collect();
        if mode_tables.is_empty() {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: @IVG missing mode table for {exec_mode:?}"
            )));
        }

        for v in &gv.variants {
            active_variant_ids.insert(v.id);
            let mut matching_iv = Vec::new();
            for vt in &mode_tables {
                for iv in &vt.variants {
                    if iv.variant_idx == v.id {
                        matching_iv.push(iv);
                    }
                }
            }
            if matching_iv.len() != 1 {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: expected unique @IVG entry for mode={exec_mode:?} variant id={} (rows={}), found {}",
                    v.id,
                    v.rows,
                    matching_iv.len()
                )));
            }
            let iv = matching_iv[0];
            let has_exact_row = iv.conditions.iter().any(|c| {
                c.cond_type == 3 && c.axis == 8193 && c.op == 5 && c.value == v.rows as u64
            });
            if !has_exact_row {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: @IVG variant id={} lacks exact rows={} condition",
                    v.id, v.rows
                )));
            }
            let selected = archive
                .select_variant(exec_mode, v.rows as u64, 0)
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "{name}: @IVG fails to select variant for mode={exec_mode:?} rows={}",
                        v.rows
                    ))
                })?;
            if selected.variant_idx != v.id {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: @IVG selected variant id={} for rows={}, expected id={}",
                    selected.variant_idx, v.rows, v.id
                )));
            }

            let req_in = v.rows.checked_mul(in_row_padded).ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "{name}: variant rows={} input overflow",
                    v.rows
                ))
            })? as u64;
            let req_out = v.rows.checked_mul(out_row_padded).ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "{name}: variant rows={} output overflow",
                    v.rows
                ))
            })? as u64;

            let mut inst_blobs = 0usize;
            let mut inst_by_addr: BTreeMap<u64, &aries_mxq::BlobDesc> = BTreeMap::new();
            let mut boot_entries: Vec<(usize, &aries_mxq::BlobDesc)> = Vec::new();
            let mut boot_seqs: BTreeSet<usize> = BTreeSet::new();
            for blob in &bundle.instruction_blobs {
                if blob.variant_id != Some(v.id) {
                    continue;
                }
                let addrs = blob.addrs_for_mode(exec_mode);
                if addrs.is_empty() {
                    continue;
                }
                match blob.kind {
                    BlobKind::Instruction => {
                        if blob.data_len == 0 || (blob.data_len & 7) != 0 {
                            return Err(ExtRuntimeError::Validation(format!(
                                "{name}: variant id={} has invalid instruction blob length {} B",
                                v.id, blob.data_len
                            )));
                        }
                        inst_blobs += 1;
                        for addr in &addrs {
                            if inst_by_addr.insert(*addr, blob).is_some() {
                                return Err(ExtRuntimeError::Validation(format!(
                                    "{name}: variant id={} has duplicate instruction DDR address 0x{addr:010x}",
                                    v.id
                                )));
                            }
                        }
                        let rg = blob.inline_reloc.as_ref().ok_or_else(|| {
                            ExtRuntimeError::Validation(format!(
                                "{name}: variant id={} (rows={}) @INB instruction blob missing inline relocation group",
                                v.id, v.rows
                            ))
                        })?;
                        let has_in = rg
                            .regions
                            .iter()
                            .any(|r| r.kind == 1 && r.addr == in_compiled && r.size >= req_in);
                        let has_out = rg
                            .regions
                            .iter()
                            .any(|r| r.kind == 2 && r.addr == out_compiled && r.size >= req_out);
                        if !has_in || !has_out {
                            return Err(ExtRuntimeError::Validation(format!(
                                "{name}: variant id={} (rows={}) @INB relocation regions do not cover required I/O ({req_in} B in, {req_out} B out)",
                                v.id, v.rows
                            )));
                        }
                    }
                    BlobKind::ImemBootstrap => {
                        if blob.data_len < MIN_IMEM_BOOT_BYTES
                            || (blob.data_len & 7) != 0
                            || blob.data_len > ARIES_IMEM_WINDOW_BYTES
                        {
                            return Err(ExtRuntimeError::Validation(format!(
                                "{name}: variant id={} has invalid IMEM bootstrap size {} B",
                                v.id, blob.data_len
                            )));
                        }
                        for addr in addrs {
                            let seq = imem_addr_to_core_seq(addr).ok_or_else(|| {
                                ExtRuntimeError::Validation(format!(
                                    "{name}: variant id={} unrecognized IMEM bootstrap address 0x{addr:010x}",
                                    v.id
                                ))
                            })?;
                            if !boot_seqs.insert(seq) {
                                return Err(ExtRuntimeError::Validation(format!(
                                    "{name}: variant id={} has duplicate IMEM bootstrap for core seq {seq}",
                                    v.id
                                )));
                            }
                            boot_entries.push((seq, blob));
                        }
                    }
                    _ => {}
                }
            }
            let var_exec_mode = match v.core_mode.as_deref() {
                None => exec_mode,
                Some("single") => CoreMode::Single,
                Some("global4") => CoreMode::Global4,
                Some("global8") => CoreMode::Global8,
                Some(other) => {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: variant id={} unsupported core_mode '{other}'",
                        v.id
                    )));
                }
            };
            if Some(v.id) == selected_v8_variant {
                decode_exec_mode = var_exec_mode;
            }
            let (expected_inst_count, is_global) = match var_exec_mode {
                CoreMode::Single => {
                    if boot_seqs.len() != 1
                        || !matches!(boot_seqs.iter().next().copied(), Some(1..=4 | 6..=9))
                    {
                        return Err(ExtRuntimeError::Validation(format!(
                            "{name}: variant id={} requires exactly 1 local Single IMEM bootstrap, got {boot_seqs:?}",
                            v.id
                        )));
                    }
                    (1usize, false)
                }
                CoreMode::Global4 => {
                    if boot_seqs.len() != 1 || !boot_seqs.contains(&0) {
                        return Err(ExtRuntimeError::Validation(format!(
                            "{name}: variant id={} requires Global4 IMEM bootstrap {{0}}, got {boot_seqs:?}",
                            v.id
                        )));
                    }
                    (5usize, true)
                }
                CoreMode::Global8 => {
                    if boot_seqs.len() != 2 || !boot_seqs.contains(&0) || !boot_seqs.contains(&5) {
                        return Err(ExtRuntimeError::Validation(format!(
                            "{name}: variant id={} requires Global8 IMEM bootstraps {{0, 5}}, got {boot_seqs:?}",
                            v.id
                        )));
                    }
                    (10usize, true)
                }
                _ => {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: gemm_variants_v1 unsupported execution mode {exec_mode:?}"
                    )));
                }
            };
            if inst_blobs != expected_inst_count {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: variant id={} (rows={}) requires {expected_inst_count} instruction blobs for {exec_mode:?}, found {inst_blobs}",
                    v.id, v.rows
                )));
            }

            let mut local_blobs: Vec<(u64, &aries_mxq::BlobDesc)> = Vec::new();
            let mut used_inst_addrs: BTreeSet<u64> = BTreeSet::new();
            for (seq, boot) in &boot_entries {
                let boot_data = archive.blob_bytes(boot);
                let (target_ddr, load_bytes) =
                    extract_bootstrap_target_isa(boot_data).ok_or_else(|| {
                        ExtRuntimeError::Validation(format!(
                            "{name}: variant id={} IMEM bootstrap seq {seq} has no valid DDR->IMEM load",
                            v.id
                        ))
                    })?;
                let target_blob = *inst_by_addr.get(&target_ddr).ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "{name}: variant id={} IMEM bootstrap seq {seq} targets DDR 0x{target_ddr:010x} not owned by variant",
                        v.id
                    ))
                })?;
                if load_bytes < target_blob.data_len as u64 {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: variant id={} bootstrap seq {seq} loads {load_bytes} B < target {} B",
                        v.id, target_blob.data_len
                    )));
                }
                let has_boot_patch = boot
                    .inline_reloc
                    .as_ref()
                    .is_some_and(|rg| rg.patches.iter().any(|p| p.base_addr == target_ddr));
                if !has_boot_patch {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: variant id={} bootstrap seq {seq} missing relocation patch for 0x{target_ddr:010x}",
                        v.id
                    )));
                }
                used_inst_addrs.insert(target_ddr);
                if !is_global {
                    local_blobs.push((target_ddr, target_blob));
                } else {
                    let ctrl_data = archive.blob_bytes(target_blob);
                    let local_loads =
                        extract_controller_local_loads_isa(ctrl_data).ok_or_else(|| {
                            ExtRuntimeError::Validation(format!(
                                "{name}: variant id={} controller 0x{target_ddr:010x} does not load all 4 local core IMEMs",
                                v.id
                            ))
                        })?;
                    for (c, (laddr, lbytes)) in local_loads.into_iter().enumerate() {
                        let lblob = *inst_by_addr.get(&laddr).ok_or_else(|| {
                            ExtRuntimeError::Validation(format!(
                                "{name}: variant id={} controller seq {seq} local core {c} targets missing DDR 0x{laddr:010x}",
                                v.id
                            ))
                        })?;
                        if lbytes != lblob.data_len as u64 {
                            return Err(ExtRuntimeError::Validation(format!(
                                "{name}: variant id={} controller seq {seq} local core {c} load len {lbytes} B != blob {} B",
                                v.id, lblob.data_len
                            )));
                        }
                        if !used_inst_addrs.insert(laddr) {
                            return Err(ExtRuntimeError::Validation(format!(
                                "{name}: variant id={} controller seq {seq} reuses local DDR 0x{laddr:010x}",
                                v.id
                            )));
                        }
                        local_blobs.push((laddr, lblob));
                    }
                }
            }
            if used_inst_addrs.len() != expected_inst_count {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: variant id={} linked {} of {expected_inst_count} instruction blobs",
                    v.id,
                    used_inst_addrs.len()
                )));
            }

            if in_compiled < ARIES_DRAM_BASE || out_compiled < ARIES_DRAM_BASE {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: variant id={} I/O addresses outside DRAM window",
                    v.id
                )));
            }
            let in_ddr_off = in_compiled - ARIES_DRAM_BASE;
            let out_ddr_off = out_compiled - ARIES_DRAM_BASE;
            let mut all_out_intervals: Vec<(u64, u64)> = Vec::new();
            for (laddr, lblob) in &local_blobs {
                let ldata = archive.blob_bytes(lblob);
                let intervals = verify_local_gemm_stream_geometry(
                    name,
                    v.id,
                    v.rows as u64,
                    *laddr,
                    ldata,
                    in_ddr_off,
                    req_in,
                    out_ddr_off,
                    req_out,
                )?;
                all_out_intervals.extend(intervals);
            }
            all_out_intervals.sort_by_key(|&(s, e)| (s, e));
            let expected_end = out_ddr_off.saturating_add(req_out);
            let mut cursor = out_ddr_off;
            for &(s, e) in &all_out_intervals {
                if s < cursor {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: variant id={} (rows={}) output DMA_STORE overlap [0x{s:x}..0x{e:x}) with prior write up to 0x{cursor:x}",
                        v.id, v.rows
                    )));
                }
                if s > cursor {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: variant id={} (rows={}) output DMA_STORE uncovered gap [0x{cursor:x}..0x{s:x})",
                        v.id, v.rows
                    )));
                }
                cursor = e;
            }
            if cursor != expected_end {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: variant id={} (rows={}) output DMA_STORE coverage ended at 0x{cursor:x}, expected 0x{expected_end:x} ({req_out} B)",
                    v.id, v.rows
                )));
            }
        }
    }

    Ok(decode_exec_mode)
}

#[allow(clippy::too_many_arguments)]
fn load_subgraph_archive(
    name: &str,
    archive: &MxqArchive,
    allow_a16: bool,
    allow_batched: bool,
    allow_w6: bool,
    backend: &PackBackend,
    dev: Option<&Arc<dyn AriesDevice>>,
    alloc: &mut BankAllocator,
    shared_io: Option<(u64, u64)>,
    trace: Option<&ArenaDispatchTrace>,
    bank_cap: BankCap,
) -> Result<ResidentSubgraph> {
    let tracing = trace.is_some();
    validate_subgraph_activations(name, archive, allow_a16, allow_batched, allow_w6)?;
    let exec_mode = select_pack_exec_mode(archive);
    let w6_meta = archive.graph.w6_planes;
    let w6 = w6_meta.is_some();
    let bundle = archive
        .bundles
        .first()
        .ok_or_else(|| ExtRuntimeError::Validation(format!("{name}: empty bundle")))?;
    let in_desc = bundle
        .inputs
        .first()
        .ok_or_else(|| ExtRuntimeError::Validation(format!("{name}: no inputs")))?;
    let out_desc = bundle
        .outputs
        .first()
        .ok_or_else(|| ExtRuntimeError::Validation(format!("{name}: no outputs")))?;
    let activation_size = |desc: &TensorDesc, is_16, io| {
        let logical = desc
            .checked_logical_elements()
            .filter(|&len| len > 0)
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "{name}: invalid {io} dimensions {:?}",
                    desc.logical_shape
                ))
            })?;
        let padded = desc
            .checked_padded_elements()
            .filter(|&len| len >= logical)
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "{name}: invalid {io} padded dimensions {:?} for {logical} elements",
                    desc.padded_shape
                ))
            })?;
        Ok::<_, ExtRuntimeError>((logical, padded, if is_16 { padded } else { logical }))
    };
    let in_is_16 = archive.graph.in_act_bits == 16;
    let out_is_16 = archive.graph.out_act_bits == 16;
    let (k_dev, in_row_padded, in_bytes) = activation_size(in_desc, in_is_16, "input")?;
    let (n, out_row_padded, out_bytes) = activation_size(out_desc, out_is_16, "output")?;
    // A W6 subgraph's input holds `2K` channels `[4q ; q]`; `k` stays the logical width.
    let k = match w6_meta {
        Some(meta) if k_dev != 2 * meta.k || in_row_padded != 2 * k_dev => {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: W6 planes with K={} need a {}-channel A16 input, got {k_dev} channels ({in_row_padded} B)",
                meta.k,
                2 * meta.k
            )));
        }
        Some(meta) => meta.k,
        None => k_dev,
    };
    let max_w_l2 = if in_is_16 {
        max_weight_row_l2_from_archive(archive, exec_mode, n, k, w6)?
    } else {
        0.0
    };
    let in_scale = in_desc.scales.first().copied().unwrap_or(1.0);
    let out_scales = if out_desc.scales.is_empty() {
        vec![1.0]
    } else {
        out_desc.scales.clone()
    };

    let build_variant_meta = |rows: usize,
                              input_layout: GemmInputLayout,
                              output_layout: GemmOutputLayout,
                              k_super_lim: usize,
                              imem_boots: Vec<(usize, Vec<u8>)>|
     -> Result<BatchedVariant> {
        if input_layout == GemmInputLayout::TileMajor {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: unsupported batched input_layout TileMajor (rows={rows})"
            )));
        }
        if w6 && input_layout != GemmInputLayout::PlanarTileMajor {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: W6 planes need the PlanarTileMajor batched input layout, got {input_layout:?} (rows={rows})"
            )));
        }
        let in_tile_bytes = if in_is_16 {
            ARIES_TILE_IC * 2
        } else {
            ARIES_TILE_IC
        };
        let out_tile_bytes = if out_is_16 {
            ARIES_TILE_OC * 2
        } else {
            ARIES_TILE_OC
        };
        if matches!(
            input_layout,
            GemmInputLayout::PlanarTileMajor | GemmInputLayout::ParityChunkRow
        ) && !in_row_padded.is_multiple_of(in_tile_bytes)
        {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: batched input row bytes {in_row_padded} not divisible by tile size {in_tile_bytes}"
            )));
        }
        if output_layout == GemmOutputLayout::PlanarPerOcTile
            && !out_row_padded.is_multiple_of(out_tile_bytes)
        {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: batched output row bytes {out_row_padded} not divisible by tile size {out_tile_bytes}"
            )));
        }
        let var_in_bytes = rows.checked_mul(in_row_padded).ok_or_else(|| {
            ExtRuntimeError::Validation(format!(
                "{name}: batched input size overflow (rows={rows}, row_bytes={in_row_padded})"
            ))
        })?;
        let var_out_bytes = rows.checked_mul(out_row_padded).ok_or_else(|| {
            ExtRuntimeError::Validation(format!(
                "{name}: batched output size overflow (rows={rows}, row_bytes={out_row_padded})"
            ))
        })?;
        let trace_variant = if tracing {
            archive
                .select_variant(exec_mode, rows as u64, 0)
                .map(TraceVariant::from)
        } else {
            None
        };
        Ok(BatchedVariant {
            trace_variant,
            rows,
            input_layout,
            output_layout,
            k_super_lim,
            in_row_bytes: in_row_padded,
            out_row_bytes: out_row_padded,
            in_bytes: var_in_bytes,
            out_bytes: var_out_bytes,
            imem_boots,
            slot1_boots: None,
        })
    };

    let in_compiled = in_desc.addr_for_mode(exec_mode).unwrap_or(ARIES_DRAM_BASE);
    let out_compiled = out_desc.addr_for_mode(exec_mode).unwrap_or(ARIES_DRAM_BASE);
    let (selected_v8_variant, one_row_variant) = if bundle.instruction_blobs.is_empty() {
        (None, None)
    } else if bundle.variant_tables.is_empty() {
        (Some(0), None)
    } else {
        let var = archive.select_variant(exec_mode, 1, 0).ok_or_else(|| {
            ExtRuntimeError::Validation(format!(
                "{name}: MXQv8 @IVG has no matching variant for mode {exec_mode:?}"
            ))
        })?;
        (
            Some(var.variant_idx),
            tracing.then(|| TraceVariant::from(var)),
        )
    };
    let decode_exec_mode = validate_v8_variants_before_load(
        name,
        archive,
        bundle,
        exec_mode,
        selected_v8_variant,
        in_compiled,
        out_compiled,
        in_row_padded,
        out_row_padded,
    )?;

    if matches!(backend, PackBackend::CpuSim) {
        let sim = CpuSimLinear::from_archive(archive, exec_mode, n, k, out_is_16, w6)?;
        let mut prefill_variants = Vec::new();
        if let Some(ref gv) = archive.graph.gemm_variants {
            for v in &gv.variants {
                if v.rows > 1 {
                    prefill_variants.push(build_variant_meta(
                        v.rows,
                        v.input_layout,
                        v.output_layout,
                        v.k_super_lim.unwrap_or(gv.k_super_lim),
                        Vec::new(),
                    )?);
                }
            }
            prefill_variants.sort_by_key(|v| v.rows);
        }
        return Ok(ResidentSubgraph {
            name: name.to_string(),
            one_row_variant,
            exec_mode,
            decode_exec_mode,
            k,
            w6,
            n,
            in_is_16,
            out_is_16,
            in_bytes,
            out_bytes,
            max_w_l2,
            in_scale,
            out_scales,
            _ddr: Vec::new(),
            in_ddr_addr: 0,
            out_ddr_addr: 0,
            imem_boots: Vec::new(),
            prefill_variants,
            cpu_sim: Some(sim),
            mxq_header: archive.header.clone(),
            bank_windows: [None; ARIES_MAX_DDR_BANKS],
            in_compiled,
            out_compiled,
            slot1_io: None,
            _slot1_ddr: Vec::new(),
        });
    }

    let dev = dev.ok_or_else(|| {
        ExtRuntimeError::Validation("a Device or Mock backend needs a device".into())
    })?;
    let in_redirect = shared_io.map(|(in_phy, _)| (in_compiled, in_phy));
    let out_redirect = shared_io.map(|(_, out_phy)| (out_compiled, out_phy));
    let skip_io = if shared_io.is_some() {
        vec![in_compiled, out_compiled]
    } else {
        Vec::new()
    };

    // Enforce the whole-resident 56 MiB per-bank / 224 MiB 4-bank allocation cap (including
    // weights, params, all variant instruction streams, and 64 KiB BankAllocator rounding) BEFORE
    // allocating device DDR. Published pre-budget packs use the legacy cap (see `BankCap`).
    let per_bank_cap = bank_cap.per_bank();
    let resident_windows = archive.resident_bank_windows(exec_mode, &[in_compiled, out_compiled]);
    let mut resident_active = 0u64;
    let mut resident_total = 0u64;
    for (b, win) in resident_windows.iter().enumerate() {
        if let Some((start, end)) = *win {
            let len = end.saturating_sub(start);
            if len > 0 {
                let aligned = BankAllocator::aligned_span(len)?;
                if aligned > per_bank_cap {
                    let hint = match bank_cap {
                        BankCap::Budget if aligned <= LEGACY_BANK_RESIDENT_BYTES => format!(
                            "; a pack built before the 56 MiB budget (2026-12-18) can load with {LEGACY_BANK_SPAN_ENV}=1"
                        ),
                        _ => String::new(),
                    };
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: bank {b} resident DDR allocation ({aligned} B) exceeds {} MiB per-bank cap{hint}",
                        per_bank_cap / (1024 * 1024)
                    )));
                }
                if aligned > MAX_BANK_RESIDENT_BYTES
                    && let BankCap::Legacy(why) = bank_cap
                {
                    eprintln!(
                        "aries-ext: {name}: bank {b} resident {aligned} B is over the 56 MiB budget; allowed for a pre-budget pack ({why})"
                    );
                }
                resident_active += 1;
                resident_total = resident_total.checked_add(aligned).ok_or_else(|| {
                    ExtRuntimeError::Validation(format!("{name}: resident DDR total overflow"))
                })?;
            }
        }
    }
    let resident_cap = if resident_active > 1 {
        4 * per_bank_cap
    } else {
        per_bank_cap
    };
    if resident_total > resident_cap {
        return Err(ExtRuntimeError::Validation(format!(
            "{name}: aggregate resident DDR allocation ({resident_total} B) exceeds {} MiB cap",
            resident_cap / (1024 * 1024)
        )));
    }

    let raw_windows = archive.resident_bank_windows(exec_mode, &skip_io);
    let active_banks: Vec<(usize, u64, u64)> = raw_windows
        .iter()
        .enumerate()
        .filter_map(|(b, win)| {
            win.and_then(|(start, end)| {
                let len = end.saturating_sub(start);
                (len > 0).then_some((b, start, len))
            })
        })
        .collect();
    let mut ddr_allocs = Vec::with_capacity(active_banks.len().max(1));
    let mut bank_windows: [Option<BankWindow>; ARIES_MAX_DDR_BANKS] = [None; ARIES_MAX_DDR_BANKS];
    if active_banks.len() <= 1 {
        let (b0, start0, len0) = active_banks.first().copied().unwrap_or((0, 0, 65_536));
        let alloc_len = len0.max(65_536);
        let ddr = alloc.alloc(dev, alloc_len)?;
        bank_windows[b0] = Some((ddr.phy_addr(), start0, len0));
        ddr_allocs.push(ddr);
    } else {
        for (b, start, len) in active_banks {
            let alloc_len = len.max(65_536);
            let ddr = alloc.alloc_in_bank(dev, b, alloc_len)?;
            bank_windows[b] = Some((ddr.phy_addr(), start, len));
            ddr_allocs.push(ddr);
        }
    }
    let any_bank_shifted = bank_windows.iter().enumerate().any(|(b, win)| {
        win.is_some_and(|(addr, win_start, _)| {
            addr != ARIES_DRAM_BASE + (b as u64) * BANK_STRIDE + win_start
        })
    });
    let needs_inst_reloc = any_bank_shifted || in_redirect.is_some() || out_redirect.is_some();

    let probe = trace.and_then(|t| t.sink.m1_probe());
    let mut uploads = probe.map(|_| m1_probe::ProbeUploads::default());
    let mut process_blob = |blob: &aries_mxq::BlobDesc,
                            target_boots: &mut Vec<(usize, Vec<u8>)>|
     -> Result<()> {
        let addrs = blob.addrs_for_mode(exec_mode);
        if addrs.is_empty() {
            return Ok(());
        }
        let raw = archive.blob_bytes(blob);
        for target_addr in addrs {
            if target_addr >= ARIES_DRAM_BASE {
                let dst = translate_multibank_addr(target_addr, &bank_windows)?;
                if let Some(uploads) = &mut uploads {
                    uploads.record(blob.kind, dst, raw.len());
                }
                if blob.kind == BlobKind::Instruction && needs_inst_reloc {
                    let mut patched = raw.to_vec();
                    if let Some(ref rg) = blob.inline_reloc {
                        apply_reloc_regions_multibank(
                            &mut patched,
                            rg,
                            &bank_windows,
                            in_redirect,
                            out_redirect,
                        )?;
                    } else {
                        for rg in &bundle.reloc_groups {
                            if rg.target_blobs.iter().any(|tb| tb.blob_addr == target_addr) {
                                apply_reloc_regions_multibank(
                                    &mut patched,
                                    rg,
                                    &bank_windows,
                                    in_redirect,
                                    out_redirect,
                                )?;
                                break;
                            }
                        }
                    }
                    upload_ddr_init(dev.as_ref(), dst, &patched)?;
                } else {
                    upload_ddr_init(dev.as_ref(), dst, raw)?;
                }
            } else if blob.kind == BlobKind::ImemBootstrap {
                if raw.is_empty() || (raw.len() & 3) != 0 || raw.len() > ARIES_IMEM_WINDOW_BYTES {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: invalid IMEM bootstrap size {} B at 0x{target_addr:010x} (must be non-empty, 4-byte aligned, <= {ARIES_IMEM_WINDOW_BYTES} B)",
                        raw.len()
                    )));
                }
                let mut patched = raw.to_vec();
                if any_bank_shifted {
                    if let Some(ref rg) = blob.inline_reloc {
                        apply_reloc_regions_multibank(&mut patched, rg, &bank_windows, None, None)?;
                    } else {
                        for rg in &bundle.reloc_groups {
                            if rg.target_blobs.iter().any(|tb| tb.blob_addr == target_addr) {
                                apply_reloc_regions_multibank(
                                    &mut patched,
                                    rg,
                                    &bank_windows,
                                    None,
                                    None,
                                )?;
                                break;
                            }
                        }
                    }
                }
                if patched.len() == 128 && patched[72..].iter().all(|&b| b == 0) {
                    patched.truncate(72);
                }
                let core_seq = imem_addr_to_core_seq(target_addr).ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "{name}: unrecognized IMEM bootstrap address 0x{target_addr:010x}"
                    ))
                })?;
                if target_boots.iter().any(|(seq, _)| *seq == core_seq) {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: duplicate IMEM bootstrap for core seq {core_seq}"
                    )));
                }
                target_boots.push((core_seq, patched));
            }
        }
        Ok(())
    };

    let mut imem_boots: Vec<(usize, Vec<u8>)> = Vec::new();
    for blob in &bundle.static_blobs {
        process_blob(blob, &mut imem_boots)?;
    }
    if let Some(vid) = selected_v8_variant {
        for blob in &bundle.instruction_blobs {
            if blob.variant_id.is_none_or(|bvid| bvid == vid) {
                process_blob(blob, &mut imem_boots)?;
            }
        }
    }
    imem_boots.sort_by_key(|(seq, _)| *seq);
    validate_imem_boots_for_mode(name, decode_exec_mode, &imem_boots)?;
    if decode_exec_mode == CoreMode::Global4 && imem_boots.len() != 1 {
        return Err(ExtRuntimeError::Validation(format!(
            "{name}: Global4 decode variant requires exactly 1 IMEM bootstrap (seq 0), got {}",
            imem_boots.len()
        )));
    }

    let mut prefill_variants = Vec::new();
    if let Some(ref gv) = archive.graph.gemm_variants {
        for v in &gv.variants {
            if v.rows <= 1 {
                continue;
            }
            let mut var_boots: Vec<(usize, Vec<u8>)> = Vec::new();
            for blob in &bundle.instruction_blobs {
                if blob.variant_id == Some(v.id) {
                    process_blob(blob, &mut var_boots)?;
                }
            }
            var_boots.sort_by_key(|(seq, _)| *seq);
            let var_exec_mode = match v.core_mode.as_deref() {
                None => exec_mode,
                Some("single") => CoreMode::Single,
                Some("global4") => CoreMode::Global4,
                Some("global8") => CoreMode::Global8,
                Some(other) => {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}[prefill_m{}]: unsupported variant core_mode '{other}'",
                        v.rows
                    )));
                }
            };
            validate_imem_boots_for_mode(
                &format!("{name}[prefill_m{}]", v.rows),
                var_exec_mode,
                &var_boots,
            )?;
            prefill_variants.push(build_variant_meta(
                v.rows,
                v.input_layout,
                v.output_layout,
                v.k_super_lim.unwrap_or(gv.k_super_lim),
                var_boots,
            )?);
        }
        prefill_variants.sort_by_key(|v| v.rows);
    }

    let in_ddr_addr = match shared_io {
        Some((in_phy, _)) => in_phy,
        None => translate_multibank_addr(in_compiled, &bank_windows)?,
    };
    let out_ddr_addr = match shared_io {
        Some((_, out_phy)) => out_phy,
        None => translate_multibank_addr(out_compiled, &bank_windows)?,
    };

    let shard = ResidentSubgraph {
        name: name.to_string(),
        one_row_variant,
        exec_mode,
        decode_exec_mode,
        k,
        w6,
        n,
        in_is_16,
        out_is_16,
        in_bytes,
        out_bytes,
        max_w_l2,
        in_scale,
        out_scales,
        _ddr: ddr_allocs,
        in_ddr_addr,
        out_ddr_addr,
        imem_boots,
        prefill_variants,
        cpu_sim: None,
        mxq_header: archive.header.clone(),
        bank_windows,
        in_compiled,
        out_compiled,
        slot1_io: None,
        _slot1_ddr: Vec::new(),
    };
    if let (Some(probe), Some(uploads)) = (probe, uploads) {
        probe
            .lock()
            .unwrap()
            .placement
            .push(uploads.placement(&shard));
    }
    Ok(shard)
}

/// Relocate one blob of `bundle` loaded at compiled `target_addr`, using its inline reloc group
/// or the bundle group that targets that address (as the load does).
fn relocate_blob_redirected(
    bundle: &aries_mxq::SubgraphBundle,
    blob: &aries_mxq::BlobDesc,
    target_addr: u64,
    raw: &[u8],
    bank_windows: &[Option<BankWindow>; ARIES_MAX_DDR_BANKS],
    redirects: &[(u64, u64)],
) -> Result<Vec<u8>> {
    let mut patched = raw.to_vec();
    if let Some(ref rg) = blob.inline_reloc {
        apply_reloc_redirected(&mut patched, rg, bank_windows, redirects)?;
    } else if let Some(rg) = bundle
        .reloc_groups
        .iter()
        .find(|rg| rg.target_blobs.iter().any(|tb| tb.blob_addr == target_addr))
    {
        apply_reloc_redirected(&mut patched, rg, bank_windows, redirects)?;
    }
    Ok(patched)
}

/// The first relocated word of `copy` whose run-time address lies in one of `ranges`. A patched
/// word's address is its low 32 bits in the bank its patch base was placed in (`placed(base)`),
/// which is what the bank-nibble patches of the same relocation select.
fn patched_word_into_ranges(
    copy: &[u8],
    rg: &RelocGroup,
    placed: impl Fn(u64) -> Option<u64>,
    ranges: &[(u64, u64)],
) -> Option<(usize, u64)> {
    rg.patches.iter().find_map(|p| {
        let bank = placed(p.base_addr)? & !0xFFFF_FFFF;
        p.offset_lists[0].iter().find_map(|&w| {
            let off = (w as usize).checked_mul(8)?;
            let lo = u32::from_le_bytes(copy.get(off..off + 4)?.try_into().ok()?);
            let at = bank | u64::from(lo);
            ranges
                .iter()
                .any(|&(s, e)| at >= s && at < e)
                .then_some((w as usize, at))
        })
    })
}

/// Check that `copy` differs from `orig` only in the low word of MOVI instructions (opcode `0x20`
/// or `0x24` in the high word), the words a runtime relocation of an address may change. Any
/// other difference makes the copy a new stream, so the second slot is refused.
fn ensure_movi_only_diff(what: &str, orig: &[u8], copy: &[u8]) -> Result<()> {
    if orig.len() != copy.len() || !orig.len().is_multiple_of(8) {
        return Err(ExtRuntimeError::Validation(format!(
            "{what}: second-slot copy is {} B against {} B",
            copy.len(),
            orig.len()
        )));
    }
    let (orig_words, _) = orig.as_chunks::<8>();
    let (copy_words, _) = copy.as_chunks::<8>();
    for (i, (a, b)) in orig_words.iter().zip(copy_words).enumerate() {
        if a == b {
            continue;
        }
        let op = a[7];
        if a[4..] != b[4..] || !matches!(op, 0x20 | 0x24) {
            return Err(ExtRuntimeError::Validation(format!(
                "{what}: second-slot copy changes word {i} (opcode 0x{op:02x}) beyond a MOVI address"
            )));
        }
    }
    Ok(())
}

/// Give every batched prefill variant of `sg` a second copy of its instruction streams whose
/// input and output point at the arena's second slot `slot1`, so one prompt chunk can move its
/// activations through slot 1 while another chunk's dispatch runs on slot 0.
///
/// The copies live in fresh DDR in the same bank as the originals and every other address (the
/// weights, descriptors and parameters) is relocated exactly as the load did, so each copied
/// stream and boot differs from the one already loaded only in MOVI address words. That is
/// checked word by word against the loaded image (itself read back from the device), and a
/// copy that would differ in another word, keep a reference to slot-0 code or I/O, or leave a
/// boot unchanged fails the load. Run it after every projection is loaded, so the slot-0
/// placement stays that of a plain load.
fn attach_second_slot(
    sg: &mut ResidentSubgraph,
    archive: &MxqArchive,
    dev: &Arc<dyn AriesDevice>,
    alloc: &mut BankAllocator,
    slot1: (u64, u64),
    slot_sizes: (u64, u64),
) -> Result<()> {
    let name = sg.name.clone();
    let exec_mode = sg.exec_mode;
    let bundle = archive
        .bundles
        .first()
        .ok_or_else(|| ExtRuntimeError::Validation(format!("{name}: empty bundle")))?;
    let Some(ref gv) = archive.graph.gemm_variants else {
        return Ok(());
    };
    let (in0, out0) = (sg.in_ddr_addr, sg.out_ddr_addr);
    // Every instruction stream in DDR, static or of any variant: a reference into one of them
    // that the copy does not redirect would keep running slot-0 code.
    let mut all_streams: Vec<(u64, u64)> = Vec::new();
    for b in bundle
        .instruction_blobs
        .iter()
        .chain(&bundle.static_blobs)
        .filter(|b| b.kind == BlobKind::Instruction)
    {
        for a in b.addrs_for_mode(exec_mode) {
            if a >= ARIES_DRAM_BASE {
                let end = a.checked_add(b.data_len as u64).ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "{name}: stream 0x{a:010x} + {} B overflows",
                        b.data_len
                    ))
                })?;
                if (a - ARIES_DRAM_BASE) / BANK_STRIDE
                    != (end.max(a + 1) - 1 - ARIES_DRAM_BASE) / BANK_STRIDE
                    || (a - ARIES_DRAM_BASE) / BANK_STRIDE >= ARIES_MAX_DDR_BANKS as u64
                {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{name}: stream 0x{a:010x} + {} B is not inside one DDR bank",
                        b.data_len
                    )));
                }
                all_streams.push((a, end));
            }
        }
    }
    // The same streams where the load placed them, for the DMA traces below.
    let streams_resident: Vec<(u64, u64)> = all_streams
        .iter()
        .map(|&(s, e)| translate_multibank_addr(s, &sg.bank_windows).map(|r| (r, r + (e - s))))
        .collect::<Result<_>>()?;
    let group_of = |blob: &aries_mxq::BlobDesc, a: u64| {
        blob.inline_reloc.clone().or_else(|| {
            bundle
                .reloc_groups
                .iter()
                .find(|rg| rg.target_blobs.iter().any(|tb| tb.blob_addr == a))
                .cloned()
        })
    };
    // A stream shared by every variant that moved activations would need its own copy.
    for blob in bundle
        .instruction_blobs
        .iter()
        .chain(&bundle.static_blobs)
        .filter(|b| b.variant_id.is_none() && b.kind == BlobKind::Instruction)
    {
        for a in blob.addrs_for_mode(exec_mode) {
            if group_of(blob, a).is_some_and(|rg| {
                rg.patches
                    .iter()
                    .any(|p| p.base_addr == sg.in_compiled || p.base_addr == sg.out_compiled)
            }) {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: shared stream 0x{a:010x} addresses the I/O; no second slot"
                )));
            }
        }
    }
    let mut new_ddr = Vec::new();
    let mut new_boots = Vec::new();
    for v in gv.variants.iter().filter(|v| v.rows > 1) {
        let label = format!("{name}[prefill_m{}]", v.rows);
        // Narrowed scope (review R4-1): a variant started through an IMEM bootstrap, which
        // loads its stream over itself and hands over to it, keeps one slot. The trace does not
        // yet prove which bytes that load leaves in IMEM, so a slot-1 dispatch could run
        // instructions left there by a slot-0 dispatch.
        #[cfg(test)]
        let handoff_ok = tests::ALLOW_IMEM_HANDOFF.with(std::cell::Cell::get);
        #[cfg(not(test))]
        let handoff_ok = false;
        if !handoff_ok
            && bundle
                .instruction_blobs
                .iter()
                .any(|b| b.variant_id == Some(v.id) && b.kind == BlobKind::ImemBootstrap)
        {
            return Err(ExtRuntimeError::Validation(format!(
                "{label}: starts through an IMEM bootstrap handoff, not yet proven isolated"
            )));
        }
        let mut instr: Vec<(u64, &aries_mxq::BlobDesc)> = Vec::new();
        for blob in bundle
            .instruction_blobs
            .iter()
            .filter(|b| b.variant_id == Some(v.id) && b.kind == BlobKind::Instruction)
        {
            for a in blob.addrs_for_mode(exec_mode) {
                if a >= ARIES_DRAM_BASE {
                    instr.push((a, blob));
                }
            }
        }
        let lo = instr.iter().map(|(a, _)| *a).min().ok_or_else(|| {
            ExtRuntimeError::Validation(format!("{label}: no instruction streams in DDR"))
        })?;
        let hi = instr
            .iter()
            .map(|(a, b)| a.checked_add(b.data_len as u64))
            .try_fold(lo, |m, e| e.map(|e| m.max(e)))
            .filter(|&hi| hi > lo)
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!("{label}: stream extent overflows"))
            })?;
        // Each boot must load a stream of this variant (a controller that loads four local
        // streams, in Global modes). A boot loads a whole block from that stream's start, which
        // may run past the last stream; the copy's region covers that block too, so the copy's
        // loads stay inside it.
        let mut span_end = hi;
        for blob in bundle
            .instruction_blobs
            .iter()
            .filter(|b| b.variant_id == Some(v.id) && b.kind == BlobKind::ImemBootstrap)
        {
            let (target, load) = extract_bootstrap_target_isa(archive.blob_bytes(blob))
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!("{label}: a boot has no stream load"))
                })?;
            if load > ARIES_IMEM_WINDOW_BYTES as u64 {
                return Err(ExtRuntimeError::Validation(format!(
                    "{label}: a boot loads {load} B, more than the {ARIES_IMEM_WINDOW_BYTES} B IMEM window"
                )));
            }
            span_end = target
                .checked_add(load)
                .filter(|&e| e <= lo.saturating_add(BANK_STRIDE))
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!("{label}: boot load extent overflows"))
                })?
                .max(span_end);
            if matches!(exec_mode, CoreMode::Global4 | CoreMode::Global8) {
                let ctrl = instr.iter().find(|(a, _)| *a == target).ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "{label}: boot loads 0x{target:010x}, not a stream of the variant"
                    ))
                })?;
                extract_controller_local_loads_isa(archive.blob_bytes(ctrl.1)).ok_or_else(
                    || {
                        ExtRuntimeError::Validation(format!(
                            "{label}: controller 0x{target:010x} does not load four local streams"
                        ))
                    },
                )?;
            }
        }
        if (lo - ARIES_DRAM_BASE) / BANK_STRIDE != (span_end - 1 - ARIES_DRAM_BASE) / BANK_STRIDE {
            return Err(ExtRuntimeError::Validation(format!(
                "{label}: instruction streams span two compiled banks"
            )));
        }
        let orig_lo = translate_multibank_addr(lo, &sg.bank_windows)?;
        let bank = ((orig_lo - ARIES_DRAM_BASE) / BANK_STRIDE) as usize;
        // What slot 0 uses at run time: its I/O and this variant's resident streams. No relocated
        // word of a second-slot copy may still point there. (A word no patch covers is not
        // relocatable at all; the load already relies on the compiler patching every I/O and
        // stream address, since the arena and the bank windows move them.)
        let slot0_runtime = [
            (in0, in0.saturating_add(sg.max_in_bytes() as u64)),
            (out0, out0.saturating_add(sg.max_out_bytes() as u64)),
            (orig_lo, orig_lo.saturating_add(span_end - lo)),
        ];
        let ddr = alloc.alloc_in_bank(dev, bank, span_end - lo)?;
        let new_lo = ddr.phy_addr();
        if (new_lo - ARIES_DRAM_BASE) / BANK_STRIDE != bank as u64 {
            return Err(ExtRuntimeError::Validation(format!(
                "{label}: no room for the second-slot streams in bank {bank}"
            )));
        }
        // Second-slot memory a slot-0 dispatch may never touch.
        let slot1_regions = [
            (slot1.0, slot1.0.saturating_add(slot_sizes.0)),
            (slot1.1, slot1.1.saturating_add(slot_sizes.1)),
            (new_lo, new_lo.saturating_add(span_end - lo)),
        ];
        // The copy region as uploaded: the stream copies at their offsets, zeros in every gap
        // and in the block a boot loads past the last stream.
        let span_len = usize::try_from(span_end - lo)
            .map_err(|_| ExtRuntimeError::Validation(format!("{label}: copy region too large")))?;
        let mut image: Vec<u8> = Vec::new();
        image.try_reserve_exact(span_len).map_err(|e| {
            ExtRuntimeError::Validation(format!("{label}: copy region of {span_len} B: {e}"))
        })?;
        image.resize(span_len, 0);
        // Slot-0 regions the copy moves, as `(start, end, slot-1 start)`: the whole arena slot
        // for the input and the output, and this variant's resident streams.
        let moved_slot0 = [
            (in0, in0.saturating_add(slot_sizes.0), slot1.0),
            (out0, out0.saturating_add(slot_sizes.1), slot1.1),
            (orig_lo, orig_lo.saturating_add(span_end - lo), new_lo),
        ];
        // Slot 0 redirects exactly as the load did; slot 1 also moves the I/O and the streams.
        let slot0: Vec<(u64, u64)> = vec![(sg.in_compiled, in0), (sg.out_compiled, out0)];
        let mut slot1_map = vec![(sg.in_compiled, slot1.0), (sg.out_compiled, slot1.1)];
        slot1_map.extend(instr.iter().map(|&(a, _)| (a, new_lo + (a - lo))));
        // Where the copy's relocation places each patch base: its slot-1 target, or where the
        // load placed it.
        let placed = |base: u64| {
            slot1_map
                .iter()
                .find(|(src, _)| *src == base)
                .map(|&(_, dst)| dst)
                .or_else(|| translate_multibank_addr(base, &sg.bank_windows).ok())
        };
        // Every reference to a moved region must change in the copy, or the copy would still
        // read slot 0 or run the slot-0 streams: the input and output must each be relocated
        // somewhere, and every stream that refers to a moved region must come out different.
        let (mut saw_in, mut saw_out) = (false, false);
        let unredirected_stream_ref = |rg: &RelocGroup| {
            rg.patches.iter().find_map(|p| {
                let inside = all_streams
                    .iter()
                    .any(|&(s, e)| p.base_addr >= s && p.base_addr < e);
                let redirected = slot1_map.iter().any(|(src, _)| *src == p.base_addr);
                (inside && !redirected).then_some(p.base_addr)
            })
        };
        // Regions the copy moves, in compiled space: the I/O and every stream. A relocated word
        // whose compiled address falls in one of them must be patched against that region's
        // own base, or the copy would move it by another region's delta and keep pointing at
        // slot 0. (An I/O reference that no patch covers cannot exist in a stream that ran on
        // silicon with the shared arena, which already moves the I/O away from its compiled
        // address.)
        let io_extent = |base: u64, fallback: usize| -> u64 {
            bundle
                .reloc_groups
                .iter()
                .chain(instr.iter().filter_map(|(_, b)| b.inline_reloc.as_ref()))
                .flat_map(|rg| rg.regions.iter())
                .find(|r| r.addr == base)
                .map_or(fallback as u64, |r| r.size)
        };
        let max_in = sg.max_in_bytes();
        let max_out = sg.max_out_bytes();
        let mut moved_regions: Vec<(u64, u64)> = vec![
            (
                sg.in_compiled,
                sg.in_compiled
                    .saturating_add(io_extent(sg.in_compiled, max_in)),
            ),
            (
                sg.out_compiled,
                sg.out_compiled
                    .saturating_add(io_extent(sg.out_compiled, max_out)),
            ),
        ];
        moved_regions.extend(all_streams.iter().copied());
        let misbased_word = |raw: &[u8], rg: &RelocGroup| -> Option<(usize, u64, u64)> {
            rg.patches.iter().find_map(|p| {
                p.offset_lists[0].iter().find_map(|&w| {
                    let off = (w as usize).checked_mul(8)?;
                    let lo = u32::from_le_bytes(raw.get(off..off + 4)?.try_into().ok()?);
                    let target = (p.base_addr & !0xFFFF_FFFF) | u64::from(lo);
                    let region = moved_regions
                        .iter()
                        .find(|&&(s, e)| target >= s && target < e)?;
                    let same = p.base_addr >= region.0 && p.base_addr < region.1;
                    (!same).then_some((w as usize, target, p.base_addr))
                })
            })
        };
        for &(a, blob) in &instr {
            let raw = archive.blob_bytes(blob);
            let group = group_of(blob, a);
            if let Some(base) = group.as_ref().and_then(unredirected_stream_ref) {
                return Err(ExtRuntimeError::Validation(format!(
                    "{label} stream 0x{a:010x}: reference to stream code at 0x{base:010x} not moved"
                )));
            }
            if let Some((w, target, base)) = group.as_ref().and_then(|rg| misbased_word(raw, rg)) {
                return Err(ExtRuntimeError::Validation(format!(
                    "{label} stream 0x{a:010x} word {w}: address 0x{target:010x} in a moved region is patched against 0x{base:010x}"
                )));
            }
            let moved = group.as_ref().is_some_and(|rg| {
                let mut moved = false;
                for p in &rg.patches {
                    saw_in |= p.base_addr == sg.in_compiled && !p.offset_lists[0].is_empty();
                    saw_out |= p.base_addr == sg.out_compiled && !p.offset_lists[0].is_empty();
                    moved |= slot1_map.iter().any(|(src, _)| *src == p.base_addr);
                }
                moved
            });
            let orig = relocate_blob_redirected(bundle, blob, a, raw, &sg.bank_windows, &slot0)?;
            // The recomputed slot-0 image must be what the load put on the device; a difference
            // means slot 0 itself is wrong, so it fails the load.
            let mut on_device = vec![0u8; orig.len()];
            let orig_at = translate_multibank_addr(a, &sg.bank_windows)?;
            dev.dma_read(orig_at, &mut on_device).map_err(|e| {
                ExtRuntimeError::Io(std::io::Error::other(format!(
                    "{label}: read back 0x{orig_at:010x}: {e}"
                )))
            })?;
            if on_device != orig {
                return Err(ExtRuntimeError::Io(std::io::Error::other(format!(
                    "{label} stream 0x{a:010x}: recomputed slot-0 image differs from the loaded one"
                ))));
            }
            let copy =
                relocate_blob_redirected(bundle, blob, a, raw, &sg.bank_windows, &slot1_map)?;
            ensure_movi_only_diff(&format!("{label} stream 0x{a:010x}"), &orig, &copy)?;
            let what = format!("{label} stream 0x{a:010x}");
            // Every stream is traced from word 0 (where every later dispatch starts) and from
            // word 8 (where the boot hands over on the first).
            let entries: &[usize] = &[0, 8];
            let trace = |bytes: &[u8]| -> Result<Vec<TracedDma>> {
                let mut all = Vec::new();
                for &entry in entries {
                    let (t, _) =
                        trace_stream_dmas(bytes, StreamRole::Stream { entry }).map_err(|m| {
                            ExtRuntimeError::Validation(format!("{what} from word {entry}: {m}"))
                        })?;
                    all.extend(t);
                }
                Ok(all)
            };
            check_slot1_trace(
                &what,
                &trace(&orig)?,
                &trace(&copy)?,
                &moved_slot0,
                &streams_resident,
                &slot1_regions,
            )?;
            if let Some((w, at)) = group
                .as_ref()
                .and_then(|rg| patched_word_into_ranges(&copy, rg, placed, &slot0_runtime))
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "{label} stream 0x{a:010x} word {w}: copy still addresses slot 0 (0x{at:010x})"
                )));
            }
            if moved && orig == copy {
                return Err(ExtRuntimeError::Validation(format!(
                    "{label} stream 0x{a:010x}: second-slot relocation left it unchanged"
                )));
            }
            let off = (a - lo) as usize;
            image[off..off + copy.len()].copy_from_slice(&copy);
        }
        if !saw_in || !saw_out {
            return Err(ExtRuntimeError::Validation(format!(
                "{label}: no MOVI relocation of the {} address, so a second slot cannot move it",
                if saw_in { "output" } else { "input" }
            )));
        }
        let loaded = sg
            .prefill_variants
            .iter()
            .find(|pv| pv.rows == v.rows)
            .ok_or_else(|| ExtRuntimeError::Validation(format!("{label}: variant not loaded")))?;
        let mut boots: Vec<(usize, Vec<u8>)> = Vec::new();
        for blob in bundle
            .instruction_blobs
            .iter()
            .filter(|b| b.variant_id == Some(v.id) && b.kind == BlobKind::ImemBootstrap)
        {
            for a in blob.addrs_for_mode(exec_mode) {
                let raw = archive.blob_bytes(blob);
                let group = group_of(blob, a);
                if let Some(base) = group.as_ref().and_then(unredirected_stream_ref) {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{label} boot 0x{a:010x}: reference to stream code at 0x{base:010x} not moved"
                    )));
                }
                if let Some((w, target, base)) =
                    group.as_ref().and_then(|rg| misbased_word(raw, rg))
                {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{label} boot 0x{a:010x} word {w}: address 0x{target:010x} in a moved region is patched against 0x{base:010x}"
                    )));
                }
                let mut copy =
                    relocate_blob_redirected(bundle, blob, a, raw, &sg.bank_windows, &slot1_map)?;
                if copy.len() == 128 && copy[72..].iter().all(|&b| b == 0) {
                    copy.truncate(72);
                }
                let seq = imem_addr_to_core_seq(a).ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "{label}: unrecognized IMEM bootstrap address 0x{a:010x}"
                    ))
                })?;
                let (_, orig) = loaded
                    .imem_boots
                    .iter()
                    .find(|(s, _)| *s == seq)
                    .ok_or_else(|| {
                        ExtRuntimeError::Validation(format!(
                            "{label}: no loaded boot for core {seq}"
                        ))
                    })?;
                ensure_movi_only_diff(&format!("{label} boot core {seq}"), orig, &copy)?;
                let what = format!("{label} boot core {seq}");
                // The boot hands over at the word after its fence, which must be word 8, where
                // the loaded stream's first-dispatch entry was traced.
                let trace = |bytes: &[u8]| -> Result<Vec<TracedDma>> {
                    let (t, next) = trace_stream_dmas(bytes, StreamRole::Boot)
                        .map_err(|m| ExtRuntimeError::Validation(format!("{what}: {m}")))?;
                    if next != 8 {
                        return Err(ExtRuntimeError::Validation(format!(
                            "{what}: hands over at word {next}, not word 8"
                        )));
                    }
                    Ok(t)
                };
                check_slot1_trace(
                    &what,
                    &trace(orig)?,
                    &trace(&copy)?,
                    &moved_slot0,
                    &streams_resident,
                    &slot1_regions,
                )?;
                if let Some((w, at)) = group
                    .as_ref()
                    .and_then(|rg| patched_word_into_ranges(&copy, rg, placed, &slot0_runtime))
                {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{label} boot core {seq} word {w}: copy still addresses slot 0 (0x{at:010x})"
                    )));
                }
                if *orig == copy {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{label} boot core {seq}: second-slot copy still starts the slot-0 streams"
                    )));
                }
                boots.push((seq, copy));
            }
        }
        boots.sort_by_key(|(seq, _)| *seq);
        if boots.len() != loaded.imem_boots.len() {
            return Err(ExtRuntimeError::Validation(format!(
                "{label}: {} second-slot boots against {} loaded",
                boots.len(),
                loaded.imem_boots.len()
            )));
        }
        // Everything checked: upload the copy region once and read it back.
        upload_ddr_init(dev.as_ref(), new_lo, &image).map_err(device_error)?;
        let mut back = Vec::new();
        back.try_reserve_exact(image.len())
            .map_err(|e| ExtRuntimeError::Validation(format!("{label}: read-back buffer: {e}")))?;
        back.resize(image.len(), 0);
        dev.dma_read(new_lo, &mut back).map_err(|e| {
            ExtRuntimeError::Io(std::io::Error::other(format!(
                "{label}: read back copy region 0x{new_lo:010x}: {e}"
            )))
        })?;
        if back != image {
            return Err(ExtRuntimeError::Io(std::io::Error::other(format!(
                "{label}: second-slot copy region at 0x{new_lo:010x} reads back different"
            ))));
        }
        new_ddr.push(ddr);
        new_boots.push((v.rows, boots));
    }
    for (rows, boots) in new_boots {
        if let Some(pv) = sg.prefill_variants.iter_mut().find(|pv| pv.rows == rows) {
            pv.slot1_boots = Some(boots);
        }
    }
    sg._slot1_ddr.extend(new_ddr);
    sg.slot1_io = Some(slot1);
    Ok(())
}

#[cfg(test)]
fn load_subgraph(
    name: &str,
    mxq_bytes: &[u8],
    allow_a16: bool,
    backend: &PackBackend,
    dev: Option<&Arc<dyn AriesDevice>>,
    alloc: &mut BankAllocator,
    shared_io: Option<(u64, u64)>,
) -> Result<ResidentSubgraph> {
    let archive = MxqArchive::parse(mxq_bytes)?;
    load_subgraph_archive(
        name,
        &archive,
        allow_a16,
        false,
        allow_a16,
        backend,
        dev,
        alloc,
        shared_io,
        None,
        BankCap::Budget,
    )
}

pub(crate) fn has_proj_entry(reader: &MxqPackArchive, base_name: &str) -> bool {
    let manifest = reader.manifest();
    manifest.find_entry(&format!("{base_name}.mxq")).is_some()
        || manifest
            .find_entry(&format!("{base_name}_s0.mxq"))
            .is_some()
}

/// Inspect all `MxqSubgraph` entries in a `batched_gemm_v1` pack to compute the exact
/// `(max_in_bytes, max_out_bytes)` needed by `SharedIoArena` without multiplying `vocab_size`
/// by the body prefill batch size `M`.
pub(crate) fn pack_batched_arena_requirements(
    reader: &MxqPackArchive,
    base_max_in: usize,
    base_max_out: usize,
) -> Result<(usize, usize)> {
    if !reader.has_required_feature(FEATURE_BATCHED_GEMM_V1) {
        return Ok((base_max_in, base_max_out));
    }
    let mut max_in = base_max_in;
    let mut max_out = base_max_out;
    // Group sharded Single projections by base projection name to size contiguous multi-shard
    // waves accurately when batched variants span multiple local shards.
    let mut wave_out_by_base: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    for ent in &reader.manifest().entries {
        if ent.kind != EntryKind::MxqSubgraph {
            continue;
        }
        let owned;
        let bytes = match reader.entry_zero_copy_slice(&ent.name)? {
            Some(slice) => slice,
            None => {
                owned = reader.read_entry(&ent.name)?;
                owned.as_slice()
            }
        };
        let archive = MxqArchive::parse(bytes)?;
        let Some(ref gv) = archive.graph.gemm_variants else {
            continue;
        };
        let max_rows = gv.max_rows;
        if max_rows <= 1 {
            continue;
        }
        let Some(bundle) = archive.bundles.first() else {
            continue;
        };
        let Some(in_desc) = bundle.inputs.first() else {
            continue;
        };
        let Some(out_desc) = bundle.outputs.first() else {
            continue;
        };
        let in_row = in_desc.checked_padded_elements().ok_or_else(|| {
            ExtRuntimeError::Validation(format!("{}: input padded size overflow", ent.name))
        })?;
        let out_row = out_desc.checked_padded_elements().ok_or_else(|| {
            ExtRuntimeError::Validation(format!("{}: output padded size overflow", ent.name))
        })?;
        let sg_in = checked_dimension(max_rows.checked_mul(in_row), &ent.name)?;
        let sg_out = checked_dimension(max_rows.checked_mul(out_row), &ent.name)?;
        max_in = max_in.max(sg_in);
        max_out = max_out.max(sg_out);
        let is_global = matches!(
            select_pack_exec_mode(&archive),
            CoreMode::Global4 | CoreMode::Global8
        );
        if !is_global && let Some(stem) = ent.name.strip_suffix(".mxq") {
            let (base, shard_idx) = stem
                .rsplit_once("_s")
                .and_then(|(b, s)| s.parse::<usize>().ok().map(|idx| (b, idx)))
                .unwrap_or((stem, 0));
            wave_out_by_base
                .entry(base.to_owned())
                .or_default()
                .push((shard_idx, align_up_4k(sg_out)?));
        }
    }
    for shard_outs in wave_out_by_base.values_mut() {
        shard_outs.sort_by_key(|&(idx, _)| idx);
        for chunk in shard_outs.chunks(LOCAL_CORES.len()) {
            let mut sum = 0usize;
            for &(_, s) in chunk {
                sum = checked_dimension(sum.checked_add(s), "batched wave output arena")?;
            }
            max_out = max_out.max(sum);
        }
    }
    Ok((max_in, max_out))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_sharded_proj(
    reader: &MxqPackArchive,
    base_name: &str,
    backend: &PackBackend,
    dev: Option<&Arc<dyn AriesDevice>>,
    alloc: &mut BankAllocator,
    io: Option<&SharedIoArena>,
    shared_io: bool,
) -> Result<ShardedProj> {
    placement_begin(base_name, alloc);
    let proj = load_sharded_proj_inner(reader, base_name, backend, dev, alloc, io, shared_io)?;
    placement_end(&proj);
    Ok(proj)
}

fn load_sharded_proj_inner(
    reader: &MxqPackArchive,
    base_name: &str,
    backend: &PackBackend,
    dev: Option<&Arc<dyn AriesDevice>>,
    alloc: &mut BankAllocator,
    io: Option<&SharedIoArena>,
    shared_io: bool,
) -> Result<ShardedProj> {
    let allow_a16 = reader.has_required_feature(FEATURE_A16_S8S8_V1);
    let allow_batched = reader.has_required_feature(FEATURE_BATCHED_GEMM_V1);
    let allow_w6 = reader.has_required_feature(FEATURE_W6_PLANES_V1);
    let bank_cap = bank_resident_cap(reader);
    let active_arena = io.filter(|a| a.shared_io_enabled);
    let effective_shared_io = io.map_or(shared_io, |a| a.shared_io_enabled);
    let shared_base = active_arena.map(|a| (a.in_phy, a.out_phy));
    let trace = io.and_then(|arena| arena.trace.as_ref());
    let single = format!("{base_name}.mxq");
    if reader.manifest().find_entry(&single).is_some() {
        let raw = reader.read_entry(&single)?;
        let archive = MxqArchive::parse(&raw)?;
        let sg = load_subgraph_archive(
            &single,
            &archive,
            allow_a16,
            allow_batched,
            allow_w6,
            backend,
            dev,
            alloc,
            shared_base,
            trace,
            bank_cap,
        )?;
        if let Some(trace) = trace {
            trace.sink.note_mode(sg.exec_mode);
        }
        if let Some(arena) = active_arena {
            let max_in = sg.max_in_bytes();
            let max_out = sg.max_out_bytes();
            if max_in > arena.in_ddr_size {
                return Err(ExtRuntimeError::Validation(format!(
                    "{single}: shared_io input size {max_in} exceeds arena in_ddr_size {}",
                    arena.in_ddr_size
                )));
            }
            if align_up_4k(max_out)? > arena.out_ddr_size {
                return Err(ExtRuntimeError::Validation(format!(
                    "{single}: shared_io output size {max_out} exceeds arena out_ddr_size {}",
                    arena.out_ddr_size
                )));
            }
        }
        check_w6_layer_meta(reader, base_name, std::slice::from_ref(&sg))?;
        return Ok(ShardedProj {
            shards: vec![sg],
            shared_io: effective_shared_io,
        });
    }
    let mut shards = Vec::new();
    let mut wave_out_off = 0usize;
    for si in 0..64 {
        let name = format!("{base_name}_s{si}.mxq");
        if reader.manifest().find_entry(&name).is_none() {
            break;
        }
        let raw = reader.read_entry(&name)?;
        let archive = MxqArchive::parse(&raw)?;
        let is_global = matches!(
            select_pack_exec_mode(&archive),
            CoreMode::Global4 | CoreMode::Global8
        );
        // Reset 4 KiB-aligned shared output offset at each wave boundary (every shard for
        // Global4/Global8, or every 8 local shards for Single).
        if is_global || si % LOCAL_CORES.len() == 0 {
            wave_out_off = 0;
        }
        // Enforce 4 KiB alignment and separation per shard (matching compiler Single MXQv7
        // kind 1/2 I/O region alignment).
        let sio = if let Some((in_p, out_p)) = shared_base {
            let shard_out = out_p.checked_add(wave_out_off as u64).ok_or_else(|| {
                ExtRuntimeError::Validation(format!("{name}: shared_io out address overflow"))
            })?;
            Some((in_p, shard_out))
        } else {
            None
        };
        let sg = load_subgraph_archive(
            &name,
            &archive,
            allow_a16,
            allow_batched,
            allow_w6,
            backend,
            dev,
            alloc,
            sio,
            trace,
            bank_cap,
        )?;
        if let Some(trace) = trace {
            trace.sink.note_mode(sg.exec_mode);
        }
        let stride = align_up_4k(sg.max_out_bytes())?;
        let next_off = wave_out_off.checked_add(stride).ok_or_else(|| {
            ExtRuntimeError::Validation(format!("{name}: shared_io wave offset overflow"))
        })?;
        if let Some(arena) = active_arena {
            let max_in = sg.max_in_bytes();
            if max_in > arena.in_ddr_size {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: shared_io input size {max_in} exceeds arena in_ddr_size {}",
                    arena.in_ddr_size
                )));
            }
            if next_off > arena.out_ddr_size {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: shared_io wave output span {next_off} exceeds arena out_ddr_size {}",
                    arena.out_ddr_size
                )));
            }
        }
        wave_out_off = if is_global { 0 } else { next_off };
        shards.push(sg);
    }
    if shards.is_empty() {
        return Err(ExtRuntimeError::EntryNotFound(format!("{base_name}.mxq")));
    }
    check_w6_layer_meta(reader, base_name, &shards)?;
    let proj = ShardedProj {
        shards,
        shared_io: effective_shared_io,
    };
    proj.validate_input_dimensions()?;
    validate_shared_inputs(&proj.shards)?;
    Ok(proj)
}

/// Cross-check the projection's `xylo_quant.layers[]` entry (when the pack has one) against its
/// subgraphs: a W6 projection (`weight_bits = 6` with `w6_planes`) must consist of W6 subgraphs
/// with the same `K`, and any other projection of none.
fn check_w6_layer_meta(
    reader: &MxqPackArchive,
    base_name: &str,
    shards: &[ResidentSubgraph],
) -> Result<()> {
    let Some(layer) = reader
        .xylo_ext()
        .xylo_quant
        .as_ref()
        .and_then(|q| q.layers.iter().find(|l| l.name == base_name))
    else {
        return Ok(());
    };
    let meta = layer.w6_planes;
    if (layer.weight_bits == 6) != meta.is_some() {
        return Err(ExtRuntimeError::Validation(format!(
            "{base_name}: xylo_quant weight_bits={} disagrees with its w6_planes record",
            layer.weight_bits
        )));
    }
    for shard in shards {
        let ok = match meta {
            Some(m) => {
                shard.w6
                    && shard.k == m.k as usize
                    && m.factor == W6_PLANE_FACTOR
                    && m.a16_code_max == W6_A16_CODE_MAX
            }
            None => !shard.w6,
        };
        if !ok {
            return Err(ExtRuntimeError::Validation(format!(
                "{}: W6 planes record ({}, K={}) disagrees with xylo_quant layer {base_name} ({meta:?})",
                shard.name,
                if shard.w6 { "W6" } else { "not W6" },
                shard.k
            )));
        }
    }
    Ok(())
}

#[inline]
fn quantize_input_dynamic(x_f32: &[f32], in_scale: f32, dst_u8: &mut [u8]) -> f32 {
    let amax = crate::host_simd::amax_f32(x_f32);
    let dyn_in = (amax / 127.0).max(1e-7);
    let inv_dyn = 1.0 / dyn_in;
    let n = x_f32.len().min(dst_u8.len());
    crate::host_simd::quantize_a8_into(&x_f32[..n], inv_dyn, &mut dst_u8[..n]);
    dyn_in / in_scale.max(1e-12)
}

#[inline]
fn quantize_input_dynamic_a16_i32(x_f32: &[f32], max_w_l2: f32, dst_i32: &mut [i32]) -> f32 {
    let (amax, sum_sq) = crate::host_simd::amax_and_sum_sq_f64(x_f32);
    let l2 = sum_sq.sqrt() as f32;
    let guard_min = if max_w_l2 > 0.0 {
        (l2 * max_w_l2) / ARIES_ACC_I30_GUARD_MAX
    } else {
        0.0
    };
    let dyn_in = (amax / (ARIES_A16_MAX as f32)).max(guard_min).max(1e-9);
    let inv_dyn = 1.0 / dyn_in;
    for (d, &v) in dst_i32.iter_mut().zip(x_f32.iter()) {
        *d = (v * inv_dyn)
            .round()
            .clamp(ARIES_A16_MIN as f32, ARIES_A16_MAX as f32) as i32;
    }
    dyn_in
}

/// Pack `x_f32` into planar `PL_HL_S8S8` 128-byte K-tiles (`bytes[0..64]=hi_s8, bytes[64..128]=lo_s8`)
/// with dynamic peak scaling + Cauchy-Schwarz `i30` saturation guard, returning `dyn_in / in_scale`.
#[inline]
fn quantize_input_dynamic_a16(
    x_f32: &[f32],
    in_scale: f32,
    max_w_l2: f32,
    dst_u8: &mut [u8],
) -> f32 {
    let (amax, sum_sq) = crate::host_simd::amax_and_sum_sq_f64(x_f32);
    let l2 = sum_sq.sqrt() as f32;
    let guard_min = if max_w_l2 > 0.0 {
        (l2 * max_w_l2) / ARIES_ACC_I30_GUARD_MAX
    } else {
        0.0
    };
    let dyn_in = (amax / (ARIES_A16_MAX as f32)).max(guard_min).max(1e-9);
    let inv_dyn = 1.0 / dyn_in;
    crate::host_simd::quantize_a16_tiles_into(x_f32, inv_dyn, dst_u8);
    dyn_in / in_scale.max(1e-12)
}

/// Scale for a W6 projection with A16 codes `|q| <= 8159` and the A16
/// dynamic peak scaling, `max_w_l2` being the W6 guard norm ([`w6_guard_row_l2`]) so every
/// partial sum over `[H | L] . [4q ; q]` stays inside `i30`. Returns `dyn_in`.
fn w6_dynamic_scale(x_f32: &[f32], max_w_l2: f32) -> f32 {
    let (amax, sum_sq) = crate::host_simd::amax_and_sum_sq_f64(x_f32);
    let l2 = sum_sq.sqrt() as f32;
    let guard_min = if max_w_l2 > 0.0 {
        (l2 * max_w_l2) / ARIES_ACC_I30_GUARD_MAX
    } else {
        0.0
    };
    (amax / W6_A16_CODE_MAX as f32).max(guard_min).max(1e-9)
}

#[inline]
fn w6_code(v: f32, inv_dyn: f32) -> i32 {
    let limit = W6_A16_CODE_MAX as f32;
    (v * inv_dyn).round().clamp(-limit, limit) as i32
}

// The M=1 probe checks the logical codes before plane expansion.
fn quantize_w6_codes(x_f32: &[f32], max_w_l2: f32, dst_q: &mut [i32]) -> f32 {
    let dyn_in = w6_dynamic_scale(x_f32, max_w_l2);
    let inv_dyn = 1.0 / dyn_in;
    for (d, &v) in dst_q.iter_mut().zip(x_f32) {
        *d = w6_code(v, inv_dyn);
    }
    dyn_in
}

/// One A16 `PL_HL_S8S8` lane (`V = 256 * hi + lo`, `hi = (V + 128) >> 8`).
#[inline]
fn a16_lane_bytes(v: i32) -> (u8, u8) {
    let vc = v.clamp(ARIES_A16_MIN, ARIES_A16_MAX);
    let hi = (vc + 128) >> 8;
    ((hi as i8) as u8, ((vc - 256 * hi) as i8) as u8)
}

/// Write the W6 subgraph input for `K = x_f32.len()` logical values: `2K` A16 channels in 128 B
/// tiles, the first `K` holding `4q`, the last `K` holding `q` (`|q| <= 8159`). Returns
/// `dyn_in / in_scale` like [`quantize_input_dynamic_a16`]. The host only quantizes and shifts
/// the codes; the NPU adds both planes in one accumulator.
fn quantize_input_dynamic_a16_w6(
    x_f32: &[f32],
    in_scale: f32,
    max_w_l2: f32,
    dst_u8: &mut [u8],
) -> f32 {
    let dyn_in = w6_dynamic_scale(x_f32, max_w_l2);
    let inv_dyn = 1.0 / dyn_in;
    let bytes = x_f32.len().div_ceil(ARIES_TILE_IC) * 128;
    let (four, one) = dst_u8[..2 * bytes].split_at_mut(bytes);
    let tiles = four.as_chunks_mut::<128>().0.iter_mut().zip(one.as_chunks_mut::<128>().0);
    for (xs, (a, b)) in x_f32.chunks(ARIES_TILE_IC).zip(tiles) {
        if xs.len() < ARIES_TILE_IC {
            a.fill(0);
            b.fill(0);
        }
        for (lane, &v) in xs.iter().enumerate() {
            let code = w6_code(v, inv_dyn);
            (a[lane], a[64 + lane]) = a16_lane_bytes(W6_PLANE_FACTOR as i32 * code);
            (b[lane], b[64 + lane]) = a16_lane_bytes(code);
        }
    }
    dyn_in / in_scale.max(1e-12)
}

/// CPU-simulator form of [`quantize_input_dynamic_a16_w6`]: `dst_i32 = [4q ; q]` (`2K` codes).
fn quantize_input_dynamic_a16_w6_i32(x_f32: &[f32], max_w_l2: f32, dst_i32: &mut [i32]) -> f32 {
    let k = x_f32.len();
    let (h4, q) = dst_i32[..2 * k].split_at_mut(k);
    let dyn_in = w6_dynamic_scale(x_f32, max_w_l2);
    let inv_dyn = 1.0 / dyn_in;
    for ((d, qv), &v) in h4.iter_mut().zip(q).zip(x_f32) {
        *qv = w6_code(v, inv_dyn);
        *d = W6_PLANE_FACTOR as i32 * *qv;
    }
    dyn_in
}

thread_local! {
    /// Keep this thread's CPU-simulator projections on this thread (set by callers that already
    /// spread rows over threads, [`with_cpu_sim_serial_rows`]). Results do not change.
    static CPU_SIM_SERIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with this thread's CPU-simulator projections computed on this thread only, then
/// restore the previous setting, also when `f` panics.
pub(crate) fn with_cpu_sim_serial_rows<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            CPU_SIM_SERIAL.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(CPU_SIM_SERIAL.with(|c| c.replace(true)));
    f()
}

thread_local! {
    /// Make this thread's CPU-simulator A8/O8 projections round like the device path
    /// ([`dequant_o8`]) instead of in the simulator's historical order `(q * scale) *
    /// inv_ratio`, which its saved references were made with. Set through
    /// [`with_cpu_sim_device_order`] by `pack-probe`, `pack-mm`, `aries-rt pack-llm --cpu-sim` and
    /// `aries-rt pack-onnx --cpu-sim`, whose references are compared bit for bit with device output.
    static CPU_SIM_DEVICE_ORDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with this thread's CPU-simulator A8/O8 outputs in the device path's multiply order,
/// then restore the previous setting, also when `f` panics. The setting cannot outlive the call
/// or reach another thread.
pub fn with_cpu_sim_device_order<T>(f: impl FnOnce() -> T) -> T {
    /// Restores the previous setting when dropped. It lives only on this function's stack, so
    /// it is dropped on this thread, after `f`, in call order.
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            CPU_SIM_DEVICE_ORDER.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(CPU_SIM_DEVICE_ORDER.with(|c| c.replace(true)));
    f()
}

/// A CPU-simulator O8 output: the device path's order when `device_order` is set, otherwise
/// the simulator's historical one.
#[inline]
fn cpu_sim_o8(q: i8, scale: f32, inv_ratio: f32, device_order: bool) -> f32 {
    if device_order {
        dequant_o8(q, scale, inv_ratio)
    } else {
        (f32::from(q) * scale) * inv_ratio
    }
}

/// One O8 output value as the host dequantizes a device result: `q * (scale * inv_ratio)`.
#[inline]
fn dequant_o8(q: i8, scale: f32, inv_ratio: f32) -> f32 {
    f32::from(q) * (scale * inv_ratio)
}

#[inline]
fn dequant_into(raw: &[u8], out_scales: &[f32], inv_ratio: f32, dst: &mut [f32]) {
    let lim = raw.len().min(dst.len());
    let per_ch = out_scales.len() >= raw.len();
    let fallback = out_scales.first().copied().unwrap_or(1.0) * inv_ratio;
    let sc_slice = if per_ch { &out_scales[..lim] } else { &[] };
    crate::host_simd::dequant_o8_into(
        &raw[..lim],
        sc_slice,
        fallback,
        per_ch,
        inv_ratio,
        &mut dst[..lim],
    );
}

#[inline]
fn dequant_o16_into(raw: &[u8], n: usize, out_scales: &[f32], inv_ratio: f32, dst: &mut [f32]) {
    let per_ch = out_scales.len() >= n;
    let fallback = out_scales.first().copied().unwrap_or(1.0) * inv_ratio;
    let tiles = n.div_ceil(ARIES_TILE_OC);
    for t in 0..tiles {
        let base = t * 128;
        let o0 = t * ARIES_TILE_OC;
        let lim = ARIES_TILE_OC.min(n - o0);
        let sc_slice = if per_ch {
            &out_scales[o0..o0 + lim]
        } else {
            &[]
        };
        crate::host_simd::dequant_o16_tile_into(
            &raw[base..base + lim],
            &raw[base + ARIES_TILE_OC..base + ARIES_TILE_OC + lim],
            sc_slice,
            fallback,
            per_ch,
            inv_ratio,
            &mut dst[o0..o0 + lim],
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sharded_proj<const TRACE: bool>(
    proj: &ShardedProj,
    x_f32: &[f32],
    backend: &PackBackend,
    dev: Option<&Arc<dyn AriesDevice>>,
    io: Option<&mut SharedIoArena>,
    timeout_ms: u32,
    dst: &mut [f32],
    npu_ns: &mut u64,
) -> Result<()> {
    run_sharded_proj_at_offset::<TRACE>(proj, x_f32, backend, dev, io, timeout_ms, dst, npu_ns, 0)
}

#[allow(clippy::too_many_arguments)]
fn run_sharded_proj_at_offset<const TRACE: bool>(
    proj: &ShardedProj,
    x_f32: &[f32],
    backend: &PackBackend,
    dev: Option<&Arc<dyn AriesDevice>>,
    io: Option<&mut SharedIoArena>,
    timeout_ms: u32,
    dst: &mut [f32],
    npu_ns: &mut u64,
    token_offset: usize,
) -> Result<()> {
    proj.validate_buffers(x_f32.len(), dst.len())?;
    if matches!(backend, PackBackend::CpuSim) {
        let any_a8 = proj.shards.iter().any(|sh| !sh.in_is_16);
        let (x_q8, dyn_in_8) = if any_a8 {
            let mut x_u8 = vec![0u8; x_f32.len()];
            let amax = crate::host_simd::amax_f32(x_f32);
            let dyn_in = (amax / 127.0).max(1e-7);
            let inv_dyn = 1.0 / dyn_in;
            crate::host_simd::quantize_a8_into(x_f32, inv_dyn, &mut x_u8);
            let x_q: Vec<i8> = x_u8.into_iter().map(|b| b as i8).collect();
            (x_q, dyn_in)
        } else {
            (Vec::new(), 1.0)
        };
        let mut x_q16 = Vec::new();
        let mut off = 0usize;
        for chunk in proj.shards.chunks(proj.wave_size()) {
            for sh in chunk {
                let sim = sh.cpu_sim.as_ref().expect("cpu_sim");
                if sh.in_is_16 {
                    // Match device staging: wave-shared accumulator guard when `shared_io` is
                    // enabled, or each shard's own weight norm when staged separately.
                    let guard_w_l2 = if proj.shared_io {
                        chunk
                            .iter()
                            .filter(|p| {
                                p.in_is_16
                                    && p.w6 == sh.w6
                                    && p.k == sh.k
                                    && p.in_bytes == sh.in_bytes
                                    && p.in_scale.to_bits() == sh.in_scale.to_bits()
                            })
                            .map(|p| p.max_w_l2)
                            .fold(0.0, f32::max)
                    } else {
                        sh.max_w_l2
                    };
                    let dyn_in = if sh.w6 {
                        x_q16.resize(2 * sh.k, 0);
                        quantize_input_dynamic_a16_w6_i32(&x_f32[..sh.k], guard_w_l2, &mut x_q16)
                    } else {
                        x_q16.resize(sh.k, 0);
                        quantize_input_dynamic_a16_i32(&x_f32[..sh.k], guard_w_l2, &mut x_q16)
                    };
                    let inv_ratio = dyn_in / sh.in_scale.max(1e-12);
                    sim.run_a16_into(&x_q16, &sh.out_scales, inv_ratio, &mut dst[off..off + sh.n]);
                } else {
                    let inv_ratio = dyn_in_8 / sh.in_scale.max(1e-12);
                    sim.run_i8_into(&x_q8, &sh.out_scales, inv_ratio, &mut dst[off..off + sh.n]);
                }
                off += sh.n;
            }
        }
        // CpuSim executes strictly on host CPU; zero hardware NPU dispatch time is charged.
        return Ok(());
    }

    let dev = dev.ok_or_else(|| ExtRuntimeError::Validation("no device".into()))?;
    let io = io.ok_or_else(|| ExtRuntimeError::Validation("no shared I/O arena".into()))?;
    io.ensure_usable()?;
    io.validate_pin_capacity(&proj.shards)?;
    let counters = io.counters();
    let mut global_off = 0usize;

    for chunk in proj.shards.chunks(proj.wave_size()) {
        trace_dispatch!(TRACE, io, token_offset, "m1", &chunk[0], 1, |trace| {
            let (core_mask, inv_ratios) = io.stage_wave(dev.as_ref(), chunk, x_f32, &mut trace)?;
            let op = CqBatchOp {
                core_mask,
                cq_value: 0,
                flags: ARIES_OPEN_OP_WAIT_DONE,
                timeout_ms,
            };
            io.submit_dispatch(
                dev.as_ref(),
                op,
                None,
                || format!("{}: submit_batch", chunk[0].name),
                npu_ns,
                &mut trace,
            )?;

            let wave_start = io.read_wave_output(chunk, &mut trace)?;
            for (idx, p) in chunk.iter().enumerate() {
                let end = checked_dimension(global_off.checked_add(p.n), &p.name)?;
                let output = dst.get_mut(global_off..end).ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "{}: output range {global_off}..{end} exceeds projection output capacity",
                        p.name
                    ))
                })?;
                let raw = io.read_shard_output(p, wave_start, &mut trace)?;
                let t_dequant = Instant::now();
                p.dequant_m1(raw, inv_ratios[idx], output);
                counters.dequant_since(t_dequant);
                if let Some(probe) = trace.m1_probe() {
                    probe
                        .lock()
                        .unwrap()
                        .check(p, global_off, inv_ratios[idx], raw, output)?;
                }
                global_off = end;
            }
        });
    }
    Ok(())
}

/// Reorder row-major batched activation tiles `[m_rows, k_tiles, tile_bytes]` into
/// silicon-verified `PlanarTileMajor` order:
/// `[parity][super_chunk][j][HI: m_rows x 64 B][LO: m_rows x 64 B]` (A16) or
/// `[parity][super_chunk][j][m_rows x 64 B]` (A8).
fn pack_batched_planar_tile_major_into(
    row_major: &[u8],
    m_rows: usize,
    k_tiles: usize,
    in_is_16: bool,
    super_lim: usize,
    dst: &mut [u8],
) {
    let step = super_lim.max(2);
    let mut tile_order = Vec::with_capacity(k_tiles);
    for parity in 0..2usize {
        let mut s = 0usize;
        while s < k_tiles {
            let c = (k_tiles - s).min(step);
            let even_c = c.div_ceil(2);
            let q = if parity == 0 { even_c } else { c - even_c };
            for j in 0..q {
                tile_order.push(s + parity + 2 * j);
            }
            s += c;
        }
    }
    let tile_block_bytes = m_rows * if in_is_16 { 128 } else { 64 };
    debug_assert_eq!(tile_order.len() * tile_block_bytes, dst.len());
    let copy_tiles = |kts: &[usize], out: &mut [u8]| {
        let mut out_off = 0usize;
        for &kt in kts {
            if in_is_16 {
                for row in 0..m_rows {
                    let src_off = (row * k_tiles + kt) * 128;
                    out[out_off..out_off + 64]
                        .copy_from_slice(&row_major[src_off..src_off + 64]);
                    out_off += 64;
                }
                for row in 0..m_rows {
                    let src_off = (row * k_tiles + kt) * 128 + 64;
                    out[out_off..out_off + 64]
                        .copy_from_slice(&row_major[src_off..src_off + 64]);
                    out_off += 64;
                }
            } else {
                for row in 0..m_rows {
                    let src_off = (row * k_tiles + kt) * 64;
                    out[out_off..out_off + 64]
                        .copy_from_slice(&row_major[src_off..src_off + 64]);
                    out_off += 64;
                }
            }
        }
    };
    let n_threads = crate::host_simd::host_thread_cap().min(tile_order.len());
    if dst.len() >= 65_536 && n_threads > 1 {
        let per = tile_order.len().div_ceil(n_threads);
        let mut chunk_lens = Vec::with_capacity(n_threads);
        let mut t_ranges = Vec::with_capacity(n_threads);
        let mut idx = 0usize;
        while idx < tile_order.len() {
            let take = per.min(tile_order.len() - idx);
            t_ranges.push(idx..idx + take);
            chunk_lens.push(take * tile_block_bytes);
            idx += take;
        }
        crate::host_simd::parallel_for_chunks_mut(dst, &chunk_lens, n_threads, |ci, out_c| {
            copy_tiles(&tile_order[t_ranges[ci].clone()], out_c);
        });
    } else {
        copy_tiles(&tile_order, dst);
    }
}

/// Reorder row-major batched activation tiles `[m_rows, k_tiles, tile_bytes]` into
/// parity-separated super-chunk order matching legacy `ParityChunkRow` DMA.
fn pack_batched_parity_chunk_row_into(
    row_major: &[u8],
    m_rows: usize,
    k_tiles: usize,
    tile_bytes: usize,
    super_lim: usize,
    dst: &mut [u8],
) {
    let step = super_lim.max(2);
    let mut out_off = 0usize;
    for parity in 0..2usize {
        let mut s = 0usize;
        while s < k_tiles {
            let c = (k_tiles - s).min(step);
            let even_c = c.div_ceil(2);
            let q = if parity == 0 { even_c } else { c - even_c };
            for row in 0..m_rows {
                for j in 0..q {
                    let kt = s + parity + 2 * j;
                    let src_off = (row * k_tiles + kt) * tile_bytes;
                    dst[out_off..out_off + tile_bytes]
                        .copy_from_slice(&row_major[src_off..src_off + tile_bytes]);
                    out_off += tile_bytes;
                }
            }
            s += c;
        }
    }
    debug_assert_eq!(out_off, dst.len());
}

/// Dequantize silicon-verified `PlanarPerOcTile` batched output
/// (`[oc_tile][HI: m_rows x 64 B][LO: m_rows x 64 B]` for O16, or `[oc_tile][m_rows x 64 B]` for O8)
/// directly into row-major `[rows_valid, total_n]` at `(row_off, global_off)` at 0 ULP vs M=1.
#[allow(clippy::too_many_arguments)]
fn dequant_planar_per_oc_tile_into(
    raw: &[u8],
    m_rows: usize,
    rows_valid: usize,
    n: usize,
    out_is_16: bool,
    out_scales: &[f32],
    inv_ratios: &[f32],
    row_off: usize,
    total_n: usize,
    global_off: usize,
    dst_rows: &mut [f32],
) {
    let oc_tiles = n.div_ceil(ARIES_TILE_OC);
    let tile_bytes = if out_is_16 { 128usize } else { 64usize };
    let oc_stride = m_rows * tile_bytes;
    let per_ch = out_scales.len() >= n;
    let fallback_scale = out_scales.first().copied().unwrap_or(1.0);
    let dequant_rows = |r_start: usize, row_dst: &mut [f32]| {
        let count = row_dst.len() / total_n;
        for t in 0..oc_tiles {
            let base = t * oc_stride;
            let o0 = t * ARIES_TILE_OC;
            let lim = ARIES_TILE_OC.min(n - o0);
            let sc_slice = if per_ch {
                &out_scales[o0..o0 + lim]
            } else {
                &[]
            };
            if out_is_16 {
                let lo_base = base + m_rows * 64;
                for local_r in 0..count {
                    let r = r_start + local_r;
                    let inv_ratio = inv_ratios[r];
                    let hi_row = &raw[base + r * 64..base + r * 64 + lim];
                    let lo_row = &raw[lo_base + r * 64..lo_base + r * 64 + lim];
                    let out_base = local_r * total_n + global_off + o0;
                    crate::host_simd::dequant_o16_tile_into(
                        hi_row,
                        lo_row,
                        sc_slice,
                        fallback_scale * inv_ratio,
                        per_ch,
                        inv_ratio,
                        &mut row_dst[out_base..out_base + lim],
                    );
                }
            } else {
                let sc_slice = if per_ch {
                    &out_scales[o0..o0 + lim]
                } else {
                    &[]
                };
                for local_r in 0..count {
                    let r = r_start + local_r;
                    let inv_ratio = inv_ratios[r];
                    let row_raw = &raw[base + r * 64..base + r * 64 + lim];
                    let out_base = local_r * total_n + global_off + o0;
                    crate::host_simd::dequant_o8_into(
                        row_raw,
                        sc_slice,
                        fallback_scale * inv_ratio,
                        per_ch,
                        inv_ratio,
                        &mut row_dst[out_base..out_base + lim],
                    );
                }
            }
        }
    };

    let out_slice = &mut dst_rows[row_off * total_n..(row_off + rows_valid) * total_n];
    let n_threads = crate::host_simd::host_thread_cap().min(rows_valid);
    if rows_valid >= 16 && rows_valid.saturating_mul(n) >= 65_536 && n_threads > 1 {
        let rows_per_chunk = rows_valid.div_ceil(n_threads);
        let mut chunk_lens = Vec::with_capacity(n_threads);
        let mut r_starts = Vec::with_capacity(n_threads);
        let mut r = 0usize;
        while r < rows_valid {
            let take = rows_per_chunk.min(rows_valid - r);
            r_starts.push(r);
            chunk_lens.push(take * total_n);
            r += take;
        }
        crate::host_simd::parallel_for_chunks_mut(
            out_slice,
            &chunk_lens,
            n_threads,
            |ci, chunk| dequant_rows(r_starts[ci], chunk),
        );
    } else {
        dequant_rows(0, out_slice);
    }
}

fn stage_batched_rows_into(
    shard: &ResidentSubgraph,
    var: &BatchedVariant,
    rows_valid: usize,
    x_rows: &[f32],
    max_w_l2: f32,
    dst: &mut [u8],
    row_major_scratch: &mut Vec<u8>,
) -> Vec<f32> {
    let k = shard.k;
    let row_bytes = var.in_row_bytes;
    let m_rows = var.rows;
    let needs_repack = matches!(
        var.input_layout,
        GemmInputLayout::PlanarTileMajor | GemmInputLayout::ParityChunkRow
    );
    let mut inv_ratios = vec![0.0f32; rows_valid];
    {
        let target: &mut [u8] = if needs_repack {
            row_major_scratch.resize(var.in_bytes, 0);
            row_major_scratch.as_mut_slice()
        } else {
            dst
        };
        let in_is_16 = shard.in_is_16;
        let w6 = shard.w6;
        let in_scale = shard.in_scale;
        let quant_chunk = |r_start: usize, dst_chunk: &mut [u8], ratio_chunk: &mut [f32]| {
            for (local_r, ratio_out) in ratio_chunk.iter_mut().enumerate() {
                let r = r_start + local_r;
                let x_row = &x_rows[r * k..(r + 1) * k];
                let row_dst = &mut dst_chunk[local_r * row_bytes..(local_r + 1) * row_bytes];
                *ratio_out = if w6 {
                    quantize_input_dynamic_a16_w6(x_row, in_scale, max_w_l2, row_dst)
                } else if in_is_16 {
                    quantize_input_dynamic_a16(x_row, in_scale, max_w_l2, row_dst)
                } else {
                    let ratio = quantize_input_dynamic(x_row, in_scale, &mut row_dst[..k]);
                    if row_bytes > k {
                        row_dst[k..].fill(0);
                    }
                    ratio
                };
            }
        };
        let valid_target = &mut target[..rows_valid * row_bytes];
        let n_threads = crate::host_simd::host_thread_cap().min(rows_valid);
        if rows_valid >= 16 && rows_valid.saturating_mul(k) >= 65_536 && n_threads > 1 {
            let rows_per_chunk = rows_valid.div_ceil(n_threads);
            let mut dst_lens = Vec::with_capacity(n_threads);
            let mut rat_lens = Vec::with_capacity(n_threads);
            let mut r_starts = Vec::with_capacity(n_threads);
            let mut r = 0usize;
            while r < rows_valid {
                let take = rows_per_chunk.min(rows_valid - r);
                r_starts.push(r);
                dst_lens.push(take * row_bytes);
                rat_lens.push(take);
                r += take;
            }
            crate::host_simd::parallel_for_chunks_mut2(
                valid_target,
                &dst_lens,
                &mut inv_ratios,
                &rat_lens,
                n_threads,
                |ci, dst_c, rat_c| quant_chunk(r_starts[ci], dst_c, rat_c),
            );
        } else {
            quant_chunk(0, valid_target, &mut inv_ratios);
        }
        if rows_valid < m_rows {
            target[rows_valid * row_bytes..m_rows * row_bytes].fill(0);
        }
    }
    if needs_repack {
        let tile_bytes = if shard.in_is_16 {
            ARIES_TILE_IC * 2
        } else {
            ARIES_TILE_IC
        };
        let k_tiles = row_bytes / tile_bytes;
        match var.input_layout {
            GemmInputLayout::PlanarTileMajor => pack_batched_planar_tile_major_into(
                row_major_scratch.as_slice(),
                m_rows,
                k_tiles,
                shard.in_is_16,
                var.k_super_lim,
                dst,
            ),
            GemmInputLayout::ParityChunkRow => pack_batched_parity_chunk_row_into(
                row_major_scratch.as_slice(),
                m_rows,
                k_tiles,
                tile_bytes,
                var.k_super_lim,
                dst,
            ),
            GemmInputLayout::RowMajor | GemmInputLayout::TileMajor => unreachable!(),
        }
    }
    inv_ratios
}

/// Projection dispatch context shared by the phases of an overlapped batched prefill.
/// Moves one prompt chunk's activations to and from its arena slot outside the dispatch calls,
/// so with two slots that DMA runs while the other chunk's dispatch executes
/// (`prefill_slots = 2`). Every transfer first checks the shared [`DispatchLedger`] and refuses
/// to touch a range the dispatch in flight uses; the first failure is kept and refuses all later
/// transfers, and the runner then marks its arena aborted.
pub(crate) struct SlotDma {
    dev: Arc<dyn AriesDevice>,
    keep: DdrKeepSwitch,
    ledger: Arc<Mutex<DispatchLedger>>,
    counters: Arc<DispatchCounters>,
    pin_parts: Option<usize>,
    poll_threshold: usize,
    /// Pinned buffers by (direction, length), with the transfer count of their last use.
    pins: BTreeMap<(bool, usize), (PinnedHostBuffer, u64)>,
    uses: u64,
    quarantined: Vec<PinnedHostBuffer>,
    failed: Option<String>,
    /// The arena's dispatch trace for the current prefill call (see [`SlotDma::follow_trace`]).
    trace: Option<ArenaDispatchTrace>,
}

/// Bytes of slot transfer buffers kept pinned at once; the least recently used one is released
/// to make room.
const SLOT_PIN_BYTES: usize = 256 << 20;

impl SlotDma {
    /// Transfers for `io`'s second slot; `None` when the arena has none.
    pub(crate) fn new(io: &SharedIoArena) -> Option<Self> {
        Some(Self {
            dev: io.dev.clone(),
            keep: io.keep.clone(),
            ledger: io.ledger.clone()?,
            counters: io.counters(),
            pin_parts: io.pin_parts,
            poll_threshold: io.poll_threshold,
            pins: BTreeMap::new(),
            uses: 0,
            quarantined: Vec::new(),
            failed: None,
            trace: None,
        })
    }

    /// Record later transfers in `io`'s dispatch trace under its current phase. Called at the
    /// start of each traced prefill call.
    pub(crate) fn follow_trace(&mut self, io: &SharedIoArena) {
        self.trace.clone_from(&io.trace);
    }

    /// Record `transfer` for the chunk that starts at prompt token `token`.
    fn trace_transfer(&self, token: usize, transfer: SlotTransfer<'_>) {
        if let Some(trace) = self.trace.as_ref().filter(|trace| trace.sink.is_enabled()) {
            let context = TraceContext {
                phase: trace.context.phase,
                token,
            };
            trace.sink.slot_transfer(context, transfer);
        }
    }

    pub(crate) fn failure(&self) -> Option<&str> {
        self.failed.as_deref()
    }

    fn fail(&mut self, msg: String) -> ExtRuntimeError {
        self.failed.get_or_insert_with(|| msg.clone());
        lock_ledger(&self.ledger)
            .poisoned
            .get_or_insert_with(|| msg.clone());
        ExtRuntimeError::Validation(msg)
    }

    fn check(&mut self, addr: u64, len: usize) -> Result<()> {
        if let Some(reason) = &self.failed {
            return Err(ExtRuntimeError::Validation(format!(
                "slot DMA disabled after an earlier failure: {reason}"
            )));
        }
        let end = addr.checked_add(len as u64);
        let clash = {
            let l = lock_ledger(&self.ledger);
            match end {
                _ if l.poisoned.is_some() => Some(format!(
                    "the arena is poisoned ({})",
                    l.poisoned.as_deref().unwrap_or_default()
                )),
                None => Some("wraps the address space".to_string()),
                Some(_) if l.unknown => Some("a dispatch of unrecorded I/O is in flight".into()),
                Some(end) => l
                    .ranges
                    .iter()
                    .find(|&&(s, e)| addr < e && s < end)
                    .map(|&(s, e)| format!("overlaps in-flight range 0x{s:010x}..0x{e:010x}")),
            }
        };
        match clash {
            Some(why) => Err(self.fail(format!("slot DMA 0x{addr:010x} + {len} B refused: {why}"))),
            None => Ok(()),
        }
    }

    fn buf(&mut self, to_device: bool, len: usize) -> Result<&mut PinnedHostBuffer> {
        self.uses += 1;
        if !self.pins.contains_key(&(to_device, len)) {
            // Room for one more: release the least recently used buffers past either budget.
            loop {
                let bytes: usize = self.pins.keys().map(|&(_, l)| l).sum();
                if self.pins.len() < MAX_EXACT_PIN_SLOTS
                    && bytes.saturating_add(len) <= SLOT_PIN_BYTES
                {
                    break;
                }
                let Some(key) = self
                    .pins
                    .iter()
                    .min_by_key(|(_, (_, used))| *used)
                    .map(|(k, _)| *k)
                else {
                    break;
                };
                if let Some((mut old, _)) = self.pins.remove(&key)
                    && let Err(e) = old.try_unpin()
                {
                    // Kept for a later release; the slot stops here.
                    self.quarantined.push(old);
                    return Err(self.fail(format!("slot DMA buffer release failed: {e}")));
                }
            }
            let dir = if to_device {
                DmaDirection::ToDevice
            } else {
                DmaDirection::FromDevice
            };
            match pin_exact(
                &self.dev,
                &self.keep,
                len,
                dir,
                self.pin_parts,
                self.poll_threshold,
            ) {
                Ok(buf) => {
                    self.pins.insert((to_device, len), (buf, 0));
                }
                Err(boxed) => {
                    let (quarantined, err) = *boxed;
                    // A buffer the driver may still hold is kept and stops the slot; a clean
                    // failure registered nothing, so it fails only this transfer.
                    if quarantined.pinned_chunk_count() != 0 {
                        self.quarantined.push(quarantined);
                        return Err(self.fail(format!("slot DMA pin of {len} B failed: {err}")));
                    }
                    return Err(ExtRuntimeError::Validation(format!(
                        "slot DMA pin of {len} B failed cleanly: {err}"
                    )));
                }
            }
        }
        let uses = self.uses;
        self.pins
            .get_mut(&(to_device, len))
            .map(|(buf, used)| {
                *used = uses;
                buf
            })
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!("slot DMA buffer of {len} B missing"))
            })
    }

    /// Write `bytes` to device address `addr`; returns when the transfer started and ended.
    pub(crate) fn upload(&mut self, addr: u64, bytes: &[u8]) -> Result<[Instant; 2]> {
        self.check(addr, bytes.len())?;
        let t_io = Instant::now();
        let res = {
            let buf = self.buf(true, bytes.len())?;
            buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
            arena_write(buf, addr, bytes.len(), 1)
        };
        let t_end = self.counters.dma_in_since(t_io);
        res.map(|()| [t_io, t_end]).map_err(|e| {
            let err = self.fail(format!("slot input DMA write at 0x{addr:010x} failed: {e}"));
            e.resume_panic();
            err
        })
    }

    /// Release every pinned buffer; any that cannot be released is kept and reported.
    pub(crate) fn shutdown(&mut self) -> Result<()> {
        // Release the trace sink first, so the arena's shutdown can finish the trace.
        self.trace = None;
        let mut first_err = None;
        for buf in self
            .pins
            .values_mut()
            .map(|(buf, _)| buf)
            .chain(self.quarantined.iter_mut())
        {
            if let Err(e) = buf.try_unpin() {
                first_err.get_or_insert(e);
            }
        }
        match first_err {
            // Registrations that failed to release stay owned here; no dispatch may follow.
            Some(e) => Err(self.fail(format!("slot DMA pins not released: {e}"))),
            None => Ok(()),
        }
    }

    /// Read `len` bytes at device address `addr`; returns them with when the transfer started
    /// and ended.
    pub(crate) fn download(&mut self, addr: u64, len: usize) -> Result<(Vec<u8>, [Instant; 2])> {
        self.check(addr, len)?;
        let t_io = Instant::now();
        let res = {
            let buf = self.buf(false, len)?;
            arena_read(buf, addr, len, 1).map(|()| buf.as_slice()[..len].to_vec())
        };
        let t_end = self.counters.dma_out_since(t_io);
        res.map(|bytes| (bytes, [t_io, t_end])).map_err(|e| {
            let err = self.fail(format!("slot output DMA read at 0x{addr:010x} failed: {e}"));
            e.resume_panic();
            err
        })
    }
}

pub(crate) struct PrefillNpu<'a, const TRACE: bool> {
    pub(crate) backend: &'a PackBackend,
    pub(crate) dev: Option<&'a Arc<dyn AriesDevice>>,
    pub(crate) io: Option<&'a mut SharedIoArena>,
    pub(crate) timeout_ms: u32,
    pub(crate) npu_ns: &'a mut u64,
}

/// One projection of an overlapped-prefill NPU phase: reads chunk buffer `input` and writes
/// `rows * proj` outputs into chunk buffer `output`.
pub(crate) struct PrefillJob<'p, B> {
    pub(crate) proj: &'p ShardedProj,
    pub(crate) input: B,
    pub(crate) output: B,
}

/// Host-quantized input of a single-dispatch batched projection, prepared before its dispatch.
pub(crate) struct StagedRows {
    m_rows: usize,
    rows: usize,
    bytes: Vec<u8>,
    inv_ratios: Vec<f32>,
    quant_ns: u64,
    /// Arena slot the dispatch uses (`1` only with a second slot, see [`SlotDma`]).
    slot: usize,
    /// The input is already in the slot (written by [`prefill_upload`]).
    uploaded: bool,
    /// The output may stay in the slot until [`prefill_flush`] reads it.
    defer_output: bool,
}

/// Raw output of a completed single-dispatch batched projection awaiting dequantization.
pub(crate) struct RawRows {
    m_rows: usize,
    rows: usize,
    bytes: Vec<u8>,
    inv_ratios: Vec<f32>,
    /// `(address, length)` of an output still in its arena slot; [`prefill_flush`] reads it.
    in_slot: Option<(u64, usize)>,
    /// With tracing, the dispatch's shard name for the `slot_dma` record of that read.
    traced_name: Option<Box<str>>,
}

/// Chunk activation buffers addressed by a model-specific buffer id, plus the staged inputs of
/// the next NPU phase and the deferred outputs of the last one.
pub(crate) trait PrefillChunk<B: Copy> {
    fn rows(&self) -> usize;
    fn buf(&mut self, id: B) -> &mut Vec<f32>;
    fn staged(&mut self) -> &mut Vec<Option<StagedRows>>;
    fn pending(&mut self) -> &mut Vec<(usize, RawRows)>;
    /// Arena slot of this chunk's dispatches when the runner uses two (`0` otherwise).
    fn slot(&self) -> usize {
        0
    }
}

impl ShardedProj {
    fn total_n(&self) -> usize {
        self.shards.iter().map(|s| s.n).sum()
    }

    /// Whether a batched prefill variant covers `rows` input rows (one batched dispatch per wave).
    /// Name of the projection's first shard, for logs.
    pub(crate) fn label(&self) -> &str {
        self.shards
            .first()
            .map_or("projection", |s| s.name.as_str())
    }

    /// Whether this projection could take a second slot at all: one shard on the shared arena
    /// with batched variants, none of them started through an IMEM bootstrap (see
    /// [`attach_second_slot`]). Checked before the second slot is allocated.
    pub(crate) fn second_slot_candidate(&self) -> bool {
        #[cfg(test)]
        let handoff_ok = tests::ALLOW_IMEM_HANDOFF.with(std::cell::Cell::get);
        #[cfg(not(test))]
        let handoff_ok = false;
        self.shards.len() == 1
            && self.shared_io
            && !self.shards[0].prefill_variants.is_empty()
            && self.shards[0]
                .prefill_variants
                .iter()
                .all(|pv| handoff_ok || pv.imem_boots.is_empty())
    }

    /// The shard and variant of the single dispatch that runs `rows` rows.
    fn single_dispatch(&self, rows: usize) -> Result<(&ResidentSubgraph, &BatchedVariant)> {
        let m_rows = self.single_dispatch_rows(rows).ok_or_else(|| {
            ExtRuntimeError::Validation(format!(
                "{}: {rows} rows are not one dispatch",
                self.label()
            ))
        })?;
        let shard = &self.shards[0];
        let var = shard.variant_for_rows(m_rows).ok_or_else(|| {
            ExtRuntimeError::Validation(format!("{}: no variant for {m_rows} rows", self.label()))
        })?;
        Ok((shard, var))
    }

    /// Slot-0 address and length of the output region of the dispatch that runs `rows` rows.
    pub(crate) fn output_region(&self, rows: usize) -> Result<(u64, usize)> {
        let (_, var) = self.single_dispatch(rows)?;
        let (_, out) = self.slot_io(0, var.rows)?;
        Ok((out, var.out_bytes))
    }

    /// Write `bytes`, the region's full length, over the output region of the dispatch that runs
    /// `rows` rows. Only while no dispatch is in flight.
    pub(crate) fn write_output_region(
        &self,
        dev: &Arc<dyn AriesDevice>,
        rows: usize,
        bytes: &[u8],
    ) -> Result<()> {
        let (out, len) = self.output_region(rows)?;
        if bytes.len() != len {
            return Err(ExtRuntimeError::Validation(format!(
                "{}: {} bytes for a {len}-byte output region",
                self.label(),
                bytes.len()
            )));
        }
        dev.dma_write(out, bytes).map_err(ExtRuntimeError::from)
    }

    /// Read the output region of the dispatch that runs `rows` rows. Only while no dispatch is
    /// in flight.
    pub(crate) fn read_output_region(
        &self,
        dev: &Arc<dyn AriesDevice>,
        rows: usize,
    ) -> Result<Vec<u8>> {
        let (out, len) = self.output_region(rows)?;
        let mut back = Vec::new();
        back.try_reserve_exact(len).map_err(|e| {
            ExtRuntimeError::Validation(format!("{}: output read: {e}", self.label()))
        })?;
        back.resize(len, 0);
        dev.dma_read(out, &mut back)
            .map_err(ExtRuntimeError::from)?;
        Ok(back)
    }

    /// Dequantize `raw`, the output region of the dispatch that runs `rows` rows of `x_rows`,
    /// with the readback's own dequantizer into row-major `rows x n`.
    pub(crate) fn decode_output_region(
        &self,
        rows: usize,
        x_rows: &[f32],
        raw: &[u8],
    ) -> Result<Vec<f32>> {
        let (shard, var, inv_ratios) = self.output_codec(rows, x_rows)?;
        if raw.len() != var.out_bytes {
            return Err(ExtRuntimeError::Validation(format!(
                "{}: {} bytes for a {}-byte output region",
                self.label(),
                raw.len(),
                var.out_bytes
            )));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(rows * shard.n).map_err(|e| {
            ExtRuntimeError::Validation(format!("{}: decoded output: {e}", self.label()))
        })?;
        out.resize(rows * shard.n, 0.0);
        dequant_batched_shard_into(shard, var, raw, &inv_ratios, rows, 0, shard.n, 0, &mut out);
        Ok(out)
    }

    /// The raw output region the dispatch that runs `rows` rows of `x_rows` must leave for its
    /// dequantized output to be `want` (row-major `rows x n`), and the offsets the readback reads
    /// it from. Each code is solved from `want` and then decoded again with the readback's own
    /// dequantizer. A value that no code decodes to, or that several codes could (a zero,
    /// subnormal or non-finite factor), is refused, so at the read offsets these are the only
    /// bytes that give `want`.
    pub(crate) fn expected_output_region(
        &self,
        rows: usize,
        x_rows: &[f32],
        want: &[f32],
    ) -> Result<(Vec<u8>, Vec<usize>)> {
        let (shard, var, inv_ratios) = self.output_codec(rows, x_rows)?;
        let label = self.label();
        let n = shard.n;
        if want.len() != rows * n {
            return Err(ExtRuntimeError::Validation(format!(
                "{label}: {} reference values for {rows} x {n}",
                want.len()
            )));
        }
        let per_ch = shard.out_scales.len() >= n;
        let fallback = shard.out_scales.first().copied().unwrap_or(1.0);
        // The O16 decoder reads `(hi as i8) * 256 + (lo as i8)`.
        let (q_min, q_max) = if shard.out_is_16 {
            (-32_896.0f32, 32_639.0f32)
        } else {
            (-128.0, 127.0)
        };
        let mut raw = Vec::new();
        raw.try_reserve_exact(var.out_bytes)
            .map_err(|e| ExtRuntimeError::Validation(format!("{label}: expected output: {e}")))?;
        raw.resize(var.out_bytes, 0u8);
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(rows * n * (1 + usize::from(shard.out_is_16)))
            .map_err(|e| ExtRuntimeError::Validation(format!("{label}: read offsets: {e}")))?;
        for r in 0..rows {
            for c in 0..n {
                let factor = if per_ch {
                    shard.out_scales[c]
                } else {
                    fallback
                } * inv_ratios[r];
                let v = want[r * n + c];
                let q = (v / factor).round();
                if !factor.is_normal() || !v.is_finite() || !(q_min..=q_max).contains(&q) {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{label}: row {r} col {c}: reference {v} with factor {factor} fixes no \
                         single raw code"
                    )));
                }
                let q = q as i32;
                let (hi, lo) = output_offsets(var, shard.out_is_16, r, c);
                let codes = match lo {
                    None => [Some((hi, q)), None],
                    Some(lo) => {
                        let l = (q + 128).rem_euclid(256) - 128;
                        [Some((hi, (q - l) >> 8)), Some((lo, l))]
                    }
                };
                for (off, code) in codes.into_iter().flatten() {
                    // In range by the layout check in `output_codec`.
                    raw[off] = code as i8 as u8;
                    offsets.push(off);
                }
            }
        }
        let back = self.decode_output_region(rows, x_rows, &raw)?;
        if let Some(i) = back
            .iter()
            .zip(want)
            .position(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(ExtRuntimeError::Validation(format!(
                "{label}: row {} col {}: no raw code decodes to the reference {}",
                i / n,
                i % n,
                want[i]
            )));
        }
        Ok((raw, offsets))
    }

    /// Shard, variant and per-row inverse ratios of the single dispatch that runs `rows` rows of
    /// `x_rows`, after checking that its output region holds every byte the readback reads.
    fn output_codec(
        &self,
        rows: usize,
        x_rows: &[f32],
    ) -> Result<(&ResidentSubgraph, &BatchedVariant, Vec<f32>)> {
        let (shard, var) = self.single_dispatch(rows)?;
        let staged = stage_single_dispatch(self, rows, x_rows).ok_or_else(|| {
            ExtRuntimeError::Validation(format!(
                "{}: {rows} input rows do not stage as one dispatch",
                self.label()
            ))
        })?;
        let tiles = shard.n.div_ceil(ARIES_TILE_OC);
        let fits = match var.output_layout {
            GemmOutputLayout::RowMajor => {
                let row = if shard.out_is_16 {
                    tiles * 128
                } else {
                    shard.n
                };
                row <= var.out_row_bytes
                    && rows
                        .checked_mul(var.out_row_bytes)
                        .is_some_and(|b| b <= var.out_bytes)
            }
            GemmOutputLayout::PlanarPerOcTile => {
                let tile_bytes = if shard.out_is_16 { 128 } else { 64 };
                rows <= var.rows
                    && tiles
                        .checked_mul(var.rows)
                        .and_then(|t| t.checked_mul(tile_bytes))
                        .is_some_and(|b| b <= var.out_bytes)
            }
        };
        if !fits || staged.inv_ratios.len() != rows {
            return Err(ExtRuntimeError::Validation(format!(
                "{}: a {}-byte output region does not hold {rows} rows of the {:?} layout",
                self.label(),
                var.out_bytes,
                var.output_layout
            )));
        }
        Ok((shard, var, staged.inv_ratios))
    }

    /// Whether `rows` input rows run as one staged batched dispatch of one shard.
    pub(crate) fn stages_rows(&self, rows: usize) -> bool {
        self.single_dispatch_rows(rows).is_some()
    }

    pub(crate) fn has_batched_variant_for(&self, rows: usize) -> bool {
        rows > 1 && self.common_prefill_rows_iter().any(|m| m >= rows)
    }

    /// Output width summed over shards (the row length of a projection's output).
    pub(crate) fn output_n(&self) -> usize {
        self.total_n()
    }

    /// Input width shared by every shard (the row length of a projection's input).
    pub(crate) fn input_k(&self) -> Result<usize> {
        let k = self
            .shards
            .first()
            .map(|s| s.k)
            .ok_or_else(|| ExtRuntimeError::Validation("projection has no shards".into()))?;
        if self.shards.iter().any(|s| s.k != k) {
            return Err(ExtRuntimeError::Validation(
                "projection shards disagree on input width".into(),
            ));
        }
        Ok(k)
    }

    /// Free every DDR region of this projection now (weights, streams, second-slot copies) and
    /// return the first error; `Drop` then frees nothing more. Only after the cores are idle.
    pub(crate) fn try_free_ddr(&mut self) -> Result<()> {
        let mut first: Result<()> = Ok(());
        for d in self
            .shards
            .iter_mut()
            .flat_map(|sg| sg._ddr.iter_mut().chain(sg._slot1_ddr.iter_mut()))
        {
            first = first.and(d.try_free().map_err(ExtRuntimeError::from));
        }
        first
    }

    /// Give this projection a second-slot copy of its batched prefill streams (see
    /// [`attach_second_slot`]). Only single-shard projections on the shared arena take one;
    /// others are left as they are and return `Ok(false)`.
    pub(crate) fn attach_second_slot(
        &mut self,
        reader: &MxqPackArchive,
        dev: &Arc<dyn AriesDevice>,
        alloc: &mut BankAllocator,
        slot1: (u64, u64),
        slot_sizes: (u64, u64),
    ) -> Result<bool> {
        if self.shards.len() != 1 || !self.shared_io || self.shards[0].prefill_variants.is_empty() {
            return Ok(false);
        }
        let raw = reader.read_entry(&self.shards[0].name)?;
        let archive = MxqArchive::parse(&raw)?;
        // A copy whose isolation from slot 0 cannot be shown keeps this projection on one slot;
        // device errors still fail the load.
        match attach_second_slot(&mut self.shards[0], &archive, dev, alloc, slot1, slot_sizes) {
            Ok(()) => Ok(true),
            Err(ExtRuntimeError::Validation(m)) => {
                eprintln!("  [pack-llm] no second slot: {m}");
                #[cfg(test)]
                tests::LAST_SLOT_REFUSAL.with(|r| *r.borrow_mut() = Some(m));
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }

    /// `(input, output)` device addresses of slot `slot` for the `m_rows` batched variant, with
    /// the second slot available only when that variant has its copy.
    pub(crate) fn slot_io(&self, slot: usize, m_rows: usize) -> Result<(u64, u64)> {
        let shard = &self.shards[0];
        match slot {
            0 => Ok((shard.in_ddr_addr, shard.out_ddr_addr)),
            _ => shard
                .slot1_io
                .filter(|_| {
                    shard
                        .variant_for_rows(m_rows)
                        .is_some_and(|v| v.slot1_boots.is_some())
                })
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "{}: no second-slot copy for M={m_rows}",
                        shard.name
                    ))
                }),
        }
    }

    /// Slot-0 placement and boots, for tests that check a second slot leaves them untouched.
    #[cfg(test)]
    pub(crate) fn slot0_fingerprint(&self) -> Vec<u64> {
        let mut v = Vec::new();
        for sg in &self.shards {
            v.extend([sg.in_ddr_addr, sg.out_ddr_addr]);
            v.extend(sg._ddr.iter().map(DdrAllocation::phy_addr));
            let boots = sg.imem_boots.iter().chain(
                sg.prefill_variants
                    .iter()
                    .flat_map(|pv| pv.imem_boots.iter()),
            );
            for (seq, boot) in boots {
                v.push(*seq as u64);
                v.extend(boot.iter().map(|&b| u64::from(b)));
            }
        }
        v
    }

    /// Whether `rows` input rows run as one dispatch that also has a second-slot copy.
    pub(crate) fn has_second_slot_for(&self, rows: usize) -> bool {
        self.single_dispatch_rows(rows).is_some_and(|m| {
            self.shards[0]
                .variant_for_rows(m)
                .is_some_and(|v| v.slot1_boots.is_some())
        })
    }

    /// Batched variant rows when `rows` inputs run as exactly one dispatch of one shard, matching
    /// the variant [`run_sharded_proj_batched`] picks for the same rows.
    fn single_dispatch_rows(&self, rows: usize) -> Option<usize> {
        if self.shards.len() != 1 || rows < 2 {
            return None;
        }
        self.common_prefill_rows_iter().find(|&m| m >= rows)
    }
}

/// Quantize `rows` input rows of `proj` into its batched device layout, or `None` when the
/// projection does not run as one batched dispatch (it then runs on the regular path).
fn stage_single_dispatch(proj: &ShardedProj, rows: usize, x_rows: &[f32]) -> Option<StagedRows> {
    let m_rows = proj.single_dispatch_rows(rows)?;
    let shard = &proj.shards[0];
    let var = shard.variant_for_rows(m_rows)?;
    if x_rows.len() < rows.checked_mul(shard.k)? {
        return None;
    }
    let max_w_l2 = if shard.in_is_16 {
        [shard.max_w_l2].into_iter().fold(0.0, f32::max)
    } else {
        0.0
    };
    let t_quant = Instant::now();
    let mut bytes = vec![0u8; var.in_bytes];
    let mut row_major_scratch = Vec::new();
    let inv_ratios = stage_batched_rows_into(
        shard,
        var,
        rows,
        x_rows,
        max_w_l2,
        &mut bytes,
        &mut row_major_scratch,
    );
    Some(StagedRows {
        m_rows,
        rows,
        bytes,
        inv_ratios,
        quant_ns: u64::try_from(t_quant.elapsed().as_nanos()).unwrap_or(u64::MAX),
        slot: 0,
        uploaded: false,
        defer_output: false,
    })
}

impl<const TRACE: bool> PrefillNpu<'_, TRACE> {
    pub(crate) fn has_device(&self) -> bool {
        !matches!(self.backend, PackBackend::CpuSim) && self.dev.is_some() && self.io.is_some()
    }

    /// Run `proj` on `rows` input rows; the first call that finds `overlap` set consumes it and
    /// runs it while its first dispatch executes.
    pub(crate) fn run(
        &mut self,
        proj: &ShardedProj,
        rows: usize,
        x_rows: &[f32],
        dst_rows: &mut [f32],
        overlap: &mut Option<OverlapFn<'_>>,
    ) -> Result<()> {
        match overlap.take() {
            Some(f) => run_sharded_proj_batched_overlap::<TRACE>(
                proj,
                rows,
                x_rows,
                self.backend,
                self.dev,
                self.io.as_deref_mut(),
                self.timeout_ms,
                dst_rows,
                self.npu_ns,
                f,
            ),
            None => run_sharded_proj_batched::<TRACE>(
                proj,
                rows,
                x_rows,
                self.backend,
                self.dev,
                self.io.as_deref_mut(),
                self.timeout_ms,
                dst_rows,
                self.npu_ns,
            ),
        }
    }

    fn run_staged(
        &mut self,
        proj: &ShardedProj,
        staged: StagedRows,
        host_work: Option<OverlapFn<'_>>,
    ) -> Result<RawRows> {
        let io = self
            .io
            .as_deref()
            .ok_or_else(|| ExtRuntimeError::Validation("no shared I/O arena".into()))?;
        let counters = io.counters();
        trace_dispatch!(
            TRACE,
            io,
            0,
            "staged",
            &proj.shards[0],
            staged.m_rows,
            |trace| {
                trace.slot(staged.slot);
                let core_mask = self.launch(proj, &staged, &counters, &mut trace)?;
                self.complete(proj, staged, core_mask, host_work, &counters, &mut trace)
            }
        )
    }

    /// Upload a staged input and submit its dispatch without waiting; returns the core mask.
    fn launch(
        &mut self,
        proj: &ShardedProj,
        staged: &StagedRows,
        counters: &DispatchCounters,
        trace: &mut impl DispatchRecorder,
    ) -> Result<u32> {
        let dev = self
            .dev
            .ok_or_else(|| ExtRuntimeError::Validation("no device".into()))?;
        let io = self
            .io
            .as_deref_mut()
            .ok_or_else(|| ExtRuntimeError::Validation("no shared I/O arena".into()))?;
        io.ensure_usable()?;
        proj.validate_input_dimensions()?;
        validate_shared_inputs(&proj.shards)?;
        validate_shared_batched_inputs(&proj.shards, staged.m_rows)?;
        io.validate_pin_capacity_batched(&proj.shards, staged.m_rows)?;
        let shard = &proj.shards[0];
        let m_rows = staged.m_rows;
        let var = shard.variant_for_rows(m_rows).ok_or_else(|| {
            ExtRuntimeError::Validation("no batched variant for these rows".into())
        })?;
        let (in_addr, out_addr) = proj.slot_io(staged.slot, m_rows)?;
        counters.quant(staged.quant_ns);
        let t_io = Instant::now();
        let dma = if staged.uploaded {
            Ok(())
        } else {
            let threads = io.dma_threads;
            let in_buf = io.in_buf_for_len(var.in_bytes)?;
            in_buf.as_mut_slice()[..var.in_bytes].copy_from_slice(&staged.bytes);
            arena_write(in_buf, in_addr, var.in_bytes, threads)
        };
        if let Err(e) = dma {
            let msg = format!(
                "{}: batched(M={m_rows}) input DMA write failed: {e}",
                shard.name
            );
            io.mark_aborted(msg.clone());
            e.resume_panic();
            return Err(ExtRuntimeError::Validation(msg));
        }
        // The IMEM part starts where the input part ends, so the whole interval stays counted.
        let t_imem = counters.dma_in_since(t_io);
        let mut imem_writes = Vec::with_capacity(2);
        let core_mask =
            batched_wave_imem_writes(&proj.shards, m_rows, staged.slot, &mut imem_writes)?;
        #[cfg(test)]
        std::thread::sleep(TEST_IMEM_PREP_PAUSE.with(std::cell::Cell::get));
        io.upload_imem_batch(dev.as_ref(), &imem_writes)?;
        let t_imem_end = counters.imem_since(t_imem);
        // A pre-uploaded input has its own `slot_dma` record (see `prefill_upload`).
        if !staged.uploaded {
            trace.dma_in(t_io, t_imem, var.in_bytes);
        }
        trace.imem(t_imem, t_imem_end);
        let op = CqBatchOp {
            core_mask,
            cq_value: 0,
            flags: 0,
            timeout_ms: self.timeout_ms,
        };
        // The whole slot, not just this variant's bytes, so a device write past them is covered.
        // Only a second slot keeps a ledger; the one-slot path records nothing.
        let dispatch_ranges = io.ledger.is_some().then(|| {
            [
                (in_addr, in_addr.saturating_add(io.in_ddr_size as u64)),
                (out_addr, out_addr.saturating_add(io.out_ddr_size as u64)),
            ]
        });
        io.submit_dispatch(
            dev.as_ref(),
            op,
            dispatch_ranges,
            || format!("{}: batched(M={m_rows}) submit_batch", shard.name),
            self.npu_ns,
            trace,
        )?;
        Ok(core_mask)
    }

    /// Run `host_work` (if any) while a launched dispatch executes, wait for it, then copy its raw
    /// output out of the shared I/O arena.
    fn complete(
        &mut self,
        proj: &ShardedProj,
        staged: StagedRows,
        core_mask: u32,
        host_work: Option<OverlapFn<'_>>,
        counters: &DispatchCounters,
        trace: &mut impl DispatchRecorder,
    ) -> Result<RawRows> {
        let dev = self
            .dev
            .ok_or_else(|| ExtRuntimeError::Validation("no device".into()))?;
        let io = self
            .io
            .as_deref_mut()
            .ok_or_else(|| ExtRuntimeError::Validation("no shared I/O arena".into()))?;
        let shard = &proj.shards[0];
        let m_rows = staged.m_rows;
        let label = format!("{}: batched(M={m_rows})", shard.name);
        let mut no_work = || Ok(());
        overlap_then_wait(
            dev.as_ref(),
            io,
            core_mask,
            self.timeout_ms,
            &label,
            self.npu_ns,
            host_work.unwrap_or(&mut no_work),
            trace,
        )?;
        let var = shard.variant_for_rows(m_rows).ok_or_else(|| {
            ExtRuntimeError::Validation("no batched variant for these rows".into())
        })?;
        let (_, out_addr) = proj.slot_io(staged.slot, m_rows)?;
        if staged.defer_output {
            // Left in the slot; `prefill_flush` reads it, by then under another dispatch.
            return Ok(RawRows {
                m_rows,
                rows: staged.rows,
                bytes: Vec::new(),
                inv_ratios: staged.inv_ratios,
                in_slot: Some((out_addr, var.out_bytes)),
                traced_name: TRACE.then(|| shard.name.as_str().into()),
            });
        }
        if staged.slot != 0 {
            let bytes = io.read_at(out_addr, var.out_bytes, trace)?;
            return Ok(RawRows {
                m_rows,
                rows: staged.rows,
                bytes,
                inv_ratios: staged.inv_ratios,
                in_slot: None,
                traced_name: None,
            });
        }
        let wave_start = io.read_wave_output_batched(&proj.shards, m_rows, trace)?;
        // `read_shard_output_batched` charges any DMA it performs itself; only the copy out of
        // the arena is charged here.
        let raw = io.read_shard_output_batched(shard, var, wave_start, trace)?;
        let t_copy = Instant::now();
        let bytes = raw.to_vec();
        let t_end = counters.dma_out_since(t_copy);
        trace.host_copy(t_copy, t_end);
        Ok(RawRows {
            m_rows,
            rows: staged.rows,
            bytes,
            inv_ratios: staged.inv_ratios,
            in_slot: None,
            traced_name: None,
        })
    }
}

/// Dequantize a deferred single-dispatch output into row-major `[rows, n]`.
fn finish_raw_rows(proj: &ShardedProj, raw: &RawRows, dst_rows: &mut [f32]) -> Result<()> {
    if raw.in_slot.is_some() {
        return Err(ExtRuntimeError::Validation(
            "prefill output still in its arena slot: prefill_flush must read it first".into(),
        ));
    }
    let shard = &proj.shards[0];
    let var = shard.variant_for_rows(raw.m_rows).ok_or_else(|| {
        ExtRuntimeError::Validation(format!(
            "{}: no batched variant for {} rows",
            shard.name, raw.m_rows
        ))
    })?;
    dequant_batched_shard_into(
        shard,
        var,
        &raw.bytes,
        &raw.inv_ratios,
        raw.rows,
        0,
        shard.n,
        0,
        dst_rows,
    );
    Ok(())
}

/// Quantize the inputs of NPU phase `jobs` ahead of its dispatch (host only; device backends).
#[cfg(test)]
pub(crate) fn prefill_stage<B: Copy, S: PrefillChunk<B>>(
    has_device: bool,
    jobs: &[PrefillJob<'_, B>],
    st: &mut S,
) {
    prefill_stage_slots(has_device, jobs, st, false, false);
}

/// [`prefill_stage`]; with `two_slots`, every job is set to run on the chunk's own arena slot
/// and, with `defer_outputs`, the phase's last output to stay there until [`prefill_flush`]
/// (see [`SlotDma`]).
pub(crate) fn prefill_stage_slots<B: Copy, S: PrefillChunk<B>>(
    has_device: bool,
    jobs: &[PrefillJob<'_, B>],
    st: &mut S,
    two_slots: bool,
    defer_outputs: bool,
) {
    let rows = st.rows();
    let slot = st.slot();
    let last = jobs.len().saturating_sub(1);
    let mut staged = Vec::with_capacity(jobs.len());
    for (i, job) in jobs.iter().enumerate() {
        staged.push(if has_device {
            let x = std::mem::take(st.buf(job.input));
            let s = stage_single_dispatch(job.proj, rows, &x).map(|mut s| {
                if two_slots {
                    s.slot = slot;
                    s.defer_output = defer_outputs && i == last;
                }
                s
            });
            *st.buf(job.input) = x;
            s
        } else {
            None
        });
    }
    *st.staged() = staged;
}

/// Write the staged input of the phase's first job into the chunk's slot now. Only the first:
/// every later job of the phase reuses the slot after the one before it, so its input goes in
/// at its own launch. Safe whenever the chunk's previous phase has completed, which holds at
/// every stage call; the other chunk never uses this slot. With `TRACE`, the upload is recorded
/// for the chunk that starts at prompt token `token`.
pub(crate) fn prefill_upload<B: Copy, S: PrefillChunk<B>, const TRACE: bool>(
    jobs: &[PrefillJob<'_, B>],
    st: &mut S,
    dma: &mut SlotDma,
    token: usize,
) -> Result<()> {
    let (Some(job), Some(Some(staged))) = (jobs.first(), st.staged().first_mut()) else {
        return Ok(());
    };
    if staged.uploaded {
        return Ok(());
    }
    let (in_addr, _) = job.proj.slot_io(staged.slot, staged.m_rows)?;
    let span = dma.upload(in_addr, &staged.bytes)?;
    staged.uploaded = true;
    if TRACE {
        dma.trace_transfer(
            token,
            SlotTransfer {
                dir: SlotDir::In,
                slot: staged.slot,
                name: job.proj.label(),
                m_rows: staged.m_rows,
                bytes: staged.bytes.len(),
                span,
            },
        );
    }
    Ok(())
}

/// Read every output the chunk left in its slot, before its next host phase dequantizes them.
/// With `TRACE`, each read is recorded for the chunk that starts at prompt token `token`.
pub(crate) fn prefill_flush<B: Copy, S: PrefillChunk<B>, const TRACE: bool>(
    st: &mut S,
    dma: &mut SlotDma,
    token: usize,
) -> Result<()> {
    let slot = st.slot();
    for (_, raw) in st.pending().iter_mut() {
        if let Some((addr, len)) = raw.in_slot {
            let (bytes, span) = dma.download(addr, len)?;
            raw.bytes = bytes;
            raw.in_slot = None;
            if TRACE {
                dma.trace_transfer(
                    token,
                    SlotTransfer {
                        dir: SlotDir::Out,
                        slot,
                        name: raw.traced_name.as_deref().unwrap_or_default(),
                        m_rows: raw.m_rows,
                        bytes: len,
                        span,
                    },
                );
            }
        }
    }
    Ok(())
}

/// Dispatch NPU phase `jobs`. Staged jobs are launched, overlapped, waited for, and leave their
/// raw output pending for [`prefill_finish`]; other jobs run on the regular batched path.
pub(crate) fn prefill_dispatch<B: Copy, S: PrefillChunk<B>, const TRACE: bool>(
    npu: &mut PrefillNpu<'_, TRACE>,
    jobs: &[PrefillJob<'_, B>],
    st: &mut S,
    overlap: Option<OverlapFn<'_>>,
) -> Result<()> {
    let mut overlap = overlap;
    let rows = st.rows();
    let mut staged = std::mem::take(st.staged());
    staged.resize_with(jobs.len(), || None);
    if !npu.has_device() {
        staged.iter_mut().for_each(|s| *s = None);
    }
    // Only an arena with a second slot can have slot flags set.
    let slotted = npu.io.as_deref().is_some_and(|io| io.ledger.is_some())
        && staged
            .iter()
            .flatten()
            .any(|s| s.slot != 0 || s.defer_output);
    if slotted && staged.iter().any(Option::is_none) {
        return Err(ExtRuntimeError::Validation(
            "prefill with two arena slots needs every job of a phase staged".into(),
        ));
    }
    let mut pending = Vec::new();
    for (i, (job, staged)) in jobs.iter().zip(staged).enumerate() {
        let mut out = std::mem::take(st.buf(job.output));
        out.clear();
        out.resize(rows * job.proj.total_n(), 0.0);
        let res = match staged {
            Some(staged) => npu
                .run_staged(job.proj, staged, overlap.take())
                .map(|raw| pending.push((i, raw))),
            None => {
                let x = std::mem::take(st.buf(job.input));
                let r = npu.run(job.proj, rows, &x, &mut out, &mut overlap);
                *st.buf(job.input) = x;
                r
            }
        };
        *st.buf(job.output) = out;
        res?;
    }
    *st.pending() = pending;
    // A phase always consumes its overlap work, even when it issued no dispatch.
    match overlap.take() {
        Some(f) => f(),
        None => Ok(()),
    }
}

/// Dequantize the deferred outputs of NPU phase `jobs` into their chunk buffers.
pub(crate) fn prefill_finish<B: Copy, S: PrefillChunk<B>>(
    jobs: &[PrefillJob<'_, B>],
    st: &mut S,
    counters: Option<&DispatchCounters>,
) -> Result<()> {
    for (i, raw) in std::mem::take(st.pending()) {
        let job = &jobs[i];
        let mut out = std::mem::take(st.buf(job.output));
        let t_dequant = Instant::now();
        let res = finish_raw_rows(job.proj, &raw, &mut out);
        if let Some(c) = counters {
            c.dequant_since(t_dequant);
        }
        *st.buf(job.output) = out;
        res?;
    }
    Ok(())
}

/// Split `[0, len)` into consecutive batched-prefill chunks of at most `cap` rows.
pub(crate) fn prefill_chunk_bounds(len: usize, cap: usize) -> Vec<(usize, usize)> {
    let cap = cap.max(1);
    let mut out = Vec::with_capacity(len.div_ceil(cap));
    let mut start = 0usize;
    while start < len {
        let end = (start + cap).min(len);
        out.push((start, end));
        start = end;
    }
    out
}

/// Drive one or two prompt chunks through `n_npu` NPU phases, each followed by a host phase.
///
/// `host(chunk, k)` runs host phase `k` (`0` before the first NPU phase, `k` after NPU phase
/// `k - 1`, starting with that phase's deferred dequantization); `stage(chunk, k)` quantizes the
/// inputs of NPU phase `k`; `npu(chunk, k, overlap)` dispatches NPU phase `k` and, when `overlap`
/// is set, runs it on the host while the first dispatch executes. With two chunks `a` (earlier
/// tokens) and `b`, the NPU phases of the two chunks alternate and each overlaps a host phase of
/// the other chunk. `lag` shifts `b` behind `a` by that many phases, which changes which host
/// phase runs under which projection: in steady state NPU phase `k` of `a` overlaps host phase
/// `k - lag` of `b`, and NPU phase `k - lag` of `b` overlaps host phase `k + 1` of `a`. With
/// `lag = 0`:
///
/// `host(a,0) | npu(a,0)+host(b,0) | npu(b,0)+host(a,1) | npu(a,1)+host(b,1) | ... | host(b,n)`.
///
/// `a` runs its first `lag` phases alone. `b`'s host phase `k` always starts after `a`'s host
/// phase `k` has finished, so every per-layer cache or recurrent-state update of the earlier chunk
/// lands before the later chunk reads it, and each chunk sees exactly the values the sequential
/// path produces.
pub(crate) fn run_prefill_pair<S>(
    a: &mut S,
    b: Option<&mut S>,
    n_npu: usize,
    lag: usize,
    host: &mut dyn FnMut(&mut S, usize) -> Result<()>,
    stage: &mut dyn FnMut(&mut S, usize) -> Result<()>,
    npu: PrefillNpuFn<'_, S>,
) -> Result<()> {
    host(a, 0)?;
    if n_npu > 0 {
        stage(a, 0)?;
    }
    let Some(b) = b else {
        for k in 0..n_npu {
            npu(a, k, None)?;
            host(a, k + 1)?;
            if k + 1 < n_npu {
                stage(a, k + 1)?;
            }
        }
        return Ok(());
    };
    let lead = lag.min(n_npu);
    for k in 0..lead {
        npu(a, k, None)?;
        host(a, k + 1)?;
        if k + 1 < n_npu {
            stage(a, k + 1)?;
        }
    }
    for k in lead..n_npu + lead {
        let kb = k - lead;
        if k < n_npu {
            npu(
                a,
                k,
                Some(&mut || {
                    host(b, kb)?;
                    stage(b, kb)
                }),
            )?;
        } else {
            host(b, kb)?;
            stage(b, kb)?;
        }
        if k < n_npu {
            npu(
                b,
                kb,
                Some(&mut || {
                    host(a, k + 1)?;
                    if k + 1 < n_npu {
                        stage(a, k + 1)?;
                    }
                    Ok(())
                }),
            )?;
        } else {
            npu(b, kb, None)?;
        }
    }
    host(b, n_npu)
}

/// `wait_done` timeout for a dispatch submitted with `timeout_ms` (`0` = driver default).
fn wait_timeout_ms(timeout_ms: u32) -> u64 {
    if timeout_ms == 0 {
        5_000
    } else {
        u64::from(timeout_ms)
    }
}

/// Run a device call made while a dispatch is begun (submit or wait). A panic in it marks the
/// arena aborted before it continues, so no caller that catches it can dispatch again while the
/// dispatch it left unconfirmed may still run.
fn guard_device_call<T>(io: &mut SharedIoArena, what: &str, f: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            io.mark_aborted(format!("{what} panicked with a dispatch begun"));
            std::panic::resume_unwind(payload)
        }
    }
}

/// Wait for the dispatch on `core_mask`. On failure the arena is poisoned and the dispatch stays
/// unconfirmed, so teardown keeps the cores locked and the DDR allocated.
fn wait_dispatch(
    dev: &dyn AriesDevice,
    io: &mut SharedIoArena,
    core_mask: u32,
    timeout_ms: u32,
    label: &str,
    npu_ns: &mut u64,
    trace: &mut impl DispatchRecorder,
) -> Result<()> {
    let t_wait = Instant::now();
    let waited = guard_device_call(io, "wait_done", || {
        dev.wait_done(
            CoreSelection::from_bitmask(core_mask),
            wait_timeout_ms(timeout_ms),
        )
    });
    let t_done = Instant::now();
    *npu_ns += t_done.duration_since(t_wait).as_nanos() as u64;
    match waited {
        Ok(()) => {
            trace.waited(t_wait, t_done, true);
            io.end_dispatch();
            Ok(())
        }
        Err(e) => {
            trace.waited(t_wait, t_done, false);
            let msg = format!("{label} wait_done: {e}");
            io.mark_aborted(msg.clone());
            Err(ExtRuntimeError::Validation(msg))
        }
    }
}

/// A device transfer failure during second-slot setup: an I/O error, which fails the load,
/// unlike a `Validation` refusal, which only keeps the projection on one slot.
fn device_error(e: ExtRuntimeError) -> ExtRuntimeError {
    match e {
        ExtRuntimeError::Validation(m) => ExtRuntimeError::Io(std::io::Error::other(m)),
        other => other,
    }
}

/// Run `host_work` while the dispatch on `core_mask` executes, then wait for the dispatch whether
/// the host work returned, failed, or panicked. A device failure or a panic poisons the arena (a
/// panic resumes after the wait), so no caller can reuse the arena after host work went wrong
/// beside a running wave.
#[allow(clippy::too_many_arguments)]
fn overlap_then_wait(
    dev: &dyn AriesDevice,
    io: &mut SharedIoArena,
    core_mask: u32,
    timeout_ms: u32,
    label: &str,
    npu_ns: &mut u64,
    host_work: OverlapFn<'_>,
    trace: &mut impl DispatchRecorder,
) -> Result<()> {
    let host = std::panic::catch_unwind(std::panic::AssertUnwindSafe(host_work));
    let waited = wait_dispatch(dev, io, core_mask, timeout_ms, label, npu_ns, trace);
    match host {
        Ok(host_res) => {
            if let Err(w) = waited {
                return Err(match host_res {
                    Err(h) => ExtRuntimeError::Validation(format!(
                        "{label}: wait failed ({w}) after host work beside the dispatch failed ({h})"
                    )),
                    Ok(()) => w,
                });
            }
            // A device failure in host work beside a dispatch (a slot or scratch transfer)
            // leaves the device state unknown: no later dispatch may use this arena. A host-side
            // validation error does not touch the device.
            if let Err(e) = &host_res
                && !matches!(e, ExtRuntimeError::Validation(_))
            {
                io.mark_aborted(format!(
                    "{label}: host work beside the dispatch failed: {e}"
                ));
            }
            host_res
        }
        Err(payload) => {
            io.mark_aborted(format!(
                "{label}: host work panicked while the dispatch was in flight"
            ));
            std::panic::resume_unwind(payload)
        }
    }
}

/// Host work run while one NPU dispatch executes (see [`run_sharded_proj_batched_overlap`]).
pub(crate) type OverlapFn<'a> = &'a mut dyn FnMut() -> Result<()>;

/// NPU phase callback of [`run_prefill_pair`]: `(chunk, phase, overlap)`.
pub(crate) type PrefillNpuFn<'a, S> =
    &'a mut dyn FnMut(&mut S, usize, Option<OverlapFn<'_>>) -> Result<()>;

/// Execute `proj` on `rows_valid` contiguous input rows (`x_rows`: `[rows_valid, k]`), writing
/// `[rows_valid, total_n]` into `dst_rows`. Uses resident multi-variant MXQv8 prefill variants
/// (`M > 1`) when present and falls back seamlessly to `M = 1` per row otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sharded_proj_batched<const TRACE: bool>(
    proj: &ShardedProj,
    rows_valid: usize,
    x_rows: &[f32],
    backend: &PackBackend,
    dev: Option<&Arc<dyn AriesDevice>>,
    io: Option<&mut SharedIoArena>,
    timeout_ms: u32,
    dst_rows: &mut [f32],
    npu_ns: &mut u64,
) -> Result<()> {
    let mut overlap = None;
    run_sharded_proj_batched_impl::<TRACE>(
        proj,
        rows_valid,
        x_rows,
        backend,
        dev,
        io,
        timeout_ms,
        dst_rows,
        npu_ns,
        &mut overlap,
    )
}

/// [`run_sharded_proj_batched`] that also runs `overlap` exactly once on success.
///
/// On the batched device path the first dispatch is submitted without `WAIT_DONE`, `overlap` runs
/// on the host while the NPU executes, and the dispatch is then waited for before its output is
/// read. `overlap` must not touch the `SharedIoArena` or any DDR the projection uses; `pack-probe`
/// deliberately issues DMA into a separate scratch allocation here. On the per-row and `CpuSim`
/// paths it runs after the projection completes. `npu_ns` charges only the blocking submit and
/// wait time, so NPU time hidden behind `overlap` is not counted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sharded_proj_batched_overlap<const TRACE: bool>(
    proj: &ShardedProj,
    rows_valid: usize,
    x_rows: &[f32],
    backend: &PackBackend,
    dev: Option<&Arc<dyn AriesDevice>>,
    io: Option<&mut SharedIoArena>,
    timeout_ms: u32,
    dst_rows: &mut [f32],
    npu_ns: &mut u64,
    overlap: OverlapFn<'_>,
) -> Result<()> {
    let mut pending = Some(overlap);
    run_sharded_proj_batched_impl::<TRACE>(
        proj,
        rows_valid,
        x_rows,
        backend,
        dev,
        io,
        timeout_ms,
        dst_rows,
        npu_ns,
        &mut pending,
    )?;
    match pending.take() {
        Some(f) => f(),
        None => Ok(()),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_sharded_proj_batched_impl<const TRACE: bool>(
    proj: &ShardedProj,
    rows_valid: usize,
    x_rows: &[f32],
    backend: &PackBackend,
    dev: Option<&Arc<dyn AriesDevice>>,
    mut io: Option<&mut SharedIoArena>,
    timeout_ms: u32,
    dst_rows: &mut [f32],
    npu_ns: &mut u64,
    overlap: &mut Option<OverlapFn<'_>>,
) -> Result<()> {
    if rows_valid == 0 {
        return Ok(());
    }
    let Some(first) = proj.shards.first() else {
        return Ok(());
    };
    let k = first.k;
    let total_n = checked_dimension(
        proj.shards
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.n)),
        "batched projection output",
    )?;
    let need_in = checked_dimension(rows_valid.checked_mul(k), "batched projection input")?;
    let need_out = checked_dimension(rows_valid.checked_mul(total_n), "batched projection output")?;
    if x_rows.len() < need_in {
        return Err(ExtRuntimeError::Validation(format!(
            "batched projection input needs {need_in} elements ({rows_valid}x{k}), got {}",
            x_rows.len()
        )));
    }
    if dst_rows.len() < need_out {
        return Err(ExtRuntimeError::Validation(format!(
            "batched projection output needs {need_out} elements ({rows_valid}x{total_n}), got {}",
            dst_rows.len()
        )));
    }
    proj.validate_input_dimensions()?;
    for wave in proj.shards.chunks(proj.wave_size()) {
        validate_shared_inputs(wave)?;
    }

    let batched = proj.common_prefill_rows_iter().next().is_some();
    if rows_valid == 1 || !batched || matches!(backend, PackBackend::CpuSim) {
        for r in 0..rows_valid {
            run_sharded_proj_at_offset::<TRACE>(
                proj,
                &x_rows[r * k..(r + 1) * k],
                backend,
                dev,
                io.as_deref_mut(),
                timeout_ms,
                &mut dst_rows[r * total_n..(r + 1) * total_n],
                npu_ns,
                r,
            )?;
        }
        return Ok(());
    }

    let dev_ref = dev.ok_or_else(|| ExtRuntimeError::Validation("no device".into()))?;
    let io_ref = io.ok_or_else(|| ExtRuntimeError::Validation("no shared I/O arena".into()))?;
    io_ref.ensure_usable()?;
    let counters = io_ref.counters();

    let mut row_off = 0usize;
    while row_off < rows_valid {
        let rem = rows_valid - row_off;
        if rem == 1 {
            run_sharded_proj_at_offset::<TRACE>(
                proj,
                &x_rows[row_off * k..(row_off + 1) * k],
                backend,
                Some(dev_ref),
                Some(io_ref),
                timeout_ms,
                &mut dst_rows[row_off * total_n..(row_off + 1) * total_n],
                npu_ns,
                row_off,
            )?;
            row_off += 1;
            continue;
        }
        let m_var = proj
            .common_prefill_rows_iter()
            .find(|&m| m >= rem)
            .or_else(|| proj.common_prefill_rows_iter().last())
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!("{}: no batched variant", proj.label()))
            })?;
        let take = rem.min(m_var);
        for wave in proj.shards.chunks(proj.wave_size()) {
            validate_shared_batched_inputs(wave, m_var)?;
        }
        io_ref.validate_pin_capacity_batched(&proj.shards, m_var)?;

        let chunk_x = &x_rows[row_off * k..(row_off + take) * k];
        let mut global_off = 0usize;
        for chunk in proj.shards.chunks(proj.wave_size()) {
            trace_dispatch!(
                TRACE,
                io_ref,
                row_off,
                "batched",
                &chunk[0],
                m_var,
                |trace| {
                    let (core_mask, inv_ratios) = io_ref.stage_wave_batched(
                        dev_ref.as_ref(),
                        chunk,
                        m_var,
                        take,
                        chunk_x,
                        &mut trace,
                    )?;
                    let host_work = overlap.take();
                    let op = CqBatchOp {
                        core_mask,
                        cq_value: 0,
                        flags: if host_work.is_some() {
                            0
                        } else {
                            ARIES_OPEN_OP_WAIT_DONE
                        },
                        timeout_ms,
                    };
                    io_ref.submit_dispatch(
                        dev_ref.as_ref(),
                        op,
                        None,
                        || format!("{}: batched(M={m_var}) submit_batch", chunk[0].name),
                        npu_ns,
                        &mut trace,
                    )?;
                    if let Some(f) = host_work {
                        let label = format!("{}: batched(M={m_var})", chunk[0].name);
                        overlap_then_wait(
                            dev_ref.as_ref(),
                            io_ref,
                            core_mask,
                            timeout_ms,
                            &label,
                            npu_ns,
                            f,
                            &mut trace,
                        )?;
                    }

                    let wave_start = io_ref.read_wave_output_batched(chunk, m_var, &mut trace)?;
                    for (idx, p) in chunk.iter().enumerate() {
                        let var = p.variant_for_rows(m_var).ok_or_else(|| {
                            ExtRuntimeError::Validation("no batched variant for these rows".into())
                        })?;
                        let end = checked_dimension(global_off.checked_add(p.n), &p.name)?;
                        let raw =
                            io_ref.read_shard_output_batched(p, var, wave_start, &mut trace)?;
                        let t_dequant = Instant::now();
                        dequant_batched_shard_into(
                            p,
                            var,
                            raw,
                            &inv_ratios[idx],
                            take,
                            row_off,
                            total_n,
                            global_off,
                            dst_rows,
                        );
                        counters.dequant_since(t_dequant);
                        global_off = end;
                    }
                }
            );
        }
        row_off += take;
    }
    Ok(())
}

/// Byte offsets of row `r`, column `c` in a batched output region, where
/// [`dequant_batched_shard_into`] reads them: the O8 code, or the O16 high byte and the low byte.
fn output_offsets(
    var: &BatchedVariant,
    out_is_16: bool,
    r: usize,
    c: usize,
) -> (usize, Option<usize>) {
    let (t, cc) = (c / ARIES_TILE_OC, c % ARIES_TILE_OC);
    match var.output_layout {
        GemmOutputLayout::RowMajor if out_is_16 => {
            let hi = r * var.out_row_bytes + t * 128 + cc;
            (hi, Some(hi + ARIES_TILE_OC))
        }
        GemmOutputLayout::RowMajor => (r * var.out_row_bytes + c, None),
        GemmOutputLayout::PlanarPerOcTile => {
            let tile_bytes = if out_is_16 { 128 } else { 64 };
            let hi = t * var.rows * tile_bytes + r * 64 + cc;
            (hi, out_is_16.then_some(hi + var.rows * 64))
        }
    }
}

/// Dequantize one shard's batched output (`take` valid rows of variant `var`) into row-major
/// `dst_rows[(row_off + r) * total_n + global_off ..][..p.n]`.
#[allow(clippy::too_many_arguments)]
fn dequant_batched_shard_into(
    p: &ResidentSubgraph,
    var: &BatchedVariant,
    raw: &[u8],
    inv_ratios: &[f32],
    take: usize,
    row_off: usize,
    total_n: usize,
    global_off: usize,
    dst_rows: &mut [f32],
) {
    match var.output_layout {
        GemmOutputLayout::PlanarPerOcTile => dequant_planar_per_oc_tile_into(
            raw,
            var.rows,
            take,
            p.n,
            p.out_is_16,
            &p.out_scales,
            inv_ratios,
            row_off,
            total_n,
            global_off,
            dst_rows,
        ),
        GemmOutputLayout::RowMajor => {
            let end = global_off + p.n;
            for r in 0..take {
                let row_raw = &raw[r * var.out_row_bytes..(r + 1) * var.out_row_bytes];
                let out_base = (row_off + r) * total_n;
                let output = &mut dst_rows[out_base + global_off..out_base + end];
                if p.out_is_16 {
                    dequant_o16_into(row_raw, p.n, &p.out_scales, inv_ratios[r], output);
                } else {
                    dequant_into(&row_raw[..p.n], &p.out_scales, inv_ratios[r], output);
                }
            }
        }
    }
}

#[inline]
fn argmax_raw_bytes(raw: &[u8], n: usize, out_scales: &[f32], inv_ratio: f32) -> (usize, f32) {
    crate::host_simd::argmax_o8_into(raw, n, out_scales, inv_ratio)
}

#[inline]
fn argmax_raw_o16_bytes(raw: &[u8], n: usize, out_scales: &[f32], inv_ratio: f32) -> (usize, f32) {
    crate::host_simd::argmax_o16_into(raw, n, out_scales, inv_ratio)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sharded_argmax<const TRACE: bool>(
    proj: &ShardedProj,
    x_f32: &[f32],
    backend: &PackBackend,
    dev: Option<&Arc<dyn AriesDevice>>,
    io: Option<&mut SharedIoArena>,
    timeout_ms: u32,
    scratch_logits: &mut [f32],
    npu_ns: &mut u64,
) -> Result<u32> {
    let total_n = proj.validate_buffers(x_f32.len(), scratch_logits.len())?;
    if matches!(backend, PackBackend::CpuSim) {
        let scratch_logits = &mut scratch_logits[..total_n];
        run_sharded_proj::<TRACE>(
            proj,
            x_f32,
            backend,
            dev,
            io,
            timeout_ms,
            scratch_logits,
            npu_ns,
        )?;
        let best = scratch_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|x| x.0 as u32)
            .unwrap_or(0);
        return Ok(best);
    }

    let dev = dev.ok_or_else(|| ExtRuntimeError::Validation("no device".into()))?;
    let io = io.ok_or_else(|| ExtRuntimeError::Validation("no shared I/O arena".into()))?;
    io.ensure_usable()?;
    io.validate_pin_capacity(&proj.shards)?;
    let counters = io.counters();
    let mut global_off = 0usize;
    let mut best = (0usize, f32::NEG_INFINITY);

    for chunk in proj.shards.chunks(proj.wave_size()) {
        trace_dispatch!(TRACE, io, 0, "argmax", &chunk[0], 1, |trace| {
            let (core_mask, inv_ratios) = io.stage_wave(dev.as_ref(), chunk, x_f32, &mut trace)?;
            let op = CqBatchOp {
                core_mask,
                cq_value: 0,
                flags: ARIES_OPEN_OP_WAIT_DONE,
                timeout_ms,
            };
            io.submit_dispatch(
                dev.as_ref(),
                op,
                None,
                || format!("{}: submit_batch", chunk[0].name),
                npu_ns,
                &mut trace,
            )?;

            let wave_start = io.read_wave_output(chunk, &mut trace)?;
            for (idx, p) in chunk.iter().enumerate() {
                let raw = io.read_shard_output(p, wave_start, &mut trace)?;
                let t_dequant = Instant::now();
                let (li, lv) = if p.out_is_16 {
                    argmax_raw_o16_bytes(raw, p.n, &p.out_scales, inv_ratios[idx])
                } else {
                    argmax_raw_bytes(raw, p.n, &p.out_scales, inv_ratios[idx])
                };
                counters.dequant_since(t_dequant);
                if let Some(probe) = trace.m1_probe() {
                    // Greedy decode only needs the winner. The probe also checks every logit
                    // from that same readback before the next wave reuses the output region.
                    let output = &mut scratch_logits[global_off..global_off + p.n];
                    p.dequant_m1(raw, inv_ratios[idx], output);
                    probe
                        .lock()
                        .unwrap()
                        .check(p, global_off, inv_ratios[idx], raw, output)?;
                }
                if lv > best.1 {
                    best = (global_off + li, lv);
                }
                global_off += p.n;
            }
        });
    }
    Ok(best.0 as u32)
}

// ============================================================================
// Host Tables + Math Ops (Hadamard, RMSNorm, RoPE, GeGLU)
// ============================================================================

pub(crate) fn checked_dimension(value: Option<usize>, name: &str) -> Result<usize> {
    value.ok_or_else(|| ExtRuntimeError::Validation(format!("{name}: dimension overflow")))
}

pub(crate) fn checked_arena_bytes(elems: usize, a16_scale: usize, context: &str) -> Result<usize> {
    checked_dimension(
        elems
            .div_ceil(ARIES_TILE_IC)
            .checked_mul(ARIES_TILE_IC)
            .and_then(|n| n.checked_mul(a16_scale)),
        context,
    )
}

pub(crate) fn zeroed_f32(len: usize, name: &str) -> Result<Vec<f32>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| ExtRuntimeError::Validation(format!("{name}: {e}")))?;
    data.resize(len, 0.0);
    Ok(data)
}

/// Same order as a stable descending total_cmp sort, including equal scores and signed zero.
pub(crate) fn top5_logits(logits: &[f32]) -> Vec<(usize, f32)> {
    let mut top: Vec<(usize, f32)> = Vec::with_capacity(5);
    for (id, &score) in logits.iter().enumerate() {
        if top.len() == 5 {
            if !score.total_cmp(&top[4].1).is_gt() {
                continue;
            }
            top.pop();
        }
        let at = top.partition_point(|&(_, prev)| prev.total_cmp(&score).is_ge());
        top.insert(at, (id, score));
    }
    top
}

pub(crate) fn prompt_logits_buffer(
    prompt_len: usize,
    vocab_size: usize,
    max_seq_len: usize,
) -> Result<Vec<f32>> {
    if prompt_len == 0 || prompt_len > max_seq_len {
        return Err(ExtRuntimeError::Validation(format!(
            "prompt length {prompt_len} outside 1..={max_seq_len}"
        )));
    }
    let len = checked_dimension(prompt_len.checked_mul(vocab_size), "prompt logits")?;
    let mut logits = Vec::new();
    logits
        .try_reserve_exact(len)
        .map_err(|e| ExtRuntimeError::Validation(format!("prompt logits: {e}")))?;
    Ok(logits)
}

pub(crate) struct HostTable {
    row_cols: usize,
    n_rows: usize,
    data: HostTableData,
}

enum HostTableData {
    Q8(Vec<u8>, Vec<f32>),
    Q4(Vec<u8>, Vec<f32>),
    Bf16(Vec<u8>),
    Fp16(Vec<u8>),
    Fp32(Vec<f32>),
}

impl HostTable {
    pub(crate) fn decode_row_scaled(&self, row_idx: usize, scale_mul: f32, dst: &mut [f32]) {
        let row_idx = row_idx % self.n_rows;
        let start = row_idx * self.row_cols;
        let end = start + self.row_cols;
        let dst = &mut dst[..self.row_cols];
        match &self.data {
            HostTableData::Q8(data, scales) => {
                let scale = scales[row_idx] * scale_mul;
                crate::host_simd::decode_q8_row_scaled(&data[start..end], scale, dst);
            }
            HostTableData::Q4(data, scales) => {
                let scale = scales[row_idx] * scale_mul;
                for (i, d) in (start..end).zip(dst) {
                    let nibble = data[i / 2] >> (4 * (i % 2));
                    *d = f32::from(((nibble << 4) as i8) >> 4) * scale;
                }
            }
            HostTableData::Bf16(data) => {
                for (b, d) in data[2 * start..2 * end].as_chunks::<2>().0.iter().zip(dst) {
                    let bits = u16::from_le_bytes(*b);
                    *d = f32::from_bits(u32::from(bits) << 16) * scale_mul;
                }
            }
            HostTableData::Fp16(data) => {
                unpack_f16_to_f32_into(&data[2 * start..2 * end], dst);
                for d in dst {
                    *d *= scale_mul;
                }
            }
            HostTableData::Fp32(data) => {
                for (&v, d) in data[start..end].iter().zip(dst) {
                    *d = v * scale_mul;
                }
            }
        }
    }
}

pub(crate) fn read_host_f32(reader: &MxqPackArchive, name: &str) -> Result<Vec<f32>> {
    let meta = reader
        .manifest()
        .find_entry(name)
        .ok_or_else(|| ExtRuntimeError::EntryNotFound(name.to_string()))?;
    let dtype = meta.dtype.unwrap_or(HostTensorDtype::Fp32);
    let elem_bytes = match dtype {
        HostTensorDtype::Fp32 => 4,
        HostTensorDtype::Fp16 | HostTensorDtype::Bf16 => 2,
        _ => {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: expected floating-point tensor, got {dtype:?}"
            )));
        }
    };
    let raw = reader.read_entry(name)?;
    if !raw.len().is_multiple_of(elem_bytes) {
        return Err(ExtRuntimeError::Validation(format!(
            "{name}: byte length {} is not a multiple of {elem_bytes}",
            raw.len(),
        )));
    }
    Ok(match dtype {
        HostTensorDtype::Bf16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
            .collect(),
        HostTensorDtype::Fp16 => {
            let mut data = zeroed_f32(raw.len() / 2, name)?;
            unpack_f16_to_f32_into(&raw, &mut data);
            data
        }
        _ => raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
    })
}

pub(crate) fn read_host_f32_opt(reader: &MxqPackArchive, name: &str) -> Result<Option<Vec<f32>>> {
    if reader.manifest().find_entry(name).is_none() {
        return Ok(None);
    }
    read_host_f32(reader, name).map(Some)
}

pub(crate) fn parse_hadamard_max_block(reader: &MxqPackArchive) -> Result<usize> {
    const NAME: &str = "hadamard_max_block";
    const MAX_BLOCK: u64 = 1 << 30;
    let mut block = 0;
    if let Some(data) = read_host_f32_opt(reader, NAME)? {
        validate_length(NAME, "element", data.len(), 1)?;
        let value = data[0];
        if !value.is_finite() || value < 0.0 || value.fract() != 0.0 || value as u64 > MAX_BLOCK {
            return Err(ExtRuntimeError::Validation(format!(
                "{NAME} must be an integer in [0, {MAX_BLOCK}], got {value}"
            )));
        }
        block = value as usize;
    }
    if reader.has_required_feature(FEATURE_HADAMARD_BLOCK_V1) && block <= 1 {
        return Err(ExtRuntimeError::Validation(format!(
            "MXQP v2 declares {FEATURE_HADAMARD_BLOCK_V1} and requires {NAME} > 1"
        )));
    }
    Ok(block)
}

pub(crate) fn read_host_table(
    reader: &MxqPackArchive,
    name: &str,
    scales_name: &str,
    row_cols: usize,
    n_rows: usize,
) -> Result<HostTable> {
    let meta = reader
        .manifest()
        .find_entry(name)
        .ok_or_else(|| ExtRuntimeError::EntryNotFound(name.to_string()))?;
    let elements = checked_dimension(n_rows.checked_mul(row_cols), name)?;
    if elements == 0 {
        return Err(ExtRuntimeError::Validation(format!(
            "{name}: empty host table ({n_rows} rows, {row_cols} columns)"
        )));
    }
    let dtype = meta.dtype.unwrap_or(HostTensorDtype::Fp32);
    let expected_bytes = match dtype {
        HostTensorDtype::Fp32 => checked_dimension(elements.checked_mul(4), name)?,
        HostTensorDtype::Fp16 | HostTensorDtype::Bf16 => {
            checked_dimension(elements.checked_mul(2), name)?
        }
        HostTensorDtype::Q8 => elements,
        HostTensorDtype::Q4 => elements.div_ceil(2),
        HostTensorDtype::RawBytes => {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: unsupported host table dtype {dtype:?}"
            )));
        }
    };
    let raw = reader.read_entry(name)?;
    validate_length(name, "byte", raw.len(), expected_bytes)?;
    let data = match dtype {
        HostTensorDtype::Q8 | HostTensorDtype::Q4 => {
            let scales = read_host_f32_opt(reader, scales_name)?.ok_or_else(|| {
                ExtRuntimeError::Validation(format!("{name}: missing companion {scales_name}"))
            })?;
            validate_length(scales_name, "element", scales.len(), n_rows)?;
            if dtype == HostTensorDtype::Q8 {
                HostTableData::Q8(raw, scales)
            } else {
                HostTableData::Q4(raw, scales)
            }
        }
        HostTensorDtype::Bf16 => HostTableData::Bf16(raw),
        HostTensorDtype::Fp16 => HostTableData::Fp16(raw),
        _ => HostTableData::Fp32(
            raw.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        ),
    };
    Ok(HostTable {
        row_cols,
        n_rows,
        data,
    })
}

pub(crate) fn validate_length(
    name: &str,
    unit: &str,
    actual: usize,
    expected: usize,
) -> Result<()> {
    if actual != expected {
        return Err(ExtRuntimeError::Validation(format!(
            "{name}: {unit} length {actual}, expected {expected}",
        )));
    }
    Ok(())
}

#[inline]
fn hadamard_block_for_dim(dim: usize, max_block: usize) -> usize {
    if dim < 2 || max_block < 2 {
        return 1;
    }
    let tz = dim.trailing_zeros();
    let max_pow = 1usize << tz.min(30);
    let Some(cap) = max_block.checked_next_power_of_two() else {
        return max_pow;
    };
    let cap_le = if cap > max_block { cap >> 1 } else { cap };
    max_pow.min(cap_le).max(1)
}

#[inline]
pub(crate) fn fwht_blocks_inplace(x: &mut [f32], max_block: usize) {
    let b = hadamard_block_for_dim(x.len(), max_block);
    if b < 2 {
        return;
    }
    for blk in x.chunks_exact_mut(b) {
        crate::host_simd::fwht_block_inplace(blk);
    }
}

#[inline]
pub(crate) fn rms_norm_into(x: &[f32], gamma: &[f32], eps: f32, dst: &mut [f32]) {
    crate::host_simd::rms_norm_into(x, gamma, eps, dst);
}

#[inline]
pub(crate) fn rms_norm_add_into(x: &[f32], gamma: &[f32], eps: f32, acc: &mut [f32]) {
    crate::host_simd::rms_norm_add_into(x, gamma, eps, acc);
}

#[inline]
pub(crate) fn rms_norm_heads_inplace(x: &mut [f32], gamma: &[f32], eps: f32) {
    crate::host_simd::rms_norm_heads_inplace(x, gamma, eps);
}

#[inline]
pub(crate) fn v_norm_heads_inplace(x: &mut [f32], head_dim: usize, eps: f32) {
    crate::host_simd::v_norm_heads_inplace(x, head_dim, eps);
}

#[inline]
pub(crate) fn fast_tanh_f32(x: f32) -> f32 {
    // Clipped Padé [7/6] rational approximation (`<= 9.6e-5` max abs error at `|x| = 4.97`).
    let c = x.clamp(-4.97, 4.97);
    let x2 = c * c;
    let num = c * (135_135.0 + x2 * (17_325.0 + x2 * (378.0 + x2)));
    let den = 135_135.0 + x2 * (62_370.0 + x2 * (3_150.0 + x2 * 28.0));
    num / den
}

#[inline]
pub(crate) fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + fast_tanh_f32(SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)))
}

#[inline]
fn softcap_inplace(logits: &mut [f32], cap: f32) {
    if cap > 0.0 {
        let inv = 1.0 / cap;
        for v in logits.iter_mut() {
            *v = cap * crate::portable_math::portable_tanh_f32(*v * inv);
        }
    }
}

#[inline]
pub(crate) fn apply_prep_inplace(x: &mut [f32], hadamard_blk: usize, smooth_inv: Option<&[f32]>) {
    if hadamard_blk > 1 {
        fwht_blocks_inplace(x, hadamard_blk);
    }
    if let Some(inv) = smooth_inv {
        crate::host_simd::mul_inplace(x, inv);
    }
}

/// PLE reads the residual stream directly unless a transform needs writable rows.
fn ple_input<'a>(
    hidden: &'a [f32],
    scratch: &'a mut [f32],
    width: usize,
    hblk: usize,
    smooth_inv: Option<&[f32]>,
) -> &'a [f32] {
    if hblk <= 1 && smooth_inv.is_none() {
        return hidden;
    }
    scratch.copy_from_slice(hidden);
    for row in scratch.chunks_exact_mut(width) {
        apply_prep_inplace(row, hblk, smooth_inv);
    }
    scratch
}

/// Apply [`apply_prep_inplace`] to `rows` contiguous vectors of length `dim`, parallelizing
/// across [`crate::host_simd::host_thread_cap`] when the total work is large enough.
pub(crate) fn apply_prep_rows_inplace(
    buf: &mut [f32],
    rows: usize,
    dim: usize,
    hadamard_blk: usize,
    smooth_inv: Option<&[f32]>,
) {
    if hadamard_blk <= 1 && smooth_inv.is_none() {
        return;
    }
    debug_assert_eq!(buf.len(), rows * dim);
    let n_threads = crate::host_simd::host_thread_cap().min(rows);
    if rows >= 16 && buf.len() >= 65_536 && n_threads > 1 {
        let per = rows.div_ceil(n_threads);
        let mut chunk_lens = Vec::with_capacity(n_threads);
        let mut rem = rows;
        while rem > 0 {
            let take = per.min(rem);
            chunk_lens.push(take * dim);
            rem -= take;
        }
        crate::host_simd::parallel_for_chunks_mut(buf, &chunk_lens, n_threads, |_, chunk| {
            for r in chunk.chunks_exact_mut(dim) {
                apply_prep_inplace(r, hadamard_blk, smooth_inv);
            }
        });
    } else {
        for r in buf.chunks_exact_mut(dim) {
            apply_prep_inplace(r, hadamard_blk, smooth_inv);
        }
    }
}

struct RopeTable {
    head_dim: usize,
    rot_pairs: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RopeTable {
    fn new(
        max_seq: usize,
        head_dim: usize,
        theta: f64,
        partial_rotary_factor: Option<f64>,
    ) -> Result<Self> {
        let half = head_dim / 2;
        let rot_pairs = match partial_rotary_factor {
            Some(f) if f < 1.0 => (((head_dim as f64) * f).round() as usize / 2).min(half),
            _ => half,
        };
        let len = checked_dimension(max_seq.checked_mul(rot_pairs), "Gemma 4 RoPE table")?;
        let mut cos = zeroed_f32(len, "Gemma 4 RoPE cosine")?;
        let mut sin = zeroed_f32(len, "Gemma 4 RoPE sine")?;
        for d in 0..rot_pairs {
            let freq = 1.0 / theta.powf((2 * d) as f64 / (head_dim as f64));
            for pos in 0..max_seq {
                let angle = (pos as f64) * freq;
                cos[pos * rot_pairs + d] = angle.cos() as f32;
                sin[pos * rot_pairs + d] = angle.sin() as f32;
            }
        }
        Ok(Self {
            head_dim,
            rot_pairs,
            cos,
            sin,
        })
    }

    #[inline]
    fn apply_inplace(&self, x: &mut [f32], pos: usize) {
        let hd = self.head_dim;
        let half = hd / 2;
        let rp = self.rot_pairs;
        let cs = &self.cos[pos * rp..(pos + 1) * rp];
        let sn = &self.sin[pos * rp..(pos + 1) * rp];
        crate::host_simd::rope_apply_inplace(x, hd, half, rp, cs, sn);
    }
}

/// Query rows per block in [`FlatKvCache::attend_rows_blocked`].
const ATTN_ROW_BLOCK: usize = 8;
/// Keys per V tile of the PV pass in [`FlatKvCache::attend_rows_blocked`].
const ATTN_KEY_TILE: usize = 64;

pub(crate) struct FlatKvCache {
    max_seq: usize,
    n_kv_heads: usize,
    head_dim: usize,
    // Layout: [kv_h][pos][head_dim]
    k: Vec<f32>,
    v: Vec<f32>,
    compact: Option<KvCompactCache>,
}

/// Compact copy of a [`FlatKvCache`] for decode attention (`--kv-compact`): keys and values
/// rounded to bf16, half the bytes of the `f32` cache.
struct KvCompactCache {
    // bf16 bits: [kv_h][pos][head_dim].
    kb: Vec<u16>,
    vb: Vec<u16>,
}

/// Scratch for reading a [`KvCompactCache`]: four widened key rows, one widened value tile of up
/// to [`ATTN_KEY_TILE`] rows (both filled by [`widen_bf16`] without zeroing), and the scores and
/// running maxima of the query heads that share a KV head. Allocated once per attention call.
struct KvCompactTiles {
    k: Vec<f32>,
    v: Vec<f32>,
    scores: Vec<f32>,
    max: Vec<f32>,
}

impl KvCompactTiles {
    fn new(head_dim: usize, win_len: usize) -> Self {
        Self {
            k: Vec::with_capacity(4 * head_dim),
            v: Vec::with_capacity(ATTN_KEY_TILE.min(win_len) * head_dim),
            scores: Vec::new(),
            max: Vec::new(),
        }
    }
}

/// `x` rounded to bf16 (nearest, ties to even; NaN stays NaN).
#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// bf16 values `src` widened (exactly) to `f32`, replacing the contents of `dst`.
#[inline]
fn widen_bf16(src: &[u16], dst: &mut Vec<f32>) {
    dst.clear();
    dst.extend(src.iter().map(|&b| f32::from_bits(u32::from(b) << 16)));
}

fn zeroed_u16(len: usize, name: &str) -> Result<Vec<u16>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| ExtRuntimeError::Validation(format!("{name}: {e}")))?;
    data.resize(len, 0);
    Ok(data)
}

impl FlatKvCache {
    pub(crate) fn new(max_seq: usize, n_kv_heads: usize, head_dim: usize) -> Result<Self> {
        if head_dim == 0 {
            return Err(ExtRuntimeError::Validation(
                "KV cache: head_dim is 0".into(),
            ));
        }
        let len = checked_dimension(
            max_seq
                .checked_mul(n_kv_heads)
                .and_then(|n| n.checked_mul(head_dim)),
            "KV cache",
        )?;
        Ok(Self {
            max_seq,
            n_kv_heads,
            head_dim,
            k: zeroed_f32(len, "key cache")?,
            v: zeroed_f32(len, "value cache")?,
            compact: None,
        })
    }

    /// A cache that also keeps a bf16 copy ([`KvCompactCache`], half the bytes of the `f32`
    /// cache, so 1.5x the host memory in total) for decode attention, which then reads half the
    /// bytes per position. Attention reads the copy only when asked to (`compact` in
    /// [`Self::attend_into`]); batched prefill always reads the `f32` cache.
    pub(crate) fn new_compact(max_seq: usize, n_kv_heads: usize, head_dim: usize) -> Result<Self> {
        let mut cache = Self::new(max_seq, n_kv_heads, head_dim)?;
        let len = cache.k.len();
        cache.compact = Some(KvCompactCache {
            kb: zeroed_u16(len, "compact key cache")?,
            vb: zeroed_u16(len, "compact value cache")?,
        });
        Ok(cache)
    }

    #[inline]
    pub(crate) fn write_pos(&mut self, pos: usize, k_vec: &[f32], v_vec: &[f32]) {
        let hd = self.head_dim;
        assert!(pos < self.max_seq, "KV position {pos} >= {}", self.max_seq);
        for kv_h in 0..self.n_kv_heads {
            let dst_off = (kv_h * self.max_seq + pos) * hd;
            let src_off = kv_h * hd;
            self.k[dst_off..dst_off + hd].copy_from_slice(&k_vec[src_off..src_off + hd]);
            self.v[dst_off..dst_off + hd].copy_from_slice(&v_vec[src_off..src_off + hd]);
            if let Some(c) = self.compact.as_mut() {
                let k_src = &k_vec[src_off..src_off + hd];
                let v_src = &v_vec[src_off..src_off + hd];
                for (d, &x) in c.kb[dst_off..dst_off + hd].iter_mut().zip(k_src) {
                    *d = f32_to_bf16(x);
                }
                for (d, &x) in c.vb[dst_off..dst_off + hd].iter_mut().zip(v_src) {
                    *d = f32_to_bf16(x);
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn attend_head_into(
        &self,
        h: usize,
        gqa: usize,
        t_start: usize,
        seq_len: usize,
        scale: f32,
        qh: &[f32],
        scores_buf: &mut [f32],
        dst: &mut [f32],
    ) {
        let hd = self.head_dim;
        let win_len = seq_len - t_start;
        let kv_h = h / gqa;
        let k_head_base = kv_h * self.max_seq * hd;
        let v_head_base = kv_h * self.max_seq * hd;

        let mut max_s = f32::NEG_INFINITY;
        let mut wi = 0usize;
        while wi + 4 <= win_len {
            let t0 = t_start + wi;
            let k0 = &self.k[k_head_base + t0 * hd..k_head_base + (t0 + 1) * hd];
            let k1 = &self.k[k_head_base + (t0 + 1) * hd..k_head_base + (t0 + 2) * hd];
            let k2 = &self.k[k_head_base + (t0 + 2) * hd..k_head_base + (t0 + 3) * hd];
            let k3 = &self.k[k_head_base + (t0 + 3) * hd..k_head_base + (t0 + 4) * hd];
            let dots = crate::host_simd::dot4_f32(qh, k0, k1, k2, k3);
            for j in 0..4 {
                let s = dots[j] * scale;
                scores_buf[wi + j] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            wi += 4;
        }
        while wi < win_len {
            let t = t_start + wi;
            let kh = &self.k[k_head_base + t * hd..k_head_base + (t + 1) * hd];
            let s = crate::host_simd::dot_f32(qh, kh) * scale;
            scores_buf[wi] = s;
            if s > max_s {
                max_s = s;
            }
            wi += 1;
        }
        let scores = &mut scores_buf[..win_len];
        let sum = crate::host_simd::softmax_exp_sum_inplace(scores, max_s);
        let inv = (1.0f64 / sum.max(1e-30)) as f32;
        crate::host_simd::scale_inplace(scores, inv);
        let v_slice = &self.v[v_head_base + t_start * hd..v_head_base + seq_len * hd];
        crate::host_simd::axpy_pv_into(scores, v_slice, hd, dst);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn attend_row_inline(
        &self,
        q: &[f32],
        seq_len: usize,
        n_heads: usize,
        scale: f32,
        sliding_window: Option<usize>,
        scores_buf: &mut [f32],
        out: &mut [f32],
    ) {
        let hd = self.head_dim;
        let gqa = (n_heads / self.n_kv_heads.max(1)).max(1);
        let t_start = match sliding_window {
            Some(w) if w > 0 => seq_len.saturating_sub(w),
            _ => 0,
        };
        for h in 0..n_heads {
            self.attend_head_into(
                h,
                gqa,
                t_start,
                seq_len,
                scale,
                &q[h * hd..(h + 1) * hd],
                scores_buf,
                &mut out[h * hd..(h + 1) * hd],
            );
        }
    }

    /// Query heads `h0..h1` over the compact copy `c`, into `out` (head `h0` first). Keys are
    /// widened four rows at a time and values [`ATTN_KEY_TILE`] rows at a time into `tiles`, once
    /// for all heads of the range that share a KV head, and go through the same kernels in the
    /// same key order as [`Self::attend_head_into`] (`dot4_f32` on the same groups of four keys,
    /// then `dot_f32`, and the PV sum in key order through [`axpy_pv_accumulate`]). So every
    /// non-NaN output has the same bits as [`Self::attend_head_into`] on an `f32` cache holding
    /// the widened values.
    #[allow(clippy::too_many_arguments)]
    fn attend_heads_compact_into(
        &self,
        c: &KvCompactCache,
        h0: usize,
        h1: usize,
        gqa: usize,
        t_start: usize,
        seq_len: usize,
        scale: f32,
        q: &[f32],
        tiles: &mut KvCompactTiles,
        out: &mut [f32],
    ) {
        let hd = self.head_dim;
        let win_len = seq_len - t_start;
        let mut h = h0;
        while h < h1 {
            // Heads h..g1 read KV head `kv_h`.
            let kv_h = h / gqa;
            let g1 = ((kv_h + 1) * gqa).min(h1);
            let ng = g1 - h;
            let base = kv_h * self.max_seq * hd + t_start * hd;
            let qs = &q[h * hd..g1 * hd];
            tiles.scores.clear();
            tiles.scores.resize(ng * win_len, 0.0);
            tiles.max.clear();
            tiles.max.resize(ng, f32::NEG_INFINITY);

            let mut wi = 0usize;
            while wi + 4 <= win_len {
                let off = base + wi * hd;
                widen_bf16(&c.kb[off..off + 4 * hd], &mut tiles.k);
                let (k01, k23) = tiles.k.split_at(2 * hd);
                let (k0, k1) = k01.split_at(hd);
                let (k2, k3) = k23.split_at(hd);
                for (g, qh) in qs.chunks_exact(hd).enumerate() {
                    let dots = crate::host_simd::dot4_f32(qh, k0, k1, k2, k3);
                    let max_s = &mut tiles.max[g];
                    for j in 0..4 {
                        let s = dots[j] * scale;
                        tiles.scores[g * win_len + wi + j] = s;
                        if s > *max_s {
                            *max_s = s;
                        }
                    }
                }
                wi += 4;
            }
            while wi < win_len {
                let off = base + wi * hd;
                widen_bf16(&c.kb[off..off + hd], &mut tiles.k);
                for (g, qh) in qs.chunks_exact(hd).enumerate() {
                    let s = crate::host_simd::dot_f32(qh, &tiles.k) * scale;
                    tiles.scores[g * win_len + wi] = s;
                    if s > tiles.max[g] {
                        tiles.max[g] = s;
                    }
                }
                wi += 1;
            }
            for (g, scores) in tiles.scores.chunks_exact_mut(win_len).enumerate() {
                let sum = crate::host_simd::softmax_exp_sum_inplace(scores, tiles.max[g]);
                let inv = (1.0f64 / sum.max(1e-30)) as f32;
                crate::host_simd::scale_inplace(scores, inv);
            }
            let dst = &mut out[(h - h0) * hd..(g1 - h0) * hd];
            dst.fill(0.0);
            let mut t0 = 0usize;
            while t0 < win_len {
                let t1 = (t0 + ATTN_KEY_TILE).min(win_len);
                let off = base + t0 * hd;
                widen_bf16(&c.vb[off..off + (t1 - t0) * hd], &mut tiles.v);
                for (g, dst_g) in dst.chunks_exact_mut(hd).enumerate() {
                    crate::host_simd::axpy_pv_accumulate(
                        &tiles.scores[g * win_len + t0..g * win_len + t1],
                        &tiles.v,
                        hd,
                        dst_g,
                    );
                }
                t0 = t1;
            }
            h = g1;
        }
    }

    /// Attention of one query row over positions `..seq_len` (the last `sliding_window` of them
    /// when set). With `compact`, a cache made by [`Self::new_compact`] reads its bf16 copy
    /// ([`Self::attend_heads_compact_into`]); callers set it only for generated tokens, so prompt
    /// processing reads the `f32` cache on every path. Without it, or without a copy, this is the
    /// `f32` path.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_into(
        &self,
        q: &[f32],
        seq_len: usize,
        n_heads: usize,
        scale: f32,
        sliding_window: Option<usize>,
        scores_buf: &mut [f32],
        out: &mut [f32],
        compact: bool,
    ) {
        let hd = self.head_dim;
        let gqa = (n_heads / self.n_kv_heads.max(1)).max(1);
        assert!(
            seq_len <= self.max_seq && n_heads.saturating_sub(1) / gqa < self.n_kv_heads.max(1),
            "attention over {seq_len} positions and {n_heads} heads on a cache of {} positions and {} KV heads",
            self.max_seq,
            self.n_kv_heads
        );
        let compact = if compact { self.compact.as_ref() } else { None };
        let t_start = match sliding_window {
            Some(w) if w > 0 => seq_len.saturating_sub(w),
            _ => 0,
        };
        let win_len = seq_len - t_start;
        let total_macs = win_len.saturating_mul(n_heads).saturating_mul(hd);
        let n_threads = crate::host_simd::host_thread_cap().min(n_heads);

        if n_heads > 1 && n_threads > 1 && total_macs >= 262_144 {
            let heads_per = n_heads.div_ceil(n_threads);
            let mut chunk_lens = Vec::with_capacity(n_threads);
            let mut h_starts = Vec::with_capacity(n_threads);
            let mut h = 0usize;
            while h < n_heads {
                let take = heads_per.min(n_heads - h);
                h_starts.push(h);
                chunk_lens.push(take * hd);
                h += take;
            }
            crate::host_simd::parallel_for_chunks_mut(
                &mut out[..n_heads * hd],
                &chunk_lens,
                n_threads,
                |ci, out_chunk| {
                    let h0 = h_starts[ci];
                    let count = out_chunk.len() / hd;
                    if let Some(c) = compact {
                        let mut tiles = KvCompactTiles::new(hd, win_len);
                        self.attend_heads_compact_into(
                            c,
                            h0,
                            h0 + count,
                            gqa,
                            t_start,
                            seq_len,
                            scale,
                            q,
                            &mut tiles,
                            out_chunk,
                        );
                        return;
                    }
                    let mut local_scores = vec![0.0f32; win_len];
                    for lh in 0..count {
                        let head_idx = h0 + lh;
                        self.attend_head_into(
                            head_idx,
                            gqa,
                            t_start,
                            seq_len,
                            scale,
                            &q[head_idx * hd..(head_idx + 1) * hd],
                            &mut local_scores,
                            &mut out_chunk[lh * hd..(lh + 1) * hd],
                        );
                    }
                },
            );
            return;
        }
        let Some(c) = compact else {
            self.attend_row_inline(q, seq_len, n_heads, scale, sliding_window, scores_buf, out);
            return;
        };
        let mut tiles = KvCompactTiles::new(hd, win_len);
        self.attend_heads_compact_into(
            c,
            0,
            n_heads,
            gqa,
            t_start,
            seq_len,
            scale,
            q,
            &mut tiles,
            &mut out[..n_heads * hd],
        );
    }

    /// Causal attention for query rows `r_lo..r_hi` of a prompt chunk starting at `chunk_start`,
    /// written to `out` (row `r_lo` first).
    ///
    /// Rows go in blocks of up to `row_block`, and every row of a block must have its window
    /// start at the same key: pass 1 unless no row's window starts after key 0. For each block
    /// and each group of query heads that share a KV head, every group of 4 keys (QK) and every
    /// V tile of [`ATTN_KEY_TILE`] keys (PV) serves all of those rows and heads before moving on,
    /// and four queries at a time share each key load in `dot4x4_f32`. Each (row, head, key) dot
    /// product uses the same 4-key grouping and the same arithmetic as
    /// [`Self::attend_head_into`] (`dot4x4_f32` matches `dot4_f32` for every non-NaN result). The
    /// running maximum, softmax and normalisation are per row in key order, and the PV sum runs
    /// in key order through [`axpy_pv_accumulate`], so every non-NaN output has the same bits as
    /// on the per-row path, and an output that is NaN on one path is NaN on the other. NaN bit
    /// patterns (payload, sign, quiet or signaling) are not guaranteed to match: Rust leaves them
    /// unspecified.
    #[allow(clippy::too_many_arguments)]
    fn attend_rows_blocked(
        &self,
        chunk_start: usize,
        r_lo: usize,
        r_hi: usize,
        q_rows: &[f32],
        q_stride: usize,
        n_heads: usize,
        scale: f32,
        sliding_window: Option<usize>,
        row_block: usize,
        out: &mut [f32],
    ) {
        use crate::host_simd::{
            axpy_pv_accumulate, dot_f32, dot4_f32, dot4x4_f32, scale_inplace,
            softmax_exp_sum_inplace,
        };
        let hd = self.head_dim;
        let q_dim = n_heads * hd;
        let gqa = (n_heads / self.n_kv_heads.max(1)).max(1);
        let mut scores: Vec<f32> = Vec::new();
        let mut maxs: Vec<f32> = Vec::new();
        let mut b0 = r_lo;
        let t_start = |seq_len: usize| match sliding_window {
            Some(w) if w > 0 => seq_len.saturating_sub(w),
            _ => 0,
        };
        while b0 < r_hi {
            let b1 = (b0 + row_block.max(1)).min(r_hi);
            let nb = b1 - b0;
            // Keys are indexed from the block's shared window start `t_lo`, as in
            // `attend_head_into`, so its 4-key groups start there too.
            let t_lo = t_start(chunk_start + b0 + 1);
            debug_assert_eq!(t_start(chunk_start + b1), t_lo);
            // Window of the block's last (longest) row.
            let max_win = chunk_start + b1 - t_lo;
            let win = |i: usize| chunk_start + b0 + i + 1 - t_lo;
            let mut h0 = 0usize;
            while h0 < n_heads {
                let kv_h = h0 / gqa;
                let h1 = ((kv_h + 1) * gqa).min(n_heads);
                let ng = h1 - h0;
                let base = (kv_h * self.max_seq + t_lo) * hd;
                let k = &self.k[base..base + max_win * hd];
                let v = &self.v[base..base + max_win * hd];
                scores.clear();
                scores.resize(nb * ng * max_win, 0.0);
                maxs.clear();
                maxs.resize(nb * ng, f32::NEG_INFINITY);
                let q_of = |i: usize, g: usize| {
                    let at = (b0 + i) * q_stride + (h0 + g) * hd;
                    &q_rows[at..at + hd]
                };

                // QK^T, one group of 4 keys at a time for every row and head of the block. A row
                // takes a group as a whole (`dot4_f32`, or four rows at once through
                // `dot4x4_f32`, which gives the same bits) while all 4 keys lie in its window,
                // and its last 1-3 keys one by one (`dot_f32`), exactly as `attend_head_into`
                // groups them. Each row still sees its keys in increasing order.
                let mut wi = 0usize;
                while wi < max_win {
                    let ks: [&[f32]; 4] = std::array::from_fn(|j| {
                        let t = (wi + j).min(max_win - 1);
                        &k[t * hd..(t + 1) * hd]
                    });
                    // Windows grow with the row index, so rows with the full group are a suffix.
                    let first_full = (0..nb).find(|&i| win(i) >= wi + 4).unwrap_or(nb);
                    let n_full = (nb - first_full) * ng;
                    let query = |x: usize| (first_full + x / ng, x % ng);
                    let mut store = |i: usize, g: usize, dots: [f32; 4]| {
                        let slot = i * ng + g;
                        let row = &mut scores[slot * max_win..(slot + 1) * max_win];
                        let mut m = maxs[slot];
                        for (jj, &d) in dots.iter().enumerate() {
                            let sv = d * scale;
                            row[wi + jj] = sv;
                            if sv > m {
                                m = sv;
                            }
                        }
                        maxs[slot] = m;
                    };
                    let mut x = 0usize;
                    while x + 4 <= n_full {
                        let quad: [(usize, usize); 4] = std::array::from_fn(|y| query(x + y));
                        let qs: [&[f32]; 4] = quad.map(|(i, g)| q_of(i, g));
                        let dots = dot4x4_f32(qs, ks[0], ks[1], ks[2], ks[3]);
                        for (y, (i, g)) in quad.into_iter().enumerate() {
                            store(i, g, dots[y]);
                        }
                        x += 4;
                    }
                    while x < n_full {
                        let (i, g) = query(x);
                        store(i, g, dot4_f32(q_of(i, g), ks[0], ks[1], ks[2], ks[3]));
                        x += 1;
                    }
                    // Rows whose window ends inside this group: their last keys one by one.
                    for i in 0..first_full {
                        let w = win(i);
                        if w <= wi {
                            continue;
                        }
                        for g in 0..ng {
                            let q = q_of(i, g);
                            let slot = i * ng + g;
                            let mut m = maxs[slot];
                            for t in wi..w {
                                let sv = dot_f32(q, &k[t * hd..(t + 1) * hd]) * scale;
                                scores[slot * max_win + t] = sv;
                                if sv > m {
                                    m = sv;
                                }
                            }
                            maxs[slot] = m;
                        }
                    }
                    wi += 4;
                }

                // Softmax per row and head, then zero the outputs the PV pass accumulates into.
                for i in 0..nb {
                    for g in 0..ng {
                        let slot = i * ng + g;
                        let row = &mut scores[slot * max_win..slot * max_win + win(i)];
                        let sum = softmax_exp_sum_inplace(row, maxs[slot]);
                        let inv = (1.0f64 / sum.max(1e-30)) as f32;
                        scale_inplace(row, inv);
                        let o = (b0 - r_lo + i) * q_dim + (h0 + g) * hd;
                        out[o..o + hd].fill(0.0);
                    }
                }

                // PV: one value tile at a time, accumulated in key order.
                let mut t0 = 0usize;
                while t0 < max_win {
                    let t1 = (t0 + ATTN_KEY_TILE).min(max_win);
                    for i in 0..nb {
                        let end = t1.min(win(i));
                        if t0 >= end {
                            continue;
                        }
                        for g in 0..ng {
                            let slot = i * ng + g;
                            let o = (b0 - r_lo + i) * q_dim + (h0 + g) * hd;
                            axpy_pv_accumulate(
                                &scores[slot * max_win + t0..slot * max_win + end],
                                &v[t0 * hd..end * hd],
                                hd,
                                &mut out[o..o + hd],
                            );
                        }
                    }
                    t0 = t1;
                }
                h0 = h1;
            }
            b0 = b1;
        }
    }

    /// Query rows `r_lo..r_hi` of a prompt chunk into `out` (row `r_lo` first): the blocked
    /// kernel at a SIMD level, and main's per-row loop at the scalar level, which stays the
    /// reference path there.
    #[allow(clippy::too_many_arguments)]
    fn attend_row_range(
        &self,
        chunk_start: usize,
        r_lo: usize,
        r_hi: usize,
        q_rows: &[f32],
        q_stride: usize,
        n_heads: usize,
        scale: f32,
        sliding_window: Option<usize>,
        row_block: usize,
        out: &mut [f32],
    ) {
        if crate::host_simd::simd_level() != crate::host_simd::SimdLevel::Scalar {
            self.attend_rows_blocked(
                chunk_start,
                r_lo,
                r_hi,
                q_rows,
                q_stride,
                n_heads,
                scale,
                sliding_window,
                row_block,
                out,
            );
            return;
        }
        let q_dim = n_heads * self.head_dim;
        let last_seq_len = chunk_start + r_hi;
        let max_win = match sliding_window {
            Some(w) if w > 0 => last_seq_len.min(w),
            _ => last_seq_len,
        };
        let mut scores_buf = vec![0.0f32; max_win];
        for r in r_lo..r_hi {
            let q_r = &q_rows[r * q_stride..r * q_stride + q_dim];
            let local_r = r - r_lo;
            let out_r = &mut out[local_r * q_dim..(local_r + 1) * q_dim];
            self.attend_row_inline(
                q_r,
                chunk_start + r + 1,
                n_heads,
                scale,
                sliding_window,
                &mut scores_buf,
                out_r,
            );
        }
    }

    /// Causal batched prefill attention over `rows` contiguous query tokens starting at `chunk_start`.
    ///
    /// Expects `K`/`V` for `chunk_start..chunk_start + rows` to already be written into the cache.
    /// Partitions work across local CPU cores via the persistent host pool by cumulative causal
    /// window length so triangular prefill chunks balance cleanly while remaining 0-ULP bit-exact
    /// to sequential `attend_into` for every non-NaN output; NaN outputs stay NaN, but their bit
    /// patterns may differ (see [`Self::attend_rows_blocked`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_batch_into(
        &self,
        chunk_start: usize,
        rows: usize,
        q_rows: &[f32],
        q_stride: usize,
        n_heads: usize,
        scale: f32,
        sliding_window: Option<usize>,
        out_rows: &mut [f32],
    ) {
        if rows == 0 {
            return;
        }
        let q_dim = n_heads.checked_mul(self.head_dim).expect("q_dim overflow");
        assert!(
            rows.checked_mul(q_dim)
                .is_some_and(|need| out_rows.len() >= need)
        );
        assert!(
            q_stride >= q_dim
                && (rows - 1)
                    .checked_mul(q_stride)
                    .and_then(|v| v.checked_add(q_dim))
                    .is_some_and(|need| q_rows.len() >= need)
        );

        let win_for = |r: usize| -> usize {
            let seq_len = chunk_start + r + 1;
            match sliding_window {
                Some(w) if w > 0 => seq_len.min(w),
                _ => seq_len,
            }
        };
        let total_win: usize = (0..rows).map(win_for).sum();
        let total_macs = total_win.saturating_mul(q_dim);
        let n_threads = crate::host_simd::attn_thread_cap().min(rows);
        // Rows whose windows all start at key 0 (no sliding window, or one that still covers the
        // whole chunk) share their key grouping and go in blocks; otherwise each row's window
        // starts at its own key and rows go one at a time (still sharing K/V across heads).
        let row_block = match sliding_window {
            Some(w) if w > 0 && chunk_start + rows > w => 1,
            _ => ATTN_ROW_BLOCK,
        };

        if rows == 1 || n_threads <= 1 || total_macs < 262_144 {
            self.attend_row_range(
                chunk_start,
                0,
                rows,
                q_rows,
                q_stride,
                n_heads,
                scale,
                sliding_window,
                row_block,
                &mut out_rows[..rows * q_dim],
            );
            return;
        }
        // Work-balanced contiguous row splits using cumulative causal window length.
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n_threads);
        let mut chunk_lens: Vec<usize> = Vec::with_capacity(n_threads);
        let mut cur_start = 0usize;
        let mut cum = 0usize;
        for tid in 0..n_threads {
            let target = (tid + 1).saturating_mul(total_win) / n_threads;
            let mut r = cur_start;
            while r < rows && (r == cur_start || cum < target) {
                cum += win_for(r);
                r += 1;
            }
            if tid + 1 == n_threads {
                r = rows;
            }
            if r > cur_start {
                ranges.push((cur_start, r));
                chunk_lens.push((r - cur_start) * q_dim);
                cur_start = r;
            }
            if cur_start >= rows {
                break;
            }
        }

        crate::host_simd::parallel_for_chunks_mut(
            &mut out_rows[..rows * q_dim],
            &chunk_lens,
            n_threads,
            |ci, slice_out| {
                let (r_start, r_end) = ranges[ci];
                self.attend_row_range(
                    chunk_start,
                    r_start,
                    r_end,
                    q_rows,
                    q_stride,
                    n_heads,
                    scale,
                    sliding_window,
                    row_block,
                    slice_out,
                );
            },
        );
    }
}

// ============================================================================
// Gemma 4 Config & Resident Layer Structures
// ============================================================================

#[derive(Debug, Clone, Deserialize)]
struct Gemma4PackConfig {
    model_name: String,
    hidden_size: usize,
    intermediate_size: usize,
    #[serde(default)]
    use_double_wide_mlp: bool,
    num_hidden_layers: usize,
    layer_types: Vec<String>,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    num_global_key_value_heads: usize,
    head_dim: usize,
    global_head_dim: usize,
    #[serde(default)]
    attention_k_eq_v: bool,
    #[serde(default)]
    num_kv_shared_layers: usize,
    sliding_window: usize,
    #[serde(default)]
    hidden_size_per_layer_input: usize,
    vocab_size: usize,
    #[serde(default)]
    vocab_size_per_layer_input: usize,
    sliding_rope_theta: f64,
    full_rope_theta: f64,
    full_partial_rotary_factor: f64,
    rms_norm_eps: f32,
    final_logit_softcapping: f32,
    bos_token_id: Option<u32>,
    #[serde(default)]
    eos_token_ids: Vec<u32>,
}

impl Gemma4PackConfig {
    fn is_full(&self, l: usize) -> bool {
        self.layer_types
            .get(l)
            .is_some_and(|s| s == "full_attention")
    }
    fn first_shared(&self) -> usize {
        self.num_hidden_layers
            .saturating_sub(self.num_kv_shared_layers)
    }
    fn is_shared(&self, l: usize) -> bool {
        l >= self.first_shared()
    }
    fn kv_source(&self, l: usize) -> usize {
        if !self.is_shared(l) {
            return l;
        }
        let target = self.layer_types[l].as_str();
        (0..self.first_shared())
            .rev()
            .find(|&j| self.layer_types[j] == target)
            .unwrap_or(0)
    }
    fn head_dim(&self, l: usize) -> usize {
        if self.is_full(l) {
            self.global_head_dim
        } else {
            self.head_dim
        }
    }
    fn kv_heads(&self, l: usize) -> usize {
        if self.is_full(l) {
            self.num_global_key_value_heads
        } else {
            self.num_key_value_heads
        }
    }
    fn q_dim(&self, l: usize) -> Result<usize> {
        checked_dimension(
            self.num_attention_heads.checked_mul(self.head_dim(l)),
            "Gemma 4 query dimension",
        )
    }
    fn kv_dim(&self, l: usize) -> Result<usize> {
        checked_dimension(
            self.kv_heads(l).checked_mul(self.head_dim(l)),
            "Gemma 4 key/value dimension",
        )
    }
    fn k_eq_v(&self, l: usize) -> bool {
        self.attention_k_eq_v && self.is_full(l)
    }
    fn inter(&self, l: usize) -> Result<usize> {
        if self.use_double_wide_mlp && self.is_shared(l) {
            checked_dimension(
                self.intermediate_size.checked_mul(2),
                "Gemma 4 double-wide MLP",
            )
        } else {
            Ok(self.intermediate_size)
        }
    }
    fn has_ple(&self) -> bool {
        self.hidden_size_per_layer_input > 0
    }
    fn ple_vocab_size(&self) -> usize {
        if self.vocab_size_per_layer_input > 0 {
            self.vocab_size_per_layer_input
        } else {
            self.vocab_size
        }
    }
}

struct Gemma4Dimensions {
    cfg: Gemma4PackConfig,
    max_inter: usize,
    max_q: usize,
    gate_up_dim: usize,
    qkv_buf_len: usize,
    total_ple: usize,
    max_in: usize,
    max_out: usize,
}

fn gemma4_dimensions(reader: &MxqPackArchive) -> Result<Gemma4Dimensions> {
    let g4_raw = reader.read_entry("gemma4_config.json")?;
    let cfg: Gemma4PackConfig = serde_json::from_slice(&g4_raw)
        .map_err(|e| ExtRuntimeError::Validation(format!("gemma4_config.json: {e}")))?;
    if cfg.num_hidden_layers > reader.manifest().entries.len() {
        return Err(ExtRuntimeError::Validation(format!(
            "num_hidden_layers {} exceeds the number of pack entries",
            cfg.num_hidden_layers,
        )));
    }

    let (mut max_inter, mut max_q, mut max_kv) = if cfg.num_hidden_layers == 0 {
        (cfg.intermediate_size, cfg.hidden_size, cfg.hidden_size)
    } else {
        (0, 0, 0)
    };
    for l in 0..cfg.num_hidden_layers {
        max_inter = max_inter.max(cfg.inter(l)?);
        max_q = max_q.max(cfg.q_dim(l)?);
        max_kv = max_kv.max(cfg.kv_dim(l)?);
    }
    let gate_up_dim = checked_dimension(max_inter.checked_mul(2), "Gemma 4 gate/up")?;
    let attn_out_dim = checked_dimension(max_q.checked_mul(2), "Gemma 4 attention output")?;
    let qkv_buf_len = checked_dimension(
        max_kv.checked_mul(2).and_then(|n| max_q.checked_add(n)),
        "Gemma 4 QKV projection",
    )?;
    let ple_dim = cfg.hidden_size_per_layer_input;
    let total_ple = checked_dimension(
        cfg.num_hidden_layers.checked_mul(ple_dim),
        "Gemma 4 per-layer input",
    )?;
    let a16_scale = if reader.has_required_feature(FEATURE_A16_S8S8_V1) {
        2
    } else {
        1
    };
    let h = cfg.hidden_size;
    let base_max_in = checked_arena_bytes(
        h.max(max_inter).max(max_q),
        // W6 planes double the input channels (`[4q ; q]`).
        a16_scale
            * if reader.has_required_feature(FEATURE_W6_PLANES_V1) {
                2
            } else {
                1
            },
        "Gemma 4 input arena",
    )?;
    let base_max_out = checked_arena_bytes(
        cfg.vocab_size.max(gate_up_dim).max(attn_out_dim),
        a16_scale,
        "Gemma 4 output arena",
    )?;
    let (max_in, max_out) = pack_batched_arena_requirements(reader, base_max_in, base_max_out)?;
    Ok(Gemma4Dimensions {
        cfg,
        max_inter,
        max_q,
        gate_up_dim,
        qkv_buf_len,
        total_ple,
        max_in,
        max_out,
    })
}

/// Use the loader's dimensions without loading missing projections of a reduced pack.
/// A `compile-linears` bundle has no text architecture; its own manifest gives the widths.
pub(crate) fn text_arena_requirements(reader: &MxqPackArchive) -> Result<(usize, usize)> {
    if reader
        .manifest()
        .find_entry(crate::pack_linears::LINEARS_MANIFEST)
        .is_some()
    {
        return crate::pack_linears::linears_arena_requirements(reader);
    }
    let arch = reader.xylo_ext().xylo_arch.as_ref().ok_or_else(|| {
        ExtRuntimeError::Validation("--m1-stages needs a pack-llm xylo_arch".into())
    })?;
    match arch.family {
        ArchFamily::Gemma4 => {
            let dims = gemma4_dimensions(reader)?;
            Ok((dims.max_in, dims.max_out))
        }
        ArchFamily::Qwen2_5 | ArchFamily::Qwen3 | ArchFamily::Qwen3_5 | ArchFamily::Llama3 => {
            crate::pack_qwen::qwen_llama_arena_requirements(reader, arch)
        }
        ArchFamily::Raon1Nano => crate::pack_raon::raon_arena_requirements(reader),
        other => Err(ExtRuntimeError::Validation(format!(
            "--m1-stages: unsupported pack-llm architecture {other:?}"
        ))),
    }
}

enum AttnProj {
    QOnly(ShardedProj),
    FusedQk(ShardedProj),
    FusedQkv(ShardedProj),
    SeparateQk {
        q: ShardedProj,
        k: ShardedProj,
    },
    SeparateQkv {
        q: ShardedProj,
        k: ShardedProj,
        v: ShardedProj,
    },
}

pub(crate) enum MlpGateUp {
    Fused(ShardedProj),
    Separate { gate: ShardedProj, up: ShardedProj },
}

struct Gemma4Layer {
    is_full: bool,
    is_shared: bool,
    kv_source: usize,
    k_eq_v: bool,
    q_dim: usize,
    kv_dim: usize,
    head_dim: usize,
    inter: usize,
    in_ln: Vec<f32>,
    attn_proj: AttnProj,
    q_norm: Vec<f32>,
    k_norm: Option<Vec<f32>>,
    o_proj: ShardedProj,
    o_smooth_inv: Option<Vec<f32>>,
    post_attn_ln: Vec<f32>,
    pre_ff_ln: Vec<f32>,
    gate_up: MlpGateUp,
    down_proj: ShardedProj,
    down_smooth_inv: Option<Vec<f32>>,
    post_ff_ln: Vec<f32>,
    ple_gate: Option<ShardedProj>,
    ple_gate_smooth_inv: Option<Vec<f32>>,
    ple_proj: Option<ShardedProj>,
    ple_proj_smooth_inv: Option<Vec<f32>>,
    post_ple_ln: Option<Vec<f32>>,
    layer_scalar: f32,
}

impl Gemma4Layer {
    fn prefill_projs_mut(&mut self) -> Vec<&mut ShardedProj> {
        let mut out = Vec::with_capacity(8);
        match &mut self.attn_proj {
            AttnProj::QOnly(q) | AttnProj::FusedQk(q) | AttnProj::FusedQkv(q) => out.push(q),
            AttnProj::SeparateQk { q, k } => {
                out.push(q);
                out.push(k);
            }
            AttnProj::SeparateQkv { q, k, v } => {
                out.push(q);
                out.push(k);
                out.push(v);
            }
        }
        out.push(&mut self.o_proj);
        match &mut self.gate_up {
            MlpGateUp::Fused(gu) => out.push(gu),
            MlpGateUp::Separate { gate, up } => {
                out.push(gate);
                out.push(up);
            }
        }
        out.push(&mut self.down_proj);
        if let Some(pg) = &mut self.ple_gate {
            out.push(pg);
        }
        if let Some(pp) = &mut self.ple_proj {
            out.push(pp);
        }
        out
    }
}

/// Format a user prompt with the official Gemma 4 IT chat template.
pub fn format_gemma4_chat_prompt(user_prompt: &str, no_think: bool) -> String {
    if no_think {
        format!(
            "<bos><|turn>user\n{user_prompt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        )
    } else {
        format!("<bos><|turn>user\n{user_prompt}<turn|>\n<|turn>model\n")
    }
}

struct Gemma4Scratch {
    hidden: Vec<f32>,
    xn: Vec<f32>,
    qkv_buf: Vec<f32>,
    attn_buf: Vec<f32>,
    o_buf: Vec<f32>,
    gu_buf: Vec<f32>,
    act_buf: Vec<f32>,
    down_buf: Vec<f32>,
    scores_buf: Vec<f32>,
    pg_buf: Vec<f32>,
    pp_buf: Vec<f32>,
    tok_ple: Vec<f32>,
    ctx_all: Vec<f32>,
    ple_tmp_s: Vec<f32>,
    ple_tmp_n: Vec<f32>,
    logits: Vec<f32>,
}

/// Unified `.mxqpack` Gemma 4 LLM runner (`Device` / `Mock` / `CpuSim`).
pub struct Gemma4PackRunner {
    cfg: Gemma4PackConfig,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn AriesDevice>>,
    io: Option<SharedIoArena>,
    tokenizer: Option<SimpleTokenizer>,
    embed_tokens: HostTable,
    embed_ple: Option<HostTable>,
    ple_proj_norm: Option<Vec<f32>>,
    ple_model_proj: Option<ShardedProj>,
    ple_model_proj_smooth_inv: Option<Vec<f32>>,
    hadamard_blk: usize,
    layers: Vec<Gemma4Layer>,
    final_norm: Vec<f32>,
    lm_head: ShardedProj,
    rope_sliding: RopeTable,
    rope_full: RopeTable,
    kv_caches: HashMap<usize, FlatKvCache>,
    scratch: Gemma4Scratch,
    slot_dma: Option<SlotDma>,
    slot_note: Option<String>,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    pack_compiler: String,
}

impl Drop for Gemma4PackRunner {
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

impl Gemma4PackRunner {
    pub fn load(pack_path: &Path, opts: PackLlmOptions) -> Result<Self> {
        let trace_file = opts.create_dispatch_trace_file()?;
        Self::load_with_trace_file(pack_path, opts, trace_file)
    }

    fn load_with_trace_file(
        pack_path: &Path,
        opts: PackLlmOptions,
        trace_file: Option<DispatchTraceFile>,
    ) -> Result<Self> {

        let t_load = Instant::now();
        let reader = MxqPackArchive::open(pack_path)?;

        let arch_family = reader.xylo_ext().xylo_arch.as_ref().map(|a| a.family);
        if arch_family != Some(ArchFamily::Gemma4) {
            return Err(ExtRuntimeError::Validation(format!(
                "expected ArchFamily::Gemma4 in {}, got {:?}",
                pack_path.display(),
                arch_family
            )));
        }

        let Gemma4Dimensions {
            cfg,
            max_inter,
            max_q,
            gate_up_dim,
            qkv_buf_len,
            total_ple,
            max_in,
            max_out,
        } = gemma4_dimensions(&reader)?;
        let h = cfg.hidden_size;
        let ple_dim = cfg.hidden_size_per_layer_input;
        let hadamard_blk = parse_hadamard_max_block(&reader)?;

        let tokenizer = if reader.manifest().find_entry("tokenizer.json").is_some() {
            let tok_raw = reader.read_entry("tokenizer.json")?;
            Some(
                SimpleTokenizer::from_hf_bytes(&tok_raw)
                    .map_err(|e| ExtRuntimeError::Validation(format!("tokenizer.json: {e}")))?,
            )
        } else {
            None
        };

        let dev: Option<Arc<dyn AriesDevice>> = match &opts.backend {
            PackBackend::Device(path) => {
                let rt = AriesRuntime::open_device(path)?;
                let d = rt.device().clone();
                // Lock all 8 local cores for exclusive multi-core gang dispatch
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
        let mut io = if let Some(ref d) = dev {
            Some(
                SharedIoArena::new(
                    d,
                    &mut alloc,
                    max_in,
                    max_out,
                    opts.use_mmap_imem,
                    opts.shared_io,
                )?
                .with_dispatch_trace(trace_file, t_load),
            )
        } else {
            None
        };

        let embed_tokens = read_host_table(
            &reader,
            "embed_tokens",
            "embed_tokens_scales",
            h,
            cfg.vocab_size,
        )?;
        let (embed_ple, ple_proj_norm, mut ple_model_proj, ple_model_proj_smooth_inv) = if cfg.has_ple()
        {
            // Each token has one row (and one quantization scale) per layer.
            let ple_rows = checked_dimension(
                cfg.ple_vocab_size().checked_mul(cfg.num_hidden_layers),
                "per-layer embeddings",
            )?;
            let ep = read_host_table(
                &reader,
                "embed_tokens_per_layer",
                "embed_tokens_per_layer_scales",
                ple_dim,
                ple_rows,
            )?;
            let pn = read_host_f32(&reader, "per_layer_projection_norm")?;
            let pm = load_sharded_proj(
                &reader,
                "ple_model_proj",
                &opts.backend,
                dev.as_ref(),
                &mut alloc,
                io.as_ref(),
                opts.shared_io,
            )?;
            let pm_inv = read_host_f32_opt(&reader, "ple_model_proj_smooth_inv")?;
            (Some(ep), Some(pn), Some(pm), pm_inv)
        } else {
            (None, None, None, None)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kv_caches = HashMap::new();
        for l in 0..cfg.num_hidden_layers {
            if opts.verbose {
                eprintln!(
                    "  [pack-llm] loading Gemma 4 layer {l:02}/{:02}...",
                    cfg.num_hidden_layers
                );
            }
            let is_full = cfg.is_full(l);
            let is_shared = cfg.is_shared(l);
            let kv_source = cfg.kv_source(l);
            let k_eq_v = cfg.k_eq_v(l);
            let q_dim = cfg.q_dim(l)?;
            let kv_dim = cfg.kv_dim(l)?;
            let head_dim = cfg.head_dim(l);
            let inter = cfg.inter(l)?;

            let in_ln = read_host_f32(&reader, &format!("layer_{l:02}_input_layernorm"))?;
            let q_norm = read_host_f32(&reader, &format!("layer_{l:02}_q_norm"))?;
            let k_norm = if is_shared {
                None
            } else {
                Some(read_host_f32(&reader, &format!("layer_{l:02}_k_norm"))?)
            };

            let qkv_name = format!("layer_{l:02}_qkv_proj");
            let attn_proj = if is_shared {
                AttnProj::QOnly(load_sharded_proj(
                    &reader,
                    &format!("layer_{l:02}_q_proj"),
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?)
            } else if k_eq_v {
                let qk_name = format!("layer_{l:02}_qk_proj");
                if has_proj_entry(&reader, &qk_name) {
                    AttnProj::FusedQk(load_sharded_proj(
                        &reader,
                        &qk_name,
                        &opts.backend,
                        dev.as_ref(),
                        &mut alloc,
                        io.as_ref(),
                        opts.shared_io,
                    )?)
                } else {
                    let q = load_sharded_proj(
                        &reader,
                        &format!("layer_{l:02}_q_proj"),
                        &opts.backend,
                        dev.as_ref(),
                        &mut alloc,
                        io.as_ref(),
                        opts.shared_io,
                    )?;
                    let k = load_sharded_proj(
                        &reader,
                        &format!("layer_{l:02}_k_proj"),
                        &opts.backend,
                        dev.as_ref(),
                        &mut alloc,
                        io.as_ref(),
                        opts.shared_io,
                    )?;
                    AttnProj::SeparateQk { q, k }
                }
            } else if has_proj_entry(&reader, &qkv_name) {
                AttnProj::FusedQkv(load_sharded_proj(
                    &reader,
                    &qkv_name,
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?)
            } else {
                let q = load_sharded_proj(
                    &reader,
                    &format!("layer_{l:02}_q_proj"),
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?;
                let k = load_sharded_proj(
                    &reader,
                    &format!("layer_{l:02}_k_proj"),
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?;
                let v = load_sharded_proj(
                    &reader,
                    &format!("layer_{l:02}_v_proj"),
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?;
                AttnProj::SeparateQkv { q, k, v }
            };

            let o_proj = load_sharded_proj(
                &reader,
                &format!("layer_{l:02}_o_proj"),
                &opts.backend,
                dev.as_ref(),
                &mut alloc,
                io.as_ref(),
                opts.shared_io,
            )?;
            let o_smooth_inv = read_host_f32_opt(&reader, &format!("layer_{l:02}_o_smooth_inv"))?;
            let post_attn_ln =
                read_host_f32(&reader, &format!("layer_{l:02}_post_attention_layernorm"))?;
            let pre_ff_ln =
                read_host_f32(&reader, &format!("layer_{l:02}_pre_feedforward_layernorm"))?;

            let gate_up_name = format!("layer_{l:02}_gate_up_proj");
            let gate_up = if has_proj_entry(&reader, &gate_up_name) {
                MlpGateUp::Fused(load_sharded_proj(
                    &reader,
                    &gate_up_name,
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?)
            } else {
                let gate = load_sharded_proj(
                    &reader,
                    &format!("layer_{l:02}_gate_proj"),
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?;
                let up = load_sharded_proj(
                    &reader,
                    &format!("layer_{l:02}_up_proj"),
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?;
                MlpGateUp::Separate { gate, up }
            };

            let down_proj = load_sharded_proj(
                &reader,
                &format!("layer_{l:02}_down_proj"),
                &opts.backend,
                dev.as_ref(),
                &mut alloc,
                io.as_ref(),
                opts.shared_io,
            )?;
            let down_smooth_inv =
                read_host_f32_opt(&reader, &format!("layer_{l:02}_down_smooth_inv"))?;
            let post_ff_ln =
                read_host_f32(&reader, &format!("layer_{l:02}_post_feedforward_layernorm"))?;

            let (ple_gate, ple_gate_smooth_inv, ple_proj, ple_proj_smooth_inv, post_ple_ln) =
                if cfg.has_ple() {
                    (
                        Some(load_sharded_proj(
                            &reader,
                            &format!("layer_{l:02}_ple_gate"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?),
                        read_host_f32_opt(&reader, &format!("layer_{l:02}_ple_gate_smooth_inv"))?,
                        Some(load_sharded_proj(
                            &reader,
                            &format!("layer_{l:02}_ple_proj"),
                            &opts.backend,
                            dev.as_ref(),
                            &mut alloc,
                            io.as_ref(),
                            opts.shared_io,
                        )?),
                        read_host_f32_opt(&reader, &format!("layer_{l:02}_ple_proj_smooth_inv"))?,
                        Some(read_host_f32(
                            &reader,
                            &format!("layer_{l:02}_post_per_layer_input_norm"),
                        )?),
                    )
                } else {
                    (None, None, None, None, None)
                };

            let layer_scalar = read_host_f32(&reader, &format!("layer_{l:02}_layer_scalar"))?[0];
            if !is_shared {
                let cache = if opts.kv_compact {
                    FlatKvCache::new_compact(opts.max_seq_len, cfg.kv_heads(l), head_dim)?
                } else {
                    FlatKvCache::new(opts.max_seq_len, cfg.kv_heads(l), head_dim)?
                };
                kv_caches.insert(l, cache);
            }

            layers.push(Gemma4Layer {
                is_full,
                is_shared,
                kv_source,
                k_eq_v,
                q_dim,
                kv_dim,
                head_dim,
                inter,
                in_ln,
                attn_proj,
                q_norm,
                k_norm,
                o_proj,
                o_smooth_inv,
                post_attn_ln,
                pre_ff_ln,
                gate_up,
                down_proj,
                down_smooth_inv,
                post_ff_ln,
                ple_gate,
                ple_gate_smooth_inv,
                ple_proj,
                ple_proj_smooth_inv,
                post_ple_ln,
                layer_scalar,
            });
        }

        let final_norm = read_host_f32(&reader, "final_norm")?;
        let lm_head = load_sharded_proj(
            &reader,
            "lm_head",
            &opts.backend,
            dev.as_ref(),
            &mut alloc,
            io.as_ref(),
            opts.shared_io,
        )?;

        let candidates = opts.prefill_slots >= 2
            && opts.prefill_overlap
            && (ple_model_proj
                .as_ref()
                .is_some_and(ShardedProj::second_slot_candidate)
                || layers.iter_mut().any(|l| {
                    l.prefill_projs_mut()
                        .iter()
                        .any(|p| p.second_slot_candidate())
                }));
        if opts.prefill_slots >= 2 && opts.prefill_overlap && !candidates {
            let batched = ple_model_proj
                .as_ref()
                .is_some_and(|p| p.max_prefill_rows() > 1)
                || layers.iter_mut().any(|l| {
                    l.prefill_projs_mut()
                        .iter()
                        .any(|p| p.max_prefill_rows() > 1)
                });
            eprintln!(
                "  [pack-llm] no second prefill slot: {}",
                if batched {
                    "no batched prefill projection qualifies (one shard on shared I/O, with no IMEM bootstrap handoff, which is not yet proven isolated)"
                } else {
                    "the pack has no batched prefill variants"
                }
            );
        }
        if candidates
            && let (Some(d), Some(arena)) = (dev.as_ref(), io.as_mut())
            && opts.shared_io
        {
            let slot1 = arena.add_second_slot(d, &mut alloc)?;
            let slot_sizes = arena.slot_sizes();
            let mut copied = 0usize;
            let mut total = 0usize;
            if let Some(p) = ple_model_proj.as_mut() {
                total += 1;
                copied += usize::from(
                    p.attach_second_slot(&reader, d, &mut alloc, slot1, slot_sizes)?,
                );
            }
            for layer in layers.iter_mut() {
                for p in layer.prefill_projs_mut() {
                    total += 1;
                    copied += usize::from(
                        p.attach_second_slot(&reader, d, &mut alloc, slot1, slot_sizes)?,
                    );
                }
            }
            if copied == 0 {
                let freed = arena.drop_second_slot();
                alloc.total_allocated = alloc.total_allocated.saturating_sub(freed);
            }
            if opts.verbose || copied < total {
                eprintln!(
                    "  [pack-llm] second prefill slot: in=0x{:010x} out=0x{:010x}, {copied} projections{}",
                    slot1.0,
                    slot1.1,
                    if copied < total {
                        format!(" of {total}; pairs that use the others stay on one slot")
                    } else {
                        String::new()
                    }
                );
            }
        }

        let rope_sliding =
            RopeTable::new(opts.max_seq_len, cfg.head_dim, cfg.sliding_rope_theta, None)?;
        let rope_full = RopeTable::new(
            opts.max_seq_len,
            cfg.global_head_dim,
            cfg.full_rope_theta,
            Some(cfg.full_partial_rotary_factor),
        )?;
        let scratch = Gemma4Scratch {
            hidden: zeroed_f32(h, "hidden state")?,
            xn: zeroed_f32(h, "projection input")?,
            qkv_buf: zeroed_f32(qkv_buf_len, "attention projection")?,
            attn_buf: zeroed_f32(max_q, "attention output")?,
            o_buf: zeroed_f32(h, "output projection")?,
            gu_buf: zeroed_f32(gate_up_dim, "gate/up projection")?,
            act_buf: zeroed_f32(max_inter, "MLP activation")?,
            down_buf: zeroed_f32(h, "down projection")?,
            scores_buf: zeroed_f32(opts.max_seq_len, "attention scores")?,
            pg_buf: zeroed_f32(ple_dim.max(1), "per-layer gate")?,
            pp_buf: zeroed_f32(h, "per-layer projection")?,
            tok_ple: zeroed_f32(total_ple, "per-layer token embeddings")?,
            ctx_all: zeroed_f32(total_ple, "per-layer context")?,
            ple_tmp_s: zeroed_f32(ple_dim.max(1), "per-layer input")?,
            ple_tmp_n: zeroed_f32(ple_dim.max(1), "per-layer normalized input")?,
            logits: zeroed_f32(cfg.vocab_size, "logits")?,
        };

        let pack_compiler = extract_pack_compiler_info(&reader, lm_head.first_header());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if let Some(io) = &io {
            io.write_dispatch_trace_header(pack_path);
        }
        if opts.verbose {
            let (rt_ver, rt_sha) = runtime_build_info();
            eprintln!(
                "  [pack-llm] loaded {} (runtime=aries-ext {rt_ver}@{rt_sha}, compiler={pack_compiler}, ddr={:.2} MiB, load={load_ms:.1} ms)",
                cfg.model_name,
                alloc.total_allocated as f64 / (1024.0 * 1024.0)
            );
        }

        Ok(Self {
            cfg,
            opts,
            dev,
            io,
            tokenizer,
            embed_tokens,
            embed_ple,
            ple_proj_norm,
            ple_model_proj,
            ple_model_proj_smooth_inv,
            hadamard_blk,
            layers,
            final_norm,
            lm_head,
            rope_sliding,
            rope_full,
            kv_caches,
            scratch,
            slot_dma: None,
            slot_note: None,
            ddr_allocated_bytes: alloc.total_allocated,
            load_ms,
            pack_compiler,
        })
    }

    pub fn pack_compiler(&self) -> &str {
        &self.pack_compiler
    }

    pub fn tokenizer(&self) -> Option<&SimpleTokenizer> {
        self.tokenizer.as_ref()
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.cfg.eos_token_ids
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.cfg.bos_token_id
    }

    pub fn has_ple(&self) -> bool {
        self.cfg.has_ple()
    }

    pub fn load_ms(&self) -> f64 {
        self.load_ms
    }

    /// Phase lag of the batched prefill overlap, or `None` when the overlap is off.
    pub fn prefill_overlap_lag(&self) -> Option<usize> {
        self.opts.prefill_overlap.then(|| {
            self.opts
                .prefill_overlap_lag
                .unwrap_or(GEMMA4_DEFAULT_PREFILL_OVERLAP_LAG)
        })
    }

    fn dispatch_totals(&self) -> DispatchTotals {
        self.io
            .as_ref()
            .map(|io| io.counters.totals())
            .unwrap_or_default()
    }

    pub fn ddr_allocated_bytes(&self) -> u64 {
        self.ddr_allocated_bytes
    }

    /// Finish any active dispatch trace and release all pinned DMA registrations.
    ///
    /// Waits up to 100 ms for the trace writer to drain and flush. Reports kernel unpin failures.
    pub fn shutdown(&mut self) -> Result<()> {
        if let Some(ref mut io) = self.io {
            io.shutdown()?;
        }
        Ok(())
    }

    /// Format a user turn using the native Gemma 4 IT template:
    /// E2B/E4B (`gemma4_text`, `has_ple() == true`) default to direct `<|turn>model\n`;
    /// 12B (`gemma4_unified_text`, `has_ple() == false`) defaults to `<|channel>thought\n<channel|>`.
    pub fn format_chat_prompt(&self, user_prompt: &str, empty_thought: Option<bool>) -> String {
        let use_thought_stub = empty_thought.unwrap_or(!self.cfg.has_ple());
        format_gemma4_chat_prompt(user_prompt, use_thought_stub)
    }

    /// Build a Gemma 4 IT multimodal prompt token sequence with `<|image>` / `<|audio>` spans.
    pub fn build_multimodal_prompt_ids(
        &self,
        user_prompt: &str,
        n_image_tokens: usize,
        n_audio_tokens: usize,
        empty_thought: Option<bool>,
    ) -> Result<Vec<u32>> {
        let tok = self.tokenizer.as_ref().ok_or_else(|| {
            ExtRuntimeError::Validation("pack missing tokenizer.json for multimodal prompt".into())
        })?;
        let use_thought_stub = empty_thought.unwrap_or(!self.cfg.has_ple());
        let mut ids = tok
            .encode("<bos><|turn>user\n")
            .map_err(|e| ExtRuntimeError::Validation(e.to_string()))?;
        if n_image_tokens > 0 {
            ids.push(255_999); // <|image> (BOI)
            ids.extend(std::iter::repeat_n(258_880u32, n_image_tokens)); // <|image|>
            ids.push(258_882); // <image|> (EOI)
        }
        if n_audio_tokens > 0 {
            ids.push(256_000); // <|audio> (BOA)
            ids.extend(std::iter::repeat_n(258_881u32, n_audio_tokens)); // <|audio|>
            ids.push(258_883); // <audio|> (EOA)
        }
        let user_ids = tok
            .encode_plain_no_special(user_prompt)
            .map_err(|e| ExtRuntimeError::Validation(e.to_string()))?;
        ids.extend(user_ids);
        let close = if use_thought_stub {
            "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        } else {
            "<turn|>\n<|turn>model\n"
        };
        let tail = tok
            .encode_no_bos(close)
            .map_err(|e| ExtRuntimeError::Validation(e.to_string()))?;
        ids.extend(tail);
        let bos_id = self
            .bos_token_id()
            .or_else(|| tok.declared_bos_token_id())
            .ok_or_else(|| {
                ExtRuntimeError::Validation(
                    "Gemma 4 pack tokenizer does not declare a <bos> token ID".into(),
                )
            })?;
        if ids.first() != Some(&bos_id) || ids[1..].contains(&bos_id) {
            return Err(ExtRuntimeError::Validation(format!(
                "assembled Gemma 4 prompt must place a single begin-of-sequence token ({bos_id}) at index 0"
            )));
        }
        Ok(ids)
    }

    /// Run the transformer stack for `token_id` (or injected multimodal embedding `embed`) at `pos`
    /// into `self.scratch.xn` (final-normed + Hadamard-rotated input ready for `lm_head`).
    /// `kv_compact` lets attention read the compact KV copy (`--kv-compact`); only the decode step
    /// of generated tokens sets it.
    fn forward_to_final_xn<const TRACE: bool>(
        &mut self,
        token_id: usize,
        pos: usize,
        npu_ns: &mut u64,
        kv_compact: bool,
    ) -> Result<()> {
        self.forward_to_final_xn_embed::<TRACE>(None, token_id, pos, npu_ns, kv_compact)
    }

    fn forward_to_final_xn_embed<const TRACE: bool>(
        &mut self,
        embed: Option<&[f32]>,
        token_id: usize,
        pos: usize,
        npu_ns: &mut u64,
        kv_compact: bool,
    ) -> Result<()> {
        if pos >= self.opts.max_seq_len {
            return Err(ExtRuntimeError::Validation(format!(
                "position {pos} >= max_seq_len {}",
                self.opts.max_seq_len
            )));
        }
        if token_id >= self.cfg.vocab_size {
            return Err(ExtRuntimeError::Validation(format!(
                "token_id {token_id} >= vocab_size {}",
                self.cfg.vocab_size
            )));
        }
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let emb_scale = (h as f32).sqrt();
        let hblk = self.hadamard_blk;
        let has_ple = self.cfg.has_ple();
        let ple_dim = self.cfg.hidden_size_per_layer_input;
        let sc = &mut self.scratch;

        if let Some(ev) = embed {
            if ev.len() != h {
                return Err(ExtRuntimeError::Validation(format!(
                    "multimodal embed len {} != hidden_size {h}",
                    ev.len()
                )));
            }
            sc.hidden.copy_from_slice(ev);
        } else {
            self.embed_tokens
                .decode_row_scaled(token_id, emb_scale, &mut sc.hidden);
        }

        if has_ple {
            let n_l = self.cfg.num_hidden_layers;
            let ple_scale = (ple_dim as f32).sqrt();
            let inv_sqrt_h = 1.0 / emb_scale;
            let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;

            let ple = self.embed_ple.as_ref().expect("embed_ple");
            let first_row = (token_id % self.cfg.ple_vocab_size()) * n_l;
            for (layer, dst) in sc.tok_ple.chunks_exact_mut(ple_dim).enumerate() {
                ple.decode_row_scaled(first_row + layer, ple_scale, dst);
            }

            let input = ple_input(
                &sc.hidden,
                &mut sc.xn,
                h,
                hblk,
                self.ple_model_proj_smooth_inv.as_deref(),
            );
            run_sharded_proj::<TRACE>(
                self.ple_model_proj.as_ref().expect("ple_model_proj"),
                input,
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.ctx_all,
                npu_ns,
            )?;
            let pnorm = self.ple_proj_norm.as_ref().expect("ple_proj_norm");
            for l in 0..n_l {
                let s = l * ple_dim;
                for d in 0..ple_dim {
                    sc.ple_tmp_s[d] = sc.ctx_all[s + d] * inv_sqrt_h;
                }
                rms_norm_into(
                    &sc.ple_tmp_s[..ple_dim],
                    pnorm,
                    eps,
                    &mut sc.ple_tmp_n[..ple_dim],
                );
                for d in 0..ple_dim {
                    sc.tok_ple[s + d] = (sc.ple_tmp_n[d] + sc.tok_ple[s + d]) * inv_sqrt_2;
                }
            }
        }

        for l_idx in 0..self.layers.len() {
            let layer = &self.layers[l_idx];
            let q_dim = layer.q_dim;
            let kv_dim = layer.kv_dim;
            let hd = layer.head_dim;
            let inter = layer.inter;

            rms_norm_into(&sc.hidden, &layer.in_ln, eps, &mut sc.xn);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn, hblk);
            }

            let rope = if layer.is_full {
                &self.rope_full
            } else {
                &self.rope_sliding
            };
            let sw = if layer.is_full {
                None
            } else {
                Some(self.cfg.sliding_window)
            };

            match &layer.attn_proj {
                AttnProj::QOnly(qp) => {
                    run_sharded_proj::<TRACE>(
                        qp,
                        &sc.xn,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[..q_dim],
                        npu_ns,
                    )?;
                    rms_norm_heads_inplace(&mut sc.qkv_buf[..q_dim], &layer.q_norm, eps);
                    rope.apply_inplace(&mut sc.qkv_buf[..q_dim], pos);
                    let kv = &self.kv_caches[&layer.kv_source];
                    kv.attend_into(
                        &sc.qkv_buf[..q_dim],
                        pos + 1,
                        self.cfg.num_attention_heads,
                        1.0,
                        sw,
                        &mut sc.scores_buf,
                        &mut sc.attn_buf[..q_dim],
                        kv_compact,
                    );
                }
                AttnProj::FusedQk(qkp) => {
                    run_sharded_proj::<TRACE>(
                        qkp,
                        &sc.xn,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[..q_dim + kv_dim],
                        npu_ns,
                    )?;
                    let (q_part, rest) = sc.qkv_buf.split_at_mut(q_dim);
                    let (k_part, v_part) = rest.split_at_mut(kv_dim);
                    v_part[..kv_dim].copy_from_slice(&k_part[..kv_dim]);
                    rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                    rms_norm_heads_inplace(k_part, layer.k_norm.as_ref().unwrap(), eps);
                    rope.apply_inplace(q_part, pos);
                    rope.apply_inplace(k_part, pos);
                    v_norm_heads_inplace(&mut v_part[..kv_dim], hd, eps);
                    let kv = self.kv_caches.get_mut(&l_idx).expect("kv cache");
                    kv.write_pos(pos, k_part, &v_part[..kv_dim]);
                    kv.attend_into(
                        q_part,
                        pos + 1,
                        self.cfg.num_attention_heads,
                        1.0,
                        sw,
                        &mut sc.scores_buf,
                        &mut sc.attn_buf[..q_dim],
                        kv_compact,
                    );
                }
                AttnProj::FusedQkv(qkvp) => {
                    run_sharded_proj::<TRACE>(
                        qkvp,
                        &sc.xn,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[..q_dim + 2 * kv_dim],
                        npu_ns,
                    )?;
                    let (q_part, rest) = sc.qkv_buf.split_at_mut(q_dim);
                    let (k_part, v_part) = rest.split_at_mut(kv_dim);
                    rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                    rms_norm_heads_inplace(k_part, layer.k_norm.as_ref().unwrap(), eps);
                    rope.apply_inplace(q_part, pos);
                    rope.apply_inplace(k_part, pos);
                    v_norm_heads_inplace(&mut v_part[..kv_dim], hd, eps);
                    let kv = self.kv_caches.get_mut(&l_idx).expect("kv cache");
                    kv.write_pos(pos, k_part, &v_part[..kv_dim]);
                    kv.attend_into(
                        q_part,
                        pos + 1,
                        self.cfg.num_attention_heads,
                        1.0,
                        sw,
                        &mut sc.scores_buf,
                        &mut sc.attn_buf[..q_dim],
                        kv_compact,
                    );
                }
                AttnProj::SeparateQk { q, k } => {
                    run_sharded_proj::<TRACE>(
                        q,
                        &sc.xn,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[..q_dim],
                        npu_ns,
                    )?;
                    run_sharded_proj::<TRACE>(
                        k,
                        &sc.xn,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[q_dim..q_dim + kv_dim],
                        npu_ns,
                    )?;
                    let (q_part, rest) = sc.qkv_buf.split_at_mut(q_dim);
                    let (k_part, v_part) = rest.split_at_mut(kv_dim);
                    v_part[..kv_dim].copy_from_slice(&k_part[..kv_dim]);
                    rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                    rms_norm_heads_inplace(k_part, layer.k_norm.as_ref().unwrap(), eps);
                    rope.apply_inplace(q_part, pos);
                    rope.apply_inplace(k_part, pos);
                    v_norm_heads_inplace(&mut v_part[..kv_dim], hd, eps);
                    let kv = self.kv_caches.get_mut(&l_idx).expect("kv cache");
                    kv.write_pos(pos, k_part, &v_part[..kv_dim]);
                    kv.attend_into(
                        q_part,
                        pos + 1,
                        self.cfg.num_attention_heads,
                        1.0,
                        sw,
                        &mut sc.scores_buf,
                        &mut sc.attn_buf[..q_dim],
                        kv_compact,
                    );
                }
                AttnProj::SeparateQkv { q, k, v } => {
                    run_sharded_proj::<TRACE>(
                        q,
                        &sc.xn,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[..q_dim],
                        npu_ns,
                    )?;
                    run_sharded_proj::<TRACE>(
                        k,
                        &sc.xn,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[q_dim..q_dim + kv_dim],
                        npu_ns,
                    )?;
                    run_sharded_proj::<TRACE>(
                        v,
                        &sc.xn,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[q_dim + kv_dim..q_dim + 2 * kv_dim],
                        npu_ns,
                    )?;
                    let (q_part, rest) = sc.qkv_buf.split_at_mut(q_dim);
                    let (k_part, v_part) = rest.split_at_mut(kv_dim);
                    rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                    rms_norm_heads_inplace(k_part, layer.k_norm.as_ref().unwrap(), eps);
                    rope.apply_inplace(q_part, pos);
                    rope.apply_inplace(k_part, pos);
                    v_norm_heads_inplace(&mut v_part[..kv_dim], hd, eps);
                    let kv = self.kv_caches.get_mut(&l_idx).expect("kv cache");
                    kv.write_pos(pos, k_part, &v_part[..kv_dim]);
                    kv.attend_into(
                        q_part,
                        pos + 1,
                        self.cfg.num_attention_heads,
                        1.0,
                        sw,
                        &mut sc.scores_buf,
                        &mut sc.attn_buf[..q_dim],
                        kv_compact,
                    );
                }
            }
            let _ = (layer.is_shared, layer.k_eq_v);

            apply_prep_inplace(
                &mut sc.attn_buf[..q_dim],
                hblk,
                layer.o_smooth_inv.as_deref(),
            );
            run_sharded_proj::<TRACE>(
                &layer.o_proj,
                &sc.attn_buf[..q_dim],
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.o_buf,
                npu_ns,
            )?;
            rms_norm_add_into(&sc.o_buf, &layer.post_attn_ln, eps, &mut sc.hidden);

            rms_norm_into(&sc.hidden, &layer.pre_ff_ln, eps, &mut sc.xn);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn, hblk);
            }
            match &layer.gate_up {
                MlpGateUp::Fused(gu) => {
                    run_sharded_proj::<TRACE>(
                        gu,
                        &sc.xn,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.gu_buf[..2 * inter],
                        npu_ns,
                    )?;
                }
                MlpGateUp::Separate { gate, up } => {
                    run_sharded_proj::<TRACE>(
                        gate,
                        &sc.xn,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.gu_buf[..inter],
                        npu_ns,
                    )?;
                    run_sharded_proj::<TRACE>(
                        up,
                        &sc.xn,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.gu_buf[inter..2 * inter],
                        npu_ns,
                    )?;
                }
            }
            crate::host_simd::gelu_mul_into(
                &sc.gu_buf[..inter],
                &sc.gu_buf[inter..2 * inter],
                &mut sc.act_buf[..inter],
            );
            apply_prep_inplace(
                &mut sc.act_buf[..inter],
                hblk,
                layer.down_smooth_inv.as_deref(),
            );
            run_sharded_proj::<TRACE>(
                &layer.down_proj,
                &sc.act_buf[..inter],
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.down_buf,
                npu_ns,
            )?;
            rms_norm_add_into(&sc.down_buf, &layer.post_ff_ln, eps, &mut sc.hidden);

            if has_ple {
                let input = ple_input(
                    &sc.hidden,
                    &mut sc.xn,
                    h,
                    hblk,
                    layer.ple_gate_smooth_inv.as_deref(),
                );
                run_sharded_proj::<TRACE>(
                    layer.ple_gate.as_ref().expect("ple_gate"),
                    input,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut sc.pg_buf[..ple_dim],
                    npu_ns,
                )?;
                let ple_slice = &sc.tok_ple[l_idx * ple_dim..(l_idx + 1) * ple_dim];
                crate::host_simd::gelu_mul_inplace(&mut sc.pg_buf[..ple_dim], ple_slice);
                apply_prep_inplace(
                    &mut sc.pg_buf[..ple_dim],
                    hblk,
                    layer.ple_proj_smooth_inv.as_deref(),
                );
                run_sharded_proj::<TRACE>(
                    layer.ple_proj.as_ref().expect("ple_proj"),
                    &sc.pg_buf[..ple_dim],
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut sc.pp_buf,
                    npu_ns,
                )?;
                rms_norm_add_into(
                    &sc.pp_buf,
                    layer.post_ple_ln.as_ref().expect("post_ple_ln"),
                    eps,
                    &mut sc.hidden,
                );
            }

            let ls = layer.layer_scalar;
            crate::host_simd::scale_inplace(&mut sc.hidden, ls);
        }

        rms_norm_into(&sc.hidden, &self.final_norm, eps, &mut sc.xn);
        if hblk > 1 {
            fwht_blocks_inplace(&mut sc.xn, hblk);
        }
        Ok(())
    }

    /// Run an autoregressive decode step at position `pos`, returning full softcapped logits when requested.
    /// Use [`Self::step_token_with_phase`] to label prompt processing or evaluation in the trace.
    #[inline]
    pub fn step_token(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        npu_ns: &mut u64,
    ) -> Result<Option<Vec<f32>>> {
        self.step_token_with_phase(token_id, pos, compute_logits, npu_ns, DispatchPhase::Decode)
    }

    /// Run a token step with an explicit trace phase. When `compute_logits` is false, skip the
    /// LM head and return `None`.
    pub fn step_token_with_phase(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        npu_ns: &mut u64,
        phase: DispatchPhase,
    ) -> Result<Option<Vec<f32>>> {
        if let Some(io) = self.io.as_mut().filter(|io| io.dispatch_trace_enabled()) {
            io.set_dispatch_context(phase, pos);
            self.step_token_impl::<true>(token_id, pos, compute_logits, npu_ns)
        } else {
            self.step_token_impl::<false>(token_id, pos, compute_logits, npu_ns)
        }
    }

    fn step_token_impl<const TRACE: bool>(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        npu_ns: &mut u64,
    ) -> Result<Option<Vec<f32>>> {
        self.forward_to_final_xn::<TRACE>(token_id, pos, npu_ns, false)?;
        if !compute_logits {
            return Ok(None);
        }
        self.compute_logits::<TRACE>(npu_ns)?;
        Ok(Some(self.scratch.logits.clone()))
    }

    fn compute_logits<const TRACE: bool>(&mut self, npu_ns: &mut u64) -> Result<()> {
        run_sharded_proj::<TRACE>(
            &self.lm_head,
            &self.scratch.xn,
            &self.opts.backend,
            self.dev.as_ref(),
            self.io.as_mut(),
            self.opts.timeout_ms,
            &mut self.scratch.logits,
            npu_ns,
        )?;
        softcap_inplace(&mut self.scratch.logits, self.cfg.final_logit_softcapping);
        Ok(())
    }

    fn batched_prefill_chunk_size(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| {
                let mut m = layer.o_proj.max_prefill_rows();
                m = m.max(layer.down_proj.max_prefill_rows());
                match &layer.attn_proj {
                    AttnProj::QOnly(p) | AttnProj::FusedQk(p) | AttnProj::FusedQkv(p) => {
                        m = m.max(p.max_prefill_rows());
                    }
                    AttnProj::SeparateQk { q, k } => {
                        m = m.max(q.max_prefill_rows()).max(k.max_prefill_rows());
                    }
                    AttnProj::SeparateQkv { q, k, v } => {
                        m = m
                            .max(q.max_prefill_rows())
                            .max(k.max_prefill_rows())
                            .max(v.max_prefill_rows());
                    }
                }
                match &layer.gate_up {
                    MlpGateUp::Fused(gu) => m = m.max(gu.max_prefill_rows()),
                    MlpGateUp::Separate { gate, up } => {
                        m = m.max(gate.max_prefill_rows()).max(up.max_prefill_rows());
                    }
                }
                m
            })
            .max()
            .unwrap_or(1)
    }

    /// Layer-major batched causal prefill over `prompt_ids` (`0..prompt_ids.len()`), populating
    /// every layer's KV cache and writing the last token's normalized+rotated final hidden state
    /// into `self.scratch.xn`. When `collect_all_xn` is true, returns one final `xn` per prompt token.
    fn forward_prompt_batched<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        collect_all_xn: bool,
        npu_ns: &mut u64,
    ) -> Result<Vec<Vec<f32>>> {
        let chunk_cap = self.batched_prefill_chunk_size().max(1);
        if self.opts.prefill_overlap && prompt_ids.len() > chunk_cap {
            self.forward_prompt_batched_overlap::<TRACE>(
                prompt_ids,
                collect_all_xn,
                npu_ns,
                chunk_cap,
            )
        } else {
            self.forward_prompt_batched_chunked::<TRACE>(
                prompt_ids,
                collect_all_xn,
                npu_ns,
                chunk_cap,
            )
        }
    }

    /// Sequential batched prefill over chunks of at most `chunk_cap` prompt tokens.
    fn forward_prompt_batched_chunked<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        collect_all_xn: bool,
        npu_ns: &mut u64,
        chunk_cap: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if prompt_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty prompt_ids".into()));
        }
        if prompt_ids.len() > self.opts.max_seq_len {
            return Err(ExtRuntimeError::Validation(format!(
                "prompt length {} exceeds max_seq_len {}",
                prompt_ids.len(),
                self.opts.max_seq_len
            )));
        }
        for &tid in prompt_ids {
            if (tid as usize) >= self.cfg.vocab_size {
                return Err(ExtRuntimeError::Validation(format!(
                    "token_id {tid} >= vocab_size {}",
                    self.cfg.vocab_size
                )));
            }
        }
        let chunk_cap = chunk_cap.max(1);
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let emb_scale = (h as f32).sqrt();
        let has_ple = self.cfg.has_ple();
        let ple_dim = self.cfg.hidden_size_per_layer_input;
        let n_l = self.cfg.num_hidden_layers;
        let total_ple = n_l * ple_dim;

        let mut all_xns = if collect_all_xn {
            Vec::with_capacity(prompt_ids.len())
        } else {
            Vec::new()
        };

        let mut chunk_start = 0usize;
        while chunk_start < prompt_ids.len() {
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(chunk_start);
            }
            let chunk_end = (chunk_start + chunk_cap).min(prompt_ids.len());
            let chunk_ids = &prompt_ids[chunk_start..chunk_end];
            let c = chunk_ids.len();

            let mut h_rows = vec![0.0f32; c * h];
            let mut xn_rows = vec![0.0f32; c * h];
            for (r, &tid) in chunk_ids.iter().enumerate() {
                self.embed_tokens.decode_row_scaled(
                    tid as usize,
                    emb_scale,
                    &mut h_rows[r * h..(r + 1) * h],
                );
            }

            let mut tok_ple_rows = if has_ple {
                let ple_scale = (ple_dim as f32).sqrt();
                let inv_sqrt_h = 1.0 / emb_scale;
                let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;
                let ple = self.embed_ple.as_ref().expect("embed_ple");
                let mut tple = vec![0.0f32; c * total_ple];
                for (r, &tid) in chunk_ids.iter().enumerate() {
                    let first_row = ((tid as usize) % self.cfg.ple_vocab_size()) * n_l;
                    let dst_tok = &mut tple[r * total_ple..(r + 1) * total_ple];
                    for (layer, dst) in dst_tok.chunks_exact_mut(ple_dim).enumerate() {
                        ple.decode_row_scaled(first_row + layer, ple_scale, dst);
                    }
                }
                let input = ple_input(
                    &h_rows,
                    &mut xn_rows,
                    h,
                    hblk,
                    self.ple_model_proj_smooth_inv.as_deref(),
                );
                let mut ctx_all_rows = vec![0.0f32; c * total_ple];
                run_sharded_proj_batched::<TRACE>(
                    self.ple_model_proj.as_ref().expect("ple_model_proj"),
                    c,
                    input,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut ctx_all_rows,
                    npu_ns,
                )?;
                let pnorm = self.ple_proj_norm.as_ref().expect("ple_proj_norm");
                let mut tmp_s = vec![0.0f32; ple_dim];
                let mut tmp_n = vec![0.0f32; ple_dim];
                for r in 0..c {
                    let row_base = r * total_ple;
                    for l in 0..n_l {
                        let s = row_base + l * ple_dim;
                        for d in 0..ple_dim {
                            tmp_s[d] = ctx_all_rows[s + d] * inv_sqrt_h;
                        }
                        rms_norm_into(&tmp_s, pnorm, eps, &mut tmp_n);
                        for d in 0..ple_dim {
                            tple[s + d] = (tmp_n[d] + tple[s + d]) * inv_sqrt_2;
                        }
                    }
                }
                tple
            } else {
                Vec::new()
            };

            let mut o_rows = vec![0.0f32; c * h];
            let mut down_rows = vec![0.0f32; c * h];
            let mut pg_rows = if has_ple {
                vec![0.0f32; c * ple_dim]
            } else {
                Vec::new()
            };
            let mut pp_rows = if has_ple {
                vec![0.0f32; c * h]
            } else {
                Vec::new()
            };

            for l_idx in 0..self.layers.len() {
                let layer = &self.layers[l_idx];
                let q_dim = layer.q_dim;
                let kv_dim = layer.kv_dim;
                let hd = layer.head_dim;
                let inter = layer.inter;
                let rope = if layer.is_full {
                    &self.rope_full
                } else {
                    &self.rope_sliding
                };
                let sw = if layer.is_full {
                    None
                } else {
                    Some(self.cfg.sliding_window)
                };

                for r in 0..c {
                    let xn_r = &mut xn_rows[r * h..(r + 1) * h];
                    rms_norm_into(&h_rows[r * h..(r + 1) * h], &layer.in_ln, eps, xn_r);
                    if hblk > 1 {
                        fwht_blocks_inplace(xn_r, hblk);
                    }
                }

                let mut attn_rows = vec![0.0f32; c * q_dim];
                match &layer.attn_proj {
                    AttnProj::QOnly(qp) => {
                        let mut q_rows = vec![0.0f32; c * q_dim];
                        run_sharded_proj_batched::<TRACE>(
                            qp,
                            c,
                            &xn_rows,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut q_rows,
                            npu_ns,
                        )?;
                        let kv = &self.kv_caches[&layer.kv_source];
                        for r in 0..c {
                            let pos = chunk_start + r;
                            let q_part = &mut q_rows[r * q_dim..(r + 1) * q_dim];
                            rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                            rope.apply_inplace(q_part, pos);
                        }
                        kv.attend_batch_into(
                            chunk_start,
                            c,
                            &q_rows,
                            q_dim,
                            self.cfg.num_attention_heads,
                            1.0,
                            sw,
                            &mut attn_rows,
                        );
                    }
                    AttnProj::FusedQk(qkp) => {
                        let stride = q_dim + kv_dim;
                        let mut qk_rows = vec![0.0f32; c * stride];
                        run_sharded_proj_batched::<TRACE>(
                            qkp,
                            c,
                            &xn_rows,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut qk_rows,
                            npu_ns,
                        )?;
                        let kv = self.kv_caches.get_mut(&l_idx).expect("kv cache");
                        let mut v_part = vec![0.0f32; kv_dim];
                        for r in 0..c {
                            let pos = chunk_start + r;
                            let (q_part, k_part) =
                                qk_rows[r * stride..(r + 1) * stride].split_at_mut(q_dim);
                            v_part.copy_from_slice(k_part);
                            rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                            rms_norm_heads_inplace(k_part, layer.k_norm.as_ref().unwrap(), eps);
                            rope.apply_inplace(q_part, pos);
                            rope.apply_inplace(k_part, pos);
                            v_norm_heads_inplace(&mut v_part, hd, eps);
                            kv.write_pos(pos, k_part, &v_part);
                        }
                        kv.attend_batch_into(
                            chunk_start,
                            c,
                            &qk_rows,
                            stride,
                            self.cfg.num_attention_heads,
                            1.0,
                            sw,
                            &mut attn_rows,
                        );
                    }
                    AttnProj::FusedQkv(qkvp) => {
                        let stride = q_dim + 2 * kv_dim;
                        let mut qkv_rows = vec![0.0f32; c * stride];
                        run_sharded_proj_batched::<TRACE>(
                            qkvp,
                            c,
                            &xn_rows,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut qkv_rows,
                            npu_ns,
                        )?;
                        let kv = self.kv_caches.get_mut(&l_idx).expect("kv cache");
                        for r in 0..c {
                            let pos = chunk_start + r;
                            let (q_part, rest) =
                                qkv_rows[r * stride..(r + 1) * stride].split_at_mut(q_dim);
                            let (k_part, v_part) = rest.split_at_mut(kv_dim);
                            rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                            rms_norm_heads_inplace(k_part, layer.k_norm.as_ref().unwrap(), eps);
                            rope.apply_inplace(q_part, pos);
                            rope.apply_inplace(k_part, pos);
                            v_norm_heads_inplace(v_part, hd, eps);
                            kv.write_pos(pos, k_part, v_part);
                        }
                        kv.attend_batch_into(
                            chunk_start,
                            c,
                            &qkv_rows,
                            stride,
                            self.cfg.num_attention_heads,
                            1.0,
                            sw,
                            &mut attn_rows,
                        );
                    }
                    AttnProj::SeparateQk { q, k } => {
                        let mut q_rows = vec![0.0f32; c * q_dim];
                        let mut k_rows = vec![0.0f32; c * kv_dim];
                        run_sharded_proj_batched::<TRACE>(
                            q,
                            c,
                            &xn_rows,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut q_rows,
                            npu_ns,
                        )?;
                        run_sharded_proj_batched::<TRACE>(
                            k,
                            c,
                            &xn_rows,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut k_rows,
                            npu_ns,
                        )?;
                        let kv = self.kv_caches.get_mut(&l_idx).expect("kv cache");
                        let mut v_part = vec![0.0f32; kv_dim];
                        for r in 0..c {
                            let pos = chunk_start + r;
                            let q_part = &mut q_rows[r * q_dim..(r + 1) * q_dim];
                            let k_part = &mut k_rows[r * kv_dim..(r + 1) * kv_dim];
                            v_part.copy_from_slice(k_part);
                            rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                            rms_norm_heads_inplace(k_part, layer.k_norm.as_ref().unwrap(), eps);
                            rope.apply_inplace(q_part, pos);
                            rope.apply_inplace(k_part, pos);
                            v_norm_heads_inplace(&mut v_part, hd, eps);
                            kv.write_pos(pos, k_part, &v_part);
                        }
                        kv.attend_batch_into(
                            chunk_start,
                            c,
                            &q_rows,
                            q_dim,
                            self.cfg.num_attention_heads,
                            1.0,
                            sw,
                            &mut attn_rows,
                        );
                    }
                    AttnProj::SeparateQkv { q, k, v } => {
                        let mut q_rows = vec![0.0f32; c * q_dim];
                        let mut k_rows = vec![0.0f32; c * kv_dim];
                        let mut v_rows = vec![0.0f32; c * kv_dim];
                        run_sharded_proj_batched::<TRACE>(
                            q,
                            c,
                            &xn_rows,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut q_rows,
                            npu_ns,
                        )?;
                        run_sharded_proj_batched::<TRACE>(
                            k,
                            c,
                            &xn_rows,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut k_rows,
                            npu_ns,
                        )?;
                        run_sharded_proj_batched::<TRACE>(
                            v,
                            c,
                            &xn_rows,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut v_rows,
                            npu_ns,
                        )?;
                        let kv = self.kv_caches.get_mut(&l_idx).expect("kv cache");
                        for r in 0..c {
                            let pos = chunk_start + r;
                            let q_part = &mut q_rows[r * q_dim..(r + 1) * q_dim];
                            let k_part = &mut k_rows[r * kv_dim..(r + 1) * kv_dim];
                            let v_part = &mut v_rows[r * kv_dim..(r + 1) * kv_dim];
                            rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                            rms_norm_heads_inplace(k_part, layer.k_norm.as_ref().unwrap(), eps);
                            rope.apply_inplace(q_part, pos);
                            rope.apply_inplace(k_part, pos);
                            v_norm_heads_inplace(v_part, hd, eps);
                            kv.write_pos(pos, k_part, v_part);
                        }
                        kv.attend_batch_into(
                            chunk_start,
                            c,
                            &q_rows,
                            q_dim,
                            self.cfg.num_attention_heads,
                            1.0,
                            sw,
                            &mut attn_rows,
                        );
                    }
                }

                for r in 0..c {
                    apply_prep_inplace(
                        &mut attn_rows[r * q_dim..(r + 1) * q_dim],
                        hblk,
                        layer.o_smooth_inv.as_deref(),
                    );
                }
                run_sharded_proj_batched::<TRACE>(
                    &layer.o_proj,
                    c,
                    &attn_rows,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut o_rows,
                    npu_ns,
                )?;
                for r in 0..c {
                    rms_norm_add_into(
                        &o_rows[r * h..(r + 1) * h],
                        &layer.post_attn_ln,
                        eps,
                        &mut h_rows[r * h..(r + 1) * h],
                    );
                    let xn_r = &mut xn_rows[r * h..(r + 1) * h];
                    rms_norm_into(&h_rows[r * h..(r + 1) * h], &layer.pre_ff_ln, eps, xn_r);
                    if hblk > 1 {
                        fwht_blocks_inplace(xn_r, hblk);
                    }
                }

                let mut act_rows = vec![0.0f32; c * inter];
                match &layer.gate_up {
                    MlpGateUp::Fused(gu) => {
                        let mut gu_rows = vec![0.0f32; c * 2 * inter];
                        run_sharded_proj_batched::<TRACE>(
                            gu,
                            c,
                            &xn_rows,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut gu_rows,
                            npu_ns,
                        )?;
                        let n_threads = crate::host_simd::host_thread_cap().min(c);
                        if c >= 16 && c.saturating_mul(inter) >= 65_536 && n_threads > 1 {
                            let rows_per = c.div_ceil(n_threads);
                            let mut chunk_lens = Vec::with_capacity(n_threads);
                            let mut r_starts = Vec::with_capacity(n_threads);
                            let mut r = 0usize;
                            while r < c {
                                let take = rows_per.min(c - r);
                                r_starts.push(r);
                                chunk_lens.push(take * inter);
                                r += take;
                            }
                            crate::host_simd::parallel_for_chunks_mut(
                                &mut act_rows,
                                &chunk_lens,
                                n_threads,
                                |ci, act_c| {
                                    let r0 = r_starts[ci];
                                    let count = act_c.len() / inter;
                                    let gu_c = &gu_rows[r0 * 2 * inter..(r0 + count) * 2 * inter];
                                    for (gu_r, act_r) in gu_c
                                        .chunks_exact(2 * inter)
                                        .zip(act_c.chunks_exact_mut(inter))
                                    {
                                        crate::host_simd::gelu_mul_into(
                                            &gu_r[..inter],
                                            &gu_r[inter..2 * inter],
                                            act_r,
                                        );
                                    }
                                },
                            );
                        } else {
                            for r in 0..c {
                                let gu_r = &gu_rows[r * 2 * inter..(r + 1) * 2 * inter];
                                let act_r = &mut act_rows[r * inter..(r + 1) * inter];
                                crate::host_simd::gelu_mul_into(
                                    &gu_r[..inter],
                                    &gu_r[inter..2 * inter],
                                    act_r,
                                );
                            }
                        }
                    }
                    MlpGateUp::Separate { gate, up } => {
                        let mut g_rows = vec![0.0f32; c * inter];
                        let mut u_rows = vec![0.0f32; c * inter];
                        run_sharded_proj_batched::<TRACE>(
                            gate,
                            c,
                            &xn_rows,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut g_rows,
                            npu_ns,
                        )?;
                        run_sharded_proj_batched::<TRACE>(
                            up,
                            c,
                            &xn_rows,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut u_rows,
                            npu_ns,
                        )?;
                        let n_threads = crate::host_simd::host_thread_cap().min(c);
                        if c >= 16 && c.saturating_mul(inter) >= 65_536 && n_threads > 1 {
                            let rows_per = c.div_ceil(n_threads);
                            let mut chunk_lens = Vec::with_capacity(n_threads);
                            let mut r_starts = Vec::with_capacity(n_threads);
                            let mut r = 0usize;
                            while r < c {
                                let take = rows_per.min(c - r);
                                r_starts.push(r);
                                chunk_lens.push(take * inter);
                                r += take;
                            }
                            crate::host_simd::parallel_for_chunks_mut(
                                &mut act_rows,
                                &chunk_lens,
                                n_threads,
                                |ci, act_c| {
                                    let off = r_starts[ci] * inter;
                                    let len = act_c.len();
                                    crate::host_simd::gelu_mul_into(
                                        &g_rows[off..off + len],
                                        &u_rows[off..off + len],
                                        act_c,
                                    );
                                },
                            );
                        } else {
                            crate::host_simd::gelu_mul_into(&g_rows, &u_rows, &mut act_rows);
                        }
                    }
                }
                for r in 0..c {
                    apply_prep_inplace(
                        &mut act_rows[r * inter..(r + 1) * inter],
                        hblk,
                        layer.down_smooth_inv.as_deref(),
                    );
                }
                run_sharded_proj_batched::<TRACE>(
                    &layer.down_proj,
                    c,
                    &act_rows,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut down_rows,
                    npu_ns,
                )?;
                for r in 0..c {
                    rms_norm_add_into(
                        &down_rows[r * h..(r + 1) * h],
                        &layer.post_ff_ln,
                        eps,
                        &mut h_rows[r * h..(r + 1) * h],
                    );
                }

                if has_ple {
                    let input = ple_input(
                        &h_rows,
                        &mut xn_rows,
                        h,
                        hblk,
                        layer.ple_gate_smooth_inv.as_deref(),
                    );
                    run_sharded_proj_batched::<TRACE>(
                        layer.ple_gate.as_ref().expect("ple_gate"),
                        c,
                        input,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut pg_rows,
                        npu_ns,
                    )?;
                    for r in 0..c {
                        let pg_r = &mut pg_rows[r * ple_dim..(r + 1) * ple_dim];
                        let ple_slice = &tok_ple_rows[r * total_ple + l_idx * ple_dim
                            ..r * total_ple + (l_idx + 1) * ple_dim];
                        crate::host_simd::gelu_mul_inplace(pg_r, ple_slice);
                        apply_prep_inplace(pg_r, hblk, layer.ple_proj_smooth_inv.as_deref());
                    }
                    run_sharded_proj_batched::<TRACE>(
                        layer.ple_proj.as_ref().expect("ple_proj"),
                        c,
                        &pg_rows,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut pp_rows,
                        npu_ns,
                    )?;
                    let post_ple_ln = layer.post_ple_ln.as_ref().expect("post_ple_ln");
                    for r in 0..c {
                        rms_norm_add_into(
                            &pp_rows[r * h..(r + 1) * h],
                            post_ple_ln,
                            eps,
                            &mut h_rows[r * h..(r + 1) * h],
                        );
                    }
                }

                let ls = layer.layer_scalar;
                crate::host_simd::scale_inplace(&mut h_rows, ls);
            }

            let _ = &mut tok_ple_rows;
            if collect_all_xn {
                for r in 0..c {
                    rms_norm_into(
                        &h_rows[r * h..(r + 1) * h],
                        &self.final_norm,
                        eps,
                        &mut self.scratch.xn,
                    );
                    if hblk > 1 {
                        fwht_blocks_inplace(&mut self.scratch.xn, hblk);
                    }
                    all_xns.push(self.scratch.xn.clone());
                }
            } else if chunk_end == prompt_ids.len() {
                let last = c - 1;
                rms_norm_into(
                    &h_rows[last * h..(last + 1) * h],
                    &self.final_norm,
                    eps,
                    &mut self.scratch.xn,
                );
                if hblk > 1 {
                    fwht_blocks_inplace(&mut self.scratch.xn, hblk);
                }
            }
            chunk_start = chunk_end;
        }
        Ok(all_xns)
    }

    /// Batched prefill with two prompt chunks in flight (`PackLlmOptions::prefill_overlap`).
    ///
    /// Same per-chunk operations as [`Self::forward_prompt_batched`], reordered by
    /// [`run_prefill_pair`] so one chunk's host phase runs while the other chunk's projection
    /// executes on the NPU. Results are bit-identical to the sequential path.
    fn forward_prompt_batched_overlap<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        collect_all_xn: bool,
        npu_ns: &mut u64,
        chunk_cap: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if prompt_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty prompt_ids".into()));
        }
        if prompt_ids.len() > self.opts.max_seq_len {
            return Err(ExtRuntimeError::Validation(format!(
                "prompt length {} exceeds max_seq_len {}",
                prompt_ids.len(),
                self.opts.max_seq_len
            )));
        }
        if let Some(&tid) = prompt_ids
            .iter()
            .find(|&&t| (t as usize) >= self.cfg.vocab_size)
        {
            return Err(ExtRuntimeError::Validation(format!(
                "token_id {tid} >= vocab_size {}",
                self.cfg.vocab_size
            )));
        }
        let bounds = prefill_chunk_bounds(prompt_ids.len(), chunk_cap);
        let has_ple = self.cfg.has_ple();
        let per_layer = GEMMA4_PREFILL_NPU_PHASES + if has_ple { 2 } else { 0 };
        let n_npu = usize::from(has_ple) + per_layer * self.layers.len();
        let mut all_xns = if collect_all_xn {
            Vec::with_capacity(prompt_ids.len())
        } else {
            Vec::new()
        };

        let Self {
            cfg,
            opts,
            dev,
            io,
            embed_tokens,
            embed_ple,
            ple_proj_norm,
            ple_model_proj,
            ple_model_proj_smooth_inv,
            hadamard_blk,
            layers,
            final_norm,
            rope_sliding,
            rope_full,
            kv_caches,
            scratch,
            slot_dma,
            slot_note,
            ..
        } = self;
        let plan = Gemma4PrefillPlan {
            layers,
            ple_model_proj: if has_ple {
                Some(ple_model_proj.as_ref().expect("ple_model_proj"))
            } else {
                None
            },
            per_layer,
        };
        let pair_blocker = |a_rows: usize, b_rows: usize| -> Option<String> {
            (0..n_npu).find_map(|k| {
                plan.jobs(k).iter().find_map(|j| {
                    if !j.proj.has_second_slot_for(b_rows) {
                        Some(format!(
                            "{} has no second-slot copy for {b_rows} rows",
                            j.proj.label()
                        ))
                    } else if !j.proj.stages_rows(a_rows) {
                        Some(format!("{} runs {a_rows} rows unstaged", j.proj.label()))
                    } else {
                        None
                    }
                })
            })
        };
        let requested = opts.prefill_slots >= 2;
        let setup_blocker: Option<&'static str> = if !requested {
            None
        } else if matches!(opts.backend, PackBackend::CpuSim) || dev.is_none() {
            Some("the CPU simulator has no I/O arena")
        } else if !io.as_ref().is_some_and(|io| io.slot1_phys().is_some()) {
            Some("the arena has no second slot (shared I/O off or no projection took a copy)")
        } else {
            None
        };
        let pair_two: Vec<bool> = if requested && setup_blocker.is_none() {
            bounds
                .chunks(2)
                .map(|pair| {
                    pair.len() == 2
                        && pair_blocker(pair[0].1 - pair[0].0, pair[1].1 - pair[1].0).is_none()
                })
                .collect()
        } else {
            Vec::new()
        };
        let any_two = pair_two.iter().any(|&t| t);
        if any_two
            && slot_dma.is_none()
            && let Some(arena) = io.as_ref()
        {
            *slot_dma = SlotDma::new(arena);
        }
        if TRACE
            && any_two
            && let (Some(dma), Some(arena)) = (slot_dma.as_mut(), io.as_ref())
        {
            dma.follow_trace(arena);
        }
        let already_noted = matches!(setup_blocker, Some(b) if slot_note.as_deref() == Some(b));
        if requested && !already_noted {
            let note: Option<String> = match setup_blocker {
                Some(b) => Some(b.to_string()),
                None => bounds.chunks(2).enumerate().find_map(|(i, pair)| {
                    (!pair_two.get(i).copied().unwrap_or(false) && pair.len() == 2)
                        .then(|| pair_blocker(pair[0].1 - pair[0].0, pair[1].1 - pair[1].0))
                        .flatten()
                }),
            };
            if note.is_some() && note != *slot_note {
                eprintln!(
                    "  [pack-llm] prefill pair on one I/O slot although two were requested: {}",
                    note.as_deref().unwrap_or_default()
                );
            }
            *slot_note = note;
        }
        let defer_outputs = opts.prefill_slot_defer;
        if any_two && opts.verbose {
            eprintln!(
                "  [pack-llm] prefill on two I/O slots ({} chunks, deferred outputs {})",
                bounds.len(),
                if defer_outputs { "on" } else { "off" }
            );
        }
        let two_now = std::cell::Cell::new(false);
        let slot_dma = std::cell::RefCell::new(if any_two { slot_dma.as_mut() } else { None });
        let counters = io.as_ref().map(|io| io.counters());
        let host_ctx = Gemma4PrefillHost {
            cfg,
            counters: counters.as_deref(),
            hblk: *hadamard_blk,
            per_layer,
            embed_tokens,
            embed_ple: embed_ple.as_ref(),
            ple_proj_norm: ple_proj_norm.as_deref(),
            ple_model_proj_smooth_inv: ple_model_proj_smooth_inv.as_deref(),
            layers,
            final_norm,
            rope_sliding,
            rope_full,
            prompt_len: prompt_ids.len(),
            collect_all_xn,
        };
        let mut npu = PrefillNpu::<TRACE> {
            backend: &opts.backend,
            dev: dev.as_ref(),
            io: io.as_mut(),
            timeout_ms: opts.timeout_ms,
            npu_ns,
        };
        let has_device = npu.has_device();
        let lag = opts
            .prefill_overlap_lag
            .unwrap_or(GEMMA4_DEFAULT_PREFILL_OVERLAP_LAG);
        let mut host = |st: &mut Gemma4PrefillChunk, k: usize| {
            if two_now.get()
                && let Some(dma) = slot_dma.borrow_mut().as_deref_mut()
            {
                let token = st.start;
                prefill_flush::<_, _, TRACE>(st, dma, token)?;
            }
            host_ctx.phase(
                st,
                k,
                &plan,
                prompt_ids,
                kv_caches,
                &mut scratch.xn,
                &mut all_xns,
            )
        };
        let mut stage = |st: &mut Gemma4PrefillChunk, k: usize| {
            let jobs = plan.jobs(k);
            let two = two_now.get();
            prefill_stage_slots(has_device, &jobs, st, two, defer_outputs);
            if !two {
                return Ok(());
            }
            match slot_dma.borrow_mut().as_deref_mut() {
                Some(dma) => {
                    let token = st.start;
                    prefill_upload::<_, _, TRACE>(&jobs, st, dma, token)
                }
                None => Ok(()),
            }
        };
        let mut npu_phase =
            |st: &mut Gemma4PrefillChunk, k: usize, overlap: Option<OverlapFn<'_>>| {
                if TRACE && let Some(io) = npu.io.as_deref_mut() {
                    io.set_dispatch_token(st.start);
                }
                prefill_dispatch(&mut npu, &plan.jobs(k), st, overlap)
            };
        let mut res = Ok(());
        for (i, pair) in bounds.chunks(2).enumerate() {
            let two = pair_two.get(i).copied().unwrap_or(false);
            two_now.set(two);
            let mut a = Gemma4PrefillChunk::new(pair[0]);
            let mut b = pair.get(1).map(|&bounds| {
                let mut b = Gemma4PrefillChunk::new(bounds);
                b.slot = usize::from(two);
                b
            });
            res = run_prefill_pair(
                &mut a,
                b.as_mut(),
                n_npu,
                lag,
                &mut host,
                &mut stage,
                &mut npu_phase,
            );
            if res.is_err() {
                break;
            }
        }
        drop(npu_phase);
        drop(host);
        if let Some(reason) = slot_dma.borrow().as_deref().and_then(SlotDma::failure)
            && let Some(arena) = npu.io.as_deref_mut()
        {
            arena.mark_aborted(format!("second prefill slot: {reason}"));
        }
        res?;
        Ok(all_xns)
    }

    /// Evaluate one logit row per prompt token in sequence order.
    pub fn eval_prompt_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        run_with_dispatch_trace!(self, eval_prompt_logits_impl(prompt_ids))
    }

    fn eval_prompt_logits_impl<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
    ) -> Result<Vec<f32>> {
        let mut logits =
            prompt_logits_buffer(prompt_ids.len(), self.cfg.vocab_size, self.opts.max_seq_len)?;
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Eval, 0);
        }
        let mut npu_ns = 0;
        if prompt_ids.len() > 1 && self.batched_prefill_chunk_size() > 1 {
            let xns = self.forward_prompt_batched::<TRACE>(prompt_ids, true, &mut npu_ns)?;
            let mut pos = 0;
            for xn in xns {
                if TRACE && let Some(io) = &mut self.io {
                    io.set_dispatch_token(pos);
                    pos += 1;
                }
                self.scratch.xn.copy_from_slice(&xn);
                self.compute_logits::<TRACE>(&mut npu_ns)?;
                logits.extend_from_slice(&self.scratch.logits);
            }
        } else {
            for (pos, &id) in prompt_ids.iter().enumerate() {
                if TRACE && let Some(io) = &mut self.io {
                    io.set_dispatch_token(pos);
                }
                self.forward_to_final_xn::<TRACE>(id as usize, pos, &mut npu_ns, false)?;
                self.compute_logits::<TRACE>(&mut npu_ns)?;
                logits.extend_from_slice(&self.scratch.logits);
            }
        }
        Ok(logits)
    }

    /// Prefill `prompt_ids` and compute logits only at the final token position, returning
    /// `(last_logits, prefill_ms, prefill_npu_ms)`.
    pub fn eval_last_logits(&mut self, prompt_ids: &[u32]) -> Result<(Vec<f32>, f64, f64)> {
        run_with_dispatch_trace!(self, eval_last_logits_impl(prompt_ids))
    }

    fn eval_last_logits_impl<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
    ) -> Result<(Vec<f32>, f64, f64)> {
        if prompt_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty prompt_ids".into()));
        }
        if prompt_ids.len() > self.opts.max_seq_len {
            return Err(ExtRuntimeError::Validation(format!(
                "prompt length {} exceeds max_seq_len {}",
                prompt_ids.len(),
                self.opts.max_seq_len
            )));
        }
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Eval, 0);
        }
        let mut npu_ns = 0u64;
        let t0 = Instant::now();
        if prompt_ids.len() > 1 && self.batched_prefill_chunk_size() > 1 {
            self.forward_prompt_batched::<TRACE>(prompt_ids, false, &mut npu_ns)?;
        } else {
            for (pos, &id) in prompt_ids.iter().enumerate() {
                if TRACE && let Some(io) = &mut self.io {
                    io.set_dispatch_token(pos);
                }
                self.forward_to_final_xn::<TRACE>(id as usize, pos, &mut npu_ns, false)?;
            }
        }
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_token(prompt_ids.len() - 1);
        }
        self.compute_logits::<TRACE>(&mut npu_ns)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prefill_npu_ms = npu_ns as f64 / 1e6;
        Ok((self.scratch.logits.clone(), prefill_ms, prefill_npu_ms))
    }

    /// Fast zero-alloc greedy decode step using direct `i8` `lm_head` argmax (monotone under softcap).
    pub fn step_token_argmax(
        &mut self,
        token_id: usize,
        pos: usize,
        npu_ns: &mut u64,
    ) -> Result<u32> {
        run_with_dispatch_trace!(self, step_token_argmax_impl(token_id, pos, npu_ns))
    }

    fn step_token_argmax_impl<const TRACE: bool>(
        &mut self,
        token_id: usize,
        pos: usize,
        npu_ns: &mut u64,
    ) -> Result<u32> {
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Decode, pos);
        }
        self.forward_to_final_xn::<TRACE>(token_id, pos, npu_ns, true)?;
        run_sharded_argmax::<TRACE>(
            &self.lm_head,
            &self.scratch.xn,
            &self.opts.backend,
            self.dev.as_ref(),
            self.io.as_mut(),
            self.opts.timeout_ms,
            &mut self.scratch.logits,
            npu_ns,
        )
    }

    /// Prefill a contiguous bidirectional image soft-token span `[start_pos..start_pos + embeds.len())`
    /// for 12B (`use_bidirectional_attention == "vision"`): writes all span K/V entries into each
    /// layer's cache BEFORE attending over `[0..start_pos + span_len)` so image tokens attend bidirectionally.
    fn prefill_bidirectional_span<const TRACE: bool>(
        &mut self,
        embeds: &[Vec<f32>],
        start_pos: usize,
        npu_ns: &mut u64,
    ) -> Result<()> {
        let span = embeds.len();
        if span == 0 {
            return Ok(());
        }
        if start_pos + span > self.opts.max_seq_len {
            return Err(ExtRuntimeError::Validation(format!(
                "bidirectional span {}..{} exceeds max_seq_len {}",
                start_pos,
                start_pos + span,
                self.opts.max_seq_len
            )));
        }
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let mut h_states: Vec<Vec<f32>> = embeds.to_vec();
        let sc = &mut self.scratch;

        for l_idx in 0..self.layers.len() {
            let layer = &self.layers[l_idx];
            let q_dim = layer.q_dim;
            let kv_dim = layer.kv_dim;
            let hd = layer.head_dim;
            let inter = layer.inter;
            let rope = if layer.is_full {
                &self.rope_full
            } else {
                &self.rope_sliding
            };
            let sw = if layer.is_full {
                None
            } else {
                Some(self.cfg.sliding_window)
            };

            // Pass A: Q/K/V projections for all tokens in the image span + populate KV cache
            let mut qs_span = Vec::with_capacity(span);
            for (i, hs) in h_states.iter().enumerate() {
                if TRACE && let Some(io) = &mut self.io {
                    io.set_dispatch_token(start_pos + i);
                }
                let pos = start_pos + i;
                rms_norm_into(hs, &layer.in_ln, eps, &mut sc.xn);
                if hblk > 1 {
                    fwht_blocks_inplace(&mut sc.xn, hblk);
                }
                match &layer.attn_proj {
                    AttnProj::QOnly(qp) => {
                        run_sharded_proj::<TRACE>(
                            qp,
                            &sc.xn,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.qkv_buf[..q_dim],
                            npu_ns,
                        )?;
                        rms_norm_heads_inplace(&mut sc.qkv_buf[..q_dim], &layer.q_norm, eps);
                        rope.apply_inplace(&mut sc.qkv_buf[..q_dim], pos);
                        qs_span.push(sc.qkv_buf[..q_dim].to_vec());
                    }
                    AttnProj::FusedQk(qkp) => {
                        run_sharded_proj::<TRACE>(
                            qkp,
                            &sc.xn,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.qkv_buf[..q_dim + kv_dim],
                            npu_ns,
                        )?;
                        let (q_s, k_s) = sc.qkv_buf[..q_dim + kv_dim].split_at_mut(q_dim);
                        sc.attn_buf[..kv_dim].copy_from_slice(k_s);
                        rms_norm_heads_inplace(q_s, &layer.q_norm, eps);
                        rms_norm_heads_inplace(k_s, layer.k_norm.as_ref().expect("k_norm"), eps);
                        rope.apply_inplace(q_s, pos);
                        rope.apply_inplace(k_s, pos);
                        v_norm_heads_inplace(&mut sc.attn_buf[..kv_dim], hd, eps);
                        let kv = self.kv_caches.get_mut(&l_idx).expect("kv_cache");
                        kv.write_pos(pos, k_s, &sc.attn_buf[..kv_dim]);
                        qs_span.push(q_s.to_vec());
                    }
                    AttnProj::FusedQkv(qkvp) => {
                        run_sharded_proj::<TRACE>(
                            qkvp,
                            &sc.xn,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.qkv_buf[..q_dim + 2 * kv_dim],
                            npu_ns,
                        )?;
                        let (q_s, kv_s) = sc.qkv_buf[..q_dim + 2 * kv_dim].split_at_mut(q_dim);
                        let (k_s, v_s) = kv_s.split_at_mut(kv_dim);
                        rms_norm_heads_inplace(q_s, &layer.q_norm, eps);
                        rms_norm_heads_inplace(k_s, layer.k_norm.as_ref().expect("k_norm"), eps);
                        rope.apply_inplace(q_s, pos);
                        rope.apply_inplace(k_s, pos);
                        v_norm_heads_inplace(v_s, hd, eps);
                        let kv = self.kv_caches.get_mut(&l_idx).expect("kv_cache");
                        kv.write_pos(pos, k_s, v_s);
                        qs_span.push(q_s.to_vec());
                    }
                    AttnProj::SeparateQk { q, k } => {
                        run_sharded_proj::<TRACE>(
                            q,
                            &sc.xn,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.qkv_buf[..q_dim],
                            npu_ns,
                        )?;
                        run_sharded_proj::<TRACE>(
                            k,
                            &sc.xn,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.qkv_buf[q_dim..q_dim + kv_dim],
                            npu_ns,
                        )?;
                        let (q_s, k_s) = sc.qkv_buf[..q_dim + kv_dim].split_at_mut(q_dim);
                        sc.attn_buf[..kv_dim].copy_from_slice(k_s);
                        rms_norm_heads_inplace(q_s, &layer.q_norm, eps);
                        rms_norm_heads_inplace(k_s, layer.k_norm.as_ref().expect("k_norm"), eps);
                        rope.apply_inplace(q_s, pos);
                        rope.apply_inplace(k_s, pos);
                        v_norm_heads_inplace(&mut sc.attn_buf[..kv_dim], hd, eps);
                        let kv = self.kv_caches.get_mut(&l_idx).expect("kv_cache");
                        kv.write_pos(pos, k_s, &sc.attn_buf[..kv_dim]);
                        qs_span.push(q_s.to_vec());
                    }
                    AttnProj::SeparateQkv { q, k, v } => {
                        run_sharded_proj::<TRACE>(
                            q,
                            &sc.xn,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.qkv_buf[..q_dim],
                            npu_ns,
                        )?;
                        run_sharded_proj::<TRACE>(
                            k,
                            &sc.xn,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.qkv_buf[q_dim..q_dim + kv_dim],
                            npu_ns,
                        )?;
                        run_sharded_proj::<TRACE>(
                            v,
                            &sc.xn,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.qkv_buf[q_dim + kv_dim..q_dim + 2 * kv_dim],
                            npu_ns,
                        )?;
                        let (q_s, kv_s) = sc.qkv_buf[..q_dim + 2 * kv_dim].split_at_mut(q_dim);
                        let (k_s, v_s) = kv_s.split_at_mut(kv_dim);
                        rms_norm_heads_inplace(q_s, &layer.q_norm, eps);
                        rms_norm_heads_inplace(k_s, layer.k_norm.as_ref().expect("k_norm"), eps);
                        rope.apply_inplace(q_s, pos);
                        rope.apply_inplace(k_s, pos);
                        v_norm_heads_inplace(v_s, hd, eps);
                        let kv = self.kv_caches.get_mut(&l_idx).expect("kv_cache");
                        kv.write_pos(pos, k_s, v_s);
                        qs_span.push(q_s.to_vec());
                    }
                }
            }

            // Pass B: attend over full [0..start_pos + span) bidirectionally + O-proj + MLP
            let kv_seq_len = start_pos + span;
            let kv_src = if layer.is_shared {
                layer.kv_source
            } else {
                l_idx
            };
            for (i, hs) in h_states.iter_mut().enumerate() {
                if TRACE && let Some(io) = &mut self.io {
                    io.set_dispatch_token(start_pos + i);
                }
                let kv = &self.kv_caches[&kv_src];
                kv.attend_into(
                    &qs_span[i],
                    kv_seq_len,
                    self.cfg.num_attention_heads,
                    1.0,
                    sw,
                    &mut sc.scores_buf,
                    &mut sc.attn_buf[..q_dim],
                    false,
                );
                apply_prep_inplace(
                    &mut sc.attn_buf[..q_dim],
                    hblk,
                    layer.o_smooth_inv.as_deref(),
                );
                run_sharded_proj::<TRACE>(
                    &layer.o_proj,
                    &sc.attn_buf[..q_dim],
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut sc.o_buf[..h],
                    npu_ns,
                )?;
                rms_norm_add_into(&sc.o_buf[..h], &layer.post_attn_ln, eps, hs);

                rms_norm_into(hs, &layer.pre_ff_ln, eps, &mut sc.xn);
                if hblk > 1 {
                    fwht_blocks_inplace(&mut sc.xn, hblk);
                }
                match &layer.gate_up {
                    MlpGateUp::Fused(gu) => {
                        run_sharded_proj::<TRACE>(
                            gu,
                            &sc.xn,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.gu_buf[..2 * inter],
                            npu_ns,
                        )?;
                    }
                    MlpGateUp::Separate { gate, up } => {
                        run_sharded_proj::<TRACE>(
                            gate,
                            &sc.xn,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.gu_buf[..inter],
                            npu_ns,
                        )?;
                        run_sharded_proj::<TRACE>(
                            up,
                            &sc.xn,
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.gu_buf[inter..2 * inter],
                            npu_ns,
                        )?;
                    }
                }
                crate::host_simd::gelu_mul_into(
                    &sc.gu_buf[..inter],
                    &sc.gu_buf[inter..2 * inter],
                    &mut sc.act_buf[..inter],
                );
                apply_prep_inplace(
                    &mut sc.act_buf[..inter],
                    hblk,
                    layer.down_smooth_inv.as_deref(),
                );
                run_sharded_proj::<TRACE>(
                    &layer.down_proj,
                    &sc.act_buf[..inter],
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut sc.down_buf[..h],
                    npu_ns,
                )?;
                rms_norm_add_into(&sc.down_buf[..h], &layer.post_ff_ln, eps, hs);

                let ls = layer.layer_scalar;
                crate::host_simd::scale_inplace(hs, ls);
            }
        }
        Ok(())
    }

    /// Run prefill + greedy autoregressive generation over `prompt_ids`.
    pub fn generate_ids(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
    ) -> Result<PackGenReport> {
        self.generate_multimodal(prompt_ids, None, None, max_new_tokens, stop_on_eos)
    }

    /// Run multimodal prefill (injecting soft tokens for `image_token_id=258880` and
    /// `audio_token_id=258881`, with bidirectional vision spans on 12B) + greedy decode.
    pub fn generate_multimodal(
        &mut self,
        prompt_ids: &[u32],
        image_embeds: Option<&[Vec<f32>]>,
        audio_embeds: Option<&[Vec<f32>]>,
        max_new_tokens: usize,
        stop_on_eos: bool,
    ) -> Result<PackGenReport> {
        run_with_dispatch_trace!(
            self,
            generate_multimodal_impl(
                prompt_ids,
                image_embeds,
                audio_embeds,
                max_new_tokens,
                stop_on_eos
            )
        )
    }

    fn generate_multimodal_impl<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        image_embeds: Option<&[Vec<f32>]>,
        audio_embeds: Option<&[Vec<f32>]>,
        max_new_tokens: usize,
        stop_on_eos: bool,
    ) -> Result<PackGenReport> {
        if prompt_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty prompt_ids".into()));
        }
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Prefill, 0);
        }
        let stats = self.opts.dispatch_stats;
        let dispatch_start = if stats {
            self.dispatch_totals()
        } else {
            DispatchTotals::default()
        };
        let mut prefill_npu_ns = 0u64;
        let t_prefill = Instant::now();
        let mut have_logits = false;
        let mut img_cursor = 0usize;
        let mut aud_cursor = 0usize;
        let use_bidir_vision = !self.cfg.has_ple();
        let mut pos = 0usize;

        if image_embeds.is_none()
            && audio_embeds.is_none()
            && prompt_ids.len() > 1
            && self.batched_prefill_chunk_size() > 1
        {
            self.forward_prompt_batched::<TRACE>(prompt_ids, false, &mut prefill_npu_ns)?;
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(prompt_ids.len() - 1);
            }
            self.compute_logits::<TRACE>(&mut prefill_npu_ns)?;
            have_logits = true;
            pos = prompt_ids.len();
        }

        while pos < prompt_ids.len() {
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(pos);
            }
            let tid = prompt_ids[pos];
            // Contiguous image span on 12B uses bidirectional attention
            if tid == 258_880
                && use_bidir_vision
                && let Some(imgs) = image_embeds
            {
                let span_start = pos;
                while pos < prompt_ids.len() && prompt_ids[pos] == 258_880 {
                    pos += 1;
                }
                let span_len = pos - span_start;
                if img_cursor + span_len > imgs.len() {
                    return Err(ExtRuntimeError::Validation(format!(
                        "prompt has more image tokens ({}) than encoded features ({})",
                        img_cursor + span_len,
                        imgs.len()
                    )));
                }
                self.prefill_bidirectional_span::<TRACE>(
                    &imgs[img_cursor..img_cursor + span_len],
                    span_start,
                    &mut prefill_npu_ns,
                )?;
                img_cursor += span_len;
                continue;
            }

            let need_logits = pos + 1 == prompt_ids.len();
            if tid == 258_880
                && let Some(imgs) = image_embeds
            {
                let emb = imgs.get(img_cursor).ok_or_else(|| {
                    ExtRuntimeError::Validation("image_embeds exhausted during prefill".into())
                })?;
                img_cursor += 1;
                // Gemma 4 PLE uses pad_token_id=0 for multimodal placeholder slots
                self.forward_to_final_xn_embed::<TRACE>(
                    Some(emb),
                    0,
                    pos,
                    &mut prefill_npu_ns,
                    false,
                )?;
            } else if tid == 258_881
                && let Some(auds) = audio_embeds
            {
                let emb = auds.get(aud_cursor).ok_or_else(|| {
                    ExtRuntimeError::Validation("audio_embeds exhausted during prefill".into())
                })?;
                aud_cursor += 1;
                self.forward_to_final_xn_embed::<TRACE>(
                    Some(emb),
                    0,
                    pos,
                    &mut prefill_npu_ns,
                    false,
                )?;
            } else {
                self.forward_to_final_xn::<TRACE>(tid as usize, pos, &mut prefill_npu_ns, false)?;
            }

            if need_logits {
                self.compute_logits::<TRACE>(&mut prefill_npu_ns)?;
                have_logits = true;
            }
            pos += 1;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let prefill_npu_ms = prefill_npu_ns as f64 / 1e6;
        let prefill_host_ms = (prefill_ms - prefill_npu_ms).max(0.0);

        // A prompt ending in a bidirectional image span never ran the head.
        let last_logits_top5 = if have_logits {
            top5_logits(&self.scratch.logits)
        } else {
            Vec::new()
        };

        let mut next_tok = last_logits_top5.first().map(|x| x.0 as u32).unwrap_or(0);
        let mut gen_ids = Vec::with_capacity(max_new_tokens);
        let dispatch_prefill = if stats {
            self.dispatch_totals()
        } else {
            DispatchTotals::default()
        };
        let mut decode_npu_ns = 0u64;
        let t_decode = Instant::now();

        for (step, pos) in (0..max_new_tokens).zip(prompt_ids.len()..) {
            gen_ids.push(next_tok);
            if stop_on_eos && self.cfg.eos_token_ids.contains(&next_tok) {
                break;
            }
            if step + 1 == max_new_tokens || pos >= self.opts.max_seq_len {
                break;
            }
            next_tok =
                self.step_token_argmax_impl::<TRACE>(next_tok as usize, pos, &mut decode_npu_ns)?;
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let decode_steps = gen_ids.len().saturating_sub(1);
        let decode_tok_s = if decode_steps > 0 && decode_ms > 0.0 {
            (decode_steps as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let npu_ms_per_tok = if decode_steps > 0 {
            (decode_npu_ns as f64 / 1e6) / (decode_steps as f64)
        } else {
            0.0
        };
        let host_ms_per_tok = if decode_steps > 0 {
            (decode_ms / (decode_steps as f64) - npu_ms_per_tok).max(0.0)
        } else {
            0.0
        };

        let generated_text = if let Some(ref tok) = self.tokenizer {
            tok.decode(&gen_ids).unwrap_or_default()
        } else {
            String::new()
        };

        let backend = match &self.opts.backend {
            PackBackend::Device(p) => format!("device:{}", p.display()),
            PackBackend::Mock => "mock".to_string(),
            PackBackend::CpuSim => "cpu-sim".to_string(),
        };

        let (runtime_version, runtime_commit) = runtime_build_info();
        Ok(PackGenReport {
            model_name: self.cfg.model_name.clone(),
            arch_family: "Gemma4".to_string(),
            backend,
            runtime_version: runtime_version.to_string(),
            runtime_commit: runtime_commit.to_string(),
            pack_compiler: self.pack_compiler.clone(),
            prompt_tokens: prompt_ids.len(),
            generated_tokens: gen_ids.len(),
            generated_ids: gen_ids,
            generated_text,
            load_ms: self.load_ms,
            prefill_ms,
            prefill_npu_ms,
            prefill_host_ms,
            decode_ms,
            decode_tok_s,
            host_ms_per_tok,
            npu_ms_per_tok,
            ddr_allocated_mib: self.ddr_allocated_bytes as f64 / (1024.0 * 1024.0),
            last_logits_top5,
            dispatch: self.opts.dispatch_stats.then(|| DispatchReport {
                prefill: dispatch_prefill.since(dispatch_start),
                decode: self.dispatch_totals().since(dispatch_prefill),
            }),
        })
    }
}

// ============================================================================
// Gemma 4 Overlapped Batched Prefill (two prompt chunks in flight)
// ============================================================================

/// NPU phases per Gemma 4 layer without PLE: attention input, `o_proj`, gate/up, down. PLE
/// layers add `ple_gate` and `ple_proj`; PLE models also run `ple_model_proj` once per chunk.
const GEMMA4_PREFILL_NPU_PHASES: usize = 4;

/// Default prefill overlap lag for Gemma 4 packs: on Gemma-4-E2B-it Global8 M=64 silicon, lag 0
/// hid more NPU time than lag 1.
const GEMMA4_DEFAULT_PREFILL_OVERLAP_LAG: usize = 0;

/// Activations of one prompt chunk between overlapped Gemma 4 prefill phases.
struct Gemma4PrefillChunk {
    start: usize,
    rows: usize,
    slot: usize,
    h_rows: Vec<f32>,
    xn_rows: Vec<f32>,
    tok_ple_rows: Vec<f32>,
    ctx_all_rows: Vec<f32>,
    /// Q, fused QK, or fused QKV projection rows.
    mix_rows: Vec<f32>,
    k_rows: Vec<f32>,
    v_rows: Vec<f32>,
    attn_rows: Vec<f32>,
    o_rows: Vec<f32>,
    /// Fused gate/up rows or separate gate rows.
    gu_rows: Vec<f32>,
    u_rows: Vec<f32>,
    act_rows: Vec<f32>,
    down_rows: Vec<f32>,
    pg_rows: Vec<f32>,
    pp_rows: Vec<f32>,
    staged: Vec<Option<StagedRows>>,
    pending: Vec<(usize, RawRows)>,
}

/// Chunk buffers read or written by overlapped Gemma 4 prefill projections.
#[derive(Clone, Copy)]
enum Gemma4Buf {
    Xn,
    CtxAll,
    Mix,
    K,
    V,
    Attn,
    O,
    Gu,
    U,
    Act,
    Down,
    Pg,
    Pp,
}

impl PrefillChunk<Gemma4Buf> for Gemma4PrefillChunk {
    fn rows(&self) -> usize {
        self.rows
    }

    fn buf(&mut self, id: Gemma4Buf) -> &mut Vec<f32> {
        match id {
            Gemma4Buf::Xn => &mut self.xn_rows,
            Gemma4Buf::CtxAll => &mut self.ctx_all_rows,
            Gemma4Buf::Mix => &mut self.mix_rows,
            Gemma4Buf::K => &mut self.k_rows,
            Gemma4Buf::V => &mut self.v_rows,
            Gemma4Buf::Attn => &mut self.attn_rows,
            Gemma4Buf::O => &mut self.o_rows,
            Gemma4Buf::Gu => &mut self.gu_rows,
            Gemma4Buf::U => &mut self.u_rows,
            Gemma4Buf::Act => &mut self.act_rows,
            Gemma4Buf::Down => &mut self.down_rows,
            Gemma4Buf::Pg => &mut self.pg_rows,
            Gemma4Buf::Pp => &mut self.pp_rows,
        }
    }

    fn staged(&mut self) -> &mut Vec<Option<StagedRows>> {
        &mut self.staged
    }

    fn pending(&mut self) -> &mut Vec<(usize, RawRows)> {
        &mut self.pending
    }

    fn slot(&self) -> usize {
        self.slot
    }
}

impl Gemma4PrefillChunk {
    fn new((start, end): (usize, usize)) -> Self {
        Self {
            start,
            rows: end - start,
            slot: 0,
            h_rows: Vec::new(),
            xn_rows: Vec::new(),
            tok_ple_rows: Vec::new(),
            ctx_all_rows: Vec::new(),
            mix_rows: Vec::new(),
            k_rows: Vec::new(),
            v_rows: Vec::new(),
            attn_rows: Vec::new(),
            o_rows: Vec::new(),
            gu_rows: Vec::new(),
            u_rows: Vec::new(),
            act_rows: Vec::new(),
            down_rows: Vec::new(),
            pg_rows: Vec::new(),
            pp_rows: Vec::new(),
            staged: Vec::new(),
            pending: Vec::new(),
        }
    }
}

/// Zero-filled buffer of exactly `len` elements, reusing `buf`'s allocation.
pub(crate) fn zeroed_rows(buf: &mut Vec<f32>, len: usize) -> &mut [f32] {
    buf.clear();
    buf.resize(len, 0.0);
    buf.as_mut_slice()
}

/// Contiguous row ranges (`starts`, element lengths) for `n_threads` workers over `rows` rows.
pub(crate) fn split_rows(
    rows: usize,
    n_threads: usize,
    row_len: usize,
) -> (Vec<usize>, Vec<usize>) {
    let rows_per = rows.div_ceil(n_threads);
    let mut chunk_lens = Vec::with_capacity(n_threads);
    let mut r_starts = Vec::with_capacity(n_threads);
    let mut r = 0usize;
    while r < rows {
        let take = rows_per.min(rows - r);
        r_starts.push(r);
        chunk_lens.push(take * row_len);
        r += take;
    }
    (r_starts, chunk_lens)
}

/// Read-only model state used by the host phases of overlapped Gemma 4 prefill.
struct Gemma4PrefillHost<'a> {
    cfg: &'a Gemma4PackConfig,
    counters: Option<&'a DispatchCounters>,
    hblk: usize,
    per_layer: usize,
    embed_tokens: &'a HostTable,
    embed_ple: Option<&'a HostTable>,
    ple_proj_norm: Option<&'a [f32]>,
    ple_model_proj_smooth_inv: Option<&'a [f32]>,
    layers: &'a [Gemma4Layer],
    final_norm: &'a [f32],
    rope_sliding: &'a RopeTable,
    rope_full: &'a RopeTable,
    prompt_len: usize,
    collect_all_xn: bool,
}

impl Gemma4PrefillHost<'_> {
    /// Host phase `k`: `0` embeds the chunk; with PLE, phase `1` combines the per-layer inputs;
    /// later phases follow NPU phase `k - 1`.
    #[allow(clippy::too_many_arguments)]
    fn phase(
        &self,
        st: &mut Gemma4PrefillChunk,
        k: usize,
        plan: &Gemma4PrefillPlan<'_>,
        prompt_ids: &[u32],
        kv_caches: &mut HashMap<usize, FlatKvCache>,
        final_xn: &mut [f32],
        all_xns: &mut Vec<Vec<f32>>,
    ) -> Result<()> {
        let has_ple = self.cfg.has_ple();
        if k > 0 {
            prefill_finish(&plan.jobs(k - 1), st, self.counters)?;
        }
        if k == 0 {
            self.embed(st, prompt_ids);
            if !has_ple {
                self.pre_layer(st, 0);
            }
            return Ok(());
        }
        if has_ple && k == 1 {
            self.combine_ple(st);
            self.pre_layer(st, 0);
            return Ok(());
        }
        let done = k - 1 - usize::from(has_ple);
        let l = done / self.per_layer;
        let layer = &self.layers[l];
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let c = st.rows;
        match done % self.per_layer {
            0 => self.attention(st, l, kv_caches),
            1 => {
                for r in 0..c {
                    rms_norm_add_into(
                        &st.o_rows[r * h..(r + 1) * h],
                        &layer.post_attn_ln,
                        eps,
                        &mut st.h_rows[r * h..(r + 1) * h],
                    );
                    let xn_r = &mut st.xn_rows[r * h..(r + 1) * h];
                    rms_norm_into(&st.h_rows[r * h..(r + 1) * h], &layer.pre_ff_ln, eps, xn_r);
                    if self.hblk > 1 {
                        fwht_blocks_inplace(xn_r, self.hblk);
                    }
                }
            }
            2 => self.mlp_act(st, layer),
            3 => {
                for r in 0..c {
                    rms_norm_add_into(
                        &st.down_rows[r * h..(r + 1) * h],
                        &layer.post_ff_ln,
                        eps,
                        &mut st.h_rows[r * h..(r + 1) * h],
                    );
                }
                if has_ple {
                    for r in 0..c {
                        let xn_r = &mut st.xn_rows[r * h..(r + 1) * h];
                        xn_r.copy_from_slice(&st.h_rows[r * h..(r + 1) * h]);
                        apply_prep_inplace(xn_r, self.hblk, layer.ple_gate_smooth_inv.as_deref());
                    }
                } else {
                    self.end_layer(st, l, final_xn, all_xns);
                }
            }
            4 => {
                let ple_dim = self.cfg.hidden_size_per_layer_input;
                let total_ple = self.cfg.num_hidden_layers * ple_dim;
                for r in 0..c {
                    let pg_r = &mut st.pg_rows[r * ple_dim..(r + 1) * ple_dim];
                    let ple_slice = &st.tok_ple_rows
                        [r * total_ple + l * ple_dim..r * total_ple + (l + 1) * ple_dim];
                    crate::host_simd::gelu_mul_inplace(pg_r, ple_slice);
                    apply_prep_inplace(pg_r, self.hblk, layer.ple_proj_smooth_inv.as_deref());
                }
            }
            _ => {
                let post_ple_ln = layer.post_ple_ln.as_ref().expect("post_ple_ln");
                for r in 0..c {
                    rms_norm_add_into(
                        &st.pp_rows[r * h..(r + 1) * h],
                        post_ple_ln,
                        eps,
                        &mut st.h_rows[r * h..(r + 1) * h],
                    );
                }
                self.end_layer(st, l, final_xn, all_xns);
            }
        }
        Ok(())
    }

    fn embed(&self, st: &mut Gemma4PrefillChunk, prompt_ids: &[u32]) {
        let h = self.cfg.hidden_size;
        let c = st.rows;
        let emb_scale = (h as f32).sqrt();
        let ids = &prompt_ids[st.start..st.start + c];
        let h_rows = zeroed_rows(&mut st.h_rows, c * h);
        for (r, &tid) in ids.iter().enumerate() {
            self.embed_tokens.decode_row_scaled(
                tid as usize,
                emb_scale,
                &mut h_rows[r * h..(r + 1) * h],
            );
        }
        zeroed_rows(&mut st.xn_rows, c * h);
        if !self.cfg.has_ple() {
            return;
        }
        let ple_dim = self.cfg.hidden_size_per_layer_input;
        let n_l = self.cfg.num_hidden_layers;
        let total_ple = n_l * ple_dim;
        let ple_scale = (ple_dim as f32).sqrt();
        let ple = self.embed_ple.expect("embed_ple");
        let tple = zeroed_rows(&mut st.tok_ple_rows, c * total_ple);
        for (r, &tid) in ids.iter().enumerate() {
            let first_row = ((tid as usize) % self.cfg.ple_vocab_size()) * n_l;
            let dst_tok = &mut tple[r * total_ple..(r + 1) * total_ple];
            for (layer, dst) in dst_tok.chunks_exact_mut(ple_dim).enumerate() {
                ple.decode_row_scaled(first_row + layer, ple_scale, dst);
            }
            let xn_r = &mut st.xn_rows[r * h..(r + 1) * h];
            xn_r.copy_from_slice(&st.h_rows[r * h..(r + 1) * h]);
            apply_prep_inplace(xn_r, self.hblk, self.ple_model_proj_smooth_inv);
        }
    }

    fn combine_ple(&self, st: &mut Gemma4PrefillChunk) {
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let ple_dim = self.cfg.hidden_size_per_layer_input;
        let n_l = self.cfg.num_hidden_layers;
        let total_ple = n_l * ple_dim;
        let inv_sqrt_h = 1.0 / (h as f32).sqrt();
        let inv_sqrt_2 = std::f32::consts::FRAC_1_SQRT_2;
        let pnorm = self.ple_proj_norm.expect("ple_proj_norm");
        let mut tmp_s = vec![0.0f32; ple_dim];
        let mut tmp_n = vec![0.0f32; ple_dim];
        for r in 0..st.rows {
            let row_base = r * total_ple;
            for l in 0..n_l {
                let s = row_base + l * ple_dim;
                for d in 0..ple_dim {
                    tmp_s[d] = st.ctx_all_rows[s + d] * inv_sqrt_h;
                }
                rms_norm_into(&tmp_s, pnorm, eps, &mut tmp_n);
                for d in 0..ple_dim {
                    st.tok_ple_rows[s + d] = (tmp_n[d] + st.tok_ple_rows[s + d]) * inv_sqrt_2;
                }
            }
        }
    }

    fn pre_layer(&self, st: &mut Gemma4PrefillChunk, l: usize) {
        let h = self.cfg.hidden_size;
        let in_ln = &self.layers[l].in_ln;
        for r in 0..st.rows {
            let xn_r = &mut st.xn_rows[r * h..(r + 1) * h];
            rms_norm_into(
                &st.h_rows[r * h..(r + 1) * h],
                in_ln,
                self.cfg.rms_norm_eps,
                xn_r,
            );
            if self.hblk > 1 {
                fwht_blocks_inplace(xn_r, self.hblk);
            }
        }
    }

    /// Scale by the layer scalar, then normalize for the next layer or finish the chunk.
    fn end_layer(
        &self,
        st: &mut Gemma4PrefillChunk,
        l: usize,
        final_xn: &mut [f32],
        all_xns: &mut Vec<Vec<f32>>,
    ) {
        crate::host_simd::scale_inplace(&mut st.h_rows, self.layers[l].layer_scalar);
        if l + 1 < self.layers.len() {
            self.pre_layer(st, l + 1);
            return;
        }
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let c = st.rows;
        if self.collect_all_xn {
            for r in 0..c {
                rms_norm_into(
                    &st.h_rows[r * h..(r + 1) * h],
                    self.final_norm,
                    eps,
                    final_xn,
                );
                if self.hblk > 1 {
                    fwht_blocks_inplace(final_xn, self.hblk);
                }
                all_xns.push(final_xn.to_vec());
            }
        } else if st.start + c == self.prompt_len {
            let last = c - 1;
            rms_norm_into(
                &st.h_rows[last * h..(last + 1) * h],
                self.final_norm,
                eps,
                final_xn,
            );
            if self.hblk > 1 {
                fwht_blocks_inplace(final_xn, self.hblk);
            }
        }
    }

    fn attention(
        &self,
        st: &mut Gemma4PrefillChunk,
        l_idx: usize,
        kv_caches: &mut HashMap<usize, FlatKvCache>,
    ) {
        let layer = &self.layers[l_idx];
        let eps = self.cfg.rms_norm_eps;
        let n_heads = self.cfg.num_attention_heads;
        let q_dim = layer.q_dim;
        let kv_dim = layer.kv_dim;
        let hd = layer.head_dim;
        let c = st.rows;
        let start = st.start;
        let rope = if layer.is_full {
            self.rope_full
        } else {
            self.rope_sliding
        };
        let sw = if layer.is_full {
            None
        } else {
            Some(self.cfg.sliding_window)
        };
        let attn_rows = zeroed_rows(&mut st.attn_rows, c * q_dim);
        match &layer.attn_proj {
            AttnProj::QOnly(_) => {
                for r in 0..c {
                    let q_part = &mut st.mix_rows[r * q_dim..(r + 1) * q_dim];
                    rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                    rope.apply_inplace(q_part, start + r);
                }
                let kv = &kv_caches[&layer.kv_source];
                kv.attend_batch_into(start, c, &st.mix_rows, q_dim, n_heads, 1.0, sw, attn_rows);
            }
            AttnProj::FusedQk(_) => {
                let stride = q_dim + kv_dim;
                let kv = kv_caches.get_mut(&l_idx).expect("kv cache");
                let mut v_part = vec![0.0f32; kv_dim];
                for r in 0..c {
                    let (q_part, k_part) =
                        st.mix_rows[r * stride..(r + 1) * stride].split_at_mut(q_dim);
                    v_part.copy_from_slice(k_part);
                    rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                    rms_norm_heads_inplace(k_part, layer.k_norm.as_ref().unwrap(), eps);
                    rope.apply_inplace(q_part, start + r);
                    rope.apply_inplace(k_part, start + r);
                    v_norm_heads_inplace(&mut v_part, hd, eps);
                    kv.write_pos(start + r, k_part, &v_part);
                }
                kv.attend_batch_into(start, c, &st.mix_rows, stride, n_heads, 1.0, sw, attn_rows);
            }
            AttnProj::FusedQkv(_) => {
                let stride = q_dim + 2 * kv_dim;
                let kv = kv_caches.get_mut(&l_idx).expect("kv cache");
                for r in 0..c {
                    let (q_part, rest) =
                        st.mix_rows[r * stride..(r + 1) * stride].split_at_mut(q_dim);
                    let (k_part, v_part) = rest.split_at_mut(kv_dim);
                    rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                    rms_norm_heads_inplace(k_part, layer.k_norm.as_ref().unwrap(), eps);
                    rope.apply_inplace(q_part, start + r);
                    rope.apply_inplace(k_part, start + r);
                    v_norm_heads_inplace(v_part, hd, eps);
                    kv.write_pos(start + r, k_part, v_part);
                }
                kv.attend_batch_into(start, c, &st.mix_rows, stride, n_heads, 1.0, sw, attn_rows);
            }
            AttnProj::SeparateQk { .. } => {
                let kv = kv_caches.get_mut(&l_idx).expect("kv cache");
                let mut v_part = vec![0.0f32; kv_dim];
                for r in 0..c {
                    let q_part = &mut st.mix_rows[r * q_dim..(r + 1) * q_dim];
                    let k_part = &mut st.k_rows[r * kv_dim..(r + 1) * kv_dim];
                    v_part.copy_from_slice(k_part);
                    rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                    rms_norm_heads_inplace(k_part, layer.k_norm.as_ref().unwrap(), eps);
                    rope.apply_inplace(q_part, start + r);
                    rope.apply_inplace(k_part, start + r);
                    v_norm_heads_inplace(&mut v_part, hd, eps);
                    kv.write_pos(start + r, k_part, &v_part);
                }
                kv.attend_batch_into(start, c, &st.mix_rows, q_dim, n_heads, 1.0, sw, attn_rows);
            }
            AttnProj::SeparateQkv { .. } => {
                let kv = kv_caches.get_mut(&l_idx).expect("kv cache");
                for r in 0..c {
                    let q_part = &mut st.mix_rows[r * q_dim..(r + 1) * q_dim];
                    let k_part = &mut st.k_rows[r * kv_dim..(r + 1) * kv_dim];
                    let v_part = &mut st.v_rows[r * kv_dim..(r + 1) * kv_dim];
                    rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
                    rms_norm_heads_inplace(k_part, layer.k_norm.as_ref().unwrap(), eps);
                    rope.apply_inplace(q_part, start + r);
                    rope.apply_inplace(k_part, start + r);
                    v_norm_heads_inplace(v_part, hd, eps);
                    kv.write_pos(start + r, k_part, v_part);
                }
                kv.attend_batch_into(start, c, &st.mix_rows, q_dim, n_heads, 1.0, sw, attn_rows);
            }
        }
        for r in 0..c {
            apply_prep_inplace(
                &mut attn_rows[r * q_dim..(r + 1) * q_dim],
                self.hblk,
                layer.o_smooth_inv.as_deref(),
            );
        }
    }

    fn mlp_act(&self, st: &mut Gemma4PrefillChunk, layer: &Gemma4Layer) {
        let inter = layer.inter;
        let c = st.rows;
        let act_rows = zeroed_rows(&mut st.act_rows, c * inter);
        let n_threads = crate::host_simd::host_thread_cap().min(c);
        let threaded = c >= 16 && c.saturating_mul(inter) >= 65_536 && n_threads > 1;
        match &layer.gate_up {
            MlpGateUp::Fused(_) => {
                let gu_rows = &st.gu_rows;
                if threaded {
                    let (r_starts, chunk_lens) = split_rows(c, n_threads, inter);
                    crate::host_simd::parallel_for_chunks_mut(
                        act_rows,
                        &chunk_lens,
                        n_threads,
                        |ci, act_c| {
                            let r0 = r_starts[ci];
                            let count = act_c.len() / inter;
                            let gu_c = &gu_rows[r0 * 2 * inter..(r0 + count) * 2 * inter];
                            for (gu_r, act_r) in gu_c
                                .chunks_exact(2 * inter)
                                .zip(act_c.chunks_exact_mut(inter))
                            {
                                crate::host_simd::gelu_mul_into(
                                    &gu_r[..inter],
                                    &gu_r[inter..2 * inter],
                                    act_r,
                                );
                            }
                        },
                    );
                } else {
                    for r in 0..c {
                        let gu_r = &gu_rows[r * 2 * inter..(r + 1) * 2 * inter];
                        crate::host_simd::gelu_mul_into(
                            &gu_r[..inter],
                            &gu_r[inter..2 * inter],
                            &mut act_rows[r * inter..(r + 1) * inter],
                        );
                    }
                }
            }
            MlpGateUp::Separate { .. } => {
                let (g_rows, u_rows) = (&st.gu_rows, &st.u_rows);
                if threaded {
                    let (r_starts, chunk_lens) = split_rows(c, n_threads, inter);
                    crate::host_simd::parallel_for_chunks_mut(
                        act_rows,
                        &chunk_lens,
                        n_threads,
                        |ci, act_c| {
                            let off = r_starts[ci] * inter;
                            let len = act_c.len();
                            crate::host_simd::gelu_mul_into(
                                &g_rows[off..off + len],
                                &u_rows[off..off + len],
                                act_c,
                            );
                        },
                    );
                } else {
                    crate::host_simd::gelu_mul_into(g_rows, u_rows, act_rows);
                }
            }
        }
        for r in 0..c {
            apply_prep_inplace(
                &mut act_rows[r * inter..(r + 1) * inter],
                self.hblk,
                layer.down_smooth_inv.as_deref(),
            );
        }
    }
}

/// Projections dispatched by the NPU phases of overlapped Gemma 4 prefill.
struct Gemma4PrefillPlan<'a> {
    layers: &'a [Gemma4Layer],
    ple_model_proj: Option<&'a ShardedProj>,
    per_layer: usize,
}

impl<'a> Gemma4PrefillPlan<'a> {
    /// Projections of NPU phase `k` in dispatch order: `ple_model_proj` first on PLE models, then
    /// per layer attention input, `o_proj`, gate/up, down, and on PLE models `ple_gate`, `ple_proj`.
    fn jobs(&self, k: usize) -> Vec<PrefillJob<'a, Gemma4Buf>> {
        let job = |proj, input, output| PrefillJob {
            proj,
            input,
            output,
        };
        let pre = usize::from(self.ple_model_proj.is_some());
        if let (Some(proj), 0) = (self.ple_model_proj, k) {
            return vec![job(proj, Gemma4Buf::Xn, Gemma4Buf::CtxAll)];
        }
        let kk = k - pre;
        let layer = &self.layers[kk / self.per_layer];
        match kk % self.per_layer {
            0 => match &layer.attn_proj {
                AttnProj::QOnly(p) | AttnProj::FusedQk(p) | AttnProj::FusedQkv(p) => {
                    vec![job(p, Gemma4Buf::Xn, Gemma4Buf::Mix)]
                }
                AttnProj::SeparateQk { q, k } => vec![
                    job(q, Gemma4Buf::Xn, Gemma4Buf::Mix),
                    job(k, Gemma4Buf::Xn, Gemma4Buf::K),
                ],
                AttnProj::SeparateQkv { q, k, v } => vec![
                    job(q, Gemma4Buf::Xn, Gemma4Buf::Mix),
                    job(k, Gemma4Buf::Xn, Gemma4Buf::K),
                    job(v, Gemma4Buf::Xn, Gemma4Buf::V),
                ],
            },
            1 => vec![job(&layer.o_proj, Gemma4Buf::Attn, Gemma4Buf::O)],
            2 => match &layer.gate_up {
                MlpGateUp::Fused(gu) => vec![job(gu, Gemma4Buf::Xn, Gemma4Buf::Gu)],
                MlpGateUp::Separate { gate, up } => vec![
                    job(gate, Gemma4Buf::Xn, Gemma4Buf::Gu),
                    job(up, Gemma4Buf::Xn, Gemma4Buf::U),
                ],
            },
            3 => vec![job(&layer.down_proj, Gemma4Buf::Act, Gemma4Buf::Down)],
            4 => vec![job(
                layer.ple_gate.as_ref().expect("ple_gate"),
                Gemma4Buf::Xn,
                Gemma4Buf::Pg,
            )],
            _ => vec![job(
                layer.ple_proj.as_ref().expect("ple_proj"),
                Gemma4Buf::Pg,
                Gemma4Buf::Pp,
            )],
        }
    }
}

/// Unified `.mxqpack` text-LLM runner auto-dispatching `Gemma4`, `Qwen2_5`, `Qwen3`, `Qwen3_5`,
/// and `Llama3` bundles on MLA100 silicon, `MockDevice`, or `CpuSim`.
/// Load `pack` the way `pack-llm` does, on a [`MockDevice`] with `num_banks` banks and the
/// default [`PackLlmOptions`] otherwise, and return where every projection landed.
/// `pack-probe --placement` replays it so a probed projection gets the same DDR addresses and
/// relocated streams as in a `pack-llm` run.
pub fn trace_pack_placement(pack: &Path, num_banks: usize) -> Result<PlacementTrace> {
    let opts = PackLlmOptions {
        backend: PackBackend::Mock,
        num_banks,
        ..PackLlmOptions::default()
    };
    let (runner, trace) = record_placement(|| PackLlmRunner::load(pack, opts));
    drop(runner?);
    Ok(trace)
}

pub enum PackLlmRunner {
    Gemma4(Box<Gemma4PackRunner>),
    QwenLlama(Box<crate::pack_qwen::QwenLlamaPackRunner>),
    Raon(Box<crate::pack_raon::RaonPackRunner>),
}

impl PackLlmRunner {
    /// Physical `(input, output)` DDR bases of the runner's shared I/O arena.
    #[cfg(test)]
    pub(crate) fn io_phys(&self) -> Option<(u64, u64)> {
        match self {
            Self::Gemma4(r) => r.io.as_ref().map(SharedIoArena::phys),
            Self::QwenLlama(r) => r.io_phys(),
            Self::Raon(r) => r.io_phys(),
        }
    }

    /// Inspect `xylo_arch.family` in `pack_path` and load the matching architecture runner.
    pub fn load(pack_path: &Path, opts: PackLlmOptions) -> Result<Self> {
        Self::load_with_prepare(pack_path, opts, |_| Ok(()))
    }

    /// Run `prepare` after creating the requested trace file and before loading the LLM.
    /// This lets callers validate the trace destination before preparing device-backed sidecars.
    pub fn load_with_prepare(
        pack_path: &Path,
        opts: PackLlmOptions,
        prepare: impl FnOnce(&PackLlmOptions) -> Result<()>,
    ) -> Result<Self> {
        let trace_file = opts.create_dispatch_trace_file()?;
        prepare(&opts)?;
        Self::load_with_trace_file(pack_path, opts, trace_file)
    }

    fn load_with_trace_file(
        pack_path: &Path,
        opts: PackLlmOptions,
        trace_file: Option<DispatchTraceFile>,
    ) -> Result<Self> {
        let family = {
            let reader = MxqPackArchive::open(pack_path)?;
            reader.xylo_ext().xylo_arch.as_ref().map(|a| a.family)
        };
        match family {
            Some(ArchFamily::Gemma4) => Ok(Self::Gemma4(Box::new(
                Gemma4PackRunner::load_with_trace_file(pack_path, opts, trace_file)?,
            ))),
            Some(
                ArchFamily::Qwen2_5 | ArchFamily::Qwen3 | ArchFamily::Qwen3_5 | ArchFamily::Llama3,
            ) => Ok(Self::QwenLlama(Box::new(
                crate::pack_qwen::QwenLlamaPackRunner::load_with_trace_file(
                    pack_path, opts, trace_file,
                )?,
            ))),
            Some(ArchFamily::Raon1Nano) => Ok(Self::Raon(Box::new(
                crate::pack_raon::RaonPackRunner::load_with_trace_file(
                    pack_path, opts, trace_file,
                )?,
            ))),
            other => Err(ExtRuntimeError::Validation(format!(
                "unsupported pack-llm ArchFamily {other:?} in {} (expected Gemma4, Qwen2_5, Qwen3, Qwen3_5, Llama3, or Raon1Nano)",
                pack_path.display()
            ))),
        }
    }

    pub fn arch_family(&self) -> ArchFamily {
        match self {
            Self::Gemma4(_) => ArchFamily::Gemma4,
            Self::QwenLlama(r) => r.arch_family(),
            Self::Raon(_) => ArchFamily::Raon1Nano,
        }
    }

    pub fn pack_compiler(&self) -> &str {
        match self {
            Self::Gemma4(r) => r.pack_compiler(),
            Self::QwenLlama(r) => r.pack_compiler(),
            Self::Raon(r) => r.pack_compiler(),
        }
    }

    pub fn tokenizer(&self) -> Option<&SimpleTokenizer> {
        match self {
            Self::Gemma4(r) => r.tokenizer(),
            Self::QwenLlama(r) => r.tokenizer(),
            Self::Raon(r) => r.tokenizer(),
        }
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        match self {
            Self::Gemma4(r) => r.bos_token_id(),
            Self::QwenLlama(r) => r.bos_token_id(),
            Self::Raon(r) => r.bos_token_id(),
        }
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        match self {
            Self::Gemma4(r) => r.eos_token_ids(),
            Self::QwenLlama(r) => r.eos_token_ids(),
            Self::Raon(r) => r.eos_token_ids(),
        }
    }

    pub fn load_ms(&self) -> f64 {
        match self {
            Self::Gemma4(r) => r.load_ms(),
            Self::QwenLlama(r) => r.load_ms(),
            Self::Raon(r) => r.load_ms(),
        }
    }

    /// Phase lag of the batched prefill overlap, or `None` when the overlap is off.
    pub fn prefill_overlap_lag(&self) -> Option<usize> {
        match self {
            Self::Gemma4(r) => r.prefill_overlap_lag(),
            Self::QwenLlama(r) => r.prefill_overlap_lag(),
            Self::Raon(r) => r.prefill_overlap_lag(),
        }
    }

    pub fn ddr_allocated_bytes(&self) -> u64 {
        match self {
            Self::Gemma4(r) => r.ddr_allocated_bytes(),
            Self::QwenLlama(r) => r.ddr_allocated_bytes(),
            Self::Raon(r) => r.ddr_allocated_bytes(),
        }
    }

    /// Finish any active dispatch trace and release all pinned DMA registrations.
    ///
    /// Waits up to 100 ms for the trace writer to drain and flush. Reports kernel unpin failures.
    pub fn shutdown(&mut self) -> Result<()> {
        match self {
            Self::Gemma4(r) => r.shutdown(),
            Self::QwenLlama(r) => r.shutdown(),
            Self::Raon(r) => r.shutdown(),
        }
    }

    pub fn format_chat_prompt(&self, user_prompt: &str, thought_stub: Option<bool>) -> String {
        self.format_chat_prompt_with_date(user_prompt, thought_stub, None)
    }

    /// Return whether this pack uses the Llama 3 Instruct template with a date.
    pub fn uses_llama3_chat_template(&self) -> bool {
        matches!(self, Self::QwenLlama(runner) if runner.uses_llama3_chat_template())
    }

    /// Return the model's default date for the Llama 3 Instruct template.
    pub fn default_llama3_chat_date(&self) -> Option<String> {
        match self {
            Self::QwenLlama(runner) => runner.default_llama3_chat_date(),
            Self::Gemma4(_) | Self::Raon(_) => None,
        }
    }

    /// Use the model's chat template with an optional date for Llama 3 Instruct.
    pub fn format_chat_prompt_with_date(
        &self,
        user_prompt: &str,
        thought_stub: Option<bool>,
        chat_date: Option<&str>,
    ) -> String {
        match self {
            Self::Gemma4(r) => r.format_chat_prompt(user_prompt, thought_stub),
            Self::QwenLlama(r) => {
                r.format_chat_prompt_with_date(user_prompt, thought_stub, chat_date)
            }
            Self::Raon(r) => r.format_chat_prompt(user_prompt, thought_stub),
        }
    }

    /// Format and tokenize a chat prompt, ensuring Gemma 4 user text cannot inject special tokens
    /// such as a second `<bos>` into the assembled sequence.
    pub fn encode_chat_prompt_with_date(
        &self,
        user_prompt: &str,
        thought_stub: Option<bool>,
        chat_date: Option<&str>,
    ) -> Result<Vec<u32>> {
        match self {
            Self::Gemma4(r) => r.build_multimodal_prompt_ids(user_prompt, 0, 0, thought_stub),
            Self::QwenLlama(r) => {
                let tok = r.tokenizer().ok_or_else(|| {
                    ExtRuntimeError::Validation("pack missing tokenizer.json".into())
                })?;
                let formatted =
                    r.format_chat_prompt_with_date(user_prompt, thought_stub, chat_date);
                tok.encode(&formatted)
                    .map_err(|e| ExtRuntimeError::Validation(e.to_string()))
            }
            Self::Raon(r) => {
                let tok = r.tokenizer().ok_or_else(|| {
                    ExtRuntimeError::Validation("pack missing tokenizer.json".into())
                })?;
                let formatted = r.format_chat_prompt(user_prompt, thought_stub);
                tok.encode(&formatted)
                    .map_err(|e| ExtRuntimeError::Validation(e.to_string()))
            }
        }
    }

    /// Evaluate one logit row per prompt token in sequence order.
    pub fn eval_prompt_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        match self {
            Self::Gemma4(r) => r.eval_prompt_logits(prompt_ids),
            Self::QwenLlama(r) => r.eval_prompt_logits(prompt_ids),
            Self::Raon(r) => r.eval_prompt_logits(prompt_ids),
        }
    }

    /// Prefill `prompt_ids` and compute logits only at the final token position, returning
    /// `(last_logits, prefill_ms, prefill_npu_ms)`.
    pub fn eval_last_logits(&mut self, prompt_ids: &[u32]) -> Result<(Vec<f32>, f64, f64)> {
        match self {
            Self::Gemma4(r) => r.eval_last_logits(prompt_ids),
            Self::QwenLlama(r) => r.eval_last_logits(prompt_ids),
            Self::Raon(r) => r.eval_last_logits(prompt_ids),
        }
    }

    pub fn generate_ids(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
    ) -> Result<PackGenReport> {
        match self {
            Self::Gemma4(r) => r.generate_ids(prompt_ids, max_new_tokens, stop_on_eos),
            Self::QwenLlama(r) => r.generate_ids(prompt_ids, max_new_tokens, stop_on_eos),
            Self::Raon(r) => r.generate_ids(prompt_ids, max_new_tokens, stop_on_eos),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::pack_qwen::tests::{
        SynthEntry, TempPack, build_synthetic_i8_mxq, write_synthetic_pack,
    };
    use serde_json::json;

    #[test]
    fn top5_logits_matches_stable_sort_bit_for_bit() {
        let check = |xs: &[f32]| {
            let mut expected: Vec<_> = xs.iter().copied().enumerate().collect();
            expected.sort_by(|a, b| b.1.total_cmp(&a.1));
            expected.truncate(5);
            let top = top5_logits(xs);
            assert_eq!(top.len(), expected.len());
            for ((id, x), (want_id, y)) in top.into_iter().zip(expected) {
                assert_eq!((id, x.to_bits()), (want_id, y.to_bits()));
            }
        };
        let special = [
            -0.0, 0.0, -f32::NAN, f32::NEG_INFINITY, 0.0, -0.0, f32::INFINITY,
            f32::from_bits(0x7fc0_0042), f32::NAN, f32::INFINITY,
        ];
        for n in 0..=special.len() {
            check(&special[..n]);
        }
        check(&[1.0; 32]);
        let scores: Vec<_> = (0..131_072).map(|i| ((i * 79) % 997) as f32).collect();
        check(&scores);
    }

    #[test]
    fn run_i8_into_a8_o8_matches_main_mul_order_bit_exact() {
        let q = 37i8;
        let scale = 0.31f32;
        let inv_ratio = 0.7f32;
        assert_ne!(
            ((f32::from(q) * scale) * inv_ratio).to_bits(),
            (f32::from(q) * (scale * inv_ratio)).to_bits(),
        );

        let oc = ARIES_TILE_OC;
        let scales = [scale, 0.3].repeat(oc / 2);
        let params = PostMacParam {
            bias_i24: i32::from(q),
            mult_pos: 1,
            mult_neg: 1,
            shift_lo: 0,
            shift_hi: 0,
            base_shift_hw: 7, // Unity requantization yields q from the bias.
        };
        // 64 * 8192 MACs reaches the threshold for parallel execution.
        for ic in [1, 8_192] {
            let sim = CpuSimLinear {
                w_q: vec![0; oc * ic],
                params: vec![params; oc],
                oc,
                ic,
                out_is_16: false,
            };
            let x_q = vec![0; ic];
            for out_scales in [scales.as_slice(), &scales[..1]] {
                let mut output = [f32::NAN; ARIES_TILE_OC];
                sim.run_i8_into(&x_q, out_scales, inv_ratio, &mut output);
                for (o, value) in output.into_iter().enumerate() {
                    let os = out_scales.get(o).copied().unwrap_or(scale);
                    let expected = (f32::from(q) * os) * inv_ratio;
                    assert_eq!(value.to_bits(), expected.to_bits(), "ic={ic}, output={o}");
                }
            }
        }
    }

    #[test]
    fn synthetic_a8_pack_cpu_sim_logits_match_main_bits() {
        let input = [0.3, -0.13, 0.25, -0.08];
        let scales = [0.31, 0.23, 0.17, 0.13];
        let channels = input.len();
        let mut weights = [0; ARIES_TILE_IC * ARIES_TILE_OC];
        for c in 0..channels {
            weights[c * ARIES_TILE_OC + c] = 1;
        }
        let mut params = [0; 512];
        params[192..192 + channels].fill(1);
        params[320..320 + channels].fill(1);
        params[496] = 7;
        let mxq = build_synthetic_i8_mxq(channels, channels, &weights, &params, &scales);
        let pack = build_synthetic_mxqpack_entries(&[("lm_head.mxq", mxq)], false);
        let backend = PackBackend::CpuSim;
        let proj = load_sharded_proj(
            &pack,
            "lm_head",
            &backend,
            None,
            &mut BankAllocator::new(1),
            None,
            true,
        )
        .unwrap();
        let mut output = [f32::NAN; 4];
        run_sharded_proj::<false>(
            &proj,
            &input,
            &backend,
            None,
            None,
            1000,
            &mut output,
            &mut 0,
        )
        .unwrap();
        // Captured from the same projection on origin/main at ab0af09.
        assert_eq!(
            output.map(f32::to_bits),
            [0x413c_f9db, 0xc072_e149, 0x40ac_fdf4, 0xbfa9_ba5f],
        );
    }

    #[test]
    fn fwht_involution_and_gemma4_primitives() {
        assert_eq!(hadamard_block_for_dim(256, 192), 128);
        assert_eq!(hadamard_block_for_dim(256, usize::MAX), 256);
        let mut v: Vec<f32> = (0..256).map(|i| (i as f32 * 0.17).sin()).collect();
        let orig = v.clone();
        fwht_blocks_inplace(&mut v, 2048);
        fwht_blocks_inplace(&mut v, 2048);
        let err = v
            .iter()
            .zip(orig.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-5, "FWHT involution err={err}");

        let mut sc = vec![60.0f32, -60.0, 0.0];
        softcap_inplace(&mut sc, 30.0);
        assert!((sc[0] - 30.0 * 2.0f32.tanh()).abs() < 1e-5);
        assert!((sc[1] + 30.0 * 2.0f32.tanh()).abs() < 1e-5);
        assert_eq!(sc[2], 0.0);

        let rt = RopeTable::new(4, 128, 1_000_000.0, Some(0.25)).unwrap();
        assert_eq!(rt.rot_pairs, 16);
        let mut x = vec![1.0f32; 128];
        rt.apply_inplace(&mut x, 2);
        // Unrotated tail dimensions must remain untouched
        assert_eq!(x[16], 1.0);
        assert_eq!(x[64 + 16], 1.0);
        assert!((x[0] - 1.0).abs() > 1e-3);
    }

    #[test]
    fn arena_bytes_rejects_padding_and_a16_scaling_overflow() {
        assert_eq!(checked_arena_bytes(65, 1, "arena").unwrap(), 128);
        assert_eq!(checked_arena_bytes(65, 2, "arena").unwrap(), 256);
        for (elems, scale) in [(usize::MAX, 1), (usize::MAX / 2, 2)] {
            assert!(matches!(
                checked_arena_bytes(elems, scale, "arena"),
                Err(ExtRuntimeError::Validation(message)) if message == "arena: dimension overflow"
            ));
        }
    }

    #[test]
    fn gemma4_load_rejects_overflowing_config_dimensions() {
        let config = json!({
            "model_name": "synthetic-gemma4",
            "hidden_size": 64, "intermediate_size": 64, "vocab_size": 64,
            "num_hidden_layers": 1, "use_double_wide_mlp": true,
            "layer_types": ["sliding_attention"], "num_kv_shared_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "num_global_key_value_heads": 1,
            "head_dim": 32, "global_head_dim": 64,
            "sliding_window": 4, "sliding_rope_theta": 10_000.0,
            "full_rope_theta": 1_000_000.0, "full_partial_rotary_factor": 0.25,
            "rms_norm_eps": 1e-6, "final_logit_softcapping": 30.0,
        });
        for (field, value, expected) in [
            ("intermediate_size", usize::MAX / 2 + 1, "double-wide MLP"),
            ("intermediate_size", usize::MAX / 4 + 1, "gate/up"),
            ("num_attention_heads", usize::MAX / 2, "query dimension"),
            ("num_attention_heads", usize::MAX / 32, "attention output"),
            ("num_key_value_heads", usize::MAX / 2, "key/value dimension"),
            ("num_key_value_heads", usize::MAX / 32, "QKV projection"),
            ("num_key_value_heads", usize::MAX / 64, "QKV projection"),
            ("hidden_size", usize::MAX, "input arena"),
            ("vocab_size", usize::MAX, "output arena"),
        ] {
            let mut config = config.clone();
            config[field] = json!(value);
            let pack = write_synthetic_pack(ArchFamily::Gemma4, config, 0, &[]);
            let opts = PackLlmOptions {
                backend: PackBackend::Mock,
                ..PackLlmOptions::default()
            };
            let error = Gemma4PackRunner::load(&pack.0, opts).err();
            assert!(
                matches!(
                    &error,
                    Some(ExtRuntimeError::Validation(message))
                        if message.contains(expected) && message.contains("overflow")
                ),
                "{field}={value}: expected {expected}, got {error:?}"
            );
        }
    }

    fn assert_f32_bits(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(actual.to_bits(), expected.to_bits(), "lane {i}");
        }
    }

    // Decode one token row using the grouped Q8 layout from main at 2f87b3b1.
    fn grouped_q8_row(
        data: &[u8],
        scales: &[f32],
        row_cols: usize,
        group_cols: usize,
        token_id: usize,
        scale_mul: f32,
    ) -> Vec<f32> {
        let n_rows = data.len() / row_cols;
        let r = token_id % n_rows;
        let gpr = row_cols / group_cols;
        let q_row = &data[r * row_cols..(r + 1) * row_cols];
        let s_row = &scales[r * gpr..(r + 1) * gpr];
        q_row
            .iter()
            .enumerate()
            .map(|(i, &q)| f32::from(q as i8) * (s_row[i / group_cols] * scale_mul))
            .collect()
    }

    fn gemma4_test_projection(name: &str, input: usize, output: usize) -> SynthEntry {
        let input_tiles = input.div_ceil(ARIES_TILE_IC);
        let output_tiles = output.div_ceil(ARIES_TILE_OC);
        let mut weights = vec![0; input_tiles * output_tiles * ARIES_TILE_IC * ARIES_TILE_OC];
        let mut params = vec![0; output_tiles * 512];
        let seed: usize = name.bytes().map(usize::from).sum();
        let mut scales = Vec::with_capacity(output);
        for row in 0..output {
            let tile = row / ARIES_TILE_OC;
            let lane = row % ARIES_TILE_OC;
            let first = (5 * row + row / input + seed) % input;
            let second = (first + 3 + row % 11) % input;
            for (col, weight) in [(first, 1u8), (second, 0xff)] {
                let block = tile * input_tiles + col / ARIES_TILE_IC;
                let offset = (block * ARIES_TILE_IC + col % ARIES_TILE_IC) * ARIES_TILE_OC + lane;
                weights[offset] = weight;
            }
            // Requantize the difference of two int8 values with a factor of 1/2.
            params[tile * 512 + 256 + lane] = 0x80;
            params[tile * 512 + 384 + lane] = 0x80;
            params[tile * 512 + 496] = 23;
            scales.push(0.03125 + row as f32 * 0.00025);
        }
        SynthEntry::mxq(
            format!("{name}.mxq"),
            build_synthetic_i8_mxq(input, output, &weights, &params, &scales),
        )
    }

    /// Synthetic 4-layer Gemma 4 E2B-style pack: PLE, KV-shared layers, sliding + full attention,
    /// double-wide MLP and Hadamard prep. Returns the pack plus the raw Q8 embedding tables.
    fn gemma4_ple_test_pack() -> (TempPack, Vec<u8>, Vec<f32>, Vec<u8>, Vec<f32>) {
        const HIDDEN: usize = 64;
        const PLE_DIM: usize = 32;
        const LAYERS: usize = 4;
        const VOCAB: usize = 64;
        const PLE_VOCAB: usize = 19;
        const HEADS: usize = 2;
        const INTER: usize = 64;
        const SLIDING_HEAD_DIM: usize = 32;
        const FULL_HEAD_DIM: usize = 64;
        const HADAMARD_BLOCK: usize = 16;
        const SLIDING_WINDOW: usize = 3;

        let config = json!({
            "model_name": "synthetic-gemma4-e2b",
            "hidden_size": HIDDEN, "intermediate_size": INTER, "vocab_size": VOCAB,
            "num_hidden_layers": LAYERS, "use_double_wide_mlp": true,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "num_attention_heads": HEADS, "num_key_value_heads": 1, "num_global_key_value_heads": 1,
            "head_dim": SLIDING_HEAD_DIM, "global_head_dim": FULL_HEAD_DIM, "num_kv_shared_layers": 2,
            "sliding_window": SLIDING_WINDOW, "sliding_rope_theta": 10_000.0,
            "full_rope_theta": 1_000_000.0, "full_partial_rotary_factor": 0.25,
            "hidden_size_per_layer_input": PLE_DIM, "vocab_size_per_layer_input": PLE_VOCAB,
            "rms_norm_eps": 1e-6, "final_logit_softcapping": 30.0, "eos_token_ids": [1],
        });
        let quantized_bytes = |rows, cols| -> Vec<u8> {
            (0..rows * cols)
                .map(|i| (37 * i + 17 * (i / cols)) as u8)
                .collect()
        };
        let row_scales =
            |rows| -> Vec<f32> { (0..rows).map(|i| 0.002 + i as f32 * 0.00013).collect() };
        let token_data = quantized_bytes(VOCAB, HIDDEN);
        let token_scales = row_scales(VOCAB);
        let ple_rows = PLE_VOCAB * LAYERS;
        let ple_data = quantized_bytes(ple_rows, PLE_DIM);
        let ple_scales = row_scales(ple_rows);
        let norm =
            |name: &str, dim: usize| SynthEntry::tensor(name, vec![dim as u64], &vec![1.0; dim]);
        let mut entries = vec![
            SynthEntry::raw_tensor(
                "embed_tokens",
                HostTensorDtype::Q8,
                vec![VOCAB as u64, HIDDEN as u64],
                token_data.clone(),
            ),
            SynthEntry::tensor("embed_tokens_scales", vec![VOCAB as u64], &token_scales),
            SynthEntry::raw_tensor(
                "embed_tokens_per_layer",
                HostTensorDtype::Q8,
                vec![ple_rows as u64, PLE_DIM as u64],
                ple_data.clone(),
            ),
            SynthEntry::tensor(
                "embed_tokens_per_layer_scales",
                vec![ple_rows as u64],
                &ple_scales,
            ),
            norm("per_layer_projection_norm", PLE_DIM),
            gemma4_test_projection("ple_model_proj", HIDDEN, LAYERS * PLE_DIM),
            norm("final_norm", HIDDEN),
            gemma4_test_projection("lm_head", HIDDEN, VOCAB),
        ];
        for (layer, head_dim) in [SLIDING_HEAD_DIM, FULL_HEAD_DIM]
            .into_iter()
            .cycle()
            .take(LAYERS)
            .enumerate()
        {
            let name = |suffix: &str| format!("layer_{layer:02}_{suffix}");
            let norm = |suffix, dim| norm(&name(suffix), dim);
            let proj = |suffix, input, output| gemma4_test_projection(&name(suffix), input, output);
            let q_dim = HEADS * head_dim;
            let inter = if layer < 2 {
                entries.extend([
                    norm("k_norm", head_dim),
                    proj("qkv_proj", HIDDEN, q_dim + 2 * head_dim),
                ]);
                INTER
            } else {
                entries.push(proj("q_proj", HIDDEN, q_dim));
                2 * INTER
            };
            entries.extend([
                norm("input_layernorm", HIDDEN),
                norm("q_norm", head_dim),
                proj("o_proj", q_dim, HIDDEN),
                norm("post_attention_layernorm", HIDDEN),
                norm("pre_feedforward_layernorm", HIDDEN),
                proj("gate_up_proj", HIDDEN, 2 * inter),
                proj("down_proj", inter, HIDDEN),
                norm("post_feedforward_layernorm", HIDDEN),
                proj("ple_gate", HIDDEN, PLE_DIM),
                proj("ple_proj", PLE_DIM, HIDDEN),
                norm("post_per_layer_input_norm", HIDDEN),
                SynthEntry::tensor(name("layer_scalar"), vec![1], &[1.0 - layer as f32 / 32.0]),
            ]);
        }

        let pack = write_synthetic_pack(ArchFamily::Gemma4, config, HADAMARD_BLOCK, &entries);
        (pack, token_data, token_scales, ple_data, ple_scales)
    }

    /// Overlapped Gemma 4 prefill (PLE, KV-shared layers, sliding window, double-wide MLP,
    /// Hadamard prep) must match sequential batched prefill bit for bit for every chunk size.
    #[test]
    fn gemma4_overlapped_prefill_matches_sequential_bit_for_bit() {
        let (pack, ..) = gemma4_ple_test_pack();
        // Longer than the 3-token sliding window; token 41 wraps the 19-entry PLE vocabulary.
        let prompt = [2u32, 19, 5, 7, 41, 62, 3];
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for (backend, mock_exec_us) in [
            (PackBackend::CpuSim, 0),
            (PackBackend::Mock, 0),
            (PackBackend::Mock, 300),
        ] {
            for lag in [0usize, 1, 3] {
                // Every pass gets a fresh runner, so no pass can read KV written by another.
                let fresh = || {
                    Gemma4PackRunner::load(
                        &pack.0,
                        PackLlmOptions {
                            backend: backend.clone(),
                            max_seq_len: 16,
                            mock_exec_us,
                            prefill_overlap_lag: Some(lag),
                            ..PackLlmOptions::default()
                        },
                    )
                    .unwrap()
                };
                for cap in 1..=prompt.len() {
                    let mut ns = 0u64;
                    let seq_all = fresh()
                        .forward_prompt_batched_chunked::<false>(&prompt, true, &mut ns, cap)
                        .unwrap();
                    let ovl_all = fresh()
                        .forward_prompt_batched_overlap::<false>(&prompt, true, &mut ns, cap)
                        .unwrap();
                    assert_eq!(seq_all.len(), prompt.len());
                    assert_eq!(ovl_all.len(), prompt.len());
                    for (pos, (a, b)) in seq_all.iter().zip(&ovl_all).enumerate() {
                        assert_eq!(bits(a), bits(b), "cap {cap} position {pos}");
                    }
                    let mut seq = fresh();
                    seq.forward_prompt_batched_chunked::<false>(&prompt, false, &mut ns, cap)
                        .unwrap();
                    let mut ovl = fresh();
                    ovl.forward_prompt_batched_overlap::<false>(&prompt, false, &mut ns, cap)
                        .unwrap();
                    assert_eq!(
                        bits(&ovl.scratch.xn),
                        bits(&seq.scratch.xn),
                        "cap {cap} final"
                    );
                    assert_eq!(bits(&seq.scratch.xn), bits(&ovl_all[prompt.len() - 1]));
                }
            }
        }
    }

    /// Batched attention gives the same bits as attending each row on its own, at every SIMD level
    /// the host supports (blocked kernel, or main's per-row loop at the scalar level), for MHA,
    /// GQA and MQA head layouts, head sizes with and without a 16-lane remainder, chunk offsets,
    /// single rows, partial row blocks and key tiles, sliding windows that cover the chunk
    /// (blocked), shift inside it (per-row fallback) or are degenerate, and both the single-thread
    /// and the threaded row split.
    #[test]
    fn blocked_batch_attention_matches_per_row_attention_bit_for_bit() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for level in crate::host_simd::supported_simd_levels() {
            crate::host_simd::with_simd_level(level, || {
                let mut seed = 0x2545_f491_4f6c_dd1du64;
                let mut rnd = move || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
                };
                for (n_heads, n_kv, hd) in [
                    (16, 8, 128),
                    (8, 1, 256),
                    (4, 4, 64),
                    (6, 2, 80),
                    (3, 1, 32),
                    (9, 3, 81),
                ] {
                    for chunk_start in [0usize, 5, 61, 130] {
                        for rows in [1usize, 2, 7, 8, 9, 33, 64, 70] {
                            let seq = chunk_start + rows;
                            let mut kv = FlatKvCache::new(seq + 3, n_kv, hd).unwrap();
                            for pos in 0..seq {
                                let k: Vec<f32> = (0..n_kv * hd).map(|_| rnd()).collect();
                                let v: Vec<f32> = (0..n_kv * hd).map(|_| rnd()).collect();
                                kv.write_pos(pos, &k, &v);
                            }
                            let q_stride = n_heads * hd + 2 * n_kv * hd;
                            let q_rows: Vec<f32> = (0..rows * q_stride).map(|_| rnd()).collect();
                            let q_dim = n_heads * hd;
                            for window in
                                [None, Some(seq), Some(seq + 4), Some(17), Some(0), Some(1)]
                            {
                                let mut got = vec![f32::NAN; rows * q_dim];
                                kv.attend_batch_into(
                                    chunk_start,
                                    rows,
                                    &q_rows,
                                    q_stride,
                                    n_heads,
                                    0.0883,
                                    window,
                                    &mut got,
                                );
                                let mut want = vec![f32::NAN; rows * q_dim];
                                let mut scores = vec![0.0f32; seq];
                                for r in 0..rows {
                                    kv.attend_into(
                                        &q_rows[r * q_stride..r * q_stride + q_dim],
                                        chunk_start + r + 1,
                                        n_heads,
                                        0.0883,
                                        window,
                                        &mut scores,
                                        &mut want[r * q_dim..(r + 1) * q_dim],
                                        false,
                                    );
                                }
                                assert_eq!(
                                    bits(&got),
                                    bits(&want),
                                    "{level:?} heads {n_heads}/{n_kv} hd {hd} start {chunk_start} \
                                     rows {rows} window {window:?}"
                                );
                            }
                        }
                    }
                }
            });
        }
        // The native level once more, with the host pool on, for the threaded row split.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
        };
        for (n_heads, n_kv, hd) in [(16, 8, 128), (9, 3, 81)] {
            for (chunk_start, rows) in [(0usize, 70usize), (130, 64)] {
                let seq = chunk_start + rows;
                let mut kv = FlatKvCache::new(seq + 3, n_kv, hd).unwrap();
                for pos in 0..seq {
                    let k: Vec<f32> = (0..n_kv * hd).map(|_| rnd()).collect();
                    let v: Vec<f32> = (0..n_kv * hd).map(|_| rnd()).collect();
                    kv.write_pos(pos, &k, &v);
                }
                let q_dim = n_heads * hd;
                let q_rows: Vec<f32> = (0..rows * q_dim).map(|_| rnd()).collect();
                for window in [None, Some(17)] {
                    let mut got = vec![f32::NAN; rows * q_dim];
                    kv.attend_batch_into(
                        chunk_start,
                        rows,
                        &q_rows,
                        q_dim,
                        n_heads,
                        0.0883,
                        window,
                        &mut got,
                    );
                    let mut want = vec![f32::NAN; rows * q_dim];
                    let mut scores = vec![0.0f32; seq];
                    for r in 0..rows {
                        kv.attend_into(
                            &q_rows[r * q_dim..(r + 1) * q_dim],
                            chunk_start + r + 1,
                            n_heads,
                            0.0883,
                            window,
                            &mut scores,
                            &mut want[r * q_dim..(r + 1) * q_dim],
                            false,
                        );
                    }
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "threaded hd {hd} window {window:?}"
                    );
                }
            }
        }
    }

    /// `f32_to_bf16` rounds to nearest with ties to even, keeps signs, infinities and NaNs (a NaN
    /// whose payload sits only in the low bits stays a NaN), and every bf16 value survives a
    /// widen and round trip.
    #[test]
    fn f32_to_bf16_rounds_to_nearest_even() {
        let r = |bits: u32| f32_to_bf16(f32::from_bits(bits));
        assert_eq!(r(0x3f80_0000), 0x3f80); // 1.0
        assert_eq!(r(0x3f80_7fff), 0x3f80); // just below the midpoint
        assert_eq!(r(0x3f80_8000), 0x3f80); // tie, even stays
        assert_eq!(r(0x3f81_8000), 0x3f82); // tie, odd rounds up
        assert_eq!(r(0x3f80_8001), 0x3f81); // just above the midpoint
        assert_eq!(r(0xbf81_8000), 0xbf82); // sign kept
        assert_eq!(r(0x0000_0000), 0x0000);
        assert_eq!(r(0x8000_0000), 0x8000);
        assert_eq!(r(0x7f80_0000), 0x7f80);
        assert_eq!(r(0xff80_0000), 0xff80);
        assert_eq!(r(0x7f7f_8000), 0x7f80); // rounds up to +inf
        assert_eq!(r(0xff7f_8000), 0xff80);
        assert_eq!(r(0x0000_8000), 0x0000); // subnormal tie to even
        assert_eq!(r(0x0000_8001), 0x0001);
        assert_eq!(r(0x007f_8000), 0x0080); // into the smallest normal
        for nan in [0x7f80_0001u32, 0x7fc0_0000, 0xff80_0001, 0x7fff_ffff] {
            assert!(f32::from_bits(u32::from(r(nan)) << 16).is_nan(), "{nan:#x}");
        }
        let mut wide = Vec::new();
        for b in 0..=u16::MAX {
            widen_bf16(&[b], &mut wide);
            if !wide[0].is_nan() {
                assert_eq!(f32_to_bf16(wide[0]), b);
            }
        }
    }

    /// Random K/V rows with a few large key channels, as real models have.
    fn compact_test_rows(
        n: usize,
        width: usize,
        hd: usize,
        seed: u64,
    ) -> Vec<(Vec<f32>, Vec<f32>)> {
        let mut x = seed;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
        };
        (0..n)
            .map(|_| {
                let k = (0..width)
                    .map(|i| rnd() * if i % hd % 37 == 5 { 12.0 } else { 1.0 })
                    .collect();
                let v = (0..width).map(|_| rnd()).collect();
                (k, v)
            })
            .collect()
    }

    /// Decode attention with `compact` reads the bf16 copy: at every SIMD level, inline and on the
    /// head-parallel path, each output has the same bits as the `f32` path on a cache holding the
    /// bf16-rounded values, and stays close to the `f32` path on the original values (cosine
    /// >= 0.999 per head). Without `compact` the same cache gives the `f32` path's bits.
    #[test]
    fn compact_kv_decode_matches_f32_kernels_on_rounded_values() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let round = |v: &[f32]| -> Vec<f32> {
            v.iter()
                .map(|&x| f32::from_bits(u32::from(f32_to_bf16(x)) << 16))
                .collect()
        };
        let check = |n_heads: usize, n_kv: usize, hd: usize, seq: usize, parallel: bool| {
            let rows = compact_test_rows(seq, n_kv * hd, hd, 0x51ed_2701 ^ (hd * seq) as u64);
            let mut plain = FlatKvCache::new(seq, n_kv, hd).unwrap();
            let mut rounded = FlatKvCache::new(seq, n_kv, hd).unwrap();
            let mut c = FlatKvCache::new_compact(seq, n_kv, hd).unwrap();
            for (pos, (k, v)) in rows.iter().enumerate() {
                plain.write_pos(pos, k, v);
                rounded.write_pos(pos, &round(k), &round(v));
                c.write_pos(pos, k, v);
            }
            let q: Vec<f32> = compact_test_rows(1, n_heads * hd, hd, 7)[0].1.clone();
            for window in [None, Some(40), Some(seq + 1)] {
                let run = |kv: &FlatKvCache, compact: bool| {
                    let mut out = vec![f32::NAN; n_heads * hd];
                    let mut sc = vec![0.0f32; seq];
                    kv.attend_into(&q, seq, n_heads, 0.0883, window, &mut sc, &mut out, compact);
                    out
                };
                let tag = format!("{n_heads}/{n_kv} hd {hd} seq {seq} {window:?} par {parallel}");
                let got = run(&c, true);
                assert_eq!(bits(&got), bits(&run(&rounded, false)), "{tag}");
                assert_eq!(bits(&run(&c, false)), bits(&run(&plain, false)), "{tag}");
                let want = run(&plain, false);
                assert_ne!(bits(&got), bits(&want), "{tag}: decode must read the copy");
                for h in 0..n_heads {
                    let (x, y) = (&want[h * hd..(h + 1) * hd], &got[h * hd..(h + 1) * hd]);
                    let dot: f64 = x
                        .iter()
                        .zip(y)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum();
                    let nx: f64 = x.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>().sqrt();
                    let ny: f64 = y.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>().sqrt();
                    assert!(dot / (nx * ny) >= 0.999, "{tag} head {h}");
                }
            }
        };
        // Window lengths that are and are not multiples of 4, shorter and longer than one value
        // tile, GQA 2/8/3, an odd head_dim.
        let shapes = [
            (16, 8, 128, 150),
            (8, 1, 256, 67),
            (9, 3, 81, 70),
            (4, 2, 64, 5),
        ];
        for level in crate::host_simd::supported_simd_levels() {
            crate::host_simd::with_simd_level(level, || {
                for (n_heads, n_kv, hd, seq) in shapes {
                    check(n_heads, n_kv, hd, seq, false);
                }
            });
        }
        // The native level with the host pool on, for the head-parallel split.
        for (n_heads, n_kv, hd, seq) in shapes {
            check(n_heads, n_kv, hd, seq, true);
        }
    }

    /// A compact cache that is reused (a new sequence from position 0 over an older, longer one)
    /// or rewound (positions rewritten with different values) decodes with the same bits as a
    /// fresh cache holding only the new values, on both copies.
    #[test]
    fn compact_kv_cache_restart_and_rewind_match_a_fresh_cache() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let (n_heads, n_kv, hd, max_seq) = (16usize, 8usize, 128usize, 256usize);
        let width = n_kv * hd;
        let old: Vec<_> = compact_test_rows(200, width, hd, 11)
            .into_iter()
            .map(|(k, v)| {
                (
                    k.iter().map(|x| x * 30.0).collect(),
                    v.iter().map(|x| x * 30.0).collect(),
                )
            })
            .collect::<Vec<(Vec<f32>, Vec<f32>)>>();
        let new = compact_test_rows(150, width, hd, 23);
        let q = compact_test_rows(1, n_heads * hd, hd, 5)[0].1.clone();
        let mut fresh = FlatKvCache::new_compact(max_seq, n_kv, hd).unwrap();
        let mut reused = FlatKvCache::new_compact(max_seq, n_kv, hd).unwrap();
        let mut rewound = FlatKvCache::new_compact(max_seq, n_kv, hd).unwrap();
        for (pos, (k, v)) in old.iter().enumerate() {
            reused.write_pos(pos, k, v);
            // Positions 0..100 are the new sequence's, 100..200 differ and get rewritten.
            if pos < 100 {
                rewound.write_pos(pos, &new[pos].0, &new[pos].1);
            } else {
                rewound.write_pos(pos, k, v);
            }
        }
        for (pos, (k, v)) in new.iter().enumerate() {
            fresh.write_pos(pos, k, v);
            reused.write_pos(pos, k, v);
            if pos >= 100 {
                rewound.write_pos(pos, k, v);
            }
        }
        let mut scores = vec![0.0f32; max_seq];
        for seq in [10usize, 64, 101, 110, 150] {
            for window in [None, Some(40)] {
                for compact in [true, false] {
                    let run = |kv: &FlatKvCache, sc: &mut Vec<f32>| {
                        let mut out = vec![f32::NAN; n_heads * hd];
                        kv.attend_into(&q, seq, n_heads, 0.0883, window, sc, &mut out, compact);
                        bits(&out)
                    };
                    let want = run(&fresh, &mut scores);
                    let tag = format!("seq {seq} {window:?} compact {compact}");
                    assert_eq!(run(&reused, &mut scores), want, "restart {tag}");
                    assert_eq!(run(&rewound, &mut scores), want, "rewind {tag}");
                }
            }
        }
    }

    /// Batched prefill attention never reads the compact copy: a compact cache gives the same
    /// bits as a plain one at every SIMD level.
    #[test]
    fn compact_kv_cache_leaves_batched_prefill_unchanged() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for level in crate::host_simd::supported_simd_levels() {
            crate::host_simd::with_simd_level(level, || {
                let (n_heads, n_kv, hd) = (8usize, 2usize, 80usize);
                let (chunk_start, rows) = (37usize, 70usize);
                let seq = chunk_start + rows;
                let mut f = FlatKvCache::new(seq + 3, n_kv, hd).unwrap();
                let mut c = FlatKvCache::new_compact(seq + 3, n_kv, hd).unwrap();
                for (pos, (k, v)) in compact_test_rows(seq, n_kv * hd, hd, 3).iter().enumerate() {
                    f.write_pos(pos, k, v);
                    c.write_pos(pos, k, v);
                }
                let q_dim = n_heads * hd;
                let q_rows = compact_test_rows(rows, q_dim, hd, 9)
                    .into_iter()
                    .flat_map(|(_, v)| v)
                    .collect::<Vec<f32>>();
                for window in [None, Some(17)] {
                    let run = |kv: &FlatKvCache| {
                        let mut out = vec![f32::NAN; rows * q_dim];
                        kv.attend_batch_into(
                            chunk_start,
                            rows,
                            &q_rows,
                            q_dim,
                            n_heads,
                            0.0883,
                            window,
                            &mut out,
                        );
                        bits(&out)
                    };
                    assert_eq!(run(&c), run(&f), "{level:?} window {window:?}");
                }
            });
        }
    }

    /// A compact cache is only made on request; `head_dim` 0 is rejected.
    #[test]
    fn kv_compact_is_off_by_default_and_rejects_zero_head_dim() {
        assert!(!PackLlmOptions::default().kv_compact);
        assert!(FlatKvCache::new(16, 2, 4).unwrap().compact.is_none());
        assert!(
            FlatKvCache::new_compact(16, 2, 4)
                .unwrap()
                .compact
                .is_some()
        );
        assert!(FlatKvCache::new(16, 2, 0).is_err());
        assert!(FlatKvCache::new_compact(16, 2, 0).is_err());
        assert!(FlatKvCache::new_compact(usize::MAX / 2, 4, 4).is_err());
    }

    /// `--kv-compact` keeps prompt processing on the `f32` cache on every path: full prompt
    /// logits, last-position logits and the prefill's top 5 have the same bits with and without
    /// it, for batched prompts, prompts run one token at a time (a decode-only pack) and
    /// one-token prompts, on Qwen3 and on Gemma 4 (KV-shared layers, sliding window).
    #[test]
    fn kv_compact_leaves_prompt_logits_unchanged() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let probe = |runner: &mut PackLlmRunner, prompt: &[u32]| {
            let logits = bits(&runner.eval_prompt_logits(prompt).unwrap());
            let last = bits(&runner.eval_last_logits(prompt).unwrap().0);
            let report = runner.generate_ids(prompt, 4, false).unwrap();
            let top5: Vec<(usize, u32)> = report
                .last_logits_top5
                .iter()
                .map(|&(i, v)| (i, v.to_bits()))
                .collect();
            assert_eq!(report.generated_ids.len(), 4);
            (logits, last, top5)
        };
        for rows in [&[4usize, 8][..], &[][..]] {
            let pack = synthetic_mxqv8_qwen3_pack(rows);
            let run = |kv_compact: bool, prompt: &[u32]| {
                let mock = Arc::new(MockDevice::new());
                TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
                let runner = PackLlmRunner::load(
                    &pack.0,
                    PackLlmOptions {
                        backend: PackBackend::Mock,
                        max_seq_len: 32,
                        kv_compact,
                        ..PackLlmOptions::default()
                    },
                );
                TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
                let mut runner = runner.unwrap();
                mock.set_compute_hook(synthetic_gemm_hook(runner.io_phys().unwrap()));
                probe(&mut runner, prompt)
            };
            for len in [1usize, 2, 21] {
                let prompt: Vec<u32> = (0..len).map(|i| ((i * 37 + 11) % 509) as u32).collect();
                assert_eq!(
                    run(true, &prompt),
                    run(false, &prompt),
                    "rows {rows:?} len {len}"
                );
            }
        }
        let (gemma, ..) = gemma4_ple_test_pack();
        let run = |kv_compact: bool, prompt: &[u32]| {
            let mut runner = PackLlmRunner::load(
                &gemma.0,
                PackLlmOptions {
                    backend: PackBackend::CpuSim,
                    max_seq_len: 16,
                    kv_compact,
                    ..PackLlmOptions::default()
                },
            )
            .unwrap();
            probe(&mut runner, prompt)
        };
        for prompt in [&[2u32, 19, 5, 7, 41, 62, 3][..], &[2u32][..]] {
            assert_eq!(run(true, prompt), run(false, prompt), "gemma {prompt:?}");
        }
    }

    /// The pair schedule runs every host phase of the later chunk after the same phase of the
    /// earlier chunk and runs each overlap exactly once, inside its NPU phase.
    #[test]
    fn prefill_pair_schedule_orders_phases() {
        let log = std::cell::RefCell::new(Vec::<(char, u8, usize)>::new());
        let mut host = |s: &mut u8, k: usize| {
            log.borrow_mut().push(('h', *s, k));
            Ok(())
        };
        let mut stage = |s: &mut u8, k: usize| {
            log.borrow_mut().push(('s', *s, k));
            Ok(())
        };
        let mut npu = |s: &mut u8, k: usize, overlap: Option<OverlapFn<'_>>| {
            log.borrow_mut().push(('n', *s, k));
            if let Some(f) = overlap {
                f()?;
            }
            log.borrow_mut().push(('w', *s, k));
            Ok(())
        };
        let (mut a, mut b) = (0u8, 1u8);
        run_prefill_pair(&mut a, Some(&mut b), 2, 0, &mut host, &mut stage, &mut npu).unwrap();
        let expected = [
            ('h', 0, 0),
            ('s', 0, 0),
            ('n', 0, 0),
            ('h', 1, 0),
            ('s', 1, 0),
            ('w', 0, 0),
            ('n', 1, 0),
            ('h', 0, 1),
            ('s', 0, 1),
            ('w', 1, 0),
            ('n', 0, 1),
            ('h', 1, 1),
            ('s', 1, 1),
            ('w', 0, 1),
            ('n', 1, 1),
            ('h', 0, 2),
            ('w', 1, 1),
            ('h', 1, 2),
        ];
        assert_eq!(log.borrow().as_slice(), &expected);

        log.borrow_mut().clear();
        run_prefill_pair(&mut a, None, 2, 0, &mut host, &mut stage, &mut npu).unwrap();
        let single = [
            ('h', 0, 0),
            ('s', 0, 0),
            ('n', 0, 0),
            ('w', 0, 0),
            ('h', 0, 1),
            ('s', 0, 1),
            ('n', 0, 1),
            ('w', 0, 1),
            ('h', 0, 2),
        ];
        assert_eq!(log.borrow().as_slice(), &single);

        // A failing host phase stops the schedule after its NPU phase completes.
        log.borrow_mut().clear();
        let mut failing_host = |s: &mut u8, k: usize| {
            log.borrow_mut().push(('h', *s, k));
            if *s == 1 && k == 1 {
                Err(ExtRuntimeError::Validation("host phase".into()))
            } else {
                Ok(())
            }
        };
        let err = run_prefill_pair(
            &mut a,
            Some(&mut b),
            3,
            0,
            &mut failing_host,
            &mut stage,
            &mut npu,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("host phase"), "{err}");
        assert_eq!(log.borrow().last(), Some(&('h', 1, 1)));

        // With lag 1 the earlier chunk runs one phase ahead: its NPU phase k overlaps host phase
        // k - 1 of the later chunk.
        log.borrow_mut().clear();
        run_prefill_pair(&mut a, Some(&mut b), 2, 1, &mut host, &mut stage, &mut npu).unwrap();
        let lag1 = [
            ('h', 0, 0),
            ('s', 0, 0),
            ('n', 0, 0),
            ('w', 0, 0),
            ('h', 0, 1),
            ('s', 0, 1),
            ('n', 0, 1),
            ('h', 1, 0),
            ('s', 1, 0),
            ('w', 0, 1),
            ('n', 1, 0),
            ('h', 0, 2),
            ('w', 1, 0),
            ('h', 1, 1),
            ('s', 1, 1),
            ('n', 1, 1),
            ('w', 1, 1),
            ('h', 1, 2),
        ];
        assert_eq!(log.borrow().as_slice(), &lag1);

        // For every lag and phase count, each chunk runs every phase once and in order, and the
        // later chunk's host phase k runs after the earlier chunk's host phase k.
        for n in 0..5usize {
            for lag in 0..7usize {
                log.borrow_mut().clear();
                run_prefill_pair(
                    &mut a,
                    Some(&mut b),
                    n,
                    lag,
                    &mut host,
                    &mut stage,
                    &mut npu,
                )
                .unwrap();
                let log = log.borrow();
                let pos = |e: (char, u8, usize)| log.iter().position(|&x| x == e);
                for id in [0u8, 1] {
                    let hosts: Vec<usize> = log
                        .iter()
                        .filter(|e| e.0 == 'h' && e.1 == id)
                        .map(|e| e.2)
                        .collect();
                    assert_eq!(hosts, (0..=n).collect::<Vec<_>>(), "n={n} lag={lag}");
                    for k in 0..n {
                        let staged = pos(('s', id, k)).expect("stage");
                        let launched = pos(('n', id, k)).expect("npu");
                        let waited = pos(('w', id, k)).expect("wait");
                        let next_host = pos(('h', id, k + 1)).expect("host");
                        assert!(pos(('h', id, k)).unwrap() < staged && staged < launched);
                        assert!(launched < waited && waited < next_host, "n={n} lag={lag}");
                    }
                }
                for k in 0..=n {
                    assert!(pos(('h', 0, k)).unwrap() < pos(('h', 1, k)).unwrap());
                }
            }
        }
    }

    #[test]
    fn ple_borrows_plain_rows_and_preserves_transform_order() {
        let x: Vec<_> = (0..192).map(|i| (i as f32 - 40.5) / 71.0).collect();
        let inv: Vec<_> = (0..64).map(|i| 1.0 / (i + 1) as f32).collect();
        let mut tmp = vec![f32::NAN; x.len()];
        let plain = ple_input(&x, &mut tmp, 64, 1, None);
        assert!(std::ptr::eq(plain, x.as_slice()));
        assert!(tmp.iter().all(|v| v.is_nan()));
        for (block, scale) in [(1, Some(&inv[..])), (16, None), (64, Some(&inv[..]))] {
            let mut expected = x.clone();
            for row in expected.as_chunks_mut::<64>().0 {
                apply_prep_inplace(row, block, scale);
            }
            let got = ple_input(&x, &mut tmp, 64, block, scale);
            assert!(got.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn gemma4_ple_embedding_and_prompt_logits_match_bit_for_bit() {
        const HIDDEN: usize = 64;
        const PLE_DIM: usize = 32;
        const LAYERS: usize = 4;
        const VOCAB: usize = 64;
        const PLE_VOCAB: usize = 19;
        const HADAMARD_BLOCK: usize = 16;

        let (pack, token_data, token_scales, ple_data, ple_scales) = gemma4_ple_test_pack();
        let archive = MxqPackArchive::open(&pack.0).unwrap();
        assert_eq!(
            archive.header().version,
            crate::archive::MXQP_VERSION_EXTENDED
        );
        assert!(archive.has_required_feature(FEATURE_HADAMARD_BLOCK_V1));
        let opts = PackLlmOptions {
            backend: PackBackend::CpuSim,
            max_seq_len: 16,
            ..PackLlmOptions::default()
        };
        let mut eval_runner = Gemma4PackRunner::load(&pack.0, opts.clone()).unwrap();
        assert_eq!(eval_runner.hadamard_blk, HADAMARD_BLOCK);
        assert_eq!(eval_runner.kv_caches.len(), 2);
        assert_eq!(
            eval_runner
                .layers
                .iter()
                .map(|layer| (layer.is_full, layer.is_shared, layer.kv_source))
                .collect::<Vec<_>>(),
            [
                (false, false, 0),
                (true, false, 1),
                (false, true, 0),
                (true, true, 1)
            ]
        );

        let embed_scale = (HIDDEN as f32).sqrt();
        let ple_scale = (PLE_DIM as f32).sqrt();
        let mut token_row = [f32::NAN; HIDDEN];
        for token_id in 0..=VOCAB {
            let expected = grouped_q8_row(
                &token_data,
                &token_scales,
                HIDDEN,
                HIDDEN,
                token_id,
                embed_scale,
            );
            eval_runner
                .embed_tokens
                .decode_row_scaled(token_id, embed_scale, &mut token_row);
            assert_f32_bits(&token_row, &expected);
        }
        let ple_table = eval_runner.embed_ple.as_ref().unwrap();
        let legacy_ple_row = |token_id| {
            grouped_q8_row(
                &ple_data,
                &ple_scales,
                LAYERS * PLE_DIM,
                PLE_DIM,
                token_id,
                ple_scale,
            )
        };
        let mut layer_row = [f32::NAN; PLE_DIM];
        for token_id in 0..=PLE_VOCAB {
            let expected = legacy_ple_row(token_id);
            for (layer, expected) in expected.as_chunks::<PLE_DIM>().0.iter().enumerate() {
                ple_table.decode_row_scaled(
                    (token_id % PLE_VOCAB) * LAYERS + layer,
                    ple_scale,
                    &mut layer_row,
                );
                assert_f32_bits(&layer_row, expected);
            }
        }

        // The prompt exceeds the sliding window and its final token wraps the PLE vocabulary.
        let prompt_ids = [2, 19, 5, 7, 41, 62];
        let logits = eval_runner.eval_prompt_logits(&prompt_ids).unwrap();
        assert_eq!(logits.len(), prompt_ids.len() * VOCAB);
        assert!(logits.iter().all(|value| value.is_finite()));
        let final_logits = &logits[logits.len() - VOCAB..];
        assert_ne!(final_logits, &logits[..VOCAB]);

        let mut expected_ple = legacy_ple_row(prompt_ids[prompt_ids.len() - 1] as usize);
        let projected_layers = eval_runner.scratch.ctx_all.as_chunks::<PLE_DIM>().0;
        for (expected, projected) in expected_ple
            .as_chunks_mut::<PLE_DIM>()
            .0
            .iter_mut()
            .zip(projected_layers)
        {
            let projected = projected.map(|value| value * embed_scale.recip());
            let mut context = [0.0; PLE_DIM];
            rms_norm_into(
                &projected,
                &[1.0; PLE_DIM],
                eval_runner.cfg.rms_norm_eps,
                &mut context,
            );
            for (embedding, context) in expected.iter_mut().zip(context) {
                *embedding = (context + *embedding) * std::f32::consts::FRAC_1_SQRT_2;
            }
        }
        assert_f32_bits(&eval_runner.scratch.tok_ple, &expected_ple);

        let mut generate_runner = Gemma4PackRunner::load(&pack.0, opts).unwrap();
        let report = generate_runner.generate_ids(&prompt_ids, 1, true).unwrap();
        // With one generated token, the scratch logits still hold the final prefill row.
        assert_f32_bits(&generate_runner.scratch.logits, final_logits);
        let (argmax, top_logit) = final_logits
            .iter()
            .copied()
            .enumerate()
            .max_by(|(left_id, left), (right_id, right)| {
                left.total_cmp(right).then_with(|| right_id.cmp(left_id))
            })
            .unwrap();
        assert_eq!(report.generated_ids, [argmax as u32]);
        assert_eq!(
            (
                report.last_logits_top5[0].0,
                report.last_logits_top5[0].1.to_bits()
            ),
            (argmax, top_logit.to_bits())
        );
    }

    #[test]
    fn host_table_q4_and_fp16_rows_match_reference_bits() {
        let fp16_bits: [u16; 16] = [
            0x3c00, 0xc000, 0x3800, 0x8000, 0x0001, 0x7bff, 0x0400, 0xbc00, 0x4200, 0xb400, 0x0000,
            0x8001, 0xc400, 0x4000, 0x3a00, 0x4c00,
        ];
        let entries = [
            SynthEntry::raw_tensor(
                "q4",
                HostTensorDtype::Q4,
                vec![3, 3],
                vec![0x78, 0x0f, 0xd3, 0x5e, 0xa1],
            ),
            SynthEntry::tensor("q4_scales", vec![3], &[0.25, 1.5, 2.0]),
            SynthEntry::raw_tensor(
                "fp16",
                HostTensorDtype::Fp16,
                vec![2, 8],
                fp16_bits.into_iter().flat_map(u16::to_le_bytes).collect(),
            ),
        ];
        let pack = write_synthetic_pack(ArchFamily::Gemma4, json!({}), 0, &entries);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        let q4_expected: &[&[f32]] = &[
            &[-1.0, 0.875, -0.125],
            &[0.0, 2.25, -2.25],
            &[-2.0, 5.0, 1.0],
        ];
        let half_subnormal = f32::from_bits(0x3300_0000);
        let fp16_expected: &[&[f32]] = &[
            &[
                0.5,
                -1.0,
                0.25,
                -0.0,
                half_subnormal,
                32752.0,
                f32::from_bits(0x3800_0000),
                -0.5,
            ],
            &[1.5, -0.125, 0.0, -half_subnormal, -2.0, 1.0, 0.375, 8.0],
        ];
        for (name, expected) in [("q4", q4_expected), ("fp16", fp16_expected)] {
            let table = read_host_table(
                &reader,
                name,
                &format!("{name}_scales"),
                expected[0].len(),
                expected.len(),
            )
            .unwrap();
            let mut actual = vec![f32::NAN; expected[0].len()];
            for (row, &expected_row) in expected.iter().cycle().take(expected.len() + 1).enumerate()
            {
                table.decode_row_scaled(row, 0.5, &mut actual);
                assert_f32_bits(&actual, expected_row);
            }
        }
    }

    /// The nine words of `mxcc_isa::startup::program_loader` for one page on a global core: they
    /// copy a program from `ddr_offset` into instruction memory. Relocation patches words 1 and 6.
    fn program_loader(ddr_offset: u32) -> Vec<u8> {
        [
            (0x2400_0105, 0x1000_0001), // r4 = 4096 bytes a line, r5 = 1 line
            (0x2000_0002, ddr_offset),
            (0x2000_0003, 0x0880_0000),
            (0x0400_0000, 0x0001_0000),
            (0x6800_0040, 0),
            (0x6800_0040, 0),
            (0x0c01_0820, 0xa188_0801), // DDR[r2] -> cluster memory [r3]
            (0x6c00_0000, 0),
            (0x6800_0000, 0x40),
        ]
        .into_iter()
        .flat_map(|(hi, lo): (u32, u32)| (u64::from(hi) << 32 | u64::from(lo)).to_le_bytes())
        .collect()
    }

    /// Build a minimal valid Single-mode MXQv7 shard for `load_sharded_proj` / `shared_io` tests.
    fn build_synthetic_single_mxq(k: u32, n: u32, out_scale: f32) -> Vec<u8> {
        use aries_mxq::{MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};

        let mut out = Vec::new();
        out.extend_from_slice(&MXQ_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes()); // MXQv7
        out.extend_from_slice(&3u32.to_le_bytes()); // aries-rb
        out.extend_from_slice(&0u16.to_le_bytes()); // patch
        out.push(4); // minor
        out.push(1); // major
        out.extend_from_slice(&0u32.to_le_bytes()); // flags
        out.extend_from_slice(&0x0102_0304u32.to_le_bytes()); // model_tag_id
        out.extend_from_slice(&1u32.to_le_bytes()); // 1 build component
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(b"mxcc");
        out.extend_from_slice(b"60610890");

        // @MMA MsgPack: {"info": {"source": "onnx", "layerOrder": ["sg0"], "modelInputList": ["in0"], "modelOutputList": ["out0"]}}
        let mut mp = Vec::new();
        mp.push(0x81);
        mp.push(0xa4);
        mp.extend_from_slice(b"info");
        mp.push(0x84);
        mp.push(0xa6);
        mp.extend_from_slice(b"source");
        mp.push(0xa4);
        mp.extend_from_slice(b"onnx");
        mp.push(0xaa);
        mp.extend_from_slice(b"layerOrder");
        mp.push(0x91);
        mp.push(0xa3);
        mp.extend_from_slice(b"sg0");
        mp.push(0xae);
        mp.extend_from_slice(b"modelInputList");
        mp.push(0x91);
        mp.push(0xa3);
        mp.extend_from_slice(b"in0");
        mp.push(0xaf);
        mp.extend_from_slice(b"modelOutputList");
        mp.push(0x91);
        mp.push(0xa4);
        mp.extend_from_slice(b"out0");

        out.extend_from_slice(b"@MMA");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0x1fe0u32.to_le_bytes());
        out.extend_from_slice(&(mp.len() as u32).to_le_bytes());
        out.extend_from_slice(&mp);
        out.extend_from_slice(&mxq_byte_sum(&mp).to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @BDY (1 bundle)
        out.extend_from_slice(b"@BDY");
        out.extend_from_slice(&1u32.to_le_bytes());

        // @MTA
        out.extend_from_slice(b"@MTA");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @CRE (Single only)
        out.extend_from_slice(b"@CRE");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @IPT (1x1xk at DRAM + 0x0)
        out.extend_from_slice(b"@IPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(b"in0");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&ARIES_DRAM_BASE.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [1u32, 1, k, 1, 1, k, 1, 1, k] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let in_scale = 1.0f32.to_le_bytes();
        out.extend_from_slice(&in_scale);
        out.extend_from_slice(&mxq_byte_sum(&in_scale).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @OPT (1x1xn at DRAM + 0x1000)
        out.extend_from_slice(b"@OPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(b"out0");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(ARIES_DRAM_BASE + 0x1000).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [1u32, 1, n, 1, 1, n, 1, 1, n] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let out_sc = out_scale.to_le_bytes();
        out.extend_from_slice(&out_sc);
        out.extend_from_slice(&mxq_byte_sum(&out_sc).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @SQL (0)
        out.extend_from_slice(b"@SQL");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @BIN (1 weights blob + 1 IMEM bootstrap blob)
        out.extend_from_slice(b"@BIN");
        out.extend_from_slice(&2u32.to_le_bytes());
        let weights = vec![0x2Au8; 256];
        out.extend_from_slice(&0xFF4Cu32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(ARIES_DRAM_BASE + 0x2000).to_le_bytes());
        out.extend_from_slice(&(weights.len() as u64).to_le_bytes());
        out.extend_from_slice(&weights);
        out.extend_from_slice(&mxq_byte_sum(&weights).to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        let imem = vec![0x01u8; 72];
        out.extend_from_slice(&0xFF14u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0x1_0080_0000u64.to_le_bytes());
        out.extend_from_slice(&(imem.len() as u64).to_le_bytes());
        out.extend_from_slice(&imem);
        out.extend_from_slice(&mxq_byte_sum(&imem).to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @RMI (0)
        out.extend_from_slice(b"@RMI");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @CAD (0)
        out.extend_from_slice(b"@CAD");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @RLC (1 region)
        out.extend_from_slice(b"@RLC");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&ARIES_DRAM_BASE.to_le_bytes());
        out.extend_from_slice(&0x4000u64.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        out
    }

    /// Build an in-memory `.mxqpack` containing arbitrary named `MxqSubgraph` entries.
    fn build_synthetic_mxqpack_entries(
        entries: &[(&str, Vec<u8>)],
        declare_a16: bool,
    ) -> MxqPackArchive {
        let features: &[&str] = if declare_a16 {
            &[FEATURE_A16_S8S8_V1]
        } else {
            &[]
        };
        build_synthetic_mxqpack_with(entries, features, None)
    }

    /// [`build_synthetic_mxqpack_entries`] with explicit `required_features` (and their header
    /// flags) and an optional `xylo_quant` section.
    fn build_synthetic_mxqpack_with(
        entries: &[(&str, Vec<u8>)],
        features: &[&str],
        xylo_quant: Option<crate::schema::XyloQuant>,
    ) -> MxqPackArchive {
        use crate::archive::{
            BundleEntryMeta, CompressionKind, EntryKind, FLAG_HAS_A16_ACTIVATIONS,
            FLAG_HAS_XYLO_EXT, MXQP_MAGIC, MXQP_VERSION, MXQP_VERSION_EXTENDED, MxqPackManifest,
            PAYLOAD_ALIGN, StreamChunkTable, TOC_ENTRY_SIZE, TocEntry, hex_encode, sha256_bytes,
        };
        use crate::schema::{XyloArch, XyloExt};

        fn align(v: u64, a: u64) -> u64 {
            v.div_ceil(a) * a
        }

        let mut spans: Vec<(TocEntry, u64, Vec<u8>)> = Vec::new();
        let mut entry_metas: Vec<BundleEntryMeta> = Vec::new();
        let mut rel = 0u64;
        for (idx, (name, raw)) in entries.iter().enumerate() {
            let rel_off = align(rel, PAYLOAD_ALIGN);
            let raw_sha = sha256_bytes(raw);
            let raw_crc = crc32fast::hash(raw);
            spans.push((
                TocEntry {
                    entry_id: idx as u32,
                    kind: EntryKind::MxqSubgraph,
                    compression: CompressionKind::None,
                    file_offset: 0,
                    stored_len: raw.len() as u64,
                    raw_len: raw.len() as u64,
                    stored_crc32: raw_crc,
                    raw_crc32: raw_crc,
                    raw_sha256: raw_sha,
                },
                rel_off,
                raw.clone(),
            ));
            entry_metas.push(BundleEntryMeta {
                toc_index: idx as u32,
                name: (*name).to_string(),
                kind: EntryKind::MxqSubgraph,
                dtype: None,
                shape: Vec::new(),
                compression: CompressionKind::None,
                raw_len: raw.len() as u64,
                stored_len: raw.len() as u64,
                crc32: raw_crc,
                sha256: hex_encode(&raw_sha),
                chunk_range: None,
                npu_ddr_addr: None,
            });
            rel = rel_off + raw.len() as u64;
        }

        let mut arch = XyloArch::new(ArchFamily::Gemma4);
        arch.extra.insert(
            "compiler_commit".into(),
            serde_json::Value::String("6061089".into()),
        );
        let (version, flags, required_features) = if features.is_empty() {
            (MXQP_VERSION, FLAG_HAS_XYLO_EXT, Vec::new())
        } else {
            let mut flags = FLAG_HAS_XYLO_EXT;
            if features.contains(&FEATURE_A16_S8S8_V1) {
                flags |= FLAG_HAS_A16_ACTIVATIONS;
            }
            if features.contains(&FEATURE_BATCHED_GEMM_V1) {
                flags |= crate::archive::FLAG_HAS_BATCHED_PREFILL;
            }
            (
                MXQP_VERSION_EXTENDED,
                flags,
                features.iter().map(|f| (*f).to_string()).collect(),
            )
        };
        let manifest = MxqPackManifest {
            format_version: version,
            bundle_name: "shard-align-test".into(),
            default_chunk_bytes: 64 * 1024 * 1024,
            xylo_ext: XyloExt {
                xylo_arch: Some(arch),
                xylo_quant,
                ..XyloExt::default()
            },
            entries: entry_metas,
            stream_chunks: StreamChunkTable {
                max_chunk_bytes: 64 * 1024 * 1024,
                chunks: Vec::new(),
            },
            expert_table: None,
            required_features,
        };

        let mb = serde_json::to_vec(&manifest).expect("manifest json");
        let toc_off = align(64 + mb.len() as u64, 8);
        let toc_bytes = (spans.len() * TOC_ENTRY_SIZE) as u64;
        let payload_off = align(toc_off + toc_bytes, PAYLOAD_ALIGN);
        for (te, rel_off, _) in &mut spans {
            te.file_offset = payload_off + *rel_off;
        }
        let total_size = payload_off + rel;

        let mut buf = vec![0u8; total_size as usize];
        buf[64..64 + mb.len()].copy_from_slice(&mb);
        for (i, (te, _, bytes)) in spans.iter().enumerate() {
            let o = toc_off as usize + i * TOC_ENTRY_SIZE;
            buf[o..o + 4].copy_from_slice(&te.entry_id.to_le_bytes());
            buf[o + 4..o + 6].copy_from_slice(&0u16.to_le_bytes()); // MxqSubgraph
            buf[o + 6..o + 8].copy_from_slice(&0u16.to_le_bytes()); // None
            buf[o + 8..o + 16].copy_from_slice(&te.file_offset.to_le_bytes());
            buf[o + 16..o + 24].copy_from_slice(&te.stored_len.to_le_bytes());
            buf[o + 24..o + 32].copy_from_slice(&te.raw_len.to_le_bytes());
            buf[o + 32..o + 36].copy_from_slice(&te.stored_crc32.to_le_bytes());
            buf[o + 36..o + 40].copy_from_slice(&te.raw_crc32.to_le_bytes());
            buf[o + 40..o + 72].copy_from_slice(&te.raw_sha256);
            let po = te.file_offset as usize;
            buf[po..po + bytes.len()].copy_from_slice(bytes);
        }

        let mut hdr = [0u8; 64];
        hdr[0..4].copy_from_slice(&MXQP_MAGIC);
        hdr[4..6].copy_from_slice(&version.to_le_bytes());
        hdr[6..8].copy_from_slice(&flags.to_le_bytes());
        hdr[0x08..0x10].copy_from_slice(&64u64.to_le_bytes());
        hdr[0x10..0x18].copy_from_slice(&(mb.len() as u64).to_le_bytes());
        hdr[0x18..0x1C].copy_from_slice(&crc32fast::hash(&mb).to_le_bytes());
        hdr[0x1C..0x20].copy_from_slice(&(spans.len() as u32).to_le_bytes());
        hdr[0x20..0x28].copy_from_slice(&toc_off.to_le_bytes());
        hdr[0x28..0x30].copy_from_slice(&payload_off.to_le_bytes());
        hdr[0x30..0x38].copy_from_slice(&total_size.to_le_bytes());
        let h_crc = crc32fast::hash(&hdr[0x00..0x3C]);
        hdr[0x3C..0x40].copy_from_slice(&h_crc.to_le_bytes());
        buf[0..64].copy_from_slice(&hdr);

        MxqPackArchive::from_bytes(buf).expect("parse synthetic mxqpack")
    }

    #[test]
    fn allocator_restore_moves_forward_only() {
        let mut alloc = BankAllocator::new(4);
        let point = LoadPoint {
            base_name: "layer_00_o_proj".into(),
            cursors: vec![4 << 20, 2 << 20, 2 << 20, 2 << 20],
            rr: 1,
            digest: String::new(),
        };
        alloc.restore(&point).unwrap();
        assert_eq!(alloc.cursors, point.cursors);
        assert_eq!(alloc.rr, 1);
        let behind = LoadPoint {
            cursors: vec![1 << 20, 2 << 20, 2 << 20, 2 << 20],
            ..point.clone()
        };
        assert!(alloc.restore(&behind).is_err());
        let wrong_banks = LoadPoint {
            cursors: vec![8 << 20; 2],
            ..point
        };
        assert!(alloc.restore(&wrong_banks).is_err());
    }

    #[test]
    fn placement_recording_stops_when_the_recorded_load_panics() {
        let res = std::panic::catch_unwind(|| record_placement(|| panic!("load panicked")));
        assert!(res.is_err());
        assert!(PLACEMENT.with(|p| p.borrow().is_none()));
        let ((), trace) = record_placement(|| ());
        assert!(trace.loads.is_empty() && trace.arena.is_none());
    }

    #[test]
    fn placement_digest_fields_are_length_prefixed() {
        use sha2::Digest;
        let mut a = <sha2::Sha256 as Digest>::new();
        digest_field(&mut a, b"ab");
        digest_field(&mut a, b"c");
        let mut b = <sha2::Sha256 as Digest>::new();
        digest_field(&mut b, b"a");
        digest_field(&mut b, b"bc");
        assert_ne!(a.finalize(), b.finalize());
    }

    #[test]
    fn placement_recorder_captures_arena_and_load_points() {
        let mock = Arc::new(MockDevice::new());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        let (res, trace) = record_placement(|| {
            let mut alloc = BankAllocator::new(4);
            SharedIoArena::new(&dev, &mut alloc, 65_536, 524_288, true, true).map(|_| ())
        });
        res.unwrap();
        assert_eq!(
            trace.arena,
            Some(ArenaArgs {
                max_in: 65_536,
                max_out: 524_288,
                use_mmap_imem: true,
                shared_io: true,
            })
        );
        assert!(trace.loads.is_empty());
        // Recording is off outside `record_placement`.
        let (_, empty) = record_placement(|| ());
        assert_eq!(empty, PlacementTrace::default());
    }

    #[test]
    fn io_env_parsers_default_to_one_registration_and_one_thread() {
        assert_eq!(io_pin_parts_from(None), Some(1));
        assert_eq!(io_pin_parts_from(Some("")), Some(1));
        assert_eq!(io_pin_parts_from(Some("0")), None);
        assert_eq!(io_pin_parts_from(Some(" 2 ")), Some(2));
        assert_eq!(io_pin_parts_from(Some("16")), Some(16));
        assert_eq!(io_pin_parts_from(Some("17")), Some(1));
        assert_eq!(io_pin_parts_from(Some("x")), Some(1));
        assert_eq!(io_dma_threads_from(None), 1);
        assert_eq!(io_dma_threads_from(Some("2")), 2);
        assert_eq!(io_dma_threads_from(Some("4")), 4);
        assert_eq!(io_dma_threads_from(Some("8")), 1);
        assert_eq!(io_dma_threads_from(Some("0")), 1);
    }

    #[test]
    fn default_arena_pins_use_one_registration_above_the_poll_threshold() {
        let mock = Arc::new(MockDevice::new());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 4 << 20, 4 << 20, false, true).unwrap();
        io.pin_parts = io_pin_parts_from(None);
        assert_eq!(io.in_buf_for_len(786_432).unwrap().pinned_chunk_count(), 1);
        assert_eq!(
            io.out_buf_for_len(524_288).unwrap().0.pinned_chunk_count(),
            1
        );
        assert_eq!(io.in_buf_for_len(4096).unwrap().pinned_chunk_count(), 1);
        io.pin_parts = None;
        assert_eq!(io.in_buf_for_len(262_144).unwrap().pinned_chunk_count(), 4);
    }

    #[test]
    fn arena_dma_panic_is_returned_for_the_caller_to_poison_the_arena() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let len = 786_432usize;
        let addr = dev.alloc_ddr(len as u64, 12, None).unwrap();
        let buf =
            PinnedHostBuffer::new_split_or_retain(dev.clone(), len, DmaDirection::ToDevice, 2)
                .map_err(|b| b.1)
                .unwrap();
        assert_eq!(buf.pinned_chunk_count(), 2);
        // One job runs and then the runner panics: the guard hands the panic back instead of
        // unwinding past the caller's mark_aborted.
        let err = guard_arena_dma(|| {
            buf.write_to_npu_with(addr, len, &|_, job| {
                job(1);
                panic!("job 0 panicked");
            })
        })
        .unwrap_err();
        assert!(matches!(err, ArenaDmaError::Panic(_)));
        assert!(!buf.is_pinned());
        assert!(err.to_string().contains("job 0 panicked"), "{err}");
        let resumed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| err.resume_panic()));
        assert!(resumed.is_err());
        // A plain DMA error stays an error and resume_panic returns.
        let err = guard_arena_dma(|| buf.write_to_npu(u64::MAX - 100, len)).unwrap_err();
        assert!(matches!(err, ArenaDmaError::Dma(_)));
        err.resume_panic();
    }

    fn word(hi: u32, lo: u32) -> [u8; 8] {
        let mut w = [0u8; 8];
        w[..4].copy_from_slice(&lo.to_le_bytes());
        w[4..].copy_from_slice(&hi.to_le_bytes());
        w
    }

    #[test]
    fn second_slot_copies_may_differ_only_in_movi_addresses() {
        ALLOW_IMEM_HANDOFF.with(|f| f.set(true));
        let stream = |a: u32, b: u32, c: u32| {
            [
                word(0x2000_0015, a),
                word(0x2400_0042, b),
                word(0x0c00_0000, c),
            ]
            .concat()
        };
        let orig = stream(0x100, 0x200, 0x300);
        ensure_movi_only_diff("same", &orig, &orig).unwrap();
        ensure_movi_only_diff("movi", &orig, &stream(0x900, 0x200, 0x300)).unwrap();
        ensure_movi_only_diff("movi pair", &orig, &stream(0x100, 0x777, 0x300)).unwrap();
        let err = ensure_movi_only_diff("dma", &orig, &stream(0x100, 0x200, 0x301)).unwrap_err();
        assert!(err.to_string().contains("opcode 0x0c"), "{err}");
        let mut hi = orig.clone();
        hi[4] ^= 1;
        assert!(ensure_movi_only_diff("hi", &orig, &hi).is_err());
        assert!(ensure_movi_only_diff("len", &orig, &orig[..16]).is_err());
    }

    #[test]
    fn packed_windows_map_all_banks_and_reject_missing_ones() {
        for banks in [4, 8] {
            let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::with_ddr_banks(banks as u32));
            let mut alloc = BankAllocator::new(banks);
            let mut windows = [None; ARIES_MAX_DDR_BANKS];
            let mut held = Vec::new();
            for b in 0..banks {
                let region = alloc.alloc(&dev, 4096).unwrap();
                let base = ARIES_DRAM_BASE + b as u64 * BANK_STRIDE;
                assert_eq!(region.phy_addr() >> 32, base >> 32);
                windows[b] = Some((region.phy_addr(), 4096, 4096));
                let (start, end) = traced_ddr_extent(
                    8 + b as u8, Some(4096), Some(64), Some(64), Some(64),
                ).unwrap().unwrap();
                assert_eq!((start, end), (base + 4096, base + 8192));
                assert_eq!(translate_multibank_addr(start + 17, &windows).unwrap(), region.phy_addr() + 17);
                assert!(translate_multibank_addr(end, &windows).is_err());
                held.push(region);
            }
            let outside = ARIES_DRAM_BASE + banks as u64 * BANK_STRIDE;
            assert!(translate_multibank_addr(outside + 4096, &windows).is_err());
        }
    }

    #[test]
    fn redirected_relocation_matches_the_in_out_redirect_form() {
        use aries_mxq::RelocPatch;
        let base = ARIES_DRAM_BASE;
        let rg = RelocGroup {
            regions: Vec::new(),
            patches: vec![
                RelocPatch {
                    base_addr: base,
                    offset_lists: [vec![0], vec![2], vec![]],
                },
                RelocPatch {
                    base_addr: base + 0x4_0000,
                    offset_lists: [vec![1], vec![], vec![2]],
                },
                RelocPatch {
                    base_addr: base + 0x10_0000,
                    offset_lists: [vec![3], vec![], vec![]],
                },
            ],
            target_blobs: Vec::new(),
        };
        let blob: Vec<u8> = [
            word(0x2000_0001, 0x0000_0000),
            word(0x2000_0002, 0x0004_0000),
            word(0x0c00_0000, 0x0000_0101),
            word(0x2000_0003, 0x0010_0000),
        ]
        .concat();
        let mut windows = [None; ARIES_MAX_DDR_BANKS];
        windows[0] = Some((base + 0x80_0000, 0, 0x100_0000));
        let (inr, outr) = (
            (base, base + 0x20_0000),
            (base + 0x4_0000, base + 0x30_0000),
        );
        let mut a = blob.clone();
        apply_reloc_regions_multibank(&mut a, &rg, &windows, Some(inr), Some(outr)).unwrap();
        let mut b = blob.clone();
        apply_reloc_redirected(&mut b, &rg, &windows, &[inr, outr]).unwrap();
        assert_eq!(a, b);
        // An extra redirect moves only the patch with that base.
        let mut c = blob;
        apply_reloc_redirected(
            &mut c,
            &rg,
            &windows,
            &[inr, outr, (base + 0x10_0000, base + 0x50_0000)],
        )
        .unwrap();
        assert_eq!(a[..24], c[..24]);
        assert_ne!(a[24..], c[24..]);
        ensure_movi_only_diff("extra", &a, &c).unwrap();
    }

    #[test]
    fn slot_dma_reuses_pins_past_the_size_limit() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 1 << 20, 1 << 20, false, true).unwrap();
        let (in1, _) = io.add_second_slot(&dev, &mut alloc).unwrap();
        let mut dma = SlotDma::new(&io).unwrap();
        // More distinct sizes than the cache holds: the oldest are released, nothing fails.
        for i in 0..(MAX_EXACT_PIN_SLOTS + 16) {
            let bytes = vec![i as u8; 4096 + 64 * i];
            dma.upload(in1, &bytes).unwrap();
            assert_eq!(dma.download(in1, bytes.len()).unwrap().0, bytes);
            assert!(dma.pins.len() <= MAX_EXACT_PIN_SLOTS);
        }
        assert!(dma.failure().is_none());
        dma.shutdown().unwrap();
    }

    #[test]
    fn arena_refuses_a_dispatch_while_one_is_unconfirmed() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 1 << 20, 1 << 20, false, true).unwrap();
        io.begin_dispatch(1);
        assert!(io.ensure_usable().is_err());
        io.end_dispatch();
        io.ensure_usable().unwrap();
        // A panic while the ledger is held poisons the arena.
        io.add_second_slot(&dev, &mut alloc).unwrap();
        let ledger = io.ledger.clone().unwrap();
        let _ = std::thread::spawn(move || {
            let _g = ledger.lock().unwrap();
            panic!("held");
        })
        .join();
        assert!(io.ensure_usable().is_err());
    }

    #[test]
    fn slot_dma_refuses_ranges_of_the_dispatch_in_flight() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 1 << 20, 1 << 20, false, true).unwrap();
        let (in1, out1) = io.add_second_slot(&dev, &mut alloc).unwrap();
        let (in0, out0) = io.phys();
        let mut dma = SlotDma::new(&io).unwrap();
        let bytes = vec![7u8; 8192];
        // Idle: any slot may move.
        dma.upload(in1, &bytes).unwrap();
        assert_eq!(dma.download(in1, bytes.len()).unwrap().0, bytes);
        // A dispatch on slot 0 with recorded ranges: slot 1 moves, slot 0 is refused.
        io.begin_dispatch(1);
        io.note_dispatch_ranges(1, [(in0, in0 + 8192), (out0, out0 + 8192)]);
        dma.upload(in1, &bytes).unwrap();
        dma.download(out1, 4096).unwrap();
        let err = dma.upload(in0 + 4096, &bytes).unwrap_err();
        assert!(err.to_string().contains("overlaps in-flight"), "{err}");
        // The first refusal disables every later transfer and poisons the arena itself.
        assert!(dma.failure().is_some());
        assert!(dma.upload(in1, &bytes).is_err());
        io.end_dispatch();
        assert!(io.ensure_usable().is_err());
        assert!(SlotDma::new(&io).unwrap().upload(in1, &bytes).is_err());
        // A dispatch whose ranges were not recorded blocks every slot transfer.
        let mut io = SharedIoArena::new(&dev, &mut alloc, 1 << 20, 1 << 20, false, true).unwrap();
        let (_, out1) = io.add_second_slot(&dev, &mut alloc).unwrap();
        let mut dma = SlotDma::new(&io).unwrap();
        io.begin_dispatch(1);
        let err = dma.download(out1, 4096).unwrap_err();
        assert!(err.to_string().contains("unrecorded"), "{err}");
        io.end_dispatch();
        // A second dispatch begun before the first is confirmed cannot be recorded.
        let mut io = SharedIoArena::new(&dev, &mut alloc, 1 << 20, 1 << 20, false, true).unwrap();
        let (_, out1) = io.add_second_slot(&dev, &mut alloc).unwrap();
        let (in0, _) = io.phys();
        let mut dma = SlotDma::new(&io).unwrap();
        io.begin_dispatch(1);
        io.begin_dispatch(2);
        io.note_dispatch_ranges(2, [(in0, in0 + 4096), (in0, in0 + 4096)]);
        assert!(dma.download(out1, 4096).is_err());
        io.end_dispatch();
    }

    #[test]
    fn arena_validation_errors_allow_normal_teardown() {
        let mock = Arc::new(MockDevice::with_strict_dma());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 4096, 4096, false, true).unwrap();
        let too_long = io.in_pin.len() + 1;
        assert!(arena_write(&io.in_pin, io.in_phy, too_long, 1).is_err());
        assert!(arena_read(&mut io.out_pin, u64::MAX, 2, 2).is_err());
        assert_eq!(mock.stats().dma_writes + mock.stats().dma_reads, 0);
        assert!(io.in_pin.is_pinned() && io.out_pin.is_pinned());
        arena_write(&io.in_pin, io.in_phy, 64, 1).unwrap();
        arena_read(&mut io.out_pin, io.out_phy, 64, 2).unwrap();
        assert!(io.confirm_idle(dev.as_ref(), 100));
        io.shutdown().unwrap();
        drop(io);
        let stats = mock.stats();
        assert_eq!(stats.dma_unpin_count, stats.dma_pin_count);
        assert_eq!(stats.dma_host_releases, 3);
        assert_eq!(mock.active_ddr_allocations(), 0);
    }

    #[test]
    fn strict_arena_teardown_with_two_dma_threads() {
        // Isolate both the environment and the host pool. Pool contention runs jobs inline.
        const CHILD: &str = "ARIES_TEST_TWO_DMA_THREADS";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .env(CHILD, "1")
                .env("ARIES_IO_DMA_THREADS", "2")
                .env("ARIES_IO_PIN_PARTS", "2")
                .env("ARIES_HOST_THREADS", "2")
                .args(["--exact", "--nocapture"])
                .arg(std::thread::current().name().unwrap())
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{stderr}");
            assert_eq!(stderr.matches("aries-rt: leaking ").count(), 4, "{stderr}");
            assert_eq!(stderr.matches("leaking 131072-byte host buffer").count(), 1);
            return;
        }
        for fail in [false, true] {
            let mock = Arc::new(MockDevice::with_strict_dma());
            let dev: Arc<dyn AriesDevice> = mock.clone();
            let mut alloc = BankAllocator::new(4);
            let mut io =
                SharedIoArena::new(&dev, &mut alloc, 65_536, 524_288, false, true).unwrap();
            assert_eq!(io.dma_threads, 2);
            mock.require_concurrent_dma(2);
            if fail {
                mock.fail_next_dma_stop();
            }
            let read = io.read_at(io.out_phy, 131_072, &mut ());
            if fail {
                assert!(read.is_err());
                assert!(io.ensure_usable().is_err());
            } else {
                assert_eq!(read.unwrap(), vec![0; 131_072]);
            }
            assert_eq!(io.confirm_idle(dev.as_ref(), 100), !fail);
            assert_eq!(io.shutdown().is_ok(), !fail);
            drop(io);
            drop(dev);
            let stats = mock.stats();
            assert_eq!(stats.dma_peak_inflight, 2);
            assert_eq!(stats.dma_inflight, usize::from(fail));
            assert_eq!(stats.dma_reads, if fail { 1 } else { 2 });
            assert_eq!(
                stats.dma_unpin_count,
                if fail { 0 } else { stats.dma_pin_count }
            );
            assert_eq!(stats.dma_host_releases, if fail { 0 } else { 4 });
            assert_eq!(mock.active_ddr_allocations(), if fail { 2 } else { 0 });
            assert_eq!(Arc::strong_count(&mock), 1);
        }
    }

    #[test]
    fn slot_dma_stop_failure_survives_a_successful_core_wait() {
        let mock = Arc::new(MockDevice::with_strict_dma());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 4096, 4096, false, true).unwrap();
        let (addr, _) = io.add_second_slot(&dev, &mut alloc).unwrap();
        let mut slot = SlotDma::new(&io).unwrap();
        io.begin_dispatch(1);
        io.note_dispatch_ranges(
            1,
            [(io.in_phy, io.in_phy + 64), (io.out_phy, io.out_phy + 64)],
        );
        mock.fail_next_dma_stop();
        assert!(slot.upload(addr, &[1; 64]).is_err());
        assert!(io.ensure_usable().is_err());
        assert!(!io.confirm_idle(dev.as_ref(), 100));
        assert_eq!(io.inflight, 0);
        assert!(slot.shutdown().is_err());
        assert!(io.shutdown().is_err());
        drop(slot);
        drop(io);
        assert_eq!(mock.active_ddr_allocations(), 4);
        assert_eq!(mock.stats().dma_host_releases, 0);
        assert_eq!(mock.stats().dma_free_errors, 0);
    }

    #[test]
    fn split_arena_pins_with_dma_threads_round_trip_the_same_bytes() {
        let mock = Arc::new(MockDevice::with_strict_dma());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        let mut alloc = BankAllocator::new(4);
        let len = 786_432usize;
        let mut io = SharedIoArena::new(&dev, &mut alloc, 4 << 20, 4 << 20, false, true).unwrap();
        io.pin_parts = Some(2);
        io.dma_threads = 2;
        let (in_phy, out_phy) = io.phys();
        let pattern: Vec<u8> = (0..len).map(|i| ((i * 131 + 7) >> 3) as u8).collect();

        let threads = io.dma_threads;
        let in_buf = io.in_buf_for_len(len).unwrap();
        assert_eq!(in_buf.pinned_chunk_count(), 2);
        in_buf.as_mut_slice()[..len].copy_from_slice(&pattern);
        arena_write(in_buf, in_phy, len, threads).unwrap();

        // The device sees the bytes in place.
        let mut direct = vec![0u8; len];
        dev.dma_read(in_phy, &mut direct).unwrap();
        assert_eq!(direct, pattern);

        // Read back through a split output pin from a second address.
        dev.dma_write(out_phy, &pattern).unwrap();
        let (out_buf, exact) = io.out_buf_for_len(len).unwrap();
        assert_eq!(exact, Some(len));
        assert_eq!(out_buf.pinned_chunk_count(), 2);
        arena_read(out_buf, out_phy, len, threads).unwrap();
        assert_eq!(&out_buf.as_slice()[..len], &pattern[..]);

        // Small decode-sized transfers keep one polled registration.
        let small = io.in_buf_for_len(4096).unwrap();
        assert_eq!(small.pinned_chunk_count(), 1);
    }

    #[test]
    fn upload_imem_handles_bootstrap_longer_than_4k_without_panic() {
        let mock = Arc::new(MockDevice::new());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        let mut alloc = BankAllocator::new(4);
        // Disable mmap IMEM so the 4 KiB PinnedHostBuffer DMA chunking path is exercised.
        let mut io = SharedIoArena::new(&dev, &mut alloc, 1024, 1024, false, true).unwrap();

        let imem_addr = core_seq_to_imem_addr(1).expect("core 1 IMEM");
        let payload: Vec<u8> = (0..10_240usize)
            .map(|i| ((i * 37 + 13) & 0xFF) as u8)
            .collect();
        io.upload_imem(dev.as_ref(), imem_addr, &payload)
            .expect("multi-page IMEM upload must succeed");

        let mut readback = vec![0u8; payload.len()];
        dev.dma_read(imem_addr, &mut readback)
            .expect("read back IMEM pages");
        assert_eq!(readback, payload);

        // Oversized payload exceeding the 4 MiB per-core IMEM window must return Err cleanly.
        let too_big = vec![0u8; ARIES_IMEM_WINDOW_BYTES + 4];
        assert!(io.upload_imem(dev.as_ref(), imem_addr, &too_big).is_err());
    }

    #[test]
    fn shared_io_shards_are_4k_aligned_and_separated() {
        let mock = Arc::new(MockDevice::new());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 1024, 4096, false, true).unwrap();

        let entries: Vec<(String, Vec<u8>)> = (0..4)
            .map(|i| {
                (
                    format!("proj_s{i}.mxq"),
                    build_synthetic_single_mxq(64, 128, 1.0),
                )
            })
            .collect();
        let refs: Vec<(&str, Vec<u8>)> = entries
            .iter()
            .map(|(name, raw)| (name.as_str(), raw.clone()))
            .collect();
        let archive = build_synthetic_mxqpack_entries(&refs, false);

        let proj = load_sharded_proj(
            &archive,
            "proj",
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .expect("load 4-shard projection");
        assert_eq!(proj.shards.len(), 4);

        let out_addrs: Vec<u64> = proj.shards.iter().map(|s| s.out_ddr_addr).collect();
        for (i, sh) in proj.shards.iter().enumerate() {
            assert_eq!(
                sh.in_ddr_addr % 4096,
                0,
                "shard {i} input addr unaligned: 0x{:x}",
                sh.in_ddr_addr
            );
            assert_eq!(
                sh.out_ddr_addr % 4096,
                0,
                "shard {i} output addr unaligned: 0x{:x}",
                sh.out_ddr_addr
            );
            assert_ne!(sh.in_ddr_addr, sh.out_ddr_addr);
            if i > 0 {
                let prev = &proj.shards[i - 1];
                let gap = sh.out_ddr_addr - prev.out_ddr_addr;
                assert!(
                    gap >= 4096 && gap >= prev.n as u64,
                    "shards {} and {i} not 4 KiB-separated (gap={gap})",
                    i - 1
                );
            }
        }

        // Write distinct sentinel values to each shard's 4 KiB-aligned DDR output slot and verify
        // coalesced single-DMA readback slices each shard at its exact 4 KiB offset.
        let hook_addrs = out_addrs.clone();
        mock.set_compute_hook(Arc::new(move |_sel, _cq, mem| {
            for (si, &addr) in hook_addrs.iter().enumerate() {
                let mut vals = vec![(10 + si as i8) as u8; 128];
                if si == 2 {
                    vals[77] = 120i8 as u8;
                }
                mem.write(addr, &vals);
            }
        }));

        let x = vec![127.0f32; 64]; // dyn_in = 1.0 -> inv_ratio = 1.0
        let mut dst = vec![0.0f32; 4 * 128];
        let mut npu_ns = 0u64;
        run_sharded_proj::<false>(
            &proj,
            &x,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut dst,
            &mut npu_ns,
        )
        .expect("run_sharded_proj");
        assert_eq!(dst[0], 10.0);
        assert_eq!(dst[128], 11.0);
        assert_eq!(dst[256 + 77], 120.0);
        assert_eq!(dst[384], 13.0);

        let mut scratch = vec![0.0f32; 4 * 128];
        let best = run_sharded_argmax::<false>(
            &proj,
            &x,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut scratch,
            &mut npu_ns,
        )
        .expect("run_sharded_argmax");
        assert_eq!(best, (2 * 128 + 77) as u32);

        // Verify runtime build info and pack compiler info formatting.
        let (rt_ver, rt_sha) = runtime_build_info();
        assert!(!rt_ver.is_empty());
        assert!(!rt_sha.is_empty());
        let compiler_info = extract_pack_compiler_info(&archive, proj.first_header());
        assert!(compiler_info.contains("compiler_commit=6061089"));
        assert!(compiler_info.contains("mxcc@60610890"));
    }

    #[test]
    fn a16_s8s8_codec_o16_requant_and_i30_guard() {
        // 1. PL_HL_S8S8 boundary & saturation checks matching live MLA100 silicon (a16_02b_o16_edges)
        let edge_cases: &[(i32, (i8, i8), i32)] = &[
            (0, (0, 0), 0),
            (1, (0, 1), 1),
            (-1, (0, -1), -1),
            (127, (0, 127), 127),
            (128, (1, -128), 128),
            (-128, (0, -128), -128),
            (-129, (-1, 127), -129),
            (200, (1, -56), 200),
            (-200, (-1, 56), -200),
            (32_639, (127, 127), 32_639),
            (32_640, (127, 127), 32_639),
            (100_000, (127, 127), 32_639),
            (-32_768, (-128, 0), -32_768),
            (-32_769, (-128, 0), -32_768),
            (-100_000, (-128, 0), -32_768),
        ];
        for &(val, exp_hl, exp_dec) in edge_cases {
            let hl = encode_a16_s8s8_lane(val);
            assert_eq!(hl, exp_hl, "encode_a16_s8s8_lane({val})");
            assert_eq!(
                decode_a16_s8s8_lane(hl.0, hl.1),
                exp_dec,
                "decode_a16_s8s8_lane({hl:?})"
            );
        }

        // 2. O16 requantization unity check (base_shift_hw = 30, mult = 32768, nib = 0 -> eff = 1.0)
        let unity_o16 = PostMacParam {
            bias_i24: 0,
            mult_pos: 32_768,
            mult_neg: 32_768,
            shift_lo: 0,
            shift_hi: 0,
            base_shift_hw: 30,
        };
        assert_eq!(requant_fixed_o16(12_345, unity_o16), 12_345);
        assert_eq!(requant_fixed_o16(-32_768, unity_o16), -32_768);
        assert_eq!(requant_fixed_o16(50_000, unity_o16), 32_639);
        assert_eq!(requant_fixed_o16(-50_000, unity_o16), -32_768);

        // 3. Cauchy-Schwarz i30 guard prevents accumulator saturation on extreme L2 inputs
        let x_flat = vec![1.0f32; 128];
        let mut packed = vec![0u8; 256];
        let max_w_l2 = 20_000.0f32;
        let inv_ratio = quantize_input_dynamic_a16(&x_flat, 1.0 / 32_639.0, max_w_l2, &mut packed);
        let dyn_in = inv_ratio / 32_639.0;
        let x_l2 = (128.0f32).sqrt();
        assert!(
            (x_l2 / dyn_in) * max_w_l2 <= ARIES_ACC_I30_GUARD_MAX * 1.001,
            "Cauchy-Schwarz i30 guard failed: bound={}",
            (x_l2 / dyn_in) * max_w_l2
        );

        // 4. dequant_o16_into + argmax_raw_o16_bytes roundtrip on 2 OC tiles (128 channels)
        let mut raw_o16 = vec![0u8; 256];
        let mut vals = vec![0i32; 128];
        for (i, v) in vals.iter_mut().enumerate() {
            *v = (i as i32 - 64) * 300;
        }
        vals[95] = 31_000;
        for t in 0..2 {
            for c in 0..64 {
                let (hi, lo) = encode_a16_s8s8_lane(vals[t * 64 + c]);
                raw_o16[t * 128 + c] = hi as u8;
                raw_o16[t * 128 + 64 + c] = lo as u8;
            }
        }
        let scales = vec![0.01f32; 128];
        let mut dst = vec![0.0f32; 128];
        dequant_o16_into(&raw_o16, 128, &scales, 2.0, &mut dst);
        for i in 0..128 {
            let exp = (vals[i] as f32) * 0.02;
            assert!((dst[i] - exp).abs() < 1e-4, "ch {i}: {} != {exp}", dst[i]);
        }
        let (best_i, best_v) = argmax_raw_o16_bytes(&raw_o16, 128, &scales, 2.0);
        assert_eq!(best_i, 95);
        assert!((best_v - 31_000.0 * 0.02).abs() < 1e-3);
    }

    /// A lane exponent below 0 applies no scale in CpuSim, as on the card (it shifts right only).
    #[test]
    fn negative_post_mac_exponents_apply_no_scale() {
        let p = |base: u8| PostMacParam {
            bias_i24: 0,
            mult_pos: 3,
            mult_neg: 3,
            shift_lo: 0,
            shift_hi: 0,
            base_shift_hw: base,
        };
        // O8: 16 + (4 - 23) = -3; O16: 12 - 15 = -3.
        assert_eq!(requant_fixed(5, p(4)), 15);
        assert_eq!(requant_fixed(-5, p(4)), -15);
        assert_eq!(requant_fixed(100, p(4)), 127);
        assert_eq!(requant_fixed_o16(5, p(12)), 15);
        assert_eq!(requant_fixed_o16(20_000, p(12)), ARIES_A16_MAX);
    }

    #[test]
    fn requant_fixed_o16_rounds_half_up_and_clamps() {
        let quarter = PostMacParam {
            bias_i24: 0,
            mult_pos: 1,
            mult_neg: 1,
            shift_lo: 0,
            shift_hi: 0,
            base_shift_hw: 17,
        };
        for (acc, expected) in [
            (-6, -1),
            (-7, -2),
            (-5, -1),
            (6, 2),
            (5, 1),
            (-200_000, -32_768),
            (200_000, 32_639),
        ] {
            assert_eq!(requant_fixed_o16(acc, quarter), expected, "acc={acc}");
        }

        for (base_shift_hw, acc, expected) in [
            (15, -123, -123),
            // Exponent -1: the card shifts right only, so no scale.
            (14, 123, 123),
            (0, i64::MIN, -32_768),
            (0, i64::MAX, 32_639),
            (0, 0, 0),
            (142, i64::MIN, 0),
            (142, i64::MAX, 0),
            (u8::MAX, i64::MAX, 0),
        ] {
            let params = PostMacParam {
                base_shift_hw,
                ..quarter
            };
            assert_eq!(
                requant_fixed_o16(acc, params),
                expected,
                "base_shift_hw={base_shift_hw}, acc={acc}"
            );
        }
    }

    // A 64×64 identity projection with independently configurable I/O metadata and padding.
    fn make_a16_shard(
        in_act_bits: Option<u8>,
        out_act_bits: Option<u8>,
        in_padded: u32,
        out_padded: u32,
    ) -> Vec<u8> {
        use aries_mxq::{MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};
        let mut out = Vec::new();
        out.extend_from_slice(&MXQ_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes()); // MXQv7
        out.extend_from_slice(&3u32.to_le_bytes()); // aries-rb
        out.extend_from_slice(&0u16.to_le_bytes());
        out.push(4);
        out.push(1);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0x0102_0304u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // 0 build components
        let mut mp = b"\x81\xa8mxcc_sim".to_vec();
        mp.push(0x80 + u8::from(in_act_bits.is_some()) + u8::from(out_act_bits.is_some()));
        if let Some(width) = in_act_bits {
            mp.extend_from_slice(b"\xabin_act_bits");
            mp.push(width);
        }
        if let Some(width) = out_act_bits {
            mp.extend_from_slice(b"\xacout_act_bits");
            mp.push(width);
        }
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
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(b"@CRE");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        // @IPT: logical=[1,1,64], in_scale=1/32639
        out.extend_from_slice(b"@IPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(b"in0");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&ARIES_DRAM_BASE.to_le_bytes());
        out.extend_from_slice(&[0u8; 12]);
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [1u32, 1, 64, 1, 1, 64, 1, 1, in_padded] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let in_sc = (1.0f32 / 32_639.0).to_le_bytes();
        out.extend_from_slice(&in_sc);
        out.extend_from_slice(&mxq_byte_sum(&in_sc).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        // @OPT: logical=[1,1,64], out_scale=1/32639
        out.extend_from_slice(b"@OPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(b"out0");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1i16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0x20u32.to_le_bytes());
        out.extend_from_slice(&0x3fu32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(ARIES_DRAM_BASE + 0x1000).to_le_bytes());
        out.extend_from_slice(&[0u8; 12]);
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [1u32, 1, 64, 1, 1, 64, 1, 1, out_padded] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&in_sc);
        out.extend_from_slice(&mxq_byte_sum(&in_sc).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(b"@SQL");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        // @BIN: 4096B W8 identity @WEG + 512B O16 unity @PRM + 72B IMEM
        out.extend_from_slice(b"@BIN");
        out.extend_from_slice(&3u32.to_le_bytes());
        let mut weights = vec![0u8; 4096];
        for i in 0..64 {
            weights[i * 64 + i] = 1;
        }
        let mut prm = vec![0u8; 512];
        for i in 0..64 {
            prm[256 + i] = 0x80;
            prm[384 + i] = 0x80;
        }
        prm[496] = 30;
        let imem = vec![0x01u8; 72];
        for (tag, addr, data) in [
            (0xFF4Cu32, ARIES_DRAM_BASE + 0x2000, weights.as_slice()),
            (0xFF44u32, ARIES_DRAM_BASE + 0x4000, prm.as_slice()),
            (0xFF14u32, 0x1_0080_0000u64, imem.as_slice()),
        ] {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&1i16.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&0x20u32.to_le_bytes());
            out.extend_from_slice(&0x3fu32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&addr.to_le_bytes());
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            out.extend_from_slice(data);
            out.extend_from_slice(&mxq_byte_sum(data).to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(b"@RMI");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(b"@CAD");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(b"@RLC");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&ARIES_DRAM_BASE.to_le_bytes());
        out.extend_from_slice(&0x6000u64.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        out
    }

    #[test]
    fn a16_s8s8_v2_cpu_sim_and_mock_roundtrip() {
        let mock = Arc::new(MockDevice::new());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 2048, 8192, false, true).unwrap();

        let shard = make_a16_shard(Some(16), Some(16), 128, 128);
        let archive = build_synthetic_mxqpack_entries(
            &[("p_s0.mxq", shard.clone()), ("p_s1.mxq", shard)],
            true,
        );
        assert_eq!(archive.verify_all().unwrap().entries_verified, 2);

        // CpuSim identity roundtrip preserves high-precision dynamic A16->O16 values (257x finer than A8)
        let proj_sim = load_sharded_proj(
            &archive,
            "p",
            &PackBackend::CpuSim,
            None,
            &mut BankAllocator::new(1),
            None,
            true,
        )
        .expect("CpuSim load A16->O16");
        assert!(proj_sim.shards[0].in_is_16 && proj_sim.shards[0].out_is_16);
        assert_eq!(proj_sim.shards[0].in_bytes, 128);
        assert_eq!(proj_sim.shards[0].out_bytes, 128);
        let mut x_spike = vec![0.01f32; 64];
        x_spike[0] = 10.0; // 1000x spike: A8 would crush 0.01 to 0, A16 preserves it!
        x_spike[1] = -0.025;
        let mut out_sim = vec![0.0f32; 128];
        let mut npu_ns = 0u64;
        run_sharded_proj::<false>(
            &proj_sim,
            &x_spike,
            &PackBackend::CpuSim,
            None,
            None,
            1000,
            &mut out_sim,
            &mut npu_ns,
        )
        .expect("CpuSim run A16->O16");
        assert!((out_sim[0] - 10.0).abs() < 1e-3);
        assert!(
            (out_sim[1] - (-0.025)).abs() < 5e-4,
            "A16->O16 must preserve small values beside 1000x outlier: got {}",
            out_sim[1]
        );
        assert!((out_sim[64 + 1] - (-0.025)).abs() < 5e-4);

        // MockDevice copies the 128B PL_HL_S8S8 input into both shards' 4 KiB-separated O16 output slots
        let proj_mock = load_sharded_proj(
            &archive,
            "p",
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .expect("Mock load A16->O16");
        let in_addr = proj_mock.shards[0].in_ddr_addr;
        let out_addrs: Vec<u64> = proj_mock.shards.iter().map(|s| s.out_ddr_addr).collect();
        mock.set_compute_hook(Arc::new(move |_sel, _cq, mem| {
            let mut in_buf = vec![0u8; 128];
            mem.read(in_addr, &mut in_buf);
            for &oa in &out_addrs {
                mem.write(oa, &in_buf);
            }
        }));
        let mut out_mock = vec![0.0f32; 128];
        run_sharded_proj::<false>(
            &proj_mock,
            &x_spike,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut out_mock,
            &mut npu_ns,
        )
        .expect("Mock run A16->O16");
        assert_eq!(
            out_mock, out_sim,
            "MockDevice A16->O16 must match CpuSim bit-exact"
        );
    }

    #[test]
    fn a16_cpu_sim_matches_shared_wave_quantization() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let mut alloc = BankAllocator::new(1);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 128, 256, false, true).unwrap();
        let shard = make_a16_shard(Some(16), Some(16), 128, 128);
        let archive = build_synthetic_mxqpack_entries(
            &[("p_s0.mxq", shard.clone()), ("p_s1.mxq", shard)],
            true,
        );
        let [sim, mock] = [
            (PackBackend::CpuSim, None, None),
            (PackBackend::Mock, Some(&dev), Some(&io)),
        ]
        .map(|(backend, dev, io)| {
            let mut proj =
                load_sharded_proj(&archive, "p", &backend, dev, &mut alloc, io, true).unwrap();
            // Raise the second shard's guard bound while keeping both projections as identities.
            proj.shards[1].max_w_l2 = 65_536.0;
            for shard in &mut proj.shards {
                shard.in_scale = 1.0;
                shard.out_scales.fill(1.0);
            }
            proj
        });

        let mut input = [1.0; 64];
        input[0] = 0.001;
        let addr = mock.shards[0].in_ddr_addr;
        assert_eq!(addr, mock.shards[1].in_ddr_addr);
        let (_, ratios) = io
            .stage_wave(dev.as_ref(), &mock.shards, &input, &mut ())
            .unwrap();
        assert!(ratios[0] > 1.0 / ARIES_A16_MAX as f32);
        assert_eq!(ratios[0].to_bits(), ratios[1].to_bits());
        let mut packed = [0; 128];
        dev.dma_read(addr, &mut packed).unwrap();
        let mut expected = [0.0; 64];
        dequant_o16_into(&packed, expected.len(), &[1.0], ratios[0], &mut expected);
        // The first lane quantizes to one, so its identity output exposes dyn_in directly.
        assert_eq!(expected[0].to_bits(), ratios[0].to_bits());

        let mut output = [0.0; 128];
        run_sharded_proj::<false>(
            &sim,
            &input,
            &PackBackend::CpuSim,
            None,
            None,
            1000,
            &mut output,
            &mut 0,
        )
        .unwrap();
        let expected = expected.map(f32::to_bits);
        let output = output.map(f32::to_bits);
        assert_eq!(output[..64], expected);
        assert_eq!(output[64..], expected);
    }

    #[test]
    fn a16_cpu_sim_honors_shared_io_false_per_shard_guard() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let mut alloc = BankAllocator::new(1);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 128, 256, false, false).unwrap();
        let shard = make_a16_shard(Some(16), Some(16), 128, 128);
        let archive = build_synthetic_mxqpack_entries(
            &[("p_s0.mxq", shard.clone()), ("p_s1.mxq", shard)],
            true,
        );
        let [sim, mock] = [
            (PackBackend::CpuSim, None, None),
            (PackBackend::Mock, Some(&dev), Some(&io)),
        ]
        .map(|(backend, dev, io)| {
            let mut proj =
                load_sharded_proj(&archive, "p", &backend, dev, &mut alloc, io, false).unwrap();
            // Only shard 1 hits the i30 guard; with shared_io=false shard 0 keeps its own norm.
            proj.shards[1].max_w_l2 = 65_536.0;
            for shard in &mut proj.shards {
                shard.in_scale = 1.0;
                shard.out_scales.fill(1.0);
            }
            proj
        });
        assert!(!sim.shared_io && !mock.shared_io);
        assert_ne!(
            mock.shards[0].in_ddr_addr, mock.shards[1].in_ddr_addr,
            "shared_io=false must stage each shard at a distinct input DDR address"
        );

        let mut input = [1.0; 64];
        input[0] = 0.001;
        let (_, ratios) = io
            .stage_wave(dev.as_ref(), &mock.shards, &input, &mut ())
            .unwrap();
        assert!(ratios[0] < ratios[1]);
        assert_ne!(ratios[0].to_bits(), ratios[1].to_bits());

        let mut expected = [0.0; 128];
        for (idx, sh) in mock.shards.iter().enumerate() {
            let mut packed = [0u8; 128];
            dev.dma_read(sh.in_ddr_addr, &mut packed).unwrap();
            dequant_o16_into(
                &packed,
                64,
                &[1.0],
                ratios[idx],
                &mut expected[idx * 64..(idx + 1) * 64],
            );
        }
        assert_ne!(expected[0].to_bits(), expected[64].to_bits());

        let mut output = [0.0; 128];
        run_sharded_proj::<false>(
            &sim,
            &input,
            &PackBackend::CpuSim,
            None,
            None,
            1000,
            &mut output,
            &mut 0,
        )
        .unwrap();
        assert_eq!(
            output.map(f32::to_bits),
            expected.map(f32::to_bits),
            "CpuSim with shared_io=false must match per-shard device staging bit-exact"
        );
    }

    fn assert_shard_rejected(archive: &MxqPackArchive, reason: &str) {
        let result = load_sharded_proj(
            archive,
            "p",
            &PackBackend::CpuSim,
            None,
            &mut BankAllocator::new(1),
            None,
            true,
        );
        assert!(matches!(
            result,
            Err(ExtRuntimeError::Validation(message)) if message.contains(reason)
        ));
        let result = archive.verify_all();
        assert!(matches!(
            result,
            Err(ExtRuntimeError::Validation(message)) if message.contains(reason)
        ));
    }

    #[test]
    fn mxqp_v1_rejects_explicit_and_undeclared_a16_shards() {
        for (in_bits, out_bits) in [(Some(16), Some(16)), (None, None)] {
            let shard = make_a16_shard(in_bits, out_bits, 128, 128);
            let archive = build_synthetic_mxqpack_entries(&[("p_s0.mxq", shard)], false);
            assert_shard_rejected(&archive, "MXQP v2 feature a16_s8s8_v1");
        }
    }

    #[test]
    fn mxqp_v2_rejects_activation_width_layout_mismatches() {
        for (in_bits, out_bits, in_padded, out_padded, reason) in [
            (Some(16), Some(16), 64, 128, "in_act_bits=16 requires"),
            (None, Some(16), 128, 128, "explicit in_act_bits=16"),
            (Some(8), Some(16), 128, 128, "explicit in_act_bits=16"),
            (Some(16), Some(16), 128, 64, "out_act_bits=16 requires"),
            (Some(16), Some(8), 128, 128, "explicit out_act_bits=16"),
        ] {
            let shard = make_a16_shard(in_bits, out_bits, in_padded, out_padded);
            let archive = build_synthetic_mxqpack_entries(&[("p.mxq", shard)], true);
            assert_shard_rejected(&archive, reason);
        }
    }

    #[test]
    fn sharded_load_rejects_mixed_input_widths_and_lengths() {
        let a8 = make_a16_shard(Some(8), Some(8), 64, 64);
        let a16 = make_a16_shard(Some(16), Some(16), 128, 128);
        let short = build_synthetic_i8_mxq(32, 64, &[0; 4096], &[0; 512], &[1.0]);
        for (other, expected) in [(a16, "input activation width"), (short, "input dimension")] {
            let archive = build_synthetic_mxqpack_entries(
                &[("p_s0.mxq", a8.clone()), ("p_s1.mxq", other)],
                true,
            );
            assert_eq!(archive.verify_all().unwrap().entries_verified, 2);
            for shared_io in [true, false] {
                let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
                let mut alloc = BankAllocator::new(1);
                let io = SharedIoArena::new(&dev, &mut alloc, 128, 128, false, shared_io).unwrap();
                for (backend, device) in
                    [(PackBackend::CpuSim, None), (PackBackend::Mock, Some(&dev))]
                {
                    let error = load_sharded_proj(
                        &archive,
                        "p",
                        &backend,
                        device,
                        &mut alloc,
                        Some(&io),
                        shared_io,
                    )
                    .err();
                    assert!(
                        matches!(
                            &error,
                            Some(ExtRuntimeError::Validation(message)) if message.contains(expected)
                        ),
                        "{backend:?}, shared_io={shared_io}: expected {expected}, got {error:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn sharded_load_rejects_distinct_scales_at_a_shared_address() {
        let first = make_a16_shard(Some(8), Some(8), 64, 64);
        let second = build_synthetic_i8_mxq(64, 64, &[0; 4096], &[0; 512], &[1.0]);
        let archive =
            build_synthetic_mxqpack_entries(&[("p_s0.mxq", first), ("p_s1.mxq", second)], true);
        for shared_io in [true, false] {
            let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
            let mut alloc = BankAllocator::new(1);
            let io = SharedIoArena::new(&dev, &mut alloc, 128, 128, false, shared_io).unwrap();
            let result = load_sharded_proj(
                &archive,
                "p",
                &PackBackend::Mock,
                Some(&dev),
                &mut alloc,
                Some(&io),
                shared_io,
            );
            if shared_io {
                assert!(matches!(
                    result,
                    Err(ExtRuntimeError::Validation(message)) if message.contains("shared input DDR")
                ));
            } else {
                assert!(result.is_ok());
            }
        }
    }

    #[test]
    fn sharded_execution_rejects_incompatible_inputs_before_dispatch() {
        let mock = Arc::new(MockDevice::new());
        mock.set_compute_hook(Arc::new(|_, _, _| {
            panic!("incompatible inputs reached dispatch")
        }));
        let dev: Arc<dyn AriesDevice> = mock;
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(1);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 128, 128, false, false).unwrap();
        let backend = PackBackend::Mock;
        let raw = make_a16_shard(Some(16), Some(16), 128, 128);
        let mut proj = ShardedProj {
            shards: (0..3)
                .map(|i| {
                    load_subgraph(
                        &format!("p_s{i}.mxq"),
                        &raw,
                        true,
                        &backend,
                        Some(&dev),
                        &mut alloc,
                        None,
                    )
                    .unwrap()
                })
                .collect(),
            shared_io: false,
        };
        // Shards 1 and 2 alias each other while shard 0 has its own input buffer.
        let shared_addr = proj.shards[1].in_ddr_addr;
        assert_ne!(shared_addr, 0);
        assert_ne!(shared_addr, proj.shards[0].in_ddr_addr);
        proj.shards[2].in_ddr_addr = shared_addr;
        let scale = proj.shards[1].in_scale;
        for (is_16, k, bytes, in_scale, expected) in [
            (false, 64, 64, scale, "input activation width"),
            (true, 32, 128, scale, "input dimension"),
            (true, 64, 256, scale, "shared input DDR"),
            (true, 64, 128, scale * 2.0, "shared input DDR"),
        ] {
            let shard = &mut proj.shards[2];
            shard.in_is_16 = is_16;
            shard.k = k;
            shard.in_bytes = bytes;
            shard.in_scale = in_scale;
            let mut output = [42.0; 192];
            let mut npu_ns = 0;
            let result = run_sharded_proj::<false>(
                &proj,
                &[1.0; 64],
                &backend,
                Some(&dev),
                Some(&mut io),
                1,
                &mut output,
                &mut npu_ns,
            );
            assert!(matches!(
                result,
                Err(ExtRuntimeError::Validation(message)) if message.contains(expected)
            ));
            let result = run_sharded_argmax::<false>(
                &proj,
                &[1.0; 64],
                &backend,
                Some(&dev),
                Some(&mut io),
                1,
                &mut output,
                &mut npu_ns,
            );
            assert!(matches!(
                result,
                Err(ExtRuntimeError::Validation(message)) if message.contains(expected)
            ));
            assert_eq!(output, [42.0; 192]);
            assert_eq!(npu_ns, 0);
        }
    }

    #[test]
    fn a16_wave_uses_one_quantization_per_shared_input_address() {
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let mut alloc = BankAllocator::new(1);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 128, 128, false, false).unwrap();
        let raw = make_a16_shard(Some(16), Some(16), 128, 128);
        let mut wave: Vec<_> = (0..3)
            .map(|i| {
                load_subgraph(
                    &format!("p_s{i}.mxq"),
                    &raw,
                    true,
                    &PackBackend::Mock,
                    Some(&dev),
                    &mut alloc,
                    None,
                )
                .unwrap()
            })
            .collect();
        let addr = wave[0].in_ddr_addr;
        wave[2].in_ddr_addr = addr;
        wave[2].max_w_l2 = 65_536.0;
        validate_shared_inputs(&wave).unwrap();

        let input = [1.0; 64];
        let mut expected = [0; 128];
        let expected_ratio =
            quantize_input_dynamic_a16(&input, wave[0].in_scale, wave[2].max_w_l2, &mut expected);
        let (_, ratios) = io.stage_wave(dev.as_ref(), &wave, &input, &mut ()).unwrap();
        assert_eq!(ratios[0], expected_ratio);
        assert_eq!(ratios[2], expected_ratio);
        assert!(ratios[1] < expected_ratio);
        let mut actual = [0; 128];
        dev.dma_read(addr, &mut actual).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn sharded_execution_rejects_short_buffers_on_cpu_sim_and_mock() {
        let shard = make_a16_shard(Some(16), Some(16), 128, 128);
        let archive = build_synthetic_mxqpack_entries(
            &[("p_s0.mxq", shard.clone()), ("p_s1.mxq", shard)],
            true,
        );
        let mock = Arc::new(MockDevice::new());
        mock.set_compute_hook(Arc::new(|_, _, _| {
            panic!("invalid buffers reached dispatch")
        }));
        let dev: Arc<dyn AriesDevice> = mock;
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(1);
        let io = SharedIoArena::new(&dev, &mut alloc, 128, 128, false, true).unwrap();

        for (backend, device, mut io) in [
            (PackBackend::CpuSim, None, None),
            (PackBackend::Mock, Some(&dev), Some(io)),
        ] {
            let proj = load_sharded_proj(
                &archive,
                "p",
                &backend,
                device,
                &mut alloc,
                io.as_ref(),
                true,
            )
            .unwrap();
            let mut npu_ns = 0;
            for (input_len, output_len, reason) in [
                (64, 127, "projection output needs 128"),
                (63, 128, "projection input needs 64"),
            ] {
                let input = [1.0; 64];
                let mut output = [42.0; 128];
                let result = run_sharded_proj::<false>(
                    &proj,
                    &input[..input_len],
                    &backend,
                    device,
                    io.as_mut(),
                    1,
                    &mut output[..output_len],
                    &mut npu_ns,
                );
                assert!(matches!(
                    result,
                    Err(ExtRuntimeError::Validation(message)) if message.contains(reason)
                ));
                let result = run_sharded_argmax::<false>(
                    &proj,
                    &input[..input_len],
                    &backend,
                    device,
                    io.as_mut(),
                    1,
                    &mut output[..output_len],
                    &mut npu_ns,
                );
                assert!(matches!(
                    result,
                    Err(ExtRuntimeError::Validation(message)) if message.contains(reason)
                ));
                assert_eq!(output, [42.0; 128]);
            }
        }
    }

    #[test]
    fn sharded_execution_rejects_overflow_and_oversized_output_transfers() {
        let shard = make_a16_shard(Some(16), Some(16), 128, 128);
        let archive = build_synthetic_mxqpack_entries(
            &[("p_s0.mxq", shard.clone()), ("p_s1.mxq", shard)],
            true,
        );
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let mut alloc = BankAllocator::new(1);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 128, 128, false, true).unwrap();
        let mut proj = load_sharded_proj(
            &archive,
            "p",
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();
        let mut output = [0.0; 128];
        let mut npu_ns = 0;

        proj.shards[0].out_bytes = io.out_pin.len() + 1;
        for (n, reason) in [(64, "out_pin capacity"), (usize::MAX, "dimension overflow")] {
            proj.shards[0].n = n;
            let result = run_sharded_proj::<false>(
                &proj,
                &[1.0; 64],
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1,
                &mut output,
                &mut npu_ns,
            );
            assert!(matches!(
                result,
                Err(ExtRuntimeError::Validation(message)) if message.contains(reason)
            ));
            let result = run_sharded_argmax::<false>(
                &proj,
                &[1.0; 64],
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1,
                &mut output,
                &mut npu_ns,
            );
            assert!(matches!(
                result,
                Err(ExtRuntimeError::Validation(message)) if message.contains(reason)
            ));
        }
    }

    #[test]
    fn flat_kv_cache_attend_into_four_key_witness_cross_host_bit_exact() {
        // Cross-host regression for the 4-key attention witness where platform `f64::exp`
        // diverged by 1 ULP between macOS arm64 (`0x3f00005d`) and Linux x86-64 (`0x3f00005c`).
        let hd = 128usize;
        let mut kv = FlatKvCache::new(8, 1, hd).unwrap();
        let key_score_bits = [0xb7ba_8000u32, 0xc178_9751, 0xc1f4_cb90, 0x0000_0000];
        let mut k = vec![0.0f32; hd];
        let mut v = vec![0.0f32; hd];
        for (pos, &bits) in key_score_bits.iter().enumerate() {
            k.fill(0.0);
            v.fill(0.0);
            k[0] = f32::from_bits(bits);
            if pos == 3 {
                v[0] = 1.0;
            }
            kv.write_pos(pos, &k, &v);
        }
        let mut q = vec![0.0f32; hd];
        q[0] = 1.0;
        let mut scores_buf = vec![0.0f32; 8];
        let mut out = vec![0.0f32; hd];
        kv.attend_into(&q, 4, 1, 1.0, None, &mut scores_buf, &mut out, false);
        assert_eq!(
            out[0].to_bits(),
            0x3f00_005c,
            "expected cross-host bit-exact 0x3f00005c, got {:#010x} ({})",
            out[0].to_bits(),
            out[0]
        );
        assert!(out[1..].iter().all(|&x| x.to_bits() == 0));
    }

    #[test]
    fn flat_kv_cache_attend_batch_and_parallel_heads_match_sequential_bit_exact() {
        let mut seed = 0xfeed_face_cafe_beefu64;
        let mut next_f32 = |scale: f32| -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((seed >> 33) as i32) as f32 / (i32::MAX as f32)) * scale
        };

        for &(n_heads, n_kv_heads, hd, sliding) in &[
            (16usize, 8usize, 128usize, None),
            (8, 2, 256, Some(64)),
            (8, 1, 512, None),
        ] {
            let max_seq = 160usize;
            let mut kv = FlatKvCache::new(max_seq, n_kv_heads, hd).unwrap();
            let q_dim = n_heads * hd;
            let kv_dim = n_kv_heads * hd;
            for pos in 0..max_seq {
                let k: Vec<f32> = (0..kv_dim).map(|_| next_f32(1.5)).collect();
                let v: Vec<f32> = (0..kv_dim).map(|_| next_f32(1.5)).collect();
                kv.write_pos(pos, &k, &v);
            }

            // 1. Batched prefill (chunk_start=0 and chunk_start=96, rows=64, strided QKV layout)
            //    must match sequential row-by-row `attend_row_inline` at 0 ULP.
            let q_stride = q_dim + 2 * kv_dim;
            let scale = (hd as f32).sqrt().recip();
            for &(chunk_start, rows) in &[(0usize, 64usize), (96, 64), (13, 19)] {
                let q_rows: Vec<f32> = (0..rows * q_stride).map(|_| next_f32(1.5)).collect();
                let mut out_batch = vec![0.0f32; rows * q_dim];
                kv.attend_batch_into(
                    chunk_start,
                    rows,
                    &q_rows,
                    q_stride,
                    n_heads,
                    scale,
                    sliding,
                    &mut out_batch,
                );
                let mut out_seq = vec![0.0f32; rows * q_dim];
                let mut scores_buf = vec![0.0f32; max_seq];
                for r in 0..rows {
                    kv.attend_row_inline(
                        &q_rows[r * q_stride..r * q_stride + q_dim],
                        chunk_start + r + 1,
                        n_heads,
                        scale,
                        sliding,
                        &mut scores_buf,
                        &mut out_seq[r * q_dim..(r + 1) * q_dim],
                    );
                }
                for (i, (&a, &b)) in out_batch.iter().zip(out_seq.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "batch mismatch (heads={n_heads}, hd={hd}, start={chunk_start}, rows={rows})[{i}]"
                    );
                }
            }

            // 2. Single-token head-parallel `attend_into` at seq_len=max_seq matches inline 0 ULP.
            let q_one: Vec<f32> = (0..q_dim).map(|_| next_f32(1.5)).collect();
            let mut out_par = vec![0.0f32; q_dim];
            let mut out_ref = vec![0.0f32; q_dim];
            let mut scores_a = vec![0.0f32; max_seq];
            let mut scores_b = vec![0.0f32; max_seq];
            kv.attend_into(
                &q_one,
                max_seq,
                n_heads,
                scale,
                sliding,
                &mut scores_a,
                &mut out_par,
                false,
            );
            kv.attend_row_inline(
                &q_one,
                max_seq,
                n_heads,
                scale,
                sliding,
                &mut scores_b,
                &mut out_ref,
            );
            for (i, (&a, &b)) in out_par.iter().zip(out_ref.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "parallel head mismatch (heads={n_heads}, hd={hd})[{i}]"
                );
            }
        }
    }

    /// Build a synthetic 4-bank striped Global8 MXQv7 container (`K=64, N=512`, 8 OC tiles split
    /// across DDR banks `0x8_`, `0x9_`, `0xA_`, `0xB_`, with C0/C1 global bootstraps and `@RLC`).
    fn build_synthetic_global8_4bank_mxq(
        weights_full: &[u8],
        params: &[u8],
        out_scales: &[f32],
        a16: bool,
    ) -> Vec<u8> {
        use aries_mxq::{MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};
        let n = 512u32;
        let k = (weights_full.len() / n as usize) as u32;
        assert!(k.is_multiple_of(64));
        assert_eq!(weights_full.len(), (k * n) as usize);
        assert_eq!(params.len(), 8 * 512);
        let bank_w = weights_full.len() / 4; // two OC tiles per bank
        let in_pad = if a16 { 2 * k } else { k };
        let out_pad = if a16 { 1024u32 } else { n };

        let mut out = Vec::new();
        out.extend_from_slice(&MXQ_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.push(4);
        out.push(1);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0x0102_0308u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(b"mxcc");
        out.extend_from_slice(b"ba74607e");

        // @MMA MsgPack: {"info": {"source": "mxcc-llm", "layerOrder": ["sg0"], "modelInputList": ["in0"], "modelOutputList": ["out0"]}, "mxcc_sim": {"in_act_bits": 8|16, "out_act_bits": 8|16}}
        let mut mp = Vec::new();
        mp.push(0x82); // map(2)
        mp.push(0xa4);
        mp.extend_from_slice(b"info");
        mp.push(0x84);
        mp.push(0xa6);
        mp.extend_from_slice(b"source");
        mp.push(0xa8);
        mp.extend_from_slice(b"mxcc-llm");
        mp.push(0xaa);
        mp.extend_from_slice(b"layerOrder");
        mp.push(0x91);
        mp.push(0xa3);
        mp.extend_from_slice(b"sg0");
        mp.push(0xae);
        mp.extend_from_slice(b"modelInputList");
        mp.push(0x91);
        mp.push(0xa3);
        mp.extend_from_slice(b"in0");
        mp.push(0xaf);
        mp.extend_from_slice(b"modelOutputList");
        mp.push(0x91);
        mp.push(0xa4);
        mp.extend_from_slice(b"out0");
        mp.push(0xa8);
        mp.extend_from_slice(b"mxcc_sim");
        mp.push(0x82);
        mp.push(0xab);
        mp.extend_from_slice(b"in_act_bits");
        mp.push(if a16 { 16 } else { 8 });
        mp.push(0xac);
        mp.extend_from_slice(b"out_act_bits");
        mp.push(if a16 { 16 } else { 8 });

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
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @CRE (Global8: 10 entries across clusters 1 and 2, mode nibble 0x04)
        out.extend_from_slice(b"@CRE");
        out.extend_from_slice(&10u32.to_le_bytes());
        for cl in 1u16..=2 {
            for (cid, mm) in [
                (1i16, 0x24u32),
                (2, 0x44),
                (3, 0x84),
                (4, 0x104),
                (-2, 0x04),
            ] {
                out.extend_from_slice(&cid.to_le_bytes());
                out.extend_from_slice(&cl.to_le_bytes());
                out.extend_from_slice(&mm.to_le_bytes());
                out.extend_from_slice(&MXQ_SENTINEL);
            }
        }
        out.extend_from_slice(&MXQ_SENTINEL);

        let in_addr = ARIES_DRAM_BASE;
        let out_addr = ARIES_DRAM_BASE + 0x1000;
        let w_addrs = [
            ARIES_DRAM_BASE + 0x2000,
            ARIES_DRAM_BASE + BANK_STRIDE,
            ARIES_DRAM_BASE + 2 * BANK_STRIDE,
            ARIES_DRAM_BASE + 3 * BANK_STRIDE,
        ];
        let p_addr = w_addrs[0] + bank_w as u64 + 0x1000;
        let isa_addr = p_addr + 0x2000;
        let c0_imem = core_seq_to_imem_addr(0).unwrap();
        let c1_imem = core_seq_to_imem_addr(5).unwrap();

        let write_loc = |buf: &mut Vec<u8>, addr: u64| {
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&(-2i16).to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&0x04u32.to_le_bytes());
            buf.extend_from_slice(&0x3fu32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&addr.to_le_bytes());
        };

        // @IPT
        out.extend_from_slice(b"@IPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(b"in0");
        write_loc(&mut out, in_addr);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [1u32, 1, k, 1, 1, k, 1, 1, in_pad] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let in_scale = if a16 {
            1.0f32 / 32_639.0
        } else {
            1.0f32 / 127.0
        }
        .to_le_bytes();
        out.extend_from_slice(&in_scale);
        out.extend_from_slice(&mxq_byte_sum(&in_scale).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @OPT
        out.extend_from_slice(b"@OPT");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(b"out0");
        write_loc(&mut out, out_addr);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&u32::from(out_scales.len() > 1).to_le_bytes());
        out.extend_from_slice(&7u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        for d in [1u32, 1, n, 1, 1, n, 1, 1, out_pad] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for d in [-1i32, -1, -1] {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let mut sc_bytes = Vec::with_capacity(out_scales.len() * 4);
        for &s in out_scales {
            sc_bytes.extend_from_slice(&s.to_le_bytes());
        }
        out.extend_from_slice(&sc_bytes);
        out.extend_from_slice(&mxq_byte_sum(&sc_bytes).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @SQL (0)
        out.extend_from_slice(b"@SQL");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // 8 @BIN blobs: 4 Weights (banks 0..3), 1 Params (bank 0), 1 Instruction (bank 0), 2 Bootstraps (seq 0 & 5)
        // Instruction stream encodes 4 pairs of (MOVI_lo, DMA_LOAD with bank_src = 8+b) for banks 0..3.
        let mut isa_bytes = Vec::with_capacity(64);
        for (b, &wa) in w_addrs.iter().enumerate() {
            let lo_movi = (wa & 0xFFFF_FFFF) as u32;
            let hi_movi = 0x2000_0022u32;
            isa_bytes.extend_from_slice(&lo_movi.to_le_bytes());
            isa_bytes.extend_from_slice(&hi_movi.to_le_bytes());
            let bs = (8 + b as u32) << 8;
            let hi_dma = 0x0c20_0000u32;
            isa_bytes.extend_from_slice(&bs.to_le_bytes());
            isa_bytes.extend_from_slice(&hi_dma.to_le_bytes());
        }
        let boot_c0 = program_loader((isa_addr - ARIES_DRAM_BASE) as u32);
        let mut boot_c1 = boot_c0.clone();
        boot_c1[16] = 0xC1;

        out.extend_from_slice(b"@BIN");
        out.extend_from_slice(&8u32.to_le_bytes());
        let write_bin = |buf: &mut Vec<u8>, kind: u32, addr: u64, data: &[u8]| {
            buf.extend_from_slice(&kind.to_le_bytes());
            write_loc(buf, addr);
            buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
            buf.extend_from_slice(data);
            buf.extend_from_slice(&mxq_byte_sum(data).to_le_bytes());
            buf.extend_from_slice(&MXQ_SENTINEL);
        };
        for (b, &wa) in w_addrs.iter().enumerate() {
            write_bin(
                &mut out,
                0xFF4C,
                wa,
                &weights_full[b * bank_w..(b + 1) * bank_w],
            );
        }
        write_bin(&mut out, 0xFF44, p_addr, params);
        write_bin(&mut out, 0xFF40, isa_addr, &isa_bytes);
        write_bin(&mut out, 0xFF14, c0_imem, &boot_c0);
        write_bin(&mut out, 0xFF14, c1_imem, &boot_c1);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @RMI (0) + @CAD (0)
        out.extend_from_slice(b"@RMI");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(b"@CAD");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @RLC (3 groups: ISA stream patching all 4 weight banks, C0 bootstrap, C1 bootstrap)
        out.extend_from_slice(b"@RLC");
        out.extend_from_slice(&3u32.to_le_bytes());
        let write_regions = |buf: &mut Vec<u8>| {
            buf.extend_from_slice(&7u32.to_le_bytes());
            for (addr, sz, kind) in [
                (in_addr, 4096u64, 1u32),
                (out_addr, 4096, 2),
                (w_addrs[0], bank_w as u64, 5),
                (w_addrs[1], bank_w as u64, 5),
                (w_addrs[2], bank_w as u64, 5),
                (w_addrs[3], bank_w as u64, 5),
                (p_addr, 4096, 6),
            ] {
                buf.extend_from_slice(&addr.to_le_bytes());
                buf.extend_from_slice(&sz.to_le_bytes());
                buf.extend_from_slice(&kind.to_le_bytes());
                buf.extend_from_slice(&MXQ_SENTINEL);
            }
        };
        // Group 0: ISA stream
        write_regions(&mut out);
        out.extend_from_slice(&4u32.to_le_bytes());
        for (b, &wa) in w_addrs.iter().enumerate() {
            out.extend_from_slice(&wa.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&((2 * b) as u32).to_le_bytes()); // L0 MOVI
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&((2 * b + 1) as u32).to_le_bytes()); // L1 DMA_LOAD
            out.extend_from_slice(&0u32.to_le_bytes()); // L2
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&isa_addr.to_le_bytes());
        out.extend_from_slice(&0x04u32.to_le_bytes());
        // Groups 1 & 2: C0 & C1 bootstraps patching isa_addr
        for boot_addr in [c0_imem, c1_imem] {
            write_regions(&mut out);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&isa_addr.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&boot_addr.to_le_bytes());
            out.extend_from_slice(&0x14u32.to_le_bytes());
        }
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        out
    }

    #[test]
    fn global8_four_bank_pack_clears_rmi_relocates_four_banks_dispatches_0x21_and_matches_single_cpu_sim()
     {
        let k = 64usize;
        let n = 512usize;
        let mut weights = vec![0u8; 8 * 4096];
        for ob in 0..8 {
            for ii in 0..64 {
                for oi in 0..64 {
                    let v = (((ob * 17 + ii * 7 + oi * 13) % 31) as i32 - 15) as i8;
                    weights[ob * 4096 + ii * 64 + oi] = v as u8;
                }
            }
        }
        let mut params = vec![0u8; 8 * 512];
        for ob in 0..8 {
            let base = ob * 512;
            params[base + 192..base + 256].fill(1);
            params[base + 320..base + 384].fill(1);
            params[base + 496] = 15; // unity O16 (7+8)
        }
        let scales = vec![0.02f32; n];

        for a16 in [false, true] {
            let mut p_use = params.clone();
            if !a16 {
                for ob in 0..8 {
                    p_use[ob * 512 + 496] = 7;
                }
            }
            let g8_mxq = build_synthetic_global8_4bank_mxq(&weights, &p_use, &scales, a16);
            let single_mxq = build_synthetic_i8_mxq(k, n, &weights, &p_use, &scales);

            // 1. CpuSim 4-bank reassembly matches single-blob Single bit-for-bit (and handles A16).
            let pack_g8 = build_synthetic_mxqpack_entries(&[("proj.mxq", g8_mxq.clone())], a16);
            let proj_g8_sim = load_sharded_proj(
                &pack_g8,
                "proj",
                &PackBackend::CpuSim,
                None,
                &mut BankAllocator::new(4),
                None,
                true,
            )
            .unwrap();
            assert_eq!(proj_g8_sim.wave_size(), 1);
            assert_eq!(proj_g8_sim.shards[0].exec_mode, CoreMode::Global8);
            let input: Vec<f32> = (0..k).map(|i| ((i as f32) - 32.0) * 0.05).collect();
            let mut out_g8 = vec![0.0f32; n];
            let mut ns = 0u64;
            run_sharded_proj::<false>(
                &proj_g8_sim,
                &input,
                &PackBackend::CpuSim,
                None,
                None,
                1000,
                &mut out_g8,
                &mut ns,
            )
            .unwrap();
            assert!(out_g8.iter().all(|v| v.is_finite()));
            if !a16 {
                let pack_s = build_synthetic_mxqpack_entries(&[("proj.mxq", single_mxq)], false);
                let proj_s_sim = load_sharded_proj(
                    &pack_s,
                    "proj",
                    &PackBackend::CpuSim,
                    None,
                    &mut BankAllocator::new(4),
                    None,
                    true,
                )
                .unwrap();
                let mut out_s = vec![0.0f32; n];
                run_sharded_proj::<false>(
                    &proj_s_sim,
                    &input,
                    &PackBackend::CpuSim,
                    None,
                    None,
                    1000,
                    &mut out_s,
                    &mut ns,
                )
                .unwrap();
                assert_f32_bits(&out_g8, &out_s);
            } else {
                assert!(proj_g8_sim.shards[0].max_w_l2 > 0.0);
            }

            // 2. MockDevice 4-bank allocation, BAR4 RMI clearing across all 10 cores, dual-doorbell
            //    0x21 dispatch, and C0/C1 global IMEM bootstrap writes.
            let mock = Arc::new(MockDevice::new());
            // Pre-poison Global and Local RMI registers to simulate stale vendor dynamic-RMI state.
            for seq in [0usize, 1, 5, 6] {
                let rmi = core_seq_to_rmi_base(seq).unwrap();
                mock.reg_write32(rmi, 0xdead_beef).unwrap();
                mock.reg_write32(rmi + 4, 0x1234_5678).unwrap();
            }
            let dev: Arc<dyn AriesDevice> = mock.clone();
            dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
                .unwrap();
            let mut alloc = BankAllocator::new(4);
            let mut io = SharedIoArena::new(&dev, &mut alloc, 4096, 8192, false, true).unwrap();
            for seq in 0..10 {
                let rmi = core_seq_to_rmi_base(seq).unwrap();
                assert_eq!(
                    mock.reg_read32(rmi).unwrap(),
                    0,
                    "core {seq} RMI[0] not zeroed"
                );
                assert_eq!(
                    mock.reg_read32(rmi + 4).unwrap(),
                    0,
                    "core {seq} RMI[1] not zeroed"
                );
            }
            let proj_mock = load_sharded_proj(
                &pack_g8,
                "proj",
                &PackBackend::Mock,
                Some(&dev),
                &mut alloc,
                Some(&io),
                true,
            )
            .unwrap();
            assert_eq!(proj_mock.shards[0]._ddr.len(), 4);
            let mut banks_used = Vec::new();
            for d in &proj_mock.shards[0]._ddr {
                banks_used.push(((d.phy_addr() - ARIES_DRAM_BASE) >> 32) as usize);
            }
            assert_eq!(banks_used, vec![0, 1, 2, 3]);

            // Verify relocated ISA DMA_LOAD bank nibbles stay 8, 9, 10, 11 across the 4 banks.
            // With shared_io=true, Bank-0 resident window compacts out the [0x0000, 0x2000) I/O hole.
            let isa_phy = proj_mock.shards[0]._ddr[0].phy_addr() + (0x7000 - 0x2000);
            let mut isa_readback = vec![0u8; 64];
            dev.dma_read(isa_phy, &mut isa_readback).unwrap();
            for b in 0..4usize {
                let dma_lo = u32::from_le_bytes(
                    isa_readback[(2 * b + 1) * 8..(2 * b + 1) * 8 + 4]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(((dma_lo >> 8) & 0xf) as usize, 8 + b);
            }

            let seen_masks = Arc::new(std::sync::Mutex::new(Vec::<u32>::new()));
            let seen_masks_cb = seen_masks.clone();
            mock.set_compute_hook(Arc::new(move |sel, _req, _mem| {
                let mut mask = 0u32;
                for (i, &on) in sel.cores.iter().enumerate() {
                    if on {
                        mask |= 1u32 << i;
                    }
                }
                seen_masks_cb.lock().unwrap().push(mask);
            }));
            let mut out_mock = vec![0.0f32; n];
            run_sharded_proj::<false>(
                &proj_mock,
                &input,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut out_mock,
                &mut ns,
            )
            .unwrap();
            assert_eq!(*seen_masks.lock().unwrap(), vec![(1u32 << 0) | (1u32 << 5)]);

            // Verify both C0_GLOBAL and C1_GLOBAL IMEM received their respective bootstraps.
            let mut imem0 = vec![0u8; 72];
            let mut imem5 = vec![0u8; 72];
            dev.dma_read(core_seq_to_imem_addr(0).unwrap(), &mut imem0)
                .unwrap();
            dev.dma_read(core_seq_to_imem_addr(5).unwrap(), &mut imem5)
                .unwrap();
            assert_eq!(imem0[16], 0x00);
            assert_eq!(imem5[16], 0xC1);

            // 3. Single-bank fallback (`--banks 1`) remaps banks 1..3 into bank 0 and updates
            //    DMA_LOAD bank_src nibbles to 8.
            let mock1 = Arc::new(MockDevice::new());
            let dev1: Arc<dyn AriesDevice> = mock1.clone();
            dev1.lock_cores(CoreSelection::all(), LockCoreMode::All)
                .unwrap();
            let mut alloc1 = BankAllocator::new(1);
            let io1 = SharedIoArena::new(&dev1, &mut alloc1, 4096, 8192, false, true).unwrap();
            let proj_1b = load_sharded_proj(
                &pack_g8,
                "proj",
                &PackBackend::Mock,
                Some(&dev1),
                &mut alloc1,
                Some(&io1),
                true,
            )
            .unwrap();
            let isa_phy1 = proj_1b.shards[0]._ddr[0].phy_addr() + (0x7000 - 0x2000);
            let mut isa_rb1 = vec![0u8; 64];
            dev1.dma_read(isa_phy1, &mut isa_rb1).unwrap();
            for b in 0..4usize {
                let dma_lo = u32::from_le_bytes(
                    isa_rb1[(2 * b + 1) * 8..(2 * b + 1) * 8 + 4]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(
                    ((dma_lo >> 8) & 0xf) as usize,
                    8,
                    "bank {b} must remap to bank 8"
                );
            }
        }
    }

    #[test]
    fn eval_last_logits_and_prefill_npu_ms_match_eval_prompt_logits() {
        let h = 64usize;
        let vocab = 64usize;
        let cfg = json!({
            "model_type": "qwen3",
            "hidden_size": h,
            "intermediate_size": h,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": vocab,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 1e-6,
            "eos_token_id": [63]
        });
        let embed: Vec<f32> = (0..vocab * h)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let ones = vec![1.0f32; h];
        let ones_hd = vec![1.0f32; 32];
        let w_id = {
            let mut w = vec![0u8; 4096];
            for i in 0..64 {
                w[i * 64 + i] = 1;
            }
            w
        };
        let mut prm = vec![0u8; 512];
        prm[192..256].fill(1);
        prm[320..384].fill(1);
        prm[496] = 7;
        let sc64 = vec![0.1f32; 64];
        let w_2x = [w_id.clone(), w_id.clone()].concat();
        let prm_2x = [prm.clone(), prm.clone()].concat();
        let sc128 = vec![0.1f32; 128];
        let w_3x = [w_id.clone(), w_id.clone(), w_id.clone()].concat();
        let prm_3x = [prm.clone(), prm.clone(), prm.clone()].concat();
        let sc192 = vec![0.1f32; 192];
        let entries = vec![
            SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
            SynthEntry::tensor("layer_00_input_layernorm", vec![h as u64], &ones),
            SynthEntry::mxq(
                "layer_00_qkv_proj.mxq",
                build_synthetic_i8_mxq(h, 192, &w_3x, &prm_3x, &sc192),
            ),
            SynthEntry::tensor("layer_00_q_norm", vec![32], &ones_hd),
            SynthEntry::tensor("layer_00_k_norm", vec![32], &ones_hd),
            SynthEntry::mxq(
                "layer_00_o_proj.mxq",
                build_synthetic_i8_mxq(h, h, &w_id, &prm, &sc64),
            ),
            SynthEntry::tensor("layer_00_post_attention_layernorm", vec![h as u64], &ones),
            SynthEntry::mxq(
                "layer_00_gate_up_proj.mxq",
                build_synthetic_i8_mxq(h, 128, &w_2x, &prm_2x, &sc128),
            ),
            SynthEntry::mxq(
                "layer_00_down_proj.mxq",
                build_synthetic_i8_mxq(h, h, &w_id, &prm, &sc64),
            ),
            SynthEntry::tensor("final_norm", vec![h as u64], &ones),
            SynthEntry::mxq(
                "lm_head.mxq",
                build_synthetic_i8_mxq(h, vocab, &w_id, &prm, &sc64),
            ),
        ];
        let pack = write_synthetic_pack(ArchFamily::Qwen3, cfg, 0, &entries);
        let mut runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 32,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let prompt = [2u32, 7, 13, 21];
        let all_logits = runner.eval_prompt_logits(&prompt).unwrap();
        let (last_logits, prefill_ms, prefill_npu_ms) = runner.eval_last_logits(&prompt).unwrap();
        assert_f32_bits(&last_logits, &all_logits[all_logits.len() - vocab..]);
        assert!(prefill_ms >= 0.0 && prefill_npu_ms == 0.0);
        let rep = runner.generate_ids(&prompt, 2, false).unwrap();
        assert!(rep.prefill_ms >= 0.0 && rep.prefill_npu_ms == 0.0 && rep.prefill_host_ms >= 0.0);
    }

    // Keep the historical event fixture's (address, length) serialization. The
    // in-memory equality check also includes the payload actually sent to the device.
    #[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
    struct DeviceWrite(u64, usize, #[serde(skip)] [u8; 32]);

    impl DeviceWrite {
        fn new(addr: u64, bytes: &[u8]) -> Self {
            Self(addr, bytes.len(), crate::sha256_bytes(bytes))
        }
    }

    #[derive(serde::Serialize)]
    #[serde(rename_all = "snake_case")]
    enum DeviceEvent {
        DmaWrite(DeviceWrite),
        DmaRead(u64, usize, #[serde(skip)] Vec<u8>),
        ImemBatch(Vec<DeviceWrite>),
        Submit(Vec<CqBatchOp>),
        Wait(u32, u64),
    }

    struct FaultDevice {
        inner: Arc<MockDevice>,
        fail_bar4_regs_batch: std::sync::atomic::AtomicBool,
        fail_reg_write_at: Option<u64>,
        fail_submit_timeout: std::sync::atomic::AtomicBool,
        /// Flip one output byte on the read after the specified submit (1-based).
        corrupt_after_submit: Option<usize>,
        /// Accept submits from this count on (1-based) without computing, like a card that
        /// silently skips its stores.
        skip_compute_from_submit: Option<usize>,
        fail_unpin: std::sync::atomic::AtomicBool,
        submit_count_override: Option<u32>,
        bar4_block_delay_ms: u64,
        submit_calls: std::sync::atomic::AtomicUsize,
        imem_write_calls: std::sync::atomic::AtomicUsize,
        /// Number of upcoming `wait_done` calls that fail with a timeout.
        fail_waits: std::sync::Mutex<usize>,
        /// Submit to the device, then report a timeout: the dispatch runs but the caller cannot
        /// know.
        fail_submit_after_post: std::sync::atomic::AtomicBool,
        lock_calls: std::sync::atomic::AtomicUsize,
        unlock_calls: std::sync::atomic::AtomicUsize,
        free_calls: std::sync::atomic::AtomicUsize,
        /// Ordered log of submits, waits, and DMA and IMEM transfers.
        events: std::sync::Mutex<Vec<DeviceEvent>>,
        /// Delay added to every DDR DMA transfer (IMEM writes use `bar4_block_delay_ms`).
        dma_delay_ms: u64,
        ddr_writes: std::sync::atomic::AtomicUsize,
        ddr_reads: std::sync::atomic::AtomicUsize,
    }

    impl FaultDevice {
        fn new(inner: Arc<MockDevice>) -> Self {
            Self {
                inner,
                fail_bar4_regs_batch: std::sync::atomic::AtomicBool::new(false),
                fail_reg_write_at: None,
                fail_submit_timeout: std::sync::atomic::AtomicBool::new(false),
                corrupt_after_submit: None,
                skip_compute_from_submit: None,
                fail_unpin: std::sync::atomic::AtomicBool::new(false),
                submit_count_override: None,
                bar4_block_delay_ms: 0,
                submit_calls: std::sync::atomic::AtomicUsize::new(0),
                imem_write_calls: std::sync::atomic::AtomicUsize::new(0),
                fail_waits: std::sync::Mutex::new(0),
                fail_submit_after_post: std::sync::atomic::AtomicBool::new(false),
                lock_calls: std::sync::atomic::AtomicUsize::new(0),
                unlock_calls: std::sync::atomic::AtomicUsize::new(0),
                free_calls: std::sync::atomic::AtomicUsize::new(0),
                events: std::sync::Mutex::new(Vec::new()),
                dma_delay_ms: 0,
                ddr_writes: std::sync::atomic::AtomicUsize::new(0),
                ddr_reads: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        /// `(DDR DMA writes, DDR DMA reads, IMEM writes)` so far.
        fn transfer_counts(&self) -> (usize, usize, usize) {
            (
                Self::count(&self.ddr_writes),
                Self::count(&self.ddr_reads),
                Self::count(&self.imem_write_calls),
            )
        }

        fn ddr_transfer(&self, counter: &std::sync::atomic::AtomicUsize) {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.dma_delay_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(self.dma_delay_ms));
            }
        }

        fn log(&self, event: DeviceEvent) {
            self.events.lock().unwrap().push(event);
        }

        fn count(counter: &std::sync::atomic::AtomicUsize) -> usize {
            counter.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl AriesDevice for FaultDevice {
        fn backend_name(&self) -> &'static str {
            "fault-mock"
        }
        fn driver_info(&self) -> aries_ioctl::Result<aries_ioctl::DriverInfo> {
            self.inner.driver_info()
        }
        fn fast_info(&self) -> aries_ioctl::Result<Option<aries_ioctl::FastInfo>> {
            self.inner.fast_info()
        }
        fn telemetry(&self) -> aries_ioctl::Result<aries_ioctl::HardwareTelemetry> {
            self.inner.telemetry()
        }
        fn alloc_ddr(
            &self,
            byte_size: u64,
            align_log2: u8,
            fixed_addr: Option<u64>,
        ) -> aries_ioctl::Result<u64> {
            self.inner.alloc_ddr(byte_size, align_log2, fixed_addr)
        }
        fn free_ddr(&self, phy_addr: u64) -> aries_ioctl::Result<()> {
            self.free_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.free_ddr(phy_addr)
        }
        fn dma_write(&self, npu_phy_addr: u64, src: &[u8]) -> aries_ioctl::Result<()> {
            self.log(DeviceEvent::DmaWrite(DeviceWrite::new(npu_phy_addr, src)));
            if npu_phy_addr < ARIES_DRAM_BASE {
                self.imem_write_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if self.bar4_block_delay_ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(self.bar4_block_delay_ms));
                }
            } else {
                self.ddr_transfer(&self.ddr_writes);
            }
            self.inner.dma_write(npu_phy_addr, src)
        }
        fn dma_read(&self, npu_phy_addr: u64, dst: &mut [u8]) -> aries_ioctl::Result<()> {
            self.ddr_transfer(&self.ddr_reads);
            self.inner.dma_read(npu_phy_addr, dst)?;
            self.log(DeviceEvent::DmaRead(npu_phy_addr, dst.len(), dst.to_vec()));
            if self.corrupt_after_submit == Some(Self::count(&self.submit_calls)) {
                dst[64] ^= 1;
            }
            Ok(())
        }
        fn dma_unpin(&self, addr: u64, len: u64, dir: DmaDirection) -> aries_ioctl::Result<()> {
            if self.fail_unpin.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(aries_ioctl::IoctlError::InvalidArgument(
                    "injected shutdown unpin failure".into(),
                ));
            }
            self.inner.dma_unpin(addr, len, dir)
        }
        fn lock_cores(
            &self,
            requested: CoreSelection,
            mode: LockCoreMode,
        ) -> aries_ioctl::Result<aries_ioctl::CoreLockGrant> {
            self.lock_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.lock_cores(requested, mode)
        }
        fn unlock_cores(&self, selection: CoreSelection) -> aries_ioctl::Result<()> {
            self.unlock_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.unlock_cores(selection)
        }
        fn post_infer(&self, selection: CoreSelection) -> aries_ioctl::Result<()> {
            self.inner.post_infer(selection)
        }
        fn post_infer_cq(
            &self,
            selection: CoreSelection,
            cq_value: u32,
        ) -> aries_ioctl::Result<()> {
            self.inner.post_infer_cq(selection, cq_value)
        }
        fn wait_done(&self, selection: CoreSelection, timeout_ms: u64) -> aries_ioctl::Result<()> {
            self.log(DeviceEvent::Wait(selection.to_bitmask(), timeout_ms));
            let failing = {
                let mut left = self.fail_waits.lock().unwrap();
                let failing = *left > 0;
                *left = left.saturating_sub(1);
                failing
            };
            if failing {
                return Err(aries_ioctl::IoctlError::Timeout { timeout_ms });
            }
            self.inner.wait_done(selection, timeout_ms)
        }
        fn submit_batch(&self, ops: &[CqBatchOp]) -> aries_ioctl::Result<u32> {
            self.log(DeviceEvent::Submit(ops.to_vec()));
            self.submit_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self
                .fail_submit_timeout
                .load(std::sync::atomic::Ordering::SeqCst)
            {
                return Err(aries_ioctl::IoctlError::Timeout { timeout_ms: 1000 });
            }
            if let Some(count) = self.submit_count_override {
                return Ok(count);
            }
            if self
                .skip_compute_from_submit
                .is_some_and(|n| Self::count(&self.submit_calls) >= n)
            {
                return Ok(ops.len() as u32);
            }
            let posted = self.inner.submit_batch(ops);
            if self
                .fail_submit_after_post
                .load(std::sync::atomic::Ordering::SeqCst)
            {
                return Err(aries_ioctl::IoctlError::Timeout { timeout_ms: 1000 });
            }
            posted
        }
        fn process_snapshots(&self) -> aries_ioctl::Result<Vec<aries_ioctl::ProcessInfo>> {
            self.inner.process_snapshots()
        }
        fn reg_read32(&self, phys_off: u64) -> aries_ioctl::Result<u32> {
            self.inner.reg_read32(phys_off)
        }
        fn reg_write32(&self, phys_off: u64, val: u32) -> aries_ioctl::Result<()> {
            if self.fail_reg_write_at == Some(phys_off) {
                return Err(aries_ioctl::IoctlError::InvalidArgument(format!(
                    "injected reg_write32 fault at 0x{phys_off:x}"
                )));
            }
            self.inner.reg_write32(phys_off, val)
        }
        fn bar4_write_regs_batch(&self, writes: &[(u64, u32)]) -> aries_ioctl::Result<bool> {
            if self
                .fail_bar4_regs_batch
                .load(std::sync::atomic::Ordering::SeqCst)
            {
                return Ok(false);
            }
            self.inner.bar4_write_regs_batch(writes)
        }
        fn bar4_write_blocks_batch(&self, writes: &[(u64, &[u8])]) -> aries_ioctl::Result<bool> {
            self.log(DeviceEvent::ImemBatch(
                writes
                    .iter()
                    .map(|(addr, bytes)| DeviceWrite::new(*addr, bytes))
                    .collect(),
            ));
            for (addr, _) in writes {
                if *addr < ARIES_DRAM_BASE {
                    self.imem_write_calls
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if self.bar4_block_delay_ms > 0 {
                        std::thread::sleep(std::time::Duration::from_millis(
                            self.bar4_block_delay_ms,
                        ));
                    }
                }
            }
            self.inner.bar4_write_blocks_batch(writes)
        }
    }

    fn build_synthetic_v8_inb_mxq(
        mode: CoreMode,
        ivg_mode_id: u32,
        weights: &[u8],
        params: &[u8],
        out_scales: &[f32],
    ) -> Vec<u8> {
        use aries_mxq::{MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};
        let k = 64u32;
        let n = out_scales.len() as u32;
        let mut out = Vec::new();
        out.extend_from_slice(&MXQ_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes()); // MXQv8
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.push(4);
        out.push(1);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0x0102_0308u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(b"mxcc");
        out.extend_from_slice(b"b32822b8");

        let mut mp = Vec::new();
        mp.push(0x82);
        mp.push(0xa4);
        mp.extend_from_slice(b"info");
        mp.push(0x84);
        mp.push(0xa6);
        mp.extend_from_slice(b"source");
        mp.push(0xa8);
        mp.extend_from_slice(b"mxcc-llm");
        mp.push(0xaa);
        mp.extend_from_slice(b"layerOrder");
        mp.push(0x91);
        mp.push(0xa3);
        mp.extend_from_slice(b"sg0");
        mp.push(0xae);
        mp.extend_from_slice(b"modelInputList");
        mp.push(0x91);
        mp.push(0xa3);
        mp.extend_from_slice(b"in0");
        mp.push(0xaf);
        mp.extend_from_slice(b"modelOutputList");
        mp.push(0x91);
        mp.push(0xa4);
        mp.extend_from_slice(b"out0");
        mp.push(0xa8);
        mp.extend_from_slice(b"mxcc_sim");
        mp.push(0x82);
        mp.push(0xab);
        mp.extend_from_slice(b"in_act_bits");
        mp.push(8);
        mp.push(0xac);
        mp.extend_from_slice(b"out_act_bits");
        mp.push(8);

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
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        let (mode_nibble, loc_cid, boots_seq): (u32, i16, Vec<usize>) = match mode {
            CoreMode::Single => (0x00, 1, vec![1]),
            CoreMode::Global4 => (0x03, -2, vec![0]),
            CoreMode::Global8 => (0x04, -2, vec![0, 5]),
            _ => unreachable!(),
        };

        out.extend_from_slice(b"@CRE");
        match mode {
            CoreMode::Single => {
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&1i16.to_le_bytes());
                out.extend_from_slice(&1u16.to_le_bytes());
                out.extend_from_slice(&0x00u32.to_le_bytes());
                out.extend_from_slice(&MXQ_SENTINEL);
            }
            CoreMode::Global4 => {
                out.extend_from_slice(&5u32.to_le_bytes());
                for (cid, mm) in [
                    (1i16, 0x23u32),
                    (2, 0x43),
                    (3, 0x83),
                    (4, 0x103),
                    (-2, 0x03),
                ] {
                    out.extend_from_slice(&cid.to_le_bytes());
                    out.extend_from_slice(&1u16.to_le_bytes());
                    out.extend_from_slice(&mm.to_le_bytes());
                    out.extend_from_slice(&MXQ_SENTINEL);
                }
            }
            CoreMode::Global8 => {
                out.extend_from_slice(&10u32.to_le_bytes());
                for cl in 1u16..=2 {
                    for (cid, mm) in [
                        (1i16, 0x24u32),
                        (2, 0x44),
                        (3, 0x84),
                        (4, 0x104),
                        (-2, 0x04),
                    ] {
                        out.extend_from_slice(&cid.to_le_bytes());
                        out.extend_from_slice(&cl.to_le_bytes());
                        out.extend_from_slice(&mm.to_le_bytes());
                        out.extend_from_slice(&MXQ_SENTINEL);
                    }
                }
            }
            _ => unreachable!(),
        }
        out.extend_from_slice(&MXQ_SENTINEL);

        let in_addr = ARIES_DRAM_BASE;
        let out_addr = ARIES_DRAM_BASE + 0x1000;
        let multi_bank = mode == CoreMode::Global8;
        let w_addrs: Vec<u64> = if multi_bank {
            vec![
                ARIES_DRAM_BASE + 0x2000,
                ARIES_DRAM_BASE + BANK_STRIDE,
                ARIES_DRAM_BASE + 2 * BANK_STRIDE,
                ARIES_DRAM_BASE + 3 * BANK_STRIDE,
            ]
        } else {
            vec![ARIES_DRAM_BASE + 0x2000]
        };
        let p_addr = ARIES_DRAM_BASE + 0x1_0000;
        let isa_addr = ARIES_DRAM_BASE + 0x1_2000;

        let write_loc = |buf: &mut Vec<u8>, addr: u64| {
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&loc_cid.to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&mode_nibble.to_le_bytes());
            buf.extend_from_slice(&0x3fu32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&addr.to_le_bytes());
        };

        // @IPT & @OPT
        for (tag, tname, addr, ch, scales_opt) in [
            (b"@IPT", b"in0".as_slice(), in_addr, k, None),
            (b"@OPT", b"out0".as_slice(), out_addr, n, Some(out_scales)),
        ] {
            out.extend_from_slice(tag);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(tname.len() as u32).to_le_bytes());
            out.extend_from_slice(tname);
            write_loc(&mut out, addr);
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            let flags = scales_opt.map_or(0u32, |s| u32::from(s.len() > 1));
            out.extend_from_slice(&flags.to_le_bytes());
            out.extend_from_slice(&7u16.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            for d in [1u32, 1, ch, 1, 1, ch, 1, 1, ch] {
                out.extend_from_slice(&d.to_le_bytes());
            }
            for d in [-1i32, -1, -1] {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            let mut sc_bytes = Vec::new();
            match scales_opt {
                None => sc_bytes.extend_from_slice(&(1.0f32 / 127.0).to_le_bytes()),
                Some(sc) => {
                    for &s in sc {
                        sc_bytes.extend_from_slice(&s.to_le_bytes());
                    }
                }
            }
            out.extend_from_slice(&sc_bytes);
            out.extend_from_slice(&mxq_byte_sum(&sc_bytes).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
            out.extend_from_slice(&MXQ_SENTINEL);
        }

        // @SQL (0)
        out.extend_from_slice(b"@SQL");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @BIN: ONLY static weights + params (NO 0xFF40 or 0xFF14 here!)
        let bank_w = weights.len() / w_addrs.len();
        out.extend_from_slice(b"@BIN");
        out.extend_from_slice(&((w_addrs.len() + 1) as u32).to_le_bytes());
        let write_blob_head = |buf: &mut Vec<u8>, kind: u32, addr: u64, data: &[u8]| {
            buf.extend_from_slice(&kind.to_le_bytes());
            write_loc(buf, addr);
            buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
            buf.extend_from_slice(data);
            buf.extend_from_slice(&mxq_byte_sum(data).to_le_bytes());
            buf.extend_from_slice(&MXQ_SENTINEL);
        };
        for (b, &wa) in w_addrs.iter().enumerate() {
            write_blob_head(&mut out, 0xFF4C, wa, &weights[b * bank_w..(b + 1) * bank_w]);
        }
        write_blob_head(&mut out, 0xFF44, p_addr, params);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @RMI (0) + @CAD (0)
        out.extend_from_slice(b"@RMI");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(b"@CAD");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @INB: 0xFF40 ISA stream + 0xFF14 bootstrap(s), each with inline relocation + variant_id=0
        let mut isa_bytes = Vec::with_capacity(w_addrs.len() * 16);
        for (b, &wa) in w_addrs.iter().enumerate() {
            isa_bytes.extend_from_slice(&((wa & 0xFFFF_FFFF) as u32).to_le_bytes());
            isa_bytes.extend_from_slice(&0x2000_0022u32.to_le_bytes());
            isa_bytes.extend_from_slice(&((8 + b as u32) << 8).to_le_bytes());
            isa_bytes.extend_from_slice(&0x0c20_0000u32.to_le_bytes());
        }
        let write_regions = |buf: &mut Vec<u8>| {
            let n_reg = 3 + w_addrs.len();
            buf.extend_from_slice(&(n_reg as u32).to_le_bytes());
            for (addr, sz, kind) in [(in_addr, 4096u64, 1u32), (out_addr, 4096, 2)] {
                buf.extend_from_slice(&addr.to_le_bytes());
                buf.extend_from_slice(&sz.to_le_bytes());
                buf.extend_from_slice(&kind.to_le_bytes());
                buf.extend_from_slice(&MXQ_SENTINEL);
            }
            for &wa in &w_addrs {
                buf.extend_from_slice(&wa.to_le_bytes());
                buf.extend_from_slice(&(bank_w as u64).to_le_bytes());
                buf.extend_from_slice(&5u32.to_le_bytes());
                buf.extend_from_slice(&MXQ_SENTINEL);
            }
            buf.extend_from_slice(&p_addr.to_le_bytes());
            buf.extend_from_slice(&4096u64.to_le_bytes());
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&MXQ_SENTINEL);
        };

        out.extend_from_slice(b"@INB");
        out.extend_from_slice(&((1 + boots_seq.len()) as u32).to_le_bytes());
        // 0xFF40 ISA with inline patches for all weight banks
        write_blob_head(&mut out, 0xFF40, isa_addr, &isa_bytes);
        write_regions(&mut out);
        out.extend_from_slice(&(w_addrs.len() as u32).to_le_bytes());
        for (b, &wa) in w_addrs.iter().enumerate() {
            out.extend_from_slice(&wa.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&((2 * b) as u32).to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&((2 * b + 1) as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // variant_id = 0

        // 0xFF14 IMEM bootstrap(s) with inline patch for isa_addr
        for &seq in &boots_seq {
            let boot_addr = core_seq_to_imem_addr(seq).unwrap();
            let mut boot = program_loader((isa_addr & 0xFFFF_FFFF) as u32);
            boot[16] = seq as u8;
            write_blob_head(&mut out, 0xFF14, boot_addr, &boot);
            write_regions(&mut out);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&isa_addr.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
            out.extend_from_slice(&0u32.to_le_bytes()); // variant_id = 0
        }
        out.extend_from_slice(&MXQ_SENTINEL);

        // @IVG: 1 mode table with ivg_mode_id and 1 unconditional variant (idx 0)
        out.extend_from_slice(b"@IVG");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&ivg_mode_id.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        let vname = b"default";
        out.extend_from_slice(&(vname.len() as u32).to_le_bytes());
        out.extend_from_slice(vname);
        out.extend_from_slice(&0u32.to_le_bytes()); // variant_idx
        for _ in 0..4 {
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // cond count
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        out
    }

    #[test]
    fn mxqv8_inb_single_global4_global8_loads_relocates_and_dispatches_1_and_4_banks() {
        let k = 64usize;
        let n = 512usize;
        let weights = vec![1u8; 8 * 4096];
        let mut params = vec![0u8; 8 * 512];
        for ob in 0..8 {
            params[ob * 512 + 192..ob * 512 + 256].fill(1);
            params[ob * 512 + 320..ob * 512 + 384].fill(1);
            params[ob * 512 + 496] = 7;
        }
        let scales = vec![0.02f32; n];
        let input = vec![0.5f32; k];

        for (mode, ivg_id, expected_mask, expected_seqs) in [
            (CoreMode::Single, 0x80u32, 1u32 << 1, vec![1usize]),
            (CoreMode::Global4, 0x83, 1u32 << 0, vec![0usize]),
            (
                CoreMode::Global8,
                0x84,
                (1u32 << 0) | (1u32 << 5),
                vec![0usize, 5],
            ),
        ] {
            let v8_mxq = build_synthetic_v8_inb_mxq(mode, ivg_id, &weights, &params, &scales);
            let pack = build_synthetic_mxqpack_entries(&[("proj.mxq", v8_mxq)], false);

            for num_banks in [1usize, 4usize] {
                let mock = Arc::new(MockDevice::new());
                let dev: Arc<dyn AriesDevice> = mock.clone();
                dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
                    .unwrap();
                let mut alloc = BankAllocator::new(num_banks);
                let mut io = SharedIoArena::new(&dev, &mut alloc, 4096, 8192, false, true).unwrap();
                let proj = load_sharded_proj(
                    &pack,
                    "proj",
                    &PackBackend::Mock,
                    Some(&dev),
                    &mut alloc,
                    Some(&io),
                    true,
                )
                .unwrap_or_else(|e| panic!("v8 {mode:?} banks={num_banks} load failed: {e}"));
                assert_eq!(proj.shards[0].exec_mode, mode);
                let loaded_seqs: Vec<usize> =
                    proj.shards[0].imem_boots.iter().map(|(s, _)| *s).collect();
                assert_eq!(loaded_seqs, expected_seqs);

                let seen_masks = Arc::new(std::sync::Mutex::new(Vec::<u32>::new()));
                let seen_cb = seen_masks.clone();
                mock.set_compute_hook(Arc::new(move |sel, _req, _mem| {
                    let mut mask = 0u32;
                    for (i, &on) in sel.cores.iter().enumerate() {
                        if on {
                            mask |= 1u32 << i;
                        }
                    }
                    seen_cb.lock().unwrap().push(mask);
                }));
                let mut out = vec![0.0f32; n];
                let mut ns = 0u64;
                run_sharded_proj::<false>(
                    &proj,
                    &input,
                    &PackBackend::Mock,
                    Some(&dev),
                    Some(&mut io),
                    1000,
                    &mut out,
                    &mut ns,
                )
                .unwrap();
                assert_eq!(*seen_masks.lock().unwrap(), vec![expected_mask]);

                // Confirm Global8 inline relocations updated bank nibbles correctly on both 1 and 4 banks.
                // With shared_io=true, Bank-0 resident window compacts out the [0x0000, 0x2000) I/O hole.
                if mode == CoreMode::Global8 {
                    let isa_phy = proj.shards[0]._ddr[0].phy_addr() + (0x1_2000 - 0x2000);
                    let mut isa_rb = vec![0u8; 64];
                    dev.dma_read(isa_phy, &mut isa_rb).unwrap();
                    for b in 0..4usize {
                        let dma_lo = u32::from_le_bytes(
                            isa_rb[(2 * b + 1) * 8..(2 * b + 1) * 8 + 4]
                                .try_into()
                                .unwrap(),
                        );
                        let expected_bank = if num_banks == 1 { 8 } else { 8 + b };
                        assert_eq!(((dma_lo >> 8) & 0xf) as usize, expected_bank);
                    }
                }
            }
        }

        // Mismatched @IVG mode_id (Global8 @CRE labeled with Single 0x80) MUST be rejected.
        let bad_v8 =
            build_synthetic_v8_inb_mxq(CoreMode::Global8, 0x80, &weights, &params, &scales);
        let bad_pack = build_synthetic_mxqpack_entries(&[("proj.mxq", bad_v8)], false);
        let mock = Arc::new(MockDevice::new());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let io = SharedIoArena::new(&dev, &mut alloc, 4096, 8192, false, true).unwrap();
        let err = load_sharded_proj(
            &bad_pack,
            "proj",
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .err()
        .expect("mismatched @IVG must fail");
        assert!(err.to_string().contains("@IVG"), "unexpected error: {err}");
    }

    #[test]
    fn static_rmi_clear_propagates_register_write_error() {
        let mock = Arc::new(MockDevice::new());
        let c1_global_rmi1 = core_seq_to_rmi_base(5).unwrap() + 4;
        mock.reg_write32(c1_global_rmi1, 0x1357).unwrap();

        let mut fault = FaultDevice::new(mock.clone());
        fault
            .fail_bar4_regs_batch
            .store(true, std::sync::atomic::Ordering::SeqCst);
        fault.fail_reg_write_at = Some(c1_global_rmi1);
        let dev: Arc<dyn AriesDevice> = Arc::new(fault);
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let err = SharedIoArena::new(&dev, &mut alloc, 4096, 8192, false, true)
            .err()
            .expect("RMI clear failure must propagate");
        assert!(
            err.to_string().contains("RMI") || err.to_string().contains("injected"),
            "expected propagated RMI clear error, got: {err}"
        );
        assert_eq!(mock.reg_read32(c1_global_rmi1).unwrap(), 0x1357);
    }

    #[test]
    fn submit_batch_timeout_poisons_runner_and_blocks_retry() {
        let k = 64usize;
        let n = 512usize;
        let weights = vec![1u8; 8 * 4096];
        let mut params = vec![0u8; 8 * 512];
        for ob in 0..8 {
            params[ob * 512 + 192..ob * 512 + 256].fill(1);
            params[ob * 512 + 320..ob * 512 + 384].fill(1);
            params[ob * 512 + 496] = 7;
        }
        let scales = vec![0.02f32; n];
        let g8_mxq = build_synthetic_global8_4bank_mxq(&weights, &params, &scales, false);
        let pack = build_synthetic_mxqpack_entries(&[("proj.mxq", g8_mxq)], false);

        let mock = Arc::new(MockDevice::new());
        let fault = Arc::new(FaultDevice::new(mock));
        fault
            .fail_submit_timeout
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let dev: Arc<dyn AriesDevice> = fault.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 4096, 8192, false, true).unwrap();
        let proj = load_sharded_proj(
            &pack,
            "proj",
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();

        let input = vec![0.5f32; k];
        let mut out = vec![0.0f32; n];
        let mut ns = 0u64;
        let first_err = run_sharded_proj::<false>(
            &proj,
            &input,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut out,
            &mut ns,
        )
        .unwrap_err();
        assert!(
            first_err.to_string().contains("timed out")
                || first_err.to_string().contains("Timeout")
        );
        let submits_after_first = fault.submit_calls.load(std::sync::atomic::Ordering::SeqCst);
        let imems_after_first = fault
            .imem_write_calls
            .load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(submits_after_first, 1);
        assert!(imems_after_first > 0);

        // Even if the device would accept another submit, the poisoned arena MUST block retry
        // before touching IMEM or submitting again.
        fault
            .fail_submit_timeout
            .store(false, std::sync::atomic::Ordering::SeqCst);
        let second_err = run_sharded_proj::<false>(
            &proj,
            &input,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut out,
            &mut ns,
        )
        .unwrap_err();
        assert!(
            second_err.to_string().contains("poisoned"),
            "expected poisoned runner error, got: {second_err}"
        );
        assert_eq!(
            fault.submit_calls.load(std::sync::atomic::Ordering::SeqCst),
            submits_after_first
        );
        assert_eq!(
            fault
                .imem_write_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            imems_after_first
        );
    }

    #[test]
    fn bank_allocator_enforces_strict_one_bank_limit() {
        let mock = Arc::new(MockDevice::new());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        // Fill all but 64 KiB of Bank 0 (4 GiB) so one 64 KiB block fits and the next must fail.
        let bank_bytes = 4u64 * 1024 * 1024 * 1024;
        let _hold = dev
            .alloc_ddr(bank_bytes - 65_536, 12, Some(ARIES_DRAM_BASE))
            .expect("reserve all but 64 KiB of bank 0");

        let mut alloc = BankAllocator::new(1);
        // One 64 KiB block still fits in Bank 0 and must stay in Bank 0.
        let small = alloc.alloc(&dev, 4096).expect("64 KiB fits in bank 0");
        assert_eq!((small.phy_addr() - ARIES_DRAM_BASE) / BANK_STRIDE, 0);

        // Bank 0 is now full: both alloc() and alloc_in_bank(1, ..) MUST fail instead of spilling to Bank 1.
        let err_alloc = alloc
            .alloc(&dev, 65_536)
            .err()
            .expect("alloc must fail when 1-bank limit is exhausted");
        assert!(
            err_alloc.to_string().contains("--banks 1") || err_alloc.to_string().contains("bank 1"),
            "unexpected alloc error: {err_alloc}"
        );
        let err_in_bank = alloc
            .alloc_in_bank(&dev, 1, 65_536)
            .err()
            .expect("alloc_in_bank must fail when 1-bank limit is exhausted");
        assert!(
            err_in_bank.to_string().contains("--banks 1")
                || err_in_bank.to_string().contains("bank 1"),
            "unexpected alloc_in_bank error: {err_in_bank}"
        );
    }

    #[test]
    fn prefill_npu_ms_measures_only_submit_wait_excluding_bar4_staging() {
        let k = 64usize;
        let n = 512usize;
        let weights = vec![1u8; 8 * 4096];
        let mut params = vec![0u8; 8 * 512];
        for ob in 0..8 {
            params[ob * 512 + 192..ob * 512 + 256].fill(1);
            params[ob * 512 + 320..ob * 512 + 384].fill(1);
            params[ob * 512 + 496] = 7;
        }
        let scales = vec![0.02f32; n];
        let g8_mxq = build_synthetic_global8_4bank_mxq(&weights, &params, &scales, false);
        let pack = build_synthetic_mxqpack_entries(&[("proj.mxq", g8_mxq)], false);

        let mock = Arc::new(MockDevice::new());
        let mut fault = FaultDevice::new(mock);
        fault.bar4_block_delay_ms = 12;
        let dev: Arc<dyn AriesDevice> = Arc::new(fault);
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 4096, 8192, false, true).unwrap();
        let proj = load_sharded_proj(
            &pack,
            "proj",
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();

        let input = vec![0.5f32; k];
        let mut out = vec![0.0f32; n];
        let mut npu_ns = 0u64;
        let t0 = Instant::now();
        run_sharded_proj::<false>(
            &proj,
            &input,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut out,
            &mut npu_ns,
        )
        .unwrap();
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let npu_ms = npu_ns as f64 / 1e6;
        assert!(
            wall_ms >= 20.0,
            "expected >= 20 ms BAR4 staging delay, got wall={wall_ms:.2} ms"
        );
        assert!(
            npu_ms < 5.0,
            "npu_ms must measure only submit_batch wait (got {npu_ms:.2} ms vs wall {wall_ms:.2} ms)"
        );
    }

    /// Build a synthetic 4-bank Global8 dual-variant MXQv8 container (`decode_m1` + `prefill_m{M}`)
    /// with a large `[0x0000, io_hole_bytes)` Bank-0 I/O prefix before resident weights/params/ISA.
    fn build_synthetic_dual_variant_global8_mxq(
        weights: &[u8],
        params: &[u8],
        out_scales: &[f32],
        m_prefill: usize,
        layout_tag: &str,
        io_hole_bytes: u64,
        a16: bool,
    ) -> Vec<u8> {
        build_synthetic_gemm_variants_global8_mxq(
            64,
            512,
            weights,
            params,
            out_scales,
            &[m_prefill],
            (0, "decode_m1", CoreMode::Global8),
            layout_tag,
            io_hole_bytes,
            a16,
        )
    }

    /// Synthetic 4-bank Global8 MXQv8 GEMM (`K x N`, `N` a multiple of 512) with a named one-row
    /// variant plus one `prefill_m{M}` variant per entry of `prefill_rows` (ascending).
    #[allow(clippy::too_many_arguments)]
    fn build_synthetic_gemm_variants_global8_mxq(
        k: u32,
        n: u32,
        weights: &[u8],
        params: &[u8],
        out_scales: &[f32],
        prefill_rows: &[usize],
        one_row: (u8, &str, CoreMode),
        layout_tag: &str,
        io_hole_bytes: u64,
        a16: bool,
    ) -> Vec<u8> {
        use aries_mxq::{MXQ_MAGIC, MXQ_SENTINEL, mxq_byte_sum};
        let (one_row_id, one_row_name, mode) = one_row;
        assert!(matches!(mode, CoreMode::Global8 | CoreMode::Global4));
        let hybrid = mode == CoreMode::Global4;
        assert!(k.is_multiple_of(64) && n.is_multiple_of(512));
        let oc_tiles = (n / 64) as usize;
        assert_eq!(weights.len(), oc_tiles * (k as usize / 64) * 4096);
        assert_eq!(params.len(), oc_tiles * 512);
        assert_eq!(out_scales.len(), n as usize);
        assert!(io_hole_bytes >= 0x2000 && io_hole_bytes.is_multiple_of(4096));
        let max_rows = prefill_rows.iter().copied().max().unwrap_or(1);

        fn mp_str(out: &mut Vec<u8>, s: &str) {
            assert!(s.len() < 32);
            out.push(0xa0 | (s.len() as u8));
            out.extend_from_slice(s.as_bytes());
        }

        let mut out = Vec::new();
        out.extend_from_slice(&MXQ_MAGIC);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes()); // MXQv8
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.push(1);
        out.push(0);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0x9988_7766u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(b"mxcc");
        out.extend_from_slice(b"00000003");

        // @MMA with mxcc_sim.gemm_variants_v1
        let mut mp = Vec::new();
        mp.push(0x82); // {info, mxcc_sim}
        mp_str(&mut mp, "info");
        mp.push(0x81);
        mp_str(&mut mp, "source");
        mp_str(&mut mp, "mxcc-llm");
        mp_str(&mut mp, "mxcc_sim");
        mp.push(0x83);
        mp_str(&mut mp, "in_act_bits");
        mp.push(if a16 { 16 } else { 8 });
        mp_str(&mut mp, "out_act_bits");
        mp.push(if a16 { 16 } else { 8 });
        mp_str(&mut mp, "gemm_variants_v1");
        mp.push(0x83);
        mp_str(&mut mp, "max_rows");
        mp.push(max_rows as u8);
        mp_str(&mut mp, "k_super_lim");
        mp.push(32);
        mp_str(&mut mp, "variants");
        mp.push(0x90 | (1 + prefill_rows.len() as u8));
        // The one-row variant.
        mp.push(if hybrid { 0x86 } else { 0x85 });
        if hybrid {
            mp_str(&mut mp, "core_mode");
            mp_str(&mut mp, "global4");
        }
        mp_str(&mut mp, "id");
        mp.push(one_row_id);
        mp_str(&mut mp, "rows");
        mp.push(1);
        mp_str(&mut mp, "input_layout");
        mp_str(&mut mp, "row_major");
        mp_str(&mut mp, "output_layout");
        mp_str(&mut mp, "row_major");
        mp_str(&mut mp, "k_super_lim");
        mp.push(32);
        // variants 1..: prefill_m{M}
        for (vid, &rows) in prefill_rows.iter().enumerate() {
            mp.push(0x85);
            mp_str(&mut mp, "id");
            mp.push(vid as u8 + 1);
            mp_str(&mut mp, "rows");
            mp.push(rows as u8);
            mp_str(&mut mp, "input_layout");
            mp_str(&mut mp, layout_tag);
            mp_str(&mut mp, "output_layout");
            mp_str(&mut mp, "planar_per_oc_tile");
            mp_str(&mut mp, "k_super_lim");
            mp.push(16);
        }

        out.extend_from_slice(b"@MMA");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0x1fe0u32.to_le_bytes());
        out.extend_from_slice(&(mp.len() as u32).to_le_bytes());
        out.extend_from_slice(&mp);
        out.extend_from_slice(&mxq_byte_sum(&mp).to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @GCX (20 zero bytes)
        out.extend_from_slice(b"@GCX");
        out.extend_from_slice(&[0u8; 20]);
        out.extend_from_slice(&MXQ_SENTINEL);

        // @BDY + @MTA
        out.extend_from_slice(b"@BDY");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(b"@MTA");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // @CRE (Global8: 10 entries across clusters 1 & 2)
        out.extend_from_slice(b"@CRE");
        out.extend_from_slice(&10u32.to_le_bytes());
        for cl in 1u16..=2 {
            for (cid, mm) in [
                (1i16, 0x24u32),
                (2, 0x44),
                (3, 0x84),
                (4, 0x104),
                (-2, 0x04),
            ] {
                out.extend_from_slice(&cid.to_le_bytes());
                out.extend_from_slice(&cl.to_le_bytes());
                out.extend_from_slice(&mm.to_le_bytes());
                out.extend_from_slice(&MXQ_SENTINEL);
            }
        }
        out.extend_from_slice(&MXQ_SENTINEL);

        let in_addr = ARIES_DRAM_BASE;
        let out_addr = ARIES_DRAM_BASE + (io_hole_bytes / 2);
        let w_addrs = [
            ARIES_DRAM_BASE + io_hole_bytes,
            ARIES_DRAM_BASE + BANK_STRIDE,
            ARIES_DRAM_BASE + 2 * BANK_STRIDE,
            ARIES_DRAM_BASE + 3 * BANK_STRIDE,
        ];
        let bank_w_pages = (weights.len() as u64 / 4).div_ceil(4096) * 4096;
        let params_pages = (params.len() as u64).div_ceil(4096) * 4096;
        let p_addr = ARIES_DRAM_BASE + io_hole_bytes + bank_w_pages.max(0x4000);
        let isa_base_addr = p_addr + params_pages.max(0x2000);

        let write_loc = |buf: &mut Vec<u8>, addr: u64| {
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&(-2i16).to_le_bytes());
            buf.extend_from_slice(&1u16.to_le_bytes());
            buf.extend_from_slice(&0x04u32.to_le_bytes());
            buf.extend_from_slice(&0x3fu32.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&addr.to_le_bytes());
        };

        let elem_mul = if a16 { 2u32 } else { 1u32 };
        for (tag, tname, addr, ch, scales_opt) in [
            (b"@IPT", b"in0".as_slice(), in_addr, k, None),
            (b"@OPT", b"out0".as_slice(), out_addr, n, Some(out_scales)),
        ] {
            out.extend_from_slice(tag);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(tname.len() as u32).to_le_bytes());
            out.extend_from_slice(tname);
            write_loc(&mut out, addr);
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            let flags = scales_opt.map_or(0u32, |s| u32::from(s.len() > 1));
            out.extend_from_slice(&flags.to_le_bytes());
            out.extend_from_slice(&7u16.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
            for d in [1u32, 1, ch, 1, 1, ch, 1, 1, ch * elem_mul] {
                out.extend_from_slice(&d.to_le_bytes());
            }
            for d in [-1i32, -1, -1] {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            let mut sc_bytes = Vec::new();
            match scales_opt {
                None => sc_bytes.extend_from_slice(&(1.0f32 / 127.0).to_le_bytes()),
                Some(sc) => {
                    for &s in sc {
                        sc_bytes.extend_from_slice(&s.to_le_bytes());
                    }
                }
            }
            out.extend_from_slice(&sc_bytes);
            out.extend_from_slice(&mxq_byte_sum(&sc_bytes).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
            out.extend_from_slice(&MXQ_SENTINEL);
        }

        out.extend_from_slice(b"@SQL");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        let write_blob_head = |buf: &mut Vec<u8>, kind: u32, addr: u64, data: &[u8]| {
            buf.extend_from_slice(&kind.to_le_bytes());
            write_loc(buf, addr);
            buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
            buf.extend_from_slice(data);
            buf.extend_from_slice(&mxq_byte_sum(data).to_le_bytes());
            buf.extend_from_slice(&MXQ_SENTINEL);
        };

        // @BIN: shared 4-bank weights + params (ZERO duplicate weight bytes across variants)
        let bank_w = weights.len() / 4;
        out.extend_from_slice(b"@BIN");
        out.extend_from_slice(&5u32.to_le_bytes());
        for (b, &wa) in w_addrs.iter().enumerate() {
            write_blob_head(&mut out, 0xFF4C, wa, &weights[b * bank_w..(b + 1) * bank_w]);
        }
        write_blob_head(&mut out, 0xFF44, p_addr, params);
        out.extend_from_slice(&MXQ_SENTINEL);

        out.extend_from_slice(b"@RMI");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(b"@CAD");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&MXQ_SENTINEL);

        // Minimal 64-bit ISA encoders for valid synthetic Global8 @INB streams (10 instruction
        // blobs + 2 128-byte bootstraps per variant).
        let push_inst = |buf: &mut Vec<u8>, hi: u32, lo: u32| {
            buf.extend_from_slice(&lo.to_le_bytes());
            buf.extend_from_slice(&hi.to_le_bytes());
        };
        let enc_movi = |r: u8, imm: u32| (0x2000_0000u32 | (u32::from(r) & 0x3f), imm);
        let enc_dma2d =
            |u: u8, a: u8, b: u8, c: u8, d: u8, e: u8, f: u8, bs: u8, bd: u8| -> (u32, u32) {
                let hi = 0x0c00_0000u32
                    | ((u32::from(u) & 7) << 21)
                    | ((u32::from(a) & 0x3f) << 15)
                    | ((u32::from(b) & 0x3f) << 9)
                    | ((u32::from(c) & 0x3f) << 3)
                    | ((u32::from(d) & 0x3f) >> 3);
                let lo = ((u32::from(d) & 7) << 29)
                    | ((u32::from(e) & 0x3f) << 23)
                    | ((u32::from(f) & 0x3f) << 17)
                    | ((u32::from(bs) & 0xf) << 8)
                    | (u32::from(bd) & 0xf);
                (hi, lo)
            };
        let enc_mac_rows = || -> (u32, u32) {
            let word = (0b00_0100u64 << 58) | (8u64 << 48);
            ((word >> 32) as u32, word as u32)
        };

        // @INB: 4 local streams, one controller and one boot per active cluster.
        let variants: Vec<(u32, u32)> = std::iter::once((u32::from(one_row_id), 1u32))
            .chain(
                prefill_rows
                    .iter()
                    .enumerate()
                    .map(|(i, &rows)| (i as u32 + 1, rows as u32)),
            )
            .collect();
        out.extend_from_slice(b"@INB");
        let blob_count = 12 * variants.len() as u32 - if hybrid { 6 } else { 0 };
        out.extend_from_slice(&blob_count.to_le_bytes());
        let in_row_bytes = k * elem_mul;
        let out_tile_bytes = 64 * elem_mul;
        let mut cursor = isa_base_addr;
        for &(vid, rows) in &variants {
            let clusters = if hybrid && rows == 1 { 1 } else { 2 };
            let tiles_per_core = n / (256 * clusters as u32);
            let mut local_addrs = [0u64; 8];
            let mut ctrl_addrs = [0u64; 2];
            for (cl, ctrl_slot) in ctrl_addrs[..clusters].iter_mut().enumerate() {
                for c in 0..4usize {
                    let gcore = cl * 4 + c;
                    let laddr = cursor;
                    cursor += 0x1000;
                    local_addrs[gcore] = laddr;

                    let mut lbytes = Vec::with_capacity(4096);
                    // Warm entry words 0..8 -> jump to cold entry 0x40
                    push_inst(&mut lbytes, 0x6800_0000, 0x40);
                    for _ in 1..8 {
                        push_inst(&mut lbytes, 0, 0);
                    }
                    // Cold entry word 8: MOVI r8=rows, multi-line 2D input DMA u=0 (lines=rows,
                    // chunk_len=in_row_bytes, stride=in_row_bytes), MAC_EXEC(r8), multi-line 2D
                    // output DMA u=5 (lines=rows, chunk_len=out_tile_bytes, stride=out_tile_bytes), HALT.
                    let (hi, lo) = enc_movi(8, rows);
                    push_inst(&mut lbytes, hi, lo);
                    let (hi, lo) = enc_movi(17, (in_addr - ARIES_DRAM_BASE) as u32);
                    push_inst(&mut lbytes, hi, lo);
                    let (hi, lo) = enc_movi(18, in_row_bytes);
                    push_inst(&mut lbytes, hi, lo);
                    let (hi, lo) = enc_movi(19, rows);
                    push_inst(&mut lbytes, hi, lo);
                    let (hi, lo) = enc_movi(21, 4096); // scratch large register for stride mutation tests
                    push_inst(&mut lbytes, hi, lo);
                    let (hi, lo) = enc_dma2d(0, 17, 18, 18, 19, 16, 18, 8, 0);
                    push_inst(&mut lbytes, hi, lo);
                    let (hi, lo) = enc_mac_rows();
                    push_inst(&mut lbytes, hi, lo);
                    let out_off = (out_addr - ARIES_DRAM_BASE) as u32
                        + (gcore as u32) * tiles_per_core * rows * out_tile_bytes;
                    let (hi, lo) = enc_movi(41, out_off);
                    push_inst(&mut lbytes, hi, lo);
                    let (hi, lo) = enc_movi(42, out_tile_bytes);
                    push_inst(&mut lbytes, hi, lo);
                    let (hi, lo) = enc_movi(43, rows * tiles_per_core);
                    push_inst(&mut lbytes, hi, lo);
                    let (hi, lo) = enc_dma2d(5, 40, 42, 42, 43, 41, 42, 0, 8);
                    push_inst(&mut lbytes, hi, lo);
                    push_inst(&mut lbytes, 0x7c00_0000, 0);
                    lbytes.resize(4096, 0);

                    write_blob_head(&mut out, 0xFF40, laddr, &lbytes);
                    // Inline reloc regions: in (1), out (2), 4 weights (5), params (6), local isa (3)
                    out.extend_from_slice(&8u32.to_le_bytes());
                    for (addr, sz, kind) in [
                        (in_addr, io_hole_bytes / 2, 1u32),
                        (out_addr, io_hole_bytes / 2, 2),
                    ] {
                        out.extend_from_slice(&addr.to_le_bytes());
                        out.extend_from_slice(&sz.to_le_bytes());
                        out.extend_from_slice(&kind.to_le_bytes());
                        out.extend_from_slice(&MXQ_SENTINEL);
                    }
                    for &wa in &w_addrs {
                        out.extend_from_slice(&wa.to_le_bytes());
                        out.extend_from_slice(&(bank_w as u64).to_le_bytes());
                        out.extend_from_slice(&5u32.to_le_bytes());
                        out.extend_from_slice(&MXQ_SENTINEL);
                    }
                    for (addr, sz, kind) in [(p_addr, params_pages, 6u32), (laddr, 4096, 3)] {
                        out.extend_from_slice(&addr.to_le_bytes());
                        out.extend_from_slice(&sz.to_le_bytes());
                        out.extend_from_slice(&kind.to_le_bytes());
                        out.extend_from_slice(&MXQ_SENTINEL);
                    }
                    if SYNTH_FULL_RELOC.with(std::cell::Cell::get) {
                        out.extend_from_slice(&2u32.to_le_bytes());
                        if SYNTH_MISBASED_IN.with(std::cell::Cell::get) {
                            push_patch(&mut out, in_addr, &[]);
                            push_patch(&mut out, out_addr, &[9, 15]);
                        } else {
                            push_patch(&mut out, in_addr, &[9]);
                            push_patch(&mut out, out_addr, &[15]);
                        }
                    } else {
                        out.extend_from_slice(&0u32.to_le_bytes()); // 0 patches
                    }
                    out.extend_from_slice(&vid.to_le_bytes());
                }

                // Cluster global controller loading the 4 local streams (4096 B each)
                let gaddr = cursor;
                cursor += 0x1000;
                *ctrl_slot = gaddr;
                let mut gbytes = Vec::with_capacity(256);
                push_inst(&mut gbytes, 0x6800_0000, 0x40);
                for _ in 1..8 {
                    push_inst(&mut gbytes, 0, 0);
                }
                let (hi, lo) = enc_movi(5, 0x1000);
                push_inst(&mut gbytes, hi, lo);
                let (hi, lo) = enc_movi(4, 1);
                push_inst(&mut gbytes, hi, lo);
                for c in 0..4usize {
                    let laddr = local_addrs[cl * 4 + c];
                    let (hi, lo) = enc_movi(2, (laddr - ARIES_DRAM_BASE) as u32);
                    push_inst(&mut gbytes, hi, lo);
                    let (hi, lo) = enc_movi(3, 0x0080_0000 + ((c as u32) << 24));
                    push_inst(&mut gbytes, hi, lo);
                    let (hi, lo) = enc_dma2d(0, 2, 5, 5, 4, 3, 5, 8, 1);
                    push_inst(&mut gbytes, hi, lo);
                }
                push_inst(&mut gbytes, 0x7c00_0000, 0);
                write_blob_head(&mut out, 0xFF40, gaddr, &gbytes);
                out.extend_from_slice(&8u32.to_le_bytes());
                for (addr, sz, kind) in [
                    (in_addr, io_hole_bytes / 2, 1u32),
                    (out_addr, io_hole_bytes / 2, 2),
                ] {
                    out.extend_from_slice(&addr.to_le_bytes());
                    out.extend_from_slice(&sz.to_le_bytes());
                    out.extend_from_slice(&kind.to_le_bytes());
                    out.extend_from_slice(&MXQ_SENTINEL);
                }
                for &wa in &w_addrs {
                    out.extend_from_slice(&wa.to_le_bytes());
                    out.extend_from_slice(&(bank_w as u64).to_le_bytes());
                    out.extend_from_slice(&5u32.to_le_bytes());
                    out.extend_from_slice(&MXQ_SENTINEL);
                }
                for (addr, sz, kind) in [(p_addr, params_pages, 6u32), (gaddr, 4096, 3)] {
                    out.extend_from_slice(&addr.to_le_bytes());
                    out.extend_from_slice(&sz.to_le_bytes());
                    out.extend_from_slice(&kind.to_le_bytes());
                    out.extend_from_slice(&MXQ_SENTINEL);
                }
                if SYNTH_FULL_RELOC.with(std::cell::Cell::get) {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    for c in 0..4usize {
                        push_patch(&mut out, local_addrs[cl * 4 + c], &[10 + 3 * c as u32]);
                    }
                } else {
                    out.extend_from_slice(&0u32.to_le_bytes());
                }
                out.extend_from_slice(&vid.to_le_bytes());

                // 128-byte Global IMEM bootstrap (seq 0 or seq 5) loading `gaddr`
                let seq = cl * 5;
                let mut boot = program_loader((gaddr - ARIES_DRAM_BASE) as u32);
                while boot.len() < 128 {
                    push_inst(&mut boot, 0, 0);
                }
                write_blob_head(&mut out, 0xFF14, core_seq_to_imem_addr(seq).unwrap(), &boot);
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&gaddr.to_le_bytes());
                out.extend_from_slice(&4096u64.to_le_bytes());
                out.extend_from_slice(&3u32.to_le_bytes());
                out.extend_from_slice(&MXQ_SENTINEL);
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&gaddr.to_le_bytes());
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&1u32.to_le_bytes()); // movi word[1]
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&MXQ_SENTINEL);
                out.extend_from_slice(&vid.to_le_bytes());
            }
        }
        out.extend_from_slice(&MXQ_SENTINEL);

        // @IVG: 1 mode (Global8 = 0x84), the one-row variant, then prefill variants by rows.
        out.extend_from_slice(b"@IVG");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&0x84u32.to_le_bytes());
        out.extend_from_slice(&(variants.len() as u32).to_le_bytes());
        for (vname, vid, rows) in variants.iter().map(|&(vid, rows)| {
            let name = if rows == 1 {
                one_row_name.to_owned()
            } else {
                format!("prefill_m{rows}")
            };
            (name, vid, u64::from(rows))
        }) {
            out.extend_from_slice(&(vname.len() as u32).to_le_bytes());
            out.extend_from_slice(vname.as_bytes());
            out.extend_from_slice(&vid.to_le_bytes());
            for _ in 0..4 {
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&8193u32.to_le_bytes());
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&rows.to_le_bytes());
            out.extend_from_slice(&MXQ_SENTINEL);
            out.extend_from_slice(&MXQ_SENTINEL);
            out.extend_from_slice(&MXQ_SENTINEL);
        }
        out.extend_from_slice(&MXQ_SENTINEL);
        out.extend_from_slice(&MXQ_SENTINEL);
        out
    }

    /// The runners stay `Send + Sync`, so callers can keep sharing them across threads.
    #[test]
    fn runners_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<PackLlmRunner>();
        assert_send_sync::<Gemma4PackRunner>();
        assert_send_sync::<crate::pack_qwen::QwenLlamaPackRunner>();
    }

    /// Compiled output offset of `synthetic_mxqv8_qwen3_pack` projections (half the I/O hole).
    const SYNTH_OUT_OFF: u64 = 0x8_0000;

    thread_local! {
        /// Make `build_synthetic_gemm_variants_global8_mxq` emit reloc patches for every address
        /// a stream holds (input, output, local streams), as compiled packs do.
        static SYNTH_FULL_RELOC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// Let the tests that check the copy and trace logic past the IMEM-handoff refusal
        /// (tests only).
        pub(crate) static ALLOW_IMEM_HANDOFF: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };
        /// The last reason a projection kept one slot (tests only).
        pub(crate) static LAST_SLOT_REFUSAL: std::cell::RefCell<Option<String>> =
            const { std::cell::RefCell::new(None) };
        /// With [`SYNTH_FULL_RELOC`]: patch each local stream's input word against the output
        /// base, a reference a second-slot copy would move by the wrong delta.
        static SYNTH_MISBASED_IN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Write one reloc patch (`base`, list-0 words) in the MXQ layout.
    fn push_patch(out: &mut Vec<u8>, base: u64, words: &[u32]) {
        out.extend_from_slice(&base.to_le_bytes());
        out.extend_from_slice(&(words.len() as u32).to_le_bytes());
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&aries_mxq::MXQ_SENTINEL);
    }

    /// [`synthetic_gemm_hook`] for packs built with [`SYNTH_FULL_RELOC`]: every address comes
    /// from the relocated MOVI words themselves (bootstrap -> controller -> local streams ->
    /// input/output), so a stream copy that still pointed at slot 0 would read or write slot 0.
    fn synthetic_gemm_hook_reloc(
        inputs_seen: Arc<Mutex<BTreeSet<u64>>>,
    ) -> aries_ioctl::MockComputeHook {
        fn lo_word(mem: &aries_ioctl::MockMemorySpace, addr: u64, word: u64) -> u32 {
            let mut b = [0u8; 4];
            mem.read(addr + word * 8, &mut b);
            u32::from_le_bytes(b)
        }
        Arc::new(move |sel, _cq, mem| {
            for seq in [0usize, 5] {
                if !sel.cores[seq] {
                    continue;
                }
                let boot = core_seq_to_imem_addr(seq).unwrap();
                let ctrl = ARIES_DRAM_BASE + u64::from(lo_word(mem, boot, 1));
                for c in 0..4u64 {
                    let local = ARIES_DRAM_BASE + u64::from(lo_word(mem, ctrl, 10 + 3 * c));
                    let rows = lo_word(mem, local, 8);
                    let in_at = ARIES_DRAM_BASE + u64::from(lo_word(mem, local, 9));
                    let in_row = lo_word(mem, local, 10);
                    let out_at = ARIES_DRAM_BASE + u64::from(lo_word(mem, local, 15));
                    let out_tile = lo_word(mem, local, 16);
                    let lines = lo_word(mem, local, 17);
                    inputs_seen.lock().unwrap().insert(in_at);
                    let mut input = vec![0u8; (in_row * rows) as usize];
                    mem.read(in_at, &mut input);
                    let mut h = 0xcbf2_9ce4_8422_2325u64;
                    for &b in &input {
                        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
                    }
                    let salt = (seq as u64 * 4 + c) << 56;
                    let out: Vec<u8> = (0..(out_tile * lines) as u64)
                        .map(|j| {
                            let v = h.rotate_left((j % 61) as u32)
                                ^ j.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                                ^ salt;
                            (v >> 29) as u8
                        })
                        .collect();
                    mem.write(out_at, &out);
                }
            }
        })
    }

    /// Global8 stand-in for the compute of `build_synthetic_gemm_variants_global8_mxq`
    /// projections: decodes each dispatched cluster's bootstrap, controller, and local streams from
    /// simulated memory and fills every local core's output range with bytes derived from the exact
    /// input bytes that stream loads.
    fn synthetic_gemm_hook((in_base, out_base): (u64, u64)) -> aries_ioctl::MockComputeHook {
        fn lo_word(mem: &aries_ioctl::MockMemorySpace, addr: u64, word: u64) -> u32 {
            let mut b = [0u8; 4];
            mem.read(addr + word * 8, &mut b);
            u32::from_le_bytes(b)
        }
        Arc::new(move |sel, _cq, mem| {
            for seq in [0usize, 5] {
                if !sel.cores[seq] {
                    continue;
                }
                let boot = core_seq_to_imem_addr(seq).unwrap();
                let ctrl = ARIES_DRAM_BASE + u64::from(lo_word(mem, boot, 1));
                for c in 0..4u64 {
                    // The builder lays out each cluster's four local streams in the pages
                    // just below its controller; relocation keeps that layout.
                    let local = ctrl - (4 - c) * 0x1000;
                    let rows = lo_word(mem, local, 8);
                    let in_off = lo_word(mem, local, 9);
                    let in_row = lo_word(mem, local, 10);
                    let out_off = lo_word(mem, local, 15);
                    let out_tile = lo_word(mem, local, 16);
                    let lines = lo_word(mem, local, 17);
                    // The streams carry compiled offsets (input at 0, output at half the
                    // I/O hole); the runtime places the I/O buffers in the shared arena.
                    let mut input = vec![0u8; (in_row * rows) as usize];
                    mem.read(in_base + u64::from(in_off), &mut input);
                    let mut h = 0xcbf2_9ce4_8422_2325u64;
                    for &b in &input {
                        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
                    }
                    let salt = (seq as u64 * 4 + c) << 56;
                    let out: Vec<u8> = (0..(out_tile * lines) as u64)
                        .map(|j| {
                            let v = h.rotate_left((j % 61) as u32)
                                ^ j.wrapping_mul(0x9e37_79b9_7f4a_7c15)
                                ^ salt;
                            (v >> 29) as u8
                        })
                        .collect();
                    mem.write(out_base + u64::from(out_off) - SYNTH_OUT_OFF, &out);
                }
            }
        })
    }

    /// Two-layer Qwen3 pack whose projections are MXQv8 Global8 GEMMs with a `decode_m1`
    /// variant and one `prefill_m{M}` variant per entry of `prefill_rows`. Layer 0's gate/up
    /// projection has two shards, so it takes the regular (unstaged) batched path; every other
    /// projection is a single shard.
    pub(crate) fn synthetic_mxqv8_qwen3_pack(prefill_rows: &[usize]) -> TempPack {
        synthetic_mxqv8_qwen3_pack_with(prefill_rows, true)
    }

    /// [`synthetic_mxqv8_qwen3_pack`]; `shard_gate_up = false` makes every projection one shard.
    fn synthetic_mxqv8_qwen3_pack_with(prefill_rows: &[usize], shard_gate_up: bool) -> TempPack {
        synthetic_mxqv8_llm_pack(
            ArchFamily::Qwen3,
            prefill_rows,
            (0, "decode_m1"),
            shard_gate_up,
        )
    }

    fn synthetic_mxqv8_llm_pack(
        family: ArchFamily,
        prefill_rows: &[usize],
        one_row: (u8, &str),
        shard_gate_up: bool,
    ) -> TempPack {
        synthetic_mxqv8_llm_pack_bits(family, prefill_rows, one_row, shard_gate_up, true)
    }

    fn synthetic_mxqv8_llm_pack_bits(
        family: ArchFamily,
        prefill_rows: &[usize],
        one_row: (u8, &str),
        shard_gate_up: bool,
        a16: bool,
    ) -> TempPack {
        use crate::archive::{FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL};
        use crate::pack_qwen::tests::write_synthetic_pack_full;
        let (h, inter, vocab, heads, kv_heads, hd) = (512usize, 512usize, 512usize, 4, 2, 128);
        let cfg = if family == ArchFamily::Gemma4 {
            json!({
                "model_name": "synthetic-gemma4-mxqv8",
                "hidden_size": h, "intermediate_size": inter, "vocab_size": vocab,
                "num_hidden_layers": 2, "layer_types": ["sliding_attention", "full_attention"],
                "num_attention_heads": heads, "num_key_value_heads": kv_heads,
                "num_global_key_value_heads": kv_heads, "head_dim": hd, "global_head_dim": hd,
                "sliding_window": 8, "sliding_rope_theta": 10_000.0,
                "full_rope_theta": 1_000_000.0, "full_partial_rotary_factor": 0.25,
                "rms_norm_eps": 1e-6, "final_logit_softcapping": 30.0, "eos_token_ids": [vocab - 1],
            })
        } else {
            json!({
                "model_type": if family == ArchFamily::Llama3 { "llama" } else { "qwen3" },
                "hidden_size": h,
                "intermediate_size": inter,
                "num_hidden_layers": 2,
                "num_attention_heads": heads,
                "num_key_value_heads": kv_heads,
                "head_dim": hd,
                "vocab_size": vocab,
                "rope_theta": 1000000.0,
                "rms_norm_eps": 1e-6,
                "eos_token_id": [vocab - 1]
            })
        };
        let gemm = |name: String, k: usize, n: usize| {
            let weights: Vec<u8> = (0..(n / 64) * (k / 64) * 4096)
                .map(|i| ((i * 7 + n) % 251) as u8)
                .collect();
            let mut params = vec![0u8; (n / 64) * 512];
            for tile in params.as_chunks_mut::<512>().0 {
                tile[192..256].fill(1);
                tile[320..384].fill(1);
                tile[496] = 15;
            }
            let mxq = build_synthetic_gemm_variants_global8_mxq(
                k as u32,
                n as u32,
                &weights,
                &params,
                &vec![0.002f32; n],
                prefill_rows,
                (one_row.0, one_row.1, CoreMode::Global8),
                "planar_tile_major",
                0x10_0000,
                a16,
            );
            SynthEntry::mxq(name, mxq)
        };
        let embed: Vec<f32> = (0..vocab * h)
            .map(|i| ((i as f32) * 0.013).sin() * 0.5)
            .collect();
        let ones = |n: usize| vec![1.0f32; n];
        let mut entries = vec![
            SynthEntry::tensor("embed_tokens", vec![vocab as u64, h as u64], &embed),
            SynthEntry::tensor("final_norm", vec![h as u64], &ones(h)),
            gemm("lm_head.mxq".into(), h, vocab),
        ];
        for l in 0..2 {
            let name = |suffix: &str| format!("layer_{l:02}_{suffix}");
            entries.extend([
                SynthEntry::tensor(name("input_layernorm"), vec![h as u64], &ones(h)),
                SynthEntry::tensor(name("post_attention_layernorm"), vec![h as u64], &ones(h)),
                SynthEntry::tensor(name("q_norm"), vec![hd as u64], &ones(hd)),
                SynthEntry::tensor(name("k_norm"), vec![hd as u64], &ones(hd)),
                gemm(name("qkv_proj.mxq"), h, heads * hd + 2 * kv_heads * hd),
                gemm(name("o_proj.mxq"), heads * hd, h),
                gemm(name("down_proj.mxq"), inter, h),
            ]);
            if family == ArchFamily::Gemma4 {
                entries.extend([
                    SynthEntry::tensor(name("pre_feedforward_layernorm"), vec![h as u64], &ones(h)),
                    SynthEntry::tensor(
                        name("post_feedforward_layernorm"),
                        vec![h as u64],
                        &ones(h),
                    ),
                    SynthEntry::tensor(name("layer_scalar"), vec![1], &[1.0]),
                ]);
            }
            if l == 0 && shard_gate_up {
                entries.push(gemm(name("gate_up_proj_s0.mxq"), h, inter));
                entries.push(gemm(name("gate_up_proj_s1.mxq"), h, inter));
            } else {
                entries.push(gemm(name("gate_up_proj.mxq"), h, 2 * inter));
            }
        }
        write_synthetic_pack_full(
            family,
            cfg,
            false,
            None,
            &entries,
            if a16 {
                &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1]
            } else {
                &[FEATURE_BATCHED_GEMM_V1]
            },
            if a16 {
                FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL
            } else {
                FLAG_HAS_BATCHED_PREFILL
            },
        )
    }

    /// Load `pack` on `dev` (installed as the `Mock` backend device for this thread) and install
    /// the synthetic GEMM compute on `mock`, the memory behind `dev`.
    fn load_on_device(
        pack: &TempPack,
        mock: &MockDevice,
        dev: Arc<dyn AriesDevice>,
        overlap: bool,
        lag: usize,
    ) -> PackLlmRunner {
        load_on_device_with_options(
            pack,
            mock,
            dev,
            PackLlmOptions {
                prefill_overlap: overlap,
                prefill_overlap_lag: Some(lag),
                ..PackLlmOptions::default()
            },
        )
    }

    fn load_on_device_with_options(
        pack: &TempPack,
        mock: &MockDevice,
        dev: Arc<dyn AriesDevice>,
        opts: PackLlmOptions,
    ) -> PackLlmRunner {
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(dev));
        let runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                max_seq_len: 32,
                dispatch_stats: true,
                timeout_ms: 1000,
                ..opts
            },
        );
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        let runner = runner.unwrap();
        mock.set_compute_hook(synthetic_gemm_hook(runner.io_phys().unwrap()));
        runner
    }

    fn capture_dispatch_run(
        pack: &TempPack,
        opts: PackLlmOptions,
    ) -> (Vec<f32>, Vec<u32>, Vec<String>) {
        let mock = Arc::new(MockDevice::new());
        let fault = Arc::new(FaultDevice::new(mock.clone()));
        let mut runner = load_on_device_with_options(pack, &mock, fault.clone(), opts);
        // Two full chunks and a one-row tail for a pack with an M=2 variant.
        let prompt = [1, 2, 3, 4, 5];
        let logits = runner.eval_prompt_logits(&prompt).unwrap();
        let ids = runner
            .generate_ids(&prompt, 2, false)
            .unwrap()
            .generated_ids;
        drop(runner);
        let events = fault
            .events
            .lock()
            .unwrap()
            .iter()
            .map(|event| serde_json::to_string(event).unwrap())
            .collect();
        (logits, ids, events)
    }

    fn read_complete_dispatch_trace(path: &Path) -> Vec<serde_json::Value> {
        let mut lines: Vec<_> = std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(
            lines.pop().unwrap(),
            json!({ "kind": "summary", "dropped_records": 0 })
        );
        lines
    }

    fn m1_probe_options() -> crate::ProbeOptions {
        crate::ProbeOptions {
            backend: PackBackend::Mock,
            rows: 1,
            m1_stages: true,
            timeout_ms: PackLlmOptions::default().timeout_ms,
            num_banks: 4,
            seed: 1,
            repeats: 2,
            dma_noise_bytes: 0,
            dma_noise_reps: 0,
            scratch_bank: None,
            modes: vec!["seq".into()],
            reference_dir: None,
            write_reference: false,
            dump_failed_dir: None,
            placement: None,
        }
    }

    thread_local! {
        // Record the actual inputs to the production text GEMMs or vision row preparation.
        static M1_ROWS: std::cell::RefCell<Option<Vec<Vec<f32>>>> = const { std::cell::RefCell::new(None) };
    }

    pub(crate) fn note_m1_row(input: &[f32]) {
        M1_ROWS.with_borrow_mut(|rows| {
            if let Some(rows) = rows {
                rows.push(input.to_vec());
            }
        });
    }

    pub(crate) fn capture_m1_rows(run: impl FnOnce()) -> Vec<Vec<f32>> {
        M1_ROWS.set(Some(Vec::new()));
        run();
        M1_ROWS.take().unwrap()
    }

    #[derive(Debug, PartialEq, Eq)]
    struct Global8Wave {
        input: DeviceWrite,
        boots: Vec<DeviceWrite>,
        submit: serde_json::Value,
        read: (u64, usize),
    }

    /// Consume the entire suffix from the recorded load boundary. Every event has a
    /// fixed position, including each BAR4 fallback and the single probe-only fill.
    fn global8_waves(events: &[DeviceEvent], count: usize, probe: bool) -> Vec<Global8Wave> {
        use DeviceEvent::*;
        let width = 6 + usize::from(probe);
        assert_eq!(
            events.len(),
            count * width,
            "extra or missing post-load events"
        );
        events
            .chunks_exact(width)
            .map(|chunk| {
                let [
                    DmaWrite(input),
                    ImemBatch(boots),
                    DmaWrite(c0),
                    DmaWrite(c1),
                    Submit(ops),
                    DmaRead(addr, len, raw),
                ] = &chunk[usize::from(probe)..]
                else {
                    panic!("unexpected wave: {}", json!(chunk));
                };
                assert_eq!(boots, &[c0.clone(), c1.clone()]);
                assert_eq!(ops.len(), 1);
                assert_eq!(ops[0].core_mask, 0x21);
                assert_eq!(ops[0].cq_value, 0);
                assert_eq!(ops[0].flags, ARIES_OPEN_OP_WAIT_DONE);
                if probe {
                    let DmaWrite(fill) = &chunk[0] else {
                        panic!("missing poison")
                    };
                    // All fixture widths are tile-aligned. Check every byte and its destination.
                    let complement: Vec<_> = raw.iter().map(|b| !b).collect();
                    assert_eq!(fill, &DeviceWrite::new(*addr, &complement));
                }
                Global8Wave {
                    input: input.clone(),
                    boots: boots.clone(),
                    submit: json!(ops),
                    read: (*addr, *len),
                }
            })
            .collect()
    }

    /// Replay every projection in load order. The whole upload prefix must also match,
    /// so the runner's measured boundary identifies the probe's boundary independently
    /// of the first submit, input transfer or poison.
    fn replay_m1(
        pack: &TempPack,
        opts: &crate::ProbeOptions,
        inputs: &[(String, Vec<f32>)],
        uploads: &[DeviceEvent],
        expected: &[&Global8Wave],
    ) -> crate::ProbeReport {
        let probe = Arc::new(FaultDevice::new(Arc::new(MockDevice::new())));
        let names: Vec<_> = inputs.iter().map(|(name, _)| name.clone()).collect();
        let mut rows = inputs.iter();
        let report = crate::pack_probe::probe_with_inputs(
            &pack.0,
            &names,
            opts,
            || (probe.inner.clone(), probe.clone()),
            |name, k| {
                let (base, row) = rows.next().unwrap();
                assert_eq!(name, base);
                assert_eq!(row.len(), k);
                Ok(row.clone())
            },
        )
        .unwrap();
        assert_eq!(report.stopped, None);
        assert!(rows.next().is_none());
        assert_eq!(report.records.len(), names.len() * opts.repeats);
        let events = probe.events.lock().unwrap();
        let (loaded, post_load) = events.split_at(uploads.len());
        assert!(!loaded.is_empty());
        for (actual, expected) in loaded.iter().zip(uploads) {
            let (DeviceEvent::DmaWrite(a), DeviceEvent::DmaWrite(b)) = (actual, expected) else {
                panic!("unexpected event in load prefix")
            };
            assert_eq!(a, b, "load-time destination or payload differs");
        }
        let observed = global8_waves(post_load, expected.len() * opts.repeats, true);
        let mut observed = observed.iter();
        let mut offset = 0;
        for (i, group) in report.records.chunks_exact(opts.repeats).enumerate() {
            let shards = group[0].placement.len();
            assert!(shards > 0);
            for (repeat, record) in group.iter().enumerate() {
                assert_eq!(record.name, names[i]);
                assert_eq!(record.repeat, repeat);
                assert!(record.exact);
                assert_eq!((record.mismatches, record.raw_mismatches), (0, 0));
                assert_eq!(record.dispatches.len(), shards);
                assert_eq!(record.placement.len(), shards);
                assert_eq!(
                    record.poison_bytes,
                    record.dispatches.iter().map(|d| d.out_bytes).sum::<usize>()
                );
                for (j, (dispatch, sh)) in
                    record.dispatches.iter().zip(&record.placement).enumerate()
                {
                    let wave = observed.next().unwrap();
                    assert_eq!(wave, expected[offset + j], "{} repeat {repeat}", sh.name);
                    assert_eq!(&sh.name, &dispatch.name);
                    assert_eq!(
                        (sh.input.addr, sh.input.bytes),
                        (wave.input.0, wave.input.1)
                    );
                    assert_eq!((sh.output.addr, sh.output.bytes), wave.read);
                    assert_eq!((sh.input.bank, sh.output.bank), (0, 0));
                    assert_eq!(sh.weights.len(), 4);
                    assert_eq!(sh.params.len(), 1);
                    for region in sh.weights.iter().chain(&sh.params) {
                        assert_eq!(region.bank, (region.addr - ARIES_DRAM_BASE) / BANK_STRIDE);
                        assert!(loaded.iter().any(|e| matches!(e,
                            DeviceEvent::DmaWrite(DeviceWrite(a, n, _)) if (*a, *n) == (region.addr, region.bytes)
                        )));
                    }
                    assert_eq!(sh.imem.len(), wave.boots.len());
                    for (imem, write) in sh.imem.iter().zip(&wave.boots) {
                        assert_eq!(core_seq_to_imem_addr(imem.core_seq), Some(write.0));
                        assert_eq!((imem.addr, imem.bytes), (write.0, write.1));
                        assert_eq!(imem.sha256, crate::hex_encode(&write.2));
                    }
                }
            }
            offset += shards;
        }
        assert_eq!(offset, expected.len());
        assert!(observed.next().is_none());
        report
    }

    fn compare_greedy_decode(pack: TempPack, a16: bool) {
        let trace = TempPack(pack.0.with_extension("decode.jsonl"));
        let llm = Arc::new(FaultDevice::new(Arc::new(MockDevice::new())));
        let (mut runner, placement) = record_placement(|| {
            load_on_device_with_options(
                &pack,
                &llm.inner,
                llm.clone(),
                PackLlmOptions {
                    dispatch_trace: Some(trace.0.clone()),
                    ..PackLlmOptions::default()
                },
            )
        });
        let load_end = llm.events.lock().unwrap().len();
        // One prompt token keeps prefill on the same blocking one-row path. The
        // second generated token runs a full greedy decode including argmax.
        let rows = capture_m1_rows(|| {
            runner.generate_ids(&[1], 2, false).unwrap();
        });
        drop(runner);
        let events = llm.events.lock().unwrap();
        let (uploads, post_load) = events.split_at(load_end);
        let lines = read_complete_dispatch_trace(&trace.0);
        assert_eq!(lines[0]["kind"], "header");
        let issued = global8_waves(post_load, lines.len() - 1, false);
        assert_eq!(rows.len(), issued.len());
        let decode: Vec<_> = lines.iter().filter(|l| l["phase"] == "decode").collect();
        assert_eq!(decode.len(), if a16 { 10 } else { 9 });
        let mut inputs = Vec::new();
        let mut expected = Vec::new();
        for line in &decode {
            let seq = line["seq"].as_u64().unwrap() as usize;
            expected.push(&issued[seq]);
            let name = line["name"].as_str().unwrap().strip_suffix(".mxq").unwrap();
            if name.ends_with("_s1") {
                assert_eq!(rows[seq], rows[seq - 1]);
            } else {
                inputs.push((name.trim_end_matches("_s0").to_owned(), rows[seq].clone()));
            }
        }
        assert_eq!(inputs.len(), 9);
        assert_eq!(
            text_arena_requirements(&MxqPackArchive::open(&pack.0).unwrap()).unwrap(),
            placement.arena.map(|a| (a.max_in, a.max_out)).unwrap()
        );
        // Exercise both placement replay and the unplaced path used by reduced packs.
        for trace in [Some(placement), None] {
            let opts = crate::ProbeOptions {
                timeout_ms: 1000,
                placement: trace,
                ..m1_probe_options()
            };
            let report = replay_m1(&pack, &opts, &inputs, uploads, &expected);
            for record in &report.records {
                assert_eq!(record.poison_bytes, record.n * if a16 { 2 } else { 1 });
                for probe in &record.dispatches {
                    assert!(probe.wall_us >= probe.npu_us && probe.npu_us >= 0.0);
                    let actual = decode.iter().find(|l| l["name"] == probe.name).unwrap();
                    let probe = json!(probe);
                    for key in [
                        "name",
                        "variant",
                        "variant_id",
                        "site",
                        "mode",
                        "core_mask",
                        "m_rows",
                        "in_bytes",
                        "out_bytes",
                    ] {
                        assert_eq!(probe[key], actual[key], "{key} in {probe}");
                    }
                    assert_eq!(probe["variant"], "decode_m1");
                    assert_eq!(
                        probe["site"],
                        if record.name == "lm_head" {
                            "argmax"
                        } else {
                            "m1"
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn m1_probe_matches_greedy_decode_dispatches_and_cpu_sim_on_every_repeat() {
        compare_greedy_decode(synthetic_mxqv8_qwen3_pack(&[2]), true);
    }

    #[test]
    fn m1_probe_matches_llama_w8a8_decode() {
        compare_greedy_decode(
            synthetic_mxqv8_llm_pack_bits(ArchFamily::Llama3, &[2], (0, "decode_m1"), false, false),
            false,
        );
    }

    pub(crate) fn m1_vision_pack(block: usize, batched_ffn: bool) -> TempPack {
        let cfg = json!({
            "mm_kind": "gemma4_vision", "hidden_size": 512, "intermediate_size": 512,
            "num_hidden_layers": 1, "num_attention_heads": 8, "num_key_value_heads": 8,
            "head_dim": 64, "patch_size": 8, "pooling_kernel_size": 1,
            "position_embedding_size": 2, "default_output_length": 2,
            "rms_norm_eps": 1e-6, "rope_theta": 100.0, "text_hidden_size": 512
        });
        let mut entries = vec![
            SynthEntry::tensor("vision_pos_embed", vec![4, 512], &vec![0.0; 2048]),
            SynthEntry::tensor("vis_l00_clips", vec![28], &[-50.0, 50.0].repeat(14)),
        ];
        for norm in [
            "in_ln",
            "post_attn_ln",
            "pre_ff_ln",
            "post_ff_ln",
            "q_norm",
            "k_norm",
        ] {
            let n = if norm.ends_with("norm") { 64 } else { 512 };
            entries.push(SynthEntry::tensor(
                format!("vis_l00_{norm}"),
                vec![n as u64],
                &vec![1.0; n],
            ));
        }
        let mut params = vec![0u8; 8 * 512];
        for tile in params.as_chunks_mut::<512>().0 {
            tile[192..256].fill(1);
            tile[320..384].fill(1);
            tile[496] = 15;
        }
        for name in [
            "vision_patch_input_proj",
            "vis_l00_q_proj",
            "vis_l00_k_proj",
            "vis_l00_v_proj",
            "vis_l00_o_proj",
            "vis_l00_gate_proj",
            "vis_l00_up_proj",
            "vis_l00_down_proj",
            "vision_embed_proj",
        ] {
            let k = if name == "vision_patch_input_proj" {
                8 * 8 * 3
            } else {
                512
            };
            let weights: Vec<_> = (0..k * 512).map(|i| (i % 251) as u8).collect();
            let mxq = if batched_ffn && matches!(name, "vis_l00_gate_proj" | "vis_l00_down_proj") {
                build_synthetic_gemm_variants_global8_mxq(
                    k as u32,
                    512,
                    &weights,
                    &params,
                    &[0.01; 512],
                    &[64],
                    (0, "decode_m1", CoreMode::Global8),
                    "planar_tile_major",
                    0x10_0000,
                    false,
                )
            } else {
                build_synthetic_global8_4bank_mxq(&weights, &params, &[0.01; 512], false)
            };
            entries.push(SynthEntry::mxq(format!("{name}.mxq"), mxq));
        }
        if batched_ffn {
            assert_eq!(block, 0);
            crate::pack_qwen::tests::write_synthetic_pack_full(
                ArchFamily::Gemma4,
                cfg,
                false,
                None,
                &entries,
                &[FEATURE_BATCHED_GEMM_V1],
                crate::archive::FLAG_HAS_BATCHED_PREFILL,
            )
        } else {
            write_synthetic_pack(ArchFamily::Gemma4, cfg, block, &entries)
        }
    }

    fn load_m1_vision(
        pack: &TempPack,
        mm: &Arc<FaultDevice>,
    ) -> (crate::Gemma4MmEncoder, PlacementTrace) {
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mm.clone()));
        let (encoder, placement) = record_placement(|| {
            crate::Gemma4MmEncoder::load(
                &pack.0,
                PackLlmOptions {
                    backend: PackBackend::Mock,
                    ..PackLlmOptions::default()
                },
            )
        });
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        (encoder.unwrap(), placement)
    }

    #[test]
    fn m1_probe_matches_gemma4_encode_image_file_per_row_with_and_without_fwht() {
        // One patch takes run_sharded_proj directly. Multiple patches go through the
        // batched dispatcher's per-row fallback. Four also exercise dot4 attention.
        for (block, patches) in [(0, 2), (8, 2), (8, 1), (8, 4)] {
            let pack = m1_vision_pack(block, false);
            let image = TempPack(pack.0.with_extension("ppm"));
            let ppm = if patches == 4 {
                "P3\n2 2\n255\n255 32 64 0 128 48 22 64 16 11 252 93\n"
            } else {
                "P3\n2 1\n255\n255 32 64 0 128 48\n"
            };
            std::fs::write(&image.0, ppm).unwrap();
            let mm = Arc::new(FaultDevice::new(Arc::new(MockDevice::new())));
            let (mut encoder, placement) = load_m1_vision(&pack, &mm);
            let arena = placement.arena.unwrap();
            assert_eq!((arena.max_in, arena.max_out), (16_384, 16_384));
            let load_end = mm.events.lock().unwrap().len();
            // Vary every row, including the inputs to gate and down, so missing a
            // rotation or selecting the other row changes the staged DMA digest.
            let next = std::sync::atomic::AtomicUsize::new(0);
            mm.inner.set_compute_hook(Arc::new(move |_, _, mem| {
                let step = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let out: Vec<_> = (0..512)
                    .map(|i| ((i * 17 + step * 31) % 251) as u8)
                    .collect();
                mem.write(ARIES_DRAM_BASE + 65_536, &out);
            }));
            let rows = capture_m1_rows(|| {
                let (embeddings, _) = encoder.encode_image_file(&image.0, Some(patches)).unwrap();
                assert_eq!(embeddings.len(), patches);
            });
            drop(encoder);
            assert_eq!(placement.loads.len(), 9);
            assert_eq!(rows.len(), 9 * patches);
            assert_eq!(placement.loads[5].base_name, "vis_l00_gate_proj");
            assert_eq!(placement.loads[7].base_name, "vis_l00_down_proj");
            let events = mm.events.lock().unwrap();
            let (uploads, post_load) = events.split_at(load_end);
            let issued = global8_waves(post_load, 9 * patches, false);
            for i in [5, 7] {
                for pair in issued[patches * i..patches * (i + 1)].windows(2) {
                    assert_ne!(pair[0].input, pair[1].input);
                }
            }
            for row in 0..patches {
                let inputs: Vec<_> = placement
                    .loads
                    .iter()
                    .enumerate()
                    .map(|(i, load)| (load.base_name.clone(), rows[patches * i + row].clone()))
                    .collect();
                let expected: Vec<_> = issued.iter().skip(row).step_by(patches).collect();
                let report = replay_m1(&pack, &m1_probe_options(), &inputs, uploads, &expected);
                for record in report.records {
                    let d = &record.dispatches[0];
                    assert_eq!(d.name, format!("{}.mxq", record.name));
                    assert_eq!(
                        (d.mode, d.core_mask, d.m_rows),
                        (CoreMode::Global8, 0x21, 1)
                    );
                    assert_eq!(
                        (d.site, d.variant.as_str(), d.variant_id),
                        ("m1", "decode_m1", None)
                    );
                }
            }
        }
    }

    #[test]
    fn m1_probe_refuses_vision_pack_that_batches_gate_and_down() {
        let pack = m1_vision_pack(0, true);
        let image = TempPack(pack.0.with_extension("ppm"));
        std::fs::write(&image.0, b"P3\n2 1\n255\n255 32 64 0 128 48\n").unwrap();
        let mm = Arc::new(FaultDevice::new(Arc::new(MockDevice::new())));
        let (mut encoder, placement) = load_m1_vision(&pack, &mm);
        let arena = placement.arena.unwrap();
        assert_eq!((arena.max_in, arena.max_out), (64 * 512, 64 * 512));
        let load_end = mm.events.lock().unwrap().len();
        let (embeddings, _) = encoder.encode_image_file(&image.0, None).unwrap();
        assert_eq!(embeddings.len(), 2);
        drop(encoder);
        // Seven v7 projections fall back to two M=1 calls each. Gate and down
        // each stage one full M=64 variant with only two valid rows.
        let events = mm.events.lock().unwrap();
        let issued = global8_waves(&events[load_end..], 7 * 2 + 2, false);
        for (i, wave) in issued.iter().enumerate() {
            let bytes = if matches!(i, 10 | 13) { 64 * 512 } else { 512 };
            assert_eq!(wave.read.1, bytes);
            if i >= 2 {
                assert_eq!(wave.input.1, bytes);
            }
        }
        assert_m1_refused(&pack, "vis_l00_gate_proj", "batched_gemm_v1 vision");
    }

    #[test]
    fn m1_probe_matches_gemma4_text_decode() {
        compare_greedy_decode(
            synthetic_mxqv8_llm_pack(ArchFamily::Gemma4, &[2], (0, "decode_m1"), true),
            true,
        );
    }

    fn assert_m1_refused(pack: &TempPack, name: &str, reason: &str) {
        let err = crate::pack_probe::probe_with_mock(
            &pack.0,
            &[name.into()],
            &m1_probe_options(),
            || panic!("untested mode opened a device"),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("--m1-stages") && err.contains(reason), "{err}");
    }

    #[test]
    fn m1_probe_refuses_hybrid_global4_decode_on_global8_carrier() {
        // A nonzero decode ID and a Global8 prefill rule out checking variant zero,
        // the last variant or only the carrier's supported modes.
        let hybrid = build_synthetic_gemm_variants_global8_mxq(
            64,
            512,
            &[1; 8 * 4096],
            &[0; 8 * 512],
            &[1.0; 512],
            &[2],
            (7, "decode_m1", CoreMode::Global4),
            "planar_tile_major",
            0x10_0000,
            false,
        );
        let pack = crate::pack_qwen::tests::write_synthetic_pack_full(
            ArchFamily::Qwen3,
            json!({}),
            false,
            None,
            &[SynthEntry::mxq("p.mxq", hybrid)],
            &[FEATURE_BATCHED_GEMM_V1],
            crate::archive::FLAG_HAS_BATCHED_PREFILL,
        );
        // The normal batched probe must still load the one-boot decode program
        // and dispatch the two-boot prefill program.
        let opts = crate::ProbeOptions {
            rows: 2,
            m1_stages: false,
            ..m1_probe_options()
        };
        let report = crate::probe_pack_projections(&pack.0, &["p".into()], &opts).unwrap();
        assert_eq!(report.stopped, None);
        assert_eq!(report.records.len(), 2);
        assert_m1_refused(&pack, "p", "hybrid Global4 decode variant on Global8 MXQv8");
    }

    #[test]
    fn m1_probe_refuses_untested_modes_before_device_work() {
        let weights = [1; 8 * 4096];
        let params = [0; 8 * 512];
        let scales = [1.0; 512];
        let local = build_synthetic_v8_inb_mxq(CoreMode::Single, 0x80, &weights, &params, &scales);
        let global4 =
            build_synthetic_v8_inb_mxq(CoreMode::Global4, 0x83, &weights, &params, &scales);
        let v7 = build_synthetic_global8_4bank_mxq(&weights, &params, &scales, false);
        for (reason, entries) in [
            (
                "Single MXQv8",
                vec![SynthEntry::mxq("p.mxq", local.clone())],
            ),
            (
                "Single MXQv8",
                vec![
                    SynthEntry::mxq("p_s0.mxq", local.clone()),
                    SynthEntry::mxq("p_s1.mxq", local),
                ],
            ),
            ("Global4 MXQv8", vec![SynthEntry::mxq("p.mxq", global4)]),
            ("Global8 MXQv7", vec![SynthEntry::mxq("p.mxq", v7)]),
        ] {
            let pack = write_synthetic_pack(ArchFamily::Qwen3, json!({}), 0, &entries);
            assert_m1_refused(&pack, "p", reason);
        }
    }

    #[test]
    fn m1_probe_unplaced_nonbatched_pack_uses_large_config_dimensions() {
        let cfg = json!({
            "hidden_size": 64, "intermediate_size": 70_001, "num_hidden_layers": 1,
            "num_attention_heads": 1, "vocab_size": 600_001,
        });
        let mxq = build_synthetic_v8_inb_mxq(
            CoreMode::Global8,
            0x84,
            &[1; 8 * 4096],
            &[0; 8 * 512],
            &[1.0; 512],
        );
        let pack =
            write_synthetic_pack(ArchFamily::Qwen3, cfg, 0, &[SynthEntry::mxq("p.mxq", mxq)]);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        assert_eq!(text_arena_requirements(&reader).unwrap(), (70_016, 600_064));
        let report =
            crate::probe_pack_projections(&pack.0, &["p".into()], &m1_probe_options()).unwrap();
        assert_eq!(report.stopped, None);
        let placed = &report.records[0].placement[0];
        assert_eq!(placed.output.addr - placed.input.addr, 2 * 65_536);
        assert_eq!(placed.weights[0].addr - placed.output.addr, 10 * 65_536);
    }

    /// The probe's one-row dispatches on a `compile-linears` bundle are the ones
    /// `LinearsPack::run` issues, for a Global8 and a Global4 projection.
    #[test]
    fn m1_probe_matches_compile_linears_dispatches() {
        let mxq = |mode, id| {
            build_synthetic_v8_inb_mxq(mode, id, &[1; 8 * 4096], &[0; 8 * 512], &[1.0; 512])
        };
        let manifest = json!({
            "model_name": "test",
            "projections": [
                { "name": "p8", "role": "test", "n": 512, "k": 64 },
                { "name": "p4", "role": "test", "n": 512, "k": 64 },
            ],
        });
        let entries = [
            SynthEntry::mxq("p8.mxq", mxq(CoreMode::Global8, 0x84)),
            SynthEntry::mxq("p4.mxq", mxq(CoreMode::Global4, 0x83)),
            SynthEntry::config("linears_manifest.json", &manifest),
        ];
        let pack = write_synthetic_pack(ArchFamily::Vlm, json!({}), 0, &entries);
        let row: Vec<f32> = (0..64).map(|i| (i as f32 - 31.0) * 0.03).collect();
        let names = ["p8".to_owned(), "p4".to_owned()];

        let run_dev = Arc::new(FaultDevice::new(Arc::new(MockDevice::new())));
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(run_dev.clone()));
        let linears = crate::LinearsPack::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                ..PackLlmOptions::default()
            },
        );
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        let mut linears = linears.unwrap();
        for name in &names {
            linears.run(name, 1, &row, &mut [0.0; 512]).unwrap();
        }
        drop(linears);

        let probe_dev = Arc::new(FaultDevice::new(Arc::new(MockDevice::new())));
        let report = crate::pack_probe::probe_with_inputs(
            &pack.0,
            &names,
            &crate::ProbeOptions {
                repeats: 1,
                ..m1_probe_options()
            },
            || (probe_dev.inner.clone(), probe_dev.clone()),
            |_, _| Ok(row.clone()),
        )
        .unwrap();
        assert_eq!(report.stopped, None);
        let masks: Vec<_> = report
            .records
            .iter()
            .map(|r| {
                assert!(r.exact && r.poison_bytes == 512);
                assert_eq!(r.dispatches.len(), 1);
                (r.dispatches[0].mode, r.dispatches[0].core_mask)
            })
            .collect();
        assert_eq!(
            masks,
            [(CoreMode::Global8, 0x21), (CoreMode::Global4, 0x01)]
        );

        // The same events in the same order, apart from one output fill per probe dispatch.
        let outputs: Vec<_> = report
            .records
            .iter()
            .map(|r| r.placement[0].output.addr)
            .collect();
        let lines = |dev: &FaultDevice, skip_fill: bool| -> Vec<_> {
            dev.events
                .lock()
                .unwrap()
                .iter()
                .filter(|e| {
                    !(skip_fill
                        && matches!(e, DeviceEvent::DmaWrite(w) if outputs.contains(&w.0)))
                })
                .map(|e| match e {
                    DeviceEvent::DmaWrite(w) => format!("{w:?}"),
                    DeviceEvent::ImemBatch(w) => format!("{w:?}"),
                    other => json!(other).to_string(),
                })
                .collect()
        };
        let all = lines(&probe_dev, false).len();
        let probe = lines(&probe_dev, true);
        assert_eq!(all - probe.len(), 2, "one fill per dispatch");
        assert_eq!(probe, lines(&run_dev, false));

        // Without the manifest the bundle is not a pack-llm model, and Global4 stays refused.
        let bare = write_synthetic_pack(ArchFamily::Vlm, json!({}), 0, &entries[..2]);
        assert_m1_refused(&bare, "p8", "unsupported pack-llm architecture");
        assert_m1_refused(&bare, "p4", "Global4 MXQv8");
    }

    /// A `compile-linears` bundle with a one-row and an M = 2 variant and a host bias, its CpuSim
    /// reference, and a mock that stores the expected raw output of `rows` rows at every submit.
    fn checked_linears_fixture(
        rows: usize,
        skip_from: Option<usize>,
    ) -> (crate::LinearsPack, Arc<FaultDevice>, Vec<f32>, Vec<f32>) {
        let mxq = build_synthetic_gemm_variants_global8_mxq(
            64,
            512,
            &[1; 8 * 4096],
            &[0; 8 * 512],
            &[1.0; 512],
            &[2],
            (0, "decode_m1", CoreMode::Global8),
            "planar_tile_major",
            0x10_0000,
            false,
        );
        let manifest = json!({
            "model_name": "test",
            "projections": [{ "name": "p", "role": "test", "n": 512, "k": 64, "prefill_rows": 2 }],
        });
        let pack = crate::pack_qwen::tests::write_synthetic_pack_full(
            ArchFamily::Vlm,
            json!({}),
            false,
            None,
            &[
                SynthEntry::mxq("p.mxq", mxq),
                SynthEntry::tensor("p.bias", vec![512], &[0.25; 512]),
                SynthEntry::config("linears_manifest.json", &manifest),
            ],
            &[FEATURE_BATCHED_GEMM_V1],
            crate::archive::FLAG_HAS_BATCHED_PREFILL,
        );
        let x: Vec<f32> = (0..rows * 64).map(|i| (i % 61) as f32 * 0.03 - 0.7).collect();
        let load = |backend| {
            crate::LinearsPack::load(
                &pack.0,
                PackLlmOptions {
                    backend,
                    ..PackLlmOptions::default()
                },
            )
            .unwrap()
        };
        let want = load(PackBackend::CpuSim).reference("p", rows, &x).unwrap();
        let mut fault = FaultDevice::new(Arc::new(MockDevice::new()));
        fault.skip_compute_from_submit = skip_from;
        let dev = Arc::new(fault);
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(dev.clone()));
        let linears = load(PackBackend::Mock);
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        let (out, raw) = linears.expected_raw_for_test("p", rows, &x, &want);
        dev.inner
            .set_compute_hook(Arc::new(move |_, _, mem| mem.write(out, &raw)));
        (linears, dev, x, want)
    }

    #[test]
    fn checked_linears_catch_a_skipped_store_cold_and_warm() {
        for rows in [1, 2] {
            // Every store present: both repeats pass.
            let (mut p, _, x, want) = checked_linears_fixture(rows, None);
            for _ in ["cold", "warm"] {
                assert_eq!(p.run_checked("p", rows, &x, &want).unwrap(), want);
            }
            // The first dispatch stores nothing.
            let (mut p, _, x, want) = checked_linears_fixture(rows, Some(1));
            let err = p.run_checked("p", rows, &x, &want).unwrap_err().to_string();
            assert!(err.contains("differ"), "cold, {rows} rows: {err}");
            // The second one stores nothing while the first one's correct bytes were in place. The
            // unchecked path cannot see that, which is why the fill exists.
            let (mut p, _, x, want) = checked_linears_fixture(rows, Some(2));
            p.run_checked("p", rows, &x, &want).unwrap();
            let err = p.run_checked("p", rows, &x, &want).unwrap_err().to_string();
            assert!(err.contains("differ"), "warm, {rows} rows: {err}");
            let (mut p, _, x, want) = checked_linears_fixture(rows, Some(2));
            let biased: Vec<f32> = want.iter().map(|v| v + 0.25).collect();
            for _ in ["cold", "skipped warm"] {
                let mut y = vec![0.0; want.len()];
                p.run("p", rows, &x, &mut y).unwrap();
                assert_eq!(y, biased);
            }
        }
    }

    #[test]
    fn unchecked_linears_runs_ignore_the_verify_option() {
        use crate::pack_linears::{ServeOptions, serve_with};
        let events = |dev: &FaultDevice, from: usize| -> Vec<String> {
            dev.events.lock().unwrap()[from..]
                .iter()
                .map(|e| match e {
                    DeviceEvent::DmaWrite(w) => format!("{w:?}"),
                    DeviceEvent::ImemBatch(w) => format!("{w:?}"),
                    other => json!(other).to_string(),
                })
                .collect()
        };
        for rows in [1usize, 2] {
            let frame = |tag: &[u8; 4], x: &[f32]| -> Vec<u8> {
                let mut b = tag.to_vec();
                b.extend_from_slice(&1u32.to_le_bytes());
                b.push(b'p');
                b.extend_from_slice(&(rows as u32).to_le_bytes());
                b.extend_from_slice(&64u32.to_le_bytes());
                b.extend(x.iter().flat_map(|v| v.to_le_bytes()));
                b
            };
            let mut seen = Vec::new();
            for verify_outputs in [false, true] {
                let (mut p, dev, x, _) = checked_linears_fixture(rows, None);
                let from = dev.events.lock().unwrap().len();
                let mut out = Vec::new();
                let opts = ServeOptions { verify_outputs };
                serve_with(&mut p, &mut frame(b"LNRQ", &x).as_slice(), &mut out, opts).unwrap();
                seen.push((out, events(&dev, from)));
            }
            assert_eq!(seen[0], seen[1], "{rows} rows");
            assert!(!seen[0].1.is_empty());

            // A checked call adds only the fill before the dispatch and, batched, one more read.
            let (mut p, dev, x, want) = checked_linears_fixture(rows, None);
            let from = dev.events.lock().unwrap().len();
            p.run_checked("p", rows, &x, &want).unwrap();
            let checked = events(&dev, from);
            let plain = &seen[0].1;
            assert_eq!(checked[1..=plain.len()], plain[..], "{rows} rows");
            assert_eq!(checked.len(), plain.len() + if rows == 1 { 1 } else { 2 });
            // Afterwards plain calls are unchanged.
            let from = dev.events.lock().unwrap().len();
            p.run("p", rows, &x, &mut vec![0.0; want.len()]).unwrap();
            assert_eq!(&events(&dev, from), plain);

            // Without the option a checked request ends the stream before any device work.
            let (mut p, dev, x, _) = checked_linears_fixture(rows, None);
            let from = dev.events.lock().unwrap().len();
            let mut req = frame(b"LNRV", &x);
            req.extend_from_slice(&0u32.to_le_bytes());
            let err = serve_with(
                &mut p,
                &mut req.as_slice(),
                &mut Vec::new(),
                ServeOptions::default(),
            )
            .unwrap_err();
            assert!(err.to_string().contains("bad request tag"), "{err}");
            assert!(events(&dev, from).is_empty());
        }
    }

    fn m1_test_shard(a16: bool) -> ResidentSubgraph {
        let mxq =
            build_synthetic_global8_4bank_mxq(&[1; 8 * 4096], &[0; 8 * 512], &[1.0; 512], a16);
        let mut sh = load_subgraph(
            "test",
            &mxq,
            a16,
            &PackBackend::CpuSim,
            None,
            &mut BankAllocator::new(4),
            None,
        )
        .unwrap();
        sh.in_scale = 1.0;
        sh.out_ddr_addr = ARIES_DRAM_BASE;
        sh
    }

    #[test]
    fn m1_probe_complements_a5_and_ignores_tile_padding() {
        let dev = MockDevice::new();
        for a16 in [false, true] {
            let mut sh = m1_test_shard(a16);
            sh.n = 65;
            sh.out_bytes = if a16 { 256 } else { sh.n };
            let input = vec![if a16 { 32639.0 } else { 127.0 }; sh.k];
            let mut reference = vec![0.0; sh.n];
            // -91 = 0xA5 as i8. Put it in both O16 lanes of the partial tile.
            reference[64] = if a16 { -91.0 * 257.0 } else { -91.0 };
            let mut capture = m1_probe::M1Capture {
                reference: reference.clone(),
                ..Default::default()
            };
            capture
                .poison(&dev, &DdrKeepSwitch::new(), &sh, &input)
                .unwrap();
            let mut poison = vec![0; sh.out_bytes];
            dev.dma_read(sh.out_ddr_addr, &mut poison).unwrap();
            let offsets: &[usize] = if a16 { &[128, 192] } else { &[64] };
            let mut raw = vec![0; sh.out_bytes];
            for &at in offsets {
                assert_eq!(poison[at], 0x5a);
                raw[at] = 0xa5;
            }
            if a16 {
                raw[129..192].fill(0x42);
                raw[193..].fill(0x42);
            }
            capture.check(&sh, 0, 1.0, &raw, &reference).unwrap();
            for &at in offsets {
                capture.checked = 0;
                capture.raw_mismatches = 0;
                raw[at] = poison[at]; // skip just this byte
                let mut got = vec![0.0; sh.n];
                sh.dequant_m1(&raw, 1.0, &mut got);
                assert!(capture.check(&sh, 0, 1.0, &raw, &got).is_err());
                assert_eq!((capture.checked, capture.raw_mismatches), (65, 1));
                raw[at] = 0xa5;
            }
        }
    }

    #[test]
    fn m1_probe_invalid_scale_keeps_raw_count_with_checked_prefix() {
        let mut sh = m1_test_shard(false);
        let mut capture = m1_probe::M1Capture {
            reference: vec![0.0; 2 * sh.n],
            ..Default::default()
        };
        let mut raw = vec![0; sh.out_bytes];
        let output = vec![0.0; sh.n];
        capture.check(&sh, 0, 1.0, &raw, &output).unwrap();
        raw[0] = 1;
        sh.out_scales[1] = 0.0;
        let err = capture.check(&sh, sh.n, 1.0, &raw, &output).unwrap_err();
        assert!(err.to_string().contains("col 1"));
        assert_eq!((capture.checked, capture.raw_mismatches), (sh.n, 0));
    }

    #[test]
    #[should_panic(expected = "Global8 controller mask")]
    fn m1_mock_hook_rejects_wrong_core_mask() {
        let proj = || ShardedProj {
            shards: vec![m1_test_shard(false)],
            shared_io: true,
        };
        let hook = proj().m1_mock_hook(proj());
        hook(
            &CoreSelection::from_bitmask(1),
            None,
            &mut aries_ioctl::MockMemorySpace::default(),
        );
    }

    #[test]
    fn m1_probe_catches_skipped_second_store_at_reused_address() {
        // These two synthetic shards have identical weights, input and reference.
        let pack = synthetic_mxqv8_qwen3_pack(&[2]);
        let mut fault = FaultDevice::new(Arc::new(MockDevice::new()));
        fault.skip_compute_from_submit = Some(2);
        let fault = Arc::new(fault);
        let report = crate::pack_probe::probe_with_mock(
            &pack.0,
            &["layer_00_gate_up_proj".into()],
            &m1_probe_options(),
            || (fault.inner.clone(), fault.clone()),
        )
        .unwrap();
        assert!(report.stopped.unwrap().contains("gate_up_proj_s1"));
        assert_eq!(report.records.len(), 1);
        let failed = &report.records[0];
        assert_eq!(
            failed.placement[0].output.addr,
            failed.placement[1].output.addr
        );
        assert_eq!(failed.dispatches.len(), 2);
        assert_eq!(failed.raw_mismatches, failed.placement[1].output.bytes);
        assert_eq!(failed.poison_bytes, 2 * failed.raw_mismatches);
    }

    #[test]
    fn m1_probe_stops_at_a_single_corrupt_byte_before_another_submit() {
        let pack = synthetic_mxqv8_qwen3_pack(&[2]);
        let names = [
            "layer_00_gate_up_proj".to_string(),
            "layer_00_down_proj".to_string(),
        ];
        // Break each of the two cold and two warm waves in turn. They reuse the same DDR.
        for bad in 0..4 {
            let mut fault = FaultDevice::new(Arc::new(MockDevice::new()));
            fault.corrupt_after_submit = Some(bad + 1);
            let fault = Arc::new(fault);
            let report =
                crate::pack_probe::probe_with_mock(&pack.0, &names, &m1_probe_options(), || {
                    (fault.inner.clone(), fault.clone())
                })
                .unwrap();
            assert_eq!(FaultDevice::count(&fault.submit_calls), bad + 1);
            assert_eq!(fault.inner.active_ddr_allocations(), 0);
            assert_eq!(report.records.len(), bad / 2 + 1);
            let failed = report.records.last().unwrap();
            assert_eq!(failed.dispatches.len(), bad % 2 + 1);
            assert!(!failed.exact);
            assert_eq!((failed.mismatches, failed.raw_mismatches), (1, 1));
            let shard = format!("layer_00_gate_up_proj_s{}.mxq", bad % 2);
            assert!(report.stopped.unwrap().contains(&shard));
        }
    }

    /// --dump-failed keeps the first failed shard: raw readback, expected codes, both rows.
    #[test]
    fn m1_probe_dumps_the_first_failed_shard() {
        let pack = synthetic_mxqv8_qwen3_pack(&[2]);
        let names = ["layer_00_gate_up_proj".to_string()];
        let dir = pack.0.with_extension("m1-dump");
        let _ = std::fs::remove_dir_all(&dir);
        let mut fault = FaultDevice::new(Arc::new(MockDevice::new()));
        fault.corrupt_after_submit = Some(1);
        let fault = Arc::new(fault);
        let opts = crate::ProbeOptions {
            dump_failed_dir: Some(dir.clone()),
            ..m1_probe_options()
        };
        let report = crate::pack_probe::probe_with_mock(&pack.0, &names, &opts, || {
            (fault.inner.clone(), fault.clone())
        })
        .unwrap();
        assert!(!report.records.last().unwrap().exact);
        let stem = dir.join("layer_00_gate_up_proj.m1.r0.layer_00_gate_up_proj_s0.mxq");
        let read = |s: &str| std::fs::read(format!("{}.{s}", stem.display())).unwrap();
        let (raw, want) = (read("device.raw.bin"), read("expected.raw.bin"));
        assert_eq!(raw.len(), want.len());
        assert_eq!(raw.iter().zip(&want).filter(|(a, b)| a != b).count(), 1);
        assert_eq!(read("device.f32").len(), read("expected.f32").len());
        assert_ne!(read("device.f32"), read("expected.f32"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn m1_probe_poison_catches_a_warm_repeat_whose_stores_were_skipped() {
        let pack = synthetic_mxqv8_qwen3_pack(&[2]);
        let names = ["layer_00_gate_up_proj".to_string()];
        let mut fault = FaultDevice::new(Arc::new(MockDevice::new()));
        // The cold repeat's two waves compute; the warm repeat's waves store nothing, so the
        // output regions would still hold the cold repeat's correct bytes without the poison.
        fault.skip_compute_from_submit = Some(3);
        let fault = Arc::new(fault);
        let report =
            crate::pack_probe::probe_with_mock(&pack.0, &names, &m1_probe_options(), || {
                (fault.inner.clone(), fault.clone())
            })
            .unwrap();
        assert_eq!(report.records.len(), 2);
        let (cold, warm) = (&report.records[0], &report.records[1]);
        assert!(cold.exact, "{cold:?}");
        assert_eq!(cold.poison_bytes, cold.n * 2);
        // The failed warm wave stops the run before the second poison.
        assert_eq!(warm.poison_bytes, cold.poison_bytes / 2);
        assert!(!warm.exact);
        assert_eq!(warm.raw_mismatches, warm.poison_bytes);
        assert!(report.stopped.unwrap().contains("r1"));
        assert_eq!(fault.inner.active_ddr_allocations(), 0);
    }

    #[test]
    fn m1_probe_records_failed_submit_then_confirms_idle_before_freeing() {
        let pack = synthetic_mxqv8_qwen3_pack(&[2]);
        let names = ["layer_00_gate_up_proj".to_string()];
        let fault = Arc::new(FaultDevice::new(Arc::new(MockDevice::new())));
        fault
            .fail_submit_after_post
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let report =
            crate::pack_probe::probe_with_mock(&pack.0, &names, &m1_probe_options(), || {
                (fault.inner.clone(), fault.clone())
            })
            .unwrap();
        assert!(report.stopped.unwrap().contains("submit_batch"));
        assert_eq!(report.records.len(), 1);
        assert!(!report.records[0].exact);
        assert_eq!(report.records[0].dispatches.len(), 1);
        assert_eq!(FaultDevice::count(&fault.submit_calls), 1);
        assert!(matches!(
            fault.events.lock().unwrap().last(),
            Some(DeviceEvent::Wait(0x21, _))
        ));
        assert_eq!(fault.inner.active_ddr_allocations(), 0);
        assert_eq!(FaultDevice::count(&fault.unlock_calls), 1);
    }

    #[test]
    fn default_dispatch_events_match_main_and_tracing_preserves_outputs() {
        let pack = synthetic_mxqv8_qwen3_pack(&[2]);
        let defaults = PackLlmOptions::default();
        assert!(defaults.dispatch_trace.is_none());
        let (logits, ids, events) = capture_dispatch_run(&pack, defaults);

        // Captured with capture_dispatch_run on QuietBox at fd4c1272abfd6a43e006ed08c5e2ae3c960d7604,
        // main before --dispatch-trace, with this FaultDevice event log added to its tests.
        // Earlier captures at d9037c0, a9df28a and 4422e36 have identical bytes.
        let expected = include_str!("pack_llm/fixtures/dispatch-main-fd4c127.jsonl");
        assert_eq!(events.len(), expected.lines().count());
        for (i, (actual, expected)) in events.iter().zip(expected.lines()).enumerate() {
            assert_eq!(actual, expected, "device event {i}");
        }
        assert_eq!(logits.len(), 5 * 512);
        assert!(logits.iter().all(|logit| logit.is_finite()));
        assert!(logits.windows(2).any(|pair| pair[0] != pair[1]));
        assert_eq!(ids.len(), 2);

        let trace = TempPack(pack.0.with_extension("trace.jsonl"));
        let (traced_logits, traced_ids, traced_events) = capture_dispatch_run(
            &pack,
            PackLlmOptions {
                dispatch_trace: Some(trace.0.clone()),
                ..PackLlmOptions::default()
            },
        );
        assert!(read_complete_dispatch_trace(&trace.0).len() > 1);
        assert_f32_bits(&traced_logits, &logits);
        assert_eq!(traced_ids, ids);
        assert_eq!(traced_events, events);
    }

    #[test]
    fn untraced_inference_skips_context_and_recorders_with_a_live_sink() {
        for overlap in [false, true] {
            let pack = synthetic_mxqv8_llm_pack(ArchFamily::Gemma4, &[4], (0, "decode_m1"), true);
            let trace = TempPack(pack.0.with_extension("trace.jsonl"));
            let mut runner = Gemma4PackRunner::load(
                &pack.0,
                PackLlmOptions {
                    backend: PackBackend::Mock,
                    dispatch_trace: Some(trace.0.clone()),
                    prefill_overlap: overlap,
                    ..PackLlmOptions::default()
                },
            )
            .unwrap();
            let arena = runner.io.as_mut().unwrap();
            assert!(arena.dispatch_trace_enabled());
            arena.set_dispatch_context(DispatchPhase::Eval, 99);

            let prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9];
            let report = runner
                .generate_multimodal_impl::<false>(&prompt, None, None, 2, false)
                .unwrap();
            assert_eq!(report.generated_tokens, 2);
            let context = runner.io.as_ref().unwrap().trace.as_ref().unwrap().context;
            assert_eq!(context.phase, DispatchPhase::Eval);
            assert_eq!(context.token, 99);

            runner.shutdown().unwrap();
            let lines = read_complete_dispatch_trace(&trace.0);
            assert_eq!(lines.len(), 1);
            assert_eq!(lines[0]["kind"], "header");
        }
    }

    #[test]
    fn runner_shutdown_flushes_dispatch_trace_even_on_unpin_error() {
        use std::sync::atomic::Ordering::SeqCst;

        for family in [ArchFamily::Gemma4, ArchFamily::Qwen3] {
            for unpin_fails in [false, true] {
                let pack = synthetic_mxqv8_llm_pack(family, &[4], (0, "decode_m1"), true);
                let trace = TempPack(pack.0.with_extension("trace.jsonl"));
                let mock = Arc::new(MockDevice::new());
                let fault = Arc::new(FaultDevice::new(mock.clone()));
                let mut runner = load_on_device_with_options(
                    &pack,
                    &mock,
                    fault.clone(),
                    PackLlmOptions {
                        dispatch_trace: Some(trace.0.clone()),
                        ..PackLlmOptions::default()
                    },
                );
                assert_eq!(
                    runner
                        .generate_ids(&[1, 2, 3, 4, 5], 2, false)
                        .unwrap()
                        .generated_tokens,
                    2
                );

                fault.fail_unpin.store(unpin_fails, SeqCst);
                let result = runner.shutdown();
                if unpin_fails {
                    assert!(
                        result
                            .unwrap_err()
                            .to_string()
                            .contains("injected shutdown unpin failure")
                    );
                    fault.fail_unpin.store(false, SeqCst);
                } else {
                    result.unwrap();
                }

                let lines = read_complete_dispatch_trace(&trace.0);
                assert_eq!(lines[0]["kind"], "header");
                assert!(lines.len() > 1);
                let flushed = std::fs::read(&trace.0).unwrap();
                runner.shutdown().unwrap();
                drop(runner);
                assert_eq!(std::fs::read(&trace.0).unwrap(), flushed);
            }
        }
    }

    #[test]
    fn public_full_logit_steps_trace_prefill_and_decode() {
        for family in [ArchFamily::Gemma4, ArchFamily::Qwen3] {
            let pack = synthetic_mxqv8_llm_pack(family, &[4], (0, "decode_m1"), true);
            let trace = TempPack(pack.0.with_extension("trace.jsonl"));
            let mock = Arc::new(MockDevice::new());
            let mut runner = load_on_device_with_options(
                &pack,
                &mock,
                mock.clone(),
                PackLlmOptions {
                    dispatch_trace: Some(trace.0.clone()),
                    ..PackLlmOptions::default()
                },
            );
            let mut npu_ns = 0;
            let (prefill, decode) = match &mut runner {
                PackLlmRunner::Gemma4(r) => (
                    r.step_token_with_phase(1, 0, true, &mut npu_ns, DispatchPhase::Prefill),
                    r.step_token(2, 1, true, &mut npu_ns),
                ),
                PackLlmRunner::QwenLlama(r) => (
                    r.step_token_with_phase(1, 0, true, &mut npu_ns, DispatchPhase::Prefill),
                    r.step_token(2, 1, true, &mut npu_ns),
                ),
                PackLlmRunner::Raon(_) => unreachable!("Gemma4/Qwen3 trace test"),
            };
            assert_eq!(prefill.unwrap().unwrap().len(), 512);
            assert_eq!(decode.unwrap().unwrap().len(), 512);
            runner.shutdown().unwrap();

            let lines = read_complete_dispatch_trace(&trace.0);
            let (prefill, decode) = lines[1..].split_at(
                lines[1..]
                    .iter()
                    .position(|line| line["token"] == 1)
                    .unwrap(),
            );
            for (records, phase, token) in [(prefill, "prefill", 0), (decode, "decode", 1)] {
                assert!(records.iter().any(|line| line["name"] == "lm_head.mxq"));
                assert!(records.iter().all(|line| line["site"] == "m1"
                    && line["phase"] == phase
                    && line["token"] == token));
            }
        }
    }

    #[test]
    fn batched_submit_faults_keep_main_diagnostics() {
        let pack = synthetic_mxqv8_qwen3_pack(&[4]);
        let prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        for overlap in [false, true] {
            for unexpected_count in [false, true] {
                for traced in [false, true] {
                    let trace = TempPack(pack.0.with_extension("trace.jsonl"));
                    let mock = Arc::new(MockDevice::new());
                    let mut fault = FaultDevice::new(mock.clone());
                    fault.submit_count_override = unexpected_count.then_some(0);
                    fault
                        .fail_submit_timeout
                        .store(!unexpected_count, std::sync::atomic::Ordering::SeqCst);
                    let mut runner = load_on_device_with_options(
                        &pack,
                        &mock,
                        Arc::new(fault),
                        PackLlmOptions {
                            dispatch_trace: traced.then(|| trace.0.clone()),
                            prefill_overlap: overlap,
                            prefill_overlap_lag: Some(0),
                            ..PackLlmOptions::default()
                        },
                    );
                    let expected = if unexpected_count {
                        "validation error: layer_00_qkv_proj.mxq: batched(M=4) submit_batch returned 0, expected 1"
                    } else {
                        "validation error: layer_00_qkv_proj.mxq: batched(M=4) submit_batch: operation timed out after 1000 ms"
                    };
                    let err = runner.generate_ids(&prompt, 2, false).unwrap_err();
                    assert_eq!(
                        err.to_string(),
                        expected,
                        "overlap={overlap} trace={traced}"
                    );
                    drop(runner);
                    if traced {
                        let lines = read_complete_dispatch_trace(&trace.0);
                        assert_eq!(lines.len(), 2);
                        assert_eq!(lines[1]["site"], if overlap { "staged" } else { "batched" });
                    }
                }
            }
        }
    }

    #[test]
    fn mock_dispatch_trace_matches_submit_calls_and_io_stats() {
        let one_row_id = 19;
        let one_row_name = "one_token_projection";
        let prompt: Vec<_> = (1..=17).collect();
        let timestamp = |line: &serde_json::Value, key: &str| line[key].as_f64().unwrap();
        let interval_us = |line: &serde_json::Value, part: &str| -> f64 {
            if let Some(intervals) = line[format!("{part}_intervals")].as_array() {
                intervals
                    .iter()
                    .map(|pair| pair[1].as_f64().unwrap() - pair[0].as_f64().unwrap())
                    .sum()
            } else {
                timestamp(line, &format!("t_{part}_end"))
                    - timestamp(line, &format!("t_{part}_start"))
            }
        };
        for family in [ArchFamily::Qwen3, ArchFamily::Gemma4] {
            let pack = synthetic_mxqv8_llm_pack(family, &[4, 8], (one_row_id, one_row_name), true);
            for overlap in [false, true] {
                let trace = TempPack(pack.0.with_extension("trace.jsonl"));
                let mock = Arc::new(MockDevice::new());
                mock.set_exec_model(std::time::Duration::from_micros(50), true);
                let fault = Arc::new(FaultDevice::new(mock.clone()));
                let mut runner = load_on_device_with_options(
                    &pack,
                    &mock,
                    fault.clone(),
                    PackLlmOptions {
                        dispatch_trace: Some(trace.0.clone()),
                        prefill_overlap: overlap,
                        ..PackLlmOptions::default()
                    },
                );
                let report = runner
                    .generate_ids(&prompt, 3, false)
                    .unwrap()
                    .dispatch
                    .unwrap();
                let generation_submits = FaultDevice::count(&fault.submit_calls);
                runner.eval_prompt_logits(&prompt).unwrap();
                runner.eval_last_logits(&prompt).unwrap();
                drop(runner);

                assert!(std::fs::metadata(&trace.0).unwrap().is_file());
                let lines = read_complete_dispatch_trace(&trace.0);
                assert_eq!(lines[0]["kind"], "header");
                assert_eq!(lines[0]["runtime_commit"], runtime_build_info().1);
                assert_eq!(lines[0]["pack"], pack.0.to_string_lossy().as_ref());
                assert_eq!(lines[0]["exec_mode"], "global8");
                assert_eq!(lines[0]["clock"], "monotonic_us_since_load");
                assert_eq!(lines.len() - 1, FaultDevice::count(&fault.submit_calls));
                let dispatches = &lines[1..1 + generation_submits];

                let mut sites = BTreeSet::new();
                for (seq, line) in dispatches.iter().enumerate() {
                    assert_eq!(line["kind"], "dispatch");
                    assert_eq!(line["seq"], seq);
                    assert_eq!(line["mode"], "global8");
                    assert_eq!(line["core_mask"], 0x21);
                    assert!(line["name"].as_str().unwrap().ends_with(".mxq"));
                    let rows = line["m_rows"].as_u64().unwrap();
                    assert!(line["in_bytes"].as_u64().unwrap() > 0);
                    assert!(line["out_bytes"].as_u64().unwrap() > 0);
                    let site = line["site"].as_str().unwrap();
                    sites.insert(site);
                    if matches!(site, "staged" | "batched") {
                        assert!(matches!(rows, 4 | 8));
                        assert_eq!(line["variant"], format!("prefill_m{rows}"));
                        assert_eq!(line["variant_id"], if rows == 4 { 1 } else { 2 });
                        assert!(matches!(line["token"].as_u64().unwrap(), 0 | 8));
                        assert_eq!(line["phase"], "prefill");
                    } else {
                        assert_eq!(rows, 1);
                        assert_eq!(line["variant"], one_row_name);
                        assert_eq!(line["variant_id"], one_row_id);
                        if line["phase"] == "decode" {
                            assert!(matches!(line["token"].as_u64().unwrap(), 17 | 18));
                        } else {
                            assert_eq!(line["token"], 16);
                        }
                    }
                    let mut keys = vec![
                        "t_dma_in_start",
                        "t_dma_in_end",
                        "t_imem_start",
                        "t_imem_end",
                        "t_submit",
                        "t_submit_ret",
                    ];
                    if line["t_wait_start"].is_null() {
                        assert_ne!(site, "staged");
                        assert_eq!(line["t_submit_ret"], line["t_done"]);
                    } else {
                        assert!(overlap && matches!(site, "staged" | "batched"));
                        keys.push("t_wait_start");
                    }
                    if site == "staged" {
                        assert!(line.get("dma_out_intervals").is_none(), "{line}");
                        assert!(timestamp(line, "host_copy_us") >= 0.0, "{line}");
                    } else {
                        assert!(line.get("host_copy_us").is_none(), "{line}");
                    }
                    keys.extend(["t_done", "t_dma_out_start", "t_dma_out_end"]);
                    assert!(
                        keys.windows(2)
                            .all(|w| timestamp(line, w[0]) <= timestamp(line, w[1])),
                        "{line}"
                    );
                }
                assert!(sites.is_superset(&BTreeSet::from(["m1", "batched", "argmax"])));
                assert_eq!(sites.contains("staged"), overlap);

                for (phase, stats) in [("prefill", report.prefill), ("decode", report.decode)] {
                    let records: Vec<_> = dispatches
                        .iter()
                        .filter(|line| line["phase"] == phase)
                        .collect();
                    assert_eq!(records.len() as u64, stats.dispatches);
                    for (part, ms) in [
                        ("dma_in", stats.dma_in_ms),
                        ("imem", stats.imem_ms),
                        ("dma_out", stats.dma_out_ms),
                    ] {
                        let mut trace_us: f64 =
                            records.iter().map(|line| interval_us(line, part)).sum();
                        if part == "dma_out" {
                            trace_us += records
                                .iter()
                                .filter_map(|line| line["host_copy_us"].as_f64())
                                .sum::<f64>();
                        }
                        assert!(
                            (trace_us - 1000.0 * ms.unwrap()).abs() <= records.len() as f64,
                            "{family:?} {overlap} {phase} {part}"
                        );
                    }
                }

                let eval_records = &lines[1 + generation_submits..];
                assert!(eval_records.iter().all(|line| line["phase"] == "eval"));
                let lm_tokens: Vec<_> = eval_records
                    .iter()
                    .filter(|line| line["name"] == "lm_head.mxq")
                    .map(|line| line["token"].as_u64().unwrap())
                    .collect();
                assert_eq!(lm_tokens, (0..17).chain([16]).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn legacy_dispatch_trace_uses_null_variant_for_m1_and_argmax() {
        let (pack, ..) = gemma4_ple_test_pack();
        let trace = TempPack(pack.0.with_extension("trace.jsonl"));
        let mut runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                dispatch_trace: Some(trace.0.clone()),
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        runner.generate_ids(&[2, 19, 5], 2, false).unwrap();
        drop(runner);
        let lines = read_complete_dispatch_trace(&trace.0);
        let mut sites = BTreeSet::new();
        for line in &lines[1..] {
            sites.insert(line["site"].as_str().unwrap());
            assert_eq!(line["m_rows"], 1);
            assert_eq!(line.get("variant"), Some(&serde_json::Value::Null));
            assert_eq!(line.get("variant_id"), Some(&serde_json::Value::Null));
        }
        assert_eq!(sites, BTreeSet::from(["m1", "argmax"]));
    }

    #[test]
    fn untraced_loads_skip_variant_metadata() {
        let pack =
            synthetic_mxqv8_llm_pack(ArchFamily::Gemma4, &[4], (19, "one_token_projection"), true);
        for backend in [PackBackend::Mock, PackBackend::CpuSim] {
            let runner = Gemma4PackRunner::load(
                &pack.0,
                PackLlmOptions {
                    backend,
                    ..PackLlmOptions::default()
                },
            )
            .unwrap();
            let shard = &runner.lm_head.shards[0];
            assert!(shard.one_row_variant.is_none());
            assert!(shard.variant_for_rows(4).unwrap().trace_variant.is_none());
        }
    }

    #[cfg(unix)]
    fn assert_existing_trace_rejected(pack: &Path, path: &Path) {
        let fault = Arc::new(FaultDevice::new(Arc::new(MockDevice::new())));
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(fault.clone()));
        let result = PackLlmRunner::load(
            pack,
            PackLlmOptions {
                backend: PackBackend::Mock,
                dispatch_trace: Some(path.to_owned()),
                ..PackLlmOptions::default()
            },
        );
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        let err = result.err().expect("existing trace must be rejected");
        assert!(
            matches!(&err, ExtRuntimeError::Io(err) if err.kind() == std::io::ErrorKind::AlreadyExists)
        );
        assert!(err.to_string().contains(&path.display().to_string()));
        assert_eq!(FaultDevice::count(&fault.lock_calls), 0);
    }

    #[cfg(unix)]
    #[test]
    fn dispatch_trace_rejects_existing_files_and_input_aliases() {
        let pack = synthetic_mxqv8_qwen3_pack(&[4]);
        let symlink = TempPack(pack.0.with_extension("symlink.jsonl"));
        let hard_link = TempPack(pack.0.with_extension("hardlink.jsonl"));
        std::os::unix::fs::symlink(&pack.0, &symlink.0).unwrap();
        std::fs::hard_link(&pack.0, &hard_link.0).unwrap();
        let before = std::fs::read(&pack.0).unwrap();
        for path in [&pack.0, &symlink.0, &hard_link.0] {
            assert_existing_trace_rejected(&pack.0, path);
        }
        assert_eq!(std::fs::read(&pack.0).unwrap(), before);
    }

    #[cfg(unix)]
    #[test]
    fn dispatch_trace_rejects_a_fifo_without_a_reader() {
        let pack = synthetic_mxqv8_qwen3_pack(&[4]);
        let fifo = TempPack(pack.0.with_extension("fifo"));
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&fifo.0)
                .status()
                .unwrap()
                .success()
        );
        let (done, result) = std::sync::mpsc::channel();
        let check = std::thread::spawn(move || {
            assert_existing_trace_rejected(&pack.0, &fifo.0);
            done.send(()).unwrap();
        });
        result
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("trace creation must reject a FIFO without waiting for a reader");
        check.join().unwrap();
    }

    // The trace worker writes directly to stderr. Run each fault in a child so we can
    // check the diagnostic count without intercepting output from concurrent tests.
    fn assert_trace_warnings(test: &str, suffix: &str, count: usize) -> bool {
        const CHILD: &str = "ARIES_TEST_TRACE_FAULT_CHILD";
        if std::env::var_os(CHILD).is_some() {
            return false;
        }
        let module = module_path!().split_once("::").unwrap().1;
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .env(CHILD, "1")
            .args(["--exact", "--nocapture"])
            .arg(format!("{module}::{test}"))
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        assert_eq!(stderr.lines().count(), count, "{stderr}");
        for line in stderr.lines() {
            assert!(
                line.starts_with("warning: dispatch trace ") && line.ends_with(suffix),
                "{line}"
            );
        }
        true
    }

    #[test]
    fn dispatch_trace_failure_after_first_record_disables_tracing() {
        if assert_trace_warnings(
            "dispatch_trace_failure_after_first_record_disables_tracing",
            "disabled: injected dispatch trace write failure",
            1,
        ) {
            return;
        }
        #[derive(Default)]
        struct SinkState {
            accepted: Vec<u8>,
            failures: usize,
        }

        struct FailingWriter {
            state: Arc<std::sync::Mutex<SinkState>>,
            closed: std::sync::mpsc::Sender<()>,
        }

        impl Drop for FailingWriter {
            fn drop(&mut self) {
                let _ = self.closed.send(());
            }
        }

        impl std::io::Write for FailingWriter {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                let mut state = self.state.lock().unwrap();
                let remaining = 2 - state.accepted.iter().filter(|&&byte| byte == b'\n').count();
                if remaining == 0 {
                    state.failures += 1;
                    return Err(std::io::Error::other(
                        "injected dispatch trace write failure",
                    ));
                }
                let len = bytes
                    .iter()
                    .enumerate()
                    .filter(|&(_, &byte)| byte == b'\n')
                    .nth(remaining - 1)
                    .map_or(bytes.len(), |(index, _)| index + 1);
                state.accepted.extend_from_slice(&bytes[..len]);
                Ok(len)
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let pack = synthetic_mxqv8_llm_pack(ArchFamily::Gemma4, &[4], (0, "decode_m1"), true);
        let state = Arc::new(std::sync::Mutex::new(SinkState::default()));
        let (closed, failure) = std::sync::mpsc::channel();
        let writer = DispatchTraceFile::with_writer(
            pack.0.with_extension("trace.jsonl"),
            FailingWriter {
                state: state.clone(),
                closed,
            },
        );
        let mut runner = Gemma4PackRunner::load_with_trace_file(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                ..PackLlmOptions::default()
            },
            Some(writer),
        )
        .unwrap();
        let report = runner.generate_ids(&[1, 2, 3, 4, 5], 3, false).unwrap();
        assert_eq!(report.generated_tokens, 3);
        failure
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert!(!runner.io.as_ref().unwrap().dispatch_trace_enabled());
        assert_eq!(
            runner
                .generate_ids(&[1, 2, 3, 4, 5], 3, false)
                .unwrap()
                .generated_ids,
            report.generated_ids,
        );
        runner.shutdown().unwrap();

        let state = state.lock().unwrap();
        assert_eq!(state.failures, 1);
        let lines: Vec<serde_json::Value> = std::str::from_utf8(&state.accepted)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["kind"], "header");
        assert_eq!(lines[1]["kind"], "dispatch");
        assert_eq!(lines[1]["seq"], 0);
        assert!(lines.iter().all(|line| line["kind"] != "summary"));
    }

    #[test]
    fn blocked_dispatch_trace_writer_allows_generation_errors_and_shutdown_to_return() {
        if assert_trace_warnings(
            "blocked_dispatch_trace_writer_allows_generation_errors_and_shutdown_to_return",
            "writer did not finish within 90 ms",
            2,
        ) {
            return;
        }
        use std::sync::{Mutex, mpsc};
        use std::thread;
        use std::time::Duration;

        use dispatch_trace::tests::MemoryWriter;

        for family in [ArchFamily::Qwen3, ArchFamily::Gemma4] {
            let (blocked, writing) = mpsc::channel();
            let (release, resume) = mpsc::channel();
            let (start, ready) = mpsc::channel();
            let (generated, results) = mpsc::channel();
            let (closed, shutdown) = mpsc::channel();
            let inference = thread::spawn(move || {
                let pack = synthetic_mxqv8_llm_pack(family, &[4], (0, "decode_m1"), true);
                let mock = Arc::new(MockDevice::new());
                let fault = Arc::new(FaultDevice::new(mock.clone()));
                let writer = DispatchTraceFile::with_writer(
                    pack.0.with_extension("trace.jsonl"),
                    MemoryWriter {
                        block: Some((blocked, resume)),
                        bytes: Arc::new(Mutex::new(Vec::new())),
                    },
                );
                TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(fault.clone()));
                let mut runner = PackLlmRunner::load_with_trace_file(
                    &pack.0,
                    PackLlmOptions {
                        backend: PackBackend::Mock,
                        max_seq_len: 32,
                        ..PackLlmOptions::default()
                    },
                    Some(writer),
                )
                .unwrap();
                TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
                mock.set_compute_hook(synthetic_gemm_hook(runner.io_phys().unwrap()));
                ready.recv().unwrap();

                let prompt = [1, 2, 3, 4, 5];
                assert!(runner.generate_ids(&prompt, 2, false).is_ok());
                fault
                    .fail_submit_timeout
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                let err = runner.generate_ids(&prompt, 2, false).unwrap_err();
                assert!(err.to_string().contains("timed out"), "{err}");
                generated.send(()).unwrap();
                drop(runner);
                closed.send(()).unwrap();
            });
            let timeout = Duration::from_secs(5);
            writing
                .recv_timeout(timeout)
                .expect("writer must enter the blocked write");
            start.send(()).unwrap();
            results
                .recv_timeout(timeout)
                .expect("generation and its error must return while the writer is blocked");
            shutdown
                .recv_timeout(timeout)
                .expect("runner drop must return while the writer is blocked");
            release.send(()).unwrap();
            inference.join().unwrap();
        }
    }

    /// Full-vocabulary logits for every prompt position and greedy tokens from fresh runners agree
    /// bit for bit with and without overlap through the public MXQv8 path: staged and unstaged
    /// batched projections, pairs of full chunks, an odd final chunk padded from 5 to the M=8
    /// variant, an exact M=4 chunk, a one-row tail, and timed dispatches that reject DMA or
    /// resubmits while a wave is in flight.
    #[test]
    fn mxqv8_overlapped_prefill_full_logits_match_sequential() {
        let pack = synthetic_mxqv8_qwen3_pack(&[4, 8]);
        let run = |prompt: &[u32], overlap: bool, lag: usize, exec_us: u64| {
            let mock = Arc::new(MockDevice::new());
            if exec_us > 0 {
                mock.set_exec_model(std::time::Duration::from_micros(exec_us), true);
            }
            let mut runner = load_on_device(&pack, &mock, mock.clone(), overlap, lag);
            let logits = runner.eval_prompt_logits(prompt).unwrap();
            let report = runner.generate_ids(prompt, 3, false).unwrap();
            (logits, report)
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for len in [21usize, 17, 12, 9] {
            let prompt: Vec<u32> = (0..len).map(|i| ((i * 37 + 11) % 509) as u32).collect();
            let (seq_logits, seq_report) = run(&prompt, false, 0, 0);
            assert_eq!(seq_logits.len(), len * 512);
            assert!(seq_logits.iter().all(|v| v.is_finite()));
            assert!(seq_logits.windows(2).any(|w| w[0] != w[1]));
            let seq_dispatch = seq_report.dispatch.clone().unwrap();
            for (lag, exec_us) in [(0, 0), (1, 0), (0, 200), (1, 200), (3, 0)] {
                let (logits, report) = run(&prompt, true, lag, exec_us);
                assert_eq!(bits(&logits), bits(&seq_logits), "len {len} lag {lag}");
                assert_eq!(report.generated_ids, seq_report.generated_ids);
                assert_eq!(report.last_logits_top5, seq_report.last_logits_top5);
                let dispatch = report.dispatch.unwrap();
                assert_eq!(dispatch.prefill.dispatches, seq_dispatch.prefill.dispatches);
                for phase in [&dispatch.prefill, &dispatch.decode] {
                    let parts =
                        [phase.dma_in_ms, phase.imem_ms, phase.dma_out_ms].map(Option::unwrap);
                    assert!(parts.iter().all(|&ms| ms > 0.0));
                    assert!((phase.io_ms - parts.iter().sum::<f64>()).abs() < 1e-9);
                }
            }
        }
        // 21 tokens = 8 + 8 + 5 rows: 9 dispatches per chunk (layer 0's gate/up has two shards)
        // plus the final lm_head, so every chunk used a batched variant.
        let prompt: Vec<u32> = (0..21).map(|i| ((i * 37 + 11) % 509) as u32).collect();
        let (_, report) = run(&prompt, true, 0, 0);
        assert_eq!(report.dispatch.unwrap().prefill.dispatches, 28);
    }

    /// Full-logit parity through the public path for every chunk cap from 1 to 7 (the largest
    /// prefill variant), with tails of one row, an exact smaller variant, and padding to the cap.
    /// A cap of 1 is a pack with only `decode_m1` variants, which prefills one token at a time
    /// with or without the flag.
    #[test]
    fn mxqv8_overlapped_prefill_full_logits_match_for_chunk_caps_1_to_7() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        for cap in 1usize..=7 {
            let pack = match cap {
                1 => synthetic_mxqv8_qwen3_pack(&[]),
                2 => synthetic_mxqv8_qwen3_pack(&[2]),
                _ => synthetic_mxqv8_qwen3_pack(&[2, cap]),
            };
            let mut lens = vec![2 * cap + 1, 3 * cap];
            if cap > 2 {
                lens.extend([2 * cap + 2, 2 * cap + cap - 1]);
            }
            for len in lens {
                let prompt: Vec<u32> = (0..len).map(|i| ((i * 53 + cap) % 509) as u32).collect();
                let run = |overlap: bool, lag: usize| {
                    let mock = Arc::new(MockDevice::new());
                    let mut runner = load_on_device(&pack, &mock, mock.clone(), overlap, lag);
                    runner.eval_prompt_logits(&prompt).unwrap()
                };
                let seq = run(false, 0);
                assert!(seq.windows(2).any(|w| w[0] != w[1]));
                for lag in [0, 1] {
                    assert_eq!(
                        bits(&run(true, lag)),
                        bits(&seq),
                        "cap {cap} len {len} lag {lag}"
                    );
                }
            }
        }
    }

    /// The overlap is on by default with the per-model lag (1 for Qwen/Llama, 0 for Gemma 4),
    /// and the default path gives the same full-vocabulary logits and tokens as the opt-out.
    #[test]
    fn overlap_is_on_by_default_with_per_model_lag_and_matches_opt_out() {
        let defaults = PackLlmOptions::default();
        assert!(defaults.prefill_overlap);
        assert_eq!(defaults.prefill_overlap_lag, None);

        let pack = synthetic_mxqv8_qwen3_pack(&[4, 8]);
        let prompt: Vec<u32> = (0..21).map(|i| ((i * 37 + 11) % 509) as u32).collect();
        let run = |overlap: bool| {
            let mock = Arc::new(MockDevice::new());
            TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
            let runner = PackLlmRunner::load(
                &pack.0,
                PackLlmOptions {
                    backend: PackBackend::Mock,
                    max_seq_len: 32,
                    prefill_overlap: overlap,
                    ..PackLlmOptions::default()
                },
            );
            TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
            let mut runner = runner.unwrap();
            mock.set_compute_hook(synthetic_gemm_hook(runner.io_phys().unwrap()));
            let lag = runner.prefill_overlap_lag();
            let logits = runner.eval_prompt_logits(&prompt).unwrap();
            let ids = runner
                .generate_ids(&prompt, 3, false)
                .unwrap()
                .generated_ids;
            (
                lag,
                logits.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                ids,
            )
        };
        let (on_lag, on_logits, on_ids) = run(true);
        let (off_lag, off_logits, off_ids) = run(false);
        assert_eq!((on_lag, off_lag), (Some(1), None));
        assert_eq!(on_logits, off_logits);
        assert_eq!(on_ids, off_ids);

        let (gemma, ..) = gemma4_ple_test_pack();
        for (overlap, lag) in [(true, Some(0)), (false, None)] {
            let runner = PackLlmRunner::load(
                &gemma.0,
                PackLlmOptions {
                    backend: PackBackend::Mock,
                    max_seq_len: 16,
                    prefill_overlap: overlap,
                    ..PackLlmOptions::default()
                },
            )
            .unwrap();
            assert_eq!(runner.prefill_overlap_lag(), lag);
        }
    }

    /// Two prefill slots reproduce one slot bit for bit through the public path: full logits for
    /// every prompt position and greedy tokens, for lags 0, 1 and 3, with and without deferred
    /// outputs, on a MockDevice whose dispatches stay busy for a while and whose compute follows
    /// the relocated MOVI words, so a copy still pointing at slot 0 would show up as a mismatch.
    #[test]
    fn two_prefill_slots_match_one_slot_bit_for_bit() {
        ALLOW_IMEM_HANDOFF.with(|f| f.set(true));
        SYNTH_FULL_RELOC.with(|f| f.set(true));
        let pack = synthetic_mxqv8_qwen3_pack_with(&[4, 8], false);
        SYNTH_FULL_RELOC.with(|f| f.set(false));
        let prompt: Vec<u32> = (0..21).map(|i| ((i * 37 + 11) % 509) as u32).collect();
        let run = |slots: usize, defer: bool, lag: usize| {
            let mock = Arc::new(MockDevice::new());
            mock.set_exec_model(std::time::Duration::from_micros(300), false);
            let inputs_seen = Arc::new(Mutex::new(BTreeSet::new()));
            mock.set_compute_hook(synthetic_gemm_hook_reloc(inputs_seen.clone()));
            TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
            let runner = PackLlmRunner::load(
                &pack.0,
                PackLlmOptions {
                    backend: PackBackend::Mock,
                    max_seq_len: 32,
                    prefill_overlap_lag: Some(lag),
                    prefill_slots: slots,
                    prefill_slot_defer: defer,
                    timeout_ms: 1000,
                    ..PackLlmOptions::default()
                },
            );
            TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
            let mut runner = runner.unwrap();
            let logits = runner.eval_prompt_logits(&prompt).unwrap();
            let ids = runner
                .generate_ids(&prompt, 3, false)
                .unwrap()
                .generated_ids;
            // Every dispatch read one of the arena slots' inputs; two slots must use both.
            assert_eq!(inputs_seen.lock().unwrap().len(), slots, "{slots} slot(s)");
            (
                logits.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                ids,
            )
        };
        for lag in [0usize, 1, 3] {
            let one = run(1, true, lag);
            for defer in [true, false] {
                assert_eq!(run(2, defer, lag), one, "lag {lag} defer {defer}");
            }
        }
    }

    /// With two prefill slots, every dispatch record names its slot. A pre-uploaded input and a
    /// deferred output each get a `slot_dma` record instead of being counted in their dispatch
    /// record, and a slot-1 output read is recorded in its dispatch record. With those records
    /// added back, every dispatch moves the same bytes as on one slot, and the trace intervals
    /// add up to the `--dispatch-stats` DMA times. `shutdown` finishes the trace.
    #[test]
    fn two_prefill_slot_trace_records_slots_and_slot_transfers() {
        type Value = serde_json::Value;
        // (phase, token, site, name, m_rows, input bytes, output bytes).
        type DispatchIo = (String, u64, String, String, u64, u64, u64);
        ALLOW_IMEM_HANDOFF.with(|f| f.set(true));
        SYNTH_FULL_RELOC.with(|f| f.set(true));
        let pack = synthetic_mxqv8_qwen3_pack_with(&[4, 8], false);
        SYNTH_FULL_RELOC.with(|f| f.set(false));
        let prompt: Vec<u32> = (0..21).map(|i| ((i * 37 + 11) % 509) as u32).collect();
        let text = |line: &Value, field: &str| line[field].as_str().unwrap().to_owned();
        let int = |line: &Value, field: &str| line[field].as_u64().unwrap();
        let time = |line: &Value, field: &str| line[field].as_f64().unwrap();
        let run = |slots: usize, defer: bool| {
            let trace = TempPack(pack.0.with_extension(format!("slots{slots}.{defer}.jsonl")));
            let mock = Arc::new(MockDevice::new());
            mock.set_exec_model(std::time::Duration::from_micros(300), false);
            let inputs_seen = Arc::new(Mutex::new(BTreeSet::new()));
            mock.set_compute_hook(synthetic_gemm_hook_reloc(inputs_seen.clone()));
            TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
            let runner = PackLlmRunner::load(
                &pack.0,
                PackLlmOptions {
                    backend: PackBackend::Mock,
                    max_seq_len: 32,
                    prefill_overlap_lag: Some(1),
                    prefill_slots: slots,
                    prefill_slot_defer: defer,
                    timeout_ms: 1000,
                    dispatch_stats: true,
                    dispatch_trace: Some(trace.0.clone()),
                    ..PackLlmOptions::default()
                },
            );
            TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
            let mut runner = runner.unwrap();
            let logits = runner.eval_prompt_logits(&prompt).unwrap();
            let report = runner.generate_ids(&prompt, 2, false).unwrap();
            // Shutdown, not drop, finishes the trace while the runner still holds its slot DMA.
            runner.shutdown().unwrap();
            let lines = read_complete_dispatch_trace(&trace.0);
            drop(runner);
            assert_eq!(inputs_seen.lock().unwrap().len(), slots, "{slots} slot(s)");
            let bits: Vec<u32> = logits.iter().map(|v| v.to_bits()).collect();
            assert_eq!(lines[0]["kind"], "header");
            (bits, report, lines)
        };
        // Pair each slot transfer with its dispatch and return every dispatch's bytes, sorted.
        let dispatch_io = |lines: &[Value]| -> Vec<DispatchIo> {
            let mut io: Vec<DispatchIo> = Vec::new();
            let mut uploads: BTreeMap<(String, u64, u64), Value> = BTreeMap::new();
            let mut latest: BTreeMap<(String, u64, u64), usize> = BTreeMap::new();
            let mut deferred = BTreeSet::new();
            for line in &lines[1..] {
                let key = (text(line, "phase"), int(line, "token"), int(line, "slot"));
                match line["kind"].as_str().unwrap() {
                    "dispatch" => {
                        let mut entry = (
                            text(line, "phase"),
                            int(line, "token"),
                            text(line, "site"),
                            text(line, "name"),
                            int(line, "m_rows"),
                            int(line, "in_bytes"),
                            int(line, "out_bytes"),
                        );
                        if entry.5 == 0 {
                            assert!(line["t_dma_in_start"].is_null(), "{line}");
                            let upload = uploads
                                .remove(&key)
                                .unwrap_or_else(|| panic!("no slot_dma upload for {line}"));
                            assert_eq!(text(&upload, "name"), entry.3, "{upload}");
                            assert_eq!(int(&upload, "m_rows"), entry.4, "{upload}");
                            assert!(time(&upload, "t_end") <= time(line, "t_submit"), "{upload}");
                            entry.5 = int(&upload, "bytes");
                        } else {
                            assert!(!uploads.contains_key(&key), "{line}");
                        }
                        if entry.6 == 0 {
                            assert!(line["t_dma_out_start"].is_null(), "{line}");
                            assert!(line.get("host_copy_us").is_none(), "{line}");
                            deferred.insert(io.len());
                        } else if key.2 == 1 {
                            // One read through the arena, copy included.
                            assert!(line.get("host_copy_us").is_none(), "{line}");
                            assert!(time(line, "t_done") <= time(line, "t_dma_out_start"));
                        }
                        latest.insert(key, io.len());
                        io.push(entry);
                    }
                    "slot_dma" => {
                        assert!(int(line, "bytes") > 0, "{line}");
                        assert!(time(line, "t_start") <= time(line, "t_end"), "{line}");
                        assert!(line.get("seq").is_none(), "{line}");
                        match line["dir"].as_str().unwrap() {
                            "in" => assert!(uploads.insert(key, line.clone()).is_none(), "{line}"),
                            "out" => {
                                let i = latest[&key];
                                assert!(deferred.remove(&i), "{line}");
                                assert_eq!(text(line, "name"), io[i].3, "{line}");
                                assert_eq!(int(line, "m_rows"), io[i].4, "{line}");
                                io[i].6 = int(line, "bytes");
                            }
                            dir => panic!("slot_dma dir {dir}"),
                        }
                    }
                    kind => panic!("record kind {kind}"),
                }
            }
            assert!(uploads.is_empty(), "{uploads:?}");
            assert!(deferred.is_empty(), "{deferred:?}");
            io.sort();
            io
        };

        let (one_bits, _, one_lines) = run(1, false);
        assert!(one_lines[1..].iter().all(|line| line["kind"] == "dispatch"));
        assert!(one_lines[1..].iter().all(|line| line["slot"] == 0));
        let one_io = dispatch_io(&one_lines);
        for defer in [false, true] {
            let (bits, report, lines) = run(2, defer);
            assert_eq!(bits, one_bits, "defer {defer}");
            let records = &lines[1..];
            assert!(records.iter().all(|line| line["slot"].is_u64()));
            let count = |kind: &str, dir: &str, slot: u64| {
                records
                    .iter()
                    .filter(|line| {
                        line["kind"] == kind
                            && (dir.is_empty() || line["dir"] == dir)
                            && line["slot"] == slot
                    })
                    .count()
            };
            assert!(count("dispatch", "", 1) > 0, "defer {defer}");
            assert!(
                records
                    .iter()
                    .filter(|line| line["kind"] == "dispatch" && line["slot"] == 1)
                    .all(|line| line["site"] == "staged")
            );
            // Slot 1 pre-uploaded the inputs of these dispatches.
            assert!(records.iter().any(|line| line["kind"] == "dispatch"
                && line["slot"] == 1
                && line["in_bytes"] == 0));
            assert!(count("slot_dma", "in", 0) > 0 && count("slot_dma", "in", 1) > 0);
            if defer {
                assert!(count("slot_dma", "out", 0) > 0 && count("slot_dma", "out", 1) > 0);
            } else {
                assert_eq!(count("slot_dma", "out", 0) + count("slot_dma", "out", 1), 0);
                assert!(records.iter().any(|line| line["kind"] == "dispatch"
                    && line["slot"] == 1
                    && line["out_bytes"].as_u64().unwrap() > 0));
            }
            assert_eq!(dispatch_io(&lines), one_io, "defer {defer}");

            let prefill = report.dispatch.unwrap().prefill;
            let records: Vec<_> = records
                .iter()
                .filter(|line| line["phase"] == "prefill")
                .collect();
            for (dir, ms) in [("in", prefill.dma_in_ms), ("out", prefill.dma_out_ms)] {
                let part = format!("dma_{dir}");
                let mut trace_us = 0.0;
                for &line in &records {
                    if line["kind"] == "slot_dma" {
                        if line["dir"] == dir {
                            trace_us += time(line, "t_end") - time(line, "t_start");
                        }
                    } else if let Some(spans) = line[format!("{part}_intervals")].as_array() {
                        trace_us += spans
                            .iter()
                            .map(|span| span[1].as_f64().unwrap() - span[0].as_f64().unwrap())
                            .sum::<f64>();
                    } else if let (Some(start), Some(end)) = (
                        line[format!("t_{part}_start")].as_f64(),
                        line[format!("t_{part}_end")].as_f64(),
                    ) {
                        trace_us += end - start;
                    }
                    if dir == "out" {
                        trace_us += line["host_copy_us"].as_f64().unwrap_or(0.0);
                    }
                }
                assert!(
                    (trace_us - 1000.0 * ms.unwrap()).abs() <= records.len() as f64,
                    "defer {defer} {part}: trace {trace_us} us, stats {ms:?} ms"
                );
            }
        }
    }

    /// A second slot is added after every load, so every projection keeps the slot-0 placement
    /// and boots of a one-slot load.
    #[test]
    fn second_slot_leaves_slot0_placement_unchanged() {
        ALLOW_IMEM_HANDOFF.with(|f| f.set(true));
        SYNTH_FULL_RELOC.with(|f| f.set(true));
        let pack = synthetic_mxqv8_qwen3_pack_with(&[4, 8], false);
        SYNTH_FULL_RELOC.with(|f| f.set(false));
        let fingerprint = |slots: usize| {
            let mock = Arc::new(MockDevice::new());
            TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
            let runner = PackLlmRunner::load(
                &pack.0,
                PackLlmOptions {
                    backend: PackBackend::Mock,
                    max_seq_len: 32,
                    prefill_slots: slots,
                    ..PackLlmOptions::default()
                },
            );
            TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
            match runner.unwrap() {
                PackLlmRunner::QwenLlama(mut r) => r.slot0_fingerprint(),
                PackLlmRunner::Gemma4(_) | PackLlmRunner::Raon(_) => unreachable!("Qwen3 pack"),
            }
        };
        let one = fingerprint(1);
        assert!(!one.is_empty());
        assert_eq!(fingerprint(2), one);
    }

    fn movi(rd: u32, v: u32) -> [u8; 8] {
        let mut w = [0u8; 8];
        w[..4].copy_from_slice(&v.to_le_bytes());
        w[4..].copy_from_slice(&((0x20 << 24) | rd).to_le_bytes());
        w
    }

    /// `DMA_2D` word: unit 0, src r2, chunk r4, lines r5, dst r3, strides r0.
    fn dma2d(bank_src: u32, bank_dst: u32) -> [u8; 8] {
        let hi: u32 = (0x0c << 24) | (2 << 15) | (4 << 3);
        let lo: u32 = ((5 & 7) << 29) | (3 << 23) | (bank_src << 8) | bank_dst;
        let mut w = [0u8; 8];
        w[..4].copy_from_slice(&lo.to_le_bytes());
        w[4..].copy_from_slice(&hi.to_le_bytes());
        w
    }

    fn stream(words: &[[u8; 8]]) -> Vec<u8> {
        words.concat()
    }

    #[test]
    fn slot1_trace_follows_the_dma_bank_and_registers() {
        const HALT: [u8; 8] = [0, 0, 0, 0, 0, 0, 0, 0x7c];
        // Load 0x100 B from DDR bank 1 offset `src` into on-chip 0x0080_0000, then halt.
        let s = |src: u32, bank_src: u32| {
            stream(&[
                movi(2, src),
                movi(3, 0x0080_0000),
                movi(4, 0x100),
                movi(5, 1),
                dma2d(bank_src, 0),
                HALT,
            ])
        };
        let base = ARIES_DRAM_BASE + BANK_STRIDE;
        // Slot-0 input [base + 0x1000, +0x200) moves to base + 0x5000.
        let moved = [(base + 0x1000, base + 0x1200, base + 0x5000)];
        let streams = [(base + 0x9000, base + 0xa000)];
        let slot1 = [(base + 0x5000, base + 0x5200)];
        let run = |b: &[u8]| {
            trace_stream_dmas(b, StreamRole::Stream { entry: 0 })
                .unwrap()
                .0
        };
        let check = |o: &[u8], c: &[u8]| {
            let (to, tc) = (run(o), run(c));
            assert_eq!(to.len(), 1);
            check_slot1_trace("t", &to, &tc, &moved, &streams, &slot1)
        };
        assert!(check(&s(0x1000, 9), &s(0x5000, 9)).is_ok());
        assert!(check(&s(0x1100, 9), &s(0x5100, 9)).is_ok());
        // Unpatched: still slot 0. Wrong offset. Straddling the region. Unmoved code.
        let e = |r: Result<()>| r.unwrap_err().to_string();
        assert!(e(check(&s(0x1000, 9), &s(0x1000, 9))).contains("expected the slot-1"));
        assert!(e(check(&s(0x1000, 9), &s(0x5100, 9))).contains("expected the slot-1"));
        assert!(e(check(&s(0x1180, 9), &s(0x5180, 9))).contains("straddles"));
        assert!(e(check(&s(0x9000, 9), &s(0x9000, 9))).contains("not moved"));
        // A slot-0 transfer into second-slot memory is refused.
        assert!(e(check(&s(0x5000, 9), &s(0x5000, 9))).contains("second-slot memory"));
        // The same offset in bank 0 is another address: unmoved, and left alone.
        assert!(check(&s(0x1000, 8), &s(0x1000, 8)).is_ok());
        // An operand from a register the stream never set fails the check.
        let unknown = stream(&[
            movi(3, 0x0080_0000),
            movi(4, 0x100),
            movi(5, 1),
            dma2d(9, 0),
            HALT,
        ]);
        let t = run(&unknown);
        assert!(check_slot1_trace("t", &t, &t, &moved, &streams, &slot1).is_err());
    }

    #[test]
    fn stream_trace_fails_closed_on_what_it_cannot_model() {
        const HALT: [u8; 8] = [0, 0, 0, 0, 0, 0, 0, 0x7c];
        let word = |hi: u32, lo: u32| {
            let mut w = [0u8; 8];
            w[..4].copy_from_slice(&lo.to_le_bytes());
            w[4..].copy_from_slice(&hi.to_le_bytes());
            w
        };
        let run = |b: &[u8]| trace_stream_dmas(b, StreamRole::Stream { entry: 0 });
        // The operand-free sync and the local doorbell to SRAM_DONE_DOORBELL pass, unlisted.
        let ok = stream(&[
            word(0x0c00_0000, 0x0001_0000),
            movi(7, SRAM_DONE_DOORBELL),
            word(0x0c20_0000, 0x0381_0800),
            HALT,
        ]);
        assert!(run(&ok).unwrap().0.is_empty());
        // A doorbell to another address, an unknown bit-16 form, an unmodelled opcode, a
        // conditional branch on an unset register, and running off the end all fail.
        let bad_bell = stream(&[movi(7, 0x1000), word(0x0c20_0000, 0x0381_0800), HALT]);
        assert!(run(&bad_bell).is_err());
        assert!(run(&stream(&[word(0x0c20_0000, 0x0381_0900), HALT])).is_err());
        assert!(run(&stream(&[word(0x3000_0001, 0), HALT])).is_err());
        assert!(run(&stream(&[word(0x6b00_0083, 0x0), HALT])).is_err());
        assert!(run(&stream(&[movi(2, 1)])).is_err());
        // NOP_STALL is not a branch; a plain BRANCH is followed.
        let jumps = stream(&[word(0x6800_0040, 0), word(0x6800_0000, 0x18), HALT, HALT]);
        assert_eq!(run(&jumps).unwrap().1, 4);
        // A bootstrap ends after loading over itself and fencing, at the next word; a revisit
        // without the load fails.
        let boot = stream(&[
            word(0x6800_0000, 0x40),
            movi(2, 0x1000),
            movi(3, 0x0880_0000),
            movi(4, 0x100),
            movi(5, 1),
            dma2d(8, 1),
            word(0x6c00_0000, 0),
            HALT,
            word(0x6800_0000, 0x08),
        ]);
        let (t, next) = trace_stream_dmas(&boot, StreamRole::Boot).unwrap();
        assert_eq!((t.len(), next), (1, 7));
        let looping = stream(&[word(0x6800_0000, 0x08), word(0x6800_0000, 0x08)]);
        assert!(trace_stream_dmas(&looping, StreamRole::Boot).is_err());
    }

    #[test]
    fn patched_word_scan_uses_the_placed_bank() {
        let mut copy = vec![0u8; 32];
        copy[8..12].copy_from_slice(&0x1afb_0010u32.to_le_bytes());
        copy[16..20].copy_from_slice(&0x0000_0001u32.to_le_bytes());
        let rg = RelocGroup {
            patches: vec![aries_mxq::RelocPatch {
                base_addr: 0x8_0000_0000,
                offset_lists: [vec![1, 2], vec![], vec![]],
            }],
            regions: Vec::new(),
            target_blobs: Vec::new(),
        };
        // Slot-0 input at the start of bank 0, slot-1 copy placed in bank 1.
        let ranges = [(0x8_0000_0000u64, 0x8_0000_1000u64)];
        let bank1 = |_| Some(0x9_0000_0000u64);
        assert_eq!(patched_word_into_ranges(&copy, &rg, bank1, &ranges), None);
        let bank0 = |_| Some(0x8_1afb_0000u64);
        assert_eq!(
            patched_word_into_ranges(&copy, &rg, bank0, &ranges),
            Some((2, 0x8_0000_0001))
        );
    }

    /// Narrowed scope: a projection whose variants start through an IMEM bootstrap is no
    /// second-slot candidate, so a two-slot load allocates no second slot for it and keeps one.
    #[test]
    fn second_slot_refuses_imem_bootstrap_handoff() {
        ALLOW_IMEM_HANDOFF.with(|f| f.set(false));
        let pack = synthetic_mxqv8_qwen3_pack(&[4, 8]);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        let mut alloc = BankAllocator::new(4);
        let (req_in, req_out) = pack_batched_arena_requirements(&reader, 4096, 4096).unwrap();
        let io = SharedIoArena::new(&dev, &mut alloc, req_in, req_out, false, true).unwrap();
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
        assert!(!proj.second_slot_candidate());
        ALLOW_IMEM_HANDOFF.with(|f| f.set(true));
        assert!(proj.second_slot_candidate());
        ALLOW_IMEM_HANDOFF.with(|f| f.set(false));
        // The whole load still succeeds with two slots requested, on one slot.
        let mock = Arc::new(MockDevice::new());
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
        let res = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                max_seq_len: 32,
                prefill_slots: 2,
                ..PackLlmOptions::default()
            },
        );
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        assert!(res.is_ok());
        assert!(LAST_SLOT_REFUSAL.with(|r| r.borrow_mut().take()).is_none());
    }

    #[test]
    fn second_slot_refuses_misbased_references() {
        ALLOW_IMEM_HANDOFF.with(|f| f.set(true));
        SYNTH_FULL_RELOC.with(|f| f.set(true));
        SYNTH_MISBASED_IN.with(|f| f.set(true));
        let pack = synthetic_mxqv8_qwen3_pack_with(&[4, 8], false);
        SYNTH_MISBASED_IN.with(|f| f.set(false));
        SYNTH_FULL_RELOC.with(|f| f.set(false));
        let mock = Arc::new(MockDevice::new());
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
        let res = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                max_seq_len: 32,
                prefill_slots: 2,
                ..PackLlmOptions::default()
            },
        );
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        assert!(
            res.is_ok(),
            "the projection keeps one slot; the load goes on"
        );
        let why = LAST_SLOT_REFUSAL
            .with(|r| r.borrow_mut().take())
            .expect("a refusal");
        assert!(why.contains("patched against"), "{why}");
    }

    /// A copy whose input or output is not relocated by a MOVI patch is refused; that projection
    /// keeps one slot.
    #[test]
    fn second_slot_refuses_streams_without_io_relocation() {
        ALLOW_IMEM_HANDOFF.with(|f| f.set(true));
        let pack = synthetic_mxqv8_qwen3_pack_with(&[4, 8], false);
        let mock = Arc::new(MockDevice::new());
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
        let res = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                max_seq_len: 32,
                prefill_slots: 2,
                ..PackLlmOptions::default()
            },
        );
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        assert!(
            res.is_ok(),
            "the projection keeps one slot; the load goes on"
        );
        let why = LAST_SLOT_REFUSAL
            .with(|r| r.borrow_mut().take())
            .expect("a refusal");
        // The DMA trace sees the copy still reaching the slot-0 I/O.
        assert!(why.contains("expected the slot-1"), "{why}");
    }

    /// Without `dispatch_stats`, the report JSON keeps its previous fields.
    #[test]
    fn default_report_omits_dispatch_stats() {
        let pack = synthetic_mxqv8_qwen3_pack(&[4, 8]);
        let mock = Arc::new(MockDevice::new());
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
        let mut runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                max_seq_len: 32,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        mock.set_compute_hook(synthetic_gemm_hook(runner.io_phys().unwrap()));
        let report = runner.generate_ids(&[1, 2, 3, 4, 5], 2, false).unwrap();
        assert!(report.dispatch.is_none());
        let json = serde_json::to_value(&report).unwrap();
        assert!(json.get("dispatch").is_none());
    }

    #[test]
    fn unconfirmed_dma_keeps_runner_cores_and_all_ddr_at_teardown() {
        let pack = synthetic_mxqv8_qwen3_pack(&[4, 8]);
        let mock = Arc::new(MockDevice::with_strict_dma());
        let mut runner = load_on_device(&pack, &mock, mock.clone(), false, 0);
        let before = mock.stats();
        mock.fail_next_dma_stop();
        let err = runner.generate_ids(&[1, 2, 3, 4], 2, false).unwrap_err();
        assert!(err.to_string().contains("DMA"), "{err}");
        assert!(runner.shutdown().is_err());
        drop(runner);
        let after = mock.stats();
        assert_eq!(after.dma_inflight, 1);
        assert_eq!(after.ddr_free_count, before.ddr_free_count);
        assert_eq!(after.dma_host_releases, before.dma_host_releases);
        assert_eq!(Arc::strong_count(&mock), 1);
        assert!(matches!(
            mock.lock_cores(CoreSelection::all(), LockCoreMode::All),
            Err(aries_ioctl::IoctlError::CoreBusy)
        ));
    }

    /// A dispatch whose completion cannot be confirmed keeps its cores locked and its DDR
    /// allocated through runner teardown, which still drops every device reference so the device
    /// can close; once a later wait confirms completion, teardown releases them as usual. The
    /// rule holds with and without a dispatch trace.
    #[test]
    fn unconfirmed_dispatch_quarantines_cores_and_ddr_at_teardown() {
        let pack = synthetic_mxqv8_qwen3_pack(&[4, 8]);
        let prompt: Vec<u32> = (0..12).map(|i| ((i * 37 + 11) % 509) as u32).collect();
        for ((overlap, extra_failed_waits, released), traced) in [
            (true, 0usize, true),
            (true, 1, false),
            (false, 0, true),
            (false, 1, false),
        ]
        .into_iter()
        .flat_map(|case| [(case, false), (case, true)])
        {
            let mock = Arc::new(MockDevice::new());
            let fault = Arc::new(FaultDevice::new(mock.clone()));
            let trace = TempPack(pack.0.with_extension("trace.jsonl"));
            let mut runner = load_on_device_with_options(
                &pack,
                &mock,
                fault.clone(),
                PackLlmOptions {
                    prefill_overlap: overlap,
                    prefill_overlap_lag: Some(0),
                    dispatch_trace: traced.then(|| trace.0.clone()),
                    ..PackLlmOptions::default()
                },
            );
            let frees_after_load = FaultDevice::count(&fault.free_calls);
            if overlap {
                // The first wait (an overlapped prefill dispatch) fails.
                *fault.fail_waits.lock().unwrap() = 1 + extra_failed_waits;
            } else {
                // A blocking submit reaches the device but reports a timeout: completion is
                // uncertain.
                fault
                    .fail_submit_after_post
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                *fault.fail_waits.lock().unwrap() = extra_failed_waits;
            }
            let err = runner.generate_ids(&prompt, 2, false).unwrap_err();
            assert!(err.to_string().contains("1000"), "{err}");
            // The runner is poisoned: no further dispatch, DMA, or IMEM upload reaches the device.
            fault
                .fail_submit_after_post
                .store(false, std::sync::atomic::Ordering::SeqCst);
            let events_before = fault.events.lock().unwrap().len();
            assert!(runner.generate_ids(&prompt, 2, false).is_err());
            assert_eq!(fault.events.lock().unwrap().len(), events_before);
            drop(runner);
            if traced {
                let lines = read_complete_dispatch_trace(&trace.0);
                assert_eq!(lines.len() - 1, FaultDevice::count(&fault.submit_calls));
                let failed = lines.last().unwrap();
                assert!(failed["t_done"].is_null() && failed["t_dma_out_start"].is_null());
                assert_eq!(failed["t_wait_start"].is_number(), overlap);
            } else {
                assert!(!trace.0.exists());
            }
            let unlocked = FaultDevice::count(&fault.unlock_calls) > 0;
            let freed = FaultDevice::count(&fault.free_calls) > frees_after_load;
            assert_eq!(
                (unlocked, freed),
                (released, released),
                "overlap={overlap} extra_failed_waits={extra_failed_waits} traced={traced}"
            );
            // Teardown always tried to confirm completion before deciding.
            assert!(matches!(
                fault.events.lock().unwrap().last(),
                Some(DeviceEvent::Wait(..))
            ));
            // Either way the runner holds no device reference, so the device can close and the
            // driver can reclaim the cores and DDR.
            assert_eq!(Arc::strong_count(&fault), 1);
        }
    }

    /// The Gemma 4 runner applies the same teardown rule after a submit that reaches the device but
    /// reports a failure.
    #[test]
    fn gemma4_unconfirmed_dispatch_quarantines_cores_and_ddr_at_teardown() {
        let (pack, ..) = gemma4_ple_test_pack();
        for (failed_waits, released) in [(0usize, true), (1, false)] {
            let fault = Arc::new(FaultDevice::new(Arc::new(MockDevice::new())));
            TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(fault.clone()));
            let runner = PackLlmRunner::load(
                &pack.0,
                PackLlmOptions {
                    backend: PackBackend::Mock,
                    max_seq_len: 16,
                    timeout_ms: 1000,
                    ..PackLlmOptions::default()
                },
            );
            TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
            let mut runner = runner.unwrap();
            let frees_after_load = FaultDevice::count(&fault.free_calls);
            fault
                .fail_submit_after_post
                .store(true, std::sync::atomic::Ordering::SeqCst);
            *fault.fail_waits.lock().unwrap() = failed_waits;
            assert!(runner.generate_ids(&[2, 19, 5, 7], 2, false).is_err());
            drop(runner);
            let unlocked = FaultDevice::count(&fault.unlock_calls) > 0;
            let freed = FaultDevice::count(&fault.free_calls) > frees_after_load;
            assert_eq!((unlocked, freed), (released, released), "{failed_waits}");
            assert!(matches!(
                fault.events.lock().unwrap().last(),
                Some(DeviceEvent::Wait(..))
            ));
            assert_eq!(Arc::strong_count(&fault), 1);
        }
    }

    /// Every DDR DMA transfer and IMEM upload is charged exactly once, to its own part of `io_ms`,
    /// on the staged, regular batched, and blocking M=1 paths, with the shared I/O arena on and
    /// off. Each transfer, and the staged IMEM preparation, sleeps `DELAY_MS`: a missed interval
    /// leaves a part below its floor, and a double count pushes `io_ms` past the wall time of the
    /// call. Neither bound depends on how quickly the thread is scheduled.
    #[test]
    fn dispatch_io_split_charges_each_transfer_once() {
        const DELAY_MS: u64 = 20;
        let pack = synthetic_mxqv8_qwen3_pack(&[4, 8]);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        for shared_io in [true, false] {
            let mut fault = FaultDevice::new(Arc::new(MockDevice::new()));
            fault.bar4_block_delay_ms = DELAY_MS;
            fault.dma_delay_ms = DELAY_MS;
            let fault = Arc::new(fault);
            let dev: Arc<dyn AriesDevice> = fault.clone();
            dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
                .unwrap();
            let mut alloc = BankAllocator::new(4);
            let (req_in, req_out) = pack_batched_arena_requirements(&reader, 4096, 4096).unwrap();
            let mut io =
                SharedIoArena::new(&dev, &mut alloc, req_in, req_out, false, shared_io).unwrap();
            let proj = load_sharded_proj(
                &reader,
                "layer_00_o_proj",
                &PackBackend::Mock,
                Some(&dev),
                &mut alloc,
                Some(&io),
                shared_io,
            )
            .unwrap();
            let x = vec![0.25f32; 8 * 512];
            let mut out = vec![0.0f32; 8 * 512];
            let mut npu_ns = 0u64;
            for path in ["staged", "batched", "m1"] {
                let before = io.counters().totals();
                let (w0, r0, i0) = fault.transfer_counts();
                let prep_pause = if path == "staged" {
                    std::time::Duration::from_millis(DELAY_MS)
                } else {
                    std::time::Duration::ZERO
                };
                TEST_IMEM_PREP_PAUSE.with(|p| p.set(prep_pause));
                let t_call = Instant::now();
                match path {
                    "staged" => {
                        let mut npu = PrefillNpu::<false> {
                            backend: &PackBackend::Mock,
                            dev: Some(&dev),
                            io: Some(&mut io),
                            timeout_ms: 1000,
                            npu_ns: &mut npu_ns,
                        };
                        let staged = stage_single_dispatch(&proj, 8, &x).unwrap();
                        npu.run_staged(&proj, staged, None).unwrap();
                    }
                    "batched" => run_sharded_proj_batched_overlap::<false>(
                        &proj,
                        8,
                        &x,
                        &PackBackend::Mock,
                        Some(&dev),
                        Some(&mut io),
                        1000,
                        &mut out,
                        &mut npu_ns,
                        &mut || Ok(()),
                    )
                    .unwrap(),
                    _ => run_sharded_proj::<false>(
                        &proj,
                        &x[..512],
                        &PackBackend::Mock,
                        Some(&dev),
                        Some(&mut io),
                        1000,
                        &mut out[..512],
                        &mut npu_ns,
                    )
                    .unwrap(),
                }
                let wall_ms = t_call.elapsed().as_secs_f64() * 1e3;
                TEST_IMEM_PREP_PAUSE.with(|p| p.set(std::time::Duration::ZERO));
                let report = io.counters().totals().since(before);
                let (w, r, i) = fault.transfer_counts();
                assert!(w > w0 && r > r0 && i > i0, "{path} shared_io={shared_io}");
                let prep_ms = prep_pause.as_secs_f64() * 1e3;
                for (part, ms, n, extra_ms) in [
                    ("dma_in", report.dma_in_ms, w - w0, 0.0),
                    ("imem", report.imem_ms, i - i0, prep_ms),
                    ("dma_out", report.dma_out_ms, r - r0, 0.0),
                ] {
                    let ms = ms.unwrap();
                    let floor = (n as u64 * DELAY_MS) as f64 + extra_ms;
                    assert!(
                        ms >= floor,
                        "{path} shared_io={shared_io} {part}: {ms} ms, below {floor} ms"
                    );
                }
                let parts = [report.dma_in_ms, report.imem_ms, report.dma_out_ms];
                let sum: f64 = parts.iter().map(|ms| ms.unwrap()).sum();
                assert!((report.io_ms - sum).abs() < 1e-9);
                // The parts are disjoint intervals inside the call, so they cannot add up to more
                // than its wall time unless one is counted twice.
                assert!(
                    report.io_ms <= wall_ms,
                    "{path} shared_io={shared_io}: io {} ms > call {wall_ms} ms",
                    report.io_ms
                );
            }
        }
    }

    /// A report written before the io split existed keeps `io_ms` and reads its split as absent,
    /// not as zero; new reports always carry the split.
    #[test]
    fn dispatch_reports_without_the_io_split_read_as_absent() {
        let old = r#"{"dispatches":114,"quant_ms":0.07,"io_ms":2.0,"dequant_ms":0.18}"#;
        let report: DispatchPhaseReport = serde_json::from_str(old).unwrap();
        assert_eq!(report.io_ms, 2.0);
        assert_eq!(
            (report.dma_in_ms, report.imem_ms, report.dma_out_ms),
            (None, None, None)
        );
        let json = serde_json::to_value(&report).unwrap();
        assert!(json.get("dma_in_ms").is_none() && json.get("io_ms").is_some());

        let counters = DispatchCounters::default();
        let before = counters.totals();
        // A pause between two back-to-back parts lands in the later part, not nowhere.
        let t0 = Instant::now();
        let t1 = counters.dma_in_since(t0);
        std::thread::sleep(std::time::Duration::from_millis(5));
        let t2 = counters.imem_since(t1);
        counters.dma_out_since(t2);
        let new = counters.totals().since(before);
        assert!(new.imem_ms.unwrap() >= 5.0);
        let round: DispatchPhaseReport =
            serde_json::from_str(&serde_json::to_string(&new).unwrap()).unwrap();
        assert_eq!(round, new);
        assert!(new.dma_in_ms.is_some() && new.imem_ms.is_some() && new.dma_out_ms.is_some());
    }

    /// Inside [`with_cpu_sim_device_order`] the simulator's O8 outputs round like the device
    /// path, on both the single- and the multi-threaded path: the reviewer's case gives
    /// `0x410076c8` there and `0x410076c9` in the simulator's historical order. The setting ends
    /// with the call, also after a panic or a nested call.
    #[test]
    fn cpu_sim_device_order_matches_the_device_dequant() {
        let (q, scale, inv) = (37i8, 0.31f32, 0.7f32);
        assert_eq!(dequant_o8(q, scale, inv).to_bits(), 0x4100_76c8);
        let mut out = [0.0f32];
        dequant_into(&[q as u8], &[scale], inv, &mut out);
        assert_eq!(out[0].to_bits(), 0x4100_76c8);
        let oc = ARIES_TILE_OC;
        let params = PostMacParam {
            bias_i24: i32::from(q),
            mult_pos: 1,
            mult_neg: 1,
            shift_lo: 0,
            shift_hi: 0,
            base_shift_hw: 7,
        };
        for ic in [1, 8_192] {
            let sim = CpuSimLinear {
                w_q: vec![0; oc * ic],
                params: vec![params; oc],
                oc,
                ic,
                out_is_16: false,
            };
            let x_q = vec![0; ic];
            let mut output = [f32::NAN; ARIES_TILE_OC];
            with_cpu_sim_device_order(|| sim.run_i8_into(&x_q, &[scale], inv, &mut output));
            assert!(output.iter().all(|v| v.to_bits() == 0x4100_76c8), "ic={ic}");
            sim.run_i8_into(&x_q, &[scale], inv, &mut output);
            assert!(output.iter().all(|v| v.to_bits() == 0x4100_76c9), "ic={ic}");
        }
        let on = || CPU_SIM_DEVICE_ORDER.with(std::cell::Cell::get);
        assert!(!on());
        assert!(
            std::panic::catch_unwind(|| with_cpu_sim_device_order(|| panic!("inside"))).is_err()
        );
        assert!(!on());
        with_cpu_sim_device_order(|| {
            with_cpu_sim_device_order(|| assert!(on()));
            assert!(on());
        });
        assert!(!on());
    }

    /// The probe's expected output region, here for an all -91 output (what a constant 0xA5
    /// fill decodes to) in O16 and O8: every read offset holds the code that decodes to the
    /// reference, the complement differs at each of them, and an output region the dispatch left
    /// untouched fails both the raw and the float check. Distinct codes come back exactly, and a
    /// value between two codes is refused.
    #[test]
    fn expected_output_region_catches_an_untouched_all_minus_91_tile() {
        let pack = synthetic_mxqv8_qwen3_pack(&[4, 8]);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let (req_in, req_out) = pack_batched_arena_requirements(&reader, 4096, 4096).unwrap();
        let io = SharedIoArena::new(&dev, &mut alloc, req_in, req_out, false, true).unwrap();
        let mut proj = load_sharded_proj(
            &reader,
            "layer_00_o_proj",
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();
        let m = proj.single_dispatch_rows(8).unwrap();
        let len = proj.shards[0].variant_for_rows(m).unwrap().out_bytes;
        assert_eq!(
            proj.output_region(8).unwrap(),
            (proj.slot_io(0, m).unwrap().1, len)
        );
        let (k, n) = (proj.input_k().unwrap(), proj.output_n());
        let x: Vec<f32> = (0..8 * k)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        for out_is_16 in [true, false] {
            proj.shards[0].out_is_16 = out_is_16;
            let a5 = vec![0xA5u8; len];
            let want = proj.decode_output_region(8, &x, &a5).unwrap();
            let (expect, offsets) = proj.expected_output_region(8, &x, &want).unwrap();
            assert_eq!(offsets.len(), 8 * n * if out_is_16 { 2 } else { 1 });
            assert!(offsets.iter().all(|&o| expect[o] == 0xA5));
            let fill: Vec<u8> = expect.iter().map(|b| !b).collect();
            proj.write_output_region(&dev, 8, &fill).unwrap();
            let back = proj.read_output_region(&dev, 8).unwrap();
            assert_eq!(back, fill);
            assert!(offsets.iter().all(|&o| back[o] != expect[o]));
            let got = proj.decode_output_region(8, &x, &back).unwrap();
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() != b.to_bits())
            );
            assert!(proj.write_output_region(&dev, 8, &fill[1..]).is_err());

            let varied: Vec<u8> = (0..len).map(|i| (i * 29 + 3) as u8).collect();
            let mut want = proj.decode_output_region(8, &x, &varied).unwrap();
            let (expect, offsets) = proj.expected_output_region(8, &x, &want).unwrap();
            assert!(offsets.iter().all(|&o| expect[o] == varied[o]));
            want[3] = f32::from_bits(want[3].to_bits() ^ 1);
            let err = proj
                .expected_output_region(8, &x, &want)
                .unwrap_err()
                .to_string();
            assert!(err.contains("row 0 col 3"), "{err}");
        }
    }

    /// [`output_offsets`] names the bytes the readback reads for each output, in both layouts
    /// and both output widths: changing exactly such a byte changes exactly that output, and the
    /// expected-region codec round-trips in each layout.
    #[test]
    fn output_offsets_match_the_readback_in_both_layouts() {
        let pack = synthetic_mxqv8_qwen3_pack(&[4, 8]);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let (req_in, req_out) = pack_batched_arena_requirements(&reader, 4096, 4096).unwrap();
        let io = SharedIoArena::new(&dev, &mut alloc, req_in, req_out, false, true).unwrap();
        let mut proj = load_sharded_proj(
            &reader,
            "layer_00_o_proj",
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();
        let m = proj.single_dispatch_rows(8).unwrap();
        let (k, n) = (proj.input_k().unwrap(), proj.output_n());
        let x: Vec<f32> = (0..8 * k)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        let vi = proj.shards[0]
            .prefill_variants
            .iter()
            .position(|v| v.rows == m)
            .unwrap();
        let len = proj.shards[0].prefill_variants[vi].out_bytes;
        let tiles = n.div_ceil(ARIES_TILE_OC);
        for layout in [
            GemmOutputLayout::PlanarPerOcTile,
            GemmOutputLayout::RowMajor,
        ] {
            for out_is_16 in [true, false] {
                let shard = &mut proj.shards[0];
                shard.out_is_16 = out_is_16;
                let var = &mut shard.prefill_variants[vi];
                var.output_layout = layout;
                // A row-major row holds all of one row's tiles, 128 bytes each in O16.
                var.out_row_bytes = if out_is_16 { tiles * 128 } else { n };
                let base: Vec<u8> = (0..len).map(|i| (i * 7 + 1) as u8).collect();
                let before = proj.decode_output_region(8, &x, &base).unwrap();
                for (r, c) in [(0, 0), (0, 63), (1, 64), (3, 200), (7, n - 1)] {
                    let var = &proj.shards[0].prefill_variants[vi];
                    let (hi, lo) = output_offsets(var, out_is_16, r, c);
                    for off in std::iter::once(hi).chain(lo) {
                        let mut raw = base.clone();
                        raw[off] ^= 0x10;
                        let after = proj.decode_output_region(8, &x, &raw).unwrap();
                        let changed: Vec<usize> = (0..before.len())
                            .filter(|&i| before[i].to_bits() != after[i].to_bits())
                            .collect();
                        assert_eq!(
                            changed,
                            vec![r * n + c],
                            "{layout:?} o16={out_is_16} r={r} c={c} byte {off}"
                        );
                    }
                }
                let (expect, offsets) = proj.expected_output_region(8, &x, &before).unwrap();
                assert!(offsets.iter().all(|&o| expect[o] == base[o]));
            }
        }
    }

    /// Host work that panics while an overlapped dispatch runs still waits for the dispatch before
    /// unwinding and poisons the arena. The dispatch counts as confirmed only if that wait
    /// succeeds; otherwise it stays recorded, so teardown keeps the cores and DDR.
    #[test]
    fn panicking_overlap_work_waits_for_the_dispatch_and_poisons_the_arena() {
        let pack = synthetic_mxqv8_qwen3_pack(&[4, 8]);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        let mock = Arc::new(MockDevice::new());
        let fault = Arc::new(FaultDevice::new(mock.clone()));
        let dev: Arc<dyn AriesDevice> = fault.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let (req_in, req_out) = pack_batched_arena_requirements(&reader, 4096, 4096).unwrap();
        let mut io = SharedIoArena::new(&dev, &mut alloc, req_in, req_out, false, true).unwrap();
        mock.set_compute_hook(synthetic_gemm_hook(io.phys()));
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
        let x = vec![0.25f32; 8 * 512];
        let mut out = vec![0.0f32; 8 * 512];
        let mut npu_ns = 0u64;
        for (staged, wait_fails) in [(false, false), (true, false), (false, true), (true, true)] {
            fault.events.lock().unwrap().clear();
            *fault.fail_waits.lock().unwrap() = usize::from(wait_fails);
            let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut panicking = || -> Result<()> { panic!("host work") };
                if staged {
                    let mut npu = PrefillNpu::<false> {
                        backend: &PackBackend::Mock,
                        dev: Some(&dev),
                        io: Some(&mut io),
                        timeout_ms: 1000,
                        npu_ns: &mut npu_ns,
                    };
                    let staged = stage_single_dispatch(&proj, 8, &x).unwrap();
                    let _ = npu.run_staged(&proj, staged, Some(&mut panicking));
                } else {
                    let _ = run_sharded_proj_batched_overlap::<false>(
                        &proj,
                        8,
                        &x,
                        &PackBackend::Mock,
                        Some(&dev),
                        Some(&mut io),
                        1000,
                        &mut out,
                        &mut npu_ns,
                        &mut panicking,
                    );
                }
            }));
            assert!(unwound.is_err(), "staged={staged} wait_fails={wait_fails}");
            let events = fault.events.lock().unwrap();
            assert!(
                matches!(
                    events.as_slice(),
                    [.., DeviceEvent::Submit(_), DeviceEvent::Wait(..)]
                ),
                "staged={staged}"
            );
            assert!(io.ensure_usable().is_err());
            assert_eq!(io.inflight != 0, wait_fails, "staged={staged}");
            io.inflight = 0;
            io.aborted_reason = None;
            if let Some(ledger) = &io.ledger {
                lock_ledger(ledger).poisoned = None;
            }
        }
    }

    #[test]
    fn dual_variant_mxqv8_zero_hole_ddr_and_batched_dispatch() {
        use crate::archive::{
            BundleEntryMeta, CompressionKind, EntryKind, FEATURE_A16_S8S8_V1,
            FEATURE_BATCHED_GEMM_V1, FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL,
            FLAG_HAS_XYLO_EXT, MXQP_HEADER_SIZE, MXQP_MAGIC, MXQP_VERSION_EXTENDED,
            MxqPackManifest, PAYLOAD_ALIGN, StreamChunkTable, TOC_ENTRY_SIZE, sha256_bytes,
        };
        use crate::schema::XyloExt;

        let k = 64usize;
        let n = 512usize;
        let m_prefill = 4usize;
        let io_hole_bytes = 0x10_0000u64; // 1 MiB I/O prefix before weights
        let weights: Vec<u8> = (0..8 * 4096)
            .map(|i| (((i * 19 + 7) % 13) as i8 - 6) as u8)
            .collect();
        let mut params = vec![0u8; 8 * 512];
        for ob in 0..8 {
            params[ob * 512 + 192..ob * 512 + 256].fill(1);
            params[ob * 512 + 320..ob * 512 + 384].fill(1);
            params[ob * 512 + 496] = 15;
        }
        let scales = vec![0.02f32; n];
        let dual_mxq = build_synthetic_dual_variant_global8_mxq(
            &weights,
            &params,
            &scales,
            m_prefill,
            "planar_tile_major",
            io_hole_bytes,
            true,
        );

        let make_pack = |with_batched_feature: bool| {
            let mut flags = FLAG_HAS_XYLO_EXT | FLAG_HAS_A16_ACTIVATIONS;
            let mut req = vec![FEATURE_A16_S8S8_V1.to_string()];
            if with_batched_feature {
                flags |= FLAG_HAS_BATCHED_PREFILL;
                req.push(FEATURE_BATCHED_GEMM_V1.to_string());
            }
            let raw_crc = crc32fast::hash(&dual_mxq);
            let raw_sha = sha256_bytes(&dual_mxq);
            let manifest = MxqPackManifest {
                format_version: MXQP_VERSION_EXTENDED,
                bundle_name: "dual-var-test".into(),
                default_chunk_bytes: 1024 * 1024,
                xylo_ext: XyloExt::default(),
                required_features: req,
                entries: vec![BundleEntryMeta {
                    toc_index: 0,
                    name: "proj.mxq".into(),
                    kind: EntryKind::MxqSubgraph,
                    dtype: None,
                    shape: vec![],
                    compression: CompressionKind::None,
                    raw_len: dual_mxq.len() as u64,
                    stored_len: dual_mxq.len() as u64,
                    crc32: raw_crc,
                    sha256: crate::archive::hex_encode(&raw_sha),
                    chunk_range: None,
                    npu_ddr_addr: None,
                }],
                stream_chunks: StreamChunkTable {
                    max_chunk_bytes: 1024 * 1024,
                    chunks: vec![],
                },
                expert_table: None,
            };
            let manifest_bytes = serde_json::to_vec(&manifest).unwrap();
            let manifest_crc = crc32fast::hash(&manifest_bytes);
            let manifest_offset = MXQP_HEADER_SIZE as u64;
            let toc_offset = manifest_offset + manifest_bytes.len() as u64;
            let payload_offset =
                (toc_offset + TOC_ENTRY_SIZE as u64).div_ceil(PAYLOAD_ALIGN) * PAYLOAD_ALIGN;
            let total_size = payload_offset + dual_mxq.len() as u64;
            let mut buf = vec![0u8; total_size as usize];
            buf[manifest_offset as usize..manifest_offset as usize + manifest_bytes.len()]
                .copy_from_slice(&manifest_bytes);
            let t = toc_offset as usize;
            buf[t..t + 4].copy_from_slice(&0u32.to_le_bytes());
            buf[t + 4..t + 6].copy_from_slice(&0u16.to_le_bytes());
            buf[t + 6..t + 8].copy_from_slice(&0u16.to_le_bytes());
            buf[t + 8..t + 16].copy_from_slice(&payload_offset.to_le_bytes());
            buf[t + 16..t + 24].copy_from_slice(&(dual_mxq.len() as u64).to_le_bytes());
            buf[t + 24..t + 32].copy_from_slice(&(dual_mxq.len() as u64).to_le_bytes());
            buf[t + 32..t + 36].copy_from_slice(&raw_crc.to_le_bytes());
            buf[t + 36..t + 40].copy_from_slice(&raw_crc.to_le_bytes());
            buf[t + 40..t + 72].copy_from_slice(&raw_sha);
            buf[payload_offset as usize..payload_offset as usize + dual_mxq.len()]
                .copy_from_slice(&dual_mxq);

            let mut hdr = [0u8; MXQP_HEADER_SIZE];
            hdr[0..4].copy_from_slice(&MXQP_MAGIC);
            hdr[4..6].copy_from_slice(&MXQP_VERSION_EXTENDED.to_le_bytes());
            hdr[6..8].copy_from_slice(&flags.to_le_bytes());
            hdr[0x08..0x10].copy_from_slice(&manifest_offset.to_le_bytes());
            hdr[0x10..0x18].copy_from_slice(&(manifest_bytes.len() as u64).to_le_bytes());
            hdr[0x18..0x1C].copy_from_slice(&manifest_crc.to_le_bytes());
            hdr[0x1C..0x20].copy_from_slice(&1u32.to_le_bytes());
            hdr[0x20..0x28].copy_from_slice(&toc_offset.to_le_bytes());
            hdr[0x28..0x30].copy_from_slice(&payload_offset.to_le_bytes());
            hdr[0x30..0x38].copy_from_slice(&total_size.to_le_bytes());
            let hcrc = crc32fast::hash(&hdr[0..0x3C]);
            hdr[0x3C..0x40].copy_from_slice(&hcrc.to_le_bytes());
            buf[0..MXQP_HEADER_SIZE].copy_from_slice(&hdr);
            MxqPackArchive::from_bytes(buf).unwrap()
        };

        // 1. Pack missing FEATURE_BATCHED_GEMM_V1 must fail closed on verify & load.
        let pack_missing = make_pack(false);
        assert!(pack_missing.verify_all().is_err());

        // 2. Pack with FEATURE_BATCHED_GEMM_V1 verifies and sizes SharedIoArena without vocab*M.
        let pack = make_pack(true);
        pack.verify_all().expect("dual-variant pack must verify");
        let base_in = 128usize;
        let base_out = 262_144 * 2; // decode vocab size
        let (req_in, req_out) = pack_batched_arena_requirements(&pack, base_in, base_out).unwrap();
        assert_eq!(req_in, m_prefill * k * 2);
        assert_eq!(req_out, base_out); // vocab_size MUST NOT be multiplied by m_prefill

        // 3. Load on 4-bank MockDevice with shared_io=true and verify ZERO-HOLE Bank-0 DDR.
        let mock = Arc::new(MockDevice::new());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, req_in, req_out, false, true).unwrap();
        let proj = load_sharded_proj(
            &pack,
            "proj",
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();
        let sg = &proj.shards[0];
        assert_eq!(sg._ddr.len(), 4);
        // Naive ddr_bank_spans would exceed 1 MiB (io_hole_bytes + 0x9000); compacted Bank-0 is 64 KiB.
        assert!(
            sg._ddr[0].byte_size() < io_hole_bytes,
            "Bank-0 allocation {} must compact out the {io_hole_bytes}-byte I/O hole",
            sg._ddr[0].byte_size()
        );
        assert_eq!(sg.prefill_variants.len(), 1);
        assert_eq!(sg.prefill_variants[0].rows, m_prefill);
        assert_eq!(
            sg.prefill_variants[0].input_layout,
            GemmInputLayout::PlanarTileMajor
        );
        assert_eq!(
            sg.prefill_variants[0].output_layout,
            GemmOutputLayout::PlanarPerOcTile
        );
        assert_eq!(sg.prefill_variants[0].k_super_lim, 16);
        // Decode and prefill IMEM bootstraps must point to distinct compacted Bank-0 ISA addresses.
        let decode_isa_lo = u32::from_le_bytes(sg.imem_boots[0].1[8..12].try_into().unwrap());
        let prefill_isa_lo = u32::from_le_bytes(
            sg.prefill_variants[0].imem_boots[0].1[8..12]
                .try_into()
                .unwrap(),
        );
        assert_ne!(decode_isa_lo, prefill_isa_lo);
        assert_eq!(prefill_isa_lo.wrapping_sub(decode_isa_lo), 0xa000);

        // 4. Dispatch rows_valid = 5 (m_prefill=4 + 1-token tail) and verify relocated controller addr + core mask.
        let seen_dispatches = Arc::new(std::sync::Mutex::new(Vec::<(u32, u32)>::new()));
        let seen_cb = seen_dispatches.clone();
        mock.set_compute_hook(Arc::new(move |sel, _req, mem| {
            let mut mask = 0u32;
            for (i, &on) in sel.cores.iter().enumerate() {
                if on {
                    mask |= 1u32 << i;
                }
            }
            let mut boot_target = [0u8; 4];
            mem.read(core_seq_to_imem_addr(0).unwrap() + 8, &mut boot_target);
            seen_cb
                .lock()
                .unwrap()
                .push((mask, u32::from_le_bytes(boot_target)));
        }));
        let x_rows: Vec<f32> = (0..5 * k).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let mut out_rows = vec![0.0f32; 5 * n];
        let mut npu_ns = 0u64;
        run_sharded_proj_batched::<false>(
            &proj,
            5,
            &x_rows,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut out_rows,
            &mut npu_ns,
        )
        .unwrap();
        // First dispatch: prefill_m4, second dispatch: decode_m1 tail.
        assert_eq!(
            *seen_dispatches.lock().unwrap(),
            vec![(0x21, prefill_isa_lo), (0x21, decode_isa_lo)]
        );

        // 5. CpuSim batched execution matches M=1 row-by-row at 0 ULP.
        let mut alloc_sim = BankAllocator::new(1);
        let proj_sim = load_sharded_proj(
            &pack,
            "proj",
            &PackBackend::CpuSim,
            None,
            &mut alloc_sim,
            None,
            true,
        )
        .unwrap();
        let mut batched_sim = vec![0.0f32; 5 * n];
        let mut single_sim = vec![0.0f32; 5 * n];
        let mut ns_sim = 0u64;
        run_sharded_proj_batched::<false>(
            &proj_sim,
            5,
            &x_rows,
            &PackBackend::CpuSim,
            None,
            None,
            1000,
            &mut batched_sim,
            &mut ns_sim,
        )
        .unwrap();
        for r in 0..5 {
            run_sharded_proj::<false>(
                &proj_sim,
                &x_rows[r * k..(r + 1) * k],
                &PackBackend::CpuSim,
                None,
                None,
                1000,
                &mut single_sim[r * n..(r + 1) * n],
                &mut ns_sim,
            )
            .unwrap();
        }
        assert_f32_bits(&batched_sim, &single_sim);
        assert_eq!(ns_sim, 0);

        // 6. Overlapped dispatch: host work runs while the batched dispatch executes, the result
        // matches the blocking path, and no DMA or resubmit reaches the busy cores.
        let shard = &proj.shards[0];
        let (in_addr, out_addr, out_bytes) = (shard.in_ddr_addr, shard.out_ddr_addr, 4 * n * 2);
        mock.set_compute_hook(Arc::new(move |_sel, _req, mem| {
            let mut buf = vec![0u8; out_bytes];
            mem.read(in_addr, &mut buf[..4 * k * 2]);
            for (i, b) in buf.iter_mut().enumerate() {
                *b = b.wrapping_add((i % 7) as u8);
            }
            mem.write(out_addr, &buf);
        }));
        let exec = std::time::Duration::from_millis(30);
        mock.set_exec_model(exec, true);
        let x4 = &x_rows[..4 * k];
        let t_seq = Instant::now();
        let mut blocking = vec![0.0f32; 4 * n];
        run_sharded_proj_batched::<false>(
            &proj,
            4,
            x4,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut blocking,
            &mut npu_ns,
        )
        .unwrap();
        std::thread::sleep(exec);
        let seq = t_seq.elapsed();

        let mut calls = 0u32;
        let mut overlapped = vec![0.0f32; 4 * n];
        let mut ns_overlap = 0u64;
        let t_ovl = Instant::now();
        run_sharded_proj_batched_overlap::<false>(
            &proj,
            4,
            x4,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut overlapped,
            &mut ns_overlap,
            &mut || {
                calls += 1;
                std::thread::sleep(exec);
                Ok(())
            },
        )
        .unwrap();
        let ovl = t_ovl.elapsed();
        assert_eq!(calls, 1);
        assert!(blocking.iter().any(|&v| v != 0.0));
        assert_f32_bits(&overlapped, &blocking);
        assert!(seq >= 2 * exec, "sequential {seq:?}");
        assert!(
            ovl + exec / 2 < seq,
            "overlap must hide host work: overlapped {ovl:?} vs sequential {seq:?}"
        );

        // Host work failing mid-dispatch still waits for the cores before returning.
        let err = run_sharded_proj_batched_overlap::<false>(
            &proj,
            4,
            x4,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut overlapped,
            &mut ns_overlap,
            &mut || Err(ExtRuntimeError::Validation("host work".into())),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("host work"), "{err}");
        io.ensure_usable().unwrap();
        run_sharded_proj_batched::<false>(
            &proj,
            4,
            x4,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut overlapped,
            &mut ns_overlap,
        )
        .unwrap();
        assert_f32_bits(&overlapped, &blocking);

        // 7. Staged dispatch (quantize ahead, launch, overlap, wait, deferred dequant) matches the
        // regular batched path bit for bit, including a short chunk padded to the M=4 variant.
        struct StagedChunk {
            rows: usize,
            x: Vec<f32>,
            y: Vec<f32>,
            staged: Vec<Option<StagedRows>>,
            pending: Vec<(usize, RawRows)>,
        }
        impl PrefillChunk<u8> for StagedChunk {
            fn rows(&self) -> usize {
                self.rows
            }
            fn buf(&mut self, id: u8) -> &mut Vec<f32> {
                if id == 0 { &mut self.x } else { &mut self.y }
            }
            fn staged(&mut self) -> &mut Vec<Option<StagedRows>> {
                &mut self.staged
            }
            fn pending(&mut self) -> &mut Vec<(usize, RawRows)> {
                &mut self.pending
            }
        }
        let jobs = [PrefillJob {
            proj: &proj,
            input: 0u8,
            output: 1u8,
        }];
        for rows in [4usize, 3] {
            let mut st = StagedChunk {
                rows,
                x: x_rows[..rows * k].to_vec(),
                y: Vec::new(),
                staged: Vec::new(),
                pending: Vec::new(),
            };
            let mut calls = 0u32;
            {
                let mut ns = 0u64;
                let mut npu = PrefillNpu::<false> {
                    backend: &PackBackend::Mock,
                    dev: Some(&dev),
                    io: Some(&mut io),
                    timeout_ms: 1000,
                    npu_ns: &mut ns,
                };
                prefill_stage(npu.has_device(), &jobs, &mut st);
                assert!(st.staged[0].is_some());
                prefill_dispatch(
                    &mut npu,
                    &jobs,
                    &mut st,
                    Some(&mut || {
                        calls += 1;
                        Ok(())
                    }),
                )
                .unwrap();
            }
            assert_eq!(calls, 1);
            assert_eq!(st.pending.len(), 1);
            let before = io.counters().totals();
            prefill_finish(&jobs, &mut st, Some(&io.counters())).unwrap();
            assert!(st.pending.is_empty());
            let report = io.counters().totals().since(before);
            assert_eq!(report.dispatches, 0);
            assert!(report.dequant_ms > 0.0);
            let mut expect = vec![0.0f32; rows * n];
            run_sharded_proj_batched::<false>(
                &proj,
                rows,
                &x_rows[..rows * k],
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut expect,
                &mut npu_ns,
            )
            .unwrap();
            assert!(expect.iter().any(|&v| v != 0.0));
            assert_f32_bits(&st.y, &expect);
        }
        mock.set_exec_model(std::time::Duration::ZERO, false);

        // A staged job without an I/O arena is an error, not a panic.
        let staged = stage_single_dispatch(&proj, 4, &x_rows[..4 * k]).unwrap();
        let mut ns = 0u64;
        let mut npu = PrefillNpu::<false> {
            backend: &PackBackend::Mock,
            dev: Some(&dev),
            io: None,
            timeout_ms: 1000,
            npu_ns: &mut ns,
        };
        let Err(err) = npu.run_staged(&proj, staged, None) else {
            panic!("a staged job ran without an I/O arena");
        };
        assert_eq!(err.to_string(), "validation error: no shared I/O arena");
    }

    #[test]
    fn planar_tile_major_and_planar_per_oc_tile_match_silicon_wire_layout_bit_exact() {
        // Multi-superchunk A16 input (K=384 => 6 tiles, k_super_lim=4 => chunks [4, 2]):
        // parity 0: kt in [0, 2] then [4]; parity 1: kt in [1, 3] then [5].
        // Each kt stores [HI: M x 64 B][LO: M x 64 B].
        let m = 4usize;
        let k_tiles = 6usize;
        let super_lim = 4usize;
        let mut row_major = vec![0u8; m * k_tiles * 128];
        for r in 0..m {
            for kt in 0..k_tiles {
                let off = (r * k_tiles + kt) * 128;
                for c in 0..64 {
                    row_major[off + c] = ((r * 37 + kt * 11 + c) & 0xff) as u8; // HI
                    row_major[off + 64 + c] = ((r * 53 + kt * 7 + c + 1) & 0xff) as u8; // LO
                }
            }
        }
        let mut packed = vec![0u8; row_major.len()];
        pack_batched_planar_tile_major_into(&row_major, m, k_tiles, true, super_lim, &mut packed);
        let expected_kt_order = [0usize, 2, 4, 1, 3, 5];
        let mut off = 0usize;
        for &kt in &expected_kt_order {
            for r in 0..m {
                let src = (r * k_tiles + kt) * 128;
                assert_eq!(&packed[off..off + 64], &row_major[src..src + 64]);
                off += 64;
            }
            for r in 0..m {
                let src = (r * k_tiles + kt) * 128 + 64;
                assert_eq!(&packed[off..off + 64], &row_major[src..src + 64]);
                off += 64;
            }
        }
        assert_eq!(off, packed.len());

        // PlanarPerOcTile O16 and O8 dequantization must match row-by-row M=1 dequant at 0 ULP.
        let n = 150usize; // non-multiple of 64 (3 OC tiles, last tile partial = 22 lanes)
        let oc_tiles = n.div_ceil(64);
        let rows_valid = 3usize;
        let out_scales: Vec<f32> = (0..n).map(|i| 0.001 * (i as f32 + 1.0)).collect();
        let inv_ratios = [0.75f32, 1.25f32, 0.5f32];

        // O16
        let mut raw_o16_row = vec![0u8; m * oc_tiles * 128];
        let mut raw_o16_planar = vec![0u8; m * oc_tiles * 128];
        for r in 0..m {
            for t in 0..oc_tiles {
                let roff = (r * oc_tiles + t) * 128;
                let pbase = t * m * 128;
                for c in 0..64 {
                    let hi = (((r * 19 + t * 13 + c) % 251) as i32 - 125) as i8 as u8;
                    let lo = (((r * 23 + t * 7 + c) % 251) as i32 - 125) as i8 as u8;
                    raw_o16_row[roff + c] = hi;
                    raw_o16_row[roff + 64 + c] = lo;
                    raw_o16_planar[pbase + r * 64 + c] = hi;
                    raw_o16_planar[pbase + m * 64 + r * 64 + c] = lo;
                }
            }
        }
        let mut ref_o16 = vec![0.0f32; rows_valid * n];
        for r in 0..rows_valid {
            dequant_o16_into(
                &raw_o16_row[r * oc_tiles * 128..(r + 1) * oc_tiles * 128],
                n,
                &out_scales,
                inv_ratios[r],
                &mut ref_o16[r * n..(r + 1) * n],
            );
        }
        let mut got_o16 = vec![0.0f32; rows_valid * n];
        dequant_planar_per_oc_tile_into(
            &raw_o16_planar,
            m,
            rows_valid,
            n,
            true,
            &out_scales,
            &inv_ratios,
            0,
            n,
            0,
            &mut got_o16,
        );
        assert_f32_bits(&got_o16, &ref_o16);

        // O8
        let mut raw_o8_row = vec![0u8; m * oc_tiles * 64];
        let mut raw_o8_planar = vec![0u8; m * oc_tiles * 64];
        for r in 0..m {
            for t in 0..oc_tiles {
                let roff = (r * oc_tiles + t) * 64;
                let pbase = t * m * 64;
                for c in 0..64 {
                    let b = (((r * 17 + t * 29 + c) % 251) as i32 - 125) as i8 as u8;
                    raw_o8_row[roff + c] = b;
                    raw_o8_planar[pbase + r * 64 + c] = b;
                }
            }
        }
        let mut ref_o8 = vec![0.0f32; rows_valid * n];
        for r in 0..rows_valid {
            dequant_into(
                &raw_o8_row[r * oc_tiles * 64..r * oc_tiles * 64 + n],
                &out_scales,
                inv_ratios[r],
                &mut ref_o8[r * n..(r + 1) * n],
            );
        }
        let mut got_o8 = vec![0.0f32; rows_valid * n];
        dequant_planar_per_oc_tile_into(
            &raw_o8_planar,
            m,
            rows_valid,
            n,
            false,
            &out_scales,
            &inv_ratios,
            0,
            n,
            0,
            &mut got_o8,
        );
        assert_f32_bits(&got_o8, &ref_o8);
    }

    #[test]
    fn shared_io_arena_caches_exact_size_pins_batches_bar4_and_falls_back_on_pin_error() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct DmaAuditDevice {
            inner: Arc<MockDevice>,
            active_pins: Mutex<BTreeMap<(u64, bool), u64>>,
            pin_calls: AtomicUsize,
            unpin_calls: AtomicUsize,
            exact_writes: AtomicUsize,
            exact_reads: AtomicUsize,
            mismatched_pinned_ops: AtomicUsize,
            bar4_batch_calls: AtomicUsize,
            bar4_batch_blocks: AtomicUsize,
            bar4_single_calls: AtomicUsize,
            fail_pins: AtomicBool,
        }

        impl DmaAuditDevice {
            fn new(inner: Arc<MockDevice>) -> Self {
                Self {
                    inner,
                    active_pins: Mutex::new(BTreeMap::new()),
                    pin_calls: AtomicUsize::new(0),
                    unpin_calls: AtomicUsize::new(0),
                    exact_writes: AtomicUsize::new(0),
                    exact_reads: AtomicUsize::new(0),
                    mismatched_pinned_ops: AtomicUsize::new(0),
                    bar4_batch_calls: AtomicUsize::new(0),
                    bar4_batch_blocks: AtomicUsize::new(0),
                    bar4_single_calls: AtomicUsize::new(0),
                    fail_pins: AtomicBool::new(false),
                }
            }
        }

        impl AriesDevice for DmaAuditDevice {
            fn backend_name(&self) -> &'static str {
                "dma-audit-mock"
            }
            fn driver_info(&self) -> aries_ioctl::Result<aries_ioctl::DriverInfo> {
                self.inner.driver_info()
            }
            fn fast_info(&self) -> aries_ioctl::Result<Option<aries_ioctl::FastInfo>> {
                self.inner.fast_info()
            }
            fn telemetry(&self) -> aries_ioctl::Result<aries_ioctl::HardwareTelemetry> {
                self.inner.telemetry()
            }
            fn alloc_ddr(
                &self,
                byte_size: u64,
                align_log2: u8,
                fixed_addr: Option<u64>,
            ) -> aries_ioctl::Result<u64> {
                self.inner.alloc_ddr(byte_size, align_log2, fixed_addr)
            }
            fn free_ddr(&self, phy_addr: u64) -> aries_ioctl::Result<()> {
                self.inner.free_ddr(phy_addr)
            }
            fn dma_write(&self, npu_phy_addr: u64, src: &[u8]) -> aries_ioctl::Result<()> {
                self.inner.dma_write(npu_phy_addr, src)
            }
            fn dma_read(&self, npu_phy_addr: u64, dst: &mut [u8]) -> aries_ioctl::Result<()> {
                self.inner.dma_read(npu_phy_addr, dst)
            }
            fn dma_pin(
                &self,
                user_ptr: u64,
                byte_size: u64,
                dir: DmaDirection,
            ) -> aries_ioctl::Result<()> {
                self.pin_calls.fetch_add(1, Ordering::SeqCst);
                if self.fail_pins.load(Ordering::SeqCst) {
                    return Err(aries_ioctl::IoctlError::InvalidArgument(
                        "injected dma_pin ENOMEM".into(),
                    ));
                }
                self.inner.dma_pin(user_ptr, byte_size, dir)?;
                let is_from_dev = matches!(dir, DmaDirection::FromDevice);
                self.active_pins
                    .lock()
                    .unwrap()
                    .insert((user_ptr, is_from_dev), byte_size);
                Ok(())
            }
            fn dma_unpin(
                &self,
                user_ptr: u64,
                byte_size: u64,
                dir: DmaDirection,
            ) -> aries_ioctl::Result<()> {
                self.unpin_calls.fetch_add(1, Ordering::SeqCst);
                let is_from_dev = matches!(dir, DmaDirection::FromDevice);
                let removed = self
                    .active_pins
                    .lock()
                    .unwrap()
                    .remove(&(user_ptr, is_from_dev));
                assert_eq!(removed, Some(byte_size));
                self.inner.dma_unpin(user_ptr, byte_size, dir)
            }
            fn dma_write_pinned(
                &self,
                npu_phy_addr: u64,
                buf_ptr: u64,
                byte_offset: u32,
                src: &[u8],
            ) -> aries_ioctl::Result<()> {
                let exact = byte_offset == 0
                    && self.active_pins.lock().unwrap().get(&(buf_ptr, false))
                        == Some(&(src.len() as u64));
                if exact {
                    self.exact_writes.fetch_add(1, Ordering::SeqCst);
                } else {
                    self.mismatched_pinned_ops.fetch_add(1, Ordering::SeqCst);
                }
                self.inner
                    .dma_write_pinned(npu_phy_addr, buf_ptr, byte_offset, src)
            }
            fn dma_read_pinned(
                &self,
                npu_phy_addr: u64,
                buf_ptr: u64,
                byte_offset: u32,
                dst: &mut [u8],
            ) -> aries_ioctl::Result<()> {
                let exact = byte_offset == 0
                    && self.active_pins.lock().unwrap().get(&(buf_ptr, true))
                        == Some(&(dst.len() as u64));
                if exact {
                    self.exact_reads.fetch_add(1, Ordering::SeqCst);
                } else {
                    self.mismatched_pinned_ops.fetch_add(1, Ordering::SeqCst);
                }
                self.inner
                    .dma_read_pinned(npu_phy_addr, buf_ptr, byte_offset, dst)
            }
            fn lock_cores(
                &self,
                requested: CoreSelection,
                mode: LockCoreMode,
            ) -> aries_ioctl::Result<aries_ioctl::CoreLockGrant> {
                self.inner.lock_cores(requested, mode)
            }
            fn unlock_cores(&self, selection: CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.unlock_cores(selection)
            }
            fn post_infer(&self, selection: CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.post_infer(selection)
            }
            fn post_infer_cq(
                &self,
                selection: CoreSelection,
                cq_value: u32,
            ) -> aries_ioctl::Result<()> {
                self.inner.post_infer_cq(selection, cq_value)
            }
            fn wait_done(
                &self,
                selection: CoreSelection,
                timeout_ms: u64,
            ) -> aries_ioctl::Result<()> {
                self.inner.wait_done(selection, timeout_ms)
            }
            fn submit_batch(&self, ops: &[CqBatchOp]) -> aries_ioctl::Result<u32> {
                self.inner.submit_batch(ops)
            }
            fn process_snapshots(&self) -> aries_ioctl::Result<Vec<aries_ioctl::ProcessInfo>> {
                self.inner.process_snapshots()
            }
            fn bar4_write_cached(
                &self,
                _phys_addr: u64,
                _data: &[u8],
            ) -> aries_ioctl::Result<bool> {
                self.bar4_single_calls.fetch_add(1, Ordering::SeqCst);
                Ok(true)
            }
            fn bar4_write_blocks_batch(
                &self,
                writes: &[(u64, &[u8])],
            ) -> aries_ioctl::Result<bool> {
                self.bar4_batch_calls.fetch_add(1, Ordering::SeqCst);
                self.bar4_batch_blocks
                    .fetch_add(writes.len(), Ordering::SeqCst);
                Ok(true)
            }
        }

        let k = 64usize;
        let n = 512usize;
        let weights = vec![1u8; 8 * 4096];
        let mut params = vec![0u8; 8 * 512];
        for ob in 0..8 {
            params[ob * 512 + 192..ob * 512 + 256].fill(1);
            params[ob * 512 + 320..ob * 512 + 384].fill(1);
            params[ob * 512 + 496] = 7;
        }
        let scales = vec![0.02f32; n];
        let mxq = build_synthetic_dual_variant_global8_mxq(
            &weights,
            &params,
            &scales,
            4,
            "planar_tile_major",
            0x20000,
            false,
        );
        let archive = MxqArchive::parse(&mxq).unwrap();

        let mock = Arc::new(MockDevice::new());
        let audit = Arc::new(DmaAuditDevice::new(mock.clone()));
        let dev: Arc<dyn AriesDevice> = audit.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 4096, 524_288, true, true).unwrap();
        // This test exercises the 64 KiB polled-chunk pins (`ARIES_IO_PIN_PARTS=0`).
        io.pin_parts = None;
        let sg = load_subgraph_archive(
            "proj",
            &archive,
            false,
            true,
            false,
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some((io.in_phy, io.out_phy)),
            None,
            BankCap::Budget,
        )
        .unwrap();
        let shards = [sg];

        // 1. Decode wave (64 B in, 512 B out) + repeated wave: 100% exact-size pins, reused on 2nd call,
        // and 1 batched BAR4 IMEM call per wave (2 Global8 blocks), 0 single BAR4 calls.
        let input = vec![0.5f32; k];
        let (mask1, _) = io
            .stage_wave(dev.as_ref(), &shards, &input, &mut ())
            .unwrap();
        assert_eq!(mask1, (1 << 0) | (1 << 5));
        let wr1 = io.read_wave_output(&shards, &mut ()).unwrap();
        assert_eq!(wr1.unwrap().exact_len, Some(512));
        let _ = io.read_shard_output(&shards[0], wr1, &mut ()).unwrap();
        let pins_after_first = audit.pin_calls.load(Ordering::SeqCst);

        let _ = io
            .stage_wave(dev.as_ref(), &shards, &input, &mut ())
            .unwrap();
        let wr2 = io.read_wave_output(&shards, &mut ()).unwrap();
        let _ = io.read_shard_output(&shards[0], wr2, &mut ()).unwrap();
        assert_eq!(
            audit.pin_calls.load(Ordering::SeqCst),
            pins_after_first,
            "second decode wave must reuse cached exact-size pins"
        );
        assert_eq!(audit.mismatched_pinned_ops.load(Ordering::SeqCst), 0);
        assert_eq!(audit.bar4_batch_calls.load(Ordering::SeqCst), 2);
        assert_eq!(audit.bar4_batch_blocks.load(Ordering::SeqCst), 4);
        assert_eq!(audit.bar4_single_calls.load(Ordering::SeqCst), 0);

        // 2. Batched wave (rows=4: 256 B in, 2048 B out) uses exact-size pins + batched BAR4 IMEM.
        let x4 = vec![0.25f32; 4 * k];
        let (mask_b, _) = io
            .stage_wave_batched(dev.as_ref(), &shards, 4, 4, &x4, &mut ())
            .unwrap();
        assert_eq!(mask_b, (1 << 0) | (1 << 5));
        let wr_b = io.read_wave_output_batched(&shards, 4, &mut ()).unwrap();
        assert_eq!(wr_b.unwrap().exact_len, Some(2048));
        assert_eq!(audit.mismatched_pinned_ops.load(Ordering::SeqCst), 0);
        assert_eq!(audit.bar4_batch_calls.load(Ordering::SeqCst), 3);
        assert_eq!(audit.bar4_batch_blocks.load(Ordering::SeqCst), 6);

        // 3. 524,288 B (lm_head-sized) output read uses 8 chunked polled exact-size pins, 0 IRQ ops.
        let lm_len = 524_288usize;
        let expected_lm: Vec<u8> = (0..lm_len).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();
        mock.dma_write(io.out_phy, &expected_lm).unwrap();
        let irq_before = mock.stats().dma_irq_ops;
        let polled_before = mock.stats().dma_polled_ops;
        let out_phy = io.out_phy;
        let (lm_buf, lm_exact) = io.out_buf_for_len(lm_len).unwrap();
        assert_eq!(lm_exact, Some(lm_len));
        lm_buf.read_from_npu(out_phy, lm_len).unwrap();
        assert_eq!(lm_buf.as_slice(), expected_lm.as_slice());
        assert_eq!(mock.stats().dma_irq_ops, irq_before);
        assert_eq!(mock.stats().dma_polled_ops - polled_before, 8);
        assert_eq!(audit.mismatched_pinned_ops.load(Ordering::SeqCst), 0);
        assert_eq!(audit.exact_writes.load(Ordering::SeqCst), 3);
        assert_eq!(audit.exact_reads.load(Ordering::SeqCst), 11);

        // 4. Pin failure (ENOMEM) with clean rollback falls back transparently to in_pin/out_pin
        // and remembers failure.
        audit.fail_pins.store(true, Ordering::SeqCst);
        let pins_before_fail = audit.pin_calls.load(Ordering::SeqCst);
        let fallback_len = 12_288usize;
        let fb = io.in_buf_for_len(fallback_len).unwrap();
        assert_eq!(fb.len(), io.in_pin.len());
        let pins_after_fail = audit.pin_calls.load(Ordering::SeqCst);
        assert_eq!(pins_after_fail, pins_before_fail + 1);
        let fb_again = io.in_buf_for_len(fallback_len).unwrap();
        assert_eq!(fb_again.len(), io.in_pin.len());
        assert_eq!(
            audit.pin_calls.load(Ordering::SeqCst),
            pins_after_fail,
            "failed exact-size pin must not retry dma_pin on every wave"
        );

        // 5. Explicit shutdown + drop releases every pinned buffer cleanly.
        io.shutdown().unwrap();
        drop(io);
        assert!(audit.active_pins.lock().unwrap().is_empty());
        assert_eq!(
            audit.pin_calls.load(Ordering::SeqCst) - 1, // exclude the 1 injected ENOMEM failure
            audit.unpin_calls.load(Ordering::SeqCst)
        );
    }

    #[test]
    fn failed_unpin_retains_backing_storage_poisons_arena_and_cleans_up_on_shutdown() {
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct UnpinFaultDevice {
            inner: Arc<MockDevice>,
            active_pins: Mutex<BTreeMap<(u64, bool), u64>>,
            pin_attempt: AtomicUsize,
            fail_pin_on_attempt: AtomicUsize,
            fail_unpin: AtomicBool,
        }

        impl AriesDevice for UnpinFaultDevice {
            fn backend_name(&self) -> &'static str {
                "unpin-fault-mock"
            }
            fn driver_info(&self) -> aries_ioctl::Result<aries_ioctl::DriverInfo> {
                self.inner.driver_info()
            }
            fn fast_info(&self) -> aries_ioctl::Result<Option<aries_ioctl::FastInfo>> {
                self.inner.fast_info()
            }
            fn telemetry(&self) -> aries_ioctl::Result<aries_ioctl::HardwareTelemetry> {
                self.inner.telemetry()
            }
            fn alloc_ddr(&self, s: u64, a: u8, f: Option<u64>) -> aries_ioctl::Result<u64> {
                self.inner.alloc_ddr(s, a, f)
            }
            fn free_ddr(&self, p: u64) -> aries_ioctl::Result<()> {
                self.inner.free_ddr(p)
            }
            fn dma_write(&self, a: u64, d: &[u8]) -> aries_ioctl::Result<()> {
                self.inner.dma_write(a, d)
            }
            fn dma_read(&self, a: u64, d: &mut [u8]) -> aries_ioctl::Result<()> {
                self.inner.dma_read(a, d)
            }
            fn dma_pin(&self, p: u64, s: u64, dir: DmaDirection) -> aries_ioctl::Result<()> {
                let n = self.pin_attempt.fetch_add(1, Ordering::SeqCst) + 1;
                if self.fail_pin_on_attempt.load(Ordering::SeqCst) == n {
                    return Err(aries_ioctl::IoctlError::InvalidArgument(
                        "injected pin failure on chunk 3".into(),
                    ));
                }
                self.inner.dma_pin(p, s, dir)?;
                let is_out = matches!(dir, DmaDirection::FromDevice);
                self.active_pins.lock().unwrap().insert((p, is_out), s);
                Ok(())
            }
            fn dma_unpin(&self, p: u64, s: u64, dir: DmaDirection) -> aries_ioctl::Result<()> {
                if self.fail_unpin.load(Ordering::SeqCst) {
                    return Err(aries_ioctl::IoctlError::InvalidArgument(
                        "injected rollback unpin failure".into(),
                    ));
                }
                let is_out = matches!(dir, DmaDirection::FromDevice);
                let prev = self.active_pins.lock().unwrap().remove(&(p, is_out));
                assert_eq!(prev, Some(s));
                self.inner.dma_unpin(p, s, dir)
            }
            fn lock_cores(
                &self,
                r: CoreSelection,
                m: LockCoreMode,
            ) -> aries_ioctl::Result<aries_ioctl::CoreLockGrant> {
                self.inner.lock_cores(r, m)
            }
            fn unlock_cores(&self, s: CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.unlock_cores(s)
            }
            fn post_infer(&self, s: CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.post_infer(s)
            }
            fn post_infer_cq(&self, s: CoreSelection, c: u32) -> aries_ioctl::Result<()> {
                self.inner.post_infer_cq(s, c)
            }
            fn wait_done(&self, s: CoreSelection, t: u64) -> aries_ioctl::Result<()> {
                self.inner.wait_done(s, t)
            }
            fn process_snapshots(&self) -> aries_ioctl::Result<Vec<aries_ioctl::ProcessInfo>> {
                self.inner.process_snapshots()
            }
        }

        let mock = Arc::new(MockDevice::new());
        let fault = Arc::new(UnpinFaultDevice {
            inner: mock,
            active_pins: Mutex::new(BTreeMap::new()),
            pin_attempt: AtomicUsize::new(0),
            fail_pin_on_attempt: AtomicUsize::new(0),
            fail_unpin: AtomicBool::new(false),
        });
        let dev: Arc<dyn AriesDevice> = fault.clone();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 4096, 524_288, false, true).unwrap();
        // This test exercises the 64 KiB polled-chunk pins (`ARIES_IO_PIN_PARTS=0`).
        io.pin_parts = None;

        let base_pins = fault.active_pins.lock().unwrap().len();
        let base_attempts = fault.pin_attempt.load(Ordering::SeqCst);
        // Fail chunk 3 of a 512 KiB (8-chunk) registration AND fail both rollback unpins.
        fault
            .fail_pin_on_attempt
            .store(base_attempts + 3, Ordering::SeqCst);
        fault.fail_unpin.store(true, Ordering::SeqCst);

        let err = io.in_buf_for_len(524_288).err().expect("must fail closed");
        assert!(err.to_string().contains("rollback cleanup failed"));
        assert!(io.ensure_usable().is_err(), "arena must be poisoned");
        assert_eq!(io.quarantined_pins.len(), 1);
        assert_eq!(io.quarantined_pins[0].pinned_chunk_count(), 2);
        assert_eq!(io.exact_pin_bytes, 524_288);
        assert_eq!(
            fault.active_pins.lock().unwrap().len(),
            base_pins + 2,
            "the 2 uncleaned registrations must remain tracked and backed"
        );
        // Shutdown while unpin still fails reports error and keeps quarantine intact.
        assert!(io.shutdown().is_err());
        assert_eq!(io.quarantined_pins.len(), 1);

        // Once unpin succeeds, explicit shutdown cleanly releases all registrations including the 2 quarantined chunks.
        fault.fail_unpin.store(false, Ordering::SeqCst);
        io.shutdown()
            .expect("shutdown succeeds once unpin recovers");
        assert!(io.quarantined_pins.is_empty());
        assert_eq!(io.exact_pin_bytes, 0);
        assert!(fault.active_pins.lock().unwrap().is_empty());
        drop(io);

        // Page-rounded accounting test: 16 pairs of (1 MiB + 4096i + 64, 1 MiB - 4096i - 128)
        // must never let page-rounded coverage exceed 32 MiB.
        let mock2 = Arc::new(MockDevice::new());
        let dev2: Arc<dyn AriesDevice> = mock2;
        let mut alloc2 = BankAllocator::new(4);
        let mut io2 =
            SharedIoArena::new(&dev2, &mut alloc2, 2 * 1024 * 1024, 524_288, false, true).unwrap();
        for i in 1..=16usize {
            let a = (1024 * 1024) + 4096 * i + 64;
            let b = (1024 * 1024) - 4096 * i - 128;
            let _ = io2.in_buf_for_len(a).unwrap();
            let _ = io2.in_buf_for_len(b).unwrap();
        }
        let page_covered: usize = io2
            .in_exact_pins
            .keys()
            .chain(io2.out_exact_pins.keys())
            .map(|&k| align_up_4k(k).unwrap())
            .sum();
        assert!(
            page_covered <= MAX_EXACT_PIN_TOTAL_BYTES,
            "page-rounded pin coverage {page_covered} exceeded 32 MiB cap"
        );
        io2.shutdown().unwrap();
    }

    #[test]
    fn bar4_errors_zero_submit_count_and_dma_timeouts_fail_closed_and_poison_arena() {
        use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

        #[derive(Clone, Copy)]
        enum Bar4Mode {
            ReturnFalse,
            ReturnErr,
        }

        struct DispatchFaultDevice {
            inner: Arc<MockDevice>,
            bar4_batch_mode: std::sync::Mutex<Bar4Mode>,
            bar4_single_mode: std::sync::Mutex<Bar4Mode>,
            submit_return: AtomicU32,
            fail_dma_write: AtomicBool,
            fail_dma_read: AtomicBool,
            dma_reads: AtomicUsize,
            submits: AtomicUsize,
        }

        impl DispatchFaultDevice {
            fn new(inner: Arc<MockDevice>) -> Self {
                Self {
                    inner,
                    bar4_batch_mode: std::sync::Mutex::new(Bar4Mode::ReturnFalse),
                    bar4_single_mode: std::sync::Mutex::new(Bar4Mode::ReturnFalse),
                    submit_return: AtomicU32::new(1),
                    fail_dma_write: AtomicBool::new(false),
                    fail_dma_read: AtomicBool::new(false),
                    dma_reads: AtomicUsize::new(0),
                    submits: AtomicUsize::new(0),
                }
            }
        }

        impl AriesDevice for DispatchFaultDevice {
            fn backend_name(&self) -> &'static str {
                "dispatch-fault-mock"
            }
            fn driver_info(&self) -> aries_ioctl::Result<aries_ioctl::DriverInfo> {
                self.inner.driver_info()
            }
            fn fast_info(&self) -> aries_ioctl::Result<Option<aries_ioctl::FastInfo>> {
                self.inner.fast_info()
            }
            fn telemetry(&self) -> aries_ioctl::Result<aries_ioctl::HardwareTelemetry> {
                self.inner.telemetry()
            }
            fn alloc_ddr(&self, s: u64, a: u8, f: Option<u64>) -> aries_ioctl::Result<u64> {
                self.inner.alloc_ddr(s, a, f)
            }
            fn free_ddr(&self, p: u64) -> aries_ioctl::Result<()> {
                self.inner.free_ddr(p)
            }
            fn dma_write(&self, a: u64, d: &[u8]) -> aries_ioctl::Result<()> {
                if self.fail_dma_write.load(Ordering::SeqCst) {
                    return Err(aries_ioctl::IoctlError::Timeout { timeout_ms: 50 });
                }
                self.inner.dma_write(a, d)
            }
            fn dma_read(&self, a: u64, d: &mut [u8]) -> aries_ioctl::Result<()> {
                self.dma_reads.fetch_add(1, Ordering::SeqCst);
                if self.fail_dma_read.load(Ordering::SeqCst) {
                    return Err(aries_ioctl::IoctlError::Timeout { timeout_ms: 50 });
                }
                self.inner.dma_read(a, d)
            }
            fn dma_write_fast(&self, a: u64, d: &[u8], t: u32) -> aries_ioctl::Result<()> {
                if self.fail_dma_write.load(Ordering::SeqCst) {
                    return Err(aries_ioctl::IoctlError::Timeout { timeout_ms: 50 });
                }
                self.inner.dma_write_fast(a, d, t)
            }
            fn dma_read_fast(&self, a: u64, d: &mut [u8], t: u32) -> aries_ioctl::Result<()> {
                self.dma_reads.fetch_add(1, Ordering::SeqCst);
                if self.fail_dma_read.load(Ordering::SeqCst) {
                    return Err(aries_ioctl::IoctlError::Timeout { timeout_ms: 50 });
                }
                self.inner.dma_read_fast(a, d, t)
            }
            fn lock_cores(
                &self,
                r: CoreSelection,
                m: LockCoreMode,
            ) -> aries_ioctl::Result<aries_ioctl::CoreLockGrant> {
                self.inner.lock_cores(r, m)
            }
            fn unlock_cores(&self, s: CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.unlock_cores(s)
            }
            fn post_infer(&self, s: CoreSelection) -> aries_ioctl::Result<()> {
                self.inner.post_infer(s)
            }
            fn post_infer_cq(&self, s: CoreSelection, c: u32) -> aries_ioctl::Result<()> {
                self.inner.post_infer_cq(s, c)
            }
            fn wait_done(&self, s: CoreSelection, t: u64) -> aries_ioctl::Result<()> {
                self.inner.wait_done(s, t)
            }
            fn submit_batch(&self, ops: &[CqBatchOp]) -> aries_ioctl::Result<u32> {
                self.submits.fetch_add(1, Ordering::SeqCst);
                let _ = self.inner.submit_batch(ops)?;
                Ok(self.submit_return.load(Ordering::SeqCst))
            }
            fn process_snapshots(&self) -> aries_ioctl::Result<Vec<aries_ioctl::ProcessInfo>> {
                self.inner.process_snapshots()
            }
            fn bar4_write_cached(&self, _p: u64, _d: &[u8]) -> aries_ioctl::Result<bool> {
                match *self.bar4_single_mode.lock().unwrap() {
                    Bar4Mode::ReturnFalse => Ok(false),
                    Bar4Mode::ReturnErr => Err(aries_ioctl::IoctlError::InvalidArgument(
                        "injected BAR4 single fault".into(),
                    )),
                }
            }
            fn bar4_write_blocks_batch(&self, _w: &[(u64, &[u8])]) -> aries_ioctl::Result<bool> {
                match *self.bar4_batch_mode.lock().unwrap() {
                    Bar4Mode::ReturnFalse => Ok(false),
                    Bar4Mode::ReturnErr => Err(aries_ioctl::IoctlError::InvalidArgument(
                        "injected BAR4 batch fault".into(),
                    )),
                }
            }
        }

        let k = 64usize;
        let n = 512usize;
        let weights = vec![1u8; 8 * 4096];
        let mut params = vec![0u8; 8 * 512];
        for ob in 0..8 {
            params[ob * 512 + 192..ob * 512 + 256].fill(1);
            params[ob * 512 + 320..ob * 512 + 384].fill(1);
            params[ob * 512 + 496] = 7;
        }
        let scales = vec![0.02f32; n];
        let mxq = build_synthetic_dual_variant_global8_mxq(
            &weights,
            &params,
            &scales,
            4,
            "planar_tile_major",
            0x20000,
            false,
        );
        let archive = MxqArchive::parse(&mxq).unwrap();

        let make_env = || {
            let mock = Arc::new(MockDevice::new());
            let fdev = Arc::new(DispatchFaultDevice::new(mock));
            let dev: Arc<dyn AriesDevice> = fdev.clone();
            dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
                .unwrap();
            let mut alloc = BankAllocator::new(4);
            let io = SharedIoArena::new(&dev, &mut alloc, 4096, 8192, true, true).unwrap();
            let sg = load_subgraph_archive(
                "proj",
                &archive,
                false,
                true,
                false,
                &PackBackend::Mock,
                Some(&dev),
                &mut alloc,
                Some((io.in_phy, io.out_phy)),
                None,
                BankCap::Budget,
            )
            .unwrap();
            let proj = ShardedProj {
                shards: vec![sg],
                shared_io: true,
            };
            (fdev, dev, io, proj)
        };

        let x4 = vec![0.25f32; 4 * k];
        let mut out4 = vec![0.0f32; 4 * n];
        let mut ns = 0u64;

        // (a) BAR4 batch Err -> fail closed, 0 submits, arena poisoned.
        {
            let (fdev, dev, mut io, proj) = make_env();
            *fdev.bar4_batch_mode.lock().unwrap() = Bar4Mode::ReturnErr;
            let err = run_sharded_proj_batched::<false>(
                &proj,
                4,
                &x4,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut out4,
                &mut ns,
            )
            .unwrap_err();
            assert!(err.to_string().contains("BAR4 batched IMEM write failed"));
            assert_eq!(fdev.submits.load(Ordering::SeqCst), 0);
            assert!(io.ensure_usable().is_err());
        }

        // (b) BAR4 batch Ok(false) + BAR4 single Err -> fail closed, 0 submits, arena poisoned.
        {
            let (fdev, dev, mut io, proj) = make_env();
            *fdev.bar4_single_mode.lock().unwrap() = Bar4Mode::ReturnErr;
            let err = run_sharded_proj_batched::<false>(
                &proj,
                4,
                &x4,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut out4,
                &mut ns,
            )
            .unwrap_err();
            assert!(err.to_string().contains("BAR4 IMEM write"));
            assert_eq!(fdev.submits.load(Ordering::SeqCst), 0);
            assert!(io.ensure_usable().is_err());
        }

        // (c) submit_batch returns Ok(0) -> fail closed, 0 DDR reads, arena poisoned.
        {
            let (fdev, dev, mut io, proj) = make_env();
            fdev.submit_return.store(0, Ordering::SeqCst);
            let err = run_sharded_proj_batched::<false>(
                &proj,
                4,
                &x4,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut out4,
                &mut ns,
            )
            .unwrap_err();
            assert!(err.to_string().contains("returned 0, expected 1"));
            assert_eq!(fdev.dma_reads.load(Ordering::SeqCst), 0);
            assert!(io.ensure_usable().is_err());
        }

        // (d) Input DMA timeout poisons arena and blocks immediate retry.
        {
            let (fdev, dev, mut io, proj) = make_env();
            fdev.fail_dma_write.store(true, Ordering::SeqCst);
            let err1 = run_sharded_proj_batched::<false>(
                &proj,
                4,
                &x4,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut out4,
                &mut ns,
            )
            .unwrap_err();
            assert!(err1.to_string().contains("input DMA write failed"));
            fdev.fail_dma_write.store(false, Ordering::SeqCst);
            let err2 = run_sharded_proj_batched::<false>(
                &proj,
                4,
                &x4,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut out4,
                &mut ns,
            )
            .unwrap_err();
            assert!(err2.to_string().contains("poisoned"));
        }

        // (e) Output DMA timeout poisons arena and blocks immediate retry.
        {
            let (fdev, dev, mut io, proj) = make_env();
            fdev.fail_dma_read.store(true, Ordering::SeqCst);
            let err1 = run_sharded_proj_batched::<false>(
                &proj,
                4,
                &x4,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut out4,
                &mut ns,
            )
            .unwrap_err();
            assert!(err1.to_string().contains("output DMA read failed"));
            fdev.fail_dma_read.store(false, Ordering::SeqCst);
            let err2 = run_sharded_proj_batched::<false>(
                &proj,
                4,
                &x4,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut out4,
                &mut ns,
            )
            .unwrap_err();
            assert!(err2.to_string().contains("poisoned"));
        }
    }

    #[test]
    fn loader_rejects_mismatched_ivg_rows_empty_bootstraps_overlapping_ddr_and_over_cap_resident() {
        let weights = vec![1u8; 8 * 4096];
        let mut params = vec![0u8; 8 * 512];
        for ob in 0..8 {
            params[ob * 512 + 192..ob * 512 + 256].fill(1);
            params[ob * 512 + 320..ob * 512 + 384].fill(1);
            params[ob * 512 + 496] = 7;
        }
        let scales = vec![0.02f32; 512];
        let base_bytes = build_synthetic_dual_variant_global8_mxq(
            &weights,
            &params,
            &scales,
            4,
            "planar_tile_major",
            0x20000,
            false,
        );

        let load_mutated_cap =
            |mutate: &dyn Fn(&mut MxqArchive), bank_cap: BankCap| -> Result<ResidentSubgraph> {
                let mut archive = MxqArchive::parse(&base_bytes).unwrap();
                mutate(&mut archive);
                let mock = Arc::new(MockDevice::new());
                let dev: Arc<dyn AriesDevice> = mock.clone();
                let mut alloc = BankAllocator::new(4);
                let res = load_subgraph_archive(
                    "mutated",
                    &archive,
                    false,
                    true,
                    false,
                    &PackBackend::Mock,
                    Some(&dev),
                    &mut alloc,
                    Some((ARIES_DRAM_BASE, ARIES_DRAM_BASE + 0x10000)),
                    None,
                    bank_cap,
                );
                if res.is_err() {
                    assert_eq!(
                        mock.active_ddr_allocations(),
                        0,
                        "failed pre-load validation must not leave DDR allocated"
                    );
                }
                res
            };
        let load_mutated =
            |mutate: &dyn Fn(&mut MxqArchive)| load_mutated_cap(mutate, BankCap::Budget);

        // 1. Mismatched @IVG row condition vs gemm_variants_v1 metadata (swapped rows=4 vs 8).
        let err_ivg = load_mutated(&|a| {
            a.bundles[0].variant_tables[0].variants[1].conditions[0].value = 8;
        })
        .err()
        .expect("mismatched @IVG row condition must fail");
        assert!(err_ivg.to_string().contains("rows=4"), "{err_ivg}");

        // 2. Zero-length IMEM bootstraps must fail before upload.
        let err_boot = load_mutated(&|a| {
            for b in &mut a.bundles[0].instruction_blobs {
                if b.variant_id == Some(1) && b.kind == BlobKind::ImemBootstrap {
                    b.data_len = 0;
                }
            }
        })
        .err()
        .expect("zero-length IMEM bootstrap must fail");
        assert!(
            err_boot.to_string().contains("invalid IMEM bootstrap"),
            "{err_boot}"
        );

        // 3. Duplicate IMEM bootstrap core_seq must fail instead of overwriting.
        let err_dup = load_mutated(&|a| {
            let extra = a.bundles[0]
                .instruction_blobs
                .iter()
                .find(|b| b.variant_id == Some(1) && b.kind == BlobKind::ImemBootstrap)
                .unwrap()
                .clone();
            a.bundles[0].instruction_blobs.push(extra);
        })
        .err()
        .expect("duplicate IMEM bootstrap must fail");
        assert!(
            err_dup.to_string().contains("duplicate IMEM bootstrap"),
            "{err_dup}"
        );

        // 4. Prefill instruction blob overlapping decode instruction blob DDR address must fail.
        let err_ov = load_mutated(&|a| {
            let dec_addr = a.bundles[0]
                .instruction_blobs
                .iter()
                .find(|b| b.variant_id == Some(0) && b.kind == BlobKind::Instruction)
                .unwrap()
                .locations[0]
                .npu_addr;
            let pre = a.bundles[0]
                .instruction_blobs
                .iter_mut()
                .find(|b| b.variant_id == Some(1) && b.kind == BlobKind::Instruction)
                .unwrap();
            pre.locations[0].npu_addr = dec_addr;
        })
        .err()
        .expect("overlapping resident DDR instruction blobs must fail");
        assert!(err_ov.to_string().contains("overlapping"), "{err_ov}");

        // 5. Relocation region smaller than variant transfer size must fail.
        let err_reloc = load_mutated(&|a| {
            let pre = a.bundles[0]
                .instruction_blobs
                .iter_mut()
                .find(|b| b.variant_id == Some(1) && b.kind == BlobKind::Instruction)
                .unwrap();
            if let Some(ref mut rg) = pre.inline_reloc {
                for r in &mut rg.regions {
                    if r.kind == 2 {
                        r.size = 64; // far smaller than 4 * 512 = 2048 B
                    }
                }
            }
        })
        .err()
        .expect("undersized relocation region must fail");
        assert!(err_reloc.to_string().contains("relocation"), "{err_reloc}");

        // 6. Resident allocation exceeding 56 MiB per bank (e.g. 224.5 MiB boundary) fails BEFORE alloc_ddr.
        let err_cap = load_mutated(&|a| {
            // Place the bank-0 params static blob at +56.5 MiB from bank-0 resident start.
            let params_blob = a.bundles[0]
                .static_blobs
                .iter_mut()
                .find(|b| b.kind == BlobKind::Descriptor)
                .unwrap();
            params_blob.locations[0].npu_addr =
                ARIES_DRAM_BASE + 0x20000 + (56 * 1024 * 1024) + 0x80000;
        })
        .err()
        .expect("resident span over 56 MiB/bank must fail before alloc_ddr");
        assert!(err_cap.to_string().contains("per-bank cap"), "{err_cap}");
        assert!(
            err_cap.to_string().contains(LEGACY_BANK_SPAN_ENV),
            "{err_cap}"
        );

        // 6b. The same over-budget span loads under the pre-budget cap, which still bounds it.
        let over_budget = |a: &mut MxqArchive| {
            let params_blob = a.bundles[0]
                .static_blobs
                .iter_mut()
                .find(|b| b.kind == BlobKind::Descriptor)
                .unwrap();
            params_blob.locations[0].npu_addr =
                ARIES_DRAM_BASE + 0x20000 + (56 * 1024 * 1024) + 0x80000;
        };
        load_mutated_cap(&over_budget, BankCap::Legacy("test"))
            .expect("a pre-budget pack loads a span over 56 MiB/bank");
        let err_legacy = load_mutated_cap(
            &|a: &mut MxqArchive| {
                let params_blob = a.bundles[0]
                    .static_blobs
                    .iter_mut()
                    .find(|b| b.kind == BlobKind::Descriptor)
                    .unwrap();
                params_blob.locations[0].npu_addr =
                    ARIES_DRAM_BASE + 0x20000 + LEGACY_BANK_RESIDENT_BYTES + 0x80000;
            },
            BankCap::Legacy("test"),
        )
        .err()
        .expect("a span over the legacy cap still fails");
        assert!(
            err_legacy.to_string().contains("per-bank cap"),
            "{err_legacy}"
        );
        assert!(
            !err_legacy.to_string().contains(LEGACY_BANK_SPAN_ENV),
            "{err_legacy}"
        );

        // 7. Swapping @INB variant IDs (0 <-> 1) while leaving @IVG and gemm_variants_v1 intact
        // must fail executable row-geometry binding before alloc_ddr.
        let err_swap = load_mutated(&|a| {
            for b in &mut a.bundles[0].instruction_blobs {
                b.variant_id = match b.variant_id {
                    Some(0) => Some(1),
                    Some(1) => Some(0),
                    other => other,
                };
            }
        })
        .err()
        .expect("swapped @INB variant IDs must fail row-geometry check");
        let err_swap_msg = err_swap.to_string();
        assert!(
            err_swap_msg.contains("strided extent")
                || err_swap_msg.contains("exceeds window")
                || err_swap_msg.contains("MAC_EXEC M="),
            "expected row-geometry mismatch (input DMA window or MAC_EXEC M), got: {err_swap_msg}"
        );

        // 8. Removing one local instruction blob from a Global8 variant must fail.
        let err_missing = load_mutated(&|a| {
            let pos = a.bundles[0]
                .instruction_blobs
                .iter()
                .position(|b| b.variant_id == Some(1) && b.kind == BlobKind::Instruction)
                .unwrap();
            a.bundles[0].instruction_blobs.remove(pos);
        })
        .err()
        .expect("missing local instruction blob must fail");
        assert!(
            err_missing
                .to_string()
                .contains("requires 10 instruction blobs"),
            "{err_missing}"
        );

        // 9. Shifting a bootstrap IMEM address by +1 byte must fail exact base check.
        let err_shift = load_mutated(&|a| {
            let boot = a.bundles[0]
                .instruction_blobs
                .iter_mut()
                .find(|b| b.variant_id == Some(1) && b.kind == BlobKind::ImemBootstrap)
                .unwrap();
            boot.locations[0].npu_addr += 1;
        })
        .err()
        .expect("1-byte shifted bootstrap IMEM address must fail");
        assert!(
            err_shift
                .to_string()
                .contains("unrecognized IMEM bootstrap"),
            "{err_shift}"
        );

        // 10. Truncated 4-byte checksummed bootstrap must fail minimum bootstrap size check.
        let err_short = load_mutated(&|a| {
            let boot = a.bundles[0]
                .instruction_blobs
                .iter_mut()
                .find(|b| b.variant_id == Some(1) && b.kind == BlobKind::ImemBootstrap)
                .unwrap();
            boot.data_len = 4;
        })
        .err()
        .expect("4-byte bootstrap must fail");
        assert!(
            err_short.to_string().contains("invalid IMEM bootstrap"),
            "{err_short}"
        );

        // Helper for mutating raw instruction bytes inside a checksummed @INB blob and reparsing.
        let load_mutated_blob =
            |mutate: &dyn Fn(&mut Vec<u8>, &MxqArchive)| -> Result<ResidentSubgraph> {
                let mut raw = base_bytes.clone();
                let parsed_base = MxqArchive::parse(&base_bytes).unwrap();
                mutate(&mut raw, &parsed_base);
                let archive = MxqArchive::parse(&raw).unwrap();
                let mock = Arc::new(MockDevice::new());
                let dev: Arc<dyn AriesDevice> = mock.clone();
                let mut alloc = BankAllocator::new(4);
                let res = load_subgraph_archive(
                    "mutated_blob",
                    &archive,
                    false,
                    true,
                    false,
                    &PackBackend::Mock,
                    Some(&dev),
                    &mut alloc,
                    Some((ARIES_DRAM_BASE, ARIES_DRAM_BASE + 0x10000)),
                    None,
                    BankCap::Budget,
                );
                if res.is_err() {
                    assert_eq!(
                        mock.active_ddr_allocations(),
                        0,
                        "failed DMA stride/coverage check must not allocate DDR"
                    );
                }
                res
            };
        let patch_blob_word =
            |raw: &mut [u8], blob: &aries_mxq::BlobDesc, word_idx: usize, hi: u32, lo: u32| {
                let off = blob.data_offset + word_idx * 8;
                raw[off..off + 4].copy_from_slice(&lo.to_le_bytes());
                raw[off + 4..off + 8].copy_from_slice(&hi.to_le_bytes());
                let csum = aries_mxq::mxq_byte_sum(
                    &raw[blob.data_offset..blob.data_offset + blob.data_len],
                );
                let csum_off = blob.data_offset + blob.data_len;
                raw[csum_off..csum_off + 4].copy_from_slice(&csum.to_le_bytes());
            };
        let find_v1_locals = |a: &MxqArchive| -> Vec<aries_mxq::BlobDesc> {
            a.bundles[0]
                .instruction_blobs
                .iter()
                .filter(|b| {
                    b.variant_id == Some(1) && b.kind == BlobKind::Instruction && b.data_len == 4096
                })
                .cloned()
                .collect()
        };

        // 11. Inflated u=0 DMA_LOAD src_stride (point src_stride_reg to r21=4096): chunk_len*lines
        // stays 256 B, but strided extent reaches 3*4096+64 = 12,352 B > 256 B input window!
        let err_in_stride = load_mutated_blob(&|raw, a| {
            let locals = find_v1_locals(a);
            assert_eq!(locals.len(), 8);
            // Word 13 is the u=0 DMA_2D instruction (after 8 warm + 5 MOVIs).
            let off = locals[0].data_offset + 13 * 8;
            let lo = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            let mut hi = u32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap());
            hi = (hi & !(0x3f << 9)) | (21u32 << 9);
            patch_blob_word(raw, &locals[0], 13, hi, lo);
        })
        .err()
        .expect("inflated u=0 src_stride must fail pre-load validation");
        assert!(
            err_in_stride.to_string().contains("strided extent"),
            "{err_in_stride}"
        );

        // 12. Inflated u=5 DMA_STORE dst_stride (point dst_stride_reg to r21=4096): chunk_len*lines
        // stays 256 B, but strided extent exceeds the 2,048 B output window!
        let err_out_stride = load_mutated_blob(&|raw, a| {
            let locals = find_v1_locals(a);
            // Word 18 is the u=5 DMA_2D instruction (13=in_dma, 14=mac, 15..17=out MOVIs, 18=out_dma).
            let off = locals[7].data_offset + 18 * 8;
            let mut lo = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
            let hi = u32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap());
            lo = (lo & !(0x3f << 17)) | (21u32 << 17);
            patch_blob_word(raw, &locals[7], 18, hi, lo);
        })
        .err()
        .expect("inflated u=5 dst_stride must fail pre-load validation");
        assert!(
            err_out_stride.to_string().contains("strided extent"),
            "{err_out_stride}"
        );

        // 13. Overlapping output DMA_STORE across cores: copy core 0's MOVI r41 (word 15) into
        // core 1 so total stored bytes across all 8 cores STILL equals 2,048 B, while core 0's
        // region is written twice and core 1's region is uncovered!
        let err_overlap = load_mutated_blob(&|raw, a| {
            let locals = find_v1_locals(a);
            let off0 = locals[0].data_offset + 15 * 8;
            let lo0 = u32::from_le_bytes(raw[off0..off0 + 4].try_into().unwrap());
            let hi0 = u32::from_le_bytes(raw[off0 + 4..off0 + 8].try_into().unwrap());
            patch_blob_word(raw, &locals[1], 15, hi0, lo0);
        })
        .err()
        .expect("overlapping output stores across cores must fail pre-load validation");
        assert!(
            err_overlap.to_string().contains("DMA_STORE overlap"),
            "{err_overlap}"
        );
    }

    #[test]
    fn cpu_sim_o8_negative_half_ties_match_live_silicon_and_vm() {
        // Exact G2 review reproducer: W8/A8/O8, accumulators [-1, -3, 1, 3] with scale 2 ->
        // silicon round-half-up gives quantized [0, -1, 1, 2] and dequantized [0.0, -2.0, 2.0, 4.0].
        let q: Vec<i8> = [-1i128, -3, 1, 3]
            .into_iter()
            .map(|n| rounded_i8(n, 2))
            .collect();
        assert_eq!(q, vec![0, -1, 1, 2]);
        let deq: Vec<f32> = q.iter().map(|&v| f32::from(v) * 2.0).collect();
        assert_eq!(deq, vec![0.0f32, -2.0, 2.0, 4.0]);

        // Also check full requant_fixed path with mult=1, effective shift=1 (divisor=2).
        let p = PostMacParam {
            bias_i24: 0,
            mult_pos: 1,
            mult_neg: 1,
            shift_lo: 0,
            shift_hi: 0,
            base_shift_hw: (ARIES_POST_MAC_SHIFT_OFFSET - 15) as u8, // 16 + (-15) = 1 -> d=2
        };
        let got: Vec<i8> = [-1i64, -3, 1, 3]
            .into_iter()
            .map(|acc| requant_fixed(acc, p))
            .collect();
        assert_eq!(got, vec![0, -1, 1, 2]);
    }

    #[test]
    fn gemma4_build_multimodal_prompt_ids_both_base_and_it_single_bos() {
        const HIDDEN: usize = 64;
        const INTER: usize = 64;
        const VOCAB: usize = 64;
        const HEAD_DIM: usize = 32;

        let build_gemma4_tok = |base_template: bool| -> Vec<u8> {
            let mut vocab = serde_json::Map::new();
            vocab.insert("<bos>".into(), json!(2));
            vocab.insert("<|turn>".into(), json!(105));
            vocab.insert("<turn|>".into(), json!(106));
            vocab.insert("\n".into(), json!(107));
            vocab.insert("<|channel>".into(), json!(108));
            vocab.insert("<channel|>".into(), json!(109));
            vocab.insert("user".into(), json!(2364));
            vocab.insert("model".into(), json!(4368));
            vocab.insert("thought".into(), json!(2500));
            vocab.insert("\u{2581}".into(), json!(236_743));
            vocab.insert("a".into(), json!(236_746));
            for b in 0..=255u32 {
                vocab.insert(format!("<0x{b:02X}>"), json!(10_000 + b));
            }
            for ch in ["u", "s", "e", "r", "m", "o", "d", "l", "t", "h", "g"] {
                vocab
                    .entry(ch.to_string())
                    .or_insert_with(|| json!(20_000 + ch.as_bytes()[0] as u32));
            }
            vocab.insert("us".into(), json!(21_000));
            vocab.insert("use".into(), json!(21_001));
            vocab.insert("mo".into(), json!(21_002));
            vocab.insert("mod".into(), json!(21_003));
            vocab.insert("mode".into(), json!(21_004));
            vocab.insert("th".into(), json!(21_005));
            vocab.insert("tho".into(), json!(21_006));
            vocab.insert("thou".into(), json!(21_007));
            vocab.insert("thoug".into(), json!(21_008));
            vocab.insert("though".into(), json!(21_009));

            let post_processor = if base_template {
                json!({
                    "type": "TemplateProcessing",
                    "single": [
                        {"SpecialToken": {"id": "<bos>", "type_id": 0}},
                        {"Sequence": {"id": "A", "type_id": 0}}
                    ],
                    "special_tokens": {
                        "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]}
                    }
                })
            } else {
                json!({
                    "type": "TemplateProcessing",
                    "single": [{"Sequence": {"id": "A", "type_id": 0}}],
                    "special_tokens": {}
                })
            };
            serde_json::to_vec(&json!({
                "model": {
                    "type": "BPE",
                    "byte_fallback": true,
                    "vocab": vocab,
                    "merges": [
                        ["u", "s"], ["us", "e"], ["use", "r"],
                        ["m", "o"], ["mo", "d"], ["mod", "e"], ["mode", "l"],
                        ["t", "h"], ["th", "o"], ["tho", "u"], ["thou", "g"], ["thoug", "h"], ["though", "t"]
                    ]
                },
                "added_tokens": [
                    {"id": 2, "content": "<bos>", "normalized": false, "special": true},
                    {"id": 105, "content": "<|turn>", "normalized": false, "special": true},
                    {"id": 106, "content": "<turn|>", "normalized": false, "special": true},
                    {"id": 108, "content": "<|channel>", "normalized": false, "special": true},
                    {"id": 109, "content": "<channel|>", "normalized": false, "special": true}
                ],
                "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
                "pre_tokenizer": {"type": "Split", "pattern": {"String": " "}, "behavior": "MergedWithPrevious", "invert": false},
                "post_processor": post_processor,
                "decoder": {"type": "Sequence", "decoders": [
                    {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"}
                ]}
            }))
            .unwrap()
        };

        let load_runner = |base_template: bool, bos_token_id: Option<u32>| -> Gemma4PackRunner {
            let mut config = json!({
                "model_name": "synthetic-gemma4-mm-tok",
                "hidden_size": HIDDEN,
                "intermediate_size": INTER,
                "vocab_size": VOCAB,
                "num_hidden_layers": 1,
                "use_double_wide_mlp": false,
                "layer_types": ["sliding_attention"],
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_global_key_value_heads": 1,
                "head_dim": HEAD_DIM,
                "global_head_dim": HEAD_DIM,
                "num_kv_shared_layers": 0,
                "sliding_window": 4,
                "sliding_rope_theta": 10_000.0,
                "full_rope_theta": 1_000_000.0,
                "full_partial_rotary_factor": 0.25,
                "rms_norm_eps": 1e-6,
                "final_logit_softcapping": 30.0,
                "eos_token_ids": [1, 106]
            });
            if let Some(bos) = bos_token_id {
                config["bos_token_id"] = json!(bos);
            }
            let norm = |name: &str, dim: usize| {
                SynthEntry::tensor(name, vec![dim as u64], &vec![1.0; dim])
            };
            let entries = vec![
                SynthEntry::raw_tensor(
                    "embed_tokens",
                    HostTensorDtype::Q8,
                    vec![VOCAB as u64, HIDDEN as u64],
                    vec![1u8; VOCAB * HIDDEN],
                ),
                SynthEntry::tensor(
                    "embed_tokens_scales",
                    vec![VOCAB as u64],
                    &vec![0.01; VOCAB],
                ),
                norm("final_norm", HIDDEN),
                gemma4_test_projection("lm_head", HIDDEN, VOCAB),
                norm("layer_00_input_layernorm", HIDDEN),
                norm("layer_00_q_norm", HEAD_DIM),
                norm("layer_00_k_norm", HEAD_DIM),
                gemma4_test_projection("layer_00_qkv_proj", HIDDEN, 2 * HEAD_DIM + 2 * HEAD_DIM),
                gemma4_test_projection("layer_00_o_proj", 2 * HEAD_DIM, HIDDEN),
                norm("layer_00_post_attention_layernorm", HIDDEN),
                norm("layer_00_pre_feedforward_layernorm", HIDDEN),
                gemma4_test_projection("layer_00_gate_up_proj", HIDDEN, 2 * INTER),
                gemma4_test_projection("layer_00_down_proj", INTER, HIDDEN),
                norm("layer_00_post_feedforward_layernorm", HIDDEN),
                SynthEntry::tensor("layer_00_layer_scalar", vec![1], &[1.0]),
                SynthEntry::tokenizer(build_gemma4_tok(base_template)),
            ];
            let pack = write_synthetic_pack(ArchFamily::Gemma4, config, 0, &entries);
            Gemma4PackRunner::load(
                &pack.0,
                PackLlmOptions {
                    backend: PackBackend::CpuSim,
                    max_seq_len: 16,
                    ..PackLlmOptions::default()
                },
            )
            .unwrap()
        };

        let base_runner = load_runner(true, Some(2));
        let it_runner = load_runner(false, Some(2));

        // 1. Ordinary multimodal prompt with 1 image token + 1 audio token (without & with thought stub).
        let base_mm = base_runner
            .build_multimodal_prompt_ids("a", 1, 1, Some(false))
            .unwrap();
        let it_mm = it_runner
            .build_multimodal_prompt_ids("a", 1, 1, Some(false))
            .unwrap();
        let expected_mm = vec![
            2, 105, 2364, 107, 255_999, 258_880, 258_882, 256_000, 258_881, 258_883, 236_746, 106,
            107, 105, 4368, 107,
        ];
        assert_eq!(base_mm, expected_mm);
        assert_eq!(it_mm, expected_mm);

        let base_mm_thought = base_runner
            .build_multimodal_prompt_ids("a", 1, 1, Some(true))
            .unwrap();
        let it_mm_thought = it_runner
            .build_multimodal_prompt_ids("a", 1, 1, Some(true))
            .unwrap();
        let mut expected_mm_thought = expected_mm.clone();
        expected_mm_thought.extend_from_slice(&[108, 2500, 107, 109]);
        assert_eq!(base_mm_thought, expected_mm_thought);
        assert_eq!(it_mm_thought, expected_mm_thought);

        // 2. Literal `<bos>` and ` <bos>` in user text must NOT emit a second BOS token in either profile.
        for (prompt, n_img, n_aud) in [
            ("<bos>a", 1, 1),
            (" <bos>a", 1, 1),
            ("<bos>a", 0, 0),
            (" <bos>a", 0, 0),
        ] {
            let b_ids = base_runner
                .build_multimodal_prompt_ids(prompt, n_img, n_aud, Some(false))
                .unwrap();
            let i_ids = it_runner
                .build_multimodal_prompt_ids(prompt, n_img, n_aud, Some(false))
                .unwrap();
            assert_eq!(b_ids, i_ids, "base and -it must match for {prompt:?}");
            assert_eq!(b_ids[0], 2, "BOS token must sit at index 0 for {prompt:?}");
            assert!(
                !b_ids[1..].contains(&2),
                "assembled Gemma 4 prompt must not contain a second BOS token for {prompt:?}: {b_ids:?}"
            );
        }

        // 3. Text-only chat wrapper through PackLlmRunner enforces the same single-prefix invariant.
        let wrapped_base = PackLlmRunner::Gemma4(Box::new(base_runner));
        let wrapped_it = PackLlmRunner::Gemma4(Box::new(it_runner));
        let chat_base = wrapped_base
            .encode_chat_prompt_with_date("<bos>a", Some(false), None)
            .unwrap();
        let chat_it = wrapped_it
            .encode_chat_prompt_with_date("<bos>a", Some(false), None)
            .unwrap();
        assert_eq!(chat_base, chat_it);
        assert_eq!(chat_base[0], 2);
        assert!(!chat_base[1..].contains(&2));

        // 4. Mismatched pack bos_token_id vs tokenizer `<bos>` must fail closed.
        let bad_bos_runner = load_runner(true, Some(999));
        assert!(
            bad_bos_runner
                .build_multimodal_prompt_ids("a", 0, 0, Some(false))
                .is_err()
        );
    }

    /// W6 fixture written by the compiler (`aries-open-compiler`, `mxcc-sim` test
    /// `write_runtime_cpu_sim_fixture`): a Single A16/O16 W6 GEMM with `K = 256`, `N = 128` and an
    /// M=4 prefill variant, the f32 inputs, the planar M=4 input bytes and the `AriesVm` O16 codes.
    const W6_FIXTURE_MXQ: &[u8] = include_bytes!("../tests/fixtures/w6_k256_n128.mxq");
    const W6_FIXTURE_IO: &[u8] = include_bytes!("../tests/fixtures/w6_k256_n128.io");

    struct W6Fixture {
        k: usize,
        n: usize,
        rows: usize,
        m: usize,
        x_dec: Vec<f32>,
        codes_dec: Vec<i32>,
        x_pre: Vec<f32>,
        planar: Vec<u8>,
        codes_pre: Vec<i32>,
    }

    fn w6_fixture() -> W6Fixture {
        let io = W6_FIXTURE_IO;
        assert_eq!(&io[..4], b"W6FX");
        let u =
            |i: usize| u32::from_le_bytes(io[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize;
        let (k, n, rows, m) = (u(0), u(1), u(2), u(3));
        let mut off = 20usize;
        let mut take = |len: usize| {
            let s = &io[off..off + len];
            off += len;
            s
        };
        let f32s = |b: &[u8]| -> Vec<f32> {
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        };
        let i32s = |b: &[u8]| -> Vec<i32> {
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect()
        };
        let x_dec = f32s(take(rows * k * 4));
        let codes_dec = i32s(take(rows * n * 4));
        let x_pre = f32s(take(m * k * 4));
        let planar = take(m * 2 * k * 2).to_vec();
        let codes_pre = i32s(take(m * n * 4));
        assert_eq!(off, io.len());
        W6Fixture {
            k,
            n,
            rows,
            m,
            x_dec,
            codes_dec,
            x_pre,
            planar,
            codes_pre,
        }
    }

    fn load_w6_fixture(allow_w6: bool) -> Result<ResidentSubgraph> {
        let archive = MxqArchive::parse(W6_FIXTURE_MXQ)?;
        let mut alloc = BankAllocator::new(4);
        load_subgraph_archive(
            "w6",
            &archive,
            true,
            true,
            allow_w6,
            &PackBackend::CpuSim,
            None,
            &mut alloc,
            None,
            None,
            BankCap::Budget,
        )
    }

    fn decode_a16_tiles(raw: &[u8], channels: usize) -> Vec<i32> {
        (0..channels)
            .map(|i| {
                decode_a16_s8s8_lane(
                    raw[i / 64 * 128 + i % 64] as i8,
                    raw[i / 64 * 128 + 64 + i % 64] as i8,
                )
            })
            .collect()
    }

    #[test]
    fn w6_metadata_is_required_and_marks_the_subgraph() {
        let archive = MxqArchive::parse(W6_FIXTURE_MXQ).unwrap();
        assert_eq!(
            archive.graph.w6_planes,
            Some(aries_mxq::W6PlanesMeta {
                k: 256,
                factor: 4,
                a16_code_max: 8159
            })
        );
        let err = load_w6_fixture(false)
            .err()
            .expect("needs the feature")
            .to_string();
        assert!(err.contains(FEATURE_W6_PLANES_V1), "{err}");
        let sg = load_w6_fixture(true).unwrap();
        assert!(sg.w6 && sg.in_is_16 && sg.out_is_16);
        assert_eq!((sg.k, sg.n, sg.in_bytes), (256, 128, 1024));
        assert_eq!(sg.in_scale, 1.0 / 8159.0);
        let var = sg.variant_for_rows(4).expect("prefill variant");
        assert_eq!((var.in_row_bytes, var.in_bytes), (1024, 4096));
        // The guard norm covers the W4-plane partial sums and the composite codes.
        let weg = collect_weight_bytes_for_mode(&archive, sg.exec_mode).unwrap();
        let (h, l) = unpack_aries_w6_planes(&weg, 128, 256).unwrap();
        assert_eq!(sg.max_w_l2, w6_guard_row_l2(&h, &l, 128, 256));
        assert!(h.iter().all(|v| (-8..=7).contains(v)) && l.iter().all(|v| (-2..=1).contains(v)));
        // A plain W6-sized blob is never taken for W6 without the record.
        assert!(max_weight_row_l2_from_archive(&archive, sg.exec_mode, 128, 256, false).is_err());
        assert!(CpuSimLinear::from_archive(&archive, sg.exec_mode, 128, 256, true, false).is_err());
    }

    #[test]
    fn w6_cpu_sim_matches_aries_vm_bit_exact() {
        let fx = w6_fixture();
        let sg = load_w6_fixture(true).unwrap();
        let sim = sg.cpu_sim.as_ref().unwrap();
        let ones = vec![1.0f32; fx.n];
        let mut xq = vec![0i32; 2 * fx.k];
        let mut dst = vec![0.0f32; fx.n];
        for (x, codes) in [(&fx.x_dec, &fx.codes_dec), (&fx.x_pre, &fx.codes_pre)] {
            for (r, row) in x.chunks_exact(fx.k).enumerate() {
                quantize_input_dynamic_a16_w6_i32(row, sg.max_w_l2, &mut xq);
                sim.run_a16_into(&xq, &ones, 1.0, &mut dst);
                let want: Vec<f32> = codes[r * fx.n..(r + 1) * fx.n]
                    .iter()
                    .map(|&c| c as f32)
                    .collect();
                assert_eq!(dst, want, "row {r}");
            }
        }
        // The projection-level CPU simulator dequantizes the same codes.
        let proj = ShardedProj {
            shards: vec![load_w6_fixture(true).unwrap()],
            shared_io: false,
        };
        let mut out = vec![0.0f32; fx.rows * fx.n];
        let mut npu_ns = 0u64;
        run_sharded_proj_batched::<false>(
            &proj,
            fx.rows,
            &fx.x_dec,
            &PackBackend::CpuSim,
            None,
            None,
            1000,
            &mut out,
            &mut npu_ns,
        )
        .unwrap();
        for r in 0..fx.rows {
            let row = &fx.x_dec[r * fx.k..(r + 1) * fx.k];
            let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let inv_ratio = (amax / 8159.0) / sg.in_scale;
            for o in 0..fx.n {
                let want = (fx.codes_dec[r * fx.n + o] as f32) * (sg.out_scales[o] * inv_ratio);
                assert_eq!(
                    out[r * fx.n + o].to_bits(),
                    want.to_bits(),
                    "row {r} ch {o}"
                );
            }
        }
    }

    #[test]
    fn w6_m1_probe_poison_and_mock_hook_read_both_planes() {
        let fx = w6_fixture();
        let mut sh = load_w6_fixture(true).unwrap();
        sh.in_ddr_addr = ARIES_DRAM_BASE;
        sh.out_ddr_addr = ARIES_DRAM_BASE + 0x10_0000;
        let row = &fx.x_dec[..fx.k];
        let want = &fx.codes_dec[..fx.n];
        // Stage the row as the decode wave does: `4q` then `q`, A16 code limit 8159.
        let mut staged = vec![0u8; sh.in_bytes];
        let inv_ratio = quantize_input_dynamic_a16_w6(row, sh.in_scale, sh.max_w_l2, &mut staged);
        let reference: Vec<f32> = want
            .iter()
            .zip(&sh.out_scales)
            .map(|(&c, &s)| c as f32 * (s * inv_ratio))
            .collect();
        // The poison write recovers every code at the W6 staging scale and complements it.
        let dev = MockDevice::new();
        let mut capture = m1_probe::M1Capture {
            reference: reference.clone(),
            ..Default::default()
        };
        capture
            .poison(&dev, &DdrKeepSwitch::new(), &sh, row)
            .unwrap();
        let mut poison = vec![0; sh.out_bytes];
        dev.dma_read(sh.out_ddr_addr, &mut poison).unwrap();
        let complement: Vec<u8> = poison.iter().map(|b| !b).collect();
        assert_eq!(decode_a16_tiles(&complement, fx.n), want);
        // The mock hook simulates both staged planes, and the probe check accepts its bytes.
        let cpu = ShardedProj {
            shards: vec![load_w6_fixture(true).unwrap()],
            shared_io: false,
        };
        let proj = ShardedProj {
            shards: vec![sh],
            shared_io: false,
        };
        let sh = &proj.shards[0];
        let mut mem = aries_ioctl::MockMemorySpace::default();
        mem.write(sh.in_ddr_addr, &staged);
        proj.m1_mock_hook(cpu)(&CoreSelection::from_bitmask(0x21), None, &mut mem);
        let mut raw = vec![0; sh.out_bytes];
        mem.read(sh.out_ddr_addr, &mut raw);
        assert_eq!(decode_a16_tiles(&raw, fx.n), want);
        let mut got = vec![0.0; fx.n];
        sh.dequant_m1(&raw, inv_ratio, &mut got);
        assert_eq!(got, reference);
        capture.check(sh, 0, inv_ratio, &raw, &got).unwrap();
    }

    #[test]
    fn w6_partial_tiles_preserve_padding_and_guard_bytes() {
        for k in [1, 63, 64, 65, 129, 1024] {
            let x: Vec<_> = (0..k).map(|i| (i as f32 - 45.5) * 0.25).collect();
            let padded = x.len().next_multiple_of(64);
            let mut buf = vec![0xab; padded * 4 + 16];
            let scale = quantize_input_dynamic_a16_w6(&x, 1.0, 0.0, &mut buf);
            let peak = x.iter().fold(0.0f32, |p, v| p.max(v.abs()));
            assert_eq!(scale.to_bits(), (peak / 8159.0).to_bits());
            let mut expected = vec![0; padded * 2];
            for (i, v) in x.iter().enumerate() {
                let q = (v * (1.0 / scale)).round().clamp(-8159.0, 8159.0) as i32;
                expected[i] = 4 * q;
                expected[padded + i] = q;
            }
            assert_eq!(decode_a16_tiles(&buf[..padded * 4], padded * 2), expected);
            assert_eq!(&buf[padded * 4..], &[0xab; 16]);
        }
    }

    #[test]
    fn w6_input_prep_writes_both_planes_for_decode_and_prefill() {
        let fx = w6_fixture();
        let sg = load_w6_fixture(true).unwrap();
        // M=1: 2K A16 channels, `4q` then `q`, with the A16 code limit 8159.
        for row in fx.x_dec.chunks_exact(fx.k) {
            let mut dst = vec![0xa5u8; sg.in_bytes];
            let ratio = quantize_input_dynamic_a16_w6(row, sg.in_scale, sg.max_w_l2, &mut dst);
            let mut xq = vec![0i32; 2 * fx.k];
            let dyn_in = quantize_input_dynamic_a16_w6_i32(row, sg.max_w_l2, &mut xq);
            assert_eq!(ratio, dyn_in / sg.in_scale.max(1e-12));
            assert_eq!(decode_a16_tiles(&dst, 2 * fx.k), xq);
            let (h4, q) = xq.split_at(fx.k);
            assert!(q.iter().all(|v| v.abs() <= 8159));
            assert_eq!(q.iter().map(|v| v.abs()).max(), Some(8159));
            assert!(h4.iter().zip(q).all(|(&a, &b)| a == 4 * b));
        }
        // Prefill: the staged planar bytes are exactly what the compiler fed AriesVm.
        let var = sg.variant_for_rows(fx.m).unwrap();
        let mut dst = vec![0u8; var.in_bytes];
        let mut scratch = Vec::new();
        let ratios = stage_batched_rows_into(
            &sg,
            var,
            fx.m,
            &fx.x_pre,
            sg.max_w_l2,
            &mut dst,
            &mut scratch,
        );
        assert_eq!(dst, fx.planar);
        assert_eq!(ratios.len(), fx.m);
        // The i30 guard binds when the weight norm is large: ||q||_2 * norm <= guard.
        let heavy = 1.0e6f32;
        let mut xq = vec![0i32; 2 * fx.k];
        let dyn_in = quantize_input_dynamic_a16_w6_i32(&fx.x_dec[..fx.k], heavy, &mut xq);
        let l2: f64 = fx.x_dec[..fx.k]
            .iter()
            .map(|&v| f64::from(v / dyn_in).powi(2))
            .sum();
        assert!(l2.sqrt() as f32 * heavy <= ARIES_ACC_I30_GUARD_MAX * 1.001);
        assert!(xq[fx.k..].iter().all(|v| v.abs() < 8159));
    }

    #[test]
    fn w6_planar_layout_matches_the_per_plane_chunk_list() {
        // K = 3072: each plane has a 32-tile and a 16-tile chunk, so the compiler's chunks are
        // [32, 16 | 32, 16] while the runtime repacks in super_lim = 32 steps. Both are even, so
        // the parity-major layout (all even tiles ascending, then all odd) is the same.
        let (m, kp) = (4usize, 96usize);
        let row_major: Vec<u8> = (0..m * kp * 128).map(|i| (i * 7 + i / 128) as u8).collect();
        let mut got = vec![0u8; row_major.len()];
        pack_batched_planar_tile_major_into(&row_major, m, kp, true, 32, &mut got);
        let mut want = Vec::with_capacity(row_major.len());
        for parity in 0..2 {
            let mut s = 0usize;
            for c in [32usize, 16, 32, 16] {
                for j in 0..c / 2 {
                    let kt = s + parity + 2 * j;
                    for half in [0usize, 64] {
                        for r in 0..m {
                            let o = (r * kp + kt) * 128 + half;
                            want.extend_from_slice(&row_major[o..o + 64]);
                        }
                    }
                }
                s += c;
            }
        }
        assert_eq!(got, want);
    }

    #[test]
    fn w6_pack_feature_and_layer_record_are_cross_checked_on_mock() {
        use crate::schema::{LayerQuantMeta, QuantMethodTag, QuantScheme, W6PlanesMeta, XyloQuant};
        let fx = w6_fixture();
        let layer = |bits: u8, w6: bool| XyloQuant {
            scheme: QuantScheme::MixedBit,
            default_weight_bits: 8,
            default_act_bits: 16,
            default_group_size: 0,
            layers: vec![LayerQuantMeta {
                name: "layer_00_o_proj".into(),
                weight_bits: bits,
                act_bits: 16,
                group_size: 0,
                method: QuantMethodTag::Gptq,
                scales: Vec::new(),
                zero_points: Vec::new(),
                smooth_scales: Vec::new(),
                outlier_channels: Vec::new(),
                w6_planes: w6.then_some(W6PlanesMeta {
                    k: 256,
                    factor: 4,
                    a16_code_max: 8159,
                }),
            }],
        };
        let entries = [("layer_00_o_proj.mxq", W6_FIXTURE_MXQ.to_vec())];
        let all = [
            FEATURE_A16_S8S8_V1,
            FEATURE_BATCHED_GEMM_V1,
            FEATURE_W6_PLANES_V1,
        ];
        let load = |reader: &MxqPackArchive| {
            let mut alloc = BankAllocator::new(4);
            load_sharded_proj(
                reader,
                "layer_00_o_proj",
                &PackBackend::CpuSim,
                None,
                &mut alloc,
                None,
                false,
            )
        };
        let good = build_synthetic_mxqpack_with(&entries, &all, Some(layer(6, true)));
        assert!(load(&good).is_ok());
        assert!(good.read_mxq_subgraph("layer_00_o_proj.mxq").is_ok());
        let no_feature = build_synthetic_mxqpack_with(
            &entries,
            &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
            None,
        );
        assert!(
            load(&no_feature)
                .err()
                .unwrap()
                .to_string()
                .contains(FEATURE_W6_PLANES_V1)
        );
        assert!(no_feature.read_mxq_subgraph("layer_00_o_proj.mxq").is_err());
        let wrong_layer = build_synthetic_mxqpack_with(&entries, &all, Some(layer(8, false)));
        assert!(load(&wrong_layer).err().unwrap().to_string().contains("W6"));
        let half_record = build_synthetic_mxqpack_with(&entries, &all, Some(layer(6, false)));
        assert!(load(&half_record).is_err());

        // Mock device: the staged inputs and the dequantized outputs follow the compiler layout.
        let mock = Arc::new(MockDevice::new());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 4096, 4096, false, true).unwrap();
        let proj = load_sharded_proj(
            &good,
            "layer_00_o_proj",
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();
        let sg = load_w6_fixture(true).unwrap();
        let (in_addr, out_addr) = (proj.shards[0].in_ddr_addr, proj.shards[0].out_ddr_addr);
        // Decode: check the 2K-channel input, answer with the VM codes of that row.
        for r in 0..fx.rows {
            let row = fx.x_dec[r * fx.k..(r + 1) * fx.k].to_vec();
            let mut xq = vec![0i32; 2 * fx.k];
            quantize_input_dynamic_a16_w6_i32(&row, sg.max_w_l2, &mut xq);
            let codes = fx.codes_dec[r * fx.n..(r + 1) * fx.n].to_vec();
            mock.set_compute_hook(Arc::new(move |_sel, _cq, mem| {
                let mut input = vec![0u8; 1024];
                mem.read(in_addr, &mut input);
                assert_eq!(decode_a16_tiles(&input, 512), xq, "staged W6 input");
                let mut output = vec![0u8; 256];
                for (o, &c) in codes.iter().enumerate() {
                    let (hi, lo) = encode_a16_s8s8_lane(c);
                    output[o / 64 * 128 + o % 64] = hi as u8;
                    output[o / 64 * 128 + 64 + o % 64] = lo as u8;
                }
                mem.write(out_addr, &output);
            }));
            let mut out = vec![0.0f32; fx.n];
            let mut npu_ns = 0u64;
            run_sharded_proj::<false>(
                &proj,
                &row,
                &PackBackend::Mock,
                Some(&dev),
                Some(&mut io),
                1000,
                &mut out,
                &mut npu_ns,
            )
            .unwrap();
            let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let inv_ratio = (amax / 8159.0) / sg.in_scale;
            for o in 0..fx.n {
                let want = (fx.codes_dec[r * fx.n + o] as f32) * (sg.out_scales[o] * inv_ratio);
                assert_eq!(out[o].to_bits(), want.to_bits(), "decode row {r} ch {o}");
            }
        }
        // Prefill M=4: the planar input equals the compiler's bytes; outputs are the VM codes.
        let planar = fx.planar.clone();
        let codes_pre = fx.codes_pre.clone();
        let (m, n) = (fx.m, fx.n);
        mock.set_compute_hook(Arc::new(move |_sel, _cq, mem| {
            let mut input = vec![0u8; planar.len()];
            mem.read(in_addr, &mut input);
            assert_eq!(input, planar, "staged W6 prefill input");
            // PlanarPerOcTile: [oc_tile][HI: M x 64][LO: M x 64].
            let mut output = vec![0u8; m * n * 2];
            for r in 0..m {
                for o in 0..n {
                    let (hi, lo) = encode_a16_s8s8_lane(codes_pre[r * n + o]);
                    let base = o / 64 * (m * 128);
                    output[base + r * 64 + o % 64] = hi as u8;
                    output[base + m * 64 + r * 64 + o % 64] = lo as u8;
                }
            }
            mem.write(out_addr, &output);
        }));
        let mut out = vec![0.0f32; fx.m * fx.n];
        let mut npu_ns = 0u64;
        run_sharded_proj_batched::<false>(
            &proj,
            fx.m,
            &fx.x_pre,
            &PackBackend::Mock,
            Some(&dev),
            Some(&mut io),
            1000,
            &mut out,
            &mut npu_ns,
        )
        .unwrap();
        for r in 0..fx.m {
            let row = &fx.x_pre[r * fx.k..(r + 1) * fx.k];
            let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let inv_ratio = (amax / 8159.0) / sg.in_scale;
            for o in 0..fx.n {
                let want = (fx.codes_pre[r * fx.n + o] as f32) * (sg.out_scales[o] * inv_ratio);
                assert_eq!(
                    out[r * fx.n + o].to_bits(),
                    want.to_bits(),
                    "prefill row {r} ch {o}"
                );
            }
        }
    }
}

#[cfg(test)]
mod legacy_bank_span_tests {
    use super::*;
    use crate::archive::{HEAD_FINGERPRINT_BYTES, MxqPackHeader, MxqPackManifest, TOC_ENTRY_SIZE};
    use sha2::{Digest, Sha256};

    /// Checks every published pack's first MiB against the embedded list. Run with
    /// `ARIES_PUBLISHED_HEADS=<dir> cargo test -p aries-ext -- --ignored published_pack_heads`, where
    /// `<dir>/fingerprints.tsv` holds `head_sha256 repo path lfs_sha256 bytes` per published pack and
    /// `<dir>/<repo_path with '/' as '_'>.head` holds its first MiB (an HTTP range read of the file).
    #[test]
    #[ignore = "needs the published pack heads"]
    fn published_pack_heads() {
        let dir = std::path::PathBuf::from(
            std::env::var("ARIES_PUBLISHED_HEADS").expect("set ARIES_PUBLISHED_HEADS"),
        );
        let tsv = std::fs::read_to_string(dir.join("fingerprints.tsv")).unwrap();
        let (mut legacy, mut budget) = (0, 0);
        for line in tsv.lines().filter(|l| !l.trim().is_empty()) {
            let f: Vec<&str> = line.split('\t').collect();
            let (head_hex, repo, path) = (f[0], f[1], f[2]);
            let name = format!("{repo}/{path}");
            let bytes =
                std::fs::read(dir.join(format!("{}.head", name.replace('/', "_")))).unwrap();
            assert_eq!(bytes.len(), HEAD_FINGERPRINT_BYTES, "{name}: short head");
            let fp: [u8; 32] = Sha256::digest(&bytes).into();
            assert_eq!(hex32(&fp), head_hex, "{name}: head sha256");
            let header = MxqPackHeader::parse(&bytes).unwrap();
            let manifest_end = header.manifest_offset + header.manifest_size;
            let toc_end = header.toc_offset + u64::from(header.toc_count) * TOC_ENTRY_SIZE as u64;
            assert!(
                header.payload_offset <= HEAD_FINGERPRINT_BYTES as u64
                    && manifest_end <= HEAD_FINGERPRINT_BYTES as u64
                    && toc_end <= HEAD_FINGERPRINT_BYTES as u64,
                "{name}: header, TOC and manifest must lie inside the fingerprint"
            );
            let manifest: MxqPackManifest = serde_json::from_slice(
                &bytes[header.manifest_offset as usize..manifest_end as usize],
            )
            .unwrap();
            // A 4-core or s8 pack keeps each subgraph in one bank, so an entry over the budget
            // means a resident span over it. Global8 subgraphs spread over four banks.
            let over_budget = !path.contains("global8")
                && manifest
                    .entries
                    .iter()
                    .any(|e| e.name.ends_with(".mxq") && e.raw_len > MAX_BANK_RESIDENT_BYTES);
            match bank_cap_for(&fp, false) {
                BankCap::Legacy(listed) => {
                    assert_eq!(listed, name);
                    assert!(over_budget, "{name}: listed but within the budget");
                    legacy += 1;
                }
                BankCap::Budget => {
                    assert!(!over_budget, "{name}: over the budget but not listed");
                    if !path.contains("global8") {
                        let largest = manifest
                            .entries
                            .iter()
                            .filter(|e| e.name.ends_with(".mxq"))
                            .map(|e| e.raw_len)
                            .max()
                            .unwrap_or(0);
                        eprintln!("{name}: largest single-bank subgraph {largest} B");
                    }
                    budget += 1;
                }
            }
        }
        assert_eq!(legacy, LEGACY_BANK_SPAN_PACKS.len());
        eprintln!("published packs: {legacy} legacy, {budget} on the budget");
    }

    fn unhex(h: &str) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (i, b) in out.iter_mut().enumerate() {
            *b = u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap();
        }
        out
    }

    #[test]
    fn listed_packs_get_the_legacy_cap_and_others_the_budget() {
        assert_eq!(bank_cap_for(&[0u8; 32], false), BankCap::Budget);
        assert_eq!(
            bank_cap_for(&[0u8; 32], true),
            BankCap::Legacy(LEGACY_BANK_SPAN_ENV)
        );
        let mut seen = std::collections::BTreeSet::new();
        for (head, name) in LEGACY_BANK_SPAN_PACKS {
            assert_eq!(head.len(), 64, "{name}");
            assert!(
                head.bytes()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
                "{name}"
            );
            assert!(seen.insert(*head), "duplicate fingerprint for {name}");
            assert_eq!(bank_cap_for(&unhex(head), false), BankCap::Legacy(name));
        }
        assert_eq!(BankCap::Budget.per_bank(), 56 * 1024 * 1024);
        assert!(BankCap::Legacy("x").per_bank() > MAX_BANK_RESIDENT_BYTES);
    }
}
