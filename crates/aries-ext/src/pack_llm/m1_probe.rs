// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Synchronous observations of the decode loop, and the probe's output poison write. No
//! submits live here.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use aries_ioctl::{AriesDevice, MockComputeHook};
use aries_mxq::{ARIES_DRAM_BASE, BlobKind, CoreMode};
use aries_rt::DdrKeepSwitch;

use super::{
    ARIES_A16_MAX, ARIES_A16_MIN, ARIES_TILE_OC, ArenaDispatchTrace, BANK_STRIDE, DispatchPhase,
    DispatchTrace, ResidentSubgraph, ShardedProj, SharedIoArena, TraceContext,
    core_seq_to_imem_addr, decode_a16_s8s8_lane, encode_a16_s8s8_lane, quantize_input_dynamic,
    quantize_input_dynamic_a16_i32, quantize_w6_codes,
};
use crate::error::{ExtRuntimeError, Result};
use crate::pack_probe::{
    ProbeDdrRegion, ProbeDispatch, ProbeImem, ProbeShardPlacement, probe_output_dma,
};

fn ddr(addr: u64, bytes: usize) -> ProbeDdrRegion {
    ProbeDdrRegion {
        addr,
        bank: (addr - ARIES_DRAM_BASE) / BANK_STRIDE,
        bytes,
    }
}

#[derive(Default)]
pub(super) struct ProbeUploads {
    weights: Vec<ProbeDdrRegion>,
    params: Vec<ProbeDdrRegion>,
}

impl ProbeUploads {
    pub(super) fn record(&mut self, kind: BlobKind, addr: u64, bytes: usize) {
        match kind {
            BlobKind::Weights => self.weights.push(ddr(addr, bytes)),
            BlobKind::Descriptor => self.params.push(ddr(addr, bytes)),
            _ => (),
        }
    }

    pub(super) fn placement(self, sh: &ResidentSubgraph) -> ProbeShardPlacement {
        ProbeShardPlacement {
            name: sh.name.clone(),
            input: ddr(sh.in_ddr_addr, sh.in_bytes),
            output: ddr(sh.out_ddr_addr, sh.out_bytes),
            weights: self.weights,
            params: self.params,
            imem: sh
                .imem_boots
                .iter()
                .map(|(seq, boot)| ProbeImem {
                    core_seq: *seq,
                    addr: core_seq_to_imem_addr(*seq).expect("global core IMEM"),
                    bytes: boot.len(),
                    sha256: crate::hex_encode(&crate::sha256_bytes(boot)),
                })
                .collect(),
        }
    }
}

/// Byte offsets and values of one logical output. O16 stores signed high and low
/// lanes in separate halves of each 64-channel tile.
fn code_bytes(i: usize, q: i32, o16: bool) -> impl Iterator<Item = (usize, u8)> {
    let bytes = if o16 {
        let (hi, lo) = encode_a16_s8s8_lane(q);
        let at = i + (i / ARIES_TILE_OC) * ARIES_TILE_OC;
        [Some((at, hi as u8)), Some((at + ARIES_TILE_OC, lo as u8))]
    } else {
        [Some((i, q as u8)), None]
    };
    bytes.into_iter().flatten()
}

#[derive(Default)]
pub(crate) struct M1Capture {
    pub(crate) dispatches: Vec<ProbeDispatch>,
    pub(crate) placement: Vec<ProbeShardPlacement>,
    pub(crate) reference: Vec<f32>,
    pub(crate) poison_bytes: usize,
    pub(crate) checked: usize,
    pub(crate) raw_mismatches: usize,
    /// The first shard that failed its check: its raw readback, the same bytes with the
    /// expected codes written in, and both dequantized rows (for `--dump-failed`).
    pub(crate) failed: Option<M1Failure>,
}

pub(crate) struct M1Failure {
    pub(crate) shard: String,
    pub(crate) raw: Vec<u8>,
    pub(crate) expected_raw: Vec<u8>,
    pub(crate) got: Vec<f32>,
    pub(crate) want: Vec<f32>,
}

impl SharedIoArena {
    /// Install before loading the projections, so the loader retains the selected @IVG names.
    pub(crate) fn trace_m1_probes(&mut self) -> Arc<Mutex<M1Capture>> {
        let capture = Arc::new(Mutex::new(M1Capture::default()));
        self.trace = Some(ArenaDispatchTrace {
            sink: Arc::new(DispatchTrace::probe(capture.clone())),
            context: TraceContext {
                phase: DispatchPhase::Decode,
                token: 0,
            },
        });
        capture
    }

    /// Stop recording: later one-row dispatches run untraced again.
    pub(crate) fn untrace_m1_probes(&mut self) {
        self.trace = None;
    }

    /// The switch that keeps this arena's DDR allocated after an uncertain transfer.
    pub(crate) fn keep_switch(&self) -> DdrKeepSwitch {
        self.keep.clone()
    }
}

/// Recover the unique integer code for a reference value, including cached v3 references.
fn reference_code(sh: &ResidentSubgraph, i: usize, want: f32, inv_ratio: f32) -> Result<i32> {
    let scale = if sh.out_scales.len() >= sh.n {
        sh.out_scales[i]
    } else {
        sh.out_scales[0]
    } * inv_ratio;
    let q = (want / scale).round();
    let valid = if sh.out_is_16 {
        (ARIES_A16_MIN as f32..=ARIES_A16_MAX as f32).contains(&q)
    } else {
        (-128.0..=127.0).contains(&q)
    };
    if !scale.is_normal() || !valid || (q * scale).to_bits() != want.to_bits() {
        return Err(ExtRuntimeError::Validation(format!(
            "{}: col {i}: reference {want} with factor {scale} fixes no single raw code",
            sh.name
        )));
    }
    Ok(q as i32)
}

impl M1Capture {
    fn expected(&self, sh: &ResidentSubgraph, offset: usize) -> Result<&[f32]> {
        self.reference
            .get(offset..offset + sh.n)
            .filter(|_| self.checked == offset)
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!("{}: invalid probe output range", sh.name))
            })
    }

    /// One Global8 shard per wave. An empty destination computes the staging scale
    /// without packing or transferring the input. Only tile padding keeps the fixed fill.
    pub(super) fn poison(
        &mut self,
        dev: &dyn AriesDevice,
        keep: &DdrKeepSwitch,
        sh: &ResidentSubgraph,
        input: &[f32],
    ) -> Result<()> {
        let inv_ratio = if sh.w6 {
            // W6 planes stage `[4q ; q]` with the A16 code limit 8159.
            quantize_w6_codes(&input[..sh.k], sh.max_w_l2, &mut []) / sh.in_scale.max(1e-12)
        } else if sh.in_is_16 {
            quantize_input_dynamic_a16_i32(&input[..sh.k], sh.max_w_l2, &mut [])
                / sh.in_scale.max(1e-12)
        } else {
            quantize_input_dynamic(input, sh.in_scale, &mut [])
        };
        let mut fill = vec![0xA5; sh.out_bytes];
        for (i, &want) in self.expected(sh, self.checked)?.iter().enumerate() {
            let q = reference_code(sh, i, want, inv_ratio)?;
            for (offset, byte) in code_bytes(i, q, sh.out_is_16) {
                fill[offset] = !byte;
            }
        }
        probe_output_dma(keep, || Ok(dev.dma_write(sh.out_ddr_addr, &fill)?))
            .map_err(|e| ExtRuntimeError::Validation(format!("{}: poison write: {e}", sh.name)))?;
        self.poison_bytes += fill.len();
        Ok(())
    }

    /// Validate against the actual staging scale. Commit both counts only after the
    /// entire shard validates, so an error cannot count bytes outside the checked prefix.
    pub(super) fn check(
        &mut self,
        sh: &ResidentSubgraph,
        offset: usize,
        inv_ratio: f32,
        raw: &[u8],
        output: &[f32],
    ) -> Result<()> {
        let expected = self.expected(sh, offset)?;
        let mut differs = false;
        let mut raw_mismatches = 0;
        for (i, (&want, &got)) in expected.iter().zip(output).enumerate() {
            let q = reference_code(sh, i, want, inv_ratio)?;
            raw_mismatches += code_bytes(i, q, sh.out_is_16)
                .filter(|&(offset, byte)| raw[offset] != byte)
                .count();
            differs |= want.to_bits() != got.to_bits();
        }
        if (differs || raw_mismatches != 0) && self.failed.is_none() {
            let want = self.reference[offset..offset + sh.n].to_vec();
            let mut expected_raw = raw.to_vec();
            for (i, &w) in want.iter().enumerate() {
                let q = reference_code(sh, i, w, inv_ratio)?;
                for (at, byte) in code_bytes(i, q, sh.out_is_16) {
                    expected_raw[at] = byte;
                }
            }
            self.failed = Some(M1Failure {
                shard: sh.name.clone(),
                raw: raw.to_vec(),
                expected_raw,
                got: output[..sh.n.min(output.len())].to_vec(),
                want,
            });
        }
        self.checked += sh.n;
        self.raw_mismatches += raw_mismatches;
        if differs || self.raw_mismatches != 0 {
            return Err(ExtRuntimeError::Validation(format!(
                "{}: output differs from CpuSim ({} raw bytes)",
                sh.name, self.raw_mismatches
            )));
        }
        Ok(())
    }
}

impl ShardedProj {
    /// Keep the probe restricted to paths with a production dispatch comparison. A
    /// `compile-linears` bundle (`linears`) may also hold Global4 projections, which
    /// `mxcc` emits for four to seven output tiles.
    pub(crate) fn validate_m1_probe(&self, vision: bool, linears: bool) -> Result<()> {
        for sh in &self.shards {
            let version = sh.mxq_header.format_version;
            if sh.decode_exec_mode != sh.exec_mode {
                return Err(ExtRuntimeError::Validation(format!(
                    "--m1-stages: untested hybrid {:?} decode variant on {:?} MXQv{version} carrier for {}",
                    sh.decode_exec_mode, sh.exec_mode, sh.name
                )));
            }
            let tested = (sh.exec_mode == CoreMode::Global8
                || (linears && sh.exec_mode == CoreMode::Global4))
                && if vision {
                    version == 7 && !sh.in_is_16 && !sh.out_is_16
                } else {
                    version == 8 && sh.in_is_16 == sh.out_is_16
                };
            if !tested {
                return Err(ExtRuntimeError::Validation(format!(
                    "--m1-stages: untested {} mode {:?} MXQv{version} A{}O{} for {} ({} shards). Supported: Global8 MXQv8 A8O8/A16O16 text or Global8 MXQv7 A8O8 Gemma 4 vision",
                    if vision { "vision" } else { "text" },
                    sh.exec_mode,
                    if sh.in_is_16 { 16 } else { 8 },
                    if sh.out_is_16 { 16 } else { 8 },
                    sh.name,
                    self.shards.len()
                )));
            }
        }
        Ok(())
    }

    /// MockDevice invokes this at submit. Read the bytes staged by the real wave, run the
    /// simulator with unit scales to get integer codes, and populate mock DDR. The hook
    /// never sees the reference floats. The ordinary DMA and dequantization follow. A W6
    /// shard's staged input holds both planes (`2k` A16 channels), which its simulator reads.
    pub(crate) fn m1_mock_hook(&self, cpu: ShardedProj) -> MockComputeHook {
        let addresses: Vec<_> = self
            .shards
            .iter()
            .map(|s| (s.in_ddr_addr, s.out_ddr_addr))
            .collect();
        let next = AtomicUsize::new(0);
        Arc::new(move |sel, cq, mem| {
            let wave = next.fetch_add(1, Ordering::Relaxed) % addresses.len();
            let (input, output) = addresses[wave];
            let sh = &cpu.shards[wave];
            let mask = if sh.exec_mode == CoreMode::Global4 {
                0x01
            } else {
                0x21
            };
            assert_eq!(sel.to_bitmask(), mask, "{:?} controller mask", sh.exec_mode);
            assert_eq!(cq, None, "one-row dispatch does not use a CQ");
            let sim = sh.cpu_sim.as_ref().expect("CpuSim projection");
            let mut bytes = vec![0; sh.in_bytes];
            mem.read(input, &mut bytes);
            let mut codes = vec![0.0; sh.n];
            if sh.in_is_16 {
                let x: Vec<_> = bytes
                    .as_chunks::<128>()
                    .0
                    .iter()
                    .flat_map(|tile| {
                        (0..64).map(|i| decode_a16_s8s8_lane(tile[i] as i8, tile[64 + i] as i8))
                    })
                    .take(if sh.w6 { 2 * sh.k } else { sh.k })
                    .collect();
                sim.run_a16_into(&x, &[], 1.0, &mut codes);
            } else {
                let x: Vec<_> = bytes.into_iter().map(|b| b as i8).collect();
                sim.run_i8_into(&x, &[], 1.0, &mut codes);
            }
            let mut raw = vec![0; sh.out_bytes];
            for (i, &code) in codes.iter().enumerate() {
                for (offset, byte) in code_bytes(i, code as i32, sh.out_is_16) {
                    raw[offset] = byte;
                }
            }
            mem.write(output, &raw);
        })
    }
}

#[cfg(test)]
impl ShardedProj {
    /// Output address and raw bytes of the one-row dispatch that decodes to `want`.
    pub(crate) fn m1_expected_raw_for_test(&self, x: &[f32], want: &[f32]) -> (u64, Vec<u8>) {
        let sh = &self.shards[0];
        let inv_ratio = quantize_input_dynamic(x, sh.in_scale, &mut []);
        assert!(!sh.in_is_16 && !sh.w6);
        let mut raw = vec![0; sh.out_bytes];
        for (i, &w) in want.iter().enumerate() {
            for (at, byte) in code_bytes(i, reference_code(sh, i, w, inv_ratio).unwrap(), false) {
                raw[at] = byte;
            }
        }
        (sh.out_ddr_addr, raw)
    }
}
