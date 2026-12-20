// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Synchronous observations of the decode loop, and the probe's output poison write. No
//! submits live here.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use aries_ioctl::{AriesDevice, MockComputeHook};

use super::{
    ARIES_A16_MAX, ARIES_A16_MIN, ARIES_TILE_OC, ArenaDispatchTrace, DispatchPhase, DispatchTrace,
    ResidentSubgraph, ShardedProj, SharedIoArena, TraceContext, decode_a16_s8s8_lane,
    encode_a16_s8s8_lane,
};
use crate::error::{ExtRuntimeError, Result};
use crate::pack_probe::ProbeDispatch;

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
    pub(crate) reference: Vec<f32>,
    pub(crate) checked: usize,
    pub(crate) raw_mismatches: usize,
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
}

impl M1Capture {
    /// Check only the bytes consumed by decode, excluding tile padding. A normal scale and
    /// a round trip back to the reference bits make the O8/O16 code unambiguous.
    pub(super) fn check(
        &mut self,
        sh: &ResidentSubgraph,
        offset: usize,
        inv_ratio: f32,
        raw: &[u8],
        output: &[f32],
    ) -> Result<()> {
        let expected = self
            .reference
            .get(offset..offset + sh.n)
            .filter(|_| self.checked == offset)
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!("{}: invalid probe output range", sh.name))
            })?;
        let mut differs = false;
        for (i, (&want, &got)) in expected.iter().zip(output).enumerate() {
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
            self.raw_mismatches += code_bytes(i, q as i32, sh.out_is_16)
                .filter(|&(offset, byte)| raw[offset] != byte)
                .count();
            differs |= want.to_bits() != got.to_bits();
        }
        self.checked += sh.n;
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
    /// Write `byte` over every shard's output region with one host DMA per shard. The probe
    /// calls this before each repeat, so output bytes the card does not store keep the poison
    /// and fail the raw check. Returns the bytes written.
    pub(crate) fn poison_outputs(&self, dev: &dyn AriesDevice, byte: u8) -> Result<usize> {
        let mut total = 0;
        for sh in &self.shards {
            dev.dma_write(sh.out_ddr_addr, &vec![byte; sh.out_bytes])
                .map_err(|e| {
                    ExtRuntimeError::Validation(format!("{}: poison write: {e}", sh.name))
                })?;
            total += sh.out_bytes;
        }
        Ok(total)
    }

    /// MockDevice invokes this at submit. Read the bytes staged by the real wave, run the
    /// simulator with unit scales to get integer codes, and populate mock DDR. The hook
    /// never sees the reference floats. The ordinary DMA and dequantization follow.
    pub(crate) fn m1_mock_hook(&self, cpu: ShardedProj) -> MockComputeHook {
        let wave_size = self.wave_size();
        let addresses: Vec<_> = self
            .shards
            .iter()
            .map(|s| (s.in_ddr_addr, s.out_ddr_addr))
            .collect();
        let next = AtomicUsize::new(0);
        Arc::new(move |_, _, mem| {
            let wave = next.fetch_add(1, Ordering::Relaxed) % addresses.len().div_ceil(wave_size);
            let start = wave * wave_size;
            for (sh, &(input, output)) in cpu.shards[start..]
                .iter()
                .zip(&addresses[start..])
                .take(wave_size)
            {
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
                        .take(sh.k)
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
            }
        })
    }
}
