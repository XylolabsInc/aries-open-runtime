// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `pack-cores`: keep a chosen subset of the eight local cores busy with one projection's
//! programs, for a set time per step. It exists to read the card's power per busy core.
//!
//! The projection must be split into one local-core program per core. Every dispatch stages the
//! whole wave as `pack-llm` does (input, all eight IMEM images) and starts only the step's
//! cores, so each core always runs its own shard at the same addresses. Before the first dispatch
//! of a step the output region is filled with a marker. The outputs are compared after the first
//! dispatch, before the last one, and, with a fresh marker, after it: the started cores must have
//! written exactly CpuSim's row, and the others must have left the marker alone for the whole step.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aries_ioctl::{AriesDevice, CoreSelection, LockCoreMode, MockComputeHook, MockDevice};
use aries_rt::{AriesRuntime, DdrKeepSwitch};

use super::{
    ARIES_DRAM_BASE, BANK_STRIDE, BankAllocator, CoreMode, LOCAL_CORES, PackBackend,
    ResidentSubgraph, ShardedProj, SharedIoArena, check_lm_head_bank_spans, check_pack_relocs,
    load_sharded_proj, run_sharded_proj, text_arena_requirements, with_cpu_sim_device_order,
};
use crate::archive::MxqPackArchive;
use crate::error::{ExtRuntimeError, Result};
use crate::pack_llm::m1_probe::{MockShard, mock_run_shard};
use crate::pack_probe::probe_output_dma;

const MARKER: u8 = 0xA5;

/// One step: which shards of the wave run (empty = loaded idle), and for how long.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreStep {
    pub label: String,
    pub shards: Vec<usize>,
    pub duration: Duration,
}

impl CoreStep {
    /// `label|0,1,4|30` or `label||10` for idle. Seconds may be fractional.
    pub fn parse(line: &str) -> Result<Self> {
        let bad = || ExtRuntimeError::Validation(format!("bad step line {line:?}"));
        let mut parts = line.split('|');
        let (Some(label), Some(shards), Some(secs), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(bad());
        };
        let shards = shards
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<usize>().map_err(|_| bad()))
            .collect::<Result<Vec<_>>>()?;
        let unique: std::collections::BTreeSet<_> = shards.iter().collect();
        if label.is_empty()
            || unique.len() != shards.len()
            || shards.iter().any(|&s| s >= LOCAL_CORES.len())
        {
            return Err(bad());
        }
        let secs: f64 = secs.parse().map_err(|_| bad())?;
        if !(secs > 0.0 && secs <= 600.0) {
            return Err(bad());
        }
        Ok(Self {
            label: label.into(),
            shards,
            duration: Duration::from_secs_f64(secs),
        })
    }

    fn core_mask(&self) -> u32 {
        self.shards.iter().map(|&s| 1u32 << LOCAL_CORES[s]).sum()
    }
}

/// What one step did. Times are `CLOCK_MONOTONIC` seconds, the clock of Python's
/// `time.monotonic()` on Linux, so a sampler in another process can be matched to them.
#[derive(Debug, Clone)]
pub struct CoreStepRecord {
    pub index: usize,
    pub label: String,
    pub shards: Vec<usize>,
    pub cores: Vec<usize>,
    /// DDR bank of each started program's largest allocation, its weights.
    pub weight_banks: Vec<u64>,
    pub t_start: f64,
    pub t_end: f64,
    pub dispatches: u64,
    /// Submit to done, summed over the step's dispatches.
    pub npu_s: f64,
    /// Weight and instruction-stream bytes of the started programs, per dispatch.
    pub program_bytes: u64,
    /// Output comparisons that passed: three in every loaded step.
    pub checked: usize,
}

struct Session {
    dev: Arc<dyn AriesDevice>,
    io: SharedIoArena,
    keep: DdrKeepSwitch,
    proj: Option<ShardedProj>,
    timeout_ms: u32,
    finished: bool,
    /// Where each shard's row starts in the projection's output.
    offsets: Vec<usize>,
    last_ratios: [f32; LOCAL_CORES.len()],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Check {
    No,
    First,
    Last,
}

/// A started core's output must be CpuSim's row, any other one must still be the marker.
fn verify(
    sh: &ResidentSubgraph,
    raw: &[u8],
    started: bool,
    inv_ratio: f32,
    want: &[f32],
) -> Result<()> {
    if !started {
        return if raw.iter().all(|&b| b == MARKER) {
            Ok(())
        } else {
            Err(ExtRuntimeError::Validation(format!(
                "{}: a core that was not started wrote its output",
                sh.name
            )))
        };
    }
    let mut got = vec![0f32; sh.n];
    sh.dequant_m1(raw, inv_ratio, &mut got);
    let bad = got
        .iter()
        .zip(want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    if bad != 0 {
        return Err(ExtRuntimeError::Validation(format!(
            "{}: {bad} of {} outputs differ from CpuSim",
            sh.name, sh.n
        )));
    }
    Ok(())
}

impl Session {
    /// Confirm the cores idle, then free everything. When they cannot be confirmed, the DDR stays
    /// allocated until the device closes, as in `pack-llm`.
    fn finish(&mut self) -> Result<bool> {
        if self.finished {
            return Ok(true);
        }
        self.finished = true;
        let idle = self
            .io
            .confirm_idle(self.dev.as_ref(), self.timeout_ms.max(5_000));
        if !idle {
            return Ok(false);
        }
        let arena = self.io.shutdown();
        let freed = self.proj.as_mut().map_or(Ok(()), |p| p.try_free_ddr());
        let arena_ddr = self.io.try_free_ddr();
        let unlock = self
            .dev
            .unlock_cores(CoreSelection::all())
            .map_err(ExtRuntimeError::from);
        arena.and(freed).and(arena_ddr).and(unlock)?;
        Ok(true)
    }

    /// Stage the whole wave, start `mask`, wait, and with `check` compare the outputs.
    fn dispatch(
        &mut self,
        x: &[f32],
        reference: &[f32],
        shards: &[usize],
        mask: u32,
        npu_ns: &mut u64,
        check: Check,
    ) -> Result<()> {
        let proj = self.proj.as_ref().expect("loaded projection");
        let wave = &proj.shards[..];
        let dev = self.dev.clone();
        if check == Check::Last {
            // Still the first dispatch's marker where nothing may write, and the last result of the
            // dispatches in between everywhere else.
            for (idx, off) in self.offsets.iter().copied().enumerate() {
                let sh = &wave[idx];
                let mut raw = vec![0u8; sh.out_bytes];
                probe_output_dma(&self.keep, || Ok(dev.dma_read(sh.out_ddr_addr, &mut raw)?))?;
                let ratio = self.last_ratios[idx];
                verify(
                    sh,
                    &raw,
                    shards.contains(&idx),
                    ratio,
                    &reference[off..off + sh.n],
                )?;
            }
        }
        if check != Check::No {
            for sh in wave {
                let marker = vec![MARKER; sh.out_bytes];
                probe_output_dma(&self.keep, || Ok(dev.dma_write(sh.out_ddr_addr, &marker)?))?;
            }
        }
        let mut trace = ();
        let (all, inv_ratios) = self.io.stage_wave(dev.as_ref(), wave, x, &mut trace)?;
        self.last_ratios = inv_ratios;
        if mask == 0 || mask & !all != 0 {
            return Err(ExtRuntimeError::Validation(format!(
                "core mask {mask:#x} is not part of the wave's {all:#x}"
            )));
        }
        // The key names this subset's span estimate; the wave address alone would mix them.
        let offsets = &self.offsets;
        let key = (wave.as_ptr() as usize) ^ (mask as usize);
        self.io.submit_wave_then(
            dev.as_ref(),
            key,
            mask,
            self.timeout_ms,
            "pack-cores",
            npu_ns,
            &mut trace,
            |io, trace| {
                if check == Check::No {
                    return Ok(());
                }
                for (idx, sh) in wave.iter().enumerate() {
                    let raw = io.read_shard_output(sh, None, trace)?;
                    let want = &reference[offsets[idx]..offsets[idx] + sh.n];
                    verify(
                        sh,
                        &raw[..sh.out_bytes],
                        shards.contains(&idx),
                        inv_ratios[idx],
                        want,
                    )?;
                }
                Ok(())
            },
        )
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

fn mock_hook(proj: &ShardedProj, cpu: ShardedProj) -> MockComputeHook {
    let shards: Vec<MockShard> = proj
        .shards
        .iter()
        .zip(cpu.shards)
        .map(|(s, cpu)| MockShard {
            input: s.in_ddr_addr,
            output: s.out_ddr_addr,
            cpu,
        })
        .collect();
    Arc::new(move |sel, _, mem| {
        for (idx, core) in LOCAL_CORES.iter().enumerate() {
            if sel.to_bitmask() & (1 << core) != 0 {
                mock_run_shard(&shards[idx], mem);
            }
        }
    })
}

/// Run `steps` in order on projection `name` of `pack`, calling `on_step` after each. Any
/// error, wrong output or timeout ends the run.
pub fn run_core_steps(
    pack: &Path,
    name: &str,
    backend: &PackBackend,
    num_banks: usize,
    timeout_ms: u32,
    steps: &[CoreStep],
    on_step: impl FnMut(&CoreStepRecord) -> Result<()>,
) -> Result<()> {
    let mock = Arc::new(MockDevice::new());
    run_core_steps_on(
        mock, pack, name, backend, num_banks, timeout_ms, steps, on_step,
    )
}

/// `run_core_steps` with the device that the `Mock` backend uses.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_core_steps_on(
    mock_dev: Arc<MockDevice>,
    pack: &Path,
    name: &str,
    backend: &PackBackend,
    num_banks: usize,
    timeout_ms: u32,
    steps: &[CoreStep],
    mut on_step: impl FnMut(&CoreStepRecord) -> Result<()>,
) -> Result<()> {
    if steps.is_empty() {
        return Err(ExtRuntimeError::Validation("no steps".into()));
    }
    let reader = MxqPackArchive::open(pack)?;
    check_lm_head_bank_spans(&reader, backend)?;
    check_pack_relocs(&reader, backend)?;
    let (x, reference, cpu) = with_cpu_sim_device_order(|| -> Result<_> {
        let mut alloc = BankAllocator::new(num_banks);
        let cpu = load_sharded_proj(
            &reader,
            name,
            &PackBackend::CpuSim,
            None,
            &mut alloc,
            None,
            true,
        )?;
        if cpu.shards.len() != LOCAL_CORES.len()
            || cpu
                .shards
                .iter()
                .any(|s| matches!(s.exec_mode, CoreMode::Global4 | CoreMode::Global8))
        {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: needs one local-core program on each of the {} cores",
                LOCAL_CORES.len()
            )));
        }
        let x = crate::pack_probe::probe_input(cpu.input_k()?)?;
        let mut reference = vec![0f32; cpu.output_n()];
        let mut ns = 0;
        run_sharded_proj::<false>(
            &cpu,
            &x,
            &PackBackend::CpuSim,
            None,
            None,
            timeout_ms,
            &mut reference,
            &mut ns,
        )?;
        Ok((x, reference, cpu))
    })?;
    let mut mock = None;
    let dev: Arc<dyn AriesDevice> = match backend {
        PackBackend::Device(path) => AriesRuntime::open_device(path)?.device().clone(),
        PackBackend::Mock => {
            mock = Some(mock_dev.clone());
            mock_dev
        }
        PackBackend::CpuSim => {
            return Err(ExtRuntimeError::Validation(
                "pack-cores needs a device or the mock".into(),
            ));
        }
    };
    let (max_in, max_out) = text_arena_requirements(&reader)?;
    dev.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
    let mut alloc = BankAllocator::new(num_banks);
    let keep = alloc.keep_switch();
    let io = SharedIoArena::new(&dev, &mut alloc, max_in, max_out, true, true)?;
    let mut s = Session {
        dev: dev.clone(),
        io,
        keep,
        proj: None,
        timeout_ms,
        finished: false,
        offsets: Vec::new(),
        last_ratios: [1.0; LOCAL_CORES.len()],
    };
    let shared_io = s.io.shared_io_on();
    s.proj = Some(load_sharded_proj(
        &reader,
        name,
        backend,
        Some(&dev),
        &mut alloc,
        Some(&s.io),
        shared_io,
    )?);
    let mut off = 0;
    for sh in &s.proj.as_ref().expect("just loaded").shards {
        s.offsets.push(off);
        off += sh.n;
    }
    let banks: Vec<u64> = s
        .proj
        .as_ref()
        .expect("just loaded")
        .shards
        .iter()
        .map(|sh| {
            sh._ddr
                .iter()
                .max_by_key(|d| d.byte_size())
                .map_or(u64::MAX, |d| {
                    d.phy_addr().saturating_sub(ARIES_DRAM_BASE) / BANK_STRIDE
                })
        })
        .collect();
    let bytes: Vec<u64> = {
        let proj = s.proj.as_ref().expect("just loaded");
        proj.shards
            .iter()
            .map(|sh| {
                reader
                    .manifest()
                    .find_entry(&sh.name)
                    .map(|e| e.raw_len)
                    .ok_or_else(|| {
                        ExtRuntimeError::Validation(format!("{}: not in the pack", sh.name))
                    })
            })
            .collect::<Result<_>>()?
    };
    if let Some(m) = &mock {
        m.set_compute_hook(mock_hook(s.proj.as_ref().expect("just loaded"), cpu));
    }
    let run = (|| -> Result<()> {
        for (index, step) in steps.iter().enumerate() {
            let mask = step.core_mask();
            let (t_start, t0) = (aries_ioctl::monotonic_seconds(), Instant::now());
            let (mut dispatches, mut npu_ns, mut checked) = (0u64, 0u64, 0usize);
            if step.shards.is_empty() {
                std::thread::sleep(step.duration);
            } else {
                loop {
                    let first = dispatches == 0;
                    let last = !first && t0.elapsed() >= step.duration;
                    let check = match (first, last) {
                        (true, _) => Check::First,
                        (_, true) => Check::Last,
                        _ => Check::No,
                    };
                    s.dispatch(&x, &reference, &step.shards, mask, &mut npu_ns, check)?;
                    dispatches += 1;
                    checked += match check {
                        Check::No => 0,
                        Check::First => 1,
                        Check::Last => 2,
                    };
                    if last {
                        break;
                    }
                }
            }
            on_step(&CoreStepRecord {
                index,
                label: step.label.clone(),
                shards: step.shards.clone(),
                cores: step.shards.iter().map(|&i| LOCAL_CORES[i]).collect(),
                weight_banks: step.shards.iter().map(|&i| banks[i]).collect(),
                t_start,
                t_end: aries_ioctl::monotonic_seconds(),
                dispatches,
                npu_s: npu_ns as f64 / 1e9,
                program_bytes: step.shards.iter().map(|&i| bytes[i]).sum(),
                checked,
            })?;
        }
        Ok(())
    })();
    let idle = s.finish();
    run?;
    if !idle? {
        return Err(ExtRuntimeError::Validation(
            "the cores could not be confirmed idle after the last step".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::tests::W6_FIXTURE_MXQ;
    use super::super::{FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1, FEATURE_W6_PLANES_V1};
    use super::*;
    use crate::archive::{FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL};
    use crate::pack_qwen::tests::{SynthEntry, TempPack, write_synthetic_pack_full};
    use crate::schema::ArchFamily;

    #[test]
    fn step_lines_parse_or_are_refused() {
        let s = CoreStep::parse("2split|0,1|1.5").unwrap();
        assert_eq!((s.shards.as_slice(), s.core_mask()), (&[0, 1][..], 0x42));
        assert_eq!(CoreStep::parse("idle||10").unwrap().core_mask(), 0);
        assert_eq!(
            CoreStep::parse("8|0,1,2,3,4,5,6,7|1").unwrap().core_mask(),
            0x3de
        );
        for bad in [
            "", "a|0|", "a|8|1", "a|0,0|1", "|0|1", "a|0|0", "a|0|1|x", "a|x|1", "a|0|NaN",
        ] {
            assert!(CoreStep::parse(bad).is_err(), "{bad}");
        }
    }

    /// A Qwen3 pack whose projection `p` has the same single-core program on each of the eight cores.
    fn eight_core_pack() -> TempPack {
        let entries: Vec<_> = (0..LOCAL_CORES.len())
            .map(|i| SynthEntry::mxq(format!("p_s{i}.mxq"), W6_FIXTURE_MXQ.to_vec()))
            .collect();
        write_synthetic_pack_full(
            ArchFamily::Qwen3,
            serde_json::json!({
                "model_type": "qwen3", "hidden_size": 256, "intermediate_size": 256,
                "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
                "head_dim": 128, "vocab_size": 256, "rope_theta": 1000000.0,
                "rms_norm_eps": 1e-6, "eos_token_id": [255]
            }),
            false,
            None,
            &entries,
            &[
                FEATURE_A16_S8S8_V1,
                FEATURE_BATCHED_GEMM_V1,
                FEATURE_W6_PLANES_V1,
            ],
            FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
        )
    }

    #[test]
    fn steps_run_check_every_output_and_free_the_card() {
        let pack = eight_core_pack();
        let mock = Arc::new(MockDevice::with_strict_dma());
        let steps = ["idle||0.01", "two|0,1|0.05", "all|0,1,2,3,4,5,6,7|0.05"]
            .map(|l| CoreStep::parse(l).unwrap());
        let mut seen = Vec::new();
        run_core_steps_on(
            mock.clone(),
            &pack.0,
            "p",
            &PackBackend::Mock,
            4,
            1000,
            &steps,
            |r| {
                seen.push((r.cores.clone(), r.checked, r.dispatches));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!((seen[0].0.len(), seen[0].1, seen[0].2), (0, 0, 0));
        assert_eq!((&seen[1].0[..], seen[1].1), (&[1, 6][..], 3));
        assert_eq!((seen[2].0.len(), seen[2].1), (8, 3));
        assert!(seen[1].2 >= 2 && seen[2].2 >= 2, "{seen:?}");
        assert_eq!(mock.active_ddr_allocations(), 0);
        mock.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .expect("the run unlocked the cores");
    }

    /// The first transfer after the idle step is the marker write. When its DMA cannot be stopped,
    /// nothing it may still write to is freed.
    #[test]
    fn a_marker_write_that_cannot_be_stopped_keeps_the_memory() {
        let pack = eight_core_pack();
        let mock = Arc::new(MockDevice::with_strict_dma());
        let steps = ["idle||0.01", "one|0|0.01"].map(|l| CoreStep::parse(l).unwrap());
        let mut frees = 0;
        let err = run_core_steps_on(
            mock.clone(),
            &pack.0,
            "p",
            &PackBackend::Mock,
            4,
            1000,
            &steps,
            |_| {
                frees = mock.stats().ddr_free_count;
                mock.fail_next_dma_stop();
                Ok(())
            },
        )
        .unwrap_err();
        assert!(
            matches!(&err, ExtRuntimeError::Ioctl(e) if e.dma_uncertain()),
            "{err}"
        );
        assert_eq!(mock.stats().ddr_free_count, frees, "freed under a transfer");
        assert!(mock.active_ddr_allocations() > 0);
    }
}
