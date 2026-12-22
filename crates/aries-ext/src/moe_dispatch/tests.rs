// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use aries_ioctl::{
    CoreLockGrant, CoreSelection, DriverInfo, FastInfo, HardwareTelemetry, IoctlError,
    LockCoreMode, MockDevice, MockMemorySpace, ProcessInfo,
};
use aries_mxq::RelocPatch;
use aries_rt::core_seq_to_imem_addr;
use serde_json::{Value, json};

use super::*;
use crate::archive::{FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL};
use crate::pack_llm::tests::edit_patches::{Fault, broken};
use crate::pack_llm::tests::{
    SYNTH_SLOT_DMA_OFFSET, W6_FIXTURE_MXQ, synthetic_gemm_params, synthetic_global8_gemm,
    synthetic_global8_gemm_writing_slot, w6_fixture, weight_reading_gemm_hook,
};
use crate::pack_llm::{PackLlmOptions, PackLlmRunner, TEST_MOCK_DEVICE};
use crate::pack_minicpm5::tests::synthetic_moe_pack;
use crate::pack_qwen::tests::{SynthEntry, TempPack, write_synthetic_pack_full};
use crate::schema::ArchFamily;

fn assert_uncertain_slab_upload_keeps_memory(per: usize, completed_bytes: u64) {
    let mock = Arc::new(MockDevice::with_strict_dma());
    let dev: Arc<dyn AriesDevice> = mock.clone();
    let mut alloc = BankAllocator::new(1);
    mock.fail_dma_stop_after(usize::from(completed_bytes != 0));
    let error = place_slab(
        &dev,
        &mut alloc,
        0,
        2,
        per,
        &vec![1; 2 * per],
        "expert_weights",
    )
    .err()
    .expect("expert slab upload should fail");
    assert!(
        matches!(&error, ExtRuntimeError::Ioctl(e) if e.dma_uncertain()),
        "{error}"
    );
    let message = error.to_string();
    assert!(message.contains("expert_weights"), "{message}");
    assert!(message.contains("errno 5"), "{message}");
    let failed_at = ARIES_DRAM_BASE + completed_bytes;
    assert!(
        message.contains(&format!("0x{failed_at:010x}")),
        "{message}"
    );
    let stats = mock.stats();
    assert_eq!(stats.dma_inflight, 1);
    assert_eq!(stats.dma_bytes_written, completed_bytes);
    assert_eq!(stats.dma_host_releases, u64::from(completed_bytes != 0));
    assert_eq!(stats.ddr_alloc_count, 1);
    assert_eq!(stats.ddr_free_count, 0);
    assert_eq!(mock.active_ddr_allocations(), 1);
}

#[test]
fn weight_upload_keeps_aligned_expert_slab_after_first_chunk() {
    const CHUNK: usize = 32 * 1024 * 1024;
    assert_uncertain_slab_upload_keeps_memory(CHUNK / 2 + 64, CHUNK as u64);
}

#[test]
fn weight_upload_keeps_padded_expert_slab_when_stop_fails() {
    assert_uncertain_slab_upload_keeps_memory(65, 0);
}

fn router(bias: Option<Vec<f32>>, scale: f32, normalize: bool) -> MoeRouter {
    // Rows chosen so x = (1, 2) scores experts 0..4 with 1, 2, 3 and -1.
    let weight = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.0];
    let dims = MoeDims {
        hidden: 2,
        num_experts: 4,
        top_k: 2,
        inter: 1,
        shared_inter: 1,
    };
    MoeRouter::new("router", weight, bias, dims, scale, normalize).unwrap()
}

fn route(r: &MoeRouter, x: &[f32]) -> Vec<(usize, f32)> {
    let mut out = vec![(9, 9.0)];
    r.route_into(x, &mut out);
    out
}

#[test]
fn router_selects_by_biased_score_and_weights_by_sigmoid() {
    let x = [1.0f32, 2.0];
    let (s0, s1, s2) = (sigmoid_f32(1.0), sigmoid_f32(2.0), sigmoid_f32(3.0));

    let top = route(&router(None, 1.0, false), &x);
    assert_eq!(top, [(2, s2), (1, s1)]);

    // The bias moves expert 0 to the front; its weight stays the plain sigmoid.
    let bias = Some(vec![5.0, 0.0, 0.0, 0.0]);
    let top = route(&router(bias.clone(), 1.0, false), &x);
    assert_eq!(top, [(0, s0), (2, s2)]);

    let top = route(&router(bias, 2.5, true), &x);
    assert_eq!(top[0], (0, s0 / (s0 + s2) * 2.5));
    assert_eq!(top[1], (2, s2 / (s0 + s2) * 2.5));
}

#[test]
fn router_gives_ties_to_the_lower_expert() {
    let top = route(&router(None, 1.0, false), &[0.0, 0.0]);
    assert_eq!(top, [(0, 0.5), (1, 0.5)]);
}

#[test]
fn router_refuses_bad_dimensions() {
    let dims = MoeDims {
        hidden: 2,
        num_experts: 4,
        top_k: 5,
        inter: 1,
        shared_inter: 1,
    };
    let new = |w: usize, bias: Option<Vec<f32>>, dims, scale| {
        MoeRouter::new("router", vec![0.0; w], bias, dims, scale, true).is_err()
    };
    assert!(new(8, None, dims, 1.0), "top-k past the expert count");
    let dims = MoeDims { top_k: 2, ..dims };
    assert!(!new(8, None, dims, 1.0));
    assert!(new(7, None, dims, 1.0), "short weight");
    assert!(new(8, Some(vec![0.0; 3]), dims, 1.0), "short bias");
    assert!(new(8, None, dims, f32::NAN), "NaN scale");
}

const K: usize = 128;
const N: usize = 512;

/// A bank of 5 experts in two groups, `[4, 0, 2]` and `[3, 1]`, each with its own template.
fn two_group_bank() -> (Value, Vec<SynthEntry>) {
    mixed_bank("", K, N, [8, 8], false)
}

fn mixed_bank(
    prefix: &str,
    k: usize,
    n: usize,
    widths: [u8; 2],
    writable_slot: bool,
) -> (Value, Vec<SynthEntry>) {
    let mut entries = Vec::new();
    let mut groups = Vec::new();
    for (g, (ids, bits)) in [vec![4usize, 0, 2], vec![3, 1]]
        .into_iter()
        .zip(widths)
        .enumerate()
    {
        let weight_bytes = k * n * usize::from(bits) / 8;
        let bank_bytes = weight_bytes / 4;
        let weights = |e| {
            (0..weight_bytes)
                .map(|i| ((i * 7 + e * 31 + i / 97 * (e + 3)) % 251) as u8)
                .collect::<Vec<_>>()
        };
        let name = |s: &str| format!("{prefix}g{g}_{s}");
        // The shift differs between experts: the parameters matter too.
        let prm = |e: usize| synthetic_gemm_params(n, 30 + (e % 2) as u8);
        let gemm = if writable_slot {
            synthetic_global8_gemm_writing_slot
        } else {
            synthetic_global8_gemm
        };
        let tmpl = gemm(k, n, &weights(ids[0]), &prm(ids[0]), 0.002);
        entries.push(SynthEntry::mxq(name("tmpl.mxq"), tmpl));
        for b in 0..4 {
            let slab = ids
                .iter()
                .flat_map(|&e| weights(e)[b * bank_bytes..(b + 1) * bank_bytes].to_vec())
                .collect();
            entries.push(SynthEntry::raw_bytes(name(&format!("weg_b{b}")), slab));
        }
        let slab = ids.iter().flat_map(|&e| prm(e)).collect();
        entries.push(SynthEntry::raw_bytes(name("prm"), slab));
        let scales: Vec<f32> = ids
            .iter()
            .flat_map(|&e| (0..n).map(move |i| 0.001 * (1 + e + i % 5) as f32))
            .collect();
        entries.push(SynthEntry::tensor(
            name("scales"),
            vec![scales.len() as u64],
            &scales,
        ));
        let norms: Vec<f32> = ids.iter().map(|&e| 2000.0 + e as f32).collect();
        entries.push(SynthEntry::tensor(
            name("l2"),
            vec![norms.len() as u64],
            &norms,
        ));
        groups.push(json!({
            "bits": bits,
            "template_mxq": name("tmpl.mxq"),
            "expert_ids": ids,
            "weg_entries": (0..4).map(|b| name(&format!("weg_b{b}"))).collect::<Vec<_>>(),
            "weg_per_expert_bytes": vec![bank_bytes; 4],
            "prm_entry": name("prm"),
            "prm_per_expert_bytes": n / 64 * 512,
            "out_scales_entry": name("scales"),
            "out_scales_per_expert": n,
            "max_w_l2_entry": name("l2"),
        }));
    }
    (json!({"k": k, "n": n, "groups": groups}), entries)
}

fn write_pack(entries: &[SynthEntry]) -> TempPack {
    write_synthetic_pack_full(
        ArchFamily::MiniCpm5MoE,
        json!({}),
        false,
        None,
        entries,
        &[
            FEATURE_A16_S8S8_V1,
            FEATURE_BATCHED_GEMM_V1,
            FEATURE_W6_PLANES_V1,
        ],
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    )
}

fn plan(reader: &MxqPackArchive, meta: &Value, dims: (usize, usize), e: usize) -> Result<BankPlan> {
    let meta = serde_json::from_value(meta.clone()).unwrap();
    BankPlan::read(reader, "bank", meta, dims, e)
}

thread_local! {
    static OMIT_SLOT_EDIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn omit_slot_edit_if_requested(edits: &mut ProgramEdits) {
    if OMIT_SLOT_EDIT.with(|omit| omit.replace(false)) {
        let width = edits.offsets.len();
        edits.offsets.pop().unwrap();
        edits.values = edits
            .values
            .chunks_exact(width)
            .flat_map(|row| row[..width - 1].iter().copied())
            .collect();
    }
}

#[test]
fn missing_slot_table_entry_refuses_load() {
    let (meta, entries) = two_group_bank();
    let pack = write_pack(&entries);
    let reader = MxqPackArchive::open(&pack.0).unwrap();
    let dev: Arc<dyn AriesDevice> = Arc::new(MockDevice::new());
    let mut alloc = BankAllocator::new(4);
    let io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
    let bank = plan(&reader, &meta, (K, N), 5).unwrap();
    OMIT_SLOT_EDIT.with(|omit| omit.set(true));
    let err = MoeExpertBank::load(
        &reader,
        bank,
        &PackBackend::Mock,
        Some(&dev),
        &mut alloc,
        Some(&io),
    )
    .err()
    .expect("a missing byte must refuse the load")
    .to_string();
    assert!(
        err.contains("cached instruction image differs from full relocation"),
        "{err}"
    );
}

/// Run every expert of `bank` on `x`.
fn run_all(
    bank: &mut MoeExpertBank,
    x: &[f32],
    n: usize,
    dev: Option<&Arc<dyn AriesDevice>>,
    mut io: Option<&mut SharedIoArena>,
) -> Vec<Vec<f32>> {
    (0..bank.expert_map.len())
        .map(|e| {
            let mut y = vec![f32::NAN; n];
            bank.dispatch_expert(e, x, dev, io.as_deref_mut(), 1000, &mut y, &mut 0, None)
                .unwrap();
            y
        })
        .collect()
}

/// Every expert runs with its own weights, parameters, scales and guard: the mock computes from
/// the memory the relocated streams point at, and must give the CPU simulator's result, with and
/// without completion polling.
#[test]
fn relocated_streams_reach_each_experts_own_slabs() {
    let (meta, entries) = two_group_bank();
    let pack = write_pack(&entries);
    let reader = MxqPackArchive::open(&pack.0).unwrap();
    let x: Vec<f32> = (0..K)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.03)
        .collect();

    let mut sim = MoeExpertBank::load(
        &reader,
        plan(&reader, &meta, (K, N), 5).unwrap(),
        &PackBackend::CpuSim,
        None,
        &mut BankAllocator::new(4),
        None,
    )
    .unwrap();
    let want = run_all(&mut sim, &x, N, None, None);
    for a in 0..5 {
        for b in 0..a {
            assert_ne!(want[a], want[b], "experts {a} and {b} must differ");
        }
    }

    for (poll, use_blob_uploads) in [(false, false), (true, false), (false, true)] {
        let mock = Arc::new(MockDevice::new());
        mock.set_exec_model(std::time::Duration::from_micros(200), true);
        mock.set_compute_hook(weight_reading_gemm_hook());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        if use_blob_uploads {
            assert!(alloc.reserve_expert_program(BankAllocator::EXPERT_PROGRAM_HOST_BUDGET));
        }
        let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, true, true).unwrap();
        io.set_done_poll(poll);
        let mut bank = MoeExpertBank::load(
            &reader,
            plan(&reader, &meta, (K, N), 5).unwrap(),
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
        )
        .unwrap();
        // Weights in banks 0 to 3, one stride apart.
        let (group, slot) = bank.expert_map[2];
        assert_eq!((group, slot), (0, 2));
        let ExpertStore::Device(store) = &bank.groups[0].store else {
            panic!("device store");
        };
        assert_eq!(store.program.is_none(), use_blob_uploads);
        let slabs = &store.slabs;
        let (first, third) = (slabs.weg_addrs(0), slabs.weg_addrs(2));
        for b in 0..4 {
            let (first, third) = (first[b].unwrap(), third[b].unwrap());
            assert_eq!((first - ARIES_DRAM_BASE) / BANK_STRIDE, b as u64);
            assert_eq!(third - first, 2 * (K * N / 4) as u64);
        }

        for round in 0..3 {
            let got = run_all(&mut bank, &x, N, Some(&dev), Some(&mut io));
            assert_eq!(got, want, "poll {poll}, round {round}");
        }
        // One span estimate per group, however many experts ran.
        assert_eq!(io.done_poll_waves(), if poll { 2 } else { 0 });
        dev.unlock_cores(CoreSelection::all()).unwrap();
    }
}

enum SlotEvent {
    Write {
        addr: u64,
        bytes: Vec<u8>,
        pinned: bool,
    },
    Dispatch(u32),
}

#[derive(Default)]
struct SlotAudit {
    device: MockDevice,
    events: Arc<Mutex<Vec<SlotEvent>>>,
    fail_pin: AtomicBool,
    pin_failures: AtomicUsize,
    pin_addrs: Mutex<Vec<u64>>,
    refuse_unpin: Mutex<Vec<u64>>,
    fail_upload: AtomicBool,
    fail_wait: AtomicBool,
}

impl SlotAudit {
    fn log_write(&self, addr: u64, bytes: &[u8], pinned: bool) {
        self.events.lock().unwrap().push(SlotEvent::Write {
            addr,
            bytes: bytes.to_vec(),
            pinned,
        });
    }
}

impl AriesDevice for SlotAudit {
    fn backend_name(&self) -> &'static str {
        self.device.backend_name()
    }
    fn driver_info(&self) -> aries_ioctl::Result<DriverInfo> {
        self.device.driver_info()
    }
    fn fast_info(&self) -> aries_ioctl::Result<Option<FastInfo>> {
        self.device.fast_info()
    }
    fn telemetry(&self) -> aries_ioctl::Result<HardwareTelemetry> {
        self.device.telemetry()
    }
    fn alloc_ddr(&self, bytes: u64, align: u8, fixed: Option<u64>) -> aries_ioctl::Result<u64> {
        let addr = self.device.alloc_ddr(bytes, align, fixed)?;
        if bytes == 65_536 {
            // The driver can reuse DDR. Exercise nonzero bytes in every gap in a slot.
            self.dma_write(addr, &vec![0xa5; bytes as usize])?;
        }
        Ok(addr)
    }
    fn free_ddr(&self, addr: u64) -> aries_ioctl::Result<()> {
        self.device.free_ddr(addr)
    }
    fn dma_write(&self, addr: u64, src: &[u8]) -> aries_ioctl::Result<()> {
        self.device.dma_write(addr, src)?;
        self.log_write(addr, src, false);
        Ok(())
    }
    fn dma_read(&self, addr: u64, dst: &mut [u8]) -> aries_ioctl::Result<()> {
        self.device.dma_read(addr, dst)
    }
    fn dma_pin(&self, ptr: u64, len: u64, dir: DmaDirection) -> aries_ioctl::Result<()> {
        if self.fail_pin.load(Ordering::Relaxed) {
            assert_eq!(dir, DmaDirection::ToDevice);
            self.pin_failures.fetch_add(1, Ordering::Relaxed);
            return Err(IoctlError::InvalidArgument(
                "injected slot image pin failure".into(),
            ));
        }
        self.device.dma_pin(ptr, len, dir)?;
        self.pin_addrs.lock().unwrap().push(ptr);
        Ok(())
    }
    fn dma_unpin(&self, ptr: u64, len: u64, dir: DmaDirection) -> aries_ioctl::Result<()> {
        if self.refuse_unpin.lock().unwrap().contains(&ptr) {
            return Err(IoctlError::InvalidArgument(
                "injected slot image unpin failure".into(),
            ));
        }
        self.device.dma_unpin(ptr, len, dir)
    }
    fn dma_host_release(&self, ptr: u64, len: usize) {
        self.device.dma_host_release(ptr, len);
    }
    fn dma_write_pinned(
        &self,
        addr: u64,
        ptr: u64,
        offset: u32,
        src: &[u8],
    ) -> aries_ioctl::Result<()> {
        self.device.dma_write_pinned(addr, ptr, offset, src)?;
        self.log_write(addr, src, true);
        if self.fail_upload.swap(false, Ordering::Relaxed) {
            return Err(IoctlError::InvalidArgument(
                "injected slot DMA failure".into(),
            ));
        }
        Ok(())
    }
    fn dma_read_pinned(
        &self,
        addr: u64,
        ptr: u64,
        offset: u32,
        dst: &mut [u8],
    ) -> aries_ioctl::Result<()> {
        self.device.dma_read_pinned(addr, ptr, offset, dst)
    }
    fn lock_cores(
        &self,
        cores: CoreSelection,
        mode: LockCoreMode,
    ) -> aries_ioctl::Result<CoreLockGrant> {
        self.device.lock_cores(cores, mode)
    }
    fn unlock_cores(&self, cores: CoreSelection) -> aries_ioctl::Result<()> {
        self.device.unlock_cores(cores)
    }
    fn post_infer(&self, cores: CoreSelection) -> aries_ioctl::Result<()> {
        self.device.post_infer(cores)
    }
    fn post_infer_cq(&self, cores: CoreSelection, cq: u32) -> aries_ioctl::Result<()> {
        self.device.post_infer_cq(cores, cq)
    }
    fn wait_done(&self, cores: CoreSelection, timeout_ms: u64) -> aries_ioctl::Result<()> {
        if self.fail_wait.swap(false, Ordering::Relaxed) {
            return Err(IoctlError::Timeout { timeout_ms });
        }
        self.device.wait_done(cores, timeout_ms)
    }
    fn read_done_toggle(&self) -> aries_ioctl::Result<Option<u32>> {
        self.device.read_done_toggle()
    }
    fn process_snapshots(&self) -> aries_ioctl::Result<Vec<ProcessInfo>> {
        self.device.process_snapshots()
    }
    fn reg_write32(&self, addr: u64, value: u32) -> aries_ioctl::Result<()> {
        self.device.reg_write32(addr, value)?;
        self.log_write(addr, &value.to_le_bytes(), false);
        Ok(())
    }
}

#[test]
fn pack_shutdown_unpins_expert_slot_images_and_returns_the_first_error() {
    let pack = synthetic_moe_pack();
    for failed_images in 0..=2 {
        let audit = Arc::new(SlotAudit {
            device: MockDevice::with_strict_dma(),
            ..SlotAudit::default()
        });
        TEST_MOCK_DEVICE.with(|device| *device.borrow_mut() = Some(audit.clone()));
        let runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                max_seq_len: 16,
                ..PackLlmOptions::default()
            },
        );
        TEST_MOCK_DEVICE.with(|device| *device.borrow_mut() = None);
        let mut runner = runner.unwrap();
        {
            let pins = audit.pin_addrs.lock().unwrap();
            // The fixture loads the arena first, then one slot image for each projection.
            assert!(pins.len() > 2);
            let images = &pins[pins.len() - 2..];
            audit
                .refuse_unpin
                .lock()
                .unwrap()
                .extend_from_slice(&images[..failed_images]);
        }
        let result = runner.shutdown();
        if failed_images == 0 {
            result.unwrap();
        } else {
            let err = result.unwrap_err().to_string();
            assert!(err.contains("layer_01_moe_gate_up_g0_tmpl.mxq"), "{err}");
            assert!(err.contains("injected slot image unpin failure"), "{err}");
        }
        let stats = audit.device.stats();
        assert_eq!(
            stats.dma_pin_count - stats.dma_unpin_count,
            failed_images as u64
        );
        audit.refuse_unpin.lock().unwrap().clear();
        runner.shutdown().unwrap();
        let stats = audit.device.stats();
        assert_eq!(stats.dma_pin_count, stats.dma_unpin_count);
    }
}

fn mixed_layer_pack(arch: ArchFamily, writable_slot: bool) -> (TempPack, MoeDims) {
    let swiglu = arch == ArchFamily::MiniCpm5MoE;
    let dims = MoeDims {
        hidden: N,
        num_experts: 5,
        top_k: 2,
        inter: N,
        shared_inter: if swiglu { N } else { 0 },
    };
    let up_n = if swiglu { 2 * N } else { N };
    let (up, mut entries) = mixed_bank("layer_00_moe_up_", N, up_n, [4, 8], writable_slot);
    let (down, down_entries) = mixed_bank("layer_00_moe_down_", N, N, [2, 4], writable_slot);
    entries.extend(down_entries);
    if swiglu {
        for (name, n) in [("shared_gate_up_proj", up_n), ("shared_down_proj", N)] {
            entries.push(SynthEntry::mxq(
                format!("layer_00_{name}.mxq"),
                synthetic_global8_gemm(N, n, &vec![0; N * n], &synthetic_gemm_params(n, 30), 0.002),
            ));
        }
    }
    entries.extend([
        SynthEntry::tensor(
            "layer_00_moe_router_w",
            vec![5, N as u64],
            &vec![0.0; 5 * N],
        ),
        SynthEntry::config_json(
            "layer_00_moe_meta.json",
            &json!({
                "version": 1,
                "num_experts": dims.num_experts,
                "top_k": dims.top_k,
                "moe_intermediate_size": dims.inter,
                "shared_intermediate_size": dims.shared_inter,
                "routed_scaling_factor": 1.0,
                "norm_topk_prob": true,
                "scoring": "sigmoid_with_bias_top_k",
                "activation": {"kind": if swiglu { "swiglu" } else { "relu2" }},
                "up_bank": up,
                "down_bank": down,
            }),
        ),
    ]);
    let pack = write_synthetic_pack_full(
        arch,
        json!({}),
        false,
        None,
        &entries,
        &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
        FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
    );
    (pack, dims)
}

#[test]
fn dma_fault_moe_slot_padding_read() {
    let (pack, dims) = mixed_layer_pack(ArchFamily::NemotronH, false);
    let reader = MxqPackArchive::open(&pack.0).unwrap();
    for (uncertain, panic) in [(false, false), (true, false), (true, true)] {
        let plan = MoeLayerPlan::read_relu2(&reader, 0, dims, &mut BTreeSet::new()).unwrap();
        let group = plan.up.groups.into_iter().next().unwrap();
        let name = group.tmpl.name.clone();
        assert!(group.tmpl.inst_blobs.windows(2).any(|pair| {
            pair[0].slot_offset + (pair[0].raw.len() as u64) < pair[1].slot_offset
        }));
        let slab_jobs = group.meta.weg_entries.iter().flatten().count() + 1;
        let mock = Arc::new(MockDevice::with_strict_dma());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        let mut alloc = BankAllocator::new(4);
        let io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
        let before = mock.stats();
        if panic {
            mock.panic_dma_after(slab_jobs);
        } else if uncertain {
            mock.fail_dma_stop_after(slab_jobs);
        } else {
            mock.timeout_dma_after(slab_jobs);
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            MoeExpertGroup::load(
                &reader,
                group,
                &PackBackend::Mock,
                Some(&dev),
                &mut alloc,
                Some(&io),
            )
        }));
        if panic {
            let payload = result.err().expect("DMA panic should propagate");
            assert_eq!(
                payload.downcast_ref::<&str>().copied(),
                Some("mock panic with DMA in flight")
            );
        } else {
            let err = result
                .unwrap()
                .err()
                .expect("slot padding read should fail");
            assert!(matches!(&err, ExtRuntimeError::Ioctl(e) if e.dma_uncertain() == uncertain));
            let message = err.to_string();
            assert!(
                message.contains(&name)
                    && message.contains("reading DDR slot padding")
                    && message.contains("DMA_TRANSACTION"),
                "{message}"
            );
        }
        drop(io);
        let stats = mock.stats();
        assert_eq!(stats.dma_writes - before.dma_writes, slab_jobs as u64);
        assert_eq!(stats.dma_reads, before.dma_reads);
        assert_eq!(stats.dma_inflight, usize::from(uncertain));
        assert_eq!(
            mock.ddr_free_attempts(),
            if uncertain { 0 } else { stats.ddr_alloc_count }
        );
        assert_eq!(stats.ddr_free_count, mock.ddr_free_attempts());
        if uncertain {
            assert_eq!(
                stats.dma_host_releases - before.dma_host_releases,
                slab_jobs as u64
            );
        } else {
            assert_eq!(stats.dma_pin_count, stats.dma_unpin_count);
        }
    }
}

fn device_experts(group: &MoeExpertGroup) -> &DeviceExperts {
    let ExpertStore::Device(store) = &group.store else {
        panic!("device expert store")
    };
    store
}

/// Replay the c1ff90f blob-at-a-time uploads into a separate device memory image.
fn reference_writes(
    group: &MoeExpertGroup,
    expert: usize,
    (in_phy, out_phy): (u64, u64),
) -> Vec<(u64, Vec<u8>)> {
    let tmpl = &group.tmpl;
    let slabs = &device_experts(group).slabs;
    let base = slabs.inst.as_ref().map_or(0, DdrAllocation::phy_addr);
    let redirects = tmpl.redirects(
        in_phy,
        out_phy,
        &slabs.weg_addrs(expert),
        slabs.prm_addr(expert),
        base,
    );
    let no_windows = [None; ARIES_MAX_DDR_BANKS];
    let relocate = |raw: &[u8], reloc: &Option<RelocGroup>| {
        let mut bytes = raw.to_vec();
        if let Some(reloc) = reloc {
            apply_reloc_redirected(&mut bytes, reloc, &no_windows, &redirects).unwrap();
        }
        bytes
    };
    tmpl.inst_blobs
        .iter()
        .map(|b| (base + b.slot_offset, relocate(&b.raw, &b.reloc)))
        .chain(tmpl.boot_blobs.iter().map(|b| {
            (
                core_seq_to_imem_addr(b.core_seq).unwrap(),
                relocate(&b.raw, &b.reloc),
            )
        }))
        .collect()
}

#[test]
fn mixed_width_program_bytes_match_c1ff90f_at_dispatch() {
    audit_mixed_width_program_bytes(SlotAuditMode::Pinned);
}

#[test]
fn mixed_width_program_bytes_match_c1ff90f_at_dispatch_with_full_cache() {
    audit_mixed_width_program_bytes(SlotAuditMode::FullCache);
}

#[test]
fn mixed_width_program_bytes_match_c1ff90f_at_dispatch_after_pin_failure() {
    audit_mixed_width_program_bytes(SlotAuditMode::PinFailure);
}

#[test]
fn mixed_width_program_bytes_match_c1ff90f_at_dispatch_with_writable_slot() {
    audit_mixed_width_program_bytes(SlotAuditMode::WritableSlot);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotAuditMode {
    Pinned,
    FullCache,
    PinFailure,
    WritableSlot,
}

struct ExpectedDispatch {
    images: Vec<(u64, Vec<u8>)>,
    slot_dma_dst: Option<u64>,
}

fn audit_mixed_width_program_bytes(mode: SlotAuditMode) {
    let cached = matches!(mode, SlotAuditMode::Pinned | SlotAuditMode::PinFailure);
    let pinned = mode == SlotAuditMode::Pinned;
    let writable = mode == SlotAuditMode::WritableSlot;
    // Model one output tile written by the slot DMA into the first local instruction blob.
    let dma_data = [0x5a; 128];
    for (arch, poll) in [
        (ArchFamily::NemotronH, false),
        (ArchFamily::MiniCpm5MoE, true),
    ] {
        let (pack, dims) = mixed_layer_pack(arch, writable);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        let plan = if arch == ArchFamily::NemotronH {
            MoeLayerPlan::read_relu2(&reader, 0, dims, &mut BTreeSet::new())
        } else {
            MoeLayerPlan::read(&reader, 0, dims)
        }
        .unwrap();
        let audit = Arc::new(SlotAudit {
            device: MockDevice::with_strict_dma(),
            ..SlotAudit::default()
        });
        let dev: Arc<dyn AriesDevice> = audit.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        if mode == SlotAuditMode::FullCache {
            assert!(alloc.reserve_expert_program(BankAllocator::EXPERT_PROGRAM_HOST_BUDGET));
        }
        let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, false, true).unwrap();
        io.set_done_poll(poll);
        audit
            .fail_pin
            .store(mode == SlotAuditMode::PinFailure, Ordering::Relaxed);
        let mut layer = MoeLayerDispatch::load(
            &reader,
            plan,
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
            Some(&io),
            true,
        )
        .unwrap();
        audit.fail_pin.store(false, Ordering::Relaxed);
        let mut reference = MockMemorySpace::default();
        let mut ranges = Vec::new();
        for group in layer.up_bank.groups.iter().chain(&layer.down_bank.groups) {
            let store = device_experts(group);
            assert_eq!(store.slot_read_only, !writable);
            assert_eq!(
                store
                    .program
                    .as_ref()
                    .map(|program| program.inst.as_ref().unwrap().is_pinned()),
                cached.then_some(pinned),
            );
            let slot = store.slabs.inst.as_ref().unwrap();
            let len = slot.byte_size() as usize;
            reference.write(slot.phy_addr(), &vec![0xa5; len]);
            ranges.push((slot.phy_addr(), len));
        }
        assert_eq!(
            audit.pin_failures.load(Ordering::Relaxed),
            if mode == SlotAuditMode::PinFailure {
                ranges.len()
            } else {
                0
            },
        );
        assert!(
            layer.up_bank.groups[0]
                .tmpl
                .inst_blobs
                .windows(2)
                .any(|pair| pair[0].slot_offset + (pair[0].raw.len() as u64) < pair[1].slot_offset)
        );
        let events = audit.events.clone();
        let expected = Arc::new(Mutex::new(None::<ExpectedDispatch>));
        let at_dispatch = expected.clone();
        audit
            .device
            .set_compute_hook(Arc::new(move |selection, _, mem| {
                let expected = at_dispatch
                    .lock()
                    .unwrap()
                    .take()
                    .expect("unexpected dispatch");
                for (addr, bytes) in expected.images {
                    let mut got = vec![0; bytes.len()];
                    mem.read(addr, &mut got);
                    let first_diff = got.iter().zip(bytes).position(|(&a, b)| a != b);
                    assert_eq!(first_diff, None, "device bytes at 0x{addr:x}");
                }
                if let Some(dst) = expected.slot_dma_dst {
                    mem.write(dst, &dma_data);
                }
                events
                    .lock()
                    .unwrap()
                    .push(SlotEvent::Dispatch(selection.to_bitmask()));
            }));

        let counters = io.counters();
        let before = counters.totals();
        let mut uploads = 0;
        let mut upload_bytes = 0;
        let (in_phy, _) = io.phys();
        audit.events.lock().unwrap().clear();
        let x = vec![0.25; N];
        let mut dst = vec![0.0; 2 * N];
        for bank in [&mut layer.up_bank, &mut layer.down_bank] {
            let mut previous = [None; 2];
            for id in [4, 4, 3, 4, 2, 0, 3, 1, 1, 2, 2, 0, 4]
                .into_iter()
                .cycle()
                .take(256)
            {
                let (group, expert) = bank.expert_map[id];
                let hit = previous[group].replace(expert) == Some(expert);
                let old = reference_writes(&bank.groups[group], expert, io.phys());
                let slot_base = old[0].0;
                let slot_dma_dst = writable.then_some(slot_base + u64::from(SYNTH_SLOT_DMA_OFFSET));
                for (addr, bytes) in &old {
                    reference.write(*addr, bytes);
                }
                let mut images = ranges.clone();
                images.extend(
                    old.iter()
                        .filter(|(a, _)| *a < ARIES_DRAM_BASE)
                        .map(|(a, b)| (*a, b.len())),
                );
                *expected.lock().unwrap() = Some(ExpectedDispatch {
                    images: images
                        .into_iter()
                        .map(|(addr, len)| {
                            let mut bytes = vec![0; len];
                            reference.read(addr, &mut bytes);
                            (addr, bytes)
                        })
                        .collect(),
                    slot_dma_dst,
                });
                bank.dispatch_expert(
                    id,
                    &x,
                    Some(&dev),
                    Some(&mut io),
                    1000,
                    &mut dst,
                    &mut 0,
                    None,
                )
                .unwrap();
                assert!(expected.lock().unwrap().is_none());
                let log = std::mem::take(&mut *audit.events.lock().unwrap());
                let (dispatch, writes) = log.split_last().unwrap();
                assert!(matches!(dispatch, SlotEvent::Dispatch(mask) if *mask == 0b100001));
                let mut slot_writes = Vec::new();
                for event in writes {
                    let SlotEvent::Write {
                        addr,
                        bytes,
                        pinned: write_pinned,
                    } = event
                    else {
                        panic!("unexpected additional dispatch")
                    };
                    if *addr == in_phy {
                        continue;
                    }
                    let mut wanted = vec![0; bytes.len()];
                    reference.read(*addr, &mut wanted);
                    assert_eq!(bytes, &wanted);
                    if *addr >= ARIES_DRAM_BASE {
                        assert_eq!(*write_pinned, pinned);
                        slot_writes.push((*addr, bytes.len()));
                        upload_bytes += bytes.len() as u64;
                    }
                }
                let mut wanted_writes = Vec::new();
                if !hit || writable {
                    wanted_writes.extend(
                        old.iter()
                            .filter(|(addr, bytes)| *addr >= ARIES_DRAM_BASE && !bytes.is_empty())
                            .map(|(addr, bytes)| (*addr, bytes.len())),
                    );
                    if cached {
                        let (addr, len) = wanted_writes.pop().unwrap();
                        wanted_writes.clear();
                        wanted_writes.push((slot_base, (addr - slot_base) as usize + len));
                    }
                }
                assert_eq!(slot_writes, wanted_writes, "expert {id}, repeat {hit}");
                uploads += slot_writes.len() as u64;
                if let Some(dst) = slot_dma_dst {
                    reference.write(dst, &dma_data);
                }
            }
        }
        let totals = counters.totals().since(before);
        assert_eq!(totals.dispatches, 512);
        assert_eq!(totals.expert_slot_uploads, Some(uploads));
        assert_eq!(totals.expert_slot_upload_bytes, Some(upload_bytes));

        // A failed replacement upload and a timeout on a cache hit each invalidate the group.
        if !pinned {
            dev.unlock_cores(CoreSelection::all()).unwrap();
            continue;
        }
        assert!((1..512).contains(&uploads));
        audit.device.set_compute_hook(Arc::new(|_, _, _| {}));
        let bank = &mut layer.down_bank;
        let (group, resident) = bank.expert_map[0];
        assert_eq!(device_experts(&bank.groups[group]).resident, Some(resident));
        let id = if poll {
            audit.fail_wait.store(true, Ordering::Relaxed);
            0
        } else {
            audit.fail_upload.store(true, Ordering::Relaxed);
            4
        };
        let run = |bank: &mut MoeExpertBank, io: &mut SharedIoArena| {
            bank.dispatch_expert(
                id,
                &x,
                Some(&dev),
                Some(io),
                1000,
                &mut vec![0.0; N],
                &mut 0,
                None,
            )
        };
        let err = run(bank, &mut io).unwrap_err().to_string();
        assert!(
            err.contains(if poll { "wait_done" } else { "instruction DMA" }),
            "{err}"
        );
        assert_eq!(device_experts(&bank.groups[group]).resident, None);
        audit.events.lock().unwrap().clear();
        assert!(
            run(bank, &mut io)
                .unwrap_err()
                .to_string()
                .contains("runner poisoned")
        );
        assert!(audit.events.lock().unwrap().is_empty());
        dev.unlock_cores(CoreSelection::all()).unwrap();
    }
}

/// A bank whose template is a compiled W6 projection matches that projection run on its own.
#[test]
fn w6_experts_match_the_same_static_projection() {
    let fx = w6_fixture();
    let archive = MxqArchive::parse(W6_FIXTURE_MXQ).unwrap();
    let mode = select_pack_exec_mode(&archive);
    let blobs = &archive.bundles[0].static_blobs;
    let bytes = |kind: BlobKind| -> Vec<u8> {
        blobs
            .iter()
            .filter(|b| b.kind == kind && b.addr_for_mode(mode).is_some())
            .flat_map(|b| archive.blob_bytes(b).to_vec())
            .collect()
    };
    let (weg, prm) = (bytes(BlobKind::Weights), bytes(BlobKind::Descriptor));
    let scales = &archive.bundles[0].outputs[0].scales;
    let twice = |b: &[u8]| [b, b].concat();
    let twice_f32 = |s: &[f32]| [s, s].concat();
    let entries = [
        SynthEntry::mxq("w6.mxq", W6_FIXTURE_MXQ.to_vec()),
        SynthEntry::raw_bytes("weg", twice(&weg)),
        SynthEntry::raw_bytes("prm", twice(&prm)),
        SynthEntry::tensor("scales", vec![2 * scales.len() as u64], &twice_f32(scales)),
        SynthEntry::tensor("l2", vec![2], &[4000.0, 4000.0]),
    ];
    let pack = write_pack(&entries);
    let reader = MxqPackArchive::open(&pack.0).unwrap();
    let meta = json!({"k": fx.k, "n": fx.n, "groups": [{
        "bits": 6,
        "template_mxq": "w6.mxq",
        "expert_ids": [1, 0],
        "weg_entries": ["weg", null, null, null],
        "weg_per_expert_bytes": [weg.len(), 0, 0, 0],
        "prm_entry": "prm",
        "prm_per_expert_bytes": prm.len(),
        "out_scales_entry": "scales",
        "out_scales_per_expert": scales.len(),
        "max_w_l2_entry": "l2",
    }]});
    let mut alloc = BankAllocator::new(4);
    let sim = &PackBackend::CpuSim;
    let mut experts = MoeExpertBank::load(
        &reader,
        plan(&reader, &meta, (fx.k, fx.n), 2).unwrap(),
        sim,
        None,
        &mut alloc,
        None,
    )
    .unwrap();
    let direct = CpuSimLinear::from_raw_weg_prm(&weg, &prm, fx.n, fx.k, true, true).unwrap();
    let in_scale = archive.bundles[0].inputs[0].scales[0];
    for x in fx.x_dec.chunks_exact(fx.k).take(fx.rows) {
        let mut q = vec![0i32; 2 * fx.k];
        let dyn_in = quantize_input_dynamic_a16_w6_i32(x, 4000.0, &mut q);
        let mut want = vec![0f32; fx.n];
        direct.run_a16_into(&q, scales, dyn_in / in_scale, &mut want);
        assert!(want.iter().any(|v| *v != 0.0));
        assert_eq!(
            run_all(&mut experts, x, fx.n, None, None),
            [want.clone(), want]
        );
    }
}

/// Each defect is found by the plan, which has no device to allocate from.
#[test]
fn malformed_banks_are_refused_by_the_plan() {
    let check = |what: &str, edit: &dyn Fn(&mut Value, &mut Vec<SynthEntry>), want: &str| {
        let (mut meta, mut entries) = two_group_bank();
        edit(&mut meta, &mut entries);
        let pack = write_pack(&entries);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        let err = plan(&reader, &meta, (K, N), 5)
            .err()
            .unwrap_or_else(|| panic!("{what}: accepted"))
            .to_string();
        assert!(err.contains(want), "{what}: {err}");
    };
    let set = |ptr: &'static str, v: Value| {
        move |m: &mut Value, _: &mut Vec<SynthEntry>| *m.pointer_mut(ptr).unwrap() = v.clone()
    };
    let cut = |name: &'static str| {
        move |_: &mut Value, e: &mut Vec<SynthEntry>| {
            let data = &mut e.iter_mut().find(|e| e.name == name).unwrap().data;
            data.truncate(data.len() - 64);
        }
    };
    let drop = |name: &'static str| {
        move |_: &mut Value, e: &mut Vec<SynthEntry>| e.retain(|e| e.name != name)
    };

    check("dimensions", &set("/k", json!(64)), "expected (128, 512)");
    check(
        "expert past the count",
        &set("/groups/1/expert_ids/0", json!(5)),
        "expert 5 of 5",
    );
    check(
        "expert listed twice",
        &set("/groups/1/expert_ids/0", json!(4)),
        "listed twice",
    );
    check(
        "expert missing",
        &set("/groups/1/expert_ids", json!([3])),
        "expert 1 is missing",
    );
    check(
        "weight width",
        &set("/groups/0/bits", json!(4)),
        "weight byte",
    );
    check(
        "W6 without planes",
        &set("/groups/0/bits", json!(6)),
        "do not match the template",
    );
    check(
        "weights per expert",
        &set("/groups/0/weg_per_expert_bytes/2", json!(64)),
        "template holds 16384 weight bytes in bank 2",
    );
    check(
        "missing bank",
        &set("/groups/0/weg_entries/3", Value::Null),
        "in bank 3",
    );
    check(
        "parameters per expert",
        &set("/groups/0/prm_per_expert_bytes", json!(512)),
        "template holds 4096 parameter bytes",
    );
    check(
        "scales per expert",
        &set("/groups/0/out_scales_per_expert", json!(3)),
        "expected 1 or 512",
    );
    check("short weight slab", &cut("g0_weg_b1"), "g0_weg_b1");
    check("short parameter slab", &cut("g1_prm"), "g1_prm");
    check("short scales", &cut("g1_scales"), "g1_scales");
    check("no weight slab", &drop("g0_weg_b1"), "g0_weg_b1");
    check("no template", &drop("g1_tmpl.mxq"), "g1_tmpl.mxq");
    check(
        "NaN guard",
        &|_, e| {
            let l2 = e.iter_mut().find(|e| e.name == "g0_l2").unwrap();
            l2.data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        },
        "must be finite",
    );
}

/// A stream that keeps a compiled address would use whatever memory is there. Every way of
/// leaving one, in every kind of stream, is refused.
#[test]
fn incomplete_relocations_are_refused() {
    let (meta, entries) = two_group_bank();
    let pack = write_pack(&entries);
    let reader = MxqPackArchive::open(&pack.0).unwrap();
    let mut p = plan(&reader, &meta, (K, N), 5).unwrap();
    let tmpl = &mut p.groups[0].tmpl;
    tmpl.check_relocations().unwrap();
    let n_streams = tmpl.inst_blobs.len();
    assert_eq!((n_streams, tmpl.boot_blobs.len()), (10, 2));

    let mut refused = |what: &str, stream: usize, edit: &dyn Fn(&mut Vec<RelocPatch>)| {
        fn patches(t: &mut ExpertTemplate, stream: usize) -> &mut Vec<RelocPatch> {
            let n = t.inst_blobs.len();
            let reloc = if stream < n {
                &mut t.inst_blobs[stream].reloc
            } else {
                &mut t.boot_blobs[stream - n].reloc
            };
            &mut reloc.as_mut().unwrap().patches
        }
        let saved = patches(tmpl, stream).clone();
        edit(patches(tmpl, stream));
        let err = tmpl
            .check_relocations()
            .err()
            .unwrap_or_else(|| panic!("{what}, stream {stream}: accepted"))
            .to_string();
        *patches(tmpl, stream) = saved;
        err
    };

    // Streams 0 to 3 are local (input, output, four weight banks, parameters), 4 is a controller
    // (four local streams), and the bootstraps come last (one controller each).
    for (stream, count) in [(0, 7), (3, 7), (4, 4), (n_streams, 1), (n_streams + 1, 1)] {
        for i in 0..count {
            refused("patch removed", stream, &|p| {
                assert_eq!(p.len(), count);
                p.remove(i);
            });
            refused("patch base cleared", stream, &|p| p[i].base_addr = 0);
            refused("patch of another address", stream, &|p| {
                p[i].base_addr += 64
            });
            refused("address not patched", stream, &|p| {
                p[i].offset_lists[0].clear()
            });
            refused("bank not patched", stream, &|p| {
                p[i].offset_lists[1].clear();
                p[i].offset_lists[2].clear();
            });
            let err = refused("patched twice", stream, &|p| p.push(p[i].clone()));
            assert!(err.contains("relocated twice"), "{err}");
            let err = refused("past the end", stream, &|p| p[i].offset_lists[0][0] = 512);
            assert!(err.contains("past the end"), "{err}");
        }
    }

    // All streams agree, but nothing moves the parameters.
    let prm = tmpl.prm_compiled;
    tmpl.prm_compiled += 1 << 20;
    assert!(tmpl.check_relocations().is_err());
    tmpl.prm_compiled = tmpl.in_compiled;
    let err = tmpl.check_relocations().unwrap_err().to_string();
    assert!(err.contains("are equal"), "{err}");
    tmpl.prm_compiled = prm;
    tmpl.check_relocations().unwrap();
}

/// Faults that counting the patches of each address does not show, in the template file itself.
#[test]
fn templates_with_a_misplaced_or_unpatched_address_are_refused() {
    let (meta, entries) = two_group_bank();
    let refused_with = |what: &str, why: &str, edit: &dyn Fn(&[u8]) -> Vec<u8>| {
        let (_, mut entries) = two_group_bank();
        let tmpl = entries.iter_mut().find(|e| e.name == "g0_tmpl.mxq");
        let tmpl = tmpl.unwrap();
        tmpl.data = edit(&tmpl.data);
        let pack = write_pack(&entries);
        let reader = MxqPackArchive::open(&pack.0).unwrap();
        let err = plan(&reader, &meta, (K, N), 5).err();
        let err = err
            .unwrap_or_else(|| panic!("{what}: accepted"))
            .to_string();
        assert!(err.contains(why), "{what}: {err}");
    };
    let refused = |what: &str, edit: &dyn Fn(&[u8]) -> Vec<u8>| {
        refused_with(what, "relocation table", edit);
    };
    let pack = write_pack(&entries);
    let reader = MxqPackArchive::open(&pack.0).unwrap();
    assert!(plan(&reader, &meta, (K, N), 5).is_ok());

    refused("patch on the word before the address", &|raw| {
        broken(raw, Fault::WrongWord)
    });
    // Write one word into every local stream: those that load the input address in word 9.
    let set_word = |raw: &[u8], at: usize, word: &dyn Fn(u32) -> (u32, u32)| {
        let archive = MxqArchive::parse(raw).unwrap();
        let input = archive.bundles[0].inputs[0]
            .addr_for_mode(CoreMode::Global8)
            .unwrap() as u32;
        let load = [input.to_le_bytes(), (0x2000_0000u32 | 17).to_le_bytes()].concat();
        let (mut out, mut n) = (raw.to_vec(), 0);
        for blob in &archive.bundles[0].instruction_blobs {
            let code = archive.blob_bytes(blob);
            if code.get(72..80) == Some(&load[..]) {
                let start = code.as_ptr().addr() - raw.as_ptr().addr() + 8 * at;
                let (hi, lo) = word(input);
                out[start..start + 4].copy_from_slice(&lo.to_le_bytes());
                out[start + 4..start + 8].copy_from_slice(&hi.to_le_bytes());
                // The stored checksum follows the block: the sum of its bytes.
                let begin = start - 8 * at;
                let end = begin + code.len();
                let sum: u32 = out[begin..end].iter().map(|&b| u32::from(b)).sum();
                out[end..end + 4].copy_from_slice(&sum.to_le_bytes());
                n += 1;
            }
        }
        assert_eq!(n, 8, "local streams");
        out
    };
    // Word 12 sets a register nothing uses; the transfer of word 13 reads register 17.
    refused("address loaded twice, patched once", &|raw| {
        set_word(raw, 12, &|input| (0x2000_0000 | 17, input))
    });
    // A transfer from card memory with bit 16 set, past the end of the program.
    // Word 12 again, now with an instruction the check does not decode. The tables stay right.
    refused_with("unknown instruction", "cannot follow", &|raw| {
        set_word(raw, 12, &|_| (0x5400_0000, 0))
    });
    refused("unpatched transfer with bit 16 set", &|raw| {
        set_word(raw, 40, &|_| {
            (
                0x0c00_0000 | (17 << 15) | (18 << 3),
                (1 << 29) | (11 << 23) | (1 << 16) | (8 << 8),
            )
        })
    });
}

#[test]
fn unknown_metadata_is_refused() {
    let layer = json!({
        "version": 1, "num_experts": 5, "top_k": 2,
        "moe_intermediate_size": 256, "shared_intermediate_size": 256,
        "routed_scaling_factor": 3.66, "norm_topk_prob": true,
        "scoring": "sigmoid_with_bias_top_k", "activation": {"kind": "swiglu"},
        "up_bank": {"k": 1, "n": 1, "groups": []},
        "down_bank": {"k": 1, "n": 1, "groups": []},
    });
    let parse = |v: Value| serde_json::from_value::<MoeLayerMeta>(v).map(|_| ());
    parse(layer.clone()).unwrap();
    for (key, value) in [
        ("scoring", json!("softmax_top_k")),
        ("activation", json!({"kind": "relu2"})),
        ("activation", json!({"kind": "swiglu", "gate_clamp": 3.0})),
        ("router_temperature", json!(2.0)),
    ] {
        let mut v = layer.clone();
        v[key] = value;
        assert!(parse(v.clone()).is_err(), "{key}: {}", v[key]);
    }
}
