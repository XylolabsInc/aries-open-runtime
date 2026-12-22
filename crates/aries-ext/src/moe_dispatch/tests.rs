// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use aries_ioctl::{CoreSelection, LockCoreMode, MockDevice};
use aries_mxq::RelocPatch;
use serde_json::{Value, json};

use super::*;
use crate::archive::{FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL};
use crate::pack_llm::tests::edit_patches::{Fault, broken};
use crate::pack_llm::tests::{
    W6_FIXTURE_MXQ, synthetic_gemm_params, synthetic_global8_gemm, w6_fixture,
    weight_reading_gemm_hook,
};
use crate::pack_qwen::tests::{SynthEntry, TempPack, write_synthetic_pack_full};
use crate::schema::ArchFamily;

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

fn expert_weights(e: usize) -> Vec<u8> {
    (0..K * N)
        .map(|i| ((i * 7 + e * 31 + i / 97 * (e + 3)) % 251) as u8)
        .collect()
}

/// A bank of 5 experts in two groups, `[4, 0, 2]` and `[3, 1]`, each with its own template.
fn two_group_bank() -> (Value, Vec<SynthEntry>) {
    let bank_bytes = K * N / 4;
    let mut entries = Vec::new();
    let mut groups = Vec::new();
    for (g, ids) in [vec![4usize, 0, 2], vec![3, 1]].into_iter().enumerate() {
        let name = |s: &str| format!("g{g}_{s}");
        // The shift differs between experts: the parameters matter too.
        let prm = |e: usize| synthetic_gemm_params(N, 30 + (e % 2) as u8);
        let tmpl = synthetic_global8_gemm(K, N, &expert_weights(ids[0]), &prm(ids[0]), 0.002);
        entries.push(SynthEntry::mxq(name("tmpl.mxq"), tmpl));
        for b in 0..4 {
            let slab = ids
                .iter()
                .flat_map(|&e| expert_weights(e)[b * bank_bytes..(b + 1) * bank_bytes].to_vec())
                .collect();
            entries.push(SynthEntry::raw_bytes(name(&format!("weg_b{b}")), slab));
        }
        let slab = ids.iter().flat_map(|&e| prm(e)).collect();
        entries.push(SynthEntry::raw_bytes(name("prm"), slab));
        let scales: Vec<f32> = ids
            .iter()
            .flat_map(|&e| (0..N).map(move |i| 0.001 * (1 + e + i % 5) as f32))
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
            "bits": 8,
            "template_mxq": name("tmpl.mxq"),
            "expert_ids": ids,
            "weg_entries": (0..4).map(|b| name(&format!("weg_b{b}"))).collect::<Vec<_>>(),
            "weg_per_expert_bytes": vec![bank_bytes; 4],
            "prm_entry": name("prm"),
            "prm_per_expert_bytes": N / 64 * 512,
            "out_scales_entry": name("scales"),
            "out_scales_per_expert": N,
            "max_w_l2_entry": name("l2"),
        }));
    }
    (json!({"k": K, "n": N, "groups": groups}), entries)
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

/// Run every expert of `bank` on `x`.
fn run_all(
    bank: &MoeExpertBank,
    x: &[f32],
    n: usize,
    dev: Option<&Arc<dyn AriesDevice>>,
    mut io: Option<&mut SharedIoArena>,
) -> Vec<Vec<f32>> {
    (0..bank.expert_map.len())
        .map(|e| {
            let mut y = vec![f32::NAN; n];
            bank.dispatch_expert(e, x, dev, io.as_deref_mut(), 1000, &mut y, &mut 0)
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

    let sim = MoeExpertBank::load(
        &reader,
        plan(&reader, &meta, (K, N), 5).unwrap(),
        &PackBackend::CpuSim,
        None,
        &mut BankAllocator::new(4),
    )
    .unwrap();
    let want = run_all(&sim, &x, N, None, None);
    for a in 0..5 {
        for b in 0..a {
            assert_ne!(want[a], want[b], "experts {a} and {b} must differ");
        }
    }

    for poll in [false, true] {
        let mock = Arc::new(MockDevice::new());
        mock.set_exec_model(std::time::Duration::from_micros(200), true);
        mock.set_compute_hook(weight_reading_gemm_hook());
        let dev: Arc<dyn AriesDevice> = mock.clone();
        dev.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, true, true).unwrap();
        io.set_done_poll(poll);
        let bank = MoeExpertBank::load(
            &reader,
            plan(&reader, &meta, (K, N), 5).unwrap(),
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
        )
        .unwrap();
        // Weights in banks 0 to 3, one stride apart.
        let (group, slot) = bank.expert_map[2];
        assert_eq!((group, slot), (0, 2));
        let ExpertStore::Device(slabs) = &bank.groups[0].store else {
            panic!("device store");
        };
        let (first, third) = (slabs.weg_addrs(0), slabs.weg_addrs(2));
        for b in 0..4 {
            let (first, third) = (first[b].unwrap(), third[b].unwrap());
            assert_eq!((first - ARIES_DRAM_BASE) / BANK_STRIDE, b as u64);
            assert_eq!(third - first, 2 * (K * N / 4) as u64);
        }

        for round in 0..3 {
            let got = run_all(&bank, &x, N, Some(&dev), Some(&mut io));
            assert_eq!(got, want, "poll {poll}, round {round}");
        }
        // One span estimate per group, however many experts ran.
        assert_eq!(io.done_poll_waves(), if poll { 2 } else { 0 });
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
    let experts = MoeExpertBank::load(
        &reader,
        plan(&reader, &meta, (fx.k, fx.n), 2).unwrap(),
        sim,
        None,
        &mut alloc,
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
        assert_eq!(run_all(&experts, x, fx.n, None, None), [want.clone(), want]);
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
