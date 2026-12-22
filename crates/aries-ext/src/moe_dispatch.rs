// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Mixture-of-experts layers whose experts run at run-time DDR offsets.
//!
//! A pack stores one compiled template `.mxq` per group of equal-shaped experts, not one per
//! expert. Next to it are the experts' weights as one contiguous slab per DDR bank and their
//! requantization parameters as one slab in bank 0, both in the order of the group's `expert_ids`.
//! `layer_{l:02}_moe_meta.json` names the entries ([`MoeLayerMeta`]).
//!
//! For each token the host router picks the top-k experts. To run one, the runtime relocates the
//! template's instruction streams to that expert's weight and parameter addresses, writes them
//! (a few KiB) to an instruction slot in bank 0 that the group reuses, and dispatches through the
//! shared I/O arena. No weights are copied after the load.
//!
//! Loading has two steps: [`MoeLayerPlan::read`] checks everything the metadata, the templates and
//! the entry sizes can show without touching the device, and [`MoeLayerDispatch::load`] places the
//! layer. A runner reads the plans of all its layers before it opens the device.

use std::collections::BTreeSet;
use std::sync::Arc;

use aries_ioctl::AriesDevice;
use aries_mxq::{ARIES_DRAM_BASE, ARIES_MAX_DDR_BANKS, BlobKind, CoreMode, MxqArchive, RelocGroup};
use aries_rt::{DdrAllocation, imem_addr_to_core_seq};
use serde::Deserialize;

use crate::archive::{
    FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1, FEATURE_W6_PLANES_V1, MxqPackArchive,
    validate_subgraph_activations,
};
use crate::error::{ExtRuntimeError, Result};
use crate::pack_llm::{
    BANK_STRIDE, BankAllocator, BankWindow, CpuSimLinear, DynamicExpertCall, MlpGateUp,
    PackBackend, ShardedProj, SharedIoArena, apply_prep_inplace, apply_reloc_redirected,
    check_subgraph_decoded, check_subgraph_relocs, checked_dimension, dma_banks,
    fwht_blocks_inplace, has_proj_entry, load_sharded_proj, quantize_input_dynamic_a16_i32,
    quantize_input_dynamic_a16_w6_i32, read_host_f32, read_host_f32_opt, run_sharded_proj,
    select_pack_exec_mode, upload_ddr_init, validate_imem_boots_for_mode, validate_length,
    validate_proj_entry, validate_v8_variants_before_load,
};

/// DDR banks an expert's weights may be spread over.
const MOE_DDR_BANKS: usize = 4;
const SLAB_ALIGN: usize = 64;
/// Bank field of the first DDR bank in a DMA word; lower values are on-chip memory.
const FIRST_DDR_BANK: u8 = 8;
/// Bytes of requantization parameters per 64 output channels.
const PRM_TILE_BYTES: usize = 512;

fn invalid(msg: String) -> ExtRuntimeError {
    ExtRuntimeError::Validation(msg)
}

/// Refusal of a pack entry the runner would otherwise ignore.
pub(crate) fn unused_entry(name: &str) -> ExtRuntimeError {
    invalid(format!(
        "{name}: this runtime does not use this entry; the pack may need a newer one"
    ))
}

fn align_up_64(n: usize) -> usize {
    n.div_ceil(SLAB_ALIGN) * SLAB_ALIGN
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + crate::portable_math::portable_exp_f32(-x))
}

// ============================================================================
// Pack metadata (`layer_{l:02}_moe_meta.json`)
// ============================================================================

/// Expert activation. Only plain SwiGLU (`silu(gate) * up`) is implemented; a pack that names
/// another kind, or adds parameters to this one, is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum MoeActivation {
    #[serde(rename = "swiglu")]
    SwiGlu {},
}

/// Router scoring rule. Only the sigmoid rule is implemented.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RouterScoring {
    /// Select by `sigmoid(logit) + bias`, weight by `sigmoid(logit)`.
    SigmoidWithBiasTopK,
}

/// Experts of one projection that share a width and a template.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoeGroupMeta {
    /// Weight width: 2, 4, 6 (W4 and W2 planes) or 8 bits.
    bits: u8,
    template_mxq: String,
    /// Expert held by each slot of the slabs.
    expert_ids: Vec<usize>,
    /// Weight slab entry of each bank (`null` for a bank the template does not use).
    weg_entries: [Option<String>; MOE_DDR_BANKS],
    weg_per_expert_bytes: [usize; MOE_DDR_BANKS],
    prm_entry: String,
    prm_per_expert_bytes: usize,
    /// `f32` output scales, `out_scales_per_expert` per slot.
    out_scales_entry: String,
    out_scales_per_expert: usize,
    /// One `f32` per slot: the largest weight-row norm, which bounds the 16-bit input scale.
    max_w_l2_entry: String,
}

/// One projection (`k` inputs, `n` outputs) of every expert.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoeBankMeta {
    k: usize,
    n: usize,
    groups: Vec<MoeGroupMeta>,
}

/// Contents of `layer_{l:02}_moe_meta.json`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MoeLayerMeta {
    version: u32,
    num_experts: usize,
    top_k: usize,
    moe_intermediate_size: usize,
    shared_intermediate_size: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    #[allow(dead_code)] // One rule so far; parsing it refuses the others.
    scoring: RouterScoring,
    #[allow(dead_code)] // One kind so far; parsing it refuses the others.
    activation: MoeActivation,
    up_bank: MoeBankMeta,
    down_bank: MoeBankMeta,
}

/// Sizes the model config gives for its MoE layers, which the layer metadata must repeat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MoeDims {
    pub(crate) hidden: usize,
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) inter: usize,
    pub(crate) shared_inter: usize,
}

// ============================================================================
// Host router
// ============================================================================

/// Host router: `hidden[H]` to the top-k `(expert id, weight)` pairs.
#[derive(Debug, Clone)]
struct MoeRouter {
    /// Row-major `[num_experts, hidden_size]`.
    weight: Vec<f32>,
    /// Added to the scores for the selection only.
    bias: Option<Vec<f32>>,
    hidden_size: usize,
    num_experts: usize,
    top_k: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
}

impl MoeRouter {
    fn new(
        name: &str,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        dims: MoeDims,
        routed_scaling_factor: f32,
        norm_topk_prob: bool,
    ) -> Result<Self> {
        let MoeDims {
            hidden,
            num_experts,
            top_k,
            ..
        } = dims;
        if hidden == 0 || num_experts == 0 || top_k == 0 || top_k > num_experts {
            return Err(invalid(format!(
                "{name}: invalid router dimensions (hidden {hidden}, experts {num_experts}, top-k {top_k})"
            )));
        }
        if !(routed_scaling_factor.is_finite() && routed_scaling_factor > 0.0) {
            return Err(invalid(format!(
                "{name}: routed_scaling_factor {routed_scaling_factor} must be finite and positive"
            )));
        }
        let expected = checked_dimension(num_experts.checked_mul(hidden), name)?;
        validate_length(name, "element", weight.len(), expected)?;
        if let Some(ref b) = bias {
            validate_length(&format!("{name} bias"), "element", b.len(), num_experts)?;
        }
        Ok(Self {
            weight,
            bias,
            hidden_size: hidden,
            num_experts,
            top_k,
            routed_scaling_factor,
            norm_topk_prob,
        })
    }

    /// Write the selected `(expert id, weight)` pairs for `x[H]` to `out`, best first. Equal
    /// scores go to the lower expert id.
    fn route_into(&self, x: &[f32], out: &mut Vec<(usize, f32)>) {
        let h = self.hidden_size;
        let x_h = &x[..h];
        let mut scored: Vec<(usize, f32, f32)> = Vec::with_capacity(self.num_experts);
        for (e, row) in self.weight.chunks_exact(h).enumerate() {
            let s = sigmoid_f32(crate::host_simd::dot_f32(x_h, row));
            let sel = s + self.bias.as_ref().map_or(0.0, |b| b[e]);
            scored.push((e, sel, s));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(self.top_k);
        let denom: f32 = if self.norm_topk_prob {
            scored.iter().map(|(_, _, w)| *w).sum::<f32>().max(1e-20)
        } else {
            1.0
        };
        out.clear();
        for (eid, _, w) in scored {
            out.push((eid, (w / denom) * self.routed_scaling_factor));
        }
    }
}

// ============================================================================
// Host-side plans, checked before any device memory is allocated
// ============================================================================

struct TemplateInstBlob {
    compiled_addr: u64,
    slot_offset: u64,
    raw: Vec<u8>,
    reloc: Option<RelocGroup>,
}

struct TemplateBootBlob {
    core_seq: usize,
    raw: Vec<u8>,
    reloc: Option<RelocGroup>,
}

/// The parts of a group's template `.mxq` that a dispatch needs.
struct ExpertTemplate {
    name: String,
    exec_mode: CoreMode,
    k: usize,
    n: usize,
    in_is_16: bool,
    out_is_16: bool,
    w6: bool,
    in_bytes: usize,
    out_bytes: usize,
    in_scale: f32,
    in_compiled: u64,
    out_compiled: u64,
    weg_compiled: [Option<u64>; MOE_DDR_BANKS],
    prm_compiled: u64,
    inst_blobs: Vec<TemplateInstBlob>,
    /// Bytes of the group's instruction slot (`0` when the template keeps no code in DDR).
    inst_bytes: u64,
    boot_blobs: Vec<TemplateBootBlob>,
}

impl ExpertTemplate {
    fn read(reader: &MxqPackArchive, meta: &MoeGroupMeta, k: usize, n: usize) -> Result<Self> {
        let name = meta.template_mxq.as_str();
        let raw = reader.read_entry(name)?;
        let archive = MxqArchive::parse(&raw)?;
        archive.verify_checksums()?;
        validate_subgraph_activations(
            name,
            &archive,
            reader.has_required_feature(FEATURE_A16_S8S8_V1),
            reader.has_required_feature(FEATURE_BATCHED_GEMM_V1),
            reader.has_required_feature(FEATURE_W6_PLANES_V1),
        )?;
        let bundle = archive
            .bundles
            .first()
            .ok_or_else(|| invalid(format!("{name}: empty bundle")))?;
        let exec_mode = select_pack_exec_mode(&archive);
        // The rules for every subgraph, then the ones for experts in `check_relocations`.
        check_subgraph_relocs(name, &archive, exec_mode)?;
        check_subgraph_decoded(name, &archive, exec_mode)?;
        let in_is_16 = archive.graph.in_act_bits == 16;
        let out_is_16 = archive.graph.out_act_bits == 16;
        let w6 = archive.graph.w6_planes.is_some();
        if w6 && !in_is_16 {
            return Err(invalid(format!("{name}: W6 template needs 16-bit inputs")));
        }

        let in_desc = bundle
            .inputs
            .first()
            .ok_or_else(|| invalid(format!("{name}: no inputs")))?;
        let out_desc = bundle
            .outputs
            .first()
            .ok_or_else(|| invalid(format!("{name}: no outputs")))?;
        let k_dev = if w6 { 2 * k } else { k };
        for (what, desc, want) in [("input", in_desc, k_dev), ("output", out_desc, n)] {
            if desc.checked_logical_elements() != Some(want)
                || desc.checked_padded_elements().is_none_or(|p| p < want)
            {
                return Err(invalid(format!(
                    "{name}: template {what} shape {:?} does not hold {want} elements",
                    desc.logical_shape
                )));
            }
        }
        let in_bytes = if in_is_16 {
            in_desc
                .padded_elements()
                .max(k.div_ceil(64) * 128 * if w6 { 2 } else { 1 })
        } else {
            in_desc.logical_elements().max(k)
        };
        let out_bytes = if out_is_16 {
            out_desc.padded_elements().max(n.div_ceil(64) * 128)
        } else {
            out_desc.logical_elements().max(n)
        };
        let in_compiled = in_desc.addr_for_mode(exec_mode).unwrap_or(ARIES_DRAM_BASE);
        let out_compiled = out_desc.addr_for_mode(exec_mode).unwrap_or(ARIES_DRAM_BASE);

        let variant = if bundle.instruction_blobs.is_empty() {
            None
        } else if bundle.variant_tables.is_empty() {
            Some(0)
        } else {
            let v = archive.select_variant(exec_mode, 1, 0).ok_or_else(|| {
                invalid(format!("{name}: no one-row variant for mode {exec_mode:?}"))
            })?;
            Some(v.variant_idx)
        };
        let decode_mode = validate_v8_variants_before_load(
            name,
            &archive,
            bundle,
            exec_mode,
            variant,
            in_compiled,
            out_compiled,
            in_bytes,
            out_bytes,
        )?;
        if decode_mode != exec_mode {
            return Err(invalid(format!(
                "{name}: expert templates must decode in {exec_mode:?}, got {decode_mode:?}"
            )));
        }

        // Compiled bases of the weights in each bank and of the parameters. One slab redirect
        // covers one blob, so a second blob in a bank could not be relocated.
        let mut weg_compiled: [Option<u64>; MOE_DDR_BANKS] = [None; MOE_DDR_BANKS];
        let mut prm_compiled: Option<u64> = None;
        for blob in &bundle.static_blobs {
            let Some(addr) = blob
                .addr_for_mode(exec_mode)
                .filter(|&a| a >= ARIES_DRAM_BASE)
            else {
                continue;
            };
            match blob.kind {
                BlobKind::Weights => {
                    let bank = ((addr - ARIES_DRAM_BASE) / BANK_STRIDE) as usize;
                    let slot = weg_compiled
                        .get_mut(bank)
                        .filter(|slot| slot.is_none())
                        .ok_or_else(|| {
                            invalid(format!(
                                "{name}: more than one weight blob in bank {bank}, or a bank past {MOE_DDR_BANKS}"
                            ))
                        })?;
                    *slot = Some(addr);
                    let want = meta.weg_per_expert_bytes[bank];
                    if blob.data_len != want || meta.weg_entries[bank].is_none() {
                        return Err(invalid(format!(
                            "{name}: template holds {} weight bytes in bank {bank}, the metadata {want} per expert",
                            blob.data_len
                        )));
                    }
                }
                BlobKind::Descriptor => {
                    if prm_compiled.replace(addr).is_some() {
                        return Err(invalid(format!("{name}: more than one parameter blob")));
                    }
                    if blob.data_len != meta.prm_per_expert_bytes {
                        return Err(invalid(format!(
                            "{name}: template holds {} parameter bytes, the metadata {} per expert",
                            blob.data_len, meta.prm_per_expert_bytes
                        )));
                    }
                }
                _ => {}
            }
        }
        for (bank, addr) in weg_compiled.iter().enumerate() {
            if addr.is_none()
                && (meta.weg_entries[bank].is_some() || meta.weg_per_expert_bytes[bank] != 0)
            {
                return Err(invalid(format!(
                    "{name}: the metadata has weights in bank {bank}, the template none"
                )));
            }
        }
        let prm_compiled =
            prm_compiled.ok_or_else(|| invalid(format!("{name}: no parameter blob")))?;

        let find_reloc = |blob: &aries_mxq::BlobDesc, target_addr: u64| -> Option<RelocGroup> {
            blob.inline_reloc.clone().or_else(|| {
                bundle
                    .reloc_groups
                    .iter()
                    .find(|rg| rg.target_blobs.iter().any(|tb| tb.blob_addr == target_addr))
                    .cloned()
            })
        };
        let mut inst_blobs: Vec<TemplateInstBlob> = Vec::new();
        let mut boot_blobs: Vec<TemplateBootBlob> = Vec::new();
        let mut inst_bytes = 0u64;
        let one_row_blobs = bundle
            .instruction_blobs
            .iter()
            .filter(|b| variant.is_some_and(|vid| b.variant_id.is_none_or(|bvid| bvid == vid)));
        for blob in bundle.static_blobs.iter().chain(one_row_blobs) {
            let raw = archive.blob_bytes(blob);
            for target_addr in blob.addrs_for_mode(exec_mode) {
                if blob.kind == BlobKind::Instruction && target_addr >= ARIES_DRAM_BASE {
                    inst_blobs.push(TemplateInstBlob {
                        compiled_addr: target_addr,
                        slot_offset: inst_bytes,
                        raw: raw.to_vec(),
                        reloc: find_reloc(blob, target_addr),
                    });
                    inst_bytes += align_up_64(raw.len()) as u64;
                } else if blob.kind == BlobKind::ImemBootstrap && target_addr < ARIES_DRAM_BASE {
                    let core_seq = imem_addr_to_core_seq(target_addr).ok_or_else(|| {
                        invalid(format!(
                            "{name}: unrecognized IMEM bootstrap address 0x{target_addr:010x}"
                        ))
                    })?;
                    if boot_blobs.iter().any(|b| b.core_seq == core_seq) {
                        return Err(invalid(format!(
                            "{name}: duplicate IMEM bootstrap for core seq {core_seq}"
                        )));
                    }
                    let mut raw = raw.to_vec();
                    if raw.len() == 128 && raw[72..].iter().all(|&b| b == 0) {
                        raw.truncate(72);
                    }
                    boot_blobs.push(TemplateBootBlob {
                        core_seq,
                        raw,
                        reloc: find_reloc(blob, target_addr),
                    });
                }
            }
        }
        boot_blobs.sort_by_key(|b| b.core_seq);

        let tmpl = Self {
            name: name.to_owned(),
            exec_mode,
            k,
            n,
            in_is_16,
            out_is_16,
            w6,
            in_bytes,
            out_bytes,
            in_scale: in_desc.scales.first().copied().unwrap_or(1.0),
            in_compiled,
            out_compiled,
            weg_compiled,
            prm_compiled,
            inst_blobs,
            inst_bytes,
            boot_blobs,
        };
        tmpl.check_relocations()?;
        let boots: Vec<(usize, Vec<u8>)> = tmpl
            .boot_blobs
            .iter()
            .map(|b| (b.core_seq, b.raw.clone()))
            .collect();
        validate_imem_boots_for_mode(name, exec_mode, &boots)?;
        Ok(tmpl)
    }

    /// Refuse a template that a dispatch could not move completely. A compiled address left in a
    /// relocated stream reads or writes whatever memory is there, so:
    ///
    /// - the addresses [`Self::redirects`] moves are distinct, and each is patched somewhere;
    /// - a patch moves one of those addresses, and patches both the address word and the bank
    ///   field of the DMA word that uses it;
    /// - every DMA word with a DDR side has its bank field patched;
    /// - no word is patched twice, and none lies past the end of its stream.
    ///
    /// [`check_subgraph_relocs`] runs first and follows the registers: a patch on a word that is not
    /// an address, or an address loaded a second time without a patch, is refused there.
    fn check_relocations(&self) -> Result<()> {
        let name = &self.name;
        let sources: Vec<u64> = self
            .redirects(0, 0, &[Some(0); MOE_DDR_BANKS], 0, 0)
            .iter()
            .map(|&(src, _)| src)
            .collect();
        let mut unpatched: BTreeSet<u64> = sources.iter().copied().collect();
        if unpatched.len() != sources.len() {
            return Err(invalid(format!(
                "{name}: two of the input, output, weight, parameter and instruction addresses are equal"
            )));
        }
        let blobs = self
            .inst_blobs
            .iter()
            .map(|b| (&b.raw, &b.reloc))
            .chain(self.boot_blobs.iter().map(|b| (&b.raw, &b.reloc)));
        for (raw, reloc) in blobs {
            let words = raw.as_chunks::<8>().0;
            // Patched words: the address words, then the source and destination bank fields.
            let mut patched: [BTreeSet<u32>; 3] = Default::default();
            for patch in reloc.iter().flat_map(|rg| &rg.patches) {
                let base = patch.base_addr;
                if base < ARIES_DRAM_BASE || !sources.contains(&base) {
                    return Err(invalid(format!(
                        "{name}: relocation base 0x{base:010x} is not an input, output, weight, parameter or instruction address"
                    )));
                }
                let [address, source_bank, dest_bank] = &patch.offset_lists;
                if address.is_empty() || (source_bank.is_empty() && dest_bank.is_empty()) {
                    return Err(invalid(format!(
                        "{name}: relocation of 0x{base:010x} patches only its address or only its bank"
                    )));
                }
                for (seen, list) in patched.iter_mut().zip(&patch.offset_lists) {
                    for &w in list {
                        if w as usize >= words.len() {
                            return Err(invalid(format!(
                                "{name}: relocation of word {w} is past the end of a {}-word stream",
                                words.len()
                            )));
                        }
                        if !seen.insert(w) {
                            return Err(invalid(format!("{name}: word {w} is relocated twice")));
                        }
                    }
                }
                unpatched.remove(&base);
            }
            for (w, word) in words.iter().enumerate() {
                let [lo, hi] = [0, 4].map(|at| {
                    u32::from_le_bytes([word[at], word[at + 1], word[at + 2], word[at + 3]])
                });
                let Some((src, dst)) = dma_banks(hi, lo) else {
                    continue;
                };
                let w = w as u32;
                if (src >= FIRST_DDR_BANK && !patched[1].contains(&w))
                    || (dst >= FIRST_DDR_BANK && !patched[2].contains(&w))
                {
                    return Err(invalid(format!(
                        "{name}: DMA word {w} uses a DDR address that is not relocated"
                    )));
                }
            }
        }
        if let Some(addr) = unpatched.first() {
            return Err(invalid(format!(
                "{name}: no stream relocates address 0x{addr:010x}"
            )));
        }
        Ok(())
    }

    /// `(compiled base, run-time base)` pairs, matched in this order.
    fn redirects(
        &self,
        in_phy: u64,
        out_phy: u64,
        weg: &[Option<u64>; MOE_DDR_BANKS],
        prm: u64,
        inst_base: u64,
    ) -> Vec<(u64, u64)> {
        let mut r = Vec::with_capacity(3 + MOE_DDR_BANKS + self.inst_blobs.len());
        r.push((self.in_compiled, in_phy));
        r.push((self.out_compiled, out_phy));
        for (compiled, placed) in self.weg_compiled.iter().zip(weg) {
            if let (Some(c), Some(p)) = (compiled, placed) {
                r.push((*c, *p));
            }
        }
        r.push((self.prm_compiled, prm));
        for ib in &self.inst_blobs {
            r.push((ib.compiled_addr, inst_base + ib.slot_offset));
        }
        r
    }
}

/// One group, checked against its template and the sizes of its slab entries.
struct GroupPlan {
    meta: MoeGroupMeta,
    tmpl: ExpertTemplate,
    out_scales: Vec<f32>,
    max_w_l2: Vec<f32>,
}

impl GroupPlan {
    fn read(reader: &MxqPackArchive, meta: MoeGroupMeta, k: usize, n: usize) -> Result<Self> {
        let name = meta.template_mxq.clone();
        let slots = meta.expert_ids.len();
        if slots == 0 {
            return Err(invalid(format!("{name}: group has no experts")));
        }
        let tmpl = ExpertTemplate::read(reader, &meta, k, n)?;

        if !matches!(meta.bits, 2 | 4 | 6 | 8) || (meta.bits == 6) != tmpl.w6 {
            return Err(invalid(format!(
                "{name}: {} bit weights do not match the template (W6 planes: {})",
                meta.bits, tmpl.w6
            )));
        }
        let weights: usize = meta.weg_per_expert_bytes.iter().sum();
        let want = checked_dimension(
            k.div_ceil(64)
                .checked_mul(n.div_ceil(64))
                .and_then(|tiles| tiles.checked_mul(512 * usize::from(meta.bits))),
            &name,
        )?;
        validate_length(&name, "weight byte", weights, want)?;
        let want = n.div_ceil(64) * PRM_TILE_BYTES;
        if meta.prm_per_expert_bytes < want {
            return Err(invalid(format!(
                "{name}: {} parameter bytes per expert, need {want} for {n} outputs",
                meta.prm_per_expert_bytes
            )));
        }

        let slabs = meta
            .weg_entries
            .iter()
            .zip(meta.weg_per_expert_bytes)
            .filter_map(|(entry, per)| entry.as_ref().map(|e| (e, per)))
            .chain([(&meta.prm_entry, meta.prm_per_expert_bytes)]);
        for (entry, per) in slabs {
            let raw_len = reader
                .manifest()
                .find_entry(entry)
                .ok_or_else(|| ExtRuntimeError::EntryNotFound(entry.clone()))?
                .raw_len;
            let want = checked_dimension(slots.checked_mul(per), entry)?;
            validate_length(
                entry,
                "byte",
                usize::try_from(raw_len).unwrap_or(usize::MAX),
                want,
            )?;
        }

        if meta.out_scales_per_expert != 1 && meta.out_scales_per_expert != n {
            return Err(invalid(format!(
                "{name}: {} output scales per expert, expected 1 or {n}",
                meta.out_scales_per_expert
            )));
        }
        let scales = |entry: &str, per: usize| -> Result<Vec<f32>> {
            let v = read_host_f32(reader, entry)?;
            let want = checked_dimension(slots.checked_mul(per), entry)?;
            validate_length(entry, "element", v.len(), want)?;
            if v.iter().any(|x| !x.is_finite() || *x < 0.0) {
                return Err(invalid(format!(
                    "{entry}: values must be finite and not negative"
                )));
            }
            Ok(v)
        };
        let out_scales = scales(&meta.out_scales_entry, meta.out_scales_per_expert)?;
        let max_w_l2 = scales(&meta.max_w_l2_entry, 1)?;
        // 0 would turn off the guard that keeps the accumulator from overflowing.
        if tmpl.in_is_16 && max_w_l2.contains(&0.0) {
            return Err(invalid(format!(
                "{}: weight norms must be positive",
                meta.max_w_l2_entry
            )));
        }
        Ok(Self {
            meta,
            tmpl,
            out_scales,
            max_w_l2,
        })
    }
}

struct BankPlan {
    groups: Vec<GroupPlan>,
    /// `(group, slot)` of each expert.
    expert_map: Vec<(usize, usize)>,
}

impl BankPlan {
    fn read(
        reader: &MxqPackArchive,
        what: &str,
        meta: MoeBankMeta,
        (k, n): (usize, usize),
        num_experts: usize,
    ) -> Result<Self> {
        if (meta.k, meta.n) != (k, n) {
            return Err(invalid(format!(
                "{what}: dimensions ({}, {}), expected ({k}, {n})",
                meta.k, meta.n
            )));
        }
        let mut map: Vec<Option<(usize, usize)>> = vec![None; num_experts];
        for (g, group) in meta.groups.iter().enumerate() {
            for (slot, &eid) in group.expert_ids.iter().enumerate() {
                let entry = map.get_mut(eid).ok_or_else(|| {
                    invalid(format!("{what}: expert {eid} of {num_experts} experts"))
                })?;
                if entry.replace((g, slot)).is_some() {
                    return Err(invalid(format!("{what}: expert {eid} is listed twice")));
                }
            }
        }
        let expert_map = map
            .into_iter()
            .enumerate()
            .map(|(eid, e)| e.ok_or_else(|| invalid(format!("{what}: expert {eid} is missing"))))
            .collect::<Result<_>>()?;
        let groups = meta
            .groups
            .into_iter()
            .map(|g| GroupPlan::read(reader, g, k, n))
            .collect::<Result<_>>()?;
        Ok(Self { groups, expert_map })
    }
}

/// One MoE layer read and checked on the host. See [`MoeLayerDispatch::load`].
pub(crate) struct MoeLayerPlan {
    prefix: String,
    dims: MoeDims,
    router: MoeRouter,
    shared_down_smooth_inv: Option<Vec<f32>>,
    up: BankPlan,
    down: BankPlan,
}

impl MoeLayerPlan {
    /// Read and check layer `layer_idx`. Touches no device; weight and parameter slabs are
    /// checked by size only and read when the layer is placed.
    pub(crate) fn read(reader: &MxqPackArchive, layer_idx: usize, dims: MoeDims) -> Result<Self> {
        let prefix = format!("layer_{layer_idx:02}");
        let meta_name = format!("{prefix}_moe_meta.json");
        let meta: MoeLayerMeta = serde_json::from_slice(&reader.read_entry(&meta_name)?)
            .map_err(|e| invalid(format!("{meta_name}: {e}")))?;
        if meta.version != 1 {
            return Err(invalid(format!(
                "{meta_name}: unsupported version {}",
                meta.version
            )));
        }
        let got = MoeDims {
            hidden: dims.hidden,
            num_experts: meta.num_experts,
            top_k: meta.top_k,
            inter: meta.moe_intermediate_size,
            shared_inter: meta.shared_intermediate_size,
        };
        if got != dims {
            return Err(invalid(format!(
                "{meta_name}: {got:?} does not match the model config {dims:?}"
            )));
        }

        let router_name = format!("{prefix}_moe_router_w");
        let router_bias_name = format!("{prefix}_moe_router_bias");
        let router = MoeRouter::new(
            &router_name,
            read_host_f32(reader, &router_name)?,
            read_host_f32_opt(reader, &router_bias_name)?,
            dims,
            meta.routed_scaling_factor,
            meta.norm_topk_prob,
        )?;

        let groups = || meta.up_bank.groups.iter().chain(&meta.down_bank.groups);
        let used: BTreeSet<&str> = groups()
            .flat_map(|g| {
                g.weg_entries.iter().flatten().chain([
                    &g.template_mxq,
                    &g.prm_entry,
                    &g.out_scales_entry,
                    &g.max_w_l2_entry,
                ])
            })
            .chain([&meta_name, &router_name, &router_bias_name])
            .map(String::as_str)
            .collect();
        let moe_prefix = format!("{prefix}_moe_");
        if let Some(entry) = reader
            .manifest()
            .entries
            .iter()
            .find(|e| e.name.starts_with(&moe_prefix) && !used.contains(e.name.as_str()))
        {
            return Err(unused_entry(&entry.name));
        }

        let (h, si) = (dims.hidden, dims.shared_inter);
        let fused = format!("{prefix}_shared_gate_up_proj");
        if has_proj_entry(reader, &fused) {
            validate_proj_entry(reader, &fused, h, 2 * si)?;
        } else {
            validate_proj_entry(reader, &format!("{prefix}_shared_gate_proj"), h, si)?;
            validate_proj_entry(reader, &format!("{prefix}_shared_up_proj"), h, si)?;
        }
        validate_proj_entry(reader, &format!("{prefix}_shared_down_proj"), si, h)?;
        let smooth = format!("{prefix}_shared_down_in_smooth_inv");
        let shared_down_smooth_inv = read_host_f32_opt(reader, &smooth)?;
        if let Some(ref s) = shared_down_smooth_inv {
            validate_length(&smooth, "element", s.len(), si)?;
        }

        let up = BankPlan::read(
            reader,
            &format!("{meta_name} up_bank"),
            meta.up_bank,
            (h, 2 * dims.inter),
            dims.num_experts,
        )?;
        let down = BankPlan::read(
            reader,
            &format!("{meta_name} down_bank"),
            meta.down_bank,
            (dims.inter, h),
            dims.num_experts,
        )?;
        Ok(Self {
            prefix,
            dims,
            router,
            shared_down_smooth_inv,
            up,
            down,
        })
    }

    /// Whether `suffix` of `layer_{l:02}_{suffix}` can belong to a MoE layer. [`Self::read`] checks
    /// the `moe_` entries against the names the metadata lists.
    pub(crate) fn reads_entry(suffix: &str) -> bool {
        matches!(
            suffix,
            "shared_gate_up_proj"
                | "shared_gate_proj"
                | "shared_up_proj"
                | "shared_down_proj"
                | "shared_down_in_smooth_inv"
        ) || suffix.starts_with("moe_")
    }

    /// `(routed_scaling_factor, norm_topk_prob)` of the router.
    pub(crate) fn routing(&self) -> (f32, bool) {
        (
            self.router.routed_scaling_factor,
            self.router.norm_topk_prob,
        )
    }

    /// Largest `(input, output)` transfer of any expert dispatch.
    pub(crate) fn max_io_bytes(&self) -> (usize, usize) {
        let groups = || self.up.groups.iter().chain(&self.down.groups);
        (
            groups().map(|g| g.tmpl.in_bytes).max().unwrap_or(0),
            groups().map(|g| g.tmpl.out_bytes).max().unwrap_or(0),
        )
    }
}

// ============================================================================
// Loaded experts
// ============================================================================

/// Device placement of one group.
struct ExpertSlabs {
    weg: [Option<DdrAllocation>; MOE_DDR_BANKS],
    weg_strides: [u64; MOE_DDR_BANKS],
    prm: DdrAllocation,
    prm_stride: u64,
    inst: Option<DdrAllocation>,
}

impl ExpertSlabs {
    /// Weight address of `slot` in every bank the group uses.
    fn weg_addrs(&self, slot: usize) -> [Option<u64>; MOE_DDR_BANKS] {
        std::array::from_fn(|b| {
            self.weg[b]
                .as_ref()
                .map(|s| s.phy_addr() + slot as u64 * self.weg_strides[b])
        })
    }

    fn prm_addr(&self, slot: usize) -> u64 {
        self.prm.phy_addr() + slot as u64 * self.prm_stride
    }
}

enum ExpertStore {
    CpuSim(Vec<CpuSimLinear>),
    Device(Box<ExpertSlabs>),
}

struct MoeExpertGroup {
    tmpl: ExpertTemplate,
    out_scales: Vec<f32>,
    out_scales_per_expert: usize,
    max_w_l2: Vec<f32>,
    store: ExpertStore,
}

/// Allocate one slab of `slots` items of `per` bytes in `bank`, each at a 64-byte boundary, and
/// upload `bytes` (packed without gaps). Returns the slab and its stride.
fn place_slab(
    dev: &Arc<dyn AriesDevice>,
    alloc: &mut BankAllocator,
    bank: usize,
    slots: usize,
    per: usize,
    bytes: &[u8],
) -> Result<(DdrAllocation, u64)> {
    let stride = align_up_64(per);
    let total = checked_dimension(slots.checked_mul(stride), "MoE slab")?;
    let slab = alloc.alloc_in_bank(dev, bank, total as u64)?;
    if stride == per {
        upload_ddr_init(dev.as_ref(), slab.phy_addr(), bytes)?;
    } else {
        let mut padded = vec![0u8; total];
        for (dst, src) in padded.chunks_exact_mut(stride).zip(bytes.chunks_exact(per)) {
            dst[..per].copy_from_slice(src);
        }
        upload_ddr_init(dev.as_ref(), slab.phy_addr(), &padded)?;
    }
    Ok((slab, stride as u64))
}

impl MoeExpertGroup {
    fn load(
        reader: &MxqPackArchive,
        plan: GroupPlan,
        backend: &PackBackend,
        dev: Option<&Arc<dyn AriesDevice>>,
        alloc: &mut BankAllocator,
    ) -> Result<Self> {
        let GroupPlan {
            meta,
            tmpl,
            out_scales,
            max_w_l2,
        } = plan;
        let slots = meta.expert_ids.len();
        let mut weg: [Option<Vec<u8>>; MOE_DDR_BANKS] = [const { None }; MOE_DDR_BANKS];
        for (bytes, entry) in weg.iter_mut().zip(&meta.weg_entries) {
            if let Some(entry) = entry {
                *bytes = Some(reader.read_entry(entry)?);
            }
        }
        let prm = reader.read_entry(&meta.prm_entry)?;

        let store = if matches!(backend, PackBackend::CpuSim) {
            let mut experts = Vec::with_capacity(slots);
            let mut one = Vec::with_capacity(meta.weg_per_expert_bytes.iter().sum());
            for (slot, prm) in prm.chunks_exact(meta.prm_per_expert_bytes).enumerate() {
                one.clear();
                for (bytes, per) in weg.iter().zip(meta.weg_per_expert_bytes) {
                    if let Some(bytes) = bytes {
                        one.extend_from_slice(&bytes[slot * per..(slot + 1) * per]);
                    }
                }
                experts.push(CpuSimLinear::from_raw_weg_prm(
                    &one,
                    prm,
                    tmpl.n,
                    tmpl.k,
                    tmpl.out_is_16,
                    tmpl.w6,
                )?);
            }
            ExpertStore::CpuSim(experts)
        } else {
            let dev = dev.ok_or_else(|| invalid("no device".into()))?;
            let mut slabs: [Option<DdrAllocation>; MOE_DDR_BANKS] = [const { None }; MOE_DDR_BANKS];
            let mut weg_strides = [0u64; MOE_DDR_BANKS];
            for (bank, bytes) in weg.iter().enumerate() {
                if let Some(bytes) = bytes {
                    let per = meta.weg_per_expert_bytes[bank];
                    let (slab, stride) = place_slab(dev, alloc, bank, slots, per, bytes)?;
                    slabs[bank] = Some(slab);
                    weg_strides[bank] = stride;
                }
            }
            let (prm, prm_stride) =
                place_slab(dev, alloc, 0, slots, meta.prm_per_expert_bytes, &prm)?;
            let inst = if tmpl.inst_bytes > 0 {
                Some(alloc.alloc_in_bank(dev, 0, tmpl.inst_bytes)?)
            } else {
                None
            };
            ExpertStore::Device(Box::new(ExpertSlabs {
                weg: slabs,
                weg_strides,
                prm,
                prm_stride,
                inst,
            }))
        };
        Ok(Self {
            tmpl,
            out_scales,
            out_scales_per_expert: meta.out_scales_per_expert,
            max_w_l2,
            store,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_slot(
        &self,
        slot: usize,
        x: &[f32],
        dev: Option<&Arc<dyn AriesDevice>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
    ) -> Result<()> {
        let t = &self.tmpl;
        let per = self.out_scales_per_expert;
        let out_scales = &self.out_scales[slot * per..(slot + 1) * per];
        let max_w_l2 = self.max_w_l2[slot];
        let slabs = match &self.store {
            ExpertStore::CpuSim(experts) => {
                let sim = &experts[slot];
                let x = &x[..t.k];
                let dst = &mut dst[..t.n];
                let in_scale = t.in_scale.max(1e-12);
                if t.in_is_16 {
                    let mut q = vec![0i32; if t.w6 { 2 * t.k } else { t.k }];
                    let dyn_in = if t.w6 {
                        quantize_input_dynamic_a16_w6_i32(x, max_w_l2, &mut q)
                    } else {
                        quantize_input_dynamic_a16_i32(x, max_w_l2, &mut q)
                    };
                    sim.run_a16_into(&q, out_scales, dyn_in / in_scale, dst);
                } else {
                    let mut q = vec![0u8; t.k];
                    let dyn_in = (crate::host_simd::amax_f32(x) / 127.0).max(1e-7);
                    crate::host_simd::quantize_a8_into(x, 1.0 / dyn_in, &mut q);
                    let q: Vec<i8> = q.into_iter().map(|b| b as i8).collect();
                    sim.run_i8_into(&q, out_scales, dyn_in / in_scale, dst);
                }
                return Ok(());
            }
            ExpertStore::Device(slabs) => slabs,
        };

        let dev = dev.ok_or_else(|| invalid("no device".into()))?;
        let io = io.ok_or_else(|| invalid("no shared I/O arena".into()))?;
        let (in_phy, out_phy) = io.phys();
        let inst_base = slabs.inst.as_ref().map_or(0, DdrAllocation::phy_addr);
        let redirects = t.redirects(
            in_phy,
            out_phy,
            &slabs.weg_addrs(slot),
            slabs.prm_addr(slot),
            inst_base,
        );
        let no_windows: [Option<BankWindow>; ARIES_MAX_DDR_BANKS] = [None; ARIES_MAX_DDR_BANKS];
        let relocate = |raw: &[u8], reloc: &Option<RelocGroup>| -> Result<Vec<u8>> {
            let mut patched = raw.to_vec();
            if let Some(rg) = reloc {
                apply_reloc_redirected(&mut patched, rg, &no_windows, &redirects)?;
            }
            Ok(patched)
        };
        let streams = t
            .inst_blobs
            .iter()
            .map(|b| Ok((inst_base + b.slot_offset, relocate(&b.raw, &b.reloc)?)))
            .collect::<Result<Vec<_>>>()?;
        let boots = t
            .boot_blobs
            .iter()
            .map(|b| Ok((b.core_seq, relocate(&b.raw, &b.reloc)?)))
            .collect::<Result<Vec<_>>>()?;
        let call = DynamicExpertCall {
            name: &t.name,
            // The group stays where it is while the model is loaded, so its address identifies
            // the wave to the done-poll span estimate.
            wave_key: std::ptr::from_ref(self) as usize,
            exec_mode: t.exec_mode,
            streams: &streams,
            imem_boots: &boots,
            k: t.k,
            n: t.n,
            in_is_16: t.in_is_16,
            out_is_16: t.out_is_16,
            w6: t.w6,
            in_bytes: t.in_bytes,
            out_bytes: t.out_bytes,
            in_scale: t.in_scale,
            max_w_l2,
            out_scales,
            timeout_ms,
        };
        io.dispatch_dynamic_expert(dev.as_ref(), &call, x, dst, npu_ns)
    }
}

/// One projection of every expert of a layer.
struct MoeExpertBank {
    groups: Vec<MoeExpertGroup>,
    expert_map: Vec<(usize, usize)>,
}

impl MoeExpertBank {
    fn load(
        reader: &MxqPackArchive,
        plan: BankPlan,
        backend: &PackBackend,
        dev: Option<&Arc<dyn AriesDevice>>,
        alloc: &mut BankAllocator,
    ) -> Result<Self> {
        let groups = plan
            .groups
            .into_iter()
            .map(|g| MoeExpertGroup::load(reader, g, backend, dev, alloc))
            .collect::<Result<_>>()?;
        Ok(Self {
            groups,
            expert_map: plan.expert_map,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_expert(
        &self,
        expert_id: usize,
        x: &[f32],
        dev: Option<&Arc<dyn AriesDevice>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
    ) -> Result<()> {
        let &(group, slot) = self.expert_map.get(expert_id).ok_or_else(|| {
            invalid(format!(
                "expert {expert_id} of {} experts",
                self.expert_map.len()
            ))
        })?;
        self.groups[group].dispatch_slot(slot, x, dev, io, timeout_ms, dst, npu_ns)
    }
}

// ============================================================================
// Whole layer
// ============================================================================

/// The expert every token runs through, a static projection pair like a dense MLP.
struct SharedExpert {
    gate_up: MlpGateUp,
    down_proj: ShardedProj,
    down_smooth_inv: Option<Vec<f32>>,
}

/// A loaded MoE layer.
pub(crate) struct MoeLayerDispatch {
    dims: MoeDims,
    router: MoeRouter,
    shared: SharedExpert,
    up_bank: MoeExpertBank,
    down_bank: MoeExpertBank,
}

/// Host buffers [`MoeLayerDispatch::forward_token`] reuses from layer to layer.
pub(crate) struct MoeScratch {
    routed: Vec<(usize, f32)>,
    up_buf: Vec<f32>,
    act_buf: Vec<f32>,
    expert_out: Vec<f32>,
    shared_up_buf: Vec<f32>,
    shared_act_buf: Vec<f32>,
}

impl MoeScratch {
    pub(crate) fn new(dims: MoeDims) -> Self {
        Self {
            routed: Vec::with_capacity(dims.top_k),
            up_buf: vec![0.0; 2 * dims.inter],
            act_buf: vec![0.0; dims.inter],
            expert_out: vec![0.0; dims.hidden],
            shared_up_buf: vec![0.0; 2 * dims.shared_inter],
            shared_act_buf: vec![0.0; dims.shared_inter],
        }
    }
}

impl MoeLayerDispatch {
    /// Place a checked layer: the shared expert, then the up and the down experts.
    pub(crate) fn load(
        reader: &MxqPackArchive,
        plan: MoeLayerPlan,
        backend: &PackBackend,
        dev: Option<&Arc<dyn AriesDevice>>,
        alloc: &mut BankAllocator,
        io: Option<&SharedIoArena>,
        shared_io: bool,
    ) -> Result<Self> {
        let (h, si) = (plan.dims.hidden, plan.dims.shared_inter);
        let mut proj = |role: &str, k: usize, n: usize| -> Result<ShardedProj> {
            let name = format!("{}_{role}", plan.prefix);
            let p = load_sharded_proj(reader, &name, backend, dev, alloc, io, shared_io)?;
            p.validate_dims(k, n, &name)?;
            Ok(p)
        };
        let gate_up = if has_proj_entry(reader, &format!("{}_shared_gate_up_proj", plan.prefix)) {
            MlpGateUp::Fused(proj("shared_gate_up_proj", h, 2 * si)?)
        } else {
            MlpGateUp::Separate {
                gate: proj("shared_gate_proj", h, si)?,
                up: proj("shared_up_proj", h, si)?,
            }
        };
        let shared = SharedExpert {
            gate_up,
            down_proj: proj("shared_down_proj", si, h)?,
            down_smooth_inv: plan.shared_down_smooth_inv,
        };
        Ok(Self {
            dims: plan.dims,
            router: plan.router,
            shared,
            up_bank: MoeExpertBank::load(reader, plan.up, backend, dev, alloc)?,
            down_bank: MoeExpertBank::load(reader, plan.down, backend, dev, alloc)?,
        })
    }

    /// Run one token: `xn_raw` is the normalized hidden state for the router and `xn_rot` the
    /// same state after the pack's Hadamard rotation, for the projections. Writes the shared
    /// expert's output plus the weighted sum of the selected experts to `dst[..H]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_token<const TRACE: bool>(
        &self,
        xn_raw: &[f32],
        xn_rot: &[f32],
        hadamard_blk: usize,
        backend: &PackBackend,
        dev: Option<&Arc<dyn AriesDevice>>,
        mut io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        sc: &mut MoeScratch,
        dst: &mut [f32],
        npu_ns: &mut u64,
    ) -> Result<()> {
        let MoeDims {
            hidden: h,
            inter: mi,
            shared_inter: si,
            ..
        } = self.dims;

        let mut run = |proj: &ShardedProj, x: &[f32], out: &mut [f32]| -> Result<()> {
            run_sharded_proj::<TRACE>(
                proj,
                x,
                backend,
                dev,
                io.as_deref_mut(),
                timeout_ms,
                out,
                npu_ns,
            )
        };
        match &self.shared.gate_up {
            MlpGateUp::Fused(gu) => run(gu, xn_rot, &mut sc.shared_up_buf)?,
            MlpGateUp::Separate { gate, up } => {
                run(gate, xn_rot, &mut sc.shared_up_buf[..si])?;
                run(up, xn_rot, &mut sc.shared_up_buf[si..])?;
            }
        }
        let (gate, up) = sc.shared_up_buf.split_at(si);
        crate::host_simd::silu_mul_into(gate, up, &mut sc.shared_act_buf);
        apply_prep_inplace(
            &mut sc.shared_act_buf,
            hadamard_blk,
            self.shared.down_smooth_inv.as_deref(),
        );
        run(&self.shared.down_proj, &sc.shared_act_buf, &mut dst[..h])?;

        self.router.route_into(xn_raw, &mut sc.routed);
        for &(eid, weight) in &sc.routed {
            self.up_bank.dispatch_expert(
                eid,
                xn_rot,
                dev,
                io.as_deref_mut(),
                timeout_ms,
                &mut sc.up_buf,
                npu_ns,
            )?;
            let (gate, up) = sc.up_buf.split_at(mi);
            crate::host_simd::silu_mul_into(gate, up, &mut sc.act_buf);
            if hadamard_blk > 1 {
                fwht_blocks_inplace(&mut sc.act_buf, hadamard_blk);
            }
            self.down_bank.dispatch_expert(
                eid,
                &sc.act_buf,
                dev,
                io.as_deref_mut(),
                timeout_ms,
                &mut sc.expert_out,
                npu_ns,
            )?;
            for (d, &e) in dst[..h].iter_mut().zip(&sc.expert_out) {
                *d += e * weight;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
