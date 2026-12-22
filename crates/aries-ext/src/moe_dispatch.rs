// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Mixture-of-experts layers whose experts run at run-time DDR offsets.
//!
//! A pack stores one compiled template `.mxq` per group of equal-shaped experts, not one per
//! expert. Next to it are the experts' weights as one contiguous slab per DDR bank and their
//! requantization parameters as one slab in bank 0, both in the order of the group's `expert_ids`.
//! `layer_{l:02}_moe_meta.json` names the entries ([`MoeLayerMeta`]).
//!
//! For each token the host router picks the top-k experts. Once the DDR placement is known, the
//! runtime resolves each expert's program bytes. A group keeps a reusable host image and a DDR
//! instruction slot. Changing experts updates the variable bytes in the host image and uploads
//! it to the slot before dispatch through the shared I/O arena.
//!
//! Loading has two steps: [`MoeLayerPlan::read`] checks everything the metadata, the templates and
//! the entry sizes can show without touching the device, and [`MoeLayerDispatch::load`] places the
//! layer. A runner reads the plans of all its layers before it opens the device.

use std::collections::BTreeSet;
use std::sync::Arc;

use aries_ioctl::{AriesDevice, DmaDirection};
use aries_mxq::{ARIES_DRAM_BASE, ARIES_MAX_DDR_BANKS, BlobKind, CoreMode, MxqArchive, RelocGroup};
use aries_rt::{DdrAllocation, PinnedHostBuffer, imem_addr_to_core_seq};
use serde::{Deserialize, de::DeserializeOwned};

use crate::archive::{
    FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1, FEATURE_W6_PLANES_V1, MxqPackArchive,
    validate_subgraph_activations,
};
use crate::error::{ExtRuntimeError, Result, guard_staged_dma};
use crate::pack_llm::{
    BANK_STRIDE, BankAllocator, BankWindow, CpuSimLinear, DynamicExpertCall, ExpertSlotUpload,
    MlpGateUp, PackBackend, ShardedProj, SharedIoArena, apply_prep_inplace_timed,
    apply_reloc_redirected, check_subgraph_decoded, check_subgraph_relocs, checked_dimension,
    dma_banks, expert_slot_addr, fwht_blocks_inplace, has_proj_entry, load_sharded_proj,
    quantize_input_dynamic_a16_i32, quantize_input_dynamic_a16_w6_i32, read_host_f32,
    read_host_f32_opt, run_sharded_proj_timed, select_pack_exec_mode, upload_ddr_init,
    validate_imem_boots_for_mode, validate_length, validate_proj_entry,
    validate_v8_variants_before_load,
};
use crate::pack_nemotron_h::timing::{Phase, PhaseTimer};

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

/// Expert activation. Packs must declare the activation their model uses.
#[derive(Clone, Copy)]
enum MoeActivation {
    SwiGlu,
    Relu2,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum SwiGluMetadata {
    #[serde(rename = "swiglu")]
    SwiGlu {},
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Relu2Metadata {
    Relu2 {},
}

impl MoeActivation {
    fn up_width(self, inter: usize) -> usize {
        match self {
            Self::SwiGlu => 2 * inter,
            Self::Relu2 => inter,
        }
    }

    fn apply(self, up: &[f32], dst: &mut [f32]) {
        match self {
            Self::SwiGlu => {
                let (gate, up) = up.split_at(dst.len());
                crate::host_simd::silu_mul_into(gate, up, dst);
            }
            Self::Relu2 => {
                for (d, &u) in dst.iter_mut().zip(up) {
                    let r = u.max(0.0);
                    *d = r * r;
                }
            }
        }
    }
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
struct MoeLayerMeta<A = SwiGluMetadata> {
    version: u32,
    num_experts: usize,
    top_k: usize,
    moe_intermediate_size: usize,
    shared_intermediate_size: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    #[allow(dead_code)] // One rule so far; parsing it refuses the others.
    scoring: RouterScoring,
    #[serde(rename = "activation")]
    _activation: A,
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

    fn relocate_instructions(&self, image: &mut [u8], redirects: &[(u64, u64)]) -> Result<()> {
        for blob in self.inst_blobs.iter().filter(|b| !b.raw.is_empty()) {
            let at = blob.slot_offset as usize;
            let bytes = &mut image[at..at + blob.raw.len()];
            bytes.copy_from_slice(&blob.raw);
            relocate_blob(bytes, &blob.reloc, redirects)?;
        }
        Ok(())
    }

    fn writes_to_slot(&self) -> bool {
        self.inst_blobs
            .iter()
            .map(|b| &b.reloc)
            .chain(self.boot_blobs.iter().map(|b| &b.reloc))
            .filter_map(Option::as_ref)
            .flat_map(|reloc| &reloc.patches)
            .any(|patch| {
                !patch.offset_lists[2].is_empty()
                    && self
                        .inst_blobs
                        .iter()
                        .any(|b| b.compiled_addr == patch.base_addr)
            })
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
    activation: MoeActivation,
    shared_down_smooth_inv: Option<Vec<f32>>,
    up: BankPlan,
    down: BankPlan,
}

impl MoeLayerPlan {
    /// Read and check layer `layer_idx`. Touches no device; weight and parameter slabs are
    /// checked by size only and read when the layer is placed.
    pub(crate) fn read(reader: &MxqPackArchive, layer_idx: usize, dims: MoeDims) -> Result<Self> {
        Self::read_with_activation::<SwiGluMetadata>(
            reader,
            layer_idx,
            dims,
            MoeActivation::SwiGlu,
            &mut BTreeSet::new(),
        )
    }

    pub(crate) fn read_relu2<'a>(
        reader: &'a MxqPackArchive,
        layer_idx: usize,
        dims: MoeDims,
        used_entries: &mut BTreeSet<&'a str>,
    ) -> Result<Self> {
        Self::read_with_activation::<Relu2Metadata>(
            reader,
            layer_idx,
            dims,
            MoeActivation::Relu2,
            used_entries,
        )
    }

    fn read_with_activation<'a, A: DeserializeOwned>(
        reader: &'a MxqPackArchive,
        layer_idx: usize,
        dims: MoeDims,
        activation: MoeActivation,
        used_entries: &mut BTreeSet<&'a str>,
    ) -> Result<Self> {
        let prefix = format!("layer_{layer_idx:02}");
        let meta_name = format!("{prefix}_moe_meta.json");
        let meta: MoeLayerMeta<A> = serde_json::from_slice(&reader.read_entry(&meta_name)?)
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
        used_entries.extend(
            used.into_iter()
                .filter_map(|name| reader.manifest().find_entry(name).map(|e| e.name.as_str())),
        );

        let (h, si) = (dims.hidden, dims.shared_inter);
        let fused = format!("{prefix}_shared_gate_up_proj");
        let gate = format!("{prefix}_shared_gate_proj");
        let up = format!("{prefix}_shared_up_proj");
        let down = format!("{prefix}_shared_down_proj");
        match activation {
            MoeActivation::SwiGlu => {
                if has_proj_entry(reader, &fused) {
                    used_entries.extend(validate_proj_entry(reader, &fused, h, 2 * si)?);
                } else {
                    used_entries.extend(validate_proj_entry(reader, &gate, h, si)?);
                    used_entries.extend(validate_proj_entry(reader, &up, h, si)?);
                }
            }
            MoeActivation::Relu2 => {
                if let Some(unused) = [&fused, &gate]
                    .into_iter()
                    .find(|n| has_proj_entry(reader, n))
                {
                    return Err(unused_entry(unused));
                }
                if si > 0 {
                    used_entries.extend(validate_proj_entry(reader, &up, h, si)?);
                }
            }
        }
        if si > 0 || matches!(activation, MoeActivation::SwiGlu) {
            used_entries.extend(validate_proj_entry(reader, &down, si, h)?);
        } else if let Some(unused) = [&up, &down].into_iter().find(|n| has_proj_entry(reader, n)) {
            return Err(unused_entry(unused));
        }
        let smooth = format!("{prefix}_shared_down_in_smooth_inv");
        let shared_down_smooth_inv = read_host_f32_opt(reader, &smooth)?;
        if let Some(ref s) = shared_down_smooth_inv {
            if si == 0 && matches!(activation, MoeActivation::Relu2) {
                return Err(unused_entry(&smooth));
            }
            validate_length(&smooth, "element", s.len(), si)?;
            if let Some(entry) = reader.manifest().find_entry(&smooth) {
                used_entries.insert(entry.name.as_str());
            }
        }

        let up = BankPlan::read(
            reader,
            &format!("{meta_name} up_bank"),
            meta.up_bank,
            (h, activation.up_width(dims.inter)),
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
            activation,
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

    fn redirects(
        &self,
        tmpl: &ExpertTemplate,
        slot: usize,
        (in_phy, out_phy): (u64, u64),
    ) -> Vec<(u64, u64)> {
        tmpl.redirects(
            in_phy,
            out_phy,
            &self.weg_addrs(slot),
            self.prm_addr(slot),
            self.inst.as_ref().map_or(0, DdrAllocation::phy_addr),
        )
    }
}

fn relocate_blob(
    raw: &mut [u8],
    reloc: &Option<RelocGroup>,
    redirects: &[(u64, u64)],
) -> Result<()> {
    if let Some(group) = reloc {
        const NO_WINDOWS: [Option<BankWindow>; ARIES_MAX_DDR_BANKS] = [None; ARIES_MAX_DDR_BANKS];
        apply_reloc_redirected(raw, group, &NO_WINDOWS, redirects)?;
    }
    Ok(())
}

/// Byte positions that can change with the expert and their final values in each slab row.
#[derive(Default)]
struct ProgramEdits {
    offsets: Vec<usize>,
    values: Vec<u8>,
}

impl ProgramEdits {
    fn add_sites(&mut self, tmpl: &ExpertTemplate, group: &Option<RelocGroup>, blob_at: usize) {
        for patch in group.iter().flat_map(|g| &g.patches) {
            // I/O and instruction bases are fixed within a group. Only the slab addresses
            // depend on the expert. Relocation edits the low four bytes of each listed word.
            let base = patch.base_addr;
            if base == tmpl.prm_compiled || tmpl.weg_compiled.contains(&Some(base)) {
                for &word in patch.offset_lists.iter().flatten() {
                    let at = blob_at + word as usize * 8;
                    self.offsets.extend(at..at + 4);
                }
            }
        }
    }

    fn reserve(&mut self, experts: usize) {
        self.offsets.sort_unstable();
        self.offsets.dedup();
        self.values.reserve_exact(self.offsets.len() * experts);
    }

    fn record(&mut self, relocated: &[u8]) {
        self.values
            .extend(self.offsets.iter().map(|&i| relocated[i]));
    }

    fn discard_constant_bytes(&mut self) {
        let width = self.offsets.len();
        if width == 0 {
            return;
        }
        // Keep the same positions in every row so switching experts restores bytes whose new
        // value equals the initial image as well as writing the new expert's changes.
        let columns: Vec<usize> = (0..width)
            .filter(|&i| {
                let first = self.values[i];
                self.values[i..].iter().step_by(width).any(|&b| b != first)
            })
            .collect();
        let mut to = 0;
        for row in (0..self.values.len()).step_by(width) {
            for &column in &columns {
                self.values[to] = self.values[row + column];
                to += 1;
            }
        }
        self.values.truncate(to);
        let width = columns.len();
        for (to, from) in columns.into_iter().enumerate() {
            self.offsets[to] = self.offsets[from];
        }
        self.offsets.truncate(width);
    }

    fn apply(&self, expert: usize, image: &mut [u8]) {
        let width = self.offsets.len();
        let values = &self.values[expert * width..][..width];
        for (&at, &value) in self.offsets.iter().zip(values) {
            image[at] = value;
        }
    }
}

/// One host image per group. The pinned DDR payload includes any internal alignment gaps;
/// the bootstraps are separate because other projections also use IMEM between expert calls.
struct CachedExpertProgram {
    inst: Option<PinnedHostBuffer>,
    inst_edits: ProgramEdits,
    boots: Vec<(usize, Vec<u8>)>,
    boot_edits: Vec<ProgramEdits>,
}

impl CachedExpertProgram {
    fn load(
        tmpl: &ExpertTemplate,
        slabs: &ExpertSlabs,
        slots: usize,
        io: &SharedIoArena,
        dev: &Arc<dyn AriesDevice>,
        alloc: &mut BankAllocator,
    ) -> Result<Option<Self>> {
        const MAX_IMAGE_BYTES: usize = 1024 * 1024;
        let inst_len = tmpl
            .inst_blobs
            .iter()
            .rfind(|b| !b.raw.is_empty())
            .map_or(0, |b| b.slot_offset as usize + b.raw.len());
        let boot_len = tmpl.boot_blobs.iter().map(|b| b.raw.len()).sum::<usize>();
        if inst_len > io.expert_slot_dma_limit() || inst_len + boot_len > MAX_IMAGE_BYTES {
            return Ok(None);
        }
        let mut inst_edits = ProgramEdits::default();
        for blob in &tmpl.inst_blobs {
            inst_edits.add_sites(tmpl, &blob.reloc, blob.slot_offset as usize);
        }
        let mut boot_edits: Vec<_> = tmpl
            .boot_blobs
            .iter()
            .map(|blob| {
                let mut edits = ProgramEdits::default();
                edits.add_sites(tmpl, &blob.reloc, 0);
                edits
            })
            .collect();
        let sites = inst_edits.offsets.capacity()
            + boot_edits
                .iter()
                .map(|edits| edits.offsets.capacity())
                .sum::<usize>();
        // Include the working images, pin alignment, and the column indices used during
        // compaction. Packs with larger programs can keep using the blob uploader.
        let bytes = sites
            .checked_mul(slots + 2 * size_of::<usize>())
            .and_then(|size| size.checked_add(2 * (inst_len + boot_len) + 4096));
        if !bytes.is_some_and(|bytes| alloc.reserve_expert_program(bytes)) {
            return Ok(None);
        }
        inst_edits.reserve(slots);
        for edits in &mut boot_edits {
            edits.reserve(slots);
        }

        let keep = alloc.keep_switch();
        let mut inst = if let Some(slot) = slabs.inst.as_ref() {
            let addr = expert_slot_addr(slot, 0, inst_len)?;
            let mut pin = PinnedHostBuffer::new_split_or_retain(
                dev.clone(),
                inst_len,
                DmaDirection::ToDevice,
                1,
            )
            .map_err(|boxed| boxed.1)?
            .with_keep_switch(keep.clone());
            // Blob-by-blob writes left the gaps untouched. Read them once so a combined DMA
            // preserves any device padding bytes.
            let payload_bytes: usize = tmpl.inst_blobs.iter().map(|b| b.raw.len()).sum();
            if payload_bytes < inst_len
                && let Err(e) = dev.dma_read(addr, pin.as_mut_slice())
            {
                if e.dma_uncertain() {
                    keep.keep_dma_buffers();
                }
                return Err(invalid(format!(
                    "{}: reading DDR slot padding: {e}",
                    tmpl.name
                )));
            }
            Some(pin)
        } else {
            None
        };

        // Start both images with the same DDR padding. Full relocation overwrites the blobs.
        let mut scratch = inst
            .as_ref()
            .map_or_else(Vec::new, |pin| pin.as_slice().to_vec());
        let mut boots: Vec<_> = tmpl
            .boot_blobs
            .iter()
            .map(|b| (b.core_seq, b.raw.clone()))
            .collect();
        let mut scratch_boots: Vec<_> = boots.iter().map(|(_, b)| b.clone()).collect();
        let io_phy = io.phys();
        for slot in 0..slots {
            let redirects = slabs.redirects(tmpl, slot, io_phy);
            tmpl.relocate_instructions(&mut scratch, &redirects)?;
            if slot == 0
                && let Some(pin) = &mut inst
            {
                pin.as_mut_slice().copy_from_slice(&scratch);
            }
            inst_edits.record(&scratch);
            for (((b, (_, boot)), bytes), edits) in tmpl
                .boot_blobs
                .iter()
                .zip(&mut boots)
                .zip(&mut scratch_boots)
                .zip(&mut boot_edits)
            {
                if slot != 0 && edits.offsets.is_empty() {
                    continue;
                }
                bytes.copy_from_slice(&b.raw);
                relocate_blob(bytes, &b.reloc, &redirects)?;
                if slot == 0 {
                    boot.copy_from_slice(bytes);
                }
                edits.record(bytes);
            }
        }
        inst_edits.discard_constant_bytes();
        for edits in &mut boot_edits {
            edits.discard_constant_bytes();
        }
        let mut program = Self {
            inst,
            inst_edits,
            boots,
            boot_edits,
        };
        #[cfg(test)]
        tests::omit_slot_edit_if_requested(&mut program.inst_edits);
        program.verify(tmpl, slabs, slots, io_phy, &mut scratch, &mut scratch_boots)?;
        Ok(Some(program))
    }

    /// Replay the compacted rows against freshly relocated copies, using one scratch image.
    fn verify(
        &mut self,
        tmpl: &ExpertTemplate,
        slabs: &ExpertSlabs,
        slots: usize,
        io_phy: (u64, u64),
        expected_inst: &mut [u8],
        expected_boots: &mut [Vec<u8>],
    ) -> Result<()> {
        for slot in 0..slots {
            self.stage(slot);
            let redirects = slabs.redirects(tmpl, slot, io_phy);
            tmpl.relocate_instructions(expected_inst, &redirects)?;
            if self
                .inst
                .as_ref()
                .is_some_and(|pin| pin.as_slice() != expected_inst)
            {
                return Err(invalid(format!(
                    "{}: cached instruction image differs from full relocation for expert slot {slot}",
                    tmpl.name
                )));
            }
            for ((blob, (core, boot)), expected) in tmpl
                .boot_blobs
                .iter()
                .zip(&self.boots)
                .zip(expected_boots.iter_mut())
            {
                expected.copy_from_slice(&blob.raw);
                relocate_blob(expected, &blob.reloc, &redirects)?;
                if boot != expected {
                    return Err(invalid(format!(
                        "{}: cached bootstrap for core {core} differs from full relocation for expert slot {slot}",
                        tmpl.name
                    )));
                }
            }
        }
        self.stage(0);
        Ok(())
    }

    fn stage(&mut self, expert: usize) {
        if let Some(pin) = &mut self.inst {
            self.inst_edits.apply(expert, pin.as_mut_slice());
        }
        for ((_, boot), edits) in self.boots.iter_mut().zip(&self.boot_edits) {
            edits.apply(expert, boot);
        }
    }
}

struct DeviceExperts {
    slabs: ExpertSlabs,
    program: Option<CachedExpertProgram>,
    slot_read_only: bool,
    /// Set only after both the upload and the dispatch have completed successfully.
    resident: Option<usize>,
}

struct RelocatedExpertProgram {
    streams: Vec<(u64, Vec<u8>)>,
    boots: Vec<(usize, Vec<u8>)>,
}

impl RelocatedExpertProgram {
    fn new(
        tmpl: &ExpertTemplate,
        redirects: &[(u64, u64)],
        resident: bool,
        timer: Option<&PhaseTimer>,
    ) -> Result<Self> {
        let mut program = PhaseTimer::measure(timer, Phase::ExpertSlotCopy, || Self {
            streams: if resident {
                Vec::new()
            } else {
                tmpl.inst_blobs
                    .iter()
                    .map(|b| (b.slot_offset, b.raw.clone()))
                    .collect()
            },
            boots: tmpl
                .boot_blobs
                .iter()
                .map(|b| (b.core_seq, b.raw.clone()))
                .collect(),
        });
        PhaseTimer::measure(timer, Phase::ExpertSlotPatch, || {
            for (b, (_, bytes)) in tmpl.inst_blobs.iter().zip(&mut program.streams) {
                relocate_blob(bytes, &b.reloc, redirects)?;
            }
            for (b, (_, bytes)) in tmpl.boot_blobs.iter().zip(&mut program.boots) {
                relocate_blob(bytes, &b.reloc, redirects)?;
            }
            Ok::<_, ExtRuntimeError>(())
        })?;
        Ok(program)
    }
}

enum ExpertStore {
    CpuSim(Vec<CpuSimLinear>),
    Device(Box<DeviceExperts>),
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
    name: &str,
) -> Result<(DdrAllocation, u64)> {
    let stride = align_up_64(per);
    let total = checked_dimension(slots.checked_mul(stride), "MoE slab")?;
    let slab = alloc.alloc_in_bank(dev, bank, total as u64)?;
    let keep = alloc.keep_switch();
    if stride == per {
        guard_staged_dma(&keep, || {
            upload_ddr_init(dev.as_ref(), slab.phy_addr(), bytes, name)
        })?;
    } else {
        let mut padded = vec![0u8; total];
        for (dst, src) in padded.chunks_exact_mut(stride).zip(bytes.chunks_exact(per)) {
            dst[..per].copy_from_slice(src);
        }
        guard_staged_dma(&keep, || {
            upload_ddr_init(dev.as_ref(), slab.phy_addr(), &padded, name)
        })?;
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
        io: Option<&SharedIoArena>,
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
            for (bank, (bytes, entry)) in weg.iter().zip(&meta.weg_entries).enumerate() {
                if let (Some(bytes), Some(entry)) = (bytes, entry) {
                    let per = meta.weg_per_expert_bytes[bank];
                    let (slab, stride) = place_slab(dev, alloc, bank, slots, per, bytes, entry)?;
                    slabs[bank] = Some(slab);
                    weg_strides[bank] = stride;
                }
            }
            let (prm, prm_stride) = place_slab(
                dev,
                alloc,
                0,
                slots,
                meta.prm_per_expert_bytes,
                &prm,
                &meta.prm_entry,
            )?;
            let inst = if tmpl.inst_bytes > 0 {
                Some(alloc.alloc_in_bank(dev, 0, tmpl.inst_bytes)?)
            } else {
                None
            };
            let slabs = ExpertSlabs {
                weg: slabs,
                weg_strides,
                prm,
                prm_stride,
                inst,
            };
            let io = io.ok_or_else(|| invalid("no shared I/O arena".into()))?;
            // A DMA destination in the slot can change its contents or padding during execution.
            // Keep blob-by-blob staging for such templates, even when the same expert repeats.
            let slot_read_only = !tmpl.writes_to_slot();
            let program = if slot_read_only {
                CachedExpertProgram::load(&tmpl, &slabs, slots, io, dev, alloc)?
            } else {
                None
            };
            ExpertStore::Device(Box::new(DeviceExperts {
                slabs,
                program,
                slot_read_only,
                resident: None,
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
        &mut self,
        slot: usize,
        x: &[f32],
        dev: Option<&Arc<dyn AriesDevice>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
    ) -> Result<()> {
        // The group stays where it is while the model is loaded, so its address identifies the
        // wave to the done-poll span estimate.
        let wave_key = std::ptr::from_ref(self) as usize;
        let t = &self.tmpl;
        let per = self.out_scales_per_expert;
        let out_scales = &self.out_scales[slot * per..(slot + 1) * per];
        let max_w_l2 = self.max_w_l2[slot];
        let store = match &mut self.store {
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
            ExpertStore::Device(store) => store,
        };

        // DMA, IMEM upload, and dispatch failures all leave this slot unknown. Taking the value
        // before staging also covers a panic partway through the call.
        let resident = store.resident.take() == Some(slot);
        let dev = dev.ok_or_else(|| invalid("no device".into()))?;
        let io = io.ok_or_else(|| invalid("no shared I/O arena".into()))?;
        // A failed DMA may still read the pinned host image. Refuse before modifying it.
        io.ensure_usable()?;
        let ddr = store.slabs.inst.as_ref().filter(|_| !resident);
        let relocated;
        let (upload, boots) = if let Some(program) = &mut store.program {
            if !resident {
                PhaseTimer::measure(timer, Phase::ExpertSlotPatch, || program.stage(slot));
            }
            (
                ddr.zip(program.inst.as_ref())
                    .map(|(slot, pin)| ExpertSlotUpload::Image(slot, pin)),
                &program.boots,
            )
        } else {
            let redirects = store.slabs.redirects(t, slot, io.phys());
            relocated = RelocatedExpertProgram::new(t, &redirects, resident, timer)?;
            (
                ddr.map(|slot| ExpertSlotUpload::Blobs(slot, &relocated.streams)),
                &relocated.boots,
            )
        };
        let call = DynamicExpertCall {
            name: &t.name,
            wave_key,
            exec_mode: t.exec_mode,
            upload,
            imem_boots: boots,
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
            timer,
        };
        io.dispatch_dynamic_expert(dev.as_ref(), &call, x, dst, npu_ns)?;
        store.resident = store.slot_read_only.then_some(slot);
        Ok(())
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
        io: Option<&SharedIoArena>,
    ) -> Result<Self> {
        let groups = plan
            .groups
            .into_iter()
            .map(|g| MoeExpertGroup::load(reader, g, backend, dev, alloc, io))
            .collect::<Result<_>>()?;
        Ok(Self {
            groups,
            expert_map: plan.expert_map,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_expert(
        &mut self,
        expert_id: usize,
        x: &[f32],
        dev: Option<&Arc<dyn AriesDevice>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
        timer: Option<&PhaseTimer>,
    ) -> Result<()> {
        let &(group, slot) = self.expert_map.get(expert_id).ok_or_else(|| {
            invalid(format!(
                "expert {expert_id} of {} experts",
                self.expert_map.len()
            ))
        })?;
        PhaseTimer::measure(timer, Phase::Projection, || {
            self.groups[group].dispatch_slot(slot, x, dev, io, timeout_ms, dst, npu_ns, timer)
        })
    }
}

// ============================================================================
// Whole layer
// ============================================================================

/// The expert every token runs through, a static projection pair like a dense MLP.
struct SharedExpert {
    up: SharedExpertUp,
    down_proj: ShardedProj,
    down_smooth_inv: Option<Vec<f32>>,
}

enum SharedExpertUp {
    SwiGlu(MlpGateUp),
    Relu2(ShardedProj),
}

/// A loaded MoE layer.
pub(crate) struct MoeLayerDispatch {
    dims: MoeDims,
    router: MoeRouter,
    activation: MoeActivation,
    shared: Option<SharedExpert>,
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
        Self::with_activation(dims, MoeActivation::SwiGlu)
    }

    pub(crate) fn new_relu2(dims: MoeDims) -> Self {
        Self::with_activation(dims, MoeActivation::Relu2)
    }

    fn with_activation(dims: MoeDims, activation: MoeActivation) -> Self {
        Self {
            routed: Vec::with_capacity(dims.top_k),
            up_buf: vec![0.0; activation.up_width(dims.inter)],
            act_buf: vec![0.0; dims.inter],
            expert_out: vec![0.0; dims.hidden],
            shared_up_buf: vec![0.0; activation.up_width(dims.shared_inter)],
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
        let shared = if si == 0 && matches!(plan.activation, MoeActivation::Relu2) {
            None
        } else {
            let up = match plan.activation {
                MoeActivation::SwiGlu => {
                    let gate_up = if has_proj_entry(
                        reader,
                        &format!("{}_shared_gate_up_proj", plan.prefix),
                    ) {
                        MlpGateUp::Fused(proj("shared_gate_up_proj", h, 2 * si)?)
                    } else {
                        MlpGateUp::Separate {
                            gate: proj("shared_gate_proj", h, si)?,
                            up: proj("shared_up_proj", h, si)?,
                        }
                    };
                    SharedExpertUp::SwiGlu(gate_up)
                }
                MoeActivation::Relu2 => SharedExpertUp::Relu2(proj("shared_up_proj", h, si)?),
            };
            Some(SharedExpert {
                up,
                down_proj: proj("shared_down_proj", si, h)?,
                down_smooth_inv: plan.shared_down_smooth_inv,
            })
        };
        Ok(Self {
            dims: plan.dims,
            router: plan.router,
            activation: plan.activation,
            shared,
            up_bank: MoeExpertBank::load(reader, plan.up, backend, dev, alloc, io)?,
            down_bank: MoeExpertBank::load(reader, plan.down, backend, dev, alloc, io)?,
        })
    }

    pub(crate) fn shutdown(&mut self) -> Result<()> {
        let mut first_err = None;
        for group in self
            .up_bank
            .groups
            .iter_mut()
            .chain(&mut self.down_bank.groups)
        {
            if let ExpertStore::Device(store) = &mut group.store
                && let Some(image) = store.program.as_mut().and_then(|p| p.inst.as_mut())
                && let Err(err) = image.try_unpin()
            {
                first_err.get_or_insert_with(|| {
                    invalid(format!(
                        "{}: expert slot image unpin failed: {err}",
                        group.tmpl.name
                    ))
                });
            }
        }
        first_err.map_or(Ok(()), Err)
    }

    /// Run one token: `xn_raw` is the normalized hidden state for the router and `xn_rot` the
    /// same state after the pack's Hadamard rotation, for the projections. Writes the shared
    /// expert's output plus the weighted sum of the selected experts to `dst[..H]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_token<const TRACE: bool>(
        &mut self,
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
        timer: Option<&PhaseTimer>,
    ) -> Result<()> {
        let MoeDims {
            hidden: h,
            shared_inter: si,
            ..
        } = self.dims;

        let mut run = |proj: &ShardedProj, x: &[f32], out: &mut [f32]| -> Result<()> {
            run_sharded_proj_timed::<TRACE>(
                proj,
                x,
                backend,
                dev,
                io.as_deref_mut(),
                timeout_ms,
                out,
                npu_ns,
                timer,
            )
        };
        if let Some(shared) = &self.shared {
            match &shared.up {
                SharedExpertUp::SwiGlu(MlpGateUp::Fused(gu)) | SharedExpertUp::Relu2(gu) => {
                    run(gu, xn_rot, &mut sc.shared_up_buf)?;
                }
                SharedExpertUp::SwiGlu(MlpGateUp::Separate { gate, up }) => {
                    run(gate, xn_rot, &mut sc.shared_up_buf[..si])?;
                    run(up, xn_rot, &mut sc.shared_up_buf[si..])?;
                }
            }
            self.activation
                .apply(&sc.shared_up_buf, &mut sc.shared_act_buf);
            apply_prep_inplace_timed(
                &mut sc.shared_act_buf,
                hadamard_blk,
                shared.down_smooth_inv.as_deref(),
                timer,
            );
            run(&shared.down_proj, &sc.shared_act_buf, &mut dst[..h])?;
        } else {
            dst[..h].fill(0.0);
        }

        PhaseTimer::measure(timer, Phase::Router, || {
            self.router.route_into(xn_raw, &mut sc.routed);
        });
        for &(eid, weight) in &sc.routed {
            self.up_bank.dispatch_expert(
                eid,
                xn_rot,
                dev,
                io.as_deref_mut(),
                timeout_ms,
                &mut sc.up_buf,
                npu_ns,
                timer,
            )?;
            self.activation.apply(&sc.up_buf, &mut sc.act_buf);
            if hadamard_blk > 1 {
                PhaseTimer::measure(timer, Phase::Hadamard, || {
                    fwht_blocks_inplace(&mut sc.act_buf, hadamard_blk);
                });
            }
            self.down_bank.dispatch_expert(
                eid,
                &sc.act_buf,
                dev,
                io.as_deref_mut(),
                timeout_ms,
                &mut sc.expert_out,
                npu_ns,
                timer,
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
