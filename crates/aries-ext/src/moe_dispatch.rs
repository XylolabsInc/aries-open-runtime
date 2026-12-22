// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Reusable dynamic MoE expert-offset dispatch primitive for Mobilint ARIES (MLA100).
//!
//! Designed once and shared across all MoE architectures on MLA100:
//! - **MiniCPM5-15B-A2.5B** (`E=160, top-16`, SwiGLU + 1 shared expert, `W6` or `W4` routed)
//! - **Nemotron-Labs-Cascade-3-30B-A3B** (`E=128, top-6`, `ReLU^2` 2-projection MoE + shared)
//! - **Qwen4-35B-A3B** (`E=256, top-8`, SwiGLU + shared, heterogeneous `W4`+`W2` expert groups)
//! - **Inkling-2-Mini** (`E=64, top-8`, SwiGLU with optional softcap/clamp, `W4` gate/up + `W6` down)
//!
//! ## How 4-Bank DDR Expert-Offset Dispatch Works
//! Instead of storing `E` duplicate `.mxq` instruction streams per layer, each homogeneous
//! `(layer, role, bitwidth)` group stores:
//! 1. **One** validated template `.mxq` carrying the compiled instruction stream(s), IMEM
//!    bootstrap(s), and relocation tables.
//! 2. **Contiguous 4-bank DDR `@WEG` slabs** (`bank_slab[b]` for each active bank `b in 0..4`),
//!    with expert `slot` placed at `bank_slab[b].phy_addr() + slot * weg_stride[b]`.
//! 3. **One contiguous Bank-0 `@PRM` slab**, with expert `slot` at
//!    `prm_slab.phy_addr() + slot * prm_stride`.
//! 4. **One small Bank-0 dynamic instruction dispatch slot** (`inst_slot`).
//!
//! At inference time, the host router selects the active `top_k` expert IDs. For each active
//! expert, the runtime computes its 4-bank DDR weight/param offsets, patches the template's
//! relocation entries in-place into `inst_slot` (a few KiB; zero weight copying!), and executes
//! through the runner's `SharedIoArena`.

use std::sync::Arc;

use aries_ioctl::AriesDevice;
use aries_mxq::{
    ARIES_DRAM_BASE, ARIES_MAX_DDR_BANKS, BlobKind, CoreMode, MxqArchive, RelocGroup,
};
use aries_rt::{DdrAllocation, imem_addr_to_core_seq};
use serde::{Deserialize, Serialize};

use crate::archive::{
    FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1, FEATURE_W6_PLANES_V1, MxqPackArchive,
    validate_subgraph_activations,
};
use crate::error::{ExtRuntimeError, Result};
use crate::pack_llm::{
    BANK_STRIDE, BankAllocator, BankWindow, CpuSimLinear, DynamicExpertCall, MlpGateUp,
    PackBackend, ShardedProj, SharedIoArena, apply_prep_inplace, apply_reloc_redirected,
    checked_dimension, fwht_blocks_inplace, has_proj_entry, load_sharded_proj, read_host_f32,
    read_host_f32_opt, run_sharded_proj, upload_ddr_init, validate_imem_boots_for_mode,
    validate_length,
};

/// MLA100 physical LPDDR4X bank count used for MoE expert weight slabs (`b0..b3`).
pub const MOE_DDR_BANKS: usize = 4;
const SLAB_ALIGN: usize = 64;

#[inline]
fn align_up_64(n: usize) -> usize {
    n.div_ceil(SLAB_ALIGN) * SLAB_ALIGN
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + crate::portable_math::portable_exp_f32(-x))
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + crate::portable_math::portable_exp_f32(-x))
}

// ============================================================================
// Declarative MoE Layer Wire Metadata (`layer_{l:02}_moe_meta.json`)
// ============================================================================

/// Expert FFN activation family supported by [`MoeLayerDispatch`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MoeActivation {
    /// Standard SwiGLU (`silu(gate) * up`) with optional gate/up clamping
    /// (covers MiniCPM5 and Qwen4-35B).
    #[serde(alias = "swiglu")]
    SwiGlu {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gate_clamp: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        up_clamp: Option<f32>,
    },
    /// Softcapped SwiGLU (`softcap(gate, gate_softcap) * sigmoid(gate) * softcap(up, up_softcap)`)
    /// used by `Inkling-2-Mini`. `sigmoid` is applied to the un-softcapped `gate` values.
    #[serde(rename = "swiglu_softcap", alias = "swi_glu_softcap")]
    SwiGluSoftcap { gate_softcap: f32, up_softcap: f32 },
    /// 2-projection squared-ReLU (`relu(up)^2`, no gate projection — Cascade-3).
    Relu2,
}

impl MoeActivation {
    /// Plain SwiGLU with no clamping.
    pub const fn swiglu() -> Self {
        Self::SwiGlu {
            gate_clamp: None,
            up_clamp: None,
        }
    }

    /// Whether the up-projection emits `2 * moe_inter` (`[gate, up]`) vs `moe_inter` (`[up]`).
    pub const fn is_gated(&self) -> bool {
        matches!(self, Self::SwiGlu { .. } | Self::SwiGluSoftcap { .. })
    }

    /// Apply the activation to `raw_up` (`2 * inter` for SwiGLU, `inter` for ReLU^2), writing
    /// `inter` values into `dst`.
    pub fn apply(&self, raw_up: &[f32], inter: usize, dst: &mut [f32]) {
        match *self {
            Self::SwiGlu {
                gate_clamp,
                up_clamp,
            } => {
                let gate = &raw_up[..inter];
                let up = &raw_up[inter..2 * inter];
                if gate_clamp.is_none() && up_clamp.is_none() {
                    crate::host_simd::silu_mul_into(gate, up, &mut dst[..inter]);
                } else {
                    for ((d, &g), &u) in dst[..inter].iter_mut().zip(gate).zip(up) {
                        let gc = match gate_clamp {
                            Some(lim) if lim > 0.0 => g.clamp(-lim, lim),
                            _ => g,
                        };
                        let uc = match up_clamp {
                            Some(lim) if lim > 0.0 => u.clamp(-lim, lim),
                            _ => u,
                        };
                        *d = silu_f32(gc) * uc;
                    }
                }
            }
            Self::SwiGluSoftcap {
                gate_softcap,
                up_softcap,
            } => {
                let gate = &raw_up[..inter];
                let up = &raw_up[inter..2 * inter];
                for ((d, &g), &u) in dst[..inter].iter_mut().zip(gate).zip(up) {
                    let gc = if gate_softcap > 0.0 {
                        crate::portable_math::portable_tanh_f32(g / gate_softcap) * gate_softcap
                    } else {
                        g
                    };
                    let uc = if up_softcap > 0.0 {
                        crate::portable_math::portable_tanh_f32(u / up_softcap) * up_softcap
                    } else {
                        u
                    };
                    *d = gc * sigmoid_f32(g) * uc;
                }
            }
            Self::Relu2 => {
                for (d, &u) in dst[..inter].iter_mut().zip(&raw_up[..inter]) {
                    let r = u.max(0.0);
                    *d = r * r;
                }
            }
        }
    }
}

/// Host router scoring rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouterScoring {
    /// Softmax over all `num_experts` logits, select top-k, optionally re-normalize top-k weights.
    SoftmaxTopK,
    /// Sigmoid over logits; select top-k by `sigmoid(logit) + bias`, weight by `sigmoid(logit)`,
    /// optionally normalize sum to 1 (DeepSeek-V3 / MiniCPM5 / Cascade-3 no-aux-loss routing).
    SigmoidWithBiasTopK,
}

/// On-disk metadata for one homogeneous bitwidth group inside a [`MoeExpertBank`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeGroupMeta {
    pub bits: u8,
    pub template_mxq: String,
    pub expert_ids: Vec<usize>,
    /// Per-bank `@WEG` slab entry names (`None` for unused banks).
    pub weg_entries: [Option<String>; MOE_DDR_BANKS],
    /// Unaligned per-expert `@WEG` byte size in each bank (`0` for unused banks).
    pub weg_per_expert_bytes: [usize; MOE_DDR_BANKS],
    /// Bank-0 `@PRM` slab entry name.
    pub prm_entry: String,
    /// Unaligned per-expert `@PRM` byte size.
    pub prm_per_expert_bytes: usize,
    /// Flattened `f32` per-expert output scales (`expert_ids.len() * out_scales_per_expert`).
    pub out_scales_entry: String,
    pub out_scales_per_expert: usize,
    /// Per-expert `f32` Cauchy-Schwarz `max_w_l2` guard values (`expert_ids.len()`).
    pub max_w_l2_entry: String,
}

/// On-disk metadata for one projection bank (e.g., `gate_up` or `down`) across `E` experts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeBankMeta {
    pub k: usize,
    pub n: usize,
    pub groups: Vec<MoeGroupMeta>,
}

/// On-disk JSON descriptor (`layer_{l:02}_moe_meta.json`) for one MoE layer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoeLayerMeta {
    pub version: u32,
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub shared_intermediate_size: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub scoring: RouterScoring,
    pub activation: MoeActivation,
    pub up_bank: MoeBankMeta,
    pub down_bank: MoeBankMeta,
}

// ============================================================================
// Host Router (Deterministic Top-K)
// ============================================================================

/// Host-side MoE gate/router projecting `hidden[H] -> top_k (expert_id, weight)` pairs.
#[derive(Debug, Clone)]
pub struct MoeRouter {
    /// Row-major `[num_experts, hidden_size]` FP32 gate weights.
    weight: Vec<f32>,
    /// Optional `[num_experts]` selection bias (`e_score_correction_bias`).
    bias: Option<Vec<f32>>,
    hidden_size: usize,
    num_experts: usize,
    top_k: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
    scoring: RouterScoring,
}

impl MoeRouter {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        hidden_size: usize,
        num_experts: usize,
        top_k: usize,
        routed_scaling_factor: f32,
        norm_topk_prob: bool,
        scoring: RouterScoring,
    ) -> Result<Self> {
        if hidden_size == 0 || num_experts == 0 || top_k == 0 || top_k > num_experts {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid MoE router dims (H={hidden_size}, E={num_experts}, top_k={top_k})"
            )));
        }
        let expected = checked_dimension(num_experts.checked_mul(hidden_size), "MoE router weight")?;
        validate_length("moe_router_w", "element", weight.len(), expected)?;
        if let Some(ref b) = bias {
            validate_length("moe_router_bias", "element", b.len(), num_experts)?;
        }
        Ok(Self {
            weight,
            bias,
            hidden_size,
            num_experts,
            top_k,
            routed_scaling_factor,
            norm_topk_prob,
            scoring,
        })
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.hidden_size, self.num_experts)
    }

    pub fn num_experts(&self) -> usize {
        self.num_experts
    }

    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Compute the active `(expert_id, routing_weight)` pairs for one hidden vector `x[H]`,
    /// writing them into `out` (cleared first). Deterministic tie-breaking prefers lower IDs.
    pub fn route_into(&self, x: &[f32], out: &mut Vec<(usize, f32)>) {
        debug_assert!(x.len() >= self.hidden_size);
        let h = self.hidden_size;
        let x_h = &x[..h];
        let mut logits = Vec::with_capacity(self.num_experts);
        for e in 0..self.num_experts {
            let row = &self.weight[e * h..(e + 1) * h];
            logits.push(crate::host_simd::dot_f32(x_h, row));
        }

        out.clear();
        match self.scoring {
            RouterScoring::SoftmaxTopK => {
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0f64;
                let mut probs = Vec::with_capacity(self.num_experts);
                for &l in &logits {
                    let p = crate::portable_math::portable_exp_f32(l - max_l);
                    sum_e += f64::from(p);
                    probs.push(p);
                }
                let inv_sum = (1.0 / sum_e.max(1e-30)) as f32;
                for p in &mut probs {
                    *p *= inv_sum;
                }
                let mut order: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
                order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                order.truncate(self.top_k);
                let denom: f32 = if self.norm_topk_prob {
                    order.iter().map(|(_, w)| *w).sum::<f32>().max(1e-20)
                } else {
                    1.0
                };
                for (eid, w) in order {
                    out.push((eid, (w / denom) * self.routed_scaling_factor));
                }
            }
            RouterScoring::SigmoidWithBiasTopK => {
                let mut scored: Vec<(usize, f32, f32)> = Vec::with_capacity(self.num_experts);
                for (e, &l) in logits.iter().enumerate() {
                    let s = sigmoid_f32(l);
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
                for (eid, _, w) in scored {
                    out.push((eid, (w / denom) * self.routed_scaling_factor));
                }
            }
        }
    }

    /// Convenience wrapper returning a freshly allocated vector of `(expert_id, routing_weight)`.
    pub fn route(&self, x: &[f32]) -> Vec<(usize, f32)> {
        let mut out = Vec::with_capacity(self.top_k);
        self.route_into(x, &mut out);
        out
    }
}

// ============================================================================
// Dynamic Expert-Offset Bank (4-Bank DDR Slabs + Single Template Reloc)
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

/// One homogeneous `(layer, role, width)` group of experts sharing a single `.mxq` template
/// and stored in contiguous 4-bank DDR weight slabs + a Bank-0 param slab.
pub struct MoeExpertGroup {
    name: String,
    bits: u8,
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
    prm_compiled: Option<u64>,
    weg_slabs: [Option<DdrAllocation>; MOE_DDR_BANKS],
    weg_strides: [u64; MOE_DDR_BANKS],
    prm_slab: Option<DdrAllocation>,
    prm_stride: u64,
    inst_slot: Option<DdrAllocation>,
    inst_blobs: Vec<TemplateInstBlob>,
    boot_blobs: Vec<TemplateBootBlob>,
    out_scales: Vec<f32>,
    out_scales_per_expert: usize,
    max_w_l2: Vec<f32>,
    cpu_experts: Vec<CpuSimLinear>,
    num_slots: usize,
}

impl MoeExpertGroup {
    /// Physical DDR address of expert `slot`'s `@WEG` slice in bank `b`, if that bank is active.
    pub fn expert_weg_addr(&self, slot: usize, bank: usize) -> Option<u64> {
        if slot >= self.num_slots || bank >= MOE_DDR_BANKS {
            return None;
        }
        self.weg_slabs[bank]
            .as_ref()
            .map(|slab| slab.phy_addr() + (slot as u64) * self.weg_strides[bank])
    }

    /// Physical Bank-0 DDR address of expert `slot`'s `@PRM` slice.
    pub fn expert_prm_addr(&self, slot: usize) -> Option<u64> {
        if slot >= self.num_slots {
            return None;
        }
        self.prm_slab
            .as_ref()
            .map(|slab| slab.phy_addr() + (slot as u64) * self.prm_stride)
    }

    pub fn bits(&self) -> u8 {
        self.bits
    }

    pub fn num_slots(&self) -> usize {
        self.num_slots
    }

    fn load(
        reader: &MxqPackArchive,
        meta: &MoeGroupMeta,
        k: usize,
        n: usize,
        backend: &PackBackend,
        dev: Option<&Arc<dyn AriesDevice>>,
        alloc: &mut BankAllocator,
    ) -> Result<Self> {
        let num_slots = meta.expert_ids.len();
        if num_slots == 0 {
            return Err(ExtRuntimeError::Validation(format!(
                "{}: MoE group has zero experts",
                meta.template_mxq
            )));
        }

        let tmpl_raw = reader.read_entry(&meta.template_mxq)?;
        let archive = MxqArchive::parse(&tmpl_raw)?;
        archive.verify_checksums()?;
        let bundle = archive.bundles.first().ok_or_else(|| {
            ExtRuntimeError::Validation(format!("{}: empty template MXQ bundle", meta.template_mxq))
        })?;

        let modes = archive.supported_modes();
        let exec_mode = if modes.contains(&CoreMode::Global8) {
            CoreMode::Global8
        } else if modes.contains(&CoreMode::Global4) {
            CoreMode::Global4
        } else {
            CoreMode::Single
        };

        let allow_a16 = reader.has_required_feature(FEATURE_A16_S8S8_V1);
        let allow_batched = reader.has_required_feature(FEATURE_BATCHED_GEMM_V1);
        let allow_w6 = reader.has_required_feature(FEATURE_W6_PLANES_V1);
        validate_subgraph_activations(
            &meta.template_mxq,
            &archive,
            allow_a16,
            allow_batched,
            allow_w6,
        )?;
        let in_is_16 = archive.graph.in_act_bits == 16;
        let out_is_16 = archive.graph.out_act_bits == 16;
        let w6 = archive.graph.w6_planes.is_some();
        if w6 && !in_is_16 {
            return Err(ExtRuntimeError::Validation(format!(
                "{}: W6 template requires A16 inputs",
                meta.template_mxq
            )));
        }

        let in_desc = bundle.inputs.first().ok_or_else(|| {
            ExtRuntimeError::Validation(format!("{}: template missing input", meta.template_mxq))
        })?;
        let out_desc = bundle.outputs.first().ok_or_else(|| {
            ExtRuntimeError::Validation(format!("{}: template missing output", meta.template_mxq))
        })?;
        let in_scale = in_desc.scales.first().copied().unwrap_or(1.0);
        let in_compiled = in_desc.addr_for_mode(exec_mode).unwrap_or(ARIES_DRAM_BASE);
        let out_compiled = out_desc.addr_for_mode(exec_mode).unwrap_or(ARIES_DRAM_BASE);
        let in_row_padded = if in_is_16 {
            in_desc
                .padded_elements()
                .max(k.div_ceil(64) * 128 * if w6 { 2 } else { 1 })
        } else {
            in_desc.logical_elements().max(k)
        };
        let out_row_padded = if out_is_16 {
            out_desc.padded_elements().max(n.div_ceil(64) * 128)
        } else {
            out_desc.logical_elements().max(n)
        };

        let out_scales = read_host_f32(reader, &meta.out_scales_entry)?;
        let expected_scales = checked_dimension(
            num_slots.checked_mul(meta.out_scales_per_expert),
            &meta.out_scales_entry,
        )?;
        validate_length(
            &meta.out_scales_entry,
            "element",
            out_scales.len(),
            expected_scales,
        )?;
        let max_w_l2 = read_host_f32(reader, &meta.max_w_l2_entry)?;
        validate_length(&meta.max_w_l2_entry, "element", max_w_l2.len(), num_slots)?;

        // Discover compiled DDR bases of @WEG per bank and @PRM in the template MXQ.
        let mut weg_compiled: [Option<u64>; MOE_DDR_BANKS] = [None; MOE_DDR_BANKS];
        let mut prm_compiled: Option<u64> = None;
        for blob in &bundle.static_blobs {
            let Some(addr) = blob.addr_for_mode(exec_mode) else {
                continue;
            };
            if addr < ARIES_DRAM_BASE {
                continue;
            }
            match blob.kind {
                BlobKind::Weights => {
                    let bank = ((addr - ARIES_DRAM_BASE) / BANK_STRIDE) as usize;
                    if bank < MOE_DDR_BANKS && weg_compiled[bank].is_none() {
                        weg_compiled[bank] = Some(addr);
                    }
                }
                BlobKind::Descriptor if prm_compiled.is_none() => {
                    prm_compiled = Some(addr);
                }
                _ => {}
            }
        }

        // Load raw slab bytes from the pack.
        let mut raw_weg_by_bank: [Option<Vec<u8>>; MOE_DDR_BANKS] = [None, None, None, None];
        for b in 0..MOE_DDR_BANKS {
            if let Some(ref entry_name) = meta.weg_entries[b] {
                let bytes = reader.read_entry(entry_name)?;
                let expected = checked_dimension(
                    num_slots.checked_mul(meta.weg_per_expert_bytes[b]),
                    entry_name,
                )?;
                validate_length(entry_name, "byte", bytes.len(), expected)?;
                raw_weg_by_bank[b] = Some(bytes);
            }
        }
        let raw_prm = reader.read_entry(&meta.prm_entry)?;
        let expected_prm = checked_dimension(
            num_slots.checked_mul(meta.prm_per_expert_bytes),
            &meta.prm_entry,
        )?;
        validate_length(&meta.prm_entry, "byte", raw_prm.len(), expected_prm)?;

        if matches!(backend, PackBackend::CpuSim) {
            let mut cpu_experts = Vec::with_capacity(num_slots);
            let total_weg_per_expert: usize = meta.weg_per_expert_bytes.iter().sum();
            let mut combined_weg = Vec::with_capacity(total_weg_per_expert);
            for slot in 0..num_slots {
                combined_weg.clear();
                for b in 0..MOE_DDR_BANKS {
                    let per = meta.weg_per_expert_bytes[b];
                    if per > 0
                        && let Some(ref bank_bytes) = raw_weg_by_bank[b]
                    {
                        combined_weg
                            .extend_from_slice(&bank_bytes[slot * per..(slot + 1) * per]);
                    }
                }
                let prm_slice = &raw_prm
                    [slot * meta.prm_per_expert_bytes..(slot + 1) * meta.prm_per_expert_bytes];
                cpu_experts.push(CpuSimLinear::from_raw_weg_prm(
                    &combined_weg,
                    prm_slice,
                    n,
                    k,
                    out_is_16,
                    w6,
                )?);
            }
            return Ok(Self {
                name: meta.template_mxq.clone(),
                bits: meta.bits,
                exec_mode,
                k,
                n,
                in_is_16,
                out_is_16,
                w6,
                in_bytes: in_row_padded,
                out_bytes: out_row_padded,
                in_scale,
                in_compiled,
                out_compiled,
                weg_compiled,
                prm_compiled,
                weg_slabs: [None, None, None, None],
                weg_strides: [0; MOE_DDR_BANKS],
                prm_slab: None,
                prm_stride: 0,
                inst_slot: None,
                inst_blobs: Vec::new(),
                boot_blobs: Vec::new(),
                out_scales,
                out_scales_per_expert: meta.out_scales_per_expert,
                max_w_l2,
                cpu_experts,
                num_slots,
            });
        }

        // Device / Mock path: allocate 4-bank contiguous DDR weight slabs + Bank-0 param slab +
        // one small Bank-0 dynamic instruction dispatch slot.
        let dev = dev.ok_or_else(|| {
            ExtRuntimeError::Validation("MoE device/mock load requires an AriesDevice".into())
        })?;

        let mut weg_slabs: [Option<DdrAllocation>; MOE_DDR_BANKS] = [None, None, None, None];
        let mut weg_strides = [0u64; MOE_DDR_BANKS];
        for b in 0..MOE_DDR_BANKS {
            let per = meta.weg_per_expert_bytes[b];
            let Some(ref bank_bytes) = raw_weg_by_bank[b] else {
                continue;
            };
            if per == 0 {
                continue;
            }
            let stride = align_up_64(per);
            let total_slab = checked_dimension(num_slots.checked_mul(stride), "MoE weight slab")?;
            let slab = alloc.alloc_in_bank(dev, b, total_slab as u64)?;
            let base = slab.phy_addr();
            if stride == per {
                upload_ddr_init(dev.as_ref(), base, bank_bytes)?;
            } else {
                let mut padded = vec![0u8; total_slab];
                for slot in 0..num_slots {
                    padded[slot * stride..slot * stride + per]
                        .copy_from_slice(&bank_bytes[slot * per..(slot + 1) * per]);
                }
                upload_ddr_init(dev.as_ref(), base, &padded)?;
            }
            weg_slabs[b] = Some(slab);
            weg_strides[b] = stride as u64;
        }

        let prm_stride = align_up_64(meta.prm_per_expert_bytes);
        let total_prm_slab = checked_dimension(num_slots.checked_mul(prm_stride), "MoE param slab")?;
        let prm_slab = alloc.alloc_in_bank(dev, 0, total_prm_slab as u64)?;
        if prm_stride == meta.prm_per_expert_bytes {
            upload_ddr_init(dev.as_ref(), prm_slab.phy_addr(), &raw_prm)?;
        } else {
            let mut padded = vec![0u8; total_prm_slab];
            let per = meta.prm_per_expert_bytes;
            for slot in 0..num_slots {
                padded[slot * prm_stride..slot * prm_stride + per]
                    .copy_from_slice(&raw_prm[slot * per..(slot + 1) * per]);
            }
            upload_ddr_init(dev.as_ref(), prm_slab.phy_addr(), &padded)?;
        }

        // Extract M=1 decode instruction and IMEM bootstrap templates + relocation groups.
        let selected_v8_variant = if bundle.instruction_blobs.is_empty() {
            None
        } else if bundle.variant_tables.is_empty() {
            Some(0)
        } else {
            archive
                .select_variant(exec_mode, 1, 0)
                .map(|v| v.variant_idx)
        };

        let find_reloc = |blob: &aries_mxq::BlobDesc, target_addr: u64| -> Option<RelocGroup> {
            blob.inline_reloc.clone().or_else(|| {
                bundle
                    .reloc_groups
                    .iter()
                    .find(|rg| rg.target_blobs.iter().any(|tb| tb.blob_addr == target_addr))
                    .cloned()
            })
        };

        let mut inst_blobs = Vec::new();
        let mut boot_blobs = Vec::new();
        let mut inst_cursor = 0u64;

        let mut collect_blob = |blob: &aries_mxq::BlobDesc| -> Result<()> {
            let addrs = blob.addrs_for_mode(exec_mode);
            if addrs.is_empty() {
                return Ok(());
            }
            let raw = archive.blob_bytes(blob);
            for target_addr in addrs {
                if blob.kind == BlobKind::Instruction && target_addr >= ARIES_DRAM_BASE {
                    let slot_offset = inst_cursor;
                    inst_cursor += align_up_64(raw.len()) as u64;
                    inst_blobs.push(TemplateInstBlob {
                        compiled_addr: target_addr,
                        slot_offset,
                        raw: raw.to_vec(),
                        reloc: find_reloc(blob, target_addr),
                    });
                } else if blob.kind == BlobKind::ImemBootstrap && target_addr < ARIES_DRAM_BASE {
                    let core_seq = imem_addr_to_core_seq(target_addr).ok_or_else(|| {
                        ExtRuntimeError::Validation(format!(
                            "{}: unrecognized IMEM bootstrap address 0x{target_addr:010x}",
                            meta.template_mxq
                        ))
                    })?;
                    let mut bytes = raw.to_vec();
                    if bytes.len() == 128 && bytes[72..].iter().all(|&b| b == 0) {
                        bytes.truncate(72);
                    }
                    boot_blobs.push(TemplateBootBlob {
                        core_seq,
                        raw: bytes,
                        reloc: find_reloc(blob, target_addr),
                    });
                }
            }
            Ok(())
        };

        for blob in &bundle.static_blobs {
            collect_blob(blob)?;
        }
        if let Some(vid) = selected_v8_variant {
            for blob in &bundle.instruction_blobs {
                if blob.variant_id.is_none_or(|bvid| bvid == vid) {
                    collect_blob(blob)?;
                }
            }
        }
        boot_blobs.sort_by_key(|b| b.core_seq);

        let inst_slot = if inst_cursor > 0 {
            Some(alloc.alloc_in_bank(dev, 0, inst_cursor.max(65_536))?)
        } else {
            None
        };

        Ok(Self {
            name: meta.template_mxq.clone(),
            bits: meta.bits,
            exec_mode,
            k,
            n,
            in_is_16,
            out_is_16,
            w6,
            in_bytes: in_row_padded,
            out_bytes: out_row_padded,
            in_scale,
            in_compiled,
            out_compiled,
            weg_compiled,
            prm_compiled,
            weg_slabs,
            weg_strides,
            prm_slab: Some(prm_slab),
            prm_stride: prm_stride as u64,
            inst_slot,
            inst_blobs,
            boot_blobs,
            out_scales,
            out_scales_per_expert: meta.out_scales_per_expert,
            max_w_l2,
            cpu_experts: Vec::new(),
            num_slots,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_slot(
        &self,
        slot: usize,
        x_f32: &[f32],
        backend: &PackBackend,
        dev: Option<&Arc<dyn AriesDevice>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
    ) -> Result<()> {
        if slot >= self.num_slots {
            return Err(ExtRuntimeError::Validation(format!(
                "{}: expert slot {slot} >= {}",
                self.name, self.num_slots
            )));
        }
        let sc0 = slot * self.out_scales_per_expert;
        let out_scales = &self.out_scales[sc0..sc0 + self.out_scales_per_expert];
        let max_w_l2 = self.max_w_l2[slot];

        if matches!(backend, PackBackend::CpuSim) {
            let sim = &self.cpu_experts[slot];
            if self.in_is_16 {
                let mut x_q16 = vec![0i32; if self.w6 { 2 * self.k } else { self.k }];
                let dyn_in = if self.w6 {
                    crate::pack_llm::quantize_input_dynamic_a16_w6_i32(
                        &x_f32[..self.k],
                        max_w_l2,
                        &mut x_q16,
                    )
                } else {
                    crate::pack_llm::quantize_input_dynamic_a16_i32(
                        &x_f32[..self.k],
                        max_w_l2,
                        &mut x_q16,
                    )
                };
                let inv_ratio = dyn_in / self.in_scale.max(1e-12);
                sim.run_a16_into(&x_q16, out_scales, inv_ratio, &mut dst[..self.n]);
            } else {
                let mut x_u8 = vec![0u8; self.k];
                let amax = crate::host_simd::amax_f32(&x_f32[..self.k]);
                let dyn_in = (amax / 127.0).max(1e-7);
                crate::host_simd::quantize_a8_into(&x_f32[..self.k], 1.0 / dyn_in, &mut x_u8);
                let x_q8: Vec<i8> = x_u8.into_iter().map(|b| b as i8).collect();
                let inv_ratio = dyn_in / self.in_scale.max(1e-12);
                sim.run_i8_into(&x_q8, out_scales, inv_ratio, &mut dst[..self.n]);
            }
            return Ok(());
        }

        let dev = dev.ok_or_else(|| ExtRuntimeError::Validation("no device".into()))?;
        let io = io.ok_or_else(|| ExtRuntimeError::Validation("no shared I/O arena".into()))?;
        let (in_phy, out_phy) = io.io_phys_addrs();

        // Build exact per-expert relocation overrides redirecting template weight/param bases to
        // expert `slot`'s offsets inside the 4-bank DDR slabs, and template instruction streams to
        // our reusable Bank-0 dynamic instruction dispatch slot.
        let mut redirects: Vec<(u64, u64)> = Vec::with_capacity(12 + self.inst_blobs.len());
        redirects.push((self.in_compiled, in_phy));
        redirects.push((self.out_compiled, out_phy));
        for b in 0..MOE_DDR_BANKS {
            if let (Some(c_addr), Some(p_addr)) =
                (self.weg_compiled[b], self.expert_weg_addr(slot, b))
            {
                redirects.push((c_addr, p_addr));
            }
        }
        if let (Some(c_addr), Some(p_addr)) = (self.prm_compiled, self.expert_prm_addr(slot)) {
            redirects.push((c_addr, p_addr));
        }
        let inst_base = self.inst_slot.as_ref().map(DdrAllocation::phy_addr);
        if let Some(base) = inst_base {
            for ib in &self.inst_blobs {
                redirects.push((ib.compiled_addr, base + ib.slot_offset));
            }
        }
        let empty_windows: [Option<BankWindow>; ARIES_MAX_DDR_BANKS] = [None; ARIES_MAX_DDR_BANKS];

        // Relocate and upload instruction blobs for this expert into `inst_slot`.
        if let Some(base) = inst_base {
            for ib in &self.inst_blobs {
                let mut patched = ib.raw.clone();
                if let Some(ref rg) = ib.reloc {
                    apply_reloc_redirected(&mut patched, rg, &empty_windows, &redirects)?;
                }
                upload_ddr_init(dev.as_ref(), base + ib.slot_offset, &patched)?;
            }
        }

        // Relocate IMEM bootstraps to point at `inst_slot`.
        let mut boots: Vec<(usize, Vec<u8>)> = Vec::with_capacity(self.boot_blobs.len());
        for bb in &self.boot_blobs {
            let mut patched = bb.raw.clone();
            if let Some(ref rg) = bb.reloc {
                apply_reloc_redirected(&mut patched, rg, &empty_windows, &redirects)?;
            }
            boots.push((bb.core_seq, patched));
        }
        validate_imem_boots_for_mode(&self.name, self.exec_mode, &boots)?;

        let call = DynamicExpertCall {
            name: &self.name,
            exec_mode: self.exec_mode,
            imem_boots: &boots,
            k: self.k,
            n: self.n,
            in_is_16: self.in_is_16,
            out_is_16: self.out_is_16,
            w6: self.w6,
            in_bytes: self.in_bytes,
            out_bytes: self.out_bytes,
            in_scale: self.in_scale,
            max_w_l2,
            out_scales,
            timeout_ms,
        };
        io.dispatch_dynamic_expert(dev.as_ref(), &call, x_f32, dst, npu_ns)
    }
}

/// Collection of one or more [`MoeExpertGroup`]s covering all `num_experts` experts of one
/// projection role (`gate_up`, `up`, or `down`).
///
/// Supports both homogeneous widths (MiniCPM5, Cascade-3, Inkling-2) and heterogeneous per-expert
/// widths (e.g., Qwen4-35B `W4` most-routed + `W2` least-routed in the same layer!).
pub struct MoeExpertBank {
    k: usize,
    n: usize,
    groups: Vec<MoeExpertGroup>,
    /// `expert_map[expert_id] = (group_idx, slot_within_group)`.
    expert_map: Vec<(usize, usize)>,
}

impl MoeExpertBank {
    pub(crate) fn load(
        reader: &MxqPackArchive,
        meta: &MoeBankMeta,
        num_experts: usize,
        backend: &PackBackend,
        dev: Option<&Arc<dyn AriesDevice>>,
        alloc: &mut BankAllocator,
    ) -> Result<Self> {
        let mut groups = Vec::with_capacity(meta.groups.len());
        let mut expert_map: Vec<Option<(usize, usize)>> = vec![None; num_experts];

        for (g_idx, g_meta) in meta.groups.iter().enumerate() {
            let group = MoeExpertGroup::load(reader, g_meta, meta.k, meta.n, backend, dev, alloc)?;
            for (slot, &eid) in g_meta.expert_ids.iter().enumerate() {
                if eid >= num_experts {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{}: expert_id {eid} >= num_experts {num_experts}",
                        g_meta.template_mxq
                    )));
                }
                if expert_map[eid].is_some() {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{}: duplicate expert_id {eid}",
                        g_meta.template_mxq
                    )));
                }
                expert_map[eid] = Some((g_idx, slot));
            }
            groups.push(group);
        }

        let resolved: Vec<(usize, usize)> = expert_map
            .into_iter()
            .enumerate()
            .map(|(eid, entry)| {
                entry.ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "MoE bank missing assignment for expert_id {eid}"
                    ))
                })
            })
            .collect::<Result<_>>()?;

        Ok(Self {
            k: meta.k,
            n: meta.n,
            groups,
            expert_map: resolved,
        })
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.k, self.n)
    }

    pub fn num_experts(&self) -> usize {
        self.expert_map.len()
    }

    pub fn num_groups(&self) -> usize {
        self.groups.len()
    }

    pub fn group_for_expert(&self, expert_id: usize) -> Option<(&MoeExpertGroup, usize)> {
        self.expert_map
            .get(expert_id)
            .map(|&(g, slot)| (&self.groups[g], slot))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_expert(
        &self,
        expert_id: usize,
        x_f32: &[f32],
        backend: &PackBackend,
        dev: Option<&Arc<dyn AriesDevice>>,
        io: Option<&mut SharedIoArena>,
        timeout_ms: u32,
        dst: &mut [f32],
        npu_ns: &mut u64,
    ) -> Result<()> {
        let &(g_idx, slot) = self.expert_map.get(expert_id).ok_or_else(|| {
            ExtRuntimeError::Validation(format!(
                "MoE expert_id {expert_id} out of range (num_experts={})",
                self.expert_map.len()
            ))
        })?;
        self.groups[g_idx].dispatch_slot(slot, x_f32, backend, dev, io, timeout_ms, dst, npu_ns)
    }
}

// ============================================================================
// Complete MoE Layer Dispatch (Router + Optional Shared Expert + Routed Bank)
// ============================================================================

/// Optional always-active shared expert (supports both SwiGLU and 2-proj ReLU^2).
pub(crate) enum SharedExpertBlock {
    SwiGlu {
        inter: usize,
        gate_up: MlpGateUp,
        down_proj: ShardedProj,
        down_smooth_inv: Option<Vec<f32>>,
    },
    Relu2 {
        inter: usize,
        up_proj: ShardedProj,
        down_proj: ShardedProj,
        down_smooth_inv: Option<Vec<f32>>,
    },
}

/// Complete runtime dispatcher for one MoE FFN layer.
pub struct MoeLayerDispatch {
    hidden_size: usize,
    moe_inter: usize,
    activation: MoeActivation,
    router: MoeRouter,
    shared: Option<SharedExpertBlock>,
    /// Optional scalar gate vector `[hidden_size]` applied as `sigmoid(dot(x, w)) * shared_out`
    /// (Qwen4-35B-A3B `shared_expert_gate.weight [1, H]`).
    shared_gate: Option<Vec<f32>>,
    up_bank: MoeExpertBank,
    down_bank: MoeExpertBank,
}

/// Reusable host scratch buffers for [`MoeLayerDispatch::forward_token`].
pub struct MoeScratch {
    pub routed: Vec<(usize, f32)>,
    pub up_buf: Vec<f32>,
    pub act_buf: Vec<f32>,
    pub expert_out: Vec<f32>,
    pub shared_up_buf: Vec<f32>,
    pub shared_act_buf: Vec<f32>,
}

impl MoeScratch {
    pub fn new(hidden_size: usize, max_moe_inter: usize, max_shared_inter: usize, top_k: usize) -> Self {
        Self {
            routed: Vec::with_capacity(top_k),
            up_buf: vec![0.0; 2 * max_moe_inter],
            act_buf: vec![0.0; max_moe_inter],
            expert_out: vec![0.0; hidden_size],
            shared_up_buf: vec![0.0; 2 * max_shared_inter],
            shared_act_buf: vec![0.0; max_shared_inter],
        }
    }
}

impl MoeLayerDispatch {
    /// Load one MoE layer (`layer_{l:02}`) from an `.mxqpack` archive.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_layer(
        reader: &MxqPackArchive,
        layer_idx: usize,
        hidden_size: usize,
        backend: &PackBackend,
        dev: Option<&Arc<dyn AriesDevice>>,
        alloc: &mut BankAllocator,
        io: Option<&SharedIoArena>,
        shared_io: bool,
    ) -> Result<Self> {
        let prefix = format!("layer_{layer_idx:02}");
        let meta_name = format!("{prefix}_moe_meta.json");
        let meta_raw = reader.read_entry(&meta_name)?;
        let meta: MoeLayerMeta = serde_json::from_slice(&meta_raw)
            .map_err(|e| ExtRuntimeError::Validation(format!("{meta_name}: {e}")))?;
        if meta.version != 1 {
            return Err(ExtRuntimeError::Validation(format!(
                "{meta_name}: unsupported MoE slab version {}",
                meta.version
            )));
        }

        let router_w = read_host_f32(reader, &format!("{prefix}_moe_router_w"))?;
        let router_bias = read_host_f32_opt(reader, &format!("{prefix}_moe_router_bias"))?;
        let router = MoeRouter::new(
            router_w,
            router_bias,
            hidden_size,
            meta.num_experts,
            meta.top_k,
            meta.routed_scaling_factor,
            meta.norm_topk_prob,
            meta.scoring,
        )?;

        let shared = if meta.shared_intermediate_size > 0 {
            let si = meta.shared_intermediate_size;
            let down_smooth_inv = read_host_f32_opt(reader, &format!("{prefix}_shared_down_in_smooth_inv"))?;
            if meta.activation.is_gated() {
                let gu_name = format!("{prefix}_shared_gate_up_proj");
                let gate_up = if has_proj_entry(reader, &gu_name) {
                    let p = load_sharded_proj(reader, &gu_name, backend, dev, alloc, io, shared_io)?;
                    p.validate_dims(hidden_size, 2 * si, &gu_name)?;
                    MlpGateUp::Fused(p)
                } else {
                    let g_name = format!("{prefix}_shared_gate_proj");
                    let u_name = format!("{prefix}_shared_up_proj");
                    let gate = load_sharded_proj(reader, &g_name, backend, dev, alloc, io, shared_io)?;
                    gate.validate_dims(hidden_size, si, &g_name)?;
                    let up = load_sharded_proj(reader, &u_name, backend, dev, alloc, io, shared_io)?;
                    up.validate_dims(hidden_size, si, &u_name)?;
                    MlpGateUp::Separate { gate, up }
                };
                let d_name = format!("{prefix}_shared_down_proj");
                let down_proj = load_sharded_proj(reader, &d_name, backend, dev, alloc, io, shared_io)?;
                down_proj.validate_dims(si, hidden_size, &d_name)?;
                Some(SharedExpertBlock::SwiGlu {
                    inter: si,
                    gate_up,
                    down_proj,
                    down_smooth_inv,
                })
            } else {
                let u_name = format!("{prefix}_shared_up_proj");
                let d_name = format!("{prefix}_shared_down_proj");
                let up_proj = load_sharded_proj(reader, &u_name, backend, dev, alloc, io, shared_io)?;
                up_proj.validate_dims(hidden_size, si, &u_name)?;
                let down_proj = load_sharded_proj(reader, &d_name, backend, dev, alloc, io, shared_io)?;
                down_proj.validate_dims(si, hidden_size, &d_name)?;
                Some(SharedExpertBlock::Relu2 {
                    inter: si,
                    up_proj,
                    down_proj,
                    down_smooth_inv,
                })
            }
        } else {
            None
        };

        let shared_gate = read_host_f32_opt(reader, &format!("{prefix}_shared_expert_gate"))?;
        if let Some(ref sg) = shared_gate {
            validate_length(
                &format!("{prefix}_shared_expert_gate"),
                "element",
                sg.len(),
                hidden_size,
            )?;
        }

        let expected_up_n = if meta.activation.is_gated() {
            2 * meta.moe_intermediate_size
        } else {
            meta.moe_intermediate_size
        };
        if meta.up_bank.k != hidden_size || meta.up_bank.n != expected_up_n {
            return Err(ExtRuntimeError::Validation(format!(
                "{meta_name}: up_bank dims ({}, {}) != expected ({hidden_size}, {expected_up_n})",
                meta.up_bank.k, meta.up_bank.n
            )));
        }
        if meta.down_bank.k != meta.moe_intermediate_size || meta.down_bank.n != hidden_size {
            return Err(ExtRuntimeError::Validation(format!(
                "{meta_name}: down_bank dims ({}, {}) != expected ({}, {hidden_size})",
                meta.down_bank.k, meta.down_bank.n, meta.moe_intermediate_size
            )));
        }

        let up_bank = MoeExpertBank::load(reader, &meta.up_bank, meta.num_experts, backend, dev, alloc)?;
        let down_bank = MoeExpertBank::load(reader, &meta.down_bank, meta.num_experts, backend, dev, alloc)?;

        Ok(Self {
            hidden_size,
            moe_inter: meta.moe_intermediate_size,
            activation: meta.activation,
            router,
            shared,
            shared_gate,
            up_bank,
            down_bank,
        })
    }

    pub fn has_shared_gate(&self) -> bool {
        self.shared_gate.is_some()
    }

    pub fn router(&self) -> &MoeRouter {
        &self.router
    }

    pub fn up_bank(&self) -> &MoeExpertBank {
        &self.up_bank
    }

    pub fn down_bank(&self) -> &MoeExpertBank {
        &self.down_bank
    }

    /// Execute one token through the MoE layer (`xn_raw` = unrotated post-norm hidden state for
    /// the host router; `xn_rot` = optionally Hadamard-rotated input for NPU projections),
    /// writing the combined `(shared + weighted top-k routed)` output into `dst[0..H]`.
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
        let h = self.hidden_size;
        let mi = self.moe_inter;
        dst[..h].fill(0.0);

        // 1. Optional shared expert (always active).
        if let Some(ref shared) = self.shared {
            match shared {
                SharedExpertBlock::SwiGlu {
                    inter,
                    gate_up,
                    down_proj,
                    down_smooth_inv,
                } => {
                    let si = *inter;
                    match gate_up {
                        MlpGateUp::Fused(gu) => {
                            run_sharded_proj::<TRACE>(
                                gu,
                                xn_rot,
                                backend,
                                dev,
                                io.as_deref_mut(),
                                timeout_ms,
                                &mut sc.shared_up_buf[..2 * si],
                                npu_ns,
                            )?;
                        }
                        MlpGateUp::Separate { gate, up } => {
                            run_sharded_proj::<TRACE>(
                                gate,
                                xn_rot,
                                backend,
                                dev,
                                io.as_deref_mut(),
                                timeout_ms,
                                &mut sc.shared_up_buf[..si],
                                npu_ns,
                            )?;
                            run_sharded_proj::<TRACE>(
                                up,
                                xn_rot,
                                backend,
                                dev,
                                io.as_deref_mut(),
                                timeout_ms,
                                &mut sc.shared_up_buf[si..2 * si],
                                npu_ns,
                            )?;
                        }
                    }
                    self.activation
                        .apply(&sc.shared_up_buf[..2 * si], si, &mut sc.shared_act_buf[..si]);
                    apply_prep_inplace(
                        &mut sc.shared_act_buf[..si],
                        hadamard_blk,
                        down_smooth_inv.as_deref(),
                    );
                    run_sharded_proj::<TRACE>(
                        down_proj,
                        &sc.shared_act_buf[..si],
                        backend,
                        dev,
                        io.as_deref_mut(),
                        timeout_ms,
                        &mut dst[..h],
                        npu_ns,
                    )?;
                }
                SharedExpertBlock::Relu2 {
                    inter,
                    up_proj,
                    down_proj,
                    down_smooth_inv,
                } => {
                    let si = *inter;
                    run_sharded_proj::<TRACE>(
                        up_proj,
                        xn_rot,
                        backend,
                        dev,
                        io.as_deref_mut(),
                        timeout_ms,
                        &mut sc.shared_up_buf[..si],
                        npu_ns,
                    )?;
                    MoeActivation::Relu2.apply(
                        &sc.shared_up_buf[..si],
                        si,
                        &mut sc.shared_act_buf[..si],
                    );
                    apply_prep_inplace(
                        &mut sc.shared_act_buf[..si],
                        hadamard_blk,
                        down_smooth_inv.as_deref(),
                    );
                    run_sharded_proj::<TRACE>(
                        down_proj,
                        &sc.shared_act_buf[..si],
                        backend,
                        dev,
                        io.as_deref_mut(),
                        timeout_ms,
                        &mut dst[..h],
                        npu_ns,
                    )?;
                }
            }
            if let Some(ref sg_w) = self.shared_gate {
                let g = sigmoid_f32(crate::host_simd::dot_f32(&xn_raw[..h], sg_w));
                for d in &mut dst[..h] {
                    *d *= g;
                }
            }
        }

        // 2. Host router selects active top-k experts.
        self.router.route_into(xn_raw, &mut sc.routed);
        let up_n = self.up_bank.n;

        // 3. Dynamically dispatch each selected expert at its 4-bank DDR slab offset and accumulate.
        for &(eid, weight) in &sc.routed {
            self.up_bank.dispatch_expert(
                eid,
                xn_rot,
                backend,
                dev,
                io.as_deref_mut(),
                timeout_ms,
                &mut sc.up_buf[..up_n],
                npu_ns,
            )?;
            self.activation
                .apply(&sc.up_buf[..up_n], mi, &mut sc.act_buf[..mi]);
            if hadamard_blk > 1 {
                fwht_blocks_inplace(&mut sc.act_buf[..mi], hadamard_blk);
            }
            self.down_bank.dispatch_expert(
                eid,
                &sc.act_buf[..mi],
                backend,
                dev,
                io.as_deref_mut(),
                timeout_ms,
                &mut sc.expert_out[..h],
                npu_ns,
            )?;
            for (d, &e_val) in dst[..h].iter_mut().zip(&sc.expert_out[..h]) {
                *d += e_val * weight;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack_llm::open_mock_device;
    use crate::pack_qwen::tests::{SynthEntry, build_synthetic_i8_mxq, write_synthetic_pack};
    use crate::schema::ArchFamily;
    use serde_json::json;

    #[test]
    fn router_softmax_and_sigmoid_with_bias_top_k_deterministic() {
        // 4 experts, H = 2: weight rows align with distinct directions.
        let w = vec![
            1.0, 0.0, // e0 -> dot = 1.0
            0.0, 1.0, // e1 -> dot = 2.0
            1.0, 1.0, // e2 -> dot = 3.0
            -1.0, 0.0, // e3 -> dot = -1.0
        ];
        let x = [1.0f32, 2.0];
        let r_soft = MoeRouter::new(
            w.clone(),
            None,
            2,
            4,
            2,
            3.66,
            true,
            RouterScoring::SoftmaxTopK,
        )
        .unwrap();
        let top = r_soft.route(&x);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].0, 2);
        assert_eq!(top[1].0, 1);
        let sum_w: f32 = top.iter().map(|(_, wt)| *wt).sum();
        assert!((sum_w - 3.66).abs() < 1e-4, "sum_w={sum_w}");

        // SigmoidWithBiasTopK: bias flips selection to e0 + e2 while weights stay pure sigmoid.
        let r_sig = MoeRouter::new(
            w,
            Some(vec![5.0, 0.0, 0.0, 0.0]),
            2,
            4,
            2,
            2.5,
            true,
            RouterScoring::SigmoidWithBiasTopK,
        )
        .unwrap();
        let top_sig = r_sig.route(&x);
        assert_eq!(top_sig[0].0, 0);
        assert_eq!(top_sig[1].0, 2);
        let sum_sig: f32 = top_sig.iter().map(|(_, wt)| *wt).sum();
        assert!((sum_sig - 2.5).abs() < 1e-4, "sum_sig={sum_sig}");
        // Even though e0 had a huge selection bias, its raw sigmoid(1.0) < sigmoid(3.0) so e2 gets higher weight.
        assert!(top_sig[1].1 > top_sig[0].1);
    }

    #[test]
    fn moe_activations_swiglu_clamped_and_relu2() {
        let mut dst = [0.0f32; 4];
        MoeActivation::Relu2.apply(&[-2.0, 0.0, 3.0, 1.5], 4, &mut dst);
        assert_eq!(dst, [0.0, 0.0, 9.0, 2.25]);

        let raw_gu = [10.0, -10.0, 2.0, 0.0, 5.0, 5.0, -5.0, 1.0];
        let mut plain = [0.0f32; 4];
        MoeActivation::swiglu().apply(&raw_gu, 4, &mut plain);
        let mut clamped = [0.0f32; 4];
        MoeActivation::SwiGlu {
            gate_clamp: Some(3.0),
            up_clamp: Some(2.0),
        }
        .apply(&raw_gu, 4, &mut clamped);
        assert!(clamped[0].abs() < plain[0].abs());
        assert!((clamped[0] - silu_f32(3.0) * 2.0).abs() < 1e-5);
    }

    /// Build a synthetic 64x64 W8 @WEG/@PRM slice whose output is `scale * x` (identity diagonal).
    fn diag_weg_prm(diag_val: i8) -> (Vec<u8>, Vec<u8>) {
        let mut weg = vec![0u8; 64 * 64];
        for i in 0..64 {
            weg[i * 64 + i] = diag_val as u8;
        }
        let mut prm = vec![0u8; 512];
        prm[192..256].fill(1);
        prm[320..384].fill(1);
        prm[496] = 7; // unity requantization
        (weg, prm)
    }

    #[test]
    fn moe_expert_bank_heterogeneous_groups_cpu_sim_and_mock_4bank_offsets() {
        // 4 experts split across 2 heterogeneous groups: group 0 holds experts [0, 2], group 1 holds [1, 3].
        let (w0, p0) = diag_weg_prm(1);
        let (w1, p1) = diag_weg_prm(2);
        let (w2, p2) = diag_weg_prm(3);
        let (w3, p3) = diag_weg_prm(4);

        let tmpl0 = build_synthetic_i8_mxq(64, 64, &w0, &p0, &[1.0 / 127.0]);
        let tmpl1 = build_synthetic_i8_mxq(64, 64, &w1, &p1, &[1.0 / 127.0]);

        let mut g0_weg = Vec::new();
        g0_weg.extend_from_slice(&w0);
        g0_weg.extend_from_slice(&w2);
        let mut g0_prm = Vec::new();
        g0_prm.extend_from_slice(&p0);
        g0_prm.extend_from_slice(&p2);

        let mut g1_weg = Vec::new();
        g1_weg.extend_from_slice(&w1);
        g1_weg.extend_from_slice(&w3);
        let mut g1_prm = Vec::new();
        g1_prm.extend_from_slice(&p1);
        g1_prm.extend_from_slice(&p3);

        let bank_meta = MoeBankMeta {
            k: 64,
            n: 64,
            groups: vec![
                MoeGroupMeta {
                    bits: 8,
                    template_mxq: "moe_g0_tmpl.mxq".into(),
                    expert_ids: vec![0, 2],
                    weg_entries: [Some("moe_g0_weg_b0".into()), None, None, None],
                    weg_per_expert_bytes: [4096, 0, 0, 0],
                    prm_entry: "moe_g0_prm".into(),
                    prm_per_expert_bytes: 512,
                    out_scales_entry: "moe_g0_out_scales".into(),
                    out_scales_per_expert: 1,
                    max_w_l2_entry: "moe_g0_max_w_l2".into(),
                },
                MoeGroupMeta {
                    bits: 8,
                    template_mxq: "moe_g1_tmpl.mxq".into(),
                    expert_ids: vec![1, 3],
                    weg_entries: [Some("moe_g1_weg_b0".into()), None, None, None],
                    weg_per_expert_bytes: [4096, 0, 0, 0],
                    prm_entry: "moe_g1_prm".into(),
                    prm_per_expert_bytes: 512,
                    out_scales_entry: "moe_g1_out_scales".into(),
                    out_scales_per_expert: 1,
                    max_w_l2_entry: "moe_g1_max_w_l2".into(),
                },
            ],
        };

        let entries = vec![
            SynthEntry::mxq("moe_g0_tmpl.mxq", tmpl0),
            SynthEntry::mxq("moe_g1_tmpl.mxq", tmpl1),
            SynthEntry::raw_bytes("moe_g0_weg_b0", g0_weg),
            SynthEntry::raw_bytes("moe_g0_prm", g0_prm),
            SynthEntry::tensor("moe_g0_out_scales", vec![2], &[1.0 / 127.0, 1.0 / 127.0]),
            SynthEntry::tensor("moe_g0_max_w_l2", vec![2], &[1.0, 3.0]),
            SynthEntry::raw_bytes("moe_g1_weg_b0", g1_weg),
            SynthEntry::raw_bytes("moe_g1_prm", g1_prm),
            SynthEntry::tensor("moe_g1_out_scales", vec![2], &[1.0 / 127.0, 1.0 / 127.0]),
            SynthEntry::tensor("moe_g1_max_w_l2", vec![2], &[2.0, 4.0]),
        ];
        let pack = write_synthetic_pack(ArchFamily::MiniCpm5MoE, json!({}), 0, &entries);
        let reader = MxqPackArchive::open(&pack.0).unwrap();

        // 1. CpuSim: verify every expert_id dispatches its exact slab slice (1x, 2x, 3x, 4x).
        let mut alloc_sim = BankAllocator::new(4);
        let bank_sim = MoeExpertBank::load(
            &reader,
            &bank_meta,
            4,
            &PackBackend::CpuSim,
            None,
            &mut alloc_sim,
        )
        .unwrap();
        assert_eq!(bank_sim.num_experts(), 4);
        assert_eq!(bank_sim.num_groups(), 2);

        // Place a 1.0 reference peak at index 1 so dynamic A8 quantization encodes x[0] = 0.2
        // as q8 = 25; diagonal weights 1..4 then produce 25, 50, 75, 100 without i8 saturation.
        let x: Vec<f32> = (0..64)
            .map(|i| match i {
                0 => 0.2,
                1 => 1.0,
                _ => 0.0,
            })
            .collect();
        let mut y = [0.0f32; 64];
        let mut ns = 0u64;
        let mut first_vals = Vec::new();
        for eid in 0..4 {
            bank_sim
                .dispatch_expert(eid, &x, &PackBackend::CpuSim, None, None, 1000, &mut y, &mut ns)
                .unwrap();
            first_vals.push(y[0]);
        }
        // Experts 0..3 have diagonal weights 1, 2, 3, 4 so outputs must scale linearly 1:2:3:4.
        assert!((first_vals[1] / first_vals[0] - 2.0).abs() < 1e-3, "{first_vals:?}");
        assert!((first_vals[2] / first_vals[0] - 3.0).abs() < 1e-3, "{first_vals:?}");
        assert!((first_vals[3] / first_vals[0] - 4.0).abs() < 1e-3, "{first_vals:?}");

        // 2. Mock backend: verify DDR slab allocations, exact offset stride addressing, and dispatch.
        let opts = crate::pack_llm::PackLlmOptions {
            backend: PackBackend::Mock,
            num_banks: 4,
            ..crate::pack_llm::PackLlmOptions::default()
        };
        let dev: Arc<dyn AriesDevice> = open_mock_device(&opts);
        dev.lock_cores(
            aries_ioctl::CoreSelection::all(),
            aries_ioctl::LockCoreMode::All,
        )
        .unwrap();
        let mut alloc = BankAllocator::new(4);
        let mut io = SharedIoArena::new(&dev, &mut alloc, 65_536, 65_536, true, true).unwrap();
        let bank_mock = MoeExpertBank::load(
            &reader,
            &bank_meta,
            4,
            &PackBackend::Mock,
            Some(&dev),
            &mut alloc,
        )
        .unwrap();
        let (g0, s0) = bank_mock.group_for_expert(0).unwrap();
        let (g0_2, s2) = bank_mock.group_for_expert(2).unwrap();
        assert_eq!(s0, 0);
        assert_eq!(s2, 1);
        assert_eq!(
            g0_2.expert_weg_addr(s2, 0).unwrap() - g0.expert_weg_addr(s0, 0).unwrap(),
            4096
        );
        assert_eq!(
            g0_2.expert_prm_addr(s2).unwrap() - g0.expert_prm_addr(s0).unwrap(),
            512
        );
        // Dispatch every expert through MockDevice + SharedIoArena.
        for eid in 0..4 {
            bank_mock
                .dispatch_expert(
                    eid,
                    &x,
                    &PackBackend::Mock,
                    Some(&dev),
                    Some(&mut io),
                    1000,
                    &mut y,
                    &mut ns,
                )
                .unwrap();
        }
        let _ = dev.unlock_cores(aries_ioctl::CoreSelection::all());
    }

    #[test]
    fn swiglu_softcap_activation_and_serde_roundtrip() {
        let act = MoeActivation::SwiGluSoftcap {
            gate_softcap: 4.0,
            up_softcap: 25.0,
        };
        assert!(act.is_gated());
        let json = serde_json::to_string(&act).unwrap();
        assert!(json.contains("\"swiglu_softcap\""), "got {json}");
        let parsed: MoeActivation = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, act);
        let alias_parsed: MoeActivation = serde_json::from_str(
            r#"{"kind":"swi_glu_softcap","gate_softcap":4.0,"up_softcap":25.0}"#,
        )
        .unwrap();
        assert_eq!(alias_parsed, act);

        let raw_up = [-2.0f32, 0.5, 10.0, 1.0, -5.0, 100.0];
        let mut dst = [0.0f32; 3];
        act.apply(&raw_up, 3, &mut dst);
        for i in 0..3 {
            let g = raw_up[i];
            let u = raw_up[3 + i];
            let want = (crate::portable_math::portable_tanh_f32(g / 4.0) * 4.0)
                * sigmoid_f32(g)
                * (crate::portable_math::portable_tanh_f32(u / 25.0) * 25.0);
            assert!((dst[i] - want).abs() < 1e-6);
        }
    }
}
