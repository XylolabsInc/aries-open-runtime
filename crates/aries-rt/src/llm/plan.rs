// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Validate batch-one dynamic-embedding MXQv7/MXQv8 decoder layouts.

use super::{KvCacheState, KvRegion, invalid};
use crate::error::Result;
use crate::memory::imem_addr_to_core_seq;
use aries_ioctl::ARIES_DRAM_BANK_SIZE;
use aries_mxq::{
    ARIES_DRAM_BASE, BlobKind, CoreMode, HfAriesConfig, ModeVariantTable, MxqArchive,
    TargetLocation, TensorDesc,
};
use std::collections::BTreeSet;

pub(super) struct DecoderPlan {
    pub variants: Option<ModeVariantTable>,
    pub has_fallback_variant: bool,
    pub chunk_size: usize,
    pub cache: KvCacheState,
}

fn address(locations: &[TargetLocation], mode: CoreMode) -> Result<u64> {
    let mut matched = locations.iter().filter(|l| l.core_mode() == Some(mode));
    match (matched.next(), matched.next()) {
        (Some(loc), None) if loc.is_ddr() => Ok(loc.npu_addr),
        _ => Err(invalid(format!("expected one DDR location for {mode}"))),
    }
}

fn kv_width(config: &HfAriesConfig, hidden: usize) -> Result<usize> {
    let head_dim = config.head_dim.or_else(|| {
        let n = config.num_attention_heads?;
        (n > 0 && hidden.is_multiple_of(n)).then(|| hidden / n)
    });
    head_dim
        .and_then(|d| d.checked_mul(config.num_key_value_heads?))
        .filter(|&w| w > 0)
        .ok_or_else(|| invalid("missing or invalid KV head dimensions"))
}

impl DecoderPlan {
    pub fn validate(
        archive: &MxqArchive<'_>,
        config: &HfAriesConfig,
        mode: CoreMode,
        hidden: usize,
        vocab: usize,
    ) -> Result<Self> {
        let [bundle] = archive.bundles.as_slice() else {
            return Err(invalid("expected a single compiled decoder bundle"));
        };
        let fmt = archive.header.format_version;
        if !matches!(fmt, 7 | 8)
            || archive.header.target_arch != 3
            || archive.header.flags != 0
            || mode == CoreMode::Multi
            || archive.graph.subgraphs.iter().any(|s| s.is_unsupported)
        {
            return Err(invalid("expected an unencrypted ARIES MXQv7/MXQv8 decoder"));
        }
        let ([input], [output]) = (bundle.inputs.as_slice(), bundle.outputs.as_slice()) else {
            return Err(invalid(
                "expected one embedding input and one logits output",
            ));
        };
        let supported_in_dtype = matches!(
            input.dtype_code,
            TensorDesc::DTYPE_INT8 | TensorDesc::DTYPE_FP16
        );
        let supported_out_dtype = matches!(
            output.dtype_code,
            TensorDesc::DTYPE_INT8 | TensorDesc::DTYPE_FP16
        );
        let valid_out_dynamic = !output.has_dynamic_axis() || output.dynamic_axes == [-1, 0, -1];
        if !supported_in_dtype
            || input.dynamic_axes != [-1, 0, -1]
            || input.sg_map.is_some()
            || input.padded_shape != input.logical_shape
            || input.logical_shape.map(|x| x as usize) != [1, 1, hidden]
            || !supported_out_dtype
            || !valid_out_dynamic
            || output.logical_shape.map(|x| x as usize) != [1, 1, vocab]
        {
            return Err(invalid(
                "unsupported embedding/logit layout or config dimension mismatch",
            ));
        }

        let variants = if fmt == 8 {
            let table = bundle
                .variant_tables
                .iter()
                .find(|t| t.mode == Some(mode))
                .ok_or_else(|| invalid(format!("missing @IVG for {mode}")))?;
            if table.variants.is_empty()
                || table.variants.iter().any(|v| {
                    v.conditions.iter().any(|c| {
                        !matches!((c.cond_type, c.axis), (3, 0x2001) | (8, 2))
                            || !(1..=6).contains(&c.op)
                    })
                })
            {
                return Err(invalid("missing variants or unsupported @IVG predicate"));
            }
            Some(table.clone())
        } else {
            None
        };

        let input_addr = address(&input.locations, mode)?;
        let output_addr = address(&output.locations, mode)?;
        let chunk_size = config.prefill_chunk_size(mode);
        let input_len = chunk_size
            .checked_mul(hidden)
            .and_then(|n| n.checked_mul(input.elem_bytes()))
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("invalid prefill chunk size"))? as u64;
        let output_len = if output.has_dynamic_axis() {
            chunk_size
                .checked_mul(vocab)
                .and_then(|n| n.checked_mul(output.elem_bytes()))
                .ok_or_else(|| invalid("dynamic output byte size overflow"))? as u64
        } else {
            output
                .sg_map
                .as_ref()
                .map_or(vocab.saturating_mul(output.elem_bytes()), |sg| {
                    output
                        .padded_elements()
                        .saturating_mul(output.elem_bytes())
                        .max(sg.max_src_end())
                }) as u64
        };

        // Validate every selected DDR subrange across up to 4 x 4 GiB banks before allocating.
        let bank_spans = archive.ddr_bank_spans(mode);
        let total_span: u64 = bank_spans.iter().copied().sum();
        if total_span == 0 || bank_spans.iter().any(|&s| s > ARIES_DRAM_BANK_SIZE) {
            return Err(invalid(
                "decoder DDR span must be non-empty and <= 4 GiB per LPDDR4X bank",
            ));
        }
        let mut ranges = Vec::new();
        let mut reserve = |start: u64, len: u64| -> Result<()> {
            let end = start
                .checked_add(len)
                .ok_or_else(|| invalid("DDR range overflow"))?;
            if len == 0 || start < ARIES_DRAM_BASE {
                return Err(invalid(format!(
                    "out-of-bounds decoder DDR range at {start:#x}"
                )));
            }
            let rel = start - ARIES_DRAM_BASE;
            let bank = (rel / ARIES_DRAM_BANK_SIZE) as usize;
            let dram_base = ARIES_DRAM_BASE + (bank as u64) * ARIES_DRAM_BANK_SIZE;
            if bank >= bank_spans.len()
                || end > dram_base + bank_spans[bank]
                || end > dram_base + ARIES_DRAM_BANK_SIZE
            {
                return Err(invalid(format!(
                    "out-of-bounds decoder DDR range at {start:#x} (bank {bank})"
                )));
            }
            ranges.push((start, end));
            Ok(())
        };
        reserve(input_addr, input_len)?;
        reserve(output_addr, output_len)?;

        let mut bootstraps = BTreeSet::new();
        let mut programs = BTreeSet::new();
        let mut static_bootstraps = BTreeSet::new();
        let mut has_static_program = false;
        for blob in bundle.static_blobs.iter().chain(&bundle.instruction_blobs) {
            for addr in blob.addrs_for_mode(mode) {
                if addr >= ARIES_DRAM_BASE {
                    reserve(addr, blob.data_len as u64)?;
                } else if blob.kind != BlobKind::ImemBootstrap
                    || imem_addr_to_core_seq(addr).is_none()
                {
                    return Err(invalid("invalid decoder IMEM target"));
                }
                if let Some(id) = blob.variant_id {
                    match blob.kind {
                        BlobKind::Instruction => {
                            programs.insert(id);
                        }
                        BlobKind::ImemBootstrap => {
                            bootstraps.insert((id, addr));
                        }
                        _ => return Err(invalid("unexpected @INB blob type")),
                    }
                } else {
                    match blob.kind {
                        BlobKind::Instruction => has_static_program = true,
                        BlobKind::ImemBootstrap => {
                            static_bootstraps.insert(addr);
                        }
                        _ => {}
                    }
                }
                if let Some(group) = &blob.inline_reloc {
                    for r in &group.regions {
                        if (r.addr == input_addr && r.kind == 1 && input_len > r.size)
                            || (r.addr == output_addr && r.kind == 2 && output_len > r.size)
                        {
                            return Err(invalid("decoder I/O exceeds relocation region"));
                        }
                    }
                }
            }
        }
        let targets: &[u64] = match mode {
            CoreMode::Single => &[0x1_0080_0000],
            CoreMode::Global4 => &[0x1_0880_0000],
            CoreMode::Global8 => &[0x1_0880_0000, 0x1_1880_0000],
            CoreMode::Multi => unreachable!(),
        };
        let has_fallback_variant = if let Some(ref table) = variants {
            for v in &table.variants {
                if !programs.contains(&v.variant_idx)
                    || !targets
                        .iter()
                        .all(|&a| bootstraps.contains(&(v.variant_idx, a)))
                {
                    return Err(invalid(format!(
                        "incomplete @INB for {mode} variant {}",
                        v.name
                    )));
                }
            }
            let tail_vid = table.variants.len() as u32;
            programs.contains(&tail_vid)
                && targets.iter().all(|&a| bootstraps.contains(&(tail_vid, a)))
        } else if !has_static_program || !targets.iter().all(|a| static_bootstraps.contains(a)) {
            return Err(invalid(format!(
                "incomplete MXQv7 instruction or IMEM bootstrap blobs for {mode}"
            )));
        } else {
            false
        };

        let n = bundle.kv_cache_buffers.len();
        if n == 0 || config.num_hidden_layers.and_then(|l| l.checked_mul(2)) != Some(n) {
            return Err(invalid("expected one @CAD key/value pair per layer"));
        }
        let mut max_seq_len = config
            .max_position_embeddings
            .ok_or_else(|| invalid("missing max_position_embeddings"))?;
        let width = kv_width(config, hidden)? as u64;
        let mut regions = Vec::with_capacity(n);
        for desc in &bundle.kv_cache_buffers {
            if desc.slots != 1 {
                return Err(invalid("only one @CAD slot per tensor is supported"));
            }
            let addr = address(&desc.locations, mode)?;
            reserve(addr, desc.byte_size)?;
            max_seq_len = max_seq_len.min((desc.byte_size / width) as usize);
            regions.push(KvRegion {
                addr,
                byte_size: desc.byte_size,
            });
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err(invalid("overlapping decoder DDR ranges"));
        }
        if max_seq_len == 0 {
            return Err(invalid("empty KV context"));
        }
        Ok(Self {
            variants,
            has_fallback_variant,
            chunk_size,
            cache: KvCacheState {
                num_buffers: n,
                total_bytes: regions.iter().map(|r| r.byte_size).sum(),
                regions,
                max_seq_len,
                seen_tokens: 0,
            },
        })
    }
}
