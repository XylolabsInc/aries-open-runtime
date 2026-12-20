// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Zero-copy parser for Mobilint ARIES `.mxq` v7 and v8 containers.

use crate::error::{MxqError, Result};
use crate::model::*;
use crate::msgpack::{self, MsgPackValue};
use memmap2::Mmap;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};

/// Compute the 32-bit wrapping byte-sum checksum used by `.mxq` payloads.
pub fn mxq_byte_sum(data: &[u8]) -> u32 {
    let mut sum: u32 = 0;
    for &b in data {
        sum = sum.wrapping_add(u32::from(b));
    }
    sum
}

/// Zero-copy parsed representation referencing an underlying `.mxq` byte slice.
#[derive(Debug, Clone)]
pub struct MxqArchive<'a> {
    raw: &'a [u8],
    pub header: MxqHeader,
    pub mma_offset: usize,
    pub mma_len: usize,
    pub mma_checksum: u32,
    pub graph: ModelGraphMetadata,
    pub gcx_bytes: Option<[u8; 20]>,
    pub bundles: Vec<SubgraphBundle>,
}

/// Memory-mapped `.mxq` file owner.
pub struct MxqFile {
    path: PathBuf,
    mmap: Mmap,
}

impl MxqFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        // SAFETY: The file is opened read-only and the Mmap outlives every borrowed MxqArchive<'_>.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self {
            path: path_buf,
            mmap,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn bytes(&self) -> &[u8] {
        &self.mmap
    }

    pub fn parse(&self) -> Result<MxqArchive<'_>> {
        MxqArchive::parse(&self.mmap)
    }
}

impl<'a> MxqArchive<'a> {
    pub fn parse(raw: &'a [u8]) -> Result<Self> {
        let mut c = Cursor::new(raw);

        // 1. Fixed 28-byte header
        let magic = c.read_array::<4>("magic")?;
        if magic != MXQ_MAGIC {
            return Err(MxqError::InvalidMagic(magic));
        }
        let _reserved0 = c.read_u16("reserved0")?;
        let format_version = c.read_u16("format_version")?;
        if format_version != 7 && format_version != 8 {
            return Err(MxqError::UnsupportedVersion(format_version));
        }
        let target_arch = c.read_u32("target_arch")?;
        let compiler_patch = c.read_u16("compiler_patch")?;
        let compiler_minor = c.read_u8("compiler_minor")?;
        let compiler_major = c.read_u8("compiler_major")?;
        let flags = c.read_u32("flags")?;
        let model_tag_id = c.read_u32("model_tag_id")?;
        let comp_count = c.read_u32("component_count")? as usize;

        let mut components = Vec::with_capacity(comp_count.min(64));
        for _ in 0..comp_count {
            let name = c.read_len_string("component name")?;
            let rev_bytes = c.read_array::<8>("component git rev")?;
            let git_rev = String::from_utf8_lossy(&rev_bytes).into_owned();
            components.push(BuildComponent { name, git_rev });
        }

        let header = MxqHeader {
            format_version,
            target_arch,
            compiler_major,
            compiler_minor,
            compiler_patch,
            flags,
            model_tag_id,
            components,
        };

        // 2. @MMA section (MsgPack model metadata archive)
        c.expect_tag(b"@MMA", "@MMA")?;
        let _mma_ver = c.read_u32("@MMA version")?;
        let _mma_flags = c.read_u32("@MMA flags")?;
        let mma_len = c.read_u32("@MMA len")? as usize;
        let mma_offset = c.pos;
        let mma_slice = c.read_slice(mma_len, "@MMA payload")?;
        let (mma_val, _consumed) = msgpack::decode(mma_slice)?;
        let graph = extract_graph_metadata(&mma_val)?;
        let mma_checksum = c.read_u32("@MMA checksum")?;
        c.expect_sentinel()?;
        c.expect_sentinel()?;

        // 3. Optional @GCX section (present in MXQv8)
        let gcx_bytes = if c.peek_tag(b"@GCX") {
            c.expect_tag(b"@GCX", "@GCX")?;
            let bytes = c.read_array::<20>("@GCX payload")?;
            c.expect_sentinel()?;
            Some(bytes)
        } else {
            None
        };

        // 4. @BDY section
        c.expect_tag(b"@BDY", "@BDY")?;
        let bundle_count = c.read_u32("@BDY bundle_count")? as usize;
        let mut bundles = Vec::with_capacity(bundle_count.min(16));

        for _ in 0..bundle_count {
            bundles.push(parse_bundle(&mut c, format_version)?);
        }

        // Trailing sentinels at EOF
        while c.peek_sentinel() {
            c.expect_sentinel()?;
        }

        Ok(Self {
            raw,
            header,
            mma_offset,
            mma_len,
            mma_checksum,
            graph,
            gcx_bytes,
            bundles,
        })
    }

    pub fn raw_bytes(&self) -> &'a [u8] {
        self.raw
    }

    pub fn blob_bytes(&self, blob: &BlobDesc) -> &'a [u8] {
        &self.raw[blob.data_offset..blob.data_offset + blob.data_len]
    }

    pub fn mma_bytes(&self) -> &'a [u8] {
        &self.raw[self.mma_offset..self.mma_offset + self.mma_len]
    }

    /// Verify all embedded byte-sum checksums (`@MMA`, `@BIN`, `@INB`).
    pub fn verify_checksums(&self) -> Result<usize> {
        let mut checked = 0usize;

        let calc_mma = mxq_byte_sum(self.mma_bytes());
        if calc_mma != self.mma_checksum {
            return Err(MxqError::ChecksumMismatch {
                section: "@MMA".into(),
                expected: self.mma_checksum,
                computed: calc_mma,
            });
        }
        checked += 1;

        for (bi, bundle) in self.bundles.iter().enumerate() {
            for (i, blob) in bundle.static_blobs.iter().enumerate() {
                let calc = mxq_byte_sum(self.blob_bytes(blob));
                if calc != blob.stored_checksum {
                    return Err(MxqError::ChecksumMismatch {
                        section: format!("bundle[{bi}].@BIN[{i}]"),
                        expected: blob.stored_checksum,
                        computed: calc,
                    });
                }
                checked += 1;
            }
            for (i, blob) in bundle.instruction_blobs.iter().enumerate() {
                let calc = mxq_byte_sum(self.blob_bytes(blob));
                if calc != blob.stored_checksum {
                    return Err(MxqError::ChecksumMismatch {
                        section: format!("bundle[{bi}].@INB[{i}]"),
                        expected: blob.stored_checksum,
                        computed: calc,
                    });
                }
                checked += 1;
            }
        }
        Ok(checked)
    }

    pub fn supported_modes(&self) -> Vec<CoreMode> {
        let mut modes = BTreeSet::new();
        for b in &self.bundles {
            for cfg in &b.core_configs {
                if let Some(m) = cfg.core_mode() {
                    modes.insert(m);
                }
            }
        }
        modes.into_iter().collect()
    }

    /// Estimate per-bank NPU DDR spans (`[bank0..bank3]`, each `0..=4 GiB`) required for `mode`.
    ///
    /// Large 4B–8B+ LLMs (e.g. Qwen3-8B, Llama-3.1-8B, A.X-3.1-Light) span multiple 4 GiB
    /// LPDDR4X banks (`0x8_...`, `0x9_...`, `0xA_...`, `0xB_...`); `spans[b]` is the required
    /// byte span from the start of bank `b` (`ARIES_DRAM_BASE + b * 4 GiB`).
    pub fn ddr_bank_spans(&self, mode: CoreMode) -> [u64; ARIES_MAX_DDR_BANKS] {
        let mut spans = [0u64; ARIES_MAX_DDR_BANKS];

        let mut track = |addr: u64, len: u64| {
            if addr < ARIES_DRAM_BASE || len == 0 {
                return;
            }
            let rel = addr - ARIES_DRAM_BASE;
            let bank = (rel / ARIES_DRAM_BANK_BYTES) as usize;
            if bank < ARIES_MAX_DDR_BANKS {
                let in_bank_end = (rel % ARIES_DRAM_BANK_BYTES).saturating_add(len);
                spans[bank] = spans[bank].max(in_bank_end);
            }
        };

        for b in &self.bundles {
            for blob in b.static_blobs.iter().chain(b.instruction_blobs.iter()) {
                let addrs = blob.addrs_for_mode(mode);
                if addrs.is_empty() {
                    continue;
                }
                for addr in addrs {
                    track(addr, blob.data_len as u64);
                }
                if let Some(ref rg) = blob.inline_reloc {
                    for reg in &rg.regions {
                        track(reg.addr, reg.size);
                    }
                }
            }
            for t in b.inputs.iter().chain(b.outputs.iter()) {
                let sz = t
                    .checked_padded_elements()
                    .zip(t.checked_logical_elements())
                    .and_then(|(padded, logical)| padded.max(logical).checked_mul(t.elem_bytes()))
                    .and_then(|size| u64::try_from(size).ok())
                    .unwrap_or(u64::MAX)
                    .max(4096);
                for addr in t.addrs_for_mode(mode) {
                    track(addr, sz);
                }
            }
            for c in &b.kv_cache_buffers {
                for loc in c
                    .locations
                    .iter()
                    .filter(|loc| loc.core_mode() == Some(mode))
                {
                    track(loc.npu_addr, c.byte_size);
                }
            }
            for r in &b.reloc_groups {
                for reg in &r.regions {
                    track(reg.addr, reg.size);
                }
            }
        }

        spans
    }

    /// Compute tight per-bank resident DDR windows `[win_start, win_end)` (`0..=4 GiB` in-bank)
    /// for `mode`, optionally omitting redirected I/O addresses (`skip_io_addrs`, e.g. kind 1/2
    /// input/output regions served out of a shared I/O arena).
    ///
    /// When `skip_io_addrs` is non-empty, `win_start` is rounded down to a 4 KiB page boundary so
    /// relocated static blobs and instructions preserve page alignment without allocating unused
    /// I/O holes inside every resident projection. When `skip_io_addrs` is empty, every active
    /// bank starts at `0`, matching `ddr_bank_spans`.
    pub fn resident_bank_windows(
        &self,
        mode: CoreMode,
        skip_io_addrs: &[u64],
    ) -> [Option<(u64, u64)>; ARIES_MAX_DDR_BANKS] {
        let mut mins = [u64::MAX; ARIES_MAX_DDR_BANKS];
        let mut maxs = [0u64; ARIES_MAX_DDR_BANKS];
        let compact = !skip_io_addrs.is_empty();

        let mut track = |addr: u64, len: u64| {
            if addr < ARIES_DRAM_BASE || len == 0 {
                return;
            }
            let rel = addr - ARIES_DRAM_BASE;
            let bank = (rel / ARIES_DRAM_BANK_BYTES) as usize;
            if bank < ARIES_MAX_DDR_BANKS {
                let in_bank_start = rel % ARIES_DRAM_BANK_BYTES;
                let in_bank_end = in_bank_start.saturating_add(len);
                mins[bank] = mins[bank].min(in_bank_start);
                maxs[bank] = maxs[bank].max(in_bank_end);
            }
        };

        let is_skipped_io_reg = |reg: &RelocRegion| {
            (reg.kind == 1 || reg.kind == 2) && skip_io_addrs.contains(&reg.addr)
        };

        for b in &self.bundles {
            for blob in b.static_blobs.iter().chain(b.instruction_blobs.iter()) {
                let addrs = blob.addrs_for_mode(mode);
                if addrs.is_empty() {
                    continue;
                }
                for addr in addrs {
                    track(addr, blob.data_len as u64);
                }
                if let Some(ref rg) = blob.inline_reloc {
                    for reg in &rg.regions {
                        if !is_skipped_io_reg(reg) {
                            track(reg.addr, reg.size);
                        }
                    }
                }
            }
            for t in b.inputs.iter().chain(b.outputs.iter()) {
                let sz = t
                    .checked_padded_elements()
                    .zip(t.checked_logical_elements())
                    .and_then(|(padded, logical)| padded.max(logical).checked_mul(t.elem_bytes()))
                    .and_then(|size| u64::try_from(size).ok())
                    .unwrap_or(u64::MAX)
                    .max(4096);
                for addr in t.addrs_for_mode(mode) {
                    if !skip_io_addrs.contains(&addr) {
                        track(addr, sz);
                    }
                }
            }
            for c in &b.kv_cache_buffers {
                for loc in c
                    .locations
                    .iter()
                    .filter(|loc| loc.core_mode() == Some(mode))
                {
                    track(loc.npu_addr, c.byte_size);
                }
            }
            for r in &b.reloc_groups {
                for reg in &r.regions {
                    if !is_skipped_io_reg(reg) {
                        track(reg.addr, reg.size);
                    }
                }
            }
        }

        let mut out = [None; ARIES_MAX_DDR_BANKS];
        for bank in 0..ARIES_MAX_DDR_BANKS {
            if maxs[bank] > 0 && mins[bank] <= maxs[bank] {
                let start = if compact { mins[bank] & !0xFFFu64 } else { 0 };
                out[bank] = Some((start, maxs[bank]));
            }
        }
        out
    }

    /// Estimate the total NPU DDR span from `ARIES_DRAM_BASE` required by static blobs,
    /// instructions, I/O buffers, KV caches, and relocation regions for `mode`.
    pub fn ddr_required_bytes(&self, mode: CoreMode) -> u64 {
        let spans = self.ddr_bank_spans(mode);
        let mut total = 0u64;
        for s in spans {
            total = total.saturating_add(s);
        }
        total
    }

    /// Select the matching `@IVG` instruction variant for `(mode, seq_len, cache_len)`.
    pub fn select_variant(
        &self,
        mode: CoreMode,
        seq_len: u64,
        cache_len: u64,
    ) -> Option<&InstructionVariant> {
        self.bundles
            .first()?
            .variant_tables
            .iter()
            .find(|t| t.mode == Some(mode))?
            .select(seq_len, cache_len)
    }

    pub fn summary(&self) -> MxqSummary {
        let supported_modes = self.supported_modes();
        let default_mode = supported_modes.last().copied().unwrap_or(CoreMode::Single);

        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut static_blob_count = 0usize;
        let mut static_blob_bytes = 0u64;
        let mut instruction_blob_count = 0usize;
        let mut instruction_blob_bytes = 0u64;
        let mut kv_cache_count = 0usize;
        let mut kv_cache_total_bytes = 0u64;
        let mut reloc_group_count = 0usize;
        let mut variants = Vec::new();

        for b in &self.bundles {
            for t in &b.inputs {
                inputs.push(TensorSummary {
                    name: t.name.clone(),
                    shape: t.orig_shape,
                    padded_shape: t.padded_shape,
                    dynamic: t.has_dynamic_axis(),
                    scale_count: t.scales.len(),
                    first_scale: t.scales.first().copied(),
                });
            }
            for t in &b.outputs {
                outputs.push(TensorSummary {
                    name: t.name.clone(),
                    shape: t.orig_shape,
                    padded_shape: t.padded_shape,
                    dynamic: t.has_dynamic_axis(),
                    scale_count: t.scales.len(),
                    first_scale: t.scales.first().copied(),
                });
            }
            static_blob_count += b.static_blobs.len();
            static_blob_bytes += b
                .static_blobs
                .iter()
                .map(|x| x.data_len as u64)
                .sum::<u64>();
            instruction_blob_count += b.instruction_blobs.len();
            instruction_blob_bytes += b
                .instruction_blobs
                .iter()
                .map(|x| x.data_len as u64)
                .sum::<u64>();
            kv_cache_count += b.kv_cache_buffers.len();
            kv_cache_total_bytes += b.kv_cache_buffers.iter().map(|x| x.byte_size).sum::<u64>();
            reloc_group_count += b.reloc_groups.len();
            if variants.is_empty()
                && let Some(vt) = b.variant_tables.first()
            {
                variants = vt.variants.iter().map(|v| v.name.clone()).collect();
            }
        }

        MxqSummary {
            file_size: self.raw.len(),
            format_version: self.header.format_version,
            target_arch: self.header.target_arch_name().to_owned(),
            compiler_version: self.header.compiler_version_string(),
            model_tag_id: self.header.model_tag_id,
            source_framework: self.graph.source_framework.clone(),
            supported_modes,
            inputs,
            outputs,
            static_blob_count,
            static_blob_bytes,
            instruction_blob_count,
            instruction_blob_bytes,
            kv_cache_count,
            kv_cache_total_bytes,
            reloc_group_count,
            variants,
            ddr_required_bytes: self.ddr_required_bytes(default_mode),
        }
    }
}

fn parse_bundle(c: &mut Cursor<'_>, format_version: u16) -> Result<SubgraphBundle> {
    // @MTA
    c.expect_tag(b"@MTA", "@MTA")?;
    let _mta0 = c.read_u32("@MTA field0")?;
    let _mta1 = c.read_u32("@MTA field1")?;
    c.expect_sentinel()?;

    // @CRE
    c.expect_tag(b"@CRE", "@CRE")?;
    let cre_count = c.read_u32("@CRE count")? as usize;
    let mut core_configs = Vec::with_capacity(cre_count.min(64));
    for _ in 0..cre_count {
        let core_id = c.read_i16("@CRE core_id")?;
        let cluster_id = c.read_u16("@CRE cluster_id")?;
        let mode_mask = c.read_u32("@CRE mode_mask")?;
        c.expect_sentinel()?;
        core_configs.push(CoreConfigEntry {
            core_id,
            cluster_id,
            mode_mask,
        });
    }
    c.expect_sentinel()?;

    // @IPT & @OPT
    let inputs = parse_tensor_section(c, b"@IPT", "@IPT")?;
    let outputs = parse_tensor_section(c, b"@OPT", "@OPT")?;

    // @SQL
    c.expect_tag(b"@SQL", "@SQL")?;
    let sql_count = c.read_u32("@SQL count")? as usize;
    let has_dynamic_seq = sql_count > 0;
    if sql_count == 0 {
        c.expect_sentinel()?;
    } else {
        // Advance cleanly to @BIN tag across dynamic sequence descriptor records
        c.advance_to_tag(b"@BIN", "@SQL -> @BIN")?;
    }

    // @BIN
    c.expect_tag(b"@BIN", "@BIN")?;
    let bin_count = c.read_u32("@BIN count")? as usize;
    let mut static_blobs = Vec::with_capacity(bin_count.min(4096));
    for _ in 0..bin_count {
        static_blobs.push(parse_blob_entry(c, false)?);
    }
    c.expect_sentinel()?;

    // @RMI
    c.expect_tag(b"@RMI", "@RMI")?;
    let rmi_count = c.read_u32("@RMI count")? as usize;
    let mut rmi_entries = Vec::with_capacity(rmi_count.min(256));
    for _ in 0..rmi_count {
        let id = c.read_u32("@RMI id")?;
        let index = c.read_u32("@RMI index")?;
        let scale = c.read_f32("@RMI scale")?;
        let zero_point = c.read_u32("@RMI zp")?;
        c.expect_sentinel()?;
        rmi_entries.push(RmiEntry {
            id,
            index,
            scale,
            zero_point,
        });
    }
    c.expect_sentinel()?;

    // @CAD
    c.expect_tag(b"@CAD", "@CAD")?;
    let cad_count = c.read_u32("@CAD count")? as usize;
    let mut kv_cache_buffers = Vec::with_capacity(cad_count.min(512));
    for _ in 0..cad_count {
        let kind = c.read_u32("@CAD kind")?;
        let name = c.read_len_string("@CAD name")?;
        let byte_size = c.read_u64("@CAD byte_size")?;
        let slots = c.read_u32("@CAD slots")?;
        let locations = parse_target_locs(c)?;
        let _reserved = c.read_u64("@CAD reserved")?;
        c.expect_sentinel()?;
        kv_cache_buffers.push(CacheBufferDesc {
            kind,
            name,
            byte_size,
            slots,
            locations,
        });
    }
    c.expect_sentinel()?;

    // Tail sections: MXQv7 has @RLC, MXQv8 has @INB + @IVG (or @RLC on static MXQv8 models)
    let mut reloc_groups = Vec::new();
    let mut instruction_blobs = Vec::new();
    let mut variant_tables = Vec::new();

    if c.peek_tag(b"@RLC") {
        c.expect_tag(b"@RLC", "@RLC")?;
        let n_groups = c.read_u32("@RLC group count")? as usize;
        reloc_groups.reserve(n_groups.min(512));
        for _ in 0..n_groups {
            reloc_groups.push(parse_reloc_group(c, true)?);
        }
    } else if format_version >= 8 && c.peek_tag(b"@INB") {
        c.expect_tag(b"@INB", "@INB")?;
        let n_inb = c.read_u32("@INB count")? as usize;
        instruction_blobs.reserve(n_inb.min(1024));
        for _ in 0..n_inb {
            instruction_blobs.push(parse_blob_entry(c, true)?);
        }
        c.expect_sentinel()?;

        if c.peek_tag(b"@IVG") {
            c.expect_tag(b"@IVG", "@IVG")?;
            let n_modes = c.read_u32("@IVG mode count")? as usize;
            variant_tables.reserve(n_modes.min(16));
            for _ in 0..n_modes {
                let mode_id = c.read_u32("@IVG mode_id")?;
                let n_vars = c.read_u32("@IVG variant count")? as usize;
                let mut variants = Vec::with_capacity(n_vars.min(64));
                for _ in 0..n_vars {
                    let name = c.read_len_string("@IVG variant name")?;
                    let variant_idx = c.read_u32("@IVG variant idx")?;
                    let _m0 = c.read_u32("@IVG m0")?;
                    let _m1 = c.read_u32("@IVG m1")?;
                    let _m2 = c.read_u32("@IVG m2")?;
                    let _m3 = c.read_u32("@IVG m3")?;
                    let n_conds = c.read_u32("@IVG cond count")? as usize;
                    let mut conditions = Vec::with_capacity(n_conds.min(16));
                    for _ in 0..n_conds {
                        let cond_type = c.read_u32("@IVG cond_type")?;
                        let axis = c.read_u32("@IVG cond_axis")?;
                        let op = c.read_u32("@IVG cond_op")?;
                        let value = c.read_u64("@IVG cond_val")?;
                        c.expect_sentinel()?;
                        conditions.push(VariantCondition {
                            cond_type,
                            axis,
                            op,
                            value,
                        });
                    }
                    c.expect_sentinel()?;
                    c.expect_sentinel()?;
                    variants.push(InstructionVariant {
                        name,
                        variant_idx,
                        conditions,
                    });
                }
                c.expect_sentinel()?;
                variant_tables.push(ModeVariantTable {
                    mode_id,
                    mode: CoreMode::from_mode_nibble(mode_id),
                    variants,
                });
            }
        }
    }

    Ok(SubgraphBundle {
        core_configs,
        inputs,
        outputs,
        has_dynamic_seq,
        static_blobs,
        rmi_entries,
        kv_cache_buffers,
        reloc_groups,
        instruction_blobs,
        variant_tables,
    })
}

fn parse_target_locs(c: &mut Cursor<'_>) -> Result<Vec<TargetLocation>> {
    let n = c.read_u32("target loc count")? as usize;
    let mut locs = Vec::with_capacity(n.min(32));
    for _ in 0..n {
        let core_id = c.read_i16("loc.core_id")?;
        let cluster_id = c.read_u16("loc.cluster_id")?;
        let mode_mask = c.read_u32("loc.mode_mask")?;
        let mem_flags = c.read_u32("loc.mem_flags")?;
        let reserved = c.read_u32("loc.reserved")?;
        let npu_addr = c.read_u64("loc.npu_addr")?;
        locs.push(TargetLocation {
            core_id,
            cluster_id,
            mode_mask,
            mem_flags,
            reserved,
            npu_addr,
        });
    }
    Ok(locs)
}

fn parse_tensor_section(
    c: &mut Cursor<'_>,
    tag: &[u8; 4],
    label: &'static str,
) -> Result<Vec<TensorDesc>> {
    c.expect_tag(tag, label)?;
    let count = c.read_u32("tensor count")? as usize;
    let mut out = Vec::with_capacity(count.min(64));

    for _ in 0..count {
        let name = c.read_len_string("tensor name")?;
        let locations = parse_target_locs(c)?;

        // Fixed 68-byte tensor geometry header
        let _u0 = c.read_u32("tensor u0")?;
        let _u1 = c.read_u32("tensor u1")?;
        let tensor_flags = c.read_u32("tensor flags")?;
        let dtype_code = c.read_u16("tensor dtype")?;
        let layout_ver = c.read_u16("tensor layout_ver")?;
        let orig_shape = [
            c.read_u32("orig H")?,
            c.read_u32("orig W")?,
            c.read_u32("orig C")?,
        ];
        let logical_shape = [
            c.read_u32("logical H")?,
            c.read_u32("logical W")?,
            c.read_u32("logical C")?,
        ];
        let padded_shape = [
            c.read_u32("padded H")?,
            c.read_u32("padded W")?,
            c.read_u32("padded C")?,
        ];
        let dynamic_axes = [
            c.read_i32("dyn 0")?,
            c.read_i32("dyn 1")?,
            c.read_i32("dyn 2")?,
        ];
        let quant_mode = c.read_u32("quant_mode")?;

        let mut desc = TensorDesc {
            name,
            locations,
            tensor_flags,
            dtype_code,
            layout_ver,
            orig_shape,
            logical_shape,
            padded_shape,
            dynamic_axes,
            quant_mode,
            scales: Vec::new(),
            zero_point: 0,
            sg_map: None,
        };
        let padded = desc.checked_padded_elements();
        for (kind, product) in [
            ("original element count", desc.checked_num_elements()),
            ("logical element count", desc.checked_logical_elements()),
            ("padded element count", padded),
            (
                "padded byte size",
                padded.and_then(|n| n.checked_mul(desc.elem_bytes())),
            ),
        ] {
            if product.is_none() {
                return Err(MxqError::InvalidFormat(format!(
                    "{label}({}): {kind} overflows",
                    desc.name
                )));
            }
        }

        // Deterministic parsing of scales + zero_point + optional scatter-gather map
        let name = &desc.name;
        let channels = logical_shape[2] as usize;
        let per_channel = (tensor_flags & 0x01) != 0 && channels > 0;
        let scale_count = if per_channel { channels } else { 1 };
        let scale_bytes = c.read_slice(scale_count.saturating_mul(4), "tensor scales")?;
        let mut scales = Vec::with_capacity(scale_count);
        for chunk in scale_bytes.as_chunks::<4>().0 {
            let val = f32::from_le_bytes(*chunk);
            if val.is_finite() && val > 0.0 {
                scales.push(val);
            } else {
                scales.push(1.0);
            }
        }
        let scales_ck = c.read_u32("tensor scales checksum")?;
        let calc_scales_ck = mxq_byte_sum(scale_bytes);
        if calc_scales_ck != scales_ck {
            return Err(MxqError::ChecksumMismatch {
                section: format!("{label}({name}).scales"),
                expected: scales_ck,
                computed: calc_scales_ck,
            });
        }

        let (zero_point, zp_bytes_sum) = if (tensor_flags & 0x2000) != 0 {
            let b = c.read_u8("tensor zero_point")?;
            (i32::from(b as i8), u32::from(b))
        } else {
            (0, 0)
        };
        let zp_ck = c.read_u32("tensor zero_point checksum")?;
        if zp_bytes_sum != zp_ck {
            return Err(MxqError::ChecksumMismatch {
                section: format!("{label}({name}).zero_point"),
                expected: zp_ck,
                computed: zp_bytes_sum,
            });
        }

        // Bit 1 (0x0002) signals an attached scatter-gather map unless bit 3 (0x0008, direct/unpadded) is set.
        let sg_map = if (tensor_flags & 0x0002) != 0 && (tensor_flags & 0x0008) == 0 {
            let map_count = c.read_u32("sg_map count")? as usize;
            let mut first_map = None;
            for _ in 0..map_count {
                let seg_count = c.read_u32("sg_map seg_count")? as usize;
                let sg_raw = c.read_slice(seg_count.saturating_mul(12), "sg_map arrays")?;
                let sg_ck = c.read_u32("sg_map checksum")?;
                let calc_sg_ck = mxq_byte_sum(sg_raw);
                if calc_sg_ck != sg_ck {
                    return Err(MxqError::ChecksumMismatch {
                        section: format!("{label}({name}).sg_map"),
                        expected: sg_ck,
                        computed: calc_sg_ck,
                    });
                }
                c.expect_sentinel()?;
                if first_map.is_none() && seg_count > 0 {
                    let mut src_offsets = Vec::with_capacity(seg_count);
                    let mut lengths = Vec::with_capacity(seg_count);
                    let mut dst_offsets = Vec::with_capacity(seg_count);
                    let stride = seg_count * 4;
                    for i in 0..seg_count {
                        let o = i * 4;
                        src_offsets.push(u32::from_le_bytes([
                            sg_raw[o],
                            sg_raw[o + 1],
                            sg_raw[o + 2],
                            sg_raw[o + 3],
                        ]));
                        lengths.push(u32::from_le_bytes([
                            sg_raw[stride + o],
                            sg_raw[stride + o + 1],
                            sg_raw[stride + o + 2],
                            sg_raw[stride + o + 3],
                        ]));
                        dst_offsets.push(u32::from_le_bytes([
                            sg_raw[2 * stride + o],
                            sg_raw[2 * stride + o + 1],
                            sg_raw[2 * stride + o + 2],
                            sg_raw[2 * stride + o + 3],
                        ]));
                    }
                    first_map = Some(ScatterGatherMap {
                        src_offsets,
                        lengths,
                        dst_offsets,
                    });
                }
            }
            first_map
        } else {
            None
        };

        // Per-tensor sentinel
        c.expect_sentinel()?;

        desc.scales = scales;
        desc.zero_point = zero_point;
        desc.sg_map = sg_map;
        out.push(desc);
    }

    // Section-closing sentinel (matches @IPT / @OPT trailing sentinel)
    c.expect_sentinel()?;
    Ok(out)
}

fn parse_blob_entry(c: &mut Cursor<'_>, with_inline_reloc: bool) -> Result<BlobDesc> {
    let blob_id = c.read_u32("blob_id")?;
    let locations = parse_target_locs(c)?;
    let byte_len = c.read_u64("blob byte_len")? as usize;
    let data_offset = c.pos;
    let _slice = c.read_slice(byte_len, "blob payload")?;
    let stored_checksum = c.read_u32("blob checksum")?;
    c.expect_sentinel()?;

    let (inline_reloc, variant_id) = if with_inline_reloc {
        let reloc = parse_reloc_group(c, false)?;
        let vid = c.read_u32("@INB variant_id")?;
        (Some(reloc), Some(vid))
    } else {
        (None, None)
    };

    Ok(BlobDesc {
        blob_id,
        kind: BlobKind::from_id(blob_id),
        locations,
        data_offset,
        data_len: byte_len,
        stored_checksum,
        inline_reloc,
        variant_id,
    })
}

fn parse_reloc_group(c: &mut Cursor<'_>, with_target_blobs: bool) -> Result<RelocGroup> {
    let n_regions = c.read_u32("reloc region count")? as usize;
    let mut regions = Vec::with_capacity(n_regions.min(2048));
    for _ in 0..n_regions {
        let addr = c.read_u64("reloc region addr")?;
        let size = c.read_u64("reloc region size")?;
        let kind = c.read_u32("reloc region kind")?;
        c.expect_sentinel()?;
        regions.push(RelocRegion { addr, size, kind });
    }

    let n_patches = c.read_u32("reloc patch count")? as usize;
    let mut patches = Vec::with_capacity(n_patches.min(4096));
    for _ in 0..n_patches {
        let base_addr = c.read_u64("reloc patch base_addr")?;
        let mut offset_lists: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for list in &mut offset_lists {
            let cnt = c.read_u32("reloc offset list len")? as usize;
            let mut offs = Vec::with_capacity(cnt.min(4096));
            for _ in 0..cnt {
                offs.push(c.read_u32("reloc offset")?);
            }
            *list = offs;
        }
        c.expect_sentinel()?;
        patches.push(RelocPatch {
            base_addr,
            offset_lists,
        });
    }

    let mut target_blobs = Vec::new();
    if with_target_blobs {
        let n_blobs = c.read_u32("reloc target blob count")? as usize;
        target_blobs.reserve(n_blobs.min(64));
        for _ in 0..n_blobs {
            let blob_addr = c.read_u64("reloc blob_addr")?;
            let blob_slot = c.read_u32("reloc blob_slot")?;
            target_blobs.push(RelocBlobRef {
                blob_addr,
                blob_slot,
            });
        }
    }

    Ok(RelocGroup {
        regions,
        patches,
        target_blobs,
    })
}

fn extract_string_list(v: Option<&MsgPackValue>) -> Vec<String> {
    v.and_then(MsgPackValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

fn extract_graph_metadata(root: &MsgPackValue) -> Result<ModelGraphMetadata> {
    let sim = root.get("mxcc_sim");
    if sim.is_some_and(|value| value.as_map().is_none()) {
        return Err(MxqError::InvalidFormat(
            "@MMA mxcc_sim must be a map".into(),
        ));
    }
    let act_bits = |key| match sim.and_then(|sim| sim.get(key)) {
        None => Ok(8),
        Some(value) => match value.as_u64() {
            Some(8) => Ok(8),
            Some(16) => Ok(16),
            _ => Err(MxqError::InvalidFormat(format!(
                "@MMA mxcc_sim.{key} must be the integer 8 or 16"
            ))),
        },
    };
    let in_act_bits = act_bits("in_act_bits")?;
    let out_act_bits = act_bits("out_act_bits")?;
    let gemm_variants = match sim.and_then(|sim| sim.get("gemm_variants_v1")) {
        None => None,
        Some(gv) => {
            if gv.as_map().is_none() {
                return Err(MxqError::InvalidFormat(
                    "@MMA mxcc_sim.gemm_variants_v1 must be a map".into(),
                ));
            }
            let max_rows_u64 = gv
                .get("max_rows")
                .and_then(MsgPackValue::as_u64)
                .filter(|&r| (1..=4096).contains(&r))
                .ok_or_else(|| {
                    MxqError::InvalidFormat(
                        "@MMA mxcc_sim.gemm_variants_v1.max_rows must be an integer in 1..=4096"
                            .into(),
                    )
                })?;
            let max_rows = max_rows_u64 as usize;
            let k_super_lim = match gv.get("k_super_lim") {
                None => 32usize,
                Some(v) => v
                    .as_u64()
                    .filter(|&k| (2..=4096).contains(&k))
                    .ok_or_else(|| {
                        MxqError::InvalidFormat(
                            "@MMA mxcc_sim.gemm_variants_v1.k_super_lim must be an integer in 2..=4096"
                                .into(),
                        )
                    })? as usize,
            };
            let arr = gv
                .get("variants")
                .and_then(MsgPackValue::as_array)
                .filter(|a| !a.is_empty())
                .ok_or_else(|| {
                    MxqError::InvalidFormat(
                        "@MMA mxcc_sim.gemm_variants_v1.variants must be a non-empty array".into(),
                    )
                })?;
            let mut variants = Vec::with_capacity(arr.len());
            let mut seen_ids = BTreeSet::new();
            let mut seen_rows = BTreeSet::new();
            for item in arr {
                if item.as_map().is_none() {
                    return Err(MxqError::InvalidFormat(
                        "@MMA mxcc_sim.gemm_variants_v1.variants[] entry must be a map".into(),
                    ));
                }
                let id_u64 = item
                    .get("id")
                    .and_then(MsgPackValue::as_u64)
                    .ok_or_else(|| {
                        MxqError::InvalidFormat(
                            "@MMA mxcc_sim.gemm_variants_v1.variants[].id must be a u32".into(),
                        )
                    })?;
                let id = u32::try_from(id_u64).map_err(|_| {
                    MxqError::InvalidFormat(
                        "@MMA mxcc_sim.gemm_variants_v1.variants[].id out of u32 range".into(),
                    )
                })?;
                let rows_u64 = item
                    .get("rows")
                    .and_then(MsgPackValue::as_u64)
                    .filter(|&r| r >= 1 && r <= max_rows_u64)
                    .ok_or_else(|| {
                        MxqError::InvalidFormat(
                            "@MMA mxcc_sim.gemm_variants_v1.variants[].rows must be in 1..=max_rows"
                                .into(),
                        )
                    })?;
                let rows = rows_u64 as usize;
                let layout_str = item
                    .get("input_layout")
                    .and_then(MsgPackValue::as_str)
                    .ok_or_else(|| {
                        MxqError::InvalidFormat(
                            "@MMA mxcc_sim.gemm_variants_v1.variants[].input_layout must be a string"
                                .into(),
                        )
                    })?;
                let input_layout = GemmInputLayout::from_str_name(layout_str).ok_or_else(|| {
                    MxqError::InvalidFormat(format!(
                        "@MMA mxcc_sim.gemm_variants_v1 unknown input_layout '{layout_str}'"
                    ))
                })?;
                let output_layout = match item.get("output_layout") {
                    None => GemmOutputLayout::RowMajor,
                    Some(v) => {
                        let s = v.as_str().ok_or_else(|| {
                            MxqError::InvalidFormat(
                                "@MMA mxcc_sim.gemm_variants_v1.variants[].output_layout must be a string"
                                    .into(),
                            )
                        })?;
                        GemmOutputLayout::from_str_name(s).ok_or_else(|| {
                            MxqError::InvalidFormat(format!(
                                "@MMA mxcc_sim.gemm_variants_v1 unknown output_layout '{s}'"
                            ))
                        })?
                    }
                };
                let var_k_super_lim = match item.get("k_super_lim") {
                    None => None,
                    Some(v) => Some(
                        v.as_u64()
                            .filter(|&k| (2..=4096).contains(&k))
                            .ok_or_else(|| {
                                MxqError::InvalidFormat(
                                    "@MMA mxcc_sim.gemm_variants_v1.variants[].k_super_lim must be an integer in 2..=4096"
                                        .into(),
                                )
                            })? as usize,
                    ),
                };
                if !seen_ids.insert(id) {
                    return Err(MxqError::InvalidFormat(format!(
                        "@MMA mxcc_sim.gemm_variants_v1 duplicate variant id {id}"
                    )));
                }
                if !seen_rows.insert(rows) {
                    return Err(MxqError::InvalidFormat(format!(
                        "@MMA mxcc_sim.gemm_variants_v1 duplicate variant rows {rows}"
                    )));
                }
                let core_mode = match item.get("core_mode") {
                    None | Some(MsgPackValue::Null) => None,
                    Some(v) => Some(
                        v.as_str()
                            .ok_or_else(|| {
                                MxqError::InvalidFormat(
                                    "@MMA mxcc_sim.gemm_variants_v1 variant.core_mode must be a string"
                                        .into(),
                                )
                            })?
                            .to_string(),
                    ),
                };
                variants.push(GemmVariantMeta {
                    id,
                    rows,
                    input_layout,
                    output_layout,
                    k_super_lim: var_k_super_lim,
                    core_mode,
                });
            }
            Some(GemmVariantsMeta {
                max_rows,
                k_super_lim,
                variants,
            })
        }
    };

    let w6_planes = match sim.and_then(|sim| sim.get("w6_planes_v1")) {
        None => None,
        Some(w6) => {
            if w6.as_map().is_none() {
                return Err(MxqError::InvalidFormat(
                    "@MMA mxcc_sim.w6_planes_v1 must be a map".into(),
                ));
            }
            let field = |key: &str, max: u64| {
                w6.get(key)
                    .and_then(MsgPackValue::as_u64)
                    .filter(|&v| (1..=max).contains(&v))
                    .ok_or_else(|| {
                        MxqError::InvalidFormat(format!(
                            "@MMA mxcc_sim.w6_planes_v1.{key} must be an integer in 1..={max}"
                        ))
                    })
            };
            Some(W6PlanesMeta {
                k: field("k", 1 << 24)? as usize,
                factor: field("factor", 1 << 15)? as u32,
                a16_code_max: field("a16_code_max", 32_767)? as u32,
            })
        }
    };

    let info = root.get("info");
    let source_framework = info
        .and_then(|m| m.get("source"))
        .and_then(MsgPackValue::as_str)
        .unwrap_or("unknown")
        .to_owned();
    let opset = info
        .and_then(|m| m.get("opset"))
        .and_then(MsgPackValue::as_u64);
    let layer_order = extract_string_list(info.and_then(|m| m.get("layerOrder")));
    let model_inputs = extract_string_list(info.and_then(|m| m.get("modelInputList")));
    let model_outputs = extract_string_list(info.and_then(|m| m.get("modelOutputList")));

    let mut tensor_shapes = BTreeMap::new();
    if let Some(entries) = info
        .and_then(|m| m.get("srcShapeMap"))
        .and_then(MsgPackValue::as_map)
    {
        for (k, v) in entries {
            if let (Some(name), Some(dims)) = (k.as_str(), v.as_array()) {
                let shape: Vec<i64> = dims.iter().filter_map(MsgPackValue::as_i64).collect();
                tensor_shapes.insert(name.to_owned(), shape);
            }
        }
    }

    let mut subgraphs = Vec::new();
    for sg_name in &layer_order {
        if let Some(sg) = root.get(sg_name) {
            subgraphs.push(SubgraphMeta {
                name: sg
                    .get("layerName")
                    .and_then(MsgPackValue::as_str)
                    .unwrap_or(sg_name)
                    .to_owned(),
                layer_type: sg
                    .get("layerType")
                    .and_then(MsgPackValue::as_str)
                    .unwrap_or("DeepLearning")
                    .to_owned(),
                inputs: extract_string_list(sg.get("inputList")),
                outputs: extract_string_list(sg.get("outputList")),
                bundle_index: sg.get("bundleIndex").and_then(MsgPackValue::as_u64),
                is_unsupported: sg
                    .get("isUnsupported")
                    .and_then(MsgPackValue::as_bool)
                    .unwrap_or(false),
            });
        }
    }

    let provenance = root.get("provenance");
    let target_device = provenance
        .and_then(|p| p.get("targetDevice"))
        .and_then(MsgPackValue::as_str)
        .map(ToOwned::to_owned);
    let raw_provenance = provenance
        .map(MsgPackValue::to_json)
        .unwrap_or(serde_json::Value::Null);

    Ok(ModelGraphMetadata {
        source_framework,
        opset,
        target_device,
        layer_order,
        model_inputs,
        model_outputs,
        subgraphs,
        tensor_shapes,
        raw_provenance,
        in_act_bits,
        out_act_bits,
        gemm_variants,
        w6_planes,
    })
}

struct Cursor<'a> {
    raw: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(raw: &'a [u8]) -> Self {
        Self { raw, pos: 0 }
    }

    fn read_slice(&mut self, len: usize, context: &'static str) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(len).ok_or(MxqError::UnexpectedEof {
            offset: self.pos,
            context,
        })?;
        if end > self.raw.len() {
            return Err(MxqError::UnexpectedEof {
                offset: self.pos,
                context,
            });
        }
        let s = &self.raw[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_array<const N: usize>(&mut self, context: &'static str) -> Result<[u8; N]> {
        let s = self.read_slice(N, context)?;
        let mut out = [0u8; N];
        out.copy_from_slice(s);
        Ok(out)
    }

    fn read_u8(&mut self, context: &'static str) -> Result<u8> {
        Ok(self.read_array::<1>(context)?[0])
    }

    fn read_u16(&mut self, context: &'static str) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>(context)?))
    }

    fn read_i16(&mut self, context: &'static str) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_array::<2>(context)?))
    }

    fn read_u32(&mut self, context: &'static str) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>(context)?))
    }

    fn read_i32(&mut self, context: &'static str) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_array::<4>(context)?))
    }

    fn read_u64(&mut self, context: &'static str) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>(context)?))
    }

    fn read_f32(&mut self, context: &'static str) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_array::<4>(context)?))
    }

    fn read_len_string(&mut self, context: &'static str) -> Result<String> {
        let len = self.read_u32(context)? as usize;
        let off = self.pos;
        let bytes = self.read_slice(len, context)?;
        let s = std::str::from_utf8(bytes)
            .map_err(|_| MxqError::InvalidUtf8 { offset: off })?
            .to_owned();
        Ok(s)
    }

    fn peek_tag(&self, tag: &[u8; 4]) -> bool {
        self.pos + 4 <= self.raw.len() && &self.raw[self.pos..self.pos + 4] == tag
    }

    fn peek_sentinel(&self) -> bool {
        self.peek_tag(&MXQ_SENTINEL)
    }

    fn expect_tag(&mut self, expected: &[u8; 4], name: &'static str) -> Result<()> {
        let off = self.pos;
        let actual = self.read_array::<4>(name)?;
        if &actual != expected {
            return Err(MxqError::ExpectedTag {
                expected: name,
                offset: off,
                actual,
            });
        }
        Ok(())
    }

    fn expect_sentinel(&mut self) -> Result<()> {
        let off = self.pos;
        let actual = self.read_array::<4>("sentinel")?;
        if actual != MXQ_SENTINEL {
            return Err(MxqError::ExpectedSentinel {
                offset: off,
                actual,
            });
        }
        Ok(())
    }

    fn advance_to_tag(&mut self, tag: &[u8; 4], context: &'static str) -> Result<()> {
        let mut search_from = self.pos;
        while search_from + 8 <= self.raw.len() {
            if let Some(rel) = self.raw[search_from..].windows(4).position(|w| w == tag) {
                let candidate = search_from + rel;
                if candidate >= 4 && self.raw[candidate - 4..candidate] == MXQ_SENTINEL {
                    self.pos = candidate;
                    return Ok(());
                }
                search_from = candidate + 1;
            } else {
                break;
            }
        }
        Err(MxqError::UnexpectedEof {
            offset: self.pos,
            context,
        })
    }
}
