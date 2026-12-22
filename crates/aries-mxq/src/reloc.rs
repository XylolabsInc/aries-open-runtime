// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Completeness check of the address patches of ARIES programs.
//!
//! A program is compiled for fixed DDR addresses and moved at load time. The only instruction that
//! reaches DDR is the DMA word (`0x0c`): each side has a bank field (`lo[11:8]` source, `lo[3:0]`
//! destination, `8..=15` = DDR bank `0..=7`) and a register with the low 32 bits. So the words that
//! carry a DDR address are the DDR-side DMA words and the `MOVI` words whose value reaches their
//! address register. Every one of them needs exactly one patch:
//!
//! - the register must hold, on every path to the DMA, the value of one `MOVI` in list `L0` plus
//!   values that are not patched (offsets, loop steps, run-time deltas);
//! - the DMA word must be in `L1` (DDR source) or `L2` (DDR destination) of the same base address;
//! - a patch may not repeat a word, name a word past the end, or name a word that is not such an
//!   address.
//!
//! On-chip addresses (bank field below 8) are absolute and may not be patched.

use crate::error::{MxqError, Result};
use crate::model::{
    ARIES_DRAM_BASE, BlobDesc, BlobKind, CoreMode, RelocGroup, SubgraphBundle, TensorDesc,
};
use crate::parser::MxqArchive;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

/// What is wrong with one patch or one address word.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RelocFault {
    /// A DDR address loaded by a `MOVI` without a patch.
    AddressNotPatched,
    /// A DDR address taken from a register this program did not set on every path.
    AddressNotSet,
    /// A DDR-side DMA word without a bank patch.
    BankNotPatched,
    /// Bank and address of one DMA side are patched for different bases.
    BaseMismatch,
    /// The bank field differs from the bank of the patch base.
    BankMismatch,
    /// The patched value lies outside the region of its base.
    OutsideRegion,
    /// A word is patched more than once, or two patched values are added.
    PatchedTwice,
    /// A patch names a word past the end of the program.
    PastEnd,
    /// A patch names a word that does not carry a DDR address.
    NotAnAddress,
    /// The patch base is not an address this file owns.
    ForeignBase,
    /// A decoded program has a DDR transfer that neither entry reaches.
    NotReached,
    /// Code the file does not mark as a program: a block copied into instruction memory, or start
    /// code under another block kind. The loaders do not patch such a block.
    UnmarkedCode,
    /// The program runs an instruction this crate does not decode, or is too complex to follow.
    Unproven,
}

impl RelocFault {
    /// Whether a loader has to refuse the program. An address that cannot be followed is not
    /// known to be wrong: Mobilint's own compilers emit instructions this crate does not decode.
    pub fn is_refusal(self) -> bool {
        self != Self::Unproven
    }
}

/// One finding of [`check_program`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelocIssue {
    pub fault: RelocFault,
    /// Word index in the program.
    pub word: usize,
    /// Compiled DDR address involved, where one is known.
    pub addr: Option<u64>,
}

impl fmt::Display for RelocIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} at word {}", self.fault, self.word)?;
        match self.addr {
            Some(a) => write!(f, " (0x{a:010x})"),
            None => Ok(()),
        }
    }
}

/// Counts of [`check_program`] and [`check_archive`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RelocStats {
    pub programs: usize,
    pub words: usize,
    /// `MOVI` words that carry a DDR address.
    pub address_words: usize,
    /// DMA sides in DDR.
    pub bank_fields: usize,
    /// Programs that run an instruction this crate does not decode. For them the register
    /// tracking proves nothing, and [`check_program`] only applies the rules that do not need it.
    pub undecoded: usize,
}

impl RelocStats {
    pub fn add(&mut self, o: Self) {
        self.programs += o.programs;
        self.words += o.words;
        self.address_words += o.address_words;
        self.bank_fields += o.bank_fields;
        self.undecoded += o.undecoded;
    }
}

const PLAIN: u8 = 1; // may hold a value without a patch
const PATCHED: u8 = 2; // may hold exactly one patched value plus plain ones
const BROKEN: u8 = 4; // may hold a sum of patched values or a scaled one
const UNDEF: u8 = 8; // may hold what an earlier run or an unknown instruction left
const NO_SITE: u32 = u32::MAX;
/// Instruction memory of a core, in the low 24 bits of its address.
const IMEM_WINDOW: std::ops::Range<u32> = 0x80_0000..0x82_0000;

/// Abstract register value: how it may have been built and from which `MOVI` words.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Val {
    flags: u8,
    /// Interned set of `L0` words.
    sites: u32,
    /// One `MOVI` word of the plain part, for the report.
    plain: u32,
}

const ZERO: Val = Val {
    flags: PLAIN,
    sites: 0,
    plain: NO_SITE,
};
const UNKNOWN: Val = Val {
    flags: UNDEF,
    sites: 0,
    plain: NO_SITE,
};

#[derive(Default)]
struct Sets {
    /// Words in all sets, which a crafted program could grow without limit.
    size: usize,
    sets: Vec<Vec<u32>>,
    ids: HashMap<Vec<u32>, u32>,
    unions: HashMap<(u32, u32), u32>,
}

impl Sets {
    fn new() -> Self {
        let mut s = Self::default();
        s.id(Vec::new());
        s
    }

    fn id(&mut self, set: Vec<u32>) -> u32 {
        if let Some(&i) = self.ids.get(&set) {
            return i;
        }
        let i = self.sets.len() as u32;
        self.size += set.len();
        self.sets.push(set.clone());
        self.ids.insert(set, i);
        i
    }

    fn union(&mut self, a: u32, b: u32) -> u32 {
        if a == b || b == 0 {
            return a;
        }
        if a == 0 {
            return b;
        }
        let key = (a.min(b), a.max(b));
        if let Some(&u) = self.unions.get(&key) {
            return u;
        }
        let mut v = self.sets[a as usize].clone();
        v.extend_from_slice(&self.sets[b as usize]);
        v.sort_unstable();
        v.dedup();
        let u = self.id(v);
        self.unions.insert(key, u);
        u
    }

    fn join(&mut self, a: Val, b: Val) -> Val {
        if a == b {
            return a;
        }
        Val {
            flags: a.flags | b.flags,
            sites: self.union(a.sites, b.sites),
            plain: a.plain.min(b.plain),
        }
    }

    fn sum(&mut self, a: Val, b: Val) -> Val {
        let mut flags = (a.flags | b.flags) & BROKEN;
        let has = |v: Val, f: u8| v.flags & f != 0;
        if has(a, PATCHED) && has(b, PATCHED) {
            flags |= BROKEN;
        }
        if has(a, PLAIN) && has(b, PLAIN) {
            flags |= PLAIN;
        }
        // A patched base stays one when an offset known only at run time is added.
        let offset = PLAIN | UNDEF;
        if (has(a, PATCHED) && has(b, offset)) || (has(b, PATCHED) && has(a, offset)) {
            flags |= PATCHED;
        }
        if (has(a, UNDEF) && has(b, offset)) || (has(b, UNDEF) && has(a, offset)) {
            flags |= UNDEF;
        }
        Val {
            flags,
            sites: self.union(a.sites, b.sites),
            plain: a.plain.min(b.plain),
        }
    }
}

/// Any result of an operation that is not a sum: a patched operand does not survive it.
fn scaled(v: Val) -> Val {
    let broken = if v.flags & (PATCHED | BROKEN) != 0 {
        BROKEN
    } else {
        0
    };
    Val {
        flags: (v.flags & (PLAIN | UNDEF)) | broken,
        ..v
    }
}

/// Whether the effect of a word on the registers and the program counter is known.
fn is_decoded(hi: u32, lo: u32) -> bool {
    match hi >> 24 {
        0x00 | 0x02 | 0x04..=0x06 | 0x08 | 0x0c | 0x10..=0x1b | 0x20 | 0x24 | 0x2c => true,
        // One move. With the second pair of register fields set it is another instruction.
        0x2e => hi & 0xfc0 == 0 && (lo >> 20) & 63 == 0,
        0x48 => matches!((hi >> 20) & 15, 0 | 1 | 2 | 4 | 8 | 9 | 10),
        0x49 => (hi >> 20) & 15 == 0,
        0x4c => matches!((hi >> 18) & 63, 0 | 0x20),
        0x4d => (hi >> 18) & 63 == 0,
        0x68 if hi == 0x6800_0040 => lo == 0,
        0x68 => hi == 0x6800_0000 && lo.is_multiple_of(8),
        0x6a | 0x6b => lo.is_multiple_of(8),
        0x6c | 0x70 | 0x77 | 0x7c => true,
        _ => false,
    }
}

/// Registers and banks of a DMA word.
#[derive(Clone, Copy)]
struct Dma {
    src: usize,
    dst: usize,
    /// Source stride, length, line count and destination stride.
    shape: [usize; 4],
    bank_src: u32,
    bank_dst: u32,
    /// Bit 16: a sync, a doorbell or a transfer without a length.
    control: bool,
}

impl Dma {
    fn decode(hi: u32, lo: u32) -> Self {
        Self {
            src: ((hi >> 15) & 63) as usize,
            dst: ((lo >> 23) & 63) as usize,
            shape: [
                ((hi >> 9) & 63) as usize,
                ((hi >> 3) & 63) as usize,
                (((hi & 7) << 3) | (lo >> 29)) as usize,
                ((lo >> 17) & 63) as usize,
            ],
            bank_src: (lo >> 8) & 15,
            bank_dst: lo & 15,
            control: (lo >> 16) & 1 != 0,
        }
    }

    /// The sides in card memory, `(is_dst, bank, address register)`.
    ///
    /// A completion doorbell has bit 16 set, no length and `r0` as its address: it names no
    /// address although its bank field says DDR. With a register other than `r0` the same form is
    /// a transfer.
    fn ddr_sides(self) -> impl Iterator<Item = (bool, u32, usize)> {
        [
            (false, self.bank_src, self.src),
            (true, self.bank_dst, self.dst),
        ]
        .into_iter()
        .filter(move |&(_, bank, reg)| {
            bank >= 8 && !(self.control && self.shape[1] == 0 && reg == 0)
        })
    }
}

/// Check one program against the relocation groups the loader applies to it.
///
/// `groups` are all groups applied one after the other, so a word that two of them name counts as
/// patched twice. Pass no group for a program that is loaded without patches.
pub fn check_program(code: &[u8], groups: &[&RelocGroup]) -> (RelocStats, Vec<RelocIssue>) {
    let a = analyse(code, groups, &Ranges::new([]));
    (a.stats, a.issues)
}

struct Analysis {
    stats: RelocStats,
    issues: Vec<RelocIssue>,
    /// `(DMA word, patch base)` of the copies from DDR into instruction memory.
    code_loads: Vec<(usize, u64)>,
}

/// Largest number of words in all address sets of one program. The largest published program
/// needs a few hundred.
const MAX_SET_WORDS: usize = 1 << 20;
/// Largest number of blocks, each of which keeps 64 registers. Instruction memory holds 2^14 words.
const MAX_BLOCKS: usize = 1 << 16;
/// Largest number of words followed until the registers settle, with a visit to a block counted
/// as 64.
const MAX_STEPS: usize = 1 << 26;

/// Address ranges `(start, length)`, sorted once for many lookups.
struct Ranges {
    sorted: Vec<(u64, u64)>,
    /// For each range, the one up to it that reaches furthest.
    furthest: Vec<usize>,
}

impl Ranges {
    fn new(ranges: impl IntoIterator<Item = (u64, u64)>) -> Self {
        let mut sorted: Vec<(u64, u64)> = ranges.into_iter().collect();
        sorted.sort_unstable();
        let end = |i: usize| sorted[i].0.saturating_add(sorted[i].1);
        let mut furthest: Vec<usize> = Vec::with_capacity(sorted.len());
        for i in 0..sorted.len() {
            let before = furthest.last().copied().unwrap_or(i);
            furthest.push(if end(before) > end(i) { before } else { i });
        }
        Self { sorted, furthest }
    }

    /// A range that holds `addr`: the one that starts closest before it, else a wider one.
    fn find(&self, addr: u64) -> Option<(u64, u64)> {
        let i = self
            .sorted
            .partition_point(|r| r.0 <= addr)
            .checked_sub(1)?;
        [i, self.furthest[i]]
            .into_iter()
            .map(|i| self.sorted[i])
            .find(|&(start, len)| addr - start < len)
    }
}

/// [`check_program`] with the blocks of the file, which bound an address whose base lies in no
/// region of its groups.
fn analyse(code: &[u8], groups: &[&RelocGroup], blocks: &Ranges) -> Analysis {
    let (words, rest) = code.as_chunks::<8>();
    let words: Vec<(u32, u32)> = words
        .iter()
        .map(|w| {
            let w = u64::from_le_bytes(*w);
            ((w >> 32) as u32, w as u32)
        })
        .collect();
    let n = words.len();
    let mut stats = RelocStats {
        programs: 1,
        words: n,
        ..RelocStats::default()
    };
    let mut issues = Vec::new();
    let mut fault = |fault, word: usize, addr| issues.push(RelocIssue { fault, word, addr });
    if !rest.is_empty() {
        fault(RelocFault::Unproven, n, None);
    }

    // The patch base of every word, per list.
    let mut lists: [BTreeMap<u32, u64>; 3] = Default::default();
    for patch in groups.iter().flat_map(|g| &g.patches) {
        for (l, list) in patch.offset_lists.iter().enumerate() {
            for &w in list {
                if w as usize >= n {
                    fault(RelocFault::PastEnd, w as usize, Some(patch.base_addr));
                } else if lists[l].insert(w, patch.base_addr).is_some() {
                    fault(RelocFault::PatchedTwice, w as usize, Some(patch.base_addr));
                }
            }
        }
    }
    for (&w, &base) in &lists[0] {
        if words[w as usize].0 >> 24 != 0x20 {
            fault(RelocFault::NotAnAddress, w as usize, Some(base));
        }
    }
    let [l0, l1, l2] = &lists;
    for (list, is_dst) in [(l1, false), (l2, true)] {
        for (&w, &base) in list {
            let (hi, lo) = words[w as usize];
            let mut sides = Dma::decode(hi, lo).ddr_sides();
            if hi >> 24 != 0x0c || !sides.any(|(dst, ..)| dst == is_dst) {
                fault(RelocFault::NotAnAddress, w as usize, Some(base));
            }
        }
    }

    // Every DDR side of every DMA word needs its bank patch, whatever the registers hold.
    let bases: HashSet<u64> = l0.values().copied().collect();
    for (pc, &(hi, lo)) in words.iter().enumerate() {
        if hi >> 24 != 0x0c {
            continue;
        }
        for (is_dst, bank, _) in Dma::decode(hi, lo).ddr_sides() {
            let list = if is_dst { l2 } else { l1 };
            stats.bank_fields += 1;
            match list.get(&(pc as u32)) {
                None => fault(RelocFault::BankNotPatched, pc, Some(u64::from(bank) << 32)),
                Some(&b) if b >> 32 != u64::from(bank) => {
                    fault(RelocFault::BankMismatch, pc, Some(b));
                }
                // Some MOVI must have been patched for the same base.
                Some(&b) if !bases.contains(&b) => {
                    fault(RelocFault::AddressNotPatched, pc, Some(b));
                }
                Some(_) => {}
            }
        }
    }
    // Registers before each block, from both entries: word 0 of a warm call and word 8, where the
    // loader continues in a program it has just copied.
    let mut sets = Sets::new();
    let mut entry = [UNKNOWN; 64];
    entry[0] = ZERO;
    entry[1] = ZERO;
    let mut starts = vec![false; n + 1];
    for (i, &(hi, lo)) in words.iter().enumerate() {
        if matches!(hi >> 24, 0x68 | 0x6a | 0x6b) && hi != 0x6800_0040 {
            starts[i + 1] = true;
            if let Some(s) = starts.get_mut(lo as usize / 8) {
                *s = true;
            }
        }
    }
    let mut before: HashMap<usize, [Val; 64]> = HashMap::new();
    let mut work = Vec::new();
    for e in [0usize, 8] {
        if e < n {
            starts[e] = true;
            before.insert(e, entry);
            work.push(e);
        }
    }
    let mut used = vec![false; n];
    let mut reached = vec![false; n];
    let mut code_loads = Vec::new();
    let mut followed = starts.iter().filter(|&&s| s).count() <= MAX_BLOCKS;
    let mut steps = 0usize;
    // Two rounds: reach the fixed point first, then report once from the final states.
    for report in [false, true] {
        if !followed {
            break;
        }
        let blocks: Vec<usize> = if report {
            let mut b: Vec<usize> = before.keys().copied().collect();
            b.sort_unstable();
            b
        } else {
            Vec::new()
        };
        if report {
            work = blocks;
        }
        while let Some(start) = work.pop().filter(|_| followed) {
            let mut r = before[&start];
            let mut pc = start;
            steps += 64;
            let mut next: [Option<usize>; 2] = [None, None];
            loop {
                if pc >= n {
                    break;
                }
                let (hi, lo) = words[pc];
                steps += 1;
                if !is_decoded(hi, lo) || sets.size > MAX_SET_WORDS || steps > MAX_STEPS {
                    followed = false;
                    break;
                }
                reached[pc] = true;
                let (rd, rh) = ((hi & 63) as usize, ((hi >> 6) & 63) as usize);
                match hi >> 24 {
                    0x20 => {
                        r[rd] = if l0.contains_key(&(pc as u32)) {
                            Val {
                                flags: PATCHED,
                                sites: sets.id(vec![pc as u32]),
                                plain: NO_SITE,
                            }
                        } else {
                            Val {
                                plain: pc as u32,
                                ..ZERO
                            }
                        };
                    }
                    0x24 => {
                        r[rh] = ZERO;
                        r[rd] = ZERO;
                    }
                    0x2e => r[rd] = r[(lo >> 26) as usize],
                    0x2c => {
                        let (a, b) = (r[(lo >> 26) as usize], r[((lo >> 20) & 63) as usize]);
                        r[rd] = a;
                        r[rh] = b;
                    }
                    0x48 => {
                        let v = r[rh];
                        r[rd] = if (hi >> 20) & 15 <= 1 { v } else { scaled(v) };
                    }
                    0x49 => r[rd] = r[rh],
                    0x4c | 0x4d => {
                        let (a, b) = (r[rh], r[((hi >> 12) & 63) as usize]);
                        r[rd] = match (hi >> 24, (hi >> 18) & 63) {
                            (0x4c, 0) => sets.sum(a, b),
                            // A patched value may be the minuend only.
                            (0x4d, _) => {
                                let b = scaled(b);
                                sets.sum(a, b)
                            }
                            _ => {
                                let (a, b) = (scaled(a), scaled(b));
                                sets.sum(a, b)
                            }
                        };
                    }
                    // Scoreboard, SRAM region, engines, branches, fence, barrier, halt: no
                    // scalar result.
                    0x00
                    | 0x02
                    | 0x04..=0x06
                    | 0x08
                    | 0x10..=0x1b
                    | 0x68
                    | 0x6a..=0x6c
                    | 0x70
                    | 0x7c => {}
                    0x0c if report => {
                        let d = Dma::decode(hi, lo);
                        let ddr: Vec<_> = d.ddr_sides().collect();
                        let to = r[d.dst];
                        let to = words.get(to.plain as usize).map_or(0, |w| w.1);
                        if d.bank_dst < 8
                            && IMEM_WINDOW.contains(&(to & 0x00ff_ffff))
                            && let Some(&base) = l1.get(&(pc as u32))
                        {
                            code_loads.push((pc, base));
                        }
                        {
                            for (is_dst, bank, reg) in
                                [(false, d.bank_src, d.src), (true, d.bank_dst, d.dst)]
                            {
                                let v = r[reg];
                                if !ddr.iter().any(|&(side, ..)| side == is_dst) {
                                    // An on-chip side may not see a patched value.
                                    if v.flags & (PATCHED | BROKEN) != 0 {
                                        for &s in &sets.sets[v.sites as usize] {
                                            fault(
                                                RelocFault::NotAnAddress,
                                                s as usize,
                                                l0.get(&s).copied(),
                                            );
                                        }
                                    }
                                    continue;
                                }
                                let list = if is_dst { l2 } else { l1 };
                                let hi_addr = u64::from(bank) << 32;
                                let imm = |s: u32| {
                                    words
                                        .get(s as usize)
                                        .map_or(hi_addr, |w| hi_addr | u64::from(w.1))
                                };
                                let side_base = list.get(&(pc as u32)).copied();
                                if v.flags & PLAIN != 0 {
                                    // The register can hold a value nothing patched.
                                    let w = if v.plain == NO_SITE {
                                        pc
                                    } else {
                                        v.plain as usize
                                    };
                                    fault(RelocFault::AddressNotPatched, w, Some(imm(v.plain)));
                                }
                                if v.flags & BROKEN != 0 {
                                    fault(RelocFault::PatchedTwice, pc, None);
                                }
                                if v.flags & UNDEF != 0 {
                                    fault(RelocFault::AddressNotSet, pc, None);
                                }
                                for &s in &sets.sets[v.sites as usize] {
                                    used[s as usize] = true;
                                    let base = l0[&s];
                                    if base >> 32 != u64::from(bank) {
                                        fault(RelocFault::BankMismatch, s as usize, Some(base));
                                    }
                                    if side_base.is_some_and(|b| b != base) {
                                        fault(RelocFault::BaseMismatch, pc, Some(base));
                                    }
                                }
                            }
                            for reg in d.shape {
                                let v = r[reg];
                                if v.flags & (PATCHED | BROKEN) != 0 {
                                    fault(RelocFault::NotAnAddress, pc, None);
                                }
                            }
                        }
                    }
                    0x0c => {}
                    // 0x77: the only decoded word whose result is not known.
                    _ => r[rd] = UNKNOWN,
                }
                r[0] = ZERO;
                r[1] = ZERO;
                match hi >> 24 {
                    0x68 if hi == 0x6800_0000 => next[0] = Some(lo as usize / 8),
                    0x6a | 0x6b => next = [Some(lo as usize / 8), Some(pc + 1)],
                    0x7c => {}
                    _ if starts[pc + 1] => next[0] = Some(pc + 1),
                    _ => {
                        pc += 1;
                        continue;
                    }
                }
                break;
            }
            if report {
                continue;
            }
            for t in next.into_iter().flatten().filter(|&t| t < n) {
                match before.get_mut(&t) {
                    None => {
                        before.insert(t, r);
                        work.push(t);
                    }
                    Some(old) => {
                        let mut changed = false;
                        for (o, v) in old.iter_mut().zip(r) {
                            let j = sets.join(*o, v);
                            changed |= j != *o;
                            *o = j;
                        }
                        if changed {
                            work.push(t);
                        }
                    }
                }
            }
        }
    }

    if !followed {
        stats.undecoded = 1;
        stats.address_words = l0.len();
        fault(RelocFault::Unproven, n, None);
        return Analysis {
            stats,
            issues,
            code_loads,
        };
    }

    // The value a patch starts from has to lie in the region of its base.
    let regions = Ranges::new(
        groups
            .iter()
            .flat_map(|g| &g.regions)
            .map(|r| (r.addr, r.size)),
    );
    for (&w, &base) in l0 {
        if !used[w as usize] {
            fault(RelocFault::NotAnAddress, w as usize, Some(base));
            continue;
        }
        stats.address_words += 1;
        let at = (base & !0xffff_ffff) | u64::from(words[w as usize].1);
        let region = regions.find(base).or_else(|| blocks.find(base));
        if region.is_some_and(|(start, len)| at < start || at - start >= len) {
            fault(RelocFault::OutsideRegion, w as usize, Some(at));
        }
    }
    // A DDR transfer that neither entry reaches means that this program starts elsewhere. With an
    // instruction that is not decoded in it, that is not surprising.
    let all_decoded = words.iter().all(|&(hi, lo)| is_decoded(hi, lo));
    for (i, &(hi, lo)) in words.iter().enumerate() {
        if hi >> 24 == 0x0c && !reached[i] && Dma::decode(hi, lo).ddr_sides().next().is_some() {
            let f = if all_decoded {
                RelocFault::NotReached
            } else {
                RelocFault::Unproven
            };
            fault(f, i, None);
        }
    }
    issues.sort_by_key(|i| (i.word, i.fault));
    issues.dedup();
    Analysis {
        stats,
        issues,
        code_loads,
    }
}

/// The groups a loader applies to `blob` at `addr`.
///
/// `aries-rt` applies every group for this address and mode, the pack loader the first for this
/// address. A file for which they differ is only right for one of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupRule {
    AllOfMode,
    FirstOfAddress,
}

pub fn groups_for<'a>(
    bundle: &'a SubgraphBundle,
    blob: &'a BlobDesc,
    addr: u64,
    mode: CoreMode,
    rule: GroupRule,
) -> Vec<&'a RelocGroup> {
    if let Some(rg) = &blob.inline_reloc {
        return vec![rg];
    }
    let of_addr = |rg: &&RelocGroup| rg.target_blobs.iter().any(|t| t.blob_addr == addr);
    if rule == GroupRule::AllOfMode {
        let v: Vec<_> = bundle
            .reloc_groups
            .iter()
            .filter(|rg| {
                rg.target_blobs
                    .iter()
                    .any(|t| t.blob_addr == addr && t.blob_slot & 15 == mode.mode_nibble())
            })
            .collect();
        if !v.is_empty() {
            return v;
        }
    }
    bundle
        .reloc_groups
        .iter()
        .find(of_addr)
        .into_iter()
        .collect()
}

/// Whether the file has patches for `blob` at `addr` in this core mode. Another mode may keep a
/// program at the address of a data block of this one.
fn has_patches(bundle: &SubgraphBundle, blob: &BlobDesc, addr: u64, mode: CoreMode) -> bool {
    let of_mode = bundle.reloc_groups.iter().filter(|g| {
        g.target_blobs
            .iter()
            .any(|t| t.blob_addr == addr && t.blob_slot & 15 == mode.mode_nibble())
    });
    blob.inline_reloc
        .iter()
        .chain(of_mode)
        .any(|g| !g.patches.is_empty())
}

fn tensor_range(t: &TensorDesc, addr: u64) -> (u64, u64) {
    let len = t.padded_elements().max(t.logical_elements());
    (addr, (len.saturating_mul(t.elem_bytes()) as u64).max(4096))
}

/// A finding with the program it belongs to.
#[derive(Debug, Clone)]
pub struct ArchiveIssue {
    pub bundle: usize,
    pub program: u64,
    pub variant: Option<u32>,
    pub issue: RelocIssue,
}

/// Check every program `archive` has for `mode`, in all variants.
pub fn check_archive(
    archive: &MxqArchive<'_>,
    mode: CoreMode,
    rule: GroupRule,
) -> (RelocStats, Vec<ArchiveIssue>) {
    let mut stats = RelocStats::default();
    let mut out = Vec::new();
    for (b, bundle) in archive.bundles.iter().enumerate() {
        // What the file owns in DDR.
        let mut owned: Vec<(u64, u64)> = Vec::new();
        for t in bundle.inputs.iter().chain(&bundle.outputs) {
            owned.extend(t.addrs_for_mode(mode).iter().map(|&a| tensor_range(t, a)));
        }
        let io = owned.clone();
        for c in &bundle.kv_cache_buffers {
            owned.extend(c.addr_for_mode(mode).map(|a| (a, c.byte_size)));
        }
        let blobs = || bundle.static_blobs.iter().chain(&bundle.instruction_blobs);
        for blob in blobs() {
            let addrs = blob.addrs_for_mode(mode);
            owned.extend(addrs.iter().map(|&a| (a, blob.data_len as u64)));
        }
        let (io, owned) = (Ranges::new(io), Ranges::new(owned));
        let mut programs: Vec<(u64, u64)> = Vec::new();
        for blob in blobs() {
            let addrs = blob.addrs_for_mode(mode);
            if blob.kind == BlobKind::Instruction {
                programs.extend(addrs.iter().map(|&a| (a, blob.data_len as u64)));
            }
            let is_code = matches!(blob.kind, BlobKind::Instruction | BlobKind::ImemBootstrap);
            // Start code goes to instruction memory, below the DDR. A block with patches is code.
            if let Some(&a) = addrs.iter().find(|&&a| {
                (a < ARIES_DRAM_BASE && blob.kind != BlobKind::ImemBootstrap)
                    || (!is_code && has_patches(bundle, blob, a, mode))
            }) {
                out.push(ArchiveIssue {
                    bundle: b,
                    program: a,
                    variant: blob.variant_id,
                    issue: RelocIssue {
                        fault: RelocFault::UnmarkedCode,
                        word: 0,
                        addr: Some(a),
                    },
                });
            }
        }
        let programs = Ranges::new(programs);
        for blob in blobs() {
            if !matches!(blob.kind, BlobKind::Instruction | BlobKind::ImemBootstrap) {
                continue;
            }
            let mut done: Vec<Vec<*const RelocGroup>> = Vec::new();
            for addr in blob.addrs_for_mode(mode) {
                let groups = groups_for(bundle, blob, addr, mode, rule);
                let key: Vec<*const RelocGroup> =
                    groups.iter().map(|g| std::ptr::from_ref(*g)).collect();
                // The same bytes with the same patches at another core.
                if done.contains(&key) {
                    continue;
                }
                done.push(key);
                let Analysis {
                    stats: s,
                    mut issues,
                    code_loads,
                } = analyse(archive.blob_bytes(blob), &groups, &owned);
                stats.add(s);
                issues.extend(
                    code_loads
                        .into_iter()
                        .filter(|&(_, a)| programs.find(a).is_none())
                        .map(|(word, a)| RelocIssue {
                            fault: RelocFault::UnmarkedCode,
                            word,
                            addr: Some(a),
                        }),
                );
                let regions = Ranges::new(
                    groups
                        .iter()
                        .flat_map(|g| &g.regions)
                        .map(|r| (r.addr, r.size)),
                );
                for p in groups.iter().flat_map(|g| &g.patches) {
                    let a = p.base_addr;
                    // The pack loader moves input and output by their exact address.
                    let inside_io = rule == GroupRule::FirstOfAddress
                        && io.find(a).is_some_and(|(start, _)| start != a);
                    if a < ARIES_DRAM_BASE
                        || inside_io
                        || (owned.find(a).is_none() && regions.find(a).is_none())
                    {
                        issues.push(RelocIssue {
                            fault: RelocFault::ForeignBase,
                            word: p
                                .offset_lists
                                .iter()
                                .flatten()
                                .next()
                                .map_or(0, |&w| w as usize),
                            addr: Some(a),
                        });
                    }
                }
                out.extend(issues.into_iter().map(|issue| ArchiveIssue {
                    bundle: b,
                    program: addr,
                    variant: blob.variant_id,
                    issue,
                }));
            }
        }
    }
    (stats, out)
}

/// Whether a loader may place a file away from its compile-time addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Every address that has to move has its patch.
    Movable,
    /// The programs address DDR but carry no patches at all: right only at the compile-time
    /// addresses.
    Fixed,
}

/// Refuse `archive` when a program it has for `mode` has a missing, repeated or misplaced address
/// patch. Loaders call this before they allocate device memory.
pub fn verify_archive(
    archive: &MxqArchive<'_>,
    mode: CoreMode,
    rule: GroupRule,
) -> Result<Placement> {
    let (_, issues) = check_archive(archive, mode, rule);
    let mut refused = issues.iter().filter(|i| i.issue.fault.is_refusal());
    let Some(first) = refused.next() else {
        return Ok(Placement::Movable);
    };
    let patched = archive.bundles.iter().any(|bundle| {
        let blobs = bundle.static_blobs.iter().chain(&bundle.instruction_blobs);
        blobs
            .filter(|b| matches!(b.kind, BlobKind::Instruction | BlobKind::ImemBootstrap))
            .any(|b| {
                b.addrs_for_mode(mode).iter().any(|&addr| {
                    groups_for(bundle, b, addr, mode, rule)
                        .iter()
                        .flat_map(|g| &g.patches)
                        .any(|p| p.offset_lists.iter().any(|l| !l.is_empty()))
                })
            })
    });
    if !patched {
        return Ok(Placement::Fixed);
    }
    let more = match refused.count() {
        0 => String::new(),
        n => format!(" and {n} more"),
    };
    let variant = first
        .variant
        .map_or_else(String::new, |v| format!(" variant {v}"));
    Err(MxqError::Relocation(format!(
        "incomplete or invalid relocation table: {mode}{variant} program at 0x{:010x}: {}{more}",
        first.program, first.issue
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{RelocPatch, RelocRegion};

    const INPUT: u64 = 0x8_0000_0000;
    const OUTPUT: u64 = 0x8_0000_1000;
    const WEIGHTS: u64 = 0x9_0000_2000;

    fn movi(r: u32, v: u64) -> (u32, u32) {
        (0x2000_0000 | r, v as u32)
    }

    fn dma(unit: u32, src: u32, dst: u32, bank_src: u32, bank_dst: u32) -> (u32, u32) {
        // Length r4, one line (r1).
        (
            0x0c00_0000 | (unit << 21) | (src << 15) | (4 << 3),
            (1 << 29) | (dst << 23) | (bank_src << 8) | bank_dst,
        )
    }

    fn code(words: &[(u32, u32)]) -> Vec<u8> {
        words
            .iter()
            .flat_map(|&(hi, lo)| [lo.to_le_bytes(), hi.to_le_bytes()].concat())
            .collect()
    }

    /// Input load, a loop over two weight blocks and an output store, from word 8.
    fn program() -> Vec<(u32, u32)> {
        let mut w = vec![(0x6800_0040, 0); 6];
        w.push((0x6800_0000, 64));
        w.push((0x6c00_0000, 0));
        w.extend([
            movi(4, 64),                            // 8
            movi(10, INPUT + 0x40),                 // 9: input
            movi(11, 0x0010_0000),                  // 10
            dma(0, 10, 11, 8, 0),                   // 11
            movi(12, WEIGHTS),                      // 12: weights
            movi(20, 0),                            // 13
            movi(21, 2),                            // 14
            dma(1, 12, 11, 9, 0),                   // 15: loop head
            (0x4800_0000 | (12 << 6) | 12, 64),     // 16: r12 += 64
            (0x4800_0000 | (20 << 6) | 20, 1),      // 17
            (0x6b00_0000 | (20 << 6) | 21, 15 * 8), // 18
            movi(13, OUTPUT),                       // 19: output
            dma(5, 11, 13, 0, 8),                   // 20
            (0x0c20_0000, 0x0381_0800),             // 21: doorbell, names no address
            (0x7c00_0000, 0),                       // 22
        ]);
        w
    }

    fn group() -> RelocGroup {
        let patch = |base_addr, l: [&[u32]; 3]| RelocPatch {
            base_addr,
            offset_lists: l.map(<[u32]>::to_vec),
        };
        RelocGroup {
            regions: [(INPUT, 1), (OUTPUT, 2), (WEIGHTS, 5)]
                .map(|(addr, kind)| RelocRegion {
                    addr,
                    size: 0x1000,
                    kind,
                })
                .to_vec(),
            patches: vec![
                patch(INPUT, [&[9], &[11], &[]]),
                patch(WEIGHTS, [&[12], &[15], &[]]),
                patch(OUTPUT, [&[19], &[], &[20]]),
            ],
            target_blobs: Vec::new(),
        }
    }

    fn faults(words: &[(u32, u32)], g: &RelocGroup) -> Vec<(RelocFault, usize)> {
        check_program(&code(words), &[g])
            .1
            .iter()
            .map(|i| (i.fault, i.word))
            .collect()
    }

    #[test]
    fn a_complete_table_passes() {
        let (stats, issues) = check_program(&code(&program()), &[&group()]);
        assert_eq!(issues, []);
        assert_eq!(
            (stats.address_words, stats.bank_fields, stats.undecoded),
            (3, 3, 0)
        );
    }

    #[test]
    fn every_single_missing_or_repeated_patch_is_found() {
        for p in 0..3 {
            for l in 0..3 {
                if group().patches[p].offset_lists[l].is_empty() {
                    continue;
                }
                let mut g = group();
                let w = g.patches[p].offset_lists[l].pop().unwrap() as usize;
                let want = if l == 0 {
                    RelocFault::AddressNotPatched
                } else {
                    RelocFault::BankNotPatched
                };
                assert!(faults(&program(), &g).contains(&(want, w)), "{p} {l}");

                let mut g = group();
                g.patches[p].offset_lists[l].push(w as u32);
                assert_eq!(
                    faults(&program(), &g),
                    [(RelocFault::PatchedTwice, w)],
                    "{p} {l}"
                );

                let mut g = group();
                g.patches[p].offset_lists[l].push(program().len() as u32);
                assert_eq!(
                    faults(&program(), &g),
                    [(RelocFault::PastEnd, program().len())],
                    "{p} {l}"
                );
            }
        }
        // Two groups that both name a word patch it twice.
        let (g, words) = (group(), code(&program()));
        assert_eq!(check_program(&words, &[&g, &g]).1.len(), 6);
    }

    #[test]
    fn patches_on_other_words_or_for_another_base_are_found() {
        let mut g = group();
        g.patches[0].offset_lists[0].push(10); // an on-chip address
        assert_eq!(faults(&program(), &g), [(RelocFault::NotAnAddress, 10)]);
        let mut g = group();
        g.patches[0].offset_lists[1].push(21); // a doorbell
        assert_eq!(faults(&program(), &g), [(RelocFault::NotAnAddress, 21)]);
        let mut g = group();
        let output = g.patches[2].offset_lists[0].clone();
        g.patches[2].offset_lists[0].clear();
        g.patches[0].offset_lists[0].extend(output);
        assert!(faults(&program(), &g).contains(&(RelocFault::BaseMismatch, 20)));
        assert!(faults(&program(), &g).contains(&(RelocFault::OutsideRegion, 19)));
    }

    #[test]
    fn an_address_missing_on_one_path_is_found() {
        // Skip the patched MOVI of the output on a branch that reuses the weight register.
        let mut w = program();
        w[18] = (0x6a00_0000 | (20 << 6) | 21, 20 * 8);
        let f = faults(&w, &group());
        assert!(f.contains(&(RelocFault::AddressNotSet, 20)), "{f:?}");
        // A transfer without a length still names an address when its register is not r0.
        let mut w = program();
        w[21] = (0x0c20_0000 | (10 << 15), 0x0381_0800);
        assert_eq!(faults(&w, &group()), [(RelocFault::BankNotPatched, 21)]);
    }

    #[test]
    fn only_an_undecoded_word_that_runs_limits_the_check() {
        let mut g = group();
        g.patches[2].offset_lists[0].clear();
        let missing = (RelocFault::AddressNotPatched, 19);
        let mut w = program();
        w.push((0x5400_0000, 0)); // after the halt
        assert!(faults(&w, &g).contains(&missing));
        // A stall word with a target and a branch into the middle of a word are not decoded.
        for (at, word) in [(10, (0x6800_0040, 8 * 19)), (18, (0x6b00_0000, 15 * 8 + 4))] {
            let mut w = program();
            w[at] = word;
            assert!(faults(&w, &group()).contains(&(RelocFault::Unproven, w.len())));
        }
    }

    #[test]
    fn a_transfer_outside_both_entries_is_refused() {
        let mut w = program();
        w.extend([dma(0, 10, 11, 8, 0), (0x7c00_0000, 0)]);
        let mut g = group();
        g.patches[0].offset_lists[1].push(23);
        assert_eq!(faults(&w, &g), [(RelocFault::NotReached, 23)]);
    }

    /// Tables and programs made to be slow or large stay cheap.
    #[test]
    fn crafted_programs_do_not_blow_up() {
        let n = 1usize << 17;
        let start = std::time::Instant::now();
        let patches = |base_addr, l0: Vec<u32>, l1: Vec<u32>| RelocPatch {
            base_addr,
            offset_lists: [l0, l1, Vec::new()],
        };
        let table = |patches| RelocGroup {
            regions: Vec::new(),
            patches,
            target_blobs: Vec::new(),
        };
        let mut w = vec![movi(10, INPUT); n / 2];
        w.extend(vec![dma(0, 10, 11, 8, 0); n / 2]);
        let half = n as u32 / 2;
        let g = table(vec![
            patches(INPUT, (0..half).collect(), Vec::new()),
            patches(OUTPUT, Vec::new(), (half..2 * half).collect()),
        ]);
        assert!(faults(&w, &g).len() >= n / 2);
        // Address sets that grow around loops.
        let (mut w, mut l0) = (vec![(0x6800_0040, 0); 8], Vec::new());
        while w.len() + 2 < n {
            l0.push(w.len() as u32);
            w.push(movi(2 + (w.len() as u32 / 2) % 60, INPUT));
            let to = (w.len() * 5 + 1) % n;
            w.push((0x6b00_0000 | (20 << 6) | 21, to as u32 * 8));
        }
        let g = table(vec![patches(INPUT, l0, Vec::new())]);
        let (stats, _) = check_program(&code(&w), &[&g]);
        assert_eq!(stats.undecoded, 1);
        // 16 MiB of branches: too many blocks to keep their registers.
        let n = 1usize << 21;
        let w: Vec<_> = (0..n)
            .map(|i| (0x6b00_0000 | (20 << 6) | 21, ((i * 7919) % n) as u32 * 8))
            .collect();
        let (stats, _) = check_program(&code(&w), &[]);
        assert_eq!(stats.undecoded, 1);
        // Many regions and many patched words.
        let n = 1u32 << 15;
        let mut w = program();
        w.truncate(8);
        w.extend((0..n).flat_map(|_| [movi(10, INPUT), dma(0, 10, 11, 8, 0)]));
        w.push((0x7c00_0000, 0));
        let mut g = table(vec![patches(
            INPUT,
            (0..n).map(|i| 8 + 2 * i).collect(),
            (0..n).map(|i| 9 + 2 * i).collect(),
        )]);
        g.regions = (0..1u64 << 16)
            .map(|i| RelocRegion {
                addr: INPUT + ((1 << 16) - i) * 0x1000,
                size: 0x1000,
                kind: 5,
            })
            .chain([RelocRegion {
                addr: INPUT,
                size: 0x1000,
                kind: 1,
            }])
            .collect();
        assert_eq!(faults(&w, &g), []);
        assert!(start.elapsed().as_secs() < 20, "{:?}", start.elapsed());
    }

    #[test]
    fn ranges_find_the_closest_or_a_wider_one() {
        let r = Ranges::new([(100, 1000), (200, 10), (300, 10), (2000, 5), (200, 4)]);
        for (addr, want) in [
            (99, None),
            (100, Some((100, 1000))),
            (205, Some((200, 10))),
            (250, Some((100, 1000))),
            (309, Some((300, 10))),
            (1099, Some((100, 1000))),
            (1100, None),
            (2004, Some((2000, 5))),
            (2005, None),
        ] {
            assert_eq!(r.find(addr), want, "{addr}");
        }
        assert_eq!(Ranges::new([]).find(0), None);
        assert_eq!(
            Ranges::new([(5, u64::MAX)]).find(u64::MAX),
            Some((5, u64::MAX))
        );
    }

    #[test]
    fn undecoded_programs_keep_the_table_checks() {
        let mut w = program();
        w[10] = (0x5400_0000 | 11, 0);
        assert_eq!(faults(&w, &group()), [(RelocFault::Unproven, w.len())]);
        assert!(!RelocFault::Unproven.is_refusal());
        let mut g = group();
        g.patches[2].offset_lists[2].clear();
        assert!(faults(&w, &g).contains(&(RelocFault::BankNotPatched, 20)));
        let mut g = group();
        g.patches[2].offset_lists[0].clear();
        assert!(faults(&w, &g).contains(&(RelocFault::AddressNotPatched, 20)));
    }
}
