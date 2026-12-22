// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

// Test helper, included by the tests of several crates: break the address patches of a compiled
// `.mxq` file.

use aries_mxq::{MXQ_SENTINEL, MxqArchive, RelocGroup, RelocPatch};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Fault {
    MissingAddress,
    MissingBank,
    Duplicate,
    PastEnd,
    /// The patch names the word before the address.
    WrongWord,
    /// Every patch of every program removed.
    NoTable,
}

fn bytes(patches: &[RelocPatch]) -> Vec<u8> {
    let mut out = (patches.len() as u32).to_le_bytes().to_vec();
    for p in patches {
        out.extend_from_slice(&p.base_addr.to_le_bytes());
        for list in &p.offset_lists {
            out.extend_from_slice(&(list.len() as u32).to_le_bytes());
            for w in list {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out.extend_from_slice(&MXQ_SENTINEL);
    }
    out
}

/// A copy of `raw` with `fault` in the last patch of every program.
pub fn broken(raw: &[u8], fault: Fault) -> Vec<u8> {
    let archive = MxqArchive::parse(raw).unwrap();
    let bundle = &archive.bundles[0];
    let groups: Vec<&RelocGroup> = bundle
        .instruction_blobs
        .iter()
        .filter_map(|b| b.inline_reloc.as_ref())
        .chain(&bundle.reloc_groups)
        .filter(|g| !g.patches.is_empty())
        .collect();
    assert!(!groups.is_empty());
    let (mut out, mut at) = (Vec::new(), 0usize);
    for g in groups {
        let old = bytes(&g.patches);
        let start = at + raw[at..].windows(old.len()).position(|w| w == old).unwrap();
        let mut patches = g.patches.clone();
        let last = patches.last_mut().unwrap();
        let bank = usize::from(last.offset_lists[1].is_empty()) + 1;
        match fault {
            Fault::MissingAddress => drop(last.offset_lists[0].pop().unwrap()),
            Fault::MissingBank => drop(last.offset_lists[bank].pop().unwrap()),
            Fault::Duplicate => {
                let w = last.offset_lists[0][0];
                last.offset_lists[0].push(w);
            }
            Fault::PastEnd => last.offset_lists[0].push(1 << 20),
            Fault::WrongWord => *last.offset_lists[0].last_mut().unwrap() -= 1,
            Fault::NoTable => patches.clear(),
        }
        out.extend_from_slice(&raw[at..start]);
        out.extend_from_slice(&bytes(&patches));
        at = start + old.len();
    }
    out.extend_from_slice(&raw[at..]);
    out
}
