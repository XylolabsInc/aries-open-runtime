// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Reading the next layer's KV cache into the CPU caches while the NPU runs (on by default,
//! `ARIES_KV_TOUCH=0` turns it off).
//!
//! Decode attention reads every cached key and value of a layer once per token, so at long
//! context it waits on host DRAM. While a one-row dispatch runs, the done-poll loop
//! ([`crate::pack_llm`]'s `SharedIoArena::submit_wave_then`) spins on this thread for most of the
//! dispatch's expected span. [`with_armed`] lets a decode step name the next layer's KV ranges
//! for the length of a closure (the layer's MLP dispatches); [`step`], called from that spin,
//! reads one byte per 64-byte line of them, a few KiB at a time, so the next attention finds
//! them in the last-level cache. Nothing is written and no value changes, so outputs keep their
//! bits; only the time attention waits on memory changes. The reads are plain loads, so every CPU can
//! do them. With the blocking submit there is no spin, so nothing is read.

use std::cell::RefCell;
use std::sync::OnceLock;

/// Bytes read per [`step`] call: 64 lines, a fraction of a microsecond from DRAM.
const STEP_BYTES: usize = 4096;
/// Cache line stride of the reads.
const LINE: usize = 64;
/// Upper bound on the bytes armed per layer, below the 32 MiB last-level cache of the hosts we
/// run on, so the touched lines are still there when attention reads them.
pub(crate) const CAP_BYTES: usize = 24 << 20;

struct Pending {
    // (start, length in bytes) of each range, valid while the `with_armed` call that set them
    // runs; never dereferenced after it returns.
    ranges: Vec<(*const u8, usize)>,
    idx: usize,
    off: usize,
}

thread_local! {
    static PENDING: RefCell<Option<Pending>> = const { RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Test-only override of [`enabled`] on the current thread (see [`with_forced`]).
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Bytes [`step`] has covered on this thread, for tests.
    static TOUCHED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Runs `f` with [`enabled`] returning `on` on this thread. Test-only.
#[cfg(test)]
pub(crate) fn with_forced<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(FORCED.with(|c| c.replace(Some(on))));
    f()
}

/// Bytes [`step`] has covered on this thread so far. Test-only.
#[cfg(test)]
pub(crate) fn touched_bytes() -> u64 {
    TOUCHED.with(std::cell::Cell::get)
}

/// `ARIES_KV_TOUCH`: unset, empty, `1`, `on`, `true` or `yes` leaves the touch on; `0`, `off`,
/// `false` or `no` turns it off, and so does any other value (with a warning), since the variable
/// is set mainly to turn it off.
pub(crate) fn enabled_from(raw: Option<&str>) -> bool {
    let Some(v) = raw.map(str::trim) else {
        return true;
    };
    match v.to_ascii_lowercase().as_str() {
        "" | "1" | "on" | "true" | "yes" => true,
        "0" | "off" | "false" | "no" => false,
        _ => {
            eprintln!("aries-ext: ARIES_KV_TOUCH={v:?} is not 0 or 1; using 0 (no touch)");
            false
        }
    }
}

/// The process-wide `ARIES_KV_TOUCH` setting, read once.
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_from(std::env::var("ARIES_KV_TOUCH").ok().as_deref()))
}

/// Runs `f` with `ranges` armed for [`step`] on this thread, then restores what was armed before
/// (also when `f` panics). The ranges stay borrowed for the whole call, so nothing can write or
/// free them while [`step`] may read them.
pub(crate) fn with_armed<R>(ranges: &[&[f32]], f: impl FnOnce() -> R) -> R {
    if ranges.iter().all(|r| r.is_empty()) {
        return f();
    }
    struct Restore(Option<Pending>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            PENDING.with(|p| *p.borrow_mut() = prev);
        }
    }
    let pending = Pending {
        ranges: ranges
            .iter()
            .filter(|r| !r.is_empty())
            .map(|r| (r.as_ptr().cast::<u8>(), std::mem::size_of_val(*r)))
            .collect(),
        idx: 0,
        off: 0,
    };
    let _restore = Restore(PENDING.with(|p| p.borrow_mut().replace(pending)));
    f()
}

/// Reads up to [`STEP_BYTES`] more of the armed ranges, one byte per line; returns whether it
/// read anything (false when nothing is armed on this thread or everything has been read).
pub(crate) fn step() -> bool {
    PENDING.with(|p| {
        let Ok(mut guard) = p.try_borrow_mut() else {
            return false;
        };
        let Some(pend) = guard.as_mut() else {
            return false;
        };
        let mut budget = STEP_BYTES;
        let mut read = false;
        while budget > 0 && pend.idx < pend.ranges.len() {
            let (start, len) = pend.ranges[pend.idx];
            let end = (pend.off + budget).min(len);
            let mut off = pend.off;
            while off < end {
                // SAFETY: `start..start + len` is a live `&[f32]` borrowed by the `with_armed`
                // call that armed it, which is still running (it disarms before returning or
                // unwinding), and `off < len`; a shared borrow means no write can race the read.
                #[allow(unsafe_code)]
                unsafe {
                    std::ptr::read_volatile(start.add(off));
                }
                off += LINE;
            }
            #[cfg(test)]
            TOUCHED.with(|c| c.set(c.get() + (end - pend.off) as u64));
            budget -= end - pend.off;
            read = true;
            if end >= len {
                pend.idx += 1;
                pend.off = 0;
            } else {
                pend.off = off.min(len);
            }
        }
        read
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn left() -> Option<(usize, usize, usize)> {
        PENDING.with(|p| p.borrow().as_ref().map(|q| (q.ranges.len(), q.idx, q.off)))
    }

    #[test]
    fn env_values() {
        assert!(enabled_from(None));
        for v in ["0", "off", "false", "no", " 0 ", "OFF", "2", "maybe"] {
            assert!(!enabled_from(Some(v)), "{v:?}");
        }
        for v in ["", "1", "on", "true", "yes", "ON", " 1 "] {
            assert!(enabled_from(Some(v)), "{v:?}");
        }
    }

    /// Armed ranges are read through to the end in [`STEP_BYTES`] steps, then `step` reports
    /// nothing left; outside `with_armed` nothing is armed.
    #[test]
    fn steps_cover_the_ranges_and_disarm() {
        let a = vec![1.0f32; 3000]; // 12,000 B: three steps
        let b = vec![2.0f32; 10]; // 40 B
        assert!(!step());
        let steps = with_armed(&[&a, &[], &b], || {
            assert_eq!(left(), Some((2, 0, 0)));
            let mut n = 0;
            while step() {
                n += 1;
                assert!(n < 100);
            }
            assert_eq!(left(), Some((2, 2, 0)));
            n
        });
        assert_eq!(steps, 3);
        assert_eq!(left(), None);
        assert!(!step());
        assert!(with_armed(&[&[], &[]], || left().is_none()));
    }

    /// A nested `with_armed` replaces the ranges for its call and restores the outer ones after
    /// it, also when its closure panics.
    #[test]
    fn nesting_restores_the_outer_ranges() {
        let a = vec![0.5f32; 64];
        let b = vec![0.25f32; 2048];
        with_armed(&[&a], || {
            with_armed(&[&b], || assert_eq!(left(), Some((1, 0, 0))));
            assert!(step());
            let r = std::panic::catch_unwind(|| with_armed(&[&b], || panic!("inner")));
            assert!(r.is_err());
            assert_eq!(left(), Some((1, 1, 0)));
            assert!(!step());
        });
        assert_eq!(left(), None);
    }
}
