// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic runtime-dispatched host SIMD kernels for MLA100 hybrid LLM execution.
//!
//! All backends (`Scalar`, `aarch64` NEON when compiled with `target_feature = "neon"`, `x86_64`
//! AVX2, and `x86_64` AVX2 + AVX-512F/DQ/BW/VL) avoid FMA contraction and assume default IEEE-754
//! round-to-nearest-even and gradual-underflow settings.
//!
//! Reduction contract: `dot_f32`, `dot4_f32`, and `sum_sq_f32` accumulate in 16 fixed `f32` lanes
//! and reduce via [`reduce16_f32`]; `amax_and_sum_sq_f64` accumulates squares in 8 fixed `f64`
//! lanes and reduces via [`reduce8_f64`]. Every backend shares this exact tree, yielding 0-ULP
//! bit-identical output across macOS arm64, Linux x86-64 (SSE2 / AVX2 / AVX-512), `CpuSim`, and
//! live MLA100 silicon without adding platform `libm` calls. Relative to legacy 1-lane left-fold
//! summation on normal inputs of length `n`, each individual reduction stays within the Higham
//! rounding bound `(gamma_n + gamma_(ceil(n/16)+4)) * sum(|a_i * b_i|)` (`f32`) and
//! `(gamma_n + gamma_(ceil(n/8)+3)) * sum(x_i^2)` (`f64`).

#![allow(unsafe_code)]

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use crate::portable_math::exp2_scale_from_k;
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
use crate::portable_math::{
    EXP_F32_HI_F64, EXP_F32_LO_F64, EXP_F64_NORMAL_HI, EXP_F64_NORMAL_LO, EXP2_TAB, EXP2_TAB_LO,
    exp_f32_core_eval, exp_f64_normal_eval,
};
use crate::portable_math::{portable_exp_f32, portable_exp_f64};

pub(crate) mod mamba;

const A16_MIN_F32: f32 = -32_768.0;
const A16_MAX_F32: f32 = 32_639.0;
const SQRT_2_OVER_PI: f32 = 0.797_884_6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SimdLevel {
    #[cfg_attr(
        all(target_arch = "aarch64", target_feature = "neon"),
        allow(dead_code)
    )]
    Scalar,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512_support() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
}

#[cfg(test)]
thread_local! {
    /// Test-only override of [`simd_level`] on the current thread (see [`with_simd_level`]).
    static FORCED_LEVEL: Cell<Option<SimdLevel>> = const { Cell::new(None) };
}

/// Every SIMD level this host can run, scalar first.
#[cfg(test)]
pub(crate) fn supported_simd_levels() -> Vec<SimdLevel> {
    #[allow(unused_mut)]
    let mut levels = vec![SimdLevel::Scalar];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            levels.push(SimdLevel::Avx2);
        }
        if has_avx512_support() {
            levels.push(SimdLevel::Avx512);
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    levels.push(SimdLevel::Neon);
    levels
}

/// Runs `f` with every dispatched kernel on the current thread at `level`, which must be in
/// [`supported_simd_levels`]. Host-pool work runs inline on this thread meanwhile, so it sees the
/// same level. Test-only: lets one host check every dispatch path it can execute.
#[cfg(test)]
pub(crate) fn with_simd_level<R>(level: SimdLevel, f: impl FnOnce() -> R) -> R {
    assert!(
        supported_simd_levels().contains(&level),
        "{level:?} is not supported on this host"
    );
    struct Restore(Option<SimdLevel>, bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED_LEVEL.with(|c| c.set(self.0));
            IN_HOST_POOL.with(|c| c.set(self.1));
        }
    }
    let _restore = Restore(
        FORCED_LEVEL.with(|c| c.replace(Some(level))),
        IN_HOST_POOL.with(|c| c.replace(true)),
    );
    f()
}

#[inline]
pub(crate) fn simd_level() -> SimdLevel {
    #[cfg(test)]
    if let Some(level) = FORCED_LEVEL.with(Cell::get) {
        return level;
    }
    static LEVEL: OnceLock<SimdLevel> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512_support() {
                return SimdLevel::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return SimdLevel::Avx2;
            }
            SimdLevel::Scalar
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            SimdLevel::Neon
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            SimdLevel::Scalar
        }
    })
}

/// Deterministic worker-thread cap for parallel host SIMD kernels.
///
/// Honors optional `ARIES_HOST_THREADS` (clamped `1..=32`) and otherwise caps at `min(cpus, 8)`
/// so batched prefill and long-context attention saturate local cores without oversubscription.
#[inline]
pub(crate) fn host_thread_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        if let Ok(raw) = std::env::var("ARIES_HOST_THREADS")
            && let Ok(n) = raw.trim().parse::<usize>()
        {
            return n.clamp(1, 32);
        }
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .clamp(1, 8)
    })
}

/// Thread cap for batched prefill attention, the one compute-bound host kernel: optional
/// `ARIES_ATTN_THREADS` (clamped `1..=32`), otherwise every hardware thread. The short,
/// memory-bound host steps (quantize, dequantize, activation) keep [`host_thread_cap`]: with every
/// hardware thread busy they lose more to descheduling than they gain. Splitting attention rows
/// over more threads does not change any row's arithmetic.
#[inline]
pub(crate) fn attn_thread_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        if let Ok(raw) = std::env::var("ARIES_ATTN_THREADS")
            && let Ok(n) = raw.trim().parse::<usize>()
        {
            return n.clamp(1, 32);
        }
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .clamp(1, 32)
    })
}

thread_local! {
    static IN_HOST_POOL: Cell<bool> = const { Cell::new(false) };
}

fn noop_job(_ctx: *const (), _idx: usize) {}

fn invoke_job<F: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
    // SAFETY: Caller holds `dispatch_lock` and blocks on `done_workers == active_workers` before
    // returning, so `ctx` points to a live, `Sync` `F` for the full duration of this generation.
    let f = unsafe { &*ctx.cast::<F>() };
    f(idx);
}

struct JobState {
    generation: u64,
    active_workers: usize,
    n_tasks: usize,
    /// Type-erased `(&F as *const F as usize, invoke_job::<F>)` valid strictly during one
    /// `parallel_for` generation while `dispatch_lock` is held.
    fn_ctx: usize,
    fn_call: fn(*const (), usize),
    done_workers: usize,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

struct HostPool {
    num_workers: AtomicUsize,
    dispatch_lock: Mutex<()>,
    next_task: AtomicUsize,
    state: Mutex<JobState>,
    /// One condition variable per worker, so a job wakes exactly its `active_workers` workers
    /// and the idle ones sleep on.
    wake: [Condvar; MAX_POOL_WORKERS],
    wake_caller: Condvar,
}

/// Pool workers at most: the 32-thread cap less the calling thread.
const MAX_POOL_WORKERS: usize = 31;

fn pool_worker_loop(pool: &'static HostPool, worker_id: usize) {
    IN_HOST_POOL.with(|f| f.set(true));
    let mut seen_gen = 0u64;
    loop {
        let (n_tasks, fn_ctx, fn_call) = {
            let mut st = pool.state.lock().expect("host pool lock");
            let cv = &pool.wake[worker_id];
            while st.generation == seen_gen || worker_id >= st.active_workers {
                st = cv.wait(st).expect("host pool wait");
            }
            seen_gen = st.generation;
            (st.n_tasks, st.fn_ctx, st.fn_call)
        };

        let res = catch_unwind(AssertUnwindSafe(|| {
            let ctx = fn_ctx as *const ();
            loop {
                let idx = pool.next_task.fetch_add(1, Ordering::Relaxed);
                if idx >= n_tasks {
                    break;
                }
                fn_call(ctx, idx);
            }
        }));

        let mut st = pool.state.lock().expect("host pool lock");
        if let Err(payload) = res
            && st.panic.is_none()
        {
            st.panic = Some(payload);
        }
        st.done_workers += 1;
        if st.done_workers >= st.active_workers {
            pool.wake_caller.notify_one();
        }
    }
}

fn global_host_pool() -> &'static HostPool {
    static POOL: OnceLock<HostPool> = OnceLock::new();
    let pool = POOL.get_or_init(|| HostPool {
        num_workers: AtomicUsize::new(0),
        dispatch_lock: Mutex::new(()),
        next_task: AtomicUsize::new(0),
        state: Mutex::new(JobState {
            generation: 0,
            active_workers: 0,
            n_tasks: 0,
            fn_ctx: 0,
            fn_call: noop_job,
            done_workers: 0,
            panic: None,
        }),
        wake: std::array::from_fn(|_| Condvar::new()),
        wake_caller: Condvar::new(),
    });
    static SPAWNED: OnceLock<()> = OnceLock::new();
    SPAWNED.get_or_init(|| {
        let avail = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let target_workers = host_thread_cap()
            .max(attn_thread_cap())
            .max(avail.clamp(1, 8))
            .clamp(1, 32)
            .saturating_sub(1)
            .min(MAX_POOL_WORKERS);
        let mut live = 0usize;
        for wid in 0..target_workers {
            if std::thread::Builder::new()
                .name(format!("aries-host-{wid}"))
                .spawn(move || pool_worker_loop(pool, wid))
                .is_ok()
            {
                live += 1;
            } else {
                break;
            }
        }
        pool.num_workers.store(live, Ordering::Release);
    });
    pool
}

/// Execute `f(task_idx)` for every `task_idx in 0..n_tasks` across up to `max_threads` threads
/// using the persistent idle-sleeping host pool (zero per-call thread creation).
///
/// Falls back cleanly to inline execution on nested calls, concurrent pool contention, or when
/// `max_threads <= 1` / `n_tasks <= 1`.
pub(crate) fn parallel_for<F: Fn(usize) + Sync>(n_tasks: usize, max_threads: usize, f: F) {
    if n_tasks == 0 {
        return;
    }
    if n_tasks == 1 || max_threads <= 1 || IN_HOST_POOL.with(Cell::get) {
        for i in 0..n_tasks {
            f(i);
        }
        return;
    }
    let pool = global_host_pool();
    let avail_workers = pool.num_workers.load(Ordering::Acquire);
    if avail_workers == 0 {
        for i in 0..n_tasks {
            f(i);
        }
        return;
    }
    let active_workers = (max_threads.min(n_tasks) - 1).min(avail_workers);
    if active_workers == 0 {
        for i in 0..n_tasks {
            f(i);
        }
        return;
    }
    let Ok(dispatch_guard) = pool.dispatch_lock.try_lock() else {
        for i in 0..n_tasks {
            f(i);
        }
        return;
    };

    let fn_ctx = (&raw const f) as usize;
    let fn_call: fn(*const (), usize) = invoke_job::<F>;

    {
        let mut st = pool.state.lock().expect("host pool lock");
        st.active_workers = active_workers;
        st.n_tasks = n_tasks;
        pool.next_task.store(0, Ordering::Release);
        st.fn_ctx = fn_ctx;
        st.fn_call = fn_call;
        st.done_workers = 0;
        st.panic = None;
        st.generation = st.generation.wrapping_add(1).max(1);
        // Each worker alone waits on its own variable, under the state lock.
        for cv in &pool.wake[..active_workers] {
            cv.notify_one();
        }
    }

    // Caller participates in the exact same atomic work loop so zero thread sits idle.
    let caller_res = catch_unwind(AssertUnwindSafe(|| {
        IN_HOST_POOL.with(|flag| flag.set(true));
        struct ResetFlag;
        impl Drop for ResetFlag {
            fn drop(&mut self) {
                IN_HOST_POOL.with(|flag| flag.set(false));
            }
        }
        let _reset = ResetFlag;
        loop {
            let idx = pool.next_task.fetch_add(1, Ordering::Relaxed);
            if idx >= n_tasks {
                break;
            }
            f(idx);
        }
    }));

    let worker_panic = {
        let mut st = pool.state.lock().expect("host pool lock");
        while st.done_workers < active_workers {
            st = pool.wake_caller.wait(st).expect("host pool caller wait");
        }
        st.active_workers = 0;
        st.fn_ctx = 0;
        st.fn_call = noop_job;
        st.panic.take()
    };

    // Release dispatch mutex BEFORE resuming any unwind so caught panics never poison the pool.
    drop(dispatch_guard);

    if let Err(payload) = caller_res {
        resume_unwind(payload);
    }
    if let Some(payload) = worker_panic {
        resume_unwind(payload);
    }
}

/// Partition `slice` into contiguous mutable sub-slices with lengths `chunk_lens` (whose sum must
/// not exceed `slice.len()`) and invoke `f(chunk_idx, sub_slice)` in parallel across up to
/// `max_threads` threads using the persistent host pool.
pub(crate) fn parallel_for_chunks_mut<T, F>(
    slice: &mut [T],
    chunk_lens: &[usize],
    max_threads: usize,
    f: F,
) where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let n = chunk_lens.len();
    if n == 0 {
        return;
    }
    if n == 1 || max_threads <= 1 || IN_HOST_POOL.with(Cell::get) {
        let mut rem = slice;
        for (idx, &len) in chunk_lens.iter().enumerate() {
            let (head, tail) = rem.split_at_mut(len);
            rem = tail;
            f(idx, head);
        }
        return;
    }

    struct RawSlice<T>(*mut T, usize);
    // SAFETY: Constructed via disjoint `split_at_mut`, and `parallel_for` executes each unique
    // `idx` in `0..n` exactly once before returning and releasing the borrow of `slice`.
    unsafe impl<T: Send> Sync for RawSlice<T> {}

    let mut parts: Vec<RawSlice<T>> = Vec::with_capacity(n);
    let mut rem = slice;
    for &len in chunk_lens {
        let (head, tail) = rem.split_at_mut(len);
        rem = tail;
        parts.push(RawSlice(head.as_mut_ptr(), head.len()));
    }
    let parts_ref = &parts;
    parallel_for(n, max_threads, |idx| {
        let RawSlice(ptr, len) = parts_ref[idx];
        // SAFETY: `idx` is unique across all invocations (`AtomicUsize::fetch_add(1)`), and
        // `parts` was built from non-overlapping `split_at_mut` regions of `slice`.
        let sub = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
        f(idx, sub);
    });
}

/// Parallel chunked partition over two paired mutable slices (`a` split by `lens_a`, `b` split by
/// `lens_b`, same number of chunks).
pub(crate) fn parallel_for_chunks_mut2<T, U, F>(
    a: &mut [T],
    lens_a: &[usize],
    b: &mut [U],
    lens_b: &[usize],
    max_threads: usize,
    f: F,
) where
    T: Send,
    U: Send,
    F: Fn(usize, &mut [T], &mut [U]) + Sync,
{
    assert_eq!(lens_a.len(), lens_b.len());
    let n = lens_a.len();
    if n == 0 {
        return;
    }
    if n == 1 || max_threads <= 1 || IN_HOST_POOL.with(Cell::get) {
        let mut rem_a = a;
        let mut rem_b = b;
        for idx in 0..n {
            let (ha, ta) = rem_a.split_at_mut(lens_a[idx]);
            let (hb, tb) = rem_b.split_at_mut(lens_b[idx]);
            rem_a = ta;
            rem_b = tb;
            f(idx, ha, hb);
        }
        return;
    }

    struct RawPair<T, U>(*mut T, usize, *mut U, usize);
    // SAFETY: Constructed via disjoint `split_at_mut` on both `a` and `b`, and each `idx` runs
    // once inside `parallel_for`.
    unsafe impl<T: Send, U: Send> Sync for RawPair<T, U> {}

    let mut parts: Vec<RawPair<T, U>> = Vec::with_capacity(n);
    let mut rem_a = a;
    let mut rem_b = b;
    for idx in 0..n {
        let (ha, ta) = rem_a.split_at_mut(lens_a[idx]);
        let (hb, tb) = rem_b.split_at_mut(lens_b[idx]);
        rem_a = ta;
        rem_b = tb;
        parts.push(RawPair(
            ha.as_mut_ptr(),
            ha.len(),
            hb.as_mut_ptr(),
            hb.len(),
        ));
    }
    let parts_ref = &parts;
    parallel_for(n, max_threads, |idx| {
        let RawPair(pa, la, pb, lb) = parts_ref[idx];
        // SAFETY: `idx` is unique across all invocations; regions are disjoint.
        let (sa, sb) = unsafe {
            (
                std::slice::from_raw_parts_mut(pa, la),
                std::slice::from_raw_parts_mut(pb, lb),
            )
        };
        f(idx, sa, sb);
    });
}

#[inline]
fn reduce16_f32(a: [f32; 16]) -> f32 {
    let s0 = a[0] + a[8];
    let s1 = a[1] + a[9];
    let s2 = a[2] + a[10];
    let s3 = a[3] + a[11];
    let s4 = a[4] + a[12];
    let s5 = a[5] + a[13];
    let s6 = a[6] + a[14];
    let s7 = a[7] + a[15];
    let t0 = s0 + s4;
    let t1 = s1 + s5;
    let t2 = s2 + s6;
    let t3 = s3 + s7;
    (t0 + t2) + (t1 + t3)
}

#[inline]
fn reduce8_f64(a: [f64; 8]) -> f64 {
    let s0 = a[0] + a[4];
    let s1 = a[1] + a[5];
    let s2 = a[2] + a[6];
    let s3 = a[3] + a[7];
    (s0 + s2) + (s1 + s3)
}

#[inline]
fn round_half_away_f32_scalar(x: f32) -> f32 {
    let ax = x.abs();
    let t = ax.trunc();
    let frac = ax - t;
    let r = if frac >= 0.5 { t + 1.0 } else { t };
    r.copysign(x)
}

#[inline]
fn encode_a16_lane(q: i32) -> (u8, u8) {
    let clamped = q.clamp(-32_768, 32_639);
    let hi = ((clamped + 128) >> 8) as i8;
    let lo = (clamped - (i32::from(hi) << 8)) as i8;
    (hi as u8, lo as u8)
}

#[inline]
fn decode_a16_lane(hi: u8, lo: u8) -> i32 {
    (i32::from(hi as i8) << 8) + i32::from(lo as i8)
}

#[inline]
fn fast_tanh_scalar(x: f32) -> f32 {
    let c = x.clamp(-4.97, 4.97);
    let x2 = c * c;
    let num = c * (135_135.0 + x2 * (17_325.0 + x2 * (378.0 + x2)));
    let den = 135_135.0 + x2 * (62_370.0 + x2 * (3_150.0 + x2 * 28.0));
    num / den
}

#[inline]
fn gelu_scalar(x: f32) -> f32 {
    0.5 * x * (1.0 + fast_tanh_scalar(SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)))
}

#[inline]
fn silu_scalar(x: f32) -> f32 {
    x / (1.0 + portable_exp_f32(-x))
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[inline]
fn silu_tail<const PRODUCT: bool>(
    gate: &[f32],
    up: &[f32],
    dst: &mut [f32],
    range: std::ops::Range<usize>,
) {
    for i in range {
        dst[i] = if PRODUCT {
            silu_scalar(gate[i]) * up[i]
        } else {
            silu_scalar(dst[i])
        };
    }
}

// ============================================================================
// Portable Scalar Reference Implementation (exact bit-for-bit contract)
// ============================================================================

pub(crate) mod scalar {
    use super::*;

    #[inline]
    pub(crate) fn axpy_pv_accumulate(
        weights: &[f32],
        v_rows: &[f32],
        head_dim: usize,
        acc: &mut [f32],
    ) {
        pv_accumulate_body(weights, v_rows, head_dim, acc);
    }

    #[inline]
    pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = [0.0f32; 16];
        let mut i = 0usize;
        while i + 16 <= n {
            for k in 0..16 {
                acc[k] += a[i + k] * b[i + k];
            }
            i += 16;
        }
        for k in 0..(n - i) {
            acc[k] += a[i + k] * b[i + k];
        }
        reduce16_f32(acc)
    }

    #[inline]
    pub(crate) fn dot4_f32(q: &[f32], k0: &[f32], k1: &[f32], k2: &[f32], k3: &[f32]) -> [f32; 4] {
        [
            dot_f32(q, k0),
            dot_f32(q, k1),
            dot_f32(q, k2),
            dot_f32(q, k3),
        ]
    }

    #[inline]
    pub(crate) fn sum_sq_f32(x: &[f32]) -> f32 {
        let n = x.len();
        let mut acc = [0.0f32; 16];
        let mut i = 0usize;
        while i + 16 <= n {
            for k in 0..16 {
                let v = x[i + k];
                acc[k] += v * v;
            }
            i += 16;
        }
        for k in 0..(n - i) {
            let v = x[i + k];
            acc[k] += v * v;
        }
        reduce16_f32(acc)
    }

    #[inline]
    pub(crate) fn rms_scale_into(x: &[f32], gamma: &[f32], inv: f32, dst: &mut [f32]) {
        for ((&xv, &gv), d) in x.iter().zip(gamma.iter()).zip(dst.iter_mut()) {
            *d = (xv * inv) * gv;
        }
    }

    #[inline]
    pub(crate) fn rms_scale_add_into(x: &[f32], gamma: &[f32], inv: f32, acc: &mut [f32]) {
        for ((&xv, &gv), a) in x.iter().zip(gamma.iter()).zip(acc.iter_mut()) {
            *a += (xv * inv) * gv;
        }
    }

    #[inline]
    pub(crate) fn rms_scale_inplace(x: &mut [f32], gamma: &[f32], inv: f32) {
        for (v, &g) in x.iter_mut().zip(gamma.iter()) {
            *v = (*v * inv) * g;
        }
    }

    #[inline]
    pub(crate) fn scale_inplace(x: &mut [f32], scale: f32) {
        for v in x.iter_mut() {
            *v *= scale;
        }
    }

    #[inline]
    pub(crate) fn add_inplace(dst: &mut [f32], src: &[f32]) {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s;
        }
    }

    #[inline]
    pub(crate) fn rope_apply_head(
        head: &mut [f32],
        pair_stride: usize,
        rot_pairs: usize,
        cos: &[f32],
        sin: &[f32],
    ) {
        let (lo, hi) = head.split_at_mut(pair_stride);
        assert!(lo.len() >= rot_pairs && hi.len() >= rot_pairs);
        assert!(cos.len() >= rot_pairs && sin.len() >= rot_pairs);
        for d in 0..rot_pairs {
            let a = lo[d];
            let b = hi[d];
            let c = cos[d];
            let s = sin[d];
            lo[d] = a * c - b * s;
            hi[d] = b * c + a * s;
        }
    }

    #[inline]
    pub(crate) fn softmax_exp_sum_inplace(scores: &mut [f32], max_s: f32) -> f64 {
        let mut sum = 0.0f64;
        for sc in scores.iter_mut() {
            let e = portable_exp_f64(f64::from(*sc - max_s));
            *sc = e as f32;
            sum += e;
        }
        sum
    }

    #[inline]
    pub(crate) fn axpy_pv_into(weights: &[f32], v_rows: &[f32], head_dim: usize, dst: &mut [f32]) {
        assert!(
            weights
                .len()
                .checked_mul(head_dim)
                .is_some_and(|need| v_rows.len() >= need)
                && dst.len() >= head_dim
        );
        dst[..head_dim].fill(0.0);
        for (wi, &w) in weights.iter().enumerate() {
            let vh = &v_rows[wi * head_dim..(wi + 1) * head_dim];
            for d in 0..head_dim {
                dst[d] += w * vh[d];
            }
        }
    }

    #[inline]
    pub(crate) fn silu_mul_into(gate: &[f32], up: &[f32], dst: &mut [f32]) {
        let n = gate.len().min(up.len()).min(dst.len());
        for i in 0..n {
            dst[i] = silu_scalar(gate[i]) * up[i];
        }
    }

    #[inline]
    pub(crate) fn silu_inplace(dst: &mut [f32]) {
        for x in dst {
            *x = silu_scalar(*x);
        }
    }

    #[inline]
    pub(crate) fn gelu_mul_into(gate: &[f32], up: &[f32], dst: &mut [f32]) {
        let n = gate.len().min(up.len()).min(dst.len());
        for i in 0..n {
            dst[i] = gelu_scalar(gate[i]) * up[i];
        }
    }

    #[inline]
    pub(crate) fn gelu_mul_inplace(gate_dst: &mut [f32], up: &[f32]) {
        let n = gate_dst.len().min(up.len());
        for i in 0..n {
            gate_dst[i] = gelu_scalar(gate_dst[i]) * up[i];
        }
    }

    #[inline]
    pub(crate) fn amax_and_sum_sq_f64(x: &[f32]) -> (f32, f64) {
        let n = x.len();
        let mut amax = 0.0f32;
        let mut acc = [0.0f64; 8];
        let mut i = 0usize;
        while i + 8 <= n {
            for k in 0..8 {
                let v = x[i + k];
                amax = amax.max(v.abs());
                let vd = f64::from(v);
                acc[k] += vd * vd;
            }
            i += 8;
        }
        for k in 0..(n - i) {
            let v = x[i + k];
            amax = amax.max(v.abs());
            let vd = f64::from(v);
            acc[k] += vd * vd;
        }
        (amax, reduce8_f64(acc))
    }

    #[inline]
    pub(crate) fn quantize_a16_tiles_into(x: &[f32], inv_dyn: f32, dst: &mut [u8]) {
        let tiles = x.len().div_ceil(64);
        assert!(tiles.checked_mul(128).is_some_and(|need| dst.len() >= need));
        for t in 0..tiles {
            let base = t * 128;
            let x0 = t * 64;
            let lim = 64usize.min(x.len() - x0);
            for c in 0..lim {
                let q = round_half_away_f32_scalar(x[x0 + c] * inv_dyn)
                    .clamp(A16_MIN_F32, A16_MAX_F32) as i32;
                let (hi, lo) = encode_a16_lane(q);
                dst[base + c] = hi;
                dst[base + 64 + c] = lo;
            }
            if lim < 64 {
                dst[base + lim..base + 64].fill(0);
                dst[base + 64 + lim..base + 128].fill(0);
            }
        }
    }

    #[inline]
    pub(crate) fn dequant_o16_tile_into(
        hi: &[u8],
        lo: &[u8],
        scales: &[f32],
        fallback: f32,
        per_ch: bool,
        inv_ratio: f32,
        dst: &mut [f32],
    ) {
        let lim = dst.len();
        assert!(hi.len() >= lim && lo.len() >= lim && (!per_ch || scales.len() >= lim));
        if per_ch {
            for c in 0..lim {
                let v = decode_a16_lane(hi[c], lo[c]);
                dst[c] = (v as f32) * (scales[c] * inv_ratio);
            }
        } else {
            for c in 0..lim {
                let v = decode_a16_lane(hi[c], lo[c]);
                dst[c] = (v as f32) * fallback;
            }
        }
    }

    #[inline]
    pub(crate) fn amax_f32(x: &[f32]) -> f32 {
        let mut amax = 0.0f32;
        for &v in x {
            amax = amax.max(v.abs());
        }
        amax
    }

    #[inline]
    pub(crate) fn quantize_a8_into(x: &[f32], inv_dyn: f32, dst: &mut [u8]) {
        let n = x.len();
        assert!(dst.len() >= n);
        for c in 0..n {
            let q = round_half_away_f32_scalar(x[c] * inv_dyn).clamp(-128.0, 127.0) as i8;
            dst[c] = q as u8;
        }
    }

    #[inline]
    pub(crate) fn dequant_o8_into(
        raw: &[u8],
        scales: &[f32],
        fallback: f32,
        per_ch: bool,
        inv_ratio: f32,
        dst: &mut [f32],
    ) {
        let lim = dst.len();
        assert!(raw.len() >= lim && (!per_ch || scales.len() >= lim));
        if per_ch {
            for c in 0..lim {
                dst[c] = f32::from(raw[c] as i8) * (scales[c] * inv_ratio);
            }
        } else {
            for c in 0..lim {
                dst[c] = f32::from(raw[c] as i8) * fallback;
            }
        }
    }

    #[inline]
    pub(crate) fn fwht_block_inplace(blk: &mut [f32]) {
        let b = blk.len();
        debug_assert!(b >= 2 && b.is_power_of_two());
        let scale = 1.0f32 / (b as f32).sqrt();
        let mut h = 1usize;
        while h < b {
            for pair in blk.chunks_exact_mut(h << 1) {
                let (lo, hi) = pair.split_at_mut(h);
                for (u, v) in lo.iter_mut().zip(hi.iter_mut()) {
                    let a = *u;
                    let c = *v;
                    *u = a + c;
                    *v = a - c;
                }
            }
            h <<= 1;
        }
        for v in blk.iter_mut() {
            *v *= scale;
        }
    }

    #[inline]
    pub(crate) fn mul_inplace(x: &mut [f32], s: &[f32]) {
        let n = x.len().min(s.len());
        for i in 0..n {
            x[i] *= s[i];
        }
    }

    #[inline]
    pub(crate) fn argmax_o16_into(
        raw: &[u8],
        n: usize,
        out_scales: &[f32],
        inv_ratio: f32,
    ) -> (usize, f32) {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        let per_ch = out_scales.len() >= n;
        let fallback = out_scales.first().copied().unwrap_or(1.0) * inv_ratio;
        let tiles = n.div_ceil(64);
        assert!(tiles.checked_mul(128).is_some_and(|need| raw.len() >= need));
        for t in 0..tiles {
            let base = t * 128;
            let o0 = t * 64;
            let lim = 64usize.min(n - o0);
            for c in 0..lim {
                let q = decode_a16_lane(raw[base + c], raw[base + 64 + c]);
                let sc = if per_ch {
                    out_scales[o0 + c] * inv_ratio
                } else {
                    fallback
                };
                let v = (q as f32) * sc;
                if v > best_v {
                    best_v = v;
                    best_i = o0 + c;
                }
            }
        }
        (best_i, best_v)
    }

    #[inline]
    pub(crate) fn argmax_o8_into(
        raw: &[u8],
        n: usize,
        out_scales: &[f32],
        inv_ratio: f32,
    ) -> (usize, f32) {
        let len = n.min(raw.len());
        let per_ch = out_scales.len() >= len;
        let fallback = out_scales.first().copied().unwrap_or(1.0) * inv_ratio;
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &b) in raw[..len].iter().enumerate() {
            let sc = if per_ch {
                out_scales[i] * inv_ratio
            } else {
                fallback
            };
            let v = f32::from(b as i8) * sc;
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        (best_i, best_v)
    }

    #[inline]
    pub(crate) fn decode_q8_row_scaled(src: &[u8], scale: f32, dst: &mut [f32]) {
        for (&b, d) in src.iter().zip(dst.iter_mut()) {
            *d = f32::from(b as i8) * scale;
        }
    }

    #[inline]
    pub(crate) fn gdn_decay_read_row(row: &mut [f32], decay: f32, ki: f32, kv_mem: &mut [f32]) {
        for (r, m) in row.iter_mut().zip(kv_mem.iter_mut()) {
            let s = *r * decay;
            *r = s;
            *m += s * ki;
        }
    }

    #[inline]
    pub(crate) fn gdn_delta_read_row(
        row: &mut [f32],
        ki: f32,
        qi: f32,
        kv_mem: &[f32],
        y_head: &mut [f32],
    ) {
        for ((r, &m), y) in row.iter_mut().zip(kv_mem.iter()).zip(y_head.iter_mut()) {
            let s = *r + ki * m;
            *r = s;
            *y += s * qi;
        }
    }
}

// ============================================================================
// x86_64 AVX2 Backend (256-bit YMM, non-FMA, 0-ULP bit-exact to scalar)
// ============================================================================

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    use super::*;

    /// # Safety
    /// The CPU must support AVX2.
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn axpy_pv_accumulate(
        weights: &[f32],
        v_rows: &[f32],
        head_dim: usize,
        acc: &mut [f32],
    ) {
        pv_accumulate_body(weights, v_rows, head_dim, acc);
    }
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n <= a.len()` and `b.len()`.
            unsafe {
                let va0 = _mm256_loadu_ps(ap.add(i));
                let vb0 = _mm256_loadu_ps(bp.add(i));
                let va1 = _mm256_loadu_ps(ap.add(i + 8));
                let vb1 = _mm256_loadu_ps(bp.add(i + 8));
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(va0, vb0));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(va1, vb1));
            }
            i += 16;
        }
        let mut arr = [0.0f32; 16];
        // SAFETY: `arr` has 16 `f32` elements.
        unsafe {
            _mm256_storeu_ps(arr.as_mut_ptr(), acc0);
            _mm256_storeu_ps(arr.as_mut_ptr().add(8), acc1);
        }
        for k in 0..(n - i) {
            arr[k] += a[i + k] * b[i + k];
        }
        reduce16_f32(arr)
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn dot4_f32(
        q: &[f32],
        k0: &[f32],
        k1: &[f32],
        k2: &[f32],
        k3: &[f32],
    ) -> [f32; 4] {
        let n = q.len();
        if k0.len() != n || k1.len() != n || k2.len() != n || k3.len() != n {
            // SAFETY: caller already guarantees AVX2 is enabled.
            return unsafe {
                [
                    dot_f32(q, k0),
                    dot_f32(q, k1),
                    dot_f32(q, k2),
                    dot_f32(q, k3),
                ]
            };
        }
        let qp = q.as_ptr();
        let p0 = k0.as_ptr();
        let p1 = k1.as_ptr();
        let p2 = k2.as_ptr();
        let p3 = k3.as_ptr();
        let mut a0_lo = _mm256_setzero_ps();
        let mut a0_hi = _mm256_setzero_ps();
        let mut a1_lo = _mm256_setzero_ps();
        let mut a1_hi = _mm256_setzero_ps();
        let mut a2_lo = _mm256_setzero_ps();
        let mut a2_hi = _mm256_setzero_ps();
        let mut a3_lo = _mm256_setzero_ps();
        let mut a3_hi = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` across all five slices.
            unsafe {
                let q_lo = _mm256_loadu_ps(qp.add(i));
                let q_hi = _mm256_loadu_ps(qp.add(i + 8));
                a0_lo = _mm256_add_ps(a0_lo, _mm256_mul_ps(q_lo, _mm256_loadu_ps(p0.add(i))));
                a0_hi = _mm256_add_ps(a0_hi, _mm256_mul_ps(q_hi, _mm256_loadu_ps(p0.add(i + 8))));
                a1_lo = _mm256_add_ps(a1_lo, _mm256_mul_ps(q_lo, _mm256_loadu_ps(p1.add(i))));
                a1_hi = _mm256_add_ps(a1_hi, _mm256_mul_ps(q_hi, _mm256_loadu_ps(p1.add(i + 8))));
                a2_lo = _mm256_add_ps(a2_lo, _mm256_mul_ps(q_lo, _mm256_loadu_ps(p2.add(i))));
                a2_hi = _mm256_add_ps(a2_hi, _mm256_mul_ps(q_hi, _mm256_loadu_ps(p2.add(i + 8))));
                a3_lo = _mm256_add_ps(a3_lo, _mm256_mul_ps(q_lo, _mm256_loadu_ps(p3.add(i))));
                a3_hi = _mm256_add_ps(a3_hi, _mm256_mul_ps(q_hi, _mm256_loadu_ps(p3.add(i + 8))));
            }
            i += 16;
        }
        let mut b0 = [0.0f32; 16];
        let mut b1 = [0.0f32; 16];
        let mut b2 = [0.0f32; 16];
        let mut b3 = [0.0f32; 16];
        // SAFETY: each array has 16 `f32` elements.
        unsafe {
            _mm256_storeu_ps(b0.as_mut_ptr(), a0_lo);
            _mm256_storeu_ps(b0.as_mut_ptr().add(8), a0_hi);
            _mm256_storeu_ps(b1.as_mut_ptr(), a1_lo);
            _mm256_storeu_ps(b1.as_mut_ptr().add(8), a1_hi);
            _mm256_storeu_ps(b2.as_mut_ptr(), a2_lo);
            _mm256_storeu_ps(b2.as_mut_ptr().add(8), a2_hi);
            _mm256_storeu_ps(b3.as_mut_ptr(), a3_lo);
            _mm256_storeu_ps(b3.as_mut_ptr().add(8), a3_hi);
        }
        for rem in 0..(n - i) {
            let qv = q[i + rem];
            b0[rem] += qv * k0[i + rem];
            b1[rem] += qv * k1[i + rem];
            b2[rem] += qv * k2[i + rem];
            b3[rem] += qv * k3[i + rem];
        }
        [
            reduce16_f32(b0),
            reduce16_f32(b1),
            reduce16_f32(b2),
            reduce16_f32(b3),
        ]
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn sum_sq_f32(x: &[f32]) -> f32 {
        let n = x.len();
        let xp = x.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n == x.len()`.
            unsafe {
                let v0 = _mm256_loadu_ps(xp.add(i));
                let v1 = _mm256_loadu_ps(xp.add(i + 8));
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(v0, v0));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(v1, v1));
            }
            i += 16;
        }
        let mut arr = [0.0f32; 16];
        // SAFETY: `arr` has 16 `f32` elements.
        unsafe {
            _mm256_storeu_ps(arr.as_mut_ptr(), acc0);
            _mm256_storeu_ps(arr.as_mut_ptr().add(8), acc1);
        }
        for k in 0..(n - i) {
            let v = x[i + k];
            arr[k] += v * v;
        }
        reduce16_f32(arr)
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn rms_scale_into(x: &[f32], gamma: &[f32], inv: f32, dst: &mut [f32]) {
        let n = x.len().min(gamma.len()).min(dst.len());
        let vinv = _mm256_set1_ps(inv);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` for all three slices.
            unsafe {
                let vx = _mm256_loadu_ps(x.as_ptr().add(i));
                let vg = _mm256_loadu_ps(gamma.as_ptr().add(i));
                let out = _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vg);
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), out);
            }
            i += 8;
        }
        for k in i..n {
            dst[k] = (x[k] * inv) * gamma[k];
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn rms_scale_add_into(x: &[f32], gamma: &[f32], inv: f32, acc: &mut [f32]) {
        let n = x.len().min(gamma.len()).min(acc.len());
        let vinv = _mm256_set1_ps(inv);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` for all three slices.
            unsafe {
                let vx = _mm256_loadu_ps(x.as_ptr().add(i));
                let vg = _mm256_loadu_ps(gamma.as_ptr().add(i));
                let va = _mm256_loadu_ps(acc.as_ptr().add(i));
                let out = _mm256_add_ps(va, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vg));
                _mm256_storeu_ps(acc.as_mut_ptr().add(i), out);
            }
            i += 8;
        }
        for k in i..n {
            acc[k] += (x[k] * inv) * gamma[k];
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn rms_scale_inplace(x: &mut [f32], gamma: &[f32], inv: f32) {
        let n = x.len().min(gamma.len());
        let vinv = _mm256_set1_ps(inv);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` for both slices.
            unsafe {
                let vx = _mm256_loadu_ps(x.as_ptr().add(i));
                let vg = _mm256_loadu_ps(gamma.as_ptr().add(i));
                let out = _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vg);
                _mm256_storeu_ps(x.as_mut_ptr().add(i), out);
            }
            i += 8;
        }
        for k in i..n {
            x[k] = (x[k] * inv) * gamma[k];
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn scale_inplace(x: &mut [f32], scale: f32) {
        let n = x.len();
        let vs = _mm256_set1_ps(scale);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let vx = _mm256_loadu_ps(x.as_ptr().add(i));
                _mm256_storeu_ps(x.as_mut_ptr().add(i), _mm256_mul_ps(vx, vs));
            }
            i += 8;
        }
        for v in &mut x[i..n] {
            *v *= scale;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn add_inplace(dst: &mut [f32], src: &[f32]) {
        let n = dst.len().min(src.len());
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let vd = _mm256_loadu_ps(dst.as_ptr().add(i));
                let vs = _mm256_loadu_ps(src.as_ptr().add(i));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_add_ps(vd, vs));
            }
            i += 8;
        }
        for k in i..n {
            dst[k] += src[k];
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn rope_apply_head(
        head: &mut [f32],
        pair_stride: usize,
        rot_pairs: usize,
        cos: &[f32],
        sin: &[f32],
    ) {
        let (lo, hi) = head.split_at_mut(pair_stride);
        assert!(lo.len() >= rot_pairs && hi.len() >= rot_pairs);
        assert!(cos.len() >= rot_pairs && sin.len() >= rot_pairs);
        let mut d = 0usize;
        while d + 8 <= rot_pairs {
            // SAFETY: `d + 8 <= rot_pairs` for `lo`, `hi`, `cos`, `sin`.
            unsafe {
                let a = _mm256_loadu_ps(lo.as_ptr().add(d));
                let b = _mm256_loadu_ps(hi.as_ptr().add(d));
                let c = _mm256_loadu_ps(cos.as_ptr().add(d));
                let s = _mm256_loadu_ps(sin.as_ptr().add(d));
                let nlo = _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s));
                let nhi = _mm256_add_ps(_mm256_mul_ps(b, c), _mm256_mul_ps(a, s));
                _mm256_storeu_ps(lo.as_mut_ptr().add(d), nlo);
                _mm256_storeu_ps(hi.as_mut_ptr().add(d), nhi);
            }
            d += 8;
        }
        for k in d..rot_pairs {
            let a = lo[k];
            let b = hi[k];
            let c = cos[k];
            let s = sin[k];
            lo[k] = a * c - b * s;
            hi[k] = b * c + a * s;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn lookup_scale_f64(kf: __m256d) -> (__m256d, __m256d, __m256d) {
        let vmask63 = _mm_set1_epi32(63);
        let v1023 = _mm256_set1_epi64x(1023);
        let k_i32 = _mm256_cvttpd_epi32(kf);
        let idx_i32 = _mm_and_si128(k_i32, vmask63);
        let exp2_i32 = _mm_srai_epi32::<6>(k_i32);
        let exp2_i64 = _mm256_cvtepi32_epi64(exp2_i32);
        let sc = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(exp2_i64, v1023)));
        // SAFETY: `idx_i32` is masked to `0..64`, matching `EXP2_TAB`/`EXP2_TAB_LO` length 64.
        let (th, tl) = unsafe {
            (
                _mm256_castsi256_pd(_mm256_i32gather_epi64::<8>(
                    EXP2_TAB.as_ptr().cast::<i64>(),
                    idx_i32,
                )),
                _mm256_castsi256_pd(_mm256_i32gather_epi64::<8>(
                    EXP2_TAB_LO.as_ptr().cast::<i64>(),
                    idx_i32,
                )),
            )
        };
        (th, tl, sc)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn lookup_scale_f32(kf: __m256d) -> (__m256d, __m256d) {
        let vmask63 = _mm_set1_epi32(63);
        let v1023 = _mm256_set1_epi64x(1023);
        let k_i32 = _mm256_cvttpd_epi32(kf);
        let idx_i32 = _mm_and_si128(k_i32, vmask63);
        let exp2_i32 = _mm_srai_epi32::<6>(k_i32);
        let exp2_i64 = _mm256_cvtepi32_epi64(exp2_i32);
        let sc = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(exp2_i64, v1023)));
        // SAFETY: `idx_i32` is masked to `0..64`, matching `EXP2_TAB` length 64.
        let th = unsafe {
            _mm256_castsi256_pd(_mm256_i32gather_epi64::<8>(
                EXP2_TAB.as_ptr().cast::<i64>(),
                idx_i32,
            ))
        };
        (th, sc)
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn softmax_exp_sum_inplace(scores: &mut [f32], max_s: f32) -> f64 {
        let n = scores.len();
        let vmax = _mm_set1_ps(max_s);
        let vlo = _mm256_set1_pd(EXP_F64_NORMAL_LO);
        let vhi = _mm256_set1_pd(EXP_F64_NORMAL_HI);

        let mut sum = 0.0f64;
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n == scores.len()`.
            unsafe {
                let s4 = _mm_loadu_ps(scores.as_ptr().add(i));
                let diff = _mm_sub_ps(s4, vmax);
                let x = _mm256_cvtps_pd(diff);
                let ge_lo = _mm256_cmp_pd::<_CMP_GE_OQ>(x, vlo);
                let le_hi = _mm256_cmp_pd::<_CMP_LE_OQ>(x, vhi);
                let ok = _mm256_movemask_pd(_mm256_and_pd(ge_lo, le_hi));
                if ok == 0b1111 {
                    let e = exp_f64_normal_eval!(
                        x,
                        _mm256_set1_pd,
                        _mm256_add_pd,
                        _mm256_sub_pd,
                        _mm256_mul_pd,
                        lookup_scale_f64
                    );
                    let mut earr = [0.0f64; 4];
                    _mm256_storeu_pd(earr.as_mut_ptr(), e);
                    _mm_storeu_ps(scores.as_mut_ptr().add(i), _mm256_cvtpd_ps(e));
                    sum += earr[0];
                    sum += earr[1];
                    sum += earr[2];
                    sum += earr[3];
                } else {
                    for k in 0..4 {
                        let e = portable_exp_f64(f64::from(scores[i + k] - max_s));
                        scores[i + k] = e as f32;
                        sum += e;
                    }
                }
            }
            i += 4;
        }
        for sc in &mut scores[i..n] {
            let e = portable_exp_f64(f64::from(*sc - max_s));
            *sc = e as f32;
            sum += e;
        }
        sum
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn axpy_pv_into(
        weights: &[f32],
        v_rows: &[f32],
        head_dim: usize,
        dst: &mut [f32],
    ) {
        let win_len = weights.len();
        assert!(
            win_len
                .checked_mul(head_dim)
                .is_some_and(|need| v_rows.len() >= need)
                && dst.len() >= head_dim
        );
        let vp = v_rows.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut d = 0usize;
        while d + 64 <= head_dim {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut a4 = _mm256_setzero_ps();
            let mut a5 = _mm256_setzero_ps();
            let mut a6 = _mm256_setzero_ps();
            let mut a7 = _mm256_setzero_ps();
            for (t, &w) in weights.iter().enumerate() {
                let vw = _mm256_set1_ps(w);
                // SAFETY: `t < win_len` and `d + 64 <= head_dim`.
                unsafe {
                    let row = vp.add(t * head_dim + d);
                    a0 = _mm256_add_ps(a0, _mm256_mul_ps(vw, _mm256_loadu_ps(row)));
                    a1 = _mm256_add_ps(a1, _mm256_mul_ps(vw, _mm256_loadu_ps(row.add(8))));
                    a2 = _mm256_add_ps(a2, _mm256_mul_ps(vw, _mm256_loadu_ps(row.add(16))));
                    a3 = _mm256_add_ps(a3, _mm256_mul_ps(vw, _mm256_loadu_ps(row.add(24))));
                    a4 = _mm256_add_ps(a4, _mm256_mul_ps(vw, _mm256_loadu_ps(row.add(32))));
                    a5 = _mm256_add_ps(a5, _mm256_mul_ps(vw, _mm256_loadu_ps(row.add(40))));
                    a6 = _mm256_add_ps(a6, _mm256_mul_ps(vw, _mm256_loadu_ps(row.add(48))));
                    a7 = _mm256_add_ps(a7, _mm256_mul_ps(vw, _mm256_loadu_ps(row.add(56))));
                }
            }
            // SAFETY: `d + 64 <= head_dim <= dst.len()`.
            unsafe {
                _mm256_storeu_ps(dp.add(d), a0);
                _mm256_storeu_ps(dp.add(d + 8), a1);
                _mm256_storeu_ps(dp.add(d + 16), a2);
                _mm256_storeu_ps(dp.add(d + 24), a3);
                _mm256_storeu_ps(dp.add(d + 32), a4);
                _mm256_storeu_ps(dp.add(d + 40), a5);
                _mm256_storeu_ps(dp.add(d + 48), a6);
                _mm256_storeu_ps(dp.add(d + 56), a7);
            }
            d += 64;
        }
        while d + 8 <= head_dim {
            let mut a0 = _mm256_setzero_ps();
            for (t, &w) in weights.iter().enumerate() {
                let vw = _mm256_set1_ps(w);
                // SAFETY: `t < win_len` and `d + 8 <= head_dim`.
                unsafe {
                    a0 = _mm256_add_ps(
                        a0,
                        _mm256_mul_ps(vw, _mm256_loadu_ps(vp.add(t * head_dim + d))),
                    );
                }
            }
            // SAFETY: `d + 8 <= head_dim <= dst.len()`.
            unsafe {
                _mm256_storeu_ps(dp.add(d), a0);
            }
            d += 8;
        }
        if d < head_dim {
            dst[d..head_dim].fill(0.0);
            for (t, &w) in weights.iter().enumerate() {
                let base = t * head_dim;
                for k in d..head_dim {
                    dst[k] += w * v_rows[base + k];
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn silu_mul_into(gate: &[f32], up: &[f32], dst: &mut [f32]) {
        silu::<true>(gate, up, dst);
    }

    #[target_feature(enable = "avx2")]
    pub(crate) fn silu_inplace(dst: &mut [f32]) {
        silu::<false>(&[], &[], dst);
    }

    #[target_feature(enable = "avx2")]
    fn silu<const PRODUCT: bool>(gate: &[f32], up: &[f32], dst: &mut [f32]) {
        let n = if PRODUCT {
            gate.len().min(up.len()).min(dst.len())
        } else {
            dst.len()
        };
        let vlo = _mm256_set1_pd(EXP_F32_LO_F64);
        let vhi = _mm256_set1_pd(EXP_F32_HI_F64);
        let vneg0 = _mm_set1_ps(-0.0);
        let vone_f32 = _mm_set1_ps(1.0);

        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` fits dst and, for PRODUCT, both input slices.
            unsafe {
                let dst_ptr = dst.as_mut_ptr().add(i);
                let gate_ptr = if PRODUCT {
                    gate.as_ptr().add(i)
                } else {
                    dst_ptr.cast_const()
                };
                let g4 = _mm_loadu_ps(gate_ptr);
                let ng4 = _mm_xor_ps(g4, vneg0);
                let x = _mm256_cvtps_pd(ng4);
                let gt_lo = _mm256_cmp_pd::<_CMP_GT_OQ>(x, vlo);
                let lt_hi = _mm256_cmp_pd::<_CMP_LT_OQ>(x, vhi);
                let ok = _mm256_movemask_pd(_mm256_and_pd(gt_lo, lt_hi));
                if ok == 0b1111 {
                    let e = _mm256_cvtpd_ps(exp_f32_core_eval!(
                        x,
                        _mm256_set1_pd,
                        _mm256_add_pd,
                        _mm256_sub_pd,
                        _mm256_mul_pd,
                        lookup_scale_f32
                    ));
                    let silu = _mm_div_ps(g4, _mm_add_ps(vone_f32, e));
                    let out = if PRODUCT {
                        _mm_mul_ps(silu, _mm_loadu_ps(up.as_ptr().add(i)))
                    } else {
                        silu
                    };
                    _mm_storeu_ps(dst_ptr, out);
                } else {
                    silu_tail::<PRODUCT>(gate, up, dst, i..i + 4);
                }
            }
            i += 4;
        }
        silu_tail::<PRODUCT>(gate, up, dst, i..n);
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn gelu_mul_into(gate: &[f32], up: &[f32], dst: &mut [f32]) {
        let n = gate.len().min(up.len()).min(dst.len());
        let vhalf = _mm256_set1_ps(0.5);
        let vone = _mm256_set1_ps(1.0);
        let vc044 = _mm256_set1_ps(0.044_715);
        let vsqrt = _mm256_set1_ps(SQRT_2_OVER_PI);
        let vlo = _mm256_set1_ps(-4.97);
        let vhi = _mm256_set1_ps(4.97);
        let vn0 = _mm256_set1_ps(135_135.0);
        let vn1 = _mm256_set1_ps(17_325.0);
        let vn2 = _mm256_set1_ps(378.0);
        let vd1 = _mm256_set1_ps(62_370.0);
        let vd2 = _mm256_set1_ps(3_150.0);
        let vd3 = _mm256_set1_ps(28.0);

        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` across `gate`, `up`, `dst`.
            unsafe {
                let x = _mm256_loadu_ps(gate.as_ptr().add(i));
                let u = _mm256_loadu_ps(up.as_ptr().add(i));
                let x3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(vc044, x), x), x);
                let arg = _mm256_mul_ps(vsqrt, _mm256_add_ps(x, x3));
                // Keep `arg` as second operand so NaN propagates identically to `f32::clamp`.
                let c = _mm256_min_ps(vhi, _mm256_max_ps(vlo, arg));
                let x2 = _mm256_mul_ps(c, c);
                let num = _mm256_mul_ps(
                    c,
                    _mm256_add_ps(
                        vn0,
                        _mm256_mul_ps(
                            x2,
                            _mm256_add_ps(vn1, _mm256_mul_ps(x2, _mm256_add_ps(vn2, x2))),
                        ),
                    ),
                );
                let den = _mm256_add_ps(
                    vn0,
                    _mm256_mul_ps(
                        x2,
                        _mm256_add_ps(
                            vd1,
                            _mm256_mul_ps(x2, _mm256_add_ps(vd2, _mm256_mul_ps(x2, vd3))),
                        ),
                    ),
                );
                let tanh = _mm256_div_ps(num, den);
                let gelu = _mm256_mul_ps(_mm256_mul_ps(vhalf, x), _mm256_add_ps(vone, tanh));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_mul_ps(gelu, u));
            }
            i += 8;
        }
        for k in i..n {
            dst[k] = gelu_scalar(gate[k]) * up[k];
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn gelu_mul_inplace(gate_dst: &mut [f32], up: &[f32]) {
        let n = gate_dst.len().min(up.len());
        let vhalf = _mm256_set1_ps(0.5);
        let vone = _mm256_set1_ps(1.0);
        let vc044 = _mm256_set1_ps(0.044_715);
        let vsqrt = _mm256_set1_ps(SQRT_2_OVER_PI);
        let vlo = _mm256_set1_ps(-4.97);
        let vhi = _mm256_set1_ps(4.97);
        let vn0 = _mm256_set1_ps(135_135.0);
        let vn1 = _mm256_set1_ps(17_325.0);
        let vn2 = _mm256_set1_ps(378.0);
        let vd1 = _mm256_set1_ps(62_370.0);
        let vd2 = _mm256_set1_ps(3_150.0);
        let vd3 = _mm256_set1_ps(28.0);

        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let x = _mm256_loadu_ps(gate_dst.as_ptr().add(i));
                let u = _mm256_loadu_ps(up.as_ptr().add(i));
                let x3 = _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(vc044, x), x), x);
                let arg = _mm256_mul_ps(vsqrt, _mm256_add_ps(x, x3));
                let c = _mm256_min_ps(vhi, _mm256_max_ps(vlo, arg));
                let x2 = _mm256_mul_ps(c, c);
                let num = _mm256_mul_ps(
                    c,
                    _mm256_add_ps(
                        vn0,
                        _mm256_mul_ps(
                            x2,
                            _mm256_add_ps(vn1, _mm256_mul_ps(x2, _mm256_add_ps(vn2, x2))),
                        ),
                    ),
                );
                let den = _mm256_add_ps(
                    vn0,
                    _mm256_mul_ps(
                        x2,
                        _mm256_add_ps(
                            vd1,
                            _mm256_mul_ps(x2, _mm256_add_ps(vd2, _mm256_mul_ps(x2, vd3))),
                        ),
                    ),
                );
                let tanh = _mm256_div_ps(num, den);
                let gelu = _mm256_mul_ps(_mm256_mul_ps(vhalf, x), _mm256_add_ps(vone, tanh));
                _mm256_storeu_ps(gate_dst.as_mut_ptr().add(i), _mm256_mul_ps(gelu, u));
            }
            i += 8;
        }
        for k in i..n {
            gate_dst[k] = gelu_scalar(gate_dst[k]) * up[k];
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn amax_and_sum_sq_f64(x: &[f32]) -> (f32, f64) {
        let n = x.len();
        let xp = x.as_ptr();
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff_u32 as i32));
        let mut vmax = _mm256_setzero_ps();
        let mut sum0 = _mm256_setzero_pd();
        let mut sum1 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let v = _mm256_loadu_ps(xp.add(i));
                let av = _mm256_and_ps(v, abs_mask);
                // Put `vmax` as second operand so NaN in `av` preserves `vmax` (matching `f32::max`).
                vmax = _mm256_max_ps(av, vmax);
                let d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
                let d1 = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
                sum0 = _mm256_add_pd(sum0, _mm256_mul_pd(d0, d0));
                sum1 = _mm256_add_pd(sum1, _mm256_mul_pd(d1, d1));
            }
            i += 8;
        }
        let mut max_arr = [0.0f32; 8];
        let mut sum_arr = [0.0f64; 8];
        // SAFETY: fixed-size stack arrays.
        unsafe {
            _mm256_storeu_ps(max_arr.as_mut_ptr(), vmax);
            _mm256_storeu_pd(sum_arr.as_mut_ptr(), sum0);
            _mm256_storeu_pd(sum_arr.as_mut_ptr().add(4), sum1);
        }
        let mut amax = 0.0f32;
        for &m in &max_arr {
            amax = amax.max(m);
        }
        for k in 0..(n - i) {
            let v = x[i + k];
            amax = amax.max(v.abs());
            let vd = f64::from(v);
            sum_arr[k] += vd * vd;
        }
        (amax, reduce8_f64(sum_arr))
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn quantize_a16_tiles_into(x: &[f32], inv_dyn: f32, dst: &mut [u8]) {
        let tiles = x.len().div_ceil(64);
        assert!(tiles.checked_mul(128).is_some_and(|need| dst.len() >= need));
        let vinv = _mm256_set1_ps(inv_dyn);
        let sign_bit = _mm256_set1_ps(-0.0);
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff_u32 as i32));
        let vhalf = _mm256_set1_ps(0.5);
        let vone = _mm256_set1_ps(1.0);
        let vlo = _mm256_set1_ps(A16_MIN_F32);
        let vhi = _mm256_set1_ps(A16_MAX_F32);
        let v128 = _mm256_set1_epi32(128);

        for t in 0..tiles {
            let base = t * 128;
            let x0 = t * 64;
            let lim = 64usize.min(x.len() - x0);
            let mut c = 0usize;
            while c + 8 <= lim {
                // SAFETY: `x0 + c + 8 <= x.len()` and `base + 64 + c + 8 <= dst.len()`.
                unsafe {
                    let v = _mm256_mul_ps(_mm256_loadu_ps(x.as_ptr().add(x0 + c)), vinv);
                    let ax = _mm256_and_ps(v, abs_mask);
                    let tr = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(ax);
                    let frac = _mm256_sub_ps(ax, tr);
                    let ge_half = _mm256_cmp_ps::<_CMP_GE_OQ>(frac, vhalf);
                    let r_abs = _mm256_add_ps(tr, _mm256_and_ps(ge_half, vone));
                    let r = _mm256_or_ps(r_abs, _mm256_and_ps(v, sign_bit));
                    let cl = _mm256_min_ps(vhi, _mm256_max_ps(vlo, r));
                    // Replace NaN with 0.0 to match Rust saturating `f32 as i32` on NaN.
                    let not_nan = _mm256_cmp_ps::<_CMP_ORD_Q>(cl, cl);
                    let safe = _mm256_and_ps(not_nan, cl);
                    let q = _mm256_cvttps_epi32(safe);
                    let hi32 = _mm256_srai_epi32::<8>(_mm256_add_epi32(q, v128));
                    let lo32 = _mm256_sub_epi32(q, _mm256_slli_epi32::<8>(hi32));

                    let hi_lo = _mm256_castsi256_si128(hi32);
                    let hi_hi = _mm256_extracti128_si256::<1>(hi32);
                    let hi16 = _mm_packs_epi32(hi_lo, hi_hi);
                    let hi8 = _mm_packs_epi16(hi16, hi16);

                    let lo_lo = _mm256_castsi256_si128(lo32);
                    let lo_hi = _mm256_extracti128_si256::<1>(lo32);
                    let lo16 = _mm_packs_epi32(lo_lo, lo_hi);
                    let lo8 = _mm_packs_epi16(lo16, lo16);

                    let hi_u64 = _mm_cvtsi128_si64(hi8) as u64;
                    let lo_u64 = _mm_cvtsi128_si64(lo8) as u64;
                    std::ptr::copy_nonoverlapping(
                        hi_u64.to_ne_bytes().as_ptr(),
                        dst.as_mut_ptr().add(base + c),
                        8,
                    );
                    std::ptr::copy_nonoverlapping(
                        lo_u64.to_ne_bytes().as_ptr(),
                        dst.as_mut_ptr().add(base + 64 + c),
                        8,
                    );
                }
                c += 8;
            }
            for k in c..lim {
                let q = round_half_away_f32_scalar(x[x0 + k] * inv_dyn)
                    .clamp(A16_MIN_F32, A16_MAX_F32) as i32;
                let (hi, lo) = encode_a16_lane(q);
                dst[base + k] = hi;
                dst[base + 64 + k] = lo;
            }
            if lim < 64 {
                dst[base + lim..base + 64].fill(0);
                dst[base + 64 + lim..base + 128].fill(0);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn dequant_o16_tile_into(
        hi: &[u8],
        lo: &[u8],
        scales: &[f32],
        fallback: f32,
        per_ch: bool,
        inv_ratio: f32,
        dst: &mut [f32],
    ) {
        let lim = dst.len();
        assert!(hi.len() >= lim && lo.len() >= lim && (!per_ch || scales.len() >= lim));
        let vinv = _mm256_set1_ps(inv_ratio);
        let vfb = _mm256_set1_ps(fallback);
        let mut c = 0usize;
        while c + 8 <= lim {
            // SAFETY: `c + 8 <= lim` for all slices.
            unsafe {
                let hi_bytes = _mm_loadl_epi64(hi.as_ptr().add(c).cast::<__m128i>());
                let lo_bytes = _mm_loadl_epi64(lo.as_ptr().add(c).cast::<__m128i>());
                let hi32 = _mm256_cvtepi8_epi32(hi_bytes);
                let lo32 = _mm256_cvtepi8_epi32(lo_bytes);
                let v32 = _mm256_add_epi32(_mm256_slli_epi32::<8>(hi32), lo32);
                let vf = _mm256_cvtepi32_ps(v32);
                let sc = if per_ch {
                    _mm256_mul_ps(_mm256_loadu_ps(scales.as_ptr().add(c)), vinv)
                } else {
                    vfb
                };
                _mm256_storeu_ps(dst.as_mut_ptr().add(c), _mm256_mul_ps(vf, sc));
            }
            c += 8;
        }
        for k in c..lim {
            let v = decode_a16_lane(hi[k], lo[k]);
            let sc = if per_ch {
                scales[k] * inv_ratio
            } else {
                fallback
            };
            dst[k] = (v as f32) * sc;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn amax_f32(x: &[f32]) -> f32 {
        let n = x.len();
        let xp = x.as_ptr();
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff_u32 as i32));
        let mut vmax = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let v = _mm256_loadu_ps(xp.add(i));
                let av = _mm256_and_ps(v, abs_mask);
                // Put `vmax` second so NaN in `av` preserves `vmax` (matching `f32::max`).
                vmax = _mm256_max_ps(av, vmax);
            }
            i += 8;
        }
        let mut max_arr = [0.0f32; 8];
        // SAFETY: fixed-size stack array.
        unsafe {
            _mm256_storeu_ps(max_arr.as_mut_ptr(), vmax);
        }
        let mut amax = 0.0f32;
        for &m in &max_arr {
            amax = amax.max(m);
        }
        for &v in &x[i..] {
            amax = amax.max(v.abs());
        }
        amax
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn quantize_a8_into(x: &[f32], inv_dyn: f32, dst: &mut [u8]) {
        let n = x.len();
        assert!(dst.len() >= n);
        let vinv = _mm256_set1_ps(inv_dyn);
        let sign_bit = _mm256_set1_ps(-0.0);
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff_u32 as i32));
        let vhalf = _mm256_set1_ps(0.5);
        let vone = _mm256_set1_ps(1.0);
        let vlo = _mm256_set1_ps(-128.0);
        let vhi = _mm256_set1_ps(127.0);
        let mut c = 0usize;
        while c + 8 <= n {
            // SAFETY: `c + 8 <= n <= dst.len()`.
            unsafe {
                let v = _mm256_mul_ps(_mm256_loadu_ps(x.as_ptr().add(c)), vinv);
                let ax = _mm256_and_ps(v, abs_mask);
                let tr = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(ax);
                let frac = _mm256_sub_ps(ax, tr);
                let ge_half = _mm256_cmp_ps::<_CMP_GE_OQ>(frac, vhalf);
                let r_abs = _mm256_add_ps(tr, _mm256_and_ps(ge_half, vone));
                let r = _mm256_or_ps(r_abs, _mm256_and_ps(v, sign_bit));
                let cl = _mm256_min_ps(vhi, _mm256_max_ps(vlo, r));
                let not_nan = _mm256_cmp_ps::<_CMP_ORD_Q>(cl, cl);
                let safe = _mm256_and_ps(not_nan, cl);
                let q = _mm256_cvttps_epi32(safe);
                let q_lo = _mm256_castsi256_si128(q);
                let q_hi = _mm256_extracti128_si256::<1>(q);
                let q16 = _mm_packs_epi32(q_lo, q_hi);
                let q8 = _mm_packs_epi16(q16, q16);
                let q_u64 = _mm_cvtsi128_si64(q8) as u64;
                std::ptr::copy_nonoverlapping(
                    q_u64.to_ne_bytes().as_ptr(),
                    dst.as_mut_ptr().add(c),
                    8,
                );
            }
            c += 8;
        }
        for k in c..n {
            let q = round_half_away_f32_scalar(x[k] * inv_dyn).clamp(-128.0, 127.0) as i8;
            dst[k] = q as u8;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn dequant_o8_into(
        raw: &[u8],
        scales: &[f32],
        fallback: f32,
        per_ch: bool,
        inv_ratio: f32,
        dst: &mut [f32],
    ) {
        let lim = dst.len();
        assert!(raw.len() >= lim && (!per_ch || scales.len() >= lim));
        let vinv = _mm256_set1_ps(inv_ratio);
        let vfb = _mm256_set1_ps(fallback);
        let mut c = 0usize;
        while c + 8 <= lim {
            // SAFETY: `c + 8 <= lim`.
            unsafe {
                let b = _mm_loadl_epi64(raw.as_ptr().add(c).cast::<__m128i>());
                let vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
                let sc = if per_ch {
                    _mm256_mul_ps(_mm256_loadu_ps(scales.as_ptr().add(c)), vinv)
                } else {
                    vfb
                };
                _mm256_storeu_ps(dst.as_mut_ptr().add(c), _mm256_mul_ps(vf, sc));
            }
            c += 8;
        }
        for k in c..lim {
            let sc = if per_ch {
                scales[k] * inv_ratio
            } else {
                fallback
            };
            dst[k] = f32::from(raw[k] as i8) * sc;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn fwht_block_inplace(blk: &mut [f32]) {
        let b = blk.len();
        debug_assert!(b >= 2 && b.is_power_of_two());
        if b < 8 {
            scalar::fwht_block_inplace(blk);
            return;
        }
        let scale = 1.0f32 / (b as f32).sqrt();
        let vscale = _mm256_set1_ps(scale);
        let ptr = blk.as_mut_ptr();
        let mut i = 0usize;
        while i < b {
            // SAFETY: `b` is a power of two >= 8 and `i + 8 <= b`.
            unsafe {
                let mut v = _mm256_loadu_ps(ptr.add(i));
                let sw1 = _mm256_permute_ps::<0xB1>(v);
                v = _mm256_blend_ps::<0xAA>(_mm256_add_ps(v, sw1), _mm256_sub_ps(sw1, v));
                let sw2 = _mm256_permute_ps::<0x4E>(v);
                v = _mm256_blend_ps::<0xCC>(_mm256_add_ps(v, sw2), _mm256_sub_ps(sw2, v));
                let sw4 = _mm256_permute2f128_ps::<0x01>(v, v);
                v = _mm256_blend_ps::<0xF0>(_mm256_add_ps(v, sw4), _mm256_sub_ps(sw4, v));
                if b == 8 {
                    v = _mm256_mul_ps(v, vscale);
                }
                _mm256_storeu_ps(ptr.add(i), v);
            }
            i += 8;
        }
        let mut h = 8usize;
        while h < b {
            let last = (h << 1) == b;
            let mut base = 0usize;
            while base < b {
                let mut j = 0usize;
                while j < h {
                    // SAFETY: `h` and `b` are powers of two >= 8, `base + h + j + 8 <= b`.
                    unsafe {
                        let u = _mm256_loadu_ps(ptr.add(base + j));
                        let w = _mm256_loadu_ps(ptr.add(base + h + j));
                        let mut sum = _mm256_add_ps(u, w);
                        let mut dif = _mm256_sub_ps(u, w);
                        if last {
                            sum = _mm256_mul_ps(sum, vscale);
                            dif = _mm256_mul_ps(dif, vscale);
                        }
                        _mm256_storeu_ps(ptr.add(base + j), sum);
                        _mm256_storeu_ps(ptr.add(base + h + j), dif);
                    }
                    j += 8;
                }
                base += h << 1;
            }
            h <<= 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn mul_inplace(x: &mut [f32], s: &[f32]) {
        let n = x.len().min(s.len());
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let vx = _mm256_loadu_ps(x.as_ptr().add(i));
                let vs = _mm256_loadu_ps(s.as_ptr().add(i));
                _mm256_storeu_ps(x.as_mut_ptr().add(i), _mm256_mul_ps(vx, vs));
            }
            i += 8;
        }
        for k in i..n {
            x[k] *= s[k];
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn argmax_o16_into(
        raw: &[u8],
        n: usize,
        out_scales: &[f32],
        inv_ratio: f32,
    ) -> (usize, f32) {
        let per_ch = out_scales.len() >= n;
        let fallback = out_scales.first().copied().unwrap_or(1.0) * inv_ratio;
        let vinv = _mm256_set1_ps(inv_ratio);
        let vfb = _mm256_set1_ps(fallback);
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        let mut vbest = _mm256_set1_ps(f32::NEG_INFINITY);
        let tiles = n.div_ceil(64);
        assert!(tiles.checked_mul(128).is_some_and(|need| raw.len() >= need));

        for t in 0..tiles {
            let base = t * 128;
            let o0 = t * 64;
            let lim = 64usize.min(n - o0);
            let mut c = 0usize;
            while c + 8 <= lim {
                // SAFETY: `base + 64 + c + 8 <= raw.len()` and `o0 + c + 8 <= n`.
                unsafe {
                    let hi_bytes = _mm_loadl_epi64(raw.as_ptr().add(base + c).cast::<__m128i>());
                    let lo_bytes =
                        _mm_loadl_epi64(raw.as_ptr().add(base + 64 + c).cast::<__m128i>());
                    let hi32 = _mm256_cvtepi8_epi32(hi_bytes);
                    let lo32 = _mm256_cvtepi8_epi32(lo_bytes);
                    let v32 = _mm256_add_epi32(_mm256_slli_epi32::<8>(hi32), lo32);
                    let vf = _mm256_cvtepi32_ps(v32);
                    let sc = if per_ch {
                        _mm256_mul_ps(_mm256_loadu_ps(out_scales.as_ptr().add(o0 + c)), vinv)
                    } else {
                        vfb
                    };
                    let val = _mm256_mul_ps(vf, sc);
                    let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(val, vbest);
                    if _mm256_movemask_ps(gt) != 0 {
                        let mut vals = [0.0f32; 8];
                        _mm256_storeu_ps(vals.as_mut_ptr(), val);
                        for (lane, &v) in vals.iter().enumerate() {
                            if v > best_v {
                                best_v = v;
                                best_i = o0 + c + lane;
                            }
                        }
                        vbest = _mm256_set1_ps(best_v);
                    }
                }
                c += 8;
            }
            for k in c..lim {
                let q = decode_a16_lane(raw[base + k], raw[base + 64 + k]);
                let sc = if per_ch {
                    out_scales[o0 + k] * inv_ratio
                } else {
                    fallback
                };
                let v = (q as f32) * sc;
                if v > best_v {
                    best_v = v;
                    best_i = o0 + k;
                    vbest = _mm256_set1_ps(best_v);
                }
            }
        }
        (best_i, best_v)
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn argmax_o8_into(
        raw: &[u8],
        n: usize,
        out_scales: &[f32],
        inv_ratio: f32,
    ) -> (usize, f32) {
        let len = n.min(raw.len());
        let per_ch = out_scales.len() >= len;
        let fallback = out_scales.first().copied().unwrap_or(1.0) * inv_ratio;
        let vinv = _mm256_set1_ps(inv_ratio);
        let vfb = _mm256_set1_ps(fallback);
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        let mut vbest = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut i = 0usize;
        while i + 8 <= len {
            // SAFETY: `i + 8 <= len <= raw.len()`, and `out_scales.len() >= len` when `per_ch`.
            unsafe {
                let b8 = _mm_loadl_epi64(raw.as_ptr().add(i).cast::<__m128i>());
                let vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
                let sc = if per_ch {
                    _mm256_mul_ps(_mm256_loadu_ps(out_scales.as_ptr().add(i)), vinv)
                } else {
                    vfb
                };
                let val = _mm256_mul_ps(vf, sc);
                let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(val, vbest);
                if _mm256_movemask_ps(gt) != 0 {
                    let mut vals = [0.0f32; 8];
                    _mm256_storeu_ps(vals.as_mut_ptr(), val);
                    for (lane, &v) in vals.iter().enumerate() {
                        if v > best_v {
                            best_v = v;
                            best_i = i + lane;
                        }
                    }
                    vbest = _mm256_set1_ps(best_v);
                }
            }
            i += 8;
        }
        for k in i..len {
            let sc = if per_ch {
                out_scales[k] * inv_ratio
            } else {
                fallback
            };
            let v = f32::from(raw[k] as i8) * sc;
            if v > best_v {
                best_v = v;
                best_i = k;
            }
        }
        (best_i, best_v)
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn decode_q8_row_scaled(src: &[u8], scale: f32, dst: &mut [f32]) {
        let n = src.len().min(dst.len());
        let vs = _mm256_set1_ps(scale);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let b = _mm_loadl_epi64(src.as_ptr().add(i).cast::<__m128i>());
                let f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
                _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_mul_ps(f, vs));
            }
            i += 8;
        }
        for k in i..n {
            dst[k] = f32::from(src[k] as i8) * scale;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn gdn_decay_read_row(
        row: &mut [f32],
        decay: f32,
        ki: f32,
        kv_mem: &mut [f32],
    ) {
        let n = row.len().min(kv_mem.len());
        let vd = _mm256_set1_ps(decay);
        let vk = _mm256_set1_ps(ki);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let r = _mm256_loadu_ps(row.as_ptr().add(i));
                let s = _mm256_mul_ps(r, vd);
                _mm256_storeu_ps(row.as_mut_ptr().add(i), s);
                let m = _mm256_loadu_ps(kv_mem.as_ptr().add(i));
                _mm256_storeu_ps(
                    kv_mem.as_mut_ptr().add(i),
                    _mm256_add_ps(m, _mm256_mul_ps(s, vk)),
                );
            }
            i += 8;
        }
        for k in i..n {
            let s = row[k] * decay;
            row[k] = s;
            kv_mem[k] += s * ki;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn gdn_delta_read_row(
        row: &mut [f32],
        ki: f32,
        qi: f32,
        kv_mem: &[f32],
        y_head: &mut [f32],
    ) {
        let n = row.len().min(kv_mem.len()).min(y_head.len());
        let vk = _mm256_set1_ps(ki);
        let vq = _mm256_set1_ps(qi);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let r = _mm256_loadu_ps(row.as_ptr().add(i));
                let m = _mm256_loadu_ps(kv_mem.as_ptr().add(i));
                let s = _mm256_add_ps(r, _mm256_mul_ps(vk, m));
                _mm256_storeu_ps(row.as_mut_ptr().add(i), s);
                let y = _mm256_loadu_ps(y_head.as_ptr().add(i));
                _mm256_storeu_ps(
                    y_head.as_mut_ptr().add(i),
                    _mm256_add_ps(y, _mm256_mul_ps(s, vq)),
                );
            }
            i += 8;
        }
        for k in i..n {
            let s = row[k] + ki * kv_mem[k];
            row[k] = s;
            y_head[k] += s * qi;
        }
    }
}

// ============================================================================
// x86_64 AVX-512 Backend (512-bit ZMM, non-FMA, 0-ULP bit-exact to scalar)
// ============================================================================

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx512 {
    use super::*;
    use std::arch::x86_64::*;

    /// # Safety
    /// The CPU must support AVX2 and AVX-512F/DQ/BW/VL.
    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn axpy_pv_accumulate(
        weights: &[f32],
        v_rows: &[f32],
        head_dim: usize,
        acc: &mut [f32],
    ) {
        pv_accumulate_body(weights, v_rows, head_dim, acc);
    }

    /// See [`super::dot4x4_f32`]. Each of the 16 accumulators is built exactly like
    /// [`dot4_f32`]'s (multiply, then add, per 16-lane chunk from zero), and the reduction adds the
    /// same lane pairs in the same order as `reduce16_f32`: lane `i` + lane `i + 8`, then `j` +
    /// `j + 4`, then `(t0 + t2) + (t1 + t3)`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and AVX-512F/DQ/BW/VL.
    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn dot4x4_f32(
        qs: [&[f32]; 4],
        k0: &[f32],
        k1: &[f32],
        k2: &[f32],
        k3: &[f32],
    ) -> [[f32; 4]; 4] {
        let n = k0.len();
        if !n.is_multiple_of(16)
            || qs.iter().any(|q| q.len() != n)
            || k1.len() != n
            || k2.len() != n
            || k3.len() != n
        {
            // SAFETY: caller already guarantees AVX2 + AVX-512F/DQ/BW/VL are enabled.
            return qs.map(|q| unsafe { dot4_f32(q, k0, k1, k2, k3) });
        }
        let kp = [k0.as_ptr(), k1.as_ptr(), k2.as_ptr(), k3.as_ptr()];
        let qp = qs.map(<[f32]>::as_ptr);
        // acc[r * 4 + j] is the dot of query r with key j.
        let mut acc = [_mm512_setzero_ps(); 16];
        let mut i = 0usize;
        while i < n {
            // SAFETY: `i + 16 <= n` for all eight slices.
            unsafe {
                let vk = kp.map(|p| _mm512_loadu_ps(p.add(i)));
                for r in 0..4 {
                    let vq = _mm512_loadu_ps(qp[r].add(i));
                    for j in 0..4 {
                        acc[r * 4 + j] = _mm512_add_ps(acc[r * 4 + j], _mm512_mul_ps(vq, vk[j]));
                    }
                }
            }
            i += 16;
        }
        // s: lanes 0..8 of dot d hold a[i] + a[i + 8]; two dots per register.
        let mut s = [_mm512_setzero_ps(); 8];
        for (p, sp) in s.iter_mut().enumerate() {
            let (a, b) = (acc[2 * p], acc[2 * p + 1]);
            let lo = _mm512_shuffle_f32x4::<0b01_00_01_00>(a, b);
            let hi = _mm512_shuffle_f32x4::<0b11_10_11_10>(a, b);
            *sp = _mm512_add_ps(lo, hi);
        }
        // t: lanes 0..4 of each 128-bit block hold s[j] + s[j + 4]; four dots per register.
        let mut t = [_mm512_setzero_ps(); 4];
        for (p, tp) in t.iter_mut().enumerate() {
            let (a, b) = (s[2 * p], s[2 * p + 1]);
            let lo = _mm512_shuffle_f32x4::<0b10_00_10_00>(a, b);
            let hi = _mm512_shuffle_f32x4::<0b11_01_11_01>(a, b);
            *tp = _mm512_add_ps(lo, hi);
        }
        let mut out = [[0.0f32; 4]; 4];
        for (p, &tp) in t.iter().enumerate() {
            // Lane 0 of each block: (t0 + t2) + (t1 + t3).
            let u = _mm512_add_ps(tp, _mm512_permute_ps::<0b01_00_11_10>(tp));
            let v = _mm512_add_ps(u, _mm512_permute_ps::<0b10_11_00_01>(u));
            let mut lanes = [0.0f32; 16];
            // SAFETY: `lanes` holds 16 `f32` elements.
            unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), v) };
            // Register p holds dots 4p..4p + 4 in blocks 0..4.
            for blk in 0..4 {
                let d = 4 * p + blk;
                out[d / 4][d % 4] = lanes[blk * 4];
            }
        }
        out
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let va = _mm512_loadu_ps(ap.add(i));
                let vb = _mm512_loadu_ps(bp.add(i));
                acc = _mm512_add_ps(acc, _mm512_mul_ps(va, vb));
            }
            i += 16;
        }
        let mut arr = [0.0f32; 16];
        // SAFETY: `arr` has 16 `f32` elements.
        unsafe {
            _mm512_storeu_ps(arr.as_mut_ptr(), acc);
        }
        for k in 0..(n - i) {
            arr[k] += a[i + k] * b[i + k];
        }
        reduce16_f32(arr)
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn dot4_f32(
        q: &[f32],
        k0: &[f32],
        k1: &[f32],
        k2: &[f32],
        k3: &[f32],
    ) -> [f32; 4] {
        let n = q.len();
        if k0.len() != n || k1.len() != n || k2.len() != n || k3.len() != n {
            // SAFETY: caller already guarantees AVX2 + AVX-512F/DQ/BW/VL are enabled.
            return unsafe {
                [
                    dot_f32(q, k0),
                    dot_f32(q, k1),
                    dot_f32(q, k2),
                    dot_f32(q, k3),
                ]
            };
        }
        let qp = q.as_ptr();
        let p0 = k0.as_ptr();
        let p1 = k1.as_ptr();
        let p2 = k2.as_ptr();
        let p3 = k3.as_ptr();
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` across all five slices.
            unsafe {
                let vq = _mm512_loadu_ps(qp.add(i));
                a0 = _mm512_add_ps(a0, _mm512_mul_ps(vq, _mm512_loadu_ps(p0.add(i))));
                a1 = _mm512_add_ps(a1, _mm512_mul_ps(vq, _mm512_loadu_ps(p1.add(i))));
                a2 = _mm512_add_ps(a2, _mm512_mul_ps(vq, _mm512_loadu_ps(p2.add(i))));
                a3 = _mm512_add_ps(a3, _mm512_mul_ps(vq, _mm512_loadu_ps(p3.add(i))));
            }
            i += 16;
        }
        let mut b0 = [0.0f32; 16];
        let mut b1 = [0.0f32; 16];
        let mut b2 = [0.0f32; 16];
        let mut b3 = [0.0f32; 16];
        // SAFETY: each array has 16 `f32` elements.
        unsafe {
            _mm512_storeu_ps(b0.as_mut_ptr(), a0);
            _mm512_storeu_ps(b1.as_mut_ptr(), a1);
            _mm512_storeu_ps(b2.as_mut_ptr(), a2);
            _mm512_storeu_ps(b3.as_mut_ptr(), a3);
        }
        for rem in 0..(n - i) {
            let qv = q[i + rem];
            b0[rem] += qv * k0[i + rem];
            b1[rem] += qv * k1[i + rem];
            b2[rem] += qv * k2[i + rem];
            b3[rem] += qv * k3[i + rem];
        }
        [
            reduce16_f32(b0),
            reduce16_f32(b1),
            reduce16_f32(b2),
            reduce16_f32(b3),
        ]
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn sum_sq_f32(x: &[f32]) -> f32 {
        let n = x.len();
        let xp = x.as_ptr();
        let mut acc = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let v = _mm512_loadu_ps(xp.add(i));
                acc = _mm512_add_ps(acc, _mm512_mul_ps(v, v));
            }
            i += 16;
        }
        let mut arr = [0.0f32; 16];
        // SAFETY: `arr` has 16 `f32` elements.
        unsafe {
            _mm512_storeu_ps(arr.as_mut_ptr(), acc);
        }
        for k in 0..(n - i) {
            let v = x[i + k];
            arr[k] += v * v;
        }
        reduce16_f32(arr)
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn rms_scale_into(x: &[f32], gamma: &[f32], inv: f32, dst: &mut [f32]) {
        let n = x.len().min(gamma.len()).min(dst.len());
        let vinv = _mm512_set1_ps(inv);
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let vx = _mm512_loadu_ps(x.as_ptr().add(i));
                let vg = _mm512_loadu_ps(gamma.as_ptr().add(i));
                let out = _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vg);
                _mm512_storeu_ps(dst.as_mut_ptr().add(i), out);
            }
            i += 16;
        }
        for k in i..n {
            dst[k] = (x[k] * inv) * gamma[k];
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn rms_scale_add_into(x: &[f32], gamma: &[f32], inv: f32, acc: &mut [f32]) {
        let n = x.len().min(gamma.len()).min(acc.len());
        let vinv = _mm512_set1_ps(inv);
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let vx = _mm512_loadu_ps(x.as_ptr().add(i));
                let vg = _mm512_loadu_ps(gamma.as_ptr().add(i));
                let va = _mm512_loadu_ps(acc.as_ptr().add(i));
                let out = _mm512_add_ps(va, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vg));
                _mm512_storeu_ps(acc.as_mut_ptr().add(i), out);
            }
            i += 16;
        }
        for k in i..n {
            acc[k] += (x[k] * inv) * gamma[k];
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn rms_scale_inplace(x: &mut [f32], gamma: &[f32], inv: f32) {
        let n = x.len().min(gamma.len());
        let vinv = _mm512_set1_ps(inv);
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let vx = _mm512_loadu_ps(x.as_ptr().add(i));
                let vg = _mm512_loadu_ps(gamma.as_ptr().add(i));
                let out = _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vg);
                _mm512_storeu_ps(x.as_mut_ptr().add(i), out);
            }
            i += 16;
        }
        for k in i..n {
            x[k] = (x[k] * inv) * gamma[k];
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn scale_inplace(x: &mut [f32], scale: f32) {
        let n = x.len();
        let vs = _mm512_set1_ps(scale);
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let vx = _mm512_loadu_ps(x.as_ptr().add(i));
                _mm512_storeu_ps(x.as_mut_ptr().add(i), _mm512_mul_ps(vx, vs));
            }
            i += 16;
        }
        for v in &mut x[i..n] {
            *v *= scale;
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn add_inplace(dst: &mut [f32], src: &[f32]) {
        let n = dst.len().min(src.len());
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let vd = _mm512_loadu_ps(dst.as_ptr().add(i));
                let vs = _mm512_loadu_ps(src.as_ptr().add(i));
                _mm512_storeu_ps(dst.as_mut_ptr().add(i), _mm512_add_ps(vd, vs));
            }
            i += 16;
        }
        for k in i..n {
            dst[k] += src[k];
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn rope_apply_head(
        head: &mut [f32],
        pair_stride: usize,
        rot_pairs: usize,
        cos: &[f32],
        sin: &[f32],
    ) {
        let (lo, hi) = head.split_at_mut(pair_stride);
        assert!(lo.len() >= rot_pairs && hi.len() >= rot_pairs);
        assert!(cos.len() >= rot_pairs && sin.len() >= rot_pairs);
        let mut d = 0usize;
        while d + 16 <= rot_pairs {
            // SAFETY: `d + 16 <= rot_pairs`.
            unsafe {
                let a = _mm512_loadu_ps(lo.as_ptr().add(d));
                let b = _mm512_loadu_ps(hi.as_ptr().add(d));
                let c = _mm512_loadu_ps(cos.as_ptr().add(d));
                let s = _mm512_loadu_ps(sin.as_ptr().add(d));
                let nlo = _mm512_sub_ps(_mm512_mul_ps(a, c), _mm512_mul_ps(b, s));
                let nhi = _mm512_add_ps(_mm512_mul_ps(b, c), _mm512_mul_ps(a, s));
                _mm512_storeu_ps(lo.as_mut_ptr().add(d), nlo);
                _mm512_storeu_ps(hi.as_mut_ptr().add(d), nhi);
            }
            d += 16;
        }
        for k in d..rot_pairs {
            let a = lo[k];
            let b = hi[k];
            let c = cos[k];
            let s = sin[k];
            lo[k] = a * c - b * s;
            hi[k] = b * c + a * s;
        }
    }

    #[inline]
    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    unsafe fn lookup_scale_f64(kf: __m512d) -> (__m512d, __m512d, __m512d) {
        let vmask63 = _mm256_set1_epi32(63);
        let v1023 = _mm512_set1_epi64(1023);
        let k_i32 = _mm512_cvttpd_epi32(kf);
        let idx_i32 = _mm256_and_si256(k_i32, vmask63);
        let exp2_i32 = _mm256_srai_epi32::<6>(k_i32);
        let exp2_i64 = _mm512_cvtepi32_epi64(exp2_i32);
        let sc = _mm512_castsi512_pd(_mm512_slli_epi64::<52>(_mm512_add_epi64(exp2_i64, v1023)));
        // SAFETY: `idx_i32` is masked to `0..64`, matching `EXP2_TAB`/`EXP2_TAB_LO` length 64.
        let (th, tl) = unsafe {
            (
                _mm512_castsi512_pd(_mm512_i32gather_epi64::<8>(
                    idx_i32,
                    EXP2_TAB.as_ptr().cast::<i64>(),
                )),
                _mm512_castsi512_pd(_mm512_i32gather_epi64::<8>(
                    idx_i32,
                    EXP2_TAB_LO.as_ptr().cast::<i64>(),
                )),
            )
        };
        (th, tl, sc)
    }

    #[inline]
    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    unsafe fn lookup_scale_f32(kf: __m512d) -> (__m512d, __m512d) {
        let vmask63 = _mm256_set1_epi32(63);
        let v1023 = _mm512_set1_epi64(1023);
        let k_i32 = _mm512_cvttpd_epi32(kf);
        let idx_i32 = _mm256_and_si256(k_i32, vmask63);
        let exp2_i32 = _mm256_srai_epi32::<6>(k_i32);
        let exp2_i64 = _mm512_cvtepi32_epi64(exp2_i32);
        let sc = _mm512_castsi512_pd(_mm512_slli_epi64::<52>(_mm512_add_epi64(exp2_i64, v1023)));
        // SAFETY: `idx_i32` is masked to `0..64`, matching `EXP2_TAB` length 64.
        let th = unsafe {
            _mm512_castsi512_pd(_mm512_i32gather_epi64::<8>(
                idx_i32,
                EXP2_TAB.as_ptr().cast::<i64>(),
            ))
        };
        (th, sc)
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn softmax_exp_sum_inplace(scores: &mut [f32], max_s: f32) -> f64 {
        let n = scores.len();
        let vmax = _mm256_set1_ps(max_s);
        let vlo = _mm512_set1_pd(EXP_F64_NORMAL_LO);
        let vhi = _mm512_set1_pd(EXP_F64_NORMAL_HI);

        let mut sum = 0.0f64;
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let s8 = _mm256_loadu_ps(scores.as_ptr().add(i));
                let diff = _mm256_sub_ps(s8, vmax);
                let x = _mm512_cvtps_pd(diff);
                let ge_lo = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(x, vlo);
                let le_hi = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(x, vhi);
                if (ge_lo & le_hi) == 0xff {
                    let e = exp_f64_normal_eval!(
                        x,
                        _mm512_set1_pd,
                        _mm512_add_pd,
                        _mm512_sub_pd,
                        _mm512_mul_pd,
                        lookup_scale_f64
                    );
                    let mut earr = [0.0f64; 8];
                    _mm512_storeu_pd(earr.as_mut_ptr(), e);
                    _mm256_storeu_ps(scores.as_mut_ptr().add(i), _mm512_cvtpd_ps(e));
                    for &ev in &earr {
                        sum += ev;
                    }
                } else {
                    for k in 0..8 {
                        let e = portable_exp_f64(f64::from(scores[i + k] - max_s));
                        scores[i + k] = e as f32;
                        sum += e;
                    }
                }
            }
            i += 8;
        }
        for sc in &mut scores[i..n] {
            let e = portable_exp_f64(f64::from(*sc - max_s));
            *sc = e as f32;
            sum += e;
        }
        sum
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn axpy_pv_into(
        weights: &[f32],
        v_rows: &[f32],
        head_dim: usize,
        dst: &mut [f32],
    ) {
        let win_len = weights.len();
        assert!(
            win_len
                .checked_mul(head_dim)
                .is_some_and(|need| v_rows.len() >= need)
                && dst.len() >= head_dim
        );
        let vp = v_rows.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut d = 0usize;
        // 16 ZMM accumulators = 256 floats/pass: single pass for hd=256, 2 passes for hd=512!
        while d + 256 <= head_dim {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut a4 = _mm512_setzero_ps();
            let mut a5 = _mm512_setzero_ps();
            let mut a6 = _mm512_setzero_ps();
            let mut a7 = _mm512_setzero_ps();
            let mut a8 = _mm512_setzero_ps();
            let mut a9 = _mm512_setzero_ps();
            let mut a10 = _mm512_setzero_ps();
            let mut a11 = _mm512_setzero_ps();
            let mut a12 = _mm512_setzero_ps();
            let mut a13 = _mm512_setzero_ps();
            let mut a14 = _mm512_setzero_ps();
            let mut a15 = _mm512_setzero_ps();
            for (t, &w) in weights.iter().enumerate() {
                let vw = _mm512_set1_ps(w);
                // SAFETY: `t < win_len` and `d + 256 <= head_dim`.
                unsafe {
                    let row = vp.add(t * head_dim + d);
                    a0 = _mm512_add_ps(a0, _mm512_mul_ps(vw, _mm512_loadu_ps(row)));
                    a1 = _mm512_add_ps(a1, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(16))));
                    a2 = _mm512_add_ps(a2, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(32))));
                    a3 = _mm512_add_ps(a3, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(48))));
                    a4 = _mm512_add_ps(a4, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(64))));
                    a5 = _mm512_add_ps(a5, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(80))));
                    a6 = _mm512_add_ps(a6, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(96))));
                    a7 = _mm512_add_ps(a7, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(112))));
                    a8 = _mm512_add_ps(a8, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(128))));
                    a9 = _mm512_add_ps(a9, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(144))));
                    a10 = _mm512_add_ps(a10, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(160))));
                    a11 = _mm512_add_ps(a11, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(176))));
                    a12 = _mm512_add_ps(a12, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(192))));
                    a13 = _mm512_add_ps(a13, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(208))));
                    a14 = _mm512_add_ps(a14, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(224))));
                    a15 = _mm512_add_ps(a15, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(240))));
                }
            }
            // SAFETY: `d + 256 <= head_dim <= dst.len()`.
            unsafe {
                _mm512_storeu_ps(dp.add(d), a0);
                _mm512_storeu_ps(dp.add(d + 16), a1);
                _mm512_storeu_ps(dp.add(d + 32), a2);
                _mm512_storeu_ps(dp.add(d + 48), a3);
                _mm512_storeu_ps(dp.add(d + 64), a4);
                _mm512_storeu_ps(dp.add(d + 80), a5);
                _mm512_storeu_ps(dp.add(d + 96), a6);
                _mm512_storeu_ps(dp.add(d + 112), a7);
                _mm512_storeu_ps(dp.add(d + 128), a8);
                _mm512_storeu_ps(dp.add(d + 144), a9);
                _mm512_storeu_ps(dp.add(d + 160), a10);
                _mm512_storeu_ps(dp.add(d + 176), a11);
                _mm512_storeu_ps(dp.add(d + 192), a12);
                _mm512_storeu_ps(dp.add(d + 208), a13);
                _mm512_storeu_ps(dp.add(d + 224), a14);
                _mm512_storeu_ps(dp.add(d + 240), a15);
            }
            d += 256;
        }
        // 8 ZMM accumulators = 128 floats/pass: single pass for hd=128 (Qwen3/Llama3)!
        while d + 128 <= head_dim {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut a4 = _mm512_setzero_ps();
            let mut a5 = _mm512_setzero_ps();
            let mut a6 = _mm512_setzero_ps();
            let mut a7 = _mm512_setzero_ps();
            for (t, &w) in weights.iter().enumerate() {
                let vw = _mm512_set1_ps(w);
                // SAFETY: `t < win_len` and `d + 128 <= head_dim`.
                unsafe {
                    let row = vp.add(t * head_dim + d);
                    a0 = _mm512_add_ps(a0, _mm512_mul_ps(vw, _mm512_loadu_ps(row)));
                    a1 = _mm512_add_ps(a1, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(16))));
                    a2 = _mm512_add_ps(a2, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(32))));
                    a3 = _mm512_add_ps(a3, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(48))));
                    a4 = _mm512_add_ps(a4, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(64))));
                    a5 = _mm512_add_ps(a5, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(80))));
                    a6 = _mm512_add_ps(a6, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(96))));
                    a7 = _mm512_add_ps(a7, _mm512_mul_ps(vw, _mm512_loadu_ps(row.add(112))));
                }
            }
            // SAFETY: `d + 128 <= head_dim <= dst.len()`.
            unsafe {
                _mm512_storeu_ps(dp.add(d), a0);
                _mm512_storeu_ps(dp.add(d + 16), a1);
                _mm512_storeu_ps(dp.add(d + 32), a2);
                _mm512_storeu_ps(dp.add(d + 48), a3);
                _mm512_storeu_ps(dp.add(d + 64), a4);
                _mm512_storeu_ps(dp.add(d + 80), a5);
                _mm512_storeu_ps(dp.add(d + 96), a6);
                _mm512_storeu_ps(dp.add(d + 112), a7);
            }
            d += 128;
        }
        while d + 16 <= head_dim {
            let mut a0 = _mm512_setzero_ps();
            for (t, &w) in weights.iter().enumerate() {
                let vw = _mm512_set1_ps(w);
                // SAFETY: `t < win_len` and `d + 16 <= head_dim`.
                unsafe {
                    a0 = _mm512_add_ps(
                        a0,
                        _mm512_mul_ps(vw, _mm512_loadu_ps(vp.add(t * head_dim + d))),
                    );
                }
            }
            // SAFETY: `d + 16 <= head_dim <= dst.len()`.
            unsafe {
                _mm512_storeu_ps(dp.add(d), a0);
            }
            d += 16;
        }
        if d < head_dim {
            dst[d..head_dim].fill(0.0);
            for (t, &w) in weights.iter().enumerate() {
                let base = t * head_dim;
                for k in d..head_dim {
                    dst[k] += w * v_rows[base + k];
                }
            }
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn silu_mul_into(gate: &[f32], up: &[f32], dst: &mut [f32]) {
        silu::<true>(gate, up, dst);
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) fn silu_inplace(dst: &mut [f32]) {
        silu::<false>(&[], &[], dst);
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    fn silu<const PRODUCT: bool>(gate: &[f32], up: &[f32], dst: &mut [f32]) {
        let n = if PRODUCT {
            gate.len().min(up.len()).min(dst.len())
        } else {
            dst.len()
        };
        let vlo = _mm512_set1_pd(EXP_F32_LO_F64);
        let vhi = _mm512_set1_pd(EXP_F32_HI_F64);
        let vneg0 = _mm256_set1_ps(-0.0);
        let vone_f32 = _mm256_set1_ps(1.0);

        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` fits dst and, for PRODUCT, both input slices.
            unsafe {
                let dst_ptr = dst.as_mut_ptr().add(i);
                let gate_ptr = if PRODUCT {
                    gate.as_ptr().add(i)
                } else {
                    dst_ptr.cast_const()
                };
                let g8 = _mm256_loadu_ps(gate_ptr);
                let ng8 = _mm256_xor_ps(g8, vneg0);
                let x = _mm512_cvtps_pd(ng8);
                let gt_lo = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(x, vlo);
                let lt_hi = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(x, vhi);
                if (gt_lo & lt_hi) == 0xff {
                    let e = _mm512_cvtpd_ps(exp_f32_core_eval!(
                        x,
                        _mm512_set1_pd,
                        _mm512_add_pd,
                        _mm512_sub_pd,
                        _mm512_mul_pd,
                        lookup_scale_f32
                    ));
                    let silu = _mm256_div_ps(g8, _mm256_add_ps(vone_f32, e));
                    let out = if PRODUCT {
                        _mm256_mul_ps(silu, _mm256_loadu_ps(up.as_ptr().add(i)))
                    } else {
                        silu
                    };
                    _mm256_storeu_ps(dst_ptr, out);
                } else {
                    silu_tail::<PRODUCT>(gate, up, dst, i..i + 8);
                }
            }
            i += 8;
        }
        silu_tail::<PRODUCT>(gate, up, dst, i..n);
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn gelu_mul_into(gate: &[f32], up: &[f32], dst: &mut [f32]) {
        let n = gate.len().min(up.len()).min(dst.len());
        let vhalf = _mm512_set1_ps(0.5);
        let vone = _mm512_set1_ps(1.0);
        let vc044 = _mm512_set1_ps(0.044_715);
        let vsqrt = _mm512_set1_ps(SQRT_2_OVER_PI);
        let vlo = _mm512_set1_ps(-4.97);
        let vhi = _mm512_set1_ps(4.97);
        let vn0 = _mm512_set1_ps(135_135.0);
        let vn1 = _mm512_set1_ps(17_325.0);
        let vn2 = _mm512_set1_ps(378.0);
        let vd1 = _mm512_set1_ps(62_370.0);
        let vd2 = _mm512_set1_ps(3_150.0);
        let vd3 = _mm512_set1_ps(28.0);

        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let x = _mm512_loadu_ps(gate.as_ptr().add(i));
                let u = _mm512_loadu_ps(up.as_ptr().add(i));
                let x3 = _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(vc044, x), x), x);
                let arg = _mm512_mul_ps(vsqrt, _mm512_add_ps(x, x3));
                let c = _mm512_min_ps(vhi, _mm512_max_ps(vlo, arg));
                let x2 = _mm512_mul_ps(c, c);
                let num = _mm512_mul_ps(
                    c,
                    _mm512_add_ps(
                        vn0,
                        _mm512_mul_ps(
                            x2,
                            _mm512_add_ps(vn1, _mm512_mul_ps(x2, _mm512_add_ps(vn2, x2))),
                        ),
                    ),
                );
                let den = _mm512_add_ps(
                    vn0,
                    _mm512_mul_ps(
                        x2,
                        _mm512_add_ps(
                            vd1,
                            _mm512_mul_ps(x2, _mm512_add_ps(vd2, _mm512_mul_ps(x2, vd3))),
                        ),
                    ),
                );
                let tanh = _mm512_div_ps(num, den);
                let gelu = _mm512_mul_ps(_mm512_mul_ps(vhalf, x), _mm512_add_ps(vone, tanh));
                _mm512_storeu_ps(dst.as_mut_ptr().add(i), _mm512_mul_ps(gelu, u));
            }
            i += 16;
        }
        for k in i..n {
            dst[k] = gelu_scalar(gate[k]) * up[k];
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn gelu_mul_inplace(gate_dst: &mut [f32], up: &[f32]) {
        let n = gate_dst.len().min(up.len());
        let vhalf = _mm512_set1_ps(0.5);
        let vone = _mm512_set1_ps(1.0);
        let vc044 = _mm512_set1_ps(0.044_715);
        let vsqrt = _mm512_set1_ps(SQRT_2_OVER_PI);
        let vlo = _mm512_set1_ps(-4.97);
        let vhi = _mm512_set1_ps(4.97);
        let vn0 = _mm512_set1_ps(135_135.0);
        let vn1 = _mm512_set1_ps(17_325.0);
        let vn2 = _mm512_set1_ps(378.0);
        let vd1 = _mm512_set1_ps(62_370.0);
        let vd2 = _mm512_set1_ps(3_150.0);
        let vd3 = _mm512_set1_ps(28.0);

        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let x = _mm512_loadu_ps(gate_dst.as_ptr().add(i));
                let u = _mm512_loadu_ps(up.as_ptr().add(i));
                let x3 = _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(vc044, x), x), x);
                let arg = _mm512_mul_ps(vsqrt, _mm512_add_ps(x, x3));
                let c = _mm512_min_ps(vhi, _mm512_max_ps(vlo, arg));
                let x2 = _mm512_mul_ps(c, c);
                let num = _mm512_mul_ps(
                    c,
                    _mm512_add_ps(
                        vn0,
                        _mm512_mul_ps(
                            x2,
                            _mm512_add_ps(vn1, _mm512_mul_ps(x2, _mm512_add_ps(vn2, x2))),
                        ),
                    ),
                );
                let den = _mm512_add_ps(
                    vn0,
                    _mm512_mul_ps(
                        x2,
                        _mm512_add_ps(
                            vd1,
                            _mm512_mul_ps(x2, _mm512_add_ps(vd2, _mm512_mul_ps(x2, vd3))),
                        ),
                    ),
                );
                let tanh = _mm512_div_ps(num, den);
                let gelu = _mm512_mul_ps(_mm512_mul_ps(vhalf, x), _mm512_add_ps(vone, tanh));
                _mm512_storeu_ps(gate_dst.as_mut_ptr().add(i), _mm512_mul_ps(gelu, u));
            }
            i += 16;
        }
        for k in i..n {
            gate_dst[k] = gelu_scalar(gate_dst[k]) * up[k];
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn amax_and_sum_sq_f64(x: &[f32]) -> (f32, f64) {
        let n = x.len();
        let xp = x.as_ptr();
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff_u32 as i32));
        let mut vmax = _mm256_setzero_ps();
        let mut sum = _mm512_setzero_pd();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let v = _mm256_loadu_ps(xp.add(i));
                let av = _mm256_and_ps(v, abs_mask);
                vmax = _mm256_max_ps(av, vmax);
                let d = _mm512_cvtps_pd(v);
                sum = _mm512_add_pd(sum, _mm512_mul_pd(d, d));
            }
            i += 8;
        }
        let mut max_arr = [0.0f32; 8];
        let mut sum_arr = [0.0f64; 8];
        // SAFETY: fixed-size stack arrays.
        unsafe {
            _mm256_storeu_ps(max_arr.as_mut_ptr(), vmax);
            _mm512_storeu_pd(sum_arr.as_mut_ptr(), sum);
        }
        let mut amax = 0.0f32;
        for &m in &max_arr {
            amax = amax.max(m);
        }
        for k in 0..(n - i) {
            let v = x[i + k];
            amax = amax.max(v.abs());
            let vd = f64::from(v);
            sum_arr[k] += vd * vd;
        }
        (amax, reduce8_f64(sum_arr))
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn quantize_a16_tiles_into(x: &[f32], inv_dyn: f32, dst: &mut [u8]) {
        let tiles = x.len().div_ceil(64);
        assert!(tiles.checked_mul(128).is_some_and(|need| dst.len() >= need));
        let vinv = _mm512_set1_ps(inv_dyn);
        let sign_bit = _mm512_set1_epi32(0x8000_0000_u32 as i32);
        let abs_mask = _mm512_set1_epi32(0x7fff_ffff_u32 as i32);
        let vhalf = _mm512_set1_ps(0.5);
        let vone = _mm512_set1_ps(1.0);
        let vlo = _mm512_set1_ps(A16_MIN_F32);
        let vhi = _mm512_set1_ps(A16_MAX_F32);
        let v128 = _mm512_set1_epi32(128);

        for t in 0..tiles {
            let base = t * 128;
            let x0 = t * 64;
            let lim = 64usize.min(x.len() - x0);
            let mut c = 0usize;
            while c + 16 <= lim {
                // SAFETY: `x0 + c + 16 <= x.len()` and `base + 64 + c + 16 <= dst.len()`.
                unsafe {
                    let v = _mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(x0 + c)), vinv);
                    let vi = _mm512_castps_si512(v);
                    let ax = _mm512_castsi512_ps(_mm512_and_si512(vi, abs_mask));
                    let tr = _mm512_roundscale_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(ax);
                    let frac = _mm512_sub_ps(ax, tr);
                    let ge_half = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(frac, vhalf);
                    let r_abs = _mm512_mask_add_ps(tr, ge_half, tr, vone);
                    let r = _mm512_castsi512_ps(_mm512_or_si512(
                        _mm512_castps_si512(r_abs),
                        _mm512_and_si512(vi, sign_bit),
                    ));
                    let cl = _mm512_min_ps(vhi, _mm512_max_ps(vlo, r));
                    let ord = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(cl, cl);
                    let safe = _mm512_maskz_mov_ps(ord, cl);
                    let q = _mm512_cvttps_epi32(safe);
                    let hi32 = _mm512_srai_epi32::<8>(_mm512_add_epi32(q, v128));
                    let lo32 = _mm512_sub_epi32(q, _mm512_slli_epi32::<8>(hi32));
                    let hi8 = _mm512_cvtepi32_epi8(hi32);
                    let lo8 = _mm512_cvtepi32_epi8(lo32);
                    _mm_storeu_si128(dst.as_mut_ptr().add(base + c).cast::<__m128i>(), hi8);
                    _mm_storeu_si128(dst.as_mut_ptr().add(base + 64 + c).cast::<__m128i>(), lo8);
                }
                c += 16;
            }
            for k in c..lim {
                let q = round_half_away_f32_scalar(x[x0 + k] * inv_dyn)
                    .clamp(A16_MIN_F32, A16_MAX_F32) as i32;
                let (hi, lo) = encode_a16_lane(q);
                dst[base + k] = hi;
                dst[base + 64 + k] = lo;
            }
            if lim < 64 {
                dst[base + lim..base + 64].fill(0);
                dst[base + 64 + lim..base + 128].fill(0);
            }
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn dequant_o16_tile_into(
        hi: &[u8],
        lo: &[u8],
        scales: &[f32],
        fallback: f32,
        per_ch: bool,
        inv_ratio: f32,
        dst: &mut [f32],
    ) {
        let lim = dst.len();
        assert!(hi.len() >= lim && lo.len() >= lim && (!per_ch || scales.len() >= lim));
        let vinv = _mm512_set1_ps(inv_ratio);
        let vfb = _mm512_set1_ps(fallback);
        let mut c = 0usize;
        while c + 16 <= lim {
            // SAFETY: `c + 16 <= lim`.
            unsafe {
                let hi_b = _mm_loadu_si128(hi.as_ptr().add(c).cast::<__m128i>());
                let lo_b = _mm_loadu_si128(lo.as_ptr().add(c).cast::<__m128i>());
                let hi32 = _mm512_cvtepi8_epi32(hi_b);
                let lo32 = _mm512_cvtepi8_epi32(lo_b);
                let v32 = _mm512_add_epi32(_mm512_slli_epi32::<8>(hi32), lo32);
                let vf = _mm512_cvtepi32_ps(v32);
                let sc = if per_ch {
                    _mm512_mul_ps(_mm512_loadu_ps(scales.as_ptr().add(c)), vinv)
                } else {
                    vfb
                };
                _mm512_storeu_ps(dst.as_mut_ptr().add(c), _mm512_mul_ps(vf, sc));
            }
            c += 16;
        }
        for k in c..lim {
            let v = decode_a16_lane(hi[k], lo[k]);
            let sc = if per_ch {
                scales[k] * inv_ratio
            } else {
                fallback
            };
            dst[k] = (v as f32) * sc;
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn amax_f32(x: &[f32]) -> f32 {
        let n = x.len();
        let xp = x.as_ptr();
        let abs_mask = _mm512_set1_epi32(0x7fff_ffff_u32 as i32);
        let mut vmax = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let v = _mm512_loadu_ps(xp.add(i));
                let av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
                // Put `vmax` second so NaN in `av` preserves `vmax` (matching `f32::max`).
                vmax = _mm512_max_ps(av, vmax);
            }
            i += 16;
        }
        let mut max_arr = [0.0f32; 16];
        // SAFETY: fixed-size stack array.
        unsafe {
            _mm512_storeu_ps(max_arr.as_mut_ptr(), vmax);
        }
        let mut amax = 0.0f32;
        for &m in &max_arr {
            amax = amax.max(m);
        }
        for &v in &x[i..] {
            amax = amax.max(v.abs());
        }
        amax
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn quantize_a8_into(x: &[f32], inv_dyn: f32, dst: &mut [u8]) {
        let n = x.len();
        assert!(dst.len() >= n);
        let vinv = _mm512_set1_ps(inv_dyn);
        let sign_bit = _mm512_set1_epi32(0x8000_0000_u32 as i32);
        let abs_mask = _mm512_set1_epi32(0x7fff_ffff_u32 as i32);
        let vhalf = _mm512_set1_ps(0.5);
        let vone = _mm512_set1_ps(1.0);
        let vlo = _mm512_set1_ps(-128.0);
        let vhi = _mm512_set1_ps(127.0);
        let mut c = 0usize;
        while c + 16 <= n {
            // SAFETY: `c + 16 <= n <= dst.len()`.
            unsafe {
                let v = _mm512_mul_ps(_mm512_loadu_ps(x.as_ptr().add(c)), vinv);
                let vi = _mm512_castps_si512(v);
                let ax = _mm512_castsi512_ps(_mm512_and_si512(vi, abs_mask));
                let tr = _mm512_roundscale_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(ax);
                let frac = _mm512_sub_ps(ax, tr);
                let ge_half = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(frac, vhalf);
                let r_abs = _mm512_mask_add_ps(tr, ge_half, tr, vone);
                let r = _mm512_castsi512_ps(_mm512_or_si512(
                    _mm512_castps_si512(r_abs),
                    _mm512_and_si512(vi, sign_bit),
                ));
                let cl = _mm512_min_ps(vhi, _mm512_max_ps(vlo, r));
                let ord = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(cl, cl);
                let safe = _mm512_maskz_mov_ps(ord, cl);
                let q = _mm512_cvttps_epi32(safe);
                let q8 = _mm512_cvtepi32_epi8(q);
                _mm_storeu_si128(dst.as_mut_ptr().add(c).cast::<__m128i>(), q8);
            }
            c += 16;
        }
        for k in c..n {
            let q = round_half_away_f32_scalar(x[k] * inv_dyn).clamp(-128.0, 127.0) as i8;
            dst[k] = q as u8;
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn dequant_o8_into(
        raw: &[u8],
        scales: &[f32],
        fallback: f32,
        per_ch: bool,
        inv_ratio: f32,
        dst: &mut [f32],
    ) {
        let lim = dst.len();
        assert!(raw.len() >= lim && (!per_ch || scales.len() >= lim));
        let vinv = _mm512_set1_ps(inv_ratio);
        let vfb = _mm512_set1_ps(fallback);
        let mut c = 0usize;
        while c + 16 <= lim {
            // SAFETY: `c + 16 <= lim`.
            unsafe {
                let b = _mm_loadu_si128(raw.as_ptr().add(c).cast::<__m128i>());
                let vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b));
                let sc = if per_ch {
                    _mm512_mul_ps(_mm512_loadu_ps(scales.as_ptr().add(c)), vinv)
                } else {
                    vfb
                };
                _mm512_storeu_ps(dst.as_mut_ptr().add(c), _mm512_mul_ps(vf, sc));
            }
            c += 16;
        }
        for k in c..lim {
            let sc = if per_ch {
                scales[k] * inv_ratio
            } else {
                fallback
            };
            dst[k] = f32::from(raw[k] as i8) * sc;
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn fwht_block_inplace(blk: &mut [f32]) {
        let b = blk.len();
        debug_assert!(b >= 2 && b.is_power_of_two());
        if b < 16 {
            // SAFETY: avx512 target_feature enables avx2 as well.
            unsafe { avx2::fwht_block_inplace(blk) };
            return;
        }
        let scale = 1.0f32 / (b as f32).sqrt();
        let vscale = _mm512_set1_ps(scale);
        let ptr = blk.as_mut_ptr();
        let mut i = 0usize;
        while i < b {
            // SAFETY: `b` is a power of two >= 16 and `i + 16 <= b`.
            unsafe {
                let mut v = _mm512_loadu_ps(ptr.add(i));
                let sw1 = _mm512_permute_ps::<0xB1>(v);
                v = _mm512_mask_blend_ps(0xAAAA, _mm512_add_ps(v, sw1), _mm512_sub_ps(sw1, v));
                let sw2 = _mm512_permute_ps::<0x4E>(v);
                v = _mm512_mask_blend_ps(0xCCCC, _mm512_add_ps(v, sw2), _mm512_sub_ps(sw2, v));
                let sw4 = _mm512_shuffle_f32x4::<0xB1>(v, v);
                v = _mm512_mask_blend_ps(0xF0F0, _mm512_add_ps(v, sw4), _mm512_sub_ps(sw4, v));
                let sw8 = _mm512_shuffle_f32x4::<0x4E>(v, v);
                v = _mm512_mask_blend_ps(0xFF00, _mm512_add_ps(v, sw8), _mm512_sub_ps(sw8, v));
                if b == 16 {
                    v = _mm512_mul_ps(v, vscale);
                }
                _mm512_storeu_ps(ptr.add(i), v);
            }
            i += 16;
        }
        let mut h = 16usize;
        while h < b {
            let last = (h << 1) == b;
            let mut base = 0usize;
            while base < b {
                let mut j = 0usize;
                while j < h {
                    // SAFETY: `h` and `b` are powers of two >= 16, `base + h + j + 16 <= b`.
                    unsafe {
                        let u = _mm512_loadu_ps(ptr.add(base + j));
                        let w = _mm512_loadu_ps(ptr.add(base + h + j));
                        let mut sum = _mm512_add_ps(u, w);
                        let mut dif = _mm512_sub_ps(u, w);
                        if last {
                            sum = _mm512_mul_ps(sum, vscale);
                            dif = _mm512_mul_ps(dif, vscale);
                        }
                        _mm512_storeu_ps(ptr.add(base + j), sum);
                        _mm512_storeu_ps(ptr.add(base + h + j), dif);
                    }
                    j += 16;
                }
                base += h << 1;
            }
            h <<= 1;
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn mul_inplace(x: &mut [f32], s: &[f32]) {
        let n = x.len().min(s.len());
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let vx = _mm512_loadu_ps(x.as_ptr().add(i));
                let vs = _mm512_loadu_ps(s.as_ptr().add(i));
                _mm512_storeu_ps(x.as_mut_ptr().add(i), _mm512_mul_ps(vx, vs));
            }
            i += 16;
        }
        for k in i..n {
            x[k] *= s[k];
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn argmax_o16_into(
        raw: &[u8],
        n: usize,
        out_scales: &[f32],
        inv_ratio: f32,
    ) -> (usize, f32) {
        let per_ch = out_scales.len() >= n;
        let fallback = out_scales.first().copied().unwrap_or(1.0) * inv_ratio;
        let vinv = _mm512_set1_ps(inv_ratio);
        let vfb = _mm512_set1_ps(fallback);
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        let mut vbest = _mm512_set1_ps(f32::NEG_INFINITY);
        let tiles = n.div_ceil(64);
        assert!(tiles.checked_mul(128).is_some_and(|need| raw.len() >= need));

        for t in 0..tiles {
            let base = t * 128;
            let o0 = t * 64;
            let lim = 64usize.min(n - o0);
            let mut c = 0usize;
            while c + 16 <= lim {
                // SAFETY: `base + 64 + c + 16 <= raw.len()` and `o0 + c + 16 <= n`.
                unsafe {
                    let hi_b = _mm_loadu_si128(raw.as_ptr().add(base + c).cast::<__m128i>());
                    let lo_b = _mm_loadu_si128(raw.as_ptr().add(base + 64 + c).cast::<__m128i>());
                    let hi32 = _mm512_cvtepi8_epi32(hi_b);
                    let lo32 = _mm512_cvtepi8_epi32(lo_b);
                    let v32 = _mm512_add_epi32(_mm512_slli_epi32::<8>(hi32), lo32);
                    let vf = _mm512_cvtepi32_ps(v32);
                    let sc = if per_ch {
                        _mm512_mul_ps(_mm512_loadu_ps(out_scales.as_ptr().add(o0 + c)), vinv)
                    } else {
                        vfb
                    };
                    let val = _mm512_mul_ps(vf, sc);
                    let mask = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(val, vbest);
                    if mask != 0 {
                        let mut vals = [0.0f32; 16];
                        _mm512_storeu_ps(vals.as_mut_ptr(), val);
                        for (lane, &v) in vals.iter().enumerate() {
                            if v > best_v {
                                best_v = v;
                                best_i = o0 + c + lane;
                            }
                        }
                        vbest = _mm512_set1_ps(best_v);
                    }
                }
                c += 16;
            }
            for k in c..lim {
                let q = decode_a16_lane(raw[base + k], raw[base + 64 + k]);
                let sc = if per_ch {
                    out_scales[o0 + k] * inv_ratio
                } else {
                    fallback
                };
                let v = (q as f32) * sc;
                if v > best_v {
                    best_v = v;
                    best_i = o0 + k;
                    vbest = _mm512_set1_ps(best_v);
                }
            }
        }
        (best_i, best_v)
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn argmax_o8_into(
        raw: &[u8],
        n: usize,
        out_scales: &[f32],
        inv_ratio: f32,
    ) -> (usize, f32) {
        let len = n.min(raw.len());
        let per_ch = out_scales.len() >= len;
        let fallback = out_scales.first().copied().unwrap_or(1.0) * inv_ratio;
        let vinv = _mm512_set1_ps(inv_ratio);
        let vfb = _mm512_set1_ps(fallback);
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        let mut vbest = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut i = 0usize;
        while i + 16 <= len {
            // SAFETY: `i + 16 <= len <= raw.len()`, and `out_scales.len() >= len` when `per_ch`.
            unsafe {
                let b16 = _mm_loadu_si128(raw.as_ptr().add(i).cast::<__m128i>());
                let vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b16));
                let sc = if per_ch {
                    _mm512_mul_ps(_mm512_loadu_ps(out_scales.as_ptr().add(i)), vinv)
                } else {
                    vfb
                };
                let val = _mm512_mul_ps(vf, sc);
                let mask = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(val, vbest);
                if mask != 0 {
                    let mut vals = [0.0f32; 16];
                    _mm512_storeu_ps(vals.as_mut_ptr(), val);
                    for (lane, &v) in vals.iter().enumerate() {
                        if v > best_v {
                            best_v = v;
                            best_i = i + lane;
                        }
                    }
                    vbest = _mm512_set1_ps(best_v);
                }
            }
            i += 16;
        }
        for k in i..len {
            let sc = if per_ch {
                out_scales[k] * inv_ratio
            } else {
                fallback
            };
            let v = f32::from(raw[k] as i8) * sc;
            if v > best_v {
                best_v = v;
                best_i = k;
            }
        }
        (best_i, best_v)
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn decode_q8_row_scaled(src: &[u8], scale: f32, dst: &mut [f32]) {
        let n = src.len().min(dst.len());
        let vs = _mm512_set1_ps(scale);
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let b = _mm_loadu_si128(src.as_ptr().add(i).cast::<__m128i>());
                let f = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b));
                _mm512_storeu_ps(dst.as_mut_ptr().add(i), _mm512_mul_ps(f, vs));
            }
            i += 16;
        }
        for k in i..n {
            dst[k] = f32::from(src[k] as i8) * scale;
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn gdn_decay_read_row(
        row: &mut [f32],
        decay: f32,
        ki: f32,
        kv_mem: &mut [f32],
    ) {
        let n = row.len().min(kv_mem.len());
        let vd = _mm512_set1_ps(decay);
        let vk = _mm512_set1_ps(ki);
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let r = _mm512_loadu_ps(row.as_ptr().add(i));
                let s = _mm512_mul_ps(r, vd);
                _mm512_storeu_ps(row.as_mut_ptr().add(i), s);
                let m = _mm512_loadu_ps(kv_mem.as_ptr().add(i));
                _mm512_storeu_ps(
                    kv_mem.as_mut_ptr().add(i),
                    _mm512_add_ps(m, _mm512_mul_ps(s, vk)),
                );
            }
            i += 16;
        }
        for k in i..n {
            let s = row[k] * decay;
            row[k] = s;
            kv_mem[k] += s * ki;
        }
    }

    #[target_feature(
        enable = "avx2",
        enable = "avx512f",
        enable = "avx512dq",
        enable = "avx512bw",
        enable = "avx512vl"
    )]
    pub(crate) unsafe fn gdn_delta_read_row(
        row: &mut [f32],
        ki: f32,
        qi: f32,
        kv_mem: &[f32],
        y_head: &mut [f32],
    ) {
        let n = row.len().min(kv_mem.len()).min(y_head.len());
        let vk = _mm512_set1_ps(ki);
        let vq = _mm512_set1_ps(qi);
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let r = _mm512_loadu_ps(row.as_ptr().add(i));
                let m = _mm512_loadu_ps(kv_mem.as_ptr().add(i));
                let s = _mm512_add_ps(r, _mm512_mul_ps(vk, m));
                _mm512_storeu_ps(row.as_mut_ptr().add(i), s);
                let y = _mm512_loadu_ps(y_head.as_ptr().add(i));
                _mm512_storeu_ps(
                    y_head.as_mut_ptr().add(i),
                    _mm512_add_ps(y, _mm512_mul_ps(s, vq)),
                );
            }
            i += 16;
        }
        for k in i..n {
            let s = row[k] + ki * kv_mem[k];
            row[k] = s;
            y_head[k] += s * qi;
        }
    }
}

// ============================================================================
// aarch64 NEON Backend (128-bit, non-FMA, 0-ULP bit-exact to scalar & x86_64)
// ============================================================================

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(crate) mod neon {
    use super::*;
    use std::arch::aarch64::*;

    pub(crate) fn axpy_pv_accumulate(
        weights: &[f32],
        v_rows: &[f32],
        head_dim: usize,
        acc: &mut [f32],
    ) {
        pv_accumulate_body(weights, v_rows, head_dim, acc);
    }

    pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        // SAFETY: NEON is mandatory on all aarch64 targets; loop bounds ensure `i + 16 <= n`.
        unsafe {
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 16 <= n {
                a0 = vaddq_f32(a0, vmulq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i))));
                a1 = vaddq_f32(
                    a1,
                    vmulq_f32(vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4))),
                );
                a2 = vaddq_f32(
                    a2,
                    vmulq_f32(vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8))),
                );
                a3 = vaddq_f32(
                    a3,
                    vmulq_f32(vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12))),
                );
                i += 16;
            }
            let mut arr = [0.0f32; 16];
            vst1q_f32(arr.as_mut_ptr(), a0);
            vst1q_f32(arr.as_mut_ptr().add(4), a1);
            vst1q_f32(arr.as_mut_ptr().add(8), a2);
            vst1q_f32(arr.as_mut_ptr().add(12), a3);
            for k in 0..(n - i) {
                arr[k] += a[i + k] * b[i + k];
            }
            reduce16_f32(arr)
        }
    }

    pub(crate) fn dot4_f32(q: &[f32], k0: &[f32], k1: &[f32], k2: &[f32], k3: &[f32]) -> [f32; 4] {
        let n = q.len();
        if k0.len() != n || k1.len() != n || k2.len() != n || k3.len() != n {
            return [
                dot_f32(q, k0),
                dot_f32(q, k1),
                dot_f32(q, k2),
                dot_f32(q, k3),
            ];
        }
        let qp = q.as_ptr();
        let p0 = k0.as_ptr();
        let p1 = k1.as_ptr();
        let p2 = k2.as_ptr();
        let p3 = k3.as_ptr();
        // SAFETY: NEON is mandatory on aarch64; `i + 16 <= n` across all five slices.
        unsafe {
            let mut c0 = [vdupq_n_f32(0.0); 4];
            let mut c1 = [vdupq_n_f32(0.0); 4];
            let mut c2 = [vdupq_n_f32(0.0); 4];
            let mut c3 = [vdupq_n_f32(0.0); 4];
            let mut i = 0usize;
            while i + 16 <= n {
                for g in 0..4 {
                    let off = i + g * 4;
                    let vq = vld1q_f32(qp.add(off));
                    c0[g] = vaddq_f32(c0[g], vmulq_f32(vq, vld1q_f32(p0.add(off))));
                    c1[g] = vaddq_f32(c1[g], vmulq_f32(vq, vld1q_f32(p1.add(off))));
                    c2[g] = vaddq_f32(c2[g], vmulq_f32(vq, vld1q_f32(p2.add(off))));
                    c3[g] = vaddq_f32(c3[g], vmulq_f32(vq, vld1q_f32(p3.add(off))));
                }
                i += 16;
            }
            let mut b0 = [0.0f32; 16];
            let mut b1 = [0.0f32; 16];
            let mut b2 = [0.0f32; 16];
            let mut b3 = [0.0f32; 16];
            for g in 0..4 {
                vst1q_f32(b0.as_mut_ptr().add(g * 4), c0[g]);
                vst1q_f32(b1.as_mut_ptr().add(g * 4), c1[g]);
                vst1q_f32(b2.as_mut_ptr().add(g * 4), c2[g]);
                vst1q_f32(b3.as_mut_ptr().add(g * 4), c3[g]);
            }
            for rem in 0..(n - i) {
                let qv = q[i + rem];
                b0[rem] += qv * k0[i + rem];
                b1[rem] += qv * k1[i + rem];
                b2[rem] += qv * k2[i + rem];
                b3[rem] += qv * k3[i + rem];
            }
            [
                reduce16_f32(b0),
                reduce16_f32(b1),
                reduce16_f32(b2),
                reduce16_f32(b3),
            ]
        }
    }

    pub(crate) fn sum_sq_f32(x: &[f32]) -> f32 {
        let n = x.len();
        let xp = x.as_ptr();
        // SAFETY: NEON is mandatory on aarch64; `i + 16 <= n`.
        unsafe {
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 16 <= n {
                let v0 = vld1q_f32(xp.add(i));
                let v1 = vld1q_f32(xp.add(i + 4));
                let v2 = vld1q_f32(xp.add(i + 8));
                let v3 = vld1q_f32(xp.add(i + 12));
                a0 = vaddq_f32(a0, vmulq_f32(v0, v0));
                a1 = vaddq_f32(a1, vmulq_f32(v1, v1));
                a2 = vaddq_f32(a2, vmulq_f32(v2, v2));
                a3 = vaddq_f32(a3, vmulq_f32(v3, v3));
                i += 16;
            }
            let mut arr = [0.0f32; 16];
            vst1q_f32(arr.as_mut_ptr(), a0);
            vst1q_f32(arr.as_mut_ptr().add(4), a1);
            vst1q_f32(arr.as_mut_ptr().add(8), a2);
            vst1q_f32(arr.as_mut_ptr().add(12), a3);
            for k in 0..(n - i) {
                let v = x[i + k];
                arr[k] += v * v;
            }
            reduce16_f32(arr)
        }
    }

    pub(crate) fn rms_scale_into(x: &[f32], gamma: &[f32], inv: f32, dst: &mut [f32]) {
        let n = x.len().min(gamma.len()).min(dst.len());
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n`.
        unsafe {
            let vinv = vdupq_n_f32(inv);
            let mut i = 0usize;
            while i + 4 <= n {
                let vx = vld1q_f32(x.as_ptr().add(i));
                let vg = vld1q_f32(gamma.as_ptr().add(i));
                vst1q_f32(dst.as_mut_ptr().add(i), vmulq_f32(vmulq_f32(vx, vinv), vg));
                i += 4;
            }
            for k in i..n {
                dst[k] = (x[k] * inv) * gamma[k];
            }
        }
    }

    pub(crate) fn rms_scale_add_into(x: &[f32], gamma: &[f32], inv: f32, acc: &mut [f32]) {
        let n = x.len().min(gamma.len()).min(acc.len());
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n`.
        unsafe {
            let vinv = vdupq_n_f32(inv);
            let mut i = 0usize;
            while i + 4 <= n {
                let vx = vld1q_f32(x.as_ptr().add(i));
                let vg = vld1q_f32(gamma.as_ptr().add(i));
                let va = vld1q_f32(acc.as_ptr().add(i));
                let out = vaddq_f32(va, vmulq_f32(vmulq_f32(vx, vinv), vg));
                vst1q_f32(acc.as_mut_ptr().add(i), out);
                i += 4;
            }
            for k in i..n {
                acc[k] += (x[k] * inv) * gamma[k];
            }
        }
    }

    pub(crate) fn rms_scale_inplace(x: &mut [f32], gamma: &[f32], inv: f32) {
        let n = x.len().min(gamma.len());
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n`.
        unsafe {
            let vinv = vdupq_n_f32(inv);
            let mut i = 0usize;
            while i + 4 <= n {
                let vx = vld1q_f32(x.as_ptr().add(i));
                let vg = vld1q_f32(gamma.as_ptr().add(i));
                vst1q_f32(x.as_mut_ptr().add(i), vmulq_f32(vmulq_f32(vx, vinv), vg));
                i += 4;
            }
            for k in i..n {
                x[k] = (x[k] * inv) * gamma[k];
            }
        }
    }

    pub(crate) fn scale_inplace(x: &mut [f32], scale: f32) {
        let n = x.len();
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n`.
        unsafe {
            let vs = vdupq_n_f32(scale);
            let mut i = 0usize;
            while i + 4 <= n {
                let vx = vld1q_f32(x.as_ptr().add(i));
                vst1q_f32(x.as_mut_ptr().add(i), vmulq_f32(vx, vs));
                i += 4;
            }
            for v in &mut x[i..n] {
                *v *= scale;
            }
        }
    }

    pub(crate) fn add_inplace(dst: &mut [f32], src: &[f32]) {
        let n = dst.len().min(src.len());
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n`.
        unsafe {
            let mut i = 0usize;
            while i + 4 <= n {
                let vd = vld1q_f32(dst.as_ptr().add(i));
                let vs = vld1q_f32(src.as_ptr().add(i));
                vst1q_f32(dst.as_mut_ptr().add(i), vaddq_f32(vd, vs));
                i += 4;
            }
            for k in i..n {
                dst[k] += src[k];
            }
        }
    }

    pub(crate) fn rope_apply_head(
        head: &mut [f32],
        pair_stride: usize,
        rot_pairs: usize,
        cos: &[f32],
        sin: &[f32],
    ) {
        let (lo, hi) = head.split_at_mut(pair_stride);
        assert!(lo.len() >= rot_pairs && hi.len() >= rot_pairs);
        assert!(cos.len() >= rot_pairs && sin.len() >= rot_pairs);
        // SAFETY: NEON is mandatory on aarch64; `d + 4 <= rot_pairs`.
        unsafe {
            let mut d = 0usize;
            while d + 4 <= rot_pairs {
                let a = vld1q_f32(lo.as_ptr().add(d));
                let b = vld1q_f32(hi.as_ptr().add(d));
                let c = vld1q_f32(cos.as_ptr().add(d));
                let s = vld1q_f32(sin.as_ptr().add(d));
                let nlo = vsubq_f32(vmulq_f32(a, c), vmulq_f32(b, s));
                let nhi = vaddq_f32(vmulq_f32(b, c), vmulq_f32(a, s));
                vst1q_f32(lo.as_mut_ptr().add(d), nlo);
                vst1q_f32(hi.as_mut_ptr().add(d), nhi);
                d += 4;
            }
            for k in d..rot_pairs {
                let a = lo[k];
                let b = hi[k];
                let c = cos[k];
                let s = sin[k];
                lo[k] = a * c - b * s;
                hi[k] = b * c + a * s;
            }
        }
    }

    #[inline]
    unsafe fn lookup_scale_f64(kf: float64x2_t) -> (float64x2_t, float64x2_t, float64x2_t) {
        // SAFETY: NEON is enabled by `#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]`,
        // and `k & 63` indexes into 64-entry `EXP2_TAB`/`EXP2_TAB_LO`.
        unsafe {
            let k0 = vgetq_lane_f64::<0>(kf) as i32;
            let k1 = vgetq_lane_f64::<1>(kf) as i32;
            let th = vld1q_f64(
                [
                    f64::from_bits(EXP2_TAB[(k0 & 63) as usize]),
                    f64::from_bits(EXP2_TAB[(k1 & 63) as usize]),
                ]
                .as_ptr(),
            );
            let tl = vld1q_f64(
                [
                    f64::from_bits(EXP2_TAB_LO[(k0 & 63) as usize]),
                    f64::from_bits(EXP2_TAB_LO[(k1 & 63) as usize]),
                ]
                .as_ptr(),
            );
            let sc = vld1q_f64([exp2_scale_from_k(k0), exp2_scale_from_k(k1)].as_ptr());
            (th, tl, sc)
        }
    }

    #[inline]
    unsafe fn lookup_scale_f32(kf: float64x2_t) -> (float64x2_t, float64x2_t) {
        // SAFETY: NEON is enabled by `#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]`,
        // and `k & 63` indexes into 64-entry `EXP2_TAB`.
        unsafe {
            let k0 = vgetq_lane_f64::<0>(kf) as i32;
            let k1 = vgetq_lane_f64::<1>(kf) as i32;
            let th = vld1q_f64(
                [
                    f64::from_bits(EXP2_TAB[(k0 & 63) as usize]),
                    f64::from_bits(EXP2_TAB[(k1 & 63) as usize]),
                ]
                .as_ptr(),
            );
            let sc = vld1q_f64([exp2_scale_from_k(k0), exp2_scale_from_k(k1)].as_ptr());
            (th, sc)
        }
    }

    pub(crate) fn softmax_exp_sum_inplace(scores: &mut [f32], max_s: f32) -> f64 {
        let n = scores.len();
        // SAFETY: NEON is enabled by cfg; `i + 2 <= n`.
        unsafe {
            let mut sum = 0.0f64;
            let mut i = 0usize;
            while i + 2 <= n {
                let x0 = f64::from(scores[i] - max_s);
                let x1 = f64::from(scores[i + 1] - max_s);
                if (EXP_F64_NORMAL_LO..=EXP_F64_NORMAL_HI).contains(&x0)
                    && (EXP_F64_NORMAL_LO..=EXP_F64_NORMAL_HI).contains(&x1)
                {
                    let x = vld1q_f64([x0, x1].as_ptr());
                    let e = exp_f64_normal_eval!(
                        x,
                        vdupq_n_f64,
                        vaddq_f64,
                        vsubq_f64,
                        vmulq_f64,
                        lookup_scale_f64
                    );
                    let e0 = vgetq_lane_f64::<0>(e);
                    let e1 = vgetq_lane_f64::<1>(e);
                    scores[i] = e0 as f32;
                    scores[i + 1] = e1 as f32;
                    sum += e0;
                    sum += e1;
                } else {
                    for k in 0..2 {
                        let e = portable_exp_f64(f64::from(scores[i + k] - max_s));
                        scores[i + k] = e as f32;
                        sum += e;
                    }
                }
                i += 2;
            }
            for sc in &mut scores[i..n] {
                let e = portable_exp_f64(f64::from(*sc - max_s));
                *sc = e as f32;
                sum += e;
            }
            sum
        }
    }

    pub(crate) fn axpy_pv_into(weights: &[f32], v_rows: &[f32], head_dim: usize, dst: &mut [f32]) {
        let win_len = weights.len();
        assert!(
            win_len
                .checked_mul(head_dim)
                .is_some_and(|need| v_rows.len() >= need)
                && dst.len() >= head_dim
        );
        let vp = v_rows.as_ptr();
        let dp = dst.as_mut_ptr();
        // SAFETY: NEON is mandatory on aarch64; bounds checked above.
        unsafe {
            let mut d = 0usize;
            while d + 32 <= head_dim {
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let mut a4 = vdupq_n_f32(0.0);
                let mut a5 = vdupq_n_f32(0.0);
                let mut a6 = vdupq_n_f32(0.0);
                let mut a7 = vdupq_n_f32(0.0);
                for (t, &w) in weights.iter().enumerate() {
                    let vw = vdupq_n_f32(w);
                    let row = vp.add(t * head_dim + d);
                    a0 = vaddq_f32(a0, vmulq_f32(vw, vld1q_f32(row)));
                    a1 = vaddq_f32(a1, vmulq_f32(vw, vld1q_f32(row.add(4))));
                    a2 = vaddq_f32(a2, vmulq_f32(vw, vld1q_f32(row.add(8))));
                    a3 = vaddq_f32(a3, vmulq_f32(vw, vld1q_f32(row.add(12))));
                    a4 = vaddq_f32(a4, vmulq_f32(vw, vld1q_f32(row.add(16))));
                    a5 = vaddq_f32(a5, vmulq_f32(vw, vld1q_f32(row.add(20))));
                    a6 = vaddq_f32(a6, vmulq_f32(vw, vld1q_f32(row.add(24))));
                    a7 = vaddq_f32(a7, vmulq_f32(vw, vld1q_f32(row.add(28))));
                }
                vst1q_f32(dp.add(d), a0);
                vst1q_f32(dp.add(d + 4), a1);
                vst1q_f32(dp.add(d + 8), a2);
                vst1q_f32(dp.add(d + 12), a3);
                vst1q_f32(dp.add(d + 16), a4);
                vst1q_f32(dp.add(d + 20), a5);
                vst1q_f32(dp.add(d + 24), a6);
                vst1q_f32(dp.add(d + 28), a7);
                d += 32;
            }
            while d + 4 <= head_dim {
                let mut a0 = vdupq_n_f32(0.0);
                for (t, &w) in weights.iter().enumerate() {
                    let vw = vdupq_n_f32(w);
                    a0 = vaddq_f32(a0, vmulq_f32(vw, vld1q_f32(vp.add(t * head_dim + d))));
                }
                vst1q_f32(dp.add(d), a0);
                d += 4;
            }
            if d < head_dim {
                dst[d..head_dim].fill(0.0);
                for (t, &w) in weights.iter().enumerate() {
                    let base = t * head_dim;
                    for k in d..head_dim {
                        dst[k] += w * v_rows[base + k];
                    }
                }
            }
        }
    }

    pub(crate) fn silu_mul_into(gate: &[f32], up: &[f32], dst: &mut [f32]) {
        silu::<true>(gate, up, dst);
    }

    pub(crate) fn silu_inplace(dst: &mut [f32]) {
        silu::<false>(&[], &[], dst);
    }

    fn silu<const PRODUCT: bool>(gate: &[f32], up: &[f32], dst: &mut [f32]) {
        let n = if PRODUCT {
            gate.len().min(up.len()).min(dst.len())
        } else {
            dst.len()
        };
        let mut i = 0;
        while i + 2 <= n {
            // SAFETY: NEON is enabled by cfg and i..i + 2 fits dst and, for PRODUCT, both inputs.
            unsafe {
                let dst_ptr = dst.as_mut_ptr().add(i);
                let gate_ptr = if PRODUCT {
                    gate.as_ptr().add(i)
                } else {
                    dst_ptr.cast_const()
                };
                let g = vld1_f32(gate_ptr);
                let x = vcvt_f64_f32(vneg_f32(g));
                let gt_lo = vcgtq_f64(x, vdupq_n_f64(EXP_F32_LO_F64));
                let lt_hi = vcltq_f64(x, vdupq_n_f64(EXP_F32_HI_F64));
                let ok = vandq_u64(gt_lo, lt_hi);
                if vgetq_lane_u64::<0>(ok) & vgetq_lane_u64::<1>(ok) != 0 {
                    let e = vcvt_f32_f64(exp_f32_core_eval!(
                        x,
                        vdupq_n_f64,
                        vaddq_f64,
                        vsubq_f64,
                        vmulq_f64,
                        lookup_scale_f32
                    ));
                    let silu = vdiv_f32(g, vadd_f32(vdup_n_f32(1.0), e));
                    let out = if PRODUCT {
                        vmul_f32(silu, vld1_f32(up.as_ptr().add(i)))
                    } else {
                        silu
                    };
                    vst1_f32(dst_ptr, out);
                } else {
                    silu_tail::<PRODUCT>(gate, up, dst, i..i + 2);
                }
            }
            i += 2;
        }
        silu_tail::<PRODUCT>(gate, up, dst, i..n);
    }

    pub(crate) fn gelu_mul_into(gate: &[f32], up: &[f32], dst: &mut [f32]) {
        let n = gate.len().min(up.len()).min(dst.len());
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n`.
        unsafe {
            let vhalf = vdupq_n_f32(0.5);
            let vone = vdupq_n_f32(1.0);
            let vc044 = vdupq_n_f32(0.044_715);
            let vsqrt = vdupq_n_f32(SQRT_2_OVER_PI);
            let vlo = vdupq_n_f32(-4.97);
            let vhi = vdupq_n_f32(4.97);
            let vn0 = vdupq_n_f32(135_135.0);
            let vn1 = vdupq_n_f32(17_325.0);
            let vn2 = vdupq_n_f32(378.0);
            let vd1 = vdupq_n_f32(62_370.0);
            let vd2 = vdupq_n_f32(3_150.0);
            let vd3 = vdupq_n_f32(28.0);
            let mut i = 0usize;
            while i + 4 <= n {
                let x = vld1q_f32(gate.as_ptr().add(i));
                let u = vld1q_f32(up.as_ptr().add(i));
                let x3 = vmulq_f32(vmulq_f32(vmulq_f32(vc044, x), x), x);
                let arg = vmulq_f32(vsqrt, vaddq_f32(x, x3));
                let c = vminq_f32(vhi, vmaxq_f32(vlo, arg));
                let x2 = vmulq_f32(c, c);
                let num = vmulq_f32(
                    c,
                    vaddq_f32(
                        vn0,
                        vmulq_f32(x2, vaddq_f32(vn1, vmulq_f32(x2, vaddq_f32(vn2, x2)))),
                    ),
                );
                let den = vaddq_f32(
                    vn0,
                    vmulq_f32(
                        x2,
                        vaddq_f32(vd1, vmulq_f32(x2, vaddq_f32(vd2, vmulq_f32(x2, vd3)))),
                    ),
                );
                let tanh = vdivq_f32(num, den);
                let gelu = vmulq_f32(vmulq_f32(vhalf, x), vaddq_f32(vone, tanh));
                vst1q_f32(dst.as_mut_ptr().add(i), vmulq_f32(gelu, u));
                i += 4;
            }
            for k in i..n {
                dst[k] = gelu_scalar(gate[k]) * up[k];
            }
        }
    }

    pub(crate) fn gelu_mul_inplace(gate_dst: &mut [f32], up: &[f32]) {
        let n = gate_dst.len().min(up.len());
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n`.
        unsafe {
            let vhalf = vdupq_n_f32(0.5);
            let vone = vdupq_n_f32(1.0);
            let vc044 = vdupq_n_f32(0.044_715);
            let vsqrt = vdupq_n_f32(SQRT_2_OVER_PI);
            let vlo = vdupq_n_f32(-4.97);
            let vhi = vdupq_n_f32(4.97);
            let vn0 = vdupq_n_f32(135_135.0);
            let vn1 = vdupq_n_f32(17_325.0);
            let vn2 = vdupq_n_f32(378.0);
            let vd1 = vdupq_n_f32(62_370.0);
            let vd2 = vdupq_n_f32(3_150.0);
            let vd3 = vdupq_n_f32(28.0);
            let mut i = 0usize;
            while i + 4 <= n {
                let x = vld1q_f32(gate_dst.as_ptr().add(i));
                let u = vld1q_f32(up.as_ptr().add(i));
                let x3 = vmulq_f32(vmulq_f32(vmulq_f32(vc044, x), x), x);
                let arg = vmulq_f32(vsqrt, vaddq_f32(x, x3));
                let c = vminq_f32(vhi, vmaxq_f32(vlo, arg));
                let x2 = vmulq_f32(c, c);
                let num = vmulq_f32(
                    c,
                    vaddq_f32(
                        vn0,
                        vmulq_f32(x2, vaddq_f32(vn1, vmulq_f32(x2, vaddq_f32(vn2, x2)))),
                    ),
                );
                let den = vaddq_f32(
                    vn0,
                    vmulq_f32(
                        x2,
                        vaddq_f32(vd1, vmulq_f32(x2, vaddq_f32(vd2, vmulq_f32(x2, vd3)))),
                    ),
                );
                let tanh = vdivq_f32(num, den);
                let gelu = vmulq_f32(vmulq_f32(vhalf, x), vaddq_f32(vone, tanh));
                vst1q_f32(gate_dst.as_mut_ptr().add(i), vmulq_f32(gelu, u));
                i += 4;
            }
            for k in i..n {
                gate_dst[k] = gelu_scalar(gate_dst[k]) * up[k];
            }
        }
    }

    pub(crate) fn amax_and_sum_sq_f64(x: &[f32]) -> (f32, f64) {
        let n = x.len();
        let xp = x.as_ptr();
        // SAFETY: NEON is mandatory on aarch64; `i + 8 <= n`.
        unsafe {
            let mut vmax0 = vdupq_n_f32(0.0);
            let mut vmax1 = vdupq_n_f32(0.0);
            let mut s0 = vdupq_n_f64(0.0);
            let mut s1 = vdupq_n_f64(0.0);
            let mut s2 = vdupq_n_f64(0.0);
            let mut s3 = vdupq_n_f64(0.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let v0 = vld1q_f32(xp.add(i));
                let v1 = vld1q_f32(xp.add(i + 4));
                let av0 = vabsq_f32(v0);
                let av1 = vabsq_f32(v1);
                // Ordered `>` is false on BOTH quiet and signaling NaNs, preserving running `amax`
                // identically to `f32::max` and x86 `_mm256_max_ps(av, vmax)`.
                vmax0 = vbslq_f32(vcgtq_f32(av0, vmax0), av0, vmax0);
                vmax1 = vbslq_f32(vcgtq_f32(av1, vmax1), av1, vmax1);
                let d0 = vcvt_f64_f32(vget_low_f32(v0));
                let d1 = vcvt_high_f64_f32(v0);
                let d2 = vcvt_f64_f32(vget_low_f32(v1));
                let d3 = vcvt_high_f64_f32(v1);
                s0 = vaddq_f64(s0, vmulq_f64(d0, d0));
                s1 = vaddq_f64(s1, vmulq_f64(d1, d1));
                s2 = vaddq_f64(s2, vmulq_f64(d2, d2));
                s3 = vaddq_f64(s3, vmulq_f64(d3, d3));
                i += 8;
            }
            let mut max_arr = [0.0f32; 4];
            let vmax = vbslq_f32(vcgtq_f32(vmax1, vmax0), vmax1, vmax0);
            vst1q_f32(max_arr.as_mut_ptr(), vmax);
            let mut amax = 0.0f32;
            for &m in &max_arr {
                amax = amax.max(m);
            }
            let mut sum_arr = [0.0f64; 8];
            vst1q_f64(sum_arr.as_mut_ptr(), s0);
            vst1q_f64(sum_arr.as_mut_ptr().add(2), s1);
            vst1q_f64(sum_arr.as_mut_ptr().add(4), s2);
            vst1q_f64(sum_arr.as_mut_ptr().add(6), s3);
            for k in 0..(n - i) {
                let v = x[i + k];
                amax = amax.max(v.abs());
                let vd = f64::from(v);
                sum_arr[k] += vd * vd;
            }
            (amax, reduce8_f64(sum_arr))
        }
    }

    pub(crate) fn quantize_a16_tiles_into(x: &[f32], inv_dyn: f32, dst: &mut [u8]) {
        let tiles = x.len().div_ceil(64);
        assert!(tiles.checked_mul(128).is_some_and(|need| dst.len() >= need));
        // SAFETY: NEON is mandatory on aarch64; bounds checked per tile.
        unsafe {
            let vinv = vdupq_n_f32(inv_dyn);
            let vlo = vdupq_n_f32(A16_MIN_F32);
            let vhi = vdupq_n_f32(A16_MAX_F32);
            let v128 = vdupq_n_s32(128);
            for t in 0..tiles {
                let base = t * 128;
                let x0 = t * 64;
                let lim = 64usize.min(x.len() - x0);
                let mut c = 0usize;
                while c + 8 <= lim {
                    let v0 = vmulq_f32(vld1q_f32(x.as_ptr().add(x0 + c)), vinv);
                    let v1 = vmulq_f32(vld1q_f32(x.as_ptr().add(x0 + c + 4)), vinv);
                    // `vrndaq_f32` is exact IEEE round-half-away-from-zero!
                    let r0 = vminq_f32(vhi, vmaxq_f32(vlo, vrndaq_f32(v0)));
                    let r1 = vminq_f32(vhi, vmaxq_f32(vlo, vrndaq_f32(v1)));
                    let q0 = vcvtq_s32_f32(r0);
                    let q1 = vcvtq_s32_f32(r1);
                    let hi0 = vshrq_n_s32::<8>(vaddq_s32(q0, v128));
                    let hi1 = vshrq_n_s32::<8>(vaddq_s32(q1, v128));
                    let lo0 = vsubq_s32(q0, vshlq_n_s32::<8>(hi0));
                    let lo1 = vsubq_s32(q1, vshlq_n_s32::<8>(hi1));
                    let hi16 = vcombine_s16(vqmovn_s32(hi0), vqmovn_s32(hi1));
                    let lo16 = vcombine_s16(vqmovn_s32(lo0), vqmovn_s32(lo1));
                    let hi8 = vreinterpret_u8_s8(vqmovn_s16(hi16));
                    let lo8 = vreinterpret_u8_s8(vqmovn_s16(lo16));
                    vst1_u8(dst.as_mut_ptr().add(base + c), hi8);
                    vst1_u8(dst.as_mut_ptr().add(base + 64 + c), lo8);
                    c += 8;
                }
                for k in c..lim {
                    let q = round_half_away_f32_scalar(x[x0 + k] * inv_dyn)
                        .clamp(A16_MIN_F32, A16_MAX_F32) as i32;
                    let (hi, lo) = encode_a16_lane(q);
                    dst[base + k] = hi;
                    dst[base + 64 + k] = lo;
                }
                if lim < 64 {
                    dst[base + lim..base + 64].fill(0);
                    dst[base + 64 + lim..base + 128].fill(0);
                }
            }
        }
    }

    pub(crate) fn dequant_o16_tile_into(
        hi: &[u8],
        lo: &[u8],
        scales: &[f32],
        fallback: f32,
        per_ch: bool,
        inv_ratio: f32,
        dst: &mut [f32],
    ) {
        let lim = dst.len();
        assert!(hi.len() >= lim && lo.len() >= lim && (!per_ch || scales.len() >= lim));
        // SAFETY: NEON is mandatory on aarch64; `c + 8 <= lim`.
        unsafe {
            let vinv = vdupq_n_f32(inv_ratio);
            let vfb = vdupq_n_f32(fallback);
            let mut c = 0usize;
            while c + 8 <= lim {
                let hi8 = vreinterpret_s8_u8(vld1_u8(hi.as_ptr().add(c)));
                let lo8 = vreinterpret_s8_u8(vld1_u8(lo.as_ptr().add(c)));
                let hi16 = vmovl_s8(hi8);
                let lo16 = vmovl_s8(lo8);
                let v0 = vaddq_s32(
                    vshlq_n_s32::<8>(vmovl_s16(vget_low_s16(hi16))),
                    vmovl_s16(vget_low_s16(lo16)),
                );
                let v1 = vaddq_s32(vshlq_n_s32::<8>(vmovl_high_s16(hi16)), vmovl_high_s16(lo16));
                let f0 = vcvtq_f32_s32(v0);
                let f1 = vcvtq_f32_s32(v1);
                let (s0, s1) = if per_ch {
                    (
                        vmulq_f32(vld1q_f32(scales.as_ptr().add(c)), vinv),
                        vmulq_f32(vld1q_f32(scales.as_ptr().add(c + 4)), vinv),
                    )
                } else {
                    (vfb, vfb)
                };
                vst1q_f32(dst.as_mut_ptr().add(c), vmulq_f32(f0, s0));
                vst1q_f32(dst.as_mut_ptr().add(c + 4), vmulq_f32(f1, s1));
                c += 8;
            }
            for k in c..lim {
                let v = decode_a16_lane(hi[k], lo[k]);
                let sc = if per_ch {
                    scales[k] * inv_ratio
                } else {
                    fallback
                };
                dst[k] = (v as f32) * sc;
            }
        }
    }

    pub(crate) fn amax_f32(x: &[f32]) -> f32 {
        let n = x.len();
        let xp = x.as_ptr();
        // SAFETY: NEON is mandatory on aarch64; `i + 8 <= n`.
        unsafe {
            let mut vmax0 = vdupq_n_f32(0.0);
            let mut vmax1 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 8 <= n {
                let av0 = vabsq_f32(vld1q_f32(xp.add(i)));
                let av1 = vabsq_f32(vld1q_f32(xp.add(i + 4)));
                vmax0 = vbslq_f32(vcgtq_f32(av0, vmax0), av0, vmax0);
                vmax1 = vbslq_f32(vcgtq_f32(av1, vmax1), av1, vmax1);
                i += 8;
            }
            let mut max_arr = [0.0f32; 4];
            let vmax = vbslq_f32(vcgtq_f32(vmax1, vmax0), vmax1, vmax0);
            vst1q_f32(max_arr.as_mut_ptr(), vmax);
            let mut amax = 0.0f32;
            for &m in &max_arr {
                amax = amax.max(m);
            }
            for &v in &x[i..] {
                amax = amax.max(v.abs());
            }
            amax
        }
    }

    pub(crate) fn quantize_a8_into(x: &[f32], inv_dyn: f32, dst: &mut [u8]) {
        let n = x.len();
        assert!(dst.len() >= n);
        // SAFETY: NEON is mandatory on aarch64; `c + 8 <= n <= dst.len()`.
        unsafe {
            let vinv = vdupq_n_f32(inv_dyn);
            let vlo = vdupq_n_f32(-128.0);
            let vhi = vdupq_n_f32(127.0);
            let mut c = 0usize;
            while c + 8 <= n {
                let v0 = vmulq_f32(vld1q_f32(x.as_ptr().add(c)), vinv);
                let v1 = vmulq_f32(vld1q_f32(x.as_ptr().add(c + 4)), vinv);
                let r0 = vminq_f32(vhi, vmaxq_f32(vlo, vrndaq_f32(v0)));
                let r1 = vminq_f32(vhi, vmaxq_f32(vlo, vrndaq_f32(v1)));
                let q0 = vcvtq_s32_f32(r0);
                let q1 = vcvtq_s32_f32(r1);
                let q16 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                let q8 = vreinterpret_u8_s8(vqmovn_s16(q16));
                vst1_u8(dst.as_mut_ptr().add(c), q8);
                c += 8;
            }
            for k in c..n {
                let q = round_half_away_f32_scalar(x[k] * inv_dyn).clamp(-128.0, 127.0) as i8;
                dst[k] = q as u8;
            }
        }
    }

    pub(crate) fn dequant_o8_into(
        raw: &[u8],
        scales: &[f32],
        fallback: f32,
        per_ch: bool,
        inv_ratio: f32,
        dst: &mut [f32],
    ) {
        let lim = dst.len();
        assert!(raw.len() >= lim && (!per_ch || scales.len() >= lim));
        // SAFETY: NEON is mandatory on aarch64; `c + 8 <= lim`.
        unsafe {
            let vinv = vdupq_n_f32(inv_ratio);
            let vfb = vdupq_n_f32(fallback);
            let mut c = 0usize;
            while c + 8 <= lim {
                let b8 = vreinterpret_s8_u8(vld1_u8(raw.as_ptr().add(c)));
                let b16 = vmovl_s8(b8);
                let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b16)));
                let f1 = vcvtq_f32_s32(vmovl_high_s16(b16));
                let (s0, s1) = if per_ch {
                    (
                        vmulq_f32(vld1q_f32(scales.as_ptr().add(c)), vinv),
                        vmulq_f32(vld1q_f32(scales.as_ptr().add(c + 4)), vinv),
                    )
                } else {
                    (vfb, vfb)
                };
                vst1q_f32(dst.as_mut_ptr().add(c), vmulq_f32(f0, s0));
                vst1q_f32(dst.as_mut_ptr().add(c + 4), vmulq_f32(f1, s1));
                c += 8;
            }
            for k in c..lim {
                let sc = if per_ch {
                    scales[k] * inv_ratio
                } else {
                    fallback
                };
                dst[k] = f32::from(raw[k] as i8) * sc;
            }
        }
    }

    pub(crate) fn fwht_block_inplace(blk: &mut [f32]) {
        let b = blk.len();
        debug_assert!(b >= 2 && b.is_power_of_two());
        if b < 4 {
            scalar::fwht_block_inplace(blk);
            return;
        }
        let scale = 1.0f32 / (b as f32).sqrt();
        // SAFETY: NEON is mandatory on aarch64; `b` is a power of two >= 4.
        unsafe {
            let vscale = vdupq_n_f32(scale);
            let ptr = blk.as_mut_ptr();
            for chunk in blk.as_chunks_mut::<4>().0 {
                let a = chunk[0];
                let c = chunk[1];
                let d = chunk[2];
                let e = chunk[3];
                let u0 = a + c;
                let u1 = a - c;
                let u2 = d + e;
                let u3 = d - e;
                chunk[0] = u0 + u2;
                chunk[1] = u1 + u3;
                chunk[2] = u0 - u2;
                chunk[3] = u1 - u3;
            }
            if b == 4 {
                let v = vmulq_f32(vld1q_f32(ptr), vscale);
                vst1q_f32(ptr, v);
                return;
            }
            let mut h = 4usize;
            while h < b {
                let last = (h << 1) == b;
                let mut base = 0usize;
                while base < b {
                    let mut j = 0usize;
                    while j < h {
                        let u = vld1q_f32(ptr.add(base + j));
                        let w = vld1q_f32(ptr.add(base + h + j));
                        let mut sum = vaddq_f32(u, w);
                        let mut dif = vsubq_f32(u, w);
                        if last {
                            sum = vmulq_f32(sum, vscale);
                            dif = vmulq_f32(dif, vscale);
                        }
                        vst1q_f32(ptr.add(base + j), sum);
                        vst1q_f32(ptr.add(base + h + j), dif);
                        j += 4;
                    }
                    base += h << 1;
                }
                h <<= 1;
            }
        }
    }

    pub(crate) fn mul_inplace(x: &mut [f32], s: &[f32]) {
        let n = x.len().min(s.len());
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n`.
        unsafe {
            let mut i = 0usize;
            while i + 4 <= n {
                let vx = vld1q_f32(x.as_ptr().add(i));
                let vs = vld1q_f32(s.as_ptr().add(i));
                vst1q_f32(x.as_mut_ptr().add(i), vmulq_f32(vx, vs));
                i += 4;
            }
            for k in i..n {
                x[k] *= s[k];
            }
        }
    }

    pub(crate) fn argmax_o16_into(
        raw: &[u8],
        n: usize,
        out_scales: &[f32],
        inv_ratio: f32,
    ) -> (usize, f32) {
        let per_ch = out_scales.len() >= n;
        let fallback = out_scales.first().copied().unwrap_or(1.0) * inv_ratio;
        let tiles = n.div_ceil(64);
        assert!(tiles.checked_mul(128).is_some_and(|need| raw.len() >= need));
        // SAFETY: NEON is mandatory on aarch64; bounds checked per tile.
        unsafe {
            let vinv = vdupq_n_f32(inv_ratio);
            let vfb = vdupq_n_f32(fallback);
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            let mut vbest = vdupq_n_f32(f32::NEG_INFINITY);
            for t in 0..tiles {
                let base = t * 128;
                let o0 = t * 64;
                let lim = 64usize.min(n - o0);
                let mut c = 0usize;
                while c + 8 <= lim {
                    let hi8 = vreinterpret_s8_u8(vld1_u8(raw.as_ptr().add(base + c)));
                    let lo8 = vreinterpret_s8_u8(vld1_u8(raw.as_ptr().add(base + 64 + c)));
                    let hi16 = vmovl_s8(hi8);
                    let lo16 = vmovl_s8(lo8);
                    let v0 = vaddq_s32(
                        vshlq_n_s32::<8>(vmovl_s16(vget_low_s16(hi16))),
                        vmovl_s16(vget_low_s16(lo16)),
                    );
                    let v1 =
                        vaddq_s32(vshlq_n_s32::<8>(vmovl_high_s16(hi16)), vmovl_high_s16(lo16));
                    let f0 = vcvtq_f32_s32(v0);
                    let f1 = vcvtq_f32_s32(v1);
                    let (s0, s1) = if per_ch {
                        (
                            vmulq_f32(vld1q_f32(out_scales.as_ptr().add(o0 + c)), vinv),
                            vmulq_f32(vld1q_f32(out_scales.as_ptr().add(o0 + c + 4)), vinv),
                        )
                    } else {
                        (vfb, vfb)
                    };
                    let val0 = vmulq_f32(f0, s0);
                    let val1 = vmulq_f32(f1, s1);
                    let gt = vorrq_u32(vcgtq_f32(val0, vbest), vcgtq_f32(val1, vbest));
                    if vmaxvq_u32(gt) != 0 {
                        let mut vals = [0.0f32; 8];
                        vst1q_f32(vals.as_mut_ptr(), val0);
                        vst1q_f32(vals.as_mut_ptr().add(4), val1);
                        for (lane, &v) in vals.iter().enumerate() {
                            if v > best_v {
                                best_v = v;
                                best_i = o0 + c + lane;
                            }
                        }
                        vbest = vdupq_n_f32(best_v);
                    }
                    c += 8;
                }
                for k in c..lim {
                    let q = decode_a16_lane(raw[base + k], raw[base + 64 + k]);
                    let sc = if per_ch {
                        out_scales[o0 + k] * inv_ratio
                    } else {
                        fallback
                    };
                    let v = (q as f32) * sc;
                    if v > best_v {
                        best_v = v;
                        best_i = o0 + k;
                        vbest = vdupq_n_f32(best_v);
                    }
                }
            }
            (best_i, best_v)
        }
    }

    pub(crate) fn argmax_o8_into(
        raw: &[u8],
        n: usize,
        out_scales: &[f32],
        inv_ratio: f32,
    ) -> (usize, f32) {
        let len = n.min(raw.len());
        let per_ch = out_scales.len() >= len;
        let fallback = out_scales.first().copied().unwrap_or(1.0) * inv_ratio;
        // SAFETY: NEON is mandatory on aarch64; bounds checked via `i + 8 <= len`.
        unsafe {
            let vinv = vdupq_n_f32(inv_ratio);
            let vfb = vdupq_n_f32(fallback);
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            let mut vbest = vdupq_n_f32(f32::NEG_INFINITY);
            let mut i = 0usize;
            while i + 8 <= len {
                let s8 = vreinterpret_s8_u8(vld1_u8(raw.as_ptr().add(i)));
                let s16 = vmovl_s8(s8);
                let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
                let f1 = vcvtq_f32_s32(vmovl_high_s16(s16));
                let (s0, s1) = if per_ch {
                    (
                        vmulq_f32(vld1q_f32(out_scales.as_ptr().add(i)), vinv),
                        vmulq_f32(vld1q_f32(out_scales.as_ptr().add(i + 4)), vinv),
                    )
                } else {
                    (vfb, vfb)
                };
                let val0 = vmulq_f32(f0, s0);
                let val1 = vmulq_f32(f1, s1);
                let gt = vorrq_u32(vcgtq_f32(val0, vbest), vcgtq_f32(val1, vbest));
                if vmaxvq_u32(gt) != 0 {
                    let mut vals = [0.0f32; 8];
                    vst1q_f32(vals.as_mut_ptr(), val0);
                    vst1q_f32(vals.as_mut_ptr().add(4), val1);
                    for (lane, &v) in vals.iter().enumerate() {
                        if v > best_v {
                            best_v = v;
                            best_i = i + lane;
                        }
                    }
                    vbest = vdupq_n_f32(best_v);
                }
                i += 8;
            }
            for k in i..len {
                let sc = if per_ch {
                    out_scales[k] * inv_ratio
                } else {
                    fallback
                };
                let v = f32::from(raw[k] as i8) * sc;
                if v > best_v {
                    best_v = v;
                    best_i = k;
                }
            }
            (best_i, best_v)
        }
    }

    pub(crate) fn decode_q8_row_scaled(src: &[u8], scale: f32, dst: &mut [f32]) {
        let n = src.len().min(dst.len());
        // SAFETY: NEON is mandatory on aarch64; `i + 8 <= n`.
        unsafe {
            let vs = vdupq_n_f32(scale);
            let mut i = 0usize;
            while i + 8 <= n {
                let b = vmovl_s8(vreinterpret_s8_u8(vld1_u8(src.as_ptr().add(i))));
                let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b)));
                let f1 = vcvtq_f32_s32(vmovl_high_s16(b));
                vst1q_f32(dst.as_mut_ptr().add(i), vmulq_f32(f0, vs));
                vst1q_f32(dst.as_mut_ptr().add(i + 4), vmulq_f32(f1, vs));
                i += 8;
            }
            for k in i..n {
                dst[k] = f32::from(src[k] as i8) * scale;
            }
        }
    }

    pub(crate) fn gdn_decay_read_row(row: &mut [f32], decay: f32, ki: f32, kv_mem: &mut [f32]) {
        let n = row.len().min(kv_mem.len());
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n`.
        unsafe {
            let vd = vdupq_n_f32(decay);
            let vk = vdupq_n_f32(ki);
            let mut i = 0usize;
            while i + 4 <= n {
                let s = vmulq_f32(vld1q_f32(row.as_ptr().add(i)), vd);
                vst1q_f32(row.as_mut_ptr().add(i), s);
                let m = vld1q_f32(kv_mem.as_ptr().add(i));
                vst1q_f32(kv_mem.as_mut_ptr().add(i), vaddq_f32(m, vmulq_f32(s, vk)));
                i += 4;
            }
            for k in i..n {
                let s = row[k] * decay;
                row[k] = s;
                kv_mem[k] += s * ki;
            }
        }
    }

    pub(crate) fn gdn_delta_read_row(
        row: &mut [f32],
        ki: f32,
        qi: f32,
        kv_mem: &[f32],
        y_head: &mut [f32],
    ) {
        let n = row.len().min(kv_mem.len()).min(y_head.len());
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n`.
        unsafe {
            let vk = vdupq_n_f32(ki);
            let vq = vdupq_n_f32(qi);
            let mut i = 0usize;
            while i + 4 <= n {
                let r = vld1q_f32(row.as_ptr().add(i));
                let m = vld1q_f32(kv_mem.as_ptr().add(i));
                let s = vaddq_f32(r, vmulq_f32(vk, m));
                vst1q_f32(row.as_mut_ptr().add(i), s);
                let y = vld1q_f32(y_head.as_ptr().add(i));
                vst1q_f32(y_head.as_mut_ptr().add(i), vaddq_f32(y, vmulq_f32(s, vq)));
                i += 4;
            }
            for k in i..n {
                let s = row[k] + ki * kv_mem[k];
                row[k] = s;
                y_head[k] += s * qi;
            }
        }
    }
}

// ============================================================================
// Runtime-Dispatched Public Crate Interface
// ============================================================================

macro_rules! dispatch {
    ($fn_name:ident ( $($arg:expr),* $(,)? )) => {{
        match simd_level() {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => {
                // SAFETY: `simd_level()` verified AVX2 + AVX-512F/DQ/BW/VL via `has_avx512_support()`.
                unsafe { avx512::$fn_name($($arg),*) }
            }
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 => {
                // SAFETY: `simd_level()` verified AVX2 via `is_x86_feature_detected!`.
                unsafe { avx2::$fn_name($($arg),*) }
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            SimdLevel::Neon => neon::$fn_name($($arg),*),
            SimdLevel::Scalar => scalar::$fn_name($($arg),*),
        }
    }};
}

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    dispatch!(dot_f32(a, b))
}

#[inline]
pub(crate) fn dot4_f32(q: &[f32], k0: &[f32], k1: &[f32], k2: &[f32], k3: &[f32]) -> [f32; 4] {
    dispatch!(dot4_f32(q, k0, k1, k2, k3))
}

/// [`dot4_f32`] for four query vectors against the same four keys: `out[r] ==
/// dot4_f32(qs[r], k0, k1, k2, k3)` bit for bit whenever the result is not NaN; a NaN result is
/// NaN on both paths, but its bit pattern is not guaranteed to match. On AVX-512 with a length
/// that is a multiple of 16, it loads each key chunk once for all four queries and runs the 16
/// final reductions side by side with the same pairings as the scalar reduction tree.
#[inline]
pub(crate) fn dot4x4_f32(
    qs: [&[f32]; 4],
    k0: &[f32],
    k1: &[f32],
    k2: &[f32],
    k3: &[f32],
) -> [[f32; 4]; 4] {
    #[cfg(target_arch = "x86_64")]
    if simd_level() == SimdLevel::Avx512 {
        // SAFETY: `simd_level()` verified AVX2 + AVX-512F/DQ/BW/VL via `has_avx512_support()`.
        return unsafe { avx512::dot4x4_f32(qs, k0, k1, k2, k3) };
    }
    qs.map(|q| dot4_f32(q, k0, k1, k2, k3))
}

#[inline]
pub(crate) fn sum_sq_f32(x: &[f32]) -> f32 {
    dispatch!(sum_sq_f32(x))
}

#[inline]
pub(crate) fn rms_norm_into(x: &[f32], gamma: &[f32], eps: f32, dst: &mut [f32]) {
    let ms = sum_sq_f32(x) / (x.len() as f32);
    let inv = 1.0 / (ms + eps).sqrt();
    dispatch!(rms_scale_into(x, gamma, inv, dst));
}

#[inline]
pub(crate) fn rms_norm_add_into(x: &[f32], gamma: &[f32], eps: f32, acc: &mut [f32]) {
    let ms = sum_sq_f32(x) / (x.len() as f32);
    let inv = 1.0 / (ms + eps).sqrt();
    dispatch!(rms_scale_add_into(x, gamma, inv, acc));
}

#[inline]
pub(crate) fn rms_norm_heads_inplace(x: &mut [f32], gamma: &[f32], eps: f32) {
    let hd = gamma.len();
    for head in x.chunks_exact_mut(hd) {
        let ms = sum_sq_f32(head) / (hd as f32);
        let inv = 1.0 / (ms + eps).sqrt();
        dispatch!(rms_scale_inplace(head, gamma, inv));
    }
}

#[inline]
pub(crate) fn v_norm_heads_inplace(x: &mut [f32], head_dim: usize, eps: f32) {
    for head in x.chunks_exact_mut(head_dim) {
        let ms = sum_sq_f32(head) / (head_dim as f32);
        let inv = 1.0 / (ms + eps).sqrt();
        dispatch!(scale_inplace(head, inv));
    }
}

#[inline]
pub(crate) fn scale_inplace(x: &mut [f32], scale: f32) {
    dispatch!(scale_inplace(x, scale));
}

#[inline]
pub(crate) fn add_inplace(dst: &mut [f32], src: &[f32]) {
    dispatch!(add_inplace(dst, src));
}

#[inline]
pub(crate) fn rope_apply_inplace(
    x: &mut [f32],
    head_dim: usize,
    pair_stride: usize,
    rot_pairs: usize,
    cos: &[f32],
    sin: &[f32],
) {
    if rot_pairs == 0 {
        return;
    }
    for head in x.chunks_exact_mut(head_dim) {
        dispatch!(rope_apply_head(head, pair_stride, rot_pairs, cos, sin));
    }
}

#[inline]
pub(crate) fn softmax_exp_sum_inplace(scores: &mut [f32], max_s: f32) -> f64 {
    dispatch!(softmax_exp_sum_inplace(scores, max_s))
}

#[inline]
pub(crate) fn axpy_pv_into(weights: &[f32], v_rows: &[f32], head_dim: usize, dst: &mut [f32]) {
    dispatch!(axpy_pv_into(weights, v_rows, head_dim, dst));
}

/// `acc[d] += w_t * v_t[d]` for every weight `w_t` in order, with `v_t` the `t`-th `head_dim`-wide
/// row of `v_rows`. Every SIMD level of [`axpy_pv_into`] computes each output lane as the same
/// sequence of a multiply and then an add per key, starting from zero. Starting from a zeroed
/// `acc` and calling this on consecutive key ranges therefore gives bit-identical results, so
/// callers can split the key loop into tiles. This holds for every non-NaN result; a lane whose
/// result is NaN is NaN on both paths, but its bit pattern (payload, sign, quiet or signaling) is
/// not guaranteed to match, since Rust leaves NaN bit patterns unspecified.
#[inline]
pub(crate) fn axpy_pv_accumulate(
    weights: &[f32],
    v_rows: &[f32],
    head_dim: usize,
    acc: &mut [f32],
) {
    dispatch!(axpy_pv_accumulate(weights, v_rows, head_dim, acc));
}

/// `L` lanes of [`axpy_pv_accumulate`] starting at `d`, kept in registers across the key loop.
#[inline(always)]
fn pv_accumulate_lanes<const L: usize>(
    weights: &[f32],
    v_rows: &[f32],
    head_dim: usize,
    d: usize,
    acc: &mut [f32],
) {
    let mut a: [f32; L] = acc[d..d + L].try_into().expect("L-wide slice");
    for (t, &w) in weights.iter().enumerate() {
        let v: &[f32; L] = v_rows[t * head_dim + d..t * head_dim + d + L]
            .try_into()
            .expect("L-wide slice");
        for i in 0..L {
            a[i] += w * v[i];
        }
    }
    acc[d..d + L].copy_from_slice(&a);
}

/// Shared body of every SIMD level of [`axpy_pv_accumulate`]: plain multiply-then-add per lane
/// (Rust never fuses these), compiled with each level's target features.
#[inline(always)]
fn pv_accumulate_body(weights: &[f32], v_rows: &[f32], head_dim: usize, acc: &mut [f32]) {
    assert!(
        weights
            .len()
            .checked_mul(head_dim)
            .is_some_and(|need| v_rows.len() >= need)
            && acc.len() >= head_dim
    );
    let mut d = 0usize;
    while d + 128 <= head_dim {
        pv_accumulate_lanes::<128>(weights, v_rows, head_dim, d, acc);
        d += 128;
    }
    while d + 32 <= head_dim {
        pv_accumulate_lanes::<32>(weights, v_rows, head_dim, d, acc);
        d += 32;
    }
    while d < head_dim {
        let mut a = acc[d];
        for (t, &w) in weights.iter().enumerate() {
            a += w * v_rows[t * head_dim + d];
        }
        acc[d] = a;
        d += 1;
    }
}

/// Apply SiLU to each value using the same portable exponential as the scalar path.
#[inline]
pub(crate) fn silu_inplace(x: &mut [f32]) {
    dispatch!(silu_inplace(x));
}

#[inline]
pub(crate) fn silu_mul_into(gate: &[f32], up: &[f32], dst: &mut [f32]) {
    dispatch!(silu_mul_into(gate, up, dst));
}

#[inline]
pub(crate) fn gelu_mul_into(gate: &[f32], up: &[f32], dst: &mut [f32]) {
    dispatch!(gelu_mul_into(gate, up, dst));
}

#[inline]
pub(crate) fn gelu_mul_inplace(gate_dst: &mut [f32], up: &[f32]) {
    dispatch!(gelu_mul_inplace(gate_dst, up));
}

#[inline]
pub(crate) fn amax_and_sum_sq_f64(x: &[f32]) -> (f32, f64) {
    dispatch!(amax_and_sum_sq_f64(x))
}

#[inline]
pub(crate) fn quantize_a16_tiles_into(x: &[f32], inv_dyn: f32, dst: &mut [u8]) {
    dispatch!(quantize_a16_tiles_into(x, inv_dyn, dst));
}

#[inline]
pub(crate) fn dequant_o16_tile_into(
    hi: &[u8],
    lo: &[u8],
    scales: &[f32],
    fallback: f32,
    per_ch: bool,
    inv_ratio: f32,
    dst: &mut [f32],
) {
    dispatch!(dequant_o16_tile_into(
        hi, lo, scales, fallback, per_ch, inv_ratio, dst
    ));
}

#[inline]
pub(crate) fn amax_f32(x: &[f32]) -> f32 {
    dispatch!(amax_f32(x))
}

#[inline]
pub(crate) fn quantize_a8_into(x: &[f32], inv_dyn: f32, dst: &mut [u8]) {
    dispatch!(quantize_a8_into(x, inv_dyn, dst));
}

#[inline]
pub(crate) fn dequant_o8_into(
    raw: &[u8],
    scales: &[f32],
    fallback: f32,
    per_ch: bool,
    inv_ratio: f32,
    dst: &mut [f32],
) {
    dispatch!(dequant_o8_into(
        raw, scales, fallback, per_ch, inv_ratio, dst
    ));
}

#[inline]
pub(crate) fn fwht_block_inplace(blk: &mut [f32]) {
    dispatch!(fwht_block_inplace(blk));
}

#[inline]
pub(crate) fn mul_inplace(x: &mut [f32], s: &[f32]) {
    dispatch!(mul_inplace(x, s));
}

#[inline]
pub(crate) fn argmax_o16_into(
    raw: &[u8],
    n: usize,
    out_scales: &[f32],
    inv_ratio: f32,
) -> (usize, f32) {
    dispatch!(argmax_o16_into(raw, n, out_scales, inv_ratio))
}

#[inline]
pub(crate) fn argmax_o8_into(
    raw: &[u8],
    n: usize,
    out_scales: &[f32],
    inv_ratio: f32,
) -> (usize, f32) {
    dispatch!(argmax_o8_into(raw, n, out_scales, inv_ratio))
}

#[inline]
pub(crate) fn decode_q8_row_scaled(src: &[u8], scale: f32, dst: &mut [f32]) {
    dispatch!(decode_q8_row_scaled(src, scale, dst));
}

#[inline]
pub(crate) fn gdn_decay_read_row(row: &mut [f32], decay: f32, ki: f32, kv_mem: &mut [f32]) {
    dispatch!(gdn_decay_read_row(row, decay, ki, kv_mem));
}

#[inline]
pub(crate) fn gdn_delta_read_row(
    row: &mut [f32],
    ki: f32,
    qi: f32,
    kv_mem: &[f32],
    y_head: &mut [f32],
) {
    dispatch!(gdn_delta_read_row(row, ki, qi, kv_mem, y_head));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_o8_bit_exact_across_simd_levels() {
        let mut raw = vec![0u8; 533];
        let mut scales = vec![0.0f32; 533];
        for i in 0..533 {
            let q = ((i * 73 + 19) % 255) as i32 - 127;
            raw[i] = (q as i8) as u8;
            scales[i] = 0.01 + ((i * 37) % 100) as f32 * 0.002;
        }
        // Put high padding value beyond logical `n = 517` to verify `n` truncation!
        raw[520] = 127u8;
        scales[520] = 999.0;
        let ref_per = scalar::argmax_o8_into(&raw, 517, &scales[..517], 0.25);
        let ref_one = scalar::argmax_o8_into(&raw, 517, &[0.125], 0.25);
        assert!(ref_per.0 < 517 && ref_one.0 < 517);
        let d_per = argmax_o8_into(&raw, 517, &scales[..517], 0.25);
        let d_one = argmax_o8_into(&raw, 517, &[0.125], 0.25);
        assert_eq!(d_per.0, ref_per.0);
        assert_eq!(d_per.1.to_bits(), ref_per.1.to_bits());
        assert_eq!(d_one.0, ref_one.0);
        assert_eq!(d_one.1.to_bits(), ref_one.1.to_bits());
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe {
                    let a_per = avx2::argmax_o8_into(&raw, 517, &scales[..517], 0.25);
                    let a_one = avx2::argmax_o8_into(&raw, 517, &[0.125], 0.25);
                    assert_eq!(a_per.0, ref_per.0);
                    assert_eq!(a_per.1.to_bits(), ref_per.1.to_bits());
                    assert_eq!(a_one.0, ref_one.0);
                    assert_eq!(a_one.1.to_bits(), ref_one.1.to_bits());
                }
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                unsafe {
                    let a_per = avx512::argmax_o8_into(&raw, 517, &scales[..517], 0.25);
                    let a_one = avx512::argmax_o8_into(&raw, 517, &[0.125], 0.25);
                    assert_eq!(a_per.0, ref_per.0);
                    assert_eq!(a_per.1.to_bits(), ref_per.1.to_bits());
                    assert_eq!(a_one.0, ref_one.0);
                    assert_eq!(a_one.1.to_bits(), ref_one.1.to_bits());
                }
            }
        }
    }

    #[test]
    fn fwht_block_and_mul_inplace_bit_exact_across_simd_levels() {
        for &b in &[2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048] {
            let input: Vec<f32> = (0..b)
                .map(|i| ((i as f32 * 0.3719).sin() * 7.5) - ((i as f32 * 0.113).cos() * 2.25))
                .collect();
            let mut ref_out = input.clone();
            with_simd_level(SimdLevel::Scalar, || fwht_block_inplace(&mut ref_out));
            for level in supported_simd_levels() {
                let mut got = input.clone();
                with_simd_level(level, || fwht_block_inplace(&mut got));
                for (k, (&a, &c)) in ref_out.iter().zip(got.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        c.to_bits(),
                        "fwht mismatch at b={b} level={level:?} idx={k}: {a} vs {c}"
                    );
                }
            }
        }
        let x0: Vec<f32> = (0..73).map(|i| (i as f32) * 0.125 - 4.0).collect();
        let s0: Vec<f32> = (0..73).map(|i| 0.5 + (i as f32) * 0.03125).collect();
        let mut ref_m = x0.clone();
        with_simd_level(SimdLevel::Scalar, || mul_inplace(&mut ref_m, &s0));
        for level in supported_simd_levels() {
            let mut got = x0.clone();
            with_simd_level(level, || mul_inplace(&mut got, &s0));
            assert_eq!(
                ref_m.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "mul_inplace mismatch for level={level:?}"
            );
        }
    }

    #[test]
    fn dot4x4_matches_dot4_for_each_query() {
        let bits = |x: &[f32; 4]| x.map(f32::to_bits);
        for level in supported_simd_levels() {
            with_simd_level(level, || {
                let mut seed = 11u64;
                for n in [16usize, 64, 80, 100, 128, 256, 7, 81] {
                    for _ in 0..20 {
                        let qs: Vec<Vec<f32>> =
                            (0..4).map(|_| make_vec(&mut seed, n, 2.0)).collect();
                        let ks: Vec<Vec<f32>> =
                            (0..4).map(|_| make_vec(&mut seed, n, 2.0)).collect();
                        let qr: [&[f32]; 4] = std::array::from_fn(|r| qs[r].as_slice());
                        let got = dot4x4_f32(qr, &ks[0], &ks[1], &ks[2], &ks[3]);
                        for r in 0..4 {
                            let want = dot4_f32(&qs[r], &ks[0], &ks[1], &ks[2], &ks[3]);
                            assert_eq!(bits(&got[r]), bits(&want), "{level:?} n {n} query {r}");
                        }
                    }
                }
            });
        }
    }

    /// At every SIMD level the host supports, the tiled accumulate gives the same bits as
    /// `axpy_pv_into` at that level, for any split of the keys into tiles.
    #[test]
    fn pv_accumulate_over_key_tiles_matches_axpy_pv_into() {
        let bits = |x: &[f32]| x.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        for level in supported_simd_levels() {
            with_simd_level(level, || {
                let mut seed = 7u64;
                for head_dim in [1usize, 8, 64, 80, 81, 128, 160, 256] {
                    for win in [1usize, 3, 4, 63, 64, 65, 200] {
                        let w = make_vec(&mut seed, win, 1.0);
                        let v = make_vec(&mut seed, win * head_dim, 3.0);
                        let mut want = vec![0.0f32; head_dim];
                        axpy_pv_into(&w, &v, head_dim, &mut want);
                        for tile in [1usize, 4, 7, 64, win] {
                            let mut got = vec![0.0f32; head_dim];
                            let mut t0 = 0;
                            while t0 < win {
                                let t1 = (t0 + tile).min(win);
                                axpy_pv_accumulate(
                                    &w[t0..t1],
                                    &v[t0 * head_dim..t1 * head_dim],
                                    head_dim,
                                    &mut got,
                                );
                                t0 = t1;
                            }
                            assert_eq!(
                                bits(&got),
                                bits(&want),
                                "{level:?} hd {head_dim} win {win} tile {tile}"
                            );
                        }
                    }
                }
            });
        }
    }

    /// `with_simd_level` reaches the dispatcher and restores the detected level afterwards.
    #[test]
    fn with_simd_level_forces_and_restores_the_level() {
        let native = simd_level();
        for level in supported_simd_levels() {
            with_simd_level(level, || assert_eq!(simd_level(), level));
            assert_eq!(simd_level(), native);
        }
    }

    fn lcg_f32(seed: &mut u64, scale: f32) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Shift by 32 (not 33) so bit 31 varies uniformly across negative and positive signs.
        let bits = ((*seed >> 32) as i32) as f32 / (i32::MAX as f32);
        bits * scale
    }

    fn make_vec(seed: &mut u64, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| lcg_f32(seed, scale)).collect()
    }

    fn assert_bits_eq(a: &[f32], b: &[f32], label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: len mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            if x.is_nan() && y.is_nan() {
                continue;
            }
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}[{i}]: {x} ({:#010x}) != {y} ({:#010x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    #[test]
    fn all_simd_kernels_match_scalar_bit_exact_across_lengths_and_edges() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for &n in &[
            0usize, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 129, 256, 512,
        ] {
            let mut a = make_vec(&mut seed, n, 12.0);
            let b = make_vec(&mut seed, n, 12.0);
            let k1 = make_vec(&mut seed, n, 12.0);
            let k2 = make_vec(&mut seed, n, 12.0);
            let k3 = make_vec(&mut seed, n, 12.0);
            if n >= 6 {
                a[0] = -0.0;
                a[1] = 0.5;
                a[2] = -0.5;
                a[3] = 0.499_999_97;
                a[4] = 32_638.5;
                a[5] = -32_768.0;
            }

            // 1. dot & dot4 & sum_sq
            assert_eq!(
                dot_f32(&a, &b).to_bits(),
                scalar::dot_f32(&a, &b).to_bits(),
                "dot n={n}"
            );
            let d4 = dot4_f32(&a, &b, &k1, &k2, &k3);
            let d4_ref = scalar::dot4_f32(&a, &b, &k1, &k2, &k3);
            assert_bits_eq(&d4, &d4_ref, "dot4");
            assert_eq!(
                sum_sq_f32(&a).to_bits(),
                scalar::sum_sq_f32(&a).to_bits(),
                "sum_sq n={n}"
            );

            // 2. rms_norm_into & rms_norm_add_into
            if n > 0 {
                let mut d_simd = vec![0.0f32; n];
                let mut d_ref = vec![0.0f32; n];
                rms_norm_into(&a, &b, 1e-6, &mut d_simd);
                let ms = scalar::sum_sq_f32(&a) / (n as f32);
                let inv = 1.0 / (ms + 1e-6).sqrt();
                scalar::rms_scale_into(&a, &b, inv, &mut d_ref);
                assert_bits_eq(&d_simd, &d_ref, "rms_norm_into");

                let mut acc_s = k1.clone();
                let mut acc_r = k1.clone();
                rms_norm_add_into(&a, &b, 1e-6, &mut acc_s);
                scalar::rms_scale_add_into(&a, &b, inv, &mut acc_r);
                assert_bits_eq(&acc_s, &acc_r, "rms_norm_add_into");
            }

            // 3. silu_mul & gelu_mul (including exact portable_exp_f32 thresholds, Inf, -0.0, NaN)
            let mut g_edge = a.clone();
            if n >= 15 {
                g_edge[0] = 120.0;
                g_edge[1] = -120.0;
                g_edge[2] = 0.0;
                g_edge[3] = -0.0;
                g_edge[4] = f32::NAN;
                g_edge[5] = f32::INFINITY;
                g_edge[6] = f32::NEG_INFINITY;
                g_edge[7] = -88.722_84_f32;
                g_edge[8] = (-88.722_84_f32).next_up();
                g_edge[9] = (-88.722_84_f32).next_down();
                g_edge[10] = 103.972_084_f32;
                g_edge[11] = 103.972_084_f32.next_up();
                g_edge[12] = 103.972_084_f32.next_down();
                g_edge[13] = 4.97;
                g_edge[14] = -4.97;
            } else if n >= 4 {
                g_edge[0] = -88.722_84_f32;
                g_edge[1] = 103.972_084_f32;
                g_edge[2] = -0.0;
                g_edge[3] = f32::NAN;
            }
            let mut sm_s = vec![0.0f32; n];
            let mut sm_r = vec![0.0f32; n];
            silu_mul_into(&g_edge, &b, &mut sm_s);
            scalar::silu_mul_into(&g_edge, &b, &mut sm_r);
            assert_bits_eq(&sm_s, &sm_r, "silu_mul_into");

            let mut si_s = g_edge.clone();
            let mut si_r = g_edge.clone();
            silu_inplace(&mut si_s);
            scalar::silu_inplace(&mut si_r);
            assert_bits_eq(&si_s, &si_r, "silu_inplace");

            let mut gm_s = vec![0.0f32; n];
            let mut gm_r = vec![0.0f32; n];
            gelu_mul_into(&g_edge, &b, &mut gm_s);
            scalar::gelu_mul_into(&g_edge, &b, &mut gm_r);
            assert_bits_eq(&gm_s, &gm_r, "gelu_mul_into");

            let mut gmi_s = g_edge.clone();
            let mut gmi_r = g_edge.clone();
            gelu_mul_inplace(&mut gmi_s, &b);
            scalar::gelu_mul_inplace(&mut gmi_r, &b);
            assert_bits_eq(&gmi_s, &gmi_r, "gelu_mul_inplace");

            // 4. softmax_exp_sum_inplace (including exact 0, deep negative, subnormal, NaN)
            if n > 0 {
                let mut sc_s = make_vec(&mut seed, n, 40.0);
                let max_s = sc_s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                if n >= 4 {
                    sc_s[0] = max_s;
                    sc_s[1] = max_s - 720.0; // subnormal path
                    sc_s[2] = max_s - 800.0; // underflow to 0
                }
                let mut sc_r = sc_s.clone();
                let sum_s = softmax_exp_sum_inplace(&mut sc_s, max_s);
                let sum_r = scalar::softmax_exp_sum_inplace(&mut sc_r, max_s);
                assert_eq!(sum_s.to_bits(), sum_r.to_bits(), "softmax sum n={n}");
                assert_bits_eq(&sc_s, &sc_r, "softmax scores");
            }

            // 5. amax_and_sum_sq_f64 & quantize_a16_tiles_into & dequant & argmax
            let (am_s, ss_s) = amax_and_sum_sq_f64(&a);
            let (am_r, ss_r) = scalar::amax_and_sum_sq_f64(&a);
            assert_eq!(am_s.to_bits(), am_r.to_bits(), "amax n={n}");
            assert_eq!(ss_s.to_bits(), ss_r.to_bits(), "sum_sq_f64 n={n}");

            if n > 0 {
                let mut a_q = a.clone();
                if n >= 16 {
                    a_q[0] = 100.0;
                    a_q[6] = f32::NAN;
                    a_q[7] = f32::INFINITY;
                    a_q[8] = f32::from_bits(0x7f80_0001); // signaling NaN
                    a_q[9] = f32::NEG_INFINITY;
                    a_q[10] = f32::from_bits(1); // smallest positive subnormal
                    a_q[11] = f32::from_bits(0x8000_0001); // smallest negative subnormal
                } else if n >= 9 {
                    a_q[6] = f32::NAN;
                    a_q[7] = f32::INFINITY;
                    a_q[8] = f32::NEG_INFINITY;
                }
                let (am_n_s, ss_n_s) = amax_and_sum_sq_f64(&a_q);
                let (am_n_r, ss_n_r) = scalar::amax_and_sum_sq_f64(&a_q);
                assert_eq!(am_n_s.to_bits(), am_n_r.to_bits(), "amax edge n={n}");
                assert_eq!(
                    ss_n_s.is_nan(),
                    ss_n_r.is_nan(),
                    "sum_sq_f64 nan edge n={n}"
                );
                let tiles = n.div_ceil(64);
                let mut q_s = vec![0xAAu8; tiles * 128];
                let mut q_r = vec![0xAAu8; tiles * 128];
                quantize_a16_tiles_into(&a_q, 1.0, &mut q_s);
                scalar::quantize_a16_tiles_into(&a_q, 1.0, &mut q_r);
                assert_eq!(q_s, q_r, "quantize_a16 n={n}");

                let mut dq_s = vec![0.0f32; n.min(64)];
                let mut dq_r = vec![0.0f32; n.min(64)];
                let lim = dq_s.len();
                dequant_o16_tile_into(
                    &q_s[..lim],
                    &q_s[64..64 + lim],
                    &b[..lim],
                    1.0,
                    true,
                    0.25,
                    &mut dq_s,
                );
                scalar::dequant_o16_tile_into(
                    &q_s[..lim],
                    &q_s[64..64 + lim],
                    &b[..lim],
                    1.0,
                    true,
                    0.25,
                    &mut dq_r,
                );
                assert_bits_eq(&dq_s, &dq_r, "dequant_o16");

                let amax_o_s = argmax_o16_into(&q_s, n, &b, 0.25);
                let amax_o_r = scalar::argmax_o16_into(&q_s, n, &b, 0.25);
                assert_eq!(amax_o_s.0, amax_o_r.0, "argmax_o16 idx n={n}");
                assert_eq!(
                    amax_o_s.1.to_bits(),
                    amax_o_r.1.to_bits(),
                    "argmax_o16 val n={n}"
                );

                let src_u8: Vec<u8> = (0..n).map(|k| (k as u8).wrapping_mul(37)).collect();
                let mut q8_s = vec![0.0f32; n];
                let mut q8_r = vec![0.0f32; n];
                decode_q8_row_scaled(&src_u8, 0.125, &mut q8_s);
                scalar::decode_q8_row_scaled(&src_u8, 0.125, &mut q8_r);
                assert_bits_eq(&q8_s, &q8_r, "decode_q8_row_scaled");
            }

            // 6. GDN row ops
            let mut r_s = a.clone();
            let mut r_r = a.clone();
            let mut m_s = b.clone();
            let mut m_r = b.clone();
            gdn_decay_read_row(&mut r_s, 0.91, 0.37, &mut m_s);
            scalar::gdn_decay_read_row(&mut r_r, 0.91, 0.37, &mut m_r);
            assert_bits_eq(&r_s, &r_r, "gdn_decay row");
            assert_bits_eq(&m_s, &m_r, "gdn_decay mem");

            let mut y_s = k1.clone();
            let mut y_r = k1.clone();
            gdn_delta_read_row(&mut r_s, 0.37, -0.42, &m_s, &mut y_s);
            scalar::gdn_delta_read_row(&mut r_r, 0.37, -0.42, &m_r, &mut y_r);
            assert_bits_eq(&r_s, &r_r, "gdn_delta row");
            assert_bits_eq(&y_s, &y_r, "gdn_delta y");
        }
    }

    #[test]
    fn rope_and_axpy_pv_match_scalar_bit_exact() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        for &(hd, pair_stride, rot_pairs) in &[
            (64usize, 32usize, 32usize),
            (128, 64, 64),
            (128, 32, 32), // Qwen3.5 partial RoPE
            (256, 128, 128),
            (512, 256, 64), // Gemma4 partial RoPE
            (512, 256, 256),
            (72, 36, 30), // odd tail
        ] {
            let mut x_s = make_vec(&mut seed, hd * 4, 3.0);
            let mut x_r = x_s.clone();
            let cos = make_vec(&mut seed, rot_pairs, 1.0);
            let sin = make_vec(&mut seed, rot_pairs, 1.0);
            rope_apply_inplace(&mut x_s, hd, pair_stride, rot_pairs, &cos, &sin);
            for head in x_r.chunks_exact_mut(hd) {
                scalar::rope_apply_head(head, pair_stride, rot_pairs, &cos, &sin);
            }
            assert_bits_eq(&x_s, &x_r, "rope_apply_inplace");

            let win_len = 19;
            let weights = make_vec(&mut seed, win_len, 0.1);
            let v_rows = make_vec(&mut seed, win_len * hd, 2.0);
            let mut out_s = vec![0.0f32; hd];
            let mut out_r = vec![0.0f32; hd];
            axpy_pv_into(&weights, &v_rows, hd, &mut out_s);
            scalar::axpy_pv_into(&weights, &v_rows, hd, &mut out_r);
            assert_bits_eq(&out_s, &out_r, "axpy_pv_into");
        }
    }

    #[test]
    fn round_half_away_matches_f32_round_exhaustively_around_a16_boundaries() {
        for q in -32_770i32..=32_770i32 {
            let base = q as f32;
            for delta in [-0.5f32, -0.499_999_97, -0.25, 0.0, 0.25, 0.499_999_97, 0.5] {
                let x = base + delta;
                assert_eq!(
                    round_half_away_f32_scalar(x).clamp(A16_MIN_F32, A16_MAX_F32) as i32,
                    x.round().clamp(A16_MIN_F32, A16_MAX_F32) as i32,
                    "round mismatch at x={x}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_avx2_and_avx512_match_scalar_bit_exact() {
        let mut seed = 0x55aa_1357_2468_ace0u64;
        let mut a = make_vec(&mut seed, 517, 10.0);
        let b = make_vec(&mut seed, 517, 10.0);
        let k1 = make_vec(&mut seed, 517, 10.0);
        let k2 = make_vec(&mut seed, 517, 10.0);
        let k3 = make_vec(&mut seed, 517, 10.0);
        a[0] = -0.0;
        a[1] = 0.5;
        a[2] = -0.5;
        a[3] = 32_638.5;
        a[4] = -32_768.0;

        let mut g_edge = a.clone();
        g_edge[0] = -88.722_84_f32;
        g_edge[1] = (-88.722_84_f32).next_up();
        g_edge[2] = (-88.722_84_f32).next_down();
        g_edge[3] = 103.972_084_f32;
        g_edge[4] = 103.972_084_f32.next_up();
        g_edge[5] = 103.972_084_f32.next_down();
        g_edge[6] = f32::NAN;
        g_edge[7] = f32::INFINITY;
        g_edge[8] = f32::NEG_INFINITY;
        g_edge[9] = -0.0;

        let mut a_q = a.clone();
        a_q[7] = f32::NAN;
        a_q[8] = f32::INFINITY;
        a_q[9] = f32::NEG_INFINITY;

        let weights = make_vec(&mut seed, 37, 0.05);
        let v_rows = make_vec(&mut seed, 37 * 512, 2.0);
        let mut scores_ref = make_vec(&mut seed, 131, 30.0);
        let max_s = scores_ref.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        scores_ref[0] = max_s;
        scores_ref[5] = max_s - 725.0;
        scores_ref[6] = max_s - 708.0;
        scores_ref[7] = max_s - 800.0;

        let rope_init = make_vec(&mut seed, 136, 2.0);
        let cos = make_vec(&mut seed, 60, 1.0);
        let sin = make_vec(&mut seed, 60, 1.0);
        let q8_src: Vec<u8> = (0..517).map(|i| (i as u8).wrapping_mul(41)).collect();

        let dot_ref = scalar::dot_f32(&a, &b);
        let d4_ref = scalar::dot4_f32(&a, &b, &k1, &k2, &k3);
        let ss_ref = scalar::sum_sq_f32(&a);
        let inv_ref = 1.0 / (ss_ref / (a.len() as f32) + 1e-6).sqrt();
        let mut rms_into_ref = vec![0.0f32; a.len()];
        scalar::rms_scale_into(&a, &b, inv_ref, &mut rms_into_ref);
        let mut rms_add_ref = k1.clone();
        scalar::rms_scale_add_into(&a, &b, inv_ref, &mut rms_add_ref);
        let mut rms_ip_ref = a.clone();
        scalar::rms_scale_inplace(&mut rms_ip_ref, &b, inv_ref);
        let mut sc_ip_ref = a.clone();
        scalar::scale_inplace(&mut sc_ip_ref, 0.375);
        let mut add_ip_ref = a.clone();
        scalar::add_inplace(&mut add_ip_ref, &b);
        let mut rope_ref = rope_init.clone();
        scalar::rope_apply_head(&mut rope_ref, 68, 60, &cos, &sin);
        let (am_ref, s64_ref) = scalar::amax_and_sum_sq_f64(&a);
        let (am_q_ref, _) = scalar::amax_and_sum_sq_f64(&a_q);
        let mut sm_ref = vec![0.0f32; a.len()];
        scalar::silu_mul_into(&g_edge, &b, &mut sm_ref);
        let mut gm_ref = vec![0.0f32; a.len()];
        scalar::gelu_mul_into(&g_edge, &b, &mut gm_ref);
        let mut gmi_ref = g_edge.clone();
        scalar::gelu_mul_inplace(&mut gmi_ref, &b);
        let mut pv_ref = vec![0.0f32; 512];
        scalar::axpy_pv_into(&weights, &v_rows, 512, &mut pv_ref);
        let mut sc_ref = scores_ref.clone();
        let sum_ref = scalar::softmax_exp_sum_inplace(&mut sc_ref, max_s);
        let mut q_ref = vec![0u8; a.len().div_ceil(64) * 128];
        scalar::quantize_a16_tiles_into(&a_q, 1.0, &mut q_ref);
        let mut dq_ref = vec![0.0f32; 61];
        scalar::dequant_o16_tile_into(
            &q_ref[..61],
            &q_ref[64..125],
            &b[..61],
            1.0,
            true,
            0.25,
            &mut dq_ref,
        );
        let arg_ref = scalar::argmax_o16_into(&q_ref, a.len(), &b, 0.25);
        let mut q8_ref = vec![0.0f32; 517];
        scalar::decode_q8_row_scaled(&q8_src, 0.125, &mut q8_ref);
        let mut gdn_r_ref = a.clone();
        let mut gdn_m_ref = b.clone();
        scalar::gdn_decay_read_row(&mut gdn_r_ref, 0.91, 0.37, &mut gdn_m_ref);
        let mut gdn_y_ref = k1.clone();
        scalar::gdn_delta_read_row(&mut gdn_r_ref, 0.37, -0.42, &gdn_m_ref, &mut gdn_y_ref);

        if std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                assert_eq!(avx2::dot_f32(&a, &b).to_bits(), dot_ref.to_bits());
                assert_bits_eq(&avx2::dot4_f32(&a, &b, &k1, &k2, &k3), &d4_ref, "avx2 dot4");
                let uneq_q = [1.0f32, 1.0, 1.0];
                let uneq_ref = scalar::dot4_f32(
                    &uneq_q,
                    &[2.0, 3.0, 4.0],
                    &[5.0],
                    &[6.0, 7.0],
                    &[8.0, 9.0, 10.0],
                );
                assert_bits_eq(
                    &avx2::dot4_f32(
                        &uneq_q,
                        &[2.0, 3.0, 4.0],
                        &[5.0],
                        &[6.0, 7.0],
                        &[8.0, 9.0, 10.0],
                    ),
                    &uneq_ref,
                    "avx2 dot4 unequal",
                );
                let mut snan_v = [0.0f32; 16];
                snan_v[0] = 100.0;
                snan_v[8] = f32::from_bits(0x7f80_0001);
                let (sn_am, sn_ss) = avx2::amax_and_sum_sq_f64(&snan_v);
                assert_eq!(sn_am.to_bits(), 100.0f32.to_bits());
                assert!(sn_ss.is_nan());
                assert_eq!(avx2::sum_sq_f32(&a).to_bits(), ss_ref.to_bits());
                let mut v = vec![0.0f32; a.len()];
                avx2::rms_scale_into(&a, &b, inv_ref, &mut v);
                assert_bits_eq(&v, &rms_into_ref, "avx2 rms_scale_into");
                let mut v = k1.clone();
                avx2::rms_scale_add_into(&a, &b, inv_ref, &mut v);
                assert_bits_eq(&v, &rms_add_ref, "avx2 rms_scale_add_into");
                let mut v = a.clone();
                avx2::rms_scale_inplace(&mut v, &b, inv_ref);
                assert_bits_eq(&v, &rms_ip_ref, "avx2 rms_scale_inplace");
                let mut v = a.clone();
                avx2::scale_inplace(&mut v, 0.375);
                assert_bits_eq(&v, &sc_ip_ref, "avx2 scale_inplace");
                let mut v = a.clone();
                avx2::add_inplace(&mut v, &b);
                assert_bits_eq(&v, &add_ip_ref, "avx2 add_inplace");
                let mut v = rope_init.clone();
                avx2::rope_apply_head(&mut v, 68, 60, &cos, &sin);
                assert_bits_eq(&v, &rope_ref, "avx2 rope");
                let (am, s64) = avx2::amax_and_sum_sq_f64(&a);
                assert_eq!(am.to_bits(), am_ref.to_bits());
                assert_eq!(s64.to_bits(), s64_ref.to_bits());
                let (am_q, _) = avx2::amax_and_sum_sq_f64(&a_q);
                assert_eq!(am_q.to_bits(), am_q_ref.to_bits());
                let mut sm = vec![0.0f32; a.len()];
                avx2::silu_mul_into(&g_edge, &b, &mut sm);
                assert_bits_eq(&sm, &sm_ref, "avx2 silu");
                let mut gm = vec![0.0f32; a.len()];
                avx2::gelu_mul_into(&g_edge, &b, &mut gm);
                assert_bits_eq(&gm, &gm_ref, "avx2 gelu");
                let mut gmi = g_edge.clone();
                avx2::gelu_mul_inplace(&mut gmi, &b);
                assert_bits_eq(&gmi, &gmi_ref, "avx2 gelu_inplace");
                let mut pv = vec![0.0f32; 512];
                avx2::axpy_pv_into(&weights, &v_rows, 512, &mut pv);
                assert_bits_eq(&pv, &pv_ref, "avx2 pv");
                let mut sc = scores_ref.clone();
                let sum = avx2::softmax_exp_sum_inplace(&mut sc, max_s);
                assert_eq!(sum.to_bits(), sum_ref.to_bits());
                assert_bits_eq(&sc, &sc_ref, "avx2 softmax");
                let mut q = vec![0u8; q_ref.len()];
                avx2::quantize_a16_tiles_into(&a_q, 1.0, &mut q);
                assert_eq!(q, q_ref);
                let mut dq = vec![0.0f32; 61];
                avx2::dequant_o16_tile_into(
                    &q[..61],
                    &q[64..125],
                    &b[..61],
                    1.0,
                    true,
                    0.25,
                    &mut dq,
                );
                assert_bits_eq(&dq, &dq_ref, "avx2 dequant_o16");
                let arg = avx2::argmax_o16_into(&q, a.len(), &b, 0.25);
                assert_eq!(arg.0, arg_ref.0);
                assert_eq!(arg.1.to_bits(), arg_ref.1.to_bits());
                let mut q8 = vec![0.0f32; 517];
                avx2::decode_q8_row_scaled(&q8_src, 0.125, &mut q8);
                assert_bits_eq(&q8, &q8_ref, "avx2 decode_q8");
                let mut gr = a.clone();
                let mut gm_row = b.clone();
                avx2::gdn_decay_read_row(&mut gr, 0.91, 0.37, &mut gm_row);
                let mut gy = k1.clone();
                avx2::gdn_delta_read_row(&mut gr, 0.37, -0.42, &gm_row, &mut gy);
                assert_bits_eq(&gr, &gdn_r_ref, "avx2 gdn_r");
                assert_bits_eq(&gm_row, &gdn_m_ref, "avx2 gdn_m");
                assert_bits_eq(&gy, &gdn_y_ref, "avx2 gdn_y");
            }
        }
        if has_avx512_support() {
            unsafe {
                assert_eq!(avx512::dot_f32(&a, &b).to_bits(), dot_ref.to_bits());
                assert_bits_eq(
                    &avx512::dot4_f32(&a, &b, &k1, &k2, &k3),
                    &d4_ref,
                    "avx512 dot4",
                );
                let uneq_q = [1.0f32, 1.0, 1.0];
                let uneq_ref = scalar::dot4_f32(
                    &uneq_q,
                    &[2.0, 3.0, 4.0],
                    &[5.0],
                    &[6.0, 7.0],
                    &[8.0, 9.0, 10.0],
                );
                assert_bits_eq(
                    &avx512::dot4_f32(
                        &uneq_q,
                        &[2.0, 3.0, 4.0],
                        &[5.0],
                        &[6.0, 7.0],
                        &[8.0, 9.0, 10.0],
                    ),
                    &uneq_ref,
                    "avx512 dot4 unequal",
                );
                let mut snan_v = [0.0f32; 16];
                snan_v[0] = 100.0;
                snan_v[8] = f32::from_bits(0x7f80_0001);
                let (sn_am, sn_ss) = avx512::amax_and_sum_sq_f64(&snan_v);
                assert_eq!(sn_am.to_bits(), 100.0f32.to_bits());
                assert!(sn_ss.is_nan());
                assert_eq!(avx512::sum_sq_f32(&a).to_bits(), ss_ref.to_bits());
                let mut v = vec![0.0f32; a.len()];
                avx512::rms_scale_into(&a, &b, inv_ref, &mut v);
                assert_bits_eq(&v, &rms_into_ref, "avx512 rms_scale_into");
                let mut v = k1.clone();
                avx512::rms_scale_add_into(&a, &b, inv_ref, &mut v);
                assert_bits_eq(&v, &rms_add_ref, "avx512 rms_scale_add_into");
                let mut v = a.clone();
                avx512::rms_scale_inplace(&mut v, &b, inv_ref);
                assert_bits_eq(&v, &rms_ip_ref, "avx512 rms_scale_inplace");
                let mut v = a.clone();
                avx512::scale_inplace(&mut v, 0.375);
                assert_bits_eq(&v, &sc_ip_ref, "avx512 scale_inplace");
                let mut v = a.clone();
                avx512::add_inplace(&mut v, &b);
                assert_bits_eq(&v, &add_ip_ref, "avx512 add_inplace");
                let mut v = rope_init.clone();
                avx512::rope_apply_head(&mut v, 68, 60, &cos, &sin);
                assert_bits_eq(&v, &rope_ref, "avx512 rope");
                let (am, s64) = avx512::amax_and_sum_sq_f64(&a);
                assert_eq!(am.to_bits(), am_ref.to_bits());
                assert_eq!(s64.to_bits(), s64_ref.to_bits());
                let (am_q, _) = avx512::amax_and_sum_sq_f64(&a_q);
                assert_eq!(am_q.to_bits(), am_q_ref.to_bits());
                let mut sm = vec![0.0f32; a.len()];
                avx512::silu_mul_into(&g_edge, &b, &mut sm);
                assert_bits_eq(&sm, &sm_ref, "avx512 silu");
                let mut gm = vec![0.0f32; a.len()];
                avx512::gelu_mul_into(&g_edge, &b, &mut gm);
                assert_bits_eq(&gm, &gm_ref, "avx512 gelu");
                let mut gmi = g_edge.clone();
                avx512::gelu_mul_inplace(&mut gmi, &b);
                assert_bits_eq(&gmi, &gmi_ref, "avx512 gelu_inplace");
                let mut pv = vec![0.0f32; 512];
                avx512::axpy_pv_into(&weights, &v_rows, 512, &mut pv);
                assert_bits_eq(&pv, &pv_ref, "avx512 pv");
                let mut sc = scores_ref.clone();
                let sum = avx512::softmax_exp_sum_inplace(&mut sc, max_s);
                assert_eq!(sum.to_bits(), sum_ref.to_bits());
                assert_bits_eq(&sc, &sc_ref, "avx512 softmax");
                let mut q = vec![0u8; q_ref.len()];
                avx512::quantize_a16_tiles_into(&a_q, 1.0, &mut q);
                assert_eq!(q, q_ref);
                let mut dq = vec![0.0f32; 61];
                avx512::dequant_o16_tile_into(
                    &q[..61],
                    &q[64..125],
                    &b[..61],
                    1.0,
                    true,
                    0.25,
                    &mut dq,
                );
                assert_bits_eq(&dq, &dq_ref, "avx512 dequant_o16");
                let arg = avx512::argmax_o16_into(&q, a.len(), &b, 0.25);
                assert_eq!(arg.0, arg_ref.0);
                assert_eq!(arg.1.to_bits(), arg_ref.1.to_bits());
                let mut q8 = vec![0.0f32; 517];
                avx512::decode_q8_row_scaled(&q8_src, 0.125, &mut q8);
                assert_bits_eq(&q8, &q8_ref, "avx512 decode_q8");
                let mut gr = a.clone();
                let mut gm_row = b.clone();
                avx512::gdn_decay_read_row(&mut gr, 0.91, 0.37, &mut gm_row);
                let mut gy = k1.clone();
                avx512::gdn_delta_read_row(&mut gr, 0.37, -0.42, &gm_row, &mut gy);
                assert_bits_eq(&gr, &gdn_r_ref, "avx512 gdn_r");
                assert_bits_eq(&gm_row, &gdn_m_ref, "avx512 gdn_m");
                assert_bits_eq(&gy, &gdn_y_ref, "avx512 gdn_y");
            }
        }
    }

    #[test]
    fn host_pool_parallel_chunks_reentrancy_and_panic_propagation() {
        // 1. Disjoint mutable chunks + nested re-entrant call must complete without deadlock.
        let mut buf = vec![0usize; 128];
        let lens = [17usize, 31, 19, 13, 23, 25];
        parallel_for_chunks_mut(&mut buf, &lens, 8, |ci, sub| {
            let mut inner = vec![0usize; sub.len()];
            let inner_lens = [sub.len() / 2, sub.len() - sub.len() / 2];
            parallel_for_chunks_mut(&mut inner, &inner_lens, 4, |ii, isub| {
                for (j, slot) in isub.iter_mut().enumerate() {
                    *slot = (ci + 1) * 1000 + ii * 100 + j;
                }
            });
            sub.copy_from_slice(&inner);
        });
        let mut off = 0usize;
        for (ci, &len) in lens.iter().enumerate() {
            let half = len / 2;
            for j in 0..half {
                assert_eq!(buf[off + j], (ci + 1) * 1000 + j);
            }
            for j in 0..(len - half) {
                assert_eq!(buf[off + half + j], (ci + 1) * 1000 + 100 + j);
            }
            off += len;
        }

        // 2. Worker panic must propagate cleanly without hanging or poisoning `dispatch_lock`.
        let res = std::panic::catch_unwind(|| {
            parallel_for(8, 8, |idx| {
                if idx == 5 {
                    panic!("deliberate host pool panic");
                }
            });
        });
        assert!(res.is_err());
        assert!(
            !global_host_pool().dispatch_lock.is_poisoned(),
            "caught panic must not poison HostPool dispatch_lock"
        );

        // 3. Pool remains usable immediately after a caught panic AND workers actually service work.
        let caller_tid = std::thread::current().id();
        let avail_workers = global_host_pool().num_workers.load(Ordering::Acquire);
        let worker_hits = AtomicUsize::new(0);
        let mut after = vec![0usize; 64];
        let after_lens = [8usize; 8];
        for _ in 0..32 {
            parallel_for_chunks_mut(&mut after, &after_lens, 8, |ci, sub| {
                if std::thread::current().id() == caller_tid {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                } else {
                    worker_hits.fetch_add(1, Ordering::Relaxed);
                }
                sub.fill(ci + 7);
            });
            if avail_workers == 0 || worker_hits.load(Ordering::Relaxed) > 0 {
                break;
            }
        }
        assert_eq!(&after[0..8], &[7; 8]);
        assert_eq!(&after[56..64], &[14; 8]);
        if avail_workers > 0 {
            assert!(
                worker_hits.load(Ordering::Relaxed) > 0,
                "post-panic pooled job fell back to inline execution instead of using workers"
            );
        }
    }

    #[test]
    fn unequal_dot4_and_signaling_nan_amax_match_scalar_bit_exact() {
        // Unequal slice lengths must preserve per-key prefix lengths identically across backends.
        let q = [1.0f32, 1.0, 1.0];
        let got = dot4_f32(&q, &[2.0, 3.0, 4.0], &[5.0], &[6.0, 7.0], &[8.0, 9.0, 10.0]);
        let expected =
            scalar::dot4_f32(&q, &[2.0, 3.0, 4.0], &[5.0], &[6.0, 7.0], &[8.0, 9.0, 10.0]);
        assert_bits_eq(&got, &expected, "dot4 unequal lengths");
        assert_bits_eq(&got, &[9.0, 5.0, 13.0, 27.0], "dot4 exact prefixes");

        // Signaling NaN (0x7f80_0001) must never erase an earlier finite running max.
        let mut x = [0.0f32; 16];
        x[0] = 100.0;
        x[8] = f32::from_bits(0x7f80_0001);
        let (am_s, ss_s) = amax_and_sum_sq_f64(&x);
        let (am_r, ss_r) = scalar::amax_and_sum_sq_f64(&x);
        assert_eq!(am_s.to_bits(), am_r.to_bits());
        assert_eq!(am_s.to_bits(), 100.0f32.to_bits());
        assert!(ss_s.is_nan() && ss_r.is_nan());

        // Offset (unaligned) slices with mixed signs and subnormals must match scalar 0 ULP.
        let mut seed = 0x1122_3344_5566_7788u64;
        let mut a = make_vec(&mut seed, 141, 8.0);
        let mut b = make_vec(&mut seed, 141, 8.0);
        a[1] = f32::from_bits(1);
        a[2] = f32::from_bits(0x8000_0001);
        b[1] = -3.5;
        b[2] = 2.25;
        assert_eq!(
            dot_f32(&a[1..138], &b[3..140]).to_bits(),
            scalar::dot_f32(&a[1..138], &b[3..140]).to_bits()
        );
        let (am_o, ss_o) = amax_and_sum_sq_f64(&a[1..138]);
        let (am_or, ss_or) = scalar::amax_and_sum_sq_f64(&a[1..138]);
        assert_eq!(am_o.to_bits(), am_or.to_bits());
        assert_eq!(ss_o.to_bits(), ss_or.to_bits());
    }

    #[test]
    fn tree_reduction_matches_legacy_left_fold_within_higham_bound() {
        let mut seed = 0xabcd_ef01_2345_6789u64;
        let gamma_f32 = |j: usize| -> f64 {
            let ju = (j as f64) * 2.0f64.powi(-24);
            ju / (1.0 - ju)
        };
        let gamma_f64 = |j: usize| -> f64 {
            let ju = (j as f64) * 2.0f64.powi(-53);
            ju / (1.0 - ju)
        };

        for &n in &[64usize, 128, 256, 512, 1536, 2048, 6144] {
            let a = make_vec(&mut seed, n, 2.5);
            let b = make_vec(&mut seed, n, 2.5);

            // 1. QK dot: 16-lane tree vs legacy 1-lane left fold.
            let mut old_dot = 0.0f32;
            let mut abs_sum = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                old_dot += x * y;
                abs_sum += (f64::from(x) * f64::from(y)).abs();
            }
            let new_dot = dot_f32(&a, &b);
            let bound_dot = (gamma_f32(n) + gamma_f32(n.div_ceil(16) + 4)) * abs_sum;
            assert!(
                (f64::from(new_dot) - f64::from(old_dot)).abs() <= bound_dot,
                "dot n={n}: diff={} > bound={bound_dot}",
                (f64::from(new_dot) - f64::from(old_dot)).abs()
            );

            // 2. RMS sum-of-squares: 16-lane tree vs legacy 1-lane left fold.
            let mut old_sq = 0.0f32;
            let mut exact_sq = 0.0f64;
            for &x in &a {
                old_sq += x * x;
                exact_sq += f64::from(x) * f64::from(x);
            }
            let new_sq = sum_sq_f32(&a);
            let bound_sq = (gamma_f32(n) + gamma_f32(n.div_ceil(16) + 4)) * exact_sq;
            assert!(
                (f64::from(new_sq) - f64::from(old_sq)).abs() <= bound_sq,
                "sum_sq n={n}: diff={} > bound={bound_sq}",
                (f64::from(new_sq) - f64::from(old_sq)).abs()
            );

            // 3. A16 L2 guard f64 sum-of-squares: 8-lane tree vs legacy 1-lane left fold.
            let mut old_sq64 = 0.0f64;
            for &x in &a {
                old_sq64 += f64::from(x) * f64::from(x);
            }
            let (_, new_sq64) = amax_and_sum_sq_f64(&a);
            let bound_sq64 = (gamma_f64(n) + gamma_f64(n.div_ceil(8) + 3)) * old_sq64;
            assert!(
                (new_sq64 - old_sq64).abs() <= bound_sq64,
                "sum_sq_f64 n={n}: diff={} > bound={bound_sq64}",
                (new_sq64 - old_sq64).abs()
            );
        }
    }

    #[test]
    fn a8_o8_simd_matches_scalar_zero_ulp() {
        for level in supported_simd_levels() {
            with_simd_level(level, || {
                let mut seed = 0x9e37_79b9_7f4a_7c15u64;
                for n in [0usize, 1, 7, 8, 15, 16, 17, 63, 64, 65, 137, 256] {
                    let mut x = make_vec(&mut seed, n, 160.0);
                    let scales = make_vec(&mut seed, n, 0.25);
                    if n >= 10 {
                        x[0] = 0.5;
                        x[1] = -0.5;
                        x[2] = 1.5;
                        x[3] = -1.5;
                        x[4] = 127.5;
                        x[5] = -128.5;
                        x[6] = f32::NAN;
                        x[7] = f32::INFINITY;
                        x[8] = f32::NEG_INFINITY;
                        x[9] = -0.0;
                    }
                    assert_eq!(
                        amax_f32(&x).to_bits(),
                        scalar::amax_f32(&x).to_bits(),
                        "amax_f32 {level:?} n={n}"
                    );
                    let mut q_s = vec![0xAAu8; n];
                    let mut q_r = vec![0xAAu8; n];
                    quantize_a8_into(&x, 1.0, &mut q_s);
                    scalar::quantize_a8_into(&x, 1.0, &mut q_r);
                    assert_eq!(q_s, q_r, "quantize_a8 {level:?} n={n}");

                    for per_ch in [true, false] {
                        let mut d_s = vec![0.0f32; n];
                        let mut d_r = vec![0.0f32; n];
                        dequant_o8_into(&q_s, &scales, 0.125, per_ch, 0.75, &mut d_s);
                        scalar::dequant_o8_into(&q_s, &scales, 0.125, per_ch, 0.75, &mut d_r);
                        assert_bits_eq(&d_s, &d_r, "dequant_o8");
                    }
                }
            });
        }
    }
}
