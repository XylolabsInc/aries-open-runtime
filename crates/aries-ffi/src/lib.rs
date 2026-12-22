// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! C FFI bindings (`libaries_open_rt`) for Mobilint ARIES open runtime.

use aries_mxq::{CoreMode, MxqFile};
use aries_prof::{Profiler, ProfilerConfig};
use aries_rt::{AriesRuntime, LoadedModel};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::sync::Arc;

pub const ARIES_OPEN_OK: i32 = 0;
pub const ARIES_OPEN_ERR_NULL_PTR: i32 = -1;
pub const ARIES_OPEN_ERR_INVALID_ARG: i32 = -2;
pub const ARIES_OPEN_ERR_IO: i32 = -3;
pub const ARIES_OPEN_ERR_RUNTIME: i32 = -4;
pub const ARIES_OPEN_ERR_BUF_TOO_SMALL: i32 = -5;

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: impl Into<String>) {
    let clean = msg.into().replace('\0', " ");
    LAST_ERROR.with(|slot| {
        if let Ok(c) = CString::new(clean) {
            *slot.borrow_mut() = c;
        }
    });
}

pub struct AriesOpenRuntime {
    inner: AriesRuntime,
}

pub struct AriesOpenModel {
    inner: Arc<LoadedModel>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AriesOpenTelemetry {
    pub temp_c: i32,
    pub temp_misc_c: i32,
    pub power_w: f32,
    pub voltage_v: f32,
    pub current_a: f32,
    pub npu_clock_mhz: i32,
    pub noc_clock_mhz: i32,
    pub fan_duty_percent: i32,
    pub chip_id: i32,
    pub active_fds: i32,
    pub dram_gb: u32,
    pub fast_abi_version: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AriesOpenMxqInfo {
    pub format_version: u16,
    pub num_inputs: u16,
    pub num_outputs: u16,
    pub num_kv_caches: u16,
    pub model_tag_id: u32,
    pub static_blob_count: u32,
    pub instruction_blob_count: u32,
    pub file_size: u64,
    pub ddr_required_bytes: u64,
}

#[unsafe(no_mangle)]
pub extern "C" fn aries_open_rt_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

#[unsafe(no_mangle)]
pub extern "C" fn aries_open_rt_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

/// # Safety
/// `path` must be a valid NUL-terminated C string and `out_info` must point to writable memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_inspect_mxq(
    path: *const c_char,
    verify_checksums: i32,
    out_info: *mut AriesOpenMxqInfo,
) -> i32 {
    if path.is_null() || out_info.is_null() {
        set_last_error("null pointer argument");
        return ARIES_OPEN_ERR_NULL_PTR;
    }
    let c_path = unsafe { CStr::from_ptr(path) };
    let Ok(path_str) = c_path.to_str() else {
        set_last_error("invalid UTF-8 path");
        return ARIES_OPEN_ERR_INVALID_ARG;
    };

    let file = match MxqFile::open(path_str) {
        Ok(f) => f,
        Err(e) => {
            set_last_error(e.to_string());
            return ARIES_OPEN_ERR_IO;
        }
    };
    let archive = match file.parse() {
        Ok(a) => a,
        Err(e) => {
            set_last_error(e.to_string());
            return ARIES_OPEN_ERR_RUNTIME;
        }
    };
    if verify_checksums != 0
        && let Err(e) = archive.verify_checksums()
    {
        set_last_error(e.to_string());
        return ARIES_OPEN_ERR_RUNTIME;
    }

    let s = archive.summary();
    let info = AriesOpenMxqInfo {
        format_version: s.format_version,
        num_inputs: s.inputs.len() as u16,
        num_outputs: s.outputs.len() as u16,
        num_kv_caches: s.kv_cache_count as u16,
        model_tag_id: s.model_tag_id,
        static_blob_count: s.static_blob_count as u32,
        instruction_blob_count: s.instruction_blob_count as u32,
        file_size: s.file_size as u64,
        ddr_required_bytes: s.ddr_required_bytes,
    };
    unsafe {
        *out_info = info;
    }
    ARIES_OPEN_OK
}

#[unsafe(no_mangle)]
pub extern "C" fn aries_open_rt_open_mock() -> *mut AriesOpenRuntime {
    Box::into_raw(Box::new(AriesOpenRuntime {
        inner: AriesRuntime::open_mock(),
    }))
}

/// # Safety
/// `device_path` must be a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_open_device(
    device_path: *const c_char,
) -> *mut AriesOpenRuntime {
    if device_path.is_null() {
        set_last_error("null device_path");
        return std::ptr::null_mut();
    }
    let Ok(path_str) = unsafe { CStr::from_ptr(device_path) }.to_str() else {
        set_last_error("invalid UTF-8 device_path");
        return std::ptr::null_mut();
    };
    match AriesRuntime::open_device(path_str) {
        Ok(rt) => Box::into_raw(Box::new(AriesOpenRuntime { inner: rt })),
        Err(e) => {
            set_last_error(e.to_string());
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `rt` must be null or a pointer returned by `aries_open_rt_open_*`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_close(rt: *mut AriesOpenRuntime) {
    if !rt.is_null() {
        let mut boxed = unsafe { Box::from_raw(rt) };
        boxed.inner.set_profiler(None);
        drop(boxed);
    }
}

/// # Safety
/// `rt` must be a valid runtime pointer and `out_tel` must point to writable memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_telemetry(
    rt: *const AriesOpenRuntime,
    out_tel: *mut AriesOpenTelemetry,
) -> i32 {
    if rt.is_null() || out_tel.is_null() {
        set_last_error("null pointer argument");
        return ARIES_OPEN_ERR_NULL_PTR;
    }
    let rt_ref = unsafe { &*rt };
    match rt_ref.inner.telemetry() {
        Ok(t) => {
            let c_tel = AriesOpenTelemetry {
                temp_c: t.temp_c,
                temp_misc_c: t.temp_misc_c,
                power_w: t.power_w,
                voltage_v: t.voltage_v,
                current_a: t.current_a,
                npu_clock_mhz: t.npu_clock_mhz,
                noc_clock_mhz: t.noc_clock_mhz,
                fan_duty_percent: t.fan_duty_percent,
                chip_id: t.chip_id,
                active_fds: t.active_fds,
                dram_gb: t.driver.dram_gb,
                fast_abi_version: t.fast_abi.map(|f| f.abi_version).unwrap_or(0),
            };
            unsafe {
                *out_tel = c_tel;
            }
            ARIES_OPEN_OK
        }
        Err(e) => {
            set_last_error(e.to_string());
            ARIES_OPEN_ERR_RUNTIME
        }
    }
}

/// # Safety
/// `rt` must be valid and `mxq_path` must be a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_load_model(
    rt: *const AriesOpenRuntime,
    mxq_path: *const c_char,
    core_mode: i32,
) -> *mut AriesOpenModel {
    if rt.is_null() || mxq_path.is_null() {
        set_last_error("null pointer argument");
        return std::ptr::null_mut();
    }
    let Ok(path_str) = unsafe { CStr::from_ptr(mxq_path) }.to_str() else {
        set_last_error("invalid UTF-8 mxq_path");
        return std::ptr::null_mut();
    };
    let mode = match core_mode {
        0 => None,
        1 => Some(CoreMode::Single),
        2 => Some(CoreMode::Multi),
        3 => Some(CoreMode::Global4),
        4 => Some(CoreMode::Global8),
        _ => {
            set_last_error(format!("invalid core_mode {core_mode}"));
            return std::ptr::null_mut();
        }
    };
    let rt_ref = unsafe { &*rt };
    match rt_ref.inner.load_mxq(path_str, mode) {
        Ok(model) => Box::into_raw(Box::new(AriesOpenModel { inner: model })),
        Err(e) => {
            set_last_error(e.to_string());
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `model` must be null or a pointer returned by `aries_open_rt_load_model`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_unload_model(model: *mut AriesOpenModel) {
    if !model.is_null() {
        drop(unsafe { Box::from_raw(model) });
    }
}

/// # Safety
/// `model` must be a valid pointer returned by `aries_open_rt_load_model`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_input_count(model: *const AriesOpenModel) -> i32 {
    if model.is_null() {
        set_last_error("null model pointer");
        return ARIES_OPEN_ERR_NULL_PTR;
    }
    let model_ref = unsafe { &*model };
    model_ref.inner.input_descs().len() as i32
}

/// # Safety
/// `model` must be a valid pointer returned by `aries_open_rt_load_model`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_input_len(
    model: *const AriesOpenModel,
    input_index: usize,
) -> usize {
    if model.is_null() {
        set_last_error("null model pointer");
        return 0;
    }
    let model_ref = unsafe { &*model };
    model_ref
        .inner
        .input_descs()
        .get(input_index)
        .map(|d| d.logical_elements())
        .unwrap_or(0)
}

/// # Safety
/// `model` must be a valid pointer returned by `aries_open_rt_load_model`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_output_count(model: *const AriesOpenModel) -> i32 {
    if model.is_null() {
        set_last_error("null model pointer");
        return ARIES_OPEN_ERR_NULL_PTR;
    }
    let model_ref = unsafe { &*model };
    model_ref.inner.output_descs().len() as i32
}

/// # Safety
/// `model` must be a valid pointer returned by `aries_open_rt_load_model`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_output_len(
    model: *const AriesOpenModel,
    output_index: usize,
) -> usize {
    if model.is_null() {
        set_last_error("null model pointer");
        return 0;
    }
    let model_ref = unsafe { &*model };
    model_ref
        .inner
        .output_descs()
        .get(output_index)
        .map(|d| d.logical_elements())
        .unwrap_or(0)
}

/// # Safety
/// `model`, `input`, and `output` must be valid pointers with at least `input_len` / `output_cap` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_infer_f32(
    model: *const AriesOpenModel,
    input: *const f32,
    input_len: usize,
    output: *mut f32,
    output_cap: usize,
    out_written: *mut usize,
) -> i32 {
    if model.is_null() || input.is_null() || output.is_null() {
        set_last_error("null pointer argument");
        return ARIES_OPEN_ERR_NULL_PTR;
    }
    let model_ref = unsafe { &*model };
    let need = model_ref
        .inner
        .output_descs()
        .first()
        .map(|d| d.logical_elements())
        .unwrap_or(0);
    if need > output_cap {
        set_last_error(format!(
            "output buffer too small: need {need}, cap {output_cap}"
        ));
        return ARIES_OPEN_ERR_BUF_TOO_SMALL;
    }
    let in_slice = unsafe { std::slice::from_raw_parts(input, input_len) };
    let out_slice = unsafe { std::slice::from_raw_parts_mut(output, need) };
    let written = match model_ref.inner.infer_f32_into(in_slice, out_slice) {
        Ok(n) => n,
        Err(e) => {
            set_last_error(e.to_string());
            return ARIES_OPEN_ERR_RUNTIME;
        }
    };
    if !out_written.is_null() {
        unsafe {
            *out_written = written;
        }
    }
    ARIES_OPEN_OK
}

/// # Safety
/// `model`, `input`, `outputs`, and `output_caps` must be valid pointers for `num_outputs` buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_infer_f32_multi(
    model: *const AriesOpenModel,
    input: *const f32,
    input_len: usize,
    outputs: *const *mut f32,
    output_caps: *const usize,
    num_outputs: usize,
    out_written: *mut usize,
) -> i32 {
    if model.is_null() || input.is_null() || outputs.is_null() || output_caps.is_null() {
        set_last_error("null pointer argument");
        return ARIES_OPEN_ERR_NULL_PTR;
    }
    let model_ref = unsafe { &*model };
    let descs = model_ref.inner.output_descs();
    if num_outputs < descs.len() {
        set_last_error(format!(
            "not enough output buffers: need {}, got {num_outputs}",
            descs.len()
        ));
        return ARIES_OPEN_ERR_BUF_TOO_SMALL;
    }
    let ptrs = unsafe { std::slice::from_raw_parts(outputs, descs.len()) };
    let caps = unsafe { std::slice::from_raw_parts(output_caps, descs.len()) };
    for (i, d) in descs.iter().enumerate() {
        if ptrs[i].is_null() {
            set_last_error(format!("null output buffer pointer at index {i}"));
            return ARIES_OPEN_ERR_NULL_PTR;
        }
        let need = d.logical_elements();
        if caps[i] < need {
            set_last_error(format!(
                "output[{i}] buffer too small: need {need}, cap {}",
                caps[i]
            ));
            return ARIES_OPEN_ERR_BUF_TOO_SMALL;
        }
    }

    let in_slice = unsafe { std::slice::from_raw_parts(input, input_len) };
    let res = match model_ref.inner.infer_f32(in_slice, None, None) {
        Ok(r) => r,
        Err(e) => {
            set_last_error(e.to_string());
            return ARIES_OPEN_ERR_RUNTIME;
        }
    };
    let mut written_slice = if out_written.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts_mut(out_written, descs.len()) })
    };
    for (i, tensor) in res.outputs.iter().enumerate().take(descs.len()) {
        if tensor.len() > caps[i] {
            set_last_error(format!(
                "output[{i}] buffer too small: need {}, cap {}",
                tensor.len(),
                caps[i]
            ));
            return ARIES_OPEN_ERR_BUF_TOO_SMALL;
        }
        let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[i], tensor.len()) };
        dst.copy_from_slice(tensor);
        if let Some(ref mut ws) = written_slice {
            ws[i] = tensor.len();
        }
    }
    ARIES_OPEN_OK
}

/// # Safety
/// `model`, `inputs`, `input_lens`, `outputs`, and `output_caps` must be valid pointers for
/// `num_inputs` input buffers and `num_outputs` output buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_infer_multi_f32(
    model: *const AriesOpenModel,
    inputs: *const *const f32,
    input_lens: *const usize,
    num_inputs: usize,
    outputs: *const *mut f32,
    output_caps: *const usize,
    num_outputs: usize,
    out_written: *mut usize,
) -> i32 {
    if model.is_null()
        || inputs.is_null()
        || input_lens.is_null()
        || outputs.is_null()
        || output_caps.is_null()
    {
        set_last_error("null pointer argument");
        return ARIES_OPEN_ERR_NULL_PTR;
    }
    let model_ref = unsafe { &*model };
    let in_descs = model_ref.inner.input_descs();
    let out_descs = model_ref.inner.output_descs();
    if num_inputs != in_descs.len() {
        set_last_error(format!(
            "input count mismatch: model expects {}, got {num_inputs}",
            in_descs.len()
        ));
        return ARIES_OPEN_ERR_INVALID_ARG;
    }
    if num_outputs < out_descs.len() {
        set_last_error(format!(
            "not enough output buffers: need {}, got {num_outputs}",
            out_descs.len()
        ));
        return ARIES_OPEN_ERR_BUF_TOO_SMALL;
    }
    let in_ptrs = unsafe { std::slice::from_raw_parts(inputs, num_inputs) };
    let in_lens = unsafe { std::slice::from_raw_parts(input_lens, num_inputs) };
    let mut in_slices: Vec<&[f32]> = Vec::with_capacity(num_inputs);
    for i in 0..num_inputs {
        if in_ptrs[i].is_null() {
            set_last_error(format!("null input buffer pointer at index {i}"));
            return ARIES_OPEN_ERR_NULL_PTR;
        }
        in_slices.push(unsafe { std::slice::from_raw_parts(in_ptrs[i], in_lens[i]) });
    }
    let out_ptrs = unsafe { std::slice::from_raw_parts(outputs, out_descs.len()) };
    let out_caps = unsafe { std::slice::from_raw_parts(output_caps, out_descs.len()) };
    for (i, d) in out_descs.iter().enumerate() {
        if out_ptrs[i].is_null() {
            set_last_error(format!("null output buffer pointer at index {i}"));
            return ARIES_OPEN_ERR_NULL_PTR;
        }
        let need = d.logical_elements();
        if out_caps[i] < need {
            set_last_error(format!(
                "output[{i}] buffer too small: need {need}, cap {}",
                out_caps[i]
            ));
            return ARIES_OPEN_ERR_BUF_TOO_SMALL;
        }
    }

    let res = match model_ref
        .inner
        .infer_multi_f32_with_regs(&in_slices, None, None, &[], None)
    {
        Ok(r) => r,
        Err(e) => {
            set_last_error(e.to_string());
            return ARIES_OPEN_ERR_RUNTIME;
        }
    };
    let mut written_slice = if out_written.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts_mut(out_written, out_descs.len()) })
    };
    for (i, tensor) in res.outputs.iter().enumerate().take(out_descs.len()) {
        if tensor.len() > out_caps[i] {
            set_last_error(format!(
                "output[{i}] buffer too small: need {}, cap {}",
                tensor.len(),
                out_caps[i]
            ));
            return ARIES_OPEN_ERR_BUF_TOO_SMALL;
        }
        let dst = unsafe { std::slice::from_raw_parts_mut(out_ptrs[i], tensor.len()) };
        dst.copy_from_slice(tensor);
        if let Some(ref mut ws) = written_slice {
            ws[i] = tensor.len();
        }
    }
    ARIES_OPEN_OK
}

/// Enable ARIES Open Profiler on `rt` for subsequent model loads and inference calls.
/// `interval_ms` sets the background telemetry polling period (0 disables telemetry polling).
///
/// # Safety
/// `rt` must be a valid mutable runtime pointer with no concurrent calls mutating `rt`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_profile_start(
    rt: *mut AriesOpenRuntime,
    interval_ms: u64,
) -> i32 {
    if rt.is_null() {
        set_last_error("null runtime pointer");
        return ARIES_OPEN_ERR_NULL_PTR;
    }
    let rt_mut = unsafe { &mut *rt };
    let prof = Profiler::new(ProfilerConfig {
        telemetry_interval_ms: interval_ms,
        ..ProfilerConfig::default()
    });
    rt_mut.inner.set_profiler(Some(Arc::clone(&prof)));
    prof.start_telemetry(Arc::clone(rt_mut.inner.device()));
    ARIES_OPEN_OK
}

/// Stop active profiling and background telemetry polling on `rt` while keeping captured
/// trace data available for `aries_open_rt_profile_export_trace` / `summary_json`.
///
/// # Safety
/// `rt` must be a valid runtime pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_profile_stop(rt: *mut AriesOpenRuntime) -> i32 {
    if rt.is_null() {
        set_last_error("null runtime pointer");
        return ARIES_OPEN_ERR_NULL_PTR;
    }
    let rt_ref = unsafe { &*rt };
    if let Some(prof) = rt_ref.inner.profiler() {
        prof.set_enabled(false);
        prof.stop_telemetry();
    }
    ARIES_OPEN_OK
}

/// Export the captured Perfetto / Chrome Trace Event Format JSON to `out_path`.
///
/// # Safety
/// `rt` must be a valid runtime pointer and `out_path` must be a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_profile_export_trace(
    rt: *const AriesOpenRuntime,
    out_path: *const c_char,
) -> i32 {
    if rt.is_null() || out_path.is_null() {
        set_last_error("null pointer argument");
        return ARIES_OPEN_ERR_NULL_PTR;
    }
    let Ok(path_str) = unsafe { CStr::from_ptr(out_path) }.to_str() else {
        set_last_error("invalid UTF-8 out_path");
        return ARIES_OPEN_ERR_INVALID_ARG;
    };
    let rt_ref = unsafe { &*rt };
    let Some(prof) = rt_ref.inner.profiler() else {
        set_last_error("profiler is not enabled on this runtime");
        return ARIES_OPEN_ERR_RUNTIME;
    };
    match prof.write_chrome_trace(path_str) {
        Ok(_) => ARIES_OPEN_OK,
        Err(e) => {
            set_last_error(e.to_string());
            ARIES_OPEN_ERR_IO
        }
    }
}

/// Build a machine-readable JSON `ProfileSummary` string (caller frees via `aries_open_rt_free_string`).
///
/// # Safety
/// `rt` must be a valid runtime pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_profile_summary_json(
    rt: *const AriesOpenRuntime,
    top_n: usize,
) -> *mut c_char {
    if rt.is_null() {
        set_last_error("null runtime pointer");
        return std::ptr::null_mut();
    }
    let rt_ref = unsafe { &*rt };
    let Some(prof) = rt_ref.inner.profiler() else {
        set_last_error("profiler is not enabled on this runtime");
        return std::ptr::null_mut();
    };
    let summary = prof.summarize(top_n.max(1));
    let json_str = match serde_json::to_string_pretty(&summary) {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e.to_string());
            return std::ptr::null_mut();
        }
    };
    match CString::new(json_str) {
        Ok(c) => c.into_raw(),
        Err(e) => {
            set_last_error(e.to_string());
            std::ptr::null_mut()
        }
    }
}

/// Free a heap string allocated by `aries_open_rt_profile_summary_json`.
///
/// # Safety
/// `ptr` must be null or a pointer previously returned by `aries_open_rt_profile_summary_json`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn aries_open_rt_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        drop(unsafe { CString::from_raw(ptr) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_mock_lifecycle_and_telemetry() {
        let ver = unsafe { CStr::from_ptr(aries_open_rt_version()) }
            .to_str()
            .unwrap();
        assert_eq!(ver, env!("CARGO_PKG_VERSION"));

        let rt = aries_open_rt_open_mock();
        assert!(!rt.is_null());

        let mut tel = AriesOpenTelemetry::default();
        let rc = unsafe { aries_open_rt_telemetry(rt, &mut tel) };
        assert_eq!(rc, ARIES_OPEN_OK);
        assert_eq!(tel.dram_gb, 16);
        assert_eq!(tel.fast_abi_version, 1);
        assert!(tel.npu_clock_mhz > 0);

        unsafe { aries_open_rt_close(rt) };
    }

    mod edit_patches {
        include!("../../aries-mxq/testdata/edit_patches.rs");
    }

    #[test]
    fn ffi_load_refuses_a_broken_patch_table() {
        use edit_patches::{Fault, broken};
        let good = include_bytes!("../../aries-ext/tests/fixtures/w6_k256_n128.mxq");
        let path = std::env::temp_dir().join(format!("aries_ffi_patch_{}.mxq", std::process::id()));
        let c_path = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
        let rt = aries_open_rt_open_mock();
        std::fs::write(&path, good).unwrap();
        let model = unsafe { aries_open_rt_load_model(rt, c_path.as_ptr(), 0) };
        assert!(!model.is_null());
        unsafe { aries_open_rt_unload_model(model) };
        for fault in [
            Fault::MissingAddress,
            Fault::MissingBank,
            Fault::Duplicate,
            Fault::PastEnd,
        ] {
            std::fs::write(&path, broken(good, fault)).unwrap();
            assert!(unsafe { aries_open_rt_load_model(rt, c_path.as_ptr(), 0) }.is_null());
            let why = unsafe { CStr::from_ptr(aries_open_rt_last_error()) };
            let why = why.to_str().unwrap();
            assert!(why.contains("relocation table"), "{fault:?}: {why}");
        }
        std::fs::remove_file(path).unwrap();
        unsafe { aries_open_rt_close(rt) };
    }

    #[test]
    fn ffi_profiler_start_stop_export_and_summary() {
        let rt = aries_open_rt_open_mock();
        assert!(!rt.is_null());

        assert_eq!(unsafe { aries_open_rt_profile_start(rt, 5) }, ARIES_OPEN_OK);
        // Record a synthetic NPU span through the attached profiler to verify export + summary FFI.
        {
            let rt_ref = unsafe { &*rt };
            let prof = rt_ref.inner.profiler().expect("profiler attached");
            prof.record_npu_span("ffi_layer0", CoreMode::Global8, 0, None, 10.0, 250.0);
        }
        std::thread::sleep(std::time::Duration::from_millis(12));
        assert_eq!(unsafe { aries_open_rt_profile_stop(rt) }, ARIES_OPEN_OK);

        let trace_path =
            std::env::temp_dir().join(format!("aries_ffi_prof_test_{}.json", std::process::id()));
        let c_path = CString::new(trace_path.to_str().unwrap()).unwrap();
        assert_eq!(
            unsafe { aries_open_rt_profile_export_trace(rt, c_path.as_ptr()) },
            ARIES_OPEN_OK
        );
        let raw = std::fs::read_to_string(&trace_path).unwrap();
        assert!(raw.contains("traceEvents"));
        assert!(raw.contains("ffi_layer0"));
        let _ = std::fs::remove_file(&trace_path);

        let summary_ptr = unsafe { aries_open_rt_profile_summary_json(rt, 5) };
        assert!(!summary_ptr.is_null());
        let summary_str = unsafe { CStr::from_ptr(summary_ptr) }.to_str().unwrap();
        assert!(summary_str.contains("ffi_layer0"));
        assert!(summary_str.contains("overall_bottleneck"));
        unsafe { aries_open_rt_free_string(summary_ptr) };

        unsafe { aries_open_rt_close(rt) };
    }

    #[test]
    fn ffi_double_profile_start_and_close_without_stop_do_not_leak_poller() {
        let rt = aries_open_rt_open_mock();
        assert!(!rt.is_null());

        // 1. Start profiling at 5 ms, capture weak refs to the first profiler and device.
        assert_eq!(unsafe { aries_open_rt_profile_start(rt, 5) }, ARIES_OPEN_OK);
        let first_prof_weak = {
            let rt_ref = unsafe { &*rt };
            Arc::downgrade(rt_ref.inner.profiler().expect("first profiler attached"))
        };
        let dev_weak = {
            let rt_ref = unsafe { &*rt };
            Arc::downgrade(rt_ref.inner.device())
        };
        std::thread::sleep(std::time::Duration::from_millis(12));

        // 2. Call profile_start a second time without calling profile_stop:
        //    the first profiler and its background poller thread must stop and drop immediately.
        assert_eq!(unsafe { aries_open_rt_profile_start(rt, 5) }, ARIES_OPEN_OK);
        assert!(
            first_prof_weak.upgrade().is_none(),
            "first profiler leaked after second aries_open_rt_profile_start"
        );
        let second_prof_weak = {
            let rt_ref = unsafe { &*rt };
            Arc::downgrade(rt_ref.inner.profiler().expect("second profiler attached"))
        };
        std::thread::sleep(std::time::Duration::from_millis(12));

        // 3. Close runtime WITHOUT calling aries_open_rt_profile_stop:
        //    both the second profiler and the device Arc (and its poll thread) must drop promptly.
        unsafe { aries_open_rt_close(rt) };
        assert!(
            second_prof_weak.upgrade().is_none(),
            "second profiler leaked after aries_open_rt_close without profile_stop"
        );
        assert!(
            dev_weak.upgrade().is_none(),
            "device Arc leaked into telemetry thread after aries_open_rt_close"
        );
    }
}
