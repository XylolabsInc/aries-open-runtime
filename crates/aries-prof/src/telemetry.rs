// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Non-blocking background telemetry poller synchronized to the profiler's monotonic clock.

use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use aries_ioctl::{AriesDevice, HardwareTelemetry};
use serde::{Deserialize, Serialize};

use crate::profiler::Profiler;

/// One power, clock, thermal, and derived energy sample on the profiler's monotonic timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySample {
    pub ts_us: f64,
    pub power_total_w: f64,
    pub power_npu_w: f64,
    pub clock_npu_mhz: f64,
    pub clock_noc_mhz: f64,
    pub temp_npu_c: f64,
    pub temp_misc_c: f64,
    pub fan_duty_percent: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mj_per_token: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mw_per_fps: Option<f64>,
}

/// Optional Linux sysfs `hwmon` fallback readings for ARIES cards when ioctl power reads zero.
#[cfg(target_os = "linux")]
fn read_linux_hwmon_fallback() -> Option<(Option<f64>, Option<f64>, Option<f64>)> {
    let entries = std::fs::read_dir("/sys/class/hwmon").ok()?;
    for entry in entries.flatten() {
        let dir = entry.path();
        let Ok(name) = std::fs::read_to_string(dir.join("name")) else {
            continue;
        };
        if !name.trim().to_ascii_lowercase().contains("aries") {
            continue;
        }
        let read_u64 = |file: &str| -> Option<u64> {
            std::fs::read_to_string(dir.join(file))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
        };
        // Linux hwmon reports power*_input in microwatts and temp*_input in millidegrees C.
        let power_total_w = read_u64("power1_input").map(|uw| uw as f64 / 1_000_000.0);
        let power_npu_w = read_u64("power2_input").map(|uw| uw as f64 / 1_000_000.0);
        let temp_npu_c = read_u64("temp1_input").map(|mc| mc as f64 / 1000.0);
        return Some((power_total_w, power_npu_w, temp_npu_c));
    }
    None
}

#[cfg(not(target_os = "linux"))]
fn read_linux_hwmon_fallback() -> Option<(Option<f64>, Option<f64>, Option<f64>)> {
    None
}

/// Convert `HardwareTelemetry` (plus optional Linux sysfs `hwmon` enrichment) into a `TelemetrySample`.
pub fn sample_from_hw(
    ts_us: f64,
    hw: &HardwareTelemetry,
    cumulative_energy_mj: f64,
    tokens_completed: u64,
    frames_completed: u64,
) -> TelemetrySample {
    let mut power_total_w = f64::from(hw.total_power_mw.max(0)) / 1000.0;
    let mut power_npu_w = f64::from(hw.extra_power_mw.max(0)) / 1000.0;
    let mut temp_npu_c = f64::from(hw.temperature_c);

    if (power_total_w == 0.0 || temp_npu_c == 0.0)
        && let Some((hw_p_tot, hw_p_npu, hw_t)) = read_linux_hwmon_fallback()
    {
        if power_total_w == 0.0
            && let Some(p) = hw_p_tot
        {
            power_total_w = p;
        }
        if power_npu_w == 0.0
            && let Some(p) = hw_p_npu
        {
            power_npu_w = p;
        }
        if temp_npu_c == 0.0
            && let Some(t) = hw_t
        {
            temp_npu_c = t;
        }
    }

    let mj_per_token = if tokens_completed > 0 && cumulative_energy_mj > 0.0 {
        Some(cumulative_energy_mj / (tokens_completed as f64))
    } else {
        None
    };

    let elapsed_s = ts_us / 1_000_000.0;
    let mw_per_fps = if frames_completed > 0 && elapsed_s > 0.0 && power_total_w > 0.0 {
        let fps = (frames_completed as f64) / elapsed_s;
        if fps > 0.0 {
            Some((power_total_w * 1000.0) / fps)
        } else {
            None
        }
    } else {
        None
    };

    TelemetrySample {
        ts_us,
        power_total_w,
        power_npu_w,
        clock_npu_mhz: f64::from(hw.npu_clock_mhz.max(0)),
        clock_noc_mhz: f64::from(hw.noc_clock_mhz.max(0)),
        temp_npu_c,
        temp_misc_c: f64::from(hw.temperature_misc_c),
        fan_duty_percent: f64::from(hw.fan_duty_percent.max(0)),
        mj_per_token,
        mw_per_fps,
    }
}

/// Non-blocking background thread polling device telemetry at a fixed interval.
pub struct TelemetryPoller {
    stop_signal: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl TelemetryPoller {
    /// Spawn a background telemetry sampler writing counter samples into `profiler`.
    ///
    /// Holds only a `Weak<Profiler>` to avoid a reference cycle (`Profiler -> TelemetryPoller ->
    /// thread -> Profiler`), ensuring the polling thread exits promptly and releases `device`
    /// even if the owning `Profiler` is dropped without calling `stop_telemetry()`.
    pub fn spawn(
        device: Arc<dyn AriesDevice>,
        profiler: Weak<Profiler>,
        interval: Duration,
    ) -> Self {
        let poll_interval = interval.max(Duration::from_millis(1));
        let stop_signal = Arc::new((Mutex::new(false), Condvar::new()));
        let signal_clone = Arc::clone(&stop_signal);

        let handle = thread::Builder::new()
            .name("aries-prof-telem".to_owned())
            .spawn(move || {
                let mut prev_ts_us: Option<f64> = None;
                let mut prev_power_w = 0.0f64;
                let mut cumulative_energy_mj = 0.0f64;

                let mut take_sample = || -> bool {
                    if profiler.strong_count() == 0 {
                        return false;
                    }
                    let Ok(hw) = device.telemetry() else {
                        return profiler.strong_count() > 0;
                    };
                    let Some(prof) = profiler.upgrade() else {
                        return false;
                    };
                    if !prof.is_enabled() {
                        return true;
                    }
                    let ts_us = prof.now_us();
                    let cur_power_w = f64::from(hw.total_power_mw.max(0)) / 1000.0;
                    if let Some(prev_t) = prev_ts_us {
                        let dt_ms = ((ts_us - prev_t).max(0.0)) / 1000.0;
                        let avg_w = 0.5 * (prev_power_w + cur_power_w);
                        // W * ms == mJ
                        cumulative_energy_mj += avg_w * dt_ms;
                    }
                    prev_ts_us = Some(ts_us);
                    prev_power_w = cur_power_w;

                    let sample = sample_from_hw(
                        ts_us,
                        &hw,
                        cumulative_energy_mj,
                        prof.tokens_completed(),
                        prof.frames_completed(),
                    );
                    prof.push_telemetry_sample(sample);
                    true
                };

                // Immediate initial sample so short traces always carry synchronized counters.
                if !take_sample() {
                    return;
                }

                let (lock, cv) = &*signal_clone;
                let mut stopped = lock.lock().expect("telemetry stop lock");
                while !*stopped {
                    let (guard, _) = cv
                        .wait_timeout(stopped, poll_interval)
                        .expect("telemetry condvar wait");
                    stopped = guard;
                    if *stopped {
                        break;
                    }
                    drop(stopped);
                    if !take_sample() {
                        return;
                    }
                    stopped = lock.lock().expect("telemetry stop lock");
                }
                drop(stopped);

                // Final closing sample on clean shutdown (no-op if profiler already dropped).
                let _ = take_sample();
            })
            .ok();

        Self {
            stop_signal,
            handle,
        }
    }

    /// Stop the polling thread cleanly and wait for its final sample.
    pub fn stop(&mut self) {
        let (lock, cv) = &*self.stop_signal;
        if let Ok(mut stopped) = lock.lock() {
            *stopped = true;
            cv.notify_all();
        }
        if let Some(h) = self.handle.take()
            && h.thread().id() != thread::current().id()
        {
            let _ = h.join();
        }
    }
}

impl Drop for TelemetryPoller {
    fn drop(&mut self) {
        self.stop();
    }
}
