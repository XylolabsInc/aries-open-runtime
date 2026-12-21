// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Linux `/dev/aries<N>` character device backend using safe wrappers over `aries_open.ko`.

use crate::abi::*;
#[cfg(target_os = "linux")]
use crate::device::DmaDirection;
use crate::device::{AriesDevice, CoreLockGrant, HardwareTelemetry};
use crate::error::{IoctlError, Result};
use std::path::{Path, PathBuf};

#[cfg(target_os = "linux")]
mod imp {
    use super::*;
    use crate::transfer::{self, Limits, TransferBackend};
    use std::collections::BTreeMap;
    use std::fs::{File, OpenOptions};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
    use std::sync::{Mutex, RwLock};

    const BAR4_PAGE_SIZE: u64 = 4096;
    const BAR4_START: u64 = 0x1_0000_0000;
    const BAR4_END: u64 = 0x1_2000_0000;
    const BAR4_FAST_SLOTS: usize = 20;

    /// Map hot core IMEM (`0x1_xx80_0000`) and RMI (`0x1_xxc0_0000`) BAR4 page bases to
    /// lock-free slot indices `0..20` (10 IMEM slots + 10 RMI slots across Clusters 0 & 1).
    #[inline(always)]
    fn bar4_fast_slot(page_base: u64) -> Option<usize> {
        let rel = page_base.checked_sub(BAR4_START)?;
        let bank_off = rel & 0x00FF_FFFF;
        let is_rmi = match bank_off {
            0x0080_0000 => 0usize,
            0x00C0_0000 => 10usize,
            _ => return None,
        };
        let high = (rel >> 24) as u32;
        let core_idx = match high {
            0x00 => 0usize,
            0x01 => 1,
            0x02 => 2,
            0x03 => 3,
            0x08 => 4,
            0x10 => 5,
            0x11 => 6,
            0x12 => 7,
            0x13 => 8,
            0x18 => 9,
            _ => return None,
        };
        Some(is_rmi + core_idx)
    }

    pub struct LinuxDevice {
        path: PathBuf,
        file: File,
        has_fast_abi: AtomicBool,
        has_polled_dma: bool,
        poll_threshold: u32,
        chunk_bytes: usize,
        transfer_lock: Mutex<()>,
        bar4_fast_pages: [AtomicPtr<u8>; BAR4_FAST_SLOTS],
        bar4_pages: RwLock<BTreeMap<u64, MappedBarWindow>>,
        /// Read-only uncached mapping of the register page that holds the completion toggle, made
        /// on the first [`AriesDevice::read_done_toggle`] (`None` if the driver refused it).
        done_toggle_page: std::sync::OnceLock<Option<MappedBarWindow>>,
    }

    impl LinuxDevice {
        pub fn open<P: AsRef<Path>>(path: P, monitor_only: bool) -> Result<Self> {
            let chunk_bytes = transfer::chunk_bytes_from_env()?;
            let path_buf = path.as_ref().to_path_buf();
            let mut opts = OpenOptions::new();
            opts.read(true).write(!monitor_only);
            if monitor_only {
                opts.custom_flags(libc::O_SYNC);
            }
            let file = opts.open(&path_buf)?;
            let mut dev = Self {
                path: path_buf,
                file,
                has_fast_abi: AtomicBool::new(false),
                has_polled_dma: false,
                poll_threshold: 0,
                chunk_bytes,
                transfer_lock: Mutex::new(()),
                bar4_fast_pages: std::array::from_fn(|_| AtomicPtr::new(std::ptr::null_mut())),
                bar4_pages: RwLock::new(BTreeMap::new()),
                done_toggle_page: std::sync::OnceLock::new(),
            };
            if let Ok(Some(fi)) = dev.query_fast_info() {
                dev.has_fast_abi.store(true, Ordering::Relaxed);
                dev.poll_threshold = fi.poll_dma_threshold;
                dev.has_polled_dma = fi.feature_flags & ARIES_OPEN_FEAT_POLLED_DMA != 0;
            }
            Ok(dev)
        }

        pub fn path(&self) -> &Path {
            &self.path
        }

        fn ioctl_raw(&self, req: u32, arg: usize, op: &'static str) -> Result<i32> {
            // SAFETY: File descriptor is owned by self and valid for the duration of the syscall.
            // POSIX ioctl returns -1 on error (values like GET_CRC 0xCCCCxxxx have bit 31 set).
            let rc = unsafe { libc::ioctl(self.file.as_raw_fd(), req as libc::Ioctl, arg) };
            if rc == -1 {
                let err = std::io::Error::last_os_error();
                let errno = err.raw_os_error().unwrap_or(0);
                if errno == libc::ENODEV {
                    return Err(IoctlError::DeviceRemoved);
                }
                return Err(IoctlError::Sys {
                    op,
                    errno,
                    message: err.to_string(),
                });
            }
            Ok(rc)
        }

        fn query_fast_info(&self) -> Result<Option<FastInfo>> {
            let mut info = FastInfo::default();
            match self.ioctl_raw(
                ARIES_OPEN_IOC_FAST_INFO,
                (&mut info as *mut FastInfo) as usize,
                "ARIES_OPEN_IOC_FAST_INFO",
            ) {
                Ok(_) => Ok(Some(info)),
                Err(IoctlError::Sys { errno, .. }) if errno == libc::ENOTTY => Ok(None),
                Err(e) => Err(e),
            }
        }

        /// Map a device register or internal BAR window safely via `mmap(2)`.
        pub fn mmap_window(&self, phys_base: u64, len: usize) -> Result<MappedBarWindow> {
            self.mmap_window_prot(phys_base, len, libc::PROT_READ | libc::PROT_WRITE)
        }

        /// [`Self::mmap_window`] with protection `prot` (`PROT_READ` maps a window read-only).
        fn mmap_window_prot(
            &self,
            phys_base: u64,
            len: usize,
            prot: libc::c_int,
        ) -> Result<MappedBarWindow> {
            // SAFETY: File descriptor is valid; kernel validates `phys_base` and `len`.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    prot,
                    libc::MAP_SHARED,
                    self.file.as_raw_fd(),
                    phys_base as libc::off_t,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(IoctlError::Io(std::io::Error::last_os_error()));
            }
            Ok(MappedBarWindow { ptr, len })
        }

        fn bar4_page_ptr(&self, page_base: u64) -> Option<*mut u8> {
            if let Some(slot) = bar4_fast_slot(page_base) {
                let ptr = self.bar4_fast_pages[slot].load(Ordering::Acquire);
                if !ptr.is_null() {
                    return Some(ptr);
                }
            }
            {
                let pages = self.bar4_pages.read().expect("bar4_pages read lock");
                if let Some(win) = pages.get(&page_base) {
                    let ptr = win.ptr as *mut u8;
                    if let Some(slot) = bar4_fast_slot(page_base) {
                        self.bar4_fast_pages[slot].store(ptr, Ordering::Release);
                    }
                    return Some(ptr);
                }
            }
            let mut pages = self.bar4_pages.write().expect("bar4_pages write lock");
            if let Some(win) = pages.get(&page_base) {
                let ptr = win.ptr as *mut u8;
                if let Some(slot) = bar4_fast_slot(page_base) {
                    self.bar4_fast_pages[slot].store(ptr, Ordering::Release);
                }
                return Some(ptr);
            }
            let win = self.mmap_window(page_base, BAR4_PAGE_SIZE as usize).ok()?;
            let ptr = win.ptr as *mut u8;
            pages.insert(page_base, win);
            if let Some(slot) = bar4_fast_slot(page_base) {
                self.bar4_fast_pages[slot].store(ptr, Ordering::Release);
            }
            Some(ptr)
        }
    }

    pub struct MappedBarWindow {
        ptr: *mut libc::c_void,
        len: usize,
    }

    // SAFETY: MappedBarWindow owns an exclusive mmap mapping and exposes bounds-checked volatile access.
    unsafe impl Send for MappedBarWindow {}
    unsafe impl Sync for MappedBarWindow {}

    impl MappedBarWindow {
        pub fn len(&self) -> usize {
            self.len
        }

        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        /// One volatile 32-bit load at `offset` (4-byte aligned, in bounds).
        pub fn read32(&self, offset: usize) -> Result<u32> {
            if (offset & 3) != 0 || offset.checked_add(4).is_none_or(|end| end > self.len) {
                return Err(IoctlError::InvalidArgument(format!(
                    "mmap read32 at {offset} outside a {} B window",
                    self.len
                )));
            }
            // SAFETY: Bounds and alignment checked above; the mapping stays valid while `self` lives.
            Ok(unsafe {
                std::ptr::read_volatile((self.ptr as *const u8).add(offset) as *const u32)
            })
        }

        pub fn write_bytes(&self, offset: usize, data: &[u8]) -> Result<()> {
            let end = offset
                .checked_add(data.len())
                .ok_or_else(|| IoctlError::InvalidArgument("mmap write overflow".into()))?;
            if end > self.len {
                return Err(IoctlError::InvalidArgument(
                    "mmap write out of bounds".into(),
                ));
            }
            // SAFETY: Bounds checked above; destination is valid write-combining BAR mapping.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    (self.ptr as *mut u8).add(offset),
                    data.len(),
                );
            }
            std::sync::atomic::fence(Ordering::Release);
            Ok(())
        }

        /// Write 32-bit aligned words via volatile MMIO stores, flush WC buffers, and read back
        /// one 32-bit word to guarantee PCIe posted-write ordering before core launch.
        pub fn write_words32_sync(&self, offset: usize, data: &[u8]) -> Result<()> {
            if data.is_empty() || (offset & 3) != 0 || (data.len() & 3) != 0 {
                return Err(IoctlError::InvalidArgument(
                    "BAR4 word write requires non-empty 4-byte alignment".into(),
                ));
            }
            let end = offset
                .checked_add(data.len())
                .ok_or_else(|| IoctlError::InvalidArgument("mmap write overflow".into()))?;
            if end > self.len {
                return Err(IoctlError::InvalidArgument(
                    "mmap write out of bounds".into(),
                ));
            }
            // SAFETY: Bounds and 4-byte alignment verified above; destination is a valid mmap page.
            unsafe {
                let dst = (self.ptr as *mut u8).add(offset) as *mut u32;
                let last_word = super::write_bar4_words32(dst, data);
                #[cfg(target_arch = "x86_64")]
                std::arch::x86_64::_mm_sfence();
                #[cfg(not(target_arch = "x86_64"))]
                std::sync::atomic::fence(Ordering::SeqCst);
                let _ = std::ptr::read_volatile(last_word);
            }
            Ok(())
        }
    }

    impl Drop for MappedBarWindow {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                // SAFETY: Matches successful `mmap` in `mmap_window`.
                unsafe {
                    libc::munmap(self.ptr, self.len);
                }
            }
        }
    }

    impl TransferBackend for LinuxDevice {
        fn limits(&self) -> Result<Limits> {
            // FAST_INFO uses a formerly reserved word; older drivers return zero.
            let reported = self
                .query_fast_info()?
                .map(|fi| fi.max_dma_bytes as usize)
                .unwrap_or(0);
            let page = transfer::page_size()?;
            let (max_dma_bytes, max_dma_source) = if reported != 0 {
                (reported, "FAST_INFO")
            } else {
                let sysfs =
                    std::fs::read_to_string("/sys/module/aries_open/parameters/max_dma_bytes")
                        .ok()
                        .and_then(|s| s.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                if sysfs != 0 {
                    (
                        sysfs.clamp(page, 1024 * 1024 * 1024),
                        "sysfs module parameter",
                    )
                } else {
                    (
                        transfer::DEFAULT_MAX_DMA_BYTES,
                        "driver default, not reported",
                    )
                }
            };
            let mut rlimit = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            // SAFETY: rlimit points to writable storage of the correct type.
            let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rlimit) };
            let memlock_bytes = if rc == 0 && rlimit.rlim_cur != libc::RLIM_INFINITY {
                #[allow(
                    clippy::unnecessary_cast,
                    reason = "rlim_t can be narrower on 32-bit Linux"
                )]
                let limit = rlimit.rlim_cur as u64;
                Some(limit)
            } else {
                None
            };
            Ok(Limits {
                max_dma_bytes,
                max_dma_source,
                memlock_bytes,
                fd_pinned_bytes: transfer::MAX_FD_PINNED_BYTES,
                global_pinned_bytes: None,
            })
        }

        fn register(&self, buf: &mut [u8], direction: DmaDirection) -> Result<()> {
            let req = AriesDmaMemory {
                handle: std::ptr::null_mut(),
                user_ptr: buf.as_mut_ptr() as u64,
                byte_size: buf.len() as u64,
                direction: direction.as_u32(),
            };
            self.ioctl_raw(
                ARIES_IOC_DMA_ALLOC,
                (&req as *const AriesDmaMemory) as usize,
                "ARIES_IOC_DMA_ALLOC",
            )?;
            Ok(())
        }

        fn unregister(&self, ptr: u64, size: usize, direction: DmaDirection) -> Result<()> {
            let req = AriesDmaMemory {
                handle: std::ptr::null_mut(),
                user_ptr: ptr,
                byte_size: size as u64,
                direction: direction.as_u32(),
            };
            self.ioctl_raw(
                ARIES_IOC_DMA_FREE,
                (&req as *const AriesDmaMemory) as usize,
                "ARIES_IOC_DMA_FREE",
            )?;
            Ok(())
        }

        fn submit(
            &self,
            addr: u64,
            buf: &mut [u8],
            direction: DmaDirection,
            poll_timeout_us: Option<u32>,
        ) -> Result<()> {
            let ptr = buf.as_mut_ptr() as u64;
            let size = buf.len() as u64;
            let timeout = poll_timeout_us.unwrap_or(20_000);
            if self.has_polled_dma
                && self.poll_threshold > 0
                && buf.len() <= self.poll_threshold as usize
            {
                let job = DmaPollJob {
                    phy_addr: addr,
                    user_ptr: ptr,
                    byte_size: size,
                    byte_offset: 0,
                    direction: direction.as_u32(),
                    poll_timeout_us: timeout,
                    flags: ARIES_OPEN_DMA_FORCE_POLL,
                };
                match self.ioctl_raw(
                    ARIES_OPEN_IOC_DMA_POLL,
                    (&job as *const DmaPollJob) as usize,
                    "ARIES_OPEN_IOC_DMA_POLL",
                ) {
                    Ok(_) => return Ok(()),
                    Err(IoctlError::Sys { errno, .. }) if errno == libc::ENOTTY => {}
                    Err(err) => return Err(err),
                }
            }
            let job = AriesDmaJob {
                handle: std::ptr::null_mut(),
                phy_addr: addr,
                user_ptr: ptr,
                byte_size: size,
                byte_offset: 0,
                direction: direction.as_u32(),
            };
            self.ioctl_raw(
                ARIES_IOC_DMA_TRANSACTION,
                (&job as *const AriesDmaJob) as usize,
                "ARIES_IOC_DMA_TRANSACTION",
            )?;
            Ok(())
        }
    }

    impl AriesDevice for LinuxDevice {
        fn backend_name(&self) -> &'static str {
            if self.has_fast_abi.load(Ordering::Relaxed) {
                "linux-aries-open-fast"
            } else {
                "linux-aries-std"
            }
        }

        fn driver_info(&self) -> Result<DriverInfo> {
            let mut raw = DriverInfoRaw::default();
            self.ioctl_raw(
                ARIES_IOC_DRIVER_INFO,
                (&mut raw as *mut DriverInfoRaw) as usize,
                "ARIES_IOC_DRIVER_INFO",
            )?;
            Ok(raw.decode())
        }

        fn fast_info(&self) -> Result<Option<FastInfo>> {
            self.query_fast_info()
        }

        fn telemetry(&self) -> Result<HardwareTelemetry> {
            Ok(HardwareTelemetry {
                temperature_c: self
                    .ioctl_raw(ARIES_IOC_GET_TEMPERATURE, 0, "GET_TEMPERATURE")
                    .unwrap_or(0),
                temperature_misc_c: self
                    .ioctl_raw(ARIES_IOC_GET_TEMPERATURE_MISC, 0, "GET_TEMPERATURE_MISC")
                    .unwrap_or(0),
                total_power_mw: self
                    .ioctl_raw(ARIES_IOC_GET_TOTAL_POWER, 0, "GET_TOTAL_POWER")
                    .unwrap_or(0),
                total_voltage_mv: self
                    .ioctl_raw(ARIES_IOC_GET_TOTAL_VOLTAGE, 0, "GET_TOTAL_VOLTAGE")
                    .unwrap_or(0),
                total_current_ma: self
                    .ioctl_raw(ARIES_IOC_GET_TOTAL_CURRENT, 0, "GET_TOTAL_CURRENT")
                    .unwrap_or(0),
                extra_power_mw: self
                    .ioctl_raw(ARIES_IOC_GET_EXTRA_POWER, 0, "GET_EXTRA_POWER")
                    .unwrap_or(0),
                extra_voltage_mv: self
                    .ioctl_raw(ARIES_IOC_GET_EXTRA_VOLTAGE, 0, "GET_EXTRA_VOLTAGE")
                    .unwrap_or(0),
                extra_current_ma: self
                    .ioctl_raw(ARIES_IOC_GET_EXTRA_CURRENT, 0, "GET_EXTRA_CURRENT")
                    .unwrap_or(0),
                npu_clock_mhz: {
                    let raw = self
                        .ioctl_raw(ARIES_IOC_GET_CLOCK_NPU, 0, "GET_CLOCK_NPU")
                        .unwrap_or(0);
                    if raw > 100_000 { raw / 1_000_000 } else { raw }
                },
                noc_clock_mhz: {
                    let raw = self
                        .ioctl_raw(ARIES_IOC_GET_CLOCK_NOC, 0, "GET_CLOCK_NOC")
                        .unwrap_or(0);
                    if raw > 100_000 { raw / 1_000_000 } else { raw }
                },
                fan_duty_percent: self
                    .ioctl_raw(ARIES_IOC_GET_FAN_DUTY, 0, "GET_FAN_DUTY")
                    .unwrap_or(0),
                chip_id: self
                    .ioctl_raw(ARIES_IOC_GET_CHIP_ID, 0, "GET_CHIP_ID")
                    .unwrap_or(0),
                fw_crc: self.ioctl_raw(ARIES_IOC_GET_CRC, 0, "GET_CRC").unwrap_or(0) as u32,
                active_fds: self
                    .ioctl_raw(ARIES_IOC_GET_FD_COUNT, 0, "GET_FD_COUNT")
                    .unwrap_or(0),
            })
        }

        fn alloc_ddr(
            &self,
            byte_size: u64,
            align_log2: u8,
            fixed_addr: Option<u64>,
        ) -> Result<u64> {
            let mut req = AriesMemory {
                handle: std::ptr::null_mut(),
                phy_addr: fixed_addr.unwrap_or(0),
                byte_size,
                byte_alignment_bits: u32::from(align_log2 & 0x1f),
                hash_code: 0,
            };
            self.ioctl_raw(
                ARIES_IOC_ALLOC_NPU_DDR,
                (&mut req as *mut AriesMemory) as usize,
                "ARIES_IOC_ALLOC_NPU_DDR",
            )?;
            Ok(req.phy_addr)
        }

        fn free_ddr(&self, phy_addr: u64) -> Result<()> {
            let req = AriesMemory {
                handle: std::ptr::null_mut(),
                phy_addr,
                byte_size: 0,
                byte_alignment_bits: 0,
                hash_code: 0,
            };
            self.ioctl_raw(
                ARIES_IOC_FREE_NPU_DDR,
                (&req as *const AriesMemory) as usize,
                "ARIES_IOC_FREE_NPU_DDR",
            )?;
            Ok(())
        }

        fn dma_write(&self, npu_phy_addr: u64, src: &[u8]) -> Result<()> {
            let _guard = self.transfer_lock.lock().expect("DMA transfer lock");
            transfer::write(self, self.chunk_bytes, npu_phy_addr, src, None)
        }

        fn dma_read(&self, npu_phy_addr: u64, dst: &mut [u8]) -> Result<()> {
            let _guard = self.transfer_lock.lock().expect("DMA transfer lock");
            transfer::read(self, self.chunk_bytes, npu_phy_addr, dst, None)
        }

        fn dma_write_fast(
            &self,
            npu_phy_addr: u64,
            src: &[u8],
            poll_timeout_us: u32,
        ) -> Result<()> {
            let _guard = self.transfer_lock.lock().expect("DMA transfer lock");
            transfer::write(
                self,
                self.chunk_bytes,
                npu_phy_addr,
                src,
                Some(poll_timeout_us),
            )
        }

        fn dma_read_fast(
            &self,
            npu_phy_addr: u64,
            dst: &mut [u8],
            poll_timeout_us: u32,
        ) -> Result<()> {
            let _guard = self.transfer_lock.lock().expect("DMA transfer lock");
            transfer::read(
                self,
                self.chunk_bytes,
                npu_phy_addr,
                dst,
                Some(poll_timeout_us),
            )
        }

        fn dma_pin(&self, user_ptr: u64, byte_size: u64, direction: DmaDirection) -> Result<()> {
            if byte_size == 0 {
                return Ok(());
            }
            let dma_mem = AriesDmaMemory {
                handle: std::ptr::null_mut(),
                user_ptr,
                byte_size,
                direction: direction.as_u32(),
            };
            self.ioctl_raw(
                ARIES_IOC_DMA_ALLOC,
                (&dma_mem as *const AriesDmaMemory) as usize,
                "ARIES_IOC_DMA_ALLOC",
            )?;
            Ok(())
        }

        fn dma_unpin(&self, user_ptr: u64, byte_size: u64, direction: DmaDirection) -> Result<()> {
            if byte_size == 0 {
                return Ok(());
            }
            let dma_mem = AriesDmaMemory {
                handle: std::ptr::null_mut(),
                user_ptr,
                byte_size,
                direction: direction.as_u32(),
            };
            self.ioctl_raw(
                ARIES_IOC_DMA_FREE,
                (&dma_mem as *const AriesDmaMemory) as usize,
                "ARIES_IOC_DMA_FREE",
            )?;
            Ok(())
        }

        fn dma_write_pinned(
            &self,
            npu_phy_addr: u64,
            pinned_base_ptr: u64,
            byte_offset: u32,
            src: &[u8],
        ) -> Result<()> {
            if src.is_empty() {
                return Ok(());
            }
            let byte_size = src.len() as u64;
            let use_poll = self.poll_threshold > 0 && byte_size <= u64::from(self.poll_threshold);
            if use_poll && self.has_fast_abi.load(Ordering::Relaxed) {
                let pjob = DmaPollJob {
                    phy_addr: npu_phy_addr,
                    user_ptr: pinned_base_ptr,
                    byte_size,
                    byte_offset,
                    direction: DMA_TO_DEVICE,
                    poll_timeout_us: 20_000,
                    flags: ARIES_OPEN_DMA_FORCE_POLL,
                };
                self.ioctl_raw(
                    ARIES_OPEN_IOC_DMA_POLL,
                    (&pjob as *const DmaPollJob) as usize,
                    "ARIES_OPEN_IOC_DMA_POLL",
                )?;
            } else {
                let job = AriesDmaJob {
                    handle: std::ptr::null_mut(),
                    phy_addr: npu_phy_addr,
                    user_ptr: pinned_base_ptr,
                    byte_size,
                    byte_offset,
                    direction: DMA_TO_DEVICE,
                };
                self.ioctl_raw(
                    ARIES_IOC_DMA_TRANSACTION,
                    (&job as *const AriesDmaJob) as usize,
                    "ARIES_IOC_DMA_TRANSACTION",
                )?;
            }
            Ok(())
        }

        fn dma_read_pinned(
            &self,
            npu_phy_addr: u64,
            pinned_base_ptr: u64,
            byte_offset: u32,
            dst: &mut [u8],
        ) -> Result<()> {
            if dst.is_empty() {
                return Ok(());
            }
            let byte_size = dst.len() as u64;
            let use_poll = self.poll_threshold > 0 && byte_size <= u64::from(self.poll_threshold);
            if use_poll && self.has_fast_abi.load(Ordering::Relaxed) {
                let pjob = DmaPollJob {
                    phy_addr: npu_phy_addr,
                    user_ptr: pinned_base_ptr,
                    byte_size,
                    byte_offset,
                    direction: DMA_FROM_DEVICE,
                    poll_timeout_us: 20_000,
                    flags: ARIES_OPEN_DMA_FORCE_POLL,
                };
                self.ioctl_raw(
                    ARIES_OPEN_IOC_DMA_POLL,
                    (&pjob as *const DmaPollJob) as usize,
                    "ARIES_OPEN_IOC_DMA_POLL",
                )?;
            } else {
                let job = AriesDmaJob {
                    handle: std::ptr::null_mut(),
                    phy_addr: npu_phy_addr,
                    user_ptr: pinned_base_ptr,
                    byte_size,
                    byte_offset,
                    direction: DMA_FROM_DEVICE,
                };
                self.ioctl_raw(
                    ARIES_IOC_DMA_TRANSACTION,
                    (&job as *const AriesDmaJob) as usize,
                    "ARIES_IOC_DMA_TRANSACTION",
                )?;
            }
            Ok(())
        }

        fn lock_cores(
            &self,
            requested: CoreSelection,
            mode: LockCoreMode,
        ) -> Result<CoreLockGrant> {
            let mut req = CoreSelectionWithMode {
                selection: requested,
                mode: mode as u32,
                last_lock_count: 0,
                current_lock_count: 0,
            };
            self.ioctl_raw(
                ARIES_IOC_LOCK_CORES,
                (&mut req as *mut CoreSelectionWithMode) as usize,
                "ARIES_IOC_LOCK_CORES",
            )?;
            Ok(CoreLockGrant {
                selection: req.selection,
                last_lock_count: req.last_lock_count,
                current_lock_count: req.current_lock_count,
            })
        }

        fn unlock_cores(&self, selection: CoreSelection) -> Result<()> {
            self.ioctl_raw(
                ARIES_IOC_UNLOCK_CORES,
                (&selection as *const CoreSelection) as usize,
                "ARIES_IOC_UNLOCK_CORES",
            )?;
            Ok(())
        }

        fn post_infer(&self, selection: CoreSelection) -> Result<()> {
            self.ioctl_raw(
                ARIES_IOC_POST_INFER,
                (&selection as *const CoreSelection) as usize,
                "ARIES_IOC_POST_INFER",
            )?;
            Ok(())
        }

        fn post_infer_cq(&self, selection: CoreSelection, cq_value: u32) -> Result<()> {
            let req = CoreSelectionWithValue {
                selection,
                value: cq_value,
            };
            self.ioctl_raw(
                ARIES_IOC_POST_INFER_CQ,
                (&req as *const CoreSelectionWithValue) as usize,
                "ARIES_IOC_POST_INFER_CQ",
            )?;
            Ok(())
        }

        fn wait_done(&self, selection: CoreSelection, timeout_ms: u64) -> Result<()> {
            let req = CoreSelectionWithTimeout {
                selection,
                timeout_ms: timeout_ms as libc::c_long,
            };
            match self.ioctl_raw(
                ARIES_IOC_WAIT_DONE,
                (&req as *const CoreSelectionWithTimeout) as usize,
                "ARIES_IOC_WAIT_DONE",
            ) {
                Ok(_) => Ok(()),
                Err(IoctlError::Sys { errno, .. }) if errno == libc::ETIMEDOUT => {
                    Err(IoctlError::Timeout { timeout_ms })
                }
                Err(e) => Err(e),
            }
        }

        fn submit_batch(&self, ops: &[CqBatchOp]) -> Result<u32> {
            if ops.is_empty() {
                return Ok(0);
            }
            if !self.has_fast_abi.load(Ordering::Relaxed) || ops.len() > ARIES_OPEN_MAX_BATCH_OPS {
                let mut total = 0u32;
                for op in ops {
                    let sel = CoreSelection::from_bitmask(op.core_mask);
                    if (op.flags & ARIES_OPEN_OP_USE_CQ) != 0 {
                        self.post_infer_cq(sel, op.cq_value)?;
                    } else {
                        self.post_infer(sel)?;
                    }
                    total += 1;
                    if (op.flags & ARIES_OPEN_OP_WAIT_DONE) != 0 {
                        let t = if op.timeout_ms == 0 {
                            5000
                        } else {
                            u64::from(op.timeout_ms)
                        };
                        self.wait_done(sel, t)?;
                    }
                }
                return Ok(total);
            }

            let mut batch = CqBatch {
                count: ops.len() as u32,
                submitted: 0,
                flags: 0,
                reserved: 0,
                ops: [CqBatchOp::default(); ARIES_OPEN_MAX_BATCH_OPS],
            };
            batch.ops[..ops.len()].copy_from_slice(ops);
            self.ioctl_raw(
                ARIES_OPEN_IOC_SUBMIT_BATCH,
                (&mut batch as *mut CqBatch) as usize,
                "ARIES_OPEN_IOC_SUBMIT_BATCH",
            )?;
            Ok(batch.submitted)
        }

        fn process_snapshots(&self) -> Result<Vec<ProcessInfo>> {
            self.ioctl_raw(ARIES_IOC_CAPTURE_SNAPSHOT, 0, "CAPTURE_SNAPSHOT")?;
            let mut out = Vec::new();
            loop {
                let mut res = SnapshotResult::default();
                let r = self.ioctl_raw(
                    ARIES_IOC_READ_SNAPSHOT,
                    (&mut res as *mut SnapshotResult) as usize,
                    "READ_SNAPSHOT",
                );
                if r.is_err() || res.eos {
                    break;
                }
                out.push(res.info);
            }
            let _ = self.ioctl_raw(ARIES_IOC_RELEASE_SNAPSHOT, 0, "RELEASE_SNAPSHOT");
            Ok(out)
        }

        fn read_done_toggle(&self) -> Result<Option<u32>> {
            const PAGE: u64 = ARIES_REG_NPU_DONE_TOGGLE & !(BAR4_PAGE_SIZE - 1);
            // Read-only: the page also holds clock and monitor registers.
            let win = self.done_toggle_page.get_or_init(|| {
                self.mmap_window_prot(PAGE, BAR4_PAGE_SIZE as usize, libc::PROT_READ)
                    .ok()
            });
            match win {
                Some(win) => win
                    .read32((ARIES_REG_NPU_DONE_TOGGLE - PAGE) as usize)
                    .map(Some),
                None => Ok(None),
            }
        }

        fn reg_read32(&self, phys_off: u64) -> Result<u32> {
            let mut buf = [0u8; 4];
            // SAFETY: File descriptor is owned by self; 4-byte aligned pread on driver BAR window.
            let n = unsafe {
                libc::pread(
                    self.file.as_raw_fd(),
                    buf.as_mut_ptr() as *mut libc::c_void,
                    4,
                    phys_off as libc::off_t,
                )
            };
            if n != 4 {
                return Err(IoctlError::Io(std::io::Error::last_os_error()));
            }
            Ok(u32::from_le_bytes(buf))
        }

        fn reg_write32(&self, phys_off: u64, val: u32) -> Result<()> {
            let buf = val.to_le_bytes();
            // SAFETY: File descriptor is owned by self; 4-byte aligned pwrite on driver BAR window.
            let n = unsafe {
                libc::pwrite(
                    self.file.as_raw_fd(),
                    buf.as_ptr() as *const libc::c_void,
                    4,
                    phys_off as libc::off_t,
                )
            };
            if n != 4 {
                return Err(IoctlError::Io(std::io::Error::last_os_error()));
            }
            Ok(())
        }

        fn bar4_write_cached(&self, phys_addr: u64, data: &[u8]) -> Result<bool> {
            if data.is_empty()
                || (phys_addr & 3) != 0
                || (data.len() & 3) != 0
                || phys_addr < BAR4_START
            {
                return Ok(false);
            }
            let page_base = phys_addr & !(BAR4_PAGE_SIZE - 1);
            let page_off = (phys_addr - page_base) as usize;
            if page_off + data.len() > BAR4_PAGE_SIZE as usize
                || page_base + BAR4_PAGE_SIZE > BAR4_END
            {
                return Ok(false);
            }
            let Some(base_ptr) = self.bar4_page_ptr(page_base) else {
                return Ok(false);
            };
            // SAFETY: `base_ptr` belongs to an active 4 KiB BAR4 `MappedBarWindow` kept alive
            // for `&self`; `page_off + data.len() <= 4096` and 4-byte alignment verified above.
            unsafe {
                let dst = base_ptr.add(page_off) as *mut u32;
                let last_word = super::write_bar4_words32(dst, data);
                #[cfg(target_arch = "x86_64")]
                std::arch::x86_64::_mm_sfence();
                #[cfg(not(target_arch = "x86_64"))]
                std::sync::atomic::fence(Ordering::SeqCst);
                // Non-posted PCIe readback of the LAST written dword drains all WC bursts for
                // this BAR4 block to device SRAM before any subsequent BAR2 core launch.
                let _ = std::ptr::read_volatile(last_word);
            }
            Ok(true)
        }

        fn bar4_write_regs_batch(&self, writes: &[(u64, u32)]) -> Result<bool> {
            if writes.is_empty() {
                return Ok(true);
            }
            // Track the last written register per distinct touched 4 KiB BAR4 page (each core's
            // IMEM / RMI SRAM is a separate AXI endpoint) so every touched core flushes cleanly.
            let mut readbacks: [(u64, *const u32); 16] = [(0, std::ptr::null()); 16];
            let mut rb_len = 0usize;
            for &(phys_addr, val) in writes {
                if (phys_addr & 3) != 0 || !(BAR4_START..BAR4_END).contains(&phys_addr) {
                    return Ok(false);
                }
                let page_base = phys_addr & !(BAR4_PAGE_SIZE - 1);
                let page_off = (phys_addr - page_base) as usize;
                let Some(base_ptr) = self.bar4_page_ptr(page_base) else {
                    return Ok(false);
                };
                // SAFETY: `base_ptr` is a valid 4 KiB BAR4 mapping; `page_off` is 4-byte aligned < 4096.
                unsafe {
                    let dst = base_ptr.add(page_off) as *mut u32;
                    std::ptr::write_volatile(dst, val);
                    if !super::upsert_page_readback(
                        &mut readbacks,
                        &mut rb_len,
                        page_base,
                        dst as *const u32,
                    ) {
                        super::flush_bar4_readbacks(&readbacks[..rb_len]);
                        rb_len = 0;
                        let _ = super::upsert_page_readback(
                            &mut readbacks,
                            &mut rb_len,
                            page_base,
                            dst as *const u32,
                        );
                    }
                }
            }
            // Flush write-combining buffers once, then issue one non-posted PCIe readback per
            // touched BAR4 page on its last written dword.
            // SAFETY: All pointers in `readbacks[..rb_len]` are valid mapped BAR4 register addresses.
            unsafe {
                super::flush_bar4_readbacks(&readbacks[..rb_len]);
            }
            Ok(true)
        }

        fn bar4_write_blocks_batch(&self, writes: &[(u64, &[u8])]) -> Result<bool> {
            if writes.is_empty() {
                return Ok(true);
            }
            // Validate all blocks up front before issuing any MMIO writes (stack fast path up to
            // 16 blocks, Vec fallback for larger multi-core batches).
            let mut stack_buf: [(u64, *mut u32, &[u8]); 16] = [(0, std::ptr::null_mut(), &[]); 16];
            let mut heap_buf: Vec<(u64, *mut u32, &[u8])> = Vec::new();
            let resolved: &mut [(u64, *mut u32, &[u8])] = if writes.len() <= stack_buf.len() {
                &mut stack_buf[..writes.len()]
            } else {
                heap_buf.resize(writes.len(), (0, std::ptr::null_mut(), &[]));
                &mut heap_buf
            };
            for (idx, &(phys_addr, data)) in writes.iter().enumerate() {
                if data.is_empty()
                    || (phys_addr & 3) != 0
                    || (data.len() & 3) != 0
                    || phys_addr < BAR4_START
                {
                    return Ok(false);
                }
                let page_base = phys_addr & !(BAR4_PAGE_SIZE - 1);
                let page_off = (phys_addr - page_base) as usize;
                if page_off + data.len() > BAR4_PAGE_SIZE as usize
                    || page_base + BAR4_PAGE_SIZE > BAR4_END
                {
                    return Ok(false);
                }
                let Some(base_ptr) = self.bar4_page_ptr(page_base) else {
                    return Ok(false);
                };
                // SAFETY: `page_off + data.len() <= 4096` and 4-byte aligned on valid BAR4 page.
                let dst = unsafe { base_ptr.add(page_off) as *mut u32 };
                resolved[idx] = (page_base, dst, data);
            }
            let mut readbacks: [(u64, *const u32); 16] = [(0, std::ptr::null()); 16];
            let mut rb_len = 0usize;
            // SAFETY: Every pointer and byte slice was validated above against its 4 KiB BAR4 page.
            unsafe {
                for &(page_base, dst, data) in resolved.iter() {
                    let last_word = super::write_bar4_words32(dst, data);
                    if !super::upsert_page_readback(
                        &mut readbacks,
                        &mut rb_len,
                        page_base,
                        last_word,
                    ) {
                        super::flush_bar4_readbacks(&readbacks[..rb_len]);
                        rb_len = 0;
                        let _ = super::upsert_page_readback(
                            &mut readbacks,
                            &mut rb_len,
                            page_base,
                            last_word,
                        );
                    }
                }
                super::flush_bar4_readbacks(&readbacks[..rb_len]);
            }
            Ok(true)
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use super::*;

    pub struct LinuxDevice {
        path: PathBuf,
    }

    impl LinuxDevice {
        pub fn open<P: AsRef<Path>>(_path: P, _monitor_only: bool) -> Result<Self> {
            Err(IoctlError::UnsupportedPlatform)
        }

        pub fn path(&self) -> &Path {
            &self.path
        }
    }

    impl AriesDevice for LinuxDevice {
        fn backend_name(&self) -> &'static str {
            "unsupported"
        }
        fn driver_info(&self) -> Result<DriverInfo> {
            Err(IoctlError::UnsupportedPlatform)
        }
        fn fast_info(&self) -> Result<Option<FastInfo>> {
            Err(IoctlError::UnsupportedPlatform)
        }
        fn telemetry(&self) -> Result<HardwareTelemetry> {
            Err(IoctlError::UnsupportedPlatform)
        }
        fn alloc_ddr(&self, _: u64, _: u8, _: Option<u64>) -> Result<u64> {
            Err(IoctlError::UnsupportedPlatform)
        }
        fn free_ddr(&self, _: u64) -> Result<()> {
            Err(IoctlError::UnsupportedPlatform)
        }
        fn dma_write(&self, _: u64, _: &[u8]) -> Result<()> {
            Err(IoctlError::UnsupportedPlatform)
        }
        fn dma_read(&self, _: u64, _: &mut [u8]) -> Result<()> {
            Err(IoctlError::UnsupportedPlatform)
        }
        fn lock_cores(&self, _: CoreSelection, _: LockCoreMode) -> Result<CoreLockGrant> {
            Err(IoctlError::UnsupportedPlatform)
        }
        fn unlock_cores(&self, _: CoreSelection) -> Result<()> {
            Err(IoctlError::UnsupportedPlatform)
        }
        fn post_infer(&self, _: CoreSelection) -> Result<()> {
            Err(IoctlError::UnsupportedPlatform)
        }
        fn post_infer_cq(&self, _: CoreSelection, _: u32) -> Result<()> {
            Err(IoctlError::UnsupportedPlatform)
        }
        fn wait_done(&self, _: CoreSelection, _: u64) -> Result<()> {
            Err(IoctlError::UnsupportedPlatform)
        }
        fn process_snapshots(&self) -> Result<Vec<ProcessInfo>> {
            Err(IoctlError::UnsupportedPlatform)
        }
    }
}

pub use imp::LinuxDevice;
#[cfg(target_os = "linux")]
pub use imp::MappedBarWindow;

/// Write a non-empty 4-byte-aligned BAR4 payload using strictly 32-bit DWORD volatile stores
/// (never 64-bit QWORD MMIO stores) and return a pointer to the final written dword for WC tail
/// readback.
///
/// # Safety
/// `dst` must be 4-byte aligned and valid for `data.len()` bytes; `data.len()` must be a non-zero
/// multiple of 4.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[inline]
unsafe fn write_bar4_words32(dst: *mut u32, data: &[u8]) -> *const u32 {
    let words = data.as_chunks::<4>().0;
    debug_assert!(!words.is_empty() && data.len().is_multiple_of(4));
    // SAFETY: Caller guarantees `dst` is 4-byte aligned and valid for `words.len()` `u32` stores.
    unsafe {
        for (i, chunk) in words.iter().enumerate() {
            std::ptr::write_volatile(dst.add(i), u32::from_le_bytes(*chunk));
        }
        dst.add(words.len() - 1) as *const u32
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[inline]
fn upsert_page_readback<T: Copy, const N: usize>(
    entries: &mut [(u64, T); N],
    len: &mut usize,
    page_base: u64,
    target: T,
) -> bool {
    for entry in &mut entries[..*len] {
        if entry.0 == page_base {
            entry.1 = target;
            return true;
        }
    }
    if *len < N {
        entries[*len] = (page_base, target);
        *len += 1;
        return true;
    }
    false
}

#[cfg(target_os = "linux")]
#[inline]
unsafe fn flush_bar4_readbacks(readbacks: &[(u64, *const u32)]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `_mm_sfence` is guaranteed available on all x86_64 CPUs (SSE2 baseline).
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    for &(_, ptr) in readbacks {
        if !ptr.is_null() {
            // SAFETY: Caller guarantees every recorded pointer points to a valid BAR4 dword.
            let _ = unsafe { std::ptr::read_volatile(ptr) };
        }
    }
}

#[cfg(test)]
mod bar4_flush_tests {
    use super::{upsert_page_readback, write_bar4_words32};

    #[test]
    fn bar4_words32_writes_strict_dwords_and_returns_tail_pointer() {
        let mut backing = [0u32; 8];
        let payload: Vec<u8> = [
            0x0102_0304u32,
            0x0506_0708,
            0x090A_0B0C,
            0x0D0E_0F10,
            0x2021_2223,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
        // Start at an odd u32 index (4-byte aligned, NOT 8-byte aligned) to confirm strict 32-bit
        // word writes without QWORD alignment assumptions.
        // SAFETY: `backing[1..6]` is 5 valid 4-byte-aligned `u32` slots matching `payload.len()`.
        let tail = unsafe { write_bar4_words32(backing.as_mut_ptr().add(1), &payload) };
        assert_eq!(tail, unsafe { backing.as_ptr().add(5) });
        assert_eq!(
            backing,
            [
                0,
                0x0102_0304,
                0x0506_0708,
                0x090A_0B0C,
                0x0D0E_0F10,
                0x2021_2223,
                0,
                0,
            ]
        );
    }

    #[test]
    fn bar4_page_readback_tracks_last_dword_per_core_page() {
        let mut readbacks = [(0u64, 0u64); 10];
        let mut len = 0usize;
        // Multiple dwords to Cluster 0 Global RMI + all 4 Local Core RMIs
        for (page, addr) in [
            (0x1_08c0_0000u64, 0x1_08c0_0000u64),
            (0x1_08c0_0000u64, 0x1_08c0_000cu64),
            (0x1_00c0_0000u64, 0x1_00c0_0000u64),
            (0x1_00c0_0000u64, 0x1_00c0_000cu64),
            (0x1_01c0_0000u64, 0x1_01c0_000cu64),
            (0x1_02c0_0000u64, 0x1_02c0_000cu64),
            (0x1_03c0_0000u64, 0x1_03c0_000cu64),
        ] {
            assert!(upsert_page_readback(&mut readbacks, &mut len, page, addr));
        }
        assert_eq!(
            len, 5,
            "every distinct core BAR4 page must flush separately"
        );
        assert_eq!(
            &readbacks[..len],
            &[
                (0x1_08c0_0000, 0x1_08c0_000c),
                (0x1_00c0_0000, 0x1_00c0_000c),
                (0x1_01c0_0000, 0x1_01c0_000c),
                (0x1_02c0_0000, 0x1_02c0_000c),
                (0x1_03c0_0000, 0x1_03c0_000c),
            ]
        );
    }
}
