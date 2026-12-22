// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Shared chunking and staging logic for the real and mock DMA backends.

use crate::device::{AriesDevice, DmaDirection};
use crate::error::{IoctlError, Result};
use std::io::Write;
use std::mem::ManuallyDrop;
use std::time::Duration;

pub(crate) const DEFAULT_CHUNK_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const DEFAULT_MAX_DMA_BYTES: usize = 256 * 1024 * 1024;
pub(crate) const MAX_FD_PINNED_BYTES: u64 = 1024 * 1024 * 1024;
const RETRIES: usize = 2;

#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub max_dma_bytes: usize,
    pub max_dma_source: &'static str,
    pub memlock_bytes: Option<u64>,
    pub fd_pinned_bytes: u64,
    pub global_pinned_bytes: Option<u64>,
}

impl Limits {
    fn describe(self) -> String {
        let memlock = self.memlock_bytes.map_or_else(
            || "unlimited or unavailable".into(),
            |v| format!("{v} bytes"),
        );
        let global = self
            .global_pinned_bytes
            .map_or_else(|| "not exposed".into(), |v| format!("{v} bytes"));
        format!(
            "driver max DMA {} bytes ({}), per-fd pin limit {} bytes (driver baseline), global pin limit {global}, RLIMIT_MEMLOCK {memlock}",
            self.max_dma_bytes, self.max_dma_source, self.fd_pinned_bytes
        )
    }
}

pub(crate) trait TransferBackend: AriesDevice {
    fn limits(&self) -> Result<Limits>;
    fn register(&self, buf: &mut [u8], direction: DmaDirection) -> Result<()>;
    fn unregister(&self, ptr: u64, size: usize, direction: DmaDirection) -> Result<()>;
    fn submit(
        &self,
        addr: u64,
        buf: &mut [u8],
        direction: DmaDirection,
        poll_timeout_us: Option<u32>,
    ) -> Result<()>;
}

pub(crate) fn page_size() -> Result<usize> {
    #[cfg(unix)]
    {
        // SAFETY: sysconf has no pointer arguments and does not mutate Rust state.
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page = usize::try_from(size).unwrap_or(0);
        if page.is_power_of_two() {
            return Ok(page);
        }
        Err(IoctlError::InvalidArgument(
            "could not determine system page size".into(),
        ))
    }
    #[cfg(not(unix))]
    {
        Ok(4096)
    }
}

pub(crate) fn validate_chunk_bytes(bytes: usize) -> Result<usize> {
    let page = page_size()?;
    if bytes < page {
        return Err(IoctlError::InvalidArgument(format!(
            "DMA chunk size {bytes} bytes is below one system page ({page} bytes)"
        )));
    }
    Ok(bytes)
}

#[cfg(target_os = "linux")]
pub(crate) fn chunk_bytes_from_env() -> Result<usize> {
    match std::env::var("ARIES_DMA_CHUNK_BYTES") {
        Ok(value) => {
            let size = value.parse::<usize>().map_err(|_| {
                IoctlError::InvalidArgument(format!(
                    "ARIES_DMA_CHUNK_BYTES must be a decimal byte count, got {value:?}"
                ))
            })?;
            validate_chunk_bytes(size)
        }
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_CHUNK_BYTES),
        Err(e) => Err(IoctlError::InvalidArgument(format!(
            "invalid ARIES_DMA_CHUNK_BYTES: {e}"
        ))),
    }
}

fn resource_error(err: &IoctlError) -> bool {
    matches!(err, IoctlError::Sys { errno, .. } if *errno == libc::ENOMEM || *errno == libc::EAGAIN)
}

fn retry<T>(mut f: impl FnMut() -> Result<T>) -> Result<T> {
    for n in 0..RETRIES {
        match f() {
            Err(e) if resource_error(&e) => std::thread::sleep(Duration::from_millis(1 << n)),
            other => return other,
        }
    }
    f()
}

struct Registration<'a, B: TransferBackend> {
    backend: &'a B,
    storage: &'a mut Vec<u8>,
    ptr: u64,
    size: usize,
    direction: DmaDirection,
    active: bool,
}

impl<B: TransferBackend> Registration<'_, B> {
    fn release(&mut self, uncertain: bool) -> Result<()> {
        // DMA_FREE can consume the registration even on error. Never retry it in Drop.
        self.active = false;
        // Keep the backing storage if unregister panics before confirming release.
        let storage = ManuallyDrop::new(std::mem::take(self.storage));
        let result = self.backend.unregister(self.ptr, self.size, self.direction);
        if uncertain || result.is_err() {
            let bytes = storage.len();
            let _ = writeln!(
                std::io::stderr(),
                "aries-ioctl: leaking {bytes}-byte staging allocation after unconfirmed DMA or DMA_FREE failure"
            );
        } else {
            *self.storage = ManuallyDrop::into_inner(storage);
        }
        result
    }
}

impl<B: TransferBackend> Drop for Registration<'_, B> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.release(true);
        }
        if !self.storage.is_empty() {
            self.backend.dma_host_release(self.ptr, self.size);
        }
    }
}

pub(crate) enum HostBuffer<'a> {
    Upload(&'a [u8]),
    Download(&'a mut [u8]),
}

impl HostBuffer<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Upload(buf) => buf.len(),
            Self::Download(buf) => buf.len(),
        }
    }
}

pub(crate) fn write<B: TransferBackend>(
    backend: &B,
    chunk_bytes: usize,
    addr: u64,
    src: &[u8],
    poll_timeout_us: Option<u32>,
) -> Result<()> {
    transfer(
        backend,
        chunk_bytes,
        addr,
        HostBuffer::Upload(src),
        poll_timeout_us,
    )
}

pub(crate) fn read<B: TransferBackend>(
    backend: &B,
    chunk_bytes: usize,
    addr: u64,
    dst: &mut [u8],
    poll_timeout_us: Option<u32>,
) -> Result<()> {
    transfer(
        backend,
        chunk_bytes,
        addr,
        HostBuffer::Download(dst),
        poll_timeout_us,
    )
}

fn transfer<B: TransferBackend>(
    backend: &B,
    chunk_bytes: usize,
    addr: u64,
    mut host: HostBuffer<'_>,
    poll_timeout_us: Option<u32>,
) -> Result<()> {
    let total = host.len();
    if total == 0 {
        return Ok(());
    }
    let last = u64::try_from(total - 1)
        .map_err(|_| IoctlError::InvalidArgument("DMA size exceeds u64".into()))?;
    addr.checked_add(last).ok_or_else(|| {
        IoctlError::InvalidArgument(format!(
            "DMA address range 0x{addr:x} + {total} bytes overflows"
        ))
    })?;
    let page = page_size()?;
    validate_chunk_bytes(chunk_bytes)?;
    let limits = backend.limits()?;
    let max_chunk = chunk_bytes.min(limits.max_dma_bytes);
    if max_chunk < page {
        return Err(IoctlError::DmaResource {
            requested: total,
            staging: page,
            limits: limits.describe(),
            cause: format!("DMA limit is below one system page ({page} bytes)"),
        });
    }
    let mut chunk = (max_chunk / page) * page;
    let capacity = chunk.min(total);
    let allocation_size = capacity.checked_add(page - 1).ok_or_else(|| {
        IoctlError::InvalidArgument("DMA staging allocation size overflows".into())
    })?;
    let mut storage = Vec::new();
    storage
        .try_reserve_exact(allocation_size)
        .map_err(|e| IoctlError::DmaResource {
            requested: total,
            staging: capacity,
            limits: limits.describe(),
            cause: format!("host staging allocation failed: {e}"),
        })?;
    storage.resize(allocation_size, 0);
    let alignment = storage.as_ptr().align_offset(page);
    let direction = match host {
        HostBuffer::Upload(_) => DmaDirection::ToDevice,
        HostBuffer::Download(_) => DmaDirection::FromDevice,
    };
    let mut offset = 0usize;

    while offset < total {
        let mut size = chunk.min(total - offset);
        let mut registration = loop {
            let stage = &mut storage[alignment..alignment + size];
            match retry(|| backend.register(stage, direction)) {
                Ok(()) => {
                    break Registration {
                        backend,
                        ptr: stage.as_ptr() as u64,
                        storage: &mut storage,
                        size,
                        direction,
                        active: true,
                    };
                }
                Err(e) if resource_error(&e) && size > page => {
                    size = ((size / 2) / page).max(1) * page;
                    chunk = chunk.min(size);
                }
                Err(e) if resource_error(&e) => {
                    return Err(IoctlError::DmaResource {
                        requested: total,
                        staging: size,
                        limits: limits.describe(),
                        cause: format!(
                            "{e}; a page-aligned registration needs {} pinned bytes",
                            size.div_ceil(page) * page
                        ),
                    });
                }
                Err(e) => return Err(e),
            }
        };

        // The driver re-pins a second mapping for shorter transactions. Keep the
        // registration and transaction sizes identical; re-register the tail below.
        let mut outcome = Ok(());
        while total - offset >= size {
            let buf = &mut registration.storage[alignment..alignment + size];
            if let HostBuffer::Upload(src) = &host {
                buf.copy_from_slice(&src[offset..offset + size]);
            }
            let card_addr = addr + offset as u64;
            if let Err(e) = retry(|| backend.submit(card_addr, buf, direction, poll_timeout_us)) {
                outcome = Err(if resource_error(&e) {
                    IoctlError::DmaResource {
                        requested: total,
                        staging: size,
                        limits: limits.describe(),
                        cause: e.to_string(),
                    }
                } else {
                    e
                });
                break;
            }
            if let HostBuffer::Download(dst) = &mut host {
                dst[offset..offset + size].copy_from_slice(buf);
            }
            offset += size;
        }
        // Older drivers could report successful DMA_FREE after an unconfirmed stop.
        let uncertain = outcome.as_ref().is_err_and(IoctlError::dma_uncertain);
        let released = registration.release(uncertain);
        match (outcome, released) {
            (Err(transfer), Err(release)) => {
                return Err(IoctlError::DmaCleanup {
                    transfer: transfer.to_string(),
                    release: release.to_string(),
                });
            }
            (Err(e), _) | (_, Err(e)) => return Err(e),
            (Ok(()), Ok(())) => {}
        }
    }
    Ok(())
}
