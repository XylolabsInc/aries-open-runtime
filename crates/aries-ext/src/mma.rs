// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `@MMA` `"xylo_ext"` extractor working directly on `aries-mxq`'s parsed MessagePack metadata.

use std::path::Path;

use aries_mxq::{MxqArchive, MxqFile, msgpack};

use crate::error::Result;
use crate::schema::{XYLO_EXT_MMA_KEY, XyloExt};

/// Extract `@MMA["xylo_ext"]` directly from an `aries_mxq::MxqArchive`.
pub fn extract_xylo_ext_from_archive(archive: &MxqArchive<'_>) -> Result<Option<XyloExt>> {
    let mma_raw = archive.mma_bytes();
    if mma_raw.is_empty() {
        return Ok(None);
    }
    let (mp_val, _consumed) = msgpack::decode(mma_raw)?;
    let Some(ext_mp) = mp_val.get(XYLO_EXT_MMA_KEY) else {
        return Ok(None);
    };
    let ext_json = ext_mp.to_json();
    let ext: XyloExt = serde_json::from_value(ext_json)?;
    Ok(Some(ext))
}

/// Parse an `.mxq` byte slice via `aries-mxq` and extract `@MMA["xylo_ext"]`.
pub fn extract_xylo_ext_from_bytes(raw: &[u8]) -> Result<Option<XyloExt>> {
    let archive = MxqArchive::parse(raw)?;
    extract_xylo_ext_from_archive(&archive)
}

/// Memory-map an `.mxq` file via `aries-mxq` and extract `@MMA["xylo_ext"]`.
pub fn extract_xylo_ext_from_file<P: AsRef<Path>>(path: P) -> Result<Option<XyloExt>> {
    let file = MxqFile::open(path)?;
    let archive = file.parse()?;
    extract_xylo_ext_from_archive(&archive)
}
