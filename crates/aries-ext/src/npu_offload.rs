// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! `pack-llm --npu-offload`: the plan for running a whole decode step on the NPU, so that only
//! the token ID and its position cross PCIe per token and only the argmax ID comes back.
//!
//! The hybrid path runs projections, `lm_head` and the sharded argmax on the NPU and everything
//! else on the host. None of the instruction layouts that would move the remaining ops has a
//! silicon run yet, and an unproven layout is refused (rule 5): the compiler emits no offload
//! streams, so no pack declares [`NPU_OFFLOAD_FEATURE`]. This module holds the per-token op
//! inventory, the device-resident KV cache layout and the per-token PCIe contract, and refuses
//! an offload run before any device open.

use std::ffi::OsStr;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde::Deserialize;

use crate::archive::{KNOWN_REQUIRED_FEATURES, MXQP_HEADER_SIZE, MXQP_VERSION, MxqPackHeader};

/// MXQP v2 `required_features` token an NPU offload pack declares. An archive open refuses it;
/// only the `--npu-offload` preflight recognises it.
pub const NPU_OFFLOAD_FEATURE: &str = "npu_offload_v1";

/// Environment variable that selects [`ExecPlacement::NpuOffload`] when set to `1`.
pub const NPU_OFFLOAD_ENV: &str = "ARIES_NPU_OFFLOAD";

/// Where a `pack-llm` decode step runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ExecPlacement {
    /// Projections, `lm_head` and argmax on the NPU, every other op on the host.
    #[default]
    Hybrid,
    /// The whole decode step on the NPU.
    NpuOffload,
}

impl ExecPlacement {
    /// Resolve the placement from the `--npu-offload` flag and [`NPU_OFFLOAD_ENV`]. The flag
    /// wins and the environment is then not read.
    pub fn resolve(flag: bool) -> Result<Self, String> {
        if flag {
            return Ok(Self::NpuOffload);
        }
        Self::from_flag_and_env(false, std::env::var_os(NPU_OFFLOAD_ENV).as_deref())
    }

    /// [`ExecPlacement::resolve`] with the environment value passed in. Unset selects
    /// [`ExecPlacement::Hybrid`], `1` selects [`ExecPlacement::NpuOffload`], and any other
    /// value is an error.
    pub fn from_flag_and_env(flag: bool, env: Option<&OsStr>) -> Result<Self, String> {
        if flag {
            return Ok(Self::NpuOffload);
        }
        match env {
            None => Ok(Self::Hybrid),
            Some(v) if v == "1" => Ok(Self::NpuOffload),
            Some(v) => Err(format!(
                "{NPU_OFFLOAD_ENV} must be unset or 1, got {:?}; unset it for the hybrid path",
                v.to_string_lossy()
            )),
        }
    }
}

/// Where an op runs on the hybrid path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    Host,
    Npu,
}

/// What an op needs before an offload pack may run it on the NPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffloadStatus {
    /// The hybrid path already runs it on the NPU.
    OnNpuToday,
    /// A candidate layout exists; the named silicon probe has to pass first.
    NeedsSiliconProbe { probe: &'static str },
    /// No proven primitive covers it.
    Blocked { reason: &'static str },
    /// Stays on the host by design: light per-token work next to the projections. Only
    /// attention (KV append, q·Kᵀ, softmax, P·V) is an NPU target.
    HostByDesign,
}

/// One op of a decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOp {
    pub name: &'static str,
    pub hybrid: Placement,
    pub offload: OffloadStatus,
    /// What is proven and what is not, for ops that need a probe.
    pub note: &'static str,
}

const KT: &str = "offload-v10, offload-v12";

/// The per-token op inventory of a decode step.
pub const DECODE_OPS: [DecodeOp; 15] = [
    DecodeOp {
        name: "embedding",
        hybrid: Placement::Host,
        offload: OffloadStatus::HostByDesign,
        note: "",
    },
    DecodeOp {
        name: "rmsnorm",
        hybrid: Placement::Host,
        offload: OffloadStatus::HostByDesign,
        note: "",
    },
    DecodeOp {
        name: "qk_norm",
        hybrid: Placement::Host,
        offload: OffloadStatus::HostByDesign,
        note: "",
    },
    DecodeOp {
        name: "rope",
        hybrid: Placement::Host,
        offload: OffloadStatus::HostByDesign,
        note: "the rotated q, k and v rows go to the NPU attention",
    },
    DecodeOp {
        name: "kv_append",
        hybrid: Placement::Host,
        offload: OffloadStatus::NeedsSiliconProbe { probe: KT },
        note: "v: one 64 B line per position into a resident W8 V tile (C1/C2 stores ran clean); k: a VEC lanes-to-rows move (flag 0x10, or 0x12 for a new tile) into a resident W8 Kᵀ tile, no capture yet",
    },
    DecodeOp {
        name: "attention_qk",
        hybrid: Placement::Host,
        offload: OffloadStatus::NeedsSiliconProbe { probe: KT },
        note: "an ordinary MAC with q rows as activations and the Kᵀ tile as W8 weights, once the tile exists",
    },
    DecodeOp {
        name: "softmax",
        hybrid: Placement::Host,
        offload: OffloadStatus::NeedsSiliconProbe {
            probe: "offload-v38, offload-e0r, offload-e8r, offload-f3sm",
        },
        note: "row max across lanes (VEC flag 0x38), MAC broadcast, E0 s - max, exp table, masked ones-MAC sum, reciprocal, E8 scale on multi-row geometry; 0x38 and multi-row E0/E8 have no capture",
    },
    DecodeOp {
        name: "attention_pv",
        hybrid: Placement::Host,
        offload: OffloadStatus::NeedsSiliconProbe {
            probe: "offload-attn-parity",
        },
        note: "p rows as A16 activations, V tiles as W8 weights; needs softmax on the NPU first",
    },
    DecodeOp {
        name: "residual_add",
        hybrid: Placement::Host,
        offload: OffloadStatus::HostByDesign,
        note: "",
    },
    DecodeOp {
        name: "silu_mul",
        hybrid: Placement::Host,
        offload: OffloadStatus::HostByDesign,
        note: "",
    },
    DecodeOp {
        name: "a16_quant",
        hybrid: Placement::Host,
        offload: OffloadStatus::HostByDesign,
        note: "divides the attention output by the softmax sum unless the E8 scale runs on the NPU",
    },
    DecodeOp {
        name: "o16_dequant",
        hybrid: Placement::Host,
        offload: OffloadStatus::HostByDesign,
        note: "",
    },
    DecodeOp {
        name: "projections",
        hybrid: Placement::Npu,
        offload: OffloadStatus::OnNpuToday,
        note: "",
    },
    DecodeOp {
        name: "lm_head",
        hybrid: Placement::Npu,
        offload: OffloadStatus::OnNpuToday,
        note: "",
    },
    DecodeOp {
        name: "argmax",
        hybrid: Placement::Npu,
        offload: OffloadStatus::OnNpuToday,
        note: "",
    },
];

/// Names of the ops the hybrid path runs on the host, in inventory order.
pub fn ops_on_host() -> Vec<&'static str> {
    DECODE_OPS
        .iter()
        .filter(|op| op.hybrid == Placement::Host)
        .map(|op| op.name)
        .collect()
}

/// Names of the NPU-target ops (attention) still on the host, in inventory order.
pub fn attention_ops_on_host() -> Vec<&'static str> {
    DECODE_OPS
        .iter()
        .filter(|op| op.hybrid == Placement::Host && op.offload != OffloadStatus::HostByDesign)
        .map(|op| op.name)
        .collect()
}

/// Bytes per KV line: the granularity of the proven 64 B stores.
pub const KV_LINE_BYTES: u64 = 64;
/// Alignment of every (layer, KV head, K|V) region of a [`ResidentKvLayout`].
pub const KV_REGION_ALIGN: u64 = 4096;

/// Device-resident KV cache layout for an offload decode step.
///
/// For each layer, for each KV head, a K region and then a V region, each starting 4 KiB
/// aligned. A K row (one position of one KV head) is A16 planar: `head_dim / 64` `PL_HL_S8S8`
/// K-tiles of 128 B (64 B of high bytes, then 64 B of low bytes), the layout the projections
/// read, `head_dim * 2` bytes in all. A V row is a W8 weight-layout row of `head_dim` bytes,
/// `head_dim / 64` lines of 64 B: the line-granular append the C1/C2 probes proved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentKvLayout {
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
    max_ctx: usize,
    k_region: u64,
    v_region: u64,
    total: u64,
}

impl ResidentKvLayout {
    /// Build the layout. Refuses zero dimensions, a `head_dim` that is not a multiple of 64 and
    /// sizes that overflow `u64`.
    pub fn new(
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
        max_ctx: usize,
    ) -> Result<Self, String> {
        if layers == 0 || kv_heads == 0 || head_dim == 0 || max_ctx == 0 {
            return Err(format!(
                "resident KV layout needs non-zero dimensions, got layers={layers} kv_heads={kv_heads} head_dim={head_dim} max_ctx={max_ctx}"
            ));
        }
        if !(head_dim as u64).is_multiple_of(KV_LINE_BYTES) {
            return Err(format!(
                "resident KV layout needs head_dim to be a multiple of {KV_LINE_BYTES} (whole 64 B lines per plane), got {head_dim}"
            ));
        }
        let overflow = || "resident KV layout size overflows u64".to_string();
        let head_dim = head_dim as u64;
        let ctx = max_ctx as u64;
        let k_region = head_dim
            .checked_mul(2)
            .and_then(|row| ctx.checked_mul(row))
            .and_then(|b| b.checked_next_multiple_of(KV_REGION_ALIGN))
            .ok_or_else(overflow)?;
        let v_region = ctx
            .checked_mul(head_dim)
            .and_then(|b| b.checked_next_multiple_of(KV_REGION_ALIGN))
            .ok_or_else(overflow)?;
        let total = (layers as u64)
            .checked_mul(kv_heads as u64)
            .and_then(|pairs| pairs.checked_mul(k_region.checked_add(v_region)?))
            .ok_or_else(overflow)?;
        Ok(Self {
            layers,
            kv_heads,
            head_dim: head_dim as usize,
            max_ctx,
            k_region,
            v_region,
            total,
        })
    }

    /// Bytes of one K row (one position of one KV head).
    pub fn k_row_bytes(&self) -> u64 {
        self.head_dim as u64 * 2
    }

    /// Bytes of one V row (one position of one KV head).
    pub fn v_row_bytes(&self) -> u64 {
        self.head_dim as u64
    }

    /// Bytes of one K region, rounded up to 4 KiB.
    pub fn k_region_bytes(&self) -> u64 {
        self.k_region
    }

    /// Bytes of one V region, rounded up to 4 KiB.
    pub fn v_region_bytes(&self) -> u64 {
        self.v_region
    }

    /// Bytes of the whole cache.
    pub fn total_bytes(&self) -> u64 {
        self.total
    }

    fn pair_base(&self, layer: usize, head: usize, pos: usize) -> Result<u64, String> {
        if layer >= self.layers {
            return Err(format!(
                "KV layer {layer} out of range (layers={})",
                self.layers
            ));
        }
        if head >= self.kv_heads {
            return Err(format!(
                "KV head {head} out of range (kv_heads={})",
                self.kv_heads
            ));
        }
        if pos >= self.max_ctx {
            return Err(format!(
                "KV position {pos} out of range (max_ctx={})",
                self.max_ctx
            ));
        }
        let pair = layer as u64 * self.kv_heads as u64 + head as u64;
        Ok(pair * (self.k_region + self.v_region))
    }

    /// Byte offset of the K row of `(layer, head, pos)` from the start of the cache.
    pub fn k_row_offset(&self, layer: usize, head: usize, pos: usize) -> Result<u64, String> {
        let base = self.pair_base(layer, head, pos)?;
        Ok(base + pos as u64 * self.k_row_bytes())
    }

    /// Byte offset of the V row of `(layer, head, pos)` from the start of the cache.
    pub fn v_row_offset(&self, layer: usize, head: usize, pos: usize) -> Result<u64, String> {
        let base = self.pair_base(layer, head, pos)?;
        Ok(base + self.k_region + pos as u64 * self.v_row_bytes())
    }

    /// Refuse the layout when it does not fit in `available_bytes` of device DRAM.
    pub fn check_budget(&self, available_bytes: u64) -> Result<(), String> {
        if self.total > available_bytes {
            return Err(format!(
                "resident KV cache needs {} bytes ({:.2} MiB) but only {available_bytes} bytes ({:.2} MiB) are available",
                self.total,
                self.total as f64 / (1024.0 * 1024.0),
                available_bytes as f64 / (1024.0 * 1024.0),
            ));
        }
        Ok(())
    }
}

/// What crosses PCIe into the card per offload decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenStep {
    pub token_id: u32,
    pub position: u32,
}

impl TokenStep {
    /// `token_id` then `position`, both little-endian.
    pub fn to_le_bytes(self) -> [u8; 8] {
        let mut out = [0u8; 8];
        out[..4].copy_from_slice(&self.token_id.to_le_bytes());
        out[4..].copy_from_slice(&self.position.to_le_bytes());
        out
    }
}

/// PCIe bytes per offload decode step: (in, out). In is a [`TokenStep`], out the `u32` argmax ID.
pub const fn offload_pcie_bytes_per_token() -> (usize, usize) {
    (size_of::<TokenStep>(), size_of::<u32>())
}

/// Why an `--npu-offload` run is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OffloadRefusal {
    /// The pack does not declare [`NPU_OFFLOAD_FEATURE`].
    NoOffloadStreams,
    /// The pack declares [`NPU_OFFLOAD_FEATURE`], but this runtime has no offload executor.
    NoExecutor,
    /// The pack's header or manifest could not be read.
    Pack(String),
}

impl fmt::Display for OffloadRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoOffloadStreams => write!(
                f,
                "pack carries no NPU offload streams ({NPU_OFFLOAD_FEATURE} is not in required_features). \
                 The compiler refuses to emit them until each instruction layout has a silicon receipt (rule 5). \
                 Attention ops still on the host: {}. Run without --npu-offload for the hybrid path",
                attention_ops_on_host().join(", ")
            ),
            Self::NoExecutor => write!(
                f,
                "pack declares {NPU_OFFLOAD_FEATURE}, but this runtime has no NPU offload executor: \
                 no offload instruction layout has a silicon receipt yet (rule 5). \
                 Run a hybrid pack without --npu-offload"
            ),
            Self::Pack(e) => write!(f, "cannot read required_features: {e}"),
        }
    }
}

impl std::error::Error for OffloadRefusal {}

/// Ok only when `required_features` declares [`NPU_OFFLOAD_FEATURE`].
pub fn require_offload_streams(required_features: &[String]) -> Result<(), OffloadRefusal> {
    if required_features.iter().any(|f| f == NPU_OFFLOAD_FEATURE) {
        Ok(())
    } else {
        Err(OffloadRefusal::NoOffloadStreams)
    }
}

#[derive(Deserialize)]
struct FeatureView {
    format_version: u16,
    #[serde(default)]
    required_features: Vec<String>,
}

fn check_offload_features(version: u16, features: &[String]) -> Result<(), String> {
    if version == MXQP_VERSION && !features.is_empty() {
        return Err("MXQP v1 bundle must not declare required_features".into());
    }
    for feat in features {
        if feat != NPU_OFFLOAD_FEATURE && !KNOWN_REQUIRED_FEATURES.contains(&feat.as_str()) {
            return Err(format!("unsupported MXQP required_feature '{feat}'"));
        }
    }
    Ok(())
}

/// Read a pack's `required_features` from its header and manifest only, without mapping the
/// payload or opening a device. Checks the header and manifest CRCs and accepts
/// [`NPU_OFFLOAD_FEATURE`] next to the tokens an archive open accepts.
pub fn read_required_features(pack: &Path) -> Result<Vec<String>, String> {
    let io = |what: &str, e: std::io::Error| format!("cannot {what}: {e}");
    let mut file = File::open(pack).map_err(|e| io("open the pack", e))?;
    let len = file.metadata().map_err(|e| io("stat the pack", e))?.len();
    let mut head = [0u8; MXQP_HEADER_SIZE];
    file.read_exact(&mut head)
        .map_err(|e| io("read the MXQP header", e))?;
    let header = MxqPackHeader::parse(&head).map_err(|e| e.to_string())?;
    if header.total_size != len {
        return Err(format!(
            "MXQP header total_size {} does not match the file size {len}",
            header.total_size
        ));
    }
    if header
        .manifest_offset
        .checked_add(header.manifest_size)
        .is_none_or(|end| end > len)
    {
        return Err("MXQP manifest runs past the end of the file".into());
    }
    let size = usize::try_from(header.manifest_size)
        .map_err(|_| "MXQP manifest does not fit in memory".to_string())?;
    let mut manifest = vec![0u8; size];
    file.seek(SeekFrom::Start(header.manifest_offset))
        .and_then(|_| file.read_exact(&mut manifest))
        .map_err(|e| io("read the MXQP manifest", e))?;
    let crc = crc32fast::hash(&manifest);
    if crc != header.manifest_crc32 {
        return Err(format!(
            "MXQP manifest CRC-32 mismatch (expected {:#010x}, computed {crc:#010x})",
            header.manifest_crc32
        ));
    }
    let view: FeatureView =
        serde_json::from_slice(&manifest).map_err(|e| format!("MXQP manifest: {e}"))?;
    if view.format_version != header.version {
        return Err(format!(
            "MXQP manifest format_version {} does not match header version {}",
            view.format_version, header.version
        ));
    }
    check_offload_features(header.version, &view.required_features)?;
    Ok(view.required_features)
}

/// Decide an `--npu-offload` run before any device open. This runtime has no offload executor,
/// so every outcome is a refusal; the variant says why.
pub fn offload_preflight(pack: &Path) -> OffloadRefusal {
    let features = match read_required_features(pack) {
        Ok(features) => features,
        Err(e) => return OffloadRefusal::Pack(e),
    };
    match require_offload_streams(&features) {
        Ok(()) => OffloadRefusal::NoExecutor,
        Err(refusal) => refusal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::archive::{
        FEATURE_A16_S8S8_V1, MXQP_MAGIC, MXQP_VERSION_EXTENDED, MxqPackArchive, MxqPackManifest,
        PAYLOAD_ALIGN, StreamChunkTable,
    };
    use crate::schema::XyloExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Qwen3-1.7B: 28 layers, 8 KV heads, head_dim 128, max_ctx 4096.
    fn qwen3_1_7b() -> ResidentKvLayout {
        ResidentKvLayout::new(28, 8, 128, 4096).unwrap()
    }

    #[test]
    fn qwen3_1_7b_resident_kv_sizes_and_offsets() {
        let kv = qwen3_1_7b();
        assert_eq!(kv.k_row_bytes(), 256);
        assert_eq!(kv.v_row_bytes(), 128);
        // 4096 * 256 = 1 MiB, 4096 * 128 = 512 KiB: both already 4 KiB multiples.
        assert_eq!(kv.k_region_bytes(), 1_048_576);
        assert_eq!(kv.v_region_bytes(), 524_288);
        // 28 * 8 pairs * 1.5 MiB = 336 MiB.
        assert_eq!(kv.total_bytes(), 352_321_536);
        assert_eq!(kv.k_row_offset(0, 0, 0), Ok(0));
        assert_eq!(kv.k_row_offset(0, 0, 5), Ok(1_280));
        assert_eq!(kv.v_row_offset(0, 0, 0), Ok(1_048_576));
        assert_eq!(kv.v_row_offset(0, 0, 5), Ok(1_049_216));
        assert_eq!(kv.k_row_offset(0, 1, 0), Ok(1_572_864));
        assert_eq!(kv.k_row_offset(1, 0, 0), Ok(12_582_912));
        // Last V row: pair 223 * 1.5 MiB + 1 MiB + 4095 * 128, ending exactly at the total.
        assert_eq!(kv.v_row_offset(27, 7, 4095), Ok(352_321_408));
        assert_eq!(352_321_408 + kv.v_row_bytes(), kv.total_bytes());
    }

    #[test]
    fn resident_kv_regions_start_4k_aligned() {
        // 3 positions: K 384 B and V 192 B, each rounded up to a 4 KiB region.
        let kv = ResidentKvLayout::new(1, 2, 64, 3).unwrap();
        assert_eq!(kv.k_region_bytes(), 4096);
        assert_eq!(kv.v_region_bytes(), 4096);
        assert_eq!(kv.total_bytes(), 16_384);
        assert_eq!(kv.k_row_offset(0, 1, 0), Ok(8_192));
        assert_eq!(kv.k_row_offset(0, 1, 2), Ok(8_448));
        assert_eq!(kv.v_row_offset(0, 1, 2), Ok(12_416));
        for head in 0..2 {
            assert_eq!(kv.k_row_offset(0, head, 0).unwrap() % KV_REGION_ALIGN, 0);
            assert_eq!(kv.v_row_offset(0, head, 0).unwrap() % KV_REGION_ALIGN, 0);
        }
    }

    #[test]
    fn resident_kv_refuses_bad_head_dim_and_dims() {
        let err = ResidentKvLayout::new(28, 8, 80, 4096).unwrap_err();
        assert!(err.contains("multiple of 64"), "{err}");
        assert!(err.contains("80"), "{err}");
        assert!(ResidentKvLayout::new(0, 8, 128, 4096).is_err());
        assert!(ResidentKvLayout::new(28, 8, 128, 0).is_err());
        assert!(ResidentKvLayout::new(usize::MAX, usize::MAX, 128, 4096).is_err());
    }

    #[test]
    fn resident_kv_refuses_out_of_range_indices() {
        let kv = qwen3_1_7b();
        let err = kv.k_row_offset(0, 0, 4096).unwrap_err();
        assert!(
            err.contains("position 4096") && err.contains("max_ctx=4096"),
            "{err}"
        );
        assert!(kv.v_row_offset(0, 0, 4096).is_err());
        assert!(kv.k_row_offset(28, 0, 0).is_err());
        assert!(kv.v_row_offset(0, 8, 0).is_err());
    }

    #[test]
    fn resident_kv_budget_check() {
        let kv = qwen3_1_7b();
        assert_eq!(kv.check_budget(352_321_536), Ok(()));
        assert_eq!(kv.check_budget(u64::MAX), Ok(()));
        let err = kv.check_budget(352_321_535).unwrap_err();
        assert!(
            err.contains("352321536") && err.contains("336.00 MiB"),
            "{err}"
        );
    }

    #[test]
    fn token_step_bytes_and_pcie_contract() {
        let step = TokenStep {
            token_id: 0x0001_E240,
            position: 7,
        };
        assert_eq!(step.to_le_bytes(), [0x40, 0xE2, 0x01, 0x00, 7, 0, 0, 0]);
        assert_eq!(offload_pcie_bytes_per_token(), (8, 4));
    }

    #[test]
    fn placement_defaults_to_hybrid_and_parses_env() {
        assert_eq!(ExecPlacement::default(), ExecPlacement::Hybrid);
        let env = |v: &str| Some(OsStr::new(v).to_owned());
        assert_eq!(
            ExecPlacement::from_flag_and_env(false, None),
            Ok(ExecPlacement::Hybrid)
        );
        assert_eq!(
            ExecPlacement::from_flag_and_env(false, env("1").as_deref()),
            Ok(ExecPlacement::NpuOffload)
        );
        for bad in ["0", "true", "", " 1"] {
            let err = ExecPlacement::from_flag_and_env(false, env(bad).as_deref()).unwrap_err();
            assert!(err.contains(NPU_OFFLOAD_ENV), "{err}");
            assert!(err.contains("must be unset or 1"), "{err}");
        }
        // The flag wins over any environment value.
        for v in [None, env("0"), env("junk")] {
            assert_eq!(
                ExecPlacement::from_flag_and_env(true, v.as_deref()),
                Ok(ExecPlacement::NpuOffload)
            );
        }
        assert_eq!(ExecPlacement::resolve(true), Ok(ExecPlacement::NpuOffload));
    }

    #[test]
    fn inventory_matches_the_audit() {
        let names: Vec<_> = DECODE_OPS.iter().map(|op| op.name).collect();
        assert_eq!(
            names,
            [
                "embedding",
                "rmsnorm",
                "qk_norm",
                "rope",
                "kv_append",
                "attention_qk",
                "softmax",
                "attention_pv",
                "residual_add",
                "silu_mul",
                "a16_quant",
                "o16_dequant",
                "projections",
                "lm_head",
                "argmax",
            ]
        );
        for op in &DECODE_OPS {
            let on_npu = op.hybrid == Placement::Npu;
            assert_eq!(
                on_npu,
                op.offload == OffloadStatus::OnNpuToday,
                "{}",
                op.name
            );
            if let OffloadStatus::NeedsSiliconProbe { probe } = op.offload {
                assert!(probe.starts_with("offload-"), "{}", op.name);
            }
        }
        let blocked: Vec<_> = DECODE_OPS
            .iter()
            .filter(|op| matches!(op.offload, OffloadStatus::Blocked { .. }))
            .map(|op| op.name)
            .collect();
        assert!(blocked.is_empty(), "{blocked:?}");
        assert_eq!(
            attention_ops_on_host(),
            ["kv_append", "attention_qk", "softmax", "attention_pv"]
        );
    }

    #[test]
    fn refusal_names_rule_5_and_the_host_ops() {
        let err = require_offload_streams(&[]).unwrap_err();
        assert_eq!(err, OffloadRefusal::NoOffloadStreams);
        let msg = err.to_string();
        assert!(msg.contains("no NPU offload streams"), "{msg}");
        assert!(msg.contains("silicon receipt (rule 5)"), "{msg}");
        assert!(msg.contains("without --npu-offload"), "{msg}");
        for op in attention_ops_on_host() {
            assert!(msg.contains(op), "{op}: {msg}");
        }
        for op in ["projections", "lm_head", "argmax", "rmsnorm", "silu_mul"] {
            assert!(!msg.contains(op), "{op}: {msg}");
        }
        let a16 = [FEATURE_A16_S8S8_V1.to_string()];
        assert_eq!(
            require_offload_streams(&a16),
            Err(OffloadRefusal::NoOffloadStreams)
        );
    }

    #[test]
    fn offload_feature_accepted_when_present() {
        let feats = [
            FEATURE_A16_S8S8_V1.to_string(),
            NPU_OFFLOAD_FEATURE.to_string(),
        ];
        assert_eq!(require_offload_streams(&feats), Ok(()));
    }

    struct TempPack(PathBuf);

    impl TempPack {
        fn new(bytes: &[u8]) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "aries-npu-offload-{}-{}.mxqpack",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::write(&path, bytes).unwrap();
            Self(path)
        }
    }

    impl Drop for TempPack {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// A header and manifest with no entries, padded to the first payload offset.
    fn manifest_only_pack(features: &[&str]) -> Vec<u8> {
        let version = if features.is_empty() {
            MXQP_VERSION
        } else {
            MXQP_VERSION_EXTENDED
        };
        let manifest = MxqPackManifest {
            format_version: version,
            bundle_name: "npu-offload-test".into(),
            default_chunk_bytes: 64 * 1024 * 1024,
            xylo_ext: XyloExt::default(),
            entries: Vec::new(),
            stream_chunks: StreamChunkTable {
                max_chunk_bytes: 64 * 1024 * 1024,
                chunks: Vec::new(),
            },
            expert_table: None,
            required_features: features.iter().map(|f| f.to_string()).collect(),
        };
        let mb = serde_json::to_vec(&manifest).unwrap();
        let toc_offset = (MXQP_HEADER_SIZE + mb.len()).next_multiple_of(8) as u64;
        let payload_offset = toc_offset.next_multiple_of(PAYLOAD_ALIGN);
        let mut hdr = [0u8; MXQP_HEADER_SIZE];
        hdr[0..4].copy_from_slice(&MXQP_MAGIC);
        hdr[4..6].copy_from_slice(&version.to_le_bytes());
        hdr[0x08..0x10].copy_from_slice(&(MXQP_HEADER_SIZE as u64).to_le_bytes());
        hdr[0x10..0x18].copy_from_slice(&(mb.len() as u64).to_le_bytes());
        hdr[0x18..0x1C].copy_from_slice(&crc32fast::hash(&mb).to_le_bytes());
        hdr[0x20..0x28].copy_from_slice(&toc_offset.to_le_bytes());
        hdr[0x28..0x30].copy_from_slice(&payload_offset.to_le_bytes());
        hdr[0x30..0x38].copy_from_slice(&payload_offset.to_le_bytes());
        let hcrc = crc32fast::hash(&hdr[0..0x3C]);
        hdr[0x3C..0x40].copy_from_slice(&hcrc.to_le_bytes());
        let mut out = hdr.to_vec();
        out.extend_from_slice(&mb);
        out.resize(payload_offset as usize, 0);
        out
    }

    #[test]
    fn archive_open_still_refuses_the_offload_feature() {
        let bytes = manifest_only_pack(&[NPU_OFFLOAD_FEATURE]);
        let Err(err) = MxqPackArchive::from_bytes(bytes) else {
            panic!("archive open accepted npu_offload_v1");
        };
        let err = err.to_string();
        assert!(
            err.contains("unsupported MXQP required_feature 'npu_offload_v1'"),
            "{err}"
        );
    }

    #[test]
    fn preflight_reads_features_without_an_archive_open() {
        let hybrid = TempPack::new(&manifest_only_pack(&[]));
        MxqPackArchive::open(&hybrid.0).unwrap();
        assert_eq!(read_required_features(&hybrid.0), Ok(Vec::new()));
        assert_eq!(
            offload_preflight(&hybrid.0),
            OffloadRefusal::NoOffloadStreams
        );

        let offload = TempPack::new(&manifest_only_pack(&[NPU_OFFLOAD_FEATURE]));
        assert_eq!(
            read_required_features(&offload.0),
            Ok(vec![NPU_OFFLOAD_FEATURE.to_string()])
        );
        let refusal = offload_preflight(&offload.0);
        assert_eq!(refusal, OffloadRefusal::NoExecutor);
        assert!(refusal.to_string().contains("rule 5"), "{refusal}");

        let unknown = TempPack::new(&manifest_only_pack(&["bogus_v9"]));
        let err = read_required_features(&unknown.0).unwrap_err();
        assert!(err.contains("'bogus_v9'"), "{err}");
        assert!(matches!(
            offload_preflight(&unknown.0),
            OffloadRefusal::Pack(_)
        ));

        let mut corrupt = manifest_only_pack(&[NPU_OFFLOAD_FEATURE]);
        corrupt[MXQP_HEADER_SIZE + 2] ^= 0x20;
        let corrupt = TempPack::new(&corrupt);
        let err = read_required_features(&corrupt.0).unwrap_err();
        assert!(err.contains("CRC-32"), "{err}");

        let missing = std::env::temp_dir().join("aries-npu-offload-missing.mxqpack");
        let refusal = offload_preflight(&missing);
        assert!(matches!(refusal, OffloadRefusal::Pack(_)), "{refusal}");
    }
}
