<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Container loading, relocations, tensor I/O, and C ABI

`.mxq` v7/v8 parsing, multi-bank DDR relocations, `0x0007` INT8 and `0x8003` IEEE-754 FP16 tensor I/O, `@MMA xylo_ext`/`.mxqpack` (`MXQP` v1/v2), and `libaries_open_rt` (`crates/aries-mxq/`, `crates/aries-rt/src/{memory,quant,engine}.rs`, `crates/aries-ext/`, `crates/aries-ffi/`).

## `.mxq` v7 and v8 parsing (`aries-mxq`)

`aries-mxq` parses `.mxq` files from mapped or buffered bytes without copying weight blobs:

- Header checks: `".MXQ"` magic (`2e 4d 58 51`), `format_version` (`7` or `8`), `target_arch == 3` (`aries-rb` / MLA100), `flags == 0` (plain), and optional wrapping 32-bit byte-sum check (`--verify-checksums`) covering the file minus `0x14..0x18`, plus `@MMA`, `@IPT`/`@OPT` scales/zero-points/scatter-gather, and `@BIN` payloads.
- Section order: component git revision table -> `@MMA` (pure-Rust MsgPack) -> `@GCX` (MXQv8 20-byte header) -> `@BDY` bundles (`@MTA`, `@CRE`, `@IPT`, `@OPT`, `@SQL`, `@BIN`, `@RMI`, `@CAD`, and `@RLC` in v7 or `@INB` + `@IVG` in v8). Sentinel `0x7856_3412` closes every record and section.
- Hugging Face bundle loader (`MxqPackage`): resolves `HF_RUNTIME_MANIFEST.json`, `config.json`, `generation_config.json`, `tokenizer.json`, `model.safetensors`, and component `.mxq` files locally with SHA-256 checks and no remote code execution.

## Relocation and multi-bank address mapping

Compiled `.mxq` blobs embed NPU physical addresses from `0x8_0000_0000` (observed ranges fit in 36 bits, `<= 0xF_FFFF_FFFF`; DMA bank fields carry bits `35:32`). Because the driver allocates contiguous spans dynamically inside `4 GiB` banks, `aries-rt` patches instruction words before DDR upload.

### `AddressMap` modes

| Variant | When used | Translation rule |
| --- | --- | --- |
| `AddressMap::FlatDelta(delta)` | Single-bank models (`<= 4 GiB` span) | Adds one signed byte offset `delta` to every DDR address `>= 0x8_0000_0000` (skipped when `0`). |
| `AddressMap::PerBank { bank_deltas: [Option<i64>; 4] }` | Multi-bank models (`> 4 GiB`, e.g., `Llama-3.1-8B-Instruct` Banks 0 and 1; runtime caps at `ARIES_MAX_DDR_BANKS = 4` / `16 GiB`) | Selects bank `(compiled_addr - 0x8_0000_0000) >> 32` and applies that bank's delta. |
| `AddressMap::Regions { entries, fallback_delta }` | Independent per-region placement | Binary-searches sorted `(orig_start, orig_end, new_start)` ranges for `(delta_lo, bank_delta)`. |

### Patch site mechanics (`L0`, `L1`, `L2`)

MXQv7 `@RLC` groups and MXQv8 `@INB` inline relocation tables store three lists of 64-bit word indices (`byte_offset = word_idx * 8`) per `base_addr`:

- `L0` (`movi_sites`): adds `delta_lo` (`wrapping_add`) to `lo` of a `0x20` `MOVI` instruction.
- `L1` (`dma_load_sites`): updates the 4-bit source bank nibble (`bank_src`) in `0x0C` `DMA_LOAD` across 4 GiB banks.
- `L2` (`dma_store_sites`): updates the 4-bit destination bank nibble (`bank_dst`) in `0x0C` `DMA_STORE` across 4 GiB banks.

## Tensor boundary formats (`0x0007` INT8 and `0x8003` FP16)

`@IPT` and `@OPT` descriptors select host/NPU conversion via `dtype_code`, `tensor_flags`, `dynamic_axes`, `scales`, `zero_points`, and optional scatter-gather maps.

### `0x0007` signed INT8

- Scalar and per-channel quantization: `q = clamp(round_ties_even(x / scale) + zp, -128, 127)` for inputs and `x = (q - zp) * scale` for outputs. `scales` holds `orig_shape[2]` floats when `(tensor_flags & 0x0001) != 0`, else `1`; `zero_points` holds 1 `i8` byte when `(tensor_flags & 0x2000) != 0`, else `0`.
- Scatter-gather host copy map (`(tensor_flags & 0x0002) != 0`): vision models pack logical HWC tensors into padded DMA buffers (scattering `224 x 224 x 3` RGB to width `256`, or gathering `1,000` classifier logits from `1,024` B and `80` YOLO classes from `128` B). `crates/aries-rt/src/quant.rs` fuses quantize+scatter and gather+dequantize with runtime AVX-512F/AVX2 SIMD dispatch on x86-64.
- Dynamic `tiled64` INT8 layout: multi-token LLM prefill inputs (`seq_len > 1`, dynamic axis) pack as `[C / 64, seq_len, 64]` (`byte_offset = (c / 64) * (seq_len * 64) + t * 64 + (c % 64)`). For dynamic outputs with `seq_len > 1`, `dequantize_i8_to_f32_last_token_into()` extracts the last token directly unless `ARIES_OUT_LINEAR` is set.

### `0x8003` IEEE-754 binary16 (FP16): flat vs `tiled64`

Multimodal vision/audio encoders and text decoder `inputs_embeds` in `mobilint/*` VLM and ASR bundles use `dtype_code = 0x8003`, encoded as little-endian IEEE-754 binary16 (`f16`, 2 bytes/element, round-to-nearest-even) rather than scaled INT16.

| Case | Condition | Byte layout |
| --- | --- | --- |
| Flat FP16 | Single token (`seq_len == 1`), no dynamic axis, or `channels` not a non-zero multiple of 64 | Contiguous `[seq_len, channels]` LE `u16` IEEE-754 half floats (`pack_f32_to_f16` / `unpack_f16_to_f32_into`) |
| `tiled64` FP16 | Input with dynamic axis (`seq_len > 1`, `channels >= 64`, `channels % 64 == 0`), or output with `(tensor_flags & 0x08) != 0` and `tokens > 1`, `channels >= 64`, `channels % 64 == 0` | 64-channel tiled `[C / 64, seq_len, 64]` with 128-byte channel-block slices (`offset = ((c / 64) * seq_len + t) * 128 + (c % 64) * 2`) |

`quant.rs` covers all `65,536` binary16 bit patterns (normal, subnormal, signed zero, ties-to-even, infinities, NaN) plus `tiled64` round-trips in unit tests.

## `@MMA xylo_ext` and `.mxqpack` (`crates/aries-ext`)

- `xylo_ext` reader: extracts optional `xylo_dyn_params` (BAR4 register bindings), `xylo_arch` (self-contained model dims), `xylo_io_hints` (RGB/letterbox/YOLO/mel), `xylo_quant`, `xylo_mesh`, and `xylo_hybrid` (DAG of NPU `.mxq` subgraphs and Rust host ops: `RmsNorm`, `LayerNorm`, `RoPE`, `SwiGLU`, `GeGLU`, `Softmax`, `TopK`, `YoloNms`, `RgbNormalize`, `MelSpectrogram`, `RouterTopK`).
- `.mxqpack` (`MXQP` v1/v2) archive engine: checks the 64-byte header CRC-32, JSON manifest CRC-32, and 72-byte TOC entries (`stored_crc32`, `raw_crc32`, `raw_sha256`), decompresses `None`/`Lz4`/`Zstd` payloads, streams `<= 64 MiB` chunks via `StreamChunkTable`, and manages an LRU DDR pool of MoE experts via `ExpertTable`. `MXQP v2` gates extended features via header flags and manifest `required_features`: `hadamard_block_v1` (`0x0010`), `a16_s8s8_v1` (`0x0020`), and `batched_gemm_v1` (`0x0040`).
- Multi-card mesh coordinator (`mesh.rs`): runs tensor/pipeline parallelism and host-staged collectives (`AllReduceSum`, `AllReduceAvg`, `AllGather`, `SendRecv`) across up to 8 MLA100 cards (`/dev/aries0`..`/dev/aries7`).

## C ABI (`libaries_open_rt`)

`crates/aries-ffi` builds a shared and static C library with header `crates/aries-ffi/include/aries_open_rt.h`:

- Lifecycle: `aries_open_rt_open_device(path)`, `aries_open_rt_open_mock()`, `aries_open_rt_close(rt)`.
- Inspection and telemetry: `aries_open_rt_inspect_mxq(path, verify_checksums, &info)`, `aries_open_rt_telemetry(rt, &tel)`, `aries_open_rt_last_error()`.
- Execution: `aries_open_rt_load_model(rt, mxq_path, mode)` (`AUTO=0`, `SINGLE=1`, `MULTI=2`, `GLOBAL4=3`, `GLOBAL8=4`), `aries_open_rt_unload_model(model)`, `aries_open_rt_output_count(model)`, `aries_open_rt_output_len(model, idx)`, `aries_open_rt_infer_f32(...)` (first output), and `aries_open_rt_infer_f32_multi(...)` (all outputs).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
