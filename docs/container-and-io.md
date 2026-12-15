# Container Loading, Relocations, Tensor I/O, and C ABI

How `aries-open-runtime` parses `.mxq` v7/v8 containers, relocates instructions across DDR banks, converts host tensors (`0x0007` INT8 and `0x8003` IEEE-754 FP16), consumes `@MMA xylo_ext` / `.mxqpack`, and exposes the `libaries_open_rt` C ABI (`crates/aries-mxq/`, `crates/aries-rt/src/{memory,quant,engine}.rs`, `crates/aries-ext/`, `crates/aries-ffi/`).

## `.mxq` v7 and v8 Parsing (`aries-mxq`)

`aries-mxq` parses `.mxq` containers directly from mapped or buffered bytes without allocating copies of weight blobs (`source: this repository's source code crates/aries-mxq/src/{parser,model,package}.rs; public HF .mxq inspection`):

- Header validation: verifies `".MXQ"` magic (`2e 4d 58 51`), `format_version` (`7` or `8`), `target_arch == 3` (`aries-rb` / MLA100), `flags == 0` (plain/unencrypted), and optional wrapping 32-bit byte-sum verification (`--verify-checksums`) over the entire file (excluding header bytes `0x14..0x18`) plus every embedded `@MMA`, `@IPT`/`@OPT` scale/zero-point/scatter-gather, and `@BIN` payload.
- Section decode order: component git revision table -> `@MMA` (pure-Rust MsgPack decoder) -> `@GCX` (MXQv8 20-byte header) -> `@BDY` bundles (`@MTA`, `@CRE`, `@IPT`, `@OPT`, `@SQL`, `@BIN`, `@RMI`, `@CAD`, and `@RLC` in v7 or `@INB` + `@IVG` in v8). Every record and section ends with the little-endian sentinel `0x7856_3412`.
- Hugging Face bundle loader (`MxqPackage`): resolves `HF_RUNTIME_MANIFEST.json`, `config.json`, `generation_config.json`, `tokenizer.json`, `model.safetensors`, and component `.mxq` files locally with SHA-256 verification and zero remote code execution.

## Relocation and Multi-Bank Address Mapping

Compiled `.mxq` blobs embed 40-bit NPU physical addresses starting at `0x8_0000_0000`. Because the kernel driver allocates contiguous spans dynamically inside `4 GiB` banks, `aries-rt` translates and patches instruction words prior to DDR upload (`source: this repository's source code crates/aries-rt/src/memory.rs; aries-open-compiler FORMAT.md`).

### `AddressMap` Modes

| Variant | When used | Translation rule |
| --- | --- | --- |
| `AddressMap::FlatDelta(delta)` | Single-bank models (`<= 4 GiB` total span) | Adds one signed byte offset `delta` to every DDR address `>= 0x8_0000_0000`. Zero delta skips patching. |
| `AddressMap::PerBank { bank_deltas: [Option<i64>; 4] }` | Multi-bank models (`> 4 GiB`, e.g., `Llama-3.1-8B-Instruct` spanning Banks 0 and 1) | Selects bank index `(compiled_addr - 0x8_0000_0000) >> 32` and applies that bank's independent allocation delta. |
| `AddressMap::Regions { entries, fallback_delta }` | Independent per-region placement | Binary-searches sorted `(orig_start, orig_end, new_start)` ranges and computes `(delta_lo, bank_delta)` per region. |

### Patch Site Mechanics (`L0`, `L1`, `L2`)

Both MXQv7 `@RLC` groups and MXQv8 `@INB` inline relocation tables store three lists of 64-bit instruction word indices (`byte_offset = word_idx * 8`) per `base_addr`:

- `L0` (`movi_sites`): patches the 32-bit immediate in `lo` of a `0x20` `MOVI` instruction by `wrapping_add(delta_lo)`.
- `L1` (`dma_load_sites`): updates the 4-bit source bank nibble (`bank_src`) inside a `0x0C` `DMA_LOAD` instruction when relocation moves a region to a different 4 GiB DDR bank.
- `L2` (`dma_store_sites`): updates the 4-bit destination bank nibble (`bank_dst`) inside a `0x0C` `DMA_STORE` instruction when relocation moves a region to a different 4 GiB DDR bank.

## Tensor Boundary Formats (`0x0007` INT8 and `0x8003` FP16)

`@IPT` and `@OPT` tensor descriptors select host-to-NPU and NPU-to-host data conversion via `dtype_code`, `tensor_flags`, `dynamic_axes`, `scales`, `zero_points`, and optional scatter-gather copy maps (`source: this repository's source code crates/aries-mxq/src/model.rs, crates/aries-rt/src/{engine,quant}.rs; black-box silicon probing on Qwen2-VL/Qwen3-VL/Qwen3-ASR`).

### `0x0007` Signed INT8

- Scalar and per-channel quantization: `q = clamp(round_ties_even(x / scale) + zp, -128, 127)` for inputs and `x = (q - zp) * scale` for outputs. `scales` has length `orig_shape[2]` when `(tensor_flags & 0x0001) != 0`, else `1`. `zero_points` carries 1 `i8` byte when `(tensor_flags & 0x2000) != 0`, else `0`.
- Scatter-gather host copy map (`(tensor_flags & 0x0002) != 0`): vision models pack logical HWC tensors into padded DMA buffers (for example, scattering `224 x 224 x 3` RGB to padded width `256`, or gathering `1,000` classifier logits from `1,024` padded bytes and `80` YOLO classes from `128` padded bytes). `crates/aries-rt/src/quant.rs` fuses quantize+scatter and gather+dequantize with runtime AVX2 SIMD dispatch on x86-64.
- Dynamic `tiled64` INT8 layout: for multi-token LLM prefill inputs (`seq_len > 1`, dynamic axis present), activations pack as `[C / 64, seq_len, 64]` (`byte_offset = (c / 64) * (seq_len * 64) + t * 64 + (c % 64)`). For dynamic outputs with `seq_len > 1`, `dequantize_i8_to_f32_last_token_into()` extracts the final token directly from tiled64 storage unless `ARIES_OUT_LINEAR` is set.

### `0x8003` IEEE-754 Binary16 (FP16): Flat vs `tiled64`

Multimodal vision/audio encoders and text decoder `inputs_embeds` in public `mobilint/*` VLM and ASR bundles use `dtype_code = 0x8003`, which hardware encodes as IEEE-754 binary16 (`f16`, 2 bytes per element, little-endian, round-to-nearest-even) rather than scaled INT16 (`source: black-box silicon probing; aries-open-runtime commit 4f3a23d` on `feat/rt-q2vl-q3asr-fix`).

| Case | Condition | Byte layout |
| --- | --- | --- |
| Flat FP16 | Single token (`seq_len == 1`), no dynamic axis, or `channels` not a non-zero multiple of 64 | Contiguous `[seq_len, channels]` little-endian `u16` IEEE-754 half floats (`pack_f32_to_f16` / `unpack_f16_to_f32_into`) |
| `tiled64` FP16 | Input with dynamic axis (`seq_len > 1`, `channels >= 64`, `channels % 64 == 0`), or output with `(tensor_flags & 0x08) != 0` and `tokens > 1`, `channels >= 64`, `channels % 64 == 0` | 64-channel tiled `[C / 64, seq_len, 64]` with 128-byte channel-block slices (`offset = ((c / 64) * seq_len + t) * 128 + (c % 64) * 2`) |

`quant.rs` includes an exhaustive unit test covering all `65,536` binary16 bit patterns (normal, subnormal, signed zero, ties-to-even, infinities, NaN) plus `tiled64` round-trip packing.

## `@MMA xylo_ext` and `.mxqpack` (`crates/aries-ext`)

`crates/aries-ext` adds open runtime capabilities without breaking compatibility with standard `.mxq` files (`source: this repository's source code crates/aries-ext/src/; aries-open-compiler FORMAT_EXT.md`):

- `xylo_ext` reader: extracts optional `xylo_dyn_params` (BAR4 register bindings), `xylo_arch` (self-contained model dimensions without `proxy_*.py`), `xylo_io_hints` (RGB/letterbox/YOLO/mel specs), `xylo_quant`, `xylo_mesh`, and `xylo_hybrid` (DAG linking NPU `.mxq` subgraphs with Rust host ops: `RmsNorm`, `LayerNorm`, `RoPE`, `SwiGLU`, `GeGLU`, `Softmax`, `TopK`, `YoloNms`, `RgbNormalize`, `MelSpectrogram`, `RouterTopK`).
- `.mxqpack` (`MXQP` v1) archive engine: validates the 64-byte header CRC-32, JSON manifest CRC-32, and 72-byte binary TOC entries (`stored_crc32`, `raw_crc32`, `raw_sha256`), decompresses `None`/`Lz4`/`Zstd` payloads, streams `<= 64 MiB` chunks via `StreamChunkTable`, and manages an LRU DDR pool of resident MoE experts via `ExpertTable`.
- Multi-card mesh coordinator (`mesh.rs`): orchestrates tensor/pipeline parallelism and host-staged collectives (`AllReduceSum`, `AllReduceAvg`, `AllGather`, `SendRecv`) across up to 8 MLA100 cards (`/dev/aries0`..`/dev/aries7`).

## C ABI (`libaries_open_rt`)

`crates/aries-ffi` builds a shared and static C library with header `crates/aries-ffi/include/aries_open_rt.h` (`source: this repository's source code crates/aries-ffi/`):

- Lifecycle: `aries_open_rt_open_device(path)`, `aries_open_rt_open_mock()`, `aries_open_rt_close(rt)`.
- Inspection & telemetry: `aries_open_rt_inspect_mxq(path, verify_checksums, &info)`, `aries_open_rt_telemetry(rt, &tel)`, `aries_open_rt_last_error()`.
- Model execution: `aries_open_rt_load_model(rt, mxq_path, mode)` (`AUTO=0`, `SINGLE=1`, `MULTI=2`, `GLOBAL4=3`, `GLOBAL8=4`), `aries_open_rt_unload_model(model)`, `aries_open_rt_output_count(model)`, `aries_open_rt_output_len(model, idx)`, `aries_open_rt_infer_f32(...)` (first output), and `aries_open_rt_infer_f32_multi(...)` (all output tensors).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
