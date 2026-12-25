<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Model files, tensor formats and the C library

Load only packs and model files from sources you trust: they contain instructions that the card runs.

## `.mxq` files

`aries-rt` reads `.mxq` versions 7 and 8 for the MLA100 (`aries-rb`). `aries-rt inspect model.mxq --verify-checksums` shows a file's contents and compares its checksums. It also takes a bundle folder and compares the files with the SHA-256 values in `HF_RUNTIME_MANIFEST.json`.

`llm`, `vlm` and `asr` take the folder of a Hugging Face bundle. No code from the bundle runs on the host.

### Checks before a load

The card's memory is assigned at load time, so the loader patches the addresses in a program. The compiler's [FORMAT.md](https://github.com/XylolabsInc/aries-open-compiler/blob/main/FORMAT.md) describes the patch lists. Before it allocates card memory, the loader checks:

- that every memory address in a program is patched exactly once;
- that blocks with code are marked as code;
- the checksums of a plain `.mxq`, and the CRC-32 of every `.mxqpack` entry.

An error names the program and the word. The loader finds damaged files, not hostile ones. It can't read every instruction in programs from Mobilint's own compiler, so a missing patch there can go unnoticed.

A plain `.mxq` without patch lists runs only at the addresses it was compiled for. Load it as the first model on the card.

## Input and output formats

`run` and the C library take and return f32 values and convert them.

| Type code | Format | Conversion |
| --- | --- | --- |
| `0x0007` | Signed INT8 | `q = clamp(round(x / scale) + zero_point, -128, 127)`, ties to even; `x = (q - zero_point) * scale` |
| `0x8003` | FP16, little-endian | IEEE-754 half precision, ties to even |

The scale is one value per tensor or one per channel.

Tensors with several tokens are stored in blocks of 64 channels, `[channels / 64, tokens, 64]`. For FP16 this holds if the number of channels is a multiple of 64; otherwise the layout is `[tokens, channels]`.

## `.mxqpack` files

[FORMAT_EXT.md](https://github.com/XylolabsInc/aries-open-compiler/blob/main/FORMAT_EXT.md) in the compiler describes the file. `aries-rt bundle-inspect pack.mxqpack --verify` lists its entries and checks them.

- `min_runtime_version` is an optional manifest field holding a version such as `"0.2.0"`. After the header and manifest CRC-32 checks, the reader compares it with its own version and refuses the pack with both versions in the message if the pack needs a newer one. Packs without the field load without this check. Releases up to `v0.1.3` ignore it.
- ONNX packs (`onnx_plan_v2`, `onnx_plan_v3`): `onnx_pack_plan.json` has a `version`. Version 1 runs on every release. Version 2 adds the op `host_unary` with `func.type` `gelu_erf` (Gelu with `approximate = "none"`), `trunc`, `wrap` or `non_zero` (casts to integer types and BOOL). Version 3 adds more functions and the ops `host_binary`, `host_reduce_min`, `host_group_norm`, `host_conv_transpose2d`, `host_resample` and `host_recurrent`. Version 2 needs `v0.4.1` or later, version 3 needs `v0.5.0` or later. The compiler writes the lowest version that has all ops of the model.
- `pack-onnx` refuses a pack if the shape of a value doesn't fit its data, if two shapes can't be broadcast, or if a broadcast result has more than 2^30 elements. Its math functions don't use the host's C library, so results don't change with the C library version.
- 6-bit weights (`w6_planes_v1`) are stored as a 4-bit and a 2-bit part. The host sends each input twice, once multiplied by 4, and the NPU adds the two parts.

The Rust module `aries_ext::mesh` has collectives (`AllReduceSum`, `AllReduceAvg`, `AllGather`, `SendRecv`) for up to 8 cards. It has run only on mock devices, and no model uses it.

## C library (`libaries_open_rt`)

`crates/aries-ffi` builds a shared and a static library. The header is `crates/aries-ffi/include/aries_open_rt.h`.

| Function | Use |
| --- | --- |
| `aries_open_rt_open_device(path)`, `aries_open_rt_open_mock()` | Open the card or the mock device |
| `aries_open_rt_close(rt)` | Close it |
| `aries_open_rt_load_model(rt, mxq_path, mode)` | Load a model. Modes: `AUTO=0`, `SINGLE=1`, `MULTI=2`, `GLOBAL4=3`, `GLOBAL8=4` |
| `aries_open_rt_unload_model(model)` | Unload it |
| `aries_open_rt_input_count(model)`, `aries_open_rt_input_len(model, idx)` | Number and size of the inputs |
| `aries_open_rt_output_count(model)`, `aries_open_rt_output_len(model, idx)` | Number and size of the outputs |
| `aries_open_rt_infer_f32(...)` | Run and return the first output |
| `aries_open_rt_infer_f32_multi(...)` | Run and return all outputs |
| `aries_open_rt_infer_multi_f32(...)` | Run with several inputs and return all outputs |
| `aries_open_rt_inspect_mxq(path, verify_checksums, &info)` | Read a file's metadata |
| `aries_open_rt_telemetry(rt, &tel)` | Read power, clocks and temperature |
| `aries_open_rt_last_error()` | Text of the last error |

[profiler.md](profiler.md#rust-and-c-apis) lists the profiling functions.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
