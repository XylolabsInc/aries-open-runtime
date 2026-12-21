<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">aries-open-runtime</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="https://huggingface.co/collections/Xylolabs/mobilint-npu-6b21e5f45f42de7cebea5038"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

`aries-rt` loads and runs models on the Mobilint ARIES NPU (MLA100 card). It
reads `.mxq` files, including Mobilint's published `*-aries-rb` bundles, and
the `.mxqpack` bundles that
[aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler)
builds for LLMs and ONNX graphs. The repository also has a C library
(`libaries_open_rt`) and a trace profiler.

Without a card, `--mock` swaps in a software device that checks memory
placement, DMA and scheduling but does not compute real outputs, and
`--cpu-sim` (on `pack-llm` and `pack-onnx`) computes the NPU's results exactly
on the host CPU.

## Requirements

- Rust 1.98 or newer and a C compiler (for the bundled zstd). It builds and
  runs `--mock` and `--cpu-sim` on Linux and macOS.
- For the card: Linux with
  [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver)
  loaded and read-write access to `/dev/aries0`.

## Install

```sh
git clone https://github.com/XylolabsInc/aries-open-runtime.git
cd aries-open-runtime
./scripts/install.sh
export PATH="$HOME/.local/bin:$PATH"
```

`install.sh` builds `aries-rt` in release mode, copies it to `~/.local/bin`
and runs `aries-rt selftest --mock`, which ends with
`ALL SELFTEST CHECKS PASSED.` Options:

- `--prefix DIR` installs under `DIR` instead of `~/.local`.
- `--with-ffi` also installs `libaries_open_rt` to `lib/` and
  `aries_open_rt.h` to `include/` under the prefix.
- `--skip-test` skips the self-test.
- `--prebuilt` downloads the Linux x86-64 binary from the latest GitHub
  release instead of building. That release (v0.1.0, 2026-12-18) is older than
  `main`: it has no `pack-onnx` command and cannot load newer packs such as
  the Global8 Qwen3 bundles.

## Run a model

On a host with the card, check the device, then download and run an LLM from
the [Hugging Face collection](https://huggingface.co/collections/Xylolabs/mobilint-npu-6b21e5f45f42de7cebea5038):

```sh
aries-rt info
aries-rt selftest
./scripts/run-hf.sh --prompt "Explain SIMD in two sentences." --max-tokens 64
```

Only one program can use the card at a time; `fuser /dev/aries0` shows
whether another one has it open. `run-hf.sh` downloads
`qwen3_1p7b_w8a16o16_global8.mxqpack` (2.4 GB), the Global8 file the model
card recommends, from `Xylolabs/Qwen3-1.7B-Mobilint-ARIES` into
`~/.cache/aries-open` and runs it with `aries-rt pack-llm --chat`. `--s8`
picks the single-core S8 file instead. Pick another pack with `--repo` and
`--file`:

```sh
./scripts/run-hf.sh --repo Xylolabs/gemma-4-E2B-it-Mobilint-ARIES \
  --file gemma4_e2b_w8a16o16_global8.mxqpack --prompt "Hello"
```

Add `--cpu-sim` to run the same pack on the host CPU, which needs no card but
is much slower.

## Commands

`aries-rt <command> --help` lists every option. The common ones:

```sh
# Inspect a model or bundle and check its checksums
aries-rt inspect model.mxq --verify-checksums
aries-rt bundle-inspect pack.mxqpack --verify

# Run or benchmark an .mxq in a core mode: single, multi, global4 or global8
aries-rt run model.mxq --mode global8 --iters 10
aries-rt bench model.mxq --mode multi --iters 50 --workers 4

# Compiled .mxqpack LLMs and ONNX graphs from aries-open-compiler
aries-rt pack-llm pack.mxqpack --chat --prompt "Hello" --max-tokens 32
aries-rt pack-onnx model.mxqpack --inputs input.npy --out-npy output.npy

# Mobilint's Hugging Face bundle directories: text, vision-language and speech
aries-rt llm --model Qwen3-1.7B-aries-rb --prompt "Hello" --max-new 32
aries-rt vlm --model Qwen3-VL-2B-Instruct --image photo.ppm
aries-rt asr --model Qwen3-ASR-1.7B --audio speech.wav

# Write a Perfetto trace, then summarize it
aries-rt run model.mxq --mode global8 --iters 10 --profile trace.json
aries-rt profile-report trace.json --top 10
```

Add `--mock` to any command that opens the device to run it without a card.
Most commands also take `--json`.

## Quickstart for agents

From the checkout, with Rust 1.98+ and a C compiler, build into a fresh prefix
and query the mock device. No card or download is needed.

```sh
prefix=$(mktemp -d "${TMPDIR:-/tmp}/aries-open-runtime.XXXXXX") &&
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$prefix/target}" ./scripts/install.sh --prefix "$prefix" >&2 &&
"$prefix/bin/aries-rt" info --mock --json
```

Expect exit 0 and JSON with `"backend": "mock-aries-mla100"` on stdout. Stop
on any other exit. `test -c /dev/aries0` exits 0 only when the first device
node exists. Workspace tests and lint commands are in [AGENTS.md](AGENTS.md).

## Workspace

| Crate | Contents |
| --- | --- |
| `crates/aries-mxq` | `.mxq` v7/v8 and Hugging Face bundle parser, MsgPack metadata, checksums |
| `crates/aries-ioctl` | ioctl and `mmap` bindings for `/dev/aries*`, and the mock device |
| `crates/aries-rt` | Core scheduler (`single`, `multi`, `global4`, `global8`), DMA and DDR planning, vision, LLM, VLM and ASR runners |
| `crates/aries-ext` | `.mxqpack` reader, streaming uploader, host SIMD kernels, `pack-llm` and `pack-onnx` runners |
| `crates/aries-cli` | The `aries-rt` binary |
| `crates/aries-ffi` | C library `libaries_open_rt` and header `include/aries_open_rt.h` |
| `crates/aries-prof` | Perfetto trace export, telemetry poller and roofline report |

## Documentation

- [docs/execution-model.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/execution-model.md): core modes, IMEM
  tracking and chunked DMA (`ARIES_DMA_CHUNK_BYTES`).
- [docs/container-and-io.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/container-and-io.md): `.mxq` loading,
  relocations, tensor I/O formats, `.mxqpack` and the C API.
- [docs/llm-vlm-asr.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/llm-vlm-asr.md): LLM, VLM and ASR paths, KV
  cache, `pack-llm` and `pack-probe`.
- [docs/fast-runtime-and-multimodal.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/fast-runtime-and-multimodal.md):
  host SIMD kernels, overlapped prefill and multimodal sidecars.
- [docs/profiler.md](docs/profiler.md): `--profile` traces and
  `profile-report`.
- [aries-open-suite](https://github.com/XylolabsInc/aries-open-suite): the
  driver, runtime and compiler together, with measured results.

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong
Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
