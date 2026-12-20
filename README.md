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

`aries-rt` runs MXQ models and MXQP bundles on Mobilint ARIES (MLA100).
The mock backend exercises DMA, scheduling and text generation with built-in fixtures.

## Install and start

On Linux x86-64, use Git, Bash, curl, tar and `sha256sum` or `shasum`. The
installer verifies the release archive, installs to `~/.local/bin` by default
and runs `aries-rt selftest --mock`.

```sh
git clone --depth 1 https://github.com/XylolabsInc/aries-open-runtime.git && cd aries-open-runtime &&
./scripts/install.sh --prebuilt &&
"${PREFIX:-$HOME/.local}/bin/aries-rt" info --mock --json
```

For the CLI examples below, run `export PATH="${PREFIX:-$HOME/.local}/bin:$PATH"`.
To install the C library and header, build from source with `./scripts/install.sh --with-ffi`.

## Quickstart for agents

From the checkout, use Bash, Rust 1.98+ (Cargo), a C compiler and Make.
The source installer runs the same mock self-test as the release installer.

```sh
prefix=$(mktemp -d "${TMPDIR:-/tmp}/aries-open-runtime.XXXXXX") &&
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$prefix/target}" ./scripts/install.sh --prefix "$prefix" >&2 &&
"$prefix/bin/aries-rt" info --mock --json
```

Expect exit 0 and JSON with `"backend": "mock-aries-mla100"` on stdout.
Stop on a nonzero exit. No card or model download is needed.
Use `test -c /dev/aries0` to detect the first Linux device node (0 present,
1 absent). See [AGENTS.md](AGENTS.md) for workspace tests.

## Run a model

Install [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver)
for hardware runs. Check `fuser /dev/aries0` (psmisc) before starting a client. If the
card is idle, `aries-rt info` shows its identity and `aries-rt selftest` checks
the device. To simulate on the host, add `--cpu-sim` to either command below.

```sh
./scripts/run-hf.sh --prompt "Explain SIMD in two sentences." --max-tokens 64
./scripts/run-hf.sh --repo Xylolabs/gemma-4-E2B-it-Mobilint-ARIES \
  --file gemma4_e2b_w8a16o16_global8.mxqpack --prompt "Hello"
```

The helper uses `hf` or curl to fetch a pack from the
[model collection](https://huggingface.co/collections/Xylolabs/mobilint-npu-6b21e5f45f42de7cebea5038).
Its default is `Xylolabs/Qwen3-1.7B-Mobilint-ARIES`.

## Workspace crates

| Crate | Purpose |
| --- | --- |
| `crates/aries-mxq` | Zero-copy `.mxq` v7/v8 and HF bundle parser, MsgPack `@MMA` decoder, checksum check, and `@IVG` selector |
| `crates/aries-ioctl` | Safe ioctl/mmap bindings for `/dev/aries*` (`1.15` ABI + `FAST_ABI v1` polled DMA and batched CQ) and `MockDevice` |
| `crates/aries-rt` | Multi-cluster engine (`SingleCore`, `MultiCore`, `Global4`, `Global8`), DMA pool, DDR planner, telemetry, vision, and LLM/VLM/ASR runners (`#![forbid(unsafe_code)]`) |
| `crates/aries-ext` | `xylo_ext` extractor, zero-copy `.mxqpack` (`MXQP` v1/v2: Hadamard, A16/O16, batched prefill) reader, 64 MiB streaming uploader, MoE LRU cache, BAR4 writer, host SIMD ops, and multi-card mesh |
| `crates/aries-cli` | `aries-rt` CLI (`info`, `inspect`, `run`, `llm`, `vlm`, `asr`, `pack-llm`, `pack-onnx`, `pack-probe`, `bench`, `selftest`, `ext-inspect`, `bundle-inspect`, `bundle-run`, `profile-report`) |
| `crates/aries-ffi` | C ABI library (`libaries_open_rt`) and header (`include/aries_open_rt.h`) |
| `crates/aries-prof` | Perfetto / Chrome Trace profiler, telemetry poller, and per-subgraph roofline analyzer ([docs/profiler.md](docs/profiler.md)) |

## CLI usage

```sh
# Inspect models/bundles and check checksums
aries-rt inspect alexnet_IMAGENET1K_V1.mxq --verify-checksums
aries-rt bundle-inspect qwen3_1p7b_w8a16o16_s8.mxqpack --verify

# Vision, compiled .mxqpack LLMs, multimodal sidecars, and compiled ONNX packs
aries-rt run alexnet_IMAGENET1K_V1.mxq --mock --mode global4 --iters 10
aries-rt pack-llm qwen3_1p7b_w8a16o16_s8.mxqpack --chat --prompt "Hello" --max-tokens 32
aries-rt pack-llm medgemma2_e4b_it_w8a16o16_global8.mxqpack \
  --audio-pack medgemma2_e4b_it_audio_global8_m64.mxqpack \
  --audio sample.wav --chat --prompt "Transcribe this audio."
aries-rt pack-onnx model.mxqpack --inputs input.npy --cpu-sim

# Teacher-forced f32 logits for fixed ids, and a one-row decode check of single projections
aries-rt llm --model Qwen3-1.7B-aries-rb --prompt-ids ids.txt --eval-logits-out logits.f32
aries-rt pack-probe qwen3_1p7b_w8a16o16_global8.mxqpack --names layer_00_qkv_proj --rows 1 --m1-stages

# Multi-core benchmark, Perfetto trace export, and offline roofline report
aries-rt bench alexnet_IMAGENET1K_V1.mxq --mock --mode multi --iters 50 --workers 4
aries-rt run alexnet_IMAGENET1K_V1.mxq --mock --mode global4 --iters 10 --profile trace.json --profile-summary
aries-rt profile-report trace.json --top 10
```

## DMA staging

Linux DMA reads and writes stage through a page-aligned buffer capped at 64 MiB by default (`ARIES_DMA_CHUNK_BYTES` sets a custom byte limit, clamped by the driver's `max_dma_bytes`, rounded down to whole pages, and sized to `min(chunk, transfer_length)`). Pre-pinned inference I/O stays zero-copy. See [docs/execution-model.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/execution-model.md).

```sh
ARIES_DMA_CHUNK_BYTES=67108864 cargo run --release -p aries-ioctl \
  --example dma_roundtrip -- /dev/aries0 1073741824
```

## Documentation

- [docs/README.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/README.md): documentation index and open-stack links.
- [docs/execution-model.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/execution-model.md): core modes, `ImemTracker`, 64 MiB chunked DMA, and legacy bootstrap/RMI handling.
- [docs/container-and-io.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/container-and-io.md): `.mxq` v7/v8, relocations, INT8/FP16 flat/tiled64 I/O, `xylo_ext`, `.mxqpack` (`MXQP` v1/v2), and C ABI.
- [docs/llm-vlm-asr.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/llm-vlm-asr.md): MXQv8 prefill/decode, `@CAD` KV cache, multi-bank LLMs, `mxcc` bundles, VLM, and ASR.
- [docs/fast-runtime-and-multimodal.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/fast-runtime-and-multimodal.md): host SIMD kernels, BAR4 WC batching, overlapped batched prefill, arena DMA registration, the second prefill I/O slot, and multimodal sidecars.
- [docs/profiler.md](docs/profiler.md): `--profile` Perfetto export, telemetry poller, and `profile-report`.

## License

Apache-2.0 ([LICENSE](LICENSE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
