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

This Rust runtime runs MXQ models on Mobilint ARIES through [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver). With the driver and a model bundle installed, generate text with `aries-rt`.

```sh
aries-rt llm Qwen2.5-0.5B-Instruct-aries-rb/ --prompt "Hello" --max-tokens 24
```

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/mobilint-npu-6b21e5f45f42de7cebea5038) · [Xylolabs](https://xylolabs.com)

## Workspace crates

| Crate | Purpose |
| --- | --- |
| `crates/aries-mxq` | Zero-copy `.mxq` v7/v8 and HF bundle parser, MsgPack `@MMA` decoder, checksum check, and `@IVG` selector |
| `crates/aries-ioctl` | Safe ioctl/mmap bindings for `/dev/aries*` (`1.15` ABI + `FAST_ABI v1` polled DMA and batched CQ) and `MockDevice` |
| `crates/aries-rt` | Multi-cluster engine (`SingleCore`, `MultiCore`, `Global4`, `Global8`), DMA pool, DDR planner, telemetry, vision, and LLM/VLM/ASR runners (`#![forbid(unsafe_code)]`) |
| `crates/aries-ext` | `xylo_ext` extractor, zero-copy `.mxqpack` (`MXQP` v1/v2: Hadamard, A16/O16, batched prefill) reader, 64 MiB streaming uploader, MoE LRU cache, BAR4 writer, host SIMD ops, and multi-card mesh |
| `crates/aries-cli` | `aries-rt` CLI (`info`, `inspect`, `run`, `llm`, `vlm`, `asr`, `pack-llm`, `bench`, `selftest`, `ext-inspect`, `bundle-inspect`, `bundle-run`, `profile-report`) |
| `crates/aries-ffi` | C ABI library (`libaries_open_rt`) and header (`include/aries_open_rt.h`) |
| `crates/aries-prof` | Perfetto / Chrome Trace profiler, telemetry poller, and per-subgraph roofline analyzer ([docs/profiler.md](docs/profiler.md)) |

## Build and test

```sh
cargo build --release -p aries-cli
export PATH="$PWD/target/release:$PATH"
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
```

## CLI usage

```sh
# Inspect models/bundles and check checksums
aries-rt inspect alexnet_IMAGENET1K_V1.mxq --verify-checksums
aries-rt inspect Qwen2.5-0.5B-Instruct-aries-rb/ --verify-checksums

# Device telemetry and mock self-test (drop --mock on /dev/aries0)
aries-rt info --mock
aries-rt selftest --mock

# Vision, LLM, multimodal sidecars, and compiled .mxqpack bundles
aries-rt run alexnet_IMAGENET1K_V1.mxq --mock --mode global4 --iters 10
aries-rt llm Qwen2.5-0.5B-Instruct-aries-rb/ --mock --prompt "Hello" --max-tokens 16
aries-rt llm Qwen3-VL-2B-Instruct-aries-rb/ --vision-pack vision.mxqpack --audio-pack audio.mxqpack --mock --max-new 16
aries-rt pack-llm llama32_1b.mxqpack --chat --prompt "Hello" --max-tokens 32

# Multi-core benchmark, xylo_ext, and .mxqpack inspection/run
aries-rt bench alexnet_IMAGENET1K_V1.mxq --mock --mode multi --iters 50 --workers 4
aries-rt ext-inspect model_ext.mxq
aries-rt bundle-inspect qwen3.mxqpack --verify
aries-rt bundle-run qwen3.mxqpack --mock --mode global8 --iters 5

# Perfetto trace export and offline roofline report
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
