<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">aries-open-runtime</h1>

<p align="center"><b>Pure-Rust runtime for Mobilint ARIES (MLA100) NPUs</b></p>

<p align="center"><a href="https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/README.md">Docs</a> · <a href="docs/profiler.md">Profiler</a> · <a href="https://github.com/XylolabsInc/aries-open-driver">Driver</a> · <a href="https://github.com/XylolabsInc/aries-open-compiler">Compiler</a></p>

Runs `.mxq` v7/v8 models, `.mxqpack` bundles, and Hugging Face `mobilint/*-aries-rb` LLMs on Linux `/dev/aries*` through [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) with no vendor user-space libraries (Edition 2024). Ships with an in-process mock device for host development and pairs with [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler).

## Workspace crates

| Crate | Purpose |
| --- | --- |
| `crates/aries-mxq` | Zero-copy `.mxq` v7/v8 and HF bundle parser, MsgPack `@MMA` decoder, checksum verification, and `@IVG` selector. |
| `crates/aries-ioctl` | Safe ioctl/mmap bindings for `/dev/aries*` (`1.15` ABI + `FAST_ABI v1` polled DMA and batched CQ) and `MockDevice`. |
| `crates/aries-rt` | Multi-cluster engine (`SingleCore`, `MultiCore`, `Global4`, `Global8`), DMA pool, DDR planner, telemetry, vision, and LLM runner (`#![forbid(unsafe_code)]`). |
| `crates/aries-ext` | `xylo_ext` extractor, zero-copy `.mxqpack` (`MXQP` v1) reader, 64 MiB streaming uploader, MoE LRU cache, BAR4 writer, host ops, and multi-card coordinator. |
| `crates/aries-cli` | `aries-rt` CLI (`info`, `inspect`, `run`, `llm`, `vlm`, `asr`, `pack-llm`, `bench`, `selftest`, `ext-inspect`, `bundle-inspect`, `bundle-run`, `profile-report`). |
| `crates/aries-ffi` | C ABI library (`libaries_open_rt`) and header (`include/aries_open_rt.h`). |
| `crates/aries-prof` | Perfetto / Chrome Trace profiler, telemetry poller, and per-subgraph roofline analyzer ([docs/profiler.md](docs/profiler.md)). |

## Build and test

```sh
cargo build --release -p aries-cli
export PATH="$PWD/target/release:$PATH"
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
```

## CLI usage

Commands below assume `target/release` is on `PATH` (or invoke `./target/release/aries-rt`):

```sh
# Inspect models/bundles and verify checksums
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

# Multi-core benchmark, xylo_ext, and generic .mxqpack inspection/run
aries-rt bench alexnet_IMAGENET1K_V1.mxq --mock --mode multi --iters 50 --workers 4
aries-rt ext-inspect model_ext.mxq
aries-rt bundle-inspect qwen3.mxqpack --verify
aries-rt bundle-run qwen3.mxqpack --mock --mode global8 --iters 5

# Perfetto trace export and offline roofline report
aries-rt run alexnet_IMAGENET1K_V1.mxq --mock --mode global4 --iters 10 --profile trace.json --profile-summary
aries-rt profile-report trace.json --top 10
```

## DMA staging

General Linux DMA reads and writes stage through a page-aligned buffer capped at up to 64 MiB by default (`ARIES_DMA_CHUNK_BYTES` overrides the decimal byte cap; effective chunk is clamped by the driver's `max_dma_bytes`, rounded down to whole system pages, and sized to `min(chunk, transfer_length)`). Pre-pinned inference I/O remains zero-copy. For a 1 GiB card check:

```sh
ARIES_DMA_CHUNK_BYTES=67108864 cargo run --release -p aries-ioctl \
  --example dma_roundtrip -- /dev/aries0 1073741824
```

Details: [docs/execution-model.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/execution-model.md).

## Documentation

- [docs/README.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/README.md): documentation index and ARIES open-stack links.
- [docs/execution-model.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/execution-model.md): core modes, `ImemTracker`, bounded chunked DMA staging, and legacy bootstrap/RMI handling.
- [docs/container-and-io.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/container-and-io.md): `.mxq` v7/v8, relocations, INT8/FP16 flat/tiled64 I/O, `xylo_ext`, `.mxqpack`, and C ABI.
- [docs/llm-vlm-asr.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/llm-vlm-asr.md): MXQv8 prefill/decode, `@CAD` KV cache, 7B-8B multi-bank LLMs, `mxcc` bundles, VLM, and ASR.
- [docs/fast-runtime-and-multimodal.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/fast-runtime-and-multimodal.md): host SIMD kernels, BAR4 WC batching, `DoubleBufferedPipeline`, and multimodal sidecars.
- [docs/profiler.md](docs/profiler.md): `--profile` Perfetto export, telemetry poller, and `profile-report`.

## License

Apache-2.0 ([LICENSE](LICENSE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
