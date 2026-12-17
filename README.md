<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">aries-open-runtime</h1>

<p align="center"><b>Run .mxq models on Mobilint ARIES (MLA100) NPUs in pure Rust</b></p>

<p align="center">
  <img alt="Mobilint ARIES MLA100" src="https://img.shields.io/badge/Mobilint-ARIES%20MLA100-0B4F9C">
  <img alt="Rust 2024" src="https://img.shields.io/badge/Rust-2024-B7410E?logo=rust&amp;logoColor=white">
  <img alt="MXQ v7 / v8" src="https://img.shields.io/badge/MXQ-v7%20%2F%20v8-41B9B9">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555">
</p>

Pure-Rust runtime (Edition 2024) for Mobilint ARIES / MLA100 accelerators without vendor user-space libraries. Reads `.mxq` v7/v8 containers and Hugging Face `mobilint/*-aries-rb` LLM bundles, talks to Linux `/dev/aries*` through [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver), and ships with an in-process mock device for host development. Pairs with [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler).

## Workspace crates

| Crate | Purpose |
| --- | --- |
| `crates/aries-mxq` | Zero-copy `.mxq` v7/v8 and Hugging Face bundle parser, MsgPack `@MMA` decoder, byte-sum checksum check, and `@IVG` variant selector. |
| `crates/aries-ioctl` | Safe Rust ioctl/mmap bindings for `/dev/aries*` (`1.15` ioctl ABI plus `FAST_ABI v1` polled DMA and batched CQ) and a `MockDevice` simulator. |
| `crates/aries-rt` | Multi-cluster (2 clusters x 4 local + 1 global cores) inference engine (`SingleCore`, `MultiCore`, `Global4`, `Global8`), DMA buffer pool, NPU DDR planner, telemetry reader, vision classifier, and autoregressive LLM runner (`#![forbid(unsafe_code)]`). |
| `crates/aries-ext` | `@MMA` `xylo_ext` extractor, zero-copy `.mxqpack` (`MXQP` v1) archive reader, 64 MiB streaming chunk uploader, MoE LRU expert cache, BAR4 dynamic parameter writer, host ops and hybrid DAG executor, and multi-card mesh coordinator. |
| `crates/aries-cli` | `aries-rt` CLI (`info`, `inspect`, `run`, `llm`, `bench`, `selftest`, `ext-inspect`, `bundle-inspect`, `bundle-run`). |
| `crates/aries-ffi` | C ABI shared/static library (`libaries_open_rt`) and header (`include/aries_open_rt.h`). |
| `crates/aries-prof` | Zero-cost-when-disabled Perfetto / Chrome Trace profiler, background power/clock/thermal telemetry poller, and per-subgraph roofline analyzer (`profile-report`, [docs/profiler.md](docs/profiler.md)). |

## Build and test

```sh
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
```

## CLI usage

```sh
# Inspect a public .mxq model or Hugging Face bundle and check embedded checksums
aries-rt inspect alexnet_IMAGENET1K_V1.mxq --verify-checksums
aries-rt inspect Qwen2.5-0.5B-Instruct-aries-rb/ --verify-checksums

# Read device identity and telemetry (pass --mock without hardware)
aries-rt info --mock

# Run end-to-end self-test on the simulated MLA100 backend
aries-rt selftest --mock

# Run a vision or generic .mxq model
aries-rt run alexnet_IMAGENET1K_V1.mxq --mock --mode global4 --iters 10

# Run an autoregressive LLM bundle (with optional --vision-pack / --audio-pack multimodal sidecars)
aries-rt llm Qwen2.5-0.5B-Instruct-aries-rb/ --mock --prompt "Hello" --max-tokens 16
aries-rt llm Qwen3-VL-2B-Instruct-aries-rb/ --vision-pack vision.mxqpack --audio-pack audio.mxqpack --mock --max-new 16

# Run multi-core throughput benchmark
aries-rt bench alexnet_IMAGENET1K_V1.mxq --mock --mode multi --iters 50 --workers 4

# Inspect @MMA xylo_ext metadata or verify and run a unified .mxqpack bundle
aries-rt ext-inspect model_ext.mxq
aries-rt bundle-inspect qwen3.mxqpack --verify
aries-rt bundle-run qwen3.mxqpack --mock --mode global8 --iters 5

# Export Perfetto trace JSON + roofline summary, or analyze a saved trace offline
aries-rt run alexnet_IMAGENET1K_V1.mxq --mock --mode global4 --iters 10 --profile trace.json --profile-summary
aries-rt profile-report trace.json --top 10
```

## DMA staging

General Linux DMA reads and writes (including model weight uploads and cache readbacks) use a single page-aligned staging buffer per open device, capped at 64 MiB by default (`ARIES_DMA_CHUNK_BYTES` overrides the decimal byte cap before opening the device; values below one system page are rejected). The effective chunk rounds down to a page and honors the driver's limit from `FAST_INFO`, `/sys/module/aries_open/parameters/max_dma_bytes`, or a 256 MiB fallback. Equal-sized chunks reuse one pin, final short fragments register at their exact byte length without padding card memory, and `EAGAIN`/`ENOMEM` retry with bounded backoff while halving the staging chunk down to one page on repeated pin pressure. Pre-pinned inference I/O buffers remain zero-copy via `dma_pin`/`dma_write_pinned`/`dma_read_pinned`.

For a 1 GiB card round-trip check:

```sh
ARIES_DMA_CHUNK_BYTES=67108864 cargo run --release -p aries-ioctl \
  --example dma_roundtrip -- /dev/aries0 1073741824
```

## Documentation

- [docs/README.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/README.md): runtime engineering documentation index and cross-links across the ARIES open stack.
- [docs/execution-model.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/execution-model.md): `single`, `multi`, `global4`, and `global8` core modes, latency vs throughput, `ImemTracker` multi-model sharing, chunked DMA staging, and legacy bootstrap/RMI handling.
- [docs/container-and-io.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/container-and-io.md): `.mxq` v7/v8 loading, multi-bank relocations, INT8 (`0x0007`) and IEEE-754 FP16 (`0x8003`) flat/tiled64 I/O, `xylo_ext`, `.mxqpack`, and the `libaries_open_rt` C ABI.
- [docs/llm-vlm-asr.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/llm-vlm-asr.md): MXQv8 prefill/decode split, `@CAD` KV cache, multi-bank 7B-8B LLMs, `mxcc` LLM bundles, VLM (`Qwen2-VL`, `Qwen3-VL`), and ASR (`Qwen3-ASR`) pipelines.
- [docs/fast-runtime-and-multimodal.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/fast-runtime-and-multimodal.md): host SIMD kernels (AVX-512F/AVX2/F16C/NEON), BAR4 WC batching, `DoubleBufferedPipeline`, and `--vision-pack`/`--audio-pack` multimodal sidecars.
- [docs/profiler.md](docs/profiler.md): zero-overhead Perfetto / Chrome Trace timeline profiler (`--profile`), telemetry poller, and roofline analyzer (`profile-report`).

## License

Licensed under `Apache-2.0`. See [LICENSE](LICENSE).

Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
