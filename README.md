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

Pure-Rust runtime (`aries-rt` and `libaries_open_rt`) for Mobilint ARIES (MLA100) over [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver). Install the prebuilt Linux `x86_64` binary in one command (no Rust toolchain needed):

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/aries-open-runtime/main/scripts/install.sh | bash -s -- --prebuilt
```

Or build from source and run a published `.mxqpack` LLM:

```sh
git clone https://github.com/XylolabsInc/aries-open-runtime.git && cd aries-open-runtime
./scripts/install.sh
./scripts/run-hf.sh --prompt "Hello" --max-tokens 64
```

Pass `--mock` or `--cpu-sim` to `scripts/run-hf.sh` (or `aries-rt`) to run without hardware.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/mobilint-npu-6b21e5f45f42de7cebea5038) · [Xylolabs](https://xylolabs.com)

## Install and start

Prebuilt Linux `x86_64` binaries need no Rust toolchain (`--prebuilt`); building from source requires Rust 1.98+ (Edition 2024). On Linux hardware, install [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) first (`sudo ./install.sh`).

```sh
./scripts/install.sh --prebuilt      # downloads verified Linux x86_64 release tarball to ~/.local/bin
./scripts/install.sh                 # builds release aries-rt, installs to ~/.local/bin, runs selftest --mock
./scripts/install.sh --with-ffi      # also installs libaries_open_rt and aries_open_rt.h

aries-rt info                        # check /dev/aries0 identity, FAST_ABI, and hwmon (add --mock offline)
aries-rt selftest                    # hardware DDR/DMA/scheduler self-test (add --mock offline)
```

To run a published Hugging Face `.mxqpack` directly (`Xylolabs/Qwen3-1.7B-Mobilint-ARIES` by default):

```sh
./scripts/run-hf.sh --prompt "Explain SIMD in two sentences." --max-tokens 64
./scripts/run-hf.sh --repo Xylolabs/gemma-4-E2B-it-Mobilint-ARIES \
  --file gemma4_e2b_w8a16o16_global8.mxqpack --prompt "Hello"
```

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
  --vision-pack vision.mxqpack --image sample.ppm --chat --prompt "Describe this image."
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

## Quickstart for Agents

Copy-pasteable non-interactive workflow for coding agents (see [AGENTS.md](AGENTS.md)):

```sh
# Build, install, and run full hardware-free verification
./scripts/install.sh
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings

# Machine-readable device check (omit --mock on /dev/aries0)
aries-rt info --mock --json
aries-rt selftest --mock

# Hardware-free bundle check and exact host simulation
aries-rt bundle-inspect model.mxqpack --verify
aries-rt pack-llm model.mxqpack --cpu-sim --prompt "2+2=" --max-tokens 8 --json
```

- Always run `cargo test --workspace --release` and `cargo clippy --workspace --all-targets -- -D warnings` after edits; `aries-rt` enforces `#![forbid(unsafe_code)]`.
- Use `--mock` for ioctl/DDR layout checks and `--cpu-sim` for bit-exact numeric parity when no card is attached.
- Only one process may hold `/dev/aries0` at a time; check `fuser /dev/aries0` before launching a hardware run.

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
