# aries-open-runtime

Clean-room pure-Rust runtime (Edition 2024, `MIT OR Apache-2.0`) for Mobilint ARIES / MLA100 accelerators, supporting `.mxq` v7/v8 containers, Hugging Face `mobilint/*-aries-rb` LLM bundles, the Linux `/dev/aries*` ioctl ABI (`aries-open-driver`), and an in-process mock device.

## Workspace Crates

| Crate | Purpose |
|---|---|
| `crates/aries-mxq` | Zero-copy `.mxq` v7/v8 and Hugging Face bundle parser, pure-Rust MsgPack `@MMA` decoder, byte-sum checksum verifier, and `@IVG` variant selector. |
| `crates/aries-ioctl` | Safe Rust ioctl/mmap bindings for `/dev/aries*` (standard ABI + `FAST_ABI v1` polled DMA and batched CQ) and a full `MockDevice` simulator. |
| `crates/aries-rt` | Multi-cluster (2 clusters x 4 local + 1 global cores) inference engine (`SingleCore`, `MultiCore`, `Global4`, `Global8`), DMA buffer pool, NPU DDR planner, telemetry reader, vision classifier, and autoregressive LLM runner (`#![forbid(unsafe_code)]`). |
| `crates/aries-cli` | `aries-rt` CLI (`info`, `inspect`, `run`, `llm`, `bench`, `selftest`). |
| `crates/aries-ffi` | C ABI shared/static library (`libaries_open_rt`) and header (`include/aries_open_rt.h`). |

## Build and Test

```sh
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
```

## CLI Usage

```sh
# Inspect a public .mxq model or Hugging Face bundle and verify embedded checksums
aries-rt inspect alexnet_IMAGENET1K_V1.mxq --verify-checksums
aries-rt inspect Qwen2.5-0.5B-Instruct-aries-rb/ --verify-checksums

# Inspect device identity and telemetry (use --mock without hardware)
aries-rt info --mock

# Run end-to-end self-test on the simulated MLA100 backend
aries-rt selftest --mock

# Run a vision or generic .mxq model
aries-rt run alexnet_IMAGENET1K_V1.mxq --mock --mode global4 --iters 10

# Run an autoregressive LLM bundle
aries-rt llm Qwen2.5-0.5B-Instruct-aries-rb/ --mock --prompt "Hello" --max-tokens 16

# Run multi-core throughput benchmark
aries-rt bench alexnet_IMAGENET1K_V1.mxq --mock --mode multi --iters 50 --workers 4
```

## License

Dual-licensed under `MIT` or `Apache-2.0`. See [LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE), and [ORIGINS.md](ORIGINS.md).
