<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

Guide for automated agents working in `aries-open-runtime`. To install and try it, follow [docs/agent-quickstart.md](docs/agent-quickstart.md).

## Repository map

- `crates/aries-mxq`: `.mxq` v7/v8 parser, MsgPack `@MMA` metadata, checksums.
- `crates/aries-ioctl`: `/dev/aries*` ioctl/mmap wrapper (`FAST_ABI v1`) and `MockDevice`.
- `crates/aries-rt`: scheduler, DMA pool, DDR planner, vision, LLM/VLM/ASR (`#![forbid(unsafe_code)]`).
- `crates/aries-ext`: `.mxqpack` (`MXQP` v1/v2) reader, 64 MiB streaming uploader, host SIMD kernels, `pack-llm` and `pack-onnx` runners.
- `crates/aries-cli`: `aries-rt` binary entry point.
- `crates/aries-ffi`, `crates/aries-prof`: C ABI (`libaries_open_rt`) and Perfetto profiler.
- `scripts/`: `install.sh` (build + install + mock selftest) and `run-hf.sh` (HF `.mxqpack` download + run).

## Standard commands

```sh
./scripts/install.sh
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
aries-rt info --mock --json
aries-rt selftest --mock
```

## Operational rules

- Keep `crates/aries-rt` free of `unsafe` (`#![forbid(unsafe_code)]`); isolate OS/ioctl `unsafe` inside `crates/aries-ioctl` and `crates/aries-ffi`.
- Use `--mock` for hardware-free DMA/relocation tests and `--cpu-sim` for exact numeric reference checks before touching `/dev/aries0`.
- Prefer `--json` on `info`, `inspect`, `run`, `bench`, `pack-llm`, and `pack-onnx` for deterministic parsing.
- Only one client may open `/dev/aries0` at a time. Check `fuser /dev/aries0` before starting a live device run.
- Keep commits signed (`git commit -S`) and update the `runtime` submodule pointer in `aries-open-suite` right after pushing `main`.
