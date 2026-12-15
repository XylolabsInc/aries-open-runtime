# Origins and Provenance

Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

Every crate and file in `aries-open-runtime` is an original Rust implementation written by Xylolabs under `Apache-2.0`. For Linux device communication, `crates/aries-ioctl` implements the `/dev/aries*` ioctl ABI defined by the public `mobilint-aries-driver` 1.15 kernel header (plus `aries-open-driver` `FAST_ABI v1` extensions), so the runtime is not purely black-box clean-room on the kernel ABI constants.

## Reference Sources

| Crate | Provenance |
|---|---|
| `crates/aries-mxq` | Original zero-copy Rust parser and pure-Rust MsgPack decoder derived from inspecting public `.mxq` v7/v8 model packages on Hugging Face (`mobilint/AlexNet`, `mobilint/Qwen2.5-0.5B-Instruct-aries-rb`, `mobilint/Llama-3.2-1B-Instruct-aries-rb`). |
| `crates/aries-ioctl` | Original safe Rust ioctl/mmap bindings matching the `/dev/aries*` ioctl ABI from Mobilint's public `mobilint-aries-driver` 1.15 kernel package (`aries_driver_ioctl.h`, partially mirrored in `github.com/mobilint/mobilint-device-plugin/pkg/plugin/aries/aries_ioctl.go`) and our GPL-2.0 `aries-open-driver` `FAST_ABI v1` extensions, plus an original in-process `MockDevice` simulator. |
| `crates/aries-rt` | Original pure-Rust (`#![forbid(unsafe_code)]`) multi-cluster inference engine, DMA buffer pool, NPU DDR memory planner, vision preprocessing/classification runner, pure-Rust `.safetensors` reader, Hugging Face `tokenizer.json` loader, and autoregressive LLM runner matching public Hugging Face bundle contracts (`HF_RUNTIME_MANIFEST.json`, `config.json`, `github.com/mobilint/transformers-mblt`, `github.com/mobilint/mblt-npu-python`). |
| `crates/aries-cli` | Original `aries-rt` command-line interface (`#![forbid(unsafe_code)]`). |
| `crates/aries-ffi` | Original C ABI shared/static library (`libaries_open_rt`) and header (`aries_open_rt.h`). |

No vendor user-space runtime libraries, proprietary headers, or Python wheels were copied, linked, or embedded in this repository.
