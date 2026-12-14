# Clean-Room Origins and Provenance

Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)

Every crate and file in `aries-open-runtime` is an original clean-room Rust implementation written from scratch under `MIT OR Apache-2.0`.

## Reference Sources

| Crate | Provenance |
|---|---|
| `crates/aries-mxq` | Original zero-copy Rust parser and pure-Rust MsgPack decoder derived solely from inspecting public `.mxq` v7/v8 model packages on Hugging Face (`mobilint/AlexNet`, `mobilint/Qwen2.5-0.5B-Instruct-aries-rb`, `mobilint/Llama-3.2-1B-Instruct-aries-rb`). |
| `crates/aries-ioctl` | Original safe Rust ioctl/mmap bindings matching the public ARIES `/dev/aries*` ioctl interface (`github.com/mobilint/mobilint-device-plugin/pkg/plugin/aries/aries_ioctl.go`) and our GPL-2.0 `aries-open-driver` `FAST_ABI v1` extensions, plus an original in-process `MockDevice` simulator. |
| `crates/aries-rt` | Original pure-Rust (`#![forbid(unsafe_code)]`) multi-cluster inference engine, DMA buffer pool, NPU DDR memory planner, vision preprocessing/classification runner, pure-Rust `.safetensors` reader, Hugging Face `tokenizer.json` loader, and autoregressive LLM runner matching public Hugging Face bundle contracts (`HF_RUNTIME_MANIFEST.json`, `config.json`, `github.com/mobilint/transformers-mblt`, `github.com/mobilint/mblt-npu-python`). |
| `crates/aries-cli` | Original `aries-rt` command-line interface (`#![forbid(unsafe_code)]`). |
| `crates/aries-ffi` | Original C ABI shared/static library (`libaries_open_rt`) and header (`aries_open_rt.h`). |

No proprietary vendor runtime libraries, headers, Python wheels, or NDA-restricted documentation were copied, linked, or embedded in this repository.
