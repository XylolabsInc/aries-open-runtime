<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# aries-open-runtime documentation

Reference for `aries-open-runtime`, the pure-Rust (`Apache-2.0`) user-space runtime, `.mxq` v7/v8 parser, `.mxqpack` (`MXQP` v1/v2) engine, profiler, and C ABI for Mobilint ARIES (MLA100) NPUs.

## Documents

| Document | Scope |
| --- | --- |
| [execution-model.md](execution-model.md) | Core modes (`single`, `multi`, `global4`, `global8`), cluster scheduling, `ImemTracker`, pre-pinned polled DMA pools, 64 MiB chunked staging, and legacy IMEM/RMI compatibility |
| [container-and-io.md](container-and-io.md) | Zero-copy `.mxq` v7/v8 loading, single/multi-bank relocations, `0x0007` INT8 and `0x8003` FP16 I/O, `xylo_ext`, `.mxqpack` (`MXQP` v1/v2), and `libaries_open_rt` C ABI |
| [llm-vlm-asr.md](llm-vlm-asr.md) | MXQv8 prefill/decode `@IVG` dispatch, `@CAD` KV cache, multi-bank 7B-8B LLMs, `mxcc` `.mxqpack` LLMs (Llama, Qwen3/3.5, Gemma 4), per-projection card checks (`pack-probe`), VLM, and ASR |
| [fast-runtime-and-multimodal.md](fast-runtime-and-multimodal.md) | Host SIMD kernels (`avx512f`/`avx2`/`neon`), BAR4 WC batching, `DoubleBufferedPipeline`, overlapped batched prefill, arena DMA registration, the second prefill I/O slot (`--prefill-slots 2`), and multimodal sidecars |
| [profiler.md](profiler.md) | Perfetto / Chrome Trace profiler (`aries-prof`), telemetry poller, and roofline analyzer (`profile-report`) |

## Related repositories

| Repository | Role | Docs |
| --- | --- | --- |
| [aries-open-suite](https://github.com/XylolabsInc/aries-open-suite) | Umbrella workspace, hardware architecture, validation protocols, and results | [Suite docs](https://github.com/XylolabsInc/aries-open-suite/blob/main/docs/README.md) |
| [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) | Linux PCIe kernel module (`aries_open.ko`), BAR/DDR/DMA safety, ioctl ABI (`GPL-2.0-only`) | [Driver docs](https://github.com/XylolabsInc/aries-open-driver/blob/main/docs/README.md) |
| [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler) | ONNX/LLM-to-MXQ compiler, 64-bit ISA, quantization, and host simulator | [Compiler docs](https://github.com/XylolabsInc/aries-open-compiler/blob/main/docs/README.md) |

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
