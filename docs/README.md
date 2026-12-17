# aries-open-runtime Engineering Documentation

Engineering reference for `aries-open-runtime`, the pure-Rust (`Apache-2.0`) user-space runtime, `.mxq` v7/v8 parser, `.mxqpack` extension engine, and C ABI for Mobilint ARIES (MLA100) NPUs.

## Documents

| Document | Scope |
| --- | --- |
| [execution-model.md](execution-model.md) | Core modes (`single`, `multi`, `global4`, `global8`), cluster scheduling, latency vs throughput, `ImemTracker` multi-model sharing, pre-pinned polled DMA pools, 64 MiB chunked transfers, and legacy IMEM/RMI quirks |
| [container-and-io.md](container-and-io.md) | Zero-copy `.mxq` v7/v8 loading, single-bank and multi-bank relocations, `0x0007` INT8 and `0x8003` IEEE-754 FP16 flat vs tiled64 tensor I/O, `xylo_ext`, `.mxqpack` (`MXQP` v1), and `libaries_open_rt` C ABI |
| [llm-vlm-asr.md](llm-vlm-asr.md) | MXQv8 prefill/decode `@IVG` dispatch, `@CAD` KV cache, multi-bank 7B-8B LLMs, `mxcc` `.mxqpack` LLM path, VLM (`Qwen2-VL`, `Qwen3-VL`), and ASR (`Qwen3-ASR`) execution |
| [fast-runtime-and-multimodal.md](fast-runtime-and-multimodal.md) | Host SIMD kernels (`avx512f`/`avx2`/`neon`), BAR4 WC batching, `DoubleBufferedPipeline`, and generalized multimodal sidecars (`--vision-pack`, `--audio-pack`) |
| [profiler.md](profiler.md) | Zero-overhead Perfetto / Chrome Trace timeline profiler (`aries-prof`), background telemetry poller, and roofline bottleneck analyzer (`profile-report`) |

## Stack Cross-Links

| Repository | Role | Engineering Docs |
| --- | --- | --- |
| [aries-open-suite](https://github.com/XylolabsInc/aries-open-suite) | Umbrella workspace, hardware architecture, validation protocols, and results | [Suite docs index](https://github.com/XylolabsInc/aries-open-suite/blob/main/docs/README.md) |
| [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) | Linux PCIe kernel module (`aries_open.ko`), BAR/DDR/DMA safety, ioctl ABI (`GPL-2.0-only`) | [Driver docs index](https://github.com/XylolabsInc/aries-open-driver/blob/main/docs/README.md) |
| [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler) | ONNX-to-MXQ compiler, 64-bit ISA reference, quantization, and 17-probe micro-suite | [Compiler docs index](https://github.com/XylolabsInc/aries-open-compiler/blob/main/docs/README.md) |

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
