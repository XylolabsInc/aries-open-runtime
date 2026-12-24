<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Speed options and multimodal sidecars

Everything on this page applies to `aries-rt pack-llm`, except where another command is named. None of the options changes the output, apart from `--kv-compact`.

## Host threads and SIMD

The host code picks AVX-512, AVX2 or NEON at run time and has a scalar fallback. `cargo run --release -p aries-rt --example simd_bench` compares them on your CPU.

| Variable | Effect |
| --- | --- |
| `ARIES_HOST_THREADS` | Threads for host work (at most 8 by default) |
| `ARIES_ATTN_THREADS` | Threads for attention during prefill (all hardware threads by default, at most 32) |

## Overlapped batched prefill (on by default)

While the NPU works on one chunk of the prompt, the host works on another. On an MLA100 this makes the time to the first token of a 512-token prompt up to 20 % shorter (Qwen3-1.7B, Global8).

| Option | Effect |
| --- | --- |
| `--no-prefill-overlap` | One chunk at a time |
| `--prefill-overlap-lag K` | Start the first chunk `K` NPU steps ahead of the second. Default 1, for Gemma 4 0 |
| `--mock-npu-us N` | Simulate `N` microseconds per dispatch on the mock device |
| `--prefill-slots 2` | A second input and output buffer for prefill. No current Global8 pack can use it; the log says why |

## Timing records

`--dispatch-stats` adds `dispatch.prefill` and `dispatch.decode` to the JSON report: the number of dispatches and the host's time for quantization (`quant_ms`), uploads and downloads (`io_ms`) and dequantization (`dequant_ms`).

`--dispatch-trace FILE.jsonl` writes one line per dispatch to a new file. An existing file is an error, and `--cpu-sim` ignores the option.

- Times are microseconds since the pack was loaded.
- `variant` and `variant_id` name the program variant and are `null` if there is only one. `slot` is the buffer used.
- With `--prefill-slots 2`, some transfers have their own `slot_dma` lines, and the dispatch line has `0` bytes and `null` times for them.
- The last line is a `summary` with `dropped_records`. If it is missing, the trace is incomplete.

## Arena DMA registration

`pack-llm` registers each transfer buffer once with the driver. On an MLA100, buffers of 256 KiB to 2 MiB move at 9-13 GB/s to the card and 7.5-9.8 GB/s back. To measure your card:

```sh
cargo run --release -p aries-rt --example dma_bw -- /dev/aries0 200
```

`ARIES_IO_PIN_PARTS=0` uses 64 KiB chunks instead, which is slower. `ARIES_IO_PIN_PARTS=N` (2-16) splits each buffer, and `ARIES_IO_DMA_THREADS=N` (1-4) transfers the parts from several threads; neither was faster on the MLA100.

## Completion polling for one-row dispatches (`ARIES_DONE_POLL`, on by default)

During decode the runtime polls the driver's completion register instead of waiting for the interrupt. `pack-onnx`, `pack-linears` and `pack-probe --m1-stages` do the same for one-row inputs. On an MLA100 decode is about 2 % faster on packs up to 4B and about 1 % at 8B.

One host thread is busy while it polls. `ARIES_DONE_POLL=0` turns polling off. If polling keeps failing, the runtime goes back to the interrupt by itself; `--dispatch-stats` counts this in `done_poll_fallbacks`.

## Long-context decode on the host

Attention runs on the host, so decode gets slower as the context grows. While the NPU runs a layer, the host already reads the next layer's cached keys and values into the CPU cache (KV touch). `ARIES_KV_TOUCH=0` turns this off. It needs completion polling and does nothing with `--kv-compact`.

Decode speed in tokens/s with Global8 W8A16 packs on an MLA100, 64 generated tokens, mean of two or three runs, with an AMD Ryzen 5 9600X (32 MiB L3 cache, DDR5-5200) as the host:

| Pack | 1,024 tokens of context | 4,096 tokens of context |
| --- | ---: | ---: |
| Llama-3.2-1B-Instruct | 42.48 | 38.25 |
| Qwen3-4B | 13.47 | 11.24 |
| Llama-3.1-8B-Instruct | 7.79 | 7.08 |

## Compact KV cache for decode (`--kv-compact`)

`--kv-compact` keeps a second, bf16 copy of the host's KV cache and reads it during decode, which halves the memory traffic. It may help Qwen- and Llama-style packs with long contexts; its speed has not been measured against the default. It does not help Gemma-4-E2B-it.

- Host memory: half the size of the normal cache on top, for example 224 MiB for Qwen3-1.7B at `--max-seq-len 2048`.
- Prompt logits stay the same. The logits of generated tokens change slightly: the top token matched 99.5 % of the time on Qwen3-1.7B and 99.3 % on Gemma-4-E2B-it.

## Generalized multimodal sidecars (`--vision-pack`, `--audio-pack`)

A sidecar is a `.mxqpack` with a vision or audio encoder that you add to a text model.

| Option | Models |
| --- | --- |
| `--vision-pack` | Qwen2-VL, Qwen2.5-VL, Qwen3-VL-2B-Instruct |
| `--audio-pack` | Qwen3-ASR |

`aries-rt llm` attaches sidecars with `--vision-pack` and `--audio-pack`; `aries-rt vlm` runs a full VLM bundle directory and detects Qwen2-VL, Qwen2.5-VL or Qwen3-VL from its `config.json`:

```sh
# Attach Qwen3-VL / Qwen2.5-VL vision and/or Qwen3-ASR audio sidecars to an LLM bundle
aries-rt llm --model Qwen3-VL-2B-Instruct-aries-rb/ \
  --vision-pack qwen3_vl_vision.mxqpack --image sample.ppm \
  --audio-pack qwen3_asr_audio.mxqpack --audio speech.wav \
  --mock --max-new 16

# Run a standalone Qwen2.5-VL bundle directory
aries-rt vlm --model Qwen2.5-VL-3B-Instruct-aries-rb/ --image sample.ppm --mock --max-new 16
```

The encoder leaves card memory before the text model is loaded.

## License

`Apache-2.0`. Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
