<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Host SIMD kernels, pipelined execution, and multimodal sidecars

This page describes the host SIMD kernel library, double-buffered execution pipeline, BAR4 write-combining burst helper, and generalized multimodal sidecar packs in `aries-open-runtime`.

## Host SIMD kernels (`aries-rt::simd_ops`, `quant`, `safetensors`)

All host-side pre/post-processing and hybrid decoder ops dispatch at runtime on x86-64 (AVX-512F / AVX2+FMA / F16C) and statically to NEON on aarch64, with a scalar fallback kept for reference parity testing:

| Module | Kernels | Architecture paths |
| --- | --- | --- |
| `aries_rt::quant` | INT8 per-tensor, RGB-3ch, per-channel, and dynamic quantization; INT8 dequantization; fused INT8 `argmax_i8_min_max`; IEEE-754 FP16 pack/unpack | AVX-512F, AVX2+F16C, NEON, scalar |
| `aries_rt::safetensors` | `unpack_bf16_to_f32_into` for BF16 embedding and position tables | AVX-512F, AVX2, NEON, scalar |
| `aries_rt::simd_ops` | `dot_f32`, `axpy_f32`, `scale_inplace`, `weighted_blend4_into`, `rms_norm_into`, `rms_norm_add_into`, `layer_norm_into`, 1D/2D/M-RoPE (`RopeCosSinTable`), `swiglu_into`, `geglu_into`, `softmax_inplace`, `gqa_attention_decode_into`, `gdn_recurrent_step_into`, `fwht_blocks_inplace` | AVX-512F, AVX2+FMA, NEON, scalar |
| `aries_rt::asr` | Cached `OnceLock` Whisper 128-bin and 80-bin mel filterbanks with sparse non-zero mel bin spans (bit-identical to scalar) | All targets |
| `aries_rt::qwen3_vl` | Bit-exact SIMD bilinear `pos_embed` interpolation and reusable `MRoPECache` | All targets |

Run the reproducible microbenchmark comparing scalar baselines against the active SIMD paths:

```sh
cargo run --release -p aries-rt --example simd_bench
```

## BAR4 WC batching, `SharedIoArena`, and `DoubleBufferedPipeline`

- `crates/aries-ioctl/src/linux.rs` writes strict 32-bit DWORD volatile stores on write-combining BAR4 windows (`MappedBarWindow::write_words32_sync`, `bar4_write_cached`, `bar4_write_blocks_batch`) with per-page last-dword PCIe readback and a 16-block stack fast path before spilling to heap allocation.
- `aries_rt::fast_pipe::SharedIoArena` manages double-buffered pinned host buffers paired with NPU DDR input/output slots, BAR4 instruction-memory uploads, dynamic INT8 input quantization, and zero-dequantization greedy INT8 argmax.
- `aries_rt::fast_pipe::DoubleBufferedPipeline` overlaps host quantization and output post-processing with asynchronous NPU execution across `SingleCore`, `MultiCore`, `Global4`, and `Global8` core modes.

## Overlapped batched prefill (on by default)

`aries-rt pack-llm` keeps two prompt chunks in flight during batched prefill. While the NPU runs a projection for one chunk, the host runs the other chunk's attention, norms and activations, quantizes its next projection input, and dequantizes its previous output. Each chunk runs the same operations in the same order as the sequential path, and the earlier chunk always updates a layer's KV cache or recurrent state before the later chunk reads it, so logits are bit-identical. Decode is unchanged. `--no-prefill-overlap` (`PackLlmOptions::prefill_overlap = false`) prefills the chunks one after another instead; `--prefill-overlap` is still accepted.

On an MLA100 with Global8 M=64 packs, the overlap cut the mean TTFT@512 of two runs by 16-20% on Qwen3-1.7B and by 7-12% on Gemma-4-E2B-it, whose runs varied more. Logits matched the sequential path and `--cpu-sim` exactly.

`--prefill-overlap-lag K` starts the earlier chunk `K` NPU phases ahead of the later one, which changes which host phases run while each projection is on the NPU. The default is 1 for Qwen/Llama packs and 0 for Gemma 4, the faster setting for each on that card. Logits are the same for every value.

If a dispatch fails, times out, or host work panics while it runs, the runner stops using the device. If a dispatch is still unconfirmed when the runner is dropped, the runner waits for it once more and releases the cores and DDR only if that wait succeeds. Otherwise it skips the unlock and the DDR free but still drops its device handles, so the driver reclaims both when the device closes or is reset.

`--mock-npu-us N` gives every `MockDevice` dispatch a simulated execution time of `N` µs and rejects DMA or a resubmit while a dispatch is in flight, which measures the overlap off-device.

`--dispatch-stats` adds `dispatch.prefill` and `dispatch.decode` to JSON reports: the dispatch count and the host time spent on input quantization (`quant_ms`), DMA and IMEM uploads (`io_ms`, split into `dma_in_ms`, `imem_ms` and `dma_out_ms`), and output dequantization (`dequant_ms`). With `--prompts-file`, it also reports `prefill_overlap` and the lag in use (`prefill_overlap_lag`). Without the flag, the report has the same fields as before.

## Generalized multimodal sidecars (`--vision-pack`, `--audio-pack`)

`aries_ext::multimodal_pack` adds family-aware `.mxqpack` sidecar loaders and prompt splicing beyond single-model VLM runners:

| Sidecar family | Architecture behavior |
| --- | --- |
| `Qwen3-VL-2B-Instruct` (`Qwen3VlVision`) | `patch=16`, `2x2` spatial merge, bilinear `pos_embed` (BF16/FP16/FP32 host tensor), 3 DeepStack feature streams, interleaved `[24, 20, 20]` 3D M-RoPE |
| `Qwen2.5-VL` (`Qwen25VlVision`) | `patch=14`, `2x2` spatial merge, `window_size=112` window index plan with exact `reverse_index` merger un-shuffling, 2D vision RoPE, contiguous `[16, 24, 24]` 3D M-RoPE (`aries_rt::qwen25_vl`) |
| `Qwen2-VL` (`Qwen2VlVision`) | `patch=14`, `2x2` spatial merge, contiguous 3D M-RoPE |
| `Qwen3-ASR` (`Qwen3AsrAudio`) | Cached 128-bin Whisper log-mel extraction, chunked NPU audio encoder, and `qwen3_asr_tail_tokens` tail trimming |

Both `aries-rt llm` and `aries-rt vlm` wire these paths cleanly:

```sh
# Attach Qwen3-VL / Qwen2.5-VL vision and/or Qwen3-ASR audio sidecars to an LLM bundle
aries-rt llm --model Qwen3-VL-2B-Instruct-aries-rb/ \
  --vision-pack qwen3_vl_vision.mxqpack --image sample.ppm \
  --audio-pack qwen3_asr_audio.mxqpack --audio speech.wav \
  --mock --max-new 16

# Run a standalone Qwen2.5-VL bundle directory (auto-detected from config.json)
aries-rt vlm Qwen2.5-VL-3B-Instruct-aries-rb/ --image sample.ppm --mock --max-tokens 16
```

Sidecar encoders load, execute, and drop before the LLM decoder allocates NPU DDR, keeping peak device memory bounded to one active model at a time.

## License

Licensed under `Apache-2.0`. Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
