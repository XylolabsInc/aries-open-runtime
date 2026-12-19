<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Host SIMD kernels, pipelined execution, and multimodal sidecars

Host SIMD kernels, double-buffered execution, BAR4 write-combining bursts, overlapped batched prefill, and multimodal sidecar packs in `aries-open-runtime`.

## Host SIMD kernels (`aries-rt::simd_ops`, `quant`, `safetensors`)

Host pre/post-processing and hybrid decoder ops dispatch at runtime on x86-64 (AVX-512F / AVX2+FMA / F16C) and statically to NEON on aarch64, with scalar fallbacks for reference parity:

| Module | Kernels | Architecture paths |
| --- | --- | --- |
| `aries_rt::quant` | INT8 per-tensor, RGB-3ch, per-channel, and dynamic quantization; INT8 dequantization; fused INT8 `argmax_i8_min_max`; IEEE-754 FP16 pack/unpack | AVX-512F, AVX2+F16C, NEON, scalar |
| `aries_rt::safetensors` | `unpack_bf16_to_f32_into` for BF16 embedding and position tables | AVX-512F, AVX2, NEON, scalar |
| `aries_rt::simd_ops` | `dot_f32`, `axpy_f32`, `scale_inplace`, `weighted_blend4_into`, `rms_norm_into`, `rms_norm_add_into`, `layer_norm_into`, 1D/2D/M-RoPE (`RopeCosSinTable`), `swiglu_into`, `geglu_into`, `softmax_inplace`, `gqa_attention_decode_into`, `gdn_recurrent_step_into`, `fwht_blocks_inplace` | AVX-512F, AVX2+FMA, NEON, scalar |
| `aries_rt::asr` | Cached `OnceLock` Whisper 128-bin and 80-bin mel filterbanks with sparse non-zero mel bin spans (bit-identical to scalar) | All targets |
| `aries_rt::qwen3_vl` | Bit-exact SIMD bilinear `pos_embed` interpolation and reusable `MRoPECache` | All targets |

Compare scalar baselines against active SIMD paths:

```sh
cargo run --release -p aries-rt --example simd_bench
```

## BAR4 WC batching, `SharedIoArena`, and `DoubleBufferedPipeline`

- `crates/aries-ioctl/src/linux.rs` issues 32-bit DWORD volatile stores on write-combining BAR4 windows (`MappedBarWindow::write_words32_sync`, `bar4_write_cached`, `bar4_write_blocks_batch`) with per-page last-dword PCIe readback and a 16-block stack fast path.
- `aries_rt::fast_pipe::SharedIoArena` pairs double-buffered pinned host buffers with NPU DDR I/O slots, BAR4 IMEM uploads, dynamic INT8 input quantization, and zero-dequantization greedy INT8 argmax.
- `aries_rt::fast_pipe::DoubleBufferedPipeline` overlaps host quantization and post-processing with asynchronous NPU execution across `SingleCore`, `MultiCore`, `Global4`, and `Global8`.

## Overlapped batched prefill (on by default)

`aries-rt pack-llm` keeps two prompt chunks in flight during batched prefill. While the NPU runs a projection for one chunk, the host runs the other chunk's attention, norms, and activations, quantizes its next input, and dequantizes its previous output. Each chunk executes the same ops in the same order as the sequential path, and the earlier chunk updates KV cache or recurrent state before the later chunk reads it, so logits match bit-for-bit. Decode is unchanged. Pass `--no-prefill-overlap` (`PackLlmOptions::prefill_overlap = false`) to run chunks sequentially (`--prefill-overlap` stays accepted).

On an MLA100 with Global8 `M=64` packs, overlap reduced mean TTFT@512 across two runs by 16-20% on Qwen3-1.7B and 7-12% on Gemma-4-E2B-it (higher run-to-run variance), with logits matching the sequential path and `--cpu-sim` bit-for-bit.

Prefill attention, the one compute-bound host step, splits its rows over up to every hardware thread (at most 32, and fewer for short chunks; `ARIES_ATTN_THREADS` overrides the cap). The short memory-bound steps keep the host pool's cap of 8 threads (`ARIES_HOST_THREADS`), because with every hardware thread busy they lose more to descheduling than they gain. Splitting the rows does not change any row's arithmetic. On an MLA100 host with 6 cores and 12 threads, this cut TTFT@512 by about 16 ms on Qwen3-1.7B.

`--prefill-overlap-lag K` starts the earlier chunk `K` NPU phases ahead of the later one (default `1` for Qwen/Llama packs, `0` for Gemma 4; logits match for every `K`).

If a dispatch fails, times out, or host code panics while a dispatch is in flight, the runner stops issuing new work. On drop, if a dispatch remains unconfirmed, it waits once more and releases cores and DDR only if that wait succeeds; otherwise it skips direct core release and DDR free and drops its device handles so the kernel driver reclaims both on close or reset.

`--mock-npu-us N` simulates `N` us per `MockDevice` dispatch and rejects DMA or resubmission while a dispatch is active, letting you profile overlap off-device.

`--dispatch-stats` adds `dispatch.prefill` and `dispatch.decode` to JSON reports: dispatch count plus host time in quantization (`quant_ms`), DMA/IMEM uploads (`io_ms`, split into `dma_in_ms`, `imem_ms`, and `dma_out_ms`), and dequantization (`dequant_ms`). With `--prompts-file`, it also records `prefill_overlap` and `prefill_overlap_lag`.

`--dispatch-trace <file.jsonl>` writes per-dispatch timing records on the device and Mock backends. It creates a new regular file exclusively and fails before device setup if creation fails, including when the path already exists. With `--cpu-sim`, the option is ignored. A background writer drains and flushes the queue. A full 1,024-record queue drops incoming records. The final `summary` provides `dropped_records` when the writer finishes draining and flushes successfully. At shutdown the runner allows 90 ms for the writer to finish closing the file and uses the remainder of its 100 ms budget to emit a warning to stderr if the writer times out. A write failure disables tracing and generation continues. A missing or partial `summary` means the trace is incomplete and the drop count is unavailable.

Trace times are in microseconds since pack load. The `variant` and `variant_id` fields contain the selected `@IVG` entry name and numeric ID. Both are `null` for subgraphs without an entry. `slot` is the arena I/O slot the dispatch used. Every dispatch record has it, and it is `0` unless `--prefill-slots 2` put the dispatch on the second slot. For a dispatch with split transfers, `dma_in_intervals` or `dma_out_intervals` lists the individual transfers. For staged prefill on slot 0, `t_dma_out_end` marks the end of the device read and `host_copy_us` measures the subsequent host copy, which is included in the aggregate `dma_out_ms`. On slot 1 the output interval also covers that copy, and the record has no `host_copy_us`.

With two slots, the runner uploads the first input of each phase before launching its dispatch, and with `ARIES_PREFILL_SLOT_DEFER=1` it reads the last output of each phase after the dispatch record is written. Each of these transfers gets its own `slot_dma` record with `phase`, `token`, `slot`, `dir` (`in` or `out`), `name`, `m_rows`, `bytes`, `t_start` and `t_end`. `seq` numbers dispatch records only, so `slot_dma` records have none. The dispatch record leaves such a transfer out: `in_bytes` or `out_bytes` is `0`, and its `t_dma_in_*` or `t_dma_out_*` times are `null`. An `in` record belongs to the next dispatch with the same `token` and `slot`, and an `out` record to the latest one.

## Arena DMA registration

`pack-llm` pins each exact-size buffer of its shared I/O arena as one DMA registration, so every transfer is a single driver job. On an MLA100, that moves 9-13 GB/s host-to-device and 7.5-9.8 GB/s device-to-host for 256 KiB-2 MiB buffers. Splitting the same buffers into 64 KiB polled chunks gives 5.7 and 5.2 GB/s. With Global8 `M=64` packs, the change cut TTFT@128 by 9.5% on Qwen3-1.7B and 9.9% on Gemma-4-E2B-it, and TTFT@512 by 7.3% and 5.2%. Logits were byte-identical, and decode speed was unchanged.

`ARIES_IO_PIN_PARTS=0` restores the 64 KiB polled chunks. `ARIES_IO_PIN_PARTS=N` (2-16) splits each pin into `N` page-aligned registrations, and `ARIES_IO_DMA_THREADS=N` (1-4) issues one transfer's registrations from `N` threads; neither was faster on the MLA100. `cargo run --release -p aries-rt --example dma_bw -- /dev/aries0 200` measures the transfer rates on your card; set `ARIES_NO_CHUNKED_POLL=1` to compare one-registration buffers.

## Compact KV cache for decode (`--kv-compact`)

`--kv-compact` (`PackLlmOptions::kv_compact`, off by default) keeps a bf16 copy of each layer's host KV cache next to the f32 one. When decoding generated tokens, attention reads the copy: it widens four keys or 64 values at a time back to f32 and runs the same kernels, so it reads half the KV bytes per cached position. Prompt processing reads the f32 cache on every path (batched, one token at a time, and multimodal spans), so prompt logits are bit-identical with and without the flag.

The copy adds half the f32 cache's host memory. For Qwen3-1.7B at `--max-seq-len 2048`, the f32 cache is 448 MiB and the copy adds 224 MiB.

The bf16 copy changes generated-token logits slightly: KL to the f32 cache averaged 0.00025 on Qwen3-1.7B and 0.00035 on Gemma-4-E2B-it over three texts of about 1,150 tokens, measured on `--cpu-sim` with every attention read going through the copy. The top token matched 99.5% and 99.3% of the time.

On an MLA100 with Global8 `M=64` packs, 64 generated tokens per prompt and medians of three runs per setting, the generated tokens were identical with and without the flag. Prompt logits were byte-identical.

| Qwen3-1.7B prompt tokens | 128 | 512 | 1024 | 1920 |
| --- | --- | --- | --- | --- |
| Decode tokens/s, off | 29.85 | 27.98 | 26.17 | 23.26 |
| Decode tokens/s, on | 29.57 | 28.70 | 27.76 | 26.50 |
| Change | -0.9% | +2.6% | +6.1% | +14.0% |
| TTFT change | +5.0% | +2.3% | +4.3% | +3.9% |

Decode gains grow with context because the f32 cache stops fitting in the host's cache. Time to first token rises by 2-5%: the copy is written during prompt processing, though no prompt reads it. On Gemma-4-E2B-it the flag did not help: its one KV head and 512-token sliding window keep the f32 cache small, and decode was 0.3-2.2% slower. Use the flag for Qwen- or Llama-style packs with long contexts.

## Second prefill I/O slot (`--prefill-slots 2`, held back)

Overlapped batched prefill runs two prompt chunks at once: one chunk's dispatch executes while the host works on the other. `--prefill-slots 2` gives the arena a second input/output slot and gives each eligible single-shard prefill projection a copy of its batched streams that points at it, so each chunk can write its next input while the other chunk's dispatch runs. Decode always uses one slot.

A projection takes the second slot only if the runtime can show that a slot-1 dispatch never touches slot-0 memory. It traces every DMA of each copied stream against its slot-0 original. It refuses opcodes and DMA forms it does not model, stores into code, and any variant that starts through an IMEM bootstrap handoff, because the trace does not yet prove which bytes that handoff leaves in IMEM. Every Global8 pack starts that way, so for now every projection keeps one slot and `--prefill-slots 2` logs why. With the handoff accepted, an earlier build measured TTFT@128 -7.3% and TTFT@512 -5.9% on the Qwen3-1.7B Global8 `M=64` pack on an MLA100, with byte-identical logits.

## Generalized multimodal sidecars (`--vision-pack`, `--audio-pack`)

`aries_ext::multimodal_pack` loads family-aware `.mxqpack` sidecars and splices embeddings into prompts:

| Sidecar family | Architecture behavior |
| --- | --- |
| `Qwen3-VL-2B-Instruct` (`Qwen3VlVision`) | `patch=16`, `2x2` spatial merge, bilinear `pos_embed` (BF16/FP16/FP32 host tensor), 3 DeepStack feature streams, interleaved `[24, 20, 20]` 3D M-RoPE |
| `Qwen2.5-VL` (`Qwen25VlVision`) | `patch=14`, `2x2` spatial merge, `window_size=112` window index plan with exact `reverse_index` merger un-shuffling, 2D vision RoPE, contiguous `[16, 24, 24]` 3D M-RoPE (`aries_rt::qwen25_vl`) |
| `Qwen2-VL` (`Qwen2VlVision`) | `patch=14`, `2x2` spatial merge, contiguous 3D M-RoPE |
| `Qwen3-ASR` (`Qwen3AsrAudio`) | Cached 128-bin Whisper log-mel extraction, chunked NPU audio encoder, and `qwen3_asr_tail_tokens` tail trimming |

Both `aries-rt llm` and `aries-rt vlm` accept these flags:

```sh
# Attach Qwen3-VL / Qwen2.5-VL vision and/or Qwen3-ASR audio sidecars to an LLM bundle
aries-rt llm --model Qwen3-VL-2B-Instruct-aries-rb/ \
  --vision-pack qwen3_vl_vision.mxqpack --image sample.ppm \
  --audio-pack qwen3_asr_audio.mxqpack --audio speech.wav \
  --mock --max-new 16

# Run a standalone Qwen2.5-VL bundle directory (auto-detected from config.json)
aries-rt vlm Qwen2.5-VL-3B-Instruct-aries-rb/ --image sample.ppm --mock --max-tokens 16
```

Sidecar encoders load, execute, and drop before the text decoder allocates NPU DDR, keeping peak device memory bounded to one active model.

## License

`Apache-2.0`. Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
