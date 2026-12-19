<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# LLM, VLM, and ASR execution paths

Generative text, vision-language, and speech pipelines in `aries-open-runtime`: MXQv8 single/multi-bank LLMs, `mxcc` `.mxqpack` (`MXQP` v1/v2) LLMs, `Qwen2-VL`, `Qwen3-VL`, and `Qwen3-ASR`.

## Path 1: public `mobilint/*-aries-rb` MXQv8 LLM bundles

Hugging Face bundles (`Qwen2.5-0.5B-Instruct`, `Qwen3-0.6B`, `Llama-3.2-1B-Instruct`, `Qwen3-1.7B`, `Llama-3.1-8B-Instruct`) ship one `decoder.mxq` (all transformer layers + LM head) with host embeddings (`model.safetensors`, FP32/FP16/BF16 `[vocab, H]`), `tokenizer.json`, `config.json`, `generation_config.json`, and `HF_RUNTIME_MANIFEST.json`.

### MXQv8 prefill / decode split (`@IVG`)

MXQv8 shares one weight arena (`@BIN`) across multiple instruction variants (`@INB`) dispatched by an ordered predicate table (`@IVG`) keyed by core mode (`0x80 = Single`, `0x83 = Global4`, `0x84 = Global8`):

- Every step evaluates `S` (new input rows, predicate type `3`, axis `0x2001`) and `P` (cached prefix length, predicate type `8`, axis `2`, op `5` = `<=`); first match wins.
- Standard 8-entry schedule (`variant_id 0..7`; unnamed variant `8` stays undispatched):
  - `id 0` (`decode`): `S <= 1` (single-token decode or 1-row final prefill chunk).
  - `id 1..3` (`prefill_128_cache_le_{4096,8192,12288}`): `S <= 128` under `P` caps (`3968`, `8064`, `12160`).
  - `id 4` (`prefill_128`): `S <= 128` above `P = 12,160`.
  - `id 5..7` (`prefill_cache_le_{4096,8192,12288}`): `256`- or `512`-row chunks under model-specific `P` caps (`3584/7680/11776` on `Qwen3-0.6B`; `3072/7168/11264` on `Qwen2.5-0.5B`, `Llama-3.2-1B`, `Qwen3-1.7B`), falling back to `128`-row chunks past the top cap.
- Before dispatch, the runtime loads the selected variant's `0xFF14` bootstrap (skipped if resident in `ImemTracker`) and writes BAR4 `@RMI` dynamic regs (`in_delta`, `out_delta`, `seq_len`, `cache_end = P + S`) at `0x1_08C0_0000` (Cluster 0) and `0x1_18C0_0000` (Cluster 1).

### `@CAD` KV cache and multi-bank 7B-8B models

- `@CAD` declares two DDR buffers per layer (K and V), `max_seq_len * num_key_value_heads * head_dim` bytes each (16,384-token INT8 KV: `96 MiB` on `Qwen2.5-0.5B`, `256 MiB` on `Llama-3.2-1B`, `896 MiB` on `Qwen3-0.6B` and `Qwen3-1.7B`), zero-cleared over DMA before each sequence for deterministic replay.
- Models exceeding one `4 GiB` bank (`Llama-3.1-8B-Instruct`, `7,550.8 MiB` in `global8`) allocate across Banks 0 and 1 and relocate via `AddressMap::PerBank`.

### Pure-Rust MXQv8 LLM results (`fw 1.2.8`)

Batch-1 greedy generation on MLA100 (`aries-open-driver@a1bfa28`, `aries-open-runtime@215992d` / `514ed02`, `fw 1.2.8`, IOMMU `DMA`, zero vendor user-space libraries; host runs tokenization and embedding lookup):

| Model | Mode | Resident DDR (MiB) | Prefill (ms) | TTFT (ms) | Decode (tokens/s) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `global8` | 1,628.0 | 10.62 | 10.72 | 137.84 | 5 in / 24 out EN (`514ed02`); deterministic KV replay |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `global4` | 1,675.9 | 8.16 | 8.25 | 130.02 | 2 in / 3 out EN (`215992d`) |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `single` | 489.1 | 11.68 | 11.77 | 119.63 | 2 in / 2 out EN (`215992d`) |
| `mobilint/Qwen3-0.6B-aries-rb` | `global8` | 2,720.4 | 19.11 | 19.21 | 70.20 | 5 in / 24 out EN (`514ed02`) |
| `mobilint/Llama-3.2-1B-Instruct-aries-rb` | `global8` | 3,420.4 | 17.97 | 18.06 | 72.18 | 6 in / 24 out EN (`514ed02`) |
| `mobilint/Qwen3-1.7B-aries-rb` | `global8` | 3,516.7 | 26.48 | 26.59 | 47.48 | 5 in / 24 out EN (`514ed02`) |
| `mobilint/Llama-3.1-8B-Instruct-aries-rb` | `global8` | 7,550.8 | 87.72 | 87.83 | 13.92 | 6 in / 24 out EN (`514ed02`); spans DDR Banks 0 and 1 |

## Path 2: `mxcc`-compiled `.mxqpack` LLMs (`pack-llm`)

`aries-rt pack-llm` executes `.mxqpack` (`MXQP` v1/v2) LLM bundles compiled by `aries-open-compiler` (`mxcc compile-llm`), covering Llama (`skt/A.X-3.1-Light`, `Llama-3.*`), Qwen3, Qwen3.5 (GDN), and Gemma 4 (`E2B`/`E4B`/`12B`), including `MXQP v2` Hadamard rotation (`hadamard_block_v1`), 16-bit `PL_HL_S8S8` activations (`a16_s8s8_v1`), and overlapped batched prefill (`batched_gemm_v1`; see [fast-runtime-and-multimodal.md](fast-runtime-and-multimodal.md)).

- Linear projections and `lm_head` run on ARIES across all 4 DDR banks; RMSNorm, RoPE, SwiGLU/GeGLU, GDN recurrence, and cached attention run on host with SIMD kernels.
- `--kv-compact` (off by default) keeps a bf16 copy of the host KV cache for decode attention, at half the f32 cache's memory on top; see [fast-runtime-and-multimodal.md](fast-runtime-and-multimodal.md).
- Measured 32-layer `skt/A.X-3.1-Light` (7.26B, `aries-open-driver@a1bfa28`, `fw 1.2.8`, batch 1, greedy, MTP off):
  - 1-core (`225` subgraphs): `3,483.25 MiB` W4A8 + W8 head (`--parallel-qkv`, `11.87` EN / `11.84` KO tokens/s, `2.61-2.74 ms` host per token); `6,546.94 MiB` W8A8 (`6.56` EN / `6.54` KO tokens/s, `2.95-3.51 ms` host per token).
  - Vertically fused multi-core (`--fuse-qkv-mlp --oc-shards N` + `--mmap-imem`, AVX-512 host ops): `258` subgraphs (2-core, `3,489.31 MiB`, `14.08` KO / `14.07` EN tokens/s), `516` (4-core, `3,497.31 MiB`, `14.70` KO / `14.69` EN tokens/s), `1,032` (8-core, `3,521.31 MiB`, `14.51` KO / `14.46` EN tokens/s; W8A8 8-core `6,593.31 MiB`, `8.37` EN / `8.36` KO tokens/s), with `1.12-1.74 ms` host per token.

### Checking single projections on the card (`pack-probe`)

`aries-rt pack-probe PACK --names <projection,...> --rows <M>` loads only the named projections of a `.mxqpack` and runs each as one batched dispatch, then compares the output with the CPU simulator bit for bit, together with the raw output bytes at every offset the readback reads. Before each dispatch those bytes hold the complement of their expected values, so a byte the dispatch does not store fails the check. It stops at the first mismatch or error. `--write-placement FILE` records where a `pack-llm` load puts every projection, using a mock device. With `--placement FILE`, each projection is then loaded at those addresses, and it is dispatched only if a digest of what the load wrote (uploads, I/O addresses, DDR spans, IMEM boots and host metadata) matches the record. That way a probed projection runs the same relocated streams a full run would.

Modes are `seq` (input DMA, dispatch, output DMA) and `split` (submit, then wait). `split_dma` and `split_dma_read` also write to, or read back and check, a separate scratch DDR region while the dispatch runs. `--write-reference` with `--reference-dir` stores the CPU outputs once, so a card run only has to read them. Reference files (`<name>.rows<R>.seed<S>.v3.ref`) start with a header that names the format version, the device rounding order, rows, width, seed and a digest of the pack's entries. A run refuses a file with any other header, or a reference file of an earlier format, and asks for it to be deleted and regenerated. Teardown frees nothing until the cores are confirmed idle, and keeps every DDR allocation and the core lock if they are not.

## Path 3: vision-language models (VLM)

Two VLM pipelines share one `AriesRuntime` via `ImemTracker` so vision encoder and text decoder `.mxq` graphs coexist in DDR without clobbering IMEM:

### Qwen2-VL (`vlm.rs`)

Loads `*_vision_transformer.mxq` and `*_text_model.mxq`, applies CLIP RGB normalization (`mean = [0.48145466, 0.4578275, 0.40821073]`, `std = [0.26862954, 0.2613026, 0.2757771]`), runs the vision encoder (`0x8003` FP16 outputs), and splices visual embeddings into `<|image_pad|>` slots before MXQv8 decode. On MLA100 (`mobilint/Qwen2-VL-2B-Instruct`, `global8`, `fw 1.2.8`, `514ed02`, 64 vision tokens): vision encode `99.81 ms`, text prefill `90.16 ms`, TTFT `189.97 ms`, decode `18.62` tokens/s.

### Qwen3-VL dynamic-resolution (`qwen3_vl.rs`)

Supports `2B`, `4B` (single-bank), and `8B` (multi-bank) bundles. `smart_resize()` chooses `(target_h, target_w)` multiples of `patch_size * merge_size` within `[min_pixels, max_pixels]`. The vision encoder (`*_vision-W4V8.mxq`) takes folded image patches, bilinear `pos_embed`, and 2-D `rotateTensor` and emits `merger` visual embeddings plus 3 DeepStack feature streams; the text decoder (`*_text-W4V8.mxq`) consumes spliced `inputs_embeds`, 3 DeepStack streams, and interleaved 3-D M-RoPE `rotateTensor`. On MLA100 (`mobilint/Qwen3-VL-2B-Instruct`, `global8`, `fw 1.2.8`, `514ed02`, 234 merged vision tokens): vision encode `128.87 ms`, text prefill `204.57 ms`, TTFT `339.54 ms`, decode `21.74` tokens/s.

## Path 4: speech recognition (ASR)

`crates/aries-rt/src/asr.rs` decodes RIFF/WAVE (`.wav`, PCM s16 or IEEE f32), downmixes to mono, linearly resamples to `16 kHz`, and computes log-mel spectrograms in Rust with no external audio libraries. It runs the audio encoder `.mxq` on NPU (`0x8003` FP16, legacy `< 1.4` `@RMI` broadcast where needed), splices audio embeddings, and decodes via MXQv8. On MLA100 (`mobilint/Qwen3-ASR-1.7B`, `global8`, `fw 1.2.8`, `5f6424e`): EN (`1.97 s`, 2 chunks / 26 audio tokens) encoder `33.14 ms`, prefill `69.15 ms`, TTFT `69.16 ms`, decode `17.46` tokens/s; KO (`3.06 s`, 4 chunks / 40 audio tokens) encoder `62.48 ms`, prefill `92.71 ms`, TTFT `92.71 ms`, decode `17.45` tokens/s.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
