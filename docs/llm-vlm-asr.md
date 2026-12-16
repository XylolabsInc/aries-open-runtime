# LLM, VLM, and ASR Execution Paths

Generative text, vision-language, and speech pipelines in `aries-open-runtime` (MXQv8 single/multi-bank LLMs, `ImemTracker`, 64 MiB chunked DMA, `Qwen2-VL`, `Qwen3-VL`, `Qwen3-ASR`, legacy `320 B` IMEM reload, `0x8003` FP16 I/O, and legacy `< 1.4` `@RMI` broadcast).

## Path 1: Public `mobilint/*-aries-rb` MXQv8 LLM Bundles

Hugging Face bundles (`Qwen2.5-0.5B-Instruct`, `Qwen3-0.6B`, `Llama-3.2-1B-Instruct`, `Qwen3-1.7B`, `Llama-3.1-8B-Instruct`) ship one `decoder.mxq` (all transformer layers + LM head) with host embeddings (`model.safetensors`, FP32/FP16/BF16 `[vocab, H]`), `tokenizer.json`, `config.json`, `generation_config.json`, and `HF_RUNTIME_MANIFEST.json`.

### MXQv8 Prefill / Decode Split (`@IVG`)

MXQv8 shares one weight arena (`@BIN`) across multiple instruction variants (`@INB`) dispatched by an ordered predicate table (`@IVG`) keyed by core mode (`0x80 = Single`, `0x83 = Global4`, `0x84 = Global8`):

- Every step evaluates `S` (new input rows, predicate type `3`, axis `0x2001`) and `P` (cached prefix length, predicate type `8`, axis `2`, op `5` = `<=`). First match wins.
- Standard 8-entry dispatch schedule (`variant_id` `0..7`; unnamed variant `8` is staged in DDR but undispatched):
  - `id 0` (`decode`): `S <= 1` (single-token decode or 1-row final prefill chunk).
  - `id 1..3` (`prefill_128_cache_le_{4096,8192,12288}`): `S <= 128` with `P` caps (`3968`, `8064`, `12160`).
  - `id 4` (`prefill_128`): `S <= 128` above `P = 12,160`.
  - `id 5..7` (`prefill_cache_le_{4096,8192,12288}`): larger chunks (up to `256` or `512` rows) under model-specific `P` limits (`3584/7680/11776` on `Qwen3-0.6B`; `3072/7168/11264` on `Qwen2.5-0.5B`, `Llama-3.2-1B`, `Qwen3-1.7B`), falling back to `128`-row chunks past the highest limit.
- Before submitting each step, the runtime activates the selected variant's `0xFF14` IMEM bootstrap (skipped if resident in `ImemTracker`) and writes BAR4 `@RMI` dynamic regs (`in_delta`, `out_delta`, `seq_len`, `cache_end = P + S`) at `0x1_08C0_0000` (Cluster 0) and `0x1_18C0_0000` (Cluster 1).

### `@CAD` KV Cache and Multi-Bank 7B-8B Models

- `@CAD` declares two DDR buffers per layer (K and V), each `max_seq_len * num_key_value_heads * head_dim` bytes (1 B/elem for 16,384-token INT8 KV: `96 MiB` on `Qwen2.5-0.5B`, `256 MiB` on `Llama-3.2-1B`, `896 MiB` on `Qwen3-0.6B` and `Qwen3-1.7B`).
- KV cache spans sit inside the relocated DDR plan and are zero-cleared over DMA before each sequence for deterministic KV replay.
- Models exceeding one `4 GiB` bank (`Llama-3.1-8B-Instruct`, `7,550.8 MiB` in `global8`) allocate across Banks 0 and 1 and patch `MOVI`/`DMA_LOAD`/`DMA_STORE` via `AddressMap::PerBank`.

### Measured Pure-Rust MXQv8 LLM Performance (`fw 1.2.8`)

Batch-1 greedy generation on MLA100 (`aries-open-driver@a1bfa28`, `fw 1.2.8`, IOMMU `DMA`, zero vendor user-space libraries; host runs tokenization and embedding lookup):

| Model | Mode | Resident DDR (MiB) | Prefill (ms) | TTFT (ms) | Decode (tokens/s) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `global8` | 1,628.0 | 10.34 | 10.43 | 136.77 | 5 in / 24 out EN (`136.99` tokens/s KO); deterministic KV replay |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `global4` | 1,675.9 | 8.16 | 8.25 | 130.02 | 2 in / 3 out EN |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `single` | 489.1 | 11.68 | 11.77 | 119.63 | 2 in / 2 out EN |
| `mobilint/Qwen3-0.6B-aries-rb` | `global8` | 2,720.4 | 18.64 | 18.74 | 70.21 | 5 in / 24 out EN |
| `mobilint/Llama-3.2-1B-Instruct-aries-rb` | `global8` | 3,420.4 | 17.70 | 17.79 | 71.44 | 6 in / 24 out EN |
| `mobilint/Qwen3-1.7B-aries-rb` | `global8` | 3,516.7 | 26.79 | 26.90 | 47.38 | 5 in / 24 out EN |
| `mobilint/Llama-3.1-8B-Instruct-aries-rb` | `global8` | 7,550.8 | 87.24 | 87.34 | 13.94 | 6 in / 24 out EN; spans DDR Banks 0 and 1 |

## Path 2: `mxcc`-Compiled `.mxqpack` LLMs (`skt/A.X-3.1-Light`)

`aries-open-compiler` (`mxcc compile-llm`) compiles HF `LlamaForCausalLM` `.safetensors` into a `.mxqpack` (`MXQP` v1) bundle of per-projection ARIES GEMM `.mxq` subgraphs:

- Full 32-layer `skt/A.X-3.1-Light` (7.26B, `hidden_size = 4096`, `intermediate_size = 10880`, MHA 32/32, `vocab_size = 102400`) compiles into 225 resident subgraphs (`32 x 7` projections + LM-head shards) across all 4 LPDDR4X banks (`3,482.94 MiB` W4A8 + W8 LM head; `6,546.94 MiB` W8A8).
- Execution split: linear projections and LM-head shards run on ARIES via `aries-open-driver`; RMSNorm, RoPE, SwiGLU, and cached attention run on host (`~2.9..3.6 ms` host overhead per token; `9.01` tokens/s EN / `8.80` tokens/s KO in W4A8 + W8 head, `6.56` tokens/s EN / `6.54` tokens/s KO in W8A8).

## Path 3: Vision-Language Models (VLM)

Two pure-Rust VLM pipelines use `ImemTracker` so vision encoder and text decoder `.mxq` graphs coexist in DDR without clobbering IMEM:

### Qwen2-VL (`vlm.rs`)

- Loads `*_vision_transformer.mxq` and `*_text_model.mxq` simultaneously.
- Applies CLIP RGB normalization (`mean = [0.48145466, 0.4578275, 0.40821073]`, `std = [0.26862954, 0.2613026, 0.2757771]`), runs the vision encoder on NPU (`0x8003` FP16 outputs), and splices visual embeddings into `<|image_pad|>` slots of `inputs_embeds` before MXQv8 prefill and decode.

### Qwen3-VL Dynamic-Resolution (`qwen3_vl.rs`)

- Supports `2B`, `4B` (single-bank), and `8B` (multi-bank) Qwen3-VL bundles.
- `smart_resize()` chooses aspect-ratio-preserving `(target_h, target_w)` multiples of `patch_size * merge_size` within `[min_pixels, max_pixels]`.
- Vision encoder (`*_vision-W4V8.mxq`): 3 inputs (folded image patches, bilinear `pos_embed`, 2-D `rotateTensor`) -> 4 outputs (`merger` visual embeddings + 3 DeepStack feature tensors).
- Text decoder (`*_text-W4V8.mxq`): 5 inputs (spliced `inputs_embeds`, 3 split DeepStack residual streams, interleaved 3-D M-RoPE `rotateTensor`) -> 1 logits output.
- Live MLA100 result (`mobilint/Qwen3-VL-2B-Instruct`, `global8`, `fw 1.2.8`, 234 merged vision tokens + 3 DeepStack streams + 3-D M-RoPE -> 24 output tokens): vision encode `132.87 ms`, text prefill `216.22 ms`, TTFT `354.68 ms`, decode `21.68` tokens/s.

## Path 4: Speech Recognition (ASR)

`crates/aries-rt/src/asr.rs` implements a pure-Rust audio frontend and NPU ASR pipeline for `Qwen3-ASR` bundles:

- Reads RIFF/WAVE (`.wav`, PCM 16-bit signed or IEEE float 32-bit), downmixes to mono, linearly resamples to `16 kHz`, and computes log-mel spectrograms in Rust with zero external audio libraries.
- Runs the audio encoder `.mxq` on NPU (`0x8003` FP16 tensors, legacy `< 1.4` `@RMI` broadcast where needed), splices audio embeddings into the prompt, and decodes autoregressively via MXQv8.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
