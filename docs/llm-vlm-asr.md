# LLM, VLM, and ASR execution paths

Generative text, vision-language, and speech pipelines on `main` in `aries-open-runtime` (MXQv8 single/multi-bank LLMs, `ImemTracker`, 64 MiB chunked DMA, `Qwen2-VL`, `Qwen3-VL`, `Qwen3-ASR`, legacy `320 B` IMEM reload, `0x8003` FP16 I/O, and legacy `< 1.4` `@RMI` broadcast).

## Path 1: public `mobilint/*-aries-rb` MXQv8 LLM bundles

Hugging Face bundles (`Qwen2.5-0.5B-Instruct`, `Qwen3-0.6B`, `Llama-3.2-1B-Instruct`, `Qwen3-1.7B`, `Llama-3.1-8B-Instruct`) ship one `decoder.mxq` (all transformer layers + LM head) with host embeddings (`model.safetensors`, FP32/FP16/BF16 `[vocab, H]`), `tokenizer.json`, `config.json`, `generation_config.json`, and `HF_RUNTIME_MANIFEST.json`.

### MXQv8 prefill / decode split (`@IVG`)

MXQv8 shares one weight arena (`@BIN`) across multiple instruction variants (`@INB`) dispatched by an ordered predicate table (`@IVG`) keyed by core mode (`0x80 = Single`, `0x83 = Global4`, `0x84 = Global8`):

- Every step evaluates `S` (new input rows, predicate type `3`, axis `0x2001`) and `P` (cached prefix length, predicate type `8`, axis `2`, op `5` = `<=`). First match wins.
- Standard 8-entry dispatch schedule (`variant_id` `0..7`; unnamed variant `8` is staged in DDR but undispatched):
  - `id 0` (`decode`): `S <= 1` (single-token decode or 1-row final prefill chunk).
  - `id 1..3` (`prefill_128_cache_le_{4096,8192,12288}`): `S <= 128` with `P` caps (`3968`, `8064`, `12160`).
  - `id 4` (`prefill_128`): `S <= 128` above `P = 12,160`.
  - `id 5..7` (`prefill_cache_le_{4096,8192,12288}`): larger chunks (up to `256` or `512` rows) under model-specific `P` limits (`3584/7680/11776` on `Qwen3-0.6B`; `3072/7168/11264` on `Qwen2.5-0.5B`, `Llama-3.2-1B`, `Qwen3-1.7B`), falling back to `128`-row chunks past the highest limit.
- Before submitting each step, the runtime activates the selected variant's `0xFF14` IMEM bootstrap (skipped if resident in `ImemTracker`) and writes BAR4 `@RMI` dynamic regs (`in_delta`, `out_delta`, `seq_len`, `cache_end = P + S`) at `0x1_08C0_0000` (Cluster 0) and `0x1_18C0_0000` (Cluster 1).

### `@CAD` KV cache and multi-bank 7B-8B models

- `@CAD` declares two DDR buffers per layer (K and V), each `max_seq_len * num_key_value_heads * head_dim` bytes (1 B/elem for 16,384-token INT8 KV: `96 MiB` on `Qwen2.5-0.5B`, `256 MiB` on `Llama-3.2-1B`, `896 MiB` on `Qwen3-0.6B` and `Qwen3-1.7B`).
- KV cache spans sit inside the relocated DDR plan and are zero-cleared over DMA before each sequence for deterministic KV replay.
- Models exceeding one `4 GiB` bank (`Llama-3.1-8B-Instruct`, `7,550.8 MiB` in `global8`) allocate across Banks 0 and 1 and patch `MOVI`/`DMA_LOAD`/`DMA_STORE` via `AddressMap::PerBank`.

### Measured pure-Rust MXQv8 LLM performance (`fw 1.2.8`)

Batch-1 greedy generation on MLA100 (`aries-open-driver@a1bfa28`, `aries-open-runtime@215992d` / `514ed02`, `fw 1.2.8`, IOMMU `DMA`, zero vendor user-space libraries; the host runs tokenization and embedding lookup):

| Model | Mode | Resident DDR (MiB) | Prefill (ms) | TTFT (ms) | Decode (tokens/s) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `global8` | 1,628.0 | 10.62 | 10.72 | 137.84 | 5 in / 24 out EN (`514ed02`); deterministic KV replay |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `global4` | 1,675.9 | 8.16 | 8.25 | 130.02 | 2 in / 3 out EN (`215992d`) |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `single` | 489.1 | 11.68 | 11.77 | 119.63 | 2 in / 2 out EN (`215992d`) |
| `mobilint/Qwen3-0.6B-aries-rb` | `global8` | 2,720.4 | 19.11 | 19.21 | 70.20 | 5 in / 24 out EN (`514ed02`) |
| `mobilint/Llama-3.2-1B-Instruct-aries-rb` | `global8` | 3,420.4 | 17.97 | 18.06 | 72.18 | 6 in / 24 out EN (`514ed02`) |
| `mobilint/Qwen3-1.7B-aries-rb` | `global8` | 3,516.7 | 26.48 | 26.59 | 47.48 | 5 in / 24 out EN (`514ed02`) |
| `mobilint/Llama-3.1-8B-Instruct-aries-rb` | `global8` | 7,550.8 | 87.72 | 87.83 | 13.92 | 6 in / 24 out EN (`514ed02`); spans DDR Banks 0 and 1 |

## Path 2: `mxcc`-compiled `.mxqpack` LLMs (`skt/A.X-3.1-Light`)

`aries-open-compiler` (`mxcc compile-llm`) compiles HF `LlamaForCausalLM` `.safetensors` into a `.mxqpack` (`MXQP` v1) bundle of ARIES GEMM `.mxq` subgraphs across all 4 LPDDR4X banks (`aries-open-driver@a1bfa28`, `fw 1.2.8`, batch 1, greedy, MTP off):

- Full 32-layer `skt/A.X-3.1-Light` (7.26B, `hidden_size = 4096`, `intermediate_size = 10880`, MHA 32/32, `vocab_size = 102400`) compiles in two build topologies:
  - Per-projection 1-core build: `225` resident subgraphs (`32 x 7 = 224` linear projections plus `1` `lm_head` graph) at `3,483.25 MiB` (W4A8 + W8 head, `--parallel-qkv`, `11.87` EN / `11.84` KO tokens/s, `2.61` to `2.74 ms` host per token) or `6,546.94 MiB` (W8A8, `6.56` EN / `6.54` KO tokens/s, `2.95` to `3.51 ms` host per token).
  - Vertically fused multi-core builds (`--fuse-qkv-mlp --oc-shards N` + `--mmap-imem`, AVX-512 host ops): `258` (2-core, `3,489.31 MiB`, `14.08` KO / `14.07` EN tokens/s), `516` (4-core, `3,497.31 MiB`, `14.70` KO / `14.69` EN tokens/s), or `1,032` (8-core, `3,521.31 MiB`, `14.51` KO / `14.46` EN tokens/s; W8A8 8-core `6,593.31 MiB`, `8.37` EN / `8.36` KO tokens/s) sharded subgraphs (`1.12` to `1.74 ms` host per token).
- Execution split: linear projections and `lm_head` (single graph in 1-core builds; sharded across cores in fused builds) run on ARIES via `aries-open-driver`; RMSNorm, RoPE, SwiGLU, and cached attention run on host.

## Path 3: vision-language models (VLM)

Two pure-Rust VLM pipelines use `ImemTracker` so vision encoder and text decoder `.mxq` graphs coexist in DDR without clobbering IMEM:

### Qwen2-VL (`vlm.rs`)

- Loads `*_vision_transformer.mxq` and `*_text_model.mxq` simultaneously.
- Applies CLIP RGB normalization (`mean = [0.48145466, 0.4578275, 0.40821073]`, `std = [0.26862954, 0.2613026, 0.2757771]`), runs the vision encoder on NPU (`0x8003` FP16 outputs), and splices visual embeddings into `<|image_pad|>` slots of `inputs_embeds` before MXQv8 prefill and decode.
- Live MLA100 result (`mobilint/Qwen2-VL-2B-Instruct`, `global8`, `fw 1.2.8`, `514ed02`, 64 vision tokens, `0x8003` FP16 + 10-core RMI): vision encode `99.81 ms`, text prefill `90.16 ms`, TTFT `189.97 ms`, decode `18.62` tokens/s.

### Qwen3-VL dynamic-resolution (`qwen3_vl.rs`)

- Supports `2B`, `4B` (single-bank), and `8B` (multi-bank) Qwen3-VL bundles.
- `smart_resize()` chooses aspect-ratio-preserving `(target_h, target_w)` multiples of `patch_size * merge_size` within `[min_pixels, max_pixels]`.
- Vision encoder (`*_vision-W4V8.mxq`): 3 inputs (folded image patches, bilinear `pos_embed`, 2-D `rotateTensor`) -> 4 outputs (`merger` visual embeddings + 3 DeepStack feature tensors).
- Text decoder (`*_text-W4V8.mxq`): 5 inputs (spliced `inputs_embeds`, 3 split DeepStack residual streams, interleaved 3-D M-RoPE `rotateTensor`) -> 1 logits output.
- Live MLA100 result (`mobilint/Qwen3-VL-2B-Instruct`, `global8`, `fw 1.2.8`, `514ed02`, 234 merged vision tokens + 3 DeepStack streams + 3-D M-RoPE -> 24 output tokens): vision encode `128.87 ms`, text prefill `204.57 ms`, TTFT `339.54 ms`, decode `21.74` tokens/s.

## Path 4: speech recognition (ASR)

`crates/aries-rt/src/asr.rs` implements a pure-Rust audio frontend and NPU ASR pipeline for `Qwen3-ASR` bundles:

- Reads RIFF/WAVE (`.wav`, PCM 16-bit signed or IEEE float 32-bit), downmixes to mono, linearly resamples to `16 kHz`, and computes log-mel spectrograms in Rust with zero external audio libraries.
- Runs the audio encoder `.mxq` on NPU (`0x8003` FP16 tensors, legacy `< 1.4` `@RMI` broadcast where needed), splices audio embeddings into the prompt, and decodes autoregressively via MXQv8.
- Live MLA100 results (`mobilint/Qwen3-ASR-1.7B`, `global8`, `fw 1.2.8`, `5f6424e`): EN (`1.97 s`, 2 chunks / 26 audio tokens) encoder `33.14 ms`, prefill `69.15 ms`, TTFT `69.16 ms`, decode `17.46` tokens/s; KO (`3.06 s`, 4 chunks / 40 audio tokens) encoder `62.48 ms`, prefill `92.71 ms`, TTFT `92.71 ms`, decode `17.45` tokens/s.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
