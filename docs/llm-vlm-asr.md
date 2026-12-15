# LLM, VLM, and ASR Execution Paths

End-to-end generative text, vision-language, and speech recognition pipelines in `aries-open-runtime`.

Repository branch context: `main` (`a404205`) includes core single-bank MXQv8 LLM execution, `aries-ext`, and `aries-ffi`. Multi-bank 7B-8B LLM allocation, `ImemTracker`, 64 MiB bounded DMA staging, `Qwen2-VL`, `Qwen3-VL`, `Qwen3-ASR`, legacy `320 B` IMEM reload, `0x8003` FP16 I/O, and legacy `< 1.4` `@RMI` broadcast live on active branches `mr/rt-llm-vlm-asr` (`a02fa81`) and `feat/rt-q2vl-q3asr-fix` (`4f3a23d`) pending merge to `main` (`source: this repository's git history`).

## Path 1: Public `mobilint/*-aries-rb` MXQv8 LLM Bundles

Public Hugging Face bundles (`Qwen2.5-0.5B-Instruct`, `Qwen3-0.6B`, `Llama-3.2-1B-Instruct`, `Qwen3-1.7B`, `Llama-3.1-8B-Instruct`) ship a single `decoder.mxq` (MXQv8) containing all compiled transformer layers and the final LM head, paired with host-side embeddings (`model.safetensors`, FP32/FP16/BF16 rows `[vocab, H]`), `tokenizer.json`, `config.json`, `generation_config.json`, and `HF_RUNTIME_MANIFEST.json` (`source: public HF mobilint/*-aries-rb bundles; crates/aries-rt/src/{llm,safetensors,tokenizer}.rs`).

### MXQv8 Prefill / Decode Split (`@IVG`)

Rather than duplicating weights across separate prefill and decode files, MXQv8 stores one shared weight arena (`@BIN`) and multiple instruction variants (`@INB`) dispatched by an ordered predicate table (`@IVG`) keyed by core mode (`0x80 = Single`, `0x83 = Global4`, `0x84 = Global8`) (`source: public HF decoder.mxq inspection; crates/aries-mxq/src/parser.rs, crates/aries-rt/src/llm.rs`):

- Every step evaluates `S` (number of new input token rows in this chunk, predicate type `3`, axis `0x2001`) and `P` (cached prefix length consumed before this step, predicate type `8`, axis `2`, op `5` = `<=`). First matching entry wins.
- Standard 8-entry dispatch schedule (`variant_id` `0..7`; unnamed variant `8` is staged in DDR but not dispatched without a table entry):
  - `id 0` (`decode`): `S <= 1` (single-token decode or a 1-row final prefill chunk).
  - `id 1..3` (`prefill_128_cache_le_{4096,8192,12288}`): `S <= 128` with upper bounds on `P` (`3968`, `8064`, `12160`).
  - `id 4` (`prefill_128`): `S <= 128` above the 12,160-token cache boundary.
  - `id 5..7` (`prefill_cache_le_{4096,8192,12288}`): larger chunks (up to `256` or `512` rows per model config) bounded by model-specific `P` limits (`3584/7680/11776` on `Qwen3-0.6B`; `3072/7168/11264` on `Qwen2.5-0.5B`, `Llama-3.2-1B`, `Qwen3-1.7B`). When `P` crosses the largest threshold, the scheduler automatically shortens chunks to `128` rows.
- Before submitting each step, the runtime activates the selected variant's `0xFF14` IMEM bootstrap (skipped if already resident in `ImemTracker`) and writes the BAR4 `@RMI` dynamic registers (`in_delta`, `out_delta`, `seq_len`, `cache_end = P + S`) at `0x1_08C0_0000` (Cluster 0) and `0x1_18C0_0000` (Cluster 1).

### `@CAD` KV Cache and Multi-Bank 7B-8B Models

- `@CAD` descriptors specify two on-card DDR buffers per transformer layer (K and V), each sized `max_seq_len * num_key_value_heads * head_dim` bytes (1 byte per element for 16,384-token INT8 KV caches; e.g., `96 MiB` total on `Qwen2.5-0.5B`, `256 MiB` on `Llama-3.2-1B`, `896 MiB` on `Qwen3-0.6B` and `Qwen3-1.7B`).
- Because compiled instructions reference `@CAD` regions relative to the model's DDR base, KV cache spans are allocated inside the model's DDR plan, translated by the relocation delta, and zero-cleared over DMA before each fresh sequence (guaranteeing deterministic KV replay across repeated runs).
- Models exceeding one `4 GiB` DDR bank (`Llama-3.1-8B-Instruct` requires `7,550.8 MiB` resident DDR in `global8`) allocate separate bank spans across Banks 0 and 1 and patch `MOVI`/`DMA_LOAD`/`DMA_STORE` instructions via `AddressMap::PerBank` (`source: aries-open-runtime commit f5b1f84; XylolabsInc/npu-benchmarks data/mobilint-mla100.csv`).

### Measured Pure-Rust MXQv8 LLM Performance (`fw 1.2.8`)

Batch-1 greedy generation on MLA100 (`aries-open-driver@a1bfa28`, `fw 1.2.8`, IOMMU `DMA`, zero vendor user-space libraries; host handles tokenization and embedding lookup) (`source: XylolabsInc/npu-benchmarks docs/mobilint-mla100.md, data/mobilint-mla100.csv`):

| Model | Mode | Resident DDR (MiB) | Prefill (ms) | TTFT (ms) | Decode (tokens/s) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `global8` | 1,628.0 | 10.34 | 10.43 | 136.77 | 5 in / 24 out EN (`136.99` tokens/s KO); deterministic KV replay |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `global4` | 1,675.9 | 8.16 | 8.25 | 130.02 | 2 in / 3 out EN |
| `mobilint/Qwen2.5-0.5B-Instruct-aries-rb` | `single` | 489.1 | 11.68 | 11.77 | 119.63 | 2 in / 2 out EN |
| `mobilint/Qwen3-0.6B-aries-rb` | `global8` | 2,720.4 | 18.64 | 18.74 | 70.21 | 5 in / 24 out EN |
| `mobilint/Llama-3.2-1B-Instruct-aries-rb` | `global8` | 3,420.4 | 17.70 | 17.79 | 71.44 | 6 in / 24 out EN |
| `mobilint/Qwen3-1.7B-aries-rb` | `global8` | 3,516.7 | 26.79 | 26.90 | 47.38 | 5 in / 24 out EN |
| `mobilint/Llama-3.1-8B-Instruct-aries-rb` | `global8` | 7,550.8 | 87.24 | 87.34 | 13.94 | 6 in / 24 out EN; spans DDR Banks 0 and 1 |

## Path 2: Clean-Room `mxcc` `.mxqpack` LLMs (`skt/A.X-3.1-Light`)

`aries-open-compiler` (`mxcc compile-llm`) compiles Hugging Face `LlamaForCausalLM` weights directly from `.safetensors` into a `.mxqpack` (`MXQP` v1) bundle of per-projection native ARIES GEMM `.mxq` subgraphs (`source: aries-open-compiler feat/compile-llm-ax31; XylolabsInc/npu-benchmarks data/mobilint-mla100.csv`):

- Full 32-layer `skt/A.X-3.1-Light` (7.26B, `hidden_size = 4096`, `intermediate_size = 10880`, MHA 32/32, `vocab_size = 102400`) compiles into 225 resident subgraphs (`32 x 7` projections + LM-head shards) distributed across all 4 LPDDR4X banks (`3,482.94 MiB` W4A8 + W8 LM head; `6,546.94 MiB` W8A8).
- Execution split: all linear projections and LM-head shards execute on the ARIES NPU via `aries-open-driver`, while RMSNorm, RoPE, SwiGLU, and cached attention execute on the host (`~2.9..3.6 ms` host overhead per token; `9.01` tokens/s EN / `8.80` tokens/s KO in W4A8 + W8 head, `6.56` tokens/s EN / `6.54` tokens/s KO in W8A8).

## Path 3: Vision-Language Models (VLM)

`aries-open-runtime` implements two pure-Rust VLM pipelines on top of `ImemTracker` so vision encoder and text decoder `.mxq` graphs coexist in NPU DDR without clobbering core IMEM (`source: aries-open-runtime crates/aries-rt/src/{vlm,qwen3_vl}.rs`):

### Qwen2-VL (`vlm.rs`)

- Loads `*_vision_transformer.mxq` and `*_text_model.mxq` simultaneously.
- Preprocesses RGB input with CLIP normalization (`mean = [0.48145466, 0.4578275, 0.40821073]`, `std = [0.26862954, 0.2613026, 0.2757771]`), runs the vision encoder on the NPU (handling `0x8003` FP16 outputs), and splices visual embeddings into `<|image_pad|>` positions inside the text decoder's `inputs_embeds` before MXQv8 prefill and decode.

### Qwen3-VL Dynamic-Resolution (`qwen3_vl.rs`)

- Supports `2B`, `4B` (single-bank), and `8B` (multi-bank) Qwen3-VL bundles.
- Applies `smart_resize()` to aspect-ratio-preserving `(target_h, target_w)` multiples of `patch_size * merge_size` within `[min_pixels, max_pixels]`.
- Vision encoder (`*_vision-W4V8.mxq`): 3 inputs (folded image patches, bilinearly interpolated `pos_embed`, 2-D `rotateTensor`) -> 4 outputs (`merger` visual embeddings plus 3 intermediate DeepStack feature tensors).
- Text decoder (`*_text-W4V8.mxq`): 5 inputs (spliced `inputs_embeds`, 3 split DeepStack residual streams, interleaved 3-D M-RoPE `rotateTensor`) -> 1 logits output.
- Live MLA100 result (`mobilint/Qwen3-VL-2B-Instruct`, `global8`, `fw 1.2.8`, 234 merged vision tokens + 3 DeepStack streams + 3-D M-RoPE -> 24 output tokens): vision encode `132.87 ms`, text prefill `216.22 ms`, TTFT `354.68 ms`, decode `21.68` tokens/s (`source: XylolabsInc/npu-benchmarks data/mobilint-mla100.csv`).

## Path 4: Speech Recognition (ASR)

`crates/aries-rt/src/asr.rs` (on `mr/rt-llm-vlm-asr` and `feat/rt-q2vl-q3asr-fix`) implements a pure-Rust audio frontend and NPU ASR pipeline for `Qwen3-ASR` bundles (`source: aries-open-runtime crates/aries-rt/src/asr.rs`):

- Loads standard RIFF/WAVE (`.wav`, PCM 16-bit signed or IEEE float 32-bit), downmixes to mono, linearly resamples to `16 kHz`, and computes log-mel spectrograms in Rust without external audio libraries.
- Executes the compiled audio encoder `.mxq` on the NPU (converting `0x8003` FP16 feature tensors and broadcasting legacy `< 1.4` `@RMI` tables where required), splices audio embeddings into the text decoder prompt, and runs autoregressive transcription through the MXQv8 decoder.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
