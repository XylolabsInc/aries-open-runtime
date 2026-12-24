<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# LLMs, vision-language models and speech

| Command | Runs |
| --- | --- |
| `aries-rt pack-llm` | `.mxqpack` LLMs built with [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler) |
| `aries-rt llm` | Mobilint's `*-aries-rb` text bundles |
| `aries-rt vlm` | Mobilint's Qwen2-VL, Qwen2.5-VL and Qwen3-VL bundles |
| `aries-rt asr` | Mobilint's Qwen3-ASR bundles |
| `aries-rt smolvla` | The robot policy SmolVLA |

Load only packs you trust. A pack is code: its instructions can address any memory on the card.

## Mobilint's text bundles (`llm`)

`--model` is the folder of a Hugging Face bundle with `decoder.mxq`, `model.safetensors` (the host embeddings), `tokenizer.json`, `config.json`, `generation_config.json` and `HF_RUNTIME_MANIFEST.json`. The KV cache is in card memory and is cleared before each sequence. Models over 4 GiB, such as Llama-3.1-8B-Instruct, are spread over two memory banks.

| Option | Effect |
| --- | --- |
| `--prompt-ids FILE` | Read token IDs instead of `--prompt`: integers separated by spaces or commas, or JSON with an `"ids"` array. Text only |
| `--ignore-eos` | Generate up to `--max-new` tokens, for timing. Also for `vlm` |
| `--eval-logits-out OUT` | With `--prompt-ids`: score instead of generating. Writes the logits of each step as little-endian f32 rows `[T, vocab]`; an existing file is not overwritten |

## Compiled LLMs (`pack-llm`)

`pack-llm` runs Llama, Qwen3, Qwen3.5 and Gemma 4 (E2B, E4B, 12B) packs, and the models in the sections below. The NPU runs the linear projections and `lm_head`. The host runs norms, RoPE, activations, attention and the recurrent layers.

[fast-runtime-and-multimodal.md](fast-runtime-and-multimodal.md) describes prefill, completion polling and `--kv-compact`.

No part of a pack may take more than 56 MiB of one memory bank. A pack with a larger `lm_head` is refused before the card opens, other parts when they load. The runtime knows nine published 4-core packs with a larger `lm_head` by their hash and accepts them. A patched version of such a pack needs the `aries-open-runtime` version its model card names. For a pack you trust, `ARIES_ALLOW_LEGACY_BANK_SPAN=1` raises the limit to 512 MiB.

Speed of `skt/A.X-3.1-Light` (7.26B) on an MLA100, one request, greedy, firmware 1.2.8, a driver from before v0.1.0:

| Weights | Cores | Card memory (MiB) | Tokens/s |
| --- | ---: | ---: | ---: |
| W4, W8 `lm_head` | 1 | 3,483 | 11.9 |
| W4, W8 `lm_head` | 2 | 3,489 | 14.1 |
| W4, W8 `lm_head` | 4 | 3,497 | 14.7 |
| W4, W8 `lm_head` | 8 | 3,521 | 14.5 |
| W8 | 1 | 6,547 | 6.6 |
| W8 | 8 | 6,593 | 8.4 |

### Muse-Glimmer-1.5-30B

`pack-llm` runs text bundles of `meta-models/Muse-Glimmer-1.5-30B`. No released `aries-open-compiler` builds them yet. Pictures are not supported.

`--chat` writes the model's own system message, which contains today's date. `--chat-date YYYY-MM-DD` pins the date, and `--chat-date ""` leaves it out.

### MiniCPM5-15B-A2.5B (mixture of experts)

`pack-llm` runs bundles of `openbmb/MiniCPM5-15B-A2.5B`. No released `aries-open-compiler` builds them yet.

```sh
aries-rt pack-llm minicpm5.mxqpack --chat --prompt "Name three rivers in Korea." --max-tokens 256
```

| The pack with 6-bit experts and 8-bit weights elsewhere | Size |
| --- | --- |
| Pack file | 11.9 GB |
| Card memory | 10,919 MiB, all four banks |
| Host KV cache | 56 KiB per token of context, 112 MiB at the default `--max-seq-len 2048` |
| Host embedding table | 255 MiB |

All 160 experts of a layer stay in card memory. The host picks the 16 that a token uses and adds up their outputs.

- Prompts go through one token at a time, so long prompts are slow. `--prefill-slots` and the prefill overlap options have no effect.
- `--dispatch-trace` records only the parts that run for every token. `--dispatch-stats` counts the experts as well.
- Packs with 4-bit experts or a separate `att_gate` projection have run only as small test models without a card.

### Nemotron-Labs-Cascade-3-30B-A3B (Mamba-2 and mixture of experts)

`pack-llm` runs the [`.mxqpack` bundle](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-Mobilint-ARIES) of `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`. No released `aries-open-compiler` builds it yet.

```sh
aries-rt pack-llm cascade3_30b_w4moe_w8a16o16_global8.mxqpack --chat --prompt "Name three rivers in Korea." --max-tokens 1024
```

The model thinks before it answers. `--thought-stub true` makes it answer directly.

| Where | Size |
| --- | --- |
| Pack file | 17.47 GB |
| Card memory | 16,035 MiB of the 16 GiB, so no second model fits beside it |
| Host KV cache | 12 KiB per token of context, 24 MiB at the default `--max-seq-len 2048` |
| Host Mamba-2 state | 48 MiB |
| Host embedding table | 336 MiB |

Prompts go through one token at a time, as with MiniCPM5. `ARIES_NEMOTRON_PHASE_TIMING=1` adds the time per phase to the `--json` output.

### Checking single projections on the card (`pack-probe`)

`aries-rt pack-probe PACK --names <projection,...> --rows <M>` loads only the named projections, runs each once and compares the output with the CPU simulator bit for bit. It stops at the first difference.

| Option | Effect |
| --- | --- |
| `--write-placement FILE` | Record where `pack-llm` puts every projection, on a mock device |
| `--placement FILE` | Load the projections at these addresses |
| `--m1-stages` | With `--rows 1`: check the decode path of `pack-llm` step by step. Global8 only |
| `--write-reference`, `--reference-dir DIR` | Store the CPU outputs once and read them on later runs |

`seq` is the default mode. `split` waits separately for the result. `split_dma` and `split_dma_read` also copy to or from another memory region while the card works.

### Keeping a chosen number of cores busy (`pack-cores`)

`aries-rt pack-cores PACK --steps FILE` runs one projection's programs over and over on the cores you choose, for example to read the card's power at 1, 2, 4 and 8 running cores. The projection (`--name`, default `lm_head`) must have one single-core program for each of the eight local cores. The step file has one step per line, `label|programs|seconds`, and an empty program list means idle with the pack loaded. A step lasts more than 0 and at most 600 seconds; empty lines and lines that start with `#` are skipped:

```text
idle||14
one|0|36
two|0,1|36
idle||14
```

Programs 0 to 7 run on cores 1, 6, 2, 7, 3, 8, 4 and 9 ([core numbers](https://github.com/XylolabsInc/aries-open-driver/blob/main/docs/device-interface.md#core-numbers)).

Each step prints one JSON line with its cores, start and end time (`CLOCK_MONOTONIC`), number of calls and program bytes per call. The outputs are compared with the CPU simulator three times per step. A wrong output or a timeout ends the run. `--mock` runs the same steps without a card.

### Running single projections from your own program (`pack-linears`)

Some models keep their control flow outside the runtime, for example a robot policy with its own denoising loop. For these, a `.mxqpack` can hold independent linear projections listed in `linears_manifest.json`. `aries-rt pack-linears` loads all of them once, and your program sends rows to a projection by name.

```sh
aries-rt pack-linears PACK --cpu-sim --list      # names and shapes as JSON, no card needed
aries-rt pack-linears PACK --serve               # answer requests on stdin and stdout
aries-rt pack-linears PACK --name NAME --input rows.f32 --output out.f32
```

The card is used unless you pass `--mock` or `--cpu-sim`. The simulator returns the same values as the card. A damaged pack, or one with a projection over 56 MiB in one memory bank, is refused before the card opens.

With `--serve`, every integer is a little-endian `u32` and every value a little-endian `f32`:

| Message | Bytes |
| --- | --- |
| Request | `LNRQ`, name length, name, rows, K, then rows x K values |
| Reply | `LNRS`, rows, N, then rows x N values |
| Error reply | `LNER`, length, UTF-8 text |
| List request | `LNRQ`, then `0` |
| List reply | `LNLS`, length, JSON |

Send one request, flush, and read its reply before the next. The list gives each projection's K, N and `prefill_rows`, the number of rows one dispatch holds (0 for one). More rows are split over several dispatches. If the pack has a bias for the projection, it is already added.

An unknown name or a wrong K gets an error reply, and serving goes on. A bad tag, a name over 4,096 bytes, an impossible size or a stream that ends inside a request stops the process with exit code 1. After a dispatch times out, every later request to a projection gets an error reply, while the list is still answered; stop the process and check the card.

### Running a robot policy (`smolvla`)

`aries-rt smolvla` runs [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base): one to three camera frames, a task in plain text and the joint positions in, the next 50 actions out.

```sh
aries-rt smolvla PACK --host smolvla_host.safetensors --tokenizer tokenizer.json --stats meta/stats.json \
  --task "Pick up the cube and place it in the box." \
  --image top.png --image wrist.png --state 3.1,176.2,168.4,71.0,82.5,0.4 --out actions.json
```

- The card runs all linear layers. Attention, norms, activations and the flow-matching steps run on the host's CPU.
- `--stats` is `meta/stats.json` of the LeRobot dataset recorded on your robot. It sets the units of the joint positions and the actions.
- Frames are PNG, JPEG, PPM or BMP, in the order of the policy's cameras. A task can be up to 48 tokens long, the newline that LeRobot adds included.
- `--requests FILE` runs many observations with one load. Each line is a JSON object with `task`, `images` (a list of files), `state` and, if you like, `id` and `noise`. `noise` names a file with a fixed start for the denoising: 50 x 32 raw little-endian f32.
- The result is one JSON line per request with `id` and `actions`, 50 rows in the units of `--stats`. Without `--out` it goes to stdout. Times and warnings go to stderr.
- `--cpu-sim` runs without a card, about a minute per observation.
- `--record FILE` keeps every call of a linear layer with its result, about 1.7 GB per observation with two cameras. `--cpu-sim --replay FILE` computes the same calls on the simulator and compares them bit for bit.
- Each observation prints its time by stage, and how much of it went into the linear layers and the host math. `ARIES_HOST_THREADS` sets the number of host threads (default: 8 or the number of CPUs, whichever is smaller).

`scripts/smolvla_host_file.py` writes the host file from the checkpoint's `model.safetensors`.

#### What stops a run

A damaged or wrong input must not turn into a movement. The program exits with a code other than 0 and gives no actions, not even those of requests that were already done, when:

- a file does not match `SHA256SUMS` in the folder of the pack. The pack, the host file and the tokenizer must be listed there; `stats.json` may be listed too; if it is not, a note asks you to make sure that it belongs to your robot. The listed files must be in that folder or below it. A manifest with a bad line is an error. Without a manifest the program prints a warning and goes on.
- a request has a missing or damaged image, fewer than one or more than three images, a frame wider or higher than 4096 pixels, the wrong number of joint positions, a value that is NaN or infinite, or a task over 48 tokens. This covers every request, before the weights are read.
- `stats.json` has a value that is not finite or a standard deviation that is not over 0.
- the pack does not have the projections of SmolVLA, or a host tensor has values that are not finite or larger than 1000 in size.
- NaN or infinity turns up in the input of a linear layer or in the actions.

All but the last are found before the device opens. To write the manifest for files you made yourself, run `sha256sum *.mxqpack *.safetensors tokenizer.json > SHA256SUMS` in their folder.

**Check the exit code, not only the file.** The files named by `--out` and `--record` are removed when a run starts and appear again when all its requests are done. So a run that stops early has already cleared the earlier results, and none of its requests has a new one: run all of them again. If you want to keep finished requests, start the program once for each group, with an `--out` file of its own. A usage error, such as an unknown option, a folder that does not exist or a result file that is also an input, ends the program before that and leaves old files in place. The same goes for a `--requests` line that cannot be read and may name the result file.

While a run is going, its results are in files that end in `.partial`; a run that is killed can leave them behind. Devices and streams such as `/dev/stdout` are written to and never removed.

## Vision-language models (`vlm`)

```sh
aries-rt vlm --model Qwen3-VL-2B-Instruct --image photo.ppm
```

The kind of model is read from `config.json`. The vision encoder and the text decoder share the card.

Qwen2-VL, Qwen2.5-VL and Qwen3-VL (2B, 4B and 8B) are supported. Qwen3-VL scales the picture to a size between the bundle's `min_pixels` and `max_pixels`. Encoders compiled as `.mxqpack` files are [sidecars](fast-runtime-and-multimodal.md#generalized-multimodal-sidecars---vision-pack---audio-pack).

## Speech recognition (`asr`)

```sh
aries-rt asr --model Qwen3-ASR-1.7B --audio speech.wav
```

It reads WAV files (16-bit PCM or 32-bit float), mixes them to mono and resamples them to 16 kHz.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
