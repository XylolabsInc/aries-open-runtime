<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Core modes and memory transfers

## Core modes

The MLA100 has two clusters of four cores. A `.mxq` file declares the modes it was compiled for; `--mode` picks one of them.

| Mode | Cores per request | Requests at once | Use it for |
| --- | --- | --- | --- |
| `single` | 1 | up to 8 | Most requests per second with small and medium vision models |
| `multi` | 4, each with its own input | up to 2 batches of 4 | Batches of four |
| `global4` | 4, sharing one input | up to 2 | Two medium models side by side |
| `global8` | 8, sharing one input | 1 | Shortest time per request, large LLMs and VLMs |

`aries-rt bench` measures time per request and requests per second for your model.

The runtime locks the cores it needs through the driver ([core numbers](https://github.com/XylolabsInc/aries-open-driver/blob/main/docs/device-interface.md#core-numbers)).

- A model of up to 2 GiB is copied to several memory banks, so that parallel requests don't share one bank.
- A model of up to 1.5 GiB gets two sets of input and output buffers. The next input is uploaded while the previous request runs.

## Several models and processes on one card

Several models can share one `AriesRuntime`. It uploads a model's program again only if another model or process has used the cores since. Sharing a card between processes needs v0.3.1 or later in all of them: an older version writes its programs without locking the cores and can break another process's run.

If you use the Rust crates directly:

- Loading a model does not upload its program. After `MxqMemoryPlan::load`, call `ensure_imem_active` under a core lease before each run.
- Take the scheduler from `AriesRuntime::scheduler()`. One made with `CoreScheduler::new` does not notice other processes and can run a program that one of them has overwritten.

## Transfers

Large transfers are split into chunks of 64 MiB, or less if the driver's `max_dma_bytes` is smaller. If the driver has no memory for a chunk, the runtime retries twice with half the size.

| Variable | Effect |
| --- | --- |
| `ARIES_DMA_CHUNK_BYTES` | Chunk size, at least one page |
| `ARIES_NO_CHUNKED_POLL=1` | Don't split buffers over 64 KiB for polled transfers |

After a transfer error that may have left the card writing to host memory (`EIO`, `ENODEV` or a failed cleanup), the runtime stops working and keeps its buffers until the process ends. Restart the process. Timeouts and wrong arguments don't have this effect.

## Simulator and timings

- `aries-rt pack-llm --cpu-sim` and `aries-rt pack-onnx --cpu-sim` match the card bit for bit. A `CpuSim` you create yourself can differ in the last bit of a float, which can change all later logits of a pack with 8-bit activations.
- `prefill_npu_ms` and `npu_ms` are the time from submit to completion. They include the driver, but not the transfers.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
