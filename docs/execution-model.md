<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Execution model, core modes, and `ImemTracker`

Core scheduling, replica arenas, multi-model IMEM sharing, bounded DMA staging, and legacy compiler compatibility in `aries-open-runtime` (`crates/aries-rt/src/{engine,memory,scheduler}.rs`, `crates/aries-ioctl/src/{linux,transfer}.rs`).

## Cluster topology and core sequence indices

ARIES (MLA100) has 2 clusters, each with 4 local compute cores (`hw_id = 0..3`) and 1 global coordinator (`hw_id = 8`), for 10 core slots:

| Flat `seq` | Cluster | Core role | `@CRE` `(core_id, cluster_id)` | BAR4 IMEM address | BAR4 RMI SRAM address |
| ---: | ---: | --- | --- | --- | --- |
| `0` | `0` | Global coordinator | `(-2, 1)` | `0x1_0880_0000` | `0x1_08C0_0000` |
| `1..4` | `0` | Local cores `0..3` | `(1..4, 1)` | `0x1_0080_0000 + core*0x0100_0000` | `0x1_00C0_0000 + core*0x0100_0000` |
| `5` | `1` | Global coordinator | `(-2, 2)` | `0x1_1880_0000` | `0x1_18C0_0000` |
| `6..9` | `1` | Local cores `0..3` | `(1..4, 2)` | `0x1_1080_0000 + core*0x0100_0000` | `0x1_10C0_0000 + core*0x0100_0000` |

## Core modes (`single`, `multi`, `global4`, `global8`)

`.mxq` bundles declare supported modes in `@CRE` via the low nibble of `mode_mask` (`0 = Single`, `1 = Multi`, `3 = Global4`, `4 = Global8`; bits `0x20/0x40/0x80/0x100` select local cores `0..3`):

| Mode | Driver lock (`ARIES_IOC_LOCK_CORES`) | Trigger core(s) | Concurrency | Primary use |
| --- | --- | --- | --- | --- |
| `single` | `ARIES_LOCK_CORE_SINGLE` (1 local core from `{1..4, 6..9}`) | 1 local core | Up to 8 replicas (auto-replicated when DDR `<= 2 GiB`) | Highest aggregate throughput for small/medium vision CNNs |
| `multi` | `ARIES_LOCK_CORE_CLUSTER` (1 cluster: `{0..4}` or `{5..9}`) | Cluster global core (`0` or `5`) | Up to 2 cluster replicas | Batch-4 cluster mode (4 independent inputs per cluster; 1-input 4-core split is `global4`) |
| `global4` | `ARIES_LOCK_CORE_CLUSTER` (1 cluster: `{0..4}` or `{5..9}`) | Cluster global core (`0` or `5`) | Up to 2 cluster replicas | Low single-request latency splitting one input across 4 local cores |
| `global8` | `ARIES_LOCK_CORE_ALL` (all 10 cores `{0..9}`) | Both global cores (`0` and `5`) | 1 at a time (2-arena ping-pong when DDR `<= 1.5 GiB`) | Lowest single-request latency; required for large LLMs/VLMs |

### Latency vs throughput tradeoffs

On MLA100 (`fw 1.2.8`, 224x224 INT8 ImageNet models, `aries-open-runtime@5f6424e` / `514ed02` / `215992d`, `aries-rt bench` aggregate calls/s at 1 image per call vs 1-in-flight C ABI latency):

- `MobileNet_V2.tv2_in1k`: `single` hits `9,834.1` FPS across 8 cores (`0.63 ms` 1-in-flight); `global8` cuts latency to `0.40 ms` at `2,832.2` FPS.
- `ResNet50.tv1_in1k`: `single` hits `1,976.2` FPS (`1.61 ms`); `global8` cuts latency to `1.19 ms` at `862.0` FPS.
- `Qwen2.5-0.5B-Instruct`: `global8` hits `137.84` tokens/s decode (`10.72 ms` TTFT), `global4` hits `130.02` tokens/s (`8.25 ms` TTFT), and `single` hits `119.63` tokens/s (`11.77 ms` TTFT, `489.1 MiB` DDR vs `1,628.0 MiB` in `global8`).

Use `single` with multiple workers for independent vision streams, `global4` for two concurrent medium models on separate clusters, and `global8` for lowest latency or large transformers.

## Multi-replica arenas, ping-pong, and pre-pinned buffers

- Replica striping: when one replica fits under `MAX_REPLICATED_DDR_BYTES` (`2 GiB`), `aries-rt` replicates static weights and I/O arenas across free DDR banks to avoid bank contention.
- Ping-pong overlap: under `MAX_PINGPONG_DDR_BYTES` (`1,536 MiB` / `1.5 GiB`), `PingPongPool` alternates two DDR I/O arenas per unit so the next input quantizes and uploads while the previous inference finishes.
- Pre-pinned polled DMA pools: `PinnedHostBuffer` 4 KiB-aligns and pins once via `ARIES_IOC_DMA_ALLOC` (up to `MAX_PINNED_POOL_BYTES = 64 MiB`, `MAX_PINNED_POOL_SLOTS = 24` slots/tensor). Mid-sized buffers over `poll_dma_threshold` (`64 KiB`, e.g., `172 KiB` ImageNet inputs or `512 KiB` `lm_head` outputs) register up to `16` page-aligned sub-chunks (`<= 1 MiB` at `64 KiB`) for zero-IRQ polled DMA (`ARIES_NO_CHUNKED_POLL=1` disables).

## `ImemTracker`: lock-free multi-model IMEM sharing

Each of the 10 cores boots its `0xFF14` loader from its own IMEM window (`0x1_0080_0000..0x1_1880_0000`). When multiple `LoadedModel` instances share one `AriesRuntime` (VLM vision + text, ASR encoder + decoder, MXQv8 `@IVG` variants), `ImemTracker` keeps `[AtomicU64; 10]` tagged with `((model_uid & 0xFFFF_FFFF) << 32) | sub_id`. Because `CoreLease` (`ARIES_IOC_LOCK_CORES`) already serializes core ownership, `is_resident` (`Acquire`) and `record_upload` (`Release`) prevent clobbering without mutexes and skip redundant IMEM uploads when `!always_reload`.

## Legacy compiler quirks

1. Self-overwriting `0xFF14` IMEM bootstrap (`> 128 B`, e.g., `320 B`): modern `128 B` bootstraps keep a re-entry trampoline. Older outputs overwrite `0x0880_0000` without restoring re-entry on `HALT`, so `PinnedImemBlob` sets `always_reload = bytes.len() > 128` to reload IMEM before every dispatch.
2. Pre-`1.4` `@RMI` broadcast: graphs with `compiler_major == 1 && compiler_minor < 4` skip Global Core -> local BAR4 RMI broadcast. `compute_static_rmi_writes()` writes RMI entries directly to all cluster local RMI SRAMs (`0x1_00C0_0000..0x1_03C0_0000`, `0x1_10C0_0000..0x1_13C0_0000`) and global cores.

## Bounded chunked DMA transport (64 MiB cap)

`aries-open-driver` caps single DMA transfers at `256 MiB` by default (`1 GiB` hard cap) plus per-FD (`1 GiB`), global (`max(RAM / 4, 256 MiB)`), and `RLIMIT_MEMLOCK` limits:

- All static, instruction, IMEM, and tensor transfers route through a chunking layer capped at `DEFAULT_CHUNK_BYTES = 64 MiB` (`ARIES_DMA_CHUNK_BYTES` overrides, `>= PAGE_SIZE`).
- On open, the runtime reads `FAST_INFO.max_dma_bytes` (falling back to `/sys/module/aries_open/parameters/max_dma_bytes`, then `256 MiB`), clamps to `min(chunk_bytes, max_dma_bytes)`, and rounds down to whole system pages.
- Each transfer allocates `min(chunk, transfer_length)` of page-aligned staging memory, reuses one pin across equal chunks, and registers short final tails at exact length. On `ENOMEM` or `EAGAIN`, it retries up to twice while halving the chunk down to `PAGE_SIZE`.

## Host simulation and timing details

- Post-MAC O8 and O16 requantization in `CpuSim` rounds exact halves toward `+infinity` (`[-1, -3, 1, 3] / 2 -> [0, -1, 1, 2]`), matching live MLA100 silicon and `AriesVm`.
- `CpuSim` dequantizes A8/O8 outputs as `(q * out_scale) * inv_ratio`, which can differ by one ULP from the device path's `q * (out_scale * inv_ratio)`. `pack-probe` computes its references in the device order.
- `prefill_npu_ms` and per-token `npu_ms` measure blocking `submit_batch` + `WAIT_DONE` wall latency (including driver and scheduling overhead, excluding BAR4 staging and DMA transfers), not isolated NPU clock cycles.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
