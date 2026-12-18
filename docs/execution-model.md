# Execution model, core modes, and `ImemTracker`

Core scheduling, replica arenas, multi-model IMEM sharing, bounded DMA staging, and legacy compiler compatibility in `aries-open-runtime` (`crates/aries-rt/src/{engine,memory,scheduler}.rs`, `crates/aries-ioctl/src/{linux,transfer}.rs`).

## Cluster topology and core sequence indices

An ARIES (MLA100) device has 2 clusters, each with 4 local compute cores (`hw_id = 0..3`) and 1 global coordinator (`hw_id = 8`), for 10 slots:

| Flat `seq` | Cluster | Core role | `@CRE` `(core_id, cluster_id)` | BAR4 IMEM address | BAR4 RMI SRAM address |
| ---: | ---: | --- | --- | --- | --- |
| `0` | `0` | Global coordinator | `(-2, 1)` | `0x1_0880_0000` | `0x1_08C0_0000` |
| `1..4` | `0` | Local cores `0..3` | `(1..4, 1)` | `0x1_0080_0000 + core*0x0100_0000` | `0x1_00C0_0000 + core*0x0100_0000` |
| `5` | `1` | Global coordinator | `(-2, 2)` | `0x1_1880_0000` | `0x1_18C0_0000` |
| `6..9` | `1` | Local cores `0..3` | `(1..4, 2)` | `0x1_1080_0000 + core*0x0100_0000` | `0x1_10C0_0000 + core*0x0100_0000` |

## Core modes (`single`, `multi`, `global4`, `global8`)

`.mxq` bundles declare supported modes in `@CRE` using the low nibble of `mode_mask` (`0 = Single`, `1 = Multi`, `3 = Global4`, `4 = Global8`; bits `0x20/0x40/0x80/0x100` select local cores `0..3`):

| Mode | Driver lock (`ARIES_IOC_LOCK_CORES`) | Dispatched trigger core(s) | Typical concurrency | Primary strength |
| --- | --- | --- | --- | --- |
| `single` | `ARIES_LOCK_CORE_SINGLE` (1 local core from `{1..4, 6..9}`) | 1 local core | Up to 8 independent replicas across both clusters (auto-replicated when DDR `<= 2 GiB`) | Highest aggregate throughput for small/medium vision CNNs |
| `multi` | `ARIES_LOCK_CORE_CLUSTER` (1 cluster: `{0..4}` or `{5..9}`) | Cluster global core (`0` or `5`) | Up to 2 independent cluster replicas | Batch-4 cluster mode (4 independent inputs per cluster coordinated by the global core; one-input 4-core split is `global4`) |
| `global4` | `ARIES_LOCK_CORE_CLUSTER` (1 cluster: `{0..4}` or `{5..9}`) | Cluster global core (`0` or `5`) | Up to 2 independent cluster replicas | Low single-request latency with one input split across 4 local cores |
| `global8` | `ARIES_LOCK_CORE_ALL` (all 10 cores `{0..9}`) | Both global cores (`0` and `5`) | 1 at a time (2-arena ping-pong overlap when DDR `<= 1.5 GiB`) | Lowest single-request latency; required for large LLMs/VLMs |

### Latency vs throughput tradeoffs

Measured on MLA100 (`fw 1.2.8`, 224x224 INT8 ImageNet models, `aries-open-runtime@5f6424e` / `514ed02` / `215992d`, `aries-rt bench` aggregate calls/s at 1 image per call vs 1-in-flight C ABI latency):

- `MobileNet_V2.tv2_in1k`: `single` hits `9,834.1` FPS across 8 cores (`0.63 ms` 1-in-flight); `global8` drops 1-in-flight latency to `0.40 ms` at `2,832.2` FPS.
- `ResNet50.tv1_in1k`: `single` hits `1,976.2` FPS (`1.61 ms`); `global8` drops latency to `1.19 ms` at `862.0` FPS.
- `Qwen2.5-0.5B-Instruct`: `global8` hits `137.84` tokens/s decode (`10.72 ms` TTFT), `global4` hits `130.02` tokens/s (`8.25 ms` TTFT), and `single` hits `119.63` tokens/s (`11.77 ms` TTFT, `489.1 MiB` DDR vs `1,628.0 MiB` in `global8`).

Pick `single` with multiple workers for independent vision streams, `global4` for two concurrent medium models on separate clusters, and `global8` for lowest single-stream latency or large transformers.

## Multi-replica arenas, ping-pong, and pre-pinned buffers

- Replica striping: when one replica fits under `MAX_REPLICATED_DDR_BYTES` (`2 GiB`), `aries-rt` replicates static weights and I/O arenas across free DDR banks so concurrent workers avoid bank contention.
- Multi-unit ping-pong: under `MAX_PINGPONG_DDR_BYTES` (`1,536 MiB` / `1.5 GiB`), `PingPongPool` alternates two DDR I/O arenas per execution unit so the next input quantizes and DMA-uploads while the previous inference finishes.
- Pre-pinned polled DMA pools: `PinnedHostBuffer` 4 KiB-aligns and pins once via `ARIES_IOC_DMA_ALLOC` (up to `MAX_PINNED_POOL_BYTES = 64 MiB`, `MAX_PINNED_POOL_SLOTS = 24` slots/tensor). Mid-sized buffers exceeding `poll_dma_threshold` (`64 KiB` threshold, e.g., `172 KiB` ImageNet inputs or `512 KiB` `lm_head` outputs) register up to `16` page-aligned `<= poll_dma_threshold` sub-chunks (`<= 1 MiB` at `64 KiB` threshold) for zero-IRQ polled DMA (disable via `ARIES_NO_CHUNKED_POLL=1`).

## `ImemTracker`: lock-free multi-model IMEM sharing

Each of the 10 ARIES cores runs its `0xFF14` bootstrap from its own IMEM window (`0x1_0080_0000` .. `0x1_1880_0000`, 10 separate per-core windows). When multiple `LoadedModel` instances share one `AriesRuntime` (e.g., VLM vision + text, ASR encoder + decoder, or MXQv8 `@IVG` variants), untracked per-core IMEM overwrites execute stale code.

- `ImemTracker` holds `[AtomicU64; 10]`, one atomic tag per flat core slot `0..9`.
- Each bootstrap is tagged with `make_tag(model_uid, sub_id) = ((model_uid & 0xFFFF_FFFF) << 32) | sub_id`.
- `CoreLease` (`ARIES_IOC_LOCK_CORES`) already serializes core ownership, so `is_resident(imem_addr, tag)` (`Ordering::Acquire`) and `record_upload(imem_addr, tag)` (`Ordering::Release`) prevent clobbering with zero mutex contention.
- When `is_resident` matches and `!always_reload`, the runtime skips redundant BAR4/DMA IMEM uploads.

## Legacy compiler quirks handled by the runtime

Two quirks in older `.mxq` files are handled automatically by `aries-rt`:

1. Legacy self-overwriting `0xFF14` IMEM bootstrap (`> 128 B`, e.g., `320 B`): modern `128 B` bootstraps keep a re-entry trampoline for reuse. Older outputs emit `> 128 B` (typically `320 B`) bootstraps that overwrite `0x0880_0000` with `0xFF40` without restoring re-entry on `HALT`. `PinnedImemBlob` sets `always_reload = bytes.len() > 128` to reload IMEM before every dispatch.
2. Legacy compiler `< 1.4` `@RMI` broadcast: graphs from compiler `< 1.4` (`compiler_major == 1 && compiler_minor < 4`) do not DMA-broadcast the cluster global core's BAR4 RMI table (`0x1_08C0_0000` / `0x1_18C0_0000`) to local cores. `compute_static_rmi_writes()` writes RMI entries directly to all cluster local RMI SRAMs (`0x1_00C0_0000..0x1_03C0_0000` and `0x1_10C0_0000..0x1_13C0_0000`) as well as the global cores.

## Bounded chunked DMA transport (`<= 64 MiB`)

`aries-open-driver` caps single DMA allocations/transfers at `256 MiB` by default (`1 GiB` hard cap) plus per-FD (`1 GiB`), global (`max(RAM / 4, 256 MiB)`), and `RLIMIT_MEMLOCK` caps:

- All static, instruction, IMEM, and tensor transfers route through a shared chunking layer capped at up to `DEFAULT_CHUNK_BYTES = 64 MiB` by default (override via `ARIES_DMA_CHUNK_BYTES`, decimal bytes `>= PAGE_SIZE`).
- On Linux open, the runtime reads `max_dma_bytes` from `FAST_INFO.max_dma_bytes`, falling back to `/sys/module/aries_open/parameters/max_dma_bytes` and then `256 MiB`. The effective chunk takes `min(chunk_bytes, max_dma_bytes)`, rejects limits below one system page, and rounds down to whole system pages (`(max_chunk / page) * page`).
- Each transfer allocates `min(chunk, transfer_length)` bytes of usable page-aligned staging capacity, reuses one pin across equal-sized chunks, and registers short final tails at exact length (avoiding driver temporary subrange pins).
- On `ENOMEM` or `EAGAIN`, the engine runs up to two bounded backoff retries and halves the chunk down to `PAGE_SIZE`, reporting attempted bytes and limit sources on error.

## Hardware-reference simulation and timing notes

- Post-MAC O8 and O16 requantization in `CpuSim` rounds exact halves toward `+infinity` (`[-1, -3, 1, 3] / 2 -> [0, -1, 1, 2]`), matching live MLA100 silicon and `AriesVm`. This is an explicit compatibility exception on exact negative `.5` O8 ties relative to legacy magnitude-first `CpuSim` rounding.
- `prefill_npu_ms` and per-token `npu_ms` measure blocking `submit_batch` + `WAIT_DONE` wall latency (including kernel driver and scheduling overhead, excluding BAR4 staging and DMA transfers); they do not report isolated NPU clock cycles.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
