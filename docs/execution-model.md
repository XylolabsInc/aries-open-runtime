# Execution Model, Core Modes, and `ImemTracker`

Core scheduling, replica arenas, multi-model IMEM sharing, bounded DMA staging, and legacy firmware/compiler compatibility in `aries-open-runtime` (`crates/aries-rt/src/{engine,memory,scheduler}.rs`, `crates/aries-ioctl/src/{linux,transfer}.rs`).

## Cluster Topology and Core Sequence Indices

An ARIES (MLA100) device contains 2 clusters, each holding 4 local compute cores (`hw_id = 0..3`) and 1 global coordinator core (`hw_id = 8`), for 10 addressable slots (`source: public Mobilint ARIES docs https://docs.mobilint.com/aries/en/latest/; aries-open-driver aries_open.h`):

| Flat `seq` | Cluster | Core role | `@CRE` `(core_id, cluster_id)` | BAR4 IMEM address | BAR4 RMI SRAM address |
| ---: | ---: | --- | --- | --- | --- |
| `0` | `0` | Global coordinator | `(-2, 1)` | `0x1_0880_0000` | `0x1_08C0_0000` |
| `1..4` | `0` | Local cores `0..3` | `(1..4, 1)` | `0x1_0080_0000 + core*0x0100_0000` | `0x1_00C0_0000 + core*0x0100_0000` |
| `5` | `1` | Global coordinator | `(-2, 2)` | `0x1_1880_0000` | `0x1_18C0_0000` |
| `6..9` | `1` | Local cores `0..3` | `(1..4, 2)` | `0x1_1080_0000 + core*0x0100_0000` | `0x1_10C0_0000 + core*0x0100_0000` |

## Core Modes (`single`, `multi`, `global4`, `global8`)

`.mxq` bundles declare supported modes inside `@CRE` using the low nibble of `mode_mask` (`0 = Single`, `1 = Multi`, `3 = Global4`, `4 = Global8`; bits `0x20/0x40/0x80/0x100` select local cores `0..3`) (`source: public HF .mxq inspection; public github.com/mobilint/mblt-npu-python; this repository's source code`).

| Mode | Driver lock (`ARIES_IOC_LOCK_CORES`) | Dispatched trigger core(s) | Typical concurrency | Primary strength |
| --- | --- | --- | --- | --- |
| `single` | `ARIES_LOCK_CORE_SINGLE` (1 local core from `{1..4, 6..9}`) | 1 local core | Up to 8 independent replicas across both clusters (auto-replicated when total DDR `<= 2 GiB`) | Highest aggregate throughput for small/medium vision CNNs |
| `multi` | `ARIES_LOCK_CORE_CLUSTER` (1 cluster: `{0..4}` or `{5..9}`) | Cluster global core (`0` or `5`) | Up to 2 independent cluster replicas | Multi-core cluster execution where the graph splits work across 4 local cores in one cluster |
| `global4` | `ARIES_LOCK_CORE_CLUSTER` (1 cluster: `{0..4}` or `{5..9}`) | Cluster global core (`0` or `5`) | Up to 2 independent cluster replicas | Low single-request latency with 4-core parallelism per cluster |
| `global8` | `ARIES_LOCK_CORE_ALL` (all 10 cores `{0..9}`) | Both global cores (`0` and `5`) | 1 execution at a time (2-arena ping-pong overlap when DDR `<= 512 MiB`) | Lowest single-request latency and required mode for large LLMs/VLMs |

### Latency vs Throughput Tradeoffs

Observed behavior on MLA100 (`fw 1.2.8`, 224x224 INT8 ImageNet models, comparing `aries-rt bench` aggregate FPS against 1-in-flight C ABI latency) (`source: XylolabsInc/npu-benchmarks data/mobilint-mla100.csv`):

- `MobileNet_V2.tv2_in1k`: `single` reaches `9,397.9` FPS aggregate across 8 cores with `0.63 ms` 1-in-flight latency, whereas `global8` cuts 1-in-flight latency to `0.40 ms` at `2,549.5` FPS.
- `ResNet50.tv1_in1k`: `single` reaches `1,983.4` FPS with `1.62 ms` latency, while `global8` lowers latency to `1.19 ms` at `839.2` FPS.
- `Qwen2.5-0.5B-Instruct`: `global8` reaches `136.77` tokens/s decode (`10.43 ms` TTFT), `global4` reaches `130.02` tokens/s (`8.25 ms` TTFT), and `single` reaches `119.63` tokens/s (`11.77 ms` TTFT, `489.1 MiB` resident DDR vs `1,628.0 MiB` in `global8`).

Choose `single` with multiple worker threads for batch-independent image classification streams, `global4` when running two concurrent medium models on separate clusters, and `global8` for lowest single-stream latency or large transformer models.

## Multi-Replica Arenas, Ping-Pong, and Pre-Pinned Buffers

- Replica striping: when a model's single-replica footprint stays under `MAX_REPLICATED_DDR_BYTES` (`2 GiB`), `aries-rt` replicates static weights and I/O arenas across free DDR banks so concurrent workers run on separate local cores or clusters without bank contention (`source: this repository's source code crates/aries-rt/src/memory.rs`).
- Global8 ping-pong: for models under `MAX_PINGPONG_DDR_BYTES` (`512 MiB`), `PingPongPool` maintains two alternating DDR I/O arenas so the next input can be quantized and DMA-uploaded while the previous inference finishes.
- Pre-pinned polled DMA pools: `PinnedHostBuffer` aligns host buffers to `4 KiB` and pins them once via `ARIES_IOC_DMA_ALLOC` (up to `MAX_PINNED_POOL_BYTES = 64 MiB`, `16` slots per tensor). For mid-sized I/O buffers larger than `poll_dma_threshold` (`64 KiB`) up to `4 * poll_dma_threshold` (such as `172 KiB` ImageNet inputs), `PinnedHostBuffer` registers page-aligned `<= 64 KiB` sub-chunks so every chunk uses the driver's polled DMA path with zero DMA IRQs (disable with `ARIES_NO_CHUNKED_POLL=1`).

## `ImemTracker`: Lock-Free Multi-Model IMEM Sharing

Every ARIES core executes its `0xFF14` bootstrap from a single shared on-chip IMEM region (`0x1_0080_0000` .. `0x1_1880_0000`). When multiple `LoadedModel` instances share one `AriesRuntime` (for example, a VLM vision encoder and text decoder, or an ASR encoder and decoder, or multiple MXQv8 `@IVG` variants), overwriting a core's IMEM without tracking causes stale code execution (`source: this repository's source code crates/aries-rt/src/memory.rs, engine.rs`).

- `ImemTracker` holds `[AtomicU64; 10]`, one atomic tag per flat core slot `0..9`.
- Each resident bootstrap program is tagged with `make_tag(model_uid, sub_id) = ((model_uid & 0xFFFF_FFFF) << 32) | sub_id`.
- `CoreLease` (`ARIES_IOC_LOCK_CORES`) already serializes hardware ownership of every leased core, so `is_resident(imem_addr, tag)` (`Ordering::Acquire`) and `record_upload(imem_addr, tag)` (`Ordering::Release`) avoid cross-model IMEM clobbering with zero mutex contention on multi-core hot paths.
- When `is_resident` matches and the bootstrap is reusable (`!always_reload`), the runtime skips redundant BAR4/DMA IMEM uploads completely.

## Legacy Compiler Quirks Handled by the Runtime

Two behavioral differences in older public `.mxq` artifacts were identified on live MLA100 silicon and are handled automatically by `aries-rt` (active on `mr/rt-llm-vlm-asr` and `feat/rt-q2vl-q3asr-fix`) (`source: black-box silicon probing on public HF .mxq models; aries-open-runtime commits a02fa81, 4f3a23d`):

1. **Legacy self-overwriting `0xFF14` IMEM bootstrap (`> 128 B`, e.g., `320 B`)**: Modern `128 B` bootstraps preserve a re-entry trampoline so repeated executions reuse resident IMEM. Older compiler outputs emit `> 128 B` (typically `320 B`) bootstraps that overwrite `0x0880_0000` with the main `0xFF40` program without restoring an entry trampoline on `HALT`. `PinnedImemBlob` sets `always_reload = bytes.len() > 128`, forcing a fresh IMEM upload before every dispatch even when `ImemTracker` matches.
2. **Legacy compiler `< 1.4` `@RMI` broadcast**: Graphs built by compiler versions earlier than `1.4` (`compiler_major == 1 && compiler_minor < 4`) do not DMA-broadcast the cluster global core's BAR4 RMI table (`0x1_08C0_0000` / `0x1_18C0_0000`) to local cores. For those models, `default_static_rmi_writes()` writes the RMI entries directly into all cluster local RMI SRAMs (`0x1_00C0_0000..0x1_03C0_0000` and `0x1_10C0_0000..0x1_13C0_0000`) in addition to the global cores.

## Bounded Chunked DMA Transport (`<= 64 MiB`)

`aries-open-driver` caps single DMA allocations and transfers at `256 MiB` by default (`1 GiB` hard cap) and enforces per-FD (`1 GiB`), global (`max(RAM / 4, 256 MiB)`), and `RLIMIT_MEMLOCK` limits. To load multi-gigabyte model weight blobs reliably without hitting pin ceilings (`source: aries-open-runtime crates/aries-ioctl/src/transfer.rs`):

- All static, instruction, IMEM, and tensor transfers route through a shared chunking layer defaulting to `DEFAULT_CHUNK_BYTES = 64 MiB` (overridable via `ARIES_DMA_CHUNK_BYTES`, decimal bytes, `>= PAGE_SIZE`).
- On Linux open, the runtime discovers `max_dma_bytes` from `FAST_INFO.max_dma_bytes`, falling back to `/sys/module/aries_open/parameters/max_dma_bytes` and then `256 MiB`.
- Each transfer reuses one page-aligned staging buffer registered once across equal-sized chunks and performs an exact-size registration for a short final tail (avoiding the driver's temporary subrange pin allocation).
- On `ENOMEM` or `EAGAIN`, the transfer engine performs up to two bounded backoff retries and halves the staging chunk size down to `PAGE_SIZE` on repeated registration failures, surfacing exact attempted bytes and active limit sources in error messages.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
