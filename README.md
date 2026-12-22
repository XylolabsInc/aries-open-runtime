<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">aries-open-runtime</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="https://huggingface.co/collections/Xylolabs/mobilint-npu-6b21e5f45f42de7cebea5038"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

`aries-rt` loads and runs models on the Mobilint ARIES NPU (MLA100 card). It
reads `.mxq` files, including Mobilint's published `*-aries-rb` bundles, and
the `.mxqpack` bundles that
[aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler)
builds for LLMs and ONNX graphs. The repository also has a C library
(`libaries_open_rt`) and a trace profiler.

Load only packs and model files from sources you trust: they contain
instructions that the card runs.

Without a card, `--mock` swaps in a software device that checks memory
placement, DMA and scheduling but does not compute real outputs, and
`--cpu-sim` (on `pack-llm` and `pack-onnx`) computes the NPU's results exactly
on the host CPU.

## How to start with agents

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/aries-open-runtime for me.
1. Read its README.md and AGENTS.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow "Quickstart (for agents)" in the README with the release it names.
4. Run the smoke test. It should end with:
   ALL SELFTEST CHECKS PASSED.
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Download the Qwen3-1.7B pack and run one prompt on my MLA100."
- "Record a Perfetto trace of a 64-token run and tell me where the time goes."

The self-test uses a mock device. Running a model for real needs an MLA100 with aries-open-driver loaded, and the agent asks before it opens the card. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](AGENTS.md) has the rules for working on the code.

## Quickstart (for agents)

Prerequisites; the comment after each command is the expected result.

```sh
uname -sm                                     # Linux or Darwin; the card needs Linux
rustc --version                               # rustc 1.89.0 or newer
cc --version | head -n 1                      # any C compiler (builds the bundled zstd)
df -Pk . | awk 'NR==2 {print ($4 >= 1048576) ? "disk-ok" : "need 1 GiB"}'  # disk-ok
cat /sys/module/aries_open/version            # needs the device: the aries-open-driver version, e.g. 1.15.0-open2
```

Install the `v0.3.1` release. `Cargo.lock` pins every crate, and
`install.sh` builds with `--locked`, so it stops if the lockfile is stale.

```sh
export CARGO_HOME="$(mktemp -d)"   # shared hosts only: one CARGO_HOME per job
git clone --branch v0.3.1 --depth 1 https://github.com/XylolabsInc/aries-open-runtime.git
cd aries-open-runtime
./scripts/install.sh --prefix "$HOME/.local" --skip-test   # release build, about 4 min
export PATH="$HOME/.local/bin:$PATH"
```

Other `install.sh` options: `--with-ffi` also installs `libaries_open_rt` and
`aries_open_rt.h`; `--prebuilt --version v0.3.1` downloads the Linux x86-64
release binary, checks it against `SHA256SUMS.txt` and needs no Rust. Without
`--skip-test` the script ends by running the smoke test below.

Smoke test, without a card:

```sh
aries-rt selftest --mock | tail -n 1
```

Expected output: `ALL SELFTEST CHECKS PASSED.` Two more checks:
`aries-rt --version` prints `aries-rt 0.3.1` and the commit, and `aries-rt info --mock --json`
contains `"backend": "mock-aries-mla100"`.

Needs the device (Linux with
[aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) loaded):

```sh
fuser /dev/aries0                # no output; only one program can use the card at a time
aries-rt info --json             # card identity, driver version and telemetry
aries-rt selftest | tail -n 1    # ALL SELFTEST CHECKS PASSED.
```

Common failures:

- `Missing cargo` from `install.sh` → install Rust with rustup, or use `--prebuilt` on Linux x86-64.
- `failed to open /dev/aries0: device ioctl error: I/O error: No such file or directory (os error 2)` → no card or no driver; add `--mock`, or install aries-open-driver.
- `failed to open /dev/aries0: device ioctl error: I/O error: Permission denied (os error 13)` → `sudo usermod -aG render "$USER"` and log in again.
- `device not supported on this platform` or `Prebuilt tarballs ship for Linux x86_64 only.` on macOS → add `--mock`, and build from source instead of `--prebuilt`.
- `failed to unpack package` ... `File exists (os error 17)` → another job shares this `CARGO_HOME`; give each job its own (first line of the install block).
- `aries-rt not found. Run ./scripts/install.sh first.` from `run-hf.sh` → install, or set `ARIES_RT=/path/to/aries-rt`.

Outputs:

- `$PREFIX/bin/aries-rt` (default `~/.local/bin`); `--with-ffi` adds `$PREFIX/lib/libaries_open_rt.*` and `$PREFIX/include/aries_open_rt.h`.
- The build tree in `target/release/`, or `$CARGO_TARGET_DIR/release/` (166 MB after a release build); crate sources in `$CARGO_HOME/registry`.
- `run-hf.sh` downloads in `~/.cache/aries-open/<org>__<repo>/` (`ARIES_CACHE_DIR` or `--cache-dir` moves it).
- `--prebuilt` downloads into a temporary `aries-rt-install.XXXXXX` directory and deletes it on exit.
- Perfetto traces at the path given to `--profile`.

### Slow start (for humans)

`aries-rt` is one Rust binary, plus an optional C library. With `--mock` or
`--cpu-sim` it runs without a card, so a laptop is enough to try it.

1. Install Rust 1.89 or newer (rustup) and a C compiler. Cargo fetches the other dependencies at the versions in `Cargo.lock`.
2. Run `./scripts/install.sh`. It builds `aries-rt`, copies it to `~/.local/bin` and runs the mock self-test. On Linux x86-64, `--prebuilt` downloads the release binary instead.
3. To use a card, install [aries-open-driver](https://github.com/XylolabsInc/aries-open-driver) first, then run `aries-rt info`.
4. [Run a model](#run-a-model) downloads a model from Hugging Face and runs it.

[AGENTS.md](AGENTS.md) lists the test and lint commands; [docs/README.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/README.md)
indexes the reference pages.

## Run a model

On a host with the card, download and run an LLM from the
[Hugging Face collection](https://huggingface.co/collections/Xylolabs/mobilint-npu-6b21e5f45f42de7cebea5038):

```sh
./scripts/run-hf.sh --prompt "Explain SIMD in two sentences." --max-tokens 64
```

`run-hf.sh` downloads `qwen3_1p7b_w8a16o16_global8.mxqpack` (2.4 GB), the
Global8 file the model card recommends, from
`Xylolabs/Qwen3-1.7B-Mobilint-ARIES` into `~/.cache/aries-open` and runs it
with `aries-rt pack-llm --chat`. `--s8` picks the single-core S8 file instead.
Pick another pack with `--repo` and `--file`:

```sh
./scripts/run-hf.sh --repo Xylolabs/gemma-4-E2B-it-Mobilint-ARIES \
  --file gemma4_e2b_w8a16o16_global8.mxqpack --prompt "Hello"
```

Add `--cpu-sim` to run the same pack on the host CPU, which needs no card but
is much slower.

On the card, decode watches the driver's completion register and reads each
one-row output before the interrupt path finishes (about 2 % faster decode on
the 1B to 4B packs). Set `ARIES_DONE_POLL=0` to turn this off; see
[docs/fast-runtime-and-multimodal.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/fast-runtime-and-multimodal.md).

## Commands

`aries-rt <command> --help` lists every option. The common ones:

```sh
# Inspect a model or bundle and check its checksums
aries-rt inspect model.mxq --verify-checksums
aries-rt bundle-inspect pack.mxqpack --verify

# Run or benchmark an .mxq in a core mode: single, multi, global4 or global8
aries-rt run model.mxq --mode global8 --iters 10
aries-rt bench model.mxq --mode multi --iters 50 --workers 4

# Compiled .mxqpack LLMs and ONNX graphs from aries-open-compiler
aries-rt pack-llm pack.mxqpack --chat --prompt "Hello" --max-tokens 32
aries-rt pack-onnx model.mxqpack --inputs input.npy --out-npy output.npy

# Mobilint's Hugging Face bundle directories: text, vision-language and speech
aries-rt llm --model Qwen3-1.7B-aries-rb --prompt "Hello" --max-new 32
aries-rt vlm --model Qwen3-VL-2B-Instruct --image photo.ppm
aries-rt asr --model Qwen3-ASR-1.7B --audio speech.wav

# Write a Perfetto trace, then summarize it
aries-rt run model.mxq --mode global8 --iters 10 --profile trace.json
aries-rt profile-report trace.json --top 10
```

Add `--mock` to any command that opens the device to run it without a card.
Most commands also take `--json`.

## Workspace

| Crate | Contents |
| --- | --- |
| `crates/aries-mxq` | `.mxq` v7/v8 and Hugging Face bundle parser, MsgPack metadata, checksums |
| `crates/aries-ioctl` | ioctl and `mmap` bindings for `/dev/aries*`, and the mock device |
| `crates/aries-rt` | Core scheduler (`single`, `multi`, `global4`, `global8`), DMA and DDR planning, vision, LLM, VLM and ASR runners |
| `crates/aries-ext` | `.mxqpack` reader, streaming uploader, host SIMD kernels, `pack-llm` and `pack-onnx` runners |
| `crates/aries-cli` | The `aries-rt` binary |
| `crates/aries-ffi` | C library `libaries_open_rt` and header `include/aries_open_rt.h` |
| `crates/aries-prof` | Perfetto trace export, telemetry poller and roofline report |

## Documentation

- [docs/execution-model.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/execution-model.md): core modes, IMEM
  tracking and chunked DMA (`ARIES_DMA_CHUNK_BYTES`).
- [docs/container-and-io.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/container-and-io.md): `.mxq` loading,
  relocations, tensor I/O formats, `.mxqpack` and the C API.
- [docs/llm-vlm-asr.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/llm-vlm-asr.md): LLM, VLM and ASR paths, KV
  cache, `pack-llm` and `pack-probe`.
- [docs/fast-runtime-and-multimodal.md](https://github.com/XylolabsInc/aries-open-runtime/blob/main/docs/fast-runtime-and-multimodal.md):
  host SIMD kernels, overlapped prefill and multimodal sidecars.
- [docs/profiler.md](docs/profiler.md): `--profile` traces and
  `profile-report`.
- [aries-open-suite](https://github.com/XylolabsInc/aries-open-suite): the
  driver, runtime and compiler together, with measured results.

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong
Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Mobilint, Inc. Mobilint and ARIES are trademarks or registered trademarks of Mobilint, Inc.
