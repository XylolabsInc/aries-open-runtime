<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up aries-open-runtime with a coding agent

```sh
claude "Set up https://github.com/XylolabsInc/aries-open-runtime by following its docs/agent-quickstart.md"
```

Start it in an empty folder. Codex and other coding agents take the same text.

## For the agent

- Ask the user before you use sudo, install or load a driver, or open a card.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the repository themselves; git may warn that the release tag "is not a commit", which is harmless.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- Follow [Steps](#steps) with the release they name, as far as the smoke test. Stop there; the rest of the page is for later requests. The last output line should be:

  ```text
  ALL SELFTEST CHECKS PASSED.
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Download the Qwen3-1.7B pack and run one prompt on my MLA100."
- "Record a Perfetto trace of a 64-token run and tell me where the time goes."

The self-test uses a mock device. Running a model for real needs an MLA100 with aries-open-driver loaded.

## Steps

Prerequisites; the comment after each command is the expected result.

```sh
uname -sm                                     # Linux or Darwin; the card needs Linux
rustc --version                               # rustc 1.89.0 or newer
git --version                                 # any git
cc --version | head -n 1                      # any C compiler (builds the bundled zstd)
df -Pk . | awk 'NR==2 {print ($4 >= 1048576) ? "disk-ok" : "need 1 GiB"}'  # disk-ok
cat /sys/module/aries_open/version            # needs the device: the aries-open-driver version, e.g. 1.15.0-open2
```

Install the `v0.3.1` release. `Cargo.lock` pins every crate, and
`install.sh` builds with `--locked`, so it stops if the lockfile is stale.

```sh
# export CARGO_HOME="$(mktemp -d)"   # shared hosts only: one CARGO_HOME per job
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
- `failed to unpack package` ... `File exists (os error 17)` → another job shares this `CARGO_HOME`; give each job its own (uncomment the first line of the install block).
- `aries-rt not found. Run ./scripts/install.sh first.` from `run-hf.sh` → install, or set `ARIES_RT=/path/to/aries-rt`.

Outputs:

- `$PREFIX/bin/aries-rt` (default `~/.local/bin`); `--with-ffi` adds `$PREFIX/lib/libaries_open_rt.*` and `$PREFIX/include/aries_open_rt.h`.
- The build tree in `target/release/`, or `$CARGO_TARGET_DIR/release/` (166 MB after a release build); crate sources in `$CARGO_HOME/registry`.
- `run-hf.sh` downloads in `~/.cache/aries-open/<org>__<repo>/` (`ARIES_CACHE_DIR` or `--cache-dir` moves it).
- `--prebuilt` downloads into a temporary `aries-rt-install.XXXXXX` directory and deletes it on exit.
- Perfetto traces at the path given to `--profile`.
