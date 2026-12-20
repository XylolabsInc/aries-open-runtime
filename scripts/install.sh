#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Build and install aries-rt (and optionally libaries_open_rt) into PREFIX/bin.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
PREFIX="${PREFIX:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
LIB_DIR="$PREFIX/lib"
INC_DIR="$PREFIX/include"
WITH_FFI=0
SKIP_TEST=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [--prefix DIR] [--with-ffi] [--skip-test]

Options:
  --prefix DIR   Install prefix (default: \$HOME/.local)
  --with-ffi     Also build and install libaries_open_rt and aries_open_rt.h
  --skip-test    Skip the post-install mock self-test
  -h, --help     Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix)
            PREFIX="${2:?Missing prefix directory}"
            BIN_DIR="$PREFIX/bin"
            LIB_DIR="$PREFIX/lib"
            INC_DIR="$PREFIX/include"
            shift 2
            ;;
        --with-ffi) WITH_FFI=1; shift ;;
        --skip-test) SKIP_TEST=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

command -v cargo >/dev/null 2>&1 || { echo "Missing cargo (install Rust 1.98+ via rustup)." >&2; exit 1; }

TARGET_DIR="${CARGO_TARGET_DIR:-$HERE/target}"
if [[ $WITH_FFI -eq 1 ]]; then
    cargo build --release --manifest-path "$HERE/Cargo.toml" -p aries-cli -p aries-ffi
else
    cargo build --release --manifest-path "$HERE/Cargo.toml" -p aries-cli
fi

mkdir -p "$BIN_DIR"
install -m 0755 "$TARGET_DIR/release/aries-rt" "$BIN_DIR/aries-rt"
echo "Installed: $BIN_DIR/aries-rt"

if [[ $WITH_FFI -eq 1 ]]; then
    mkdir -p "$LIB_DIR" "$INC_DIR"
    for lib in "$TARGET_DIR/release"/libaries_open_rt.*; do
        [[ -e $lib ]] && install -m 0644 "$lib" "$LIB_DIR/"
    done
    install -m 0644 "$HERE/crates/aries-ffi/include/aries_open_rt.h" "$INC_DIR/aries_open_rt.h"
    echo "Installed FFI library and header under $LIB_DIR and $INC_DIR"
fi

if [[ $SKIP_TEST -eq 0 ]]; then
    "$BIN_DIR/aries-rt" selftest --mock
fi

case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "Add to PATH: export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac
