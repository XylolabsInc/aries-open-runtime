#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Install aries-rt (from prebuilt Linux x86_64 release tarball or from source) into PREFIX/bin.
set -euo pipefail

SCRIPT_SOURCE="${BASH_SOURCE[0]:-}"
if [[ -n "$SCRIPT_SOURCE" && -f "$SCRIPT_SOURCE" ]]; then
    HERE=$(cd -- "$(dirname -- "$SCRIPT_SOURCE")/.." && pwd)
else
    HERE=""
fi

REPO_SLUG="XylolabsInc/aries-open-runtime"
ARCHIVE="aries-open-runtime-linux-x86_64.tar.gz"
PREFIX="${PREFIX:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
LIB_DIR="$PREFIX/lib"
INC_DIR="$PREFIX/include"
PREBUILT=0
VERSION=""
WITH_FFI=0
SKIP_TEST=0

usage() {
    cat <<EOF
Usage: install.sh [--prebuilt] [--version TAG] [--prefix DIR] [--with-ffi] [--skip-test]

Options:
  --prebuilt     Download prebuilt Linux x86_64 release tarball (no Rust toolchain needed)
  --version TAG  Release tag to download with --prebuilt (default: latest)
  --prefix DIR   Install prefix (default: \$HOME/.local)
  --with-ffi     Also build and install libaries_open_rt and aries_open_rt.h (source build)
  --skip-test    Skip the post-install mock self-test
  -h, --help     Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prebuilt) PREBUILT=1; shift ;;
        --version) VERSION="${2:?Missing release tag}"; shift 2 ;;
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

verify_sha256() {
    local sums="$1"
    local file="$2"
    local line
    line=$(grep -E "^[0-9a-fA-F]{64}[[:space:]]+\*?${file}\$" "$sums" || true)
    [[ -n "$line" ]] || { echo "Missing checksum entry for $file in $sums" >&2; exit 1; }
    if command -v sha256sum >/dev/null 2>&1; then
        printf '%s\n' "$line" | sha256sum -c - >/dev/null
    elif command -v shasum >/dev/null 2>&1; then
        printf '%s\n' "$line" | shasum -a 256 -c - >/dev/null
    else
        echo "Missing sha256sum (or shasum) to verify release archive." >&2
        exit 1
    fi
}

if [[ $PREBUILT -eq 1 ]]; then
    if [[ $WITH_FFI -eq 1 ]]; then
        echo "--with-ffi requires a source build from a git checkout (omit --prebuilt)." >&2
        exit 2
    fi
    if [[ "$(uname -s)-$(uname -m)" != "Linux-x86_64" ]]; then
        echo "Prebuilt tarballs ship for Linux x86_64 only. Build from source on $(uname -s)-$(uname -m)." >&2
        exit 1
    fi
    for cmd in curl tar; do
        command -v "$cmd" >/dev/null 2>&1 || { echo "Missing $cmd." >&2; exit 1; }
    done
    if [[ -n "$VERSION" ]]; then
        BASE_URL="https://github.com/$REPO_SLUG/releases/download/$VERSION"
    else
        BASE_URL="https://github.com/$REPO_SLUG/releases/latest/download"
    fi
    TMP_DL=$(mktemp -d "${TMPDIR:-/tmp}/aries-rt-install.XXXXXX")
    trap 'rm -rf "$TMP_DL"' EXIT
    echo "Downloading $BASE_URL/$ARCHIVE..."
    curl -fsSL "$BASE_URL/$ARCHIVE" -o "$TMP_DL/$ARCHIVE"
    curl -fsSL "$BASE_URL/SHA256SUMS.txt" -o "$TMP_DL/SHA256SUMS.txt"
    (cd "$TMP_DL" && verify_sha256 SHA256SUMS.txt "$ARCHIVE")
    tar -xzf "$TMP_DL/$ARCHIVE" -C "$TMP_DL"
    mkdir -p "$BIN_DIR"
    install -m 0755 "$TMP_DL/aries-rt" "$BIN_DIR/aries-rt"
    echo "Installed prebuilt: $BIN_DIR/aries-rt"
else
    if [[ -z "$HERE" || ! -f "$HERE/Cargo.toml" ]]; then
        echo "No local checkout detected. Pass --prebuilt for a zero-toolchain Linux x86_64 install, or clone https://github.com/$REPO_SLUG first." >&2
        exit 1
    fi
    command -v cargo >/dev/null 2>&1 || { echo "Missing cargo (install Rust 1.98+ via rustup, or rerun with --prebuilt on Linux x86_64)." >&2; exit 1; }

    TARGET_DIR="${CARGO_TARGET_DIR:-$HERE/target}"
    if [[ $WITH_FFI -eq 1 ]]; then
        cargo build --locked --release --manifest-path "$HERE/Cargo.toml" -p aries-cli -p aries-ffi
    else
        cargo build --locked --release --manifest-path "$HERE/Cargo.toml" -p aries-cli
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
fi

if [[ $SKIP_TEST -eq 0 ]]; then
    "$BIN_DIR/aries-rt" selftest --mock
fi

case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "Add to PATH: export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac
