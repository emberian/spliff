#!/usr/bin/env bash
# Builds the prover on a Linux x86-64 host (for example a Cloud TPU v5e-1 /
# v6e-1 VM). Run from the repository root:
#
#     apps/sglang-tpu-prove/bench/setup_host.sh BUILD_DIR
#
# BUILD_DIR must be outside the repository. The binary is left at
# BUILD_DIR/release/sglang_tpu_prove.
set -euo pipefail
build=${1:?build directory}
case "$build" in /*) ;; *) echo "BUILD_DIR must be absolute" >&2; exit 2 ;; esac
mkdir -p "$build"

if ! command -v cargo >/dev/null 2>&1; then
    if [ ! -x "$HOME/.cargo/bin/cargo" ]; then
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
            sh -s -- -y --profile minimal --default-toolchain stable
    fi
    . "$HOME/.cargo/env"
fi
# The shared headers use Clang builtins.
if ! command -v clang++ >/dev/null 2>&1; then
    if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null 2>&1; then
        apt-get update -q >/dev/null
        DEBIAN_FRONTEND=noninteractive apt-get install -y -q clang >/dev/null
    else
        echo "clang++ is required" >&2
        exit 2
    fi
fi
export CC=clang CXX=clang++
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR="$build"
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked 2>&1 | tee "$build/build.log" | tail -n 40
ls -l "$build/release/sglang_tpu_prove"
