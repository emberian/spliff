#!/bin/sh
set -eu
cd "$(dirname "$0")"
export RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128 -C opt-level=3 -C link-arg=-zstack-size=4194304"
export CARGO_PROFILE_RELEASE_STRIP=symbols
cargo build --locked --release --package spark_verifier --target wasm32-unknown-unknown "$@"
