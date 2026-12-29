#!/bin/sh
set -eu
cd "$(dirname "$0")"
# V8 on arm64 has to emulate i64x2.mul. Keep the explicit SIMD128
# widening products and table loads, and scalarize full-width multiplies.
export RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128 -C no-vectorize-slp -C no-vectorize-loops -C opt-level=3 -C link-arg=-zstack-size=4194304"
export CARGO_PROFILE_RELEASE_STRIP=symbols
cargo build --locked --release --package spark_verifier --target wasm32-unknown-unknown "$@"
