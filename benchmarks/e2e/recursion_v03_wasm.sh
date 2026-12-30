#!/usr/bin/env bash
# Run in the workspace root. Use Cargo's artifact paths even with a shared target.
set -euo pipefail
out=${1:?output directory}
mkdir -p "$out"
export RUSTFLAGS="-C target-feature=+simd128 -C embed-bitcode=yes"
cargo build --release --locked -p spliff-verify --no-default-features \
    --target wasm32-unknown-unknown --message-format=json-render-diagnostics > "$out/wasm-build.jsonl"
rlib() {
    python3 - "$out/wasm-build.jsonl" "$1" <<'PY'
import json, sys
print(next(p for r in map(json.loads, open(sys.argv[1]))
           if r.get("target", {}).get("name")==sys.argv[2]
           for p in r["filenames"] if p.endswith(".rlib") and 'wasm32-unknown-unknown' in p))
PY
}
core=$(rlib spliff_core)
rustc --edition 2021 --crate-type cdylib --target wasm32-unknown-unknown \
    -C target-feature=+simd128 -C panic=abort -C opt-level=3 -C lto=fat \
    -C codegen-units=1 -C strip=symbols -L "dependency=$(dirname "$core")" \
    --extern "spliff_core=$core" --extern "spliff_verify=$(rlib spliff_verify)" \
    --extern "blake3=$(rlib blake3)" benchmarks/e2e/recursion_v03_wasm.rs -o "$out/verify.wasm"
