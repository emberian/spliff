#!/bin/bash
set -eu -o pipefail
cd -- "$(dirname -- "$0")"
export TMPDIR="$PWD/tmp"
out=results/replay
mkdir -p tmp "$out"
export CLANG_MODULE_CACHE_PATH="$PWD/tmp/modules"
make -j4
{
    date
    sw_vers
    sysctl machdep.cpu.brand_string hw.ncpu hw.memsize
    clang --version
    rustc --version
    shasum -a 256 *.hpp main.mm kernels.metal original/*.rs ../../third_party/blake3/*.[ch] Makefile ../../scripts/locked.py
} > "$out/config.txt"
for mode in legacy sha simon verify-sha verify-simon reverse-sha reverse-simon; do
    { date; uptime; } >> "$out/load.txt"
    python3 ../../scripts/locked.py ./bench "$mode" "${1:-5}" | tee "$out/$mode.log"
done
shasum -a 256 -c ../wire.sha256
python3 summarize.py --replay | tee "$out/metrics.txt"
python3 tables.py --replay > "$out/tables.md"
