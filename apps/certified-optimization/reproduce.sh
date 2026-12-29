#!/bin/sh
set -eu
cd "$(dirname "$0")"
export TMPDIR="$PWD/tmp" CLANG_MODULE_CACHE_PATH="$PWD/tmp/modules" PYTHONDONTWRITEBYTECODE=1
export LLVM="${LLVM:-$(brew --prefix llvm)/bin}"
out=${2:-results/replay}
mkdir -p tmp "$out"
make -j4 all
{
    date -u
    sw_vers
    sysctl machdep.cpu.brand_string hw.ncpu hw.memsize
    ioreg -r -c AGXAccelerator -d 1 | grep -E '^ *"(model|gpu-core-count)"'
    clang++ --version
    "$LLVM/clang++" --version
    rustc --version
    otool -L verify
    shasum -a 256 tmp/?.bin ../../prover/apple-metal/original/*.rs ../../third_party/blake3/*.[ch] *.hpp *.cpp main.mm ../../prover/apple-metal/kernels.metal guest.ld Makefile
} > "$out/config.txt"
./test_opt > "$out/test.log"
cat "$out/test.log"
python3 ../../scripts/locked.py ./rv_count > "$out/rv64im.csv"
python3 ../../scripts/locked.py python3 run.py "${1:-5}" "$out"
python3 summarize.py "$out"
