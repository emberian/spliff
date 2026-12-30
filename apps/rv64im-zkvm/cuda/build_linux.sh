#!/bin/sh
# Build a staged Linux x86-64 prover and standalone checker.
# The kernel module targets the compute capability of the first GPU.
set -eu
cd "$(dirname "$0")"
: "${CXX:=g++}"
: "${CUDA:=/usr/local/cuda}"
flags="-std=c++20 -O3 -march=native -fopenmp -fno-strict-aliasing"
cc -O3 -march=native -DBLAKE3_NO_SSE2 -DBLAKE3_NO_AVX512 -c blake3.c blake3_dispatch.c blake3_portable.c \
    blake3_avx2_x86-64_unix.S blake3_sse41_x86-64_unix.S
objs="blake3.o blake3_dispatch.o blake3_portable.o blake3_avx2_x86-64_unix.o blake3_sse41_x86-64_unix.o"
if [ -f pm60/opening.hpp ]; then
    "$CXX" $flags -I. -DRV_PM60 -DRV_RUNS -DCHECK_ONLY pm60/test.cpp $objs -lcrypto -o arithmetic
    ./arithmetic
    "$CXX" $flags -DRV_PM60 -DCHECK_ONLY main.cpp $objs -lcrypto -o check
    if [ "${1:-}" = hybrid ]; then
        "$CUDA/bin/nvcc" -std=c++17 -O3 -arch=native -c pm60/block.cu -o block.o
        "$CXX" $flags -DRV_PM60 -DRV_CPU_ONLY -DRV_PM60_IMMA main.cpp block.o $objs -L"$CUDA/lib64" -lcudart -lcrypto -o rv
    elif [ "${1:-}" != check ]; then
        "$CXX" $flags -DRV_PM60 -DRV_CPU_ONLY main.cpp $objs -lcrypto -o rv
    fi
    exit 0
fi
"$CXX" $flags -DCHECK_ONLY -DRV_RUNS cap_keys.cpp $objs -lcrypto -o cap_keys
OMP_NUM_THREADS=4 ./cap_keys > cap_keys.bin
cc -DRV_RUNS -c cap_keys.S
"$CXX" $flags -DCHECK_ONLY -DCAP_EMBEDDED main.cpp cap_keys.o $objs -lcrypto -o check
if [ "${1:-}" = check ]; then
    exit 0
fi
if [ "${1:-}" = cpu ]; then
    "$CXX" $flags -DRV_CPU_ONLY main.cpp $objs -lcrypto -o rv
    exit 0
fi
stubs="$CUDA/lib64/stubs"
"$CXX" $flags -I"$CUDA/include" main.cpp $objs -L"$stubs" -L"$CUDA/lib64" -lcuda -lcrypto -o rv
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '. ')
"$CUDA/bin/nvcc" -std=c++17 -O3 -arch="sm_$arch" -DARITY=256 --cubin kernels.cu -o rv.cubin
