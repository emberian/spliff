#!/bin/sh
# Build the staged CUDA prover and the standalone checker on Linux x86-64.
# The kernel module targets the compute capability of the first GPU.
set -eu
cd "$(dirname "$0")"
: "${CXX:=g++}"
: "${CUDA:=/usr/local/cuda}"
flags="-std=c++20 -O3 -march=native -fopenmp -fno-strict-aliasing"
cc -O3 -march=native -DBLAKE3_NO_SSE2 -DBLAKE3_NO_AVX512 -c blake3.c blake3_dispatch.c blake3_portable.c \
    blake3_avx2_x86-64_unix.S blake3_sse41_x86-64_unix.S
objs="blake3.o blake3_dispatch.o blake3_portable.o blake3_avx2_x86-64_unix.o blake3_sse41_x86-64_unix.o"
"$CXX" $flags -DCHECK_ONLY main.cpp $objs -lcrypto -o check
if [ "${1:-}" = check ]; then
    exit 0
fi
stubs="$CUDA/lib64/stubs"
"$CXX" $flags -I"$CUDA/include" main.cpp $objs -L"$stubs" -L"$CUDA/lib64" -lcuda -lcrypto -o rv
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '. ')
"$CUDA/bin/nvcc" -std=c++17 -O3 -arch="sm_$arch" -DARITY=256 --cubin kernels.cu -o rv.cubin
