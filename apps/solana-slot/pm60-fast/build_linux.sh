#!/bin/sh
# Build the CUDA driver client in the staged directory.
set -eu
: "${CUDA_INC:=/usr/local/cuda/include}"
: "${CUDA_LIB:=/usr/local/cuda/lib64/stubs}"
if ! test -f panels.cubin; then
    nvcc -std=c++17 -O3 -arch=sm_86 --cubin panels.cu -o panels.cubin
fi
cc -O3 -march=native -c blake3.c blake3_dispatch.c blake3_portable.c blake3_*_x86-64_unix.S
c++ -std=c++20 -O3 -march=native -Wno-deprecated-enum-enum-conversion -fopenmp \
    -fno-strict-aliasing -I. -I"$CUDA_INC" main.cpp blake3*.o -L"$CUDA_LIB" -lcuda -o slot60
