#!/bin/sh
set -eu
if [ "$(uname -s)" = Darwin ]; then
    : "${CXX:=$(ls /opt/homebrew/bin/g++-[0-9]* | tail -1)}"
    cc -O3 -c blake3_neon.c
    extra=blake3_neon.o
    libs=
else
    : "${CXX:=g++}"
    cc -O3 -c blake3_avx2_x86-64_unix.S
    extra=blake3_avx2_x86-64_unix.o
    libs=-lcrypto
fi
cc -O3 -march=native -DBLAKE3_NO_SSE2 -DBLAKE3_NO_SSE41 -DBLAKE3_NO_AVX512 -c blake3.c blake3_dispatch.c blake3_portable.c
objs="blake3.o blake3_dispatch.o blake3_portable.o $extra"
flags="-I. -O3 -std=c++20 -fopenmp -fno-strict-aliasing -march=native"
for k in 256 1024; do
    "$CXX" $flags -DARITY=$k parameters.cpp $objs $libs -o parameters
    OMP_NUM_THREADS=4 ./parameters > build/parameters.bin
    cc -c params.S
    "$CXX" $flags -DARITY=$k -DVERIFIER_ONLY main.cpp params.o $objs $libs -o verify$k
done
