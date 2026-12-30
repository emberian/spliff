#!/bin/sh
set -eu
cc -O3 -march=native -DBLAKE3_NO_SSE2 -DBLAKE3_NO_SSE41 -DBLAKE3_NO_AVX512 -c blake3.c blake3_dispatch.c blake3_portable.c blake3_avx2_x86-64_unix.S openssl.c
g++ -O3 -std=c++20 -fopenmp -march=native -DARITY=1024 fixture.cpp blake3*.o openssl.o -lcrypto -o fixture
