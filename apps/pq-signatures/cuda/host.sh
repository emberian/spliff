#!/bin/sh
set -eu
cc -O3 -march=native -DBLAKE3_NO_SSE2 -DBLAKE3_NO_SSE41 -DBLAKE3_NO_AVX512 -c blake3.c blake3_dispatch.c blake3_portable.c blake3_avx2_x86-64_unix.S
objs="blake3.o blake3_dispatch.o blake3_portable.o blake3_avx2_x86-64_unix.o -lcrypto"
flags="-I. -O3 -std=c++20 -fopenmp -fno-strict-aliasing -march=native"
export OMP_NUM_THREADS=4
g++ $flags -DARITY=1024 cap_keys.cpp $objs -o cap_keys
./cap_keys > cap_keys.bin
cc -c cap_keys.S
g++ $flags -DARITY=1024 parameters.cpp $objs -o parameters
./parameters > build/parameters.bin
cc -c params.S
for k in 512 1024; do
    g++ $flags -DARITY=$k -DVERIFIER_ONLY -DCAP_EMBEDDED driver.cpp params.o cap_keys.o $objs -o verify$k
done
cc -O2 dispatch.c -o pq_cuda_verify
