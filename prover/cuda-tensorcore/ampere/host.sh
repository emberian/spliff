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
cap=
if [ -f compact36.hpp ]; then
    "$CXX" $flags -DARITY=256 cap_keys.cpp $objs $libs -o cap_keys
    OMP_NUM_THREADS=4 ./cap_keys > cap_keys.bin
    cc -c cap_keys.S
    cap="-DCAP_EMBEDDED cap_keys.o"
    "$CXX" $flags -DARITY=256 $cap cap_test.cpp $objs $libs -o cap_test
    ./cap_test
fi
for k in 256 1024; do
    "$CXX" $flags -DARITY=$k parameters.cpp $objs $libs -o parameters
    OMP_NUM_THREADS=4 ./parameters > build/parameters.bin
    cc -c params.S
    "$CXX" $flags -DARITY=$k -DVERIFIER_ONLY cone_test.cpp params.o $objs $libs -o cone_test
    OMP_NUM_THREADS=4 ./cone_test
    "$CXX" $flags -DARITY=$k -DVERIFIER_ONLY $cap main.cpp params.o $objs $libs -o verify$k
done
