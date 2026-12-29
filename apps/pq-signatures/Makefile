export TMPDIR := $(CURDIR)/tmp
export CLANG_MODULE_CACHE_PATH := $(CURDIR)/tmp/modules
FLAGS=-O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter -fno-strict-aliasing -g0
B3=tmp/blake3.o tmp/blake3_neon.o tmp/blake3_portable.o tmp/blake3_dispatch.o

all: ef_pq_bench

ef_pq_bench: main.mm $(wildcard *.hpp) ../../prover/wire_domains.h kernels.metal $(B3) | tmp
	clang++ $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK main.mm $(B3) -framework Accelerate -framework Metal -framework Foundation -o $@

tmp/%.o: ../../third_party/blake3/%.c | tmp
	clang $(FLAGS) -DBLAKE3_USE_NEON=1 -c $< -o $@

tmp:
	mkdir -p tmp results

clean:
	rm -rf ef_pq_bench tmp/*.o

$(B3): $(wildcard ../../third_party/blake3/*.h)
