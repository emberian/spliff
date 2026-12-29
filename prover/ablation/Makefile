export TMPDIR := $(CURDIR)/tmp
export CLANG_MODULE_CACHE_PATH := $(CURDIR)/tmp/modules
export XDG_CACHE_HOME := $(CURDIR)/tmp/cache
FLAGS=-O3 -mcpu=native -Wall -Wextra -fno-strict-aliasing -g0
B3=blake3.o blake3_neon.o blake3_portable.o blake3_dispatch.o
all: bench
bench: main.mm $(wildcard *.hpp) ../../prover/wire_domains.h $(B3)
	clang++ $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK main.mm $(B3) -framework Accelerate -framework Metal -framework Foundation -o $@
%.o: ../../third_party/blake3/%.c | tmp
	clang $(FLAGS) -DBLAKE3_USE_NEON=1 -c $< -o $@
tmp:
	mkdir -p tmp

$(B3): $(wildcard ../../third_party/blake3/*.h)
