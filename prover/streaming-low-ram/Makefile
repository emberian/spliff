export TMPDIR := $(CURDIR)/tmp
export CLANG_MODULE_CACHE_PATH := $(CURDIR)/tmp/modules
export XDG_CACHE_HOME := $(CURDIR)/tmp/cache
REF=../ablation
FLAGS=-O3 -mcpu=native -Wall -Wextra -fno-strict-aliasing -g0
B3=tmp/blake3.o tmp/blake3_neon.o tmp/blake3_portable.o tmp/blake3_dispatch.o
all: stream
stream: main.mm $(wildcard *.hpp) ../../prover/wire_domains.h $(wildcard $(REF)/*.hpp) $(B3)
	clang++ $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK main.mm $(B3) -framework Accelerate -framework Metal -framework Foundation -o $@
tmp/%.o: ../../third_party/blake3/%.c | tmp
	clang $(FLAGS) -DBLAKE3_USE_NEON=1 -c $< -o $@
tmp:
	mkdir -p tmp
test: stream buffers
	python3 -B run.py --test
	python3 -B check_replay.py
bench: stream
	python3 -B run.py
.PHONY: all test bench

tmp/buffers: buffers.mm $(wildcard *.hpp) ../../prover/wire_domains.h $(wildcard $(REF)/*.hpp) $(B3)
	clang++ $(FLAGS) -Wno-unused-function -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK buffers.mm $(B3) -framework Accelerate -framework Metal -framework Foundation -o $@
buffers: tmp/buffers
	./tmp/buffers
.PHONY: buffers

$(B3): $(wildcard ../../third_party/blake3/*.h)
