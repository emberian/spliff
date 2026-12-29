export TMPDIR := $(CURDIR)/tmp
export CLANG_MODULE_CACHE_PATH := $(CURDIR)/tmp/modules
export PYTHONDONTWRITEBYTECODE := 1
REF := ../../prover/apple-metal
FLAGS := -O3 -mcpu=native -Wall -Wextra -fno-strict-aliasing -g0
B3 := tmp/blake3.o tmp/blake3_neon.o tmp/blake3_portable.o tmp/blake3_dispatch.o

all: suite kernels.metal
suite: main.mm $(wildcard *.hpp) ../../prover/wire_domains.h $(wildcard $(REF)/*.hpp) $(B3) $(REF)/original.a
	clang++ $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK -I$(REF) $< $(B3) $(REF)/original.a -framework Accelerate -framework Metal -framework Foundation -o tmp/$@
	mv tmp/$@ $@
tmp/%.o: ../../third_party/blake3/%.c ../../third_party/blake3/blake3.h | tmp
	clang $(FLAGS) -DBLAKE3_USE_NEON=1 -c $< -o $@
kernels.metal: $(REF)/kernels.metal shares.metal
	cat $^ > $@
tmp:
	mkdir -p $@
.PHONY: all

replay: all $(REF)/bench
	python3 -B replay.py
	python3 -B tables.py
.PHONY: replay

$(B3): $(wildcard ../../third_party/blake3/*.h)

$(REF)/original.a: $(wildcard $(REF)/original/*.rs)
	$(MAKE) -C $(REF) original.a
$(REF)/bench: $(REF)/original.a $(wildcard $(REF)/*.hpp) $(REF)/main.mm
	$(MAKE) -C $(REF) bench
