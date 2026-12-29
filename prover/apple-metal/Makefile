export TMPDIR := $(CURDIR)/tmp
export CLANG_MODULE_CACHE_PATH := $(CURDIR)/tmp/modules
FLAGS=-O3 -mcpu=native -Wall -Wextra -fno-strict-aliasing -g0
B3=blake3.o blake3_neon.o blake3_portable.o blake3_dispatch.o
.PHONY: all reproduce
all: bench
reproduce:
	bash reproduce.sh 5
bench: main.mm $(wildcard *.hpp) ../../prover/wire_domains.h $(B3) original.a
	clang++ $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK main.mm $(B3) original.a -framework Accelerate -framework Metal -framework Foundation -o $@
original.a: original/*.rs | tmp
	rustc --crate-type staticlib --edition 2021 -C target-cpu=native -C opt-level=3 -C panic=abort -C codegen-units=1 original/ffi.rs -o original.a
%.o: ../../third_party/blake3/%.c | tmp
	clang $(FLAGS) -DBLAKE3_USE_NEON=1 -c $< -o $@
tmp:
	mkdir -p tmp
literal: literal.mm $(wildcard *.hpp) ../../prover/wire_domains.h $(B3) original.a
	clang++ $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK literal.mm $(B3) original.a -framework Accelerate -framework Metal -framework Foundation -o $@

$(B3): $(wildcard ../../third_party/blake3/*.h)
