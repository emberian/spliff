export TMPDIR := $(CURDIR)/tmp
export CLANG_MODULE_CACHE_PATH := $(CURDIR)/tmp/modules
FLAGS = -O3 -mcpu=native -Wall -Wextra -fno-strict-aliasing -g0
B3 = tmp/blake3.o tmp/blake3_neon.o tmp/blake3_portable.o tmp/blake3_dispatch.o
all: wordcone check
wordcone check: main.mm $(wildcard *.hpp) ../../prover/wire_domains.h $(B3)
	clang++ $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK $(if $(filter check,$@),-DCHECKER_ONLY,) main.mm $(B3) -framework Accelerate -framework Metal -framework Foundation -o $@
tmp/%.o: ../../third_party/blake3/%.c ../../third_party/blake3/*.h | tmp
	clang $(FLAGS) -DBLAKE3_USE_NEON=1 -c $< -o $@
tmp:
	mkdir -p tmp
test: test.mm $(wildcard *.hpp) ../../prover/wire_domains.h $(B3)
	clang++ $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK test.mm $(B3) -framework Accelerate -framework Metal -framework Foundation -o $@

$(B3): $(wildcard ../../third_party/blake3/*.h)
