all: wordcone check
export PYTHONDONTWRITEBYTECODE := 1
LIB := ../../prover/libspliff
FLAGS := -std=c++20 -O3 -mcpu=native -fno-strict-aliasing -Wall -Wextra -Wno-unused-parameter -isystem $(LIB)/include
B3 := tmp/blake3.o tmp/blake3_neon.o tmp/blake3_portable.o tmp/blake3_dispatch.o
HEADERS := $(wildcard *.hpp $(LIB)/include/spliff/*.hpp) ../../prover/wire_domains.h Makefile

tmp/%.o: ../../third_party/blake3/%.c $(wildcard ../../third_party/blake3/*.h) | tmp
	clang -O3 -mcpu=native -DBLAKE3_USE_NEON=1 -c $< -o $@
tmp:
	mkdir -p tmp

check: FLAGS += -DCHECK_ONLY
wordcone: FLAGS += -DSPLIFF_ENABLE_METAL -framework Metal -framework Foundation
wordcone check: main.mm $(HEADERS) $(B3)
	clang++ $(FLAGS) -fobjc-arc $< $(B3) -o $@
test: test.mm $(HEADERS) $(B3)
	clang++ $(FLAGS) $< $(B3) -o $@
.PHONY: all clean
clean:
	rm -f wordcone check test $(B3)

.PHONY: smoke
smoke: all test
	python3 -B check_receipt.py
