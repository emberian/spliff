all: stream stream-verify
export PYTHONDONTWRITEBYTECODE := 1
LIB := ../../prover/libspliff
FLAGS := -DSPLIFF_B4_NEON -std=c++20 -O3 -mcpu=native -fno-strict-aliasing -Wall -Wextra -Wno-unused-parameter -isystem $(LIB)/include
B3 := tmp/blake3.o tmp/blake3_neon.o tmp/blake3_portable.o tmp/blake3_dispatch.o
HEADERS := $(wildcard *.hpp $(LIB)/include/spliff/*.hpp) ../../prover/wire_domains.h Makefile

tmp/blake3_neon.o: $(LIB)/b4_xof_neon.c ../../third_party/blake3/blake3_neon.c $(wildcard ../../third_party/blake3/*.h) | tmp
	clang -O3 -mcpu=native -DBLAKE3_USE_NEON=1 -c $< -o $@
tmp/%.o: ../../third_party/blake3/%.c $(wildcard ../../third_party/blake3/*.h) | tmp
	clang -O3 -mcpu=native -DBLAKE3_USE_NEON=1 -c $< -o $@
tmp:
	mkdir -p tmp

stream: FLAGS += -fobjc-arc -DSPLIFF_ENABLE_METAL -DSPLIFF_HAS_ACCELERATE_LINK -DACCELERATE_NEW_LAPACK -framework Accelerate -framework Foundation -framework Metal
stream-verify: FLAGS += -DCHECK_ONLY
stream stream-verify: main.mm $(HEADERS) $(B3)
	clang++ $(FLAGS) $< $(B3) -o $@

.PHONY: all test test-epochs clean
test: all
	python3 -B check_root.py
test-epochs: stream
	./stream --check-trace sha 262144
	./stream --check-epochs sha 262144
clean:
	rm -f stream stream-verify $(B3)
