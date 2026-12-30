MODE_DIR := tmp
MODE_TARGETS := wordcone check test
check: CXXFLAGS += -DCHECK_ONLY
ifeq ($(shell uname -s),Darwin)
all: wordcone check
export PYTHONDONTWRITEBYTECODE := 1
LIB := ../../prover/libspliff
CXXFLAGS := -std=c++20 -O3 -mcpu=native -fno-strict-aliasing -Wall -Wextra -Wno-unused-parameter -isystem $(LIB)/include
B3 := tmp/blake3.o tmp/blake3_neon.o tmp/blake3_portable.o tmp/blake3_dispatch.o
HEADERS := ../../prover/apple-metal/bit_planes.hpp $(wildcard *.hpp $(LIB)/include/spliff/*.hpp) ../../prover/wire_domains.h Makefile

tmp/%.o: ../../third_party/blake3/%.c $(wildcard ../../third_party/blake3/*.h) | tmp
	clang -O3 -mcpu=native -DBLAKE3_USE_NEON=1 -c $< -o $@
tmp:
	mkdir -p tmp

wordcone: CXXFLAGS += -DSPLIFF_ENABLE_METAL -framework Metal -framework Foundation
wordcone check: main.mm $(HEADERS) $(B3)
	clang++ $(CXXFLAGS) -fobjc-arc $< $(B3) -o $@
test: test.mm $(HEADERS) $(B3)
	clang++ $(CXXFLAGS) $< $(B3) -o $@
.PHONY: all clean
clean:
	rm -f wordcone check test $(B3) $(EXTRA_CLEAN)

else
PROVER := wordcone
CHECKER := check
CHECK_SOURCE := main.mm
EXTRA_CLEAN := test
LDLIBS := -lcrypto
include linux.mk
test: test.mm $(HEADERS) $(POOL) $(OBJ)
	$(CXX) $(CXXFLAGS) -include $(POOL) -x c++ $< -x none $(OBJ) $(LDLIBS) -o $@
endif

.PHONY: smoke tamper trace
smoke: all test
	python3 -B check_receipt.py
tamper: all test
	python3 -B check_receipt.py --tamper
trace: test
	./test
	for lanes in 8 16 32 64 128 256 512; do ./test trace core $$lanes || exit 1; done
	./test trace sem 64
	./test trace evm 8
	./test trace evm 32
	./test spl-packing
	if test -n "$$SPL_TOKEN_ELF"; then ./test trace spl 256; fi

include ../../prover/apple-metal/build_mode.mk
