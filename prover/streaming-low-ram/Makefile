all: stream stream-verify
export PYTHONDONTWRITEBYTECODE := 1
UNAME_S := $(shell uname -s)
CXX ?= clang++
CC ?= clang
LIB := ../libspliff
HEADERS := $(wildcard *.hpp $(LIB)/include/spliff/*.hpp) ../wire_domains.h Makefile

ifeq ($(UNAME_S),Darwin)
FLAGS := -DSPLIFF_B4_NEON -std=c++20 -O3 -mcpu=native -fno-strict-aliasing -Wall -Wextra -Wno-unused-parameter -isystem $(LIB)/include
B3 := tmp/blake3.o tmp/blake3_neon.o tmp/blake3_portable.o tmp/blake3_dispatch.o
OBJC_PRE :=
OBJC_POST :=
PROVER_PLATFORM_FLAGS := -fobjc-arc -DSPLIFF_ENABLE_METAL -DSPLIFF_HAS_ACCELERATE_LINK -DACCELERATE_NEW_LAPACK -framework Accelerate -framework Foundation -framework Metal

tmp/blake3_neon.o: $(LIB)/b4_xof_neon.c ../../third_party/blake3/blake3_neon.c $(wildcard ../../third_party/blake3/*.h) | tmp
	$(CC) -O3 -mcpu=native -DBLAKE3_USE_NEON=1 -c $< -o $@
tmp/%.o: ../../third_party/blake3/%.c $(wildcard ../../third_party/blake3/*.h) | tmp
	$(CC) -O3 -mcpu=native -DBLAKE3_USE_NEON=1 -c $< -o $@
else
FLAGS := -std=c++20 -O3 -march=native -pthread -fno-strict-aliasing -Wall -Wextra -Wno-unused-parameter -isystem $(LIB)/include
B3_DIR := ../../third_party/blake3
B3 := tmp/blake3.o tmp/blake3_dispatch.o tmp/blake3_portable.o $(patsubst $(B3_DIR)/%.S,tmp/%.o,$(wildcard $(B3_DIR)/*.S))
OBJC_PRE := -x c++
OBJC_POST := -x none
PROVER_PLATFORM_FLAGS :=

tmp/%.o: $(B3_DIR)/%.c $(wildcard $(B3_DIR)/*.h) | tmp
	$(CC) -O3 -march=native -c $< -o $@
tmp/%.o: $(B3_DIR)/%.S $(wildcard $(B3_DIR)/*.h) | tmp
	$(CC) -c $< -o $@
endif

tmp:
	mkdir -p tmp

stream: FLAGS += $(PROVER_PLATFORM_FLAGS)
stream-verify: FLAGS += -DCHECK_ONLY
stream stream-verify: main.mm $(HEADERS) $(B3)
	$(CXX) $(FLAGS) $(OBJC_PRE) $< $(OBJC_POST) $(B3) -o $@

.PHONY: all test test-epochs clean
test: all
	python3 -B check_root.py
test-epochs: stream
	./stream --check-trace sha 262144
	./stream --check-epochs sha 262144
clean:
	rm -f stream stream-verify $(B3)
