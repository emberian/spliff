all: aggregate
export PYTHONDONTWRITEBYTECODE := 1
UNAME_S := $(shell uname -s)
CXX ?= clang++
CC ?= clang
LIB := ../../prover/libspliff
HEADERS := $(wildcard *.hpp $(LIB)/include/spliff/*.hpp) ../../prover/wire_domains.h Makefile

ifeq ($(UNAME_S),Darwin)
FLAGS := -DSPLIFF_B4_NEON -std=c++20 -O3 -mcpu=native -fno-strict-aliasing -Wall -Wextra -Wno-unused-parameter -isystem $(LIB)/include
B3 := tmp/blake3.o tmp/blake3_neon.o tmp/blake3_portable.o tmp/blake3_dispatch.o
OBJC_PRE := -fobjc-arc
OBJC_POST :=
ACCEL_METAL_FLAGS := -DSPLIFF_HAS_ACCELERATE_LINK -DACCELERATE_NEW_LAPACK -framework Accelerate -DSPLIFF_ENABLE_METAL -framework Metal -framework Foundation
OPENSSL ?= /opt/homebrew/opt/openssl@3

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
ACCEL_METAL_FLAGS :=
OPENSSL ?= /usr

tmp/%.o: $(B3_DIR)/%.c $(wildcard $(B3_DIR)/*.h) | tmp
	$(CC) -O3 -march=native -c $< -o $@
tmp/%.o: $(B3_DIR)/%.S $(wildcard $(B3_DIR)/*.h) | tmp
	$(CC) -c $< -o $@
endif

tmp:
	mkdir -p tmp

.PHONY: all aggregate test test-aggregate clean interop
aggregate: tmp/pq_prove tmp/pq_verify
tmp/pq_verify: FLAGS += -DCHECK_ONLY
tmp/pq_prove tmp/test_metal tmp/test_epochs tmp/test_tiles: FLAGS += $(ACCEL_METAL_FLAGS)
tmp/pq_prove tmp/pq_verify: aggregate.mm $(HEADERS) $(B3)
	$(CXX) $(FLAGS) $(OBJC_PRE) $< $(OBJC_POST) $(B3) -o $@

test test-aggregate: aggregate tmp/test_bands tmp/test_shared
	./tmp/test_bands
	./tmp/test_shared
	python3 -B check_aggregate.py --hash-test

interop: tmp/interop
	./tmp/interop
tmp/interop: interop.mm $(HEADERS) $(B3)
	$(CXX) $(FLAGS) -I$(OPENSSL)/include -L$(OPENSSL)/lib $(OBJC_PRE) $< $(OBJC_POST) $(B3) -lcrypto -o $@
tmp/test_adjoint tmp/test_tiles tmp/test_bands tmp/test_shared tmp/test_metal tmp/test_epochs: tmp/%: %.mm $(HEADERS) $(B3)
	$(CXX) $(FLAGS) $(OBJC_PRE) $< $(OBJC_POST) $(B3) -o $@
clean:
	rm -f tmp/pq_prove tmp/pq_verify tmp/interop tmp/test_adjoint tmp/test_tiles tmp/test_bands tmp/test_shared tmp/test_metal tmp/test_epochs $(B3)
