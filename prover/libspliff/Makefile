CXX      := clang++
CC       := clang
CXXFLAGS := -std=c++20 -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter -Iinclude -I.. -I../../third_party/blake3
CFLAGS   := -O3 -mcpu=native -I../../third_party/blake3
OBJCXXFLAGS := $(CXXFLAGS) -DSPLIFF_ENABLE_METAL -DSPLIFF_HAS_ACCELERATE_LINK -DACCELERATE_NEW_LAPACK -fobjc-arc
LDFLAGS_METAL := -framework Metal -framework Foundation -framework Accelerate

B3_DIR   := ../../third_party/blake3
B3_OBJS  := build/blake3.o build/blake3_dispatch.o build/blake3_portable.o build/blake3_neon.o
HDRS     := $(wildcard include/spliff/*.hpp)

.PHONY: all clean

all: spliff_verify spliff_prove

build:
	@mkdir -p build

build/blake3.o: $(B3_DIR)/blake3.c | build
	$(CC) $(CFLAGS) -c $< -o $@

build/blake3_dispatch.o: $(B3_DIR)/blake3_dispatch.c | build
	$(CC) $(CFLAGS) -c $< -o $@

build/blake3_portable.o: $(B3_DIR)/blake3_portable.c | build
	$(CC) $(CFLAGS) -c $< -o $@

build/blake3_neon.o: $(B3_DIR)/blake3_neon.c | build
	$(CC) $(CFLAGS) -c $< -o $@

spliff_verify: spliff_verify.cpp $(HDRS) $(B3_OBJS)
	$(CXX) $(CXXFLAGS) spliff_verify.cpp $(B3_OBJS) -o $@

spliff_prove: spliff_prove.mm $(HDRS) $(B3_OBJS) kernels.metal
	$(CXX) $(OBJCXXFLAGS) spliff_prove.mm $(B3_OBJS) $(LDFLAGS_METAL) -o $@

clean:
	rm -rf build spliff_verify spliff_prove
