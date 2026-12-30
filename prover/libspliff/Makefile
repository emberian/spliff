UNAME_S  := $(shell uname -s)
CXX      ?= clang++
CC       ?= clang
B3_DIR   := ../../third_party/blake3
HDRS     := $(wildcard include/spliff/*.hpp)

ifeq ($(UNAME_S),Darwin)
CXXFLAGS := -std=c++20 -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter -Iinclude -I.. -I$(B3_DIR)
CFLAGS   := -O3 -mcpu=native -I$(B3_DIR)
OBJCXXFLAGS := $(CXXFLAGS) -DSPLIFF_ENABLE_METAL -DSPLIFF_HAS_ACCELERATE_LINK -DACCELERATE_NEW_LAPACK -fobjc-arc
LDFLAGS_METAL := -framework Metal -framework Foundation -framework Accelerate
B3_OBJS  := build/blake3.o build/blake3_dispatch.o build/blake3_portable.o build/blake3_neon.o
PROVE_SRC_PRE  :=
PROVE_SRC_POST :=
else
CXXFLAGS := -std=c++20 -O3 -march=native -pthread -Wall -Wextra -Wno-unused-parameter -Iinclude -I.. -I$(B3_DIR)
CFLAGS   := -O3 -march=native -I$(B3_DIR)
OBJCXXFLAGS := $(CXXFLAGS)
LDFLAGS_METAL :=
B3_OBJS  := build/blake3.o build/blake3_dispatch.o build/blake3_portable.o $(patsubst $(B3_DIR)/%.S,build/%.o,$(wildcard $(B3_DIR)/*.S))
PROVE_SRC_PRE  := -x c++
PROVE_SRC_POST := -x none
endif

.PHONY: all clean

all: spliff_verify spliff_prove

build:
	@mkdir -p build

build/%.o: $(B3_DIR)/%.c $(wildcard $(B3_DIR)/*.h) | build
	$(CC) $(CFLAGS) -c $< -o $@

build/%.o: $(B3_DIR)/%.S $(wildcard $(B3_DIR)/*.h) | build
	$(CC) -I$(B3_DIR) -c $< -o $@

spliff_verify: spliff_verify.cpp $(HDRS) $(B3_OBJS)
	$(CXX) $(CXXFLAGS) spliff_verify.cpp $(B3_OBJS) -o $@

spliff_prove: spliff_prove.mm $(HDRS) $(B3_OBJS) kernels.metal
	$(CXX) $(OBJCXXFLAGS) $(PROVE_SRC_PRE) spliff_prove.mm $(PROVE_SRC_POST) $(B3_OBJS) $(LDFLAGS_METAL) -o $@

clean:
	rm -rf build spliff_verify spliff_prove
