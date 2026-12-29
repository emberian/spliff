export PYTHONDONTWRITEBYTECODE := 1
LIB := ../../prover/libspliff
B3 := ../../third_party/blake3
HEADERS := $(wildcard *.hpp ../receipts/*.hpp $(LIB)/include/spliff/*.hpp) ../../prover/wire_domains.h
OBJ := $(addprefix build/,blake3.o blake3_dispatch.o blake3_portable.o blake3_neon.o)
CXX := clang++
FLAGS := -O3 -mcpu=native -fno-strict-aliasing -Wall -Wextra
CXXFLAGS := $(FLAGS) -std=c++20 -isystem $(LIB)/include -I../receipts
METAL := -DSPLIFF_ENABLE_METAL -fobjc-arc -framework Metal -framework Foundation
PROVER ?= prove
SOURCE ?= main.mm
.PHONY: all clean test tamper
all: $(PROVER) verify

build:
	mkdir -p $@
build/%.o: $(B3)/%.c $(wildcard $(B3)/*.h) | build
	clang $(FLAGS) -DBLAKE3_USE_NEON=1 -c $< -o $@
build/cones.o: $(CONES) Makefile ../receipts/app.mk | build
	@printf '.section __TEXT,__const\n' > build/cones.S
	@for f in $(CONES); do n=$$(basename "$$f" .cone); \
	  printf '.globl _%s, _%s_end\n_%s:\n.incbin "%s"\n_%s_end:\n' "$$n" "$$n" "$$n" "$$f" "$$n" >> build/cones.S; done
	clang -c build/cones.S -o $@
ifneq ($(strip $(CONES)),)
OBJ += build/cones.o
endif
$(PROVER): $(SOURCE) $(HEADERS) $(OBJ) $(LIB)/kernels.metal Makefile ../receipts/app.mk
	$(CXX) $(CXXFLAGS) $(METAL) $< $(OBJ) -o $@
verify: verify.cpp $(HEADERS) $(OBJ) Makefile ../receipts/app.mk
	$(CXX) $(CXXFLAGS) $< $(OBJ) -o $@
clean:
	$(RM) $(PROVER) verify $(OBJ) build/cones.S $(EXTRA_CLEAN)
