# Shared x86-64 rules for the four receipt frontends. Treat .mm as C++
# only for the source input so that the linker still sees object files.
export PYTHONDONTWRITEBYTECODE := 1
CC := clang
CXX := clang++
LIB := ../../prover/libspliff
B3 := ../../third_party/blake3
FLAGS := -O3 -march=native -pthread -fno-strict-aliasing -Wall -Wextra
CXXFLAGS := $(FLAGS) -std=c++20 -isystem $(LIB)/include -I../receipts
POOL := ../semvm-contracts/fixed_pool.hpp
HEADERS := $(wildcard *.hpp ../receipts/*.hpp $(LIB)/include/spliff/*.hpp) \
           ../../prover/wire_domains.h \
           Makefile ../semvm-contracts/linux.mk ../semvm-contracts/cpu.hpp
MODE_DIR ?= build
PROVER ?= prove
SOURCE ?= main.mm
CHECKER ?= verify
CHECK_SOURCE ?= verify.cpp
OBJ := $(addprefix $(MODE_DIR)/,blake3.o blake3_dispatch.o blake3_portable.o \
       $(addprefix blake3_,$(addsuffix _x86-64_unix.o,sse2 sse41 avx2 avx512)))

.PHONY: all clean
all: $(PROVER) $(CHECKER)

$(MODE_DIR):
	mkdir -p $@
$(MODE_DIR)/%.o: $(B3)/%.c $(wildcard $(B3)/*.h) | $(MODE_DIR)
	$(CC) $(FLAGS) -c $< -o $@
$(MODE_DIR)/%.o: $(B3)/%.S | $(MODE_DIR)
	$(CC) -c $< -o $@

ifneq ($(strip $(CONES)),)
OBJ += build/cones.o
build/cones.o: $(CONES) Makefile ../semvm-contracts/linux.mk | build
	@printf '.section .rodata\n' > build/cones.S
	@for f in $(CONES); do n=$$(basename "$$f" .cone); \
	  printf '.globl %s, %s_end\n%s:\n.incbin "%s"\n%s_end:\n' "$$n" "$$n" "$$n" "$$f" "$$n" >> build/cones.S; done
	@printf '.section .note.GNU-stack,"",@progbits\n' >> build/cones.S
	$(CC) -c build/cones.S -o $@
EXTRA_CLEAN += build/cones.S
endif

$(PROVER): $(SOURCE) $(HEADERS) $(POOL) $(OBJ)
	$(CXX) $(CXXFLAGS) -include $(POOL) -x c++ $< -x none $(OBJ) $(LDLIBS) -o $@
$(CHECKER): $(CHECK_SOURCE) $(HEADERS) $(OBJ)
	$(CXX) $(CXXFLAGS) -x c++ $< -x none $(OBJ) $(LDLIBS) -o $@
clean:
	$(RM) $(PROVER) $(CHECKER) $(OBJ) $(EXTRA_CLEAN)
