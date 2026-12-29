.DEFAULT_GOAL := all
.DELETE_ON_ERROR:
ifeq ($(shell uname -m),arm64)
B3 := ../../third_party/blake3
B3OBJ := blake3.o blake3_dispatch.o blake3_portable.o blake3_neon.o
%.o: $(B3)/%.c $(wildcard $(B3)/*.h)
	$(CC) -O3 $(CFLAGS) -c $< -o $@
ifeq ($(shell uname -s),Darwin)
ifeq ($(origin CXX),default)
CXX := $(shell ls /opt/homebrew/bin/g++-[0-9]* | tail -1)
endif
endif
else
include ../blake3-x86.mk
endif

ifneq ($(shell uname -s),Darwin)
MATRIX_LIB := -lcrypto
endif
compact_matrix.o: compact_matrix.c
	$(CC) -O3 $(CPPFLAGS) $(CFLAGS) -c $< -o $@
NVCC ?= nvcc
ARCH ?= 75
HEADERS := $(wildcard *.hpp) ../wire_domains.h ../streaming-low-ram/cdt.hpp
RANK ?= 7
CPPFLAGS += -DSPLIFF_CUDA_RANK=$(RANK)
HOST := -march=native -fopenmp -fno-strict-aliasing
.PHONY: all reproduce
all: verify prover
inner: inner.cpp $(HEADERS) $(B3OBJ)
	$(CXX) $(CPPFLAGS) -O3 -std=c++20 $(HOST) $(CXXFLAGS) $< $(B3OBJ) $(LDFLAGS) -o $@
verify compact_test: %: %.cpp $(HEADERS) $(B3OBJ) compact_matrix.o
	$(CXX) $(CPPFLAGS) -O3 -std=c++20 $(HOST) $(CXXFLAGS) $< $(B3OBJ) compact_matrix.o $(LDFLAGS) $(MATRIX_LIB) -o $@
reference: NVFLAGS += -DREFERENCE_IO
prover reference: prover.cu $(HEADERS) $(wildcard *.cuh) $(B3OBJ) compact_matrix.o
	$(NVCC) $(CPPFLAGS) -O3 -arch=sm_$(ARCH) -std=c++20 $(NVFLAGS) -Xcompiler=-march=native,-fopenmp,-fno-strict-aliasing --expt-relaxed-constexpr $< $(B3OBJ) compact_matrix.o $(MATRIX_LIB) -lcublasLt -lcublas -o $@
reproduce: all reference inner
	bash reproduce.sh
