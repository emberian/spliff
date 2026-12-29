.DEFAULT_GOAL := all
.DELETE_ON_ERROR:
include ../blake3-x86.mk

NVCC ?= nvcc
ARCH ?= 75
HEADERS := $(wildcard *.hpp) ../wire_domains.h
HOST := -march=native -fopenmp -fno-strict-aliasing
.PHONY: all reproduce
all: verify prover
verify inner: %: %.cpp $(HEADERS) $(B3OBJ)
	$(CXX) $(CPPFLAGS) -O3 -std=c++20 $(HOST) $(CXXFLAGS) $< $(B3OBJ) $(LDFLAGS) -o $@
reference: NVFLAGS += -DREFERENCE_IO
prover reference: prover.cu $(HEADERS) $(wildcard *.cuh) $(B3OBJ)
	$(NVCC) -O3 -arch=sm_$(ARCH) -std=c++20 $(NVFLAGS) -Xcompiler=-march=native,-fopenmp,-fno-strict-aliasing --expt-relaxed-constexpr $< $(B3OBJ) -lcublasLt -lcublas -o $@
reproduce: all reference inner
	bash reproduce.sh
