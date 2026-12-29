.DEFAULT_GOAL := cpu
.DELETE_ON_ERROR:
include ../blake3-x86.mk

ARCH ?= native
THREADS ?= 24
TRIALS ?= 8
GLSLC ?= glslc
SPIRV_VAL ?= spirv-val
HEADERS := $(wildcard src/*.hpp src/*.inc) ../wire_domains.h
SHADERS := $(addsuffix .spv,SWIZZLE COMMIT COMBINE GRAM FIRST MASKS SECOND FOLD)
FLAGS := -O3 -std=c++20 -march=$(ARCH) -mprefer-vector-width=512 -fopenmp -fno-strict-aliasing
.PHONY: all cpu vk run-cpu run-vk compare npu
all: cpu vk
cpu: cone-cpu
vk: cone-vk
cone-cpu: src/main.cpp $(HEADERS) $(B3OBJ)
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) $< $(B3OBJ) $(LDFLAGS) -o $@
%.spv: src/kernels.comp
	$(GLSLC) -O --target-env=vulkan1.4 -D$* $< -o $@
	$(SPIRV_VAL) --target-env vulkan1.4 $@
cone-vk: src/main.cpp $(HEADERS) $(B3OBJ) $(SHADERS)
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) -DVULKAN $< $(B3OBJ) $(LDFLAGS) -lvulkan -o $@
run-cpu: cpu
	bash src/run.sh $(THREADS) cpu cpu $(TRIALS) 3 sha simon
run-vk: vk
	bash src/run.sh $(THREADS) vk vk $(TRIALS) 3 sha simon
compare: vk
	bash src/run.sh $(THREADS) vk all $(TRIALS) 3 sha simon
npu: vk
	OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 NPU_RUNTIME=hrx DEPTH=16384 COL_B=1 python3 -u npu_prove.py 3
