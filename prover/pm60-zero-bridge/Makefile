CXXFLAGS := -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -I../../third_party/blake3
all: pm60 verifier
.PHONY: all smoke
smoke: pm60 verifier check
	python3 -B security_pm60.py
	./check
	python3 -B smoke.py
include ../blake3-x86.mk
HEADERS := $(wildcard *.hpp *.h)
check: test.cpp $(HEADERS) $(B3OBJ)
	$(CXX) $(CXXFLAGS) test.cpp $(B3OBJ) -o $@
pm60: main.cpp $(HEADERS) $(B3OBJ)
	$(CXX) $(CXXFLAGS) main.cpp $(B3OBJ) -o $@

CUDA_INC ?= /usr/local/cuda/include
CUDA_LIB ?= /usr/local/cuda/lib64/stubs
tensor.cubin: tensor.cu
	nvcc -arch=sm_86 -O3 --cubin $< -o $@
cuda cuda-check: cuda.cpp $(HEADERS) $(B3OBJ) test.cpp main.cpp
	$(CXX) $(CXXFLAGS) -DUSE_GPU -I"$(CUDA_INC)" $(if $(filter cuda,$@),main.cpp,test.cpp) cuda.cpp $(B3OBJ) -L$(CUDA_LIB) -lcuda -o $@

GLSLANG ?= glslangValidator
commit.spv binary.spv: pm60.glsl
	$(GLSLANG) -V --target-env vulkan1.3 -S comp $(if $(filter commit.spv,$@),-DCOMMIT) $< -o $@
	spirv-val --target-env vulkan1.3 $@
vk vk-check: vulkan.cpp $(HEADERS) $(B3OBJ) test.cpp main.cpp commit.spv binary.spv
	$(CXX) $(CXXFLAGS) -Wno-missing-field-initializers -DUSE_GPU $(if $(filter vk,$@),main.cpp,test.cpp) vulkan.cpp $(B3OBJ) -l:libvulkan.so.1 -o $@

verifier: verifier.c field.h verify.h $(B3OBJ)
	$(CC) -std=gnu11 -O3 -march=native -I$(B3) $< $(B3OBJ) -o $@
CLANG ?= clang
B3SRC := $(addprefix $(B3)/,blake3.c blake3_dispatch.c blake3_portable.c)
verifier.wasm: verifier.c field.h verify.h freestanding/* $(B3SRC)
	$(CLANG) --target=wasm32 -std=c11 -ffreestanding -fno-builtin -nostdlib -O3 -msimd128 \
	  -Ifreestanding -I$(B3) -DBLAKE3_ATOMICS=0 -Wl,--no-entry,--export-memory,-z,stack-size=262144 \
	  verifier.c $(B3SRC) -o $@
