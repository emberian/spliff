.DEFAULT_GOAL := cpu
.DELETE_ON_ERROR:
include ../blake3-x86.mk

ARCH ?= native
THREADS ?= 24
TRIALS ?= 7
GLSLC ?= glslc
GLSLANG ?= glslangValidator
SPIRV_VAL ?= spirv-val
HEADERS := Makefile $(wildcard src/*.hpp src/q36/*.hpp src/*.inc) ../wire_domains.h
SHADERS := $(addsuffix .spv,SWIZZLE COMMIT COMBINE GRAM FIRST MASKS SECOND FOLD)
PROFILE_FLAGS := -DSPLIFF_Q36 -DSPLIFF_Q36_V6 -Isrc
FLAGS := -O3 -std=c++20 -march=$(ARCH) -mprefer-vector-width=512 -fopenmp -fno-strict-aliasing
.PHONY: all cpu vk run-cpu run-vk compare npu
all: cpu vk compact
cpu: cone-cpu
vk: cone-vk
cone-cpu: src/main.cpp $(HEADERS) $(B3OBJ)
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) $< $(B3OBJ) $(LDFLAGS) -lcrypto -o $@
%.spv: src/kernels.comp
	$(GLSLC) -O --target-env=$(VK_TARGET) -D$* $< -o $@
	$(SPIRV_VAL) --target-env $(VK_TARGET) $@
cone-vk: src/main.cpp $(HEADERS) $(B3OBJ) $(SHADERS)
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) -DVULKAN $< $(B3OBJ) $(LDFLAGS) -lvulkan -lcrypto -o $@
run-cpu: cpu
	bash src/run.sh $(THREADS) cpu cpu $(TRIALS) 3 sha simon
run-vk: vk
	bash src/run.sh $(THREADS) vk vk $(TRIALS) 3 sha simon
compare: vk
	bash src/run.sh $(THREADS) vk all $(TRIALS) 3 sha simon
npu: vk
	OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 NPU_RUNTIME=hrx DEPTH=16384 COL_B=1 python3 -u npu_prove.py 3

VK_TARGET ?= vulkan1.3
ifneq ($(VULKAN_SDK),)
CPPFLAGS += -I$(VULKAN_SDK)/include
LDFLAGS += -L$(VULKAN_SDK)/lib
endif
BLOCK_SHADERS := $(addprefix block-,$(addsuffix .spv,BIN1 SLICE GRAM FOLD MIX HAMMING REDUCE INTERP TRACESHA TRACESIMON TRACEBLAKE TRACEPACK SWIZZLE COMMIT7 COMMIT8 B4INV QFORWARD QMAC QINVERSE DIGITS BITCOL BITROW BITROT BITFOLD AGGREGATE))
OUTER_SHADERS := $(addprefix block-,$(addsuffix .spv,LIFT DUAL NORM AUX SIGNS BRIDGE SIDE CHECKSIDE MERGEROW OPENROW COMBINEZ ROWTABLE FOLDSUM IMGQ EVALQ DIGITROUND DIGITINTERP PACK BANKQ TARGET))
BLOCK_SHADERS += $(OUTER_SHADERS)
$(OUTER_SHADERS): BLOCK_FLAGS := -DOUTER
$(OUTER_SHADERS): src/outer.glsl
block-TRACESHA.spv block-TRACESIMON.spv block-TRACEBLAKE.spv: src/trace.glsl
block-GRAM.spv block-BIN1.spv: src/binary.glsl
block-QMAC.spv block-QFORWARD.spv block-QINVERSE.spv: src/q36.glsl
block-SWIZZLE.spv block-COMMIT7.spv block-COMMIT8.spv block-B4INV.spv: src/b4.glsl
block-%.spv: src/block.comp
	$(GLSLANG) --quiet -V -Os --target-env $(VK_TARGET) $(BLOCK_FLAGS) -D$* $< -o $@
	$(SPIRV_VAL) --target-env $(VK_TARGET) $@
build/cdt.bin: generate_cdt.py
	mkdir -p build
	python3 $< $@ --q36
.PHONY: compact compact-cpu
compact: cone-gpu256 cone-gpu1024 compact-cpu
compact-cpu: cone-host256 cone-host1024 cone-verify256 cone-verify1024
.PHONY: reference
reference: $(foreach k,256 1024,cone-v6-host$(k) cone-v6-gpu$(k) cone-v6-verify$(k))
cone-v6-host%: src/compact.cpp $(HEADERS) $(B3OBJ) | build/cdt.bin
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) $(PROFILE_FLAGS) -DARITY=$* $< $(B3OBJ) $(LDFLAGS) -lcrypto -o $@
cone-v6-gpu%: src/compact.cpp $(HEADERS) $(B3OBJ) $(BLOCK_SHADERS) | build/cdt.bin
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) $(PROFILE_FLAGS) -DARITY=$* -DVULKAN $< $(B3OBJ) $(LDFLAGS) -lvulkan -lcrypto -o $@
.SECONDARY: $(BLOCK_SHADERS)

cone-compat: src/main.cpp $(HEADERS) $(B3OBJ)
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) -DRAW_WIRE_V1 $< $(B3OBJ) $(LDFLAGS) -lcrypto -o $@

.PHONY: bench compat
OUT ?= results/compact
bench: compact
	OMP_NUM_THREADS=$(THREADS) VERIFY_THREADS=$(THREADS) OMP_PLACES=cores OMP_PROC_BIND=close \
	    OMP_WAIT_POLICY=ACTIVE python3 -B benchmark.py $(OUT) --trials $(TRIALS)
compat: cone-compat
	bash src/run.sh $(THREADS) compat cpu 0 0 sha simon
.PHONY: check
cone-test%: src/tests.cpp $(HEADERS) build/linux-cap.hpp $(B3OBJ) | build/cdt.bin
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) $(CAP_FLAGS) $< $(B3OBJ) $(LDFLAGS) -lcrypto -o $@
check: cone-test256 cone-test1024 build/cdt.bin
	OMP_NUM_THREADS=$(THREADS) ./cone-test256
	OMP_NUM_THREADS=$(THREADS) ./cone-test1024
.PHONY: check-wire
check-wire: compact-cpu
	OMP_NUM_THREADS=$(THREADS) OMP_WAIT_POLICY=PASSIVE python3 -B test_wire.py

.PHONY: kat kat-host kat-npu
kat: compact
	OMP_NUM_THREADS=$(THREADS) OMP_WAIT_POLICY=PASSIVE python3 -B crosscheck.py gpu
kat-host: compact-cpu
	OMP_NUM_THREADS=$(THREADS) OMP_WAIT_POLICY=PASSIVE python3 -B crosscheck.py host
kat-npu: compact-cpu
	OMP_NUM_THREADS=$(THREADS) OMP_WAIT_POLICY=PASSIVE python3 -B crosscheck.py npu

.SECONDARY: build/parameters256.o build/parameters1024.o
build/parameters%.bin: src/parameters.cpp $(HEADERS) $(B3OBJ)
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) $(PROFILE_FLAGS) -DARITY=$* $< $(B3OBJ) $(LDFLAGS) -lcrypto -o build/parameters$*
	OMP_NUM_THREADS=4 ./build/parameters$* > $@

build/parameters%.o: src/parameters.S build/parameters%.bin
	$(CC) -DPARAMETERS='"build/parameters$*.bin"' -c $< -o $@

cone-v6-verify%: src/compact.cpp $(HEADERS) $(B3OBJ) build/parameters%.o
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) $(PROFILE_FLAGS) -DARITY=$* -DVERIFIER_ONLY $< build/parameters$*.o $(B3OBJ) $(LDFLAGS) -lcrypto -o $@

.PHONY: tamper
tamper: cone-verify256 cone-verify1024
	@set -e; export OMP_NUM_THREADS=8 OMP_WAIT_POLICY=ACTIVE OMP_PLACES=cores OMP_PROC_BIND=close; \
	for k in 256 1024; do for work in sha16 sha64 simon blake3; do for arm in spliff fastbool; do \
		prefix="$(OUT)/$$k-$$work"; \
		python3 -B ../../scripts/test_proof_tampering.py --samples 8 --multi 4 --tamper-public \
		    --public "$$prefix.public" --proof "$$prefix.$$arm.proof" -- \
		    ./cone-verify$$k check $$work $$arm 0 '{proof}' '{public}'; \
	done; done; done

.PHONY: check-params
build/profile%: src/q36/profile.cpp $(HEADERS) $(B3OBJ) build/linux-cap.hpp
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) $(CAP_FLAGS) $< $(B3OBJ) $(LDFLAGS) -lcrypto -o $@
check-params:
	python3 -B verify_params.py

CAP_SOURCES := $(wildcard src/q36/*.inc) \
               ../../apps/sparkprove-zkml/csrc/cap.cpp ../libspliff/include/spliff/common.hpp \
               ../libspliff/include/spliff/zk_gaussian.hpp
build/linux-cap.hpp: generate_cap.py $(CAP_SOURCES)
	mkdir -p build
	python3 -B $< $@
CAP_FLAGS = $(PROFILE_FLAGS) -DSPLIFF_Q36_CAP -Ibuild -DARITY=$*
cone-host%: src/compact.cpp $(HEADERS) build/linux-cap.hpp $(B3OBJ) | build/cdt.bin
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) $(CAP_FLAGS) $< $(B3OBJ) $(LDFLAGS) -lcrypto -o $@
cone-gpu%: src/compact.cpp $(HEADERS) build/linux-cap.hpp $(B3OBJ) $(BLOCK_SHADERS) | build/cdt.bin
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) $(CAP_FLAGS) -DVULKAN $< $(B3OBJ) $(LDFLAGS) -lvulkan -lcrypto -o $@
build/cap_keys.bin: src/q36/cap_keys.cpp $(HEADERS) build/linux-cap.hpp $(B3OBJ)
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) $(PROFILE_FLAGS) -DSPLIFF_Q36_CAP -Ibuild -DARITY=256 $< $(B3OBJ) $(LDFLAGS) -lcrypto -o build/cap_keys
	OMP_NUM_THREADS=4 ./build/cap_keys > $@
build/cap_keys.o: src/q36/cap_keys.S build/cap_keys.bin
	$(CC) -c $< -o $@
cone-verify%: src/compact.cpp $(HEADERS) build/linux-cap.hpp $(B3OBJ) build/parameters%.o build/cap_keys.o
	$(CXX) $(CPPFLAGS) $(FLAGS) $(CXXFLAGS) $(CAP_FLAGS) -DVERIFIER_ONLY $< build/parameters$*.o build/cap_keys.o $(B3OBJ) $(LDFLAGS) -lcrypto -o $@
