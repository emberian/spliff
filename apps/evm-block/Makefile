.DEFAULT_GOAL := all
.DELETE_ON_ERROR:
.PHONY: all verifier prover test test-layout test-cascade test-mainnet emit clean

BUILD_DIR ?= /tmp/spliff-evm-block-build
BIN_DIR   := $(BUILD_DIR)/bin
OBJ_DIR   := $(BUILD_DIR)/obj

CXX       ?= clang++
CC        ?= clang
GMP       ?= $(shell brew --prefix gmp 2>/dev/null || echo /opt/homebrew)
GO        ?= $(shell command -v go >/dev/null 2>&1 && go version >/dev/null 2>&1 && echo go || ls -1 $(HOME)/.goenv/versions/*/bin/go 2>/dev/null | sort -V | tail -n 1)

export GOTELEMETRY := off
export PYTHONDONTWRITEBYTECODE := 1

COMMON_WARN := -Wall -Wextra -Werror
CPP_INC     := -Icpp -I../../prover/libspliff/include -I../../third_party/blake3
B3_OBJS     := $(addprefix $(OBJ_DIR)/,blake3.o blake3_dispatch.o blake3_portable.o)
CPP_HDRS    := $(wildcard cpp/*.hpp ../../prover/libspliff/include/spliff/*.hpp) ../../prover/wire_domains.h

ifeq ($(shell uname -s),Darwin)
COMMON_WARN += -Wno-deprecated-literal-operator
OPT_FLAGS   := -O3 -mcpu=native
B3_OBJS     += $(OBJ_DIR)/blake3_neon.o
B3_FLAGS    := -DBLAKE3_USE_NEON=1
PROVER_FLAGS := -fobjc-arc -isystem $(GMP)/include
PROVER_LIBS := -L$(GMP)/lib -lgmpxx -lgmp -framework Accelerate -framework Metal -framework Foundation
GO_LIBS := -framework CoreFoundation -framework Security
LAYOUT_ARGS := ../../prover/libspliff/kernels.metal
else ifeq ($(CUDA_WIN64),1)
# GCC 13 diagnoses std::vector's three-way comparison in libstdc++.
ifneq ($(filter 13%,$(shell $(CXX) -dumpversion)),)
COMMON_WARN += -Wno-stringop-overread
endif
OPT_FLAGS := -O3 -mavx2 -maes -mpopcnt -mbmi2 -fopenmp -DOSAKA_CUDA -DGMP_STATICLIB
CPP_INC += -I$(OBJ_DIR) -I../../prover -I$(GMP)/include
CPP_HDRS += $(OBJ_DIR)/stage1_x86.hpp $(wildcard cpp/cuda/*.hpp)
B3_FLAGS := -DBLAKE3_NO_SSE2 -DBLAKE3_NO_SSE41 -DBLAKE3_NO_AVX2 -DBLAKE3_NO_AVX512
PROVER_FLAGS := -x c++
END_LANG := -x none
PROVER_LIBS := -static -L$(GMP)/lib -lgmpxx -lgmp -lbcrypt $(OBJ_DIR)/osaka.lib -Wl,--stack,33554432
GO_LIBS := -lws2_32 -lwinmm -lntdll -liphlpapi -luserenv
VERIFY_LIBS := -static -lbcrypt -Wl,--stack,33554432
DLLTOOL ?= x86_64-w64-mingw32-dlltool
CPP_HDRS += $(OBJ_DIR)/osaka.lib
$(OBJ_DIR)/osaka.lib: cpp/cuda/osaka.def | $(OBJ_DIR)
	$(DLLTOOL) -d $< -l $@
else
OPT_FLAGS := -O3 -march=native -fopenmp
CPP_INC += -I$(OBJ_DIR) -I../../prover
CPP_HDRS += $(OBJ_DIR)/stage1_x86.hpp
B3_OBJS += $(addprefix $(OBJ_DIR)/blake3_,$(addsuffix _x86-64_unix.o,sse2 sse41 avx2 avx512))
PROVER_FLAGS := -x c++
END_LANG := -x none
PROVER_LIBS := -lgmpxx -lgmp
endif

all: $(BIN_DIR)/verify_evm_block $(BIN_DIR)/test_forgery $(BIN_DIR)/prove_evm_block

verifier: $(BIN_DIR)/verify_evm_block $(BIN_DIR)/test_forgery

prover: $(BIN_DIR)/prove_evm_block

$(BUILD_DIR) $(OBJ_DIR) $(BIN_DIR):
	mkdir -p $@

$(OBJ_DIR)/%.o: ../../third_party/blake3/%.c $(wildcard ../../third_party/blake3/*.h) | $(OBJ_DIR)
	$(CC) $(OPT_FLAGS) $(B3_FLAGS) -I../../third_party/blake3 -c $< -o $@

$(OBJ_DIR)/%.o: ../../third_party/blake3/%.S | $(OBJ_DIR)
	$(CC) -c $< -o $@

$(OBJ_DIR)/stage1_x86.hpp: cpp/stage.py $(wildcard ../../prover/libspliff/include/spliff/*.hpp) | $(OBJ_DIR)
	python3 $< $@

$(BIN_DIR)/verify_evm_block: cpp/verify.cpp $(CPP_HDRS) $(B3_OBJS) | $(BIN_DIR)
	$(CXX) -std=c++20 $(OPT_FLAGS) $(COMMON_WARN) $(CPP_INC) $< $(B3_OBJS) $(VERIFY_LIBS) -o $@

$(BIN_DIR)/test_forgery: cpp/test_forgery.cpp $(CPP_HDRS) $(B3_OBJS) | $(BIN_DIR)
	$(CXX) -std=c++20 $(OPT_FLAGS) $(COMMON_WARN) $(CPP_INC) $< $(B3_OBJS) $(VERIFY_LIBS) -o $@

$(BUILD_DIR)/libblock.a: replay/main.go replay/trace.go replay/go.mod replay/go.sum overlay.py | $(BUILD_DIR)
	cd replay && $(GO) mod download github.com/ethereum/go-ethereum
	python3 overlay.py --go "$(GO)" --replay-dir replay --out-dir "$(BUILD_DIR)"
	cd replay && $(GO) build -buildvcs=false -overlay "$(BUILD_DIR)/overlay.json" -buildmode=c-archive -o "$(BUILD_DIR)/libblock.a" .

$(BIN_DIR)/prove_evm_block: cpp/prove.mm $(CPP_HDRS) $(B3_OBJS) $(BUILD_DIR)/libblock.a | $(BIN_DIR)
	$(CXX) -std=c++20 $(OPT_FLAGS) $(PROVER_FLAGS) $(COMMON_WARN) -DPROVER $(CPP_INC) \
		$< $(END_LANG) $(B3_OBJS) $(BUILD_DIR)/libblock.a $(PROVER_LIBS) $(GO_LIBS) -lpthread -o $@

test: verifier
	$(BIN_DIR)/test_forgery emitted

test-mainnet: $(BIN_DIR)/verify_evm_block
	@set -e; for number in 26651203 26652316; do \
		base="proofs/$$number"; \
		expected=$$(awk '{print $$2}' "inputs/$$number"); \
		actual=$$(python3 -B -c 'import sys; print("0x" + sys.stdin.buffer.read()[64:].hex())' < "$$base.pub"); \
		test "$$actual" = "$$expected" \
			|| { echo "Block hash mismatch for $$number" >&2; exit 1; }; \
		wc -c < "$$base.spliff"; \
		"$(BIN_DIR)/verify_evm_block" emitted "$$base.pub" "$$base.spliff"; \
		python3 -B ../../scripts/test_proof_tampering.py --public "$$base.pub" \
			--proof "$$base.spliff" --timeout 180 -- "$(BIN_DIR)/verify_evm_block" emitted; \
	done

emit:
	mkdir -p "$(BUILD_DIR)/lean-stage/apps/evm-block"
	rsync -a --delete ../../lean/ "$(BUILD_DIR)/lean-stage/lean/"
	rsync -a --delete lean/ "$(BUILD_DIR)/lean-stage/apps/evm-block/lean/"
	cd "$(BUILD_DIR)/lean-stage/apps/evm-block/lean" && lake build ZkEvm RealOsakaZkEvm emit-zkevm-cones
	"$(BUILD_DIR)/lean-stage/apps/evm-block/lean/.lake/build/bin/emit-zkevm-cones" --out-dir "$(CURDIR)/emitted"

clean:
	rm -rf "$(BUILD_DIR)"

$(BIN_DIR)/test_layout $(BIN_DIR)/test_cascade: $(BIN_DIR)/%: cpp/%.mm $(CPP_HDRS) $(B3_OBJS) | $(BIN_DIR)
	$(CXX) -std=c++20 $(OPT_FLAGS) $(PROVER_FLAGS) $(COMMON_WARN) -DPROVER $(CPP_INC) \
		$< $(END_LANG) $(B3_OBJS) $(PROVER_LIBS) -o $@

test-layout: $(BIN_DIR)/test_layout
	$(BIN_DIR)/test_layout $(LAYOUT_ARGS)

test-cascade: $(BIN_DIR)/test_cascade
	$(BIN_DIR)/test_cascade
