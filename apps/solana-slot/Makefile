export TMPDIR := $(CURDIR)/tmp
export CLANG_MODULE_CACHE_PATH := $(CURDIR)/tmp/modules
export PYTHONDONTWRITEBYTECODE := 1
.DELETE_ON_ERROR:
.PHONY: all test check-source
TRJITT_DIR ?= trjitt
SODIUM ?= $(shell brew --prefix libsodium)
export SODIUM_LIB ?= $(SODIUM)/lib/libsodium.dylib
B3 := ../../third_party/blake3
B3OBJ := build/blake3.o build/blake3_neon.o build/blake3_portable.o build/blake3_dispatch.o
HASH := build/nojit.o $(B3OBJ)
OBJ := build/engine.o $(HASH) build/ntt.a
HEADERS := $(wildcard *.hpp) ../../prover/wire_domains.h build/sysids.h
FLAGS := -O3 -mcpu=native -fno-strict-aliasing -g0 -Ibuild -I$(SODIUM)/include
CINC := -I$(TRJITT_DIR)/ffi -I$(TRJITT_DIR)/include -I$(TRJITT_DIR)/sim
OBJCXX := $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK -Wall -Wextra -Wno-unused-function
LIBS := -L$(SODIUM)/lib -lsodium -framework Accelerate -framework Metal -framework Foundation

all: check-source build/prove build/verify build/reference build/vectors build/lattice
build tmp:
	mkdir -p $@
check-source:
	@test -f "$(TRJITT_DIR)/ffi/trjitt_simd_batch.c" -a -f "$(TRJITT_DIR)/sim/trjitt_sim_engine.c" || { echo "Set TRJITT_DIR to the trjitt source directory"; exit 1; }
build/instrumented: instrument.py pda_witness.h $(TRJITT_DIR)/ffi/trjitt_simd_batch.c $(TRJITT_DIR)/sim/trjitt_sim_engine.c | build tmp
	python3 instrument.py "$(TRJITT_DIR)"
	touch $@
build/sysids.h: build/instrumented
	test -s $@
build/engine.o: build/instrumented
	clang $(FLAGS) $(CINC) -c build/engine.c -o $@
build/interp.o build/inspector.o: build/instrumented
	clang $(FLAGS) $(CINC) $(CHECK) -c build/interp.c -o $@
build/inspector.o: CHECK := -DCHECK_ONLY
build/nojit.o: nojit.c | build tmp
	clang $(FLAGS) $(CINC) -c $< -o $@
build/%.o: $(B3)/%.c $(wildcard $(B3)/*.h) | build tmp
	clang $(FLAGS) -DBLAKE3_USE_NEON=1 -c $< -o $@
NTT := ../../prover/neon-ntt
build/ntt.a: $(NTT)/*.rs | build tmp
	rustc --crate-type staticlib --edition 2021 -C target-cpu=native -C opt-level=3 -C panic=abort -C codegen-units=1 $(NTT)/ffi.rs -o $@
build/stock.o: $(TRJITT_DIR)/sim/trjitt_sim_engine.c | build tmp
	clang $(FLAGS) $(CINC) -c $< -o $@
build/stock_vm.o: $(TRJITT_DIR)/ffi/trjitt_simd_batch.c | build tmp
	clang $(FLAGS) $(CINC) -c $< -o $@
build/prove: build/interp.o build/plan.dylib
build/verify: build/inspector.o
build/prove build/verify: main.mm $(HEADERS) build/eval.o $(OBJ) | tmp
	clang++ $(OBJCXX) $(if $(filter build/verify,$@),-DCHECK_ONLY,) main.mm $(filter %.o %.a %.dylib,$^) $(LIBS) -o $@
build/vectors: vectors.mm $(HEADERS) $(OBJ) build/interp.o | tmp
	clang++ $(OBJCXX) vectors.mm $(OBJ) build/interp.o $(LIBS) -o $@
build/reference: reference.mm $(HEADERS) build/stock.o build/stock_vm.o $(HASH) | tmp
	clang++ $(OBJCXX) reference.mm $(filter %.o,$^) $(LIBS) -o $@
build/gen: gen.mm $(HEADERS) $(OBJ) build/interp.o | tmp
	clang++ $(OBJCXX) gen.mm $(OBJ) build/interp.o $(LIBS) -o $@
build/eval.cpp: build/gen
	./build/gen > $@
build/eval.o: build/eval.cpp
	clang++ -std=c++20 -O3 -mcpu=native -c $< -o $@
# The stock and instrumented interpreters export the same symbol.
build/plan.dylib: build/stock_vm.o
	clang -dynamiclib $< -install_name @executable_path/plan.dylib -Wl,-alias,_trjitt_simd_exec_batch,_schedule_batch -o $@
build/lattice: lattice.cpp $(B3OBJ)
	clang++ -std=c++20 $(FLAGS) -I$(B3) $^ -o $@
test: all
	@test -n "$(CORPUS_DIR)" || { echo "Set CORPUS_DIR to the ELF directory"; exit 1; }
	python3 bench.py --corpus-dir "$(CORPUS_DIR)"
