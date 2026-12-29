export TMPDIR := $(CURDIR)/tmp
export CLANG_MODULE_CACHE_PATH := $(CURDIR)/tmp/modules
export XDG_CACHE_HOME := $(CURDIR)/tmp/cache
export PYTHONDONTWRITEBYTECODE := 1
APPLE := ../../prover/apple-metal
LLVM ?= $(shell brew --prefix llvm)/bin
CXX := clang++
FLAGS := -O3 -mcpu=native -Wall -Wextra -fno-strict-aliasing -g0
CPP := $(FLAGS) -std=c++20 -I$(APPLE)
B3 := tmp/blake3.o tmp/blake3_neon.o tmp/blake3_portable.o tmp/blake3_dispatch.o
all: bench verify test_opt rv_count

tmp:
	mkdir -p tmp
tmp/%.o: ../../third_party/blake3/%.c | tmp
	clang $(FLAGS) -DBLAKE3_USE_NEON=1 -c $< -o $@
tmp/original.a: $(wildcard $(APPLE)/original/*.rs) | tmp
	rustc --crate-type staticlib --edition 2021 -C target-cpu=native -C opt-level=3 -C panic=abort -C codegen-units=1 $(APPLE)/original/ffi.rs -o $@
bench: main.mm $(wildcard *.hpp) ../../prover/wire_domains.h $(B3) tmp/original.a
	$(CXX) $(CPP) -fobjc-arc -DACCELERATE_NEW_LAPACK $< $(B3) tmp/original.a -framework Accelerate -framework Metal -framework Foundation -o $@
verify: verify.cpp $(wildcard *.hpp) ../../prover/wire_domains.h $(B3)
	$(CXX) $(CPP) -DVERIFY_ONLY $< $(B3) -o $@
test_opt: test_opt.cpp fixtures.hpp solvers.hpp relation.hpp | tmp
	$(CXX) $(CPP) $< -o $@

GUESTS := tmp/0.bin tmp/1.bin tmp/2.bin
tmp/%.elf: guest.cpp guest.ld solvers.hpp | tmp
	$(LLVM)/clang++ --no-default-config --target=riscv64-unknown-elf -march=rv64im -mabi=lp64 -O3 -ffreestanding -fno-exceptions -fno-rtti -nostdlib -std=c++20 -DACTIVE=$* -c guest.cpp -o tmp/$*.o
	ld.lld --no-relax -T guest.ld tmp/$*.o -o $@
tmp/%.bin: tmp/%.elf
	$(LLVM)/llvm-objcopy -O binary $< $@
	$(LLVM)/llvm-objdump -M no-aliases --no-show-raw-insn -d $< > tmp/$*.asm
rv_count: rv_count.cpp fixtures.hpp solvers.hpp $(GUESTS)
	$(CXX) $(CPP) $< -o $@

$(B3): $(wildcard ../../third_party/blake3/*.h)
