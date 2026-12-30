PROVER := bench
EXTRA_CLEAN := test_opt rv_count
ifeq ($(shell uname -s),Darwin)
include ../receipts/app.mk
bench: ../../prover/apple-metal/bit_planes.hpp
LLVM ?= $(shell brew --prefix llvm)/bin
else
include ../semvm-contracts/linux.mk
LLVM ?= /usr/bin
endif
.PHONY: test tamper

all: test_opt
bench: ../semvm-contracts/transpose.hpp
test_opt: test_opt.cpp fixtures.hpp solvers.hpp relation.hpp
	$(CXX) $(CXXFLAGS) $< -o $@
test: all
	./test_opt
	./bench controls
	python3 run.py ilp
.PHONY: replay
replay: all
	python3 run.py --controls
tamper: all
	python3 run.py ilp --tamper
tmp:
	mkdir -p $@
GUESTS := tmp/0.bin tmp/1.bin tmp/2.bin
tmp/%.elf: guest.cpp guest.ld solvers.hpp | tmp
	$(LLVM)/clang++ --no-default-config --target=riscv64-unknown-elf -march=rv64im -mabi=lp64 -O3 -ffreestanding -fno-exceptions -fno-rtti -nostdlib -std=c++20 -DACTIVE=$* -c guest.cpp -o tmp/$*.o
	ld.lld --no-relax -T guest.ld tmp/$*.o -o $@
tmp/%.bin: tmp/%.elf
	$(LLVM)/llvm-objcopy -O binary $< $@
	$(LLVM)/llvm-objdump -M no-aliases --no-show-raw-insn -d $< > tmp/$*.asm
rv_count: rv_count.cpp fixtures.hpp solvers.hpp $(LIB)/include/spliff/common.hpp $(GUESTS)
	$(CXX) $(CXXFLAGS) $< -o $@

MODE_TARGETS := bench verify test_opt
include ../../prover/apple-metal/build_mode.mk
