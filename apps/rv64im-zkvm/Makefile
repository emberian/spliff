export TMPDIR := $(CURDIR)/tmp
export CLANG_MODULE_CACHE_PATH := $(CURDIR)/tmp/modules
FLAGS=-O3 -mcpu=native -Wall -Wextra -fno-strict-aliasing -g0
B3=build/blake3.o build/blake3_neon.o build/blake3_portable.o build/blake3_dispatch.o
LLVM ?= $(shell brew --prefix llvm)/bin
LLD ?= $(shell command -v ld.lld)
export LLVM LLD
RV=$(LLVM)/clang --target=riscv64-unknown-elf -march=rv64im -mabi=lp64 -nostdlib -ffreestanding -mno-relax -O3 -msmall-data-limit=0 --ld-path=$(LLD) -Wl,-T,guest/link.ld
GUESTS=fibonacci sha256_guest chain50 chain88 ram_pointer_chase
all: build/rv build/check guests
guests: $(GUESTS:%=build/%.bin)
build/check: FLAGS+=-DCHECK_ONLY
build/warm: FLAGS+=-DWARM_RUN
build/rv build/check build/warm: main.mm $(wildcard *.hpp) ../../prover/wire_domains.h $(B3) build/ntt.a | build
	clang++ $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK main.mm $(B3) build/ntt.a -framework Accelerate -framework Metal -framework Foundation -o $@
NTT := ../../prover/neon-ntt
build/ntt.a: $(NTT)/*.rs | build
	rustc --crate-type staticlib --edition 2021 -C target-cpu=native -C opt-level=3 -C panic=abort -C codegen-units=1 $(NTT)/ffi.rs -o $@
build/%.o: ../../third_party/blake3/%.c | build
	clang $(FLAGS) -DBLAKE3_USE_NEON=1 -c $< -o $@
build/sha256_guest.elf: guest/start.S guest/sha.c guest/link.ld | build
	$(RV) guest/start.S guest/sha.c -o $@
build/%.elf: guest/%.S guest/link.ld | build
	$(RV) $< -o $@
build/%.bin: build/%.elf
	$(LLVM)/llvm-objcopy -O binary $< $@
	$(LLVM)/llvm-objdump -d $< > build/$*.asm
build:
	mkdir -p build tmp artifacts results
.PRECIOUS: build/%.elf
test: all
	python3 ../../scripts/locked.py python3 test.py
bench: all
	python3 bench.py results/run-$$(date +%Y%m%d-%H%M%S).jsonl

$(B3): $(wildcard ../../third_party/blake3/*.h)
