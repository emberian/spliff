.DEFAULT_GOAL := all
export PYTHONDONTWRITEBYTECODE := 1
export TMPDIR := $(CURDIR)/tmp
export CLANG_MODULE_CACHE_PATH := $(CURDIR)/tmp/modules
FLAGS=-Ibuild -O3 -mcpu=native -Wall -Wextra -fno-strict-aliasing -g0
B3=build/blake3.o build/blake3_neon.o build/blake3_portable.o build/blake3_dispatch.o
SHARED=$(addprefix ../../prover/libspliff/include/spliff/,common.hpp cone.hpp stage1.hpp zk_gaussian.hpp)
LLVM ?= $(shell brew --prefix llvm)/bin
LLD ?= $(shell command -v ld.lld)
export LLVM LLD
RV=$(LLVM)/clang --target=riscv64-unknown-elf -march=rv64im -mabi=lp64 -nostdlib -ffreestanding -mno-relax -O3 -msmall-data-limit=0 --ld-path=$(LLD) -Wl,-T,guest/link.ld
GUESTS=fibonacci sha256_guest chain50 chain88 ram_pointer_chase
PCS_HEADERS := $(addprefix ../../prover/apple-metal/,ring.hpp paired.hpp engines_paired.hpp statement.hpp) $(SHARED)
CAP=../../prover/cuda-tensorcore/ampere
build/compact36.hpp: $(CAP)/compact36.py $(CAP)/cap_key.inc $(CAP)/cap_dot.inc $(CAP)/cap_reader.inc $(CAP)/cap_device.inc $(CAP)/prefix.inc $(CAP)/compact_api.inc ../sparkprove-zkml/csrc/cap.cpp $(SHARED) | build
	python3 -B $(CAP)/compact36.py $@
all: build/rv build/check guests
guests: $(GUESTS:%=build/%.bin)
build/check build/check-wide: FLAGS+=-DCHECK_ONLY
build/check: build/cap_keys.o
build/cap_keys.o: $(CAP)/cap_keys.cpp $(CAP)/cap_keys.S build/compact36.hpp common.hpp $(PCS_HEADERS) $(B3) | build
	clang++ -I. $(FLAGS) -std=c++20 -DCHECK_ONLY -DRV_RUNS -DACCELERATE_NEW_LAPACK -x objective-c++ $(CAP)/cap_keys.cpp -x none $(B3) -framework Accelerate -framework Foundation -o build/cap_keys
	cd build && ./cap_keys > cap_keys.bin && clang -c ../$(CAP)/cap_keys.S -o cap_keys.o
build/rv-wide build/check-wide: FLAGS+=-DSPLIFF_WIDE_KEYS
wide: build/rv-wide build/check-wide guests
build/warm: FLAGS+=-DWARM_RUN
build/rv build/check build/warm build/rv-wide build/check-wide: main.mm build/compact36.hpp $(wildcard *.hpp) $(PCS_HEADERS) ../../prover/wire_domains.h $(B3) | build
	clang++ $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK main.mm $(B3) $(if $(filter build/check,$@),-DCAP_EMBEDDED build/cap_keys.o) -framework Accelerate $(if $(filter build/check build/check-wide,$@),,-framework Metal) -framework Foundation -o $@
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
test: all build/reference build/controls test-pcs
	python3 -B test.py
	python3 -B security.py
bench: all
	python3 -B bench.py results/run-$$(date +%Y%m%d-%H%M%S).jsonl

$(B3): $(wildcard ../../third_party/blake3/*.h)

build/reference: reference.mm vm.hpp common.hpp $(B3) | build
	clang++ $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK reference.mm $(B3) -framework Accelerate -framework Metal -framework Foundation -o $@

warm: build/warm build/check guests
	python3 -B warm.py

build/controls: controls.mm $(wildcard *.hpp) $(PCS_HEADERS) $(B3) ../../prover/wire_domains.h | build
	clang++ $(FLAGS) -std=c++20 -fobjc-arc -DACCELERATE_NEW_LAPACK controls.mm $(B3) -framework Accelerate -framework Metal -framework Foundation -o $@

build/pcs_test: pcs_test.cpp $(wildcard *.hpp) $(B3) $(PCS_HEADERS) ../../prover/wire_domains.h | build
	clang++ $(FLAGS) -std=c++20 -I../../prover/libspliff/include pcs_test.cpp $(B3) -framework Accelerate -o $@
test-pcs: build/pcs_test
	/usr/bin/time -l build/pcs_test
.PHONY: all wide guests test bench warm test-pcs
