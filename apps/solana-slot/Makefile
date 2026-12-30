.DELETE_ON_ERROR:
.PHONY: all test extended check-leaf clean
export PYTHONDONTWRITEBYTECODE := 1
export GMP_PREFIX ?= $(shell brew --prefix gmp)
export CARGO_TARGET_DIR ?= target
RELEASE := $(CARGO_TARGET_DIR)/release
PAIRED := ../../prover/apple-metal
SPLIFF := ../../prover/libspliff
CAP := ../../prover/cuda-tensorcore/ampere
all: build/compact36.hpp build/staged build/slot.metal build/cdt.inc build/tmp/cdt.inc
	cargo build --locked --release
	ln -f "$(RELEASE)/prove_slot" "$(RELEASE)/solcap-witness"
build/compact36.hpp: cap.py $(CAP)/compact36.py $(wildcard $(CAP)/cap*.inc) $(CAP)/prefix.inc $(CAP)/compact_api.inc ../sparkprove-zkml/csrc/cap.cpp $(SPLIFF)/include/spliff/common.hpp $(SPLIFF)/include/spliff/zk_gaussian.hpp | build/staged
	python3 $< $@
build/staged: stage.py $(wildcard ../../third_party/blake3/blake3*.c ../../third_party/blake3/blake3*.h)
	python3 stage.py
	touch $@
build/slot.metal: $(SPLIFF)/kernels.metal kernels.metal $(PAIRED)/paired.metal | build/staged
	cat $^ > $@
build/tmp/cdt.inc: $(PAIRED)/make_cdt.py | build/staged
	mkdir -p build/tmp
	python3 $< > $@
build/cdt.inc: cdt.py | build/staged
	python3 $< > $@
check-leaf: build/compact36.hpp
	python3 cap_shapes.py
test: all
	python3 bench.py --self-check --warm 1 --controls --out build/output
	SLOT_TEST_DIR=build/output cargo test --locked --release --bin verify_slot -- --include-ignored
extended: all
	python3 bench.py --warm 3 --extended --out build/output --tamper
	SLOT_TEST_DIR=build/output cargo test --locked --release --bin verify_slot -- --include-ignored
clean:
	rm -rf build target
