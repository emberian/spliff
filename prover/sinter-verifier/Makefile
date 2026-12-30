SINTERC ?= sinterc
LEAN ?= lean
NODE ?= node
PYTHON ?= python3
OUT ?= $(HOME)/.cache/spliff-sinter
BUILD := $(abspath $(OUT))
LEAN_DIR := ../../lean
WORK := $(BUILD)/lean-project
TEST := $(abspath Test.lean)
CONES := $(abspath ../cones)
PRELUDE ?= $(shell cd $(LEAN_DIR) && $(LEAN) --print-prefix)/lib/lean/Init/Prelude.olean
MODULE := $(BUILD)/Spliff/SinterVerifier.olean
COMPILE = $(SINTERC) compile-olean "$(PRELUDE)" "$(MODULE)"
NS := Spliff.SinterVerifier
ABI := --entry verify=$(NS).sinterVerifyPm60 --entry buffer=$(NS).buffer --allow-partial
CIRCUITS := simon128 sha256 blake3 rv64im
CPU ?= 2
LOCK ?= /tmp/spliff-host-bench.lock
SAMPLES ?= $(BUILD)/samples

.PHONY: all lean check targets samples receipts bench inspect optimize apps
all: targets

# Keep Lake's cache and generated code outside the source tree.
lean:
	mkdir -p "$(BUILD)/Spliff" "$(WORK)"
	cd $(LEAN_DIR) && cp -R lean-toolchain lakefile.toml PositiveConeGram PositiveConeGram.lean Spliff SpliffCore.lean "$(WORK)/"
	cd "$(WORK)" && lake build Spliff.SingleRingZeroBridge
	cd "$(WORK)" && LEAN_PATH=.lake/build/lib/lean $(LEAN) -j1 -o .lake/build/lib/lean/Spliff/SinterVerifier.olean Spliff/SinterVerifier.lean
	cp "$(WORK)/.lake/build/lib/lean/Spliff/SinterVerifier.olean" "$(MODULE)"

check: lean
	cd "$(WORK)" && LEAN_PATH=.lake/build/lib/lean $(LEAN) -j1 --run \
	  "$(TEST)" $(addprefix $(CONES)/,$(addsuffix .cone,$(CIRCUITS)))

receipts: $(MODULE)
	cd "$(WORK)" && LEAN_PATH=.lake/build/lib/lean $(LEAN) -j1 --run \
	  "$(TEST)" --receipts $(addprefix $(abspath $(SAMPLES))/,$(addsuffix -1.proof,$(CIRCUITS)))

# Supply MODULE and PRELUDE to cross-compile an already checked .olean.
targets: $(MODULE)
	mkdir -p "$(BUILD)"
	$(COMPILE) --entry $(NS).run --exe -o "$(BUILD)/checker"
	$(COMPILE) $(ABI) --out-dir "$(BUILD)" --name pm60
	$(COMPILE) $(ABI) --wasm -o "$(BUILD)/pm60.wasm"

$(MODULE): $(LEAN_DIR)/Spliff/SinterVerifier.lean
	$(MAKE) lean

inspect:
	stat -c '%s %n' "$(BUILD)/checker" "$(BUILD)/libpm60.dylib" "$(BUILD)/pm60.wasm"
	readelf -h "$(BUILD)/checker" | grep ELF64
	readelf -d "$(BUILD)/checker"
	! readelf -d "$(BUILD)/checker" | grep NEEDED
	! readelf -lW "$(BUILD)/checker" | grep -E 'INTERP|DYNAMIC'
	ldd "$(BUILD)/checker" 2>&1 | grep -E 'not a dynamic executable|statically linked'
	$(NODE) -e 'const m=new WebAssembly.Module(require("fs").readFileSync(process.argv[1])); require("assert").deepStrictEqual(WebAssembly.Module.imports(m), [])' "$(BUILD)/pm60.wasm"

# Generate in a private copy. stage.py requires a fresh destination.
samples:
	mkdir -p "$(SAMPLES)"
	set -eu; src=$$($(PYTHON) -B ../pm60-zero-bridge/stage.py "$$(mktemp -d)/src"); \
	  $(MAKE) -C "$$src" pm60; \
	  for c in $(CIRCUITS); do \
	    OMP_NUM_THREADS=4 flock "$(LOCK)" "$$src/pm60" "../cones/$$c.cone" 256 256 1 "$(SAMPLES)/$$c" resident; \
	    OMP_NUM_THREADS=4 flock "$(LOCK)" "$$src/pm60" "../cones/$$c.cone" 256 256 replay "$(SAMPLES)/$$c-1"; \
	  done

bench:
	flock "$(LOCK)" taskset -c "$(CPU)" $(NODE) bench.mjs "$(BUILD)/checker" "$(SAMPLES)"
	flock "$(LOCK)" taskset -c "$(CPU)" $(NODE) bench.mjs "$(BUILD)/pm60.wasm" "$(SAMPLES)"

optimize: $(MODULE)
	$(COMPILE) --entry mul=$(NS).mul --no-runtime --wasm -o "$(BUILD)/scalar.wasm"
	$(SINTERC) optimize-wasm "$(BUILD)/scalar.wasm" -o "$(BUILD)/scalar.opt.wasm"
	$(NODE) scalar.mjs "$(BUILD)/scalar.wasm" "$(BUILD)/scalar.opt.wasm"
	$(SINTERC) optimize-wasm "$(BUILD)/pm60.wasm" -o "$(BUILD)/pm60.opt.wasm"
	flock "$(LOCK)" taskset -c "$(CPU)" $(NODE) bench.mjs "$(BUILD)/pm60.opt.wasm" "$(SAMPLES)"

apps:
	SINTERC="$(SINTERC)" NODE="$(NODE)" flock "$(LOCK)" taskset -c "$(CPU)" \
	  $(PYTHON) -B apps.py "$(BUILD)"
