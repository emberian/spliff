# Included by the thin drivers (prover/apple-metal, prover/ablation). The
# including Makefile sets DRIVER. Outputs stay in the driver's own tmp/.
LIBSPLIFF := $(patsubst %/,%,$(dir $(lastword $(MAKEFILE_LIST))))
B3_DIR    := $(LIBSPLIFF)/../../third_party/blake3
CXXFLAGS  := -std=c++20 -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter -I$(LIBSPLIFF)/include -I$(LIBSPLIFF)/.. -I$(B3_DIR)
HDRS      := $(wildcard $(LIBSPLIFF)/include/spliff/*.hpp)
B3_OBJS   := $(addprefix tmp/,blake3.o blake3_dispatch.o blake3_portable.o blake3_neon.o)
# One cold check can exceed the script's 30 s default on a loaded host.
TAMPER    := python3 $(LIBSPLIFF)/../../scripts/test_proof_tampering.py --timeout 600
export TMPDIR := $(CURDIR)/tmp
export CLANG_MODULE_CACHE_PATH := $(CURDIR)/tmp/modules
export PYTHONDONTWRITEBYTECODE := 1

.DELETE_ON_ERROR:
.PHONY: all smoke clean
all: tmp/$(DRIVER) tmp/spliff_verify
tmp:
	mkdir -p tmp
tmp/%.o: $(B3_DIR)/%.c $(wildcard $(B3_DIR)/*.h) | tmp
	clang -O3 -mcpu=native -I$(B3_DIR) -c $< -o $@
tmp/$(DRIVER): main.mm $(HDRS) $(LIBSPLIFF)/kernels.metal $(B3_OBJS)
	clang++ $(CXXFLAGS) -DSPLIFF_ENABLE_METAL -DSPLIFF_HAS_ACCELERATE_LINK -DACCELERATE_NEW_LAPACK -fobjc-arc main.mm $(B3_OBJS) -framework Metal -framework Foundation -framework Accelerate -o $@
# The standalone CPU verifier is libspliff's own source, built here unchanged.
tmp/spliff_verify: $(LIBSPLIFF)/spliff_verify.cpp $(HDRS) $(B3_OBJS)
	clang++ $(CXXFLAGS) $< $(B3_OBJS) -o $@

# Timed matrix: one JSON line per configuration and case under results/replay-<UTC>/.
# A case that fails is logged, the remaining cases still run, and the target fails.
TRIALS ?= 4
CASES  ?= simon128:16384:256 simon128:65536:256 simon128:65536:1024 sha256:16384:256 sha256:65536:256 sha256:65536:1024
OUT    ?= results/replay-$(shell date -u +%Y%m%d-%H%M%S)
.PHONY: reproduce
reproduce: all
	mkdir -p $(OUT)
	{ date -u; sw_vers; sysctl -n machdep.cpu.brand_string hw.ncpu hw.memsize; clang++ --version; uptime; \
	  shasum -a 256 main.mm Makefile $(LIBSPLIFF)/driver.mk $(LIBSPLIFF)/kernels.metal $(LIBSPLIFF)/spliff_verify.cpp $(HDRS) $(LIBSPLIFF)/../cones/*.cone; } > $(OUT)/config.txt
	status=0; for c in $(CASES); do \
	    set -- $$(echo $$c | tr : ' '); \
	    python3 $(LIBSPLIFF)/../../scripts/locked.py tmp/$(DRIVER) --cone $(LIBSPLIFF)/../cones/$$1.cone --instances $$2 --k $$3 \
	        --trials $(TRIALS) $(REPRODUCE_FLAGS) --json >> $(OUT)/trials.jsonl 2>> $(OUT)/errors.log \
	        || { echo "FAILED $$c (see $(OUT)/errors.log)"; echo "FAILED $$c" >> $(OUT)/errors.log; status=1; }; \
	done; uptime >> $(OUT)/config.txt; exit $$status
clean:
	rm -rf tmp
