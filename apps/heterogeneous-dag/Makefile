SOL := ../solana-slot/cones
CONES := $(addprefix $(SOL)/,sbpf_alu64.cone sbpf_shift64.cone fee_rollback.cone votor_quorum.cone bls384_canon.cone) \
         ../../prover/cones/simon128.cone ../../prover/cones/rv64im.cone
SOURCE := prove.mm
ifeq ($(shell uname -s),Darwin)
include ../receipts/app.mk
else
include ../semvm-contracts/linux.mk
endif
.PHONY: test tamper

.PHONY: replay check-emit
test: all
	python3 tests.py
tamper: all
	python3 tests.py --tamper
replay: all
	python3 tests.py --both
check-emit: | build
	cd ../../lean && lake build Spliff.Rv64 && lake env lean --run ../apps/heterogeneous-dag/EmitRv.lean ../apps/heterogeneous-dag/build/reemit.cone
	cmp ../../prover/cones/rv64im.cone build/reemit.cone
	$(RM) build/reemit.cone

include ../../prover/apple-metal/build_mode.mk
