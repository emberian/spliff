PROVER := suite
CONES := ../../prover/cones/sha256.cone ../../prover/cones/simon128.cone
ifeq ($(shell uname -s),Darwin)
include ../receipts/app.mk
else
include ../semvm-contracts/linux.mk
endif
.PHONY: test tamper
.PHONY: replay
test: all
	python3 replay.py seed simon
replay: all
	python3 replay.py
tamper: all
	python3 replay.py seed simon --tamper

include ../../prover/apple-metal/build_mode.mk
