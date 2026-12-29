PROVER := suite
CONES := ../../prover/cones/sha256.cone ../../prover/cones/simon128.cone
include ../receipts/app.mk
.PHONY: replay
test: all
	python3 replay.py seed simon
replay: all
	python3 replay.py
tamper: all
	python3 replay.py seed simon --tamper

include ../../prover/apple-metal/build_mode.mk
