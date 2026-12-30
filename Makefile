# SPLIFF — Short-Integer Positive-Cone Lattice Folding
# Tasteful top-level developer & verification entrypoint (macOS & Linux x86_64)

SHELL := /bin/sh
PYTHON ?= PYTHONDONTWRITEBYTECODE=1 python3 -B

.PHONY: help quickstart verify-cones lean lean-zkevm hygiene paper test-packaging clean-scratch

help:
	@printf "SPLIFF top-level targets:\n"
	@printf "  make quickstart      Build standalone verifier & run end-to-end ZK proof smoke check\n"
	@printf "  make verify-cones    Verify single-source Lean CONE1 circuit certificates & KATs\n"
	@printf "  make lean            Build stdlib-only Lean 4.37.1 core mechanization (lean/)\n"
	@printf "  make lean-zkevm      Build Lean 4.37.1 Osaka zkEVM circuit & bus proofs\n"
	@printf "  make paper           Verify numeric provenance, build paper/main.pdf & check Hexagon bundle\n"
	@printf "  make hygiene         Run repository public-hygiene & packaging audit\n"
	@printf "  make test-packaging  Run repository packaging & reproducibility test suite\n"

quickstart: verify-cones
	@printf "=== Building & running standalone zero-replay SPLIFF proof smoke check ===\n"
	@$(MAKE) -C apps/heterogeneous-dag test

verify-cones:
	@$(PYTHON) prover/circuit-certificate/certify_circuits.py

lean:
	cd lean && lake build

lean-zkevm:
	cd apps/evm-block/lean && lake build

paper:
	@$(PYTHON) paper/measurements.py
	@$(PYTHON) paper/check_sources.py
	@$(PYTHON) paper/check_release.py

hygiene:
	@$(PYTHON) scripts/hygiene_audit.py

test-packaging:
	@$(PYTHON) scripts/test_packaging.py
