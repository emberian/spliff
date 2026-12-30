# SPLIFF — Short-Integer Positive-Cone Lattice Folding
# Unified Zero-C++ Rust + Lean 4.37.1 Entrypoint

SHELL := /bin/sh
PYTHON ?= PYTHONDONTWRITEBYTECODE=1 python3 -B

.PHONY: help quickstart test wasm ratchet lean lean-zkevm hygiene paper

help:
	@printf "SPLIFF v0.3 top-level targets:\n"
	@printf "  make quickstart  Build & run standalone zero-replay SPLF60 verifier + core tests\n"
	@printf "  make test        Run unified Rust workspace tests (cargo test --workspace --release)\n"
	@printf "  make wasm        Build & benchmark #![no_std] zero-import wasm32+simd128 verifier\n"
	@printf "  make ratchet     Verify high-water-mark performance & size ratchets (benchmarks/ratchet.toml)\n"
	@printf "  make lean        Build stdlib-only Lean 4.37.1 mechanization (lean/)\n"
	@printf "  make lean-zkevm  Build Lean 4.37.1 Osaka zkEVM specification\n"
	@printf "  make paper       Verify numeric provenance, build paper/main.pdf & check Hexagon bundle\n"
	@printf "  make hygiene     Run strict One-Engine / Zero-C++ / public-hygiene repository audit\n"

quickstart:
	cargo test --release -p spliff-core -p spliff-verify

test:
	cargo test --workspace --release

wasm:
	node scripts/bench_wasm_verify.mjs

ratchet:
	cargo run --release -p spliff-cli -- ratchet check benchmarks/e2e/verifier_limits.json

lean:
	cd lean && lake build

lean-zkevm:
	cd apps/evm-block/lean && lake build

paper:
	@$(PYTHON) paper/measurements.py
	@$(PYTHON) paper/check_sources.py
	@$(PYTHON) paper/check_release.py

hygiene:
	@$(PYTHON) scripts/hygiene_audit.py --v03-strict
