# RV64IM guest receipts

Use LLVM with RISC-V support and LLD in addition to the [Apple prerequisites](../README.md). The default LLVM path comes from Homebrew. Override it with `LLVM=/path/to/llvm/bin` and use `LLD=/path/to/ld.lld` when needed.

Run `make test` to compile five guest images and compare the machine-code, arithmetic, memory and receipt checks. Run `make bench` for paired CPU and Metal measurements in `results/`. The supplied guests include Fibonacci, SHA-256, two instruction mixes and RAM pointer chasing. These are bounded, public execution traces.
