# Certified optimization

Run `make test_opt && ./test_opt` for the CPU tests. Run `bash reproduce.sh` to compare the auction, flow and integer-programming cases with RV64IM instruction counts. The full comparison requires LLVM with RISC-V support and `ld.lld` on PATH. Set `LLVM` to the LLVM binary directory if necessary.

The solver supplies witnesses and the checker evaluates the instance-specific certificate equations. The benchmark separates solving, proving and checking. The full run writes `results/replay/summary.json`.
