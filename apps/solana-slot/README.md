# Five-program Solana slot

This is a synthetic bank with 512 ordered, signed transactions and five fixed program binaries. The fixture keys are public test vectors. Never fund them. The slot produced a 398.03 ms median over seven warm trials in one M2 Max run. Two rebuilds measured 461.28 and 501.98 ms. Four of the 21 trials were faster than 400 ms.

Use the [Apple prerequisites](../README.md), libsodium and a compatible trjitt source checkout. Set `TRJITT_DIR` to its root. The build uses `ffi/trjitt_simd_batch.c`, `sim/trjitt_sim_engine.c` and the headers in `ffi/`, `include/` and `sim/`. [instrument.py](instrument.py) writes instrumented sources into `build/` and checks the expected insertion points. The [ABI](sim_abi.hpp) is specific to the Darwin arm64 interpreter. Use a clean build after changing trjitt versions. Upstream terms are recorded in [TRJITT_NOTICE](TRJITT_NOTICE).

Provide the directory containing `spl_token.so`, `spl_token_2022.so`, `raydium_cpmm.so`, `orca_whirlpool.so` and `lean_proof_market.so`. [programs.json](programs.json) pins the program IDs and SHA-256 digests. No ELF or slot image is bundled.

```sh
make TRJITT_DIR=/path/to/trjitt
python3 bench.py --corpus-dir /path/to/elfs
```

To check just the corpus and rebuild the signed bank, use `python3 fixture.py --corpus-dir /path/to/elfs`. The script checks the digest of `build/full.slot`. Set `SODIUM_LIB` to the libsodium shared library if automatic discovery fails.

The full run compares CPU and Metal receipts, checks a standalone verifier and 15 rejection cases, and compares the stock interpreter's records with the bundled [reference data](reference). The LiteSVM comparison uses recorded outputs. It recomputes the bank hashes locally. This measures execution on fixed inputs and makes no timing guarantee for live traffic.
