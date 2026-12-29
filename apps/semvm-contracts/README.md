# SemVM contract regions

Build with `make all test`. Set `SPL_TOKEN_ELF` to the path of the matching external SPL Token binary, then run

```sh
python3 bench.py --spl-elf "$SPL_TOKEN_ELF"
python3 crosscheck.py
python3 tables.py
```

The benchmark checks the ELF digest before launching native programs. Use the same `spl_token.so` as the [slot fixture](../solana-slot/programs.json). The [fixtures](fixtures) directory contains the word-program and elimination data, WETH9 runtime and a recorded Anvil transaction. The measurements cover a SemVM region, an SPL transfer and two WETH9 execution scopes. Add `--tests-only` to the first command for a shorter validation run.
