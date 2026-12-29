# CUDA Tensor Cores

Use x86-64 Linux, GNU make, GCC with OpenMP, nvcc with C++20 support, cuBLAS, cuBLASLt and cuobjdump. The measured device was a T4 with 15,360 MiB. The full experiment includes a signed-byte key of roughly 10.9 GB. Allow several GiB of free space for the receipts.

Run `make reproduce ARCH=75` from this directory. Use the compute capability of your device for `ARCH`. The reference build writes receipts, a separate CPU verifier checks them, then the optimized driver regenerates them and compares the bytes. `summary.json` and `tables.md` are computed from the three logs. This command replaces matching local experiment outputs.

For one case use `make && ./prover 0 A 7 && ./verify 0 A 5`. Workload indices 0 through 3 select 16K SHA, 64K SHA, 64K BLAKE3 and 64K SIMON. Mode A is B4. Mode B uses a dense signed-byte key. The prover accepts `AB` to run both. `make verify` builds the host-only verifier without a GPU toolkit. Use the matching mode and [wire version](../README.md#wire-compatibility).
