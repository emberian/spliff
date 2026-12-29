# Apple Silicon

Use a Metal 4 device with MSL 4.0 support, Xcode command-line tools, rustc, make and Python 3.11+. Run `make reproduce` here. For a short run use `bash reproduce.sh 1`. Both exercise SHA and SIMON on CPU and GPU, compare proof bytes, invoke a standalone verifier, repeat in reverse order and verify the [file hashes](../wire.sha256). Fresh logs and summaries go under `results/replay/`.

The Rust implementation in `original/` provides the commitment baseline. The CPU also uses NEON and Accelerate. The Metal driver compiles `kernels.metal` at runtime and uses shared buffers. Host timing includes GPU completion. Setup, standalone verification and the commitment microbenchmark are separate from the through-encoding time.

To verify an existing pair of `sha.public` and `sha.proof`, run `python3 ../../scripts/locked.py ./bench verify-sha 1`. Use `verify-simon` for the other pair. The wrapper creates an advisory lock in this checkout and passes the descriptor to the native driver.
