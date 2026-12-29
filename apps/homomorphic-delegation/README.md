# Homomorphic delegation

Run `make replay` from this directory. It builds the [Apple baseline](../../prover/apple-metal), combines the Metal kernels with `shares.metal` and runs both circuit workloads. For a shorter interoperability check run `make all && make -C ../../prover/apple-metal && python3 replay.py seed sha 1`.

The harness compares incremental updates against recomputation, evaluates seeded and explicit share generation, and checks streaming settlement. It checks compatible receipts with the baseline verifier and [pinned file hashes](../../prover/wire.sha256). Workers are simulated locally. The timings exclude a deployed network.
