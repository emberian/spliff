# Circuit certificate

Run `python3 certify_circuits.py` here with Python 3.11+ and a C++20 compiler. Set `CXX` to select the compiler. No GPU or platform SDK is needed. Run `python3 -B -m unittest` for negative tests.

The checker compiles source sections from the Apple, Linux and CUDA implementations. For streaming it tracks the live wire in each register of `Program` and checks reads, overwrites, row emissions and public output ties against the DAG. The two CUDA SHA batch sizes share the same per-instance operator.

The checker compares the complete ordered graphs, checks the SHA-256, SIMON128/128 and CUDA BLAKE3 computations against independent rules and known answers, and checks both [CONE1 descriptors](../cones) byte for byte. It expands the integer affine operators and public ties into a streaming digest, with independent Python substitution at the boundaries.

The manifest pins source sections, verifier evaluators, the Lean gate file, per-source DAG SHA-256 digests, descriptor hashes and expanded operators. The three circuits have 55,296 rows in total. This certificate covers circuit construction and the stated checks. Accelerator execution, proof transcripts and cryptographic security are outside its scope. Use `--write-manifest` only after reviewing deliberate changes. The normal check leaves the manifest untouched.
