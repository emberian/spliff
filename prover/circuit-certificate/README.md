# Circuit certificate

Run `python3 certify_circuits.py` here with Python 3.11+ and a C++20 compiler. Set `CXX` to select the compiler. No GPU or platform SDK is needed. Run `python3 -B -m unittest` for rejection tests.

The checker compiles verbatim sections of the Apple, Linux and CUDA headers. It compares the DAGs, derives SHA-256 constants from FIPS 180-4, checks SIMON128/128, evaluates local truth tables and expands the integer affine operators with public ties. The two SHA batch sizes share the per-instance operator. Expansion streams through a digest, using independent Python substitution at the boundaries.

The manifest pins source sections, verifier evaluators, the Lean gate file and the resulting operators. A successful run covers 36,352 rows. It does not certify accelerator execution, transcript code or the full native verifier. Use `--write-manifest` only after reviewing a deliberate circuit change. The normal check never writes the manifest.
