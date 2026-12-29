# Solana slot circuits and proofs

Use the Lean version in [lean-toolchain](lean-toolchain). The project depends on the repository's [Lean package](../../../lean) through a relative path. Put the `lean-audit` executable on your `PATH`. From this directory run

```sh
export PYTHONDONTWRITEBYTECODE=1
lake build
lake exe emit-solana-cones --out-dir ../cones
python3 ../cone_hashes.py
lake env lean-audit \
  --modules-from "$PWD/.lake/build/lib/lean=$PWD"
```

The audit needs the search path from `lake env`. The recorded run read all seven modules and reported 264 theorems, zero P0s, ten P1s, 80 P2s, zero errors and zero `spec.wallpaper` findings. The P1s flag recursive functions, an unused allocation, and hypotheses packaged as records. The root module checks the axioms of the imported slot theorems.

## Descriptor generation

[EmitSolanaCones.lean](EmitSolanaCones.lean) uses `Spliff.Circuits.encodeCone` and `decodeCone` from [Builder.lean](../../../lean/Spliff/Builder.lean). It checks two samples for each circuit, verifies the descriptor bytes are independent of those samples, and checks a codec round trip. The [manifest](../cones/cones_manifest.tsv) records the exact dimensions and file sizes of all 17 descriptors.

The fee, CU and timestamp, memory privilege, Edwards overflow, Edwards and BLS canonicality, branch, stake accumulation and terminal quorum checks use `ConeDag.publicPinBit`. The two integer pin rows are part of the descriptor. To keep the CONE1 row count equal to the witness width, the emitter drops the first two input Booleanity rows after checking that both are covered by input ties. Private callers must restore these checks when removing public ties. The slot fee opening places them in the first two padding rows.

[BuilderSound.lean](SolanaSlot/BuilderSound.lean) proves code invariants for the custom AND, AND/XOR and pin operations. It instantiates `evalCone_sound_over_Z` on a concrete two-input AND/XOR machine. The packing theorem requires the builder invariant, slot count and input coverage. Full invariant derivations and functional equivalence to the reference functions for every composite slot program remain open.

## Local predicates

- The successful and failed payer rows both require exact non-wrapping debit. The reference theorem `accepted_payer_exact` quantifies over both outcomes. Negative vectors include a successful row with before 10,000, fee 5,000 and after 2⁶⁴ − 1.
- `sbpf_branch` compares register operands at the selected width and checks the signed displacement against the claimed next PC. The independent interpreter hook checks the live operands. The generic step descriptor still takes a delta as input.
- `votor_quorum` checks one conditional accumulation and G1 limb selection. `votor_threshold` checks the terminal stake against the fixed epoch threshold, with bounded slack, exact addition and an upper bound on signed stake.
- [EvalRowsAndLogUp.lean](SolanaSlot/EvalRowsAndLogUp.lean) extends cleared extraction to exact projection rows and evaluation rows modulo 2⁶¹ − 1. The selected column may differ per fork. It requires a nonzero signed difference of magnitude at most 254, coprimality with the commitment modulus, a safe lift bound and cleared denominators. It proves cancellation modulo the evaluation prime for the whole difference range.

These results concern local predicates and conditional extraction. See the [standalone verification scope](../README.md#standalone-wire-and-trust-boundary) for how they are used.
