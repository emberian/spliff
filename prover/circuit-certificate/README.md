# Circuit certificate

The certificate compares 59,712 ordered rows, their signed operands, the input
ties and the output wires. All four [Lean descriptors](../cones) are checked
byte for byte against the native graphs.

| Computation | Rows | Native comparisons |
|---|---:|---|
| SHA-256 compression | 27,648 | libspliff, Linux and both CUDA batch sizes |
| SIMON128/128 | 8,704 | libspliff, Linux and CUDA |
| RV64IM multiply, add and XOR | 4,416 | libspliff and an independent lowering to the Linux packed gates |
| BLAKE3 single-block root | 18,944 | libspliff, CUDA and the fixed-IV SemVM region |

## Fast checks

Run from this directory with Python 3.11 or newer. The default command
regenerates the four compact operators from the reference equations. It checks
the source fingerprints and replays 64 lanes in Python against the issued
native trace digests. The live command compares every ordered operand and tie from the native
graphs with the descriptors, runs the C++ packed generators and checks
the witness, row and output planes. Its first call
builds a C++20 checker. Reuse the same private cache directory for subsequent
calls. Only the executable is cached.

```sh
python3 -B certify_circuits.py
cache=$(mktemp -d)
python3 -B certify_circuits.py --live "$cache"
time python3 -B certify_circuits.py --live "$cache"
```

[The BLAKE3 circuit](../../lean/Spliff/Blake3.lean) takes a 256-bit chaining
value and a full 64-byte message block, with counter zero and flags
`CHUNK_START | CHUNK_END | ROOT`. It returns the first 256 output bits.
The emitter checks the [official 64-byte test vector](https://github.com/BLAKE3-team/BLAKE3/blob/master/test_vectors/test_vectors.json).
To regenerate BLAKE3, SHA-256 and SIMON from the repository root, run
`(cd lean && lake exe emit-cone --out-dir ../prover/cones)`.

For BLAKE3 the checker specializes the 256 IV inputs, matches each SemVM
gate by its input wires, and accounts for the rotated XOR row order. It
checks the carry and parity planes under this correspondence. For SHA and
SIMON the native audit also reconstructs every live register edge in the
streaming fixture.

## Reissue and audit

Set `CXX` to select a compiler. These checks build in a temporary directory.
They require neither a GPU nor an accelerator SDK.

```sh
python3 -B certify_circuits.py --native
python3 -B certify_circuits.py --full
python3 -B -m unittest
```

`--native` builds the emitters afresh, compares complete native graphs, checks
the integer gate rules, and runs known answers and both packed evaluators.
`--full` additionally expands each common affine operator and its ties once,
checks the pivots and boundary rows, and compares the CW1 digests. Use
`--write-manifest` after reviewing intentional changes to the checked code or
operators. It runs the full audit before replacing the manifest. The manifest
checksum detects accidental edits. Review of its source pins and the generating
code remains necessary. The certificate covers host circuit construction and
packed evaluation. Device execution and proof transcripts are outside its scope.
