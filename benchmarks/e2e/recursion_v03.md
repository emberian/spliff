# SPLF60 product recursion in v0.3

The [end-to-end measurements](recursion_v03.csv) cover private verification of
real, independently randomized, one-column SPLF60 product proofs. The outer
verifier reads the expected statement tags and the outer receipt. It does
not need a child proof or a witness. The circuit specializes to the product
relation and the CompactZk profile. The measurements fall short of the
4–6 million wire, subsecond proving and millisecond verification goals.

## End-to-end results

The two numbers in each timing and proof-size column are for the
16-worker and 48-worker proving runs, respectively. All verification
uses one CPU. Times are in milliseconds. Each split row includes both
proofs.

| Workload | Active wires | .srel bytes | Prove ms | Proof bytes | Native ms | Wasm ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| direct | 43,107,442 | 58,682,898 | 4,241.0 / 7,074.6 | 274,518 / 274,518 | 1,576.9 / 1,544.8 | 4,391.4 / 3,818.4 |
| split | 69,724,964 | 62,305,038 | 6,511.2 / 5,435.8 | 446,714 / 446,731 | 2,209.6 / 1,525.9 | 5,337.5 / 4,212.7 |
| prefix1 | 34,862,996 | 60,681,385 | 6,501.6 / 6,317.3 | 413,593 / 413,600 | 1,324.7 / 1,049.6 | 4,137.4 / 2,702.1 |
| prefix2 | 69,724,964 | 62,305,038 | 7,187.6 / 7,759.1 | 446,754 / 446,699 | 1,641.7 / 1,562.6 | 5,987.3 / 4,253.4 |
| prefix3 | 104,586,932 | 63,928,691 | 9,603.2 / 8,600.3 | 1,125,573 / 1,125,551 | 2,763.2 / 1,746.6 | 4,289.1 / 4,134.6 |

All ten receipts rejected 25 of 25 native mutations. Each third tip
also rejected 25 of 25 Wasm mutations. The increase in proof length
at the third step is concentrated in the matrix proof. Its dot tables
cross the 64-row threshold for transposing fixed link checks, from
48 rows for two children to 72 for three.

## One child

The [stage breakdown](recursion_v03_stages.csv) includes the original
layout and the current one. Each count uses active rows times physical
table width, including constants and any unused lanes in the last row.
Calls are logical invocations before packing. Each WireLink counts once at
its destination. Byte counts include the encoded table, associated ROMs
and incoming bindings, with the remaining bundle framing on its own row.

| Component | Active wires before | Active wires now | Product rows before | Product rows now | .srel bytes before | .srel bytes now |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Step | 41,740,036 | 26,080,474 | 15,489,280 | 4,983,568 | 127,675,697 | 22,141,936 |
| Matrix | 8,954,972 | 8,782,522 | 0 | 0 | 927,820,095 | 38,539,449 |

BLAKE3 explains most of the remaining cost. The step uses 911 ordinary
compressions and 13 XOF blocks for 14,992,088 wires. The matrix spends
6,600,726 wires on 407 compressions. Both components hash the same
private response, residual and canonical image. The direct circuit avoids
the duplicated link commitment. These numbers depend on the current
compression schedule and split protocol.

* **Hashing and Rice.** The original schedule already used compact
  weighted additions and affine bit constraints. The new graph links the
  first 256 output wires directly and emits one compression per row.
  The dynamic counter and flags make this a 16,218-wire table. Forward
  schedule ANDs also implement virtual parity bits, so counts of explicit
  product constraints alone do not measure the work of hashing. The
  step runs 11,843,344 forward ANDs and the matrix runs 3,021,568.
  For the baseline, the schedule counts use the same 7,424 affine
  parity bits per compression including padded lanes. Rice
  decoding runs in the witness builder. The circuit constrains the
  decoded integers, their bounds and the reconstructed transcript.
* **Scalar products.** For one product or a dot of eight, prove
  `sum(x_i y_i) = q P60 + r`. Even for arbitrary 60-bit operands and a
  64-bit unsigned quotient, both sides are below 2^124. The 23 pairwise
  coprime moduli in [the kernel](../../crates/spliff-apps/src/recursion.rs)
  have product 21,536,082,545,183,204,653,317,520,810,938,585,600,
  greater than 2^124. Each congruence has its own bounded quotient.
  Modulo 512 only products below bit nine matter. The other moduli
  use small residue products. This replaces 2,182 ANDs by 785.
  An isolated multiplication has 1,671 wires including 180 port bits and
  two constants. The previous Karatsuba sums already used integer rows.
  The saving comes from reducing operand widths. A one-hot 4-by-4-bit
  product address would need 256 indicators per read in the
  single-chunk layout. Each twist now shares one pointwise NTT16 table
  and uses a separate linear interpolation.
* **Challenge product.** The [nonce check](../../crates/spliff-apps/src/recursion/lattice.rs)
  computes the negacyclic product of the six-bit challenge and 42-bit
  rounded root before restoring the 18 dropped bits. Every absolute
  coefficient is below 64 × 32 × 2^42 = 2^53. A signed 54-bit claim
  differs by less than 2^54. For each of four primes, evaluation at
  all 64 distinct roots of X^64 + 1 checks the whole product modulo
  that prime. Their product is 54,638,232,132,235,009, above 2^54.
  A separate PM60 equation checks the image including the high part.
* **Norm.** Signed Karatsuba squaring uses the input bits directly on
  the diagonal. Eliminating the 256-way byte indicators and replacing
  two 32-bit slacks by bounded checks on the high part reduced the norm
  and its final bound from 5,063,131 to 1,433,866 wires. At the positive
  limit, the low part must have population zero.
* **Fixed key.** Each slot reuses one linear dot product across eight
  rotations and three 20-bit digits. A wrapped coordinate uses a
  precomputed multiple by the fixed twist. The last equation combines
  the digits and checks the transform of `u - e`. The matrix trades
  more copy links for much less repeated key data. It used zero
  product constraints in both layouts.

The compiler checks the sum of absolute shifted coefficients against
2^42 for every kernel row. This includes signed quotient and carry
bits. At 1,024 columns and absolute challenge at most 127 the bound
is strictly below P60/2. The largest measured row L1 for CompactZk was
377,957,121,963, giving a bound of 6,144,070,974,630,528 at 128 columns.
A coefficient budget of 2^47 would exceed P60/2 even at 128 columns. The
existing Lean limb and NTT lemmas cover related identities. The new
CRT circuits, digit layout and their Rust lowering have no new Lean
proof here.

## What the receipts establish

`direct` checks two children in a single folded proof. `split` checks two
children with a pair of proofs. Only the pair is a receipt. The step
digest absorbs each statement digest and its opening commitment in
order. The matrix digest absorbs the same opening commitments in the
same order. Both keys are derived independently from the profile and
child count.

`prefix1` through `prefix3` are consecutive calls to
[Chain::advance](../../crates/spliff-apps/src/recursion/split/chain.rs).
The prover verifies the preceding tip, checks continuity of all existing
opening commitments, and folds the new signed child response including
the reconstructed error under the same child key. It decomposes the
fold into balanced radix-2^22 digits, checks the two images recompose,
then draws a second quinary coin after absorbing both images. It checks
the refreshed opening and its norm. The maximum coordinate is bounded
by 129 × 2^21 at every depth. The bound on the squared norm is
3,264 × (129 × 2^21)^2.

Both proofs bind the preceding tip identifier and refreshed image digest
as context. The reset computation is private and checked on the host.
For a standalone tip the circuits verify **all original direct children**
in the prefix again. This requires linear proving work and a count-specific
key. A caller holding the previous verified tip can additionally check
the transition with `verify_extension`. A tip alone does not certify the
host's reset computation or the provenance of the previous folded proof.
These measurements do not establish constant-work IVC or recursive
verification of the folded PCS format.

## Measurement method

Each CPU run generated three fresh children. The direct and split pairs
use the first two of those same children. Prove times include native
preflight, graph and witness construction and the outer proof or pair.
For an extension they also include the previous tip check and the reset.
Child generation, benchmark file writes and verification of the newly
generated proof are outside the timer. A prefix row reports that extension
alone. Matrix columns are included in the totals. Proof bytes count the
raw SPLF60 payloads. Context bytes count link digests and, for a prefix,
the parent and reset digests. The statement tags and verifier keys are
separate inputs.

Native and Wasm verifiers each ran pinned to one logical CPU with a
prepared key, one warmup and the median of three full checks. Both
include statement derivation and proof decoding. Native verification
also rejected a changed tag and 25 individual bit flips distributed over
the proof payloads of each row. The Wasm adapter uses the multi-table
verifier, imports nothing and checks changed tags, context where present,
and the end of each proof. The final tip also receives the 25-mutation
sweep in Wasm. Empty Wasm mutation columns mean only the short
checks ran.

The machine was a shared Linux x86-64 AMD EPYC Milan VM with 48 vCPUs.
The one-minute loads at the beginning of the 16- and 48-worker runs were
35.97 and 37.64. Each timing is a single observation under load.

## Reproduce

Use Rust 1.99.1 with the wasm32-unknown-unknown target, Node and
Python 3. The measurements used the recursive verifier changes here
with the other crates at db2a46a. If the underlying proof protocol
changes, rebuild both adapters and generate fresh receipts. Run from
the repository root. Select available CPU numbers for the two pinned
checks.

```sh
set -eu
D=$(mktemp -d)
cargo test --locked --release -p spliff-apps --lib \
  --config profile.release.package.spliff-core.codegen-units=2 \
  --no-run --message-format=json-render-diagnostics > "$D/build.jsonl"
T=$(python3 -c 'import json,sys
print(next(r["executable"] for r in map(json.loads,sys.stdin)
           if r.get("executable") and r["target"]["name"]=="spliff_apps"))' < "$D/build.jsonl")
RAYON_NUM_THREADS=16 SPLIFF_RECURSION_PROFILE=1 "$T" --nocapture \
  --exact recursion::split::tests::split_private_link
RAYON_NUM_THREADS=16 "$T" recursion:: --include-ignored --test-threads=1 \
  --skip recursion::split::bench:: --skip recursion::split::tests::split_private_link
bash benchmarks/e2e/recursion_v03_wasm.sh "$D"
for n in 16 48; do
  export SPLIFF_RECURSION_DIR="$D/out$n"
  RAYON_NUM_THREADS=$n "$T" --ignored --exact recursion::split::bench::fixtures --nocapture
  RAYON_NUM_THREADS=1 taskset -c 8 "$T" --ignored --exact recursion::split::bench::native --nocapture
  taskset -c 12 node benchmarks/e2e/recursion_v03.mjs "$D/verify.wasm" "$D/out$n"
  SPLIFF_WASM_TAMPER=1 taskset -c 12 node benchmarks/e2e/recursion_v03.mjs \
    "$D/verify.wasm" "$D/out$n" prefix3
done
python3 -B benchmarks/e2e/recursion_v03.py "$D"
```
