# SLH-DSA and leanXMSS batch verification

The [aggregate driver](aggregate.mm) uses the shared
[libspliff prover and verifier](../../prover/libspliff/include/spliff/zk_prover_verifier.hpp).
The proof is the library's `SPLF` wire. The separate [public file](statement.hpp)
contains the circuit kind, count, context and ordered seed, root, message and
slot records. The CPU checker reconstructs the circuit and segment links from
these records. It receives no signatures, private trace or prover scratch.

| Profile | Signatures | Segments per signature | Columns | Lanes per column | Blocks per column |
|---|---:|---:|---:|---:|---:|
| slh-dsa-8 | 8 | 8 | 64 | 1 | 225 |
| slh-dsa-64 | 64 | 8 | 256 | 2 | 450 |
| leanxmss-blake3 | 1,408 | 2 | 256 | 11 | 461 |
| leanxmss-sha256 | 1,408 | 2 | 256 | 11 | 707 |

## CUDA batches

The [CUDA prover](cuda/README.md) is a separate application of the Ampere
compact protocol to the three full batches, with its own wire, public file
and standalone CPU verifier. On an RTX 3080 its warm median proving times
were 1.58 s for `leanxmss-blake3`, 2.17 s for `leanxmss-sha256` and 1.41 s
for `slh-dsa-64`, with proofs of about 112 KB. Its
[measurements](cuda/rtx3080.csv), negative controls and limits are described
there. The rest of this page concerns the Metal driver.

## Short checks

Run from this directory on Apple silicon with Xcode C++20 and Python 3.

```sh
export PYTHONDONTWRITEBYTECODE=1
make -j2 aggregate tmp/test_adjoint tmp/test_tiles tmp/test_shared tmp/test_metal tmp/test_epochs
./tmp/pq_prove --check-shapes
./tmp/test_shared
./tmp/test_metal
./tmp/test_epochs slh-dsa-8
./tmp/pq_prove --check-trace slh-dsa-8
./tmp/pq_prove --check-lean32 leanxmss-blake3
./tmp/pq_prove --check-lean32 leanxmss-sha256
./tmp/test_adjoint leanxmss-blake3
./tmp/test_tiles 11
python3 -B check_aggregate.py --hash-test --tamper
```

`--check-shapes` builds the four layouts, checks mask capacity and prints
the size of the first opening table. `--check-trace PROFILE` generates the
fixture and runs four sweeps over W, W, V, then W and V together.
These require five single-side traversals. The check compares every private
input bit against the packed W rows, checks the segment links and compares
digests across repeated reads. No proof is produced. The `--check-lean32` option
runs the same two-layer circuit on 32 signatures in 64 columns.
[The adjoint test](test_adjoint.mm) accepts the same four profile names.
It compares the verifier's linear map on W with a direct evaluation of the
packed V rows in the last lane of the first and last columns. It uses
32 signatures for either leanXMSS circuit.

[The tile test](test_tiles.mm) proves the hash-test relation below three
times with a fixed seed. It compares a fully expanded witness and bridge
against compact storage with 4,096-ring tiles and 64-ring tiles. The last
case uses Metal by default and answers nine sumcheck rounds from tiles.
All three proofs must verify
and agree byte for byte. The argument is the number of lanes per column,
from 1 to 30.

[The arithmetic test](test_shared.mm) checks compact B4 and signed fold
digits against direct base-85 encoding, including the most positive and
negative permitted folds. It compares both reconstructed V8 endpoints
with direct extension-field dot products at all three arities. It also
compares parallel generation of B4 blinding coins with the serial sampler.

The separate `--hash-test` smoke relation runs a leanXMSS BLAKE3 hash per
segment with linked private messages.
It has its own transcript domain, public input encoding and explicit verifier
flag. A successful hash test provides no evidence that a full signature batch
verified. `make test` checks the [packing code](test_bands.mm) against
individual bits, tests out-of-order reads and invalid segment rejection,
then runs the short proof with a fresh standalone checker.

## Full batch

The prover and checker write no trace or opening scratch files.
`PQ_RAM_LIMIT_GIB` limits the first opening's resident witness and defaults
to 8. Total RSS also includes the packed W/V buffers, keys, field tables
and the reverse pass. Run `--check-shapes` for the sizes calculated
from the installed library headers.

Choose an unused output path. The writer creates both files exclusively.
The default prover uses the library's Metal Stage 1 kernels. Set
`SPLIFF_CPU=1` for CPU proving. Verification is CPU-only.

```sh
./tmp/pq_prove slh-dsa-8 tmp/example.proof
./tmp/pq_verify tmp/example.proof.public tmp/example.proof
python3 -B ../../scripts/locked.py python3 -B check_aggregate.py --probes25
```

[check_aggregate.py](check_aggregate.py) accepts a profile and an optional
`--tamper` flag. It proves once, verifies the pair in a fresh process under
`/usr/bin/time -l`, optionally mutates the proof and the public file, records
a `*-spliff.json` result for successful full-batch tamper runs and
removes the files. Add `--keep` to retain the proof and statement
under `tmp/` across interruptions. The script checks the traversal count, rejects verifier replay or trace scratch,
and cross-checks `stat -f%z` against the filesystem size. Both processes run
under `/usr/bin/time -l`. The command above runs
all four profiles with five framing changes, eight single-bit proof changes,
four multi-bit proof changes and eight public-input changes per positive
control. Use `--tamper` for the longer 37-probe run.

## Measured full batches

Each row is a single M2 Max run with synthetic inputs and the Metal prover.
Load is the one-minute system load average at launch. All five framing,
twelve bit and eight public-input mutations were rejected for each pair.
CPU verification is the checker timer. The linked records also give
process wall times and both RSS and footprint in bytes.

| Profile | Proof bytes | Prover wall s | Outer s | CPU verify ms | Prover RSS / footprint MiB | Tamper s | Load |
|---|---:|---:|---:|---:|---:|---:|---:|
| [leanxmss-blake3](results/leanxmss-blake3-spliff.json) | 198,229 | 297.891 | 269.918 | 3,677.6 | 6,018.7 / 6,013.8 | 26.469 | 87.0 |
| [leanxmss-sha256](results/leanxmss-sha256-spliff.json) | 236,446 | 460.383 | 410.788 | 5,193.6 | 9,624.9 / 9,632.7 | 43.994 | 68.7 |
| [slh-dsa-8](results/slh-dsa-8-spliff.json) | 146,588 | 86.117 | 80.232 | 2,109.9 | 2,702.4 / 2,545.7 | 17.675 | 237.5 |
| [slh-dsa-64](results/slh-dsa-64-spliff.json) | 196,572 | 243.061 | 217.296 | 4,157.0 | 7,280.5 / 7,340.5 | 35.098 | 30.1 |

The trials ran under varying contention and do not establish a hardware
limit. All four miss the time, size and memory goals. The outer opening
takes most of the proving time. The older records without the
`-spliff` suffix measure a different workload and omit this full proof.

## How the trace enters the proof

The [workers](stream.hpp) evaluate one segment per live bit of a
128-bit NEON vector. Each worker owns whole columns. A vector covers
up to 128 one-lane columns, 64 two-lane columns or 11 eleven-lane
columns. Only live bits participate in the assertion check.

Each side has two packed block buffers. A worker transposes 32 rows
at a time and publishes a block once its columns are complete. The reader
copies the block to the prover and releases that slot for reuse. A tile
with 11 lanes can straddle two slots. Workers may write the beginning of
the next slot before publishing the current one. W and V run independently
because assertions emit V without W. No complete trace is retained.

The prover traverses W for the commitment, W for projection, V for Gram,
both sides for folding and V twice more for the leaf sumcheck. That makes
seven single-side traversals. Regenerating these rows trades CPU time for
bounded trace storage. The prover drops both buffers before the
[reverse pass](affine.hpp). The checker reconstructs the public map
without access to either buffer.

| Profile | Packed W and V capacity | First opening witness in bytes | Fold columns |
|---|---:|---:|---:|
| slh-dsa-8 | 2 MiB | 845,019,008 | 17 |
| slh-dsa-64 | 8 MiB | 3,140,114,496 | 18 |
| leanxmss-blake3 | 8 MiB | 3,216,852,352 | 18 |
| leanxmss-sha256 | 8 MiB | 4,933,238,080 | 18 |

These capacities exclude workers, fixture data, Metal allocations, keys,
field tables and adjoint tape. The first opening still contains every
block's commitments, projections and folded rows. C uses 32-bit residues
and Z uses biased 16-bit values. Each consumer expands the digits it needs.

The [Metal check](test_metal.mm) compares both B4 kernels with the CPU at
all three arities and reports median GPU time over eleven dispatches.
The column kernel loads each 256-bit ring once into threadgroup memory
and contracts its transforms against every rank row. The prover selects
it at 64 columns. The comparison at 256 varied under load and the old
kernel was faster at 1,024, so both keep the existing dispatch. B4 runs
concurrently with coin generation. The NEON
sampler uses the same XOF counters and full-precision thresholds as
the scalar sampler.

For Metal leaf reads the two Fp3 mixers are already combined with each
row of the fold matrix to evaluate the Gram claim. Tables of 256 subset
sums per eight columns use these same coefficients to map packed V
straight to a pair of field values. The Metal test checks all 65,536
pairs against an explicit CPU fold and two independent dot products.

`trace_ms` measures time in reader calls, including waits and copies.
It overlaps the stage timers. `fold_ms` includes folding, packing and contraction
inside the leaf sumcheck and is subtracted from `sumcheck_ms`.
`prove_ms` includes proof serialization and writing, excluding fixture and
relation construction. The wall times include startup and setup.

## Shared V8 row weights

Both applications select `StreamedRelation::V8::SharedRows`. The relation
digest includes a new domain, so the prover and verifier must be upgraded
together. Other streamed callers default to the previous domain.

For row i the verifier computes the product of its adjoint, lane equality
weight and mask scaling in Fp3. It splits the three reduced coordinates
into seven 9-bit limbs once. For each block and folded column, the prover
forms the dot products of these limbs with each of the three base-85
planes of Z. Each dot product has absolute value at most
`65536 × 511 × 42 = 1,406,533,632`. The two original mixers enter the
prime-61 carry equations when reconstructing the endpoints. This halves
the number of V8 block sums. Aligning hop columns to 256 data rings lets
the verifier fold their high equality weights across all T columns
before visiting the rows. All blocks still participate in V4, V5,
the circuit relation and the segment links.

## Signed carry diagnostic

[The reset test](test_epochs.mm) reads W once in 65,536-row bands.
It packs 288 carry planes and up to 224 fresh columns, folds to 18 signed
outputs and reconstructs every output from the stored planes. It checks
a rotating row against direct dot products and rejects coefficients whose
positive or negative sums can exceed the signed 16-bit range. The worst
case at 512 columns is 65,024. Set `SPLIFF_CPU=1` for a CPU comparison.
The carry occupies 2.25 MiB inside the 4 MiB of packed inputs.
For example, 461 bands of 256 columns take 527 resets. This single W
traversal reached 78.3 MiB peak RSS on the M2 Max, including the fixture
and workers. The eight-signature case used 65 resets and 32.2 MiB on
Metal. Its final carry matched the CPU result.

This diagnostic checks arithmetic only. The proof supports arities
64, 256 and 1,024. A 512-column proof would need parameters and checks
for carry reconstruction, circuit wires crossing bands, the per-epoch
commitment and projection equations, and the masked sumcheck endpoints.
The verifier would also need openings for the epoch messages used to
derive Fiat–Shamir challenges. A commitment root alone does not supply
these values. Even before headers, 16 pairs of Fp3 elements at 61 bits
per coordinate take 732 bytes per epoch, or 337,452 bytes at 461 epochs.

## Fixtures and limits

SLH-DSA-SHA2-128s uses 32-byte messages, one batch context of up to 255
bytes and slot zero. The timed fixtures use the empty context. `make interop`
compares deterministic signatures for contexts of lengths 0, 4 and 255 with
Homebrew OpenSSL. Set `OPENSSL` to its installation prefix if needed.
leanXMSS uses deterministic upper siblings, both layers and the full 32-bit
slot. These are synthetic fixtures.
