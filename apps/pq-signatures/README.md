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

## Short checks

Run from this directory on Apple silicon with Xcode C++20 and Python 3.

```sh
export PYTHONDONTWRITEBYTECODE=1
make -j2 aggregate tmp/test_adjoint
./tmp/pq_prove --check-shapes
./tmp/pq_prove --check-trace slh-dsa-8
./tmp/pq_prove --check-lean32 leanxmss-blake3
./tmp/pq_prove --check-lean32 leanxmss-sha256
./tmp/test_adjoint leanxmss-blake3
python3 -B check_aggregate.py --hash-test --tamper
```

`--check-shapes` builds the four layouts, checks mask capacity and prints
the size of the first opening table. `--check-trace PROFILE` generates the
fixture and reads the whole trace four times in the prover's order: W, W,
V, then W and V together. It checks the private links and requires every
read of a block to return the same bits. No proof is produced. The
`--check-lean32` option runs the same two-layer circuit on 32 signatures
in 64 columns.
[The adjoint test](test_adjoint.mm) accepts the same four profile names.
It compares the verifier's linear map on W with a direct evaluation of the
packed V rows in the last lane of the first and last columns. It uses
32 signatures for either leanXMSS circuit.

The separate `--hash-test` smoke relation runs a leanXMSS BLAKE3 hash per
segment with linked private messages.
It has its own transcript domain, public input encoding and explicit verifier
flag. A successful hash test provides no evidence that a full signature batch
verified. `make test` runs this short proof with a fresh standalone checker.

## Full batch

**No full profile can be proved yet.** The trace is generated in memory,
but the outer opening of the shared library still needs 45 to 257 GiB of
scratch files ([sizes below](#how-the-trace-enters-the-proof)). The prover
therefore stops before writing anything when that lower bound exceeds
`PQ_SCRATCH_LIMIT_GIB`, which defaults to 1. Raise it only on a volume
with that much room.

Choose an unused output path. The writer creates both files exclusively.
The default prover uses the library's Metal Stage 1 kernels. Set
`SPLIFF_CPU=1` for CPU proving. Verification is CPU-only.

```sh
./tmp/pq_prove slh-dsa-8 tmp/example.proof
./tmp/pq_verify tmp/example.proof.public tmp/example.proof
```

[check_aggregate.py](check_aggregate.py) accepts a profile and an optional
`--tamper` flag. It verifies one pair in a fresh process, records a
`*-spliff.json` result for full batches and removes the files. Older
measurements in the results directory describe a different implementation.

## How the trace enters the proof

[Bit-sliced workers](stream.hpp) retain their hash state across bands and
pack W and V into one band held in memory. Nothing of the trace is written
to disk. Stage 1 reads the blocks in four sweeps: W for the commitments, W
for the projections, V for the Gram matrix, then W and V together for
folding. A sweep that returns to the first block runs the circuit again,
so a proof costs four trace generations. Each read supplies 65,536 bits
per column. Eleven live lanes use a virtual 16-lane cube with zero padding.
Adjacent segments share private input ports. Their equations enter the
shared opening alongside the projected and folded witness. The
[reverse pass](affine.hpp) derives the public linear map using a temporary
operation tape, which both the prover and the checker keep in an unlinked
file.

All profiles use rank-7 Shared-Block B4 and the shared radix-4 carry bridge,
R_36 cascade, rank-20 terminal key and 36 blinding rings per terminal column.

The first opening table holds every block commitment, projection and
folded row as base-85 digits, in rings of 64. A block of 65,536 trace bits
contributes 280 rings of commitment alone, more than the block itself.
The table's size therefore follows the trace and not the column layout.
The library keeps this table, five bridge weight tables and two field
tables of 2^variables entries in unlinked files.

| Profile | Rings | Of which commitments | Of which folded rows | Digits | Sumcheck variables | Scratch lower bound |
|---|---:|---:|---:|---:|---:|---:|
| slh-dsa-8 | 17,941,799 | 4,032,000 | 11,750,400 | 1.07 GiB | 28 | 45.2 GiB |
| slh-dsa-64 | 63,818,122 | 32,256,000 | 24,883,200 | 3.80 GiB | 29 | 163.5 GiB |
| leanxmss-blake3 | 65,377,806 | 33,044,480 | 25,491,456 | 3.90 GiB | 29 | 167.5 GiB |
| leanxmss-sha256 | 100,261,872 | 50,677,760 | 39,094,272 | 5.98 GiB | 30 | 256.8 GiB |

The lower bound counts only the bridge tables of the commitments and
folded rows. The two field tables add 64 bytes per entry each, 32 GiB
together for 28 variables. Proving in memory needs a prover that
regenerates this table from the trace on each pass, as Stage 1 now does
for W and V. That prover does not exist.

## Fixtures and limits

SLH-DSA-SHA2-128s uses 32-byte messages, one batch context of up to 255
bytes and slot zero. The timed fixtures use the empty context. `make interop`
compares deterministic signatures for contexts of lengths 0, 4 and 255 with
Homebrew OpenSSL. Set `OPENSSL` to its installation prefix if needed.
leanXMSS uses deterministic upper siblings, both layers and the full 32-bit
slot. These are synthetic fixtures.

## What was measured

Single runs on a shared Apple M2 Max under heavy load from other jobs.

| Profile | Blocks per column | Seconds per trace sweep | Peak RSS of four sweeps | Trace scratch |
|---|---:|---:|---:|---:|
| slh-dsa-8 | 225 | 1.0 to 1.2 | 25,067,520 B | 0 |
| slh-dsa-64 | 450 | 4.1 to 7.5 | 109,707,264 B | 0 |
| leanxmss-blake3 | 461 | 2.0 to 4.2 | 168,853,504 B | 0 |
| leanxmss-sha256 | 707 | 4.1 to 7.8 | 166,281,216 B | 0 |

All four shapes passed. All four full traces passed the private-link check
and returned identical W and V on every sweep. Both 32-signature leanXMSS
batches passed the trace and adjoint checks. These runs prove nothing about
the signatures: they exercise the trace source only.

The only proof exercised end to end is the hash test. It took 4,223 ms
to prove at 248 MiB peak RSS and wrote 130,152 bytes. The standalone
checker took 565 ms at 44 MiB, and rejected 673 of 673 mutations of the
proof and public file. Its single block never repeats a trace generation.

No full signature proof exists, so there is no proof size, proving time or
verification time to report for the four profiles. The 360 MiB peak RSS
limit and the 135-bit security estimate have not been established either.
The 25 ms verification goal was missed by the hash test.
