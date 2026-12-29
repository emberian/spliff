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
make -j2 aggregate tmp/test_adjoint tmp/test_tiles
./tmp/pq_prove --check-shapes
./tmp/pq_prove --check-trace slh-dsa-8
./tmp/pq_prove --check-lean32 leanxmss-blake3
./tmp/pq_prove --check-lean32 leanxmss-sha256
./tmp/test_adjoint leanxmss-blake3
./tmp/test_tiles 11
python3 -B check_aggregate.py --hash-test --tamper
```

`--check-shapes` builds the four layouts, checks mask capacity and prints
the size of the first opening table. `--check-trace PROFILE` generates the
fixture and reads the whole trace four times: W, W, V, then W and V
together. It checks the private links and requires every read of a block
to return the same bits. No proof is produced. The `--check-lean32` option
runs the same two-layer circuit on 32 signatures in 64 columns.
[The adjoint test](test_adjoint.mm) accepts the same four profile names.
It compares the verifier's linear map on W with a direct evaluation of the
packed V rows in the last lane of the first and last columns. It uses
32 signatures for either leanXMSS circuit.

[The tile test](test_tiles.mm) proves the hash-test relation below with a
fixed seed three times: with bridge weights for every ring at once, in
tiles of 4,096 rings, and in tiles of 64 rings with nine sumcheck rounds
answered from tiles. The three proofs must be identical byte for byte. Its
argument is the number of lanes per column, from 1 to 30.

The separate `--hash-test` smoke relation runs a leanXMSS BLAKE3 hash per
segment with linked private messages.
It has its own transcript domain, public input encoding and explicit verifier
flag. A successful hash test provides no evidence that a full signature batch
verified. `make test` runs this short proof with a fresh standalone checker.

## Full batch

The prover and the checker write no scratch files. The prover holds the
digits of the first opening table in memory for the whole proof, 1.07 to
5.98 GiB ([sizes below](#how-the-trace-enters-the-proof)). It refuses a
profile whose table exceeds `PQ_RAM_LIMIT_GIB`, which defaults to 8.

Choose an unused output path. The writer creates both files exclusively.
The default prover uses the library's Metal Stage 1 kernels. Set
`SPLIFF_CPU=1` for CPU proving. Verification is CPU-only.

```sh
./tmp/pq_prove slh-dsa-8 tmp/example.proof
./tmp/pq_verify tmp/example.proof.public tmp/example.proof
```

[check_aggregate.py](check_aggregate.py) accepts a profile and an optional
`--tamper` flag. It proves once, verifies the pair in a fresh process under
`/usr/bin/time -l`, optionally mutates the proof and the public file, records
a `*-spliff.json` result for full batches and removes the files. Older
measurements in the results directory describe a different implementation.

## How the trace enters the proof

[Bit-sliced workers](stream.hpp) retain their hash state across bands and
pack W and V into one band held in memory. Nothing of the trace is written
to disk. Stage 1 reads the blocks in six sweeps: W for the commitments, W
for the projections, V for the Gram matrix, W and V together for folding
and the first three leaf sumcheck rounds, V for rounds three to five, and V
for the folded leaf table. A sweep that returns to the first block runs the
circuit again, so a proof costs six trace generations. Each read supplies
65,536 bits per column. Eleven live lanes use a virtual 16-lane cube with
zero padding. Adjacent segments share private input ports. Their equations
enter the shared opening alongside the projected and folded witness. The
[reverse pass](affine.hpp) derives the public linear map from an operation
tape. The prover and the checker both hold the tape and the resulting row
weights in memory, about 650 MiB for SLH-DSA.

All profiles use rank-7 Shared-Block B4 and the shared radix-4 carry bridge,
R_36 cascade, rank-20 terminal key and 36 blinding rings per terminal column.

The first opening table holds every block commitment, projection and
folded row as base-85 digits, in rings of 64. A block of 65,536 trace bits
contributes 280 rings of commitment alone, more than the block itself.
The table's size therefore follows the trace and not the column layout.
The prover keeps the digits and nothing else at full height. It rebuilds
the bridge weights 4,096 rings at a time in each sweep over the table, one
sweep for the lifts and one per three sumcheck rounds. After six or nine
rounds the two field tables are small enough to build.

| Profile | Rings | Of which commitments | Of which folded rows | Digits held | Sumcheck variables | Rounds from tiles | Field tables |
|---|---:|---:|---:|---:|---:|---:|---:|
| slh-dsa-8 | 17,941,799 | 4,032,000 | 11,750,400 | 1.07 GiB | 28 | 6 | 512 MiB |
| slh-dsa-64 | 63,818,122 | 32,256,000 | 24,883,200 | 3.80 GiB | 29 | 6 | 1 GiB |
| leanxmss-blake3 | 65,377,806 | 33,044,480 | 25,491,456 | 3.90 GiB | 29 | 6 | 1 GiB |
| leanxmss-sha256 | 100,261,872 | 50,677,760 | 39,094,272 | 5.98 GiB | 30 | 9 | 256 MiB |

## Fixtures and limits

SLH-DSA-SHA2-128s uses 32-byte messages, one batch context of up to 255
bytes and slot zero. The timed fixtures use the empty context. `make interop`
compares deterministic signatures for contexts of lengths 0, 4 and 255 with
Homebrew OpenSSL. Set `OPENSSL` to its installation prefix if needed.
leanXMSS uses deterministic upper siblings, both layers and the full 32-bit
slot. These are synthetic fixtures.

## What was measured

MEASURED
