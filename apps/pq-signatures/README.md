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
together. All four reads share one generation. It checks every private
input bit against the packed W rows, checks the segment links and compares
digests across repeated reads. No proof is produced. The `--check-lean32` option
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
verified. `make test` checks the [packing code](test_bands.mm) against
individual bits, tests out-of-order reads and invalid segment rejection,
then runs the short proof with a fresh standalone checker.

## Full batch

The prover and checker write no trace or opening scratch files.
`PQ_RAM_LIMIT_GIB` limits the first opening's digit table and defaults
to 8. Total RSS also includes the packed W/V cache, keys, field tables
and the reverse pass. Run `--check-shapes` for the sizes calculated
from the installed library headers.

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
a `*-spliff.json` result for successful full-batch tamper runs and
removes the files. Add `--keep` to retain the proof and statement
under `tmp/` across interruptions. The script rejects repeated generation, replay and
trace scratch. It reports proof size from `os.path.getsize` only after
standalone verification and the mutation test.

## How the trace enters the proof

The [workers](stream.hpp) run the native signature circuit once, with
one independent segment per bit of a 128-bit NEON vector. Each job owns
whole columns. A vector covers up to 128 one-lane columns, 64 two-lane
columns or 11 eleven-lane columns. The eight-signature case has only
64 live segments and one job. Larger batches use the library's GCD
parallel loop. Unused vector bits never enter the trace.

W and V each have a 32-row staging tile per job. Assertions emit V
without W. The two streams flush independently, with zero padding at
the end. The workers transpose directly into alternating even and odd
block banks in column order. On Metal these banks are shared buffers.
A reader can copy a complete block to the library's destination while
the workers produce later blocks. The callback currently requires one
copy per read.

The library commits W before sampling J, projects W, computes the Gram
matrix from V and then samples the fold coefficients. It packs folded
W into the base-85 opening table once. The later V reads for sumcheck
use the same cache. The prover releases both banks at the start
of the [reverse pass](affine.hpp), which reconstructs the public map
from the circuit. The standalone checker has no cache or
access to the witness.

| Profile | Packed W and V | Opening digits | Fold columns |
|---|---:|---:|---:|
| slh-dsa-8 | 225 MiB | 1.07 GiB | 17 |
| slh-dsa-64 | 1,800 MiB | 3.81 GiB | 18 |
| leanxmss-blake3 | 1,844 MiB | 3.90 GiB | 18 |
| leanxmss-sha256 | 2,828 MiB | 5.98 GiB | 18 |

The digit table includes commitments, projections, folded rows and
other opening data. Its exact layout depends on the library revision.
`trace_ms` measures generation including packing, which overlaps the
commitment. `prove_ms` includes the full opening and serialization,
excluding fixture generation and relation construction. The library's
streamed fold work runs inside its sumcheck timer.

## Fixtures and limits

SLH-DSA-SHA2-128s uses 32-byte messages, one batch context of up to 255
bytes and slot zero. The timed fixtures use the empty context. `make interop`
compares deterministic signatures for contexts of lengths 0, 4 and 255 with
Homebrew OpenSSL. Set `OPENSSL` to its installation prefix if needed.
leanXMSS uses deterministic upper siblings, both layers and the full 32-bit
slot. These are synthetic fixtures.
