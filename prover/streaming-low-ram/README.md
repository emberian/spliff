# Streaming SHA-256 receipts

[The SHA adapter](main.mm) generates a forest from a private random seed.
It writes exactly **32 public bytes** and a separate `SPLF` proof using
[libspliff](../libspliff/include/spliff/zk_prover_verifier.hpp).
The standalone CPU verifier needs the configured leaf count, pinned SHA
cone, digest and proof. It performs no forward trace replay and reports
`public_replay=0`.

## Short checks

Run here on Apple silicon with Xcode C++20 and Python 3.

```sh
export PYTHONDONTWRITEBYTECODE=1
make -j2
python3 -B check_root.py --tamper
./stream --check-trace sha 262144
./stream --check-epochs sha 262144
```

The first check generates a 64-leaf proof in a temporary directory, checks
the public size and proof magic, and verifies it in a separate process.
The optional mutation run includes the digest. The two native checks
validate the large trace and its links. The epoch check also exercises
the signed bit-plane reset. Neither check emits a proof. To keep a
small proof, run the native tools directly.

```sh
./stream prove-zk sha 64 tmp/tree.public tmp/tree.proof
./stream-verify verify-zk sha 64 tmp/tree.public tmp/tree.proof
```

Use matching power-of-two counts from 64 to 262,144. The `prove-root`
and `verify-root` aliases use the same private statement and proof.
Only the private SHA relation is supported by these binaries.

## Tree and proof

A leaf compresses a single 512-bit block from the SHA-256 IV. Each parent
compresses its two child states from the same IV. The final SHA-256 message
contains the ordered roots in big-endian word order with standard padding.
Small cases use up to 256 roots. The large case uses 1,024 columns with
512 lanes each. Each column holds 511 tree nodes and one lane for the
remaining merges or final digest chain. Two more merge levels produce 256
roots. The 128 digest blocks and padding block finish the computation.

[The shared relation](../libspliff/include/spliff/streamed_relation.hpp)
pins IVs, padding and the final digest and links private child and parent
ports. The large layout uses rank 8. The smaller 64- and 256-column
layouts use rank 7.

## Diskless reads

The [trace reader](trace.hpp) keeps a private seed and the final
input of each heap. For each library block request it walks the pinned
cone backwards from the selected W or V rows and retains the operations
needed for that block. The same plan serves every column. The reader
recreates a heap from the seed, transposes its inputs and evaluates
up to 128 nodes per NEON vector. Output goes directly to the caller's
block. The reader trades repeated computation for bounded storage.
It never creates a temporary trace file.

Both checks run the library's full 64-lane evaluator, one heap at a
time. Port digests allow links and pins to be checked across columns.
`--check-trace` also reads every W and V block through the production
callback, hashes the blocks in column order and compares each column
with the full evaluator, including padding.

## Epochs and memory

`--check-epochs` feeds one SHA witness per column to the library's
1,024-column signed fold. Each of its 19 outputs lies in the range
from −130,048 to 130,048. Adding 131,072 and retaining 18 bit planes
per output gives 342 Boolean columns. Each subsequent epoch accepts
682 fresh witnesses alongside the carry. A partial final epoch is
zero padded. The check compares one row of each product against a
direct sum and reconstructs every signed value from its stored bits.
The buffers are reused across epochs.

This is a local arithmetic and trace check. The proof commands use
the library's full forest relation and its original transcript. The
shared prover allocates the full first opening table in memory, over
5 GiB for 262,144 leaves before keys and other workspace. The 45 MiB
RSS target applies successfully to the trace and epoch checks only.
Use `python3 -B check_root.py --large --tamper` for the separate,
memory-intensive full proof test. Use synthetic inputs.
