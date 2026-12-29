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
```

The first check generates a 64-leaf proof in a temporary directory, checks
the public size and proof magic, and verifies it in a separate process.
The optional mutation run includes the digest. The second command generates
and packs the large trace and checks projected links and pins without
creating a proof. To keep a small proof, run the native tools directly.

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
ports. Packed W and V live in unlinked temporary files. The prover reads
65,536-bit blocks for the shared B4 commitment, projection, Gram and
folding passes. The large layout uses rank 8. The smaller 64- and 256-column
layouts use rank 7. All use the R_36 cascade with the radix-4 carry bridge,
a rank-20 terminal key and 36 blinding rings per terminal column.

## What was measured

On the shared Apple machine, a 262,144-leaf **trace check** used 218 blocks
per column and peaked at 43,679,744 bytes of process RSS. A **64-leaf proof**
of 130,171 bytes took 5,347 ms and peaked at 187,400,192 bytes. The CPU
checker took 509 ms at 46,235,648 bytes. These are single smoke checks
under load. The verifier exceeded 20 ms.

The outer opening writes no scratch files. The prover instead holds the
digits of the first opening table in memory, 5,897,566,976 bytes for
262,144 leaves, and rebuilds the bridge weights tile by tile. The packed
trace of that size is a further 3.7 GB in unlinked files. The large proof,
its 64 MiB RSS goal and the 135-bit security target have not been
demonstrated. Use synthetic inputs.
