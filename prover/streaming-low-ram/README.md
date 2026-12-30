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
python3 -B ../../scripts/locked.py python3 -B check_root.py --probes25
./stream --check-trace sha 262144
./stream --check-epochs sha 262144
```

The first check generates a 64-leaf proof in a temporary directory, checks
the public size and proof magic, and verifies it in a separate process.
The 25 probes include five framing changes, eight single-bit proof changes,
four multi-bit proof changes and eight digest changes. The two native checks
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
layouts use rank 7. Both binaries select the shared V8 row weights
described in the [signature driver](../../apps/pq-signatures/README.md#shared-v8-row-weights).
This changes the relation digest. Rebuild both tools before producing a proof.

## Diskless reads

The [trace reader](trace.hpp) keeps a private seed and the final
input of each heap. For each library block request it walks the pinned
cone backwards from the selected W or V rows and retains the operations
needed for two adjacent blocks. The same plan serves every column. The reader
recreates a heap from the seed, transposes its inputs and evaluates
up to 128 nodes per NEON vector. It writes the first block to the caller
and retains at most one following block per side. Each block is 8 MiB
at 1,024 columns. A nonsequential request rebuilds the required slice.
It never creates a temporary trace file.

Both checks run the library's full 64-lane evaluator, one heap at a
time. Port digests allow links and pins to be checked across columns.
`--check-trace` also reads every W and V block through the production
callback, hashes the blocks in column order and compares each column
with the full evaluator, including padding.

## Epochs and memory

`--check-epochs` feeds one SHA witness per fresh column to the library's
1,024-column signed fold. Each of its 19 outputs lies between −130,048
and 130,048. Adding 131,072 and retaining 18 bit planes per output gives
342 Boolean columns. Epoch zero starts with the encoding of zero, which
sets the high plane of every carry to one. Each epoch accepts 682 fresh
witnesses. The check pads the last epoch with zeros, compares one row of
each product against a direct sum and reconstructs every signed value
from its stored bits. The [shared reset checker](../libspliff/include/spliff/epoch_fold.hpp)
reuses the buffers across all 769 epochs. On the M2 Max the arithmetic
check reached 33,046,528 bytes peak RSS. The separate 218-block trace
comparison reached 42,467,328 bytes. Both figures come from
`/usr/bin/time -l` and exclude proof generation.

[The epoch theorem](../../lean/Spliff/CompletenessProofs.lean) assumes
`Stream.Valid` for every epoch. This includes raw Booleanity, fresh-column
circuit constraints and reconstruction of the previous fold. The local
arithmetic check does not supply a proof of those hypotheses. The full
proof uses the original forest topology, which has 218 blocks. It binds
every block image before the projection challenge and the projections,
Gram data and links before the fold. It stores B4 images as 32-bit residues
and folded values in 18 bits. The prover expands their digits per ring
and generates link weights for the live tile. The opening still grows
with the number of blocks. Its compact witness alone occupies 4,782,439,104
bytes. This excludes the reader, keys, reverse pass and opening workspaces.
The 38 MiB target applies to the whole proof process and remains unmet.

Large proofs use Metal for Stage 1 and 512-ring tiles for the first opening.
Set `SPLIFF_CPU=1` to disable Metal. The standalone verifier is CPU-only.
`trace_ms` counts time inside the reader and overlaps the stage timers.
The wall times include launch, setup and file I/O.

## Complete proof measurement

Run the large case with synthetic inputs and several GiB of free memory.

```sh
python3 -B ../../scripts/locked.py python3 -B check_root.py --large --probes25 --keep
```

The script times the prover and standalone verifier under
`/usr/bin/time -l` and cross-checks `stat -f%z` against the filesystem size.
It writes [the result](results/sha-262144-spliff.json) after the positive
control and all mutation checks pass. Omit `--keep` to discard the
public digest and proof after the run.

The [262,144-leaf trial](results/sha-262144-spliff.json) on an M2 Max
started at a one-minute load average of 130.5. This is one run on a
shared machine. It does not establish a hardware limit.

| Measurement | Result |
|---|---:|
| Proof file | 227,567 bytes |
| Prover wall time | 342.215 s |
| Outer proof within that run | 268.925 s |
| Prover peak RSS / footprint | 8,756.4 / 8,753.9 MiB |
| CPU verification / process wall time | 4,823 / 4,849 ms |
| Verifier peak RSS | 332.3 MiB |
| Mutations rejected / elapsed | 25 of 25 / 39.797 s |

The proof exceeds the requested size, time and memory budgets. It
retains the original full-height opening and verifies without replaying
the trace. The low-memory reset check does not participate in this proof.
