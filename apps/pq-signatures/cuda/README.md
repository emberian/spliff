# CUDA signature batches

This prover verifies a whole batch of post-quantum signatures on the GPU and
writes one proof of about 112 KB. A separate CPU program checks the proof
against a profile name and a file of public records. It reads no signature,
trace, key file or prover output other than those two files.

It is an application of the [Ampere compact protocol](../../prover/cuda-tensorcore/README.md#ampere-compact-prover).
The shared [signature circuits](../pq_circuits.hpp) supply the relation.

**Status.** The numbers below come from one sweep on one machine with
reproducible test keys. The protocol's open questions are unchanged. No
argument here establishes extraction across the folds, hiding, or a
post-quantum soundness level. Use test data.

## Measurements

| Workload | Signatures | Compressions | Prove ms | GPU ms | Proof bytes | Verify ms, i9-12900 | Verify ms, Zen 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `leanxmss-blake3` | 1,408 | 413,952 | 1,582.0 (1,567.8 to 1,618.3) | 1,360.2 | 111,873 (111,865 to 111,887) | 373.3 | 312.8 |
| `leanxmss-sha256` | 1,408 | 416,768 | 2,172.1 (2,149.0 to 2,187.5) | 1,908.2 | 112,365 (112,356 to 112,388) | 432.2 | 379.4 |
| `slh-dsa-64` | 64 | 278,528 | 1,411.2 (1,404.4 to 1,437.8) | 1,220.1 | 111,882 (111,859 to 111,887) | 348.2 | 325.1 |

Each entry is a median, followed by the minimum and maximum where given.
[rtx3080.csv](rtx3080.csv) has every column. The prover ran on Windows with
CUDA 13.1, Clang 22.1.8, an i7-10700KF with eight host threads and a GeForce
RTX 3080 with 10 GB on PCIe Gen 3 x16. One process per workload wrote a cold
proof and then five warm proofs with fresh coins. The device showed 0% load
and 821 to 822 MiB in use before each process. A file lock shared by
cooperating jobs was held for the sweep. It coordinates those jobs and does
not isolate the machine from other work.

* **Prove ms** is wall time for one warm proof. It starts with the batch
  bytes in host memory and ends after both output files are written and
  closed. It covers the public records, statement binding, the upload,
  on-device signature verification, commitments, sumchecks, folds, the
  opening and serialization. It excludes reading the batch file and the
  work done once per process: building the routing program, creating the
  CUDA context, loading kernels, installing keys and allocating the arena.
  The cold proofs took 2,079.5, 2,731.7 and 1,934.1 ms from entry to `main`,
  including that work and excluding process creation.
* **GPU ms** sums CUDA event intervals around the kernel groups.
* **Proof bytes** is the length of the `.proof` file. The Gaussian response
  is Rice coded, so the length varies. The verifier also needs the public
  file, which has 68 bytes per signature: 95,744 bytes for either leanXMSS
  batch and 4,352 for SLH-DSA.
* **Verify ms** is the verifier's own timer from entry to `main` through
  its last check. It includes reading both files, building the routing
  program and transposing the public circuit. It excludes process startup.
  Each figure is the median of nine separate processes, restricted to one
  thread on logical CPU 2, cycling over the five warm proofs. The host's
  benchmark lock was held. Peak resident memory was about 160 MB.
* Explicit device allocation was 5.17, 6.08 and 4.69 GiB. This excludes
  the CUDA context, driver allocations and pinned host memory. The proving
  process peaked at 576, 587 and 522 MiB of working set.
* The terminal response of a warm proof needed at most 3, 5 and 3 attempts.

Median wall and GPU time per phase, in milliseconds:

| Phase | `leanxmss-blake3` | `leanxmss-sha256` | `slh-dsa-64` |
|---|---:|---:|---:|
| Trace | 63.1 / 57.4 | 84.6 / 79.1 | 142.9 / 141.7 |
| Commit | 180.7 / 180.2 | 254.3 / 253.8 | 147.1 / 146.7 |
| Projection | 17.0 / 16.9 | 24.1 / 24.1 | 14.0 / 13.9 |
| Gram | 37.7 / 37.3 | 40.5 / 40.1 | 14.3 / 14.0 |
| Leaf sumcheck | 25.2 / 24.3 | 25.2 / 24.3 | 27.6 / 26.8 |
| Bridge | 340.2 / 205.7 | 445.0 / 290.8 | 300.7 / 185.2 |
| Outer opening | 917.1 / 838.4 | 1,292.8 / 1,196.9 | 763.8 / 692.0 |

The trace phase uploads the batch and verifies every signature. The bridge
includes the host's transpose of the public circuit. The outer opening is
the recursive cascade and the joint terminal proof, and takes more than half
of each run. Each cell is a median of its own column, so a column need not
sum to the median total. File output is in the total only.

## Workloads

| Workload | Columns | Segments | Copies | Compressions per segment | Blocks per column | Rows per column |
|---|---:|---:|---:|---:|---:|---:|
| `leanxmss-blake3` | 1,024 | 2 | 3 | 147 | 143 | 9,371,648 |
| `leanxmss-sha256` | 1,024 | 2 | 3 | 148 | 203 | 13,303,808 |
| `slh-dsa-64` | 512 | 8 | 1 | 544 | 235 | 15,400,960 |

A column holds one segment of each of its signatures. The leanXMSS batches
use 512 columns per segment and three signatures per column. That gives
1,536 places for 1,408 signatures, so the last 128 places repeat the start
of the batch and the device evaluates 451,584 and 454,656 compressions.
SLH-DSA fills its 512 columns exactly.

The [fixture program](fixture.cpp) signs with the parent directory's native
code. leanXMSS uses four validators, 32-bit slots and both height-16 layers.
SLH-DSA-SHA2-128s uses 64 keys, pure signing with an empty context and
32-byte messages. For each of the 64 it requires OpenSSL to accept the
signature and to reject it after one changed authentication path bit, through
`EVP_DigestVerify` on an `SLH-DSA-SHA2-128s` key. The measured batches were
regenerated byte for byte against OpenSSL 3.5.5. Their SHA-256 digests are:

```text
ba4ba3973dc28680447f31176c01629f37097391fe6479c53b4b2106ea0f3915  leanxmss-blake3.batch
9c293aa9ab6231000e8aa11bbbd6aedabb41f65ded14f8d63421813da0b2334b  leanxmss-sha256.batch
ff2a6020f5b9e7bcbcc082aef1473c51240ed1f79f3fb8e2e823c4cd6e2e5889  slh-dsa-64.batch
```

## Files

A batch is a headerless sequence of records. Each has a 16-byte public seed,
a 16-byte root, a 32-byte message and the signature. A leanXMSS signature is
a little-endian 32-bit slot, then the bottom and top layers, each with a
16-byte nonce, 58 chain values and 16 siblings of 16 bytes. SLH-DSA uses the
standard 7,856-byte order.

The public file has one 68-byte record per signature: seed, root, message and
slot. SLH-DSA has a zero slot. The proof starts with a digest of the profile,
the count, these records, their expansion into per-segment inputs, the routing
program and the protocol parameters. The verifier recomputes it from the
profile name and the public file.

## Relation

The [router](relation.hpp) replays the shared leanXMSS and SLH-DSA segment
circuits. It records additions, negations, disjunctions and equality rows
over wire numbers, and one 832-bit call for every compression: chaining
value, block, length and flags in, 256 bits out. One compression circuit
serves every call. [The staging script](stage.py) derives it from the
protocol's hash circuit by making those four fields inputs.

On the device, [the kernels](signature.cuh) expand the batch into bit planes
and evaluate the router level by level, computing each digest in native
words. The packed trace then recomputes every compression gate by gate and
compares its output with the routed digest. A failed equality row or a
digest mismatch stops the prover with `REJECT signature relation`.
[The schedule](scheduling.inc) orders the levels and [the arena](memory.inc)
reuses one allocation for the trace, bridge and cascade layouts.

Each column starts with two blocks for the values entering and leaving its
segment. The projections of all blocks are committed before the challenge.
Random weights then tie the projection of one column's outgoing block to
that of the incoming block in the column holding the same signatures' next
segment. Signed equality rows inside each column bind both blocks to the
router's wires.

The verifier's [transpose](pullback.hpp) reverses the compression circuit
once, carries its port weights back through the router and adds the
contribution of the public records. [The driver](driver.cpp) passes the
resulting claim to the unchanged cascade and terminal opening.

At this size the first Q36 layer needs 30 Boolean coordinates, so each mask
bank grows from 59 to 63 entries. Proofs are not interchangeable with the
native Ampere prover's.

## Reproduce

Stage a build directory from this one. The checkout must contain revision
`7129425`, which the staging script reads with `git archive`.

```sh
python3 -B stage.py /path/to/new-build
```

Copy the staged directory to each machine. On Linux x86-64 with AVX2, GCC
with C++20 and OpenMP, and libcrypto, build the verifier and, with OpenSSL
3.5 or newer, the fixtures.

```sh
sh host.sh
sh fixture.sh
for w in leanxmss-blake3 leanxmss-sha256 slh-dsa-64; do ./fixture $w $w.batch; done
```

Put the three batches in the staged directory on the CUDA host. With Visual
Studio 2022 Community, LLVM with OpenMP and CUDA 13.1, run from `cmd.exe`:

```bat
build.cmd
powershell -NoProfile -ExecutionPolicy Bypass -File with_lock.ps1 -Script measure.ps1
```

[measure.ps1](measure.ps1) waits for an idle device, proves each workload
six times and writes `results`. To prove one batch directly, put LLVM's
`bin` directory on `PATH` for the OpenMP runtime.

```bat
pq_cuda_prove1024.exe leanxmss-blake3 leanxmss-blake3.batch demo 0
```

That writes `demo-0.public` and `demo-0.proof` and refuses to overwrite.
Use `pq_cuda_prove512.exe` for `slh-dsa-64`. The last argument is the number
of warm proofs after the first, at most five. Copy `results` to the Linux
hosts and check a pair in the staged directory:

```sh
./pq_cuda_verify leanxmss-blake3 results/leanxmss-blake3-1.public results/leanxmss-blake3-1.proof
```

Time the verifier under the host's benchmark lock, then join the records
from this directory.

```sh
flock "$LOCK" sh verify.sh results > verify.csv
python3 -B report.py /path/to/results i9_12900=/path/to/verify.csv zen5=/path/to/other.csv > rtx3080.csv
```

[report.py](report.py) requires six trials per workload, proof files that
match the reported lengths and stay under 115,000 bytes, and nine accepted
verifications per workload and CPU.

## Negative controls

```sh
for w in leanxmss-blake3 leanxmss-sha256 slh-dsa-64; do python3 -B controls.py batches $w /path/to/new-build; done
```

```bat
build.cmd control
powershell -NoProfile -ExecutionPolicy Bypass -File with_lock.ps1 -Script controls.ps1
```

```sh
python3 -B controls.py check leanxmss-blake3 /path/to/controls --bin /path/to/new-build
```

[controls.py](controls.py) writes three invalid batches per workload. One
changes a bit of a WOTS chain value, one changes a bit of an authentication
path sibling and one exchanges the messages of two records. The first two
leave the public file unchanged.

The prover refuses each of them. To test the verifier as well,
`build.cmd control` makes a second prover that requires a violated row and
then continues. It also omits the prover's own tests of two equations that
would stop it first. It commits to the invalid trace and completes the
protocol. [controls.ps1](controls.ps1) checks both behaviours, and that the
control build refuses a valid batch. Never use the control build to prove.

The check then requires, for one valid proof per workload:

* acceptance with its own public file;
* rejection of the three control proofs, and of the message exchange proof
  against the original public file;
* rejection against a public file with exchanged messages, rotated records,
  or one changed bit in a seed, root, message, last message or slot;
* for leanXMSS, rejection under the other hash's profile name and against
  the other hash's public file;
* rejection of 25 changes from the [repository mutation suite](../../scripts/test_proof_tampering.py):
  five frame edits, eight single-bit and four multi-bit proof edits and eight
  public-record edits.

A rejection counts only as exit status 1 with a `REJECT` line. A crash,
signal or timeout fails the run.

On the measured build the prover refused all nine invalid batches and the
control build refused all three valid ones. Both verifier hosts accepted all
18 proofs of the sweep and the three valid control-run proofs. Each rejected
38 cases per leanXMSS workload and 35 for SLH-DSA, 111 in total, with no
false accept. The control proofs failed in the terminal opening with
`REJECT invalid opening`. Every changed statement failed with
`REJECT statement binding`. A trace of the verifier's system calls showed
only shared libraries, the processor count, the public file, the proof and
the OpenSSL configuration being opened, and no socket.

These controls exercise one prover strategy, a faithful run on an invalid
witness. They are evidence about the implementation and no substitute for a
soundness proof.

## Limits

* One sweep of five warm proofs per workload on one device. The Windows
  build script and the x86-64 verifier are the only tested targets.
* The prover verifies signatures on the device as part of the trace. There
  is no separate native validation pass, and nothing checks that the
  messages or keys mean anything to the caller.
* The batch sizes and arities are fixed by the three profiles.
* The verifier binary embeds its parameter tables and is about 119 MB.
