# Linked B4 application proofs

A standalone receipt with `columns = 5` uses B4 column commitments.
The terminal opening still uses PM60. A receipt with `columns = 3` uses
PM60 for the column commitments as well. The number in the receipt
does not tell us whether a GPU kept the trace resident.

For a linked fold, all tables use the same K. Each table stacks its
own panels using its own wire stride, up to 1,048,576 bits per stack.
The automatic schedule estimates the column, response, projection and
Gram costs from the public geometry. The verifier derives the same
schedule and checks every panel count. A linked K of 1,024 uses a
separate transcript domain. Existing unlinked B4 receipts retain
their 32-panel cap. Small jobs can still use direct proofs.

The SLH-DSA WOTS handoffs and the leanXMSS key distribution now use
strided copy bindings. Rebuild serialized application keys from the
public records. The state rollup statement includes the application
trailer after the 100 public bytes per block. Use the statement
exported with the proof, including that trailer.

## Reproduction

Build the [single-process benchmark](../../crates/spliff-cli/examples/linked_folds.rs)
in release mode and start a fresh process per measurement. Use the
[native batch files](README.md) for the tree signatures. The ML-DSA-44
example generates its own inputs.

```sh
cargo build --release -p spliff-cli --example linked_folds
export BATCH_DIR=batch RAYON_NUM_THREADS=6 SPLIFF_FOLDED_TIMINGS=1
export MALLOC_ARENA_MAX=3 MALLOC_MMAP_THRESHOLD_=131072
target/release/examples/linked_folds slh-dsa-64 64 vulkan auto
target/release/examples/linked_folds leanxmss-blake3 1408 vulkan auto
target/release/examples/linked_folds ml-dsa-44 256 vulkan auto
target/release/examples/linked_folds state_rollup 1024 cpu pm60
target/release/examples/linked_folds state_rollup 1024 cpu auto
target/release/examples/linked_folds sha256 65536 vulkan wide
```

Use `cpu`, `vulkan`, `metal` or `cuda` to select an engine. The `auto`
route uses the application dispatcher. The `pm60` route forces the
original column family on the same engine. The `wide` route requests
K = 1,024 for a linked job with at least 513 active rows in one table.
Here `sha256` means the RV64IM guest. To examine schedules without
proving, use the prover's `folded_profile` example with the
`folded-profile` feature, the `b4` mode and the `layout` profile.
That example uses `rv64im` for the SHA-256 guest.

The default structural mode allows access patterns and timing to
depend on the witness. Use `--privacy constant-time` for the dense
path. The memory and timing results below apply to structural mode.

## Measurements

One proof per process on Linux with a Core i9-12900, six Rayon workers
and a Radeon RX 6750 XT. The release build used 16 codegen units with
LTO disabled. The allocator used up to three arenas and a 128 KiB
mmap threshold for the Vulkan and large signature runs. These are
single observations on a busy shared machine.
Preparation builds the witness. Proving excludes device startup,
verification and the mutation loop. Peak RSS is Linux process VmHWM
through proving, including preparation. It excludes device-local VRAM.
All reported proofs passed hiding verification and rejected 25
independent one-bit changes distributed across the encoded receipt.

| Vulkan job | Count | K | PM60 W₀ rings | B4 W₀ rings | Prepare ms | Prove s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| SLH-DSA-SHA2-128s | 16 | 1,024 | 12,038,648 | 3,112,984 | 93.1 | 13.47 | 954 |
| SLH-DSA-SHA2-128s | 64 | 1,024 | 48,127,864 | 6,614,040 | 85.6 | 28.52 | 1,462 |
| leanXMSS BLAKE3 | 1,300 | 1,024 | 44,457,848 | 6,614,040 | 101.1 | 29.35 | 1,459 |
| leanXMSS BLAKE3 | 1,408 | 1,024 | 44,457,848 | 6,614,040 | 120.8 | 21.76 | 1,496 |

The PM60 counts use the default K = 128. The 64-signature SLH job
used 5,952 hash rows, 64 statement rows, 4,928 path rows and 78,400
chain rows. Process RSS peaked at about 30 MiB during
preparation. The large peak occurs during proving. The B4 layout
reduces W₀ by 7.28×. On Vulkan, about 16.4 MiB of trace words crossed
to the host for links. The host can regenerate large digit layers in
bounded blocks if the device declines a range pass.

The CPU also completed the 64-signature SLH job with the same column
schedule. It took 467.69 s and peaked at 1,536 MiB. A full PM60
baseline for the tree jobs exceeded the available memory budget even
at 16 SLH signatures. The PM60 ring counts above come from layout
inspection. They are insufficient to infer a time or memory ratio.

## Matched Vulkan runs

These pairs use the same executable, inputs and stream implementation.
PM60 used K = 128. Prepare time is from the automatic B4 run. The
rollup count is in blocks, ML-DSA counts signatures and the other
guests count retired instructions. Fibonacci uses the compact terminal
profile. All other jobs use the zero-abort profile.

| Job | Count | B4 K | PM60 W₀ | B4 W₀ | Prepare ms | PM60 s | B4 s | PM60 MiB | B4 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `state_rollup` | 1,024 | 512 | 1,482,616 | 450,584 | 198.4 | 6.40 | 5.09 | 666 | 632 |
| `fibonacci` | 65,536 | 32 | 34,680 | 86,040 | 2.9 | 2.22 | 2.67 | 347 | 355 |
| `sha256` | 65,536 | 32 | 99,832 | 181,272 | 25.3 | 2.76 | 3.70 | 378 | 422 |
| `chacha20` | 65,536 | 32 | 108,024 | 249,880 | 50.3 | 3.14 | 3.68 | 398 | 418 |
| `ipv4` | 65,536 | 32 | 75,256 | 181,272 | 17.5 | 2.92 | 2.85 | 360 | 380 |
| `mul_chain50` | 65,536 | 64 | 65,400 | 187,416 | 8.0 | 1.36 | 1.46 | 348 | 372 |
| `ml-dsa-44` | 64 | 128 | 1,367,928 | 1,090,456 | 164.2 | 5.72 | 6.09 | 804 | 811 |
| `ml-dsa-44` | 256 | 256 | 3,145,592 | 2,181,656 | 238.5 | 10.92 | 11.77 | 1,066 | 943 |

The 1,024-block rollup covers 15,138,816 retirements. Proving
throughput increased from 2.37 to 2.97 million retirements per
second. Its 190,474-wire row fits the wider linked B4 layout. In
nine paired preparation runs with alternating order, the median
fell from 321.5 ms to 211.0 ms after parallelizing guest execution.
Each worker checks the compiled program counters and exit status.
The host compares balances, heights and public root junctions.

The small RV guests illustrate the padding cost. Each participating
table pays for at least one group of column images even when it has
only one row. At 65,536 retirements all five had larger W₀ with B4.
Both ML-DSA sizes used fewer rings, but the smaller vector did not
translate into lower wall time here. Measure the full job before
extrapolating from a hash-only benchmark.

## Matched CPU runs

The CPU comparison used the same guest counts and terminal profiles.
Peak RSS is rounded down to whole MiB. These runs preceded the
interpreter's decoded-opcode cache and used the default mmap threshold.

| Guest | PM60 s | B4 s | PM60 MiB | B4 MiB |
|---|---:|---:|---:|---:|
| `state_rollup` | 54.90 | 24.45 | 729 | 672 |
| `fibonacci` | 5.61 | 6.49 | 256 | 308 |
| `sha256` | 6.35 | 10.31 | 345 | 483 |
| `chacha20` | 7.43 | 10.04 | 357 | 381 |
| `ipv4` | 6.23 | 11.60 | 324 | 321 |
| `mul_chain50` | 5.85 | 12.09 | 289 | 483 |
