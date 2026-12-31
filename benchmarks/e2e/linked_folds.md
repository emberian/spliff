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

The original automatic B4 route required one unlinked table. The
standalone verifier applied the same restriction. Hash jobs fit this
shape. Signature and RV64IM jobs need a schedule for the whole bundle,
including tables with different widths and different final panel lengths.
The linked route checks each width against the Stage 1 layout and each
constraint against K before using a common challenge across tables.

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
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_PROFILE_RELEASE_PANIC=unwind
cargo build --release -p spliff-cli --example linked_folds
export BATCH_DIR=batch RAYON_NUM_THREADS=6 SPLIFF_FOLDED_TIMINGS=1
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
LTO disabled. The signature series used
`MALLOC_ARENA_MAX=3` and `MALLOC_MMAP_THRESHOLD_=131072`. The repeat
and the matched RV64IM series use the default allocator settings.
These are single observations on a busy shared machine.
Preparation builds the witness. Proving excludes device startup,
verification and the mutation loop. Peak RSS is Linux process VmHWM
through proving, including preparation. It excludes device-local VRAM.
All reported proofs passed hiding verification and rejected 25
independent one-bit changes distributed across the encoded receipt.

| Vulkan job | Count | K | PM60 W₀ rings | B4 W₀ rings | Prepare ms | Prove s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| SLH-DSA-SHA2-128s | 16 | 1,024 | 12,038,648 | 3,112,984 | 88.2 | 14.16 | 952 |
| SLH-DSA-SHA2-128s | 64 | 1,024 | 48,127,864 | 6,614,040 | 124.3 | 32.94 | 1,483 |
| leanXMSS BLAKE3 | 1,300 | 1,024 | 44,457,848 | 6,614,040 | 59.8 | 16.52 | 1,461 |
| leanXMSS BLAKE3 | 1,408 | 1,024 | 44,457,848 | 6,614,040 | 62.7 | 19.66 | 1,471 |

The PM60 counts use the default K = 128. The 64-signature SLH job
used 5,952 hash rows, 64 statement rows, 4,928 path rows and 78,400
chain rows. Process RSS peaked at about 30 MiB during
preparation. The large peak occurs during proving. The B4 layout
reduces W₀ by 7.28×. On Vulkan, about 7.8 MiB of trace words crossed
to the host for links. The host can regenerate large digit layers in
bounded blocks if the device declines a range pass.

A repeat with the default allocator settings took 14.46 s and peaked
at 1,474 MiB for 64 SLH signatures. The CPU completed the same job
in 467.69 s at 1,536 MiB. This CPU run preceded the latest changes
to the tree node tables. Timing varied with concurrent workloads.

The leanXMSS SHA-256 native dataset was unavailable. A separate
streaming check repeated the valid unit-test fixture. At 1,300 and
1,408 records the Vulkan runs took 30.63 and 50.45 s and peaked at
1,652 and 1,666 MiB respectively. Both used K = 1,024 and 12,313,624
W₀ rings. Generating range weights one device shard at a time
reduced peak RSS from 2,064 and 2,079 MiB. Repeated rows can change
timing in structural mode.

## Matched Vulkan runs

These pairs use the same executable, inputs and stream implementation.
PM60 used K = 128. Prepare time is from the automatic B4 run. The
rollup count is in blocks, ML-DSA counts signatures and the other
guests count retired instructions. Fibonacci uses the compact terminal
profile. All other jobs use the zero-abort profile.

| Job | Count | B4 K | PM60 W₀ | B4 W₀ | Prepare ms | PM60 s | B4 s | PM60 MiB | B4 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `state_rollup` | 1,024 | 512 | 1,482,616 | 450,584 | 200.0 | 5.85 | 4.26 | 863 | 750 |
| `fibonacci` | 65,536 | 32 | 34,680 | 86,040 | 1.2 | 2.20 | 1.67 | 380 | 393 |
| `sha256` | 65,536 | 32 | 99,832 | 181,272 | 31.0 | 1.69 | 2.37 | 405 | 485 |
| `chacha20` | 65,536 | 32 | 108,024 | 249,880 | 26.9 | 2.35 | 2.59 | 452 | 492 |
| `ipv4` | 65,536 | 32 | 75,256 | 181,272 | 15.4 | 2.39 | 1.97 | 410 | 438 |
| `mul_chain50` | 65,536 | 64 | 65,400 | 187,416 | 11.8 | 1.42 | 1.73 | 389 | 424 |
| `ml-dsa-44` | 64 | 128 | 1,367,928 | 1,090,456 | 76.9 | 4.84 | 5.56 | 964 | 966 |
| `ml-dsa-44` | 256 | 256 | 3,145,592 | 2,181,656 | 190.3 | 8.72 | 9.32 | 1,131 | 1,163 |

The 1,024-block rollup covers 15,138,816 retirements. Proving
throughput increased from 2.59 to 3.55 million retirements per
second. Its 190,474-wire row fits the wider linked B4 layout. In
nine paired preparation runs with alternating order, the median
fell from 321.5 ms to 211.0 ms after parallelizing guest execution.
Each worker checks the compiled program counters and exit status.
The host compares balances, heights and public root junctions.

The small RV guests illustrate the padding cost. Each participating
table pays for at least one group of column images even when it has
only one row. At 65,536 retirements all five had larger W₀ with B4.
Both ML-DSA sizes used fewer rings and took longer in this series.
In an earlier pair with the allocator settings from the signature
series, ML-DSA-44 at 64 went from 8.15 to 7.58 s and at 256 from
12.82 to 13.22 s. Load varied enough to reverse some small differences.
Measure the full job before extrapolating from a hash-only benchmark.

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
