# Fused CUDA tree commitments on A100

At 65,536 inputs, the fused tree took **one third of the GPU time** for
non-leaf blocks on both workloads. The [12 samples](a100_fused_tree.csv)
compare the dense CUDA implementation at `9a74b13` with the same source
plus the tree and digit transfer changes. Both builds used the wide PCS
layout and the same standalone B4 example.

| Workload | Blocks before → after (ms) | Block speedup | Prove before → after (ms) | Prove time saved |
| --- | ---: | ---: | ---: | ---: |
| SHA-256 | 146.807 → 48.908 | 3.00× | 6,701.409 → 6,050.870 | 9.7% |
| Keccak | 537.122 → 178.868 | 3.00× | 15,074.984 → 14,548.574 | 3.5% |

Each column shows the median of three runs per build. The second pair
reversed the order. Every pair improved on both metrics. The machine was
shared, and SHA-256 proof time varied by up to 1.93 s within one build.
The small sample and overlapping wall times limit how precisely we can
attribute the end-to-end change to the kernel.

## What the counters measure

`blocks_gpu_ms` sums CUDA events in the `blocks` phase across all non-leaf
layers. It excludes the initial C and Z commitments, transfers and host
work. Before fusion it sums `splf_spectrum` and `splf_tree_dot`. After
fusion the latter event covers the butterfly, twelve dots and split
reduction together. The zero in `spectrum_gpu_ms` means there was no
separate launch. `prove_ms` is elapsed time through proof generation.

The old kernel stored 1,024 bytes for every active ring. The new kernel
keeps each frequency in a register through all twelve products. It writes
12 × 128 reduced field elements per 128-column split, or 96 bytes per
column in a full split, to existing scratch. This removes the 128 MiB
spectrum allocation. Actual DRAM traffic depends on caching, duplicate
blocks, skipped zero rings and padding. For `sm_80`, `ptxas` reported
128 registers per thread for `digit_tree` and 110 for `splf_tree`, with
zero spill loads or stores in either kernel.

Both builds already retained the digit buffer across blocks, range,
partial evaluations and folding. The digit source uploads stayed at
232,099,200 bytes for SHA-256 and 813,158,784 bytes for Keccak. The key
suffix shrank from a 65,536-byte basis to 128 bytes of roots. The
streamed fallback packs four radix-four digits per byte. Separate CUDA
tests check its transfer sizes and every range round.

All 12 receipts passed `verify` and `verify_hiding` and rejected 25 of 25
single-bit changes each. For each workload, the statement and relation
files matched byte for byte across all runs. Proofs use fresh randomness.
The example uses `ZkStructuralZeroSkip`. The integrated builds passed
45/45 CUDA library tests and then 46/46 after a test for retained W0
coefficients was added. Both runs included the GPU tests normally marked
ignored. They compared the fused tree output bit for bit with CPU
transforms and dot products in `ZkStructuralZeroSkip` and `ZkConstantTime`.
A separate rebuild with updated pinned uploads passed all 12 focused tests.

## Reproduction

The shared NVIDIA A100-SXM4-40GB used driver 580.82.07, CUDA 13.0.88,
Rust 1.101.0 and eight Rayon workers. Run these commands for each build
with a separate output directory per sample.

```sh
unset SPLIFF_SREL_DIR
export RUSTFLAGS="-C target-cpu=native" RAYON_NUM_THREADS=8 K=1024
export SPLIFF_FOLDED_TIMINGS=1 SPLIFF_CUDA_TIMINGS=1
cargo build --release --locked -j6 -p spliff-cuda --features spliff-apps --example standalone
for case in sha256 keccak; do
    target/release/examples/standalone cpu+cuda b4 "$case" 65536 "receipts/$case"
done
unset K SPLIFF_FOLDED_TIMINGS SPLIFF_CUDA_TIMINGS
cargo test --release --locked -j6 -p spliff-cuda --features spliff-apps --lib -- --include-ignored --test-threads=1
```
