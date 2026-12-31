# CPU radix-four folding and partial evaluation

On an AMD EPYC Milan VM, the [AVX2 digit kernels](../src/pcs/x86.rs) reduced
the combined median time for folding and partials by **417.175 ms** per
65,536-row B4 SHA-256 proof. Both timers fell in all five pairs. The full
prover was faster in two pairs. Variation elsewhere in the shared machine's
workload makes the end-to-end result inconclusive.

## Measurements

Times are wall milliseconds with eight Rayon workers pinned to logical CPUs
8, 10, 12, 14, 16, 18, 20 and 22. Each row reports independent medians.
The combined row takes the median of each run's sum. The Stage 2 interval
starts after `commit_z` and ends after `terminal`, including the W₀
commitment, Gram and linear sumchecks, recursive layers and serialization.

| Work | Before (ms) | AVX2 digits (ms) | Ratio |
| --- | ---: | ---: | ---: |
| Dense microbenchmark, fold | 18.656 | 9.449 | 1.974× |
| Dense microbenchmark, partials | 21.754 | 3.376 | 6.444× |
| SHA-256, recursive fold | 330.973 | 86.740 | 3.816× |
| SHA-256, partials including scatter | 253.990 | 80.636 | 3.150× |
| SHA-256, both timers | 586.254 | 169.079 | 3.467× |
| SHA-256, recursive layers | 7,645.828 | 7,504.159 | 1.019× |
| SHA-256, Stage 2 | 10,354.204 | 10,132.026 | 1.022× |
| SHA-256, full prover | 13,095.276 | 13,016.490 | 1.006× |

The [microbenchmark](../src/pcs/layers.rs) compares the previous
`fold_blocks` path (including its existing AVX2 product) and split-weight
loop with runtime dispatch in one binary. It checks identical outputs before
timing seven alternating pairs of 512 complete blocks, 1,048,576 rings in
total. Public weights are prepared outside the timed loops.

The proof measurements use separate release binaries from a common source
snapshot, changing only the CPU digit paths. Both use Rust 1.101.0, default
CPU code generation, ZeroAbortZk, structural zero skipping and fresh proof
randomness. The B4 layout has 20,465 wires and 21,927,032 digit rings across
13 non-leaf layers. W₀ alone has 12,988,720 digit rings, with 2,387 complete
blocks of repeated encoded zero and no all-zero rings in the logical data.
The fold combines those blocks' public coins before multiplying by the
shared nonzero polynomial.

| Pair in execution order | Fold | Partials | Recursive layers | Stage 2 | Full prover |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 before | 330.973 | 241.314 | 7531.096 | 10049.797 | 12880.905 |
| 1 AVX2 digits | 85.274 | 80.046 | 7496.827 | 10132.026 | 13016.490 |
| 2 AVX2 digits | 86.740 | 82.339 | 8098.651 | 10724.918 | 13663.560 |
| 2 before | 332.889 | 253.990 | 7975.176 | 10613.790 | 13435.527 |
| 3 before | 340.793 | 284.182 | 8163.649 | 10763.366 | 13613.413 |
| 3 AVX2 digits | 83.715 | 79.343 | 7504.159 | 10103.225 | 13001.794 |
| 4 AVX2 digits | 87.867 | 82.587 | 7774.452 | 10457.196 | 13231.945 |
| 4 before | 328.822 | 257.432 | 7645.828 | 10354.204 | 13095.276 |
| 5 before | 322.319 | 238.388 | 7644.424 | 10199.788 | 12942.413 |
| 5 AVX2 digits | 100.086 | 80.636 | 7201.722 | 9771.617 | 12393.890 |

## Reproduction

Run on the benchmark host with the same CPU affinity for both binaries.
The profile prints `fold_blocks` and `partials` in the final timing line.
Subtract the `commit_z` elapsed time from the `terminal` elapsed time for
the Stage 2 interval.

```sh
export RAYON_NUM_THREADS=8
cargo test --release -p spliff-prover --lib pcs::
cargo test --release -p spliff-prover --lib bench_digit_kernels -- --ignored --nocapture
cargo build --release -p spliff-prover --features folded-profile --example folded_profile
bin=target/release/examples/folded_profile
"$bin" sha256 65536 b4 layout unused
SPLIFF_FOLDED_TIMINGS=1 "$bin" sha256 65536 b4 2 proof
RAYON_NUM_THREADS=1 "$bin" verify proof
```

The baseline verifier accepted the final optimized proof and rejected 25
single-bit mutations. The VM exposes AVX2. Intel SDE in Skylake Server mode
exercised the AVX-512BW kernels against the same references. The table
contains native timings only.
