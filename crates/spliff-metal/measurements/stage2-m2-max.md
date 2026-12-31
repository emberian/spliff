# Metal 4 Stage 2 on M2 Max

The machine has 38 GPU cores and 96 GiB of unified memory. These are
wall-clock milliseconds for one proof at a time with six Rayon threads.
Each cell shows the median of three runs with resident digits disabled
and the median of three runs with them enabled. The middle pair ran
in reverse order. All runs used the same optimized test executable.
The shared checkout was changing during testing, so the Metal crate
and harness used a fixed set of Cargo release dependencies with
optimization level 3, one codegen unit and LTO off. This build predates
the concurrent NEON changes in the prover's packed range path.

| Workload | Resident layers | W₀ commitment (ms) | Recursive layers (ms) | Stage 2 (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| RV64IM state_rollup | 5 | 756.5 → 250.1 | 1,741.9 → 1,018.7 | 2,839.2 → 1,775.6 | 1.60× |
| RV64IM SHA-256 | 5 | 310.0 → 174.7 | 799.5 → 670.9 | 1,215.5 → 1,068.7 | 1.14× |
| 64K BLAKE3 | 6 | 2,412.0 → 365.6 | 3,700.4 → 2,586.2 | 6,570.5 → 3,582.2 | 1.83× |
| 64K SHA-256 | 6 | 2,874.3 → 469.0 | 3,962.8 → 2,919.2 | 7,283.5 → 3,995.9 | 1.82× |

Stage 2 spans the end of `commit_z` through the end of `terminal`.
It includes W₀, Gram and linear sumchecks, recursive layers and the
terminal opening. The layer timer includes commitments for subsequent
layers, range checks, partials, folds and the leaf. The medians for each
phase are computed independently. They need not sum to the median total.

| Workload | Partials (ms) | Digit folds (ms) |
| --- | ---: | ---: |
| RV64IM state_rollup | 60.2 → 25.7 | 53.4 → 13.6 |
| RV64IM SHA-256 | 21.4 → 11.3 | 13.5 → 8.9 |
| 64K BLAKE3 | 139.0 → 82.5 | 111.9 → 28.1 |
| 64K SHA-256 | 221.8 → 105.5 | 168.1 → 32.3 |

The two subphase counters are cumulative host spans within the recursive
layers. They include setup, result handling and synchronization. GPU
command timestamps were disabled for the comparison.

## Run-to-run variation

Other jobs shared this machine. The Stage 2 totals below are rounded to
the nearest millisecond and listed in trial order.

| Workload | Baseline (ms) | Resident (ms) |
| --- | ---: | ---: |
| RV64IM state_rollup | 2,143 / 2,839 / 3,110 | 1,776 / 1,341 / 1,832 |
| RV64IM SHA-256 | 1,214 / 1,216 / 1,702 | 1,134 / 736 / 1,069 |
| 64K BLAKE3 | 5,353 / 8,979 / 6,570 | 2,759 / 4,839 / 3,582 |
| 64K SHA-256 | 7,134 / 12,726 / 7,283 | 3,996 / 4,591 / 3,740 |

## What was checked

The baseline declines only `resident_digits`. It retains Metal replay and
allows the prover to select its normal fallback, including the CPU packed
codes path for large narrow layers and Metal stripes where applicable.
The accelerated cases fail if a resident layer downloads its digits.
Both modes use `ZkStructuralZeroSkip` and `ZeroAbortZk`.

Each case compares the panel commitment digest, folded Z and folded B4
commitment against `CpuEngine` with identical replay seeds. Each hiding
receipt verified and rejected all 25 single-bit mutations. Fresh masks
and terminal randomness make independent receipts differ bytewise.
Separate tests compare the two 256-entry marginals, every six-point
grid, the final bound value, block commitments, partials and folded
coefficients to CPU arithmetic. They also exercise a rejected challenge,
signed overflow, padding, repeated zeros and unaligned output.

In a separate diagnostic pass, `digits::tests::large_range` used
1,048,589 physical rings at width 8,192. GPU time was 77.1 ms for the
prefix and 1,089.9 ms for the remaining 28 rounds. These command
timestamps exclude host transcript work.

## Reproduction

Use one test name per invocation. The application cases are
`state_rollup` (a 1,024-block example chain), `rv_sha256` (65,536
retirements), `blake3_64k` and `sha256_64k` (65,536 pinned-IV rows each).

```sh
export CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=6 CARGO_PROFILE_RELEASE_LTO=off
export SPLIFF_FOLDED_TIMINGS=1
unset SPLIFF_METAL_TIMINGS SPLIFF_METAL_BASELINE
case_name=sha256_64k
SPLIFF_METAL_BASELINE=1 cargo test --release -p spliff-metal --features stage2-tests \
  --test stage2 "$case_name" -- --ignored --exact --nocapture
cargo test --release -p spliff-metal --features stage2-tests \
  --test stage2 "$case_name" -- --ignored --exact --nocapture
```

For the kernel comparisons, substitute one of
`digits::tests::range_grids_match_dense_e4`,
`digits::tests::resident_blocks_partials_and_fold`,
`digits::tests::folded_response_overflow` or
`pm60::signed_blocks_match_cpu` in the command below.

```sh
cargo test --release -p spliff-metal --lib digits::tests::range_grids_match_dense_e4 -- --exact
```
