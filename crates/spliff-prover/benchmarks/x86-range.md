# Packed range and signed projections on x86-64

On an AMD EPYC Milan VM, eight AVX2 workers reduced median bucket time by
**559.757 ms** for a 65,536-row B4 SHA-256 proof. The full prover was
faster in all five alternating pairs. The host was shared, and unrelated
phases varied considerably. Use the per-kernel measurements when sizing
individual optimizations.

## Proof timings

These are wall milliseconds with Rust 1.101.0, the workspace release profile,
default CPU code generation and eight Rayon workers on CPUs 16, 20, 24, 26,
32, 36, 42 and 46. Both binaries used the same source snapshot for PCS,
including the [digit kernels](pcs-digits.md), and fresh proof randomness.
The snapshot predates the wider folded layout. Its first layer has 1,623,576
logical rings and the receipt is about 1,372 KiB. The pairs measure the range
changes before the separate inverse normalization optimization below.

| Phase | Before (ms) | AVX2 (ms) | Ratio of medians |
| --- | ---: | ---: | ---: |
| Range weights, including encoding | 205.471 | 191.245 | 1.074× |
| Buckets | 813.950 | 254.193 | 3.202× |
| Tail | 4,178.534 | 3,918.556 | 1.066× |
| Range total | 5,458.720 | 4,542.571 | 1.202× |
| Recursive layers | 8,013.896 | 7,433.724 | 1.078× |
| Full prover | 13,407.225 | 13,230.600 | 1.013× |

Range total is the median of the per-run sum of `range_weights`, `buckets`,
`prefix`, `third` and `tail`. The later rounds also reuse the fixed-multiplier
tables until the remaining width falls below a vector.

| Pair | First run | Buckets before | Buckets after | Full before | Full after |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Before | 1,098.483 | 254.193 | 15,330.861 | 13,789.687 |
| 2 | After | 772.808 | 246.475 | 13,360.466 | 12,709.472 |
| 3 | Before | 876.148 | 254.988 | 13,407.225 | 12,957.950 |
| 4 | After | 780.061 | 251.176 | 13,361.138 | 13,230.600 |
| 5 | Before | 813.950 | 260.422 | 15,656.793 | 14,019.961 |

## Single-core measurements

Each row gives median milliseconds per batch on CPU 38. The first six
workloads and the bucket scatter used nine alternating pairs. The two NTT
rows used eleven runs per implementation. The old NTT already used AVX2.
For the inverse, the scalar reference took 28.149 ms. Both vector widths
now compute `(a - (a mod 8) P) / 8` and correct one possible borrow.

| Batch | Before (ms) | AVX2 (ms) | Ratio |
| --- | ---: | ---: | ---: |
| Encode one warm 512-byte ring 262,144 times | 20.715 | 1.531 | 13.530× |
| 32,768 rows × 64 fixed E4 multipliers | 31.403 | 9.241 | 3.398× |
| Prepared WeightFold, 2,048 rows × 4,096 columns | 18.427 | 4.305 | 4.280× |
| Four router projections, 256 × 2,048 | 4.582 | 1.497 | 3.061× |
| Four gate/up projections, 1,024 × 2,048 | 18.280 | 5.141 | 3.556× |
| Four down projections, 2,048 × 512 | 9.237 | 2.916 | 3.168× |
| 4,194,304 bucket updates across 256 codes | 13.210 | 7.069 | 1.869× |
| Inverse normalization, 524,288 × 64 words | 7.770 | 5.888 | 1.320× |
| Plain normalization, 524,288 × 64 words | 4.665 | 4.480 | 1.041× |

The projection timings include [matrix transposition and challenge preparation](../../spliff-cpu/src/freivalds.rs).
The prepared fold and fixed E4 products time reuse after preparation. The
scatter benchmark isolates the additions and carries on a small working set.
The proof timer includes the full 65,536-entry histogram and its reduction.

Only AVX2 was exposed to the VM. Intel SDE in Ice Lake mode exercised the
AVX-512BW encoder, IFMA products, VNNI projection and AVX-512F normalization.
Nehalem mode exercised portable fallbacks. Differential tests cover all
65,536 codes, repeated bucket carries, field extrema, the full signed byte
cross product, tail columns and rows, and the maximum accepted dot length.
A separate proof after the final normalization change took 12,841.326 ms
with 247.377 ms in buckets. It is outside the five paired runs. The baseline
verifier accepted this proof and rejected all 25 single-bit mutations.

## Reproduction

Run the encoding, product and prepared projection microbenchmarks with
one worker. Use the same CPU mask for both proof binaries. The example
prints the individual range timers and writes a receipt for verification.

```sh
export RAYON_NUM_THREADS=1
cargo test --release -p spliff-prover --lib bench_range_weights -- --ignored --nocapture
cargo test --release -p spliff-cpu --lib bench_weight_fold -- --ignored --nocapture
cargo test --release -p spliff-prover -p spliff-cpu -p spliff-core -p spliff-apps --lib -- \
  range:: freivalds:: topology:: affinity:: field::ntt16:: co_inference::dense::
cargo build --release -p spliff-prover --features folded-profile --example folded_profile
bin=target/release/examples/folded_profile
RAYON_NUM_THREADS=8 SPLIFF_FOLDED_TIMINGS=1 "$bin" sha256 65536 b4 2 proof
"$bin" verify proof
```
