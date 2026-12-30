# Folded linear sumcheck on SHA-64K

Measured 2026-12-30 on the v0.3.0 CPU prover.

The 65,536-row SHA-256 acceptance test produced three-column ZeroAbortZk
proofs on both builds. Mean linear sumcheck time went from
3,820.1 ms to 1,091.7 ms (3.50×). The
[earlier four-column measurements](l1_blocks_and_gpu_folded.md)
use another schedule and different processors.

| Run | Build | Load at start | Linear ms | PCS layers ms | Proving s | Peak MiB | Proof bytes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Original | 35.65 | 3488.929 | 2194.494 | 23.214 | 2489.3 | 147871 |
| 2 | Optimized | 36.86 | 919.557 | 1991.012 | 19.132 | 2430.8 | 147861 |
| 3 | Optimized | 35.63 | 1263.881 | 2349.495 | 17.878 | 2511.8 | 147858 |
| 4 | Original | 35.72 | 4151.278 | 2618.729 | 23.854 | 2458.5 | 147873 |

Each run used a fresh process on a shared Linux x86-64 CPU (EPYC Milan,
AVX2), one hardware thread on each of 16 physical cores. The builds
shared the same application, CPU backend and verifier snapshot. They
differed in the E4 sum of products, the folded linear prover and the
PCS grid and scatter. Load is the one-minute average at launch. These four
observations include contention and do not isolate PCS scatter time.
The test verified every proof and rejected 25 mutations per proof.
The terminal opening uses fresh randomness. A separate comparison with
fixed test randomness matched all proof bytes, sumcheck rounds and folded
transcript anchors for SHA-256 with 128 and 65,536 rows, the RV64IM SHA-256
guest, a 2,000-row AND circuit and a ragged two-table case.

## Space and work

The 20,562 wires occupy 322 live rings in each of 512 panels. Each
coefficient row stores 64 pairs of 32-byte E4 values. Grouping by
projection row and the high bits of the inner factor reduces this
buffer from 164,864 rows (644 MiB) to 1,024 × 4 rows (16 MiB), a
40.25× reduction. Peak memory above covers the entire test, including the Gram stage.

The signed contraction still visits the outer signs for each live ring
and projection row. With independent Bin1 factors, one quarter of these
products are nonzero on average. The prover adds the corresponding
integer rows before applying the 18 field weights. The six coefficient
folds also supply the left factors for the padded transpose. For aligned
Z planes the next 12 folds share the same column weights. The prover
then restores all 36 planes before mixing chunks.

## Solana slot 482658242

A separate CPU run used the 48-table capture with the selected SPL
transfer, the slot and its successor shreds, and the bank journal.
The relation had `log_j = 36`, 2,191,970 live projection rings and
493,990,648 rings in W₀. Its J coefficient buffer held 65,536 rows
(256 MiB). The linear sumcheck took 21,369.543 ms. The 291,145-byte
standalone proof verified. This run used the same thread count and
build settings as the SHA comparison. The [earlier six-table receipt](l1_blocks_and_gpu_folded.csv)
covers a different relation.

## Reproduce SHA-64K

Use Rust 1.99.1 and the same CPU affinity for both binaries. The phase
time is the `folded linear_sumcheck` interval. The test reports proving
time separately from verification. The table uses GNU time's maximum
resident set size of the test executable.

```sh
export RUSTFLAGS="-C target-cpu=native"
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export RAYON_NUM_THREADS=16 SPLIFF_FOLDED_TIMINGS=1
cargo test --locked --release -j16 -p spliff-prover --test hash64k -- \
    --ignored --exact sha256_64k_standalone --nocapture
```
