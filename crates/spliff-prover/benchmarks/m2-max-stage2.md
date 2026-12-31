# SHA-256 stage two on M2 Max

This comparison predates the [wide PCS layout](pcs-layout.md).

Both cases used 65,536 rows, rustc 1.98.0-nightly (91fe22da8), Cargo release builds, ZeroAbortZk and structural zero skipping. Columns 5 used B4 and columns 3 used PM60. Both opened a 244-ring leaf. The earlier layout could not fit the PM60 case. Both sides below use the same 65,536-block layout with 1,623,576 and 11,645,432 logical W₀ rings respectively.

The machine was shared. One-minute load averages at run boundaries ranged from 121 to 303 on 12 cores. The wall times include descheduling. Each final sealing pair ran the baseline first and the optimized version second on eight Rayon workers. These are individual observations under contention. Two earlier pairs are shown separately below. The CPU rows give a second measure of the work. All times are milliseconds, with speedup equal to before divided by after.

## Seal and verify

| Span | Columns 5 before | After | Speedup | Columns 3 before | After | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Full proof, wall | 15,496.479 | 11,717.284 | 1.32× | 109,543.459 | 71,242.281 | 1.54× |
| Full proving process, CPU | 100,820.000 | 71,390.000 | 1.41× | 702,500.000 | 431,800.000 | 1.63× |
| Stage 2 through opening | 12,695.606 | 8,938.626 | 1.42× | 99,207.503 | 61,041.589 | 1.63× |
| W₀ commitment | 1,724.000 | 1,701.275 | 1.01× | 15,974.393 | 13,519.548 | 1.18× |
| Recursive opening | 10,499.092 | 6,793.331 | 1.55× | 81,021.490 | 46,277.643 | 1.75× |
| Warm verify, wall | 78.602 | 62.639 | 1.25× | 101.179 | 88.169 | 1.15× |
| Warm verify, CPU | 78.431 | 62.480 | 1.26× | 101.154 | 88.146 | 1.15× |
| Verifier layers, wall | 59.948 | 45.443 | 1.32× | 87.650 | 76.013 | 1.15× |
| Verifier prefix key, wall | 51.733 | 38.645 | 1.34× | 53.728 | 43.022 | 1.25× |
| Verifier leaf, wall | 1.910 | 1.881 | 1.02× | 1.862 | 1.812 | 1.03× |

Stage 2 sums `commit_w0`, `gram_sumcheck`, `linear_sumcheck` and `layers`. The full proof includes witness processing and the terminal proof. Proving CPU is process user plus system time from `/usr/bin/time -p`, including setup and fixture output, rounded to 10 ms. For warm verification both implementations read the same proof. Each had two warmups followed by 21 timed calls to `vk.verify_hiding` on one thread. Call order alternated by pair. Each reported verifier span is its own median. CPU used the macOS process CPU clock.

## Prover spans

These are inclusive wall times. Some overlap, including Libra with the range rounds. `w0_source` includes the key dot products and higher levels. `weighted_rings` sums the sparse and matrix operator spans including their bookkeeping. `partials` measures internal digit blocks and their scatter. The first two prefix rounds use the 16- and 256-pattern tables.

| Span | Columns 5 before | After | Speedup | Columns 3 before | After | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `w0_digits` | 63.583 | 68.446 | 0.93× | 455.266 | 439.710 | 1.04× |
| `w0_source` | 1,643.679 | 1,614.620 | 1.02× | 15,403.818 | 12,956.579 | 1.19× |
| `next_source` | 1,390.707 | 1,390.949 | 1.00× | 10,071.604 | 8,766.131 | 1.15× |
| `hide_source` | 8.264 | 7.909 | 1.04× | 11.244 | 9.070 | 1.24× |
| `hide_tree` | 15.084 | 14.984 | 1.01× | 18.767 | 17.350 | 1.08× |
| `gram_sumcheck` | 66.633 | 53.892 | 1.24× | 426.690 | 259.326 | 1.65× |
| `linear_sumcheck` | 405.881 | 390.128 | 1.04× | 1,784.930 | 985.072 | 1.81× |
| `weighted_rings` | 85.563 | 77.935 | 1.10× | 358.452 | 191.890 | 1.87× |
| `weighted_sparse` | 17.531 | 15.747 | 1.11× | 4.837 | 2.298 | 2.10× |
| `weighted_matrix` | 68.032 | 62.188 | 1.09× | 353.615 | 189.592 | 1.87× |
| `partials` | 375.262 | 216.790 | 1.73× | 3,037.967 | 1,970.905 | 1.54× |
| `fold_blocks` | 2,062.082 | 123.235 | 16.73× | 16,999.891 | 922.225 | 18.43× |
| `buckets` | 347.094 | 401.104 | 0.87× | 3,118.118 | 2,928.963 | 1.06× |
| `prefix` | 2.281 | 2.195 | 1.04× | 2.725 | 2.560 | 1.06× |
| `third` | 155.784 | 144.116 | 1.08× | 181.687 | 171.289 | 1.06× |
| `tail` | 5,100.937 | 3,474.676 | 1.47× | 40,486.898 | 24,486.224 | 1.65× |
| `libra` | 1.460 | 1.389 | 1.05× | 1.994 | 1.883 | 1.06× |
| `layer_linear` | 777.545 | 744.131 | 1.04× | 4,696.658 | 4,741.475 | 0.99× |
| `open_columns` | 7.510 | 3.572 | 2.10× | 7.959 | 3.992 | 1.99× |
| `terminal` | 33.219 | 32.661 | 1.02× | 32.834 | 33.027 | 0.99× |

A separate transform test used 2,048 signed digit rings repeated 64 times. The median of seven runs was 39.350 ms for conversion plus the generic forward transform and 35.444 ms for the fused transform, 1.11×. Every input spectrum matched. This measures the transform alone, excluding key reads and dot products.

## Kernels

The M2 Max uses SDOT for two-bit folds. A complete block of encoded logical zeros has the same nonzero polynomial in each ring. Structural mode adds the corresponding coins before multiplying, while dense mode visits every ring. Widening SMLAL instructions handle the signed 16- and 32-bit products. The 30-bit weight halves need the complete product, so saturating high-half multiplication would discard required bits. The first two radix-four splits use exact signed 64-bit products, with no 128-bit reduction. Bucket lanes reduce after 16 terms and the E4 dot products share interpolation across 64 terms.

## Earlier trials

The first two pairs used the same optimized prover kernels with an experimental leaf that also transformed changing inputs into 16-point spectra. Warm leaf medians rose from 2.088 to 2.457 ms for B4 and from 1.905 to 2.304 ms for PM60. The final code keeps the quinary coin shortcut and consumes the changing inputs in degree-seven slots. The top tables use only the final comparison. Variability across runs makes the end-to-end CPU results more informative than any one wall time.

| Columns | First in pair | Proof wall, before → after | Proof CPU, before → after | Stage 2 wall, before → after | Fold wall, before → after |
|---|---|---:|---:|---:|---:|
| 5 | Optimized | 91,713.949 → 80,514.482 | 110,510.000 → 74,360.000 | 69,522.019 → 60,235.356 | 10,915.577 → 1,102.398 |
| 5 | Baseline | 45,477.767 → 40,775.817 | 130,790.000 → 85,770.000 | 36,455.371 → 33,435.695 | 5,397.448 → 497.275 |
| 3 | Optimized | 220,220.551 → 247,811.482 | 742,940.000 → 445,560.000 | 193,599.175 → 204,991.448 | 31,014.175 → 2,455.405 |
| 3 | Baseline | 305,288.432 → 117,301.327 | 851,560.000 → 471,450.000 | 278,958.663 → 98,293.812 | 44,563.124 → 1,725.800 |

## Controls

The comparison used isolated source copies with the same layout, SHA-256 witness path, shared Gram evaluator and release settings. The benchmark build omitted unrelated application examples. Further concurrent edits in the shared checkout are outside this comparison. The baseline restored the prior generic transforms, folds, scalar contractions, partials and range arithmetic. The temporary harness replayed identical test-only BLAKE3 streams per run and per leaf column. It recorded the opening separately and compared both files byte for byte. Production entropy was unchanged. A separate columns 5 run with OS randomness also verified. Each separate verification process accepted all 11 intact replays and rejected bit flips at the first, middle and last byte.

The proof and opening SHA-256 digests below identify this pair. The opening capture includes the terminal witness rings, root, E4 weights, value and folded transcript anchor in little-endian order.

* B4 proof, 1,405,082 bytes, `7b9060f8cb09663a8cd3185c37201d016ee77f77cc3fa0359e8784afc01295e7`
* B4 opening, 571,456 bytes, `44e7d021a207a887dedd41366e4bc5cbe7ca703fb4ed49db9616690651b864c5`
* PM60 proof, 1,440,817 bytes, `821d50955e6406a954ee7f3de126bcc751690f2f0df5e7fb4af850d062bfbfff`
* PM60 opening, 571,456 bytes, `85747198abab29479d8a5d5123d867248e79852af3451f3ba7c5811d005dfefe`

To collect the same spans on the current checkout with fresh randomness, use a scratch directory for the output fixtures. The exact proof hashes will vary.

```sh
export CARGO_TARGET_DIR="$(mktemp -d)"
export SPLIFF_FOLDED_TIMINGS=1
cargo build --release -p spliff-prover --features folded-profile --example folded_profile
bin="$CARGO_TARGET_DIR/release/examples/folded_profile"
for mode in b4 pm60; do
    RAYON_NUM_THREADS=8 "$bin" sha256 65536 "$mode" 2 "$CARGO_TARGET_DIR/$mode"
    RAYON_NUM_THREADS=1 "$bin" verify "$CARGO_TARGET_DIR/$mode"
done
```
