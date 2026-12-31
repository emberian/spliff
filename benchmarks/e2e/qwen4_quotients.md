# Qwen4 signed quotient projections

For `[9419] → [11]`, the optimized circuit saves **938,622,976 bit-wire
slots (18.4%)** over the `d691a79` layout across all 40 layers and the
vocabulary head. Both receipts bind the same 48-byte statement. The
[per-segment measurements](qwen4_quotients.csv) include each table's wire
count, constraints, signed ports, packing, proof size and wall times.

## One-token comparison

| Across 41 segments | Original | Optimized |
|---|---:|---:|
| Sum of TableSpec.num_wires | 1,245,176 | 1,016,020 |
| Bit-wire slots at 4,096 rows per table | 5,100,240,896 | 4,161,617,920 |
| Packed hint capacity in bits | 5,105,516,544 | 4,166,254,592 |
| Sum of TableSpec.constraints.len() | 15,824 | 15,240 |
| Row constraint instances | 64,815,104 | 62,423,040 |
| Projected wiring equations | 66,021,857 | 43,090,069 |
| Terms in wiring equations | 190,364,830 | 130,667,554 |
| Sum of Ports.columns() | 31,209 | 24,524 |
| Receipt bytes | 24,234,827 | 24,032,980 |
| Proving wall time | 435.91 s | 385.56 s |
| Prover peak RSS | 2,449,700 KiB | 2,361,156 KiB |
| Native verification | 146.21 s | 97.36 s |
| Native verifier peak RSS | 731,560 KiB | 625,520 KiB |
| Wasm verification | 187.45 s | 137.40 s |
| Node peak RSS including mutations | 894,076 KiB | 807,088 KiB |

Each table includes two reserved wires. Packed hints omit those wires
and round each row up to a whole number of 64-bit words. The difference
in packed capacity is 939,261,952 bits. These sums describe all segments
processed in sequence. The streaming prover keeps a single layer live.

| Layer 0 | Original | Optimized |
|---|---:|---:|
| Wires per row | 31,904 | 26,019 |
| Constraints per row | 402 | 385 |
| Wiring equations | 1,685,969 | 1,097,298 |
| Signed columns | 788 | 616 |
| Packed bits | 130,809,856 | 106,692,608 |
| Folded proving | 10.53 s | 10.59 s |
| Native verification including compilation | 3.67 s | 2.30 s |
| Prover peak RSS through layer 0 in a separate run | 1,609,160 KiB | 1,517,796 KiB |

These are single runs on a shared AMD EPYC Milan host with eight Rayon
threads. The runs overlapped for part of the measurement. Layer 0 took
slightly longer to prove despite the smaller table. The CSV's
`prove_seconds` times the folded opening, `segment_seconds` includes
construction, and `verify_seconds` includes rebuilding the segment.
Full-process measurements use GNU time. The Wasm timer covers the
successful call after mutation tests. Both Wasm passes read 4,086 pages.

## Where the wires went

A separate witness run reproduced the original geometry for every
segment. Successive changes gave the following counts, including slab
padding. Savings depend on the order because operations share slabs.

| Enabled through this step | Sum of wires per row | Additional slots saved |
|---|---:|---:|
| Original | 1,245,176 | — |
| Input port reuse | 1,223,486 | 88,842,240 |
| Signed quotient projection | 1,205,218 | 74,825,728 |
| Fused Q20 products, normalization, lookup interpolation and short dots | 1,024,044 | 742,088,704 |
| Fused weighted expert accumulation | 1,016,020 | 32,866,304 |

The matrices consume 2,902,272 input coordinates including the vocabulary
input. The projections before the final vocabulary matrix produce
2,362,088 output coordinates. Directly reusing bounded inputs removes
one equation per coordinate. The matrix output change removes another
2,362,088 wiring equations. Its six-bit checks add some per-row constraints.

For a nonzero shift, let `d = 2^s`. The projection substitutes
`raw = d*y + r + [y < 0]` with signed 32-bit `y` and signed s-bit `r`.
The error relative to `d*y` lies in `[-d/2, d/2)` for positive quotients
and `(-d/2, d/2]` for negative ones. At zero, exclude `r = -d/2` by
requiring `popcount(y) + popcount(low s-1 bits of r) - msb(r)` to fit
six unsigned bits. Only the forbidden pair gives a negative value.
The sign comes from the existing high bit of `y`. A zero shift uses
just `y`. This preserves ties away from zero.

The largest absolute dot bound is `8192 × 2^15 × 2^31 = 2^59`. With
matrix shifts at most 24 the reconstruction has magnitude at most
`2^55 + 2^23`. Their difference is strictly smaller than `2^60 - 399`.
The same comparison holds for the head's threshold and 58-bit margin.

Each of the nine expert projections retains its own challenge and
rounding boundary. Moving rounding after the sum could change a token.
For example, two unit down values with weights of one half each contribute
two after individual rounding and one after rounding the sum. The circuit
folds each weighted quotient directly into the running sum and range-checks
each intermediate addition. An overflowing partial sum still fails.

## Reproduction and checks

Use the [receipt commands](qwen4_proof.md#reproduce) with eight Rayon
threads, eight release codegen units, LTO off, native CPU code generation
for the native build and SIMD128 for the Wasm reader. The runs used Rust
1.101.0 and Node 26.13.0. Pass `9419 11` as the final arguments to
`inspect` and `prove`. Use the reader matching each layout. The optimized
receipt's SHA-256 is
`a8783d44eee6d8f2f4d8418fd5de54a11bac1d08b3490b142aa6c101efdeb1b9`.
Fresh receipts use randomized commitments.

Both layouts rejected all 33 native and 31 Wasm public mutation cases.
Both suites include 25 proof bit flips, the model root, prompt, winner,
boundary and route. Native also checks a terminal change, truncation and
extra bytes. Wasm also checks a corrupt model page. The optimized native
reader rejected all 12 private-coordinate shifts, including independent
changes to the down quotient and remainder, and a changed convolution page.

The pinned catalog authenticates 912 tensors. Greedy generation uses the
882 main-path tensors. The replay test exercises the other 30 through the
draft path. A separate optimized witness check for `[9419, 1814] → [0]`
used 7,444,103,168 packed bits. All paired proof timings above use one
input token.
