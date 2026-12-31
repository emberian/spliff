# M2 Max integer folds

These measurements isolate the integer kernels. For complete receipt
sizes and the recursive block schedule, see [PCS layout](pcs-layout.md).

These are kernel measurements on an Apple M2 Max with 8 performance cores, 4 efficiency cores and 96 GiB of memory. The machine was shared with other CPU-intensive jobs. Times include scheduling delays. They do not predict idle throughput or whole-proof latency.

## Release results

All entries compare the prior implementation on the left with the selected integer path on the right. The primary run used three warmups and 21 timed iterations per implementation. Each iteration rotated the order of the implementations. The last column shows how much faster the less delayed samples could be.

| Contraction | Median ms | GB/s | GIOP/s | Speedup | 10th percentile ms |
|---|---:|---:|---:|---:|---:|
| Bucket inputs 64 × 2,560, i64 loop → MAC16 | 0.8039 → 0.2534 | 0.204 → 0.647 | 7.34 → 23.27 | 3.17× | 0.7907 → 0.2508 |
| Bucket inputs 128 × 2,560, i64 loop → MAC16 | 2.0445 → 0.3106 | 0.160 → 1.055 | 5.77 → 37.98 | 6.58× | 1.4275 → 0.2669 |
| Packed 32,768 × 1,024, table → MAC16 | 26.8498 → 15.6244 | 0.156 → 0.268 | 44.99 → 77.31 | 1.72× | 8.7351 → 5.6133 |
| Packed 32,768 × 1,024, dense → MAC16 | 117.0885 → 15.6244 | 0.036 → 0.268 | 10.32 → 77.31 | 7.49× | 81.3695 → 5.6133 |
| B4, 1 group, i64 loop → MATINT | 49.2696 → 13.2133 | 0.255 → 0.952 | 2.30 → 8.57 | 3.73× | 23.5003 → 2.6115 |
| B4, 2 groups, i64 loop → MATINT | 103.3860 → 19.2413 | 0.243 → 1.308 | 2.19 → 11.77 | 5.37× | 73.2705 → 9.6268 |
| Freivalds 256 × 2,048, SDOT → BNNS | 0.6637 → 0.3033 | 0.790 → 1.729 | 50.56 → 110.63 | 2.19× | 0.2419 → 0.2635 |
| Freivalds 1,024 × 32,768, SDOT → BNNS | 15.1048 → 7.7482 | 2.221 → 4.331 | 142.17 → 277.16 | 1.95× | 4.0170 → 3.5790 |
| Freivalds 2,048 × 16,384, SDOT → BNNS | 16.1212 → 9.4320 | 2.081 → 3.557 | 133.21 → 227.68 | 1.71× | 3.2374 → 3.0545 |
| Freivalds 1,024 × 131,072, SDOT → BNNS | 52.0196 → 47.9884 | 2.580 → 2.797 | 165.13 → 179.00 | 1.08× | 21.6161 → 29.8595 |
| Freivalds 2,048 × 65,536, SDOT → BNNS | 36.4693 → 28.7709 | 3.680 → 4.665 | 235.54 → 298.56 | 1.27× | 11.2506 → 14.1073 |

Freivalds dimensions are K × output columns. The two largest weight banks hold 128 MiB each. Bucket inputs use rows × channels. Packed dimensions are wires × K. Each B4 group has 1,024 rows of 3,072 coefficients. The packed table and dense rows compare the same output against the two existing implementations.

### Separate 61-iteration repeat

| Contraction | Median ms | GB/s | GIOP/s | Speedup | 10th percentile ms |
|---|---:|---:|---:|---:|---:|
| Packed 32,768 × 1,024, table → MAC16 | 40.2596 → 30.1574 | 0.104 → 0.139 | 30.00 → 40.06 | 1.33× | 14.6137 → 6.7599 |
| Packed 32,768 × 1,024, dense → MAC16 | 146.2631 → 30.1574 | 0.029 → 0.139 | 8.26 → 40.06 | 4.85× | 84.2528 → 6.7599 |
| B4, 1 group, i64 loop → MATINT | 67.1058 → 8.7554 | 0.188 → 1.437 | 1.69 → 12.93 | 7.66× | 27.5337 → 2.3172 |
| B4, 2 groups, i64 loop → MATINT | 118.2685 → 21.6115 | 0.213 → 1.164 | 1.92 → 10.48 | 5.47× | 54.6596 → 5.1472 |
| Freivalds 256 × 2,048, SDOT → BNNS | 0.8757 → 0.3020 | 0.599 → 1.736 | 38.32 → 111.11 | 2.90× | 0.2443 → 0.2330 |
| Freivalds 1,024 × 32,768, SDOT → BNNS | 24.3835 → 16.0694 | 1.376 → 2.088 | 88.07 → 133.64 | 1.52× | 8.9914 → 4.5192 |
| Freivalds 2,048 × 16,384, SDOT → BNNS | 20.3630 → 17.8728 | 1.648 → 1.877 | 105.46 → 120.15 | 1.14× | 4.2384 → 3.8305 |

The new paths beat the previous implementations on median time in both runs. The size of the gain varied substantially. In particular, the 128 MiB Freivalds banks had lower 10th-percentile times with the old SDOT code in the primary run. A separate lane-SDOT candidate at 2,048 × 16,384 also had slightly lower medians than BNNS (9.1309 vs 9.4320 ms and 16.6222 vs 17.8728 ms), with higher 10th-percentile times. BNNS was chosen for its gains across the measured banks. These data give little confidence in a fine-grained crossover.

### Standalone signed byte GEMM

Each product has K = 1,024 and N = 4,096. Weight columns are contiguous. The first two numeric columns show the 21-iteration run, the last two the repeat. All values are median milliseconds after four warmups. Each candidate ran separately and was checked against scalar i32 output. Prepared BNNS reuses a filter. Prepared SGEMM reuses preconverted operands. Both SGEMM measurements include conversion of the output to i32. MAC16 uses a prepared left operand and transposes weight tiles inside the timed region.

| Candidate | 18 rows | 32 rows | 18 rows, 61 samples | 32 rows, 61 samples |
|---|---:|---:|---:|---:|
| BNNS FC prepared | 1.6302 | 0.4186 | 1.7698 | 0.2615 |
| BNNS FC with filter creation and destruction | 1.3297 | 0.4581 | 2.6791 | 0.5287 |
| Accelerate SGEMM prepared | 0.9517 | 0.5693 | 1.2087 | 0.9788 |
| Accelerate SGEMM with input conversion | 1.2827 | 1.0464 | 1.7766 | 1.2915 |
| NEON 4 × 4 SDOT | 1.5345 | 1.2650 | 3.3639 | 1.8821 |
| AMX MAC16 with weight transpose | 1.4809 | 1.3394 | 1.4304 | 2.7213 |

SGEMM won the prepared 18-row comparison. The bucket input layout already has channels contiguous and skips the transpose. The 32-row Freivalds batch favors BNNS. No new production path expands operands to f32.

### B4 controls

These are median milliseconds. The NEON control used widening SMLAL. Timed coefficients were in [0, 2³¹), so the NEON control could use signed words. The exact floating-point control splits each coefficient into four radix-256 digits with carry, runs four SGEMMs and recombines the results in i64. It includes the conversions and reuses a 12 MiB float buffer per group. MATINT was the fastest integer option in every run. SGEMM won two of the three runs at the cost of the float buffer.

| Samples | Groups | Previous i64 | NEON | MATINT | Four SGEMMs |
|---:|---:|---:|---:|---:|---:|
| 21 | 1 | 49.2696 | 19.8481 | 13.2133 | 7.0508 |
| 21 | 2 | 103.3860 | 39.9512 | 19.2413 | 10.2839 |
| 41 | 1 | 28.7778 | 5.7997 | 2.4990 | 5.4110 |
| 41 | 2 | 78.1120 | 12.1364 | 9.1601 | 10.8654 |
| 61 | 1 | 67.1058 | 22.0249 | 8.7554 | 6.8780 |
| 61 | 2 | 118.2685 | 32.2035 | 21.6115 | 9.5407 |

## Data layouts

* The Freivalds challenge is an E4 vector. Each of its four limbs needs eight balanced radix-256 digits. BNNS takes the 32 digits as a batch, with the stored weight columns as its contiguous filter rows. Signed four-bit weights in this fixture already occupy one byte each. The output is reconstructed in i128 and reduced with `signed60`. No challenge bits are dropped.
* The separate bucket input contraction uses 18 signed masks. AMX MAC16 consumes the even and odd input bytes in two passes. The signed 24-bit output residual retains its i64 accumulator.
* The wide fold starts from K columns of packed bits. Each task expands 64 wires at a time, using at most 64 KiB for K = 1,024. Memory access does not depend on the witness bits. The fold rejects responses outside i16 after accumulating in i32.
* B4 image response uses the low and high unsigned 16-bit halves of each u32 as they lie in memory. MATINT multiplies them by signed challenges, then the host recombines partial sums in i64. The worst possible partial magnitude is 256 × 65,535 × 128 = 2,147,450,880. This split is local to the image multiply. The protocol's 15-bit split key, spectral products and carry checks stay unchanged.

The Metal Stage 1 commitments feed the challenge transcript. The same layer's Freivalds computation begins after those commitments. B4 image response can run concurrently with the separate spectral contraction.

## Measurement method

The microbenchmarks used a temporary Cargo harness with the production kernels and copies of their baselines, built with `cargo run --release` (one codegen unit, panic abort) on aarch64-apple-darwin, 12 Rayon workers and deterministic synthetic inputs. Timers used wall time and kept input generation and equality checks outside the timed interval. A multiply and an add count as two operations. GIOP/s uses 10⁹ logical integer operations per second. Effective GB/s counts one read of the dominant operand in its stored representation, using 10⁹ bytes per second. Neither metric is a hardware counter. For the packed fold, for example, the numerators are M × K / 8 bytes and 2 × M × K × 18 operations.

Freivalds counts 32 signed-byte products per weight. The Freivalds runs include challenge packing, filter creation, application, destruction and E4 reconstruction. The bucket input measurement includes the field-weighted residual for the input side. The wide fold includes preparing the byte table or AMX challenge, unpacking, and checking the final narrowing. B4 includes both halfword products and recombination, counting each original u32 by i16 multiply-add once.

## Dispatch and verification

The public SDK's `BNNSMatMul` returned -1 for both integer combinations with i32 output. The fully connected filter worked on the measured i8 shapes. Creating the i16 filter returned null. The f32 control worked. Rejected calls have no throughput measurement. The filter wrapper uses the SDK's descriptor definitions. It falls back to the existing CPU path on filter creation or application failure.

The raw instruction path is limited to the native M2 Max. Encodings follow the [AMX instruction notes](https://github.com/corsix/amx). LLVM's disassembler prints the private instructions as unknown. Inspection found SET (00201220), MAC16 (002011c2) or MATINT (00201282), STZI (002010e3) or STZ (002010a3), and CLR (00201221). The NEON comparison contained signed vector and lane SDOT instructions. These checks identify the instructions in our code. They do not identify which hardware BNNS selects internally.

The test cases include odd signed-byte results above 2²⁴, padded strides, incomplete strips, ragged bit panels, the i16 narrowing boundary, out-of-range sums in padding, and full-width u32 coefficients. To run the targeted tests on an M2 Max, use

```sh
cargo test --lib -p spliff-cpu -p spliff-prover -p spliff-apps -- \
  accelerate:: freivalds:: b4_folded:: co_inference::dense::
```
