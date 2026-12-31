# Standalone B4 Stage 2 on the RTX 3080

At 65,536 inputs the three timed stages together fell from **1,541.081 to
234.626 ms** for SHA-256 and from **4,709.314 to 654.830 ms** for Keccak.
Recursive openings now account for 690 ms on SHA-256 and 1,827 ms on
Keccak, the largest single phase for each.

## Matched workloads

Times are milliseconds, before → after. Each cell uses one fresh process per
build and workload. The [measurements](rtx3080_stage2.csv) include statement
and relation digests, receipt sizes, peak host working sets, and the other
folded phases. Both builds used eight CPU workers and 1,024 B4 columns.
The comparative times are single samples and can vary with system load.

| Workload | W₀ commitment | Gram sumcheck | Linear sumcheck | Total proving | Total speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| SHA-256 | 679.681 → 115.132 | 164.905 → 20.568 | 696.495 → 98.926 | 2,911.328 → 1,368.991 | 2.13× |
| Keccak | 2,101.141 → 386.436 | 831.986 → 61.060 | 1,776.187 → 207.334 | 8,563.569 → 4,058.331 | 2.11× |
| BLAKE3 | 455.411 → 85.709 | 142.332 → 18.385 | 558.917 → 78.724 | 2,408.598 → 1,189.953 | 2.02× |
| SIMON-128 | 463.395 → 92.377 | 99.390 → 16.399 | 371.390 → 78.153 | 2,073.044 → 1,102.398 | 1.88× |

The before column comes from a fresh run of the initial workspace snapshot.
The earlier [wide runs](rtx3080_standalone_turbo.csv) measured 2,836.504 ms
and 8,927.834 ms for SHA-256 and Keccak. Concurrent changes to tree kernels,
recursive openings and the terminal are included in the totals. These are
integrated comparisons. The timed builds used the same hash fixtures. The
after build used a previously compiling application snapshot during an
unrelated application refactor.

## Reading the profile

- The compact Stage 1 benchmark has its own relation and projection. The
  standalone timer starts before the prover processes its own trace.
  CUDA events overlap the enclosing wall times. The B4 quotient pass and
  the preceding C, Y/G and Z commitments have separate timers.
- The first commitment already used CUDA in the baseline. Retaining the
  C, Y/G and Z inputs reduced the incremental SHA-256 W₀ source upload
  from 207,819,520 to 5,388,160 bytes. This count excludes the public key,
  tree outputs and earlier source commitments. Logical zero rings keep
  their biased encoding. Repeated full zero blocks share one transform.
  The first block spectrum and dot kernels together took 286.062 ms
  before and 52.052 ms after. Keccak still spent 208.317 ms in that
  first GPU tree kernel alone.
- The GPU contracts narrow Z digits and public cone forms for Gram. The
  linear pass batches blocks sharing a coefficient basis, folds the six
  coefficient variables, then reduces ring pairs. The host applies the
  masks and derives challenges in transcript order. Public B4 key
  expansion runs alongside the device projection. Both linear timers end
  at the checked sumcheck endpoint. Large proofs keep source inputs
  available for the range proof's host fallback.
- The CUDA sumcheck path targets single-table B4 with structural zero
  skipping. The host handles constant-time proofs, unsupported layouts
  and Gram forms outside the device coefficient set. The 120 ms
  commitment and linear targets were met for SHA-256, BLAKE3 and
  SIMON-128. Both stages still exceed 120 ms on Keccak.

## Verification and reproduction

All eight receipts passed ordinary and hiding verification and rejected
25 of 25 single-bit mutations each. An independent single-thread native
verifier checked each saved receipt, rejected the same mutations and
rejected a changed statement. Statement and relation files matched byte
for byte across builds. Fresh masks and blinds randomize proof bytes.
The CUDA tests compare retained digits with a checked upload and every
Gram and linear round message and endpoint with a dense reference.

Run the following from the workspace root with the CUDA toolchain available.
Use a fresh output directory for each build. The example excludes engine
initialization, workload construction and verification from proving time.

```sh
export RUSTFLAGS="-C target-cpu=native"
export RAYON_NUM_THREADS=8 SPLIFF_FOLDED_TIMINGS=1 SPLIFF_CUDA_TIMINGS=1
cargo build --locked --release -p spliff-cuda --features spliff-apps --example standalone
cargo build --locked --release -p spliff-prover --example b4_standalone
for hash in sha256 keccak blake3 simon128
do
    dir="receipts/$hash"
    target/release/examples/standalone cpu+cuda b4 "$hash" 65536 "$dir"
    RAYON_NUM_THREADS=1 target/release/examples/b4_standalone verify "$dir"
done
```
