# SPLIFF CUDA

The Rust host loads the CUDA driver at runtime. The only device build step is
`nvcc --ptx -O3 -arch=sm_86`. Point `NVCC` at a compiler or set
`SPLIFF_CUDA_PTX` to a previously compiled module. Rebuild old PTX for rank six. The
driver requires the `b4_commit_tiled_r6` entry point to avoid mismatched strides. Without either and without
`nvcc` on PATH the crate builds, and `CudaAmpereEngine::try_new()` reports
that PTX is unavailable. No CUDA runtime library is linked.

## Standalone SPLF60

The prover requests `resident_fold` for PM60 or `resident_b4_fold` for
a single unlinked B4 table. CUDA accepts power-of-two K from 32 through
1,024, tensor widths from 18 bits through `MAX_LOG_J`, and up to 4 GiB
of packed rows, subject to the trace plan and available VRAM. A declined
session falls back to packed host contractions. The host owns the transcript.

* The trace writes 64-wire words in panel and column order. Binary MMA
  accumulates the lower Gram triangle across tables, including active-bit
  complements for partial tables and all virtual cone coordinates.
* The PM60 image kernel uses an 8 KiB shared nibble table. It reads a
  12 × 512 key of 64-coefficient rings, or 3 MiB in coefficient order.
  The host commits the images before drawing the tensor projection.
* The B4 gather pads each panel row to a multiple of 256 bits and
  stacks up to 32 panels per column. Groups reuse the same key prefix.
  Tiled and IMMA kernels consume the same packed stripes. The host
  inverse-transforms the spectra and commits the digits before J.
* Projection uses disjoint positive and negative masks and 64-bit word
  addresses. After the Y and Gram commitment, the fold transposes words
  in registers and applies 18 signed byte-plane challenges. Only public
  link descriptors can request copies of raw row words.
* The first levels of large C and Z trees use 16 MiB digit stripes and a
  reusable 128 MiB spectrum buffer. The host finishes each frequency dot
  product and reuses aligned subtree blocks for the combined commitment.
* For PM60, CUDA retains each of those signed digit arrays when it fits
  in 2 GiB and the allocation succeeds. This costs 128 bytes per ring,
  rounded up to a whole 2,048-ring block. The trace buffers and session
  lock are released before the linear sumcheck. After six coefficient
  rounds the prover uploads 64 E4 weights. One warp contracts each ring
  and returns four field limbs (32 bytes) per unpadded ring. Smaller
  trees, missing kernels and allocation failures use the packed host
  digits independently for C and Z.
* The [range kernels](kernels/range.cuh) keep the signed leaves and
  internal numerator/denominator pairs on the GPU. Each sumcheck round
  returns two E4 coefficients. The host derives the missing endpoint,
  absorbs the messages and supplies the next challenge. Layers finish
  on the CPU once 512 pairs remain. For N digits the device uses 98N
  bytes plus the 128 KiB multiplicity table, reusing earlier levels as
  scratch. If this allocation fails, the host streams the original tree.
  The CPU drives the Gram and linear sumchecks and the terminal opening.

Set `SPLIFF_FOLDED_TIMINGS=1` for elapsed times, tensor dimensions and
host witness bytes. The trace interval includes the CUDA Gram computation.
The `project` interval includes retrieval of Y and Gram. The `images` and
`fold` intervals include output transfer. For end-to-end measurements see
[the standalone B4 and PM60 comparison](../../benchmarks/e2e/rtx3080_v03.md).

## Panel execution

`try_prove_table` implements the shared table layout, keyed Bin1 projections,
and post-commitment challenge schedule. Its fallible interface exposes driver
errors. The replay method `prove_table_fused` returns a table state. One engine
serializes callers and restores the calling thread's previous context.
Recreate the engine after a failed asynchronous operation.

* A dependency schedule runs on groups of 32 rows. Live intermediates use
  shared slots. The transpose writes packed W and the virtual cone rows.
  BMMA reads the physical part of the Gram directly from W. The trace
  checks signed affine rows before packing them.
  Only public support can disable a ring. W and V share a fixed 16 MiB arena.
* Four warps compute a triangular Gram tile or a signed Bin1 tile using
  binary tensor cores. The default B4 block stages four columns and reads each
  active 256-bit ring once for both primes. Warp shuffles select the two
  four-bit contributions to each eight-point transform. The remaining
  butterflies share one multiplication between the two outputs. Each
  thread accumulates two or three of the five ranks for one prime across
  four columns and reduces every four rings with a 64-bit reciprocal.
  Wider layouts load more key blocks on first use.
* Panels with up to 128 columns and more than 32 rings split the rings
  between two blocks per column tile. The second partial sum uses the
  existing 2 MiB digest scratch area. Panel serialization adds the two
  sums before hashing. The NTT stays in shared memory at every K.
* The device hashes each canonical panel before drawing signed alpha
  coefficients. The first 32 output bytes also feed the ordered root
  chain, or return to the composite reducer for an independent range. Each warp stages groups of
  16-byte loads with `cp.async` and processes 32 chunks. The last block
  finishes the upper tree levels in shared memory. The signed byte-plane
  fold uses warp shuffle, ballot and population count. Only the final
  integer and commitment folds plus a 32-byte digest return to the host.
* `slot8_smallval_sumcheck` returns a 3 by 3 evaluation grid for two
  multilinear signed-byte factors weighted by Slot8 elements. The shared
  opening uses native trace and B4 tiles and runs link sumchecks on the host.

## Reproduction

```sh
cargo check -p spliff-cuda
cargo test --release -p spliff-cuda --lib resident_parity -- --ignored --nocapture
cargo test -p spliff-cuda --lib
cargo test --release -p spliff-cuda --lib -- --include-ignored --test-threads=1
cargo test --release -p spliff-cuda --features spliff-apps --lib hash_application_parity -- --ignored
for k in 128 256 1024; do
  RUNS=5 K=$k cargo run --release -p spliff-cuda --example compact_stage1
done
RUNS=5 cargo run --release -p spliff-cuda --features spliff-apps --example cuda_roofline
```

To inspect the device module from this directory, run

```sh
nvcc --ptx -O3 -arch=sm_86 kernels/ampere.cu -o ampere.ptx
ptxas -v -arch=sm_86 ampere.ptx -o ampere.cubin
cuobjdump -sass ampere.cubin
```

For the earlier 24-entry module, CUDA 13.1 `ptxas` reported zero stack,
spill stores and spill loads. The standalone PM60 image kernel uses 40 registers. The IMMA multiply uses 78 registers and the byte-plane
NTT uses 64. Disassembly shows 16 unsigned IMMA operations in the product loop.
`b4_commit_tiled` uses 64 registers per thread and 48 KiB
of shared memory at 1,024 threads per block. `compact_trace` uses 96
registers. Its 16-word SHA schedule regenerates round inputs to preserve
the original expansion-before-rounds wire order. These counts describe
the offline assembly. The Rust driver loads PTX and uses the driver's JIT.

The GPU tests compare the scheduled table fold, both prime images and the
transcript digest with the scalar CPU backend in both privacy modes. They
also check the four direct hash computations against known answers, verify
the B4 bridge, and exercise a small SPLF60 roundtrip with statement and
receipt mutations.

## INT8 commitment option

The default is `SPLIFF_CUDA_B4=tiled`. Set `SPLIFF_CUDA_B4=imma` before
creating the engine to pack the key into unsigned byte planes at key load.
`b4_ntt_bytes` transposes four consecutive rings into each uint4. One
`b4_commit_imma` warp owns a single frequency and prime. It multiplies
16 columns by eight ranks, contracting the ring dimension in steps of 32.
Each of the 16 byte pairs contributes to one of seven s32 diagonals.
At 4,096 rings even the largest diagonal fits below 2^30. Carry the low
four diagonals into the high word, fold with the residues of 2^32 and
2^64, then apply one reciprocal reduction per result.

[Paired smoke check](measurements/rtx3080-imma.csv), native Windows RTX 3080,
CUDA 13.1, compact SHA-256, 65,536 rows, K=1,024. Each arm ran one warm-up
and one timed call with identical inputs and seed. The integer folds,
commitments and transcript digest agreed. The GPU reported 0% utilization
before the pair, with 57% CPU load. These are single samples.

| Kernel | B4 ms | Stage 1 wall ms |
| --- | ---: | ---: |
| Tiled | 35.481 | 58.563 |
| IMMA | 49.452 | 71.518 |

This layout needs 21,846 × 238 × 512 × 8 = 21,296,529,408 independent
rank products. Sixteen byte pairs give 340.74 billion MACs before padding.
That run used 64 MiB of scratch. Stacked B4 now reserves 128 MiB for IMMA stripes. Rounding columns to
16 and rings to 32 leads to 22.92 GB of logical intermediate stores and
loads combined. This is separate from witness traffic. The measurement
includes both kernels and cannot isolate the cost of the intermediate.

Both paths support the [shared pointer layout](../spliff-metal/README.md).
Pointer tables lazily allocate a 16 MiB masked panel arena and a 32 MiB
index buffer. The original packed W remains intact for Bin1 and folding.
The gather merges its contributions into the canonical image before hashing.
Bin1 and fold retain the dense witness. The B4 event interval includes
index preparation. The gather runs after collection, in the digest interval.

```sh
for b4 in tiled imma; do
  SPLIFF_CUDA_B4=$b4 cargo test --release -p spliff-cuda --features spliff-apps --lib -- --include-ignored --test-threads=1
  SPLIFF_CUDA_B4=$b4 K=1024 RUNS=1 cargo run --release -p spliff-cuda --example compact_stage1
done
```

## Measurement boundary

[RTX 3080 Stage 1 samples](measurements/rtx3080-stage1.csv) use native
Windows, driver 610.88, CUDA 13.1 PTX, one warm-up and five measured
runs per case. The Rust host was cross-compiled for x86-64 MSVC with
`cargo xwin`. The Windows PTX build used `-allow-unsupported-compiler`
with MSVC 14.50 and supplied the resulting module via `SPLIFF_CUDA_PTX`.
Each column is an independent median. GPU columns use CUDA events. Wall time starts with
compact words in host memory and ends with the folded table on the host.
Input generation and engine initialization are excluded. The default
shared layout uses K=128 for these widths. K=256 and K=1024 explore
different panel shapes and therefore different transcripts.

The [earlier WSL2 sweep](measurements/rtx3080-stage1-cuda12.csv) used
CUDA 12.8. For a comparison on the same software stack, the following
wall times use the original and revised kernels on native Windows with
65,536 rows at K=1,024. Rates count input rows through Stage 1.

| Profile | Original ms | Revised ms | Revised rows/s |
|---|---:|---:|---:|
| SHA-256 | 94.3281 | 54.5116 | 1,202,240 |
| BLAKE3 | 71.7811 | 41.8441 | 1,566,195 |
| SIMON-128 | 45.1454 | 27.7469 | 2,361,922 |
| Keccak | 191.6749 | 110.6525 | 592,269 |

SHA-256 packs three rows into 60,816 coordinates per column. That gives
238 rings across each of 21,846 columns and 21.30 billion rank products
before padding. Materializing both prime images of a full panel would
require 476 MiB. The tiled kernel takes 33.09 ms of the SHA-256 run,
down from 69.07 ms. Digest time fell from 8.29 ms to 4.80 ms. At K=128,
the digest interval also includes the partial commitment addition.

The direct producer follows the weighted sum slot order in
`lean/Spliff/Builder.lean` for SHA-256 and BLAKE3. SIMON stores input and
two carries per bit per round. Keccak stores input and the 1,600 chi
products for each of 24 rounds. These are explicit Stage 1 profiles.
The application example uses the actual application tables and the shared
prover and verifier. It exits unsuccessfully for unsupported layouts,
missing receipts, failed verification, or mismatched compact widths.
The direct profiles do not establish a proof for those applications.

The witness estimate counts packed W stores including padding and B4 reads
of active rings. It assumes cache reuse for the other consumers. The fold
read volume is reported separately in `KernelTimes`. This model excludes
key, projection, transcript and scratch traffic. No hardware DRAM counters
were collected. The signed i32 result uses four bytes per packed wire.
For compact SHA-256, 60,816 coordinates plus 16,384 commitment bytes and
32 digest bytes give 259,680 bytes downloaded per table.

## Receipt coverage

In the earlier CUDA 12.8 measurements the shared PM60 direct opening limited a table to
one panel, at most 32 columns and 4,096 coordinates including auxiliary
data. Each requested hash batch exceeds that limit. The emitted SHA-256
and BLAKE3 application tables also have 64,260 and 37,378 wires, respectively.
The compact 20,272 and 15,472 wire timings above apply only to the direct
producer. No hash proof size or verification median is available.

A separate integration test used 16 rows of 13 wires. Five warm trials
gave independent medians of 33,244 bytes per receipt, 7.8384 ms to prove
and 0.7973 ms to verify on the host with a prebuilt verifier key. The GPU
parity tests also exercised the scalar CPU backend, a linear-only table,
partial panels, the 1 MiB traffic gate, and a 65,539-wire table.
