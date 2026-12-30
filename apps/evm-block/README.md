# Osaka EVM block prover

Both Osaka captures replay to their recorded post-state roots. The [emitted key](emitted/manifest.json) at `0a13444` contains 192,096 witness bits across 19 templates, down 26.4% from 261,104. The standalone `OSKZKEV2` version 6 verifier reads zero bytes of raw trace.

## Standalone proofs

Each pair in [proofs](proofs/) contains a 96-byte statement and a proof. The standalone verifier needs only the emitted key and this pair. Run from this directory.

```sh
build=$(mktemp -d)
make BUILD_DIR="$build" verifier
for number in 26651203 26652316
do
    "$build/bin/verify_evm_block" emitted "proofs/$number.pub" "proofs/$number.spliff"
done
```

| Block | Blocks of 65,536 rows | Row + block rounds | Proof bytes |
| --- | ---: | ---: | ---: |
| 26651203 | 2,052 | 16 + 12 | 110,859 |
| 26652316 | 3,534 | 16 + 12 | 110,956 |

Both regenerated statements begin with `3b0e4809384653b3eeda1cfa8f7d4bc42a2c92a3936bceecaf8a1002138ff65d`. The verifier hashes the exact descriptor filenames, lengths and bytes. Regeneration changed the first 32 bytes of each public statement and preserved its parent hash and block hash. Fresh blinds can change proof lengths between runs.

Both proofs passed self-verification and standalone verification. The verifier rejected all five forgery cases, every one of the 25 tamper probes per proof and both attempts to pair a proof with the other block's statement.

### Where the bytes and time go

| Block | Rice-coded terminal vector | Terminal tags | Terminal cross terms | Other bytes | Hop 0 columns | Bytes per folded slot array |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 26651203 | 42,478 | 21,888 | 4,608 | 41,885 | 940 | 57,813,760 |
| 26652316 | 42,506 | 21,888 | 4,608 | 41,954 | 985 | 60,581,440 |

The terminal vector fell from 56,256 to 14,976 coordinates. Both encodings use Rice parameter 21. Four terminal columns carry rank-19 tags and a 4 × 4 cross matrix. The 32-byte terminal seed is included in other bytes. The verifier reconstructs the Gaussian tag and its cross column from the response, checks the full transcript digest and enforces both norm bounds.

The final balanced decomposition already uses two planes. For these blocks the last step has 208 rings per column. With `d` planes the next input has `424 + 208d` active rings. The terminal response has `64 × (ceil((424 + 208d) / m_leaf) + 24)` coordinates. Setting `d = 3` and `m_leaf = 1` gives 68,608 coordinates. At Rice parameter 16 the response alone would need at least 145,792 bytes plus the parameter byte. The CDT level determines the response noise independently of this packing choice.

The decoder checks the canonical Rice parameter while reading each quotient and remainder. The bit cost is discrete convex in the parameter. The smaller parameter wins a tie, so the left neighbor must be infeasible or strictly more expensive, and the right neighbor must cost at least as much. The two running differences take constant space. The verifier also checks the quotient cap, zero padding, exact end of input, the infinity norm and the squared Euclidean norm with integer arithmetic.

The largest part of Hop 0 is the 18 folded B4 digit vectors. They occupy 841 columns of 7,680 data rings plus one hiding ring each. Bin1 already aggregates projections by table. The three metadata sections share a column key and have separate ordered roots. Their contents still enter the Hop 0 equations.

| Block | B4 digits | Image tags | Bin1, Gram and bus | Block evaluations | Folded witness | Auxiliary | Carries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26651203 | 841 | 13 | 34 | 33 | 15 | 2 | 2 |
| 26652316 | 841 | 23 | 46 | 56 | 15 | 2 | 2 |

The verifier contracts the shared metadata key once. It precomputes the column factors for each contiguous run of B4 planes and reuses tag row contractions every 160 blocks. The radix-64 bridge still checks the integer equations. It samples eight B4 coordinates and also handles dense Gram, projection, evaluation and folded witness digits. A reduction modulo the 61-bit prime would discard quotients needed by the 36-bit ring and the two B4 primes. Each opening has its own block and column weights. Binding the first root before sampling a single field mixer would leave those cross-modulus equations unresolved.

### Remote measurements

The end-to-end timer covers a new process from launch through exit, including replay, witness construction, proof generation, self-verification and file output. Each run starts with the original capture and uses the direct in-memory path. Values in parentheses are the minimum and maximum. All six CUDA runs cached every image and reproduced the corresponding 96-byte statement exactly.

The 24-thread AVX-512 build on a Ryzen AI 9 HX PRO 370 generated both saved proofs. Other workloads exceeded the idle threshold during the timing attempts on that host, so the tables omit its timings.

#### CUDA proving

The Windows host used eight OpenMP threads on a Core i7-10700KF and an RTX 3080. The harness measured three fresh processes per capture under the exclusive GPU lock. Peak working set is the largest observed process peak across the three runs, excluding device memory.

| Block | Median end-to-end ms (min–max) | Median proof bytes (min–max) | Peak working set in bytes |
| --- | ---: | ---: | ---: |
| 26651203 | 131,406.5497 (118,891.4490–132,104.3271) | 110,857 (110,857–110,865) | 30,258,937,856 |
| 26652316 | 195,835.8849 (185,224.7752–207,174.6526) | 110,931 (110,906–110,943) | 50,615,537,664 |

The table below gives individual stage medians in milliseconds. The U1 stage includes the image commitments. The U2 stage includes projections, Gram matrices and evaluation rows. The median of the complete process is measured independently of the stage medians.

| Stage | 26651203 | 26652316 |
| --- | ---: | ---: |
| Trace evaluation | 5,064.04 | 13,198.12 |
| U1 | 15,047.22 | 28,604.30 |
| LogUp and polynomial sumcheck | 14,404.21 | 21,547.81 |
| U2 | 10,323.48 | 16,137.98 |
| Gram leaf sumcheck | 15,334.12 | 25,142.81 |
| Block sumcheck | 22,240.06 | 32,162.79 |
| Shared fold | 12,797.92 | 19,648.53 |
| Outer cascade | 24,792.37 | 28,080.46 |

The earlier RTX 3080 microbenchmark measured only Bin1 and Gram on one synthetic epoch of 2,097,152 rows per column. Including transfers, the median was 19.674 ms over five iterations after one warm-up, with a range of 19.480–20.329 ms. A full proof also has to construct the images, evaluate the sumchecks, perform the shared fold and complete the outer cascade.

#### Single-core standalone verification

Five fresh CPU-only processes per block and machine read the proof fixtures above, each with one OpenMP thread. Wall time covers launch through exit. Pure verification excludes key loading and input reads.

On Linux the Core i9-12900 used the AVX2 build with the scalar bridge, pinned to logical CPU 8. Background CPU usage during each process averaged at most 0.42 cores. Peak RSS is the largest value returned by `wait4` across the five processes.

| Block | Median wall ms (min–max) | Median pure verification ms (min–max) | Peak RSS in KiB |
| --- | ---: | ---: | ---: |
| 26651203 | 3,585.153 (3,564.229–3,662.157) | 3,573.551 (3,552.801–3,634.443) | 54,668 |
| 26652316 | 4,582.667 (4,560.452–4,643.135) | 4,571.000 (4,548.569–4,630.926) | 56,224 |

On Windows the verifier inherited affinity to logical CPU 4 on the same Core i7-10700KF used for CUDA proving.

| Block | Median wall ms (min–max) | Median pure verification ms (min–max) | Peak working set in bytes |
| --- | ---: | ---: | ---: |
| 26651203 | 6,374.5289 (6,352.4402–6,485.8430) | 6,336.678 (6,309.968–6,446.439) | 56,860,672 |
| 26652316 | 8,058.3199 (7,831.2657–8,925.4232) | 8,012.469 (7,795.757–8,883.873) | 58,134,528 |

These measurements miss both the 5–10 second proving goal and the 28 ms verification goal.

## Recorded blocks

Each capture under `$CAPTURES/<number>` must supply `block.json`, `codes.bin`, `pre.nodes` and `post.nodes`. The files `inputs/26651203` and `inputs/26652316` contain the parent **state root**, block hash, computed post-state root and gas used. The public statement is a different record of 96 bytes, consisting of the configuration digest, parent **block hash** and block hash in that order.

| Block | Gas used | Transactions | Witness rows |
| --- | ---: | ---: | ---: |
| 26651203 | 59,943,811 | 281 | 6,731,224 |
| 26652316 | 38,590,421 | 373 | 8,711,307 |

The checker evaluates 64 instances at a time, including the last partially occupied pack. It checks all three polynomial port types and sums signed LogUp fractions for each channel. It evaluates repeated all-padding packs once and includes their multiplicity. Diagnostic field points come from the public statement. These checks exercise the emitted relations. They do not establish equivalence between those relations and the Osaka specification.

The builder indexes ports by clock, compresses opcode and stack packs, parallelizes independent ROM and transaction work and releases trace sections after their last use. Ordered state transitions remain sequential. Normal proving skips the separate diagnostic, evaluates the low bit of each affine operation, and retains the protocol checks and final self-verification.

## Gram epochs and block folding

The Lean theorem `ZkEvm.osaka_table_height_iff` proves a maximum of 4,244,037 rows for a single Gram identity under the V6 and V7 bounds. The inequality applies per epoch.

```text
2 × rows × (16² + 1) × (256 × 127)² < 2⁶¹ − 1
```

Each table splits at 2²¹ rows per column, or 32 blocks of 65,536 rows. The Lean theorems `osaka_gram_epoch_no_wrap` and `osaka_gram_epoch_digit_no_wrap` show that doubling the residual bounds still satisfies the inequality, including for the full balanced-digit ranges. The last epoch is rounded to a complete block with zero padding. The prover commits the upper triangle of each symmetric 256 × 256 Gram matrix in four base-85 planes. Binary inputs make the diagonal equal to the column sums. Independent Fp3 weights sampled after the second commitment select the epochs in a masked cubic leaf sumcheck. The selector depends only on row bits 21 and above. The verifier evaluates it at the same endpoint.

The separate `--check-fold` diagnostic evaluates the real cone data in tiles of at most two epochs and compares nine Gram bilinear forms and their diagonals against direct INT8 products in every epoch. It folds all witness blocks across all tables into **one 65,536 × 18 signed integer buffer** using public test weights. For every output column, one B4 coordinate and one Bin1 row are evaluated independently before and after folding. Both must agree exactly.

| Block | Keccak rows per column | Keccak epochs | Total epochs | Blocks |
| --- | ---: | ---: | ---: | ---: |
| 26651203 | 40,512,512 | 20 | 77 | 2,052 |
| 26652316 | 81,025,024 | 39 | 122 | 3,534 |

## Block opening in OSKZKEV2 version 6

The wire version and Fiat-Shamir domain changed together. Version 6 needs the matching verifier. Use the statement generated with the same emitted key as the proof.

The first ordered root covers the B4 image tags of every block. The prover commits two mask banks before deriving the Bin1 seed. The early bank holds the two cubic masks, the quadratic block mask, the first four outer masks and the bridge pads. The late bank holds the remaining three outer masks. The first cascade transition checks the scalar mask equations.

LogUp and the polynomial constraints share a masked sumcheck over 22 instance bits and eight port bits on these captures. The port rounds reduce the bus evaluations to three field elements per table. The polynomial residuals occupy port zero. Both proofs carry 67 endpoint field elements, including the polynomial openings and the mask evaluation. The second ordered root covers Bin1 projections, Gram epochs and bus evaluation rows. The leaf sumcheck then takes 26 or 27 rounds.

Each table has its own number of lanes, rounded to a power of two. For a table with `2^k` lanes, row `i` of local block `b` corresponds to lane `i mod 2^k` and wire `b × 2^(16−k) + floor(i / 2^k)`. Blocks are concatenated in table order. Only the final global block domain is padded to a power of two. The last physical block of each table has zero witness padding.

The prover batches the two leaf transpose claims, the bus transpose claim and the Bin1 projection equations with fresh field weights after the leaf messages. For each of the 18 INT8 columns, the resulting weight vector is a sum of three products. The leaf and bus terms each factor as a lane equality vector times a wire adjoint. The Bin1 term is a shared projected key row scaled by the original Bin1 block weight. This keeps the independent Bin1 weights in the statement. The verifier computes the adjoints once per table and contracts the factors at the sumcheck point. The new ALU, Keccak round and memory window templates use 19,779, 39,563 and 6,844 witness bits respectively.

For global block index `g`, raw witness column `c` and INT8 output `j`, the masked quadratic sumcheck reduces

```text
Σ(g,i,j) V[g,i,j] Z[g,i,j] + λ Σ(mask)
Z[g,i,j] = Σ(c) W[g,i,c] α[table(g),c,j]
```

to the sum of 18 products at one common point, plus the mask evaluation. The low 16 rounds combine rows. While processing lane bits, the prover sums the wire factors into lane vectors. Once a table's lane point is fixed, it revisits packed bits and switches to wire vectors. The shared Bin1 term has one pair of row vectors. The remaining 12 rounds use zero-padded vectors indexed by global block. The verifier derives the round count and all padding from the key and lane heights.

### Connecting field evaluations to integer openings

The equality weights at the block point are cubic-extension field elements. The B4 commitments use two other primes and the outer image commitments use a 36-bit modulus. Reducing field coefficients independently in these rings would lose the relation to the integer openings.

The prover therefore commits a hidden matrix `E[g,c] = Σ(i) eq(r_in,i) W[g,i,c]` under a third ordered root. These evaluations depend on the row challenges, which arrive after the second root. The endpoint uses `Σ(g,c) eq(r_blk,g) α[table(g),c,j] E[g,c]` for each output. After this commitment, the transcript selects 18 independent pairs of integer vectors `β[g,j]` in [−511,511] and `D[c,j]` in [−127,127]. The shared fold produces a single 65,536 × 18 signed integer block. For each column it checks

```text
F[i,j] = Σ(g,c) β[g,j] D[c,j] W[g,i,c]
Σ(i) eq(r_in,i) F[i,j] = Σ(g,c) β[g,j] D[c,j] E[g,c].
```

The prover applies the same weights to the B4 commitment digits and blinds. Hop 0 checks the 18 digit combinations against the ordered image tags and checks the sampled B4 coordinates. The original column tags are committed before the field equation mixers. The endpoint and projection identities share a random linear combination chosen after the tags.

The seven outer hops use ranks 9, 17, 17, 17, 10, 10 and 10 with 5, 3, 3, 3, 2, 2 and 2 balanced planes respectively. After Hop 0 the widths are 75, 20, 10, 5, 5 and 5 columns. The terminal sampler uses CDT level 11 and the prover checks `144 × ‖shift‖₂² ≤ variance`. The version 6 reduction and parameters have no end-to-end Lean soundness proof or independent security audit.

### Integer bridge and working storage

Each scalar equation splits into segments of at most 2,000,000 digit terms. Each segment has a quotient, ten internal carries and, except at the end, a signed residue passed to the next segment. The carry commitment precedes five independent batches of radix-64 limb checks. The final segment subtracts the claimed field value and has no outgoing residue. Parallel workers own disjoint complete rings and stop at segment boundaries.

For digits in [−42,42], the five places 1, 85, 85², 85³ and 4,000,000 bound a quotient or carry by 194,100,312 in absolute value. Each limb residual is bounded by `2,000,000 × 42 × 63 + 128 × 194,100,312 + 84 + 63`, below `Q36 / 2`. This argument depends on the outer commitment enforcing the assumed short digit bounds.

Cone evaluation writes directly into 32-block RAM tiles in column order. The last epoch uses its actual block count as the column pitch. The two packed planes occupy 8,606,711,808 and 14,822,670,336 bytes respectively across the two captures. The prover keeps the blinded B4 images in a private cache until the final fold, then releases each image as it is consumed. LogUp, leaf and slot sumchecks use memory buffers. Direct proving creates no witness scratch files.

The default cache budget for packed tiles and images is two thirds of available host memory, capped at 48 GiB. On macOS it uses one third of physical memory, subject to the same cap. Set `OSAKA_CACHE_MIB` to override this budget. Other allocations include the compact witness, field vectors and outer proof. Tables that do not fit retain their compact hints and regenerate one epoch per visit. Uncached images are regenerated from the same per-proof seed and block index. Setting the budget to zero exercises both fallbacks. The image fold accumulates panels of at most 64 blocks in signed 32-bit entries when the weight bound permits, with a 64-bit fallback.

The Gram prover takes two passes over tiles. An 8 × 8 matrix of cross products determines the first three messages because the epoch selector is constant on each group of eight rows. The second pass evaluates those groups at the first three challenges.

Hop 0 transforms 64-byte rings directly from balanced base-85 digits. The first three slot rounds and the first three row rounds each use an 8 × 8 matrix of cross products. The prover constructs the B4 functional from a shared key and sparse corrections. A padded panel of slot evaluations lives in RAM until the three row challenges arrive. The prover then releases it and retains the folded pair of slot arrays. The size per array is `64 × columns × ceil(7,681 / 8)` bytes, excluding the key, corrections and dense tail. Odd widths use implicit zero padding.

## Tests and reproduction

Use an absolute build directory, Python 3, GMP with its C++ headers and Go 1.24.1. Linux x86-64 uses GCC, OpenMP, AES-NI, AVX-512 BW, IFMA and VPOPCNTDQ. The native macOS build uses Apple Clang, Accelerate and Metal. The Linux and Windows builds extract the shared key, NTT and sampler definitions into the build directory with `cpp/stage.py`.

```sh
build=$(mktemp -d)
export GOTOOLCHAIN=go1.24.1
make BUILD_DIR="$build" all test-layout test test-cascade test-mainnet
for number in 26651203 26652316
do
    "$build/bin/prove_evm_block" emitted "$CAPTURES/$number" --check-witness
    "$build/bin/prove_evm_block" emitted "$CAPTURES/$number" --check-fold
done
```

Run the timing batches separately on an idle Linux host. Build and run correctness tests outside the lock. Wait for any unrelated prover to exit before starting a timed batch. Use a single physical core for the verifier, for example logical CPU 0 on a host where it is available.

```sh
flock /tmp/spliff-host-bench.lock python3 -B cpp/bench_prove.py \
    "$build/bin/prove_evm_block" "$CAPTURES" "$build/trials"
flock /tmp/spliff-host-bench.lock taskset -c 0 python3 -B cpp/bench_verify.py \
    "$build/bin/verify_evm_block" --threads 1
```

The scripts alternate captures in fresh processes, with three proofs and five verifications per block. The verifier reports process wall time, total in-process time including key and input reads, and pure verification time. Linux peak RSS comes from `wait4` in KiB. The scripts reject samples with more than half a core of background load.

The layout test compares the selected kernels to reference products. It covers partial epochs, segmented carries, unaligned offsets, GMP integer references, rank-19 key contraction and canonical Rice encoding. The cascade test proves and verifies in memory, then checks twelve mutations including individual failures of the two terminal norms. `test-mainnet` checks the public block hashes, verifies the files and runs 25 fast tamper probes per proof. `make test` runs the five forgery cases separately.

To regenerate proofs directly from the captures, use a private build directory.

```sh
set -e
for number in 26651203 26652316
do
    base="$build/$number"
    "$build/bin/prove_evm_block" emitted "$CAPTURES/$number" "$base.pub" "$base.spliff"
    wc -c < "$base.spliff"
    env -i "$build/bin/verify_evm_block" emitted "$base.pub" "$base.spliff"
    python3 -B ../../scripts/test_proof_tampering.py --public "$base.pub" \
        --proof "$base.spliff" --timeout 180 -- "$build/bin/verify_evm_block" emitted
done
```

The optional `--prepare-images <file>` and `--images <file>` interface still supports a separate offline pass. These files contain **private witness data and blinds**. Use each file for one proof only and remove it after use. At 8,262,144 bytes per block plus a 96-byte header they take 16,953,919,584 and 29,198,416,992 bytes respectively. The direct path above skips this step.

On macOS, Metal is the default for dense B4, Bin1 and Gram kernels. `--cpu` disables Metal. The shared block fold uses Accelerate. `--accelerate` also selects Accelerate SGEMM for Bin1, the Gram leaf fold and larger outer digit commitments. The outer path splits the key into three signed 12-bit limbs and limits each floating-point dot to two rings before integer recombination. The block image fold accumulates exact integer products in panels of at most 64 blocks.

On x86 the host builds the fixed public B4 key during replay and reuses it for self-verification. Every proof gets fresh blinds. On Linux the packed Gram and Bin1 products use VPOPCNTDQ, MLWE blinding transforms 16 columns at once, the signed fold uses masked 16-bit additions and the outer ring and bridge use IFMA. The standalone x86 verifier also builds on AVX2 systems with AES-NI using the scalar bridge. The Windows CUDA path uses IMMA for B4 and the signed fold, BMMA for Bin1 and Gram, and field kernels for large Fp3 folds and LogUp cubic reductions. The raw IMMA result stays on the GPU for the CDT-7 blind, two NTTs, balanced decomposition and image tag. The CUDA sampler uses the vendored BLAKE3 rounds, the same sign schedule and full 128-bit CDT comparisons. The tag kernel accumulates signed negacyclic products with centered public coefficients. The bound `71,688 × 64 × 42 × 2³⁵ < 2⁶³` covers the entire sum. The layout test compares every blind, digit and tag coordinate with the host implementation.

Bin1 uses two streams with pinned host buffers. It starts only after the first ordered root fixes the projection key. The CPU handles Go replay, witness construction, portions of the sumchecks, the shared image fold, the outer proof and self-verification.

### Windows CUDA build

Cross-compile the C++ and Go host with a POSIX-thread MinGW-w64 toolchain and a static Windows GMP installation at `$GMP`. The device library builds separately on Windows with Visual Studio 2022 and CUDA 13.1 for SM 8.6.

```sh
build=$(mktemp -d)
export GOOS=windows GOARCH=amd64 CGO_ENABLED=1 GOTOOLCHAIN=go1.24.1
export CC=x86_64-w64-mingw32-gcc-posix CXX=x86_64-w64-mingw32-g++-posix
make BUILD_DIR="$build" CUDA_WIN64=1 GMP="$GMP" all \
    "$build/bin/test_layout" "$build/bin/test_cascade"
python3 cpp/cuda/stage.py "$build/device"
```

Put the contents of `device` and the host executables together in one dedicated directory directly under the shared Windows pool. Also copy `emitted`, `proofs` and both numbered capture directories there. Run these commands from the build directory. The wrapper acquires an exclusive handle to `gpu_bench.lock` in the parent directory, checks CPU and GPU utilization and releases the handle even on failure. The file can persist between runs. The `blocks` mode runs both device checks first, then measures three fresh processes per capture. The `verify` mode uses five fresh processes per fixture. The wrapper records process lifetime, peak working set and proof size. It polls the Windows peak working set counter every 50 ms for proving and every 5 ms for verification.

```bat
build.cmd
powershell -NoProfile -NonInteractive -File run.ps1 test_layout.exe
powershell -NoProfile -NonInteractive -File run.ps1 test_cascade.exe
powershell -NoProfile -NonInteractive -File run.ps1 bench.exe
powershell -NoProfile -NonInteractive -File run.ps1 blocks
powershell -NoProfile -NonInteractive -File run.ps1 verify
```

## Lean and emitted files

```sh
cd lean
lake build
lake env "$LEAN_AUDIT" --modules-from "$PWD/.lake/build/lib/lean=$PWD"
out=$(mktemp -d)
.lake/build/bin/emit-zkevm-cones --out-dir "$out"
diff -qr ../emitted "$out"
```

Set `LEAN_AUDIT` to the matching lean-audit-kit executable. The two new epoch theorems passed direct Lean checking of `ZkEvm/ZeroTraceVerifier.lean` against the built dependencies. The 192,096-bit emission passed witness checks for all 19 tables and 28 channels on each capture. The previous full audit predates the new theorems and reported 621 theorems, 0 P0, 131 P1, 116 P2 and 0 errors.
