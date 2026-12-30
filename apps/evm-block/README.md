# Osaka EVM block prover

Both Osaka captures replay to their recorded post-state roots. The two checked-in `OSKZKEV2` version 6 proofs use the original emitted key. The standalone verifier accepts both. It reads zero bytes of raw trace.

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
| 26651203 | 2,631 | 16 + 12 | 110,859 |
| 26652316 | 4,561 | 16 + 13 | 110,971 |

Fresh AVX-512 proofs measured 110,877 and 110,994 bytes, respectively. Both reproduced the pinned statements byte for byte. Each passed self-verification and standalone verification. The blinded proofs vary in size between runs.

### Where the bytes and time go

| Block | Rice-coded terminal vector | Terminal tags | Terminal cross terms | Other bytes | Hop 0 columns | Bytes per folded slot array |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 26651203 | 42,478 | 21,888 | 4,608 | 41,885 | 958 | 58,920,832 |
| 26652316 | 42,475 | 21,888 | 4,608 | 42,000 | 1,017 | 62,549,568 |

The terminal vector fell from 56,256 to 14,976 coordinates. Both encodings use Rice parameter 21. Four terminal columns carry rank-19 tags and a 4 × 4 cross matrix. The 32-byte terminal seed is included in other bytes. The verifier reconstructs the Gaussian tag and its cross column from the response, checks the full transcript digest and enforces both norm bounds.

The final balanced decomposition already uses two planes. For these blocks the last step has 208 rings per column. With `d` planes the next input has `424 + 208d` active rings. The terminal response has `64 × (ceil((424 + 208d) / m_leaf) + 24)` coordinates. Setting `d = 3` and `m_leaf = 1` gives 68,608 coordinates. At Rice parameter 16 the response alone would need at least 145,792 bytes plus the parameter byte. The CDT level determines the response noise independently of this packing choice.

The decoder checks the canonical Rice parameter while reading each quotient and remainder. The bit cost is discrete convex in the parameter. The smaller parameter wins a tie, so the left neighbor must be infeasible or strictly more expensive, and the right neighbor must cost at least as much. The two running differences take constant space. The verifier also checks the quotient cap, zero padding, exact end of input, the infinity norm and the squared Euclidean norm with integer arithmetic.

The largest part of Hop 0 is the 18 folded B4 digit vectors. They occupy 841 columns of 7,680 data rings plus one hiding ring each. Bin1 already aggregates projections by table. The three metadata sections share a column key and have separate ordered roots. Their contents still enter the Hop 0 equations.

| Block | B4 digits | Image tags | Bin1, Gram and bus | Block evaluations | Folded witness | Auxiliary | Carries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26651203 | 841 | 17 | 39 | 42 | 15 | 2 | 2 |
| 26652316 | 841 | 29 | 55 | 72 | 15 | 3 | 2 |

The verifier contracts the shared metadata key once. It precomputes the column factors for each contiguous run of B4 planes and reuses tag row contractions every 160 blocks. The radix-64 bridge still checks the integer equations. It samples eight B4 coordinates and also handles dense Gram, projection, evaluation and folded witness digits. A reduction modulo the 61-bit prime would discard quotients needed by the 36-bit ring and the two B4 primes. Each opening has its own block and column weights. Binding the first root before sampling a single field mixer would leave those cross-modulus equations unresolved.

### Remote measurements

The RTX 3080 test covers one full Bin1 and Gram epoch of 2,097,152 rows per column. It uses deterministic synthetic packed bits, includes both host-to-device transfers and both output transfers, and checks 256 entries of each result against scalar popcounts after every iteration. After one warm-up the median was **19.674 ms** over five iterations, with a range of **19.480–20.329 ms**. At launch uptime was 7 h 7 min 44 s, CPU load was 0% and GPU load was 0%. The measurement excludes the rest of the prover. The Linux proving runs were correctness checks on a shared host. Background work prevented a quiet standalone verifier batch. Neither the 28 ms verification target nor the 5–10 s proving target was demonstrated.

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
| 26651203 | 46,313,472 | 23 | 95 | 2,631 |
| 26652316 | 92,626,944 | 45 | 155 | 4,561 |

## Block opening in OSKZKEV2 version 6

The wire version and Fiat-Shamir domain changed together. Version 6 needs the matching verifier. The original 96-byte public statements are unchanged.

The first ordered root covers the B4 image tags of every block. The prover commits two mask banks before deriving the Bin1 seed. The early bank holds the two cubic masks, the quadratic block mask, the first four outer masks and the bridge pads. The late bank holds the remaining three outer masks. The first cascade transition checks the scalar mask equations.

LogUp and the polynomial constraints share a masked sumcheck over 22 instance bits and eight port bits on these captures. The port rounds reduce the bus evaluations to three field elements per table. The polynomial residuals occupy port zero. Both proofs carry 67 endpoint field elements, including the polynomial openings and the mask evaluation. The second ordered root covers Bin1 projections, Gram epochs and bus evaluation rows. The leaf sumcheck then takes 26 or 27 rounds.

Each table has its own number of lanes, rounded to a power of two. For a table with `2^k` lanes, row `i` of local block `b` corresponds to lane `i mod 2^k` and wire `b × 2^(16−k) + floor(i / 2^k)`. Blocks are concatenated in table order. Only the final global block domain is padded to a power of two. The last physical block of each table has zero witness padding.

The prover batches the two leaf transpose claims, the bus transpose claim and the Bin1 projection equations with fresh field weights after the leaf messages. For each of the 18 INT8 columns, the resulting weight vector is a sum of three products. The leaf and bus terms each factor as a lane equality vector times a wire adjoint. The Bin1 term is a shared projected key row scaled by the original Bin1 block weight. This keeps the independent Bin1 weights in the statement. The verifier computes the adjoints once per table and contracts the factors at the sumcheck point. The emitted manifest lists 261,104 witness bits across the 19 templates, including 48,178 in the ALU table.

For global block index `g`, raw witness column `c` and INT8 output `j`, the masked quadratic sumcheck reduces

```text
Σ(g,i,j) V[g,i,j] Z[g,i,j] + λ Σ(mask)
Z[g,i,j] = Σ(c) W[g,i,c] α[table(g),c,j]
```

to the sum of 18 products at one common point, plus the mask evaluation. The low 16 rounds combine rows. While processing lane bits, the prover sums the wire factors into lane vectors. Once a table's lane point is fixed, it revisits packed bits and switches to wire vectors. The shared Bin1 term has one pair of row vectors. The remaining 12 or 13 rounds use zero-padded vectors indexed by global block. The verifier derives the round count and all padding from the key and lane heights.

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

Cone evaluation scatters bounded column panels into unlinked temporary files, in 32-block epoch order. Normal proving releases compact witness rows after their last bus pass. Large LogUp and leaf field arrays also use private temporary storage. The leaf, block sumcheck and shared fold revisit one epoch at a time. The image fold uses panels of at most 64 blocks. Its accumulator uses 32-bit signed entries when the block count and weight bound permit, with a 64-bit fallback.

The Gram prover takes two passes over tiles. An 8 × 8 matrix of cross products determines the first three messages because the epoch selector is constant on each group of eight rows. The second pass evaluates those groups at the first three challenges.

Hop 0 transforms 64-byte rings directly from balanced base-85 digits. The first three slot rounds and the first three row rounds each use an 8 × 8 matrix of cross products. The prover constructs the B4 functional from a shared key and sparse corrections. Only the folded pair of slot arrays is materialized after those six rounds. The size per array is `64 × columns × ceil(7,681 / 8)` bytes, excluding the key, corrections and dense tail. Odd widths use implicit zero padding.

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

On an idle Linux benchmarking host, run `python3 cpp/bench_verify.py "$build/bin/verify_evm_block"`. It alternates the two pinned proofs for five invocations each, with a fresh verifier process per invocation. It reports the median, minimum and maximum for pure verification and the total including key and input reads. The entire batch is discarded if background CPU use exceeds half a core before or during a sample.

Both pinned proofs passed on Linux and Windows. The Linux verifier rejected all five forgery cases, both swapped statements and 25 of 25 fast tamper probes on each pinned and fresh proof. Both x86 builds passed the layout and cascade tests.

The layout test compares the selected kernels to reference products. It covers partial epochs, segmented carries, unaligned offsets, GMP integer references, rank-19 key contraction and canonical Rice encoding. The cascade test proves and verifies in memory, then checks twelve mutations including individual failures of the two terminal norms. `test-mainnet` checks the public block hashes, verifies the files and runs 25 fast tamper probes per proof. `make test` runs the five forgery cases separately.

The prover can regenerate block images from its private seed in a single invocation. To avoid repeating the B4 and blinding work, use an offline pass. Its output holds **private witness data and blinds**. Create it in a private directory for one proof and remove it after use. Each block takes 8,262,144 bytes plus a shared 96-byte header. Allow additional disk space for the unlinked packed tables, field arrays and slot scratch in either proving mode. The image file sizes are 21,737,700,960 and 37,683,638,880 bytes respectively.

```sh
set -e
for number in 26651203 26652316
do
    base="$build/$number"
    "$build/bin/prove_evm_block" emitted "$CAPTURES/$number" \
        --prepare-images "$base.images"
    "$build/bin/prove_evm_block" emitted "$CAPTURES/$number" \
        "$base.pub" "$base.spliff" --images "$base.images"
    rm "$base.images"
    wc -c < "$base.spliff"
    env -i "$build/bin/verify_evm_block" emitted "$base.pub" "$base.spliff"
    python3 -B ../../scripts/test_proof_tampering.py --public "$base.pub" \
        --proof "$base.spliff" --timeout 180 -- "$build/bin/verify_evm_block" emitted
done
```

Omit the preparation command, the `--images` argument and the removal command to run directly from the capture. The standalone verifier reads only the emitted key, the 96-byte statement and the proof. Go replay, trie processing and RLP processing belong to the prover.

On macOS, Metal is the default for dense B4, Bin1 and Gram kernels. `--cpu` disables Metal. The shared block fold uses Accelerate. `--accelerate` also selects Accelerate SGEMM for Bin1, the Gram leaf fold and larger outer digit commitments. The outer path splits the key into three signed 12-bit limbs and limits each floating-point dot to two rings before integer recombination. The block image fold accumulates exact integer products in panels of at most 64 blocks.

On x86 the host builds the fixed public B4 key during replay and reuses it for self-verification. Every proof gets fresh blinds. On Linux the packed Gram and Bin1 products use VPOPCNTDQ, the signed fold uses masked 16-bit additions and the outer ring and bridge use IFMA. The Windows CUDA path uses IMMA for B4 and the signed fold, BMMA for Bin1 and Gram, and field kernels for large Fp3 folds and LogUp cubic reductions. Bin1 uses two streams with pinned host buffers. The CPU still runs replay, witness construction, blinding and parts of the sumchecks and outer proof.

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

Put the contents of `device` and the host executables together in one dedicated directory directly under the shared Windows pool. Run these commands there. The wrapper exclusively creates `gpu_bench.lock` in the parent directory, checks CPU and GPU utilization and releases its lock even on failure. The build and test scripts keep temporary files in the launch directory.

```bat
build.cmd
powershell -NoProfile -NonInteractive -File run.ps1 test_layout.exe
powershell -NoProfile -NonInteractive -File run.ps1 test_cascade.exe
powershell -NoProfile -NonInteractive -File run.ps1 bench.exe
```

## Lean and emitted files

```sh
cd lean
lake build
lake env "$LEAN_AUDIT" --modules-from "$PWD/.lake/build/lib/lean=$PWD"
out=$(mktemp -d)
.lake/build/bin/emit-zkevm-cones --out-dir "$out"
diff -qr ../emitted "$out"  # Expect differences when testing a new configuration.
```

Set `LEAN_AUDIT` to the matching lean-audit-kit executable. The two new epoch theorems passed direct Lean checking of `ZkEvm/ZeroTraceVerifier.lean` against the built dependencies. A separate experimental emission with 198,411 witness bits across the 19 templates passed both capture witness checks. Holding lane counts fixed gives 2,162 and 3,753 blocks respectively. It changes the configuration digest, so matching new statements and proofs are required before replacing the pinned key. The previous full audit predates the new theorems and reported 621 theorems, 0 P0, 131 P1, 116 P2 and 0 errors.
