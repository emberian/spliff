# Osaka EVM block prover

**Mainnet status on 2026-12-29.** Both captures replayed to the recorded post-state roots and passed all 19 cone tables and 28 LogUp channels. The standalone verifier accepted both proofs. Version 5 of `OSKZKEV2` closes Hop 0 with a masked row and block sumcheck, a shared integer fold and the seven-hop outer cascade. The measured runs exceed the 115 KB proof, 25 ms standalone verification and 2.5 GiB prover RSS targets.

## Standalone proofs

The files in [proofs](proofs/) pair a 96-byte public statement with a proof. From this directory, verification needs only the C++ verifier, `emitted/` and each pair. The following commands run without Go or a capture directory.

```sh
build=$(mktemp -d)
make BUILD_DIR="$build" verifier
for number in 26651203 26652316
do
    stat -f%z "proofs/$number.spliff"
    env -i PATH=/usr/bin:/bin "$build/bin/verify_evm_block" emitted \
        "proofs/$number.pub" "proofs/$number.spliff"
done
```

The sizes below come from `stat -f%z`. The standalone measurements used a separate directory containing just the verifier, the emitted key and proof files with their public statements. The verifier reports the time in `verifyOsakaProof`, the time to load the emitted key and the total including input reads. All three are wall-clock milliseconds.

| Block | Blocks of 65,536 rows | Masked rounds | Proof bytes | Pure verify | Key load | Total | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 26651203 | 2,631 | 16 + 12 | 279,500 | 3135.884 | 39.627 | 3175.971 | ACCEPT |
| 26652316 | 4,561 | 16 + 13 | 279,737 | 3713.290 | 48.145 | 3761.969 | ACCEPT |

### Where the bytes and time go

| Block | Rice-coded terminal vector | Terminal tags | Terminal cross terms | Other bytes | Hop 0 columns | Bytes per slot array |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 26651203 | 181,586 | 27,360 | 5,760 | 64,794 | 2,386 | 3,754,075,136 |
| 26652316 | 181,636 | 27,360 | 5,760 | 64,981 | 2,534 | 3,986,934,784 |

The four-column terminal opening retains rank 19, CDT level 13 and both norm checks. With 56,256 coordinates and Rice parameter 24, the remainder and unary terminator alone require at least 175,800 bytes. For a fixed input with `R` rings and `m` terminal columns, the vector has `64 × (ceil(R / m) + 24)` coordinates. Reducing `m` to two or three increases this length.

The verifier evaluates the independent transpose weights from table adjoints, lane products and the block point. It also expands the commitment keys and evaluates the radix-64 bridge over millions of Gram, projection and evaluation digits. The full verifier includes all of that work. The prover has eliminated the old 256 and 512 GiB padded array pairs. The two smaller slot arrays, packed tables and proof scratch still exceed the memory target.

### Proving measurements

Each proof used two invocations on the shared machine described below. Both invocations replay the block and build the witness. Image preparation measures the offline B4 pass alone. Cold proving starts after the second witness build and ends before self-verification. The wall times in seconds include the complete invocations. RSS is the high-water mark for each process in bytes. No warm iterations were requested.

| Block | Pass | Go replay (ms) | Witness (ms) | Preparation or cold proving (ms) | Self-verify (ms) | Wall (s) | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 26651203 | Prepare | 7761.304 | 3157.652 | 765684.916 | — | 776.79 | 1,981,775,872 |
| 26651203 | Prove | 6441.193 | 3478.773 | 300577.06 | 6939.076 | 317.94 | 15,906,471,936 |
| 26652316 | Prepare | 6913.697 | 4921.597 | 849344.034 | — | 861.33 | 2,441,347,072 |
| 26652316 | Prove | 2430.738 | 1827.126 | 203244.17 | 3797.096 | 211.88 | 24,932,057,088 |

The following stages are included in cold proving. Times are milliseconds. The first proof was generated before the final verifier arithmetic optimizations and verified again with the current standalone binary.

| Block | Cone evaluation | First root | LogUp and polynomial | Projections and Gram | Leaf sumcheck | Block sumcheck | Shared fold | Outer cascade |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26651203 | 9512.84 | 455.26 | 20903.03 | 59021.40 | 36358.87 | 23311.31 | 38249.22 | 112765.09 |
| 26652316 | 19146.75 | 1174.64 | 14598.49 | 53817.58 | 23700.64 | 16634.61 | 46895.16 | 27276.19 |

## Recorded blocks

Each capture under `$CAPTURES/<number>` must supply `block.json`, `codes.bin`, `pre.nodes` and `post.nodes`. The files `inputs/26651203` and `inputs/26652316` contain the parent **state root**, block hash, computed post-state root and gas used. The public statement is a different record of 96 bytes, consisting of the configuration digest, parent **block hash** and block hash in that order.

The earlier measurements below are individual `--check-witness` runs on a shared 12-core Apple M2 Max with 96 GiB of memory running macOS 27.2.1. Times are wall-clock milliseconds. RSS is the process high-water mark in bytes reported by `/usr/bin/time -l`. Host load varied between runs.

| Block | Gas used | Transactions | Witness rows | Go replay | Witness build | Witness check | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26651203 | 59,943,811 | 281 | 6,731,224 | 3577.788 | 2258.807 | 7456.012 | 1,845,428,224 |
| 26652316 | 38,590,421 | 373 | 8,711,307 | 3182.567 | 2802.387 | 10149.483 | 2,341,666,816 |

The checker evaluates 64 instances at a time, including the last partially occupied pack. It checks all three polynomial port types and sums signed LogUp fractions for each channel. It evaluates repeated all-padding packs once and includes their multiplicity. Diagnostic field points come from the public statement. These checks exercise the emitted relations. They do not establish equivalence between those relations and the Osaka specification.

The builder indexes ports by clock, compresses opcode and stack packs, parallelizes independent ROM and transaction work and releases trace sections after their last use. Ordered state transitions remain sequential. Normal proving skips the separate diagnostic, evaluates the low bit of each affine operation, and retains the protocol checks and final self-verification.

## Gram epochs and block folding

The Lean theorem `ZkEvm.osaka_table_height_iff` proves a maximum of 4,244,037 rows for a single Gram identity under the V6 and V7 bounds. The inequality applies per epoch.

```text
2 × rows × (16² + 1) × (256 × 127)² < 2⁶¹ − 1
```

Each table splits at 2²¹ rows per column, or 32 blocks of 65,536 rows. The Lean theorems `osaka_gram_epoch_no_wrap` and `osaka_gram_epoch_digit_no_wrap` show that doubling the residual bounds still satisfies the inequality, including for the full balanced-digit ranges. The last epoch is rounded to a complete block with zero padding. The prover commits the upper triangle of each symmetric 256 × 256 Gram matrix in four base-85 planes. Binary inputs make the diagonal equal to the column sums. Independent Fp3 weights sampled after the second commitment select the epochs in a masked cubic leaf sumcheck. The selector depends only on row bits 21 and above. The verifier evaluates it at the same endpoint.

The separate `--check-fold` diagnostic evaluates the real cone data in tiles of at most two epochs, computes the Gram matrices on Metal and compares nine bilinear forms and their diagonals against direct Accelerate INT8 products in every epoch. It folds all witness blocks across all tables into **one 65,536 × 18 signed integer buffer** using public test weights. For every output column, one B4 coordinate and one Bin1 row are evaluated independently before and after folding. Both must agree exactly. The times below exclude replay and witness construction. RSS covers the whole process.

| Block | Keccak rows per column | Keccak epochs | Total epochs | Blocks | Fold check (ms) | Peak RSS (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 26651203 | 46,313,472 | 23 | 95 | 2,631 | 47242.717 | 2,206,793,728 |
| 26652316 | 92,626,944 | 45 | 155 | 4,561 | 94364.286 | 2,671,181,824 |

## Block opening in OSKZKEV2 version 5

The wire version and the Fiat-Shamir domain change together. The first commitment covers the ordered B4 images of every block. The second covers the Bin1 projections, Gram epochs and bus evaluation rows. The prover commits both cubic Libra masks, the quadratic block mask and the outer masks before deriving the Bin1 seed.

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

The prover therefore commits a hidden matrix `E[g,c] = Σ(i) eq(r_in,i) W[g,i,c]` using a separate R36 key. The endpoint uses `Σ(g,c) eq(r_blk,g) α[table(g),c,j] E[g,c]` for each output. After this commitment, the transcript selects 18 independent pairs of integer vectors `β[g,j]` in [−511,511] and `D[c,j]` in [−127,127]. The shared fold produces a single 65,536 × 18 signed integer block. For each column it checks

```text
F[i,j] = Σ(g,c) β[g,j] D[c,j] W[g,i,c]
Σ(i) eq(r_in,i) F[i,j] = Σ(g,c) β[g,j] D[c,j] E[g,c].
```

The prover applies the same weights to the B4 commitment digits and blinds. Hop 0 checks the 18 digit combinations against the ordered image tags and checks the sampled B4 coordinates. The original column tags are committed before the field equation mixers. The endpoint and projection identities share a random linear combination chosen after the tags. The new reduction and parameters have no end-to-end Lean soundness proof or independent security audit.

### Integer bridge and working storage

Each scalar equation splits into segments of at most 2,000,000 digit terms. Each segment has a quotient, ten internal carries and, except at the end, a signed residue passed to the next segment. The carry commitment precedes five independent batches of radix-64 limb checks. The final segment subtracts the claimed field value and has no outgoing residue. Parallel workers own disjoint complete rings and stop at segment boundaries.

For digits in [−42,42], the five places 1, 85, 85², 85³ and 4,000,000 bound a quotient or carry by 194,100,312 in absolute value. Each limb residual is bounded by `2,000,000 × 42 × 63 + 128 × 194,100,312 + 84 + 63`, below `Q36 / 2`. This argument depends on the outer commitment enforcing the assumed short digit bounds.

The Gram prover takes two passes over tiles. An 8 × 8 matrix of cross products determines the first three messages because the epoch selector is constant on each group of eight rows. The second pass evaluates those groups at the first three challenges. Hop 0 stores actual rings for the first three slot rounds and introduces the power-of-two row and column padding only after the slot variables have been evaluated.

## Tests and reproduction

Run from this directory with Apple Clang, the macOS SDK, GMP, Go 1.24.1 or compatible, Python 3 and the Lean toolchain selected by `lean/lean-toolchain`. Use an absolute build directory for the Go overlay and binaries.

```sh
build=$(mktemp -d)
make BUILD_DIR="$build" all test-layout
make BUILD_DIR="$build" test
make BUILD_DIR="$build" test-cascade
make BUILD_DIR="$build" test-mainnet
for number in 26651203 26652316
do
    /usr/bin/time -l "$build/bin/prove_evm_block" emitted "$CAPTURES/$number" --check-witness
    /usr/bin/time -l "$build/bin/prove_evm_block" emitted "$CAPTURES/$number" --check-fold
done
```

The layout test compares CPU, Metal and Accelerate results. It checks the field reduction against a direct sparse inner product for heterogeneous lane counts and unaligned block offsets, verifies the transcript replay and checks that changing a block round changes the projection. It also covers a partial Gram epoch, ordered image tags, the segmented carry boundary, GMP integer references and the rank-19 key contraction. The cascade test uses a synthetic key with one two-block table and performs an in-memory prove, serialize, deserialize and verify round trip. It mutates the first row round, first and last block rounds and evaluation commitment separately.

`test-mainnet` compares the public block hashes against `inputs/`, verifies both files and runs the 25-probe tampering suite for each. It requires Python 3 and the standalone verifier. The five forgery cases run separately under `make test`.

The layout and cascade tests passed. The verifier rejected all five forgery cases, all four targeted cascade mutations and both mainnet proofs paired with the other block's statement. Both unmodified mainnet proofs passed the tampering script's positive control.

| Block | Pure verify in `test-mainnet` (ms) | Tampered proofs rejected | False accepts |
| --- | ---: | ---: | ---: |
| 26651203 | 2260.145 | 25 / 25 | 0 |
| 26652316 | 2147.087 | 25 / 25 | 0 |

The prover can regenerate block images from its private seed in a single invocation. To avoid repeating the B4 and blinding work, the measured runs used an offline pass. Its output holds **private witness data and blinds**. Create it in a private directory for one proof and remove it after use. Each block takes 8,262,144 bytes plus a shared 96-byte header. With `--accelerate --images`, large packed tables also use unlinked temporary files. Allow space for both the image file and the packed tables.

```sh
set -e
for number in 26651203 26652316
do
    base="$build/$number"
    /usr/bin/time -l "$build/bin/prove_evm_block" emitted "$CAPTURES/$number" \
        --prepare-images "$base.images"
    /usr/bin/time -l "$build/bin/prove_evm_block" emitted "$CAPTURES/$number" \
        "$base.pub" "$base.spliff" --accelerate --images "$base.images"
    rm "$base.images"
    stat -f%z "$base.spliff"
    "$build/bin/verify_evm_block" emitted "$base.pub" "$base.spliff"
    python3 -B ../../scripts/test_proof_tampering.py --public "$base.pub" \
        --proof "$base.spliff" --timeout 180 -- "$build/bin/verify_evm_block" emitted
done
```

Omit the preparation command, the `--images` argument and the removal command to run directly from the capture. The standalone verifier reads only the emitted key, the 96-byte statement and the proof. Go replay, trie processing and RLP processing belong to the prover.

Metal is the default for dense B4, Bin1 and Gram kernels. `--cpu` disables Metal. The shared block fold uses Accelerate. `--accelerate` also selects Accelerate SGEMM for Bin1, the Gram leaf fold and larger outer digit commitments. The outer path splits the key into three signed 12-bit limbs and limits each floating-point dot to two rings before integer recombination. The block image fold accumulates exact integer products in panels of at most 64 blocks.

## Lean and emitted files

```sh
cd lean
lake build
lake env "$LEAN_AUDIT" --modules-from "$PWD/.lake/build/lib/lean=$PWD"
out=$(mktemp -d)
.lake/build/bin/emit-zkevm-cones --out-dir "$out"
diff -qr ../emitted "$out"
```

Set `LEAN_AUDIT` to the matching lean-audit-kit executable. The two new epoch theorems passed direct Lean checking of `ZkEvm/ZeroTraceVerifier.lean` against the built dependencies. The existing emitter reproduced all 41 files byte for byte. The previous full audit predates the new theorems and reported 621 theorems, 0 P0, 131 P1, 116 P2 and 0 errors.
