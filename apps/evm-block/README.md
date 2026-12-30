# Osaka EVM block prover

**Mainnet status on 2026-12-29.** Both captures replayed to the recorded post-state roots and passed all 19 cone tables and 28 LogUp channels. The prover accepts both table heights. The full proof path still exceeds physical memory at Hop 0. Neither block produced a `.spliff` file, so proof bytes, cold and warm proving times, standalone verification times and tampering results are unavailable.

## Recorded blocks

Each capture under `$CAPTURES/<number>` must supply `block.json`, `codes.bin`, `pre.nodes` and `post.nodes`. The files `inputs/26651203` and `inputs/26652316` contain the parent **state root**, block hash, computed post-state root and gas used. The public statement is a different record of 96 bytes, consisting of the configuration digest, parent **block hash** and block hash in that order.

The measurements below are individual `--check-witness` runs on a shared 12-core Apple M2 Max with 96 GiB of memory running macOS 27.2.1. Times are wall-clock milliseconds. RSS is the process high-water mark in bytes reported by `/usr/bin/time -l`. Host load varied between runs.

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

## Wire version 4

The transcript and wire layout changed together. Earlier proofs are incompatible.

* **Ordered block commitments.** Each blinded B4 block gets its own R36 image. The second tier commits the ordered sequence of images with a separate counter-mode key for each 2,048-ring chunk. Opening weights are sampled after this root and are distinct within each table. The prover regenerates a block at a time and folds its digits and blinding terms. Hop 0 checks the linear combination against the ordered images.
* **Integer bridge.** The original Hop-0 column tags are committed before the source-field challenges. Each scalar equation is then split into segments of at most 2,000,000 digit terms. Each segment has a quotient, ten internal carries and, except at the end, a signed residue passed to the next segment. The carry commitment precedes five independent batches of radix-64 limb checks. The final segment subtracts the claimed field value and has no outgoing residue.
* **Bounds.** For digits in [−42, 42], the five places 1, 85, 85², 85³ and 4,000,000 bound a quotient or carry by 194,100,312 in absolute value. Each limb residual is bounded by `2,000,000 × 42 × 63 + 128 × 194,100,312 + 84 + 63`, below `Q36 / 2`. This argument depends on the outer commitment enforcing the assumed short digit bounds. The protocol changes have no new end-to-end Lean soundness proof or independent security audit.

## Remaining proof costs

| Block | Hop-0 columns | Two dense slot arrays | Terminal Gaussian coordinates |
| --- | ---: | ---: | ---: |
| 26651203 | 49,202 | 256 GiB | 54,656 |
| 26652316 | 84,058 | 512 GiB | 54,912 |

The prover reports these layout sizes before materializing matrices. Both attempts with `--accelerate --warm 1` stopped at the physical-memory check. A single array has eight slots, 4,096 padded ring positions, the next power of two above the column count and 64 bytes per field element. The witness and equation arrays coexist in the first sumcheck round. The two aborted runs peaked at 1,946,091,520 and 2,342,469,632 bytes of RSS respectively, before either slot array was allocated.

The shared-key fold establishes a linear identity for one vector of block weights. The proof also needs the leaf and bus transpose evaluations. Their weights depend on the table, wire, lane and evaluation point. The one folded buffer does not determine those evaluations. The current cascade retains 18 columns per block plus commitment data and the radix witnesses. Replacing those columns requires a verified reduction that preserves the transpose identities. The standalone verifier still traverses the expanded digit equations.

The terminal opening alone has more than 54,000 coordinates at a Gaussian standard deviation of about 1.35 × 10⁷. At roughly 25.7 bits per coordinate this costs about 175 KB on average, before the rest of the transcript. The current layout cannot meet the 115 KB target. No verification run on these blocks established the 25 ms target.

## Tests and reproduction

Run from this directory with Apple Clang, the macOS SDK, GMP, Go 1.24.1 or compatible, Python 3 and the Lean toolchain selected by `lean/lean-toolchain`. Use an absolute build directory for the Go overlay and binaries.

```sh
build=$(mktemp -d)
make BUILD_DIR="$build" all test-layout
make BUILD_DIR="$build" test
make BUILD_DIR="$build" test-cascade
for number in 26651203 26652316
do
    /usr/bin/time -l "$build/bin/prove_evm_block" emitted "$CAPTURES/$number" --check-witness
    /usr/bin/time -l "$build/bin/prove_evm_block" emitted "$CAPTURES/$number" --check-fold
done
```

`test-layout` compares CPU, Metal and Accelerate results. It exercises a full Gram epoch and a partial tail, the cubic selector, reordered block images, the segmented carry boundary and GMP integer references. `test` rejected all five witness-free controls. The first two reached the terminal diagonal check. `test-cascade` passed an in-memory prove, serialize, deserialize and verify round trip with a synthetic key and one two-block table. The test used 5,911,576,576 bytes of peak RSS and wrote no proof files.

For a capture that fits the current proof layout, the verifier reads only the emitted key, public statement and proof. Go replay, trie processing and RLP processing belong to the prover. The tampering test needs a valid positive control.

```sh
"$build/bin/prove_evm_block" emitted "$CAPTURE" "$build/block.pub" "$build/block.spliff" --accelerate --warm 1 &&
    stat -f%z "$build/block.spliff" &&
    "$build/bin/verify_evm_block" emitted "$build/block.pub" "$build/block.spliff" &&
    python3 -B ../../scripts/test_proof_tampering.py --public "$build/block.pub" \
        --proof "$build/block.spliff" -- "$build/bin/verify_evm_block" emitted
```

Metal is the default for the dense B4, Bin1, Gram and INT8 kernels. `--cpu` disables Metal. `--accelerate` selects Accelerate SGEMM for Bin1, the INT8 fold and larger outer digit commitments. The outer path splits the key into three signed 12-bit limbs and limits each floating-point dot to two rings before integer recombination. Dispatch to Apple matrix hardware is up to Accelerate.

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
