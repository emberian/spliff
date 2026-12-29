# Osaka EVM block prover

**Status on 2026-12-29** — Both recorded blocks replay to their expected post-state roots and pass the streaming witness checks. Both exceed the current proof layout's integer bound. Neither run produced a proof. Proof bytes, proving time and standalone verification time on these blocks are unavailable, and so are tampering rejection rates. The section on remaining work gives the proof size and verifier cost that the present parameters imply.

## Recorded blocks

The measurements below are individual runs of `--check-witness` on a shared 12-core Apple M2 Max with 96 GiB of memory, running macOS 27.2.1. Times are wall-clock milliseconds. Host load varied substantially.

| Block | Gas used | Transactions | Witness rows | Go replay | Witness build | Witness check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 26651203 | 59,943,811 | 281 | 6,731,224 | 15,371.209 | 9,201.083 | 23,459.428 |
| 26652316 | 38,590,421 | 373 | 8,711,307 | 16,480.678 | 7,028.702 | 26,171.788 |

The checker evaluates all 19 emitted cone tables, including the last partially occupied pack. It checks the three polynomial port types and sums the signed LogUp fractions for each of the 28 channels. It evaluates repeated all-padding packs once and includes their multiplicity. It derives diagnostic field points from the public statement. This checks the local witness against the emitted relations. It does not produce a proof or establish equivalence between those relations and the Osaka specification.

The files `inputs/26651203` and `inputs/26652316` contain the parent **state root**, block hash, computed post-state root and gas used. Each corresponding capture directory must supply `block.json`, `codes.bin`, `pre.nodes` and `post.nodes`. The public statement is a different record of 96 bytes, consisting of the configuration digest, parent **block hash** and block hash in that order.

## Proof layout limit

For a table with `n` witness wires, the prover rounds its instance count up to a power of two, with a minimum of 256. It distributes these instances over 256 columns. Each column contains `height = n × lanes` binary rows. The prover checks the same condition as the verifier before allocating proof matrices.

```text
2 × height × (16² + 1) × (256 × 127)² < 2⁶¹ − 1
```

The largest permitted height is **4,244,037**. The Lean theorem `ZkEvm.osaka_table_height_iff` proves the cutoff for the V6 and V7 residual formulas. The separate fixed profile in `ZeroTraceVerifier.lean` has different parameters.

| Block | Keccak rows per column | Tables over the limit | Hop-0 columns | One dense padded Hop-0 field array |
| --- | ---: | ---: | ---: | ---: |
| 26651203 | 46,313,472 | 6 | 47,897 | 128 GiB |
| 26652316 | 92,626,944 | 7 | 82,637 | 256 GiB |

Both runs exceed the bound in `keccak_round8`, `keccak_sponge`, `bytecode_rom`, `stack_rw`, `opcode_step` and `alu256`. The second also exceeds it in `mem_window_stream`. The memory figures are calculated from 8 slots, 4,096 padded ring positions, the next power of two above the column count and 64 bytes per field element. They exclude the other arrays.

## Remaining work

**Bounded-height partitions.** The height bound comes from the integer lift of the Gram identity, which sums over the rows of one table. Splitting a table into row ranges of at most 2²¹ rows therefore needs one committed Gram matrix per range and an independent random weight per range in the leaf sumcheck. The LogUp and polynomial-carry sumcheck, the port evaluations and the column commitments can stay per table. This changes the wire format, the verifier and the scalar bridge. It is not implemented.

**Memory.** The Hop-0 columns hold 2,631 blocks of 65,536 rows for block 26651203 and 4,561 for block 26652316. At one byte per base-85 digit the Hop-0 matrix is 9.42 GB and 16.25 GB. The dense slot table in the table above exists twice, once for the witness and once for the equation weights. Before Hop 0 the prover also holds two 256-column bit matrices (11.0 GB and 19.1 GB) and two folded matrices of 18 32-bit columns (24.8 GB and 43.0 GB). A sumcheck that keeps digits compact removes the dense tables but leaves these.

**Proof size.** The serializer fixes every field except the terminal opening. For the two block layouts those fields take about 93,100 to 93,600 bytes, depending on the depths of the two field sumchecks. The same count gives 97,854 bytes for the smallest layout with an all-zero opening, which is the size `test_forgery` reports. The opening has 54,784 coefficients for block 26651203 and 54,976 for block 26652316, each a discrete Gaussian of standard deviation about 1.35 × 10⁷, so no code spends fewer than 25.7 bits on average per coefficient. That is at least 176,000 bytes, and a proof of at least 269,000 bytes. The 115,000-byte goal is out of reach with the present terminal parameters.

**Verification time.** `test_forgery` builds five witness-free proof shells at the smallest layout, where every table has 256 instances. Two of them pass both field sumchecks and all seven outer hops and are rejected at the terminal check. The run took 10.96 s of wall time and 9.98 s of user time with a peak resident set of 773 MB, on the loaded host described above. The Hop-0 replay also evaluates one field weight per witness row, so its cost grows with the 172 million and 299 million rows per column of the two blocks. The 20 ms goal is out of reach with the present Hop-0 bridge.

**Negative controls.** All five shells are rejected. No tampering result is claimed, because no honest proof exists to tamper with.

## Known gaps in the argument

These follow from reading the verifier. No forged proof was built, because the prover does not yet run on a recorded block.

**Quotient bridge.** The 38 quotient equations state identities modulo 2⁶¹ − 1, or modulo a 31-bit commitment prime, in the form `L − rhs = modulus × Q` over the integers. The verifier checks them only modulo `Q36 = 2³⁶ − 303`, and the prover commits `Q` after it knows `L`. Each modulus is invertible modulo `Q36`, and `L − rhs` is far larger than `Q36`, so for any `L` there is a `Q` with `modulus × Q ≡ L − rhs (mod Q36)`. As written the check does not enforce the commitment tie, the two Libra ties, the Gram target, the evaluation-row claim or the two transpose ties. Enforcing them needs moduli whose product exceeds the largest residual, or limbs and range-checked carries small enough that every residual stays below `Q36 / 2`.

**Block weights.** The column commitment of a table is `Σ w_b × C_b` under one shared key, with public weights `w_b` between 1 and 256. `keccak_round8` has 707 blocks for block 26651203 and 1,414 for block 26652316, so many blocks share a weight, and exchanging the contents of two such blocks leaves the commitment unchanged. The commitment binds the weighted block sum only. The bus challenges are drawn from it before anything else fixes the individual blocks.

**Fold bound.** The height limit assumes folded entries below 16 × 256 × 127 = 520,192. Three base-85 planes of digits between −42 and 42 represent values up to 307,062, so the factor 16 covers what the planes can hold. With a smaller fold coefficient bound the same planes exceed that factor: at a bound of 19 the limit computed from 307,062 is 12,224,711 rows, below both recorded blocks. Raising the limit this way needs narrower planes as well. A coefficient bound of 14 with 30 fold columns fits two base-85 planes, which hold up to 3,612, and gives a limit above 4 × 10¹⁰ rows.

## Build and check

Run from this directory with Apple Clang, the macOS SDK, GMP, Go 1.24.1 or compatible, Python 3 and the Lean toolchain selected by `lean/lean-toolchain`. Use an absolute path for the build directory. The Go overlay is written there.

```sh
build=$(mktemp -d)
make BUILD_DIR="$build" prover "$build/bin/verify_evm_block" test-layout
for number in 26651203 26652316
do
    "$build/bin/prove_evm_block" emitted "$CAPTURES/$number" --check-witness
done
```

Set `CAPTURES` to the parent directory of the block captures. `make BUILD_DIR="$build" test` runs the witness-free forgery shells against the verifier. `make test-layout` compares CPU, Metal and Accelerate results and exercises packing, integer lifts against GMP, and an outer sumcheck with verifier replay. The test executable can also run without a shader argument for CPU and Accelerate only.

For a capture that fits the layout, the normal proving and verification commands are below. The verifier reads the emitted key, public statement and proof. It links only libc++ and libSystem on the tested host. Go replay, trie processing and RLP processing belong to the prover.

```sh
"$build/bin/prove_evm_block" emitted "$CAPTURE" "$build/block.pub" "$build/block.spliff" &&
    stat -f%z "$build/block.spliff" &&
    "$build/bin/verify_evm_block" emitted "$build/block.pub" "$build/block.spliff"
```

Metal is the default for the dense B4, Bin1, Gram and INT8 fold kernels. `--cpu` disables Metal. `--accelerate` selects Accelerate SGEMM for Bin1, the INT8 fold and larger outer digit commitments. It can be combined with either backend. The outer path splits the key into three signed 12-bit limbs and limits each floating-point dot to two rings before integer recombination. Dispatch to Apple matrix hardware is up to Accelerate. The sparse B4 path and the accelerated projection and fold skip zero 256-bit rings. Witness emission parallelizes independent row ranges while keeping ordered state transitions sequential.

Wire version 3 uses 18 balanced base-85 planes for the 38 exact quotients. Version 2 proofs are incompatible. The prover splits each signed dot product at the field modulus before multiplying by the challenge, retaining both the residue and quotient. Parallel folds use a disjoint destination so a worker cannot overwrite another worker's inputs.

## Lean and emitted files

```sh
cd lean
lake build
lake env "$LEAN_AUDIT" --modules-from "$PWD/.lake/build/lib/lean=$PWD"
out=$(mktemp -d)
.lake/build/bin/emit-zkevm-cones --out-dir "$out"
diff -qr ../emitted "$out"
```

Set `LEAN_AUDIT` to the matching lean-audit-kit executable. Lean 4.37.1 built all targets. The audit reported 621 theorems, 0 P0, 131 P1, 116 P2 and 0 errors. Regeneration matched all 19 cone and metadata pairs, the two static binaries and the manifest byte for byte.
