# Standalone folded receipts with 8,192-ring blocks

For 65,536 SHA-256 rows, one B4 receipt with packed leaf images took
**531,812 bytes** (519.35 KiB). The leaf images and partials occupy
171,008 bytes. The largest remaining item is Whiteout. Its response
alone exceeds 90 KiB in every ordinary profile.

## B4 v4 and PM60 v6 measurements before packing the high bits

| Workload | Family | Reductions | Leaf columns | Proof bytes | KiB | Prove s | Warm verify ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SHA-256 × 65,536 | B4 | 6 | 24 | 534,850 | 522.31 | 21.50 | 72.716 |
| SHA-256 × 65,536 | PM60 | 7 | 24 | 545,168 | 532.39 | 194.87 | 74.578 |
| Keccak-f[1600] × 65,536 | B4 | 7 | 23 | 540,057 | 527.40 | 109.63 | 102.823 |
| RV64IM SHA-256, 65,536 cycles | PM60 | 5 | 23 | 584,991 | 571.28 | 3.01 | 89.371 |
| ML-DSA-44, 64 signatures | PM60 | 6 | 24 | 628,025 | 613.31 | 16.13 | 135.578 |

All five receipts passed `VerifierKey::verify_hiding` with ZeroAbortZk
and the zero-import Wasm `verify_receipt` export. Each verifier rejected
25 distributed single-bit changes to each proof. The Wasm test also
changed the statement and checked that a failed key initialization
clears the previous key. Native verification reconstructed the error
block and checked the full 77,696-coordinate response. The observed
squared norms used 50.61% to 51.40% of the allowed budget.

Additional native runs on the same RV64IM input checked each remaining
ordinary profile. Each passed the norm and operator checks, verified under
its own tag and rejected all 25 mutations.

| Profile | Coordinates including error | Minimum Rice bytes | Response bytes | Total bytes |
| --- | ---: | ---: | ---: | ---: |
| CompactZk | 77,440 | 256,608 | 267,479 | 583,771 |
| ZeroAbortZk | 77,696 | 257,040 | 268,027 | 584,991 |
| StatisticalLhlZk | 80,384 | 265,680 | 277,112 | 594,748 |
| StatisticalLhlZk72 | 80,384 | 265,680 | 277,045 | 594,681 |

The separate [constant-time SHA-256 batch test](../tests/hash64k.rs)
produced 534,955 bytes and failed its existing 300,000-byte assertion.

The measurements used Rust 1.101.0 in release mode on a shared AMD EPYC
Milan VM. The prover used eight Rayon threads and structural zero skipping.
A separate process loaded the relation, statement and proof, ran two
warmups and reported the median of nine one-thread verifications.
Elapsed times include scheduling delays. The earlier M2 Max measurements
below use different hardware. The RV64IM application also changed from
four tables to five. Proof sizes cover the entire serialized receipt
without the public statement or relation. Fresh randomness changes the
Rice and hint lengths.

## Why the reductions stop

The [layout](../../spliff-verify/src/pcs/layers.rs) balances two costs.
For a block of width `r` and a plane stride of `mp`, the successor needs
at least `8 × (r + 64 × mp)` digit rings. The 64 logical rings per block
are 48 image rings and 16 partial rings. **The folded vector of length
`r` expands into eight planes too.** An 8,192-ring block contributes
65,536 digits to the next layer even before the first image.

Ignoring rounding, doubling the width helps above `2 × r² / 64` input
rings. These crossings give the three switches at 32,768, 131,072 and
524,288 rings. The compact schedule uses one level per tree through
128 live blocks. Larger layers round the stride to a power of two.
Both paths include low remainders, masks, blinding banks and linear pads.

| B4 SHA-256 digit rings | Width | Live blocks | Plane stride | Next digit rings |
| ---: | ---: | ---: | ---: | ---: |
| 12,988,720 | 8,192 | 1,586 | 2,048 | 1,150,768 |
| 1,150,768 | 8,192 | 141 | 256 | 241,136 |
| 241,136 | 4,096 | 59 | 59 | 64,576 |
| 64,576 | 2,048 | 32 | 32 | 34,344 |
| 34,344 | 2,048 | 17 | 17 | 26,656 |
| 26,656 | 1,024 | 27 | 27 | 23,576 |

The last fold takes up to 24 columns. At 24 columns one more reduction
would save two images and partials at the cost of two roots, another
sumcheck pair and one more pass over the key. Even without auxiliary
rings, a recursive step from above the cutoff needs at least 20,992
digit rings or 21 columns. See `Stepped.next_size_floor` in
[FastHidingPcs](../../../lean/Spliff/FastHidingPcs.lean).

## Where the bytes go

The current encoding packs 52-bit indices without per-image padding.
The 25 images contain 31,200 words, rounded up once to 488 cascade rings.
They save 3,072 bytes. The Whiteout response was 34 bytes longer in the
new sample, so the measured receipts differ by 3,038 bytes.

| B4 SHA-256 component | Calculation | Previous bytes | Packed bytes |
| --- | --- | ---: | ---: |
| Rounded leaf images | 25 × 1,248 words, padded to 64 words | 128,000 | 124,928 |
| Masked partials | 24 × 64 × 30 | 46,080 | 46,080 |
| Recursive roots | 6 × 2 × 12 × 256 | 36,864 | 36,864 |
| All other sumcheck data, including padding | 693 × 120 − 46,080 | 37,080 | 37,080 |
| Whiteout response | Lift, hint and Rice stream | 267,942 | 267,976 |
| Remaining fields | Stage roots, terminal root, ties, digests and framing | 18,884 | 18,884 |
| **Entire receipt** | | **534,850** | **531,812** |

The packed sample used `folded_profile sha256 65536 b4 2` with eight
prover threads. The native verifier and the zero-import Wasm
`verify_receipt` export accepted it and rejected all 25 single-bit
mutations at evenly spaced offsets.

The [Rice decoder](../../spliff-core/src/codec.rs) needs at least
`k + 1` bits per transmitted coefficient. At k = 26, the 1,024 data
rings alone cost 221,184 bytes. Adding the packed mask banks, partials,
low remainders and profile-specific terminal bank raises the minimum to
256,608–265,680 bytes. See [terminal parameters](../../spliff-verify/TERMINAL.md)
and `Radix.folded_response_floor` in
[WholeSystemSecurity](../../../lean/Spliff/WholeSystemSecurity.lean).
For B4 SHA-256, removing both the full response and the leaf messages
would still leave 92,828 bytes, 668 above the 90 KiB budget.
The sumcheck messages excluding leaf partials already occupy 103,200 bytes
for RV64IM and 132,960 for ML-DSA-44. Reaching 90 KiB across applications
requires reducing the link and sumcheck traffic as well as replacing the
wide response and leaf messages.

## Bounds and implementation

* Stage one and the 2,048-ring tree kernels keep their original prefixes.
  The 12 × 8,192 slot matrix takes 48 MiB. Its native spectra take another
  96 MiB. These are lazy caches in addition to the tree prefix. Byte
  kernels use distinct key stripes and combine the frequency products
  modulo P60 before the inverse transform and rounding.
* Split 30-bit weight sums have magnitude below 2^44. The packed x86
  path uses 15-bit limbs, each bounded by 8,192 × 2 × 32,767. A quinary
  product has 64 signed summands. At 24 columns the data bound is 6,144.
  The packed blinds and partials have different ranges and use i32.
* The prover checks signed i16 conversion at every recursion. Under the
  independent nonzero quinary model and the stated marginal-law hypothesis,
  [stepped_narrowing_bound](../../../lean/Spliff/CompletenessProofs.lean)
  gives a rejection probability at most 2^-72 per layer through 16,384
  live blocks. This covers the measured shapes. The 65,536-block layout
  limit has a weaker tail estimate.
* Rank remains 12. The stepped extraction uses the full signed range and
  the wider squared norm budget. Direct openings keep their own limits.
  The Lean results cover conditional extraction, arithmetic and sampling
  bounds. They do not establish an attack cost or a full reduction from
  serialized receipts to the extraction hypotheses.

## Reproduce the current application runs

Use the [profile driver](../examples/folded_profile.rs) in a release build.
The `layout` command reports widths and the Rice lower bound without proving.

```sh
export CARGO_TARGET_DIR="$(mktemp -d)"
cargo build --release -p spliff-prover --features folded-profile --example folded_profile
bin="$CARGO_TARGET_DIR/release/examples/folded_profile"
for job in 'sha256 65536 b4' 'sha256 65536 pm60' 'keccak 65536 b4' \
           'rv64im 65536 pm60' 'ml-dsa-44 64 pm60'
do
    set -- $job
    dir="$CARGO_TARGET_DIR/$1-$3"
    "$bin" "$@" layout unused
    RAYON_NUM_THREADS=8 SPLIFF_FOLDED_TIMINGS=1 "$bin" "$@" 2 "$dir"
    RAYON_NUM_THREADS=1 "$bin" verify "$dir"
done
```

For the standalone Wasm ABI, run the following against the same fixtures.

```sh
export RUSTFLAGS="-D warnings -C target-feature=+simd128 -C opt-level=2 -C embed-bitcode=yes -C strip=symbols"
cargo rustc --locked --release -p spliff-verify --target wasm32-unknown-unknown \
    --no-default-features --features wasm --lib --crate-type=cdylib
module="$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/spliff_verify.wasm"
for dir in "$CARGO_TARGET_DIR"/*-b4 "$CARGO_TARGET_DIR"/*-pm60
do
    node crates/spliff-verify/tests/wasm.mjs standalone "$module" "$dir"
done
```

The current domains are `folded/hiding/v6`, `folded/hiding/v6/k1024`
and `folded/b4/hiding/v4`. Regenerate older standalone folded receipts.

## Previous B4 v3 and PM60 v5 measurements

All eight fixtures passed `VerifierKey::verify_hiding` and rejected each of 25
single-bit mutations. **None met the 90 KiB limit.** Each receipt is self-contained
given its public statement and verifier key.

| Workload | Family | Proof bytes | Proof KiB | Verify wall ms | Verify CPU ms |
| --- | --- | ---: | ---: | ---: | ---: |
| SHA-256 × 65,536 | B4 | 1,405,056 | 1,372.12 | 933.759 | 116.305 |
| SHA-256 × 65,536 | PM60 | 1,440,809 | 1,407.04 | 161.217 | 124.549 |
| Keccak-f[1600] × 65,536 | B4 | 1,430,690 | 1,397.16 | 719.613 | 157.930 |
| Keccak-f[1600] × 8,192 | PM60 | 1,427,631 | 1,394.17 | 707.313 | 126.604 |
| RV64IM SHA-256, 65,536 cycles | PM60 | 1,396,778 | 1,364.04 | 352.531 | 90.724 |
| ML-DSA-44, 64 signatures | PM60 | 1,498,251 | 1,463.14 | 984.007 | 141.381 |
| Candidate witness, 2 rows | PM60 | 302,866 | 295.77 | 4.333 | 4.389 |
| Candidate witness, 2 rows | B4 | 1,330,612 | 1,299.43 | 619.445 | 41.367 |

Measured on a shared Apple M2 Max with the release build of
[`folded_profile`](../examples/folded_profile.rs). The six application jobs used
ten Rayon threads to prove. The two [candidate-witness tests](../tests/hiding.rs)
used a temporary fixture writer. All runs used ZeroAbortZk except the B4
candidate, which used StatisticalLhlZk. The standalone modes were 3 for PM60
and 5 for B4. The RV64IM relation in this build had four tables.

Each verification process rebuilt its key from the encoded relation, used one
Rayon thread, discarded two calls and reported the median of nine. The wall
column comes from the example. A separate run used the process CPU clock
(`CLOCK_PROCESS_CPUTIME_ID`) around the same call on each saved fixture.
Scheduling delays were substantial. These timings describe this build during
concurrent development. The runs used the CPU and did not exercise GPU kernels.
The proof length includes the entire serialized receipt, excluding the relation
and public statement. Fresh masks and Rice coding can change individual sizes.

### Previous wire layout

The PM60 SHA-256 opening begins at 93,163,576 digit rings in 45,491 blocks.
Its first recursive step produces 34,598,760 digit rings. The B4 SHA-256
opening starts at 12,988,720 and first reduces to 4,353,536. All six application
jobs finish with 21,016 digit rings. The B4 Keccak table has 102,724 wires and
uses eight panels per stack.

Each recursive block contributes 48 image rings and 16 partial rings. With
eight planes, that is 512 digit rings per block before counting the folded
data, masking banks or low digits. A 256- or 64-ring recursive block grows
the witness. The earlier layout used 2,048
and 1,024 rings for recursion. The final 128-ring signed fold entered a single
Whiteout opening directly.

The verifier derives that opening from the images and masked partials already
bound into the transcript. The [wire format](../../spliff-core/src/wire.rs)
charges the following amounts for the last fold.

| Item | Count | Bytes |
| --- | ---: | ---: |
| Rounded images, including the mask | 166 × 20 rings × 256 bytes | 849,920 |
| Masked partials | 165 × 64 E4 values × 30 bytes | 316,800 |
| Total | | 1,166,720 |

The rest of the B4 SHA-256 receipt occupies 238,336 bytes (232.75 KiB).
A smaller terminal alone cannot reach the target. The terminal norm check
does not establish the preceding commitment and evaluation equations.
