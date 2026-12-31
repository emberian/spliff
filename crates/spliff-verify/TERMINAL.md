# SPLF60 v2 terminal profiles

Each receipt opens one PM60 column. Direct matrices (`columns = 1`),
standalone PM60 folds (`3`) and standalone B4 folds (`5`) use the same
opening code. The pair API commits both input rows in one column.
Only the [legacy replay format](README.md#explicit-replay-bindings) needs
an independent `FoldBinding`. SPLL60 has no terminal profile.

```rust,ignore
use spliff_core::TerminalProfile;
use spliff_prover::try_prove_relation_with_profile;
use spliff_verify::VerifierKey;

let profile = TerminalProfile::ZeroAbortZk;
let bytes = try_prove_relation_with_profile(
    &engine, &relation, &statement, &streams, privacy, profile,
)?;
let vk = VerifierKey::from_srel(relation);
assert!(vk.verify_with_profile(&statement, &bytes, profile));
```

## Parameters

`ZeroAbortZk` is the default. Ordinary `verify` accepts tags 1 through 4.
Use `verify_with_profile` to pin the tag. The two statistical
tags share parameters and remain distinct in the wire format and transcript.

| Profile | Tag | Rank | Secret rings | Bank rings at `r` rounds | Rice k | Lift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CompactZk | 1 | 22 | 24 | 12 + (r + 1) + 24 | 24 | 32 B |
| ZeroAbortZk | 2 | 24 | 26 | 12 + (r + 1) + 26 | 25 | 32 B |
| StatisticalLhlZk | 3 | 26 | 78 | 78 + (r + 1) | 26 | 32 B |
| StatisticalLhlZk72 | 4 | 26 | 78 | 78 + (r + 1) | 26 | 32 B |

The bank column is [`bank_width(profile, r, false)`](src/sumcheck.rs) for
`r > 0`. At `r = 0` the `r + 1` pad rings are absent: 36, 38, 78 and 78.
The rank-sized error block follows the bank and is not counted in it.

The 72 suffix identifies a legacy wire tag. Both statistical tags use
78 secret rings. The [codec](../spliff-core/src/codec.rs) uses the listed
Rice k for direct and replay receipts. Both folded tags 3 and 5 use
k = 26 for all four profiles. Regenerate receipts made with
the old key dimensions. The decoder rejects column tags 2, 4 and 6.
The v2 magic is `SPLF60\x02\x00`. The decoder rejects v1 receipts.

### Standalone folded response

The multi-column LogUp leaf folds into 512 data rings, 24 partial-mask
rings, 64 packed blind rings, 10 linear-mask rings and 12 low remainders.
A single image uses the live vector length plus 64 blind rings, its
linear masks and 12 low remainders. It omits the partial-mask bank.
The rank-sized error block contributes to the checked norm and is
reconstructed from the hint. Every other ring contributes 64 Rice codes
of at least 27 bits each. These lower bounds for the multi-column case
omit the lift, hints and variable unary tails.

| Profile | Encoded rings | Coordinates including error | Minimum Rice bytes |
| --- | ---: | ---: | ---: |
| CompactZk | 658 | 43,520 | 142,128 |
| ZeroAbortZk | 660 | 43,776 | 142,560 |
| Both statistical tags | 700 | 46,464 | 151,200 |

The sampler checks the entire secret including the bank and error
block. Reducing the number of data rings leaves their distribution
unchanged. The folded prover can reject an opening that exceeds the
admission budget.

### Three-party tag

`CoSpliffZk` (tag 5) is produced only by the three-party prover in
`spliff-apps` and accepted only by `verify_co_spliff` or
`verify_with_profile(.., CoSpliffZk)`. Ordinary `verify`, `from_tag` and
`SpliffProof::from_bytes` reject it, and the single prover refuses to
commit under it. It has rank 26, 109 free secret rings after the 12 mask
rings and `r + 1` pad rings, Rice k = 30, a 32-byte lift with operator
bound 24, and its own byte limit of 112,000. Its response is not drawn by
the mod-4 kernel below: each party rejects locally on its own short
contribution and the witness bits use a box mask with a shared acceptance
bit. See [`co_spliff`](../spliff-apps/src/co_spliff.rs) for what that
protocol does and does not hide.

### Blind bank and Libra

Each tie has a mask, and each coefficient of a mask is four radix-2¹⁵
limbs held in four consecutive rings: 3 ties, 12 mask rings
(`MASK_RINGS`). A direct sumcheck of `r > 0` rounds reads `2r + 2` Libra
pads, each eight coefficients of four limbs: `r + 1` pad rings
(`pad_rings`). Folded PCS leaves and replay openings use `r = 0` and have
no pad rings. The direct sumcheck uses two zero-Boolean-sum basis
polynomials per round and two dummy rows for the final multiplicands.
The verifier transposes their evaluation into the same committed opening.

Mask and pad rings are the only bank rings that enter a published linear
relation: a tie ring is a mask plus a linear function of the witness, and
a sumcheck message is a pad combination plus a function of the witness.
The prover draws each four-limb group so that its sum is exactly uniform
modulo `P60 = 2^60 - 399`: 60 random bits, rejected when at least `P60`,
split into four 15-bit digits. Four independent 15-bit digits would leave
399 residues with double mass, a bias of `2^-51.36` per published value.
The constant coefficient of each mask ring is zero, since the verifier
checks the constant coefficient of each tie.

**CompactZk and ZeroAbortZk.** The bank is the 12 mask rings, then the pad
rings, then `secret_rings()` rings with a discrete Gaussian of width
`2^16`. The mask and pad digits are centered (`digit - 16384`). The
Gaussian rings and the error block (also width `2^16`) enter no published
relation. Given a candidate witness, the mask and pad digits are
determined by the receipt, so the root hides the witness exactly when
`A s + e` does for the Gaussian `s` and `e`: a Module-LWE instance over
`q = P60` with `64 * secret_rings()` secret and `64 * rank` error
coordinates. The primal uSVP core-SVP heuristic (GSA, `0.292 b` classical
and `0.265 b` quantum) gives the following. No theorem here covers these
numbers, and the rounding of the root is not credited.

| Profile | Secret coordinates | Samples | BKZ block | Classical | Quantum |
| --- | ---: | ---: | ---: | ---: | ---: |
| CompactZk | 1,536 | 1,408 | 573 | 2^167 | 2^152 |
| ZeroAbortZk | 1,664 | 1,536 | 626 | 2^183 | 2^166 |

Earlier builds took the first 12 Gaussian rings as mask rings and the
next ones as pads, which left 12 or 14 rings outside every
published relation (block size 161 or 205 by the same estimate, if the
exposed digits are counted as known).

**Statistical tags.** The salt bank has 78 rings of centered 18-bit
coordinates from the OS, and the masks are its first 12 rings. The low 15
bits of each limb carry the uniform residue and the three high bits stay
independent, so each mask or pad sum is exactly uniform and each limb
keeps three bits that no published value determines. The salt budget
counts the 3 tie rings as leakage against the salt entropy and requires
the remainder to cover the 26-ring root for each of the 255 nonempty
slot supports. Pad rings are added on top: a pad ring holds 1,152 bits
and publishes 960. A 14-round statistical opening uses 93 bank rings.

### Three ties

The verifier checks three independently sampled linear projections
(`TIES = 3`). Each has a mask with zero constant coefficient. Both rows
of a pair enter the same root before the verifier draws the matrix challenges.

### Terminal encoding

The transcript binds the key, statement, profile, column tag, table
summaries and roots. Terminal roots use 42-bit bin indices, dropping
18 low bits in coefficient order. The separate PCS roots in the folded
format use 32-bit indices for trees and 52-bit indices for the last
column fold. Each row sends 64 low words followed by the 64 high parts
packed consecutively, low bit first, into 40 more 32-bit words. The
12 rows of each image occupy 1,248 words. Concatenate the data images
and the mask image, then pad the batch with zero words to a multiple of
64. The verifier rejects nonzero padding and the former per-image layout.
The largest legal leaf index is
`(P60 - 1) >> 8`. Ordinary field elements use canonical 60-bit packing.

Every profile uses the same **32-byte lift**. The nonce digest supplies
64 two-bit residues. Each signed four-bit nibble supplies the high part
of one coefficient, with the low nibble first in each byte. The decoder
reconstructs `c[j] = residue[j] + 4 * nibble[j]` and rejects −32. Thus
`|c[j]| <= 31` for all profiles. The verifier also checks the operator
bound of 80 for CompactZk, 24 for CoSpliffZk and 160 for tags 2 through 4.

The lift is followed by carry hints and the Rice-coded data and secret
responses. The verifier reconstructs the rounded nonce from the response,
expanded root and hints. Each coefficient has an adjacent-bin flag, and
a sorted exception list encodes other carries. The centered rounding
residual counts toward the squared norm bound `2 N 2^(2k)`. All three
exact tie images enter the nonce.

### Response sampler

The response is drawn by the Whiteout mod-4 kernel (ePrint 2026/3534,
Def. 2.5) in every profile. The start is a lift in `4Z^64` of width 4
(CompactZk) or 6 and a discrete Gaussian response of width `2^k`. The
nonce digest gives 64 residues, and each of 64 steps moves one lift
coefficient to its residue class along the line through the secret. A
step first accepts with probability `N_r / (M N_0)`, the ratio of the two
class masses of its line, and with the independent probability
`theta(0) / (M' theta(r))`. For exact arithmetic a step then accepts with
probability `1 / (M M')` for every secret and every label, and the
accepted lift and response have the law the simulator samples without
the secret. An abort restarts with a fresh mask, nonce and label.

| Profile | Lift width | Admitted secret | `M - 1` | `M' - 1` | Abort per attempt |
| --- | ---: | ---: | ---: | ---: | ---: |
| CompactZk | 4 | `‖x‖ <= 25σ/109` | 2.07e-4 | 1.07e-8 | 1.3e-2 |
| others | 6 | `‖x‖ <= σ/4` | 4.77e-6 | 2^-61 | 3.1e-4 |

Earlier builds of tags 2 to 4 skipped the acceptance step. Their accepted
law then differed from the simulator's by about half the first Poisson
harmonic of the line at each step, `2^-42` to `2^-50` at the old admission
`5σ/42`. The prover redraws the bank at commitment time until its norm
leaves room for a matrix of bits, so the admission test never depends on
the witness for direct receipts. Callers with other witness-independent
data (link pads) pass its squared norm to `commit_reserved`.

Arithmetic is fixed point with fixed work per draw. A response coordinate
of the start is within `2^-110` of the discrete Gaussian (Q127 weights, a
128-bit threshold). The lift uses 128-bit tail thresholds. The acceptance
and move thresholds of a step are Q100 values with error below `2^-88`.
For at most `2^17` response coordinates the total over an attempt is below
`2^-80`. The unit tests enumerate one step exactly on a one-coefficient
analogue at the largest admitted secret and bound its L1 error by `2^-75`;
the same enumeration without the acceptance step differs by more than
`2^-30`. No Lean theorem covers the fixed-point arithmetic.

## Limits and tests

These profiles are experimental. The statistical profiles draw their
centered 18-bit salt from the OS. The response sampler uses a separately
seeded BLAKE3 stream. CompactZk permits up to 128 attempts and the other
profiles eight. Proving can return `ProveError::Response`. The response
sampler has no secret-dependent branch or table index, but nothing here
establishes constant-time execution of the compiled code, and the
commitment and sumcheck arithmetic are not covered at all.

The profile test uses 44 five-wire AND rows and a separate 19-table
replay fixture. To measure warmed native medians for the full direct
verifier and the terminal separately, run the following command.

```sh
SPLIFF_MEASURE_VERIFY=1 cargo test --release -p spliff-prover --test terminal_profiles -- --nocapture --test-threads=1
```
