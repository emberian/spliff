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

`ZeroAbortZk` is the default. Ordinary `verify` accepts every supported
profile. Use `verify_with_profile` to pin the tag. The two statistical
tags share parameters and remain distinct in the wire format and transcript.

| Profile | Tag | Rank | Base secret rings | Rice k | Lift |
| --- | ---: | ---: | ---: | ---: | ---: |
| CompactZk | 1 | 22 | 24 | 24 | 32 B |
| ZeroAbortZk | 2 | 24 | 26 | 25 | 32 B |
| StatisticalLhlZk | 3 | 26 | 78 | 26 | 32 B |
| StatisticalLhlZk72 | 4 | 26 | 78 | 26 | 32 B |

The 72 suffix identifies a legacy wire tag. Both statistical tags use
78 secret rings. The [codec](../spliff-core/src/codec.rs) uses the listed
Rice k for direct and replay receipts. Both folded tags 3 and 5 use
k = 26 for all four profiles. Regenerate receipts made with
the old key dimensions. The decoder rejects column tags 2, 4 and 6.
The v2 magic is `SPLF60\x02\x00`. The decoder rejects v1 receipts.

### Blind bank and Libra

The base counts above exclude the rank-sized error block and the additional
Libra capacity. [`bank_width`](src/sumcheck.rs) adds dedicated capacity for
a direct sumcheck with `r > 0` rounds.

The column gets `r + 1` extra rings. Folded PCS leaves and replay openings
use `r = 0` and add no direct sumcheck pads. A 14-round statistical opening
therefore uses 93 secret and pad rings. The mask positions
are already included in the base bank. Four radix-2¹⁵ limbs encode each
mask coefficient. The direct sumcheck uses two zero-Boolean-sum basis
polynomials per round and two dummy rows for the final multiplicands.
The verifier transposes their evaluation into the same committed opening.

### Three ties

The verifier checks three independently sampled linear projections
(`TIES = 3`). Each has a mask with zero constant coefficient. Both rows
of a pair enter the same root before the verifier draws the matrix challenges.

### Terminal encoding

The transcript binds the key, statement, profile, column tag, table
summaries and roots. Terminal roots use 42-bit bin indices, dropping
18 low bits in coefficient order. The separate PCS roots in the folded
format use 32-bit indices. Ordinary field elements use canonical 60-bit
packing.

Every profile uses the same **32-byte lift**. The nonce digest supplies
64 two-bit residues. Each signed four-bit nibble supplies the high part
of one coefficient, with the low nibble first in each byte. The decoder
reconstructs `c[j] = residue[j] + 4 * nibble[j]` and rejects −32. Thus
`|c[j]| <= 31` for all profiles. The verifier also checks the operator
bound, 80 for CompactZk and 160 for the other profiles.

The lift is followed by carry hints and the Rice-coded data and secret
responses. The verifier reconstructs the rounded nonce from the response,
expanded root and hints. Each coefficient has an adjacent-bin flag, and
a sorted exception list encodes other carries. The centered rounding
residual counts toward the squared norm bound `2 N 2^(2k)`. All three
exact tie images enter the nonce.

## Limits and tests

These profiles are experimental. The statistical profiles draw their
centered 18-bit salt from the OS. The response sampler uses a separately
seeded BLAKE3 stream and finite Q63 weights. CompactZk uses floating-point
acceptance tests and permits up to 128 attempts. The normalized profiles
permit up to eight attempts. Proving can return `ProveError::Response`.
The parameter counts alone establish neither statistical hiding of the
complete transcript nor constant-time execution.

The profile test uses 44 five-wire AND rows and a separate 19-table
replay fixture. To measure warmed native medians for the full direct
verifier and the terminal separately, run the following command.

```sh
SPLIFF_MEASURE_VERIFY=1 cargo test --release -p spliff-prover --test terminal_profiles -- --nocapture --test-threads=1
```
