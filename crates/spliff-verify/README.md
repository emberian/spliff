# Verifying SPLF60 v2

Build the key from the expected relation and supply the intended statement
independently. The same call verifies direct matrices and standalone folded
proofs, including SHA-256 with 65,536 rows and RV64IM with 65,536 retirements.

```rust,ignore
use spliff_core::{SrelBundle, TerminalProfile};
use spliff_verify::VerifierKey;

let relation = SrelBundle::decode(&relation_bytes).expect("invalid relation");
let vk = VerifierKey::from_srel(relation);
assert!(vk.verify_with_profile(&statement, &receipt, TerminalProfile::ZeroAbortZk));
```

Keep the key across calls. The folded polynomial commitment (PCS) key is
initialized on first use. Call `vk.warm_folded()` to move that setup out of
the first verification. Prefer `verify_with_profile` when the caller
requires a particular [terminal profile](TERMINAL.md). The shorter
`verify(statement, receipt)` accepts ordinary profiles 1 through 4. Three-party
receipts require `verify_co_spliff` or an explicit `CoSpliffZk` profile.

The PM60 fold uses `folded/hiding/v6` or its `/k1024` domain for
wide linked panels. Each table must carry the same computed stage-one
digest. The B4 family uses `folded/b4/hiding/v4`. Regenerate older
folded receipts. Mode byte 1 is reserved and rejected. The total active
row count is capped at 2^30 before deriving folded layouts.

## Reading a receipt

`SpliffProof::columns` is a format tag. Each format uses one PM60 terminal
column. For standalone receipts, the mode byte at offset 73 is one more
than the column tag. The decoder accepts modes 2, 4 and 6 for standalone
receipts and mode 0 for replay.

| `columns` | What the verifier checks |
| --- | --- |
| 1 | Direct matrix, including small [linked relations](LINKS.md) |
| 3 | Standalone folded matrix, link checks and recursive PCS opening |
| 5 | Standalone rank-six B4 fold with recursive PCS opening |
| 0 | Replay opening with an independently supplied binding |

Check `SpliffProof::needs_replay()` when inspecting a decoded receipt.
Standalone proofs can also contain extra commitments. Parsing a receipt
alone establishes nothing about its validity.

The [explicit SPLL60 format](LINKS.md) uses a separate parser and
`links::verify_explicit`. It discloses witness combinations. These protocols
are experimental. Use public fixtures until the privacy of the complete
transcript has been established.

## Which receipts hide the witness

The terminal profile selects the final opening and the leaf blinding
distribution. Each internal tree root uses 51 independent 15-bit blinding
rings before digit expansion. `VerifierKey::masks_transcript` classifies headers
by magic and mode byte. It does not authenticate a receipt or check
which transcript domain produced it.

* Direct receipts are masked, with or without a link protocol. The root is
  blinded, each sumcheck round carries a committed pad, the two final
  evaluations are padded, and the link messages of a linked relation are
  sent under pads committed by the same root.
* Folded receipts (columns 3 and 5) blind each tree root. Committed pads
  mask the Gram and link messages, the linear and digit sumchecks, and
  the partial evaluations used for the last fold. A single terminal
  column holds the folded data, mask bank and low root coefficients.
* Replay receipts carry a hash of unblinded witness images.

`spliff_prover::try_prove_hiding` can select any of the standalone routes.
Use `VerifierKey::verify_hiding` to check the entire receipt and the
caller's profile. Older folded receipts share the header tags and fail
verification in the new transcript domains.

## Statement and matrix

The first statement bits are public wires in table, row, wire order, low bit
first, without row padding. The optional `SPLIFF-APP\x01` trailer starts at
the next byte. Its relation name and ordered active row counts must match.
A relation with several tables, links, a ROM or a memory requires a trailer.
A linked split statement with exactly 512 public bits may instead use
`SPLIFF-PREFIX\x01` and a 64-byte payload. Without a trailer a table with
public wires has exactly one row, so a statement fixes its row counts. Unused
public bits must be zero, except that a single raw bit in such a one-row
statement may share its byte with context. A single unlinked table without
public wires also accepts an opaque statement, which does not bind the
count: read it from `VerifierKey::verify_and_counts` (Wasm
`verify_receipt_counts`). The whole statement enters the transcript.
Applications supply the meaning of the payload.

Each direct table summary has one panel, a packing factor of one and a
zero stage-one digest. The direct witness has exactly `sum(active_rows * num_wires)` coordinates.
Each row includes the constant wires and public ties. The verifier checks
bitness, one-hot constraints and the sparse equations. SREL tag 0 encodes a
linear equation, tag 1 a product, tag 2 an affine bit, tag 3 a weighted
linear equation and tag 4 a product of two linear forms. Use `SparseRow::coefficients()` for the signed coefficients
and logical wire numbers. The forward schedule generates assignments.

Direct compilation accepts up to 13,312 coordinates. The ordinary prover
routes more than 8,192 coordinates to a standalone fold. Direct and replay
receipts must be smaller
than 42,000 bytes for one table or 52,000 bytes for multiple tables.
`spliff_prover::try_prove_relation` can route a larger job to the standalone
folded protocol. Those receipts have their own dimensions and can exceed
the direct byte limits.

For a standalone fold the verifier reconstructs the panel layout, checks
the committed projections, Gram and link equations, and reduces the PCS
opening to a single column containing the leaf and its low root digits.
Verification needs no witness stream or backend replay. See [the link
guide](LINKS.md) for row claims and [the terminal guide](TERMINAL.md)
for the final opening.

The B4 schedule accepts up to 131,072 wires and 65,536 rows. Each stack
contains at most 32 panels and at most 1,048,576 coefficients including
polynomial padding. The radix-four PCS accepts up to 65,536 blocks of
8,192 digit rings including pads. Recursive widths step down through
4,096, 2,048 and 1,024 as the input shrinks. The 512-ring stage-one
key and the 2,048-ring tree key remain prefixes of the wide matrix.
The prover rejects any recursive fold coefficient outside signed i16.
Layout capacity alone does not guarantee successful narrowing.

At the 24,576 radix-four ring cutoff the [LogUp leaf](src/pcs/layers/logup.rs)
encodes each logical coefficient as a balanced 12-bit digit and a signed
3-bit or 4-bit high digit. The two histograms and the masks are private
parts of the committed vector. A masked fraction tree checks the two
lookups. A linear sumcheck batches the resulting evaluation with the
parent claim and the equations on the masks.

The largest vector has 6,495 rings in 13 columns of up to 512 rings.
One column uses one rounded image and no partial evaluations. With
multiple columns, each sends one image and 64 masked partials. A
separate image binds the linear masks. The verifier derives one
Whiteout opening from these messages. The layout changes the folded
wire lengths and transcript. Regenerate pre-LogUp folded receipts.

## Explicit replay bindings

A tag-0 replay receipt opens a contracted column for a specific execution.
The application must generate its own reference from independent inputs.
A plain key rejects such a receipt. A key with a binding accepts only the
matching replay format. Never take the reference from the prover.

```rust,ignore
let reference = spliff_prover::replay_relation(
    &trusted_engine, &vk, &statement, &independent_streams, privacy,
)?;
assert!(vk.with_fold_binding(reference).verify(&statement, &receipt));
```

## Measurements and tests

The [paired transfer trials](../../benchmarks/e2e/verifier_profiles_v03.csv)
cover all four ordinary direct profiles on three CPUs. Each runtime checks
the same serialized SPL transfer receipt 200 times after 20 warm-ups.
The [application runs](../../benchmarks/e2e/workloads_e2e.csv) report
both first-use and prepared-key timings on larger relations.

Run the standalone checks from the workspace root. The last two commands
include the full RV64IM and SHA-256 batches. The opt-in `hash64k` test
also enforces the outstanding 300,000-byte target. The [earlier layout
measurements](../spliff-prover/benchmarks/pcs-layout.md) predate the LogUp leaf.

```sh
cargo test --release -p spliff-prover --test standalone --test folded_standalone
cargo test --release -p spliff-prover --test fusion rv64im_standalone -- --nocapture
cargo test --release -p spliff-prover --test hash64k -- --ignored --nocapture
```

## Wasm ABI

The library builds use `no_std` and `alloc`. Both export `alloc_buf(len)`,
`init_vk(ptr, len)` and `verify_receipt(statement_ptr, statement_len,
proof_ptr, proof_len)`. Pass pointers into the current buffer and reload
views after calls that may grow memory. Failed initialization clears the key.
The input buffer accepts up to 128 MiB. After initializing the key,
reuse the buffer for the statement and receipt.

* The `wasm` feature takes canonical `.srel` bytes and uses ordinary
  `vk.verify` for standalone receipts.
* The `wasm-folded` feature is the legacy replay adapter. It takes the output
  of `FoldBinding::to_bytes` from a trusted replay.

Run `node scripts/bench_wasm_verify.mjs --check-folded-size` with Binaryen's
`wasm-opt` installed to check the replay adapter's exports, zero imports and
size below 48 KiB. The standalone single-table example includes the relation
decoder and standalone PCS checks. `make wasm` benchmarks that larger module
and reports its size separately.

Use `node crates/spliff-verify/tests/wasm.mjs standalone MODULE.wasm FIXTURE_DIR`
to verify a [folded_profile](../spliff-prover/examples/folded_profile.rs)
fixture with the `wasm` library. This checks the statement, intact proof and
25 single-bit changes on the same key.

With the `wasm32-unknown-unknown` target and Node installed, run the ABI
tests. They check zero host imports, buffer alignment, oversized requests,
valid receipts, modified proofs and statements, and invalid key initialization.

```sh
SPLIFF_DIRECT_FIXTURE="$PWD/target" cargo test --release -p spliff-prover --test roundtrip -- cpu_roundtrip full_width_split_opening
cargo build --release -p spliff-verify --no-default-features --example wasm_verify --target wasm32-unknown-unknown
node crates/spliff-verify/tests/wasm.mjs single target/wasm32-unknown-unknown/release/examples/wasm_verify.wasm target
for mode in direct folded; do
    feature=wasm
    if [ "$mode" = folded ]; then feature=wasm-folded; fi
    RUSTFLAGS="-C target-feature=+simd128" cargo rustc --release -p spliff-verify \
        --lib --no-default-features --features "$feature" \
        --target wasm32-unknown-unknown --crate-type cdylib
    node crates/spliff-verify/tests/wasm.mjs "$mode" \
        target/wasm32-unknown-unknown/release/spliff_verify.wasm target
done
```
