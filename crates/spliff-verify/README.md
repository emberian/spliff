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
`verify(statement, receipt)` accepts every supported profile.

The v0.3.0 PM60 fold uses only `folded/v3` or its `/k1024` domain for
wide linked panels. Each table must carry the same computed stage-one
digest. The standalone B4 family uses its own domain. Regenerate older
folded receipts. Mode byte 1 is reserved and rejected. The total active
row count is capped at 2^30 before deriving folded layouts.

## Reading a receipt

`SpliffProof::columns` is a format tag. **Tags 1 through 6 are standalone**
and return `false` from `needs_replay()`. The tag describes how the verifier
reaches the terminal opening.

| `columns` | What the verifier checks | Terminal columns |
| --- | --- | ---: |
| 1 | Direct matrix, including small [linked relations](LINKS.md) | 1 |
| 2 | Direct matrix with two independently masked commitments and a ring fold | 2 |
| 3 | Standalone folded matrix, link checks and recursive PCS opening | 1 |
| 4 | Same folded protocol with a two-column terminal opening | 2 |
| 5, 6 | Standalone B4 fold with recursive PCS opening | 1, 2 |
| 0 | Legacy direct opening or a replay-bound opening when `cascade_commitments` is nonempty | 1 |

Check `SpliffProof::needs_replay()` when inspecting a decoded receipt.
Standalone proofs can also contain extra commitments. Parsing a receipt
alone establishes nothing about its validity.

The [explicit SPLL60 format](LINKS.md) uses a separate parser and
`links::verify_explicit`. It discloses witness combinations. These protocols
are experimental. Use public fixtures until the privacy of the complete
transcript has been established.

## Statement and matrix

The first statement bits are public wires in table, row, wire order, low bit
first, without row padding. The optional `SPLIFF-APP\x01` trailer starts at
the next byte. Its relation name and ordered active row counts must match.
The whole statement enters the transcript. Applications supply the meaning
of the payload and check their intended counts when the trailer is absent.

The direct witness has exactly `sum(active_rows * num_wires)` coordinates.
Each row includes the constant wires and public ties. The verifier checks
bitness, one-hot constraints and the sparse equations. SREL tag 0 encodes a
linear equation, tag 1 a product, tag 2 an affine bit and tag 3 a weighted
linear equation. Use `SparseRow::coefficients()` for the signed coefficients
and logical wire numbers. The forward schedule generates assignments.

Direct compilation accepts up to 8,192 coordinates for one table and
13,312 across multiple tables. Direct and replay receipts must be smaller
than 42,000 bytes for one table or 52,000 bytes for multiple tables.
`spliff_prover::try_prove_relation` can route a larger job to the standalone
folded protocol. Those receipts have their own dimensions and can exceed
the direct byte limits.

For a standalone fold the verifier reconstructs the panel layout, checks
the committed projections, Gram and link equations, and reduces the PCS
opening to a short leaf. The prover selects tag 4 when the leaf plus the
low root digits exceeds 128 rings. No witness stream or backend replay is
needed. See [the link guide](LINKS.md) for the different treatments of
row claims and [the terminal guide](TERMINAL.md) for the final ring fold.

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

For scale, the small prepared-key verification reference is about **172 µs
native** and **0.81 ms Wasm**. Times depend on the profile, hardware and
runtime. The [paired trials](../../benchmarks/e2e/verifier_profiles.csv)
record 200 warm checks of the same 44-row CompactZk AND receipt on M2 Max,
with medians of 169.5 µs native and 0.697 ms in Node. Large folded workloads
also pay for their relation, links and PCS checks.

Run the standalone checks from the workspace root. The last two commands
include the full RV64IM and SHA-256 batches.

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
