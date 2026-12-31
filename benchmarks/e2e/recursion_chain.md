# Hash chain of product receipts

```sh
cargo build --locked --release -p spliff-cli --bin spliff
target/release/spliff recursion chain --steps 3 --tip history.bin
target/release/spliff recursion chain --steps 3 --replay history.bin --expect-tags 1,3,5
```

[The chain](../../crates/spliff-apps/src/recursion/split/chain.rs) extends
a pair of BLAKE3 digest chains and a 32-byte state. The CLI demonstrates
one-byte product statements. The library accepts arbitrary statement
bytes for a fixed direct circuit. One extension carries two folded proofs,
their common link and the resulting state.

## Public values

The verifier starts at depth zero with all three digests zero. At depth
`d` it computes the following values from the authenticated head, the
expected statement and the link.

```text
msg          = BLAKE3(statement)
step_after   = BLAKE3(BLAKE3(step_before || msg) || link)
matrix_after = BLAKE3(matrix_before || link)
state_after  = BLAKE3(state_before || msg)
heights      = LE64(d) || LE64(d + 1) || zero[16]
```

| Proof | Public row, in order |
| --- | --- |
| Step, 192 bytes | child key digest, step before, step after, state before, state after, heights |
| Matrix, 128 bytes | child key digest, matrix before, matrix after, heights |

The complete statement appends a `SPLIFF-APP` trailer to each row.
The verifier derives each table count from its last-row pin in the key.
The chain values are copied to and from the hash stages. Both circuits
check the non-wrapping increment. At depth zero the depth rows force all
previous digest bits to zero. The same statement digest feeds the child
transcript, step chain and state update. The verifier checks the supplied
state and both proofs before advancing its cursor. The cursor also records
the step key identity.

## What a verifier learns

`verify_extension` checks one product extension against an authenticated
head. For a general circuit use `verify_statement`. Establishing the
history from genesis takes two folded proof verifications per extension.
The outer folded proofs are verified by the relying party. They remain
outside the direct child circuit.

The version 2 history format rejects version 1 histories. Use `--steps`
to fix a length, `--expect-tags` to pin the ordered product statements or
`--expect-head` to pin a trusted step digest in hexadecimal. Without an
expected sequence or digest, replay checks the history supplied by the file.

## Measurements before the depth and state changes

One run of 16 consecutive extensions under CompactZk with 16 Rayon
workers on a shared 48-vCPU AMD EPYC Milan Linux VM (one-minute load
above 20 during the run). Proving includes the native check of the
child, witness construction and both proofs. Verification is
`verify_extension` with prepared keys and includes both proofs. These
are single observations.

| Extension | Step wires | Matrix wires | Prove ms | Proof bytes (step + matrix) | Native verify ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4,146,684 | 20,900,002 | 2,150.8 | 315,964 + 341,129 | 217.5 |
| 2 | 4,146,684 | 20,900,002 | 2,090.7 | 315,972 + 341,129 | 268.3 |
| 3 | 4,146,684 | 20,900,002 | 1,842.4 | 315,940 + 341,159 | 160.4 |
| 16 | 4,146,684 | 20,900,002 | 2,464.7 | 315,878 + 341,084 | 257.2 |

Over all 16 positions proving took between 1,659.8 and 2,630.4 ms, the
two proofs together between 656,948 and 657,146 bytes, and verification
between 153.4 and 268.3 ms. The active wires are the same at every
position because every extension uses the same two relations.
`verify_history` over the 16 extensions took 3,316.2 ms.

An extension has 17,242 more active wires than a batch of one child
(25,029,444): one more row of the 16,218-wire compression table for the
state transition and 1,024 more public wires over the two proofs.

```sh
cargo test --locked --release -p spliff-apps --lib \
  recursion::split::chain::tests::chain_of_sixteen -- --ignored --nocapture
```

## Tests

```sh
cargo test --locked --release -p spliff-apps --lib recursion::split::chain::tests
```

* `state_transition_uses_statement_digest` compares the wires of
  the compression table with the `blake3` crate.
* `depth_rows_check_genesis_increment_and_overflow` evaluates the generated
  rows with malformed genesis digests, increments and padding.
* `every_public_field_is_tied_to_the_statement` presents, for each field
  of both statements, a receipt whose statement digest matches a claim
  that differs from the witness in one public bit. The verifier rejects
  each through the public tie of that wire.
* `public_values_are_copied_from_the_circuit` gives the public row and
  the statement a value that the circuit does not hold, including a next
  state for another statement digest. The relation's interpreter finds exactly the
  copy of that field broken and the prover refuses in its link sumcheck.
  No such receipt reaches the verifier in this test.
* `chain_of_three` checks each extension and the history, then other
  heads, tags, orders, omissions and extensions of a second chain.

## Private split of the product verifier

```sh
cargo test --release -p spliff-apps --lib split_private_link -- --nocapture
RAYON_NUM_THREADS=3 cargo test --release -p spliff-apps --lib \
  recursion::split::tests::split_standalone -- --ignored --exact --nocapture
```

[The split verifier](../../crates/spliff-apps/src/recursion/split.rs)
accepts direct product proofs as private children. The step checks the
Slot8 sumcheck and projection between two private BLAKE3 transcript
states. The matrix checks the rest of the transcript, the challenge
operator, norm, ties, and both `u = 2^drop high + cT` and `A z1 + e = u`.
The same matrix witness supplies both uses of `u`. The link binds the
statement digest, both transcript states, projected rows and a digest of
the signed opening. The verifier derives both keys from the profile,
count and fixed child relation. It requires both proofs in order.

The 16-point check evaluates the degree-seven factors, multiplies at
16 points and fuses interpolation with reduction by `X^8 - twist`.
A direct comparison with evaluations of the reduced product would
omit the wrap term. The number of scalar multiplications falls from
64 to 16. This ratio does not describe the complete circuit.

The native witness builder reconstructs the high part from `A z1 - cT`
and the carry hint. A hint identifies a correction to a bin and cannot
supply the bin by itself. See the [product recursion measurements](recursion_v03.md)
for the batch circuits, keys, proof sizes and CPU and Wasm timings.
The one-column child verifier does not accept either folded outer proof.
Verifying an outer proof in a circuit would require a verifier circuit
for the folded format, which does not exist here.
