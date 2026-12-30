# Hash chain of product receipts

```sh
cargo build --locked --release -p spliff-cli --bin spliff
target/release/spliff recursion chain --steps 3 --tip history.bin
target/release/spliff recursion chain --steps 3 --replay history.bin
```

[The chain](../../crates/spliff-apps/src/recursion/split/chain.rs) extends
a pair of BLAKE3 digest chains and a 32-byte application state by one
step at a time. One extension consists of two folded proofs. Together
they verify one direct one-column product receipt in the circuit, the
same way the [split verifier](#private-split-of-the-product-verifier)
does for a batch, and the step proof also computes
`state_after = BLAKE3(state_before || input)` for a private 32-byte
input.

## What is public

A head is three 32-byte values: the step chain, the matrix chain and the
state. The genesis head is all zero. The statement of each proof is
exactly the public row of its relation, with no trailer.

| Proof | Statement bytes |
| --- | --- |
| step | child key digest, step chain before, step chain after, state before, state after |
| matrix | child key digest, matrix chain before, matrix chain after |

An extension carries the two proofs, the link digest that joins them and
the state after. The verifier holds the head before and the child's
statement tag and derives the rest:

```text
step_after   = BLAKE3(BLAKE3(step_before || BLAKE3(tag)) || link)
matrix_after = BLAKE3(matrix_before || link)
```

The child key digest is pinned by 256 rows of the public table. The
chain values before are copied to the first chaining input of the
circuit, where a batch pins zero. The chain values after are copied from
the last hash of the circuit. The two states are copied from the input
block and the output of one BLAKE3 compression in the step circuit. The
position in the chain is not a public value. Both chains start at zero
and every link hashes its predecessor, so the chain value already fixes
the length.

## What a verifier learns

**From one extension**, with `verify_extension(previous, tag, extension)`:
if `previous` is the head of a chain, then the returned head is the head
of that chain extended by one valid product receipt with this tag and by
one state transition with an input the prover knows. It learns nothing
about how `previous` came to be. This costs two proof verifications, at
any position.

**From a history**, with `verify_history(tags, extensions)`: the returned
head follows from the genesis head through these tags in this order. The
verifier checks every extension, two proof verifications each. The work
is linear in the length of the history and there is no shorter check.

An extension proof does not verify the proofs of the extension before it.
The outer proofs are folded proofs and no circuit here verifies that
format. This is not incrementally verifiable computation, and no single
receipt stands for a whole history. The prover's work per extension is
constant: it proves one child and never proves an earlier one again.

The earlier version of this chain proved all `n` children again at depth
`n` and published the digest of a norm-reset fold that no verifier
checked. Both are gone. The matrix check `[A I](z, e) = u` runs in the
matrix circuit for every child, as it does for a batch.

## Measurements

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

* `state_transition_is_blake3_of_state_and_input` compares the wires of
  the compression table with the `blake3` crate.
* `every_public_field_is_tied_to_the_statement` presents, for each field
  of both statements, a receipt whose statement digest matches a claim
  that differs from the witness in one public bit. The verifier rejects
  each through the public tie of that wire.
* `public_values_are_copied_from_the_circuit` gives the public row and
  the statement a value that the circuit does not hold, including a next
  state for another input. The relation's interpreter finds exactly the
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
