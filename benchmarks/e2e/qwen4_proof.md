# Qwen4 greedy generation receipts

A successful verification binds the greedy continuation of a prompt to the
[integer Qwen4 model](qwen4_full_reference.md). The reader uses only the
expected statement, the receipt, its embedded catalog and authenticated
pages of the original GGUF shards. It can run in a separate process from
the prover. The [native and Wasm entry points](../../crates/spliff-apps/examples/qwen4_proof.rs)
share the same Rust checker.

The [one-token comparison](qwen4_quotients.md) measures the current
signed quotient layout against the earlier circuit on the same input.
The two-token packet below uses the earlier layout and its matching readers.

## What is public

The statement is a 32-byte model root followed by two arrays of little-endian
u32 token IDs, each prefixed by its u32 count. Both arrays must be nonempty.
The example has 52 bytes for prompt `[9419, 1814]` and generated `[0]`.
The encoding admits at most 245 IDs in total. Check the expected root and
both token arrays when using an example packet from someone else.

There are no public row wires. The receipt carries masked SPLF60 proofs,
randomized layer commitments and **the ordered top-eight expert addresses**
for each decoder position. These addresses let the verifier read only the
active expert pages and reveal the route. The verifier checks every choice
against the private scores, including ties. The receipt omits the scores,
hidden vectors, expert products, attention weights and logits. A verifier
with the public model and token strings can independently compute them.
A masked transcript alone gives no concrete security estimate for this
experimental composition.

## What is proved

The prover runs the same [causal graph](../../crates/spliff-apps/src/qwen4_full/graph.rs)
as the Q20 reference, with scalar operations lowered to
[arithmetic constraints](../../crates/spliff-apps/src/qwen4_full/circuit.rs).
The main path uses 882 tensors. All 912 are authenticated under the
catalog root, including 30 tensors for the separate NextN proposal.
The receipt covers main-model greedy generation. Floating-point parity,
draft generation and stochastic sampling are separate claims.

* The initial token rows and PLE n-gram rows come from authenticated GGUF
  pages. The reader derives all addresses from the prompt and preceding
  generated IDs. It checks the PLE projections, gates and causal convolution.
* Each layer checks both hyper-connection mixers and residuals, attention,
  router, eight gated experts, shared expert, gates, weights and sum.
  For each static matrix the reader draws a fresh row vector R after the
  first commitment. Each use has its own column challenge α. Transposing
  `R(Y α) − (R W)(X α)` onto the committed fields ties both sides to the
  same opening. The host cannot supply a projected verification key.
* Signed products use biased unsigned operands and linear corrections.
  Inverse RMS uses bounded base-2²² limbs and carries to check both sides
  of `s² D ≤ n 2⁹⁶ < (s+1)² D`. Output rounding uses a half-unit offset
  and a one-bit sign correction. Each LUT reads a base and slope using
  one 1,024-way indicator with linear address and value equations. Q20
  interpolation and gating use product links.
* Thirty GDN layers use causal rank-one keys, decays and update vectors.
  The circuit checks the previous-state contraction and current output
  without storing a dense 128 × 128 state per head. Each new position
  uses work linear in its past length, quadratic over a whole window.
  Intermediate Q20 rounding follows the reference kernel. Reordering
  these operations into a separately rounded dense recurrence can change
  the result.
* Ten GQA layers include index projections, positional rotation, causal
  dot products, max subtraction, exponential lookups, rounded softmax
  probabilities, weighted values and the output gate. All positions in
  the admitted statement length fall inside the dense indexer budget.
* The final mixer and all 248,320 output rows participate in the projection.
  The winning dot is rounded with its own row shift. For a loser j set
  `L = winner_score − [j < winner_id]` and `d = 2^shift[j]`. Its raw dot
  must be at most `L d + floor(d/2) − [d > 1 and L ≥ 0]`. The projection
  substitutes this upper endpoint minus a nonnegative margin for the
  losing dot. This enforces the lower-ID tie rule across different row
  scales and avoids committing a second vector of rounded logits.

Each edge uses 26 PM60 ring equations on two short digits per hidden
coordinate and 144 fresh random rings of signed 12-bit digits. The two
adjacent masked proofs open the same image. The proof transcript for each
segment binds the whole statement, its position, current image, route and
the preceding proof chain. The [streaming prover](../../crates/spliff-apps/src/qwen4_full/prove.rs)
retains one decoder layer at a time. Witness memory grows with sequence
length and the returned byte vector grows with the number of segments.
The optional accelerated trace interface takes an already materialized
trace. Use the ordinary streaming path for bounded layer memory.

The circuit has narrower internal ranges than the integer evaluator.
For example, some products require signed 29-bit operands. Saturating
wide correlations are handled explicitly. Other out-of-range witnesses
return an error. The statement size cap does not guarantee that every
length or prompt fits the prover or Wasm memory.

## Reproduce

Set `MODEL` to the directory containing `UD-Q4_K_M/` and the two pinned
shards. The example creates a new output directory. The optional last
argument to `prove` supplies an expected winner, skipping the preliminary
prediction. `inspect` checks the witness and reports panel sizes without
producing a proof.

```sh
export CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=9
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --locked --release -p spliff-apps --example qwen4_proof
q=target/release/examples/qwen4_proof
out=$(mktemp -d)/packet
"$q" "$MODEL" inspect "$out" 9419,1814
SPLIFF_QWEN_LOG=1 "$q" "$MODEL" prove "$out" 9419,1814 0
"$q" "$MODEL" verify "$out" --tamper

b="$PWD/benchmarks/e2e"
RUSTFLAGS="-C target-feature=+simd128 -C embed-bitcode=yes" \
  cargo rustc --release --locked -p spliff-apps --example qwen4_proof \
  --target wasm32-unknown-unknown -- \
  -Clinker="$b/co_inference_4096_ld.sh" -Clinker-flavor=wasm-ld
node "$b/qwen4_proof.mjs" \
  target/wasm32-unknown-unknown/release/examples/qwen4_proof.wasm "$MODEL" "$out"

QWEN_PACKET="$out" QWEN_GGUF="$MODEL" cargo test --locked --release \
  -p spliff-apps --lib qwen4_full::prove::tests::real_port_mutations \
  -- --ignored --nocapture
```

The mutation test first verifies each sampled original segment. It then
checks the same proof bytes with a single private coordinate shifted by
one in the verifier's projected equation. This tests the arithmetic binding
without requiring an editable copy of a secret activation in the packet.
The example readers also mutate the actual public inputs and receipt bytes.

## Measured two-token packet

For `Hello world` the greedy ID was 0 (`!`). The run used the circuit
layout in `d691a79`, CompactZk, nine Rayon workers and a shared Linux CPU
host. The initial prediction was obtained separately. The sealed statement
has SHA-256
`2174714ec5fc39eacf0fcc5d368e8c713e94827a0f03cc927867c78d9b562522`.
The randomized receipt in this run has SHA-256
`c99ed731348d27fd34dbb46c292c2cc8047da696bcfc5cfa8bae77d3b3af1a02`.
Use a reader built with the same circuit layout for an existing packet.
Optimizations that change the constraint layout also change the key.

| Measurement | Observed |
|---|---:|
| Statement | 52 bytes |
| Receipt | 25,450,439 bytes |
| 41 masked SPLF60 payloads | 24,917,155 bytes |
| 40 commitment images | 532,480 bytes |
| Ordered expert addresses | 640 bytes |
| Length fields | 164 bytes |
| Largest packed table, PLE layer | 325,844,992 bits |
| Total packed bits across segments | 9,383,182,336 bits |
| Prover peak RSS | 3,799,440 KiB |
| Proving wall time | 663.41 s |
| Native verification | 274.53 s |
| Wasm32 SIMD128 verification in Node | 284.60 s |
| Native reader peak RSS including mutation tests | 1,179,028 KiB |
| Node reader peak RSS including mutation tests | 1,400,112 KiB |

Both standalone readers accepted the same packet. They rejected changed
roots, prompt IDs, generated IDs, commitment images and expert addresses.
Each also rejected 25 of 25 individual bit flips. All sampled positions
fell inside SPLF60 payloads, including one in the last proof. A broken
chain can fail during framing before the affected proof reaches its
arithmetic check. Native verification also rejected a changed terminal
response, truncation and extra bytes. The successful Wasm pass requested
4,983 GGUF pages, counting repeat reads. The Wasm module imported only
`qwen.page` and rejected a corrupt page from its host.

The private-coordinate test rejected changes to the recurrent context,
convolution result, inverse RMS multiplier, HC mixture, routed SwiGLU
product, expert mixture, attention score, RoPE output, softmax probability
and winning logit. The catalog also rejected a changed convolution tap
page. These are individual functional tests, with no exhaustive claim
about all possible corruptions.
