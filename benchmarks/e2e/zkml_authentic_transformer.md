# Committed W4A8 byte Transformer

`spliff demo zkml` proves the first 16 bytes of a text example. The
[measurements](zkml_authentic_transformer.csv) cover 16 and 64 bytes.
One byte is one token. The result is a greedy next-byte prediction from
a single trained block with four 16-channel heads, hidden width 64,
16 SwiGLU experts of width 64, and two routes per token.

```sh
cargo build --release --locked -p spliff-cli --bin spliff
target/release/spliff demo zkml --engine cpu
target/release/spliff zkml committed-transformer --rows 64 --engine cpu \
  --srel block.srel --statement block.pub --out block.receipt
target/release/spliff verify block.srel block.pub block.receipt
```

For a private prompt, pass `--input FILE` with 16 through 64 raw bytes.
An optional `--adapter FILE` supplies a rank-one query update. Store A then
B, each 64 signed bytes in −8 through 7. The prover samples fresh image
blinds, so save the statement with the receipt. To verify a particular
model, pin the canonical relation or its BLAKE3 digest independently of
the prover. The CLI's generic verifier accepts a caller-supplied relation.
Length, public versus private input, and adapter presence select different
keys. The prompt bytes and adapter contents do not select the key.

## Model and arithmetic

The [training script](../../scripts/train_committed_transformer.py) uses
the repository LICENSE as a byte corpus. It runs 1,201 deterministic CPU
AdamW steps with straight-through weight quantization. The data is small
and the example comes from the training text. This measures execution,
with no claim about generalization. For reproduction use PyTorch 2.16.0+cpu
and NumPy 2.6.0 on x86-64. Compare the output to the
[fixture](../../crates/spliff-apps/fixtures/transformer-w4a8.bin).

```sh
python3 -B scripts/train_committed_transformer.py model.bin
cmp model.bin crates/spliff-apps/fixtures/transformer-w4a8.bin
```

The model has 250,880 signed coefficients, stored as one byte each.
The first 20,480 are token and position embeddings. The rest are W4
matrices in row-major order, Q, K, V, O, router, 16 groups of gate/up/down,
then the 256-row output projection. The integer inference rule rounds by
adding half the divisor before flooring, saturates activations to signed
bytes, and uses four fractional bits. The output projection keeps full
integer logits. Ties go to the smaller ID.

* Ten linked cycles per token cover input projection, four pairs of
  score and value rows, and output projection plus routed experts.
  Hotwire orders cycles and carries the KV bank, query, intermediate
  heads and probability bytes. Only the current and earlier positions
  can contribute. Future slots have zero exponential and probability.
  A local population count detects single-bit errors even in pass-through
  state. The links enforce equality of the full state across rows.
* RMSNorm uses the floored mean of all 64 squares and the integer part of
  `512 / sqrt(mean + 5)`. The inverse table compresses equal outputs into
  inclusive intervals, checking both endpoints. Divide the scaled product
  by 32. The optional query update adds `B * round(A x / 16)` before the
  final projection shift.
* The score is the signed dot divided by 64, including the square-root
  head scaling, then clipped to −64 through 63. A zero gap certifies an
  attained maximum. Each live exponential uses the integer EXP table at
  `255 - gap`. For each probability prove `S p + r = 255 e` and
  `r + slack + 1 = S`. Independently floored probabilities can sum
  to less than 255. Divide the weighted value sum by 255 with rounding.
* Two distinct one-hot choices must attain their logits and dominate
  every remaining candidate. The top two get their own softmax. Expert
  ROM pages split the input bytes under the selectors. The integer
  equations force inactive pages to zero. Only two experts generate
  hidden activations. The public matrix still contains all 16 banks.
* All matrix rows are integer linear ports with Boolean and one-hot
  wires. For byte products the two 8-bit addresses index a signed
  65,536-entry ROM. The compiler checks its affine factorization on every
  entry, then lowers reads to V8 by splitting a nonnegative byte between
  two bins per address bit. The inactive bin sums to zero. The public
  example additionally binds all 16 current-token products in each of
  the score and value rows via native Shout output links. Other lags use
  the exact lowering to avoid serializing a second 512 KiB per read.
  Private inputs use the lowering throughout, since native Shout sends
  evaluations of read values in its link transcript.

Private prompt and adapter messages have separate randomized polynomial
images in the PM60 ring. The circuit checks their negacyclic products,
bounded quotients, canonical public residues and radix carries. The
one-ring image is an experimental application commitment. There is no
production security claim for it, for transcript masking, or for the
side channels of the host evaluator. The model weights are public.

## Measurement procedure

Build the full no-import Wasm verifier following the [driver instructions](README.md).
On Linux, pass the native CLI, Wasm module, a new fixture directory and an
available CPU number to the driver.

```sh
node benchmarks/e2e/zkml_authentic_transformer.mjs target/release/spliff \
  target/wasm32-unknown-unknown/release/spliff_verify.wasm fixtures-zkml 9
```

The compact CPU prover uses 16 Rayon threads on a shared host. Each
length has one prove run. Preparation includes circuit and witness
construction. Proving includes key construction and serialization of the
receipt. Their sum excludes file I/O and verification. Verification uses
the serialized relation, public statement and proof alone. Both columns
report the median of five one-core calls excluding key setup. Native calls
use fresh CLI processes with a prewarmed folded key. Wasm uses a single
instance with resident input after an acceptance check and two negative
checks. The timings describe this run and are sensitive to other load.
