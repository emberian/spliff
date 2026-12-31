# Qwen4-35B-A3B integer MoE block receipts

A single masked SPLF60 folded opening covers 40 full-width MoE blocks per
token. The [native and Wasm readers](../../crates/spliff-apps/examples/qwen4_blocks.rs)
take a public statement, a receipt and authenticated matrix openings.
They need no private trace or inference replay.

## What a successful check means

For each supplied vector of 2,048 signed bytes, the relation checks all
256 signed 24-bit router scores against the router matrix, the stable ordered
top eight, and the gate, up and down products of those eight experts and the
shared expert. Gate and up have 512 output channels each. Down has 2,048.

This is an **integer execution derived from Unsloth UD-Q4_K_M**. Decode
the GGML coefficients, including scales and minima, multiply by 256, round
to nearest with ties away from zero, and clamp to [-31, 31]. The F32
routers use the same conversion. The signed dot products fit in 24 bits
because `2048 * 128 * 31 < 2^23`. Hidden bytes are bits 16 through 23 of
`max(gate, 0) * up`, interpreted as signed. Narrowing wraps. The mixed
output is the sum of the eight routed down vectors plus four times the
shared down vector. This choice of activation and mixture changes the
model's arithmetic relative to floating-point Qwen.

**Public data** includes each block's input, eight ordered IDs and mixed
output, plus the sequence, position, token ID and pause marker. Intermediate
proof messages are masked. Anyone with the public inputs and matrices can
also compute the intermediate values. Treat the statement as sensitive.
The proof does not link one block to the next through attention, prove
sampling, or establish who produced a log. Compare the statement with
independently expected boundaries. The test packet uses captured input bytes
at every layer. It discards the scales from Q8_K and recomputes all integer
scores, decisions and expert results.

## Key and opening

The [catalog](../../crates/spliff-apps/fixtures/qwen4/ud-moe.pub) is 330,248
bytes, with SHA-256
`7f27e0a2d9d36c5e58464fd3f6fdf201a51c788f767607bb0931f529facd183b`.
After `Q4MOE001`, each layer has one BLAKE3 digest of the router and 257
digests of complete gate/up/down matrices in row-major order, shared last.
Setup authenticates the 40 original router tensors separately because
`ud-q4km.pub` covers the expert tensors only. The catalog commits to all
experts. Verification reads and authenticates the active slices, including
each router and shared expert. A catalog by itself cannot supply the matrix
coefficients. The Wasm reader requests one matrix at a time through its
`qwen.matrix` import and checks its exact size and digest.

The verifier rejects duplicate winners. Its public permutation puts the
winners first and the remaining IDs in ascending order. For seven adjacent
winner pairs and 248 comparisons against the cutoff, V8 checks

```
score[a] - score[b] - (b < a) = unsigned_25_bit_margin
```

The strictness bits are pinned from public IDs. These 255 linear equations
use 6,375 margin bits and no extra AND gates. Lower expert IDs win ties.
Hotwire pins each grouped call, matches the token input and rank, and checks
the two activation products. One extra shared call belongs to each row.

After the masked first root, both readers draw a matrix challenge R for each
active layer and bucket. The verifier computes V from the authenticated
weights. The signed ports of the masked link sumcheck implement
`sum gamma^i * (R_i (Y_i alpha_i) - V_i (X_i alpha_i)) = 0` by transposing
the coefficients onto the committed bits. An independent mixer combines
the 18 signed folds. A separate set of random coefficients checks the public
mixed outputs against those same down ports. Masked link openings are tied
to the Z response and share the Gram, Bin1, commitment and terminal checks.
All epochs enter that single opening. The prover retains full layer traces
until sealing, so time and memory grow with the session. The full-width
layout does not fit 4,096 tokens. The [small fixture](co_inference_4096.md)
has its own performance numbers.

## Reproduce

Follow the [GGUF setup](unsloth_qwen4_35b_q4km.md#reproduction) through
generation of `ud-q4km.pub`. Set `MODEL` to the model directory. The
checked-in public input packet supplies IDs 9419 and 1814 in two separate
epochs. Each input record starts with little-endian u64 sequence, u64
position, u32 token ID and u8 pause flag, followed by 40 consecutive
2,048-byte signed vectors. The last record closes the session.

```sh
export CARGO_TARGET_DIR="$PWD/target" CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=6
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
d=$(mktemp -d)
b="$PWD/benchmarks/e2e"
q="$PWD/crates/spliff-apps/fixtures/qwen4"
python3 -B "$b/unsloth_inputs.py" blocks "$d" "$q/ud-hello.bin"
cargo build --locked --release -p spliff-cli
cli="$CARGO_TARGET_DIR/release/spliff"
"$cli" zkml co-infer --input "$MODEL" --trace "$d/inputs.q8" \
  --statement "$d/stmt" --model-pub "$d/key" --out "$d/proof"
cmp "$d/key" "$q/ud-moe.pub"
"$cli" zkml co-infer --input "$MODEL" --statement "$d/stmt" \
  --model-pub "$d/key" --verify "$d/proof" --tamper

head -c 81941 "$d/inputs.q8" > "$d/first.q8"
QWEN_GGUF="$MODEL" QWEN_TRACE="$d/first.q8" \
  cargo test --release --locked -p spliff-apps --lib co_inference:: \
  -- --include-ignored --test-threads=1
```

To reproduce setup independently, run the following once. It reads all
10,280 expert triples, including inactive experts.

```sh
cargo run --release --locked -p spliff-apps --example qwen4_integer_key -- \
  "$MODEL" "$d/rebuilt.pub"
cmp "$q/ud-moe.pub" "$d/rebuilt.pub"
```

The Wasm check exports the active public matrices into a new directory.
Allow about 2 GiB for the two-token input.

```sh
cargo run --release --locked -p spliff-apps --example qwen4_blocks -- \
  "$MODEL" "$d/inputs.q8" "$d/export"
cmp "$d/stmt" "$d/export/statement"
RUSTFLAGS="-C target-feature=+simd128 -C embed-bitcode=yes" \
  cargo rustc --release --locked -p spliff-apps --example qwen4_blocks \
  --target wasm32-unknown-unknown -- \
  -Clinker="$b/co_inference_4096_ld.sh" -Clinker-flavor=wasm-ld
node "$b/qwen4_blocks.mjs" \
  "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/examples/qwen4_blocks.wasm" "$d/export"
```

## Observed results

| Tokens | Router rows | Grouped calls | Statement bytes | Compact receipt bytes |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 40 | 360 | 409,981 | 1,709,707 |
| 2 | 80 | 720 | 819,922 | 1,737,018 |

The two-token example took 23.41 s including integer execution, opening,
self-verification and matrix export on a shared Linux host with six Rayon
threads. Peak process RSS was 2,500,760 KiB. Randomized proofs vary in
length. Both native and Wasm verification rejected all 25 sampled bit
mutations of the two-token receipt. The native tests also change winners,
hidden bytes and shared weights, and perturb two experts in opposite
directions while preserving the public mixture. These are functional tests
of an experimental proof system. They establish no concrete security level.
