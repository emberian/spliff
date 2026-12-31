# Qwen4 integer reference and GGUF openings

The [reference engine](../../crates/spliff-apps/src/qwen4_full/) evaluates
`unsloth/Qwen4-35B-A3B-GGUF`, revision
`e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`, UD-Q4_K_M. Its 32-byte model root is
`5e90d8af5fbe332c0019fa24e950e3187238f3d741388cbeccab95d9f5159610`.

The two shards declare **912 tensors**. Blocks 0–39, the embeddings, final mixer
and vocabulary head use 882. The remaining 30 belong to the optional NextN
draft block at index 40. Counting distinct tensor names read during execution
gave 882 on the main path and 912 after drafting. The model reads only selected
expert slices and embedding rows. Setup reads **every byte** of both shards.

## Reproduce

Set `MODEL` to the directory containing `UD-Q4_K_M/` and the two original shards
under it. The public catalog ships with the Rust crate. Regenerating it takes
one sequential pass per shard and requires a fresh output path.

```sh
export RAYON_NUM_THREADS=6
cargo build --release --locked -p spliff-apps --example qwen4_full
ref=target/release/examples/qwen4_full
"$ref" "$MODEL" setup ud-full912.pub
cmp ud-full912.pub crates/spliff-apps/fixtures/qwen4/ud-full912.pub
"$ref" "$MODEL" coverage
"$ref" "$MODEL" compare 3
"$ref" "$MODEL" 760,6511,314,9338,369 3
QWEN4_MODEL="$MODEL" cargo test --release --locked -p spliff-apps --lib \
  -- qwen4_full::forward_int::tests qwen4_full::weights::tests --include-ignored
```

The floating audit shares the Rust graph and decodes GGUF coefficients without
row requantization. It uses independent state, f64 accumulation, analytic
nonlinearities and trigonometric functions. The [C comparison](qwen4_full_reference.c)
uses a second graph implementation and its native GGML CPU kernels. Build it
against the same [llama.cpp API as the reference capture](unsloth_qwen4_35b_q4km.md).
Set `LLAMA` to the source directory and `LIB` to its shared library directory.

```sh
cc -O2 -Wall -Wextra -Werror -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
  benchmarks/e2e/qwen4_full_reference.c -L"$LIB" -Wl,-rpath,"$LIB" \
  -lllama -o qwen4_native
LD_LIBRARY_PATH="$LIB" ./qwen4_native "$MODEL"/UD-Q4_K_M/*00001-of-00002.gguf \
  'Hello world' 'The capital of France is'
```

## Observed greedy generation

Each engine starts with an empty cache, uses the original token IDs without
a template or added BOS, and feeds its own winner back for the next step.
All six winners and all six top-five sets agreed. The last step of the
France continuation differed in rank order. The RMS column compares Q20
and f64 over all 248,320 logits at each step.

| Prompt IDs | Step | Q20 winner | f64 winner | llama.cpp winner | RMS |
|---|---:|---:|---:|---:|---:|
| 9419, 1814 | 1 | 0 | 0 | 0 | 0.127166 |
| | 2 | 271 | 271 | 271 | 0.137793 |
| | 3 | 40 | 40 | 40 | 0.062556 |
| 760, 6511, 314, 9338, 369 | 1 | 11751 | 11751 | 11751 | 0.214472 |
| | 2 | 13 | 13 | 13 | 0.178641 |
| | 3 | 561 | 561 | 561 | 0.222468 |

The continuations were `!\n\nI` and ` Paris. The`. The separate NextN head
proposed 198 after `Hello world!`, while the main decoder chose 271.
These short prompts measure a few decisions. Sparse selection beyond the
2,048-token budget is covered by a separate boundary test.

| Prompt | First-step ID | Q20 logit / 2²⁰ | f64 | llama.cpp CPU |
|---|---:|---:|---:|---:|
| Hello world | 0 | 17.059300 | 17.008573 | 16.959112 |
| | 11 | 16.665676 | 16.658049 | 16.619623 |
| | 13 | 15.808742 | 15.729761 | 15.827744 |
| | 198 | 15.176193 | 15.087913 | 15.226250 |
| | 271 | 14.950988 | 14.907230 | 14.984257 |
| The capital of France is | 11751 | 17.296547 | 17.150870 | 17.258015 |
| | 3750 | 16.079085 | 16.115837 | 16.235907 |
| | 1259 | 15.862261 | 15.900767 | 15.589422 |
| | 31586 | 15.634615 | 15.779901 | 15.543133 |
| | 7201 | 15.456321 | 15.631433 | 15.355755 |

## What an opening binds

The [1,775,311-byte catalog](../../crates/spliff-apps/fixtures/qwen4/ud-full912.pub)
stores PLE parameters, canonical tensor descriptors and BLAKE3 page digests
in tensor-name order. Each page covers up to 2²⁰ coefficients on row boundaries.
One expert projection occupies one page. The lower Merkle tree binds pages to
their positions. The upper tree binds each tensor name, rank, shape, file type,
shard, byte offset and page tree root. The model root binds the tree to the
revision, both SHA-256 pins, fixed-point scheme, PLE parameters and lookup bytes.

An independent verifier supplies the trusted root and expected coordinate to
`TensorOpening::verify`. It needs only that opening and the raw page. The
`matrix` and `values` methods verify first and then derive the unique integer
image. The catalog commits to coefficients via the encoded GGUF and versioned
decoder. A peer cannot choose replacement scales. The embedded catalog
supports lazy reads. Run `setup` to check the whole source including unused
pages, padding and metadata.

```rust
let model = FullQwen4IntModel::open(path)?;
let name = "blk.3.ffn_up_exps.weight";
let proof = model.catalog().opening(name, 7)?;
let bytes = model.page(name, 7)?;
let (weights, shifts) = proof.matrix(MODEL_ROOT, name, 7, &bytes)?;
```

## Arithmetic and state

* Matrix weights use signed Q24 decoding, including GGML group scales and
  minima, followed by a power-of-two shift per row into symmetric i16.
  Each projection exposes its input, exact i64 dot, row shift and Q20 result.
  Rounding is nearest with ties away from zero. Q20 destinations saturate to
  i32. F32 norm, bias and decay vectors convert directly to Q20.
* For RMSNorm use `n = group width`. For L2 use `n = 1`. With
  `D = sum(x²) + n × 1099512`, the inverse satisfies
  `s² D ≤ n × 2⁹⁶ < (s+1)² D`. Normalize by rounding `x s / 2²⁸` before gamma.
  GGUF contains the effective shifted gamma already. Four independent
  2,048-wide stream norms feed each HC. The final HC feeds the head directly.
* The [table generator](../../crates/spliff-apps/src/qwen4_full/tables.py)
  fixes 10-bit tables, linear interpolation and Q48 unit rotations. Integer
  execution uses no runtime floating point. Each GQA layer selects at most
  512 complete four-token blocks plus the unfinished tail.
* GDN stores rank-one key/delta updates with cumulative decays. It contracts
  the query or key against past keys before weighting deltas. This ordering
  fixes rounding for the circuit. History grows linearly with sequence length
  and total recurrence work grows quadratically. The reference favors short
  trace capture. `decode` retains causal state and lets callers discard earlier
  traces. `generate_with` retains every trace. For a single winner, `predict`
  advances the prompt one layer at a time and runs the vocabulary projection
  only at the last position. `with_dense_cache(false)` disables the host
  cache of dense i16 matrices.
* Greedy ties favor the lowest ID. `LmHeadTrace::sample_top_k` accepts a
  caller-supplied uniform 64-bit draw at temperature one. Sampling leaves
  the greedy trace unchanged.
