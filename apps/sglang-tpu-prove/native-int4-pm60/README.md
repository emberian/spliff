# Native INT4 and INT8 on PM60

This independent crate builds a streaming model commitment, checks selected
matrix products and choices locally, and produces a standalone **folded-vector
opening**. The public reader takes a model key, request, optional schedule and
one receipt. It consumes no trusted per-request transcript pin.

**A successful public check does not establish 40-layer Qwen inference.**
The circuit connecting the original weight openings, hidden activations,
router probabilities and nonlinear transitions to the fold is incomplete.
Do not use these receipts as evidence that a model generated a response or as
a zero-knowledge privacy guarantee. The two modes have different statements.

## Full-checkpoint run

The [40-layer CPU run](../README.md#full-checkpoint-pm60-folded-vector-opening)
uses the quantized tensor directory and the complete saved Q4ROWS01 projection
stream. Its public files include a fresh model key and a masked opening.
The public statement has the limits above.

## Earlier layer 31 measurements

The [packet](../results/qwen4_35b_packet/qwen4_35b_64tok.req) has 48 prompt
tokens and 16 continuation tokens. The recorded continuation is
“ The water vapor then turns back into tiny liquid droplets, forming clouds. When”.
The existing Q4TEXT02 images use a different layout and key. A native model
must be set up from the checkpoint.

The full checkpoint and private trace were unavailable for the earlier slice run. The
**layer31** measurements use the complete layer 31 router, both W4 matrices
and scales for all 256 experts from revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8`. Inputs are the 64 actual
embedding rows in packet order. This bypasses the previous layers. The slice
uses the signed-byte SiLU and RMS kernels between gate/up and down. Its
schedule cannot be attributed to the original forward pass.

Each row selected eight experts. Across 64 rows, **119 of 256** were touched.
That leaves 53.52% of the bank unread for the packet, compared with 96.875%
unused per token. Both modes authenticated and read 189,289,728 quantized
bytes and checked 239 matrices. These data do not support extrapolating a
32× reduction in online work.

| CPU, 24 workers | Setup s | Input MiB/s | Setup peak RSS bytes | Blocks/s |
|---|---:|---:|---:|---:|
| Ryzen AI 9 HX PRO 370 | 7.223 | 53.665 | 49,913,856 | 1,773.78 |
| Core i9-12900 | 5.831 | 66.481 | 48,029,696 | 2,197.36 |

| CPU | Schedule | Open ms | Peak RSS bytes | Receipt bytes | Native ms | Node Wasm ms |
|---|---|---:|---:|---:|---:|---:|
| Ryzen | Public | 108.297 | 118,591,488 | 42,749 | 0.586 | 3.038 |
| Ryzen | Masked | 124.294 | 118,865,920 | 42,744 | 0.564 | 3.008 |
| Core i9 | Public | 152.525 | 118,771,712 | 42,776 | 0.559 | 3.134 |
| Core i9 | Masked | 140.918 | 117,694,464 | 42,766 | 0.557 | 3.120 |

* [Native samples](benchmarks.json) and [Wasm samples](wasm-bench.json)
  are CPU-only. No GPU or CUDA kernel was used. The harness holds an exclusive
  host flock for the complete measurement. It pins each verifier process to
  one logical CPU.
* One setup run consumed 406,455,552 bytes on stdin, including 12,812
  zero-padded blocks. Timing includes key expansion and writing the index
  and public model. Both machines returned the same model root.
* Open time is the median of three processes from loading the model and
  index through serialization, including local projection and selection
  checks. It excludes the final self-check and disk writes. Memory is the
  maximum process high-water mark from those runs. Randomized rejection
  sampling and scheduling affect individual times.
* Verification used the third receipt, 20 native or 50 Wasm warmups, then
  200 timed checks. The table excludes key preparation, module compilation,
  IO and transfers. Both readers rejected 23 receipt changes, one truncation
  and one altered request per run. The third receipt also passed private replay.
* Public schedules add 512 bytes for this slice or 20,480 bytes for 40
  layers. The separately provisioned model key takes 8,233 or 327,721 bytes.
  Masked mode sends no schedule. The 32-byte private replay salt stays with
  the prover.

## Build and verify the included examples

Run from this directory on Linux with Rust, the wasm32-unknown-unknown
target, Python 3 and Node. The parent manifest is unused. The crate reads
the existing [layout](../src/qwen4/descriptor.rs) directly.

```sh
export CARGO_TARGET_DIR="$(mktemp -d)"
export RUSTFLAGS="-Ctarget-cpu=native"
cargo test --locked --release
cargo build --locked --release --bins
RUSTFLAGS="-Ctarget-feature=+simd128" cargo build --locked --release \
    --target wasm32-unknown-unknown --lib
bin="$CARGO_TARGET_DIR/release"
wasm="$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/native_int4_pm60.wasm"
req=../results/qwen4_35b_packet/qwen4_35b_64tok.req
"$bin/q4-native" counts full
"$bin/q4-verify" example/layer31.pub "$req" example/schedule.bin example/public.spliff
"$bin/q4-verify" example/layer31.pub "$req" - example/masked.spliff
flock /tmp/spliff-host-bench.lock taskset -c 2 node verify.mjs "$wasm" \
    example/layer31.pub "$req" - example/masked.spliff 200
```

The examples are the Ryzen run's public inputs and last receipts. Supply
an independently authenticated model key in any application. Accepting a
replacement model chosen by a prover changes the statement.

## Streaming and replay

For a slice run, set `weights` to an existing quantized checkpoint directory.
Only embedding rows, the layer 31 router, expert gate/up and down tensors and
their scales are required. The harness also accepts pre-gathered embedding
files named `rows` and `rows.scale` in request order. It pipes the layout
to setup and rereads only selected tensors when opening.

```sh
work="$(mktemp -d)"
python3 -B benchmark.py --bin "$bin" --wasm "$wasm" "$weights" "$req" "$work/run"
```

For full setup, `weights` can point directly at the directory of 33
original safetensors shards. Rust checks the text inventory and dimensions,
loads whole rows in bounded ranges, quantizes output rows with ties to even
and retains scales until the next layout entry. It writes only the index
and model. The same loader can requantize touched ranges online. Verify the
source revision separately. The loader checks structure and byte counts,
which alone cannot establish checkpoint provenance.

A directory of already quantized tensors or one concatenated byte stream
in `q4-native layout full` order also works. Use `-` for setup from stdin.
Online reads need a seekable source. The full trace argument accepts either
a Q4ROWS01 file or stdin. With the parent CPU dependencies installed
(PyTorch, NumPy and Tokenizers), the following pipeline streams the forward
pass without saving a trace or writing a quantized layout. The raw forward
path also needs the pinned config and index. The direct raw-shard pipeline remains untested on a complete checkpoint.

```bash
set -euo pipefail
export RAYON_NUM_THREADS=24
work="$(mktemp -d)"
exec 9>>/tmp/spliff-host-bench.lock
flock 9
"$bin/q4-native" setup full "$weights" "$work/key"
for mode in public masked; do
    for op in open replay; do
        python3 -B forward.py "$weights" "$req" |
            "$bin/q4-native" "$op" "$mode" "$weights" "$work/key" "$req" "$work/$mode" -
    done
done
flock -u 9
```

To benchmark from a previously recorded trace, add
`--trace "$trace/projections"` to the benchmark command. This excludes
forward generation. Keep the setup index, private salt, weights and traces
private. The Wasm build contains only the reader.

## Checked relations and limits

1. Setup uses degree 64, rank 20 and modulus `2^60 - 399`. The PM60V01
   block key maps 65,536 signed coefficients to 1,280 residues. Low nibbles
   precede high nibbles. The maximum block norm is 2,048 for INT4 and
   32,768 for INT8. Decoding, norm checks and commitment occur at trusted
   setup. There is no separate public range proof. FP32 scales and other
   parameters are committed as signed bytes. The default CPU implementation
   interpolates eight degree-eight slots and uses IFMA where enabled.
   `Q4_PM60_BACKEND=byte-planes` selects the slower independent signed
   radix-256 product. Tests compare the two.
2. The full layout counts 804,096 W4 blocks and 74,455 byte blocks,
   including per-piece tail padding. This gives 878,551 versus 3,656,192
   Q4TEXT02 blocks, a 4.16× count reduction. Timing speedup for the full
   model remains unmeasured. No online weight-bitness rounds run.
3. Each record binds a content hash and ordered hash of PM60 block images
   and squared norms. The dense digest is separate from a binary Merkle
   tree over 40 × 256 expert records. Key preparation regenerates the root
   once. A cached public verifier indexes the distinct scheduled leaves
   directly. Private replay authenticates selected bytes against the index.
   The reader never receives the selected weight preimages.
4. The full private checker validates projection headers, shared input
   copies, positive scales, 18 signed-byte Freivalds projections per used
   matrix, 2,560 cutoff masks with stable ties, head score conversion and
   16 greedy choices over 248,320 entries. It does not constrain every
   intermediate transition. The FP32 forward has 30 recurrent and ten
   full attention layers. The integer RMS, causal attention and rationally
   bracketed 16×16 SiLU and exponential tables are separately tested
   operators. They cannot be substituted for the FP32 trace.
5. The signed fold contains 256 selector coordinates, an 8×8 Gram matrix
   and 3,776 online bit coordinates. A 12-round quadratic sumcheck reduces
   its squared norm. One PM60 opening checks the final Kronecker-factored
   evaluation, the eight Gram diagonal ties and either the public selector
   summary or its masked sum. A fresh zero-sum mask obscures the latter
   mode's per-expert summary. Both modes bind the request, model and
   salted trace digest. The response uses a variable-time Gaussian sampler,
   rejection sampling and bounded Rice coding.
6. Only private replay recomputes the fold from the trace. The standalone
   reader cannot establish that the committed Gram entries came from those
   bits, that the hidden schedule selected authenticated experts or that
   the logits follow from the prompt. Masked mode can leak through access
   patterns, timing and transcript values. No zero-knowledge or concrete
   soundness claim is made for this experimental relation.
