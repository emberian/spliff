# M2 Max co-inference at 4,096 tokens

The [release harness](../../crates/spliff-cli/examples/co_inference_m2.rs)
measures the 40-layer integer router, gate, up and down projections. The
[per-layer CSV](co_inference_m2.csv) distinguishes local checks from a
standalone receipt. The target is 20.48 seconds including the private
opening. **No measured run achieved this target.**

## 4,096 tokens on the 96 GiB M2 Max

Times are in seconds. Local time sums routing, preparation, Stage 1,
the weight fold and the two-sided checks. Wall time also includes weight
generation or loading, forward inference, residuals and allocation
overhead. Both stop before sealing. Packing is the sum of the times in
`fill_batch`. These intervals can overlap and are included in Stage 1.
The host was shared with concurrent builds. These are individual runs,
so differences between rows also reflect scheduling and host load.

| CSV run | CPU / Metal panels | Route + prepare | Pack | Stage 1 | R W | Collapse | Local | Local tok/s | Wall | Wall tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| release12 | 682 / 11,478 | 5.168 | 21.988 | 92.281 | 4.450 | 22.915 | 124.814 | 32.82 | 157.483 | 26.01 |
| fast12 | 531 / 11,629 | 5.972 | 31.646 | 122.942 | 5.685 | 22.714 | 157.314 | 26.04 | 196.748 | 20.82 |
| fast0 | 0 / 12,160 | 5.152 | 23.422 | 88.037 | 4.937 | 18.913 | 117.039 | 35.00 | 154.060 | 26.59 |
| bnns0 | 0 / 12,160 | 3.908 | 9.073 | 70.810 | 3.254 | 7.547 | 85.519 | 47.90 | 111.467 | 36.75 |
| res40 | 0 / 1,600 | 6.895 | 92.767 | 316.588 | 10.187 | 43.380 | 377.050 | 10.86 | 418.144 | 9.80 |
| real | 1,291 / 10,869 | 2.758 | 35.746 | 77.287 | 2.817 | 7.039 | 89.901 | 45.56 | 147.007 | 27.86 |
| real0 | 0 / 12,160 | 3.147 | 27.045 | 75.356 | 3.251 | 9.068 | 90.822 | 45.10 | 155.037 | 26.42 |
| real4 | 743 / 11,417 | 2.290 | 21.831 | 65.390 | 2.899 | 6.007 | 76.586 | 53.48 | 128.741 | 31.82 |

The first five runs used deterministic generated INT4 weights. All four
short-panel runs agreed on every layer digest. The routed buckets
ranged from 75 to 189 rows. The `release12` and `res40` runs used Cargo
release builds. The `fast12` and `fast0` experiments used a focused
optimized build with the Metal Gram copy removed. The `bnns0` experiment
added blocked packing and Accelerate signed integer products. These three
intermediate runs used release libraries with the changed code rebuilt
at optimization level 3 without LTO. The `fast0` and `bnns0` runs used
no CPU panel workers. Preparation and contractions still used 12 Rayon workers.

The `res40` run used 1,024-row resident panels and timed 80 Metal table
submissions. The device reported 1.079 s for trace construction, 7.946 s
for Gram, 34.651 s for B4, 11.379 s for Bin1 and 1.171 s for the signed
fold. All 320 instrumented output buffers used shared storage with zero
copy-back bytes. B4 alone exceeded the time budget for this run.
The resident run uses a separate schedule for each table. Its timing
excludes a linked opening.

### Pinned Qwen matrices

The `real` runs use the two UD-Q4_K_M shards at the repository's
[pinned revision](unsloth_qwen4_35b_q4km.md). Setup checked the SHA-256
of each shard and reproduced catalog
`27519b97340198798ee90b05e67e065f96475b0c95066cca81ec1851af85b7cc`.
This one-time setup is excluded. The [integer bank](../../crates/spliff-apps/src/unsloth_gguf/integer.rs)
checks router tensors and authenticates expert slices, decodes GGML blocks
and requantizes coefficients at scale 1/256. The benchmark reads the
bank anew for every layer. In the 12-worker run loading, transposition
and router products took 39.453 s. Expert forward products and activation
took 14.219 s. Bucket counts ranged from 0 to 822. No empty expert
panels were submitted.

All three pinned runs agreed on every layer digest. The best time was
`real4` with four CPU panel workers and a 12-thread Rayon pool. Weight
loading, transposition and router products took 35.552 s, expert forward
work took 13.282 s, and local checks took 76.586 s. The remaining 3.321 s
includes the residuals and bookkeeping. The source CSV stores overall
wall time in `run_wall_ms` on the first row of each run.

The `real0` run used 38 instrumented Metal batches per layer.
Summed GPU times were
2.440 s for trace construction, 40.312 s for B4, 12.513 s for Gram
and Bin1 together and 1.589 s for the signed fold. Host binding and
handoff took 11.622 s and 0.262 s respectively. The command buffers
can overlap host work. The profile also splits the command encoder.
Concurrent work during that run included a release build and, during
the last ten layers, a separate one-token receipt.

The first run finished its local checks before the separate prefix
seal failed. The resident prover had gathered only columns named by
Hotwire. The updated shared prover also gathers the physical columns
needed by the later projection challenge. The rebuilt `real4` run
successfully sealed and verified its first token after the full local
timing stopped.

## Work per layer

The router computes 256 integer scores on 2,048 inputs per token. The
largest eight scores win, with lower expert indices winning ties. A stable
counting sort gives 32,768 routed invocations plus 4,096 shared ones.
The mean routed bucket has 128 rows. Adjacent buckets can share a panel.
No row is allocated for a deselected expert or to round a bucket up.

For every active call the benchmark evaluates two 2,048 by 512 matrices
(gate and up) and a 512 by 2,048 down matrix. It uses an integer gate
and residual between layers, without attention or a KV cache. The router
and expert matrices contain 32,359,055,360 weights over 40 layers.
The benchmark uses Accelerate SGEMM for forward products. All partial
sums are integers with magnitude below 2²³, including the signed
coefficients in [-31, 31] from the pinned integer bank. FP32 represents
these exactly. Both modes start from reproducible INT8 block inputs.
Attention, token sampling and an actual language model prompt are outside
the benchmark.

[Dense panels](../../crates/spliff-apps/src/co_inference/dense.rs) store a
64-bit header, signed byte inputs and signed 24-bit accumulators. The
router has 22,784 wires and the grouped calls have 94,464, including a
192-wire prefix on each table. A 64-way SWAR transpose writes directly
into the engine's hint buffer. Metal reads contiguous hint schedules
from shared memory. Other schedules retain the existing trace evaluator.

The benchmark checks the public routing permutation, cutoff, token
inputs and ordered ranks locally and builds one Hotwire descriptor.
It hashes the descriptor and binds the panel products before sampling
the projection challenges. The [weight fold](../../crates/spliff-cpu/src/freivalds.rs)
uses balanced base-256 digits of each E4 limb. Rayon distributes signed
integer products through Accelerate BNNS where supported, with a NEON
dot-product implementation for other strips on this machine. The router
and every active expert each check all 18 coordinates of `(R W)(X α) = R(Y α)`. Gate/up and down form
a block diagonal matrix. The 4,096-token router and shared expert can
split their contractions across channels.

## Receipt capacity

The [full Qwen relation](../../crates/spliff-apps/src/co_inference/qwen4.rs)
adds the router inequalities, activation and mixture constraints and
binds the integer projections to a masked opening. Its stable expert
order supplies the public Hotwire copy and pin list. The physical
tables have more wires than the local benchmark. The session can pass
a composite engine to the projected prover. Its SWAR writer fills
64 rows at a time, using at most one tile of scratch per call.

At 4,096 tokens the two tables have 163,840 router rows and 1,474,560
expert rows. The expert table alone has 131,840 wires. The projected
[layout](../../crates/spliff-verify/src/folded.rs) uses K = 128.
After padding the panel and wire dimensions, the expert Z segment
requires 18 × 16,384 × 4,096 = 1,207,959,552 PM60 rings. The
[PCS limit](../../crates/spliff-verify/src/pcs.rs) is 1,073,741,824
rings per layer. The receipt preflight checks the actual folded schedule
without allocating the link list or witness. Even the two physical
tables alone exceed the limit.

Independently, the current [projection implementation](../../crates/spliff-apps/src/co_inference/qwen4/projection.rs)
allocates 32 bytes per E4 weight. Its 2,304 router columns and 5,632
expert columns would occupy 258.75 GiB on this workload. A full seal
will need a different layout and streamed projection weights. There is
no 4,096-token Qwen proof size, seal time or standalone verification time
to report. The smaller receipt timings below cannot be added to local
times to estimate full proof throughput.

## One-token, 40-layer Qwen receipts

The rebuilt CLI sealed an independent one-token trace on CPU + Metal.
Its 40 public q8 input vectors were generated with seed 115. A separate
process read the proof and statement from disk, checked the pinned key
and verified the receipt. The projected verifier requires
`masks_transcript == true` and `needs_replay == false`. These measurements
use CompactZk. The public statement is 409,981 bytes.

| Trace | Seal including self-check ms | Standalone verify ms | Proof KiB |
| --- | ---: | ---: | ---: |
| Separate CLI processes | 20,921.757 | 4,816.972 | 1,669.72 |
| First token from real4 | 13,704.505 | 2,812.719 | 1,669.69 |

The [receipt timings](co_inference_m2_receipts.csv) include each
instrumented phase. The first token of `real4` took 3.617 ms to deposit
in the session. The prover reported 13,012.575 ms before self-check.
The separate verification discarded the session and recomputed the
public projections from the pinned bank.

For the CLI run the resident prover gathered 6,799,360 host witness
bytes. The internal prover timer ended at 19,702.959 ms, before the
self-check. The largest phases were the opening layers at 12,176.868 ms,
links at 4,795.322 ms and the W0 commitment at 1,146.551 ms.

The CLI rejected 25 of 25 single-bit mutations of the full-width receipt.
The authenticated negative-witness test also passed. It checks the
statement, matrix openings, order of winners, hidden activations and
paired changes to down projections that preserve the mixed output.

## Two-layer regression checkpoint

These runs use the CLI's in-tree two-layer INT4 model and CompactZk,
four epochs of 1,024 tokens and one turn. Wall time includes local
inference, the queue, logging, setup and seal. Verification runs after
the wall timer stops. Each row is one process under substantial host
contention. The proof has fresh blinding on every run.

| Engine | Setup ms | Fold total ms | Seal ms | Wall ms | Checkpoint tok/s | KiB | Verify ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU, factored | 49.417 | 31.747 | 45.002 | 144.530 | 28,340.2 | 55.23 | 4.043 |
| CPU + Metal | 150.767 | 132.893 | 41.375 | 352.742 | 11,611.9 | 55.24 | 3.609 |

With `--engine cpu+metal`, a resident device owns each complete epoch
through B4, Gram, Bin1 and the 18-way signed fold. The CPU validates the
fold against the selector basis. Short epochs keep the factored path.
The fold images stay local. The same masked direct opening closes both
runs. This differs from the panel scheduler, which can distribute the
work for one table across devices.

A second CLI process read the 56,568-byte CPU + Metal receipt, 4,144-byte
public statement and pinned model key from disk. It accepted the original
and rejected 25 of 25 single-bit mutations. The one-core warm median was
8.963 ms over five verifications. `verify_co_inference` and
`VerifierKey::masks_transcript` returned true and `needs_replay` returned
false. All three tests apply only to this checkpoint.

## Reproduce

Run on macOS with Metal 4 and Accelerate from the repository root.
Use a fresh directory for the three checkpoint outputs.

```sh
export CARGO_TARGET_DIR=/Users/ember/claude-tmp/w115-m2-target
export RUSTC_WRAPPER=sccache RAYON_NUM_THREADS=12
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --release -p spliff-cli --bin spliff --example co_inference_m2
cargo build --release -p spliff-apps --example unsloth
bench="$CARGO_TARGET_DIR/release/examples/co_inference_m2"
cli="$CARGO_TARGET_DIR/release/spliff"
"$bench" 40 12 panels > mixed.csv
"$bench" 40 0 panels > metal.csv
SPLIFF_METAL_TIMINGS=1 "$bench" 40 0 resident > resident.csv 2> resident.log
root="$CARGO_TARGET_DIR/qwen"
python3 -B benchmarks/e2e/unsloth_download.py "$root"
"$CARGO_TARGET_DIR/release/examples/unsloth" setup "$root"
"$bench" 40 12 panels "$root" > real.csv 2> real.log
SPLIFF_METAL_TIMINGS=1 "$bench" 40 0 panels "$root" > real0.csv 2> real0.log
SPLIFF_FOLDED_TIMINGS=1 "$bench" 40 4 panels "$root" 1 > real4.csv 2> real4.log
d="$(mktemp -d)"
python3 -c 'import random,struct,sys
open(sys.argv[1],"wb").write(struct.pack("<QQIB",0,0,0,1)+random.Random(115).randbytes(40*2048))' "$d/one.q8"
SPLIFF_FOLDED_TIMINGS=1 SPLIFF_METAL_TIMINGS=1 "$cli" zkml co-infer \
    --input "$root" --trace "$d/one.q8" --engine cpu+metal \
    --out "$d/qproof" --statement "$d/qlog" --model-pub "$d/qmodel"
"$cli" zkml co-infer --input "$root" --verify "$d/qproof" \
    --statement "$d/qlog" --model-pub "$d/qmodel"
"$cli" zkml co-infer --input "$root" --verify "$d/qproof" \
    --statement "$d/qlog" --model-pub "$d/qmodel" --tamper
QWEN_GGUF="$root" QWEN_TRACE="$d/one.q8" cargo test --release \
    -p spliff-apps --lib co_inference:: -- --include-ignored
"$cli" zkml co-infer --fixture --tokens 4096 --engine cpu --tamper
"$cli" zkml co-infer --fixture --tokens 4096 --engine cpu+metal --tamper \
    --out "$d/proof" --statement "$d/log" --model-pub "$d/model"
"$cli" zkml co-infer --fixture --verify "$d/proof" --tamper \
    --statement "$d/log" --model-pub "$d/model"
```
