# Qwen4-35B-A3B checkpoint and standalone subclaims

The source is [Qwen/Qwen4-35B-A3B at c93e56b88723044caa5fb44d752795e41f7a0cc8](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8).
The CPU runner quantizes routed weights to INT4, dense projections to INT8
and activations to INT8. It uses FP32 row scales and FP32 nonlinear and
recurrent operations. These measurements apply to that quantized implementation.

**Scope.** The full 40-layer forward pass is a private execution check.
The [measurements](qwen4_35b_real.csv) concern separate SPLF60 v2
receipts. Each verifies with `VerifierKey::verify` and no replay binding.
The public claims include digests of intermediate values. Supplying a
prompt and model key alone does not determine those digests in the
verifier. The proofs do not establish end-to-end inference or a concrete
post-quantum security level.

## Check the full set of subclaims

From the repository root, run the [public reader](../../crates/spliff-apps/examples/qwen4_35b.rs).
It needs only the two public inputs and the [packaged receipts](qwen4_35b/).
The native reader checks 18 proofs and matches each layer-zero probability
digest to its corresponding row in the 40-layer router proof. The
additional single-expert and first-winner comparisons are independent
benchmarks and are excluded from this set. The 18 public receipts total
**4,261,617 proof bytes** and **112,129 statement bytes**. The prover
calls took 1,152.873 s in total, excluding checkpoint and witness
preparation. One public-only invocation took 56.21 s wall time and
peaked at 2,589,064 KiB RSS, including key construction and file I/O.
This run allowed 12 Rayon threads. The one-core timings below used
separate processes.

```sh
q=crates/spliff-apps/fixtures/qwen4
cargo run --release --locked -p spliff-apps --example qwen4_35b -- \
  components "$q/model.pub" "$q/qwen4_35b_64tok.req" benchmarks/e2e/qwen4_35b
```

## Checkpoint run

On the 48-vCPU AMD EPYC Milan Linux host the 56 range workers read
111,036,131,864 text bytes from 33 shards. Preparing 1,102 tensors
took 1,746.515 s and peaked at 4,498,034,688 bytes RSS. A fresh
24-thread catalog setup over 29,950,207,672 stored bytes and 878,551
blocks took 352.597 s. The result matched the bundled `model.pub` byte
for byte, with SHA-256
`fba049111bbc615e091a625434d156929be9dbf91b9527c8c2db6224873f4e7d`.

PyTorch 2.16.0+cpu ran with 12 threads. The active pass took 80.427 s
and the explicit selection-gated pass took 261.691 s. Setup ran
concurrently. The process peaked at 20,388,773,888 bytes RSS.
Both passes agreed on the trace, all selected rows and the logits.
The 48 prompt IDs and 16 continuation IDs were supplied together.
Each causal score row at positions 47 through 62 independently chose
the next requested ID. This timing covers a 64-position forward pass,
with all 16 winners checked together.

```text
561 2919 36405 1179 10263 1142 1083 13280 14058 6756 86412 11 28115 28552 13 3095
 The water vapor then turns back into tiny liquid droplets, forming clouds. When
```

The private checker compared 115,474,432 input bytes, 23,104 duplicate
scale words and 3,973,120 language-head scores. This run touched 3,614
distinct layer/expert pairs. The separate masked Q4FOLD01 replay checked
7,873 active matrices and read 8,050,324,384 weight bytes. Its 42,746-byte
opening is excluded from the SPLF60 results.

## Statements

The public key constructors in [qwen4_35b.rs](../../crates/spliff-apps/src/zkml_and_contracts/qwen4_35b.rs)
and [choices.rs](../../crates/spliff-apps/src/zkml_and_contracts/qwen4_35b/choices.rs)
check the pinned model and request. They rebuild the table shapes,
fixed links and statement without opening the checkpoint. The statement
starts with the claimed BLAKE3 digests. An application should use its
own expected digests or verify their producers.

* **down** checks the highest-ranked expert's entire 2,048 by 512
  down projection at layer 0, position 47. Weights and activations
  are signed. The 16,384 bit products per dot feed one integer sum
  with signed 32-bit endpoints. There are no carry witnesses.
  **down-zero** uses the identical statement and relation with the
  ZeroAbortZk profile.
* **expert** checks both the 1,024 by 2,048 gate/up and 2,048 by 512
  down matrices of the same expert at the same position. **top8**
  checks those matrices for all eight selected ranks. Each group of four
  dot rows starts at zero and passes its sums forward to one gate/up
  output. Each down row starts at zero. The eight gate/up inputs agree
  by fixed bit copies. The router probabilities, each input and each
  output vector have public digests. Down uses signed input bytes, the
  product-link cases use offset bytes as stored in Q4ROWS01, and all
  products are signed little-endian INT32.
* **moe** adds the W8 router, shared gate, up and down matrices,
  and shared expert scalar gate. The relation binds each of these
  five tensors to its content hash in the Q4/dense/v1 preimage. It
  pins the descriptor header, names, record IDs and final dense
  digest from `model.pub`. All 2,048-wide matrix inputs are equal.
  The 21 matrix products at position 47 use 25,165,824 routed W4
  and 3,672,064 dense W8 MACs. One receipt covers 5,325,500,082
  physical wire instances, including 275,629 BLAKE3 compression rows.
  The W8 dot table uses 20,546 wires per row and 16-bit product words.
  The router's integer output and FP32 probability row have separate
  commitments. The softmax between them is outside the proof.
* **routers** checks 40 × 64 stable top-eight decisions. Each binary32
  probability is in [0,1] and has key `256 * bits + 255 - expert_id`.
  Distinct one-hot slots select eight keys. Seven positive differences
  enforce strict rank order. For each of 256 experts an unsigned 38-bit
  margin equals `key - last_selected_key + (1 - member) * 2^38`.
  Thus exactly the selected experts are at or above the pivot. Public
  digests cover the 2,560 rows, the rank bytes and the selected catalog
  leaves. The first digest of each layer-zero projection claim must
  match the digest at that position in the router proof.
* **greedy** checks the 16 winners in the supplied request against
  all 248,320 scores per position. The private input encoding for
  finite binary32 scores is `2^31 ± magnitude_bits`, with minus for
  negative values and a common zero. Each row digest covers these
  little-endian words. The relation restricts their range, copies the
  winner's exact word to every comparison group, and checks
  `winner - candidate - [candidate_id < winner_id]` as an unsigned
  32-bit margin. That gives 3,973,104 competitor comparisons plus
  16 self-comparisons. The inequalities use no AND gates. The digest
  checks still require BLAKE3 compressions. **greedy-first** runs the
  same relation for the first output only.

### Weight authentication

`model.pub` is a 327,721-byte Q4PM60K1 catalog. Its 10,240 expert
leaves are hashes of named records containing both a tensor content
hash and a PM60 image hash. A 32-byte leaf cannot itself evaluate a
linear projection. In each measured expert relation the same private
packed nibbles used by the dots are copied into a BLAKE3 tree. Its
root occupies the corresponding content-hash field in the four-record
expert leaf preimage. The circuit pins names, order, ID copies, block
lengths, counters, flags, padding and chaining. It checks the derived
leaf against the rank's one-hot read from the pinned catalog. The
other record fields remain private. This authenticates the consumed
integer matrices without recomputing unused PM60 images.

The archived 14,404-byte Q4TEXT02 commitment is separate. Its header
identifies the revision and layout. Its remaining bytes depend on
blinding randomness from the original private opening. At `a50c2c5`,
`qwen4::seal` calls `Opening::fresh` and saves that seed privately.
A new setup cannot reproduce that commitment without the original
opening. The archive comparison below only checks the public files.
The Q4PM60K1 comparison uses a new setup over all quantized tensors.

### What remains

The capture supplies the router probabilities, the gate/up inputs,
the down inputs and the final score words. Connecting these to the
request would require authenticated embeddings and PLE reads, all
remaining dense projections, attention and recurrent
state updates, FP32 scaling, normalization, nonlinearities, mixing and
residual transitions, and the language head. In particular, the
integer SiLU, exp and RMS tables do not implement the FP32 forward
pass. Checking the input and output digests separately does not prove
the missing map between them. The archived Q4FOLD01 reader checks a
vector opening. Its private replay performs additional execution checks.

## Measurements

Cases use CompactZk except for the ZeroAbortZk down projection.
The prover used 24 CPU workers. The host was
shared. Single-core verification used CPU 2. Times exclude reading the
fixture files and preparing the verification key. The CSV records the
full process peak, including preparation.

| Scope | Prove s | Peak GiB | Proof bytes | Native ms | Wasm SIMD128 ms |
|---|---:|---:|---:|---:|---:|
| down | 2.454 | 0.76 | 151,299 | 238.046 | 386.663 |
| down-zero | 8.118 | 0.76 | 153,897 | 386.467 | 1,086.162 |
| expert | 6.614 | 1.57 | 190,465 | 682.915 | 1,004.750 |
| top8 | 48.029 | 8.77 | 193,200 | 4,503.074 | 5,859.810 |
| moe | 72.541 | 14.86 | 236,586 | 7,240.556 | 10,996.784 |
| routers | 13.065 | 3.11 | 321,415 | 1,001.616 | 1,896.028 |
| greedy-first | 4.541 | 0.97 | 144,743 | 184.633 | 425.413 |
| greedy | 73.816 | 7.79 | 154,850 | 2,480.912 | 4,039.028 |

Every case used `needs_replay=false`, `columns=3` and one receipt.
Each reader rejected 25 of 25 modified proofs in every case. The
large authenticated relations spend most of their rows hashing bytes.
For example, the routed top-eight case has 210,896 BLAKE3 rows
alongside 49,152 dot rows. These results come from a busy shared
machine. Provers and readers for distinct cases could overlap. The two
down-profile runs were under different loads, so their timing difference
does not isolate the effect of the terminal profile.

The [16-position run](qwen4_35b_layer0_moe.csv) uses one MoE receipt
per position from 47 through 62. All 16 use the same serialized
relation. Its SHA-256 is
`dfc9cfa2aabefef3ae532198c73ec4e1a314c598d38b436ef5d01d03293522e7`.
The position-47 receipt is the `moe` row above. The batch columns
report one additional warm verification per position on logical CPU 8
and divide 25 mutation trials per reader across the 16 receipts.
The 16 receipts contain 3,785,352 proof bytes. Prover calls sum to
1,065.992 s, with a maximum process RSS of 14.86 GiB. The warm checks
sum to 95.985 s native and 106.087 s Wasm. Each reader rejected all
25 mutations in this additional sweep.

## Work per position

The descriptor supplies 725 projection records. Counting each weight
application once, the 40 layers make 1,006,632,960 routed W4 MACs and
2,315,075,584 dense W8 MACs including PLE, both hyper-connections and
the vocabulary head. This excludes FP32 attention and state arithmetic.
The 30 linear attention layers and 10 full attention layers have
33,685,504 and 28,573,696 attention projection MACs each.

| Routed work | One layer, one position | 40 layers, one position | 40 layers, 64 positions |
|---|---:|---:|---:|
| Active slots | 8 | 320 | 20,480 |
| Skipped slots | 248 | 9,920 | 634,880 |
| MACs | 25,165,824 | 1,006,632,960 | 64,424,509,440 |
| 512-wide dots | 49,152 | 1,966,080 | 125,829,120 |
| Direct Boolean dot wires | 1,110,540,288 | 44,421,611,520 | 2,842,983,137,280 |
| Unsigned product-link dot wires | 707,887,104 | 28,315,484,160 | 1,812,190,986,240 |

These are arithmetic counts before authentication or routing.
Each routed expert uses 3,145,728 INT4 weights. Skipping 248 of
256 experts saves 780,140,544 MACs per layer and position, or 96.875%.
The shared expert and its scalar gate still run. One direct dot has
22,594 wires, saving 403 wires and 31 linear equations. For the
14,402-wire version let `a = w + 8` and `b = x + 128`. Each
`WireLink::Product` binds a 12-bit word to the product of its own
4-bit and 8-bit operands. The signed contribution to the sum is
`ab - 128a - 8b + 1024`. The direct count over all W4 and W8
projection partial products alone is 180,377,092,096 ANDs per position.

For a concrete dense direct layout, split every W8 row into blocks
of at most 512. The 81 input-mix up projections have 8,192 rows of
width 256. All other widths divide into complete blocks. This gives
4,853,408 dense blocks, each with two constants, 64 endpoint bits and
80 wires per MAC (16 operand bits and 64 Boolean partial products).
That adds 185,526,371,648 wires, or **229,947,983,168** including the
direct W4 dots per position. This counts matrix products alone. The
actual nonlinear trace would require separate wires. With 64 positions,
even the W4 product-link dots alone need 1,812,190,986,240 bits, about
211 GiB if packed once. At K=128 the folded layout's row width exceeds
its unsigned 32-bit limit for that monolithic witness.

A two-coordinate multiples table for the gate/up vector would have
1,024 × 256 = 262,144 entries. Each of eight separate down inputs
needs 256 × 256 more, for 786,432 entries per layer and position.
Evaluating all routed pairs would still take 12,582,912 reads. The
entries depend on private activations, so a static Shout ROM cannot
supply them directly. The measurements use no such table.

## Verify the saved receipts without checkpoint access

The [public files](qwen4_35b/) contain the statements and receipts.
The reader at `a45d358` reconstructed the seven different relation
keys byte for byte. The `components`, `down-zero` and per-position
commands are available at `b7f8f59`. The proof header alone does not
distinguish all experimental link schedules.
To check a saved claim, derive its relation from the public files and
emit it into a fresh directory. The example checks the relation digest,
the expected statement metadata and the receipt before writing the file.
The Wasm reader takes the same checked relation and two binary inputs.

```sh
export CARGO_TARGET_DIR="$(mktemp -d)"
cargo build --release --locked -p spliff-apps --example qwen4_35b
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-Ctarget-feature=+simd128" cargo rustc --release --locked \
  -p spliff-verify --no-default-features --features wasm --target wasm32-unknown-unknown \
  --lib --crate-type=cdylib
q=crates/spliff-apps/fixtures/qwen4
for dir in benchmarks/e2e/qwen4_35b/*; do
  case=$(basename "$dir")
  out=$(mktemp -d)
  cp "$dir/statement.bin" "$dir/proof.bin" "$out"
  "$CARGO_TARGET_DIR/release/examples/qwen4_35b" "$case" "$q/model.pub" \
    "$q/qwen4_35b_64tok.req" "$out" --emit-srel "$out/relation.srel"
  node --single-threaded benchmarks/e2e/qwen4_35b_real.mjs \
    "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/spliff_verify.wasm" "$out"
done
```

## Reproduction on Linux

Use Bash from the repository root with Rust, a C++20 compiler, Python,
GNU time and Node. Keep the private workspace outside the checkout.
Use a Git history containing `a50c2c5`. Measurements used rustc 1.99.1,
Python 3.13.5 and Node 26.13.0. The prover and native benchmark used
the E4 backend at `28ad368` with the MoE frontend in `a45d358` and
the readers in `b7f8f59`.
The six original Wasm measurements used `28ad368`. The full 21-matrix case
exhausted that reader's linear memory during fixed-link selection.
The full MoE run and the ZeroAbortZk comparison use the
bounded-memory Wasm implementation from `9f59fe2`. The newer reader
also verified the smaller cases.

```sh
set -euo pipefail
umask 077
work=$(mktemp -d)
export CARGO_TARGET_DIR="$work/target" RAYON_NUM_THREADS=24
q=crates/spliff-apps/fixtures/qwen4
old="$work/archive/apps/sglang-tpu-prove"
mkdir "$work/archive"
git archive a50c2c5 apps/sglang-tpu-prove/{bench,src,build.rs,csrc,native-int4-pm60,Cargo.toml,Cargo.lock,results/qwen4_35b_packet} \
  apps/sparkprove-zkml/{src,csrc} prover/libspliff/include prover/wire_domains.h third_party/blake3 |
  tar xf - -C "$work/archive"
cmp "$old/results/qwen4_35b_packet/qwen4_35b.model" "$q/qwen4_35b.model"
cmp "$old/results/qwen4_35b_packet/qwen4_35b_64tok.req" "$q/qwen4_35b_64tok.req"
RUSTFLAGS="-Ctarget-cpu=native" cargo build --release --locked -j24 \
  --manifest-path "$old/native-int4-pm60/Cargo.toml" --bins
cargo build --release --locked -j24 --manifest-path "$old/Cargo.toml" --bin sglang_tpu_prove
python3 -m venv "$work/venv"
py="$work/venv/bin/python"
"$py" -m pip install numpy==2.6.0 tokenizers==1.0.1 blake3==1.0.12
"$py" -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
export OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1
"$py" -B "$old/bench/qwen4_checkpoint.py" --cpu "$work/weights"
pm="$CARGO_TARGET_DIR/release/q4-native"
"$pm" setup full "$work/weights" "$work/pm-key"
cmp "$work/pm-key/model" "$q/model.pub"
ln -s pm-key/index "$work/index"
export ATEN_CPU_CAPABILITY=default MKL_CBWR=COMPATIBLE
req="$q/qwen4_35b_64tok.req"
"$py" -B "$old/bench/qwen4_cpu.py" --bin "$CARGO_TARGET_DIR/release/sglang_tpu_prove" \
  "$work/weights" "$req" "$work/trace"
for op in open replay; do
  "$pm" "$op" masked "$work/weights" "$work/pm-key" "$req" "$work/pm-run" "$work/trace/projections"
done
```

The recovered `--cpu` path bypasses the CUDA guard. It validates the
metadata hashes before downloading tensor ranges with 56 workers. The
active pass records all 64 inputs. The selection-gated pass recomputes
them and checks the trace hash, routing and inactive zeros. The binary
also checks input fan-out and the FP32 language-head score conversions.
The last two commands check the old private fold separately.

```sh
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --release --locked -j24 -p spliff-cli --bin spliff
cargo build --release --locked -j24 -p spliff-apps --example qwen4_35b
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-Ctarget-feature=+simd128" cargo rustc --locked --release -j24 \
  --target wasm32-unknown-unknown -p spliff-verify --no-default-features --features wasm \
  --lib --crate-type=cdylib
cargo test --release --locked -j24 -p spliff-apps --lib zkml_and_contracts::qwen4_35b -- --include-ignored
driver=benchmarks/e2e/qwen4_35b_real.py
"$py" -B "$driver" audit "$work"
for case in greedy-first routers greedy down down-zero expert top8 moe; do
  for action in prove native wasm csv; do
    "$py" -B "$driver" "$action" "$work" "$case" "$work/results/$case" --cpu 2
  done
done
for i in $(seq 47 62); do
  case=moe
  if [ "$i" -gt 47 ]; then
    case=moe-$i
    "$py" -B "$driver" prove "$work" "$case" "$work/results/$case"
  fi
  cmp "$work/results/moe/relation.srel" "$work/results/$case/relation.srel"
  "$py" -B "$driver" batch "$work" "$case" "$work/results/$case" --cpu 8
done
```

The [driver](qwen4_35b_real.py) checks public digests against the
private capture after proving. The [native reader](../../crates/spliff-apps/examples/qwen4_35b.rs)
reconstructs the expected relation and compares its serialization with
the saved file. The [Wasm reader](qwen4_35b_real.mjs) uses that same
relation. Verification times cover five warm calls on one logical CPU
after one initial successful verification. The driver checks 25 evenly
spaced one-bit receipt changes per reader plus a separate statement
change. The untimed mutation sweep can use five independent one-core
processes. Use `--jobs 1` to serialize it.
Prove time covers the prover call. Peak RSS is GNU time's process high-water
mark in KiB, including preparation, self-verification and serialization.
