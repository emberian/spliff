# Streaming co-inference unit-test fixture

For full-width Qwen4 integer MoE receipts, use the [40-layer block
benchmark](qwen4_blocks.md). The measurements below use the separate
`--fixture` CLI mode.

**At 4,096 tokens the prover spent 13.815 ms in the sidecar and 13.548 ms
in `seal()`, or 149,694 proved tokens/s.** This is a proof-overhead
measurement for the in-tree reduced MoE checkpoint. It uses authenticated
GGUF weights and cycles through all eight supported token IDs. It does
not measure 35B-model generation speed.

## Scaling

Each row uses the median session by sidecar plus seal time across five
fresh processes. The [CSV](co_inference_4096.csv) includes higher-precision
timings, ranges and hashes.

| Tokens | In-band µs/token | Total sidecar ms | Folds × mean ms | Witness MiB | Peak RSS MiB | Seal ms | Proved tok/s | Proof bytes | Native ms | Wasm ms | Rejected per reader |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 35.196 | 1.701 | 1 × 1.666¹ | 0.103 | 24.781 | 13.930 | 64 | 46,751 | 1.193 | 4.057 | 25/25 |
| 64 | 4.126 | 3.633 | 1 × 3.369¹ | 0.103 | 24.969 | 13.570 | 3,720 | 46,745 | 1.214 | 3.635 | 25/25 |
| 256 | 1.070 | 3.757 | 1 × 3.483¹ | 0.103 | 24.965 | 13.607 | 14,743 | 46,725 | 1.194 | 3.795 | 25/25 |
| 1,024 | 0.338 | 3.769 | 1 × 3.423 | 0.103 | 24.750 | 13.611 | 58,918 | 46,720 | 1.202 | 3.503 | 25/25 |
| 4,096 | 0.113 | 13.815 | 4 × 3.338 | 0.103 | 24.836 | 13.548 | 149,694 | 46,746 | 1.311 | 3.655 | 25/25 |

¹ The first three runs flush one partial epoch of the indicated length.
A full epoch holds 1,024 tokens. The four consecutive folds at 4,096 took
3.545, 3.334, 3.227 and 3.243 ms.

**Memory.** The session reused 107,520 bytes (105 KiB) for the bit planes
and selector buffer in all 25 runs. The process high-water mark through
the final fold changed by 0.086 MiB from 1,024 to 4,096 in the displayed
sessions. The maximum across the five trials at each of those lengths
was 24.969 and 24.996 MiB respectively. The fixed buffer comes from
`CoInferenceSession::buffer_bytes()`. Linux reports RSS for the entire
process, including the public key, scratch space and allocator. It does
not isolate an individual Rust allocation.

**Opening and size.** The [session](../../crates/spliff-apps/src/co_inference.rs)
precommits a basis for the eight possible transitions. A first visit to
an ID populates a cached column. Later visits reuse it, which helps explain
the falling in-band cost. Each epoch folds the ordered selectors. Sealing
reads the public log and produces a single direct SPLF60 proof.
The weight projection `V = eq(r)ᵀ W` occurs after the epoch loop. A
separate release build logged entries to `flush_epoch`, `project_weights`
and [`DirectBits::open`](../../crates/spliff-prover/src/direct_bits.rs).
One additional verified session per length recorded 1, 1, 1, 1 and 4
flushes, **one projection and one opening each**. Only the uninstrumented
build supplied timings.
Sealing still processes the token log, so a single projection does not
imply constant total sealing work.

Proofs across all 25 runs occupied 46,687–46,769 bytes, below 90 KiB
(92,160 bytes). The proof shape and live witness allocation are fixed for
this checkpoint. The verifier also needs a reusable 6,186-byte model key
and a public statement of `40 + T + 2 × epochs` bytes. The statement
grows with T, both on the wire and in the prover. The complete message
including the statement is therefore **not constant size**.

| Tokens | Statement bytes | Proof + statement bytes | Session creation ms | Tok/s including creation |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 43 | 46,794 | 9.087 | 40 |
| 64 | 106 | 46,851 | 8.643 | 2,476 |
| 256 | 298 | 47,023 | 8.776 | 9,793 |
| 1,024 | 1,066 | 47,786 | 8.870 | 39,009 |
| 4,096 | 4,144 | 50,890 | 8.577 | 113,969 |

## What the receipt covers

The [in-tree loader](../../crates/spliff-apps/src/unsloth_gguf.rs) checks the
pinned `ud-q4km.pub` catalog and authenticates 13 complete layer-0 matrices
(8,454,144 bytes). The [session checkpoint](../../crates/spliff-apps/src/co_inference/model.rs)
uses 64 signed integer coefficients from those matrices. The first four
columns of the first four shared Q8_0 gate rows supply its router. For each
expert 0–3 it takes the first four columns of the first IQ4_XS gate and up
rows and the first column of the first four Q5_K down rows. The checkpoint
encodes them in 14 bits. UD-Q4_K_M is the mixed-format file variant.
The selected layer has no Q4_K expert blocks.

The benchmark checks the SHA-256 of these 64 little-endian `i16` values
against an independent unpacking of the GGUF bytes,
`4f97a271e104c411aaf2f8cedf9120ff4b774952d361eb4df5f939cd92990d4f`.
Both immutable shards at revision `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`
passed the [pinned SHA-256 checks](unsloth_qwen4_35b_q4km.md#files-and-keys).
Together they occupy 35,184,587,040 bytes (32.77 GiB).

The reduced model has width four, one layer, top-two routing and eight
possible token IDs. It uses its own embeddings and activation rules. These
numbers measure streaming proof overhead for that integer workload.
The full Qwen graph, attention, its floating-point router, dequantization
and actual text generation are outside the measurement.

## Measurement and verification

The [Rust example](../../crates/spliff-apps/examples/co_inference_4096.rs)
uses `Checkpoint::unsloth` as the session's `PrecommittedWeightBank` and
the compact profile. Each stream starts at ID 0 and cycles through 0–7.
The [driver](co_inference_4096.mjs) checks every log entry against the
expected output sequence 0, 6, 4, 4, 4, 7, 2, 4. Cycling exercises all
eight columns. The default CLI's single turn stays at ID 0 on this bank.

* Wall clocks cover each `push_token` call, including automatic folds,
  and any explicit partial flush. The in-band column subtracts the sum
  of the session's `EpochSummary.elapsed` values and divides by T. The
  total sidecar includes every fold exactly once. No timer overhead is
  subtracted. `seal()` starts with a closed epoch and includes serialization.
* Proved tok/s is `1000 × T / (total_sidecar_ms + seal_ms)`. The second
  table adds `CoInferenceSession::new`, which commits the basis for this
  session. Neither rate charges model loading, the external `bank.step`
  calls, verification or file I/O.
* Each process records its baseline after bank preparation and resets
  its own Linux RSS high-water mark via `/proc/self/clear_refs` mode 5.
  It reads `VmHWM` immediately before and after sealing. The main table
  reports the former. The CSV retains both and the exact buffer size.
* All 25 proofs passed the native reader. Each selected proof also passed
  in a fresh native process and in a zero-import Wasm instance, using
  only the pinned key, public log and proof. Each timed value is the
  median of seven accepted calls after initial verification. Each reader
  rejected a changed statement and 25 evenly spaced single-bit proof
  mutations per row, then accepted the restored proof. The CLI also
  verified all five selected proofs with the model key and again with
  `ud-q4km.pub`. Every proof had one direct column, `needs_replay() == false`
  and the expected token and epoch counts.

## Reproduction

Measured 2026-12-30 US Eastern on a shared Intel Core i9-12900 running
Linux 6.11.0-29-generic, rustc 1.100.0-nightly (0dfb098f3), Node 20.16.0.
The one-minute load was 1.98 before the sweep and 1.91 after it.
Node and all native children ran on the same logical CPU (8) with one
Rayon worker. LLVM disassembly confirmed SIMD128 instructions. The
[linker wrapper](co_inference_4096_ld.sh) keeps unused browser entropy
bindings out of the Wasm reader.

Run from the repository root on Linux with `wasm32-unknown-unknown`
installed. Set `MODEL` to the directory containing `UD-Q4_K_M/` and
`ud-q4km.pub` and choose an available logical CPU. The driver creates
a new results directory and writes CSV to stdout.

```sh
export RUSTC_WRAPPER= CARGO_TARGET_DIR="$PWD/target" CARGO_BUILD_JOBS=3
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export RUSTFLAGS="-Ctarget-cpu=native" RAYON_NUM_THREADS=1
bench=benchmarks/e2e
example=co_inference_4096
cargo build --release --locked -p spliff-apps --example "$example"
RUSTFLAGS="-C target-feature=+simd128 -C embed-bitcode=yes" \
  cargo rustc --release --locked -p spliff-apps --example "$example" \
  --target wasm32-unknown-unknown -- \
  -Clinker="$PWD/$bench/co_inference_4096_ld.sh" -Clinker-flavor=wasm-ld
work=$(mktemp -d "$CARGO_TARGET_DIR/coinf.XXXXXXXX")
taskset -c "${CPU:-8}" node --single-threaded "$bench/$example.mjs" \
  "$CARGO_TARGET_DIR/release/examples/$example" \
  "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/examples/$example.wasm" \
  "$MODEL" "$work/runs" > "$work/$example.csv"
cat "$work/$example.csv"
```

The timed session source had SHA-256
`5b6301fa992fe7744fbae4f51fbbbb375ca6025bf38fcfbbea7cad2f8a55b73d`.
The serialized model key matched
[`ud-submatrix.pub`](../../crates/spliff-apps/fixtures/qwen4/ud-submatrix.pub)
byte for byte. After the loader added that key check, a separate five-length
sweep passed both readers and all mutation checks. The tables retain the
original sweep. Randomized proof sampling changes the exact sizes, hashes
and timings on subsequent runs.
