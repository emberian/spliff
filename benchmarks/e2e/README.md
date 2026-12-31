# Standalone proving and verification

The current measurements are the [RX 6750 XT samples](rx6750xt_standalone.md)
of 15 workloads, the [general RV64IM guests](rx6750xt_rv64im.md) on the
same host and [two contract proofs](i9_12900_contracts.md) on its CPU.
All three use receipts with the LogUp leaf. The records below it are
earlier unless they say otherwise.

The [full Qwen4 greedy generation proof](qwen4_proof.md) connects token
embeddings, PLE, all 40 decoder layers and the vocabulary argmax. Its
52-byte example statement contains the model root and token IDs. The
receipt discloses the active expert addresses. See the [integer reference
and page openings](qwen4_full_reference.md) for model and rounding details.

[Qwen4-35B-A3B](qwen4_35b_real.md) separates the 40-layer CPU replay
from the [standalone measurements](qwen4_35b_real.csv) for authenticated
expert projections, router decisions and vocabulary comparisons.

The [Unsloth GGUF benchmark](unsloth_qwen4_35b_q4km.md) uses the
unmodified community UD-Q4_K_M weights. Its [CSV](unsloth_qwen4_35b_q4km.csv)
records all 80 layer receipts, the routing receipt and two direct runs.
The public inputs cover two tokens. Floating-point transitions are external.

The [integer Qwen4 block benchmark](qwen4_blocks.md) proves all 40 layers
for each supplied token in one folded receipt, with standalone native and
Wasm readers and authenticated full-width matrix openings.

The [Google Colaboratory A100 comparison](a100_gpu_qwen4_35b.md) measures llama.cpp
decode and prefill, CUDA dense local checks through 4,096 inputs, and
standalone integer MoE receipts for one and 64 inputs. Its [CSV](a100_gpu_qwen4_35b.csv)
includes the individual timings and CUDA breakdowns.

The [streaming co-inference benchmark](co_inference_4096.md) uses 64
authenticated integer coefficients from the same GGUF pair in a reduced
MoE checkpoint. Its [CSV](co_inference_4096.csv) covers 1–4,096 tokens,
epoch folds, memory, sealing and one-core native and Wasm verification.

The [RV64IM SSA comparison](rv64im_ssa.md) covers all eight guests,
including new ChaCha20 and IPv4 images. It reports active widths and
K=128 padding separately and includes alternate compiler builds.

The earlier [compact RV64IM measurements](rv64im_compact.md) cover four general
instruction traces, the Fibonacci loop and a compiled BLAKE3 rollup.
All [18 CPU runs](rv64im_compact.csv) used fewer than 100 committed bits
per instruction. The [driver](rv64im_v03.py) checks the serialized panel
counts, runs standalone verification on one CPU and optionally mutates
25 bits per receipt, one at a time. The [earlier results](rv64im_v03.csv)
use a different layout.

The [co-SPLIFF experiment](co_spliff.md) has its own [CSV](co_spliff.csv)
and timing conventions. The SIMON128/128 circuit and shielded transfer
return shared traces to the input owner for folded proofs. Separate hash traces and Gram folds measure communication without a receipt.

The [workloads](workloads_e2e.csv), [paired SHA-256 trials](all_silicon_coexecution.csv)
and [verifier profiles](verifier_profiles.csv) use the v0.3.0 workspace
exported on 2026-12-30 at 12:15 EST with the bundled SREL files. These
measurements predate the resident device implementation. They require
SPLF60 v2 with
`needs_replay() == false` and acceptance by an unbound verification key
reconstructed from the serialized relation.

The [standalone SHA and mainnet runs](l1_blocks_and_gpu_folded.csv)
use the later resident CUDA implementation. Their [measurement notes](l1_blocks_and_gpu_folded.md)
describe the one-core verifier and the scope of the application statements.

The [48-table Solana slot proofs](solana_fullstack_v03.md) include
Ed25519, FastFinal pairing verification, journal updates and one sBPFv3
transfer per recording. Their [CSV](solana_fullstack_v03.csv) gives CPU
proving, peak memory, proof size and one-core native and Wasm results.

## Universal PCS and a single terminal column

[Paired measurements](pcs_compact_leaf.csv) use the same serialized
relation and statement within each pair. For SHA-256 with 65,536 rows
the new receipt is 147,854 bytes, down 14,743 bytes. The one-core native
median went from 40.34 to 34.71 ms and SIMD128 Wasm from 132.13 to
99.80 ms. Proving took 15.50 s versus 14.95 s in these single runs.
Neither the 75 KiB nor the 3.5 ms target was reached.

| SHA-256, 65,536 rows | Before, bytes | After, bytes |
| --- | ---: | ---: |
| Terminal response with lift and hints | 70,441 | 44,562 |
| PCS roots | 52,224 | 67,584 |
| Sumcheck messages including explicit partials | 19,320 | 26,040 |
| Header, terminal roots, ties and remaining fields | 20,612 | 9,668 |
| Total | 162,597 | 147,854 |

The v3 transcript uses a fixed public inner matrix. Relation digests still
bind the folded and terminal transcripts and determine the terminal key.
On native builds with `std`, one process shares the matrix and its spectra.
A four-relation run measured 28.92 ms on the first access including
spectra and 50–210 ns on each subsequent access. Wasm caches the same
matrix per prepared verifier. The verifier retains the earlier transcripts
and their per-relation keys.

The joint W0 commitment directly binds the stage-one Z input. No
challenge separated those two commitments. In the recursive layers
the partial evaluations must be bound before the quinary challenge,
and the next witness depends on that challenge. Both bindings remain.
At the 1,024-ring boundary, eight 128-ring column images replace the
last two tree roots. This adds six roots there and saves one at W0.
The column images precede the parent sumcheck. The prover then sends
eight partial evaluations, which must reproduce the parent claim.
Fresh quinary polynomials fold data, low digits, images and partials.
The verifier derives the folded image, including the weighted rounding
offset, and checks one terminal opening. This experimental extension
has no separate multi-column extraction or hiding proof in this tree.

For a coefficient bound of 16,384 the worst-case folded bound is
`8 × 64 × 2 × 16,384 = 2^24`. The sampler checks the full squared
secret norm including the bank and error. The verifier checks the
response and reconstructed error against the profile bound. The
ZeroAbortZk response encodes 128 data rings, 24 low-digit rings and
26 bank rings. At k = 29, the Rice stream alone needs at least
`178 × 64 × 30 / 8 = 42,720` bytes. The other profiles retain their
own bank widths and sampler parameters.

The workloads use the application snapshot at `2a90850`, including the
deterministic single-record signature test fixtures and the SHA-256
RV64IM guest. The earlier comparison below used different application
revisions. Proving uses eight Rayon threads in a fresh process on a
shared AMD EPYC Milan host with Rust 1.99.1 in release mode.
The CSV reports one serialized proof per side and warm verification
medians in milliseconds. Both verifiers run pinned to one logical CPU,
with native Rayon limited to one worker and Node 26.13.0 in single-threaded
mode. The two trial-count columns give the number of timed calls.
The 31-call runs followed one valid verification. The shorter runs
followed a valid verification and two warm-ups. Each new receipt
rejected 25 evenly spaced single-bit mutations and a changed statement
in both implementations. Load and random response sampling can change
timings and exact byte counts.

## Earlier compact PCS schedule

[Paired CPU measurements](pcs_compact_leaf_v2.csv) compare the original and
compact schedules in one v0.3.0 snapshot with 1,024 tensor projection rows,
a rank-12 inner key and the same terminal parameters. The relation and
statement bytes match within every pair. All 11 workloads use standalone
tag 4. Each signature workload uses one signature. RV64IM runs the SHA-256
guest. The delegation workload uses a 16-of-24 committee.

The final 472-ring leaf has 256 witness rings, 192 commitment digit rings
and 24 low root rings. The terminal appends another 24 low root rings and
folds two columns into **one** response. For SHA-256 at 65,536 rows the
original receipt has 176,412 bytes, of which 70,504 are the response
including the lift and hints. The remaining 105,908 bytes alone exceed
75 KiB.

A one-block fold of 480 rings would keep a 512-ring witness, 48 commitment
digits, 16 alignment rings and 24 low root rings, for 600 rings total.
Two or more blocks require at least 96 commitment digits before counting
the witness. The cutoff remains 480. The compact schedule instead changes
the preceding steps from `1592 → 1080 → 920 → 472` to
`1592 → 1024 → 472`. With five to seven live blocks, one unused block
index across the 48 commitment planes holds both 24-ring low parts.
The tree check still treats those positions as zero. Narrow tables also
pack adjacent panels into unused stage-one key columns. A nonzero joint
stage-one digest selects the new transcript. Zero digests select the prior
schedule with the same tensor parameters.

Measurements used Linux x86-64, an AMD EPYC Milan CPU and rustc 1.99.1
in release mode. Proving times are individual runs with eight Rayon
threads on a shared machine. They include proof serialization. The compact
prover uses AVX2 for short integer fold products and reduces the partial
evaluations once per output limb. [Native verification](native.rs) ran
with one thread pinned to a single logical CPU, 20 warm-ups and 200 timed
calls per receipt. Times in the CSV are medians in milliseconds. Key
construction and fixture I/O are excluded. Response sampling can change
the exact byte count across runs.

Both schedules passed native and SIMD128 Wasm checks for the original
receipt, 25 single-bit mutations and a changed statement per workload.
The full `wasm` ABI consumes the serialized relation. The separate
`wasm-folded` ABI requires an independent replay binding.

## SHA-256 at 65,536 rows

The full proof took about 66 seconds on the i9 and 154 seconds on
three isolated Zen 5 cores. On the i9, CPU + Vulkan won two of the
five pairs. The two medians differ by 0.06%. On Zen 5, all three
medians fall within 0.17% of each other. Neither comparison establishes
a consistent speedup. The separate [dynamic scheduler comparison](../composite/sha64k-replay-v2.csv)
times a replay-bound opening with a different accelerator boundary.

| Platform | Requested engines | Median prove ms | Median proof bytes | Median verify ms | CPU / Vulkan / NPU trace panels |
| --- | --- | ---: | ---: | ---: | ---: |
| rx6750xt-i9-12900 | Vulkan | 65,895.880 | 176,365 | 20.672 | 0 / 171 / 0 |
| rx6750xt-i9-12900 | CPU + Vulkan | 65,938.351 | 176,359 | 17.967 | 105 / 66 / 0 |
| ryzen-ai9-zen5-890m-xdna2 | CPU | 153,842.325 | 176,376 | 16.882 | 171 / 0 / 0 |
| ryzen-ai9-zen5-890m-xdna2 | CPU + Vulkan | 153,916.738 | 176,384 | 16.889 | 22 / 149 / 0 |
| ryzen-ai9-zen5-890m-xdna2 | CPU + Vulkan + XDNA 2 | 154,092.137 | 176,371 | 16.889 | 11 / 160 / 0 |

Each column is an independent median over five warm rounds.
The i9 used CPUs 0–21. Its first set overlapped other jobs, so the CSV
uses a new uninterrupted set with 0.99–1.32% mean background CPU per arm.
On Zen 5, four rounds finished before a timeout. The fifth comes from
a separately warmed run, using the round with the same engine order
as the interrupted one. The original run
and round identifiers appear in `run` and `run_trial`. Zen 5 used
CPUs 1–3 with the three Rayon workers spread across those cores and the
SMT siblings idle. Busy-frequency samples were 4,000 MHz throughout.
Other cores shared memory bandwidth and the package power budget.

For Linux, `load1` is the one-minute load immediately before proving.
This includes preceding proofs. Where available, `cpu_busy_before_pct`
measures whole-host CPU activity in the preceding three seconds and
`background_cpu_pct` estimates activity outside the benchmark during
the run from CPU tick deltas. Blanks mean unavailable or too short to
sample. On the i9 we require less than 5% prior CPU use for workloads,
and at most 5% mean background CPU activity when sampled. Both members
of an i9 pair must meet the background cutoff. A selected engine list
does not imply every device ran a kernel.

## What the clocks cover

* **Total prove** starts immediately before `try_prove_relation_with_profile`
  and stops when it returns serialized proof bytes. It includes the prover's
  key construction, trace production, commitments, sumchecks and opening.
  Device initialization, application input construction, independent key
  preparation, verification and file I/O are outside this interval.
* **Stage 1** runs from the start of packed witness construction through
  absorption of the combined commitment `folded/u-0`, just before the Gram
  sumcheck. Direct proofs have no such interval. The trace panel counts
  are per engine at the physical packing width. For SHA-256, 20,562 wires
  pack three rows per column, 128 columns per trace panel, or 171 panels
  for 65,536 rows. The shared proof layout itself uses 512 groups of 128
  rows. The two counts answer different questions.
* **Standalone verification** in the proving tables is the median of five
  successful warm calls to `vk.verify(&stmt, &proof)` on the proving host.
  Each process first accepts the proof and rejects a changed statement.
  These timings use the host's proving thread budget. For one-core timings
  use [verifier_profiles.csv](verifier_profiles.csv).
* **Peak RSS** is the process high-water mark through return from proving,
  including input construction, resident keys, libraries and device runtime.
  Each workload starts a fresh process. Linux reads VmHWM and Windows reads
  PeakWorkingSetSize. Device-local memory and child processes are excluded.

The earlier snapshot uses `trace_table` for accelerator work. The CPU runs
the remainder of the shared proof. A direct proof bypasses the selected
device. A failed accelerated trace can fall back to the host, so the driver
flags fallback and discards its proposed panel counts. The separate
`prove_table_fused` scheduler uses a different transcript and opening.
Only that scheduler implements XDNA 2 panel work in this snapshot. Device
initialization alone earns zero completed panels.

## Build the drivers

Use an exported source tree with no Git metadata. Run from its root with
Cargo.lock, crates, srel, apps/solana-slot/epoch-1117.bin, benchmarks and
scripts/bench_wasm_verify.mjs present. The preparation script adds two
examples and timing probes to this scratch tree. Run it once per fresh
export. Leave SPLIFF_SREL_DIR unset.

```sh
python3 -B benchmarks/e2e/prepare.py
cargo build --locked --release -j6 -p spliff-cli --example native --example e2e --example composite
CARGO_PROFILE_RELEASE_LTO=fat \
RUSTFLAGS="-C target-feature=+simd128 -C opt-level=3 -C lto=fat -C codegen-units=1 -C embed-bitcode=yes -C strip=symbols" \
cargo rustc -p spliff-verify --locked --no-default-features --features wasm \
  --release --target wasm32-unknown-unknown --lib --crate-type=cdylib
```

Linux uses the release profile, RADV and glslc. The x86 builds used rustc
1.100.0-nightly on the i9 and 1.98.0-nightly on Zen 5. On Windows, use the
native MSVC toolchain, Rust 1.100.0 and CUDA 13.1. Compile
`crates/spliff-cuda/kernels/ampere.cu` with
`nvcc.exe -allow-unsupported-compiler --ptx -arch=sm_86 -O3`, set
`SPLIFF_CUDA_PTX` to the PTX file, set `SPLIFF_DISABLE_VULKAN=1`, and use
`RUSTFLAGS=-C target-cpu=native`, `CARGO_PROFILE_RELEASE_LTO=off` and
`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`. The M2 Max ran just the verification
drivers, with the native one linked to existing release libraries.

## One-core verifier matrix

Generate fixtures once on a prover and copy the same five directories and
Wasm module to the verification machines. The AND relation is the 44-row
terminal profile test. The adder uses 19 tables of 40 rows each from the
standalone two-column test. Each new generation uses fresh prover
randomness. Proof sizes and hashes can vary.

```sh
mkdir fixtures
export RAYON_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for c in 'compact 44' 'zero 44' 'stat72 44' 'shielded 1' 'adder19 40'
do
  FIXTURES=fixtures target/release/examples/e2e $c 1 cpu
done
cp target/wasm32-unknown-unknown/release/spliff_verify.wasm .
set -- fixtures/compact fixtures/zero fixtures/stat72 fixtures/shielded fixtures/adder19
target/release/examples/native "$@"
node --single-threaded benchmarks/e2e/wasm.mjs spliff_verify.wasm "$@"
```

Zen 5 used CPU 2 at a measured 4,000 MHz with its SMT sibling idle.
The i9 used `taskset -c 0`. macOS used `taskpolicy -t 0 -l 0` with one
verification thread. Physical P-core placement and exclusive access on
the M2 Max were unconfirmed. The one-minute load is recorded at startup.

All cases check the original proof, 25 evenly spaced single-bit mutations
and a changed statement before 20 warm-ups and 200 timed verifications.
Median averages sorted samples 100 and 101. P95 is sorted sample 190.
Wasm uses the full `wasm` library ABI, unshared memory, resident inputs
and zero imports. The SIMD module has SHA-256
`a03f2df96feb388a7996b9eb95a41b15837031e1ef57651d9929e60dc9f980fc`.
Its 344,620 bytes exceed the 49,152-byte size target.

## Proving commands

`e2e CASE N ROUNDS ENGINE... [--privacy MODE]` prints one JSON object per
proof. The default `structural` policy permits witness-dependent timing
and cache accesses. Pass `--privacy constant-time` to use dense execution.
The driver records the policy and checks transcript masking with
`verify_hiding` before timing ordinary verification. For comparisons, use
the same policy for both runs.

With five rounds, exclude round zero from analysis. The driver rotates the
starting order each round. With one round it runs a single proof. Use one process per
workload. The Linux examples below assume exclusive access to the devices.
Set `SPLIFF_XDNA2_PYTHON` to a Python interpreter with NumPy, IRON and HRX
for the three-device configuration.

```sh
b=target/release/examples/e2e
RAYON_NUM_THREADS=22 "$b" sha256 65536 5 vulkan cpu+vulkan
RAYON_NUM_THREADS=3 "$b" sha256 65536 5 cpu cpu+vulkan cpu+vulkan+xdna2
RAYON_NUM_THREADS=16 "$b" sha256 65536 5 cuda cpu+cuda
for c in 'shielded 1' 'delegation 1' 'adder19 40' 'fibonacci 34'
do
  "$b" $c 1 cpu
done
for h in sha256 blake3
do
  for n in 16384 65536; do "$b" "$h" "$n" 1 "$ENGINE"; done
done
for guest in rv_sha256 mul_chain50
do
  for n in 1024 7000 65536; do "$b" "$guest" "$n" 1 "$ENGINE"; done
done
for sig in ml-dsa-44 leanxmss-blake3 slh-dsa-64
do
  "$b" "$sig" 1 1 "$ENGINE"
done
```

The delegation case uses one 16-of-24 committee. The Fibonacci guest runs
34 retirements. Signature cases measure one signature each, including all
compression or arithmetic rows. ML-DSA-44 uses the built-in deterministic
benchmark input. Supply the public binary batches described by
[the applications guide](../../crates/spliff-apps/README.md) under `batch/`.
The full input files used here have the following SHA-256 digests.

| Batch | SHA-256 |
| --- | --- |
| leanxmss-blake3.batch | `ba4ba3973dc28680447f31176c01629f37097391fe6479c53b4b2106ea0f3915` |
| slh-dsa-64.batch | `ff2a6020f5b9e7bcbcc082aef1473c51240ed1f79f3fb8e2e823c4cd6e2e5889` |

For a separate CUDA trace-width experiment, create an empty file named
`cuda-trace-1024` in the **fresh export** before running `prepare.py`.
Use only the single `cuda` engine there. The optional patch dispatches
1,024-column physical trace panels, skips scratch space for unused
virtual rows, and rejects host fallback. The shared standalone protocol
still caps its own K at 128. The CUDA compact K=1,024 microbenchmark
produces a folded table without a standalone receipt.

## Ratchet scope

`python3 -B benchmarks/e2e/check.py` computes the three direct-profile
latency bounds from the slowest platform and case medians, rounded up
to whole microseconds. Check this measured subset with
`spliff ratchet check benchmarks/e2e/verifier_limits.json`.
The verifier subset excludes proof sizes, binary size, folded-workload
verification and proving throughput. The standalone workloads exceed
several separate limits. The i9 SHA-256 proof at 65,536 rows measured
176,374 bytes against 43,008. Its RV64IM SHA-256 guest at 65,536
retirements measured 250,281 bytes against 53,248. Those limits remain
unchanged.

The 2026-12-30 sweep covers 17 workloads on each Linux platform and
five verifier cases on three platforms in both runtimes. The Windows
CUDA builds completed, but the host did not sustain three consecutive
samples below 10% CPU with GPU utilization at most 3% during the
timed run attempts. The RTX 3080 workload, paired and trace-width
rows are absent. The later resident CUDA measurements above use a
different build and a shared machine.

Run `python3 -B benchmarks/e2e/check.py --complete` to check measurement
fields and require the entire platform matrix, including five complete
rounds per host and the CUDA trace-width suite. A missing run fails this
coverage check independently of the verifier latency ratchet.
