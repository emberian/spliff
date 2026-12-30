# Composite proving

The [v0.3 end-to-end suite](../e2e/README.md) measures standalone receipts.
Its [SHA-256 trials](../e2e/all_silicon_coexecution.csv) time the entire
prover and independently verify every receipt. The standalone path splits
trace panels in advance among devices that implement `shared_engine`.
The separate `composite` example measures the dynamic panel scheduler
and a replay-bound opening. Its times and panel splits apply only to that path.

Use `--engine composite` for CPU plus the detected accelerators. The default
prefers CUDA on NVIDIA, selects Metal on macOS and otherwise tries Vulkan.
An explicit device list makes missing drivers an error. For example, on
Linux with a compatible IRON environment and Vulkan shader compiler, run

```sh
export SPLIFF_XDNA2_PYTHON="$VIRTUAL_ENV/bin/python"
unset SPLIFF_SREL_DIR
cargo build --release --locked -p spliff-cli --bin spliff --example composite
target/release/spliff hashes sha256 --rows 65536 --engine cpu+vulkan+xdna2 \
  --srel sha.srel --statement sha.pub --out sha.splf
target/release/spliff verify sha.srel sha.pub sha.splf
```

The same CLI accepts `cpu+cuda`, `cpu+metal`, `cpu+vulkan`, `cpu+xdna2` and
accelerator-only lists. Choose one API per physical GPU. Set
`RAYON_NUM_THREADS` to the available thread budget. The shared scheduler
subtracts one CPU worker per accelerator feeder, with at least one CPU
worker when requested. `SPLIFF_CPU_WORKERS` overrides the CPU count for
the composite. The Linux affinity helper stays inside the caller's mask.

## Dynamic scheduler on compact SHA-256

The [v2 replay trials](sha64k-replay-v2.csv) use 65,536 rows, 20,562
wires and 171 panels. Each arm produced a replay-bound opening and passed
independent CPU checks. The table gives warm medians of five alternating
pairs after one discarded pair. The timer includes the PM60 opening.
The CPU reference and verification run outside it. Use the
[standalone measurements](../e2e/all_silicon_coexecution.csv) for the
cost of proving with a public verification key alone.

| Platform | Baseline | Candidate | Baseline ms | Candidate ms | Candidate wins |
| --- | --- | --- | ---: | ---: | ---: |
| rx6750xt-i9-12900 | Vulkan | CPU + Vulkan | 237.275 | 256.314 | 0/5 |
| ryzen-ai9-zen5-890m-xdna2 | CPU | CPU + Vulkan | 3,172.020 | 572.018 | 5/5 |
| ryzen-ai9-zen5-890m-xdna2 | CPU + Vulkan | CPU + Vulkan + XDNA 2 | 573.842 | 578.880 | 1/5 |

With a 22-thread budget the discrete Radeon took 169 panels and the CPU
took two in all five composite runs. With three isolated Zen 5 cores at
4 GHz, XDNA 2 completed four, four, four, three and three panels. The
median paired cost of adding the NPU was 18.750 ms. The worker budget
also changed because each enabled device reserves a feeder.

To reproduce with the bundled relation, unset `SPLIFF_SREL_DIR` and run
`composite vulkan cpu+vulkan 65536 5` on the discrete Radeon. Run
`composite cpu cpu+vulkan 65536 5` and
`composite cpu+vulkan cpu+vulkan+xdna2 65536 5` on the integrated system.

## Historical replay-bound measurements

The historical compact and emitted results below used SPLF60 v1. They
require the matching source snapshot and independent replay. The v1
37,207-byte sample had SHA-256
`b59866afc83440486e049dc1be3ad8062975cb475b1797ccb2de7da4891ddf5c`.
Its compact relation had SHA-256
`fdc71ab8130de5452445bc80b10675f8c4952cc80df319db02f40b86e1da6d2f`.

## What is deterministic

All devices use the same table session, absolute panel indices and
per-panel challenges. The work cursor uses compare-and-exchange. The
current reorder window ranges from 128 to 512 panels based on worker count and
latency estimates. Each worker updates its estimate with 25% weight on
the latest batch. Workers taking more than twice the fastest estimate
yield the first panel. They share half the time the fastest worker would
need to finish the unclaimed panels. Each slow worker limits its batch
to its share, counting peers still in flight and excluding retired peers.
These estimates cannot guarantee a speedup. Device setup, shared memory
bandwidth, power limits, thermal throttling and in-flight work matter.

Workers return signed additive folds and pieces of the canonical keyed
BLAKE3 stream. Interior GPU groups return aligned 64-chunk subtrees.
The reducer joins split chunks and consumes the fragments in increasing
panel order, including any short last panel. This preserves the digest,
folded integer vector and B4 images. The final PM60 opening deliberately
uses fresh blinding randomness. Its bytes and size can vary between runs.

The dynamic scheduler example requires an independently computed replay binding.
The verifier checks the opening relative to that reference. This alone
does not establish the semantics of all upstream rows. Use `--replay` with
the original workload, inputs, row count and privacy mode. Use `spliff verify` for standalone direct and folded receipts.

## XDNA 2

The Linux x86-64 worker needs AVX-512BW, access to `/dev/accel/accel0`,
writable tmpfs at `/dev/shm`, and Python with NumPy, IRON GEMM and HRX.
The bundled Python child compiles or reuses one eight-column
256 × 16,384 × 256 image. It lives as long as the engine. Two unnamed
shared slots occupy 16.5 MiB in total. Pipe messages are one-byte slot
IDs. Rust packs the next pair of inputs while the device processes the
previous pair. HRX still copies between shared memory and its tensors.

For each assigned panel the host renders the trace and computes B4 in
parallel with the NPU products. Bin1 uses the signed difference of the
two projection masks. Gram retains binary operands. The CPU feeder folds packed columns
locally, avoiding the old diagonal GEMM expansion. The advertised INT8 peak
is not a measurement of these products. The witness traffic estimate
excludes expanded HRX staging and reduction buffers.

For routed Qwen inputs the optional W4A8 hook computes 512-coordinate
partials per 64 KiB weight page, validates the final sum against Q4ROWS01
and supplies intermediate carries. It expects low-nibble-first signed
weights and offset-binary activations. The tests cover a synthetic paged
stream and real HRX signed products. A complete private checkpoint run
remains unmeasured. The CLI enforces the signed table fold capacity
before starting Stage 1.

## Compact SHA-64K

The [compact trials](sha64k-compact.csv) use the default Rust SHA lowering
with `SPLIFF_SREL_DIR` unset. It commits 20,562 wires per row, with 171
panels for 65,536 rows. Its Stage 1 digest was
`7bd2f6a4e9626238ff700188490f35d527c0d966464d16bd8e7f5aa8dda19ca7`.
Use the paired commands below without the directory override to measure
this circuit. Each row reports five alternating warm pairs, with
independent input replay outside the prover timer.

| Host | Baseline | Shared workers | Baseline ms | Composite ms | Speedup |
| --- | --- | --- | ---: | ---: | ---: |
| ryzen-ai9-zen5-890m-xdna2 | AVX-512 | 18 CPU + Vulkan + HRX | 1319.353 | 731.310 | 1.80× |
| rx6750xt-i9-12900 | Vulkan | 21 CPU + Vulkan | 677.917 | 472.210 | 1.44× |

The ThinkPad assigned 112–114 panels to AVX-512, 51–53 to Vulkan and
5–6 to HRX. In a [separate five-pair run](xdna2.csv) against CPU + Vulkan,
the three devices won three pairs. Medians were 657.327 ms with the NPU
and 723.725 ms without. Individual paired differences ranged from a
22.512 ms regression to a 77.971 ms gain, with a median gain of only
0.625 ms. The NPU did useful work, but the data do not establish a
reliable incremental speedup. The second run used the default worker
budget in both cases, so it trades a CPU worker for the extra feeder.
The compact prover time is below the historical 1,052 and 2,488 ms thresholds. Both the
circuit and verification model have changed since those measurements.

## Emitted SHA-64K

The [emitted trials](sha64k.csv) use the emitted SHA-256 relation with
64,260 wires, 65,536 rows, 512 panels and constant-time mode. For
reproduction the SHA-256 of `sha256.srel` was
`6532dc8b4cca28f1e89bfd108231abfe41222434d9a5f720460dada13302aba9`.
The expected Stage 1 digest was
`d0d62342326c945e256b63c56c9c0d684c8e337de8ca1c0ff7ca718dd811f95b`.
In the source snapshot set
`SPLIFF_SREL_DIR="$PWD/emitted-64260"` for this comparison. Check the hash first, since the Lean emitter has
subsequently adopted the compact layout. The Rust-generated relation can have
a different layout.

Build in a slot, then take the machine's benchmark lock. For example,
on the Linux hosts with the above environment, run the applicable pair.

```sh
flock /tmp/spliff-host-bench.lock target/release/examples/composite cpu cpu+vulkan+xdna2 65536 5
flock /tmp/spliff-host-bench.lock target/release/examples/composite vulkan cpu+vulkan 65536 5
```

For the Windows pair run `composite.exe cuda cpu+cuda 65536 5` under
the host GPU lock. Compile PTX for sm_86 with the matching Rust source.
For a Mac smoke run use
`target/release/examples/composite metal cpu+metal 65536 1` under the host lock.

The harness prepares inputs, the verifier key, engines and a separate CPU
reference first. It discards one warm-up pair and alternates measurement
order. Stage 1 is elapsed wall time. Prover time includes Stage 1 and
the replay-bound PM60 opening. Initialization, independent CPU replay
and verification are outside the timer. Each result must match the CPU
digest, folded Z and both commitment images, fit below 42,000 bytes,
verify against the CPU reference and reject a changed statement and
a flipped proof bit.

| Host | Baseline | Shared workers | Pairs | Baseline ms | Composite ms |
| --- | --- | --- | ---: | ---: | ---: |
| ryzen-ai9-zen5-890m-xdna2 | AVX-512 | 18 CPU + Vulkan + HRX | 5 | 4002.404 | 2436.441 |
| rx6750xt-i9-12900 | Vulkan | 21 CPU + Vulkan | 5 | 1369.580 | 949.933 |
| rtx3080 | CUDA | 15 CPU + CUDA | 5 | 386.091 | 441.755 |
| m2-max | Metal hybrid | CPU + Metal | 1 | 14374.179 | 5675.519 |

Times are warm medians. The Linux process masks were CPUs 0–19 on
ryzen-ai9-zen5-890m-xdna2 and 0–21 on rx6750xt-i9-12900. On rtx3080 the native Windows run used CUDA
13.1, a 16-thread budget and an RTX 3080. The CPU completed 20–26 panels
per measured run. CUDA alone was faster. Use `--engine cuda` there for
this workload. The Mac row is a single functional comparison
on an interactive laptop. Its original Metal engine already shares work
with CPU threads, so the native panel split is left blank. This sample
is insufficient for a speed claim. The earlier Linux v5 and v8 timings
use different circuits and proof formats. These measurements cannot
establish a historical record against them.

For the emitted circuit Linux and Mac used the initial 256-panel window
cap and waited for a latency update at the tail. The last CUDA run used the revised
512-panel cap with retirement of ineligible workers. A previous 256-cap
CUDA trial also lost to CUDA alone. The compact Linux runs use the
revised scheduler. The Mac timing slot and the Windows CPU were busy
during the compact follow-up, so only Linux has paired compact results. Device assignment is dynamic.
These are within-host comparisons. The shared benchmark lock does not
exclude other users or OS activity.
