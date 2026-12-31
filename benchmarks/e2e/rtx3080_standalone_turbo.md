# RTX 3080 standalone B4 proving at 65,536 inputs

SHA-256 took **2.837 s** per standalone proof, down from 9.303 s in the
same-day baseline. That is 23,104 compressions/s. The sub-second target
remains open. The first 1.896 s elapsed before recursive openings began.

## Standalone proofs

Each sample proves 65,536 independent inputs with 1,024 B4 columns and
`cpu+cuda`. SHA-256 counts one unpadded block compression with a fixed IV.
BLAKE3 counts a 64-byte message, SIMON-128 a block under the fixed key and
Keccak a complete Keccak-f[1600] permutation.

* **Baseline** uses the interpreted trace, host digit encoding, streamed
  byte stripes, CPU range prefix and original CUDA tail.
* **Resident** adds the digest-selected trace and the resident digit
  path, keeping the main PCS block at 2,048 rings. It is labeled `turbo`
  in the CSV.
* **Wide** integrates the concurrent adaptive PCS layout, with up to
  8,192 rings per block. The GPU sums up to four physical key tiles
  per logical block. This changes the proof layout and requires the
  matching verifier. The speedup column compares wide to baseline.

| Workload | Baseline ms | Resident ms | Wide ms | Speedup | Baseline inputs/s | Wide inputs/s | Wide verify ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SHA-256 | 9,302.707 | 4,158.390 | 2,836.504 | 3.28× | 7,045 | 23,104 | 86.855 |
| BLAKE3 | 8,271.155 | 3,650.257 | 2,422.288 | 3.41× | 7,923 | 27,055 | 79.287 |
| SIMON-128 | 7,785.762 | 3,238.119 | 2,062.338 | 3.78× | 8,417 | 31,778 | 53.584 |
| Keccak | 41,329.785 | 14,295.924 | 8,927.834 | 4.63× | 1,586 | 7,341 | 131.199 |

All twelve SPLF60 receipts decoded as standalone five-column receipts with
`ZeroAbortZk`, `needs_replay() == false` and `masks_transcript() == true`.
Each passed `VerifierKey::verify` and rejected 25 single-bit flips, one at
a time across the serialized receipt. Statement and relation files matched
byte for byte across builds for each workload. The [CSV](rtx3080_standalone_turbo.csv)
includes both BLAKE3 digests. Proofs use fresh randomness.

## Where the time went

| Workload | Trace and pack baseline → wide ms | Wide non-leaf range kernels ms | Largest wide range values buffer MiB | Total host → GPU baseline → wide GB |
| --- | ---: | ---: | ---: | ---: |
| SHA-256 | 69.167 → 0.739 | 163.65 | 930.4 | 3.576 → 1.016 |
| BLAKE3 | 118.140 → 0.602 | 141.53 | 839.1 | 2.951 → 0.890 |
| SIMON-128 | 8.147 → 0.308 | 119.59 | 715.4 | 2.918 → 0.858 |
| Keccak | 1,949.662 → 12.691 | 795.85 | 3,912.5 | 7.672 → 2.646 |

Trace and range figures are CUDA events. The range column sums timed prefix,
grid, reduction and bind kernels across layers. It excludes transfers,
host transcript work and untimed setup kernels. Before, large Keccak layers
fell back to the CPU, so the baseline range events cover only part of that
work. Buffer sizes include the compact coefficient values and restored ring
rows. They exclude digits, weights, maps and session scratch. Traffic sums
the instrumented proof phases. Wall times include device work and cannot be
added to the event totals.

For SHA-256 the first layer uploaded 207,819,520 bytes of checked i16
coefficients once and expanded them to 831,278,080 signed bytes on device.
Logical zeros and literal padding retain distinct encodings. Four rounds
bind before materializing the first folded E4 values. The two resident layouts
trade a smaller partial-evaluation download for a longer folded vector.

| First SHA-256 layer | 2,048-ring block | 8,192-ring block |
| --- | ---: | ---: |
| Partial kernel ms | 4.70 | 5.05 |
| Partial download bytes | 12,990,464 | 3,248,128 |
| Fold kernels ms | 4.21 | 4.56 |
| Fold download bytes including four-byte overflow flag | 262,148 | 1,048,580 |

The kernel times exclude readback. With wide blocks the initial W₀
commitment took 615 ms, the Gram and linear sumchecks took 170 and
659 ms, recursive openings took 778 ms and the terminal took 142 ms.
The openings include subsequent trees, range arguments, layer sumchecks
and host work. Peak host working set fell from 1,995 to 860 MiB.
The historical 9.85 s run used older relations and a different layout.

## Compact Stage 1 only

The compact benchmark uses its own wire layout and a flat projection.
It produces no standalone receipt. The measured interval includes the
trace, projection, B4 images, digest and fold.

| Workload | Baseline ms | Resident ms | Wide ms | Baseline inputs/s | Resident inputs/s | Wide inputs/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SHA-256 | 48.537 | 49.319 | 50.083 | 1,350,219 | 1,328,813 | 1,308,556 |
| BLAKE3 | 36.615 | 36.568 | 36.581 | 1,789,848 | 1,792,148 | 1,791,526 |
| SIMON-128 | 23.926 | 24.024 | 23.969 | 2,739,112 | 2,727,905 | 2,734,164 |
| Keccak | 96.466 | 96.928 | 96.633 | 679,372 | 676,132 | 678,198 |

## Method and reproduction

Native Windows, 2026-12-30. RTX 3080 10 GiB, driver 610.88, CUDA 13.1,
sm_80 PTX on sm_86, MSVC 14.44, Rust 1.100.0, eight Rayon threads.
Standalone values use one fresh process per case. The proving clock
includes serialization and excludes input generation, engine and key setup,
decoding, verification, tamper checks and disk I/O. Compact measurements
are medians of three timed runs after a warm-up. All timings used the GPU
benchmark lock. Differences of a few percent may reflect clocks or host load.

The updated builds include concurrent CPU dispatch and prover changes.
These measurements compare complete builds. All use `ZkStructuralZeroSkip`,
which can reveal access patterns and timing. The resident digit path leaves
constant-time mode on its prior implementation.

Use a native x64 developer shell with CUDA on PATH. Leave `SPLIFF_SREL_DIR`
unset for these application workloads. Changing that setting can substitute
the linked Keccak fixture, which uses 24 rows per permutation. The CUDA
parity tests check both versions, both SHA-256 and BLAKE3 IV policies,
and SIMON-128 against the interpreter, including virtual rows and padding.
All 38 CUDA library tests passed on the wide build, as did nine focused
host PCS and range tests. The separate CPU microbenchmark was skipped.

```powershell
$env:RUSTFLAGS = '-C target-cpu=native'
$env:RAYON_NUM_THREADS = '8'
$env:K = '1024'
$env:RUNS = '3'
cargo build --release --locked -p spliff-cuda --features spliff-apps --example standalone --example compact_stage1
$bin = '.\target\release\examples'
& "$bin\compact_stage1.exe"
$env:SPLIFF_FOLDED_TIMINGS = '1'
$env:SPLIFF_CUDA_TIMINGS = '1'
foreach ($case in 'sha256','blake3','simon128','keccak') {
    & "$bin\standalone.exe" cpu+cuda b4 $case 65536 "receipts\$case"
}
cargo test --release --locked -p spliff-cuda --features spliff-apps --lib -- --include-ignored --test-threads=1
cargo test --release --locked -p spliff-prover --lib -- pcs::layers::tests range::tests --test-threads=1
```
