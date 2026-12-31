# SPLIFF v0.3.0 on one TPU v5e

For 16,384 SHA-256 compression instances, the fastest replay width was
K = 256. The two TPU calls took **55.74 ms** together and the full
reduction took **92.01 ms**.

The [CSV](tpu_v5e_roofline.csv) records replay reductions and the PM60
Keccak measurements. SHA-256, BLAKE3 and SIMON standalone receipts from
the rank-five, two-column build are excluded. SHA-256 and BLAKE3 count compression
instances. SIMON counts 128-bit encryptions. Keccak counts full
24-round permutations using the 103,047-wire, single-row application
relation with 157,767 cone rows. The linked round fixture in `srel/keccak.srel` uses a different
layout and is excluded. The Keccak run used a rebuilt Rust library
after the application reduced the number of cone rows. The CSV records
the library, relation and engine hashes for each result.

## Calibration

One TPU v5e, 16,909,336,064 device bytes available to JAX, 24 host
vCPUs on an AMD EPYC 7B13, JAX and jaxlib 0.11.2, libtpu 0.0.50.
Each calibration is the median of 11 synchronized calls after two warmups.
The best measured rates were **349.47 INT8 TOPS** and **588.93 GB/s**,
88.86% and 71.91% of the 393.3 TOPS and 819 GB/s reference rates.

| INT8 matrix dimensions M × K × N | ms | TOPS |
| --- | ---: | ---: |
| 4,096 × 4,096 × 4,096 | 0.640 | 214.78 |
| 8,192 × 8,192 × 8,192 | 3.290 | 334.16 |
| 8,192 × 16,384 × 4,096 | 3.146 | 349.47 |
| 16,384 × 256 × 2,048 | 0.451 | 38.13 |

The streaming kernel bitwise-inverts uint32 buffers and counts one read
and one write. For 256, 512 and 1,024 MiB buffers it reached 509.73,
558.67 and 588.93 GB/s. The NTT-shaped dot in the last row writes eight
INT32 sums per input byte. In isolation its output alone is 128 MiB.
The combined program tiles across rings and columns so the compiler
can fuse reductions with the dots.

## Replay reductions

Each row passed the Rust CPU comparison of the ordered panel digest,
every signed Z entry and both prime residues of every folded image.
One dispatch runs the packed trace and scans the panels.
Rust hashes full panels in parallel, updates the chain in order and
binds a short tail separately. The second dispatch reads the saved trace
and computes Z and its commitment. Replay uses 256 projection rows and a
separate challenge per panel.

For a comparison with the earlier K = 1,024 measurements, SHA-256 wall
time went from 534.8 to 114.64 ms and BLAKE3 from 321.9 to 68.35 ms
at 16,384 instances. The old driver also packed and returned host witness
rows for proof generation inside that timer. The ratios therefore describe
the two implementations at their respective API boundaries. They cannot
isolate MXU speedup.

The device time is the median of five paired first and second dispatch
times after warmup. Wall time additionally includes product readback,
Rust binding, challenge upload and final readback. Both start with
device-resident packed inputs and a prepared public plan. Rates use
device time. Component times in the CSV use separate warmed launches,
so their sum can differ from the combined program.

| Workload | Instances | K | Device ms | Wall ms | Instances/s | TOPS | % measured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SHA-256 | 16,384 | 256 | 55.74 | 92.01 | 293,937 | 36.85 | 10.55% |
| SHA-256 | 16,384 | 1024 | 60.40 | 114.64 | 271,248 | 54.90 | 15.71% |
| SHA-256 | 65,536 | 256 | 216.88 | 350.92 | 302,176 | 37.03 | 10.59% |
| SHA-256 | 65,536 | 1024 | 225.61 | 406.48 | 290,486 | 53.89 | 15.42% |
| BLAKE3 | 16,384 | 256 | 41.02 | 68.00 | 399,381 | 36.53 | 10.45% |
| BLAKE3 | 16,384 | 1024 | 34.62 | 68.35 | 473,308 | 60.29 | 17.25% |
| BLAKE3 | 65,536 | 256 | 163.84 | 260.91 | 400,005 | 36.59 | 10.47% |
| BLAKE3 | 65,536 | 1024 | 139.13 | 263.02 | 471,041 | 60.00 | 17.17% |
| SIMON-128 | 16,384 | 256 | 29.70 | 55.65 | 551,726 | 49.10 | 14.05% |
| SIMON-128 | 16,384 | 1024 | 31.05 | 65.92 | 527,634 | 66.54 | 19.04% |
| SIMON-128 | 65,536 | 256 | 117.20 | 217.67 | 559,183 | 49.76 | 14.24% |
| SIMON-128 | 65,536 | 1024 | 127.00 | 254.65 | 516,025 | 65.07 | 18.62% |
| Keccak-f[1600] | 16,384 | 256 | 461.64 | 561.90 | 35,491 | 20.96 | 6.00% |
| Keccak-f[1600] | 16,384 | 1024 | 380.49 | 511.42 | 43,060 | 35.86 | 10.26% |
| Keccak-f[1600] | 65,536 | 256 | 1887.41 | 2276.34 | 34,723 | 20.50 | 5.87% |
| Keccak-f[1600] | 65,536 | 1024 | 1521.75 | 1996.97 | 43,066 | 35.87 | 10.26% |

## Standalone PM60

The Keccak rows use PM60 at K = 128. Peak memory in this experiment
measures device allocation through JAX, separate from host RSS.

## Memory and operation counts

| Workload | Wires | Packed 16k MiB | Packed 65k MiB | Process peak MiB |
| --- | ---: | ---: | ---: | ---: |
| SHA-256 | 20,562 | 40.2 | 160.6 | 655.9 |
| BLAKE3 | 16,090 | 31.4 | 125.7 | 695.9 |
| SIMON-128 | 15,457 | 30.2 | 120.8 | 635.5 |
| Keccak-f[1600] | 103,047 | 201.3 | 805.1 | 3,565.1 |

The packed size is the exact storage for one bit per wire and row.
For example, SHA-256 at 65,536 instances uses 160.6 MiB in this
representation. The uncompressed int8 witness alone would take
1,285.1 MiB. The process peak is JAX's
cumulative `peak_bytes_in_use` after both sizes, including separate
component launches. The CSV also gives XLA's first-executable estimate
of arguments, outputs and temporary bytes before aliasing in
`pass1_mib`. These figures have different scopes. The 512 MiB target
was exceeded. At 65,536 SHA-256 instances and K = 1,024 the replay
output alone includes 22 × 15 MiB of products in addition to the saved
trace and public plan.

TOPS counts two operations per INT8 multiply-accumulate at the explicit
JAX dot shapes. It includes the zero padding requested by the program
and excludes internal hardware padding. Per column and padded ring,
the two-prime transform contributes 2 × 256 × 2,048 operations and the
key contraction contributes 2 × 2 × 256 × 4 × 20. The count also
includes the full Gram square, projection and fold, plus the final
byte-plane key contraction for replay. Bitwise gates, modular arithmetic,
Rust and transfers do not add to the numerator. Percentages are effective
rates relative to the measured dot or the stated reference. They do
not measure MXU busy cycles. See [report.py](../../tpu/report.py)
for the formulas and checks.

## Reproduction

Build for a Linux TPU host with the versions above. From the repository
root, run the following in a shell with JAX configured for the TPU. Each
workload uses a fresh process. Keep the working directory private because
the fixture writes packed inputs and serialized proofs.

```sh
cargo build --release -p spliff-cli --lib --example tpu_fixture
root=$PWD
work=$(mktemp -d)
cp target/release/libspliff_ffi.so target/release/examples/tpu_fixture "$work/"
cp tpu/*.py "$work/"
ln -s "$root/srel" "$work/srel"
cd "$work"
export JAX_PLATFORMS=tpu
export RAYON_NUM_THREADS=$(nproc)
export OPENBLAS_NUM_THREADS=$RAYON_NUM_THREADS
python3 -B test_mxu.py
python3 -B probe.py
python3 -Bu roofline.py > calibration.jsonl
for name in sha256 blake3 simon128 keccak
do
    SPLIFF_FOLDED_TIMINGS=1 python3 -Bu benchmark.py --output measured.jsonl \
        --cases "$name:16384" "$name:65536"
done
python3 -B report.py calibration.jsonl measured.jsonl tpu_v5e_roofline.csv
```
