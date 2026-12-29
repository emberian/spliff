# CUDA Tensor Cores

## Ampere compact prover

**NVIDIA GeForce RTX 3080 (10 GB GDDR6X, Ampere SM 86, CUDA 13.1)**

The [Ampere backend](ampere/) implements both SPLIFF and FastBool on the
[Linux compact v4 wire](../linux-avx512-vulkan-xdna2/README.md). It shares
the circuit definitions, transcript, reverse program, ring equations and
terminal checks with that implementation. Its proofs use four degree-32
image polynomials over the native field, or 128 coefficients. The
[original CUDA compact v4](#original-cuda-compact-proofs) uses a different
field and dual-CRT B4. Keep the two sets of executables and proofs separate.

### Measurements

The card was in the PCIe Gen 3 x16 slot of an i7-10700KF host. During
the timed run `nvidia-smi` reported link width 16 and generation 3.

**SHA-256 64K, SPLIFF, K=1024** took **53.37 ms** per proof at the
median, or **1,227,868 records/s**. The proof was 84,912 bytes and the
CPU verifier took 8.08 ms. The seven wall times ranged from 52.15 to
59.50 ms. All seven proofs cleared one million records/s.

There are 27,136 witness bits per SHA-256 record. The 65,536 records
occupy 1,778,384,896 live bits and 1,811,939,328 bits after padding to
whole blocks at K=1024. Those counts give **33.32 Gbit/s live** and
**33.95 Gbit/s padded**. A rate of 30 Gbit/s on the padded count
corresponds to 60.40 ms, and all seven proofs finished sooner. A single
read of the 226.49 MB buffer at 760 GB/s would take 0.30 ms. The prover
also writes the trace, contracts the witness with the public key, opens
the commitments and constructs the terminal response.

Paired cells give **SPLIFF / FastBool**. Times are milliseconds. Proof sizes
exclude public records. GPU totals are sums of CUDA event intervals within
a trial. The [CSV](rtx3080.csv) includes each stage, minimum and maximum
wall times, allocation sizes, sampling attempts and both bit rates.

| Batch | K | Proof bytes | Prove wall | GPU total | CPU verify | CPU max |
|---|---:|---:|---:|---:|---:|---:|
| SHA-256 16K | 256 | 84,768 / 85,152 | 23.56 / 25.77 | 16.23 / 17.74 | 7.06 / 7.20 | 9.57 / 8.63 |
| SHA-256 64K | 256 | 85,008 / 85,392 | 60.09 / 68.76 | 51.71 / 58.44 | 7.95 / 8.47 | 8.23 / 9.13 |
| SIMON-128 64K | 256 | 84,912 / 85,392 | 43.84 / 55.49 | 36.10 / 43.74 | 7.57 / 7.90 | 7.83 / 8.32 |
| BLAKE3 64K | 256 | 84,912 / 85,392 | 47.06 / 54.85 | 38.47 / 43.04 | 7.54 / 8.05 | 7.77 / 8.29 |
| SHA-256 16K | 1024 | 84,672 / 85,200 | 23.09 / 27.34 | 15.24 / 17.69 | 7.34 / 7.01 | 10.25 / 7.69 |
| SHA-256 64K | 1024 | 84,912 / 85,392 | 53.37 / 68.24 | 43.91 / 56.26 | 8.08 / 8.65 | 8.47 / 9.09 |
| SIMON-128 64K | 1024 | 84,816 / 85,392 | 38.10 / 48.07 | 29.98 / 38.40 | 7.54 / 8.13 | 8.11 / 8.53 |
| BLAKE3 64K | 1024 | 84,864 / 85,392 | 42.38 / 53.27 | 32.89 / 41.98 | 7.76 / 8.11 | 8.11 / 8.50 |

#### Where the time went

The earlier measurements were single observations on a single-lane PCIe
link. The new columns are medians of seven warm proofs per arm on the
Gen 3 x16 link. On SHA-64K the trace improved 12.7×, commitment 3.9× and
the combined Gram and Bin1 time about 8.3×. Overall wall time improved
3.53× on SHA-64K and 2.89× on SHA-16K at the arities shown. Those two
ratios include the link. The same seven-trial benchmark on the
single-lane link took 64.79 and 30.14 ms, with GPU totals of 44.93 and
17.70 ms. The 16K median is now below 25 ms. Its seven wall times
ranged from 23.29 to 28.76 ms.

| SPLIFF stage | 16K K=256 before | 16K now | 64K K=1024 before | 64K now |
|---|---:|---:|---:|---:|
| Trace GPU | 7.57 | 0.79 | 29.73 | 2.34 |
| Commit GPU | 13.90 | 3.80 | 56.56 | 14.47 |
| Bin1 GPU | 3.23 | 0.45 | 18.61 | 2.75 |
| Gram GPU | 1.06 | 0.25 | 22.16 | 2.19 |
| Bridge + outer GPU | 11.19 | 7.87 | 22.13 | 15.55 |
| Wall minus GPU | 27.51 | 7.39 | 31.80 | 9.59 |
| Full proof wall | 68.11 | 23.56 | 188.40 | 53.37 |

* Each workload and arity used one deterministic warm-up per arm, then
  seven proofs per arm over a shared fresh random batch with fresh coins
  for each proof. The arms alternated going first. The warm-ups include
  extra coordinate checks and are excluded from every timing median.
* Wall time starts before staging the inputs and binding the statement.
  It ends after closing the proof file and checking its length. It includes
  transfers over the PCIe Gen 3 x16 link, host work and Gaussian retries.
  Fixture preparation, writing the public records, device setup, key and
  circuit preparation, CDT loading and verification are separate.
  The largest explicit allocation total was 4,280,899,588 device bytes.
* Wall minus GPU is computed per trial before taking the median. It
  includes CPU transcript work, transfers, synchronization, the reverse
  circuit pass, the short sumcheck tails, sampling and file I/O.
  It does not isolate launch latency. Independently computed medians need
  not sum to the median total.
* Each Windows CPU verification used a new process and eight threads.
  Timing includes worker startup, file access and all transcript checks,
  excluding process launch and teardown. File pages may be cached. The
  verifier parallelizes independent ring coordinates and skips
  structurally zero weights. Of the 144 timed checks, 143 finished in
  under 10 ms. The first invocation of the K=1024 verifier, on a SHA-16K
  SPLIFF proof, took 10.2501 ms.
* A second run of the same script in a new output directory gave
  56.93 ms for SHA-64K SPLIFF at K=1024, with wall times from 53.09 to
  60.07 ms. Across the 16 cells its wall medians differed from the
  table by a median of 1.4% and at most 10.2%, and all 144 of its
  checks finished in under 10 ms. Gaussian retries vary from proof to
  proof. The table and CSV report the first run only.

### Kernels and protocol

The [trace](ampere/trace.cuh) evaluates 32 independent records per word
and 1,024 per warp. A seven-input counter uses a tree of Boolean full
adders. Each warp writes a contiguous 128-byte plane. A shared-memory
transpose restores the original column order, including the two 16-lane
columns packed together for SHA-16K at K=1024. The device compares every
output word with the statement. The host reuses pinned staging buffers
and separate transfer and compute streams.

The timed [native commitment](ampere/native_image.cuh) multiplies in
the degree-32 negacyclic ring over the prime 2⁶¹ − 1. The
[key expansion](ampere/image_plan.hpp) splits each of five coefficient
index bits into three Karatsuba products. For a binary witness the
selected sums are population counts in [0, 32]. Unsigned INT8 tensor
instructions contract those counts with eight byte limbs per key
coefficient. Each accumulator is bounded by 2,048 × 32 × 255. The
kernel recombines the byte products modulo the prime and interpolates
the high three index bits. A second kernel interpolates the two low
bits and writes balanced digits straight into the next layer. This
uses nine logical passes over packed words and reuses 60.75 MiB of
leaf workspace on SHA-64K at K=1024. Keeping all nine groups in one
kernel was slower. Actual GDDR6X traffic was not measured.

[Gram and Bin1](ampere/binary_tiles.cuh) share a four-warp tile of
128 × 128 binary dot products. Asynchronous copies stage alternating
512-bit strips. Gram skips blocks below the diagonal and mirrors the
upper triangle. Bin1 subtracts adjacent positive and negative planes.
The [projection expander](ampere/projection.cuh) produces the 4 MiB
BLAKE3 stream from its single input block on the GPU. Set
`SPLIFF_POP_BIN=1` for the scalar projection reference. SM 86 disassembly
showed BMMA in both dot kernels, IMMA in the native commitment and LOP3
in the trace.

The [leaf kernels](ampere/leaf.cuh) use signed INT8 folds. The
[cascade](ampere/cascade.cuh) shares the rotated signed key across four
columns and forms the first sumcheck round of each full layer directly
from its digits and weights. The host reads the small endpoint sums
from mapped memory after the event completes, then finishes tables of
at most 256 pairs on the CPU. The first FastBool ring fold uses signed
INT8 matrix products on anti-periodic rotations. SPLIFF pulls the short
challenges back over the signed fold using packed four-byte dots.

#### Separate B4 diagnostic

[Dual-CRT B4](ampere/shared_b4.cuh) uses 256-coefficient rings and the
same compressed key across 65,536-bit blocks. Each CTA loads two packed
columns once and keeps them in shared memory for both primes. The first
three splits use conditional additions and the remaining five use warp
shuffles and Shoup butterflies. This removes the byte gathers and the
128 MiB partial buffer at K=1024. The diagnostic became slower while
using less memory. It runs separately from the native proof and has no
effect on `gpu_commit`. Each new time is the median of four warm device
intervals for K blocks.

| K | Rank | Compressed key | Coordinates per check | Earlier ms | New ms |
|---:|---:|---:|---:|---:|---:|
| 256 | 7 | 3.5 MiB | 917,504 | 0.417 | 0.621 |
| 1,024 | 8 | 4 MiB | 4,194,304 | 1.788 | 2.489 |

#### Protocol checks

The verifier uses one reverse traversal of the symbolic gate equations
with factored lane weights. It never reconstructs the witness or evaluates
the forward circuit. The two image and auxiliary commitments precede the
projection and fold challenges respectively. Each cascade link binds its
row evaluations before the short challenge, then commits the reset digits
before the next sumcheck. Each transmitted sumcheck message is absorbed
before its point is drawn. The (V6) diagonal contributes both to the Gram
target and to the verifier's independent side equation.

Normal proofs seed the mask and Gaussian streams from `BCryptGenRandom`
on Windows, `getrandom` on Linux or `arc4random_buf` on macOS. The
[shared Gaussian check](../linux-avx512-vulkan-xdna2/src/gaussian.hpp)
requires σ² ≥ 144 ‖shift‖₂² before the acceptance draw. The private
shift is a prover check. The reader checks response bounds, rank and
the terminal challenge. Deterministic test inputs and coins have a
distinct transcript domain.

**Research prototype.** The native-field parameters and hiding distribution
have no end-to-end security certificate. The verifier does not independently
establish all hidden digit ranges, integer lifts or witness bitness.
Use test data. Rejection tests measure implementation behavior only.

### Reproduce

From this directory, stage a new build directory outside the source tree
with Python 3.10 or newer. Use the current sibling Linux sources and
vendored BLAKE3 files from the same checkout. Staging adapts platform
headers and the circuit template in the build copy. It leaves those
sources untouched.

```sh
python3 -B ampere/stage.py /path/to/new-build
```

In the staged directory on Windows, use Visual Studio 2022 Community with
x64 C++ tools, Clang 22 with OpenMP and CUDA 13.1. The build separates
the Clang C++20 host from the nvcc cubins. Run from PowerShell.

```powershell
.\build.cmd
$env:SPLIFF_CHECK_B4 = "1"
$env:SPLIFF_CHECK_NATIVE = "1"
$env:SPLIFF_CHECK_TRACE = "1"
.\bench.ps1 -Out results -Trials 7 -Verify 9
```

The script checks all 16 warm-up proof hashes against
[the pinned vectors](../linux-avx512-vulkan-xdna2/compact.sha256).
The optional diagnostic flags above enable three additional checks.

* `SPLIFF_CHECK_B4` compares all dual-CRT coordinates with an independent
  CPU NTT, including zero and mixed rings.
* `SPLIFF_CHECK_NATIVE` compares 16,384 native coordinates per case with
  direct CPU convolution on zero, all-one, monomial and random columns.
* `SPLIFF_CHECK_TRACE` compares the full padded witness and gate planes,
  every first-layer image digit, the entire Bin1 byte stream and every
  projection coordinate against the CPU trace, CPU commitment, vendored
  BLAKE3 and scalar GPU projection. Across eight SPLIFF warm-ups these
  checks covered 2,323,644,416 trace bytes, 18,153,472 image coefficients
  and 36,306,944 projection entries. All matched.

Use a new output directory for each run. The script retains each proof
separately. For one case, run `prove256.exe prove sha16 both 0 sample`
and `verify256.exe verify sha16 both 0 sample`. The explicit verifier form
is `verify256.exe check sha16 spliff 0 sample.spliff.proof sample.public`.
Use `1024` in both executable names for the second arity.

Run the following from the source directory with the results and
verifier paths adjusted. On Apple silicon, stage another directory and
run `sh host.sh` there with Homebrew GCC and the system C compiler to
build independent CPU readers. The same host script supports x86-64
Linux with GCC, OpenMP and OpenSSL.

```sh
python3 -B ampere/report.py /path/to/results > rtx3080.csv
python3 -B ampere/tamper.py /path/to/results --bin /path/to/verifiers --trial 2
```

Omit `--trial` to test every proof, or use `--kat` for just the warm-ups.
The independent Apple silicon readers accepted the 16 deterministic and
112 fresh proofs. The [repository rejection suite](../../scripts/test_proof_tampering.py)
ran with `--samples 256 --multi 64 --tamper-public` on trial 2 with the
Apple silicon readers. It covered both arms at both arities for all four
workloads. All 16 positive controls passed and all 13,980 mutations were
rejected, with zero false accepts. The Windows readers accepted 32
additional controls and rejected all 48 response, public-record and
test-domain changes.

## Original CUDA compact proofs

The compact command accepts **A only**. The CPU verifier reads an output file and a proof. It has no input fixture, private key, trace or prover seed. Version 4 is incompatible with the earlier CUDA receipts and with the streaming backend.

**Research implementation.** The two B4 ranks below specify the inner key. The repository's parameter certificates do not certify the new outer commitment, hiding, extraction or Fiat–Shamir composition. In particular, a 128-bit CDT refers to the sampler's integer thresholds. The construction has no end-to-end zero-knowledge or security-level certificate. Use test inputs. Standalone verification of this original format exceeds the 10 ms target.

### Run the CPU reference

Use GNU make, a C++20 compiler with OpenMP and OpenSSL development headers on Linux. On Apple silicon the host build uses Homebrew GCC, CommonCrypto and NEON BLAKE3. No CUDA installation is needed for these two targets.

```sh
make -B compact_test verify RANK=7
./compact_test --check
./compact_test 0 A
./verify 0 A 1 zk
python3 ../../scripts/test_proof_tampering.py --samples 256 --multi 64 --tamper-public \
  --public sha16A.r7.zk.public --proof sha16A.r7.zk.proof \
  -- ./verify 0 A 1 zk '{public}' '{proof}'
```

Use `RANK=8` and `.r8.` for the second profile. Rebuild both programs with `-B` when switching profiles. The first argument selects the workload. A compact invocation runs once. The optional explicit verifier paths are public file first, proof second. The reported `verify_ms` starts before file I/O and includes key expansion and all checks.

`--check` tests circuit vectors, both B4 limbs against an independent 31-bit NTT calculation, and the fixed wire lengths. The normal CPU test writes a fresh pair of files, verifies them, then changes the response in memory and requires rejection. An existing pair with the same names is replaced. The reference prover holds the digit tables and sumcheck buffers in RAM. Allow several GiB for 16K and substantially more for 64K.

### Input and output

Append a binary input path to `./compact_test 0 A` or `./prover 0 A 1 zk` to supply private records. Otherwise the sender draws a fresh random batch. Records are concatenated in instance order. The compact `.public` file contains exactly 32 bytes per instance, with no header, length field or seed.

| Index | Workload | Sender record | Public record |
| --- | --- | --- | --- |
| 0 | 16,384 SHA-256 | 32 message bytes | 32 digest bytes |
| 1 | 65,536 SHA-256 | 32 message bytes | 32 digest bytes |
| 2 | 65,536 BLAKE3 | 64 message bytes | 32 digest bytes |
| 3 | 65,536 SIMON128/128 | plaintext then key | plaintext then ciphertext |

SHA-256 uses the standard IV and single-block padding for a 256-bit message. BLAKE3 uses a single full root block. SIMON uses two little-endian 64-bit words per block in x, y order, followed on input by k0, k1. Each record has its own private key schedule. The public statement makes no shared-key assertion across records.

### What the verifier checks

1. The first root binds packed witness bits W, the two B4 images C and mask coefficients before the shared Bin1 draw. Each 65,536-bit block uses the same 256-ring B4 key. The signed coefficient products fit below 2^46 in magnitude. Their integer lifts preserve both original residues.
2. The second root binds Y and G before drawing the signed fold matrix α. The prover checks bitness with a cubic sumcheck on W and the affine gate outputs V. A quadratic sumcheck checks the mixed Gram and diagonal claims. Both use committed Libra masks and separate terminal pads. The public constraints cover the hash constants and padding, or the SIMON plaintext, and the announced outputs.
3. The verifier traverses the symbolic circuit backwards once per linear form. It checks the transpose evaluation against Z = Wα by folding the mixers through α and opening the resulting linear form on the committed W. It never evaluates an instance's gates on private data. The shared field for the sumchecks is the cubic extension with X³ = 3 over the prime 2^61 − 6655.
4. Five balanced radix-256 resets carry the module images, evaluation vectors and folded responses into successively smaller commitments. Each link includes the previous root equations, the two homomorphic fold equations and the masked sumcheck endpoint. The final six columns use transparent images and a Gaussian response. The verifier checks the response norms and reconstructs both Gaussian first-message images. The [sampler](compact_noise.hpp) uses the [streaming CDT](../streaming-low-ram/cdt.hpp) with integer rejection. Public matrix blocks use AES-256 counter expansion.

The wire uses little-endian fields, fixed by workload and build. Sizes below are in bytes from `--check`. The 16K SHA-256 rows were also checked on disk.

| Rank | K | Fold columns | SHA 16K | SHA 64K | BLAKE3 | SIMON |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | 256 | 18 | 99,168 | 102,528 | 101,088 | 101,040 |
| 8 | 1,024 | 19 | 99,312 | 100,416 | 99,984 | 99,984 |

For SHA-256 16K on a busy Apple silicon host, the median of three standalone CPU processes was 177.3 ms at rank 7 and 257.8 ms at rank 8. These runs used GCC 16, six OpenMP threads and passive waiting. The tampering command above rejected 877 of 877 changes at each rank and accepted the original files. These checks cover serialization and rejection of altered files. They provide no security estimate.

### CUDA sender

Build with `make -B ARCH=75 RANK=7`. Use `./prover 0 A 1 zk && ./verify 0 A 1 zk`. The compact CUDA sender offloads Bin1 and Gram to [packed popcount kernels](compact_gpu.cuh). The CPU handles the private circuit, B4, the sumchecks and the outer opening. The SM 75 build was syntax-checked with Clang and CUDA 12.6 headers. GPU execution of this original wire remains unmeasured.

## Raw throughput benchmark

This separate benchmark publishes the full input and output fixture. Mode A uses B4. The uncertified dense signed-byte key (mode B, 1,536 rows) is confined to this benchmark. The raw SIMON circuit has a fixed test key. Raw files have their own [wire version](../README.md#wire-compatibility).

Use x86-64 Linux, GNU make, GCC with OpenMP, OpenSSL development files, nvcc with C++20, cuBLAS, cuBLASLt and cuobjdump. The measured device was a T4 with 15,360 MiB. The dense key occupies roughly 10.9 GB. Allow several GiB of disk space for receipts.

Run `make reproduce ARCH=75` with the compute capability of the device. The reference build writes receipts, a separate CPU verifier checks them, then the optimized driver regenerates and compares the bytes. The three logs produce `summary.json` and `tables.md`. This command replaces matching experiment outputs.

Use `make && ./prover 0 A 7 && ./verify 0 A 5` for one case. The raw prover accepts `AB` for both modes. The GPU command `./prover small AB 1` compares five Gram kernels against scalar popcounts on partial stripes.
