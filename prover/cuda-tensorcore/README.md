# CUDA Tensor Cores

## Ampere compact prover

The [Ampere prover](ampere/) now runs the dual-prime B4 commitment on the actual witness. Four rank-20 Q36 maps replace the former 128-coordinate native images. The default format adds a joint R36 opening. The 112 measured proofs took **112,409–113,272 bytes** each. On SHA64 at K=1024, peak explicit device allocation is **5.73 GB** and median proving time is **318.26 ms**, down from 364.62 ms in `a27e392`. The fastest SHA64 configuration is K=256 at **216,570 hashes/s**. The optional `--shared-v5` build reproduces the larger Linux wire at revision `7129425`.

**Open goals.** The best live throughput median was 5.88 Gbit/s. The 60–75 ms SHA64 target and 15 ms standalone verification target remain open. There is no 135-bit post-quantum certificate for this composition. The Linux [reference](../linux-avx512-vulkan-xdna2/) uses different terminal parameters. Use test data.

### Measurements

[Full results](rtx3080.csv) are from Windows, CUDA 13.1, an i7-10700KF and a GeForce RTX 3080 on PCIe Gen 3 x16. The host ran Windows 11 with 10 GB of GDDR6X on the card. Each pair is **SPLIFF / FastBool**. The table reports medians over seven fresh proofs and seven independent verifier process invocations per case.

| Workload | K | Proof bytes | Prove ms | Verify ms | Live Gbit/s |
|---|---:|---:|---:|---:|---:|
| SHA-256 16K | 256 | 112,435 / 112,815 | 140.17 / 170.55 | 62.88 / 59.01 | 3.17 / 2.61 |
| SHA-256 64K | 256 | 112,725 / 113,162 | 302.61 / 441.75 | 64.63 / 65.50 | 5.88 / 4.03 |
| SIMON 64K | 256 | 112,713 / 113,104 | 229.50 / 314.52 | 62.45 / 61.15 | 4.97 / 3.63 |
| BLAKE3 64K | 256 | 112,724 / 113,102 | 233.15 / 330.28 | 61.46 / 61.14 | 5.25 / 3.71 |
| SHA-256 16K | 1024 | 112,430 / 112,928 | 140.14 / 184.15 | 63.20 / 62.30 | 3.17 / 2.41 |
| SHA-256 64K | 1024 | 112,677 / 113,250 | 318.26 / 467.54 | 65.41 / 67.83 | 5.59 / 3.80 |
| SIMON 64K | 1024 | 112,637 / 113,106 | 227.08 / 322.54 | 62.42 / 61.15 | 5.02 / 3.54 |
| BLAKE3 64K | 1024 | 112,638 / 113,100 | 246.67 / 351.52 | 63.22 / 64.29 | 4.97 / 3.48 |

Each workload and arity has one deterministic warm-up per arm, then seven trials on a fresh batch with fresh coins, alternating which arm goes first. The wall timer includes staging the input planes through closing the proof file. It excludes key generation, fixture preparation and process startup. The verifier reads the public file and proof, evaluates the public circuit transpose and checks the proof without a CUDA context or private witness. Public batches are separate from the byte counts. The CSV reports medians and extrema of actual file lengths because the Gaussian response uses variable-length Rice coding.

### Where the time goes

These are independent SPLIFF medians in milliseconds. Trace through Gram are CUDA event intervals. Bridge + outer is wall time, including CPU work, waits and transfers.

| Workload | K | Trace | Commit | Bin1 | Gram | Bridge + outer |
|---|---:|---:|---:|---:|---:|---:|
| SHA-256 16K | 256 | 0.79 | 23.02 | 0.45 | 0.25 | 109.74 |
| SHA-256 64K | 256 | 2.38 | 90.56 | 2.75 | 0.95 | 188.41 |
| SIMON 64K | 256 | 1.65 | 57.36 | 1.73 | 0.60 | 154.65 |
| BLAKE3 64K | 256 | 1.96 | 61.99 | 1.94 | 0.65 | 152.41 |
| SHA-256 16K | 1024 | 0.80 | 25.02 | 0.48 | 0.51 | 106.99 |
| SHA-256 64K | 1024 | 2.35 | 98.82 | 2.73 | 2.36 | 196.69 |
| SIMON 64K | 1024 | 1.64 | 61.38 | 1.76 | 1.39 | 149.98 |
| BLAKE3 64K | 1024 | 1.89 | 69.14 | 1.99 | 1.59 | 159.32 |

**Allocation.** The CSV's `base_device_bytes` counts the main allocator's buffers. The `device_bytes` maximum also includes the cap's 64 MiB of private scratch and its installed device keys. It excludes driver allocations, the CUDA context and pinned host memory. These are allocation counts, independent of WDDM residency. At K=1024 on SHA64 the main buffers fell from 8,872,177,668 to 5,616,873,476 bytes. The total was 5,731,915,780 bytes. The [workspace](ampere/gpu_cuda.hpp) reuses stage-one planes and folded columns for cascade weights. The [first two folds](ampere/cascade.cuh) run in place. The third transposes into a smaller buffer whose first 128 MiB later hold the cap's dual tensors.

**Commitment.** The earlier 14.31 ms result in `28c3bf6` used 128-coordinate native images. The [bit-sliced trace](ampere/trace.cuh), [BMMA Gram and Bin1 tiles](ampere/binary_tiles.cuh) and the commitment are timed separately. The compact commitment includes permutation, [dual-prime B4](ampere/shared_b4.cuh), inverse transforms, recursive Q36 products and the first prefix. A K=1024 diagnostic with a 5.87 GB workspace still measured 109.6 ms. With four-column kernel tiles and delayed reduction, the warm median fell from 109.01 to 98.82 ms. Separate kernel diagnostics measured about 54 ms for B4 and 37 ms for the first Q36 product alone.

**Opening and verification.** The compact profile now uses `σ² ≥ 144 ‖shift‖₂²` and `log M = 289/288`. The expected attempt count is about 2.73. Across 112 warm proofs the observed mean was 2.35, the median was two and the maximum was ten. At K=1024 on SHA64 the median fell from 17 to one. The outer stage still took 164.65 ms, including the cascade and lift. The Windows build embeds [public slot rows](ampere/cap_keys.cpp) and uses [AVX2 projections](ampere/cap_dot.inc). A standalone SHA64 check fell from 73.39 to 65.41 ms at K=1024. The reader still computes the public transpose, lift and fold checks for every file.

### Wire and implementation

* **Block maps.** The degree-256 B4 map uses both 31-bit primes, rank seven for K=256 and eight for K=1024. Interleaving four degree-64 rings into the four cosets of X⁴ lets the same degree-64 challenges act on both B4 images. [CUDA](ampere/q36.cuh) converts each inverse transform to centered coefficients.
* **Outer maps.** The modulus is 2³⁶ − 303 and each rank-20 image has 1,280 coordinates. Three partial transform stages give eight degree-eight factors. The [cascade](ampere/cascade.cuh) keeps digit tables on the device. CUDA contracts the three radix-4,096 key limbs and their transpose. The host checks the exact integer division and carries. Each layer binds the evaluations before the column challenge and the reset before the equation weights.
* **Terminal opening.** The v5 file sent 22–23 separate commitments, each with two evaluations. It already reconstructed an implicit Schnorr nonce. In the new profile, the bank, input, auxiliary, evaluation and reset prefixes have separate Fiat–Shamir deadlines. Each prefix gets a blinded 1,728-byte root before its next challenge. The checker expands the final factored column weights and verifies a single equation against these ordered roots. It never accepts a prover-supplied weight table.
* **Joint proof.** [The adapter](ampere/compact36.py) shares the [SparkProve R36 opening](../../apps/sparkprove-zkml/csrc/cap.cpp) with [RV64IM](../../apps/rv64im-zkvm/). It encodes terminal bytes in two balanced base-85 digits. Prefix roots use rank six with 23 blinding rings. A radix-64 lift connects the three p61 components to the R36 checks. Four short-challenge folds use rank-five column keys and reduce 32 → 12 → 6 → 4 → 3 columns. Each hop tucks the column images and mask into one root and the row evaluations into another. The three rank-27 leaves share a Gaussian response. The verifier enforces its coordinate and norm bounds, reconstructs the nonce images, checks the challenge digest, and requires canonical padding, Rice coding and EOF.
* **Compatibility.** The new inner domain is `spliff/r36/p61-prefix/v2`. Use the earlier verifier for compact v1 proofs. The outer B4 and Q36 ranks, the prefix ordering and the leaf rank are unchanged. The new variance fits the coordinate and norm checks at rank 27. The [Lean rejection theorem](../../lean/Spliff/PaperProofs.lean) has additional distributional hypotheses for its tail bound.
* **Scope.** The profile checks, cross-platform tests and known-answer vectors establish implementation behavior. They do not establish extraction across folds, hidden digit ranges, witness bitness, hiding or end-to-end soundness. The old parameter script for the native profile cannot certify this wire.

### Reproduce

Run from this directory using Python 3.12 or newer and a Git checkout containing `7129425`. The [staging script](ampere/stage.py) reads that revision's Linux protocol with `git archive` to keep the parameter layout, known answers and device interface synchronized. It adapts the build copies for Windows and generates a different verifier parameter table for each arity.

```sh
python3 -B ampere/stage.py /path/to/new-build
```

Use a fresh directory on the CUDA host. With Visual Studio 2022 Community, LLVM with OpenMP and CUDA 13.1, run the following commands in the staged directory from `cmd.exe`.

```bat
build.cmd
powershell -NoProfile -File bench.ps1 -Out results -Trials 7 -Verify 7
```

The harness checks all 16 deterministic warm-ups against [the CPU-opening vectors](ampere/cap.sha256). Set `SPLIFF_CPU_CAP=1` to run the cap on the CPU for comparison. Set `SPLIFF_CHECK_TRACE=1` to check the full trace, centered B4 images and projection on the SPLIFF warm-up. Leave both unset for the measured path. For compatibility testing, stage a second directory with `--shared-v5`. Its harness uses the Linux v5 vectors and its own checker.

For one case run `prove256.exe prove sha16 both 0 sample` followed by `verify256.exe verify sha16 both 0 sample`. The single-file form is `verify256.exe check sha16 spliff 0 sample.spliff.proof sample.public`. Substitute 1024 for the other arity.

Copy the results to the source host. For an independent reader, stage a fresh directory and run `sh host.sh` inside it with Homebrew GCC and the system C compiler on Apple silicon. From the source directory run the following for the default profile.

```sh
python3 -B ampere/report.py /path/to/results > rtx3080.csv
python3 -B ampere/tamper.py /path/to/results --bin /path/to/verifiers --trial 7
```

### Validation

The Windows sweep matched all 16 CPU-opening vectors. The independent macOS readers accepted all 112 fresh proofs and all 16 deterministic warm-ups. The [repository mutation suite](../../scripts/test_proof_tampering.py) accepted the 16 trial-seven controls and rejected 592 frame, proof and public-record mutations. A second build with `--shared-v5` matched all 16 Linux v5 vectors. The K=1024 SHA64 trace diagnostic compared 452,984,832 trace bytes, 113,246,208 B4 coordinates and 7,077,888 projection entries.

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
