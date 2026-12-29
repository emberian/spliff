# CUDA Tensor Cores

## Ampere compact prover

The [Ampere prover](ampere/) now runs the dual-prime B4 commitment on the actual witness. Four rank-20 Q36 maps replace the former 128-coordinate native images. The default format adds a joint R36 opening and fits **108,984–109,862 bytes** across 112 measured proofs. It is incompatible with the previous native format. An optional `--shared-v5` build reproduces the larger Linux wire at revision `7129425`.

**Open goals.** There is no 135-bit post-quantum certificate for this composition. The Linux [reference](../linux-avx512-vulkan-xdna2/) uses different terminal parameters. Its revision label does not certify the new proof. The fastest live throughput median was 5.19 Gbit/s, and all standalone CPU verification medians exceeded 10 ms. Use test data.

### Measurements

[Full results](rtx3080.csv) are from Windows, CUDA 13.1, an i7-10700KF and a GeForce RTX 3080 on PCIe Gen 3 x16. Each pair is **SPLIFF / FastBool**. The table reports medians over seven fresh proofs and seven independent verifier process invocations per case.

| Workload | K | Proof bytes | Prove ms | Verify ms | Live Gbit/s |
|---|---:|---:|---:|---:|---:|
| SHA-256 16K | 256 | 109,024 / 109,418 | 188.83 / 227.25 | 74.23 / 74.70 | 2.35 / 1.96 |
| SHA-256 64K | 256 | 109,321 / 109,734 | 342.76 / 492.73 | 79.03 / 80.45 | 5.19 / 3.61 |
| SIMON 64K | 256 | 109,324 / 109,697 | 295.60 / 346.83 | 77.29 / 74.25 | 3.86 / 3.29 |
| BLAKE3 64K | 256 | 109,320 / 109,707 | 276.85 / 396.51 | 73.00 / 73.03 | 4.42 / 3.09 |
| SHA-256 16K | 1024 | 109,033 / 109,502 | 185.38 / 219.62 | 73.41 / 70.38 | 2.40 / 2.02 |
| SHA-256 64K | 1024 | 109,276 / 109,851 | 364.62 / 530.88 | 73.39 / 78.11 | 4.88 / 3.35 |
| SIMON 64K | 1024 | 109,226 / 109,699 | 316.93 / 456.30 | 70.12 / 72.05 | 3.60 / 2.50 |
| BLAKE3 64K | 1024 | 109,232 / 109,703 | 298.94 / 422.67 | 76.33 / 76.51 | 4.10 / 2.90 |

Each workload and arity has one deterministic warm-up per arm, then seven trials on a fresh batch with fresh coins, alternating which arm goes first. The wall timer includes staging the input planes through closing the proof file. It excludes key generation, fixture preparation and process startup. The verifier reads the public file and proof, evaluates the public circuit transpose and checks the proof without a CUDA context or private witness. Public batches are separate from the byte counts. The CSV reports medians and extrema of actual file lengths because the Gaussian response uses variable-length Rice coding.

### Where the time goes

These are independent SPLIFF medians in milliseconds. The first four columns of times are CUDA event intervals. The last column measures wall time, including CPU work, waits and transfers. The CSV's `base_device_bytes` counts the main allocator's buffers. The cap also reserves 192 MiB of scratch and caches its public keys separately.

| Workload | K | Trace | Commit | Bin1 | Gram | Bridge + outer |
|---|---:|---:|---:|---:|---:|---:|
| SHA-256 16K | 256 | 0.79 | 24.31 | 0.47 | 0.27 | 156.99 |
| SHA-256 64K | 256 | 2.37 | 97.14 | 2.74 | 1.06 | 220.42 |
| SIMON 64K | 256 | 1.67 | 62.00 | 1.70 | 0.63 | 216.55 |
| BLAKE3 64K | 256 | 1.96 | 66.38 | 1.90 | 0.68 | 190.84 |
| SHA-256 16K | 1024 | 0.80 | 27.23 | 0.49 | 0.54 | 149.75 |
| SHA-256 64K | 1024 | 2.82 | 109.01 | 2.74 | 2.59 | 231.61 |
| SIMON 64K | 1024 | 1.64 | 67.69 | 1.71 | 1.43 | 227.58 |
| BLAKE3 64K | 1024 | 1.88 | 75.70 | 1.92 | 1.64 | 204.05 |

The earlier throughput used a much narrower native image. The [one-pass B4 kernel](ampere/shared_b4.cuh) was previously a separate diagnostic. The new `gpu_commit` includes the input permutation, both B4 transforms, inverse transform, recursive Q36 commitments and first prefix. At K=256 on SHA64 that interval alone exceeds the 52.3 ms wall budget for 34 Gbit/s. The [bit-sliced trace](ampere/trace.cuh), [BMMA Gram and Bin1 tiles](ampere/binary_tiles.cuh), projection stream and B4 kernel are unchanged. The new cost comes from using B4 in the proof, the larger tables it feeds and their opening.

### Wire and implementation

* **Block maps.** The degree-256 B4 map uses both 31-bit primes, rank seven for K=256 and eight for K=1024. Interleaving four degree-64 rings into the four cosets of X⁴ lets the same degree-64 challenges act on both B4 images. [CUDA](ampere/q36.cuh) converts each inverse transform to centered coefficients.
* **Outer maps.** The modulus is 2³⁶ − 303 and each rank-20 image has 1,280 coordinates. Three partial transform stages give eight degree-eight factors. The [cascade](ampere/cascade.cuh) keeps digit tables on the device. CUDA contracts the three radix-4,096 key limbs and their transpose. The host checks the exact integer division and carries. Each layer binds the evaluations before the column challenge and the reset before the equation weights.
* **Terminal opening.** The v5 file sent 22–23 separate commitments, each with two evaluations. It already reconstructed an implicit Schnorr nonce. In the new profile, the bank, input, auxiliary, evaluation and reset prefixes have separate Fiat–Shamir deadlines. Each prefix gets a blinded 1,728-byte root before its next challenge. The checker expands the final factored column weights and verifies a single equation against these ordered roots. It never accepts a prover-supplied weight table.
* **Joint proof.** [The adapter](ampere/compact36.py) shares the [SparkProve R36 opening](../../apps/sparkprove-zkml/csrc/cap.cpp) with [RV64IM](../../apps/rv64im-zkvm/). It encodes terminal bytes in two balanced base-85 digits. Prefix roots use rank six with 23 blinding rings. A radix-64 lift connects the three p61 components to the R36 checks. Four short-challenge folds use rank-five column keys and reduce 32 → 12 → 6 → 4 → 3 columns. Each hop tucks the column images and mask into one root and the row evaluations into another. The three rank-27 leaves share a Gaussian response. The verifier enforces its coordinate and norm bounds, reconstructs the nonce images, checks the challenge digest, and requires canonical padding, Rice coding and EOF.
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
