# CUDA Tensor Cores

See [Lean circuits on Ampere](#lean-circuits-on-ampere) for the current weighted-addition comparison, implementation and reproduction instructions.

## Ampere compact prover

The tables and validation counts in this section describe the archived paper record with the v2 inner opening. The same native workload commands also work on the current build. Use a matching verifier for each wire revision.

The [Ampere prover](ampere/) uses INT8 Tensor Cores for dual-prime B4 and the largest rank-20 Q36 product. SHA-256 64K at K=1024 took **201.48 ms** to prove and **57.93 ms** to check, down from 318.26 and 65.41 ms in `157ff73`. Its fastest trial took 198.24 ms. K=256 gave the best median SHA-256 throughput at **328,333 hashes/s** and **8.91 live Gbit/s**.

**Open goals.** The 112 fresh proofs took **112,420–113,271 bytes**. The 105,000-byte budget, the earlier native throughput and the 10 ms verifier target remain open. The joint opening has no 135-bit post-quantum certificate. The Linux [reference](../linux-avx512-vulkan-xdna2/) uses different terminal parameters. Use test data.

### Measurements

[Full results](rtx3080.csv) are from Windows, CUDA 13.1, an i7-10700KF and a GeForce RTX 3080 on PCIe Gen 3 x16. The card has 10 GB of GDDR6X. A shared lock excluded other coordinated builds and trials during each sweep. Each pair is **SPLIFF / FastBool**. The table reports medians over seven fresh proofs and seven independent verifier process invocations per case.

| Workload | K | Proof bytes | Prove ms | Verify ms | Live Gbit/s |
|---|---:|---:|---:|---:|---:|
| SHA-256 16K | 256 | 112,433 / 112,823 | 96.78 / 101.85 | 52.60 / 52.31 | 4.59 / 4.37 |
| SHA-256 64K | 256 | 112,720 / 113,161 | 199.60 / 213.11 | 55.61 / 56.59 | 8.91 / 8.35 |
| SIMON 64K | 256 | 112,732 / 113,116 | 153.47 / 167.01 | 54.93 / 55.05 | 7.43 / 6.83 |
| BLAKE3 64K | 256 | 112,730 / 113,119 | 160.42 / 173.62 | 54.49 / 58.81 | 7.63 / 7.05 |
| SHA-256 16K | 1024 | 112,444 / 112,916 | 101.57 / 105.21 | 54.35 / 53.65 | 4.38 / 4.23 |
| SHA-256 64K | 1024 | 112,694 / 113,258 | 201.48 / 225.02 | 57.93 / 56.74 | 8.83 / 7.90 |
| SIMON 64K | 1024 | 112,635 / 113,102 | 152.40 / 167.44 | 54.68 / 56.56 | 7.49 / 6.81 |
| BLAKE3 64K | 1024 | 112,637 / 113,101 | 164.46 / 182.74 | 56.70 / 56.12 | 7.45 / 6.70 |

Each workload and arity has one deterministic warm-up per arm, then seven trials on a fresh batch with fresh coins, alternating which arm goes first. The wall timer includes staging the input planes through closing the proof file. It excludes initial key setup, fixture preparation and process startup. Public key caches persist across trials. The verifier reads the public file and proof, evaluates the public circuit transpose and checks the proof without a CUDA context or private witness. Public batches are separate from the byte counts. The CSV reports medians and extrema of actual file lengths because the Gaussian response uses variable-length Rice coding.

### Where the time goes

The table reports independent SPLIFF medians in milliseconds. Trace through Gram are CUDA event intervals. The bridge and outer columns show the same stages on the wall clock and in CUDA events. The last column subtracts all recorded GPU intervals from wall time per trial. It includes host work, waits and transfers outside those intervals. It cannot isolate CPU spin time.

| Workload | K | Trace | Commit | Bin1 | Gram | Bridge + outer wall | Bridge + outer GPU | Wall minus GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SHA-256 16K | 256 | 0.78 | 8.10 | 0.45 | 0.25 | 82.64 | 35.74 | 48.16 |
| SHA-256 64K | 256 | 2.37 | 30.87 | 2.76 | 0.91 | 150.52 | 92.29 | 60.38 |
| SIMON 64K | 256 | 1.68 | 20.25 | 1.76 | 0.55 | 119.48 | 65.01 | 55.78 |
| BLAKE3 64K | 256 | 1.96 | 21.61 | 1.95 | 0.61 | 123.93 | 68.91 | 57.68 |
| SHA-256 16K | 1024 | 0.80 | 8.56 | 0.46 | 0.50 | 87.14 | 37.56 | 51.24 |
| SHA-256 64K | 1024 | 2.34 | 32.59 | 2.75 | 2.29 | 153.08 | 93.24 | 62.12 |
| SIMON 64K | 1024 | 1.65 | 20.95 | 1.78 | 1.28 | 120.18 | 65.42 | 56.75 |
| BLAKE3 64K | 1024 | 1.89 | 23.09 | 2.01 | 1.48 | 128.49 | 71.16 | 60.25 |

**Historical comparison.** At K=1024, `28c3bf6` measured 53.37 ms for SHA64 with an 84,912-byte proof. It used 128-coordinate native images on the witness. Its 15.55 ms bridge and outer figure was GPU time, with 23.24 ms elapsed. The dual-prime B4, four rank-20 Q36 maps and joint opening in `a27e392` took 364.62 ms end to end. The revised sampler and workspace in `157ff73` brought that to 318.26 ms. The current changes keep the latter revision's proof bytes and challenges compatible.

**Commitment.** The K=1024 SHA64 GPU commitment fell from 98.82 to 32.59 ms. [B4](ampere/b4_imma.cuh) packs the four residue classes, computes 16 frequencies at a time and transposes in shared memory for unsigned byte products. A separate inverse transform writes the centered images. [Q36](ampere/q36_imma.cuh) packs the first slot transform into five byte planes, sums nine product diagonals in INT32 and reduces them modulo 2³⁶ − 303. The smaller recursive products retain the scalar kernel. [Signed INT8 products](ampere/image_weights.cuh) apply the transpose to the opening weights. The [cascade](ampere/cascade.cuh) combines the retained Q36 images on the GPU and folds FastBool's packed columns directly.

**Opening.** The K=1024 SHA64 wall time for the bridge and outer stages fell from 196.69 to 153.08 ms. The median difference between wall time and summed GPU events fell from 98.15 to 62.12 ms. A separate warm diagnostic measured 26.76 ms inside the joint opening, including the response. The checker spent 30.89 ms in the corresponding code. The 13 prefix roots bind intermediate images, masks and evaluations before their challenges. Keeping only the last reset would omit earlier bindings. This build retains all 12,083 initial rings in that case. The four folds reduce the ring counts to 2,168, 790, 512 and 439. Other cases start with 11,571 rings.

The [CUDA adapter](ampere/cap_device.inc) keeps public keys at their largest installed size, stages small transfers in pinned memory and reuses prefix and padded column buffers. CUDA expands the p61 weights, sums their radix-64 limbs and retains the first projected form for sumcheck. The host still checks exact quotients and carries, hashes the transcript, draws challenges and samples the response. The terminal sampler uses `σ² ≥ 144 ‖shift‖₂²` and `log M = 289/288`. The 112 warm proofs averaged 2.75 attempts with a maximum of nine. The standalone readers embed [public slot rows](ampere/cap_keys.cpp), use AVX2 or NEON for [projections](ampere/cap_dot.inc) and [transposes](ampere/lift_transpose.inc), and expand the scalar weights one ring at a time.

**Allocation.** At K=1024 on SHA64 the [main workspace](ampere/gpu_cuda.hpp) reserves 5,660,778,500 bytes. The cap reuses 128 MiB of that workspace and adds 80 MiB of scratch plus installed keys. Peak explicit allocation is 5,792,598,020 bytes. The CSV excludes pinned host memory, the CUDA context and driver allocations.

### Wire and implementation

* **Block maps.** The degree-256 B4 map uses both 31-bit primes, rank seven for K=256 and eight for K=1024. Interleaving four degree-64 rings into the four cosets of X⁴ lets the same degree-64 challenges act on both B4 images. [CUDA](ampere/q36.cuh) converts each inverse transform to centered coefficients.
* **Outer maps.** The modulus is 2³⁶ − 303 and each rank-20 image has 1,280 coordinates. Three partial transform stages give eight degree-eight factors. The [cascade](ampere/cascade.cuh) keeps digit tables on the device. CUDA contracts the three radix-4,096 key limbs and their transpose. The host checks the exact integer division and carries. Each layer binds the evaluations before the column challenge and the reset before the equation weights.
* **Terminal opening.** The v5 file sent 22–23 separate commitments, each with two evaluations. It already reconstructed an implicit Schnorr nonce. In the new profile, the bank, input, auxiliary, evaluation and reset prefixes have separate Fiat–Shamir deadlines. Each prefix gets a blinded 1,728-byte root before its next challenge. The checker expands the final factored column weights and verifies a single equation against these ordered roots. It never accepts a prover-supplied weight table.
* **Joint proof.** [The adapter](ampere/compact36.py) shares the [SparkProve R36 opening](../../apps/sparkprove-zkml/csrc/cap.cpp) with [RV64IM](../../apps/rv64im-zkvm/). It encodes terminal bytes in two balanced base-85 digits. Prefix roots use rank six with 23 blinding rings. A radix-64 lift connects the three p61 components to the R36 checks. Four short-challenge folds use rank-five column keys and reduce 32 → 12 → 6 → 4 → 3 columns. Each hop tucks the column images and mask into one root and the row evaluations into another. The three rank-27 leaves share a Gaussian response. The verifier enforces its coordinate and norm bounds, reconstructs the nonce images, checks the challenge digest, and requires canonical padding, Rice coding and EOF.
* **Compatibility.** The new inner domain is `spliff/r36/p61-prefix/v2`. Use the earlier verifier for compact v1 proofs. The outer B4 and Q36 ranks, the prefix ordering and the leaf rank are unchanged. The adapter pins the v2 fold schedule independently of the shared application. The variance fits the coordinate and norm checks at rank 27. The [Lean rejection theorem](../../lean/Spliff/PaperProofs.lean) has additional distributional hypotheses for its tail bound.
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

The harness checks all 16 deterministic warm-ups against [the CPU-opening vectors](ampere/cap.sha256). Set `SPLIFF_CPU_CAP=1` to run the cap on the CPU for comparison. Set `SPLIFF_CHECK_TRACE=1` to check the full trace, centered B4 images and projection on the SPLIFF warm-up. Set `SPLIFF_SCALAR_B4=1` for the scalar B4 reference. Use `CONE_PROFILE=1` to log ring counts and cumulative timings. Leave these variables unset for the measured path. For compatibility testing, stage a second directory with `--shared-v5`. Its harness uses the Linux v5 vectors and its own checker.

For one case run `prove256.exe prove sha16 both 0 sample` followed by `verify256.exe verify sha16 both 0 sample`. The single-file form is `verify256.exe check sha16 spliff 0 sample.spliff.proof sample.public`. Substitute 1024 for the other arity.

Copy the results to the source host. For an independent reader, stage a fresh directory and run `sh host.sh` inside it with Homebrew GCC and the system C compiler on Apple silicon. From the source directory run the following for the default profile.

```sh
python3 -B ampere/report.py /path/to/results --readers /path/to/verifiers > native.csv
python3 -B ampere/tamper.py /path/to/results --bin /path/to/verifiers --probes 25 --timeout 1
```

### Validation

CPU and CUDA openings produced identical files for all 16 deterministic vectors. Full trace, centered B4 and Bin1 comparisons passed for all eight workload and arity pairs. The independent macOS readers accepted all 112 fresh proofs and all 16 deterministic warm-ups. The [repository mutation suite](../../scripts/test_proof_tampering.py) rejected all 3,200 changes across those 128 files. Each control had five frame edits, eight single-bit edits, four multi-bit edits and eight public-record edits. Each verifier invocation had a one-second timeout. A separate `--shared-v5` build matched all 16 Linux v5 vectors.

The [layout regression](../../apps/rv64im-zkvm/security.py) with `--profile` matched all five stages and response bounds at both ring counts. This checks dimensions and arithmetic only. It supplies no post-quantum bit estimate.

## Lean circuits on Ampere

[The paired comparison](rtx3080_compact.csv) uses the same columns as the [paper record](rtx3080.csv). The latter stays at 16 rows. Use the comparison file for speedups, since the terminal opening in this checkout has changed. The current inner domain is `spliff/r36/p61-prefix/v3` with column widths 32, 12, 8, 6 and 3. The opening still uses dual-prime B4 and four Q36 maps. Proof sizes exclude the public record.

### Weighted-addition results

Each pair is **SPLIFF / matched-CRS FastBool**. The RTX 3080 ran one deterministic warm-up per arm and seven trials with fresh coins on the same fresh batch, alternating the leading arm. Proving covers input-plane staging through proof close. Fixture preparation and key setup are outside the timer. GPU totals sum CUDA event intervals within each trial. The verifier ran separately on Linux on eight physical performance cores of a Core i9-12900. Each cell is a median.

| Batch | K | Wall ms | GPU ms | Verify ms | Proof bytes |
|---|---:|---:|---:|---:|---:|
| SHA-256 16K | 256 | 88.49 / 90.99 | 41.76 / 45.19 | 31.61 / 31.51 | 110,602 / 111,024 |
| SHA-256 64K | 256 | 172.95 / 181.88 | 109.56 / 123.47 | 34.62 / 34.95 | 111,005 / 111,387 |
| BLAKE3 16K | 256 | 83.13 / 85.25 | 36.85 / 39.41 | 27.06 / 27.12 | 110,504 / 110,930 |
| BLAKE3 64K | 256 | 153.12 / 160.71 | 87.42 / 97.85 | 29.52 / 30.11 | 110,912 / 111,337 |
| SHA-256 16K | 1024 | 93.86 / 93.77 | 42.49 / 46.49 | 27.63 / 27.65 | 110,543 / 111,037 |
| SHA-256 64K | 1024 | 174.85 / 193.12 | 107.35 / 129.21 | 30.27 / 31.05 | 110,911 / 111,402 |
| BLAKE3 16K | 1024 | 87.07 / 89.97 | 38.04 / 40.83 | 27.89 / 27.59 | 110,464 / 110,943 |
| BLAKE3 64K | 1024 | 152.61 / 161.50 | 89.65 / 105.18 | 29.73 / 30.29 | 110,865 / 111,351 |

At K=1024, SHA-256 64K used 20 B4 blocks per column, down from 27 for standard Lean. SPLIFF wall time fell from 232.65 to 174.85 ms (24.8%). BLAKE3 64K went from 19 blocks to 16 and from 170.32 to 152.61 ms (10.4%). The fastest compact 64K medians were **378,933 SHA-256/s** at K=256 and **429,448 BLAKE3/s** at K=1024.

The compact SHA-256 64K trace at K=1024 took 3.89 ms on the GPU, compared with 5.45 ms for the ordinary Lean trace and 2.33 ms for the native specialized circuit. The outer opening alone took 105.14 ms on the wall clock. The earlier 84,912-byte result in the historical comparison uses a different opening. This sweep missed the 48 ms wall, 33 ms GPU, 85 KB proof and 7.5 ms verification targets.

Across 28 workload and arity pairs, the padded W and V planes, centered B4 digits and Bin1 coordinates matched the reference paths. The 16 native vectors remained byte-identical. The [40 Lean vectors](ampere/lean.sha256) pin deterministic proofs for this opening. Standalone Linux verification succeeded for 392 fresh proofs and 56 warm-ups without witness replay. Other CPU work averaged 0.05 cores during the sweep. For each of the 56 configurations the first fresh proof passed its positive control and rejected all 25 mutations, giving **0 false accepts in 1,400 probes**.

### Statements

| Workload keys | Slots | Private bytes per instance | Public record |
|---|---:|---|---|
| `sha16`, `sha64` | 27,136 | 32 message bytes | SHA-256 digest |
| `sha16l`, `sha64l` | 27,648 | same | same |
| `sha16c`, `sha64c` | 20,272 | same | same |
| `blake3` | 18,688 | 64 message bytes | BLAKE3 digest |
| `blake16l`, `blake64l` | 18,944 | same | same |
| `blake16c`, `blake64c` | 15,472 | same | same |
| `simon` | 17,408 | 16 key bytes | plaintext and ciphertext |
| `simon128` | 8,704 | none, fixed schedule | plaintext and ciphertext |
| `rv64im` | 4,416 | three little-endian 64-bit words x, y, z | low 64 bits of (x × y + z) XOR y, little endian |

Keys containing `16` run 16,384 records. The others run 65,536. The four native keys keep their existing wire identifiers. The native hash circuits specialize constant inputs at construction. The Lean hash circuits carry all 768 input slots. The verifier batches independent equations for the IV and, for SHA, the complete padding and length alongside the 256 output equations. Only the message is private. For fixed-key SIMON the plaintext is public and an external witness file is empty.

### Circuit checks and limits

[Staging](ampere/lean_cones.py) runs both modes of [the Lean emitter](../../lean/EmitCone.lean). It checks the four issued files byte for byte, runs the independent weighted reference, and checks each kernel digest and dimension. The staged names `sha256_compact.cone` and `blake3_compact.cone` retain the emitter's hyphenated CONE1 keys. The prover and parameter generator load the pinned programs. Each standalone reader embeds the digests and signed reverse programs, with no CUDA context, descriptor file or witness at verification time.

Each group of n slots emits n−1 direct digits and the low bit of the weighted remainder. Only prior Boolean exports feed the next group. The loader preserves the signed Horner chain, including +2, in the field transpose. The [device adapter](ampere/lean_trace.cu) gives the Lean compressors a warp-interleaved array view, with 32 records per thread. Both weighted shapes end with a half tile. The transpose zeroes each out-of-range row before B4, Bin1, Gram and the fold.

* **V1–V5.** The GPU checks the projection norm against 9,216 per block. The Gram kernel mirrors the triangle. For binary W and signed challenges bounded by 127, each Z coordinate is bounded by 127K and each block norm by 256 × 127K. The B4 residue and signed projection accumulations remain within range. The commitment maps and projection equations are unchanged.
* **V6–V8.** [The host test](ampere/cone_test.cpp) checks the original signed equations and the packed transpose on arbitrary extension-field assignments. For Boolean V, the folded virtual entries have magnitude at most 127K and Gram entries at most the live height m. The test checks the padded integer lift inequality before mixing. Staging checks the input sum and residual for each weighted group under the integral slot bound and Boolean predecessor hypothesis of the induction. The largest groups have 34 slots for SHA and 33 for BLAKE3.
* **Scope.** These bounds do not establish the hypotheses on arbitrary hidden openings. In particular, the compact reader has no independent proof of hidden V1/V3 norms, V2 symmetry or general virtual range. The [paper](../../paper/sections/05_closure.tex) describes the remaining soundness conditions. Use test data.

### Reproduce the comparison

Use Python 3.12 or newer, a Git checkout containing `7129425`, Visual Studio 2022 Community, LLVM 22 with OpenMP and CUDA 13.1. Run `python3 -B ampere/stage.py /path/to/new-build` from this directory with Lean and Lake available. In the staged directory build with `build.cmd`. The extra trace module uses Clang's NVPTX target and NVIDIA's assembler once for both arities. Run `powershell -NoProfile -ExecutionPolicy Bypass -File with_lock.ps1 -Script measure.ps1` in a dedicated directory below the shared benchmark pool. The wrapper waits for the exclusive file lock and the script waits for four idle samples. For a separate diagnostic use `SPLIFF_CHECK_TRACE=1` with `bench.ps1 -Lean -Phase prove -Out parity` under the same lock.

Build a separate Linux copy with `sh host.sh` in its staged directory. Copy the results to Linux. From this source directory, with the benchmark lock held, pin eight OpenMP workers to eight idle physical cores and include their siblings in the process affinity mask. Run the following commands using the same results directory and reader binaries.

```sh
export OMP_NUM_THREADS=8 OMP_PROC_BIND=true OMP_PLACES=cores OMP_WAIT_POLICY=ACTIVE
python3 -B ampere/report.py results --lean --readers /path/to/readers --quiet > comparison.csv
python3 -B ampere/tamper.py results --bin /path/to/readers --trial 1 --probes 25 --timeout 2
```

The reader timer includes file I/O and all checks. Each invocation starts a new process. The timer excludes process startup. The report rejects a run with more than half a core of other work before or during the sweep. The optional `--extended` flag adds per-stage minima and maxima for profiling.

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
