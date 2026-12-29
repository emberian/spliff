# Linux CPU, Vulkan and XDNA 2

The compact prover takes private messages or keys and writes proofs of **84,672–85,392 bytes** for the measured batches. A standalone CPU verifier reads a proof and a public batch. It evaluates public linear forms using a precompiled transpose of the gate equations. It needs no input seed, private file, forward trace, prover state, GPU, NPU or sampling table.

**Research prototype.** Removing public replay closes the input-disclosure problem in the file format. End-to-end zero knowledge and soundness remain unproven. The verifier checks field identities and the terminal response bounds. The prover enforces the Bin1 norm bound and produces balanced digits. There is no independent verifier proof of every hidden digit range, the integer lifts, or bitness of every hidden witness entry. The masking distribution has no security-level estimate. **The commitment parameters give no Module-SIS binding** at the norms the verifier accepts, as the [parameter estimate](#parameter-estimate) shows. Keep production secrets out of this experiment.

## Statements and files

Every public file contains exactly 32 bytes per instance in batch order, with no header or seed. Both arities use the same order. The K=256 and K=1024 executables group the instances into different numbers of columns. The two SHA batches have 16,384 and 65,536 instances. The others have 65,536.

| Workload | Private record | Public record | Relation |
|---|---|---|---|
| `sha16`, `sha64` | 32-byte message | 32-byte digest | SHA-256 with standard IV and padding for 256 bits |
| `blake3` | 64-byte message | 32-byte digest | Unkeyed BLAKE3 of one full block |
| `simon` | 16-byte key | 16-byte plaintext followed by 16-byte ciphertext | SIMON-128/128 with the key schedule in the circuit |

SIMON uses little-endian 64-bit words in x, y order and the first two round keys in schedule order. Hash digests are ordinary bytes. The prover checks external records against native implementations before tracing. Each proof binds the entire public file, circuit digest, profile, arity, arm and test mode. Public input lengths are 524,288 or 2,097,152 bytes. Proof sizes below exclude the public instance.

## Measurements

On the RX 6750 XT, **SPLIFF proved 65,536 SHA-256 instances in 114.93 ms** at K=1024, or **570,231 instances/s**. The prior median was 425.82 ms. The 16K batch took 42.73 ms at K=1024 and 43.60 ms at K=256. On the Radeon 890M, the 64K median at K=1024 fell from 1,085.6 to 522.79 ms.

Each pair gives **SPLIFF / FastBool** medians in milliseconds unless marked as bytes. SPLIFF had the lower median in all eight pairs on each GPU. The [RX 6750 XT results](rx6750xt.csv) and [Radeon 890M results](zen5-vulkan.csv) include per-stage timings, trial ranges, throughput, sampling attempts and CPU verification.

| Batch | K | Proof bytes | RX wall | RX bridge + outer | 890M wall | Verify i9 | Verify Zen 5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SHA-256 16K | 256 | 84,768 / 85,152 | 43.60 / 47.12 | 21.66 / 25.29 | 150.78 / 154.19 | 4.90 / 5.17 | 5.80 / 5.91 |
| SHA-256 64K | 256 | 85,008 / 85,392 | 127.31 / 146.10 | 52.68 / 72.09 | 547.51 / 576.26 | 6.43 / 7.48 | 6.82 / 7.61 |
| SIMON 64K | 256 | 84,912 / 85,392 | 88.02 / 101.54 | 35.42 / 49.14 | 377.76 / 397.58 | 5.95 / 6.66 | 6.28 / 6.69 |
| BLAKE3 64K | 256 | 84,912 / 85,392 | 93.30 / 107.13 | 37.06 / 51.93 | 404.71 / 429.86 | 5.98 / 6.71 | 6.39 / 6.71 |
| SHA-256 16K | 1024 | 84,672 / 85,200 | 42.73 / 48.06 | 19.80 / 25.23 | 173.69 / 180.73 | 5.03 / 5.16 | 5.55 / 5.53 |
| SHA-256 64K | 1024 | 84,912 / 85,392 | 114.93 / 143.96 | 39.26 / 67.96 | 522.79 / 585.69 | 6.54 / 7.58 | 6.94 / 7.66 |
| SIMON 64K | 1024 | 84,816 / 85,392 | 79.21 / 99.22 | 29.37 / 46.09 | 350.78 / 388.37 | 6.11 / 6.68 | 6.57 / 6.84 |
| BLAKE3 64K | 1024 | 84,864 / 85,392 | 86.93 / 109.41 | 31.70 / 51.94 | 378.93 / 424.31 | 6.13 / 6.81 | 6.39 / 6.91 |

### Comparison with the prior RX run and Ampere

The [RTX 3080 measurements](../cuda-tensorcore/rtx3080.csv) use the same compact proof sizes. At K=1024 the SHA-64K wall-time ratio fell from 7.98× to 2.15×. The RX and RTX results are separate host runs, and the RTX 3080 was on a PCIe Gen 3 x16 link. GPU timestamps cover intervals within the wall time.

| SPLIFF | Prior RX wall | RX wall | RX speedup | RX GPU total | RTX wall | RTX GPU total |
|---|---:|---:|---:|---:|---:|---:|
| SHA-16K, K=256 | 154.21 | 43.60 | 3.54× | 33.39 | 23.56 | 16.23 |
| SHA-16K, K=1024 | 160.13 | 42.73 | 3.75× | 31.78 | 23.09 | 15.24 |
| SHA-64K, K=256 | 445.34 | 127.31 | 3.50× | 113.24 | 60.09 | 51.71 |
| SHA-64K, K=1024 | 425.82 | 114.93 | 3.71× | 100.67 | 53.37 | 43.91 |

| SHA-64K SPLIFF, K=1024 | Prior RX | RX | RTX 3080 |
|---|---:|---:|---:|
| Trace, host interval | 25.04 | 3.53 | 3.35 |
| Trace, GPU | CPU trace | 1.84 | 2.34 |
| Commitment, GPU | 218.32 | 36.14 | 14.47 |
| Bin1, GPU | 19.52 | 11.18 | 2.75 |
| Gram, GPU | 17.56 | 11.49 | 2.19 |
| Bridge + outer, wall | 96.45 | 39.26 | 23.24 |

Commitment accounted for 182.19 ms of the reduction in GPU time. It remains the largest GPU interval. Bin1 and Gram together took 22.70 ms. Reaching 600,000 instances/s requires a wall time below 109.23 ms. The RX SHA-64K medians in the two batches were 115.89 and 114.04 ms. Eight of 15 measured trials finished below 115 ms, and the full set ranged from 113.37 to 122.21 ms with 1–11 sampling attempts.

**Method.** Both arms used the same fresh batch for each workload and arity. They alternated order, with fresh private coins on each trial. Each invocation ran one warm-up. The RX report pools seven and eight timed trials on two independent batches. The 890M report uses seven timed trials on one batch. Previous RX and 890M results used eight trials and 12 threads with passive waiting. The new runs used close core binding and active waiting, with eight threads on a Core i9-12900 (GCC 14.2, RADV NAVI22, Vulkan 1.3.289) and twelve on a Ryzen AI 9 HX PRO 370 (GCC 15.2, RADV STRIX1, Vulkan 1.4.335). Both requested wave32.

**Timing boundaries.** Wall time starts at binding the public statement and includes transfers, sampling, retries, transcript work and proof file output. Input generation and validation, CDT loading, the fixed circuit digest, public key setup, Vulkan pipeline creation and verification are outside this interval. GPU timestamps exclude CPU waits and transfers outside the timed commands. The host trace interval also includes statement and mask setup. `gpu_commit` includes the initial mask bank and recursive images. `gpu_fold` covers W and V across two host stages. `gpu_init` includes the SPLIFF target or FastBool Hamming initialization. `gpu_aux` measures the side commitment. The report computes `gpu_total`, `gpu_gram_bin1` and `bridge_outer` for each trial before taking medians. Throughput uses the median wall time.

**Verification.** Each final proof was read with its public file in nine separate CPU processes. All 288 RX and 144 890M checks accepted. The verifier timer starts before opening the files and runs through the terminal checks, excluding process startup and teardown. The files may be cached. Medians ranged from 4.90 to 7.58 ms on the i9 and 5.53 to 7.66 ms on Zen 5. One i9 check and three Zen 5 checks reached 8 ms. The respective maxima were 8.03 and 9.60 ms. All 16 proofs from the first batch on each machine also verified from a directory containing only the two standalone executables, proofs and public files.

**XDNA 2.** The [earlier XDNA 2 results](zen5-xdna2.csv) cover the separate HRX schedule with 20 host threads and 16,384-bit panels. Those deterministic runs used the NPU for integer Gram and predate the Vulkan changes. The current 890M measurements use Vulkan throughout the large table computations.

## Zen 5 CPU only

The [CPU measurements](zen5-cpu.csv) use the compact wire on a Ryzen AI 9 HX PRO 370 with GCC 15.2. No GPU or NPU participates. SPLIFF took 18.8–27.0% less wall time than FastBool across the eight pairs. The table gives **SPLIFF / FastBool** medians in milliseconds.

| Batch | K | Prove | Bridge + outer | Verify |
|---|---:|---:|---:|---:|
| SHA-256 16K | 256 | 256.35 / 316.28 | 117.69 / 182.40 | 5.92 / 6.58 |
| SHA-256 64K | 256 | 965.80 / 1,202.70 | 393.80 / 666.22 | 6.87 / 7.67 |
| SIMON 64K | 256 | 663.75 / 817.49 | 258.85 / 434.79 | 6.33 / 7.24 |
| BLAKE3 64K | 256 | 705.44 / 877.16 | 276.80 / 466.39 | 6.19 / 6.75 |
| SHA-256 16K | 1024 | 268.66 / 333.92 | 110.44 / 191.99 | 5.61 / 5.63 |
| SHA-256 64K | 1024 | 897.69 / 1,205.92 | 308.20 / 660.36 | 6.92 / 7.68 |
| SIMON 64K | 1024 | 600.15 / 817.79 | 216.98 / 430.17 | 6.41 / 6.85 |
| BLAKE3 64K | 1024 | 643.36 / 881.20 | 230.10 / 466.00 | 6.83 / 7.01 |

Each pair shared a fresh batch. The arms alternated for one warm-up and five measured trials with fresh coins. Wall time includes statement binding, sampling, retries and proof file output. It excludes input preparation, public key and CDT setup, and verification. Each total and combined interval is a median of complete samples. The shared host had 12–16 runnable tasks at the start of nine of the ten initial SHA-16K K=256 samples. Those medians were 651.88 / 716.54 ms. The table and CSV use a repeat of that entire pair with 1–3 runnable tasks. The CSV records the median one-minute load average.

All 16 deterministic proofs matched [the compact hashes](compact.sha256). Each of the 16 fresh proofs passed nine independent verifier invocations. Three per-file medians were below 6 ms. One check took 11.37 ms. The other 143 took less than 10 ms. With the same options as `make tamper`, the CPU verifier accepted all 16 positive controls and rejected all 13,980 mutations.

**Reading the stages.** `trace` includes statement and mask setup. `commit` includes recursive images and Bin1 challenge expansion. `bin1` includes the projection norm check. `gram` includes FastBool slicing where applicable and the side commitment for both arms. `fold` measures the SPLIFF witness fold. `leaf` includes the cone fold or Hamming initialization and the leaf rounds. `outer` includes the Gaussian opening and proof write. The XDNA CSV preserves the historical NPU measurements and adds `cpu_kat_total_ms` from one deterministic host run per arm. Subtracting `panel_ms` from the NPU total includes every other proving stage.

The CPU traces 512 instances together and transposes each group of gates back into the wire's column order. Gram and Bin1 share a 6 × 4 popcount kernel. The compact binary image uses rotated byte tables for the four degree-32 outputs. Signed images and the cubic-field ring rounds use IFMA with explicit limb splits. The sumcheck folds rows in place while contracting the next round. The separate raw B4 path uses GFNI and register lookups for the first five NTT levels.

To reproduce the CPU trials and verifier timings on a native build, start with an unused output directory.

```sh
make -j4 compact-cpu
make check check-wire kat-host THREADS=12
mkdir cpu
for k in 256 1024; do
  for w in sha16 sha64 simon blake3; do
    OMP_NUM_THREADS=12 OMP_PLACES=cores OMP_PROC_BIND=spread OMP_WAIT_POLICY=PASSIVE \
      GLIBC_TUNABLES=glibc.malloc.hugetlb=1 \
      ./cone-host"$k" prove "$w" both 5 "cpu/$k-$w" >> cpu/runs.csv
  done
done
VERIFY_THREADS=12 python3 -B - <<'PY'
from pathlib import Path
from benchmark import verify_files
with Path("cpu/runs.csv").open("a") as log:
    verify_files(Path("cpu"), False, log)
PY
make tamper OUT=cpu
```

## Build and run

Use x86-64 Linux, GNU make, C++20 with OpenMP, OpenSSL development files and Python 3.10+. Vulkan needs 1.4 headers, the loader, `glslc` and `spirv-val`. The shaders target Vulkan 1.3. Set `VULKAN_SDK` and add its `bin` to `PATH` for a non-system SDK. Use a clean build when changing compiler, architecture or SDK. The GPU needs wave32, 512 invocations per group, 64 KiB shared memory, integer dot products, shader int64 and 64-bit timestamps.

```sh
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.x86_64.json
export EXPECT_RX=1
export OMP_NUM_THREADS=8 VERIFY_THREADS=8
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=ACTIVE
make -j4 compact
make check check-wire THREADS=8
python3 -B crosscheck.py gpu
SPLIFF_ONE_READ=1 python3 -B crosscheck.py gpu
python3 -B benchmark.py results/rx-a --trials 7
python3 -B benchmark.py results/rx-b --trials 8
mkdir results/rx
cat results/rx-a/runs.csv results/rx-b/runs.csv > results/rx/runs.csv
python3 -B benchmark.py --report results/rx
make tamper OUT=results/rx-a
make tamper OUT=results/rx-b
```

For the 890M, unset `EXPECT_RX`, select the installed Radeon ICD and set `OMP_NUM_THREADS=12 VERIFY_THREADS=12`. Use a single seven-trial batch for the 890M report. Use a new directory for each benchmark. `make compact-cpu` builds the host provers, verifiers and CDT. `make cone-verify256 cone-verify1024` builds just the verifiers. Their public parameters are generated from source at build time and linked into the executables. Use `ARCH=x86-64-v3` for an AVX2 build.

```sh
# Fresh random inputs in memory. Only the public file and proofs are saved.
OMP_NUM_THREADS=12 OMP_WAIT_POLICY=PASSIVE ./cone-gpu256 prove sha16 both 0 sample
OMP_NUM_THREADS=8 OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=ACTIVE \
  ./cone-verify256 verify sha16 both 0 sample

# Explicit private fixture for a test. The witness file is created with mode 0600.
./cone-host1024 fixture simon both 0 batch
./cone-gpu1024 prove simon both 0 receipt batch.public batch.witness
./cone-verify1024 verify simon both 0 receipt batch.public
./cone-verify1024 check simon spliff 0 receipt.spliff.proof batch.public
```

Choose `spliff`, `fastbool` or `both`. Trial zero runs once, followed by the requested number of warm trials. Use fresh prefixes. Generated fixtures require new files and each trial replaces its proof. Keep any explicit witness file private. Ordinary proving uses OpenSSL randomness. Deterministic `kat` and `npu-kat` use public test inputs and coins in a separate domain. Only `verify-kat` or `check-kat` accepts them.

## What the compact verifier checks

1. The transcript binds the public instance and the CONE1 digest. The prover commits to block images C of the packed witness W before drawing the Bin1 projection J. It then binds Y = JW, the SPLIFF Gram G where applicable, the Libra coefficients and two dummy entries. A mask bank for the outer reductions is committed before any of those challenges.
2. The leaf uses masked quadratic sumcheck over the cubic field with modulus X³ − 5 over p = 2⁶¹ − 1. Two disjoint dummy rows mask the terminal linear values. The verifier checks the recurrence, terminal product and Libra evaluation. The transpose program combines output constraints, constants, gate weights and public inputs without evaluating forward gates.
3. **SPLIFF** draws signed byte weights α. Hop 0 uses Z = Wα with 18 columns at K=256 or 19 at K=1024. The equations use Cα, the corresponding projections and the randomized Gram and diagonal targets. **FastBool** starts with eight packed distance rounds. Its opening uses the full row and column equality product on W, including all K cubic-field column weights. Each weight has three 61-bit coordinates. The verifier evaluates the two equality factors separately.
4. Four reductions connect the initial opening to blinded terminal columns. The compact map uses four degree-32 negacyclic output polynomials over p. This replaces the raw reference’s two-modulus map for the compact protocol. Table heights are 65,536, 65,536, 16,384, 8,192 and 6,144. Each hop binds balanced digits of images and row evaluations before sampling its short ring combination. The next layer checks recomposition and carries forward the masked linear relation. Radices are 2¹⁶ and, at the final reset, 2⁸.
5. The terminal opening combines the image, value and mask equations into one Fiat–Shamir challenge. The sampler uses independent 128-bit cumulative distribution table draws with σ = 16,384 and a 14σ cutoff. It forms 512a + b and uses the combined variance for integer rejection with Q192 factors. The wire includes a 32-byte challenge and 9,472 signed 28-bit response coordinates. The reader checks canonical encodings, lengths, coordinate bounds, total squared norm and the recomputed challenge. CDT precision describes the sampler. The lookup and rejection code has no constant-time guarantee.

### Protocol boundaries and checks

The compact v4 wire uses a **native-field** image of 4 × 32 = 128 coefficients at both arities. All 128 participate in the image equation. The separate dual-CRT B4 block routines have 2 × Rank × 256 coordinates, with Rank 7 or 8. Those routines are covered by a full-coordinate regression. The compact timings measure the 128-coordinate protocol. It has no cross-modulus quotient witness or free quotient modulo a 36-bit prime.

The prior commitments to C and Y and the sampled α determine the image and projection targets for Z. Compact v4 has no separate `u_3` message committing to a tuple of Z, folded randomness and quotients. No such message was added to the benchmark wire. In `Cascade::fold`, the row evaluations are committed recursively before drawing the ring challenges. The resulting folded digits are committed before `equations` samples the next hop weights. Each sumcheck absorbs its transmitted endpoint and leading coefficient before sampling the next point. The reader uses the same transcript order and reconstructs the other endpoint from the claim.

The terminal map has four image rings and six base-field rings for the two cubic evaluations. Its blind-only suffix contains 36 rings, exceeding the ten equations by 26. Both parties check full image rank on that suffix in each of the 16 quadratic factors of X³² + 1. They also check that the independent pad and mask weights each span three base-field coordinates. These are linear rank checks. They do not establish hiding for the short sampling distribution or an MLWE security level. Before each acceptance draw the prover retries if 144 × ‖shift‖₂² exceeds the combined variance 16,384² × (512² + 1). The verifier checks the response bounds and has no access to the private shift.

### Parameter estimate

`python3 -B verify_params.py` reads the constants in `src/`, rebuilds the wire layout and estimates each commitment layer. It exits with status 1 for the parameters in this directory. The layout reproduces all 48 proof lengths in the three result files. The estimator reproduces the published Core-SVP block sizes of Kyber and of Falcon forgery to within 1.2%. Binding is Module-SIS in the ℓ₂ norm, treated as SVP in the q-ary lattice with the Chen root-Hermite factor. Bits are 0.257 b for block size b (Chailloux–Loyer). Laarhoven's 0.265 b is printed beside it.

**Binding.** Every layer has a 128-coordinate image over p. LLL reaches kernel vectors of norm 2^31.2 in that lattice. The verifier accepts terminal responses of norm up to 2^29.8, so two accepted responses can differ by 2^30.8, and a block size below 50 reaches that. No inner layer has a norm that the verifier enforces. At an opening norm of 2^38, which the estimate stipulates for every hop, LLL suffices for each. A 128-coordinate image resists block size 526 only for openings of norm at most 2^12.1.

**Hiding.** Each terminal image has 36 blind rings of signed bytes, or 9,216 bits, against 7,808 bits of image. By that count the blind suffix is in the regime of the leftover hash lemma and needs no Module-LWE assumption. There is no regularity proof for this ring. The rank checks above remain the only checked property.

**What 135 bits would take.** The second column has the smallest ranks and blind suffix that meet the estimates, in the smallest layout found by an exhaustive search over power-of-two inner heights (`--search`). These are estimates from the layout model. No build with these parameters exists, and the device image kernels assume rank 4.

| | `src/` | Meets the estimates |
|---|---:|---:|
| Stage-1 image, uniqueness norm 2^39 | 4 × 32, broken by LLL | 70 × 32 = 2,240, b = 1,077, 277 bits |
| Outer image, opening norm 2^38 | 4 × 32, broken by LLL | 40 × 32 = 1,280, b = 543, 140 bits |
| Blind suffix | 36 rings, statistical | 110 rings, Module-LWE, b = 536, 138 bits |
| Table heights | five, listed above | 65,536, 65,536, 131,072, 32,768, 16,384, 16,384 and 20,480 |
| Terminal images on the wire | 18 of 1,024 bytes | 20 of 10,240 bytes |
| Response | 9,472 coordinates of 28 bits | 26,432 coordinates of 29 bits |
| Proof bytes, 16 cases | 84,672–85,392 | 327,448–340,040 |
| Stage-1 ring products | 1× | 17.5× |
| Ring products in later layers | 1× | 88× |
| Layer-1 table entries | 32 million | 261 million |
| Verifier key | 5.3 MB | 129 MB |

The norms 2^38 and 2^39 are inputs, since the protocol has no extraction proof. The outer rank of 40 gives 130 bits at 2^39. If extraction also loses the ℓ₁ norm of a challenge difference, the terminal norm is 2^42.5 and rank 40 gives 102 bits. A blind suffix of 44 rings beyond the equations gives 58 bits.

The proof size follows from the image size. Each terminal column puts its image on the wire, and each earlier layer must hold the digits of the images below it. The verifier already recomputes the nonce image from the response and receives only its hash. The images that remain are the commitments on which the terminal challenge depends, so they cannot be omitted. A layout with none of them on the wire would not be a sound protocol and would still take 109,712 bytes.

## Device and CPU paths

**Trace.** [The trace shaders](src/trace.glsl) take bit planes of the original inputs and expected outputs. A 64K SHA batch uploads 4 MiB of these planes. Both the witness W and the cone V are generated in device memory. Each lane holds one bit position of 32 independent records. The 32 lanes cooperate on the same 32 records, using subgroup shuffles for rotations and a prefix scan for carries. SHA reconstructs both delayed counter wires. SIMON includes the key schedule. All three shaders check the output planes. Depending on the column height, the shader writes directly, transposes through shared memory or repacks two 16-record columns from each plane.

**Commitment.** [The key plan](src/image.hpp) and [binary image shader](src/image.glsl) implement the compact ring product modulo X³² + 1. Writing Z = X⁴ gives two cubics in Z per low coefficient. A Karatsuba split at Z⁴, seven Toom–Cook evaluation points and nine low products give 3 × 7 × 9 = 189 products. The plan folds interpolation denominators and the correction for complemented bits into the public key. The shader accumulates packed byte dot products, interpolates the ring coefficients and writes balanced digits directly to the next table. [The first recursive image](src/dense.glsl) uses rotated signed bytes with a bias correction. The remaining signed images split the longer products into bounded sums.

The benchmark uses `BMAC`. A workgroup stages strips of 32 columns for one of 21 factors. The 11.82 MiB expanded key is reused across tiles. Setting `SPLIFF_ONE_READ=1` selects a second schedule with 21 waves per workgroup and requires at least 672 invocations. The waves share eight columns and read each witness strip once for the binary commitment. In a SHA-64K K=1024 test this schedule took about 45 ms for commitment versus 35 ms for the default. The number of shader loads does not measure DRAM traffic. Cache residency and external bandwidth were not measured.

**Binary reductions.** [Gram and Bin1](src/binary.glsl) stage two 64-column strips of 1,024 bits each in 16 KiB of shared memory. Each thread accumulates an 8 × 4 rectangle with four-word AND and population count operations. Gram schedules the upper triangle of tiles. Bin1 subtracts paired masks and skips the padded strips of the last block. The 4 MiB projection is shared by all blocks. The device checks the projection norm and side-table total.

**Bridge and outer opening.** The signed fold writes the padded column order directly. The [dispatch schedule](src/outer_gpu.inc) batches dependent images before submitting, keeps upload and readback buffers mapped and passes round challenges in push constants. The first digit round reads the digit and weight buffers directly. Reduced messages go to a small host-visible buffer, and the CPU finishes the last 256 pairs or fewer. The CPU also handles Fiat–Shamir, the gate transpose, public I/O evaluation, FastBool’s initial distance rounds, private randomness and the Gaussian opening. The verifier streams the Bin1 masks and builds the gate weights in tiles.

## Regression checks

- `make check` covers arithmetic, mixer and fold tails, both Gram terms, B4 folding at every coordinate, ring transposes, both the partial NTT and the packed binary image against direct convolution, Bin1, Libra, the CDT, the exact shift threshold and rank checks. `make check-wire` checks a private SHA fixture against Python, rejects incorrect witnesses, removes the witness before verification and tests randomness, domain separation and malformed files.
- `make kat`, `make kat-host` and `make kat-npu` compare against [the proof hashes](compact.sha256). Both GPU schedules matched all 16 hashes on each GPU. Each proof also passed CPU verification. Use `python3 -B crosscheck.py gpu --out results/gpu` to retain test files. XDNA 2 requires the AMD XDNA driver, HRX device access, LLVM objcopy, `fastflow-sdk==0.1.0` and NumPy 2.
- `make tamper` runs the repository tampering script with `--samples 256 --multi 64 --tamper-public` on each set of 16 fresh proofs. Across two RX batches and one 890M batch, all 48 positive controls passed and all 41,940 proof and public-file mutations were rejected. There were zero false accepts. These checks cannot establish cryptographic soundness.

## Raw reference compatibility

The current [raw v2 pins](raw-v2.sha256) use an earlier transcript label. With the current working-tree label, the SHA and SIMON CPU audits and standalone verifiers pass, but the raw runner fails its pinned digest check. A separate build using the earlier label matched both proofs and both public files. The compact fixtures pass with the current label.

`make run-cpu` uses AVX-512 VNNI and VPOPCNTDQ. `make run-vk` exercises the raw Vulkan schedule. `make compare` rotates CPU, Vulkan and both hybrid schedules, checking the wire, intermediate projection and folded cone. `make npu` combines GPU commitment, XDNA Gram and CPU projection and folding. These targets run SHA and SIMON and check [the raw v2 digests](raw-v2.sha256). The v2 transcript binds the full profile and includes V6 in the quadratic reduction. The explicit integer verifier still checks each relation.

`make compat` builds the original v1 transcript separately and checks [the original reference hashes](../wire.sha256). Raw proofs disclose the intermediate arrays. The raw runners require a directory free of existing proofs and remove the generated proof after checking. For a retained v2 receipt use `make cpu && ./cone-cpu cpu sha 1 && ./cone-cpu verify sha 0`.
