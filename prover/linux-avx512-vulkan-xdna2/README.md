# Linux B4 and Q36 prover

**Experimental v5 profile.** The two arms share the same commitment maps, carry equations, terminal response format and standalone CPU verifier at each arity. There is no security certification for this wire. The requested 135-bit post-quantum and 148-bit classical thresholds remain unverified. The existing [parameter script](verify_params.py) describes the earlier profile. Keep real secrets out of these experiments.

The measured files exceed the 95–120 KB goal. The terminal check uses one aggregated opening, while the transcript still carries 22 or 23 individually committed columns and their evaluations. Several standalone verification medians also exceed 10 ms.

## Measurements

Each pair is **SPLIFF / FastBool**. Timings are medians in milliseconds. The proof column gives exact file lengths excluding the public batch. File lengths agree across the measured backends for each workload, arity and arm.

SPLIFF had the lower median wall time in all 24 pairs. Compared with FastBool, the reduction was 1.1–8.7% on the RX 6750 XT, 9.8–15.1% on the Zen 5 CPU and 3.2–6.9% on the 890M. These are comparisons within v5.

### Proving time and file length

| Batch | K | Proof bytes | RX 6750 XT | Zen 5 CPU | Radeon 890M |
|---|---:|---:|---:|---:|---:|
| SHA-256 16K | 256 | 294,856 / 295,240 | 348.09 / 351.93 | 1098.32 / 1240.74 | 796.63 / 840.53 |
| SHA-256 64K | 256 | 303,976 / 304,408 | 754.92 / 791.27 | 3288.87 / 3842.91 | 2516.71 / 2674.26 |
| SIMON-128 64K | 256 | 295,144 / 295,528 | 564.34 / 593.21 | 2309.36 / 2630.85 | 2471.89 / 2561.76 |
| BLAKE3 64K | 256 | 295,144 / 295,528 | 585.33 / 609.80 | 2477.74 / 2871.23 | 2655.90 / 2744.81 |
| SHA-256 16K | 1024 | 294,856 / 295,336 | 365.41 / 376.27 | 1266.91 / 1404.01 | 939.71 / 995.16 |
| SHA-256 64K | 1024 | 303,928 / 304,504 | 815.12 / 892.42 | 3853.96 / 4536.96 | 3285.49 / 3523.80 |
| SIMON-128 64K | 1024 | 295,048 / 295,528 | 722.33 / 764.34 | 2576.37 / 3003.37 | 1918.76 / 2058.59 |
| BLAKE3 64K | 1024 | 303,880 / 304,360 | 697.26 / 710.38 | 2839.01 / 3304.34 | 2097.64 / 2253.42 |

### Bridge and outer cascade combined

| Batch | K | RX 6750 XT | Zen 5 CPU | Radeon 890M |
|---|---:|---:|---:|---:|
| SHA-256 16K | 256 | 276.13 / 280.24 | 686.25 / 836.13 | 496.08 / 538.65 |
| SHA-256 64K | 256 | 490.42 / 526.03 | 1801.84 / 2397.31 | 1353.92 / 1545.85 |
| SIMON-128 64K | 256 | 388.14 / 416.72 | 1281.59 / 1640.96 | 960.41 / 1071.30 |
| BLAKE3 64K | 256 | 396.83 / 421.98 | 1367.24 / 1792.73 | 1017.47 / 1137.69 |
| SHA-256 16K | 1024 | 281.26 / 294.60 | 758.83 / 920.80 | 544.71 / 611.63 |
| SHA-256 64K | 1024 | 517.75 / 590.68 | 2072.62 / 2799.35 | 1480.35 / 1750.42 |
| SIMON-128 64K | 1024 | 524.78 / 565.20 | 1408.24 / 1846.13 | 1014.06 / 1171.87 |
| BLAKE3 64K | 1024 | 479.17 / 494.36 | 1558.71 / 2034.68 | 1101.57 / 1280.06 |

### Standalone CPU verification

| Batch | K | i9 on RX proofs | Zen 5 on CPU proofs | Zen 5 on 890M proofs |
|---|---:|---:|---:|---:|
| SHA-256 16K | 256 | 10.52 / 10.63 | 8.90 / 8.92 | 8.76 / 8.18 |
| SHA-256 64K | 256 | 13.68 / 14.58 | 11.86 / 11.48 | 11.24 / 11.23 |
| SIMON-128 64K | 256 | 12.62 / 13.07 | 10.08 / 10.60 | 9.74 / 9.89 |
| BLAKE3 64K | 256 | 13.86 / 13.69 | 10.69 / 11.35 | 11.92 / 10.74 |
| SHA-256 16K | 1024 | 10.37 / 10.53 | 8.12 / 7.86 | 8.81 / 8.87 |
| SHA-256 64K | 1024 | 12.46 / 13.51 | 10.94 / 11.25 | 10.05 / 10.69 |
| SIMON-128 64K | 1024 | 12.02 / 12.58 | 10.23 / 11.45 | 10.06 / 11.28 |
| BLAKE3 64K | 1024 | 12.13 / 12.79 | 9.72 / 10.20 | 9.88 / 11.19 |

The 48 retained proofs passed all 336 timed reads. All 41,940 sampled mutations were rejected. 12 of 48 case medians were below 10 ms.

See the [RX 6750 XT](rx6750xt.csv), [Zen 5 CPU](zen5-cpu.csv) and [Radeon 890M](radeon890m.csv) reports for full precision, per-stage medians, trial ranges, load, throughput, proof and public digests, and rejection counts.

## How to read the measurements

* Both arms operate on one fresh batch per workload, backend and arity. Trial zero warms up the prover. Seven timed trials alternate which arm goes first and draw fresh private coins each time. The retained proof is the last one written by that arm.
* Wall time runs from statement binding through closing the proof file. It includes transfers, the transcript, sampling and retries. Key generation, input preparation, circuit setup, pipeline compilation and verifier work are outside the interval. GPU timestamps cover device commands. The `bridge_outer` column is the median of the per-trial sums.
* Each verifier sample starts a fresh CPU process. The internal timer starts before opening the public file and proof and stops after the terminal check. Startup and teardown are excluded. The file cache may be warm. `verify_ge10` counts individual runs that took at least 10 ms.
* [The harness](benchmark.py) calls `os.path.getsize` on each retained proof. It checks the file against all trial lengths and runs the [repository tampering script](../../scripts/test_proof_tampering.py) with `--samples 256 --multi 64 --tamper-public`. The script checks a positive control, framing errors, single-bit flips, multiple-bit changes and public-record mutations. Reports require seven successful standalone reads, matching proof and public SHA-256 digests, and a rejection record with zero false accepts. The tests sample malformed inputs. They do not establish cryptographic security.
* The RX 6750 XT used eight host threads on a Core i9-12900, GCC 14.2 and RADV NAVI22. The device reported Vulkan 1.3.289. Other CPU compilation jobs ran intermittently during the proving batch. The Ryzen AI 9 HX PRO 370 used twelve threads, GCC 15.2 and RADV STRIX1 with Vulkan 1.4.335 for the 890M. Both Vulkan runs requested wave32. All runs used close core binding and active OpenMP waiting. The CPU proving run enabled `glibc.malloc.hugetlb=1`. The `load` column records median one-minute system load, including the benchmark itself.

## Statement and wire

The public file contains 32 bytes per instance, in batch order without a header. The two SHA-256 batches have 16,384 and 65,536 instances. SIMON and BLAKE3 each have 65,536. The prover checks supplied private and public records against native implementations before constructing the trace.

| Workload | Private record | Public record |
|---|---|---|
| `sha16`, `sha64` | 32-byte message | SHA-256 digest with standard padding |
| `simon` | 16-byte key | SIMON-128/128 plaintext and ciphertext, 16 bytes each |
| `blake3` | 64-byte message | Unkeyed BLAKE3 digest of one full block |

SIMON uses little-endian 64-bit words in x, y order. Key words follow the first two round keys in schedule order. The [statement digest](src/compact.cpp) binds the public records, circuit, arity, parameters, arm and test mode in the `spliff/private/b4-q36/v5` domain. Each arity has a separately generated read-only map and packed reverse program in its verifier. Verification applies the circuit transpose to public weights. It needs no private records, seed, forward trace, sampling table, device runtime or prover state.

### Commitment path

| Stage | Ring and output | Inputs per block |
|---|---|---|
| B4 | Degree 256 modulo both 2,147,483,137 and 2,147,478,017. Rank 7 at K=256 and 8 at K=1024 | 256 degree-256 polynomials |
| Q36 layers 1 and 2 | Degree 64, rank 20, modulus 2³⁶ − 303 | 1,024 rings each |
| Q36 layer 3 | Same modulus and rank | 512 rings |
| Q36 layer 4 | Same modulus and rank | 256 rings |
| Q36 terminal | Same modulus and rank | 256 data rings plus 32 pad, 42 mask and 36 blind rings |

[The block maps](src/q36/ring.hpp) apply the same matrix separately to each block, giving the block diagonal action `I_B ⊗ A_blk`. A B4 image is stored in centered form. Its four cosets in the basis `X^s (X^4)^j` let degree-64 challenges act on the degree-256 map. Q36 uses [three partial transform stages](src/q36/partial.hpp) and eight factors of degree eight. Each output has 1,280 residues. Images at nonterminal layers enter the next table before the next challenge. Q36 images use three balanced 16-bit digits or five balanced bytes.

[The cascade](src/q36/cascade.hpp) commits row evaluations before sampling the column challenges. It binds the folded column, quotient and two interior carries before drawing equation weights. [The carry equations](src/q36/lift.hpp) split each public key coefficient and modulus in radix 4,096 and use three weighted rows to represent `A z − Σ cᵢ Cᵢ = q d`. The bridge, linear checks and sumchecks use the cubic extension of the field modulo 2⁶¹ − 1. The [standalone contractions](src/q36/contract.hpp) factor the row, lane and column weights to avoid materializing a witness.

[The terminal opening](src/q36/gaussian.hpp) first absorbs each column's 36-bit-packed image and two evaluations of 64 cubic-field elements each. Unit polynomials then batch the openings into one leaf (`m_leaf = 1` after aggregation). A separate unit challenge `c` is derived from the nonce digest. The reader reconstructs `T_leaf = A_leaf z_term − c · leaf` and its two evaluation components, then checks the digest. The wire contains one digest and 23,424 signed 32-bit response coefficients for this check. The earlier terminal images and evaluations remain on the wire. The reader rejects inputs of 512 KiB or more, noncanonical residues, incorrect framing and out-of-bound responses.

The v5 sampler combines two independent truncated integer samples as `8192a + b`. The base standard deviation is 16,384. Rejection uses 58 fixed-point factors with 192 fractional bits and a shift check before acceptance. During parameter generation the build checks the rank of the blind suffix in all eight factors. The reader checks the span of pad and mask weights and the terminal coordinate and squared-norm bounds. These checks leave open the hiding distribution, the hidden digit ranges and lift bounds, the projection norm, witness bitness and end-to-end soundness and zero knowledge.

### Execution paths

The Vulkan path uses [B4 swizzling and inverse transforms](src/b4.glsl), [Q36 products](src/q36.glsl) with 18-bit partial products, and [device-resident tables](src/outer_gpu.inc). The binary fold packs anti-periodic challenges with a bias of eight, uses unsigned packed four-byte dot products and removes the popcount bias. The prover returns images and folded columns to the CPU for integer carries, then uploads the resulting digits. It also reads the terminal tables for the response. The Zen 5 path uses AVX-512 IFMA for partial products, VNNI for short folds and GFNI for projection transposes. The verifier overlaps its public reverse pass with independent projection work.

## Build and reproduce

Use x86-64 Linux, GNU make, C++20, OpenMP, OpenSSL development files and Python 3.10 or newer. Vulkan builds need 1.4 headers, the loader, `glslc` and `spirv-val`. The shaders target Vulkan 1.3. Select the installed Radeon ICD and put the SDK tools on `PATH`. The GPU needs wave32, 512 workgroup invocations, 64 KiB of shared memory, integer dot products, shader int64 and 64-bit timestamps. Rebuild when changing compiler, architecture or SDK.

```sh
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=ACTIVE
export OMP_NUM_THREADS=8 VERIFY_THREADS=8
make -j4 compact
make check check-wire THREADS=8
python3 -B crosscheck.py gpu
python3 -B benchmark.py results/gpu --backend gpu --trials 7 > gpu.csv
```

Use twelve threads for the integrated GPU. For CPU-only builds and measurements use the following commands.

```sh
export OMP_NUM_THREADS=12 VERIFY_THREADS=12
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=ACTIVE
make -j4 compact-cpu
python3 -B crosscheck.py host
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 python3 -B benchmark.py results/cpu --backend host --trials 7 > cpu.csv
python3 -B benchmark.py results/cpu --report
```

Each run needs a new output directory. Use `--no-verify` to retain proving data for a later `--verify-only` run on the same directory. A normal run performs both timings and mutation checks. The [known-answer hashes](q36.sha256) cover both arms of every workload and arity. Deterministic test coins are restricted to test mode and require `verify-kat` or `check-kat`.

```sh
# Fresh batch generated in memory
./cone-host256 prove sha16 both 0 sample
./cone-verify256 verify sha16 both 0 sample

# Explicit test records with a private fixture
./cone-host1024 fixture simon both 0 batch
./cone-gpu1024 prove simon both 0 receipt batch.public batch.witness
./cone-verify1024 verify simon both 0 receipt batch.public
./cone-verify1024 check simon spliff 0 receipt.spliff.proof batch.public
```

Use new prefixes for generated records. Explicit witness files are created with mode 0600 and should stay private. Choose `spliff`, `fastbool` or `both`. Zero timed trials still produces one proof per selected arm.

## Earlier formats

The Linux compact targets select `SPLIFF_Q36`. The CUDA staging script still takes the v4 branches of the shared headers, the original sampler table and [v4 pins](compact.sha256). The older [integrated GPU](zen5-vulkan.csv) and [XDNA 2](zen5-xdna2.csv) measurements predate v5. This run used no NPU.

The raw `make cpu` and `make vk` targets are separate reference implementations. Their files disclose intermediate arrays. The [v2 digest pins](raw-v2.sha256) use an earlier transcript label, so the old raw runner can fail its digest comparison. `make compat` builds the v1 transcript for the [original reference hashes](../wire.sha256).
