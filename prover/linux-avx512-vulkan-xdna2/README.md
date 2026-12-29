# Linux B4 and Q36 prover

**Experimental v7 profile.** Both arms use the same B4 block maps and Q36 opening. The standalone reader accepts a public batch and a proof. Keep real secrets out of these experiments. The algebraic checks and test vectors do not establish end-to-end soundness or zero knowledge.

## Measurements

Across 336 timed proofs, v7 used **106,451–107,388 bytes** excluding the public batch. The corresponding v5 files in `7129425` used 294,856–304,504 bytes. Matching each trial range to the same workload, arity and arm gives a 63.7–64.9% reduction.

**Standalone verification remains above the 10–12 ms target.** The 48 case medians ranged from 19.07 to 23.07 ms. All 336 independent reads succeeded. All 1,776 sampled mutations were rejected. The slowest complete tampering run took 0.833 s. Verification now includes construction of the last layer’s public weights, five masked lift checks and four additional folds.

| Report | Timed bytes | Proving medians (ms) | CPU verification medians (ms) | Tampering per file (s) |
|---|---:|---:|---:|---:|
| [RX 6750 XT](rx6750xt.csv) | 106,451–107,347 | 328.1–887.6 | 19.39–22.96 | 0.609–0.727 |
| [Zen 5 CPU](zen5-cpu.csv) | 106,470–107,328 | 1,053.4–4,449.4 | 19.25–22.43 | 0.627–0.833 |
| [Radeon 890M](radeon890m.csv) | 106,472–107,388 | 873.4–3,496.7 | 19.07–23.07 | 0.575–0.699 |

The [integrated Vulkan report](zen5-vulkan.csv) is a second filename for the same Radeon 890M run. The i9 verified RX proofs. Zen 5 verified both Ryzen runs. Each CSV includes exact retained lengths, SHA-256 digests, stage medians, retry counts, throughput and trial ranges.

### Proving time by batch

Each pair gives SPLIFF / FastBool in milliseconds.

| Batch | K | RX 6750 XT | Zen 5 CPU | Radeon 890M |
|---|---:|---:|---:|---:|
| `sha16` | 256 | 328.1 / 334.5 | 1,053.4 / 1,204.4 | 873.4 / 918.8 |
| `sha64` | 256 | 751.3 / 807.4 | 3,373.4 / 3,940.8 | 2,595.9 / 2,758.2 |
| `simon` | 256 | 580.0 / 605.1 | 2,305.4 / 2,676.5 | 2,495.1 / 2,595.9 |
| `blake3` | 256 | 608.7 / 633.2 | 2,494.6 / 2,886.5 | 2,679.1 / 2,756.4 |
| `sha16` | 1024 | 390.3 / 405.4 | 1,229.3 / 1,373.2 | 975.0 / 1,012.5 |
| `sha64` | 1024 | 845.0 / 887.6 | 3,790.4 / 4,449.4 | 3,278.3 / 3,496.7 |
| `simon` | 1024 | 604.7 / 649.4 | 2,526.6 / 2,944.1 | 1,921.1 / 2,032.0 |
| `blake3` | 1024 | 659.4 / 700.8 | 2,766.2 / 3,254.9 | 2,089.5 / 2,247.6 |

## How to read the measurements

* Both arms operate on one fresh batch per workload, backend and arity. Trial zero warms up the prover. Seven timed trials alternate which arm goes first and draw fresh private coins each time. The retained proof is the last one written by that arm.
* Wall time runs from statement binding through closing the proof file. It includes transfers, the transcript, sampling and retries. Key generation, input preparation, circuit setup, pipeline compilation and verifier work are outside the interval. GPU timestamps cover device commands. The `bridge_outer` column is the median of the per-trial sums. The final Q36 opening runs on the host and counts toward `outer` even for Vulkan.
* Each verifier sample starts a fresh CPU process. The internal timer starts before opening the public file and proof and stops after the terminal check. Startup and teardown are excluded. The file cache may be warm. `verify_ge10` counts individual runs that took at least 10 ms.
* [The harness](benchmark.py) calls `os.path.getsize` on each retained proof. It checks the file against the last timed length, records the timed range in `bytes_min` and `bytes_max`, and runs the [repository tampering script](../../scripts/test_proof_tampering.py) with `--samples 20 --multi 4 --tamper-public`. The script checks a positive control, framing errors, single-bit flips, multiple-bit changes and public-record mutations. Reports require seven successful standalone reads, matching proof and public SHA-256 digests, and a rejection record with zero false accepts. `tamper_seconds` measures the complete script invocation, including the positive control and process startup.
* The RX 6750 XT used eight host threads on a Core i9-12900, GCC 14.2 and RADV NAVI22. The device reported Vulkan 1.3.289. The Ryzen AI 9 HX PRO 370 used twelve threads, GCC 15.2 and RADV STRIX1 with Vulkan 1.4.335 for the 890M. Both Vulkan runs requested wave32. All runs used close core binding and active OpenMP waiting. The harness ran one workload at a time with `glibc.malloc.hugetlb=1`. After the final verifier optimizations, fresh processes rechecked the saved proofs and the harness regenerated the timing and mutation records. The `load` column records median one-minute system load, including the benchmark itself.

## Statement and wire

The public file contains 32 bytes per instance, in batch order without a header. The two SHA-256 batches have 16,384 and 65,536 instances. SIMON and BLAKE3 each have 65,536. The prover checks supplied private and public records against native implementations before constructing the trace.

| Workload | Private record | Public record |
|---|---|---|
| `sha16`, `sha64` | 32-byte message | SHA-256 digest with standard padding |
| `simon` | 16-byte key | SIMON-128/128 plaintext and ciphertext, 16 bytes each |
| `blake3` | 64-byte message | Unkeyed BLAKE3 digest of one full block |

SIMON uses little-endian 64-bit words in x, y order. Key words follow the first two round keys in schedule order. The [statement digest](src/compact.cpp) binds the public records, circuit, arity, parameters, arm and test mode in the `spliff/private/b4-q36/v7` domain. Each arity has a separately generated read-only map and packed reverse program in its verifier. Verification applies the circuit transpose to public weights. It needs no private records, seed, forward trace, sampling table, device runtime or prover state.

### Commitment path

| Stage | Ring and output | Inputs per block |
|---|---|---|
| B4 | Degree 256 modulo both 2,147,483,137 and 2,147,478,017. Rank 7 at K=256 and 8 at K=1024 | 256 degree-256 polynomials |
| Q36 layers 1 and 2 | Degree 64, rank 20, modulus 2³⁶ − 303 | 1,024 rings each |
| Q36 layer 3 | Same modulus and rank | 512 rings |
| Q36 layer 4 | Same modulus and rank | 256 rings |
| Prefix commitments | Degree 64, rank 6, Q36 | Up to 1,384 data rings and 23 blind rings |
| Final opening | Degree 64, rank 20, Q36 | Two columns of 260 rings each, including 15 mask rings and 36 blind rings |

The [block maps](src/q36/ring.hpp) apply the same matrix separately to each block, giving the block diagonal action `I_B ⊗ A_blk`. B4 uses four cosets in the basis `X^s (X^4)^j`. Q36 uses [three partial transform stages](src/q36/partial.hpp) and eight degree-eight factors. A rank-20 image contains 1,280 residues.

The [cascade](src/q36/cascade.hpp) first puts the 249 used mask fields next to the initial images. It represents each final image with three balanced radix-512 digits and a top digit in [0, 512]. The last integer fold uses four byte planes. The [carry equations](src/q36/lift.hpp) split each key coefficient and modulus in radix 4,096. Three weighted rows check `A z − Σ cᵢ Cᵢ = q d`. The bridge and earlier sumchecks use the cubic extension of the field modulo 2⁶¹ − 1.

### What travels on the wire

The v5 wire in `7129425` sent 22 or 23 rank-20 commitments plus their evaluations. The new layout packs these messages into 20 or 21 logical columns. It transmits **12 blinded prefix commitments** of 1,728 bytes each, totalling 20,736 bytes. Each covers a whole group of digits and is absorbed before the next Fiat–Shamir challenge. For example, the projection depends on the first group, while later groups contain evaluations computed using that projection. One root produced only after the last group would leave the earlier challenge inputs unbound.

[The opening](src/q36/compact_api.inc) batches the twelve prefix equations and the masked cross-field lift into one linear claim. The lift uses eleven radix-64 limbs per field component and five masked checks. The [fold schedule](src/q36/cap_config.inc) uses 32, 12, 6, 4 and finally 2 columns. Each of the first four steps sends two rank-6 roots for its commitments and evaluations. The two leaf images occupy 11,520 bytes and their evaluations occupy 576 bytes. The reader reconstructs the implicit Schnorr commitment `A_leaf z − c₀ T₀ − c₁ T₁` and the corresponding evaluation, then checks the 32-byte nonce digest. A single canonical Golomb–Rice vector encodes 16,640 signed response coefficients. The reader checks the coordinate and squared-norm limits, minimal Rice encoding and exact end of input. The file must be shorter than 131,072 bytes.

The fold sampler uses signed coefficients of magnitude at most three. Its nonzero differences have magnitude at most six. The [Q36 unit theorem](../../lean/Spliff/PaperProofs.lean) covers nonzero differences up to seven. The [build adapter](generate_cap.py) specializes the shared [ring operations](../libspliff/include/spliff/common.hpp), [Gaussian sampler](../libspliff/include/spliff/zk_gaussian.hpp) and [opening](../../apps/sparkprove-zkml/csrc/cap.cpp). It checks source anchors at generation time. The reader embeds public map rows generated from the same domain and indices as the prover.

### Deterministic checks

[verify_params.py](verify_params.py) builds [a constants probe](src/q36/profile.cpp) for both arities. It checks the B4 dimension and modulus, then computes the two block radii from the shared-block formulas in [measurements.py](../../paper/measurements.py). With `Bcol = 127 K ceil(sqrt(H))`, they are `4 · 254 · Bcol` and `(1 + 2 · 127 K) · Bcol`. It reports base-two logarithms for display. All acceptance comparisons use integers.

For the two arities the script bounds the complete v7 encoding by 109,122 and 109,218 bytes respectively. It reconstructs every prefix length and propagates squared norms through the five folds independently of the compiled schedule. It checks `m_blind ≥ m_eq + m_mlwe` for the transmitted roots (23 ≥ 6 + 10) and the leaf (36 ≥ 26 + 10, counting six evaluation limbs conservatively). It checks `σ² ≥ 144 ‖shift‖²`, `14 σ < Q36 / 2`, the response radius and the maximum encoded size. It prints the separate v6 bounds as well. The Q36 response radius and doubled radius describe the enforced norm bound and its triangle-inequality consequence. These are algebraic checks on the specified formulas. Hidden witness properties and a proof of the full protocol remain separate questions.

### Execution paths

The Vulkan path uses [B4 swizzling and inverse transforms](src/b4.glsl), [Q36 products](src/q36.glsl) with 18-bit partial products, and [device-resident tables](src/outer_gpu.inc). The binary fold packs anti-periodic challenges with a bias of eight, uses unsigned packed four-byte dot products and removes the popcount bias. The prover returns images and folded columns to the CPU for integer carries, then uploads the resulting digits. It also reads the terminal tables for the response. The Zen 5 path uses AVX-512 IFMA for partial products, VNNI for short folds and GFNI for projection transposes. The verifier overlaps its public reverse pass with independent projection work.

## Build and reproduce

Use x86-64 Linux, GNU make, C++20, OpenMP, OpenSSL development files and Python 3.10 or newer. Vulkan builds need 1.4 headers, the loader, `glslc` and `spirv-val`. The shaders target Vulkan 1.3. Select the installed Radeon ICD and put the SDK tools on `PATH`. The GPU needs wave32, 512 workgroup invocations, 64 KiB of shared memory, integer dot products, shader int64 and 64-bit timestamps. Rebuild when changing compiler, architecture or SDK.

```sh
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=ACTIVE
export GLIBC_TUNABLES=glibc.malloc.hugetlb=1
export OMP_NUM_THREADS=8 VERIFY_THREADS=8
make -j4 compact
make check check-wire THREADS=8
python3 -B verify_params.py --reports
python3 -B crosscheck.py gpu
python3 -B benchmark.py results/gpu --backend gpu --trials 7 > gpu.csv
```

Use twelve threads for the integrated GPU. For CPU-only builds and measurements use the following commands.

```sh
export OMP_NUM_THREADS=12 VERIFY_THREADS=12
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=ACTIVE
export GLIBC_TUNABLES=glibc.malloc.hugetlb=1
make -j4 compact-cpu
python3 -B crosscheck.py host
python3 -B benchmark.py results/cpu --backend host --trials 7 > cpu.csv
python3 -B benchmark.py results/cpu --report
```

Each run needs a new output directory. Use `--no-verify` to retain proving data for a later `--verify-only` run on the same directory. A normal run performs both timings and mutation checks. The [known-answer hashes](q36-v7.sha256) cover both arms of every workload and arity. Deterministic test coins are restricted to test mode and require `verify-kat` or `check-kat`.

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

### Fixed-length reference

The [v6 verifier measurements](v6-verifier.csv) use separate proofs with the same four workloads, two arities and two arms. The fixed-length files are 248,008–256,120 bytes. Their seven-read verification medians span 6.80–11.74 ms. 48 of 48 are below 12 ms. These timings apply only to v6. **No measured profile met both the size and verification targets across the suite.**

## Earlier formats

The default compact targets use v7. `make reference` builds the fixed-length v6 executables with the `cone-v6-` prefix. Pass `--v6` to the benchmark or cross-check script to use [those vectors](q36-v6.sha256). The [v5 hashes](q36.sha256) and [XDNA 2 results](zen5-xdna2.csv) are historical. This run used no NPU.

The raw `make cpu` and `make vk` targets are separate reference implementations. Their files disclose intermediate arrays. The [v2 digest pins](raw-v2.sha256) use an earlier transcript label, so the old raw runner can fail its digest comparison. `make compat` builds the v1 transcript for the [original reference hashes](../wire.sha256).
