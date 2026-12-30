# Linux B4 and Q36 prover

**Experimental v8 profile.** Both arms use the same B4 block maps and Q36 opening. The standalone reader accepts a public batch and a proof. Keep real secrets out of these experiments. The algebraic checks and test vectors do not establish end-to-end soundness or zero knowledge.

## Measurements

The December 30, 2026 runs produced **336 timed proofs** of **98,769–99,631 bytes** excluding the public batch. All 336 fresh verifier processes accepted their inputs and all 1,200 mutation probes were rejected. The [integrated Vulkan report](zen5-vulkan.csv) is a byte-for-byte copy of the [Radeon 890M run](radeon890m.csv). The previous v7 proofs measured 106,451–107,388 bytes.

### SHA-256 with 65,536 messages, K=256, SPLIFF

Each time is the median in milliseconds with the full minimum–maximum range in parentheses.

| Device | Commit | Bridge + outer | Total | CPU verify | SHA/s |
|---|---:|---:|---:|---:|---:|
| [Zen 5 CPU](zen5-cpu.csv) | 596.0 (568.0–608.1) | 1,510.0 (1,491.0–1,569.7) | 2,488.6 (2,469.4–2,590.1) | 21.14 (19.49–24.88) | 26,334 |
| [RX 6750 XT](rx6750xt.csv) | 144.7 (144.5–145.0) | 337.6 (329.3–342.6) | 527.5 (519.7–532.3) | 22.04 (21.88–22.62) | 124,236 |
| [Radeon 890M](radeon890m.csv) | 645.9 (531.3–659.0) | 1,090.6 (1,018.5–1,141.0) | 1,925.4 (1,708.8–1,954.0) | 22.64 (20.67–23.67) | 34,037 |

The v7 totals were 3,373.4 ms on Zen 5 and 751.3 ms on the RX 6750 XT. Wall time fell 26.2% on the CPU and 29.8% on the RX. Host load, CPU thread count and the opening schedule changed between runs, so these percentages compare complete runs. The new measurements still exceed the CPU and discrete GPU targets for commit and bridge plus outer, the 7 ms verification target and the 64–72 KB proof target.

The CPU commit median fell from 1,144.3 to 596.0 ms and outer fell from 1,399.7 to 862.0 ms. Bridge rose from 432.5 to 660.7 ms. CPU verification was essentially unchanged at 21.14 ms. On the RX, wall-clock bridge and outer were 66.4 and 270.9 ms, including 42.9 and 184.2 ms of timed GPU work respectively. GPU events and host code can overlap.

### Proving time by batch

Each pair gives SPLIFF / FastBool medians in milliseconds.

| Batch | K | Zen 5 CPU | RX 6750 XT | Radeon 890M |
|---|---:|---:|---:|---:|
| `sha16` | 256 | 778.0 / 905.4 | 207.7 / 218.3 | 524.8 / 555.7 |
| `sha64` | 256 | 2,488.6 / 2,949.7 | 527.5 / 568.2 | 1,925.4 / 2,074.6 |
| `simon` | 256 | 1,729.0 / 1,986.7 | 403.3 / 428.3 | 1,408.4 / 1,480.0 |
| `blake3` | 256 | 1,862.8 / 2,165.2 | 409.0 / 435.5 | 1,499.1 / 1,577.9 |
| `sha16` | 1024 | 897.0 / 980.4 | 224.4 / 233.9 | 641.7 / 680.2 |
| `sha64` | 1024 | 2,638.8 / 3,123.3 | 574.2 / 623.8 | 2,189.5 / 2,380.6 |
| `simon` | 1024 | 1,834.9 / 2,121.4 | 399.6 / 433.4 | 1,349.9 / 1,472.0 |
| `blake3` | 1024 | 2,020.6 / 2,369.7 | 422.7 / 459.2 | 1,508.9 / 1,629.6 |

The previous 890M SIMON SPLIFF medians were 2,495.1 and 1,921.1 ms. The new K=256 and K=1024 ranges were **1,297.9–1,432.0 ms** and **1,330.9–1,412.8 ms**. These intervals overlap. K=256 still has a higher median. Its median GPU time was 1,296.8 ms versus 1,234.3 ms. Device commitment alone took 542.6 ms versus 453.4 ms. Both batches passed the host activity checks. These measurements do not isolate the cause of the remaining difference.

### Verification and size

| Device | Timed bytes | CPU verify medians (ms) | Tampering per file (s) |
|---|---:|---:|---:|
| Zen 5 CPU | 98,769–99,627 | 17.40–21.62 | 0.316–0.370 |
| RX 6750 XT | 98,772–99,613 | 18.72–22.41 | 0.339–0.407 |
| Radeon 890M | 98,775–99,631 | 19.26–23.29 | 0.319–0.371 |

## How to read the measurements

* Both arms use the same fresh input batch within each workload, backend and arity. Trial zero warms each arm. The seven timed trials alternate which arm goes first and use fresh private coins. Each arm retains its last proof.
* Wall time runs from statement binding through closing the proof file. It includes transfers, the transcript, sampling and retries. The interval excludes key generation, input preparation, circuit setup, pipeline compilation and verification. GPU timestamps cover device commands. The `commit` column includes the binary B4 map and the recursive Q36 commitments to its images. The final Q36 opening runs on the host and counts toward `outer` on every backend. `bridge_outer` gives the median of the seven per-trial sums.
* Each verifier sample starts a fresh CPU process. The internal timer starts before opening the public file and proof and stops after the terminal check. Startup and teardown are excluded. The file cache may be warm. The reports give minima and maxima for all stages, verification, total time, retries, proof length and one-minute load. Load includes the benchmark itself. The `bytes` column is the exact retained file length. Throughput uses the median total time.
* [The harness](benchmark.py) compares each retained length to the last timed sample and hashes the proof and public file. It invokes the [tampering script](../../scripts/test_proof_tampering.py) with `--samples 8 --multi 4 --tamper-public`. Each file gets a positive control and 25 negative probes covering framing, single and multiple bit flips, and public mutations. The harness checks the seven standalone reads, digests and rejection count before writing a report. `tamper_seconds` covers the complete invocation.

### Load checks

The [quiet grid runner](quiet_grid.py) checks load for each workload and arity. The first retained CPU, RX 6750 XT and 890M batches started at one-minute loads of 3.47, 1.00 and 3.69 respectively. The Ryzen runs used separate CPU and integrated GPU windows. Before the first batch and on each retry, the collector waited for a one-minute load at most 4, ten seconds averaging under 1.25 busy logical CPUs and GPU activity at most 2%. Between batches it checked recent utilization over four seconds because the previous proof still contributed to the one-minute average. It recorded `/proc/stat` deltas, child CPU time and one-second `pidstat` samples. A batch was retried in full if other user CPU time averaged at least 0.55 cores or peaked at 0.90 cores, or if total outside CPU time including kernel activity averaged at least 1.5 cores or exceeded two cores in a sample. The same checks applied to verification and mutation probes. Selection used system activity only. All seven timings of both arms were retained together.

### Hardware and drivers

The RX 6750 XT used eight host threads on a Core i9-12900, GCC 14.2 and RADV NAVI22 with Vulkan 1.3.289. The Ryzen AI 9 HX PRO 370 used GCC 15.2 and RADV STRIX1 with Vulkan 1.4.335 for the 890M. Both GPUs used wave32. Runs use close binding, active OpenMP waiting and `glibc.malloc.hugetlb=1`. Only the CPU prover sets `GOMP_SPINCOUNT=5000` to bound the time workers spin between parallel regions. On Ryzen the CPU prover uses 24 hardware threads, the integrated GPU uses 12 host threads and the standalone verifier uses 12 cores.

On the discrete GPU both AMDVLK and RADV produced identical deterministic `sha16` proofs for both arities and arms. With seven timed deterministic trials the SPLIFF commitment medians for AMDVLK / RADV were **58.95 / 37.84 ms** at K=256 and **105.78 / 43.68 ms** at K=1024. The full grid uses RADV. The default AMDVLK run could not allocate the large `sha64` buffer. The Vulkan path requests host-cached staging buffers and splits fills at 256 MiB.

## Statement and wire

The public file contains 32 bytes per instance, in batch order without a header. The two SHA-256 batches have 16,384 and 65,536 instances. SIMON and BLAKE3 each have 65,536. The prover checks supplied private and public records against native implementations before constructing the trace.

| Workload | Private record | Public record |
|---|---|---|
| `sha16`, `sha64` | 32-byte message | SHA-256 digest with standard padding |
| `simon` | 16-byte key | SIMON-128/128 plaintext and ciphertext, 16 bytes each |
| `blake3` | 64-byte message | Unkeyed BLAKE3 digest of one full block |

SIMON uses little-endian 64-bit words in x, y order. Key words follow the first two round keys in schedule order. The [statement digest](src/compact.cpp) binds the public records, circuit, arity, parameters, arm and test mode in the `spliff/private/b4-q36/v8` domain. Each arity has a separately generated read-only map and packed reverse program in its verifier. Verification applies the circuit transpose to public weights. It needs no private records, seed, forward trace, sampling table, device runtime or prover state.

### Commitment path

| Stage | Ring and output | Inputs per block |
|---|---|---|
| B4 | Degree 256 modulo both 2,147,483,137 and 2,147,478,017. Rank 7 at K=256 and 8 at K=1024 | 256 degree-256 polynomials |
| Q36 layers 1 and 2 | Degree 64, rank 20, modulus 2³⁶ − 303 | 1,024 rings each |
| Q36 layer 3 | Same modulus and rank | 512 rings |
| Q36 layer 4 | Same modulus and rank | 256 rings |
| Prefix commitments | Degree 64, rank 6, Q36 | Up to 1,384 data rings and 23 blind rings |
| Final opening | Degree 64, rank 20, Q36 | Three columns of 185 rings each, including 15 mask rings and 36 blind rings |

The [block maps](src/q36/ring.hpp) apply the same matrix separately to each block, giving the block diagonal action `I_B ⊗ A_blk`. B4 uses four cosets in the basis `X^s (X^4)^j`. Q36 uses [three partial transform stages](src/q36/partial.hpp) and eight degree-eight factors. A rank-20 image contains 1,280 residues.

The [cascade](src/q36/cascade.hpp) first puts the 249 used mask fields next to the initial images. It represents each final image with three balanced radix-512 digits and a top digit in [0, 512]. The last integer fold uses four byte planes. The [carry equations](src/q36/lift.hpp) split each key coefficient and modulus in radix 4,096. Three weighted rows check `A z − Σ cᵢ Cᵢ = q d`. The bridge and earlier sumchecks use the cubic extension of the field modulo 2⁶¹ − 1.

### What travels on the wire

The v5 wire in `7129425` sent 22 or 23 rank-20 commitments plus their evaluations. The new layout packs these messages into 20 or 21 logical columns. It transmits **12 blinded prefix commitments** of 1,728 bytes each, totalling 20,736 bytes. Each covers a whole group of digits and is absorbed before the next Fiat–Shamir challenge. For example, the projection depends on the first group, while later groups contain evaluations computed using that projection. One root produced only after the last group would leave the earlier challenge inputs unbound.

[The opening](src/q36/compact_api.inc) batches the twelve prefix equations and the masked cross-field lift into one linear claim. The lift uses eleven radix-64 limbs per field component and five masked checks. The [fold schedule](src/q36/cap_config.inc) uses 16, 8, 6, 5 and 3 columns with 3, 2, 2 and 2 digit planes in the four resets. Each reset sends two rank-6 roots for commitments and evaluations. The schedule, ranks and plane counts are bound to the v8 statement. The three leaf images occupy 17,280 bytes and their evaluations occupy 864 bytes. The reader reconstructs the implicit Schnorr commitment `A_leaf z − Σ cᵢ Tᵢ` and its evaluation, then checks the 32-byte nonce digest.

The response contains 11,840 signed coefficients. The [Golomb–Rice reader](src/q36/cap_rice.inc) checks canonicality in the decoding pass with constant extra space. For zigzag values `u`, the difference in coding costs `C(k) − C(k+1) = Σ ceil((u >> k)/2) − n` decreases with k. Quotient limits allow a contiguous suffix of parameters. Comparing both eligible neighbours selects the smallest minimum, including ties. The reader checks zero padding, exact end of input, coordinate and squared-norm bounds. Proofs must be shorter than 131,072 bytes.

### Fold sizes

For `sha64` K=256 SPLIFF the first Q36 opening starts with **3,842** rings. Successive folds leave **1,272, 626, 458 and 402**. With three terminal columns, 134 data rings plus 15 masks and 36 blinds give 185 response rings. The CPU folds the first p61 round directly from the digits into the weight buffer. This saves a full table copy. All twelve prefix commitments still precede their respective challenges, so the number of rings entering the Q36 bridge is unchanged.

Run `python3 -B verify_params.py --compare` to reproduce the size calculation. In the previous 32, 12, 6, 4 schedule, changing the final reset to three planes and using one terminal column gives **591** response rings. Applying the individual challenge ceiling of 289 gives a **167,478-byte** upper bound at K=256, above the wire limit. This estimate is a sizing calculation. The shared sampler has no one-column row entry. The v8 upper bound for the same case is **100,507 bytes**, including **64,017** before the response bits. Reaching 64–72 KB would require a different layout.

The fold sampler uses signed coefficients of magnitude at most three. Its nonzero differences have magnitude at most six. The [Q36 unit theorem](../../lean/Spliff/PaperProofs.lean) covers nonzero differences up to seven. The [build adapter](generate_cap.py) specializes the shared [ring operations](../libspliff/include/spliff/common.hpp), [Gaussian sampler](../libspliff/include/spliff/zk_gaussian.hpp) and [opening](../../apps/sparkprove-zkml/csrc/cap.cpp). It checks source anchors at generation time. The reader embeds public map rows generated from the same domain and indices as the prover.

### Deterministic checks

[verify_params.py](verify_params.py) builds [a constants probe](src/q36/profile.cpp) for both arities. It checks the B4 dimension and modulus, then computes the two block radii from the shared-block formulas in [measurements.py](../../paper/measurements.py). With `Bcol = 127 K ceil(sqrt(H))`, they are `4 · 254 · Bcol` and `(1 + 2 · 127 K) · Bcol`. It reports base-two logarithms for display. All acceptance comparisons use integers.

For the two arities the script bounds the complete v8 encoding by 100,939 and 101,035 bytes respectively. It reconstructs every prefix length and propagates squared norms through the five folds independently of the compiled schedule. It checks `m_blind ≥ m_eq + m_mlwe` for the transmitted roots (23 ≥ 6 + 10) and the leaf (36 ≥ 26 + 10, counting six evaluation limbs conservatively). It checks `σ² ≥ 144 ‖shift‖²`, `14 σ < Q36 / 2`, the response radius and the maximum encoded size. It prints the separate v6 bounds as well. The Q36 response radius and doubled radius describe the enforced norm bound and its triangle-inequality consequence. These algebraic checks do not certify 135-bit post-quantum security or establish a proof of the full protocol.

### Execution paths

* The [Zen 5 B4 kernel](src/b4_vnni.hpp) keeps the witness binary. It gathers 16-bit subtrees, selects four nibble sums in registers and runs the last four butterfly levels. A byte transpose feeds unsigned witness bytes and balanced signed key bytes to AVX-512 VNNI. Seven diagonals reconstruct each product sum before reduction modulo the two B4 primes. The [Q36 CPU kernel](src/q36/ifma.hpp) shares key loads across four columns with AVX-512 IFMA and normalizes after at most 256 rings.
* The [Vulkan B4 kernel](src/b4.glsl) groups eight frequencies and sixteen columns. It transposes through workgroup memory and uses `dotPacked4x8EXT` on four rings per packed word. [Q36 products](src/q36.glsl) reuse keys across four columns and recover the cross term from three products of split operands. [Device dispatches](src/outer_gpu.inc) compute the transposed weights and split signed products for the lift. The CPU combines the halves in 128 bits and checks exact divisibility and carries in [lift.hpp](src/q36/lift.hpp).
* The verifier overlaps the public reverse pass and projection work. Set `CONE_PROFILE=1` on a diagnostic run to print cumulative step times and opening dimensions. The GPU diagnostic adds a submission boundary after B4. Leave profiling disabled for reported timings.

## Build and reproduce

Use x86-64 Linux, GNU make, C++20, OpenMP, OpenSSL development files and Python 3.10 or newer. Vulkan builds need 1.4 headers, the loader, `glslangValidator` with integer dot product support and `spirv-val`. The shaders target Vulkan 1.3. Select the installed Radeon ICD and put the SDK tools on `PATH`. The GPU needs wave32, 512 workgroup invocations, 32 KiB of shared memory, integer dot products, shader int64 and 64-bit timestamps. Rebuild when changing compiler, architecture or SDK.

```sh
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_WAIT_POLICY=ACTIVE
export GLIBC_TUNABLES=glibc.malloc.hugetlb=1
export OMP_NUM_THREADS=8 VERIFY_THREADS=8
make -j4 compact
make check check-wire THREADS=8
python3 -B verify_params.py --reports --compare
python3 -B crosscheck.py gpu
python3 -B quiet_grid.py results/gpu --backend gpu > gpu.csv
```

For the integrated GPU use `OMP_NUM_THREADS=12 VERIFY_THREADS=12`. For CPU-only builds and measurements use the following commands.

```sh
export OMP_NUM_THREADS=24 VERIFY_THREADS=12
export OMP_PLACES=threads OMP_PROC_BIND=close OMP_WAIT_POLICY=ACTIVE
export GLIBC_TUNABLES=glibc.malloc.hugetlb=1
make -j4 compact-cpu
python3 -B crosscheck.py host
GOMP_SPINCOUNT=5000 python3 -B quiet_grid.py results/cpu --backend host > cpu.csv
python3 -B benchmark.py results/cpu --report
```

The load checks need `pidstat` from sysstat, `stdbuf` and `uptime`. Each run needs a new output directory. The underlying `benchmark.py` also runs directly with `--backend host` or `--backend gpu` and `--trials 7`. Use `--no-verify` to retain proving data for a later `--verify-only` run on the same directory. A normal run performs both timings and mutation checks. The [known-answer hashes](q36-v8.sha256) cover both arms of every workload and arity. Deterministic test coins are restricted to test mode and require `verify-kat` or `check-kat`.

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

The default compact targets use v8. The [v7 vectors](q36-v7.sha256) document the previous transcript. `make reference` builds the fixed-length v6 executables with the `cone-v6-` prefix. Pass `--v6` to the benchmark or cross-check script to use [those vectors](q36-v6.sha256). The [v5 hashes](q36.sha256) and [XDNA 2 results](zen5-xdna2.csv) are historical. This run used no NPU.

The raw `make cpu` and `make vk` targets are separate reference implementations. The latter uses `glslc`. Their files disclose intermediate arrays. The [v2 digest pins](raw-v2.sha256) use an earlier transcript label, so the old raw runner can fail its digest comparison. `make compat` builds the v1 transcript for the [original reference hashes](../wire.sha256).
