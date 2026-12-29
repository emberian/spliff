# jax-tpu: an MXU prover and stage-1 kernel microbenchmarks

Two different things live in this directory. Keep their claims apart.

- **`tpu_mxu_prover.py` is a prover.** Challenges are hashed from everything bound before
  them, the outer argument is succinct, and the result is a proof file
  that a standalone CPU verifier accepts or rejects without regenerating any trace.
  **It has not yet run on a TPU**; see [accelerator measurements](#historical-accelerator-measurements).
- **The separate accelerator harnesses are stage-1 kernel microbenchmarks** of the Gram-fold pipeline, with
  exact integer cross-checks of each kernel. None of those scripts is a prover; their
  section is [below](#stage-1-kernel-microbenchmarks).

## The MXU prover

`tpu_mxu_prover.py` proves batches of SHA-256 (16,384 or 65,536 single-block messages),
SIMON-128/128 (65,536 encryptions, key schedule in the circuit) and BLAKE3 (65,536
single-block messages) at K = 256 and K = 1024 columns, in two arms. The public file is
32 bytes per instance: a digest, or for SIMON the plaintext followed by the ciphertext.

**Research prototype.** The wire is specific to this file and is not the compact v4 wire.
The proof is not zero-knowledge: sumcheck messages and committed evaluations carry no
masks, and only the terminal opening is Gaussian-masked, by a sampler whose table is
built in double precision. The verifier checks field identities, the terminal norm bounds
and the transcript. It does not establish hidden digit ranges, integer lifts, the Bin1
norm bound or witness bitness on its own, and the parameters carry no security estimate.
Use test data.

### What runs where

Every step whose cost grows with the witness is an `int8 × int8 → int32`
`lax.dot_general`, the path a TPU serves from its MXU.

| Step | Kernel |
| --- | --- |
| Trace | 32 instances per `uint32`, bit-sliced. SHA-256 and BLAKE3 reuse the generators in `accel_bench.py`; SIMON-128 is in this file. Bit planes are unpacked to `{0,1}` `int8` one 65,536-row block at a time. |
| Commitment | The native image of the compact GPU provers: four degree-32 negacyclic polynomials over p = 2⁶¹ − 1 per 65,536-row block, one key for every block. The key is expanded into its 1,024 × 65,536 `int8` rotation-limb matrix (eight balanced limbs per coefficient, 64 MiB) and multiplied against the unpacked block, schoolbook. No Karatsuba. |
| Bin1 | `{-1,0,+1}` `int8` 256 × 65,536 against each block. |
| Gram | `Vᵀ V`, K × K, accumulated over 65,536-row tiles. |
| Fold | Bits against the `int8` challenge matrix: `Z = W α`, `V' = V α`. |
| Outer contractions | Every table of witness size is contracted with field vectors split into eight balanced `int8` limbs per base-field coordinate; ring folds use `int8` rotation matrices. |

`int32` partial products are recombined modulo p with 64-bit shifts and adds on the
device. Fiat–Shamir, the reverse pass through the gates, the weight tables and the
Gaussian opening run on the host. Sumcheck tables over the cubic extension are Python
integers up to 64 entries, compiled XLA kernels on the host CPU up to 2¹⁵, and compiled
kernels on the accelerator beyond that (FastBool's row table has up to 2²³ entries) when
the accelerator reproduces NumPy bit for bit and is faster than the host. The benchmark
log records which was chosen. The verifier uses NumPy and optional exact CPU kernels.

The dual-CRT B4 transform (256-coefficient rings, rank 7 at K = 256 and 8 at K = 1024)
is **not** part of this proof and is not timed by this file. `B4_RANK` in `ntt_verify.py`
and the B4 kernel in `accel_bench.py` are unchanged.

### Protocol

Prover and verifier walk one function, `protocol`; prover-only work sits behind a flag,
so the two transcripts cannot drift apart.

1. The transcript binds the parameters and the public file. The prover commits the block
   images of the packed witness `W`: their balanced 16-bit digits form one record per
   column, each record has its own image, and those images are committed again.
2. The Bin1 matrix `J` is drawn. `Y = J W` is stored as one record per column and
   committed the same way. **SPLIFF** also commits the Gram matrix `G`.
3. **SPLIFF** draws `α ∈ [−127, 127]^{K×T}` (T = 18 at K = 256, 19 at K = 1024), folds, and
   runs a quadratic sumcheck over the cubic extension F_p[X]/(X³ − 5) for
   `Σ (a·V'ᵢ)(d·V'ᵢ − γ)` against the committed `G`. Its first six rounds are answered
   from one cross-Gram of the folded rows; a cubic sumcheck ties the diagonal of `G`.
   **FastBool** has no `α` and no committed Gram: it runs the cone sum
   `Σ v(v − 1) = 0` as a sumcheck over the K columns, with rounds read off the private
   Gram, and then over the rows of the field-weighted column `V e`.
4. The verifier pulls the leaf point back through the gates with one reverse pass over a
   word-level affine tape. Public constants, inputs and outputs enter as ties. The
   projection check rides on the same linear form.
5. First opening. One sumcheck reduces the linear form on the opened table (the T folded
   columns for SPLIFF, all K columns for FastBool) to a point. Ring challenges fold the
   columns into one, block by block; the same challenges fold the committed records, so
   the folded block images are checked through record evaluations rather than K
   separate openings.
6. Two balanced-digit hops (column heights 65,536 and 16,384, 16-bit digits) carry the
   image, evaluation and value equations of each layer into the next.
7. Terminal layer (height 8,192, 8-bit digits): images and evaluations are sent, and one
   Gaussian-masked response opens every column with rejection sampling.

Each message is absorbed before the next challenge is drawn. Each commitment reaches the
wire as terminal images before the challenge that depends on it.

### CPU verifier

From this directory, `make` builds the optional CPU kernels with C++17, OpenSSL and NumPy. Set `PYTHON` to select a Python interpreter and `OPENSSL` to supply the installation prefix if pkg-config cannot find it. The generated shared library lives under `~/.cache/spliff`. Set `MXU_CPU` to a custom build path or to the empty string for the NumPy reference.

```sh
make
python3 -B test_cpu.py
python3 -B tpu_mxu_prover.py verify sha16 256 spliff batch.public batch.proof 21
python3 -B ../../scripts/test_proof_tampering.py --tamper-public \
    --public batch.public --proof batch.proof -- \
    python3 -B tpu_mxu_prover.py verify sha16 256 spliff '{public}' '{proof}'
```

The final optional argument requests additional full file verifications. The ACCEPT line reports the first check in milliseconds, including file reads and setup after Python imports. Additional checks report the median, minimum and maximum. They reuse the fixed configuration. Every check reads both files, hashes the public records, derives the projection from the transcript and checks the terminal response. No prover or JAX device runs during verification.

The CPU build includes the fixed reverse gate programs and the public SHAKE keys for the standard workloads. A source digest prevents stale setup tables from overriding a changed circuit. Rebuild after edits. The verifier contracts the gate weights once per circuit and tensors them with the lane weights. Bin1 expansion overlaps independent checks. Its contraction uses weighted byte lookups on both planes. Key and ring checks reduce positions first, then apply degree-32 negacyclic products with 128-bit intermediates. The wire, field and challenge order are unchanged. The host packs balanced limbs with one carry-propagating integer add and extracts public records with a single indexed gather.

### Historical accelerator measurements

**No TPU measurement is recorded.** On 2026-12-29 the hosted runtime provider had no
free `v6e-1` or `v5e-1` capacity: every allocation attempt over more than two hours timed out
or was refused with HTTP 503. `tpu_results.csv` therefore does not exist and nothing in
this file has run on an MXU. The `bench` command below writes it on a TPU.

What has run is the same script on a **Tesla T4** from the same provider (CUDA backend of
JAX 0.11.1 with an 11.7 GB device memory limit, NumPy 2.4.6, Python 3.13.18; host: two
vCPUs of a 2.0 GHz Xeon). [`t4_mxu_results.csv`](t4_mxu_results.csv) holds every stage.
On that backend the `int8` GEMMs go through cuBLASLt, which needs every dimension padded
to a multiple of 32; a TPU takes the shapes as they are. Cells are **SPLIFF / FastBool**, times in milliseconds,
medians of five warm proofs per arm after one warm-up.

| Batch | K | Prove wall | Min – max | Device stages | Leaf | Bridge | Outer | CPU verify |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SHA-256 16K | 256 | 1421.7 / 1352.3 | 1336–1588 / 1327–1890 | 243.2 / 226.0 | 137.8 / 54.5 | 324.0 / 375.7 | 664.5 / 698.0 | 586.5 / 587.9 |
| SHA-256 64K | 256 | 2268.0 / 2378.8 | 2227–2774 / 2307–2729 | 719.1 / 640.6 | 199.5 / 127.1 | 587.6 / 802.2 | 748.4 / 747.1 | 683.3 / 677.0 |
| SIMON-128 64K | 256 | 2273.6 / 2244.3 | 2106–2468 / 2197–2699 | 692.2 / 603.3 | 193.8 / 126.6 | 531.3 / 755.1 | 737.0 / 759.3 | 622.3 / 614.0 |
| BLAKE3 64K | 256 | 2241.1 / 2256.1 | 2163–2703 / 2219–2727 | 706.3 / 618.7 | 190.3 / 126.7 | 538.9 / 756.5 | 726.3 / 742.6 | 636.6 / 615.8 |
| SHA-256 16K | 1024 | 2218.2 / 1882.5 | 2162–2887 / 1784–2385 | 305.1 / 296.7 | 270.2 / 73.5 | 328.2 / 375.1 | 1209.6 / 1112.0 | 581.2 / 558.0 |
| SHA-256 64K | 1024 | 2721.2 / 2746.6 | 2626–2801 / 2454–2879 | 690.4 / 618.7 | 283.1 / 101.8 | 451.2 / 625.4 | 1166.9 / 1190.7 | 661.6 / 983.7 |
| SIMON-128 64K | 1024 | 2619.8 / 2464.0 | 2532–3125 / 2331–2834 | 615.3 / 579.6 | 300.1 / 106.2 | 386.7 / 581.3 | 1199.0 / 1146.3 | 895.8 / 581.5 |
| BLAKE3 64K | 1024 | 2638.7 / 2427.3 | 2530–3299 / 2332–2743 | 656.4 / 564.1 | 284.4 / 102.2 | 380.1 / 573.0 | 1199.9 / 1138.6 | 608.9 / 605.5 |

| Batch | K | Trace | Commit | Bin1 | Gram | Fold | Records/s | Live Gbit/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SHA-256 16K | 256 | 77.3 / 79.5 | 54.0 / 55.0 | 70.2 / 71.3 | 20.3 / 20.1 | 21.4 / 0.0 | 11,524 / 12,115 | 0.319 / 0.335 |
| SHA-256 64K | 256 | 166.6 / 169.6 | 202.3 / 203.8 | 168.9 / 170.8 | 97.0 / 96.4 | 84.2 / 0.0 | 28,896 / 27,550 | 0.799 / 0.762 |
| SIMON-128 64K | 256 | 126.7 / 125.2 | 206.9 / 203.6 | 176.3 / 175.5 | 98.3 / 98.9 | 84.0 / 0.0 | 28,825 / 29,201 | 0.502 / 0.508 |
| BLAKE3 64K | 256 | 137.9 / 137.6 | 209.5 / 207.5 | 170.8 / 170.6 | 103.2 / 102.9 | 84.8 / 0.0 | 29,243 / 29,048 | 0.554 / 0.550 |
| SHA-256 16K | 1024 | 122.9 / 120.8 | 69.5 / 72.7 | 61.9 / 63.9 | 34.0 / 39.2 | 16.8 / 0.0 | 7,386 / 8,703 | 0.204 / 0.241 |
| SHA-256 64K | 1024 | 213.4 / 210.0 | 199.6 / 200.6 | 107.7 / 94.1 | 114.8 / 114.0 | 54.8 / 0.0 | 24,083 / 23,861 | 0.666 / 0.660 |
| SIMON-128 64K | 1024 | 126.0 / 129.7 | 219.7 / 221.1 | 100.7 / 115.4 | 114.4 / 113.5 | 54.6 / 0.0 | 25,015 / 26,597 | 0.435 / 0.463 |
| BLAKE3 64K | 1024 | 146.7 / 137.0 | 235.0 / 212.9 | 108.3 / 100.5 | 112.0 / 113.7 | 54.5 / 0.0 | 24,836 / 26,999 | 0.470 / 0.511 |

* **The host dominates.** "Device stages" is trace + commit + Bin1 + Gram + fold and takes
  0.23–0.72 s. Leaf, bridge and outer are mostly Python and NumPy on two slow cores:
  Fiat–Shamir, the reverse pass, weight tables and sumcheck tails. These numbers say
  little about an accelerator. They are roughly 30–70 times the wall times of the compact
  RTX 3080 prover in [`../cuda-tensorcore`](../cuda-tensorcore/rtx3080.csv), which is
  native code on a different wire. Do not read them as a comparison of the two.
* **No arm wins here.** At K = 256 the two arms differ by less than the trial spread. At
  K = 1024 SPLIFF is 6–18% slower in three batches and level in the fourth: its leaf and
  the layer that holds the committed Gram matrix (2 million digits) cost more host time.
  FastBool's leaf is cheap in this implementation because its column rounds are read off
  the same K × K Gram.
* The verifier ran in the prover's process, restricted to NumPy, on the same two cores. It
  reads the public file and the proof from disk; the time includes key expansion.
* Each warm-up proof was verified from its two files and then re-verified after five
  single-bit flips of the proof (first bit, last bit, three random) and one of the public
  file. All 96 corrupted copies were rejected.
* Wall time excludes compilation (10–76 s per arm on the warm-up), key expansion and
  verification. Gaussian attempts had medians of 1–3.

### Checks

`test_mxu_prover.py` checks the field arithmetic against integer arithmetic, every weight
table against the closed form the verifier evaluates, the three circuit tapes against
the bit-sliced generators and against `hashlib` SHA-256, the reference BLAKE3 compression
and the published SIMON-128/128 vector, and small end-to-end proofs of both arms. The
small proofs must verify, and every single-bit flip of the proof, a flipped public bit, a
shortened or extended proof and a proof presented under the other arm must be rejected.

```sh
PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python 3.12 --with jax --with numpy \
    python -B prover/jax-tpu/test_mxu_prover.py
```

### Running

On the accelerator, from this directory, with `accel_bench.py` and `ntt_verify.py`
beside the script:

```sh
python3 -B tpu_mxu_prover.py bench out=tpu_results.csv trials=5 verify=5
python3 -B tpu_mxu_prover.py verify sha16 256 spliff batch.public batch.proof
```

`bench` draws a fresh private batch on the device for every trial and gives both arms
the same batch. Each configuration gets one warm-up proof per arm, which is written to
disk, verified from the two files and re-verified after single-bit flips of the proof and
of the public file; all of those must be rejected. Wall time runs from the start of
trace generation to the end of the terminal opening. It excludes key expansion,
compilation and verification. The CSV proof-size cell stays empty by default.
Set `audit=1` for full configurations to run the repository tampering script on each
final proof and public batch before recording the file size from disk.

## Stage-1 kernel microbenchmarks

The remaining scripts time stage-1 kernels of the Gram-fold pipeline on TPU / Tensor-Core
hardware, with exact integer cross-checks of each kernel. None of them is a prover:

- Nothing is hashed between passes, so no challenge depends on a commitment.
- No outer PCS runs and no proof is serialized. **None of these scripts reports a proof size.**
  Apart from `tpu_mxu_prover.py` above, the serialized proofs are produced by
  [`../libspliff`](../libspliff) and [`../apple-metal`](../apple-metal).
- Rates printed as `k/s` or `kH/s` are instances per second of kernel wall time.

### Files

| File | What it does |
| --- | --- |
| `accel_bench.py` | JAX harness: GEMM ceilings, bit-sliced trace generators, the Profile B4 NTT commitment at rank `B4_RANK`, three stage-1 passes with a live exact integer check of the last chunk. |
| `run_cuda_tc_bench.py` + `cuda_tc_fused.cu` | Fused shared-memory WMMA INT8 GEMM kernels, the pseudo-Mersenne NTT commitment kernel and warp-ballot trace generators, each checked against a reference before timing. |
| `run_hybrid_best_bench.py` | The same trace kernels with `torch._int_mm` (cublasLt) GEMMs, and a sumcheck fold kernel timed on random tensors. Runs no commitment. |
| `local_verify.py`, `cone_upgrades_verify.py`, `ntt_verify.py` | NumPy references and exact verifier checks used by the above. |
| `tpu_mxu_prover.py`, `test_mxu_prover.py`, `test_cpu.py` | The MXU prover described above and its checks. Not a microbenchmark. |
| `t4_mxu_results.csv` | One recorded Tesla T4 run of `tpu_mxu_prover.py`: 16 configurations, five warm proofs each. Not a TPU measurement. |
| `test_tiled.py` | Runs the JAX kernels on two tiles with a padded tail against the exact verifier. Needs `jax`. |
| `t4_jax_results.json` | One recorded Tesla T4 run of an earlier `accel_bench.py`. |

### What the numbers are not

**The INT8 left-GEMM is not a commitment.** The kernels named `int8_left_gemm` compute
`A W` over the integers with an int8 key and no modular reduction (in two of the three
call sites, with the same key block for every tile). They were previously labelled
"Plain SIS". With entries bounded by 127 the product never reaches any 31- or 64-bit
modulus, so reducing it would change nothing; a plain SIS commitment needs a key
uniform mod q, which costs several int8 limbs per entry and is not implemented here.
The timings are kept as a GEMM-throughput reference of the pass-1 shape. The exact
verifier's check V4 on this output tests the kernel's arithmetic as a linear map and
nothing else. The only commitment these scripts time is the Profile B4 NTT one.

**Module rank.** Profile B4 uses rank 7 at K = 256 columns and rank 8 at K = 1024
(`B4_RANK`, `B4_RANK_K1024` in `ntt_verify.py`). The CUDA NTT commitment kernel was
hardcoded to rank 4; it now takes the rank and is checked at 7 and 8.

**The pruned SHA-256 cone.** `run_hybrid_best_bench.py` used to time its
`SHA-256-Pruned27k` row on the first 27,648 rows per window of the unpruned 31,232-row
cone. It now gathers the 864 kept words per instance on the GPU
(`SHA256_PRUNED_KEEP_WORDS`), checks that against the NumPy prune, and includes the
gather in the trace time.

### Recorded results

`t4_jax_results.json` keeps its timings as recorded. Its keys were renamed to the
current script's names, and three size fields were removed: two were proof sizes for an
outer PCS that the run did not execute, and the third used a raw-size accounting the
script no longer has. The run predates the `ntt_b4_rank` field, so the rank behind its
`ntt_b4` timings is unrecorded.

Result files from the two CUDA scripts were deleted: every row carried a hardcoded
proof size, the NTT timings were at rank 4, and the pruned rows were not pruned. The
CUDA changes above have not been run on a GPU since; the next run regenerates the
files.

### Running the kernel check

```sh
PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python 3.12 --with jax --with numpy \
    python -B prover/jax-tpu/test_tiled.py
```

The CUDA scripts expect a notebook GPU with `nvcc`, `torch` and the sources under
`/content`.
