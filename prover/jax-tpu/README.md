# PM60 Gram folding on JAX

[`tpu_mxu_prover.py`](tpu_mxu_prover.py) proves positive-cone statements using
`spliff` or the paired `fastbool` arm. It supports SHA-256, SIMON-128/128,
BLAKE3 and [64-step blind rotation](../../apps/vfhe-blind-rotation/README.md).
The command-line CPU verifier reads a public statement and a proof. It
derives the circuit, key, shape and challenges locally. A proof from the
previous implementation cannot be used with this verifier.

**Security scope.** The PM60 wire uses 1,280 image coordinates, blinded
commitments, masked sumchecks and rejection-sampled openings. The checks in
[`verify_profile.py`](verify_profile.py) establish arithmetic facts and an
interactive Gram error term below 2⁻¹³⁵ for the listed SPLIFF shapes. Neither
that term nor the rank certifies a 135-bit post-quantum argument. There is
no BKZ-1326 certificate, extraction theorem for this wire, or end-to-end
HVZK or quantum Fiat–Shamir proof here. Treat it as experimental and use
test data. See [the fold](../../paper/sections/04_gram_folding.tex) and
[the masking assumptions](../../paper/sections/05_closure.tex).

## Run

Use Python with NumPy and JAX for proving. Verification works with NumPy alone.
The optional C++17 host library needs OpenSSL and pkg-config. It includes
public keys and circuit transposes, checks their source digest, and installs
under `~/.cache/spliff/mxu_pm60.so`. Use `make OUT=...` and set `MXU_CPU` to
the same path to relocate it. An empty `MXU_CPU` selects the NumPy reference.

From this directory, the following exercises both arms at full image rank
with 32 columns, 64 SIMON instances and 4,096-row blocks.

```sh
make
python3 -B verify_profile.py --tiles
python3 -B -m unittest test_mxu_prover test_cpu test_tiled
out=$(mktemp -d)
python3 -B tpu_mxu_prover.py bench small=1 k=32 works=simon trials=1 verify=1 \
    dir="$out" out="$out/results.csv"
for arm in spliff fastbool; do
    batch="$out/simon-32-$arm"
    python3 -B tpu_mxu_prover.py verify simon 32 "$arm" "$batch.public" "$batch.proof" --small
done
```

Omit both small flags for full batches. The standard settings are
`works=sha16,sha64,simon,blake3 k=256,1024 arms=spliff,fastbool`.
The SHA workloads contain 16,384 or 65,536 messages. The others contain
65,536 instances. Each public record is a 32-byte digest or a SIMON
plaintext and ciphertext pair. `audit=1` runs the repository tampering
suite before reporting a file size. Keep the output directory outside
the checkout. Full runs require substantial host RAM and disk.

## Wire and verifier

The ring is `Z_p[X]/(X^64+1)` for `p = 2^60 − 399`. Its eight degree-eight
factors are `X^8 − ζ^(2i+1)` for `ζ = 155081206635847819`. The implementation
uses coefficient order for negacyclic convolution. The tests compare its
product with each slot. The independent sumcheck field is `F_p[T]/(T^3 − 3)`.
SHAKE expansion rejects out-of-range residues. The transcript uses the
`SPLIFF-PM60/mxu/v2` profile and binds the public data, circuit identity,
arm, dimensions, field and opening parameters.

The prover first commits the packed witness W and virtual cone rows V.
It derives a shared 256-row Bin1 projection J, commits Y and, in SPLIFF,
the Gram matrix G. Only then does it draw 19 columns of α from the
255-symbol signed-byte alphabet. It commits norm slacks before drawing
the relation mixers. The verifier evaluates the following constraints at
the terminal point of a quadratic sumcheck. A second, cubic sumcheck
checks bitness of W, V, Gram bits and slack bits at the same point.

| Check | Authenticated relation |
|---|---|
| V1 | Each block and column has `‖Y‖² + slack = 1296 H`. |
| V2 | The contraction of G against a fresh skew-symmetric matrix vanishes. |
| V3 | Each block and folded column has `‖Z‖² + slack = 16 K 127² H`. |
| V4 | Z is defined as Wα on the authenticated columns. The same linear combination acts on commitments with both blind blocks. There is no independently supplied Z. |
| V5 | The full `JW = Y` projection is tied to W. Multiplication by α gives the folded equation. |
| V6 | An independent linear mixer checks `1ᵀ(Vα) = diag(G)ᵀα`. |
| V7 | Two mixers check `(Vα)ᵀ(Vα) = αᵀGα`. |
| V8 | The affine adjoint ties V to W and enforces the public ports. Application equations that depend on the step index use the original columns. |

The verifier recombines Y from three signed-byte planes. Its field value
is constrained to JW, whose integer magnitude is at most H once W is
Boolean. The bounded slacks and binary G representation keep the norm
and Gram residuals below half the modulus before mixing. FastBool uses
the same projection, affine ties, bit checks and masked opening with a
direct sum of `V(V−1)`. It omits G, α and the folded norms.

### What is hidden

* Each image is `A[data, pads, s] + e` with 20 secret rings and 20
  identity-error rings. Both use independent width-seven discrete
  Gaussian coins. The separate Libra key follows the same convention.
* The committed Libra coefficients multiply `1−2X`, `X(X−1)` and, only
  in the cubic stream, `X²(X−1)`. Each basis sums to zero on the Boolean
  endpoints. The verifier checks the running mask against an authenticated
  linear evaluation of the bank.
* Two extra Boolean axes place the real pair at (0,0), a left pad at
  (1,0), a right pad at (0,1) and zeros elsewhere. No pad changes the
  Boolean sum. At the final point the two factors each carry an independent
  uniform extension-field pad. The verifier rejects zero pad multipliers.
* The final two openings bind the padded values and mask evaluations before
  the ring challenges. [The sampler](discrete_gaussian.py) brackets every
  cut of the 22σ-truncated CDT at 256-bit precision using integers. Four
  independent draws widened in radix 128 approximate the wide Gaussian.
  Rejection uses an integer Bernoulli comparison, a fresh nonce per try and
  `400 ‖shift‖² ≤ variance` over data, pads, secret and error together.
  The verifier checks both response norms, canonical residues and exact
  file length. The sampler is variable-time.

### Memory and measured runs

This version opens the block columns directly. The simpler verifier
comes at a substantial wire cost. Each column adds 10,240 bytes for the
image and 3,072 bytes for its two padded evaluations. Total proof size
is linear in the number of blocks at fixed height. The old cascade and
its size limits no longer apply.

The key expands one rank and 4,096 inputs at a time. The contraction
panel has at most 256 columns. Projection, Gram, fold, prefix evaluation
and response mixing use signed-byte `lax.dot_general` with int32 output.
For fixed block height the prefix prover rereads each block once per
ring-row bit. Host work includes field products, sumcheck reductions,
coin generation and public adjoints. The Python process also holds
packed and unpacked traces, folded tables and wire buffers.

`verify_profile.py --tiles` checks the lowered dot types and prints XLA
memory estimates. With JAX 0.12.2 on an Intel Core i9-12900 CPU, compiled
temporary storage was 15,224,904 bytes for the image panel, 8,388,680
for the CMUX Bin1 kernel and 2,818,048 for the response panel. The image
panel also has 1,703,936 input and 2,621,440 output bytes. These are
per-kernel sizes. Overall host memory reaches gigabytes.

The [paired CMUX run](../../apps/vfhe-blind-rotation/README.md#paired-cpu-run)
exercises both protocols on 16,777,216 and 33,554,432 witness bits.
On two pinned Ryzen AI 9 HX PRO 370 cores, the first qualifying warm
SPLIFF proofs took 25.820 and 49.338 seconds, respectively. FastBool took
24.871 and 48.075 seconds. These are individual CPU samples. See the
linked run for the CPU isolation filter, software versions and all retained
samples. All four standalone proofs passed the tampering suite. No TPU timing is available for this wire.

### Historical accelerator measurements

[`t4_mxu_results.csv`](t4_mxu_results.csv) records a Tesla T4 run of the
retired, unblinded prover with a different modulus, image, sampler and
wire. Its timings and proof sizes do not describe PM60.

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
| `t4_mxu_results.csv` | Historical Tesla T4 run of the retired wire: 16 configurations, five warm proofs each. Not a TPU measurement. |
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
