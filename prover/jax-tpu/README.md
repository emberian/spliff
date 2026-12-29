# jax-tpu: stage-1 kernel microbenchmarks

Everything in this directory is a **stage-1 kernel microbenchmark** for the Gram-fold
pipeline on TPU / Tensor-Core hardware, with exact integer cross-checks of each kernel.
None of it is a prover:

- Nothing is hashed between passes, so no challenge depends on a commitment.
- No outer PCS runs and no proof is serialized. **No script here reports a proof size.**
  The serialized proofs are produced by [`../libspliff`](../libspliff) and
  [`../apple-metal`](../apple-metal).
- Rates printed as `k/s` or `kH/s` are instances per second of kernel wall time.

## Files

| File | What it does |
| --- | --- |
| `accel_bench.py` | JAX harness: GEMM ceilings, bit-sliced trace generators, the Profile B4 NTT commitment at rank `B4_RANK`, three stage-1 passes with a live exact integer check of the last chunk. |
| `run_cuda_tc_bench.py` + `cuda_tc_fused.cu` | Fused shared-memory WMMA INT8 GEMM kernels, the pseudo-Mersenne NTT commitment kernel and warp-ballot trace generators, each checked against a reference before timing. |
| `run_hybrid_best_bench.py` | The same trace kernels with `torch._int_mm` (cublasLt) GEMMs, and a sumcheck fold kernel timed on random tensors. Runs no commitment. |
| `local_verify.py`, `cone_upgrades_verify.py`, `ntt_verify.py` | NumPy references and exact verifier checks used by the above. |
| `test_tiled.py` | Runs the JAX kernels on two tiles with a padded tail against the exact verifier. Needs `jax`. |
| `t4_jax_results.json` | One recorded Tesla T4 run of an earlier `accel_bench.py`. |

## What the numbers are not

**The INT8 left-GEMM is not a commitment.** The kernels named `int8_left_gemm` compute
`A W` over the integers with an int8 key and no modular reduction (in two of the three
call sites, with the same key block for every tile). They were previously labelled
"Plain SIS". With entries bounded by 127 the product never reaches any 31- or 64-bit
modulus, so reducing it would change nothing; a plain SIS commitment needs a key
uniform mod q, which costs several int8 limbs per entry and is not implemented here.
The timings are kept as a GEMM-throughput reference of the pass-1 shape. The exact
verifier's check V4 on this output tests the kernel's arithmetic as a linear map and
nothing else. The only commitment timed in this directory is the Profile B4 NTT one.

**Module rank.** Profile B4 uses rank 7 at K = 256 columns and rank 8 at K = 1024
(`B4_RANK`, `B4_RANK_K1024` in `ntt_verify.py`). The CUDA NTT commitment kernel was
hardcoded to rank 4; it now takes the rank and is checked at 7 and 8.

**The pruned SHA-256 cone.** `run_hybrid_best_bench.py` used to time its
`SHA-256-Pruned27k` row on the first 27,648 rows per window of the unpruned 31,232-row
cone. It now gathers the 864 kept words per instance on the GPU
(`SHA256_PRUNED_KEEP_WORDS`), checks that against the NumPy prune, and includes the
gather in the trace time.

## Recorded results

`t4_jax_results.json` keeps its timings as recorded. Its keys were renamed to the
current script's names, and three size fields were removed: two were proof sizes for an
outer PCS that the run did not execute, and the third used a raw-size accounting the
script no longer has. The run predates the `ntt_b4_rank` field, so the rank behind its
`ntt_b4` timings is unrecorded.

Result files from the two CUDA scripts were deleted: every row carried a hardcoded
proof size, the NTT timings were at rank 4, and the pruned rows were not pruned. The
CUDA changes above have not been run on a GPU since; the next run regenerates the
files.

## Running

```sh
PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python 3.12 --with jax --with numpy \
    python -B prover/jax-tpu/test_tiled.py
```

The CUDA scripts expect a notebook GPU with `nvcc`, `torch` and the sources under
`/content`.
