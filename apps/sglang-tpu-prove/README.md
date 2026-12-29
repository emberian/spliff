# SGLang-Jax integer MoE inference with SPLIFF proofs

A JAX integer (W4A8) mixture-of-experts transformer engine, organised after the MoE layers of [SGLang-Jax](https://github.com/sgl-project/sglang-jax), together with a prover and standalone CPU verifier for exactly the computation it runs. The prover's three linear stage-1 kernels can run on a JAX accelerator as `int8 x int8 -> int32` matrix products.

**Research use only.** The proof protocol is the one of the sibling [sparkprove-zkml](../sparkprove-zkml/README.md) application, whose README states its limits: no end-to-end soundness or zero-knowledge proof, parameters that need independent review, and **no established post-quantum security level**. Nothing here changes that. A level of 128 or more post-quantum bits has not been established for these proofs and is not claimed.

## What is and is not here

| Asked for | State |
|---|---|
| SGLang-Jax-derived JAX MoE engine, INT4 weights, INT8 activations, `jax.lax.dot_general(..., preferred_element_type=int32)` | Done. Bit-for-bit equal to the prover's Rust reference on every tested shape, in both a selection-bit-gated mode and an active-experts-only mode. |
| Succinct proof with a standalone CPU verifier (no weights, no trace, no router replay) | Done by reuse. Proofs are 130,530 to 134,293 bytes on the shapes below and verify in 0.07 to 0.65 s. |
| Stage-1 commitment, Gram and Bin1 as INT8 matrix products on a JAX device | Done as an untrusted kernel service. Exact against the host on every call when cross-checking is on. On a CPU JAX device the served commitment is 8 to 37 times slower than the host kernel. |
| Runs on a single-chip Cloud TPU v5e-1 / v6e-1 | **Not measured.** All 28 requests for either TPU variant on 2026-12-29 were refused for capacity. The Linux x86-64 build was validated on a cloud CPU VM instead. See [Cloud runs](#cloud-runs). |
| Inference and proving of pretrained `Qwen/Qwen4-35B-A3B`, `Qwen/Qwen3.8-Flash-Next`, `Llama-4-Maverick-17B-128E` | **Not done, and not possible with this circuit.** See [Why not the pretrained checkpoints](#why-not-the-pretrained-checkpoints). The benchmarks prove synthetic INT4 models that have each checkpoint's expert count and top-k. |
| Unselected experts as all-zero rings skipped in O(1) | **Only partly true in this encoding.** 96.9 to 99.2% of (token, expert) pairs are unselected, but 33.9 to 45.2% of routed-input rings are skipped, with a structural ceiling of 50%. See [Zero skipping](#zero-skipping). |

## Layout

| Path | Role |
|---|---|
| `sgl_jax_prove/int_moe.py`, `int_model.py`, `int_ops.py`, `tables.py` | The JAX engine. Router gate, top-k, grouped expert execution, integer RMSNorm, table SiLU and exp, softmax, greedy argmax over the whole vocabulary. |
| `sgl_jax_prove/stage1_kernels.py` | Ring commitment, Gram matrix and Bin1 projection as INT8 products, with NumPy references. |
| `sgl_jax_prove/kernel_service.py` | Serves those kernels to the prover over a Unix socket. |
| `src/main.rs` | Command line. The protocol modules are the sparkprove sources, included by path, so there is one copy of the protocol. |
| `src/backend.rs` | The accelerator ABI those sources call, implemented on the host, with optional dispatch to the kernel service. |
| `src/kernels_portable.rs`, `csrc/compat/` | Integer GEMM and the header shims that let the shared C++ build on x86-64 Linux. |
| `bench/` | Host build script and the measurement drivers. |
| `tests/` | See [Validation](#validation). |
| `results/` | Recorded measurements. |

Three small additions were made to the sparkprove sources so that a model file can declare any supported shape: `Shape::valid`, `Shape::parse` and `Shape::from_header`, used by `setup` and by the verifier's shape lookup. The four original shapes are found first, so existing keys and proofs are unaffected. The verifier previously accepted those four shapes only. The new ones have had honest and negative tests here and nothing more: the parameter analysis of the protocol was not redone for them.

## The model that is proved

`SHAPE` is `layers,d,heads,groups,experts,top_k,vocab`. Even layers have a dense SwiGLU feed-forward of width `2d`. Odd layers have a router, one shared expert and `experts` routed experts of width `d`, with the top `top_k` selected per token. Attention is causal grouped-query attention without position encoding. Decoding is greedy with a full-vocabulary argmax. Supported widths are powers of two from 16 to 512: the 22-bit product accumulator of the public graph holds `8 * 128 * 2d` only up to `d = 512`.

This is the sparkprove reference transformer. It is not the block graph of any released checkpoint.

## Build and run

Rust, a C++20 Clang and Python 3.12 with `jax` and `numpy`. Keep build output outside the repository.

```sh
export PYTHONDONTWRITEBYTECODE=1
export CARGO_TARGET_DIR=/absolute/path/outside/the/repository
cargo build --release --locked            # in apps/sglang-tpu-prove
bin=$CARGO_TARGET_DIR/release/sglang_tpu_prove

"$bin" setup 2,64,4,2,8,2,256 random key  # or an INT4 weight file in place of `random`
"$bin" prove key 9,0,12 3 reply
"$bin" verify key/model reply/request reply/proof.bin
```

On a Linux x86-64 host, `bench/setup_host.sh /absolute/build/dir` installs what is missing and builds.

To move the three stage-1 kernels to the JAX device, start the service and point the prover at it:

```sh
python -B -m sgl_jax_prove.kernel_service /path/to/kernels.sock &
SPLIFF_KERNEL_SERVICE=/path/to/kernels.sock "$bin" prove key 9,0,12 3 reply2
```

`SPLIFF_KERNEL_CHECK=1` recomputes every served result on the host and stops on a difference. `SPLIFF_KERNEL_OPS=commit,gram,bin1` selects which kernels are served. `SPLIFF_KERNEL_STATS=1` prints per-kernel times.

`key/private` holds the weights and the commitment randomness and stays with the prover. `key/model` (14,404 bytes) is the public digest and must reach the verifier through a trusted channel before any request.

## Stage-1 kernels as INT8 products

The prover commits to packed bit planes: four planes per INT4 weight and the bits of every activation cell. Each 256-bit run is a ring element of `F_p[X]/(X^256+1)`, `p = 2^61 - 49663`, and a column's commitment is the sum over its rings of ring times key ring, at rank seven.

* **Commitment.** The key is moved to the coefficient basis and split into eight signed base-256 limbs once. For a live ring, the bit vector becomes its 256 by 256 negacyclic matrix with entries in {-1, 0, 1}, and one `[56, 256] @ [256, 256]` INT8 product gives the 7 by 8 limb rows of the product polynomial. Limb sums stay below 2^31 per dispatch. The host recombines the limbs modulo `p` and transforms back. A ring whose 256 bits are all zero is never sent (under `--constant-time-zk` the public schedule decides which rings are sent, whatever their bits).
* **Gram.** The 64 by 64 matrix of inner products of 64 bit super-columns: an INT8 product of the unpacked bits with their transpose.
* **Bin1.** A ternary projection of every column: an INT8 product of the bits with 256 rows over {-1, 0, 1}.

The service is not trusted. Its outputs enter the proof as commitments and committed statistics, and `tests/test_untrusted_service.py` shows that a single off-by-one in any of the three leads to a rejected proof.

**Cost.** The INT8 formulation of the commitment spends 56 * 256 * 256 = 3.67 million multiply-adds per live ring where the host spends one length-256 transform and 1,792 modular products. On the CPU JAX device used for local testing the served commitment was 8 to 37 times slower than the host kernel (table below). Whether a TPU's matrix unit makes up that factor was the question the cloud run was meant to answer, and it is open.

The remaining prover work (inference trace, Freivalds projections, sumcheck rounds, the folds and the R36 opening) runs on the host in both configurations.

## Zero skipping

Two different quantities are easy to confuse.

* **Routed pairs.** A token uses `top_k` of `experts` routed experts, so `1 - top_k/experts` of the (token, expert) pairs do no work in native inference: 96.875% at 256 experts top-8, 98.047% at 512 top-10 and 99.219% at 128 top-1. The JAX engine's active-only mode multiplies only the routed pairs and returns the same integers as the gated mode.
* **Proof rings.** The public graph contains every expert, with input `selection_bit * x`. A signed INT8 cell is stored with an offset of 128, so a deselected input is the bit pattern `10000000` and not zero. With 64 token lanes a ring holds four planes of one cell: the low-nibble ring is zero when an expert is deselected at every position, and the high-nibble ring never is. At most half of the routed-input rings can therefore be skipped, and with 32 or fewer positions a ring holds all eight planes and none are.

Measured on the shapes below, the prover skipped 33.9 to 45.2% of routed-input rings and 41.5 to 47.2% of all activation rings. **Proving time is not proportional to `top_k/experts` here**, and the weight commitment covers every expert in any case.

An encoding in which a deselected expert's cells are all-zero bits (for example a gated cell holding `selection_bit * (x + 128)` with the offset moved into a correction product) would lift the ceiling. It changes the constraint system of the shared protocol and was not attempted.

## Measurements

### Local, host kernels

Apple M2 Max (12 cores, 96 GiB), shared with other builds. Two sweeps were recorded, with the load average between 19 and 94, and they differ by up to a factor of two in either direction, so every wall time is one observation on a busy machine. Seeded synthetic INT4 weights, a 61-token prompt and four greedy outputs (16 and two for `tiny`). Prove time includes the prover's own integer inference and serialization and excludes the offline weight commitment. CPU verification is a separate process that reads the model digest, the request and the proof. Sizes are file sizes on disk. `results/local_m2max_run1.csv` and `results/local_m2max_run2.csv` have every column.

| Case | Shape | INT4 weights | Pairs skipped | Routed rings skipped | Prove ms, sweeps 1 / 2 | Proof bytes, sweeps 1 / 2 | CPU verify ms, sweeps 1 / 2 |
|---|---|---:|---:|---:|---:|---:|---:|
| `tiny` | `2,64,4,2,8,2,256` | 193,024 | 75.000% | 0.000% | 847 / 478 | 132,405 / 132,394 | 128 / 85 |
| `qwen4_routing` | `2,64,4,2,256,8,512` | 3,289,088 | 96.875% | 41.133% | 4,230 / 2,532 | 130,650 / 130,630 | 240 / 166 |
| `flash_next_routing` | `2,64,4,2,512,10,512` | 6,451,200 | 98.047% | 45.151% | 5,485 / 11,415 | 131,011 / 130,976 | 297 / 351 |
| `maverick_routing_d256` | `2,256,4,2,128,1,512` | 26,443,776 | 99.219% | 33.923% | 3,153 / 1,666 | 130,530 / 130,545 | 220 / 122 |
| `maverick_routing_d512` | `2,512,4,2,128,1,512` | 105,185,280 | 99.219% | 35.792% | 5,359 / 5,825 | 130,916 / 130,939 | 250 / 219 |
| `maverick_matched_8l` | `8,512,4,2,128,1,512` | 419,168,256 | 99.219% | 38.757% | 25,203 / 24,348 | 134,293 / 134,271 | 551 / 652 |

The case names say which checkpoint's expert count and top-k a synthetic model copies. They are not measurements of those checkpoints. `maverick_matched_8l` has the layer count, width, heads and vocabulary of the sparkprove `matched` fixture with 128 experts and top-1 routing. Its offline weight commitment took 11,019 and 9,554 ms, and an earlier single run proved in 17,117 ms with a peak resident set of 12.3 GB. Proof length varies by a few dozen bytes between runs because the final response is randomised.

**Native inference and overhead.** The same weights and prompt, median of the warm calls:

| Case | Rust host ms, sweeps 1 / 2 | JAX active-only ms | JAX gated ms | Prove over Rust host native |
|---|---:|---:|---:|---:|
| `tiny` | 1.02 / 1.08 | 0.57 / 0.49 | 1.40 / 0.50 | 828 / 443 |
| `qwen4_routing` | 7.65 / 4.58 | 2.23 / 1.70 | 9.28 / 30.21 | 553 / 553 |
| `flash_next_routing` | 6.13 / 7.60 | 1.76 / 1.68 | 14.27 / 13.22 | 895 / 1,502 |
| `maverick_routing_d256` | 28.69 / 12.70 | 2.12 / 5.92 | 5.28 / 8.64 | 110 / 131 |
| `maverick_routing_d512` | 34.76 / 35.88 | 5.50 / 4.37 | 19.45 / 13.48 | 154 / 162 |
| `maverick_matched_8l` | 145.18 / 132.81 | 24.29 / 39.83 | 78.51 / 105.96 | 174 / 183 |

The JAX columns ran on JAX's CPU backend, not on an accelerator. Against the JAX active-only time the prover is 280 to 6,800 times slower on these rows. Both ratios divide a multi-second proof by a millisecond forward of a small model on a loaded machine. They are not an estimate of the overhead on a TPU, and they are far above the 72 to 94 quoted for FlashProve on an H100.

### Local, kernels served from a CPU JAX device

The first four cases with commitment, Gram and Bin1 served by `kernel_service.py` on JAX's CPU backend. This exercises the service path end to end. It is not an accelerator measurement.

| Case | Host commit ms, sweeps 1 / 2 | Served commit ms | Host prove ms | Served prove ms | Served proof bytes | Verify ms |
|---|---:|---:|---:|---:|---:|---:|
| `tiny` | 33 / 19 | 836 / 540 | 847 / 478 | 1,636 / 1,042 | 132,381 / 132,413 | 120 / 71 |
| `qwen4_routing` | 1,043 / 497 | 20,780 / 16,631 | 4,230 / 2,532 | 21,838 / 17,600 | 130,669 / 130,664 | 191 / 274 |
| `flash_next_routing` | 1,550 / 4,993 | 36,117 / 37,712 | 5,485 / 11,415 | 37,608 / 39,454 | 130,983 / 130,999 | 265 / 228 |
| `maverick_routing_d256` | 871 / 530 | 22,713 / 19,622 | 3,153 / 1,666 | 10,166 / 12,389 | 130,559 / 130,575 | 165 / 442 |

Commit times sum the offline weight commitment and the online activation commitment, so they can exceed "prove ms", which covers only the online part. The served commitment was 8 to 37 times slower than the host kernel. Every served run was preceded by a cross-checked run in which all served results equalled the host's.

### Comparison with FlashProve

The task brief quotes FlashProve at an 18.78 MB proof, 17 to 21 s verification and 72 to 94 times native on an H100 for a 128-expert configuration. Those figures were supplied, not measured here, and the sparkprove README cites a different supplied reference of 4,145,300 bytes. Taking that as 18,780,000 bytes, the `maverick_matched_8l` proof (134,293 bytes) is 139.8 times smaller, and CPU verification took 0.38 to 0.65 s. **This is a comparison across different workloads and unreviewed security levels**: synthetic weights, a different transformer block, and a protocol with no security estimate. It establishes neither equal security nor a speedup.

### Cloud runs

* **Cloud TPU v5e-1 / v6e-1: no data.** 28 requests for a single-chip session (15 for v6e-1 and 13 for v5e-1, 2026-12-29 from about 13:06 to 14:14 EST) each ended in HTTP 503 or a timeout, with no session created. The account had compute units and a CPU session allocated at once, so the refusals were for capacity. `bench/kernel_bench.py`, `bench/run_bench.py` and `bench/real_layer_bench.py` are the three programs that were to run there. None of them has run on a TPU.
* **Cloud CPU VM (2 vCPU Xeon 2.2 GHz, 12 GB, Ubuntu 24.04, Clang 18).** `bench/setup_host.sh` built the prover from a clean checkout. The `tiny` case proved in 5,387 ms with a 132,386-byte proof and verified in 651 ms, with the same output IDs as the ARM build. A proof made on the Mac verified on the Linux build and the Linux proof verified on the Mac.

### Why not the pretrained checkpoints

The three repositories exist on the hub and were inspected through their configuration and tensor index files only. No weight file was downloaded anywhere.

| Checkpoint | Size on the hub | Layers, hidden | Experts, top-k | Expert width |
|---|---:|---|---|---:|
| `Qwen/Qwen4-35B-A3B` | 105.8 GiB | 40, 2048 | 256, 8 | 512 |
| `Qwen/Qwen3.8-Flash-Next` | 335.3 GiB | 48, 2560 | 512, 10 | 640 |
| `meta-llama/Llama-4-Maverick-17B-128E` | 748.0 GiB, access-gated | not read (gated) | 128 by its name, top-k not read | not read |

1. **The circuit is a different network.** The two Qwen configurations describe gated linear attention on three of every four layers, hyper-connections, n-gram embeddings, an attention indexer, rotary positions and a sigmoid-gated shared expert. The proved graph has none of these, has no constraint gadget for most of them, and ties the expert width to the hidden width.
2. **Width.** Hidden sizes of 2048 and 2560 exceed the 512 the graph's accumulators cover.
3. **No engine for the architecture.** The SGLang-Jax checkout used here (commit `b3e3e16b`, 2026-10-20) predates `qwen4_moe` and has no model file for it.
4. **Quantisation.** No INT4 calibration of these checkpoints exists here. Rounding their weights to four bits and running integer-only normalisation would not reproduce their outputs, so "real tokens" would not be the model's tokens.
5. **Access.** The Llama-4 repository is gated. No credential was sent to a cloud VM.

`bench/real_layer_bench.py` is the part that does touch real weights: it range-fetches one MoE layer's router and expert tensors, quantises them to INT4 per output row and times the commitment kernel, an 18-row INT8 Freivalds projection and the integer MoE block at the layer's real dimensions. It is a kernel measurement, not inference and not a proof, and it has only been run on a fabricated checkpoint (`tests/test_real_layer_bench.py`).

`vllm-project/tpu-inference` was not used. The block proved here has the shared-plus-routed-expert outline of a Llama-4 MoE layer and none of its score scaling.

## Validation

```sh
export PYTHONDONTWRITEBYTECODE=1
py() { uv run --no-project --python 3.12 --with jax --with numpy python -B "$@"; }
cargo test --release -- backend:: kernels:: metal:: protocol::controls protocol::roundtrip moe_transformer::native_agrees
py tests/test_stage1_kernels.py
py tests/test_int_engine.py "$bin" NEW_DIR
py tests/test_untrusted_service.py "$bin" NEW_DIR
py tests/test_statement_binding.py "$bin" NEW_DIR
py tests/test_real_layer_bench.py NEW_DIR
python3 -B ../../scripts/test_proof_tampering.py --samples 256 --multi 64 --tamper-public \
  --public reply/request --proof reply/proof.bin -- "$bin" verify key/model '{public}' '{proof}'
```

* **Backend conformance.** The sparkprove tests that pin the accelerator ABI (commitment tiles, Gram stripes, Bin1, plane packing, the sumcheck round, the signed fold, the public schedule) pass on `src/backend.rs`, on the host and again through the kernel service with cross-checking. 10 and 7 tests.
* **Cheating witnesses.** `protocol::controls` builds proofs from a changed weight, a flipped activation, **rotated router selections**, wrong exp and SiLU lookups and a non-argmax output, plus encoding and framing faults. All are rejected, on both backends. It runs on the `small` shape.
* **Engine parity.** `tests/test_int_engine.py`: 161 checks against the Rust reference over the `small`, `matched` and a `4,32,4,2,8,3,64` shape, gated and active-only.
* **Untrusted service.** One wrong entry in a served commitment, Gram matrix or Bin1 projection gives a proof the verifier rejects. The clean run is accepted.
* **Statement binding.** Two weight files that differ only in the router matrix route all nine positions differently. Each honest triple verifies. The other model's digest, a foreign proof, a changed output ID and a changed prompt ID are rejected.
* **Bit tampering.** `scripts/test_proof_tampering.py` with the model digest held fixed. Counts include the script's boundary cases and public-request flips.

| Proof | Bytes | Mutations rejected |
|---|---:|---:|
| `tiny`, `2,64,4,2,8,2,256` | 132,360 | 821 of 821 |
| `qwen4_routing`, `2,64,4,2,256,8,512` | 130,641 | 914 of 914 |
| `flash_next_routing`, `2,64,4,2,512,10,512` | 131,041 | 914 of 914 |
| `maverick_matched_8l`, `8,512,4,2,128,1,512` | 134,265 | 914 of 914 |

* **x86-64 shims.** `tests/neon_compat.cpp` hashes the output of every NEON intrinsic the shared headers use over 20,000 random inputs. The native ARM build and the x86-64 build against `csrc/compat/arm_neon.h` printed the same digest.

Rejection of sampled mutations and of six kinds of cheating witness is evidence that the checks are wired. It is not a soundness argument.

## Known limits

* The prover's memory grows with the weight count: 12.3 GB peak for 419 million INT4 weights.
* Request limits are those of the verifier: 1 to 128 prompt IDs, 1 to 16 outputs.
* Zero skipping follows the actual bits unless `--constant-time-zk` is given, so timing reveals sparsity.
* The kernel service holds one prover connection at a time and keeps uploaded keys for its lifetime.
