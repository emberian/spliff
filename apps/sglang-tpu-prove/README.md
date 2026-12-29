# W4A8 MoE inference and proofs with JAX

The Rust prover executes an integer transformer and proves its greedy output IDs. A separate CPU process verifies the model digest, request and proof. It needs no weights, routing decisions, activation trace, accelerator or kernel service. The JAX engine runs the same integer arithmetic in active-only and selection-gated modes.

**Research software.** The [shared protocol](../sparkprove-zkml/README.md) has no end-to-end soundness or zero-knowledge proof here. These experiments establish no post-quantum security level.

## Qwen4-35B-A3B full text checkpoint

**Blocked before weight transfer.** The [attempt record](results/qwen4_35b_full.json) contains no inference or proof measurements. The NVIDIA H100 request was rejected. Both NVIDIA A100 options and NVIDIA L4 returned HTTP 503. No session remained active. No checkpoint weight bytes reached the local machine.

The metadata check compared all 1,102 text and output tensor names in the [pinned index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json) with the Rust layout. It also checked the [configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) and [Transformers source](https://github.com/huggingface/transformers/blob/312d00aad03056da5ae56c1302b5db594b92e711/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) by SHA-256. The 29,950,207,672-byte private layout is calculated from dimensions. The CUDA path, tensor shapes inside the shards, memory peaks and generated text remain unverified.

The new driver covers preparation, offline commitment and inference. After building as described below, the first command reads public metadata and Python source only. The second requires a Linux NVIDIA host with CUDA PyTorch, Triton, Tokenizers, NumPy, GPU JAX and space for the private checkpoint. Keep the entire run directory on that host.

```sh
python -B bench/qwen4_run.py --bin "$bin" --metadata-only
python -B bench/qwen4_run.py --bin "$bin" --private-run-dir "$work/qwen4"
```

* `bench/qwen4_checkpoint.py` checks for Linux and CUDA before shard access. It reads headers and contiguous text ranges in windows up to 64 MiB. It excludes vision and multi-token prediction weights. Routed matrices and the 128 n-gram shards use signed INT4, other projection weights and token embeddings use INT8. Each output row retains its FP32 scale.
* `qwen4-commit` streams these files, scales, normalization vectors, convolution filters and lookup constants through the rank-seven bit commitment and outer root. The model header `Q4TEXT01` includes a digest of the revision and ordered file layout. The private file contains the column blinds and root opening. The offline command requires both commitment kernels on a GPU.
* `bench/qwen4_forward.py` takes the first 48 tokens of the science prompt in `PROMPT` using `tokenizer-compat/tokenizer.json`. It requests 16 greedy outputs, checks each against the 248,320-way argmax and evaluates the final token as input too. The forward timer covers one warm 64-position call. Decoding by recomputing prefixes has a separate timer. The graph uses four streams, the n-gram module in the second layer, 30 recurrent and 10 indexed attention blocks, 40 routed and shared expert blocks, and the final normalized mixer. Weight projections use signed INT8 inputs and INT32 sums. Scales, nonlinearities, depthwise convolution, attention and recurrent state use FP32.
* The driver compares selected expert products, routing IDs, stream states and logits bit for bit. It checks deselected products and counts zero rings in the gated inputs. The 655,360 possible blocks and 634,880 unselected blocks (96.875%) follow from the shape. Measured skip rates require a successful run. The independent 18-row projection checks do not bind the computations to the offline root.

**Proof gap.** The shared online circuit lacks these operators and scaled arithmetic. Its current model width limit is 512. The Wasm verifier accepts only its two built-in shapes and requires fewer than 2³¹ packed bits. The routed weights alone occupy 128,849,018,880 bits at INT4. The current verifiers reject the new model header. The driver does not emit a proof. No CPU or Wasm acceptance, tampering result, latency target or security level has been established for this checkpoint.

## Tesla T4 measurements

The host had two Intel Xeon vCPUs at 2.00 GHz and 12 GiB RAM. JAX 0.11.1 used one Tesla T4 with 15 GiB VRAM. Each case used seeded synthetic INT4 weights, a 61-token prompt and four greedy outputs. The checkpoint names identify routing shapes. The [pretrained layer measurements](#pretrained-layers) use actual checkpoint tensors separately.

| Case | Shape | Expert groups skipped | Rank rings skipped | Prove ms | Proof bytes | CPU verify ms | Rejected / tested |
|---|---|---:|---:|---:|---:|---:|---:|
| Matched | `8,512,4,2,4,1,512` | 75.00000% | 75.00000% | 38,763.318 | 103,101 | 1,094.327 | 654 / 654 |
| Qwen4 | `2,64,4,2,256,8,512` | 96.87500% | 99.60938% | 17,564.162 | 102,331 | 973.153 | 654 / 654 |
| Flash-Next | `2,64,4,2,512,10,512` | 98.04688% | 99.80469% | 30,631.613 | 102,798 | 1,408.817 | 654 / 654 |
| Maverick | `2,256,4,2,128,1,512` | 99.21875% | 99.21875% | 16,490.445 | 102,005 | 869.302 | 654 / 654 |

* **Prove** is one online measurement after a host cross-check of the four GPU operations. It includes Rust trace construction, device transfers, commitments, sumchecks, folds, the terminal opening and serialization. It excludes offline setup and disk writes. The first two cases in execution order (Maverick and Qwen4) shared some VM resources with layer measurements. Timings are individual observations.
* **Verify** is the median of three fresh processes on the same VM, including reading all three public files and excluding process launch. The verifier used the tiled Bin1 calculation below. **The 25 ms target remains open.** The [JSON](results/tesla_t4.json) includes all three samples and the initial verifier timings. The [CSV](results/tesla_t4.csv) includes aggregate activation skips, kernel times, setup and native inference. Per-kernel counters cover both offline and online work.
* **Proof bytes** are from `os.path.getsize` on the serialized proof. The public files alone crossed to an Apple M2 Max. The file size and SHA-256 matched the VM copy. Each standalone verifier accepted the original. The repository mutation suite then checked framing, single-bit and multibit proof changes and public request changes. Randomized proofs can differ in length.
* The measured prover used the token-local layout and all four device kernels. The current packer writes those rings directly, saving the intermediate plane transpose. Tests compare its output with the two-pass layout used for timing. The final Linux verifier also accepted all four measured files.

### Reading the two skip rates

A routed matrix has one input column per expert **per top-k rank**. Let `b` be that rank's one-hot selector and `x` the signed INT8 input. The logical selection gate constrains `v = b*x`. The committed byte is

```text
u = v + 128*b = b*(x+128)
v = sum(2^j * bit[j] for j = 0..7) - 128*b
```

The correction multiplies the same constrained selector in both the selection equation and the Freivalds projection. A deselected byte is zero in every plane. A selected zero encodes as 128 and a selected -128 encodes as zero. Both reconstruct exactly.

Each 256-bit routed ring holds 32 features from one token, one expert, one projection and one rank. Storage order is feature block, token, feature, bit. The public opening assigns the eight low index bits to a ring and the following index bits to the token. The routed terms in the linear sumcheck use this transpose on both sides. Ordinary cells keep their token-fast plane layout.

* **Rank rings** count the actual all-zero rings over real tokens. A rank selects one expert, even for top-10.
* **Expert groups** combine the rank copies of the same matrix, feature block and token. A group counts as skipped only when all its rings were zero. This measures the same unit as the top-k selection fraction. The counter scans the packed words. It excludes padded tokens and does not assume that an active vector must be nonzero.
* Skipping affects the online activation commitment. All experts' weights still enter the offline commitment. Timing in the default mode reveals sparsity. With `--constant-time-zk`, the public schedule determines work and counters, so the measured private skip rates do not apply.

## Build and run

Use a recent Rust toolchain, Clang with C++20, `patch`, Python, NumPy and JAX. Keep build and benchmark output outside the source tree. For GPU measurements the Python environment must expose a GPU to JAX.

```sh
# Run here in apps/sglang-tpu-prove
export PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d)
export CARGO_TARGET_DIR="$work/build"
export RUSTFLAGS="-C target-cpu=native"
cargo build --release --locked
bin=$CARGO_TARGET_DIR/release/sglang_tpu_prove

"$bin" setup 2,64,4,2,8,2,256 random "$work/key"
"$bin" prove "$work/key" 9,0,12 3 "$work/reply"
"$bin" verify "$work/key/model" "$work/reply/request" "$work/reply/proof.bin"
```

On a Linux x86-64 VM, `bash bench/setup_host.sh "$CARGO_TARGET_DIR"` installs missing build tools and runs the release build. The public model digest must reach the verifier over a trusted channel. Keep `key/private` with the prover.

The shape syntax is `layers,d,heads,groups,experts,top_k,vocab`. The `matched` alias expands to `8,512,4,2,4,1,512`. Even layers use a dense SwiGLU of width `2d`. Odd layers use a shared expert and routed experts of width `d`. The graph implements integer RMSNorm, causal grouped-query attention, table SiLU and softmax, and a whole-vocabulary argmax. It accepts power-of-two widths from 16 through 512. Each request has 1 to 128 prompt tokens and 1 to 16 outputs, with at most 128 positions in the trace.

### Reproduce the proof sweep

```sh
export RAYON_NUM_THREADS=2 XLA_PYTHON_CLIENT_PREALLOCATE=false
python -B bench/run_bench.py --bin "$bin" --work "$work/run" --out "$work/run.json" \
  --backends service --require-accelerator --kernel-ops commit,gram,bin1,outer \
  --commit-batch 1024 --seed 42 --tamper-samples 96 --tamper-multi 16 \
  --case maverick=2,256,4,2,128,1,512:61:4 \
  --case qwen4=2,64,4,2,256,8,512:61:4 \
  --case flash=2,64,4,2,512,10,512:61:4 \
  --case matched=matched:61:4
python -B bench/summarize.py "$work/run.json" "$work/run.csv"
```

The driver cross-checks the service against host arithmetic before timing, checks native JAX output IDs in both modes and runs `scripts/test_proof_tampering.py` with `--tamper-public`. It reports file sizes only for tested proofs. The recorded sweep ran the mutation suite separately on the same public files to free the GPU. The matched native measurement uses the router padding fix for narrow INT8 outputs. Padding is removed before top-k to preserve ties and negative scores.

To use the service outside the driver, start `python -B -m sgl_jax_prove.kernel_service "$work/kernels.sock"` and set `SPLIFF_KERNEL_SERVICE` to that socket for the prover. `SPLIFF_KERNEL_CHECK=1` recomputes each operation on the host. `SPLIFF_REPORT_SKIPS=1` prints activation and routing counts. `SPLIFF_KERNEL_STATS=1` prints call counts and timings.

## What runs on the accelerator

`sgl_jax_prove/stage1_kernels.py` uses compiled `lax.scan` loops and INT8 `dot_general` with INT32 accumulation. A service request returns one result after all tiles. The bit and digit commitments use the same degree-256 negacyclic convolution.

* **Bit commitment.** Split the coefficient-domain key into eight signed base-256 limbs per rank. The device multiplies 56 key rows by the signed rotation matrix of each live bit ring and sums by column.
* **Outer roots and digit columns.** Split signed inputs into three balanced radix-255 digits. The digit range is -127 through 127 so negation is exact in INT8. The device multiplies all three planes and widens the INT32 dot products to INT64 before recombination. The host recombines key limbs modulo the commitment prime, transforms back and applies the public root block multipliers.
* **Gram and Bin1.** The device unpacks bit stripes and computes the 64-row Gram matrix and 256 ternary projections. The CPU verifier generates the same public projection stream in 1,024-bit stripes. Only one stripe's byte subset tables per worker need to be resident.
* **Bit fold.** The optional `fold` service operation multiplies each bit ring by a signed rotation matrix built from the 48 challenge terms. The device sums groups of up to 32 columns. The host combines the partial sums. The historical measurements above used the host fold.
* **Host work.** The Rust trace, Freivalds arithmetic, sumchecks, digit folds and terminal R36 opening remain on CPU. Separate native JAX timings cover inference only. No TPU timing is claimed.

`build.rs` applies `src/protocol.patch` to private copies in Cargo's output directory. It reuses the shared routed circuit and transpose in `../sparkprove-zkml/src`, redirects packing, verification and commitment operations to this application and separates the transcript domain from earlier encodings. Earlier proofs require their original verifier.

## Pretrained layers

[Layer 0, 64 tokens, Tesla T4](results/tesla_t4_layers.json). Times are medians of three warm runs. The Freivalds measurement uses 18 projection rows. The commitment measurement covers 8,192 live rings from the layer.

| Checkpoint | Hidden | Expert width | INT4 weights | Active ms | Gated ms | Projection ms | Sample commit ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 | 2048 | 512 | 808,976,384 | 7.595 | 35.778 | 17.015 | 73.392 |
| Flash-Next | 2560 | 640 | 2,522,808,320 | 13.570 | 92.479 | 53.050 | 68.837 |

These runs range-read one public layer per checkpoint on the GPU host. Each layer includes the router, shared gate/up/down and stacked routed gate/up/down tensors. Quantization maps the largest absolute value per output row to 7. The inputs are seeded random INT8, and the two integer execution modes agreed exactly. The commitment sample uses random key limbs and checks a subset against schoolbook convolution.

The full Qwen checkpoints use different attention, routing and normalization graphs and larger hidden widths than this circuit supports. These timings measure real-weight kernels only. No checkpoint token generation or full checkpoint proof is claimed. The Maverick repository required authorization and returned HTTP 401.

```sh
# Run on the accelerator host
python -B bench/real_layer_bench.py Qwen/Qwen4-35B-A3B 0 "$work/qwen4.json" \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --top-k 8 --tokens 64 --commit-rings 8192
python -B bench/real_layer_bench.py Qwen/Qwen3.8-Flash-Next 0 "$work/flash.json" \
  --revision 812d96e10a0dd82b69d749e68693698cf6c36daa --top-k 10 --tokens 64 --commit-rings 8192
```

## Validation

```sh
cargo test --release --locked -- routed:: protocol::roundtrip protocol::controls \
  protocol::bin1_transpose protocol::identical_proof_with_public_and_audit_schedules \
  metal::public_schedule_only_marks_structural_zeros backend::
python -B tests/test_stage1_kernels.py
python -B tests/test_qwen4.py
python -B tests/test_qwen4_layout.py "$bin"
cargo test --locked qwen4::full_layout
python -B tests/test_untrusted_service.py "$bin" "$work/faults"
python -B tests/test_int_engine.py "$bin" "$work/engine"
python -B tests/test_statement_binding.py "$bin" "$work/statements"
python -B tests/test_real_layer_bench.py "$work/fixture"
```

The packing tests cover every signed byte, both selector values, gate/up/down projections, partial feature blocks and 32, 64 and 128 token lanes. The faulty-service tests perturb one returned value in each of the four operations and require rejection. The shared negative controls include changed router selections and outputs. The mutation tests cover sampled inputs and establish no soundness guarantee.

The older local results in `results/` predate token-local routing and the current transcript. They are historical measurements of a different encoding.
