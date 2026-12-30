# W4A8 MoE inference and proofs with JAX

The Rust prover executes an integer transformer and proves its greedy output IDs. A separate CPU process verifies the model digest, request and proof. It needs no weights, routing decisions, activation trace, accelerator or kernel service. The JAX engine runs the same integer arithmetic in active-only and selection-gated modes.

**Research software.** The [shared protocol](../sparkprove-zkml/README.md) has no end-to-end soundness or zero-knowledge proof here. These experiments establish no post-quantum security level.

## Qwen4-35B-A3B full text checkpoint

**There is no standalone inference proof for the 40-layer checkpoint.** The [public files](results/qwen4_35b_packet/) include a 14,404-byte model commitment and a 272-byte request. The [measurements](results/qwen4_35b_full.json) distinguish the shared-block setup from earlier whole-column experiments. The two-layer proof below uses a separately identified integer circuit. Neither verifier accepts it for the pretrained checkpoint.

### Shared-block commitments

`Q4TEXT02` uses one rank-seven matrix for every 65,536-bit data block. Each 2 MiB logical column contains 256 such blocks. The 14,282 weight columns yield 3,656,192 images. The current 471 online columns yield another 120,576. Each image has 256 data rings and 20 private blinding rings in its preimage. The two streams have separate final-column padding and distinct outer root labels.

[Setup](src/qwen4/blocks.rs) derives each block's Gaussian blinders from a fresh private opening seed and the block index. It sends balanced digits of the images in order to a buffered outer commitment with counter-indexed multipliers. The last blinding vector belongs to the root. [Folding](src/qwen4/folding.rs) replays the private seeds and both roots, draws a separate signed weight-48 challenge for every block, and checks the folded image by recommitting 65,536 data coefficients plus the 5,120 folded blinders. The old `Q4TEXT01` files have different inner keys. Changing the header cannot convert an opening.

The [public layout](src/qwen4/descriptor.rs) tracks byte offsets in 64 bits, including on Wasm. The [projection transpose](src/qwen4/adjoint.rs) contracts weights, input bytes, selected ranks and INT32 products for 21,125 matrices. The [choice transpose](src/qwen4/choice_adjoint.rs) reuses one top-eight router template and derives greedy tie breaks from the 16 public winners. Its score conversion assumes finite values and canonical zero. The native and Wasm component checks use the same fixed test points. These calculations do not authenticate an execution.

The 40-layer circuit still needs constraints for embeddings, row scaling, rounding, normalization, recurrent updates, attention, PLE, stream mixing and the nonlinear MoE operations. The trace records selected projections and layer outputs but omits intermediate states needed to check these transitions. A full opening also requires streaming the digit commitments and evaluation vectors. At 3,776,768 blocks, just the four digits per image coefficient and twelve digits per evaluation coefficient occupy 38,674,104,320 entries before masks and padding. The dense implementation stores each as an eight-byte integer.

### Router and public greedy choices

The two-layer circuit adds the selected experts, so it needs only a membership mask. For each expert let `d = E × score − id − cut`. The equation `d = b × (2m + 1) − m − 1` with a bit `b` and an unsigned margin `m` puts selected keys at or above the cutoff and all others strictly below it. Exactly eight bits must be set. A lower expert ID wins a score tie.

The [full trace](src/qwen4/choice_template.rs) also indexes gate/up and down projections by rank. Each rank uses two 16-bit one-hot vectors, one for each nibble of the ID. The first eight power sums modulo 257 match the IDs to the mask by Newton’s identities. The value checks use the corresponding degree-zero through degree-seven moments. Their coefficient matrix is invertible modulo 257 for distinct IDs and hence over the rationals. All residuals fit within the circuit field as signed integers. Strict adjacent gaps fix the order. A third 19-round projection sumcheck connects the two factors to the selected input. The router product table now takes 22 rounds, down from 25.

Greedy comparisons already used the public winner at `4d7b4ce`. The full trace now stores just one 32-bit margin per competing ID. It reads the original score words directly, subtracting one from the difference for every earlier ID. The 22-round sign-times-magnitude reduction for finite, canonical FP32 scores remains separate from the comparisons. Rebuild private choice files and regenerate fixture proofs after changing versions.

| Scope | Gates before → after | Router or circuit products before → after | Witness bits before → after |
|---|---:|---:|---:|
| Fixture router, one row of 16 | 55 → 17 | 160 → 16 | 826 → 373 |
| Entire two-layer fixture, including weight padding | 14,849 → 9,969 | 37,376 → 18,944 | 261,640 → 201,592 |
| Ordered router, one row of 256 | 791 → 416 | 5,120 → 792 | 27,480 → 21,064 |
| 16 public greedy rows of 248,320 | 3,973,104 → 3,973,104 | 0 → 0 | 254,279,168 → 127,139,328 |
| All 2,560 routers and 16 greedy rows | 5,998,064 → 5,038,064 | 13,107,200 → 2,027,520 | 324,627,968 → 181,063,168 |

The full-size counts come from the choice templates and a synthetic replay. They exclude separate projection and score-conversion sumchecks. Rank indicators alone fell from 2,048 to 256 per row. Including the membership mask gives 2,304 → 512 selector bits. The ordered router uses 6.46× fewer products. The entire choice file shrank from 40,578,496 to 22,632,896 bytes, a 1.79× reduction. With 963,301,753 projection bytes the new joint layout covers 247,514,267,648 padded bits. The archived GPU runs below used the previous layout.

### Two-layer standalone proof

[The fixture](tests/qwen4_packet.py) generates signed INT8 weights and packed INT4 expert matrices with a seeded generator. It computes the 48 prompt and 16 generated IDs independently. [Its circuit](src/qwen4/circuit.rs) uses two channels, one half-step recurrent update, one causal prefix mean, top-eight routing over 16 experts, and greedy selection over 16 tokens. The public layout digest and shape separate the fixture from the checkpoint. The [proof](src/qwen4/proof.rs) includes masked bitness, quadratic and linear reductions, digit folds and the Gaussian terminal opening. Native and SIMD128 Wasm verification take only the model, request and proof. The test checks malformed inputs, changed public files, proof mutations and a changed private opening.

The [packet test](tests/qwen4_packet.py) generated a fresh proof, checked it natively and exercised 25 Wasm rejection probes with zero false accepts. It also checked changed public files, a false output, a changed weight and a fixture proof presented for the full checkpoint. The native and Wasm projection and choice component digests agreed.

| Two-layer fixture | Proof bytes | Preparation (ms) | Median Wasm wall time (ms) |
|---|---:|---:|---:|
| `4d7b4ce` rerun | 98,038 | 258.488 | 54.044 |
| Revised | 97,984 | 249.811 | 42.420 |

The two Node v26.13.0 arm64 runs used one thread, ten warmups and 31 timed calls under the repository benchmark lock. The timed region includes the input copy and verification. The baseline used the previous SIMD128 build command. The revised build also disables automatic loop and SLP vectorization to retain explicit SIMD128 operations. The figures include both code and compiler-flag changes. The earlier published repeat measured 87.82 ms and load varied considerably between runs. This rerun finished under 45 ms and missed both 40 ms and the original 15 ms target. These timings cover only the two-layer fixture.

### English generation

The [pinned text model](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) used `tokenizer-compat/tokenizer.json` without special tokens. The 48-token prompt was

> The topic is the water cycle. Please finish the last sentence of this short science lesson in plain English. Every day, sunlight warms the oceans and turns some of the water into vapor. As this warm air rises, it cools.

The 16 greedy tokens decode to the following string, including its leading space. The generation limit cuts the next sentence after its first word.

```text
 The water vapor then turns back into tiny liquid droplets, forming clouds. When
```

```text
prompt_ids = [760, 8282, 369, 279, 2919, 10458, 13, 5044, 6052, 279, 1483, 11316, 314, 411, 2716, 7785, 17225, 303, 13983, 6163, 13, 6983, 1834, 11, 37728, 3980, 977, 279, 51393, 321, 10263, 1010, 314, 279, 2919, 1083, 36405, 13, 1577, 411, 7948, 3594, 35937, 11, 424, 1027, 2971, 13]
generated_ids = [561, 2919, 36405, 1179, 10263, 1142, 1083, 13280, 14058, 6756, 86412, 11, 28115, 28552, 13, 3095]
```

All 64 positions passed through all 40 layers, including the last output as input. All 16 prefix choices agreed with the 248,320-way argmax at positions 47 through 62 of the full sequence. The first run used the original prompt truncated inside “droplets”. The second prompt ends at a sentence boundary and supplies the saved request.

### Shared-block Tesla T4 run (previous choice layout)

| Stage | Elapsed |
|---|---:|
| Prepare 33 text shards | 270.581 s |
| Commit the weights | 1,236.624 s |
| Generate 16 tokens | 66.133 s |
| Warm forward over 64 positions | 4,198.003 ms |
| Commit projections and choices | 74.622 s |
| Replay the gated graph after both commitments | 24.547 s |
| Matrix and selection sumchecks | 100.386 s |
| Router and score sumchecks | 3.484 s |
| Joint private bitness, replay and shared-block fold | 1,412.026 s |
| Bitness portion of the joint check | 282.672 s |

Weight setup overlapped inference, trace commitment and a build. The private reductions also ran concurrently. Times cannot be added to estimate end-to-end latency. The replay derived signed projection rows from the two commitments and the request. It matched the active trace digest, packed choices and the requested winners. It checked 21,125 matrices and confirmed zero inputs and products for unselected experts. Only public files and measurements left the GPU host.

In this run the [matrix diagnostic](src/qwen4/products.rs) read the quantized tensors and recorded INT8 inputs and INT32 products. It keeps only the actual input width of each matrix for the first 13 variables. The 31-round sumcheck contracts over input, expert and projection group. Another 19 rounds check the selected inputs over token, rank and group. The [choice diagnostic](src/qwen4/choice_reduction.rs) rebuilt the choice records, checked the public winners and ran 25 rounds for the router products and 22 for the signs and magnitudes of the scores. Both diagnostics replay the sumcheck messages and check the final equations using private values. They have separate transcripts. Neither yields an opening of the endpoints.

The joint check covered 247,648,485,376 padded bits in 38 rounds. Its eight passes used a final pair table of 181,383,216 bytes. The private replay reproduced both endpoint evaluations, all packed choices and both ordered roots. Recommitting the 256 folded data rings and 20 blinding rings matched the weighted sum of all 3,778,816 images. These checks required the weights, the trace and both private seeds.

### Earlier Tesla T4 measurements with Q4TEXT01

| Stage | Elapsed | What the timer covers |
|---|---:|---|
| Checkpoint preparation | 294.534 s | Six shard workers and 24 parallel range workers, CUDA quantization and file writes |
| Repeat preparation | 279.051 s | Twelve shard workers and 56 range workers, the current defaults |
| Offline commitment | 152.281 s | Packed CUDA bit commitments and JAX INT8 outer root, excluding final serialization |
| Greedy decode | 58.350 s | Sixteen prefix recomputations |
| Warm 64-position forward | 3,652.540 ms | One active-only call, including streamed experts |
| Gated forward with checks | 16,773.689 ms | All 256 experts, projection checks and audit counters |
| Private opening replay | 139.350 s | Recompute the columns on CUDA and the outer root on CPU |

Each preparation read 111,036,131,864 text bytes from 33 shards. Both exceeded the three-minute target. The second run peaked at 5,542,752,256 bytes of process RSS. Its tokenizer and all 1,956 layout files matched the first run byte for byte. The [index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json), configuration, tokenizer and [reference source](https://github.com/huggingface/transformers/blob/312d00aad03056da5ae56c1302b5db594b92e711/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) have pinned digests. All 1,102 tensor names and file sizes matched the layout. The routed matrices and n-gram tables use signed INT4. Other quantized weights use INT8. Row scales, convolution, norms, nonlinearities, attention and recurrent state use FP32. The T4 path keeps the n-gram tables on the host and transfers uncached routed matrices as needed. It uses CUDA INT8 products with INT32 sums. Peak process RSS was 2,588,729,344 bytes during the original preparation and 10,983,829,504 bytes during inference. Peak allocated tensor memory on CUDA was 11,081,863,680 bytes.

The active and gated runs agreed bit for bit on router probabilities and IDs, selected inputs and products, layer stream states and every logit. All unselected inputs and products were zero. Each active token selects eight distinct experts. Counts are over the 64 real positions.

| Quantity | Skipped | Total | Skipped fraction |
|---|---:|---:|---:|
| Expert blocks | 634,880 | 655,360 | 96.875% |
| Routed input rings grouped by expert | 91,422,720 | 94,371,840 | 96.875% |
| Routed input rings with separate ranks | 752,025,600 | 754,974,720 | 99.609375% |
| Grouped routed and dense INT8 projection inputs | 91,424,799 | 98,742,784 | 92.58884072% |

Gate and up count separately. Dense rings use four bit planes across 64 token lanes. The last row includes 2,079 zero rings among 4,370,944 dense rings. A total skip fraction for the proof trace would require the remaining nonlinear and auxiliary planes.

### What was checked

* `qwen4-commit` streamed the full 29,950,207,672-byte private layout through 14,282 blinded bit columns and an outer root. `qwen4-check-opening` compared every recomputed column to its saved private opening and reproduced the root with the host kernel. This check requires the weights and private blinders.
* The gated run checked 21,125 matrices with 18 signed INT8 projection rows each. `qwen4-check-choices` evaluated 5,998,064 positive-cone equations on the 2,560 router rows and 16 greedy rows. It uses ordered keys for finite FP32 scores, strict rank ordering, one-hot selections, nonnegative margins and lower-ID tie breaking. These checks use local values and have no public transcript tying the scores or products to the root.
* The public CPU and Wasm components check the model header, canonical residues and request encoding. They also implement the base-field contraction for a 64 KiB repeated Bin1 matrix. The Node component test compares it with a direct BigInt implementation. Its timer measures **one contraction only**.

### Earlier streamed private reductions with Q4TEXT01

A second whole-column setup used the same 33 shards and a [fresh randomized model root](results/qwen4_35b_packet/qwen4_35b_rerun.model). The original root's private opening is absent from the public packet. The follow-up run used the new root for the activation checks and the joint fold. The weight-only diagnostic overlapped setup, inference and part of the standalone fold. The joint reduction ran separately.

* The active forward pass records INT8 inputs, activation scales and INT32 products. It also records router probabilities and selected IDs, four-stream layer outputs and the final 16 score rows. Routed rows use token and rank order. Only the selected rows are stored, with byte offset 128. The gated pass checks that every omitted input and product is zero.
* The Rust choice checker packs the range-constrained witnesses in cell order. The 963,301,753 projection-trace bytes and 40,578,496 choice bytes fill 479 blinded columns. After the trace commitment, SHAKE256 generates signed projection rows from the model, request and trace root, separated by matrix name and row group. The gated execution recomputes the trace digest. The two executions agreed and the checks covered all 21,125 matrices.
* The [streamed bitness sumcheck](src/qwen4/bitness.rs) uses a weighted histogram over 16-bit words for the first four rounds. Six further scans each contract two variables with a four-by-four table of cross products. The eighth scan builds one pair of cubic-field values per 65,536 bits. Fiat–Shamir challenges depend on preceding messages. The off-diagonal products, additive masks and two extra rows matter even though binary inputs satisfy the initial zero claim. On a two-layer packed fixture, the transcript bytes and endpoints agree with the dense implementation.
* The weight-only diagnostic used the original public files as transcript inputs. It completed 38 rounds in 362.310 s. The main pair table occupied 175,497,264 bytes including the guard row. The previous dense layout would have required 718,804,984,128 bytes before padding. Table size excludes the process, CUDA service, input buffers, equality factors and scratch space. The diagnostic by itself does not check an opening of the original root.
* The [column fold](src/qwen4/folding.rs) uses weight-48 signed negacyclic challenges. CUDA accumulates the NTT images across batches, while Rust folds the private blinders and reconstructs both outer roots from their balanced digits. The standalone fold took 78.405 s. Recommitting the folded data and blinders matched the challenge-weighted sum of all 14,761 column images.

The joint run combined the two separately padded streams in one transcript. It checked 247,648,485,376 bits in 38 rounds, then replayed both endpoint evaluations while folding the same bytes. Both endpoints and both roots matched. The sumcheck took 269.873 s and used a 181,383,216-byte pair table. The joint check took 372.793 s including the fold. Sampling the reduction process tree every 50 ms gave a peak combined RSS of 2,206,068,736 bytes. The separate inference process peaked at 11,406,848,000 bytes. No public proof was generated or verified. These private checks rely on the local execution and kernel service.

Those earlier runs used 65,536 distinct data rings per column. Only the outer key used 256-ring blocks. Their fold measurements apply to that historical layout.

### Reproduce the available checks

Run the following from this directory. Keep the build directory outside the checkout.

```sh
export CARGO_TARGET_DIR="$(mktemp -d)"
cargo test --release --locked
export RUSTFLAGS="-C target-feature=+simd128 -C no-vectorize-slp -C no-vectorize-loops -C opt-level=3"
cargo build --release --frozen --lib --target wasm32-unknown-unknown
unset RUSTFLAGS
cargo build --release
python3 -B tests/qwen4_packet.py --packet "$CARGO_TARGET_DIR/fixture"
node bench_qwen4_wasm.mjs "$CARGO_TARGET_DIR/fixture"
node bench_qwen4_wasm.mjs results/qwen4_35b_packet --components
```

Set `bin="$CARGO_TARGET_DIR/release/sglang_tpu_prove"`. The metadata check can run without a GPU. The private run requires Linux, CUDA PyTorch, CuPy, Triton, NumPy, Tokenizers and GPU JAX. Keep the private directory on the accelerator host.

```sh
python -B bench/qwen4_run.py --bin "$bin" --metadata-only
python -B bench/qwen4_run.py --bin "$bin" --private-run-dir "$work/qwen4" --packed --reductions
python -B tests/test_packed_commit.py
```

The optional `--reductions` run keeps the private trace, both root openings and the quantized tensors on the accelerator host. It returns a summary with `proof` set to `null`. The private checks require these files and the CUDA kernel service. The public Wasm module computes the separately padded column counts in 64-bit arithmetic and validates the public encodings. Its component test compares the bitness, projection and choice coefficients against the output of `qwen4-components MODEL REQUEST` and checks the repeated Bin1 contraction against direct BigInt arithmetic.

## Synthetic Tesla T4 proof measurements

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

In the historical measurements a routed matrix had one input column per expert **per top-k rank**. Current multi-slot banks with 64 or more experts use the [factored projections](../sparkprove-zkml/src/moe_transformer.rs) described in the shared implementation. The following packing applies to flat banks. Let `b` be that rank's one-hot selector and `x` the signed INT8 input. The logical selection gate constrains `v = b*x`. The committed byte is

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

The full Qwen checkpoints use different attention, routing and normalization graphs and larger hidden widths than this circuit supports. These layer timings measure real-weight kernels only. The [40-layer run](#qwen4-35b-a3b-full-text-checkpoint) reports token generation separately. The Maverick repository required authorization and returned HTTP 401.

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
