# SparkProve integer MoE inference

This experimental prover takes a fixed INT4 model, public prompt IDs and a greedy decoding length. A separate CPU verifier reads the previously pinned model digest, expected token sequence and proof from three files. It has no weight file, activation trace, router choices or prover-generated constraint list.

**The single-threaded Wasm verifier misses the 8 ms target.** The locked Node run measured **156.343 ms** for `61-4` and **149.838 ms** for `8-1`. Both original packets passed native and Wasm verification. The proofs were **104,719 bytes (102.26 KiB)** and **104,591 bytes (102.14 KiB)** respectively. See [measurements](#measurements-on-apple-silicon) for the breakdown.

The 14,404-byte `SPINT4-3` model file and offline root layout are unchanged. **Regenerate proofs with this revision.** The fourth fold, final digit encoding, R36 cascade widths and bridge transcript domain changed. Keep the prover and verifier on the same revision.

**Research use only.** While [`security.py`](security.py) evaluates core-SVP lattice estimates for every Module-SIS and Module-LWE parameter row, the full end-to-end interactive-to-Fiat–Shamir reduction and cross-field limb argument still require independent cryptographic review. Use synthetic or non-confidential data when evaluating experimental builds.

## Run on Apple Silicon

Build with Rust, Xcode command-line tools including a C++20 compiler, Accelerate and a Metal 4 device. The build uses the ring code in the repository’s [outer PCS header](../../prover/libspliff/include/spliff/outer_pcs.hpp) and the bundled BLAKE3 C implementation. Start in this directory. Each output directory must be new.

```sh
export PYTHONDONTWRITEBYTECODE=1
export RAYON_NUM_THREADS=10
python3 -B security.py
cargo build --locked --release
cargo test --locked --release
bin=target/release/spark_prove_zkml
"$bin" setup small random target/key
"$bin" prove target/key 9,0,12 3 target/reply
"$bin" verify target/key/model target/reply/request target/reply/proof.bin
"$bin" prove target/key 2,4 2 target/next
"$bin" verify target/key/model target/next/request target/next/proof.bin
```

Keep `key/private` on the prover. It contains the weights, column blinds and root preimage. Distribute `key/model` through a trusted channel **before** taking requests. Build the request on the client or compare every ID with the intended prompt and received reply. Accepting whatever model and request files a prover supplies would let it choose the claim.

The request contains `SPREQ001`, prompt count, prompt IDs, output count, output IDs. Counts and IDs are little-endian u32. The prompt length is 1–128, the output count is 1–16, and the total may be at most 129. The model file holds a version, dimensions, a BLAKE3 digest of both integer tables and the offline root. The proof reader uses dimensions derived from these public inputs. It rejects noncanonical field elements, out-of-range responses, truncation and trailing bytes.

For a supplied model, substitute a file path for `random`. Store two signed two's-complement INT4 entries per byte, low nibble first, row-major, output by input. Use the exact layout in [Model::new](src/moe_transformer.rs).

1. Embedding, vocabulary by model width.
2. For every layer starting at zero, Q, K, V and O. An even layer has a dense gate, up and down triplet. An odd layer has a router, one shared triplet and one triplet for each routed expert in index order.
3. Vocabulary projection, vocabulary by model width.

The `small` fixture has two layers, width 16, two query heads, one KV head, four experts, top two and vocabulary 32. The `matched` shape is described below. Dense hidden width is twice model width and expert width equals model width. Supplied models must use this application's quantization conventions.

## What is checked

* [Inference](src/moe_transformer.rs) runs native prefill as a batch and then processes one new position per additional output. The prover evaluates the same model one token at a time. It records the layer graph once, then stores only new values and the KV cache. The verifier builds one token template for the public length. Tagged KV references pick a source position. For future positions, the operand is zero and the softmax denominator and numerator omit the corresponding exponential. All query heads attend to the causal prefix of their assigned KV head. The next layer reads the actual residual wires. Each generated ID is both an argmax claim and the next input when decoding continues. Every vocabulary entry is compared, with ties going to the lowest ID.
* [The cone](src/positive_cone.rs) allocates each scalar once. Ordinary signed wires add a fixed offset so unsigned bits reconstruct the value. Routed expert inputs (`v = b * x`) instead pack in `[feature_block, token, 32 features, 8 bits]` order as `(v + 128 * b)` and subtract `128 * b` in the linear pullback, so every unselected `(token, expert)` pair (`b = 0`) packs as `0x00` across all eight bit planes without another token polluting its 256-bit ring. Product accumulators use i32 and bounded wire widths. A rounded shift adds half a unit before floor division, proves the remainder and constrains saturation with nonnegative slacks. RMSNorm uses `s = d + sum(x²)` and `a² s <= d 2^20 < (a+1)² s`, followed by a six-bit shift of `a x`. For both SiLU and exp, two length-16 one-hot vectors select an entry of a public table through their bilinear product. Both tables are constants in [`src/tables.rs`](src/tables.rs). [`generate_tables.py`](generate_tables.py) derives them with exact rational bounds and a test re-proves every entry in integer arithmetic, so they do not depend on any floating-point library. Softmax uses `floor(127 exp_i / sum(exp))` and proves both remainder bounds. Routing selects the highest remaining score per token at each rank, with deterministic ties and no repeats.
* [Weight projections](src/freivalds_zk.rs) use 18 signed-byte Freivalds rows per matrix product after the activation commitment. The weight column for output row `o` contains the row's bit planes across matrices, with additional blocks for wide outputs. For private routing, the graph includes each possible expert with input multiplied by its selection bit. Native execution runs the selected sub-batches. The verifier applies the transpose of the projected weight map to the original committed bits. It derives separate gate and token coefficients after commitment. The token coefficients are shared across the template. Its adjoint has three token factors for linear terms and the two product endpoints. Attention, embeddings and the output suffix use explicit position weights. Thus the opening authenticates the required evaluation of `R W` against the hidden row commitments. The compact public root itself cannot be multiplied by `R`. There is no separately trusted projection or GEMM summary.
* [Commitments](src/ntt.rs) share a rank-seven Ajtai matrix per column layout over `F_p[X]/(X^256+1)`, with twenty independent short discrete-Gaussian blinding rings (`σ = 8`, `13` Module-LWE secret rings beyond rank `7`, giving `187.9` PQ bits). Each root uses a shared 256-ring block matrix with independent ring multipliers per output and block to bind block order. The native verifier streams key stripes into `u128` accumulators. The Wasm verifier prepares the public matrices once and uses SIMD128 widening products. The common prime is `p = 2^61 - 49663`. [Quadratic sumcheck](src/sumcheck.rs) uses `F_p[u]/(u³-5)`.
* [The protocol](src/protocol.rs) derives Bin1 from the blinded activation root, then commits to projections, Gram data and masks. One random-weight bitness check covers model and activation bits. A second masked sumcheck combines the bilinear inference constraints and Gram contraction. The same linear opening checks the column sums against the Gram diagonal, Bin1, endpoints, all linear residuals and the Libra mask evaluations. The private masks include zero-sum univariate quadratics and dummy rows for the two endpoint values.

### Zero skipping and timing

With no flag, the prover can skip work according to the actual packed weights and activations. Use this mode only when revealing sparsity through timing and memory-access patterns is acceptable. Benchmarks additionally print skip counts. The ordinary `setup` and `prove` commands do not print them.

Put `--constant-time-zk` before `setup`, `prove` or a benchmark command to restrict zero skipping to public structure. For example, use the flag in both prover phases.

```sh
"$bin" --constant-time-zk setup small random target/public-schedule-key
"$bin" --constant-time-zk prove target/public-schedule-key 9,0,12 3 target/public-schedule-reply
"$bin" verify target/public-schedule-key/model target/public-schedule-reply/request target/public-schedule-reply/proof.bin
```

The public mask marks unused matrix rows, column padding, padded token rings in routed banks, provably unused high saturation-slack planes and full words of future softmax probabilities and remainders. A word that includes a live lane remains eligible for processing, including when other lanes hold padding. Blinds are separate from these bits. Rust uses fixed-length bit accumulation in place of set-bit scans on this path.

**The flag controls zero skipping only.** Routing, table lookups, histogram addresses, sampling and other parts of inference and proving can still vary with data. The request itself contains the prompt. This implementation provides neither end-to-end constant-time execution nor a private-prompt protocol.

### Block projections and the public circuit

[Bin1](src/protocol.rs) draws one 256 × 4,096 key after absorbing the activation root. The two bit planes take 256 KiB, down from 16 MiB for a 262,144-bit column. The CPU and [Metal](csrc/cone.metal) provers reuse this key across 64 blocks per column. They commit to 256 signed projections **per block**. Each sum fits in one signed radix-65,536 digit. Only then does the transcript supply weights for the block, column and projection indices. The verifier takes the inner product of the block weights with the block equality polynomial and evaluates the shared key once.

This layout trades verifier work for a larger prover witness. The `61-4` instance has 1,792 columns including weights and padding, so it has 114,688 blocks and 29,360,128 projected digits. The prover keeps the three coefficient vectors factored until the opening needs their entries. A bound assuming at most 32,768 blocks does not describe this instance.

The verifier uses one token template. [The adjoint](src/freivalds_zk.rs) groups aligned attention rows by head, combines lookup selector equations and saturation pairs, and shares work across repeated matrix spans. It uses suffix sums for causal KV references and keeps the prompt, generated IDs and argmax constraints explicit. The `61-4` request has 64 evaluated positions because the last output is never fed back. Gate and token weights still depend on the packet transcript.

### How the opening fits on the wire

1. [The 61-bit opening](src/outer.rs) starts with the bit columns and two balanced radix-65,536 splits. If the third carry exceeds 200,000 digits, one further split runs. Each step binds the columns and masks before the linear reduction and the evaluations before the sparse ring challenges. The Gram diagonal has a separate random linear check.
2. [The bridge](src/terminal.rs) replaces seven online 61-bit root images (nine with four folds) with rank-six commitments of 1,728 bytes each over `R₃₆ = (ℤ/qℤ)[X]/(X⁶⁴+1)`, where `q = 2³⁶ − 303`. The pinned offline root remains public. A rank-seven commitment of 2,016 bytes binds the final folded digits. Each preimage includes 23 uniform base-85 blinding rings. Each 2,048-ring block has a distinct key stream. Native builds use batched Accelerate SGEMM by default. Set `SPARK_R36_AMX=0` for integer slot products.
3. [The cross-field check](csrc/cap.cpp) expands the root coordinates in ten balanced base-85 digits and each final root-preimage digit in three. It encodes each signed coefficient of the final folded column in five base-85 digits. For each component of the cubic field equation the prover encodes a quotient and ten internal carries. The first ring commitment of the cascade binds these and the lift masks. Eleven radix-64 limb equations per component express the integer equality with zero outside carries. Five random projections check the limbs, sending seven masked extension coordinates each while the verifier derives the constant coordinate from the public equation.
4. The `R_36` cascade works with eight slots per ring over the degree-eight extension of the 36-bit field. Its four inner folds use `cols = {32, 12, 8, 6}`, `ranks = {5, 5, 5, 5}` and `planes = {3, 2, 2, 2}`, applying a three-plane balanced base-149 norm reset on hop 0 (`m = 32`) while packing centered commitment and evaluation images into five base-149 planes. Every fold challenge `c` satisfies `‖c‖₁ = 50` and `|c(ζ)|² ≤ 289` (`‖c‖_op ≤ 17`, leaving `> 2^{128}` accepted challenges per column), and each row of `m` challenges satisfies `∑_j |c_j(ζ)|² ≤ row_op(m)`.
5. Three `LeafRank = 27` terminal columns (`m_leaf = 3`) each include mask planes and `51` base-85 blinding rings (`27 + 24`, providing `24` uniform base-85 MLWE secret rings = `141.4` PQ bits, and `137.8` PQ bits for the matched layout under relaxed-opening MSIS binding). The terminal discrete-Gaussian width is derived from the public worst-case `‖shift‖²` via mixed radix-three / radix-two CDT convolution (matched layout with `threes = 10, twos = 1`, `σ ≈ 2^{19.93}`) with `α = 3.5` (`Wide = 7/2`, `M ≈ 32.12`). Only this terminal opening retries. No layer has a rejection loop. The verifier checks the evaluation claim, `14σ` `L_∞` and `L_2` bounds, shortest canonical Golomb–Rice encoding and exact end of file.

### Fold sizes and parameter checks

A digit fold with height `h` and `k` columns produces `2h + 10,240k + 21,504` radix-65,536 digits on the matched shapes. [BLIND](src/ntt.rs) is already `(7 + 13) × 256 = 5,120` coefficients. Two blinded roots and two digits per folded blind contribute `5,120 + 5,120 + 2 × 5,120 = 20,480` digits. Mask padding contributes another 1,024. The commitment and evaluation images cost 10,240 digits **per column**. Setting the last height to 2,048 for the `61-4` carry would require 219 columns and increase that term alone to 2,242,560 digits.

| Packet | Bit fold | Digit fold 2 | Fold 3 | Fold 4 |
|---|---:|---:|---:|---:|
| `61-4` | 48,276,480 | 2,022,400 | 447,488 | 224,256 |
| `8-1` | 29,533,184 | 1,653,760 | 416,768 | 224,256 |

Both final folds use `h = 65,536` and `k = 7`. The last 70,656 pairs of carry digits represent folded coefficients `lo + 65,536 × hi`. Their weights are `w` and `65,536 × w`. [The bridge](src/terminal.rs) opens each pair as a single coefficient with weight `w`. Five balanced base-85 digits cover the entire signed range. This saves 70,656 digits, or 1,104 rings, over encoding the two halves separately.

The four-fold layout saves 4,344 bytes of outer messages on `61-4` compared with five folds. The tradeoff is a larger bridge, **12,166 rings** compared with 10,804 previously. Nine deferred roots contribute 303 rings each, the final digit root contributes 9,431 rings and the lift takes eight rings. The deferred roots alone exceed 1,500 rings. The R36 cascade reduces the count to 2,177, 792, 506 and 418 before the three 206-ring terminal columns.

[`security.py`](security.py) checks the matched layout by default. With `--profile FILE` it checks the number of deferred roots, the compact digit count and every recorded cascade shape. Both matched profiles and the default run passed the 135-bit threshold on every Module-SIS and Module-LWE row. The lowest reported estimates were **137.8 PQ bits and 156.5 classical bits** for terminal binding. The final digit root hiding estimate was 138.8 PQ bits. These are parameter estimates only.

## Measurements on Apple Silicon

The matched synthetic model uses seed `[42; 32]`, eight alternating dense and MoE layers, width 512, four query heads, two KV heads and vocabulary 512. Each MoE layer uses a shared expert and top-one routing over four other experts. The dense hidden width is 1,024 and the expert width is 512.

### Reproduce the run

Start with a fresh output directory. The native benchmark holds the repository lock and launches a separate verifier for each request. The final command currently exits 1 on the latency threshold. The prebuilt packets can also be verified in Node on a host without Metal.

```sh
export PYTHONDONTWRITEBYTECODE=1 RAYON_NUM_THREADS=10 VECLIB_MAXIMUM_THREADS=1
cargo build --locked --release
bin=target/release/spark_prove_zkml
dir=target/accepted-proof
"$bin" accepted-proof "$dir"
for name in 61-4 8-1; do
  CONE_PROFILE=1 "$bin" verify "$dir/model" "$dir/$name.req" "$dir/$name.bin" 2>"target/profile-$name.err"
  python3 -B security.py --profile "target/profile-$name.err"
done
rustup target add wasm32-unknown-unknown
./build_wasm.sh
python3 -B ../../scripts/locked.py node bench_wasm.mjs "$dir"
```

The `bench` command also produces `8-4` and `64-1`. The `moe-scaling` command runs `61-4` with 4, 8 and 16 routed experts. Use separate directories for those runs.

### Native results

The shared Apple M2 Max used 10 Rayon threads and one Accelerate thread. The offline commitment took 167.108 ms. Inference is a median. Proving and standalone verification are single wall-time measurements during packet generation. The verification column excludes process launch.

| Packet | Greedy output IDs | Native inference (ms) | Prove (ms) | Standalone CPU verify (ms) | Proof bytes |
|---|---|---:|---:|---:|---:|
| `61-4` | 364, 397, 25, 416 | 44.659 | 3,229.422 | 91.695 | 104,719 |
| `8-1` | 356 | 8.730 | 1,959.984 | 99.427 | 104,591 |

The prover skipped 605,497 of 1,310,720 activation rings on `61-4` and 229,324 of 589,824 on `8-1`. Both skipped 75% of routed input rings. Terminal randomness changes the encoded response length between runs.

### Single-threaded WebAssembly verifier

[The benchmark](bench_wasm.mjs) checks both original proofs and ten mutations per case. It changes roots, sumchecks, the last digit fold, the start and middle of the cascade, the response, a prompt token and an output token. It also tests truncation and trailing data. It then runs five warmups and 21 timed calls per packet. Each timed call verifies the entire packet again. File I/O, upload, compilation, instantiation and model preparation are outside the timer. The process fails a correctness check immediately and exits 1 if either **wall median** is at least 8.0 ms. Node versions with `process.threadCpuUsage` also report the thread CPU median.

The 591,213-byte release module uses SIMD128, unshared memory and no imports. The benchmark used one Node.js v26.13.0 thread (V8 14.6.202.34-node.40, arm64) with no workers. Preparation took 451.371 ms. Linear memory after model preparation grew from 243.56 MiB to 280.31 MiB.

Both proofs passed and all ten mutations per proof were rejected. **The locked run exited 1** because both medians exceeded the time limit. The previously published wall medians were 209.139 and 206.401 ms. A rerun of the unmodified baseline on this shared machine measured 245.556 and 227.600 ms.

| Packet | Proof bytes | Thread CPU median (ms) | Wall median (ms) | Wall minimum (ms) |
|---|---:|---:|---:|---:|
| `61-4` | 104,719 | 156.352 | 156.343 | 154.501 |
| `8-1` | 104,591 | 149.844 | 149.838 | 148.261 |

#### Stage diagnostics

```sh
CARGO_TARGET_DIR=target/profile ./build_wasm.sh --features profile
node bench_wasm.mjs --profile target/accepted-proof target/profile/wasm32-unknown-unknown/release/spark_verifier.wasm
```

This separate build imports a timing callback and reports the second verification per packet. These are single thread CPU samples in milliseconds, with totals summed from rounded stage values. The first R36 sumcheck and matrix work are grouped because their order changed.

| Stage | `61-4` before | `61-4` now | `8-1` before | `8-1` now |
|---|---:|---:|---:|---:|
| Commitments through Gram, including Bin1 | 15.123 | 14.471 | 14.492 | 13.535 |
| Spans, GEMM, gates and remaining circuit | 39.328 | 38.442 | 35.923 | 34.451 |
| Bit-column fold | 1.396 | 1.384 | 0.937 | 0.872 |
| All digit folds | 49.347 | 28.434 | 44.886 | 25.065 |
| Bridge | 14.918 | 14.334 | 14.693 | 14.331 |
| R36 matrices and first sumcheck | 32.348 | 10.029 | 32.468 | 9.741 |
| Cross-field lift | 37.261 | 42.976 | 37.211 | 43.137 |
| Four R36 folds | 13.601 | 12.262 | 20.389 | 12.498 |
| Terminal response | 5.150 | 1.286 | 5.461 | 1.511 |
| **Total** | **208.472** | **163.618** | **206.460** | **155.141** |

The largest remaining cost is [the lift](src/wasm/cap.rs). It checks all five projections of 33 limb equations across the larger bridge. The public coefficients and sumcheck weights depend on the transcript. The small signed witness digits are private, so their magnitude bound does not apply to the verifier's dot products.

The baseline already cached static keys and split scalar multiplications at 31 and 18 bits. [The new 61-bit layout](src/wasm/simd.rs) pairs adjacent coordinates and streams contiguous stripes with SIMD128 widening products. [The reduction](src/wasm/limbs.rs) handles up to 512 rows with `u64` partial sums. The final adjoint reads the same layout. For the bridge and terminal response, [prepared R36 matrices](src/wasm/poly.rs) store degree-seven polynomials evaluated at 15 points. A product has degree at most 14. The verifier sums products across rings at each point before interpolating and reducing modulo `X⁸ − ω`.

#### Model preparation and ABI

[Model preparation](src/wasm.rs) caches the 61-bit keys and root mixers for the two benchmark lengths and expands the R36 public tables for the deferred roots, cascade and leaf. [The software AES rounds](src/wasm/stream.rs) follow the ARM key XOR, SubBytes, ShiftRows and MixColumns order, including the final round without MixColumns and the stream change every 2,048 rings. Packet verification uses no AES. Run `cargo test --locked -p spark_verifier --test stream` to check 115,200 bytes of public polynomials against the digest of the ARM64 `StreamMatrix36::expand_poly` output, including rings 2,047 through 2,049.

Each instance supports one active pinned `matched` or `small` model. Copy inputs into buffers returned by `wasm_alloc(len)` and release them with `wasm_free(ptr)`. Refresh JS views after calls that may grow memory. Pass the trusted model to `wasm_prepare_verifier(ptr, len)` and check for a nonzero handle. Preparing another model invalidates the old handle. Call `wasm_verify_packet(handle, req_ptr, req_len, proof_ptr, proof_len)` and accept only 0. Release the model with `wasm_drop_verifier(handle)`.

The one-token graph includes attention wiring for `n = prompt_count + output_count - 1`. Preparation keeps templates for 8 and 64 positions. Other lengths build their template and any additional public tables on first use. Call `wasm_prepare_length(handle, n)` ahead of time to move that work out of a packet call. It returns 0 on success. The instance retains the most recent additional template.

The verifier retains public tables and graph templates across calls. It derives fresh transcript challenges for every packet and never caches a proof or decision.

### Wire accounting

The `CONE_PROFILE=1` offsets for the accepted `61-4` proof give the following sizes.

| Section | Bytes | End offset |
|---|---:|---:|
| Circuit commitments and sumchecks | 6,216 | 6,216 |
| Bit-column fold | 3,144 | 9,360 |
| Digit fold 2 | 4,728 | 14,088 |
| Digit fold 3 | 4,488 | 18,576 |
| Digit fold 4 | 4,392 | 22,968 |
| Final digit commitment | 2,016 | 24,984 |
| Masked lifts and four R36 folds | 18,160 | 43,144 |
| Three terminal commitments and sumcheck | 24,336 | 67,480 |
| Three combined slot evaluations | 864 | 68,344 |
| Challenge digest | 32 | 68,376 |
| Canonical Golomb–Rice Gaussian response | 36,343 | **104,719** |

### Validation

```sh
python3 -B security.py
cargo test --locked --release
cargo test --locked --release -p spark_verifier --tests
cargo build --locked --release --manifest-path ../sglang-tpu-prove/Cargo.toml --target-dir "$PWD/target/downstream-validation"
for name in 61-4 8-1; do
  python3 -B ../../scripts/test_proof_tampering.py --samples 20 --multi 4 --tamper-public \
    --public "target/accepted-proof/$name.req" --proof "target/accepted-proof/$name.bin" -- \
    target/release/spark_prove_zkml verify target/accepted-proof/model '{public}' '{proof}'
done
```

All 34 native release tests and three verifier tests passed. The verifier tests compare the split reductions with full-width arithmetic, the evaluated matrices with direct polynomial multiplication and the AES stream with native samples. The native tests cover block order, the Gram contraction against a dense reference, grouped rounding against individual equations, disjoint attention rows, CPU and Metal agreement, the public zero-skipping schedule and malformed proofs. The standalone verifier accepted each original and rejected all 37 test mutations per packet. The downstream `sglang-tpu-prove` release build also passed. The repository hygiene audit reported zero violations on a clean source snapshot including the new files. Run `python3 -B scripts/hygiene_audit.py` from a clean checkout before building. The audit flags generated build directories, including ignored ones.
