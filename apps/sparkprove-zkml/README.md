# SparkProve integer MoE inference

This experimental prover takes a fixed INT4 model, public prompt IDs and a greedy decoding length. A separate CPU verifier reads the previously pinned model digest, expected token sequence and proof from three files. It has no weight file, activation trace, router choices or prover-generated constraint list.

**Two level-15, 61/4 accepted proofs measured 133,932 and 133,962 bytes.** The default prover skipped 568,681 of 1,310,720 online activation rings (43.387%). The public schedule uses only the circuit layout to decide which words and rings to skip. Both schedules use the same proof format.

Both runs missed the 88 KB proof and 50 ms CPU verification targets. The terminal rank, column count, blind count and worst-case variance rule are unchanged. No 135-bit post-quantum estimate has been established.

The v3 format uses a 14,404-byte `SPINT4-3` model. Existing v3 keys and proofs for the original shapes remain compatible. If upgrading from an earlier format, regenerate and pin the offline commitment. Keep prover and verifier on the same revision of the ring and matrix code.

**Research use only.** The protocol has no end-to-end soundness or honest-verifier zero-knowledge proof. The new cross-field equations, commitment dimensions, masking distributions and rejection parameters need independent review. Measurements and negative controls cannot establish post-quantum Module-SIS binding or MLWE hiding. Use synthetic data.

## Run on Apple Silicon

Build with Rust, Xcode command-line tools including a C++20 compiler, Accelerate and a Metal 4 device. The build uses the ring code in the repository’s [outer PCS header](../../prover/libspliff/include/spliff/outer_pcs.hpp) and the bundled BLAKE3 C implementation. Start in this directory. Each output directory must be new.

```sh
export PYTHONDONTWRITEBYTECODE=1
export RAYON_NUM_THREADS=10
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

The request is unchanged. It contains `SPREQ001`, prompt count, prompt IDs, output count, output IDs. Counts and IDs are little-endian u32. The prompt length is 1–128, the output count is 1–16, and the total may be at most 129. The model file holds a version, dimensions, a BLAKE3 digest of both integer tables and the offline root. The proof reader uses dimensions derived from these public inputs. It rejects noncanonical field elements, out-of-range responses, truncation and trailing bytes.

For a supplied model, substitute a file path for `random`. Store two signed two's-complement INT4 entries per byte, low nibble first, row-major, output by input. Use the exact layout in [Model::new](src/moe_transformer.rs).

1. Embedding, vocabulary by model width.
2. For every layer starting at zero, Q, K, V and O. An even layer has a dense gate, up and down triplet. An odd layer has a router, one shared triplet and one triplet for each routed expert in index order.
3. Vocabulary projection, vocabulary by model width.

The `small` fixture has two layers, width 16, two query heads, one KV head, four experts, top two and vocabulary 32. The `matched` shape is described below. Dense hidden width is twice model width and expert width equals model width. Supplied models must use this application's quantization conventions.

## What is checked

* [Inference](src/moe_transformer.rs) runs native prefill as a batch and then processes one new position per additional output. The prover evaluates the same model one token at a time. It records the layer graph once, then stores only new values and the KV cache. The verifier builds one token template for the public length. Tagged KV references pick a source position. For future positions, the operand is zero and the softmax denominator and numerator omit the corresponding exponential. All query heads attend to the causal prefix of their assigned KV head. The next layer reads the actual residual wires. Each generated ID is both an argmax claim and the next input when decoding continues. Every vocabulary entry is compared, with ties going to the lowest ID.
* [The cone](src/positive_cone.rs) allocates each scalar once. Its unsigned bits reconstruct the value plus a fixed offset. Product accumulators use i32 and bounded wire widths. A rounded shift adds half a unit before floor division, proves the remainder and constrains saturation with nonnegative slacks. RMSNorm uses `s = d + sum(x²)` and `a² s <= d 2^20 < (a+1)² s`, followed by a six-bit shift of `a x`. For both SiLU and exp, two length-16 one-hot vectors select an entry of a public table through their bilinear product. Both tables are constants in [`src/tables.rs`](src/tables.rs). [`generate_tables.py`](generate_tables.py) derives them with exact rational bounds and a test re-proves every entry in integer arithmetic, so they do not depend on any floating-point library. Softmax uses `floor(127 exp_i / sum(exp))` and proves both remainder bounds. Routing selects the highest remaining score per token at each rank, with deterministic ties and no repeats.
* [Weight projections](src/freivalds_zk.rs) use 18 signed-byte Freivalds rows per matrix product after the activation commitment. The weight column for output row `o` contains the row's bit planes across matrices, with additional blocks for wide outputs. For private routing, the graph includes each possible expert with input multiplied by its selection bit. Native execution runs the selected sub-batches. The verifier applies the transpose of the projected weight map to the original committed bits. It derives separate gate and token coefficients after commitment. The token coefficients are shared across the template. Its adjoint has three token factors for linear terms and the two product endpoints. Attention, embeddings and the output suffix use explicit position weights. Thus the opening authenticates the required evaluation of `R W` against the hidden row commitments. The compact public root itself cannot be multiplied by `R`. There is no separately trusted projection or GEMM summary.
* [Commitments](src/ntt.rs) share a rank-seven Ajtai matrix per column layout over `F_p[X]/(X^256+1)`, with sixteen independent short blinding rings. Each root uses a shared 256-ring block matrix. Independent ring multipliers for each output and block bind the block order. The verifier contracts this matrix at the next opening point and handles a partial final block separately. The common prime is `p = 2^61 - 49663`. [Quadratic sumcheck](src/sumcheck.rs) uses `F_p[u]/(u³-5)`. The prime and extension stay the same through the fourth fold.
* [The protocol](src/protocol.rs) derives Bin1 from the blinded activation root, then commits to projections, Gram data and masks. One random-weight bitness check covers model and activation bits. A second masked sumcheck combines the bilinear inference constraints and Gram contraction. The same linear opening checks the column sums against the Gram diagonal, Bin1, endpoints, all linear residuals and the Libra mask evaluations. The private masks include zero-sum univariate quadratics and dummy rows for the two endpoint values.

### Zero skipping and timing

With no flag, the prover can skip work according to the actual packed weights and activations. Use this mode only when revealing sparsity through timing and memory-access patterns is acceptable. Benchmarks additionally print skip counts. The ordinary `setup` and `prove` commands do not print them.

Put `--constant-time-zk` before `setup`, `prove` or a benchmark command to restrict zero skipping to public structure. For example, use the flag in both prover phases.

```sh
"$bin" --constant-time-zk setup small random target/public-schedule-key
"$bin" --constant-time-zk prove target/public-schedule-key 9,0,12 3 target/public-schedule-reply
"$bin" verify target/public-schedule-key/model target/public-schedule-reply/request target/public-schedule-reply/proof.bin
```

The public mask marks unused matrix rows, column padding, provably unused high saturation-slack planes and full words of future softmax probabilities and remainders. A word that includes a live lane remains eligible for processing, including when other lanes hold padding. Blinds are separate from these bits. Rust uses fixed-length bit accumulation in place of set-bit scans on this path.

**The flag controls zero skipping only.** Routing, table lookups, histogram addresses, sampling and other parts of inference and proving can still vary with data. The request itself contains the prompt. This implementation provides neither end-to-end constant-time execution nor a private-prompt protocol.

### How the opening fits on the wire

1. [Four folds](src/outer.rs) start with the bit columns and continue with three balanced radix-65,536 splits. Each step binds its columns and sumcheck masks before the linear reduction, then binds per-column evaluations before the sparse ring challenges. The folded vector carries both commitment and evaluation equations forward. **V6** uses an independent random linear combination of the 64 equations equating bit sums with the Gram diagonal. It is separate from the bilinear Gram check.
2. [The bridge](src/terminal.rs) replaces each of nine online 61-bit root images with a rank-six commitment over `R₃₆ = (ℤ/qℤ)[X]/(X⁶⁴+1)`, where `q = 2³⁶ − 303`. Each costs 1,728 bytes. The verifier tracks the coefficients of the deferred images in the accumulated equation. The pinned offline root remains public. A tenth commitment binds the last folded digits before deriving their equation. Each preimage includes 36 additional random rings.
3. [The cross-field check](csrc/cap.cpp) expands the root coordinates in ten balanced base-85 digits and the final folded digits in three. For each component of the cubic field equation the prover encodes a quotient and ten internal carries. The first ring commitment of the cascade binds these and the lift masks. Eleven radix-64 limb equations per component express the integer equality with zero outside carries. Five random projections check the limbs. Each sends seven masked extension coordinates. The verifier derives the constant coordinate. The implementation's arithmetic bounds cover honest short encodings. A proof of soundness against arbitrary prover encodings is still needed.
4. The ring cascade works with eight slots per ring over the degree-eight extension of the 36-bit field. Its four folds have 16, 8, 6 and 5 columns and ranks 22, 20, 19 and 18. They pack centered images into five base-149 planes. The last plane of a split keeps the full remaining integer. Each fold binds its commitment and evaluation arrays with separate blinded roots. Lower sumcheck rounds are quadratic. The final column rounds are cubic because of the multilinear mask coefficient.
5. Six rank-20 terminal columns each include mask planes and 24 blinding rings. The proof sends one combined ring evaluation per column. Only the 32-byte challenge digest and encoded response follow the evaluations. The verifier reconstructs both nonce images from the response and the challenged column commitments and evaluations, then checks the digest. Both [Rust](src/sumcheck.rs) and [C++](csrc/cap.cpp) sumchecks already infer `g(1) = claim − g(0)` from the running claim. The cubic rounds still require the extra leading coefficient. The verifier also checks the evaluation claim, per-coordinate and squared-norm limits, canonical Golomb–Rice encoding and exact end of file. [The sampler](src/gaussian.rs) uses an integer CDT with radix-three convolution and Q192 rejection arithmetic. Only this last opening retries. No layer has a rejection loop.

   Rejection sampling with `M = exp(1 + 1/288)` is only exact when the variance is at least `144 ‖shift‖²`. [The cap](csrc/cap.cpp) carries a public magnitude limit for every ring through the cascade. Base-85 digits and blinds have limit 42 and base-149 digits have limit 74. The limit for an unreduced top plane follows from the challenge's ℓ₁ norm of 50. Prover and verifier take the smallest level whose variance covers the resulting worst-case `‖shift‖²` over all challenges, and reject a shape where fourteen standard deviations would reach `q/2`. The prover checks each limit on its own vectors and stops if one fails. Retries use the bounded response and the rejection coin. There is no threshold that redraws a challenge based on the shift alone. An attempt is accepted with probability `1/M ≈ 0.37`, so the cap of 256 attempts is reached with probability below `2⁻¹⁶⁰`.

   The previous write-up reported **94 bits of classical core-SVP cost** at rank 20 and level 15. This historical figure was not re-evaluated here and gives no PQ security guarantee. The present code derives the level from the public shape. It never lowers the required width to meet a byte budget.

### Prover and CPU verifier

[Metal](csrc/cone.metal) handles matched bit packing, bit commitments, Gram and Bin1 statistics, bit folding and large sumcheck reductions. The [host dispatcher](csrc/metal_zkml.m) shares page-aligned buffers where possible and keeps a copy fallback. The first two large interpolations can run in place. Each interpolation also computes the next round's reduction. [Packed contractions](src/contract.rs) process four bitness rounds with 16-bit histograms. Circuit products retain integer operands where possible. [Digit reductions](src/sumcheck.rs) contract four signed digits at a time before allocating the GPU table, so it needs one quarter as many pairs.

Each 32-lane SIMD group tests all eight words of a ring. In auditing mode the entire commitment threadgroup can therefore bypass the NTT, its barriers and key products with a uniform decision. Bin1 skips zero words before key loads. The signed fold skips the 48 rotations of an empty ring. The Gram kernel shares eight columns across a 4×4 tile and reduces independent stripes. Rust skips zero histogram contributions, inactive routed input rows, empty evaluation rings and signed digit rings. A zero left operand can have a nonzero right endpoint, so both sumcheck endpoints are preserved through interpolation.

R36 commitments stream slot products into integer accumulators. `SPARK_R36_AMX=1` selects Accelerate SGEMM for the ten deferred base-85 commitments. It converts the matrix from slots to coefficients, splits each coefficient into three 12-bit limbs, and contracts one 64-term negacyclic product at a time. The maximum absolute sum is `64 × 4095 × 42 = 11,007,360 < 2²⁴`. Integer accumulation resumes between rings. The larger base-149 digits and the Gaussian nonce and response stay on the integer path. Accelerate chooses its own hardware backend.

The host reserves activation storage after the first token and shares the offline root preimage across requests. Values-only decoding skips rebuilding the selectors and routed wiring. Matrix expansion, equality tables, projections and adjoints use CPU workers. The verifier constructs the public graph for one dummy position and contracts its bit spans directly. It uses the public token IDs to select embedding rows, constrain the output suffix and bind the transcript. It does no private inference, loads no private key and submits no Metal work.

## Measurements on Apple Silicon

Run the release binary directly. The built-in benchmark guard serializes local benchmarks. Every benchmark writes a model file and one or more request/proof pairs. Each request is checked by launching a fresh CPU verifier. The regular `bench` command reuses one offline model for four requests.

```sh
export PYTHONDONTWRITEBYTECODE=1 RAYON_NUM_THREADS=10
bin=target/release/spark_prove_zkml
/usr/bin/time -l "$bin" accepted-proof target/accepted
"$bin" moe-scaling target/scaling
SPARK_R36_AMX=1 "$bin" --constant-time-zk accepted-proof target/public-schedule
stat -f '%N %z' target/accepted/* target/scaling/*/*.bin target/public-schedule/*.bin
CONE_PROFILE=1 "$bin" verify target/accepted/model target/accepted/61-4.req target/accepted/61-4.bin
```

These runs used a shared 12-core M2 Max with 96 GiB of RAM, macOS 27.2.1, Rust 1.98.0-nightly and Apple Clang 21.0.0. Rayon used ten workers, and the ring routines used up to twelve dispatch workers. The one-minute host load average was over 160 during the scaling run. Other builds and verification processes shared the machine. Treat the wall times as individual observations. Host load and randomized terminal retries can dominate comparisons.

### Accepted proof

The benchmark uses the existing 61-token prompt fixture for FlashProve's `accepted-proof` example. With `r=60, e=64` it checks four greedy predictions at positions 60–63, including the next token after the prefix. Here `e` is the endpoint. The eight layers alternate four dense layers with four MoE layers, each of the latter using one shared expert and top-one routing over four experts. Width is 512, with four query heads, two KV heads, head dimension 128, dense width 1,024, expert width 512 and vocabulary size 512. The generated IDs were **364, 397, 25, 416**.

The prompt and shape provide a comparison point. The local model has synthetic INT4 weights, different scaling, normalization and lookup arithmetic, and omits rotary embeddings and routed sigmoid scaling. Seed `[42; 32]` reproduces the public benchmark weights, with most −8 samples mapped to zero. Blinding and proof randomness are fresh. FlashProve itself and pretrained checkpoints were outside this measurement.

| Measurement | Wall time |
|---|---:|
| Offline commitment and model write | 485.540 ms |
| Native inference, median of seven warm runs | 406.2697 ms |
| Online prover, including inference and serialization | 14,603.035 ms |
| CPU verifier, including file reads | 689.382 ms |
| Verifier process from launch through exit | 864.092 ms |
| Prove through acceptance, including file writes and size checks | 15,558.539 ms |

The prover ran at 35.944× native time on this run. The process reached 3,666,919,424 bytes maximum RSS. Seven fresh verifier launches accepted the same file with a median internal wall time of 714.839 ms and a range of 474.891–878.482 ms. The model file was 14,404 bytes and the request was 276 bytes.

A second `accepted-proof` run on the final build with `VECLIB_MAXIMUM_THREADS=1` in the parent process produced **133,962 bytes**. It took **5,109.558 ms** to prove and **345.893 ms** to verify. The IDs and skip counts matched the first run. The original v3 verifier also accepted this file.

**FlashProve comparison.** The supplied FlashProve reference is 4,145,300 proof bytes for a 128-expert top-k configuration. That file is 30.95× the size of the first proof and 30.94× the size of the second (96.77% fewer bytes here in both cases). This is a file-size comparison across different workloads. It establishes neither equal security nor a speedup over FlashProve. The local timing and skip measurements cover synthetic four-, eight- and sixteen-expert top-one configurations.

### Top-one scaling

`moe-scaling` runs the same 61-token prompt and four-step decode at each expert count, retaining the other dimensions of the matched fixture. Each shape gets its own synthetic weights, offline root and verifier process. Proving time includes inference, counting skips and proof serialization. CPU verification time includes reading the three files, constructing the public template and checking the entire proof, with process launch excluded.

| Experts | Greedy IDs | Activation rings skipped | Words skipped | Routed input rings skipped | Prove ms | CPU verify ms | Proof bytes |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | 364, 397, 25, 416 | 568,681 / 1,310,720 (43.387%) | 49.708% | 48 / 49,152 (0.098%) | 11,181.244 | 876.462 | 133,936 |
| 8 | 262, 490, 50, 148 | 522,992 / 1,310,720 (39.901%) | 47.817% | 3,892 / 98,304 (3.959%) | 15,695.877 | 766.610 | 130,936 |
| 16 | 312, 242, 167, 72 | 721,930 / 1,572,864 (45.899%) | 55.180% | 39,240 / 196,608 (19.958%) | 18,499.428 | 1,187.312 | 130,955 |

A repeat on the final build with `VECLIB_MAXIMUM_THREADS=1 "$bin" moe-scaling target/scaling-repeat` reproduced all IDs and skip counts. All three files again passed standalone verification. The two sweeps gave different timing orders, so they do not establish a throughput trend.

| Experts | Repeat prove ms | Repeat CPU verify ms | Repeat proof bytes |
|---:|---:|---:|---:|
| 4 | 9,123.994 | 519.671 | 133,942 |
| 8 | 8,860.486 | 543.635 | 130,936 |
| 16 | 7,066.218 | 406.998 | 130,955 |

The activation denominator covers all online 256-bit rings including column-tail padding. Weight rings and separately committed blinds are excluded. Word counts use the same region with eight 32-bit words per ring. Routed counts include only complete rings inside each expert's selected-input span. All sizes come from `stat -f%z`.

**Top-one routing does not give end-to-end O(k/E) proving time here.** The native FFN executes only selected sub-batches. The public graph creates gated input cells for each possible expert, then shares the selected output and SiLU cells. Signed INT8 cells encode zero as 128. A single active token can make a packed word nonzero, and each ring covers four planes across 64 positions. The proof also binds all model weights. Consequently, 75%, 87.5% and 93.75% inactive token/expert pairs yield much smaller fractions of empty routed rings.

The public-schedule 61/4 run with Accelerate enabled skipped 92,761 / 1,310,720 rings (7.077%), 11.101% of activation words and zero routed input rings. It produced the same four IDs and an accepted 133,948-byte proof in 21,892.705 ms, with 1,385.850 ms CPU verification. Normal calls draw fresh randomness and can differ in length. The original v3 binary also accepted this proof.

For a separate backend check, 11 timed calls per backend, alternating their order after warm-up, used a fixed 316-ring input cycling through −42 to 42. Median root commitment time was 0.2771 ms with integer slots and 1.4690 ms with SGEMM. At 12,000 rings the medians were 12.4853 and 185.8777 ms. All outputs matched. The extra coefficient conversion and small matrix products make SGEMM an opt-in experiment.

### Wire accounting

The table covers the first 61/4 `accepted-proof` run. The terminal response changes length with fresh randomness. The offsets come from a profiled CPU verification and agree with the on-disk byte count.

| Section | Bytes | End offset |
|---|---:|---:|
| Circuit commitments and messages | 6,216 | 6,216 |
| Bit-column fold | 3,144 | 9,360 |
| Digit fold 2 | 4,680 | 14,040 |
| Digit fold 3 | 4,488 | 18,528 |
| Digit fold 4 | 4,392 | 22,920 |
| Final digit commitment | 1,728 | 24,648 |
| Masked lifts and four ring folds | 18,520 | 43,168 |
| Six terminal commitments | 34,560 | 77,728 |
| Terminal sumcheck | 1,116 | 78,844 |
| Six combined evaluations | 1,728 | 80,572 |
| Challenge digest | 32 | 80,604 |
| Gaussian response | 53,328 | **133,932** |

There is no explicit nonce image or redundant sumcheck endpoint to remove. At the current dimensions the fixed sections leave only 7,396 bytes to reach 88,000 bytes. Reducing the leaf column count also increases the height `ceil(input_rings / columns)` and thus the number of response coefficients. The current fold uses signed coefficients of magnitude up to three, so a ternary-only assumption would change the protocol.

### Validation

```sh
export PYTHONDONTWRITEBYTECODE=1 RAYON_NUM_THREADS=10
cargo test --locked --release
python3 ../../scripts/test_proof_tampering.py --samples 256 --multi 64 --tamper-public \
  --public target/accepted/61-4.req --proof target/accepted/61-4.bin -- \
  target/release/spark_prove_zkml verify target/accepted/model '{public}' '{proof}'
```

The updated verifier accepted the original 133,961-byte baseline proof. The original v3 verifier accepted the updated 133,936-byte compatibility proof. A separate small-key check reused one prover state in both modes. With only the public model, requests and proofs available, the standalone verifier accepted both files and rejected a swapped request.

The tampering run used the 133,936-byte compatibility proof with the model held fixed. The unmodified file passed and **914 of 914 mutations were rejected, with zero false accepts**. The script adds boundary cases to the requested samples. The total covers 532 single-bit proof changes, 64 multi-bit corruptions, five framing cases and 313 public-request changes.

**All 27 release tests passed.** The tests check sparse and public schedules against CPU results, including diagonal Gram tiles, partially filled stripes, multiple commitment dispatches, signed folding, and public masks at 1, 33, 65 and 128 tokens. The equality test confines repeatable randomness to a test-only stream on an isolated Rayon worker. It checks identical offline commitments, outputs and complete proof bytes and verifies both proofs. The R36 test compares both backends at the signed digit limits and checks rejection of an out-of-range SGEMM input.

Other tests cover integer inference, lookup tables, signed contraction, adjoints, fresh standalone statements, incorrect witnesses and noncanonical encodings. The matched verifier allocates neither weights nor private activation values. The KS diagnostic tests a marginal of the shared sampler on a 61-bit ring. Its scope excludes the joint distribution of the R36 opening, repeated key use and timing leakage.
