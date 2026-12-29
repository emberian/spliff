# SparkProve integer MoE inference

This experimental prover takes a fixed INT4 model, public prompt IDs and a greedy decoding length. A separate CPU verifier reads the previously pinned model digest, expected token sequence and proof from three files. It has no weight file, activation trace, router choices or prover-generated constraint list.

**A `61/4` accepted proof measured 103,091 bytes (`100.67 KiB`) on disk (`stat -f%z`), down from 133,932 bytes.** Across the four-case `bench` suite (`61/4`, `8/1`, `8/4`, `64/1`) and `moe-scaling` (`4`, `8`, `16` experts), accepted proof sizes span **102,530–103,091 bytes (`100.13–100.67 KiB`)**. Selection-gated, token-ring routed expert packing eliminates the `+128` (`0x80`) unsigned bias on inactive experts, unlocking exact **`75.000%` (4 experts), `87.500%` (8 experts) and `93.750%` (16 experts)** zero-ring skipping across routed expert input rings (`605,497 / 1,310,720 = 46.196%` overall online activation rings on `61/4`). The public schedule (`--constant-time-zk`) uses only the circuit layout to decide which words and rings to skip, and produces the same proof format.

All commitment and terminal cascade parameters satisfy **`>= 135` post-quantum bits (`0.257 b` core-SVP; `137.2` PQ bits / `155.9` classical bits minimum across all Module-SIS and Module-LWE rows)**, checked by [`security.py`](security.py) both standalone and directly against `CONE_PROFILE=1` runtime shapes (`--profile`). Multi-period `R_36` roots use a distinct key stream (`id + 4096 * b`) per 2,048-ring block with zero periodic key wrap. Standalone CPU verification of `61/4` runs in **103.3–118.0 ms** (median **106.8 ms** across seven launches; **89.6 ms** on `8/1`), and online proving of `61/4` runs in **2,482.9 ms** (**1,605.4–1,648.2 ms** on `8/4` and `8/1`).

The model file uses the 14,404-byte `SPINT4-3` header and rank-seven 61-bit root layout, with 20 short blinding rings per 61-bit column (`SECRET = 13` Module-LWE rings beyond rank 7) and the `v4` `R_36` terminal cascade (`LeafRank = 27`, `LeafSecret = 24`, `Blind = 23`, `Root = 6`, `FinalRoot = 7`). Regenerate and pin offline commitments produced before the 20-ring 61-bit blind and `v4` cascade update. Keep prover and verifier on the same revision of the ring and matrix code.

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
* [The cone](src/positive_cone.rs) allocates each scalar once. Ordinary signed wires add a fixed offset so unsigned bits reconstruct the value; routed expert inputs (`v = b * x`) instead pack in `[feature_block, token, 32 features, 8 bits]` order as `(v + 128 * b)` and subtract `128 * b` in the linear pullback, so every unselected `(token, expert)` pair (`b = 0`) packs as `0x00` across all eight bit planes without another token polluting its 256-bit ring. Product accumulators use i32 and bounded wire widths. A rounded shift adds half a unit before floor division, proves the remainder and constrains saturation with nonnegative slacks. RMSNorm uses `s = d + sum(x²)` and `a² s <= d 2^20 < (a+1)² s`, followed by a six-bit shift of `a x`. For both SiLU and exp, two length-16 one-hot vectors select an entry of a public table through their bilinear product. Both tables are constants in [`src/tables.rs`](src/tables.rs). [`generate_tables.py`](generate_tables.py) derives them with exact rational bounds and a test re-proves every entry in integer arithmetic, so they do not depend on any floating-point library. Softmax uses `floor(127 exp_i / sum(exp))` and proves both remainder bounds. Routing selects the highest remaining score per token at each rank, with deterministic ties and no repeats.
* [Weight projections](src/freivalds_zk.rs) use 18 signed-byte Freivalds rows per matrix product after the activation commitment. The weight column for output row `o` contains the row's bit planes across matrices, with additional blocks for wide outputs. For private routing, the graph includes each possible expert with input multiplied by its selection bit. Native execution runs the selected sub-batches. The verifier applies the transpose of the projected weight map to the original committed bits. It derives separate gate and token coefficients after commitment. The token coefficients are shared across the template. Its adjoint has three token factors for linear terms and the two product endpoints. Attention, embeddings and the output suffix use explicit position weights. Thus the opening authenticates the required evaluation of `R W` against the hidden row commitments. The compact public root itself cannot be multiplied by `R`. There is no separately trusted projection or GEMM summary.
* [Commitments](src/ntt.rs) share a rank-seven Ajtai matrix per column layout over `F_p[X]/(X^256+1)`, with twenty independent short discrete-Gaussian blinding rings (`σ = 8`, `13` Module-LWE secret rings beyond rank `7`, giving `187.9` PQ bits). Each root uses a shared 256-ring block matrix with independent ring multipliers per output and block to bind block order. The verifier streams key stripes directly into `u128` accumulators without materializing the multi-megabyte key tables. The common prime is `p = 2^61 - 49663`. [Quadratic sumcheck](src/sumcheck.rs) uses `F_p[u]/(u³-5)`.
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

### How the opening fits on the wire

1. [Three 61-bit folds](src/outer.rs) start with the bit columns and continue with two balanced radix-65,536 splits whenever the third carry has at most `400,000` digits (a deterministic fourth 61-bit fold runs automatically on larger custom shapes so the cross-field bridge stays under `2,000,000` digits). Each step binds its columns and sumcheck masks before the linear reduction, then binds per-column evaluations before the sparse ring challenges. **V6** uses an independent random linear combination of the 64 equations equating bit sums with the Gram diagonal, separate from the bilinear Gram check.
2. [The bridge](src/terminal.rs) replaces each of the seven online 61-bit root images (or nine when the fourth fold is active) with a rank-six commitment over `R₃₆ = (ℤ/qℤ)[X]/(X⁶⁴+1)`, where `q = 2³⁶ − 303` (`1,728` bytes each). The pinned offline root remains public. A rank-seven commitment (`2,016` bytes, `FinalRoot = 7`) binds the final folded digits before deriving their equation. Each `R_36` root preimage includes `23` uniform base-85 blinding rings (`17` MLWE secret rings on rank-6 roots = `187.9` PQ bits; `16` MLWE secret rings on the rank-7 final digit root = `138.8` PQ bits). By default, deferred base-85 root commitments use pre-cached 12-bit Toeplitz limb pages and batched Apple Accelerate SGEMM (`SPARK_R36_AMX=0` switches back to integer slot products).
3. [The cross-field check](csrc/cap.cpp) expands the root coordinates in ten balanced base-85 digits and the final folded digits in three. For each component of the cubic field equation the prover encodes a quotient and ten internal carries. The first ring commitment of the cascade binds these and the lift masks. Eleven radix-64 limb equations per component express the integer equality with zero outside carries. Five random projections check the limbs, sending seven masked extension coordinates each while the verifier derives the constant coordinate in a single zero-allocation streaming pass.
4. The `R_36` cascade works with eight slots per ring over the degree-eight extension of the 36-bit field. Its four inner folds use `cols = {32, 12, 6, 4}`, `ranks = {5, 5, 5, 5}` and `planes = {3, 2, 2, 2}`, applying a three-plane balanced base-149 norm reset on hop 0 (`m = 32`) while packing centered commitment and evaluation images into five base-149 planes. Every fold challenge `c` satisfies `‖c‖₁ = 50` and `|c(ζ)|² ≤ 289` (`‖c‖_op ≤ 17`, leaving `> 2^{128}` accepted challenges per column), and each row of `m` challenges satisfies `∑_j |c_j(ζ)|² ≤ row_op(m)`.
5. Three `LeafRank = 27` terminal columns (`m_leaf = 3`) each include mask planes and `51` base-85 blinding rings (`27 + 24`, providing `24` uniform base-85 MLWE secret rings = `141.4` PQ bits, and `137.2` PQ bits relaxed-opening MSIS binding). The terminal discrete-Gaussian width is derived from the public worst-case `‖shift‖²` via mixed radix-three / radix-two CDT convolution (`threes = 10, twos = 1`, `σ ≈ 2^{19.93}`) with `α = 3.5` (`Wide = 7/2`, `M ≈ 32.12`). Only this terminal opening retries; no layer has a rejection loop. The verifier checks the evaluation claim, `14σ` `L_∞` and `L_2` bounds, shortest canonical Golomb–Rice encoding and exact end of file.

### Post-quantum security summary (`security.py`)

Running `python3 -B security.py --profile` on the `61/4` `accepted-proof` trace (`19,384` bridge rings, `17,255` final digit-root rings, `3 × 221` terminal rings) verifies `>= 135` post-quantum bits (`0.257 b` core-SVP) on every commitment and hiding row:

| Assumption & target | Rank / secret rings | Bound / `σ` | PQ bits (`0.257 b`) | Classical bits (`0.292 b`) |
|---|---:|---:|---:|---:|
| Terminal key, relaxed-opening collision (MSIS) | rank 27 | `2^{34.12} ≤ 2^{34.30}` | **137.2** | 155.9 |
| Folds 0–3 column keys, two honest columns (MSIS) | rank 5 | `2^{13.70..14.16} ≤ 2^{14.75}` | **151.9–166.3** | 172.6–188.9 |
| Final digit root (`17,255` rings), two honest preimages (MSIS) | rank 7 | `2^{16.43} ≤ 2^{17.45}` | **160.4** | 182.2 |
| Fold 0–3 commitment & evaluation roots (MSIS) | rank 6 | `2^{12.60..15.06} ≤ 2^{16.15}` | **164.7–266.0** | 187.2–302.2 |
| 7 deferred 61-bit root images (MSIS) | rank 6 | `2^{13.51} ≤ 2^{16.15}` | **220.8** | 250.8 |
| 61-bit column keys, `2^{20}`-digit columns (MSIS) | rank 7 | `2^{26.00} ≤ 2^{45.50}` | **588.0** | 668.1 |
| Final digit root image, base-85 secrets (MLWE) | 16 rings | `σ = 24.5` | **138.8** | 157.7 |
| Terminal column images, base-85 secrets (MLWE) | 24 rings | `σ = 24.5` | **141.4** | 160.7 |
| `R_36` rank-6 root images, base-85 secrets (MLWE) | 17 rings | `σ = 24.5` | **187.9** | 213.4 |
| 61-bit column & root images, Gaussian secrets (MLWE) | 13 rings | `σ = 8.0` | **187.9** | 213.5 |

## Measurements on Apple Silicon

Run the release binary directly. The built-in benchmark guard serializes local benchmarks via the repository lockfile. Every benchmark writes a model file and one or more request/proof pairs, and checks each proof by launching a fresh standalone CPU verifier process.

```sh
export PYTHONDONTWRITEBYTECODE=1 RAYON_NUM_THREADS=10 VECLIB_MAXIMUM_THREADS=1
bin=target/release/spark_prove_zkml
"$bin" bench target/bench
"$bin" moe-scaling target/scaling
"$bin" --constant-time-zk accepted-proof target/public-schedule
stat -f '%N %z' target/bench/* target/scaling/*/*.bin target/public-schedule/*.bin
CONE_PROFILE=1 "$bin" verify target/bench/model target/bench/61-4.req target/bench/61-4.bin 2>target/profile.err
python3 -B security.py --profile target/profile.err
```

These measurements ran on a shared 12-core Apple M2 Max (`96 GiB` RAM) with `RAYON_NUM_THREADS=10` and `VECLIB_MAXIMUM_THREADS=1`. Host background load was active during the sweep; treat wall times as measured observations rather than isolated single-tenant hardware limits.

### Single-threaded WebAssembly verifier

Run these commands from `apps/sparkprove-zkml`. Generating the matched packets requires the native Apple Silicon and Metal prover. The Wasm build needs Rust with the indicated target. Verification needs Node.js with SIMD128 and only the public `model`, `.req` and `.bin` files.

```sh
rustup target add wasm32-unknown-unknown
cargo build --locked --release
target/release/spark_prove_zkml bench target/bench
./build_wasm.sh
node bench_wasm.mjs target/bench
```

Skip the native build and `bench` lines to reuse an existing benchmark directory. Choose a fresh output directory for each native run. The module is `target/wasm32-unknown-unknown/release/spark_verifier.wasm`. It has no imports and uses unshared linear memory.

[The benchmark](bench_wasm.mjs) checks the original proofs, changes bytes in the roots, sumcheck, cascade and response, truncates and appends one byte, and changes both a prompt and an output ID. It then runs five warmups and 21 timed calls per packet on one JS thread with zero Workers. Timings include the complete verifier on every call. File I/O, host buffer upload, compilation, instantiation and model preparation are outside the packet timer. The process exits nonzero on a failed check or a median of 8.0 ms or more.

On a shared Apple M2 Max under heavy concurrent load, Node.js v26.13.0 (V8 14.6.202.34-node.40, arm64) loaded a **596,701-byte** module. Preparing the **14,404-byte** matched model took **4,358.889 ms** once. Linear memory after preparation was 301.3 MiB. **Both cases missed the 8.0 ms target.**

| Packet | Proof bytes | Warm median (ms) | Warm minimum (ms) |
|---|---:|---:|---:|
| `61-4` | 103,070 | 3,240.790 | 1,223.772 |
| `8-1` | 102,585 | 3,318.042 | 1,603.972 |

These packets came from a fresh native `bench` run. The randomized terminal response changes the encoded size between runs. The older packets tabulated below were unavailable for this measurement.

[Model preparation](src/wasm.rs) caches the 61-bit keys and root mixers for the two benchmark lengths and expands the R36 public slot tables for the deferred roots, cascade and leaf. [The software AES rounds](src/wasm/stream.rs) follow the ARM key XOR, SubBytes, ShiftRows and MixColumns order, including the final round without MixColumns and the stream change every 2,048 rings. Packet verification uses no AES. Run `cargo test --locked -p spark_verifier --test stream` to check 115,200 bytes of public polynomials against the digest of the ARM64 `StreamMatrix36::expand_poly` output, including rings 2,047 through 2,049.

Bin1 remains packet-specific because [the protocol](src/protocol.rs) absorbs the activation commitment before drawing its seed. For the matched model the verifier streams a 16 MiB keyed BLAKE3 projection in stripes on every packet (`256 × 262,144 / 4` bytes). The public gate evaluation and the lift from the 61-bit field to R36 also depend on fresh transcript challenges. The verifier never caches a proof, challenge or decision across calls.

Each instance supports one active pinned `matched` or `small` model. Copy inputs into buffers returned by `wasm_alloc(len)` and release them with `wasm_free(ptr)`. Refresh JS views after calls that may grow memory. Pass the trusted model to `wasm_prepare_verifier(ptr, len)` and check for a nonzero handle. Preparing another model invalidates the old handle. Call `wasm_verify_packet(handle, req_ptr, req_len, proof_ptr, proof_len)` and accept only 0. Release the model with `wasm_drop_verifier(handle)`.

The one-token graph includes attention wiring for `n = prompt_count + output_count - 1`. Preparation keeps templates for 8 and 64 positions. Other lengths build their template and any additional 61-bit tables on first use. Call `wasm_prepare_length(handle, n)` ahead of time to move that work out of a packet call. It returns 0 on success. The instance retains the most recent additional template.

A separate instrumented `61-4` call took 76.2 ms of thread CPU time in the Bin1 stage, 104.2 ms in the gate contraction and 164.0 ms in the R36 lift. Each stage individually exceeded the budget even after excluding the time waiting for the CPU. These are single diagnostic samples.

For a per-stage trace, build the optional instrumented module separately. This mode verifies each packet twice and reports the second call, including thread CPU time on Node versions that support `process.threadCpuUsage`. It imports a timing callback and skips the 21-trial benchmark.

```sh
CARGO_TARGET_DIR=target/profile ./build_wasm.sh --features profile
node bench_wasm.mjs --profile target/bench target/profile/wasm32-unknown-unknown/release/spark_verifier.wasm
```

### Matched benchmark (`bench` & `accepted-proof`)

The matched fixture has 8 layers (alternating 4 dense layers and 4 MoE layers, each MoE layer using 1 shared expert and top-1 routing over 4 experts), width `d = 512`, 4 query heads, 2 KV heads, dense width `1,024`, expert width `512` and vocabulary `512`. Seed `[42; 32]` generates the synthetic INT4 weights (`14,404`-byte public model file; `143.227 ms` offline commitment).

| Case (`prompt/steps`) | Greedy IDs | Native ms | Activation rings skipped | Routed rings skipped | Prove ms | CPU verify ms | Proof bytes (`stat -f%z`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `61/4` (`accepted-proof`) | `364, 397, 25, 416` | 43.2876 | `605,497 / 1,310,720` (`46.196%`) | `36,864 / 49,152` (`75.000%`) | 2,482.870 | 109.795 | **103,091** |
| `8/1` | `356` | 8.4543 | `229,324 / 589,824` (`38.880%`) | `4,608 / 6,144` (`75.000%`) | 1,648.199 | 89.629 | **102,530** |
| `8/4` | `356, 416, 473, 269` | 11.3745 | `291,650 / 655,360` (`44.502%`) | `6,336 / 8,448` (`75.000%`) | 1,605.400 | 93.167 | **102,627** |
| `64/1` | `389` | 40.9487 | `605,473 / 1,310,720` (`46.194%`) | `36,864 / 49,152` (`75.000%`) | 2,500.226 | 113.196 | **103,064** |

Seven fresh standalone `verify` launches on the `103,091`-byte `61/4` proof accepted with a median internal `cpu_wall_ms` of **106.816 ms** and a range of **103.280–117.994 ms** (`~95 MB` peak verifier RSS, down from `> 390 MB`).

**FlashProve comparison.** Against the supplied `4,145,300`-byte FlashProve reference proof for a 128-expert top-k configuration, the `103,091`-byte `61/4` proof is **40.21× smaller** (`97.51%` fewer bytes). As before, this compares serialized proof sizes across distinct model configurations rather than identical checkpoints.

### Top-one MoE scaling (`moe-scaling`)

`moe-scaling` runs the `61`-token prompt and `4`-step greedy decode across `4`, `8` and `16` routed experts (`top_k = 1`). Because unselected routed expert inputs (`b = 0`) pack in token-local 256-bit rings with zero unsigned bias, routed-ring skipping matches the exact `(E - 1) / E` inactive expert fraction:

| Experts | Greedy IDs | Activation rings skipped | Words skipped | Routed input rings skipped | Prove ms | CPU verify ms | Proof bytes (`stat -f%z`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | `364, 397, 25, 416` | `605,497 / 1,310,720` (`46.196%`) | `52.199%` | `36,864 / 49,152` (**`75.000%`**) | 2,508.081 | 108.800 | **103,076** |
| 8 | `262, 490, 50, 148` | `605,116 / 1,310,720` (`46.167%`) | `52.172%` | `86,016 / 98,304` (**`87.500%`**) | 2,369.360 | 109.868 | **102,758** |
| 16 | `312, 242, 167, 72` | `867,010 / 1,572,864` (`55.123%`) | `60.128%` | `184,320 / 196,608` (**`93.750%`**) | 3,045.698 | 142.553 | **102,808** |

The `--constant-time-zk` `61/4` public-schedule run skipped `92,641 / 1,310,720` online activation rings (`7.068%`), `1,163,016` words (`11.091%`) and `0 / 49,152` live routed token rings (skipping only padded token slots `64..64`), producing the same greedy IDs `[364, 397, 25, 416]` and an accepted **103,086-byte** proof in **3,420.412 ms** (`135.871 ms` standalone CPU verification).

### Wire accounting

Offsets come from `CONE_PROFILE=1` verification of the `103,091`-byte `61/4` proof (`target/bench/61-4.bin`). Only the Golomb–Rice Gaussian terminal response varies slightly (`±30` bytes) with fresh randomness.

| Section | Bytes | End offset |
|---|---:|---:|
| Circuit commitments and messages (`2 × 1,728 B` roots + bitness/quadratic sumchecks) | 6,216 | 6,216 |
| Bit-column fold (`1,728 B` eval root + linear sumcheck) | 3,144 | 9,360 |
| Digit fold 2 (`2 × 1,728 B` roots + linear sumcheck) | 4,680 | 14,040 |
| Digit fold 3 (`2 × 1,728 B` roots + linear sumcheck) | 4,488 | 18,528 |
| Final digit commitment (`FinalRoot = 7`, `7 × 64 × 36b`) | 2,016 | 20,544 |
| Masked cross-field lifts and four `R_36` ring folds (`m = 32, 12, 6, 4`, `rank = 5`) | 18,304 | 38,848 |
| Three `LeafRank = 27` terminal commitments + terminal sumcheck (`3 × 7,776 B + 1,008 B`) | 24,336 | 63,184 |
| Three combined slot evaluations (`3 × 8 × 8 × 36b`) | 864 | 64,048 |
| Challenge digest | 32 | 64,080 |
| Canonical Golomb–Rice Gaussian response (`3 × 221 × 64` ints, `σ ≈ 2^{19.93}`) | 39,011 | **103,091** |

### Validation

```sh
export PYTHONDONTWRITEBYTECODE=1 RAYON_NUM_THREADS=10
python3 -B security.py
cargo test --locked --release
python3 -B ../../scripts/test_proof_tampering.py --samples 256 --multi 64 --tamper-public \
  --public target/bench/61-4.req --proof target/bench/61-4.bin -- \
  target/release/spark_prove_zkml verify target/bench/model '{public}' '{proof}'
```

* **29 of 29 release unit and integration tests pass**, covering native vs. proved MoE inference, exact rational lookup tables, Metal vs. CPU commitment/Gram/Bin1/fold equivalence across sparse and public schedules, byte-for-byte identical proofs between auditing and `--constant-time-zk` modes under deterministic test replay, Accelerate SGEMM vs. integer `R_36` agreement, multi-period `R_36` block-order binding (`long_roots_bind_ring_order`), negative witness/header/noncanonical-encoding controls, and discrete-Gaussian KS tail diagnostics.
* **Tampering gauntlet:** `test_proof_tampering.py` passed on both `61-4.bin` (`103,091 B`) and `8-1.bin` (`102,530 B`) with **100% rejection of single-bit, multi-bit, framing and public-request mutations (`0` false accepts)**.
* **Downstream compatibility:** `apps/sglang-tpu-prove` compiles cleanly against the updated shared protocol modules and `csrc/cap.cpp` library.
