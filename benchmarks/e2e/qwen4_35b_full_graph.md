# Qwen4-35B-A3B full-graph generation on A100

The compact receipt for **[9419] → [11]** covers the authenticated Q20 graph, including the prompt embedding, 40 decoder layers, the vocabulary projection and the greedy first-index decision. The A100 host took **263.199765 s** to generate and prove the token. Its independent self-check took **152.800363 s**. All 41 segments logged resident CUDA folding.

[Raw timings and sizes](qwen4_35b_full_graph.csv) · [Measurement driver](qwen4_35b_full_graph.py) · [Integer graph and model pins](qwen4_full_reference.md)

The [shared-layout follow-up](qwen4_35b_templates.md) measures the updated circuit and its matching verifier. The measurements below describe the earlier receipts.

## Decode throughput

T counts new tokens in one causal sequence. The proof uses a one-token prompt. The native column is the mean of three llama-bench CUDA decode trials at each length, with no prompt-processing test. The CSV preserves all trial durations in ns. Native decode uses the same GGUF and hardware with the native arithmetic and benchmark-generated inputs. Startup, file publication and verification are excluded from proved throughput. The timer includes all generation, host decoding of the authenticated weight pages, transfers, witness construction, layer chaining and all 40 + T SPLF60 proofs.

| T | Native tok/s | Proved tok/s | Outcome |
|---:|---:|---:|:---|
| 1 | 45.136325 | 0.0037993955 | Accepted by native and Wasm readers |
| 16 | 55.183630 | 0.0062191528 | All 56 segments accepted by native and Wasm readers |
| 64 | 63.355267 | | First layer exceeded the original CUDA staging capacity |
| 256 | 64.308522 | | Explicit token statement exceeds the format limit |
| 1024 | 63.822851 | | Explicit token statement exceeds the format limit |

The 16 and 64 token runs reached 1,730,150,400 and 11,410,866,176 packed bits respectively in layer zero. The original 32 MiB arena could not hold one 1,024-row panel. The wider CUDA path allocates a panel alongside the packed rows and stripes the folded output. Its device test checks both 422,400 and 1,000,003 wires per row, including a selector spanning two words, invalid duplicate selection, final-bit padding and every folded wire. Blank rates indicate missing accepted receipts.

## Measured phases

| Phase | T = 1 (ms) | T = 16 (ms) |
|:---|---:|---:|
| Prompt and token embedding | 0.907 | 18.711 |
| Per-layer embedding | 113.595 | 888.569 |
| Hyper-connections, RMS normalization and residual combines | 960.834 | 3,267.030 |
| 30 DeltaNet blocks | 2,410.662 | 6,208.682 |
| 10 full attention and indexer blocks | 667.807 | 1,961.278 |
| 40 MoE blocks with top eight of 256 plus shared expert | 2,567.853 | 32,729.557 |
| Final mixer, 248,320 logits and argmax | 1,206.963 | 3,360.537 |
| **Full forward including dispatch overhead** | **7,928.761** | **48,435.448** |
| Circuit construction, chaining and other work outside the folded timers | 23,725.882 | 229,741.242 |
| Folded SPLF60 openings | 231,545.095 | 2,294,520.813 |
| **Generation and proving** | **263,199.765** | **2,572,697.686** |

At T = 16 the accelerator ran 24,560 matrix-vector calls with 17,025 cache hits and 1,120 causal calls. The bottleneck was link evaluation, which took 1,868,538.120 ms across the openings. The 16 vocabulary proofs accounted for 92,319.681 ms of total opening time. The 16 predictions exactly matched the first 16 tokens of the CPU witness check for T = 64. That longer check completed all 104 segments in 646.78 s including generation and peaked at 27,781,396 KiB. A witness check alone supplies no proved rate.

At T = 1, the opening timers include 118,140.930 ms for links and 50,853.532 ms for the hiding layers. The final vocabulary segment accounts for 4,723.401 ms of openings. Component times above the forward subtotal cover generation. Joint openings amortize multiple operators, so those times are reported separately.

The one-token run used the original circuit layout from `d691a79`. It executed 1,535 matrix-vector calls through CUDA, with an empty device cache at entry. Signed-byte and unsigned-byte integer MMA instructions contract the i16 weight rows against all four challenge limbs. The argmax compares raw dot products to the per-row nearest-rounding thresholds. Margin bits share the 4,096-row circuit slabs. A separate 248,319-row test exercised 243 panels of 1,024 columns. Packing plus Gram took 2.924 ms in one trial and 2.352 ms on the repeat. This microbenchmark excludes proof opening. The packed test stream panics on host expansion.

The first receipt predates the optional causal kernels. Its matrix projections, argmax, dominance margins and resident stages ran on CUDA. The CPU evaluated the causal score products and softmax in that run. The subsequent device implementations of DeltaNet recall, grouped QK products, softmax and value mixing matched Q20 reference arithmetic at history lengths 1, 17 and 257. The [later quotient circuit](qwen4_quotients.md) changes the verifier layout. Keep the reader paired with its receipt.

## Verification

The T = 16 packet is **49,321,538 bytes**, with a **108-byte statement**. SHA-256 is `80f245c0957577fafb9fd7b3eee3d58e34c3652d0e9f505fc33be9c39ac5d6a4`. The generation host verified it in 1,791.250160 s. It uses an intermediate version of the quotient layout and the wide CUDA path. The independent one-core checks took **1,971.003532 s** in native Rust and **2,052.074523 s** under Node 26.13 with Wasm64 SIMD128. Both readers rejected 25/25 receipt mutations. Wasm read 27,462 authenticated pages on its acceptance pass. Its linear memory reached 7,208.875 MiB.

### Single-token checks

The T = 1 receipt is **24,234,394 bytes**. Its SHA-256 is `e06138f393100e11fb6fe4a871c755843c48b9646630b325db6959189e0b1d2a`. The 48-byte statement contains the 32-byte model root, two u32 lengths and two u32 token IDs. No layer input is public. The reader takes authenticated pages from the two local shards. The receipt includes the route addresses and boundary commitments.

| Reader | One-core wall time | Receipt bit flips rejected |
|:---|---:|---:|
| Native Rust | 163.857230 s | 25/25 |
| Wasm32 SIMD128, Node 26.13 | 217.941539 s | 25/25 |
| Wasm64 SIMD128, Node 26.13 | 160.545505 s | 25/25 |

Each reader accepted the same packet on a single pinned Linux CPU. The [same-VM checks on Google Colaboratory](a100_gpu_qwen4_35b.md) measured 161.372 s native and 312.474 s with Wasm32 SIMD128. The timings exclude the mutation sweep. Wasm read 4,086 pages during acceptance and also rejected changed model, prompt, output, route, boundary and page data. The full-graph worker in mistral.rs independently read the same packet and returned the same IDs.

On the 48-vCPU Linux build host, the CPU worker in mistral.rs also generated its own compact receipt for the same request with four Rayon threads. It took 363.227423 s to generate and prove one token (0.0027531 tok/s) and 117.459747 s for self-verification. Its 24,234,997-byte receipt has SHA-256 `5b00345bdc44505eace0f899760644422fc57394f357e5f243e74ba9cf3d32fc`. Its statement was byte-identical to the CUDA statement. The Spliff CLI independently accepted that CPU receipt in 139.449235 s on one core and rejected 25/25 receipt mutations. These runs used the same proof layout and separate randomness.

The mistral.rs build pinned to Spliff `6cc65e7` also encoded the raw text `Hello` as [9419] and decoded [11] as a comma. With five Rayon threads the worker took 287.052082 s for generation and proof, and 82.618234 s for self-verification. Its 24,032,615-byte optimized receipt verified in 107.380179 s using one native CPU core and 132.008889 s in Wasm32 SIMD128. Each rejected 25/25 changes. The statement remained byte-identical.

Using this same Git revision, the GPU CLI generated the same token with all 1,535 CUDA projections and 70 causal calls enabled. Generation took 9.928765 s and proof took 327.457484 s (0.00296396 proved tok/s combined). This supplemental trial overlapped another GPU job. The 24,032,864-byte receipt was accepted by mistral.rs, native Rust (110.257967 s) and Wasm32 SIMD128 (140.896857 s), with 25/25 mutations rejected by each standalone reader. Its SHA-256 is `c545f1c66b4a5905cee3fe4dfccc0a89a03239d4375a2066bb88e193b8f7fb98`.

The explicit token format costs `40 + 4 × (prompt length + T)` bytes. The maximum total length below 1 KiB is 245 IDs. For this prompt, T = 256 and 1,024 would need 1,068 and 4,140 bytes. Even packing arbitrary vocabulary indices into 18 bits requires 2,304 bytes for 1,024 output IDs alone.

## Reproduction

Use the authenticated two-shard directory described in the [reference](qwen4_full_reference.md). The measured GPU was an A100-SXM4-40GB with driver 580.82.07. The native binary identified its build commit as unknown. The CPU on the Google Colaboratory VM was shared with independent CPU readers. These are single proof measurements, with no peak bandwidth claim.

```sh
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --release --locked -p spliff-cli
export RAYON_NUM_THREADS=6
target/release/spliff zkml qwen4-full --input "$MODEL" --prompt 9419 --tokens 1 \
    --engine cuda --profile compact --statement statement --out proof
target/release/spliff zkml qwen4-full --input "$MODEL" --verify proof \
    --profile compact --statement statement --tamper
```

Use `--forward-only` for streaming inference or `--check-trace` for a witness check. Neither produces a receipt. On a dedicated GPU reservation, run the driver below. The collector creates new logs exclusively, so use an empty results directory. Copy results to the reader host and build the reader from the matching sources.

```sh
b=benchmarks/e2e
python3 "$b/qwen4_35b_full_graph.py" native "$RESULTS" --model "$MODEL" --llama "$LLAMA_BENCH"
python3 "$b/qwen4_35b_full_graph.py" prove "$RESULTS" --model "$MODEL" --lengths 1
RUSTFLAGS="-C target-feature=+simd128 -C embed-bitcode=yes" \
  cargo rustc --release --locked -p spliff-apps --example qwen4_proof \
  --target wasm32-unknown-unknown -- \
  -Clinker="$PWD/$b/co_inference_4096_ld.sh" -Clinker-flavor=wasm-ld
python3 "$b/qwen4_35b_full_graph.py" verify "$RESULTS" --model "$MODEL" --lengths 1
python3 "$b/qwen4_35b_full_graph.py" report "$RESULTS"
cargo test --release -p spliff-cuda --features spliff-apps --lib qwen4:: -- --ignored --test-threads=1
cargo test --release -p spliff-cuda --features spliff-apps --lib wide_hint_stripes -- --ignored
```

The same verifier supports memory64 for tables that exceed the Wasm32 address space. This verifier-only build used nightly-2026-09-17 with rust-src and a deterministic reader with no entropy imports.

```sh
RUSTFLAGS='-C target-feature=+simd128 -C embed-bitcode=yes --cfg getrandom_backend="unsupported"' \
  cargo +nightly-2026-09-17 rustc -Zbuild-std=std,panic_abort --release \
  -p spliff-apps --example qwen4_proof --target wasm64-unknown-unknown -- \
  -Clinker="$PWD/$b/co_inference_4096_ld.sh" -Clinker-flavor=wasm-ld
taskset -c 19 node --single-threaded "$b/qwen4_proof.mjs" \
  target/wasm64-unknown-unknown/release/examples/qwen4_proof.wasm "$MODEL" "$RESULTS/1"
```

For a memory64 module that needs more than the Node runtime limit, install `wasmtime==51.0.0` in a Python environment and use `--wasmtime --wasm PATH_TO_MEMORY64_READER` with the verification driver. The [Wasmtime reader](qwen4_proof_memory64.py) exposes the same single page callback. A trial with the T = 1 packet verified all 4,086 pages in 266.722934 s and rejected 25/25 mutations.

The matching mistral.rs build used the `spliff-co-prove` feature with `spliff-apps`, `spliff-core` and `spliff-cuda` all resolved to the same checkout. Both commands below use a sidecar named `answer.spliff.stmt`.

```sh
mistralrs run --co-prove-full --co-prove-prompt-ids 9419 --co-prove-tokens 1 \
  --co-prove-catalog "$MODEL" --co-prove-out answer.spliff --co-prove-profile compact
mistralrs run --co-verify-full --co-prove-catalog "$MODEL" \
  --co-prove-out answer.spliff --co-prove-profile compact
```
