# Qwen4-35B-A3B on an A100 in Google Colaboratory

[Raw trials](a100_gpu_qwen4_35b.csv) · [Runner](a100_gpu_qwen4_35b.py) · [Integer relation](qwen4_blocks.md)

**One generated token through the full Q20 graph took 263.20 s to generate and prove, or 0.00380 tok/s.** The narrower standalone proof for 64 inputs through all 40 integer MoE blocks took 281.59 s including CUDA capture and self-check, or **0.227 inputs/s**. Independent single-core verification of that batch reached **0.238 inputs/s** at the median of five warm trials. The unsealed 4,096-input run reached 616.43 inputs/s.

## Generated token on the same VM

The [full-graph experiment](qwen4_35b_full_graph.md) on this A100 proved the greedy continuation `[9419] → [11]` in 41 compact SPLF60 segments. It includes the embedding, causal state, attention, 40 decoder layers, 248,320 vocabulary logits and first-index argmax. This is the integer Q20 model. The original GGUF run uses different arithmetic.

| One-token measurement | Seconds | tok/s |
|---|---:|---:|
| Native llama.cpp, three tg1 trials | 0.02416 mean | 45.14 mean |
| Q20 forward | 7.929 | 0.1261 |
| Q20 generation and proof | 263.200 | 0.00380 |
| Generation, proof and initial self-check | 416.000 | 0.00240 |
| Independent x86-64 check on Google Colaboratory | 161.372 | 0.00620 |
| Independent Node SIMD128 check on Google Colaboratory | 312.474 | 0.00320 |

The native benchmark averages trial rates and durations separately. Generation plus proof took 10,894× the mean native duration. Against the matching Q20 forward interval, adding the proof increased elapsed time by 3,219.6%. This is a single generated-token observation. See the longer native runs below for steady-state behavior.

The [source run](qwen4_35b_full_graph.csv) supplies generation and initial self-check times. For the independent check here, the same VM read the original 24,234,394-byte packet with SHA-256 `e06138f393100e11fb6fe4a871c755843c48b9646630b325db6959189e0b1d2a`, its 48-byte statement and authenticated pages of the original GGUF. The graph and MoE packets require their own matching readers.

Both readers on that VM accepted the original and rejected 25/25 single-bit changes each. The graph Wasm reader imports `qwen.page` and read 4,086 authenticated pages. It also rejected a changed model, prompt, output and page. The two CPU checks ran on separate logical cores of this VM, with the mutation sweeps outside their verification timers. These single-pass timings differ from the separate Linux host measurements in the graph report.

## Linked SPLF60 receipts

| Inputs | Folded prover s | Prover inputs/s | CUDA capture ms | Capture through self-check s | Joint inputs/s | Proof bytes | Statement bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.478 | 0.134 | 35.84 | 8.682 | 0.115 | 844,160 | 409,981 |
| 64 | 225.260 | 0.284 | 547.59 | 281.591 | 0.227 | 908,720 | 26,236,264 |

The one-input row reports column medians across five fresh openings after a warm-up. The 64-input row is **one completed opening**. It covers 2,560 routers and 23,040 grouped calls. Its public statement hashes to SHA-256 `5440527bdd0d71237df8042a7f425955c1e827dbd932c499372c4a2a55b2b194` and the receipt to `a1862d021187193aa79b38f74b38352c3852a332925b860eeca61ac4ca2995a6`. The 64-input process peaked at 42,134,816 KiB RSS and 33,196 MiB of sampled device memory. Its weight bank was released after capture to leave the full GPU available to the opening. The one-input sweep kept the bank resident.

The folded prover clock runs from the internal layout check through the terminal opening. The joint clock starts at capture and includes key construction, the opening and the prover's self-check. A separate verifier process receives the statement, proof and public model material. It has no CUDA context or inference trace. The self-check can reuse the matrix projections. The independent reader recomputes them from authenticated matrix openings.

| 64-input prover phase | Seconds |
|---|---:|
| Trace and projected word gather | 2.533 |
| Images and first commitment | 3.046 |
| Links and signed projections | 101.557 |
| Bin1, Gram commitment, fold and Z commitment | 0.829 |
| W0 commitment | 21.004 |
| Gram and linear sumchecks | 3.578 |
| Opening layers | 92.430 |
| Terminal | 0.284 |

Links and opening layers together account for 86% of prover time. The linked implementation uses the host for matrix authentication and the public weight transpose. The fast local GPU transpose below has a different challenge schedule. Substituting its time into the linked proof would understate cost.

## Independent verification of integer MoE receipts

The native process was pinned to one logical CPU with one Rayon worker. The Wasm readers check for zero imports and run on one CPU. Both authenticate the active matrix openings inside the timed verification. Wasm copies the public matrices to linear memory before the timer. The native reader opens the cache file as needed inside the timer. The audit requires a valid original, `needs_replay() == false`, `masks_transcript() == true`, rejection of each single-bit flip spread from the first to last proof byte, and acceptance after restoration.

| Inputs | Reader | Time ms | Verified inputs/s | Sample | Flips rejected |
|---:|---|---:|---:|---|---:|
| 1 | x86-64 | 8,536.74 | 0.1171 | Median of five warm | 25/25 |
| 1 | Node SIMD128 | 16,799.72 | 0.0595 | Median of five warm | 25/25 |
| 64 | x86-64 | 269,365.61 | 0.2376 | Median of five warm | 25/25 |
| 64 | Wasmtime SIMD128 memory64 | 488,439.42 | 0.1310 | First pass | 25/25 |

The one-input audits used the final 844,180-byte proof from the sweep. The 64-input readers checked the same 908,720-byte proof. The native first pass took 231.70 seconds, or 0.276 inputs/s. The five subsequent passes took 260.10–293.69 seconds. The 64-input and one-input readers shared host resources during parts of these runs. The 64-input memory64 timing is one independent pass. It excludes instantiation and loading the public openings. Wasmtime was pinned to one CPU and used a 48 GiB memory reservation.

## Unsealed dense checks

All times below are milliseconds over 40 layers. Each column is the median of five warm trials. “Checks/s” divides the input count by Stage 1 plus the two-sided check. “Joint/s” includes the forward pass, setup of both table plans and device cleanup. No terminal proof or standalone verification is included in these rows.

| Inputs | Forward | Stage 1 | Two-sided | Wall | Checks/s | Joint/s |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 56.85 | 807.01 | 375.59 | 1,271.20 | 54.12 | 50.35 |
| 256 | 68.18 | 826.45 | 375.86 | 1,296.83 | 213.03 | 197.41 |
| 1,024 | 115.07 | 2,182.27 | 465.50 | 2,788.39 | 386.83 | 367.24 |
| 4,096 | 325.35 | 5,568.27 | 726.27 | 6,644.74 | 651.13 | 616.43 |

| Inputs | Pack | IMMA B4 | BMMA Gram and Bin1 | Z fold | RW | Collapse |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1.59 | 83.63 | 64.47 | 13.33 | 186.42 | 43.85 |
| 256 | 3.14 | 317.51 | 114.00 | 27.71 | 163.98 | 45.22 |
| 1,024 | 8.65 | 1,378.74 | 270.04 | 75.97 | 164.17 | 79.60 |
| 4,096 | 31.87 | 3,473.25 | 993.76 | 294.92 | 166.95 | 220.04 |

The second table contains CUDA event intervals nested inside the wall clocks above. Transfers, transcript work and synchronization account for additional time. The final sweep peaked at 33,214 MiB device memory and 1,009,648 KiB process RSS. At 4,096 inputs, Stage 1 reported 38,877,600 bytes uploaded and 17,280 bytes downloaded. These counters exclude forward routing traffic. Pack, RW and collapse averaged about 0.80, 4.17 and 5.50 ms per layer.

For an arithmetic-matched comparison, the median of `100 × (wall_ms / forward_ms − 1)` over the five warm trials was +2,185%, +1,873%, +2,320% and +1,942% in ascending input-count order. This compares the local pipeline with its own integer forward interval. At 64 inputs the single linked run took 514.24 times the cost of the integer forward **including trace capture**.

The first implementation returned full folded products to the host and took 21.96 s in a preliminary 4,096-input run. Device-side hashing, norm checking and a binary tensor-core projection reduced the warm median to 7.31 s. Reusing scratch until the end of each rollout reduced it further to 6.64 s. All 24 roots across the two complete sweeps matched by size and trial, including the warm-ups. Trial 0 records the warm-up when exposed by the runner.

**Follow-up on the same A100.** The [shared down projection experiment](co_inference_y_elim.md) subsequently reached **1,006.97 inputs/s** including forward execution and **1,095.81/s** for local checks alone at 4,096 inputs. Its [five warm trials](co_inference_y_elim.csv) use 45,312-wire calls and a separate table for the exact mixed down outputs. The same executable reached 664.98 inputs/s with all 94,464 wires per call and reproduced the full-width root above. These changes apply to the unsealed benchmark. The linked proof timings still use the complete expert rows.

## What the numbers count

* **Native** measures llama.cpp evaluating the original mixed-format model. Decode uses a 128-step sequence or 128 steps on each of 8, 32 or 64 independent sequences. Batched rates count all sequences together. Each sequence starts with one prompt token outside the decode timer. Prefill counts prompt tokens.
* **Dense local checks** measure 40 integer MoE blocks for each deterministic 2,048-byte input vector. Each layer has a 2,048-to-256 router, eight ranked calls and one shared call. Each call computes gate and up with 512 output channels each, then a 512-to-2,048 down projection. At 4,096 inputs this is 36,864 calls and 36 grouped panels per layer. Each router table uses four more panels.
* **Linked receipts** use the actual CUDA forward results, public block boundaries, ranking margins, gate products and mixture checks in the [Qwen relation](../../crates/spliff-apps/src/co_inference/qwen4/circuit.rs). The prover captures the trace and calls `Session::seal_with_engine`. The opening uses the linked PM60 schedule. Separate unlinked B4 table roots cannot be added together to produce this proof. Verification uses `qwen4::verify` and `verify_projected` with an authenticated matrix provider. Plain `VerifierKey::verify` has no such provider.

The integer workload decodes the GGUF block scales and minima, multiplies by 256, rounds and clamps to [−31, 31]. The F32 router weights use the same conversion. The input stream uses the BLAKE3 derive-key context `spliff/qwen4/inputs/v1`. Hidden bytes are bits 16–23 of the product of the nonnegative gate and signed up result. The shared down vector has weight four and the other eight have weight one. The harness divides the mixture by 256 and saturates to an i8 for the next input. Each block's input and output are public. The receipt does not establish attention, the conversion between block boundaries, KV state, logits, sampling or a text-generation log. A percentage overhead relative to native generation would mix different computations.

## Native llama.cpp

Each value is the median tok/s of five runs. Both sweeps used the same [llama.cpp source](https://github.com/ggml-org/llama.cpp/tree/627e27c65c9c6aa9f737683cecba7d93dff4b99b), CUDA, flash attention, 999 requested GPU layers, eight CPU threads, a 2,048-token batch and 512-token microbatches. The benchmark identified the model as `qwen4exp 35B.A3B Q4_K - Medium`. The parallel benchmark used a context capacity of 16,384 and the default joint decode mode. The two executables performed separate model loads.

| Workload | First sweep | Repeat after reading shard 2 |
|---|---:|---:|
| Decode, 1 sequence | 66.59 | 81.65 |
| Decode, 8 sequences | 401.46 | 249.88 |
| Decode, 32 sequences | 693.80 | 325.81 |
| Decode, 64 sequences | 848.46 | 368.77 |
| Prefill, 512 | 152.71 | 146.51 |
| Prefill, 1,024 | 154.90 | 166.39 |
| Prefill, 4,096 | 173.66 | 258.09 |

These are observed ranges of behavior on one VM. Rates varied substantially even within a process. In the first parallel sweep, B = 64 rose from 738.20 to 929.78 tok/s across the five measured trials. A sequential read of the second shard ran during that sweep, and the repeat started after another full read. CPU builds and single-core reader tests also shared the host during parts of the native measurements. The two sweeps cannot isolate a causal effect of caching. The device had enough memory for the integer bank. The native loaders controlled their own placement.

## CUDA implementation

The replay layout and the linked proof have different jobs. The existing resident B4 layout already selected K = 1,024 at these sizes. The driver rejected SM 8.0 and the original build targeted SM 8.6. The revised build emits SM 8.0 PTX. Its planner preserves the 524,288-wire physical address space, uses a 131,072-bit packed capacity and keeps 65,536-bit key tiles for the IMMA swizzle. The 32 MiB arena fits two 131,072-bit × 1,024-column panels.

At 36,864 calls, keys plus i8 inputs plus i32 outputs occupy **547,651,584 bytes**. Packed hints occupy **434,405,376 bytes**. Directly uploading raw host rows would increase PCIe traffic. The [CUDA forward path](../../crates/spliff-cuda/kernels/moe.cuh) leaves those rows on the GPU. It sends router scores to the CPU for stable top-eight selection and counting sort. The host returns the order and work descriptors. Grouped integer MMA visits only live experts, with masked tails at the end of each bucket.

The [dense kernel](../../crates/spliff-cuda/kernels/dense.cuh) packs four i24 results into three words and uses a warp ballot to reject lost sign bits. It writes the layout consumed by binary MMA directly. The local benchmark hashes B4 stripes, Y and Gram on the GPU and checks the Gram norm of all 18 folded coordinates, including the complement terms on partial panels. A separate GPU check evaluates each bucket's two-sided identity using signed 32-bit and 28-bit halves of each field limb. The CUDA parity test compared complete B4 images, projections, Gram matrices and Z against the ordinary plane writer with tiled and IMMA commitments. A separate Linux test covers full-size panel counts.

## Receipt capacity

The physical grouped row grows from 94,464 to **131,840 wires** when the linked relation adds 73 activation bits for each of 512 intermediate channels. The router grows from 22,784 to 29,414 wires. The linked path uses K = 1,024 once the grouped rows fill a panel. Its preflight now also checks that the terminal opening fits. At 256 inputs the physical tables alone require 89,840,120 logical rings before link pads. The terminal digit layout allows at most 67,108,864 before its own padding. Batches of 256, 1,024 and 4,096 therefore have no single-receipt throughput in this report.

The [zero-import Wasm reader](../../crates/spliff-apps/examples/qwen4_wasm.rs) preloads the active public weight openings into linear memory. The one-input case needs 1,153,433,600 bytes of matrices. At 64 inputs even the verifier's signed-column arrays alone require 4,341,104,640 bytes, beyond wasm32's address space. The memory64 run uses 7,411 routed or shared expert matrices and 40 router matrices totaling 23,333,961,728 bytes. The reader checks every matrix against the pinned key during verification. These functional tests do not establish a concrete post-quantum security level.

## Machine and weights

The standard-memory VM had one NVIDIA A100-SXM4-40GB, 40,960 MiB physical VRAM, a 400 W limit, 12 vCPUs reported as Intel Xeon at 2.20 GHz, and 83 GiB host RAM. Driver 580.82.07, CUDA 13.0.88, Rust 1.101.0 and SPLIFF 0.3.0 were used. Peak observed SM and HBM clocks were 1,410 and 1,215 MHz. NVML and process high-water RSS were sampled every 200 ms. The CSV repeats the process-wide peaks for each trial in a sweep. VRAM is device-wide. No clocks were locked.

The measured binaries contained the complete 2,349,381-byte, NUL-terminated PTX payload targeting `sm_80`, SHA-256 `a8794bd41d6c668a2932a75a1667cae0be911e8d371d72b5d5be054556f7d772`. Independently recomputing FNV-1a from the source list and parameters in `build.rs` gave `spliff_ptx_abi_b91b58a11feffe49d5f758ea57ab4c48`. Additional kernels in a later checkout change that symbol.

Both [Unsloth shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M) passed the [pinned SHA-256 checks](unsloth_qwen4_35b_q4km.md#files-and-keys). Rebuilding the 2,004,776-byte catalog produced BLAKE3 `27519b97340198798ee90b05e67e065f96475b0c95066cca81ec1851af85b7cc`. The integer cache holds 32,359,055,360 weights. Each matrix is authenticated against `ud-moe.pub` before the timed runs. All 40 layers reside in HBM. The independent verifier reads public matrices from the cache and authenticates them again. Setup, weight upload, compilation and proof file I/O are outside the reported inference and opening times.

## How to reproduce

Use a Linux CUDA VM with an Ampere or newer GPU, a Rust toolchain with `wasm32-unknown-unknown`, CUDA tools, CMake, Node, Python 3.11+ and the Python `nvidia-ml-py` package. Run in a fresh output directory or use new output names. These commands assume the repository root as the working directory.

```sh
b=benchmarks/e2e
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
export RAYON_NUM_THREADS=8 SPLIFF_CUDA_B4=imma
python3 "$b/unsloth_download.py" model --jobs 12
cargo run --release --locked -p spliff-apps --example unsloth -- setup model
cargo run --release --locked -p spliff-apps --example qwen4_integer_cache -- model cache.bin
cargo build --release --locked -p spliff-cuda --features spliff-apps \
  --example co_inference_cuda --example qwen4_receipt
cargo test --release --locked -p spliff-cuda --features spliff-apps --lib dense \
  -- --include-ignored --test-threads=1

rev=627e27c65c9c6aa9f737683cecba7d93dff4b99b
mkdir -p llama.cpp
curl -fsSL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$rev" | \
  tar xz -C llama.cpp --strip-components=1
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF
cmake --build llama.cpp/build --target llama-bench llama-batched-bench -j 9
python3 "$b/a100_gpu_qwen4_35b.py" native reference
python3 "$b/a100_gpu_qwen4_35b.py" parallel reference
dd if=model/UD-Q4_K_M/*00002-of-00002.gguf of=/dev/null bs=8M
python3 "$b/a100_gpu_qwen4_35b.py" native reference-warm
python3 "$b/a100_gpu_qwen4_35b.py" parallel reference-warm
python3 "$b/a100_gpu_qwen4_35b.py" stage final-dense

bin=target/release/examples/qwen4_receipt
"$bin" layout
export SPLIFF_FOLDED_TIMINGS=1
"$bin" prove cache.bin receipt-64 64 > seal64.log 2>&1
RAYON_NUM_THREADS=1 taskset -c 10 "$bin" verify cache.bin receipt-64 > verify64.log
RAYON_NUM_THREADS=2 taskset -c 7,8 "$bin" audit cache.bin receipt-64 > audit64.log
"$bin" sweep cache.bin receipt-final 1 > sweep.log 2>&1
RAYON_NUM_THREADS=1 taskset -c 11 "$bin" verify cache.bin receipt-final > verifyfinal.log
RAYON_NUM_THREADS=1 taskset -c 11 "$bin" audit cache.bin receipt-final >> verifyfinal.log
RUSTFLAGS="-C target-feature=+simd128 -C embed-bitcode=yes" \
  cargo rustc --release --locked -p spliff-apps --example qwen4_wasm \
  --target wasm32-unknown-unknown -- \
  -Clinker="$PWD/$b/co_inference_4096_ld.sh" -Clinker-flavor=wasm-ld
taskset -c 9 node --single-threaded "$b/qwen4_wasm.mjs" \
  target/wasm32-unknown-unknown/release/examples/qwen4_wasm.wasm \
  cache.bin receipt-final > wasmfinal.log
rustup toolchain install nightly-2026-12-31 --profile minimal --component rust-src
RUSTFLAGS='-C target-feature=+simd128 -C embed-bitcode=yes --cfg getrandom_backend="unsupported"' \
  cargo +nightly-2026-12-31 rustc -Zbuild-std=std,panic_abort --release \
  -p spliff-apps --example qwen4_wasm --target wasm64-unknown-unknown -- \
  -Clinker="$PWD/$b/co_inference_4096_ld.sh" -Clinker-flavor=wasm-ld
python3 -m pip install --target ./wasm-runtime wasmtime==51.0.0
PYTHONPATH=./wasm-runtime RAYON_NUM_THREADS=1 taskset -c 6 \
  python3 -u "$b/qwen4_memory64.py" \
  target/wasm64-unknown-unknown/release/examples/qwen4_wasm.wasm \
  cache.bin receipt-64 --trials 0 > wasm64.log
python3 "$b/a100_gpu_qwen4_35b.py" report . > results.csv
```

The memory64 build uses Rust 1.103.0-nightly (528ecff3e) for the experimental architecture. The `getrandom` setting applies only to the deterministic, verifier-only module. All proving runs use the native entropy provider. The smaller module ran under Node 22.23.5. Both loaders reject modules with imports before instantiation.

To repeat the supplemental graph checks, use the measured graph packet and its matching binaries in the results archive. The report command recognizes the optional `graph` subdirectory containing this packet, `prove.json` and the two reader logs.

```sh
RAYON_NUM_THREADS=1 taskset -c 10 graph/spliff2 zkml qwen4-full \
  --input model --prompt 9419 --profile compact --verify graph/proof \
  --statement graph/statement --tamper > graph/graph-native.json
taskset -c 8 node --single-threaded graph/qwen4_proof.mjs \
  graph/baseline.wasm model graph > graph/graph-wasm.txt
```
