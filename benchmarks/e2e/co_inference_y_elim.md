# Shared down projections for Qwen4-35B-A3B

[Measured trials](co_inference_y_elim.csv) · [CUDA harness](../../crates/spliff-cuda/examples/co_inference_cuda.rs) · [Mac harness](../../crates/spliff-cli/examples/co_inference_m2.rs)

**4,096 inputs through all 40 integer MoE layers took 4.068 s on the A100 and 38.022 s on the M2 Max.** Both runs include forward inference, local Stage 1 and the two-sided checks. One token here is one independent 2,048-byte input. These rates exclude attention, KV state, sampling and the private opening. They measure the integer projections of the [pinned UD-Q4_K_M model](unsloth_qwen4_35b_q4km.md).

| Device and layout | Stage 1, s | Local checks, s | Wall, s | Wall tok/s |
|---|---:|---:|---:|---:|
| A100, full calls in this build | 5.199 | 5.825 | 6.160 | 664.98 |
| A100, shared down | 3.189 | 3.738 | 4.068 | **1,006.97** |
| M2 Max, previous full calls | 65.390 | 76.586 | 128.741 | 31.82 |
| M2 Max, shared down | 36.087 | 43.183 | 38.022 | **107.73** |

The A100 figures are medians of trials 1 through 5 after a warm-up. The Mac figures for the new layout are medians of three complete runs. Columns are summarized independently. The Mac overlaps work across layers, so the sum of local intervals can exceed wall time.

## A100

The reduced run was **1.51×** as fast as the full layout in the same executable and **1.79×** the [562.36 tok/s historical trial](colab_gpu_qwen4_35b.csv) (per-table cleanup, trial 4). The later [616.43 tok/s median](colab_gpu_qwen4_35b.md) used per-rollout cleanup. The improvement over that median is **1.63×**. Both paths here share the faster handling of public zero padding and parallel reductions of the router and shared bucket.

| Median over 40 layers, ms | Full | Shared down |
|---|---:|---:|
| Forward | 304.78 | 299.05 |
| Device packing | 31.83 | 18.25 |
| IMMA B4 | 3,152.75 | 1,753.01 |
| Gram and Bin1 | 990.90 | 526.43 |
| Stage 1 fold | 294.69 | 169.27 |
| Two-sided checks | 628.02 | 549.19 |
| Weight projection | 169.13 | 163.82 |
| Collapse | 131.37 | 100.02 |

Device intervals are nested in the stage and check clocks. Local checks sum those two clocks. Wall also includes setup of the table plans, forward work and device cleanup. Both the IMMA and tiled CUDA packers matched the ordinary plane writer on complete B4 images, Bin1, Gram and Z, including partial panels. The reduced forward path matched the original mixtures before clipping and every next input in all 40 layers at both batch sizes. The full root matched both earlier sweeps. The compact root matched the run before the stack and reduction optimizations. At **65 inputs**, the compact path fell from 57.59 to 53.99 tok/s. At this size the additional table costs more than the narrower rows save. The original layout remains the default.

The device was an A100-SXM4-40GB on driver 580.82.07 with SM 8.0 PTX. The two layouts ran in one process with the same authenticated 32,359,055,360-byte bank resident in HBM. Loading and authentication took 102.742 s outside the trials. Process peak RSS was 1,009,284 KiB. Device usage sampled every 200 ms peaked at 33,249 MiB. The GPU was reserved for this sweep. Other workloads shared the host CPU and storage.

## M2 Max

The comparison uses the [real4 run](co_inference_m2.md) with four CPU panel workers as the historical reference. That run achieved 53.48 tok/s in local checks alone. The 40.312 s Metal B4 interval belongs to a separate run with zero CPU panel workers. The new run used zero CPU panel workers, ten Rayon threads, an isolated six-thread forward pool and the native Metal queue. Its local rate was **94.85 tok/s**. The wall comparison includes scheduling and weight preparation changes as well as the new algebra.

The three wall rates were 113.93, 102.54 and 107.73 tok/s. Median wall throughput improved **3.39×** and median local throughput improved **1.77×** over the corresponding historical rates. Median intervals were 6.536 s for cache reads plus router products, 13.361 s for expert forward work, 1.854 s for weight projection and 3.864 s for collapse. The 8.811 s pack interval is part of Stage 1. All 40 layer digests agreed across the three runs and a separate three-run composite queue check. The minimum and maximum routed bucket counts matched the historical run at every layer.

A separate instrumented pass took 37.465 s end to end. The summed Metal B4 intervals fell from **40.312 s to 25.364 s**. Gram and Bin1 accounted for 10.417 s and the panel fold for 1.065 s. These GPU command-buffer intervals can overlap. The profile is excluded from the three-trial median. A separate one-layer check of the K = 1,024 resident schedule passed with all 44 panels. The original full-width harness also reproduced the historical first-layer digest.

The 96 GiB Mac ran macOS 27.2.1 with Rust 1.98.0-nightly (91fe22da8). The final three-trial process peaked at 3,233,153,024 bytes RSS (3.01 GiB). The system swap-out counter was unchanged during the three-trial run and the separate profile. The shared host already had swap in use, and its counter did rise during earlier development runs.

The harness decoded and transposed the pinned weights once into an unlinked, file-backed cache in 58.528 s. Each timed run streams the prepared layers in order, with at most two live layers. The file system can reclaim clean pages. Reads and the router product stay inside the measured interval. The untimed forward comparison reconstructs each mixture in the original ordered loop using materialized down rows. The measured path accumulates the same products directly by token. While Metal binds one layer, the CPU checks the preceding layer, releases its weights and prepares the next input. The dense queue admits up to four grids when their combined input buffers fit the previous 32 MiB budget.

The two platforms retain their historical inputs and transitions. CUDA uses the BLAKE3 input sequence and saturates the mixture divided by 256. The Mac uses its seed-zero byte fixture and saturates the prior input plus the mixture divided by 512. Compare each platform to its own control. The Mac uses K = 128 for the fast panel schedule, including 288 grouped panels, 16 packed router panels and 32 mixture panels per layer. The optional `y-elim-resident` mode uses K = 1,024 and a different transcript.

## What the tables commit

Every width below includes the 192-wire prefix and a 64-bit header. The ranked and mixed headers carry the eight winner IDs. The call header identifies the token, rank and expert.

| Table | Rows per layer | Original wires per row | Reduced wires per row | CUDA panels at K = 1,024 |
|---|---:|---:|---:|---:|
| Router | 4,096 | 22,784 | 23,296 | 4 |
| Calls | 36,864 | 94,464 | 45,312 | 36 |
| Mixed | 4,096 | absent | 57,600 | 4 |

Each [call](../../crates/spliff-apps/src/co_inference/dense.rs) keeps 2,048 input bytes, 512 hidden bytes and the 1,024 signed i24 gate and up values. This is **2.085× narrower**. Counting all three tables, physical bits per token per layer fall from 872,960 to 488,704, a **44.02% reduction**. The [CUDA down kernel](../../crates/spliff-cuda/kernels/moe.cuh) adds its integer products directly to Mixed. The maximum absolute sum is bounded by 12 × 512 × 128 × 31 = 24,379,392, safely inside signed i28. A saturated byte and an eight-bit remainder would lose overflow information.

The [router codec](../../crates/spliff-apps/src/co_inference/dense/mixture.rs) keeps signed i24 anchors for ranks zero and seven. Each other winner compares with its predecessor. Each loser compares with the cutoff, in increasing loser ID order. Subtract one from the difference when the higher-ranked ID is larger. This enforces ascending IDs on ties. The two anchors and 255 unsigned i25 margins use 6,423 bits, padded to 6,656. They replace 12,519 bits in a scores-plus-margins representation. The older local benchmark only carried scores, so its router was slightly smaller.

## Binding the token fold

A token occurs once per selected expert. It can occur multiple times in a physical panel because the stable sort places adjacent experts together. The implementation keeps Stage 1 unchanged and draws a fresh 18-coordinate short vector per token after all three table roots. The gate/up check uses independent call masks and checks each expert separately. For down, each call gathers the mask by its public token ID. All experts use the same output vector R. The shared term carries weight four. The check is

$$
\sum_e (R W_{d,e}) \sum_{(t,r)\in e} w_r h_{t,r} \beta_t^\top
= R \sum_t M_t \beta_t^\top .
$$

For a fixed nonzero projected discrepancy, conditioning on the other tokens leaves at most one valid value out of 255 in each independent lane. The resulting bound for this fold is $255^{-18} \approx 2^{-143.90}$. It does not establish an end-to-end security level.

The timed checks use the same immutable arrays as the commitment writers. The identity A(Wβ) = Cβ holds for one committed matrix C = AW. The resident B4 implementation stacks several panels into one column image. One multiplier on that image applies to every panel at that column index. Distinct token masks across the stack do not follow from that equation. A separate bounded opening would also need its own verification. The local benchmarks issue no such proof.

For a linked opening, [SharedDown](../../crates/spliff-apps/src/co_inference/qwen4/projection.rs) authenticates the active down matrices and transposes the challenge onto 512 signed hidden ports and 2,048 signed mixture ports. The existing projected PM60 verifier opens these on the same witness as the public links. The pinned two-input test verifies the layer-zero proof, rejects a different layer and rejects a changed hidden byte with the public mixtures held fixed. It checks the linear mixture relation only. The existing full Qwen receipt still uses its original router, activation and output constraints. No 4,096-input standalone receipt is claimed.

## Reproduction

Use an empty model directory or the previously authenticated shards and catalog. The Mac needs about 31 GiB of temporary storage in addition to the model. The A100 run uses the same integer cache as the original benchmark.

```sh
export CARGO_PROFILE_RELEASE_LTO=off RAYON_NUM_THREADS=10
python3 -B benchmarks/e2e/unsloth_download.py model --jobs 9
cargo run --locked --release -p spliff-apps --example unsloth -- setup model
QWEN_GGUF="$PWD/model" cargo test --locked --release -p spliff-apps --lib \
  -- --include-ignored --test-threads=1 co_inference::dense shared_down_projected_opening
```

On macOS with Metal 4 and Accelerate, run

```sh
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --locked --release -p spliff-cli --example co_inference_m2
SPLIFF_M2_TRIALS=3 /usr/bin/time -l target/release/examples/co_inference_m2 \
  40 0 y-elim "$PWD/model" > layers.csv 2> mac.log
SPLIFF_M2_TRIALS=1 SPLIFF_METAL_TIMINGS=1 /usr/bin/time -l target/release/examples/co_inference_m2 \
  40 0 y-elim "$PWD/model" > profiled.csv 2> profiled.log
```

On Linux with CUDA and an Ampere GPU, run

```sh
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 RAYON_NUM_THREADS=8
cargo run --locked --release -p spliff-apps --example qwen4_integer_cache -- model cache.bin
cargo build --locked --release -p spliff-cuda --features spliff-apps --example co_inference_cuda
for backend in imma tiled; do
  SPLIFF_CUDA_B4="$backend" cargo test --locked --release -p spliff-cuda \
    --features spliff-apps --lib dense -- --include-ignored --test-threads=1
done
SPLIFF_CUDA_TIMINGS=1 SPLIFF_CUDA_B4=imma target/release/examples/co_inference_cuda \
  cache.bin 5 4096,65 compare > gpu.csv 2> cuda.log
```

Combine the logs and check for transcript drift with

```sh
python3 benchmarks/e2e/co_inference_y_elim.py --cuda gpu.csv \
  --mac layers.csv mac.log --profile profiled.csv profiled.log > trials.csv
```

The CSV stores one row per 40-layer run. CUDA pack, B4, Gram/Bin1 and fold times use device events. Stage traffic excludes forward copies. The Mac wall clock comes from the trial log. Mac stage and check times sum the corresponding 40 layer fields, including overlapping pack worker time inside Stage 1. The separate profile sums 1,680 GPU intervals for each of B4, Gram/Bin1 and fold. Mac check time adds weight projection and collapse, and local time also includes routing, preparation and Stage 1. The Mac root is SHA-256 of the concatenated 40 raw stage digests in layer order. Output is BLAKE3 of the final byte vector. Blank fields were not measured.
