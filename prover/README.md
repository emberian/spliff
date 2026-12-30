# Provers and proof formats

The [evaluation](../paper/sections/07_evaluation.tex) compares SPLIFF with a FastBool-style sumcheck on the same batches. SPLIFF forms the Gram matrix and folds 256 columns into 18 or 1,024 into 19. FastBool first performs a row-and-column sumcheck. Within each comparison the two arms share a statement and keys.

Choose the verifier shipped with the producer of a file. A common circuit or rank does not guarantee compatible transcripts, masks or terminal openings. The labels in [wire_domains.h](wire_domains.h) are protocol constants. The public batch is separate from the proof and contains 32 bytes per instance for the four batch benchmarks.

## Recorded hardware runs

| Backend | Workload and proof format | Records |
|---|---|---|
| [CUDA Tensor Cores](cuda-tensorcore/) | RTX 3080, dual-prime B4, four rank-20 maps and a joint `R_36` opening with three rank-27 leaves | [Seven warm proofs per case](cuda-tensorcore/rtx3080.csv) on Windows with CUDA 13.1 |
| [Linux Vulkan and AVX-512](linux-avx512-vulkan-xdna2/) | Compact v7, two rank-20 terminal columns. The CPU handles the final opening in both modes. | [RX 6750 XT](linux-avx512-vulkan-xdna2/rx6750xt.csv), [Radeon 890M](linux-avx512-vulkan-xdna2/radeon890m.csv), [Zen 5 CPU](linux-avx512-vulkan-xdna2/zen5-cpu.csv). [XDNA 2](linux-avx512-vulkan-xdna2/zen5-xdna2.csv) is historical. |
| [Apple Metal](apple-metal/) and [ablation](ablation/) | Metal 4 and CPU drivers for the shared [C++ library](libspliff/). The paired driver runs ZK-SPLIFF and ZK-FastBool. | The current smoke tests check acceptance and changes to files. [Paired timings](ablation/results/paired.md) use an earlier harness and parameters. |
| [Streaming SHA-256](streaming-low-ram/) | The Metal prover regenerates trace blocks from a private seed. The CPU verifier reads a digest and `SPLF` proof for a configured leaf count. | [262,144 leaves](streaming-low-ram/results/sha-262144-spliff.json), 227,567 B proof, 342.215 s wall time and 8,756.4 MiB peak prover RSS. |
| [JAX and TPU kernels](jax-tpu/) | Experimental MXU prover with a standalone CPU verifier and its own format. The unmasked sumcheck provides no zero-knowledge guarantee. | [Five warm trials per arm on a Tesla T4](jax-tpu/t4_mxu_results.csv). No TPU run is recorded. The separate kernel benchmarks omit the opening. |

The CUDA and Linux tables compare 16,384 and 65,536 SHA-256 messages, 65,536 SIMON-128 encryptions and 65,536 BLAKE3 blocks at both arities. The RTX 3080 reached 328,333 SHA-256 compressions/s at 65,536 messages and `K=256`. The CUDA reader uses the `spliff/r36/p61-prefix/v2` inner transcript. The Linux records use `b4-q36-v7`. The [extended tables](../paper/sections/B_tables.tex) give the host intervals and standalone verification results.

## Run the checks

Start each example at the repository root. The experiments use test data. Keep seeds and witness files private.

### Apple silicon

Use Xcode with Metal 4, C++20, Make and Python 3.11+. The [library](libspliff/include/spliff/zk_prover_verifier.hpp) supplies the prover and verifier. The drivers share [build rules](libspliff/driver.mk) and [Metal kernels](libspliff/kernels.metal).

```sh
make -C prover/apple-metal smoke
make -C prover/ablation smoke
make -C prover/streaming-low-ram test
```

Use `make -C prover/apple-metal reproduce TRIALS=4` or `make -C prover/ablation reproduce TRIALS=4` for the six-case matrices. The streaming test produces a 64-leaf proof. `make -C prover/streaming-low-ram test-epochs` checks the large trace and arithmetic without emitting a proof. For the full forest, follow the [large proof procedure](streaming-low-ram/README.md#complete-proof-measurement). Its opening retains data from every block.

### Linux

The x86-64 builds need a C++20 compiler, OpenMP and OpenSSL. The GPU build also needs the Vulkan SDK, `glslc` and `spirv-val`. Use the [run instructions](linux-avx512-vulkan-xdna2/README.md#build-and-reproduce) for device selection, thread placement and the seven-trial benchmark.

```sh
(cd prover/linux-avx512-vulkan-xdna2 && make -j4 compact-cpu && python3 -B crosscheck.py host)
(cd prover/linux-avx512-vulkan-xdna2 && make -j4 compact && make check check-wire THREADS=8)
```

### CUDA

The Ampere [staging script](cuda-tensorcore/ampere/stage.py) needs Python 3.12+ and Git history containing `7129425`. Stage a fresh directory and copy it to the GPU host.

```sh
stage=$(mktemp -d)
python3 -B prover/cuda-tensorcore/ampere/stage.py "$stage/ampere"
```

Run inside the staged directory with Visual Studio 2022 Community, LLVM with OpenMP and CUDA 13.1 in `cmd.exe`.

```bat
build.cmd
powershell -NoProfile -File bench.ps1 -Out results -Trials 7 -Verify 7
```

See [the Ampere procedure](cuda-tensorcore/README.md#reproduce) for independent host readers, transcript vectors and reporting.

### JAX

With JAX and NumPy installed, run the small proofs on both arms before the [accelerator sweep](jax-tpu/README.md#running). The optional native CPU kernels need C++17, OpenSSL and `pkg-config`.

```sh
python3 -B prover/jax-tpu/test_mxu_prover.py
(cd prover/jax-tpu && make && python3 -B test_cpu.py)
```

## Circuit evidence

The [circuit certificate](circuit-certificate/) compares 59,712 ordered rows for SHA-256, SIMON-128, BLAKE3 and an RV64IM arithmetic block. It checks the [Lean descriptors](cones/) against native circuit construction. Run `(cd prover/circuit-certificate && python3 -B certify_circuits.py)` for the reference checks. The [application guide](../apps/) explains which statements use separate circuits and openings.
