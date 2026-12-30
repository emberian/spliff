# SPLIFF — Short-Integer Positive-Cone Lattice Folding

[Paper (PDF)](paper/main.pdf) · [Release on Zenodo](https://doi.org/10.5281/zenodo.25770423) · [All versions](https://doi.org/10.5281/zenodo.25770422) · [Provers](prover/) · [Applications](apps/)

SPLIFF proves batches of Boolean and bounded-integer computations. For any integer $v$, the product $v(v-1)$ is nonnegative and vanishes exactly at 0 and 1. The compiler expresses each gate as an affine form that must be a bit. For example, given bits $x,y$, requiring $x+y-2z$ to be a bit forces $z=x\land y$. A single sum of these nonnegative products checks every form.

The prover uses population counts to compute the Gram matrix of the packed bits. A ternary projection checks for fractional openings before the prover folds 256 executions into 18 short integer columns, or 1,024 into 19. The [paper](paper/main.pdf) separates the interactive argument from the succinct openings used in the benchmarks.

## Machine-checked results

**Lean 4.37.1 checks 100% of the formal results in Table 6** with 0 `sorry` admissions, 0 external libraries and 0 paper-only proofs. The four kernel audits cover **8,260 theorem constants**, including private and generated declarations.

| Lean development | Source | Theorem constants |
|---|---|---:|
| [PositiveConeGram](lean/PositiveConeGram.lean) | [9 modules](lean/PositiveConeGram/) plus root, 22,009 lines | 2,811 |
| [Spliff](lean/SpliffCore.lean) | [19 modules](lean/Spliff/) plus root, 30,224 lines | 4,496 |
| [SolanaSlot](apps/solana-slot/lean/SolanaSlot.lean) | Slot predicates, evaluation rows and finality conditions | 310 |
| [ZkEvm](apps/evm-block/lean/RealOsakaZkEvm.lean) | Osaka tables, buses and verifier conditions | 643 |

[InteractiveRewinding.lean](lean/Spliff/InteractiveRewinding.lean) proves deterministic affine extraction (Theorem 2) and the interactive rewinding extractor with at most $K+1$ expected calls (Theorem 3). [Blake3.lean](lean/Spliff/Blake3.lean) covers a single root-block compression. [AdaptiveQrom.lean](lean/Spliff/AdaptiveQrom.lean) models unitary circuits over `ComplexQ`, DFMS measure-and-reprogram and Zhandry's compressed oracle. The final quantum random-oracle bound is conditional.

The [mechanization section](paper/sections/06_mechanization.tex) lists the assumptions and exclusions for each result. The kernel checks mathematical models. The native binaries, complete application semantics and end-to-end security of the experimental proof formats remain outside those guarantees. Use public or synthetic test data.

## Measured proving and verification

For 65,536 private SHA-256 messages at $K=256$, the joint $R_{36}$ opening on the RTX 3080 achieved **328,333 compressions/s**. Across both arms, all 112 timed CUDA proofs were under **110.7 KiB**. SPLIFF had the lower median proving time in all 32 paired comparisons with a FastBool-style baseline across the four devices.

| Record | SHA-256 proving median, 65,536 messages | Scope |
|---|---:|---|
| [RTX 3080, CUDA](prover/cuda-tensorcore/rtx3080.csv) | 199.60 ms | 112,720 B median proof, 55.61 ms standalone CPU verification |
| [RX 6750 XT, Vulkan](prover/linux-avx512-vulkan-xdna2/rx6750xt.csv) | 751.3 ms | Core i9-12900 host |
| [Radeon 890M, Vulkan](prover/linux-avx512-vulkan-xdna2/radeon890m.csv) | 2,595.9 ms | Integrated GPU on Ryzen AI 9 HX PRO 370 |
| [Zen 5, AVX-512](prover/linux-avx512-vulkan-xdna2/zen5-cpu.csv) | 3,373.4 ms | Twelve CPU threads |

Each entry uses seven warm trials at $K=256$. CUDA and Linux use different openings. The public batch is separate from the proof. [Tables 8–12](paper/sections/07_evaluation.tex) give timing boundaries and the comparison with raw receipts.

The [streamed SHA-256 forest](prover/streaming-low-ram/results/sha-262144-spliff.json) covers 262,144 leaves. One M2 Max run took 342.215 s and 8,756.4 MiB peak prover RSS for a 227,567 B proof and a 32 B public digest. The verifier checked it without replay. The [smaller memory measurements](prover/streaming-low-ram/) cover trace and arithmetic checks alone.

## Applications

| Experiment | Evidence and scope |
|---|---|
| [RV64IM](apps/rv64im-zkvm/measurements.csv) | Four guests retired 1,048,576 instructions each. RTX 3080 medians ranged from 72.26 to 110.67 ms including execution and file output. Fibonacci reached 14.51 million instructions/s with a 105,961 B median proof. |
| [Solana slots](apps/solana-slot/rtx3080.csv) | SLDGR v8 on RTX 3080 took 5,738.907 ms for slot 482653434 and 3,467.364 ms for 482658242, with median proofs of 192,365 B and 193,024 B. Timing starts after replay and packing. The verifier checks the signed ledger, BLS and packed rows. Full execution remains unproved. Only 482658242 has same-slot finality. |
| [Ethereum Osaka](apps/evm-block/) | The [standalone files](apps/evm-block/proofs/) verify without replay. Block #26651203 has 281 transactions and a 279,500 B proof. Block #26652316 has 373 transactions and a 279,737 B proof. The two proving processes took 317.94 s and 211.88 s after separate preparation runs. Equivalence of the 19 tables to the Osaka specification remains open. |
| [Signature aggregation](apps/pq-signatures/) | On M2 Max, 8 and 64 SLH-DSA-SHA2-128s signatures gave 146,588 B and 196,572 B proofs. Full 1,408-signature leanXMSS batches gave 198,229 B with BLAKE3 and 236,446 B with SHA-256. Each result is one synthetic run. |
| [SparkProve](apps/sparkprove-zkml/) | For eight prompt tokens and one greedy output on a synthetic INT4 MoE model, single-core `wasm32+simd128` verification took 95.5 ms (95.515 ms median) for 104,589 B (102.1 KiB). The reported parameter estimates are ≥137.8 post-quantum bits. They exclude the composed reduction. |
| [Qwen4 and JAX](apps/sglang-tpu-prove/) | The 40-layer `Qwen/Qwen4-35B-A3B` run skipped 96.875% of expert blocks. The `Q4TEXT02` shared-block fold checked 3,778,816 blocks with private data. A **separate two-layer fixture** produced a 98,026 B Q4TEXT proof with 87.8 ms median Wasm verification. There is no standalone inference proof for the full checkpoint. |

An archived arithmetic microbenchmark for the first Ethereum block processed **537,728 `Mul256` products in 0.379 s**, 64.2× the schoolbook throughput. Its receipt required replay. The two Osaka files above cover the block relation.

Further examples include [64-step TFHE blind rotation](apps/vfhe-blind-rotation/), [auction, flow and packing certificates](apps/certified-optimization/), [threshold delegation and 16 checkpoints](apps/homomorphic-delegation/), [SemVM contract regions](apps/semvm-contracts/) and [three- and seven-circuit DAGs](apps/heterogeneous-dag/).

## Reproduce the checks

Start in the parent directory of the checkout with Python 3.11+ and Lean via `elan`. The paper build also needs TeX Live with `latexmk` and BibTeX, Poppler and `qpdf`.

```sh
cd spliff
export PYTHONDONTWRITEBYTECODE=1
python3 -B scripts/test_packaging.py
(cd lean && lake build)
(cd paper && python3 -B measurements.py && python3 -B check_sources.py && python3 -B check_release.py)
```

The measurement script regenerates the tables from recorded runs. The source check audits the Lean declarations and re-emits the circuit descriptors. The release check builds the PDF twice and compares the layouts. See the [prover guide](prover/README.md) for hardware requirements and the [application guide](apps/README.md) for standalone checks and capture inputs.

## License

Original project code and documentation use [AGPL-3.0-or-later](LICENSE). See [NOTICE](NOTICE) for third-party licenses and the [Zenodo record](https://doi.org/10.5281/zenodo.25770423) for the paper license.
