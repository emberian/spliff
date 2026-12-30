# SPLIFF — Short-Integer Positive-Cone Lattice Folding

[Paper (PDF)](paper/main.pdf) · [Zenodo, all versions](https://doi.org/10.5281/zenodo.25770422) · [Provers](prover/) · [Applications](apps/)

**For every integer $z$, the product $z(z-1)$ is nonnegative and vanishes exactly at 0 and 1.** SPLIFF proves batches of Boolean and bounded-integer computations from this one test.

* **Gates are affine rows.** The compiler expresses each gate as an affine integer form that must be a bit. Given bits $x,y$, requiring $x+y-2z$ to be a bit forces $z=x\land y$. No Boolean gate needs its own multiplication constraint.
* **Bitness is a Gram matrix.** Population counts of wordwise ANDs give the Gram matrix of the packed trace over the integers. On an Ampere GPU these are 1-bit tensor-core products.
* **An integer fold comes first.** Short integer challenges fold 256 executions into 18 columns, or 1,024 into 19. The quadratic sumcheck that follows runs over rows only.
* **Two compact openings.** A dual-CRT commitment with a cascade over $R_{36}$ produces the measured proofs. SPLIFF-PM60 keeps every layer in one ring modulo $2^{60}-399$ and needs no cross-field bridge.

The [paper](paper/main.pdf) separates the interactive argument, which has a knowledge-soundness proof, from the compact openings used in the benchmarks. **Extraction and hiding for the compact formats are open, and every application receipt below proves a narrower relation than the computation it accompanies.** Use public or synthetic test data.

## Machine-checked results

**Lean 4.37.1 checks the formal results in Table 6** with 0 `sorry` admissions and 0 external libraries. The four kernel audits at revision `05ab8b2` cover **8,597 theorem constants**, including private and generated declarations.

| Lean development | Source | Theorem constants |
|---|---|---:|
| [PositiveConeGram](lean/PositiveConeGram.lean) | [9 modules](lean/PositiveConeGram/) plus root, 22,009 lines | 2,811 |
| [Spliff](lean/SpliffCore.lean) | [19 modules](lean/Spliff/) plus root, 31,940 lines | 4,784 |
| [SolanaSlot](apps/solana-slot/lean/SolanaSlot.lean) | Slot predicates, evaluation rows and finality conditions | 310 |
| [ZkEvm](apps/evm-block/lean/RealOsakaZkEvm.lean) | Osaka tables, buses and verifier conditions | 692 |

[InteractiveRewinding.lean](lean/Spliff/InteractiveRewinding.lean) proves deterministic affine extraction (Theorem 2) and the interactive rewinding extractor with at most $K+1$ expected calls (Theorem 3). Two further modules are checked on top of that revision and stay outside the census:

* [SingleRingZeroBridge.lean](lean/Spliff/SingleRingZeroBridge.lean) checks the shared-block Theorem 3′ and a public-coin model of SPLIFF-PM60.
* [SinterVerifier.lean](lean/Spliff/SinterVerifier.lean) defines a pinned PM60 receipt reader and proves what its acceptance implies. [Sinter](https://github.com/emberian/sinter) compiles the module to a static x86-64 executable (108,413 B), an ARM64 library (149,824 B) and a WebAssembly module (196,557 B), none of which links a C runtime. See the [reader notes](prover/sinter-verifier/). The theorem concerns the Lean definitions, and nothing proves the emitted bytes. The binaries check transcript consistency against a pin. They do not check the eight fold relations or the circuit claim.

[Proof-carrying splices](prover/sinter-splice/) attach Lean certificates to PM60 multipliers for sBPF and to a native vector addition, with 72 named theorems. A settlement program built from them verified a small public opening in 67,922 compute units in the Agave runtime. It uses its own transcript and account format and was not deployed.

The [mechanization section](paper/sections/06_mechanization.tex) lists the assumptions and exclusions for each result. The kernel checks mathematical models. The native binaries, complete application semantics and end-to-end security of the experimental proof formats remain outside those guarantees.

## Measured proving and verification

For 65,536 private SHA-256 messages at $K=256$, the joint $R_{36}$ opening on the RTX 3080 achieved **328,333 compressions/s**. Across both arms, all 112 timed CUDA proofs were under **110.7 KiB**. SPLIFF had the lower median proving time in 32 of 32 paired comparisons with a FastBool-style baseline across the four devices. Trial ranges overlap in 13 of those pairs. In the archived raw front-end test at $K=256$ the baseline is faster.

| Record | SHA-256 proving median, 65,536 messages | Scope |
|---|---:|---|
| [RTX 3080, CUDA](prover/cuda-tensorcore/rtx3080.csv) | 199.60 ms | 112,720 B median proof, 55.61 ms standalone CPU verification |
| [RX 6750 XT, Vulkan](prover/linux-avx512-vulkan-xdna2/rx6750xt.csv) | 527.5 ms | Core i9-12900 host, wire revision 8 |
| [Radeon 890M, Vulkan](prover/linux-avx512-vulkan-xdna2/radeon890m.csv) | 1,925.4 ms | Integrated GPU on Ryzen AI 9 HX PRO 370 |
| [Zen 5, AVX-512](prover/linux-avx512-vulkan-xdna2/zen5-cpu.csv) | 2,488.6 ms | 24 CPU threads, no GPU |

Each entry uses seven warm trials at $K=256$. CUDA and Linux use different openings. The three Linux records produce proofs of 98,769 to 99,631 B and verify in 17.40 to 23.29 ms at the median. The public batch is separate from the proof. The [evaluation section](paper/sections/07_evaluation.tex) gives timing boundaries and the comparison with raw receipts.

**Lean-emitted descriptors.** A [second Ampere sweep](prover/cuda-tensorcore/rtx3080_compact.csv) runs descriptors and bit-sliced trace kernels that Lean emits from one source. Weighted additions shrink the SHA-256 descriptor from 27,648 to 20,272 bits and BLAKE3 from 18,944 to 15,472. At $K=1{,}024$, 65,536 SHA-256 compressions take 174.85 ms with the weighted descriptor against 232.65 ms with the standard one (24.8% less), and BLAKE3 takes 152.61 ms. The best weighted rate is 378,933 SHA-256 compressions/s. SPLIFF has the lower median in 26 of 28 pairs of this sweep. The baseline is faster for two 16,384-instance SHA-256 batches at $K=1{,}024$. This sweep uses a later opening and is not comparable with the table above.

The [streamed SHA-256 forest](prover/streaming-low-ram/results/sha-262144-spliff.json) covers 262,144 leaves. One M2 Max run took 342.215 s and 8,756.4 MiB peak prover RSS for a 227,567 B proof and a 32 B public digest. The verifier checked it without replay. The [smaller memory measurements](prover/streaming-low-ram/) cover trace and arithmetic checks alone.

## Applications

| Experiment | Evidence and scope |
|---|---|
| [RV64IM](apps/rv64im-zkvm/measurements.csv) | Four guests at 1M, 8M and 16M retired instructions on an RTX 3080. At 16,777,216 instructions the medians are 43.78 MHz on Fibonacci (383.23 ms), 33.52 MHz on SHA-256, 23.87 MHz on a guest with 8,388,600 multiply or divide instructions and 22.12 MHz on a RAM pointer chase (758.62 ms), including guest execution. Receipts are 104,567 to 115,632 B and verify in 74.15 to 93.08 ms on one Zen 5 core. The run histogram is public, and neither receipt format has a complete security proof. |
| [Signature aggregation](apps/pq-signatures/cuda/rtx3080.csv) | All-GPU batches on an RTX 3080: 64 SLH-DSA-SHA2-128s signatures in 1,411.2 ms, 1,408 leanXMSS signatures in 1,582.0 ms over BLAKE3 and 2,172.1 ms over SHA-256, at the median of five warm proofs. Proofs are 111,859 to 112,388 B and verify in 312.8 to 379.4 ms on one Zen 5 core without the signatures. The older [streamed Metal runs](apps/pq-signatures/) took 86 to 460 s each on a contended M2 Max and establish no hardware limit. |
| [Solana slots](apps/solana-slot/rtx3080.csv) | SLDGR v10 on RTX 3080 took 3,063.223 ms for slot 482653434 and 1,921.167 ms for 482658242, with median proofs of 135,336 B and 136,973 B. Timing starts after replay and packing. The verifier checks the signed ledger, BLS and packed rows. Full execution remains unproved. Only 482658242 has same-slot finality. |
| [Solana PM60 aggregate](apps/solana-slot/pm60-fast/rtx3080.csv) | A compact replay export of 50.9 and 34.7 MB feeds a resident PM60 opening that takes 239.093 and 187.762 ms. Receipts are 388,629 B and 393,079 B and verify in 9.29 to 12.51 ms on one core. **This receipt proves less than SLDGR.** Its reader authenticates the ledger, the certificates and aggregate sums, and verifies no row constraints. |
| [Ethereum Osaka](apps/evm-block/) | The [standalone files](apps/evm-block/proofs/) verify without replay. Block #26651203 has 281 transactions and a 110,859 B proof. Block #26652316 has 373 transactions and a 110,956 B proof. On an RTX 3080 host the end-to-end medians are 131.4 s and 195.8 s without witness scratch files. One Core i9-12900 core verifies them in 3.57 s and 4.57 s. Equivalence of the 19 tables to the Osaka specification remains open. |
| [SparkProve](apps/sparkprove-zkml/) | For eight prompt tokens and one greedy output on a synthetic INT4 MoE model, single-core `wasm32+simd128` verification of the 104,573 B packet took 86.286 ms at the median. The parameter estimates exclude the composed reduction. |
| [Qwen4 and JAX](apps/sglang-tpu-prove/) | The 40-layer `Qwen/Qwen4-35B-A3B` run skipped 96.875% of expert blocks. The `Q4TEXT02` shared-block fold checked 3,778,816 blocks with private data. A **separate two-layer fixture** produced a 98,026 B Q4TEXT proof. There is no standalone inference proof for the full checkpoint. |
| [Native INT4 on PM60](apps/sglang-tpu-prove/native-int4-pm60/) | A model commitment over native four-bit tensors has 878,551 blocks against 3,656,192. For one layer of 256 experts, a folded-vector opening takes 108.3 ms with a public schedule and 124.3 ms masked on Zen 5, with receipts of 42,744 to 42,776 B that verify in under 0.6 ms natively. A successful check does not establish 40-layer inference. |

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

Original project code and documentation use [AGPL-3.0-or-later](LICENSE). See [NOTICE](NOTICE) for third-party licenses and the [Zenodo record](https://doi.org/10.5281/zenodo.25770422) for the paper license.
