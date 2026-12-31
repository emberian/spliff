# SPLIFF · v0.3.1

[Core paper (PDF)](paper/main.pdf) · [LaTeX](paper/main.tex) · [Lean proofs](lean/SpliffCore.lean) · [Rust workspace](Cargo.toml) · [All versions on Zenodo](https://doi.org/10.5281/zenodo.25770422)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/overview-dark.svg">
  <img src="docs/overview-light.svg" alt="SPLIFF verifies a direct token-transfer proof of 21.1 KiB in 157 microseconds on one CPU core. On one Radeon RX 6750 XT it proves 65,536 SHA-256 compressions in 2.0 s and a 15.1-million-instruction RV64IM rollup in 0.90 s. The tables below give every number." width="100%">
</picture>

SPLIFF is a lattice-based interactive folding and opening argument for Boolean and bounded-integer arithmetic circuits. Over the integers $\mathbb{Z}$, $z(z-1)$ is nonnegative and vanishes if and only if $z\in\{0,1\}$, so a column of $N$ wires is Boolean if and only if $v^\mathsf{T}v = \mathbf{1}^\mathsf{T}v$. Packing $K$ executions side by side and committing to their integer Gram matrix $G = V^\mathsf{T}V$ before folding removes the execution index from the Gram sumcheck.

* **Integer bit gates and linear ports.** On certified bits $a,b$, requiring $a+b-2z\in\{0,1\}$ determines both $z=a\land b$ and $a\oplus b$. Eight linear byte-carry equations certify 64-bit addition, and one linear equation $\sum_v e_v = 1$ certifies one-hot addressing and one-chunk public ROM reads without modular ambiguity.
* **Coupled Gram folding with linear uniqueness loss.** With $K=1{,}024$ columns, $\tau=18$ combinations over $\{-127,\dots,127\}$, and $R=256$ independent dense $\mathrm{Bin}_1$ projection rows, the statistical terms in the extraction bound sum to less than $2^{-133}$. The interactive extractor uses at most $K+1$ expected prover calls; the Module-SIS uniqueness reduction uses at most $2(K+1)$ expected calls and enters the error bound linearly.
* **Single-ring opening, collaborative proving (`co-SPLIFF`), and recursive verification of direct receipts.** The splitting cyclotomic ring $R_{60}=\mathbb{F}_{P_{60}}[X]/(X^{64}+1)\cong \mathbb{K}^8$ ($P_{60}=2^{60}-399$) unifies row-only sumcheck, three minimal constant-term projections ($<2^{-179}$), uniform $|c_i|\le 31$ mod-4 zero-knowledge openings (`CompactZk`, `ZeroAbortZk`, `StatisticalLhlZk72`), three-party `REP3` collaborative proving with local column folding and a bounded response, and an in-circuit verifier for direct one-column receipts whose fixed-key matrix check uses no multiplication gate.

## Run a standalone proof

Build the unified Rust workspace from the repository root. The example proves and verifies a standalone SPL transfer directly from the encoded relation and public statement:

```sh
cargo build --release -p spliff-cli --bin spliff
demo=$(mktemp -d)
target/release/spliff contract spl --rows 1 \
  --srel "$demo/transfer.srel" --statement "$demo/input.bin" --out "$demo/proof.bin"
target/release/spliff verify "$demo/transfer.srel" "$demo/input.bin" "$demo/proof.bin"
```

`VerifierKey::verify` verifies standalone direct (`columns = 1`) and standalone folded (`columns = 3, 5`) `SPLF60` v2 receipts from the relation and statement alone. Replay-bound composite receipts require an independently computed `FoldBinding` (`--replay`), and explicit `SPLL60` link receipts are for public fixtures only. Direct and folded standalone receipts mask intermediate messages. Use `verify_hiding` to check a receipt against the requested profile. Replay receipts expose a hash of unblinded images. See [verification modes](crates/spliff-verify/README.md), [link messages](crates/spliff-verify/LINKS.md), and [terminal profiles](crates/spliff-verify/TERMINAL.md).

## co-SPLIFF

Run `target/release/spliff cospliff simon128` for a direct three-party tag-5 receipt covering all 68 rounds of SIMON128/128. For the wider BLAKE3 transfer trace, `cospliff shielded` returns the shares privately to the input owner for folded proving. Both accept `--srel`, `--statement` and `--out` for independent verification. The separate `cospliff gram1024` experiment keeps the Gram triangle shared and folds to 18 columns.

Use synthetic inputs only. Participants learn aggregate images. The full retry transcript lacks an end-to-end zero-knowledge guarantee. See the [experiment and scope](benchmarks/e2e/co_spliff.md).

## Performance

Every proof below is a standalone `SPLF60` v2 receipt with a masked transcript, accepted by a verifier that needs only the relation and the public statement. [Proof coverage](lean/ProofCoverage.md) lists what is machine-checked about the argument and what is still open.

**Proving** on one Radeon RX 6750 XT with a Core i9-12900 (six threads), at commit `8883270`. Each row is one proof and the median of three fresh processes. [Samples and conditions](benchmarks/e2e/rx6750xt_standalone.md).

| One proof of | Prove | Rate | Proof | Peak host memory |
| --- | ---: | ---: | ---: | ---: |
| 65,536 SHA-256 compressions | **2.00 s** | 32,700 /s | 351 KiB | 669 MiB |
| 65,536 BLAKE3 hashes | **1.73 s** | 37,800 /s | 351 KiB | 648 MiB |
| 65,536 Keccak-f[1600] permutations | **6.87 s** | 9,530 /s | 356 KiB | 1.27 GiB |
| 256 ML-DSA-44 signatures | **2.54 s** | 101 /s | 514 KiB | 923 MiB |
| 1,408 leanXMSS signatures (BLAKE3) | **7.82 s** | 180 /s | 404 KiB | 1.36 GiB |
| 64 SLH-DSA-SHA2-128s signatures | **8.40 s** | 7.6 /s | 441 KiB | 1.42 GiB |
| 256 Ed25519 signatures | **3.95 s** | 65 /s | 396 KiB | 1.14 GiB |
| 8 secp256k1 ECDSA signatures | **1.08 s** | 7.4 /s | 412 KiB | 530 MiB |
| 1 WebAuthn P-256 passkey assertion | **0.81 s** | | 391 KiB | 502 MiB |
| BLS12-381 quorum certificate over a 644-key registry | **1.82 s** | | 399 KiB | 734 MiB |
| RV64IM rollup, 1,024 blocks, 15.1 million instructions | **0.90 s** | 16.7 MHz | 359 KiB | 568 MiB |

**Verifying** one direct proof of an SPL token transfer on one core of a Ryzen AI 9 HX PRO 370, median of 200 calls with a prepared key. [Trials](paper/bench/verification.csv).

| Profile | Proof | Native | Wasm SIMD128, zero imports |
| --- | ---: | ---: | ---: |
| `CompactZk` | 21.1 KiB | **157 µs** | 0.49 ms |
| `ZeroAbortZk` | 22.6 KiB | **159 µs** | 0.52 ms |
| `StatisticalLhlZk` (no MLWE assumption) | 32.5 KiB | **211 µs** | 0.74 ms |

What the rows prove: a SHA-256 row is one compression of a raw 64-byte block from the initial hash value, with no padding and no length, so its public output is not the digest of a message. A Keccak row is one permutation. The rollup is a block-compiled guest. The general RV64IM retirement relation, which decodes every instruction, is measured [separately](benchmarks/e2e/rx6750xt_rv64im.md). The [applications guide](crates/spliff-apps/README.md#inputs-and-scope) gives the statement of every workload.

The Rust host streams [SREL tables](srel/README.md) through a [common engine](crates/spliff-prover/src/lib.rs) across [CUDA](crates/spliff-cuda/README.md), [Vulkan](crates/spliff-vulkan/README.md), [Metal](crates/spliff-metal/README.md), [CPU](crates/spliff-cpu/README.md), and the [composite scheduler](benchmarks/composite/README.md). Further records: [RTX 3080 stage timings](benchmarks/e2e/rtx3080_stage2.md), [full Qwen4-35B-A3B greedy generation](benchmarks/e2e/qwen4_35b_full_graph.md), [Solana slot proofs](benchmarks/e2e/solana_fullstack_v03.md), [direct recursion](benchmarks/e2e/recursion_v03.md), and the [benchmark index](benchmarks/e2e/README.md). Section 8 of the [core paper](paper/main.pdf) sets these beside the published results of other systems, and Appendix B has the Sinter sBPFv3 arithmetic splice (`67,922` CU).

## Machine-checked proofs and reproduction

[PositiveConeGram](lean/PositiveConeGram.lean) and [SpliffCore](lean/SpliffCore.lean) use standard-library Lean 4.37.1. Their build audits the transitive axioms of every theorem. Section 6 summarizes the formal results, Appendix A indexes the declarations, and [proof coverage](lean/ProofCoverage.md) tracks the connections to the implementation.

| Result family | Lean source |
| --- | --- |
| Coupled Gram bound, tight $2\times 2$ bound, and Ex. 1--7 | [SchwartzZippel](lean/PositiveConeGram/SchwartzZippel.lean) and [Falsifiers](lean/PositiveConeGram/Falsifiers.lean) |
| Deterministic affine extraction, Wald linear uniqueness, and Theorem 3 | [InteractiveRewinding](lean/Spliff/InteractiveRewinding.lean) |
| Integer ports, B4-to-$P_{60}$ lift, 3-ring ties, Kronecker clearing, 2-col hop, $\ell_2$ unit, and linked v0.3 | [UnifiedProtocol](lean/Spliff/UnifiedProtocol.lean) |
| Guard bounds and counterexamples (Ex. 8--13, incl. Rademacher tensor blindspot) | [DesignLaws](lean/Spliff/DesignLaws.lean) |
| CLT-free $\mathrm{Bin}_1$ lower tail, all-$\mathrm{Bin}_1$ tensor clearing, Q63 IRS TV transfer, and byte-aligned framed transcripts | [ConfidenceTheorems](lean/Spliff/ConfidenceTheorems.lean) |
| Shared-block Theorem $3'$, $R_{60}$ splitting, and PM60 extraction model | [SingleRingZeroBridge](lean/Spliff/SingleRingZeroBridge.lean) |
| Libra/MLWE/IRS/LHL zero knowledge and adaptive QROM (with Liu rotation and Chen sparse hash) | [ZeroKnowledge](lean/Spliff/ZeroKnowledge.lean) and [AdaptiveQrom](lean/Spliff/AdaptiveQrom.lean) |
| Three-party `REP3` collaborative proving (`co-SPLIFF`) and 2-col 92-ring statistical LHL | [CoSpliff](lean/Spliff/CoSpliff.lean) |
| Recursion circuit gadgets (no-wrap rows, quotient and carry checks, 20-bit digit matrix, norm), 16-pt NTT `Slot8`, and the non-binding of decider-only norm-reset accumulation | [Recursion](lean/Spliff/Recursion.lean) |

Install Lean via `elan`. Building and auditing the paper requires Python 3.11+, TeX Live (`latexmk`, `pdflatex`, `bibtex`), Poppler, and `qpdf`:

```sh
make quickstart
make paper
python3 scripts/hygiene_audit.py --v03-strict
```

`make paper` regenerates the tables, checks the declaration index and theorem axioms, and compares the BibTeX and standalone [Hexagon](paper/hexagon_meta.json) builds. The checker prints the current declaration and theorem counts. Run `python3 -B paper/check_sources.py --audit --lean-only` to also compare emitted relations and replay Rust receipt fixtures in Lean.

## License

Original project code and documentation use [AGPL-3.0-or-later](LICENSE). See [NOTICE](NOTICE) for third-party licenses. The [paper](paper/main.pdf) is CC BY 4.0.
