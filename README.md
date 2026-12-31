# SPLIFF · v0.3.0

[Core paper (PDF)](paper/main.pdf) · [LaTeX](paper/main.tex) · [Lean proofs](lean/SpliffCore.lean) · [Rust workspace](Cargo.toml) · [All versions on Zenodo](https://doi.org/10.5281/zenodo.25770422)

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

## End-to-end measurements

The Rust host streams [SREL tables](srel/README.md) through a [common engine](crates/spliff-prover/src/lib.rs) across [CUDA](crates/spliff-cuda/README.md), [Vulkan](crates/spliff-vulkan/README.md), [Metal](crates/spliff-metal/README.md), [CPU](crates/spliff-cpu/README.md), and the [composite scheduler](benchmarks/composite/README.md).

| Measured end-to-end task | Result and boundary | Record |
| --- | --- | --- |
| Standalone direct verification, one SPL transfer on Ryzen AI 9 HX PRO 370 (`SPLF60` v2 `CompactZk`, prepared key, CPU affinity unrecorded) | 21,612 bytes (21.11 KiB), 0.157 ms native median, 0.489 ms zero-import Wasm SIMD128 median (556,419 B module) | [Verifier trials](paper/bench/verification.csv) |
| Standalone folded 65,536 SHA-256 block compressions (`needs_replay=false`, `columns=4`, `ZeroAbortZk`, Core i9-12900 + RX 6750 XT `cpu+vulkan`, 1 run) | 65,974.1 ms total prove, 172.21 KiB receipt, 42.2 ms standalone verify | [Standalone co-execution](benchmarks/e2e/all_silicon_coexecution.csv) |
| Unsloth Qwen4-35B-A3B UD-Q4_K_M, layer 0, one token, 16 CPU threads | 15.67 s proving, 372,724 proof bytes for stable top-eight routing and 27 integer projections. Floating-point transitions are checked separately. | [GGUF measurements and public inputs](benchmarks/e2e/unsloth_qwen4_35b_q4km.md) |
| Replay-bound 65,536 SHA-256 block compressions (Stage 1 + PM60 opening, excluding independent replay), RTX 3080 (`cuda`, 512 panels) | 386.1 ms median, 36.36 KiB replay-bound receipt | [Composite trials](benchmarks/composite/sha64k.csv) |
| Replay-bound 65,536 SHA-256 block compressions (171-panel compact layout, excluding independent replay) | Core i9-12900 + RX 6750 XT (`cpu+vulkan`) 472.2 ms; Ryzen AI 9 + Radeon 890M + XDNA 2 (`cpu+vulkan+xdna2`) 731.3 ms; 5-pair medians, 36.4 KiB receipts | [Compact composite trials](benchmarks/composite/sha64k-compact.csv) |

A SHA-256 row is one compression of a raw 64-byte block: no padding and no length, so its public output is not the SHA-256 digest of a message. The three SHA-256 rows above were measured on the table of [`srel/sha256.srel`](srel/sha256.srel), whose chaining value is a free private input. `spliff hashes sha256` now adds eight rows that fix it to the initial hash value; those rows have not been timed. [What each hash row proves](crates/spliff-apps/README.md#inputs-and-scope).

Sub-stage Stage-1 diagnostic breakdowns—including RTX 3080 kernel intervals across $K\in\{128,256,1{,}024\}$ ([CUDA profiles](crates/spliff-cuda/measurements/rtx3080-stage1.csv)), CPU table-width profiles for SLH-DSA, leanXMSS, ML-DSA-44, and RV64IM ([Application runs](paper/bench/applications.csv)), and the Sinter sBPFv3 arithmetic splice (`67,922` CU)—appear in Appendix B of the [core paper](paper/main.pdf).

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
