# SPLIFF — Short-Integer Positive-Cone Lattice Folding

**SPLIFF** folds batches of Boolean, arithmetic carry-skip, lookup, and optimization gates by lifting constraints to the non-negative integer cone $b(x) = x(x - 1) \ge 0$ over $\mathbb{Z}$ and pairing high-arity (`K = 256 -> 18`, `K = 1,024 -> 18/19`) `INT8` matrix folding with pre-fold ternary (`{-1, 0, +1}`) modular projections and Bézout centered lifts under Module-SIS.

Because $x(x - 1)$ vanishes on $\{0, 1\}$ and is strictly positive ($\ge +2$) on every other integer, gate errors **cannot go negative and cannot cancel across wires** — eliminating the 25–30 sequential extension-field gate sumcheck rounds that dominate conventional binary and lattice SNARK provers and reducing nonlinear gate proving to **1-bit bitwise `popcount` and integer/Tensor-Core matrix multiplication**.

- **Manuscript (29 pages):** [`paper/main.pdf`](paper/main.pdf) · LaTeX sources in [`paper/`](paper/)
- **Lean 4.37.1 Formalization (`16,548` LOC, `0 sorry`, `0` Mathlib):** [`lean/PositiveConeGram.lean`](lean/PositiveConeGram.lean) (`8` modules, `237` explicit public theorems, `2,349` kernel-audited theorem constants)
- **Native Hardware Provers (`CPU · Metal 4 · CUDA · Vulkan 1.4 · AVX-512 · AMD XDNA 2 NPU`):** [`prover/`](prover/)
- **Full System Benchmarks & Applications:** [`apps/`](apps/)

---

## Why SPLIFF Works (In 4 Lines)

1. **Non-Negative Integer Cones ($\mathbb{Z}$):** Compile topological `AND` ($x + y - 2z \in \{0, 1\}$), virtual `0`-bit `NOT`/affine wires, `1`-row full adders, `2`-row `5`-input `SHA-256` carry-skip adders ($u = s - 2l - 4h \implies h \in \{0, 1\}$ for free), `2D` $\sqrt{N}$ static lookup tables $\Lambda(r, c) \ge 0$, and KKT/Chvátal–Gomory optimization cones into an affine integer expansion $V = L W + B P + c \mathbf{1}^\top$. Over $\mathbb{Z}$, $\sum_i V_i(V_i - 1) = 0 \iff V \in \{0, 1\}^N$.
2. **The Fraction Trap ($x = \tfrac{1}{2}$) & Ternary Projection Cure:** Over $\mathbb{Q}$, $w = (\tfrac{1}{2}, \tfrac{1}{2}, \tfrac{1}{2}, \tfrac{3}{2})$ satisfies $\|w\|_2^2 = 3 = \mathbf{1}^\top w$ (`0` cone energy!). Before folding, SPLIFF projects $W$ through a transcript-derived `{-1, 0, +1}` map $J$: switching any coordinate between `0` and `±1` shifts any reduced fraction $u/d \bmod q$ ($2 \le d \le 254$) by $\approx q/d$, clearing denominators over $\mathbb{Z}$ with **100% CLT-free probability $\ge 1 - 2^{-256}$**.
3. **1-Round Packed-Popcount Gram Fold (`256 -> 18` Columns):** Compute $G = V^\top V$ via 1-bit `popcount(v_a & v_b)` (`0.81 ms` on a Tesla T4 for `453M` bits; `3.26 ms` on M2 Max Metal 4), fold $W' = W \mathcal{A}$ with symmetric `INT8` weights $\mathcal{A} \in [-127, 127]^{256 \times 18}$ (`< 2^{-135.89}` coupled symmetric zero-test error), and check $\mathbf{1}^\top V' = \mathrm{diag}(G)^\top \mathcal{A}$ and $(V')^\top V' = \mathcal{A}^\top G \mathcal{A}$ over exact integers (eliminating $\|L\|_{\mathrm{op}}$ fan-out from $\bmod q$ wraparound bounds).
4. **Constant-Memory Streaming & Homomorphic Composition:** Every equation splits additively across `1 MiB` (`32,768`-row) horizontal tiles, allowing [`prover/streaming-low-ram`](prover/streaming-low-ram) to stream **`7.25 billion` committed gate-bits (`262,144` `SHA-256`s) in `38.81 MiB` physical footprint (`46.31 MiB` peak RSS)**.

---

## Measured Cross-Silicon & Application Highlights

*(All timings below are measured end-to-end wall-clock runs verified by standalone zero-GPU verifier processes; see [`paper/main.pdf`](paper/main.pdf) for full methodology, raw-leaf vs. two-tier outer-opening accounting, and matched `FastBool` / `DirectBatch` ablations.)*

| Workload | Platform & Engine | Measured Result | Notes / Comparison |
|---|---|---|---|
| **Batch `SHA-256` / `BLAKE3` / `SIMON-128`** (`65,536`) | **NVIDIA Tesla T4** (`70W`, CUDA LUT-B4 + 1b `BMMA`) | **`414,620` SHA/s · `592,630` BLAKE3/s · `1,244,251` SIMON/s** | `40.34 ms` at `16K` SHA (`0.81 ms` `256×256` Gram) |
| **Batch `SHA-256` / `SIMON-128`** (`16K` / `64K`) | **Apple M2 Max** (`38c` Metal 4 `compact8` + AMX) | **`151,707` SHA/s · `457,450` SIMON/s** | Byte-for-byte identical proof digest across Apple & AMD |
| **Batch `SHA-256` / `SIMON-128`** (`16K` / `64K`) | **AMD Ryzen AI 9 HX PRO 370** (`Radeon 890M` Vulkan 1.4 ∥ `24t Zen 5` `AVX-512` + **`32-core XDNA 2 NPU`**) | **`62,628` SHA/s · `206,879` SIMON/s** (`1.11 ms` NPU binary Gram tile) | Overlaps CPU `VPOPCNTQ` Gram behind GPU `B4`; NPU matches M2 Max SHA-256 digest `fcf3edf0…` |
| **NIST `FIPS-205` `SLH-DSA-SHA2-128s`** (`64` sigs, `7.54B` bits) | **Apple M2 Max** ([`apps/pq-signatures`](apps/pq-signatures)) | **`24.57` med / `26.07 sig/s` best** (`82.0 KiB` 2-tier Kestrel-Tucked) | **`14.3×` faster** than `Binary Jolt` on 18t M5 Max (`1.82 sig/s`, `417 KiB`); **`690–723 sig/s`** on `leanXMSS-BLAKE3` |
| **Whole Ethereum Mainnet Block** (`#26651203`, `59.94 MGas`, `281` txs) | **Apple M2 Max** ([`apps/evm-block`](apps/evm-block), base-$2^{16}$ poly-carry `Mul256`) | **`4.773 s` pure prove (`6.850 s` cold incl. replay, `12.56 MGas/s`)** | `537,728` `Mul256`s in **`0.379 s`** (`64.2×` over schoolbook); replay-assisted transition check |
| **Whole 5-ELF Mainnet Solana Slot** (`512` txs, `2.23M` sBPF insts) | **Apple M2 Max** ([`apps/solana-slot`](apps/solana-slot): Raydium, Orca, Token-2022, SPL, Market) | **`349.87 ms` best / `398.03 ms` warm median** (`698,784` standalone SPL tx/s) | `512/512` `LiteSVM` parity incl. `216` CPIs & `40` reverts |
| **`ConeProve` Quantized MoE zkML** (`Executed Gaussian ZK`) | **Apple M2 Max** ([`apps/coneprove-zkml`](apps/coneprove-zkml)) | **`31.5×` native AMX** (`MoE-4096`), **`128.5 KiB`** PQ wire, **`15.8 ms`** verify | **`~150×` smaller** proof & **`~1,000×` faster** verify than `FlashProve` |
| **Constant-RAM Streaming** / **Certified `0-1` ILP & Auctions** | **Apple M2 Max** ([`prover/streaming-low-ram`](prover/streaming-low-ram), [`apps/certified-optimization`](apps/certified-optimization)) | **`38.81 MiB` footprint for `7.25B` bits** · **`1.99M` NP-hard `0-1` ILPs/s** | `21.10M` sealed-bid auction orders/s (`0` `price × qty` multipliers) |

---

## Quick Verification & Reproduction

Run from the repository root (`Python 3.11+`, `Lean 4.37.1` via `elan`, Clang/GCC `C++20`):

```sh
cd spliff
python3 scripts/hygiene_audit.py
python3 scripts/verify_params.py
(cd lean && lake build)
python3 prover/circuit-certificate/certify_circuits.py
```

| Target | Command |
|---|---|
| macOS ARM64 NEON + Metal 4 (`SHA-256` & `SIMON-128`) | `make -C prover/apple-metal reproduce` |
| Constant-memory (`38.8 MiB` across `7.25B` bits) streaming prover | `make -C prover/streaming-low-ram bench` |
| Matched ablation (`ZK-FastBool` vs `ZK-SPLIFF` on one statement and one key set) | `make -C prover/ablation reproduce` |
| Linux `Zen 5 AVX-512` / `Vulkan 1.4` / `AMD XDNA 2 NPU` | `make -C prover/linux-avx512-vulkan-xdna2 compare` |
| NVIDIA CUDA Tensor Cores (`BMMA` + LUT-`B4`) | `make -C prover/cuda-tensorcore reproduce ARCH=75` |
| Compile 29-page manuscript (`TeX Live` + `latexmk`) | `(cd paper && latexmk -pdf -halt-on-error main.tex)` |

---

## Repository Layout

- **[`lean/`](lean/)** — Zero-`sorry`, zero-Mathlib Lean `4.37.1` formalization (`16,548` lines across `Gates`, `SchwartzZippel`, `Extraction`, `Falsifiers`, `Composition`, `TopLevel`, `Reduction`, and `Gadgets`), compile-time gated by `#assert_std_axioms` across all `237` public theorems and `2,349` theorem constants: whole-DAG compiler equivalence over $\mathbb{Z}^M$, tight off-diagonal-coupled symmetric Gram bounds, CLT-free disjoint-coset fractional denominator clearing, pre-$J$ rational witness pinning, CRT sublattice vacuity, executable byte-level Logged-ROM verifier (`by decide +kernel` `279`-byte KATs), base-$2^{16}$ polynomial-carry BigInt multiplication, KKT auction welfare Sufficiency & Necessity, Chvátal–Gomory cuts, and 3-server replicated Shannon-blind sharing.
- **[`prover/`](prover/)** — Native hardware provers (`apple-metal`, `linux-avx512-vulkan-xdna2`, `cuda-tensorcore`, `streaming-low-ram`, `ablation`, and the `36,352`-row `circuit-certificate` equivalence checker).
- **[`apps/`](apps/)** — End-to-end applications and functional prototypes (`pq-signatures`, `evm-block`, `solana-slot`, `semvm-contracts`, `rv64im-zkvm`, `coneprove-zkml`, `certified-optimization`, `homomorphic-delegation`, `vfhe-blind-rotation`).
- **[`docs/`](docs/)** — Architecture specifications and parameter verifiers ([`docs/private-cash/`](docs/private-cash/)).
- **[`paper/`](paper/)** — Two-column LaTeX manuscript and compiled [`main.pdf`](paper/main.pdf).
- **[`scripts/`](scripts/)** — Cryptographic parameter & multi-attack reduction verifiers (`verify_params.py`, `verify_reduction.py`), benchmark lock helper, and fail-closed publication audit (`hygiene_audit.py`).

---

## License

Original project code, formal proofs, and documentation are licensed under the **GNU Affero General Public License v3.0 or later** ([`LICENSE`](LICENSE), `SPDX-License-Identifier: AGPL-3.0-or-later`). Bundled [`third_party/blake3`](third_party/blake3) `1.8.9` sources are redistributed under CC0 1.0; see [`NOTICE`](NOTICE).
