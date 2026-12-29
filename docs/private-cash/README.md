# Shielded Programmable Private Cash & Cross-Chain L1 Settlement Over Positive-Cone Integer Arithmetization + High-Arity Gram Folding

**Target Security:** `common128` ($\ge 128$-bit Post-Quantum MSIS Core-SVP, $b_{\mathrm{BKZ}} \ge 484$; $\le 2^{-128}$ Classical ROM Knowledge Error; Provable Polynomial-Loss `DFM20` QROM PoK; $\le 2^{-128}$ Everlasting Statistical Zero-Knowledge)  
**Executable Verification & Sizing Script:** [`cash_calc.py`](cash_calc.py) & [`verify_params.py`](../../scripts/verify_params.py) (100% of inequalities, parameter tables, bit counts, CU budgets, and proof sizes mechanically asserted)  
**Codebase Anchors:** `PanZk.Pool.{Pool5SpendSlabEmit, Pool5JoinSplitAndPoiSlabEmit, Pool5PayWordSlabEmit, MultiAssetPoolConservation, GlobalNullifiers, LatticeDiversifiedKey, ObliviousFrontierSync, OwlAgileComposablePrivacy}`, `PanZk.Bushel.Pool5CellBridge`, `Dsig.LastProof.KeccakTable`, `SolanaLift.LastProof.{Plan, Verifier, Stage, Cuts}`, `SolanaLift.Vault.CleanBudget`, `Dreggference.Evm.Cost.OpeningGas`.

---

## Executive Summary: Ten Architectural Breakthroughs

1. **Exact Integer Multi-Asset Value Conservation Over $\mathbb{Z}$ (`2,176` Cone Bits, `0 B` Wire Overhead, `7,674×` Smaller Than Lattice Pedersen Commitments):**
   Representing 128-bit note amounts as boolean bit-planes verified by Positive-Cone booleanity ($b(x) = x(x-1) = 0$) makes per-asset conservation $\sum_{\mathrm{in}} V_i = \sum_{\mathrm{out}} V'_j + V_{\mathrm{pub}} + V_{\mathrm{fee}}$ an **exact integer linear equation over $\mathbb{Z}$** — mathematically immune to modular wraparound. By contrast, post-quantum homomorphic Ajtai/Pedersen value commitments ($\mathsf{cv}_i = A_{\mathrm{val}} r_i + v_i \cdot g(\mathrm{asset}_i) \bmod q_{\mathrm{val}}$) suffer an infinite-inflation wraparound bug unless $q_{\mathrm{val}} > (m+n)2^{128}$ (forcing 2-limb CRT), add **`+64 KiB`** of commitments per 2-in-2-out tx, and cost **`16.70M` cone bits** (`7,674×` more) to hash `asset_id` into $R_{q_{\mathrm{val}}}^\kappa$ and multiply in-circuit.
2. **ISO `SIMON-128` (`8,704` Cone Bits) & `BLAKE3` (`18,944` Cone Bits) Cut Client Spend Circuits to `0.84M–1.80M` Bits (Beat Algebraic Ring-SIS Trees on Wire/PIR Bandwidth by `9×`):**
   Applying Williams–Xi Lemma 3.2 ($b(x)+b(y)+b(x+y-2z)=0 \iff z = x \wedge y \in \{0,1\}$) to ISO/IEC 29167-21 `SIMON-128` (`68` Feistel rounds $\times$ `64` lanes) commits **only 2 bits/lane** ($p_{r,j} = (L_r \lll 1)_j \wedge (L_r \lll 8)_j$ and $\mathrm{maj}_{r,j}$, leaving $L_{r+1,j} = R_{r,j} + p_{r,j} + (L_r \lll 2)_j - 2\mathrm{maj}_{r,j} \in \{0,1\}$ virtual linear) = **`8,704` cone bits/compression** (`2.18×` smaller than `BLAKE3`'s `18,944` bits, `12.68×` smaller than `Keccak-f[1600]`'s `110,400` bits). A full **depth-32 ($4.3\times 10^9$-note) 2-in-2-out multi-asset spend** takes **`836,736` cone bits (`0.84M`)** with `SIMON-128` or **`1,799,296` cone bits (`1.80M`)** with `BLAKE3`. Short-input `Ring-SIS` Merkle trees (`d=256, q=257`, `148.7b PQ`) require `850,816` cone bits — offering **no bit savings** over `SIMON-128` while inflating Merkle digests `9×` (`288 B` vs `32 B`, bloating PIR path fetches from `2.0 KiB` to `18.0 KiB`) and introducing two fatal malleability traps if unguarded.
3. **Full Function Privacy for Arbitrary Programmable Covenants & `Bushel` Ports (`+0.26M` Bits Micro-Guest or `+9.50M` Bits 1-Hop Client Recursion):**
   Binding `owner_root = H("DRGOWN/v2" || pk_prf || vk_pred)` and `app_tag = H("DRGSTATE/v2" || vk_pred || state_root)` inside the standard `135 B` `DRGPOOL5` note supports arbitrary covenants (`Swap`, `Limit Order`, `PayWord` streaming tabs, `SovereignAgent` rate-limited wallets, `Guardian` quorums) with **zero leakage of which program ran**:
   - *Mode I (Embedded `512`-Cycle `RV64I` + Positive-Cone RAM Micro-Guest):* **`+260,096` cone bits** (`< 1.5 ms` mobile overhead).
   - *Mode II (1-Hop Client-Side Positive-Cone Recursion into Fixed Network-Wide `vk_universal`):* **`+9.50M` bits (`SIMON-128`)** or **`+16.38M` bits (`BLAKE3`)**, using canonical `Kestrel` leaf padding + split-root blinded folding so neither `vk_pred` nor the covenant's gate-count class ever leaks.
4. **Three Zero-Knowledge Traps Caught + Everlasting Statistical ZK via `LHL` + Single Terminal Lyubashevsky Rejection Sampling (`78.5–86.3 KiB` Client Proofs, `0.41 ms` Retry Overhead):**
   - *Trap 2a:* A single blinding column $w_0$ across $\tau = 17$ folded columns leaves a **16-dimensional nullspace $\alpha_0^\perp$**, leaking 16 exact integer projections of $W$.
   - *Trap 2b:* $2^{-128}$ uniform statistical noise flooding requires $B_{\mathrm{flood}} \ge 2^{138.0}\text{–}2^{158.1}$, **overflowing 64-bit $q = 2^{64}-59$ by `94.1 bits`**.
   - *Trap 2c (Caught by `cash_calc.py`):* Blinding rank-4 commitments over $q = 2^{64}-59$ with ternary secrets/errors gives **only `21.2-bit` PQ MLWE security** due to overstretched $q/\sigma \approx 2^{64}$.
   - *Airtight Cure:* Blind commitments unconditionally via the **Leftover Hash Lemma (`LHL`)** over prime $\mathbb{Z}_q$ (`1` binary chunk of `65,792` bits on $u_1$, `4,112` `INT16` coords on $C_{\mathrm{Gram}}$; statistical distance $\le 2^{-128.0}$ against unbounded quantum adversaries with **zero norm inflation**), tie $(L Z)^\top (L Z)$ into $\widetilde{Z}(r^*)$ via `Kestrel §5.2`'s degree-2 sumcheck, and apply **Lyubashevsky discrete-Gaussian rejection sampling ($\eta = 13.4115$, $M_{\mathrm{rej}} = e^1 \approx 2.718\times$, $\le 2^{-128}$ TV distance) ONCE** on the joint `1/100th`-size terminal vector $(z_{\mathrm{leaf}}, z_\Sigma)$ — costing **`0.41 ms`** expected retry time (never $2.72^L$, never re-committing the trace!).
5. **`8–25 ms` Mobile Wallet Proving (`< 48 MiB` RAM) & `3,940–58,600` Private TPS Per Aggregator Node:**
   Untrusted aggregators fold $U = 64 \dots 1,024$ client ZK proofs in parallel via **Deferred Fixed-Key Genesis Matrix `F_leaf` Batching** (`9.90M` cone bits/tx `SIMON-128`, `17.25M` cone bits/tx `BLAKE3`, because terminal `~36 KiB` responses sit *after* the last Fiat–Shamir challenge!) plus coalesced `GlobalNullifiers` dynamic sorted-gap updates (`O(1)` 3-word L1 state `(depth, root, next)`). A **single Apple M2 Max laptop** sustains **`3,942–6,869` Private TPS** (`U=64` batch in `11.3 ms`); **one `$1.86/hr` L40S GPU** sustains **`12,752–22,223` TPS**; **one H100** sustains **`33,620–58,589` TPS**; **`8× H100`** sustains **`255,000–444,000` TPS**.
6. **1-Crank Solana L1 Settlement (`< 800k–950k CU` + `854 CU` `OP_SETTLE`) & `170–2,720` Gas/Tx Ethereum Settlement:**
   - **Path B (Recommended Day-1 Universal Multi-Chain Default — Outer `WHIR` `SolanaLift/LastProof` Wrapper):** Because a `59.2 KiB` Positive-Cone block receipt has **`0` inner Merkle `treeRows`** (eliminating all `37,276` inner Merkle-query rows that forced old WHIR-in-WHIR recursion into 2-cut `plan17`/`plan18` per `LastProofBudget.lean:133`!), its entire `LastProof` verifier takes **only `13,820` rows (`< 2^{14}`)** — fitting with `2.37×` headroom in **uncut 1-crank `plan15` on Solana (`<= 1.4M CU` + `854 CU` `OP_SETTLE`)** and **`2,784,887` gas (`n16_johnson128`, `46.5 KiB`) on Ethereum (`2,720` gas/tx at `U=1,024`; `170` gas/tx at `U=16,384` — `380×` cheaper than a plaintext ERC-20 transfer!)**.
   - **Path A (Direct `Kestrel-Tucked` `59.2 KiB` Lattice Verifier on Solana sBPF via `88–128 KiB` Read-Only VK PDA + `sol_blake3`):** Tail verification takes **`618,566 CU`** (`725,062 CU` ZK). With Kronecker-factored outer Ring-MSIS (`Path A1`), total verification is **`666,566–773,062 CU` (`1` single sBPF crank `< 1.4M CU`, `17` parallel v1 staging chunks)**; with strictly unstructured flat MSIS (`Path A2`), $O(M)$ outer $A_1$ contraction takes `5.86M CU` across `5` cranks. Both Path A1 and Path B coexist cleanly over one unified anonymity set via `OwlAgileComposablePrivacy.lean`'s `AgilePoolVk`.
7. **`24.5 TB/s` Stateless Private Wallet Sync (`SandwichPIR`, `$0.083` per Million Queries) + Zero-Wait Proof-of-Innocence:**
   Combining `LatticeDiversifiedKey` (`ML-KEM-1024` stealth addresses) + compact view-tags/FMD with **`INT8` Tensor-Core `SandwichPIR` (`ePrint 2026/1816`)** delivers `0 B` offline hints, `0.16 ms` amortized GPU query time (`6,250 QPS` per L40S GPU), `320 KiB` upload + `160 KiB` download, oblivious `GlobalNullifiers` gap fetching via a `64 KiB` public quantile index, domain-separated `vk_audit` viewing keys, and `+2 ms` client-side Proof-of-Innocence.

---

## End-to-End System Architecture

```mermaid
flowchart LR
    subgraph Client["Client Wallet (Phone / Browser / Laptop)"]
        W1["2-in-2-out Spend + Covenant<br/>0.84M–16.4M Positive-Cone Bits"]
        W2["LHL Blinding + Kestrel-Tucked<br/>+ 1x Terminal Gaussian Rej (M=2.72)"]
        W3["Client ZK Proof (78.5–86.3 KiB)<br/>8–25 ms Mobile | < 48 MiB RAM"]
        W1 --> W2 --> W3
    end

    subgraph PIR["Untrusted PIR RPC (1x L40S GPU)"]
        P1["ML-KEM Stealth Tags +<br/>64 KiB Nullifier Quantiles"]
        P2["INT8 Tensor-Core SandwichPIR<br/>24.5 TB/s | 0.16 ms/query | 0 B Hint"]
        P1 --> P2
    end

    subgraph Agg["Untrusted Aggregator / Prover Market"]
        A1["Verify U = 64..1,024 Client Proofs<br/>Deferred Genesis F_leaf (9.9M–17.3M b/tx)"]
        A2["Coalesced GlobalNullifiers<br/>Dynamic Sorted-Gap Update"]
        A3["1x Outside-Circuit 20r F_leaf Sumcheck<br/>< 2 ms GPU | 59.2 KiB Block Receipt"]
        A1 --> A2 --> A3
    end

    subgraph L1["Multi-Chain L1 Settlement"]
        S1["Solana Path B: Uncut plan15 WHIR<br/>13,820 rows | 1 Crank + 854 CU Settle"]
        S2["Solana Path A1: Direct Kestrel-Tucked<br/>88 KiB VK PDA + sol_blake3 | 667k CU (1 Crank)"]
        E1["Ethereum / EVM Path B: WhirKeccak n16<br/>2.78M Gas Total | 170–2,720 Gas/Tx"]
    end

    P2 <-->|"320 KiB up / 160 KiB down"| W1
    W3 -->|"Zero witness / graph / vk_pred"| A1
    A3 --> S1
    A3 --> S2
    A3 --> E1
```

---

## 1. Client-Side Post-Quantum Shielded Spend Circuit (`Zero Leakage`)

### 1.1 Canonical `135-Byte` Multi-Asset Programmable Note & Deployment-Bound Nullifier

We preserve bit-exact data-model compatibility with `PanZk.Pool.Pool5Spend` (`Pool5SpendSlabEmit.lean:10-40`) and `PanZk.Pool.MultiAssetPoolConservation` while lifting amounts to full 128-bit integers (`Pool5JoinSplitEvmSlabEmit.lean`) and generalizing `owner_root` / `app_tag` to universal function-private covenants:

- **Canonical Note Preimage (`135 B` — `Pool5Spend`) / Extended `143 B` (`uint128` amount):**
  $$\mathsf{Note} := \texttt{"DRGPN5\x02"}\;(7\text{ B}) \;\|\; \mathsf{asset\_id}\;(32\text{ B}) \;\|\; \mathsf{amount}\;(16\text{ B}) \;\|\; \mathsf{owner\_root}\;(32\text{ B}) \;\|\; \mathsf{app\_tag}\;(32\text{ B}) \;\|\; \mathsf{salt}\;(24\text{ B}).$$
  - **External Asset Injectivity (`MultiAssetPoolConservation.lean:95-155`):** Native SOL (`0`), bridged SPL/Token-2022/ERC-20 (`0x351D << 48 | id48`), and `DRGRIGHT/v1` sub-assets (`1 << 63 | id63`) map injectively into canonical 256-bit `asset_id`s inside **one shared commitment tree and one global anonymity set**.
  - **Two-Branch Function-Private Ownership & State:**
    $$\mathsf{pk\_prf} = H(\texttt{"DRGPOOL5/PK/v2"} \;\|\; \mathsf{sk\_spend}), \qquad \mathsf{owner\_root} = H(\texttt{"DRGOWN/v2"} \;\|\; \mathsf{pk\_prf} \;\|\; \mathsf{vk\_pred}),$$
    $$\mathsf{app\_tag} = H(\texttt{"DRGSTATE/v2"} \;\|\; \mathsf{vk\_pred} \;\|\; \mathsf{state\_data}),$$
    where standard key-only notes set $\mathsf{vk\_pred} = \mathsf{vk\_noop}$ and $\mathsf{state\_data} = 0^{256}$ (matching $\mathsf{app\_tag} = 0^{256}$).
- **Deployment-Bound & Dummy-Safe Nullifier (`Pool5SpendSlabEmit.lean:33-38, 439-475`):**
  $$\mathsf{nf}_i = H(\texttt{"DRGNF5\x02"} \;\|\; \mathsf{sk\_spend}_i \;\|\; \mathsf{cm}_i \;\|\; \mathsf{leaf\_idx}_i \;\|\; \mathsf{pool\_scope}).$$
  - Real inputs enforce $\mathsf{is\_dummy}_i = 0$ and $\mathsf{leaf\_idx}_i = \mathrm{pathIdx}(\mathsf{path}_i) < 2^D$ (strictly bit-bound to the Merkle path selector bits).
  - Dummy inputs enforce $\mathsf{is\_dummy}_i = 1$, $\mathsf{amount}_i = 0$, and **bit 63 of $\mathsf{leaf\_idx}_i$ set** ($\mathsf{leaf\_idx}_i \ge 2^{63} > 2^{40}$), deriving a fresh unlinkable nullifier outside every real tree slot (`pool5_dummy_nullifier_collision`) so 1-note and 2-note spends are **bit-for-bit indistinguishable** on the wire, with in-circuit $\mathsf{nf}_0 \ne \mathsf{nf}_1$.

---

### 1.2 Exact Integer Value Conservation Over $\mathbb{Z}$ (`0` Wraparound Bugs): Sparse Asset-ID Match vs. Homomorphic Ajtai Commitments

In Positive-Cone arithmetization ($E(w) = w^\top Q w - \ell^\top w = 0$ over $\mathbb{Z}$), every note's 128-bit amount is already bit-decomposed into 128 boolean wires $\beta_{i,0}, \dots, \beta_{i,127} \in \{0, 1\}$ for hashing $\mathsf{cm}_i$. Split each 128-bit amount into two exact 64-bit unsigned integer limbs $V_{i,\mathrm{lo}} = \sum_{b=0}^{63} 2^b \beta_{i,b} \in [0, 2^{64}-1]$ and $V_{i,\mathrm{hi}} = \sum_{b=0}^{63} 2^b \beta_{i,64+b} \in [0, 2^{64}-1]$.

#### Architecture 1A: In-Circuit Sparse Asset-ID Match + Exact $\mathbb{Z}$ Balance (Recommended!)
For an $m$-in-$n$-out transaction touching up to $A_{\mathrm{tx}}$ distinct assets simultaneously ($A_{\mathrm{tx}} = 2$ for 2-in-2-out atomic swap/spend; $A_{\mathrm{tx}} = 4$ for 4-in-4-out multi-asset basket):
1. Allocate $A_{\mathrm{tx}}$ private 256-bit asset registers $T_0, \dots, T_{A_{\mathrm{tx}}-1} \in \{0, 1\}^{256}$.
2. For each input $i \in [m]$ and output $j \in [n]$, commit to a one-hot selector $e_i \in \{0, 1\}^{A_{\mathrm{tx}}}$ ($\sum_{k=0}^{A_{\mathrm{tx}}-1} e_{i,k} = 1 - \mathsf{is\_dummy}_i$ over $\mathbb{Z}$) and gate asset equality $e_{i,k} \wedge (\mathsf{asset}_{i,b} \oplus T_{k,b}) = 0$ plus routed limb values $v_{i,k,\mathrm{lo}} = e_{i,k} V_{i,\mathrm{lo}}$, $v_{i,k,\mathrm{hi}} = e_{i,k} V_{i,\mathrm{hi}}$ (`128` `AND` bits per `(note, slot)`).
3. Enforce **exact $\mathbb{Z}$-linear conservation** per asset slot $k \in [A_{\mathrm{tx}}]$ with a single carry integer $c_k \in [0, m-1]$ (`1` bit for $m=2$):
   $$\sum_{i=1}^m v_{i,k,\mathrm{lo}} - \sum_{j=1}^n v'_{j,k,\mathrm{lo}} - v_{\mathrm{pub},k,\mathrm{lo}} - v_{\mathrm{fee},k,\mathrm{lo}} = 2^{64} c_k \quad \text{over } \mathbb{Z},$$
   $$\sum_{i=1}^m v_{i,k,\mathrm{hi}} + c_k - \sum_{j=1}^n v'_{j,k,\mathrm{hi}} - v_{\mathrm{pub},k,\mathrm{hi}} - v_{\mathrm{fee},k,\mathrm{hi}} = 0 \quad \text{over } \mathbb{Z}$$
   (or equivalently a 128-bit ripple carry adder costing `128` Positive-Cone carry bits per slot).
- **Why Wraparound Is Mathematically Impossible:** Every $\beta_{i,b} \in \{0, 1\}$ is enforced over $\mathbb{Z}$ by Positive-Cone booleanity, so $V_i \in [0, 2^{128}-1]$ holds unconditionally over $\mathbb{Z}$, and the conservation equations hold **over $\mathbb{Z}$ (checked in exact `i128` arithmetic, never $\bmod q$!)**.
- **Exact Cost (`cash_calc.py` §2):** **`2,176` Positive-Cone bits** (`0.12%` of a spend circuit!) and **`0` extra bytes** on the wire!

#### Architecture 1B: Homomorphic Ajtai / Lattice Pedersen Value Commitments (`Zcash`/`Penumbra` Analogue)
Set $\mathsf{cv}_i = A_{\mathrm{val}} r_i + V_i \cdot g(\mathsf{asset\_id}_i) \bmod q_{\mathrm{val}} \in R_{q_{\mathrm{val}}}^{\kappa_{\mathrm{val}}}$ where $g(\mathsf{aid}) = \mathsf{XOF}(\texttt{"DRGVAL"}, \mathsf{aid})$, so validators check $\sum \mathsf{cv}_{\mathrm{in},i} - \sum \mathsf{cv}_{\mathrm{out},j} = A_{\mathrm{val}} \Delta r \pmod{q_{\mathrm{val}}}$.
- **TWO SEVERE POST-QUANTUM LATTICE TRAPS:**
  1. **Modular Wraparound Money-Printing Bug:** On 64-bit $q = 2^{64}-59$, a cheating prover sets $V_{\mathrm{out},0} = (q+1)/2$ and $V_{\mathrm{out},1} = (q-1)/2$ (`both < 2^64`!), minting $V_{\mathrm{out},0} + V_{\mathrm{out},1} = q \equiv 0 \pmod q$ units out of thin air! Preventing wraparound for 128-bit amounts forces a **132-bit 2-prime CRT modulus $q_{\mathrm{val}} = q_1 q_2 > (m+n)2^{128}$** *plus* in-circuit 128-bit range proofs on every $V_i$.
  2. **In-Circuit XOF + Multi-Limb Lattice Multiplication Blowup:** Hiding $\mathsf{asset\_id}_i$ forces the circuit to expand $g(\mathsf{asset\_id}_i)$ (`8 KiB` = `128` `BLAKE3` blocks = `2.42M` bits) and compute $V_i \cdot g(\mathsf{asset\_id}_i) \bmod q_{\mathrm{val}}$ (`~1.75M` bits) **per note** = **`16,699,328` cone bits** (`16.70M`) across 4 notes, plus **`+64 KiB`** of $\mathsf{cv}_i$ commitments and a $\Delta r$ lattice $\Sigma$-proof on the wire!

| Multi-Asset Conservation Mechanism | Wraparound Safety | Cone Bits (2-in-2-out, 128b) | Extra Public Wire Bytes | Verdict |
|---|---|---:|---:|---|
| **1A. Sparse Asset-ID Match Over $\mathbb{Z}$** | **Exact over $\mathbb{Z}$ (`0` wraparound)** | **`2,176` bits** | **`0 B`** | **Winner (`7,674×` smaller!)** |
| **1B. Homomorphic Ajtai Pedersen $\mathsf{cv}_i$** | Safe only if $q_{\mathrm{val}} > (m+n)2^{128}$ + range check | `16,699,328` bits | `+65,536 B` (`+64 KiB`) | Use Hint-MLWE (`FlowCurve.lean`) **only** for dark-batch order books |

---

### 1.3 Four Post-Quantum Hash & State-Tree Options (`Keccak` vs. `BLAKE3` vs. `SIMON-128` vs. `Ring-SIS Ajtai`)

Using Williams–Xi Lemma 3.2 (eliminating $b(z)$ on `AND` outputs and $b(\mathrm{maj})$ / $b(c_{\mathrm{out}})$ on 3-way XORs and full adders), `cash_calc.py` §1–2 computes the exact Positive-Cone bit counts for a **2-in-2-out Multi-Asset Spend** (`94` compressions at binary depth 32 = $4.29 \times 10^9$ notes; `110` compressions at depth 40 = $1.10 \times 10^{12}$ notes):

| Hash / Tree Profile | Cone Bits / Compression | Digest Size | 2×32 PIR Path Bytes | **Depth-32 Spend Bits** | **Depth-40 Spend Bits** | Cryptographic & Systems Assessment (`common128`) |
|---|---:|---:|---:|---:|---:|---|
| **Baseline: `Keccak-f[1600]` (`24r`) / `TurboSHAKE` (`12r`)** | `110,400` / `65,280` | `32 B` | `2.00 KiB` | `6.16M` (`12r`) / `10.40M` (`24r`) | `7.20M` (`12r`) / `12.17M` (`24r`) | Heavy $\theta/\chi$ multi-XOR bit cost over $\mathbb{Z}$ (`7.5×–12.7×` larger than `SIMON-128`). |
| **Option 1: Conservative Symmetric PQ (`BLAKE3`)** | **`18,944`** (`592` u32 words, 1:1 $W:V$) | `32 B` (`48 B` XOF opt) | **`2.00 KiB`** | **`1,799,296` (`1.80M`)** | **`2,106,496` (`2.11M`)** | Battle-tested ARX, **native `sol_blake3` syscall on Solana**, `1:1` committed-to-cone ratio. |
| **Option 2: Lightweight Symmetric PQ (ISO `SIMON-128`)** | **`8,704`** (`68r × 64b × 2b/lane`) | `32 B` (`384b` sponge) | **`2.00 KiB`** | **`836,736` (`0.84M`)** | **`980,096` (`0.98M`)** | **Smallest & fastest (`2.15×` < `BLAKE3`, `12.7×` < `Keccak-f`)**; ISO/IEC 29167-21, 13+ yrs cryptanalysis, zero algebraic structure. |
| **Option 3: Algebraic Lattice PQ (`Ring-SIS` $d=256, q=257$ + `MLWE` keys)** | **`10,752`** (`2,304` sib + `2,304` mux + `2,304` out + `512` canon + `3,328` quot $Q$) | `288 B` (`2,304 b`) | `18.00 KiB` (`9×` bloat!) | `850,816` (`0.85M`) | `1,022,848` (`1.02M`) | `148.7b PQ` Core-SVP (`BKZ-561`), **no bit savings vs `SIMON-128`**, `9×` larger PIR paths, and **3 lattice traps** below! |

#### Three Critical Traps Caught on Algebraic `Ajtai / Ring-SIS` Merkle Trees (`cash_calc.py` §1)
1. **Subdimension BKZ 2-Collision Collapse on Compact Digests:** Attempting a `64 B` Ajtai digest ($n_{\mathrm{sis}} = 64, q = 257$, $\beta = \sqrt{1024} = 32$) collapses to **`BKZ-119` = `31.5-bit PQ` (total break!)**. Achieving $\ge 128$-bit PQ Core-SVP at $\beta \approx 68$ requires $n_{\mathrm{sis}} \log_2 q \ge 2,048$ bits (`d = 256, q = 257`, `BKZ-561 = 148.7b PQ`, `288 B` packed 9-bit digest; or `d = 256, q = 12289`, `448 B` digest).
2. **Non-Canonical Bit-Aliasing Malleability ($h_i \ge q_{\mathrm{sis}}$):** Bit-decomposing a mod-$q_{\mathrm{sis}}$ residue into $\lceil \log_2 q_{\mathrm{sis}} \rceil$ bits without enforcing $h_i < q_{\mathrm{sis}}$ over $\mathbb{Z}$ lets a prover open the *same* parent digest to two different bit vectors ($h_i$ and $h_i + q_{\mathrm{sis}} < 2^9$), breaking Merkle binding without solving SIS! At $q_{\mathrm{sis}} = 257$, this is fixed with `2` committed + `8` zero-commit virtual wires ($h_{i,8} + h_{i,b} \in \{0,1\}$ for $b \in [0..7]$, forcing $h_{i,8}=1 \implies h_i = 256$).
3. **Commutative Sibling-Swap Forgery:** Writing $H(L, R) = A(x_L + x_R) \bmod q$ makes $H(L, R) = H(R, L)$, letting an attacker swap left/right branches and forge `leaf_idx` (breaking `DRGPOOL5`'s position-bound nullifiers!). Distinct matrices $[A_L \mid A_R]$ are mandatory, which costs `2,304` L/R mux bits per level and erases Ajtai's bit-count advantage over `SIMON-128`.

> **Hash Architecture Verdict:** Use **`BLAKE3` (`1.80M` bits)** when L1 public circuits/syscalls directly touch the digest (`sol_blake3`), or **ISO `SIMON-128` (`0.84M` bits)** for maximum mobile speed (`< 10 ms` client proving), while keeping **Module-LWE (`ML-KEM-1024`, `LatticeDiversifiedKey.lean`)** for stealth payment addresses where lattice linearity buys `O(1)` single-key address diversification!

---

### 1.4 Programmable Covenants, `Bushel` Conservation Ports & Full Function Privacy

Every programmable action in `dregg-winter-workshop` (`PanZk.Bushel.Pool5CellBridge`, `Pool5PayWord`, `CoReceiptFill`, `SovereignSpend`) exchanges value with the shielded pool through a salted `48 B` `DRGLINK/BUS/v1` port commitment (`busCommit48`) satisfying `sum(notes_in) + cell_delta = sum(notes_out)`. To prevent observers or untrusted aggregators from learning *which* covenant ran (**Function Privacy**):

1. **Mode I — Embedded `512`-Cycle `RV64I` + Positive-Cone RAM Micro-Guest (`+260,096` Cone Bits):**
   - `local_verify.py` verifies `288` cone bits/cycle for a 64-bit `RV64I` ALU + nibble S-box step; adding `SECURITY_AUDIT.md` §5's audited Positive-Cone RAM gadget (`64b` value + `16b` addr + `10b` timestamp + $\mathbb{F}_{q^3}$ grand-product limb = `220` bits/cycle) totals **`508` cone bits/cycle** = **`260,096` cone bits** for `512` cycles.
   - Every transaction executes the identical universal circuit (`1.10M` bits `SIMON-128` / `2.06M` bits `BLAKE3`). Private bytecode whose digest matches `vk_pred` inside `owner_root` implements **rate-limited Sovereign Agent allowances, multi-device quorums, time-locked escrows, limit-order predicates, and PayWord channel splits** with **zero external distinguishability**.
2. **Mode II — 1-Hop Client-Side Positive-Cone Recursive Verification (`+9.50M` Bits `SIMON-128` / `+16.38M` Bits `BLAKE3`):**
   - For arbitrarily large covenants (`ML-DSA-65` guardian recovery, `zkTLS` oracle proofs, 1,000-tick `PayWord` chains, `Bushel` actor steps), the wallet proves $\mathcal{C}_{\mathrm{pred}}$ locally via Positive-Cone Gram Folding and verifies $\pi_{\mathrm{pred}}$ inside one fixed outer `UniversalSpend` ZK circuit (`vk_universal`).
   - **Zero-Size-Leakage Function Privacy Guard:** If the outer proof emitted a raw deferred `F_leaf` query $(r_{\mathrm{pred}}, y_{\mathrm{pred}})$ whose vector dimension varied with $|\mathcal{C}_{\mathrm{pred}}|$, the dimension would leak the covenant's size! Instead, `UniversalSpend` folds $\mathcal{C}_{\mathrm{pred}}$ down to a **fixed canonical chunk dimension $M_{\mathrm{chunk}} = 2^{16}$** (1 or 2 internal Gram stages, verified inside `UniversalSpend` via a `1`-bit stage-enable mux) and folds the resulting fixed-width leaf into `UniversalSpend`'s own **Split-Root `Kestrel-Tucked` opening (`Kestrel` Def. 4.10)** under LHL blinding — emitting **one uniform `86.31 KiB` proof** regardless of whether the user did a simple 1-cent transfer or a 10M-gate zkTLS escrow release!

---

## 2. Airtight Zero-Knowledge (`HVZK` $\to$ Malicious-Verifier Everlasting Statistical `ZK`)

### 2.1 Three Zero-Knowledge Traps & Their Exact Mathematical Fixes

1. **Trap 2a — Single-Column Blinding Fails (`16`-Dimensional Nullspace Leakage):**
   With $\tau = 17$ `INT8` folding columns (`SECURITY_AUDIT.md` Theorem 2.1), adding a single masking column $Z = W \Alpha + w_0 \alpha_0^\top$ ($\alpha_0 \in S^{1 \times 17}$) leaves a **$16$-dimensional right nullspace $\alpha_0^\perp \subset \mathbb{Q}^{17}$**: multiplying $Z N_{\alpha_0} = W (\Alpha N_{\alpha_0})$ annihilates $w_0$ and leaks 16 exact integer linear combinations of the private witness $W$. **Fix:** Full-rank masking ($R \in \mathbb{Z}^{M \times \tau}$ or terminal leaf masking across all opened columns).
2. **Trap 2b — $2^{128}$ Statistical Noise Flooding Overflows 64-Bit $q = 2^{64} - 59$ by `94.1 Bits`:**
   For $W \in \{0, 1\}^{M \times K}$ and $\Alpha \in [-127, 127]^{K \times \tau}$, $\|W \Alpha\|_\infty \le 127 K$ (`2,032` at $K=16$; `8,128` at $K=64$). Achieving total variation distance $\mathrm{SD}(R, W\Alpha + R) \le \frac{M \tau (127 K)}{2 B_{\mathrm{flood}}} \le 2^{-128}$ under uniform flooding requires:
   $$B_{\mathrm{flood}} \ge 2^{127} M \tau (127 K) = \begin{cases} 2^{158.1} & (M = 2^{16}, K = 16) \\ 2^{162.1} & (M = 2^{18}, K = 64) \end{cases} \gg q = 2^{64} - 59 \quad (\text{even } 1 \text{ scalar needs } 2^{138.0} > q!).$$
   **Conclusion:** Uniform statistical flooding is **mathematically impossible** on 64-bit $q$. **Lyubashevsky discrete-Gaussian rejection sampling is mandatory on 64-bit $q$, saving `~130–140 bits` of modulus!**
3. **Trap 2c (Caught by `cash_calc.py` §3) — Overstretched-$q$ Rank-4 Ternary MLWE Blinding Break (`21.2-bit PQ`):**
   On $q = 2^{64} - 59$ with MSIS rank $\kappa = 4, d = 256$ ($n = 1,024$), blinding a commitment $C = A w + A_1 s_1 + s_2 \bmod q$ with ternary $s_1, s_2 \in \{-1,0,1\}^{1024}$ ($\sigma = \sqrt{2/3}$) yields noise-to-modulus ratio $q/\sigma \approx 2^{64.3}$, collapsing primal BKZ MLWE security to **`21.2-bit PQ` (`BKZ-80`)**!
   - **Airtight Fix (`LHL` Unconditional Statistical Hiding — Everlasting Privacy!):** The commitment group $R_q^4$ has $4 \times 256 \times \log_2 q < 65,536$ bits. By the **Leftover Hash Lemma over prime $\mathbb{Z}_q$**, appending **`1` uniform binary blinding chunk** $s_{\mathrm{blind}} \leftarrow \{0, 1\}^{65,792}$ (`65,536 + 256` bits of min-entropy; $\|s_{\mathrm{blind}}\|_2 \le 256.5$, $Q = 0$ on blinding coords!) to $W$, and blinding $C_{\mathrm{Gram}} \in R_q^4$ with **`4,112` uniform `INT16` scalars** $s_{\mathrm{Gram}} \leftarrow [-32768, 32767]^{4112}$ (`65,792` bits of min-entropy; $\|s_{\mathrm{Gram}}\|_2 \le 2^{21.00} \ll \beta_{\mathrm{SIS}} = 2^{33}$!), makes **every commitment $2^{-128}$-statistically close to uniform over $R_q^4$ — even against an unbounded quantum attacker!** *(Alternative computational fix: rank-8 MLWE with $\sigma_{\mathrm{LWE}} = 2^{22}$ gives `253.6-bit PQ` MLWE.)*

---

### 2.2 Single Terminal Joint Gaussian Rejection Sampling (`M_rej = e^1 ≈ 2.718x`, `< 0.41 ms` Retry Cost)

To achieve sub-`90 KiB` client proofs **without** aborting $2.72^L$ times across multiple sub-openings:

1. **Commit Witness + Masked Gram Metadata (`LHL` Statistically Hiding):**
   - Commit LHL-blinded witness chunks into outer root $u_1 \in R_q^4$ (`8.00 KiB`) and full-rank Stage-1 mask $R$ (or fold directly via `Kestrel` §5.2!).
   - Specifically, let $Z = W \Alpha + R_{\mathrm{fold}}$ be the folded witness committed under `Kestrel-Tucked` (`u_1` + 32-bit tail root $\bar{u}_k \in \bar{R}_{\bar{q}}^{16}$, $\bar{q} = 2^{32}-527, \bar{d} = 64$), and commit `(G_upper, G_cross, G_mask, ell^T R_fold)` inside $C_{\mathrm{Gram}} \in R_q^4$ (`8.00 KiB`).
2. **Degree-2 `Kestrel §5.2` Gram-Tie Sumcheck (`1/100th`-Size Leaf Reduction):**
   - Rather than sending the megabyte matrix $Z$ on the wire, a 18–20-round degree-2 sumcheck over $\mathbb{F}_{q^2}$ reduces the exact quadratic identity
     $$(L Z)^\top (L Z) = \Alpha^\top G \Alpha + \Alpha^\top G_{\mathrm{cross}} + G_{\mathrm{cross}}^\top \Alpha + G_{\mathrm{mask}}, \qquad \ell^\top Z = \mathrm{diag}(G)^\top \Alpha + \ell^\top R_{\mathrm{fold}}$$
     to **one linear MLE evaluation claim $\widetilde{Z}(r^*) = v^*$**, opened via `Kestrel-Tucked`'s `2,048`-scalar 32-bit leaf!
3. **ONE Single Joint Gaussian Rejection Test at the Final Step:**
   - At the final round, only two short vectors are ever revealed in the clear:
     (i) the `Kestrel-Tucked` terminal leaf $z_{\mathrm{leaf}} = W_k c_k + r_{\mathrm{leaf}} \in \mathbb{Z}^{2048}$ ($\|W_k c_k\|_2 \le T_{\mathrm{leaf}} = 2,896.3$), and
     (ii) the lattice $\Sigma$-proof response $z_\Sigma = s_{\mathrm{Gram}} c_\Sigma + r_\Sigma \in \mathbb{Z}^{4112}$ ($\|s_{\mathrm{Gram}} c_\Sigma\|_2 \le T_\Sigma$) proving `(V2)` upper-triangular symmetry of $G$, `(V6)` linear diagonal tie, and `(V7)` quadratic tie on $C_{\mathrm{Gram}}$.
   - Set tail factor $t = \sqrt{2 \cdot 129 \ln 2} = \mathbf{13.3736}$ ($2 e^{-t^2/2} = 2^{-128.00}$) and width multiplier
     $$\eta = \frac{t + \sqrt{t^2 + 2}}{2} = \mathbf{13.4115}, \qquad \sigma_{\mathrm{leaf}} = \sqrt{2}\,\eta\,T_{\mathrm{leaf}} \approx 2^{15.75}, \qquad \sigma_\Sigma = \sqrt{2}\,\eta\,T_\Sigma.$$
   - Perform **one joint Lyubashevsky rejection test** on the normalized joint shift $v_{\mathrm{joint}} = \big(\frac{W_k c_k}{\sqrt{2} T_{\mathrm{leaf}}},\; \frac{s_{\mathrm{Gram}} c_\Sigma}{\sqrt{2} T_\Sigma}\big)$ ($\|v_{\mathrm{joint}}\|_2 \le 1$ deterministically for **every** challenge, even from a malicious verifier!):
     $$\text{Accept with probability } \min\!\left(1,\; \frac{D_\sigma(z_{\mathrm{joint}})}{e^1 \cdot D_\sigma(z_{\mathrm{joint}} - \sigma v_{\mathrm{joint}})}\right) \implies M_{\mathrm{rej}} = e^1 = \mathbf{2.71828\times}.$$
   - **Why Retry Overhead Is `< 0.41 ms`:** $(u_1, C_{\mathrm{Gram}}, \text{sumcheck})$ precede the terminal challenge! On a rejection abort, the prover **only** resamples a fresh terminal mask commitment $(\bar{C}_{r,\mathrm{leaf}}, C_{r,\Sigma})$ on `6,160` short integers (`< 0.15 ms` per attempt $\times 2.72 = \mathbf{0.41\text{ ms}}$), **never** re-running the million-bit trace commitment or Gram matrix!
   - **Verified `128-bit PQ` MSIS Headroom (`cash_calc.py` §3):**
     - 32-bit `Kestrel-Tucked` tail ($\bar{q} = 2^{32}-527, \bar{d} = 64, \bar{\kappa} = 16 \implies n = 1,024$): $\beta_{\mathrm{SIS},\bar{q}} = 2^{24.95} < \bar{q}/2$ $\implies$ **`138.6-bit PQ` Core-SVP**!
     - Direct 64-bit full-rank opening ($q = 2^{64}-59, d = 256, \kappa = 6\text{–}7$): $\sigma_R = 2^{24.78}\text{–}2^{27.78}$, $\beta_{\mathrm{SIS}} = 2^{42.90}\text{–}2^{46.84} \ll q$ (`17.2–21.1 bits` headroom) $\implies$ **`137.3–147.1-bit PQ` Core-SVP**!

### Exact Client ZK Proof Wire Breakdown (`cash_calc.py` §3)

| Component | Standalone Spend (`0.84M–2.1M` bits) | Universal Function-Private Spend (`9.5M–16.8M` bits) |
|---|---:|---:|
| Outer LHL-blinded witness root $u_1 \in R_q^4$ | `8.00 KiB` | `8.00 KiB` |
| LHL-blinded Gram + cross-term commitment $C_{\mathrm{Gram}} \in R_q^4$ | `8.00 KiB` | `8.00 KiB` |
| Lattice $\Sigma$-proof $\pi_{\mathrm{Gram}}$ (`(V2)+(V6)+(V7)` + projections) | `24.22 KiB` | `24.22 KiB` |
| `Kestrel-Tucked` 32-bit tail + degree-2 Gram-tie sumcheck | `38.28 KiB` | `46.09 KiB` |
| **Total Client Everlasting-Statistical-ZK Proof** | **`78.50 KiB`** | **`86.31 KiB`** |

---

## 3. Untrusted-Peer Aggregation & Sequencer Rollup (`3,940–444,000` Private TPS)

### 3.1 Mobile Wallet $\to$ Untrusted Aggregator Workflow

1. **Client Mobile Proving (`Phone / Browser / Laptop`):**
   - Alice's phone proves her 2-in-2-out transaction locally:
     - *Standalone Spend + `512`-cycle Micro-Guest (`1.10M` bits `SIMON-128` / `2.06M` bits `BLAKE3`):* **`8–14 ms`** on iPhone 16 Pro (`A18 Pro` GPU/AMX), **`< 2.5 ms`** on M2 Max Metal, **`< 24 MiB` peak RAM**.
     - *1-Hop Arbitrary Covenant `UniversalSpend` (`10.3M` bits `SIMON-128` / `18.2M` bits `BLAKE3`):* **`18–28 ms`** on `A18 Pro` (`~55–85 ms` in mobile browser WebGPU), **`6–9 ms`** on M2 Max Metal, **`< 48 MiB` peak RAM**.
   - Alice transmits `(anchor_root, nf_0, nf_1, cm_out_0, cm_out_1, ct_out_0, ct_out_1, pi_client: 78.5–86.3 KiB)` to the untrusted aggregator/mempool (optionally sealed via `PanZk.Zkvm.SlotEncryption` threshold slot encryption against MEV).
2. **In-Circuit Child Verification via Deferred Fixed-Key Genesis Matrix `F_leaf` (`METAL_AND_RECURSION.md §3`):**
   - Expanding the `~5 MB` flat matrix $F = (A_1, B_1, \bar{A}_k)$ inside each child circuit would cost `~1.5B` bits. Instead, because $F$ is a **fixed public genesis constant**, each child verifier inside the Aggregator's Positive-Cone circuit checks **only**:
     - **Pre-Challenge Fiat–Shamir Transcript (`~42 KiB` = `672` 64-byte blocks!):** Crucially, terminal vectors $z_{\mathrm{leaf}}$ (`~16 KiB`) and $z_\Sigma$ (`~20 KiB`) are sent *after* the final challenge — no hash challenge depends on them! Absorbing only the `42 KiB` prefix costs `672 × 8,704 = 5.85M` bits (`SIMON-128`) or `672 × 18,944 = 12.73M` bits (`BLAKE3`).
     - **Algebraic & Norm Checks (`3.65M` bits):** `20`-round $\mathbb{F}_{q^2}$ degree-2 sumcheck (`1.50M` bits) + exact-$\mathbb{Z}$ $\ell_2$ norm bounds on $(z_{\mathrm{leaf}}, z_\Sigma, Y)$ (`1.05M` bits) + $\Sigma$-proof `(V2)+(V6)+(V7)` & 32-bit NTT leaf check $\bar{A}_k z_{\mathrm{leaf}} \equiv \bar{C}_k c_k + \bar{C}_{r,\mathrm{leaf}} \pmod{\bar{q}}$ (`1.10M` bits), emitting the deferred evaluation tuple $(\alpha^{(u)}, r^{(u)}, y^{(u)})$.
3. **Coalesced `GlobalNullifiers` Dynamic Sorted-Gap Tree + Note Frontier Update (`PanZk.Pool.GlobalNullifiers`):**
   - Validator L1 nullifier state is **3 words (`80 B` total forever)**: `(depth, root, next)`, doubling capacity in $O(1)$ via `root' = HNode(root, emptyRoot(depth))` with zero epoch rollovers and zero note-age leakage!
   - Sorting the batch's $2U$ nullifiers coalesces upper tree levels to `~22` hashes per nullifier (`44` hashes/tx) + `2` output note quad-frontier appends (`~2` hashes/tx) = `46` hashes/tx (`0.40M` bits `SIMON-128` / `0.87M` bits `BLAKE3`).
   - **Total Aggregator Positive-Cone Cost per Private Tx:** **`9.90M` bits/tx (`SIMON-128`)** or **`17.25M` bits/tx (`BLAKE3`)**!
4. **Outside-Circuit Batched `F_leaf` Sumcheck (`< 2 ms` GPU, `+2.0 KiB`):**
   - Outside the circuit, the aggregator folds all $U$ deferred claims $\sum_{u=1}^U \gamma^u \widetilde{F}(\alpha^{(u)}, r^{(u)})$ on the single public genesis matrix $F$ into **one** 20-round sumcheck streamed on GPU in `< 2 ms`, outputting a single **`59.2 KiB` non-ZK block receipt** (since individual client proofs were already statistical ZK, the aggregator holds zero private user secrets!).

### Sustained End-to-End Private Cash TPS (`cash_calc.py` §4, Anchored in Measured M2 Max Metal & `KestrelF2` Bandwidth)

| Aggregator Hardware | Sustained Cone Bitrate | **Private TPS (`SIMON-128`)** | **Private TPS (`BLAKE3`)** | Batch $U = 64$ Latency | Batch $U = 1,024$ Latency |
|---|---:|---:|---:|---:|---:|
| **1× Apple M2 Max Laptop (`38c` Metal 4 GPU)** | `68 Gbit/s` | **`6,869 TPS`** | **`3,942 TPS`** | **`11.3 ms`** | **`152.6 ms`** |
| **1× NVIDIA L40S Server (`$1.86/hr`, `733` INT8 TOPS)** | `220 Gbit/s` | **`22,223 TPS`** | **`12,752 TPS`** | **`4.9 ms`** | **`49.6 ms`** |
| **1× NVIDIA H100 Server (`3.35 TB/s` HBM3)** | `580 Gbit/s` | **`58,589 TPS`** | **`33,620 TPS`** | **`3.1 ms`** | **`21.0 ms`** |
| **8× NVIDIA H100 Prover Cluster (2-Level Tree)** | `4,400 Gbit/s` | **`444,468 TPS`** | **`255,046 TPS`** | **`2.1 ms`** | **`5.8 ms`** |

---

## 4. Settling Onto Solana L1 (`< 1.4M CU`) & Ethereum / Any Chain (`Path A` vs. `Path B`)

### 4.1 Real On-Chain Constraints (`SolanaLift` & `Dreggference/Evm` Ground Truth)
- **Solana Mainnet (`sBPFv3` / Agave):** `1,400,000 CU` max per tx (`on_solana.rs:28`, `CleanBudget.lean:208`); legacy UDP packet `1,232 B`, **v1 transaction direct staging (`SolanaLift/LastProof/Stage.lean`) uploads `3,600 B` chunks** (`opStageOpen = 250, opStageWrite = 251, opStageClose = 252`, 100% refundable rent, `stageMagic` header-isolated from checked receipts `word0 = 2`); native `sol_blake3` / `sol_sha256` / `sol_keccak256` syscalls (`85 CU + 1 CU / 2 bytes`); `vault_node.so` `OP_SETTLE` consumes **`854 CU`** (`benchmarks.md:67`).
- **Ethereum Mainnet (Osaka EVM, Jaune-Verified `workshop-costs.html`):** EIP-2028 calldata `16 gas/nonzero B` (`40 gas/nonzero B` EIP-7623 floor when execution is tiny; dominated by execution here), `KECCAK256` `30 + 6/word` gas, no native small-prime ring NTT opcode.

---

### 4.2 Path A: Direct `Kestrel-Tucked` (`59.2 KiB`) Lattice Verifier on Solana sBPF (`vk_pda` + `sol_blake3`)

Store the NTT-domain 32-bit tail Ajtai key $\hat{\bar{A}}_k \in \bar{R}_{\bar{q}}^{\bar{\kappa} \times 32}$ ($\bar{q} = 2^{32}-527, \bar{d} = 64$; $\bar{\kappa} = 11$ non-ZK block receipt = **`88.0 KiB`**, or $\bar{\kappa} = 16$ ZK = **`128.0 KiB`**) once in a read-only Solana PDA `vk_pda`, and upload the `59.2 KiB` (`60,620 B`) block receipt via **`17` parallel `3,600 B` v1 `STAGE_WRITE` transactions**.

**Exact sBPFv3 Instruction / CU Count (`cash_calc.py` §5):**
1. **Fiat–Shamir Transcript (`59.2 KiB` via native `sol_blake3` syscall):** **`35,410 CU`**
2. **20-Round $\mathbb{F}_{q^2}$ Degree-2 Sumcheck (`u64×u64->u128` widening muls):** **`3,600 CU`**
3. **Sparse `Kane–Nelson` `KN(32, 32, 2048)` PRF (`sol_blake3`) + 32-nnz/col Projection Check:** **`334,496 CU`** *(4.7× cheaper in sBPF than dense 256-row `Bin1`!)*
4. **48× 64-Point 32-Bit NTTs + Pointwise MAC Against Read-Only `vk_pda`:** **`234,368 CU`** (`340,864 CU` at $\bar{\kappa}=16$)
5. **Leaf $\ell_2$ Norm & Gram Tie Checks:** **`10,692 CU`**
   - **Tail Verification Subtotal:** **`618,566 CU`** (`725,062 CU` if ZK) — **comfortably `< 1.4M CU`!**
6. **The Crucial Outer Layer-1 Matrix $A_1$ Contraction Split ($M_{\mathrm{root}} = 2^{20}$ bits = `8,192` $R_q$ polynomials):**
   - **Path A1 (Kronecker-Factored Outer Ring-MSIS $A_1 = A_{\mathrm{row}} \otimes A_{\mathrm{col}}$, `RoKoko`-style):** Contracting $\langle \mathrm{eq}(r_{\mathrm{row}}) \otimes \mathrm{eq}(r_{\mathrm{col}}), A_{\mathrm{row}} \otimes A_{\mathrm{col}}\rangle$ evaluates only $2\sqrt{8192} \approx 192$ polynomials = **`48,000 CU`**, yielding **`666,566 CU` total (`773,062 CU` ZK) — `1` SINGLE SOLANA VERIFY CRANK `< 1.4M CU` + `854 CU` `OP_SETTLE`!**
   - **Path A2 (Strictly Unstructured Flat MSIS Outer Layer, `Kestrel` Thm 4.6):** Streaming/contracting all `4 × 8,192 × 128` unstructured 64-bit coefficients costs **`5,242,880 CU`**, requiring **`5` verify cranks (`< 1.2M CU` each, `5.86M CU` total)** — still **`7×–34×` cheaper** than `dsig_solana_sbf.so`'s current `39.4M–199.7M CU` (`146–218` txs), though not 1 crank.

---

### 4.3 Path B: Outer `WHIR` `SolanaLift/LastProof` Wrapper (Recommended Day-1 Multi-Chain Standard!)

Run **99.99% of user and aggregator proving** in Positive-Cone Gram Folding (`milliseconds`), and once per settled L1 batch (`U = 1,024 .. 65,536` txs), wrap **only the single `59.2 KiB` Positive-Cone block-receipt verifier** inside the existing, end-to-end Lean-verified `SolanaLift/LastProof` (`WHIR`) and `Dreggference/Evm/WhirKeccakVerifier`!

- **Major Structural Discovery (`Dsig/LastProof/KeccakTable.lean` + `LastProofBudget.lean`):**
  In the old WHIR-in-WHIR stack, `LastProofBudget.lean:133` (`custody_minimum`) proved that verifying an inner hash-based PCS consumed **`37,276` Merkle-opening `treeRows`** plus `28,269` transcript rows, overflowing $2^{16} = 65,536$ rows even with *zero* arithmetic rows and forcing `plan17`/`plan18` (`2` cranks)!
  Because our **`59.2 KiB` Positive-Cone receipt has ZERO inner Merkle trees (`0` `treeRows`!)**, its entire `LastProof` table requires only:
  - `320` pre-challenge 135-byte `TurboSHAKE256` blocks $\times$ `26` rows/block (`KeccakTable.lean`) = **`8,320` hash rows**, plus
  - **`5,500` arithmetic rows** (20r sumcheck + `KN(32,32)` projection + 48× 64-pt NTTs + tail MAC + 20r `F_leaf` sumcheck)
  - **`= 13,820` `LastProof` rows total (`< 2^{14} = 16,384` rows!)** — fitting with **`2.37×` row headroom** inside **uncut `plan15` (`1` SINGLE `< 1.4M CU` Solana sBPF crank!)** and **`n16_johnson128` (`2,784,887` gas) on Ethereum EVM**!

### Head-to-Head L1 Settlement Comparison (`cash_calc.py` §5)

| Metric | Old Direct `dsig_solana_sbf` (1 Tx, No Rollup) | **Path A1: Direct `Kestrel-Tucked` (Kronecker MSIS)** | **Path A2: Direct `Kestrel-Tucked` (Unstructured MSIS)** | **Path B: Positive-Cone + Outer `WHIR LastProof` (Day-1 Default)** |
|---|---|---|---|---|
| **Cryptographic Assumption** | Hash-only (ROM) | Kronecker Ring-MSIS + `BLAKE3` | **Unstructured Flat MSIS** + `BLAKE3` | **Hash-only (`SHA-256`/`Keccak` RBR WHIR) on L1** + Flat MSIS off-chain |
| **Extra Batch-Wrap Latency** | — | **`0 ms`** | **`0 ms`** | **`~180 ms` once per batch** (`0.17 ms/tx` @ $U=1024$) |
| **L1 Proof Bytes & Solana Stage Txs** | `179.4 KiB` (`55–146` txs) | **`59.2 KiB` (`17` v1 stage txs)** | **`59.2 KiB` (`17` v1 stage txs)** | `158.1 KiB` (`plan15`, `45` v1 stage txs) / `46.5 KiB` (`EVM n16`) |
| **Solana Verify Cranks & Total CU** | `37.8M–89.8M CU` (`1` user tx!) | **`1` Crank (`666,566 CU`) + `854 CU` Settle** | **`5` Cranks (`5.86M CU`) + `854 CU` Settle** | **`1` Crank (`plan15`, `~920k CU`) + `854 CU` Settle** |
| **Amortized Solana CU / Private Tx ($U=1024$)** | `37,754,061 CU/tx` | **`~760 CU/tx` (`< $0.00001`)** | **`~5,830 CU/tx` (`< $0.00002`)** | **`~1,150 CU/tx` (`< $0.00001`)** |
| **Ethereum EVM Total Batch Gas** | `59.8M–102.6M` gas | `~11.66M` gas (`PikkuFold` lattice) | `~14.5M` gas | **`2,784,887` gas (`WhirKeccak n16_johnson128`)** |
| **Amortized EVM Gas / Private Tx ($U=1024 / 16384$)** | `59,799,228` gas/tx | `11,387` / `712` gas/tx | `14,160` / `885` gas/tx | **`2,720` gas/tx (`$0.003`) / `170` gas/tx (`$0.0002`)** |
| **Lean 4 L1 Verifier Mechanization** | Partial | Reuse `SolanaLift` sBPF emitter | Reuse `SolanaLift` sBPF emitter | **100% Shipped & Kernel-Proved (`Whole.lean`, `KeccakSlabSound.lean`)** |

> **Deployment Strategy (`AgilePoolVk` Dual-Path Agility):** Launch **Path B** across Solana, Ethereum, and any EVM/WASM chain on Day 1 (reusing 100% of `SolanaLift/LastProof` + `vault_node.so` + `WhirKeccakVerifier`), and register **Path A1** as an agile companion VK (`PanZk.Pool.OwlAgileComposablePrivacy`) on Solana for `59.2 KiB` / `667k CU` zero-wrap finality!

---

## 5. Private Mobile Wallet Sync (`SandwichPIR`), Viewing Keys & Zero-Wait Compliance

1. **Three-Layer Zero-Leakage Mobile Sync (`ML-KEM` Stealth + Tag Filter + `INT8` Tensor-Core `SandwichPIR`):**
   - **Diversified Post-Quantum Stealth Addresses (`PanZk.Pool.LatticeDiversifiedKey`):** One `ML-KEM-1024` secret $\hat{s}$ generates unlimited unlinkable diversified addresses $d \;\|\; \hat{t}_d \;\|\; \rho_d$ where $\rho_d = \mathsf{owner\_root}_d$ (`decaps_sound`, `decaps_rejects_foreign`), with a 1-byte/2-byte domain-separated view tag (or delegated $\gamma$-bit `PqMultiKeyFmd` mirror key from `ObliviousFrontierSync.lean` at `418k notes/s`) scanning `100,000` new daily notes in **`200 KiB` (`< 1.5 ms` mobile CPU)**.
   - **Fetching Full Note Ciphertexts + Live Merkle Paths via `SandwichPIR` (`Sabhnani–Wu, ePrint 2026/1816`):**
     - All wallets cache the universal top-6 `4`-ary tree canopy (`4^6 = 4,096` digests = **`128 KiB`**).
     - Each `4 GB` `SandwichPIR` shard (`131,072` records of `32 KiB`) packs full `ML-KEM` ciphertexts + bottom-10 `4`-ary sibling paths (`960 B/note`) with **`0 bytes` of offline hint download** (100% stateless silent preprocessing!).
     - **Measured `1× NVIDIA L40S` (`$1.86/hr`) Performance (`cash_calc.py` §6):** **`8.20 ms`** single-query (`488 GB/s`); **`0.16 ms` amortized per query at batch $B = 128$ (`24.5 TB/s`, `6,250 QPS/GPU`, `$0.083` per 1,000,000 private queries — `3,400,000×` higher throughput and `10×` smaller upload than the workshop's legacy `3.08 MiB` `Active vPIR`!)**; client sends `320 KiB` (`18.3 ms`) and downloads `160 KiB` (with `288 KiB` cached query-independent mask; `291 ms` end-to-end over cellular LTE/5G, `151 ms` over Wi-Fi!). An `8× L40S` cluster serves a **`256 GB` (`100M+`-note)** database at **`270 TB/s`** (`119 ms` batch).
   - **Oblivious `GlobalNullifiers` Sorted-Gap Witness Fetch:** Every wallet downloads the same public `64 KiB` sorted array of `2,048` coarse nullifier quantiles $k_0 < \dots < k_{2047}$, locally locates the unique `32 KiB` sorted-gap page containing $\mathrm{lo} < \mathsf{nf} < \mathrm{hi}$, and retrieves that page + its depth-28 Merkle path via **one `0.16 ms` `SandwichPIR` query** — revealing zero nullifier information to the RPC!
2. **Scoped Read-Only Viewing Keys (`vk_audit`) & Zero-Wait Proof-of-Innocence (`Pool5JoinSplitAndPoiSlabEmit.lean`):**
   - `vk_audit = H("DRGPOOL5/VIEW-AUDIT/v1" || s_prf)` lets users or enterprises disclose incoming/outgoing history to auditors while `tooth_viewing_key_cannot_derive_nullifier` guarantees **zero spend or nullifier authority**; per-address `ML-KEM` index keys $(d, e_d)$ allow single-invoice disclosure without exposing other addresses.
   - Opt-in **Zero-Wait Proof-of-Innocence** (`CleanInclusion` in any chosen clean-deposits tree `cleanAssocRoot` or `BadGapExclusion` $\mathrm{badGapLo} < \mathrm{depositLeafIdx} + 1 < \mathrm{badGapHi}$ against a sanctioned/hack sorted-gap tree `badGapRoot`, linked via `DRGLINK/BUS/v1` `poiBusCommit`) adds only `~20` hashes = **`+0.18M–0.38M` cone bits (`+1.5 ms` on mobile)** with zero backdoors and zero pool deanonymization!

---

## 6. Head-to-Head Comparison Against Existing Private Cash Systems

| System | PQ Security (`common128`?) | Trusted Setup | Mobile 2-in-2-out Prove & RAM | Client ZK Proof Size | Function Privacy (Arbitrary Covenants?) | Aggregator Private TPS (1 Node / Cluster) | Private RPC Sync (`PIR`) | Solana L1 Settle Cost (per Tx @ Batch) | Ethereum L1 Settle Cost (per Tx @ Batch) |
|---|---|---|---|---:|---|---|---|---|---|
| **Zcash Orchard (`Halo2` Pasta)** | **No** (Broken by Shor) | None (IPA) | `~650–1,400 ms` / `~120 MiB` | `~5.0 KiB` | **No** (Fixed transfer circuit) | No native folding (`~20–50` verify/s/core) | Trial decrypt all compact blocks | Not native (`>10M CU` Pasta IPA) | Expensive non-native Pasta field (`>3M` gas/tx) |
| **Penumbra (`Groth16` BLS12-377)** | **No** (Broken by Shor) | **Yes** (Per-circuit ceremony) | `~350–900 ms` / `~150 MiB` | `0.19 KiB` | **No** (Fixed action types, leaks action graph) | No recursion (`~200` pairings/s) | FMD (`~1–5%` server scan leak) | No native BLS12-377 syscall | `~250k` gas/tx (BN254 wrap needed) |
| **Aztec (`UltraHonk` / `ClientIVC` BN254)** | **No** (Broken by Shor) | **Yes** (KZG SRS) | `~1,500–4,500 ms` / `~350–600 MiB` | `~16–32 KiB` | **Yes** (ClientIVC private kernel) | `~50–300` TPS (BN254/Honk rollup) | Tag discovery + client notes | No native Grumpkin (`>5M CU` batch) | `~3,000–8,000` gas/tx (KZG rollup) |
| **Polygon Miden (`STARK` RPO/Goldilocks)** | **100–112b** (Heuristic QROM sumcheck/FRI) | None | `~350–1,200 ms` / `~200 MiB` | `~45–90 KiB` | **Yes** (Miden VM client tx) | `~200–1,000` TPS (STARK recursion) | Tag prefix (`leaks prefix bucket`) | Heavy FRI multi-crank (`>6M CU`) | `~5,000–15,000` gas/tx (`~5.6M` gas batch) |
| **Solana² Legacy (`DRGPOOL5` VOLE / WHIR)** | **Yes (`128b PQ`)** (Heuristic multi-round FS) | None | `1,245–6,470 ms` browser (`62 ms` 48-thread EPYC) / `~250 MiB` | `59–175 KiB` | Partial (Per-circuit VKs or heavy `SemVmHidden`) | `~40–150` TPS (`Ext5` sumcheck bottleneck) | `Active vPIR` (`3.08 MiB` up, `7 MB/s`) + FMD | `plan17/18` (`2` cranks) or `37.8M CU` single | `23,304` gas/tx @ `1024` (`23.86M` gas gate) |
| **Solana² Positive-Cone + Gram Fold (`THIS BLUEPRINT`)** | **Yes (`128b+ PQ` MSIS + Provable `DFM20` QROM + Everlasting Statistical ZK!)** | **None (`0 B` stored commit key)** | **`8–14 ms` (spend) / `18–28 ms` (any covenant) / `< 24–48 MiB` RAM** | **`78.5–86.3 KiB`** | **Yes (100% Uniform `vk_universal` Micro-Guest & 1-Hop Recursion)** | **`3,940–6,870` TPS (1 Laptop) / `33,600–58,600` TPS (1 H100) / `444k` TPS (8×H100)** | **`SandwichPIR` (`24.5 TB/s`, `0.16 ms`, `0 B` hint, `$0.08/1M`)** | **`1` Crank (`667k–920k CU`) + `854 CU` Settle (`~760–1,150 CU/tx`, `< $0.00001`)** | **`2.78M` Gas Batch (`2,720` gas/tx @ `1024`; `170` gas/tx @ `16384`, `< $0.0003`)** |
