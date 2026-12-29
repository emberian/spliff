# Shielded pool design and circuit costs on SPLIFF

**Status.** This is a design document with a gate-level cost model. No pool circuit, prover, verifier, wallet or settlement contract is implemented in this repository. No proving time, proof size, throughput or on-chain cost has been measured. The security of the combination is not established. Run [`cash_calc.py`](cash_calc.py) from the repository root.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 docs/private-cash/cash_calc.py
```

The standard-library calculator counts [CONE1](../../prover/libspliff/include/spliff/cone.hpp) gadgets with packed words. It tracks a variable mask and the values of fixed bits. Equal BLAKE3 input layouts share one gate count. The concrete digest is evaluated for each message. For 64 deterministic witness flips in a keyed compression the calculator rebuilds the affected words as scalar circuits and checks that the cone energy becomes positive. The tests also cover 4,096 four-bit additions, BLAKE3 vectors from the bundled C library and SHA3-256 against `hashlib`.

## 1. Gadget model

The model follows the CONE1 discipline. A *committed bit* is a coordinate of W. A *row* is an affine wire whose booleanity `v(v-1) = 0` enters the folded Gram energy.

| Gadget | Committed bits | Rows |
|---|---:|---:|
| XOR or AND of two non-constant bits (Williams–Xi, commit `z = x AND y`, row `x + y - 2z`) | 1 | 1 |
| Column of at most 3 bits (`Carry2`, commit `l`, row `s = sum - 2l`) | 1 | 1 |
| Column of at most 7 bits (`Skip24`, commit `l, h`, rows `l` and `s = sum - 2l - 4h`) | 2 | 2 |
| Fresh private input bit | 1 | 1 |
| Gate on a compile-time constant, column with one variable bit, rotation | 0 | 0 |

Compile-time constants are propagated. These include tags, IVs, padding, flags and deployment constants. A CONE1 row is affine in per-statement public inputs with fixed coefficients. A gate on a public bit costs as much as a gate on a witness bit. Integer witness coordinates exclude the fraction `z = 1/2` in the Williams–Xi gadget. The full protocol relies on the ternary projection to clear fractional witnesses.

## 2. Note, ownership and nullifier

- The **143-byte note preimage** is `"DRGPN5\x02"` (7) ‖ `asset_id` (32) ‖ `amount` (16, little-endian u128) ‖ `owner_root` (32) ‖ `app_tag` (32) ‖ `salt` (24). Its BLAKE3 hash takes three blocks.
- The **ownership hashes** are `pk_prf = H("DRGPOOL5/PK/v2" ‖ sk_spend)` and `owner_root = H("DRGOWN/v2" ‖ pk_prf ‖ vk_pred)`. Key-only notes use a fixed `vk_noop`. Proving a non-trivial predicate `vk_pred` in the spend circuit is not modeled.
- The **nullifier** uses a 111-byte preimage in `nf = H("DRGNF5\x02" ‖ sk_spend ‖ cm ‖ leaf_idx ‖ pool_scope)`. A real input takes `leaf_idx` from all 32 or 40 Merkle path bits. A dummy input sets bit 63, so its nullifier lies outside every tree slot. A pool verifier would check `nf_0 != nf_1` on the public outputs at no circuit cost.
- For **dummy inputs**, a row `amount_b + is_dummy ∈ {0,1}` forces a zero amount. A row `(root_b XOR anchor_b) - is_dummy + 1 ∈ {0,1}` disables the root check only for dummies.

## 3. Exact value conservation over Z

Amounts are 128 committed bits, so `0 <= V < 2^128` holds without a range proof. The model uses two asset slots per 2-in-2-out transaction.

- Slot k takes the asset and amount of input k.
- Each output carries a selector `e`. Its asset must equal `T_0 - e·T_0 + e·T_1` bit by bit, with two ANDs per bit.
- The routed amount for slot 1 is `e AND amount`. Slot 0 receives the remainder, which is affine.
- Each slot checks `amount_in_k = out_0,k + out_1,k + fee_k + pub_k` with a 130-bit four-operand adder and bitwise equality. 130 bits cannot wrap, and `fee` and `pub` are public inputs.

The script accepts a balanced transaction. It rejects a one-unit inflation, an output assigned to the wrong asset slot, and a dummy input carrying value.

The 130-bit check enforces conservation over the integers. Every operand is nonnegative and their sum fits in that width.

## 4. Hash selection

The circuit reserves 256-bit outputs for notes, nullifiers and Merkle nodes. This width alone gives no 135-bit post-quantum guarantee.

| Hash for a 64-byte Merkle node | Committed bits | Assessment |
|---|---:|---|
| **BLAKE3**, keyed by a deployment constant, one block | **17,724** | Recommended. Standard primitive with 256-bit output. |
| SHA3-256, one Keccak-f[1600] | 130,112 | Standard, but about 7.3× BLAKE3 in this model. |
| 3-branch Feistel sponge, 96 rounds, five permutations | 123,264 | Experimental cost comparison only. |
| ~~SIMON-128, one 68-round permutation~~ | 8,704 | **Rejected.** Its 128-bit output is too narrow for the specified digest. |

The Feistel comparison uses three 128-bit branches, a 128-bit rate, four absorbs and one squeeze. The round count is illustrative. The spend model uses BLAKE3.

## 5. Spend circuit (2-in-2-out, BLAKE3, two asset slots)

The calculator builds the non-path part at both depths. It uses the input commitment as a stand-in for the root when counting dummy gating. Each identical Merkle level costs the following.

- 256 fresh sibling bits
- a 512-bit two-AND swap `left = cur - b·cur + b·sib`, `right = cur + sib - left`
- one keyed BLAKE3 node.

| Component | Committed bits |
|---|---:|
| `pk_prf` and `owner_root` hashes, two inputs | 98,614 |
| Input note commitments | 103,074 |
| Nullifiers | 68,572 |
| Dummy gating (rows also add 384 non-witness rows per input) | 512 |
| Output notes, asset selection and amount routing | 104,868 |
| Exact 130-bit conservation, both slots | 516 |
| **Subtotal without Merkle paths** | **376,156** |
| One Merkle level | 18,492 |
| **Total, two paths of depth 32** | **1,559,644** |
| **Total, two paths of depth 40** | **1,855,532** |

The component rows use depth 32. At depth 40, each nullifier commits eight more selector bits. The non-path subtotal increases to 376,172.

Output stealth tags, proof-of-innocence links, memo binding and covenant predicates are not included.

## 6. Native parameters and limits of the checks

The target is at least 135 post-quantum bits under the repository’s [Chailloux–Loyer convention](../../prover/linux-avx512-vulkan-xdna2/README.md) (0.257). The calculator compares native constants with the headers and checks the statistical fold error with exact fractions. No certificate for the complete cash protocol is available here. A fold error bound alone cannot certify the commitments, hiding, digest choices or composition.

| B4 profile | Ring degree | Rank | Fold width | Negative log₂ of Gram plus resampling bound |
|---|---:|---:|---:|---:|
| K = 256 | 256 | 7 | 18 | 135.89 |
| K = 1,024 | 256 | 8 | 19 | 141.89 |

[Stage one](../../prover/libspliff/include/spliff/cone.hpp) uses 65,536-row blocks, 256 Bin1 projection rows and the [CRT primes](../../prover/libspliff/include/spliff/common.hpp) 2,147,483,137 and 2,147,478,017. Both primes are 1 modulo 512. The fold samples integers from −127 through 127. For each profile, the calculator adds the resampling term K/255ᵀ to the coupled symmetric Gram bound in [the parameter checks](../../scripts/verify_params.py). It also checks the honest folded coordinate and Gram magnitudes for the padded circuit counts. These checks assume Boolean rows.

The [outer cascade](../../prover/libspliff/include/spliff/outer_pcs.hpp) uses Q36 = 2³⁶ − 303 = 68,719,476,433, degree 64, extension degree eight and six balanced base-85 digits in [−42, 42]. The fold arities are (96, 20, 8, 5, 4, 4) or (128, 24, 10, 6, 4, 4), respectively. Both use hop ranks (22, 20, 19, 18, 18, 18), six terminal columns, terminal rank 20 and CDT level eight. The response infinity cap is 528,884. The squared norm cap is floor(135 × variance × terminal dimension / 100).

## 7. Privacy and serialization

Every opened column needs masking. A deployment would need to bind the witness, projections, Gram data, cascade and terminal response, and prove hiding for the resulting transcript. There is no cash serializer or verifier. The calculator reports circuit counts only.

## 8. Out of scope

The following remain open.

- aggregation of client proofs
- settlement on Solana or Ethereum
- wallet synchronization or PIR
- mobile proving time
- function privacy for covenant predicates
- a QROM or simulation proof.

Each would need its own implementation and measurement.
