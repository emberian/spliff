import Spliff.UnifiedProtocol
import Spliff.DesignLaws

/-!
# `Spliff.Recursion` — Native `.srel` Recursive Proof Verification & `K`-to-`1` PCD Composition

Mechanizes the exact mathematical foundations of SPLIFF's native `.srel` recursive
verifier (`SPLF60`-inside-`SPLF60`) over `ℤ`, with zero nonlinear multiplication gates
for both fixed-key lattice verification and Euclidean response norm checks:

1. **Zero-Multiplication-Gate `(V8)` 15-Bit Limb Decomposition of Fixed-Key `PM60` Lattice
   Verification (`recursive_pm60_limb15_v8_nowrap_sound`)**:
   - Every fixed child `VerifierKey` entry `A_i ∈ [0, P60)` decomposes uniquely into four
     15-bit public constants `A_i = A_0 + 2^15 A_1 + 2^30 A_2 + 2^45 A_3` (`0 ≤ A_m < 2^15`).
   - Every signed 28-bit response coordinate `z_i ∈ [-2^28, 2^28 - 1]` is represented
     purely linearly in certified bits `z_i = ∑_{l < 14} 2^l b_{lo,i,l} + 2^14 ∑_{l < 14} 2^l b_{hi,i,l} - 2^28 sgn_i`.
   - Each folded partial limb dot-product across `N ≤ 4096` coordinates (`|Z_bit| ≤ 16384`)
     satisfies `|P| ≤ 4096 * (2^15 - 1) * (2^14 - 1) * 16384 < 2^55 < P60 / 2` (and even
     `2 * |P| < P60 / 2`), so every `(V8)` port check lifts unconditionally from `mod P60`
     to exact `ℤ` with **zero nonlinear multiplication gates**.
   - Recombining the four limb sums against integer quotient `Q` (`|Q| ≤ 2^42`) enforces
     exact terminal congruence `(∑_{i < N} A_i z_i + z_2') % P60 = (w + c_T) % P60`
     (both soundness and completeness).
2. **Exact Byte-Table `(V8)` `Shout` Euclidean Norm Verification (`recursive_byte_square_norm_sound`)**:
   - Decomposes each signed 28-bit response coordinate `z_i` (`|z_i| < 2^28`) into sign bit
     plus four unsigned bytes `b_0, b_1, b_2 ∈ [0, 256)`, `b_3 ∈ [0, 16)` certified by
     `(V8)` `d = 1` linear `Shout` byte-square lookups `sq_m = T_sq[b_m] = b_m^2`.
   - Proves exact integer reconstruction of `z_i^2` via both direct byte cross-products AND
     the zero-multiplication polarization identity `2 b_j b_k = (b_j + b_k)^2 - b_j^2 - b_k^2`,
     and enforces `∑_{i < N} z_i^2 ≤ B_v^2` over `ℤ` via non-negative slack bit-decomposition
     `B_v^2 - ∑_{i < N} z_i^2 = ∑_{l < L} 2^l s_l ≥ 0` (soundness and completeness).
3. **`K`-to-`1` Recursive PCD / Aggregation Knowledge-Soundness Composition
   (`recursive_k_to_1_pcd_knowledge_soundness`)**:
   - Inducts on arbitrary tree depth `d : Nat` and branching factor `K : Nat`: an accepting
     depth-`d` root proof either extracts valid witnesses for ALL `K^d` leaf statements or
     exhibits an explicit outer/leaf break, while keeping outer proof size `≤ C_bytes` and
     outer verifier work `≤ C_work` strictly `O(1)` (independent of `K^d`).
   - Proves the exact finite `Frac` additive error budget
     `geomNodes K d * ε_outer + K^d * ε_leaf` (and `(∑_{j < d} K^j) * ε_step` internal /
     `(∑_{j < d + 1} K^j) * ε_step` total) enabled by SPLIFF's square-root-free Wald linear
     extractor, plus a concrete `K = 16, d = 4` (`65,536`-to-`1` compression) 128-bit PQ
     certificate (`< 2^{-133} < 2^{-128}` at `ε_step = 2^{-150}`).
4. **16-Point Cyclic NTT `Slot8` Multiplication (`ntt16_slot8_mul_sound`)**:
   - Since `16 ∣ (P60 - 1)` with primitive 16th root `ω16 = ZETA16` (`ω16^8 = -1`), any
     product of two degree-`< 8` polynomials has degree `≤ 14 < 16`, so 16-point cyclic
     evaluation-interpolation recovers `mulSlot P60 8 (root s) a b` identically using
     **16** scalar base-field multiplications instead of `64` (`4×` smaller in-circuit
     `Slot8` sumcheck verifier), with exact degree-15 non-aliasing and bijective NTT/INTT.
5. **Post-Quantum Pickles Deferred Split-Accumulation Step (`split_accumulation_step_sound`)**:
   - Defers `A_term * z_{prev} = U_{prev}` (`U_{prev} = w_{prev} + c_{prev} * T_{prev}`)
     out of `.srel` (`0` in-circuit lattice-opening gates!), combining `(U_acc, W_acc)` and
     `(U_step, z_step)` via balanced base-`2h` digit decomposition (`W_fold = D_0 + 2h D_1`)
     and 2-column quinary re-folding into `(U_acc', W_acc')` with **strictly invariant**
     norm bound `‖W_acc'‖_∞ ≤ B_inf` and `‖W_acc'‖_2^2 ≤ B_acc^2` (zero exponential blowup!),
     paired with 2-fork extraction directly via `two_column_hop_three_fork_sound`.
6. **Post-Quantum Pickles Unbounded-Depth IVC (`pq_pickles_unbounded_ivc_knowledge_soundness`)**:
   - Inducts on arbitrary chain height `T : Nat`: proves `O(1)` tip receipt bytes and tip
     verifier work independent of `T`, strictly invariant accumulator norm across arbitrary
     `T` folds, full length-`T` state-transition trace extraction `s_0 → ... → s_T` (or
     explicit break at some slot `t ≤ T`), linear Wald error `(T + 1) * (ε_step + ε_acc)`
     with zero square-root compounding, and a concrete `T = 10^9`-block corollary
     (`< 2^{-130} < 2^{-128}` at `ε_step + ε_acc ≤ 2^{-160}`).
-/

namespace Spliff.Recursion

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open Spliff.PaperProofs
open Spliff.SingleRingZeroBridge
open Spliff.UnifiedProtocol

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

/-! ## 1. Zero-Multiplication-Gate `(V8)` 15-Bit Limb Decomposition for `PM60` Verification -/

/-- Four 15-bit public limbs of a field element `a ∈ [0, P60) ⊂ [0, 2^60)`. -/
structure Limb15 where
  a0 : Int
  a1 : Int
  a2 : Int
  a3 : Int

/-- Validity predicate: each of the four 15-bit limbs lies in `[0, 2^15 - 1]`. -/
def Limb15.valid (L : Limb15) : Prop :=
  0 ≤ L.a0 ∧ L.a0 < 2 ^ 15 ∧
  0 ≤ L.a1 ∧ L.a1 < 2 ^ 15 ∧
  0 ≤ L.a2 ∧ L.a2 < 2 ^ 15 ∧
  0 ≤ L.a3 ∧ L.a3 < 2 ^ 15

/-- Integer value reconstructed from four 15-bit limbs. -/
def Limb15.value (L : Limb15) : Int :=
  L.a0 + 2 ^ 15 * L.a1 + 2 ^ 30 * L.a2 + 2 ^ 45 * L.a3

/-- Canonical four-limb 15-bit decomposition of an integer `a`. -/
def decompose15 (a : Int) : Limb15 :=
  ⟨a % 2 ^ 15, (a / 2 ^ 15) % 2 ^ 15, (a / 2 ^ 30) % 2 ^ 15, a / 2 ^ 45⟩

/-- Every canonical `PM60` key entry `a ∈ [0, P60)` decomposes uniquely into four
15-bit non-negative public constants. -/
theorem decompose15_spec (a : Int) (hlo : 0 ≤ a) (hhi : a < (P60 : Int)) :
    let L := decompose15 a
    L.valid ∧ L.value = a ∧ ∀ M : Limb15, M.valid → M.value = a → M = L := by
  have hlt60 : a < 2 ^ 60 := by unfold P60 at hhi; omega
  refine ⟨?_, ?_, ?_⟩
  · unfold Limb15.valid decompose15; dsimp only; omega
  · unfold Limb15.value decompose15; dsimp only; omega
  · rintro ⟨m0, m1, m2, m3⟩ hm heq
    simp only [Limb15.valid, Limb15.value] at hm heq
    unfold decompose15
    congr 1 <;> omega

/-- Value of a 14-bit unsigned integer chunk from 14 weights/bits. -/
def bits14Val (b : Fin 14 → Int) : Int :=
  finSum fun l => (2 : Int) ^ l.val * b l

private theorem sum_pow2_14 :
    (finSum fun l : Fin 14 => (2 : Int) ^ l.val) = 2 ^ 14 - 1 := by
  decide

private theorem bits14Val_nonneg_and_lt (b : Fin 14 → Int)
    (hb : ∀ l, b l = 0 ∨ b l = 1) :
    0 ≤ bits14Val b ∧ bits14Val b < 2 ^ 14 := by
  have aux : ∀ (n : Nat) (f : Fin n → Int),
      (∀ l, f l = 0 ∨ f l = 1) →
      0 ≤ (finSum fun l : Fin n => (2 : Int) ^ l.val * f l) ∧
      (finSum fun l : Fin n => (2 : Int) ^ l.val * f l) < (2 : Int) ^ n := by
    intro n
    induction n with
    | zero => intros; simp [finSum]
    | succ n ih =>
      intro f hf
      rw [finSum, Int.pow_succ]
      dsimp only
      have hprev := ih (fun l => f ⟨l.val, Nat.lt_succ_of_lt l.isLt⟩) (fun l => hf _)
      have hlast := hf ⟨n, Nat.lt_succ_self n⟩
      have hpow : (0 : Int) < 2 ^ n := Int.pow_pos (by decide)
      have h2 : (2 : Int) ^ n * 2 = (2 : Int) ^ n + (2 : Int) ^ n := by grind only
      rcases hlast with h0 | h1
      · rw [h0, Int.mul_zero]; omega
      · rw [h1, Int.mul_one]; omega
  exact aux 14 b hb

private theorem bits14Val_folded_bound (Z : Fin 14 → Int) (B : Nat)
    (hZ : ∀ l, (Z l).natAbs ≤ B) :
    (bits14Val Z).natAbs ≤ (2 ^ 14 - 1) * B := by
  have aux : ∀ (n : Nat) (f : Fin n → Int), (∀ l, (f l).natAbs ≤ B) →
      (finSum fun l : Fin n => (2 : Int) ^ l.val * f l).natAbs ≤ (2 ^ n - 1) * B := by
    intro n
    induction n with
    | zero => intros; simp [finSum]
    | succ n ih =>
      intro f hf
      rw [finSum]
      have htri := Int.natAbs_add_le
        (finSum fun l : Fin n => (2 : Int) ^ l.val * f ⟨l.val, Nat.lt_succ_of_lt l.isLt⟩)
        ((2 : Int) ^ n * f ⟨n, Nat.lt_succ_self n⟩)
      have hprev := ih (fun l => f ⟨l.val, Nat.lt_succ_of_lt l.isLt⟩) (fun l => hf _)
      have hlast : ((2 : Int) ^ n * f ⟨n, Nat.lt_succ_self n⟩).natAbs ≤ 2 ^ n * B := by
        rw [Int.natAbs_mul]
        have h2 : ((2 : Int) ^ n).natAbs = 2 ^ n := by
          have : ((2 : Int) ^ n) = ((2 ^ n : Nat) : Int) := by simp
          rw [this, Int.natAbs_natCast]
        rw [h2]
        exact Nat.mul_le_mul_left (2 ^ n) (hf _)
      have hge1 : 1 ≤ 2 ^ n := Nat.pow_pos (by decide)
      have hadd : (2 ^ n - 1) * B + 2 ^ n * B = (2 ^ (n + 1) - 1) * B := by
        rw [← Nat.add_mul, Nat.pow_succ]
        congr 1; omega
      exact Nat.le_trans htri (hadd ▸ Nat.add_le_add hprev hlast)
  exact aux 14 Z hZ

private theorem limb_dot_folded_bound {N : Nat} (A_m : Fin N → Int) (Z_bits : Fin N → Fin 14 → Int)
    (B : Nat) (hA : ∀ i, 0 ≤ A_m i ∧ A_m i < 2 ^ 15) (hZ : ∀ i l, (Z_bits i l).natAbs ≤ B) :
    (finSum fun i => A_m i * bits14Val (Z_bits i)).natAbs ≤
      N * ((2 ^ 15 - 1) * ((2 ^ 14 - 1) * B)) := by
  induction N with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, Nat.succ_mul]
    have htri := Int.natAbs_add_le
      (finSum fun i : Fin n =>
        A_m ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ * bits14Val (Z_bits ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
      (A_m ⟨n, Nat.lt_succ_self n⟩ * bits14Val (Z_bits ⟨n, Nat.lt_succ_self n⟩))
    have hprev := ih (fun i => A_m ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (fun i => Z_bits ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (fun i => hA _) (fun i => hZ _)
    have haLast : (A_m ⟨n, Nat.lt_succ_self n⟩).natAbs ≤ 2 ^ 15 - 1 := by
      have := hA ⟨n, Nat.lt_succ_self n⟩; omega
    have hzLast : (bits14Val (Z_bits ⟨n, Nat.lt_succ_self n⟩)).natAbs ≤ (2 ^ 14 - 1) * B :=
      bits14Val_folded_bound (Z_bits ⟨n, Nat.lt_succ_self n⟩) B (hZ _)
    have hlast : (A_m ⟨n, Nat.lt_succ_self n⟩ * bits14Val (Z_bits ⟨n, Nat.lt_succ_self n⟩)).natAbs ≤
        (2 ^ 15 - 1) * ((2 ^ 14 - 1) * B) := by
      rw [Int.natAbs_mul]; exact Nat.mul_le_mul haLast hzLast
    omega

private theorem finSum_add_rec {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, finSum, finSum,
      ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    omega

private theorem finSum_sub_rec {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, finSum, finSum,
      ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    omega

private theorem finSum_mul_left_rec {n : Nat} (k : Int) (f : Fin n → Int) :
    finSum (fun i => k * f i) = k * finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, finSum, ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩), Int.mul_add]

/-- **Theorem 1 (`recursive_pm60_limb15_v8_nowrap_sound`)**:
Zero-multiplication-gate `(V8)` 15-bit limb decomposition of fixed-key `PM60` lattice
verification across `N ≤ 4096` coordinates:
1. **Folded `(V8)` No-Wrap Headroom**: For ANY `N ≤ 4096`, ANY 15-bit public limb vector
   `A_m : Fin N → Int` (`0 ≤ A_m i < 2^15`), and ANY folded 14-bit witness chunk
   `Z_bits : Fin N → Fin 14 → Int` (`|Z_bits i l| ≤ 16384`), the partial limb dot-product
   `P = ∑_{i < N} A_m i * (∑_{l < 14} 2^l Z_bits i l)` satisfies:
   - `P.natAbs ≤ 4096 * (2^15 - 1) * (2^14 - 1) * 16384 < 2^55 < P60 / 2`, AND
   - For ANY claimed partial sum `P_claim` with `P_claim.natAbs < 2^55`,
     `(P_claim - P).natAbs < P60 / 2` and `P_claim % P60 = P % P60 → P_claim = P` over `ℤ`!
2. **Exact Integer Recombination & `PM60` Congruence (Soundness + Completeness)**:
   For `A_i ∈ [0, P60)` decomposed into four 15-bit public limbs `(a0, a1, a2, a3)` and
   signed 28-bit response coordinates `z_i = bits14Val b_lo_i + 2^14 * bits14Val b_hi_i - 2^28 * sgn_i`
   (purely linear in certified bits `b_lo, b_hi, sgn ∈ {0, 1}`):
   - Recombining the four limb partial sums reproduces `∑_{i < N} A_i * z_i` identically over `ℤ`,
   - Checking `recomb + z_2' - w - c_T = Q * P60` enforces exact `PM60` terminal verification
     `(∑_{i < N} A_i * z_i + z_2') % P60 = (w + c_T) % P60`, AND
   - Conversely, whenever `(∑_{i < N} A_i * z_i + z_2') % P60 = (w + c_T) % P60` and
     `|z_2'|, |w|, |c_T| < P60`, there exists a unique integer quotient `Q` with `|Q| ≤ 2^42`
     satisfying `recomb + z_2' - w - c_T = Q * P60`! -/
theorem recursive_pm60_limb15_v8_nowrap_sound {N : Nat} (hN : N ≤ 4096) :
    -- (1) Folded `(V8)` partial limb sum strictly `< 2^55 < P60 / 2` with exact mod-P60 lift
    (∀ (A_m : Fin N → Int) (Z_bits : Fin N → Fin 14 → Int) (P_claim : Int),
      (∀ i, 0 ≤ A_m i ∧ A_m i < 2 ^ 15) →
      (∀ i l, (Z_bits i l).natAbs ≤ 16384) →
      P_claim.natAbs < 2 ^ 55 →
      let P := finSum fun i => A_m i * bits14Val (Z_bits i)
      P.natAbs ≤ 4096 * (2 ^ 15 - 1) * (2 ^ 14 - 1) * 16384 ∧
      P.natAbs < 2 ^ 55 ∧
      (P_claim - P).natAbs < P60 / 2 ∧
      (P_claim % (P60 : Int) = P % (P60 : Int) → P_claim = P)) ∧
    -- (2) Exact 4-limb recombination & `PM60` terminal congruence (soundness & completeness with `|Q| ≤ 2^42`)
    (∀ (A : Fin N → Int), (∀ i, 0 ≤ A i ∧ A i < (P60 : Int)) →
      ∀ (b_lo b_hi : Fin N → Fin 14 → Int) (sgn : Fin N → Int),
      (∀ i l, b_lo i l = 0 ∨ b_lo i l = 1) →
      (∀ i l, b_hi i l = 0 ∨ b_hi i l = 1) →
      (∀ i, sgn i = 0 ∨ sgn i = 1) →
      ∀ (z2 w cT : Int),
      z2.natAbs < P60 → w.natAbs < P60 → cT.natAbs < P60 →
      let z : Fin N → Int := fun i =>
        bits14Val (b_lo i) + 2 ^ 14 * bits14Val (b_hi i) - 2 ^ 28 * sgn i
      let limbSum (a_m : Fin N → Int) : Int :=
        (finSum fun i => a_m i * bits14Val (b_lo i)) +
        2 ^ 14 * (finSum fun i => a_m i * bits14Val (b_hi i)) -
        2 ^ 28 * (finSum fun i => a_m i * sgn i)
      let recomb : Int :=
        limbSum (fun i => (decompose15 (A i)).a0) +
        2 ^ 15 * limbSum (fun i => (decompose15 (A i)).a1) +
        2 ^ 30 * limbSum (fun i => (decompose15 (A i)).a2) +
        2 ^ 45 * limbSum (fun i => (decompose15 (A i)).a3)
      recomb = (finSum fun i => A i * z i) ∧
      (∀ Q : Int, recomb + z2 - w - cT = Q * (P60 : Int) →
        ((finSum fun i => A i * z i) + z2) % (P60 : Int) = (w + cT) % (P60 : Int)) ∧
      (((finSum fun i => A i * z i) + z2) % (P60 : Int) = (w + cT) % (P60 : Int) →
        ∃ Q : Int, Q.natAbs ≤ 2 ^ 42 ∧ recomb + z2 - w - cT = Q * (P60 : Int) ∧
          ∀ Q' : Int, recomb + z2 - w - cT = Q' * (P60 : Int) → Q' = Q)) := by
  constructor
  · intro A_m Z_bits P_claim hA hZ hPc
    dsimp only
    let P := finSum fun i => A_m i * bits14Val (Z_bits i)
    have hb1 := limb_dot_folded_bound A_m Z_bits 16384 hA hZ
    have hb2 : P.natAbs ≤ 4096 * (2 ^ 15 - 1) * (2 ^ 14 - 1) * 16384 := by
      have hm := Nat.mul_le_mul_right ((2 ^ 15 - 1) * ((2 ^ 14 - 1) * 16384)) hN
      have hassoc : 4096 * ((2 ^ 15 - 1) * ((2 ^ 14 - 1) * 16384)) =
          4096 * (2 ^ 15 - 1) * (2 ^ 14 - 1) * 16384 := by ac_rfl
      rw [hassoc] at hm
      exact Nat.le_trans hb1 hm
    have hlt55 : P.natAbs < 2 ^ 55 :=
      Nat.lt_of_le_of_lt hb2 (by decide)
    have hdiff : (P_claim - P).natAbs < P60 / 2 :=
      Nat.lt_of_le_of_lt (Int.natAbs_sub_le P_claim P)
        (Nat.lt_of_lt_of_le (Nat.add_lt_add hPc hlt55) (by decide : 2 ^ 55 + 2 ^ 55 ≤ P60 / 2))
    refine ⟨hb2, hlt55, hdiff, fun hmod => ?_⟩
    have hdvd : (P60 : Int) ∣ (P_claim - P) :=
      Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp hmod)
    have hltP : (P_claim - P).natAbs < P60 := Nat.lt_of_lt_of_le hdiff (by decide : P60 / 2 ≤ P60)
    exact Int.sub_eq_zero.mp (Int.eq_zero_of_dvd_of_natAbs_lt_natAbs hdvd hltP)
  · intro A hA b_lo b_hi sgn hb_lo hb_hi hsgn z2 w cT hz2 hw hcT
    dsimp only
    let z : Fin N → Int := fun i =>
      bits14Val (b_lo i) + 2 ^ 14 * bits14Val (b_hi i) - 2 ^ 28 * sgn i
    let limbSum (a_m : Fin N → Int) : Int :=
      (finSum fun i => a_m i * bits14Val (b_lo i)) +
      2 ^ 14 * (finSum fun i => a_m i * bits14Val (b_hi i)) -
      2 ^ 28 * (finSum fun i => a_m i * sgn i)
    have hlimbEq (a_m : Fin N → Int) : limbSum a_m = finSum fun i => a_m i * z i := by
      unfold limbSum
      rw [← finSum_mul_left_rec, ← finSum_mul_left_rec, ← finSum_add_rec, ← finSum_sub_rec]
      congr 1; funext i
      dsimp only [z]
      rw [Int.mul_sub, Int.mul_add]
      have h1 : (2 : Int) ^ 14 * (a_m i * bits14Val (b_hi i)) =
          a_m i * (2 ^ 14 * bits14Val (b_hi i)) := by ac_rfl
      have h2 : (2 : Int) ^ 28 * (a_m i * sgn i) = a_m i * (2 ^ 28 * sgn i) := by ac_rfl
      rw [h1, h2]
    let recomb : Int :=
      limbSum (fun i => (decompose15 (A i)).a0) +
      2 ^ 15 * limbSum (fun i => (decompose15 (A i)).a1) +
      2 ^ 30 * limbSum (fun i => (decompose15 (A i)).a2) +
      2 ^ 45 * limbSum (fun i => (decompose15 (A i)).a3)
    have hrecomb : recomb = finSum fun i => A i * z i := by
      dsimp only [recomb]
      rw [hlimbEq, hlimbEq, hlimbEq, hlimbEq,
        ← finSum_mul_left_rec, ← finSum_mul_left_rec, ← finSum_mul_left_rec,
        ← finSum_add_rec, ← finSum_add_rec, ← finSum_add_rec]
      congr 1; funext i
      have hdec := (decompose15_spec (A i) (hA i).1 (hA i).2).2.1
      unfold Limb15.value at hdec
      have hfac : (decompose15 (A i)).a0 * z i + 2 ^ 15 * ((decompose15 (A i)).a1 * z i) +
          2 ^ 30 * ((decompose15 (A i)).a2 * z i) + 2 ^ 45 * ((decompose15 (A i)).a3 * z i) =
          ((decompose15 (A i)).a0 + 2 ^ 15 * (decompose15 (A i)).a1 +
           2 ^ 30 * (decompose15 (A i)).a2 + 2 ^ 45 * (decompose15 (A i)).a3) * z i := by
        grind only
      rw [hfac, hdec]
    refine ⟨hrecomb, ?_, ?_⟩
    · intro Q hQ
      change recomb + z2 - w - cT = Q * (P60 : Int) at hQ
      rw [hrecomb] at hQ
      apply Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr
      have hsub : (finSum fun i => A i * z i) + z2 - (w + cT) = Q * (P60 : Int) := by omega
      rw [hsub, Int.mul_emod_left]
    · intro hcongr
      have hdvd : (P60 : Int) ∣ (((finSum fun i => A i * z i) + z2) - (w + cT)) :=
        Int.dvd_of_emod_eq_zero (Int.emod_eq_emod_iff_emod_sub_eq_zero.mp hcongr)
      let num : Int := recomb + z2 - w - cT
      have hnumEq : num = ((finSum fun i => A i * z i) + z2) - (w + cT) := by
        dsimp only [num]; rw [hrecomb]; omega
      let Q : Int := num / (P60 : Int)
      have hQmul : num = Q * (P60 : Int) := by
        have h1 := Int.mul_ediv_cancel' (hnumEq ▸ hdvd)
        dsimp only [Q]
        rw [Int.mul_comm] at h1
        exact h1.symm
      -- Bound `|z i| ≤ 2^28` and hence `|num| ≤ 2^42 * P60`
      have hzBnd (i : Fin N) : (z i).natAbs ≤ 2 ^ 28 := by
        have hlo := bits14Val_nonneg_and_lt (b_lo i) (hb_lo i)
        have hhi := bits14Val_nonneg_and_lt (b_hi i) (hb_hi i)
        have hs := hsgn i
        dsimp only [z]
        rcases hs with h0 | h1
        · rw [h0]; omega
        · rw [h1]; omega
      have hdotBnd : (finSum fun i => A i * z i).natAbs ≤ N * (P60 * 2 ^ 28) := by
        have aux : ∀ (n : Nat) (a' z' : Fin n → Int),
            (∀ i, (a' i).natAbs ≤ P60) → (∀ i, (z' i).natAbs ≤ 2 ^ 28) →
            (finSum fun i => a' i * z' i).natAbs ≤ n * (P60 * 2 ^ 28) := by
          intro n
          induction n with
          | zero => intros; simp [finSum]
          | succ n ih =>
            intro a' z' ha' hz'
            rw [finSum, Nat.succ_mul]
            have htri := Int.natAbs_add_le
              (finSum fun i : Fin n => a' ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ * z' ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
              (a' ⟨n, Nat.lt_succ_self n⟩ * z' ⟨n, Nat.lt_succ_self n⟩)
            have hprev := ih (fun i => a' ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
              (fun i => z' ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
              (fun i => ha' _) (fun i => hz' _)
            have hlast : (a' ⟨n, Nat.lt_succ_self n⟩ * z' ⟨n, Nat.lt_succ_self n⟩).natAbs ≤ P60 * 2 ^ 28 := by
              rw [Int.natAbs_mul]; exact Nat.mul_le_mul (ha' _) (hz' _)
            exact Nat.le_trans htri (Nat.add_le_add hprev hlast)
        exact aux N A z (fun i => by have := hA i; omega) hzBnd
      have hnumBnd : num.natAbs ≤ 2 ^ 42 * P60 := by
        have ht1 := Int.natAbs_sub_le (recomb + z2 - w) cT
        have ht2 := Int.natAbs_sub_le (recomb + z2) w
        have ht3 := Int.natAbs_add_le recomb z2
        have hNle : N * (P60 * 2 ^ 28) ≤ 4096 * (P60 * 2 ^ 28) :=
          Nat.mul_le_mul_right _ hN
        have h3P : z2.natAbs + w.natAbs + cT.natAbs ≤ 3 * P60 := by
          have : 3 * P60 = P60 + P60 + P60 := by omega
          rw [this]
          exact Nat.add_le_add (Nat.add_le_add (Nat.le_of_lt hz2) (Nat.le_of_lt hw)) (Nat.le_of_lt hcT)
        have h42 : 4096 * (P60 * 2 ^ 28) + 3 * P60 ≤ 2 ^ 42 * P60 := by
          have h1 : 4096 * (P60 * 2 ^ 28) + 3 * P60 = (4096 * 2 ^ 28 + 3) * P60 := by
            rw [Nat.add_mul]
            exact congrArg (· + 3 * P60) (by ac_rfl)
          rw [h1]
          exact Nat.mul_le_mul_right P60 (by decide)
        have hrecAbs : recomb.natAbs = (finSum fun i => A i * z i).natAbs :=
          congrArg Int.natAbs hrecomb
        rw [hrecAbs] at ht3
        have hchain : num.natAbs ≤ (finSum fun i => A i * z i).natAbs + (z2.natAbs + w.natAbs + cT.natAbs) := by
          have h0 : num.natAbs ≤ (recomb + z2 - w).natAbs + cT.natAbs := ht1
          have h0' : (recomb + z2 - w).natAbs + cT.natAbs ≤ ((recomb + z2).natAbs + w.natAbs) + cT.natAbs :=
            Nat.add_le_add_right ht2 _
          have h0'' : ((recomb + z2).natAbs + w.natAbs) + cT.natAbs ≤
              (((finSum fun i => A i * z i).natAbs + z2.natAbs) + w.natAbs) + cT.natAbs :=
            Nat.add_le_add_right (Nat.add_le_add_right ht3 _) _
          have h0''' := Nat.le_trans (Nat.le_trans h0 h0') h0''
          simpa only [Nat.add_assoc] using h0'''
        exact Nat.le_trans hchain (Nat.le_trans (Nat.add_le_add (Nat.le_trans hdotBnd hNle) h3P) h42)
      have hQle : Q.natAbs ≤ 2 ^ 42 := by
        have hmulAbs : Q.natAbs * P60 = num.natAbs := by
          have := congrArg Int.natAbs hQmul
          rw [Int.natAbs_mul, Int.natAbs_natCast] at this
          exact this.symm
        have hp : 0 < P60 := by decide
        rw [← hmulAbs] at hnumBnd
        exact Nat.le_of_mul_le_mul_right hnumBnd hp
      refine ⟨Q, hQle, hQmul, fun Q' hQ' => ?_⟩
      have hdiff : (Q' - Q) * (P60 : Int) = 0 := by
        rw [Int.sub_mul, ← hQ', ← hQmul]
        exact Int.sub_self num
      have hp0 : (P60 : Int) ≠ 0 := by decide
      have hsub0 := (Int.mul_eq_zero.mp hdiff).resolve_right hp0
      exact Int.sub_eq_zero.mp hsub0

/-! ## 2. Exact Byte-Table `(V8)` `Shout` Euclidean Norm Verification -/

/-- `d = 1` byte-square ROM table `T_sq[v] = v^2` for `v ∈ [0, 255]`. -/
def byteSquareTable (v : Fin 256) : Int := (v.val : Int) * (v.val : Int)

/-- `d = 1` 9-bit sum-square ROM table `T_sq9[v] = v^2` for `v ∈ [0, 510]`, enabling
zero-multiplication polarization `2 b_j b_k = T_sq9[b_j + b_k] - T_sq[b_j] - T_sq[b_k]`. -/
def byteSumSquareTable (v : Fin 511) : Int := (v.val : Int) * (v.val : Int)

/-- Exact integer reconstruction of `z^2` from four unsigned bytes `b0, b1, b2, b3`
and their `d = 1` `Shout` squares `sq0, sq1, sq2, sq3` plus cross terms. -/
def byteQuadSquare (b0 b1 b2 b3 sq0 sq1 sq2 sq3 : Int) : Int :=
  sq0 + 2 ^ 16 * sq1 + 2 ^ 32 * sq2 + 2 ^ 48 * sq3 +
  2 * (2 ^ 8 * (b0 * b1) + 2 ^ 16 * (b0 * b2) +
       2 ^ 24 * (b0 * b3 + b1 * b2) + 2 ^ 32 * (b1 * b3) + 2 ^ 40 * (b2 * b3))

/-- Exact zero-multiplication polarization formula for `z^2` using ONLY `d = 1` `Shout`
table lookups (`T_sq` on 256 entries and `T_sq9` on 511 entries). -/
def bytePolarSquare (sq0 sq1 sq2 sq3 sq01 sq02 sq03 sq12 sq13 sq23 : Int) : Int :=
  sq0 + 2 ^ 16 * sq1 + 2 ^ 32 * sq2 + 2 ^ 48 * sq3 +
  2 ^ 8 * (sq01 - sq0 - sq1) +
  2 ^ 16 * (sq02 - sq0 - sq2) +
  2 ^ 24 * ((sq03 - sq0 - sq3) + (sq12 - sq1 - sq2)) +
  2 ^ 32 * (sq13 - sq1 - sq3) +
  2 ^ 40 * (sq23 - sq2 - sq3)

/-- Non-negative slack value reconstructed from `L` certified bits `s_l ∈ {0, 1}`. -/
def slackVal (L : Nat) (s : Fin L → Int) : Int :=
  finSum fun l => (2 : Int) ^ l.val * s l

private theorem slackVal_nonneg (L : Nat) (s : Fin L → Int)
    (hs : ∀ l, s l = 0 ∨ s l = 1) : 0 ≤ slackVal L s := by
  unfold slackVal
  induction L with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum]
    have hprev := ih (fun l => s ⟨l.val, Nat.lt_succ_of_lt l.isLt⟩) (fun l => hs _)
    have hlast := hs ⟨n, Nat.lt_succ_self n⟩
    have hpow : (0 : Int) ≤ (2 : Int) ^ n := Int.le_of_lt (Int.pow_pos (by decide))
    rcases hlast with h0 | h1
    · rw [h0, Int.mul_zero, Int.add_zero]; exact hprev
    · rw [h1, Int.mul_one]; exact Int.add_nonneg hprev hpow

private theorem slackVal_complete (L : Nat) (v : Nat) (hv : v < 2 ^ L) :
    ∃ s : Fin L → Int, (∀ l, s l = 0 ∨ s l = 1) ∧ slackVal L s = (v : Int) := by
  induction L generalizing v with
  | zero =>
    simp at hv; subst hv
    exact ⟨fun i => absurd i.isLt (Nat.not_lt_zero _), fun i => absurd i.isLt (Nat.not_lt_zero _),
      by simp [slackVal, finSum]⟩
  | succ n ih =>
    let bit := v / 2 ^ n
    let rem := v % 2 ^ n
    have hpowPos : 0 < 2 ^ n := Nat.pow_pos (by decide)
    have hbit : bit = 0 ∨ bit = 1 := by
      have hlt2 : bit < 2 := by
        rw [Nat.pow_succ] at hv
        exact Nat.div_lt_of_lt_mul hv
      cases h : bit with
      | zero => exact Or.inl rfl
      | succ k =>
        rw [h] at hlt2
        have hk : k = 0 := by omega
        subst hk
        exact Or.inr rfl
    have hrem : rem < 2 ^ n := Nat.mod_lt v hpowPos
    obtain ⟨s', hs', hval'⟩ := ih rem hrem
    let s : Fin (n + 1) → Int := fun l =>
      if h : l.val < n then s' ⟨l.val, h⟩ else (bit : Int)
    refine ⟨s, ?_, ?_⟩
    · intro l
      dsimp only [s]
      split
      · exact hs' _
      · rcases hbit with h0 | h1
        · left; omega
        · right; omega
    · unfold slackVal
      rw [finSum]
      have hpref : (finSum fun l : Fin n => (2 : Int) ^ l.val * s ⟨l.val, Nat.lt_succ_of_lt l.isLt⟩) =
          slackVal n s' := by
        unfold slackVal; congr 1; funext l; simp [s, l.isLt]
      have hlast : s ⟨n, Nat.lt_succ_self n⟩ = (bit : Int) := by simp [s]
      rw [hpref, hval', hlast]
      have hdiv : rem + 2 ^ n * bit = v := by
        dsimp only [rem, bit]
        rw [Nat.add_comm]
        exact Nat.div_add_mod v (2 ^ n)
      have hcast : ((rem : Int) + (2 : Int) ^ n * (bit : Int)) = (v : Int) := by
        have h1 : ((rem + 2 ^ n * bit : Nat) : Int) = (v : Int) := congrArg Nat.cast hdiv
        simpa [Int.natCast_add, Int.natCast_mul] using h1
      exact hcast

/-- **Theorem 2 (`recursive_byte_square_norm_sound`)**:
Exact `(V8)` `d = 1` `Shout` byte-table Euclidean norm verification over `ℤ`:
1. **Per-Coordinate Byte-Square & Polarization Soundness**:
   For any signed 28-bit coordinate `z` represented via sign bit `sgn ∈ {0, 1}` and four
   `(V8)` one-hot byte indicators `e0, e1, e2, e3 : Fin 256 → Int` (with `e3` restricted to
   `[0, 15]`) so that `z = (1 - 2 * sgn) * (b0 + 2^8 b1 + 2^16 b2 + 2^24 b3)`:
   - `shout_one_chunk_linear` certifies unique byte values `b_m ∈ [0, 256)` (`b3 < 16`)
     and exact `d = 1` linear `Shout` byte squares `sq_m = ∑_v T_sq[v] e_m(v) = b_m^2`,
   - `|z| < 2^28`,
   - `byteQuadSquare b0 b1 b2 b3 sq0 sq1 sq2 sq3 = z * z` over `ℤ`, AND
   - Using six `d = 1` `Shout` sum-square lookups `sq_jk = T_sq9[b_j + b_k]`,
     `bytePolarSquare ... = z * z` holds over `ℤ` with **zero multiplication gates**!
2. **Global Euclidean Bound `∑_{i < N} z_i^2 ≤ B_v^2` via Non-Negative Slack Bits**:
   - **Soundness**: If `B_v^2 - ∑_{i < N} z_i^2 = slackVal L s` for certified bits
     `s : Fin L → Int` (`s l ∈ {0, 1}`), then `∑_{i < N} z_i^2 ≤ B_v^2` over `ℤ`.
   - **Completeness**: Conversely, whenever `∑_{i < N} z_i^2 ≤ B_v^2` and `B_v^2 < 2^L`,
     there exist bits `s : Fin L → Int` (`s l ∈ {0, 1}`) satisfying
     `B_v^2 - ∑_{i < N} z_i^2 = slackVal L s`! -/
theorem recursive_byte_square_norm_sound :
    -- (1) Per-coordinate byte-table `(V8)` `Shout` square reconstruction (direct & zero-mult polarization)
    (∀ (e0 e1 e2 e3 : Fin 256 → Int) (sgn z : Int),
      (∀ v, e0 v = 0 ∨ e0 v = 1) → ((List.finRange 256).map e0).sum = 1 →
      (∀ v, e1 v = 0 ∨ e1 v = 1) → ((List.finRange 256).map e1).sum = 1 →
      (∀ v, e2 v = 0 ∨ e2 v = 1) → ((List.finRange 256).map e2).sum = 1 →
      (∀ v, e3 v = 0 ∨ e3 v = 1) → ((List.finRange 256).map e3).sum = 1 →
      (∀ v : Fin 256, 16 ≤ v.val → e3 v = 0) →
      (sgn = 0 ∨ sgn = 1) →
      let b0 := ((List.finRange 256).map fun v => (v.val : Int) * e0 v).sum
      let b1 := ((List.finRange 256).map fun v => (v.val : Int) * e1 v).sum
      let b2 := ((List.finRange 256).map fun v => (v.val : Int) * e2 v).sum
      let b3 := ((List.finRange 256).map fun v => (v.val : Int) * e3 v).sum
      let sq0 := ((List.finRange 256).map fun v => byteSquareTable v * e0 v).sum
      let sq1 := ((List.finRange 256).map fun v => byteSquareTable v * e1 v).sum
      let sq2 := ((List.finRange 256).map fun v => byteSquareTable v * e2 v).sum
      let sq3 := ((List.finRange 256).map fun v => byteSquareTable v * e3 v).sum
      z = (1 - 2 * sgn) * (b0 + 2 ^ 8 * b1 + 2 ^ 16 * b2 + 2 ^ 24 * b3) →
      (0 ≤ b0 ∧ b0 < 256 ∧ 0 ≤ b1 ∧ b1 < 256 ∧ 0 ≤ b2 ∧ b2 < 256 ∧ 0 ≤ b3 ∧ b3 < 16) ∧
      z.natAbs < 2 ^ 28 ∧
      (sq0 = b0 * b0 ∧ sq1 = b1 * b1 ∧ sq2 = b2 * b2 ∧ sq3 = b3 * b3) ∧
      byteQuadSquare b0 b1 b2 b3 sq0 sq1 sq2 sq3 = z * z ∧
      ∀ (sq01 sq02 sq03 sq12 sq13 sq23 : Int),
        sq01 = (b0 + b1) * (b0 + b1) → sq02 = (b0 + b2) * (b0 + b2) →
        sq03 = (b0 + b3) * (b0 + b3) → sq12 = (b1 + b2) * (b1 + b2) →
        sq13 = (b1 + b3) * (b1 + b3) → sq23 = (b2 + b3) * (b2 + b3) →
        bytePolarSquare sq0 sq1 sq2 sq3 sq01 sq02 sq03 sq12 sq13 sq23 = z * z) ∧
    -- (2) Global Euclidean norm bound via bit-decomposed slack (soundness + completeness)
    (∀ {N L : Nat} (z : Fin N → Int) (B_v : Nat),
      let normSq := finSum fun i => z i * z i
      ((∃ s : Fin L → Int, (∀ l, s l = 0 ∨ s l = 1) ∧
          (B_v : Int) * (B_v : Int) - normSq = slackVal L s) →
        normSq ≤ (B_v : Int) * (B_v : Int)) ∧
      (normSq ≤ (B_v : Int) * (B_v : Int) → B_v * B_v < 2 ^ L →
        ∃ s : Fin L → Int, (∀ l, s l = 0 ∨ s l = 1) ∧
          (B_v : Int) * (B_v : Int) - normSq = slackVal L s)) := by
  constructor
  · intro e0 e1 e2 e3 sgn z h0 o0 h1 o1 h2 o2 h3 o3 h3hi hsgn
    dsimp only
    intro hz
    have hbyte (e : Fin 256 → Int) (hb : ∀ v, e v = 0 ∨ e v = 1)
        (ho : ((List.finRange 256).map e).sum = 1) :
        ∃ y : Fin 256,
          e y = 1 ∧
          ((List.finRange 256).map fun v => (v.val : Int) * e v).sum = (y.val : Int) ∧
          ((List.finRange 256).map fun v => byteSquareTable v * e v).sum =
            (y.val : Int) * (y.val : Int) := by
      obtain ⟨y, hy1, hval⟩ := shout_one_chunk_linear (fun v : Fin 256 => (v.val : Int)) e hb ho
      obtain ⟨y', hy'1, hsq⟩ := shout_one_chunk_linear byteSquareTable e hb ho
      obtain ⟨y0, hy0, huniq⟩ := (z_onehot_linear_iff e hb).mp ho
      have heq1 : y = y0 := Classical.byContradiction fun hne => by
        have := hy0.2 y hne; omega
      have heq2 : y' = y0 := Classical.byContradiction fun hne => by
        have := hy0.2 y' hne; omega
      have hy'y : y' = y := heq2.trans heq1.symm
      rw [hy'y] at hsq
      exact ⟨y, hy1, hval, hsq⟩
    obtain ⟨y0, _, hb0, hsq0⟩ := hbyte e0 h0 o0
    obtain ⟨y1, _, hb1, hsq1⟩ := hbyte e1 h1 o1
    obtain ⟨y2, _, hb2, hsq2⟩ := hbyte e2 h2 o2
    obtain ⟨y3, hy3_1, hb3, hsq3⟩ := hbyte e3 h3 o3
    have hy3_lt : y3.val < 16 := Classical.byContradiction fun hge => by
      have := h3hi y3 (by omega); omega
    have hrng : 0 ≤ (y0.val : Int) ∧ (y0.val : Int) < 256 ∧
        0 ≤ (y1.val : Int) ∧ (y1.val : Int) < 256 ∧
        0 ≤ (y2.val : Int) ∧ (y2.val : Int) < 256 ∧
        0 ≤ (y3.val : Int) ∧ (y3.val : Int) < 16 := by
      have := y0.isLt; have := y1.isLt; have := y2.isLt; omega
    let mag : Int := (y0.val : Int) + 2 ^ 8 * (y1.val : Int) +
      2 ^ 16 * (y2.val : Int) + 2 ^ 24 * (y3.val : Int)
    have hmagLt : 0 ≤ mag ∧ mag < 2 ^ 28 := by dsimp only [mag]; omega
    have hzEq : z = (1 - 2 * sgn) * mag := by rw [hz, hb0, hb1, hb2, hb3]
    have hsignSq : (1 - 2 * sgn) * (1 - 2 * sgn) = 1 := by
      rcases hsgn with rfl | rfl <;> decide
    have hzAbs : z.natAbs < 2 ^ 28 := by
      rw [hzEq]
      rcases hsgn with rfl | rfl <;> omega
    have hzSq : z * z = mag * mag := by
      rw [hzEq]
      have h1 : ((1 - 2 * sgn) * mag) * ((1 - 2 * sgn) * mag) =
          ((1 - 2 * sgn) * (1 - 2 * sgn)) * (mag * mag) := by ac_rfl
      rw [h1, hsignSq, Int.one_mul]
    rw [hb0, hb1, hb2, hb3, hsq0, hsq1, hsq2, hsq3]
    refine ⟨hrng, hzAbs, ⟨rfl, rfl, rfl, rfl⟩, ?_, ?_⟩
    · rw [hzSq]
      unfold byteQuadSquare
      dsimp only [mag]
      grind only
    · intro sq01 sq02 sq03 sq12 sq13 sq23 e01 e02 e03 e12 e13 e23
      rw [hzSq, e01, e02, e03, e12, e13, e23]
      unfold bytePolarSquare
      dsimp only [mag]
      grind only
  · intro N L z B_v
    dsimp only
    have hnn : 0 ≤ finSum fun i => z i * z i := by
      have aux : ∀ (n : Nat) (f : Fin n → Int), 0 ≤ finSum fun i => f i * f i := by
        intro n
        induction n with
        | zero => intros; simp [finSum]
        | succ n ih =>
          intro f; rw [finSum]
          exact Int.add_nonneg (ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)) (mul_self_nonneg _)
      exact aux N z
    constructor
    · rintro ⟨s, hs, heq⟩
      have hsnn := slackVal_nonneg L s hs
      omega
    · intro hle hlt
      let diff : Int := (B_v : Int) * (B_v : Int) - finSum fun i => z i * z i
      have hdiff_nn : 0 ≤ diff := by dsimp only [diff]; omega
      have hdiff_lt : diff.toNat < 2 ^ L := by
        have : diff ≤ (B_v : Int) * (B_v : Int) := by dsimp only [diff]; omega
        have hcast : ((B_v * B_v : Nat) : Int) = (B_v : Int) * (B_v : Int) := Int.natCast_mul B_v B_v
        omega
      obtain ⟨s, hs, hval⟩ := slackVal_complete L diff.toNat hdiff_lt
      refine ⟨s, hs, ?_⟩
      rw [hval]
      dsimp only [diff]
      omega

/-! ## 3. `K`-to-`1` Recursive PCD / Aggregation Knowledge-Soundness Composition -/

/-- Abstract `SPLF60` recursive PCD scheme parameterized by branching factor `K`,
with constant outer proof size bound `C_bytes` and outer verification work bound `C_work`. -/
structure PcdScheme (K : Nat) where
  Stmt : Type
  Wit : Type
  Proof : Type
  VK : Type
  Rel : Stmt → Wit → Prop
  /-- Predicate binding an aggregated node statement to its `K` child statements
  (e.g., digest of child statement digests + child VK). -/
  AggStmt : Stmt → (Fin K → Stmt) → Prop
  Verify : VK → Stmt → Proof → Bool
  /-- Outer `SPLF60` receipt size (bytes) and verification work (field ops / CU). -/
  proofBytes : Proof → Nat
  verifyWork : VK → Proof → Nat
  C_bytes : Nat
  C_work : Nat
  constSize : ∀ π, proofBytes π ≤ C_bytes
  constWork : ∀ vk π, verifyWork vk π ≤ C_work

/-- Exact geometric count of internal aggregation nodes `∑_{j < d} K^j` in a depth-`d`
`K`-ary recursive PCD tree (`geomNodes K 0 = 0`, `geomNodes K (d + 1) = 1 + K * geomNodes K d`). -/
def geomNodes (K : Nat) : Nat → Nat
  | 0 => 0
  | d + 1 => 1 + K * geomNodes K d

/-- Exact equality `geomNodes K d = ∑_{j < d} K^j`. -/
theorem geomNodes_eq_sum_pow (K d : Nat) :
    geomNodes K d = (List.range d).foldr (fun j acc => K ^ j + acc) 0 := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [geomNodes, ih]
    have hshift : ∀ n, K * (List.range n).foldr (fun j acc => K ^ j + acc) 0 =
        (List.range n).foldr (fun j acc => K ^ (j + 1) + acc) 0 := by
      intro n
      have aux : ∀ l : List Nat, K * l.foldr (fun j acc => K ^ j + acc) 0 =
          l.foldr (fun j acc => K ^ (j + 1) + acc) 0 := by
        intro l
        induction l with
        | nil => simp
        | cons x xs ihx =>
          simp only [List.foldr_cons, Nat.mul_add, ihx, Nat.pow_succ, Nat.mul_comm (K ^ x) K]
      exact aux (List.range n)
    have hstep : ∀ n,
        1 + (List.range n).foldr (fun j acc => K ^ (j + 1) + acc) 0 =
        (List.range (n + 1)).foldr (fun j acc => K ^ j + acc) 0 := by
      intro n
      induction n with
      | zero => simp
      | succ n ihn =>
        have hfold_snoc : ∀ (l : List Nat) (a : Nat) (f : Nat → Nat),
            (l ++ [a]).foldr (fun j acc => f j + acc) 0 =
            l.foldr (fun j acc => f j + acc) 0 + f a := by
          intro l a f
          induction l with
          | nil => simp
          | cons x xs ihl => simp only [List.cons_append, List.foldr_cons, ihl, Nat.add_assoc]
        rw [List.range_succ, List.range_succ, hfold_snoc, hfold_snoc, ← Nat.add_assoc, ihn]
    rw [hshift d, hstep d]

/-- Closed-form geometric identity `(K - 1) * geomNodes K d + 1 = K ^ d` for `1 ≤ K`. -/
theorem geomNodes_closed (K d : Nat) (hK : 1 ≤ K) :
    (K - 1) * geomNodes K d + 1 = K ^ d := by
  induction d with
  | zero => simp [geomNodes]
  | succ d ih =>
    rw [geomNodes, Nat.mul_add, Nat.mul_one, Nat.pow_succ, Nat.mul_comm (K ^ d) K]
    have hmul : (K - 1) * (K * geomNodes K d) = K * ((K - 1) * geomNodes K d) := by ac_rfl
    have hKmul : K * ((K - 1) * geomNodes K d + 1) = K * K ^ d := congrArg (K * ·) ih
    rw [Nat.mul_add, Nat.mul_one] at hKmul
    omega

/-- Depth-`d` statement-tree binding predicate: `TreeBound P d root leaves` states that
`root` recursively commits to the `K^d` leaf statements `leaves : Fin (K^d) → P.Stmt`. -/
def TreeBound {K : Nat} (P : PcdScheme K) :
    (d : Nat) → P.Stmt → (Fin (K ^ d) → P.Stmt) → Prop
  | 0, root, leaves => root = leaves ⟨0, by simp⟩
  | d + 1, root, leaves =>
    ∃ childStmts : Fin K → P.Stmt,
      P.AggStmt root childStmts ∧
      ∀ k : Fin K,
        TreeBound P d (childStmts k) (fun i =>
          leaves ⟨k.val * K ^ d + i.val, by
            have hk := k.isLt; have hi := i.isLt
            rw [Nat.pow_succ, Nat.mul_comm (K ^ d) K]
            have h1 : (k.val + 1) * K ^ d ≤ K * K ^ d := Nat.mul_le_mul_right (K ^ d) hk
            rw [Nat.add_mul, Nat.one_mul] at h1
            omega⟩)

/-- Exact `Frac` recursive tree soundness error budget across depth `d` with branching
factor `K`: `geomNodes K d` internal aggregation steps (each bounded by `ε_outer`) plus
`K^d` leaf extractions (each bounded by `ε_leaf`). -/
def treeErr (K d : Nat) (ε_outer ε_leaf : Frac) : Frac :=
  ((geomNodes K d : Nat) : Frac) * ε_outer + ((K ^ d : Nat) : Frac) * ε_leaf

private theorem frac_mul_le_mul_local {a b c d : Frac} (hab : a ≤ b) (hcd : c ≤ d) :
    a * c ≤ b * d := by
  rw [Frac.le_def] at hab hcd ⊢
  change (a.num * c.num) * (b.den * d.den) ≤ (b.num * d.num) * (a.den * c.den)
  calc (a.num * c.num) * (b.den * d.den)
      = (a.num * b.den) * (c.num * d.den) := by ac_rfl
    _ ≤ (b.num * a.den) * (d.num * c.den) := Nat.mul_le_mul hab hcd
    _ = (b.num * d.num) * (a.den * c.den) := by ac_rfl

/-- **Theorem 3 (`recursive_k_to_1_pcd_knowledge_soundness`)**:
Complete `$K$-to-$1$` Recursive PCD / Aggregation Knowledge-Soundness Composition for
arbitrary branching factor `K : Nat` and arbitrary recursion depth `d : Nat`:
1. **Depth-`d` Deterministic Tree Witness Extraction**:
   Given a leaf knowledge extractor (depth `0`: `Verify vk_0 stmt π = true → (∃ w, Rel stmt w) ∨ BreakLeaf`)
   and an in-circuit `.srel` step extractor (depth `j + 1`: `Verify vk_{j+1} stmt π = true →
   (∃ childStmts childProofs, AggStmt stmt childStmts ∧ ∀ k, Verify vk_j (childStmts k) (childProofs k) = true) ∨ BreakOuter j`),
   ANY single accepting root proof `Verify vk_d rootStmt rootProof = true` yields EITHER:
   - Valid witnesses `leafWits : Fin (K^d) → Wit` satisfying `P.Rel (leafStmts i) (leafWits i)` for
     **ALL `K^d` leaf statements** committed by `TreeBound P d rootStmt leafStmts`, OR
   - An explicit break (`BreakLeaf` at a leaf OR `BreakOuter j` at some internal level `j < d`).
2. **Strictly `O(1)` Constant Proof Size & Verifier Work**:
   `P.proofBytes rootProof ≤ P.C_bytes` and `P.verifyWork (vk d) rootProof ≤ P.C_work`,
   completely independent of `K` and `d` (`K^d` compressed into `1` single `SPLF60` receipt!).
3. **Exact Linear-Additive `Frac` Error Composition (Enabled by Wald Square-Root-Free Uniqueness)**:
   - Recurrence: `Frac.eqv (treeErr K (d + 1) ε_outer ε_leaf) (ε_outer + (K : Frac) * treeErr K d ε_outer ε_leaf)`,
   - Unified single-parameter bound: if `ε_outer ≤ ε_step` and `ε_leaf ≤ ε_step`, then
     `treeErr K d ε_outer ε_leaf ≤ ((geomNodes K (d + 1) : Nat) : Frac) * ε_step`
     (and for internal-only aggregation with `ε_leaf = 0`, `treeErr K d ε_step 0 ≤ ((geomNodes K d : Nat) : Frac) * ε_step`),
   - Concrete `65,536`-to-`1` (`K = 16, d = 4`) 128-bit PQ certificate:
     `16 ^ 4 = 65536 ∧ geomNodes 16 4 = 4369 ∧ treeErr 16 4 (Frac.twoNeg 150) (Frac.twoNeg 150) < Frac.twoNeg 133`! -/
theorem recursive_k_to_1_pcd_knowledge_soundness {K : Nat} (P : PcdScheme K)
    (vk : Nat → P.VK)
    (BreakLeaf : P.Stmt → P.Proof → Prop)
    (BreakOuter : Nat → P.Stmt → P.Proof → Prop)
    (hLeafExt : ∀ s π, P.Verify (vk 0) s π = true →
      (∃ w : P.Wit, P.Rel s w) ∨ BreakLeaf s π)
    (hStepExt : ∀ j s π, P.Verify (vk (j + 1)) s π = true →
      (∃ (cs : Fin K → P.Stmt) (cπ : Fin K → P.Proof),
        P.AggStmt s cs ∧ ∀ k : Fin K, P.Verify (vk j) (cs k) (cπ k) = true) ∨
      BreakOuter j s π) :
    -- (1) Depth-`d` tree extraction + (2) strictly O(1) outer proof size & verifier work
    (∀ (d : Nat) (rootStmt : P.Stmt) (rootProof : P.Proof),
      P.Verify (vk d) rootStmt rootProof = true →
      P.proofBytes rootProof ≤ P.C_bytes ∧
      P.verifyWork (vk d) rootProof ≤ P.C_work ∧
      ((∃ (leafStmts : Fin (K ^ d) → P.Stmt) (leafWits : Fin (K ^ d) → P.Wit),
          TreeBound P d rootStmt leafStmts ∧
          ∀ i : Fin (K ^ d), P.Rel (leafStmts i) (leafWits i)) ∨
       (∃ s π, BreakLeaf s π) ∨
       (∃ j, j < d ∧ ∃ s π, BreakOuter j s π))) ∧
    -- (3) Exact additive `Frac` error recurrence, unified `(∑_{j < d+1} K^j) * ε_step` bound,
    --     and concrete 65,536-to-1 (`K = 16, d = 4`) 128-bit PQ certificate
    (∀ (d : Nat) (ε_outer ε_leaf ε_step : Frac),
      Frac.eqv (treeErr K (d + 1) ε_outer ε_leaf)
        (ε_outer + ((K : Nat) : Frac) * treeErr K d ε_outer ε_leaf) ∧
      (ε_outer ≤ ε_step → ε_leaf ≤ ε_step →
        treeErr K d ε_outer ε_leaf ≤ ((geomNodes K (d + 1) : Nat) : Frac) * ε_step) ∧
      treeErr K d ε_step 0 ≤ ((geomNodes K d : Nat) : Frac) * ε_step) ∧
    (16 ^ 4 = 65536 ∧ geomNodes 16 4 = 4369 ∧
      treeErr 16 4 (Frac.twoNeg 150) (Frac.twoNeg 150) < Frac.twoNeg 133) := by
  have hExtract : ∀ (d : Nat) (rootStmt : P.Stmt) (rootProof : P.Proof),
      P.Verify (vk d) rootStmt rootProof = true →
      (∃ (leafStmts : Fin (K ^ d) → P.Stmt) (leafWits : Fin (K ^ d) → P.Wit),
          TreeBound P d rootStmt leafStmts ∧
          ∀ i : Fin (K ^ d), P.Rel (leafStmts i) (leafWits i)) ∨
      (∃ s π, BreakLeaf s π) ∨
      (∃ j, j < d ∧ ∃ s π, BreakOuter j s π) := by
    intro d
    induction d with
    | zero =>
      intro s π hok
      rcases hLeafExt s π hok with ⟨w, hw⟩ | hbrk
      · left
        refine ⟨fun _ => s, fun _ => w, rfl, fun _ => hw⟩
      · exact .inr (.inl ⟨s, π, hbrk⟩)
    | succ d ih =>
      intro s π hok
      rcases hStepExt d s π hok with ⟨cs, cπ, hagg, hchildren⟩ | hbrk
      · -- Apply IH to each of the `K` children
        have hch : ∀ k : Fin K,
            (∃ (ls : Fin (K ^ d) → P.Stmt) (lw : Fin (K ^ d) → P.Wit),
              TreeBound P d (cs k) ls ∧ ∀ i, P.Rel (ls i) (lw i)) ∨
            (∃ s' π', BreakLeaf s' π') ∨
            (∃ j, j < d ∧ ∃ s' π', BreakOuter j s' π') :=
          fun k => ih (cs k) (cπ k) (hchildren k)
        by_cases hbreak : (∃ s' π', BreakLeaf s' π') ∨ (∃ j, j < d ∧ ∃ s' π', BreakOuter j s' π')
        · rcases hbreak with hbl | ⟨j, hjd, hbo⟩
          · exact .inr (.inl hbl)
          · exact .inr (.inr ⟨j, Nat.lt_succ_of_lt hjd, hbo⟩)
        · left
          have hall : ∀ k : Fin K,
              ∃ (ls : Fin (K ^ d) → P.Stmt) (lw : Fin (K ^ d) → P.Wit),
                TreeBound P d (cs k) ls ∧ ∀ i, P.Rel (ls i) (lw i) := by
            intro k
            rcases hch k with hgood | hbl | hbo
            · exact hgood
            · exact False.elim (hbreak (.inl hbl))
            · exact False.elim (hbreak (.inr hbo))
          -- Assemble `K` child arrays of length `K^d` into one array of length `K^{d+1}`
          by_cases h0 : K = 0
          · subst h0
            refine ⟨fun i => absurd i.isLt (by simp), fun i => absurd i.isLt (by simp),
              ⟨cs, hagg, fun k => absurd k.isLt (Nat.not_lt_zero _)⟩,
              fun i => absurd i.isLt (by simp)⟩
          have hKpos : 0 < K := Nat.pos_of_ne_zero h0
          have hKdPos : 0 < K ^ d := Nat.pow_pos hKpos
          let childS (k : Fin K) : Fin (K ^ d) → P.Stmt := (hall k).choose
          let childW (k : Fin K) : Fin (K ^ d) → P.Wit := (hall k).choose_spec.choose
          have hChildSpec (k : Fin K) :
              TreeBound P d (cs k) (childS k) ∧ ∀ i, P.Rel (childS k i) (childW k i) :=
            (hall k).choose_spec.choose_spec
          let leafStmts : Fin (K ^ (d + 1)) → P.Stmt := fun idx =>
            let k : Fin K := ⟨idx.val / K ^ d,
              Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.pow_succ K d))⟩
            let i : Fin (K ^ d) := ⟨idx.val % K ^ d, Nat.mod_lt _ hKdPos⟩
            childS k i
          let leafWits : Fin (K ^ (d + 1)) → P.Wit := fun idx =>
            let k : Fin K := ⟨idx.val / K ^ d,
              Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.pow_succ K d))⟩
            let i : Fin (K ^ d) := ⟨idx.val % K ^ d, Nat.mod_lt _ hKdPos⟩
            childW k i
          refine ⟨leafStmts, leafWits, ⟨cs, hagg, fun k => ?_⟩, fun idx => (hChildSpec _).2 _⟩
          have heq : (fun i : Fin (K ^ d) =>
              leafStmts ⟨k.val * K ^ d + i.val, by
                have hk := k.isLt; have hi := i.isLt
                rw [Nat.pow_succ, Nat.mul_comm (K ^ d) K]
                have h1 : (k.val + 1) * K ^ d ≤ K * K ^ d := Nat.mul_le_mul_right (K ^ d) hk
                rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩) = childS k := by
            funext i
            dsimp only [leafStmts]
            have hdiv : (k.val * K ^ d + i.val) / K ^ d = k.val := by
              rw [Nat.add_comm, Nat.add_mul_div_right _ _ hKdPos, Nat.div_eq_of_lt i.isLt, Nat.zero_add]
            have hmod : (k.val * K ^ d + i.val) % K ^ d = i.val := by
              rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt i.isLt]
            have hkEq : (⟨(k.val * K ^ d + i.val) / K ^ d, by
                have h1 : (k.val + 1) * K ^ d ≤ K * K ^ d := Nat.mul_le_mul_right (K ^ d) k.isLt
                rw [Nat.add_mul, Nat.one_mul] at h1
                have hi := i.isLt
                have hcomm : K * K ^ d = K ^ d * K := Nat.mul_comm _ _
                exact Nat.div_lt_of_lt_mul (by omega)⟩ : Fin K) = k := Fin.ext hdiv
            have hiEq : (⟨(k.val * K ^ d + i.val) % K ^ d, Nat.mod_lt _ hKdPos⟩ : Fin (K ^ d)) = i :=
              Fin.ext hmod
            rw [hkEq, hiEq]
          rw [heq]
          exact (hChildSpec k).1
      · exact .inr (.inr ⟨d, Nat.lt_succ_self d, s, π, hbrk⟩)
  refine ⟨fun d rootStmt rootProof hok =>
    ⟨P.constSize rootProof, P.constWork (vk d) rootProof, hExtract d rootStmt rootProof hok⟩,
    ?_, ?_⟩
  · intro d ε_outer ε_leaf ε_step
    refine ⟨?_, ?_, ?_⟩
    · -- Exact `Frac.eqv` recurrence for `treeErr K (d + 1)`
      unfold treeErr Frac.eqv
      simp only [geomNodes, Nat.pow_succ, HAdd.hAdd, Add.add, HMul.hMul, Mul.mul]
      -- Pure `Nat` polynomial identity in `ε_outer.{num,den}`, `ε_leaf.{num,den}`, `K`, `geomNodes K d`, `K^d`
      have hL :
          ((1 + K * geomNodes K d) * ε_outer.num * (1 * ε_leaf.den) +
            K ^ d * K * ε_leaf.num * (1 * ε_outer.den)) *
            (ε_outer.den * (1 * (1 * ε_outer.den * (1 * ε_leaf.den)))) =
          (ε_outer.num * (1 * (1 * ε_outer.den * (1 * ε_leaf.den))) +
            K * (geomNodes K d * ε_outer.num * (1 * ε_leaf.den) +
              K ^ d * ε_leaf.num * (1 * ε_outer.den)) * ε_outer.den) *
            (1 * ε_outer.den * (1 * ε_leaf.den)) := by
        simp only [Nat.one_mul, Nat.add_mul, Nat.mul_add]
        have t1 : ε_outer.num * ε_leaf.den * (ε_outer.den * (ε_outer.den * ε_leaf.den)) =
            ε_outer.num * (ε_outer.den * ε_leaf.den) * (ε_outer.den * ε_leaf.den) := by ac_rfl
        have t2 : K * geomNodes K d * ε_outer.num * ε_leaf.den * (ε_outer.den * (ε_outer.den * ε_leaf.den)) =
            K * (geomNodes K d * ε_outer.num * ε_leaf.den) * ε_outer.den * (ε_outer.den * ε_leaf.den) := by
          ac_rfl
        have t3 : K ^ d * K * ε_leaf.num * ε_outer.den * (ε_outer.den * (ε_outer.den * ε_leaf.den)) =
            K * (K ^ d * ε_leaf.num * ε_outer.den) * ε_outer.den * (ε_outer.den * ε_leaf.den) := by
          ac_rfl
        rw [t1, t2, t3, Nat.add_assoc]
      exact hL
    · -- Unified single-parameter bound: `treeErr K d ε_outer ε_leaf ≤ geomNodes K (d + 1) * ε_step`
      intro ho hl
      have h1 : treeErr K d ε_outer ε_leaf ≤
          ((geomNodes K d : Nat) : Frac) * ε_step + ((K ^ d : Nat) : Frac) * ε_step :=
        Frac.add_le_add (frac_mul_le_mul_local (Frac.le_refl _) ho)
          (frac_mul_le_mul_local (Frac.le_refl _) hl)
      have hsumEq : geomNodes K d + K ^ d = geomNodes K (d + 1) := by
        have h1' := geomNodes_eq_sum_pow K d
        have h2' := geomNodes_eq_sum_pow K (d + 1)
        have hsnoc : ∀ (l : List Nat) (a : Nat),
            (l ++ [a]).foldr (fun j acc => K ^ j + acc) 0 =
            l.foldr (fun j acc => K ^ j + acc) 0 + K ^ a := by
          intro l a; induction l with
          | nil => simp
          | cons x xs ih => simp only [List.cons_append, List.foldr_cons, ih, Nat.add_assoc]
        rw [h1', h2', List.range_succ, hsnoc]
      have h2 : ((geomNodes K d : Nat) : Frac) * ε_step + ((K ^ d : Nat) : Frac) * ε_step ≤
          ((geomNodes K (d + 1) : Nat) : Frac) * ε_step := by
        rw [← hsumEq, Frac.le_def]
        change (geomNodes K d * ε_step.num * (1 * ε_step.den) +
            K ^ d * ε_step.num * (1 * ε_step.den)) * (1 * ε_step.den) ≤
          ((geomNodes K d + K ^ d) * ε_step.num) * (1 * ε_step.den * (1 * ε_step.den))
        simp only [Nat.one_mul, Nat.add_mul]
        exact Nat.le_of_eq (by congr 1 <;> ac_rfl)
      exact Frac.le_trans h1 h2
    · -- Internal-only aggregation (`ε_leaf = 0`): `treeErr K d ε_step 0 ≤ geomNodes K d * ε_step`
      unfold treeErr
      rw [Frac.le_def]
      change (geomNodes K d * ε_step.num * (1 * 1) + K ^ d * 0 * (1 * ε_step.den)) * (1 * ε_step.den) ≤
        (geomNodes K d * ε_step.num) * (1 * ε_step.den * (1 * 1))
      simp only [Nat.mul_zero, Nat.zero_mul, Nat.add_zero, Nat.mul_one, Nat.one_mul]
      exact Nat.le_of_eq (by ac_rfl)
  · -- Concrete `65,536`-to-`1` (`K = 16, d = 4`) 128-bit PQ certificate
    refine ⟨by decide, by decide, ?_⟩
    unfold treeErr Frac.twoNeg
    rw [Frac.lt_def]
    change (geomNodes 16 4 * 1 * (1 * 2 ^ 150) + 16 ^ 4 * 1 * (1 * 2 ^ 150)) * 2 ^ 133 <
      1 * (1 * 2 ^ 150 * (1 * 2 ^ 150))
    have hcoeff : geomNodes 16 4 + 16 ^ 4 = 69905 := by decide
    have hlt17 : 69905 < 2 ^ 17 := by decide
    have h150 : 2 ^ 17 * 2 ^ 133 = 2 ^ 150 := by rw [← Nat.pow_add]
    have hL : (geomNodes 16 4 * 1 * (1 * 2 ^ 150) + 16 ^ 4 * 1 * (1 * 2 ^ 150)) * 2 ^ 133 =
        69905 * 2 ^ 133 * 2 ^ 150 := by
      simp only [Nat.mul_one, Nat.one_mul]
      rw [← Nat.add_mul, hcoeff]
    have hR : 1 * (1 * 2 ^ 150 * (1 * 2 ^ 150)) = (2 ^ 17 * 2 ^ 133) * 2 ^ 150 := by
      simp only [Nat.one_mul, h150]
    rw [hL, hR]
    exact Nat.mul_lt_mul_of_pos_right
      (Nat.mul_lt_mul_of_pos_right hlt17 (Nat.pow_pos (by decide)))
      (Nat.pow_pos (by decide))

/-! ## 4. 16-Point Cyclic NTT `Slot8` Multiplication (`4×` Smaller In-Circuit Verifier) -/

/-- Primitive 16th root of unity in `𝔽_{P60}` (`ω16^8 = -1`, `ω16^16 = 1`). -/
def ω16 : F := Fin.ofNat P60 ZETA16

/-- Multiplicative inverse of `16` in `𝔽_{P60}` (`P60 = 16 * (2^56 - 25) + 1`). -/
def inv16 : F := Fin.ofNat P60 (P60 - (2 ^ 56 - 25))

private theorem ω16_pow_add (a b : Nat) : ω16 ^ (a + b) = ω16 ^ a * ω16 ^ b := by
  induction b with
  | zero =>
    rw [Nat.add_zero, Lean.Grind.Semiring.pow_zero]
    grind only
  | succ b ih =>
    rw [Nat.add_succ, Lean.Grind.Semiring.pow_succ, Lean.Grind.Semiring.pow_succ, ih]
    grind only

private theorem ω16_pow_mul (a b : Nat) : ω16 ^ (a * b) = (ω16 ^ a) ^ b := by
  induction b with
  | zero =>
    rw [Nat.mul_zero, Lean.Grind.Semiring.pow_zero, Lean.Grind.Semiring.pow_zero]
  | succ b ih =>
    rw [Nat.mul_succ, ω16_pow_add, Lean.Grind.Semiring.pow_succ, ih]

private theorem ω16_pow16 : ω16 ^ 16 = 1 := zeta16_order.2.2.2.2.1

private theorem ω16_pow_mod16 (n : Nat) : ω16 ^ n = ω16 ^ (n % 16) := by
  have hdiv : n = 16 * (n / 16) + n % 16 := (Nat.div_add_mod n 16).symm
  have hone : ∀ k : Nat, (1 : F) ^ k = 1 := by
    intro k; induction k with
    | zero => exact Lean.Grind.Semiring.pow_zero 1
    | succ k ih => rw [Lean.Grind.Semiring.pow_succ, ih]; grind only
  conv => lhs; rw [hdiv]
  rw [ω16_pow_add, ω16_pow_mul, ω16_pow16, hone]
  grind only

private theorem ω16_pow_mul_mod16 (a b : Nat) :
    ω16 ^ (a % 16) * ω16 ^ (b % 16) = ω16 ^ ((a + b) % 16) := by
  rw [← ω16_pow_mod16 a, ← ω16_pow_mod16 b, ← ω16_pow_add, ← ω16_pow_mod16]

/-- Exact 16-point orthogonality over `𝔽_{P60}`: `inv16 * ∑_{t < 16} ω16^{d·t} = δ_{d,0}`. -/
private theorem ntt16_orth :
    ∀ d : Fin 16,
      inv16 * sumFq P60 16 (fun t => ω16 ^ ((d.val * t) % 16)) =
        if d.val = 0 then 1 else 0 := by
  decide +kernel

/-- Dual exponent congruence modulo 16 for the inverse-then-forward 16-point NTT roundtrip. -/
private theorem mod16_dual_exp :
    ∀ m s t : Fin 16,
      (((16 - m.val) % 16) * s.val + m.val * t.val) % 16 =
      (((t.val + (16 - s.val) % 16) % 16) * m.val) % 16 := by
  decide +kernel

private theorem sumFq_zero_fn (n : Nat) : sumFq P60 n (fun _ => (0 : F)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumFq, ih]; decide

private theorem sumFq_ite_eq (n c : Nat) (f : Nat → F) :
    sumFq P60 n (fun j => if j = c then f j else 0) = if c < n then f c else 0 := by
  induction n with
  | zero => simp [sumFq]
  | succ n ih =>
    rw [sumFq, ih]
    by_cases hcn : c = n
    · subst hcn
      have h1 : ¬ (c < c) := Nat.lt_irrefl c
      have h2 : c < c + 1 := Nat.lt_succ_self c
      simp only [h1, h2, ↓reduceIte]
      grind only
    · have hne : ¬ (n = c) := Ne.symm hcn
      have hiff : (c < n + 1) ↔ (c < n) := by omega
      simp only [hne, ↓reduceIte, hiff]
      grind only

/-- 16-point forward cyclic NTT of a zero-padded degree-`< 8` `Slot8` polynomial
(purely linear in `a`: 0 multiplication gates!). -/
def ntt16Eval8 (a : SlotRing P60 8) (t : Fin 16) : F :=
  sumFq P60 8 (fun i => a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((i * t.val) % 16))

/-- 16-point forward cyclic NTT of a length-16 vector `c : Fin 16 → F`. -/
def ntt16Eval16 (c : Fin 16 → F) (t : Fin 16) : F :=
  sumFq P60 16 (fun i => c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((i * t.val) % 16))

/-- 16-point pointwise Hadamard product (ONLY `16` scalar base-field multiplications!). -/
def ntt16Pointwise (a b : SlotRing P60 8) (t : Fin 16) : F :=
  ntt16Eval8 a t * ntt16Eval8 b t

/-- 16-point inverse cyclic NTT recovering coefficient `m ∈ [0, 15]` (purely linear in `y`). -/
def intt16Coeff (y : Fin 16 → F) (m : Fin 16) : F :=
  inv16 * sumFq P60 16 (fun t =>
    y ⟨t % 16, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((((16 - m.val) % 16) * t) % 16))

/-- Public linear folding map from 16 pointwise evaluations to `SlotRing P60 8` modulo
`X^8 - zeta` (purely linear in `y`: 0 nonlinear multiplication gates!). -/
def ntt16Fold (zeta : F) (y : Fin 16 → F) : SlotRing P60 8 :=
  fun k =>
    intt16Coeff y ⟨k.val, Nat.lt_trans k.isLt (by decide)⟩ +
    zeta * intt16Coeff y ⟨k.val + 8, by omega⟩

/-- 16-point cyclic NTT multiplication in `𝔽_{P60}[X]/(X^8 - zeta)` using `16` scalar
multiplications instead of `64` schoolbook products. -/
def ntt16MulSlot (zeta : F) (a b : SlotRing P60 8) : SlotRing P60 8 :=
  ntt16Fold zeta (ntt16Pointwise a b)

private theorem intt16Coeff_pointwise (a b : SlotRing P60 8) (m : Fin 16) :
    intt16Coeff (ntt16Pointwise a b) m =
      sumFq P60 8 (fun i =>
        sumFq P60 8 (fun j =>
          if i + j = m.val then
            a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
          else 0)) := by
  unfold intt16Coeff ntt16Pointwise ntt16Eval8
  have h1 :
      sumFq P60 16 (fun t =>
        (sumFq P60 8 (fun i => a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((i * (t % 16)) % 16)) *
         sumFq P60 8 (fun j => b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((j * (t % 16)) % 16))) *
        ω16 ^ ((((16 - m.val) % 16) * t) % 16)) =
      sumFq P60 16 (fun t =>
        sumFq P60 8 (fun i =>
          sumFq P60 8 (fun j =>
            (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩) *
            ω16 ^ ((((i + j + (16 - m.val) % 16) % 16) * t) % 16)))) := by
    apply sumFq_congr
    intro t ht
    rw [Nat.mod_eq_of_lt ht, ← sumFq_mul_right, ← sumFq_mul_right]
    apply sumFq_congr
    intro i _
    rw [← sumFq_mul_left, ← sumFq_mul_right]
    apply sumFq_congr
    intro j _
    have hexp :
        ω16 ^ ((i * t) % 16) * ω16 ^ ((j * t) % 16) *
          ω16 ^ ((((16 - m.val) % 16) * t) % 16) =
        ω16 ^ ((((i + j + (16 - m.val) % 16) % 16) * t) % 16) := by
      rw [ω16_pow_mul_mod16, ω16_pow_mul_mod16]
      congr 1
      rw [← Nat.add_mul, ← Nat.add_mul, Nat.mul_mod, Nat.mod_eq_of_lt ht]
    calc
      a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((i * t) % 16) *
          (b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((j * t) % 16)) *
          ω16 ^ ((((16 - m.val) % 16) * t) % 16)
        = (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩) *
          (ω16 ^ ((i * t) % 16) * ω16 ^ ((j * t) % 16) *
            ω16 ^ ((((16 - m.val) % 16) * t) % 16)) := by grind only
      _ = (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩) *
          ω16 ^ ((((i + j + (16 - m.val) % 16) % 16) * t) % 16) := by rw [hexp]
  rw [h1, sumFq_swap, ← sumFq_mul_left]
  apply sumFq_congr
  intro i hi
  rw [sumFq_swap, ← sumFq_mul_left]
  apply sumFq_congr
  intro j hj
  rw [sumFq_mul_left]
  have hmulL :
      inv16 * ((a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩) *
        sumFq P60 16 (fun t => ω16 ^ ((((i + j + (16 - m.val) % 16) % 16) * t) % 16))) =
      (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩) *
        (inv16 * sumFq P60 16 (fun t => ω16 ^ ((((i + j + (16 - m.val) % 16) % 16) * t) % 16))) := by
    grind only
  rw [hmulL]
  let d : Fin 16 := ⟨(i + j + (16 - m.val) % 16) % 16, Nat.mod_lt _ (by decide)⟩
  have horth := ntt16_orth d
  change (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩) *
      (inv16 * sumFq P60 16 (fun t => ω16 ^ ((d.val * t) % 16))) = _
  rw [horth]
  have hiff : d.val = 0 ↔ i + j = m.val := by
    dsimp only [d]
    have hm := m.isLt
    omega
  by_cases h0 : d.val = 0
  · have heq : i + j = m.val := hiff.mp h0
    simp only [h0, heq, ↓reduceIte]
    grind only
  · have hne : ¬ (i + j = m.val) := fun h => h0 (hiff.mpr h)
    simp only [h0, hne, ↓reduceIte]
    grind only

/-- **Theorem 4 (`ntt16_slot8_mul_sound`)**:
Over `P60 = 2^60 - 399` (`16 ∣ (P60 - 1)`, primitive 16th root `ω16 = ZETA16`, `ω16^8 = -1`):
1. **Bijective 16-point cyclic NTT/INTT on `𝔽_{P60}^{16}`**: `intt16Coeff ∘ ntt16Eval16 = id`
   and `ntt16Eval16 ∘ intt16Coeff = id`.
2. **Exact degree-`< 15` non-aliasing**: For any `a, b : SlotRing P60 8`, the degree-15
   cyclic coefficient vanishes identically (`intt16Coeff (ntt16Pointwise a b) 15 = 0`).
3. **Exact `Slot8` multiplication recovery**: For any modulus root `zeta : F` — and in
   particular every one of the 8 `R_60` CRT slots `root s = ZETA16^{2s+1}` (`s : Fin 8`) —
   `ntt16MulSlot zeta a b = mulSlot P60 8 zeta a b`.
4. **4× Multiplicative Gate Reduction**: Both `ntt16Eval8` and `ntt16Fold zeta` are `𝔽_{P60}`-linear
   maps, so `mulSlot` factors through **16** scalar base-field multiplications (`ntt16Pointwise`)
   instead of `64` schoolbook products (`4 * 16 = 64`). -/
theorem ntt16_slot8_mul_sound :
    -- (1) Exact 16-point cyclic NTT/INTT bijection
    ((∀ (c : Fin 16 → F) (m : Fin 16), intt16Coeff (ntt16Eval16 c) m = c m) ∧
     (∀ (y : Fin 16 → F) (t : Fin 16), ntt16Eval16 (intt16Coeff y) t = y t)) ∧
    -- (2) Exact degree `≤ 14 < 16` non-aliasing
    (∀ (a b : SlotRing P60 8),
      intt16Coeff (ntt16Pointwise a b) ⟨15, by decide⟩ = 0) ∧
    -- (3) Exact `Slot8` multiplication (general `zeta` and all 8 `R_60` slots `root s`)
    ((∀ (zeta : F) (a b : SlotRing P60 8),
        ntt16MulSlot zeta a b = mulSlot P60 8 zeta a b) ∧
     (∀ (s : Fin 8) (a b : SlotRing P60 8),
        ntt16MulSlot (root s) a b = mulSlot P60 8 (root s) a b)) ∧
    -- (4) Exact linearity of forward `ntt16Eval8` and inverse `ntt16Fold` (`16` mults vs `64`)
    ((∀ (α β : F) (a b : SlotRing P60 8) (t : Fin 16),
        ntt16Eval8 (fun i => α * a i + β * b i) t =
          α * ntt16Eval8 a t + β * ntt16Eval8 b t) ∧
     (∀ (zeta α β : F) (y₁ y₂ : Fin 16 → F) (k : Fin 8),
        ntt16Fold zeta (fun t => α * y₁ t + β * y₂ t) k =
          α * ntt16Fold zeta y₁ k + β * ntt16Fold zeta y₂ k) ∧
     4 * 16 = 64) := by
  have hInvFwd : ∀ (c : Fin 16 → F) (m : Fin 16), intt16Coeff (ntt16Eval16 c) m = c m := by
    intro c m
    unfold intt16Coeff ntt16Eval16
    have h1 :
        sumFq P60 16 (fun t =>
          sumFq P60 16 (fun i => c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((i * (t % 16)) % 16)) *
          ω16 ^ ((((16 - m.val) % 16) * t) % 16)) =
        sumFq P60 16 (fun t =>
          sumFq P60 16 (fun i =>
            c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ *
            ω16 ^ ((((i + (16 - m.val) % 16) % 16) * t) % 16))) := by
      apply sumFq_congr
      intro t ht
      rw [Nat.mod_eq_of_lt ht, ← sumFq_mul_right]
      apply sumFq_congr
      intro i _
      have hexp :
          ω16 ^ ((i * t) % 16) * ω16 ^ ((((16 - m.val) % 16) * t) % 16) =
          ω16 ^ ((((i + (16 - m.val) % 16) % 16) * t) % 16) := by
        rw [ω16_pow_mul_mod16]
        congr 1
        rw [← Nat.add_mul, Nat.mul_mod, Nat.mod_eq_of_lt ht]
      have hassoc :
          c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((i * t) % 16) *
            ω16 ^ ((((16 - m.val) % 16) * t) % 16) =
          c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ *
            (ω16 ^ ((i * t) % 16) * ω16 ^ ((((16 - m.val) % 16) * t) % 16)) := by grind only
      rw [hassoc, hexp]
    rw [h1, sumFq_swap, ← sumFq_mul_left]
    have h2 :
        sumFq P60 16 (fun i =>
          inv16 * sumFq P60 16 (fun t =>
            c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ *
            ω16 ^ ((((i + (16 - m.val) % 16) % 16) * t) % 16))) =
        sumFq P60 16 (fun i =>
          if i = m.val then c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ else 0) := by
      apply sumFq_congr
      intro i hi
      rw [sumFq_mul_left]
      have hcomm :
          inv16 * (c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ *
            sumFq P60 16 (fun t => ω16 ^ ((((i + (16 - m.val) % 16) % 16) * t) % 16))) =
          c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ *
            (inv16 * sumFq P60 16 (fun t => ω16 ^ ((((i + (16 - m.val) % 16) % 16) * t) % 16))) := by
        grind only
      rw [hcomm]
      let d : Fin 16 := ⟨(i + (16 - m.val) % 16) % 16, Nat.mod_lt _ (by decide)⟩
      have horth := ntt16_orth d
      change c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ *
          (inv16 * sumFq P60 16 (fun t => ω16 ^ ((d.val * t) % 16))) = _
      rw [horth]
      have hiff : d.val = 0 ↔ i = m.val := by
        dsimp only [d]; have hm := m.isLt; omega
      by_cases h0 : d.val = 0
      · have heq := hiff.mp h0; simp only [h0, heq, ↓reduceIte]; grind only
      · have hne : ¬ (i = m.val) := fun h => h0 (hiff.mpr h)
        simp only [h0, hne, ↓reduceIte]; grind only
    rw [h2, sumFq_ite_eq, ite_eq_left m.isLt]
    congr 1; apply Fin.ext; exact Nat.mod_eq_of_lt m.isLt
  have hFwdInv : ∀ (y : Fin 16 → F) (t : Fin 16), ntt16Eval16 (intt16Coeff y) t = y t := by
    intro y t
    unfold ntt16Eval16 intt16Coeff
    have h1 :
        sumFq P60 16 (fun m =>
          (inv16 * sumFq P60 16 (fun s =>
            y ⟨s % 16, Nat.mod_lt _ (by decide)⟩ *
            ω16 ^ ((((16 - m % 16) % 16) * s) % 16))) *
          ω16 ^ ((m * t.val) % 16)) =
        sumFq P60 16 (fun m =>
          sumFq P60 16 (fun s =>
            inv16 * (y ⟨s % 16, Nat.mod_lt _ (by decide)⟩ *
              ω16 ^ ((((t.val + (16 - s % 16) % 16) % 16) * m) % 16)))) := by
      apply sumFq_congr
      intro m hm
      rw [Nat.mod_eq_of_lt hm, ← sumFq_mul_left, ← sumFq_mul_right]
      apply sumFq_congr
      intro s hs
      have hfin : (⟨s % 16, Nat.mod_lt _ (by decide)⟩ : Fin 16) = ⟨s, hs⟩ :=
        Fin.ext (Nat.mod_eq_of_lt hs)
      rw [hfin, Nat.mod_eq_of_lt hs]
      have hdual := mod16_dual_exp ⟨m, hm⟩ ⟨s, hs⟩ t
      have hexp :
          ω16 ^ ((((16 - m) % 16) * s) % 16) * ω16 ^ ((m * t.val) % 16) =
          ω16 ^ ((((t.val + (16 - s) % 16) % 16) * m) % 16) := by
        rw [ω16_pow_mul_mod16]
        exact congrArg (fun e => ω16 ^ e) hdual
      have hassoc :
          inv16 * (y ⟨s, hs⟩ * ω16 ^ ((((16 - m) % 16) * s) % 16)) * ω16 ^ ((m * t.val) % 16) =
          inv16 * (y ⟨s, hs⟩ * (ω16 ^ ((((16 - m) % 16) * s) % 16) * ω16 ^ ((m * t.val) % 16))) := by
        grind only
      rw [hassoc, hexp]
    rw [h1, sumFq_swap]
    have h2 :
        sumFq P60 16 (fun s =>
          sumFq P60 16 (fun m =>
            inv16 * (y ⟨s % 16, Nat.mod_lt _ (by decide)⟩ *
              ω16 ^ ((((t.val + (16 - s % 16) % 16) % 16) * m) % 16)))) =
        sumFq P60 16 (fun s =>
          if s = t.val then y ⟨s % 16, Nat.mod_lt _ (by decide)⟩ else 0) := by
      apply sumFq_congr
      intro s hs
      have hfin : (⟨s % 16, Nat.mod_lt _ (by decide)⟩ : Fin 16) = ⟨s, hs⟩ :=
        Fin.ext (Nat.mod_eq_of_lt hs)
      rw [hfin, Nat.mod_eq_of_lt hs, sumFq_mul_left, sumFq_mul_left]
      have hcomm :
          inv16 * (y ⟨s, hs⟩ *
            sumFq P60 16 (fun m => ω16 ^ ((((t.val + (16 - s) % 16) % 16) * m) % 16))) =
          y ⟨s, hs⟩ *
            (inv16 * sumFq P60 16 (fun m => ω16 ^ ((((t.val + (16 - s) % 16) % 16) * m) % 16))) := by
        grind only
      rw [hcomm]
      let d : Fin 16 := ⟨(t.val + (16 - s) % 16) % 16, Nat.mod_lt _ (by decide)⟩
      have horth := ntt16_orth d
      change y ⟨s, hs⟩ * (inv16 * sumFq P60 16 (fun m => ω16 ^ ((d.val * m) % 16))) = _
      rw [horth]
      have hiff : d.val = 0 ↔ s = t.val := by
        dsimp only [d]; have ht := t.isLt; omega
      by_cases h0 : d.val = 0
      · have heq := hiff.mp h0; simp only [h0, heq, ↓reduceIte]; grind only
      · have hne : ¬ (s = t.val) := fun h => h0 (hiff.mpr h)
        simp only [h0, hne, ↓reduceIte]; grind only
    rw [h2, sumFq_ite_eq, ite_eq_left t.isLt]
    congr 1; apply Fin.ext; exact Nat.mod_eq_of_lt t.isLt
  have hDeg15 : ∀ (a b : SlotRing P60 8),
      intt16Coeff (ntt16Pointwise a b) ⟨15, by decide⟩ = 0 := by
    intro a b
    rw [intt16Coeff_pointwise]
    have h0 :
        sumFq P60 8 (fun i => sumFq P60 8 (fun j =>
          if i + j = 15 then
            a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
          else 0)) =
        sumFq P60 8 (fun _ => (0 : F)) := by
      apply sumFq_congr; intro i hi
      have hinner :
          sumFq P60 8 (fun j =>
            if i + j = 15 then
              a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
            else 0) =
          sumFq P60 8 (fun _ => (0 : F)) := by
        apply sumFq_congr; intro j hj
        have hne : i + j ≠ 15 := by omega
        simp [hne]
      rw [hinner, sumFq_zero_fn]
    rw [h0, sumFq_zero_fn]
  have hMulGen : ∀ (zeta : F) (a b : SlotRing P60 8),
      ntt16MulSlot zeta a b = mulSlot P60 8 zeta a b := by
    intro zeta a b
    funext k
    unfold ntt16MulSlot ntt16Fold mulSlot
    rw [intt16Coeff_pointwise, intt16Coeff_pointwise, ← sumFq_mul_left, ← sumFq_add]
    apply sumFq_congr
    intro i hi
    have hlo :
        sumFq P60 8 (fun j =>
          if i + j = k.val then
            a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
          else 0) =
        if i ≤ k.val then
          a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨(k.val - i) % 8, Nat.mod_lt _ (by decide)⟩
        else 0 := by
      by_cases hle : i ≤ k.val
      · have hcongr :
            sumFq P60 8 (fun j =>
              if i + j = k.val then
                a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
              else 0) =
            sumFq P60 8 (fun j =>
              if j = k.val - i then
                a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
              else 0) := by
          apply sumFq_congr; intro j _
          have hiff : i + j = k.val ↔ j = k.val - i := by omega
          by_cases h : j = k.val - i
          · rw [ite_eq_left (hiff.mpr h), ite_eq_left h]
          · rw [ite_eq_right (mt hiff.mp h), ite_eq_right h]
        rw [hcongr, sumFq_ite_eq]
        have hlt : k.val - i < 8 := by have := k.isLt; omega
        simp [hle, hlt]
      · have hz :
            sumFq P60 8 (fun j =>
              if i + j = k.val then
                a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
              else 0) =
            sumFq P60 8 (fun _ => (0 : F)) := by
          apply sumFq_congr; intro j _
          have hne : i + j ≠ k.val := by omega
          simp [hne]
        rw [hz, sumFq_zero_fn, ite_eq_right hle]
    have hhi :
        sumFq P60 8 (fun j =>
          if i + j = k.val + 8 then
            a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
          else 0) =
        if i ≤ k.val then 0
        else a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨(k.val + 8 - i) % 8, Nat.mod_lt _ (by decide)⟩ := by
      by_cases hle : i ≤ k.val
      · have hz :
            sumFq P60 8 (fun j =>
              if i + j = k.val + 8 then
                a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
              else 0) =
            sumFq P60 8 (fun _ => (0 : F)) := by
          apply sumFq_congr; intro j hj
          have hne : i + j ≠ k.val + 8 := by omega
          simp [hne]
        rw [hz, sumFq_zero_fn, ite_eq_left hle]
      · have hcongr :
            sumFq P60 8 (fun j =>
              if i + j = k.val + 8 then
                a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
              else 0) =
            sumFq P60 8 (fun j =>
              if j = k.val + 8 - i then
                a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
              else 0) := by
          apply sumFq_congr; intro j _
          have hiff : i + j = k.val + 8 ↔ j = k.val + 8 - i := by omega
          by_cases h : j = k.val + 8 - i
          · rw [ite_eq_left (hiff.mpr h), ite_eq_left h]
          · rw [ite_eq_right (mt hiff.mp h), ite_eq_right h]
        rw [hcongr, sumFq_ite_eq]
        have hlt : k.val + 8 - i < 8 := by omega
        simp [hle, hlt]
    rw [hlo, hhi]
    by_cases hle : i ≤ k.val
    · simp only [hle, ↓reduceIte]; grind only
    · simp only [hle, ↓reduceIte]; grind only
  have hLinEval : ∀ (α β : F) (a b : SlotRing P60 8) (t : Fin 16),
      ntt16Eval8 (fun i => α * a i + β * b i) t =
        α * ntt16Eval8 a t + β * ntt16Eval8 b t := by
    intro α β a b t
    unfold ntt16Eval8
    rw [← sumFq_mul_left, ← sumFq_mul_left, ← sumFq_add]
    apply sumFq_congr; intro i _; grind only
  have hLinFold : ∀ (zeta α β : F) (y₁ y₂ : Fin 16 → F) (k : Fin 8),
      ntt16Fold zeta (fun t => α * y₁ t + β * y₂ t) k =
        α * ntt16Fold zeta y₁ k + β * ntt16Fold zeta y₂ k := by
    have hLinIntt : ∀ (α β : F) (y₁ y₂ : Fin 16 → F) (m : Fin 16),
        intt16Coeff (fun t => α * y₁ t + β * y₂ t) m =
          α * intt16Coeff y₁ m + β * intt16Coeff y₂ m := by
      intro α β y₁ y₂ m
      unfold intt16Coeff
      have hsum :
          sumFq P60 16 (fun t =>
            (α * y₁ ⟨t % 16, Nat.mod_lt _ (by decide)⟩ + β * y₂ ⟨t % 16, Nat.mod_lt _ (by decide)⟩) *
            ω16 ^ ((((16 - m.val) % 16) * t) % 16)) =
          α * sumFq P60 16 (fun t =>
            y₁ ⟨t % 16, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((((16 - m.val) % 16) * t) % 16)) +
          β * sumFq P60 16 (fun t =>
            y₂ ⟨t % 16, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((((16 - m.val) % 16) * t) % 16)) := by
        rw [← sumFq_mul_left, ← sumFq_mul_left, ← sumFq_add]
        apply sumFq_congr; intro t _; grind only
      rw [hsum]; grind only
    intro zeta α β y₁ y₂ k
    unfold ntt16Fold
    rw [hLinIntt, hLinIntt]; grind only
  exact ⟨⟨hInvFwd, hFwdInv⟩, hDeg15, ⟨hMulGen, fun s => hMulGen (root s)⟩,
    ⟨hLinEval, hLinFold, by decide⟩⟩

/-! ## 5. Post-Quantum Pickles Deferred Split-Accumulation Step (`Π_Accum`) -/

/-- Exact finite `Nat` sum over `Fin n`. -/
def finSumNat : {n : Nat} → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => finSumNat (fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩

/-- `L₁` norm of a 64-coefficient integer challenge polynomial. -/
def polyL1 (q : Fin 64 → Int) : Nat := finSumNat fun i => (q i).natAbs

/-- Squared Euclidean norm `‖W‖₂²` of a `width × 64` signed integer witness vector over `ℤ`. -/
def normSqVec {width : Nat} (W : Fin width → Fin 64 → Int) : Int :=
  finSum fun col => finSum fun k => W col k * W col k

/-- Lift a `width × 64` signed integer witness vector modulo `P60` into `R_60^{width}`. -/
def vecToR60 {width : Nat} (W : Fin width → Fin 64 → Int) : Fin width → R60 :=
  fun col => intToRq P60 64 (W col)

private theorem finSum_le_const_rec {n : Nat} (f : Fin n → Int) (C : Int)
    (hf : ∀ i, f i ≤ C) : finSum f ≤ (n : Int) * C := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum]
    have hprev := ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => hf _)
    have hlast := hf ⟨n, Nat.lt_succ_self n⟩
    have hmul : ((n + 1 : Nat) : Int) * C = (n : Int) * C + C := by
      rw [Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]
    rw [hmul]
    exact Int.add_le_add hprev hlast

private theorem normSqVec_le_of_inf {width : Nat} (W : Fin width → Fin 64 → Int) (B : Nat)
    (hW : ∀ col k, (W col k).natAbs ≤ B) :
    normSqVec W ≤ ((width * 64 * (B * B) : Nat) : Int) := by
  unfold normSqVec
  have hcol : ∀ col : Fin width,
      (finSum fun k : Fin 64 => W col k * W col k) ≤ ((64 * (B * B) : Nat) : Int) := by
    intro col
    have h1 := finSum_le_const_rec (fun k : Fin 64 => W col k * W col k) ((B * B : Nat) : Int)
      (fun k => by
        have hsq : W col k * W col k = (((W col k).natAbs * (W col k).natAbs : Nat) : Int) := by
          rw [← Int.natAbs_mul_self]
        rw [hsq]
        exact Int.ofNat_le.mpr (Nat.mul_le_mul (hW col k) (hW col k)))
    simpa [Int.natCast_mul] using h1
  have htot := finSum_le_const_rec (fun col : Fin width => finSum fun k : Fin 64 => W col k * W col k)
    ((64 * (B * B) : Nat) : Int) hcol
  have hassoc : (width : Int) * ((64 * (B * B) : Nat) : Int) = ((width * 64 * (B * B) : Nat) : Int) := by
    rw [← Int.natCast_mul, Nat.mul_assoc]
  exact hassoc ▸ htot

private theorem mulPoly64Int_l1_bound (q x : Fin 64 → Int) (L B : Nat)
    (hq : polyL1 q ≤ L) (hx : ∀ j, (x j).natAbs ≤ B) (k : Fin 64) :
    (mulPoly64Int q x k).natAbs ≤ L * B := by
  unfold mulPoly64Int
  have aux : ∀ (n : Nat) (hn : n ≤ 64),
      (sumR n fun i =>
        let j := if i ≤ k.val then k.val - i else k.val + 64 - i
        let term := q ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
        if i ≤ k.val then term else -term).natAbs ≤
      finSumNat (fun i : Fin n => (q ⟨i.val, Nat.lt_of_lt_of_le i.isLt hn⟩).natAbs) * B := by
    intro n
    induction n with
    | zero => intro _; simp [sumR, finSumNat]
    | succ n ih =>
      intro hn
      rw [sumR, finSumNat, Nat.add_mul]
      have htri := Int.natAbs_add_le
        (sumR n fun i =>
          let j := if i ≤ k.val then k.val - i else k.val + 64 - i
          let term := q ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
          if i ≤ k.val then term else -term)
        (let j := if n ≤ k.val then k.val - n else k.val + 64 - n
         let term := q ⟨n % 64, Nat.mod_lt _ (by decide)⟩ * x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
         if n ≤ k.val then term else -term)
      have hprev := ih (Nat.le_of_succ_le hn)
      have hmod : (⟨n % 64, Nat.mod_lt _ (by decide)⟩ : Fin 64) = ⟨n, hn⟩ :=
        Fin.ext (Nat.mod_eq_of_lt hn)
      have hlast :
          (let j := if n ≤ k.val then k.val - n else k.val + 64 - n
           let term := q ⟨n % 64, Nat.mod_lt _ (by decide)⟩ * x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
           if n ≤ k.val then term else -term).natAbs ≤
          (q ⟨n, hn⟩).natAbs * B := by
        dsimp only
        rw [hmod]
        split
        · rw [Int.natAbs_mul]; exact Nat.mul_le_mul_left _ (hx _)
        · rw [Int.natAbs_neg, Int.natAbs_mul]; exact Nat.mul_le_mul_left _ (hx _)
      exact Nat.le_trans htri (Nat.add_le_add hprev hlast)
  exact Nat.le_trans (aux 64 (Nat.le_refl 64)) (Nat.mul_le_mul_right B hq)

/-! ### Self-contained `ℤ → 𝔽_{P60}` and `R_60` linearity helpers -/

private def intToF (x : Int) : F :=
  Fin.ofNat P60 ((x % (P60 : Int) + (P60 : Int)).toNat)

private theorem intToF_val (x : Int) : ((intToF x).val : Int) = x % (P60 : Int) := by
  unfold intToF
  have hp : (0 : Int) < P60 := by decide
  have hnn : 0 ≤ x % (P60 : Int) := Int.emod_nonneg x (by decide)
  change (((x % (P60 : Int) + (P60 : Int)).toNat % P60 : Nat) : Int) = x % (P60 : Int)
  rw [Int.natCast_emod, Int.toNat_of_nonneg (by omega), Int.add_emod_right, Int.emod_emod]

private theorem intToF_zero : intToF 0 = 0 := by decide

private theorem intToF_add (x y : Int) : intToF (x + y) = intToF x + intToF y := by
  apply Fin.ext; apply Int.ofNat.inj
  change ((intToF (x + y)).val : Int) = ((((intToF x).val + (intToF y).val) % P60 : Nat) : Int)
  rw [intToF_val, Int.natCast_emod, Int.natCast_add, intToF_val, intToF_val, ← Int.add_emod]

private theorem intToF_mul (x y : Int) : intToF (x * y) = intToF x * intToF y := by
  apply Fin.ext; apply Int.ofNat.inj
  change ((intToF (x * y)).val : Int) = ((((intToF x).val * (intToF y).val) % P60 : Nat) : Int)
  rw [intToF_val, Int.natCast_emod, Int.natCast_mul, intToF_val, intToF_val, ← Int.mul_emod]

private theorem intToF_neg (x : Int) : intToF (-x) = -intToF x := by
  apply Fin.ext; apply Int.ofNat.inj
  change ((intToF (-x)).val : Int) = (((P60 - (intToF x).val) % P60 : Nat) : Int)
  have hlt := (intToF x).isLt
  rw [intToF_val, Int.natCast_emod, Int.natCast_sub (Nat.le_of_lt hlt), intToF_val]
  have hsub : ((P60 : Int) - x % (P60 : Int)) % (P60 : Int) = (-(x % (P60 : Int))) % (P60 : Int) := by
    have : (P60 : Int) - x % (P60 : Int) = -(x % (P60 : Int)) + 1 * (P60 : Int) := by omega
    rw [this, Int.add_mul_emod_self_right]
  rw [hsub]
  have h1 : x % (P60 : Int) + (P60 : Int) * (x / P60) = x := Int.emod_add_mul_ediv x (P60 : Int)
  have h2 : -x = -(x % (P60 : Int)) + (-(x / (P60 : Int))) * (P60 : Int) := by
    have hmul : (-(x / (P60 : Int))) * (P60 : Int) = -((P60 : Int) * (x / (P60 : Int))) := by
      rw [Int.neg_mul, Int.mul_comm]
    omega
  rw [h2, Int.add_mul_emod_self_right]

private theorem intToF_natCast (n : Nat) : intToF (n : Int) = Fin.ofNat P60 n := by
  apply Fin.ext; apply Int.ofNat.inj
  change ((intToF (n : Int)).val : Int) = ((n % P60 : Nat) : Int)
  rw [intToF_val, Int.natCast_emod]

private theorem intToF_sumR (n : Nat) (f : Nat → Int) :
    intToF (sumR n f) = sumFq P60 n (fun i => intToF (f i)) := by
  induction n with
  | zero => exact intToF_zero
  | succ n ih => rw [sumR, sumFq, intToF_add, ih]

private theorem intToRq_add_rec (a b : Fin 64 → Int) :
    intToRq P60 64 (fun k => a k + b k) = fun k => intToRq P60 64 a k + intToRq P60 64 b k := by
  funext k; exact intToF_add (a k) (b k)

private theorem intToRq_natScale_rec (s : Nat) (a : Fin 64 → Int) :
    intToRq P60 64 (fun k => (s : Int) * a k) =
      fun k => (Fin.ofNat P60 s : F) * intToRq P60 64 a k := by
  funext k
  change intToF ((s : Int) * a k) = (Fin.ofNat P60 s : F) * intToF (a k)
  rw [intToF_mul, intToF_natCast]

private theorem intToRq_mulPoly64Int_rec (a b : Fin 64 → Int) :
    intToRq P60 64 (mulPoly64Int a b) =
      mulRq P60 64 (intToRq P60 64 a) (intToRq P60 64 b) := by
  funext k
  change intToF (mulPoly64Int a b k) = mulRq P60 64 (fun i => intToF (a i)) (fun i => intToF (b i)) k
  unfold mulPoly64Int mulRq
  rw [intToF_sumR]
  apply sumFq_congr; intro i _
  dsimp only
  split
  · exact intToF_mul _ _
  · rw [intToF_neg, intToF_mul]

private def twist2 (z : F) (m k : Nat) : F :=
  if m = k then 1 else if m = k + 8 then z else 0

private def twist3 (z : F) (m k : Nat) : F :=
  if m = k then 1 else if m = k + 8 then z else if m = k + 16 then z * z else 0

private theorem mulSlot_eq_twist2 (z : F) (a b : SlotRing P60 8) (k : Fin 8) :
    mulSlot P60 8 z a b k =
      sumFq P60 8 (fun i => sumFq P60 8 (fun j =>
        a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
          twist2 z (i + j) k.val)) := by
  have hm := congrFun (ntt16_slot8_mul_sound.2.2.1.1 z a b) k
  rw [← hm]
  unfold ntt16MulSlot ntt16Fold
  rw [intt16Coeff_pointwise, intt16Coeff_pointwise, ← sumFq_mul_left, ← sumFq_add]
  apply sumFq_congr; intro i _
  rw [← sumFq_mul_left, ← sumFq_add]
  apply sumFq_congr; intro j _
  unfold twist2
  by_cases h1 : i + j = k.val
  · have h2 : ¬ (i + j = k.val + 8) := by omega
    rw [ite_eq_left h1, ite_eq_right h2, ite_eq_left h1]
    grind only
  · by_cases h2 : i + j = k.val + 8
    · rw [ite_eq_right h1, ite_eq_left h2, ite_eq_right h1, ite_eq_left h2]
      grind only
    · rw [ite_eq_right h1, ite_eq_right h2, ite_eq_right h1, ite_eq_right h2]
      simp only [Lean.Grind.Semiring.mul_zero, Lean.Grind.Semiring.add_zero]

private theorem twist2_contract (z : F) (m l k : Nat) (hm : m < 16) (hl : l < 8) (hk : k < 8) :
    sumFq P60 8 (fun r => twist2 z m r * twist2 z (r + l) k) = twist3 z (m + l) k := by
  by_cases h8 : m < 8
  · have hcongr :
        sumFq P60 8 (fun r => twist2 z m r * twist2 z (r + l) k) =
        sumFq P60 8 (fun r => if r = m then twist2 z (r + l) k else 0) := by
      apply sumFq_congr; intro r _
      unfold twist2
      by_cases hrm : r = m
      · have heq : m = r := hrm.symm
        rw [ite_eq_left heq, ite_eq_left hrm]
        grind only
      · have h1 : ¬ (m = r) := Ne.symm hrm
        have h2 : ¬ (m = r + 8) := by omega
        rw [ite_eq_right h1, ite_eq_right h2, ite_eq_right hrm]
        grind only
    rw [hcongr, sumFq_ite_eq, ite_eq_left h8]
    unfold twist2 twist3
    have hne16 : ¬ (m + l = k + 16) := by omega
    by_cases h1 : m + l = k
    · rw [ite_eq_left h1, ite_eq_left h1]
    · by_cases h2 : m + l = k + 8
      · rw [ite_eq_right h1, ite_eq_left h2, ite_eq_right h1, ite_eq_left h2]
      · rw [ite_eq_right h1, ite_eq_right h2, ite_eq_right h1, ite_eq_right h2, ite_eq_right hne16]
  · have hcongr :
        sumFq P60 8 (fun r => twist2 z m r * twist2 z (r + l) k) =
        sumFq P60 8 (fun r => if r = m - 8 then z * twist2 z (r + l) k else 0) := by
      apply sumFq_congr; intro r hr
      unfold twist2
      by_cases hrm : r = m - 8
      · have h1 : ¬ (m = r) := by omega
        have h2 : m = r + 8 := by omega
        rw [ite_eq_right h1, ite_eq_left h2, ite_eq_left hrm]
      · have h1 : ¬ (m = r) := by omega
        have h2 : ¬ (m = r + 8) := by omega
        rw [ite_eq_right h1, ite_eq_right h2, ite_eq_right hrm]
        grind only
    have hlt8 : m - 8 < 8 := by omega
    rw [hcongr, sumFq_ite_eq, ite_eq_left hlt8]
    unfold twist2 twist3
    have hne0 : ¬ (m + l = k) := by omega
    by_cases h1 : m - 8 + l = k
    · have h1' : m + l = k + 8 := by omega
      rw [ite_eq_left h1, ite_eq_right hne0, ite_eq_left h1']
      grind only
    · have h1' : ¬ (m + l = k + 8) := by omega
      by_cases h2 : m - 8 + l = k + 8
      · have h2' : m + l = k + 16 := by omega
        rw [ite_eq_right h1, ite_eq_left h2, ite_eq_right hne0, ite_eq_right h1', ite_eq_left h2']
      · have h2' : ¬ (m + l = k + 16) := by omega
        rw [ite_eq_right h1, ite_eq_right h2, ite_eq_right hne0, ite_eq_right h1', ite_eq_right h2']
        grind only

private theorem mulSlot_comm_rec (z : F) (a b : SlotRing P60 8) :
    mulSlot P60 8 z a b = mulSlot P60 8 z b a := by
  rw [← ntt16_slot8_mul_sound.2.2.1.1 z a b, ← ntt16_slot8_mul_sound.2.2.1.1 z b a]
  unfold ntt16MulSlot ntt16Pointwise
  congr 1; funext t; grind only

private theorem mulSlot_assoc_rec (z : F) (a b c : SlotRing P60 8) :
    mulSlot P60 8 z (mulSlot P60 8 z a b) c = mulSlot P60 8 z a (mulSlot P60 8 z b c) := by
  funext k
  have hLHS : mulSlot P60 8 z (mulSlot P60 8 z a b) c k =
      sumFq P60 8 (fun i => sumFq P60 8 (fun j => sumFq P60 8 (fun l =>
        a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
          c ⟨l % 8, Nat.mod_lt _ (by decide)⟩ * twist3 z (i + j + l) k.val))) := by
    rw [mulSlot_eq_twist2]
    have hstep :
        sumFq P60 8 (fun r => sumFq P60 8 (fun l =>
          mulSlot P60 8 z a b ⟨r % 8, Nat.mod_lt _ (by decide)⟩ *
            c ⟨l % 8, Nat.mod_lt _ (by decide)⟩ * twist2 z (r + l) k.val)) =
        sumFq P60 8 (fun r => sumFq P60 8 (fun i => sumFq P60 8 (fun j => sumFq P60 8 (fun l =>
          (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
            c ⟨l % 8, Nat.mod_lt _ (by decide)⟩) *
            (twist2 z (i + j) r * twist2 z (r + l) k.val))))) := by
      apply sumFq_congr; intro r hr
      have hfin : (⟨r % 8, Nat.mod_lt _ (by decide)⟩ : Fin 8) = ⟨r, hr⟩ :=
        Fin.ext (Nat.mod_eq_of_lt hr)
      rw [hfin, mulSlot_eq_twist2]
      have hl :
          sumFq P60 8 (fun l =>
            (sumFq P60 8 (fun i => sumFq P60 8 (fun j =>
              a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
                twist2 z (i + j) r))) *
              c ⟨l % 8, Nat.mod_lt _ (by decide)⟩ * twist2 z (r + l) k.val) =
          sumFq P60 8 (fun l => sumFq P60 8 (fun i => sumFq P60 8 (fun j =>
            (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
              c ⟨l % 8, Nat.mod_lt _ (by decide)⟩) *
              (twist2 z (i + j) r * twist2 z (r + l) k.val)))) := by
        apply sumFq_congr; intro l _
        rw [← sumFq_mul_right, ← sumFq_mul_right]
        apply sumFq_congr; intro i _
        rw [← sumFq_mul_right, ← sumFq_mul_right]
        apply sumFq_congr; intro j _; grind only
      rw [hl, sumFq_swap]
      apply sumFq_congr; intro i _
      exact sumFq_swap P60 8 8 _
    rw [hstep, sumFq_swap]
    apply sumFq_congr; intro i hi
    rw [sumFq_swap]
    apply sumFq_congr; intro j hj
    rw [sumFq_swap]
    apply sumFq_congr; intro l hl
    rw [sumFq_mul_left, twist2_contract z (i + j) l k.val (by omega) hl k.isLt]
  have hRHS : mulSlot P60 8 z a (mulSlot P60 8 z b c) k =
      sumFq P60 8 (fun i => sumFq P60 8 (fun j => sumFq P60 8 (fun l =>
        a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
          c ⟨l % 8, Nat.mod_lt _ (by decide)⟩ * twist3 z (i + j + l) k.val))) := by
    rw [mulSlot_eq_twist2]
    apply sumFq_congr; intro i hi
    have hstep :
        sumFq P60 8 (fun r =>
          a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ *
            mulSlot P60 8 z b c ⟨r % 8, Nat.mod_lt _ (by decide)⟩ * twist2 z (i + r) k.val) =
        sumFq P60 8 (fun r => sumFq P60 8 (fun j => sumFq P60 8 (fun l =>
          (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
            c ⟨l % 8, Nat.mod_lt _ (by decide)⟩) *
            (twist2 z (j + l) r * twist2 z (r + i) k.val)))) := by
      apply sumFq_congr; intro r hr
      have hfin : (⟨r % 8, Nat.mod_lt _ (by decide)⟩ : Fin 8) = ⟨r, hr⟩ :=
        Fin.ext (Nat.mod_eq_of_lt hr)
      rw [hfin, mulSlot_eq_twist2, ← sumFq_mul_left, ← sumFq_mul_right]
      apply sumFq_congr; intro j _
      rw [← sumFq_mul_left, ← sumFq_mul_right]
      apply sumFq_congr; intro l _
      rw [Nat.add_comm i r]; grind only
    rw [hstep, sumFq_swap]
    apply sumFq_congr; intro j hj
    rw [sumFq_swap]
    apply sumFq_congr; intro l hl
    rw [sumFq_mul_left, twist2_contract z (j + l) i k.val (by omega) hi k.isLt,
      show j + l + i = i + j + l by omega]
  exact hLHS.trans hRHS.symm

private theorem mulRq_comm_rec (a b : R60) : mulRq P60 64 a b = mulRq P60 64 b a := by
  have ⟨hleft, _, hmul, _⟩ := p60_eight_slot_splitting 3
  have hslot : rqToSlots P60 8 ZETA16 (mulRq P60 64 a b) =
      rqToSlots P60 8 ZETA16 (mulRq P60 64 b a) := by
    funext j
    rw [hmul a b j, hmul b a j, mulSlot_comm_rec]
  exact (hleft _).symm.trans ((congrArg (slotsToRq P60 8 ZETA16) hslot).trans (hleft _))

private theorem mulRq_assoc_rec (a b c : R60) :
    mulRq P60 64 (mulRq P60 64 a b) c = mulRq P60 64 a (mulRq P60 64 b c) := by
  have ⟨hleft, _, hmul, _⟩ := p60_eight_slot_splitting 3
  have hslot : rqToSlots P60 8 ZETA16 (mulRq P60 64 (mulRq P60 64 a b) c) =
      rqToSlots P60 8 ZETA16 (mulRq P60 64 a (mulRq P60 64 b c)) := by
    funext j
    rw [hmul (mulRq P60 64 a b) c j, hmul a b j, hmul a (mulRq P60 64 b c) j, hmul b c j,
      mulSlot_assoc_rec]
  exact (hleft _).symm.trans ((congrArg (slotsToRq P60 8 ZETA16) hslot).trans (hleft _))

private theorem mulRq_add_right_rec (a x y : R60) :
    mulRq P60 64 a (fun k => x k + y k) = fun k => mulRq P60 64 a x k + mulRq P60 64 a y k := by
  funext k; unfold mulRq; rw [← sumFq_add]
  apply sumFq_congr; intro i _; dsimp only; split <;> grind only

private theorem mulRq_scalar_right_rec (s : F) (a x : R60) :
    mulRq P60 64 a (fun k => s * x k) = fun k => s * mulRq P60 64 a x k := by
  funext k; unfold mulRq; rw [← sumFq_mul_left]
  apply sumFq_congr; intro i _; dsimp only; split <;> grind only

private theorem dotR60_add_rec {width : Nat} (row x y : Fin width → R60) :
    dotR60 row (fun col k => x col k + y col k) =
      fun k => dotR60 row x k + dotR60 row y k := by
  funext k; unfold dotR60
  have aux : ∀ l : List (Fin width),
      l.foldr (fun col acc => mulRq P60 64 (row col) (fun j => x col j + y col j) k + acc) (0 : F) =
      l.foldr (fun col acc => mulRq P60 64 (row col) (x col) k + acc) (0 : F) +
      l.foldr (fun col acc => mulRq P60 64 (row col) (y col) k + acc) (0 : F) := by
    intro l; induction l with
    | nil => simp only [List.foldr_nil]; decide
    | cons col ls ih =>
      rw [List.foldr_cons, List.foldr_cons, List.foldr_cons, ih, mulRq_add_right_rec]
      grind only
  exact aux (List.finRange width)

private theorem dotR60_scalar_rec {width : Nat} (s : F) (row x : Fin width → R60) :
    dotR60 row (fun col k => s * x col k) = fun k => s * dotR60 row x k := by
  funext k; unfold dotR60
  have aux : ∀ l : List (Fin width),
      l.foldr (fun col acc => mulRq P60 64 (row col) (fun j => s * x col j) k + acc) (0 : F) =
      s * l.foldr (fun col acc => mulRq P60 64 (row col) (x col) k + acc) (0 : F) := by
    intro l; induction l with
    | nil => simp only [List.foldr_nil]; grind only
    | cons col ls ih =>
      rw [List.foldr_cons, List.foldr_cons, ih, mulRq_scalar_right_rec]
      grind only
  exact aux (List.finRange width)

private theorem dotR60_scale_rec {width : Nat} (s : R60) (row x : Fin width → R60) :
    dotR60 row (fun col => mulRq P60 64 s (x col)) = mulRq P60 64 s (dotR60 row x) := by
  have aux : ∀ l : List (Fin width),
      (fun k => l.foldr (fun col acc => mulRq P60 64 (row col) (mulRq P60 64 s (x col)) k + acc) (0 : F)) =
      mulRq P60 64 s (fun k => l.foldr (fun col acc => mulRq P60 64 (row col) (x col) k + acc) (0 : F)) := by
    intro l; induction l with
    | nil =>
      funext k
      change (0 : F) = mulRq P60 64 s (fun _ => (0 : F)) k
      unfold mulRq
      have h0 : sumFq P60 64 (fun i =>
          let j := if i ≤ k.val then k.val - i else k.val + 64 - i
          let term := s ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * (0 : F)
          if i ≤ k.val then term else -term) = sumFq P60 64 (fun _ => (0 : F)) := by
        apply sumFq_congr; intro i _; dsimp only; split <;> grind only
      rw [h0, sumFq_zero_fn]
    | cons col ls ih =>
      funext k
      have h1 :
          mulRq P60 64 (row col) (mulRq P60 64 s (x col)) =
          mulRq P60 64 s (mulRq P60 64 (row col) (x col)) := by
        rw [← mulRq_assoc_rec, mulRq_comm_rec (row col) s, mulRq_assoc_rec]
      have h2 := congrFun (mulRq_add_right_rec s
        (mulRq P60 64 (row col) (x col))
        (fun j => ls.foldr (fun c acc => mulRq P60 64 (row c) (x c) j + acc) 0)) k
      simp only [List.foldr_cons]
      rw [congrFun h1 k, congrFun ih k, ← h2]
  exact aux (List.finRange width)

/-! ### Balanced base-`2h` norm-resetting digit decomposition -/

/-- Balanced low digit in `[-h, h - 1]` modulo `2h`. -/
def balDigitLo (h : Nat) (x : Int) : Int :=
  (x + (h : Int)) % ((2 * h : Nat) : Int) - (h : Int)

/-- Balanced high quotient `⌊(x + h) / (2h)⌋`. -/
def balDigitHi (h : Nat) (x : Int) : Int :=
  (x + (h : Int)) / ((2 * h : Nat) : Int)

private theorem balDigit_spec (h : Nat) (hh : 0 < h) (x : Int)
    (hx : x.natAbs ≤ 2 * h * h - h) :
    balDigitLo h x + ((2 * h : Nat) : Int) * balDigitHi h x = x ∧
    (balDigitLo h x).natAbs ≤ h ∧
    (balDigitHi h x).natAbs ≤ h := by
  let d : Int := ((2 * h : Nat) : Int)
  have hd : 0 < d := by dsimp only [d]; omega
  have hdivMod : (x + (h : Int)) % d + d * ((x + (h : Int)) / d) = x + (h : Int) :=
    Int.emod_add_mul_ediv (x + (h : Int)) d
  have hnn : 0 ≤ (x + (h : Int)) % d := Int.emod_nonneg _ (by omega)
  have hlt : (x + (h : Int)) % d < d := Int.emod_lt_of_pos _ hd
  have hrecon : balDigitLo h x + d * balDigitHi h x = x := by
    unfold balDigitLo balDigitHi
    change (x + (h : Int)) % d - (h : Int) + d * ((x + (h : Int)) / d) = x
    omega
  have hlo : (balDigitLo h x).natAbs ≤ h := by
    unfold balDigitLo
    change ((x + (h : Int)) % d - (h : Int)).natAbs ≤ h
    have hd2 : d = 2 * (h : Int) := by dsimp only [d]; omega
    omega
  have hhi : (balDigitHi h x).natAbs ≤ h := by
    unfold balDigitHi
    let q := (x + (h : Int)) / d
    let r := (x + (h : Int)) % d
    have hmul : r + d * q = x + (h : Int) := hdivMod
    have hhh : h ≤ 2 * h * h := by
      have h1 : 1 ≤ h := hh
      have h2 : 1 * h ≤ (2 * h) * h := Nat.mul_le_mul_right h (by omega)
      omega
    have hboundX : -((2 * h * h - h : Nat) : Int) ≤ x ∧ x ≤ ((2 * h * h - h : Nat) : Int) := by
      omega
    have hcast : ((2 * h * h - h : Nat) : Int) = d * (h : Int) - (h : Int) := by
      rw [Int.natCast_sub hhh, Int.natCast_mul]
    have hxhLo : -(d * (h : Int)) + d ≤ x + (h : Int) := by
      have hd2 : d = 2 * (h : Int) := by dsimp only [d]; omega
      omega
    have hxhHi : x + (h : Int) ≤ d * (h : Int) := by omega
    have hqHi : q ≤ (h : Int) := by
      have h1 : d * q ≤ d * (h : Int) := by omega
      exact Int.le_of_mul_le_mul_left h1 hd
    have hqLo : -(h : Int) ≤ q := by
      have h1 : d * (-(h : Int)) ≤ d * q := by
        rw [Int.mul_neg]; omega
      exact Int.le_of_mul_le_mul_left h1 hd
    change q.natAbs ≤ h
    omega
  exact ⟨hrecon, hlo, hhi⟩

/-- Deferred lattice terminal accumulator instance over `R_60`: exposes ONLY the short
linear target `U = w + c * T : Fin rank → R_60` (`O(rank)` ring elements, independent of depth). -/
structure LatticeAccInst (rank : Nat) where
  U : Fin rank → R60

/-- Out-of-circuit lattice accumulator decider: exact `A * W = U` in `R_60^{rank}` and
Euclidean norm bound `‖W‖₂² ≤ B_acc_sq` over `ℤ`. -/
def AccDecides {rank width : Nat} (A : Fin rank → Fin width → R60) (B_acc_sq : Nat)
    (inst : LatticeAccInst rank) (W : Fin width → Fin 64 → Int) : Prop :=
  (∀ r : Fin rank, dotR60 (A r) (vecToR60 W) = inst.U r) ∧
  normSqVec W ≤ (B_acc_sq : Int)

/-- Output of one constructive norm-resetting 2-column accumulation fold. -/
structure NormResetFoldOut (rank width : Nat) where
  T0 : Fin rank → R60
  T1 : Fin rank → R60
  D0 : Fin width → Fin 64 → Int
  D1 : Fin width → Fin 64 → Int
  instNext : LatticeAccInst rank
  WNext : Fin width → Fin 64 → Int

/-- Constructive norm-resetting 2-column split-accumulation fold (`0` `.srel` gates for `A * z`):
folds `(U_0, W_0)` and `(U_1, W_1)` under challenge `q`, decomposes `W_fold = D_0 + (2h) D_1`
into balanced digits `|D_m| ≤ h`, commits `T_m = A · D_m`, and re-folds with `q'` to reset
the witness norm strictly back to `≤ B_inf`. -/
def normResetFold {rank width : Nat}
    (A : Fin rank → Fin width → R60) (h : Nat)
    (_inst0 : LatticeAccInst rank) (W0 : Fin width → Fin 64 → Int)
    (_inst1 : LatticeAccInst rank) (W1 : Fin width → Fin 64 → Int)
    (q q' : PM.Poly) : NormResetFoldOut rank width :=
  let Wfold : Fin width → Fin 64 → Int := fun col k => W0 col k + mulPoly64Int q (W1 col) k
  let D0 : Fin width → Fin 64 → Int := fun col k => balDigitLo h (Wfold col k)
  let D1 : Fin width → Fin 64 → Int := fun col k => balDigitHi h (Wfold col k)
  let T0 : Fin rank → R60 := fun r => dotR60 (A r) (vecToR60 D0)
  let T1 : Fin rank → R60 := fun r => dotR60 (A r) (vecToR60 D1)
  let c' : R60 := intToRq P60 64 q'
  let Unext : Fin rank → R60 := fun r k => T0 r k + mulRq P60 64 c' (T1 r) k
  let Wnext : Fin width → Fin 64 → Int := fun col k => D0 col k + mulPoly64Int q' (D1 col) k
  ⟨T0, T1, D0, D1, ⟨Unext⟩, Wnext⟩

/-- In-circuit deferred accumulator verifier check: checks ONLY the two linear target
equations in `R_60^{rank}` with **ZERO** `A_term * z` matrix multiplications! -/
def AccFoldCheck {rank : Nat} (h : Nat) (c c' : R60)
    (inst0 inst1 : LatticeAccInst rank) (T0 T1 : Fin rank → R60)
    (instNext : LatticeAccInst rank) : Prop :=
  (∀ r k, T0 r k + (Fin.ofNat P60 (2 * h) : F) * T1 r k =
    inst0.U r k + mulRq P60 64 c (inst1.U r) k) ∧
  (∀ r k, instNext.U r k = T0 r k + mulRq P60 64 c' (T1 r) k)

/-- **Theorem 5 (`split_accumulation_step_sound`)**:
Post-Quantum Pickles Deferred Lattice Terminal Split-Accumulation over `R_60`:
1. **Constructive Norm-Invariant Honest Folding**: Under `(1 + L_q) * h ≤ B_inf`,
   `(1 + L_q) * B_inf ≤ 2 h^2 - h`, and `width * 64 * B_inf^2 ≤ B_acc_sq`, folding any two
   valid accumulators `(U_0, W_0)` and `(U_1, W_1)` with `‖W_i‖_∞ ≤ B_inf` via `normResetFold`
   passes the 0-`A·z`-gate in-circuit `AccFoldCheck` AND produces `(U_next, W_next)` with
   **strictly invariant** `‖W_next‖_∞ ≤ B_inf` and `AccDecides A B_acc_sq U_next W_next`
   (`‖W_next‖₂² ≤ B_acc_sq`, preventing exponential norm blowup!).
2. **2-Fork Reset Unmixing + Deferred Target Recovery (via `two_column_hop_three_fork_sound`)**:
   From 2 distinct quinary reset challenges `q'_0 ≠ q'_1` where `A · (D_0 + c'_m D_1) = T_0 + c'_m T_1`
   and the in-circuit check `T_0 + (2h) T_1 = U_fold`, recovers `A · D_0 = T_0`, `A · D_1 = T_1`,
   `A · (D_0 + (2h) D_1) = U_fold`, and the explicit norm bound `‖D_0 + (2h) D_1‖_∞ ≤ (1 + 2h) B_d`.
3. **2-Fork Accumulation Unmixing (via `two_column_hop_three_fork_sound`)**:
   From 2 distinct quinary fold challenges `q_0 ≠ q_1` where
   `A · (W_0 + c_m z_step) = U_acc + c_m (w_step + c_step · T_step)`, recovers BOTH the
   previous accumulator opening `A · W_0 = U_acc` AND the current step's deferred lattice
   terminal opening `A · z_step = w_step + c_step · T_step`.
4. **Concrete SPLIFF `R_60` Norm-Invariance Regime Certificate** (`h = 8192`, `b = 16384`,
   `L_q = 16`, `B_inf = 139264`): proves fixed-point norm invariance with `56×` base-`b`
   headroom and strict `< P60 / 2` no-wrap margin. -/
theorem split_accumulation_step_sound {rank width : Nat}
    (A : Fin rank → Fin width → R60) :
    -- (1) Constructive norm-invariant honest split-accumulation fold
    (∀ (h L_q B_inf B_acc_sq : Nat),
      0 < h → (1 + L_q) * h ≤ B_inf → (1 + L_q) * B_inf ≤ 2 * h * h - h →
      width * 64 * (B_inf * B_inf) ≤ B_acc_sq →
      ∀ (inst0 inst1 : LatticeAccInst rank) (W0 W1 : Fin width → Fin 64 → Int)
        (q q' : PM.Poly),
        (∀ r, dotR60 (A r) (vecToR60 W0) = inst0.U r) →
        (∀ r, dotR60 (A r) (vecToR60 W1) = inst1.U r) →
        (∀ col k, (W0 col k).natAbs ≤ B_inf) →
        (∀ col k, (W1 col k).natAbs ≤ B_inf) →
        polyL1 q ≤ L_q → polyL1 q' ≤ L_q →
        let out := normResetFold A h inst0 W0 inst1 W1 q q'
        AccFoldCheck h (intToRq P60 64 q) (intToRq P60 64 q') inst0 inst1 out.T0 out.T1 out.instNext ∧
        (∀ col k, (out.WNext col k).natAbs ≤ B_inf) ∧
        AccDecides A B_acc_sq out.instNext out.WNext) ∧
    -- (2) 2-fork reset unmixing + deferred target recovery (via `two_column_hop_three_fork_sound`)
    (∀ (h B_d : Nat) (D0 D1 : Fin width → Fin 64 → Int)
       (T0 T1 U_fold : Fin rank → R60) (q'₀ q'₁ : PM.Poly),
      PM.short q'₀ → PM.short q'₁ → q'₀ ≠ q'₁ →
      (∀ col k, (D0 col k).natAbs ≤ B_d) →
      (∀ col k, (D1 col k).natAbs ≤ B_d) →
      (∀ r k, T0 r k + (Fin.ofNat P60 (2 * h) : F) * T1 r k = U_fold r k) →
      (∀ q' ∈ [q'₀, q'₁],
        let c' := intToRq P60 64 q'
        ∀ r : Fin rank,
          dotR60 (A r) (fun col k => vecToR60 D0 col k + mulRq P60 64 c' (vecToR60 D1 col) k) =
            fun k => T0 r k + mulRq P60 64 c' (T1 r) k) →
      let W_rec : Fin width → Fin 64 → Int := fun col k => D0 col k + ((2 * h : Nat) : Int) * D1 col k
      (∀ r, dotR60 (A r) (vecToR60 D0) = T0 r) ∧
      (∀ r, dotR60 (A r) (vecToR60 D1) = T1 r) ∧
      (∀ r, dotR60 (A r) (vecToR60 W_rec) = U_fold r) ∧
      (∀ col k, (W_rec col k).natAbs ≤ (1 + 2 * h) * B_d)) ∧
    -- (3) 2-fork accumulation unmixing (recovering prior accumulator + deferred step target)
    (∀ (W0 z_step : Fin width → R60) (U_acc w_step T_step : Fin rank → R60)
       (c_step : R60) (q₀ q₁ : PM.Poly),
      PM.short q₀ → PM.short q₁ → q₀ ≠ q₁ →
      let U_step : Fin rank → R60 := fun r k => w_step r k + mulRq P60 64 c_step (T_step r) k
      (∀ q ∈ [q₀, q₁],
        let c := intToRq P60 64 q
        ∀ r : Fin rank,
          dotR60 (A r) (fun col k => W0 col k + mulRq P60 64 c (z_step col) k) =
            fun k => U_acc r k + mulRq P60 64 c (U_step r) k) →
      (∀ r, dotR60 (A r) W0 = U_acc r) ∧
      (∀ r, dotR60 (A r) z_step = U_step r)) ∧
    -- (4) Concrete SPLIFF `R_60` norm-invariance regime certificate (`h = 8192`, `L_q = 16`, `B_inf = 139264`)
    ((1 + 16) * 8192 ≤ 139264 ∧
     (1 + 16) * 139264 ≤ 2 * 8192 * 8192 - 8192 ∧
     (1 + 16) * 139264 < P60 / 2) := by
  refine ⟨?_, ?_, ?_, by decide⟩
  · intro h L_q B_inf B_acc_sq hh hInv hRoom hSq
      inst0 inst1 W0 W1 q q' hA0 hA1 hB0 hB1 hLq hLq'
    dsimp only [normResetFold]
    let Wfold : Fin width → Fin 64 → Int := fun col k => W0 col k + mulPoly64Int q (W1 col) k
    let D0 : Fin width → Fin 64 → Int := fun col k => balDigitLo h (Wfold col k)
    let D1 : Fin width → Fin 64 → Int := fun col k => balDigitHi h (Wfold col k)
    let T0 : Fin rank → R60 := fun r => dotR60 (A r) (vecToR60 D0)
    let T1 : Fin rank → R60 := fun r => dotR60 (A r) (vecToR60 D1)
    let c : R60 := intToRq P60 64 q
    let c' : R60 := intToRq P60 64 q'
    let Unext : Fin rank → R60 := fun r k => T0 r k + mulRq P60 64 c' (T1 r) k
    let Wnext : Fin width → Fin 64 → Int := fun col k => D0 col k + mulPoly64Int q' (D1 col) k
    have hWfoldBnd : ∀ col k, (Wfold col k).natAbs ≤ 2 * h * h - h := by
      intro col k
      have hm := mulPoly64Int_l1_bound q (W1 col) L_q B_inf hLq (hB1 col) k
      have htri := Int.natAbs_add_le (W0 col k) (mulPoly64Int q (W1 col) k)
      have hsum : B_inf + L_q * B_inf = (1 + L_q) * B_inf := by rw [Nat.add_mul, Nat.one_mul]
      exact Nat.le_trans htri (Nat.le_trans (hsum ▸ Nat.add_le_add (hB0 col k) hm) hRoom)
    have hDig : ∀ col k,
        D0 col k + ((2 * h : Nat) : Int) * D1 col k = Wfold col k ∧
        (D0 col k).natAbs ≤ h ∧ (D1 col k).natAbs ≤ h :=
      fun col k => balDigit_spec h hh (Wfold col k) (hWfoldBnd col k)
    have hCheck1 : ∀ r k,
        T0 r k + (Fin.ofNat P60 (2 * h) : F) * T1 r k =
          inst0.U r k + mulRq P60 64 c (inst1.U r) k := by
      intro r k
      have hLHS :
          (fun j => T0 r j + (Fin.ofNat P60 (2 * h) : F) * T1 r j) =
          dotR60 (A r) (vecToR60 Wfold) := by
        have h1 := dotR60_scalar_rec (Fin.ofNat P60 (2 * h) : F) (A r) (vecToR60 D1)
        have h2 := dotR60_add_rec (A r) (vecToR60 D0)
          (fun col j => (Fin.ofNat P60 (2 * h) : F) * vecToR60 D1 col j)
        have hvec : (fun col j => vecToR60 D0 col j + (Fin.ofNat P60 (2 * h) : F) * vecToR60 D1 col j) =
            vecToR60 Wfold := by
          funext col j
          change intToF (D0 col j) + (Fin.ofNat P60 (2 * h) : F) * intToF (D1 col j) =
            intToF (Wfold col j)
          rw [← (hDig col j).1, intToF_add, intToF_mul, intToF_natCast]
        rw [← hvec, h2]
        funext j
        exact congrArg (T0 r j + ·) (congrFun h1 j).symm
      have hRHS :
          (fun j => inst0.U r j + mulRq P60 64 c (inst1.U r) j) =
          dotR60 (A r) (vecToR60 Wfold) := by
        have h1 := dotR60_scale_rec c (A r) (vecToR60 W1)
        have h2 := dotR60_add_rec (A r) (vecToR60 W0) (fun col => mulRq P60 64 c (vecToR60 W1 col))
        have hvec : (fun col j => vecToR60 W0 col j + mulRq P60 64 c (vecToR60 W1 col) j) =
            vecToR60 Wfold := by
          funext col
          unfold vecToR60 c
          rw [← intToRq_mulPoly64Int_rec q (W1 col), ← intToRq_add_rec]
        rw [← hA0 r, ← hA1 r, ← h1, ← h2, hvec]
      exact congrFun (hLHS.trans hRHS.symm) k
    have hWnextInf : ∀ col k, (Wnext col k).natAbs ≤ B_inf := by
      intro col k
      have hm := mulPoly64Int_l1_bound q' (D1 col) L_q h hLq' (fun j => (hDig col j).2.2) k
      have htri := Int.natAbs_add_le (D0 col k) (mulPoly64Int q' (D1 col) k)
      have hsum : h + L_q * h = (1 + L_q) * h := by rw [Nat.add_mul, Nat.one_mul]
      exact Nat.le_trans htri (Nat.le_trans (hsum ▸ Nat.add_le_add (hDig col k).2.1 hm) hInv)
    have hAnext : ∀ r, dotR60 (A r) (vecToR60 Wnext) = Unext r := by
      intro r
      have h1 := dotR60_scale_rec c' (A r) (vecToR60 D1)
      have h2 := dotR60_add_rec (A r) (vecToR60 D0) (fun col => mulRq P60 64 c' (vecToR60 D1 col))
      have hvec : (fun col j => vecToR60 D0 col j + mulRq P60 64 c' (vecToR60 D1 col) j) =
          vecToR60 Wnext := by
        funext col
        unfold vecToR60 c'
        rw [← intToRq_mulPoly64Int_rec q' (D1 col), ← intToRq_add_rec]
      rw [← hvec, h2]
      funext j
      exact congrArg (T0 r j + ·) (congrFun h1 j)
    have hNorm : normSqVec Wnext ≤ (B_acc_sq : Int) :=
      Int.le_trans (normSqVec_le_of_inf Wnext B_inf hWnextInf) (Int.ofNat_le.mpr hSq)
    exact ⟨⟨hCheck1, fun _ _ => rfl⟩, hWnextInf, ⟨hAnext, hNorm⟩⟩
  · intro h B_d D0 D1 T0 T1 U_fold q'₀ q'₁ hq0 hq1 hne hD0 hD1 hFold h2fork
    dsimp only
    obtain ⟨hAT0, hAT1⟩ :=
      (two_column_hop_three_fork_sound
        (fun _ => zeroRq P60 64) (fun _ => zeroRq P60 64)
        (vecToR60 D0) (vecToR60 D1)
        (zeroRq P60 64) (zeroRq P60 64) (zeroRq P60 64)).2.2
        A T0 T1 q'₀ q'₁ hq0 hq1 hne h2fork
    refine ⟨hAT0, hAT1, ?_, ?_⟩
    · intro r
      have h1 := dotR60_scalar_rec (Fin.ofNat P60 (2 * h) : F) (A r) (vecToR60 D1)
      have h2 := dotR60_add_rec (A r) (vecToR60 D0)
        (fun col j => (Fin.ofNat P60 (2 * h) : F) * vecToR60 D1 col j)
      have hvec : vecToR60 (fun col k => D0 col k + ((2 * h : Nat) : Int) * D1 col k) =
          (fun col j => vecToR60 D0 col j + (Fin.ofNat P60 (2 * h) : F) * vecToR60 D1 col j) := by
        funext col
        unfold vecToR60
        rw [intToRq_add_rec, intToRq_natScale_rec]
      rw [hvec, h2]
      funext k
      rw [hAT0 r, congrFun h1 k, hAT1 r, hFold r k]
    · intro col k
      have htri := Int.natAbs_add_le (D0 col k) (((2 * h : Nat) : Int) * D1 col k)
      have hmul : (((2 * h : Nat) : Int) * D1 col k).natAbs ≤ 2 * h * B_d := by
        rw [Int.natAbs_mul, Int.natAbs_natCast]
        exact Nat.mul_le_mul_left (2 * h) (hD1 col k)
      have hsum : B_d + 2 * h * B_d = (1 + 2 * h) * B_d := by rw [Nat.add_mul, Nat.one_mul]
      exact Nat.le_trans htri (hsum ▸ Nat.add_le_add (hD0 col k) hmul)
  · intro W0 z_step U_acc w_step T_step c_step q₀ q₁ hq0 hq1 hne
    dsimp only
    intro h2fork
    exact (two_column_hop_three_fork_sound
      (fun _ => zeroRq P60 64) (fun _ => zeroRq P60 64)
      W0 z_step
      (zeroRq P60 64) (zeroRq P60 64) (zeroRq P60 64)).2.2
      A U_acc (fun r k => w_step r k + mulRq P60 64 c_step (T_step r) k)
      q₀ q₁ hq0 hq1 hne h2fork

/-! ## 6. Post-Quantum Pickles Unbounded-Depth IVC (`T → ∞` Blockchain Chains) -/

/-- Post-Quantum Pickles IVC / Split-Accumulation Blockchain Scheme over `R_60`. -/
structure PqPicklesIvc (rank width : Nat) where
  State : Type
  Wit : Type
  StepProof : Type
  AccProof : Type
  A : Fin rank → Fin width → R60
  B_acc_sq : Nat
  s0 : State
  StepRel : State → State → Wit → Prop
  StepVerify : Nat → State → LatticeAccInst rank → StepProof → Bool
  AccVerify : LatticeAccInst rank → AccProof → Bool
  stepProofBytes : StepProof → Nat
  accProofBytes : AccProof → Nat
  stepVerifyWork : Nat → State → LatticeAccInst rank → StepProof → Nat
  accVerifyWork : LatticeAccInst rank → AccProof → Nat
  maxStepProofBytes : Nat
  maxAccBytes : Nat
  maxStepVerifyWork : Nat
  maxAccVerifyWork : Nat
  stepBytes_le : ∀ π, stepProofBytes π ≤ maxStepProofBytes
  accBytes_le : ∀ α, accProofBytes α ≤ maxAccBytes
  stepWork_le : ∀ t s u π, stepVerifyWork t s u π ≤ maxStepVerifyWork
  accWork_le : ∀ u α, accVerifyWork u α ≤ maxAccVerifyWork

/-- Constant-size height-`T` blockchain tip state receipt `(Acc_tip, π_tip, α_tip)`. -/
structure IvcTipReceipt {rank width : Nat} (I : PqPicklesIvc rank width) where
  accInst : LatticeAccInst rank
  stepProof : I.StepProof
  accProof : I.AccProof

/-- Tip verifier predicate: checks the single step proof and single deferred accumulator. -/
def TipVerify {rank width : Nat} (I : PqPicklesIvc rank width)
    (T : Nat) (s_tip : I.State) (r : IvcTipReceipt I) : Bool :=
  I.StepVerify T s_tip r.accInst r.stepProof && I.AccVerify r.accInst r.accProof

/-- Total byte size of a tip receipt. -/
def tipBytes {rank width : Nat} (I : PqPicklesIvc rank width) (r : IvcTipReceipt I) : Nat :=
  I.stepProofBytes r.stepProof + I.accProofBytes r.accProof

/-- Total verifier work for a tip receipt. -/
def tipVerifyWork {rank width : Nat} (I : PqPicklesIvc rank width)
    (T : Nat) (s_tip : I.State) (r : IvcTipReceipt I) : Nat :=
  I.stepVerifyWork T s_tip r.accInst r.stepProof + I.accVerifyWork r.accInst r.accProof

/-- Valid state-transition chain `s_0 → s_1 → ... → s_T` with witnesses `(w_1, ..., w_T)`. -/
def ValidChain {rank width : Nat} (I : PqPicklesIvc rank width)
    (T : Nat) (s_tip : I.State)
    (states : Fin (T + 1) → I.State) (wits : Fin T → I.Wit) : Prop :=
  states ⟨0, Nat.zero_lt_succ T⟩ = I.s0 ∧
  states ⟨T, Nat.lt_succ_self T⟩ = s_tip ∧
  ∀ t : Fin T,
    I.StepRel (states ⟨t.val, Nat.lt_succ_of_lt t.isLt⟩)
              (states ⟨t.val + 1, Nat.succ_lt_succ t.isLt⟩)
              (wits t)

/-- Iterated `T`-step norm-resetting split-accumulation chain starting from `(u_0, W_0)`. -/
def iterNormResetFold {rank width : Nat}
    (A : Fin rank → Fin width → R60) (h : Nat)
    (u0 : LatticeAccInst rank) (W0 : Fin width → Fin 64 → Int)
    (uStep : Nat → LatticeAccInst rank) (zStep : Nat → Fin width → Fin 64 → Int)
    (qStep qReset : Nat → PM.Poly) :
    Nat → LatticeAccInst rank × (Fin width → Fin 64 → Int)
  | 0 => (u0, W0)
  | t + 1 =>
    let prev := iterNormResetFold A h u0 W0 uStep zStep qStep qReset t
    let out := normResetFold A h prev.1 prev.2 (uStep t) (zStep t) (qStep t) (qReset t)
    (out.instNext, out.WNext)

/-- Linear Wald additive error budget across a height-`T` IVC chain: `(T + 1) * (ε_step + ε_acc)`. -/
def ivcErr (T : Nat) (ε_step ε_acc : Frac) : Frac :=
  ((T + 1 : Nat) : Frac) * (ε_step + ε_acc)

/-- **Theorem 6 (`pq_pickles_unbounded_ivc_knowledge_soundness`)**:
Post-Quantum Pickles / Split-Accumulation Unbounded-Depth Blockchain IVC Theorem:
1. **Constant Tip Size & Tip Verifier Work (`O(1)` independent of height `T`)**:
   For every height `T : Nat` (e.g. `T = 10^9` slots), `tipBytes ≤ maxStepProofBytes + maxAccBytes`
   and `tipVerifyWork ≤ maxStepVerifyWork + maxAccVerifyWork`.
2. **Strictly Invariant Accumulator Norm Across Arbitrary Chain Height `T`**:
   Folding `T` consecutive steps with `iterNormResetFold` maintains `‖W_T‖_∞ ≤ B_inf` and
   `AccDecides I.A I.B_acc_sq u_T W_T` (`‖W_T‖₂² ≤ B_acc_sq`) for **ALL** `T : Nat`
   (zero norm growth across unbounded chain length!).
3. **Unbounded-Depth Chain Knowledge Extraction**:
   Any accepting height-`T` tip receipt either extracts a full valid state-transition trace
   `s_0 → s_1 → ... → s_T` with witnesses `(w_1, ..., w_T)` AND an invariant-norm tip
   accumulator witness `AccDecides I.A I.B_acc_sq r.accInst W_tip`, OR exhibits an explicit
   accumulator, step, or Module-SIS break at some slot `t ≤ T`.
4. **Linear Wald Error Recurrence & Budget `(T + 1) * (ε_step + ε_acc)`** (zero square-root
   compounding across height `T`).
5. **Concrete `T = 10^9`-Block Corollary**: At `T = 1,000,000,000` slots and
   `ε_step + ε_acc ≤ 2^{-160}`, total chain soundness error stays strictly `< 2^{-130} < 2^{-128}`! -/
theorem pq_pickles_unbounded_ivc_knowledge_soundness {rank width : Nat}
    (I : PqPicklesIvc rank width)
    (BreakAcc : LatticeAccInst rank → I.AccProof → Prop)
    (BreakStep : Nat → I.State → LatticeAccInst rank → I.StepProof → Prop)
    (BreakMsis : Nat → LatticeAccInst rank → Prop)
    (hAccExt : ∀ u α, I.AccVerify u α = true →
      (∃ W, AccDecides I.A I.B_acc_sq u W) ∨ BreakAcc u α)
    (hBaseExt : ∀ s u π W,
      I.StepVerify 0 s u π = true → AccDecides I.A I.B_acc_sq u W →
      s = I.s0 ∨ BreakStep 0 s u π)
    (hStepExt : ∀ t s u π W,
      I.StepVerify (t + 1) s u π = true → AccDecides I.A I.B_acc_sq u W →
      (∃ s_prev w_curr u_prev π_prev W_prev,
        I.StepRel s_prev s w_curr ∧
        I.StepVerify t s_prev u_prev π_prev = true ∧
        AccDecides I.A I.B_acc_sq u_prev W_prev) ∨
      BreakStep (t + 1) s u π ∨ BreakMsis (t + 1) u) :
    -- (1) Strictly O(1) tip receipt size & tip verifier cost (independent of `T`)
    (∀ (T : Nat) (s_tip : I.State) (r : IvcTipReceipt I),
      tipBytes I r ≤ I.maxStepProofBytes + I.maxAccBytes ∧
      tipVerifyWork I T s_tip r ≤ I.maxStepVerifyWork + I.maxAccVerifyWork) ∧
    -- (2) Strictly invariant accumulator norm across arbitrary chain height `T : Nat`
    (∀ (h L_q B_inf : Nat),
      0 < h → (1 + L_q) * h ≤ B_inf → (1 + L_q) * B_inf ≤ 2 * h * h - h →
      width * 64 * (B_inf * B_inf) ≤ I.B_acc_sq →
      ∀ (u0 : LatticeAccInst rank) (W0 : Fin width → Fin 64 → Int)
        (uStep : Nat → LatticeAccInst rank) (zStep : Nat → Fin width → Fin 64 → Int)
        (qStep qReset : Nat → PM.Poly),
        AccDecides I.A I.B_acc_sq u0 W0 →
        (∀ col k, (W0 col k).natAbs ≤ B_inf) →
        (∀ t r, dotR60 (I.A r) (vecToR60 (zStep t)) = (uStep t).U r) →
        (∀ t col k, (zStep t col k).natAbs ≤ B_inf) →
        (∀ t, polyL1 (qStep t) ≤ L_q) → (∀ t, polyL1 (qReset t) ≤ L_q) →
        ∀ T : Nat,
          let tip := iterNormResetFold I.A h u0 W0 uStep zStep qStep qReset T
          (∀ col k, (tip.2 col k).natAbs ≤ B_inf) ∧
          AccDecides I.A I.B_acc_sq tip.1 tip.2) ∧
    -- (3) Unbounded-depth chain extraction for arbitrary `T : Nat`
    (∀ (T : Nat) (s_tip : I.State) (r : IvcTipReceipt I),
      TipVerify I T s_tip r = true →
      (∃ (states : Fin (T + 1) → I.State) (wits : Fin T → I.Wit)
         (W_tip : Fin width → Fin 64 → Int),
        ValidChain I T s_tip states wits ∧
        AccDecides I.A I.B_acc_sq r.accInst W_tip) ∨
      BreakAcc r.accInst r.accProof ∨
      (∃ t, t ≤ T ∧ ∃ s u π, BreakStep t s u π) ∨
      (∃ t, t ≤ T ∧ ∃ u, BreakMsis t u)) ∧
    -- (4) Exact linear Wald additive error recurrence & slot bound
    (∀ (T : Nat) (ε_step ε_acc : Frac),
      Frac.eqv (ivcErr (T + 1) ε_step ε_acc) (ivcErr T ε_step ε_acc + (ε_step + ε_acc)) ∧
      (∀ ε_slot : Frac, ε_step + ε_acc ≤ ε_slot →
        ivcErr T ε_step ε_acc ≤ ((T + 1 : Nat) : Frac) * ε_slot)) ∧
    -- (5) Concrete `T = 10^9`-block corollary: `< 2^{-130} < 2^{-128}` at `ε_step + ε_acc ≤ 2^{-160}`
    (∀ (ε_step ε_acc : Frac), ε_step + ε_acc ≤ Frac.twoNeg 160 →
      ivcErr 1000000000 ε_step ε_acc < Frac.twoNeg 130 ∧
      Frac.twoNeg 130 < Frac.twoNeg 128) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro T s_tip r
    exact ⟨Nat.add_le_add (I.stepBytes_le r.stepProof) (I.accBytes_le r.accProof),
      Nat.add_le_add (I.stepWork_le T s_tip r.accInst r.stepProof)
        (I.accWork_le r.accInst r.accProof)⟩
  · intro h L_q B_inf hh hInv hRoom hSq u0 W0 uStep zStep qStep qReset
      hAcc0 hW0 hStepA hStepInf hLq hLq' T
    induction T with
    | zero => exact ⟨hW0, hAcc0⟩
    | succ t ih =>
      obtain ⟨hPrevInf, hPrevAcc⟩ := ih
      have hStep := (split_accumulation_step_sound I.A).1 h L_q B_inf I.B_acc_sq
        hh hInv hRoom hSq
        (iterNormResetFold I.A h u0 W0 uStep zStep qStep qReset t).1 (uStep t)
        (iterNormResetFold I.A h u0 W0 uStep zStep qStep qReset t).2 (zStep t)
        (qStep t) (qReset t)
        hPrevAcc.1 (hStepA t) hPrevInf (hStepInf t) (hLq t) (hLq' t)
      exact ⟨hStep.2.1, hStep.2.2⟩
  · have hInd : ∀ (T : Nat) (s : I.State) (u : LatticeAccInst rank)
        (π : I.StepProof) (W : Fin width → Fin 64 → Int),
        I.StepVerify T s u π = true → AccDecides I.A I.B_acc_sq u W →
        (∃ (states : Fin (T + 1) → I.State) (wits : Fin T → I.Wit),
          ValidChain I T s states wits) ∨
        (∃ t, t ≤ T ∧ ∃ s' u' π', BreakStep t s' u' π') ∨
        (∃ t, t ≤ T ∧ ∃ u', BreakMsis t u') := by
      intro T
      induction T with
      | zero =>
        intro s u π W hVer hAcc
        rcases hBaseExt s u π W hVer hAcc with rfl | hB
        · left
          refine ⟨fun _ => I.s0, fun t => absurd t.isLt (Nat.not_lt_zero _),
            rfl, rfl, fun t => absurd t.isLt (Nat.not_lt_zero _)⟩
        · right; left; exact ⟨0, Nat.le_refl 0, s, u, π, hB⟩
      | succ t ih =>
        intro s u π W hVer hAcc
        rcases hStepExt t s u π W hVer hAcc with
          ⟨s_prev, w_curr, u_prev, π_prev, W_prev, hRel, hVerP, hAccP⟩ | hBStep | hBMsis
        · rcases ih s_prev u_prev π_prev W_prev hVerP hAccP with
            ⟨stPrev, wtPrev, h0, hEnd, hTrans⟩ | ⟨t', ht', hb⟩ | ⟨t', ht', hb⟩
          · left
            let states : Fin (t + 2) → I.State := fun idx =>
              if hlt : idx.val < t + 1 then stPrev ⟨idx.val, hlt⟩ else s
            let wits : Fin (t + 1) → I.Wit := fun idx =>
              if hlt : idx.val < t then wtPrev ⟨idx.val, hlt⟩ else w_curr
            refine ⟨states, wits, ?_, ?_, ?_⟩
            · dsimp only [states]; rw [dite_eq_left (Nat.zero_lt_succ t)]; exact h0
            · dsimp only [states]; rw [dite_eq_right (Nat.lt_irrefl (t + 1))]
            · intro j
              dsimp only [states, wits]
              by_cases hjt : j.val < t
              · have hj1 : j.val < t + 1 := Nat.lt_succ_of_lt hjt
                have hj2 : j.val + 1 < t + 1 := Nat.succ_lt_succ hjt
                rw [dite_eq_left hj1, dite_eq_left hj2, dite_eq_left hjt]
                exact hTrans ⟨j.val, hjt⟩
              · have hjeq : j.val = t := by have := j.isLt; omega
                have hj1 : j.val < t + 1 := j.isLt
                have hj2 : ¬ (j.val + 1 < t + 1) := by omega
                rw [dite_eq_left hj1, dite_eq_right hj2, dite_eq_right hjt]
                have hfin : (⟨j.val, hj1⟩ : Fin (t + 1)) = ⟨t, Nat.lt_succ_self t⟩ := Fin.ext hjeq
                rw [hfin, hEnd]
                exact hRel
          · right; left; exact ⟨t', Nat.le_succ_of_le ht', hb⟩
          · right; right; exact ⟨t', Nat.le_succ_of_le ht', hb⟩
        · right; left; exact ⟨t + 1, Nat.le_refl _, s, u, π, hBStep⟩
        · right; right; exact ⟨t + 1, Nat.le_refl _, u, hBMsis⟩
    intro T s_tip r hTip
    unfold TipVerify at hTip
    obtain ⟨hStepV, hAccV⟩ := Bool.and_eq_true_iff.mp hTip
    rcases hAccExt r.accInst r.accProof hAccV with ⟨W_tip, hAccDec⟩ | hBAcc
    · rcases hInd T s_tip r.accInst r.stepProof W_tip hStepV hAccDec with
        ⟨states, wits, hChain⟩ | hBS | hBM
      · exact Or.inl ⟨states, wits, W_tip, hChain, hAccDec⟩
      · exact Or.inr (Or.inr (Or.inl hBS))
      · exact Or.inr (Or.inr (Or.inr hBM))
    · exact Or.inr (Or.inl hBAcc)
  · intro T ε_step ε_acc
    refine ⟨?_, ?_⟩
    · unfold ivcErr Frac.eqv
      let S := ε_step + ε_acc
      change ((T + 1 + 1) * S.num) * (1 * S.den * S.den) =
        ((T + 1) * S.num * S.den + S.num * (1 * S.den)) * (1 * S.den)
      simp only [Nat.one_mul, Nat.add_mul]
      repeat rw [Nat.mul_assoc]
    · intro ε_slot hle
      unfold ivcErr
      exact frac_mul_le_mul_local (Frac.le_refl _) hle
  · intro ε_step ε_acc hle
    have h1 : ivcErr 1000000000 ε_step ε_acc ≤
        ((1000000001 : Nat) : Frac) * Frac.twoNeg 160 :=
      frac_mul_le_mul_local (Frac.le_refl _) hle
    have h2 : ((1000000001 : Nat) : Frac) * Frac.twoNeg 160 < Frac.twoNeg 130 := by
      unfold Frac.twoNeg
      rw [Frac.lt_def]
      change (1000000001 * 1) * 2 ^ 130 < 1 * (1 * 2 ^ 160)
      have hlt30 : 1000000001 < 2 ^ 30 := by decide
      have h160 : 2 ^ 30 * 2 ^ 130 = 2 ^ 160 := by rw [← Nat.pow_add]
      simp only [Nat.mul_one, Nat.one_mul]
      rw [← h160]
      exact Nat.mul_lt_mul_of_pos_right hlt30 (Nat.pow_pos (by decide))
    have h3 : Frac.twoNeg 130 < Frac.twoNeg 128 := by
      unfold Frac.twoNeg
      rw [Frac.lt_def]
      change 1 * 2 ^ 128 < 1 * 2 ^ 130
      have h130 : 2 ^ 2 * 2 ^ 128 = 2 ^ 130 := by rw [← Nat.pow_add]
      simp only [Nat.one_mul]
      rw [← h130]
      have hlt : 1 * 2 ^ 128 < 2 ^ 2 * 2 ^ 128 :=
        Nat.mul_lt_mul_of_pos_right (by decide) (Nat.pow_pos (by decide))
      simpa only [Nat.one_mul] using hlt
    have hlt130 : ivcErr 1000000000 ε_step ε_acc < Frac.twoNeg 130 := by
      rw [Frac.le_def] at h1
      rw [Frac.lt_def] at h2 ⊢
      let a := ivcErr 1000000000 ε_step ε_acc
      let b := ((1000000001 : Nat) : Frac) * Frac.twoNeg 160
      let c := Frac.twoNeg 130
      have hmul1 : a.num * b.den * c.den ≤ b.num * a.den * c.den :=
        Nat.mul_le_mul_right c.den h1
      have hmul2 : b.num * c.den * a.den < c.num * b.den * a.den :=
        Nat.mul_lt_mul_of_pos_right h2 a.pos
      have hcomm1 : b.num * a.den * c.den = b.num * c.den * a.den := by ac_rfl
      rw [← hcomm1] at hmul2
      have hltAll : a.num * b.den * c.den < c.num * b.den * a.den :=
        Nat.lt_of_le_of_lt hmul1 hmul2
      have hcommL : a.num * b.den * c.den = (a.num * c.den) * b.den := by ac_rfl
      have hcommR : c.num * b.den * a.den = (c.num * a.den) * b.den := by ac_rfl
      rw [hcommL, hcommR] at hltAll
      exact Nat.lt_of_mul_lt_mul_right hltAll
    exact ⟨hlt130, h3⟩

end Spliff.Recursion

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.Recursion.decompose15_spec
  Spliff.Recursion.recursive_pm60_limb15_v8_nowrap_sound
  Spliff.Recursion.recursive_byte_square_norm_sound
  Spliff.Recursion.geomNodes_eq_sum_pow
  Spliff.Recursion.geomNodes_closed
  Spliff.Recursion.recursive_k_to_1_pcd_knowledge_soundness
  Spliff.Recursion.ntt16_slot8_mul_sound
  Spliff.Recursion.split_accumulation_step_sound
  Spliff.Recursion.pq_pickles_unbounded_ivc_knowledge_soundness
