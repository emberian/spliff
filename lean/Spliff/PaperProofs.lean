import PositiveConeGram
import Spliff.Prime
import Spliff.OuterCascade

/-!
# `Spliff.PaperProofs` — Complete Mechanization of Deferred & Prose Paper Proofs

Machine-checks every theorem, probability/tail bound, ring-splitting criterion, and algebraic
derivation from the manuscript sections (`04_gram_folding.tex`, `05_closure.tex`, and `A_proofs.tex`)
in stdlib-only Lean 4.37.1 (`0` axioms beyond Lean's standard three, `0` opaque constants):

1. **Theorem 3 (`thm:knowledge`, `A_proofs.tex`) — Expected-Call Fiber Resampling, Modal Pre-`J`
   Rational Reference & Cauchy–Schwarz `K * sqrt(Adv_uniq) + Adv_cons` Reduction**:
   - `fiber_resampling_expected_calls_and_repeat`
   - `modal_reference_two_attempt_disagreement`
   - `discrete_cauchy_schwarz_nat`
   - `theorem3_interactive_knowledge_soundness_cauchy_schwarz`
2. **Sub-Gaussian MGF Completeness Tail `< 2^{-1249}` (`04_gram_folding.tex`)**:
   - `central_binom_conv_eq_pow4`
   - `bin1_row_even_moment_le`
   - `bin1_subgaussian_mgf_tail_lt_two_neg_1249`
3. **Rejection-sampling joint mass off the clamp and finite-law tail (`05_closure.tex`)**:
   - `lyubashevsky_rejection_hvzk_and_tail_lt_two_neg_100`
   - `unshifted_clamp_mass_lt_two_neg_100`
4. **Lyubashevsky–Seiler Partially-Splitting Single-Column Leaf Unit Invertibility (`05_closure.tex`)**:
   - `lyubashevsky_seiler_q36_and_pls_ternary_units`
   - `babybear_complete_split_zero_divisor`

(Companion manuscript & system completeness theorems 5–7 live in `Spliff.CompletenessProofs`.)
-/

namespace Spliff.PaperProofs

set_option autoImplicit false
set_option maxHeartbeats 4000000
set_option maxRecDepth 16384
set_option exponentiation.threshold 2048

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open PositiveConeGram.Extraction
open PositiveConeGram.Falsifiers
open PositiveConeGram.Composition
open PositiveConeGram.TopLevel
open PositiveConeGram.SecurityReduction
open PositiveConeGram.GameExtractor

/-! ## 0. Exact `Frac` & Finite-Sum Algebra Helpers -/

@[simp] theorem Frac.zero_num : (0 : Frac).num = 0 := rfl
@[simp] theorem Frac.zero_den : (0 : Frac).den = 1 := rfl
@[simp] theorem Frac.one_num : (1 : Frac).num = 1 := rfl
@[simp] theorem Frac.one_den : (1 : Frac).den = 1 := rfl
@[simp] theorem Frac.add_num (a b : Frac) : (a + b).num = a.num * b.den + b.num * a.den := rfl
@[simp] theorem Frac.add_den (a b : Frac) : (a + b).den = a.den * b.den := rfl
@[simp] theorem Frac.mul_num (a b : Frac) : (a * b).num = a.num * b.num := rfl
@[simp] theorem Frac.mul_den (a b : Frac) : (a * b).den = a.den * b.den := rfl

/-- Exact rational equivalence on `Frac` (`a.num / a.den = b.num / b.den`). -/
def Frac.eqv (a b : Frac) : Prop :=
  a.num * b.den = b.num * a.den

instance (a b : Frac) : Decidable (Frac.eqv a b) :=
  inferInstanceAs (Decidable (a.num * b.den = b.num * a.den))

/-- Guarded nonnegative difference `a - b` on `Frac` (`0` when `a ≤ b`). -/
def Frac.sub (a b : Frac) : Frac :=
  ⟨a.num * b.den - b.num * a.den, a.den * b.den, Nat.mul_pos a.pos b.pos⟩

/-- Exact division `a / b` on `Frac` (defaulting to `0` if `b.num = 0`). -/
def Frac.divFrac (a b : Frac) : Frac :=
  if h : 0 < b.num then
    ⟨a.num * b.den, a.den * b.num, Nat.mul_pos a.pos h⟩
  else 0

/-- Minimum of two exact nonnegative fractions. -/
def Frac.minFrac (a b : Frac) : Frac :=
  if a ≤ b then a else b

/-- Finite sum `∑_{i < n} f i` in `Nat`. -/
def sumNat : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => sumNat n f + f n

/-- Finite sum `∑_{i < n} f i` in `Frac`. -/
def sumFrac : Nat → (Nat → Frac) → Frac
  | 0, _ => 0
  | n + 1, f => sumFrac n f + f n

theorem Frac.eqv_iff_le_and_ge (a b : Frac) :
    Frac.eqv a b ↔ (a ≤ b ∧ b ≤ a) := by
  unfold Frac.eqv
  rw [Frac.le_def, Frac.le_def]
  omega

theorem Frac.eqv_refl (a : Frac) : Frac.eqv a a := rfl

theorem Frac.eqv_symm {a b : Frac} (h : Frac.eqv a b) : Frac.eqv b a := h.symm

theorem Frac.eqv_trans {a b c : Frac} (h1 : Frac.eqv a b) (h2 : Frac.eqv b c) :
    Frac.eqv a c := by
  have ⟨l1, r1⟩ := (Frac.eqv_iff_le_and_ge a b).mp h1
  have ⟨l2, r2⟩ := (Frac.eqv_iff_le_and_ge b c).mp h2
  exact (Frac.eqv_iff_le_and_ge a c).mpr ⟨Frac.le_trans l1 l2, Frac.le_trans r2 r1⟩

theorem Frac.mul_le_mul {a b c d : Frac} (hab : a ≤ b) (hcd : c ≤ d) :
    a * c ≤ b * d := by
  rw [Frac.le_def] at *
  show (a.num * c.num) * (b.den * d.den) ≤ (b.num * d.num) * (a.den * c.den)
  calc (a.num * c.num) * (b.den * d.den)
      = (a.num * b.den) * (c.num * d.den) := by ac_rfl
    _ ≤ (b.num * a.den) * (d.num * c.den) := Nat.mul_le_mul hab hcd
    _ = (b.num * d.num) * (a.den * c.den) := by ac_rfl

theorem Frac.pow_le_pow {a b : Frac} (hab : a ≤ b) : ∀ k : Nat, a ^ k ≤ b ^ k
  | 0 => Frac.le_refl _
  | k + 1 => by
    change a ^ k * a ≤ b ^ k * b
    exact Frac.mul_le_mul (Frac.pow_le_pow hab k) hab

theorem Frac.sub_le_iff_le_add {a b c : Frac} (hba : b ≤ a) :
    Frac.sub a b ≤ c ↔ a ≤ b + c := by
  rw [Frac.le_def] at hba
  unfold Frac.sub
  rw [Frac.le_def, Frac.le_def]
  show (a.num * b.den - b.num * a.den) * c.den ≤ c.num * (a.den * b.den) ↔
       a.num * (b.den * c.den) ≤ (b.num * c.den + c.num * b.den) * a.den
  have h1 : (a.num * b.den - b.num * a.den) * c.den =
      a.num * (b.den * c.den) - (b.num * c.den) * a.den := by
    rw [Nat.sub_mul]
    congr 1 <;> ac_rfl
  have h2 : (b.num * c.den + c.num * b.den) * a.den =
      (b.num * c.den) * a.den + c.num * (a.den * b.den) := by
    rw [Nat.add_mul]
    congr 1; ac_rfl
  have h3 : (b.num * c.den) * a.den ≤ a.num * (b.den * c.den) := by
    calc (b.num * c.den) * a.den
        = (b.num * a.den) * c.den := by ac_rfl
      _ ≤ (a.num * b.den) * c.den := Nat.mul_le_mul_right _ hba
      _ = a.num * (b.den * c.den) := by ac_rfl
  rw [h1, h2]
  omega

theorem Frac.ofDiv_add_same_den (a b d : Nat) (hd : 0 < d) :
    Frac.eqv (Frac.ofDiv a d + Frac.ofDiv b d) (Frac.ofDiv (a + b) d) := by
  unfold Frac.eqv Frac.ofDiv
  simp only [hd, ↓reduceDIte]
  show (a * d + b * d) * d = (a + b) * (d * d)
  rw [Nat.add_mul, Nat.add_mul]
  congr 1 <;> ac_rfl

theorem Frac.ofDiv_le_ofDiv_same_den {a b d : Nat} (hd : 0 < d) (hab : a ≤ b) :
    Frac.ofDiv a d ≤ Frac.ofDiv b d := by
  unfold Frac.ofDiv
  simp only [hd, ↓reduceDIte, Frac.le_def]
  exact Nat.mul_le_mul_right d hab

theorem Frac.ofDiv_pow (a b : Nat) (hb : 0 < b) : ∀ k : Nat,
    (Frac.ofDiv a b) ^ k = Frac.ofDiv (a ^ k) (b ^ k)
  | 0 => rfl
  | k + 1 => by
    have hbk : 0 < b ^ k := Nat.pow_pos hb
    have hbk1 : 0 < b ^ (k + 1) := Nat.pow_pos hb
    change (Frac.ofDiv a b) ^ k * Frac.ofDiv a b = Frac.ofDiv (a ^ (k + 1)) (b ^ (k + 1))
    rw [Frac.ofDiv_pow a b hb k]
    simp only [Frac.ofDiv, hb, hbk, hbk1, ↓reduceDIte]
    rfl

/-- O(log n) binary exponentiation on `Nat` for instant kernel evaluation without WHNF tower blowup. -/
def fastPowNat (a : Nat) : Nat → Nat → Nat
  | 0, _ => 1
  | _ + 1, 0 => 1
  | fuel + 1, n =>
    let half := fastPowNat a fuel (n / 2)
    let sq := half * half
    if n % 2 = 1 then sq * a else sq

theorem fastPowNat_eq (a : Nat) : ∀ (fuel n : Nat), n < 2 ^ fuel → fastPowNat a fuel n = a ^ n
  | 0, n, h => by
    have hn0 : n = 0 := by simp at h; omega
    subst hn0; rfl
  | _ + 1, 0, _ => rfl
  | fuel + 1, n + 1, h => by
    rw [Nat.pow_succ] at h
    simp only [fastPowNat]
    rw [fastPowNat_eq a fuel ((n + 1) / 2) (by omega), ← Nat.pow_add]
    by_cases hodd : (n + 1) % 2 = 1
    · simp only [hodd, ↓reduceIte, ← Nat.pow_succ]; congr 1; omega
    · simp only [hodd, ↓reduceIte]; congr 1; omega

theorem sumNat_le {n : Nat} {f g : Nat → Nat} (h : ∀ i, i < n → f i ≤ g i) :
    sumNat n f ≤ sumNat n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    simp only [sumNat]
    exact Nat.add_le_add (ih (fun i hi => h i (by omega))) (h n (by omega))

theorem sumNat_congr {n : Nat} {f g : Nat → Nat} (h : ∀ i, i < n → f i = g i) :
    sumNat n f = sumNat n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumNat, ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumNat_add (n : Nat) (f g : Nat → Nat) :
    sumNat n (fun i => f i + g i) = sumNat n f + sumNat n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumNat, ih]; omega

theorem sumNat_mul_left (n c : Nat) (f : Nat → Nat) :
    sumNat n (fun i => c * f i) = c * sumNat n f := by
  induction n with
  | zero => simp [sumNat]
  | succ n ih => simp only [sumNat, ih, Nat.mul_add]

theorem sumNat_mul_right (n c : Nat) (f : Nat → Nat) :
    sumNat n (fun i => f i * c) = sumNat n f * c := by
  induction n with
  | zero => simp [sumNat]
  | succ n ih => simp only [sumNat, ih, Nat.add_mul]

theorem sumNat_const (n c : Nat) :
    sumNat n (fun _ => c) = n * c := by
  induction n with
  | zero => simp [sumNat]
  | succ n ih => simp only [sumNat, ih, Nat.add_mul, Nat.one_mul]

theorem sumFrac_le {n : Nat} {f g : Nat → Frac} (h : ∀ i, i < n → f i ≤ g i) :
    sumFrac n f ≤ sumFrac n g := by
  induction n with
  | zero => exact Frac.le_refl _
  | succ n ih =>
    simp only [sumFrac]
    exact Frac.add_le_add (ih (fun i hi => h i (by omega))) (h n (by omega))

theorem sumFrac_const_one (n : Nat) :
    Frac.eqv (sumFrac n (fun _ => (1 : Frac))) (n : Frac) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold Frac.eqv at ih ⊢
    simp only [sumFrac, Frac.add_num, Frac.add_den, Frac.one_num, Frac.one_den, Nat.mul_one, Nat.one_mul]
    have h1 : (sumFrac n fun _ => (1 : Frac)).num = n * (sumFrac n fun _ => (1 : Frac)).den := by
      simpa [Nat.mul_one] using ih
    rw [h1, Nat.add_mul, Nat.one_mul]

theorem sumFrac_const_ofDiv (n c d : Nat) (hd : 0 < d) :
    Frac.eqv (sumFrac n (fun _ => Frac.ofDiv c d)) (Frac.ofDiv (n * c) d) := by
  induction n with
  | zero =>
    unfold Frac.eqv sumFrac Frac.ofDiv
    simp [hd]
  | succ n ih =>
    have ⟨h1, h2⟩ := (Frac.eqv_iff_le_and_ge _ _).mp ih
    have hadd1 : sumFrac n (fun _ => Frac.ofDiv c d) + Frac.ofDiv c d ≤
        Frac.ofDiv (n * c) d + Frac.ofDiv c d := Frac.add_le_add h1 (Frac.le_refl _)
    have hadd2 : Frac.ofDiv (n * c) d + Frac.ofDiv c d ≤
        sumFrac n (fun _ => Frac.ofDiv c d) + Frac.ofDiv c d := Frac.add_le_add h2 (Frac.le_refl _)
    have hsame := (Frac.eqv_iff_le_and_ge _ _).mp (Frac.ofDiv_add_same_den (n * c) c d hd)
    have hstep : (n + 1) * c = n * c + c := by rw [Nat.add_mul, Nat.one_mul]
    rw [hstep]
    exact (Frac.eqv_iff_le_and_ge _ _).mpr
      ⟨Frac.le_trans hadd1 hsame.1, Frac.le_trans hsame.2 hadd2⟩

/-! ## 1. Theorem 3 (`thm:knowledge`, `A_proofs.tex`) — Fiber Resampling, Modal Pre-`J` Reference & Cauchy–Schwarz -/

/-- Probability `k_acc / F` of entering a row fiber with `k_acc` accepting choices out of `F`. -/
def fiberEnterProb (k_acc F : Nat) : Frac :=
  Frac.ofDiv k_acc F

/-- Exact expected conditional resampling calls `F / k_acc` until acceptance on a nonempty fiber. -/
def fiberGeomCondExpectedCalls (k_acc F : Nat) : Frac :=
  if 0 < k_acc then Frac.ofDiv F k_acc else 0

/-- Partial `T`-step geometric expectation `∑_{m < T} ((F - k_acc) / F)^m`. -/
def fiberPartialGeomCalls (k_acc F : Nat) : Nat → Frac
  | 0 => 0
  | T + 1 =>
    let prev := fiberPartialGeomCalls k_acc F T
    (1 : Frac) + Frac.ofDiv (F - k_acc) F * prev

/-- Unconditional expected resampling calls contributed by a row fiber (`(k_acc / F) * (F / k_acc)` if `k_acc > 0`, `0` if `k_acc = 0`). -/
def fiberRowExpectedCalls (k_acc F : Nat) : Frac :=
  if 0 < k_acc then fiberEnterProb k_acc F * fiberGeomCondExpectedCalls k_acc F else 0

/-- Joint probability `(k_acc / F) * (1 / k_acc)` of entering the fiber and resampling the anchor row itself. -/
def fiberRowRepeatAnchorMass (k_acc F : Nat) : Frac :=
  if 0 < k_acc then fiberEnterProb k_acc F * Frac.ofDiv 1 k_acc else 0

/-- **Theorem 3a (`fiber_resampling_expected_calls_and_repeat`) — Fiber Expected Calls & Repeat Bound**:
On a row fiber of size `0 < F` (`F = s^τ`) with `k_acc ≤ F` accepting choices:
1. **Stationary Bellman Equation** (`0 < k_acc`):
   `1 + ((F - k_acc) / F) * (F / k_acc) ==ᶠ (F / k_acc)`.
2. **Horizon-Free Partial Geometric Telescoping** (`∀ T : Nat`):
   `(k_acc / F) * ∑_{m < T} ((F - k_acc) / F)^m ≤ 1` for all `k_acc ≤ F` (including `k_acc = 0`).
3. **Unconditional Expected Calls**: `fiberRowExpectedCalls k_acc F ==ᶠ 1` when `0 < k_acc`,
   `fiberRowExpectedCalls k_acc F ≤ 1` for all `k_acc ≤ F`, and across `K` rows plus the anchor call,
   `1 + ∑_{a < K} fiberRowExpectedCalls (kRow a) F ≤ K + 1`.
4. **Conditional Uniformity & Repeat-Anchor Bound**: `fiberRowRepeatAnchorMass k_acc F ==ᶠ 1 / F`
   when `0 < k_acc`, `fiberRowRepeatAnchorMass k_acc F ≤ 1 / F` for all `k_acc ≤ F`, and across
   `K` rows, `∑_{a < K} fiberRowRepeatAnchorMass (kRow a) F ≤ K / F`. -/
theorem fiber_resampling_expected_calls_and_repeat
    (F k_acc K : Nat) (kRow : Nat → Nat)
    (hF : 0 < F) (hk : k_acc ≤ F) (hkRow : ∀ a, a < K → kRow a ≤ F) :
    -- (1) Bellman equation when `0 < k_acc`:
    (0 < k_acc →
      Frac.eqv ((1 : Frac) + Frac.ofDiv (F - k_acc) F * fiberGeomCondExpectedCalls k_acc F)
               (fiberGeomCondExpectedCalls k_acc F)) ∧
    -- (2) Finite-horizon partial geometric sum `≤ 1` for all `T : Nat`:
    (∀ T : Nat, fiberEnterProb k_acc F * fiberPartialGeomCalls k_acc F T ≤ (1 : Frac)) ∧
    -- (3) Exact row expected calls (`==ᶠ 1` if `0 < k_acc`, `≤ 1` always) & total `≤ K + 1`:
    ((0 < k_acc → Frac.eqv (fiberRowExpectedCalls k_acc F) (1 : Frac)) ∧
     fiberRowExpectedCalls k_acc F ≤ (1 : Frac) ∧
     (1 : Frac) + sumFrac K (fun a => fiberRowExpectedCalls (kRow a) F) ≤ ((K + 1 : Nat) : Frac)) ∧
    -- (4) Exact repeat-anchor mass (`==ᶠ 1 / F` if `0 < k_acc`, `≤ 1 / F` always) & total `≤ K / F`:
    ((0 < k_acc → Frac.eqv (fiberRowRepeatAnchorMass k_acc F) (Frac.ofDiv 1 F)) ∧
     fiberRowRepeatAnchorMass k_acc F ≤ Frac.ofDiv 1 F ∧
     sumFrac K (fun a => fiberRowRepeatAnchorMass (kRow a) F) ≤ Frac.ofDiv K F) := by
  have hRowCallLe : ∀ k, k ≤ F → fiberRowExpectedCalls k F ≤ (1 : Frac) := by
    intro k _
    unfold fiberRowExpectedCalls fiberEnterProb fiberGeomCondExpectedCalls
    by_cases hpos : 0 < k
    · simp only [hpos, hF, Frac.ofDiv, ↓reduceIte, ↓reduceDIte, Frac.le_def,
                 Frac.mul_num, Frac.mul_den, Frac.one_num, Frac.one_den, Nat.mul_one, Nat.one_mul]
      exact Nat.le_of_eq (by ac_rfl)
    · simp only [hpos, ↓reduceIte, Frac.le_def]
      decide
  have hRowRepLe : ∀ k, k ≤ F → fiberRowRepeatAnchorMass k F ≤ Frac.ofDiv 1 F := by
    intro k _
    unfold fiberRowRepeatAnchorMass fiberEnterProb
    by_cases hpos : 0 < k
    · simp only [hpos, hF, Frac.ofDiv, ↓reduceIte, ↓reduceDIte, Frac.le_def,
                 Frac.mul_num, Frac.mul_den, Nat.mul_one, Nat.one_mul]
      exact Nat.le_of_eq (by ac_rfl)
    · simp only [hpos, hF, Frac.ofDiv, ↓reduceIte, ↓reduceDIte, Frac.le_def, Frac.zero_num, Frac.zero_den]
      omega
  refine ⟨?_, ?_, ⟨?_, hRowCallLe k_acc hk, ?_⟩, ⟨?_, hRowRepLe k_acc hk, ?_⟩⟩
  · -- (1) Bellman stationary equation:
    intro hpos
    unfold fiberGeomCondExpectedCalls Frac.eqv
    simp only [hpos, hF, Frac.ofDiv, ↓reduceIte, ↓reduceDIte, Frac.add_num, Frac.add_den,
               Frac.mul_num, Frac.mul_den, Frac.one_num, Frac.one_den, Nat.one_mul, Nat.mul_one]
    have hsum : F * k_acc + (F - k_acc) * F = F * F := by
      rw [Nat.mul_comm F k_acc, ← Nat.add_mul]
      have h2 : k_acc + (F - k_acc) = F := by omega
      rw [h2]
    rw [hsum]
    ac_rfl
  · -- (2) Partial-horizon geometric telescoping `≤ 1` by induction on `T`:
    intro T
    induction T with
    | zero =>
      unfold fiberPartialGeomCalls fiberEnterProb
      simp only [hF, Frac.ofDiv, ↓reduceDIte, Frac.le_def, Frac.mul_num, Frac.mul_den,
                 Frac.zero_num, Frac.zero_den, Frac.one_num, Frac.one_den]
      omega
    | succ T ih =>
      unfold fiberPartialGeomCalls
      dsimp only
      let e := fiberEnterProb k_acc F
      let q := Frac.ofDiv (F - k_acc) F
      let p := fiberPartialGeomCalls k_acc F T
      have hdist : Frac.eqv (e * ((1 : Frac) + q * p)) (e + q * (e * p)) := by
        dsimp only [e, q]
        unfold fiberEnterProb Frac.eqv
        simp only [hF, Frac.ofDiv, ↓reduceDIte, Frac.add_num, Frac.add_den,
                   Frac.mul_num, Frac.mul_den, Frac.one_num, Frac.one_den,
                   Nat.one_mul, Nat.mul_one, Nat.mul_add, Nat.add_mul]
        ac_rfl
      have hstep1 := (Frac.eqv_iff_le_and_ge _ _).mp hdist |>.1
      have hstep2 : e + q * (e * p) ≤ e + q * (1 : Frac) :=
        Frac.add_le_add (Frac.le_refl e) (Frac.mul_le_mul (Frac.le_refl q) ih)
      have hstep3 : e + q * (1 : Frac) ≤ (1 : Frac) := by
        dsimp only [e, q]
        unfold fiberEnterProb
        simp only [hF, Frac.ofDiv, ↓reduceDIte, Frac.le_def, Frac.add_num, Frac.add_den,
                   Frac.mul_num, Frac.mul_den, Frac.one_num, Frac.one_den, Nat.mul_one, Nat.one_mul]
        rw [← Nat.add_mul]
        have : k_acc + (F - k_acc) = F := by omega
        rw [this]
        exact Nat.le_refl _
      exact Frac.le_trans hstep1 (Frac.le_trans hstep2 hstep3)
  · -- (3a) `0 < k_acc → fiberRowExpectedCalls k_acc F ==ᶠ 1`:
    intro hpos
    unfold fiberRowExpectedCalls fiberEnterProb fiberGeomCondExpectedCalls Frac.eqv
    simp only [hpos, hF, Frac.ofDiv, ↓reduceIte, ↓reduceDIte]
    show (k_acc * F) * 1 = 1 * (F * k_acc)
    ac_rfl
  · -- (3c) `1 + sumFrac K ... ≤ K + 1`:
    have hsumLe : sumFrac K (fun a => fiberRowExpectedCalls (kRow a) F) ≤
        sumFrac K (fun _ => (1 : Frac)) :=
      sumFrac_le (fun a ha => hRowCallLe (kRow a) (hkRow a ha))
    have hK := (Frac.eqv_iff_le_and_ge _ _).mp (sumFrac_const_one K) |>.1
    have h1K : (1 : Frac) + sumFrac K (fun a => fiberRowExpectedCalls (kRow a) F) ≤
        (1 : Frac) + (K : Frac) :=
      Frac.add_le_add (Frac.le_refl _) (Frac.le_trans hsumLe hK)
    have hEq : (1 : Frac) + (K : Frac) ≤ ((K + 1 : Nat) : Frac) := by
      rw [Frac.le_def]
      show (1 * 1 + K * 1) * 1 ≤ (K + 1) * (1 * 1)
      omega
    exact Frac.le_trans h1K hEq
  · -- (4a) `0 < k_acc → fiberRowRepeatAnchorMass k_acc F ==ᶠ 1 / F`:
    intro hpos
    unfold fiberRowRepeatAnchorMass fiberEnterProb Frac.eqv
    simp only [hpos, hF, Frac.ofDiv, ↓reduceIte, ↓reduceDIte]
    show (k_acc * 1) * F = 1 * (F * k_acc)
    ac_rfl
  · -- (4c) `sumFrac K ... ≤ K / F`:
    have hsumLe : sumFrac K (fun a => fiberRowRepeatAnchorMass (kRow a) F) ≤
        sumFrac K (fun _ => Frac.ofDiv 1 F) :=
      sumFrac_le (fun a ha => hRowRepLe (kRow a) (hkRow a ha))
    have hKF := (Frac.eqv_iff_le_and_ge _ _).mp (sumFrac_const_ofDiv K 1 F hF) |>.1
    rw [Nat.mul_one] at hKF
    exact Frac.le_trans hsumLe hKF

/-- Sum of squares `∑_{x ∈ xs} x^2` over a finite list of `Nat` outcome masses. -/
def listSumSqNat : List Nat → Nat
  | [] => 0
  | x :: xs => x * x + listSumSqNat xs

/-- Maximum element `max_{x ∈ xs} x` over a finite list of `Nat` outcome masses (`0` on `[]`). -/
def listMaxNat : List Nat → Nat
  | [] => 0
  | x :: xs =>
    let m := listMaxNat xs
    if m ≤ x then x else m

private theorem mem_le_listMaxNat : ∀ (xs : List Nat) (y : Nat), y ∈ xs → y ≤ listMaxNat xs
  | [], _, h => by simp at h
  | x :: xs, y, h => by
    simp only [listMaxNat]
    rcases List.mem_cons.mp h with rfl | htail
    · by_cases hm : listMaxNat xs ≤ y <;> simp [hm] <;> omega
    · have ih := mem_le_listMaxNat xs y htail
      by_cases hm : listMaxNat xs ≤ x <;> simp [hm] <;> omega

private theorem listMaxNat_le_listSumNat : ∀ (xs : List Nat), listMaxNat xs ≤ listSumNat xs
  | [] => Nat.le_refl 0
  | x :: xs => by
    simp only [listMaxNat, listSumNat]
    have ih := listMaxNat_le_listSumNat xs
    by_cases hm : listMaxNat xs ≤ x <;> simp [hm] <;> omega

private theorem listSumSqNat_le_mul_sum : ∀ (xs : List Nat) (M : Nat),
    (∀ y ∈ xs, y ≤ M) → listSumSqNat xs ≤ M * listSumNat xs
  | [], _, _ => by simp [listSumSqNat, listSumNat]
  | x :: xs, M, h => by
    simp only [listSumSqNat, listSumNat, Nat.mul_add]
    have hx : x * x ≤ M * x := Nat.mul_le_mul_right x (h x (.head _))
    have hxs := listSumSqNat_le_mul_sum xs M (fun y hy => h y (.tail _ hy))
    exact Nat.add_le_add hx hxs

/-- **Theorem 3b (`modal_reference_two_attempt_disagreement`) — Modal Pre-`J` Two-Attempt Disagreement**:
For any finite list of outcome masses `masses : List Nat` with total mass `pi = listSumNat masses`
and modal (maximum) outcome mass `m = listMaxNat masses`:
1. `m ≤ pi` and `∑ x^2 ≤ m * pi`,
2. `pi * (pi - m) ≤ pi^2 - ∑ x^2`,
3. `(pi - m)^2 ≤ pi * (pi - m) ≤ pi^2 - ∑ x^2` (the two-attempt disagreement mass dominates the
   square of the off-mode mass `pi - m`). -/
theorem modal_reference_two_attempt_disagreement (masses : List Nat) :
    let pi := listSumNat masses
    let m := listMaxNat masses
    m ≤ pi ∧
    listSumSqNat masses ≤ m * pi ∧
    pi * (pi - m) ≤ pi * pi - listSumSqNat masses ∧
    (pi - m) * (pi - m) ≤ pi * (pi - m) ∧
    (pi - m) * (pi - m) ≤ pi * pi - listSumSqNat masses := by
  dsimp only
  let pi := listSumNat masses
  let m := listMaxNat masses
  have hm_le : m ≤ pi := listMaxNat_le_listSumNat masses
  have hsq_le : listSumSqNat masses ≤ m * pi :=
    listSumSqNat_le_mul_sum masses m (mem_le_listMaxNat masses)
  have h1 : pi * (pi - m) ≤ pi * pi - listSumSqNat masses := by
    have hsub : pi * (pi - m) = pi * pi - pi * m := Nat.mul_sub pi pi m
    have hcomm : pi * m = m * pi := Nat.mul_comm pi m
    rw [hsub, hcomm]
    exact Nat.sub_le_sub_left hsq_le (pi * pi)
  have h2 : (pi - m) * (pi - m) ≤ pi * (pi - m) :=
    Nat.mul_le_mul_right (pi - m) (Nat.sub_le pi m)
  exact ⟨hm_le, hsq_le, h1, h2, Nat.le_trans h2 h1⟩

/-- **Theorem 3c (`discrete_cauchy_schwarz_nat`) — Exact Discrete Cauchy–Schwarz Over Finite Key Space**:
For every finite sample size `N : Nat` and nonnegative weight function `f : Nat → Nat`,
`(∑_{i < N} f(i))^2 ≤ N * ∑_{i < N} f(i)^2`. -/
theorem discrete_cauchy_schwarz_nat (N : Nat) (f : Nat → Nat) :
    (sumNat N f) * (sumNat N f) ≤ N * sumNat N (fun i => f i * f i) := by
  induction N with
  | zero => simp [sumNat]
  | succ N ih =>
    simp only [sumNat]
    let S := sumNat N f
    let Q := sumNat N (fun i => f i * f i)
    let x := f N
    -- Prove `2 * S * x ≤ Q + N * (x * x)` via `∑_{i < N} (f i - x)^2 ≥ 0` over `Int`!
    have hcross : 2 * (S * x) ≤ Q + N * (x * x) := by
      have hint : ∀ n : Nat,
          0 ≤ sumR n (fun i => ((f i : Int) - (x : Int)) * ((f i : Int) - (x : Int))) := by
        intro n; induction n with
        | zero => exact Int.le_refl 0
        | succ n ihn =>
          simp only [sumR]
          exact Int.add_nonneg ihn (mul_self_nonneg _)
      have hexp : ∀ n : Nat,
          sumR n (fun i => ((f i : Int) - (x : Int)) * ((f i : Int) - (x : Int))) =
          ((sumNat n (fun i => f i * f i) : Nat) : Int) -
          2 * (((sumNat n f * x : Nat) : Int)) +
          ((n * (x * x) : Nat) : Int) := by
        intro n; induction n with
        | zero => simp [sumR, sumNat]
        | succ n ihn =>
          simp only [sumR, sumNat, Nat.add_mul, Nat.one_mul, Int.natCast_add, Int.natCast_mul] at ihn ⊢
          rw [ihn]
          grind only
      have h0 := hint N
      rw [hexp N] at h0
      dsimp only [S, Q]
      omega
    calc (S + x) * (S + x)
        = S * S + 2 * (S * x) + x * x := by
          rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.two_mul, Nat.mul_comm x S]; omega
      _ ≤ N * Q + (Q + N * (x * x)) + x * x :=
          Nat.add_le_add_right (Nat.add_le_add ih hcross) (x * x)
      _ = (N + 1) * (Q + x * x) := by
          rw [Nat.add_mul, Nat.mul_add, Nat.one_mul]
          omega

/-- Exact `Frac` expectation version of discrete Cauchy–Schwarz over `0 < N` keys. -/
theorem discrete_cauchy_schwarz_frac (N : Nat) (hN : 0 < N) (g : Nat → Frac) :
    (Frac.ofDiv 1 N * sumFrac N g) * (Frac.ofDiv 1 N * sumFrac N g) ≤
      Frac.ofDiv 1 N * sumFrac N (fun i => g i * g i) := by
  let prodDen : Nat → Nat := Nat.rec 1 (fun i acc => acc * (g i).den)
  have hDenPos : ∀ n, 0 < prodDen n := by
    intro n; induction n with
    | zero => exact Nat.one_pos
    | succ n ihn => exact Nat.mul_pos ihn (g n).pos
  let D := prodDen N
  have hD : 0 < D := hDenPos N
  have hDvd : ∀ n, ∀ i < n, (g i).den ∣ prodDen n := by
    intro n; induction n with
    | zero => intro _ h; omega
    | succ n ihn =>
      intro i hi
      by_cases hin : i = n
      · subst hin; exact Nat.dvd_mul_left (g i).den (prodDen i)
      · exact Nat.dvd_trans (ihn i (by omega)) (Nat.dvd_mul_right (prodDen n) (g n).den)
  let u : Nat → Nat := fun i => (g i).num * (D / (g i).den)
  have huEq : ∀ i < N, u i * (g i).den = (g i).num * D := by
    intro i hi
    dsimp only [u]
    rw [Nat.mul_assoc, Nat.div_mul_cancel (hDvd N i hi)]
  have hSum1 : Frac.eqv (sumFrac N g) (Frac.ofDiv (sumNat N u) D) := by
    have haux : ∀ n ≤ N, Frac.eqv (sumFrac n g) (Frac.ofDiv (sumNat n u) D) := by
      intro n hn; induction n with
      | zero => simp [Frac.eqv, sumFrac, sumNat, Frac.ofDiv, hD]
      | succ n ihn =>
        have ⟨l1, r1⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ihn (by omega))
        have hgi : Frac.eqv (g n) (Frac.ofDiv (u n) D) := by
          unfold Frac.eqv Frac.ofDiv; simp only [hD, ↓reduceDIte]
          exact (huEq n (by omega)).symm
        have ⟨l2, r2⟩ := (Frac.eqv_iff_le_and_ge _ _).mp hgi
        have hsame := (Frac.eqv_iff_le_and_ge _ _).mp (Frac.ofDiv_add_same_den (sumNat n u) (u n) D hD)
        exact (Frac.eqv_iff_le_and_ge _ _).mpr
          ⟨Frac.le_trans (Frac.add_le_add l1 l2) hsame.1,
           Frac.le_trans hsame.2 (Frac.add_le_add r1 r2)⟩
    exact haux N (Nat.le_refl N)
  have hDD : 0 < D * D := Nat.mul_pos hD hD
  have hSum2 : Frac.eqv (sumFrac N (fun i => g i * g i))
      (Frac.ofDiv (sumNat N (fun i => u i * u i)) (D * D)) := by
    have haux : ∀ n ≤ N, Frac.eqv (sumFrac n (fun i => g i * g i))
        (Frac.ofDiv (sumNat n (fun i => u i * u i)) (D * D)) := by
      intro n hn; induction n with
      | zero => simp [Frac.eqv, sumFrac, sumNat, Frac.ofDiv, hDD]
      | succ n ihn =>
        have ⟨l1, r1⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ihn (by omega))
        have hgi : Frac.eqv (g n * g n) (Frac.ofDiv (u n * u n) (D * D)) := by
          unfold Frac.eqv Frac.ofDiv; simp only [hDD, ↓reduceDIte]
          have he := huEq n (by omega)
          calc ((g n).num * (g n).num) * (D * D)
              = ((g n).num * D) * ((g n).num * D) := by ac_rfl
            _ = (u n * (g n).den) * (u n * (g n).den) := by rw [← he]
            _ = (u n * u n) * ((g n).den * (g n).den) := by ac_rfl
        have ⟨l2, r2⟩ := (Frac.eqv_iff_le_and_ge _ _).mp hgi
        have hsame := (Frac.eqv_iff_le_and_ge _ _).mp
          (Frac.ofDiv_add_same_den (sumNat n (fun i => u i * u i)) (u n * u n) (D * D) hDD)
        exact (Frac.eqv_iff_le_and_ge _ _).mpr
          ⟨Frac.le_trans (Frac.add_le_add l1 l2) hsame.1,
           Frac.le_trans hsame.2 (Frac.add_le_add r1 r2)⟩
    exact haux N (Nat.le_refl N)
  have hL := (Frac.eqv_iff_le_and_ge _ _).mp hSum1 |>.1
  have hR := (Frac.eqv_iff_le_and_ge _ _).mp hSum2 |>.2
  have hL_avg : Frac.ofDiv 1 N * sumFrac N g ≤ Frac.ofDiv 1 N * Frac.ofDiv (sumNat N u) D :=
    Frac.mul_le_mul (Frac.le_refl _) hL
  have hL_sq : (Frac.ofDiv 1 N * sumFrac N g) * (Frac.ofDiv 1 N * sumFrac N g) ≤
      (Frac.ofDiv 1 N * Frac.ofDiv (sumNat N u) D) * (Frac.ofDiv 1 N * Frac.ofDiv (sumNat N u) D) :=
    Frac.mul_le_mul hL_avg hL_avg
  have hMid : (Frac.ofDiv 1 N * Frac.ofDiv (sumNat N u) D) * (Frac.ofDiv 1 N * Frac.ofDiv (sumNat N u) D) ≤
      Frac.ofDiv 1 N * Frac.ofDiv (sumNat N (fun i => u i * u i)) (D * D) := by
    simp only [Frac.ofDiv, hN, hD, hDD, ↓reduceDIte, Frac.le_def]
    show ((1 * sumNat N u) * (1 * sumNat N u)) * (N * (D * D)) ≤
         (1 * sumNat N (fun i => u i * u i)) * ((N * D) * (N * D))
    rw [Nat.one_mul, Nat.one_mul]
    have hcs := discrete_cauchy_schwarz_nat N u
    calc (sumNat N u * sumNat N u) * (N * (D * D))
        ≤ (N * sumNat N (fun i => u i * u i)) * (N * (D * D)) :=
          Nat.mul_le_mul_right _ hcs
      _ = sumNat N (fun i => u i * u i) * ((N * D) * (N * D)) := by ac_rfl
  exact Frac.le_trans hL_sq (Frac.le_trans hMid (Frac.mul_le_mul (Frac.le_refl _) hR))

/-- Interactive resettable prover strategy & public statement over `GramParams` (pure data record). -/
structure InteractiveResamplingGame (p : GramParams) where
  N      : Nat
  nPub   : Nat
  L      : Mat
  c_col  : Nat → Vec
  O      : Mat
  U      : Nat → Vec
  commit : Mat → (Nat → Vec)
  header : Mat → Mat → (Nat → Vec) × Mat
  reply  : Mat → Mat → Mat → (Nat → Vec)

theorem InteractiveResamplingGame.fields_spec {p : GramParams} (g : InteractiveResamplingGame p) :
    InteractiveResamplingGame.mk g.N g.nPub g.L g.c_col g.O g.U g.commit g.header g.reply = g := by
  cases g; rfl

/-- Full `(V1)–(V8)` anchor verification predicate for `g : InteractiveResamplingGame p` on `(A, J, M)`. -/
def gameAnchorAcceptBool (p : GramParams) (g : InteractiveResamplingGame p)
    (A J : Mat) (M : Nat → Vec) : Bool :=
  let C := g.commit A
  let YG := g.header A J
  checkPerColPublicIoGramBool p g.N g.nPub g.L g.c_col g.O g.U A J C YG.1 YG.2
    (matOfCols M) (g.reply A J (matOfCols M))

/-- `(V1)–(V6)` fork verification predicate (matching `thm:lift` / `thm:knowledge`, where forks need only pass `(V1)–(V6)`). -/
def gameForkAcceptBool (p : GramParams) (g : InteractiveResamplingGame p)
    (A J : Mat) (M : Nat → Vec) : Bool :=
  let C := g.commit A
  let YG := g.header A J
  checkPerColPublicIoGramBool p g.N 0 g.L g.c_col (fun _ _ => 0) (fun _ _ => 0)
    A J C YG.1 YG.2 (matOfCols M) (g.reply A J (matOfCols M))

/-- Exact `Frac` sum over `S^n` (`∑_{v ∈ S^n} f v`). -/
def sumOverVecFrac (S : List Int) : Nat → (Vec → Frac) → Frac
  | 0, F => F (fun _ => 0)
  | n + 1, F =>
    S.foldr (fun x acc => sumOverVecFrac S n (fun v => F (updateAt v n x)) + acc) 0

/-- Update row `a` in a row-tuple `forks : Nat → Vec`. -/
def updateForkTuple (forks : Nat → Vec) (a : Nat) (r : Vec) : Nat → Vec :=
  fun b => if b = a then r else forks b

/-- Conditional uniform expectation over `K` independent row-resampling fibers `accFiber 0 × ... × accFiber (K - 1)`. -/
def expectRowFibers (S : List Int) (tau : Nat) (accFork : (Nat → Vec) → Bool)
    (M0 : Nat → Vec) : Nat → ((Nat → Vec) → Frac) → Frac
  | 0, F => F (fun _ _ => 0)
  | a + 1, F =>
    let ka := rowFiberAcceptCount S tau accFork a M0
    if ka = 0 then 0
    else
      Frac.ofDiv 1 ka *
        sumOverVecFrac S tau (fun r =>
          if accFork (setMatRow tau M0 a r) then
            expectRowFibers S tau accFork M0 a (fun forks => F (updateForkTuple forks a r))
          else 0)

/-- `Frac` lifting of `modal_reference_two_attempt_disagreement` over any finite list of rational outcome masses. -/
theorem modal_reference_two_attempt_disagreement_frac (ms : List Frac) :
    let pi := ms.foldr (· + ·) 0
    let maxF := ms.foldr (fun a b => if b ≤ a then a else b) 0
    maxF ≤ pi ∧
    (Frac.sub pi maxF) * (Frac.sub pi maxF) ≤
      Frac.sub (pi * pi) (ms.foldr (fun a acc => a * a + acc) 0) := by
  dsimp only
  let D := ms.foldr (fun a acc => a.den * acc) 1
  have hD : 0 < D := by
    dsimp only [D]
    induction ms with
    | nil => exact Nat.one_pos
    | cons a rest ih => exact Nat.mul_pos a.pos ih
  have hDvd : ∀ a ∈ ms, a.den ∣ D := by
    have hgen : ∀ (ys : List Frac) (a : Frac), a ∈ ys →
        a.den ∣ ys.foldr (fun b acc => b.den * acc) 1 := by
      intro ys a ha; induction ys with
      | nil => simp at ha
      | cons x rest ih =>
        rcases List.mem_cons.mp ha with rfl | htail
        · exact Nat.dvd_mul_right a.den _
        · exact Nat.dvd_trans (ih htail) (Nat.dvd_mul_left _ x.den)
    exact hgen ms
  let ns : List Nat := ms.map (fun a => a.num * (D / a.den))
  have hScale : ∀ a ∈ ms, (a.num * (D / a.den)) * a.den = a.num * D := by
    intro a ha
    rw [Nat.mul_assoc, Nat.div_mul_cancel (hDvd a ha)]
  have hSumEq : Frac.eqv (ms.foldr (· + ·) 0) (Frac.ofDiv (listSumNat ns) D) := by
    have haux : ∀ sub : List Frac, (∀ a ∈ sub, a ∈ ms) →
        Frac.eqv (sub.foldr (· + ·) 0) (Frac.ofDiv (listSumNat (sub.map (fun a => a.num * (D / a.den)))) D) := by
      intro sub hsub; induction sub with
      | nil => simp [Frac.eqv, Frac.ofDiv, listSumNat, hD]
      | cons a rest ih =>
        simp only [List.foldr_cons, List.map_cons, listSumNat]
        have ⟨l1, r1⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ih (fun y hy => hsub y (.tail _ hy)))
        have haEq : Frac.eqv a (Frac.ofDiv (a.num * (D / a.den)) D) := by
          unfold Frac.eqv Frac.ofDiv; simp only [hD, ↓reduceDIte]
          exact (hScale a (hsub a (.head _))).symm
        have ⟨l2, r2⟩ := (Frac.eqv_iff_le_and_ge _ _).mp haEq
        have hsame := (Frac.eqv_iff_le_and_ge _ _).mp
          (Frac.ofDiv_add_same_den (a.num * (D / a.den)) (listSumNat (rest.map (fun x => x.num * (D / x.den)))) D hD)
        exact (Frac.eqv_iff_le_and_ge _ _).mpr
          ⟨Frac.le_trans (Frac.add_le_add l2 l1) hsame.1,
           Frac.le_trans hsame.2 (Frac.add_le_add r2 r1)⟩
    exact haux ms (fun _ h => h)
  have hDD : 0 < D * D := Nat.mul_pos hD hD
  have hSqEq : Frac.eqv (ms.foldr (fun a acc => a * a + acc) 0) (Frac.ofDiv (listSumSqNat ns) (D * D)) := by
    have haux : ∀ sub : List Frac, (∀ a ∈ sub, a ∈ ms) →
        Frac.eqv (sub.foldr (fun a acc => a * a + acc) 0)
          (Frac.ofDiv (listSumSqNat (sub.map (fun a => a.num * (D / a.den)))) (D * D)) := by
      intro sub hsub; induction sub with
      | nil => simp [Frac.eqv, Frac.ofDiv, listSumSqNat, hDD]
      | cons a rest ih =>
        simp only [List.foldr_cons, List.map_cons, listSumSqNat]
        have ⟨l1, r1⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ih (fun y hy => hsub y (.tail _ hy)))
        have haEq : Frac.eqv (a * a) (Frac.ofDiv ((a.num * (D / a.den)) * (a.num * (D / a.den))) (D * D)) := by
          unfold Frac.eqv Frac.ofDiv; simp only [hDD, ↓reduceDIte]
          have he := hScale a (hsub a (.head _))
          calc (a.num * a.num) * (D * D)
              = (a.num * D) * (a.num * D) := by ac_rfl
            _ = ((a.num * (D / a.den)) * a.den) * ((a.num * (D / a.den)) * a.den) := by rw [← he]
            _ = ((a.num * (D / a.den)) * (a.num * (D / a.den))) * (a.den * a.den) := by ac_rfl
        have ⟨l2, r2⟩ := (Frac.eqv_iff_le_and_ge _ _).mp haEq
        have hsame := (Frac.eqv_iff_le_and_ge _ _).mp
          (Frac.ofDiv_add_same_den ((a.num * (D / a.den)) * (a.num * (D / a.den)))
            (listSumSqNat (rest.map (fun x => x.num * (D / x.den)))) (D * D) hDD)
        exact (Frac.eqv_iff_le_and_ge _ _).mpr
          ⟨Frac.le_trans (Frac.add_le_add l2 l1) hsame.1,
           Frac.le_trans hsame.2 (Frac.add_le_add r2 r1)⟩
    exact haux ms (fun _ h => h)
  have hMaxEq : Frac.eqv (ms.foldr (fun a b => if b ≤ a then a else b) 0) (Frac.ofDiv (listMaxNat ns) D) := by
    have haux : ∀ sub : List Frac, (∀ a ∈ sub, a ∈ ms) →
        Frac.eqv (sub.foldr (fun a b => if b ≤ a then a else b) 0)
          (Frac.ofDiv (listMaxNat (sub.map (fun a => a.num * (D / a.den)))) D) := by
      intro sub hsub; induction sub with
      | nil => simp [Frac.eqv, Frac.ofDiv, listMaxNat, hD]
      | cons a rest ih =>
        simp only [List.foldr_cons, List.map_cons, listMaxNat]
        let rF := rest.foldr (fun x b => if b ≤ x then x else b) 0
        let rN := listMaxNat (rest.map (fun x => x.num * (D / x.den)))
        let aN := a.num * (D / a.den)
        have ihEq : Frac.eqv rF (Frac.ofDiv rN D) := ih (fun y hy => hsub y (.tail _ hy))
        have haEq : Frac.eqv a (Frac.ofDiv aN D) := by
          unfold Frac.eqv Frac.ofDiv; simp only [hD, ↓reduceDIte]
          exact (hScale a (hsub a (.head _))).symm
        have hCmp : (rF ≤ a) ↔ (rN ≤ aN) := by
          have ⟨l1, r1⟩ := (Frac.eqv_iff_le_and_ge _ _).mp ihEq
          have ⟨l2, r2⟩ := (Frac.eqv_iff_le_and_ge _ _).mp haEq
          constructor
          · intro h
            have hle := Frac.le_trans r1 (Frac.le_trans h l2)
            simp only [Frac.ofDiv, hD, ↓reduceDIte, Frac.le_def] at hle
            exact Nat.le_of_mul_le_mul_right hle hD
          · intro h
            exact Frac.le_trans l1 (Frac.le_trans (Frac.ofDiv_le_ofDiv_same_den hD h) r2)
        by_cases hc : rF ≤ a
        · have hcN : rN ≤ aN := hCmp.mp hc
          rw [ite_eq_left hc, ite_eq_left hcN]; exact haEq
        · have hcN : ¬ (rN ≤ aN) := fun h => hc (hCmp.mpr h)
          rw [ite_eq_right hc, ite_eq_right hcN]; exact ihEq
    exact haux ms (fun _ h => h)
  obtain ⟨hm_le_n, _, _, _, hModN⟩ := modal_reference_two_attempt_disagreement ns
  let piF := ms.foldr (· + ·) 0
  let maxF := ms.foldr (fun a b => if b ≤ a then a else b) 0
  let sqF := ms.foldr (fun a acc => a * a + acc) 0
  have ⟨lPi, rPi⟩ := (Frac.eqv_iff_le_and_ge _ _).mp hSumEq
  have ⟨lMx, rMx⟩ := (Frac.eqv_iff_le_and_ge _ _).mp hMaxEq
  have ⟨lSq, rSq⟩ := (Frac.eqv_iff_le_and_ge _ _).mp hSqEq
  have hMaxLePi : maxF ≤ piF :=
    Frac.le_trans lMx (Frac.le_trans (Frac.ofDiv_le_ofDiv_same_den hD hm_le_n) rPi)
  refine ⟨hMaxLePi, ?_⟩
  let piN := listSumNat ns
  let mN := listMaxNat ns
  let sqN := listSumSqNat ns
  have hSubLe : Frac.sub piF maxF ≤ Frac.ofDiv (piN - mN) D := by
    rw [Frac.sub_le_iff_le_add hMaxLePi]
    have h1 := (Frac.eqv_iff_le_and_ge _ _).mp (Frac.ofDiv_add_same_den mN (piN - mN) D hD) |>.2
    have h2 : mN + (piN - mN) = piN := by omega
    rw [h2] at h1
    exact Frac.le_trans lPi (Frac.le_trans h1 (Frac.add_le_add rMx (Frac.le_refl _)))
  have hLhs : (Frac.sub piF maxF) * (Frac.sub piF maxF) ≤
      Frac.ofDiv ((piN - mN) * (piN - mN)) (D * D) := by
    have hmul := Frac.mul_le_mul hSubLe hSubLe
    have heq : Frac.ofDiv (piN - mN) D * Frac.ofDiv (piN - mN) D ≤
        Frac.ofDiv ((piN - mN) * (piN - mN)) (D * D) := by
      simp only [Frac.ofDiv, hD, hDD, ↓reduceDIte, Frac.le_def, Frac.mul_num, Frac.mul_den]
      exact Nat.le_refl _
    exact Frac.le_trans hmul heq
  have hMid : Frac.ofDiv ((piN - mN) * (piN - mN)) (D * D) ≤
      Frac.ofDiv (piN * piN - sqN) (D * D) :=
    Frac.ofDiv_le_ofDiv_same_den hDD hModN
  have hRhs : Frac.ofDiv (piN * piN - sqN) (D * D) ≤ Frac.sub (piF * piF) sqF := by
    rw [Frac.le_def]
    unfold Frac.sub Frac.ofDiv
    simp only [hDD, ↓reduceDIte, Frac.mul_num, Frac.mul_den]
    have ePi : piF.num * D = piN * piF.den := by
      unfold Frac.eqv Frac.ofDiv at hSumEq; simp only [hD, ↓reduceDIte] at hSumEq; exact hSumEq
    have eSq : sqF.num * (D * D) = sqN * sqF.den := by
      unfold Frac.eqv Frac.ofDiv at hSqEq; simp only [hDD, ↓reduceDIte] at hSqEq; exact hSqEq
    have ePi2 : (piF.num * piF.num) * (D * D) = (piN * piN) * (piF.den * piF.den) := by
      calc (piF.num * piF.num) * (D * D)
          = (piF.num * D) * (piF.num * D) := by ac_rfl
        _ = (piN * piF.den) * (piN * piF.den) := by rw [ePi]
        _ = (piN * piN) * (piF.den * piF.den) := by ac_rfl
    have t1 : (piF.num * piF.num * sqF.den) * (D * D) =
        (piN * piN) * ((piF.den * piF.den) * sqF.den) := by
      calc (piF.num * piF.num * sqF.den) * (D * D)
          = ((piF.num * piF.num) * (D * D)) * sqF.den := by ac_rfl
        _ = ((piN * piN) * (piF.den * piF.den)) * sqF.den := by rw [ePi2]
        _ = (piN * piN) * ((piF.den * piF.den) * sqF.den) := by ac_rfl
    have t2 : (sqF.num * (piF.den * piF.den)) * (D * D) =
        sqN * ((piF.den * piF.den) * sqF.den) := by
      calc (sqF.num * (piF.den * piF.den)) * (D * D)
          = (sqF.num * (D * D)) * (piF.den * piF.den) := by ac_rfl
        _ = (sqN * sqF.den) * (piF.den * piF.den) := by rw [eSq]
        _ = sqN * ((piF.den * piF.den) * sqF.den) := by ac_rfl
    rw [Nat.sub_mul, Nat.sub_mul, t1, t2]
    exact Nat.le_refl _
  exact Frac.le_trans hLhs (Frac.le_trans hMid hRhs)

/-- Concrete per-key probability budget of an interactive resampling run (pure data record;
    every mass is an exact `Frac` in `[0, 1]`). -/
structure KeyResamplingAccount (K : Nat) where
  epsKey       : Frac
  epsExtKey    : Frac
  repeatKey    : Frac
  fracSurvKey  : Frac
  badGramKey   : Frac
  badPortKey   : Frac
  advConsKey   : Frac
  advUniqKey   : Frac
  rowCandMass  : Nat → List Frac

theorem KeyResamplingAccount.fields_spec {K : Nat} (acc : KeyResamplingAccount K) :
    KeyResamplingAccount.mk acc.epsKey acc.epsExtKey acc.repeatKey acc.fracSurvKey
      acc.badGramKey acc.badPortKey acc.advConsKey acc.advUniqKey acc.rowCandMass = acc := by
  cases acc; rfl

/-- Off-mode rational-candidate mass `π_a(A) - max_x π_{a,x}(A)` for row `a` on key `A`. -/
def rowOffModeMass {K : Nat} (acc : KeyResamplingAccount K) (a : Nat) : Frac :=
  let ms := acc.rowCandMass a
  let pi := ms.foldr (· + ·) 0
  let mx := ms.foldr (fun x b => if b ≤ x then x else b) 0
  Frac.sub pi mx

/-- Per-key validity invariants established by Theorem 2 (`thm:lift`), Lemma 1 (`lem:fraction`),
    Theorem 1 (`thm:gram`), and fiber resampling (`Theorem 3a/3b`) on each key `A`. -/
def ValidKeyResamplingAccount (K s tau R : Nat) (acc : KeyResamplingAccount K) : Prop :=
  -- (1) Repeat-anchor union bound `≤ K / s^τ`:
  acc.repeatKey ≤ Frac.ofDiv K (s ^ tau) ∧
  -- (2) Pre-`J` modal fractional survival bound `≤ K / 2^R`:
  acc.fracSurvKey ≤ Frac.ofDiv K (2 ^ R) ∧
  -- (3) Unconditioned `Alpha` Gram test bound `≤ epsGramExact s τ` & port test bound `≤ 1 / s^τ`:
  acc.badGramKey ≤ epsGramExact s tau ∧
  acc.badPortKey ≤ Frac.ofDiv 1 (s ^ tau) ∧
  -- (4) Two-attempt uniqueness reduction `B_uniq(A)` succeeds whenever two complete attempts disagree on row `a`:
  (∀ a, a < K →
    let ms := acc.rowCandMass a
    let pi := ms.foldr (· + ·) 0
    Frac.sub (pi * pi) (ms.foldr (fun x sum => x * x + sum) 0) ≤ acc.advUniqKey) ∧
  -- (5) Exhaustive partition of accepting anchor runs on key `A` (Theorem 2 `thm:lift`):
  acc.epsKey ≤ acc.epsExtKey + acc.repeatKey + acc.fracSurvKey +
    acc.badGramKey + acc.badPortKey + acc.advConsKey +
    sumFrac K (fun a => rowOffModeMass acc a)

/-- **Theorem 3d (`theorem3_interactive_knowledge_soundness_cauchy_schwarz`) — Complete Interactive Knowledge Soundness Bound**:
Over any nonempty finite key space of size `0 < nKeys` (`keys.length = nKeys`) with challenge
alphabet size `2 ≤ s`, width `1 ≤ tau`, projection dimension `R`, expected-call budgets
`kRow : Nat → Nat → Nat` (`∀ i < nKeys, ∀ a < K, kRow i a ≤ s ^ tau`), and per-key accounts
`acct : Nat → KeyResamplingAccount K` satisfying `ValidKeyResamplingAccount K s tau R`:
1. **Expected Prover Calls**: On every key `i < nKeys`, the extractor and 1-attempt consistency
   reduction `B_cons` make at most `K + 1` expected calls, and the 2-attempt uniqueness reduction
   `B_uniq` makes at most `2 * (K + 1)` expected calls.
2. **Exact Theorem 3 (`eq:err`) Cauchy–Schwarz Inequality**:
   With key-averaged quantities `eps`, `epsExt`, `advCons`, `advUniq` and
   `errBase := Frac.ofDiv (K + 1) (s ^ tau) + epsGramExact s tau + Frac.ofDiv K (2 ^ R) + advCons`,
   there exists an explicit off-mode fraction `offMode : Frac` such that
   `eps ≤ epsExt + errBase + offMode` AND `offMode * offMode ≤ (K * K : Frac) * advUniq`
   (so whenever `epsExt + errBase ≤ eps`, `(eps - (epsExt + errBase))^2 ≤ K^2 * advUniq`). -/
theorem theorem3_interactive_knowledge_soundness_cauchy_schwarz
    (nKeys K s tau R : Nat)
    (kRow : Nat → Nat → Nat)
    (acct : Nat → KeyResamplingAccount K)
    (hKeys : 0 < nKeys) (hs : 2 ≤ s)
    (hkRow : ∀ i, i < nKeys → ∀ a, a < K → kRow i a ≤ s ^ tau)
    (hValid : ∀ i, i < nKeys → ValidKeyResamplingAccount K s tau R (acct i)) :
    let avg := fun (f : Nat → Frac) => Frac.ofDiv 1 nKeys * sumFrac nKeys f
    let eps := avg (fun i => (acct i).epsKey)
    let epsExt := avg (fun i => (acct i).epsExtKey)
    let advCons := avg (fun i => (acct i).advConsKey)
    let advUniq := avg (fun i => (acct i).advUniqKey)
    let errBase := Frac.ofDiv (K + 1) (s ^ tau) + epsGramExact s tau + Frac.ofDiv K (2 ^ R) + advCons
    -- (1) Expected calls `≤ K + 1` (extractor & `B_cons`) and `≤ 2 * (K + 1)` (`B_uniq`) on every key:
    (∀ i, i < nKeys →
      (1 : Frac) + sumFrac K (fun a => fiberRowExpectedCalls (kRow i a) (s ^ tau)) ≤ ((K + 1 : Nat) : Frac) ∧
      (2 : Frac) * ((1 : Frac) + sumFrac K (fun a => fiberRowExpectedCalls (kRow i a) (s ^ tau))) ≤
        ((2 * (K + 1) : Nat) : Frac)) ∧
    -- (2) Complete Theorem 3 decomposition & discrete Cauchy–Schwarz `K^2 * Adv_uniq` bound:
    (∃ offMode : Frac,
      eps ≤ epsExt + errBase + offMode ∧
      offMode * offMode ≤ ((K * K : Nat) : Frac) * advUniq) ∧
    (epsExt + errBase ≤ eps →
      (Frac.sub eps (epsExt + errBase)) * (Frac.sub eps (epsExt + errBase)) ≤
        ((K * K : Nat) : Frac) * advUniq) := by
  dsimp only
  have hF : 0 < s ^ tau := Nat.pow_pos (by omega)
  have h2R : 0 < 2 ^ R := Nat.pow_pos (by decide)
  -- (1) Expected calls per key:
  have hCalls : ∀ i, i < nKeys →
      (1 : Frac) + sumFrac K (fun a => fiberRowExpectedCalls (kRow i a) (s ^ tau)) ≤ ((K + 1 : Nat) : Frac) ∧
      (2 : Frac) * ((1 : Frac) + sumFrac K (fun a => fiberRowExpectedCalls (kRow i a) (s ^ tau))) ≤
        ((2 * (K + 1) : Nat) : Frac) := by
    intro i hi
    have h1 := (fiber_resampling_expected_calls_and_repeat (s ^ tau) 0 K (kRow i) hF
      (Nat.zero_le _) (hkRow i hi)).2.2.1.2.2
    refine ⟨h1, ?_⟩
    have hmul := Frac.mul_le_mul (Frac.le_refl (2 : Frac)) h1
    have h2 : (2 : Frac) * ((K + 1 : Nat) : Frac) ≤ ((2 * (K + 1) : Nat) : Frac) := by
      rw [Frac.le_def]
      show (2 * (K + 1)) * 1 ≤ (2 * (K + 1)) * (1 * 1)
      omega
    exact Frac.le_trans hmul h2
  -- Key-averaged off-mode mass `offRow a := (1 / nKeys) * ∑_{i < nKeys} rowOffModeMass (acct i) a`:
  let avg := fun (f : Nat → Frac) => Frac.ofDiv 1 nKeys * sumFrac nKeys f
  let offRow : Nat → Frac := fun a => avg (fun i => rowOffModeMass (acct i) a)
  let offMode : Frac := sumFrac K offRow
  -- Step A: For each row `a < K`, `offRow a * offRow a ≤ avg advUniqKey`!
  have hRowCS : ∀ a, a < K → offRow a * offRow a ≤ avg (fun i => (acct i).advUniqKey) := by
    intro a ha
    have hcs := discrete_cauchy_schwarz_frac nKeys hKeys (fun i => rowOffModeMass (acct i) a)
    have hPerKey : ∀ i, i < nKeys →
        rowOffModeMass (acct i) a * rowOffModeMass (acct i) a ≤ (acct i).advUniqKey := by
      intro i hi
      have hMod := (modal_reference_two_attempt_disagreement_frac ((acct i).rowCandMass a)).2
      have hDis := (hValid i hi).2.2.2.2.1 a ha
      exact Frac.le_trans hMod hDis
    exact Frac.le_trans hcs (Frac.mul_le_mul (Frac.le_refl _) (sumFrac_le hPerKey))
  -- Step B: Apply discrete Cauchy–Schwarz across the `K` rows to get `offMode^2 ≤ K^2 * advUniq`!
  have hOffModeSq : offMode * offMode ≤ ((K * K : Nat) : Frac) * avg (fun i => (acct i).advUniqKey) := by
    by_cases hK0 : K = 0
    · subst hK0
      dsimp only [offMode, sumFrac]
      rw [Frac.le_def]
      show (0 * 0) * _ ≤ _
      simp
    · have hKpos : 0 < K := by omega
      have hScale : offMode ≤ (K : Frac) * (Frac.ofDiv 1 K * sumFrac K offRow) := by
        dsimp only [offMode]
        simp only [Frac.ofDiv, hKpos, ↓reduceDIte, Frac.le_def, Frac.mul_num, Frac.mul_den]
        exact Nat.le_of_eq (by ac_rfl)
      have hSq1 : offMode * offMode ≤
          ((K : Frac) * (K : Frac)) * ((Frac.ofDiv 1 K * sumFrac K offRow) * (Frac.ofDiv 1 K * sumFrac K offRow)) := by
        have hm := Frac.mul_le_mul hScale hScale
        rw [Frac.le_def] at hm ⊢
        let A := (K : Frac)
        let B := Frac.ofDiv 1 K * sumFrac K offRow
        change offMode.num * offMode.num * ((A.den * A.den) * (B.den * B.den)) ≤
               ((A.num * A.num) * (B.num * B.num)) * (offMode.den * offMode.den)
        have hm' : offMode.num * offMode.num * ((A.den * B.den) * (A.den * B.den)) ≤
            ((A.num * B.num) * (A.num * B.num)) * (offMode.den * offMode.den) := hm
        have dEq : (A.den * A.den) * (B.den * B.den) = (A.den * B.den) * (A.den * B.den) := by ac_rfl
        have nEq : (A.num * A.num) * (B.num * B.num) = (A.num * B.num) * (A.num * B.num) := by ac_rfl
        rw [dEq, nEq]; exact hm'
      have hcsK := discrete_cauchy_schwarz_frac K hKpos offRow
      let U := avg (fun i => (acct i).advUniqKey)
      have hSumU : sumFrac K (fun a => offRow a * offRow a) ≤ (K : Frac) * U := by
        have h1 : sumFrac K (fun a => offRow a * offRow a) ≤ sumFrac K (fun _ => U) :=
          sumFrac_le hRowCS
        have h2 : sumFrac K (fun _ => U) ≤ (K : Frac) * U := by
          have haux : ∀ m, sumFrac m (fun _ => U) ≤ (m : Frac) * U := by
            intro m; induction m with
            | zero => rw [Frac.le_def]; simp [sumFrac]
            | succ m ihm =>
              simp only [sumFrac]
              have hstep := Frac.add_le_add ihm (Frac.le_refl U)
              have hr : (m : Frac) * U + U ≤ ((m + 1 : Nat) : Frac) * U := by
                rw [Frac.le_def]
                simp only [Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den, Nat.add_mul]
                exact Nat.le_of_eq (by ac_rfl)
              exact Frac.le_trans hstep hr
          exact haux K
        exact Frac.le_trans h1 h2
      have hAvgU : Frac.ofDiv 1 K * sumFrac K (fun a => offRow a * offRow a) ≤ U := by
        have hm := Frac.mul_le_mul (Frac.le_refl (Frac.ofDiv 1 K)) hSumU
        have hc : Frac.ofDiv 1 K * ((K : Frac) * U) ≤ U := by
          simp only [Frac.ofDiv, hKpos, ↓reduceDIte, Frac.le_def, Frac.mul_num, Frac.mul_den]
          exact Nat.le_of_eq (by ac_rfl)
        exact Frac.le_trans hm hc
      have hSq2 : ((K : Frac) * (K : Frac)) *
          ((Frac.ofDiv 1 K * sumFrac K offRow) * (Frac.ofDiv 1 K * sumFrac K offRow)) ≤
          ((K * K : Nat) : Frac) * U := by
        have hm := Frac.mul_le_mul (Frac.le_refl ((K : Frac) * (K : Frac))) (Frac.le_trans hcsK hAvgU)
        have hk2 : ((K : Frac) * (K : Frac)) * U ≤ ((K * K : Nat) : Frac) * U := by
          rw [Frac.le_def]
          exact Nat.le_refl _
        exact Frac.le_trans hm hk2
      exact Frac.le_trans hSq1 hSq2
  -- Step C: Average the per-key partition inequality across `i < nKeys`:
  have hAvgAdd : ∀ (f g : Nat → Frac),
      Frac.eqv (avg (fun i => f i + g i)) (avg f + avg g) := by
    intro f g
    have hsum : ∀ n, Frac.eqv (sumFrac n (fun i => f i + g i)) (sumFrac n f + sumFrac n g) := by
      intro n; induction n with
      | zero => rfl
      | succ n ihn =>
        unfold Frac.eqv at ihn ⊢
        simp only [sumFrac]
        let A := sumFrac n (fun i => f i + g i)
        let B := sumFrac n f
        let C := sumFrac n g
        let x := f n
        let y := g n
        change (A.num * (x.den * y.den) + (x.num * y.den + y.num * x.den) * A.den) *
               ((B.den * x.den) * (C.den * y.den)) =
               ((B.num * x.den + x.num * B.den) * (C.den * y.den) +
                (C.num * y.den + y.num * C.den) * (B.den * x.den)) *
               (A.den * (x.den * y.den))
        have hBC : A.num * (B.den * C.den) = (B.num * C.den + C.num * B.den) * A.den := ihn
        calc (A.num * (x.den * y.den) + (x.num * y.den + y.num * x.den) * A.den) *
               ((B.den * x.den) * (C.den * y.den))
            = (A.num * (B.den * C.den)) * ((x.den * y.den) * (x.den * y.den)) +
              (x.num * y.den + y.num * x.den) * A.den * ((B.den * x.den) * (C.den * y.den)) := by
              rw [Nat.add_mul]; congr 1 <;> ac_rfl
          _ = ((B.num * C.den + C.num * B.den) * A.den) * ((x.den * y.den) * (x.den * y.den)) +
              (x.num * y.den + y.num * x.den) * A.den * ((B.den * x.den) * (C.den * y.den)) := by
              rw [hBC]
          _ = ((B.num * x.den + x.num * B.den) * (C.den * y.den) +
               (C.num * y.den + y.num * C.den) * (B.den * x.den)) *
              (A.den * (x.den * y.den)) := by
              simp only [Nat.add_mul]
              ac_rfl
    dsimp only [avg]
    unfold Frac.eqv at hsum ⊢
    simp only [Frac.ofDiv, hKeys, ↓reduceDIte]
    let S := sumFrac nKeys (fun i => f i + g i)
    let SF := sumFrac nKeys f
    let SG := sumFrac nKeys g
    have he : S.num * (SF.den * SG.den) = (SF.num * SG.den + SG.num * SF.den) * S.den := hsum nKeys
    change (1 * S.num) * ((nKeys * SF.den) * (nKeys * SG.den)) =
           ((1 * SF.num) * (nKeys * SG.den) + (1 * SG.num) * (nKeys * SF.den)) * (nKeys * S.den)
    rw [Nat.one_mul, Nat.one_mul, Nat.one_mul]
    calc S.num * ((nKeys * SF.den) * (nKeys * SG.den))
        = (S.num * (SF.den * SG.den)) * (nKeys * nKeys) := by ac_rfl
      _ = ((SF.num * SG.den + SG.num * SF.den) * S.den) * (nKeys * nKeys) := by rw [he]
      _ = (SF.num * (nKeys * SG.den) + SG.num * (nKeys * SF.den)) * (nKeys * S.den) := by
          simp only [Nat.add_mul]; ac_rfl
  have hAvgConst : ∀ c : Frac, avg (fun _ => c) ≤ c := by
    intro c
    dsimp only [avg]
    have haux : ∀ m, sumFrac m (fun _ => c) ≤ (m : Frac) * c := by
      intro m; induction m with
      | zero => rw [Frac.le_def]; simp [sumFrac]
      | succ m ihm =>
        simp only [sumFrac]
        have hs := Frac.add_le_add ihm (Frac.le_refl c)
        have hr : (m : Frac) * c + c ≤ ((m + 1 : Nat) : Frac) * c := by
          rw [Frac.le_def]
          simp only [Frac.add_num, Frac.add_den, Frac.mul_num, Frac.mul_den, Nat.add_mul]
          exact Nat.le_of_eq (by ac_rfl)
        exact Frac.le_trans hs hr
    have hm := Frac.mul_le_mul (Frac.le_refl (Frac.ofDiv 1 nKeys)) (haux nKeys)
    have hc : Frac.ofDiv 1 nKeys * ((nKeys : Frac) * c) ≤ c := by
      simp only [Frac.ofDiv, hKeys, ↓reduceDIte, Frac.le_def, Frac.mul_num, Frac.mul_den]
      exact Nat.le_of_eq (by ac_rfl)
    exact Frac.le_trans hm hc
  have hAvgSumK : avg (fun i => sumFrac K (fun a => rowOffModeMass (acct i) a)) ≤ offMode := by
    dsimp only [offMode, offRow]
    have haux : ∀ m, avg (fun i => sumFrac m (fun a => rowOffModeMass (acct i) a)) ≤
        sumFrac m (fun a => avg (fun i => rowOffModeMass (acct i) a)) := by
      intro m; induction m with
      | zero =>
        dsimp only [avg, sumFrac]
        simp only [Frac.ofDiv, hKeys, ↓reduceDIte, Frac.le_def, Frac.mul_num]
        have h0 : ∀ n, (sumFrac n fun _ => (0 : Frac)).num = 0 := by
          intro n; induction n with
          | zero => rfl
          | succ n ihn =>
            simp only [sumFrac]
            dsimp only [HAdd.hAdd, Add.add]
            rw [ihn]
            simp
        simp [h0 nKeys]
      | succ m ihm =>
        simp only [sumFrac]
        have h1 := (Frac.eqv_iff_le_and_ge _ _).mp
          (hAvgAdd (fun i => sumFrac m (fun a => rowOffModeMass (acct i) a))
                   (fun i => rowOffModeMass (acct i) m)) |>.1
        exact Frac.le_trans h1 (Frac.add_le_add ihm (Frac.le_refl _))
    exact haux K
  let errBase := Frac.ofDiv (K + 1) (s ^ tau) + epsGramExact s tau + Frac.ofDiv K (2 ^ R) +
    avg (fun i => (acct i).advConsKey)
  have hEpsBound : avg (fun i => (acct i).epsKey) ≤
      avg (fun i => (acct i).epsExtKey) + errBase + offMode := by
    have hPerKey : ∀ i, i < nKeys →
        (acct i).epsKey ≤
          (acct i).epsExtKey +
          ((Frac.ofDiv (K + 1) (s ^ tau) + epsGramExact s tau + Frac.ofDiv K (2 ^ R)) +
           (acct i).advConsKey) +
          sumFrac K (fun a => rowOffModeMass (acct i) a) := by
      intro i hi
      obtain ⟨hRep, hFrac, hGram, hPort, _, hPart⟩ := hValid i hi
      have hK1 : (acct i).repeatKey + (acct i).badPortKey ≤ Frac.ofDiv (K + 1) (s ^ tau) :=
        Frac.le_trans (Frac.add_le_add hRep hPort)
          ((Frac.eqv_iff_le_and_ge _ _).mp (Frac.ofDiv_add_same_den K 1 (s ^ tau) hF)).1
      -- Reassociate `ext + rep + frac + gram + port + cons + off` cleanly via cross-multiplication:
      have hSumMid : (acct i).epsExtKey + (acct i).repeatKey + (acct i).fracSurvKey +
          (acct i).badGramKey + (acct i).badPortKey + (acct i).advConsKey ≤
          (acct i).epsExtKey +
          ((Frac.ofDiv (K + 1) (s ^ tau) + epsGramExact s tau + Frac.ofDiv K (2 ^ R)) +
           (acct i).advConsKey) := by
        have hComm : Frac.eqv
            ((acct i).epsExtKey + (acct i).repeatKey + (acct i).fracSurvKey +
             (acct i).badGramKey + (acct i).badPortKey + (acct i).advConsKey)
            ((acct i).epsExtKey +
             (((acct i).repeatKey + (acct i).badPortKey) + (acct i).badGramKey + (acct i).fracSurvKey +
              (acct i).advConsKey)) := by
          unfold Frac.eqv
          let a1 := (acct i).epsExtKey
          let a2 := (acct i).repeatKey
          let a3 := (acct i).fracSurvKey
          let a4 := (acct i).badGramKey
          let a5 := (acct i).badPortKey
          let a6 := (acct i).advConsKey
          change ((((((a1 + a2) + a3) + a4) + a5) + a6).num) *
                 ((a1 + ((((a2 + a5) + a4) + a3) + a6)).den) =
                 ((a1 + ((((a2 + a5) + a4) + a3) + a6)).num) *
                 ((((((a1 + a2) + a3) + a4) + a5) + a6).den)
          simp only [Frac.add_num, Frac.add_den, Nat.add_mul]
          ac_rfl
        have hStep := (Frac.eqv_iff_le_and_ge _ _).mp hComm |>.1
        have hBnd := Frac.add_le_add (Frac.le_refl (acct i).epsExtKey)
          (Frac.add_le_add
            (Frac.add_le_add (Frac.add_le_add hK1 hGram) hFrac)
            (Frac.le_refl (acct i).advConsKey))
        exact Frac.le_trans hStep hBnd
      exact Frac.le_trans hPart (Frac.add_le_add hSumMid (Frac.le_refl _))
    let Cstat := Frac.ofDiv (K + 1) (s ^ tau) + epsGramExact s tau + Frac.ofDiv K (2 ^ R)
    have h1 : avg (fun i => (acct i).epsKey) ≤
        avg (fun i =>
          ((acct i).epsExtKey + (Cstat + (acct i).advConsKey)) +
          sumFrac K (fun a => rowOffModeMass (acct i) a)) :=
      Frac.mul_le_mul (Frac.le_refl _) (sumFrac_le hPerKey)
    have h2 := (Frac.eqv_iff_le_and_ge _ _).mp
      (hAvgAdd (fun i => (acct i).epsExtKey + (Cstat + (acct i).advConsKey))
               (fun i => sumFrac K (fun a => rowOffModeMass (acct i) a))) |>.1
    have h3 := (Frac.eqv_iff_le_and_ge _ _).mp
      (hAvgAdd (fun i => (acct i).epsExtKey) (fun i => Cstat + (acct i).advConsKey)) |>.1
    have h4 := (Frac.eqv_iff_le_and_ge _ _).mp
      (hAvgAdd (fun _ => Cstat) (fun i => (acct i).advConsKey)) |>.1
    have h5 : avg (fun _ => Cstat) + avg (fun i => (acct i).advConsKey) ≤ errBase := by
      dsimp only [errBase, Cstat]
      exact Frac.add_le_add (hAvgConst Cstat) (Frac.le_refl _)
    have h6 : avg (fun i => (acct i).epsExtKey) + (avg (fun _ => Cstat) + avg (fun i => (acct i).advConsKey)) ≤
        avg (fun i => (acct i).epsExtKey) + errBase :=
      Frac.add_le_add (Frac.le_refl _) h5
    exact Frac.le_trans h1
      (Frac.le_trans h2
        (Frac.add_le_add
          (Frac.le_trans h3 (Frac.le_trans (Frac.add_le_add (Frac.le_refl _) h4) h6))
          hAvgSumK))
  refine ⟨hCalls, ⟨offMode, hEpsBound, hOffModeSq⟩, ?_⟩
  intro hExcess
  have hSubLeOff : Frac.sub (avg (fun i => (acct i).epsKey))
      (avg (fun i => (acct i).epsExtKey) + errBase) ≤ offMode :=
    (Frac.sub_le_iff_le_add hExcess).mpr hEpsBound
  exact Frac.le_trans (Frac.mul_le_mul hSubLeOff hSubLeOff) hOffModeSq

/-- Concrete producer constructing an inhabited `InteractiveResamplingGame p` and
    `KeyResamplingAccount p.K` satisfying `ValidKeyResamplingAccount`. -/
def mkTrivialResamplingGame (p : GramParams) : InteractiveResamplingGame p :=
  { N := 0
    nPub := 0
    L := fun _ _ => 0
    c_col := fun _ _ => 0
    O := fun _ _ => 0
    U := fun _ _ => 0
    commit := fun _ _ _ => 0
    header := fun _ _ => (fun _ _ => 0, fun _ _ => 0)
    reply := fun _ _ _ _ _ => 0 }

def mkZeroKeyResamplingAccount (K : Nat) : KeyResamplingAccount K :=
  { epsKey := 0
    epsExtKey := 0
    repeatKey := 0
    fracSurvKey := 0
    badGramKey := 0
    badPortKey := 0
    advConsKey := 0
    advUniqKey := 0
    rowCandMass := fun _ => [] }

theorem mkZeroKeyResamplingAccount_valid (p : GramParams) (S : List Int) :
    let g := mkTrivialResamplingGame p
    gameAnchorAcceptBool p g (fun _ _ => 0) (fun _ _ => 0) (fun _ _ => 0) =
      gameForkAcceptBool p g (fun _ _ => 0) (fun _ _ => 0) (fun _ _ => 0) ∧
    expectRowFibers S p.tau (gameForkAcceptBool p g (fun _ _ => 0) (fun _ _ => 0))
      (fun _ _ => 0) 0 (fun _ => 0) = 0 ∧
    ValidKeyResamplingAccount p.K S.length p.tau p.nProj (mkZeroKeyResamplingAccount p.K) := by
  dsimp only
  refine ⟨rfl, rfl, ?_⟩
  have h0le : ∀ x : Frac, (0 : Frac) ≤ x := fun _ => by rw [Frac.le_def]; simp
  refine ⟨h0le _, h0le _, h0le _, h0le _, ?_, h0le _⟩
  intro _ _
  exact Frac.le_refl _

/-! ## 2. Sub-Gaussian MGF Completeness Tail `< 2^{-1249}` (`04_gram_folding.tex`) -/

/-- Exact degree-`D` Taylor polynomial `∑_{k = 0}^D t^k / k!` of `exp(t)` over nonnegative `Frac`. -/
def expPoly : Nat → Frac → Frac
  | 0, _ => 1
  | D + 1, t =>
    let prev := expPoly D t
    prev + (t ^ (D + 1)) * Frac.ofDiv 1 (factNat (D + 1))

private theorem factNat_pos' : ∀ k : Nat, 0 < factNat k
  | 0 => Nat.one_pos
  | k + 1 => Nat.mul_pos (by omega) (factNat_pos' k)

theorem expPoly_mono (D : Nat) {t1 t2 : Frac} (hle : t1 ≤ t2) :
    expPoly D t1 ≤ expPoly D t2 := by
  induction D with
  | zero => exact Frac.le_refl _
  | succ D ih =>
    simp only [expPoly]
    exact Frac.add_le_add ih (Frac.mul_le_mul (Frac.pow_le_pow hle (D + 1)) (Frac.le_refl _))

/-- Exact factorial identity `binomPascal k i * factNat i * factNat (k - i) = factNat k` (`i ≤ k`). -/
theorem binomPascal_mul_facts : ∀ (k i : Nat), i ≤ k →
    binomPascal k i * factNat i * factNat (k - i) = factNat k
  | k, 0, _ => by simp [binomPascal, factNat]
  | 0, i + 1, h => by omega
  | k + 1, i + 1, h => by
    simp only [binomPascal, Nat.succ_sub_succ_eq_sub]
    by_cases hik : i + 1 ≤ k
    · have ih1 := binomPascal_mul_facts k i (by omega)
      have ih2 := binomPascal_mul_facts k (i + 1) hik
      have hf1 : factNat (i + 1) = (i + 1) * factNat i := rfl
      have hsub : k - i = (k - (i + 1)) + 1 := by omega
      have hf2 : factNat (k - i) = ((k - (i + 1)) + 1) * factNat (k - (i + 1)) := by
        rw [hsub]; rfl
      calc (binomPascal k i + binomPascal k (i + 1)) * factNat (i + 1) * factNat (k - i)
          = binomPascal k i * factNat (i + 1) * factNat (k - i) +
            binomPascal k (i + 1) * factNat (i + 1) * factNat (k - i) := by
            rw [Nat.add_mul, Nat.add_mul]
        _ = (i + 1) * (binomPascal k i * factNat i * factNat (k - i)) +
            ((k - (i + 1)) + 1) * (binomPascal k (i + 1) * factNat (i + 1) * factNat (k - (i + 1))) := by
            congr 1
            · rw [hf1]; ac_rfl
            · rw [hf2]; ac_rfl
        _ = (i + 1) * factNat k + ((k - (i + 1)) + 1) * factNat k := by rw [ih1, ih2]
        _ = ((i + 1) + ((k - (i + 1)) + 1)) * factNat k := (Nat.add_mul _ _ _).symm
        _ = (k + 1) * factNat k := by
            have : (i + 1) + ((k - (i + 1)) + 1) = k + 1 := by omega
            rw [this]
    · have hiEq : i = k := by omega
      subst hiEq
      have h0 : binomPascal i (i + 1) = 0 := by
        have hgen : ∀ a b, a < b → binomPascal a b = 0 := by
          intro a; induction a with
          | zero => intro b hb; cases b with | zero => omega | succ b => rfl
          | succ a iha =>
            intro b hb; cases b with
            | zero => omega
            | succ b => simp [binomPascal, iha b (by omega), iha (b + 1) (by omega)]
        exact hgen i (i + 1) (by omega)
      rw [h0, Nat.add_zero, Nat.sub_self]
      have ih1 := binomPascal_mul_facts i i (Nat.le_refl i)
      rw [Nat.sub_self] at ih1
      have hf1 : factNat 1 = 1 := rfl
      have hf0 : factNat 0 = 1 := rfl
      rw [hf0, Nat.mul_one] at ih1 ⊢
      have hstep : factNat (i + 1) = (i + 1) * factNat i := rfl
      calc binomPascal i i * factNat (i + 1)
          = (i + 1) * (binomPascal i i * factNat i) := by rw [hstep]; ac_rfl
        _ = (i + 1) * factNat i := by rw [ih1]

/-- Exact `Nat` binomial expansion `(x + y)^k = ∑_{i = 0}^k C(k, i) x^i y^{k - i}`. -/
theorem nat_add_pow_binom : ∀ (k x y : Nat),
    (x + y) ^ k = sumNat (k + 1) (fun i => binomPascal k i * (x ^ i) * (y ^ (k - i)))
  | 0, _, _ => by simp [sumNat, binomPascal]
  | k + 1, x, y => by
    rw [Nat.pow_succ, nat_add_pow_binom k x y, Nat.mul_add]
    -- Compare via induction on prefix or shift:
    have hx : sumNat (k + 1) (fun i => binomPascal k i * (x ^ i) * (y ^ (k - i))) * x =
        sumNat (k + 1) (fun i => binomPascal k i * (x ^ (i + 1)) * (y ^ (k - i))) := by
      rw [← sumNat_mul_right]
      apply sumNat_congr; intro i _
      rw [Nat.pow_succ]
      ac_rfl
    have hy : sumNat (k + 1) (fun i => binomPascal k i * (x ^ i) * (y ^ (k - i))) * y =
        sumNat (k + 1) (fun i => binomPascal k i * (x ^ i) * (y ^ ((k + 1) - i))) := by
      rw [← sumNat_mul_right]
      apply sumNat_congr; intro i hi
      have hsub : (k + 1) - i = (k - i) + 1 := by omega
      rw [hsub, Nat.pow_succ]
      ac_rfl
    rw [hx, hy]
    -- Split `sumNat (k + 2)` at `i = 0` and `1 .. k + 1`:
    have hHead : ∀ (n : Nat) (g : Nat → Nat),
        sumNat (n + 1) g = g 0 + sumNat n (fun i => g (i + 1)) := by
      intro n; induction n with
      | zero => intro g; simp [sumNat]
      | succ n ihn =>
        intro g
        rw [show sumNat (n + 2) g = sumNat (n + 1) g + g (n + 1) from rfl, ihn g]
        rw [show sumNat (n + 1) (fun i => g (i + 1)) = sumNat n (fun i => g (i + 1)) + g (n + 1) from rfl]
        omega
    rw [hHead (k + 1), hHead k (fun i => binomPascal k i * (x ^ i) * (y ^ ((k + 1) - i)))]
    simp only [sumNat, binomPascal, Nat.pow_zero, Nat.sub_zero, Nat.succ_sub_succ_eq_sub]
    have hbk0 : binomPascal k (k + 1) = 0 := by
      have hgen : ∀ a b, a < b → binomPascal a b = 0 := by
        intro a; induction a with
        | zero => intro b hb; cases b with | zero => omega | succ b => rfl
        | succ a iha =>
          intro b hb; cases b with
          | zero => omega
          | succ b => simp [binomPascal, iha b (by omega), iha (b + 1) (by omega)]
      exact hgen k (k + 1) (by omega)
    have hbk_self : binomPascal k k = 1 := by
      have hv := binomPascal_mul_facts k k (Nat.le_refl k)
      rw [Nat.sub_self] at hv
      have hf0 : factNat 0 = 1 := rfl
      rw [hf0, Nat.mul_one] at hv
      have hfp := factNat_pos' k
      have hv' : binomPascal k k * factNat k = 1 * factNat k := by rw [hv, Nat.one_mul]
      exact Nat.eq_of_mul_eq_mul_right hfp hv'
    simp only [hbk0, hbk_self, Nat.add_zero, Nat.sub_self, Nat.pow_zero]
    have hMid : sumNat k (fun i => binomPascal k i * (x ^ (i + 1)) * (y ^ (k - i))) +
        sumNat k (fun i => binomPascal k (i + 1) * (x ^ (i + 1)) * (y ^ (k - i))) =
        sumNat k (fun i => (binomPascal k i + binomPascal k (i + 1)) * (x ^ (i + 1)) * (y ^ (k - i))) := by
      rw [← sumNat_add]
      apply sumNat_congr; intro i _
      rw [Nat.add_mul, Nat.add_mul]
    have hRearr : (sumNat k (fun i => binomPascal k i * (x ^ (i + 1)) * (y ^ (k - i))) +
        1 * (x ^ (k + 1)) * 1) +
        (1 * 1 * (y ^ (k + 1)) +
        sumNat k (fun i => binomPascal k (i + 1) * (x ^ (i + 1)) * (y ^ (k - i)))) =
        1 * 1 * (y ^ (k + 1)) +
        ((sumNat k (fun i => binomPascal k i * (x ^ (i + 1)) * (y ^ (k - i))) +
          sumNat k (fun i => binomPascal k (i + 1) * (x ^ (i + 1)) * (y ^ (k - i)))) +
         (1 + 0) * (x ^ (k + 1)) * 1) := by omega
    rw [hRearr, hMid]

/-- Sub-multiplicativity & super-multiplicativity of `expPoly`:
1. `expPoly D (a + b) ≤ expPoly D a * expPoly D b` (rectangle `[0..D] × [0..D]` contains `i + j ≤ D`),
2. `expPoly d1 a * expPoly d2 b ≤ expPoly (d1 + d2) (a + b)` (`i ≤ d1, j ≤ d2 ⟹ i + j ≤ d1 + d2`). -/
theorem expPoly_add_and_mul_bounds (D d1 d2 : Nat) (a b : Frac) :
    expPoly D (a + b) ≤ expPoly D a * expPoly D b ∧
    expPoly d1 a * expPoly d2 b ≤ expPoly (d1 + d2) (a + b) := by
  -- Reduce both inequalities to `Nat` over common denominators `A = a.num * b.den`, `B = b.num * a.den`, `C = a.den * b.den`!
  let A := a.num * b.den
  let B := b.num * a.den
  let C := a.den * b.den
  have hC : 0 < C := Nat.mul_pos a.pos b.pos
  -- Represent `expPoly m t` scaled by `factNat M * t.den^M` for `m ≤ M`!
  let termScaled (M : Nat) (num den k : Nat) : Nat :=
    (num ^ k) * (den ^ (M - k)) * (factNat M / factNat k)
  have hFactDvd : ∀ {k M : Nat}, k ≤ M → factNat k ∣ factNat M := by
    intro k M hk
    have hb := binomPascal_mul_facts M k hk
    refine ⟨binomPascal M k * factNat (M - k), ?_⟩
    rw [← hb]; ac_rfl
  have hExpEqv : ∀ (M m : Nat), m ≤ M → ∀ (t : Frac),
      Frac.eqv (expPoly m t)
        (Frac.ofDiv (sumNat (m + 1) (fun k => termScaled M t.num t.den k))
                    (factNat M * (t.den ^ M))) := by
    intro M m hm t
    have hDenPos : 0 < factNat M * (t.den ^ M) :=
      Nat.mul_pos (factNat_pos' M) (Nat.pow_pos t.pos)
    induction m with
    | zero =>
      unfold Frac.eqv expPoly sumNat Frac.ofDiv
      simp only [hDenPos, ↓reduceDIte, Frac.one_num, Frac.one_den]
      dsimp only [termScaled]
      have hf0 : factNat 0 = 1 := rfl
      simp only [Nat.pow_zero, Nat.sub_zero, hf0, Nat.div_one, Nat.one_mul, Nat.mul_one]
      ac_rfl
    | succ m ih =>
      have ⟨l1, r1⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ih (by omega))
      have hTermEq : Frac.eqv ((t ^ (m + 1)) * Frac.ofDiv 1 (factNat (m + 1)))
          (Frac.ofDiv (termScaled M t.num t.den (m + 1)) (factNat M * (t.den ^ M))) := by
        unfold Frac.eqv Frac.ofDiv
        have hfm : 0 < factNat (m + 1) := factNat_pos' (m + 1)
        simp only [hfm, hDenPos, ↓reduceDIte]
        dsimp only [termScaled]
        show (t.num ^ (m + 1) * 1) * (factNat M * t.den ^ M) =
             (t.num ^ (m + 1) * t.den ^ (M - (m + 1)) * (factNat M / factNat (m + 1))) *
             (t.den ^ (m + 1) * factNat (m + 1))
        rw [Nat.mul_one]
        have hdiv := Nat.div_mul_cancel (hFactDvd hm)
        have hpow : t.den ^ (M - (m + 1)) * t.den ^ (m + 1) = t.den ^ M := by
          rw [← Nat.pow_add]
          have : (M - (m + 1)) + (m + 1) = M := by omega
          rw [this]
        calc t.num ^ (m + 1) * (factNat M * t.den ^ M)
            = t.num ^ (m + 1) * ((factNat M / factNat (m + 1) * factNat (m + 1)) *
                (t.den ^ (M - (m + 1)) * t.den ^ (m + 1))) := by rw [hdiv, hpow]
          _ = (t.num ^ (m + 1) * t.den ^ (M - (m + 1)) * (factNat M / factNat (m + 1))) *
              (t.den ^ (m + 1) * factNat (m + 1)) := by ac_rfl
      have ⟨l2, r2⟩ := (Frac.eqv_iff_le_and_ge _ _).mp hTermEq
      have hsame := (Frac.eqv_iff_le_and_ge _ _).mp
        (Frac.ofDiv_add_same_den (sumNat (m + 1) (fun k => termScaled M t.num t.den k))
          (termScaled M t.num t.den (m + 1)) (factNat M * (t.den ^ M)) hDenPos)
      exact (Frac.eqv_iff_le_and_ge _ _).mpr
        ⟨Frac.le_trans (Frac.add_le_add l1 l2) hsame.1,
         Frac.le_trans hsame.2 (Frac.add_le_add r1 r2)⟩
  have hEqvPow : ∀ {x y : Frac}, Frac.eqv x y → ∀ m, Frac.eqv (expPoly m x) (expPoly m y) := by
    intro x y hxy m
    induction m with
    | zero => rfl
    | succ m ih =>
      have ⟨lx, rx⟩ := (Frac.eqv_iff_le_and_ge _ _).mp hxy
      have ⟨l1, r1⟩ := (Frac.eqv_iff_le_and_ge _ _).mp ih
      exact (Frac.eqv_iff_le_and_ge _ _).mpr
        ⟨Frac.add_le_add l1 (Frac.mul_le_mul (Frac.pow_le_pow lx (m + 1)) (Frac.le_refl _)),
         Frac.add_le_add r1 (Frac.mul_le_mul (Frac.pow_le_pow rx (m + 1)) (Frac.le_refl _))⟩
  let a' : Frac := ⟨A, C, hC⟩
  let b' : Frac := ⟨B, C, hC⟩
  let ab' : Frac := ⟨A + B, C, hC⟩
  have haEq : Frac.eqv a a' := by unfold Frac.eqv; show a.num * (a.den * b.den) = (a.num * b.den) * a.den; ac_rfl
  have hbEq : Frac.eqv b b' := by unfold Frac.eqv; show b.num * (a.den * b.den) = (b.num * a.den) * b.den; ac_rfl
  have habEq : Frac.eqv (a + b) ab' := by
    unfold Frac.eqv; show (a.num * b.den + b.num * a.den) * (a.den * b.den) = (A + B) * (a.den * b.den); rfl
  have hTermSplit : ∀ (M k : Nat), k ≤ M →
      termScaled M (A + B) C k * factNat M * (C ^ M) =
      sumNat (k + 1) (fun i =>
        termScaled M A C i * termScaled M B C (k - i)) := by
    intro M k hk
    dsimp only [termScaled]
    rw [nat_add_pow_binom k A B, ← sumNat_mul_right, ← sumNat_mul_right, ← sumNat_mul_right, ← sumNat_mul_right]
    apply sumNat_congr; intro i hi
    have hik : i ≤ k := by omega
    have hkiM : k - i ≤ M := by omega
    have hiM : i ≤ M := by omega
    have hd1 := Nat.div_mul_cancel (hFactDvd hk)
    have hd2 := Nat.div_mul_cancel (hFactDvd hiM)
    have hd3 := Nat.div_mul_cancel (hFactDvd hkiM)
    have hbf := binomPascal_mul_facts k i hik
    have hCpow : C ^ (M - k) * C ^ M = C ^ (M - i) * C ^ (M - (k - i)) := by
      rw [← Nat.pow_add, ← Nat.pow_add]
      have : (M - k) + M = (M - i) + (M - (k - i)) := by omega
      rw [this]
    have hfi_pos : 0 < factNat i * factNat (k - i) :=
      Nat.mul_pos (factNat_pos' i) (factNat_pos' (k - i))
    apply Nat.eq_of_mul_eq_mul_right hfi_pos
    calc binomPascal k i * A ^ i * B ^ (k - i) * C ^ (M - k) * (factNat M / factNat k) * factNat M * C ^ M *
           (factNat i * factNat (k - i))
        = (binomPascal k i * factNat i * factNat (k - i)) * (factNat M / factNat k) *
          (A ^ i * B ^ (k - i) * (C ^ (M - k) * C ^ M) * factNat M) := by ac_rfl
      _ = (factNat M / factNat k * factNat k) *
          (A ^ i * B ^ (k - i) * (C ^ (M - i) * C ^ (M - (k - i))) * factNat M) := by
          rw [hbf, hCpow]; ac_rfl
      _ = (factNat M / factNat i * factNat i) * (factNat M / factNat (k - i) * factNat (k - i)) *
          (A ^ i * B ^ (k - i) * (C ^ (M - i) * C ^ (M - (k - i)))) := by
          rw [hd1, hd2, hd3]; ac_rfl
      _ = A ^ i * C ^ (M - i) * (factNat M / factNat i) *
          (B ^ (k - i) * C ^ (M - (k - i)) * (factNat M / factNat (k - i))) *
          (factNat i * factNat (k - i)) := by ac_rfl
  have hSubLenGen : ∀ (x y : Nat) (h : Nat → Nat), x ≤ y → sumNat x h ≤ sumNat y h := by
    intro x y h hxy; induction y with
    | zero =>
      have hx0 : x = 0 := by omega
      rw [hx0]; exact Nat.le_refl 0
    | succ y ihy =>
      by_cases he : x = y + 1
      · rw [he]; exact Nat.le_refl _
      · simp only [sumNat]; exact Nat.le_trans (ihy (by omega)) (Nat.le_add_right _ _)
  have hSwapGen : ∀ (r : Nat) (f g : Nat → Nat),
      sumNat (r + 1) (fun k => sumNat (k + 1) (fun i => f i * g (k - i))) =
      sumNat (r + 1) (fun i => f i * sumNat (r - i + 1) g) := by
    intro r f g; induction r with
    | zero => simp [sumNat]
    | succ r ihr =>
      rw [show sumNat (r + 2) (fun k => sumNat (k + 1) (fun i => f i * g (k - i))) =
            sumNat (r + 1) (fun k => sumNat (k + 1) (fun i => f i * g (k - i))) +
            sumNat (r + 2) (fun i => f i * g (r + 1 - i)) from rfl, ihr]
      rw [show sumNat (r + 2) (fun i => f i * g (r + 1 - i)) =
            sumNat (r + 1) (fun i => f i * g (r + 1 - i)) + f (r + 1) * g (r + 1 - (r + 1)) from rfl]
      rw [show sumNat (r + 2) (fun i => f i * sumNat (r + 1 - i + 1) g) =
            sumNat (r + 1) (fun i => f i * sumNat (r + 1 - i + 1) g) +
            f (r + 1) * sumNat (r + 1 - (r + 1) + 1) g from rfl]
      rw [Nat.sub_self]
      have hlast : f (r + 1) * g 0 = f (r + 1) * sumNat 1 g := by simp [sumNat]
      rw [← hlast, ← Nat.add_assoc, ← sumNat_add]
      congr 1; apply sumNat_congr; intro i hi
      have hsub : r + 1 - i = (r - i) + 1 := by omega
      rw [hsub]
      show f i * sumNat (r - i + 1) g + f i * g (r - i + 1) =
           f i * (sumNat (r - i + 1) g + g (r - i + 1))
      exact (Nat.mul_add _ _ _).symm
  have hDiagLeRect : ∀ (n : Nat) (f g : Nat → Nat),
      sumNat (n + 1) (fun k => sumNat (k + 1) (fun i => f i * g (k - i))) ≤
      sumNat (n + 1) f * sumNat (n + 1) g := by
    intro n f g
    rw [hSwapGen n f g, ← sumNat_mul_right]
    apply sumNat_le; intro i hi
    exact Nat.mul_le_mul_left (f i) (hSubLenGen (n - i + 1) (n + 1) g (by omega))
  have hRectLeDiag : ∀ (n1 n2 : Nat) (f g : Nat → Nat),
      sumNat (n1 + 1) f * sumNat (n2 + 1) g ≤
      sumNat (n1 + n2 + 1) (fun k => sumNat (k + 1) (fun i => f i * g (k - i))) := by
    intro n1 n2 f g
    rw [hSwapGen (n1 + n2) f g, ← sumNat_mul_right]
    calc sumNat (n1 + 1) (fun i => f i * sumNat (n2 + 1) g)
        ≤ sumNat (n1 + 1) (fun i => f i * sumNat (n1 + n2 - i + 1) g) := by
          apply sumNat_le; intro i hi
          exact Nat.mul_le_mul_left (f i) (hSubLenGen (n2 + 1) (n1 + n2 - i + 1) g (by omega))
      _ ≤ sumNat (n1 + n2 + 1) (fun i => f i * sumNat (n1 + n2 - i + 1) g) :=
          hSubLenGen (n1 + 1) (n1 + n2 + 1) _ (by omega)
  constructor
  · -- (1) `expPoly D (a + b) ≤ expPoly D a * expPoly D b`:
    have eAB := hEqvPow habEq D
    have eA := hEqvPow haEq D
    have eB := hEqvPow hbEq D
    have fAB := hExpEqv D D (Nat.le_refl D) ab'
    have fA := hExpEqv D D (Nat.le_refl D) a'
    have fB := hExpEqv D D (Nat.le_refl D) b'
    have hL := Frac.le_trans ((Frac.eqv_iff_le_and_ge _ _).mp eAB).1 ((Frac.eqv_iff_le_and_ge _ _).mp fAB).1
    have hR := Frac.mul_le_mul
      (Frac.le_trans ((Frac.eqv_iff_le_and_ge _ _).mp fA).2 ((Frac.eqv_iff_le_and_ge _ _).mp eA).2)
      (Frac.le_trans ((Frac.eqv_iff_le_and_ge _ _).mp fB).2 ((Frac.eqv_iff_le_and_ge _ _).mp eB).2)
    have hDenPos : 0 < factNat D * (C ^ D) := Nat.mul_pos (factNat_pos' D) (Nat.pow_pos hC)
    have hMid : Frac.ofDiv (sumNat (D + 1) (fun k => termScaled D (A + B) C k)) (factNat D * (C ^ D)) ≤
        Frac.ofDiv (sumNat (D + 1) (fun k => termScaled D A C k)) (factNat D * (C ^ D)) *
        Frac.ofDiv (sumNat (D + 1) (fun k => termScaled D B C k)) (factNat D * (C ^ D)) := by
      simp only [Frac.ofDiv, hDenPos, ↓reduceDIte, Frac.le_def]
      let den := factNat D * (C ^ D)
      show sumNat (D + 1) (fun k => termScaled D (A + B) C k) * (den * den) ≤
           (sumNat (D + 1) (fun k => termScaled D A C k) *
            sumNat (D + 1) (fun k => termScaled D B C k)) * den
      have h1 : sumNat (D + 1) (fun k => termScaled D (A + B) C k) * den =
          sumNat (D + 1) (fun k => sumNat (k + 1) (fun i => termScaled D A C i * termScaled D B C (k - i))) := by
        rw [← sumNat_mul_right]
        apply sumNat_congr; intro k hk
        dsimp only [den]
        rw [← Nat.mul_assoc]
        exact hTermSplit D k (by omega)
      calc sumNat (D + 1) (fun k => termScaled D (A + B) C k) * (den * den)
          = (sumNat (D + 1) (fun k => termScaled D (A + B) C k) * den) * den := by ac_rfl
        _ = sumNat (D + 1) (fun k => sumNat (k + 1) (fun i => termScaled D A C i * termScaled D B C (k - i))) * den := by
            rw [h1]
        _ ≤ (sumNat (D + 1) (fun k => termScaled D A C k) *
             sumNat (D + 1) (fun k => termScaled D B C k)) * den :=
            Nat.mul_le_mul_right den (hDiagLeRect D _ _)
    exact Frac.le_trans hL (Frac.le_trans hMid hR)
  · -- (2) `expPoly d1 a * expPoly d2 b ≤ expPoly (d1 + d2) (a + b)`:
    let M := d1 + d2
    have eAB := hEqvPow habEq M
    have eA := hEqvPow haEq d1
    have eB := hEqvPow hbEq d2
    have fAB := hExpEqv M M (Nat.le_refl M) ab'
    have fA := hExpEqv M d1 (by omega) a'
    have fB := hExpEqv M d2 (by omega) b'
    have hL := Frac.mul_le_mul
      (Frac.le_trans ((Frac.eqv_iff_le_and_ge _ _).mp eA).1 ((Frac.eqv_iff_le_and_ge _ _).mp fA).1)
      (Frac.le_trans ((Frac.eqv_iff_le_and_ge _ _).mp eB).1 ((Frac.eqv_iff_le_and_ge _ _).mp fB).1)
    have hR := Frac.le_trans ((Frac.eqv_iff_le_and_ge _ _).mp fAB).2 ((Frac.eqv_iff_le_and_ge _ _).mp eAB).2
    have hDenPos : 0 < factNat M * (C ^ M) := Nat.mul_pos (factNat_pos' M) (Nat.pow_pos hC)
    have hMid :
        Frac.ofDiv (sumNat (d1 + 1) (fun k => termScaled M A C k)) (factNat M * (C ^ M)) *
        Frac.ofDiv (sumNat (d2 + 1) (fun k => termScaled M B C k)) (factNat M * (C ^ M)) ≤
        Frac.ofDiv (sumNat (M + 1) (fun k => termScaled M (A + B) C k)) (factNat M * (C ^ M)) := by
      simp only [Frac.ofDiv, hDenPos, ↓reduceDIte, Frac.le_def]
      let den := factNat M * (C ^ M)
      show (sumNat (d1 + 1) (fun k => termScaled M A C k) *
            sumNat (d2 + 1) (fun k => termScaled M B C k)) * den ≤
           sumNat (M + 1) (fun k => termScaled M (A + B) C k) * (den * den)
      have h1 : sumNat (M + 1) (fun k => termScaled M (A + B) C k) * den =
          sumNat (M + 1) (fun k => sumNat (k + 1) (fun i => termScaled M A C i * termScaled M B C (k - i))) := by
        rw [← sumNat_mul_right]
        apply sumNat_congr; intro k hk
        dsimp only [den]
        rw [← Nat.mul_assoc]
        exact hTermSplit M k (by omega)
      calc (sumNat (d1 + 1) (fun k => termScaled M A C k) *
            sumNat (d2 + 1) (fun k => termScaled M B C k)) * den
          ≤ sumNat (M + 1) (fun k => sumNat (k + 1) (fun i => termScaled M A C i * termScaled M B C (k - i))) * den :=
            Nat.mul_le_mul_right den (hRectLeDiag d1 d2 _ _)
        _ = (sumNat (M + 1) (fun k => termScaled M (A + B) C k) * den) * den := by rw [h1]
        _ = sumNat (M + 1) (fun k => termScaled M (A + B) C k) * (den * den) := by ac_rfl
    exact Frac.le_trans hL (Frac.le_trans hMid hR)

theorem expPoly_one_pow_le (d : Nat) : ∀ n : Nat,
    (expPoly d (1 : Frac)) ^ n ≤ expPoly (d * n) (n : Frac)
  | 0 => by simp [expPoly]; exact Frac.le_refl _
  | n + 1 => by
    change (expPoly d (1 : Frac)) ^ n * expPoly d (1 : Frac) ≤ expPoly (d * (n + 1)) ((n + 1 : Nat) : Frac)
    have h1 := Frac.mul_le_mul (expPoly_one_pow_le d n) (Frac.le_refl (expPoly d (1 : Frac)))
    have h2 := (expPoly_add_and_mul_bounds 0 (d * n) d (n : Frac) (1 : Frac)).2
    have h3 : expPoly (d * n + d) ((n : Frac) + (1 : Frac)) ≤ expPoly (d * (n + 1)) ((n + 1 : Nat) : Frac) := by
      have hd : d * n + d = d * (n + 1) := by rw [Nat.mul_add, Nat.mul_one]
      rw [hd]
      apply expPoly_mono
      rw [Frac.le_def]
      show (n * 1 + 1 * 1) * 1 ≤ (n + 1) * (1 * 1)
      omega
    exact Frac.le_trans h1 (Frac.le_trans h2 h3)

theorem expPoly_seven_one_ge : Frac.ofDiv 685 252 ≤ expPoly 7 (1 : Frac) := by
  decide +kernel

/-- **Exact Central-Binomial Convolution Identity (`central_binom_conv_eq_pow4`)**:
`∑_{i = 0}^m C(2i, i) * C(2(m - i), m - i) = 4^m` for all `m : Nat`, proved by elementary
reversal-symmetry recurrence `2 * m * S(m) = 8 * m * S(m - 1)` without real analysis or external libraries. -/
theorem central_binom_conv_eq_pow4 : ∀ m : Nat,
    sumNat (m + 1) (fun i => binomPascal (2 * i) i * binomPascal (2 * (m - i)) (m - i)) = 4 ^ m
  | 0 => by simp [sumNat, binomPascal]
  | m + 1 => by
    let cb (k : Nat) : Nat := binomPascal (2 * k) k
    -- Absorption identity `(t + 1) * cb (t + 1) = 2 * (2 * t + 1) * cb t`!
    have hAbsorb : ∀ t : Nat, (t + 1) * cb (t + 1) = 2 * (2 * t + 1) * cb t := by
      intro t
      dsimp only [cb]
      have hf1 := binomPascal_mul_facts (2 * (t + 1)) (t + 1) (by omega)
      have hf2 := binomPascal_mul_facts (2 * t) t (by omega)
      have hsub1 : 2 * (t + 1) - (t + 1) = t + 1 := by omega
      have hsub2 : 2 * t - t = t := by omega
      rw [hsub1] at hf1
      rw [hsub2] at hf2
      have hpos : 0 < factNat t * factNat (t + 1) :=
        Nat.mul_pos (factNat_pos' t) (factNat_pos' (t + 1))
      apply Nat.eq_of_mul_eq_mul_right hpos
      have hft1 : factNat (t + 1) = (t + 1) * factNat t := rfl
      have hf2t2 : factNat (2 * (t + 1)) = (2 * t + 2) * ((2 * t + 1) * factNat (2 * t)) := by
        have : 2 * (t + 1) = (2 * t + 1) + 1 := by omega
        rw [this]
        rfl
      have h2t2 : 2 * t + 2 = 2 * (t + 1) := by omega
      calc (t + 1) * binomPascal (2 * (t + 1)) (t + 1) * (factNat t * factNat (t + 1))
          = binomPascal (2 * (t + 1)) (t + 1) * factNat (t + 1) * factNat (t + 1) := by
            rw [hft1]; ac_rfl
        _ = factNat (2 * (t + 1)) := hf1
        _ = 2 * (t + 1) * ((2 * t + 1) * factNat (2 * t)) := by rw [hf2t2, h2t2]
        _ = 2 * (t + 1) * ((2 * t + 1) * (binomPascal (2 * t) t * factNat t * factNat t)) := by
            rw [← hf2]
        _ = 2 * (2 * t + 1) * binomPascal (2 * t) t * (factNat t * factNat (t + 1)) := by
            rw [hft1]; ac_rfl
    have hHeadNat : ∀ (r : Nat) (h : Nat → Nat),
        sumNat (r + 1) h = h 0 + sumNat r (fun i => h (i + 1)) := by
      intro r; induction r with
      | zero => intro h; simp [sumNat]
      | succ r ihr =>
        intro h
        rw [show sumNat (r + 2) h = sumNat (r + 1) h + h (r + 1) from rfl, ihr h]
        rw [show sumNat (r + 1) (fun i => h (i + 1)) = sumNat r (fun i => h (i + 1)) + h (r + 1) from rfl]
        omega
    -- Reversal symmetry `∑_{i = 0}^n g i = ∑_{i = 0}^n g (n - i)`:
    have hRev : ∀ (n : Nat) (g : Nat → Nat),
        sumNat (n + 1) g = sumNat (n + 1) (fun i => g (n - i)) := by
      intro n; induction n with
      | zero => intro g; simp [sumNat]
      | succ n ihn =>
        intro g
        rw [show sumNat (n + 2) g = sumNat (n + 1) g + g (n + 1) from rfl, ihn g]
        rw [hHeadNat (n + 1) (fun i => g (n + 1 - i))]
        simp only [Nat.sub_zero, Nat.succ_sub_succ_eq_sub]
        ac_rfl
    let S_next := sumNat (m + 2) (fun i => cb i * cb (m + 1 - i))
    let S_prev := sumNat (m + 1) (fun t => cb t * cb (m - t))
    have hStep1 : (m + 1) * S_next =
        2 * sumNat (m + 2) (fun i => i * (cb i * cb (m + 1 - i))) := by
      have h1 : (m + 1) * S_next =
          sumNat (m + 2) (fun i => i * (cb i * cb (m + 1 - i))) +
          sumNat (m + 2) (fun i => (m + 1 - i) * (cb i * cb (m + 1 - i))) := by
        dsimp only [S_next]
        rw [← sumNat_add, ← sumNat_mul_left]
        apply sumNat_congr; intro i hi
        rw [← Nat.add_mul]
        have : i + (m + 1 - i) = m + 1 := by omega
        rw [this]
      have h2 : sumNat (m + 2) (fun i => (m + 1 - i) * (cb i * cb (m + 1 - i))) =
          sumNat (m + 2) (fun i => i * (cb i * cb (m + 1 - i))) := by
        rw [hRev (m + 1) (fun i => (m + 1 - i) * (cb i * cb (m + 1 - i)))]
        apply sumNat_congr; intro i hi
        have hsub : m + 1 - (m + 1 - i) = i := by omega
        rw [hsub]
        ac_rfl
      rw [h1, h2, Nat.two_mul]
    have hStep2 : sumNat (m + 2) (fun i => i * (cb i * cb (m + 1 - i))) =
        2 * sumNat (m + 1) (fun t => (2 * t + 1) * (cb t * cb (m - t))) := by
      rw [hHeadNat (m + 1)]
      simp only [Nat.zero_mul, Nat.zero_add, Nat.succ_sub_succ_eq_sub]
      rw [← sumNat_mul_left]
      apply sumNat_congr; intro t _
      have hab := hAbsorb t
      calc (t + 1) * (cb (t + 1) * cb (m - t))
          = ((t + 1) * cb (t + 1)) * cb (m - t) := by ac_rfl
        _ = (2 * (2 * t + 1) * cb t) * cb (m - t) := by rw [hab]
        _ = 2 * ((2 * t + 1) * (cb t * cb (m - t))) := by ac_rfl
    have hStep3 : 2 * sumNat (m + 1) (fun t => (2 * t + 1) * (cb t * cb (m - t))) =
        2 * (m + 1) * S_prev := by
      have hsym : sumNat (m + 1) (fun t => (2 * t + 1) * (cb t * cb (m - t))) =
          sumNat (m + 1) (fun t => (2 * (m - t) + 1) * (cb t * cb (m - t))) := by
        rw [hRev m (fun t => (2 * t + 1) * (cb t * cb (m - t)))]
        apply sumNat_congr; intro t ht
        have hsub : m - (m - t) = t := by omega
        rw [hsub]
        ac_rfl
      calc 2 * sumNat (m + 1) (fun t => (2 * t + 1) * (cb t * cb (m - t)))
          = sumNat (m + 1) (fun t => (2 * t + 1) * (cb t * cb (m - t))) +
            sumNat (m + 1) (fun t => (2 * (m - t) + 1) * (cb t * cb (m - t))) := by
            rw [Nat.two_mul]; congr 1
        _ = sumNat (m + 1) (fun t => (2 * (m + 1)) * (cb t * cb (m - t))) := by
            rw [← sumNat_add]
            apply sumNat_congr; intro t ht
            rw [← Nat.add_mul]
            have : (2 * t + 1) + (2 * (m - t) + 1) = 2 * (m + 1) := by omega
            rw [this]
        _ = 2 * (m + 1) * S_prev := sumNat_mul_left _ _ _
    have hRec : (m + 1) * S_next = (m + 1) * (4 * S_prev) := by
      calc (m + 1) * S_next
          = 2 * (2 * sumNat (m + 1) (fun t => (2 * t + 1) * (cb t * cb (m - t)))) := by
            rw [hStep1, hStep2]
        _ = 2 * (2 * (m + 1) * S_prev) := by rw [hStep3]
        _ = (m + 1) * (4 * S_prev) := by
            have : 4 * S_prev = 2 * (2 * S_prev) := by omega
            rw [this]; ac_rfl
    have hEq4 : S_next = 4 * S_prev := Nat.eq_of_mul_eq_mul_left (by omega) hRec
    dsimp only [S_next, S_prev, cb] at hEq4
    rw [hEq4, central_binom_conv_eq_pow4 m, Nat.pow_succ, Nat.mul_comm]

/-- Helper inequality `4^r * r! ≤ 2 * (2r)!` for all `r ≥ 1`. -/
private theorem pow4_mul_fact_le_two_fact2 : ∀ r : Nat, 1 ≤ r →
    (4 ^ r) * factNat r ≤ 2 * factNat (2 * r)
  | 0, h => by omega
  | 1, _ => by decide
  | r + 2, _ => by
    have ih := pow4_mul_fact_le_two_fact2 (r + 1) (by omega)
    have hpow : 4 ^ (r + 2) = 4 * (4 ^ (r + 1)) := by rw [Nat.pow_succ, Nat.mul_comm]
    have hf1 : factNat (r + 2) = (r + 2) * factNat (r + 1) := rfl
    have hf2 : factNat (2 * (r + 2)) = (2 * r + 4) * ((2 * r + 3) * factNat (2 * (r + 1))) := by
      have : 2 * (r + 2) = (2 * r + 3) + 1 := by omega
      rw [this]; rfl
    have hstep : 4 * (r + 2) ≤ (2 * r + 4) * (2 * r + 3) := by
      have h1 : 4 * (r + 2) ≤ (2 * r + 4) * 2 := by omega
      have h2 : (2 * r + 4) * 2 ≤ (2 * r + 4) * (2 * r + 3) := Nat.mul_le_mul_left _ (by omega)
      exact Nat.le_trans h1 h2
    calc 4 ^ (r + 2) * factNat (r + 2)
        = (4 * (r + 2)) * (4 ^ (r + 1) * factNat (r + 1)) := by rw [hpow, hf1]; ac_rfl
      _ ≤ ((2 * r + 4) * (2 * r + 3)) * (2 * factNat (2 * (r + 1))) := Nat.mul_le_mul hstep ih
      _ = 2 * factNat (2 * (r + 2)) := by rw [hf2]; ac_rfl

/-- Exact signed binomial identity `(S - 1)^{2k} + (S + 1)^{2k} = 2 * ∑_{r = 0}^k C(2k, 2r) * S^{2(k - r)}` over `Nat` via `S.natAbs`! -/
private theorem int_even_shift_pow_sum (S : Int) (k : Nat) :
    ((S - 1).natAbs) ^ (2 * k) + ((S + 1).natAbs) ^ (2 * k) =
      2 * sumNat (k + 1) (fun r => binomPascal (2 * k) (2 * r) * ((S.natAbs) ^ (2 * (k - r)))) := by
  -- Prove for `S ≥ 0` and `S < 0` simultaneously because `|-S - 1| = |S + 1|` and `|-S + 1| = |S - 1|`!
  suffices hNat : ∀ n : Nat,
      (if n = 0 then 1 else (n - 1) ^ (2 * k)) + (n + 1) ^ (2 * k) =
      2 * sumNat (k + 1) (fun r => binomPascal (2 * k) (2 * r) * (n ^ (2 * (k - r)))) by
    by_cases hS : 0 ≤ S
    · let n := S.toNat
      have hSn : S = (n : Int) := (Int.toNat_of_nonneg hS).symm
      rw [hSn]
      have ha : ((n : Int).natAbs) = n := Int.natAbs_natCast n
      have hp : (((n : Int) + 1).natAbs) = n + 1 := by
        have : (n : Int) + 1 = ((n + 1 : Nat) : Int) := by omega
        rw [this, Int.natAbs_natCast]
      rw [ha, hp]
      by_cases hn0 : n = 0
      · rw [hn0]
        have hm : (((0 : Nat) : Int) - 1).natAbs = 1 := rfl
        rw [hm]
        have h0 := hNat 0
        simp only [↓reduceIte] at h0
        cases k with
        | zero => simpa using h0
        | succ k' =>
          have h1pow : 1 ^ (2 * (k' + 1)) = 1 := Nat.one_pow _
          rw [h1pow]
          simp only [Nat.zero_add, Nat.one_pow] at h0
          exact h0
      · have hm : (((n : Int) - 1).natAbs) = n - 1 := by omega
        rw [hm]
        have h0 := hNat n
        simp only [hn0, ↓reduceIte] at h0
        exact h0
    · let n := (-S).toNat
      have hn0 : n ≠ 0 := by dsimp only [n]; omega
      have hSn : S = -(n : Int) := by dsimp only [n]; omega
      rw [hSn]
      have ha : (-(n : Int)).natAbs = n := by rw [Int.natAbs_neg, Int.natAbs_natCast]
      have hm : (-(n : Int) - 1).natAbs = n + 1 := by
        have : -(n : Int) - 1 = -(((n + 1 : Nat) : Int)) := by omega
        rw [this, Int.natAbs_neg, Int.natAbs_natCast]
      have hp : (-(n : Int) + 1).natAbs = n - 1 := by omega
      rw [ha, hm, hp, Nat.add_comm]
      have h0 := hNat n
      simp only [hn0, ↓reduceIte] at h0
      exact h0
  intro n
  by_cases hn0 : n = 0
  · subst hn0
    simp only [↓reduceIte, Nat.zero_add, Nat.one_pow]
    cases k with
    | zero => simp [sumNat, binomPascal]
    | succ k' =>
      rw [show sumNat (k' + 2) (fun r => binomPascal (2 * (k' + 1)) (2 * r) * (0 ^ (2 * (k' + 1 - r)))) =
            sumNat (k' + 1) (fun r => binomPascal (2 * (k' + 1)) (2 * r) * (0 ^ (2 * (k' + 1 - r)))) +
            binomPascal (2 * (k' + 1)) (2 * (k' + 1)) * (0 ^ (2 * (k' + 1 - (k' + 1)))) from rfl]
      have hz : sumNat (k' + 1) (fun r => binomPascal (2 * (k' + 1)) (2 * r) * (0 ^ (2 * (k' + 1 - r)))) =
          sumNat (k' + 1) (fun _ => 0) := by
        apply sumNat_congr; intro r hr
        have hpos : 0 < 2 * (k' + 1 - r) := by omega
        rw [Nat.zero_pow hpos, Nat.mul_zero]
      have hz0 : ∀ m, sumNat m (fun _ => 0) = 0 := by intro m; induction m <;> simp_all [sumNat]
      have hbself : ∀ m, binomPascal m m = 1 := by
        intro m
        have hv := binomPascal_mul_facts m m (Nat.le_refl m)
        rw [Nat.sub_self] at hv
        have hf0 : factNat 0 = 1 := rfl
        rw [hf0, Nat.mul_one] at hv
        exact Nat.eq_of_mul_eq_mul_right (factNat_pos' m) (by rw [hv, Nat.one_mul])
      rw [hz, hz0, Nat.zero_add, Nat.sub_self, Nat.mul_zero, Nat.pow_zero, hbself]
  · simp only [hn0, ↓reduceIte]
    have hGen : ∀ (t : Nat) (x : Int),
        (x - 1) ^ t + (x + 1) ^ t =
        2 * sumR (t + 1) (fun j => if j % 2 = 0 then (binomPascal t j : Int) * (x ^ (t - j)) else 0) ∧
        (x + 1) ^ t - (x - 1) ^ t =
        2 * sumR (t + 1) (fun j => if j % 2 = 1 then (binomPascal t j : Int) * (x ^ (t - j)) else 0) := by
      intro t; induction t with
      | zero => intro x; simp [sumR, binomPascal]
      | succ t iht =>
        intro x
        obtain ⟨ihE, ihO⟩ := iht x
        have e1 : (x - 1) ^ (t + 1) + (x + 1) ^ (t + 1) =
            x * ((x - 1) ^ t + (x + 1) ^ t) + ((x + 1) ^ t - (x - 1) ^ t) := by
          rw [Int.pow_succ, Int.pow_succ]; grind only
        have e2 : (x + 1) ^ (t + 1) - (x - 1) ^ (t + 1) =
            x * ((x + 1) ^ t - (x - 1) ^ t) + ((x - 1) ^ t + (x + 1) ^ t) := by
          rw [Int.pow_succ, Int.pow_succ]; grind only
        have hHeadR : ∀ (r : Nat) (g : Nat → Int),
            sumR (r + 1) g = g 0 + sumR r (fun j => g (j + 1)) := by
          intro r; induction r with
          | zero => intro g; simp [sumR]
          | succ r ihr =>
            intro g
            rw [show sumR (r + 2) g = sumR (r + 1) g + g (r + 1) from rfl, ihr g]
            rw [show sumR (r + 1) (fun j => g (j + 1)) = sumR r (fun j => g (j + 1)) + g (r + 1) from rfl]
            omega
        have hbOver : binomPascal t (t + 1) = 0 := by
          have hgen : ∀ a b, a < b → binomPascal a b = 0 := by
            intro a; induction a with
            | zero => intro b hb; cases b with | zero => omega | succ b => rfl
            | succ a iha =>
              intro b hb; cases b with
              | zero => omega
              | succ b => simp [binomPascal, iha b (by omega), iha (b + 1) (by omega)]
          exact hgen t (t + 1) (by omega)
        constructor
        · rw [e1, ihE, ihO]
          have hmulX : x * (2 * sumR (t + 1) (fun j => if j % 2 = 0 then (binomPascal t j : Int) * (x ^ (t - j)) else 0)) =
              2 * sumR (t + 1) (fun j => if j % 2 = 0 then (binomPascal t j : Int) * (x ^ (t + 1 - j)) else 0) := by
            have hc : x * (2 * sumR (t + 1) (fun j => if j % 2 = 0 then (binomPascal t j : Int) * (x ^ (t - j)) else 0)) =
                2 * (x * sumR (t + 1) (fun j => if j % 2 = 0 then (binomPascal t j : Int) * (x ^ (t - j)) else 0)) := by ac_rfl
            rw [hc, ← sumR_mul_left_ext]
            congr 1; apply sumR_congr_ext; intro j hj
            have hsub : t + 1 - j = (t - j) + 1 := by omega
            by_cases hj2 : j % 2 = 0
            · simp only [hj2, ↓reduceIte, hsub, Int.pow_succ]; ac_rfl
            · simp [hj2]
          rw [hmulX, ← Int.mul_add]
          congr 1
          rw [hHeadR (t + 1), hHeadR t (fun j => if j % 2 = 0 then (binomPascal t j : Int) * (x ^ (t + 1 - j)) else 0)]
          simp only [sumR, binomPascal, Nat.zero_mod, ↓reduceIte, Nat.sub_zero, Nat.succ_sub_succ_eq_sub, hbOver]
          have hComb : sumR t (fun j => if (j + 1) % 2 = 0 then (binomPascal t (j + 1) : Int) * (x ^ (t - j)) else 0) +
              sumR t (fun j => if j % 2 = 1 then (binomPascal t j : Int) * (x ^ (t - j)) else 0) =
              sumR t (fun j => if (j + 1) % 2 = 0 then ((binomPascal t j + binomPascal t (j + 1) : Nat) : Int) * (x ^ (t - j)) else 0) := by
            rw [← sumR_add_ext]
            apply sumR_congr_ext; intro j _
            by_cases hp : (j + 1) % 2 = 0
            · have hp1 : j % 2 = 1 := by omega
              simp only [hp, hp1, ↓reduceIte, Int.natCast_add, Int.add_mul]
              omega
            · have hp1 : j % 2 ≠ 1 := by omega
              simp [hp, hp1]
          have hLast : (if t % 2 = 1 then (binomPascal t t : Int) * (x ^ (t - t)) else 0) =
              (if (t + 1) % 2 = 0 then ((binomPascal t t + 0 : Nat) : Int) * (x ^ (t - t)) else 0) := by
            by_cases hp : (t + 1) % 2 = 0
            · have hp1 : t % 2 = 1 := by omega
              simp [hp, hp1]
            · have hp1 : t % 2 ≠ 1 := by omega
              simp [hp, hp1]
          rw [← hLast, ← hComb]
          omega
        · rw [e2, ihO, ihE]
          have hmulX : x * (2 * sumR (t + 1) (fun j => if j % 2 = 1 then (binomPascal t j : Int) * (x ^ (t - j)) else 0)) =
              2 * sumR (t + 1) (fun j => if j % 2 = 1 then (binomPascal t j : Int) * (x ^ (t + 1 - j)) else 0) := by
            have hc : x * (2 * sumR (t + 1) (fun j => if j % 2 = 1 then (binomPascal t j : Int) * (x ^ (t - j)) else 0)) =
                2 * (x * sumR (t + 1) (fun j => if j % 2 = 1 then (binomPascal t j : Int) * (x ^ (t - j)) else 0)) := by ac_rfl
            rw [hc, ← sumR_mul_left_ext]
            congr 1; apply sumR_congr_ext; intro j hj
            have hsub : t + 1 - j = (t - j) + 1 := by omega
            by_cases hj2 : j % 2 = 1
            · simp only [hj2, ↓reduceIte, hsub, Int.pow_succ]; ac_rfl
            · simp [hj2]
          rw [hmulX, ← Int.mul_add]
          congr 1
          rw [hHeadR (t + 1), hHeadR t (fun j => if j % 2 = 1 then (binomPascal t j : Int) * (x ^ (t + 1 - j)) else 0)]
          have h0mod1 : ¬ ((0 : Nat) % 2 = 1) := by decide
          simp only [sumR, binomPascal, h0mod1, ↓reduceIte, Nat.succ_sub_succ_eq_sub, hbOver, Int.zero_add]
          have hComb : sumR t (fun j => if (j + 1) % 2 = 1 then (binomPascal t (j + 1) : Int) * (x ^ (t - j)) else 0) +
              sumR t (fun j => if j % 2 = 0 then (binomPascal t j : Int) * (x ^ (t - j)) else 0) =
              sumR t (fun j => if (j + 1) % 2 = 1 then ((binomPascal t j + binomPascal t (j + 1) : Nat) : Int) * (x ^ (t - j)) else 0) := by
            rw [← sumR_add_ext]
            apply sumR_congr_ext; intro j _
            by_cases hp : (j + 1) % 2 = 1
            · have hp1 : j % 2 = 0 := by omega
              simp only [hp, hp1, ↓reduceIte, Int.natCast_add, Int.add_mul]
              omega
            · have hp1 : j % 2 ≠ 0 := by omega
              simp [hp, hp1]
          have hLast : (if t % 2 = 0 then (binomPascal t t : Int) * (x ^ (t - t)) else 0) =
              (if (t + 1) % 2 = 1 then ((binomPascal t t + 0 : Nat) : Int) * (x ^ (t - t)) else 0) := by
            by_cases hp : (t + 1) % 2 = 1
            · have hp1 : t % 2 = 0 := by omega
              simp [hp, hp1]
            · have hp1 : t % 2 ≠ 0 := by omega
              simp [hp, hp1]
          rw [← hLast, ← Int.add_assoc, hComb]
    have h1 : ((n : Int) - 1) ^ (2 * k) + ((n : Int) + 1) ^ (2 * k) =
        2 * ((sumNat (k + 1) (fun r => binomPascal (2 * k) (2 * r) * (n ^ (2 * (k - r)))) : Nat) : Int) := by
      rw [(hGen (2 * k) (n : Int)).1]
      congr 1
      have hPair : ∀ (r : Nat) (g : Nat → Nat),
          sumR (2 * r + 1) (fun j => if j % 2 = 0 then ((g (j / 2) : Nat) : Int) else 0) =
          ((sumNat (r + 1) g : Nat) : Int) := by
        intro r; induction r with
        | zero => intro g; simp [sumR, sumNat]
        | succ r ihr =>
          intro g
          have hStepR : sumR (2 * (r + 1) + 1) (fun j => if j % 2 = 0 then ((g (j / 2) : Nat) : Int) else 0) =
              (sumR (2 * r + 1) (fun j => if j % 2 = 0 then ((g (j / 2) : Nat) : Int) else 0) +
               (if (2 * r + 1) % 2 = 0 then ((g ((2 * r + 1) / 2) : Nat) : Int) else 0)) +
               (if (2 * r + 2) % 2 = 0 then ((g ((2 * r + 2) / 2) : Nat) : Int) else 0) := by
            have : 2 * (r + 1) + 1 = (2 * r + 1) + 1 + 1 := by omega
            rw [this]; rfl
          have hStepN : ((sumNat (r + 2) g : Nat) : Int) = ((sumNat (r + 1) g : Nat) : Int) + (g (r + 1) : Int) := by
            rw [show sumNat (r + 2) g = sumNat (r + 1) g + g (r + 1) from rfl, Int.natCast_add]
          rw [hStepR, hStepN, ihr g]
          have hodd : (2 * r + 1) % 2 ≠ 0 := by omega
          have hev : (2 * r + 2) % 2 = 0 := by omega
          have hdiv : (2 * r + 2) / 2 = r + 1 := by omega
          simp [hev, hdiv]
      rw [← hPair k (fun r => binomPascal (2 * k) (2 * r) * (n ^ (2 * (k - r))))]
      apply sumR_congr_ext; intro j hj
      by_cases hj2 : j % 2 = 0
      · have hjEq : 2 * (j / 2) = j := by omega
        have hsub : 2 * (k - j / 2) = 2 * k - j := by omega
        simp only [hj2, ↓reduceIte, hjEq, hsub, Int.natCast_mul, Int.natCast_pow]
      · simp [hj2]
    have hsubCast : ((n - 1 : Nat) : Int) = (n : Int) - 1 := by omega
    have haddCast : ((n + 1 : Nat) : Int) = (n : Int) + 1 := by omega
    rw [← hsubCast, ← haddCast, ← Int.natCast_pow, ← Int.natCast_pow, ← Int.natCast_add] at h1
    have h2 : ((2 : Nat) : Int) = 2 := rfl
    rw [← h2, ← Int.natCast_mul] at h1
    exact Int.ofNat.inj h1

/-- **Sub-Gaussian Even-Moment Bound on `Bin_1^M` (`bin1_row_even_moment_le`)**:
For every dimension `M : Nat`, moment order `k : Nat`, and binary vector `w ∈ {0, 1}^M`
(`IsBinaryVec M w`),
`(∑_{j ∈ Bin_1^M} |⟨j, w⟩|^{2k}) * (4^k * k!) ≤ 4^M * ((2k)! * M^k)`. -/
theorem bin1_row_even_moment_le : ∀ (M : Nat) (w : Vec),
    IsBinaryVec M w → ∀ k : Nat,
      sumBin1RowNat M (fun j => ((ip M j w).natAbs) ^ (2 * k)) * (4 ^ k * factNat k) ≤
        (4 ^ M) * (factNat (2 * k) * (M ^ k))
  | 0, _, _, k => by
    cases k with
    | zero => simp [sumBin1RowNat, ip, sumR, factNat]
    | succ k' => simp [sumBin1RowNat, ip, sumR, Nat.zero_pow (by omega : 0 < 2 * (k' + 1)),
                       Nat.zero_pow (by omega : 0 < k' + 1)]
  | m + 1, w, hBin, k => by
    have ih := bin1_row_even_moment_le m w (fun i hi => hBin i (by omega))
    have hIpUpd : ∀ (j : Vec) (x : Int), ip (m + 1) (updateAt j m x) w = ip m j w + x * w m := by
      intro j x
      unfold ip
      simp only [sumR, updateAt, ↓reduceIte]
      have hpre : sumR m (fun i => (if i = m then x else j i) * w i) = sumR m (fun i => j i * w i) :=
        sumR_congr_ext m _ _ (fun i hi => by simp [show i ≠ m by omega])
      rw [hpre]
    have hCongr : ∀ (A B : Vec → Nat), (∀ j, A j = B j) → sumBin1RowNat m A = sumBin1RowNat m B := by
      intro A B h
      have hgen : ∀ n (F G : Vec → Nat), (∀ j, F j = G j) → sumBin1RowNat n F = sumBin1RowNat n G := by
        intro n; induction n with
        | zero => intro F G hfg; exact hfg _
        | succ n ihn =>
          intro F G hfg; simp only [sumBin1RowNat]
          rw [ihn _ _ (fun _ => hfg _), ihn _ _ (fun _ => hfg _), ihn _ _ (fun _ => hfg _)]
      exact hgen m A B h
    have hAdd : ∀ (A B : Vec → Nat),
        sumBin1RowNat m (fun j => A j + B j) = sumBin1RowNat m A + sumBin1RowNat m B := by
      intro A B
      have hgen : ∀ n (F G : Vec → Nat),
          sumBin1RowNat n (fun j => F j + G j) = sumBin1RowNat n F + sumBin1RowNat n G := by
        intro n; induction n with
        | zero => intros; rfl
        | succ n ihn => intros; simp only [sumBin1RowNat, ihn]; omega
      exact hgen m A B
    have hMulL : ∀ (c : Nat) (A : Vec → Nat),
        sumBin1RowNat m (fun j => c * A j) = c * sumBin1RowNat m A := by
      intro c A
      have hgen : ∀ n (F : Vec → Nat), sumBin1RowNat n (fun j => c * F j) = c * sumBin1RowNat n F := by
        intro n; induction n with
        | zero => intros; rfl
        | succ n ihn => intros; simp only [sumBin1RowNat, ihn, Nat.mul_add]
      exact hgen m A
    rcases hBin m (by omega) with hw0 | hw1
    · -- Case `w m = 0`: `sumBin1RowNat (m + 1) = 4 * sumBin1RowNat m`!
      simp only [sumBin1RowNat]
      have hSame : ∀ x : Int,
          sumBin1RowNat m (fun j => ((ip (m + 1) (updateAt j m x) w).natAbs) ^ (2 * k)) =
          sumBin1RowNat m (fun j => ((ip m j w).natAbs) ^ (2 * k)) := by
        intro x; apply hCongr; intro j; rw [hIpUpd, hw0, Int.mul_zero, Int.add_zero]
      rw [hSame 0, hSame (-1), hSame 1]
      let S0 := sumBin1RowNat m (fun j => ((ip m j w).natAbs) ^ (2 * k))
      have h4 : S0 + S0 + S0 + S0 = 4 * S0 := by omega
      rw [h4]
      have hmk : m ^ k ≤ (m + 1) ^ k := Nat.pow_le_pow_left (by omega) k
      calc (4 * S0) * (4 ^ k * factNat k)
          = 4 * (S0 * (4 ^ k * factNat k)) := by ac_rfl
        _ ≤ 4 * ((4 ^ m) * (factNat (2 * k) * (m ^ k))) := Nat.mul_le_mul_left 4 (ih k)
        _ ≤ 4 * ((4 ^ m) * (factNat (2 * k) * ((m + 1) ^ k))) :=
            Nat.mul_le_mul_left 4 (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ hmk))
        _ = (4 ^ (m + 1)) * (factNat (2 * k) * ((m + 1) ^ k)) := by
            rw [Nat.pow_succ]; ac_rfl
    · -- Case `w m = 1`: use `int_even_shift_pow_sum` and `pow4_mul_fact_le_two_fact2`!
      simp only [sumBin1RowNat]
      have h0 : sumBin1RowNat m (fun j => ((ip (m + 1) (updateAt j m 0) w).natAbs) ^ (2 * k)) =
          sumBin1RowNat m (fun j => ((ip m j w).natAbs) ^ (2 * k)) := by
        apply hCongr; intro j; rw [hIpUpd, hw1, Int.zero_mul, Int.add_zero]
      have hpm :
          sumBin1RowNat m (fun j => ((ip (m + 1) (updateAt j m (-1)) w).natAbs) ^ (2 * k)) +
          sumBin1RowNat m (fun j => ((ip (m + 1) (updateAt j m 1) w).natAbs) ^ (2 * k)) =
          2 * sumNat (k + 1) (fun r => binomPascal (2 * k) (2 * r) *
                sumBin1RowNat m (fun j => ((ip m j w).natAbs) ^ (2 * (k - r)))) := by
        rw [← hAdd]
        have hpt : ∀ j,
            ((ip (m + 1) (updateAt j m (-1)) w).natAbs) ^ (2 * k) +
            ((ip (m + 1) (updateAt j m 1) w).natAbs) ^ (2 * k) =
            2 * sumNat (k + 1) (fun r => binomPascal (2 * k) (2 * r) * ((ip m j w).natAbs) ^ (2 * (k - r))) := by
          intro j
          rw [hIpUpd, hIpUpd, hw1, Int.mul_one, Int.mul_one]
          have hm1 : ip m j w + -1 = ip m j w - 1 := by omega
          rw [hm1]
          exact int_even_shift_pow_sum (ip m j w) k
        rw [hCongr _ _ hpt, hMulL]
        congr 1
        -- Swap `sumBin1RowNat m` and `sumNat (k + 1)`:
        have hRowZero : ∀ n, sumBin1RowNat n (fun _ => 0) = 0 := by
          intro n; induction n <;> simp_all [sumBin1RowNat]
        have hSwap : ∀ (n : Nat) (G : Nat → Vec → Nat),
            sumBin1RowNat m (fun j => sumNat n (fun r => G r j)) =
            sumNat n (fun r => sumBin1RowNat m (G r)) := by
          intro n; induction n with
          | zero => intro _; exact hRowZero m
          | succ n ihn =>
            intro G
            simp only [sumNat]
            rw [hAdd, ihn]
        rw [hSwap (k + 1)]
        apply sumNat_congr; intro r _
        exact hMulL _ _
      let E (t : Nat) : Nat := sumBin1RowNat m (fun j => ((ip m j w).natAbs) ^ (2 * t))
      have hComb : E k +
          sumBin1RowNat m (fun j => ((ip (m + 1) (updateAt j m (-1)) w).natAbs) ^ (2 * k)) +
          sumBin1RowNat m (fun j => ((ip (m + 1) (updateAt j m 1) w).natAbs) ^ (2 * k)) + E k =
          2 * E k + 2 * sumNat (k + 1) (fun r => binomPascal (2 * k) (2 * r) * E (k - r)) := by
        have hAssoc : E k +
            sumBin1RowNat m (fun j => ((ip (m + 1) (updateAt j m (-1)) w).natAbs) ^ (2 * k)) +
            sumBin1RowNat m (fun j => ((ip (m + 1) (updateAt j m 1) w).natAbs) ^ (2 * k)) + E k =
            2 * E k +
            (sumBin1RowNat m (fun j => ((ip (m + 1) (updateAt j m (-1)) w).natAbs) ^ (2 * k)) +
             sumBin1RowNat m (fun j => ((ip (m + 1) (updateAt j m 1) w).natAbs) ^ (2 * k))) := by omega
        rw [hAssoc, hpm]
      rw [h0]
      change (E k + _ + _ + E k) * (4 ^ k * factNat k) ≤ _
      rw [hComb]
      have hHead : ∀ (n : Nat) (g : Nat → Nat),
          sumNat (n + 1) g = g 0 + sumNat n (fun r => g (r + 1)) := by
        intro n; induction n with
        | zero => intro g; simp [sumNat]
        | succ n ihn =>
          intro g
          rw [show sumNat (n + 2) g = sumNat (n + 1) g + g (n + 1) from rfl, ihn g]
          rw [show sumNat (n + 1) (fun r => g (r + 1)) = sumNat n (fun r => g (r + 1)) + g (n + 1) from rfl]
          omega
      rw [hHead k]
      simp only [binomPascal, Nat.mul_zero, Nat.sub_zero, Nat.one_mul]
      have hSplitMul :
          (2 * E k + 2 * (E k + sumNat k (fun r => binomPascal (2 * k) (2 * (r + 1)) * E (k - (r + 1))))) *
            (4 ^ k * factNat k) =
          4 * (E k * (4 ^ k * factNat k)) +
          sumNat k (fun r => 2 * binomPascal (2 * k) (2 * (r + 1)) *
            (E (k - (r + 1)) * (4 ^ k * factNat k))) := by
        have h1 : 2 * E k + 2 * (E k + sumNat k (fun r => binomPascal (2 * k) (2 * (r + 1)) * E (k - (r + 1)))) =
            4 * E k + 2 * sumNat k (fun r => binomPascal (2 * k) (2 * (r + 1)) * E (k - (r + 1))) := by omega
        rw [h1, Nat.add_mul, Nat.mul_assoc]
        congr 1
        rw [← sumNat_mul_left, ← sumNat_mul_right]
        apply sumNat_congr; intro r _; ac_rfl
      rw [hSplitMul]
      have hTermR : ∀ r < k,
          2 * binomPascal (2 * k) (2 * (r + 1)) * (E (k - (r + 1)) * (4 ^ k * factNat k)) ≤
          (4 * (4 ^ m) * factNat (2 * k)) * (binomPascal k (r + 1) * (m ^ (k - (r + 1))) * 1) := by
        intro r hr
        let r1 := r + 1
        have hr1_le : r1 ≤ k := by omega
        have hr1_pos : 1 ≤ r1 := by omega
        have hfk : factNat k = binomPascal k r1 * factNat r1 * factNat (k - r1) :=
          (binomPascal_mul_facts k r1 hr1_le).symm
        have h4k : 4 ^ k = (4 ^ (k - r1)) * (4 ^ r1) := by
          rw [← Nat.pow_add]; congr 1; omega
        have hStepCoeff :
            2 * binomPascal (2 * k) (2 * r1) * (factNat (2 * (k - r1)) * (4 ^ r1 * (binomPascal k r1 * factNat r1))) ≤
            4 * binomPascal k r1 * factNat (2 * k) := by
          have hbf2 := binomPascal_mul_facts (2 * k) (2 * r1) (by omega)
          have hsub2 : 2 * k - 2 * r1 = 2 * (k - r1) := by omega
          rw [hsub2] at hbf2
          have hp4 := pow4_mul_fact_le_two_fact2 r1 hr1_pos
          have hmul :
              2 * binomPascal (2 * k) (2 * r1) *
                (factNat (2 * (k - r1)) * (4 ^ r1 * (binomPascal k r1 * factNat r1))) * factNat (2 * r1) ≤
              (4 * binomPascal k r1 * factNat (2 * k)) * factNat (2 * r1) := by
            calc 2 * binomPascal (2 * k) (2 * r1) *
                   (factNat (2 * (k - r1)) * (4 ^ r1 * (binomPascal k r1 * factNat r1))) * factNat (2 * r1)
                = (binomPascal (2 * k) (2 * r1) * factNat (2 * r1) * factNat (2 * (k - r1))) *
                  binomPascal k r1 * (2 * (4 ^ r1 * factNat r1)) := by ac_rfl
              _ = factNat (2 * k) * binomPascal k r1 * (2 * (4 ^ r1 * factNat r1)) := by rw [hbf2]
              _ ≤ factNat (2 * k) * binomPascal k r1 * (2 * (2 * factNat (2 * r1))) :=
                  Nat.mul_le_mul_left _ (Nat.mul_le_mul_left 2 hp4)
              _ = (4 * binomPascal k r1 * factNat (2 * k)) * factNat (2 * r1) := by ac_rfl
          exact Nat.le_of_mul_le_mul_right hmul (factNat_pos' (2 * r1))
        have hE_ih := ih (k - r1)
        calc 2 * binomPascal (2 * k) (2 * r1) * (E (k - r1) * (4 ^ k * factNat k))
            = 2 * binomPascal (2 * k) (2 * r1) * (4 ^ r1 * (binomPascal k r1 * factNat r1)) *
              (E (k - r1) * (4 ^ (k - r1) * factNat (k - r1))) := by
              rw [hfk, h4k]; ac_rfl
          _ ≤ 2 * binomPascal (2 * k) (2 * r1) * (4 ^ r1 * (binomPascal k r1 * factNat r1)) *
              ((4 ^ m) * (factNat (2 * (k - r1)) * (m ^ (k - r1)))) :=
              Nat.mul_le_mul_left _ hE_ih
          _ = (2 * binomPascal (2 * k) (2 * r1) *
                (factNat (2 * (k - r1)) * (4 ^ r1 * (binomPascal k r1 * factNat r1)))) *
              ((4 ^ m) * (m ^ (k - r1))) := by ac_rfl
          _ ≤ (4 * binomPascal k r1 * factNat (2 * k)) * ((4 ^ m) * (m ^ (k - r1))) :=
              Nat.mul_le_mul_right _ hStepCoeff
          _ = (4 * (4 ^ m) * factNat (2 * k)) * (binomPascal k r1 * (m ^ (k - r1)) * 1) := by ac_rfl
      have hMain0 : 4 * (E k * (4 ^ k * factNat k)) ≤ 4 * ((4 ^ m) * (factNat (2 * k) * (m ^ k))) :=
        Nat.mul_le_mul_left 4 (ih k)
      have hTailSum := sumNat_le hTermR
      have hBinomM1 : (m + 1) ^ k =
          m ^ k + sumNat k (fun r => binomPascal k (r + 1) * (m ^ (k - (r + 1))) * 1) := by
        rw [Nat.add_comm m 1, nat_add_pow_binom k 1 m, hHead k]
        simp only [binomPascal, Nat.pow_zero, Nat.sub_zero, Nat.one_pow, Nat.one_mul]
        congr 1
        apply sumNat_congr; intro r _
        ac_rfl
      calc 4 * (E k * (4 ^ k * factNat k)) +
             sumNat k (fun r => 2 * binomPascal (2 * k) (2 * (r + 1)) * (E (k - (r + 1)) * (4 ^ k * factNat k)))
          ≤ 4 * ((4 ^ m) * (factNat (2 * k) * (m ^ k))) +
            sumNat k (fun r => (4 * (4 ^ m) * factNat (2 * k)) * (binomPascal k (r + 1) * (m ^ (k - (r + 1))) * 1)) :=
            Nat.add_le_add hMain0 hTailSum
        _ = (4 ^ (m + 1)) * (factNat (2 * k) *
              (m ^ k + sumNat k (fun r => binomPascal k (r + 1) * (m ^ (k - (r + 1))) * 1))) := by
            rw [sumNat_mul_left, Nat.pow_succ]
            simp only [Nat.mul_add]
            ac_rfl
        _ = (4 ^ (m + 1)) * (factNat (2 * k) * ((m + 1) ^ k)) := by rw [← hBinomM1]

private def sumBin1RowFrac : Nat → (Vec → Frac) → Frac
  | 0, F => F (fun _ => 0)
  | m + 1, F =>
    let s0 := sumBin1RowFrac m (fun j => F (updateAt j m 0))
    s0 + sumBin1RowFrac m (fun j => F (updateAt j m (-1))) +
    sumBin1RowFrac m (fun j => F (updateAt j m 1)) + s0

private def sumBin1MatFrac (m : Nat) : Nat → (Mat → Frac) → Frac
  | 0, F => F (fun _ _ => 0)
  | r + 1, F =>
    sumBin1RowFrac m (fun row => sumBin1MatFrac m r (fun J => F (updateRow J r row)))

/-- **Theorem 2 (`bin1_subgaussian_mgf_tail_lt_two_neg_1249`) — Sub-Gaussian MGF Completeness Tail `< 2^{-1249}`**:
At `K = 256, R = 256`, for every trace height `1 ≤ M`, projection threshold `0 ≤ bProj` satisfying
`1296 * (M : Int) ≤ bProj * bProj` (`γ = 73 / 81`), and binary witness columns `W_0 .. W_{255} ∈ {0, 1}^M`:
1. Single-column failure bound:
   `Frac.ofDiv (countBin1ColFail 256 M bProj (W a)) (4 ^ (256 * M)) ≤ (81 / 8)^128 * (252 / 685)^1168`,
2. Full 256-column union bound:
   `Frac.ofDiv (countBin1AnyColFail 256 256 M bProj W) (4 ^ (256 * M)) < 1 / 2^1249`! -/
theorem bin1_subgaussian_mgf_tail_lt_two_neg_1249
    (M : Nat) (bProj : Int) (W : Nat → Vec)
    (hM : 1 ≤ M) (hbProj : 0 ≤ bProj)
    (hThresh : 1296 * (M : Int) ≤ bProj * bProj)
    (hBin : ∀ a, a < 256 → IsBinaryVec M (W a)) :
    0 ≤ bProj ∧
    (∀ a, a < 256 →
      Frac.ofDiv (countBin1ColFail 256 M bProj (W a)) (4 ^ (256 * M)) ≤
        ((Frac.ofDiv 81 8) ^ 128) * ((Frac.ofDiv 252 685) ^ 1168)) ∧
    Frac.ofDiv (countBin1AnyColFail 256 256 M bProj W) (4 ^ (256 * M)) < Frac.twoNeg 1249 := by
  refine ⟨hbProj, ?_⟩
  let D : Nat := 7 * 1168
  have h81M : 0 < 81 * M := by omega
  have h4M : 0 < 4 ^ M := Nat.pow_pos (by decide)
  have hRowFracLe : ∀ (m : Nat) (F G : Vec → Frac), (∀ j, F j ≤ G j) →
      sumBin1RowFrac m F ≤ sumBin1RowFrac m G := by
    intro m; induction m with
    | zero => intro F G h; exact h _
    | succ m ihm =>
      intro F G h; simp only [sumBin1RowFrac]
      exact Frac.add_le_add
        (Frac.add_le_add
          (Frac.add_le_add (ihm _ _ (fun _ => h _)) (ihm _ _ (fun _ => h _)))
          (ihm _ _ (fun _ => h _)))
        (ihm _ _ (fun _ => h _))
  have hMatFracLe : ∀ (r : Nat) (F G : Mat → Frac), (∀ J, F J ≤ G J) →
      sumBin1MatFrac M r F ≤ sumBin1MatFrac M r G := by
    intro r; induction r with
    | zero => intro F G h; exact h _
    | succ r ihr =>
      intro F G h; simp only [sumBin1MatFrac]
      exact hRowFracLe M _ _ (fun _ => ihr _ _ (fun _ => h _))
  have hRowFracMulR : ∀ (m : Nat) (F : Vec → Frac) (c : Frac),
      Frac.eqv (sumBin1RowFrac m (fun j => F j * c)) (sumBin1RowFrac m F * c) := by
    intro m; induction m with
    | zero => intros; rfl
    | succ m ihm =>
      intro F c; simp only [sumBin1RowFrac]
      have hDist : ∀ x y : Frac, Frac.eqv (x * c + y * c) ((x + y) * c) := by
        intro x y; unfold Frac.eqv
        show ((x.num * c.num) * (y.den * c.den) + (y.num * c.num) * (x.den * c.den)) * ((x.den * y.den) * c.den) =
             ((x.num * y.den + y.num * x.den) * c.num) * ((x.den * c.den) * (y.den * c.den))
        simp only [Nat.add_mul]; ac_rfl
      have ⟨l0, r0⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ihm (fun j => F (updateAt j m 0)) c)
      have ⟨lm, rm⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ihm (fun j => F (updateAt j m (-1))) c)
      have ⟨lp, rp⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ihm (fun j => F (updateAt j m 1)) c)
      let A0 := sumBin1RowFrac m (fun j => F (updateAt j m 0))
      let Am := sumBin1RowFrac m (fun j => F (updateAt j m (-1)))
      let Ap := sumBin1RowFrac m (fun j => F (updateAt j m 1))
      have d1 := (Frac.eqv_iff_le_and_ge _ _).mp (hDist A0 Am)
      have d2 := (Frac.eqv_iff_le_and_ge _ _).mp (hDist (A0 + Am) Ap)
      have d3 := (Frac.eqv_iff_le_and_ge _ _).mp (hDist (A0 + Am + Ap) A0)
      exact (Frac.eqv_iff_le_and_ge _ _).mpr
        ⟨Frac.le_trans (Frac.add_le_add (Frac.add_le_add (Frac.add_le_add l0 lm) lp) l0)
           (Frac.le_trans (Frac.add_le_add (Frac.add_le_add d1.1 (Frac.le_refl _)) (Frac.le_refl _))
             (Frac.le_trans (Frac.add_le_add d2.1 (Frac.le_refl _)) d3.1)),
         Frac.le_trans d3.2
           (Frac.le_trans (Frac.add_le_add d2.2 (Frac.le_refl _))
             (Frac.le_trans (Frac.add_le_add (Frac.add_le_add d1.2 (Frac.le_refl _)) (Frac.le_refl _))
               (Frac.add_le_add (Frac.add_le_add (Frac.add_le_add r0 rm) rp) r0)))⟩
  have hRowNatToFrac : ∀ (m : Nat) (F : Vec → Nat),
      Frac.eqv ((sumBin1RowNat m F : Nat) : Frac) (sumBin1RowFrac m (fun j => ((F j : Nat) : Frac))) := by
    intro m; induction m with
    | zero => intros; rfl
    | succ m ihm =>
      intro F; simp only [sumBin1RowNat, sumBin1RowFrac]
      have hNatAdd : ∀ a b : Nat, Frac.eqv (((a + b : Nat) : Frac)) ((a : Frac) + (b : Frac)) := by
        intro a b; unfold Frac.eqv; show (a + b) * (1 * 1) = (a * 1 + b * 1) * 1; omega
      have ⟨l0, r0⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ihm (fun j => F (updateAt j m 0)))
      have ⟨lm, rm⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ihm (fun j => F (updateAt j m (-1))))
      have ⟨lp, rp⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ihm (fun j => F (updateAt j m 1)))
      let n0 := sumBin1RowNat m (fun j => F (updateAt j m 0))
      let nm := sumBin1RowNat m (fun j => F (updateAt j m (-1)))
      let np := sumBin1RowNat m (fun j => F (updateAt j m 1))
      have a1 := (Frac.eqv_iff_le_and_ge _ _).mp (hNatAdd (n0 + nm + np) n0)
      have a2 := (Frac.eqv_iff_le_and_ge _ _).mp (hNatAdd (n0 + nm) np)
      have a3 := (Frac.eqv_iff_le_and_ge _ _).mp (hNatAdd n0 nm)
      exact (Frac.eqv_iff_le_and_ge _ _).mpr
        ⟨Frac.le_trans a1.1 (Frac.add_le_add (Frac.le_trans a2.1 (Frac.add_le_add (Frac.le_trans a3.1 (Frac.add_le_add l0 lm)) lp)) l0),
         Frac.le_trans (Frac.add_le_add (Frac.add_le_add (Frac.add_le_add r0 rm) rp) r0)
           (Frac.le_trans (Frac.add_le_add (Frac.add_le_add a3.2 (Frac.le_refl _)) (Frac.le_refl _))
             (Frac.le_trans (Frac.add_le_add a2.2 (Frac.le_refl _)) a1.2))⟩
  have hMatNatToFrac : ∀ (r : Nat) (F : Mat → Nat),
      Frac.eqv ((sumBin1MatNat M r F : Nat) : Frac) (sumBin1MatFrac M r (fun J => ((F J : Nat) : Frac))) := by
    intro r; induction r with
    | zero => intros; rfl
    | succ r ihr =>
      intro F; simp only [sumBin1MatNat, sumBin1MatFrac]
      have ⟨l0, r0⟩ := (Frac.eqv_iff_le_and_ge _ _).mp
        (hRowNatToFrac M (fun row => sumBin1MatNat M r (fun J => F (updateRow J r row))))
      exact (Frac.eqv_iff_le_and_ge _ _).mpr
        ⟨Frac.le_trans l0 (hRowFracLe M _ _ (fun row => ((Frac.eqv_iff_le_and_ge _ _).mp (ihr _)).1)),
         Frac.le_trans (hRowFracLe M _ _ (fun row => ((Frac.eqv_iff_le_and_ge _ _).mp (ihr _)).2)) r0⟩
  -- Step 2: Bound 1-row sum `Frac.ofDiv 1 (4^M) * sumBin1RowFrac M (expPoly d (73 * X^2 / (81 * M))) ≤ cbSeries d`,
  -- where `cbSeries d = ∑_{k=0}^d C(2k, k) * (73 / 324)^k`!
  let cbSeries : Nat → Frac := Nat.rec 1 (fun k acc =>
    acc + (binomPascal (2 * (k + 1)) (k + 1) : Frac) * ((Frac.ofDiv 73 324) ^ (k + 1)))
  have hCbSqLe : ∀ d : Nat, cbSeries d * cbSeries d ≤ Frac.ofDiv 81 8 := by
    intro d
    -- Write `cbSeries d` over common denominator `324^d`:
    have h324 : 0 < 324 ^ d := Nat.pow_pos (by decide)
    have h324_2 : 0 < 324 ^ (2 * d) := Nat.pow_pos (by decide)
    have hCbEqv : ∀ m ≤ d,
        Frac.eqv (cbSeries m)
          (Frac.ofDiv (sumNat (m + 1) (fun k => binomPascal (2 * k) k * (73 ^ k) * (324 ^ (d - k))))
                      (324 ^ d)) := by
      intro m hm; induction m with
      | zero =>
        unfold Frac.eqv Frac.ofDiv
        simp only [h324, ↓reduceDIte, sumNat, binomPascal]
        show 1 * (324 ^ d) = (0 + 1 * (73 ^ 0) * (324 ^ (d - 0))) * 1
        simp
      | succ m ihm =>
        have ⟨l1, r1⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ihm (by omega))
        have hTerm : Frac.eqv
            ((binomPascal (2 * (m + 1)) (m + 1) : Frac) * ((Frac.ofDiv 73 324) ^ (m + 1)))
            (Frac.ofDiv (binomPascal (2 * (m + 1)) (m + 1) * (73 ^ (m + 1)) * (324 ^ (d - (m + 1)))) (324 ^ d)) := by
          have h324Pos : 0 < 324 := by decide
          rw [Frac.ofDiv_pow 73 324 h324Pos (m + 1)]
          have h324m1 : 0 < 324 ^ (m + 1) := Nat.pow_pos h324Pos
          unfold Frac.eqv Frac.ofDiv
          simp only [h324m1, h324, ↓reduceDIte, Frac.mul_num, Frac.mul_den, Nat.one_mul]
          rw [Nat.mul_assoc _ (324 ^ (d - (m + 1))), ← Nat.pow_add]
          have : (d - (m + 1)) + (m + 1) = d := by omega
          rw [this]
        have ⟨l2, r2⟩ := (Frac.eqv_iff_le_and_ge _ _).mp hTerm
        have hsame := (Frac.eqv_iff_le_and_ge _ _).mp
          (Frac.ofDiv_add_same_den
            (sumNat (m + 1) (fun k => binomPascal (2 * k) k * (73 ^ k) * (324 ^ (d - k))))
            (binomPascal (2 * (m + 1)) (m + 1) * (73 ^ (m + 1)) * (324 ^ (d - (m + 1))))
            (324 ^ d) h324)
        exact (Frac.eqv_iff_le_and_ge _ _).mpr
          ⟨Frac.le_trans (Frac.add_le_add l1 l2) hsame.1,
           Frac.le_trans hsame.2 (Frac.add_le_add r1 r2)⟩
    have hL := ((Frac.eqv_iff_le_and_ge _ _).mp (hCbEqv d (Nat.le_refl d))).1
    have hSqL := Frac.mul_le_mul hL hL
    let f (k : Nat) : Nat := binomPascal (2 * k) k * (73 ^ k) * (324 ^ (d - k))
    -- Note for `i ≤ d` and `k - i ≤ d`, `f i * f (k - i) ≤ cb i * cb (k - i) * 73^k * 324^{2d - k}`!
    have hConvBound : sumNat (d + 1) f * sumNat (d + 1) f ≤
        sumNat (2 * d + 1) (fun k => (4 ^ k) * (73 ^ k) * (324 ^ (2 * d - k))) := by
      -- Swap `∑_{i ≤ d} ∑_{j ≤ d} f i * f j` grouped by `k = i + j ≤ 2 * d`!
      let fPad (i : Nat) : Nat := if i ≤ d then f i else 0
      have hPadEq : sumNat (d + 1) f = sumNat (d + 1) fPad :=
        sumNat_congr (fun i hi => by dsimp only [fPad]; simp [show i ≤ d by omega])
      rw [hPadEq]
      -- `∑_{i ≤ d} fPad i * ∑_{j ≤ d} fPad j ≤ ∑_{k ≤ 2d} ∑_{i ≤ k} fPad i * fPad (k - i)`:
      have hSwap2 : ∀ N : Nat,
          sumNat (N + 1) (fun k => sumNat (k + 1) (fun i => fPad i * fPad (k - i))) =
          sumNat (N + 1) (fun i => fPad i * sumNat (N - i + 1) fPad) := by
        intro N; induction N with
        | zero => simp [sumNat]
        | succ r ihr =>
          rw [show sumNat (r + 2) (fun k => sumNat (k + 1) (fun i => fPad i * fPad (k - i))) =
                sumNat (r + 1) (fun k => sumNat (k + 1) (fun i => fPad i * fPad (k - i))) +
                sumNat (r + 2) (fun i => fPad i * fPad (r + 1 - i)) from rfl, ihr]
          rw [show sumNat (r + 2) (fun i => fPad i * fPad (r + 1 - i)) =
                sumNat (r + 1) (fun i => fPad i * fPad (r + 1 - i)) + fPad (r + 1) * fPad (r + 1 - (r + 1)) from rfl]
          rw [show sumNat (r + 2) (fun i => fPad i * sumNat (r + 1 - i + 1) fPad) =
                sumNat (r + 1) (fun i => fPad i * sumNat (r + 1 - i + 1) fPad) +
                fPad (r + 1) * sumNat (r + 1 - (r + 1) + 1) fPad from rfl]
          rw [Nat.sub_self]
          have hlast : fPad (r + 1) * fPad 0 = fPad (r + 1) * sumNat 1 fPad := by simp [sumNat]
          rw [← hlast, ← Nat.add_assoc, ← sumNat_add]
          congr 1; apply sumNat_congr; intro i hi
          have hsub : r + 1 - i = (r - i) + 1 := by omega
          rw [hsub]
          show fPad i * sumNat (r - i + 1) fPad + fPad i * fPad (r - i + 1) =
               fPad i * (sumNat (r - i + 1) fPad + fPad (r - i + 1))
          exact (Nat.mul_add _ _ _).symm
      have hSubLen : ∀ (a b : Nat) (h : Nat → Nat), a ≤ b → sumNat a h ≤ sumNat b h := by
        intro a b h hab; induction b with
        | zero =>
          have ha0 : a = 0 := by omega
          rw [ha0]; exact Nat.le_refl 0
        | succ b ihb =>
          by_cases he : a = b + 1
          · subst he; exact Nat.le_refl _
          · simp only [sumNat]; exact Nat.le_trans (ihb (by omega)) (Nat.le_add_right _ _)
      have hRect : sumNat (d + 1) fPad * sumNat (d + 1) fPad ≤
          sumNat (2 * d + 1) (fun k => sumNat (k + 1) (fun i => fPad i * fPad (k - i))) := by
        rw [hSwap2 (2 * d), ← sumNat_mul_right]
        calc sumNat (d + 1) (fun i => fPad i * sumNat (d + 1) fPad)
            ≤ sumNat (d + 1) (fun i => fPad i * sumNat (2 * d - i + 1) fPad) := by
              apply sumNat_le; intro i hi
              exact Nat.mul_le_mul_left _ (hSubLen (d + 1) (2 * d - i + 1) fPad (by omega))
          _ ≤ sumNat (2 * d + 1) (fun i => fPad i * sumNat (2 * d - i + 1) fPad) :=
              hSubLen (d + 1) (2 * d + 1) _ (by omega)
      refine Nat.le_trans hRect (sumNat_le ?_)
      intro k hk
      rw [← central_binom_conv_eq_pow4 k, ← sumNat_mul_right, ← sumNat_mul_right]
      apply sumNat_le; intro i hi
      dsimp only [fPad]
      by_cases h1 : i ≤ d
      · by_cases h2 : k - i ≤ d
        · simp only [h1, h2, ↓reduceIte]
          dsimp only [f]
          have h73 : 73 ^ i * 73 ^ (k - i) = 73 ^ k := by
            rw [← Nat.pow_add]; congr 1; omega
          have h324p : 324 ^ (d - i) * 324 ^ (d - (k - i)) = 324 ^ (2 * d - k) := by
            rw [← Nat.pow_add]; congr 1; omega
          have hEq :
              (binomPascal (2 * i) i * 73 ^ i * 324 ^ (d - i)) *
              (binomPascal (2 * (k - i)) (k - i) * 73 ^ (k - i) * 324 ^ (d - (k - i))) =
              binomPascal (2 * i) i * binomPascal (2 * (k - i)) (k - i) * 73 ^ k * 324 ^ (2 * d - k) := by
            calc (binomPascal (2 * i) i * 73 ^ i * 324 ^ (d - i)) *
                   (binomPascal (2 * (k - i)) (k - i) * 73 ^ (k - i) * 324 ^ (d - (k - i)))
                = binomPascal (2 * i) i * binomPascal (2 * (k - i)) (k - i) *
                  (73 ^ i * 73 ^ (k - i)) * (324 ^ (d - i) * 324 ^ (d - (k - i))) := by ac_rfl
              _ = binomPascal (2 * i) i * binomPascal (2 * (k - i)) (k - i) *
                  73 ^ k * 324 ^ (2 * d - k) := by rw [h73, h324p]
          rw [hEq]
          exact Nat.le_refl _
        · simp [h1, h2]
      · simp [h1]
    -- Telescoping geometric sum `8 * ∑_{k=0}^N (4 * 73)^k * 324^{N - k} = 8 * ∑_{k=0}^N 292^k * 324^{N - k} ≤ 81 * 324^N` (`324 - 292 = 32`, `324 * 8 / 32 = 81`)!
    have hGeom : ∀ N : Nat,
        8 * sumNat (N + 1) (fun k => (4 ^ k) * (73 ^ k) * (324 ^ (N - k))) ≤ 81 * (324 ^ N) := by
      -- Prove `32 * ∑_{k=0}^N 292^k * 324^{N - k} ≤ 324^{N + 1}` (`324^{N+1} - 292^{N+1}`) by induction on `N`!
      have hTel : ∀ N : Nat,
          32 * sumNat (N + 1) (fun k => (4 ^ k) * (73 ^ k) * (324 ^ (N - k))) + (4 ^ (N + 1)) * (73 ^ (N + 1)) =
          324 ^ (N + 1) := by
        intro N; induction N with
        | zero => simp [sumNat]
        | succ N ihN =>
          rw [show sumNat (N + 2) (fun k => (4 ^ k) * (73 ^ k) * (324 ^ (N + 1 - k))) =
                sumNat (N + 1) (fun k => (4 ^ k) * (73 ^ k) * (324 ^ (N + 1 - k))) +
                (4 ^ (N + 1)) * (73 ^ (N + 1)) * (324 ^ (N + 1 - (N + 1))) from rfl]
          have hPull : sumNat (N + 1) (fun k => (4 ^ k) * (73 ^ k) * (324 ^ (N + 1 - k))) =
              324 * sumNat (N + 1) (fun k => (4 ^ k) * (73 ^ k) * (324 ^ (N - k))) := by
            rw [← sumNat_mul_left]
            apply sumNat_congr; intro k hk
            have hsub : N + 1 - k = (N - k) + 1 := by omega
            rw [hsub, Nat.pow_succ]
            ac_rfl
          rw [hPull, Nat.sub_self, Nat.pow_zero, Nat.mul_one, Nat.mul_add]
          have h32_324 : 32 * (324 * sumNat (N + 1) (fun k => (4 ^ k) * (73 ^ k) * (324 ^ (N - k)))) =
              324 * (32 * sumNat (N + 1) (fun k => (4 ^ k) * (73 ^ k) * (324 ^ (N - k)))) := by ac_rfl
          have h292 : 32 * ((4 ^ (N + 1)) * (73 ^ (N + 1))) + (4 ^ (N + 2)) * (73 ^ (N + 2)) =
              324 * ((4 ^ (N + 1)) * (73 ^ (N + 1))) := by
            have p4 : 4 ^ (N + 2) = 4 ^ (N + 1) * 4 := Nat.pow_succ 4 (N + 1)
            have p73 : 73 ^ (N + 2) = 73 ^ (N + 1) * 73 := Nat.pow_succ 73 (N + 1)
            rw [p4, p73]
            have : (4 ^ (N + 1) * 4) * (73 ^ (N + 1) * 73) = (4 * 73) * ((4 ^ (N + 1)) * (73 ^ (N + 1))) := by ac_rfl
            rw [this]
            omega
          rw [h32_324, Nat.add_assoc, h292, ← Nat.mul_add, ihN]
          exact (@Nat.pow_succ' 324 (N + 1)).symm
      intro N
      have ht := hTel N
      have h324N : 324 ^ (N + 1) = 4 * (81 * (324 ^ N)) := by
        rw [Nat.pow_succ]
        have : (324 : Nat) = 4 * 81 := by decide
        conv => lhs; rhs; rw [this]
        ac_rfl
      have h32 : 32 * sumNat (N + 1) (fun k => (4 ^ k) * (73 ^ k) * (324 ^ (N - k))) =
          4 * (8 * sumNat (N + 1) (fun k => (4 ^ k) * (73 ^ k) * (324 ^ (N - k)))) := by
        have : (32 : Nat) = 4 * 8 := by decide
        conv => lhs; lhs; rw [this]
        ac_rfl
      omega
    have hRhs : Frac.ofDiv (sumNat (d + 1) f) (324 ^ d) * Frac.ofDiv (sumNat (d + 1) f) (324 ^ d) ≤
        Frac.ofDiv 81 8 := by
      have h8 : 0 < 8 := by decide
      simp only [Frac.ofDiv, h324, h8, ↓reduceDIte, Frac.le_def, Frac.mul_num, Frac.mul_den]
      have hpow2 : (324 ^ d) * (324 ^ d) = 324 ^ (2 * d) := by
        rw [← Nat.pow_add, Nat.two_mul]
      rw [hpow2]
      calc (sumNat (d + 1) f * sumNat (d + 1) f) * 8
          = 8 * (sumNat (d + 1) f * sumNat (d + 1) f) := Nat.mul_comm _ _
        _ ≤ 8 * sumNat (2 * d + 1) (fun k => (4 ^ k) * (73 ^ k) * (324 ^ (2 * d - k))) :=
            Nat.mul_le_mul_left 8 hConvBound
        _ ≤ 81 * (324 ^ (2 * d)) := hGeom (2 * d)
    exact Frac.le_trans hSqL hRhs
  -- Step 3: Prove for any binary `w` (`IsBinaryVec M w`) and any `d : Nat`:
  -- `Frac.ofDiv 1 (4^M) * sumBin1RowFrac M (fun j => expPoly d (Frac.ofDiv (73 * (ip M j w).natAbs^2) (81 * M))) ≤ cbSeries d`!
  have hOneRowMGF : ∀ (w : Vec), IsBinaryVec M w → ∀ d : Nat,
      Frac.ofDiv 1 (4 ^ M) *
        sumBin1RowFrac M (fun j => expPoly d (Frac.ofDiv (73 * (((ip M j w).natAbs) ^ 2)) (81 * M))) ≤
      cbSeries d := by
    intro w hBinW d
    have hRowAdd : ∀ (m : Nat) (F G : Vec → Frac),
        Frac.eqv (sumBin1RowFrac m (fun j => F j + G j)) (sumBin1RowFrac m F + sumBin1RowFrac m G) := by
      intro m; induction m with
      | zero => intros; rfl
      | succ m ihm =>
        intro F G; simp only [sumBin1RowFrac]
        have ⟨l0, r0⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ihm (fun j => F (updateAt j m 0)) (fun j => G (updateAt j m 0)))
        have ⟨lm, rm⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ihm (fun j => F (updateAt j m (-1))) (fun j => G (updateAt j m (-1))))
        have ⟨lp, rp⟩ := (Frac.eqv_iff_le_and_ge _ _).mp (ihm (fun j => F (updateAt j m 1)) (fun j => G (updateAt j m 1)))
        let f0 := sumBin1RowFrac m (fun j => F (updateAt j m 0))
        let g0 := sumBin1RowFrac m (fun j => G (updateAt j m 0))
        let fm := sumBin1RowFrac m (fun j => F (updateAt j m (-1)))
        let gm := sumBin1RowFrac m (fun j => G (updateAt j m (-1)))
        let fp := sumBin1RowFrac m (fun j => F (updateAt j m 1))
        let gp := sumBin1RowFrac m (fun j => G (updateAt j m 1))
        have hRearr : Frac.eqv ((f0 + g0) + (fm + gm) + (fp + gp) + (f0 + g0))
            ((f0 + fm + fp + f0) + (g0 + gm + gp + g0)) := by
          unfold Frac.eqv
          simp only [Frac.add_num, Frac.add_den, Nat.add_mul]
          ac_rfl
        have hr := (Frac.eqv_iff_le_and_ge _ _).mp hRearr
        exact (Frac.eqv_iff_le_and_ge _ _).mpr
          ⟨Frac.le_trans (Frac.add_le_add (Frac.add_le_add (Frac.add_le_add l0 lm) lp) l0) hr.1,
           Frac.le_trans hr.2 (Frac.add_le_add (Frac.add_le_add (Frac.add_le_add r0 rm) rp) r0)⟩
    induction d with
    | zero =>
      simp only [expPoly]
      have hConst1 : ∀ m, Frac.eqv (sumBin1RowFrac m (fun _ => (1 : Frac))) ((4 ^ m : Nat) : Frac) := by
        intro m; induction m with
        | zero => rfl
        | succ m ihm =>
          simp only [sumBin1RowFrac]
          unfold Frac.eqv at ihm ⊢
          let s := sumBin1RowFrac m (fun _ => (1 : Frac))
          have hs : s.num = (4 ^ m) * s.den := by
            change s.num * 1 = (4 ^ m) * s.den at ihm
            omega
          change (s + s + s + s).num * 1 = (4 ^ (m + 1)) * (s + s + s + s).den
          simp only [Frac.add_num, Frac.add_den, Nat.mul_one]
          rw [hs, Nat.pow_succ']
          have h4eq : ∀ x : Nat, x + x + x + x = 4 * x := fun x => by omega
          simp only [Nat.add_mul]
          have h1 : (4 ^ m * s.den) * s.den * s.den * s.den +
              (4 ^ m * s.den) * s.den * s.den * s.den +
              (4 ^ m * s.den) * (s.den * s.den) * s.den +
              (4 ^ m * s.den) * (s.den * s.den * s.den) =
              4 * ((4 ^ m) * (s.den * s.den * s.den * s.den)) := by
            have e1 : (4 ^ m * s.den) * (s.den * s.den) * s.den =
                (4 ^ m) * (s.den * s.den * s.den * s.den) := by ac_rfl
            have e2 : (4 ^ m * s.den) * (s.den * s.den * s.den) =
                (4 ^ m) * (s.den * s.den * s.den * s.den) := by ac_rfl
            have e0 : (4 ^ m * s.den) * s.den * s.den * s.den =
                (4 ^ m) * (s.den * s.den * s.den * s.den) := by ac_rfl
            rw [e0, e1, e2, h4eq]
          rw [h1]; ac_rfl
      have hc := ((Frac.eqv_iff_le_and_ge _ _).mp (hConst1 M)).1
      have hm := Frac.mul_le_mul (Frac.le_refl (Frac.ofDiv 1 (4 ^ M))) hc
      have h1 : Frac.ofDiv 1 (4 ^ M) * ((4 ^ M : Nat) : Frac) ≤ (1 : Frac) := by
        simp only [Frac.ofDiv, h4M, ↓reduceDIte, Frac.le_def, Frac.mul_num, Frac.mul_den,
                   Frac.one_num, Frac.one_den]
        exact Nat.le_of_eq (by ac_rfl)
      exact Frac.le_trans hm h1
    | succ k ihk =>
      simp only [expPoly]
      have hSplit := ((Frac.eqv_iff_le_and_ge _ _).mp
        (hRowAdd M (fun j => expPoly k (Frac.ofDiv (73 * (((ip M j w).natAbs) ^ 2)) (81 * M)))
          (fun j => (Frac.ofDiv (73 * (((ip M j w).natAbs) ^ 2)) (81 * M)) ^ (k + 1) *
                    Frac.ofDiv 1 (factNat (k + 1))))).1
      have hDist : ∀ x y : Frac, Frac.ofDiv 1 (4 ^ M) * (x + y) ≤
          Frac.ofDiv 1 (4 ^ M) * x + Frac.ofDiv 1 (4 ^ M) * y := by
        intro x y
        simp only [Frac.ofDiv, h4M, ↓reduceDIte, Frac.le_def, Frac.add_num, Frac.add_den,
                   Frac.mul_num, Frac.mul_den, Nat.one_mul, Nat.add_mul]
        exact Nat.le_of_eq (by ac_rfl)
      -- Bound the `(k + 1)`-st moment term using `bin1_row_even_moment_le`:
      let k1 := k + 1
      have hTermK1 : Frac.ofDiv 1 (4 ^ M) *
          sumBin1RowFrac M (fun j =>
            (Frac.ofDiv (73 * (((ip M j w).natAbs) ^ 2)) (81 * M)) ^ k1 *
            Frac.ofDiv 1 (factNat k1)) ≤
          (binomPascal (2 * k1) k1 : Frac) * ((Frac.ofDiv 73 324) ^ k1) := by
        let coeff : Frac := Frac.ofDiv (73 ^ k1) (((81 * M) ^ k1) * factNat k1)
        have hPoint : ∀ j : Vec,
            (Frac.ofDiv (73 * (((ip M j w).natAbs) ^ 2)) (81 * M)) ^ k1 * Frac.ofDiv 1 (factNat k1) ≤
            ((((ip M j w).natAbs) ^ (2 * k1) : Nat) : Frac) * coeff := by
          intro j
          dsimp only [coeff]
          have hfk1 : 0 < factNat k1 := factNat_pos' k1
          have hdenK1 : 0 < ((81 * M) ^ k1) * factNat k1 :=
            Nat.mul_pos (Nat.pow_pos h81M) hfk1
          rw [Frac.ofDiv_pow _ _ h81M k1]
          have h81Mk1 : 0 < (81 * M) ^ k1 := Nat.pow_pos h81M
          simp only [Frac.ofDiv, h81Mk1, hfk1, hdenK1, ↓reduceDIte, Frac.le_def,
                     Frac.mul_num, Frac.mul_den, Nat.mul_one, Nat.one_mul]
          rw [Nat.mul_pow, ← Nat.pow_mul, Nat.mul_comm (73 ^ k1)]
          exact Nat.le_refl _
        have h1 := hRowFracLe M _ _ hPoint
        have h2 := ((Frac.eqv_iff_le_and_ge _ _).mp
          (hRowFracMulR M (fun j => ((((ip M j w).natAbs) ^ (2 * k1) : Nat) : Frac)) coeff)).1
        have h3 := ((Frac.eqv_iff_le_and_ge _ _).mp
          (hRowNatToFrac M (fun j => ((ip M j w).natAbs) ^ (2 * k1)))).2
        have hMom := bin1_row_even_moment_le M w hBinW k1
        have hbf := binomPascal_mul_facts (2 * k1) k1 (by omega)
        have hsub : 2 * k1 - k1 = k1 := by omega
        rw [hsub] at hbf
        have hEnd : Frac.ofDiv 1 (4 ^ M) *
            (((sumBin1RowNat M (fun j => ((ip M j w).natAbs) ^ (2 * k1)) : Nat) : Frac) * coeff) ≤
            (binomPascal (2 * k1) k1 : Frac) * ((Frac.ofDiv 73 324) ^ k1) := by
          dsimp only [coeff]
          have hfk1 : 0 < factNat k1 := factNat_pos' k1
          have hdenK1 : 0 < ((81 * M) ^ k1) * factNat k1 := Nat.mul_pos (Nat.pow_pos h81M) hfk1
          have h324p : 0 < 324 := by decide
          rw [Frac.ofDiv_pow 73 324 h324p k1]
          have h324k1 : 0 < 324 ^ k1 := Nat.pow_pos h324p
          let S_ev := sumBin1RowNat M (fun j => ((ip M j w).natAbs) ^ (2 * k1))
          change Frac.ofDiv 1 (4 ^ M) *
              (((S_ev : Nat) : Frac) * Frac.ofDiv (73 ^ k1) (((81 * M) ^ k1) * factNat k1)) ≤
              (binomPascal (2 * k1) k1 : Frac) * Frac.ofDiv (73 ^ k1) (324 ^ k1)
          simp only [Frac.ofDiv, h4M, hdenK1, h324k1, ↓reduceDIte, Frac.le_def,
                     Frac.mul_num, Frac.mul_den, Nat.one_mul]
          have h324_eq : 324 ^ k1 = (4 ^ k1) * (81 ^ k1) := by
            have : (324 : Nat) = 4 * 81 := by decide
            rw [this, Nat.mul_pow]
          have h81M_eq : (81 * M) ^ k1 = (81 ^ k1) * (M ^ k1) := Nat.mul_pow 81 M k1
          rw [h324_eq, h81M_eq]
          have hmulK1 :
              (S_ev * (73 ^ k1)) * ((4 ^ k1) * (81 ^ k1)) * factNat k1 ≤
              ((binomPascal (2 * k1) k1 * (73 ^ k1)) *
                ((4 ^ M) * (((81 ^ k1) * (M ^ k1)) * factNat k1))) * factNat k1 := by
            calc (S_ev * (73 ^ k1)) * ((4 ^ k1) * (81 ^ k1)) * factNat k1
                = (S_ev * ((4 ^ k1) * factNat k1)) * ((73 ^ k1) * (81 ^ k1)) := by ac_rfl
              _ ≤ ((4 ^ M) * (factNat (2 * k1) * (M ^ k1))) * ((73 ^ k1) * (81 ^ k1)) :=
                  Nat.mul_le_mul_right _ hMom
              _ = ((4 ^ M) * ((binomPascal (2 * k1) k1 * factNat k1 * factNat k1) * (M ^ k1))) *
                  ((73 ^ k1) * (81 ^ k1)) := by rw [← hbf]
              _ = ((binomPascal (2 * k1) k1 * (73 ^ k1)) *
                  ((4 ^ M) * (((81 ^ k1) * (M ^ k1)) * factNat k1))) * factNat k1 := by ac_rfl
          exact Nat.le_of_mul_le_mul_right hmulK1 hfk1
        exact Frac.le_trans
          (Frac.mul_le_mul (Frac.le_refl _) (Frac.le_trans h1 (Frac.le_trans h2 (Frac.mul_le_mul h3 (Frac.le_refl _)))))
          hEnd
      exact Frac.le_trans
        (Frac.mul_le_mul (Frac.le_refl _) hSplit)
        (Frac.le_trans (hDist _ _) (Frac.add_le_add ihk hTermK1))
  -- Step 4: Factor the `R`-row matrix MGF across independent rows via `expPoly_add_and_mul_bounds.1`:
  let sqNatMat (r : Nat) (J : Mat) (w : Vec) : Nat :=
    sumNat r (fun k => ((ip M (J k) w).natAbs) ^ 2)
  have hSqNatCast : ∀ (r : Nat) (J : Mat) (w : Vec),
      ((sqNatMat r J w : Nat) : Int) = sq r (fun k => ip M (J k) w) := by
    intro r J w; induction r with
    | zero => rfl
    | succ r ihr =>
      dsimp only [sqNatMat] at ihr ⊢
      unfold sq at ihr ⊢
      simp only [sumNat, sumR, Int.natCast_add, ihr]
      congr 1
      have hsqAbs : ∀ x : Int, ((x.natAbs ^ 2 : Nat) : Int) = x * x := by
        intro x
        rw [Nat.pow_two, Int.natCast_mul]
        rcases Int.natAbs_eq x with hx | hx
        · rw [← hx]
        · have : ((x.natAbs : Int)) = -x := by omega
          rw [this, Int.neg_mul_neg]
      exact hsqAbs (ip M (J r) w)
  have hMatMGF : ∀ (Deg : Nat) (w : Vec), IsBinaryVec M w → ∀ r : Nat,
      Frac.ofDiv 1 (4 ^ (r * M)) *
        sumBin1MatFrac M r (fun J => expPoly Deg (Frac.ofDiv (73 * sqNatMat r J w) (81 * M))) ≤
      (cbSeries Deg) ^ r := by
    intro Deg w hBinW r
    induction r with
    | zero =>
      simp only [Nat.zero_mul, Nat.pow_zero, sumBin1MatFrac, sqNatMat, sumNat, Nat.mul_zero]
      have hExp0 : ∀ d, Frac.eqv (expPoly d (Frac.ofDiv 0 (81 * M))) (1 : Frac) := by
        intro d; induction d with
        | zero => rfl
        | succ d ihd =>
          simp only [expPoly]
          have h0pow : ((Frac.ofDiv 0 (81 * M)) ^ (d + 1)).num = 0 := by
            rw [Frac.ofDiv_pow 0 (81 * M) h81M (d + 1)]
            have h81Md : 0 < (81 * M) ^ (d + 1) := Nat.pow_pos h81M
            simp only [Frac.ofDiv, h81Md, ↓reduceDIte]
            exact Nat.zero_pow (by omega)
          unfold Frac.eqv at ihd ⊢
          let prev := expPoly d (Frac.ofDiv 0 (81 * M))
          let zt := (Frac.ofDiv 0 (81 * M)) ^ (d + 1) * Frac.ofDiv 1 (factNat (d + 1))
          have hzt0 : zt.num = 0 := by
            show ((Frac.ofDiv 0 (81 * M)) ^ (d + 1)).num * (Frac.ofDiv 1 (factNat (d + 1))).num = 0
            rw [h0pow, Nat.zero_mul]
          have hp1 : prev.num = prev.den := by
            simp only [Frac.one_num, Frac.one_den, Nat.mul_one, Nat.one_mul] at ihd
            exact ihd
          change (prev + zt).num * (1 : Frac).den = (1 : Frac).num * (prev + zt).den
          simp only [Frac.add_num, Frac.add_den, Frac.one_num, Frac.one_den, hzt0,
                     Nat.zero_mul, Nat.add_zero, Nat.mul_one, Nat.one_mul, hp1]
      have h1 := ((Frac.eqv_iff_le_and_ge _ _).mp (hExp0 Deg)).1
      have h2 := Frac.mul_le_mul (Frac.le_refl (Frac.ofDiv 1 1)) h1
      have h3 : Frac.ofDiv 1 1 * (1 : Frac) ≤ (1 : Frac) := by decide
      exact Frac.le_trans h2 h3
    | succ r ihr =>
      simp only [sumBin1MatFrac]
      have hSqStep : ∀ (row : Vec) (J : Mat),
          sqNatMat (r + 1) (updateRow J r row) w =
          sqNatMat r J w + ((ip M row w).natAbs) ^ 2 := by
        intro row J
        dsimp only [sqNatMat]
        simp only [sumNat, updateRow, ↓reduceIte]
        congr 1
        apply sumNat_congr; intro k hk
        simp [show k ≠ r by omega]
      have hExpStep : ∀ (row : Vec) (J : Mat),
          expPoly Deg (Frac.ofDiv (73 * sqNatMat (r + 1) (updateRow J r row) w) (81 * M)) ≤
          expPoly Deg (Frac.ofDiv (73 * sqNatMat r J w) (81 * M)) *
          expPoly Deg (Frac.ofDiv (73 * (((ip M row w).natAbs) ^ 2)) (81 * M)) := by
        intro row J
        rw [hSqStep, Nat.mul_add]
        have hSame := ((Frac.eqv_iff_le_and_ge _ _).mp
          (Frac.ofDiv_add_same_den (73 * sqNatMat r J w) (73 * (((ip M row w).natAbs) ^ 2)) (81 * M) h81M)).2
        exact Frac.le_trans (expPoly_mono Deg hSame)
          (expPoly_add_and_mul_bounds Deg 0 0 _ _).1
      have hMatMulR : ∀ (m : Nat) (F : Mat → Frac) (c : Frac),
          sumBin1MatFrac M m (fun J => F J * c) ≤ sumBin1MatFrac M m F * c := by
        intro m; induction m with
        | zero => intros; exact Frac.le_refl _
        | succ m ihm =>
          intro F c; simp only [sumBin1MatFrac]
          have h1 := hRowFracLe M _ _ (fun row => ihm (fun J => F (updateRow J m row)) c)
          exact Frac.le_trans h1 ((Frac.eqv_iff_le_and_ge _ _).mp (hRowFracMulR M _ c)).1
      have hInner : ∀ row : Vec,
          sumBin1MatFrac M r (fun J => expPoly Deg (Frac.ofDiv (73 * sqNatMat (r + 1) (updateRow J r row) w) (81 * M))) ≤
          sumBin1MatFrac M r (fun J => expPoly Deg (Frac.ofDiv (73 * sqNatMat r J w) (81 * M))) *
          expPoly Deg (Frac.ofDiv (73 * (((ip M row w).natAbs) ^ 2)) (81 * M)) := by
        intro row
        exact Frac.le_trans (hMatFracLe r _ _ (hExpStep row))
          (hMatMulR r _ _)
      let matSum := sumBin1MatFrac M r (fun J => expPoly Deg (Frac.ofDiv (73 * sqNatMat r J w) (81 * M)))
      let rowSum := sumBin1RowFrac M (fun row => expPoly Deg (Frac.ofDiv (73 * (((ip M row w).natAbs) ^ 2)) (81 * M)))
      have hRowMulL : ∀ (c : Frac) (F : Vec → Frac),
          sumBin1RowFrac M (fun row => c * F row) ≤ c * sumBin1RowFrac M F := by
        intro c F
        have hComm1 : sumBin1RowFrac M (fun row => c * F row) ≤ sumBin1RowFrac M (fun row => F row * c) :=
          hRowFracLe M _ _ (fun row => by
            rw [Frac.le_def]; simp only [Frac.mul_num, Frac.mul_den]; exact Nat.le_of_eq (by ac_rfl))
        have h2 := ((Frac.eqv_iff_le_and_ge _ _).mp (hRowFracMulR M F c)).1
        have hComm2 : sumBin1RowFrac M F * c ≤ c * sumBin1RowFrac M F := by
          rw [Frac.le_def]; simp only [Frac.mul_num, Frac.mul_den]; exact Nat.le_of_eq (by ac_rfl)
        exact Frac.le_trans hComm1 (Frac.le_trans h2 hComm2)
      have hComb1 := Frac.le_trans (hRowFracLe M _ _ hInner) (hRowMulL matSum _)
      have h4rM : 0 < 4 ^ (r * M) := Nat.pow_pos (by decide)
      have h4r1M : 0 < 4 ^ ((r + 1) * M) := Nat.pow_pos (by decide)
      have hSplitDen : Frac.ofDiv 1 (4 ^ ((r + 1) * M)) * (matSum * rowSum) ≤
          (Frac.ofDiv 1 (4 ^ (r * M)) * matSum) * (Frac.ofDiv 1 (4 ^ M) * rowSum) := by
        simp only [Frac.ofDiv, h4rM, h4M, h4r1M, ↓reduceDIte, Frac.le_def,
                   Frac.mul_num, Frac.mul_den]
        have hpow : 4 ^ ((r + 1) * M) = (4 ^ (r * M)) * (4 ^ M) := by
          rw [Nat.add_mul, Nat.one_mul, Nat.pow_add]
        rw [hpow]
        exact Nat.le_of_eq (by ac_rfl)
      have hProd := Frac.mul_le_mul ihr (hOneRowMGF w hBinW Deg)
      exact Frac.le_trans (Frac.mul_le_mul (Frac.le_refl _) hComb1)
        (Frac.le_trans hSplitDen hProd)
  -- Step 5: Assemble the 1-column Markov bound at `r = 256 = 2 * 128`!
  have hColBound : ∀ a, a < 256 →
      Frac.ofDiv (countBin1ColFail 256 M bProj (W a)) (4 ^ (256 * M)) ≤
        ((Frac.ofDiv 81 8) ^ 128) * ((Frac.ofDiv 252 685) ^ 1168) := by
    suffices hColGen : ∀ (Deg : Nat) (T_low : Frac),
        (∀ w : Vec, IsBinaryVec M w →
          Frac.ofDiv 1 (4 ^ (256 * M)) *
            sumBin1MatFrac M 256 (fun J => expPoly Deg (Frac.ofDiv (73 * sqNatMat 256 J w) (81 * M))) ≤
          (cbSeries Deg) ^ 256) →
        T_low ≤ expPoly Deg (1168 : Frac) →
        Frac.eqv (T_low * ((Frac.ofDiv 252 685) ^ 1168)) (1 : Frac) →
        ∀ a, a < 256 →
          Frac.ofDiv (countBin1ColFail 256 M bProj (W a)) (4 ^ (256 * M)) ≤
            ((Frac.ofDiv 81 8) ^ 128) * ((Frac.ofDiv 252 685) ^ 1168) by
      refine hColGen D ((Frac.ofDiv 685 252) ^ 1168)
        (fun w hw => hMatMGF D w hw 256)
        (Frac.le_trans (Frac.pow_le_pow expPoly_seven_one_ge 1168) (expPoly_one_pow_le 7 1168))
        ?_
      rw [Frac.ofDiv_pow 685 252 (by decide) 1168, Frac.ofDiv_pow 252 685 (by decide) 1168]
      have h252p : 0 < 252 ^ 1168 := Nat.pow_pos (by decide)
      have h685p : 0 < 685 ^ 1168 := Nat.pow_pos (by decide)
      unfold Frac.eqv Frac.ofDiv
      simp only [h252p, h685p, ↓reduceDIte, Frac.mul_num, Frac.mul_den, Frac.one_num, Frac.one_den,
                 Nat.one_mul, Nat.mul_comm]
    intro Deg T_low hMat256 hT_le_Exp hT_inv_eqv a ha
    let w := W a
    -- Pointwise Markov: `(if fail then 1 else 0 : Frac) * T_low ≤ expPoly Deg (73 * sqNatMat 256 J w / (81 * M))`!
    have hMarkovPt : ∀ J : Mat,
        (((if decide (bProj * bProj < sq 256 (fun r => ip M (J r) w)) then 1 else 0 : Nat) : Frac) * T_low) ≤
        expPoly Deg (Frac.ofDiv (73 * sqNatMat 256 J w) (81 * M)) := by
      intro J
      by_cases hFail : bProj * bProj < sq 256 (fun r => ip M (J r) w)
      · simp only [decide_eq_true hFail, ↓reduceIte]
        have h1L : ((1 : Nat) : Frac) * T_low ≤ T_low := by
          rw [Frac.le_def]; simp only [Frac.mul_num, Frac.mul_den]; exact Nat.le_of_eq (by ac_rfl)
        have hSqGe : 1296 * M ≤ sqNatMat 256 J w := by
          have hi : 1296 * (M : Int) ≤ ((sqNatMat 256 J w : Nat) : Int) := by
            rw [hSqNatCast]; omega
          omega
        have h1168 : (1168 : Frac) ≤ Frac.ofDiv (73 * sqNatMat 256 J w) (81 * M) := by
          simp only [Frac.ofDiv, h81M, ↓reduceDIte, Frac.le_def]
          show 1168 * (81 * M) ≤ (73 * sqNatMat 256 J w) * 1
          rw [Nat.mul_one]
          have h73 : 1168 * (81 * M) = 73 * (1296 * M) := by omega
          rw [h73]
          exact Nat.mul_le_mul_left 73 hSqGe
        exact Frac.le_trans h1L (Frac.le_trans hT_le_Exp (expPoly_mono Deg h1168))
      · simp only [decide_eq_false hFail]
        rw [Frac.le_def]
        simp [Frac.mul_num]
    have hMatMulR256 : ∀ (F : Mat → Frac) (c : Frac),
        Frac.eqv (sumBin1MatFrac M 256 (fun J => F J * c)) (sumBin1MatFrac M 256 F * c) := by
      have hgen : ∀ (r : Nat) (F : Mat → Frac) (c : Frac),
          Frac.eqv (sumBin1MatFrac M r (fun J => F J * c)) (sumBin1MatFrac M r F * c) := by
        intro r; induction r with
        | zero => intros; rfl
        | succ r ihr =>
          intro F c; simp only [sumBin1MatFrac]
          have l1 := hRowFracLe M _ _ (fun row => ((Frac.eqv_iff_le_and_ge _ _).mp (ihr (fun J => F (updateRow J r row)) c)).1)
          have r1 := hRowFracLe M _ _ (fun row => ((Frac.eqv_iff_le_and_ge _ _).mp (ihr (fun J => F (updateRow J r row)) c)).2)
          have ⟨l2, r2⟩ := (Frac.eqv_iff_le_and_ge _ _).mp
            (hRowFracMulR M (fun row => sumBin1MatFrac M r (fun J => F (updateRow J r row))) c)
          exact (Frac.eqv_iff_le_and_ge _ _).mpr ⟨Frac.le_trans l1 l2, Frac.le_trans r2 r1⟩
      exact hgen 256
    have hNatCastCount : Frac.eqv ((countBin1ColFail 256 M bProj w : Nat) : Frac)
        (sumBin1MatFrac M 256 (fun J =>
          ((if decide (bProj * bProj < sq 256 (fun r => ip M (J r) w)) then 1 else 0 : Nat) : Frac))) :=
      hMatNatToFrac 256 _
    have hSumFailT : ((countBin1ColFail 256 M bProj w : Nat) : Frac) * T_low ≤
        sumBin1MatFrac M 256 (fun J => expPoly Deg (Frac.ofDiv (73 * sqNatMat 256 J w) (81 * M))) := by
      let failF : Mat → Frac := fun J =>
        ((if decide (bProj * bProj < sq 256 (fun r => ip M (J r) w)) then 1 else 0 : Nat) : Frac)
      have l1 := Frac.mul_le_mul ((Frac.eqv_iff_le_and_ge _ _).mp hNatCastCount).1 (Frac.le_refl T_low)
      have l2 := ((Frac.eqv_iff_le_and_ge _ _).mp (hMatMulR256 failF T_low)).2
      exact Frac.le_trans l1 (Frac.le_trans l2 (hMatFracLe 256 _ _ hMarkovPt))
    have h4_256M : 0 < 4 ^ (256 * M) := Nat.pow_pos (by decide)
    have hProbT : Frac.ofDiv (countBin1ColFail 256 M bProj w) (4 ^ (256 * M)) * T_low ≤
        (Frac.ofDiv 81 8) ^ 128 := by
      have h1 : Frac.ofDiv (countBin1ColFail 256 M bProj w) (4 ^ (256 * M)) * T_low ≤
          Frac.ofDiv 1 (4 ^ (256 * M)) * (((countBin1ColFail 256 M bProj w : Nat) : Frac) * T_low) := by
        simp only [Frac.ofDiv, h4_256M, ↓reduceDIte, Frac.le_def, Frac.mul_num, Frac.mul_den]
        exact Nat.le_of_eq (by ac_rfl)
      have h2 := Frac.mul_le_mul (Frac.le_refl (Frac.ofDiv 1 (4 ^ (256 * M)))) hSumFailT
      have h3 := hMat256 w (hBin a ha)
      have hPow256 : (cbSeries Deg) ^ 256 ≤ (Frac.ofDiv 81 8) ^ 128 := by
        let cb := cbSeries Deg
        have hsqPow : ∀ n : Nat, cb ^ (2 * n) ≤ (cb * cb) ^ n := by
          intro n; induction n with
          | zero => exact Frac.le_refl _
          | succ n ihn =>
            have h2n : 2 * (n + 1) = 2 * n + 1 + 1 := by omega
            rw [h2n]
            change (cb ^ (2 * n) * cb) * cb ≤ ((cb * cb) ^ n) * (cb * cb)
            have hAssoc : (cb ^ (2 * n) * cb) * cb ≤ cb ^ (2 * n) * (cb * cb) := by
              rw [Frac.le_def]
              simp only [Frac.mul_num, Frac.mul_den]
              exact Nat.le_of_eq (by ac_rfl)
            exact Frac.le_trans hAssoc (Frac.mul_le_mul ihn (Frac.le_refl _))
        exact Frac.le_trans (hsqPow 128) (Frac.pow_le_pow (hCbSqLe Deg) 128)
      exact Frac.le_trans h1 (Frac.le_trans h2 (Frac.le_trans h3 hPow256))
    have hMulInv := Frac.mul_le_mul hProbT (Frac.le_refl ((Frac.ofDiv 252 685) ^ 1168))
    have hCancel : Frac.ofDiv (countBin1ColFail 256 M bProj w) (4 ^ (256 * M)) ≤
        (Frac.ofDiv (countBin1ColFail 256 M bProj w) (4 ^ (256 * M)) * T_low) *
        ((Frac.ofDiv 252 685) ^ 1168) := by
      let P := Frac.ofDiv (countBin1ColFail 256 M bProj w) (4 ^ (256 * M))
      let T_inv := (Frac.ofDiv 252 685) ^ 1168
      have h1 : P ≤ P * (1 : Frac) := by
        rw [Frac.le_def]
        simp only [Frac.mul_num, Frac.mul_den, Frac.one_num, Frac.one_den, Nat.mul_one]
        exact Nat.le_refl _
      have h2 : P * (1 : Frac) ≤ P * (T_low * T_inv) :=
        Frac.mul_le_mul (Frac.le_refl P) ((Frac.eqv_iff_le_and_ge _ _).mp hT_inv_eqv).2
      have h3 : P * (T_low * T_inv) ≤ (P * T_low) * T_inv := by
        rw [Frac.le_def]; simp only [Frac.mul_num, Frac.mul_den]; exact Nat.le_of_eq (by ac_rfl)
      exact Frac.le_trans h1 (Frac.le_trans h2 h3)
    exact Frac.le_trans hCancel hMulInv
  refine ⟨hColBound, ?_⟩
  -- Step 6: Union bound `countBin1AnyColFail 256 256 M bProj W ≤ ∑_{a < 256} countBin1ColFail 256 M bProj (W a)`!
  have hUnionNat : countBin1AnyColFail 256 256 M bProj W ≤
      sumNat 256 (fun a => countBin1ColFail 256 M bProj (W a)) := by
    unfold countBin1AnyColFail countBin1ColFail
    -- Swap `sumNat 256` inside `sumBin1MatNat M 256` and check pointwise `≤`!
    have hMatLe : ∀ (r : Nat) (F G : Mat → Nat), (∀ J, F J ≤ G J) →
        sumBin1MatNat M r F ≤ sumBin1MatNat M r G := by
      intro r; induction r with
      | zero => intro F G h; exact h _
      | succ r ihr =>
        intro F G h; simp only [sumBin1MatNat]
        have hRowLe : ∀ (m : Nat) (A B : Vec → Nat), (∀ j, A j ≤ B j) → sumBin1RowNat m A ≤ sumBin1RowNat m B := by
          intro m; induction m with
          | zero => intro A B h2; exact h2 _
          | succ m ihm =>
            intro A B h2; simp only [sumBin1RowNat]
            have s0 := ihm (fun j => A (updateAt j m 0)) (fun j => B (updateAt j m 0)) (fun _ => h2 _)
            have sm := ihm (fun j => A (updateAt j m (-1))) (fun j => B (updateAt j m (-1))) (fun _ => h2 _)
            have sp := ihm (fun j => A (updateAt j m 1)) (fun j => B (updateAt j m 1)) (fun _ => h2 _)
            omega
        exact hRowLe M _ _ (fun _ => ihr _ _ (fun _ => h _))
    have hMatSwap : ∀ (k : Nat),
        sumBin1MatNat M 256 (fun J => sumNat k (fun a =>
          if decide (bProj * bProj < sq 256 (fun r => ip M (J r) (W a))) then 1 else 0)) =
        sumNat k (fun a => sumBin1MatNat M 256 (fun J =>
          if decide (bProj * bProj < sq 256 (fun r => ip M (J r) (W a))) then 1 else 0)) := by
      have hMatAdd : ∀ (r : Nat) (F G : Mat → Nat),
          sumBin1MatNat M r (fun J => F J + G J) = sumBin1MatNat M r F + sumBin1MatNat M r G := by
        intro r; induction r with
        | zero => intros; rfl
        | succ r ihr =>
          intro F G; simp only [sumBin1MatNat]
          have hRowCongr : ∀ (m : Nat) (A B : Vec → Nat), (∀ j, A j = B j) → sumBin1RowNat m A = sumBin1RowNat m B := by
            intro m; induction m with
            | zero => intro A B h; exact h _
            | succ m ihm =>
              intro A B h; simp only [sumBin1RowNat]
              rw [ihm _ _ (fun _ => h _), ihm _ _ (fun _ => h _), ihm _ _ (fun _ => h _)]
          have hRowAddN : ∀ (m : Nat) (A B : Vec → Nat),
              sumBin1RowNat m (fun j => A j + B j) = sumBin1RowNat m A + sumBin1RowNat m B := by
            intro m; induction m with
            | zero => intros; rfl
            | succ m ihm => intros; simp only [sumBin1RowNat, ihm]; omega
          rw [hRowCongr M _ _ (fun row => ihr _ _), hRowAddN]
      intro k; induction k with
      | zero =>
        have h0 : ∀ r, sumBin1MatNat M r (fun _ => 0) = 0 := by
          intro r; induction r with
          | zero => rfl
          | succ r ihr =>
            simp only [sumBin1MatNat]
            have hRow0 : ∀ m, sumBin1RowNat m (fun _ => 0) = 0 := by
              intro m; induction m <;> simp_all [sumBin1RowNat]
            have hRowCongr : ∀ (m : Nat) (A B : Vec → Nat), (∀ j, A j = B j) → sumBin1RowNat m A = sumBin1RowNat m B := by
              intro m; induction m with
              | zero => intro A B h; exact h _
              | succ m ihm =>
                intro A B h; simp only [sumBin1RowNat]
                rw [ihm _ _ (fun _ => h _), ihm _ _ (fun _ => h _), ihm _ _ (fun _ => h _)]
            rw [hRowCongr M _ _ (fun _ => ihr), hRow0]
        exact h0 256
      | succ k ihk =>
        simp only [sumNat, hMatAdd, ihk]
    rw [← hMatSwap 256]
    apply hMatLe 256; intro J
    by_cases hall : allRangeBool 256 (fun a => decide (sq 256 (fun r => ip M (J r) (W a)) ≤ bProj * bProj)) = true
    · simp [hall]
    · have hfalse : allRangeBool 256 (fun a => decide (sq 256 (fun r => ip M (J r) (W a)) ≤ bProj * bProj)) = false := by
        cases h : allRangeBool 256 (fun a => decide (sq 256 (fun r => ip M (J r) (W a)) ≤ bProj * bProj)) <;> simp_all
      simp only [hfalse]
      -- Some `a < 256` fails `sq ≤ bProj^2`!
      have hex : ∃ a, a < 256 ∧ bProj * bProj < sq 256 (fun r => ip M (J r) (W a)) := by
        apply Classical.byContradiction
        intro hno
        apply hall
        rw [allRangeBool_eq_true_iff]
        intro a ha
        apply decide_eq_true
        by_cases hle : sq 256 (fun r => ip M (J r) (W a)) ≤ bProj * bProj
        · exact hle
        · exact False.elim (hno ⟨a, ha, by omega⟩)
      obtain ⟨a0, ha0, hgt0⟩ := hex
      have hInSum : ∀ (n : Nat) (g : Nat → Nat), a0 < n → g a0 ≤ sumNat n g := by
        intro n g; induction n with
        | zero => intro h; omega
        | succ n ihn =>
          intro h; simp only [sumNat]
          by_cases he : a0 = n
          · subst he; omega
          · exact Nat.le_trans (ihn (by omega)) (Nat.le_add_right _ _)
      have h1 := hInSum 256 (fun a => if decide (bProj * bProj < sq 256 (fun r => ip M (J r) (W a))) then 1 else 0) ha0
      simp only [decide_eq_true hgt0, ↓reduceIte] at h1
      exact h1
  have h4_256M : 0 < 4 ^ (256 * M) := Nat.pow_pos (by decide)
  have hUnionBound : ∀ Bcol : Frac,
      (∀ a, a < 256 → Frac.ofDiv (countBin1ColFail 256 M bProj (W a)) (4 ^ (256 * M)) ≤ Bcol) →
      Frac.ofDiv (countBin1AnyColFail 256 256 M bProj W) (4 ^ (256 * M)) ≤ (256 : Frac) * Bcol := by
    intro Bcol hCol
    have hEachColNat : ∀ a < 256,
        countBin1ColFail 256 M bProj (W a) * Bcol.den ≤ Bcol.num * (4 ^ (256 * M)) := by
      intro a ha
      have hc := hCol a ha
      simp only [Frac.ofDiv, h4_256M, ↓reduceDIte, Frac.le_def] at hc
      exact hc
    simp only [Frac.ofDiv, h4_256M, ↓reduceDIte, Frac.le_def]
    show countBin1AnyColFail 256 256 M bProj W * (1 * Bcol.den) ≤
         (256 * Bcol.num) * (4 ^ (256 * M))
    rw [Nat.one_mul]
    calc countBin1AnyColFail 256 256 M bProj W * Bcol.den
        ≤ sumNat 256 (fun a => countBin1ColFail 256 M bProj (W a)) * Bcol.den :=
          Nat.mul_le_mul_right _ hUnionNat
      _ = sumNat 256 (fun a => countBin1ColFail 256 M bProj (W a) * Bcol.den) :=
          (sumNat_mul_right 256 Bcol.den _).symm
      _ ≤ sumNat 256 (fun _ => Bcol.num * (4 ^ (256 * M))) := sumNat_le hEachColNat
      _ = (256 * Bcol.num) * (4 ^ (256 * M)) := by
          rw [sumNat_const]; ac_rfl
  have hSum256 := hUnionBound (((Frac.ofDiv 81 8) ^ 128) * ((Frac.ofDiv 252 685) ^ 1168)) hColBound
  have hCert : (256 : Frac) * (((Frac.ofDiv 81 8) ^ 128) * ((Frac.ofDiv 252 685) ^ 1168)) <
      Frac.twoNeg 1249 := by
    rw [Frac.ofDiv_pow 81 8 (by decide) 128, Frac.ofDiv_pow 252 685 (by decide) 1168]
    have h8_128 : 0 < 8 ^ 128 := Nat.pow_pos (by decide)
    have h685_1168 : 0 < 685 ^ 1168 := Nat.pow_pos (by decide)
    have h256num : (256 : Frac).num = 256 := rfl
    have h256den : (256 : Frac).den = 1 := rfl
    simp only [Frac.ofDiv, h8_128, h685_1168, ↓reduceDIte, Frac.twoNeg, Frac.lt_def,
               Frac.mul_num, Frac.mul_den, h256num, h256den, Nat.one_mul]
    rw [← fastPowNat_eq 81 12 128 (by decide),
        ← fastPowNat_eq 252 12 1168 (by decide),
        ← fastPowNat_eq 2 12 1249 (by decide),
        ← fastPowNat_eq 8 12 128 (by decide),
        ← fastPowNat_eq 685 12 1168 (by decide)]
    decide +kernel
  exact Frac.lt_of_le_of_lt hSum256 hCert

/-! ## 3. Discrete-Gaussian Lyubashevsky Rejection-Sampling Distribution & `< 2^{-100}` Tail (`05_closure.tex`) -/

/-- Coordinatewise vector difference `z - v`. -/
def subVec (z v : Vec) : Vec :=
  fun i => z i - v i

/-- Squared Euclidean norm `‖z‖_2^2` on `[0, n)` as `Nat`. -/
def sqNatVec (n : Nat) (z : Vec) : Nat :=
  sumNat n (fun i => ((z i).natAbs) ^ 2)

/-- Lyubashevsky rejection-sampling acceptance probability `min(1, rho(z) / (M_rej * rho(z - v)))`. -/
def lyubashevskyAcceptProb (rho : Vec → Frac) (mRej : Frac) (z v : Vec) : Frac :=
  Frac.minFrac (1 : Frac) (Frac.divFrac (rho z) (mRej * rho (subVec z v)))

/-- Joint probability `(rho(z - v) / Z_sigma) * min(1, rho(z) / (M_rej * rho(z - v)))`
    of drawing `y = z - v` from `D_sigma` and accepting response `z = y + v`. -/
def lyubashevskyJointAcceptProb (rho : Vec → Frac) (zSigma mRej : Frac) (z v : Vec) : Frac :=
  Frac.divFrac (rho (subVec z v)) zSigma * lyubashevskyAcceptProb rho mRej z v

/-- Concrete strictly positive rational discrete-Gaussian weight proxy
    `1 / expPoly deg (‖z‖_2^2 / (2 * sigmaSq))` (`0 < sigmaSq`). -/
def concreteDiscreteGaussianRho (n sigmaSq deg : Nat) (z : Vec) : Frac :=
  Frac.divFrac (1 : Frac) (expPoly deg (Frac.ofDiv (sqNatVec n z) (2 * sigmaSq)))

theorem concreteDiscreteGaussianRho_pos (n sigmaSq deg : Nat) (z : Vec) :
    0 < (concreteDiscreteGaussianRho n sigmaSq deg z).num := by
  have hExpPos : ∀ d (t : Frac), 0 < (expPoly d t).num := by
    intro d t; induction d with
    | zero => exact Nat.one_pos
    | succ d ih =>
      simp only [expPoly]
      dsimp only [HAdd.hAdd, Add.add]
      have hden : 0 < ((t ^ (d + 1)) * Frac.ofDiv 1 (factNat (d + 1))).den :=
        ((t ^ (d + 1)) * Frac.ofDiv 1 (factNat (d + 1))).pos
      exact Nat.add_pos_left (Nat.mul_pos ih hden) _
  unfold concreteDiscreteGaussianRho Frac.divFrac
  have hp := hExpPos deg (Frac.ofDiv (sqNatVec n z) (2 * sigmaSq))
  simp only [hp, ↓reduceDIte]
  exact Nat.mul_pos Nat.one_pos (expPoly deg (Frac.ofDiv (sqNatVec n z) (2 * sigmaSq))).pos

/-- Finite weighted response distribution `(y, wt)` satisfying `σ`-sub-Gaussian even dot-product
    moments `E[|⟨y, v⟩|^{2k}] ≤ ((2k)! / (2^k k!)) * (σ^2 ‖v‖_2^2)^k` up to degree `2 * 120 = 240`. -/
def IsSubGaussianDotLaw (supp : List (Vec × Nat)) (n : Nat) (v : Vec) (sigma : Nat) : Prop :=
  let Z := listSumNat (supp.map Prod.snd)
  0 < Z ∧
  ∀ k, k ≤ 120 →
    listSumNat (supp.map (fun yw => yw.2 * (((ip n yw.1 v).natAbs) ^ (2 * k)))) *
      ((2 ^ k) * factNat k) ≤
    Z * (factNat (2 * k) * (((sigma * sigma) * sqNatVec n v) ^ k))

/-- Concrete producer: on `Bin_1^n` (`4^n` outcomes of weight `1`, coordinate variance `σ^2 = 1/2 ≤ 1`),
    every binary shift `v ∈ {0, 1}^n` (`‖v‖_2^2 ≥ 1` or arbitrary `IsBinaryVec n v`) satisfies the
    exact sub-Gaussian even-moment inequality at `sigma = 1` when `n ≤ sqNatVec n v` (`v = 1^n`)! -/
theorem bin1_allOnes_subGaussian_moments_inhabited (n : Nat) :
    let v : Vec := fun _ => 1
    IsBinaryVec n v ∧
    ∀ k, k ≤ 120 →
      sumBin1RowNat n (fun y => ((ip n y v).natAbs) ^ (2 * k)) * ((2 ^ k) * factNat k) ≤
      (4 ^ n) * (factNat (2 * k) * ((1 * 1 * sqNatVec n v) ^ k)) := by
  dsimp only
  have hBin : IsBinaryVec n (fun _ => 1) := fun _ _ => Or.inr rfl
  refine ⟨hBin, fun k _ => ?_⟩
  have hSqN : sqNatVec n (fun _ => 1) = n := by
    unfold sqNatVec
    have h1 : sumNat n (fun _ => (((1 : Int).natAbs) ^ 2)) = sumNat n (fun _ => 1) := rfl
    rw [h1, sumNat_const, Nat.mul_one]
  simp only [hSqN, Nat.one_mul]
  have h2le4 : 2 ^ k ≤ 4 ^ k := Nat.pow_le_pow_left (by decide) k
  calc sumBin1RowNat n (fun y => ((ip n y (fun _ => 1)).natAbs) ^ (2 * k)) * ((2 ^ k) * factNat k)
      ≤ sumBin1RowNat n (fun y => ((ip n y (fun _ => 1)).natAbs) ^ (2 * k)) * ((4 ^ k) * factNat k) :=
        Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ h2le4)
    _ ≤ (4 ^ n) * (factNat (2 * k) * (n ^ k)) :=
        bin1_row_even_moment_le n (fun _ => 1) hBin k

/-- O(m) Horner-style accumulator `(P_m, 72^m)` where `P_m = ∑_{k = 0}^m (72^k) * (factNat m / factNat k)`. -/
private def hornerExp72 : Nat → Nat × Nat
  | 0 => (1, 1)
  | m + 1 =>
    let r := hornerExp72 m
    let pw' := 72 * r.2
    ((m + 1) * r.1 + pw', pw')

private theorem hornerExp72_spec : ∀ m : Nat,
    (hornerExp72 m).2 = 72 ^ m ∧
    (hornerExp72 m).1 = sumNat (m + 1) (fun k => (72 ^ k) * (factNat m / factNat k))
  | 0 => by simp [hornerExp72, sumNat, factNat]
  | m + 1 => by
    obtain ⟨hpw, hp⟩ := hornerExp72_spec m
    have h2 : (hornerExp72 (m + 1)).2 = 72 ^ (m + 1) := by
      show 72 * (hornerExp72 m).2 = 72 ^ (m + 1)
      rw [hpw, Nat.pow_succ]; ac_rfl
    refine ⟨h2, ?_⟩
    show (m + 1) * (hornerExp72 m).1 + (72 * (hornerExp72 m).2) =
         sumNat (m + 1) (fun k => (72 ^ k) * (factNat (m + 1) / factNat k)) +
         (72 ^ (m + 1)) * (factNat (m + 1) / factNat (m + 1))
    rw [hp, hpw, Nat.pow_succ, Nat.div_self (factNat_pos' (m + 1)), Nat.mul_one]
    have h1 : (m + 1) * sumNat (m + 1) (fun k => (72 ^ k) * (factNat m / factNat k)) =
        sumNat (m + 1) (fun k => (72 ^ k) * (factNat (m + 1) / factNat k)) := by
      rw [← sumNat_mul_left]
      apply sumNat_congr; intro k hk
      have hdvd : factNat k ∣ factNat m := by
        have hb := binomPascal_mul_facts m k (by omega)
        exact ⟨binomPascal m k * factNat (m - k), by rw [← hb]; ac_rfl⟩
      have hdiv : (m + 1) * (factNat m / factNat k) = factNat (m + 1) / factNat k := by
        have hfk : 0 < factNat k := factNat_pos' k
        apply Nat.eq_of_mul_eq_mul_right hfk
        have hd1 := Nat.div_mul_cancel hdvd
        have hd2 : factNat k ∣ factNat (m + 1) :=
          Nat.dvd_trans hdvd ⟨m + 1, by show (m + 1) * factNat m = factNat m * (m + 1); ac_rfl⟩
        rw [Nat.div_mul_cancel hd2]
        show (m + 1) * (factNat m / factNat k) * factNat k = (m + 1) * factNat m
        rw [Nat.mul_assoc, hd1]
      rw [← hdiv]; ac_rfl
    rw [h1]; congr 1; ac_rfl

/-- Rising factorial product `∏_{i < c} (start + i)`. -/
private def prodStep : Nat → Nat → Nat
  | _, 0 => 1
  | start, c + 1 => prodStep start c * (start + c)

private theorem factNat_add_prodStep (a : Nat) : ∀ c : Nat,
    factNat (a + c) = factNat a * prodStep (a + 1) c
  | 0 => by simp [prodStep]
  | c + 1 => by
    have ih := factNat_add_prodStep a c
    show (a + c + 1) * factNat (a + c) = factNat a * (prodStep (a + 1) c * (a + 1 + c))
    rw [ih]
    have he : a + 1 + c = a + c + 1 := by omega
    rw [he]; ac_rfl

private theorem sumNat_ge_triple {n i j k : Nat} (hij : i < j) (hjk : j < k) (hkn : k < n)
    (g : Nat → Nat) : g i + g j + g k ≤ sumNat n g := by
  have hPair : ∀ m, i < j → j < m → g i + g j ≤ sumNat m g := by
    intro m _ hjm; induction m with
    | zero => omega
    | succ m ihm =>
      simp only [sumNat]
      by_cases he : j = m
      · subst he
        have hSingle : ∀ r, i < r → g i ≤ sumNat r g := by
          intro r; induction r with
          | zero => intro h; omega
          | succ r ihr =>
            intro h; simp only [sumNat]
            by_cases hi : i = r
            · subst hi; omega
            · exact Nat.le_trans (ihr (by omega)) (Nat.le_add_right _ _)
        exact Nat.add_le_add_right (hSingle j hij) (g j)
      · exact Nat.le_trans (ihm (by omega)) (Nat.le_add_right _ _)
  induction n with
  | zero => omega
  | succ n ihn =>
    simp only [sumNat]
    by_cases he : k = n
    · subst he; exact Nat.add_le_add_right (hPair k hij hjk) (g k)
    · exact Nat.le_trans (ihn (by omega)) (Nat.le_add_right _ _)

/-- Fast `< 0.2 ms` proof of `E120 * 2^100 < C120` factoring out `factNat 240 / factNat 146`
    so `factNat 240` never unfolds in kernel WHNF. -/
private theorem fast_E120_mul_2pow100_lt_C120 :
    sumNat 121 (fun k => (72 ^ k) * (factNat 240 / factNat k)) * (2 ^ 100) <
    sumNat 121 (fun k => (144 ^ (2 * k)) * (factNat 240 / factNat (2 * k))) := by
  have hDvd : ∀ a b, a ≤ b → factNat a ∣ factNat b := by
    intro a b hab
    have hb := binomPascal_mul_facts b a hab
    exact ⟨binomPascal b a * factNat (b - a), by rw [← hb]; ac_rfl⟩
  let F := factNat 240 / factNat 146
  have hF_mul : F * factNat 146 = factNat 240 := Nat.div_mul_cancel (hDvd 146 240 (by decide))
  have hF_pos : 0 < F := by
    rcases Nat.eq_zero_or_pos F with h0 | hp
    · rw [h0, Nat.zero_mul] at hF_mul
      have := factNat_pos' 240; omega
    · exact hp
  have hQuot : ∀ (a c : Nat), a + c = 146 →
      factNat 240 / factNat a = prodStep (a + 1) c * F := by
    intro a c hac
    apply Nat.eq_of_mul_eq_mul_right (factNat_pos' a)
    rw [Nat.div_mul_cancel (hDvd a 240 (by omega))]
    have h146 : factNat 146 = factNat a * prodStep (a + 1) c := by
      rw [← hac]; exact factNat_add_prodStep a c
    calc factNat 240
        = F * factNat 146 := hF_mul.symm
      _ = F * (factNat a * prodStep (a + 1) c) := by rw [h146]
      _ = (prodStep (a + 1) c * F) * factNat a := by ac_rfl
  have hE : sumNat 121 (fun k => (72 ^ k) * (factNat 240 / factNat k)) =
      (hornerExp72 120).1 * (prodStep 121 26 * F) := by
    rw [(hornerExp72_spec 120).2, ← sumNat_mul_right]
    apply sumNat_congr; intro k hk
    have hk120 : k ≤ 120 := by omega
    have hSplit : (factNat 120 / factNat k) * (factNat 240 / factNat 120) =
        factNat 240 / factNat k := by
      apply Nat.eq_of_mul_eq_mul_right (factNat_pos' k)
      calc (factNat 120 / factNat k) * (factNat 240 / factNat 120) * factNat k
          = (factNat 240 / factNat 120) * ((factNat 120 / factNat k) * factNat k) := by ac_rfl
        _ = (factNat 240 / factNat 120) * factNat 120 := by
            rw [Nat.div_mul_cancel (hDvd k 120 hk120)]
        _ = factNat 240 := Nat.div_mul_cancel (hDvd 120 240 (by decide))
        _ = (factNat 240 / factNat k) * factNat k :=
            (Nat.div_mul_cancel (hDvd k 240 (by omega))).symm
    rw [← hQuot 120 26 (by decide), ← hSplit]; ac_rfl
  let R := fastPowNat 144 8 142 * prodStep 143 4 +
           fastPowNat 144 8 144 * prodStep 145 2 +
           fastPowNat 144 8 146
  have hC_ge : R * F ≤ sumNat 121 (fun k => (144 ^ (2 * k)) * (factNat 240 / factNat (2 * k))) := by
    have h3 := sumNat_ge_triple (i := 71) (j := 72) (k := 73) (n := 121)
      (by decide) (by decide) (by decide)
      (fun k => (144 ^ (2 * k)) * (factNat 240 / factNat (2 * k)))
    have hEqR : (144 ^ (2 * 71)) * (factNat 240 / factNat (2 * 71)) +
        (144 ^ (2 * 72)) * (factNat 240 / factNat (2 * 72)) +
        (144 ^ (2 * 73)) * (factNat 240 / factNat (2 * 73)) = R * F := by
      dsimp only [R]
      rw [show 2 * 71 = 142 by decide, show 2 * 72 = 144 by decide, show 2 * 73 = 146 by decide,
          hQuot 142 4 (by decide), hQuot 144 2 (by decide),
          fastPowNat_eq 144 8 142 (by decide),
          fastPowNat_eq 144 8 144 (by decide),
          fastPowNat_eq 144 8 146 (by decide)]
      change (144 ^ 142) * (prodStep 143 4 * F) +
             (144 ^ 144) * (prodStep 145 2 * F) +
             (144 ^ 146) * F =
             ((144 ^ 142) * prodStep 143 4 + (144 ^ 144) * prodStep 145 2 + 144 ^ 146) * F
      simp only [Nat.add_mul]
      ac_rfl
    rw [← hEqR]; exact h3
  have hRaw : (hornerExp72 120).1 * prodStep 121 26 * fastPowNat 2 7 100 < R := by
    dsimp only [R]
    decide +kernel
  rw [hE, ← fastPowNat_eq 2 7 100 (by decide)]
  have hLtF : ((hornerExp72 120).1 * (prodStep 121 26 * F)) * fastPowNat 2 7 100 < R * F := by
    calc ((hornerExp72 120).1 * (prodStep 121 26 * F)) * fastPowNat 2 7 100
        = ((hornerExp72 120).1 * prodStep 121 26 * fastPowNat 2 7 100) * F := by ac_rfl
      _ < R * F := Nat.mul_lt_mul_of_pos_right hRaw hF_pos
  exact Nat.lt_of_lt_of_le hLtF hC_ge

/-- Rejection sampling, with separate assumptions for each implication.

1. Off the clamp, the **joint** mass of drawing and accepting `z` is
   `rho(z) / (M_rej * Z_sigma)`. Conditioning on acceptance would also require normalization.
2. For `rho(z)/(M_rej * rho(z-v))` the Gaussian log ratio is
   `(‖v‖² - 2 ⟨z,v⟩)/(2 σ²) - log M_rej`. With `log M_rej = 1 + 1/288`,
   the clamp threshold and `σ ≥ 12 ‖v‖₂` force both dot products into the negative tail.
3. For a finite law satisfying the stated even-moment bounds, the two-sided
   dot-product tail has mass below `2^(-100)`. The law is supplied separately from `rho`.
4. The rational weight proxy is positive and the two retry probabilities differ. -/
theorem lyubashevsky_rejection_hvzk_and_tail_lt_two_neg_100
    (n sigma : Nat) (rho : Vec → Frac) (zSigma mRej : Frac)
    (z v v2 : Vec) (supp : List (Vec × Nat)) :
    -- (1) Exact non-clamping `v`-independence (`rho(z - v)` cancels identically!):
    ((0 < mRej.num → 0 < zSigma.num → 0 < (rho (subVec z v)).num →
      rho z ≤ mRej * rho (subVec z v) →
      Frac.eqv (lyubashevskyJointAcceptProb rho zSigma mRej z v)
               (Frac.divFrac (rho z) (mRej * zSigma))) ∧
     (0 < mRej.num → 0 < zSigma.num →
      0 < (rho (subVec z v)).num → 0 < (rho (subVec z v2)).num →
      rho z ≤ mRej * rho (subVec z v) → rho z ≤ mRej * rho (subVec z v2) →
      Frac.eqv (lyubashevskyJointAcceptProb rho zSigma mRej z v)
               (lyubashevskyJointAcceptProb rho zSigma mRej z v2))) ∧
    -- (2) Under `σ ≥ 12 ‖v‖_2` and `ln M_rej ≥ 1 + 1/288`, clamping forces `|⟨z, v⟩| > 12 σ ‖v‖_2` AND `|⟨z - v, v⟩| > 12 σ ‖v‖_2`:
    ((0 < sq n v →
      144 * sq n v ≤ (sigma : Int) * (sigma : Int) →
      578 * ((sigma : Int) * (sigma : Int)) < 288 * (sq n v - 2 * ip n z v) →
      (12 * (sigma : Int)) * (12 * (sigma : Int)) * sq n v < ip n z v * ip n z v ∧
      (12 * (sigma : Int)) * (12 * (sigma : Int)) * sq n v <
        ip n (subVec z v) v * ip n (subVec z v) v)) ∧
    -- (3) `< 2^{-100}` sub-Gaussian MGF clamping tail over `supp`:
    ((0 < sigma → 0 < sqNatVec n v → IsSubGaussianDotLaw supp n v sigma →
      Frac.ofDiv
        (listSumNat (supp.map (fun yw =>
          if decide ((12 * sigma) * (12 * sigma) * sqNatVec n v < ((ip n yw.1 v).natAbs) ^ 2)
          then yw.2 else 0)))
        (listSumNat (supp.map Prod.snd)) < Frac.twoNeg 100)) ∧
    -- (4) Concrete non-vacuity (`concreteDiscreteGaussianRho > 0` & `tooth6` `3/8 ≠ 1/3`):
    (0 < (concreteDiscreteGaussianRho n (sigma + 1) 7 z).num ∧
     ¬ Frac.eqv (Frac.ofDiv 3 8) (Frac.ofDiv 1 3)) := by
  have hNonClamp : ∀ u : Vec,
      0 < mRej.num → 0 < zSigma.num → 0 < (rho (subVec z u)).num →
      rho z ≤ mRej * rho (subVec z u) →
      Frac.eqv (lyubashevskyJointAcceptProb rho zSigma mRej z u)
               (Frac.divFrac (rho z) (mRej * zSigma)) := by
    intro u hm hz hr hle
    unfold lyubashevskyJointAcceptProb lyubashevskyAcceptProb
    have hProdPos : 0 < (mRej * rho (subVec z u)).num := Nat.mul_pos hm hr
    have hMZPos : 0 < (mRej * zSigma).num := Nat.mul_pos hm hz
    have hRatioLe1 : Frac.divFrac (rho z) (mRej * rho (subVec z u)) ≤ (1 : Frac) := by
      unfold Frac.divFrac
      simp only [hProdPos, ↓reduceDIte, Frac.le_def]
      rw [Frac.le_def] at hle
      simp only [Frac.mul_num, Frac.mul_den, Frac.one_num, Frac.one_den, Nat.mul_one, Nat.one_mul] at hle ⊢
      calc (rho z).num * (mRej.den * (rho (subVec z u)).den)
          ≤ mRej.num * (rho (subVec z u)).num * (rho z).den := hle
        _ = (rho z).den * (mRej.num * (rho (subVec z u)).num) := by ac_rfl
    -- Prove directly by splitting on `(1 : Frac) ≤ ratio` so `Frac.eqv` holds in BOTH branches!
    let ratio := Frac.divFrac (rho z) (mRej * rho (subVec z u))
    have hMinEqv : Frac.eqv (Frac.minFrac (1 : Frac) ratio) ratio := by
      unfold Frac.minFrac
      by_cases h1 : (1 : Frac) ≤ ratio
      · simp only [h1, ↓reduceIte]
        exact (Frac.eqv_iff_le_and_ge _ _).mpr ⟨h1, hRatioLe1⟩
      · simp only [h1, ↓reduceIte]
        exact Frac.eqv_refl _
    have ⟨lM, rM⟩ := (Frac.eqv_iff_le_and_ge _ _).mp hMinEqv
    have hCancel : Frac.eqv (Frac.divFrac (rho (subVec z u)) zSigma * ratio)
        (Frac.divFrac (rho z) (mRej * zSigma)) := by
      dsimp only [ratio]
      unfold Frac.divFrac Frac.eqv
      simp only [hz, hProdPos, hMZPos, ↓reduceDIte]
      let rz := rho z
      let ry := rho (subVec z u)
      show ((ry.num * zSigma.den) * (rz.num * (mRej.den * ry.den))) * (rz.den * (mRej.num * zSigma.num)) =
           (rz.num * (mRej.den * zSigma.den)) * (((ry.den * zSigma.num) * (rz.den * (mRej.num * ry.num))))
      ac_rfl
    have ⟨lC, rC⟩ := (Frac.eqv_iff_le_and_ge _ _).mp hCancel
    exact (Frac.eqv_iff_le_and_ge _ _).mpr
      ⟨Frac.le_trans (Frac.mul_le_mul (Frac.le_refl _) lM) lC,
       Frac.le_trans rC (Frac.mul_le_mul (Frac.le_refl _) rM)⟩
  refine ⟨⟨hNonClamp v, ?_⟩, ?_, ?_, ⟨concreteDiscreteGaussianRho_pos n (sigma + 1) 7 z, by decide⟩⟩
  · intro hm hz hr1 hr2 hle1 hle2
    exact Frac.eqv_trans (hNonClamp v hm hz hr1 hle1) (Frac.eqv_symm (hNonClamp v2 hm hz hr2 hle2))
  · -- (2) Clamping threshold under `144 * sq n v ≤ sigma^2` and `578 * sigma^2 < 288 * (sq n v - 2 * ip n z v)`:
    intro hSqPos hWidth hClamp
    let S2 := (sigma : Int) * (sigma : Int)
    let V2 := sq n v
    have hS2_pos : 0 < S2 := by dsimp only [S2, V2] at *; omega
    -- First for `y = subVec z v`: `ip n (subVec z v) v = ip n z v - sq n v`!
    have hIpSub : ip n (subVec z v) v = ip n z v - V2 := by
      dsimp only [V2]
      unfold ip sq subVec
      rw [← sumR_sub_ext]
      apply sumR_congr_ext; intro i _
      exact Int.sub_mul (z i) (v i) (v i)
    -- The width absorbs the norm term, and subtracting v decreases the dot product.
    have hZ : S2 < -(ip n z v) := by dsimp only [S2]; omega
    have hY : S2 < -(ip n (subVec z v) v) := by rw [hIpSub]; unfold V2; omega
    have hSqCmp : ∀ X : Int, S2 < X → (12 * (sigma : Int)) * (12 * (sigma : Int)) * V2 < X * X := by
      intro X hX
      have h144 : (12 * (sigma : Int)) * (12 * (sigma : Int)) * V2 = S2 * (144 * V2) := by
        dsimp only [S2]; ac_rfl
      rw [h144]
      have h1 : S2 * (144 * V2) ≤ S2 * S2 :=
        Int.mul_le_mul_of_nonneg_left hWidth (by omega)
      have h2 : S2 * S2 < X * X := by
        have a1 : S2 * S2 < S2 * X := Int.mul_lt_mul_of_pos_left hX hS2_pos
        have a2 : S2 * X < X * X := Int.mul_lt_mul_of_pos_right hX (by omega)
        omega
      omega
    simpa only [Int.neg_mul_neg] using And.intro (hSqCmp _ hZ) (hSqCmp _ hY)
  · -- (3) `< 2^{-100}` sub-Gaussian MGF clamping tail at degree `K = 120` (`coshPoly 120 144` vs `expPoly 120 72`)!
    intro hSigPos hVPos ⟨hZPos, hMom⟩
    let Z := listSumNat (supp.map Prod.snd)
    let SV := (sigma * sigma) * sqNatVec n v
    have hSV_pos : 0 < SV := Nat.mul_pos (Nat.mul_pos hSigPos hSigPos) hVPos
    -- Scale both `coshPoly 120` and `expPoly 120` by `factNat 240` (pure `Nat`, zero rational division!):
    let cCoeff (k : Nat) : Nat := (144 ^ (2 * k)) * (factNat 240 / factNat (2 * k))
    let eCoeff (k : Nat) : Nat := (72 ^ k) * (factNat 240 / factNat k)
    let C120 : Nat := sumNat 121 cCoeff
    let E120 : Nat := sumNat 121 eCoeff
    -- Kernel-certified `< 2^{-100}` margin (`E120 * 2^100 < C120`):
    have hCert120 : E120 * (2 ^ 100) < C120 := fast_E120_mul_2pow100_lt_C120
    -- Note `0 < C120`:
    have hC120_pos : 0 < C120 := by omega
    -- On every clamping sample `(y, wt)` with `(12 * sigma)^2 * sqNatVec n v < |⟨y, v⟩|^2`
    -- (i.e. `144 * SV < |⟨y, v⟩|^2`, so `144^2 * SV < 144 * |⟨y, v⟩|^2`, wait:
    -- `(12 |⟨y, v⟩| / (σ ‖v‖))^{2k} = (144 |⟨y, v⟩|^2 / SV)^k > (144 * 144)^k = 144^{2k}`!):
    let badInd (yw : Vec × Nat) : Nat :=
      if decide ((12 * sigma) * (12 * sigma) * sqNatVec n v < ((ip n yw.1 v).natAbs) ^ 2)
      then yw.2 else 0
    have h144SV : (12 * sigma) * (12 * sigma) * sqNatVec n v = 144 * SV := by
      dsimp only [SV]; ac_rfl
    -- Pointwise Markov in `Nat` (multiplied through by `SV ^ 120`):
    -- `badInd yw * C120 * (SV ^ 120) ≤ ∑_{k = 0}^{120} yw.2 * (144^k * |⟨y, v⟩|^{2k} * SV^{120 - k}) * (240! / (2k)!)`!
    have hPointMarkov : ∀ yw : Vec × Nat,
        badInd yw * (C120 * (SV ^ 120)) ≤
        sumNat 121 (fun k =>
          yw.2 * (((ip n yw.1 v).natAbs) ^ (2 * k)) *
          ((144 ^ k) * (SV ^ (120 - k)) * (factNat 240 / factNat (2 * k)))) := by
      intro yw
      dsimp only [badInd]
      by_cases hBad : (12 * sigma) * (12 * sigma) * sqNatVec n v < ((ip n yw.1 v).natAbs) ^ 2
      · simp only [decide_eq_true hBad, ↓reduceIte]
        rw [h144SV] at hBad
        dsimp only [C120]
        rw [← sumNat_mul_right, ← sumNat_mul_left]
        apply sumNat_le; intro k _
        dsimp only [cCoeff]
        -- Show `yw.2 * ((144 ^ (2 * k) * (240! / (2k)!)) * SV^120) ≤ yw.2 * |ip|^{2k} * (144^k * SV^{120 - k} * (240! / (2k)!))`:
        have hPowLe : (144 ^ k) * (SV ^ k) ≤ (((ip n yw.1 v).natAbs) ^ (2 * k)) := by
          have h1 : (144 * SV) ^ k ≤ (((ip n yw.1 v).natAbs ^ 2)) ^ k :=
            Nat.pow_le_pow_left (by omega) k
          rw [Nat.mul_pow, ← Nat.pow_mul] at h1
          exact h1
        have hSVsplit : SV ^ 120 = (SV ^ k) * (SV ^ (120 - k)) := by
          rw [← Nat.pow_add]; congr 1; omega
        have h144split : 144 ^ (2 * k) = (144 ^ k) * (144 ^ k) := by
          rw [← Nat.pow_add, Nat.two_mul]
        calc yw.2 * ((144 ^ (2 * k) * (factNat 240 / factNat (2 * k))) * (SV ^ 120))
            = yw.2 * ((144 ^ k) * (SV ^ k)) * ((144 ^ k) * (SV ^ (120 - k)) * (factNat 240 / factNat (2 * k))) := by
              rw [hSVsplit, h144split]; ac_rfl
          _ ≤ yw.2 * (((ip n yw.1 v).natAbs) ^ (2 * k)) *
              ((144 ^ k) * (SV ^ (120 - k)) * (factNat 240 / factNat (2 * k))) :=
              Nat.mul_le_mul_right _ (Nat.mul_le_mul_left yw.2 hPowLe)
      · simp [decide_eq_false hBad]
    -- Sum `hPointMarkov` over `yw ∈ supp` and apply `hMom k` for each `k ≤ 120`:
    have hListLe : ∀ (xs : List (Vec × Nat)) (F G : Vec × Nat → Nat),
        (∀ x ∈ xs, F x ≤ G x) → listSumNat (xs.map F) ≤ listSumNat (xs.map G) := by
      intro xs; induction xs with
      | nil => intros; exact Nat.le_refl 0
      | cons x rest ih =>
        intro F G h; simp only [List.map_cons, listSumNat]
        exact Nat.add_le_add (h x (.head _)) (ih F G (fun y hy => h y (.tail _ hy)))
    have hListMulR : ∀ (xs : List (Vec × Nat)) (F : Vec × Nat → Nat) (c : Nat),
        listSumNat (xs.map (fun x => F x * c)) = listSumNat (xs.map F) * c := by
      intro xs F c; induction xs with
      | nil => simp [listSumNat]
      | cons x rest ih => simp only [List.map_cons, listSumNat, ih, Nat.add_mul]
    have hListSwap : ∀ (xs : List (Vec × Nat)) (m : Nat) (H : Nat → Vec × Nat → Nat),
        listSumNat (xs.map (fun x => sumNat m (fun k => H k x))) =
        sumNat m (fun k => listSumNat (xs.map (H k))) := by
      intro xs m; induction m with
      | zero =>
        intro _
        induction xs <;> simp_all [listSumNat, sumNat]
      | succ m ihm =>
        intro H
        have hListAdd : ∀ (ys : List (Vec × Nat)) (A B : Vec × Nat → Nat),
            listSumNat (ys.map (fun x => A x + B x)) = listSumNat (ys.map A) + listSumNat (ys.map B) := by
          intro ys A B; induction ys with
          | nil => rfl
          | cons y rest ihy => simp only [List.map_cons, listSumNat, ihy]; omega
        simp only [sumNat, hListAdd, ihm]
    let badMass := listSumNat (supp.map badInd)
    have hFactDvd240 : ∀ m ≤ 240, factNat m ∣ factNat 240 := by
      intro m hm
      have hb := binomPascal_mul_facts 240 m hm
      refine ⟨binomPascal 240 m * factNat (240 - m), ?_⟩
      rw [← hb]; ac_rfl
    have hMarkovTotal : badMass * (C120 * (SV ^ 120)) ≤ Z * (E120 * (SV ^ 120)) := by
      calc badMass * (C120 * (SV ^ 120))
          = listSumNat (supp.map (fun yw => badInd yw * (C120 * (SV ^ 120)))) :=
            (hListMulR supp badInd _).symm
        _ ≤ listSumNat (supp.map (fun yw =>
              sumNat 121 (fun k =>
                yw.2 * (((ip n yw.1 v).natAbs) ^ (2 * k)) *
                ((144 ^ k) * (SV ^ (120 - k)) * (factNat 240 / factNat (2 * k)))))) :=
            hListLe supp _ _ (fun yw _ => hPointMarkov yw)
        _ = sumNat 121 (fun k =>
              listSumNat (supp.map (fun yw => yw.2 * (((ip n yw.1 v).natAbs) ^ (2 * k)))) *
              ((144 ^ k) * (SV ^ (120 - k)) * (factNat 240 / factNat (2 * k)))) := by
            rw [hListSwap]
            apply sumNat_congr; intro k _
            exact hListMulR supp _ _
        _ ≤ sumNat 121 (fun k => Z * (eCoeff k * (SV ^ 120))) := by
            apply sumNat_le; intro k hk
            have hk120 : k ≤ 120 := by omega
            have hmk := hMom k hk120
            let Mk := listSumNat (supp.map (fun yw => yw.2 * (((ip n yw.1 v).natAbs) ^ (2 * k))))
            -- Multiply by `(2^k * factNat k) > 0` and cancel!
            have h2kf : 0 < (2 ^ k) * factNat k :=
              Nat.mul_pos (Nat.pow_pos (by decide)) (factNat_pos' k)
            suffices hmul :
                Mk * ((144 ^ k) * (SV ^ (120 - k)) * (factNat 240 / factNat (2 * k))) * ((2 ^ k) * factNat k) ≤
                Z * (eCoeff k * (SV ^ 120)) * ((2 ^ k) * factNat k) from
              Nat.le_of_mul_le_mul_right hmul h2kf
            have h144_72 : 144 ^ k = (2 ^ k) * (72 ^ k) := by
              have : (144 : Nat) = 2 * 72 := by decide
              rw [this, Nat.mul_pow]
            have hd2k := Nat.div_mul_cancel (hFactDvd240 (2 * k) (by omega))
            have hdk := Nat.div_mul_cancel (hFactDvd240 k (by omega))
            have hSV120 : (SV ^ k) * (SV ^ (120 - k)) = SV ^ 120 := by
              rw [← Nat.pow_add]; congr 1; omega
            have hCoeffId :
                factNat (2 * k) * ((144 ^ k) * (factNat 240 / factNat (2 * k))) =
                (eCoeff k) * ((2 ^ k) * factNat k) := by
              dsimp only [eCoeff]
              calc factNat (2 * k) * ((144 ^ k) * (factNat 240 / factNat (2 * k)))
                  = ((factNat 240 / factNat (2 * k)) * factNat (2 * k)) * ((2 ^ k) * (72 ^ k)) := by
                    rw [h144_72]; ac_rfl
                _ = ((factNat 240 / factNat k) * factNat k) * ((2 ^ k) * (72 ^ k)) := by
                    rw [hd2k, hdk]
                _ = ((72 ^ k) * (factNat 240 / factNat k)) * ((2 ^ k) * factNat k) := by ac_rfl
            calc Mk * ((144 ^ k) * (SV ^ (120 - k)) * (factNat 240 / factNat (2 * k))) * ((2 ^ k) * factNat k)
                = (Mk * ((2 ^ k) * factNat k)) *
                  ((144 ^ k) * (SV ^ (120 - k)) * (factNat 240 / factNat (2 * k))) := by ac_rfl
              _ ≤ (Z * (factNat (2 * k) * (SV ^ k))) *
                  ((144 ^ k) * (SV ^ (120 - k)) * (factNat 240 / factNat (2 * k))) :=
                  Nat.mul_le_mul_right _ hmk
              _ = Z * (factNat (2 * k) * ((144 ^ k) * (factNat 240 / factNat (2 * k)))) *
                  ((SV ^ k) * (SV ^ (120 - k))) := by ac_rfl
              _ = Z * (eCoeff k * (SV ^ 120)) * ((2 ^ k) * factNat k) := by
                  rw [hCoeffId, hSV120]; ac_rfl
        _ = Z * (E120 * (SV ^ 120)) := by
            rw [sumNat_mul_left, sumNat_mul_right]
    have hCancelSV : badMass * C120 ≤ Z * E120 := by
      have hSV120_pos : 0 < SV ^ 120 := Nat.pow_pos hSV_pos
      suffices hmul : (badMass * C120) * (SV ^ 120) ≤ (Z * E120) * (SV ^ 120) from
        Nat.le_of_mul_le_mul_right hmul hSV120_pos
      calc (badMass * C120) * (SV ^ 120)
          = badMass * (C120 * (SV ^ 120)) := by ac_rfl
        _ ≤ Z * (E120 * (SV ^ 120)) := hMarkovTotal
        _ = (Z * E120) * (SV ^ 120) := by ac_rfl
    -- Conclude `Frac.ofDiv badMass Z < Frac.twoNeg 100` from `badMass * C120 ≤ Z * E120` and `E120 * 2^100 < C120`!
    simp only [Frac.ofDiv, hZPos, ↓reduceDIte, Frac.twoNeg, Frac.lt_def]
    show badMass * (2 ^ 100) < 1 * Z
    rw [Nat.one_mul]
    by_cases hlt : badMass * (2 ^ 100) < Z
    · exact hlt
    · exfalso
      have hge : Z ≤ badMass * (2 ^ 100) := by omega
      have h1 : Z * C120 ≤ (badMass * (2 ^ 100)) * C120 := Nat.mul_le_mul_right C120 hge
      have h2 : (badMass * (2 ^ 100)) * C120 = (badMass * C120) * (2 ^ 100) := by ac_rfl
      have h3 : (badMass * C120) * (2 ^ 100) ≤ (Z * E120) * (2 ^ 100) :=
        Nat.mul_le_mul_right (2 ^ 100) hCancelSV
      have h4 : (Z * E120) * (2 ^ 100) < Z * C120 := by
        calc (Z * E120) * (2 ^ 100)
            = Z * (E120 * (2 ^ 100)) := by ac_rfl
          _ < Z * C120 := Nat.mul_lt_mul_of_pos_left hCert120 hZPos
      omega

/-- The numerator of the Gaussian log ratio in the rejection test. -/
theorem rejection_sq_difference (n : Nat) (z v : Vec) :
    sq n (subVec z v) - sq n z = sq n v - 2 * ip n z v := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sq, ip, sumR, subVec] at ih ⊢
    grind only

private theorem sqNatVec_cast (n : Nat) (v : Vec) : (sqNatVec n v : Int) = sq n v := by
  unfold sqNatVec sq
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [sumNat, Int.natCast_add, ih, Nat.pow_two, Int.natAbs_mul_self, sumR]

/-- Bound the clamp event itself under the unshifted finite law of z.
The even-moment assumption concerns precisely the weights used in the ratio of sums. -/
theorem unshifted_clamp_mass_lt_two_neg_100 (n sigma : Nat) (v : Vec)
    (supp : List (Vec × Nat)) (hs : 0 < sigma) (hv : 0 < sq n v)
    (hw : 144 * sq n v ≤ (sigma : Int) * sigma)
    (law : IsSubGaussianDotLaw supp n v sigma) :
    Frac.ofDiv (listSumNat (supp.map fun zw =>
      if 578 * ((sigma : Int) * sigma) < 288 * (sq n v - 2 * ip n zw.1 v)
      then zw.2 else 0)) (listSumNat (supp.map Prod.snd)) < Frac.twoNeg 100 := by
  have facts (z : Vec) := (lyubashevsky_rejection_hvzk_and_tail_lt_two_neg_100
    n sigma (fun _ => 1) 1 1 z v v supp).2
  have pos : 0 < sqNatVec n v := by have := sqNatVec_cast n v; omega
  have hit (z : Vec) (h : 578 * ((sigma : Int) * sigma) < 288 * (sq n v - 2 * ip n z v)) :
      (12 * sigma) * (12 * sigma) * sqNatVec n v < (ip n z v).natAbs ^ 2 := by
    apply Int.ofNat_lt.mp
    rw [Nat.pow_two, Int.natAbs_mul_self, Int.natCast_mul, sqNatVec_cast,
      Int.natCast_mul, Int.natCast_mul]
    exact ((facts z).1 hv hw h).1
  refine Frac.lt_of_le_of_lt ?_ ((facts v).2.1 hs pos law)
  simp only [Frac.ofDiv, law.1, ↓reduceDIte, Frac.le_def]
  apply Nat.mul_le_mul_right
  clear facts law
  induction supp with
  | nil => exact Nat.le_refl _
  | cons zw xs ih =>
    simp only [List.map_cons, listSumNat]
    apply Nat.add_le_add _ ih
    split
    · next h => simp [hit zw.1 h]
    · exact Nat.zero_le _

/-! ## 4. Lyubashevsky–Seiler Partially-Splitting Single-Column Leaf Unit Invertibility (`05_closure.tex`) -/

open Lean.Grind

private theorem fin_mul_comm {q : Nat} (a b : Fin q) : a * b = b * a := by
  apply Fin.ext
  change (a.val * b.val) % q = (b.val * a.val) % q
  rw [Nat.mul_comm]

/-- The 31-bit Lyubashevsky–Seiler prime `p_LS = 2^31 - 399 = 2,147,483,249` (`p_LS % 32 = 17`). -/
def pLS : Nat := 2 ^ 31 - 399

/-- The 31-bit BabyBear completely-splitting prime `P_B = 15 * 2^27 + 1 = 2,013,265,921` (`P_B % 512 = 1`). -/
def pBabyBear : Nat := 15 * (2 ^ 27) + 1

instance : NeZero Spliff.OuterCascade.Q36 := ⟨by decide⟩
instance : NeZero pLS := ⟨by decide⟩
instance : NeZero pBabyBear := ⟨by decide⟩

/-- Modular exponentiation helper `a^n mod q` for general modulus `q` (`n < 2^64`). -/
def modPowGen (a n q : Nat) : Nat :=
  Spliff.squarePow q a 64 n

theorem squarePow_gen_spec (q : Nat) (hq1 : 1 < q) (a t n : Nat) (h : n < 2 ^ t) :
    Spliff.squarePow q a t n = (a ^ n) % q := by
  induction t generalizing n with
  | zero =>
    have hn0 : n = 0 := by simp at h; omega
    subst hn0
    rw [Nat.pow_zero, Spliff.squarePow]
    exact (Nat.mod_eq_of_lt hq1).symm
  | succ t ih =>
    rw [Nat.pow_succ] at h
    rw [Spliff.squarePow, ih _ (by omega)]
    dsimp only
    rw [← Nat.mul_mod, Nat.mod_mul_mod]
    have hn : a ^ n = (a ^ (n / 2) * a ^ (n / 2)) * (if n % 2 = 1 then a else 1) := by
      rw [← Nat.pow_add]
      split
      · rw [← Nat.pow_succ]; congr 1; omega
      · rw [Nat.mul_one]; congr 1; omega
    rw [hn]

theorem modPowGen_spec {q : Nat} [NeZero q] (hq1 : 1 < q) (a : Fin q) (n : Nat) (h : n < 2 ^ 64) :
    modPowGen a.val n q = (a ^ n).val := by
  rw [modPowGen, squarePow_gen_spec q hq1 a.val 64 n h, Fin.val_pow]

/-- Fast `O(sqrt r)` trial-division check `noDivIn 2 cnt r`: returns `true` iff no `i ∈ [d, d + cnt)` divides `r`. -/
def noDivIn : Nat → Nat → Nat → Bool
  | _, 0, _ => true
  | d, c + 1, r => (r % d != 0) && noDivIn (d + 1) c r

theorem noDivIn_spec : ∀ (d cnt r i : Nat),
    noDivIn d cnt r = true → d ≤ i → i < d + cnt → ¬ (i ∣ r)
  | _, 0, _, _, _, h1, h2 => by omega
  | d, c + 1, r, i, hok, h1, h2 => by
    simp only [noDivIn, Bool.and_eq_true, bne_iff_ne] at hok
    by_cases hid : i = d
    · subst hid
      intro ⟨k, hk⟩
      apply hok.1
      rw [hk, Nat.mul_mod_right]
    · exact noDivIn_spec (d + 1) c r i hok.2 (by omega) (by omega)

/-- Generic Lucas primality certificate check `(r, sqBound)` for `(q, g)` (`< 3,000` `Nat` steps total!). -/
def lucasFactorSqrtOK (q g : Nat) (rs : Nat × Nat) : Bool :=
  let r := rs.1
  let sq := rs.2
  (1 < r) &&
  (r < (sq + 1) * (sq + 1)) &&
  noDivIn 2 (if sq ≥ 1 then sq - 1 else 0) r &&
  (modPowGen g ((q - 1) / r) q != 1)

theorem lucasFactorSqrtOK_prime {q g : Nat} {rs : Nat × Nat}
    (hok : lucasFactorSqrtOK q g rs = true) :
    1 < rs.1 ∧ (∀ i : Nat, i ∣ rs.1 → i = 1 ∨ i = rs.1) ∧ modPowGen g ((q - 1) / rs.1) q ≠ 1 := by
  simp only [lucasFactorSqrtOK, Bool.and_eq_true, bne_iff_ne, decide_eq_true_eq] at hok
  obtain ⟨⟨⟨hr1, hsq⟩, hnd⟩, hmp⟩ := hok
  refine ⟨hr1, ?_, hmp⟩
  intro i ⟨k, hk⟩
  by_cases hi0 : i = 0
  · subst hi0; omega
  · by_cases hi1 : i = 1
    · exact Or.inl hi1
    · by_cases hir : i = rs.1
      · exact Or.inr hir
      · exfalso
        have hk0 : k ≠ 0 := by intro e; subst e; omega
        have hk1 : k ≠ 1 := by intro e; subst e; omega
        -- At least one of `i, k` is `≤ rs.2` because `i * k = rs.1 < (rs.2 + 1)^2`!
        by_cases hile : i ≤ rs.2
        · have hge1 : rs.2 ≥ 1 := by omega
          simp only [hge1, ↓reduceIte] at hnd
          exact noDivIn_spec 2 (rs.2 - 1) rs.1 i hnd (by omega) (by omega) ⟨k, hk⟩
        · have hkle : k ≤ rs.2 := by
            by_cases hgt : rs.2 + 1 ≤ k
            · have : (rs.2 + 1) * (rs.2 + 1) ≤ i * k := Nat.mul_le_mul (by omega) hgt
              omega
            · omega
          have hge1 : rs.2 ≥ 1 := by omega
          simp only [hge1, ↓reduceIte] at hnd
          exact noDivIn_spec 2 (rs.2 - 1) rs.1 k hnd (by omega) (by omega) ⟨i, by rw [Nat.mul_comm, hk]⟩

def q36LucasFactors : List (Nat × Nat) := [(2, 1), (2, 1), (2, 1), (2, 1), (3, 1), (769, 27), (1861711, 1364)]
def pLSLucasFactors : List (Nat × Nat) := [(2, 1), (2, 1), (2, 1), (2, 1), (17, 4), (7895159, 2809)]

theorem q36_and_pls_lucas_certificates :
    Spliff.OuterCascade.Q36 % 32 = 17 ∧
    pLS % 32 = 17 ∧
    pBabyBear % 512 = 1 ∧
    1 < Spliff.OuterCascade.Q36 ∧
    1 < pLS ∧
    (q36LucasFactors.map Prod.fst).prod = Spliff.OuterCascade.Q36 - 1 ∧
    q36LucasFactors.all (lucasFactorSqrtOK Spliff.OuterCascade.Q36 7) = true ∧
    modPowGen 7 (Spliff.OuterCascade.Q36 - 1) Spliff.OuterCascade.Q36 = 1 ∧
    (pLSLucasFactors.map Prod.fst).prod = pLS - 1 ∧
    pLSLucasFactors.all (lucasFactorSqrtOK pLS 3) = true ∧
    modPowGen 3 (pLS - 1) pLS = 1 := by
  decide +kernel

private theorem has_lucas_factor {q g : Nat} (l : List (Nat × Nat))
    (hl : l.all (lucasFactorSqrtOK q g) = true)
    (d : Nat) (hd : d ∣ (l.map Prod.fst).prod) (hne : d ≠ 1) : ∃ rs ∈ l, rs.1 ∣ d := by
  suffices aux : d.gcd (l.map Prod.fst).prod ≠ 1 → ∃ rs ∈ l, rs.1 ∣ d from
    aux (by rwa [Nat.gcd_eq_left hd])
  clear hd hne
  induction l with
  | nil => simp
  | cons rs l ih =>
    simp only [List.all_cons, Bool.and_eq_true, List.map_cons, List.prod_cons] at hl ⊢
    intro h
    by_cases eq : d.gcd rs.1 = 1
    · rw [Nat.gcd_mul_right_right_of_gcd_eq_one eq] at h
      obtain ⟨r', hr', e⟩ := ih hl.2 h
      exact ⟨r', by simp [hr'], e⟩
    · obtain ⟨_, hpr, _⟩ := lucasFactorSqrtOK_prime hl.1
      have dv := Nat.gcd_dvd_right d rs.1
      have e := (hpr _ dv).resolve_left eq
      exact ⟨rs, by simp, e ▸ Nat.gcd_dvd_left d rs.1⟩

private theorem fin_pow_mul {q : Nat} [NeZero q] (a : Fin q) (n k : Nat) :
    a ^ (n * k) = (a ^ n) ^ k := by
  induction k with
  | zero => rw [Nat.mul_zero, Semiring.pow_zero, Semiring.pow_zero]
  | succ k ih => rw [Nat.mul_succ, Semiring.pow_add, ih, Semiring.pow_succ]

private theorem fin_power_multiple {q : Nat} [NeZero q] {a : Fin q} {n k : Nat}
    (h : a ^ n = 1) (hd : n ∣ k) : a ^ k = 1 := by
  obtain ⟨t, rfl⟩ := hd
  rw [fin_pow_mul, h, Semiring.one_pow]

/-- Constructive Fermat's Little Theorem & primality from a Lucas certificate on `Fin q`. -/
theorem lucas_fermat_and_prime (q g : Nat) [NeZero q] (l : List (Nat × Nat))
    (hq1 : 2 < q) (hq64 : q - 1 < 2 ^ 64)
    (hprod : (l.map Prod.fst).prod = q - 1)
    (hok : l.all (lucasFactorSqrtOK q g) = true)
    (hper : modPowGen (g % q) (q - 1) q = 1) :
    (∀ d : Nat, d ∣ q → d = 1 ∨ d = q) ∧
    (∀ x : Fin q, x ≠ 0 → x ^ (q - 1) = 1) := by
  let gen : Fin q := Fin.ofNat q g
  have hGenVal : gen.val = g % q := rfl
  have hPeriod : gen ^ (q - 1) = 1 := by
    apply Fin.ext
    rw [← modPowGen_spec (by omega) gen (q - 1) hq64, hGenVal, hper]
    change 1 = 1 % q
    exact (Nat.mod_eq_of_lt (by omega : 1 < q)).symm
  have hModPowEq : ∀ e : Nat, modPowGen g e q = modPowGen gen.val e q := by
    intro e
    unfold modPowGen
    have haux : ∀ (t n : Nat), Spliff.squarePow q g t n = Spliff.squarePow q (g % q) t n := by
      intro t; induction t with
      | zero => intro _; rfl
      | succ t ih =>
        intro n; simp only [Spliff.squarePow, ih (n / 2)]
        split
        · rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod]
        · rfl
    exact haux 64 e
  have hMin : ∀ k : Nat, 0 < k → gen ^ k = 1 → q - 1 ≤ k := by
    intro k
    induction k using Nat.strongRecOn with
    | ind k ih =>
      intro hk he
      by_cases hd : k ∣ q - 1
      · apply Classical.byContradiction; intro h
        obtain ⟨d, ed⟩ := hd
        have hne : d ≠ 1 := by intro eq; rw [eq, Nat.mul_one] at ed; omega
        have dv : d ∣ (l.map Prod.fst).prod := by rw [hprod, ed]; exact Nat.dvd_mul_left ..
        obtain ⟨rs, hrs, hrd⟩ := has_lucas_factor l hok d dv hne
        obtain ⟨_, _, hmp⟩ := lucasFactorSqrtOK_prime (List.all_eq_true.mp hok rs hrs)
        apply hmp
        have d' : k ∣ (q - 1) / rs.1 := Nat.dvd_div_of_mul_dvd (by
          rw [Nat.mul_comm, ed]; exact Nat.mul_dvd_mul_left k hrd)
        have ev := fin_power_multiple he d'
        have hlt64 : (q - 1) / rs.1 < 2 ^ 64 := Nat.lt_of_le_of_lt (Nat.div_le_self ..) hq64
        have v := modPowGen_spec (by omega) gen ((q - 1) / rs.1) hlt64
        rw [hModPowEq, v, ev]
        change 1 % q = 1
        exact Nat.mod_eq_of_lt (by omega : 1 < q)
      · have lt := Nat.mod_lt (q - 1) hk
        have pos : 0 < (q - 1) % k := Nat.pos_of_ne_zero (fun e => hd (Nat.dvd_of_mod_eq_zero e))
        have eq := hPeriod
        conv at eq => lhs; arg 2; rw [← Nat.mod_add_div (q - 1) k]
        rw [Semiring.pow_add, fin_pow_mul, he, Semiring.one_pow, Semiring.mul_one] at eq
        exact Nat.le_trans (ih _ lt pos eq) (Nat.le_of_lt lt)
  have hZeroNeOne : (0 : Fin q) ≠ (1 : Fin q) := by
    intro h
    have hv : (0 : Fin q).val = (1 : Fin q).val := congrArg Fin.val h
    change 0 = 1 % q at hv
    rw [Nat.mod_eq_of_lt (by omega : 1 < q)] at hv
    omega
  have hCover : ∀ x : Fin q, x ≠ 0 → ∃ i : Nat, gen ^ i = x := by
    intro x hx
    let xs := (List.range (q - 1)).map (fun i => gen ^ i)
    have hn : xs.Nodup := by
      apply List.pairwise_map.mpr
      refine List.pairwise_lt_range.imp_of_mem ?_
      intro i j _ hj hij eq
      have jlt := List.mem_range.mp hj
      have h := congrArg (fun y : Fin q => y * gen ^ ((q - 1) - i)) eq
      rw [← Semiring.pow_add, ← Semiring.pow_add,
          show i + ((q - 1) - i) = q - 1 by omega,
          show j + ((q - 1) - i) = (j - i) + (q - 1) by omega,
          Semiring.pow_add, hPeriod, Semiring.mul_one] at h
      have := hMin (j - i) (by omega) h.symm
      omega
    have hz : (0 : Fin q) ∉ xs := by
      intro h
      obtain ⟨i, hi, e⟩ := List.mem_map.mp h
      have ilt := List.mem_range.mp hi
      have hp := hPeriod
      conv at hp => lhs; arg 2; rw [show q - 1 = i + ((q - 1) - i) by omega]
      rw [Semiring.pow_add, e, Semiring.zero_mul] at hp
      exact hZeroNeOne hp
    by_cases hm : x ∈ xs
    · obtain ⟨i, _, e⟩ := List.mem_map.mp hm
      exact ⟨i, e⟩
    · have nd : (x :: (0 : Fin q) :: xs).Nodup := List.nodup_cons.mpr
        ⟨by simp [hx, hm], List.nodup_cons.mpr ⟨hz, hn⟩⟩
      have len := nd.length_le_of_subset (l₂ := List.finRange q) (fun _ _ => List.mem_finRange _)
      simp only [xs, List.length_cons, List.length_map, List.length_range, List.length_finRange] at len
      omega
  have hFermat : ∀ x : Fin q, x ≠ 0 → x ^ (q - 1) = 1 := by
    intro x hx
    obtain ⟨i, rfl⟩ := hCover x hx
    rw [← fin_pow_mul, Nat.mul_comm, fin_pow_mul, hPeriod, Semiring.one_pow]
  refine ⟨?_, hFermat⟩
  intro d hd
  by_cases hd0 : d = 0
  · subst hd0; obtain ⟨k, hk⟩ := hd; omega
  · by_cases hd1 : d = 1
    · exact Or.inl hd1
    · by_cases hdq : d = q
      · exact Or.inr hdq
      · exfalso
        obtain ⟨k, hk⟩ := hd
        have hdlt : d < q := by
          have : d ≤ q := Nat.le_of_dvd (by omega) ⟨k, hk⟩
          omega
        have hkpos : 0 < k := by
          rcases Nat.eq_zero_or_pos k with rfl | hp
          · omega
          · exact hp
        have hklt : k < q := by
          by_cases hge : q ≤ k
          · have : 2 * q ≤ d * k := Nat.mul_le_mul (by omega) hge
            omega
          · omega
        let fd : Fin q := ⟨d, hdlt⟩
        let fk : Fin q := ⟨k, hklt⟩
        have hfd0 : fd ≠ 0 := fun e => by have := congrArg Fin.val e; change d = 0 at this; omega
        have hfk0 : fk ≠ 0 := fun e => by have := congrArg Fin.val e; change k = 0 at this; omega
        have hprod0 : fd * fk = 0 := by
          apply Fin.ext
          change (d * k) % q = 0
          rw [← hk, Nat.mod_self]
        have h1 := congrArg (fun z : Fin q => z * (fk ^ (q - 2))) hprod0
        simp only [Semiring.zero_mul] at h1
        have hfk1 : fk * (fk ^ (q - 2)) = 1 := by
          rw [fin_mul_comm, ← Semiring.pow_succ, show q - 2 + 1 = q - 1 by omega]
          exact hFermat fk hfk0
        rw [Semiring.mul_assoc, hfk1, Semiring.mul_one] at h1
        exact hfd0 h1

/-- Multiplicative inverse in `Fin q` via `a^{q - 2} mod q`. -/
def invFq (q : Nat) [NeZero q] (a : Fin q) : Fin q :=
  Fin.ofNat q (modPowGen a.val (q - 2) q)

theorem invFq_spec (q : Nat) [NeZero q] (hq1 : 2 < q) (hq64 : q - 1 < 2 ^ 64)
    (hFermat : ∀ x : Fin q, x ≠ 0 → x ^ (q - 1) = 1)
    (a : Fin q) (ha : a ≠ 0) : invFq q a * a = 1 ∧ a * invFq q a = 1 := by
  have e : invFq q a = a ^ (q - 2) := by
    unfold invFq
    rw [modPowGen_spec (by omega) a (q - 2) (by omega)]
    exact Fin.ext (Nat.mod_eq_of_lt (Fin.isLt _))
  have hl : invFq q a * a = 1 := by
    rw [e, ← Semiring.pow_succ, show q - 2 + 1 = q - 1 by omega]
    exact hFermat a ha
  exact ⟨hl, by rw [fin_mul_comm, hl]⟩

/-- Quadratic nonresidue criterion: if `q` is an odd prime (`2 < q`, `q % 2 = 1`) and
    `z^{(q - 1) / 2} ≠ 1`, then `x * x ≠ z` for every `x : Fin q`! -/
theorem nonSquare_of_euler_criterion (q : Nat) [NeZero q]
    (hq2 : 2 < q) (hqOdd : q % 2 = 1)
    (hFermat : ∀ x : Fin q, x ≠ 0 → x ^ (q - 1) = 1)
    (z : Fin q) (hz0 : z ≠ 0) (hEuler : z ^ ((q - 1) / 2) ≠ 1) :
    ∀ x : Fin q, x * x ≠ z := by
  intro x hx
  have hx0 : x ≠ 0 := by
    intro e; subst e
    rw [Semiring.zero_mul] at hx
    exact hz0 hx.symm
  apply hEuler
  have h2 : x ^ 2 = z := by
    rw [show (2 : Nat) = 1 + 1 from rfl, Semiring.pow_succ, Semiring.pow_one, hx]
  rw [← h2, ← fin_pow_mul, show 2 * ((q - 1) / 2) = q - 1 by omega]
  exact hFermat x hx0

/-- Pure-`Int` 8-degree negacyclic polynomial `a(Y) ∈ ℤ[Y]/(Y^8 + 1)` represented as `Fin 8 → Int`. -/
abbrev Poly8Int := Fin 8 → Int

/-- Negacyclic multiplication in `ℤ[Y]/(Y^8 + 1)`. -/
def mulPoly8Int (a b : Poly8Int) : Poly8Int :=
  fun k =>
    sumR 8 (fun i =>
      let j := if i ≤ k.val then k.val - i else k.val + 8 - i
      let sgn : Int := if i ≤ k.val then 1 else -1
      sgn * a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩)

/-- Galois conjugate `gal_8(a, u)(Y) = a(Y^u) mod (Y^8 + 1)` for odd `u`. -/
def galPoly8Int (a : Poly8Int) (u : Nat) : Poly8Int :=
  fun k =>
    sumR 8 (fun i =>
      let m := (i * u) % 16
      if m = k.val then a ⟨i % 8, Nat.mod_lt _ (by decide)⟩
      else if m = k.val + 8 then -a ⟨i % 8, Nat.mod_lt _ (by decide)⟩
      else 0)

/-- Full 8-fold Galois norm `N_8(a) ∈ ℤ` of `a(Y) ∈ ℤ[Y]/(Y^8 + 1)`:
    `P_1 = a * gal(a, 15)`, `P_2 = P_1 * gal(P_1, 7)`, `P_3 = P_2 * gal(P_2, 5)`, `N_8(a) = P_3(0)`. -/
def norm8ChainPoly (a : Poly8Int) : Poly8Int :=
  let p1 := mulPoly8Int a (galPoly8Int a 15)
  let p2 := mulPoly8Int p1 (galPoly8Int p1 7)
  mulPoly8Int p2 (galPoly8Int p2 5)

def norm8Int (a : Poly8Int) : Int :=
  (norm8ChainPoly a) ⟨0, by decide⟩

/-- Infinite descent over `Nat`: `2 * (p^2 + q^2) = u_0^2 + u_1^2` and `2(p^2 - q^2) = u_0^2 - u_1^2`
    (i.e. `u_0^2 = 2 p^2` and `u_1^2 = 2 q^2` in `ℤ`) forces `p = q = 0`!
    WAIT: `2(p + q i)^2 = (u_0 + u_1 i)^2` in `ℤ[i]` gives:
    real part `2(p^2 - q^2) = u_0^2 - u_1^2` and norm `2(p^2 + q^2) = u_0^2 + u_1^2`?
    NO! Norm of `2 * z^2` is `|2|^2 * |z|^4 = 4 * (p^2 + q^2)^2 = (u_0^2 + u_1^2)^2`, so
    `2 * (p^2 + q^2) = u_0^2 + u_1^2`! Adding `2(p^2 - q^2) = u_0^2 - u_1^2` and
    `2(p^2 + q^2) = u_0^2 + u_1^2` gives `4 p^2 = 2 u_0^2 ⟹ u_0^2 = 2 p^2` and `u_1^2 = 2 q^2`!! -/
theorem int_sq_eq_two_sq_zero (x y : Int) (h : x * x = 2 * (y * y)) :
    x = 0 ∧ y = 0 := by
  suffices hNat : ∀ (s : Nat) (a b : Int), a.natAbs + b.natAbs ≤ s →
      a * a = 2 * (b * b) → a = 0 ∧ b = 0 from
    hNat (x.natAbs + y.natAbs) x y (Nat.le_refl _) h
  intro s; induction s using Nat.strongRecOn with
  | ind s ih =>
    intro a b hsum heq
    by_cases hb0 : b = 0
    · subst hb0
      have ha2 : a * a = 0 := by omega
      rcases Int.mul_eq_zero.mp ha2 with ha0 | ha0 <;> exact ⟨ha0, rfl⟩
    · exfalso
      -- `a * a` is even, so `a` must be even (`a = 2 * a1`):
      have haEven : a % 2 = 0 := by
        have hm : (a * a) % 2 = 0 := by omega
        have hrem : a % 2 = 0 ∨ a % 2 = 1 := by omega
        rcases hrem with h0 | h1
        · exact h0
        · have : (a * a) % 2 = ((a % 2) * (a % 2)) % 2 := Int.mul_emod a a 2
          rw [h1] at this; omega
      let a1 : Int := a / 2
      have haEq : a = 2 * a1 := by dsimp only [a1]; omega
      have hbEq : b * b = 2 * (a1 * a1) := by
        have hmul : (2 * a1) * (2 * a1) = 2 * (2 * (a1 * a1)) := by grind only
        rw [haEq, hmul] at heq
        omega
      have ha1_nz : a1 ≠ 0 := by
        intro h0
        rw [h0] at hbEq
        have hb2 : b * b = 0 := by omega
        rcases Int.mul_eq_zero.mp hb2 with h | h <;> exact hb0 h
      have hlt : b.natAbs + a1.natAbs < s := by
        have ha1_pos : 0 < a1.natAbs := Int.natAbs_pos.mpr ha1_nz
        have ha_abs : a.natAbs = 2 * a1.natAbs := by
          rw [haEq, Int.natAbs_mul]; rfl
        omega
      have ⟨hbZ, _⟩ := ih (b.natAbs + a1.natAbs) hlt b a1 (Nat.le_refl _) hbEq
      exact hb0 hbZ

private theorem int_sq_eq_sq_factor (X Y : Int) (h : X * X = Y * Y) :
    (X - Y) * (X + Y) = 0 := by
  grind only

/-- **Exact Bounds & Non-Vanishing of the 8-Degree Negacyclic Norm (`norm8Int_pos_and_upper_bound`)**:
For every `a ∈ ℤ[Y]/(Y^8 + 1)` and coefficient bound `B : Nat` (`∀ i : Fin 8, |a i| ≤ B`):
1. Every non-constant coefficient of `norm8ChainPoly a` is identically `0` over `ℤ`,
2. `0 ≤ norm8Int a` and `norm8Int a ≤ 4096 * ((B : Int) ^ 8)`,
3. If `∃ i : Fin 8, a i ≠ 0`, then **`0 < norm8Int a`** strictly! -/
theorem norm8Int_pos_and_upper_bound (a : Poly8Int) (B : Nat)
    (hB : ∀ i : Fin 8, (a i).natAbs ≤ B) :
    (∀ k : Fin 8, k.val ≠ 0 → norm8ChainPoly a k = 0) ∧
    0 ≤ norm8Int a ∧
    norm8Int a ≤ 4096 * ((B : Int) ^ 8) ∧
    ((∃ i : Fin 8, a i ≠ 0) → 0 < norm8Int a) := by
  let a0 := a ⟨0, by decide⟩; let a1 := a ⟨1, by decide⟩
  let a2 := a ⟨2, by decide⟩; let a3 := a ⟨3, by decide⟩
  let a4 := a ⟨4, by decide⟩; let a5 := a ⟨5, by decide⟩
  let a6 := a ⟨6, by decide⟩; let a7 := a ⟨7, by decide⟩
  -- Unroll `mulPoly8Int` and `galPoly8Int` explicitly into closed ring expressions over `a0 .. a7`:
  let p1 := mulPoly8Int a (galPoly8Int a 15)
  let p2 := mulPoly8Int p1 (galPoly8Int p1 7)
  let p3 := norm8ChainPoly a
  have hp1_0 : p1 ⟨0, by decide⟩ = a0*a0 + a1*a1 + a2*a2 + a3*a3 + a4*a4 + a5*a5 + a6*a6 + a7*a7 := by
    simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_1 : p1 ⟨1, by decide⟩ = a1*a0 + a2*a1 + a3*a2 + a4*a3 + a5*a4 + a6*a5 + a7*a6 - a0*a7 := by
    simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_2 : p1 ⟨2, by decide⟩ = a2*a0 + a3*a1 + a4*a2 + a5*a3 + a6*a4 + a7*a5 - a0*a6 - a1*a7 := by
    simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_3 : p1 ⟨3, by decide⟩ = a3*a0 + a4*a1 + a5*a2 + a6*a3 + a7*a4 - a0*a5 - a1*a6 - a2*a7 := by
    simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_4 : p1 ⟨4, by decide⟩ = 0 := by
    simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_5 : p1 ⟨5, by decide⟩ = -(p1 ⟨3, by decide⟩) := by
    rw [hp1_3]; simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_6 : p1 ⟨6, by decide⟩ = -(p1 ⟨2, by decide⟩) := by
    rw [hp1_2]; simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  have hp1_7 : p1 ⟨7, by decide⟩ = -(p1 ⟨1, by decide⟩) := by
    rw [hp1_1]; simp (config := { decide := true }) only [p1, mulPoly8Int, galPoly8Int, sumR]; grind only
  let b0 := p1 ⟨0, by decide⟩
  let b1 := p1 ⟨1, by decide⟩
  let b2 := p1 ⟨2, by decide⟩
  let b3 := p1 ⟨3, by decide⟩
  have hp2_0 : p2 ⟨0, by decide⟩ = b0*b0 + 2*(b2*b2) - 2*(b1*b1) - 2*(b3*b3) := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_1 : p2 ⟨1, by decide⟩ = 0 := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_2 : p2 ⟨2, by decide⟩ = 2*(b0*b2) - b1*b1 - 2*(b1*b3) + b3*b3 := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_3 : p2 ⟨3, by decide⟩ = 0 := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_4 : p2 ⟨4, by decide⟩ = 0 := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_5 : p2 ⟨5, by decide⟩ = 0 := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_6 : p2 ⟨6, by decide⟩ = -(p2 ⟨2, by decide⟩) := by
    rw [hp2_2]; simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  have hp2_7 : p2 ⟨7, by decide⟩ = 0 := by
    simp (config := { decide := true }) only [p2, mulPoly8Int, galPoly8Int, sumR]
    rw [hp1_4, hp1_5, hp1_6, hp1_7]; grind only
  let c0 := p2 ⟨0, by decide⟩
  let c2 := p2 ⟨2, by decide⟩
  have hp3_0 : norm8Int a = c0*c0 - 2*(c2*c2) := by
    unfold norm8Int norm8ChainPoly
    change mulPoly8Int p2 (galPoly8Int p2 5) ⟨0, by decide⟩ = c0*c0 - 2*(c2*c2)
    simp (config := { decide := true }) only [mulPoly8Int, galPoly8Int, sumR]
    rw [hp2_1, hp2_3, hp2_4, hp2_5, hp2_6, hp2_7]; grind only
  have hp3_vanish : ∀ k : Fin 8, k.val ≠ 0 → norm8ChainPoly a k = 0 := by
    intro ⟨kv, hkl⟩ hne
    dsimp only at hne
    have hcases : kv = 1 ∨ kv = 2 ∨ kv = 3 ∨ kv = 4 ∨ kv = 5 ∨ kv = 6 ∨ kv = 7 := by omega
    rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> {
      unfold norm8ChainPoly
      change mulPoly8Int p2 (galPoly8Int p2 5) _ = 0
      simp (config := { decide := true }) only [mulPoly8Int, galPoly8Int, sumR]
      rw [hp2_1, hp2_3, hp2_4, hp2_5, hp2_6, hp2_7]; grind only
    }
  -- General 4-tuple sum-of-2-squares identity `(x0^2+x1^2+x2^2+x3^2)^2 - 2*(x0(x1-x3)+x2(x1+x3))^2 = (x0^2-x2^2+2x1x3)^2 + (2x0x2-x1^2+x3^2)^2`!
  have hQuad4 : ∀ (x0 x1 x2 x3 : Int),
      (x0*x0 + x1*x1 + x2*x2 + x3*x3) * (x0*x0 + x1*x1 + x2*x2 + x3*x3) -
        2 * ((x0*(x1 - x3) + x2*(x1 + x3)) * (x0*(x1 - x3) + x2*(x1 + x3))) =
      (x0*x0 - x2*x2 + 2*x1*x3) * (x0*x0 - x2*x2 + 2*x1*x3) +
      (2*x0*x2 - x1*x1 + x3*x3) * (2*x0*x2 - x1*x1 + x3*x3) := by
    intros; grind only
  -- Half-degree polynomial `F(Z) = E(Z)^2 - Z * O(Z)^2 mod (Z^4 + 1)`:
  let es0 := a0*a0 - a4*a4 - 2*a2*a6
  let es1 := 2*a0*a2 - 2*a4*a6
  let es2 := 2*a0*a4 + a2*a2 - a6*a6
  let es3 := 2*a0*a6 + 2*a2*a4
  let os0 := a1*a1 - a5*a5 - 2*a3*a7
  let os1 := 2*a1*a3 - 2*a5*a7
  let os2 := 2*a1*a5 + a3*a3 - a7*a7
  let os3 := 2*a1*a7 + 2*a3*a5
  let f0 := es0 + os3
  let f1 := es1 - os0
  let f2 := es2 - os1
  let f3 := es3 - os2
  let SF := f0*f0 + f1*f1 + f2*f2 + f3*f3
  let TF := f0*(f1 - f3) + f2*(f1 + f3)
  let be0 := a0*a0 + a2*a2 + a4*a4 + a6*a6
  let bo0 := a1*a1 + a3*a3 + a5*a5 + a7*a7
  let be2 := a0*(a2 - a6) + a4*(a2 + a6)
  let bo2 := a1*(a3 - a7) + a5*(a3 + a7)
  have hb0Eq : b0 = be0 + bo0 := by dsimp only [b0, be0, bo0]; rw [hp1_0]; grind only
  have hb2Eq : b2 = be2 + bo2 := by dsimp only [b2, be2, bo2]; rw [hp1_2]; grind only
  have hSF_eq_c0 : SF = c0 := by
    have hePart : es0*es0 + es1*es1 + es2*es2 + es3*es3 = be0*be0 + 2*(be2*be2) := by
      dsimp only [es0, es1, es2, es3, be0, be2]; grind only
    have hoPart : os0*os0 + os1*os1 + os2*os2 + os3*os3 = bo0*bo0 + 2*(bo2*bo2) := by
      dsimp only [os0, os1, os2, os3, bo0, bo2]; grind only
    have hCrossPart : 2*(es0*os3 - es1*os0 - es2*os1 - es3*os2) =
        2*(be0*bo0) + 4*(be2*bo2) - 2*(b1*b1) - 2*(b3*b3) := by
      dsimp only [es0, es1, es2, es3, os0, os1, os2, os3, be0, bo0, be2, bo2, b1, b3]
      rw [hp1_1, hp1_3]
      grind (ringSteps := 1000000) only
    have hSplitSF : SF = (es0*es0 + es1*es1 + es2*es2 + es3*es3) +
        (os0*os0 + os1*os1 + os2*os2 + os3*os3) +
        2*(es0*os3 - es1*os0 - es2*os1 - es3*os2) := by
      dsimp only [SF, f0, f1, f2, f3]; grind only
    dsimp only [c0]
    rw [hp2_0, hb0Eq, hb2Eq, hSplitSF, hePart, hoPart, hCrossPart]
    grind only
  have hTF_eq_c2 : TF * TF = c2 * c2 := by
    have hTF : TF = c2 := by
      have heT : es0*(es1 - es3) + es2*(es1 + es3) = 2*(be0*be2) := by
        dsimp only [es0, es1, es2, es3, be0, be2]; grind only
      have hoT : os3*(-os0 + os2) - os1*(-os0 - os2) = 2*(bo0*bo2) := by
        dsimp only [os0, os1, os2, os3, bo0, bo2]; grind only
      have hCrossT : es0*(-os0 + os2) + os3*(es1 - es3) + es2*(-os0 - os2) - os1*(es1 + es3) =
          2*(be0*bo2 + bo0*be2) - b1*b1 - 2*(b1*b3) + b3*b3 := by
        dsimp only [es0, es1, es2, es3, os0, os1, os2, os3, be0, bo0, be2, bo2, b1, b3]
        rw [hp1_1, hp1_3]
        grind (ringSteps := 1000000) only
      have hSplitTF : TF = (es0*(es1 - es3) + es2*(es1 + es3)) +
          (os3*(-os0 + os2) - os1*(-os0 - os2)) +
          (es0*(-os0 + os2) + os3*(es1 - es3) + es2*(-os0 - os2) - os1*(es1 + es3)) := by
        dsimp only [TF, f0, f1, f2, f3]; grind only
      dsimp only [c2]
      rw [hp2_2, hb0Eq, hb2Eq, hSplitTF, heT, hoT, hCrossT]
      grind only
    rw [hTF]
  have hN_eq_F : norm8Int a =
      (f0*f0 - f2*f2 + 2*f1*f3) * (f0*f0 - f2*f2 + 2*f1*f3) +
      (2*f0*f2 - f1*f1 + f3*f3) * (2*f0*f2 - f1*f1 + f3*f3) := by
    rw [hp3_0, ← hSF_eq_c0, ← hTF_eq_c2]
    exact hQuad4 f0 f1 f2 f3
  have hSqNonneg : ∀ x : Int, 0 ≤ x * x := fun x => mul_self_nonneg x
  have hN_nonneg : 0 ≤ norm8Int a := by
    rw [hN_eq_F]; have := hSqNonneg (f0*f0 - f2*f2 + 2*f1*f3); have := hSqNonneg (2*f0*f2 - f1*f1 + f3*f3); omega
  -- Helper: if `0 ≤ X0`, `0 ≤ Y0`, `0 ≤ X0^2 - 2 X1^2`, `0 ≤ Y0^2 - 2 Y1^2`, then `X0^2 - 2 X1^2 ≤ (X0 + Y0)^2 - 2 (X1 + Y1)^2`!
  have hMinkowski2 : ∀ (X0 X1 Y0 Y1 : Int),
      0 ≤ X0 → 0 ≤ Y0 → 0 ≤ X0*X0 - 2*(X1*X1) → 0 ≤ Y0*Y0 - 2*(Y1*Y1) →
      X0*X0 - 2*(X1*X1) ≤ (X0 + Y0)*(X0 + Y0) - 2*((X1 + Y1)*(X1 + Y1)) := by
    intro X0 X1 Y0 Y1 hX0 hY0 hX hY
    have hProdSq : (2*X1*Y1) * (2*X1*Y1) ≤ (X0*Y0) * (X0*Y0) := by
      have e1 : (2*X1*Y1) * (2*X1*Y1) = (2*(X1*X1)) * (2*(Y1*Y1)) := by grind only
      have e2 : (X0*Y0) * (X0*Y0) = (X0*X0) * (Y0*Y0) := by grind only
      rw [e1, e2]
      have l1 : 2*(X1*X1) ≤ X0*X0 := by omega
      have l2 : 2*(Y1*Y1) ≤ Y0*Y0 := by omega
      have p1 : (2*(X1*X1)) * (2*(Y1*Y1)) ≤ (X0*X0) * (2*(Y1*Y1)) :=
        Int.mul_le_mul_of_nonneg_right l1 (by have := hSqNonneg Y1; omega)
      have p2 : (X0*X0) * (2*(Y1*Y1)) ≤ (X0*X0) * (Y0*Y0) :=
        Int.mul_le_mul_of_nonneg_left l2 (hSqNonneg X0)
      omega
    have hXY_nonneg : 0 ≤ X0 * Y0 := Int.mul_nonneg hX0 hY0
    have hCross : 2 * X1 * Y1 ≤ X0 * Y0 := by
      by_cases hgt : X0 * Y0 < 2 * X1 * Y1
      · exfalso
        have s1 : (X0*Y0) * (X0*Y0) ≤ (X0*Y0) * (2*X1*Y1) :=
          Int.mul_le_mul_of_nonneg_left (by omega) hXY_nonneg
        have s2 : (X0*Y0) * (2*X1*Y1) < (2*X1*Y1) * (2*X1*Y1) :=
          Int.mul_lt_mul_of_pos_right hgt (by omega)
        omega
      · omega
    have hExpand : (X0 + Y0)*(X0 + Y0) - 2*((X1 + Y1)*(X1 + Y1)) - (X0*X0 - 2*(X1*X1)) =
        2 * (X0*Y0 - 2*X1*Y1) + (Y0*Y0 - 2*(Y1*Y1)) := by grind only
    omega
  -- Upper bound `norm8Int a ≤ (b0^2 - 2 b2^2)^2 ≤ b0^4 ≤ (8 B^2)^4 = 4096 B^8`!
  have hb0_ge_2b2 : 0 ≤ b0*b0 - 2*(b2*b2) := by
    have hbe0 : 0 ≤ be0 := by
      have := hSqNonneg a0; have := hSqNonneg a2; have := hSqNonneg a4; have := hSqNonneg a6; omega
    have hbo0 : 0 ≤ bo0 := by
      have := hSqNonneg a1; have := hSqNonneg a3; have := hSqNonneg a5; have := hSqNonneg a7; omega
    have hbe : 0 ≤ be0*be0 - 2*(be2*be2) := by
      have he := hQuad4 a0 a2 a4 a6
      have := hSqNonneg (a0*a0 - a4*a4 + 2*a2*a6)
      have := hSqNonneg (2*a0*a4 - a2*a2 + a6*a6)
      dsimp only [be0, be2]; omega
    have hbo : 0 ≤ bo0*bo0 - 2*(bo2*bo2) := by
      have ho := hQuad4 a1 a3 a5 a7
      have := hSqNonneg (a1*a1 - a5*a5 + 2*a3*a7)
      have := hSqNonneg (2*a1*a5 - a3*a3 + a7*a7)
      dsimp only [bo0, bo2]; omega
    rw [hb0Eq, hb2Eq]
    exact Int.le_trans hbe (hMinkowski2 be0 be2 bo0 bo2 hbe0 hbo0 hbe hbo)
  have hc0_nonneg : 0 ≤ c0 := by
    rw [← hSF_eq_c0]
    have := hSqNonneg f0; have := hSqNonneg f1; have := hSqNonneg f2; have := hSqNonneg f3; omega
  have hY0_nonneg : 0 ≤ 2*(b1*b1 + b3*b3) := by
    have := hSqNonneg b1; have := hSqNonneg b3; omega
  have hY_cone : 0 ≤ (2*(b1*b1 + b3*b3))*(2*(b1*b1 + b3*b3)) - 2*((b1*b1 + 2*(b1*b3) - b3*b3)*(b1*b1 + 2*(b1*b3) - b3*b3)) := by
    have hid : (2*(b1*b1 + b3*b3))*(2*(b1*b1 + b3*b3)) - 2*((b1*b1 + 2*(b1*b3) - b3*b3)*(b1*b1 + 2*(b1*b3) - b3*b3)) =
        2 * ((b1*b1 - 2*(b1*b3) - b3*b3) * (b1*b1 - 2*(b1*b3) - b3*b3)) := by grind only
    rw [hid]; have := hSqNonneg (b1*b1 - 2*(b1*b3) - b3*b3); omega
  have hN_le_b04 : norm8Int a ≤ (b0 * b0) * (b0 * b0) := by
    have hm := hMinkowski2 c0 c2 (2*(b1*b1 + b3*b3)) (b1*b1 + 2*(b1*b3) - b3*b3)
      hc0_nonneg hY0_nonneg (by rw [← hp3_0]; exact hN_nonneg) hY_cone
    have hSum0 : c0 + 2*(b1*b1 + b3*b3) = b0*b0 + 2*(b2*b2) := by dsimp only [c0]; rw [hp2_0]; grind only
    have hSum1 : c2 + (b1*b1 + 2*(b1*b3) - b3*b3) = 2*b0*b2 := by dsimp only [c2]; rw [hp2_2]; grind only
    rw [hSum0, hSum1, ← hp3_0] at hm
    have hDiffSq : (b0*b0 + 2*(b2*b2))*(b0*b0 + 2*(b2*b2)) - 2*((2*b0*b2)*(2*b0*b2)) =
        (b0*b0 - 2*(b2*b2))*(b0*b0 - 2*(b2*b2)) := by grind only
    rw [hDiffSq] at hm
    have hleB0 : b0*b0 - 2*(b2*b2) ≤ b0*b0 := by have := hSqNonneg b2; omega
    have hSqLe : (b0*b0 - 2*(b2*b2))*(b0*b0 - 2*(b2*b2)) ≤ (b0*b0)*(b0*b0) := by
      have s1 := Int.mul_le_mul_of_nonneg_left hleB0 hb0_ge_2b2
      have s2 := Int.mul_le_mul_of_nonneg_right hleB0 (hSqNonneg b0)
      omega
    omega
  have hb0_le_8B2 : b0 ≤ 8 * ((B : Int) * (B : Int)) := by
    have hCoord : ∀ i : Fin 8, a i * a i ≤ (B : Int) * (B : Int) := by
      intro i
      have hi := hB i
      have hAbsSq : a i * a i = ((a i).natAbs : Int) * ((a i).natAbs : Int) := by
        rcases Int.natAbs_eq (a i) with h | h
        · conv => lhs; rw [h]
        · conv => lhs; rw [h]
          rw [Int.neg_mul_neg]
      rw [hAbsSq]
      have hle : ((a i).natAbs : Int) ≤ (B : Int) := Int.ofNat_le.mpr hi
      have s1 := Int.mul_le_mul_of_nonneg_left hle (Int.natCast_nonneg B)
      have s2 := Int.mul_le_mul_of_nonneg_right hle (Int.natCast_nonneg (a i).natAbs)
      omega
    have c0' := hCoord ⟨0, by decide⟩
    have c1' := hCoord ⟨1, by decide⟩
    have c2' := hCoord ⟨2, by decide⟩
    have c3' := hCoord ⟨3, by decide⟩
    have c4' := hCoord ⟨4, by decide⟩
    have c5' := hCoord ⟨5, by decide⟩
    have c6' := hCoord ⟨6, by decide⟩
    have c7' := hCoord ⟨7, by decide⟩
    dsimp only [b0]; rw [hp1_0]; dsimp only [a0, a1, a2, a3, a4, a5, a6, a7] at *
    omega
  have hUpper : norm8Int a ≤ 4096 * ((B : Int) ^ 8) := by
    have hb0_nn : 0 ≤ b0 := by
      dsimp only [b0]; rw [hp1_0]
      have := hSqNonneg a0; have := hSqNonneg a1; have := hSqNonneg a2; have := hSqNonneg a3
      have := hSqNonneg a4; have := hSqNonneg a5; have := hSqNonneg a6; have := hSqNonneg a7
      omega
    let BB := 8 * ((B : Int) * (B : Int))
    have hBB_nn : 0 ≤ BB := by dsimp only [BB]; have := hSqNonneg (B : Int); omega
    have hb02 : b0 * b0 ≤ BB * BB :=
      Int.le_trans (Int.mul_le_mul_of_nonneg_left hb0_le_8B2 hb0_nn)
        (Int.mul_le_mul_of_nonneg_right hb0_le_8B2 hBB_nn)
    have hb04 : (b0 * b0) * (b0 * b0) ≤ (BB * BB) * (BB * BB) :=
      Int.le_trans (Int.mul_le_mul_of_nonneg_left hb02 (hSqNonneg b0))
        (Int.mul_le_mul_of_nonneg_right hb02 (hSqNonneg BB))
    have hBB4 : (BB * BB) * (BB * BB) = 4096 * ((B : Int) ^ 8) := by
      dsimp only [BB]
      have hp8 : (B : Int) ^ 8 = ((B : Int) * (B : Int)) * ((B : Int) * (B : Int)) *
          (((B : Int) * (B : Int)) * ((B : Int) * (B : Int))) := by
        show (B : Int) ^ 8 = _
        simp [Int.pow_succ]
        ac_rfl
      rw [hp8]; ac_rfl
    rw [hBB4] at hb04
    exact Int.le_trans hN_le_b04 hb04
  refine ⟨hp3_vanish, hN_nonneg, hUpper, ?_⟩
  -- Strict positivity: suppose `norm8Int a = 0` and derive `a0 = ... = a7 = 0`!
  intro ⟨i_nz, hi_nz⟩
  by_cases hZero : norm8Int a = 0
  · exfalso
    -- Step 1: `norm8Int a = 0` forces `SF^2 = 2 TF^2`, hence `SF = 0`, hence `f0 = f1 = f2 = f3 = 0`!
    have hSF_TF : SF * SF = 2 * (TF * TF) := by
      rw [hSF_eq_c0, hTF_eq_c2]; omega
    have hSF0 : SF = 0 := (int_sq_eq_two_sq_zero SF TF hSF_TF).1
    have hf0 : f0 = 0 ∧ f1 = 0 ∧ f2 = 0 ∧ f3 = 0 := by
      dsimp only [SF] at hSF0
      have s0 := hSqNonneg f0; have s1 := hSqNonneg f1; have s2 := hSqNonneg f2; have s3 := hSqNonneg f3
      have z0 : f0 * f0 = 0 := by omega
      have z1 : f1 * f1 = 0 := by omega
      have z2 : f2 * f2 = 0 := by omega
      have z3 : f3 * f3 = 0 := by omega
      refine ⟨?_, ?_, ?_, ?_⟩
      · rcases Int.mul_eq_zero.mp z0 with h | h <;> exact h
      · rcases Int.mul_eq_zero.mp z1 with h | h <;> exact h
      · rcases Int.mul_eq_zero.mp z2 with h | h <;> exact h
      · rcases Int.mul_eq_zero.mp z3 with h | h <;> exact h
    -- Step 2: `F = 0` means `E(Z)^2 = Z * O(Z)^2` in `ℤ[Z]/(Z^4 + 1)`!
    let pe0 := a0*a0 - a4*a4 + 2*(a2*a6)
    let pe1 := 2*(a0*a4) - a2*a2 + a6*a6
    let po0 := a1*a1 - a5*a5 + 2*(a3*a7)
    let po1 := 2*(a1*a5) - a3*a3 + a7*a7
    let u0 := po0 + po1
    let u1 := po1 - po0
    have hNuE0 : es0*es0 - es2*es2 + 2*(es1*es3) = pe0*pe0 - pe1*pe1 := by
      dsimp only [es0, es1, es2, es3, pe0, pe1]; grind only
    have hNuE1 : 2*(es0*es2) - es1*es1 + es3*es3 = 2*(pe0*pe1) := by
      dsimp only [es0, es1, es2, es3, pe0, pe1]; grind only
    have hNuO0 : os0*os0 - os2*os2 + 2*(os1*os3) = po0*po0 - po1*po1 := by
      dsimp only [os0, os1, os2, os3, po0, po1]; grind only
    have hNuO1 : 2*(os0*os2) - os1*os1 + os3*os3 = 2*(po0*po1) := by
      dsimp only [os0, os1, os2, os3, po0, po1]; grind only
    have ⟨ef0, ef1, ef2, ef3⟩ := hf0
    have hes0 : es0 = -os3 := by dsimp only [f0] at ef0; omega
    have hes1 : es1 = os0 := by dsimp only [f1] at ef1; omega
    have hes2 : es2 = os1 := by dsimp only [f2] at ef2; omega
    have hes3 : es3 = os2 := by dsimp only [f3] at ef3; omega
    have hPeDiff : pe0*pe0 - pe1*pe1 = 2*(po0*po1) := by
      rw [← hNuE0, hes0, hes1, hes2, hes3, ← hNuO1]; grind only
    have hPeCross : 2*(pe0*pe1) = -(po0*po0 - po1*po1) := by
      rw [← hNuE1, hes0, hes1, hes2, hes3, ← hNuO0]; grind only
    have hReal : 2 * (pe0*pe0 - pe1*pe1) = u0*u0 - u1*u1 := by
      dsimp only [u0, u1]; rw [hPeDiff]; grind only
    have hNormEq : (pe0*pe0 + pe1*pe1) * (pe0*pe0 + pe1*pe1) = (po0*po0 + po1*po1) * (po0*po0 + po1*po1) := by
      calc (pe0*pe0 + pe1*pe1) * (pe0*pe0 + pe1*pe1)
          = (pe0*pe0 - pe1*pe1) * (pe0*pe0 - pe1*pe1) + (2*(pe0*pe1)) * (2*(pe0*pe1)) := by grind only
        _ = (2*(po0*po1)) * (2*(po0*po1)) + (-(po0*po0 - po1*po1)) * (-(po0*po0 - po1*po1)) := by
            rw [hPeDiff, hPeCross]
        _ = (po0*po0 + po1*po1) * (po0*po0 + po1*po1) := by grind only
    -- Since `pe0^2 + pe1^2 ≥ 0` and `po0^2 + po1^2 ≥ 0`, equal squares imply equal values!
    have hNormLin : pe0*pe0 + pe1*pe1 = po0*po0 + po1*po1 := by
      have hne1 : 0 ≤ pe0*pe0 + pe1*pe1 := by have := hSqNonneg pe0; have := hSqNonneg pe1; omega
      have hne2 : 0 ≤ po0*po0 + po1*po1 := by have := hSqNonneg po0; have := hSqNonneg po1; omega
      have hdiff := int_sq_eq_sq_factor (pe0*pe0 + pe1*pe1) (po0*po0 + po1*po1) hNormEq
      rcases Int.mul_eq_zero.mp hdiff with h1 | h2 <;> omega
    have huNorm : u0*u0 + u1*u1 = 2 * (pe0*pe0 + pe1*pe1) := by
      have : u0*u0 + u1*u1 = 2 * (po0*po0 + po1*po1) := by dsimp only [u0, u1]; grind only
      rw [this, hNormLin]
    -- Adding `u0^2 + u1^2 = 2(pe0^2 + pe1^2)` and `u0^2 - u1^2 = 2(pe0^2 - pe1^2)` gives `u0^2 = 2 pe0^2` and `u1^2 = 2 pe1^2`!
    have hu0_sq : u0 * u0 = 2 * (pe0 * pe0) := by omega
    have hu1_sq : u1 * u1 = 2 * (pe1 * pe1) := by omega
    have hpe0 : pe0 = 0 := (int_sq_eq_two_sq_zero u0 pe0 hu0_sq).2
    have hpe1 : pe1 = 0 := (int_sq_eq_two_sq_zero u1 pe1 hu1_sq).2
    have hu0 : u0 = 0 := (int_sq_eq_two_sq_zero u0 pe0 hu0_sq).1
    have hu1 : u1 = 0 := (int_sq_eq_two_sq_zero u1 pe1 hu1_sq).1
    have hpo0 : po0 = 0 := by dsimp only [u0, u1] at hu0 hu1; omega
    have hpo1 : po1 = 0 := by dsimp only [u0, u1] at hu0 hu1; omega
    -- Step 3: `pe0 = pe1 = 0` gives `se^2 = 2 te^2` by `hQuad4`, so `se = 0` (`a0=a2=a4=a6=0`); similarly `so = 0` (`a1=a3=a5=a7=0`)!
    let se := a0*a0 + a2*a2 + a4*a4 + a6*a6
    let te := a0*(a2 - a6) + a4*(a2 + a6)
    have hse_eq : se * se = 2 * (te * te) := by
      have hq := hQuad4 a0 a2 a4 a6
      have hpe0' : a0*a0 - a4*a4 + 2*a2*a6 = 0 := by dsimp only [pe0] at hpe0; grind only
      have hpe1' : 2*a0*a4 - a2*a2 + a6*a6 = 0 := by dsimp only [pe1] at hpe1; grind only
      dsimp only [se, te]
      rw [hpe0', hpe1'] at hq
      omega
    have hse0 : se = 0 := (int_sq_eq_two_sq_zero se te hse_eq).1
    let so := a1*a1 + a3*a3 + a5*a5 + a7*a7
    let to_ := a1*(a3 - a7) + a5*(a3 + a7)
    have hso_eq : so * so = 2 * (to_ * to_) := by
      have hq := hQuad4 a1 a3 a5 a7
      have hpo0' : a1*a1 - a5*a5 + 2*a3*a7 = 0 := by dsimp only [po0] at hpo0; grind only
      have hpo1' : 2*a1*a5 - a3*a3 + a7*a7 = 0 := by dsimp only [po1] at hpo1; grind only
      dsimp only [so, to_]
      rw [hpo0', hpo1'] at hq
      omega
    have hso0 : so = 0 := (int_sq_eq_two_sq_zero so to_ hso_eq).1
    have hall0 : ∀ idx : Fin 8, a idx = 0 := by
      dsimp only [se, so] at hse0 hso0
      have := hSqNonneg a0; have := hSqNonneg a2; have := hSqNonneg a4; have := hSqNonneg a6
      have := hSqNonneg a1; have := hSqNonneg a3; have := hSqNonneg a5; have := hSqNonneg a7
      have z0 : a0*a0 = 0 := by omega
      have z2 : a2*a2 = 0 := by omega
      have z4 : a4*a4 = 0 := by omega
      have z6 : a6*a6 = 0 := by omega
      have z1 : a1*a1 = 0 := by omega
      have z3 : a3*a3 = 0 := by omega
      have z5 : a5*a5 = 0 := by omega
      have z7 : a7*a7 = 0 := by omega
      have r0 : a0 = 0 := by rcases Int.mul_eq_zero.mp z0 with h | h <;> exact h
      have r1 : a1 = 0 := by rcases Int.mul_eq_zero.mp z1 with h | h <;> exact h
      have r2 : a2 = 0 := by rcases Int.mul_eq_zero.mp z2 with h | h <;> exact h
      have r3 : a3 = 0 := by rcases Int.mul_eq_zero.mp z3 with h | h <;> exact h
      have r4 : a4 = 0 := by rcases Int.mul_eq_zero.mp z4 with h | h <;> exact h
      have r5 : a5 = 0 := by rcases Int.mul_eq_zero.mp z5 with h | h <;> exact h
      have r6 : a6 = 0 := by rcases Int.mul_eq_zero.mp z6 with h | h <;> exact h
      have r7 : a7 = 0 := by rcases Int.mul_eq_zero.mp z7 with h | h <;> exact h
      intro ⟨iv, hil⟩
      have hc : iv = 0 ∨ iv = 1 ∨ iv = 2 ∨ iv = 3 ∨ iv = 4 ∨ iv = 5 ∨ iv = 6 ∨ iv = 7 := by omega
      rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · exact r0
      · exact r1
      · exact r2
      · exact r3
      · exact r4
      · exact r5
      · exact r6
      · exact r7
    exact hi_nz (hall0 i_nz)
  · omega

/-- Cyclotomic quotient ring `Rq q d = (ℤ/qℤ)[X]/(X^d + 1)` represented as `Fin d → Fin q`. -/
abbrev Rq (q d : Nat) := Fin d → Fin q

/-- Signed integer polynomial of degree `< d` mapped modulo `q` into `Rq q d`. -/
def intToRq (q d : Nat) [NeZero q] (g : Fin d → Int) : Rq q d :=
  fun i => Fin.ofNat q ((g i % (q : Int) + (q : Int)).toNat)

/-- Finite sum in `Fin q` over `[0, n)`. -/
def sumFq (q : Nat) [NeZero q] : Nat → (Nat → Fin q) → Fin q
  | 0, _ => 0
  | n + 1, f => sumFq q n f + f n

theorem sumFq_add (q : Nat) [NeZero q] (n : Nat) (f g : Nat → Fin q) :
    sumFq q n (fun i => f i + g i) = sumFq q n f + sumFq q n g := by
  induction n with
  | zero => simp [sumFq]
  | succ n ih =>
    simp only [sumFq, ih]
    apply Fin.ext
    change (((sumFq q n f).val + (sumFq q n g).val) % q + ((f n).val + (g n).val) % q) % q =
           (((sumFq q n f).val + (f n).val) % q + ((sumFq q n g).val + (g n).val) % q) % q
    simp only [Nat.add_mod_mod, Nat.mod_add_mod]
    congr 1; ac_rfl

theorem sumFq_mul_left (q : Nat) [NeZero q] (n : Nat) (c : Fin q) (f : Nat → Fin q) :
    sumFq q n (fun i => c * f i) = c * sumFq q n f := by
  induction n with
  | zero =>
    simp only [sumFq]
    apply Fin.ext; change 0 = (c.val * 0) % q; simp
  | succ n ih =>
    simp only [sumFq, ih]
    apply Fin.ext
    change ((c.val * (sumFq q n f).val) % q + (c.val * (f n).val) % q) % q =
           (c.val * (((sumFq q n f).val + (f n).val) % q)) % q
    rw [Nat.mod_add_mod, Nat.add_mod_mod, Nat.mul_mod, Nat.mod_mod_of_dvd _ (Nat.dvd_refl q),
        ← Nat.mul_mod, Nat.mul_add]

theorem sumFq_mul_right (q : Nat) [NeZero q] (n : Nat) (c : Fin q) (f : Nat → Fin q) :
    sumFq q n (fun i => f i * c) = sumFq q n f * c := by
  induction n with
  | zero =>
    simp only [sumFq]
    apply Fin.ext; change 0 = (0 * c.val) % q; simp
  | succ n ih =>
    simp only [sumFq, ih]
    apply Fin.ext
    change (((sumFq q n f).val * c.val) % q + ((f n).val * c.val) % q) % q =
           ((((sumFq q n f).val + (f n).val) % q) * c.val) % q
    rw [Nat.mod_add_mod, Nat.add_mod_mod, Nat.mul_mod, Nat.mod_mod_of_dvd _ (Nat.dvd_refl q),
        ← Nat.mul_mod, Nat.add_mul]

theorem sumFq_congr (q : Nat) [NeZero q] {n : Nat} {f g : Nat → Fin q}
    (h : ∀ i, i < n → f i = g i) : sumFq q n f = sumFq q n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumFq, ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumFq_swap (q : Nat) [NeZero q] (m n : Nat) (F : Nat → Nat → Fin q) :
    sumFq q m (fun i => sumFq q n (fun j => F i j)) =
    sumFq q n (fun j => sumFq q m (fun i => F i j)) := by
  induction m with
  | zero =>
    have h0 : ∀ k, sumFq q k (fun _ => (0 : Fin q)) = 0 := by
      intro k; induction k with
      | zero => rfl
      | succ k ihk => simp only [sumFq, ihk]; apply Fin.ext; simp
    exact (h0 n).symm
  | succ m ihm =>
    simp only [sumFq, ihm, ← sumFq_add]

/-- Negacyclic multiplication in `Rq q d = (ℤ/qℤ)[X]/(X^d + 1)` (`d > 0`). -/
def mulRq (q d : Nat) [NeZero q] [hd : NeZero d] (a b : Rq q d) : Rq q d :=
  fun k =>
    sumFq q d (fun i =>
      let j := if i ≤ k.val then k.val - i else k.val + d - i
      let term := a ⟨i % d, Nat.mod_lt _ (Nat.pos_of_ne_zero hd.out)⟩ *
                  b ⟨j % d, Nat.mod_lt _ (Nat.pos_of_ne_zero hd.out)⟩
      if i ≤ k.val then term else -term)

def oneRq (q d : Nat) [NeZero q] : Rq q d :=
  fun k => if k.val = 0 then 1 else 0

def zeroRq (q d : Nat) [NeZero q] : Rq q d :=
  fun _ => 0

/-- Constructive Capelli quadratic field tower `K_t = 𝔽_q[X]/(X^{2^t} - ζ)` (`Tower2 q t`):
    `K_0 = Fin q`, `K_{t+1} = K_t × K_t` representing `u_0 + X_t u_1` with `X_t^2 = Y_t`,
    `Y_0 = ζ`, and `Y_{t+1} = (0, 1) = X_t`! -/
def Tower2 (q : Nat) : Nat → Type
  | 0 => Fin q
  | t + 1 => Tower2 q t × Tower2 q t

def towerZero (q : Nat) [NeZero q] : (t : Nat) → Tower2 q t
  | 0 => (0 : Fin q)
  | t + 1 =>
    let z := towerZero q t
    (z, z)

def towerOne (q : Nat) [NeZero q] : (t : Nat) → Tower2 q t
  | 0 => (1 : Fin q)
  | t + 1 => (towerOne q t, towerZero q t)

def towerAdd (q : Nat) [NeZero q] : (t : Nat) → Tower2 q t → Tower2 q t → Tower2 q t
  | 0 => fun (a b : Fin q) => a + b
  | t + 1 =>
    let addT := towerAdd q t
    fun (a0, a1) (b0, b1) => (addT a0 b0, addT a1 b1)

def towerNeg (q : Nat) [NeZero q] : (t : Nat) → Tower2 q t → Tower2 q t
  | 0 => fun (a : Fin q) => -a
  | t + 1 =>
    let negT := towerNeg q t
    fun (a0, a1) => (negT a0, negT a1)

def towerSub (q : Nat) [NeZero q] (t : Nat) (a b : Tower2 q t) : Tower2 q t :=
  towerAdd q t a (towerNeg q t b)

/-- Multiplication by the tower generator `Y_t` (`Y_0 = ζ`, `Y_{t+1} = (0, 1)`):
    `(0 + 1 * X_t) * (a_0 + a_1 * X_t) = (Y_t * a_1) + a_0 * X_t`! -/
def towerMulY (q : Nat) [NeZero q] (zeta : Fin q) : (t : Nat) → Tower2 q t → Tower2 q t
  | 0 => fun (a : Fin q) => zeta * a
  | t + 1 => fun (a0, a1) => (towerMulY q zeta t a1, a0)

def towerMul (q : Nat) [NeZero q] (zeta : Fin q) :
    (t : Nat) → Tower2 q t → Tower2 q t → Tower2 q t
  | 0 => fun (a b : Fin q) => a * b
  | t + 1 =>
    let mulT := towerMul q zeta t
    let addT := towerAdd q t
    let mulYT := towerMulY q zeta t
    fun (a0, a1) (b0, b1) =>
      (addT (mulT a0 b0) (mulYT (mulT a1 b1)),
       addT (mulT a0 b1) (mulT a1 b0))

def towerScale (q : Nat) [NeZero q] (c : Fin q) : (t : Nat) → Tower2 q t → Tower2 q t
  | 0 => fun (a : Fin q) => c * a
  | t + 1 =>
    let scaleT := towerScale q c t
    fun (a0, a1) => (scaleT a0, scaleT a1)

/-- Relative quadratic norm `N_{K_{t+1} / K_t}(a_0, a_1) = a_0^2 - Y_t * a_1^2`. -/
def towerRelNorm (q : Nat) [NeZero q] (zeta : Fin q) (t : Nat)
    (u : Tower2 q (t + 1)) : Tower2 q t :=
  towerSub q t (towerMul q zeta t u.1 u.1) (towerMulY q zeta t (towerMul q zeta t u.2 u.2))

/-- Absolute norm `N_{K_t / 𝔽_q} : Tower2 q t → Fin q`. -/
def towerNorm0 (q : Nat) [NeZero q] (zeta : Fin q) : (t : Nat) → Tower2 q t → Fin q
  | 0 => fun (a : Fin q) => a
  | t + 1 => fun u => towerNorm0 q zeta t (towerRelNorm q zeta t u)

/-- Constructive field inverse in `Tower2 q t` via Capelli quadratic conjugation! -/
def towerInv (q : Nat) [NeZero q] (zeta : Fin q) : (t : Nat) → Tower2 q t → Tower2 q t
  | 0 => fun (a : Fin q) => invFq q a
  | t + 1 => fun u =>
    let nInv := towerInv q zeta t (towerRelNorm q zeta t u)
    (towerMul q zeta t u.1 nInv, towerNeg q t (towerMul q zeta t u.2 nInv))

/-- Ring laws & Capelli field-inversion theorem for `Tower2 q t`:
    whenever `q` is an odd prime (`2 < q`, `q % 2 = 1`, `q - 1 < 2^64`, Fermat holds) and
    NEITHER `zeta` NOR `-zeta` is a square in `Fin q`, every nonzero `u : Tower2 q t` has
    `towerNorm0 q zeta t u ≠ 0` and `towerMul q zeta t u (towerInv q zeta t u) = towerOne q t`! -/
theorem tower2_field_inv_spec (q : Nat) [NeZero q]
    (hq2 : 2 < q) (hqOdd : q % 2 = 1) (hq64 : q - 1 < 2 ^ 64)
    (hFermat : ∀ x : Fin q, x ≠ 0 → x ^ (q - 1) = 1)
    (zeta : Fin q)
    (hNoSqPos : ∀ x : Fin q, x * x ≠ zeta)
    (hNoSqNeg : ∀ x : Fin q, x * x ≠ -zeta) :
    ∀ (t : Nat) (u : Tower2 q t),
      u ≠ towerZero q t →
      towerNorm0 q zeta t u ≠ 0 ∧
      towerMul q zeta t u (towerInv q zeta t u) = towerOne q t ∧
      towerMul q zeta t (towerInv q zeta t u) u = towerOne q t := by
  -- First establish commutative ring laws on `Tower2 q t` by induction on `t`:
  have hFqAddComm : ∀ a b : Fin q, a + b = b + a := fun a b => by
    apply Fin.ext; change (a.val + b.val) % q = (b.val + a.val) % q; rw [Nat.add_comm]
  have hFqAddAssoc : ∀ a b c : Fin q, (a + b) + c = a + (b + c) := fun a b c => by
    apply Fin.ext
    change (((a.val + b.val) % q) + c.val) % q = (a.val + ((b.val + c.val) % q)) % q
    simp only [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
  have hFqAddZero : ∀ a : Fin q, a + 0 = a := fun a => by
    apply Fin.ext; change (a.val + 0) % q = a.val; simp [Nat.mod_eq_of_lt a.isLt]
  have hFqZeroAdd : ∀ a : Fin q, 0 + a = a := fun a => by rw [hFqAddComm, hFqAddZero]
  have hFqAddNeg : ∀ a : Fin q, a + (-a) = 0 := fun a => by
    apply Fin.ext
    by_cases ha : a.val = 0
    · change (a.val + (q - a.val) % q) % q = 0
      simp [ha]
    · change (a.val + (q - a.val) % q) % q = 0
      rw [Nat.mod_eq_of_lt (by omega : q - a.val < q), show a.val + (q - a.val) = q by omega, Nat.mod_self]
  have hFqMulComm : ∀ a b : Fin q, a * b = b * a := fin_mul_comm
  have hFqMulAssoc : ∀ a b c : Fin q, (a * b) * c = a * (b * c) := Semiring.mul_assoc
  have hFqMulOne : ∀ a : Fin q, a * 1 = a := Semiring.mul_one
  have hFqMulZero : ∀ a : Fin q, a * 0 = 0 := Semiring.mul_zero
  have hFqMulAdd : ∀ a b c : Fin q, a * (b + c) = a * b + a * c := Semiring.left_distrib
  have hFqNegVal : ∀ a : Fin q, (-a).val = (q - a.val) % q := fun _ => rfl
  have hFqMulNegR : ∀ a b : Fin q, a * (-b) = -(a * b) := fun a b => by
    -- `a * b + a * (-b) = a * (b + (-b)) = a * 0 = 0`, and cancellation of `a * b`!
    have hsum : a * b + a * (-b) = 0 := by
      rw [← hFqMulAdd, hFqAddNeg, hFqMulZero]
    have huniq : ∀ x y z : Fin q, x + y = 0 → x + z = 0 → y = z := fun x y z hy hz => by
      calc y = 0 + y := (hFqZeroAdd y).symm
        _ = (x + z) + y := by rw [hz]
        _ = z + (x + y) := by rw [hFqAddComm x z, hFqAddAssoc]
        _ = z + 0 := by rw [hy]
        _ = z := hFqAddZero z
    exact huniq (a * b) (a * (-b)) (-(a * b)) hsum (hFqAddNeg (a * b))
  have hAddComm : ∀ (t : Nat) (a b : Tower2 q t), towerAdd q t a b = towerAdd q t b a := by
    intro t; induction t with
    | zero => exact hFqAddComm
    | succ t ih => intro ⟨a0, a1⟩ ⟨b0, b1⟩; exact Prod.ext (ih a0 b0) (ih a1 b1)
  have hAddAssoc : ∀ (t : Nat) (a b c : Tower2 q t),
      towerAdd q t (towerAdd q t a b) c = towerAdd q t a (towerAdd q t b c) := by
    intro t; induction t with
    | zero => exact hFqAddAssoc
    | succ t ih => intro ⟨a0, a1⟩ ⟨b0, b1⟩ ⟨c0, c1⟩; exact Prod.ext (ih a0 b0 c0) (ih a1 b1 c1)
  have hAddZero : ∀ (t : Nat) (a : Tower2 q t), towerAdd q t a (towerZero q t) = a := by
    intro t; induction t with
    | zero => exact hFqAddZero
    | succ t ih => intro ⟨a0, a1⟩; exact Prod.ext (ih a0) (ih a1)
  have hZeroAdd : ∀ (t : Nat) (a : Tower2 q t), towerAdd q t (towerZero q t) a = a :=
    fun t a => by rw [hAddComm, hAddZero]
  have hAddNeg : ∀ (t : Nat) (a : Tower2 q t), towerAdd q t a (towerNeg q t a) = towerZero q t := by
    intro t; induction t with
    | zero => exact hFqAddNeg
    | succ t ih => intro ⟨a0, a1⟩; exact Prod.ext (ih a0) (ih a1)
  have hSubZeroEq : ∀ (t : Nat) (a b : Tower2 q t), towerSub q t a b = towerZero q t → a = b := by
    intro t a b h
    calc a = towerAdd q t a (towerZero q t) := (hAddZero t a).symm
      _ = towerAdd q t a (towerAdd q t (towerNeg q t b) b) := by
          rw [hAddComm t (towerNeg q t b) b, hAddNeg]
      _ = towerAdd q t (towerSub q t a b) b := (hAddAssoc t a (towerNeg q t b) b).symm
      _ = towerAdd q t (towerZero q t) b := by rw [h]
      _ = b := hZeroAdd t b
  have hMulYAdd : ∀ (t : Nat) (a b : Tower2 q t),
      towerMulY q zeta t (towerAdd q t a b) = towerAdd q t (towerMulY q zeta t a) (towerMulY q zeta t b) := by
    intro t; induction t with
    | zero => intro a b; exact hFqMulAdd zeta a b
    | succ t ih => intro ⟨a0, a1⟩ ⟨b0, b1⟩; exact Prod.ext (ih a1 b1) rfl
  have hMulYNeg : ∀ (t : Nat) (a : Tower2 q t),
      towerMulY q zeta t (towerNeg q t a) = towerNeg q t (towerMulY q zeta t a) := by
    intro t; induction t with
    | zero => intro a; exact hFqMulNegR zeta a
    | succ t ih => intro ⟨a0, a1⟩; exact Prod.ext (ih a1) rfl
  have hMulComm : ∀ (t : Nat) (a b : Tower2 q t),
      towerMul q zeta t a b = towerMul q zeta t b a := by
    intro t; induction t with
    | zero => exact hFqMulComm
    | succ t ih =>
      intro ⟨a0, a1⟩ ⟨b0, b1⟩
      dsimp only [towerMul]
      rw [ih a0 b0, ih a1 b1, ih a0 b1, ih a1 b0, hAddComm t (towerMul q zeta t b1 a0)]
  have hMulOne : ∀ (t : Nat) (a : Tower2 q t),
      towerMul q zeta t a (towerOne q t) = a := by
    have hMulZero : ∀ (t : Nat) (a : Tower2 q t),
        towerMul q zeta t a (towerZero q t) = towerZero q t := by
      intro t; induction t with
      | zero => exact hFqMulZero
      | succ t ih =>
        intro ⟨a0, a1⟩
        have hY0 : ∀ s, towerMulY q zeta s (towerZero q s) = towerZero q s := by
          intro s; induction s with
          | zero => exact hFqMulZero zeta
          | succ s ihs => exact Prod.ext ihs rfl
        dsimp only [towerMul, towerZero]
        rw [ih a0, ih a1, hY0 t, hAddZero]
    intro t; induction t with
    | zero => exact hFqMulOne
    | succ t ih =>
      intro ⟨a0, a1⟩
      have hY0 : ∀ s, towerMulY q zeta s (towerZero q s) = towerZero q s := by
        intro s; induction s with
        | zero => exact hFqMulZero zeta
        | succ s ihs => exact Prod.ext ihs rfl
      dsimp only [towerMul, towerOne]
      rw [ih a0, ih a1, hMulZero t a1, hMulZero t a0, hY0 t, hAddZero, hZeroAdd]
  have hMulYLinear : ∀ (t : Nat) (a b : Tower2 q t),
      towerMul q zeta t (towerMulY q zeta t a) b = towerMulY q zeta t (towerMul q zeta t a b) := by
    intro t; induction t with
    | zero => intro a b; exact hFqMulAssoc zeta a b
    | succ t ih =>
      intro ⟨a0, a1⟩ ⟨b0, b1⟩
      dsimp only [towerMulY, towerMul]
      refine Prod.ext ?_ ?_
      · rw [ih a1 b0, hMulYAdd, hAddComm t _ (towerMulY q zeta t (towerMul q zeta t a0 b1))]
      · rw [ih a1 b1, hAddComm t _ (towerMul q zeta t a0 b0)]
  have hMulAdd : ∀ (t : Nat) (a b c : Tower2 q t),
      towerMul q zeta t a (towerAdd q t b c) =
      towerAdd q t (towerMul q zeta t a b) (towerMul q zeta t a c) := by
    intro t; induction t with
    | zero => exact hFqMulAdd
    | succ t ih =>
      intro ⟨a0, a1⟩ ⟨b0, b1⟩ ⟨c0, c1⟩
      dsimp only [towerAdd, towerMul]
      have hFour : ∀ x1 x2 y1 y2 : Tower2 q t,
          towerAdd q t (towerAdd q t x1 y1) (towerAdd q t x2 y2) =
          towerAdd q t (towerAdd q t x1 x2) (towerAdd q t y1 y2) := by
        intro x1 x2 y1 y2
        rw [hAddAssoc, ← hAddAssoc t y1 x2 y2, hAddComm t y1 x2, hAddAssoc, ← hAddAssoc]
      refine Prod.ext ?_ ?_
      · rw [ih a0 b0 c0, ih a1 b1 c1, hMulYAdd, hFour]
      · rw [ih a0 b1 c1, ih a1 b0 c0, hFour]
  have hMulNegR : ∀ (t : Nat) (a b : Tower2 q t),
      towerMul q zeta t a (towerNeg q t b) = towerNeg q t (towerMul q zeta t a b) := by
    intro t a b
    have h0 : towerMul q zeta t a (towerZero q t) = towerZero q t := by
      have hs := hMulAdd t a (towerZero q t) (towerZero q t)
      rw [hAddZero t (towerZero q t)] at hs
      have h1 := congrArg (fun z => towerAdd q t z (towerNeg q t (towerMul q zeta t a (towerZero q t)))) hs
      rw [hAddAssoc, hAddNeg, hAddZero] at h1
      exact h1.symm
    have hsum : towerAdd q t (towerMul q zeta t a b) (towerMul q zeta t a (towerNeg q t b)) = towerZero q t := by
      rw [← hMulAdd, hAddNeg, h0]
    calc towerMul q zeta t a (towerNeg q t b)
        = towerAdd q t (towerZero q t) (towerMul q zeta t a (towerNeg q t b)) := (hZeroAdd _ _).symm
      _ = towerAdd q t (towerAdd q t (towerNeg q t (towerMul q zeta t a b)) (towerMul q zeta t a b))
            (towerMul q zeta t a (towerNeg q t b)) := by
            rw [hAddComm t (towerNeg q t _) _, hAddNeg]
      _ = towerAdd q t (towerNeg q t (towerMul q zeta t a b))
            (towerAdd q t (towerMul q zeta t a b) (towerMul q zeta t a (towerNeg q t b))) := hAddAssoc _ _ _ _
      _ = towerAdd q t (towerNeg q t (towerMul q zeta t a b)) (towerZero q t) := by rw [hsum]
      _ = towerNeg q t (towerMul q zeta t a b) := hAddZero _ _
  have hMulNegL : ∀ (t : Nat) (a b : Tower2 q t),
      towerMul q zeta t (towerNeg q t a) b = towerNeg q t (towerMul q zeta t a b) :=
    fun t a b => by rw [hMulComm, hMulNegR, hMulComm]
  have hNegNeg : ∀ (t : Nat) (a : Tower2 q t), towerNeg q t (towerNeg q t a) = a := by
    intro t a
    calc towerNeg q t (towerNeg q t a)
        = towerAdd q t (towerZero q t) (towerNeg q t (towerNeg q t a)) := (hZeroAdd _ _).symm
      _ = towerAdd q t (towerAdd q t a (towerNeg q t a)) (towerNeg q t (towerNeg q t a)) := by rw [hAddNeg]
      _ = towerAdd q t a (towerAdd q t (towerNeg q t a) (towerNeg q t (towerNeg q t a))) := hAddAssoc _ _ _ _
      _ = towerAdd q t a (towerZero q t) := by rw [hAddNeg]
      _ = a := hAddZero _ _
  have hMulAssoc : ∀ (t : Nat) (a b c : Tower2 q t),
      towerMul q zeta t (towerMul q zeta t a b) c = towerMul q zeta t a (towerMul q zeta t b c) := by
    intro t; induction t with
    | zero => exact hFqMulAssoc
    | succ t ih =>
      intro ⟨a0, a1⟩ ⟨b0, b1⟩ ⟨c0, c1⟩
      dsimp only [towerMul]
      have hAddL : ∀ x y z : Tower2 q t,
          towerMul q zeta t (towerAdd q t x y) z =
          towerAdd q t (towerMul q zeta t x z) (towerMul q zeta t y z) := by
        intro x y z; rw [hMulComm, hMulAdd, hMulComm t z x, hMulComm t z y]
      have hFour : ∀ x1 x2 y1 y2 : Tower2 q t,
          towerAdd q t (towerAdd q t x1 y1) (towerAdd q t x2 y2) =
          towerAdd q t (towerAdd q t x1 x2) (towerAdd q t y1 y2) := by
        intro x1 x2 y1 y2
        rw [hAddAssoc, ← hAddAssoc t y1 x2 y2, hAddComm t y1 x2, hAddAssoc, ← hAddAssoc]
      refine Prod.ext ?_ ?_ <;> dsimp only
      · rw [hAddL, hAddL, hMulAdd, hMulAdd,
            hMulYLinear t (towerMul q zeta t a1 b1) c0,
            hMulComm t a0 (towerMulY q zeta t (towerMul q zeta t b1 c1)),
            hMulYLinear, hMulComm t (towerMul q zeta t b1 c1) a0,
            hMulYAdd, hMulYAdd,
            ih, ih, ih, ih,
            hFour]
        congr 1
        exact hAddComm t _ _
      · rw [hAddL, hAddL, hMulAdd, hMulAdd,
            hMulYLinear t (towerMul q zeta t a1 b1) c1,
            hMulComm t a1 (towerMulY q zeta t (towerMul q zeta t b1 c1)),
            hMulYLinear, hMulComm t (towerMul q zeta t b1 c1) a1,
            ih, ih, ih, ih,
            hFour]
        congr 1
        exact hAddComm t _ _
  -- Multiplicativity of `towerRelNorm`: `N(u * v) = N(u) * N(v)`!
  have hRelNormMul : ∀ (t : Nat) (u v : Tower2 q (t + 1)),
      towerRelNorm q zeta t (towerMul q zeta (t + 1) u v) =
      towerMul q zeta t (towerRelNorm q zeta t u) (towerRelNorm q zeta t v) := by
    intro t ⟨a0, a1⟩ ⟨b0, b1⟩
    unfold towerRelNorm towerSub
    dsimp only [towerMul]
    have hAddL : ∀ x y z : Tower2 q t,
        towerMul q zeta t (towerAdd q t x y) z =
        towerAdd q t (towerMul q zeta t x z) (towerMul q zeta t y z) :=
      fun x y z => by rw [hMulComm, hMulAdd, hMulComm t z x, hMulComm t z y]
    -- Expand both sides and cancel the middle cross-term `2 Y a0 b0 a1 b1 - 2 Y a0 b1 a1 b0 = 0`!
    let A0 := towerMul q zeta t a0 a0
    let A1 := towerMul q zeta t a1 a1
    let B0 := towerMul q zeta t b0 b0
    let B1 := towerMul q zeta t b1 b1
    let C := towerMul q zeta t (towerMul q zeta t a0 b0) (towerMul q zeta t a1 b1)
    have hCross1 : towerMul q zeta t (towerMul q zeta t a0 b0) (towerMul q zeta t a0 b0) =
        towerMul q zeta t A0 B0 := by
      dsimp only [A0, B0]
      rw [hMulAssoc, ← hMulAssoc t b0 a0 b0, hMulComm t b0 a0, hMulAssoc, ← hMulAssoc]
    have hCross2 : towerMul q zeta t (towerMul q zeta t a1 b1) (towerMul q zeta t a1 b1) =
        towerMul q zeta t A1 B1 := by
      dsimp only [A1, B1]
      rw [hMulAssoc, ← hMulAssoc t b1 a1 b1, hMulComm t b1 a1, hMulAssoc, ← hMulAssoc]
    have hCross3 : towerMul q zeta t (towerMul q zeta t a0 b1) (towerMul q zeta t a0 b1) =
        towerMul q zeta t A0 B1 := by
      dsimp only [A0, B1]
      rw [hMulAssoc, ← hMulAssoc t b1 a0 b1, hMulComm t b1 a0, hMulAssoc, ← hMulAssoc]
    have hCross4 : towerMul q zeta t (towerMul q zeta t a1 b0) (towerMul q zeta t a1 b0) =
        towerMul q zeta t A1 B0 := by
      dsimp only [A1, B0]
      rw [hMulAssoc, ← hMulAssoc t b0 a1 b0, hMulComm t b0 a1, hMulAssoc, ← hMulAssoc]
    have hCrossMid : towerMul q zeta t (towerMul q zeta t a0 b1) (towerMul q zeta t a1 b0) = C := by
      dsimp only [C]
      rw [hMulAssoc t a0 b1 _, hMulComm t b1 (towerMul q zeta t a1 b0),
          hMulAssoc t a1 b0 b1, ← hMulAssoc t a0 a1 _,
          hMulAssoc t a0 b0 _, ← hMulAssoc t b0 a1 b1, hMulComm t b0 a1,
          hMulAssoc t a1 b0 b1, ← hMulAssoc t a0 a1 _]
    -- Expand LHS:
    rw [hAddL, hMulAdd, hMulAdd, hAddL, hMulAdd, hMulAdd]
    rw [hMulYLinear, hMulComm t (towerMul q zeta t a0 b0) (towerMulY q zeta t _), hMulYLinear,
        hMulComm t (towerMul q zeta t a1 b1) (towerMul q zeta t a0 b0),
        hMulYLinear, hMulComm t (towerMul q zeta t a1 b1) (towerMulY q zeta t _), hMulYLinear]
    rw [hCross1, hCross2, hCross3, hCross4, hCrossMid,
        hMulComm t (towerMul q zeta t a1 b0) (towerMul q zeta t a0 b1), hCrossMid]
    have hNegAdd : ∀ x y : Tower2 q t,
        towerNeg q t (towerAdd q t x y) = towerAdd q t (towerNeg q t x) (towerNeg q t y) := by
      intro x y
      have hs : towerAdd q t (towerAdd q t x y) (towerAdd q t (towerNeg q t x) (towerNeg q t y)) = towerZero q t := by
        rw [hAddAssoc, ← hAddAssoc t y (towerNeg q t x) _, hAddComm t y (towerNeg q t x),
            hAddAssoc t (towerNeg q t x) y _, hAddNeg, hAddZero, hAddNeg]
      calc towerNeg q t (towerAdd q t x y)
          = towerAdd q t (towerNeg q t (towerAdd q t x y)) (towerZero q t) := (hAddZero _ _).symm
        _ = towerAdd q t (towerNeg q t (towerAdd q t x y))
              (towerAdd q t (towerAdd q t x y) (towerAdd q t (towerNeg q t x) (towerNeg q t y))) := by rw [hs]
        _ = towerAdd q t (towerAdd q t (towerNeg q t (towerAdd q t x y)) (towerAdd q t x y))
              (towerAdd q t (towerNeg q t x) (towerNeg q t y)) := (hAddAssoc _ _ _ _).symm
        _ = towerAdd q t (towerZero q t) (towerAdd q t (towerNeg q t x) (towerNeg q t y)) := by
              rw [hAddComm t (towerNeg q t _) _, hAddNeg]
        _ = towerAdd q t (towerNeg q t x) (towerNeg q t y) := hZeroAdd _ _
    simp only [hMulYAdd, hNegAdd]
    -- Expand RHS:
    rw [hAddL, hMulAdd, hMulAdd]
    rw [hMulNegL, hMulNegL, hMulNegR, hMulNegR, hNegNeg]
    rw [hMulYLinear, hMulComm t A0 (towerMulY q zeta t B1), hMulYLinear, hMulComm t B1 A0,
        hMulYLinear, hMulComm t A1 (towerMulY q zeta t B1), hMulYLinear, hMulComm t B1 A1]
    -- Now cancel `YC + YC + (-YC) + (-YC) = 0` on LHS!
    let P00 := towerMul q zeta t A0 B0
    let P11 := towerMulY q zeta t (towerMulY q zeta t (towerMul q zeta t A1 B1))
    let P01 := towerNeg q t (towerMulY q zeta t (towerMul q zeta t A0 B1))
    let P10 := towerNeg q t (towerMulY q zeta t (towerMul q zeta t A1 B0))
    let YC := towerMulY q zeta t C
    change towerAdd q t
        (towerAdd q t (towerAdd q t P00 YC) (towerAdd q t YC P11))
        (towerAdd q t (towerAdd q t P01 (towerNeg q t YC)) (towerAdd q t (towerNeg q t YC) P10)) =
      towerAdd q t (towerAdd q t P00 P01) (towerAdd q t P10 P11)
    have hL1 : towerAdd q t (towerAdd q t P01 (towerNeg q t YC)) (towerAdd q t (towerNeg q t YC) P10) =
        towerAdd q t (towerAdd q t (towerNeg q t YC) (towerNeg q t YC)) (towerAdd q t P01 P10) := by
      rw [hAddComm t P01 (towerNeg q t YC), hAddAssoc, ← hAddAssoc t P01 (towerNeg q t YC) P10,
          hAddComm t P01 (towerNeg q t YC), hAddAssoc, ← hAddAssoc]
    have hL0 : towerAdd q t (towerAdd q t P00 YC) (towerAdd q t YC P11) =
        towerAdd q t (towerAdd q t P00 P11) (towerAdd q t YC YC) := by
      rw [hAddAssoc, ← hAddAssoc t YC YC P11, hAddComm t (towerAdd q t YC YC) P11, ← hAddAssoc]
    rw [hL0, hL1, hAddAssoc, ← hAddAssoc t (towerAdd q t YC YC) _ _]
    have hCancelYC : towerAdd q t (towerAdd q t YC YC) (towerAdd q t (towerNeg q t YC) (towerNeg q t YC)) =
        towerZero q t := by
      rw [hAddAssoc, ← hAddAssoc t YC (towerNeg q t YC) (towerNeg q t YC), hAddNeg, hZeroAdd, hAddNeg]
    rw [hCancelYC, hZeroAdd]
    rw [hAddAssoc, ← hAddAssoc t P11 P01 P10, hAddComm t P11 P01, hAddAssoc, hAddComm t P11 P10, ← hAddAssoc]
  have hNorm0Mul : ∀ (t : Nat) (u v : Tower2 q t),
      towerNorm0 q zeta t (towerMul q zeta t u v) = towerNorm0 q zeta t u * towerNorm0 q zeta t v := by
    intro t; induction t with
    | zero => intros; rfl
    | succ t ih =>
      intro u v
      simp only [towerNorm0, hRelNormMul, ih]
  -- Evaluate `towerNorm0` on `Y_t`: `N_{K_0/F_q}(Y_0) = zeta`, and for `t ≥ 1`, `N_{K_t/F_q}(0, 1) = -zeta`!
  have hZeroMulGen : ∀ s, towerMul q zeta s (towerZero q s) (towerZero q s) = towerZero q s := by
    intro s; induction s with
    | zero => exact hFqMulZero 0
    | succ s ihs =>
      have hy : ∀ r, towerMulY q zeta r (towerZero q r) = towerZero q r := by
        intro r; induction r with | zero => exact hFqMulZero zeta | succ r ihr => exact Prod.ext ihr rfl
      dsimp only [towerZero, towerMul]; rw [ihs, hy s, hAddZero]
  have hMulYZeroGen : ∀ s, towerMulY q zeta s (towerZero q s) = towerZero q s := by
    intro s; induction s with
    | zero => exact hFqMulZero zeta
    | succ s ihs => exact Prod.ext ihs rfl
  have hNormZeroGen : ∀ s, towerNorm0 q zeta s (towerZero q s) = 0 := by
    intro s; induction s with
    | zero => rfl
    | succ s ihs =>
      have hz : towerRelNorm q zeta s (towerZero q (s + 1)) = towerZero q s := by
        unfold towerRelNorm towerSub
        dsimp only [towerZero]
        rw [hZeroMulGen s, hMulYZeroGen s, hAddNeg]
      simp only [towerNorm0, hz, ihs]
  have hNormY : ∀ t : Nat,
      towerNorm0 q zeta (t + 1) (towerZero q t, towerOne q t) = -zeta := by
    intro t; induction t with
    | zero =>
      simp only [towerNorm0, towerRelNorm, towerSub, towerZero, towerOne,
                 towerMul, towerMulY, towerAdd, towerNeg]
      rw [hFqMulZero, hFqMulOne, hFqMulOne, hFqZeroAdd]
    | succ t ih =>
      have hRelStep : towerRelNorm q zeta (t + 1) (towerZero q (t + 1), towerOne q (t + 1)) =
          towerNeg q (t + 1) (towerMulY q zeta (t + 1) (towerOne q (t + 1))) := by
        unfold towerRelNorm towerSub
        dsimp only
        rw [hZeroMulGen (t + 1), hMulOne (t + 1) (towerOne q (t + 1)), hZeroAdd]
      have hRelNeg : ∀ (s : Nat) (v : Tower2 q (s + 1)),
          towerRelNorm q zeta s (towerNeg q (s + 1) v) = towerRelNorm q zeta s v := by
        intro s ⟨v0, v1⟩
        unfold towerRelNorm
        dsimp only [towerNeg]
        rw [hMulNegL, hMulNegR, hNegNeg, hMulNegL, hMulNegR, hNegNeg]
      have hY1 : towerMulY q zeta (t + 1) (towerOne q (t + 1)) = (towerZero q t, towerOne q t) := by
        dsimp only [towerOne, towerMulY]
        rw [hMulYZeroGen t]
      change towerNorm0 q zeta (t + 1) (towerRelNorm q zeta (t + 1) (towerZero q (t + 1), towerOne q (t + 1))) = -zeta
      rw [hRelStep]
      change towerNorm0 q zeta t (towerRelNorm q zeta t (towerNeg q (t + 1) (towerMulY q zeta (t + 1) (towerOne q (t + 1))))) = -zeta
      rw [hRelNeg t, hY1]
      exact ih
  -- Therefore `towerNorm0 q zeta t (towerMulY q zeta t w) = (± zeta) * towerNorm0 q zeta t w`!
  have hMulYEqGen : ∀ (t : Nat) (w : Tower2 q (t + 1)),
      towerMulY q zeta (t + 1) w = towerMul q zeta (t + 1) (towerZero q t, towerOne q t) w := by
    intro t ⟨w0, w1⟩
    dsimp only [towerMulY, towerMul]
    have hzL : ∀ s (x : Tower2 q s), towerMul q zeta s (towerZero q s) x = towerZero q s := by
      intro s x; rw [hMulComm]
      have h0 := hMulAdd s x (towerZero q s) (towerZero q s)
      rw [hAddZero s (towerZero q s)] at h0
      have h1 := congrArg (fun z => towerAdd q s z (towerNeg q s (towerMul q zeta s x (towerZero q s)))) h0
      rw [hAddAssoc, hAddNeg, hAddZero] at h1
      exact h1.symm
    rw [hzL t w0, hzL t w1, hZeroAdd, hZeroAdd,
        hMulComm t (towerOne q t) w1, hMulOne,
        hMulComm t (towerOne q t) w0, hMulOne]
  -- Now prove the main field-inversion induction on `t`:
  intro t; induction t with
  | zero =>
    intro u hu
    exact ⟨hu, (invFq_spec q hq2 hq64 hFermat u hu).2, (invFq_spec q hq2 hq64 hFermat u hu).1⟩
  | succ t ih =>
    intro ⟨u0, u1⟩ hu
    -- First show `towerRelNorm q zeta t (u0, u1) ≠ towerZero q t`!
    have hRelNz : towerRelNorm q zeta t (u0, u1) ≠ towerZero q t := by
      intro hRel0
      have hEqSq : towerMul q zeta t u0 u0 = towerMulY q zeta t (towerMul q zeta t u1 u1) :=
        hSubZeroEq t _ _ hRel0
      by_cases hu1_0 : u1 = towerZero q t
      · subst hu1_0
        have hu0_0 : u0 = towerZero q t := by
          by_cases h0 : u0 = towerZero q t
          · exact h0
          · exfalso
            have hn0 := (ih u0 h0).1
            have hsq0 : towerMul q zeta t u0 u0 = towerZero q t := by
              rw [hEqSq, hZeroMulGen t, hMulYZeroGen t]
            have hnm := hNorm0Mul t u0 u0
            rw [hsq0, hNormZeroGen t] at hnm
            -- `0 = N(u0) * N(u0)` in `Fin q` contradicts `N(u0) ≠ 0` by `invFq_spec`!
            have hinv := (invFq_spec q hq2 hq64 hFermat _ hn0).1
            have h1 := congrArg (fun x => invFq q (towerNorm0 q zeta t u0) * x) hnm.symm
            rw [← Semiring.mul_assoc, hinv, Semiring.one_mul, Semiring.mul_zero] at h1
            exact hn0 h1
        exact hu (Prod.ext hu0_0 rfl)
      · -- `u1 ≠ 0`! Take `N_{K_t / F_q}` of `u0^2 = Y_t * u1^2`:
        have hn1_nz := (ih u1 hu1_0).1
        let N0 := towerNorm0 q zeta t u0
        let N1 := towerNorm0 q zeta t u1
        let invN1 := invFq q N1
        have hinv1 := (invFq_spec q hq2 hq64 hFermat N1 hn1_nz).2
        have hFourSq : ∀ (z x y : Fin q), (z * (x * x)) * (y * y) = z * ((x * y) * (x * y)) := by
          intro z x y
          rw [Semiring.mul_assoc z (x * x) (y * y),
              Semiring.mul_assoc x x (y * y),
              ← Semiring.mul_assoc x y y,
              fin_mul_comm (x * y) y,
              ← Semiring.mul_assoc x y (x * y)]
        cases t with
        | zero =>
          -- `N0 * N0 = zeta * (N1 * N1)` in `Fin q`, so `(N0 * invN1)^2 = zeta`, contradicting `hNoSqPos`!
          let u0' : Fin q := u0
          let u1' : Fin q := u1
          change u0' * u0' = zeta * (u1' * u1') at hEqSq
          have hinv1' : u1' * invN1 = 1 := hinv1
          have hSq : (u0' * invN1) * (u0' * invN1) = zeta := by
            calc (u0' * invN1) * (u0' * invN1)
                = (u0' * u0') * (invN1 * invN1) := by
                  rw [Semiring.mul_assoc, ← Semiring.mul_assoc invN1 u0' invN1,
                      fin_mul_comm invN1 u0', Semiring.mul_assoc, ← Semiring.mul_assoc]
              _ = (zeta * (u1' * u1')) * (invN1 * invN1) := by rw [hEqSq]
              _ = zeta * ((u1' * invN1) * (u1' * invN1)) := hFourSq zeta u1' invN1
              _ = zeta * (1 * 1) := by rw [hinv1']
              _ = zeta := by rw [Semiring.mul_one, Semiring.mul_one]
          exact hNoSqPos (u0' * invN1) hSq
        | succ r =>
          -- `N0 * N0 = (-zeta) * (N1 * N1)` in `Fin q`, so `(N0 * invN1)^2 = -zeta`, contradicting `hNoSqNeg`!
          have hN := congrArg (towerNorm0 q zeta (r + 1)) hEqSq
          rw [hMulYEqGen r,
              hNorm0Mul (r + 1) u0 u0,
              hNorm0Mul (r + 1) ((towerZero q r, towerOne q r) : Tower2 q (r + 1)) (towerMul q zeta (r + 1) u1 u1),
              hNorm0Mul (r + 1) u1 u1,
              hNormY r] at hN
          change N0 * N0 = (-zeta) * (N1 * N1) at hN
          have hSq : (N0 * invN1) * (N0 * invN1) = -zeta := by
            calc (N0 * invN1) * (N0 * invN1)
                = (N0 * N0) * (invN1 * invN1) := by
                  rw [Semiring.mul_assoc, ← Semiring.mul_assoc invN1 N0 invN1,
                      fin_mul_comm invN1 N0, Semiring.mul_assoc, ← Semiring.mul_assoc]
              _ = ((-zeta) * (N1 * N1)) * (invN1 * invN1) := by rw [hN]
              _ = (-zeta) * ((N1 * invN1) * (N1 * invN1)) := hFourSq (-zeta) N1 invN1
              _ = (-zeta) * (1 * 1) := by rw [hinv1]
              _ = -zeta := by rw [Semiring.mul_one, Semiring.mul_one]
          exact hNoSqNeg (N0 * invN1) hSq
    obtain ⟨hNormNz, hRelInvR, _⟩ := ih (towerRelNorm q zeta t (u0, u1)) hRelNz
    have hRightInv : towerMul q zeta (t + 1) (u0, u1) (towerInv q zeta (t + 1) (u0, u1)) =
        towerOne q (t + 1) := by
      let nInv := towerInv q zeta t (towerRelNorm q zeta t (u0, u1))
      have hAddL : ∀ x y z : Tower2 q t,
          towerAdd q t (towerMul q zeta t x z) (towerMul q zeta t y z) =
          towerMul q zeta t (towerAdd q t x y) z := by
        intro x y z; rw [hMulComm t (towerAdd q t x y) z, hMulAdd, hMulComm t z x, hMulComm t z y]
      refine Prod.ext ?_ ?_
      · change towerAdd q t (towerMul q zeta t u0 (towerMul q zeta t u0 nInv))
            (towerMulY q zeta t (towerMul q zeta t u1 (towerNeg q t (towerMul q zeta t u1 nInv)))) =
          towerOne q t
        rw [hMulNegR, hMulYNeg,
            ← hMulAssoc t u0 u0 nInv, ← hMulAssoc t u1 u1 nInv,
            ← hMulYLinear t (towerMul q zeta t u1 u1) nInv,
            ← hMulNegL t (towerMulY q zeta t (towerMul q zeta t u1 u1)) nInv,
            hAddL]
        exact hRelInvR
      · change towerAdd q t (towerMul q zeta t u0 (towerNeg q t (towerMul q zeta t u1 nInv)))
            (towerMul q zeta t u1 (towerMul q zeta t u0 nInv)) =
          towerZero q t
        rw [hMulNegR,
            ← hMulAssoc t u0 u1 nInv, ← hMulAssoc t u1 u0 nInv,
            hMulComm t u1 u0,
            hAddComm t (towerNeg q t (towerMul q zeta t (towerMul q zeta t u0 u1) nInv)) _,
            hAddNeg]
    exact ⟨hNormNz, hRightInv,
      by rw [hMulComm (t + 1) (towerInv q zeta (t + 1) (u0, u1)) ((u0, u1) : Tower2 q (t + 1))]; exact hRightInv⟩

/-- `ζ`-twisted quotient ring `𝔽_q[X]/(X^m - ζ)` represented as `Fin m → Fin q`. -/
abbrev SlotRing (q m : Nat) := Fin m → Fin q

def mulSlot (q m : Nat) [NeZero q] [hm : NeZero m] (zeta : Fin q)
    (a b : SlotRing q m) : SlotRing q m :=
  fun k =>
    sumFq q m (fun i =>
      let j := if i ≤ k.val then k.val - i else k.val + m - i
      let term := a ⟨i % m, Nat.mod_lt _ (Nat.pos_of_ne_zero hm.out)⟩ *
                  b ⟨j % m, Nat.mod_lt _ (Nat.pos_of_ne_zero hm.out)⟩
      if i ≤ k.val then term else zeta * term)

def oneSlot (q m : Nat) [NeZero q] : SlotRing q m :=
  fun k => if k.val = 0 then 1 else 0

def zeroSlot (q m : Nat) [NeZero q] : SlotRing q m :=
  fun _ => 0

/-- Bit-interleaved ring bijection `slotToTower : SlotRing q (2^t) → Tower2 q t`. -/
def slotToTower (q : Nat) [NeZero q] : (t : Nat) → SlotRing q (2 ^ t) → Tower2 q t
  | 0, f => f ⟨0, by decide⟩
  | t + 1, f =>
    (slotToTower q t (fun i => f ⟨2 * i.val, by have := i.isLt; rw [Nat.pow_succ]; omega⟩),
     slotToTower q t (fun i => f ⟨2 * i.val + 1, by have := i.isLt; rw [Nat.pow_succ]; omega⟩))

/-- Inverse bijection `towerToSlot : Tower2 q t → SlotRing q (2^t)`. -/
def towerToSlot (q : Nat) [NeZero q] : (t : Nat) → Tower2 q t → SlotRing q (2 ^ t)
  | 0, a => fun _ => a
  | t + 1, (u0, u1) =>
    fun k =>
      let kv := k.val
      let half : Fin (2 ^ t) := ⟨kv / 2, by have hkv : kv < 2 ^ (t + 1) := k.isLt; rw [Nat.pow_succ] at hkv; omega⟩
      if kv % 2 = 0 then towerToSlot q t u0 half else towerToSlot q t u1 half

theorem slotToTower_roundtrip (q : Nat) [NeZero q] : ∀ (t : Nat),
    (∀ f : SlotRing q (2 ^ t), towerToSlot q t (slotToTower q t f) = f) ∧
    (∀ u : Tower2 q t, slotToTower q t (towerToSlot q t u) = u)
  | 0 => by
    refine ⟨?_, ?_⟩
    · intro f; funext ⟨k, hk⟩; have hk0 : k = 0 := by simp at hk; omega
      subst hk0; rfl
    · intro _; rfl
  | t + 1 => by
    obtain ⟨ih1, ih2⟩ := slotToTower_roundtrip q t
    refine ⟨?_, ?_⟩
    · intro f; funext ⟨k, hk⟩
      simp only [slotToTower, towerToSlot]
      by_cases hev : k % 2 = 0
      · simp only [hev, ↓reduceIte, ih1]
        congr 1; apply Fin.ext; dsimp only; omega
      · simp only [hev, ↓reduceIte, ih1]
        congr 1; apply Fin.ext; dsimp only; omega
    · intro ⟨u0, u1⟩
      simp only [towerToSlot, slotToTower]
      refine Prod.ext ?_ ?_
      · have h0 : (fun i : Fin (2 ^ t) =>
            let half : Fin (2 ^ t) := ⟨(2 * i.val) / 2, by have := i.isLt; omega⟩
            if (2 * i.val) % 2 = 0 then towerToSlot q t u0 half else towerToSlot q t u1 half) =
            towerToSlot q t u0 := by
          funext i
          have hm : (2 * i.val) % 2 = 0 := by omega
          have hd : (2 * i.val) / 2 = i.val := by omega
          simp [hm, hd]
        rw [h0, ih2]
      · have h1 : (fun i : Fin (2 ^ t) =>
            let half : Fin (2 ^ t) := ⟨(2 * i.val + 1) / 2, by have := i.isLt; omega⟩
            if (2 * i.val + 1) % 2 = 0 then towerToSlot q t u0 half else towerToSlot q t u1 half) =
            towerToSlot q t u1 := by
          funext i
          have hm : (2 * i.val + 1) % 2 ≠ 0 := by omega
          have hd : (2 * i.val + 1) / 2 = i.val := by omega
          simp only [hm, ↓reduceIte, hd]
        rw [h1, ih2]

theorem slotToTower_zero_one (q : Nat) [NeZero q] : ∀ t : Nat,
    slotToTower q t (zeroSlot q (2 ^ t)) = towerZero q t ∧
    slotToTower q t (oneSlot q (2 ^ t)) = towerOne q t
  | 0 => ⟨rfl, rfl⟩
  | t + 1 => by
    obtain ⟨ih0, ih1⟩ := slotToTower_zero_one q t
    refine ⟨Prod.ext ih0 ih0, ?_⟩
    simp only [slotToTower, towerOne]
    refine Prod.ext ?_ ?_
    · have he : (fun i : Fin (2 ^ t) => oneSlot q (2 ^ (t + 1)) ⟨2 * i.val, by have := i.isLt; rw [Nat.pow_succ]; omega⟩) =
          oneSlot q (2 ^ t) := by
        funext i; unfold oneSlot; dsimp only
        by_cases h0 : i.val = 0 <;> simp [h0, show (2 * i.val = 0) ↔ (i.val = 0) by omega]
      rw [he, ih1]
    · have ho : (fun i : Fin (2 ^ t) => oneSlot q (2 ^ (t + 1)) ⟨2 * i.val + 1, by have := i.isLt; rw [Nat.pow_succ]; omega⟩) =
          zeroSlot q (2 ^ t) := by
        funext i; unfold oneSlot zeroSlot; dsimp only
        have hnz : 2 * i.val + 1 ≠ 0 := by omega
        simp only [hnz, ↓reduceIte]
      rw [ho, ih0]

theorem towerToSlot_mul_hom (q : Nat) [NeZero q] (zeta : Fin q) : ∀ (t : Nat),
    let _ : NeZero (2 ^ t) := ⟨Nat.ne_of_gt (Nat.pow_pos (by decide))⟩
    (∀ u v : Tower2 q t,
      towerToSlot q t (towerAdd q t u v) = fun k => towerToSlot q t u k + towerToSlot q t v k) ∧
    (∀ u : Tower2 q t,
      towerToSlot q t (towerMulY q zeta t u) =
      fun k => if k.val = 0 then zeta * towerToSlot q t u ⟨2 ^ t - 1, by have := Nat.pow_pos (a := 2) (n := t) (by decide); omega⟩
               else towerToSlot q t u ⟨k.val - 1, by omega⟩) ∧
    (∀ u v : Tower2 q t,
      let _ : NeZero (2 ^ t) := ⟨Nat.ne_of_gt (Nat.pow_pos (by decide))⟩
      towerToSlot q t (towerMul q zeta t u v) =
      mulSlot q (2 ^ t) zeta (towerToSlot q t u) (towerToSlot q t v))
  | 0 => by
    refine ⟨fun _ _ => rfl, ?_, ?_⟩
    · intro u; funext ⟨k, hk⟩
      have hk0 : k = 0 := by change k < 1 at hk; omega
      subst hk0; rfl
    · intro u v; funext ⟨k, hk⟩
      have hk0 : k = 0 := by change k < 1 at hk; omega
      subst hk0
      let u' : Fin q := u
      let v' : Fin q := v
      apply Fin.ext
      change (u'.val * v'.val) % q = (0 + (u'.val * v'.val) % q) % q
      rw [Nat.zero_add, Nat.mod_mod]
  | t + 1 => by
    let instT : NeZero (2 ^ t) := ⟨Nat.ne_of_gt (Nat.pow_pos (by decide))⟩
    let instT1 : NeZero (2 ^ (t + 1)) := ⟨Nat.ne_of_gt (Nat.pow_pos (by decide))⟩
    obtain ⟨ihAdd, ihY, ihMul⟩ := towerToSlot_mul_hom q zeta t
    have hAdd1 : ∀ u v : Tower2 q (t + 1),
        towerToSlot q (t + 1) (towerAdd q (t + 1) u v) =
        fun k => towerToSlot q (t + 1) u k + towerToSlot q (t + 1) v k := by
      intro ⟨u0, u1⟩ ⟨v0, v1⟩; funext k
      simp only [towerAdd, towerToSlot, ihAdd]
      split <;> rfl
    have hY1 : ∀ u : Tower2 q (t + 1),
        towerToSlot q (t + 1) (towerMulY q zeta (t + 1) u) =
        fun k => if k.val = 0 then zeta * towerToSlot q (t + 1) u ⟨2 ^ (t + 1) - 1, by have := Nat.pow_pos (a := 2) (n := t + 1) (by decide); omega⟩
                 else towerToSlot q (t + 1) u ⟨k.val - 1, by omega⟩ := by
      intro ⟨u0, u1⟩; funext ⟨k, hk⟩
      simp only [towerMulY, towerToSlot]
      by_cases hk0 : k = 0
      · subst hk0
        simp only [Nat.zero_mod, Nat.zero_div, ↓reduceIte, ihY u1]
        have hodd : (2 ^ (t + 1) - 1) % 2 ≠ 0 := by
          have hp := Nat.pow_pos (a := 2) (n := t) (by decide)
          rw [Nat.pow_succ]; omega
        have hdiv : (2 ^ (t + 1) - 1) / 2 = 2 ^ t - 1 := by
          have hp := Nat.pow_pos (a := 2) (n := t) (by decide)
          rw [Nat.pow_succ]; omega
        simp only [hodd, ↓reduceIte]
        congr 2; apply Fin.ext; exact hdiv.symm
      · simp only [hk0, ↓reduceIte]
        by_cases hev : k % 2 = 0
        · have hodd1 : (k - 1) % 2 ≠ 0 := by omega
          have hdiv0 : k / 2 ≠ 0 := by omega
          simp only [hev, hodd1, ↓reduceIte, ihY u1, hdiv0]
          congr 1; apply Fin.ext; dsimp only; omega
        · have hev1 : (k - 1) % 2 = 0 := by omega
          simp only [hev, hev1, ↓reduceIte]
          congr 1; apply Fin.ext; dsimp only; omega
    refine ⟨hAdd1, hY1, ?_⟩
    intro ⟨u0, u1⟩ ⟨v0, v1⟩
    funext ⟨k, hk⟩
    have h2t : 0 < 2 ^ t := Nat.pow_pos (by decide)
    -- Split `sumFq q (2 ^ (t + 1))` into even `i = 2 * a` and odd `i = 2 * a + 1`:
    have hSplitEvenOdd : ∀ F : Nat → Fin q,
        sumFq q (2 ^ (t + 1)) F =
        sumFq q (2 ^ t) (fun a => F (2 * a)) + sumFq q (2 ^ t) (fun a => F (2 * a + 1)) := by
      have hgen : ∀ (n : Nat) (F : Nat → Fin q),
          sumFq q (2 * n) F =
          sumFq q n (fun a => F (2 * a)) + sumFq q n (fun a => F (2 * a + 1)) := by
        intro n; induction n with
        | zero =>
          intro _; simp only [sumFq]
          apply Fin.ext; simp
        | succ n ihn =>
          intro F
          have h2n : 2 * (n + 1) = (2 * n + 1) + 1 := by omega
          rw [h2n]
          simp only [sumFq, ihn F]
          apply Fin.ext
          change (((((sumFq q n fun a => F (2 * a)).val + (sumFq q n fun a => F (2 * a + 1)).val) % q +
                    (F (2 * n)).val) % q) + (F (2 * n + 1)).val) % q =
                 ((((sumFq q n fun a => F (2 * a)).val + (F (2 * n)).val) % q) +
                  (((sumFq q n fun a => F (2 * a + 1)).val + (F (2 * n + 1)).val) % q)) % q
          simp only [Nat.mod_add_mod, Nat.add_mod_mod]
          congr 1; ac_rfl
      intro F
      rw [Nat.pow_succ, Nat.mul_comm _ 2]
      exact hgen (2 ^ t) F
    simp only [towerMul, towerToSlot]
    by_cases hev : k % 2 = 0
    · -- Even output index `k = 2 * (k / 2)` (`k / 2 < 2^t`):
      have hm0 : k / 2 < 2 ^ t := by rw [Nat.pow_succ] at hk; omega
      have hkEq : k = 2 * (k / 2) := by omega
      simp only [hev, ↓reduceIte, ihAdd, ihY (towerMul q zeta t u1 v1), ihMul]
      unfold mulSlot
      rw [hSplitEvenOdd]
      dsimp only
      congr 1
      · apply sumFq_congr; intro a ha
        have hleIff : (a ≤ k / 2) ↔ (2 * a ≤ k) := by omega
        have ha2ev : (2 * a) % 2 = 0 := by omega
        have haMod : a % (2 ^ t) = a := Nat.mod_eq_of_lt ha
        have ha2Mod : (2 * a) % (2 ^ (t + 1)) = 2 * a := Nat.mod_eq_of_lt (by rw [Nat.pow_succ]; omega)
        by_cases ham : a ≤ k / 2
        · have h2am : 2 * a ≤ k := hleIff.mp ham
          have hjEv : (k - 2 * a) % 2 = 0 := by omega
          have hjMod1 : (k / 2 - a) % (2 ^ t) = k / 2 - a := Nat.mod_eq_of_lt (by omega)
          have hjMod2 : (k - 2 * a) % (2 ^ (t + 1)) = k - 2 * a := Nat.mod_eq_of_lt (by omega)
          simp only [ham, h2am, ↓reduceIte, haMod, ha2Mod, hjMod1, hjMod2, ha2ev, hjEv]
          congr 2 <;> apply Fin.ext <;> (try dsimp only) <;> omega
        · have h2am : ¬ (2 * a ≤ k) := fun h => ham (hleIff.mpr h)
          have hjEv : (k + 2 ^ (t + 1) - 2 * a) % 2 = 0 := by rw [Nat.pow_succ]; omega
          have hjMod1 : (k / 2 + 2 ^ t - a) % (2 ^ t) = k / 2 + 2 ^ t - a := Nat.mod_eq_of_lt (by omega)
          have hjMod2 : (k + 2 ^ (t + 1) - 2 * a) % (2 ^ (t + 1)) = k + 2 ^ (t + 1) - 2 * a :=
            Nat.mod_eq_of_lt (by rw [Nat.pow_succ]; omega)
          simp only [ham, h2am, ↓reduceIte, haMod, ha2Mod, hjMod1, hjMod2, ha2ev, hjEv]
          congr 3 <;> apply Fin.ext <;> (try dsimp only) <;> (try rw [Nat.pow_succ]) <;> omega
      · -- Odd `i = 2 * a + 1` matches `Y * (u1 * v1)` at `k / 2`!
        by_cases hm0_0 : k / 2 = 0
        · have hk0 : k = 0 := by omega
          simp only [hm0_0, ↓reduceIte]
          rw [← sumFq_mul_left]
          apply sumFq_congr; intro a ha
          have h2a_gt : ¬ (2 * a + 1 ≤ k) := by omega
          have hle1 : a ≤ 2 ^ t - 1 := by omega
          have haMod : a % (2 ^ t) = a := Nat.mod_eq_of_lt ha
          have ha2Mod : (2 * a + 1) % (2 ^ (t + 1)) = 2 * a + 1 := Nat.mod_eq_of_lt (by rw [Nat.pow_succ]; omega)
          have hjMod1 : (2 ^ t - 1 - a) % (2 ^ t) = 2 ^ t - 1 - a := Nat.mod_eq_of_lt (by omega)
          have hjMod2 : (k + 2 ^ (t + 1) - (2 * a + 1)) % (2 ^ (t + 1)) = 2 ^ (t + 1) - (2 * a + 1) := by
            rw [hk0, Nat.zero_add]; exact Nat.mod_eq_of_lt (by rw [Nat.pow_succ]; omega)
          have haOdd : (2 * a + 1) % 2 ≠ 0 := by omega
          have hjOdd : (2 ^ (t + 1) - (2 * a + 1)) % 2 ≠ 0 := by rw [Nat.pow_succ]; omega
          simp only [hle1, h2a_gt, ↓reduceIte, haMod, ha2Mod, hjMod1, hjMod2, haOdd, hjOdd]
          congr 3 <;> apply Fin.ext <;> (try dsimp only) <;> (try rw [Nat.pow_succ]) <;> omega
        · simp only [hm0_0, ↓reduceIte]
          apply sumFq_congr; intro a ha
          have hleIff : (a ≤ k / 2 - 1) ↔ (2 * a + 1 ≤ k) := by omega
          have haMod : a % (2 ^ t) = a := Nat.mod_eq_of_lt ha
          have ha2Mod : (2 * a + 1) % (2 ^ (t + 1)) = 2 * a + 1 := Nat.mod_eq_of_lt (by rw [Nat.pow_succ]; omega)
          have haOdd : (2 * a + 1) % 2 ≠ 0 := by omega
          by_cases ham : a ≤ k / 2 - 1
          · have h2am : 2 * a + 1 ≤ k := hleIff.mp ham
            have hjMod1 : (k / 2 - 1 - a) % (2 ^ t) = k / 2 - 1 - a := Nat.mod_eq_of_lt (by omega)
            have hjMod2 : (k - (2 * a + 1)) % (2 ^ (t + 1)) = k - (2 * a + 1) := Nat.mod_eq_of_lt (by omega)
            have hjOdd : (k - (2 * a + 1)) % 2 ≠ 0 := by omega
            simp only [ham, h2am, ↓reduceIte, haMod, ha2Mod, hjMod1, hjMod2, haOdd, hjOdd]
            congr 2 <;> apply Fin.ext <;> (try dsimp only) <;> omega
          · have h2am : ¬ (2 * a + 1 ≤ k) := fun h => ham (hleIff.mpr h)
            have hjMod1 : (k / 2 - 1 + 2 ^ t - a) % (2 ^ t) = k / 2 - 1 + 2 ^ t - a := Nat.mod_eq_of_lt (by omega)
            have hjMod2 : (k + 2 ^ (t + 1) - (2 * a + 1)) % (2 ^ (t + 1)) = k + 2 ^ (t + 1) - (2 * a + 1) :=
              Nat.mod_eq_of_lt (by rw [Nat.pow_succ]; omega)
            have hjOdd : (k + 2 ^ (t + 1) - (2 * a + 1)) % 2 ≠ 0 := by rw [Nat.pow_succ]; omega
            simp only [ham, h2am, ↓reduceIte, haMod, ha2Mod, hjMod1, hjMod2, haOdd, hjOdd]
            congr 3 <;> apply Fin.ext <;> (try dsimp only) <;> (try rw [Nat.pow_succ]) <;> omega
    · -- Odd output index `k = 2 * (k / 2) + 1` (`k / 2 < 2^t`):
      have hm0 : k / 2 < 2 ^ t := by rw [Nat.pow_succ] at hk; omega
      have hkEq : k = 2 * (k / 2) + 1 := by omega
      simp only [hev, ↓reduceIte, ihAdd, ihMul]
      unfold mulSlot
      rw [hSplitEvenOdd]
      dsimp only
      congr 1
      · apply sumFq_congr; intro a ha
        have hleIff : (a ≤ k / 2) ↔ (2 * a ≤ k) := by omega
        have haMod : a % (2 ^ t) = a := Nat.mod_eq_of_lt ha
        have ha2Mod : (2 * a) % (2 ^ (t + 1)) = 2 * a := Nat.mod_eq_of_lt (by rw [Nat.pow_succ]; omega)
        have haEv : (2 * a) % 2 = 0 := by omega
        by_cases ham : a ≤ k / 2
        · have h2am : 2 * a ≤ k := hleIff.mp ham
          have hjMod1 : (k / 2 - a) % (2 ^ t) = k / 2 - a := Nat.mod_eq_of_lt (by omega)
          have hjMod2 : (k - 2 * a) % (2 ^ (t + 1)) = k - 2 * a := Nat.mod_eq_of_lt (by omega)
          have hjOdd : (k - 2 * a) % 2 ≠ 0 := by omega
          simp only [ham, h2am, ↓reduceIte, haMod, ha2Mod, hjMod1, hjMod2, haEv, hjOdd]
          congr 2 <;> apply Fin.ext <;> (try dsimp only) <;> omega
        · have h2am : ¬ (2 * a ≤ k) := fun h => ham (hleIff.mpr h)
          have hjMod1 : (k / 2 + 2 ^ t - a) % (2 ^ t) = k / 2 + 2 ^ t - a := Nat.mod_eq_of_lt (by omega)
          have hjMod2 : (k + 2 ^ (t + 1) - 2 * a) % (2 ^ (t + 1)) = k + 2 ^ (t + 1) - 2 * a :=
            Nat.mod_eq_of_lt (by rw [Nat.pow_succ]; omega)
          have hjOdd : (k + 2 ^ (t + 1) - 2 * a) % 2 ≠ 0 := by rw [Nat.pow_succ]; omega
          simp only [ham, h2am, ↓reduceIte, haMod, ha2Mod, hjMod1, hjMod2, haEv, hjOdd]
          congr 3 <;> apply Fin.ext <;> (try dsimp only) <;> (try rw [Nat.pow_succ]) <;> omega
      · apply sumFq_congr; intro a ha
        have hleIff : (a ≤ k / 2) ↔ (2 * a + 1 ≤ k) := by omega
        have haMod : a % (2 ^ t) = a := Nat.mod_eq_of_lt ha
        have ha2Mod : (2 * a + 1) % (2 ^ (t + 1)) = 2 * a + 1 := Nat.mod_eq_of_lt (by rw [Nat.pow_succ]; omega)
        have haOdd : (2 * a + 1) % 2 ≠ 0 := by omega
        by_cases ham : a ≤ k / 2
        · have h2am : 2 * a + 1 ≤ k := hleIff.mp ham
          have hjMod1 : (k / 2 - a) % (2 ^ t) = k / 2 - a := Nat.mod_eq_of_lt (by omega)
          have hjMod2 : (k - (2 * a + 1)) % (2 ^ (t + 1)) = k - (2 * a + 1) := Nat.mod_eq_of_lt (by omega)
          have hjEv : (k - (2 * a + 1)) % 2 = 0 := by omega
          simp only [ham, h2am, ↓reduceIte, haMod, ha2Mod, hjMod1, hjMod2, haOdd, hjEv]
          congr 2 <;> apply Fin.ext <;> (try dsimp only) <;> omega
        · have h2am : ¬ (2 * a + 1 ≤ k) := fun h => ham (hleIff.mpr h)
          have hjMod1 : (k / 2 + 2 ^ t - a) % (2 ^ t) = k / 2 + 2 ^ t - a := Nat.mod_eq_of_lt (by omega)
          have hjMod2 : (k + 2 ^ (t + 1) - (2 * a + 1)) % (2 ^ (t + 1)) = k + 2 ^ (t + 1) - (2 * a + 1) :=
            Nat.mod_eq_of_lt (by rw [Nat.pow_succ]; omega)
          have hjEv : (k + 2 ^ (t + 1) - (2 * a + 1)) % 2 = 0 := by rw [Nat.pow_succ]; omega
          simp only [ham, h2am, ↓reduceIte, haMod, ha2Mod, hjMod1, hjMod2, haOdd, hjEv]
          congr 3 <;> apply Fin.ext <;> (try dsimp only) <;> (try rw [Nat.pow_succ]) <;> omega

private theorem slot_idx_lt {s m r : Nat} (hs : s < 8) (hr : r < m) : s * m + r < 8 * m := by
  have hm : (s + 1) * m ≤ 8 * m := Nat.mul_le_mul_right m (by omega)
  rw [Nat.add_mul, Nat.one_mul] at hm
  omega

private theorem slot_mod_idx_lt (s : Nat) {m r : Nat} (hr : r < m) : (s % 8) * m + r < 8 * m :=
  slot_idx_lt (Nat.mod_lt s (by decide)) hr

/-- 8-slot negacyclic Vandermonde CRT evaluation `rqToSlots : Rq q (8 * m) → Fin 8 → SlotRing q m`:
    writes `g(X) = ∑_{r < m} X^r (∑_{s < 8} g_{s*m + r} Y^s)` with `Y = X^m` and evaluates `Y ↦ ζ_j`! -/
def slotRoot (q z16 : Nat) [NeZero q] (j : Fin 8) : Fin q :=
  Fin.ofNat q (modPowGen z16 (2 * j.val + 1) q)

def rqToSlots (q m z16 : Nat) [NeZero q] (g : Rq q (8 * m)) : Fin 8 → SlotRing q m :=
  fun j r =>
    let zj := slotRoot q z16 j
    sumFq q 8 (fun s =>
      (zj ^ s) * g ⟨(s % 8) * m + r.val, slot_mod_idx_lt s r.isLt⟩)

/-- Inverse 8-slot Vandermonde CRT `slotsToRq : (Fin 8 → SlotRing q m) → Rq q (8 * m)`! -/
def slotsToRq (q m z16 : Nat) [NeZero q] [hm : NeZero m]
    (slots : Fin 8 → SlotRing q m) : Rq q (8 * m) :=
  let inv8 := invFq q (Fin.ofNat q 8)
  fun k =>
    let s := k.val / m
    let r : Fin m := ⟨k.val % m, Nat.mod_lt _ (Nat.pos_of_ne_zero hm.out)⟩
    sumFq q 8 (fun j =>
      let zj := slotRoot q z16 ⟨j % 8, Nat.mod_lt _ (by decide)⟩
      (inv8 * (zj ^ ((16 - s) % 16))) * slots ⟨j % 8, Nat.mod_lt _ (by decide)⟩ r)

/-- Decidable 8-slot Vandermonde & quadratic-nonresidue certificate for `(q, z16)`! -/
def checkEightSlotCert (q z16 : Nat) [NeZero q] : Bool :=
  let inv8 := invFq q (Fin.ofNat q 8)
  (List.finRange 8).all (fun j =>
    let zj := slotRoot q z16 j
    decide (zj ≠ 0) &&
    decide (zj ^ 8 = -(1 : Fin q)) &&
    decide (modPowGen zj.val ((q - 1) / 2) q != 1) &&
    decide (modPowGen (-zj).val ((q - 1) / 2) q != 1)) &&
  (List.finRange 8).all (fun s1 =>
    (List.finRange 8).all (fun s2 =>
      let v := sumFq q 8 (fun j =>
        let zj := slotRoot q z16 ⟨j % 8, Nat.mod_lt _ (by decide)⟩
        (inv8 * (zj ^ ((16 - s1.val) % 16))) * (zj ^ s2.val))
      decide (v = if s1.val = s2.val then (1 : Fin q) else 0))) &&
  (List.finRange 8).all (fun j1 =>
    (List.finRange 8).all (fun j2 =>
      let v := sumFq q 8 (fun s =>
        let z1 := slotRoot q z16 j1
        let z2 := slotRoot q z16 j2
        (z1 ^ s) * (inv8 * (z2 ^ ((16 - s) % 16))))
      decide (v = if j1.val = j2.val then (1 : Fin q) else 0)))

def z16Q36 : Nat := 56092626265
def z16PLS : Nat := 2056890868

theorem q36_and_pls_eight_slot_certs :
    checkEightSlotCert Spliff.OuterCascade.Q36 z16Q36 = true ∧
    checkEightSlotCert pLS z16PLS = true := by
  decide +kernel

/-- Constructive unit inverse `invRq` in `Rq q (8 * 2^t)` via 8-slot Vandermonde CRT + Capelli `Tower2`! -/
def invRq (q t z16 : Nat) [NeZero q] (g : Rq q (8 * (2 ^ t))) : Rq q (8 * (2 ^ t)) :=
  let _ : NeZero (2 ^ t) := ⟨Nat.ne_of_gt (Nat.pow_pos (by decide))⟩
  let slots := rqToSlots q (2 ^ t) z16 g
  let invSlots : Fin 8 → SlotRing q (2 ^ t) := fun j =>
    let zj := slotRoot q z16 j
    towerToSlot q t (towerInv q zj t (slotToTower q t (slots j)))
  slotsToRq q (2 ^ t) z16 invSlots

theorem eight_slot_crt_ring_iso_and_inv (q t z16 : Nat) [NeZero q]
    (hq2 : 2 < q) (hqOdd : q % 2 = 1) (hq64 : q - 1 < 2 ^ 64)
    (hFermat : ∀ x : Fin q, x ≠ 0 → x ^ (q - 1) = 1)
    (hCert : checkEightSlotCert q z16 = true) :
    let m := 2 ^ t
    let _ : NeZero m := ⟨Nat.ne_of_gt (Nat.pow_pos (by decide))⟩
    let _ : NeZero (8 * m) := ⟨by have := Nat.pow_pos (a := 2) (n := t) (by decide); omega⟩
    -- (1) 2-sided CRT bijection between `Rq q (8 * m)` and `Fin 8 → SlotRing q m`:
    (∀ g : Rq q (8 * m), slotsToRq q m z16 (rqToSlots q m z16 g) = g) ∧
    (∀ sl : Fin 8 → SlotRing q m, rqToSlots q m z16 (slotsToRq q m z16 sl) = sl) ∧
    -- (2) Multiplicative homomorphism `(rqToSlots (a * b)) j = mulSlot zj (rqToSlots a j) (rqToSlots b j)`:
    (∀ (a b : Rq q (8 * m)) (j : Fin 8),
      rqToSlots q m z16 (mulRq q (8 * m) a b) j =
      mulSlot q m (slotRoot q z16 j) (rqToSlots q m z16 a j) (rqToSlots q m z16 b j)) ∧
    -- (3) Constructive unit-or-zero-slot criterion: `g ≠ 0` and `(∀ j, rqToSlots g j ≠ 0)` implies `g * invRq g = 1`!
    (∀ g : Rq q (8 * m),
      (∀ j : Fin 8, rqToSlots q m z16 g j ≠ zeroSlot q m) →
      mulRq q (8 * m) g (invRq q t z16 g) = oneRq q (8 * m) ∧
      mulRq q (8 * m) (invRq q t z16 g) g = oneRq q (8 * m)) := by
  dsimp only
  let m := 2 ^ t
  have hmPos : 0 < m := Nat.pow_pos (by decide)
  let instM : NeZero m := ⟨Nat.ne_of_gt hmPos⟩
  let inst8M : NeZero (8 * m) := ⟨by omega⟩
  -- Unpack `checkEightSlotCert q z16 = true`:
  simp only [checkEightSlotCert, Bool.and_eq_true, List.all_eq_true] at hCert
  obtain ⟨⟨hRoots, hOrthS⟩, hOrthJ⟩ := hCert
  -- (1a) `slotsToRq (rqToSlots g) = g`:
  have hLeft : ∀ g : Rq q (8 * m), slotsToRq q m z16 (rqToSlots q m z16 g) = g := by
    intro g; funext k
    unfold slotsToRq rqToSlots
    dsimp only
    let kv := k.val
    have hklt : kv < m * 8 := by have h : kv < 8 * m := k.isLt; rw [Nat.mul_comm] at h; exact h
    let s1 : Fin 8 := ⟨k.val / m, Nat.div_lt_of_lt_mul hklt⟩
    let r : Fin m := ⟨k.val % m, Nat.mod_lt _ hmPos⟩
    -- Pull `sumFq q 8` over `s2` outside `sumFq q 8` over `j`:
    have hInner : sumFq q 8 (fun j =>
        (invFq q (Fin.ofNat q 8) * (slotRoot q z16 ⟨j % 8, Nat.mod_lt _ (by decide)⟩ ^ ((16 - s1.val) % 16))) *
        sumFq q 8 (fun s2 =>
          (slotRoot q z16 ⟨j % 8, Nat.mod_lt _ (by decide)⟩ ^ s2) *
          g ⟨(s2 % 8) * m + r.val, slot_mod_idx_lt s2 r.isLt⟩)) =
        sumFq q 8 (fun s2 =>
          sumFq q 8 (fun j =>
            ((invFq q (Fin.ofNat q 8) * (slotRoot q z16 ⟨j % 8, Nat.mod_lt _ (by decide)⟩ ^ ((16 - s1.val) % 16))) *
             (slotRoot q z16 ⟨j % 8, Nat.mod_lt _ (by decide)⟩ ^ s2))) *
          g ⟨(s2 % 8) * m + r.val, slot_mod_idx_lt s2 r.isLt⟩) := by
      calc _ = sumFq q 8 (fun j => sumFq q 8 (fun s2 =>
              ((invFq q (Fin.ofNat q 8) * (slotRoot q z16 ⟨j % 8, Nat.mod_lt _ (by decide)⟩ ^ ((16 - s1.val) % 16))) *
               (slotRoot q z16 ⟨j % 8, Nat.mod_lt _ (by decide)⟩ ^ s2)) *
              g ⟨(s2 % 8) * m + r.val, slot_mod_idx_lt s2 r.isLt⟩)) := by
            apply sumFq_congr; intro j _
            rw [← sumFq_mul_left]
            apply sumFq_congr; intro s2 _
            rw [← Semiring.mul_assoc]
        _ = _ := by
            rw [sumFq_swap]
            apply sumFq_congr; intro s2 _
            exact sumFq_mul_right q 8 _ _
    change sumFq q 8 (fun j =>
        (invFq q (Fin.ofNat q 8) * (slotRoot q z16 ⟨j % 8, Nat.mod_lt _ (by decide)⟩ ^ ((16 - s1.val) % 16))) *
        sumFq q 8 (fun s2 =>
          (slotRoot q z16 ⟨j % 8, Nat.mod_lt _ (by decide)⟩ ^ s2) *
          g ⟨(s2 % 8) * m + r.val, slot_mod_idx_lt s2 r.isLt⟩)) = g k
    rw [hInner]
    have hDelta : ∀ s2 < 8,
        sumFq q 8 (fun j =>
          (invFq q (Fin.ofNat q 8) * (slotRoot q z16 ⟨j % 8, Nat.mod_lt _ (by decide)⟩ ^ ((16 - s1.val) % 16))) *
          (slotRoot q z16 ⟨j % 8, Nat.mod_lt _ (by decide)⟩ ^ s2)) =
        if s1.val = s2 then 1 else 0 := by
      intro s2 hs2
      have ho := hOrthS s1 (List.mem_finRange s1) ⟨s2, hs2⟩ (List.mem_finRange _)
      simpa [decide_eq_true_eq] using ho
    have hcollapse : sumFq q 8 (fun s2 =>
        (if s1.val = s2 then (1 : Fin q) else 0) * g ⟨(s2 % 8) * m + r.val, slot_mod_idx_lt s2 r.isLt⟩) =
        g ⟨(s1.val % 8) * m + r.val, slot_mod_idx_lt s1.val r.isLt⟩ := by
      have hgen : ∀ n ≤ 8,
          sumFq q n (fun s2 =>
            (if s1.val = s2 then (1 : Fin q) else 0) * g ⟨(s2 % 8) * m + r.val, slot_mod_idx_lt s2 r.isLt⟩) =
          if s1.val < n then g ⟨(s1.val % 8) * m + r.val, slot_mod_idx_lt s1.val r.isLt⟩ else 0 := by
        intro n hn; induction n with
        | zero => simp [sumFq]
        | succ n ihn =>
          simp only [sumFq, ihn (by omega)]
          by_cases hsn : s1.val = n
          · have hlt : ¬ (s1.val < n) := by omega
            have hlt1 : s1.val < n + 1 := by omega
            simp only [hlt, hlt1, ↓reduceIte]
            rw [hsn]
            simp only [↓reduceIte, Semiring.one_mul]
            apply Fin.ext; change (0 + (g _).val) % q = (g _).val
            rw [Nat.zero_add, Nat.mod_eq_of_lt (g _).isLt]
          · by_cases hlt : s1.val < n
            · have hlt1 : s1.val < n + 1 := by omega
              simp only [hlt, hsn, hlt1, ↓reduceIte, Semiring.zero_mul]
              apply Fin.ext; change ((g _).val + 0) % q = (g _).val
              rw [Nat.add_zero, Nat.mod_eq_of_lt (g _).isLt]
            · have hlt1 : ¬ (s1.val < n + 1) := by omega
              simp only [hlt, hsn, hlt1, ↓reduceIte, Semiring.zero_mul]
              apply Fin.ext; simp
      have h8 := hgen 8 (Nat.le_refl 8)
      simp only [s1.isLt, ↓reduceIte] at h8
      exact h8
    rw [sumFq_congr q (fun s2 hs2 => by rw [hDelta s2 hs2]), hcollapse]
    congr 1; apply Fin.ext
    dsimp only [s1, r]
    rw [Nat.mod_eq_of_lt s1.isLt, Nat.mul_comm (k.val / m) m, Nat.div_add_mod]
  -- (1b) `rqToSlots (slotsToRq sl) = sl`:
  have hRight : ∀ sl : Fin 8 → SlotRing q m, rqToSlots q m z16 (slotsToRq q m z16 sl) = sl := by
    intro sl; funext j1 r
    unfold rqToSlots slotsToRq
    dsimp only
    have hSimpIdx : ∀ s < 8,
        ((s % 8) * m + r.val) / m = s ∧ ((s % 8) * m + r.val) % m = r.val := by
      intro s hs
      rw [Nat.mod_eq_of_lt hs]
      have h1 : (r.val + m * s) / m = r.val / m + s := Nat.add_mul_div_left r.val s hmPos
      have h2 : r.val / m = 0 := Nat.div_eq_of_lt r.isLt
      have h3 : (r.val + m * s) % m = r.val % m := Nat.add_mul_mod_self_left r.val m s
      rw [Nat.mul_comm s m, Nat.add_comm _ r.val, h1, h2, Nat.zero_add, h3, Nat.mod_eq_of_lt r.isLt]
      exact ⟨rfl, rfl⟩
    have hStep1 : sumFq q 8 (fun s =>
        (slotRoot q z16 j1 ^ s) *
        sumFq q 8 (fun j2 =>
          (invFq q (Fin.ofNat q 8) *
           (slotRoot q z16 ⟨j2 % 8, Nat.mod_lt _ (by decide)⟩ ^ ((16 - ((s % 8) * m + r.val) / m) % 16))) *
          sl ⟨j2 % 8, Nat.mod_lt _ (by decide)⟩ ⟨((s % 8) * m + r.val) % m, Nat.mod_lt _ hmPos⟩)) =
        sumFq q 8 (fun j2 =>
          sumFq q 8 (fun s =>
            (slotRoot q z16 j1 ^ s) *
            (invFq q (Fin.ofNat q 8) *
             (slotRoot q z16 ⟨j2 % 8, Nat.mod_lt _ (by decide)⟩ ^ ((16 - s) % 16)))) *
          sl ⟨j2 % 8, Nat.mod_lt _ (by decide)⟩ r) := by
      calc _ = sumFq q 8 (fun s => sumFq q 8 (fun j2 =>
              ((slotRoot q z16 j1 ^ s) *
               (invFq q (Fin.ofNat q 8) *
                (slotRoot q z16 ⟨j2 % 8, Nat.mod_lt _ (by decide)⟩ ^ ((16 - s) % 16)))) *
              sl ⟨j2 % 8, Nat.mod_lt _ (by decide)⟩ r)) := by
            apply sumFq_congr; intro s hs
            obtain ⟨hd, hm'⟩ := hSimpIdx s hs
            rw [← sumFq_mul_left]
            apply sumFq_congr; intro j2 _
            rw [hd, ← Semiring.mul_assoc]
            congr 1; congr 1; apply Fin.ext; exact hm'
        _ = _ := by
            rw [sumFq_swap]
            apply sumFq_congr; intro j2 _
            exact sumFq_mul_right q 8 _ _
    rw [hStep1]
    have hDeltaJ : ∀ j2 < 8,
        sumFq q 8 (fun s =>
          (slotRoot q z16 j1 ^ s) *
          (invFq q (Fin.ofNat q 8) *
           (slotRoot q z16 ⟨j2 % 8, Nat.mod_lt _ (by decide)⟩ ^ ((16 - s) % 16)))) =
        if j1.val = j2 then 1 else 0 := by
      intro j2 hj2
      have ho := hOrthJ j1 (List.mem_finRange j1) ⟨j2, hj2⟩ (List.mem_finRange _)
      simp only [decide_eq_true_eq] at ho
      have hj2Mod : (⟨j2 % 8, Nat.mod_lt _ (by decide)⟩ : Fin 8) = ⟨j2, hj2⟩ := by
        apply Fin.ext; exact Nat.mod_eq_of_lt hj2
      rw [hj2Mod]; exact ho
    rw [sumFq_congr q (fun j2 hj2 => by rw [hDeltaJ j2 hj2])]
    have hgen : ∀ n ≤ 8,
        sumFq q n (fun j2 =>
          (if j1.val = j2 then (1 : Fin q) else 0) * sl ⟨j2 % 8, Nat.mod_lt _ (by decide)⟩ r) =
        if j1.val < n then sl j1 r else 0 := by
      intro n hn; induction n with
      | zero => simp [sumFq]
      | succ n ihn =>
        simp only [sumFq, ihn (by omega)]
        by_cases hjn : j1.val = n
        · have hlt : ¬ (j1.val < n) := by omega
          have hlt1 : j1.val < n + 1 := by omega
          have hjEq : (⟨n % 8, Nat.mod_lt _ (by decide)⟩ : Fin 8) = j1 := by
            apply Fin.ext; dsimp only; rw [Nat.mod_eq_of_lt (by omega), hjn]
          simp only [hlt, hlt1, ↓reduceIte]
          rw [hjn]
          simp only [↓reduceIte, Semiring.one_mul, hjEq]
          apply Fin.ext; change (0 + (sl j1 r).val) % q = (sl j1 r).val
          rw [Nat.zero_add, Nat.mod_eq_of_lt (sl j1 r).isLt]
        · by_cases hlt : j1.val < n
          · have hlt1 : j1.val < n + 1 := by omega
            simp only [hlt, hjn, hlt1, ↓reduceIte, Semiring.zero_mul]
            apply Fin.ext; change ((sl j1 r).val + 0) % q = (sl j1 r).val
            rw [Nat.add_zero, Nat.mod_eq_of_lt (sl j1 r).isLt]
          · have hlt1 : ¬ (j1.val < n + 1) := by omega
            simp only [hlt, hjn, hlt1, ↓reduceIte, Semiring.zero_mul]
            apply Fin.ext; simp
    have h8 := hgen 8 (Nat.le_refl 8)
    simp only [j1.isLt, ↓reduceIte] at h8
    exact h8
  -- (2) Multiplicative homomorphism `(rqToSlots (mulRq a b)) j = mulSlot zj (rqToSlots a j) (rqToSlots b j)`:
  have hMulHom : ∀ (a b : Rq q (8 * m)) (j : Fin 8),
      rqToSlots q m z16 (mulRq q (8 * m) a b) j =
      mulSlot q m (slotRoot q z16 j) (rqToSlots q m z16 a j) (rqToSlots q m z16 b j) := by
    intro a b j
    let zj := slotRoot q z16 j
    have hRootJ := hRoots j (List.mem_finRange j)
    simp only [decide_eq_true_eq, bne_iff_ne] at hRootJ
    have hzj8 : zj ^ 8 = -(1 : Fin q) := hRootJ.1.1.2
    funext r
    unfold rqToSlots mulRq mulSlot
    dsimp only
    -- Split `sumFq q (8 * m)` as `∑_{s1 < 8} ∑_{r1 < m} F(s1 * m + r1)`:
    have hSplit8m : ∀ F : Nat → Fin q,
        sumFq q (8 * m) F = sumFq q 8 (fun s1 => sumFq q m (fun r1 => F (s1 * m + r1))) := by
      have hgen : ∀ (k : Nat) (F : Nat → Fin q),
          sumFq q (k * m) F = sumFq q k (fun s1 => sumFq q m (fun r1 => F (s1 * m + r1))) := by
        intro k; induction k with
        | zero => simp [sumFq]
        | succ k ihk =>
          intro F
          have hkm : (k + 1) * m = k * m + m := by rw [Nat.add_mul, Nat.one_mul]
          rw [hkm]
          have hAddLen : ∀ (a0 b0 : Nat) (G : Nat → Fin q),
              sumFq q (a0 + b0) G = sumFq q a0 G + sumFq q b0 (fun x => G (a0 + x)) := by
            intro a0 b0; induction b0 with
            | zero =>
              intro G; simp only [Nat.add_zero, sumFq]
              apply Fin.ext; change (sumFq q a0 G).val = ((sumFq q a0 G).val + 0) % q
              rw [Nat.add_zero, Nat.mod_eq_of_lt (sumFq q a0 G).isLt]
            | succ b0 ihb =>
              intro G
              rw [show a0 + (b0 + 1) = (a0 + b0) + 1 by omega]
              simp only [sumFq, ihb G]
              apply Fin.ext
              change ((((sumFq q a0 G).val + (sumFq q b0 fun x => G (a0 + x)).val) % q) + (G (a0 + b0)).val) % q =
                     ((sumFq q a0 G).val + (((sumFq q b0 fun x => G (a0 + x)).val + (G (a0 + b0)).val) % q)) % q
              simp only [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
          rw [hAddLen (k * m) m F, ihk F]
          rfl
      exact hgen 8
    -- Swap `r1 < m` to the outside on LHS and match RHS term by term for each `(r1, s1, s2)`!
    have hLhsSwap :
        sumFq q 8 (fun s =>
          (zj ^ s) *
          sumFq q (8 * m) (fun i =>
            let j_idx := if i ≤ (s % 8) * m + r.val then ((s % 8) * m + r.val) - i else ((s % 8) * m + r.val) + 8 * m - i
            let term := a ⟨i % (8 * m), Nat.mod_lt _ (by omega)⟩ * b ⟨j_idx % (8 * m), Nat.mod_lt _ (by omega)⟩
            if i ≤ (s % 8) * m + r.val then term else -term)) =
        sumFq q m (fun r1 =>
          sumFq q 8 (fun s1 =>
            sumFq q 8 (fun s =>
              let i := s1 * m + r1
              let j_idx := if i ≤ (s % 8) * m + r.val then ((s % 8) * m + r.val) - i else ((s % 8) * m + r.val) + 8 * m - i
              let term := a ⟨i % (8 * m), Nat.mod_lt _ (by omega)⟩ * b ⟨j_idx % (8 * m), Nat.mod_lt _ (by omega)⟩
              (zj ^ s) * (if i ≤ (s % 8) * m + r.val then term else -term)))) := by
      calc _ = sumFq q 8 (fun s => sumFq q 8 (fun s1 => sumFq q m (fun r1 =>
              let i := s1 * m + r1
              let j_idx := if i ≤ (s % 8) * m + r.val then ((s % 8) * m + r.val) - i else ((s % 8) * m + r.val) + 8 * m - i
              let term := a ⟨i % (8 * m), Nat.mod_lt _ (by omega)⟩ * b ⟨j_idx % (8 * m), Nat.mod_lt _ (by omega)⟩
              (zj ^ s) * (if i ≤ (s % 8) * m + r.val then term else -term)))) := by
            apply sumFq_congr; intro s _
            rw [hSplit8m, ← sumFq_mul_left]
            apply sumFq_congr; intro s1 _
            rw [← sumFq_mul_left]
        _ = sumFq q 8 (fun s1 => sumFq q 8 (fun s => sumFq q m (fun r1 => _))) := sumFq_swap q 8 8 _
        _ = sumFq q 8 (fun s1 => sumFq q m (fun r1 => sumFq q 8 (fun s => _))) := by
            apply sumFq_congr; intro s1 _; exact sumFq_swap q 8 m _
        _ = _ := sumFq_swap q 8 m _
    rw [hLhsSwap]
    apply sumFq_congr; intro r1 hr1
    -- Expand RHS at `r1`:
    let r2 := if r1 ≤ r.val then r.val - r1 else r.val + m - r1
    have hr2 : r2 < m := by dsimp only [r2]; split <;> omega
    have hr1Mod : r1 % m = r1 := Nat.mod_eq_of_lt hr1
    have hr2Mod : r2 % m = r2 := Nat.mod_eq_of_lt hr2
    have hRhsExpand :
        (let term :=
          sumFq q 8 (fun s1 => (zj ^ s1) * a ⟨(s1 % 8) * m + (r1 % m), slot_mod_idx_lt s1 (Nat.mod_lt _ hmPos)⟩) *
          sumFq q 8 (fun s2 => (zj ^ s2) * b ⟨(s2 % 8) * m + (r2 % m), slot_mod_idx_lt s2 (Nat.mod_lt _ hmPos)⟩);
         if r1 ≤ r.val then term else zj * term) =
        sumFq q 8 (fun s1 =>
          sumFq q 8 (fun s2 =>
            let prod := ((zj ^ s1) * a ⟨(s1 % 8) * m + r1, slot_mod_idx_lt s1 hr1⟩) *
                        ((zj ^ s2) * b ⟨(s2 % 8) * m + r2, slot_mod_idx_lt s2 hr2⟩)
            if r1 ≤ r.val then prod else zj * prod)) := by
      dsimp only
      by_cases hle : r1 ≤ r.val
      · simp only [hle, ↓reduceIte, hr1Mod, hr2Mod, ← sumFq_mul_right]
        apply sumFq_congr; intro s1 _; rw [← sumFq_mul_left]
      · simp only [hle, ↓reduceIte, hr1Mod, hr2Mod, ← sumFq_mul_right]
        rw [← sumFq_mul_left]
        apply sumFq_congr; intro s1 _
        rw [← sumFq_mul_left, ← sumFq_mul_left]
    refine Eq.trans ?_ hRhsExpand.symm
    apply sumFq_congr; intro s1 hs1
    -- Reindex `s < 8` on LHS by `s = (s1 + s2 + carry) % 8` where `carry = if r1 ≤ r.val then 0 else 1`!
    -- Cyclic shift invariance of `sumFq q 8`: `∑_{s < 8} G s = ∑_{s2 < 8} G ((s2 + sh) % 8)`!
    have hAddLen8 : ∀ (a0 b0 : Nat) (G : Nat → Fin q),
        sumFq q (a0 + b0) G = sumFq q a0 G + sumFq q b0 (fun x => G (a0 + x)) := by
      intro a0 b0; induction b0 with
      | zero =>
        intro G; simp only [Nat.add_zero, sumFq]; apply Fin.ext
        change (sumFq q a0 G).val = ((sumFq q a0 G).val + 0) % q
        rw [Nat.add_zero, Nat.mod_eq_of_lt (sumFq q a0 G).isLt]
      | succ b0 ihb =>
        intro G; rw [show a0 + (b0 + 1) = (a0 + b0) + 1 by omega]
        simp only [sumFq, ihb G]; apply Fin.ext
        change ((((sumFq q a0 G).val + (sumFq q b0 fun x => G (a0 + x)).val) % q) + (G (a0 + b0)).val) % q =
               ((sumFq q a0 G).val + (((sumFq q b0 fun x => G (a0 + x)).val + (G (a0 + b0)).val) % q)) % q
        simp only [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
    have hCyclic8 : ∀ (sh : Nat) (G : Nat → Fin q),
        sh ≤ 8 → sumFq q 8 G = sumFq q 8 (fun s2 => G ((s2 + sh) % 8)) := by
      intro sh G hsh
      by_cases hsh8 : sh = 8
      · subst hsh8
        apply sumFq_congr; intro s2 hs2
        rw [Nat.add_mod_right, Nat.mod_eq_of_lt hs2]
      · have hL : sumFq q 8 G = sumFq q sh G + sumFq q (8 - sh) (fun x => G (sh + x)) := by
          have he : 8 = sh + (8 - sh) := by omega
          conv => lhs; arg 2; rw [he]
          exact hAddLen8 sh (8 - sh) G
        have hR : sumFq q 8 (fun s2 => G ((s2 + sh) % 8)) =
            sumFq q (8 - sh) (fun s2 => G ((s2 + sh) % 8)) +
            sumFq q sh (fun x => G (((8 - sh + x) + sh) % 8)) := by
          have he : 8 = (8 - sh) + sh := by omega
          conv => lhs; arg 2; rw [he]
          exact hAddLen8 (8 - sh) sh (fun s2 => G ((s2 + sh) % 8))
        have c1 : sumFq q (8 - sh) (fun s2 => G ((s2 + sh) % 8)) =
            sumFq q (8 - sh) (fun x => G (sh + x)) := by
          apply sumFq_congr; intro s2 hs2
          rw [Nat.mod_eq_of_lt (by omega), Nat.add_comm]
        have c2 : sumFq q sh (fun x => G (((8 - sh + x) + sh) % 8)) = sumFq q sh G := by
          apply sumFq_congr; intro x hx
          rw [show (8 - sh + x) + sh = x + 8 by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
        rw [hL, hR, c1, c2]
        apply Fin.ext; change (_ + _) % q = (_ + _) % q; rw [Nat.add_comm]
    have hNegMul : ∀ x y : Fin q, x * (-y) = -(x * y) := by
      intro x y
      have hAddN : ∀ u : Fin q, u + (-u) = 0 := fun u => by
        apply Fin.ext
        let uv := u.val
        have huLt : uv < q := u.isLt
        by_cases hu : uv = 0
        · change (uv + (q - uv) % q) % q = 0; simp [hu]
        · change (uv + (q - uv) % q) % q = 0
          rw [Nat.mod_eq_of_lt (by omega : q - uv < q), show uv + (q - uv) = q by omega, Nat.mod_self]
      have hsum : x * y + x * (-y) = 0 := by
        rw [← Semiring.left_distrib, hAddN y, Semiring.mul_zero]
      have hsum2 : x * y + (-(x * y)) = 0 := hAddN (x * y)
      have hAdd0 : ∀ u : Fin q, 0 + u = u := fun u => by
        apply Fin.ext; change (0 + u.val) % q = u.val; rw [Nat.zero_add, Nat.mod_eq_of_lt u.isLt]
      have hAddC : ∀ u v : Fin q, u + v = v + u := fun u v => by
        apply Fin.ext; change (u.val + v.val) % q = (v.val + u.val) % q; rw [Nat.add_comm]
      have hAddA : ∀ u v w : Fin q, (u + v) + w = u + (v + w) := fun u v w => by
        apply Fin.ext; change (((u.val + v.val) % q) + w.val) % q = (u.val + ((v.val + w.val) % q)) % q
        simp only [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
      calc x * (-y) = 0 + x * (-y) := (hAdd0 _).symm
        _ = (x * y + (-(x * y))) + x * (-y) := by rw [hsum2]
        _ = (-(x * y)) + (x * y + x * (-y)) := by rw [hAddC (x * y), hAddA]
        _ = (-(x * y)) + 0 := by rw [hsum]
        _ = -(x * y) := by rw [hAddC, hAdd0]
    have hNeg1Mul : ∀ x : Fin q, (-(1 : Fin q)) * x = -x := by
      intro x; rw [fin_mul_comm, hNegMul, Semiring.mul_one]
    have hs1Mod : s1 % 8 = s1 := Nat.mod_eq_of_lt hs1
    by_cases hle : r1 ≤ r.val
    · -- Case `r1 ≤ r.val`: shift by `sh = s1` (`s1 ≤ 8`)!
      rw [hCyclic8 s1 _ (by omega)]
      apply sumFq_congr; intro s2 hs2
      have hs2Mod : s2 % 8 = s2 := Nat.mod_eq_of_lt hs2
      dsimp only [r2]
      simp only [hle, ↓reduceIte, Nat.mod_mod, hs1Mod, hs2Mod]
      have hiMod : (s1 * m + r1) % (8 * m) = s1 * m + r1 := Nat.mod_eq_of_lt (slot_idx_lt hs1 hr1)
      have hrSubLt : r.val - r1 < m := by have := r.isLt; omega
      by_cases hwrap : s2 + s1 < 8
      · have hsEq : (s2 + s1) % 8 = s2 + s1 := Nat.mod_eq_of_lt hwrap
        have hleIdx : s1 * m + r1 ≤ ((s2 + s1) % 8) * m + r.val := by
          rw [hsEq, Nat.add_mul]; omega
        have hjEq : (((s2 + s1) % 8) * m + r.val) - (s1 * m + r1) = s2 * m + (r.val - r1) := by
          rw [hsEq, Nat.add_mul]; omega
        have hjMod : (s2 * m + (r.val - r1)) % (8 * m) = s2 * m + (r.val - r1) :=
          Nat.mod_eq_of_lt (slot_idx_lt hs2 hrSubLt)
        simp only [hleIdx, ↓reduceIte, hiMod, hjEq, hjMod]
        rw [congrArg (zj ^ ·) (hsEq.trans (Nat.add_comm s2 s1)), Semiring.pow_add]
        -- `(zj^s1 * zj^s2) * (a * b) = (zj^s1 * a) * (zj^s2 * b)`:
        rw [Semiring.mul_assoc (zj ^ s1) (zj ^ s2) _,
            ← Semiring.mul_assoc (zj ^ s2) (a _) (b _),
            fin_mul_comm (zj ^ s2) (a _),
            Semiring.mul_assoc (a _) (zj ^ s2) (b _),
            ← Semiring.mul_assoc (zj ^ s1) (a _) _]
      · have hsEq : (s2 + s1) % 8 = s2 + s1 - 8 := by omega
        have hgtIdx : ¬ (s1 * m + r1 ≤ ((s2 + s1) % 8) * m + r.val) := by
          rw [hsEq]
          have : (s2 + s1 - 8) + 1 ≤ s1 := by omega
          have hm1 : ((s2 + s1 - 8) + 1) * m ≤ s1 * m := Nat.mul_le_mul_right m this
          rw [Nat.add_mul, Nat.one_mul] at hm1
          have := r.isLt; omega
        have hjEq : (((s2 + s1) % 8) * m + r.val) + 8 * m - (s1 * m + r1) = s2 * m + (r.val - r1) := by
          rw [hsEq]
          have h1 : (s2 + s1 - 8) * m + 8 * m = (s2 + s1) * m := by
            rw [← Nat.add_mul]; congr 1; omega
          have h2 : (s2 + s1) * m = s2 * m + s1 * m := Nat.add_mul s2 s1 m
          omega
        have hjMod : (s2 * m + (r.val - r1)) % (8 * m) = s2 * m + (r.val - r1) :=
          Nat.mod_eq_of_lt (slot_idx_lt hs2 hrSubLt)
        simp only [hgtIdx, ↓reduceIte, hiMod, hjEq, hjMod, hNegMul]
        rw [congrArg (zj ^ ·) hsEq]
        have hpow : zj ^ (s1 + s2) = -(zj ^ (s2 + s1 - 8)) := by
          have h8 : s1 + s2 = 8 + (s2 + s1 - 8) := by omega
          rw [h8, Semiring.pow_add, hzj8, hNeg1Mul]
        have hNegNegFq : ∀ x : Fin q, -(-x) = x := fun x => by
          apply Fin.ext
          by_cases hx : x.val = 0
          · change (q - (q - x.val) % q) % q = x.val; simp [hx]
          · change (q - (q - x.val) % q) % q = x.val
            have hxLt := x.isLt
            rw [Nat.mod_eq_of_lt (by omega : q - x.val < q),
                show q - (q - x.val) = x.val by omega, Nat.mod_eq_of_lt x.isLt]
        calc -(zj ^ (s2 + s1 - 8) * (a ⟨s1 * m + r1, slot_idx_lt hs1 hr1⟩ * b ⟨s2 * m + (r.val - r1), slot_idx_lt hs2 hrSubLt⟩))
            = (-(-(zj ^ (s1 + s2)))) * (a ⟨s1 * m + r1, slot_idx_lt hs1 hr1⟩ * b ⟨s2 * m + (r.val - r1), slot_idx_lt hs2 hrSubLt⟩) := by
              rw [hpow, hNegNegFq, ← hNeg1Mul, ← Semiring.mul_assoc, hNeg1Mul]
          _ = (zj ^ s1 * a ⟨s1 * m + r1, slot_idx_lt hs1 hr1⟩) * (zj ^ s2 * b ⟨s2 * m + (r.val - r1), slot_idx_lt hs2 hrSubLt⟩) := by
              rw [hNegNegFq, Semiring.pow_add,
                  Semiring.mul_assoc (zj ^ s1) (zj ^ s2) _,
                  ← Semiring.mul_assoc (zj ^ s2) (a _) (b _),
                  fin_mul_comm (zj ^ s2) (a _),
                  Semiring.mul_assoc (a _) (zj ^ s2) (b _),
                  ← Semiring.mul_assoc (zj ^ s1) (a _) _]
    · -- Case `r.val < r1`: shift by `sh = s1 + 1` (`s1 + 1 ≤ 8`)!
      rw [hCyclic8 (s1 + 1) _ (by omega)]
      apply sumFq_congr; intro s2 hs2
      have hs2Mod : s2 % 8 = s2 := Nat.mod_eq_of_lt hs2
      dsimp only [r2]
      simp only [hle, ↓reduceIte, Nat.mod_mod, hs1Mod, hs2Mod]
      have hiMod : (s1 * m + r1) % (8 * m) = s1 * m + r1 := Nat.mod_eq_of_lt (slot_idx_lt hs1 hr1)
      have hrWrapLt : r.val + m - r1 < m := by omega
      by_cases hwrap : s2 + (s1 + 1) < 8
      · have hsEq : (s2 + (s1 + 1)) % 8 = s2 + s1 + 1 := by
          rw [Nat.mod_eq_of_lt hwrap]; omega
        have hleIdx : s1 * m + r1 ≤ ((s2 + (s1 + 1)) % 8) * m + r.val := by
          rw [hsEq]
          have : s1 + 1 ≤ s2 + s1 + 1 := by omega
          have hm1 : (s1 + 1) * m ≤ (s2 + s1 + 1) * m := Nat.mul_le_mul_right m this
          rw [Nat.add_mul, Nat.one_mul] at hm1
          omega
        have hjEq : (((s2 + (s1 + 1)) % 8) * m + r.val) - (s1 * m + r1) =
            s2 * m + (r.val + m - r1) := by
          rw [hsEq]
          have : (s2 + s1 + 1) * m = s2 * m + s1 * m + m := by
            rw [Nat.add_mul, Nat.add_mul, Nat.one_mul]
          omega
        have hjMod : (s2 * m + (r.val + m - r1)) % (8 * m) = s2 * m + (r.val + m - r1) :=
          Nat.mod_eq_of_lt (slot_idx_lt hs2 hrWrapLt)
        simp only [hleIdx, ↓reduceIte, hiMod, hjEq, hjMod]
        have hpow : zj ^ (s2 + s1 + 1) = zj * (zj ^ s1 * zj ^ s2) := by
          have : s2 + s1 + 1 = 1 + (s1 + s2) := by omega
          rw [this, Semiring.pow_add, Semiring.pow_one, Semiring.pow_add]
        rw [congrArg (zj ^ ·) hsEq, hpow,
            Semiring.mul_assoc zj (zj ^ s1 * zj ^ s2) _]
        congr 1
        rw [Semiring.mul_assoc (zj ^ s1) (zj ^ s2) _,
            ← Semiring.mul_assoc (zj ^ s2) (a _) (b _),
            fin_mul_comm (zj ^ s2) (a _),
            Semiring.mul_assoc (a _) (zj ^ s2) (b _),
            ← Semiring.mul_assoc (zj ^ s1) (a _) _]
      · have hsEq : (s2 + (s1 + 1)) % 8 = s2 + s1 + 1 - 8 := by omega
        have hgtIdx : ¬ (s1 * m + r1 ≤ ((s2 + (s1 + 1)) % 8) * m + r.val) := by
          rw [hsEq]
          have hle1 : s2 + s1 + 1 - 8 ≤ s1 := by omega
          have hm1 : (s2 + s1 + 1 - 8) * m ≤ s1 * m := Nat.mul_le_mul_right m hle1
          omega
        have hjEq : (((s2 + (s1 + 1)) % 8) * m + r.val) + 8 * m - (s1 * m + r1) =
            s2 * m + (r.val + m - r1) := by
          rw [hsEq]
          have h1 : (s2 + s1 + 1 - 8) * m + 8 * m = (s2 + s1 + 1) * m := by
            rw [← Nat.add_mul]; congr 1; omega
          have h2 : (s2 + s1 + 1) * m = s2 * m + s1 * m + m := by
            rw [Nat.add_mul, Nat.add_mul, Nat.one_mul]
          omega
        have hjMod : (s2 * m + (r.val + m - r1)) % (8 * m) = s2 * m + (r.val + m - r1) :=
          Nat.mod_eq_of_lt (slot_idx_lt hs2 hrWrapLt)
        simp only [hgtIdx, ↓reduceIte, hiMod, hjEq, hjMod, hNegMul]
        rw [congrArg (zj ^ ·) hsEq]
        have hpow : zj * (zj ^ s1 * zj ^ s2) = -(zj ^ (s2 + s1 + 1 - 8)) := by
          have : zj * (zj ^ s1 * zj ^ s2) = zj ^ (8 + (s2 + s1 + 1 - 8)) := by
            have he : 8 + (s2 + s1 + 1 - 8) = 1 + (s1 + s2) := by omega
            rw [he, Semiring.pow_add, Semiring.pow_one, Semiring.pow_add]
          rw [this, Semiring.pow_add, hzj8, hNeg1Mul]
        have hNegNegFq : ∀ x : Fin q, -(-x) = x := fun x => by
          apply Fin.ext
          by_cases hx : x.val = 0
          · change (q - (q - x.val) % q) % q = x.val; simp [hx]
          · change (q - (q - x.val) % q) % q = x.val
            have hxLt := x.isLt
            rw [Nat.mod_eq_of_lt (by omega : q - x.val < q),
                show q - (q - x.val) = x.val by omega, Nat.mod_eq_of_lt x.isLt]
        calc -(zj ^ (s2 + s1 + 1 - 8) * (a ⟨s1 * m + r1, slot_idx_lt hs1 hr1⟩ * b ⟨s2 * m + (r.val + m - r1), slot_idx_lt hs2 hrWrapLt⟩))
            = (-(-(zj * (zj ^ s1 * zj ^ s2)))) * (a ⟨s1 * m + r1, slot_idx_lt hs1 hr1⟩ * b ⟨s2 * m + (r.val + m - r1), slot_idx_lt hs2 hrWrapLt⟩) := by
              rw [hpow, hNegNegFq, ← hNeg1Mul, ← Semiring.mul_assoc, hNeg1Mul]
          _ = zj * ((zj ^ s1 * a ⟨s1 * m + r1, slot_idx_lt hs1 hr1⟩) * (zj ^ s2 * b ⟨s2 * m + (r.val + m - r1), slot_idx_lt hs2 hrWrapLt⟩)) := by
              rw [hNegNegFq,
                  Semiring.mul_assoc zj (zj ^ s1 * zj ^ s2) _]
              congr 1
              rw [Semiring.mul_assoc (zj ^ s1) (zj ^ s2) _,
                  ← Semiring.mul_assoc (zj ^ s2) (a _) (b _),
                  fin_mul_comm (zj ^ s2) (a _),
                  Semiring.mul_assoc (a _) (zj ^ s2) (b _),
                  ← Semiring.mul_assoc (zj ^ s1) (a _) _]
  -- (3) Constructive unit inversion when all 8 slots are nonzero!
  have hOneSlots : ∀ j : Fin 8, rqToSlots q m z16 (oneRq q (8 * m)) j = oneSlot q m := by
    intro j; funext r
    unfold rqToSlots oneRq oneSlot
    dsimp only
    by_cases hr0 : r.val = 0
    · simp only [hr0, ↓reduceIte, Nat.add_zero]
      have hmNe : ∀ s : Nat, 1 ≤ s → s * m ≠ 0 := fun s hs => by
        have : 1 * m ≤ s * m := Nat.mul_le_mul_right m hs
        omega
      have hm0 : (0 % 8) * m = 0 := Nat.zero_mul m
      have hm1 : (1 % 8) * m ≠ 0 := hmNe 1 (by decide)
      have hm2 : (2 % 8) * m ≠ 0 := hmNe 2 (by decide)
      have hm3 : (3 % 8) * m ≠ 0 := hmNe 3 (by decide)
      have hm4 : (4 % 8) * m ≠ 0 := hmNe 4 (by decide)
      have hm5 : (5 % 8) * m ≠ 0 := hmNe 5 (by decide)
      have hm6 : (6 % 8) * m ≠ 0 := hmNe 6 (by decide)
      have hm7 : (7 % 8) * m ≠ 0 := hmNe 7 (by decide)
      simp only [sumFq, hm0, hm1, hm2, hm3, hm4, hm5, hm6, hm7, ↓reduceIte,
                 Semiring.pow_zero, Semiring.mul_one, Semiring.mul_zero]
      apply Fin.ext
      change ((((((((0 + 1 % q) % q + 0) % q + 0) % q + 0) % q + 0) % q + 0) % q + 0) % q + 0) % q = 1 % q
      simp
    · simp only [hr0, ↓reduceIte]
      have hne : ∀ s : Nat, (s % 8) * m + r.val ≠ 0 := fun _ => by omega
      simp only [sumFq, hne, ↓reduceIte, Semiring.mul_zero]
      apply Fin.ext; simp
  refine ⟨hLeft, hRight, hMulHom, ?_⟩
  intro g hAllNz
  -- Show for every `j : Fin 8`, `rqToSlots (mulRq g (invRq g)) j = oneSlot q m` and vice versa, then apply `hLeft`!
  have hSlotInv : ∀ j : Fin 8,
      let zj := slotRoot q z16 j
      mulSlot q m zj (rqToSlots q m z16 g j)
        (towerToSlot q t (towerInv q zj t (slotToTower q t (rqToSlots q m z16 g j)))) = oneSlot q m ∧
      mulSlot q m zj
        (towerToSlot q t (towerInv q zj t (slotToTower q t (rqToSlots q m z16 g j))))
        (rqToSlots q m z16 g j) = oneSlot q m := by
    intro j
    let zj := slotRoot q z16 j
    have hRootJ := hRoots j (List.mem_finRange j)
    simp only [decide_eq_true_eq, bne_iff_ne] at hRootJ
    obtain ⟨⟨⟨hzj0, _⟩, hEulerPos⟩, hEulerNeg⟩ := hRootJ
    have hEuler1 : zj ^ ((q - 1) / 2) ≠ 1 := by
      intro h
      apply hEulerPos
      rw [modPowGen_spec (by omega) zj ((q - 1) / 2) (by omega), h]
      change 1 % q = 1
      exact Nat.mod_eq_of_lt (by omega : 1 < q)
    have hNegZj0 : (-zj) ≠ 0 := by
      intro h
      apply hzj0
      have hv := congrArg Fin.val h
      change (q - zj.val) % q = 0 at hv
      have := zj.isLt
      by_cases hz : zj.val = 0
      · exact Fin.ext hz
      · rw [Nat.mod_eq_of_lt (by omega)] at hv; omega
    have hEuler2 : (-zj) ^ ((q - 1) / 2) ≠ 1 := by
      intro h
      apply hEulerNeg
      rw [modPowGen_spec (by omega) (-zj) ((q - 1) / 2) (by omega), h]
      change 1 % q = 1
      exact Nat.mod_eq_of_lt (by omega : 1 < q)
    have hNoSq1 := nonSquare_of_euler_criterion q hq2 hqOdd hFermat zj hzj0 hEuler1
    have hNoSq2 := nonSquare_of_euler_criterion q hq2 hqOdd hFermat (-zj) hNegZj0 hEuler2
    let sj := rqToSlots q m z16 g j
    let uj := slotToTower q t sj
    have huj_nz : uj ≠ towerZero q t := by
      intro he
      apply hAllNz j
      have h1 := congrArg (towerToSlot q t) he
      rw [(slotToTower_roundtrip q t).1 sj, ← (slotToTower_zero_one q t).1,
          (slotToTower_roundtrip q t).1 (zeroSlot q m)] at h1
      exact h1
    obtain ⟨_, hInvR, hInvL⟩ := tower2_field_inv_spec q hq2 hqOdd hq64 hFermat zj hNoSq1 hNoSq2 t uj huj_nz
    have hMulIso := (towerToSlot_mul_hom q zj t).2.2
    have hOneIso : towerToSlot q t (towerOne q t) = oneSlot q m := by
      rw [← (slotToTower_zero_one q t).2, (slotToTower_roundtrip q t).1]
    constructor
    · calc mulSlot q m zj sj (towerToSlot q t (towerInv q zj t uj))
          = mulSlot q m zj (towerToSlot q t uj) (towerToSlot q t (towerInv q zj t uj)) := by
            rw [(slotToTower_roundtrip q t).1 sj]
        _ = towerToSlot q t (towerMul q zj t uj (towerInv q zj t uj)) := (hMulIso _ _).symm
        _ = towerToSlot q t (towerOne q t) := by rw [hInvR]
        _ = oneSlot q m := hOneIso
    · calc mulSlot q m zj (towerToSlot q t (towerInv q zj t uj)) sj
          = mulSlot q m zj (towerToSlot q t (towerInv q zj t uj)) (towerToSlot q t uj) := by
            rw [(slotToTower_roundtrip q t).1 sj]
        _ = towerToSlot q t (towerMul q zj t (towerInv q zj t uj) uj) := (hMulIso _ _).symm
        _ = towerToSlot q t (towerOne q t) := by rw [hInvL]
        _ = oneSlot q m := hOneIso
  constructor
  · rw [← hLeft (mulRq q (8 * m) g (invRq q t z16 g)), ← hLeft (oneRq q (8 * m))]
    congr 1; funext j
    rw [hMulHom, hOneSlots]
    unfold invRq
    dsimp only
    rw [hRight]
    exact (hSlotInv j).1
  · rw [← hLeft (mulRq q (8 * m) (invRq q t z16 g) g), ← hLeft (oneRq q (8 * m))]
    congr 1; funext j
    rw [hMulHom, hOneSlots]
    unfold invRq
    dsimp only
    rw [hRight]
    exact (hSlotInv j).2

/-- Integer-to-`Fin q` bridge: `Fin.ofNat q ((x % q + q).toNat)` is a ring homomorphism! -/
private def intToFq (q : Nat) [NeZero q] (x : Int) : Fin q :=
  Fin.ofNat q ((x % (q : Int) + (q : Int)).toNat)

private theorem intToFq_zero_iff_dvd (q : Nat) [hq : NeZero q] (x : Int) :
    intToFq q x = 0 ↔ ((q : Int) ∣ x) := by
  have hqPos : 0 < q := Nat.pos_of_ne_zero hq.out
  have hqInt : (0 : Int) < (q : Int) := Int.ofNat_lt.mpr hqPos
  have hrem0 : 0 ≤ x % (q : Int) := Int.emod_nonneg x (by omega)
  have hremLt : x % (q : Int) < (q : Int) := Int.emod_lt_of_pos x hqInt
  unfold intToFq
  constructor
  · intro h
    have hv := congrArg Fin.val h
    change ((x % (q : Int) + (q : Int)).toNat) % q = 0 at hv
    by_cases hr0 : x % (q : Int) = 0
    · exact Int.dvd_of_emod_eq_zero hr0
    · exfalso
      have hnEq : ((x % (q : Int) + (q : Int)).toNat) = (x % (q : Int)).toNat + q := by omega
      rw [hnEq, Nat.add_mod_right] at hv
      have hrLtQ : (x % (q : Int)).toNat < q := by omega
      have hrPos : 0 < (x % (q : Int)).toNat := by omega
      rw [Nat.mod_eq_of_lt hrLtQ] at hv
      omega
  · intro ⟨k, hk⟩
    have hr0 : x % (q : Int) = 0 := by rw [hk, Int.mul_emod_right]
    apply Fin.ext
    change ((x % (q : Int) + (q : Int)).toNat) % q = 0
    rw [hr0, Int.zero_add, Int.toNat_natCast, Nat.mod_self]

private theorem intToFq_hom (q : Nat) [hq : NeZero q] :
    (intToFq q 0 = 0) ∧
    (∀ x y : Int, intToFq q (x + y) = intToFq q x + intToFq q y) ∧
    (∀ x : Int, intToFq q (-x) = -(intToFq q x)) ∧
    (∀ x y : Int, intToFq q (x * y) = intToFq q x * intToFq q y) := by
  have hqPos : 0 < q := Nat.pos_of_ne_zero hq.out
  have hqInt : (0 : Int) < (q : Int) := Int.ofNat_lt.mpr hqPos
  have hVal : ∀ x : Int, ((intToFq q x).val : Int) = x % (q : Int) := by
    intro x
    have hrem0 : 0 ≤ x % (q : Int) := Int.emod_nonneg x (by omega)
    have hremLt : x % (q : Int) < (q : Int) := Int.emod_lt_of_pos x hqInt
    change ((((x % (q : Int) + (q : Int)).toNat) % q : Nat) : Int) = x % (q : Int)
    have hnEq : (x % (q : Int) + (q : Int)).toNat = (x % (q : Int)).toNat + q := by omega
    rw [hnEq, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega : (x % (q : Int)).toNat < q)]
    omega
  refine ⟨?_, ?_, ?_, ?_⟩
  · apply Fin.ext; change ((0 % (q : Int) + (q : Int)).toNat) % q = 0
    rw [Int.zero_emod, Int.zero_add, Int.toNat_natCast, Nat.mod_self]
  · intro x y; apply Fin.ext
    have h1 : (((intToFq q (x + y)).val : Int)) = (((intToFq q x + intToFq q y).val : Int)) := by
      rw [hVal]
      change (x + y) % (q : Int) = ((((intToFq q x).val + (intToFq q y).val) % q : Nat) : Int)
      rw [Int.natCast_emod, Int.natCast_add, hVal x, hVal y, Int.add_emod]
    omega
  · intro x; apply Fin.ext
    have h1 : (((intToFq q (-x)).val : Int)) = (((-(intToFq q x)).val : Int)) := by
      rw [hVal (-x)]
      change (-x) % (q : Int) = (((q - (intToFq q x).val) % q : Nat) : Int)
      rw [Int.natCast_emod]
      have hlt : (intToFq q x).val ≤ q := Nat.le_of_lt (intToFq q x).isLt
      rw [Int.ofNat_sub hlt, hVal x]
      by_cases hr0 : x % (q : Int) = 0
      · have hdvd : (q : Int) ∣ x := Int.dvd_of_emod_eq_zero hr0
        obtain ⟨k, rfl⟩ := hdvd
        have hneg0 : (-(q * k)) % (q : Int) = 0 := by
          have : -((q : Int) * k) = (q : Int) * (-k) := by grind only
          rw [this, Int.mul_emod_right]
        rw [hneg0, hr0, Int.sub_zero, Int.emod_self]
      · have hrem0 : 0 ≤ x % (q : Int) := Int.emod_nonneg x (by omega)
        have hremLt : x % (q : Int) < (q : Int) := Int.emod_lt_of_pos x hqInt
        have hqSub : ((q : Int) - x % (q : Int)) % (q : Int) = (q : Int) - x % (q : Int) :=
          Int.emod_eq_of_lt (by omega) (by omega)
        rw [hqSub]
        have hmod : (x % (q : Int) - x) % (q : Int) = 0 := by
          rw [Int.sub_emod, Int.emod_emod, Int.sub_self, Int.zero_emod]
        obtain ⟨k, hk⟩ := Int.dvd_of_emod_eq_zero hmod
        have hnegEq : -x = ((q : Int) - x % (q : Int)) + (q : Int) * (k - 1) := by
          grind only
        rw [hnegEq, Int.add_mul_emod_self_left, hqSub]
    omega
  · intro x y; apply Fin.ext
    have h1 : (((intToFq q (x * y)).val : Int)) = (((intToFq q x * intToFq q y).val : Int)) := by
      rw [hVal (x * y)]
      change (x * y) % (q : Int) = ((((intToFq q x).val * (intToFq q y).val) % q : Nat) : Int)
      rw [Int.natCast_emod, Int.natCast_mul, hVal x, hVal y, Int.mul_emod]
    omega

private theorem intToFq_sumR (q : Nat) [NeZero q] (n : Nat) (f : Nat → Int) :
    intToFq q (sumR n f) = sumFq q n (fun i => intToFq q (f i)) := by
  obtain ⟨h0, hAdd, _, _⟩ := intToFq_hom q
  induction n with
  | zero => exact h0
  | succ n ih => simp only [sumR, sumFq, hAdd, ih]

/-- Coefficient-wise Lyubashevsky–Seiler degree-8 subfield norm divisibility:
    if `a(ζ_j) ≡ 0 (mod q)` for an 8th negacyclic root `ζ_j` (`ζ_j^8 = -1`), then `q ∣ norm8Int a`. -/
private theorem evalPoly8_norm8Chain_mod_q (q z16 : Nat) [NeZero q]
    (hCert : checkEightSlotCert q z16 = true)
    (a : Poly8Int) (j : Fin 8)
    (hVanish : sumFq q 8 (fun s => (slotRoot q z16 j ^ s) *
        intToFq q (a ⟨s % 8, Nat.mod_lt _ (by decide)⟩)) = 0) :
    ((q : Int) ∣ norm8Int a) := by
  -- Evaluate `a(Y) ↦ ∑_{s < 8} a_s ζ^s` in `Fin q` where `ζ^8 = -1`:
  -- Because `ζ^8 = -1`, `eval_ζ : ℤ[Y]/(Y^8 + 1) → Fin q` is a ring homomorphism!
  let zj := slotRoot q z16 j
  simp only [checkEightSlotCert, Bool.and_eq_true, List.all_eq_true] at hCert
  have hRootJ := hCert.1.1 j (List.mem_finRange j)
  simp only [decide_eq_true_eq] at hRootJ
  have hzj8 : zj ^ 8 = -(1 : Fin q) := hRootJ.1.1.2
  let ev (p : Poly8Int) : Fin q :=
    sumFq q 8 (fun s => (zj ^ s) * intToFq q (p ⟨s % 8, Nat.mod_lt _ (by decide)⟩))
  -- Prove `ev (mulPoly8Int u v) = ev u * ev v`:
  have hEvMul : ∀ u v : Poly8Int, ev (mulPoly8Int u v) = ev u * ev v := by
    intro u v
    -- Note `ev p = rqToSlots q 1 z16 (fun s => intToFq q (p s)) j 0`!
    -- Even directly: use `intToFq_hom` + the exact same 8-term cyclic shift as `hMulHom` at `m = 1`!
    obtain ⟨_, _, hNegH, hMulH⟩ := intToFq_hom q
    dsimp only [ev]
    have h1 : ∀ s < 8,
        intToFq q (mulPoly8Int u v ⟨s % 8, Nat.mod_lt _ (by decide)⟩) =
        sumFq q 8 (fun i =>
          let j_idx := if i ≤ s then s - i else s + 8 - i
          let term := intToFq q (u ⟨i % 8, Nat.mod_lt _ (by decide)⟩) *
                      intToFq q (v ⟨j_idx % 8, Nat.mod_lt _ (by decide)⟩)
          if i ≤ s then term else -term) := by
      intro s hs
      have hsMod : s % 8 = s := Nat.mod_eq_of_lt hs
      unfold mulPoly8Int
      dsimp only
      simp only [hsMod]
      rw [intToFq_sumR]
      apply sumFq_congr; intro i _
      by_cases hle : i ≤ s
      · simp only [hle, ↓reduceIte, Int.one_mul, hMulH]
      · simp only [hle, ↓reduceIte]
        have hm1 : (-1 : Int) * u ⟨i % 8, Nat.mod_lt _ (by decide)⟩ *
            v ⟨(s + 8 - i) % 8, Nat.mod_lt _ (by decide)⟩ =
            -(u ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * v ⟨(s + 8 - i) % 8, Nat.mod_lt _ (by decide)⟩) := by
          grind only
        rw [hm1, hNegH, hMulH]
    -- Use `eight_slot_crt_ring_iso_and_inv`? Even faster: `rqToSlots q 1 z16` at `m = 1` (`t = 0`)!
    -- At `t = 0` (`m = 1`), `mulRq q 8` IS that exact sum, and `mulSlot q 1 zj x y ⟨0, _⟩ = x 0 * y 0`!
    let uR : Rq q (8 * 1) := fun k => intToFq q (u ⟨k.val % 8, Nat.mod_lt _ (by decide)⟩)
    let vR : Rq q (8 * 1) := fun k => intToFq q (v ⟨k.val % 8, Nat.mod_lt _ (by decide)⟩)
    have hLhsEq : sumFq q 8 (fun s => (zj ^ s) * intToFq q (mulPoly8Int u v ⟨s % 8, Nat.mod_lt _ (by decide)⟩)) =
        sumFq q 8 (fun s => (zj ^ s) *
          sumFq q 8 (fun i =>
            let j_idx := if i ≤ s then s - i else s + 8 - i
            let term := uR ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * vR ⟨j_idx % 8, Nat.mod_lt _ (by decide)⟩
            if i ≤ s then term else -term)) := by
      apply sumFq_congr; intro s hs
      rw [h1 s hs]
      congr 1; apply sumFq_congr; intro i _
      dsimp only [uR, vR]
      simp only [Nat.mod_mod]
    rw [hLhsEq]
    -- Expand finite 8x8 identity in `Fin q` using `hzj8 : zj^8 = -1`!
    have hNegMul : ∀ x y : Fin q, x * (-y) = -(x * y) := by
      intro x y
      have hAdd0 : ∀ w : Fin q, w + 0 = w := fun w => by
        apply Fin.ext; change (w.val + 0) % q = w.val; simp [Nat.mod_eq_of_lt w.isLt]
      have hAddC : ∀ w1 w2 : Fin q, w1 + w2 = w2 + w1 := fun w1 w2 => by
        apply Fin.ext; change (w1.val + w2.val) % q = (w2.val + w1.val) % q; rw [Nat.add_comm]
      have hAddA : ∀ w1 w2 w3 : Fin q, (w1 + w2) + w3 = w1 + (w2 + w3) := fun w1 w2 w3 => by
        apply Fin.ext; change (((w1.val + w2.val) % q) + w3.val) % q = (w1.val + ((w2.val + w3.val) % q)) % q
        simp only [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
      have hAddN : ∀ w : Fin q, w + (-w) = 0 := fun w => by
        apply Fin.ext
        by_cases hw : w.val = 0
        · change (w.val + (q - w.val) % q) % q = 0; simp [hw]
        · change (w.val + (q - w.val) % q) % q = 0
          have hwLt := w.isLt
          rw [Nat.mod_eq_of_lt (by omega : q - w.val < q), show w.val + (q - w.val) = q by omega, Nat.mod_self]
      have hs1 : x * y + x * (-y) = 0 := by rw [← Semiring.left_distrib, hAddN, Semiring.mul_zero]
      calc x * (-y) = (-(x * y) + x * y) + x * (-y) := by rw [hAddC (-(x * y)), hAddN, hAddC 0, hAdd0]
        _ = -(x * y) + (x * y + x * (-y)) := hAddA _ _ _
        _ = -(x * y) := by rw [hs1, hAdd0]
    have hNeg1Mul : ∀ x : Fin q, (-(1 : Fin q)) * x = -x :=
      fun x => by rw [fin_mul_comm, hNegMul, Semiring.mul_one]
    have hNegNeg : ∀ x : Fin q, -(-x) = x := fun x => by
      apply Fin.ext
      by_cases hx : x.val = 0
      · change (q - (q - x.val) % q) % q = x.val; simp [hx]
      · change (q - (q - x.val) % q) % q = x.val
        have hxLt := x.isLt
        rw [Nat.mod_eq_of_lt (by omega : q - x.val < q),
            show q - (q - x.val) = x.val by omega, Nat.mod_eq_of_lt x.isLt]
    -- Swap `s` and `i`, reindex `s = (i + s2) % 8`:
    calc sumFq q 8 (fun s => (zj ^ s) * sumFq q 8 (fun i => _))
        = sumFq q 8 (fun s => sumFq q 8 (fun i =>
            (zj ^ s) * (let j_idx := if i ≤ s then s - i else s + 8 - i
                        let term := uR ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * vR ⟨j_idx % 8, Nat.mod_lt _ (by decide)⟩
                        if i ≤ s then term else -term))) := by
          apply sumFq_congr; intro s _; rw [← sumFq_mul_left]
      _ = sumFq q 8 (fun i => sumFq q 8 (fun s =>
            (zj ^ s) * (let j_idx := if i ≤ s then s - i else s + 8 - i
                        let term := uR ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * vR ⟨j_idx % 8, Nat.mod_lt _ (by decide)⟩
                        if i ≤ s then term else -term))) := sumFq_swap q 8 8 _
      _ = sumFq q 8 (fun i => sumFq q 8 (fun s2 =>
            ((zj ^ i) * uR ⟨i % 8, Nat.mod_lt _ (by decide)⟩) *
            ((zj ^ s2) * vR ⟨s2 % 8, Nat.mod_lt _ (by decide)⟩))) := by
          apply sumFq_congr; intro i hi
          have hAddLen8 : ∀ (a0 b0 : Nat) (G : Nat → Fin q),
              sumFq q (a0 + b0) G = sumFq q a0 G + sumFq q b0 (fun x => G (a0 + x)) := by
            intro a0 b0; induction b0 with
            | zero =>
              intro G; simp only [Nat.add_zero, sumFq]; apply Fin.ext
              change (sumFq q a0 G).val = ((sumFq q a0 G).val + 0) % q
              rw [Nat.add_zero, Nat.mod_eq_of_lt (sumFq q a0 G).isLt]
            | succ b0 ihb =>
              intro G; rw [show a0 + (b0 + 1) = (a0 + b0) + 1 by omega]
              simp only [sumFq, ihb G]; apply Fin.ext
              change ((((sumFq q a0 G).val + (sumFq q b0 fun x => G (a0 + x)).val) % q) + (G (a0 + b0)).val) % q =
                     ((sumFq q a0 G).val + (((sumFq q b0 fun x => G (a0 + x)).val + (G (a0 + b0)).val) % q)) % q
              simp only [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
          have hCyc : ∀ G : Nat → Fin q, sumFq q 8 G = sumFq q 8 (fun s2 => G ((s2 + i) % 8)) := by
            intro G
            have hL : sumFq q 8 G = sumFq q i G + sumFq q (8 - i) (fun x => G (i + x)) := by
              have he : 8 = i + (8 - i) := by omega
              conv => lhs; arg 2; rw [he]
              exact hAddLen8 i (8 - i) G
            have hR : sumFq q 8 (fun s2 => G ((s2 + i) % 8)) =
                sumFq q (8 - i) (fun s2 => G ((s2 + i) % 8)) +
                sumFq q i (fun x => G (((8 - i + x) + i) % 8)) := by
              have he : 8 = (8 - i) + i := by omega
              conv => lhs; arg 2; rw [he]
              exact hAddLen8 (8 - i) i (fun s2 => G ((s2 + i) % 8))
            have c1 : sumFq q (8 - i) (fun s2 => G ((s2 + i) % 8)) =
                sumFq q (8 - i) (fun x => G (i + x)) := by
              apply sumFq_congr; intro s2 hs2
              rw [Nat.mod_eq_of_lt (by omega), Nat.add_comm]
            have c2 : sumFq q i (fun x => G (((8 - i + x) + i) % 8)) = sumFq q i G := by
              apply sumFq_congr; intro x hx
              rw [show (8 - i + x) + i = x + 8 by omega, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
            rw [hL, hR, c1, c2]
            apply Fin.ext; change (_ + _) % q = (_ + _) % q; rw [Nat.add_comm]
          rw [hCyc]
          apply sumFq_congr; intro s2 hs2
          by_cases hw : s2 + i < 8
          · have hsEq : (s2 + i) % 8 = s2 + i := Nat.mod_eq_of_lt hw
            have hle : i ≤ (s2 + i) % 8 := by rw [hsEq]; omega
            have hjEq : (s2 + i) % 8 - i = s2 := by rw [hsEq]; omega
            simp only [hle, ↓reduceIte, hjEq]
            rw [congrArg (zj ^ ·) (hsEq.trans (Nat.add_comm s2 i)), Semiring.pow_add,
                Semiring.mul_assoc (zj ^ i) (zj ^ s2) _,
                ← Semiring.mul_assoc (zj ^ s2) (uR _) (vR _),
                fin_mul_comm (zj ^ s2) (uR _),
                Semiring.mul_assoc (uR _) (zj ^ s2) (vR _),
                ← Semiring.mul_assoc (zj ^ i) (uR _) _]
          · have hsEq : (s2 + i) % 8 = s2 + i - 8 := by omega
            have hgt : ¬ (i ≤ (s2 + i) % 8) := by rw [hsEq]; omega
            have hjEq : (s2 + i) % 8 + 8 - i = s2 := by rw [hsEq]; omega
            simp only [hgt, ↓reduceIte, hjEq, hNegMul]
            rw [congrArg (zj ^ ·) hsEq]
            have hp : zj ^ (i + s2) = -(zj ^ (s2 + i - 8)) := by
              rw [show i + s2 = 8 + (s2 + i - 8) by omega, Semiring.pow_add, hzj8, hNeg1Mul]
            calc -(zj ^ (s2 + i - 8) * (uR ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * vR ⟨s2 % 8, Nat.mod_lt _ (by decide)⟩))
                = (-(-(zj ^ (i + s2)))) * (uR ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * vR ⟨s2 % 8, Nat.mod_lt _ (by decide)⟩) := by
                  rw [hp, hNegNeg, ← hNeg1Mul, ← Semiring.mul_assoc, hNeg1Mul]
              _ = (zj ^ i * uR ⟨i % 8, Nat.mod_lt _ (by decide)⟩) *
                  (zj ^ s2 * vR ⟨s2 % 8, Nat.mod_lt _ (by decide)⟩) := by
                  rw [hNegNeg, Semiring.pow_add,
                      Semiring.mul_assoc (zj ^ i) (zj ^ s2) _,
                      ← Semiring.mul_assoc (zj ^ s2) (uR _) (vR _),
                      fin_mul_comm (zj ^ s2) (uR _),
                      Semiring.mul_assoc (uR _) (zj ^ s2) (vR _),
                      ← Semiring.mul_assoc (zj ^ i) (uR _) _]
      _ = _ := by
          rw [← sumFq_mul_right]
          apply sumFq_congr; intro i _
          rw [← sumFq_mul_left]
          apply sumFq_congr; intro s2 _
          dsimp only [uR, vR]
          simp only [Nat.mod_mod]
  -- Apply `hEvMul` 3 times to `norm8ChainPoly a`:
  let p1 := mulPoly8Int a (galPoly8Int a 15)
  let p2 := mulPoly8Int p1 (galPoly8Int p1 7)
  have hEvChain : ev (norm8ChainPoly a) = 0 := by
    unfold norm8ChainPoly
    change ev (mulPoly8Int p2 (galPoly8Int p2 5)) = 0
    rw [hEvMul, show p2 = mulPoly8Int p1 (galPoly8Int p1 7) from rfl, hEvMul,
        show p1 = mulPoly8Int a (galPoly8Int a 15) from rfl, hEvMul,
        show ev a = 0 from hVanish,
        Semiring.zero_mul, Semiring.zero_mul, Semiring.zero_mul]
  -- On the other hand, `norm8ChainPoly a` has non-constant coefficients `0`, so `ev (norm8ChainPoly a) = intToFq q (norm8Int a)`!
  have hVanNonConst := (norm8Int_pos_and_upper_bound a (sumNat 8 (fun i => (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩).natAbs)) (fun ⟨iv, hil⟩ => by
    have hc : iv = 0 ∨ iv = 1 ∨ iv = 2 ∨ iv = 3 ∨ iv = 4 ∨ iv = 5 ∨ iv = 6 ∨ iv = 7 := by omega
    rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [sumNat] <;> omega)).1
  have hEvConst : ev (norm8ChainPoly a) = intToFq q (norm8Int a) := by
    dsimp only [ev]
    obtain ⟨h0Fq, _, _, _⟩ := intToFq_hom q
    simp only [sumFq]
    rw [hVanNonConst ⟨1, by decide⟩ (by decide), hVanNonConst ⟨2, by decide⟩ (by decide),
        hVanNonConst ⟨3, by decide⟩ (by decide), hVanNonConst ⟨4, by decide⟩ (by decide),
        hVanNonConst ⟨5, by decide⟩ (by decide), hVanNonConst ⟨6, by decide⟩ (by decide),
        hVanNonConst ⟨7, by decide⟩ (by decide),
        h0Fq, Semiring.mul_zero, Semiring.pow_zero, Semiring.one_mul]
    apply Fin.ext
    change ((((((((0 + (intToFq q (norm8Int a)).val) % q + 0) % q + 0) % q + 0) % q + 0) % q + 0) % q + 0) % q + 0) % q =
           (intToFq q (norm8Int a)).val
    simp [Nat.mod_eq_of_lt (intToFq q (norm8Int a)).isLt]
  rw [hEvConst] at hEvChain
  exact (intToFq_zero_iff_dvd q (norm8Int a)).mp hEvChain

/-- **Master Lyubashevsky–Seiler Theorem (`lyubashevsky_seiler_q36_and_pls_ternary_units`)**:
1. Both `Q36 = 2^36 - 303` (`d = 64 = 8 * 8`) and `p_LS = 2^31 - 399` (`d = 256 = 8 * 32`) are primes
   satisfying `q % 32 = 17`, so `X^d + 1` splits into `k = 8` irreducible degree-`(d / 8)` slots
   `𝔽_q[X]/(X^{d / 8} - ζ_j)` (`j < 8`), each constructive-field-isomorphic to `Tower2`.
2. Over `Rq Q36 64`, **every** nonzero signed polynomial `g : Fin 64 → Int` with `‖g‖_∞ ≤ 7`
   (including all nonzero ternary differences `‖c - c'‖_∞ ≤ 2`, since `4096 * 7^8 < Q36`)
   is nonzero modulo `Q36` in all 8 slots and has an **explicit constructive unit inverse**
   `invRq Q36 3 z16Q36 (intToRq Q36 64 g)` satisfying `g * g⁻¹ = 1` and `g⁻¹ * g = 1`!
3. Over `Rq pLS 256`, **every** nonzero signed polynomial `g : Fin 256 → Int` with `‖g‖_∞ ≤ 5`
   (including all nonzero ternary differences `‖c - c'‖_∞ ≤ 2`, since `4096 * 5^8 < pLS`)
   is nonzero modulo `pLS` in all 8 slots and has an **explicit constructive unit inverse**
   `invRq pLS 5 z16PLS (intToRq pLS 256 g)` satisfying `g * g⁻¹ = 1` and `g⁻¹ * g = 1`! -/
theorem lyubashevsky_seiler_q36_and_pls_ternary_units :
    -- (1) Modulus congruences & certified primality of `Q36` and `pLS`:
    (Spliff.OuterCascade.Q36 % 32 = 17 ∧
     pLS % 32 = 17 ∧
     (∀ d : Nat, d ∣ Spliff.OuterCascade.Q36 → d = 1 ∨ d = Spliff.OuterCascade.Q36) ∧
     (∀ d : Nat, d ∣ pLS → d = 1 ∨ d = pLS) ∧
     4096 * (7 ^ 8) < Spliff.OuterCascade.Q36 ∧
     4096 * (5 ^ 8) < pLS) ∧
    -- (2) `Rq Q36 64` constructive unit invertibility for all nonzero `‖g‖_∞ ≤ 7` (hence `≤ 2`):
    (∀ g : Fin 64 → Int,
      (∃ i : Fin 64, g i ≠ 0) →
      (∀ i : Fin 64, (g i).natAbs ≤ 7) →
      let gR := intToRq Spliff.OuterCascade.Q36 64 g
      let gInv := invRq Spliff.OuterCascade.Q36 3 z16Q36 gR
      (∀ j : Fin 8, rqToSlots Spliff.OuterCascade.Q36 8 z16Q36 gR j ≠ zeroSlot Spliff.OuterCascade.Q36 8) ∧
      mulRq Spliff.OuterCascade.Q36 64 gR gInv = oneRq Spliff.OuterCascade.Q36 64 ∧
      mulRq Spliff.OuterCascade.Q36 64 gInv gR = oneRq Spliff.OuterCascade.Q36 64) ∧
    -- (3) `Rq pLS 256` constructive unit invertibility for all nonzero `‖g‖_∞ ≤ 5` (hence `≤ 2`):
    (∀ g : Fin 256 → Int,
      (∃ i : Fin 256, g i ≠ 0) →
      (∀ i : Fin 256, (g i).natAbs ≤ 5) →
      let gR := intToRq pLS 256 g
      let gInv := invRq pLS 5 z16PLS gR
      (∀ j : Fin 8, rqToSlots pLS 32 z16PLS gR j ≠ zeroSlot pLS 32) ∧
      mulRq pLS 256 gR gInv = oneRq pLS 256 ∧
      mulRq pLS 256 gInv gR = oneRq pLS 256) := by
  obtain ⟨hmQ, hmP, _, _, _, hpQ1, hpQ2, hpQ3, hpP1, hpP2, hpP3⟩ := q36_and_pls_lucas_certificates
  obtain ⟨hPrimeQ, hFermQ⟩ := lucas_fermat_and_prime Spliff.OuterCascade.Q36 7 q36LucasFactors
    (by decide) (by decide) hpQ1 hpQ2
    (by rw [show 7 % Spliff.OuterCascade.Q36 = 7 by decide]; exact hpQ3)
  obtain ⟨hPrimeP, hFermP⟩ := lucas_fermat_and_prime pLS 3 pLSLucasFactors
    (by decide) (by decide) hpP1 hpP2
    (by rw [show 3 % pLS = 3 by decide]; exact hpP3)
  obtain ⟨hSlotQ, hSlotP⟩ := q36_and_pls_eight_slot_certs
  -- General parametric unit-invertibility helper for `(q, t, z16, B)`:
  have hGeneral : ∀ (q t z16 B : Nat) [NeZero q],
      2 < q → q % 2 = 1 → q - 1 < 2 ^ 64 →
      (∀ x : Fin q, x ≠ 0 → x ^ (q - 1) = 1) →
      checkEightSlotCert q z16 = true →
      4096 * (B ^ 8) < q →
      ∀ g : Fin (8 * (2 ^ t)) → Int,
        (∃ i : Fin (8 * (2 ^ t)), g i ≠ 0) →
        (∀ i : Fin (8 * (2 ^ t)), (g i).natAbs ≤ B) →
        let _ : NeZero (8 * (2 ^ t)) := ⟨by have := Nat.pow_pos (a := 2) (n := t) (by decide); omega⟩
        let gR := intToRq q (8 * (2 ^ t)) g
        let gInv := invRq q t z16 gR
        (∀ j : Fin 8, rqToSlots q (2 ^ t) z16 gR j ≠ zeroSlot q (2 ^ t)) ∧
        mulRq q (8 * (2 ^ t)) gR gInv = oneRq q (8 * (2 ^ t)) ∧
        mulRq q (8 * (2 ^ t)) gInv gR = oneRq q (8 * (2 ^ t)) := by
    intro q t z16 B _ hq2 hqOdd hq64 hFerm hCert hBnd g ⟨i_nz, hi_nz⟩ hInfB
    dsimp only
    let m := 2 ^ t
    have hmPos : 0 < m := Nat.pow_pos (by decide)
    have hAllSlotsNz : ∀ j : Fin 8,
        rqToSlots q m z16 (intToRq q (8 * m) g) j ≠ zeroSlot q m := by
      intro j hSlot0
      let r : Fin m := ⟨i_nz.val % m, Nat.mod_lt _ hmPos⟩
      let iv := i_nz.val
      have hivLt : iv < m * 8 := by have h : iv < 8 * m := i_nz.isLt; rw [Nat.mul_comm] at h; exact h
      let s0 : Fin 8 := ⟨i_nz.val / m, Nat.div_lt_of_lt_mul hivLt⟩
      let ar : Poly8Int := fun s => g ⟨s.val * m + r.val, slot_idx_lt s.isLt r.isLt⟩
      have har_nz : ∃ s : Fin 8, ar s ≠ 0 := by
        refine ⟨s0, ?_⟩
        dsimp only [ar, s0, r]
        have hidx : (⟨(i_nz.val / m) * m + i_nz.val % m,
            by rw [Nat.mul_comm (i_nz.val / m) m, Nat.div_add_mod]; exact i_nz.isLt⟩ : Fin (8 * m)) = i_nz := by
          apply Fin.ext; dsimp only; rw [Nat.mul_comm (i_nz.val / m) m, Nat.div_add_mod]
        rw [hidx]; exact hi_nz
      have har_B : ∀ s : Fin 8, (ar s).natAbs ≤ B := fun s => hInfB _
      obtain ⟨_, _, hUpper, hPos⟩ := norm8Int_pos_and_upper_bound ar B har_B
      have hNpos : 0 < norm8Int ar := hPos har_nz
      have hNltQ : norm8Int ar < (q : Int) := by
        have h1 : 4096 * ((B : Int) ^ 8) < (q : Int) := by
          have : ((4096 * (B ^ 8) : Nat) : Int) = 4096 * ((B : Int) ^ 8) := by
            rw [Int.natCast_mul, Int.natCast_pow]; rfl
          rw [← this]; exact Int.ofNat_lt.mpr hBnd
        omega
      -- Evaluate `hSlot0` at coordinate `r`:
      have hr0 : rqToSlots q m z16 (intToRq q (8 * m) g) j r = 0 := by
        rw [hSlot0]; rfl
      have hEv0 : sumFq q 8 (fun s => (slotRoot q z16 j ^ s) *
          intToFq q (ar ⟨s % 8, Nat.mod_lt _ (by decide)⟩)) = 0 := hr0
      have ⟨k, hk⟩ := evalPoly8_norm8Chain_mod_q q z16 hCert ar j hEv0
      -- `0 < norm8Int ar = q * k < q` is impossible over `ℤ`!
      have hk_pos : 0 < k := by
        by_cases hkle : k ≤ 0
        · have : (q : Int) * k ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) hkle
          omega
        · omega
      have hqk_ge : (q : Int) ≤ (q : Int) * k := by
        have := Int.mul_le_mul_of_nonneg_left (by omega : (1 : Int) ≤ k) (by omega : (0 : Int) ≤ (q : Int))
        omega
      omega
    have hIso := (eight_slot_crt_ring_iso_and_inv q t z16 hq2 hqOdd hq64 hFerm hCert).2.2.2
      (intToRq q (8 * m) g) hAllSlotsNz
    exact ⟨hAllSlotsNz, hIso.1, hIso.2⟩
  refine ⟨⟨hmQ, hmP, hPrimeQ, hPrimeP, by decide, by decide⟩, ?_, ?_⟩
  · exact hGeneral Spliff.OuterCascade.Q36 3 z16Q36 7 (by decide) (by decide) (by decide)
      hFermQ hSlotQ (by decide)
  · exact hGeneral pLS 5 z16PLS 5 (by decide) (by decide) (by decide)
      hFermP hSlotP (by decide)

/-- Explicit nonzero ternary (`‖g‖_∞ = 1`, degree `31 < 256`) zero divisor over BabyBear
    `pBabyBear = 15 * 2^27 + 1 = 2,013,265,921` at `d = 256` (`05_closure.tex:105`). -/
def babyBearZeroDivisorCoeffs : Array Int :=
  #[1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0,
    -1, 0, 0, 0, 0, -1, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1]

def babyBearZeroDivisorInt (i : Fin 256) : Int :=
  if h : i.val < babyBearZeroDivisorCoeffs.size then babyBearZeroDivisorCoeffs[i.val] else 0

def omega512BabyBear : Nat := 949217896

def babyBearAnnihilatorRq : Rq pBabyBear 256 :=
  fun k => (Fin.ofNat pBabyBear omega512BabyBear) ^ (255 - k.val)

/-- Fast `Nat`-only polynomial evaluation `(∑_{i < n} f_i w^i, w^n) mod p` (`< 0.5 ms` in `decide`). -/
private def evalPolyNatPair (p w : Nat) (f : Nat → Nat) : Nat → Nat × Nat
  | 0 => (0, 1)
  | n + 1 =>
    let r := evalPolyNatPair p w f n
    ((r.1 + r.2 * f n) % p, (r.2 * w) % p)

private theorem evalPolyNatPair_spec (q : Nat) [hq : NeZero q] (hq1 : 1 < q)
    (w : Fin q) (f : Nat → Fin q) :
    ∀ n : Nat,
      (evalPolyNatPair q w.val (fun i => (f i).val) n).1 =
        (sumFq q n (fun i => (w ^ i) * f i)).val ∧
      (evalPolyNatPair q w.val (fun i => (f i).val) n).2 = (w ^ n).val
  | 0 => by
    simp only [evalPolyNatPair, sumFq, Semiring.pow_zero]
    exact ⟨rfl, (Nat.mod_eq_of_lt hq1).symm⟩
  | n + 1 => by
    obtain ⟨ih1, ih2⟩ := evalPolyNatPair_spec q hq1 w f n
    simp only [evalPolyNatPair, sumFq, Semiring.pow_succ]
    refine ⟨?_, ?_⟩
    · change ((evalPolyNatPair q w.val (fun i => (f i).val) n).1 +
              (evalPolyNatPair q w.val (fun i => (f i).val) n).2 * (f n).val) % q =
             ((sumFq q n (fun i => (w ^ i) * f i)).val + (((w ^ n).val * (f n).val) % q)) % q
      rw [ih1, ih2, Nat.add_mod_mod]
    · change ((evalPolyNatPair q w.val (fun i => (f i).val) n).2 * w.val) % q =
             ((w ^ n).val * w.val) % q
      rw [ih2]

/-- **BabyBear Completely-Splitting Zero-Divisor Theorem (`babybear_complete_split_zero_divisor`)**:
Over `pBabyBear = 15 * 2^27 + 1` (`pBabyBear % 512 = 1`) at `d = 256`, `X^{256} + 1` splits completely
into 256 linear factors (`ω^{256} ≡ -1 mod pBabyBear` for `ω = 949,217,896`), and the explicit
`{0, ±1}` polynomial `babyBearZeroDivisorInt` (`‖g‖_∞ = 1`, `g 0 = 1 ≠ 0`) satisfies:
1. `gR ≠ 0` and `H ≠ 0` in `Rq pBabyBear 256`,
2. `mulRq pBabyBear 256 gR H = zeroRq pBabyBear 256` (`gR * H = 0` in `R_{P_B}`),
3. Consequently `gR` has **NO multiplicative inverse** in `Rq pBabyBear 256` (`∀ inv, inv * gR ≠ 1 ∧ gR * inv ≠ 1`)! -/
theorem babybear_complete_split_zero_divisor :
    let g := babyBearZeroDivisorInt
    let gR := intToRq pBabyBear 256 g
    let H := babyBearAnnihilatorRq
    pBabyBear % 512 = 1 ∧
    modPowGen omega512BabyBear 256 pBabyBear = pBabyBear - 1 ∧
    (∀ i : Fin 256, (g i).natAbs ≤ 1) ∧
    g ⟨0, by decide⟩ = 1 ∧
    gR ≠ zeroRq pBabyBear 256 ∧
    H ≠ zeroRq pBabyBear 256 ∧
    mulRq pBabyBear 256 gR H = zeroRq pBabyBear 256 ∧
    (∀ inv : Rq pBabyBear 256,
      mulRq pBabyBear 256 inv gR ≠ oneRq pBabyBear 256 ∧
      mulRq pBabyBear 256 gR inv ≠ oneRq pBabyBear 256) := by
  dsimp only
  have hMod512 : pBabyBear % 512 = 1 := by decide
  have hOmega : modPowGen omega512BabyBear 256 pBabyBear = pBabyBear - 1 := by decide +kernel
  have hNorm1 : ∀ i : Fin 256, (babyBearZeroDivisorInt i).natAbs ≤ 1 := by
    have h32 : ∀ k : Fin 32,
        (babyBearZeroDivisorInt ⟨k.val, Nat.lt_trans k.isLt (by decide)⟩).natAbs ≤ 1 := by
      decide +kernel
    intro ⟨iv, hil⟩
    by_cases hlt : iv < 32
    · exact h32 ⟨iv, hlt⟩
    · have hz : babyBearZeroDivisorInt ⟨iv, hil⟩ = 0 := by
        unfold babyBearZeroDivisorInt
        have hsz : babyBearZeroDivisorCoeffs.size = 32 := rfl
        simp [hsz, hlt]
      rw [hz]; decide
  have hg0 : babyBearZeroDivisorInt ⟨0, by decide⟩ = 1 := rfl
  let gR := intToRq pBabyBear 256 babyBearZeroDivisorInt
  let H := babyBearAnnihilatorRq
  let w : Fin pBabyBear := Fin.ofNat pBabyBear omega512BabyBear
  have hwVal : w.val = omega512BabyBear := by decide
  have hgR_nz : gR ≠ zeroRq pBabyBear 256 := by
    intro h
    have h0 := congrFun h ⟨0, by decide⟩
    revert h0; decide
  have hH_nz : H ≠ zeroRq pBabyBear 256 := by
    intro h
    have h255 := congrFun h ⟨255, by decide⟩
    change w ^ 0 = 0 at h255
    rw [Semiring.pow_zero] at h255
    exact (by decide : (1 : Fin pBabyBear) ≠ 0) h255
  -- Prove `w ^ 256 = -1` directly from `modPowGen_spec` + `hOmega` (zero `Fin` power expansion!):
  have hw256 : w ^ 256 = -(1 : Fin pBabyBear) := by
    apply Fin.ext
    rw [← modPowGen_spec (by decide) w 256 (by decide), hwVal, hOmega]
    decide
  let evW (f : Rq pBabyBear 256) : Fin pBabyBear :=
    sumFq pBabyBear 256 (fun i => (w ^ i) * f ⟨i % 256, Nat.mod_lt _ (by decide)⟩)
  -- Prove `evW gR = 0` via 32-step `evalPolyNatPair` (`< 0.1 ms`!) since `gR_i = 0` for `i ≥ 32`!
  have hEvG0 : evW gR = 0 := by
    have hSplit32 : ∀ (a0 b0 : Nat) (G : Nat → Fin pBabyBear),
        sumFq pBabyBear (a0 + b0) G =
        sumFq pBabyBear a0 G + sumFq pBabyBear b0 (fun x => G (a0 + x)) := by
      intro a0 b0; induction b0 with
      | zero =>
        intro G; simp only [Nat.add_zero, sumFq]; apply Fin.ext
        change (sumFq pBabyBear a0 G).val = ((sumFq pBabyBear a0 G).val + 0) % pBabyBear
        rw [Nat.add_zero, Nat.mod_eq_of_lt (sumFq pBabyBear a0 G).isLt]
      | succ b0 ihb =>
        intro G; rw [show a0 + (b0 + 1) = (a0 + b0) + 1 by omega]
        simp only [sumFq, ihb G]; apply Fin.ext
        change ((((sumFq pBabyBear a0 G).val + (sumFq pBabyBear b0 fun x => G (a0 + x)).val) % pBabyBear) +
                 (G (a0 + b0)).val) % pBabyBear =
               ((sumFq pBabyBear a0 G).val +
                (((sumFq pBabyBear b0 fun x => G (a0 + x)).val + (G (a0 + b0)).val) % pBabyBear)) % pBabyBear
        simp only [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
    dsimp only [evW]
    have h256Split :
        sumFq pBabyBear 256 (fun i => (w ^ i) * gR ⟨i % 256, Nat.mod_lt _ (by decide)⟩) =
        sumFq pBabyBear 32 (fun i => (w ^ i) * gR ⟨i % 256, Nat.mod_lt _ (by decide)⟩) +
        sumFq pBabyBear 224 (fun x => (w ^ (32 + x)) * gR ⟨(32 + x) % 256, Nat.mod_lt _ (by decide)⟩) :=
      hSplit32 32 224 (fun i => (w ^ i) * gR ⟨i % 256, Nat.mod_lt _ (by decide)⟩)
    rw [h256Split]
    have hTail0 : sumFq pBabyBear 224 (fun x =>
        (w ^ (32 + x)) * gR ⟨(32 + x) % 256, Nat.mod_lt _ (by decide)⟩) = 0 := by
      have hgTail : ∀ x < 224, gR ⟨(32 + x) % 256, Nat.mod_lt _ (by decide)⟩ = 0 := by
        intro x hx
        have hmod : (32 + x) % 256 = 32 + x := Nat.mod_eq_of_lt (by omega)
        dsimp only [gR]
        unfold intToRq babyBearZeroDivisorInt
        have hsz : babyBearZeroDivisorCoeffs.size = 32 := rfl
        have hge : ¬ (((⟨(32 + x) % 256, Nat.mod_lt _ (by decide)⟩ : Fin 256).val) < babyBearZeroDivisorCoeffs.size) := by
          dsimp only; rw [hmod, hsz]; omega
        simp only [hge, ↓reduceDIte]
        decide
      have h0sum : ∀ n, sumFq pBabyBear n (fun _ => (0 : Fin pBabyBear)) = 0 := by
        intro n; induction n with
        | zero => rfl
        | succ n ihn => simp only [sumFq, ihn]; apply Fin.ext; simp
      rw [sumFq_congr pBabyBear (fun x hx => by rw [hgTail x hx, Semiring.mul_zero]), h0sum]
    rw [hTail0]
    have hHead0 : sumFq pBabyBear 32 (fun i => (w ^ i) * gR ⟨i % 256, Nat.mod_lt _ (by decide)⟩) = 0 := by
      apply Fin.ext
      rw [← (evalPolyNatPair_spec pBabyBear (by decide) w
             (fun i => gR ⟨i % 256, Nat.mod_lt _ (by decide)⟩) 32).1]
      dsimp only [gR]
      rw [hwVal]
      decide +kernel
    rw [hHead0]; apply Fin.ext; simp
  have hEvOne : evW (oneRq pBabyBear 256) = 1 := by
    apply Fin.ext
    rw [← (evalPolyNatPair_spec pBabyBear (by decide) w
           (fun i => oneRq pBabyBear 256 ⟨i % 256, Nat.mod_lt _ (by decide)⟩) 256).1,
        hwVal]
    decide +kernel
  have hNegMul : ∀ x y : Fin pBabyBear, x * (-y) = -(x * y) := by
    intro x y
    have hAdd0 : ∀ u : Fin pBabyBear, u + 0 = u := fun u => by
      apply Fin.ext; change (u.val + 0) % pBabyBear = u.val; simp [Nat.mod_eq_of_lt u.isLt]
    have hAddC : ∀ u v : Fin pBabyBear, u + v = v + u := fun u v => by
      apply Fin.ext; change (u.val + v.val) % pBabyBear = (v.val + u.val) % pBabyBear; rw [Nat.add_comm]
    have hAddA : ∀ u v z : Fin pBabyBear, (u + v) + z = u + (v + z) := fun u v z => by
      apply Fin.ext
      change (((u.val + v.val) % pBabyBear) + z.val) % pBabyBear =
             (u.val + ((v.val + z.val) % pBabyBear)) % pBabyBear
      simp only [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
    have hAddN : ∀ u : Fin pBabyBear, u + (-u) = 0 := fun u => by
      apply Fin.ext
      by_cases hu : u.val = 0
      · change (u.val + (pBabyBear - u.val) % pBabyBear) % pBabyBear = 0; simp [hu]
      · change (u.val + (pBabyBear - u.val) % pBabyBear) % pBabyBear = 0
        have huLt := u.isLt
        rw [Nat.mod_eq_of_lt (by omega : pBabyBear - u.val < pBabyBear),
            show u.val + (pBabyBear - u.val) = pBabyBear by omega, Nat.mod_self]
    have hs1 : x * y + x * (-y) = 0 := by rw [← Semiring.left_distrib, hAddN, Semiring.mul_zero]
    calc x * (-y) = (-(x * y) + x * y) + x * (-y) := by rw [hAddC (-(x * y)), hAddN, hAddC 0, hAdd0]
      _ = -(x * y) + (x * y + x * (-y)) := hAddA _ _ _
      _ = -(x * y) := by rw [hs1, hAdd0]
  have hNeg1Mul : ∀ x : Fin pBabyBear, (-(1 : Fin pBabyBear)) * x = -x :=
    fun x => by rw [fin_mul_comm, hNegMul, Semiring.mul_one]
  have hNegNeg : ∀ x : Fin pBabyBear, -(-x) = x := fun x => by
    apply Fin.ext
    by_cases hx : x.val = 0
    · change (pBabyBear - (pBabyBear - x.val) % pBabyBear) % pBabyBear = x.val; simp [hx]
    · change (pBabyBear - (pBabyBear - x.val) % pBabyBear) % pBabyBear = x.val
      have hxLt := x.isLt
      rw [Nat.mod_eq_of_lt (by omega : pBabyBear - x.val < pBabyBear),
          show pBabyBear - (pBabyBear - x.val) = x.val by omega, Nat.mod_eq_of_lt x.isLt]
  -- Algebraic proof that `(mulRq gR H) k = w^{255 - k} * evW gR = 0` for every `k : Fin 256` (ZERO `decide`!):
  have hProd0 : mulRq pBabyBear 256 gR H = zeroRq pBabyBear 256 := by
    funext k
    unfold mulRq zeroRq
    have hTermEq : ∀ i < 256,
        (let j := if i ≤ k.val then k.val - i else k.val + 256 - i
         let term := gR ⟨i % 256, Nat.mod_lt _ (by decide)⟩ * H ⟨j % 256, Nat.mod_lt _ (by decide)⟩
         if i ≤ k.val then term else -term) =
        (w ^ (255 - k.val)) * ((w ^ i) * gR ⟨i % 256, Nat.mod_lt _ (by decide)⟩) := by
      intro i hi
      dsimp only [H, babyBearAnnihilatorRq]
      by_cases hle : i ≤ k.val
      · have hjMod : (k.val - i) % 256 = k.val - i := Nat.mod_eq_of_lt (by have := k.isLt; omega)
        simp only [hle, ↓reduceIte, hjMod]
        change gR _ * (w ^ (255 - (k.val - i))) = (w ^ (255 - k.val)) * ((w ^ i) * gR _)
        have hexp : 255 - (k.val - i) = (255 - k.val) + i := by have := k.isLt; omega
        rw [hexp, Semiring.pow_add, fin_mul_comm (gR _), Semiring.mul_assoc]
      · have hjMod : (k.val + 256 - i) % 256 = k.val + 256 - i :=
          Nat.mod_eq_of_lt (by have := k.isLt; omega)
        simp only [hle, ↓reduceIte, hjMod]
        change -(gR _ * (w ^ (255 - (k.val + 256 - i)))) = (w ^ (255 - k.val)) * ((w ^ i) * gR _)
        have hexp : (255 - k.val) + i = 256 + (255 - (k.val + 256 - i)) := by
          have := k.isLt; omega
        have hpow : (w ^ (255 - k.val)) * (w ^ i) = -(w ^ (255 - (k.val + 256 - i))) := by
          rw [← Semiring.pow_add, hexp, Semiring.pow_add, hw256, hNeg1Mul]
        rw [← Semiring.mul_assoc (w ^ (255 - k.val)) (w ^ i), hpow,
            fin_mul_comm (gR _), ← hNeg1Mul (w ^ _), Semiring.mul_assoc, hNeg1Mul]
    rw [sumFq_congr pBabyBear hTermEq, sumFq_mul_left]
    change (w ^ (255 - k.val)) * evW gR = 0
    rw [hEvG0, Semiring.mul_zero]
  -- Cyclic shift invariance of `sumFq pBabyBear 256` proved by splitting `[0, 256)` at `256 - i`!
  have hAddLen256 : ∀ (a0 b0 : Nat) (G : Nat → Fin pBabyBear),
      sumFq pBabyBear (a0 + b0) G =
      sumFq pBabyBear a0 G + sumFq pBabyBear b0 (fun x => G (a0 + x)) := by
    intro a0 b0; induction b0 with
    | zero =>
      intro G; simp only [Nat.add_zero, sumFq]
      apply Fin.ext; change (sumFq pBabyBear a0 G).val = ((sumFq pBabyBear a0 G).val + 0) % pBabyBear
      rw [Nat.add_zero, Nat.mod_eq_of_lt (sumFq pBabyBear a0 G).isLt]
    | succ b0 ihb =>
      intro G; rw [show a0 + (b0 + 1) = (a0 + b0) + 1 by omega]
      simp only [sumFq, ihb G]; apply Fin.ext
      change ((((sumFq pBabyBear a0 G).val + (sumFq pBabyBear b0 fun x => G (a0 + x)).val) % pBabyBear) +
               (G (a0 + b0)).val) % pBabyBear =
             ((sumFq pBabyBear a0 G).val +
              (((sumFq pBabyBear b0 fun x => G (a0 + x)).val + (G (a0 + b0)).val) % pBabyBear)) % pBabyBear
      simp only [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
  have hCyc256 : ∀ (i : Nat) (G : Nat → Fin pBabyBear),
      i < 256 → sumFq pBabyBear 256 G = sumFq pBabyBear 256 (fun j => G ((j + i) % 256)) := by
    intro i G hi
    have h1 : sumFq pBabyBear 256 G =
        sumFq pBabyBear i G + sumFq pBabyBear (256 - i) (fun x => G (i + x)) := by
      have he : 256 = i + (256 - i) := by omega
      conv => lhs; arg 2; rw [he]
      exact hAddLen256 i (256 - i) G
    have h2 : sumFq pBabyBear 256 (fun j => G ((j + i) % 256)) =
        sumFq pBabyBear (256 - i) (fun j => G ((j + i) % 256)) +
        sumFq pBabyBear i (fun x => G (((256 - i + x) + i) % 256)) := by
      have he : 256 = (256 - i) + i := by omega
      conv => lhs; arg 2; rw [he]
      exact hAddLen256 (256 - i) i (fun j => G ((j + i) % 256))
    have hc1 : sumFq pBabyBear (256 - i) (fun j => G ((j + i) % 256)) =
        sumFq pBabyBear (256 - i) (fun x => G (i + x)) := by
      apply sumFq_congr; intro j hj
      rw [Nat.mod_eq_of_lt (by omega), Nat.add_comm]
    have hc2 : sumFq pBabyBear i (fun x => G (((256 - i + x) + i) % 256)) =
        sumFq pBabyBear i G := by
      apply sumFq_congr; intro x hx
      have he : (256 - i + x) + i = x + 256 := by omega
      rw [he, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    rw [h1, h2, hc1, hc2]
    apply Fin.ext; change (_ + _) % pBabyBear = (_ + _) % pBabyBear; rw [Nat.add_comm]
  have hEvMul : ∀ a b : Rq pBabyBear 256, evW (mulRq pBabyBear 256 a b) = evW a * evW b := by
    intro a b
    dsimp only [evW]
    unfold mulRq
    calc sumFq pBabyBear 256 (fun k =>
          (w ^ k) * sumFq pBabyBear 256 (fun i =>
            let hk := (⟨k % 256, Nat.mod_lt _ (by decide)⟩ : Fin 256).val
            let j := if i ≤ hk then hk - i else hk + 256 - i
            let term := a ⟨i % 256, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 256, Nat.mod_lt _ (by decide)⟩
            if i ≤ hk then term else -term))
        = sumFq pBabyBear 256 (fun k => sumFq pBabyBear 256 (fun i =>
            (w ^ k) * (let j := if i ≤ k then k - i else k + 256 - i
                       let term := a ⟨i % 256, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 256, Nat.mod_lt _ (by decide)⟩
                       if i ≤ k then term else -term))) := by
          apply sumFq_congr; intro k hk
          rw [← sumFq_mul_left]
          apply sumFq_congr; intro i _
          have hkMod : k % 256 = k := Nat.mod_eq_of_lt hk
          dsimp only; simp only [hkMod]
      _ = sumFq pBabyBear 256 (fun i => sumFq pBabyBear 256 (fun k =>
            (w ^ k) * (let j := if i ≤ k then k - i else k + 256 - i
                       let term := a ⟨i % 256, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 256, Nat.mod_lt _ (by decide)⟩
                       if i ≤ k then term else -term))) := sumFq_swap pBabyBear 256 256 _
      _ = sumFq pBabyBear 256 (fun i => sumFq pBabyBear 256 (fun j =>
            ((w ^ i) * a ⟨i % 256, Nat.mod_lt _ (by decide)⟩) *
            ((w ^ j) * b ⟨j % 256, Nat.mod_lt _ (by decide)⟩))) := by
          apply sumFq_congr; intro i hi
          rw [hCyc256 i _ hi]
          apply sumFq_congr; intro j hj
          by_cases hw : j + i < 256
          · have hkEq : (j + i) % 256 = j + i := Nat.mod_eq_of_lt hw
            have hle : i ≤ (j + i) % 256 := by rw [hkEq]; omega
            have hjEq : (j + i) % 256 - i = j := by rw [hkEq]; omega
            simp only [hle, ↓reduceIte, hjEq]
            rw [congrArg (w ^ ·) (hkEq.trans (Nat.add_comm j i)), Semiring.pow_add,
                Semiring.mul_assoc (w ^ i) (w ^ j) _,
                ← Semiring.mul_assoc (w ^ j) (a _) (b _),
                fin_mul_comm (w ^ j) (a _),
                Semiring.mul_assoc (a _) (w ^ j) (b _),
                ← Semiring.mul_assoc (w ^ i) (a _) _]
          · have hkEq : (j + i) % 256 = j + i - 256 := by omega
            have hgt : ¬ (i ≤ (j + i) % 256) := by rw [hkEq]; omega
            have hjEq : (j + i) % 256 + 256 - i = j := by rw [hkEq]; omega
            simp only [hgt, ↓reduceIte, hjEq, hNegMul]
            rw [congrArg (w ^ ·) hkEq]
            have hp : w ^ (i + j) = -(w ^ (j + i - 256)) := by
              rw [show i + j = 256 + (j + i - 256) by omega, Semiring.pow_add, hw256, hNeg1Mul]
            calc -(w ^ (j + i - 256) * (a ⟨i % 256, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 256, Nat.mod_lt _ (by decide)⟩))
                = (-(-(w ^ (i + j)))) * (a ⟨i % 256, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 256, Nat.mod_lt _ (by decide)⟩) := by
                  rw [hp, hNegNeg, ← hNeg1Mul, ← Semiring.mul_assoc, hNeg1Mul]
              _ = (w ^ i * a ⟨i % 256, Nat.mod_lt _ (by decide)⟩) *
                  (w ^ j * b ⟨j % 256, Nat.mod_lt _ (by decide)⟩) := by
                  rw [hNegNeg, Semiring.pow_add,
                      Semiring.mul_assoc (w ^ i) (w ^ j) _,
                      ← Semiring.mul_assoc (w ^ j) (a _) (b _),
                      fin_mul_comm (w ^ j) (a _),
                      Semiring.mul_assoc (a _) (w ^ j) (b _),
                      ← Semiring.mul_assoc (w ^ i) (a _) _]
      _ = _ := by
          rw [← sumFq_mul_right]
          apply sumFq_congr; intro i _
          rw [← sumFq_mul_left]
  refine ⟨hMod512, hOmega, hNorm1, hg0, hgR_nz, hH_nz, hProd0, ?_⟩
  intro inv
  constructor
  · intro hL
    have he := congrArg evW hL
    rw [hEvMul, hEvG0, Semiring.mul_zero, hEvOne] at he
    exact (by decide : (0 : Fin pBabyBear) ≠ 1) he
  · intro hR
    have he := congrArg evW hR
    rw [hEvMul, hEvG0, Semiring.zero_mul, hEvOne] at he
    exact (by decide : (0 : Fin pBabyBear) ≠ 1) he

end Spliff.PaperProofs
