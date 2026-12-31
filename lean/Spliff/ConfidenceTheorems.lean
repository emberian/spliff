import Spliff.DesignLaws
import Spliff.InteractiveRewinding

/-!
# Finite probability, transcript framing and v0.3.0 parameter checks

1. The moment and lower-tail results use fixed vectors and independent
   draws. The historical consistency estimate assumes norm domination.
2. Whiteout is modeled by rational kernels on duplicate-free finite lists.
   Mass identities scale the target mass on the same list. The sampler
   error and tail bounds are inputs to the transfer theorem.
3. Frame encodings are injective before hashing. The proof covers supplied
   digest bytes and makes no claim about hash outputs or full receipts.
4. Ordinary tags 1–4 use ranks 22, 24, 26, 26 and secret-ring counts
   24, 26, 78, 78. Direct-only CoSpliff uses rank 26 and 109 free rings.
5. Tensor counts use independent Bin1 factors with explicit congruence,
   fractional-coordinate and no-wrap premises.
6. Stage-one radii use rank 6 for B4 and 12 for PM60 PCS. The folded
   projection has 768 live rows. The 1024-row budget is an alternative.
-/

namespace Spliff.ConfidenceTheorems

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open PositiveConeGram.Extraction
open Spliff.PaperProofs
open Spliff.SingleRingZeroBridge
open Spliff.UnifiedProtocol
open Spliff.DesignLaws
open Spliff.InteractiveRewinding
open Lean.Grind

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

/-! ## Shared Rational Helpers (Pure Kernel, Zero Mathlib) -/

private theorem rat_lt_of_le_of_lt {a b c : Rat} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  grind only

private theorem rat_lt_of_lt_of_le {a b c : Rat} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  grind only

private theorem rat_lt_trans {a b c : Rat} (h1 : a < b) (h2 : b < c) : a < c := by
  grind only

def ratPow (x : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => x * ratPow x n

private theorem ratPow_zero (x : Rat) : ratPow x 0 = 1 := rfl
private theorem ratPow_succ (x : Rat) (n : Nat) : ratPow x (n + 1) = x * ratPow x n := rfl

private theorem ratPow_add (x : Rat) (a b : Nat) :
    ratPow x (a + b) = ratPow x a * ratPow x b := by
  induction a with
  | zero => simp [ratPow, Rat.one_mul]
  | succ a ih =>
    rw [Nat.succ_add, ratPow_succ, ratPow_succ, ih, Rat.mul_assoc]

private theorem ratPow_mul (x : Rat) (a b : Nat) :
    ratPow x (a * b) = ratPow (ratPow x a) b := by
  induction b with
  | zero => simp [ratPow]
  | succ b ih =>
    rw [Nat.mul_succ, ratPow_add, ih, ratPow_succ, Rat.mul_comm]

private theorem ratPow_nonneg {x : Rat} (hx : 0 ≤ x) (n : Nat) : 0 ≤ ratPow x n := by
  induction n with
  | zero => simp only [ratPow]; grind only
  | succ n ih => exact Rat.mul_nonneg hx ih

private theorem ratPow_pos {x : Rat} (hx : 0 < x) (n : Nat) : 0 < ratPow x n := by
  induction n with
  | zero => simp only [ratPow]; grind only
  | succ n ih => exact Rat.mul_pos hx ih

private theorem ratPow_le_one {x : Rat} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) (n : Nat) :
    ratPow x n ≤ 1 := by
  induction n with
  | zero => exact Rat.le_refl
  | succ n ih =>
    rw [ratPow_succ]
    have h1 := Rat.mul_le_mul_of_nonneg_left ih hx0
    rw [Rat.mul_one] at h1
    exact Rat.le_trans h1 hx1

private theorem ratPow_mono_base {x y : Rat} (hx : 0 ≤ x) (hxy : x ≤ y) (n : Nat) :
    ratPow x n ≤ ratPow y n := by
  induction n with
  | zero => exact Rat.le_refl
  | succ n ih =>
    rw [ratPow_succ, ratPow_succ]
    have hy : 0 ≤ y := Rat.le_trans hx hxy
    exact Rat.le_trans
      (Rat.mul_le_mul_of_nonneg_left ih hx)
      (Rat.mul_le_mul_of_nonneg_right hxy (ratPow_nonneg hy n))

private theorem ratPow_strict_mono_base {x y : Rat} (hx : 0 ≤ x) (hxy : x < y)
    {n : Nat} (hn : 1 ≤ n) : ratPow x n < ratPow y n := by
  cases n with
  | zero => omega
  | succ n =>
    induction n with
    | zero =>
      simp only [ratPow, Rat.mul_one]
      exact hxy
    | succ n ih =>
      have hy : 0 < y := rat_lt_of_le_of_lt hx hxy
      have hprev : ratPow x (n + 1) < ratPow y (n + 1) := ih (by omega)
      rw [ratPow_succ, ratPow_succ]
      have h1 : x * ratPow x (n + 1) ≤ x * ratPow y (n + 1) :=
        Rat.mul_le_mul_of_nonneg_left (Rat.le_of_lt hprev) hx
      have h2 : x * ratPow y (n + 1) < y * ratPow y (n + 1) := by
        have hpos := ratPow_pos hy (n + 1)
        have hdiff : 0 < (y - x) * ratPow y (n + 1) := Rat.mul_pos (by grind only) hpos
        grind only
      exact rat_lt_of_le_of_lt h1 h2

private theorem ratPow_antitone_exp {x : Rat} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) {a b : Nat}
    (hab : a ≤ b) : ratPow x b ≤ ratPow x a := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le hab
  rw [ratPow_add]
  have h1 := Rat.mul_le_mul_of_nonneg_left (ratPow_le_one hx0 hx1 k) (ratPow_nonneg hx0 a)
  simpa [Rat.mul_one] using h1

private theorem ratPow_bernoulli {u : Rat} (hu : 0 ≤ u) (n : Nat) :
    1 + (n : Rat) * u ≤ ratPow (1 + u) n := by
  induction n with
  | zero =>
    simp only [ratPow_zero, Rat.natCast_ofNat, Rat.zero_mul, Rat.add_zero]
    exact Rat.le_refl
  | succ n ih =>
    rw [ratPow_succ, Rat.natCast_add, Rat.natCast_ofNat]
    have hpos : 0 ≤ 1 + u := by grind only
    have hstep := Rat.mul_le_mul_of_nonneg_left ih hpos
    have hsq : 0 ≤ (n : Rat) * (u * u) :=
      Rat.mul_nonneg Rat.natCast_nonneg (Rat.mul_nonneg hu hu)
    grind only

private theorem ratPow_inv_cancel {x : Rat} (hx : x ≠ 0) (n : Nat) :
    ratPow x n * ratPow (x⁻¹) n = 1 := by
  induction n with
  | zero => simp only [ratPow]; grind only
  | succ n ih =>
    rw [ratPow_succ, ratPow_succ]
    calc
      (x * ratPow x n) * (x⁻¹ * ratPow x⁻¹ n)
        = (x * x⁻¹) * (ratPow x n * ratPow x⁻¹ n) := by grind only
      _ = 1 * 1 := by rw [Rat.mul_inv_cancel _ hx, ih]
      _ = 1 := Rat.one_mul 1

private theorem ratPow_div_distrib {x y : Rat} (n : Nat) :
    ratPow (x / y) n = ratPow x n / ratPow y n := by
  induction n with
  | zero => simp only [ratPow]; grind only
  | succ n ih =>
    rw [ratPow_succ, ratPow_succ, ratPow_succ, ih, Rat.div_def, Rat.div_def, Rat.div_def]
    have hinv : (y * ratPow y n)⁻¹ = y⁻¹ * (ratPow y n)⁻¹ := by grind only
    rw [hinv]
    grind only

private theorem ratPow_natCast (a n : Nat) :
    ratPow (a : Rat) n = ((a ^ n : Nat) : Rat) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [ratPow_succ, ih, Nat.pow_succ, Rat.natCast_mul, Rat.mul_comm]

private theorem rat_sq_nonneg (x : Rat) : 0 ≤ x * x := by
  rcases Rat.nonneg_total x with h | h
  · exact Rat.mul_nonneg h h
  · simpa only [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg] using Rat.mul_nonneg h h

private theorem rat_abs_nonneg (x : Rat) : 0 ≤ x.abs := by
  rcases (Rat.le_total : 0 ≤ x ∨ x ≤ 0) with h | h
  · rw [Rat.abs_of_nonneg h]; exact h
  · rw [Rat.abs_of_nonpos h]; grind only

private theorem rat_abs_add_le (x y : Rat) : (x + y).abs ≤ x.abs + y.abs := by
  rcases (Rat.le_total : 0 ≤ x ∨ x ≤ 0) with hx | hx <;>
  rcases (Rat.le_total : 0 ≤ y ∨ y ≤ 0) with hy | hy <;>
  rcases (Rat.le_total : 0 ≤ x + y ∨ x + y ≤ 0) with hxy | hxy
  all_goals
    try rw [Rat.abs_of_nonneg hx]
    try rw [Rat.abs_of_nonpos hx]
    try rw [Rat.abs_of_nonneg hy]
    try rw [Rat.abs_of_nonpos hy]
    try rw [Rat.abs_of_nonneg hxy]
    try rw [Rat.abs_of_nonpos hxy]
    grind only

private theorem rat_abs_mul (x y : Rat) : (x * y).abs = x.abs * y.abs := by
  rcases (Rat.le_total : 0 ≤ x ∨ x ≤ 0) with hx | hx <;>
  rcases (Rat.le_total : 0 ≤ y ∨ y ≤ 0) with hy | hy
  · have hxy := Rat.mul_nonneg hx hy
    rw [Rat.abs_of_nonneg hxy, Rat.abs_of_nonneg hx, Rat.abs_of_nonneg hy]
  · have hxy : x * y ≤ 0 := by
      have := Rat.mul_nonneg hx (show 0 ≤ -y by grind only)
      grind only
    rw [Rat.abs_of_nonpos hxy, Rat.abs_of_nonneg hx, Rat.abs_of_nonpos hy]
    grind only
  · have hxy : x * y ≤ 0 := by
      have := Rat.mul_nonneg (show 0 ≤ -x by grind only) hy
      grind only
    rw [Rat.abs_of_nonpos hxy, Rat.abs_of_nonpos hx, Rat.abs_of_nonneg hy]
    grind only
  · have hxy : 0 ≤ x * y := by
      have := Rat.mul_nonneg (show 0 ≤ -x by grind only) (show 0 ≤ -y by grind only)
      grind only
    rw [Rat.abs_of_nonneg hxy, Rat.abs_of_nonpos hx, Rat.abs_of_nonpos hy]
    grind only

private theorem rat_abs_sub_le (a b c : Rat) : (a - c).abs ≤ (a - b).abs + (b - c).abs := by
  have h : a - c = (a - b) + (b - c) := by grind only
  rw [h]
  exact rat_abs_add_le _ _

private theorem int_cast_rat_add (a b : Int) : ((a + b : Int) : Rat) = (a : Rat) + (b : Rat) := by
  grind only

private theorem int_cast_rat_mul (a b : Int) : ((a * b : Int) : Rat) = (a : Rat) * (b : Rat) := by
  grind only

private theorem natAbs_sq_int (x : Int) : (((x.natAbs * x.natAbs : Nat) : Int)) = x * x := by
  rw [Int.natCast_mul]
  cases x with
  | ofNat n => rfl
  | negSucc n =>
    simp only [Int.natAbs]
    have h : Int.negSucc n = -((n + 1 : Nat) : Int) := rfl
    rw [h]
    grind only

private theorem int_natAbs_sq_cast_rat (x : Int) :
    (((x.natAbs * x.natAbs : Nat) : Rat)) = (x : Rat) * (x : Rat) := by
  have hi : (((x.natAbs * x.natAbs : Nat) : Int)) = x * x := natAbs_sq_int x
  have hr : ((((x.natAbs * x.natAbs : Nat) : Int) : Rat)) = ((x * x : Int) : Rat) :=
    congrArg Int.cast hi
  rw [int_cast_rat_mul] at hr
  exact hr

/-! ## Section 1: CLT-Free Discrete `Bin1` & Rademacher Anti-Concentration + conditional `B4` radii -/

/-- Abstract linear, positive, normalized expectation functional over `Rat`. -/
structure LinExpect (Ω : Type) where
  E : (Ω → Rat) → Rat
  const_one : E (fun _ => 1) = 1
  add : ∀ f g, E (fun ω => f ω + g ω) = E f + E g
  smul : ∀ c f, E (fun ω => c * f ω) = c * E f
  mono : ∀ {f g}, (∀ ω, f ω ≤ g ω) → E f ≤ E g

namespace LinExpect

variable {Ω : Type} (μ : LinExpect Ω)

theorem const (c : Rat) : μ.E (fun _ => c) = c := by
  have h : (fun _ : Ω => c) = (fun _ => c * 1) := funext fun _ => (Rat.mul_one c).symm
  rw [h, μ.smul, μ.const_one, Rat.mul_one]

theorem nonneg {f : Ω → Rat} (hf : ∀ ω, 0 ≤ f ω) : 0 ≤ μ.E f := by
  rw [← μ.const 0]
  exact μ.mono hf

theorem sub (f g : Ω → Rat) : μ.E (fun ω => f ω - g ω) = μ.E f - μ.E g := by
  have h : (fun ω => f ω - g ω) = (fun ω => f ω + (-1) * g ω) := funext fun _ => by grind only
  rw [h, μ.add, μ.smul]
  grind only

/-- Cauchy–Schwarz over any `LinExpect` in pure `Rat` arithmetic (zero square roots). -/
theorem cauchy_schwarz (f g : Ω → Rat) :
    μ.E (fun ω => f ω * g ω) * μ.E (fun ω => f ω * g ω) ≤
      μ.E (fun ω => f ω * f ω) * μ.E (fun ω => g ω * g ω) := by
  have hquad (t : Rat) :
      0 ≤ μ.E (fun ω => f ω * f ω) - 2 * t * μ.E (fun ω => f ω * g ω) +
          t * t * μ.E (fun ω => g ω * g ω) := by
    have hnn : 0 ≤ μ.E (fun ω => (f ω - t * g ω) * (f ω - t * g ω)) :=
      μ.nonneg fun ω => rat_sq_nonneg _
    have hexp : (fun ω => (f ω - t * g ω) * (f ω - t * g ω)) =
        (fun ω => (f ω * f ω + (-2 * t) * (f ω * g ω)) + (t * t) * (g ω * g ω)) :=
      funext fun _ => by grind only
    rw [hexp, μ.add, μ.add, μ.smul, μ.smul] at hnn
    grind only
  have hgg : 0 ≤ μ.E (fun ω => g ω * g ω) := μ.nonneg fun ω => rat_sq_nonneg _
  by_cases hg0 : μ.E (fun ω => g ω * g ω) = 0
  · have hfg0 : μ.E (fun ω => f ω * g ω) = 0 := by
      apply Classical.byContradiction
      intro hne
      let t := (μ.E (fun ω => f ω * f ω) + 1) / (2 * μ.E (fun ω => f ω * g ω))
      have hq := hquad t
      rw [hg0, Rat.mul_zero, Rat.add_zero] at hq
      have h2ne : 2 * μ.E (fun ω => f ω * g ω) ≠ 0 := by grind only
      have hmul : 2 * t * μ.E (fun ω => f ω * g ω) = μ.E (fun ω => f ω * f ω) + 1 := by
        unfold t
        have : 2 * ((μ.E (fun ω => f ω * f ω) + 1) / (2 * μ.E (fun ω => f ω * g ω))) *
            μ.E (fun ω => f ω * g ω) =
            ((μ.E (fun ω => f ω * f ω) + 1) / (2 * μ.E (fun ω => f ω * g ω))) *
            (2 * μ.E (fun ω => f ω * g ω)) := by grind only
        rw [this, Rat.div_mul_cancel h2ne]
      grind only
    rw [hfg0, hg0, Rat.mul_zero, Rat.mul_zero]
    exact Rat.le_refl
  · have hgPos : 0 < μ.E (fun ω => g ω * g ω) := by grind only
    let t := μ.E (fun ω => f ω * g ω) / μ.E (fun ω => g ω * g ω)
    have hq := hquad t
    have hmul := Rat.mul_le_mul_of_nonneg_right hq (Rat.le_of_lt hgPos)
    rw [Rat.zero_mul] at hmul
    have ht1 : t * μ.E (fun ω => g ω * g ω) = μ.E (fun ω => f ω * g ω) :=
      Rat.div_mul_cancel hg0
    have hsimp :
        (μ.E (fun ω => f ω * f ω) - 2 * t * μ.E (fun ω => f ω * g ω) +
          t * t * μ.E (fun ω => g ω * g ω)) * μ.E (fun ω => g ω * g ω) =
        μ.E (fun ω => f ω * f ω) * μ.E (fun ω => g ω * g ω) -
          μ.E (fun ω => f ω * g ω) * μ.E (fun ω => f ω * g ω) := by
      have h1 : (2 * t * μ.E (fun ω => f ω * g ω)) * μ.E (fun ω => g ω * g ω) =
          2 * (t * μ.E (fun ω => g ω * g ω)) * μ.E (fun ω => f ω * g ω) := by grind only
      have h2 : (t * t * μ.E (fun ω => g ω * g ω)) * μ.E (fun ω => g ω * g ω) =
          (t * μ.E (fun ω => g ω * g ω)) * (t * μ.E (fun ω => g ω * g ω)) := by grind only
      rw [Rat.add_mul]
      have hsub : (μ.E (fun ω => f ω * f ω) - 2 * t * μ.E (fun ω => f ω * g ω)) *
            μ.E (fun ω => g ω * g ω) =
          μ.E (fun ω => f ω * f ω) * μ.E (fun ω => g ω * g ω) -
            (2 * t * μ.E (fun ω => f ω * g ω)) * μ.E (fun ω => g ω * g ω) := by grind only
      rw [hsub, h1, h2, ht1]
      grind only
    rw [hsimp] at hmul
    grind only

end LinExpect

/-- **Universal Paley–Zygmund Inequality (`paley_zygmund_expect`)**:
For any linear normalized positive expectation `μ`, any nonnegative random variable `Z`,
and any rational `θ ∈ [0, 1]`,
`((1 - θ) * μ.E Z)^2 ≤ μ.E (Z^2) * μ.E (1_{Z ≥ θ * μ.E Z})`. -/
theorem paley_zygmund_expect {Ω : Type} (μ : LinExpect Ω) (Z : Ω → Rat)
    (hZ : ∀ ω, 0 ≤ Z ω) (θ : Rat) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) :
    let m := μ.E Z
    let ind : Ω → Rat := fun ω => if θ * m ≤ Z ω then 1 else 0
    ((1 - θ) * m) * ((1 - θ) * m) ≤ μ.E (fun ω => Z ω * Z ω) * μ.E ind := by
  intro m ind
  have hm : 0 ≤ m := μ.nonneg hZ
  have hpt : ∀ ω, Z ω ≤ θ * m + Z ω * ind ω := by
    intro ω
    dsimp only [ind]
    split
    · rw [Rat.mul_one]
      have : 0 ≤ θ * m := Rat.mul_nonneg hθ0 hm
      grind only
    · rw [Rat.mul_zero, Rat.add_zero]
      grind only
  have hE := μ.mono hpt
  rw [μ.add, μ.const] at hE
  have hlow : (1 - θ) * m ≤ μ.E (fun ω => Z ω * ind ω) := by grind only
  have hlow0 : 0 ≤ (1 - θ) * m := Rat.mul_nonneg (by grind only) hm
  have hsq : ((1 - θ) * m) * ((1 - θ) * m) ≤
      μ.E (fun ω => Z ω * ind ω) * μ.E (fun ω => Z ω * ind ω) :=
    Rat.le_trans
      (Rat.mul_le_mul_of_nonneg_left hlow hlow0)
      (Rat.mul_le_mul_of_nonneg_right hlow (Rat.le_trans hlow0 hlow))
  have hcs := μ.cauchy_schwarz Z ind
  have hindSq : (fun ω => ind ω * ind ω) = ind := by
    funext ω; dsimp only [ind]; split <;> grind only
  rw [hindSq] at hcs
  exact Rat.le_trans hsq hcs

/-! ### Exact Recursive Expectations on `{±1}^M` (Rademacher) and `Bin1^M` -/

/-- Sign value `Bool → {-1, +1}`. -/
def radSign (b : Bool) : Int := if b then 1 else -1

/-- `Bin1` coordinate law on `Fin 4` (`-1` with `1/4`, `0` with `1/2`, `+1` with `1/4`). -/
def bin1Val : Fin 4 → Int
  | ⟨0, _⟩ => -1
  | ⟨1, _⟩ => 0
  | ⟨2, _⟩ => 0
  | ⟨3, _⟩ => 1

/-- Recursive inner product `∑_{i < M} w_i * v_i` aligned with `Fin.cases`. -/
def dotFin : {M : Nat} → (Fin M → Int) → (Fin M → Int) → Int
  | 0, _, _ => 0
  | _ + 1, w, v => w 0 * v 0 + dotFin (fun i => w i.succ) (fun i => v i.succ)

/-- Squared `ℓ_2` norm `∑_{i < M} w_i^2` as `Nat`. -/
def norm2Sq : {M : Nat} → (Fin M → Int) → Nat
  | 0, _ => 0
  | _ + 1, w => (w 0).natAbs * (w 0).natAbs + norm2Sq (fun i => w i.succ)

/-- Fourth-power sum `∑_{i < M} w_i^4` as `Nat`. -/
def norm4Pow : {M : Nat} → (Fin M → Int) → Nat
  | 0, _ => 0
  | _ + 1, w =>
    let a := (w 0).natAbs * (w 0).natAbs
    a * a + norm4Pow (fun i => w i.succ)

/-- Sum of squared inner products `‖J w‖₂² = ∑_{r < R} ⟨J_r, w⟩²` over `Nat`. -/
def projNorm2Sq {M : Nat} (w : Fin M → Int) : {R : Nat} → (Fin R → Fin M → Int) → Nat
  | 0, _ => 0
  | _ + 1, J =>
    let d := (dotFin w (J 0)).natAbs
    d * d + projNorm2Sq w (fun r => J r.succ)

private theorem norm2Sq_pos_of_nonzero {M : Nat} (w : Fin M → Int) (hnz : ∃ i, w i ≠ 0) :
    0 < norm2Sq w := by
  induction M with
  | zero => obtain ⟨i, _⟩ := hnz; exact Fin.elim0 i
  | succ M ih =>
    obtain ⟨i, hi⟩ := hnz
    rw [norm2Sq]
    cases i using Fin.cases with
    | zero =>
      have hpos : 0 < (w 0).natAbs := Int.natAbs_pos.mpr hi
      have hsq : 0 < (w 0).natAbs * (w 0).natAbs := Nat.mul_pos hpos hpos
      omega
    | succ j =>
      have hrest := ih (fun k => w k.succ) ⟨j, hi⟩
      omega

/-- Uniform expectation on `{±1}^M` (zero list enumeration; works for all `M : Nat`). -/
def radExpectFn : (M : Nat) → ((Fin M → Bool) → Rat) → Rat
  | 0, f => f Fin.elim0
  | M + 1, f => (1 / 2 : Rat) *
      (radExpectFn M (fun s => f (Fin.cases true s)) +
       radExpectFn M (fun s => f (Fin.cases false s)))

def radExpect (M : Nat) : LinExpect (Fin M → Bool) where
  E := radExpectFn M
  const_one := by
    induction M with
    | zero => rfl
    | succ M ih => simp only [radExpectFn, ih]; grind only
  add := by
    intro f g
    induction M with
    | zero => rfl
    | succ M ih =>
      simp only [radExpectFn]
      rw [ih (fun s => f (Fin.cases true s)) (fun s => g (Fin.cases true s)),
          ih (fun s => f (Fin.cases false s)) (fun s => g (Fin.cases false s))]
      grind only
  smul := by
    intro c f
    induction M with
    | zero => rfl
    | succ M ih =>
      simp only [radExpectFn]
      rw [ih (fun s => f (Fin.cases true s)), ih (fun s => f (Fin.cases false s))]
      grind only
  mono := by
    intro f g hfg
    induction M with
    | zero => exact hfg Fin.elim0
    | succ M ih =>
      simp only [radExpectFn]
      have h1 := ih (fun s => hfg (Fin.cases true s))
      have h2 := ih (fun s => hfg (Fin.cases false s))
      exact Rat.mul_le_mul_of_nonneg_left (by grind only) (by grind only)

/-- Exact `Bin1^M` expectation (`-1` w.p. `1/4`, `0` w.p. `1/2`, `+1` w.p. `1/4`). -/
def bin1ExpectFn : (M : Nat) → ((Fin M → Fin 4) → Rat) → Rat
  | 0, f => f Fin.elim0
  | M + 1, f => (1 / 4 : Rat) *
      ((bin1ExpectFn M (fun s => f (Fin.cases ⟨0, by decide⟩ s)) +
        bin1ExpectFn M (fun s => f (Fin.cases ⟨1, by decide⟩ s))) +
       (bin1ExpectFn M (fun s => f (Fin.cases ⟨2, by decide⟩ s)) +
        bin1ExpectFn M (fun s => f (Fin.cases ⟨3, by decide⟩ s))))

def bin1Expect (M : Nat) : LinExpect (Fin M → Fin 4) where
  E := bin1ExpectFn M
  const_one := by
    induction M with
    | zero => rfl
    | succ M ih => simp only [bin1ExpectFn, ih]; grind only
  add := by
    intro f g
    induction M with
    | zero => rfl
    | succ M ih =>
      simp only [bin1ExpectFn]
      rw [ih, ih, ih, ih]
      grind only
  smul := by
    intro c f
    induction M with
    | zero => rfl
    | succ M ih =>
      simp only [bin1ExpectFn]
      rw [ih, ih, ih, ih]
      grind only
  mono := by
    intro f g hfg
    induction M with
    | zero => exact hfg Fin.elim0
    | succ M ih =>
      simp only [bin1ExpectFn]
      have h0 := ih (fun s => hfg (Fin.cases ⟨0, by decide⟩ s))
      have h1 := ih (fun s => hfg (Fin.cases ⟨1, by decide⟩ s))
      have h2 := ih (fun s => hfg (Fin.cases ⟨2, by decide⟩ s))
      have h3 := ih (fun s => hfg (Fin.cases ⟨3, by decide⟩ s))
      exact Rat.mul_le_mul_of_nonneg_left (by grind only) (by grind only)

/-- **Exact Discrete Rademacher 2nd & 4th Moments (`rademacher_fourth_moment_exact`)**:
For any dimension `M : Nat` and any fixed integer vector `w : Fin M → Int`,
- `𝔼_{j ∈ {±1}^M}[⟨j, w⟩^2] = ‖w‖₂²`,
- `𝔼_{j ∈ {±1}^M}[⟨j, w⟩^4] = 3 ‖w‖₂⁴ - 2 ∑_i w_i^4 ≤ 3 ‖w‖₂⁴`. -/
theorem rademacher_fourth_moment_exact {M : Nat} (w : Fin M → Int) :
    let S (s : Fin M → Bool) : Rat := (dotFin w (fun i => radSign (s i)) : Rat)
    (radExpect M).E (fun s => S s * S s) = (norm2Sq w : Rat) ∧
    (radExpect M).E (fun s => (S s * S s) * (S s * S s)) =
      3 * ((norm2Sq w : Rat) * (norm2Sq w : Rat)) - 2 * (norm4Pow w : Rat) ∧
    (radExpect M).E (fun s => (S s * S s) * (S s * S s)) ≤
      3 * ((norm2Sq w : Rat) * (norm2Sq w : Rat)) := by
  induction M with
  | zero =>
    simp only [radExpect, radExpectFn, dotFin, norm2Sq, norm4Pow]
    refine ⟨by grind only, by grind only, by grind only⟩
  | succ M ih =>
    let w' : Fin M → Int := fun i => w i.succ
    obtain ⟨h2, h4, _⟩ := ih w'
    let a : Rat := (w 0 : Rat)
    let S' (s : Fin M → Bool) : Rat := (dotFin w' (fun i => radSign (s i)) : Rat)
    have haSq : (((w 0).natAbs * (w 0).natAbs : Nat) : Rat) = a * a := int_natAbs_sq_cast_rat (w 0)
    have ha4 : ((((w 0).natAbs * (w 0).natAbs) * ((w 0).natAbs * (w 0).natAbs) : Nat) : Rat) =
        (a * a) * (a * a) := by
      rw [Rat.natCast_mul, haSq]
    have hnorm2 : (norm2Sq w : Rat) = a * a + (norm2Sq w' : Rat) := by
      change ((((w 0).natAbs * (w 0).natAbs + norm2Sq w' : Nat) : Rat)) = _
      rw [Rat.natCast_add, haSq]
    have hnorm4 : (norm4Pow w : Rat) = (a * a) * (a * a) + (norm4Pow w' : Rat) := by
      change (((((w 0).natAbs * (w 0).natAbs) * ((w 0).natAbs * (w 0).natAbs) + norm4Pow w' : Nat) : Rat)) = _
      rw [Rat.natCast_add, ha4]
    have hstepT (s : Fin M → Bool) :
        (dotFin w (fun i => radSign (Fin.cases true s i)) : Rat) = a + S' s := by
      change ((w 0 * radSign true + dotFin w' (fun i => radSign (s i)) : Int) : Rat) = a + S' s
      rw [int_cast_rat_add]
      have h1 : radSign true = 1 := rfl
      rw [h1, Int.mul_one]
    have hstepF (s : Fin M → Bool) :
        (dotFin w (fun i => radSign (Fin.cases false s i)) : Rat) = -a + S' s := by
      change ((w 0 * radSign false + dotFin w' (fun i => radSign (s i)) : Int) : Rat) = -a + S' s
      rw [int_cast_rat_add]
      have h1 : w 0 * radSign false = -(w 0) := by change w 0 * (-1) = -(w 0); omega
      rw [h1]; grind only
    have hM2 : (radExpect (M + 1)).E (fun s =>
        (dotFin w (fun i => radSign (s i)) : Rat) * (dotFin w (fun i => radSign (s i)) : Rat)) =
        (norm2Sq w : Rat) := by
      change (1 / 2 : Rat) * ((radExpect M).E _ + (radExpect M).E _) = _
      simp only [hstepT, hstepF]
      rw [← (radExpect M).add]
      have halg : (fun s => (a + S' s) * (a + S' s) + (-a + S' s) * (-a + S' s)) =
          (fun s => (2 * (a * a)) + 2 * (S' s * S' s)) := funext fun _ => by grind only
      rw [halg, (radExpect M).add, (radExpect M).const, (radExpect M).smul, h2, hnorm2]
      grind only
    have hM4 : (radExpect (M + 1)).E (fun s =>
        ((dotFin w (fun i => radSign (s i)) : Rat) * (dotFin w (fun i => radSign (s i)) : Rat)) *
        ((dotFin w (fun i => radSign (s i)) : Rat) * (dotFin w (fun i => radSign (s i)) : Rat))) =
        3 * ((norm2Sq w : Rat) * (norm2Sq w : Rat)) - 2 * (norm4Pow w : Rat) := by
      change (1 / 2 : Rat) * ((radExpect M).E _ + (radExpect M).E _) = _
      simp only [hstepT, hstepF]
      rw [← (radExpect M).add]
      have halg : (fun s =>
          ((a + S' s) * (a + S' s)) * ((a + S' s) * (a + S' s)) +
          ((-a + S' s) * (-a + S' s)) * ((-a + S' s) * (-a + S' s))) =
          (fun s => (2 * ((a * a) * (a * a)) + (12 * (a * a)) * (S' s * S' s)) +
            2 * ((S' s * S' s) * (S' s * S' s))) := funext fun _ => by grind only
      rw [halg, (radExpect M).add, (radExpect M).add, (radExpect M).const,
          (radExpect M).smul, (radExpect M).smul, h2, h4, hnorm2, hnorm4]
      grind only
    refine ⟨hM2, hM4, ?_⟩
    rw [hM4]
    have hnn : (0 : Rat) ≤ (norm4Pow w : Rat) := Rat.natCast_nonneg
    grind only

/-- **Exact Discrete `Bin1` 2nd & 4th Moments (`bin1_fourth_moment_exact`)**:
For any dimension `M : Nat` and any fixed integer vector `w : Fin M → Int`, under the
centered binomial law `Bin1` (`{-1, 0, +1}` with weights `1/4, 1/2, 1/4`):
- `𝔼_{j ~ Bin1^M}[⟨j, w⟩^2] = (1/2) ‖w‖₂²`,
- `𝔼_{j ~ Bin1^M}[⟨j, w⟩^4] = (3/4) ‖w‖₂⁴ - (1/4) ∑_i w_i^4 ≤ 3 (𝔼[⟨j, w⟩^2])^2`. -/
theorem bin1_fourth_moment_exact {M : Nat} (w : Fin M → Int) :
    let S (s : Fin M → Fin 4) : Rat := (dotFin w (fun i => bin1Val (s i)) : Rat)
    (bin1Expect M).E (fun s => S s * S s) = (1 / 2 : Rat) * (norm2Sq w : Rat) ∧
    (bin1Expect M).E (fun s => (S s * S s) * (S s * S s)) =
      (3 / 4 : Rat) * ((norm2Sq w : Rat) * (norm2Sq w : Rat)) - (1 / 4 : Rat) * (norm4Pow w : Rat) ∧
    (bin1Expect M).E (fun s => (S s * S s) * (S s * S s)) ≤
      3 * (((bin1Expect M).E (fun s => S s * S s)) * ((bin1Expect M).E (fun s => S s * S s))) := by
  induction M with
  | zero =>
    simp only [bin1Expect, bin1ExpectFn, dotFin, norm2Sq, norm4Pow]
    refine ⟨by grind only, by grind only, by grind only⟩
  | succ M ih =>
    let w' : Fin M → Int := fun i => w i.succ
    obtain ⟨h2, h4, _⟩ := ih w'
    let a : Rat := (w 0 : Rat)
    let S' (s : Fin M → Fin 4) : Rat := (dotFin w' (fun i => bin1Val (s i)) : Rat)
    have haSq : (((w 0).natAbs * (w 0).natAbs : Nat) : Rat) = a * a := int_natAbs_sq_cast_rat (w 0)
    have ha4 : ((((w 0).natAbs * (w 0).natAbs) * ((w 0).natAbs * (w 0).natAbs) : Nat) : Rat) =
        (a * a) * (a * a) := by
      rw [Rat.natCast_mul, haSq]
    have hnorm2 : (norm2Sq w : Rat) = a * a + (norm2Sq w' : Rat) := by
      change ((((w 0).natAbs * (w 0).natAbs + norm2Sq w' : Nat) : Rat)) = _
      rw [Rat.natCast_add, haSq]
    have hnorm4 : (norm4Pow w : Rat) = (a * a) * (a * a) + (norm4Pow w' : Rat) := by
      change (((((w 0).natAbs * (w 0).natAbs) * ((w 0).natAbs * (w 0).natAbs) + norm4Pow w' : Nat) : Rat)) = _
      rw [Rat.natCast_add, ha4]
    have hstep0 (s : Fin M → Fin 4) :
        (dotFin w (fun i => bin1Val (Fin.cases ⟨0, by decide⟩ s i)) : Rat) = -a + S' s := by
      change ((w 0 * bin1Val ⟨0, by decide⟩ + dotFin w' (fun i => bin1Val (s i)) : Int) : Rat) = -a + S' s
      rw [int_cast_rat_add]
      have h1 : w 0 * bin1Val ⟨0, by decide⟩ = -(w 0) := by change w 0 * (-1) = -(w 0); omega
      rw [h1]; grind only
    have hstep1 (s : Fin M → Fin 4) :
        (dotFin w (fun i => bin1Val (Fin.cases ⟨1, by decide⟩ s i)) : Rat) = S' s := by
      change ((w 0 * bin1Val ⟨1, by decide⟩ + dotFin w' (fun i => bin1Val (s i)) : Int) : Rat) = S' s
      have h1 : w 0 * bin1Val ⟨1, by decide⟩ = 0 := by change w 0 * 0 = 0; omega
      rw [h1, Int.zero_add]
    have hstep2 (s : Fin M → Fin 4) :
        (dotFin w (fun i => bin1Val (Fin.cases ⟨2, by decide⟩ s i)) : Rat) = S' s := by
      change ((w 0 * bin1Val ⟨2, by decide⟩ + dotFin w' (fun i => bin1Val (s i)) : Int) : Rat) = S' s
      have h1 : w 0 * bin1Val ⟨2, by decide⟩ = 0 := by change w 0 * 0 = 0; omega
      rw [h1, Int.zero_add]
    have hstep3 (s : Fin M → Fin 4) :
        (dotFin w (fun i => bin1Val (Fin.cases ⟨3, by decide⟩ s i)) : Rat) = a + S' s := by
      change ((w 0 * bin1Val ⟨3, by decide⟩ + dotFin w' (fun i => bin1Val (s i)) : Int) : Rat) = a + S' s
      rw [int_cast_rat_add]
      have h1 : w 0 * bin1Val ⟨3, by decide⟩ = w 0 := by change w 0 * 1 = w 0; omega
      rw [h1]
    have hM2 : (bin1Expect (M + 1)).E (fun s =>
        (dotFin w (fun i => bin1Val (s i)) : Rat) * (dotFin w (fun i => bin1Val (s i)) : Rat)) =
        (1 / 2 : Rat) * (norm2Sq w : Rat) := by
      change (1 / 4 : Rat) * (((bin1Expect M).E _ + (bin1Expect M).E _) +
        ((bin1Expect M).E _ + (bin1Expect M).E _)) = _
      simp only [hstep0, hstep1, hstep2, hstep3]
      rw [← (bin1Expect M).add, ← (bin1Expect M).add, ← (bin1Expect M).add]
      have halg : (fun s => ((-a + S' s) * (-a + S' s) + S' s * S' s) +
          (S' s * S' s + (a + S' s) * (a + S' s))) =
          (fun s => (2 * (a * a)) + 4 * (S' s * S' s)) := funext fun _ => by grind only
      rw [halg, (bin1Expect M).add, (bin1Expect M).const, (bin1Expect M).smul, h2, hnorm2]
      grind only
    have hM4 : (bin1Expect (M + 1)).E (fun s =>
        ((dotFin w (fun i => bin1Val (s i)) : Rat) * (dotFin w (fun i => bin1Val (s i)) : Rat)) *
        ((dotFin w (fun i => bin1Val (s i)) : Rat) * (dotFin w (fun i => bin1Val (s i)) : Rat))) =
        (3 / 4 : Rat) * ((norm2Sq w : Rat) * (norm2Sq w : Rat)) - (1 / 4 : Rat) * (norm4Pow w : Rat) := by
      change (1 / 4 : Rat) * (((bin1Expect M).E _ + (bin1Expect M).E _) +
        ((bin1Expect M).E _ + (bin1Expect M).E _)) = _
      simp only [hstep0, hstep1, hstep2, hstep3]
      rw [← (bin1Expect M).add, ← (bin1Expect M).add, ← (bin1Expect M).add]
      have halg : (fun s =>
          ((((-a + S' s) * (-a + S' s)) * ((-a + S' s) * (-a + S' s))) +
            ((S' s * S' s) * (S' s * S' s))) +
          (((S' s * S' s) * (S' s * S' s)) +
            (((a + S' s) * (a + S' s)) * ((a + S' s) * (a + S' s))))) =
          (fun s => (2 * ((a * a) * (a * a)) + (12 * (a * a)) * (S' s * S' s)) +
            4 * ((S' s * S' s) * (S' s * S' s))) := funext fun _ => by grind only
      rw [halg, (bin1Expect M).add, (bin1Expect M).add, (bin1Expect M).const,
          (bin1Expect M).smul, (bin1Expect M).smul, h2, h4, hnorm2, hnorm4]
      grind only
    refine ⟨hM2, hM4, ?_⟩
    rw [hM4, hM2]
    have hnn : (0 : Rat) ≤ (norm4Pow w : Rat) := Rat.natCast_nonneg
    grind only

/-- Per-row Paley–Zygmund lower-tail bound for Rademacher `{±1}^M`:
`Pr[⟨j, w⟩^2 ≥ θ ‖w‖₂²] ≥ (1 - θ)^2 / 3` (`≥ 3/16` at `θ = 1/4`, `≥ 1323/4096` at `θ = 1/64`). -/
theorem rademacher_paley_zygmund_row {M : Nat} (w : Fin M → Int) (hnz : ∃ i, w i ≠ 0)
    (θ : Rat) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) :
    let Z (s : Fin M → Bool) : Rat :=
      let v : Rat := (dotFin w (fun i => radSign (s i)) : Rat)
      v * v
    ((1 - θ) * (1 - θ)) / 3 ≤
      (radExpect M).E (fun s => if θ * (norm2Sq w : Rat) ≤ Z s then 1 else 0) := by
  intro Z
  obtain ⟨h2, _, h4le⟩ := rademacher_fourth_moment_exact w
  have hpz := paley_zygmund_expect (radExpect M) Z (fun s => rat_sq_nonneg _) θ hθ0 hθ1
  dsimp only at hpz
  rw [h2] at hpz
  have hmPos : (0 : Rat) < (norm2Sq w : Rat) := Rat.natCast_pos.mpr (norm2Sq_pos_of_nonzero w hnz)
  have hmSqPos : (0 : Rat) < (norm2Sq w : Rat) * (norm2Sq w : Rat) := Rat.mul_pos hmPos hmPos
  have hindNN : 0 ≤ (radExpect M).E (fun s => if θ * (norm2Sq w : Rat) ≤ Z s then 1 else 0) :=
    (radExpect M).nonneg fun s => by split <;> grind only
  have hstep := Rat.le_trans hpz (Rat.mul_le_mul_of_nonneg_right h4le hindNN)
  have hmul : ((1 - θ) * (1 - θ)) * ((norm2Sq w : Rat) * (norm2Sq w : Rat)) ≤
      (3 * (radExpect M).E (fun s => if θ * (norm2Sq w : Rat) ≤ Z s then 1 else 0)) *
        ((norm2Sq w : Rat) * (norm2Sq w : Rat)) := by
    grind only
  have h3 := Rat.le_of_mul_le_mul_right hmul hmSqPos
  grind only

/-- Per-row Paley–Zygmund lower-tail bound for `Bin1^M`:
`Pr[⟨j, w⟩^2 ≥ (θ / 2) ‖w‖₂²] ≥ (1 - θ)^2 / 3` (`≥ 3/16` at `θ = 1/4`, `≥ 1323/4096` at `θ = 1/64`). -/
theorem bin1_paley_zygmund_row {M : Nat} (w : Fin M → Int) (hnz : ∃ i, w i ≠ 0)
    (θ : Rat) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) :
    let Z (s : Fin M → Fin 4) : Rat :=
      let v : Rat := (dotFin w (fun i => bin1Val (s i)) : Rat)
      v * v
    ((1 - θ) * (1 - θ)) / 3 ≤
      (bin1Expect M).E (fun s => if (θ / 2) * (norm2Sq w : Rat) ≤ Z s then 1 else 0) := by
  intro Z
  obtain ⟨h2, _, h4le⟩ := bin1_fourth_moment_exact w
  have hpz := paley_zygmund_expect (bin1Expect M) Z (fun s => rat_sq_nonneg _) θ hθ0 hθ1
  dsimp only at hpz
  have hthr : θ * (bin1Expect M).E Z = (θ / 2) * (norm2Sq w : Rat) := by
    rw [h2]; grind only
  rw [hthr] at hpz
  have hmPos : (0 : Rat) < (bin1Expect M).E Z := by
    rw [h2]
    exact Rat.mul_pos (by grind only) (Rat.natCast_pos.mpr (norm2Sq_pos_of_nonzero w hnz))
  have hmSqPos : (0 : Rat) < (bin1Expect M).E Z * (bin1Expect M).E Z := Rat.mul_pos hmPos hmPos
  have hindNN : 0 ≤ (bin1Expect M).E (fun s => if (θ / 2) * (norm2Sq w : Rat) ≤ Z s then 1 else 0) :=
    (bin1Expect M).nonneg fun s => by split <;> grind only
  have hstep := Rat.le_trans hpz (Rat.mul_le_mul_of_nonneg_right h4le hindNN)
  have hmul : ((1 - θ) * (1 - θ)) * ((bin1Expect M).E Z * (bin1Expect M).E Z) ≤
      (3 * (bin1Expect M).E (fun s => if (θ / 2) * (norm2Sq w : Rat) ≤ Z s then 1 else 0)) *
        ((bin1Expect M).E Z * (bin1Expect M).E Z) := by
    grind only
  have h3 := Rat.le_of_mul_le_mul_right hmul hmSqPos
  grind only

/-! ### Exact `R`-Row Product Expectation & Binomial Rational Chernoff -/

/-- Exact `R`-row i.i.d. product expectation (recursive in `R`, zero list blowup). -/
def iidExpectFn {Row : Type} (μ : LinExpect Row) :
    (R : Nat) → ((Fin R → Row) → Rat) → Rat
  | 0, f => f Fin.elim0
  | R + 1, f => μ.E (fun r => iidExpectFn μ R (fun rest => f (Fin.cases r rest)))

def iidExpect {Row : Type} (μ : LinExpect Row) (R : Nat) : LinExpect (Fin R → Row) where
  E := iidExpectFn μ R
  const_one := by
    induction R with
    | zero => rfl
    | succ R ih => simp only [iidExpectFn, ih, μ.const_one]
  add := by
    intro f g
    induction R with
    | zero => rfl
    | succ R ih =>
      simp only [iidExpectFn]
      have h : (fun r => iidExpectFn μ R (fun rest => f (Fin.cases r rest) + g (Fin.cases r rest))) =
          (fun r => iidExpectFn μ R (fun rest => f (Fin.cases r rest)) +
            iidExpectFn μ R (fun rest => g (Fin.cases r rest))) :=
        funext fun r => ih _ _
      rw [h, μ.add]
  smul := by
    intro c f
    induction R with
    | zero => rfl
    | succ R ih =>
      simp only [iidExpectFn]
      have h : (fun r => iidExpectFn μ R (fun rest => c * f (Fin.cases r rest))) =
          (fun r => c * iidExpectFn μ R (fun rest => f (Fin.cases r rest))) :=
        funext fun r => ih _
      rw [h, μ.smul]
  mono := by
    intro f g hfg
    induction R with
    | zero => exact hfg Fin.elim0
    | succ R ih =>
      simp only [iidExpectFn]
      exact μ.mono fun r => ih (fun rest => hfg _)

/-- Product of `R` independent row functions. -/
def prodFin {Row : Type} (g : Row → Rat) : {R : Nat} → (Fin R → Row) → Rat
  | 0, _ => 1
  | _ + 1, J => g (J 0) * prodFin g (fun i => J i.succ)

theorem iidExpect_prod {Row : Type} (μ : LinExpect Row) (g : Row → Rat) (R : Nat) :
    (iidExpect μ R).E (prodFin g) = ratPow (μ.E g) R := by
  induction R with
  | zero => rfl
  | succ R ih =>
    change μ.E (fun r => (iidExpect μ R).E (fun rest => g r * prodFin g rest)) = _
    have h : (fun r => (iidExpect μ R).E (fun rest => g r * prodFin g rest)) =
        (fun r => g r * ratPow (μ.E g) R) := by
      funext r
      rw [(iidExpect μ R).smul, ih]
    rw [h]
    have hcomm : (fun r => g r * ratPow (μ.E g) R) = (fun r => ratPow (μ.E g) R * g r) :=
      funext fun r => Rat.mul_comm _ _
    rw [hcomm, μ.smul, ratPow_succ, Rat.mul_comm]

/-- Sum of `R` independent row natural-number functions. -/
def sumFinNat {Row : Type} (g : Row → Nat) : {R : Nat} → (Fin R → Row) → Nat
  | 0, _ => 0
  | _ + 1, J => g (J 0) + sumFinNat g (fun i => J i.succ)

private theorem ratPow_sumFinNat {Row : Type} (g : Row → Nat) (t : Rat) :
    ∀ {R : Nat} (J : Fin R → Row),
      ratPow t (sumFinNat g J) = prodFin (fun r => ratPow t (g r)) J
  | 0, _ => rfl
  | R + 1, J => by
    rw [sumFinNat, prodFin, ratPow_add, ratPow_sumFinNat g t (fun i => J i.succ)]

/-- Count of rows `r < R` satisfying Boolean predicate `good`. -/
def countGood {Row : Type} (good : Row → Bool) : {R : Nat} → (Fin R → Row) → Nat
  | 0, _ => 0
  | _ + 1, J => (if good (J 0) then 1 else 0) + countGood good (fun i => J i.succ)

private theorem ratPow_countGood {Row : Type} (good : Row → Bool) (t : Rat) :
    ∀ {R : Nat} (J : Fin R → Row),
      ratPow t (countGood good J) = prodFin (fun r => if good r then t else 1) J
  | 0, _ => rfl
  | R + 1, J => by
    rw [countGood, prodFin, ratPow_add, ratPow_countGood good t (fun i => J i.succ)]
    cases good (J 0) <;> simp [ratPow, Rat.one_mul, Rat.mul_one]

/-- **Exact Rational Binomial Chernoff Lower-Tail Bound (`binomial_chernoff_lower_tail`)**:
Across `R` independent rows drawn from `μ`, if each row satisfies `good` with probability at
least `p` (`p ≤ μ.E (1_good)`), then for EVERY rational `t ∈ (0, 1]` and threshold `k : Nat`:
1. `Pr[countGood good J ≤ k] ≤ ratPow (1 - p + p * t) R / ratPow t k`,
2. Special case `k = 0`: `Pr[countGood good J = 0] ≤ ratPow (1 - p) R`. -/
theorem binomial_chernoff_lower_tail {Row : Type} (μ : LinExpect Row)
    (good : Row → Bool) (p : Rat)
    (hp : p ≤ μ.E (fun r => if good r then 1 else 0)) (R : Nat) :
    (∀ (t : Rat) (k : Nat), 0 < t → t ≤ 1 →
      (iidExpect μ R).E (fun J => if countGood good J ≤ k then 1 else 0) ≤
        ratPow (1 - p + p * t) R / ratPow t k) ∧
    (iidExpect μ R).E (fun J => if countGood good J = 0 then 1 else 0) ≤
      ratPow (1 - p) R := by
  constructor
  · intro t k ht0 ht1
    have htkPos : 0 < ratPow t k := ratPow_pos ht0 k
    have hpt : ∀ J : Fin R → Row,
        ratPow t k * (if countGood good J ≤ k then (1 : Rat) else 0) ≤
          prodFin (fun r => if good r then t else 1) J := by
      intro J
      rw [← ratPow_countGood good t J]
      split
      next hle =>
        rw [Rat.mul_one]
        exact ratPow_antitone_exp (Rat.le_of_lt ht0) ht1 hle
      next =>
        rw [Rat.mul_zero]
        exact ratPow_nonneg (Rat.le_of_lt ht0) _
    have hE := (iidExpect μ R).mono hpt
    rw [(iidExpect μ R).smul, iidExpect_prod] at hE
    have hrow : μ.E (fun r => if good r then t else 1) ≤ 1 - p + p * t := by
      have heq : (fun r => if good r then t else (1 : Rat)) =
          (fun r => 1 + (t - 1) * (if good r then 1 else 0)) := by
        funext r; cases good r <;> grind only
      rw [heq, μ.add, μ.const, μ.smul]
      have h1mt : 0 ≤ 1 - t := by grind only
      have hstep := Rat.mul_le_mul_of_nonneg_left hp h1mt
      grind only
    have hrowNN : 0 ≤ μ.E (fun r => if good r then t else 1) := by
      apply μ.nonneg
      intro r
      cases good r
      · grind only
      · exact Rat.le_of_lt ht0
    have hpow := ratPow_mono_base hrowNN hrow R
    have hcomb := Rat.le_trans hE hpow
    have hmul := Rat.mul_le_mul_of_nonneg_right hcomb (Rat.le_of_lt (Rat.inv_pos.mpr htkPos))
    have hlhs : (ratPow t k * (iidExpect μ R).E (fun J => if countGood good J ≤ k then 1 else 0)) *
        (ratPow t k)⁻¹ = (iidExpect μ R).E (fun J => if countGood good J ≤ k then 1 else 0) := by
      rw [Rat.mul_comm (ratPow t k), Rat.mul_assoc,
          Rat.mul_inv_cancel _ (Rat.ne_of_gt htkPos), Rat.mul_one]
    rw [hlhs, ← Rat.div_def] at hmul
    exact hmul
  · have hzero : ∀ {n : Nat} (J : Fin n → Row),
        (if countGood good J = 0 then (1 : Rat) else 0) =
          prodFin (fun r => if good r then 0 else 1) J := by
      intro n
      induction n with
      | zero => intro J; simp [countGood, prodFin]
      | succ n ih =>
        intro J
        rw [countGood, prodFin, ← ih (fun i => J i.succ)]
        cases good (J 0)
        · simp [Rat.one_mul]
        · simp [Rat.zero_mul]
    have heq : (fun J : Fin R → Row => if countGood good J = 0 then (1 : Rat) else 0) =
        prodFin (fun r => if good r then 0 else 1) := funext fun J => hzero J
    rw [heq, iidExpect_prod]
    have hrow : μ.E (fun r => if good r then (0 : Rat) else 1) ≤ 1 - p := by
      have h1 : (fun r => if good r then (0 : Rat) else 1) =
          (fun r => 1 - (if good r then 1 else 0)) := by
        funext r; cases good r <;> grind only
      rw [h1, μ.sub, μ.const_one]
      grind only
    have hrowNN : 0 ≤ μ.E (fun r => if good r then (0 : Rat) else 1) :=
      μ.nonneg fun r => by cases good r <;> grind only
    exact ratPow_mono_base hrowNN hrow R

/-! ### Pure-Rational Discrete-Secant Quadratic MGF (Zero `Real`, Zero `exp`, Zero `log`) -/

private def secantC (M : Nat) (r : Rat) : Rat :=
  let h : Rat := 1 / (M : Rat)
  let ra := ratPow r (3 * M)
  (h * (1 - ra) - 3 * (1 - r) * ra) / (3 * (3 + h) * h)

private def secantB (M : Nat) (r : Rat) : Rat :=
  (ratPow r (3 * M) - 1) / 3 - 3 * secantC M r

private def secantQ0 (M : Nat) (r x : Rat) : Rat :=
  1 + secantB M r * x + secantC M r * (x * x)

private theorem secantC_bounds {M : Nat} (hM : 1 ≤ M) {r : Rat} (hr0 : 0 < r) (hr1 : r < 1) :
    0 < secantC M r ∧ secantC M r ≤ 1 / 9 := by
  have hMpos : (0 : Rat) < (M : Rat) := Rat.natCast_pos.mpr (by omega)
  have hhPos : (0 : Rat) < 1 / (M : Rat) := by
    rw [Rat.div_def, Rat.one_mul]; exact Rat.inv_pos.mpr hMpos
  have hraPos : 0 < ratPow r (3 * M) := ratPow_pos hr0 (3 * M)
  have hraLe1 : ratPow r (3 * M) ≤ 1 := ratPow_le_one (Rat.le_of_lt hr0) (Rat.le_of_lt hr1) (3 * M)
  let u : Rat := (1 - r) / r
  have huPos : 0 < u := Rat.mul_pos (by grind only) (Rat.inv_pos.mpr hr0)
  have h1u : 1 + u = r⁻¹ := by
    unfold u
    have hrne : r ≠ 0 := Rat.ne_of_gt hr0
    have h : (1 + (1 - r) / r) * r = r⁻¹ * r := by
      rw [Rat.add_mul, Rat.one_mul, Rat.div_mul_cancel hrne, Rat.inv_mul_cancel _ hrne]
      grind only
    exact Rat.le_antisymm
      (Rat.le_of_mul_le_mul_right (by rw [h]; exact Rat.le_refl) hr0)
      (Rat.le_of_mul_le_mul_right (by rw [h]; exact Rat.le_refl) hr0)
  have hbern := ratPow_bernoulli (Rat.le_of_lt huPos) (3 * M)
  rw [h1u] at hbern
  have hstrict : 1 + ((3 * M : Nat) : Rat) * (1 - r) < 1 + ((3 * M : Nat) : Rat) * u := by
    have hlt : 1 - r < u := by
      unfold u
      have h1 : (1 - r) * r < (1 - r) * 1 := by
        have hpos : 0 < 1 - r := by grind only
        have hdiff : 0 < (1 - r) * (1 - r) := Rat.mul_pos hpos hpos
        grind only
      rw [Rat.mul_one] at h1
      have hmul : ((1 - r) * r) * r⁻¹ < (1 - r) * r⁻¹ := by
        have hinv : 0 < r⁻¹ := Rat.inv_pos.mpr hr0
        have hdiff : 0 < ((1 - r) - (1 - r) * r) * r⁻¹ := Rat.mul_pos (by grind only) hinv
        grind only
      have hl : (1 - r) * r * r⁻¹ = 1 - r := by
        rw [Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt hr0), Rat.mul_one]
      rw [hl, ← Rat.div_def] at hmul
      exact hmul
    have h3m : (0 : Rat) < ((3 * M : Nat) : Rat) := Rat.natCast_pos.mpr (by omega)
    have hdiff : 0 < ((3 * M : Nat) : Rat) * (u - (1 - r)) := Rat.mul_pos h3m (by grind only)
    grind only
  have hinvLt : 1 + ((3 * M : Nat) : Rat) * (1 - r) < ratPow r⁻¹ (3 * M) :=
    rat_lt_of_lt_of_le hstrict hbern
  have hmulR : (1 + ((3 * M : Nat) : Rat) * (1 - r)) * ratPow r (3 * M) <
      ratPow r⁻¹ (3 * M) * ratPow r (3 * M) := by
    have hdiff : 0 < (ratPow r⁻¹ (3 * M) - (1 + ((3 * M : Nat) : Rat) * (1 - r))) * ratPow r (3 * M) :=
      Rat.mul_pos (by grind only) hraPos
    grind only
  rw [Rat.mul_comm (ratPow r⁻¹ (3 * M)), ratPow_inv_cancel (Rat.ne_of_gt hr0)] at hmulR
  have h3Mcast : ((3 * M : Nat) : Rat) = 3 * (M : Rat) := by
    rw [Rat.natCast_mul]; rfl
  rw [h3Mcast] at hmulR
  have hnumPos : 0 < (1 / (M : Rat)) * (1 - ratPow r (3 * M)) - 3 * (1 - r) * ratPow r (3 * M) := by
    have hinvM : 0 < (M : Rat)⁻¹ := Rat.inv_pos.mpr hMpos
    have hMmul : (M : Rat)⁻¹ * ((1 + 3 * (M : Rat) * (1 - r)) * ratPow r (3 * M)) <
        (M : Rat)⁻¹ * (1 : Rat) := by
      have hdiff : 0 < (M : Rat)⁻¹ * (1 - (1 + 3 * (M : Rat) * (1 - r)) * ratPow r (3 * M)) :=
        Rat.mul_pos hinvM (by grind only)
      grind only
    have hrhs : (M : Rat)⁻¹ * (1 : Rat) = 1 / (M : Rat) := by rw [Rat.div_def]; grind only
    have hlhs : (M : Rat)⁻¹ * ((1 + 3 * (M : Rat) * (1 - r)) * ratPow r (3 * M)) =
        (1 / (M : Rat)) * ratPow r (3 * M) + 3 * (1 - r) * ratPow r (3 * M) := by
      have hmne : (M : Rat) ≠ 0 := Rat.ne_of_gt hMpos
      have : (M : Rat)⁻¹ * (M : Rat) = 1 := Rat.inv_mul_cancel _ hmne
      rw [Rat.div_def]
      calc
        (M : Rat)⁻¹ * ((1 + 3 * (M : Rat) * (1 - r)) * ratPow r (3 * M))
          = (M : Rat)⁻¹ * ratPow r (3 * M) +
            3 * ((M : Rat)⁻¹ * (M : Rat)) * (1 - r) * ratPow r (3 * M) := by grind only
        _ = 1 * (M : Rat)⁻¹ * ratPow r (3 * M) + 3 * (1 - r) * ratPow r (3 * M) := by
            rw [this]; grind only
    rw [hrhs, hlhs] at hMmul
    grind only
  have hdenPos : 0 < 3 * (3 + 1 / (M : Rat)) * (1 / (M : Rat)) :=
    Rat.mul_pos (Rat.mul_pos (by grind only) (by grind only)) hhPos
  constructor
  · unfold secantC
    exact Rat.mul_pos hnumPos (Rat.inv_pos.mpr hdenPos)
  · unfold secantC
    have hsub : 0 ≤ 3 * (1 - r) * ratPow r (3 * M) :=
      Rat.mul_nonneg (Rat.mul_nonneg (by grind only) (by grind only)) (Rat.le_of_lt hraPos)
    have hnumLe : (1 / (M : Rat)) * (1 - ratPow r (3 * M)) - 3 * (1 - r) * ratPow r (3 * M) ≤
        1 / (M : Rat) := by
      have h1 : (1 / (M : Rat)) * (1 - ratPow r (3 * M)) ≤ (1 / (M : Rat)) * 1 :=
        Rat.mul_le_mul_of_nonneg_left (by grind only) (Rat.le_of_lt hhPos)
      rw [Rat.mul_one] at h1
      grind only
    have hdenGe : 9 * (1 / (M : Rat)) ≤ 3 * (3 + 1 / (M : Rat)) * (1 / (M : Rat)) := by
      have : 0 ≤ 3 * (1 / (M : Rat)) * (1 / (M : Rat)) :=
        Rat.mul_nonneg (Rat.mul_nonneg (by grind only) (Rat.le_of_lt hhPos)) (Rat.le_of_lt hhPos)
      grind only
    have h1 := Rat.mul_le_mul_of_nonneg_right hnumLe (Rat.le_of_lt (Rat.inv_pos.mpr hdenPos))
    rw [← Rat.div_def] at h1
    have h2 : (1 / (M : Rat)) * (3 * (3 + 1 / (M : Rat)) * (1 / (M : Rat)))⁻¹ ≤ 1 / 9 := by
      have h3 := Rat.mul_le_mul_of_nonneg_right hdenGe (Rat.le_of_lt (Rat.inv_pos.mpr hdenPos))
      rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt hdenPos)] at h3
      have h4 := Rat.mul_le_mul_of_nonneg_left h3 (by grind only : (0 : Rat) ≤ 1 / 9)
      grind only
    exact Rat.le_trans h1 h2

private theorem secantQ0_at_knots {M : Nat} (hM : 1 ≤ M) {r : Rat} :
    secantQ0 M r 0 = 1 ∧
    secantQ0 M r ((3 * M : Nat) * (1 / (M : Rat))) = ratPow r (3 * M) ∧
    secantQ0 M r (((3 * M + 1 : Nat) : Rat) * (1 / (M : Rat))) = ratPow r (3 * M + 1) := by
  have hMpos : (0 : Rat) < (M : Rat) := Rat.natCast_pos.mpr (by omega)
  have hMne : (M : Rat) ≠ 0 := Rat.ne_of_gt hMpos
  have h3m : ((3 * M : Nat) : Rat) * (1 / (M : Rat)) = 3 := by
    rw [Rat.natCast_mul, Rat.div_def]
    calc
      ((3 : Nat) : Rat) * (M : Rat) * (1 * (M : Rat)⁻¹)
        = 3 * ((M : Rat) * (M : Rat)⁻¹) := by grind only
      _ = 3 * 1 := by rw [Rat.mul_inv_cancel _ hMne]
      _ = 3 := Rat.mul_one 3
  have h3m1 : ((3 * M + 1 : Nat) : Rat) * (1 / (M : Rat)) = 3 + 1 / (M : Rat) := by
    rw [Rat.natCast_add, Rat.natCast_ofNat, Rat.add_mul, h3m, Rat.one_mul]
  refine ⟨by unfold secantQ0; grind only, ?_, ?_⟩
  · rw [h3m]; unfold secantQ0 secantB; grind only
  · rw [h3m1]; unfold secantQ0 secantB secantC
    let h : Rat := 1 / (M : Rat)
    let ra := ratPow r (3 * M)
    have hdne : 3 * (3 + h) * h ≠ 0 := by
      have hhPos : 0 < h := by unfold h; rw [Rat.div_def, Rat.one_mul]; exact Rat.inv_pos.mpr hMpos
      exact Rat.ne_of_gt (Rat.mul_pos (Rat.mul_pos (by grind only) (by grind only)) hhPos)
    have hmul : (3 * (3 + h) * h) * ((h * (1 - ra) - 3 * (1 - r) * ra) / (3 * (3 + h) * h)) =
        h * (1 - ra) - 3 * (1 - r) * ra := by
      rw [Rat.mul_comm, Rat.div_mul_cancel hdne]
    have hexp :
        1 + ((ra - 1) / 3 - 3 * ((h * (1 - ra) - 3 * (1 - r) * ra) / (3 * (3 + h) * h))) * (3 + h) +
          ((h * (1 - ra) - 3 * (1 - r) * ra) / (3 * (3 + h) * h)) * ((3 + h) * (3 + h)) =
        1 + ((ra - 1) / 3) * (3 + h) +
          ((3 + h) * h) * ((h * (1 - ra) - 3 * (1 - r) * ra) / (3 * (3 + h) * h)) := by
      grind only
    change 1 + ((ra - 1) / 3 - 3 * ((h * (1 - ra) - 3 * (1 - r) * ra) / (3 * (3 + h) * h))) * (3 + h) +
      ((h * (1 - ra) - 3 * (1 - r) * ra) / (3 * (3 + h) * h)) * ((3 + h) * (3 + h)) =
      ratPow r (3 * M + 1)
    rw [hexp, ratPow_succ]
    change 1 + ((ra - 1) / 3) * (3 + h) +
      ((3 + h) * h) * ((h * (1 - ra) - 3 * (1 - r) * ra) / (3 * (3 + h) * h)) = r * ra
    have h3mul : 3 * (((3 + h) * h) * ((h * (1 - ra) - 3 * (1 - r) * ra) / (3 * (3 + h) * h))) =
        h * (1 - ra) - 3 * (1 - r) * ra := by
      have : 3 * (((3 + h) * h) * ((h * (1 - ra) - 3 * (1 - r) * ra) / (3 * (3 + h) * h))) =
          (3 * (3 + h) * h) * ((h * (1 - ra) - 3 * (1 - r) * ra) / (3 * (3 + h) * h)) := by grind only
      rw [this, hmul]
    grind only

/-- Discrete Rolle / third-difference positivity: if `d : Nat → Rat` has strictly increasing
second differences and vanishes at `0`, `K₀ ≥ 1`, `K₀ + 1`, then `0 ≤ d k` for ALL `k : Nat`. -/
private theorem nonneg_of_strict_inc_diff2 (d : Nat → Rat) (K₀ : Nat) (hK₀ : 1 ≤ K₀)
    (hd0 : d 0 = 0) (hdK : d K₀ = 0) (hdK1 : d (K₀ + 1) = 0)
    (hinc : ∀ k, (d (k + 2) - 2 * d (k + 1) + d k) < (d (k + 3) - 2 * d (k + 2) + d (k + 1))) :
    ∀ k, 0 ≤ d k := by
  let Δ1 (k : Nat) : Rat := d (k + 1) - d k
  let Δ2 (k : Nat) : Rat := Δ1 (k + 1) - Δ1 k
  have hΔ2_inc : ∀ a b, a < b → Δ2 a < Δ2 b := by
    intro a b hab
    obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le (Nat.succ_le_of_lt hab)
    induction m with
    | zero =>
      have := hinc a; dsimp only [Δ2, Δ1]; grind only
    | succ m ih =>
      have h1 := ih (by omega)
      have h2 := hinc (a + 1 + m)
      have heq : a + 1 + (m + 1) = a + 1 + m + 1 := by omega
      rw [heq]; dsimp only [Δ2, Δ1] at h1 ⊢; grind only
  have hΔ1K : Δ1 K₀ = 0 := by dsimp only [Δ1]; rw [hdK1, hdK]; grind only
  have hΔ2K : 0 ≤ Δ2 K₀ := by
    apply Classical.byContradiction
    intro hlt
    have hlt' : Δ2 K₀ < 0 := by grind only
    have hΔ1pos : ∀ k, k < K₀ → 0 < Δ1 k := by
      intro k hk
      have desc : ∀ j, j ≤ K₀ → 0 < j → 0 < Δ1 (K₀ - j) := by
        intro j
        induction j with
        | zero => intro _ h0; omega
        | succ j ihj =>
          intro hle _
          have hstep : Δ2 (K₀ - (j + 1)) < 0 :=
            rat_lt_trans (hΔ2_inc (K₀ - (j + 1)) K₀ (by omega)) hlt'
          have hnext : K₀ - (j + 1) + 1 = K₀ - j := by omega
          have hdiff : Δ1 (K₀ - j) - Δ1 (K₀ - (j + 1)) = Δ2 (K₀ - (j + 1)) := by
            dsimp only [Δ2]; rw [hnext]
          by_cases hj0 : j = 0
          · subst hj0; simp only [Nat.sub_zero] at hdiff; rw [hΔ1K] at hdiff; grind only
          · have hprev := ihj (by omega) (by omega); grind only
      have := desc (K₀ - k) (by omega) (by omega)
      have heq : K₀ - (K₀ - k) = k := by omega
      rw [heq] at this; exact this
    have hgrow : ∀ j, j ≤ K₀ → 0 < j → 0 < d j := by
      intro j
      induction j with
      | zero => intro _ h0; omega
      | succ j ihj =>
        intro hle _
        have hstep := hΔ1pos j (by omega)
        dsimp only [Δ1] at hstep
        by_cases hj0 : j = 0
        · subst hj0; rw [hd0] at hstep; grind only
        · have hprev := ihj (by omega) (by omega); grind only
    have := hgrow K₀ (Nat.le_refl _) (by omega)
    rw [hdK] at this
    grind only
  have hge : ∀ m, 0 ≤ d (K₀ + m) ∧ 0 ≤ Δ1 (K₀ + m) := by
    intro m
    induction m with
    | zero => rw [Nat.add_zero, hdK, hΔ1K]; exact ⟨Rat.le_refl, Rat.le_refl⟩
    | succ m ih =>
      have hΔ2m : 0 ≤ Δ2 (K₀ + m) := by
        by_cases hm0 : m = 0
        · subst hm0; simpa using hΔ2K
        · exact Rat.le_of_lt (rat_lt_of_le_of_lt hΔ2K (hΔ2_inc K₀ (K₀ + m) (by omega)))
      have heq : K₀ + (m + 1) = K₀ + m + 1 := by omega
      rw [heq]; dsimp only [Δ2, Δ1] at hΔ2m ih ⊢; grind only
  intro k
  by_cases hk : K₀ ≤ k
  · obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le hk
    exact (hge m).1
  · apply Classical.byContradiction
    intro hneg
    have hlt : d k < 0 := by grind only
    have hexMin : ∀ n, 1 ≤ n → ∃ m, m < n ∧ ∀ j, j < n → d m ≤ d j := by
      intro n
      induction n with
      | zero => intro h; omega
      | succ n ihn =>
        intro _
        by_cases hn0 : n = 0
        · subst hn0
          refine ⟨0, by decide, fun j hj => ?_⟩
          have : j = 0 := by omega
          subst this
          exact Rat.le_refl
        · obtain ⟨m, hmLt, hmMin⟩ := ihn (by omega)
          by_cases hcmp : d m ≤ d n
          · refine ⟨m, by omega, fun j hj => ?_⟩
            by_cases hjn : j = n
            · subst hjn; exact hcmp
            · exact hmMin j (by omega)
          · refine ⟨n, Nat.lt_succ_self n, fun j hj => ?_⟩
            by_cases hjn : j = n
            · subst hjn; exact Rat.le_refl
            · exact Rat.le_trans (by grind only) (hmMin j (by omega))
    obtain ⟨m, hmLt, hmMin⟩ := hexMin K₀ hK₀
    have hdmNeg : d m < 0 := rat_lt_of_le_of_lt (hmMin k (by omega)) hlt
    have hmPos : 0 < m := by
      apply Classical.byContradiction
      intro h0
      have hm0 : m = 0 := by omega
      subst hm0; rw [hd0] at hdmNeg; grind only
    have hleft : Δ1 (m - 1) ≤ 0 := by
      dsimp only [Δ1]
      have h1 : m - 1 + 1 = m := by omega
      rw [h1]; have := hmMin (m - 1) (by omega); grind only
    have hright : 0 ≤ Δ1 m := by
      dsimp only [Δ1]
      by_cases hm1 : m + 1 = K₀
      · rw [hm1, hdK]; grind only
      · have := hmMin (m + 1) (by omega); grind only
    have hΔ2m : 0 ≤ Δ2 (m - 1) := by
      dsimp only [Δ2]
      have h1 : m - 1 + 1 = m := by omega
      rw [h1]; grind only
    have hgrowΔ1 : ∀ j, m < j → 0 < Δ1 j := by
      intro j hj
      obtain ⟨t, rfl⟩ := Nat.exists_eq_add_of_le (Nat.succ_le_of_lt hj)
      induction t with
      | zero =>
        have hpos2 : 0 < Δ2 m :=
          rat_lt_of_le_of_lt hΔ2m (hΔ2_inc (m - 1) m (by omega))
        dsimp only [Δ2] at hpos2; grind only
      | succ t iht =>
        have hprev := iht (by omega)
        have hpos2 : 0 < Δ2 (m + 1 + t) :=
          rat_lt_of_le_of_lt hΔ2m (hΔ2_inc (m - 1) (m + 1 + t) (by omega))
        have heq : m + 1 + (t + 1) = m + 1 + t + 1 := by omega
        rw [heq]; dsimp only [Δ2] at hpos2; grind only
    have hcontra := hgrowΔ1 K₀ hmLt
    rw [hΔ1K] at hcontra
    grind only

private theorem secantQ0_ge_pow {M : Nat} (hM : 1 ≤ M) {r : Rat} (hr0 : 0 < r) (hr1 : r < 1) :
    ∀ k : Nat, ratPow r k ≤ secantQ0 M r ((k : Rat) * (1 / (M : Rat))) := by
  let h : Rat := 1 / (M : Rat)
  let d (k : Nat) : Rat := secantQ0 M r ((k : Rat) * h) - ratPow r k
  obtain ⟨h0, hK, hK1⟩ := secantQ0_at_knots hM (r := r)
  have hd0 : d 0 = 0 := by
    dsimp only [d]; rw [Rat.natCast_ofNat, Rat.zero_mul, h0, ratPow_zero]; grind only
  have hdK : d (3 * M) = 0 := by dsimp only [d]; rw [hK]; grind only
  have hdK1 : d (3 * M + 1) = 0 := by dsimp only [d]; rw [hK1]; grind only
  have hinc : ∀ k, (d (k + 2) - 2 * d (k + 1) + d k) < (d (k + 3) - 2 * d (k + 2) + d (k + 1)) := by
    intro k
    dsimp only [d, secantQ0]
    have hk1 : ((k + 1 : Nat) : Rat) = (k : Rat) + 1 := by rw [Rat.natCast_add, Rat.natCast_ofNat]
    have hk2 : ((k + 2 : Nat) : Rat) = (k : Rat) + 2 := by rw [Rat.natCast_add, Rat.natCast_ofNat]
    have hk3 : ((k + 3 : Nat) : Rat) = (k : Rat) + 3 := by rw [Rat.natCast_add, Rat.natCast_ofNat]
    have hr1' : ratPow r (k + 1) = r * ratPow r k := rfl
    have hr2' : ratPow r (k + 2) = r * (r * ratPow r k) := rfl
    have hr3' : ratPow r (k + 3) = r * (r * (r * ratPow r k)) := rfl
    rw [hk1, hk2, hk3, hr1', hr2', hr3']
    have hpos : 0 < ratPow r k * ((1 - r) * ((1 - r) * (1 - r))) :=
      Rat.mul_pos (ratPow_pos hr0 k)
        (Rat.mul_pos (by grind only) (Rat.mul_pos (by grind only) (by grind only)))
    grind only
  intro k
  have := nonneg_of_strict_inc_diff2 d (3 * M) (by omega) hd0 hdK hdK1 hinc k
  dsimp only [d] at this
  grind only

/-- **Pure-Rational Discrete-Secant Quadratic MGF Bound (`discrete_secant_quad_mgf_bound`)**:
For ANY grid resolution `M ≥ 1`, decay `0 < r < 1`, expectation `μ`, random variable `X`
with `μ.E X = 1` and `μ.E (X^2) ≤ 3`, and integer bin index `kOf ω` bracketing
`kOf ω / M ≤ X ω ≤ (kOf ω + 1) / M`:
`μ.E (fun ω => r^{kOf ω + 1}) ≤ (2 + r^{3 M}) / 3 + 1 / (36 M^2)`.
Requires zero `Real`, zero `exp`, zero `log` — pure `Rat` algebra + discrete Rolle! -/
theorem discrete_secant_quad_mgf_bound {Ω : Type} (μ : LinExpect Ω)
    (X : Ω → Rat) (kOf : Ω → Nat) (M : Nat) (hM : 1 ≤ M) (r : Rat)
    (hr0 : 0 < r) (hr1 : r < 1)
    (hE1 : μ.E X = 1) (hE2 : μ.E (fun ω => X ω * X ω) ≤ 3)
    (hbracket : ∀ ω, (kOf ω : Rat) * (1 / (M : Rat)) ≤ X ω ∧
      X ω ≤ ((kOf ω + 1 : Nat) : Rat) * (1 / (M : Rat))) :
    μ.E (fun ω => ratPow r (kOf ω + 1)) ≤
      (2 + ratPow r (3 * M)) / 3 + 1 / (36 * ((M : Rat) * (M : Rat))) := by
  let h : Rat := 1 / (M : Rat)
  have hMpos : (0 : Rat) < (M : Rat) := Rat.natCast_pos.mpr (by omega)
  have hhPos : 0 < h := by unfold h; rw [Rat.div_def, Rat.one_mul]; exact Rat.inv_pos.mpr hMpos
  obtain ⟨hCpos, hCle⟩ := secantC_bounds hM hr0 hr1
  have hpt : ∀ ω, ratPow r (kOf ω + 1) ≤ secantQ0 M r (X ω) + secantC M r * (h * h) / 4 := by
    intro ω
    obtain ⟨hlo, hhi⟩ := hbracket ω
    let u : Rat := (kOf ω : Rat) * h
    let v : Rat := ((kOf ω + 1 : Nat) : Rat) * h
    have hvEq : v = u + h := by
      unfold u v; rw [Rat.natCast_add, Rat.natCast_ofNat, Rat.add_mul, Rat.one_mul]
    let t : Rat := (X ω - u) / h
    have ht0 : 0 ≤ t := Rat.mul_nonneg (by grind only) (Rat.le_of_lt (Rat.inv_pos.mpr hhPos))
    have ht1 : t ≤ 1 := by
      have hsub : X ω - u ≤ h := by grind only
      have hmul := Rat.mul_le_mul_of_nonneg_right hsub (Rat.le_of_lt (Rat.inv_pos.mpr hhPos))
      rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt hhPos)] at hmul
      exact hmul
    have hxEq : X ω = (1 - t) * u + t * (u + h) := by
      unfold t
      have hth : ((X ω - u) / h) * h = X ω - u := Rat.div_mul_cancel (Rat.ne_of_gt hhPos)
      grind only
    have hchord :
        secantQ0 M r (X ω) =
        (1 - t) * secantQ0 M r u + t * secantQ0 M r (u + h) -
          secantC M r * (t * (1 - t)) * (h * h) := by
      rw [hxEq]; unfold secantQ0; grind only
    have htprod : t * (1 - t) ≤ 1 / 4 := by
      have hsq : 0 ≤ (2 * t - 1) * (2 * t - 1) := rat_sq_nonneg _
      grind only
    have hqu : ratPow r (kOf ω + 1) ≤ secantQ0 M r u :=
      Rat.le_trans (ratPow_antitone_exp (Rat.le_of_lt hr0) (Rat.le_of_lt hr1) (Nat.le_succ _))
        (secantQ0_ge_pow hM hr0 hr1 (kOf ω))
    have hqv : ratPow r (kOf ω + 1) ≤ secantQ0 M r (u + h) := by
      rw [← hvEq]; exact secantQ0_ge_pow hM hr0 hr1 (kOf ω + 1)
    have hconv : ratPow r (kOf ω + 1) ≤ (1 - t) * secantQ0 M r u + t * secantQ0 M r (u + h) := by
      have h1 := Rat.mul_le_mul_of_nonneg_left hqu (by grind only : 0 ≤ 1 - t)
      have h2 := Rat.mul_le_mul_of_nonneg_left hqv ht0
      grind only
    have herr : secantC M r * (t * (1 - t)) * (h * h) ≤ secantC M r * (h * h) / 4 := by
      have h1 := Rat.mul_le_mul_of_nonneg_left htprod (Rat.le_of_lt hCpos)
      have h2 := Rat.mul_le_mul_of_nonneg_right h1 (Rat.mul_nonneg (Rat.le_of_lt hhPos) (Rat.le_of_lt hhPos))
      grind only
    rw [hchord]; grind only
  have hE := μ.mono hpt
  have hQexp : μ.E (fun ω => secantQ0 M r (X ω) + secantC M r * (h * h) / 4) =
      (1 + secantB M r * μ.E X + secantC M r * μ.E (fun ω => X ω * X ω)) +
        secantC M r * (h * h) / 4 := by
    have h1 : (fun ω => secantQ0 M r (X ω) + secantC M r * (h * h) / 4) =
        (fun ω => ((1 + secantB M r * X ω) + secantC M r * (X ω * X ω)) +
          secantC M r * (h * h) / 4) := funext fun _ => by unfold secantQ0; rfl
    rw [h1, μ.add, μ.add, μ.add, μ.const, μ.const, μ.smul, μ.smul]
  rw [hQexp, hE1] at hE
  have hCstep : secantC M r * μ.E (fun ω => X ω * X ω) ≤ secantC M r * 3 :=
    Rat.mul_le_mul_of_nonneg_left hE2 (Rat.le_of_lt hCpos)
  have h1B3C : 1 + secantB M r * 1 + secantC M r * 3 = (2 + ratPow r (3 * M)) / 3 := by
    unfold secantB; grind only
  have hepsLe : secantC M r * (h * h) / 4 ≤ 1 / (36 * ((M : Rat) * (M : Rat))) := by
    have hhSq : h * h = 1 / ((M : Rat) * (M : Rat)) := by
      unfold h
      have hMne : (M : Rat) ≠ 0 := Rat.ne_of_gt hMpos
      have hM2pos : 0 < (M : Rat) * (M : Rat) := Rat.mul_pos hMpos hMpos
      have hM2ne : (M : Rat) * (M : Rat) ≠ 0 := Rat.ne_of_gt hM2pos
      have hmul : ((1 / (M : Rat)) * (1 / (M : Rat))) * ((M : Rat) * (M : Rat)) =
          (1 / ((M : Rat) * (M : Rat))) * ((M : Rat) * (M : Rat)) := by
        rw [Rat.div_mul_cancel hM2ne]
        calc
          ((1 / (M : Rat)) * (1 / (M : Rat))) * ((M : Rat) * (M : Rat))
            = ((1 / (M : Rat)) * (M : Rat)) * ((1 / (M : Rat)) * (M : Rat)) := by grind only
          _ = 1 * 1 := by rw [Rat.div_mul_cancel hMne]
          _ = 1 := Rat.one_mul 1
      exact Rat.le_antisymm
        (Rat.le_of_mul_le_mul_right (by rw [hmul]; exact Rat.le_refl) hM2pos)
        (Rat.le_of_mul_le_mul_right (by rw [hmul]; exact Rat.le_refl) hM2pos)
    have h1 := Rat.mul_le_mul_of_nonneg_right hCle
      (Rat.mul_nonneg (Rat.le_of_lt hhPos) (Rat.le_of_lt hhPos))
    rw [hhSq] at h1
    have h1d : secantC M r * (h * h) / 4 ≤ (1 / 9 : Rat) * (1 / ((M : Rat) * (M : Rat))) / 4 := by
      have h4 := Rat.mul_le_mul_of_nonneg_right h1 (by grind only : (0 : Rat) ≤ 1 / 4)
      rw [← hhSq] at h4
      have hl : secantC M r * (h * h) / 4 = secantC M r * (h * h) * (1 / 4) := by grind only
      have hr : (1 / 9 : Rat) * (1 / ((M : Rat) * (M : Rat))) / 4 =
          (1 / 9 : Rat) * (h * h) * (1 / 4) := by rw [hhSq]; grind only
      rw [hl, hr]; exact h4
    have h2 : (1 / 9 : Rat) * (1 / ((M : Rat) * (M : Rat))) / 4 =
        1 / (36 * ((M : Rat) * (M : Rat))) := by
      have hm2ne : (M : Rat) * (M : Rat) ≠ 0 := Rat.ne_of_gt (Rat.mul_pos hMpos hMpos)
      have hpos36 : 0 < 36 * ((M : Rat) * (M : Rat)) :=
        Rat.mul_pos (by grind only) (Rat.mul_pos hMpos hMpos)
      have h36 : 36 * ((M : Rat) * (M : Rat)) ≠ 0 := Rat.ne_of_gt hpos36
      have hmul : ((1 / 9 : Rat) * (1 / ((M : Rat) * (M : Rat))) / 4) * (36 * ((M : Rat) * (M : Rat))) =
          (1 / (36 * ((M : Rat) * (M : Rat)))) * (36 * ((M : Rat) * (M : Rat))) := by
        rw [Rat.div_mul_cancel h36]
        have : ((1 / 9 : Rat) * (1 / ((M : Rat) * (M : Rat))) / 4) * (36 * ((M : Rat) * (M : Rat))) =
            (1 / ((M : Rat) * (M : Rat))) * ((M : Rat) * (M : Rat)) := by grind only
        rw [this, Rat.div_mul_cancel hm2ne]
      exact Rat.le_antisymm
        (Rat.le_of_mul_le_mul_right (by rw [hmul]; exact Rat.le_refl) hpos36)
        (Rat.le_of_mul_le_mul_right (by rw [hmul]; exact Rat.le_refl) hpos36)
    exact Rat.le_trans h1d (by rw [h2]; exact Rat.le_refl)
  grind only

/-! ### Power inequalities for the 256-row estimates -/

private theorem pz_256_pow_lt_two_neg_144 :
    ratPow (2773 / 4096 : Rat) 256 < 1 / ((2 ^ 144 : Nat) : Rat) := by
  have h16 : ratPow (2773 / 4096 : Rat) 16 < 1 / ((2 ^ 9 : Nat) : Rat) := by decide +kernel
  have hpow := ratPow_strict_mono_base (ratPow_nonneg (by grind only) 16) h16 (n := 16) (by decide)
  rw [← ratPow_mul] at hpow
  have h256 : 16 * 16 = 256 := by decide
  rw [h256] at hpow
  rw [ratPow_div_distrib (x := 1), ratPow_natCast] at hpow
  have h1 : ratPow (1 : Rat) 16 = 1 := by decide +kernel
  rw [h1, ← Nat.pow_mul] at hpow
  exact hpow

private theorem secant_256_pow_lt_two_neg_140 :
    let r : Rat := 509 / 512
    let mu : Rat := (2 + ratPow r (3 * 256)) / 3 + 1 / (36 * ((256 : Rat) * (256 : Rat)))
    ratPow mu 256 / ratPow r (511 + 256) < 1 / ((2 ^ 140 : Nat) : Rat) := by
  intro r mu
  have hr16 : ratPow r 16 ≤ (911 / 1000 : Rat) := by decide +kernel
  have hr96 : ratPow r 96 ≤ (572 / 1000 : Rat) := by
    have h6 := ratPow_mono_base (ratPow_nonneg (by grind only) 16) hr16 6
    rw [← ratPow_mul] at h6
    have hnum : ratPow (911 / 1000 : Rat) 6 ≤ (572 / 1000 : Rat) := by decide +kernel
    exact Rat.le_trans h6 hnum
  have hr768 : ratPow r (3 * 256) ≤ (12 / 1000 : Rat) := by
    have h8 := ratPow_mono_base (ratPow_nonneg (by grind only) 96) hr96 8
    rw [← ratPow_mul] at h8
    have hnum : ratPow (572 / 1000 : Rat) 8 ≤ (12 / 1000 : Rat) := by decide +kernel
    exact Rat.le_trans h8 hnum
  have hmuLe : mu ≤ (671 / 1000 : Rat) := by
    have hnum : (2 + (12 / 1000 : Rat)) / 3 + 1 / (36 * ((256 : Rat) * (256 : Rat))) ≤
        (671 / 1000 : Rat) := by decide +kernel
    unfold mu; grind only
  have hmuNN : 0 ≤ mu := by
    unfold mu
    have h1 := ratPow_nonneg (by grind only : (0 : Rat) ≤ r) (3 * 256)
    have h2 : (0 : Rat) ≤ 1 / (36 * ((256 : Rat) * (256 : Rat))) := by grind only
    grind only
  have hrPos : 0 < r := by grind only
  have hrLe1 : r ≤ 1 := by grind only
  have hsplit : ratPow mu 256 / ratPow r (511 + 256) = r * ratPow (mu / ratPow r 3) 256 := by
    rw [ratPow_div_distrib (x := mu), ← ratPow_mul]
    have h768 : ratPow r (3 * 256) = ratPow r (511 + 256) * r := by
      have h1 : 3 * 256 = (511 + 256) + 1 := by decide
      rw [h1, ratPow_add, show ratPow r 1 = r by simp [ratPow]]
    rw [h768]
    have h767pos : 0 < ratPow r (511 + 256) := ratPow_pos hrPos _
    have h767ne : ratPow r (511 + 256) ≠ 0 := Rat.ne_of_gt h767pos
    have hprodPos : 0 < ratPow r (511 + 256) * r := Rat.mul_pos h767pos hrPos
    have hprodNe : ratPow r (511 + 256) * r ≠ 0 := Rat.ne_of_gt hprodPos
    have heq : (ratPow mu 256 / ratPow r (511 + 256)) * (ratPow r (511 + 256) * r) =
        (r * (ratPow mu 256 / (ratPow r (511 + 256) * r))) * (ratPow r (511 + 256) * r) := by
      rw [Rat.mul_assoc r, Rat.div_mul_cancel hprodNe]
      have : (ratPow mu 256 / ratPow r (511 + 256)) * (ratPow r (511 + 256) * r) =
          ((ratPow mu 256 / ratPow r (511 + 256)) * ratPow r (511 + 256)) * r := by grind only
      rw [this, Rat.div_mul_cancel h767ne]; grind only
    exact Rat.le_antisymm
      (Rat.le_of_mul_le_mul_right (by rw [heq]; exact Rat.le_refl) hprodPos)
      (Rat.le_of_mul_le_mul_right (by rw [heq]; exact Rat.le_refl) hprodPos)
  rw [hsplit]
  have hratio : mu / ratPow r 3 ≤ (683 / 1000 : Rat) := by
    have h1 := Rat.mul_le_mul_of_nonneg_right hmuLe (Rat.le_of_lt (Rat.inv_pos.mpr (ratPow_pos hrPos 3)))
    rw [← Rat.div_def] at h1
    have hnum : (671 / 1000 : Rat) / ratPow r 3 ≤ (683 / 1000 : Rat) := by decide +kernel
    exact Rat.le_trans h1 hnum
  have hratioNN : 0 ≤ mu / ratPow r 3 :=
    Rat.mul_nonneg hmuNN (Rat.le_of_lt (Rat.inv_pos.mpr (ratPow_pos hrPos 3)))
  have hpowLe : ratPow (mu / ratPow r 3) 256 ≤ ratPow (683 / 1000 : Rat) 256 :=
    ratPow_mono_base hratioNN hratio 256
  have hrMul : r * ratPow (mu / ratPow r 3) 256 ≤ ratPow (683 / 1000 : Rat) 256 := by
    have h1 := Rat.mul_le_mul_of_nonneg_right hrLe1 (ratPow_nonneg hratioNN 256)
    rw [Rat.one_mul] at h1
    exact Rat.le_trans h1 hpowLe
  have h8 : ratPow (683 / 1000 : Rat) 8 ≤ (474 / 10000 : Rat) := by decide +kernel
  have h64 : ratPow (683 / 1000 : Rat) 64 < 1 / ((2 ^ 35 : Nat) : Rat) := by
    have hm := ratPow_mono_base (ratPow_nonneg (by grind only) 8) h8 8
    rw [← ratPow_mul] at hm
    have hnum : ratPow (474 / 10000 : Rat) 8 < 1 / ((2 ^ 35 : Nat) : Rat) := by decide +kernel
    exact rat_lt_of_le_of_lt hm hnum
  have h256 := ratPow_strict_mono_base (ratPow_nonneg (by grind only) 64) h64 (n := 4) (by decide)
  rw [← ratPow_mul, ratPow_div_distrib (x := 1), ratPow_natCast] at h256
  have h1 : ratPow (1 : Rat) 4 = 1 := by decide +kernel
  rw [h1, ← Nat.pow_mul] at h256
  exact rat_lt_of_le_of_lt hrMul h256

private theorem projNorm2Sq_eq_zero_of_all_below {M : Nat} (w : Fin M → Int)
    (thr : Rat) {R : Nat} (J : Fin R → Fin M → Int) :
    (∀ r : Fin R, (dotFin w (J r) : Rat) * (dotFin w (J r) : Rat) < thr) ∨
      thr ≤ (projNorm2Sq w J : Rat) := by
  induction R with
  | zero => left; intro r; exact Fin.elim0 r
  | succ R ih =>
    by_cases h0 : thr ≤ (dotFin w (J 0) : Rat) * (dotFin w (J 0) : Rat)
    · right
      rw [projNorm2Sq, Rat.natCast_add, int_natAbs_sq_cast_rat]
      have hnn : (0 : Rat) ≤ (projNorm2Sq w (fun r => J r.succ) : Rat) := Rat.natCast_nonneg
      grind only
    · rcases ih (fun r => J r.succ) with hall | hge
      · left
        intro r
        cases r using Fin.cases with
        | zero => grind only
        | succ j => exact hall j
      · right
        rw [projNorm2Sq, Rat.natCast_add]
        have hnn : (0 : Rat) ≤ (((dotFin w (J 0)).natAbs * (dotFin w (J 0)).natAbs : Nat) : Rat) :=
          Rat.natCast_nonneg
        grind only

/-- **CLT-Free Exponential Lower-Tail Anti-Concentration across `R = 256` Rows
(`bin1_256_clt_free_lower_tail`)**:
For ANY dimension `M : Nat` and ANY nonzero integer vector `w : Fin M → Int`, across
`R = 256` independent `Bin1` (and Rademacher) rows:
1. **Elementary Paley–Zygmund (`θ = 1/64`)**:
   - `Bin1`: `Pr[‖J w‖₂² < (1/128) ‖w‖₂²] ≤ (2773 / 4096)^256 < 2^{-144}`,
   - Rademacher: `Pr[‖J w‖₂² < (1/64) ‖w‖₂²] ≤ (2773 / 4096)^256 < 2^{-144}`.
2. **Pure-Rational Discrete-Secant MGF (`M_grid = 256, r = 509/512`)**:
   - `Bin1`: `Pr[‖J w‖₂² < ‖w‖₂²] < 2^{-140}`,
   - Rademacher: `Pr[‖J w‖₂² < 2 ‖w‖₂²] < 2^{-140}`. -/
theorem bin1_256_clt_free_lower_tail {M : Nat} (w : Fin M → Int) (hnz : ∃ i, w i ≠ 0) :
    (iidExpect (bin1Expect M) 256).E (fun J =>
      if (projNorm2Sq w (fun r i => bin1Val (J r i)) : Rat) < (1 / 128 : Rat) * (norm2Sq w : Rat)
      then 1 else 0) < 1 / ((2 ^ 144 : Nat) : Rat) ∧
    (iidExpect (radExpect M) 256).E (fun J =>
      if (projNorm2Sq w (fun r i => radSign (J r i)) : Rat) < (1 / 64 : Rat) * (norm2Sq w : Rat)
      then 1 else 0) < 1 / ((2 ^ 144 : Nat) : Rat) ∧
    (iidExpect (bin1Expect M) 256).E (fun J =>
      if projNorm2Sq w (fun r i => bin1Val (J r i)) < norm2Sq w
      then 1 else 0) < 1 / ((2 ^ 140 : Nat) : Rat) ∧
    (iidExpect (radExpect M) 256).E (fun J =>
      if projNorm2Sq w (fun r i => radSign (J r i)) < 2 * norm2Sq w
      then 1 else 0) < 1 / ((2 ^ 140 : Nat) : Rat) := by
  have hDpos : 0 < norm2Sq w := norm2Sq_pos_of_nonzero w hnz
  have hDposR : (0 : Rat) < (norm2Sq w : Rat) := Rat.natCast_pos.mpr hDpos
  -- Part 1a: Bin1 Paley-Zygmund at θ = 1/64
  have h1a :
      (iidExpect (bin1Expect M) 256).E (fun J =>
        if (projNorm2Sq w (fun r i => bin1Val (J r i)) : Rat) < (1 / 128 : Rat) * (norm2Sq w : Rat)
        then 1 else 0) < 1 / ((2 ^ 144 : Nat) : Rat) := by
    let good : (Fin M → Fin 4) → Bool := fun s =>
      decide ((1 / 128 : Rat) * (norm2Sq w : Rat) ≤
        (dotFin w (fun i => bin1Val (s i)) : Rat) * (dotFin w (fun i => bin1Val (s i)) : Rat))
    have hp := bin1_paley_zygmund_row w hnz (1 / 64 : Rat) (by grind only) (by grind only)
    have hpeq : ((1 - (1 / 64 : Rat)) * (1 - (1 / 64 : Rat))) / 3 = (1323 / 4096 : Rat) := by grind only
    have hth : ((1 / 64 : Rat) / 2) = (1 / 128 : Rat) := by grind only
    rw [hpeq, hth] at hp
    have hpBool : (1323 / 4096 : Rat) ≤ (bin1Expect M).E (fun r => if good r then 1 else 0) := by
      have heq : (fun r => if good r then (1 : Rat) else 0) =
          (fun r => if (1 / 128 : Rat) * (norm2Sq w : Rat) ≤
            (dotFin w (fun i => bin1Val (r i)) : Rat) * (dotFin w (fun i => bin1Val (r i)) : Rat)
            then 1 else 0) := by
        funext r; dsimp only [good]
        by_cases h : (1 / 128 : Rat) * (norm2Sq w : Rat) ≤
          (dotFin w (fun i => bin1Val (r i)) : Rat) * (dotFin w (fun i => bin1Val (r i)) : Rat) <;>
          simp [h]
      rw [heq]; exact hp
    have hch := (binomial_chernoff_lower_tail (bin1Expect M) good (1323 / 4096) hpBool 256).2
    have hsub : 1 - (1323 / 4096 : Rat) = (2773 / 4096 : Rat) := by grind only
    rw [hsub] at hch
    have hle : (iidExpect (bin1Expect M) 256).E (fun J =>
        if (projNorm2Sq w (fun r i => bin1Val (J r i)) : Rat) < (1 / 128 : Rat) * (norm2Sq w : Rat)
        then 1 else 0) ≤
        (iidExpect (bin1Expect M) 256).E (fun J => if countGood good J = 0 then 1 else 0) := by
      apply (iidExpect (bin1Expect M) 256).mono
      intro J
      by_cases hlt : (projNorm2Sq w (fun r i => bin1Val (J r i)) : Rat) < (1 / 128 : Rat) * (norm2Sq w : Rat)
      · have hcount0 : countGood good J = 0 := by
          have hall : ∀ r : Fin 256, good (J r) = false := by
            rcases projNorm2Sq_eq_zero_of_all_below w ((1 / 128 : Rat) * (norm2Sq w : Rat))
              (fun r i => bin1Val (J r i)) with h | hge
            · intro r; dsimp only [good]; exact _root_.decide_eq_false (by have := h r; grind only)
            · grind only
          have aux : ∀ {n : Nat} (K : Fin n → (Fin M → Fin 4)),
              (∀ r, good (K r) = false) → countGood good K = 0 := by
            intro n; induction n with
            | zero => intros; rfl
            | succ n ihn =>
              intro K hK
              rw [countGood, hK 0, ihn (fun r => K r.succ) (fun r => hK r.succ)]
              rfl
          exact aux J hall
        simp [hlt, hcount0]
      · simp only [hlt, ↓reduceIte]; split <;> grind only
    exact rat_lt_of_le_of_lt (Rat.le_trans hle hch) pz_256_pow_lt_two_neg_144
  -- Part 1b: Rademacher Paley-Zygmund at θ = 1/64
  have h1b :
      (iidExpect (radExpect M) 256).E (fun J =>
        if (projNorm2Sq w (fun r i => radSign (J r i)) : Rat) < (1 / 64 : Rat) * (norm2Sq w : Rat)
        then 1 else 0) < 1 / ((2 ^ 144 : Nat) : Rat) := by
    let good : (Fin M → Bool) → Bool := fun s =>
      decide ((1 / 64 : Rat) * (norm2Sq w : Rat) ≤
        (dotFin w (fun i => radSign (s i)) : Rat) * (dotFin w (fun i => radSign (s i)) : Rat))
    have hp := rademacher_paley_zygmund_row w hnz (1 / 64 : Rat) (by grind only) (by grind only)
    have hpeq : ((1 - (1 / 64 : Rat)) * (1 - (1 / 64 : Rat))) / 3 = (1323 / 4096 : Rat) := by grind only
    rw [hpeq] at hp
    have hpBool : (1323 / 4096 : Rat) ≤ (radExpect M).E (fun r => if good r then 1 else 0) := by
      have heq : (fun r => if good r then (1 : Rat) else 0) =
          (fun r => if (1 / 64 : Rat) * (norm2Sq w : Rat) ≤
            (dotFin w (fun i => radSign (r i)) : Rat) * (dotFin w (fun i => radSign (r i)) : Rat)
            then 1 else 0) := by
        funext r; dsimp only [good]
        by_cases h : (1 / 64 : Rat) * (norm2Sq w : Rat) ≤
          (dotFin w (fun i => radSign (r i)) : Rat) * (dotFin w (fun i => radSign (r i)) : Rat) <;>
          simp [h]
      rw [heq]; exact hp
    have hch := (binomial_chernoff_lower_tail (radExpect M) good (1323 / 4096) hpBool 256).2
    have hsub : 1 - (1323 / 4096 : Rat) = (2773 / 4096 : Rat) := by grind only
    rw [hsub] at hch
    have hle : (iidExpect (radExpect M) 256).E (fun J =>
        if (projNorm2Sq w (fun r i => radSign (J r i)) : Rat) < (1 / 64 : Rat) * (norm2Sq w : Rat)
        then 1 else 0) ≤
        (iidExpect (radExpect M) 256).E (fun J => if countGood good J = 0 then 1 else 0) := by
      apply (iidExpect (radExpect M) 256).mono
      intro J
      by_cases hlt : (projNorm2Sq w (fun r i => radSign (J r i)) : Rat) < (1 / 64 : Rat) * (norm2Sq w : Rat)
      · have hcount0 : countGood good J = 0 := by
          have hall : ∀ r : Fin 256, good (J r) = false := by
            rcases projNorm2Sq_eq_zero_of_all_below w ((1 / 64 : Rat) * (norm2Sq w : Rat))
              (fun r i => radSign (J r i)) with h | hge
            · intro r; dsimp only [good]; exact _root_.decide_eq_false (by have := h r; grind only)
            · grind only
          have aux : ∀ {n : Nat} (K : Fin n → (Fin M → Bool)),
              (∀ r, good (K r) = false) → countGood good K = 0 := by
            intro n; induction n with
            | zero => intros; rfl
            | succ n ihn =>
              intro K hK
              rw [countGood, hK 0, ihn (fun r => K r.succ) (fun r => hK r.succ)]
              rfl
          exact aux J hall
        simp [hlt, hcount0]
      · simp only [hlt, ↓reduceIte]; split <;> grind only
    exact rat_lt_of_le_of_lt (Rat.le_trans hle hch) pz_256_pow_lt_two_neg_144
  -- Helper for Parts 2a & 2b: discrete-secant MGF on any row expectation with `E[X] = 1, E[X^2] ≤ 3`
  have hmgfGen : ∀ {Row : Type} (μ : LinExpect Row) (sqRow : Row → Nat) (scale : Nat),
      0 < scale →
      let X (r : Row) : Rat := ((scale * sqRow r : Nat) : Rat) / (norm2Sq w : Rat)
      μ.E X = 1 →
      μ.E (fun r => X r * X r) ≤ 3 →
      (iidExpect μ 256).E (fun J =>
        if scale * sumFinNat sqRow J < 2 * norm2Sq w then 1 else 0) <
        1 / ((2 ^ 140 : Nat) : Rat) := by
    intro Row μ sqRow scale _hscale X hE1 hE2
    let r : Rat := 509 / 512
    have hr0 : 0 < r := by grind only
    have hr1 : r < 1 := by grind only
    let kOf (row : Row) : Nat := (256 * (scale * sqRow row)) / norm2Sq w
    have hbracket : ∀ row, (kOf row : Rat) * (1 / (256 : Rat)) ≤ X row ∧
        X row ≤ ((kOf row + 1 : Nat) : Rat) * (1 / (256 : Rat)) := by
      intro row
      have hloN : kOf row * norm2Sq w ≤ 256 * (scale * sqRow row) := Nat.div_mul_le_self _ _
      have hhiN : 256 * (scale * sqRow row) < (kOf row + 1) * norm2Sq w := by
        have h := Nat.lt_div_mul_add (a := 256 * (scale * sqRow row)) hDpos
        rw [Nat.add_mul, Nat.one_mul]; exact h
      have hloR : ((kOf row : Rat) * (norm2Sq w : Rat)) ≤ 256 * ((scale * sqRow row : Nat) : Rat) := by
        have := Rat.natCast_le_natCast.mpr hloN
        simpa [Rat.natCast_mul] using this
      have hhiR : 256 * ((scale * sqRow row : Nat) : Rat) ≤ ((kOf row + 1 : Nat) : Rat) * (norm2Sq w : Rat) := by
        have := Rat.natCast_le_natCast.mpr (Nat.le_of_lt hhiN)
        simpa [Rat.natCast_mul] using this
      have h256D : (0 : Rat) < 256 * (norm2Sq w : Rat) := Rat.mul_pos (by grind only) hDposR
      have hinv := Rat.le_of_lt (Rat.inv_pos.mpr h256D)
      have h1 := Rat.mul_le_mul_of_nonneg_right hloR hinv
      have h2 := Rat.mul_le_mul_of_nonneg_right hhiR hinv
      have hDne : (norm2Sq w : Rat) ≠ 0 := Rat.ne_of_gt hDposR
      have h256ne : (256 : Rat) ≠ 0 := by grind only
      have hinvSplit : (256 * (norm2Sq w : Rat))⁻¹ = (256 : Rat)⁻¹ * (norm2Sq w : Rat)⁻¹ := by grind only
      rw [hinvSplit] at h1 h2
      have hsimpL : (kOf row : Rat) * (norm2Sq w : Rat) * ((256 : Rat)⁻¹ * (norm2Sq w : Rat)⁻¹) =
          (kOf row : Rat) * (1 / (256 : Rat)) := by
        rw [Rat.div_def]
        calc
          (kOf row : Rat) * (norm2Sq w : Rat) * ((256 : Rat)⁻¹ * (norm2Sq w : Rat)⁻¹)
            = (kOf row : Rat) * (256 : Rat)⁻¹ * ((norm2Sq w : Rat) * (norm2Sq w : Rat)⁻¹) := by grind only
          _ = (kOf row : Rat) * (256 : Rat)⁻¹ * 1 := by rw [Rat.mul_inv_cancel _ hDne]
          _ = (kOf row : Rat) * (1 * (256 : Rat)⁻¹) := by grind only
      have hsimpM : 256 * ((scale * sqRow row : Nat) : Rat) * ((256 : Rat)⁻¹ * (norm2Sq w : Rat)⁻¹) =
          X row := by
        unfold X; rw [Rat.div_def]
        calc
          256 * ((scale * sqRow row : Nat) : Rat) * ((256 : Rat)⁻¹ * (norm2Sq w : Rat)⁻¹)
            = (256 * (256 : Rat)⁻¹) * (((scale * sqRow row : Nat) : Rat) * (norm2Sq w : Rat)⁻¹) := by grind only
          _ = 1 * (((scale * sqRow row : Nat) : Rat) * (norm2Sq w : Rat)⁻¹) := by rw [Rat.mul_inv_cancel _ h256ne]
          _ = ((scale * sqRow row : Nat) : Rat) * (norm2Sq w : Rat)⁻¹ := Rat.one_mul _
      have hsimpR : ((kOf row + 1 : Nat) : Rat) * (norm2Sq w : Rat) * ((256 : Rat)⁻¹ * (norm2Sq w : Rat)⁻¹) =
          ((kOf row + 1 : Nat) : Rat) * (1 / (256 : Rat)) := by
        rw [Rat.div_def]
        calc
          ((kOf row + 1 : Nat) : Rat) * (norm2Sq w : Rat) * ((256 : Rat)⁻¹ * (norm2Sq w : Rat)⁻¹)
            = ((kOf row + 1 : Nat) : Rat) * (256 : Rat)⁻¹ * ((norm2Sq w : Rat) * (norm2Sq w : Rat)⁻¹) := by grind only
          _ = ((kOf row + 1 : Nat) : Rat) * (256 : Rat)⁻¹ * 1 := by rw [Rat.mul_inv_cancel _ hDne]
          _ = ((kOf row + 1 : Nat) : Rat) * (1 * (256 : Rat)⁻¹) := by grind only
      rw [hsimpL, hsimpM] at h1
      rw [hsimpM, hsimpR] at h2
      exact ⟨h1, h2⟩
    have hrow := discrete_secant_quad_mgf_bound μ X kOf 256 (by decide) r hr0 hr1 hE1 hE2 hbracket
    have hsumPlus : ∀ {n : Nat} (J : Fin n → Row),
        sumFinNat (fun row => kOf row + 1) J = sumFinNat kOf J + n := by
      intro n; induction n with
      | zero => intros; rfl
      | succ n ihn =>
        intro J; rw [sumFinNat, sumFinNat, ihn (fun i => J i.succ)]; omega
    have hsumBound : ∀ {n : Nat} (J : Fin n → Row),
        sumFinNat kOf J * norm2Sq w ≤ 256 * (scale * sumFinNat sqRow J) := by
      intro n; induction n with
      | zero => intros; simp [sumFinNat]
      | succ n ihn =>
        intro J
        rw [sumFinNat, sumFinNat, Nat.add_mul, Nat.mul_add, Nat.mul_add]
        have h0 : kOf (J 0) * norm2Sq w ≤ 256 * (scale * sqRow (J 0)) := Nat.div_mul_le_self _ _
        have hrest := ihn (fun i => J i.succ)
        omega
    have hpt : ∀ J : Fin 256 → Row,
        ratPow r (511 + 256) * (if scale * sumFinNat sqRow J < 2 * norm2Sq w then (1 : Rat) else 0) ≤
          prodFin (fun row => ratPow r (kOf row + 1)) J := by
      intro J
      rw [← ratPow_sumFinNat (fun row => kOf row + 1) r J, hsumPlus J]
      split
      next hlt =>
        rw [Rat.mul_one]
        have hkle : sumFinNat kOf J ≤ 511 := by
          have hb := hsumBound J
          have h512 : 256 * (scale * sumFinNat sqRow J) < 512 * norm2Sq w := by omega
          have hlt2 : sumFinNat kOf J * norm2Sq w < 512 * norm2Sq w := Nat.lt_of_le_of_lt hb h512
          have hltK : sumFinNat kOf J < 512 := Nat.lt_of_mul_lt_mul_right hlt2
          omega
        exact ratPow_antitone_exp (Rat.le_of_lt hr0) (Rat.le_of_lt hr1) (by omega)
      next =>
        rw [Rat.mul_zero]
        exact ratPow_nonneg (Rat.le_of_lt hr0) _
    have hE := (iidExpect μ 256).mono hpt
    rw [(iidExpect μ 256).smul, iidExpect_prod] at hE
    have hrowNN : 0 ≤ μ.E (fun row => ratPow r (kOf row + 1)) :=
      μ.nonneg fun row => ratPow_nonneg (Rat.le_of_lt hr0) _
    have hpow := ratPow_mono_base hrowNN hrow 256
    have hcomb := Rat.le_trans hE hpow
    have hdenPos : 0 < ratPow r (511 + 256) := ratPow_pos hr0 _
    have hdiv := Rat.mul_le_mul_of_nonneg_right hcomb (Rat.le_of_lt (Rat.inv_pos.mpr hdenPos))
    have hlhs : (ratPow r (511 + 256) * (iidExpect μ 256).E
        (fun J => if scale * sumFinNat sqRow J < 2 * norm2Sq w then 1 else 0)) *
        (ratPow r (511 + 256))⁻¹ =
        (iidExpect μ 256).E (fun J => if scale * sumFinNat sqRow J < 2 * norm2Sq w then 1 else 0) := by
      rw [Rat.mul_comm (ratPow r (511 + 256)), Rat.mul_assoc,
          Rat.mul_inv_cancel _ (Rat.ne_of_gt hdenPos), Rat.mul_one]
    rw [hlhs, ← Rat.div_def] at hdiv
    exact rat_lt_of_le_of_lt hdiv secant_256_pow_lt_two_neg_140
  -- Part 2a: Bin1 (`scale = 2`, so `2 * projNorm2Sq < 2 * norm2Sq ↔ projNorm2Sq < norm2Sq`)
  have h2a :
      (iidExpect (bin1Expect M) 256).E (fun J =>
        if projNorm2Sq w (fun r i => bin1Val (J r i)) < norm2Sq w then 1 else 0) <
        1 / ((2 ^ 140 : Nat) : Rat) := by
    let sqRow (s : Fin M → Fin 4) : Nat :=
      (dotFin w (fun i => bin1Val (s i))).natAbs * (dotFin w (fun i => bin1Val (s i))).natAbs
    have hsumEq : ∀ {n : Nat} (J : Fin n → (Fin M → Fin 4)),
        sumFinNat sqRow J = projNorm2Sq w (fun r i => bin1Val (J r i)) := by
      intro n; induction n with
      | zero => intros; rfl
      | succ n ihn => intro J; rw [sumFinNat, projNorm2Sq, ihn (fun r => J r.succ)]
    obtain ⟨h2, _, h4⟩ := bin1_fourth_moment_exact w
    have hDne : (norm2Sq w : Rat) ≠ 0 := Rat.ne_of_gt hDposR
    have hXeq : (fun s : Fin M → Fin 4 => ((2 * sqRow s : Nat) : Rat) / (norm2Sq w : Rat)) =
        (fun s => (2 / (norm2Sq w : Rat)) *
          ((dotFin w (fun i => bin1Val (s i)) : Rat) * (dotFin w (fun i => bin1Val (s i)) : Rat))) := by
      funext s; dsimp only [sqRow]
      rw [Rat.natCast_mul, int_natAbs_sq_cast_rat, Rat.div_def, Rat.div_def]
      grind only
    have hE1 : (bin1Expect M).E (fun s => ((2 * sqRow s : Nat) : Rat) / (norm2Sq w : Rat)) = 1 := by
      rw [hXeq, (bin1Expect M).smul, h2, Rat.div_def]
      calc
        2 * (norm2Sq w : Rat)⁻¹ * ((1 / 2 : Rat) * (norm2Sq w : Rat))
          = (2 * (1 / 2 : Rat)) * ((norm2Sq w : Rat) * (norm2Sq w : Rat)⁻¹) := by grind only
        _ = 1 * 1 := by rw [Rat.mul_inv_cancel _ hDne]; grind only
        _ = 1 := Rat.one_mul 1
    have hE2 : (bin1Expect M).E (fun s =>
        (((2 * sqRow s : Nat) : Rat) / (norm2Sq w : Rat)) *
        (((2 * sqRow s : Nat) : Rat) / (norm2Sq w : Rat))) ≤ 3 := by
      have hsq : (fun s : Fin M → Fin 4 =>
          (((2 * sqRow s : Nat) : Rat) / (norm2Sq w : Rat)) *
          (((2 * sqRow s : Nat) : Rat) / (norm2Sq w : Rat))) =
          (fun s => (4 / ((norm2Sq w : Rat) * (norm2Sq w : Rat))) *
            (((dotFin w (fun i => bin1Val (s i)) : Rat) * (dotFin w (fun i => bin1Val (s i)) : Rat)) *
             ((dotFin w (fun i => bin1Val (s i)) : Rat) * (dotFin w (fun i => bin1Val (s i)) : Rat)))) := by
        funext s; rw [congrFun hXeq s, Rat.div_def, Rat.div_def]
        have : ((norm2Sq w : Rat) * (norm2Sq w : Rat))⁻¹ = (norm2Sq w : Rat)⁻¹ * (norm2Sq w : Rat)⁻¹ := by
          grind only
        rw [this]; grind only
      rw [hsq, (bin1Expect M).smul]
      rw [h2] at h4
      have h4' : (bin1Expect M).E (fun s =>
          ((dotFin w (fun i => bin1Val (s i)) : Rat) * (dotFin w (fun i => bin1Val (s i)) : Rat)) *
          ((dotFin w (fun i => bin1Val (s i)) : Rat) * (dotFin w (fun i => bin1Val (s i)) : Rat))) ≤
          (3 / 4 : Rat) * ((norm2Sq w : Rat) * (norm2Sq w : Rat)) := by grind only
      have hfacNN : (0 : Rat) ≤ 4 / ((norm2Sq w : Rat) * (norm2Sq w : Rat)) :=
        Rat.mul_nonneg (by grind only) (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.mul_pos hDposR hDposR)))
      have hmul := Rat.mul_le_mul_of_nonneg_left h4' hfacNN
      have hrhs : (4 / ((norm2Sq w : Rat) * (norm2Sq w : Rat))) *
          ((3 / 4 : Rat) * ((norm2Sq w : Rat) * (norm2Sq w : Rat))) = 3 := by
        rw [Rat.div_def]
        have hne2 : (norm2Sq w : Rat) * (norm2Sq w : Rat) ≠ 0 :=
          Rat.ne_of_gt (Rat.mul_pos hDposR hDposR)
        calc
          4 * ((norm2Sq w : Rat) * (norm2Sq w : Rat))⁻¹ *
              ((3 / 4 : Rat) * ((norm2Sq w : Rat) * (norm2Sq w : Rat)))
            = (4 * (3 / 4 : Rat)) *
              (((norm2Sq w : Rat) * (norm2Sq w : Rat)) * ((norm2Sq w : Rat) * (norm2Sq w : Rat))⁻¹) := by
              grind only
          _ = 3 * 1 := by rw [Rat.mul_inv_cancel _ hne2]; grind only
          _ = 3 := Rat.mul_one 3
      rw [hrhs] at hmul; exact hmul
    have hmain := hmgfGen (bin1Expect M) sqRow 2 (by decide) hE1 hE2
    have hcongr : (fun J : Fin 256 → (Fin M → Fin 4) =>
        if projNorm2Sq w (fun r i => bin1Val (J r i)) < norm2Sq w then (1 : Rat) else 0) =
        (fun J => if 2 * sumFinNat sqRow J < 2 * norm2Sq w then 1 else 0) := by
      funext J; rw [hsumEq J]; by_cases h : projNorm2Sq w (fun r i => bin1Val (J r i)) < norm2Sq w
      · simp [h, show 2 * projNorm2Sq w (fun r i => bin1Val (J r i)) < 2 * norm2Sq w by omega]
      · simp [h, show ¬(2 * projNorm2Sq w (fun r i => bin1Val (J r i)) < 2 * norm2Sq w) by omega]
    rw [hcongr]; exact hmain
  -- Part 2b: Rademacher (`scale = 1`, `projNorm2Sq < 2 * norm2Sq`)
  have h2b :
      (iidExpect (radExpect M) 256).E (fun J =>
        if projNorm2Sq w (fun r i => radSign (J r i)) < 2 * norm2Sq w then 1 else 0) <
        1 / ((2 ^ 140 : Nat) : Rat) := by
    let sqRow (s : Fin M → Bool) : Nat :=
      (dotFin w (fun i => radSign (s i))).natAbs * (dotFin w (fun i => radSign (s i))).natAbs
    have hsumEq : ∀ {n : Nat} (J : Fin n → (Fin M → Bool)),
        sumFinNat sqRow J = projNorm2Sq w (fun r i => radSign (J r i)) := by
      intro n; induction n with
      | zero => intros; rfl
      | succ n ihn => intro J; rw [sumFinNat, projNorm2Sq, ihn (fun r => J r.succ)]
    obtain ⟨h2, _, h4⟩ := rademacher_fourth_moment_exact w
    have hDne : (norm2Sq w : Rat) ≠ 0 := Rat.ne_of_gt hDposR
    have hXeq : (fun s : Fin M → Bool => ((1 * sqRow s : Nat) : Rat) / (norm2Sq w : Rat)) =
        (fun s => (1 / (norm2Sq w : Rat)) *
          ((dotFin w (fun i => radSign (s i)) : Rat) * (dotFin w (fun i => radSign (s i)) : Rat))) := by
      funext s; dsimp only [sqRow]
      rw [Nat.one_mul, int_natAbs_sq_cast_rat, Rat.div_def, Rat.div_def]
      grind only
    have hE1 : (radExpect M).E (fun s => ((1 * sqRow s : Nat) : Rat) / (norm2Sq w : Rat)) = 1 := by
      rw [hXeq, (radExpect M).smul, h2, Rat.div_def, Rat.one_mul, Rat.inv_mul_cancel _ hDne]
    have hE2 : (radExpect M).E (fun s =>
        (((1 * sqRow s : Nat) : Rat) / (norm2Sq w : Rat)) *
        (((1 * sqRow s : Nat) : Rat) / (norm2Sq w : Rat))) ≤ 3 := by
      have hsq : (fun s : Fin M → Bool =>
          (((1 * sqRow s : Nat) : Rat) / (norm2Sq w : Rat)) *
          (((1 * sqRow s : Nat) : Rat) / (norm2Sq w : Rat))) =
          (fun s => (1 / ((norm2Sq w : Rat) * (norm2Sq w : Rat))) *
            (((dotFin w (fun i => radSign (s i)) : Rat) * (dotFin w (fun i => radSign (s i)) : Rat)) *
             ((dotFin w (fun i => radSign (s i)) : Rat) * (dotFin w (fun i => radSign (s i)) : Rat)))) := by
        funext s; rw [congrFun hXeq s, Rat.div_def, Rat.div_def]
        have : ((norm2Sq w : Rat) * (norm2Sq w : Rat))⁻¹ = (norm2Sq w : Rat)⁻¹ * (norm2Sq w : Rat)⁻¹ := by
          grind only
        rw [this]; grind only
      rw [hsq, (radExpect M).smul]
      have hfacNN : (0 : Rat) ≤ 1 / ((norm2Sq w : Rat) * (norm2Sq w : Rat)) :=
        Rat.mul_nonneg (by grind only) (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.mul_pos hDposR hDposR)))
      have hmul := Rat.mul_le_mul_of_nonneg_left h4 hfacNN
      have hrhs : (1 / ((norm2Sq w : Rat) * (norm2Sq w : Rat))) *
          (3 * ((norm2Sq w : Rat) * (norm2Sq w : Rat))) = 3 := by
        rw [Rat.div_def, Rat.one_mul]
        have hne2 : (norm2Sq w : Rat) * (norm2Sq w : Rat) ≠ 0 :=
          Rat.ne_of_gt (Rat.mul_pos hDposR hDposR)
        calc
          ((norm2Sq w : Rat) * (norm2Sq w : Rat))⁻¹ * (3 * ((norm2Sq w : Rat) * (norm2Sq w : Rat)))
            = 3 * (((norm2Sq w : Rat) * (norm2Sq w : Rat)) * ((norm2Sq w : Rat) * (norm2Sq w : Rat))⁻¹) := by
              grind only
          _ = 3 * 1 := by rw [Rat.mul_inv_cancel _ hne2]
          _ = 3 := Rat.mul_one 3
      rw [hrhs] at hmul; exact hmul
    have hmain := hmgfGen (radExpect M) sqRow 1 (by decide) hE1 hE2
    have hcongr : (fun J : Fin 256 → (Fin M → Bool) =>
        if projNorm2Sq w (fun r i => radSign (J r i)) < 2 * norm2Sq w then (1 : Rat) else 0) =
        (fun J => if 1 * sumFinNat sqRow J < 2 * norm2Sq w then 1 else 0) := by
      funext J; rw [hsumEq J, Nat.one_mul]
    rw [hcongr]; exact hmain
  exact ⟨h1a, h1b, h2a, h2b⟩

/-! ### `B4` no-wrap and a conditional consistency radius -/

private theorem dotFin_sq_le_cauchy {M : Nat} (u v : Fin M → Int) :
    (dotFin u v) * (dotFin u v) ≤ (norm2Sq u : Int) * (norm2Sq v : Int) := by
  induction M with
  | zero => simp [dotFin, norm2Sq]
  | succ M ih =>
    let u' : Fin M → Int := fun i => u i.succ
    let v' : Fin M → Int := fun i => v i.succ
    have hprev := ih u' v'
    change (u 0 * v 0 + dotFin u' v') * (u 0 * v 0 + dotFin u' v') ≤
      (((u 0).natAbs * (u 0).natAbs + norm2Sq u' : Nat) : Int) *
      (((v 0).natAbs * (v 0).natAbs + norm2Sq v' : Nat) : Int)
    rw [Int.natCast_add, Int.natCast_add, natAbs_sq_int (u 0), natAbs_sq_int (v 0)]
    have hU : (0 : Int) ≤ (norm2Sq u' : Int) := Int.natCast_nonneg _
    have hV : (0 : Int) ≤ (norm2Sq v' : Int) := Int.natCast_nonneg _
    by_cases hU0 : (norm2Sq u' : Int) = 0
    · have hD0 : dotFin u' v' = 0 := by
        have h1 : dotFin u' v' * dotFin u' v' ≤ 0 := by rw [hU0, Int.zero_mul] at hprev; exact hprev
        have h2 : 0 ≤ dotFin u' v' * dotFin u' v' := mul_self_nonneg _
        have h3 : dotFin u' v' * dotFin u' v' = 0 := by omega
        exact (Int.mul_eq_zero.mp h3).elim id id
      rw [hU0, hD0, Int.add_zero, Int.add_zero]
      have : 0 ≤ (u 0 * u 0) * (norm2Sq v' : Int) := Int.mul_nonneg (mul_self_nonneg _) hV
      grind only
    · have hUpos : (0 : Int) < (norm2Sq u' : Int) := by omega
      have hmul : 0 ≤ (norm2Sq u' : Int) *
          (((u 0 * u 0 + (norm2Sq u' : Int)) * (v 0 * v 0 + (norm2Sq v' : Int))) -
           (u 0 * v 0 + dotFin u' v') * (u 0 * v 0 + dotFin u' v')) := by
        have hsq1 : 0 ≤ (v 0 * (norm2Sq u' : Int) - u 0 * dotFin u' v') *
            (v 0 * (norm2Sq u' : Int) - u 0 * dotFin u' v') := mul_self_nonneg _
        have hsq2 : 0 ≤ (u 0 * u 0 + (norm2Sq u' : Int)) *
            ((norm2Sq u' : Int) * (norm2Sq v' : Int) - dotFin u' v' * dotFin u' v') :=
          Int.mul_nonneg (by have := mul_self_nonneg (u 0); omega) (by omega)
        have hid :
            (norm2Sq u' : Int) *
              (((u 0 * u 0 + (norm2Sq u' : Int)) * (v 0 * v 0 + (norm2Sq v' : Int))) -
               (u 0 * v 0 + dotFin u' v') * (u 0 * v 0 + dotFin u' v')) =
            (v 0 * (norm2Sq u' : Int) - u 0 * dotFin u' v') *
              (v 0 * (norm2Sq u' : Int) - u 0 * dotFin u' v') +
            (u 0 * u 0 + (norm2Sq u' : Int)) *
              ((norm2Sq u' : Int) * (norm2Sq v' : Int) - dotFin u' v' * dotFin u' v') := by
          grind only
        rw [hid]; omega
      have hge := Int.nonneg_of_mul_nonneg_right hmul hUpos
      omega

private theorem norm2Sq_bin1_le_dim {M : Nat} (j : Fin M → Int)
    (hj : ∀ i, (j i).natAbs ≤ 1) : norm2Sq j ≤ M := by
  induction M with
  | zero => exact Nat.le_refl 0
  | succ M ih =>
    rw [norm2Sq]
    have h0 := hj 0
    have hsq : (j 0).natAbs * (j 0).natAbs ≤ 1 := by
      have := Nat.mul_le_mul h0 h0; simpa using this
    have hrest := ih (fun i => j i.succ) (fun i => hj i.succ)
    omega

private theorem norm2Sq_add_le_sq {M : Nat} (u v : Fin M → Int) (A B : Nat)
    (hA : norm2Sq u ≤ A * A) (hB : norm2Sq v ≤ B * B) :
    norm2Sq (fun i => u i + v i) ≤ (A + B) * (A + B) := by
  have hexp : ∀ {n : Nat} (a b : Fin n → Int),
      (norm2Sq (fun i => a i + b i) : Int) =
      (norm2Sq a : Int) + 2 * dotFin a b + (norm2Sq b : Int) := by
    intro n; induction n with
    | zero => intros; simp [norm2Sq, dotFin]
    | succ n ihn =>
      intro a b
      rw [norm2Sq, norm2Sq, norm2Sq, dotFin, Int.natCast_add, Int.natCast_add, Int.natCast_add,
          ihn (fun i => a i.succ) (fun i => b i.succ),
          natAbs_sq_int (a 0 + b 0), natAbs_sq_int (a 0), natAbs_sq_int (b 0)]
      grind only
  have hcs := dotFin_sq_le_cauchy u v
  have hAB : (dotFin u v) * (dotFin u v) ≤ ((A * B : Nat) : Int) * ((A * B : Nat) : Int) := by
    have h1 : (norm2Sq u : Int) * (norm2Sq v : Int) ≤ ((A * A : Nat) : Int) * ((B * B : Nat) : Int) :=
      Int.mul_le_mul (Int.ofNat_le.mpr hA) (Int.ofNat_le.mpr hB) (Int.natCast_nonneg _) (Int.natCast_nonneg _)
    have h2 : ((A * A : Nat) : Int) * ((B * B : Nat) : Int) = ((A * B : Nat) : Int) * ((A * B : Nat) : Int) := by
      simp only [Int.natCast_mul]; grind only
    omega
  have hdotLe : dotFin u v ≤ (A * B : Nat) := by
    by_cases hneg : dotFin u v ≤ 0
    · have : (0 : Int) ≤ ((A * B : Nat) : Int) := Int.natCast_nonneg _; omega
    · apply Classical.byContradiction
      intro hgt
      have hlt : ((A * B : Nat) : Int) < dotFin u v := by omega
      have hsqLt : ((A * B : Nat) : Int) * ((A * B : Nat) : Int) < dotFin u v * dotFin u v := by
        have hnn : (0 : Int) ≤ ((A * B : Nat) : Int) := Int.natCast_nonneg _
        have h1 : ((A * B : Nat) : Int) * ((A * B : Nat) : Int) ≤ ((A * B : Nat) : Int) * dotFin u v :=
          Int.mul_le_mul_of_nonneg_left (by omega) hnn
        have h2 : ((A * B : Nat) : Int) * dotFin u v < dotFin u v * dotFin u v :=
          Int.mul_lt_mul_of_pos_right hlt (by omega)
        omega
      omega
  have htot : (norm2Sq (fun i => u i + v i) : Int) ≤ (((A + B) * (A + B) : Nat) : Int) := by
    rw [hexp u v]
    have hA' : (norm2Sq u : Int) ≤ ((A * A : Nat) : Int) := Int.ofNat_le.mpr hA
    have hB' : (norm2Sq v : Int) ≤ ((B * B : Nat) : Int) := Int.ofNat_le.mpr hB
    have hrhs : (((A + B) * (A + B) : Nat) : Int) =
        ((A * A : Nat) : Int) + 2 * ((A * B : Nat) : Int) + ((B * B : Nat) : Int) := by
      simp only [Int.natCast_mul, Int.natCast_add]; grind only
    omega
  exact Int.ofNat_le.mp htot

private theorem norm2Sq_scale_le {M : Nat} (c : Int) (B : Nat) (v : Fin M → Int)
    (hc : c.natAbs ≤ B) (R : Nat) (hv : norm2Sq v ≤ R * R) :
    norm2Sq (fun i => c * v i) ≤ (B * R) * (B * R) := by
  have hscale : ∀ {n : Nat} (u : Fin n → Int),
      norm2Sq (fun i => c * u i) = (c.natAbs * c.natAbs) * norm2Sq u := by
    intro n; induction n with
    | zero => intros; simp [norm2Sq]
    | succ n ihn =>
      intro u
      rw [norm2Sq, norm2Sq, ihn (fun i => u i.succ), Int.natAbs_mul, Nat.mul_add]
      have h1 : (c.natAbs * (u 0).natAbs) * (c.natAbs * (u 0).natAbs) =
          (c.natAbs * c.natAbs) * ((u 0).natAbs * (u 0).natAbs) := by ac_rfl
      rw [h1]
  rw [hscale v]
  have hc2 : c.natAbs * c.natAbs ≤ B * B := Nat.mul_le_mul hc hc
  have hprod := Nat.mul_le_mul hc2 hv
  have heq : (B * B) * (R * R) = (B * R) * (B * R) := by ac_rfl
  rw [heq] at hprod
  exact hprod

private theorem norm2Sq_neg {M : Nat} (v : Fin M → Int) :
    norm2Sq (fun i => -(v i)) = norm2Sq v := by
  induction M with
  | zero => rfl
  | succ M ih => rw [norm2Sq, norm2Sq, Int.natAbs_neg, ih (fun i => v i.succ)]

/-- Linear combination `∑_{a < K} α_a * X_a` coordinatewise. -/
def linCombCols {M : Nat} : {K : Nat} → (Fin K → Int) → (Fin K → Fin M → Int) → Fin M → Int
  | 0, _, _, _ => 0
  | _ + 1, α, X, i => α 0 * X 0 i + linCombCols (fun a => α a.succ) (fun a => X a.succ) i

private theorem norm2Sq_linCombCols_le {M K : Nat} (α : Fin K → Int) (X : Fin K → Fin M → Int)
    (B_α B_x : Nat) (hα : ∀ a, (α a).natAbs ≤ B_α) (hX : ∀ a, norm2Sq (X a) ≤ B_x * B_x) :
    norm2Sq (linCombCols α X) ≤ (K * B_α * B_x) * (K * B_α * B_x) := by
  induction K with
  | zero =>
    have hz : ∀ {n : Nat}, norm2Sq (fun _ : Fin n => (0 : Int)) = 0 := by
      intro n; induction n with
      | zero => rfl
      | succ n ihn => simp [norm2Sq, ihn]
    simp [linCombCols, hz]
  | succ K ih =>
    have h0 := norm2Sq_scale_le (α 0) B_α (X 0) (hα 0) B_x (hX 0)
    have hrest := ih (fun a => α a.succ) (fun a => X a.succ) (fun a => hα a.succ) (fun a => hX a.succ)
    have hadd := norm2Sq_add_le_sq (fun i => α 0 * X 0 i)
      (linCombCols (fun a => α a.succ) (fun a => X a.succ)) (B_α * B_x) (K * B_α * B_x) h0 hrest
    have hsum : B_α * B_x + K * B_α * B_x = (K + 1) * B_α * B_x := by
      rw [Nat.add_mul, Nat.add_mul, Nat.one_mul, Nat.add_comm]
    rw [hsum] at hadd
    exact hadd

/-- Stage-1 `B4` prime 1 (`2^31 - 2^27 + 1 = 2,013,265,921`). -/
def B4_P1 : Nat := 2013265921
/-- Stage-1 `B4` prime 2 (`2^31 - 2^24 + 1 = 2,130,706,433`). -/
def B4_P2 : Nat := 2130706433
/-- Stage-1 `B4` CRT modulus `Q_B4 = B4_P1 * B4_P2 ≈ 2^{61.90}`. -/
def Q_B4 : Nat := B4_P1 * B4_P2

/-- The two roots in `spliff_core::b4::ROOTS`. Frequency f evaluates at
ψ^(2f+1). The half-turn is −1, so the powers have period 512. -/
def B4_PSI1 : Nat := 949217896
def B4_PSI2 : Nat := 665670555

theorem b4_negacyclic_layout :
    B4_PSI1^256 % B4_P1 = B4_P1 - 1 ∧ B4_PSI2^256 % B4_P2 = B4_P2 - 1 ∧
    B4_PSI1^512 % B4_P1 = 1 ∧ B4_PSI2^512 % B4_P2 = 1 ∧
    2 * B4_P1 < 2^32 ∧ 2 * B4_P2 < 2^32 ∧
    V03.b4Rank = 6 ∧ V03.b4Image = 2 * 6 * 256 := by decide +kernel

/-- The first result lifts centered projections under a norm and
no-wrap hypothesis. The second bounds consistency assuming, for each
column, both a projection cap and domination of its original norm.
The final arithmetic uses `M = 65536` and `K ∈ {256, 1024}`. These
conditional estimates do not certify a lower deployment rank. -/
theorem b4_wald_rank_reduction_sound :
    -- (1) No-wrap of `(V1)` over `ℤ` for any odd modulus `q ≥ 3`
    (∀ {M R : Nat} (q : Nat) (_hq : 3 ≤ q) (_hodd : q % 2 = 1) (β_c : Nat)
       (J : Fin R → Fin M → Int) (x : Fin M → Int),
      (∀ r i, (J r i).natAbs ≤ 1) →
      norm2Sq x ≤ (2 * β_c) * (2 * β_c) →
      M * ((2 * β_c) * (2 * β_c)) < (q / 2) * (q / 2) →
      ∀ r : Fin R,
        (dotFin x (J r)).natAbs < q / 2 ∧
        ctrMod q (dotFin x (J r)) = dotFin x (J r)) ∧
    -- (2) Tightened consistency norm `‖Z_j - ∑ α_a x_a‖₂² ≤ (β_c + K B_α B_J)^2`
    (∀ {M K R : Nat} (β_c B_α B_J : Nat)
       (J : Fin R → Fin M → Int) (X : Fin K → Fin M → Int)
       (Z : Fin M → Int) (α : Fin K → Int),
      norm2Sq Z ≤ β_c * β_c →
      (∀ a, (α a).natAbs ≤ B_α) →
      (∀ a, projNorm2Sq (X a) J ≤ B_J * B_J) →
      (∀ a, norm2Sq (X a) ≤ projNorm2Sq (X a) J) →
      norm2Sq (fun i => Z i - linCombCols α X i) ≤
        (β_c + K * B_α * B_J) * (β_c + K * B_α * B_J)) ∧
    -- (3) Earlier conditional budget at K = 256 and K = 1024
    (B4_P1 % 512 = 1 ∧ B4_P2 % 512 = 1 ∧ B4_P1 ≠ B4_P2 ∧ Q_B4 % 2 = 1 ∧
     (∀ K : Nat, K = 256 ∨ K = 1024 →
       let M := 65536
       let B_α := 127
       let B_J := 36 * 256
       let β_c := K * B_α * 256
       let β_u := 4 * 254 * β_c
       let β_s' := β_c + K * B_α * B_J
       M * ((2 * β_c) * (2 * β_c)) < (Q_B4 / 2) * (Q_B4 / 2) ∧
       β_s' = 37 * β_c ∧
       β_s' < β_u ∧
       β_u < Q_B4 / 2 ∧
       (K : Rat) / ((2 ^ 140 : Nat) : Rat) < 1 / ((2 ^ 128 : Nat) : Rat))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro M R q hq hodd β_c J x hJ hx hwrap r
    have hcs := dotFin_sq_le_cauchy x (J r)
    have hJnorm := norm2Sq_bin1_le_dim (J r) (hJ r)
    have hsqInt : (dotFin x (J r)) * (dotFin x (J r)) < ((q / 2 : Nat) : Int) * ((q / 2 : Nat) : Int) := by
      have h1 : (norm2Sq x : Int) * (norm2Sq (J r) : Int) ≤
          (((2 * β_c) * (2 * β_c) : Nat) : Int) * (M : Int) :=
        Int.mul_le_mul (Int.ofNat_le.mpr hx) (Int.ofNat_le.mpr hJnorm)
          (Int.natCast_nonneg _) (Int.natCast_nonneg _)
      have h2 : (((2 * β_c) * (2 * β_c) : Nat) : Int) * (M : Int) =
          ((M * ((2 * β_c) * (2 * β_c)) : Nat) : Int) := by
        rw [← Int.natCast_mul, Nat.mul_comm]
      have h3 : ((M * ((2 * β_c) * (2 * β_c)) : Nat) : Int) <
          (((q / 2) * (q / 2) : Nat) : Int) := Int.ofNat_lt.mpr hwrap
      rw [Int.natCast_mul] at h3
      omega
    have hltAbs : (dotFin x (J r)).natAbs < q / 2 := by
      have hsqNat : (dotFin x (J r)).natAbs * (dotFin x (J r)).natAbs < (q / 2) * (q / 2) := by
        have hcast : (((dotFin x (J r)).natAbs * (dotFin x (J r)).natAbs : Nat) : Int) =
            dotFin x (J r) * dotFin x (J r) := natAbs_sq_int _
        have hltI : (((dotFin x (J r)).natAbs * (dotFin x (J r)).natAbs : Nat) : Int) <
            (((q / 2) * (q / 2) : Nat) : Int) := by
          rw [hcast, Int.natCast_mul]; exact hsqInt
        exact Int.ofNat_lt.mp hltI
      apply Classical.byContradiction
      intro hge
      have hge' : q / 2 ≤ (dotFin x (J r)).natAbs := by omega
      have := Nat.mul_le_mul hge' hge'
      omega
    refine ⟨hltAbs, ?_⟩
    unfold ctrMod
    by_cases hv : 0 ≤ dotFin x (J r)
    · have hvLt : dotFin x (J r) < (q / 2 : Int) := by omega
      have hmod : dotFin x (J r) % (q : Int) = dotFin x (J r) :=
        Int.emod_eq_of_lt hv (by omega)
      rw [hmod]
      dsimp only
      split <;> omega
    · have hvNeg : dotFin x (J r) < 0 := by omega
      have hvLo : -((q / 2 : Nat) : Int) < dotFin x (J r) := by omega
      have hshift : 0 ≤ dotFin x (J r) + (q : Int) := by omega
      have hshiftLt : dotFin x (J r) + (q : Int) < (q : Int) := by omega
      have hmod : dotFin x (J r) % (q : Int) = dotFin x (J r) + (q : Int) := by
        rw [← Int.add_emod_right, Int.emod_eq_of_lt hshift hshiftLt]
      rw [hmod]
      dsimp only
      split <;> omega
  · intro M K R β_c B_α B_J J X Z α hZ hα hV1 hlow
    have hX : ∀ a, norm2Sq (X a) ≤ B_J * B_J := fun a => Nat.le_trans (hlow a) (hV1 a)
    have hcomb := norm2Sq_linCombCols_le α X B_α B_J hα hX
    have hneg : norm2Sq (fun i => -(linCombCols α X i)) ≤ (K * B_α * B_J) * (K * B_α * B_J) := by
      rw [norm2Sq_neg]; exact hcomb
    have hsub : (fun i => Z i - linCombCols α X i) = (fun i => Z i + -(linCombCols α X i)) :=
      funext fun _ => by omega
    rw [hsub]
    exact norm2Sq_add_le_sq Z (fun i => -(linCombCols α X i)) β_c (K * B_α * B_J) hZ hneg
  · refine ⟨by decide, by decide, by decide, by decide, ?_⟩
    intro K hK
    rcases hK with rfl | rfl
    · exact ⟨by decide, by decide, by decide, by decide, by decide +kernel⟩
    · exact ⟨by decide, by decide, by decide, by decide, by decide +kernel⟩

/-! ## Section 2: Conditional finite-precision sampler transfer -/

/-- Finite sum over a support list `Ω`. -/
def finListSum {α : Type} (Ω : List α) (f : α → Rat) : Rat :=
  (Ω.map f).sum

private theorem finListSum_cons {α : Type} (a : α) (l : List α) (f : α → Rat) :
    finListSum (a :: l) f = f a + finListSum l f := by
  simp [finListSum]

private theorem finListSum_add {α : Type} (l : List α) (f g : α → Rat) :
    finListSum l (fun x => f x + g x) = finListSum l f + finListSum l g := by
  induction l with
  | nil => simp only [finListSum, List.map_nil, List.sum_nil]; grind only
  | cons a l ih => rw [finListSum_cons, finListSum_cons, finListSum_cons, ih]; grind only

private theorem finListSum_smul {α : Type} (l : List α) (c : Rat) (f : α → Rat) :
    finListSum l (fun x => c * f x) = c * finListSum l f := by
  induction l with
  | nil => simp only [finListSum, List.map_nil, List.sum_nil]; grind only
  | cons a l ih => rw [finListSum_cons, finListSum_cons, ih, Rat.mul_add]

private theorem finListSum_le {α : Type} (l : List α) (f g : α → Rat)
    (h : ∀ x ∈ l, f x ≤ g x) : finListSum l f ≤ finListSum l g := by
  induction l with
  | nil => exact Rat.le_refl
  | cons a l ih =>
    rw [finListSum_cons, finListSum_cons]
    have ha := h a (.head _)
    have hl := ih fun x hx => h x (.tail _ hx)
    grind only

private theorem finListSum_nonneg {α : Type} (l : List α) (f : α → Rat)
    (h : ∀ x ∈ l, 0 ≤ f x) : 0 ≤ finListSum l f := by
  have hz : ∀ ls : List α, finListSum ls (fun _ => 0) = 0 := by
    intro ls
    induction ls with
    | nil => rfl
    | cons _ _ ih => rw [finListSum_cons, ih]; grind only
  rw [← hz l]
  exact finListSum_le l _ f h

private theorem finListSum_swap {α β : Type} (l₁ : List α) (l₂ : List β) (f : α → β → Rat) :
    finListSum l₁ (fun x => finListSum l₂ (f x)) =
      finListSum l₂ (fun y => finListSum l₁ (fun x => f x y)) := by
  induction l₁ with
  | nil =>
    change 0 = finListSum l₂ (fun _ => 0)
    induction l₂ with
    | nil => rfl
    | cons _ _ ih2 => rw [finListSum_cons, ← ih2]; grind only
  | cons a l₁ ih =>
    simp only [finListSum_cons, finListSum_add, ih]

private theorem finListSum_abs_le {α : Type} (l : List α) (f : α → Rat) :
    (finListSum l f).abs ≤ finListSum l (fun x => (f x).abs) := by
  induction l with
  | nil =>
    change (0 : Rat).abs ≤ 0
    rw [Rat.abs_of_nonneg (by grind only)]
    exact Rat.le_refl
  | cons a l ih =>
    rw [finListSum_cons, finListSum_cons]
    exact Rat.le_trans (rat_abs_add_le (f a) (finListSum l f)) (by grind only)

/-- L1 distance between two rational mass functions over finite support `Ω`. -/
def L1Dist {α : Type} (Ω : List α) (μ ν : α → Rat) : Rat :=
  finListSum Ω (fun x => (μ x - ν x).abs)

/-- Total-variation distance `(1/2) ‖μ - ν‖₁` over finite support `Ω`. -/
def TVDist {α : Type} (Ω : List α) (μ ν : α → Rat) : Rat :=
  (1 / 2 : Rat) * L1Dist Ω μ ν

/-- Sub-probability distribution on `Ω`: nonnegative with total mass `≤ 1`. -/
def SubProb {α : Type} (Ω : List α) (μ : α → Rat) : Prop :=
  (∀ x ∈ Ω, 0 ≤ μ x) ∧ finListSum Ω μ ≤ 1

/-- Sub-Markov transition kernel on `Ω`: nonnegative entries with row mass `≤ 1`
(accommodating both zero-abort Markov kernels and aborting rejection steps). -/
def SubMarkov {α : Type} (Ω : List α) (K : α → α → Rat) : Prop :=
  (∀ x ∈ Ω, ∀ y ∈ Ω, 0 ≤ K x y) ∧ (∀ x ∈ Ω, finListSum Ω (K x) ≤ 1)

/-- Pushforward of distribution `μ` through transition kernel `K` on `Ω`. -/
def applyKernel {α : Type} (Ω : List α) (K : α → α → Rat) (μ : α → Rat) (y : α) : Rat :=
  finListSum Ω (fun x => μ x * K x y)

/-- `d`-step sequential composition of time-varying transition kernels `Ks 0, ..., Ks (d - 1)`. -/
def runKernels {α : Type} (Ω : List α) (Ks : Nat → α → α → Rat) : Nat → (α → Rat) → α → Rat
  | 0, μ₀ => μ₀
  | k + 1, μ₀ => applyKernel Ω (Ks k) (runKernels Ω Ks k μ₀)

private theorem applyKernel_subProb {α : Type} (Ω : List α) (K : α → α → Rat) (μ : α → Rat)
    (hK : SubMarkov Ω K) (hμ : SubProb Ω μ) : SubProb Ω (applyKernel Ω K μ) := by
  constructor
  · intro y hy
    exact finListSum_nonneg Ω _ fun x hx => Rat.mul_nonneg (hμ.1 x hx) (hK.1 x hx y hy)
  · unfold applyKernel
    rw [finListSum_swap]
    have hstep : finListSum Ω (fun x => finListSum Ω (fun y => μ x * K x y)) ≤ finListSum Ω μ := by
      apply finListSum_le
      intro x hx
      rw [finListSum_smul]
      have h1 := Rat.mul_le_mul_of_nonneg_left (hK.2 x hx) (hμ.1 x hx)
      simpa [Rat.mul_one] using h1
    exact Rat.le_trans hstep hμ.2

private theorem applyKernel_l1_contraction {α : Type} (Ω : List α) (K : α → α → Rat)
    (μ ν : α → Rat) (hK : SubMarkov Ω K) :
    L1Dist Ω (applyKernel Ω K μ) (applyKernel Ω K ν) ≤ L1Dist Ω μ ν := by
  unfold L1Dist applyKernel
  have hdiff : ∀ y ∈ Ω,
      (finListSum Ω (fun x => μ x * K x y) - finListSum Ω (fun x => ν x * K x y)).abs ≤
      finListSum Ω (fun x => (μ x - ν x).abs * K x y) := by
    intro y hy
    have hlin : finListSum Ω (fun x => μ x * K x y) - finListSum Ω (fun x => ν x * K x y) =
        finListSum Ω (fun x => (μ x - ν x) * K x y) := by
      have hneg : finListSum Ω (fun x => (-1 : Rat) * (ν x * K x y)) =
          (-1 : Rat) * finListSum Ω (fun x => ν x * K x y) := finListSum_smul Ω (-1) _
      have h1 : (fun x => (μ x - ν x) * K x y) =
          (fun x => μ x * K x y + (-1 : Rat) * (ν x * K x y)) := funext fun _ => by grind only
      rw [h1, finListSum_add, hneg]; grind only
    rw [hlin]
    apply Rat.le_trans (finListSum_abs_le Ω _)
    apply finListSum_le
    intro x hx
    rw [rat_abs_mul, Rat.abs_of_nonneg (hK.1 x hx y hy)]
    exact Rat.le_refl
  have h1 := finListSum_le Ω _ _ hdiff
  rw [finListSum_swap] at h1
  apply Rat.le_trans h1
  apply finListSum_le
  intro x hx
  rw [finListSum_smul]
  have h2 := Rat.mul_le_mul_of_nonneg_left (hK.2 x hx) (rat_abs_nonneg (μ x - ν x))
  simpa [Rat.mul_one] using h2

private theorem applyKernel_perturb_tv {α : Type} (Ω : List α)
    (K₁ K₂ : α → α → Rat) (μ : α → Rat) (ε : Rat)
    (hμ : SubProb Ω μ) (hε : 0 ≤ ε)
    (hstep : ∀ x ∈ Ω, TVDist Ω (K₁ x) (K₂ x) ≤ ε) :
    TVDist Ω (applyKernel Ω K₁ μ) (applyKernel Ω K₂ μ) ≤ ε := by
  unfold TVDist L1Dist applyKernel
  have hdiff : ∀ y ∈ Ω,
      (finListSum Ω (fun x => μ x * K₁ x y) - finListSum Ω (fun x => μ x * K₂ x y)).abs ≤
      finListSum Ω (fun x => μ x * (K₁ x y - K₂ x y).abs) := by
    intro y _
    have hlin : finListSum Ω (fun x => μ x * K₁ x y) - finListSum Ω (fun x => μ x * K₂ x y) =
        finListSum Ω (fun x => μ x * (K₁ x y - K₂ x y)) := by
      have hneg : finListSum Ω (fun x => (-1 : Rat) * (μ x * K₂ x y)) =
          (-1 : Rat) * finListSum Ω (fun x => μ x * K₂ x y) := finListSum_smul Ω (-1) _
      have h1 : (fun x => μ x * (K₁ x y - K₂ x y)) =
          (fun x => μ x * K₁ x y + (-1 : Rat) * (μ x * K₂ x y)) := funext fun _ => by grind only
      rw [h1, finListSum_add, hneg]; grind only
    rw [hlin]
    apply Rat.le_trans (finListSum_abs_le Ω _)
    apply finListSum_le
    intro x hx
    rw [rat_abs_mul, Rat.abs_of_nonneg (hμ.1 x hx)]
    exact Rat.le_refl
  have h1 := finListSum_le Ω _ _ hdiff
  rw [finListSum_swap] at h1
  have h2 : finListSum Ω (fun x => finListSum Ω (fun y => μ x * (K₁ x y - K₂ x y).abs)) ≤
      finListSum Ω (fun x => μ x * (2 * ε)) := by
    apply finListSum_le
    intro x hx
    rw [finListSum_smul]
    have hrow : finListSum Ω (fun y => (K₁ x y - K₂ x y).abs) ≤ 2 * ε := by
      have := hstep x hx
      unfold TVDist L1Dist at this
      grind only
    exact Rat.mul_le_mul_of_nonneg_left hrow (hμ.1 x hx)
  have h3 : finListSum Ω (fun x => μ x * (2 * ε)) = (2 * ε) * finListSum Ω μ := by
    have hcomm : (fun x => μ x * (2 * ε)) = (fun x => (2 * ε) * μ x) :=
      funext fun _ => Rat.mul_comm _ _
    rw [hcomm, finListSum_smul]
  have h4 : (2 * ε) * finListSum Ω μ ≤ 2 * ε := by
    have := Rat.mul_le_mul_of_nonneg_left hμ.2 (by grind only : 0 ≤ 2 * ε)
    simpa [Rat.mul_one] using this
  have htot := Rat.le_trans (Rat.le_trans h1 h2) (by rw [h3]; exact h4)
  have hhalf := Rat.mul_le_mul_of_nonneg_left htot (by grind only : (0 : Rat) ≤ 1 / 2)
  grind only

private theorem tvDist_triangle {α : Type} (Ω : List α) (μ ν ρ : α → Rat) :
    TVDist Ω μ ρ ≤ TVDist Ω μ ν + TVDist Ω ν ρ := by
  unfold TVDist L1Dist
  have h : finListSum Ω (fun x => (μ x - ρ x).abs) ≤
      finListSum Ω (fun x => (μ x - ν x).abs + (ν x - ρ x).abs) :=
    finListSum_le Ω _ _ fun x _ => rat_abs_sub_le (μ x) (ν x) (ρ x)
  rw [finListSum_add] at h
  have := Rat.mul_le_mul_of_nonneg_left h (by grind only : (0 : Rat) ≤ 1 / 2)
  grind only

/-- **Sequential `d`-Step Hybrid Coupling TV Bound (`sequential_kernel_tv_bound`)**:
If an approximate `d`-step Markov/sub-Markov chain (`K_approx`, `μ₀_approx`) deviates from
an ideal chain (`K_ideal`, `μ₀_ideal`) by at most `ε_init` initially and at most `ε_step` in
total variation at every single transition step `j < d`, then the final output distributions
deviate in total variation by at most `ε_init + d * ε_step`. -/
theorem sequential_kernel_tv_bound {α : Type} (Ω : List α)
    (K_approx K_ideal : Nat → α → α → Rat)
    (μ₀_approx μ₀_ideal : α → Rat) (d : Nat) (ε_init ε_step : Rat)
    (hε : 0 ≤ ε_step)
    (hinitSub : SubProb Ω μ₀_approx)
    (hinitTV : TVDist Ω μ₀_approx μ₀_ideal ≤ ε_init)
    (hKapprox : ∀ j, j < d → SubMarkov Ω (K_approx j))
    (hKideal : ∀ j, j < d → SubMarkov Ω (K_ideal j))
    (hstepTV : ∀ j, j < d → ∀ x ∈ Ω, TVDist Ω (K_approx j x) (K_ideal j x) ≤ ε_step) :
    SubProb Ω (runKernels Ω K_approx d μ₀_approx) ∧
    TVDist Ω (runKernels Ω K_approx d μ₀_approx) (runKernels Ω K_ideal d μ₀_ideal) ≤
      ε_init + (d : Rat) * ε_step := by
  induction d with
  | zero =>
    simp only [runKernels, Rat.natCast_ofNat, Rat.zero_mul, Rat.add_zero]
    exact ⟨hinitSub, hinitTV⟩
  | succ d ih =>
    obtain ⟨hsubPrev, htvPrev⟩ := ih
      (fun j hj => hKapprox j (Nat.lt_succ_of_lt hj))
      (fun j hj => hKideal j (Nat.lt_succ_of_lt hj))
      (fun j hj => hstepTV j (Nat.lt_succ_of_lt hj))
    refine ⟨applyKernel_subProb Ω (K_approx d) _ (hKapprox d (Nat.lt_succ_self d)) hsubPrev, ?_⟩
    rw [runKernels, runKernels]
    have htri := tvDist_triangle Ω
      (applyKernel Ω (K_approx d) (runKernels Ω K_approx d μ₀_approx))
      (applyKernel Ω (K_ideal d) (runKernels Ω K_approx d μ₀_approx))
      (applyKernel Ω (K_ideal d) (runKernels Ω K_ideal d μ₀_ideal))
    have hpert := applyKernel_perturb_tv Ω (K_approx d) (K_ideal d)
      (runKernels Ω K_approx d μ₀_approx) ε_step hsubPrev hε (hstepTV d (Nat.lt_succ_self d))
    have hcontr : TVDist Ω
        (applyKernel Ω (K_ideal d) (runKernels Ω K_approx d μ₀_approx))
        (applyKernel Ω (K_ideal d) (runKernels Ω K_ideal d μ₀_ideal)) ≤
        TVDist Ω (runKernels Ω K_approx d μ₀_approx) (runKernels Ω K_ideal d μ₀_ideal) := by
      unfold TVDist
      exact Rat.mul_le_mul_of_nonneg_left
        (applyKernel_l1_contraction Ω (K_ideal d) _ _ (hKideal d (Nat.lt_succ_self d)))
        (by grind only)
    rw [Rat.natCast_add, Rat.natCast_ofNat]
    grind only

/-! ### The Whiteout step as a sub-Markov kernel on a finite list -/

private theorem ite_iff_congr {c c' : Prop} [Decidable c] [Decidable c'] (h : c ↔ c')
    (a b : Rat) : (if c then a else b) = (if c' then a else b) := by
  by_cases hc : c
  · rw [ite_eq_left hc, ite_eq_left (h.mp hc)]
  · rw [ite_eq_right hc, ite_eq_right (fun h' => hc (h.mpr h'))]

private theorem finListSum_zero_of {α : Type} (Ω : List α) (f : α → Rat)
    (h : ∀ p ∈ Ω, f p = 0) : finListSum Ω f = 0 := by
  induction Ω with
  | nil => rfl
  | cons c Ω ih =>
    rw [finListSum_cons, h c List.mem_cons_self,
      ih (fun p hp => h p (List.mem_cons_of_mem _ hp))]
    grind only

private theorem finListSum_indicator_not_mem {α : Type} (Ω : List α) (a : α) (A : Rat)
    [∀ p : α, Decidable (p = a)] (ha : a ∉ Ω) :
    finListSum Ω (fun p => if p = a then A else 0) = 0 :=
  finListSum_zero_of Ω _ fun p hp => ite_eq_right (fun (e : p = a) => ha (e ▸ hp))

private theorem finListSum_indicator_mem {α : Type} (Ω : List α) (hΩ : Ω.Nodup) (a : α)
    (A : Rat) [∀ p : α, Decidable (p = a)] (ha : a ∈ Ω) :
    finListSum Ω (fun p => if p = a then A else 0) = A := by
  induction Ω with
  | nil => cases ha
  | cons c Ω ih =>
    obtain ⟨hc, hnd⟩ := List.nodup_cons.mp hΩ
    rw [finListSum_cons]
    by_cases e : c = a
    · rw [ite_eq_left e, finListSum_indicator_not_mem Ω a A (fun h => hc (e ▸ h))]
      grind only
    · have tail : a ∈ Ω := by
        rcases List.mem_cons.mp ha with h | h
        · exact absurd h.symm e
        · exact h
      rw [ite_eq_right e, ih hnd tail]
      grind only

private theorem finListSum_append {α : Type} (l₁ l₂ : List α) (f : α → Rat) :
    finListSum (l₁ ++ l₂) f = finListSum l₁ f + finListSum l₂ f := by
  induction l₁ with
  | nil =>
    rw [List.nil_append]
    change _ = (0 : Rat) + _
    grind only
  | cons a l ih =>
    rw [List.cons_append, finListSum_cons, finListSum_cons, ih]
    grind only

private theorem finListSum_map {α : Type} (l : List α) (σ : α → α) (f : α → Rat) :
    finListSum (l.map σ) f = finListSum l (fun q => f (σ q)) := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.map_cons, finListSum_cons, finListSum_cons, ih]

private theorem finListSum_filter_out {α : Type} (S Ω : List α) (f : α → Rat)
    [∀ p : α, Decidable (p ∈ Ω)] :
    finListSum S (fun p => if p ∈ Ω then 0 else f p) =
      finListSum (S.filter (fun p => decide (p ∉ Ω))) f := by
  induction S with
  | nil => rfl
  | cons c S ih =>
    rw [finListSum_cons, ih]
    by_cases m : c ∈ Ω
    · rw [ite_eq_left m, List.filter_cons_of_neg (p := fun p => decide (p ∉ Ω))
        (fun h => (_root_.of_decide_eq_true h) m)]
      grind only
    · rw [ite_eq_right m, List.filter_cons_of_pos (p := fun p => decide (p ∉ Ω))
        (_root_.decide_eq_true m), finListSum_cons]

private theorem applyKernel_mass_le {α : Type} (Ω : List α) (K : α → α → Rat) (f : α → Rat)
    (hK : SubMarkov Ω K) (hf : ∀ p ∈ Ω, 0 ≤ f p) :
    finListSum Ω (applyKernel Ω K f) ≤ finListSum Ω f := by
  unfold applyKernel
  rw [finListSum_swap]
  apply finListSum_le
  intro p hp
  rw [finListSum_smul]
  have h1 := Rat.mul_le_mul_of_nonneg_left (hK.2 p hp) (hf p hp)
  simpa [Rat.mul_one] using h1

section WhiteoutKernel

open Spliff.ZK Spliff.ZK.Whiteout

variable {n : Nat} {d : Target Rat n} {x : Response n}

/-- `ρ θ₀/θᵣ`: the constant `1/(M M')` times the dummy-test correction of step `j`. -/
def whiteoutGain (d : Target Rat n) (ρ : Rat) (b : Whiteout.Label) (j : Fin 64) : Rat :=
  ρ * (d.norm (labelAt b (j.val+1)) / d.norm (labelAt b j.val))

/-- The order hypotheses under which `Lines.step` is a probability statement:
both moves have nonnegative probability and a step accepts with probability at most one. -/
structure WhiteoutStepProb (l : Lines d x) (ρ : Rat) : Prop where
  norm_pos : ∀ b, 0 < d.norm b
  left_nonneg : ∀ j r p, 0 ≤ l.left j r p
  right_nonneg : ∀ j r p, 0 ≤ l.right j r p
  rho_nonneg : 0 ≤ ρ
  accept_le_one : ∀ (b : Whiteout.Label) (j : Fin 64) (p : Point n),
    ρ * (d.norm (labelAt b (j.val+1)) / d.norm (labelAt b j.val)) * l.ratio j (b j) p ≤ 1

/-- The target is a subprobability law for every label: nonnegative weights, and
every finite set of points has mass at most one. -/
structure WhiteoutTargetProb (d : Target Rat n) : Prop where
  weight_nonneg : ∀ p, 0 ≤ d.weight p
  mass_le_one : ∀ (b : Whiteout.Label) (L : List (Point n)), L.Nodup →
    finListSum L (d.law b) ≤ 1

open Classical in
/-- Transition probabilities of step `j` from `p`: to `p + r` with probability
`ρ (θ₀/θᵣ) right`, to `p + r - 4` with probability `ρ (θ₀/θᵣ) left`, abort otherwise. -/
noncomputable def whiteoutStepKernel (l : Lines d x) (ρ : Rat) (b : Whiteout.Label)
    (j : Fin 64) (p q : Point n) : Rat :=
  if Lifts (labelAt b j.val) p.1 then
    (if q = shift x j ((b j).val : Int) p then
      whiteoutGain d ρ b j * l.right j (b j) p else 0) +
    (if q = shift x j (((b j).val : Int) - 4) p then
      whiteoutGain d ρ b j * l.left j (b j) p else 0)
  else 0

/-- The 64 step kernels indexed by time. -/
noncomputable def whiteoutKernel (l : Lines d x) (ρ : Rat) (b : Whiteout.Label) (k : Nat) :
    Point n → Point n → Rat :=
  if h : k < 64 then whiteoutStepKernel l ρ b ⟨k,h⟩ else fun _ _ => 0

open Classical in
/-- On a duplicate-free list, pushing a law through the kernel is `Lines.step`
of the law restricted to the list. -/
theorem whiteoutStepKernel_apply (l : Lines d x) (ρ : Rat) (b : Whiteout.Label) (j : Fin 64)
    (Ω : List (Point n)) (hΩ : Ω.Nodup) (μ : Point n → Rat) (q : Point n) :
    applyKernel Ω (whiteoutStepKernel l ρ b j) μ q =
      l.step ρ b j (fun p => if p ∈ Ω then μ p else 0) q := by
  obtain ⟨r, hr⟩ : ∃ r : Int, r = ((b j).val : Int) := ⟨_, rfl⟩
  obtain ⟨p₁, hp₁⟩ : ∃ p₁, p₁ = shift x j (-r) q := ⟨_, rfl⟩
  obtain ⟨p₂, hp₂⟩ : ∃ p₂, p₂ = shift x j 4 p₁ := ⟨_, rfl⟩
  have hlt := (b j).isLt
  have hp₂' : p₂ = shift x j (-r + 4) q := by rw [hp₂, hp₁, shift_add]
  have q₁ : shift x j r p₁ = q := by rw [hp₁]; exact shift_cancel x j (-r) r (by omega) q
  have q₂ : shift x j (r - 4) p₂ = q := by
    rw [hp₂']; exact shift_cancel x j (-r + 4) (r - 4) (by omega) q
  have e₁ (p : Point n) : q = shift x j r p ↔ p = p₁ := by
    constructor
    · intro e; rw [hp₁, e]; exact (shift_cancel x j r (-r) (by omega) p).symm
    · intro e; rw [e]; exact q₁.symm
  have e₂ (p : Point n) : q = shift x j (r - 4) p ↔ p = p₂ := by
    constructor
    · intro e; rw [hp₂', e]; exact (shift_cancel x j (r - 4) (-r + 4) (by omega) p).symm
    · intro e; rw [e]; exact q₂.symm
  have L₁ : Lifts (labelAt b (j.val+1)) q.1 ↔ Lifts (labelAt b j.val) p₁.1 := by
    have h := lifts_shift x b j r (by omega) p₁
    rw [q₁] at h; exact h
  have L₂ : Lifts (labelAt b (j.val+1)) q.1 ↔ Lifts (labelAt b j.val) p₂.1 := by
    have h := lifts_shift x b j (r - 4) (by omega) p₂
    rw [q₂] at h; exact h
  have ne : p₂ ≠ p₁ := by rw [hp₂]; exact shift_four_ne x j p₁
  have term (p : Point n) : μ p * whiteoutStepKernel l ρ b j p q =
      (if p = p₁ then (if Lifts (labelAt b (j.val+1)) q.1 then
          μ p₁ * (whiteoutGain d ρ b j * l.right j (b j) p₁) else 0) else 0) +
      (if p = p₂ then (if Lifts (labelAt b (j.val+1)) q.1 then
          μ p₂ * (whiteoutGain d ρ b j * l.left j (b j) p₂) else 0) else 0) := by
    unfold whiteoutStepKernel
    rw [← hr, ite_iff_congr (e₁ p), ite_iff_congr (e₂ p)]
    by_cases c₁ : p = p₁
    · have c₂ : p ≠ p₂ := fun e => ne (e.symm.trans c₁)
      rw [ite_eq_left c₁, ite_eq_right c₂, ite_eq_left c₁, ite_eq_right c₂]
      by_cases hL : Lifts (labelAt b j.val) p.1
      · rw [ite_eq_left hL, ite_eq_left (L₁.mpr (c₁ ▸ hL)), c₁]; grind only
      · rw [ite_eq_right hL, ite_eq_right (fun h => hL (c₁ ▸ L₁.mp h))]; grind only
    · rw [ite_eq_right c₁, ite_eq_right c₁]
      by_cases c₂ : p = p₂
      · rw [ite_eq_left c₂, ite_eq_left c₂]
        by_cases hL : Lifts (labelAt b j.val) p.1
        · rw [ite_eq_left hL, ite_eq_left (L₂.mpr (c₂ ▸ hL)), c₂]; grind only
        · rw [ite_eq_right hL, ite_eq_right (fun h => hL (c₂ ▸ L₂.mp h))]; grind only
      · rw [ite_eq_right c₂, ite_eq_right c₂]
        by_cases hL : Lifts (labelAt b j.val) p.1
        · rw [ite_eq_left hL]; grind only
        · rw [ite_eq_right hL]; grind only
  have s₁ (A : Rat) : finListSum Ω (fun p => if p = p₁ then A else 0) =
      if p₁ ∈ Ω then A else 0 := by
    by_cases m : p₁ ∈ Ω
    · rw [ite_eq_left m, finListSum_indicator_mem Ω hΩ p₁ A m]
    · rw [ite_eq_right m, finListSum_indicator_not_mem Ω p₁ A m]
  have s₂ (A : Rat) : finListSum Ω (fun p => if p = p₂ then A else 0) =
      if p₂ ∈ Ω then A else 0 := by
    by_cases m : p₂ ∈ Ω
    · rw [ite_eq_left m, finListSum_indicator_mem Ω hΩ p₂ A m]
    · rw [ite_eq_right m, finListSum_indicator_not_mem Ω p₂ A m]
  unfold applyKernel
  rw [show (fun p => μ p * whiteoutStepKernel l ρ b j p q) = _ from funext term,
    finListSum_add, s₁, s₂, Lines.step_eq, ← hr, ← hp₁, ← hp₂]
  unfold whiteoutGain
  generalize ρ * (d.norm (labelAt b (j.val+1)) / d.norm (labelAt b j.val)) = G
  by_cases hq : Lifts (labelAt b (j.val+1)) q.1
  · rw [ite_eq_left hq, ite_eq_left hq, ite_eq_left hq]
    by_cases m₁ : p₁ ∈ Ω <;> by_cases m₂ : p₂ ∈ Ω <;>
      simp only [m₁, m₂, ↓reduceIte] <;> grind only
  · rw [ite_eq_right hq, ite_eq_right hq, ite_eq_right hq]
    simp only [ite_self]
    grind only

open Classical in
/-- Under `WhiteoutStepProb` the step on a duplicate-free support
list has nonnegative entries and row sums at most one. -/
theorem whiteoutStepKernel_subMarkov (l : Lines d x) (ρ : Rat) (hs : WhiteoutStepProb l ρ)
    (b : Whiteout.Label) (j : Fin 64) (Ω : List (Point n)) (hΩ : Ω.Nodup) :
    SubMarkov Ω (whiteoutStepKernel l ρ b j) := by
  have hG : 0 ≤ whiteoutGain d ρ b j := by
    unfold whiteoutGain
    rw [Rat.div_def]
    exact Rat.mul_nonneg hs.rho_nonneg (Rat.mul_nonneg (Rat.le_of_lt (hs.norm_pos _))
      (Rat.le_of_lt (Rat.inv_pos.mpr (hs.norm_pos _))))
  have pos (c : Prop) [Decidable c] (v : Rat) (hv : 0 ≤ v) : 0 ≤ (if c then v else 0) := by
    by_cases h : c
    · rw [ite_eq_left h]; exact hv
    · rw [ite_eq_right h]; exact Rat.le_refl
  constructor
  · intro p _ q _
    unfold whiteoutStepKernel
    by_cases hL : Lifts (labelAt b j.val) p.1
    · rw [ite_eq_left hL]
      exact Rat.add_nonneg (pos _ _ (Rat.mul_nonneg hG (hs.right_nonneg _ _ _)))
        (pos _ _ (Rat.mul_nonneg hG (hs.left_nonneg _ _ _)))
    · rw [ite_eq_right hL]; exact Rat.le_refl
  · intro p _
    by_cases hL : Lifts (labelAt b j.val) p.1
    · have row : whiteoutStepKernel l ρ b j p = fun q =>
          (if q = shift x j ((b j).val : Int) p then
            whiteoutGain d ρ b j * l.right j (b j) p else 0) +
          (if q = shift x j (((b j).val : Int) - 4) p then
            whiteoutGain d ρ b j * l.left j (b j) p else 0) := by
        funext q
        unfold whiteoutStepKernel
        rw [ite_eq_left hL]
      have bound (a : Point n) (A : Rat) (hA : 0 ≤ A) :
          finListSum Ω (fun q => if q = a then A else 0) ≤ A := by
        by_cases m : a ∈ Ω
        · rw [finListSum_indicator_mem Ω hΩ a A m]; exact Rat.le_refl
        · rw [finListSum_indicator_not_mem Ω a A m]; exact hA
      rw [row, finListSum_add]
      have b₁ := bound (shift x j ((b j).val : Int) p) _
        (Rat.mul_nonneg hG (hs.right_nonneg j (b j) p))
      have b₂ := bound (shift x j (((b j).val : Int) - 4) p) _
        (Rat.mul_nonneg hG (hs.left_nonneg j (b j) p))
      have acc : whiteoutGain d ρ b j * l.ratio j (b j) p ≤ 1 := hs.accept_le_one b j p
      have split : l.right j (b j) p = l.ratio j (b j) p - l.left j (b j) p := rfl
      rw [split] at b₁
      grind only
    · rw [finListSum_zero_of Ω _ (fun q _ => by unfold whiteoutStepKernel; rw [ite_eq_right hL])]
      decide

/-- Starting on the current target law, the ideal step has mass on
`L` equal to `ρ` times the next target law's mass on `L`. -/
theorem whiteout_step_acceptance_mass (l : Lines d x) (ρ : Rat) (b : Whiteout.Label)
    (j : Fin 64) (L : List (Point n)) :
    finListSum L (l.step ρ b j (d.law (labelAt b j.val))) =
      ρ * finListSum L (d.law (labelAt b (j.val+1))) := by
  have e : l.step ρ b j (d.law (labelAt b j.val)) =
      fun q => ρ * d.law (labelAt b (j.val+1)) q := by
    funext q
    have h := l.step_law 1 ρ b j q
    rw [show (fun p => (1 : Rat) * d.law (labelAt b j.val) p) = d.law (labelAt b j.val) from
      funext fun p => Rat.one_mul _, Rat.one_mul] at h
    exact h
  rw [e, finListSum_smul]

/-- For fixed target and label, the 64-step ideal mass on `L` is
`ρ^64` times the target mass there and is the same for any two secrets
with the indicated line structures. No normalization of `L` is assumed. -/
theorem whiteout_attempt_acceptance_mass (l : Lines d x) (ρ : Rat) (b : Whiteout.Label)
    (L : List (Point n)) :
    finListSum L (l.run ρ b 64) = ρ^64 * finListSum L (d.law b) ∧
    ∀ (x' : Response n) (l' : Lines d x'),
      finListSum L (l'.run ρ b 64) = finListSum L (l.run ρ b 64) := by
  have e (y : Response n) (m : Lines d y) : m.run ρ b 64 = fun q => ρ^64 * d.law b q := by
    rw [m.run_law ρ b 64 (Nat.le_refl 64), label_done]
  exact ⟨by rw [e x l, finListSum_smul], fun x' l' => by rw [e x' l', e x l]⟩

/-- `whiteoutKernel` at a time below 64 is the step kernel. -/
theorem whiteoutKernel_lt (l : Lines d x) (ρ : Rat) (b : Whiteout.Label) (k : Nat)
    (h : k < 64) : whiteoutKernel l ρ b k = whiteoutStepKernel l ρ b ⟨k,h⟩ :=
  dite_eq_left h

open Classical in
private theorem whiteout_outside_mass (ht : WhiteoutTargetProb d) (b : Whiteout.Label)
    (Ω : List (Point n)) (hΩ : Ω.Nodup) (a : Rat) (ha : 0 ≤ a)
    (σ : Point n → Point n) (inj : ∀ p q, σ p = σ q → p = q) :
    finListSum Ω (fun q => if σ q ∈ Ω then 0 else a * d.law b (σ q)) ≤
      a * (1 - finListSum Ω (d.law b)) := by
  have hmap : (Ω.map σ).Nodup :=
    List.pairwise_map.mpr (hΩ.imp (fun {p q} hne e => hne (inj p q e)))
  have hV : ((Ω.map σ).filter (fun p => decide (p ∉ Ω))).Nodup :=
    hmap.sublist List.filter_sublist
  have nd : (Ω ++ (Ω.map σ).filter (fun p => decide (p ∉ Ω))).Nodup :=
    List.nodup_append.mpr ⟨hΩ, hV, fun p hp q hq e =>
      (_root_.of_decide_eq_true (List.mem_filter.mp hq).2) (e ▸ hp)⟩
  have mass := ht.mass_le_one b _ nd
  rw [finListSum_append] at mass
  have e : finListSum Ω (fun q => if σ q ∈ Ω then 0 else a * d.law b (σ q)) =
      a * finListSum ((Ω.map σ).filter (fun p => decide (p ∉ Ω))) (d.law b) := by
    rw [← finListSum_smul, ← finListSum_filter_out, finListSum_map]
  rw [e]
  exact Rat.mul_le_mul_of_nonneg_left (by grind only) ha

private theorem deficit_arith (G R L v₁ v₂ n₁ n₂ : Rat) (hG : 0 ≤ G) (hR : 0 ≤ R)
    (hL : 0 ≤ L) (hGR : G * R ≤ 1) (hGL : G * L ≤ 1) (hn₁ : 0 ≤ n₁) (hn₂ : 0 ≤ n₂)
    (h₁ : n₁ ≤ v₁) (h₂ : n₂ ≤ v₂) (c₁ c₂ : Prop) [Decidable c₁] [Decidable c₂] :
    0 ≤ G * ((if c₁ then n₁ else 0) * R + (if c₂ then n₂ else 0) * L) ∧
    G * ((if c₁ then n₁ else 0) * R + (if c₂ then n₂ else 0) * L) ≤ G * (v₁ * R + v₂ * L) ∧
    G * (v₁ * R + v₂ * L) - G * ((if c₁ then n₁ else 0) * R + (if c₂ then n₂ else 0) * L) ≤
      G * ((if c₁ then v₁ - n₁ else 0) * R + (if c₂ then v₂ - n₂ else 0) * L) +
        ((if c₁ then 0 else v₁) + (if c₂ then 0 else v₂)) := by
  have gr := Rat.mul_nonneg hG hR
  have gl := Rat.mul_nonneg hG hL
  have a₁ := Rat.mul_nonneg gr hn₁
  have a₂ := Rat.mul_nonneg gl hn₂
  have b₁ := Rat.mul_nonneg gr (show 0 ≤ v₁ - n₁ by grind only)
  have b₂ := Rat.mul_nonneg gl (show 0 ≤ v₂ - n₂ by grind only)
  have k₁ := Rat.mul_le_mul_of_nonneg_right hGR (show 0 ≤ v₁ by grind only)
  have k₂ := Rat.mul_le_mul_of_nonneg_right hGL (show 0 ≤ v₂ by grind only)
  have z₁ := Rat.mul_nonneg gr (show 0 ≤ v₁ by grind only)
  have z₂ := Rat.mul_nonneg gl (show 0 ≤ v₂ by grind only)
  by_cases m₁ : c₁ <;> by_cases m₂ : c₂ <;> simp only [m₁, m₂, ↓reduceIte] <;>
    refine ⟨?_, ?_, ?_⟩ <;> grind only

open Classical in
/-- One step of the truncated chain against one step of the ideal chain. The
truncated law stays below the ideal one, and the mass it loses in this step is at
most twice the ideal mass outside the list. -/
private theorem whiteout_step_deficit (l : Lines d x) (ρ : Rat) (hs : WhiteoutStepProb l ρ)
    (ht : WhiteoutTargetProb d) (b : Whiteout.Label) (j : Fin 64)
    (Ω : List (Point n)) (hΩ : Ω.Nodup) (a : Rat) (ha : 0 ≤ a) (ν : Point n → Rat)
    (h0 : ∀ p, 0 ≤ ν p) (h1 : ∀ p, ν p ≤ a * d.law (labelAt b j.val) p) :
    (∀ q, 0 ≤ applyKernel Ω (whiteoutStepKernel l ρ b j) ν q ∧
      applyKernel Ω (whiteoutStepKernel l ρ b j) ν q ≤
        a * ρ * d.law (labelAt b (j.val+1)) q) ∧
    finListSum Ω (fun q => a * ρ * d.law (labelAt b (j.val+1)) q -
        applyKernel Ω (whiteoutStepKernel l ρ b j) ν q) ≤
      finListSum Ω (fun p => a * d.law (labelAt b j.val) p - ν p) +
        2 * (a * (1 - finListSum Ω (d.law (labelAt b j.val)))) := by
  have hG : 0 ≤ ρ * (d.norm (labelAt b (j.val+1)) / d.norm (labelAt b j.val)) := by
    rw [Rat.div_def]
    exact Rat.mul_nonneg hs.rho_nonneg (Rat.mul_nonneg (Rat.le_of_lt (hs.norm_pos _))
      (Rat.le_of_lt (Rat.inv_pos.mpr (hs.norm_pos _))))
  have hGR (p : Point n) :
      ρ * (d.norm (labelAt b (j.val+1)) / d.norm (labelAt b j.val)) * l.right j (b j) p ≤ 1 := by
    have acc := hs.accept_le_one b j p
    have nl := Rat.mul_nonneg hG (hs.left_nonneg j (b j) p)
    have split : l.right j (b j) p = l.ratio j (b j) p - l.left j (b j) p := rfl
    rw [split]
    grind only
  have hGL (p : Point n) :
      ρ * (d.norm (labelAt b (j.val+1)) / d.norm (labelAt b j.val)) * l.left j (b j) p ≤ 1 := by
    have acc := hs.accept_le_one b j p
    have nr := Rat.mul_nonneg hG (hs.right_nonneg j (b j) p)
    have split : l.right j (b j) p = l.ratio j (b j) p - l.left j (b j) p := rfl
    rw [split] at nr
    grind only
  have key (q : Point n) :
      0 ≤ applyKernel Ω (whiteoutStepKernel l ρ b j) ν q ∧
      applyKernel Ω (whiteoutStepKernel l ρ b j) ν q ≤
        a * ρ * d.law (labelAt b (j.val+1)) q ∧
      a * ρ * d.law (labelAt b (j.val+1)) q -
          applyKernel Ω (whiteoutStepKernel l ρ b j) ν q ≤
        applyKernel Ω (whiteoutStepKernel l ρ b j)
            (fun p => a * d.law (labelAt b j.val) p - ν p) q +
          ((if shift x j (-((b j).val : Int)) q ∈ Ω then 0
              else a * d.law (labelAt b j.val) (shift x j (-((b j).val : Int)) q)) +
           (if shift x j 4 (shift x j (-((b j).val : Int)) q) ∈ Ω then 0
              else a * d.law (labelAt b j.val)
                (shift x j 4 (shift x j (-((b j).val : Int)) q)))) := by
    rw [whiteoutStepKernel_apply l ρ b j Ω hΩ ν q,
      whiteoutStepKernel_apply l ρ b j Ω hΩ (fun p => a * d.law (labelAt b j.val) p - ν p) q,
      ← l.step_law a ρ b j q, Lines.step_eq, Lines.step_eq, Lines.step_eq]
    by_cases hq : Lifts (labelAt b (j.val+1)) q.1
    · simp only [ite_eq_left hq]
      exact deficit_arith _ _ _ _ _ _ _ hG (hs.right_nonneg _ _ _) (hs.left_nonneg _ _ _)
        (hGR _) (hGL _) (h0 _) (h0 _) (h1 _) (h1 _) _ _
    · simp only [ite_eq_right hq]
      have o₁ : 0 ≤ a * d.law (labelAt b j.val) (shift x j (-((b j).val : Int)) q) :=
        Rat.le_trans (h0 _) (h1 _)
      have o₂ : 0 ≤ a * d.law (labelAt b j.val)
          (shift x j 4 (shift x j (-((b j).val : Int)) q)) := Rat.le_trans (h0 _) (h1 _)
      refine ⟨Rat.le_refl, Rat.le_refl, ?_⟩
      by_cases m₁ : shift x j (-((b j).val : Int)) q ∈ Ω <;>
        by_cases m₂ : shift x j 4 (shift x j (-((b j).val : Int)) q) ∈ Ω <;>
        simp only [m₁, m₂, ↓reduceIte] <;> grind only
  refine ⟨fun q => ⟨(key q).1, (key q).2.1⟩, ?_⟩
  have h3 := finListSum_le Ω _ _ (fun q _ => (key q).2.2)
  rw [finListSum_add, finListSum_add] at h3
  have hin := applyKernel_mass_le Ω (whiteoutStepKernel l ρ b j)
    (fun p => a * d.law (labelAt b j.val) p - ν p)
    (whiteoutStepKernel_subMarkov l ρ hs b j Ω hΩ)
    (fun p _ => by have := h1 p; grind only)
  have ho₁ : finListSum Ω (fun q => if shift x j (-((b j).val : Int)) q ∈ Ω then 0
      else a * d.law (labelAt b j.val) (shift x j (-((b j).val : Int)) q)) ≤
      a * (1 - finListSum Ω (d.law (labelAt b j.val))) :=
    whiteout_outside_mass ht (labelAt b j.val) Ω hΩ a ha
      (fun q => shift x j (-((b j).val : Int)) q) (fun p q e => shift_inj x j _ p q e)
  have ho₂ : finListSum Ω (fun q =>
      if shift x j 4 (shift x j (-((b j).val : Int)) q) ∈ Ω then 0
      else a * d.law (labelAt b j.val) (shift x j 4 (shift x j (-((b j).val : Int)) q))) ≤
      a * (1 - finListSum Ω (d.law (labelAt b j.val))) :=
    whiteout_outside_mass ht (labelAt b j.val) Ω hΩ a ha
      (fun q => shift x j 4 (shift x j (-((b j).val : Int)) q))
      (fun p q e => shift_inj x j _ p q (shift_inj x j _ _ _ e))
  grind only

/-- Ideal mass missed by the list before step `k`, weighted by the mass `ρ^i` the
ideal chain still carries: `Σ_{i<k} ρ^i (1 - Σ_{p ∈ Ω} law_i p)`. -/
noncomputable def whiteoutTail (d : Target Rat n) (ρ : Rat) (b : Whiteout.Label) (Ω : List (Point n)) :
    Nat → Rat
  | 0 => 0
  | k+1 => whiteoutTail d ρ b Ω k + ρ^k * (1 - finListSum Ω (d.law (labelAt b k)))

private theorem rat_pow_nonneg (ρ : Rat) (h : 0 ≤ ρ) (k : Nat) : 0 ≤ ρ^k := by
  induction k with
  | zero => rw [Semiring.pow_zero]; decide
  | succ k ih => rw [Semiring.pow_succ]; exact Rat.mul_nonneg ih h

/-- **Finite-support truncation of the Whiteout chain.** Run the 64 step kernels
on a duplicate-free list `Ω`, started from the target law of the zero label. The
result is pointwise below the ideal accepted law `l.run ρ b 64 = ρ^64 · law b`,
and its total-variation distance from it on `Ω` is at most `whiteoutTail`. -/
theorem whiteout_truncated_chain_tv (l : Lines d x) (ρ : Rat) (hs : WhiteoutStepProb l ρ)
    (ht : WhiteoutTargetProb d) (b : Whiteout.Label) (Ω : List (Point n)) (hΩ : Ω.Nodup) :
    (∀ q, 0 ≤ runKernels Ω (whiteoutKernel l ρ b) 64 (d.law (labelAt b 0)) q ∧
      runKernels Ω (whiteoutKernel l ρ b) 64 (d.law (labelAt b 0)) q ≤ l.run ρ b 64 q) ∧
    TVDist Ω (runKernels Ω (whiteoutKernel l ρ b) 64 (d.law (labelAt b 0))) (l.run ρ b 64) ≤
      whiteoutTail d ρ b Ω 64 := by
  have lawnn (c : Whiteout.Label) (p : Point n) : 0 ≤ d.law c p := by
    unfold Target.law
    split
    · exact Rat.mul_nonneg (Rat.le_of_lt (hs.norm_pos c)) (ht.weight_nonneg p)
    · exact Rat.le_refl
  have inv (k : Nat) (hk : k ≤ 64) :
      (∀ q, 0 ≤ runKernels Ω (whiteoutKernel l ρ b) k (d.law (labelAt b 0)) q ∧
        runKernels Ω (whiteoutKernel l ρ b) k (d.law (labelAt b 0)) q ≤
          ρ^k * d.law (labelAt b k) q) ∧
      finListSum Ω (fun q => ρ^k * d.law (labelAt b k) q -
          runKernels Ω (whiteoutKernel l ρ b) k (d.law (labelAt b 0)) q) ≤
        2 * whiteoutTail d ρ b Ω k := by
    induction k with
    | zero =>
      refine ⟨fun q => ⟨lawnn _ q, ?_⟩, ?_⟩
      · change d.law (labelAt b 0) q ≤ ρ^0 * d.law (labelAt b 0) q
        rw [Semiring.pow_zero, Rat.one_mul]
        exact Rat.le_refl
      · rw [finListSum_zero_of Ω _ (fun q _ => by
          change ρ^0 * d.law (labelAt b 0) q - d.law (labelAt b 0) q = 0
          rw [Semiring.pow_zero]; grind only)]
        change (0 : Rat) ≤ 2 * 0
        rw [Rat.mul_zero]
        exact Rat.le_refl
    | succ k ih =>
      have lt : k < 64 := hk
      obtain ⟨bounds, deficit⟩ := ih (by omega)
      have step := whiteout_step_deficit l ρ hs ht b ⟨k,lt⟩ Ω hΩ (ρ^k)
        (rat_pow_nonneg ρ hs.rho_nonneg k) _ (fun p => (bounds p).1) (fun p => (bounds p).2)
      rw [← whiteoutKernel_lt l ρ b k lt] at step
      change (∀ q, 0 ≤ runKernels Ω (whiteoutKernel l ρ b) (k+1) (d.law (labelAt b 0)) q ∧
        runKernels Ω (whiteoutKernel l ρ b) (k+1) (d.law (labelAt b 0)) q ≤
          ρ^k * ρ * d.law (labelAt b (k+1)) q) ∧
        finListSum Ω (fun q => ρ^k * ρ * d.law (labelAt b (k+1)) q -
          runKernels Ω (whiteoutKernel l ρ b) (k+1) (d.law (labelAt b 0)) q) ≤
        finListSum Ω (fun p => ρ^k * d.law (labelAt b k) p -
          runKernels Ω (whiteoutKernel l ρ b) k (d.law (labelAt b 0)) p) +
          2 * (ρ^k * (1 - finListSum Ω (d.law (labelAt b k)))) at step
      rw [Semiring.pow_succ]
      refine ⟨step.1, ?_⟩
      have := step.2
      change _ ≤ 2 * (whiteoutTail d ρ b Ω k + ρ^k * (1 - finListSum Ω (d.law (labelAt b k))))
      grind only
  obtain ⟨bounds, deficit⟩ := inv 64 (Nat.le_refl 64)
  have ideal : l.run ρ b 64 = fun q => ρ^64 * d.law (labelAt b 64) q :=
    l.run_law ρ b 64 (Nat.le_refl 64)
  rw [ideal]
  refine ⟨bounds, ?_⟩
  unfold TVDist L1Dist
  have abs : (fun q => (runKernels Ω (whiteoutKernel l ρ b) 64 (d.law (labelAt b 0)) q -
      ρ^64 * d.law (labelAt b 64) q).abs) =
      fun q => ρ^64 * d.law (labelAt b 64) q -
        runKernels Ω (whiteoutKernel l ρ b) 64 (d.law (labelAt b 0)) q := by
    funext q
    rw [Rat.abs_of_nonpos (by have := (bounds q).2; grind only)]
    grind only
  rw [abs]
  grind only

open Classical in
/-- Under `WhiteoutStepProb` the rational kernels are sub-Markov on
duplicate-free lists, and a pushforward agrees with `Lines.step` on
the restricted input. For the ideal chain the uniform-label joint
weight equals `ρ^64` times the simulator weight. -/
theorem whiteout_mod4_irs_subMarkov_simulation (l : Lines d x) (ρ : Rat)
    (hs : WhiteoutStepProb l ρ) :
    (∀ (b : Whiteout.Label) (k : Nat) (Ω : List (Point n)), Ω.Nodup →
      SubMarkov Ω (whiteoutKernel l ρ b k)) ∧
    (∀ (b : Whiteout.Label) (j : Fin 64) (Ω : List (Point n)), Ω.Nodup →
      ∀ (μ : Point n → Rat) (q : Point n),
        applyKernel Ω (whiteoutKernel l ρ b j.val) μ q =
          l.step ρ b j (fun p => if p ∈ Ω then μ p else 0) q) ∧
    (∀ v : Whiteout.Label × Point n,
      (4^64 : Rat)⁻¹ * l.run ρ v.1 64 v.2 = ρ^64 * d.simulator v) := by
  refine ⟨fun b k Ω hΩ => ?_, fun b j Ω hΩ μ q => ?_, fun v => ?_⟩
  · by_cases h : k < 64
    · rw [whiteoutKernel_lt l ρ b k h]
      exact whiteoutStepKernel_subMarkov l ρ hs b ⟨k,h⟩ Ω hΩ
    · unfold whiteoutKernel
      rw [dite_eq_right h]
      refine ⟨fun _ _ _ _ => Rat.le_refl, fun p _ => ?_⟩
      rw [finListSum_zero_of Ω _ (fun _ _ => rfl)]
      decide
  · rw [whiteoutKernel_lt l ρ b j.val j.isLt]
    exact whiteoutStepKernel_apply l ρ b j Ω hΩ μ q
  · have raw : l.run ρ v.1 64 v.2 = ρ^64 * d.law v.1 v.2 := by
      rw [l.run_law ρ v.1 64 (Nat.le_refl 64), label_done]
    rw [raw]
    change _ = ρ^64 * ((4^64 : Rat)⁻¹ * d.law v.1 v.2)
    grind only

/-- For the supplied finite sub-Markov kernels and start laws, the
label-averaged half-L1 distance on `Ω` is at most `ε_init + 64 ε_step + τ`.
These are unconditioned masses, with no additional abort point in `Ω`.
For `N ≤ 2^17` the stated initial and step error hypotheses give
`ε_init + 64 ε_step < 2⁻⁸⁰`. Verifying such hypotheses for an
implementation is separate. -/
theorem finite_precision_irs_tv_bound (labels : LinExpect Whiteout.Label)
    (l : Lines d x) (ρ : Rat) (hs : WhiteoutStepProb l ρ) (ht : WhiteoutTargetProb d)
    (Ω : List (Point n)) (hΩ : Ω.Nodup)
    (K_fp : Whiteout.Label → Nat → Point n → Point n → Rat)
    (μ₀_fp : Whiteout.Label → Point n → Rat)
    (ε_init ε_step τ : Rat) (hε : 0 ≤ ε_step)
    (hinitSub : ∀ b, SubProb Ω (μ₀_fp b))
    (hinitTV : ∀ b, TVDist Ω (μ₀_fp b) (d.law (labelAt b 0)) ≤ ε_init)
    (hKfp : ∀ b, ∀ j, j < 64 → SubMarkov Ω (K_fp b j))
    (hstepTV : ∀ b, ∀ j, j < 64 → ∀ p ∈ Ω,
      TVDist Ω (K_fp b j p) (whiteoutKernel l ρ b j p) ≤ ε_step)
    (htail : ∀ b, whiteoutTail d ρ b Ω 64 ≤ τ) :
    labels.E (fun b => TVDist Ω (runKernels Ω (K_fp b) 64 (μ₀_fp b)) (l.run ρ b 64)) ≤
      ε_init + 64 * ε_step + τ ∧
    (∀ N : Nat, N ≤ 2^17 →
      ε_init ≤ 64 * 19 * (1 / ((2 ^ 128 : Nat) : Rat)) +
        (N : Rat) * (1 / ((2 ^ 110 : Nat) : Rat)) →
      ε_step ≤ 1 / ((2 ^ 88 : Nat) : Rat) →
      ε_init + 64 * ε_step < 1 / ((2 ^ 80 : Nat) : Rat)) := by
  refine ⟨?_, ?_⟩
  · have hpt : ∀ b, TVDist Ω (runKernels Ω (K_fp b) 64 (μ₀_fp b)) (l.run ρ b 64) ≤
        ε_init + 64 * ε_step + τ := by
      intro b
      have fp := (sequential_kernel_tv_bound Ω (K_fp b) (whiteoutKernel l ρ b) (μ₀_fp b)
        (d.law (labelAt b 0)) 64 ε_init ε_step hε (hinitSub b) (hinitTV b) (hKfp b)
        (fun j _ => (whiteout_mod4_irs_subMarkov_simulation l ρ hs).1 b j Ω hΩ)
        (hstepTV b)).2
      have trunc := (whiteout_truncated_chain_tv l ρ hs ht b Ω hΩ).2
      have tri := tvDist_triangle Ω (runKernels Ω (K_fp b) 64 (μ₀_fp b))
        (runKernels Ω (whiteoutKernel l ρ b) 64 (d.law (labelAt b 0))) (l.run ρ b 64)
      have tl := htail b
      rw [show ((64 : Nat) : Rat) = 64 from rfl] at fp
      grind only
    have hE := labels.mono hpt
    rw [labels.const] at hE
    exact hE
  · intro N hN hi hstep
    have hNr : (N : Rat) ≤ ((2^17 : Nat) : Rat) := Rat.natCast_le_natCast.mpr hN
    have hmul := Rat.mul_le_mul_of_nonneg_right hNr
      (show (0 : Rat) ≤ 1 / ((2 ^ 110 : Nat) : Rat) by decide +kernel)
    have hnum : (64 : Rat) * 19 * (1 / ((2 ^ 128 : Nat) : Rat)) +
        ((2^17 : Nat) : Rat) * (1 / ((2 ^ 110 : Nat) : Rat)) +
        64 * (1 / ((2 ^ 88 : Nat) : Rat)) < 1 / ((2 ^ 80 : Nat) : Rat) := by decide +kernel
    grind only

end WhiteoutKernel

/-! ## Section 3: Injectivity of the transcript framing model -/

/-- Little-endian encoding of the low 64 bits. Injectivity requires `n < 2^64`. -/
def encodeU64LE (n : Nat) : List UInt8 :=
  [ UInt8.ofNat (n % 256),
    UInt8.ofNat ((n / 256) % 256),
    UInt8.ofNat ((n / 256 ^ 2) % 256),
    UInt8.ofNat ((n / 256 ^ 3) % 256),
    UInt8.ofNat ((n / 256 ^ 4) % 256),
    UInt8.ofNat ((n / 256 ^ 5) % 256),
    UInt8.ofNat ((n / 256 ^ 6) % 256),
    UInt8.ofNat ((n / 256 ^ 7) % 256) ]

/-- Decode exactly eight little-endian bytes, returning zero on other lengths. -/
def decodeU64LE : List UInt8 → Nat
  | [b0, b1, b2, b3, b4, b5, b6, b7] =>
      b0.toNat + 256 * (b1.toNat + 256 * (b2.toNat + 256 * (b3.toNat +
      256 * (b4.toNat + 256 * (b5.toNat + 256 * (b6.toNat + 256 * b7.toNat))))))
  | _ => 0

private theorem encodeU64LE_length (n : Nat) : (encodeU64LE n).length = 8 := rfl

private theorem u8_ofNat_toNat_mod (k : Nat) : (UInt8.ofNat (k % 256)).toNat = k % 256 := by
  have hlt : k % 256 < 256 := Nat.mod_lt k (by decide)
  change (k % 256) % 256 = k % 256
  exact Nat.mod_eq_of_lt hlt

private theorem decodeU64LE_encodeU64LE (n : Nat) (hn : n < 2 ^ 64) :
    decodeU64LE (encodeU64LE n) = n := by
  unfold decodeU64LE encodeU64LE
  simp only [u8_ofNat_toNat_mod]
  omega

theorem encodeU64LE_inj {a b : Nat} (ha : a < 2 ^ 64) (hb : b < 2 ^ 64)
    (heq : encodeU64LE a = encodeU64LE b) : a = b := by
  have h := congrArg decodeU64LE heq
  rw [decodeU64LE_encodeU64LE a ha, decodeU64LE_encodeU64LE b hb] at h
  exact h

private theorem list_append_split_eq {α : Type} {a b c d : List α}
    (hlen : a.length = c.length) (heq : a ++ b = c ++ d) : a = c ∧ b = d := by
  induction a generalizing c with
  | nil =>
    cases c with
    | nil => exact ⟨rfl, heq⟩
    | cons _ _ => simp at hlen
  | cons x xs ih =>
    cases c with
    | nil => simp at hlen
    | cons y ys =>
      simp only [List.cons_append, List.cons.injEq] at heq
      have hlen' : xs.length = ys.length := by simp at hlen; omega
      obtain ⟨h1, h2⟩ := ih hlen' heq.2
      exact ⟨by rw [heq.1, h1], h2⟩

/-- A typed frame with bounded lengths. Tag 5 carries no payload
and stores a requested length. All other payloads have the declared length. -/
structure FramedOp where
  tag : UInt8
  label : List UInt8
  declaredLen : Nat
  payload : List UInt8
  labelBound : label.length < 2 ^ 64
  declaredLenBound : declaredLen < 2 ^ 64
  payloadSpec : if tag = 5 then payload = [] else payload.length = declaredLen
deriving DecidableEq

/-- Canonical byte serialization of a single `FramedOp`. -/
def encodeOp (op : FramedOp) : List UInt8 :=
  [op.tag] ++ encodeU64LE op.label.length ++ op.label ++ encodeU64LE op.declaredLen ++ op.payload

/-- Canonical byte serialization of a sequence of `FramedOp`s absorbed into BLAKE3. -/
def encodeOps (ops : List FramedOp) : List UInt8 :=
  (ops.map encodeOp).flatten

/-- If two frames followed by arbitrary suffixes give equal bytes,
the frames and the respective suffixes agree. -/
theorem encodeOp_prefix_free (op₁ op₂ : FramedOp) (rest₁ rest₂ : List UInt8)
    (heq : encodeOp op₁ ++ rest₁ = encodeOp op₂ ++ rest₂) :
    op₁ = op₂ ∧ rest₁ = rest₂ := by
  unfold encodeOp at heq
  simp only [List.append_assoc, List.cons_append, List.nil_append, List.cons.injEq] at heq
  obtain ⟨htag, htail1⟩ := heq
  obtain ⟨hllBytes, htail2⟩ :=
    list_append_split_eq (by rw [encodeU64LE_length, encodeU64LE_length]) htail1
  have hll : op₁.label.length = op₂.label.length :=
    encodeU64LE_inj op₁.labelBound op₂.labelBound hllBytes
  obtain ⟨hlabel, htail3⟩ := list_append_split_eq hll htail2
  obtain ⟨hdlBytes, htail4⟩ :=
    list_append_split_eq (by rw [encodeU64LE_length, encodeU64LE_length]) htail3
  have hdlen : op₁.declaredLen = op₂.declaredLen :=
    encodeU64LE_inj op₁.declaredLenBound op₂.declaredLenBound hdlBytes
  have ⟨hpayload, hrest⟩ : op₁.payload = op₂.payload ∧ rest₁ = rest₂ := by
    by_cases h5 : op₁.tag = 5
    · have h5' : op₂.tag = 5 := htag ▸ h5
      have hp1 : op₁.payload = [] := by
        have hs := op₁.payloadSpec; rw [ite_eq_left h5] at hs; exact hs
      have hp2 : op₂.payload = [] := by
        have hs := op₂.payloadSpec; rw [ite_eq_left h5'] at hs; exact hs
      rw [hp1, hp2] at htail4
      exact ⟨hp1.trans hp2.symm, htail4⟩
    · have h5' : op₂.tag ≠ 5 := fun h => h5 (htag.trans h)
      have hp1 : op₁.payload.length = op₁.declaredLen := by
        have hs := op₁.payloadSpec; rw [ite_eq_right h5] at hs; exact hs
      have hp2 : op₂.payload.length = op₂.declaredLen := by
        have hs := op₂.payloadSpec; rw [ite_eq_right h5'] at hs; exact hs
      exact list_append_split_eq (by omega) htail4
  cases op₁; cases op₂
  simp only at htag hlabel hdlen hpayload
  subst htag; subst hlabel; subst hdlen; subst hpayload
  exact ⟨rfl, hrest⟩

/-- Convert a list of ASCII characters to bytes. -/
def asciiBytes (s : List Char) : List UInt8 :=
  s.map fun c => UInt8.ofNat c.toNat

/-- Concrete domain separation keys matching `spliff-core/src/transcript.rs`. -/
def BEGIN_DOMAIN : List UInt8 := asciiBytes "spliff/pm60/begin/v2............".toList
def NONCE_DOMAIN : List UInt8 := asciiBytes "spliff/pm60/nonce/v2............".toList
def CASCADE_DOMAIN : List UInt8 := asciiBytes "spliff/pm60/cascade/v2..........".toList
def TRANSCRIPT_BANNER : List UInt8 := asciiBytes "SPLIFF-PM60-V2".toList

/-- Replay uses unframed keyed XOF inputs. The key stream uses a zero
key, while the other two use the fold seed. Only beta varies by panel. -/
def b4KeyInput := asciiBytes "spliff/b4/key".toList ++ encodeU64LE 0
def replayBin1Input := asciiBytes "spliff/bin1".toList ++ encodeU64LE 0
def replayBetaInput (panel : Nat) := asciiBytes "spliff/beta".toList ++ encodeU64LE panel

def replayWordsLE (words : List UInt32) : List UInt8 :=
  words.flatMap fun w => (encodeU64LE w.toNat).take 4

/-- The keyed panel XOF consumes the index and live row count, the B4
words in column/rank/prime/frequency order, then row-major i32 G and Y.
The digest and the rejection sampler start at the same XOF offset. -/
def replayPanelInput (index rows : Nat) (cm : List UInt32) (gram bin1 : List Int32) :
    List UInt8 :=
  encodeU64LE index ++ encodeU64LE rows ++ replayWordsLE cm ++
    replayWordsLE (gram.map Int32.toUInt32) ++ replayWordsLE (bin1.map Int32.toUInt32)

theorem replayPanelInput_length (index rows cols : Nat) (cm : List UInt32)
    (gram bin1 : List Int32) (hc : cm.length = cols * V03.b4Image)
    (hg : gram.length = cols * cols) (hy : bin1.length = 256 * cols) :
    (replayPanelInput index rows cm gram bin1).length =
      16 + 4 * (cols * 3072 + cols * cols + 256 * cols) := by
  have words (ws : List UInt32) : (replayWordsLE ws).length = 4 * ws.length := by
    unfold replayWordsLE
    induction ws with
    | nil => rfl
    | cons w ws ih =>
      have size : ((encodeU64LE w.toNat).take 4).length = 4 := rfl
      simp only [List.flatMap_cons, List.length_append, size, ih, List.length_cons]
      omega
  change cm.length = cols * 3072 at hc
  simp only [replayPanelInput, List.length_append, encodeU64LE_length, words,
    List.length_map, hc, hg, hy]
  omega

/-- The folded projection takes its key from a framed digest squeeze. -/
def tensorBin1Label := asciiBytes "tensor-bin1/v3".toList

/-- A domain key paired with the framed input bytes before hashing. -/
def encodeTranscript (domain vk : List UInt8) (ops : List FramedOp) :
    List UInt8 × List UInt8 :=
  (domain, TRANSCRIPT_BANNER ++ vk ++ encodeOps ops)

/-- Typed high-level `SPLF60` transcript actions (`spliff-core/src/transcript.rs`). -/
inductive SpliffTranscriptAction where
  | absorbBytes (label data : List UInt8) (hl : label.length < 2 ^ 64) (hd : data.length < 2 ^ 64)
  | absorbU64 (v : Nat)
  | absorbSlot8 (limbs : Fin 8 → Nat)
  | absorbRings (label : List UInt8) (payload : List UInt8)
      (hl : label.length < 2 ^ 64) (hp : payload.length < 2 ^ 64)
  | squeezeDigest (tag : List UInt8) (digest32 : List UInt8)
      (ht : tag.length < 2 ^ 64) (hd : digest32.length = 32)
  | absorbE4 (limbs : Fin 4 → Nat)

/-- Map modeled actions to frames. A squeeze requests 32 bytes with
tag 5 and absorbs the supplied digest with tag 6. Numeric limbs use their
low 64 bits. -/
def SpliffTranscriptAction.toOps : SpliffTranscriptAction → List FramedOp
  | .absorbBytes label data hl hd =>
      [⟨1, label, data.length, data, hl, hd, by simp⟩]
  | .absorbU64 v =>
      [⟨2, [], 8, encodeU64LE v, by decide, by decide, by simp [encodeU64LE_length]⟩]
  | .absorbSlot8 limbs =>
      let bytes := ((List.finRange 8).map fun i => encodeU64LE (limbs i)).flatten
      have hlen : bytes.length = 64 := by
        dsimp only [bytes]
        have h : ∀ l : List (Fin 8), (l.map fun i => encodeU64LE (limbs i)).flatten.length = 8 * l.length := by
          intro l; induction l with
          | nil => simp
          | cons _ _ ih => simp [ih, encodeU64LE_length]; omega
        rw [h, List.length_finRange]
      [⟨3, [], 64, bytes, by decide, by decide, by simp [hlen]⟩]
  | .absorbRings label payload hl hp =>
      [⟨4, label, payload.length, payload, hl, hp, by simp⟩]
  | .squeezeDigest tag digest32 ht hd =>
      [⟨5, tag, 32, [], ht, by decide, by simp⟩,
       ⟨6, [], 32, digest32, by decide, by decide, by simp [hd]⟩]
  | .absorbE4 limbs =>
      let bytes := ((List.finRange 4).map fun i => encodeU64LE (limbs i)).flatten
      have hlen : bytes.length = 32 := by
        dsimp only [bytes]
        have h : ∀ l : List (Fin 4), (l.map fun i => encodeU64LE (limbs i)).flatten.length = 8 * l.length := by
          intro l; induction l with
          | nil => simp
          | cons _ _ ih => simp [ih, encodeU64LE_length]; omega
        rw [h, List.length_finRange]
      [⟨7, [], 32, bytes, by decide, by decide, by simp [hlen]⟩]

/-- Serialized frame lists determine their frames. With equal frame
counts, arbitrary appended tails also agree. The transcript pair determines
the domain, 32-byte verifier key digest and frames. The remaining conjuncts
check domain constants and selected encodings before hashing. -/
theorem framed_transcript_injective :
    (∀ ops₁ ops₂ : List FramedOp, encodeOps ops₁ = encodeOps ops₂ → ops₁ = ops₂) ∧
    (∀ (ops₁ ops₂ : List FramedOp) (tail₁ tail₂ : List UInt8),
      ops₁.length = ops₂.length →
      encodeOps ops₁ ++ tail₁ = encodeOps ops₂ ++ tail₂ →
      ops₁ = ops₂ ∧ tail₁ = tail₂) ∧
    (∀ (d₁ d₂ vk₁ vk₂ : List UInt8) (ops₁ ops₂ : List FramedOp),
      vk₁.length = 32 → vk₂.length = 32 →
      encodeTranscript d₁ vk₁ ops₁ = encodeTranscript d₂ vk₂ ops₂ →
      d₁ = d₂ ∧ vk₁ = vk₂ ∧ ops₁ = ops₂) ∧
    (BEGIN_DOMAIN.length = 32 ∧ NONCE_DOMAIN.length = 32 ∧ CASCADE_DOMAIN.length = 32 ∧
     BEGIN_DOMAIN ≠ NONCE_DOMAIN ∧ BEGIN_DOMAIN ≠ CASCADE_DOMAIN ∧ NONCE_DOMAIN ≠ CASCADE_DOMAIN) ∧
    ((∀ limbs : Fin 8 → Nat,
        encodeOps (SpliffTranscriptAction.absorbSlot8 limbs).toOps ≠
        encodeOps ((List.finRange 8).flatMap fun i => (SpliffTranscriptAction.absorbU64 (limbs i)).toOps)) ∧
     (∀ (label data : List UInt8) (hl : label.length < 2 ^ 64) (hd : data.length < 2 ^ 64),
        encodeOps (SpliffTranscriptAction.absorbBytes label data hl hd).toOps ≠
        encodeOps (SpliffTranscriptAction.absorbRings label data hl hd).toOps) ∧
     (∀ (d₁ d₂ : List UInt8) (hd₁ : d₁.length = 32) (hd₂ : d₂.length = 32),
        encodeOps ((SpliffTranscriptAction.squeezeDigest (asciiBytes ['a', 'b']) d₁ (by decide) hd₁).toOps ++
                   (SpliffTranscriptAction.squeezeDigest (asciiBytes ['c']) d₂ (by decide) hd₂).toOps) ≠
        encodeOps ((SpliffTranscriptAction.squeezeDigest (asciiBytes ['a']) d₁ (by decide) hd₁).toOps ++
                   (SpliffTranscriptAction.squeezeDigest (asciiBytes ['b', 'c']) d₂ (by decide) hd₂).toOps)) ∧
     (∀ (tag digest32 : List UInt8) (ht : tag.length < 2 ^ 64) (hd : digest32.length = 32),
        encodeOps (SpliffTranscriptAction.squeezeDigest tag digest32 ht hd).toOps =
          [5] ++ encodeU64LE tag.length ++ tag ++ encodeU64LE 32 ++
          ([6] ++ encodeU64LE 0 ++ encodeU64LE 32 ++ digest32))) := by
  have hseq : ∀ ops₁ ops₂ : List FramedOp, encodeOps ops₁ = encodeOps ops₂ → ops₁ = ops₂ := by
    intro ops₁
    induction ops₁ with
    | nil =>
      intro ops₂ heq
      cases ops₂ with
      | nil => rfl
      | cons op₂ rest₂ => simp [encodeOps, encodeOp] at heq
    | cons op₁ rest₁ ih =>
      intro ops₂ heq
      cases ops₂ with
      | nil => simp [encodeOps, encodeOp] at heq
      | cons op₂ rest₂ =>
        simp only [encodeOps, List.map_cons, List.flatten_cons] at heq
        obtain ⟨hop, hrest⟩ := encodeOp_prefix_free op₁ op₂ _ _ heq
        rw [hop, ih rest₂ hrest]
  have hpref : ∀ (ops₁ ops₂ : List FramedOp) (tail₁ tail₂ : List UInt8),
      ops₁.length = ops₂.length →
      encodeOps ops₁ ++ tail₁ = encodeOps ops₂ ++ tail₂ →
      ops₁ = ops₂ ∧ tail₁ = tail₂ := by
    intro ops₁
    induction ops₁ with
    | nil =>
      intro ops₂ tail₁ tail₂ hlen heq
      cases ops₂ with
      | nil => exact ⟨rfl, heq⟩
      | cons _ _ => simp at hlen
    | cons op₁ rest₁ ih =>
      intro ops₂ tail₁ tail₂ hlen heq
      cases ops₂ with
      | nil => simp at hlen
      | cons op₂ rest₂ =>
        simp only [encodeOps, List.map_cons, List.flatten_cons, List.append_assoc] at heq
        obtain ⟨hop, hrem⟩ := encodeOp_prefix_free op₁ op₂ _ _ heq
        have hlen' : rest₁.length = rest₂.length := by simp at hlen; omega
        obtain ⟨hr, ht⟩ := ih rest₂ tail₁ tail₂ hlen' hrem
        exact ⟨by rw [hop, hr], ht⟩
  refine ⟨hseq, hpref, ?_, by decide +kernel, ?_, ?_, ?_, ?_⟩
  · intro d₁ d₂ vk₁ vk₂ ops₁ ops₂ hvk1 hvk2 heq
    unfold encodeTranscript at heq
    have hd : d₁ = d₂ := congrArg Prod.fst heq
    have hbody : TRANSCRIPT_BANNER ++ (vk₁ ++ encodeOps ops₁) =
        TRANSCRIPT_BANNER ++ (vk₂ ++ encodeOps ops₂) := by
      simpa [List.append_assoc] using congrArg Prod.snd heq
    have htail := (list_append_split_eq rfl hbody).2
    obtain ⟨hvk, hopsBytes⟩ := list_append_split_eq (by omega) htail
    exact ⟨hd, hvk, hseq ops₁ ops₂ hopsBytes⟩
  · intro limbs heq
    have h := hseq _ _ heq
    simp [SpliffTranscriptAction.toOps, List.finRange] at h
  · intro label data hl hd heq
    have h := hseq _ _ heq
    simp [SpliffTranscriptAction.toOps] at h
  · intro d₁ d₂ hd₁ hd₂ heq
    have h := hseq _ _ heq
    simp [SpliffTranscriptAction.toOps] at h
    exact (by decide : asciiBytes ['a', 'b'] ≠ asciiBytes ['a']) h.1
  · intro tag digest32 ht hd
    simp [encodeOps, encodeOp, SpliffTranscriptAction.toOps, List.append_assoc]

/-! ## Section 4: Machine-Checked Concrete v0.3 Parameter-Budget Certificate -/

/-- Terminal dimensions and scalar bounds used by `ProfileBudgetOk`. -/
structure TerminalProfileSpec where
  rank : Nat
  lSec : Nat
  riceK : Nat
  cInf : Nat
  cOp : Nat
  ties : Nat
  dropT : Nat
  maxDataRings : Nat
  maxUnaryQ : Nat

/-- `CompactZk` (tag 1): Whiteout mod-4 profile (`rank=22, l_sec=24, k=24, |c|_∞≤31, ‖c‖_op≤80, TIES=3`). -/
def profileCompactZk : TerminalProfileSpec :=
  { rank := 22, lSec := 24, riceK := 24, cInf := 31, cOp := 80, ties := 3, dropT := 18,
    maxDataRings := V03.dataRings, maxUnaryQ := 24 }

/-- `ZeroAbortZk` (tag 2): Whiteout mod-4 profile (`rank=24, l_sec=26, k=25, |c|_∞≤31, ‖c‖_op≤160, TIES=3`). -/
def profileZeroAbortZk : TerminalProfileSpec :=
  { rank := 24, lSec := 26, riceK := 25, cInf := 31, cOp := 160, ties := 3, dropT := 18,
    maxDataRings := V03.dataRings, maxUnaryQ := 24 }

/-- `StatisticalLhlZk` (tag 3): Three-tie statistical LHL profile (`rank=26, l_sec=78, k=26, |c|_∞≤31, ‖c‖_op≤160, TIES=3`). -/
def profileStatLhlZk : TerminalProfileSpec :=
  { rank := 26, lSec := 78, riceK := 26, cInf := 31, cOp := 160, ties := 3, dropT := 18,
    maxDataRings := V03.dataRings, maxUnaryQ := 24 }

/-- `StatisticalLhlZk72` (tag 4): Legacy wire tag sharing `StatisticalLhlZk` parameters (`rank=26, l_sec=78, k=26, |c|_∞≤31, ‖c‖_op≤160, TIES=3`). -/
def profileStatLhlZk72 : TerminalProfileSpec := profileStatLhlZk

/-- Dedicated three-party direct tag. The 109 rings exclude masks and pads. -/
def profileCoSpliffZk : TerminalProfileSpec :=
  { rank := 26, lSec := 109, riceK := 30, cInf := 31, cOp := 24, ties := 3, dropT := 18,
    maxDataRings := V03.dataRings, maxUnaryQ := 24 }

def ordinarySpec : V03.Ordinary → TerminalProfileSpec
  | .compact => profileCompactZk
  | .zeroAbort => profileZeroAbortZk
  | .statistical => profileStatLhlZk
  | .statistical72 => profileStatLhlZk72

def receiptSpec : V03.Receipt → TerminalProfileSpec
  | .direct p _ => ordinarySpec p
  | .foldedPm60 p _ | .foldedB4 p => { ordinarySpec p with riceK := 26 }
  | .coSpliff => profileCoSpliffZk

/-- `sumcheck::bank_width(profile, rounds, false)`. Statistical tags
count the twelve tie masks inside the salt bank. -/
def bankWidth (r : V03.Receipt) (rounds : Nat) : Nat :=
  let p := receiptSpec r
  let masks := if r.tag = 3 ∨ r.tag = 4 then 0 else 4 * p.ties
  p.lSec + masks + (if rounds = 0 then 0 else rounds + 1)

/-- The width includes the entire bank. Bound the norm using the largest
key stride, even when the prover uses a smaller prefix. The unary quotient
is capped at 24 and the verifier separately enforces |z₁| ≤ 12 · 2^k. -/
def ProfileBudgetOk (prof : TerminalProfileSpec) : Prop :=
  2 * prof.cInf ≤ 63 ∧
  1 ≤ prof.cOp ∧ prof.cOp ≤ 160 ∧ 181 ^ 8 < P60 ∧
  prof.rank ≤ 26 ∧ prof.maxUnaryQ = 24 ∧
  let maxAbs := (prof.maxUnaryQ / 2) * 2 ^ prof.riceK
  maxAbs < P60 / 2 ∧
  let nTot := (prof.maxDataRings + 128 + prof.rank) * 64
  let bzSq := 2 * nTot * 2 ^ (2 * prof.riceK)
  (8 * prof.cOp) * (8 * prof.cOp) * bzSq < (P60 / 2) * (P60 / 2) ∧
  2 ^ (prof.dropT - 1) < 2 ^ prof.riceK ∧
  2 ^ 179 < P60 ^ prof.ties ∧ 2 ^ 128 ≤ P60 ^ prof.ties

/-- All five modeled profiles meet `ProfileBudgetOk`. Distinct bounded
challenge vectors have two-sided invertible differences. The statistical
profile arithmetic checks the displayed size inequalities on every
nonempty support of the eight slots. These inequalities alone give
no distributional statement about the sampler. -/
theorem certified_v03_profiles_budget :
    ProfileBudgetOk profileCompactZk ∧
    ProfileBudgetOk profileZeroAbortZk ∧
    ProfileBudgetOk profileStatLhlZk ∧
    ProfileBudgetOk profileStatLhlZk72 ∧
    ProfileBudgetOk profileCoSpliffZk ∧
    (∀ prof ∈ [profileCompactZk, profileZeroAbortZk, profileStatLhlZk, profileStatLhlZk72, profileCoSpliffZk],
      ∀ (c₁ c₂ : Fin 64 → Int),
        (∀ i, (c₁ i).natAbs ≤ prof.cInf) →
        (∀ i, (c₂ i).natAbs ≤ prof.cInf) →
        (∃ i, c₁ i ≠ c₂ i) →
        let f := intToRq P60 64 (fun i => c₁ i - c₂ i)
        let u := invRq P60 3 ZETA16 f
        mulRq P60 64 f u = oneRq P60 64 ∧ mulRq P60 64 u f = oneRq P60 64) ∧
    ((8 * 1 * (profileStatLhlZk72.lSec + profileStatLhlZk72.rank) - 12) * 18 = 14760 ∧
     8 * 1 * (profileStatLhlZk72.rank + profileStatLhlZk72.ties) * 60 + 256 + 8 = 14184 ∧
     (∀ S : Spliff.ZK.V4.Support, (∃ i, S i) →
       let s := Spliff.ZK.V4.slots S
       8 * s * (profileStatLhlZk72.rank + profileStatLhlZk72.ties) * 60 + 256 + 8 ≤
         (8 * s * (profileStatLhlZk72.lSec + profileStatLhlZk72.rank) - 12) * 18 ∧
       256 * (Spliff.ZK.V4.size 128 * Spliff.ZK.V4.size 128) *
         Spliff.ZK.V4.size (Spliff.ZK.V4.capacity .threeTies S) ≤
         Spliff.ZK.V4.size (Spliff.ZK.V4.entropy .threeTies S))) := by
  refine ⟨by unfold ProfileBudgetOk profileCompactZk; decide +kernel,
    by unfold ProfileBudgetOk profileZeroAbortZk; decide +kernel,
    by unfold ProfileBudgetOk profileStatLhlZk; decide +kernel,
    by unfold ProfileBudgetOk profileStatLhlZk72; decide +kernel,
    by unfold ProfileBudgetOk profileCoSpliffZk; decide +kernel, ?_, by decide, by decide, ?_⟩
  · intro prof hmem c₁ c₂ h1 h2 hdiff
    have hcInf : prof.cInf = 31 := by
      simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
      rcases hmem with rfl | rfl | rfl | rfl | rfl <;> rfl
    rw [hcInf] at h1 h2
    have hnz : ∃ i, c₁ i - c₂ i ≠ 0 := by
      obtain ⟨i, hi⟩ := hdiff
      exact ⟨i, by omega⟩
    have hbd : ∀ i, (c₁ i - c₂ i).natAbs ≤ 63 := by
      intro i
      have a := h1 i
      have b := h2 i
      have htri := Int.natAbs_sub_le (c₁ i) (c₂ i)
      omega
    exact (p60_lyubashevsky_seiler 3 (fun i => c₁ i - c₂ i) hnz hbd).2
  · intro S hn
    have hbud := Spliff.ZK.V4.budget .threeTies S hn
    have hs := Spliff.ZK.stat_lhl_v4_all_255_slot_characters_bound S hn
    dsimp only at hs
    refine ⟨?_, hbud⟩
    change 8 * Spliff.ZK.V4.slots S * (26 + 3) * 60 + 256 + 8 ≤
      (8 * Spliff.ZK.V4.slots S * (78 + 26) - 12) * 18
    unfold Spliff.ZK.V4.slots
    omega

/-! ## Section 5: All-`Bin1` tensor counts (`Bin1 ⊗ Bin1` & `Bin1 ⊗ Bin1 ⊗ Bin1`) -/

section TensorBin1Clearing

open PositiveConeGram.SecurityReduction
set_option exponentiation.threshold 1024

private theorem pow4_pred (n : Nat) (hn : 1 ≤ n) : 4 * 4 ^ (n - 1) = 4 ^ n := by
  cases n with
  | zero => omega
  | succ m => rw [Nat.add_sub_cancel, Nat.pow_succ, Nat.mul_comm]

private theorem sumBin1RowNat_const_ct (M c : Nat) :
    sumBin1RowNat M (fun _ => c) = c * 4 ^ M := by
  induction M with
  | zero => simp [sumBin1RowNat]
  | succ m ih =>
    simp only [sumBin1RowNat, ih, Nat.pow_succ]
    have h4 : c * (4 ^ m * 4) = 4 * (c * 4 ^ m) := by ac_rfl
    omega

private theorem sumBin1RowNat_le_ct : ∀ (M : Nat) (F G : Vec → Nat),
    (∀ row, (∀ i, i < M → row i = 0 ∨ row i = -1 ∨ row i = 1) → F row ≤ G row) →
    sumBin1RowNat M F ≤ sumBin1RowNat M G
  | 0, F, G, h => h _ (fun _ hi => absurd hi (Nat.not_lt_zero _))
  | m + 1, F, G, h => by
    have hstep (x : Int) (hx : x = 0 ∨ x = -1 ∨ x = 1) :
        sumBin1RowNat m (fun j => F (updateAt j m x)) ≤
        sumBin1RowNat m (fun j => G (updateAt j m x)) :=
      sumBin1RowNat_le_ct m _ _ (fun j hj => h (updateAt j m x) (fun i hi => by
        by_cases e : i = m
        · subst e; simpa [updateAt] using hx
        · simpa [updateAt, e] using hj i (by omega)))
    have h0 := hstep 0 (.inl rfl)
    have hm := hstep (-1) (.inr (.inl rfl))
    have hp := hstep 1 (.inr (.inr rfl))
    simp only [sumBin1RowNat]
    omega

private theorem sumBin1RowNat_add_ct (M : Nat) (F G : Vec → Nat) :
    sumBin1RowNat M (fun r => F r + G r) = sumBin1RowNat M F + sumBin1RowNat M G := by
  induction M generalizing F G with
  | zero => rfl
  | succ m ih =>
    simp only [sumBin1RowNat, ih]
    omega

private theorem sumBin1RowNat_mul_right_ct (M : Nat) (F : Vec → Nat) (c : Nat) :
    sumBin1RowNat M (fun r => F r * c) = sumBin1RowNat M F * c := by
  induction M generalizing F with
  | zero => rfl
  | succ m ih =>
    simp only [sumBin1RowNat, ih, Nat.add_mul]

private theorem sumBin1RowNat_swap_ct : ∀ (M1 M2 : Nat) (F : Vec → Vec → Nat),
    sumBin1RowNat M1 (fun b1 => sumBin1RowNat M2 (fun b2 => F b1 b2)) =
    sumBin1RowNat M2 (fun b2 => sumBin1RowNat M1 (fun b1 => F b1 b2))
  | 0, _, _ => rfl
  | m1 + 1, M2, F => by
    simp only [sumBin1RowNat]
    rw [sumBin1RowNat_swap_ct m1 M2, sumBin1RowNat_swap_ct m1 M2, sumBin1RowNat_swap_ct m1 M2,
      ← sumBin1RowNat_add_ct, ← sumBin1RowNat_add_ct, ← sumBin1RowNat_add_ct]

private theorem sumBin1MatNat_const_ct (M R c : Nat) :
    sumBin1MatNat M R (fun _ => c) = c * 4 ^ (R * M) := by
  induction R with
  | zero => simp [sumBin1MatNat]
  | succ r ih =>
    simp only [sumBin1MatNat, ih, sumBin1RowNat_const_ct, Nat.succ_mul, Nat.pow_add]
    ac_rfl

private theorem sumBin1MatNat_mul_right_ct (M : Nat) : ∀ (R : Nat) (F : Mat → Nat) (c : Nat),
    sumBin1MatNat M R (fun J => F J * c) = sumBin1MatNat M R F * c
  | 0, _, _ => rfl
  | r + 1, F, c => by
    simp only [sumBin1MatNat]
    have h : (fun row => sumBin1MatNat M r (fun J => F (updateRow J r row) * c)) =
        (fun row => sumBin1MatNat M r (fun J => F (updateRow J r row)) * c) :=
      funext fun row => sumBin1MatNat_mul_right_ct M r _ c
    rw [h, sumBin1RowNat_mul_right_ct]

private theorem sumBin1MatNat_swap_row_ct (M1 : Nat) : ∀ (R M2 : Nat) (F : Mat → Vec → Nat),
    sumBin1MatNat M1 R (fun J => sumBin1RowNat M2 (fun row => F J row)) =
    sumBin1RowNat M2 (fun row => sumBin1MatNat M1 R (fun J => F J row))
  | 0, _, _ => rfl
  | r + 1, M2, F => by
    simp only [sumBin1MatNat]
    have h : (fun r1 => sumBin1MatNat M1 r (fun J => sumBin1RowNat M2 (fun r2 => F (updateRow J r r1) r2))) =
        (fun r1 => sumBin1RowNat M2 (fun r2 => sumBin1MatNat M1 r (fun J => F (updateRow J r r1) r2))) :=
      funext fun r1 => sumBin1MatNat_swap_row_ct M1 r M2 (fun J r2 => F (updateRow J r r1) r2)
    rw [h, sumBin1RowNat_swap_ct]

private theorem sumBin1RowNat_fiber_bound_ct :
    ∀ (M iStar : Nat), iStar < M → ∀ (F : Vec → Nat) (C : Nat),
      (∀ row : Vec, F (updateAt row iStar 0) + F (updateAt row iStar (-1)) +
        F (updateAt row iStar 1) + F (updateAt row iStar 0) ≤ C) →
      sumBin1RowNat M F ≤ C * 4 ^ (M - 1)
  | 0, _, hi, _, _, _ => by omega
  | m + 1, iStar, hi, F, C, hC => by
    simp only [Nat.add_sub_cancel]
    by_cases heq : iStar = m
    · subst heq
      simp only [sumBin1RowNat]
      rw [← sumBin1RowNat_add_ct, ← sumBin1RowNat_add_ct, ← sumBin1RowNat_add_ct]
      calc sumBin1RowNat iStar (fun j => F (updateAt j iStar 0) + F (updateAt j iStar (-1)) +
              F (updateAt j iStar 1) + F (updateAt j iStar 0))
          ≤ sumBin1RowNat iStar (fun _ => C) := sumBin1RowNat_le_ct iStar _ _ (fun j _ => hC j)
        _ = C * 4 ^ iStar := sumBin1RowNat_const_ct iStar C
    · have hi' : iStar < m := by omega
      have hm1 : (m - 1).succ = m := by omega
      have hcomm (j : Vec) (x y : Int) :
          updateAt (updateAt j iStar y) m x = updateAt (updateAt j m x) iStar y := by
        funext k; unfold updateAt
        by_cases h1 : k = m <;> by_cases h2 : k = iStar <;> simp [h1, h2, heq, Ne.symm heq]
      have hstep (x : Int) :
          sumBin1RowNat m (fun j => F (updateAt j m x)) ≤ C * 4 ^ (m - 1) := by
        apply sumBin1RowNat_fiber_bound_ct m iStar hi' (fun j => F (updateAt j m x)) C
        intro j
        rw [hcomm j x 0, hcomm j x (-1), hcomm j x 1]
        exact hC (updateAt j m x)
      simp only [sumBin1RowNat]
      have h0 := hstep 0; have hm := hstep (-1); have hp := hstep 1
      have hpow : 4 ^ m = 4 ^ (m - 1) * 4 := by rw [← Nat.pow_succ, hm1]
      have h4 : C * (4 ^ (m - 1) * 4) = 4 * (C * 4 ^ (m - 1)) := by ac_rfl
      rw [hpow, h4]
      omega

private theorem ip_updateAt_split (n iStar : Nat) (hi : iStar < n) (row u : Vec) (x : Int) :
    ip n (updateAt row iStar x) u = ip n (updateAt row iStar 0) u + x * u iStar := by
  induction n with
  | zero => omega
  | succ m ih =>
    unfold ip
    rw [sumR, sumR]
    by_cases hEq : iStar = m
    · subst hEq
      have hpref :
          sumR iStar (fun k => updateAt row iStar x k * u k) =
          sumR iStar (fun k => updateAt row iStar 0 k * u k) := by
        have aux : ∀ j, j ≤ iStar →
            sumR j (fun k => updateAt row iStar x k * u k) =
            sumR j (fun k => updateAt row iStar 0 k * u k) := by
          intro j hj; induction j with
          | zero => rfl
          | succ j ihj =>
            rw [sumR, sumR, ihj (by omega)]
            simp [updateAt, show j ≠ iStar by omega]
        exact aux iStar (Nat.le_refl iStar)
      rw [hpref]
      simp only [updateAt, ↓reduceIte, Int.zero_mul, Int.add_zero]
    · have hi' : iStar < m := by omega
      have hih := ih hi'
      unfold ip at hih
      rw [hih]
      simp only [updateAt, show ¬ (m = iStar) by omega, ↓reduceIte]
      omega

private theorem ip_bin1_abs_le (n : Nat) (b u : Vec) (B : Nat)
    (hb : ∀ i, i < n → b i = 0 ∨ b i = -1 ∨ b i = 1)
    (hu : ∀ i, i < n → (u i).natAbs ≤ B) :
    (ip n b u).natAbs ≤ n * B := by
  induction n with
  | zero => simp [ip, sumR]
  | succ m ih =>
    unfold ip at ih ⊢
    rw [sumR, Nat.succ_mul]
    have hprev := ih (fun i hi => hb i (by omega)) (fun i hi => hu i (by omega))
    have hlast : (b m * u m).natAbs ≤ B := by
      have hm := hu m (Nat.lt_succ_self m)
      rcases hb m (Nat.lt_succ_self m) with h0 | h1 | h2
      · rw [h0, Int.zero_mul]; exact Nat.zero_le B
      · rw [h1, Int.neg_one_mul, Int.natAbs_neg]; exact hm
      · rw [h2, Int.one_mul]; exact hm
    exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add hprev hlast)

private theorem ip_mul_mod_eq (q ν n : Nat) (b wMod u : Vec)
    (hcong : ∀ i, i < n → ((ν : Int) * wMod i) % (q : Int) = u i % (q : Int)) :
    ((ν : Int) * ip n b wMod) % (q : Int) = (ip n b u) % (q : Int) := by
  induction n with
  | zero => simp [ip, sumR]
  | succ m ih =>
    unfold ip at ih ⊢
    rw [sumR, sumR, Int.mul_add]
    have hprev := ih (fun i hi => hcong i (by omega))
    have hterm : ((ν : Int) * (b m * wMod m)) % (q : Int) = (b m * u m) % (q : Int) := by
      have hcomm : (ν : Int) * (b m * wMod m) = b m * ((ν : Int) * wMod m) := by grind only
      rw [hcomm, Int.mul_emod, hcong m (Nat.lt_succ_self m), ← Int.mul_emod]
    rw [Int.add_emod, hprev, hterm, ← Int.add_emod]

private theorem nowrap_v1_implies_dvd (q ν B_proj B_sum : Nat) (x y : Int)
    (hq : 0 < q)
    (hcong : ((ν : Int) * x) % (q : Int) = y % (q : Int))
    (hyBnd : y.natAbs ≤ B_sum)
    (hmargin : ν * B_proj + B_sum < q)
    (hpass : (ctrMod q x).natAbs ≤ B_proj) :
    (ν : Int) ∣ y ∧ y.natAbs ≤ ν * B_proj := by
  let c := ctrMod q x
  have hcMod : c % (q : Int) = x % (q : Int) := ctrMod_emod_eq q x hq
  have hdiffMod : ((ν : Int) * c - y) % (q : Int) = 0 := by
    rw [Int.sub_emod, Int.mul_emod, hcMod, ← Int.mul_emod, hcong, Int.sub_self, Int.zero_emod]
  have hdvdQ : (q : Int) ∣ ((ν : Int) * c - y) := Int.dvd_of_emod_eq_zero hdiffMod
  have habs : ((ν : Int) * c - y).natAbs < q := by
    have htri := Int.natAbs_sub_le ((ν : Int) * c) y
    have hmul : ((ν : Int) * c).natAbs ≤ ν * B_proj := by
      rw [Int.natAbs_mul, Int.natAbs_natCast]
      exact Nat.mul_le_mul_left ν hpass
    exact Nat.lt_of_le_of_lt (Nat.le_trans htri (Nat.add_le_add hmul hyBnd)) hmargin
  have heq0 : (ν : Int) * c - y = 0 := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs hdvdQ habs
  have heq : y = (ν : Int) * c := by omega
  refine ⟨⟨c, heq⟩, ?_⟩
  rw [heq, Int.natAbs_mul, Int.natAbs_natCast]
  exact Nat.mul_le_mul_left ν hpass

/-- Count the elementary one-factor Bin1 draws with divisible inner product. -/
def countDiv1D (n ν : Nat) (u : Vec) : Nat :=
  sumBin1RowNat n (fun b => if ((ν : Int) ∣ ip n b u) then 1 else 0)

/-- 1-factor `Bin1` single-row `(V1)` pass predicate `|ctr_q(⟨b, wMod⟩)| ≤ B_proj`. -/
def passV1Row1D (q n B_proj : Nat) (wMod b : Vec) : Bool :=
  decide ((ctrMod q (ip n b wMod)).natAbs ≤ B_proj)

/-- 1-factor `Bin1` single-row `(V1)` pass count over `4^n` coin draws. -/
def countPass1D (q n B_proj : Nat) (wMod : Vec) : Nat :=
  sumBin1RowNat n (fun b => if passV1Row1D q n B_proj wMod b then 1 else 0)

/-- 2-factor tensor inner product `⟨b₁ ⊗ b₂, f⟩ = ∑_{i₂ < n₂} b₂(i₂) ∑_{i₁ < n₁} b₁(i₁) f(i₁, i₂)`. -/
def tensorDot2 (n1 n2 : Nat) (b1 b2 : Vec) (f : Nat → Nat → Int) : Int :=
  ip n2 b2 (fun i2 => ip n1 b1 (fun i1 => f i1 i2))

/-- 2-factor `Bin1 ⊗ Bin1` divisibility clearing count over `4^{n₁ + n₂}` coin draws. -/
def countDiv2D (n1 n2 ν : Nat) (u : Nat → Nat → Int) : Nat :=
  sumBin1RowNat n1 (fun b1 => sumBin1RowNat n2 (fun b2 =>
    if ((ν : Int) ∣ tensorDot2 n1 n2 b1 b2 u) then 1 else 0))

/-- 2-factor `Bin1 ⊗ Bin1` single-row `(V1)` pass predicate. -/
def passV1Row2D (q n1 n2 B_proj : Nat) (wMod : Nat → Nat → Int) (b1 b2 : Vec) : Bool :=
  decide ((ctrMod q (tensorDot2 n1 n2 b1 b2 wMod)).natAbs ≤ B_proj)

/-- 2-factor `Bin1 ⊗ Bin1` single-row `(V1)` pass count over `4^{n₁ + n₂}` coin draws. -/
def countPass2D (q n1 n2 B_proj : Nat) (wMod : Nat → Nat → Int) : Nat :=
  sumBin1RowNat n1 (fun b1 => sumBin1RowNat n2 (fun b2 =>
    if passV1Row2D q n1 n2 B_proj wMod b1 b2 then 1 else 0))

/-- 2-factor `Bin1 ⊗ Bin1` `R`-independent-row joint `(V1)` pass count over `4^{R(n₁ + n₂)}` draws. -/
def countPass2D_R (q n1 n2 R B_proj : Nat) (wMod : Nat → Nat → Int) : Nat :=
  sumBin1MatNat n1 R (fun B1 => sumBin1MatNat n2 R (fun B2 =>
    if allRangeBool R (fun r => passV1Row2D q n1 n2 B_proj wMod (B1 r) (B2 r)) then 1 else 0))

/-- 3-factor tensor inner product `⟨b₁ ⊗ b₂ ⊗ b₃, f⟩`. -/
def tensorDot3 (n1 n2 n3 : Nat) (b1 b2 b3 : Vec) (f : Nat → Nat → Nat → Int) : Int :=
  ip n3 b3 (fun i3 => tensorDot2 n1 n2 b1 b2 (fun i1 i2 => f i1 i2 i3))

private theorem swapAxis (m n : Nat) (a b : Vec) (f : Nat → Nat → Int) :
    ip m a (fun i => ip n b (f i)) = ip n b (fun j => ip m a (fun i => f i j)) := by
  unfold ip
  simp only [← sumR_mul_left_ext]
  rw [swapSumR m n (fun i j => a i * (b j * f i j))]
  apply sumR_congr_ext
  intro j _
  apply sumR_congr_ext
  intro i _
  ac_rfl

/-- Rust contracts the low bits (b3) first, then multiplies by the
two outer signs. The indexing order is i3, i2, i1 from low to high. -/
theorem tensorDot3_cpu (n1 n2 n3 : Nat) (s1 s2 b3 : Vec) (f : Nat → Nat → Nat → Int) :
    tensorDot3 n1 n2 n3 s1 s2 b3 f =
      sumR n1 (fun i => sumR n2 (fun j => (s1 i * s2 j) * ip n3 b3 (f i j))) := by
  unfold tensorDot3 tensorDot2
  rw [swapAxis n3 n2 b3 s2 (fun k j => ip n1 s1 (fun i => f i j k))]
  have inner (j : Nat) := swapAxis n3 n1 b3 s1 (fun k i => f i j k)
  simp only [inner]
  rw [swapAxis n2 n1 s2 s1 (fun j i => ip n3 b3 (f i j))]
  simp only [ip, ← sumR_mul_left_ext, Int.mul_assoc]

/-- 3-factor `Bin1 ⊗ Bin1 ⊗ Bin1` divisibility clearing count over `4^{n₁ + n₂ + n₃}` coin draws. -/
def countDiv3D (n1 n2 n3 ν : Nat) (u : Nat → Nat → Nat → Int) : Nat :=
  sumBin1RowNat n1 (fun b1 => sumBin1RowNat n2 (fun b2 => sumBin1RowNat n3 (fun b3 =>
    if ((ν : Int) ∣ tensorDot3 n1 n2 n3 b1 b2 b3 u) then 1 else 0)))

/-- 3-factor `Bin1 ⊗ Bin1 ⊗ Bin1` single-row `(V1)` pass predicate. -/
def passV1Row3D (q n1 n2 n3 B_proj : Nat) (wMod : Nat → Nat → Nat → Int) (b1 b2 b3 : Vec) : Bool :=
  decide ((ctrMod q (tensorDot3 n1 n2 n3 b1 b2 b3 wMod)).natAbs ≤ B_proj)

/-- 3-factor `Bin1 ⊗ Bin1 ⊗ Bin1` single-row `(V1)` pass count over `4^{n₁ + n₂ + n₃}` coin draws. -/
def countPass3D (q n1 n2 n3 B_proj : Nat) (wMod : Nat → Nat → Nat → Int) : Nat :=
  sumBin1RowNat n1 (fun b1 => sumBin1RowNat n2 (fun b2 => sumBin1RowNat n3 (fun b3 =>
    if passV1Row3D q n1 n2 n3 B_proj wMod b1 b2 b3 then 1 else 0)))

/-- 3-factor `Bin1 ⊗ Bin1 ⊗ Bin1` `R`-independent-row joint `(V1)` pass count over `4^{R(n₁ + n₂ + n₃)}` draws. -/
def countPass3D_R (q n1 n2 n3 R B_proj : Nat) (wMod : Nat → Nat → Nat → Int) : Nat :=
  sumBin1MatNat n1 R (fun B1 => sumBin1MatNat n2 R (fun B2 => sumBin1MatNat n3 R (fun B3 =>
    if allRangeBool R (fun r => passV1Row3D q n1 n2 n3 B_proj wMod (B1 r) (B2 r) (B3 r)) then 1 else 0)))

private theorem countDiv1D_le (n ν iStar : Nat) (u : Vec)
    (hi : iStar < n) (hnd : ¬ ((ν : Int) ∣ u iStar)) :
    countDiv1D n ν u ≤ 2 * 4 ^ (n - 1) := by
  unfold countDiv1D
  apply sumBin1RowNat_fiber_bound_ct n iStar hi _ 2
  intro row
  let S := ip n (updateAt row iStar 0) u
  have h0 : ip n (updateAt row iStar 0) u = S := rfl
  have hm : ip n (updateAt row iStar (-1)) u = S - u iStar := by
    rw [ip_updateAt_split n iStar hi row u (-1)]; omega
  have hp : ip n (updateAt row iStar 1) u = S + u iStar := by
    rw [ip_updateAt_split n iStar hi row u 1]; omega
  rw [h0, hm, hp]
  by_cases hS : (ν : Int) ∣ S
  · have hnm : ¬ ((ν : Int) ∣ (S - u iStar)) := by
      intro hd; apply hnd
      obtain ⟨k1, hk1⟩ := hS; obtain ⟨k2, hk2⟩ := hd
      exact ⟨k1 - k2, by rw [Int.mul_sub]; omega⟩
    have hnp : ¬ ((ν : Int) ∣ (S + u iStar)) := by
      intro hd; apply hnd
      obtain ⟨k1, hk1⟩ := hS; obtain ⟨k2, hk2⟩ := hd
      exact ⟨k2 - k1, by rw [Int.mul_sub]; omega⟩
    rw [ite_eq_left hS, ite_eq_right hnm, ite_eq_right hnp]
    omega
  · rw [ite_eq_right hS]
    split <;> split <;> omega

private theorem countDiv2D_le (n1 n2 ν i1Star i2Star : Nat) (u : Nat → Nat → Int)
    (hi1 : i1Star < n1) (hi2 : i2Star < n2) (hnd : ¬ ((ν : Int) ∣ u i1Star i2Star)) :
    4 * countDiv2D n1 n2 ν u ≤ 3 * 4 ^ (n1 + n2) := by
  unfold countDiv2D
  have hinner (b1 : Vec) :
      sumBin1RowNat n2 (fun b2 => if ((ν : Int) ∣ tensorDot2 n1 n2 b1 b2 u) then 1 else 0) ≤
        2 * 4 ^ (n2 - 1) +
        (if ((ν : Int) ∣ ip n1 b1 (fun i1 => u i1 i2Star)) then 1 else 0) * (2 * 4 ^ (n2 - 1)) := by
    by_cases hbad : (ν : Int) ∣ ip n1 b1 (fun i1 => u i1 i2Star)
    · rw [ite_eq_left hbad, Nat.one_mul]
      have htriv :
          sumBin1RowNat n2 (fun b2 => if ((ν : Int) ∣ tensorDot2 n1 n2 b1 b2 u) then 1 else 0) ≤
            4 ^ n2 := by
        calc sumBin1RowNat n2 (fun b2 => if ((ν : Int) ∣ tensorDot2 n1 n2 b1 b2 u) then 1 else 0)
            ≤ sumBin1RowNat n2 (fun _ => 1) :=
              sumBin1RowNat_le_ct n2 _ _ (fun _ _ => by split <;> omega)
          _ = 1 * 4 ^ n2 := sumBin1RowNat_const_ct n2 1
          _ = 4 ^ n2 := Nat.one_mul _
      have h4 : 4 ^ n2 = 2 * 4 ^ (n2 - 1) + 2 * 4 ^ (n2 - 1) := by
        have hp := pow4_pred n2 (by omega)
        omega
      omega
    · rw [ite_eq_right hbad, Nat.zero_mul, Nat.add_zero]
      exact countDiv1D_le n2 ν i2Star (fun i2 => ip n1 b1 (fun i1 => u i1 i2)) hi2 hbad
  have houter := sumBin1RowNat_le_ct n1 _ _ (fun b1 _ => hinner b1)
  rw [sumBin1RowNat_add_ct, sumBin1RowNat_const_ct, sumBin1RowNat_mul_right_ct] at houter
  have hbad1 := countDiv1D_le n1 ν i1Star (fun i1 => u i1 i2Star) hi1 hnd
  unfold countDiv1D at hbad1
  have hstep : countDiv2D n1 n2 ν u ≤
      2 * 4 ^ (n2 - 1) * 4 ^ n1 + 2 * 4 ^ (n1 - 1) * (2 * 4 ^ (n2 - 1)) := by
    unfold countDiv2D
    exact Nat.le_trans houter (Nat.add_le_add_left (Nat.mul_le_mul_right _ hbad1) _)
  have hpow1 : 4 * 4 ^ (n1 - 1) = 4 ^ n1 := pow4_pred n1 (by omega)
  have hpow2 : 4 * 4 ^ (n2 - 1) = 4 ^ n2 := pow4_pred n2 (by omega)
  have hA : 4 * (2 * 4 ^ (n2 - 1) * 4 ^ n1) = 2 * 4 ^ (n1 + n2) := by
    rw [Nat.pow_add]
    calc 4 * (2 * 4 ^ (n2 - 1) * 4 ^ n1)
        = 2 * (4 ^ n1 * (4 * 4 ^ (n2 - 1))) := by ac_rfl
      _ = 2 * (4 ^ n1 * 4 ^ n2) := by rw [hpow2]
  have hB : 4 * (2 * 4 ^ (n1 - 1) * (2 * 4 ^ (n2 - 1))) = 4 ^ (n1 + n2) := by
    rw [Nat.pow_add]
    have h44 : 4 * (2 * 4 ^ (n1 - 1) * (2 * 4 ^ (n2 - 1))) =
        (4 * 4 ^ (n1 - 1)) * (4 * 4 ^ (n2 - 1)) := by
      have h22 : (2 : Nat) * 2 = 4 := rfl
      calc 4 * (2 * 4 ^ (n1 - 1) * (2 * 4 ^ (n2 - 1)))
          = (2 * 2) * 4 ^ (n1 - 1) * (4 * 4 ^ (n2 - 1)) := by ac_rfl
        _ = (4 * 4 ^ (n1 - 1)) * (4 * 4 ^ (n2 - 1)) := by rw [h22]
    rw [h44, hpow1, hpow2]
  have h4 := Nat.mul_le_mul_left 4 hstep
  rw [Nat.mul_add, hA, hB] at h4
  have hsum : 2 * 4 ^ (n1 + n2) + 4 ^ (n1 + n2) = 3 * 4 ^ (n1 + n2) := by omega
  exact hsum ▸ h4

private theorem countDiv3D_le (n1 n2 n3 ν i1Star i2Star i3Star : Nat) (u : Nat → Nat → Nat → Int)
    (hi1 : i1Star < n1) (hi2 : i2Star < n2) (hi3 : i3Star < n3)
    (hnd : ¬ ((ν : Int) ∣ u i1Star i2Star i3Star)) :
    8 * countDiv3D n1 n2 n3 ν u ≤ 7 * 4 ^ (n1 + n2 + n3) := by
  have hinner (b1 b2 : Vec) :
      sumBin1RowNat n3 (fun b3 => if ((ν : Int) ∣ tensorDot3 n1 n2 n3 b1 b2 b3 u) then 1 else 0) ≤
        2 * 4 ^ (n3 - 1) +
        (if ((ν : Int) ∣ tensorDot2 n1 n2 b1 b2 (fun i1 i2 => u i1 i2 i3Star)) then 1 else 0) *
          (2 * 4 ^ (n3 - 1)) := by
    by_cases hbad : (ν : Int) ∣ tensorDot2 n1 n2 b1 b2 (fun i1 i2 => u i1 i2 i3Star)
    · rw [ite_eq_left hbad, Nat.one_mul]
      have htriv :
          sumBin1RowNat n3 (fun b3 => if ((ν : Int) ∣ tensorDot3 n1 n2 n3 b1 b2 b3 u) then 1 else 0) ≤
            4 ^ n3 := by
        calc sumBin1RowNat n3 (fun b3 => if ((ν : Int) ∣ tensorDot3 n1 n2 n3 b1 b2 b3 u) then 1 else 0)
            ≤ sumBin1RowNat n3 (fun _ => 1) :=
              sumBin1RowNat_le_ct n3 _ _ (fun _ _ => by split <;> omega)
          _ = 1 * 4 ^ n3 := sumBin1RowNat_const_ct n3 1
          _ = 4 ^ n3 := Nat.one_mul _
      have h4 : 4 ^ n3 = 2 * 4 ^ (n3 - 1) + 2 * 4 ^ (n3 - 1) := by
        have hp := pow4_pred n3 (by omega)
        omega
      omega
    · rw [ite_eq_right hbad, Nat.zero_mul, Nat.add_zero]
      exact countDiv1D_le n3 ν i3Star (fun i3 => tensorDot2 n1 n2 b1 b2 (fun i1 i2 => u i1 i2 i3)) hi3 hbad
  have hmid :
      countDiv3D n1 n2 n3 ν u ≤
      sumBin1RowNat n1 (fun b1 => sumBin1RowNat n2 (fun b2 =>
        2 * 4 ^ (n3 - 1) +
        (if ((ν : Int) ∣ tensorDot2 n1 n2 b1 b2 (fun i1 i2 => u i1 i2 i3Star)) then 1 else 0) *
          (2 * 4 ^ (n3 - 1)))) :=
    sumBin1RowNat_le_ct n1 _ _ (fun b1 _ => sumBin1RowNat_le_ct n2 _ _ (fun b2 _ => hinner b1 b2))
  have hsimp :
      sumBin1RowNat n1 (fun b1 => sumBin1RowNat n2 (fun b2 =>
        2 * 4 ^ (n3 - 1) +
        (if ((ν : Int) ∣ tensorDot2 n1 n2 b1 b2 (fun i1 i2 => u i1 i2 i3Star)) then 1 else 0) *
          (2 * 4 ^ (n3 - 1)))) =
      2 * 4 ^ (n3 - 1) * 4 ^ n2 * 4 ^ n1 +
      countDiv2D n1 n2 ν (fun i1 i2 => u i1 i2 i3Star) * (2 * 4 ^ (n3 - 1)) := by
    have hinnerEq : (fun b1 => sumBin1RowNat n2 (fun b2 =>
        2 * 4 ^ (n3 - 1) +
        (if ((ν : Int) ∣ tensorDot2 n1 n2 b1 b2 (fun i1 i2 => u i1 i2 i3Star)) then 1 else 0) *
          (2 * 4 ^ (n3 - 1)))) =
      (fun b1 => 2 * 4 ^ (n3 - 1) * 4 ^ n2 +
        sumBin1RowNat n2 (fun b2 =>
          if ((ν : Int) ∣ tensorDot2 n1 n2 b1 b2 (fun i1 i2 => u i1 i2 i3Star)) then 1 else 0) *
          (2 * 4 ^ (n3 - 1))) := by
      funext b1
      rw [sumBin1RowNat_add_ct, sumBin1RowNat_const_ct, sumBin1RowNat_mul_right_ct]
    rw [hinnerEq, sumBin1RowNat_add_ct, sumBin1RowNat_const_ct, sumBin1RowNat_mul_right_ct]
    rfl
  rw [hsimp] at hmid
  have h2d := countDiv2D_le n1 n2 ν i1Star i2Star (fun i1 i2 => u i1 i2 i3Star) hi1 hi2 hnd
  have hpow3 : 4 * 4 ^ (n3 - 1) = 4 ^ n3 := pow4_pred n3 (by omega)
  have h16 : (8 : Nat) * 2 = 4 * 4 := rfl
  have h8 := Nat.mul_le_mul_left 8 hmid
  rw [Nat.mul_add] at h8
  have hA : 8 * (2 * 4 ^ (n3 - 1) * 4 ^ n2 * 4 ^ n1) = 4 * 4 ^ (n1 + n2 + n3) := by
    rw [Nat.pow_add, Nat.pow_add]
    calc 8 * (2 * 4 ^ (n3 - 1) * 4 ^ n2 * 4 ^ n1)
        = (8 * 2) * (4 ^ n1 * 4 ^ n2 * 4 ^ (n3 - 1)) := by ac_rfl
      _ = (4 * 4) * (4 ^ n1 * 4 ^ n2 * 4 ^ (n3 - 1)) := by rw [h16]
      _ = 4 * (4 ^ n1 * 4 ^ n2 * (4 * 4 ^ (n3 - 1))) := by ac_rfl
      _ = 4 * (4 ^ n1 * 4 ^ n2 * 4 ^ n3) := by rw [hpow3]
  have hB : 8 * (countDiv2D n1 n2 ν (fun i1 i2 => u i1 i2 i3Star) * (2 * 4 ^ (n3 - 1))) ≤
      3 * 4 ^ (n1 + n2 + n3) := by
    have heq : 8 * (countDiv2D n1 n2 ν (fun i1 i2 => u i1 i2 i3Star) * (2 * 4 ^ (n3 - 1))) =
        (4 * countDiv2D n1 n2 ν (fun i1 i2 => u i1 i2 i3Star)) * (4 * 4 ^ (n3 - 1)) := by
      calc 8 * (countDiv2D n1 n2 ν (fun i1 i2 => u i1 i2 i3Star) * (2 * 4 ^ (n3 - 1)))
          = (8 * 2) * (countDiv2D n1 n2 ν (fun i1 i2 => u i1 i2 i3Star) * 4 ^ (n3 - 1)) := by ac_rfl
        _ = (4 * 4) * (countDiv2D n1 n2 ν (fun i1 i2 => u i1 i2 i3Star) * 4 ^ (n3 - 1)) := by rw [h16]
        _ = (4 * countDiv2D n1 n2 ν (fun i1 i2 => u i1 i2 i3Star)) * (4 * 4 ^ (n3 - 1)) := by ac_rfl
    rw [heq, hpow3, Nat.pow_add]
    have hmul := Nat.mul_le_mul_right (4 ^ n3) h2d
    exact Nat.le_trans hmul (Nat.le_of_eq (by ac_rfl))
  rw [hA] at h8
  omega

private theorem countPass2D_R_eq_pow (q n1 n2 B_proj : Nat) (wMod : Nat → Nat → Int) :
    ∀ R : Nat, countPass2D_R q n1 n2 R B_proj wMod = (countPass2D q n1 n2 B_proj wMod) ^ R
  | 0 => by simp [countPass2D_R, sumBin1MatNat, allRangeBool]
  | r + 1 => by
    unfold countPass2D_R
    simp only [sumBin1MatNat]
    have hswap : ∀ b1 : Vec,
        sumBin1MatNat n1 r (fun B1 => sumBin1RowNat n2 (fun b2 => sumBin1MatNat n2 r (fun B2 =>
          if allRangeBool (r + 1) (fun k => passV1Row2D q n1 n2 B_proj wMod
            (updateRow B1 r b1 k) (updateRow B2 r b2 k)) then 1 else 0))) =
        sumBin1RowNat n2 (fun b2 => sumBin1MatNat n1 r (fun B1 => sumBin1MatNat n2 r (fun B2 =>
          if allRangeBool (r + 1) (fun k => passV1Row2D q n1 n2 B_proj wMod
            (updateRow B1 r b1 k) (updateRow B2 r b2 k)) then 1 else 0))) :=
      fun b1 => sumBin1MatNat_swap_row_ct n1 r n2 _
    have hfn1 : (fun b1 => sumBin1MatNat n1 r (fun B1 => sumBin1RowNat n2 (fun b2 =>
        sumBin1MatNat n2 r (fun B2 =>
          if allRangeBool (r + 1) (fun k => passV1Row2D q n1 n2 B_proj wMod
            (updateRow B1 r b1 k) (updateRow B2 r b2 k)) then 1 else 0)))) =
      (fun b1 => sumBin1RowNat n2 (fun b2 =>
        (if passV1Row2D q n1 n2 B_proj wMod b1 b2 then 1 else 0) *
          (countPass2D q n1 n2 B_proj wMod) ^ r)) := by
      funext b1
      rw [hswap b1]
      congr 1; funext b2
      have hcongr (B1 B2 : Mat) :
          allRangeBool (r + 1) (fun k => passV1Row2D q n1 n2 B_proj wMod
            (updateRow B1 r b1 k) (updateRow B2 r b2 k)) =
          (allRangeBool r (fun k => passV1Row2D q n1 n2 B_proj wMod (B1 k) (B2 k)) &&
            passV1Row2D q n1 n2 B_proj wMod b1 b2) := by
        simp only [allRangeBool]
        have hpref : ∀ m, m ≤ r →
            allRangeBool m (fun k => passV1Row2D q n1 n2 B_proj wMod
              (updateRow B1 r b1 k) (updateRow B2 r b2 k)) =
            allRangeBool m (fun k => passV1Row2D q n1 n2 B_proj wMod (B1 k) (B2 k)) := by
          intro m hm; induction m with
          | zero => rfl
          | succ m ihm =>
            rw [allRangeBool, allRangeBool, ihm (by omega)]
            simp only [updateRow, show m ≠ r by omega, ↓reduceIte]
        rw [hpref r (Nat.le_refl r)]; simp [updateRow]
      by_cases hp : passV1Row2D q n1 n2 B_proj wMod b1 b2 = true
      · have hEq : (fun B1 => sumBin1MatNat n2 r (fun B2 =>
            if allRangeBool (r + 1) (fun k => passV1Row2D q n1 n2 B_proj wMod
              (updateRow B1 r b1 k) (updateRow B2 r b2 k)) then 1 else 0)) =
          (fun B1 => sumBin1MatNat n2 r (fun B2 =>
            if allRangeBool r (fun k => passV1Row2D q n1 n2 B_proj wMod (B1 k) (B2 k)) then 1 else 0)) := by
          funext B1; congr 1; funext B2; rw [hcongr B1 B2, hp, Bool.and_true]
        rw [hEq, hp, ite_eq_left rfl, Nat.one_mul]
        exact countPass2D_R_eq_pow q n1 n2 B_proj wMod r
      · have hpf : passV1Row2D q n1 n2 B_proj wMod b1 b2 = false := Bool.eq_false_iff.mpr hp
        have hEq : (fun B1 => sumBin1MatNat n2 r (fun B2 =>
            if allRangeBool (r + 1) (fun k => passV1Row2D q n1 n2 B_proj wMod
              (updateRow B1 r b1 k) (updateRow B2 r b2 k)) then 1 else 0)) =
          (fun _ => sumBin1MatNat n2 r (fun _ => 0)) := by
          funext B1; congr 1; funext B2; rw [hcongr B1 B2, hpf, Bool.and_false]; rfl
        rw [hEq]
        simp only [sumBin1MatNat_const_ct, Nat.zero_mul, hpf]
        simp
    rw [hfn1]
    have hmul : (fun b1 => sumBin1RowNat n2 (fun b2 =>
        (if passV1Row2D q n1 n2 B_proj wMod b1 b2 then 1 else 0) *
          (countPass2D q n1 n2 B_proj wMod) ^ r)) =
      (fun b1 => sumBin1RowNat n2 (fun b2 =>
        if passV1Row2D q n1 n2 B_proj wMod b1 b2 then 1 else 0) *
          (countPass2D q n1 n2 B_proj wMod) ^ r) :=
      funext fun b1 => sumBin1RowNat_mul_right_ct n2 _ _
    rw [hmul, sumBin1RowNat_mul_right_ct, Nat.pow_succ, Nat.mul_comm]
    rfl

private theorem countPass3D_R_eq_pow (q n1 n2 n3 B_proj : Nat) (wMod : Nat → Nat → Nat → Int) :
    ∀ R : Nat, countPass3D_R q n1 n2 n3 R B_proj wMod = (countPass3D q n1 n2 n3 B_proj wMod) ^ R
  | 0 => by simp [countPass3D_R, sumBin1MatNat, allRangeBool]
  | r + 1 => by
    unfold countPass3D_R
    simp only [sumBin1MatNat]
    have hfn1 : (fun b1 => sumBin1MatNat n1 r (fun B1 => sumBin1RowNat n2 (fun b2 =>
        sumBin1MatNat n2 r (fun B2 => sumBin1RowNat n3 (fun b3 => sumBin1MatNat n3 r (fun B3 =>
          if allRangeBool (r + 1) (fun k => passV1Row3D q n1 n2 n3 B_proj wMod
            (updateRow B1 r b1 k) (updateRow B2 r b2 k) (updateRow B3 r b3 k)) then 1 else 0)))))) =
      (fun b1 => sumBin1RowNat n2 (fun b2 => sumBin1RowNat n3 (fun b3 =>
        (if passV1Row3D q n1 n2 n3 B_proj wMod b1 b2 b3 then 1 else 0) *
          (countPass3D q n1 n2 n3 B_proj wMod) ^ r))) := by
      funext b1
      rw [sumBin1MatNat_swap_row_ct n1 r n2]
      congr 1; funext b2
      have hswap2 : ∀ B1 : Mat,
          sumBin1MatNat n2 r (fun B2 => sumBin1RowNat n3 (fun b3 => sumBin1MatNat n3 r (fun B3 =>
            if allRangeBool (r + 1) (fun k => passV1Row3D q n1 n2 n3 B_proj wMod
              (updateRow B1 r b1 k) (updateRow B2 r b2 k) (updateRow B3 r b3 k)) then 1 else 0))) =
          sumBin1RowNat n3 (fun b3 => sumBin1MatNat n2 r (fun B2 => sumBin1MatNat n3 r (fun B3 =>
            if allRangeBool (r + 1) (fun k => passV1Row3D q n1 n2 n3 B_proj wMod
              (updateRow B1 r b1 k) (updateRow B2 r b2 k) (updateRow B3 r b3 k)) then 1 else 0))) :=
        fun B1 => sumBin1MatNat_swap_row_ct n2 r n3 _
      have h1 : (fun B1 => sumBin1MatNat n2 r (fun B2 => sumBin1RowNat n3 (fun b3 =>
          sumBin1MatNat n3 r (fun B3 =>
            if allRangeBool (r + 1) (fun k => passV1Row3D q n1 n2 n3 B_proj wMod
              (updateRow B1 r b1 k) (updateRow B2 r b2 k) (updateRow B3 r b3 k)) then 1 else 0)))) =
        (fun B1 => sumBin1RowNat n3 (fun b3 => sumBin1MatNat n2 r (fun B2 =>
          sumBin1MatNat n3 r (fun B3 =>
            if allRangeBool (r + 1) (fun k => passV1Row3D q n1 n2 n3 B_proj wMod
              (updateRow B1 r b1 k) (updateRow B2 r b2 k) (updateRow B3 r b3 k)) then 1 else 0)))) :=
        funext hswap2
      rw [h1, sumBin1MatNat_swap_row_ct n1 r n3]
      congr 1; funext b3
      have hcongr (B1 B2 B3 : Mat) :
          allRangeBool (r + 1) (fun k => passV1Row3D q n1 n2 n3 B_proj wMod
            (updateRow B1 r b1 k) (updateRow B2 r b2 k) (updateRow B3 r b3 k)) =
          (allRangeBool r (fun k => passV1Row3D q n1 n2 n3 B_proj wMod (B1 k) (B2 k) (B3 k)) &&
            passV1Row3D q n1 n2 n3 B_proj wMod b1 b2 b3) := by
        simp only [allRangeBool]
        have hpref : ∀ m, m ≤ r →
            allRangeBool m (fun k => passV1Row3D q n1 n2 n3 B_proj wMod
              (updateRow B1 r b1 k) (updateRow B2 r b2 k) (updateRow B3 r b3 k)) =
            allRangeBool m (fun k => passV1Row3D q n1 n2 n3 B_proj wMod (B1 k) (B2 k) (B3 k)) := by
          intro m hm; induction m with
          | zero => rfl
          | succ m ihm =>
            rw [allRangeBool, allRangeBool, ihm (by omega)]
            simp only [updateRow, show m ≠ r by omega, ↓reduceIte]
        rw [hpref r (Nat.le_refl r)]; simp [updateRow]
      by_cases hp : passV1Row3D q n1 n2 n3 B_proj wMod b1 b2 b3 = true
      · have hEq : (fun B1 => sumBin1MatNat n2 r (fun B2 => sumBin1MatNat n3 r (fun B3 =>
            if allRangeBool (r + 1) (fun k => passV1Row3D q n1 n2 n3 B_proj wMod
              (updateRow B1 r b1 k) (updateRow B2 r b2 k) (updateRow B3 r b3 k)) then 1 else 0))) =
          (fun B1 => sumBin1MatNat n2 r (fun B2 => sumBin1MatNat n3 r (fun B3 =>
            if allRangeBool r (fun k => passV1Row3D q n1 n2 n3 B_proj wMod (B1 k) (B2 k) (B3 k))
            then 1 else 0))) := by
          funext B1; congr 1; funext B2; congr 1; funext B3; rw [hcongr B1 B2 B3, hp, Bool.and_true]
        rw [hEq, hp, ite_eq_left rfl, Nat.one_mul]
        exact countPass3D_R_eq_pow q n1 n2 n3 B_proj wMod r
      · have hpf : passV1Row3D q n1 n2 n3 B_proj wMod b1 b2 b3 = false := Bool.eq_false_iff.mpr hp
        have hEq : (fun B1 => sumBin1MatNat n2 r (fun B2 => sumBin1MatNat n3 r (fun B3 =>
            if allRangeBool (r + 1) (fun k => passV1Row3D q n1 n2 n3 B_proj wMod
              (updateRow B1 r b1 k) (updateRow B2 r b2 k) (updateRow B3 r b3 k)) then 1 else 0))) =
          (fun _ => sumBin1MatNat n2 r (fun _ => sumBin1MatNat n3 r (fun _ => 0))) := by
          funext B1; congr 1; funext B2; congr 1; funext B3; rw [hcongr B1 B2 B3, hpf, Bool.and_false]; rfl
        rw [hEq]
        simp only [sumBin1MatNat_const_ct, Nat.zero_mul, hpf]
        simp
    rw [hfn1]
    have hmul : (fun b1 => sumBin1RowNat n2 (fun b2 => sumBin1RowNat n3 (fun b3 =>
        (if passV1Row3D q n1 n2 n3 B_proj wMod b1 b2 b3 then 1 else 0) *
          (countPass3D q n1 n2 n3 B_proj wMod) ^ r))) =
      (fun b1 => sumBin1RowNat n2 (fun b2 => sumBin1RowNat n3 (fun b3 =>
        if passV1Row3D q n1 n2 n3 B_proj wMod b1 b2 b3 then 1 else 0)) *
          (countPass3D q n1 n2 n3 B_proj wMod) ^ r) := by
      funext b1
      have h2 : (fun b2 => sumBin1RowNat n3 (fun b3 =>
          (if passV1Row3D q n1 n2 n3 B_proj wMod b1 b2 b3 then 1 else 0) *
            (countPass3D q n1 n2 n3 B_proj wMod) ^ r)) =
        (fun b2 => sumBin1RowNat n3 (fun b3 =>
          if passV1Row3D q n1 n2 n3 B_proj wMod b1 b2 b3 then 1 else 0) *
            (countPass3D q n1 n2 n3 B_proj wMod) ^ r) :=
        funext fun b2 => sumBin1RowNat_mul_right_ct n3 _ _
      rw [h2, sumBin1RowNat_mul_right_ct]
    rw [hmul, sumBin1RowNat_mul_right_ct, Nat.pow_succ, Nat.mul_comm]
    rfl

private theorem pow3_384_lt : 3 ^ 384 * 2 ^ 159 < 4 ^ 384 := by
  have hbase : 3 ^ 128 * 2 ^ 53 < 4 ^ 128 := by decide +kernel
  have h3 := Nat.pow_lt_pow_left hbase (by decide : 3 ≠ 0)
  rw [Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul, ← Nat.pow_mul] at h3
  exact h3

private theorem pow3_512_lt : 3 ^ 512 * 2 ^ 212 < 4 ^ 512 := by
  have hbase : 3 ^ 128 * 2 ^ 53 < 4 ^ 128 := by decide +kernel
  have h4 := Nat.pow_lt_pow_left hbase (by decide : 4 ≠ 0)
  rw [Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul, ← Nat.pow_mul] at h4
  exact h4

private theorem pow7_688_lt : 7 ^ 688 * 2 ^ 132 < 8 ^ 688 := by
  have hbase : 7 ^ 172 * 2 ^ 33 < 8 ^ 172 := by decide +kernel
  have h4 := Nat.pow_lt_pow_left hbase (by decide : 4 ≠ 0)
  rw [Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul, ← Nat.pow_mul] at h4
  exact h4

private theorem pow7_768_lt : 7 ^ 768 * 2 ^ 147 < 8 ^ 768 := by
  have hbase : 7 ^ 256 * 2 ^ 49 < 8 ^ 256 := by decide +kernel
  have h3 := Nat.pow_lt_pow_left hbase (by decide : 3 ≠ 0)
  rw [Nat.mul_pow, ← Nat.pow_mul, ← Nat.pow_mul, ← Nat.pow_mul] at h3
  exact h3

set_option exponentiation.threshold 4096 in
private theorem pow7_1024_lt : 7 ^ 1024 * 2 ^ 197 < 8 ^ 1024 := by decide +kernel

/-- Deployed `B4` 2-prime product modulus `2013265921 * 2130706433` (`crates/spliff-core/src/b4.rs`). -/
def Q_B4_DEPLOYED : Nat := Q_B4

/-- For a nondivisible coordinate under the stated congruence and
size bounds, the one-, two- and three-factor Bin1 pass fractions are at
most `1/2`, `3/4` and `7/8` respectively. The tensor bounds use product
counts for repeated independent rows. The final conjuncts give numerical
inequalities for selected row counts and moduli. -/
theorem tensor_bin1_fractional_clearing :
    -- (1) 1-Factor `Bin1^n` clearing (`≤ 1/2`)
    (∀ (q ν n B_proj B_u iStar : Nat) (wMod u : Vec),
      0 < q → iStar < n → ¬ ((ν : Int) ∣ u iStar) →
      (∀ i, i < n → ((ν : Int) * wMod i) % (q : Int) = u i % (q : Int)) →
      (∀ i, i < n → (u i).natAbs ≤ B_u) →
      ν * B_proj + n * B_u < q →
      (∀ b, (∀ i, i < n → b i = 0 ∨ b i = -1 ∨ b i = 1) →
        passV1Row1D q n B_proj wMod b = true →
        (ν : Int) ∣ ip n b u ∧ (ip n b u).natAbs ≤ ν * B_proj) ∧
      2 * countPass1D q n B_proj wMod ≤ 4 ^ n ∧
      Frac.ofDiv (countPass1D q n B_proj wMod) (4 ^ n) ≤ Frac.ofDiv 1 2) ∧
    -- (2) 2-Factor `Bin1^{n₁} ⊗ Bin1^{n₂}` clearing (`≤ 3/4` per row, `< 2^{-159}` at `R = 384`, `< 2^{-212}` at `R = 512`)
    (∀ (q ν n1 n2 B_proj B_u i1Star i2Star : Nat) (wMod u : Nat → Nat → Int),
      0 < q → i1Star < n1 → i2Star < n2 → ¬ ((ν : Int) ∣ u i1Star i2Star) →
      (∀ i1 i2, i1 < n1 → i2 < n2 → ((ν : Int) * wMod i1 i2) % (q : Int) = u i1 i2 % (q : Int)) →
      (∀ i1 i2, i1 < n1 → i2 < n2 → (u i1 i2).natAbs ≤ B_u) →
      ν * B_proj + n1 * n2 * B_u < q →
      4 * countPass2D q n1 n2 B_proj wMod ≤ 3 * 4 ^ (n1 + n2) ∧
      Frac.ofDiv (countPass2D q n1 n2 B_proj wMod) (4 ^ (n1 + n2)) ≤ Frac.ofDiv 3 4 ∧
      (∀ R : Nat,
        countPass2D_R q n1 n2 R B_proj wMod = (countPass2D q n1 n2 B_proj wMod) ^ R ∧
        4 ^ R * countPass2D_R q n1 n2 R B_proj wMod ≤ 3 ^ R * 4 ^ (R * (n1 + n2)) ∧
        Frac.ofDiv (countPass2D_R q n1 n2 R B_proj wMod) (4 ^ (R * (n1 + n2))) ≤
          Frac.ofDiv (3 ^ R) (4 ^ R)) ∧
      (3 ^ 384 * 2 ^ 159 < 4 ^ 384 ∧
       Frac.ofDiv (countPass2D_R q n1 n2 384 B_proj wMod) (4 ^ (384 * (n1 + n2))) <
         Frac.twoNeg 159 ∧
       3 ^ 512 * 2 ^ 212 < 4 ^ 512 ∧
       Frac.ofDiv (countPass2D_R q n1 n2 512 B_proj wMod) (4 ^ (512 * (n1 + n2))) <
         Frac.twoNeg 212)) ∧
    -- (3) 3-Factor `Bin1^{n₁} ⊗ Bin1^{n₂} ⊗ Bin1^{n₃}` clearing (`≤ 7/8` per row, `< 2^{-132}` at `R = 688`, `< 2^{-147}` at `R = 768`)
    (∀ (q ν n1 n2 n3 B_proj B_u i1Star i2Star i3Star : Nat) (wMod u : Nat → Nat → Nat → Int),
      0 < q → i1Star < n1 → i2Star < n2 → i3Star < n3 →
      ¬ ((ν : Int) ∣ u i1Star i2Star i3Star) →
      (∀ i1 i2 i3, i1 < n1 → i2 < n2 → i3 < n3 →
        ((ν : Int) * wMod i1 i2 i3) % (q : Int) = u i1 i2 i3 % (q : Int)) →
      (∀ i1 i2 i3, i1 < n1 → i2 < n2 → i3 < n3 → (u i1 i2 i3).natAbs ≤ B_u) →
      ν * B_proj + n1 * n2 * n3 * B_u < q →
      8 * countPass3D q n1 n2 n3 B_proj wMod ≤ 7 * 4 ^ (n1 + n2 + n3) ∧
      Frac.ofDiv (countPass3D q n1 n2 n3 B_proj wMod) (4 ^ (n1 + n2 + n3)) ≤ Frac.ofDiv 7 8 ∧
      (∀ R : Nat,
        countPass3D_R q n1 n2 n3 R B_proj wMod = (countPass3D q n1 n2 n3 B_proj wMod) ^ R ∧
        8 ^ R * countPass3D_R q n1 n2 n3 R B_proj wMod ≤ 7 ^ R * 4 ^ (R * (n1 + n2 + n3)) ∧
        Frac.ofDiv (countPass3D_R q n1 n2 n3 R B_proj wMod) (4 ^ (R * (n1 + n2 + n3))) ≤
          Frac.ofDiv (7 ^ R) (8 ^ R)) ∧
      (7 ^ 688 * 2 ^ 132 < 8 ^ 688 ∧
       Frac.ofDiv (countPass3D_R q n1 n2 n3 688 B_proj wMod) (4 ^ (688 * (n1 + n2 + n3))) <
         Frac.twoNeg 132 ∧
       7 ^ 768 * 2 ^ 147 < 8 ^ 768 ∧
       Frac.ofDiv (countPass3D_R q n1 n2 n3 768 B_proj wMod) (4 ^ (768 * (n1 + n2 + n3))) <
         Frac.twoNeg 147 ∧
       7 ^ 1024 * 2 ^ 197 < 8 ^ 1024 ∧
       Frac.ofDiv (countPass3D_R q n1 n2 n3 1024 B_proj wMod) (4 ^ (1024 * (n1 + n2 + n3))) <
         Frac.twoNeg 197)) ∧
    -- (4) Both 768 and 1024 rows, `MAX_LOG_J = 38` (`B_proj = 524800, B_u = 32768, Δ_max = 254`) no-wrap margin
    (254 * 524800 + 2 ^ 38 * 32768 < P60 ∧
     254 * 524800 + 2 ^ 38 * 32768 < Q_B4_DEPLOYED) := by
  refine ⟨?_, ?_, ?_, by decide +kernel⟩
  · -- (1) 1-Factor `Bin1^n`
    intro q ν n B_proj B_u iStar wMod u hq hi hnd hcong hu hmargin
    have himp : ∀ b, (∀ i, i < n → b i = 0 ∨ b i = -1 ∨ b i = 1) →
        passV1Row1D q n B_proj wMod b = true →
        (ν : Int) ∣ ip n b u ∧ (ip n b u).natAbs ≤ ν * B_proj := by
      intro b hb hp
      unfold passV1Row1D at hp
      exact nowrap_v1_implies_dvd q ν B_proj (n * B_u) (ip n b wMod) (ip n b u) hq
        (ip_mul_mod_eq q ν n b wMod u hcong) (ip_bin1_abs_le n b u B_u hb hu)
        hmargin (of_decide_eq_true hp)
    have hleDiv : countPass1D q n B_proj wMod ≤ countDiv1D n ν u := by
      unfold countPass1D countDiv1D
      apply sumBin1RowNat_le_ct n _ _
      intro b hb
      by_cases hp : passV1Row1D q n B_proj wMod b = true
      · rw [hp, ite_eq_left rfl, ite_eq_left (himp b hb hp).1]; exact Nat.le_refl 1
      · have hpf : passV1Row1D q n B_proj wMod b = false := Bool.eq_false_iff.mpr hp
        rw [hpf]; simp
    have hdiv := countDiv1D_le n ν iStar u hi hnd
    have h2 : 2 * countPass1D q n B_proj wMod ≤ 4 ^ n := by
      have hpow := pow4_pred n (by omega)
      have hmul := Nat.mul_le_mul_left 2 (Nat.le_trans hleDiv hdiv)
      omega
    refine ⟨himp, h2, ?_⟩
    unfold Frac.ofDiv
    rw [dite_eq_left (Nat.pow_pos (by decide)), dite_eq_left (by decide), Frac.le_def]
    change countPass1D q n B_proj wMod * 2 ≤ 1 * 4 ^ n
    rw [Nat.mul_comm, Nat.one_mul]; exact h2
  · -- (2) 2-Factor `Bin1^{n₁} ⊗ Bin1^{n₂}`
    intro q ν n1 n2 B_proj B_u i1Star i2Star wMod u hq hi1 hi2 hnd hcong hu hmargin
    have hleDiv : countPass2D q n1 n2 B_proj wMod ≤ countDiv2D n1 n2 ν u := by
      unfold countPass2D countDiv2D
      apply sumBin1RowNat_le_ct n1 _ _; intro b1 hb1
      apply sumBin1RowNat_le_ct n2 _ _; intro b2 hb2
      by_cases hp : passV1Row2D q n1 n2 B_proj wMod b1 b2 = true
      · have hcong2 : ((ν : Int) * tensorDot2 n1 n2 b1 b2 wMod) % (q : Int) =
            (tensorDot2 n1 n2 b1 b2 u) % (q : Int) := by
          unfold tensorDot2
          exact ip_mul_mod_eq q ν n2 b2 _ _ (fun i2 hi2' =>
            ip_mul_mod_eq q ν n1 b1 _ _ (fun i1 hi1' => hcong i1 i2 hi1' hi2'))
        have habs2 : (tensorDot2 n1 n2 b1 b2 u).natAbs ≤ n1 * n2 * B_u := by
          unfold tensorDot2
          have h1 := ip_bin1_abs_le n2 b2 (fun i2 => ip n1 b1 (fun i1 => u i1 i2)) (n1 * B_u) hb2
            (fun i2 hi2' => ip_bin1_abs_le n1 b1 (fun i1 => u i1 i2) B_u hb1
              (fun i1 hi1' => hu i1 i2 hi1' hi2'))
          have hassoc : n2 * (n1 * B_u) = n1 * n2 * B_u := by ac_rfl
          exact hassoc ▸ h1
        have hdvd := (nowrap_v1_implies_dvd q ν B_proj (n1 * n2 * B_u)
          (tensorDot2 n1 n2 b1 b2 wMod) (tensorDot2 n1 n2 b1 b2 u) hq
          hcong2 habs2 hmargin (of_decide_eq_true hp)).1
        rw [hp, ite_eq_left rfl, ite_eq_left hdvd]; exact Nat.le_refl 1
      · have hpf : passV1Row2D q n1 n2 B_proj wMod b1 b2 = false := Bool.eq_false_iff.mpr hp
        rw [hpf]; simp
    have h4single : 4 * countPass2D q n1 n2 B_proj wMod ≤ 3 * 4 ^ (n1 + n2) :=
      Nat.le_trans (Nat.mul_le_mul_left 4 hleDiv) (countDiv2D_le n1 n2 ν i1Star i2Star u hi1 hi2 hnd)
    have hfrac1 : Frac.ofDiv (countPass2D q n1 n2 B_proj wMod) (4 ^ (n1 + n2)) ≤ Frac.ofDiv 3 4 := by
      unfold Frac.ofDiv
      rw [dite_eq_left (Nat.pow_pos (by decide)), dite_eq_left (by decide), Frac.le_def]
      change countPass2D q n1 n2 B_proj wMod * 4 ≤ 3 * 4 ^ (n1 + n2)
      rw [Nat.mul_comm]; exact h4single
    have hR : ∀ R : Nat,
        countPass2D_R q n1 n2 R B_proj wMod = (countPass2D q n1 n2 B_proj wMod) ^ R ∧
        4 ^ R * countPass2D_R q n1 n2 R B_proj wMod ≤ 3 ^ R * 4 ^ (R * (n1 + n2)) ∧
        Frac.ofDiv (countPass2D_R q n1 n2 R B_proj wMod) (4 ^ (R * (n1 + n2))) ≤
          Frac.ofDiv (3 ^ R) (4 ^ R) := by
      intro R
      have heq := countPass2D_R_eq_pow q n1 n2 B_proj wMod R
      have hpow : 4 ^ R * countPass2D_R q n1 n2 R B_proj wMod ≤ 3 ^ R * 4 ^ (R * (n1 + n2)) := by
        rw [heq]
        have h1 := Nat.pow_le_pow_left h4single R
        rw [Nat.mul_pow, Nat.mul_pow, ← Nat.pow_mul, Nat.mul_comm (n1 + n2) R] at h1
        exact h1
      refine ⟨heq, hpow, ?_⟩
      unfold Frac.ofDiv
      rw [dite_eq_left (Nat.pow_pos (by decide)), dite_eq_left (Nat.pow_pos (by decide)), Frac.le_def]
      change countPass2D_R q n1 n2 R B_proj wMod * 4 ^ R ≤ 3 ^ R * 4 ^ (R * (n1 + n2))
      rw [Nat.mul_comm]; exact hpow
    have htail2D (R k : Nat) (hpowLt : 3 ^ R * 2 ^ k < 4 ^ R) :
        Frac.ofDiv (countPass2D_R q n1 n2 R B_proj wMod) (4 ^ (R * (n1 + n2))) <
          Frac.twoNeg k := by
      have hRbd := (hR R).2.1
      unfold Frac.ofDiv Frac.twoNeg
      rw [dite_eq_left (Nat.pow_pos (by decide)), Frac.lt_def]
      change countPass2D_R q n1 n2 R B_proj wMod * 2 ^ k < 1 * 4 ^ (R * (n1 + n2))
      rw [Nat.one_mul]
      have hmul1 : (4 ^ R * countPass2D_R q n1 n2 R B_proj wMod) * 2 ^ k ≤
          (3 ^ R * 4 ^ (R * (n1 + n2))) * 2 ^ k :=
        Nat.mul_le_mul_right _ hRbd
      have hmul2 : (3 ^ R * 2 ^ k) * 4 ^ (R * (n1 + n2)) <
          4 ^ R * 4 ^ (R * (n1 + n2)) :=
        Nat.mul_lt_mul_of_pos_right hpowLt (Nat.pow_pos (by decide))
      have hc1 : (3 ^ R * 4 ^ (R * (n1 + n2))) * 2 ^ k =
          (3 ^ R * 2 ^ k) * 4 ^ (R * (n1 + n2)) := by ac_rfl
      have hc2 : (4 ^ R * countPass2D_R q n1 n2 R B_proj wMod) * 2 ^ k =
          4 ^ R * (countPass2D_R q n1 n2 R B_proj wMod * 2 ^ k) := by ac_rfl
      rw [hc1] at hmul1
      have hlt := Nat.lt_of_le_of_lt hmul1 hmul2
      rw [hc2] at hlt
      exact Nat.lt_of_mul_lt_mul_left hlt
    exact ⟨h4single, hfrac1, hR,
      pow3_384_lt, htail2D 384 159 pow3_384_lt,
      pow3_512_lt, htail2D 512 212 pow3_512_lt⟩
  · -- (3) 3-Factor `Bin1^{n₁} ⊗ Bin1^{n₂} ⊗ Bin1^{n₃}`
    intro q ν n1 n2 n3 B_proj B_u i1Star i2Star i3Star wMod u
      hq hi1 hi2 hi3 hnd hcong hu hmargin
    have hleDiv : countPass3D q n1 n2 n3 B_proj wMod ≤ countDiv3D n1 n2 n3 ν u := by
      unfold countPass3D countDiv3D
      apply sumBin1RowNat_le_ct n1 _ _; intro b1 hb1
      apply sumBin1RowNat_le_ct n2 _ _; intro b2 hb2
      apply sumBin1RowNat_le_ct n3 _ _; intro b3 hb3
      by_cases hp : passV1Row3D q n1 n2 n3 B_proj wMod b1 b2 b3 = true
      · have hcong3 : ((ν : Int) * tensorDot3 n1 n2 n3 b1 b2 b3 wMod) % (q : Int) =
            (tensorDot3 n1 n2 n3 b1 b2 b3 u) % (q : Int) := by
          unfold tensorDot3 tensorDot2
          exact ip_mul_mod_eq q ν n3 b3 _ _ (fun i3 hi3' =>
            ip_mul_mod_eq q ν n2 b2 _ _ (fun i2 hi2' =>
              ip_mul_mod_eq q ν n1 b1 _ _ (fun i1 hi1' => hcong i1 i2 i3 hi1' hi2' hi3')))
        have habs3 : (tensorDot3 n1 n2 n3 b1 b2 b3 u).natAbs ≤ n1 * n2 * n3 * B_u := by
          unfold tensorDot3 tensorDot2
          have h1 := ip_bin1_abs_le n3 b3
            (fun i3 => ip n2 b2 (fun i2 => ip n1 b1 (fun i1 => u i1 i2 i3)))
            (n2 * (n1 * B_u)) hb3 (fun i3 hi3' =>
              ip_bin1_abs_le n2 b2 (fun i2 => ip n1 b1 (fun i1 => u i1 i2 i3)) (n1 * B_u) hb2
                (fun i2 hi2' => ip_bin1_abs_le n1 b1 (fun i1 => u i1 i2 i3) B_u hb1
                  (fun i1 hi1' => hu i1 i2 i3 hi1' hi2' hi3')))
          have hassoc : n3 * (n2 * (n1 * B_u)) = n1 * n2 * n3 * B_u := by ac_rfl
          exact hassoc ▸ h1
        have hdvd := (nowrap_v1_implies_dvd q ν B_proj (n1 * n2 * n3 * B_u)
          (tensorDot3 n1 n2 n3 b1 b2 b3 wMod) (tensorDot3 n1 n2 n3 b1 b2 b3 u) hq
          hcong3 habs3 hmargin (of_decide_eq_true hp)).1
        rw [hp, ite_eq_left rfl, ite_eq_left hdvd]; exact Nat.le_refl 1
      · have hpf : passV1Row3D q n1 n2 n3 B_proj wMod b1 b2 b3 = false := Bool.eq_false_iff.mpr hp
        rw [hpf]; simp
    have h8single : 8 * countPass3D q n1 n2 n3 B_proj wMod ≤ 7 * 4 ^ (n1 + n2 + n3) :=
      Nat.le_trans (Nat.mul_le_mul_left 8 hleDiv)
        (countDiv3D_le n1 n2 n3 ν i1Star i2Star i3Star u hi1 hi2 hi3 hnd)
    have hfrac1 : Frac.ofDiv (countPass3D q n1 n2 n3 B_proj wMod) (4 ^ (n1 + n2 + n3)) ≤
        Frac.ofDiv 7 8 := by
      unfold Frac.ofDiv
      rw [dite_eq_left (Nat.pow_pos (by decide)), dite_eq_left (by decide), Frac.le_def]
      change countPass3D q n1 n2 n3 B_proj wMod * 8 ≤ 7 * 4 ^ (n1 + n2 + n3)
      rw [Nat.mul_comm]; exact h8single
    have hR : ∀ R : Nat,
        countPass3D_R q n1 n2 n3 R B_proj wMod = (countPass3D q n1 n2 n3 B_proj wMod) ^ R ∧
        8 ^ R * countPass3D_R q n1 n2 n3 R B_proj wMod ≤ 7 ^ R * 4 ^ (R * (n1 + n2 + n3)) ∧
        Frac.ofDiv (countPass3D_R q n1 n2 n3 R B_proj wMod) (4 ^ (R * (n1 + n2 + n3))) ≤
          Frac.ofDiv (7 ^ R) (8 ^ R) := by
      intro R
      have heq := countPass3D_R_eq_pow q n1 n2 n3 B_proj wMod R
      have hpow : 8 ^ R * countPass3D_R q n1 n2 n3 R B_proj wMod ≤ 7 ^ R * 4 ^ (R * (n1 + n2 + n3)) := by
        rw [heq]
        have h1 := Nat.pow_le_pow_left h8single R
        rw [Nat.mul_pow, Nat.mul_pow, ← Nat.pow_mul, Nat.mul_comm (n1 + n2 + n3) R] at h1
        exact h1
      refine ⟨heq, hpow, ?_⟩
      unfold Frac.ofDiv
      rw [dite_eq_left (Nat.pow_pos (by decide)), dite_eq_left (Nat.pow_pos (by decide)), Frac.le_def]
      change countPass3D_R q n1 n2 n3 R B_proj wMod * 8 ^ R ≤ 7 ^ R * 4 ^ (R * (n1 + n2 + n3))
      rw [Nat.mul_comm]; exact hpow
    have htail (R k : Nat) (hpowLt : 7 ^ R * 2 ^ k < 8 ^ R) :
        Frac.ofDiv (countPass3D_R q n1 n2 n3 R B_proj wMod) (4 ^ (R * (n1 + n2 + n3))) <
          Frac.twoNeg k := by
      have hRbd := (hR R).2.1
      unfold Frac.ofDiv Frac.twoNeg
      rw [dite_eq_left (Nat.pow_pos (by decide)), Frac.lt_def]
      change countPass3D_R q n1 n2 n3 R B_proj wMod * 2 ^ k < 1 * 4 ^ (R * (n1 + n2 + n3))
      rw [Nat.one_mul]
      have hmul1 : (8 ^ R * countPass3D_R q n1 n2 n3 R B_proj wMod) * 2 ^ k ≤
          (7 ^ R * 4 ^ (R * (n1 + n2 + n3))) * 2 ^ k :=
        Nat.mul_le_mul_right _ hRbd
      have hmul2 : (7 ^ R * 2 ^ k) * 4 ^ (R * (n1 + n2 + n3)) <
          8 ^ R * 4 ^ (R * (n1 + n2 + n3)) :=
        Nat.mul_lt_mul_of_pos_right hpowLt (Nat.pow_pos (by decide))
      have hc1 : (7 ^ R * 4 ^ (R * (n1 + n2 + n3))) * 2 ^ k =
          (7 ^ R * 2 ^ k) * 4 ^ (R * (n1 + n2 + n3)) := by ac_rfl
      have hc2 : (8 ^ R * countPass3D_R q n1 n2 n3 R B_proj wMod) * 2 ^ k =
          8 ^ R * (countPass3D_R q n1 n2 n3 R B_proj wMod * 2 ^ k) := by ac_rfl
      rw [hc1] at hmul1
      have hlt := Nat.lt_of_le_of_lt hmul1 hmul2
      rw [hc2] at hlt
      exact Nat.lt_of_mul_lt_mul_left hlt
    exact ⟨h8single, hfrac1, hR,
      pow7_688_lt, htail 688 132 pow7_688_lt,
      pow7_768_lt, htail 768 147 pow7_768_lt,
      pow7_1024_lt, htail 1024 197 pow7_1024_lt⟩

end TensorBin1Clearing

/-- Discharge the clearing premise at every permitted tensor shape, for
either modulus. The difference bound covers both one signed 15-bit
digit and two balanced radix-181 digits (90 · 182 = 16380). The margin does not depend on the row count. -/
theorem tensor_bin1_deployed_margin (ν n1 n2 n3 B_proj B_u q : Nat)
    (den : ν ≤ 254) (shape : n1 * n2 * n3 ≤ 2^38)
    (proj : B_proj ≤ 524800) (num : B_u ≤ 2 * 16384)
    (modulus : q = P60 ∨ q = Q_B4_DEPLOYED) :
    ν * B_proj + n1 * n2 * n3 * B_u < q := by
  apply Nat.lt_of_le_of_lt (Nat.add_le_add (Nat.mul_le_mul den proj) (Nat.mul_le_mul shape num))
  rcases modulus with rfl | rfl <;> decide +kernel

/-- Concrete three-factor clearing over the deployed shapes and either modulus.
The left inequality bounds the fifth power of the 768-row pass fraction by
2⁻⁷³⁹. The right inequality covers the 1024-row alternative. -/
theorem tensor_bin1_folded_clearing {q ν n1 n2 n3 B_proj B_u : Nat}
    (wMod u : Nat → Nat → Nat → Int)
    (fractional : ∃ i j k, i < n1 ∧ j < n2 ∧ k < n3 ∧ ¬ ((ν : Int) ∣ u i j k))
    (congr : ∀ i j k, i < n1 → j < n2 → k < n3 →
      ((ν : Int) * wMod i j k) % (q : Int) = u i j k % (q : Int))
    (bounded : ∀ i j k, i < n1 → j < n2 → k < n3 → (u i j k).natAbs ≤ B_u)
    (den : ν ≤ 254) (shape : n1 * n2 * n3 ≤ 2^38)
    (proj : B_proj ≤ 524800) (num : B_u ≤ 32768)
    (modulus : q = P60 ∨ q = Q_B4_DEPLOYED) :
    let pass := fun r => countPass3D_R q n1 n2 n3 r B_proj wMod
    let draws := fun r => 4 ^ (r * (n1 + n2 + n3))
    (pass BIN1_R)^5 * 2^739 < (draws BIN1_R)^5 ∧
    pass 1024 * 2^197 < draws 1024 := by
  intro pass draws
  obtain ⟨i,j,k,hi,hj,hk,hn⟩ := fractional
  have margin := tensor_bin1_deployed_margin ν n1 n2 n3 B_proj B_u q den shape proj num modulus
  have h := tensor_bin1_fractional_clearing.2.2.1 q ν n1 n2 n3 B_proj B_u i j k wMod u
    (Nat.zero_lt_of_lt margin) hi hj hk hn congr bounded margin
  exact tensor_bin1_clearing pass draws (fun _ => Nat.pow_pos (by decide : 0 < 4))
    (fun r => (h.2.2.1 r).2.1)

/-! ## Section 6. Stage-1 radii -/

section DeployedStage1Radii

open PositiveConeGram.Extraction PositiveConeGram.SecurityReduction
open PositiveConeGram.TopLevel PositiveConeGram.SchwartzZippel

/-- Folded Z has coordinate cap 16384. Round its Euclidean bound up to
the next multiple of K times 127 as required by `bCol`. For Y, the norm
cap uses 32 times the per-row cap, covering the 768 independent rows
as well as the 1024-row alternative. Padding Y adds no challenges. -/
private def foldedGramParams (d rank q K sqrtM : Nat) : GramParams :=
  { d, kappa := rank, M := sqrtM^2, K, tau := 18, nProj := V03.tensorRows,
    q, beta0 := ((16384 * sqrtM + 127*K - 1) / (127*K) : Nat),
    bAlpha := 127, deltaMax := 254, bProj := 32 * 524800, theta := 0 }

def deployedB4GramParams (sqrtM : Nat) : GramParams :=
  foldedGramParams 256 V03.b4Rank Q_B4_DEPLOYED 1024 sqrtM

def deployedPm60GramParams (K sqrtM : Nat) : GramParams :=
  foldedGramParams 64 V03.pcsRank P60 K sqrtM

/-- The explicit link verifier bounds squared norms by `4·127²·K·M`
and `256²·M`. At K=1024, M=2^20 the first cap is exactly (64·127·K)². -/
def explicitB4GramParams : GramParams :=
  { deployedB4GramParams 1024 with beta0 := 64, bProj := 256*1024, nProj := 256 }

/-- Unconditioned extraction margins, alphabet units and projection bounds. -/
def DeployedStage1RadiiOk (p : GramParams) : Prop :=
  Spliff.InteractiveRewinding.Strict p ∧
  ((List.range p.deltaMax.toNat).all (fun d => Nat.gcd (d + 1) p.q == 1)) = true ∧
  2 * (p.M : Int) ≤ (p.q : Int) - 1 ∧
  2 * p.deltaMax * p.bProj + 2 * (p.M : Int) * (p.K : Int) * p.bAlpha < (p.q : Int) ∧
  (Frac.ofDiv (p.K + 1) (255 ^ p.tau) + epsGram 255 p.tau) < Frac.twoNeg 128 ∧
  Frac.ofDiv (p.K * 7 ^ p.nProj) (8 ^ p.nProj) < Frac.twoNeg (if p.nProj = 768 then 137 else 187)

private def strict_decidable (p : GramParams) :
    Decidable (Spliff.InteractiveRewinding.Strict p) := by
  let P : Prop :=
    3 ≤ p.q ∧ p.q % 2 = 1 ∧ 0 ≤ p.bAlpha ∧ 0 ≤ bCol p ∧ 1 ≤ p.deltaMax ∧
    0 ≤ p.bProj ∧ 2 * p.bProj < (p.q : Int) ∧
    2 * p.deltaMax * p.bProj + 2 * bCol p < (p.q : Int) ∧
    betaUniq p < (p.q : Int) ∧ betaConsUncond p < (p.q : Int)
  have hiff : P ↔ Spliff.InteractiveRewinding.Strict p :=
    ⟨fun ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩ => ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩,
     fun ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩ => ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩⟩
  exact decidable_of_iff P hiff

instance (p : GramParams) : Decidable (DeployedStage1RadiiOk p) := by
  unfold DeployedStage1RadiiOk
  haveI : Decidable (Spliff.InteractiveRewinding.Strict p) := strict_decidable p
  exact inferInstance

set_option exponentiation.threshold 4096 in
set_option maxRecDepth 8192 in
/-- At one full B4 block and at the tensor size limit, the actual
moduli satisfy the strict extraction inequalities without a Wald premise. -/
theorem deployed_b4_and_pm60_strict_radii_certified :
    DeployedStage1RadiiOk (deployedB4GramParams 1024) ∧
    DeployedStage1RadiiOk (deployedB4GramParams (2^19)) ∧
    DeployedStage1RadiiOk (deployedPm60GramParams 128 1024) ∧
    DeployedStage1RadiiOk (deployedPm60GramParams 1024 (2^19)) ∧
    Spliff.InteractiveRewinding.Strict explicitB4GramParams := by
  exact ⟨by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by constructor <;> decide +kernel⟩

open PositiveConeGram.GameExtractor

private theorem splitRows (a b : Nat) (f : Vec) :
    sumR (a*b) f = sumR a (fun i => sumR b (fun j => f (i*b+j))) := by
  have split (m n : Nat) :
      sumR (m+n) f = sumR m f + sumR n (fun j => f (m+j)) := by
    induction n with
    | zero => simp [sumR]
    | succ n ih => rw [← Nat.add_assoc]; simp only [sumR, ih]; omega
  induction a with
  | zero => simp [sumR]
  | succ a ih => rw [Nat.succ_mul, split, ih]; rfl

private def grid (b c : Nat) (v : Vec) (i j k : Nat) := v ((i*b+j)*c+k)

private theorem tensorIp {a b c : Nat} (U V W : Mat) (r : Nat) (v : Vec) :
    ip (a*b*c) (tensorMatrix b c U V W r) v =
      tensorDot3 a b c (U r) (V r) (W r) (grid b c v) := by
  rw [tensorDot3_cpu]
  unfold ip
  rw [splitRows (a*b), splitRows a]
  apply sumR_congr_ext
  intro i _
  apply sumR_congr_ext
  intro j hj
  rw [← sumR_mul_left_ext]
  apply sumR_congr_ext
  intro k hk
  have parts (m n d : Nat) (h : n < d) :
      (m*d+n)/d = m ∧ (m*d+n)%d = n := by
    rw [Nat.mul_comm m, Nat.add_comm, Nat.add_mul_div_left _ _ (by omega),
      Nat.div_eq_of_lt h, Nat.zero_add, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt h]
    exact ⟨rfl, rfl⟩
  simp only [tensorMatrix, grid, (parts _ _ _ hk).1, (parts _ _ _ hk).2,
    (parts _ _ _ hj).1, (parts _ _ _ hj).2, Int.mul_assoc]

/-- For the norm test in the interactive game we use the full Euclidean
cap on each projected entry, and bound numerator entries by twice bCol.
This needs no additional digit constraints on the prover. -/
theorem tensor_bin1_reference_clearing {p : GramParams} (s : Strict p)
    (a b c : Nat) (hb : 0 < b) (hc : 0 < c) (shape : p.M = a*b*c)
    (margin : p.deltaMax.toNat * p.bProj.toNat + p.M * (2*bCol p).toNat < p.q) :
    @Clearing p (tensorBin1 p a b c) (7^p.nProj) (8^p.nProj) := by
  apply tensorClearingOfCount p a b c (fun x U V W => allRangeBool p.nProj fun r =>
    passV1Row3D p.q a b c p.bProj.toNat (grid b c (modImage p x)) (U r) (V r) (W r))
  · intro x U V W h
    apply (allRangeBool_eq_true_iff ..).mpr
    intro r hr
    have coord := abs_le_of_sq_le _ _ s.proj (Int.le_trans (coord_sq_le_sq _ _ r hr) h)
    rw [shape, tensorIp] at coord
    unfold passV1Row3D
    exact decide_eq_true (by omega)
  intro A C x ref fr
  obtain ⟨l,hl,nd⟩ := fr
  have idx (m n d : Nat) (h : m < n*d) : m/d < n :=
    (Nat.div_lt_iff_lt_mul (by cases d <;> simp_all)).mpr h
  rw [shape] at hl
  have ij := idx _ _ _ hl
  have ii := idx _ _ _ ij
  have unpack (m d : Nat) : m/d*d + m%d = m := by
    rw [Nat.mul_comm, Nat.div_add_mod]
  have frac : ¬ (x.1 : Int) ∣ grid b c x.2 (l/c/b) (l/c%b) (l%c) := by
    rwa [grid, unpack, unpack]
  have congruence (i j k : Nat) :
      (x.1 * grid b c (modImage p x) i j k : Int) % (p.q : Int) =
        grid b c x.2 i j k % (p.q : Int) := by
    have hn : Nat.gcd (x.1 : Int).natAbs p.q = 1 := by simpa using ref.unit
    have hu := Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr
      (Int.emod_eq_zero_of_dvd (modInv_mul_dvd_sub_one _ _ hn))
    have mul (z : Int) {u v : Int} (e : u % (p.q : Int) = v % (p.q : Int)) :
        z*u % (p.q : Int) = z*v % (p.q : Int) := by rw [Int.mul_emod, e, ← Int.mul_emod]
    unfold grid modImage
    rw [mul _ (ctrMod_emod_eq _ _ (Nat.zero_lt_of_lt margin)), ← Int.mul_assoc,
      Int.mul_comm _ (x.2 _), mul _ hu, Int.mul_one]
  have inside {i j n m : Nat} (hi : i < n) (hj : j < m) : i*m+j < n*m := by
    have h := Nat.mul_le_mul_right m hi
    rw [Nat.succ_mul] at h
    omega
  have bounded (i j k : Nat) (hi : i < a) (hj : j < b) (hk : k < c) :
      (grid b c x.2 i j k).natAbs ≤ (2*bCol p).toNat := by
    have hi' : (i*b+j)*c+k < p.M := shape.symm ▸ inside (inside hi hj) hk
    have h := abs_le_of_sq_le _ _ (Int.mul_nonneg (by decide) s.col)
      (Int.le_trans (coord_sq_le_sq _ _ _ hi') ref.norm)
    unfold grid
    omega
  have small : x.1 ≤ p.deltaMax.toNat := by have := ref.small; omega
  have h := tensor_bin1_fractional_clearing.2.2.1 p.q x.1 a b c p.bProj.toNat (2*bCol p).toNat
    _ _ _ (grid b c (modImage p x)) (grid b c x.2) (Nat.zero_lt_of_lt margin)
    ii (Nat.mod_lt _ hb) (Nat.mod_lt _ hc) frac (fun i j k _ _ _ => congruence i j k) bounded
    (by
      rw [← shape]
      exact Nat.lt_of_le_of_lt (Nat.add_le_add (Nat.mul_le_mul_right _ small) (Nat.le_refl _)) margin)
  exact (h.2.2.1 p.nProj).2.2

private theorem b4Alphabet : ChallengeAlphabet (deployedB4GramParams 1024) int8ChallengeAlphabet := by
  have cert := deployed_b4_and_pm60_strict_radii_certified
  apply ChallengeAlphabet.ofValid
  refine ⟨int8ChallengeAlphabet_nodup, by rw [int8ChallengeAlphabet_length]; decide,
    fun x hx => (mem_symmBoxList_iff 127 x).mp hx, by decide, ?_⟩
  intro d hd hmax
  have units := cert.1.2.1
  have mem : d - 1 ∈ List.range (deployedB4GramParams 1024).deltaMax.toNat := by
    apply List.mem_range.mpr
    change d ≤ 254 at hmax
    change d - 1 < 254
    omega
  have unit := List.all_eq_true.mp units (d - 1) mem
  rw [Nat.sub_add_cancel hd] at unit
  exact beq_iff_eq.mp unit

set_option exponentiation.threshold 4096 in
/-- Interactive B4 at M = 2^20. Each fresh attempt draws 768 rows from three
independent Bin1 factors of widths 128, 128 and 64. The statistical
term includes both timeout events. This is a clear-message theorem,
with no Fiat–Shamir or folded PCS parser in its hypotheses. -/
theorem theorem3_tensor_bin1_wald_linear_knowledge_soundness
    (g : InteractiveResamplingGame (deployedB4GramParams 1024))
    (keys : List Mat) (hk : 0 < keys.length)
    (T W : Nat) (hT : 255 ^ 18 * 146 ≤ T) (hW : 2 ^ 136 ≤ W + 1) :
    let p := deployedB4GramParams 1024
    letI := tensorBin1 p 128 128 64
    let ext := runExtractorOp p (proverView g) int8ChallengeAlphabet
    let cons := runBconsOp p (proverView g) int8ChallengeAlphabet
    let uniq := runBuniqWaldOp p (proverView g) int8ChallengeAlphabet
    (∀ A, opExpectedCalls g A (ext A T) + opExpectedCalls g A (cons A T) +
      opExpectedCalls g A (uniq A T W) ≤ (4100 : Frac)) ∧
    (∀ A w n, (some w, n) ∈ (evalOracleReply g A (ext A T)).support → Witness g A w) ∧
    keyAvg keys (acceptance int8ChallengeAlphabet g) <
      keyAvg keys (fun A => opProb g A (ext A T) Option.isSome) +
      keyAvg keys (fun A => opProb g A (cons A T) (won p A (betaConsUncond p))) +
      keyAvg keys (fun A => opProb g A (uniq A T W) (won p A (betaUniq p))) +
      Frac.twoNeg 133 := by
  let p := deployedB4GramParams 1024
  letI := tensorBin1 p 128 128 64
  have s : Strict p := deployed_b4_and_pm60_strict_radii_certified.1.1
  have clear := tensor_bin1_reference_clearing s 128 128 64 (by decide) (by decide) rfl
    (by decide +kernel)
  apply operational_wald_133_of_clearing p clear int8ChallengeAlphabet g keys hk s b4Alphabet
    int8ChallengeAlphabet_length rfl (by decide) T W
  have repeatSlack : Frac.ofDiv 1 (W+1) ≤ Frac.ofDiv 1 (2^136) := by
    simp only [Frac.ofDiv, Nat.succ_pos, show 0 < 2^136 by decide, ↓reduceDIte, Frac.le_def]
    simpa using hW
  have numerical :
      (Frac.ofDiv 1025 (255^18) + epsGramExact 255 18 + Frac.ofDiv (1024 * 7^768) (8^768)) +
      (Frac.ofDiv 1024 1 * Frac.twoNeg 146 + Frac.ofDiv 1 (2^136)) < Frac.twoNeg 133 :=
    by decide +kernel
  exact Frac.lt_of_le_of_lt (Frac.add_le_add (Frac.le_refl _) (Frac.add_le_add
    (Frac.mul_le_mul (Frac.le_refl _) (geometric_timeout_le_twoNeg (by decide) hT)) repeatSlack)) numerical

/-- Instantiate the independent-row game at the explicit B4 parameters.
The rank-six strict margins and the 255-element alphabet are discharged
here. The large fuel floors control the two timeout terms in the proof.
The folded 768-row tensor game has a different projection law. -/
theorem explicit_b4_operational_rewinding
    (g : InteractiveResamplingGame explicitB4GramParams)
    (keys : List Mat) (hk : 0 < keys.length)
    (T W : Nat) (hT : 255 ^ 18 * 146 ≤ T) (hW : 2 ^ 136 ≤ W + 1) :
    let p := explicitB4GramParams
    let ext := runExtractorOp p (proverView g) int8ChallengeAlphabet
    let cons := runBconsOp p (proverView g) int8ChallengeAlphabet
    let uniq := runBuniqWaldOp p (proverView g) int8ChallengeAlphabet
    (∀ A, opExpectedCalls g A (ext A T) + opExpectedCalls g A (cons A T) +
      opExpectedCalls g A (uniq A T W) ≤ (4100 : Frac)) ∧
    (∀ A w n, (some w, n) ∈ (evalOracleReply g A (ext A T)).support → Witness g A w) ∧
    keyAvg keys (acceptance int8ChallengeAlphabet g) <
      keyAvg keys (fun A => opProb g A (ext A T) Option.isSome) +
      keyAvg keys (fun A => opProb g A (cons A T) (won p A (betaConsUncond p))) +
      keyAvg keys (fun A => opProb g A (uniq A T W) (won p A (betaUniq p))) +
      Frac.twoNeg 133 := by
  have cert := deployed_b4_and_pm60_strict_radii_certified
  exact operational_wald_knowledge_soundness_133 _ _ g keys hk cert.2.2.2.2 b4Alphabet
    int8ChallengeAlphabet_length rfl (by decide) (by decide) T W hT hW

/-- Pin both rank and radius. The first pair of radii uses the common
15-bit digit cap. The second uses the slightly larger integral Gram parameter.
The explicit path has its own lower norm caps. -/
theorem b4_rank6_unconditioned_radii :
    let p := deployedB4GramParams 1024
    let c : Int := 16384 * 1024
    p.d * p.kappa = 1536 ∧ p.K = 1024 ∧ p.tau = 18 ∧ p.M = 2^20 ∧
    c ≤ bCol p ∧ p.nProj = 768 ∧ p.nProj * 524800^2 ≤ p.bProj.toNat^2 ∧
    (1 + 2 * (p.K : Int) * p.bAlpha) * c = 4363703549952 ∧
    4 * p.deltaMax * c = 17045651456 ∧
    betaConsUncond p = 4397262305280 ∧ betaUniq p = 17176739840 ∧
    betaConsUncond p < (p.q : Int) ∧ betaUniq p < (p.q : Int) ∧
    bCol explicitB4GramParams ^ 2 = 4 * 127^2 * 1024 * 2^20 ∧
    betaConsUncond explicitB4GramParams = 2164806057984 ∧
    betaUniq explicitB4GramParams = 8456241152 ∧
    (16384 : Int) * 2^19 ≤ bCol (deployedB4GramParams (2^19)) ∧
    profileStatLhlZk.rank = 26 ∧ profileStatLhlZk.lSec = 78 := by
  decide +kernel

set_option exponentiation.threshold 4096 in
/-- Include the extra port term in the K+1 numerator, as well as the
union over all K columns for each projection law. -/
theorem closed_world_k1024_tau18_lt_2neg133 :
    let base := Frac.ofDiv 1025 (255^18) + epsGram 255 18
    Frac.ofDiv 1024 (2^256) + base < Frac.twoNeg 133 ∧
    Frac.ofDiv (1024 * 7^1024) (8^1024) + base < Frac.twoNeg 133 ∧
    Frac.ofDiv (1024 * 7^768) (8^768) + base < Frac.twoNeg 133 := by
  decide +kernel

/-- Direct profile tuples and their zero-round bank widths, indexed
by the actual wire tag. All ordinary folds override only Rice k. -/
def ReceiptBudget (r : V03.Receipt) : Prop :=
  let p := receiptSpec r
  let k := fun direct => if r.columns = 1 then direct else 26
  V03.ReceiptLayout r ∧ ProfileBudgetOk p ∧
  p.cInf = 31 ∧ p.ties = 3 ∧ p.dropT = 18 ∧ p.maxDataRings = V03.dataRings ∧
  (p.rank, p.lSec, p.riceK, p.cOp, bankWidth r 0) =
    (match r.tag with
     | 1 => (22, 24, k 24, 80, 36)
     | 2 => (24, 26, k 25, 160, 38)
     | 3 | 4 => (26, 78, 26, 160, 78)
     | 5 => (26, 109, 30, 24, 121)
     | _ => (0, 0, 0, 0, 0))

theorem receipt_budget (r : V03.Receipt) : ReceiptBudget r := by
  refine ⟨V03.spliff_v03_receipt_layout.1 r, ?_⟩
  cases r with
  | coSpliff => unfold ProfileBudgetOk; decide +kernel
  | direct p linked | foldedPm60 p linked =>
    cases linked <;> cases p <;> unfold ProfileBudgetOk <;> decide +kernel
  | foldedB4 p => cases p <;> unfold ProfileBudgetOk <;> decide +kernel

/-- Modeled stage-one dimensions, tensor budgets, integer layout,
radius checks and per-receipt PM60 profiles. -/
structure V03Parameters : Prop where
  layout : V03IntegerLayout
  receipt : ∀ r, ReceiptBudget r
  shape : V03.pcsRank = 12 ∧ V03.b4Rank = 6 ∧ V03.b4Image = 3072 ∧
    V03.gramDigits = 4 ∧ V03.tensorRows = 768 ∧
    (deployedB4GramParams 1024).kappa = V03.b4Rank ∧
    (deployedPm60GramParams 1024 1024).kappa = V03.pcsRank ∧
    (deployedB4GramParams 1024).nProj = V03.tensorRows ∧
    (deployedPm60GramParams 1024 1024).nProj = V03.tensorRows
  radii : DeployedStage1RadiiOk (deployedB4GramParams 1024) ∧
    DeployedStage1RadiiOk (deployedB4GramParams (2^19)) ∧
    DeployedStage1RadiiOk (deployedPm60GramParams 128 1024) ∧
    DeployedStage1RadiiOk (deployedPm60GramParams 1024 (2^19)) ∧
    Spliff.InteractiveRewinding.Strict explicitB4GramParams
  tensor : ∀ rows ∈ [768, 1024],
    Frac.ofDiv (1024 * 7^rows) (8^rows) +
      (Frac.ofDiv 1025 (255^18) + epsGram 255 18) < Frac.twoNeg 133

theorem spliff_v03_deployed_parameters : V03Parameters := by
  refine ⟨spliff_v03_integer_layout, receipt_budget, by decide,
    deployed_b4_and_pm60_strict_radii_certified, ?_⟩
  intro rows hr
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | rfl
  · exact closed_world_k1024_tau18_lt_2neg133.2.2
  · exact closed_world_k1024_tau18_lt_2neg133.2.1

end DeployedStage1Radii

end Spliff.ConfidenceTheorems

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.ConfidenceTheorems.b4_negacyclic_layout
  Spliff.ConfidenceTheorems.replayPanelInput_length
  Spliff.ConfidenceTheorems.tensorDot3_cpu
  Spliff.ConfidenceTheorems.paley_zygmund_expect
  Spliff.ConfidenceTheorems.rademacher_fourth_moment_exact
  Spliff.ConfidenceTheorems.bin1_fourth_moment_exact
  Spliff.ConfidenceTheorems.rademacher_paley_zygmund_row
  Spliff.ConfidenceTheorems.bin1_paley_zygmund_row
  Spliff.ConfidenceTheorems.binomial_chernoff_lower_tail
  Spliff.ConfidenceTheorems.discrete_secant_quad_mgf_bound
  Spliff.ConfidenceTheorems.bin1_256_clt_free_lower_tail
  Spliff.ConfidenceTheorems.b4_wald_rank_reduction_sound
  Spliff.ConfidenceTheorems.sequential_kernel_tv_bound
  Spliff.ConfidenceTheorems.whiteout_mod4_irs_subMarkov_simulation
  Spliff.ConfidenceTheorems.whiteout_step_acceptance_mass
  Spliff.ConfidenceTheorems.whiteout_attempt_acceptance_mass
  Spliff.ConfidenceTheorems.whiteout_truncated_chain_tv
  Spliff.ConfidenceTheorems.finite_precision_irs_tv_bound
  Spliff.ConfidenceTheorems.encodeOp_prefix_free
  Spliff.ConfidenceTheorems.framed_transcript_injective
  Spliff.ConfidenceTheorems.certified_v03_profiles_budget
  Spliff.ConfidenceTheorems.spliff_v03_deployed_parameters
  Spliff.ConfidenceTheorems.tensor_bin1_fractional_clearing
  Spliff.ConfidenceTheorems.deployed_b4_and_pm60_strict_radii_certified
  Spliff.ConfidenceTheorems.tensor_bin1_deployed_margin
  Spliff.ConfidenceTheorems.b4_rank6_unconditioned_radii
  Spliff.ConfidenceTheorems.tensor_bin1_reference_clearing
  Spliff.ConfidenceTheorems.theorem3_tensor_bin1_wald_linear_knowledge_soundness
  Spliff.ConfidenceTheorems.explicit_b4_operational_rewinding
  Spliff.ConfidenceTheorems.closed_world_k1024_tau18_lt_2neg133
