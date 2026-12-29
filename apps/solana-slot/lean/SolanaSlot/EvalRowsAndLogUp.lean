import Spliff.Binding
import Spliff.SuccinctSplitFold
import Spliff.Polynomial
import PositiveConeGram.Composition

/-! Integer V6/V7, multilinear evaluation, signed row forks and projective LogUp reduction. -/

namespace SolanaSlot

open Lean.Grind
open Spliff
open PositiveConeGram.Extraction PositiveConeGram.SchwartzZippel PositiveConeGram.Composition

set_option autoImplicit false
set_option maxHeartbeats 1500000

section SplitPrims
def fold (k : Nat) (W α : Mat) : Mat :=
  fun j i => sumR k fun a => W a i * α a j

def Short (m t b : Nat) (Z : Mat) : Prop :=
  ∀ j, j < t → Small m b (Z j)

def bump (α : Mat) (a : Nat) : Mat :=
  fun i j => α i j + if i = a ∧ j = 0 then 1 else 0

def recover (X : Mat) (Y : Nat → Mat) : Mat :=
  fun a i => Y a 0 i - X 0 i

theorem ip_fold (m k : Nat) (u : Vec) (W α : Mat) (j : Nat) :
    ip m u (fold k W α j) = sumR k (fun a => ip m u (W a) * α a j) := by
  induction k with
  | zero =>
    simp only [fold, ip, sumR, Int.mul_zero]
    induction m <;> simp_all [sumR]
  | succ k ih =>
    unfold fold ip at *
    simp only [sumR, Int.mul_add, ← Int.mul_assoc, sumR_add_ext, sumR_mul_right_ext]
    exact congrArg (· + ip m u (W k) * α k j) ih

theorem mod_sum (q : Int) (k : Nat) (f g : Vec)
    (h : ∀ a, a < k → f a % q = g a % q) :
    sumR k f % q = sumR k g % q := by
  induction k with
  | zero => rfl
  | succ n ih =>
    rw [sumR, sumR, Int.add_emod, ih (fun i hi => h i (by omega)), h n (by omega), ← Int.add_emod]

theorem bump_sum (α : Mat) (a : Nat) (v : Vec) (k : Nat) (ha : a < k) :
    sumR k (fun i => v i * bump α a i 0) = sumR k (fun i => v i * α i 0) + v a := by
  induction k with
  | zero => omega
  | succ k ih =>
    rw [sumR, sumR]
    by_cases e : k = a
    · subst k
      have eq := sumR_congr_ext a (fun i => v i * bump α a i 0) (fun i => v i * α i 0)
        (fun i hi => by simp [bump, show i ≠ a by omega])
      rw [eq]
      simp [bump, Int.mul_add, Int.add_assoc]
    · rw [ih (by omega)]
      simp [bump, e]; omega
end SplitPrims

/-! ## 1. `v(v - 1) ≥ 0` over `ℤ`: Why V6 + V7 Together Force `{0, 1}^N` -/

/-- Every integer satisfies `x ≤ x * x`, with equality iff `x = 0 ∨ x = 1`. -/
theorem int_sq_sub_nonneg (x : Int) : 0 ≤ x * x - x := by
  by_cases h0 : x ≤ 0
  · have h1 : 0 ≤ (-x) * (1 - x) := Int.mul_nonneg (by omega) (by omega)
    have heq : (-x) * (1 - x) = x * x - x := by grind only
    omega
  · have h1 : 0 ≤ (x - 1) * x := Int.mul_nonneg (by omega) (by omega)
    have heq : (x - 1) * x = x * x - x := by grind only
    omega

theorem int_sq_sub_eq_zero_iff (x : Int) : x * x - x = 0 ↔ (x = 0 ∨ x = 1) := by
  constructor
  · intro h
    have hfac : x * (x - 1) = 0 := by grind only
    rcases Int.mul_eq_zero.mp hfac with hx | hx1
    · exact .inl hx
    · exact .inr (by omega)
  · rintro (rfl | rfl) <;> decide

theorem sumR_nonneg (n : Nat) (f : Vec) (hf : ∀ i, i < n → 0 ≤ f i) : 0 ≤ sumR n f := by
  induction n with
  | zero => simp [sumR]
  | succ n ih =>
    rw [sumR]
    have h1 := ih (fun i hi => hf i (by omega))
    have h2 := hf n (by omega)
    omega

theorem sumR_eq_zero_of_nonneg (n : Nat) (f : Vec)
    (hf : ∀ i, i < n → 0 ≤ f i) (hzero : sumR n f = 0) :
    ∀ i, i < n → f i = 0 := by
  induction n with
  | zero => intro _ hi; omega
  | succ n ih =>
    rw [sumR] at hzero
    have hprev := sumR_nonneg n f (fun i hi => hf i (by omega))
    have hlast := hf n (by omega)
    have hp0 : sumR n f = 0 := by omega
    have hl0 : f n = 0 := by omega
    intro i hi
    by_cases hin : i = n
    · subst hin; exact hl0
    · exact ih (fun j hj => hf j (by omega)) hp0 i (by omega)

/-- **Fundamental V6 + V7 Positive-Cone Theorem**:
    Over `ℤ`, `ip N v v = sumR N v` (quadratic diagonal = linear sum) forces every single wire
    `v i ∈ {0, 1}`! Without V6 (`sumR N v`), `v i = -1` escapes (`(-1)^2 = 1`). -/
theorem v6_and_v7_force_boolean (N : Nat) (v : Vec)
    (hv6_v7 : ip N v v = sumR N v) :
    ∀ i, i < N → (v i = 0 ∨ v i = 1) := by
  have hdiff : sumR N (fun i => v i * v i - v i) = 0 := by
    rw [sumR_sub_ext]
    unfold ip at hv6_v7
    omega
  intro i hi
  exact (int_sq_sub_eq_zero_iff (v i)).mp
    (sumR_eq_zero_of_nonneg N (fun j => v j * v j - v j)
      (fun j _ => int_sq_sub_nonneg (v j)) hdiff i hi)

/-- Explicit falsifier tooth for `[P0-1]`: `v = fun _ => -1` satisfies `ip 1 v v = 1` (passing V7 alone!)
    while violating `v 0 ∈ {0, 1}` and failing V6 (`sumR 1 v = -1 ≠ 1`). -/
theorem v7_without_v6_unsound_tooth :
    let v : Vec := fun _ => -1
    ip 1 v v = 1 ∧ sumR 1 v = -1 ∧ ¬ (v 0 = 0 ∨ v 0 = 1) := by
  decide +kernel

/-! ## 2. Combined V6 + V7 Succinct Degree-2 Sumcheck (`<a, V'> · (<b, V'> - γ)`) -/

attribute [local instance] Ring.intCast

def totalFp3 : Nat → (Nat → Fp3) → Fp3
  | 0, _ => 0
  | n + 1, f => totalFp3 n f + f n

def innerFp3 (m : Nat) (f g : Nat → Fp3) : Fp3 :=
  totalFp3 (2^m) (fun i => f i * g i)

def restrictBitFp3 (r : Fp3) (f : Nat → Fp3) (i : Nat) : Fp3 :=
  f (2 * i) + r * (f (2 * i + 1) - f (2 * i))

def mleFp3 (f : Nat → Fp3) : List Fp3 → Fp3
  | [] => f 0
  | r :: rs => mleFp3 (restrictBitFp3 r f) rs

def weightFp3 : List Fp3 → Nat → Fp3
  | [], _ => 1
  | r :: rs, i => weightFp3 rs (i / 2) * (if i % 2 = 0 then 1 - r else r)

theorem expand_mleFp3 (f : Nat → Fp3) (rs : List Fp3) :
    mleFp3 f rs = totalFp3 (2^rs.length) (fun i => weightFp3 rs i * f i) := by
  induction rs generalizing f with
  | nil => simp only [mleFp3, List.length_nil, Nat.pow_zero, totalFp3, weightFp3]; grind only
  | cons r rs ih =>
    rw [mleFp3, ih, List.length_cons, Nat.pow_succ, Nat.mul_comm _ 2]
    generalize 2^rs.length = n
    induction n with
    | zero => rfl
    | succ n hn =>
      simp only [Nat.mul_succ, totalFp3]
      rw [← hn, weightFp3, weightFp3]
      simp only [show 2*n/2 = n by omega, show (2*n+1)/2 = n by omega,
        show 2*n%2 = 0 by omega, show (2*n+1)%2 = 1 by omega, Nat.one_ne_zero, ↓reduceIte, restrictBitFp3]
      grind only

theorem weight_sum_one : ∀ (rs : List Fp3),
    totalFp3 (2^rs.length) (weightFp3 rs) = 1
  | [] => by
    simp only [List.length_nil, Nat.pow_zero, totalFp3, weightFp3]
    grind only
  | r :: rs => by
    rw [List.length_cons, Nat.pow_succ, Nat.mul_comm _ 2]
    have ih := weight_sum_one rs
    generalize 2^rs.length = n at ih ⊢
    have hpair : ∀ k : Nat,
        totalFp3 (2 * k) (weightFp3 (r :: rs)) = totalFp3 k (weightFp3 rs) := by
      intro k
      induction k with
      | zero => rfl
      | succ k hk =>
        simp only [Nat.mul_succ, totalFp3, hk]
        rw [weightFp3, weightFp3]
        simp only [show 2*k/2 = k by omega, show (2*k+1)/2 = k by omega,
          show 2*k%2 = 0 by omega, show (2*k+1)%2 = 1 by omega, Nat.one_ne_zero, ↓reduceIte]
        grind only
    rw [hpair n, ih]

theorem mle_const (c : Fp3) (rs : List Fp3) :
    mleFp3 (fun _ => c) rs = c := by
  rw [expand_mleFp3]
  have hscale : ∀ n : Nat, totalFp3 n (fun i => weightFp3 rs i * c) = totalFp3 n (weightFp3 rs) * c := by
    intro n
    induction n with
    | zero => simp [totalFp3]; grind only
    | succ n ih => rw [totalFp3, totalFp3, ih]; grind only
  rw [hscale, weight_sum_one, Semiring.one_mul]

theorem mle_sub (f g : Nat → Fp3) (rs : List Fp3) :
    mleFp3 (fun i => f i - g i) rs = mleFp3 f rs - mleFp3 g rs := by
  rw [expand_mleFp3, expand_mleFp3, expand_mleFp3]
  generalize 2^rs.length = n
  induction n with
  | zero => simp [totalFp3]; grind only
  | succ n ih => rw [totalFp3, totalFp3, totalFp3, ih]; grind only

/-- Combined V6 + V7 Bilinear Identity in `Fp3`:
    `∑_{i < 2^m} f(i) * (g(i) - γ) = (∑_{i < 2^m} f(i) * g(i)) - γ * (∑_{i < 2^m} f(i))`!
    This ties BOTH quadratic `(V')^T V'` (V7) and linear `1^T V'` (V6) in ONE degree-2 sumcheck! -/
theorem combined_v6_v7_sumcheck_sound (m : Nat) (f g : Nat → Fp3) (γ : Fp3) :
    innerFp3 m f (fun i => g i - γ) =
      innerFp3 m f g - γ * totalFp3 (2^m) f := by
  unfold innerFp3
  generalize 2^m = n
  induction n with
  | zero => simp [totalFp3]; grind only
  | succ n ih => rw [totalFp3, totalFp3, totalFp3, ih]; grind only

/-- Furthermore, if the V6 linear positive-cone check fails (`linDiff ≠ 0` in `Fp3`),
    then across `γ ∈ S`, at most ONE bad `γ` can cancel a quadratic discrepancy! -/
theorem v6_linear_separation_over_gamma (quadDiff linDiff γ₁ γ₂ : Fp3)
    (hlin : linDiff ≠ 0)
    (h1 : quadDiff - γ₁ * linDiff = 0)
    (h2 : quadDiff - γ₂ * linDiff = 0) :
    γ₁ = γ₂ := by
  have hsub : (γ₂ - γ₁) * linDiff = 0 := by grind only
  have hz : γ₂ - γ₁ = 0 := Domain.cancel (x := linDiff) hlin (by grind only)
  grind only

/-! ## 3. `Fp3` Evaluation Rows (`EvalLayer`: `Y_E = E · W mod p`, `FABLE_REAL_ZKEVM_BLUEPRINT §B.3`) -/

/-- Three-tier linear observation layer over committed columns `W`:
    - `0 ≤ r < key.rows`: Ajtai commitment rows `A_r · W_a mod q`
    - `key.rows ≤ r < key.rows + nJ`: exact integer norm-projection rows `J_{r'} · W_a`
    - `key.rows + nJ ≤ r < key.rows + nJ + nE`: post-commitment `Fp3` Evaluation Rows `E_{r''} · W_a mod p`
      (`p = 2^{61} - 1`), binding LogUp-GKR column MLE evaluations directly to `Z = W α`! -/
structure EvalLayer where
  height : Nat
  cols   : Nat
  width  : Nat
  key    : Key
  nJ     : Nat
  J      : Mat
  nE     : Nat
  E      : Mat

namespace EvalLayer

def rows (l : EvalLayer) : Nat := l.key.rows + l.nJ + l.nE

def form (l : EvalLayer) (r : Nat) : Vec :=
  if r < l.key.rows then l.key.A r
  else if r < l.key.rows + l.nJ then l.J (r - l.key.rows)
  else l.E (r - (l.key.rows + l.nJ))

def reduce (l : EvalLayer) (r : Nat) (v : Int) : Int :=
  if r < l.key.rows then v % (l.key.q : Int)
  else if r < l.key.rows + l.nJ then v
  else v % (p : Int)

def observe (l : EvalLayer) (W : Mat) : Mat :=
  fun a r => l.reduce r (ip l.height (l.form r) (W a))

def mix (l : EvalLayer) (T α : Mat) : Mat :=
  fun j r => l.reduce r (sumR l.cols fun a => T a r * α a j)

/-- **Homomorphism of `EvalLayer` across `INT8` multi-column folding (`Z = W α`)**:
    Holds simultaneously modulo `q` (Ajtai commitment), over `ℤ` (projection `J`),
    and modulo `p = 2^{61} - 1` (`Fp3` Evaluation Rows `Y_E`)! -/
theorem hom (l : EvalLayer) (W α : Mat) (j r : Nat) :
    l.observe (fold l.cols W α) j r = l.mix (l.observe W) α j r := by
  unfold mix observe
  rw [ip_fold]
  unfold reduce
  by_cases h1 : r < l.key.rows
  · simp only [h1, ↓reduceIte]
    apply mod_sum
    intro i _
    conv => rhs; rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod]
  · simp only [h1, ↓reduceIte]
    by_cases h2 : r < l.key.rows + l.nJ
    · simp only [h2, ↓reduceIte]
    · simp only [h2, ↓reduceIte]
      apply mod_sum
      intro i _
      conv => rhs; rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod]

def Link (l : EvalLayer) (T α V : Mat) : Prop :=
  ∀ j, j < l.width → ∀ r, r < l.rows → V j r = l.mix T α j r

def Open (l : EvalLayer) (T α Z : Mat) (b : Nat) : Prop :=
  Short l.height l.width b Z ∧ l.Link T α (l.observe Z)

def Extracted (l : EvalLayer) (T W : Mat) : Prop :=
  ∀ a, a < l.cols → ∀ r, r < l.rows → l.observe W a r = l.reduce r (T a r)

/-- **Deterministic Unit-Difference Fork Extraction with `Fp3` Evaluation Rows**:
    Rewinding `α` by unit bumps recovers short `W` satisfying ALL Ajtai commitments,
    exact `J` projections, AND `Fp3` Evaluation-Row claims `E · W_a ≡ Y_{E, a} (mod p)`! -/
theorem fork_extract {l : EvalLayer} {T α X : Mat} {Y : Nat → Mat} {b : Nat}
    (hw : 0 < l.width)
    (x : l.Open T α X b)
    (y : ∀ a, a < l.cols → l.Open T (bump α a) (Y a) b) :
    Short l.height l.cols (2 * b) (recover X Y) ∧ Extracted l T (recover X Y) := by
  constructor
  · intro a ha i hi
    have := (y a ha).1 0 hw i hi
    have := x.1 0 hw i hi
    unfold recover; omega
  · intro a ha r hr
    have left := x.2 0 hw r hr
    have right := (y a ha).2 0 hw r hr
    unfold mix observe at left right
    rw [bump_sum α a (fun i => T i r) l.cols ha] at right
    unfold observe recover
    rw [ip_difference]
    by_cases h1 : r < l.key.rows
    · simp only [reduce, h1, ↓reduceIte] at *
      rw [Int.sub_emod, right, left, ← Int.sub_emod]
      congr 1; omega
    · by_cases h2 : r < l.key.rows + l.nJ
      · simp only [reduce, h1, h2, ↓reduceIte] at *
        omega
      · simp only [reduce, h1, h2, ↓reduceIte] at *
        rw [Int.sub_emod, right, left, ← Int.sub_emod]
        congr 1; omega


/-- Forget only the post-commitment evaluation rows. -/
def core (l : EvalLayer) : Split.Layer := ⟨l.height, l.cols, l.width, l.key, l.nJ, l.J⟩

theorem Open.core_open {l : EvalLayer} {T α X : Mat} {b : Nat}
    (h : l.Open T α X b) : l.core.Open T α X b := by
  refine ⟨h.1, fun j hj r hr => ?_⟩
  change r < l.key.rows + l.nJ at hr
  have hrow := h.2 j hj r (by unfold rows; omega)
  by_cases hk : r < l.key.rows <;> simpa only [hk, core, observe, mix, form, reduce, Split.Layer.observe, Split.Layer.mix,
    Split.Layer.form, Split.Layer.reduce, hr, ↓reduceIte] using hrow

/-- Each resampling changes one entry of the selected column. The selected
    column may vary by row, and the signed difference may have either sign. -/
structure GeneralRowFork (l : EvalLayer) (T α X : Mat) (b : Nat) where
  jStar : Nat → Nat
  αFork : Nat → Mat
  Y : Nat → Mat
  jStar_lt : ∀ a, a < l.cols → jStar a < l.width
  same_other : ∀ a, a < l.cols → ∀ c, c < l.cols → c ≠ a →
    αFork a c (jStar a) = α c (jStar a)
  delta_ne_zero : ∀ a, a < l.cols → αFork a a (jStar a) - α a (jStar a) ≠ 0
  delta_bnd : ∀ a, a < l.cols → (αFork a a (jStar a) - α a (jStar a)).natAbs ≤ 254
  delta_coprime : ∀ a, a < l.cols →
    Nat.gcd (αFork a a (jStar a) - α a (jStar a)).natAbs l.key.q = 1
  base : l.Open T α X b
  more : ∀ a, a < l.cols → l.Open T (αFork a) (Y a) b

variable {l : EvalLayer} {T α X : Mat} {b : Nat}

def GeneralRowFork.project (F : GeneralRowFork l T α X b) :
    Split.GeneralRowFork l.core T α X b 254 :=
  ⟨F.jStar, F.αFork, F.Y, F.jStar_lt, F.same_other, F.delta_ne_zero, F.delta_bnd,
   F.delta_coprime, F.base.core_open, fun a ha => (F.more a ha).core_open⟩

/-- In particular the inverse used by the centered recovery cancels each
    signed challenge difference in the commitment ring. -/
theorem GeneralRowFork.inverse (F : GeneralRowFork l T α X b) (a : Nat) (ha : a < l.cols) :
    (l.key.q : Int) ∣ F.project.delta a * modInv (F.project.delta a) l.key.q - 1 :=
  modInv_mul_dvd_sub_one _ _ (F.delta_coprime a ha)

private theorem cancel_p {δ u v : Int} (hne : δ ≠ 0) (hb : δ.natAbs ≤ 254)
    (h : (δ * u) % (p : Int) = (δ * v) % (p : Int)) :
    u % (p : Int) = v % (p : Int) := by
  have table : ∀ i : Fin 254, Nat.gcd (i.val + 1) p = 1 := by decide +kernel
  have hcop : Nat.gcd δ.natAbs p = 1 := by
    have hp := Int.natAbs_pos.mpr hne
    simpa only [Nat.sub_add_cancel hp] using table ⟨δ.natAbs - 1, by omega⟩
  obtain ⟨k, hk⟩ := modInv_mul_dvd_sub_one δ p hcop
  have hinv : modInv δ p * δ = 1 + (p : Int) * k := by
    rw [Int.mul_comm]; omega
  have cancel (z : Int) :
      (modInv δ p * ((δ * z) % (p : Int))) % (p : Int)
        = z % (p : Int) := by
    rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod, ← Int.mul_assoc, hinv,
        Int.add_mul, Int.one_mul, Int.mul_assoc, Int.add_mul_emod_self_left]
  exact (cancel u).symm.trans (by rw [h, cancel])

/-- A cleared denominator gives one short integer column simultaneously
    opening the commitment, the exact projection and every E row modulo p. -/
theorem fork_extract_cleared (hq : 3 ≤ l.key.q) (hOdd : l.key.q % 2 = 1)
    (hSafe : 2 * 254 * (2 * b) + 2 * b < l.key.q)
    (F : GeneralRowFork l T α X b)
    (hDenom : ∀ a, a < l.cols → F.project.denom a = 1) :
    let W := Split.recoverCentered l.core F.project
    Short l.height l.cols (2 * b) W ∧
    (∀ a, a < l.cols → ∀ i, i < l.height →
      F.project.wBar a i = F.project.delta a * W a i) ∧
    Extracted l T W := by
  let W := Split.recoverCentered l.core F.project
  obtain ⟨hs, hw, hem⟩ := Split.fork_extract_cleared hq hOdd (by decide) hSafe F.project hDenom
  refine ⟨hs, hw, fun a ha r hr => ?_⟩
  by_cases hcore : r < l.key.rows + l.nJ
  · by_cases hk : r < l.key.rows <;> simpa only [hk, core, observe, reduce, form, Split.Layer.observe, Split.Layer.reduce,
      Split.Layer.form, hcore, ↓reduceIte] using hem a ha r hcore
  have hkey : ¬ r < l.key.rows := by omega
  let j := F.jStar a
  let δ := F.project.delta a
  let e := l.E (r - (l.key.rows + l.nJ))
  have hj := F.jStar_lt a ha
  have hx := F.base.2 j hj r hr
  have hy := (F.more a ha).2 j hj r hr
  simp only [observe, mix, form, reduce, hcore, hkey, ↓reduceIte] at hx hy ⊢
  have hmul : δ * ip l.height e (W a) = ip l.height e (fun i => F.Y a j i - X j i) := by
    unfold ip
    rw [← sumR_mul_left_ext]
    apply sumR_congr_ext
    intro i hi
    have hwi : F.Y a j i - X j i = δ * W a i := hw a ha i hi
    dsimp only
    rw [hwi]; ac_rfl
  apply cancel_p (δ := δ) (F.delta_ne_zero a ha) (F.delta_bnd a ha)
  rw [hmul, ip_difference, Int.sub_emod, hy, hx, ← Int.sub_emod]
  have hsum := Split.fork_diff_sum ha (fun c => T c r)
    (fun c => α c j) (fun c => F.αFork a c j) (F.same_other a ha)
  rw [hsum, Int.mul_comm]
  rfl

/-- Constructive producer building an `EvalLayer.GeneralRowFork` directly from any short witness `W`
    and valid `INT8` challenge matrix `α` (using `Split.signedUnitStep` so even boundary `α a 0 = 127`
    stays strictly inside `[-127, 127]`), proving `GeneralRowFork` is inhabited without assuming it. -/
def mkHonestGeneralRowFork (l : EvalLayer) (hwPos : 0 < l.width) (b : Nat)
    (W α : Mat) (hW : Short l.height l.cols b W)
    (hα : Split.ValidAlpha l.cols l.width α) :
    GeneralRowFork l (l.observe W) α (fold l.cols W α) (Split.bound l.cols b) where
  jStar := fun _ => 0
  αFork := fun a => Split.signedUnitStep α a
  Y := fun a => fold l.cols W (Split.signedUnitStep α a)
  jStar_lt := fun _ _ => hwPos
  same_other := fun a _ c _ hca => by
    unfold Split.signedUnitStep; simp [hca]
  delta_ne_zero := fun a _ => by
    unfold Split.signedUnitStep; simp only [and_self, ↓reduceIte]; split <;> omega
  delta_bnd := fun a _ => by
    unfold Split.signedUnitStep; simp only [and_self, ↓reduceIte]; split <;> omega
  delta_coprime := fun a _ => by
    have habs : (Split.signedUnitStep α a a 0 - α a 0).natAbs = 1 := by
      unfold Split.signedUnitStep; simp only [and_self, ↓reduceIte]; split <;> omega
    rw [habs]; exact Nat.gcd_one_left l.key.q
  base := ⟨Split.short_fold hW hα, fun j _ r _ => l.hom W α j r⟩
  more := fun a _ =>
    ⟨Split.short_fold hW (Split.signedUnitStep_valid hα a),
     fun j _ r _ => l.hom W (Split.signedUnitStep α a) j r⟩

end EvalLayer

/-! ## 4. LogUp fractional bus -/

/-- A signed-multiplicity LogUp fraction `m / (z - x)` over an invertible field `F`,
    checked without division when `z - x ≠ 0`. -/
structure LogUpTerm (F : Type) where
  mult  : F
  point : F

def polyProduct {F : Type} [CommRing F] : List F → F → F
  | [], _ => 1
  | a :: xs, z => (z - a) * polyProduct xs z

/-- Binary tree step of projective LogUp fraction addition:
    `(nL / dL) + (nR / dR) = (nL * dR + nR * dL) / (dL * dR)`. -/
def logUpStep {F : Type} [CommRing F] (nL dL nR dR : F) : F × F :=
  (nL * dR + nR * dL, dL * dR)

theorem logUpStep_eval {F : Type} [CommRing F] [InvertibleField F]
    (nL dL nR dR : F) (hL : dL ≠ 0) (hR : dR ≠ 0) :
    let (n, d) := logUpStep nL dL nR dR
    d ≠ 0 ∧ n * InvertibleField.inv d = nL * InvertibleField.inv dL + nR * InvertibleField.inv dR := by
  dsimp only [logUpStep]
  have hd : dL * dR ≠ 0 := fun h => hR (Domain.cancel hL h)
  refine ⟨hd, ?_⟩
  have h1 := InvertibleField.left (dL * dR) hd
  have h2 := InvertibleField.left dL hL
  have h3 := InvertibleField.left dR hR
  have hmul : (dL * dR) * ((nL * dR + nR * dL) * InvertibleField.inv (dL * dR)) =
      (dL * dR) * (nL * InvertibleField.inv dL + nR * InvertibleField.inv dR) := by
    calc
      (dL * dR) * ((nL * dR + nR * dL) * InvertibleField.inv (dL * dR))
          = (InvertibleField.inv (dL * dR) * (dL * dR)) * (nL * dR + nR * dL) := by grind only
      _ = 1 * (nL * dR + nR * dL) := by rw [h1]
      _ = nL * (InvertibleField.inv dL * dL) * dR + nR * (InvertibleField.inv dR * dR) * dL := by
          rw [h2, h3]; grind only
      _ = (dL * dR) * (nL * InvertibleField.inv dL + nR * InvertibleField.inv dR) := by grind only
  have hdiff : (dL * dR) * (((nL * dR + nR * dL) * InvertibleField.inv (dL * dR)) -
      (nL * InvertibleField.inv dL + nR * InvertibleField.inv dR)) = 0 := by grind only
  have hz := Domain.cancel hd hdiff
  grind only

/-- Recursive projective LogUp tree reducer: returns `(num, den)` over any list of `(mult, z - x_i)`. -/
def logUpReduce {F : Type} [CommRing F] (z : F) : List (LogUpTerm F) → F × F
  | [] => (0, 1)
  | t :: ts =>
      let (nRest, dRest) := logUpReduce z ts
      logUpStep t.mult (z - t.point) nRest dRest

theorem logUpReduce_den_eq_product {F : Type} [CommRing F] (z : F) (ts : List (LogUpTerm F)) :
    (logUpReduce z ts).2 = polyProduct (ts.map LogUpTerm.point) z := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    simp only [logUpReduce, logUpStep, List.map_cons, polyProduct, ih]

/-- If `logUpReduce z ts` evaluates to numerator `0` with nonzero denominator `den ≠ 0`,
    then every single denominator factor `z - t.point` is invertible and the fractional sum vanishes! -/
theorem logUpReduce_zero_sound {F : Type} [CommRing F] [InvertibleField F]
    (z : F) (ts : List (LogUpTerm F))
    (hden : (logUpReduce z ts).2 ≠ 0)
    (hnum : (logUpReduce z ts).1 = 0) :
    (∀ t ∈ ts, z ≠ t.point) ∧
    (logUpReduce z ts).1 * InvertibleField.inv (logUpReduce z ts).2 = 0 := by
  refine ⟨?_, by rw [hnum, Semiring.zero_mul]⟩
  intro t ht heq
  apply hden
  rw [logUpReduce_den_eq_product]
  have hmem : z ∈ ts.map LogUpTerm.point := by
    rw [heq]
    exact List.mem_map_of_mem ht
  clear hden hnum ht heq
  induction ts with
  | nil => cases hmem
  | cons hd tl ih =>
    simp only [List.map_cons, polyProduct] at hmem ⊢
    rcases List.mem_cons.mp hmem with rfl | htl
    · grind only
    · rw [ih htl]; grind only

end SolanaSlot
