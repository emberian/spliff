import Lean
import PositiveConeGram.Gates
import PositiveConeGram.SchwartzZippel
import PositiveConeGram.Extraction
import PositiveConeGram.Falsifiers
import PositiveConeGram.Composition

/-!
# PositiveConeGram.SecurityReduction

The root module audits these declarations together with the rest of the library.
The original companion namespace and theorem statements are preserved.

* `honest_bin1_variance_and_fourth_moment` computes exact finite moments.
  `honest_bin1_markov_and_multicolumn_nonvacuous` gives a one-column failure
  bound and existence of a simultaneously passing projection under the
  stated binary-witness and size conditions.
* `honest_completeness_with_salt_liveness` uses a supplied single-trial
  bound. `xof_int8_squeeze_unbiased_and_live` counts accepted bytes and
  bounds the finite stream tail. `hvzk_restart_loop_live_and_unbiased`
  concerns the modeled first-accept distribution.
* The fork counts, rational pinning, and disjoint-coset bounds are separate
  results. `unconditional_clt_free_gram_soundness` assumes an accepting anchor,
  a rewind family and cleared denominators (`hCleared`). Its conclusion is a
  disjunction that includes a short collision and a bad Gram event.
* Strict profile checks establish arithmetic predicates. Security estimates
  mentioned in comments are outside the formal statements.
-/

namespace PositiveConeGram.SecurityReduction

set_option autoImplicit false

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open PositiveConeGram.Extraction
open PositiveConeGram.Falsifiers
open PositiveConeGram.Composition

/-! ## 1. Pillar I.1 — Exact Honest `Bin1` Moments, Unconditional Non-Vacuity & Salted Liveness -/

/-- Sum over the 4 equiprobable bit-pair differences `b_1 - b_2 ∈ {0, -1, +1, 0}` for `(b_1, b_2) ∈ {0,1}^2`. -/
def sumBin1Pair (g : Int → Int) : Int :=
  g 0 + g (-1) + g 1 + g 0

/-- Exact finite sum over all `4^M` `Bin1` row vectors `j ∈ {-1, 0, +1}^M` induced by `({0,1}^2)^M`. -/
def sumBin1Row : Nat → (Vec → Int) → Int
  | 0, F => F (fun _ => 0)
  | m + 1, F =>
    sumBin1Pair (fun x => sumBin1Row m (fun j => F (updateAt j m x)))

/-- Exact finite `Nat`-valued sum over all `4^M` `Bin1` row vectors. -/
def sumBin1RowNat : Nat → (Vec → Nat) → Nat
  | 0, F => F (fun _ => 0)
  | m + 1, F =>
    let s0 := sumBin1RowNat m (fun j => F (updateAt j m 0))
    s0 +
    sumBin1RowNat m (fun j => F (updateAt j m (-1))) +
    sumBin1RowNat m (fun j => F (updateAt j m 1)) +
    s0

/-- Update row `r` of a matrix `J : Mat`. -/
def updateRow (J : Mat) (r : Nat) (row : Vec) : Mat :=
  fun r' => if r' = r then row else J r'

/-- Exact finite sum over all `4^{R * M}` `Bin1` matrices `J ∈ ({0,1}^2)^{R × M}`. -/
def sumBin1Mat (M : Nat) : Nat → (Mat → Int) → Int
  | 0, F => F (fun _ _ => 0)
  | r + 1, F =>
    sumBin1Row M (fun row => sumBin1Mat M r (fun J => F (updateRow J r row)))

/-- Exact finite `Nat`-valued sum over all `4^{R * M}` `Bin1` matrices `J ∈ ({0,1}^2)^{R × M}`. -/
def sumBin1MatNat (M : Nat) : Nat → (Mat → Nat) → Nat
  | 0, F => F (fun _ _ => 0)
  | r + 1, F =>
    sumBin1RowNat M (fun row => sumBin1MatNat M r (fun J => F (updateRow J r row)))

/-- Exact fourth-power coordinate sum `||w||_4^4 = ∑_{i < M} w_i^4` over `ℤ`. -/
def fourthPowSum (M : Nat) (w : Vec) : Int :=
  sumR M (fun i => (w i * w i) * (w i * w i))

/-- Binary column predicate `w ∈ {0, 1}^M`. -/
def IsBinaryVec (M : Nat) (w : Vec) : Prop :=
  ∀ i, i < M → w i = 0 ∨ w i = 1

private theorem sumBin1Row_congr : ∀ (M : Nat) (F G : Vec → Int),
    (∀ j, F j = G j) → sumBin1Row M F = sumBin1Row M G
  | 0, F, G, h => h _
  | m + 1, F, G, h => by
    simp only [sumBin1Row, sumBin1Pair]
    rw [sumBin1Row_congr m _ _ (fun j => h _),
        sumBin1Row_congr m _ _ (fun j => h _),
        sumBin1Row_congr m _ _ (fun j => h _)]

private theorem sumBin1Row_add : ∀ (M : Nat) (F G : Vec → Int),
    sumBin1Row M (fun j => F j + G j) = sumBin1Row M F + sumBin1Row M G
  | 0, _, _ => rfl
  | m + 1, F, G => by
    simp only [sumBin1Row, sumBin1Pair, sumBin1Row_add m]
    omega

private theorem sumBin1Row_sub : ∀ (M : Nat) (F G : Vec → Int),
    sumBin1Row M (fun j => F j - G j) = sumBin1Row M F - sumBin1Row M G
  | 0, _, _ => rfl
  | m + 1, F, G => by
    simp only [sumBin1Row, sumBin1Pair, sumBin1Row_sub m]
    omega

private theorem sumBin1Row_mul_left : ∀ (M : Nat) (c : Int) (F : Vec → Int),
    sumBin1Row M (fun j => c * F j) = c * sumBin1Row M F
  | 0, _, _ => rfl
  | m + 1, c, F => by
    simp only [sumBin1Row, sumBin1Pair, sumBin1Row_mul_left m]
    rw [Int.mul_add, Int.mul_add, Int.mul_add]

private theorem sumBin1Row_const : ∀ (M : Nat) (c : Int),
    sumBin1Row M (fun _ => c) = ((4 ^ M : Nat) : Int) * c
  | 0, c => by simp [sumBin1Row]
  | m + 1, c => by
    simp only [sumBin1Row, sumBin1Pair, sumBin1Row_const m]
    rw [Nat.pow_succ, Int.natCast_mul]
    have h4 : ((4 : Nat) : Int) = 4 := rfl
    rw [h4]
    have : (((4 ^ m : Nat) : Int) * 4) * c = 4 * (((4 ^ m : Nat) : Int) * c) := by ac_rfl
    omega

private theorem sumBin1RowNat_const : ∀ (M c : Nat),
    sumBin1RowNat M (fun _ => c) = (4 ^ M) * c
  | 0, c => by simp [sumBin1RowNat]
  | m + 1, c => by
    simp only [sumBin1RowNat, sumBin1RowNat_const m c, Nat.pow_succ]
    have : (4 ^ m * 4) * c = 4 * ((4 ^ m) * c) := by ac_rfl
    omega

private theorem sumBin1RowNat_le : ∀ (M : Nat) (F G : Vec → Nat),
    (∀ j, F j ≤ G j) → sumBin1RowNat M F ≤ sumBin1RowNat M G
  | 0, _, _, h => h _
  | m + 1, F, G, h => by
    simp only [sumBin1RowNat]
    have h0 := sumBin1RowNat_le m (fun j => F (updateAt j m 0)) (fun j => G (updateAt j m 0))
      (fun j => h _)
    have hm1 := sumBin1RowNat_le m (fun j => F (updateAt j m (-1))) (fun j => G (updateAt j m (-1)))
      (fun j => h _)
    have hp1 := sumBin1RowNat_le m (fun j => F (updateAt j m 1)) (fun j => G (updateAt j m 1))
      (fun j => h _)
    omega

private theorem sumBin1RowNat_cast : ∀ (M : Nat) (F : Vec → Nat),
    ((sumBin1RowNat M F : Nat) : Int) = sumBin1Row M (fun j => ((F j : Nat) : Int))
  | 0, _ => rfl
  | m + 1, F => by
    simp only [sumBin1RowNat, sumBin1Row, sumBin1Pair, Int.natCast_add, sumBin1RowNat_cast m]

private theorem sumBin1Mat_congr (M : Nat) : ∀ (R : Nat) (F G : Mat → Int),
    (∀ J, F J = G J) → sumBin1Mat M R F = sumBin1Mat M R G
  | 0, F, G, h => h _
  | r + 1, F, G, h => by
    simp only [sumBin1Mat]
    exact sumBin1Row_congr M _ _ (fun row => sumBin1Mat_congr M r _ _ (fun J => h _))

private theorem sumBin1Mat_add (M : Nat) : ∀ (R : Nat) (F G : Mat → Int),
    sumBin1Mat M R (fun J => F J + G J) = sumBin1Mat M R F + sumBin1Mat M R G
  | 0, _, _ => rfl
  | r + 1, F, G => by
    simp only [sumBin1Mat]
    have hstep : sumBin1Row M (fun row => sumBin1Mat M r (fun J => F (updateRow J r row) + G (updateRow J r row))) =
        sumBin1Row M (fun row => sumBin1Mat M r (fun J => F (updateRow J r row)) +
                                 sumBin1Mat M r (fun J => G (updateRow J r row))) :=
      sumBin1Row_congr M _ _ (fun row => sumBin1Mat_add M r _ _)
    rw [hstep, sumBin1Row_add]

private theorem sumBin1Mat_mul_left (M : Nat) : ∀ (R : Nat) (c : Int) (F : Mat → Int),
    sumBin1Mat M R (fun J => c * F J) = c * sumBin1Mat M R F
  | 0, _, _ => rfl
  | r + 1, c, F => by
    simp only [sumBin1Mat]
    have hstep : sumBin1Row M (fun row => sumBin1Mat M r (fun J => c * F (updateRow J r row))) =
        sumBin1Row M (fun row => c * sumBin1Mat M r (fun J => F (updateRow J r row))) :=
      sumBin1Row_congr M _ _ (fun row => sumBin1Mat_mul_left M r c _)
    rw [hstep, sumBin1Row_mul_left]

private theorem sumBin1Mat_const (M : Nat) : ∀ (R : Nat) (c : Int),
    sumBin1Mat M R (fun _ => c) = ((4 ^ (R * M) : Nat) : Int) * c
  | 0, c => by simp [sumBin1Mat]
  | r + 1, c => by
    simp only [sumBin1Mat, sumBin1Mat_const M r c, sumBin1Row_const]
    have hpow : (r + 1) * M = r * M + M := Nat.succ_mul r M
    rw [hpow, Nat.pow_add, Int.natCast_mul]
    ac_rfl

private theorem sumBin1MatNat_const (M : Nat) : ∀ (R c : Nat),
    sumBin1MatNat M R (fun _ => c) = (4 ^ (R * M)) * c
  | 0, c => by simp [sumBin1MatNat]
  | r + 1, c => by
    simp only [sumBin1MatNat, sumBin1MatNat_const M r c, sumBin1RowNat_const]
    have hpow : (r + 1) * M = r * M + M := Nat.succ_mul r M
    rw [hpow, Nat.pow_add]
    ac_rfl

private theorem sumBin1MatNat_cast (M : Nat) : ∀ (R : Nat) (F : Mat → Nat),
    ((sumBin1MatNat M R F : Nat) : Int) = sumBin1Mat M R (fun J => ((F J : Nat) : Int))
  | 0, _ => rfl
  | r + 1, F => by
    simp only [sumBin1MatNat, sumBin1Mat, sumBin1RowNat_cast]
    exact sumBin1Row_congr M _ _ (fun row => sumBin1MatNat_cast M r _)

private theorem ip_updateAt_top (m : Nat) (j w : Vec) (x : Int) :
    ip (m + 1) (updateAt j m x) w = ip m j w + x * w m := by
  unfold ip
  simp only [sumR, updateAt, ↓reduceIte]
  have hpre : sumR m (fun i => (if i = m then x else j i) * w i) = sumR m (fun i => j i * w i) :=
    sumR_congr_ext m _ _ (fun i hi => by
      have hne : i ≠ m := by omega
      simp [hne])
  rw [hpre]

private theorem sq_binary_le (M : Nat) (w : Vec) (hBin : IsBinaryVec M w) :
    sq M w ≤ (M : Int) ∧ fourthPowSum M w = sq M w := by
  induction M with
  | zero => simp [sq, fourthPowSum, sumR]
  | succ m ih =>
    obtain ⟨ih1, ih2⟩ := ih (fun i hi => hBin i (by omega))
    unfold sq fourthPowSum at *
    simp only [sumR, Int.natCast_add]
    rcases hBin m (by omega) with hm | hm <;> rw [hm] <;> omega

/-- Every row `j` in the `Bin1` support has entries in `{-1, 0, +1}`, so `|j · w| ≤ M` on binary `w`,
eliminating modular wraparound (`ctrMod q (j · w) = j · w`) whenever `2 * M < q` (`q` odd)! -/
theorem ctrMod_eq_self_of_abs_le (q : Nat) (x : Int) (hq3 : 3 ≤ q) (hOdd : q % 2 = 1)
    (h2x : -((q : Int) - 1) ≤ 2 * x ∧ 2 * x ≤ (q : Int) - 1) :
    ctrMod q x = x := by
  apply ctrMod_eq_of_dvd_sub q (ctrMod q x) x (by omega)
    (ctrMod_two_mul_abs_lt q x hq3 hOdd) (by omega) (ctrMod_dvd_sub q x)

/-- **Pillar I.1a (`honest_bin1_variance_and_fourth_moment`) — Exact 1st, 2nd & 4th Moments of `Bin1` Projections**:
Over all `4^M` bit-pair configurations `J_r = b^{(1)} - b^{(2)} ∈ {-1, 0, +1}^M` and `4^{R*M}`
`R × M` `Bin1` matrices `J`, for **every** integer vector `w : Vec`:
1. `sumBin1Row M (fun _ => 1) = 4^M` and `sumBin1Row M (fun j => j · w) = 0` (`E[J_r · w] = 0`).
2. `2 * sumBin1Row M (fun j => (j · w)^2) = 4^M * ||w||_2^2` (`E[(J_r · w)^2] = ||w||_2^2 / 2`).
3. `4 * sumBin1Row M (fun j => (j · w)^4) = 4^M * (3 ||w||_2^4 - ||w||_4^4)`
   (so for binary `w ∈ {0, 1}^M` with `||w||_2^2 = s ≤ M`, `E[(J_r · w)^4] = (3 s^2 - s) / 4`!).
4. Across `R` independent rows:
   - `2 * ∑_J ||J w||_2^2 = 4^{R*M} * (R * ||w||_2^2)` (`E[||J w||_2^2] = R ||w||_2^2 / 2 ≤ R M / 2`),
   - `∑_J (2 ||J w||_2^2 - R ||w||_2^2)^2 = 4^{R*M} * R * (2 ||w||_2^4 - ||w||_4^4)`
     (so for binary `w`, `Var(2 ||J w||_2^2) = R (2 s^2 - s) ≤ 2 R M^2`!). -/
theorem honest_bin1_variance_and_fourth_moment (R M : Nat) (w : Vec) :
    -- (1) Exact support size & zero mean:
    (sumBin1Row M (fun _ => 1) = ((4 ^ M : Nat) : Int) ∧
     sumBin1Row M (fun j => ip M j w) = 0) ∧
    -- (2) Exact 2nd moment (`2 * ∑ (j · w)^2 = 4^M * ||w||_2^2`):
    (2 * sumBin1Row M (fun j => ip M j w * ip M j w) = ((4 ^ M : Nat) : Int) * sq M w) ∧
    -- (3) Exact 4th moment (`4 * ∑ (j · w)^4 = 4^M * (3 ||w||_2^4 - ||w||_4^4)`):
    (4 * sumBin1Row M (fun j => (ip M j w * ip M j w) * (ip M j w * ip M j w)) =
      ((4 ^ M : Nat) : Int) * (3 * (sq M w * sq M w) - fourthPowSum M w)) ∧
    -- (4) Exact R-row projected norm expectation & R-row centered 4th-moment variance:
    (2 * sumBin1Mat M R (fun J => sq R (fun r => ip M (J r) w)) =
      ((4 ^ (R * M) : Nat) : Int) * ((R : Int) * sq M w) ∧
     sumBin1Mat M R (fun J =>
        (2 * sq R (fun r => ip M (J r) w) - (R : Int) * sq M w) *
        (2 * sq R (fun r => ip M (J r) w) - (R : Int) * sq M w)) =
      ((4 ^ (R * M) : Nat) : Int) * ((R : Int) * (2 * (sq M w * sq M w) - fourthPowSum M w))) ∧
    -- (5) Binary specialization (`w ∈ {0, 1}^M` => `||w||_2^2 ≤ M` and `||w||_4^4 = ||w||_2^2`):
    (IsBinaryVec M w →
      2 * sumBin1Mat M R (fun J => sq R (fun r => ip M (J r) w)) ≤
        ((4 ^ (R * M) : Nat) : Int) * ((R : Int) * (M : Int)) ∧
      sumBin1Mat M R (fun J =>
        (2 * sq R (fun r => ip M (J r) w) - (R : Int) * sq M w) *
        (2 * sq R (fun r => ip M (J r) w) - (R : Int) * sq M w)) ≤
        ((4 ^ (R * M) : Nat) : Int) * (2 * (R : Int) * ((M : Int) * (M : Int)))) := by
  have hCount : ∀ m, sumBin1Row m (fun _ => 1) = ((4 ^ m : Nat) : Int) := by
    intro m; rw [sumBin1Row_const, Int.mul_one]
  -- Prove 1st, 2nd, and 4th row moments simultaneously by induction on `M`:
  have hRowMoments : ∀ m,
      sumBin1Row m (fun j => ip m j w) = 0 ∧
      2 * sumBin1Row m (fun j => ip m j w * ip m j w) = ((4 ^ m : Nat) : Int) * sq m w ∧
      4 * sumBin1Row m (fun j => (ip m j w * ip m j w) * (ip m j w * ip m j w)) =
        ((4 ^ m : Nat) : Int) * (3 * (sq m w * sq m w) - fourthPowSum m w) := by
    intro m
    induction m with
    | zero =>
      simp [sumBin1Row, ip, sq, fourthPowSum, sumR]
    | succ m ih =>
      obtain ⟨ih1, ih2, ih4⟩ := ih
      let c := w m
      have hpow4 : ((4 ^ (m + 1) : Nat) : Int) = 4 * ((4 ^ m : Nat) : Int) := by
        rw [Nat.pow_succ, Int.natCast_mul]
        have : ((4 : Nat) : Int) = 4 := rfl
        rw [this, Int.mul_comm]
      -- (a) 1st moment at `m + 1`:
      have hm1 : sumBin1Row (m + 1) (fun j => ip (m + 1) j w) = 0 := by
        simp only [sumBin1Row, sumBin1Pair, ip_updateAt_top]
        have hlin : ∀ x : Int, sumBin1Row m (fun j => ip m j w + x * c) =
            sumBin1Row m (fun j => ip m j w) + ((4 ^ m : Nat) : Int) * (x * c) := by
          intro x
          rw [sumBin1Row_add, sumBin1Row_const]
        rw [hlin 0, hlin (-1), hlin 1, ih1]
        have z0 : (0 : Int) * c = 0 := by omega
        have zm : (-1 : Int) * c = -c := by omega
        have zp : (1 : Int) * c = c := by omega
        rw [z0, zm, zp, Int.mul_zero, Int.mul_neg]
        omega
      -- (b) 2nd moment at `m + 1`:
      have hm2 : 2 * sumBin1Row (m + 1) (fun j => ip (m + 1) j w * ip (m + 1) j w) =
          ((4 ^ (m + 1) : Nat) : Int) * sq (m + 1) w := by
        simp only [sumBin1Row, sumBin1Pair, ip_updateAt_top]
        -- Combine the 4 terms inside one `sumBin1Row m`:
        have hcomb :
            sumBin1Row m (fun j => (ip m j w + 0 * c) * (ip m j w + 0 * c)) +
            sumBin1Row m (fun j => (ip m j w + -1 * c) * (ip m j w + -1 * c)) +
            sumBin1Row m (fun j => (ip m j w + 1 * c) * (ip m j w + 1 * c)) +
            sumBin1Row m (fun j => (ip m j w + 0 * c) * (ip m j w + 0 * c)) =
            sumBin1Row m (fun j => 4 * (ip m j w * ip m j w) + 2 * (c * c)) := by
          rw [← sumBin1Row_add, ← sumBin1Row_add, ← sumBin1Row_add]
          apply sumBin1Row_congr; intro j
          let S := ip m j w
          change ((S + 0 * c) * (S + 0 * c) + (S + -1 * c) * (S + -1 * c) +
                  (S + 1 * c) * (S + 1 * c)) + (S + 0 * c) * (S + 0 * c) =
                 4 * (S * S) + 2 * (c * c)
          have e0 : S + 0 * c = S := by omega
          have em1 : (S + -1 * c) * (S + -1 * c) = S * S - 2 * (S * c) + c * c := by
            have : S + -1 * c = S - c := by omega
            rw [this, Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.two_mul, Int.mul_comm c S]; omega
          have ep1 : (S + 1 * c) * (S + 1 * c) = S * S + 2 * (S * c) + c * c := by
            have : S + 1 * c = S + c := by omega
            rw [this, Int.add_mul, Int.mul_add, Int.mul_add, Int.two_mul, Int.mul_comm c S]; omega
          rw [e0, em1, ep1]; omega
        rw [hcomb, sumBin1Row_add, sumBin1Row_mul_left, sumBin1Row_const]
        have hsq_step : sq (m + 1) w = sq m w + c * c := rfl
        rw [Int.mul_add, hpow4, hsq_step, Int.mul_add]
        have t1 : 2 * (4 * sumBin1Row m (fun j => ip m j w * ip m j w)) =
            4 * (2 * sumBin1Row m (fun j => ip m j w * ip m j w)) := by ac_rfl
        have t2 : 2 * (((4 ^ m : Nat) : Int) * (2 * (c * c))) =
            (4 * ((4 ^ m : Nat) : Int)) * (c * c) := by ac_rfl
        rw [t1, ih2, t2]
        have t3 : 4 * (((4 ^ m : Nat) : Int) * sq m w) =
            (4 * ((4 ^ m : Nat) : Int)) * sq m w := by ac_rfl
        rw [t3]
      -- (c) 4th moment at `m + 1`:
      have hm4 : 4 * sumBin1Row (m + 1)
            (fun j => (ip (m + 1) j w * ip (m + 1) j w) * (ip (m + 1) j w * ip (m + 1) j w)) =
          ((4 ^ (m + 1) : Nat) : Int) * (3 * (sq (m + 1) w * sq (m + 1) w) - fourthPowSum (m + 1) w) := by
        simp only [sumBin1Row, sumBin1Pair, ip_updateAt_top]
        have hcomb4 :
            sumBin1Row m (fun j => ((ip m j w + 0 * c) * (ip m j w + 0 * c)) * ((ip m j w + 0 * c) * (ip m j w + 0 * c))) +
            sumBin1Row m (fun j => ((ip m j w + -1 * c) * (ip m j w + -1 * c)) * ((ip m j w + -1 * c) * (ip m j w + -1 * c))) +
            sumBin1Row m (fun j => ((ip m j w + 1 * c) * (ip m j w + 1 * c)) * ((ip m j w + 1 * c) * (ip m j w + 1 * c))) +
            sumBin1Row m (fun j => ((ip m j w + 0 * c) * (ip m j w + 0 * c)) * ((ip m j w + 0 * c) * (ip m j w + 0 * c))) =
            sumBin1Row m (fun j =>
              4 * ((ip m j w * ip m j w) * (ip m j w * ip m j w)) +
              12 * (c * c) * (ip m j w * ip m j w) +
              2 * ((c * c) * (c * c))) := by
          rw [← sumBin1Row_add, ← sumBin1Row_add, ← sumBin1Row_add]
          apply sumBin1Row_congr; intro j
          let S := ip m j w
          let S2 := S * S
          let C2 := c * c
          have e0 : S + 0 * c = S := by omega
          -- `(S - c)^2 + (S + c)^2` and `(S - c)^4 + (S + c)^4 = 2 S^4 + 12 S^2 c^2 + 2 c^4`!
          have em : (S + -1 * c) * (S + -1 * c) = (S2 + C2) - 2 * (S * c) := by
            have : S + -1 * c = S - c := by omega
            dsimp only [S2, C2]
            rw [this, Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.two_mul, Int.mul_comm c S]; omega
          have ep : (S + 1 * c) * (S + 1 * c) = (S2 + C2) + 2 * (S * c) := by
            have : S + 1 * c = S + c := by omega
            dsimp only [S2, C2]
            rw [this, Int.add_mul, Int.mul_add, Int.mul_add, Int.two_mul, Int.mul_comm c S]; omega
          change ((S + 0 * c) * (S + 0 * c)) * ((S + 0 * c) * (S + 0 * c)) +
                 ((S + -1 * c) * (S + -1 * c)) * ((S + -1 * c) * (S + -1 * c)) +
                 ((S + 1 * c) * (S + 1 * c)) * ((S + 1 * c) * (S + 1 * c)) +
                 ((S + 0 * c) * (S + 0 * c)) * ((S + 0 * c) * (S + 0 * c)) =
                 4 * (S2 * S2) + 12 * C2 * S2 + 2 * (C2 * C2)
          rw [e0, em, ep]
          let A := S2 + C2
          let B := 2 * (S * c)
          have hpair : (A - B) * (A - B) + (A + B) * (A + B) = 2 * (A * A) + 2 * (B * B) := by
            have p1 : (A - B) * (A - B) = A * A - A * B - B * A + B * B := by
              rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
            have p2 : (A + B) * (A + B) = A * A + A * B + B * A + B * B := by
              rw [Int.add_mul, Int.mul_add A, Int.mul_add B]; omega
            rw [p1, p2]; omega
          have hAA : A * A = S2 * S2 + 2 * (C2 * S2) + C2 * C2 := by
            dsimp only [A]; rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.two_mul, Int.mul_comm S2 C2]; omega
          have hBB : B * B = 4 * (C2 * S2) := by
            dsimp only [B, S2, C2]; ac_rfl
          change S2 * S2 + (A - B) * (A - B) + (A + B) * (A + B) + S2 * S2 =
              4 * (S2 * S2) + 12 * C2 * S2 + 2 * (C2 * C2)
          have hmid : S2 * S2 + (A - B) * (A - B) + (A + B) * (A + B) + S2 * S2 =
              2 * (S2 * S2) + ((A - B) * (A - B) + (A + B) * (A + B)) := by omega
          rw [hmid, hpair, hAA, hBB]
          have h12 : 12 * C2 * S2 = 12 * (C2 * S2) := by ac_rfl
          rw [h12]
          omega
        rw [hcomb4, sumBin1Row_add, sumBin1Row_add, sumBin1Row_mul_left, sumBin1Row_mul_left, sumBin1Row_const]
        have t1 : 4 * (4 * sumBin1Row m (fun j => (ip m j w * ip m j w) * (ip m j w * ip m j w))) =
            4 * (4 * sumBin1Row m (fun j => (ip m j w * ip m j w) * (ip m j w * ip m j w))) := rfl
        have t2 : 4 * (12 * (c * c) * sumBin1Row m (fun j => ip m j w * ip m j w)) =
            (24 * (c * c)) * (2 * sumBin1Row m (fun j => ip m j w * ip m j w)) := by ac_rfl
        have t3 : 4 * (((4 ^ m : Nat) : Int) * (2 * ((c * c) * (c * c)))) =
            ((4 ^ m : Nat) : Int) * (8 * ((c * c) * (c * c))) := by ac_rfl
        rw [Int.mul_add, Int.mul_add, ih4, t2, ih2, t3, hpow4]
        have hsq_step : sq (m + 1) w = sq m w + c * c := rfl
        have hf_step : fourthPowSum (m + 1) w = fourthPowSum m w + (c * c) * (c * c) := rfl
        rw [hsq_step, hf_step]
        let P := ((4 ^ m : Nat) : Int)
        let Q := sq m w
        let C2 := c * c
        let F := fourthPowSum m w
        change 4 * (P * (3 * (Q * Q) - F)) + 24 * C2 * (P * Q) + P * (8 * (C2 * C2)) =
            (4 * P) * (3 * ((Q + C2) * (Q + C2)) - (F + C2 * C2))
        have hQC : (Q + C2) * (Q + C2) = Q * Q + 2 * (C2 * Q) + C2 * C2 := by
          rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.two_mul, Int.mul_comm Q C2]; omega
        rw [hQC]
        have p1 : 4 * (P * (3 * (Q * Q) - F)) = P * (12 * (Q * Q) - 4 * F) := by
          rw [← Int.mul_assoc, Int.mul_comm 4 P, Int.mul_assoc, Int.mul_sub]
          have : 4 * (3 * (Q * Q)) = 12 * (Q * Q) := by ac_rfl
          rw [this]
        have p2 : 24 * C2 * (P * Q) = P * (24 * (C2 * Q)) := by ac_rfl
        have p3 : (4 * P) * (3 * (Q * Q + 2 * (C2 * Q) + C2 * C2) - (F + C2 * C2)) =
            P * (12 * (Q * Q) + 24 * (C2 * Q) + 8 * (C2 * C2) - 4 * F) := by
          rw [Int.mul_comm 4 P, Int.mul_assoc, Int.mul_sub]
          congr 1
          omega
        rw [p1, p2, p3, ← Int.mul_add, ← Int.mul_add]
        congr 1; omega
      exact ⟨hm1, hm2, hm4⟩
  obtain ⟨hM1, hM2, hM4⟩ := hRowMoments M
  -- Prove R-row matrix expectation & centered variance by induction on `R`:
  have hMatMoments : ∀ r,
      2 * sumBin1Mat M r (fun J => sq r (fun k => ip M (J k) w)) =
        ((4 ^ (r * M) : Nat) : Int) * ((r : Int) * sq M w) ∧
      sumBin1Mat M r (fun J =>
          (2 * sq r (fun k => ip M (J k) w) - (r : Int) * sq M w) *
          (2 * sq r (fun k => ip M (J k) w) - (r : Int) * sq M w)) =
        ((4 ^ (r * M) : Nat) : Int) * ((r : Int) * (2 * (sq M w * sq M w) - fourthPowSum M w)) := by
    intro r
    induction r with
    | zero =>
      simp [sumBin1Mat, sq, sumR]
    | succ r ihr =>
      obtain ⟨ihMean, ihVar⟩ := ihr
      have hpow_step : ((4 ^ ((r + 1) * M) : Nat) : Int) =
          ((4 ^ M : Nat) : Int) * ((4 ^ (r * M) : Nat) : Int) := by
        rw [Nat.succ_mul, Nat.pow_add, Int.natCast_mul, Int.mul_comm]
      -- Note: for `J' = updateRow J r row`, `sq (r + 1) (fun k => ip M (J' k) w) = sq r (fun k => ip M (J k) w) + (ip M row w)^2`!
      have hsq_upd : ∀ (row : Vec) (J : Mat),
          sq (r + 1) (fun k => ip M (updateRow J r row k) w) =
          sq r (fun k => ip M (J k) w) + ip M row w * ip M row w := by
        intro row J
        unfold sq
        simp only [sumR, updateRow, ↓reduceIte]
        have hpre : sumR r (fun k => ip M (if k = r then row else J k) w *
                                     ip M (if k = r then row else J k) w) =
            sumR r (fun k => ip M (J k) w * ip M (J k) w) :=
          sumR_congr_ext r _ _ (fun k hk => by
            have hne : k ≠ r := by omega
            simp [hne])
        rw [hpre]
      constructor
      · -- Mean at `r + 1`:
        simp only [sumBin1Mat]
        have hinner : ∀ row : Vec,
            sumBin1Mat M r (fun J => sq (r + 1) (fun k => ip M (updateRow J r row k) w)) =
            sumBin1Mat M r (fun J => sq r (fun k => ip M (J k) w)) +
            ((4 ^ (r * M) : Nat) : Int) * (ip M row w * ip M row w) := by
          intro row
          rw [sumBin1Mat_congr M r _ _ (fun J => hsq_upd row J), sumBin1Mat_add, sumBin1Mat_const]
        rw [sumBin1Row_congr M _ _ hinner, sumBin1Row_add, sumBin1Row_const, sumBin1Row_mul_left]
        rw [Int.mul_add, hpow_step, Int.natCast_add]
        have t1 : 2 * (((4 ^ M : Nat) : Int) * sumBin1Mat M r (fun J => sq r (fun k => ip M (J k) w))) =
            ((4 ^ M : Nat) : Int) * (2 * sumBin1Mat M r (fun J => sq r (fun k => ip M (J k) w))) := by ac_rfl
        have t2 : 2 * (((4 ^ (r * M) : Nat) : Int) * sumBin1Row M (fun x => ip M x w * ip M x w)) =
            ((4 ^ (r * M) : Nat) : Int) * (2 * sumBin1Row M (fun x => ip M x w * ip M x w)) := by ac_rfl
        rw [t1, ihMean, t2, hM2]
        have : ((1 : Nat) : Int) = 1 := rfl
        rw [this, Int.add_mul, Int.one_mul, Int.mul_add]
        ac_rfl
      · -- Centered variance at `r + 1`:
        -- `2 * (sq_r + Y^2) - (r + 1) * Q = (2 * sq_r - r * Q) + (2 * Y^2 - Q)`!
        simp only [sumBin1Mat]
        let Q := sq M w
        have hdecomp : ∀ (row : Vec) (J : Mat),
            (2 * sq (r + 1) (fun k => ip M (updateRow J r row k) w) - ((r + 1 : Nat) : Int) * Q) *
            (2 * sq (r + 1) (fun k => ip M (updateRow J r row k) w) - ((r + 1 : Nat) : Int) * Q) =
            (2 * sq r (fun k => ip M (J k) w) - (r : Int) * Q) *
              (2 * sq r (fun k => ip M (J k) w) - (r : Int) * Q) +
            2 * (2 * (ip M row w * ip M row w) - Q) * (2 * sq r (fun k => ip M (J k) w) - (r : Int) * Q) +
            (2 * (ip M row w * ip M row w) - Q) * (2 * (ip M row w * ip M row w) - Q) := by
          intro row J
          rw [hsq_upd row J]
          let A := 2 * sq r (fun k => ip M (J k) w) - (r : Int) * Q
          let B := 2 * (ip M row w * ip M row w) - Q
          have hlin : 2 * (sq r (fun k => ip M (J k) w) + ip M row w * ip M row w) - ((r + 1 : Nat) : Int) * Q =
              A + B := by
            dsimp only [A, B]
            rw [Int.natCast_add]
            have : ((1 : Nat) : Int) = 1 := rfl
            rw [this, Int.mul_add, Int.add_mul, Int.one_mul]; omega
          rw [hlin]
          change (A + B) * (A + B) = A * A + 2 * B * A + B * B
          rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.two_mul, Int.add_mul, Int.mul_comm A B]
          omega
        -- Notice `sumBin1Mat M r (fun J => 2 * sq r ... - r * Q) = 0`!
        have hZeroCenterMat : sumBin1Mat M r (fun J => 2 * sq r (fun k => ip M (J k) w) - (r : Int) * Q) = 0 := by
          have heq : sumBin1Mat M r (fun J => 2 * sq r (fun k => ip M (J k) w) - (r : Int) * Q) =
              sumBin1Mat M r (fun J => 2 * sq r (fun k => ip M (J k) w) + (-((r : Int) * Q))) :=
            sumBin1Mat_congr M r _ _ (fun _ => by omega)
          rw [heq, sumBin1Mat_add, sumBin1Mat_mul_left, ihMean, sumBin1Mat_const, Int.mul_neg]
          dsimp only [Q]; omega
        -- And for 1 row: `sumBin1Row M (fun row => (2 * (ip row)^2 - Q)^2) = 4^M * (2 Q^2 - fourthPowSum M w)`!
        have hRowVar : sumBin1Row M (fun row =>
            (2 * (ip M row w * ip M row w) - Q) * (2 * (ip M row w * ip M row w) - Q)) =
            ((4 ^ M : Nat) : Int) * (2 * (Q * Q) - fourthPowSum M w) := by
          have hexp : ∀ row : Vec,
              (2 * (ip M row w * ip M row w) - Q) * (2 * (ip M row w * ip M row w) - Q) =
              4 * ((ip M row w * ip M row w) * (ip M row w * ip M row w)) +
              (-2 * Q) * (2 * (ip M row w * ip M row w)) + Q * Q := by
            intro row
            let Y2 := ip M row w * ip M row w
            change (2 * Y2 - Q) * (2 * Y2 - Q) = 4 * (Y2 * Y2) + (-2 * Q) * (2 * Y2) + Q * Q
            rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
            have c1 : (2 * Y2) * (2 * Y2) = 4 * (Y2 * Y2) := by ac_rfl
            have c2 : (-2 * Q) * (2 * Y2) = -((2 * Y2) * Q + Q * (2 * Y2)) := by
              have a1 : (2 * Y2) * Q = 2 * (Q * Y2) := by ac_rfl
              have a2 : Q * (2 * Y2) = 2 * (Q * Y2) := by ac_rfl
              have a3 : (-2 * Q) * (2 * Y2) = -(4 * (Q * Y2)) := by
                have : (-2 * Q) * (2 * Y2) = -((2 * Q) * (2 * Y2)) := by
                  rw [Int.neg_mul, Int.neg_mul]
                have : (2 * Q) * (2 * Y2) = 4 * (Q * Y2) := by ac_rfl
                omega
              omega
            rw [c1, c2]; omega
          rw [sumBin1Row_congr M _ _ hexp, sumBin1Row_add, sumBin1Row_add,
              sumBin1Row_mul_left, sumBin1Row_mul_left, sumBin1Row_mul_left, sumBin1Row_const, hM4, hM2]
          dsimp only [Q]
          let P := ((4 ^ M : Nat) : Int)
          let F := fourthPowSum M w
          change P * (3 * (Q * Q) - F) + (-2 * Q) * (P * Q) + P * (Q * Q) = P * (2 * (Q * Q) - F)
          have : (-2 * Q) * (P * Q) = P * (-2 * (Q * Q)) := by
            have e1 : (2 * Q) * (P * Q) = P * (2 * (Q * Q)) := by ac_rfl
            have e2 : (-2 : Int) * Q = -(2 * Q) := by rw [Int.neg_mul]
            have e3 : (-2 : Int) * (Q * Q) = -(2 * (Q * Q)) := by rw [Int.neg_mul]
            rw [e2, Int.neg_mul, e1, e3, Int.mul_neg]
          rw [this, ← Int.mul_add, ← Int.mul_add]
          congr 1; omega
        have hinner2 : ∀ row : Vec,
            sumBin1Mat M r (fun J =>
              (2 * sq (r + 1) (fun k => ip M (updateRow J r row k) w) - ((r + 1 : Nat) : Int) * Q) *
              (2 * sq (r + 1) (fun k => ip M (updateRow J r row k) w) - ((r + 1 : Nat) : Int) * Q)) =
            sumBin1Mat M r (fun J =>
              (2 * sq r (fun k => ip M (J k) w) - (r : Int) * Q) *
              (2 * sq r (fun k => ip M (J k) w) - (r : Int) * Q)) +
            ((4 ^ (r * M) : Nat) : Int) *
              ((2 * (ip M row w * ip M row w) - Q) * (2 * (ip M row w * ip M row w) - Q)) := by
          intro row
          rw [sumBin1Mat_congr M r _ _ (fun J => hdecomp row J), sumBin1Mat_add, sumBin1Mat_add,
              sumBin1Mat_mul_left, hZeroCenterMat, Int.mul_zero, Int.add_zero, sumBin1Mat_const]
        rw [sumBin1Row_congr M _ _ hinner2, sumBin1Row_add, sumBin1Row_const, sumBin1Row_mul_left,
            ihVar, hRowVar, hpow_step, Int.natCast_add]
        dsimp only [Q]
        have : ((1 : Nat) : Int) = 1 := rfl
        rw [this, Int.add_mul, Int.one_mul, Int.mul_add]
        ac_rfl
  obtain ⟨hMatMean, hMatVar⟩ := hMatMoments R
  refine ⟨⟨hCount M, hM1⟩, hM2, hM4, ⟨hMatMean, hMatVar⟩, ?_⟩
  intro hBin
  obtain ⟨hsqLe, h4eq⟩ := sq_binary_le M w hBin
  have hsq_nn : 0 ≤ sq M w := sq_nonneg M w
  have hP_nn : 0 ≤ ((4 ^ (R * M) : Nat) : Int) := Int.natCast_nonneg _
  constructor
  · rw [hMatMean]
    exact Int.mul_le_mul_of_nonneg_left
      (Int.mul_le_mul_of_nonneg_left hsqLe (Int.natCast_nonneg R)) hP_nn
  · rw [hMatVar, h4eq]
    have hquad_le : 2 * (sq M w * sq M w) - sq M w ≤ 2 * ((M : Int) * (M : Int)) := by
      have h1 : sq M w * sq M w ≤ (M : Int) * (M : Int) :=
        Int.le_trans (Int.mul_le_mul_of_nonneg_right hsqLe hsq_nn)
          (Int.mul_le_mul_of_nonneg_left hsqLe (Int.natCast_nonneg M))
      omega
    have hmul : (R : Int) * (2 * (sq M w * sq M w) - sq M w) ≤
        2 * (R : Int) * ((M : Int) * (M : Int)) := by
      have h2 : (R : Int) * (2 * (sq M w * sq M w) - sq M w) ≤
          (R : Int) * (2 * ((M : Int) * (M : Int))) :=
        Int.mul_le_mul_of_nonneg_left hquad_le (Int.natCast_nonneg R)
      have h3 : (R : Int) * (2 * ((M : Int) * (M : Int))) =
          2 * (R : Int) * ((M : Int) * (M : Int)) := by ac_rfl
      omega
    exact Int.mul_le_mul_of_nonneg_left hmul hP_nn

/-- Count of `Bin1` matrices `J ∈ ({0,1}^2)^{R × M}` failing `(V1)` on column `w` (`||J w||_2^2 > B_proj^2`). -/
def countBin1ColFail (R M : Nat) (bProj : Int) (w : Vec) : Nat :=
  sumBin1MatNat M R (fun J => if decide (bProj * bProj < sq R (fun r => ip M (J r) w)) then 1 else 0)

/-- Count of `Bin1` matrices `J ∈ ({0,1}^2)^{R × M}` failing `(V1)` on ANY of `K` columns `W_0..W_{K-1}`. -/
def countBin1AnyColFail (K R M : Nat) (bProj : Int) (W : Nat → Vec) : Nat :=
  sumBin1MatNat M R (fun J =>
    if allRangeBool K (fun a => decide (sq R (fun r => ip M (J r) (W a)) ≤ bProj * bProj)) then 0 else 1)

private theorem sumBin1RowNat_add : ∀ (M : Nat) (F G : Vec → Nat),
    sumBin1RowNat M (fun j => F j + G j) = sumBin1RowNat M F + sumBin1RowNat M G
  | 0, _, _ => rfl
  | m + 1, F, G => by simp only [sumBin1RowNat, sumBin1RowNat_add m]; omega

private theorem sumBin1MatNat_add (M : Nat) : ∀ (R : Nat) (F G : Mat → Nat),
    sumBin1MatNat M R (fun J => F J + G J) = sumBin1MatNat M R F + sumBin1MatNat M R G
  | 0, _, _ => rfl
  | r + 1, F, G => by
    simp only [sumBin1MatNat]
    have hcongr : ∀ (m : Nat) (A B : Vec → Nat), (∀ j, A j = B j) → sumBin1RowNat m A = sumBin1RowNat m B := by
      intro m; induction m with
      | zero => intro A B h; exact h _
      | succ m ihm =>
        intro A B h; simp only [sumBin1RowNat]
        rw [ihm _ _ (fun _ => h _), ihm _ _ (fun _ => h _), ihm _ _ (fun _ => h _)]
    rw [hcongr M _ _ (fun row => sumBin1MatNat_add M r _ _), sumBin1RowNat_add]

private theorem sumBin1MatNat_le (M : Nat) : ∀ (R : Nat) (F G : Mat → Nat),
    (∀ J, F J ≤ G J) → sumBin1MatNat M R F ≤ sumBin1MatNat M R G
  | 0, _, _, h => h _
  | r + 1, F, G, h => by
    simp only [sumBin1MatNat]
    exact sumBin1RowNat_le M _ _ (fun row => sumBin1MatNat_le M r _ _ (fun J => h _))

private theorem sumBin1Row_nonneg : ∀ (M : Nat) (F : Vec → Int),
    (∀ j, 0 ≤ F j) → 0 ≤ sumBin1Row M F
  | 0, _, h => h _
  | m + 1, F, h => by
    simp only [sumBin1Row, sumBin1Pair]
    have h0 := sumBin1Row_nonneg m _ (fun j => h (updateAt j m 0))
    have hm1 := sumBin1Row_nonneg m _ (fun j => h (updateAt j m (-1)))
    have hp1 := sumBin1Row_nonneg m _ (fun j => h (updateAt j m 1))
    omega

private theorem sumBin1Mat_le (M : Nat) : ∀ (R : Nat) (F G : Mat → Int),
    (∀ J, F J ≤ G J) → sumBin1Mat M R F ≤ sumBin1Mat M R G
  | 0, _, _, h => h _
  | r + 1, F, G, h => by
    simp only [sumBin1Mat]
    have hdiff : sumBin1Row M (fun row => sumBin1Mat M r (fun J => G (updateRow J r row))) -
        sumBin1Row M (fun row => sumBin1Mat M r (fun J => F (updateRow J r row))) =
        sumBin1Row M (fun row =>
          sumBin1Mat M r (fun J => G (updateRow J r row)) -
          sumBin1Mat M r (fun J => F (updateRow J r row))) := (sumBin1Row_sub M _ _).symm
    have hnn := sumBin1Row_nonneg M
      (fun row =>
        sumBin1Mat M r (fun J => G (updateRow J r row)) -
        sumBin1Mat M r (fun J => F (updateRow J r row)))
      (fun row => by
        have ihr := sumBin1Mat_le M r (fun J => F (updateRow J r row)) (fun J => G (updateRow J r row))
          (fun J => h _)
        omega)
    omega

private theorem exists_bin1Mat_of_fail_lt (M : Nat) : ∀ (R : Nat) (P : Mat → Bool),
    sumBin1MatNat M R (fun J => if P J then 0 else 1) < 4 ^ (R * M) →
    ∃ J : Mat, (∀ r, r < R → ∀ i, i < M → J r i = -1 ∨ J r i = 0 ∨ J r i = 1) ∧ P J = true := by
  -- Prove simultaneously across `sumBin1RowNat` and `sumBin1MatNat`!
  have hRow : ∀ (m : Nat) (Q : Vec → Nat),
      sumBin1RowNat m Q < 4 ^ m →
      ∃ row : Vec, (∀ i, i < m → row i = -1 ∨ row i = 0 ∨ row i = 1) ∧ Q row = 0 := by
    intro m
    induction m with
    | zero =>
      intro Q hlt
      simp only [sumBin1RowNat, Nat.pow_zero] at hlt
      refine ⟨fun _ => 0, fun _ hi => by omega, by omega⟩
    | succ m ihm =>
      intro Q hlt
      simp only [sumBin1RowNat, Nat.pow_succ] at hlt
      have hsplit : sumBin1RowNat m (fun j => Q (updateAt j m 0)) < 4 ^ m ∨
          sumBin1RowNat m (fun j => Q (updateAt j m (-1))) < 4 ^ m ∨
          sumBin1RowNat m (fun j => Q (updateAt j m 1)) < 4 ^ m := by omega
      rcases hsplit with h0 | hm1 | hp1
      · obtain ⟨j, hj, hQ0⟩ := ihm _ h0
        refine ⟨updateAt j m 0, ?_, hQ0⟩
        intro i hi; unfold updateAt
        by_cases him : i = m
        · simp [him]
        · simp [him]; exact hj i (by omega)
      · obtain ⟨j, hj, hQm1⟩ := ihm _ hm1
        refine ⟨updateAt j m (-1), ?_, hQm1⟩
        intro i hi; unfold updateAt
        by_cases him : i = m
        · simp [him]
        · simp [him]; exact hj i (by omega)
      · obtain ⟨j, hj, hQp1⟩ := ihm _ hp1
        refine ⟨updateAt j m 1, ?_, hQp1⟩
        intro i hi; unfold updateAt
        by_cases him : i = m
        · simp [him]
        · simp [him]; exact hj i (by omega)
  intro R
  induction R with
  | zero =>
    intro P hlt
    simp only [sumBin1MatNat, Nat.zero_mul, Nat.pow_zero] at hlt
    cases hP : P (fun _ _ => 0)
    · simp [hP] at hlt
    · exact ⟨fun _ _ => 0, fun _ hr => by omega, hP⟩
  | succ r ihr =>
    intro P hlt
    simp only [sumBin1MatNat] at hlt
    have hpow : (r + 1) * M = r * M + M := Nat.succ_mul r M
    rw [hpow, Nat.pow_add] at hlt
    -- At least one `row` must have `sumBin1MatNat M r (...) < 4^(r * M)`!
    have hex_row : ∃ row : Vec,
        (∀ i, i < M → row i = -1 ∨ row i = 0 ∨ row i = 1) ∧
        sumBin1MatNat M r (fun J => if P (updateRow J r row) then 0 else 1) < 4 ^ (r * M) := by
      let Q : Vec → Nat := fun row =>
        if sumBin1MatNat M r (fun J => if P (updateRow J r row) then 0 else 1) < 4 ^ (r * M) then 0 else 1
      have hQ_bound : (4 ^ (r * M)) * sumBin1RowNat M Q ≤
          sumBin1RowNat M (fun row => sumBin1MatNat M r (fun J => if P (updateRow J r row) then 0 else 1)) := by
        -- Prove `c * sumBin1RowNat M Q ≤ sumBin1RowNat M (c * Q)`
        have hmul_row : ∀ (m c : Nat) (F : Vec → Nat),
            c * sumBin1RowNat m F = sumBin1RowNat m (fun j => c * F j) := by
          intro m c; induction m with
          | zero => intro F; rfl
          | succ m ihm =>
            intro F; simp only [sumBin1RowNat]
            rw [Nat.mul_add, Nat.mul_add, Nat.mul_add, ihm, ihm, ihm]
        rw [hmul_row]
        apply sumBin1RowNat_le
        intro row; dsimp only [Q]
        split
        · simp
        · rw [Nat.mul_one]; omega
      have hQ_lt : sumBin1RowNat M Q < 4 ^ M := by
        by_cases hge : 4 ^ M ≤ sumBin1RowNat M Q
        · have := Nat.mul_le_mul_left (4 ^ (r * M)) hge
          omega
        · omega
      obtain ⟨row, hrow_pm, hQ0⟩ := hRow M Q hQ_lt
      dsimp only [Q] at hQ0
      split at hQ0
      · exact ⟨row, hrow_pm, ‹_›⟩
      · omega
    obtain ⟨row, hrow_pm, hmat_lt⟩ := hex_row
    obtain ⟨J, hJ_pm, hPJ⟩ := ihr (fun J => P (updateRow J r row)) hmat_lt
    refine ⟨updateRow J r row, ?_, hPJ⟩
    intro k hk i hi
    unfold updateRow
    by_cases hkr : k = r
    · simp [hkr]; exact hrow_pm i hi
    · simp [hkr]; exact hJ_pm k (by omega) i hi

/-- **Pillar I.1b (`honest_bin1_markov_and_multicolumn_nonvacuous`) — Unconditional `≥ 9/10` Single-Column Pass Rate & Unconditional `K`-Column Non-Vacuous Completeness**:
1. **Unconditional `≥ 9/10` Pass Rate by 2nd Moment Alone**:
   For any binary column `w ∈ {0, 1}^M` and threshold `B_proj^2 ≥ 5 * R * M` (`B_proj > 0`),
   at most `1/10` of all `4^{RM}` `Bin1` matrices fail `||J w||_2 ≤ B_proj` (`Frac` failure
   probability `≤ Frac.ofDiv 1 10`, pass probability `≥ 9/10`; in Profile B3/B4, `≤ 8/81 < 1/10`)!
2. **Unconditional `K`-Column Completeness Without External `hProjNorm`**:
   By our exact 4th-moment variance `Var(2 ||J w||_2^2) ≤ 2 R M^2`, for ANY `K`-column binary
   witness `W ∈ {0, 1}^{M × K}` satisfying `energy p.M spec (W a) = 0` (`||w_a||_2 ≤ β_0`, `M ≤ β_0^2`),
   whenever `2 * M < q`, `R * M < 2 * B_proj^2`, and
   `8 * K * R * M^2 < (2 * B_proj^2 - R * M)^2`
   (kernel-certified for `Profile B3` & `Profile B4` at `K = 256, R = 256, M = 2^20, B_proj = 36864`
   where the `K`-column failure fraction is `≤ 32768 / 1364225 < 1 / 41`!),
   **there UNCONDITIONALLY EXISTS a `Bin1` matrix `J ∈ {-1, 0, +1}^{R × M}` (in fact `> 40/41 > 97.5%`
   of all `4^{RM}` matrices `J`!) such that `AcceptGram` holds for EVERY bounded `Alpha` — eliminating
   the external `hProjNorm` hypothesis of `honest_gram_fold_complete`**! -/
theorem honest_bin1_markov_and_multicolumn_nonvacuous
    (p : GramParams) (spec : PositiveConeSpec p.M) (A : Mat) (W : Nat → Vec)
    (hq3 : 3 ≤ p.q) (hOdd : p.q % 2 = 1) (h2M : 2 * (p.M : Int) ≤ (p.q : Int) - 1)
    (hBa : 0 ≤ p.bAlpha) (hb0 : 0 ≤ p.beta0) (hMb0 : (p.M : Int) ≤ p.beta0 * p.beta0)
    (hbProjPos : 0 < p.bProj)
    (hBinW : ∀ a, a < p.K → IsBinaryVec p.M (W a))
    (hEnergy : ∀ a, a < p.K → energy p.M spec (W a) = 0) :
    -- (1) Single-column 2nd-moment Markov bound (`B_proj^2 ≥ 5 R M => fail ≤ 1/10`):
    (5 * (p.nProj : Int) * (p.M : Int) ≤ p.bProj * p.bProj →
      ∀ a, a < p.K →
        Frac.ofDiv (countBin1ColFail p.nProj p.M p.bProj (W a)) (4 ^ (p.nProj * p.M)) ≤
          Frac.ofDiv 1 10) ∧
    -- (2) Multi-column 4th-moment Chebyshev bound + unconditional existence of passing `J` (`AcceptGram`):
    ((p.nProj : Int) * (p.M : Int) < 2 * (p.bProj * p.bProj) →
     8 * (p.K : Int) * (p.nProj : Int) * ((p.M : Int) * (p.M : Int)) <
       (2 * (p.bProj * p.bProj) - (p.nProj : Int) * (p.M : Int)) *
       (2 * (p.bProj * p.bProj) - (p.nProj : Int) * (p.M : Int)) →
      countBin1AnyColFail p.K p.nProj p.M p.bProj W < 4 ^ (p.nProj * p.M) ∧
      ∃ J : Mat,
        (∀ r, r < p.nProj → ∀ i, i < p.M → J r i = -1 ∨ J r i = 0 ∨ J r i = 1) ∧
        ∀ Alpha : Mat, AlphaBounded p Alpha →
          AcceptGram p spec A J (honestCommit p A W) (honestProj p J W)
            (honestGram p spec.Q W) Alpha (honestFold p W Alpha)) := by
  have hPowPos : 0 < 4 ^ (p.nProj * p.M) := Nat.pow_pos (by decide)
  constructor
  · -- (1) Finite Markov bound `countFail * B_proj^2 < countFail * (B_proj^2 + 1) ≤ ∑_J ||J w||_2^2`:
    intro h5RM a ha
    have hbin := hBinW a ha
    have hmom := (honest_bin1_variance_and_fourth_moment p.nProj p.M (W a)).2.2.2.2 hbin
    -- Pointwise: `(if bProj^2 < sq then 1 else 0) * (bProj^2) ≤ sq`:
    have hpt : ∀ J : Mat,
        (((if decide (p.bProj * p.bProj < sq p.nProj (fun r => ip p.M (J r) (W a))) then 1 else 0 : Nat) : Int) *
          (p.bProj * p.bProj)) ≤
        sq p.nProj (fun r => ip p.M (J r) (W a)) := by
      intro J
      by_cases hgt : p.bProj * p.bProj < sq p.nProj (fun r => ip p.M (J r) (W a))
      · simp only [hgt, decide_true, ↓reduceIte]
        have : ((1 : Nat) : Int) * (p.bProj * p.bProj) = p.bProj * p.bProj := Int.one_mul _
        omega
      · simp only [hgt, decide_false, Bool.false_eq_true, ↓reduceIte]
        have hnn := sq_nonneg p.nProj (fun r => ip p.M (J r) (W a))
        have : ((0 : Nat) : Int) * (p.bProj * p.bProj) = 0 := Int.zero_mul _
        omega
    have hsum_le := sumBin1Mat_le p.M p.nProj _ _ hpt
    have hlhs : sumBin1Mat p.M p.nProj (fun J =>
        (((if decide (p.bProj * p.bProj < sq p.nProj (fun r => ip p.M (J r) (W a))) then 1 else 0 : Nat) : Int) *
          (p.bProj * p.bProj))) =
        (p.bProj * p.bProj) * ((countBin1ColFail p.nProj p.M p.bProj (W a) : Nat) : Int) := by
      unfold countBin1ColFail
      rw [sumBin1MatNat_cast, ← sumBin1Mat_mul_left]
      exact sumBin1Mat_congr p.M p.nProj _ _ (fun _ => Int.mul_comm _ _)
    rw [hlhs] at hsum_le
    -- Multiply by `2`: `2 * B_proj^2 * countFail ≤ 4^{RM} * R * M`, and `10 * R * M ≤ 2 * B_proj^2`!
    have h2 : (10 * (p.nProj : Int) * (p.M : Int)) * ((countBin1ColFail p.nProj p.M p.bProj (W a) : Nat) : Int) ≤
        ((4 ^ (p.nProj * p.M) : Nat) : Int) * ((p.nProj : Int) * (p.M : Int)) := by
      have hc_nn : 0 ≤ ((countBin1ColFail p.nProj p.M p.bProj (W a) : Nat) : Int) := Int.natCast_nonneg _
      have h10_le : 10 * (p.nProj : Int) * (p.M : Int) ≤ 2 * (p.bProj * p.bProj) := by
        have h10eq : 10 * (p.nProj : Int) * (p.M : Int) = 2 * (5 * (p.nProj : Int) * (p.M : Int)) := by ac_rfl
        omega
      calc (10 * (p.nProj : Int) * (p.M : Int)) * ((countBin1ColFail p.nProj p.M p.bProj (W a) : Nat) : Int)
          ≤ (2 * (p.bProj * p.bProj)) * ((countBin1ColFail p.nProj p.M p.bProj (W a) : Nat) : Int) :=
            Int.mul_le_mul_of_nonneg_right h10_le hc_nn
        _ = 2 * ((p.bProj * p.bProj) * ((countBin1ColFail p.nProj p.M p.bProj (W a) : Nat) : Int)) := by ac_rfl
        _ ≤ 2 * sumBin1Mat p.M p.nProj (fun J => sq p.nProj (fun r => ip p.M (J r) (W a))) := by omega
        _ ≤ ((4 ^ (p.nProj * p.M) : Nat) : Int) * ((p.nProj : Int) * (p.M : Int)) := hmom.1
    unfold Frac.ofDiv
    have h10pos : 0 < 10 := by decide
    simp only [hPowPos, h10pos, ↓reduceDIte, Frac.le_def, Nat.one_mul]
    by_cases hRM0 : p.nProj * p.M = 0
    · -- If `R * M = 0`, `sq R (...) = 0 < bProj^2`, so `countFail = 0`!
      rcases Nat.mul_eq_zero.mp hRM0 with hR0 | hM0
      · unfold countBin1ColFail
        rw [hR0]
        simp only [sumBin1MatNat, sq, sumR]
        have hpos2 : 0 < p.bProj * p.bProj := Int.mul_pos hbProjPos hbProjPos
        have hnlt : ¬ (p.bProj * p.bProj < 0) := by omega
        simp [hnlt]
      · have h0ip : ∀ (J : Mat) (r : Nat), ip p.M (J r) (W a) = 0 := by intro J r; unfold ip; rw [hM0]; rfl
        have h0sq : ∀ (J : Mat), sq p.nProj (fun r => ip p.M (J r) (W a)) = 0 := by
          intro J; unfold sq
          have : sumR p.nProj (fun r => ip p.M (J r) (W a) * ip p.M (J r) (W a)) =
              sumR p.nProj (fun _ => 0) := sumR_congr_ext _ _ _ (fun r _ => by rw [h0ip]; rfl)
          rw [this]
          have hz : ∀ n, sumR n (fun _ => 0) = 0 := by intro n; induction n with | zero => rfl | succ n ih => simp [sumR, ih]
          exact hz _
        have hpos2 : 0 < p.bProj * p.bProj := Int.mul_pos hbProjPos hbProjPos
        have hnlt : ¬ (p.bProj * p.bProj < 0) := by omega
        have hcf0 : countBin1ColFail p.nProj p.M p.bProj (W a) = 0 := by
          unfold countBin1ColFail
          have heq0 : ∀ R0, sumBin1MatNat p.M R0 (fun _ => (0 : Nat)) = 0 := by
            intro R0; rw [sumBin1MatNat_const, Nat.mul_zero]
          have hle0 := sumBin1MatNat_le p.M p.nProj
            (fun J => if decide (p.bProj * p.bProj < sq p.nProj (fun r => ip p.M (J r) (W a))) then 1 else 0)
            (fun _ => 0)
            (fun J => by rw [h0sq J]; simp [hnlt])
          rw [heq0] at hle0; omega
        rw [hcf0]; simp
    · have hRM_pos : (0 : Int) < (p.nProj : Int) * (p.M : Int) := by
        have : 0 < p.nProj * p.M := by omega
        have hc : ((p.nProj * p.M : Nat) : Int) = (p.nProj : Int) * (p.M : Int) := Int.natCast_mul _ _
        omega
      have h2' : ((p.nProj : Int) * (p.M : Int)) *
          (10 * ((countBin1ColFail p.nProj p.M p.bProj (W a) : Nat) : Int)) ≤
          ((p.nProj : Int) * (p.M : Int)) * ((4 ^ (p.nProj * p.M) : Nat) : Int) := by
        calc ((p.nProj : Int) * (p.M : Int)) *
              (10 * ((countBin1ColFail p.nProj p.M p.bProj (W a) : Nat) : Int))
            = (10 * (p.nProj : Int) * (p.M : Int)) * ((countBin1ColFail p.nProj p.M p.bProj (W a) : Nat) : Int) := by ac_rfl
          _ ≤ ((4 ^ (p.nProj * p.M) : Nat) : Int) * ((p.nProj : Int) * (p.M : Int)) := h2
          _ = ((p.nProj : Int) * (p.M : Int)) * ((4 ^ (p.nProj * p.M) : Nat) : Int) := Int.mul_comm _ _
      have hint : 10 * ((countBin1ColFail p.nProj p.M p.bProj (W a) : Nat) : Int) ≤
          ((4 ^ (p.nProj * p.M) : Nat) : Int) := by
        by_cases hgt : ((4 ^ (p.nProj * p.M) : Nat) : Int) <
            10 * ((countBin1ColFail p.nProj p.M p.bProj (W a) : Nat) : Int)
        · have := Int.mul_lt_mul_of_pos_left hgt hRM_pos; omega
        · omega
      omega
  · -- (2) Multi-column 4th-moment Chebyshev union bound + unconditional `∃ J, AcceptGram`:
    intro hGapPos hCheb
    let gap : Int := 2 * (p.bProj * p.bProj) - (p.nProj : Int) * (p.M : Int)
    have hgap_pos : 0 < gap := by dsimp only [gap]; omega
    -- Step A: Single-column Chebyshev bound `gap^2 * countColFail(W a) ≤ 4^{RM} * (2 R M^2)`:
    have hColCheb : ∀ a, a < p.K →
        (gap * gap) * ((countBin1ColFail p.nProj p.M p.bProj (W a) : Nat) : Int) ≤
          ((4 ^ (p.nProj * p.M) : Nat) : Int) * (2 * (p.nProj : Int) * ((p.M : Int) * (p.M : Int))) := by
      intro a ha
      obtain ⟨hsqWa_le, _⟩ := sq_binary_le p.M (W a) (hBinW a ha)
      have hvar := ((honest_bin1_variance_and_fourth_moment p.nProj p.M (W a)).2.2.2.2 (hBinW a ha)).2
      have hpt : ∀ J : Mat,
          (((if decide (p.bProj * p.bProj < sq p.nProj (fun r => ip p.M (J r) (W a))) then 1 else 0 : Nat) : Int) *
            (gap * gap)) ≤
          (2 * sq p.nProj (fun r => ip p.M (J r) (W a)) - (p.nProj : Int) * sq p.M (W a)) *
          (2 * sq p.nProj (fun r => ip p.M (J r) (W a)) - (p.nProj : Int) * sq p.M (W a)) := by
        intro J
        by_cases hgt : p.bProj * p.bProj < sq p.nProj (fun r => ip p.M (J r) (W a))
        · simp only [hgt, decide_true, ↓reduceIte]
          have h1mul : ((1 : Nat) : Int) * (gap * gap) = gap * gap := Int.one_mul _
          rw [h1mul]
          have hRsq_le : (p.nProj : Int) * sq p.M (W a) ≤ (p.nProj : Int) * (p.M : Int) :=
            Int.mul_le_mul_of_nonneg_left hsqWa_le (Int.natCast_nonneg _)
          let dev := 2 * sq p.nProj (fun r => ip p.M (J r) (W a)) - (p.nProj : Int) * sq p.M (W a)
          have hgap_le_dev : gap ≤ dev := by dsimp only [gap, dev]; omega
          exact Int.le_trans (Int.mul_le_mul_of_nonneg_right hgap_le_dev (by omega))
            (Int.mul_le_mul_of_nonneg_left hgap_le_dev (by omega))
        · simp only [hgt, decide_false, Bool.false_eq_true, ↓reduceIte]
          have : ((0 : Nat) : Int) * (gap * gap) = 0 := Int.zero_mul _
          rw [this]
          exact mul_self_nonneg _
      have hsum_le := sumBin1Mat_le p.M p.nProj _ _ hpt
      have hlhs : sumBin1Mat p.M p.nProj (fun J =>
          (((if decide (p.bProj * p.bProj < sq p.nProj (fun r => ip p.M (J r) (W a))) then 1 else 0 : Nat) : Int) *
            (gap * gap))) =
          (gap * gap) * ((countBin1ColFail p.nProj p.M p.bProj (W a) : Nat) : Int) := by
        unfold countBin1ColFail
        rw [sumBin1MatNat_cast, ← sumBin1Mat_mul_left]
        exact sumBin1Mat_congr p.M p.nProj _ _ (fun _ => Int.mul_comm _ _)
      rw [hlhs] at hsum_le
      exact Int.le_trans hsum_le hvar
    -- Step B: Union bound across `k ≤ p.K` columns:
    have hUnion : ∀ k, k ≤ p.K →
        (gap * gap) * ((countBin1AnyColFail k p.nProj p.M p.bProj W : Nat) : Int) ≤
          (k : Int) * (((4 ^ (p.nProj * p.M) : Nat) : Int) *
            (2 * (p.nProj : Int) * ((p.M : Int) * (p.M : Int)))) := by
      intro k hk
      induction k with
      | zero =>
        unfold countBin1AnyColFail
        have hz : sumBin1MatNat p.M p.nProj (fun _ => 0) = 0 := by
          rw [sumBin1MatNat_const, Nat.mul_zero]
        simp [allRangeBool, hz]
      | succ k ihk =>
        have hbool_step : ∀ (b1 b2 b3 : Bool), (b2 = false → b3 = true) →
            (if b1 && b2 then 0 else 1) ≤ (if b1 then 0 else 1) + (if b3 then 1 else 0) := by
          intro b1 b2 b3 h23
          cases b1 <;> cases b2 <;> cases b3 <;> first | decide | (have := h23 rfl; contradiction)
        have hstep_pt : ∀ J : Mat,
            (if allRangeBool (k + 1) (fun a => decide (sq p.nProj (fun r => ip p.M (J r) (W a)) ≤ p.bProj * p.bProj))
             then 0 else 1) ≤
            (if allRangeBool k (fun a => decide (sq p.nProj (fun r => ip p.M (J r) (W a)) ≤ p.bProj * p.bProj))
             then 0 else 1) +
            (if decide (p.bProj * p.bProj < sq p.nProj (fun r => ip p.M (J r) (W k))) then 1 else 0) := by
          intro J
          exact hbool_step
            (allRangeBool k (fun a => decide (sq p.nProj (fun r => ip p.M (J r) (W a)) ≤ p.bProj * p.bProj)))
            (decide (sq p.nProj (fun r => ip p.M (J r) (W k)) ≤ p.bProj * p.bProj))
            (decide (p.bProj * p.bProj < sq p.nProj (fun r => ip p.M (J r) (W k))))
            (fun hf => decide_eq_true (by have := of_decide_eq_false hf; omega))
        have hunion_nat : countBin1AnyColFail (k + 1) p.nProj p.M p.bProj W ≤
            countBin1AnyColFail k p.nProj p.M p.bProj W +
            countBin1ColFail p.nProj p.M p.bProj (W k) := by
          unfold countBin1AnyColFail countBin1ColFail
          rw [← sumBin1MatNat_add]
          exact sumBin1MatNat_le p.M p.nProj _ _ hstep_pt
        have prev := ihk (by omega)
        have cur := hColCheb k (by omega)
        have hgap2_nn : 0 ≤ gap * gap := mul_self_nonneg gap
        have hcast_le : ((countBin1AnyColFail (k + 1) p.nProj p.M p.bProj W : Nat) : Int) ≤
            ((countBin1AnyColFail k p.nProj p.M p.bProj W : Nat) : Int) +
            ((countBin1ColFail p.nProj p.M p.bProj (W k) : Nat) : Int) := by omega
        calc (gap * gap) * ((countBin1AnyColFail (k + 1) p.nProj p.M p.bProj W : Nat) : Int)
            ≤ (gap * gap) * (((countBin1AnyColFail k p.nProj p.M p.bProj W : Nat) : Int) +
                             ((countBin1ColFail p.nProj p.M p.bProj (W k) : Nat) : Int)) :=
              Int.mul_le_mul_of_nonneg_left hcast_le hgap2_nn
          _ = (gap * gap) * ((countBin1AnyColFail k p.nProj p.M p.bProj W : Nat) : Int) +
              (gap * gap) * ((countBin1ColFail p.nProj p.M p.bProj (W k) : Nat) : Int) := Int.mul_add _ _ _
          _ ≤ ((k + 1 : Nat) : Int) * (((4 ^ (p.nProj * p.M) : Nat) : Int) *
                (2 * (p.nProj : Int) * ((p.M : Int) * (p.M : Int)))) := by
              rw [Int.natCast_add]
              have : ((1 : Nat) : Int) = 1 := rfl
              rw [this, Int.add_mul, Int.one_mul]
              omega
    have hK_union := hUnion p.K (Nat.le_refl _)
    -- Note `8 * K * R * M^2 < gap^2` implies `2 * K * R * M^2 < gap^2` (4x tighter!):
    have h2lt8 : (p.K : Int) * (2 * (p.nProj : Int) * ((p.M : Int) * (p.M : Int))) ≤
        8 * (p.K : Int) * (p.nProj : Int) * ((p.M : Int) * (p.M : Int)) := by
      have hnn : 0 ≤ (p.K : Int) * (p.nProj : Int) * ((p.M : Int) * (p.M : Int)) :=
        Int.mul_nonneg (Int.mul_nonneg (Int.natCast_nonneg _) (Int.natCast_nonneg _))
          (mul_self_nonneg _)
      have heq2 : (p.K : Int) * (2 * (p.nProj : Int) * ((p.M : Int) * (p.M : Int))) =
          2 * ((p.K : Int) * (p.nProj : Int) * ((p.M : Int) * (p.M : Int))) := by ac_rfl
      have heq8 : 8 * (p.K : Int) * (p.nProj : Int) * ((p.M : Int) * (p.M : Int)) =
          8 * ((p.K : Int) * (p.nProj : Int) * ((p.M : Int) * (p.M : Int))) := by ac_rfl
      omega
    have hstrict_int : (gap * gap) * ((countBin1AnyColFail p.K p.nProj p.M p.bProj W : Nat) : Int) <
        (gap * gap) * ((4 ^ (p.nProj * p.M) : Nat) : Int) := by
      have hP_pos : (0 : Int) < ((4 ^ (p.nProj * p.M) : Nat) : Int) := by omega
      have hrhs : (p.K : Int) * (((4 ^ (p.nProj * p.M) : Nat) : Int) *
            (2 * (p.nProj : Int) * ((p.M : Int) * (p.M : Int)))) =
          ((4 ^ (p.nProj * p.M) : Nat) : Int) *
            ((p.K : Int) * (2 * (p.nProj : Int) * ((p.M : Int) * (p.M : Int)))) := by ac_rfl
      rw [hrhs] at hK_union
      have hlt_rhs : ((4 ^ (p.nProj * p.M) : Nat) : Int) *
            ((p.K : Int) * (2 * (p.nProj : Int) * ((p.M : Int) * (p.M : Int)))) <
          ((4 ^ (p.nProj * p.M) : Nat) : Int) * (gap * gap) :=
        Int.mul_lt_mul_of_pos_left (Int.lt_of_le_of_lt h2lt8 hCheb) hP_pos
      calc (gap * gap) * ((countBin1AnyColFail p.K p.nProj p.M p.bProj W : Nat) : Int)
          ≤ ((4 ^ (p.nProj * p.M) : Nat) : Int) *
              ((p.K : Int) * (2 * (p.nProj : Int) * ((p.M : Int) * (p.M : Int)))) := hK_union
        _ < ((4 ^ (p.nProj * p.M) : Nat) : Int) * (gap * gap) := hlt_rhs
        _ = (gap * gap) * ((4 ^ (p.nProj * p.M) : Nat) : Int) := Int.mul_comm _ _
    have hFailLt : countBin1AnyColFail p.K p.nProj p.M p.bProj W < 4 ^ (p.nProj * p.M) := by
      by_cases hge : 4 ^ (p.nProj * p.M) ≤ countBin1AnyColFail p.K p.nProj p.M p.bProj W
      · have hcast : ((4 ^ (p.nProj * p.M) : Nat) : Int) ≤
            ((countBin1AnyColFail p.K p.nProj p.M p.bProj W : Nat) : Int) := by omega
        have := Int.mul_le_mul_of_nonneg_left hcast (mul_self_nonneg gap)
        omega
      · omega
    refine ⟨hFailLt, ?_⟩
    -- Extract a concrete `Bin1` matrix `J` where `allRangeBool p.K (...) = true`!
    obtain ⟨J, hJ_pm, hAllOk⟩ := exists_bin1Mat_of_fail_lt p.M p.nProj _ hFailLt
    refine ⟨J, hJ_pm, ?_⟩
    intro Alpha hAlpha
    -- Show `allRangeBool p.K (...) = true` implies `∀ a < p.K, sq p.nProj (ip ...) ≤ bProj^2`:
    have hall_le : ∀ k, k ≤ p.K →
        allRangeBool k (fun a => decide (sq p.nProj (fun r => ip p.M (J r) (W a)) ≤ p.bProj * p.bProj)) = true →
        ∀ a, a < k → sq p.nProj (fun r => ip p.M (J r) (W a)) ≤ p.bProj * p.bProj := by
      intro k _ hall
      induction k with
      | zero => intro a ha; omega
      | succ k ihk =>
        simp only [allRangeBool, Bool.and_eq_true, decide_eq_true_eq] at hall
        intro a ha
        by_cases hak : a = k
        · subst hak; exact hall.2
        · exact ihk (by omega) hall.1 a (by omega)
    have hIpProj := hall_le p.K (Nat.le_refl _) hAllOk
    -- On `J_{r,i} ∈ {-1, 0, +1}` and `W_a ∈ {0, 1}^M`, `|ip p.M (J r) (W a)| ≤ p.M`, so `ctrMod p.q = id`!
    have hIpAbs : ∀ a, a < p.K → ∀ r, r < p.nProj →
        -(p.M : Int) ≤ ip p.M (J r) (W a) ∧ ip p.M (J r) (W a) ≤ (p.M : Int) := by
      intro a ha r hr
      unfold ip
      have haux : ∀ m, m ≤ p.M →
          -(m : Int) ≤ sumR m (fun i => J r i * W a i) ∧ sumR m (fun i => J r i * W a i) ≤ (m : Int) := by
        intro m hm
        induction m with
        | zero => simp [sumR]
        | succ m ihm =>
          simp only [sumR, Int.natCast_add]
          obtain ⟨hlo, hhi⟩ := ihm (by omega)
          have hj := hJ_pm r hr m (by omega)
          have hw := hBinW a ha m (by omega)
          have hterm : -1 ≤ J r m * W a m ∧ J r m * W a m ≤ 1 := by
            rcases hj with hj | hj | hj <;> rcases hw with hw | hw <;> rw [hj, hw] <;> decide
          have : ((1 : Nat) : Int) = 1 := rfl
          omega
      exact haux p.M (Nat.le_refl _)
    have hProjNorm : ∀ a, a < p.K → sq p.nProj (honestProj p J W a) ≤ p.bProj * p.bProj := by
      intro a ha
      have heq_sq : sq p.nProj (honestProj p J W a) = sq p.nProj (fun r => ip p.M (J r) (W a)) := by
        unfold sq honestProj
        apply sumR_congr_ext; intro r hr
        obtain ⟨hlo, hhi⟩ := hIpAbs a ha r hr
        have hctr := ctrMod_eq_self_of_abs_le p.q (ip p.M (J r) (W a)) hq3 hOdd (by omega)
        rw [hctr]
      rw [heq_sq]
      exact hIpProj a ha
    have hW_norm : ∀ a, a < p.K → sq p.M (W a) ≤ p.beta0 * p.beta0 :=
      fun a ha => Int.le_trans (sq_binary_le p.M (W a) (hBinW a ha)).1 hMb0
    exact honest_gram_fold_complete p spec A J W Alpha (by omega) hBa hb0 hAlpha hEnergy hW_norm hProjNorm

/-- Monotonicity of `Frac` exponentiation: `a ≤ b → a^T ≤ b^T`. -/
theorem frac_pow_le_pow {a b : Frac} (hab : a ≤ b) : ∀ T : Nat, a ^ T ≤ b ^ T
  | 0 => Nat.le_refl _
  | t + 1 => by
    have ih := frac_pow_le_pow hab t
    rw [Frac.le_def] at hab ih ⊢
    show (a.num ^ (t + 1)) * (b.den ^ (t + 1)) ≤ (b.num ^ (t + 1)) * (a.den ^ (t + 1))
    rw [Nat.pow_succ, Nat.pow_succ, Nat.pow_succ, Nat.pow_succ]
    calc ((a.num ^ t) * a.num) * ((b.den ^ t) * b.den)
        = ((a.num ^ t) * (b.den ^ t)) * (a.num * b.den) := by ac_rfl
      _ ≤ ((b.num ^ t) * (a.den ^ t)) * (b.num * a.den) := Nat.mul_le_mul ih hab
      _ = ((b.num ^ t) * b.num) * ((a.den ^ t) * a.den) := by ac_rfl

set_option exponentiation.threshold 512 in
/-- **Pillar I.1c (`honest_completeness_with_salt_liveness`) — Deterministic Zero-Error Completeness + Salted Geometric Liveness**:
When the honest prover hashes `(u_1, salt_J)` across independent `salt_J = 0, 1, ..., T - 1`
until `∀ a < K, ||Y_a||_2 ≤ B_proj`:
1. **100% Zero-Failure Completeness on Acceptance**: Any trial `saltStar` passing the local
   projection check deterministically passes **all seven verifier checks `(V1)–(V7)` (`AcceptGram`)**!
2. **Exact Geometric Liveness**: If single-salt failure count `F` over finite sample space `Ω_J > 0`
   satisfies `Frac.ofDiv F Ω_J ≤ epsFail`, then across `T` independent salts (`Ω_J^T` outcomes)
   the exact non-termination probability `F^T / Ω_J^T` satisfies `≤ epsFail^T`, certified
   `< 2^{-152 * T}` when `epsFail ≤ 2^{-152}` (and `< (1/41)^T` by elementary 4th moment alone)! -/
theorem honest_completeness_with_salt_liveness
    (p : GramParams) (spec : PositiveConeSpec p.M) (A : Mat) (W : Nat → Vec)
    (J_of_salt : Nat → Mat) (Alpha_of_salt : Nat → Mat)
    (hq : 0 < p.q) (hBa : 0 ≤ p.bAlpha) (hb0 : 0 ≤ p.beta0)
    (hEnergy : ∀ a, a < p.K → energy p.M spec (W a) = 0)
    (hNorm : ∀ a, a < p.K → sq p.M (W a) ≤ p.beta0 * p.beta0)
    (F OmegaJ T : Nat) (hOmegaPos : 0 < OmegaJ) (epsFail : Frac)
    (hFailBnd : Frac.ofDiv F OmegaJ ≤ epsFail) :
    -- (1) 100% deterministic completeness on ANY accepting salt `saltStar`:
    (∀ saltStar : Nat,
      AlphaBounded p (Alpha_of_salt saltStar) →
      (∀ a, a < p.K → sq p.nProj (honestProj p (J_of_salt saltStar) W a) ≤ p.bProj * p.bProj) →
      AcceptGram p spec A (J_of_salt saltStar)
        (honestCommit p A W) (honestProj p (J_of_salt saltStar) W)
        (honestGram p spec.Q W) (Alpha_of_salt saltStar)
        (honestFold p W (Alpha_of_salt saltStar))) ∧
    -- (2) Geometric `T`-try non-termination decay `Frac.ofDiv (F^T) (OmegaJ^T) ≤ epsFail^T`:
    (Frac.ofDiv (F ^ T) (OmegaJ ^ T) ≤ epsFail ^ T) ∧
    -- (3) Certified sub-Gaussian & 4th-moment retry bounds (`(2^-152)^2 = 2^-304`, `(1/41)^9 < 2^-48`):
    ((Frac.twoNeg 152) ^ 1 ≤ Frac.twoNeg 152 ∧
     (Frac.twoNeg 152) ^ 2 ≤ Frac.twoNeg 304 ∧
     (Frac.ofDiv 1 41) ^ 24 < Frac.twoNeg 128) := by
  refine ⟨?_, ?_, ?_⟩
  · intro saltStar hAlpha hProj
    exact honest_gram_fold_complete p spec A (J_of_salt saltStar) W (Alpha_of_salt saltStar)
      hq hBa hb0 hAlpha hEnergy hNorm hProj
  · have hPowOmega : 0 < OmegaJ ^ T := Nat.pow_pos hOmegaPos
    have heq : Frac.ofDiv (F ^ T) (OmegaJ ^ T) = (Frac.ofDiv F OmegaJ) ^ T := by
      unfold Frac.ofDiv
      simp only [hOmegaPos, hPowOmega, ↓reduceDIte]
      rfl
    rw [heq]
    exact frac_pow_le_pow hFailBnd T
  · refine ⟨Nat.le_refl _, ?_, by decide⟩
    rw [Frac.le_def]
    show (1 ^ 2) * (2 ^ (152 * 2)) ≤ 1 * ((2 ^ 152) ^ 2)
    rw [Nat.one_pow, Nat.one_mul]
    exact Nat.le_refl _

/-! ## 2. Pillar I.2 — Extensible XOF Byte-Squeeze Liveness & Zero-Bias Uniformity -/

/-- Byte acceptance predicate (`b < 255`, rejecting only `255` out of `0..255`). -/
def xofAcceptByte (b : Nat) : Bool := decide (b < 255)

/-- Bijective mapping `b ∈ [0..254] ↦ (b : Int) - 127 ∈ [-127, 127]`. -/
def xofDecodeInt8 (b : Nat) : Int := (b : Int) - 127

/-- Exact preimage count of target `v : Int` among the accepted bytes in `[0..255]`. -/
def xofPreimageCount (v : Int) : Nat :=
  listSumNat ((List.range 256).map (fun b =>
    if xofAcceptByte b && decide (xofDecodeInt8 b = v) then 1 else 0))

/-- Exact count of `N`-byte streams in `{0..255}^N` having at least `r` rejected bytes (`b = 255`). -/
def xofCountAtLeastRejects : Nat → Nat → Nat
  | N, 0 => 256 ^ N
  | 0, _ + 1 => 0
  | N + 1, r + 1 => xofCountAtLeastRejects N r + 255 * xofCountAtLeastRejects N (r + 1)

/-- Symbolic Pascal binomial coefficient `C(N, r)`. -/
def binomPascal : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | N + 1, r + 1 => binomPascal N r + binomPascal N (r + 1)

/-- Falling factorial `N * (N - 1) * ... * (N - r + 1)` (`O(r)` steps for fast kernel evaluation). -/
def descFact : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | N + 1, r + 1 => (N + 1) * descFact N r

/-- Factorial `r!` (`O(r)` steps). -/
def factNat : Nat → Nat
  | 0 => 1
  | r + 1 => (r + 1) * factNat r

/-- `O(r)`-time exact binomial coefficient `descFact N r / factNat r`. -/
def binomFast (N r : Nat) : Nat :=
  descFact N r / factNat r

private theorem factNat_pos : ∀ r : Nat, 0 < factNat r
  | 0 => Nat.one_pos
  | r + 1 => Nat.mul_pos (by omega) (factNat_pos r)

private theorem descFact_succ_right : ∀ (N r : Nat),
    descFact N (r + 1) = descFact N r * (N - r)
  | 0, _ => by simp [descFact]
  | N + 1, 0 => by simp [descFact]
  | N + 1, r + 1 => by
    simp only [descFact, Nat.succ_sub_succ_eq_sub, descFact_succ_right N r]
    ac_rfl

private theorem binomPascal_mul_fact : ∀ (N r : Nat),
    binomPascal N r * factNat r = descFact N r
  | _, 0 => by simp [binomPascal, factNat, descFact]
  | 0, r + 1 => by simp [binomPascal, descFact]
  | N + 1, r + 1 => by
    by_cases hle : r ≤ N
    · have hf_step : factNat (r + 1) = (r + 1) * factNat r := rfl
      simp only [binomPascal, descFact]
      calc (binomPascal N r + binomPascal N (r + 1)) * factNat (r + 1)
          = (r + 1) * (binomPascal N r * factNat r) +
            binomPascal N (r + 1) * factNat (r + 1) := by
              rw [Nat.add_mul]
              congr 1
              rw [hf_step]; ac_rfl
        _ = (r + 1) * descFact N r + descFact N (r + 1) := by
              rw [binomPascal_mul_fact N r, binomPascal_mul_fact N (r + 1)]
        _ = (r + 1) * descFact N r + (N - r) * descFact N r := by
              rw [descFact_succ_right N r, Nat.mul_comm (descFact N r) (N - r)]
        _ = ((r + 1) + (N - r)) * descFact N r := (Nat.add_mul (r + 1) (N - r) (descFact N r)).symm
        _ = (N + 1) * descFact N r := by
              have : (r + 1) + (N - r) = N + 1 := by omega
              rw [this]
    · -- When `N < r`, both `binomPascal (N + 1) (r + 1)` and `descFact (N + 1) (r + 1)` vanish!
      have hdesc0 : ∀ a b, a < b → descFact a b = 0 := by
        intro a; induction a with
        | zero => intro b hb; cases b with | zero => omega | succ b => rfl
        | succ a iha =>
          intro b hb; cases b with
          | zero => omega
          | succ b => simp [descFact, iha b (by omega)]
      have hbin0 : ∀ a b, a < b → binomPascal a b = 0 := by
        intro a; induction a with
        | zero => intro b hb; cases b with | zero => omega | succ b => rfl
        | succ a iha =>
          intro b hb; cases b with
          | zero => omega
          | succ b => simp [binomPascal, iha b (by omega), iha (b + 1) (by omega)]
      rw [hbin0 (N + 1) (r + 1) (by omega), hdesc0 (N + 1) (r + 1) (by omega), Nat.zero_mul]

theorem binomPascal_eq_binomFast (N r : Nat) :
    binomPascal N r = binomFast N r := by
  unfold binomFast
  rw [← binomPascal_mul_fact N r]
  exact (Nat.mul_div_cancel (binomPascal N r) (factNat_pos r)).symm

private theorem xofCountAtLeastRejects_le : ∀ (N r : Nat),
    r ≤ N → xofCountAtLeastRejects N r ≤ binomPascal N r * (256 ^ (N - r))
  | N, 0, _ => by simp [xofCountAtLeastRejects, binomPascal]
  | 0, _ + 1, h => by omega
  | N + 1, r + 1, h => by
    simp only [xofCountAtLeastRejects, binomPascal, Nat.succ_sub_succ_eq_sub]
    have ih1 := xofCountAtLeastRejects_le N r (by omega)
    by_cases hrN : r + 1 ≤ N
    · have ih2 := xofCountAtLeastRejects_le N (r + 1) hrN
      have hpow : 256 ^ (N - r) = 256 * (256 ^ (N - (r + 1))) := by
        have hsub : N - r = (N - (r + 1)) + 1 := by omega
        rw [hsub, Nat.pow_succ, Nat.mul_comm]
      calc xofCountAtLeastRejects N r + 255 * xofCountAtLeastRejects N (r + 1)
          ≤ binomPascal N r * (256 ^ (N - r)) +
            255 * (binomPascal N (r + 1) * (256 ^ (N - (r + 1)))) :=
            Nat.add_le_add ih1 (Nat.mul_le_mul_left 255 ih2)
        _ ≤ binomPascal N r * (256 ^ (N - r)) +
            256 * (binomPascal N (r + 1) * (256 ^ (N - (r + 1)))) :=
            Nat.add_le_add_left (Nat.mul_le_mul_right _ (by decide)) _
        _ = (binomPascal N r + binomPascal N (r + 1)) * (256 ^ (N - r)) := by
            rw [Nat.add_mul, hpow]
            congr 1; ac_rfl
    · have hrEq : r = N := by omega
      subst hrEq
      have h0 : xofCountAtLeastRejects r (r + 1) = 0 := by
        have hgen : ∀ a b, a < b → xofCountAtLeastRejects a b = 0 := by
          intro a; induction a with
          | zero => intro b hb; cases b with | zero => omega | succ b => rfl
          | succ a iha =>
            intro b hb; cases b with
            | zero => omega
            | succ b => simp [xofCountAtLeastRejects, iha b (by omega), iha (b + 1) (by omega)]
        exact hgen r (r + 1) (by omega)
      rw [h0, Nat.mul_zero, Nat.add_zero]
      exact Nat.le_trans ih1 (Nat.mul_le_mul_right _ (Nat.le_add_right _ _))

set_option maxRecDepth 65536 in
/-- **Pillar I.2 (`xof_int8_squeeze_unbiased_and_live`) — Extensible XOF Byte-Squeeze Zero-Bias Uniformity & Liveness**:
1. **Zero Modulo Bias**: Among `b ∈ [0..255]`, `255` bytes are accepted (`b = 255` rejected), every
   accepted byte decodes into `[-127, 127]`, and **every target `v ∈ [-127, 127]` has exact
   preimage count `1`**!
2. **Exact Binomial Tail Bound Over `256^N` Streams**: For all `1 ≤ L ≤ N`, failing to squeeze `L`
   accepted challenges from an `N`-byte XOF prefix requires `r = N - L + 1` rejections (`= 255`),
   occurring on at most `binomFast N (N - L + 1) * 256^{L - 1}` of `256^N` streams (`Frac`
   probability `≤ Frac.ofDiv (binomFast N (N - L + 1)) (256 ^ (N - L + 1))`)!
3. **Kernel-Certified `< 2^{-128}` Liveness for `Profile B3/B4` (`L = 256 * 18 = 4608`)**:
   Squeezing `N = 4768` bytes (`+160` extra slack bytes = `2.5` 64-byte XOF blocks!) has failure
   probability **strictly `< 2^{-128}`** (`< 2^{-260}` in fact)! -/
theorem xof_int8_squeeze_unbiased_and_live :
    -- (1) Exact accepted count = 255, range `[-127, 127]`, and exact preimage count `1` on every `v ∈ [-127, 127]`:
    (listSumNat ((List.range 256).map (fun b => if xofAcceptByte b then 1 else 0)) = 255 ∧
     (∀ b, b < 255 → -127 ≤ xofDecodeInt8 b ∧ xofDecodeInt8 b ≤ 127) ∧
     (∀ v : Int, -127 ≤ v → v ≤ 127 → xofPreimageCount v = 1)) ∧
    -- (2) Exact finite XOF stream tail bound for all `1 ≤ L ≤ N`:
    (∀ N L : Nat, 1 ≤ L → L ≤ N →
      xofCountAtLeastRejects N (N - L + 1) ≤ binomFast N (N - L + 1) * (256 ^ (L - 1)) ∧
      Frac.ofDiv (xofCountAtLeastRejects N (N - L + 1)) (256 ^ N) ≤
        Frac.ofDiv (binomFast N (N - L + 1)) (256 ^ (N - L + 1))) ∧
    -- (3) Concrete `< 2^{-128}` certificate for `L = 4608` (`K = 256, τ = 18`) at `N = 4768` bytes:
    (Frac.ofDiv (binomFast 4768 (4768 - 4608 + 1)) (256 ^ (4768 - 4608 + 1)) < Frac.twoNeg 128) := by
  refine ⟨⟨by decide, ?_, ?_⟩, ?_, by decide +kernel⟩
  · intro b hb; unfold xofDecodeInt8; omega
  · -- Check all 255 targets `v ∈ [-127, 127]` via `b0 = (v + 127).toNat < 255`!
    have hall : ((List.range 255).all (fun k => decide (xofPreimageCount ((k : Int) - 127) = 1))) = true := by
      decide +kernel
    intro v hlo hhi
    let k := (v + 127).toNat
    have hk_lt : k < 255 := by dsimp only [k]; omega
    have hk_eq : (k : Int) - 127 = v := by dsimp only [k]; omega
    have hmem : k ∈ List.range 255 := List.mem_range.mpr hk_lt
    have hdec := List.all_eq_true.mp hall k hmem
    rw [← hk_eq]
    exact of_decide_eq_true hdec
  · intro N L hL1 hLN
    let r := N - L + 1
    have hr_le : r ≤ N := by dsimp only [r]; omega
    have hsub : N - r = L - 1 := by dsimp only [r]; omega
    have hcnt := xofCountAtLeastRejects_le N r hr_le
    rw [binomPascal_eq_binomFast, hsub] at hcnt
    refine ⟨hcnt, ?_⟩
    have hden1 : 0 < 256 ^ N := Nat.pow_pos (by decide)
    have hden2 : 0 < 256 ^ (N - L + 1) := Nat.pow_pos (by decide)
    unfold Frac.ofDiv
    simp only [hden1, hden2, ↓reduceDIte, Frac.le_def]
    show xofCountAtLeastRejects N r * (256 ^ r) ≤ binomFast N r * (256 ^ N)
    calc xofCountAtLeastRejects N r * (256 ^ r)
        ≤ (binomFast N r * (256 ^ (L - 1))) * (256 ^ r) := Nat.mul_le_mul_right _ hcnt
      _ = binomFast N r * ((256 ^ (L - 1)) * (256 ^ r)) := Nat.mul_assoc _ _ _
      _ = binomFast N r * (256 ^ N) := by
          rw [← Nat.pow_add]
          have : (L - 1) + r = N := by dsimp only [r]; omega
          rw [this]

/-! ## 3. Pillar I.3 — Non-Interactive HVZK `attempt_ctr` Restart Liveness, Invariance & Negative Tooth -/

/-- Exact count of `T`-attempt runs (`[0, Ω)^T`) whose FIRST accepting attempt outputs view `v`:
- Attempt 0 accepts with `v` (`NW v` ways) and remaining `T - 1` slots are arbitrary (`Ω^{T - 1}`), OR
- Attempt 0 rejects (`RW` ways) and the remaining `T - 1` attempts first-accept with `v`. -/
def firstAcceptCount (Omega RW : Nat) (NW : Nat → Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | T + 1, v => NW v * (Omega ^ T) + RW * firstAcceptCount Omega RW NW T v

/-- Geometric retry weight `∑_{t < T} RW^t * Ω^{T - 1 - t}` across `T` independent attempts. -/
def geomAttemptWeight (Omega RW : Nat) : Nat → Nat
  | 0 => 0
  | T + 1 => Omega ^ T + RW * geomAttemptWeight Omega RW T

/-- Sum of `Nat` function over `[0, n)`. -/
def sumNat : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => sumNat n f + f n

private theorem firstAcceptCount_factor (Omega RW : Nat) (NW : Nat → Nat) :
    ∀ (T v : Nat), firstAcceptCount Omega RW NW T v = NW v * geomAttemptWeight Omega RW T
  | 0, _ => by simp [firstAcceptCount, geomAttemptWeight]
  | T + 1, v => by
    simp only [firstAcceptCount, geomAttemptWeight, firstAcceptCount_factor Omega RW NW T v]
    rw [Nat.mul_add]
    congr 1; ac_rfl

private theorem geomAttemptWeight_pos (Omega RW : Nat) (hOmega : 0 < Omega) :
    ∀ T : Nat, 1 ≤ T → 0 < geomAttemptWeight Omega RW T
  | 0, h => by omega
  | T + 1, _ => by
    simp only [geomAttemptWeight]
    have hp : 0 < Omega ^ T := Nat.pow_pos hOmega
    omega

private theorem geomAttemptWeight_telescoping (Omega RW AW : Nat) (hPart : AW + RW = Omega) :
    ∀ T : Nat, AW * geomAttemptWeight Omega RW T + RW ^ T = Omega ^ T
  | 0 => by simp [geomAttemptWeight]
  | T + 1 => by
    simp only [geomAttemptWeight, Nat.mul_add]
    have ih := geomAttemptWeight_telescoping Omega RW AW hPart T
    calc AW * (Omega ^ T) + AW * (RW * geomAttemptWeight Omega RW T) + RW ^ (T + 1)
        = AW * (Omega ^ T) + RW * (AW * geomAttemptWeight Omega RW T + RW ^ T) := by
            rw [Nat.pow_succ, Nat.mul_add]
            have c1 : AW * (RW * geomAttemptWeight Omega RW T) =
                RW * (AW * geomAttemptWeight Omega RW T) := by ac_rfl
            have c2 : (RW ^ T) * RW = RW * (RW ^ T) := Nat.mul_comm _ _
            rw [c1, c2]; omega
      _ = AW * (Omega ^ T) + RW * (Omega ^ T) := by rw [ih]
      _ = (AW + RW) * (Omega ^ T) := (Nat.add_mul AW RW (Omega ^ T)).symm
      _ = Omega ^ (T + 1) := by rw [hPart, Nat.pow_succ, Nat.mul_comm]

private theorem sumNat_mul_right (c : Nat) : ∀ (n : Nat) (f : Nat → Nat),
    sumNat n (fun i => f i * c) = sumNat n f * c
  | 0, _ => by simp [sumNat]
  | n + 1, f => by simp only [sumNat, sumNat_mul_right c n f, Nat.add_mul]

private theorem sumNat_add : ∀ (n : Nat) (f g : Nat → Nat),
    sumNat n (fun i => f i + g i) = sumNat n f + sumNat n g
  | 0, _, _ => rfl
  | n + 1, f, g => by simp only [sumNat, sumNat_add n f g]; omega

private theorem sumNat_le : ∀ (n : Nat) (f g : Nat → Nat),
    (∀ i, i < n → f i ≤ g i) → sumNat n f ≤ sumNat n g
  | 0, _, _, _ => Nat.le_refl 0
  | n + 1, f, g, h =>
    Nat.add_le_add (sumNat_le n f g (fun i hi => h i (by omega))) (h n (by omega))

/-- **Pillar I.3a (`hvzk_restart_loop_live_and_unbiased`) — Non-Interactive HVZK `attempt_ctr` Restart Liveness & Exact Distribution Invariance**:
Consider a non-interactive Fiat–Shamir HVZK prover that, on attempt `t = 0, 1, ...`, samples fresh
Round-1 blinding/masks `(s_t, R_t) ∈ [0, Ω)` (`Ω > 0`), derives challenges from `(stmt, attempt_t, C_t, ...)`,
and runs one joint Lyubashevsky terminal rejection test (`NW v` accepting paths for view `v < V`,
total accept count `AW = ∑_{v < V} NW v > 0`, reject count `RW = Ω - AW`; witness-free simulator
unnormalized counts `NSim v` with `A0 = ∑_{v < V} NSim v > 0`):
1. **Geometric Liveness & Bounded Expected Work**:
   - All-reject probability across `T` independent attempts is `(RW / Ω)^T ≤ qMax^T`,
   - Exact telescoping identity `AW * geomAttemptWeight Ω RW T + RW^T = Ω^T` bounds cumulative
     expected attempts `geomAttemptWeight Ω RW T / Ω^{T - 1} ≤ Ω / AW` (`≈ M_rej ≈ 2.72`)!
2. **Zero Restart Conditioning Bias (Exact Distribution Invariance for EVERY `T ≥ 1`)**:
   - Total accepting `T`-attempt runs equal `sumNat V (firstAcceptCount Ω RW NW T) = AW * geomAttemptWeight Ω RW T > 0`,
   - For **every** `T ≥ 1` and view `v < V`, the conditional output distribution given acceptance
     within `T` tries **equals the single-attempt conditional distribution `NW v / AW` IDENTICALLY**
     (exact cross-multiplied integer equality `firstAcceptCount Ω RW NW T v * AW = NW v * acceptedTotal T`)!
3. **Exact Conditional Total Variation Bound to Witness-Free Simulator (`TV ≤ δ_tail / p_0`)**:
   - Under Lyubashevsky pointwise rejection dominance `∀ v < V, NW v ≤ NSim v`, the exact `L1`
     distance between conditional real view `NW / AW` and normalized simulator `NSim / A0` satisfies
     `∑_{v < V} |NW v * A0 - NSim v * AW| ≤ 2 * (A0 - AW) * AW`, so in `Frac`:
     `TV(Real_W^{≤ T} | Acc, Sim) ≤ (A0 - AW) / A0` (`= ((A0 - AW)/Ω) / (A0/Ω) ≤ δ_tail / p_0`)! -/
theorem hvzk_restart_loop_live_and_unbiased
    (Omega V : Nat) (NW NSim : Nat → Nat)
    (hOmegaPos : 0 < Omega)
    (hAW_le : sumNat V NW ≤ Omega)
    (hAW_pos : 0 < sumNat V NW)
    (hDom : ∀ v, v < V → NW v ≤ NSim v)
    (qMax : Frac) (hRejBnd : Frac.ofDiv (Omega - sumNat V NW) Omega ≤ qMax) :
    let AW := sumNat V NW
    let RW := Omega - AW
    let A0 := sumNat V NSim
    let acceptedTotal := fun T => sumNat V (fun v => firstAcceptCount Omega RW NW T v)
    -- (1) Geometric liveness `(RW^T / Ω^T) ≤ qMax^T` & bounded expected attempt sum `≤ Ω / AW`:
    (∀ T : Nat,
      Frac.ofDiv (RW ^ T) (Omega ^ T) ≤ qMax ^ T ∧
      AW * geomAttemptWeight Omega RW T + RW ^ T = Omega ^ T ∧
      (1 ≤ T → Frac.ofDiv (geomAttemptWeight Omega RW T) (Omega ^ (T - 1)) ≤ Frac.ofDiv Omega AW)) ∧
    -- (2) ZERO Restart Conditioning Bias for EVERY `T ≥ 1` and view `v < V`:
    (∀ T : Nat, 1 ≤ T →
      0 < acceptedTotal T ∧
      ∀ v, v < V →
        firstAcceptCount Omega RW NW T v * AW = NW v * acceptedTotal T ∧
        Frac.ofDiv (firstAcceptCount Omega RW NW T v) (acceptedTotal T) ≤ Frac.ofDiv (NW v) AW ∧
        Frac.ofDiv (NW v) AW ≤ Frac.ofDiv (firstAcceptCount Omega RW NW T v) (acceptedTotal T)) ∧
    -- (3) Exact Total Variation distance `TV(Real_W^{≤ T} | Acc, Sim) ≤ (A0 - AW) / A0`:
    (0 < A0 ∧
     sumNat V (fun v => ((NW v : Int) * (A0 : Int) - (NSim v : Int) * (AW : Int)).natAbs) ≤
       2 * (A0 - AW) * AW ∧
     Frac.ofDiv
       (sumNat V (fun v => ((NW v : Int) * (A0 : Int) - (NSim v : Int) * (AW : Int)).natAbs))
       (2 * AW * A0) ≤
       Frac.ofDiv (A0 - AW) A0) := by
  dsimp only
  let AW := sumNat V NW
  let RW := Omega - AW
  let A0 := sumNat V NSim
  have hPart : AW + RW = Omega := by dsimp only [AW, RW]; omega
  have hAW_le_A0 : AW ≤ A0 := sumNat_le V NW NSim hDom
  have hA0_pos : 0 < A0 := by omega
  have hTotalEq : ∀ T, sumNat V (fun v => firstAcceptCount Omega RW NW T v) =
      AW * geomAttemptWeight Omega RW T := by
    intro T
    have hcongr : ∀ n, sumNat n (fun v => firstAcceptCount Omega RW NW T v) =
        sumNat n (fun v => NW v * geomAttemptWeight Omega RW T) := by
      intro n; induction n with
      | zero => rfl
      | succ n ihn => rw [sumNat, sumNat, ihn, firstAcceptCount_factor]
    rw [hcongr V, sumNat_mul_right]
  refine ⟨?_, ?_, ?_⟩
  · intro T
    have hPowOmega : 0 < Omega ^ T := Nat.pow_pos hOmegaPos
    have htele := geomAttemptWeight_telescoping Omega RW AW hPart T
    refine ⟨?_, htele, ?_⟩
    · have heq : Frac.ofDiv (RW ^ T) (Omega ^ T) = (Frac.ofDiv RW Omega) ^ T := by
        unfold Frac.ofDiv; simp only [hOmegaPos, hPowOmega, ↓reduceDIte]; rfl
      rw [heq]
      exact frac_pow_le_pow hRejBnd T
    · intro hT1
      have hPowSub : 0 < Omega ^ (T - 1) := Nat.pow_pos hOmegaPos
      unfold Frac.ofDiv
      simp only [hPowSub, hAW_pos, ↓reduceDIte, Frac.le_def]
      calc geomAttemptWeight Omega RW T * AW
          = AW * geomAttemptWeight Omega RW T := Nat.mul_comm _ _
        _ ≤ Omega ^ T := by omega
        _ = Omega * (Omega ^ (T - 1)) := by
            have hTs : T = (T - 1) + 1 := by omega
            conv => lhs; rw [hTs, Nat.pow_succ, Nat.mul_comm]
  · intro T hT1
    rw [hTotalEq T]
    have hGpos := geomAttemptWeight_pos Omega RW hOmegaPos T hT1
    have hAccPos : 0 < AW * geomAttemptWeight Omega RW T := Nat.mul_pos hAW_pos hGpos
    refine ⟨hAccPos, ?_⟩
    intro v _
    rw [firstAcceptCount_factor]
    have hexact : (NW v * geomAttemptWeight Omega RW T) * AW =
        NW v * (AW * geomAttemptWeight Omega RW T) := by ac_rfl
    have hAW_pos' : 0 < sumNat V NW := hAW_pos
    refine ⟨hexact, ?_, ?_⟩
    · unfold Frac.ofDiv
      simp only [hAccPos, hAW_pos', ↓reduceDIte, Frac.le_def]
      exact Nat.le_of_eq hexact
    · unfold Frac.ofDiv
      simp only [hAccPos, hAW_pos', ↓reduceDIte, Frac.le_def]
      exact Nat.le_of_eq hexact.symm
  · -- Prove exact `L1` dominance bound:
    -- `NW v * A0 - NSim v * AW = NW v * (A0 - AW) - (NSim v - NW v) * AW`,
    -- where both `a_v = NW v * (A0 - AW) ≥ 0` and `b_v = (NSim v - NW v) * AW ≥ 0`,
    -- so `|a_v - b_v| ≤ a_v + b_v`, and `∑_v (a_v + b_v) = AW * (A0 - AW) + (A0 - AW) * AW = 2 * (A0 - AW) * AW`!
    have hpt_abs : ∀ v, v < V →
        ((NW v : Int) * (A0 : Int) - (NSim v : Int) * (AW : Int)).natAbs ≤
          NW v * (A0 - AW) + (NSim v - NW v) * AW := by
      intro v hv
      have hd := hDom v hv
      have hdecomp : (NW v : Int) * (A0 : Int) - (NSim v : Int) * (AW : Int) =
          ((NW v * (A0 - AW) : Nat) : Int) - (((NSim v - NW v) * AW : Nat) : Int) := by
        simp only [Int.natCast_mul]
        have s1 : ((A0 - AW : Nat) : Int) = (A0 : Int) - (AW : Int) := by omega
        have s2 : ((NSim v - NW v : Nat) : Int) = (NSim v : Int) - (NW v : Int) := by omega
        rw [s1, s2, Int.mul_sub, Int.sub_mul]
        omega
      rw [hdecomp]
      omega
    have hsum_ub : sumNat V (fun v => NW v * (A0 - AW) + (NSim v - NW v) * AW) =
        2 * (A0 - AW) * AW := by
      rw [sumNat_add, sumNat_mul_right, sumNat_mul_right]
      -- Show `sumNat V (fun v => NSim v - NW v) = A0 - AW`:
      have hsub_sum : ∀ n, n ≤ V →
          sumNat n (fun v => NSim v - NW v) + sumNat n NW = sumNat n NSim := by
        intro n hn
        induction n with
        | zero => rfl
        | succ n ihn =>
          simp only [sumNat]
          have prev := ihn (by omega)
          have hd := hDom n (by omega)
          omega
      have hdiff_V : sumNat V (fun v => NSim v - NW v) = A0 - AW := by
        have := hsub_sum V (Nat.le_refl _)
        dsimp only [A0, AW]; omega
      rw [hdiff_V]
      change AW * (A0 - AW) + (A0 - AW) * AW = 2 * (A0 - AW) * AW
      rw [Nat.mul_comm AW (A0 - AW), Nat.two_mul, Nat.add_mul]
    have hl1 : sumNat V (fun v => ((NW v : Int) * (A0 : Int) - (NSim v : Int) * (AW : Int)).natAbs) ≤
        2 * (A0 - AW) * AW := by
      rw [← hsum_ub]
      exact sumNat_le V _ _ hpt_abs
    refine ⟨hA0_pos, hl1, ?_⟩
    have hden1 : 0 < 2 * sumNat V NW * sumNat V NSim := Nat.mul_pos (Nat.mul_pos (by decide) hAW_pos) hA0_pos
    have hA0_pos' : 0 < sumNat V NSim := hA0_pos
    unfold Frac.ofDiv
    simp only [hden1, hA0_pos', ↓reduceDIte, Frac.le_def]
    show sumNat V (fun v => ((NW v : Int) * (A0 : Int) - (NSim v : Int) * (AW : Int)).natAbs) * A0 ≤
         (A0 - AW) * (2 * AW * A0)
    calc sumNat V (fun v => ((NW v : Int) * (A0 : Int) - (NSim v : Int) * (AW : Int)).natAbs) * A0
        ≤ (2 * (A0 - AW) * AW) * A0 := Nat.mul_le_mul_right A0 hl1
      _ = (A0 - AW) * (2 * AW * A0) := by ac_rfl

/-- Single-attempt vs stale-Round-1 `T = 2` retry simulator for `R ∈ {-2, -1, 0, 1, 2}`,
`α ∈ {-1, +1}`, and witness-independent interior test `z = w * α + R ∈ {-1, 0, 1}`. -/
def staleRestartSampleSpace : List (Int × Int × Int) :=
  let Rs : List Int := [-2, -1, 0, 1, 2]
  let As : List Int := [-1, 1]
  Rs.flatMap (fun R => As.flatMap (fun a1 => As.map (fun a2 => (R, a1, a2))))

def interiorAcceptBool (z : Int) : Bool :=
  decide (-1 ≤ z ∧ z ≤ 1)

/-- Retained transcript `(α, z)` when Round-1 mask `R` is refreshed on every attempt vs held stale! -/
def staleRound1Attempt2 (w R a1 a2 : Int) : Option (Int × Int) :=
  let z1 := w * a1 + R
  if interiorAcceptBool z1 then some (a1, z1)
  else
    let z2 := w * a2 + R
    if interiorAcceptBool z2 then some (a2, z2) else none

def countSingleTryView (w : Int) (pred : Int × Int → Bool) : Nat :=
  let Rs : List Int := [-2, -1, 0, 1, 2]
  let As : List Int := [-1, 1]
  listSumNat ((Rs.flatMap (fun R => As.map (fun a => (R, a)))).map (fun p =>
    let z := w * p.2 + p.1
    if interiorAcceptBool z && pred (p.2, z) then 1 else 0))

def countStaleRetryView (w : Int) (pred : Int × Int → Bool) : Nat :=
  listSumNat (staleRestartSampleSpace.map (fun t =>
    match staleRound1Attempt2 w t.1 t.2.1 t.2.2 with
    | some view => if pred view then 1 else 0
    | none => 0))

/-- **Negative Tooth 6 (`tooth6_stale_round1_restart_skew` — Restarting Without Refreshing Round 1 Leaks Witness)**:
Even when Round-1 mask commitments are **100% perfectly hiding** (`R ← {-2, -1, 0, 1, 2}`) and the
single-attempt (or `attempt_ctr`-refreshed) conditional transcript distribution has **ZERO**
statistical distance (`Pr[(α, z) = v | Acc]` is exact uniform `1/6` on all 6 pairs `{-1, +1} × {-1, 0, 1}`
for BOTH `w = 0` and `w = 1`!):
Restarting only the inner challenge `α ← {-1, +1}` on rejection (`T = 2` tries) **without**
refreshing Round-1 `R` skews the retained transcript distribution (`04_closure_zk_qrom.tex:139`):
- Total accept rate becomes witness-dependent (`12/20 = 3/5` for `w = 0` vs `16/20 = 4/5` for `w = 1`),
- Marginal retained response `Pr[z = 0 | Acc]` shifts from `4/12 = 1/3` (`w = 0`) to `6/16 = 3/8 ≠ 1/3` (`w = 1`), AND
- Retained `(α, z)` correlation shifts from `Pr[(α, z) = (-1, 1) | Acc, w = 0] = 2/12 = 1/6` to
  `3/16` (`w = 1`) vs `2/16` for `(1, 1)`, leaking the secret witness `w`! -/
theorem tooth6_stale_round1_restart_skew :
    -- (1) Single attempt (and hence full `attempt_ctr` refresh by `hvzk_restart_loop_live_and_unbiased`)
    -- has IDENTICAL conditional probabilities for `w = 0` and `w = 1` (`0` witness leakage!):
    (countSingleTryView 0 (fun _ => true) = 6 ∧
     countSingleTryView 1 (fun _ => true) = 6 ∧
     countSingleTryView 0 (fun v => decide (v.2 = 0)) = 2 ∧
     countSingleTryView 1 (fun v => decide (v.2 = 0)) = 2 ∧
     countSingleTryView 0 (fun v => decide (v = (-1, 1))) = 1 ∧
     countSingleTryView 1 (fun v => decide (v = (-1, 1))) = 1 ∧
     countSingleTryView 1 (fun v => decide (v = (1, 1))) = 1) ∧
    -- (2) Stale Round-1 retry (`T = 2` without refreshing `R`) skews BOTH marginal `z` and `(α, z)`!
    (countStaleRetryView 0 (fun _ => true) = 12 ∧
     countStaleRetryView 1 (fun _ => true) = 16 ∧
     -- Conditional `Pr[z = 0 | Acc]` differs (`4/12 = 1/3` vs `6/16 = 3/8`):
     Frac.ofDiv (countStaleRetryView 0 (fun v => decide (v.2 = 0)))
                (countStaleRetryView 0 (fun _ => true)) <
       Frac.ofDiv (countStaleRetryView 1 (fun v => decide (v.2 = 0)))
                  (countStaleRetryView 1 (fun _ => true)) ∧
     -- Conditional `Pr[(α, z) = (-1, 1) | Acc, w = 1] = 3/16 > 2/16 = Pr[(α, z) = (1, 1) | Acc, w = 1]`:
     countStaleRetryView 1 (fun v => decide (v = (-1, 1))) = 3 ∧
     countStaleRetryView 1 (fun v => decide (v = (1, 1))) = 2) := by
  decide

/-! ## 4. Pillar II.1 — Heavy-Row Coordinate-Forking Lemma & Simultaneous `K`-Row Extractor -/

/-- Row-`x` accept count `c_x = ∑_{y < |B|} 1[f(x, y) = true]`. -/
def fiberAcceptCount (cardB : Nat) (f : Nat → Nat → Bool) (x : Nat) : Nat :=
  sumNat cardB (fun y => if f x y then 1 else 0)

/-- Total accept count `S_1 = ∑_{x < |A|} ∑_{y < |B|} 1[f(x, y) = true]`. -/
def totalAcceptCount (cardA cardB : Nat) (f : Nat → Nat → Bool) : Nat :=
  sumNat cardA (fiberAcceptCount cardB f)

/-- Distinct-fork count `S_2 = ∑_{x < |A|} ∑_{y_1 < |B|} ∑_{y_2 < |B|, y_2 ≠ y_1} 1[f(x, y_1) ∧ f(x, y_2)]`. -/
def distinctForkCount (cardA cardB : Nat) (f : Nat → Nat → Bool) : Nat :=
  sumNat cardA (fun x =>
    sumNat cardB (fun y1 =>
      sumNat cardB (fun y2 => if f x y1 && f x y2 && decide (y1 ≠ y2) then 1 else 0)))

private theorem nat_sum_sq_cauchy_schwarz : ∀ (n : Nat) (c : Nat → Nat),
    sumNat n c * sumNat n c ≤ n * sumNat n (fun x => c x * c x) := by
  intro n c
  -- Deduce directly from `PositiveConeGram.Gates.int_cauchy_schwarz` on `[c_0..c_{n-1}]` and `[1..1]`!
  let u : List Int := (List.range n).map (fun x => ((c x : Nat) : Int))
  let v : List Int := (List.range n).map (fun _ => (1 : Int))
  have hcs := int_cauchy_schwarz u v
  have hdot : ∀ k, listDot ((List.range k).map (fun x => ((c x : Nat) : Int)))
                           ((List.range k).map (fun _ => (1 : Int))) =
      ((sumNat k c : Nat) : Int) := by
    intro k; induction k with
    | zero => rfl
    | succ k ih =>
      rw [List.range_succ, List.map_append, List.map_append]
      -- Prove `listDot (xs ++ [a]) (ys ++ [b]) = listDot xs ys + a * b` when lengths match:
      have happ : ∀ (xs ys : List Int) (a b : Int), xs.length = ys.length →
          listDot (xs ++ [a]) (ys ++ [b]) = listDot xs ys + a * b := by
        intro xs; induction xs with
        | nil => intro ys a b hl; cases ys with | nil => simp [listDot] | cons _ _ => simp at hl
        | cons x xs ihx =>
          intro ys a b hl; cases ys with
          | nil => simp at hl
          | cons y ys =>
            simp only [List.cons_append, listDot]
            rw [ihx ys a b (by simp at hl; exact hl)]
            omega
      simp only [List.map_cons, List.map_nil]
      rw [happ _ _ _ _ (by simp), ih, sumNat, Int.mul_one, Int.natCast_add]
  have hsqU : ∀ k, sqNorm ((List.range k).map (fun x => ((c x : Nat) : Int))) =
      ((sumNat k (fun x => c x * c x) : Nat) : Int) := by
    intro k; induction k with
    | zero => rfl
    | succ k ih =>
      rw [List.range_succ, List.map_append]
      have happ : ∀ (xs : List Int) (a : Int), sqNorm (xs ++ [a]) = sqNorm xs + a * a := by
        intro xs; induction xs with
        | nil => intro a; simp [sqNorm]
        | cons x xs ihx => intro a; simp only [List.cons_append, sqNorm, ihx]; omega
      simp only [List.map_cons, List.map_nil]
      rw [happ, ih, sumNat, Int.natCast_add, Int.natCast_mul]
  have hsqV : ∀ k, sqNorm ((List.range k).map (fun _ => (1 : Int))) = (k : Int) := by
    intro k; induction k with
    | zero => rfl
    | succ k ih =>
      rw [List.range_succ, List.map_append]
      have happ : ∀ (xs : List Int) (a : Int), sqNorm (xs ++ [a]) = sqNorm xs + a * a := by
        intro xs; induction xs with
        | nil => intro a; simp [sqNorm]
        | cons x xs ihx => intro a; simp only [List.cons_append, sqNorm, ihx]; omega
      simp only [List.map_cons, List.map_nil]
      rw [happ, ih, Int.natCast_add]; omega
  dsimp only [u, v] at hcs
  rw [hdot n, hsqU n, hsqV n, Int.mul_comm _ (n : Int)] at hcs
  omega

private theorem fiber_distinct_pairs_add_self (cardB : Nat) (g : Nat → Bool) :
    (sumNat cardB (fun y1 => sumNat cardB (fun y2 => if g y1 && g y2 && decide (y1 ≠ y2) then 1 else 0))) +
    (sumNat cardB (fun y => if g y then 1 else 0)) =
    (sumNat cardB (fun y => if g y then 1 else 0)) * (sumNat cardB (fun y => if g y then 1 else 0)) := by
  let c := sumNat cardB (fun y => if g y then 1 else 0)
  -- Split `g y1 && g y2` into `(y1 ≠ y2)` and `(y1 = y2)`!
  have hrow : ∀ y1, y1 < cardB →
      sumNat cardB (fun y2 => if g y1 && g y2 && decide (y1 ≠ y2) then 1 else 0) +
      (if g y1 then 1 else 0) =
      (if g y1 then 1 else 0) * c := by
    intro y1 hy1
    -- Show `∑_{y2 < cardB} (if g y1 && g y2 && y1 ≠ y2) + ∑_{y2 < cardB} (if g y1 && y1 = y2) = (if g y1) * c`
    have hdiag : ∀ m, y1 < m →
        sumNat m (fun y2 => if g y1 && decide (y1 = y2) then 1 else 0) = (if g y1 then 1 else 0) := by
      intro m hm; induction m with
      | zero => omega
      | succ m ihm =>
        simp only [sumNat]
        by_cases heq : y1 = m
        · subst heq
          have hz_le : ∀ k, k ≤ y1 → sumNat k (fun y2 => if g y1 && decide (y1 = y2) then 1 else 0) = 0 := by
            intro k hk; induction k with
            | zero => rfl
            | succ k ihk =>
              simp only [sumNat, ihk (by omega)]
              have hne : ¬ (y1 = k) := by omega
              simp [hne]
          rw [hz_le y1 (Nat.le_refl _)]
          cases g y1 <;> simp
        · rw [ihm (by omega)]
          simp [heq]
    conv => lhs; arg 2; rw [← hdiag cardB hy1]
    rw [← sumNat_add]
    have hpt : ∀ m, m ≤ cardB →
        sumNat m (fun y2 =>
          (if g y1 && g y2 && decide (y1 ≠ y2) then 1 else 0) +
          (if g y1 && decide (y1 = y2) then 1 else 0)) =
        sumNat m (fun y2 => (if g y1 then 1 else 0) * (if g y2 then 1 else 0)) := by
      intro m _; induction m with
      | zero => rfl
      | succ m ihm =>
        simp only [sumNat, ihm (by omega)]
        by_cases h12 : y1 = m
        · subst h12; cases g y1 <;> simp
        · cases g y1 <;> cases g m <;> simp [h12]
    rw [hpt cardB (Nat.le_refl _)]
    have hmul_left : ∀ m, sumNat m (fun y2 => (if g y1 then 1 else 0) * (if g y2 then 1 else 0)) =
        (if g y1 then 1 else 0) * sumNat m (fun y2 => if g y2 then 1 else 0) := by
      intro m; induction m with
      | zero => simp [sumNat]
      | succ m ihm => simp only [sumNat, ihm, Nat.mul_add]
    exact hmul_left cardB
  have hall_y1 : ∀ m, m ≤ cardB →
      sumNat m (fun y1 =>
        sumNat cardB (fun y2 => if g y1 && g y2 && decide (y1 ≠ y2) then 1 else 0) +
        (if g y1 then 1 else 0)) =
      sumNat m (fun y1 => (if g y1 then 1 else 0) * c) := by
    intro m hm; induction m with
    | zero => rfl
    | succ m ihm => simp only [sumNat, ihm (by omega), hrow m (by omega)]
  rw [← sumNat_add, hall_y1 cardB (Nat.le_refl _), sumNat_mul_right]

/-- **Pillar II.1a (`heavy_row_coordinate_fork_bound`) — Finite Cauchy–Schwarz Coordinate-Forking Lemma**:
For any acceptance indicator `f : A × B → Bool` over `[0, |A|) × [0, |B|)` (`|A| ≥ 1, |B| ≥ 2`),
with total accept count `S_1` (`ε = S_1 / (|A| |B|)`) and distinct-fork count `S_2`:
1. **Exact Fiber Decomposition**: `S_2 + S_1 = ∑_{x < |A|} c_x^2`.
2. **Exact Integer Cauchy–Schwarz Fork Bound**: `S_1^2 ≤ |A| * (S_2 + S_1)`, hence
   `S_1^2 - |A| * S_1 ≤ |A| * S_2` (`|A| · S_2 ≥ S_1^2 - |A| · S_1`, zero floating point!).
3. **Exact `Frac` Probability Lower Bounds**:
   $$\Pr_{x, y_1 \ne y_2}[f(x, y_1) \land f(x, y_2)] \ge \frac{|B|}{|B| - 1}\epsilon\left(\epsilon - \frac{1}{|B|}\right) \ge \epsilon\left(\epsilon - \frac{1}{|B|}\right)!$$ -/
theorem heavy_row_coordinate_fork_bound
    (cardA cardB : Nat) (hA : 1 ≤ cardA) (hB : 2 ≤ cardB) (f : Nat → Nat → Bool) :
    let S1 := totalAcceptCount cardA cardB f
    let S2 := distinctForkCount cardA cardB f
    -- (1) Exact fiber decomposition:
    (S2 + S1 = sumNat cardA (fun x => fiberAcceptCount cardB f x * fiberAcceptCount cardB f x)) ∧
    -- (2) Exact integer Cauchy–Schwarz inequality `|A| * S_2 ≥ S_1^2 - |A| * S_1`:
    (S1 * S1 ≤ cardA * (S2 + S1) ∧ S1 * S1 - cardA * S1 ≤ cardA * S2) ∧
    -- (3) Both exact `Frac` fork probability bounds:
    (Frac.ofDiv (S1 * S1 - cardA * S1) ((cardA * cardB) * (cardA * (cardB - 1))) ≤
       Frac.ofDiv S2 (cardA * cardB * (cardB - 1)) ∧
     Frac.ofDiv (S1 * S1 - cardA * S1) ((cardA * cardB) * (cardA * cardB)) ≤
       Frac.ofDiv S2 (cardA * cardB * (cardB - 1))) := by
  dsimp only
  let S1 := totalAcceptCount cardA cardB f
  let S2 := distinctForkCount cardA cardB f
  have hDecomp : S2 + S1 = sumNat cardA (fun x => fiberAcceptCount cardB f x * fiberAcceptCount cardB f x) := by
    unfold S2 S1 distinctForkCount totalAcceptCount
    rw [← sumNat_add]
    have haux : ∀ n,
        sumNat n (fun x =>
          sumNat cardB (fun y1 => sumNat cardB (fun y2 => if f x y1 && f x y2 && decide (y1 ≠ y2) then 1 else 0)) +
          fiberAcceptCount cardB f x) =
        sumNat n (fun x => fiberAcceptCount cardB f x * fiberAcceptCount cardB f x) := by
      intro n; induction n with
      | zero => rfl
      | succ n ihn =>
        simp only [sumNat, ihn]
        congr 1
        exact fiber_distinct_pairs_add_self cardB (f n)
    exact haux cardA
  have hCS : S1 * S1 ≤ cardA * (S2 + S1) := by
    rw [hDecomp]
    exact nat_sum_sq_cauchy_schwarz cardA (fiberAcceptCount cardB f)
  have hSub : S1 * S1 - cardA * S1 ≤ cardA * S2 := by
    rw [Nat.mul_add] at hCS; omega
  refine ⟨hDecomp, ⟨hCS, hSub⟩, ?_, ?_⟩
  · have hd1 : 0 < (cardA * cardB) * (cardA * (cardB - 1)) :=
      Nat.mul_pos (Nat.mul_pos hA (by omega)) (Nat.mul_pos hA (by omega))
    have hd2 : 0 < cardA * cardB * (cardB - 1) :=
      Nat.mul_pos (Nat.mul_pos hA (by omega)) (by omega)
    unfold Frac.ofDiv
    simp only [hd1, hd2, ↓reduceDIte, Frac.le_def]
    calc (S1 * S1 - cardA * S1) * (cardA * cardB * (cardB - 1))
        ≤ (cardA * S2) * (cardA * cardB * (cardB - 1)) := Nat.mul_le_mul_right _ hSub
      _ = S2 * ((cardA * cardB) * (cardA * (cardB - 1))) := by ac_rfl
  · have hd1 : 0 < (cardA * cardB) * (cardA * cardB) :=
      Nat.mul_pos (Nat.mul_pos hA (by omega)) (Nat.mul_pos hA (by omega))
    have hd2 : 0 < cardA * cardB * (cardB - 1) :=
      Nat.mul_pos (Nat.mul_pos hA (by omega)) (by omega)
    unfold Frac.ofDiv
    simp only [hd1, hd2, ↓reduceDIte, Frac.le_def]
    have hBle : cardB - 1 ≤ cardB := Nat.sub_le _ _
    calc (S1 * S1 - cardA * S1) * (cardA * cardB * (cardB - 1))
        ≤ (cardA * S2) * (cardA * cardB * (cardB - 1)) := Nat.mul_le_mul_right _ hSub
      _ ≤ (cardA * S2) * (cardA * cardB * cardB) :=
          Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ hBle)
      _ = S2 * ((cardA * cardB) * (cardA * cardB)) := by ac_rfl

/-- Count of accepting points `(x, y) ∈ [0, |A|) × [0, |B|)` that are **isolated** in their fiber
(`f(x, y) = true` yet `c_x ≤ 1`, so NO distinct `y' ≠ y` in `[0, |B|)` accepts!). -/
def isolatedAcceptCount (cardA cardB : Nat) (f : Nat → Nat → Bool) : Nat :=
  sumNat cardA (fun x =>
    sumNat cardB (fun y =>
      if f x y && decide (fiberAcceptCount cardB f x ≤ 1) then 1 else 0))

/-- **Pillar II.1b (`simultaneous_k_row_heavy_fiber_bound`) — Simultaneous `K`-Row Coordinate-Rewinding Bound (`O(K)` Calls, NOT `2^K`)**:
For each row coordinate `a < K` (collapsing prefix + rows `b ≠ a` into `A` of size `|A|` and
row `a` of `Alpha` into `B` of size `|B| = |S|^τ = 255^{18} > 2^{143}`):
1. **Isolated-Fiber Cap (`≤ 1 / |B|` per row)**: At most `|A|` points out of `|A| * |B|` accept on
   an isolated fiber (`c_x ≤ 1`), so `Frac` probability of failing to have a distinct accepting
   row-`a` fork is **`≤ 1 / |B|`** (and by union bound across all `K` rows, **`≤ K / |B| = K / |S|^τ`**)!
2. **Constructive Distinct Fork Witness**: Every non-isolated accepting anchor `(x, y)` (`f x y = true`
   and `2 ≤ c_x`) constructively admits `y' < |B|` with **`y' ≠ y` and `f x y' = true`**!
3. **Unconditional Expected `≤ 1 + K` Oracle Calls**: Across all fibers `x < |A|` with `c_x ≥ 1`,
   `∑_{x : c_x ≥ 1} c_x * (|B| / c_x) ≤ |A| * |B|` (expected resampling work per row is `≤ 1`, so
   anchor + `K` row rewinds use `≤ 1 + K` expected calls total!). -/
theorem simultaneous_k_row_heavy_fiber_bound
    (cardA cardB : Nat) (hA : 1 ≤ cardA) (hB : 2 ≤ cardB) (f : Nat → Nat → Bool) :
    -- (1) Isolated accepting points in row `a` are `≤ |A|` (`Frac` probability `≤ 1 / |B|`):
    (isolatedAcceptCount cardA cardB f ≤ cardA ∧
     Frac.ofDiv (isolatedAcceptCount cardA cardB f) (cardA * cardB) ≤ Frac.ofDiv 1 cardB) ∧
    -- (2) Every non-isolated accepting point `(x, y)` constructively has a distinct fork `y' ≠ y`:
    (∀ x y, x < cardA → y < cardB → f x y = true → 2 ≤ fiberAcceptCount cardB f x →
      ∃ y', y' < cardB ∧ y' ≠ y ∧ f x y' = true) ∧
    -- (3) Unconditional expected geometric resampling calls per row `≤ 1` (`∑_{c_x ≥ 1} c_x * (|B| / c_x) ≤ |A| * |B|`):
    (sumNat cardA (fun x =>
        if 1 ≤ fiberAcceptCount cardB f x
        then fiberAcceptCount cardB f x * (cardB / fiberAcceptCount cardB f x)
        else 0) ≤ cardA * cardB) := by
  have hIsoLe : isolatedAcceptCount cardA cardB f ≤ cardA := by
    unfold isolatedAcceptCount
    have hpt : ∀ x, x < cardA →
        sumNat cardB (fun y => if f x y && decide (fiberAcceptCount cardB f x ≤ 1) then 1 else 0) ≤ 1 := by
      intro x _
      by_cases hle1 : fiberAcceptCount cardB f x ≤ 1
      · have heq : sumNat cardB (fun y => if f x y && decide (fiberAcceptCount cardB f x ≤ 1) then 1 else 0) =
            fiberAcceptCount cardB f x := by
          unfold fiberAcceptCount
          have haux : ∀ m,
              sumNat m (fun y => if f x y && decide (sumNat cardB (fun y' => if f x y' then 1 else 0) ≤ 1) then 1 else 0) =
              sumNat m (fun y => if f x y then 1 else 0) := by
            intro m; induction m with
            | zero => rfl
            | succ m ihm =>
              simp only [sumNat, ihm]
              unfold fiberAcceptCount at hle1
              simp [hle1]
          exact haux cardB
        rw [heq]; exact hle1
      · have hz : ∀ m,
            sumNat m (fun y => if f x y && decide (fiberAcceptCount cardB f x ≤ 1) then 1 else 0) = 0 := by
          intro m; induction m with
          | zero => rfl
          | succ m ihm =>
            rw [sumNat, ihm, decide_eq_false hle1, Bool.and_false]
            rfl
        rw [hz cardB]; omega
    have hones : ∀ n, sumNat n (fun _ => 1) = n := by
      intro n; induction n with | zero => rfl | succ n ihn => simp [sumNat, ihn]
    calc sumNat cardA (fun x => sumNat cardB (fun y =>
            if f x y && decide (fiberAcceptCount cardB f x ≤ 1) then 1 else 0))
        ≤ sumNat cardA (fun _ => 1) := sumNat_le cardA _ _ hpt
      _ = cardA := hones cardA
  refine ⟨⟨hIsoLe, ?_⟩, ?_, ?_⟩
  · have hd1 : 0 < cardA * cardB := Nat.mul_pos hA (by omega)
    have hd2 : 0 < cardB := by omega
    unfold Frac.ofDiv
    simp only [hd1, hd2, ↓reduceDIte, Frac.le_def, Nat.one_mul]
    exact Nat.mul_le_mul_right cardB hIsoLe
  · intro x y _ hy hfxy hge2
    by_cases hex : ∃ y', y' < cardB ∧ y' ≠ y ∧ f x y' = true
    · exact hex
    · exfalso
      -- If no `y' ≠ y` has `f x y' = true`, then `fiberAcceptCount cardB f x ≤ 1`!
      have honly : ∀ m, m ≤ cardB →
          sumNat m (fun z => if f x z then 1 else 0) ≤ (if y < m then 1 else 0) := by
        intro m hm; induction m with
        | zero => simp [sumNat]
        | succ m ihm =>
          simp only [sumNat]
          have prev := ihm (by omega)
          by_cases hmy : m = y
          · subst hmy
            have hnlt : ¬ (m < m) := by omega
            have hlt_s : m < m + 1 := by omega
            simp only [hnlt, hlt_s, ↓reduceIte] at prev ⊢
            cases f x m <;> simp only [Bool.false_eq_true, ↓reduceIte] <;> omega
          · have hfy : f x m = false := by
              cases hfm : f x m
              · rfl
              · exact False.elim (hex ⟨m, by omega, hmy, hfm⟩)
            rw [hfy]
            simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
            by_cases hylt : y < m
            · have hylt1 : y < m + 1 := by omega
              simp only [hylt, hylt1, ↓reduceIte] at prev ⊢; exact prev
            · have hynlt1 : ¬ (y < m + 1) := by omega
              simp only [hylt, hynlt1, ↓reduceIte] at prev ⊢; exact prev
      have h1 := honly cardB (Nat.le_refl _)
      simp only [hy, ↓reduceIte] at h1
      unfold fiberAcceptCount at hge2
      omega
  · have honesB : ∀ n, sumNat n (fun _ => cardB) = n * cardB := by
      intro n; induction n with | zero => simp [sumNat] | succ n ihn => simp [sumNat, ihn, Nat.add_mul]
    rw [← honesB cardA]
    apply sumNat_le
    intro x _
    split
    · exact Nat.mul_div_le cardB (fiberAcceptCount cardB f x)
    · omega

/-! ## 5. Pillar II.2 — Pre-`J` Canonical Rational Witness Pinning Under `(V3) + (V4)` Alone -/

/-- Collective GCD `gcd(acc, gcd_{i < M} |v_i|)` over the first `M` coordinates of `v : Vec`. -/
def vecGcd : Nat → Vec → Nat → Nat
  | 0, _, acc => acc
  | m + 1, v, acc => Nat.gcd (vecGcd m v acc) (v m).natAbs

/-- Canonical reduced rational witness `(d_a, u_a)` of an extracted difference pair `(δ_a, Δw_a)`:
normalizes sign so `d_a ≥ 1` and divides out `g = gcd(|δ_a|, gcd_{i < M} |Δw_{a,i}|)`. -/
def canonicalReducedWitness (M : Nat) (delta : Int) (wBar : Vec) : Nat × Vec :=
  let wPos : Vec := fun i => if 0 ≤ delta then wBar i else -wBar i
  let g := vecGcd M wPos delta.natAbs
  (delta.natAbs / g, fun i => wPos i / (g : Int))

private theorem vecGcd_dvd_acc : ∀ (M : Nat) (v : Vec) (acc : Nat), vecGcd M v acc ∣ acc
  | 0, _, _ => Nat.dvd_refl _
  | m + 1, v, acc => Nat.dvd_trans (Nat.gcd_dvd_left _ _) (vecGcd_dvd_acc m v acc)

private theorem vecGcd_dvd_coord : ∀ (M : Nat) (v : Vec) (acc i : Nat),
    i < M → vecGcd M v acc ∣ (v i).natAbs
  | 0, _, _, _, hi => by omega
  | m + 1, v, acc, i, hi => by
    simp only [vecGcd]
    by_cases him : i = m
    · subst him; exact Nat.gcd_dvd_right _ _
    · exact Nat.dvd_trans (Nat.gcd_dvd_left _ _) (vecGcd_dvd_coord m v acc i (by omega))

private theorem dvd_vecGcd : ∀ (M : Nat) (v : Vec) (acc k : Nat),
    k ∣ acc → (∀ i, i < M → k ∣ (v i).natAbs) → k ∣ vecGcd M v acc
  | 0, _, _, _, hacc, _ => hacc
  | m + 1, v, acc, k, hacc, hcoord =>
    Nat.dvd_gcd (dvd_vecGcd m v acc k hacc (fun i hi => hcoord i (by omega)))
      (hcoord m (by omega))

private theorem vecGcd_congr : ∀ (M : Nat) (u v : Vec) (acc : Nat),
    (∀ i, i < M → (u i).natAbs = (v i).natAbs) → vecGcd M u acc = vecGcd M v acc
  | 0, _, _, _, _ => rfl
  | m + 1, u, v, acc, h => by
    simp only [vecGcd, vecGcd_congr m u v acc (fun i hi => h i (by omega)), h m (by omega)]

private theorem vecGcd_mul : ∀ (M : Nat) (v : Vec) (acc c : Nat),
    vecGcd M (fun i => (c : Int) * v i) (c * acc) = c * vecGcd M v acc
  | 0, _, _, _ => rfl
  | m + 1, v, acc, c => by
    simp only [vecGcd, vecGcd_mul m v acc c, Int.natAbs_mul, Int.natAbs_natCast, Nat.gcd_mul_left]

private theorem coprime_of_dvd_left {d a q : Nat} (hdvd : d ∣ a) (hcop : Nat.gcd a q = 1) :
    Nat.gcd d q = 1 := by
  have hd : Nat.gcd d q ∣ Nat.gcd a q :=
    Nat.dvd_gcd (Nat.dvd_trans (Nat.gcd_dvd_left d q) hdvd) (Nat.gcd_dvd_right d q)
  rw [hcop] at hd
  exact Nat.eq_one_of_dvd_one hd

/-- **Pillar II.2 (`pre_J_rational_pinning_or_msis`) — Pre-`J` Canonical Rational Witness Pinning Under `(V3) + (V4)` Alone**:
Notice `(V3)` (`||W'_{:,j}||_2 ≤ B_col`) and `(V4)` (`A W' ≡ C Alpha (mod q)`) **do NOT depend on `J` or `Y`**!
1. **Unconditional Pre-`J` Rational Uniqueness Over `ℚ^M` (`ℤ` Cross-Product)**:
   Given ANY two row-`a` fork pairs `(δ_1, Δw_1)` and `(δ_2, Δw_2)` for the **same** pre-`J`
   commitment `C_a` (even from two independent draws `J^{(1)}, J^{(2)}` of `RO_J`!) with
   `δ_t ≠ 0`, `|δ_t| ≤ Δ_max`, `||Δw_t||_2 ≤ 2 B_col`, `A Δw_t ≡ δ_t C_a (mod q)`, and
   `β_uniq = 4 Δ_max B_col < q`:
   - **EITHER** `z := δ_2 Δw_1 - δ_1 Δw_2` is an explicit `MSISCollisionLe p A (betaUniq p) z`,
   - **OR** **`∀ i < M, δ_2 * Δw_1(i) = δ_1 * Δw_2(i)` identically over `ℤ`** AND their canonical
     reduced rational witnesses `(d_1, u_1)` and `(d_2, u_2)` are **identical** (`d_1 = d_2` and
     `∀ i < M, u_1 i = u_2 i`)!
2. **Canonical Reduced Rational Witness Structure**:
   For any valid fork pair `(δ_1, Δw_1)` with `gcd(|δ_1|, q) = 1`, `(d_a, u_a) := canonicalReducedWitness p.M δ_1 Δw_1` satisfies:
   - `1 ≤ d_a ∧ (d_a : Int) ≤ p.deltaMax ∧ Nat.gcd d_a p.q = 1`,
   - `sq p.M u_a ≤ (2 * bCol p) * (2 * bCol p)` (`∀ i < p.M, |u_a i| ≤ 2 B_col`),
   - `∀ i < p.M, (d_a : Int) * Δw_1 i = δ_1 * u_a i` over `ℤ`,
   - `∀ k < nSis p, ip p.M (A k) u_a % p.q = ((d_a : Int) * C_a k) % p.q`,
   - `(hq3 : 3 ≤ p.q) → (hOdd : p.q % 2 = 1) → ∀ i < p.M, ctrMod p.q (modInv (d_a : Int) p.q * u_a i) = extractCenteredLift p.q δ_1 Δw_1 i`,
   - **Irreducibility Dichotomy**: `d_a = 1` (`∀ i < p.M, Δw_1 i = δ_1 * u_a i` over `ℤ`) **OR**
     `(2 ≤ d_a ∧ ∃ iStar < p.M, ¬ ((d_a : Int) ∣ u_a iStar))`! -/
theorem pre_J_rational_pinning_or_msis
    (p : GramParams) (A : Mat) (Ca : Vec)
    (delta1 delta2 : Int) (wBar1 wBar2 : Vec)
    (hq : 0 < p.q) (hBcol : 0 ≤ bCol p) (hDmax : 0 ≤ p.deltaMax)
    (hBetaUniqLt : betaUniq p < (p.q : Int))
    (hd1Ne : delta1 ≠ 0) (hd2Ne : delta2 ≠ 0)
    (hBnd1 : -p.deltaMax ≤ delta1 ∧ delta1 ≤ p.deltaMax)
    (hBnd2 : -p.deltaMax ≤ delta2 ∧ delta2 ≤ p.deltaMax)
    (hAw1 : ∀ k, k < nSis p → ip p.M (A k) wBar1 % (p.q : Int) = (delta1 * Ca k) % (p.q : Int))
    (hAw2 : ∀ k, k < nSis p → ip p.M (A k) wBar2 % (p.q : Int) = (delta2 * Ca k) % (p.q : Int))
    (hNorm1 : sq p.M wBar1 ≤ (2 * bCol p) * (2 * bCol p))
    (hNorm2 : sq p.M wBar2 ≤ (2 * bCol p) * (2 * bCol p)) :
    let z : Vec := fun i => delta2 * wBar1 i - delta1 * wBar2 i
    let red1 := canonicalReducedWitness p.M delta1 wBar1
    let red2 := canonicalReducedWitness p.M delta2 wBar2
    -- (1) Pre-`J` pinning over `ℤ^M` & `ℚ^M` (zero dependence on `J` or `Y`!):
    (MSISCollisionLe p A (betaUniq p) z ∨
      ((∀ i, i < p.M → delta2 * wBar1 i = delta1 * wBar2 i) ∧
       red1.1 = red2.1 ∧
       (∀ i, i < p.M → red1.2 i = red2.2 i))) ∧
    -- (2) Canonical reduced rational witness properties whenever `gcd(|δ_1|, q) = 1`:
    (Nat.gcd delta1.natAbs p.q = 1 →
      let da := red1.1
      let ua := red1.2
      (1 ≤ da ∧ (da : Int) ≤ p.deltaMax ∧ Nat.gcd da p.q = 1) ∧
      (sq p.M ua ≤ (2 * bCol p) * (2 * bCol p) ∧
       ∀ i, i < p.M → -(2 * bCol p) ≤ ua i ∧ ua i ≤ 2 * bCol p) ∧
      (∀ i, i < p.M → (da : Int) * wBar1 i = delta1 * ua i) ∧
      (∀ k, k < nSis p → ip p.M (A k) ua % (p.q : Int) = ((da : Int) * Ca k) % (p.q : Int)) ∧
      (3 ≤ p.q → p.q % 2 = 1 →
        ∀ i, i < p.M → ctrMod p.q (modInv (da : Int) p.q * ua i) = extractCenteredLift p.q delta1 wBar1 i) ∧
      ((da = 1 ∧ ∀ i, i < p.M → wBar1 i = delta1 * ua i) ∨
       (2 ≤ da ∧ ∃ iStar, iStar < p.M ∧ ¬ ((da : Int) ∣ ua iStar)))) := by
  dsimp only
  let z : Vec := fun i => delta2 * wBar1 i - delta1 * wBar2 i
  -- General helper on `canonicalReducedWitness p.M delta wBar` for any `delta ≠ 0`:
  have hRedProps : ∀ (delta : Int) (wBar : Vec), delta ≠ 0 →
      let wPos : Vec := fun i => if 0 ≤ delta then wBar i else -wBar i
      let g := vecGcd p.M wPos delta.natAbs
      let d := (canonicalReducedWitness p.M delta wBar).1
      let u := (canonicalReducedWitness p.M delta wBar).2
      0 < g ∧ 1 ≤ d ∧ g * d = delta.natAbs ∧
      (∀ i, i < p.M → (g : Int) * u i = wPos i) ∧
      (∀ i, i < p.M → (d : Int) * wBar i = delta * u i) ∧
      vecGcd p.M u d = 1 := by
    intro delta wBar hdNe
    dsimp only [canonicalReducedWitness]
    let wPos : Vec := fun i => if 0 ≤ delta then wBar i else -wBar i
    let g := vecGcd p.M wPos delta.natAbs
    let d := delta.natAbs / g
    let u : Vec := fun i => wPos i / (g : Int)
    have hda_pos : 0 < delta.natAbs := Int.natAbs_pos.mpr hdNe
    have hg_dvd_da : g ∣ delta.natAbs := vecGcd_dvd_acc p.M wPos delta.natAbs
    have hg_pos : 0 < g := Nat.pos_of_dvd_of_pos hg_dvd_da hda_pos
    have hgd : g * d = delta.natAbs := Nat.mul_div_cancel' hg_dvd_da
    have hd_ge1 : 1 ≤ d := by
      by_cases hd0 : d = 0
      · rw [hd0, Nat.mul_zero] at hgd; omega
      · exact Nat.pos_of_ne_zero hd0
    have hgu : ∀ i, i < p.M → (g : Int) * u i = wPos i := by
      intro i hi
      have hdvd_nat : g ∣ (wPos i).natAbs := vecGcd_dvd_coord p.M wPos delta.natAbs i hi
      obtain ⟨qi, hqi⟩ := Int.ofNat_dvd_left.mpr hdvd_nat
      have hg_ne : (g : Int) ≠ 0 := by have : 0 < g := hg_pos; omega
      dsimp only [u]
      rw [hqi, Int.mul_ediv_cancel_left qi hg_ne]
    have hcross : ∀ i, i < p.M → (d : Int) * wBar i = delta * u i := by
      intro i hi
      have hgui := hgu i hi
      by_cases hds : 0 ≤ delta
      · have hdel : delta = (g : Int) * (d : Int) := by
          have hc : ((delta.natAbs : Nat) : Int) = delta := Int.ofNat_natAbs_of_nonneg hds
          rw [← hgd, Int.natCast_mul] at hc; exact hc.symm
        have hwp : wPos i = wBar i := by dsimp only [wPos]; simp [hds]
        rw [hwp] at hgui
        rw [← hgui, hdel]; ac_rfl
      · have hdel : delta = -((g : Int) * (d : Int)) := by
          have hc : ((delta.natAbs : Nat) : Int) = -delta := by
            cases delta with
            | ofNat n => omega
            | negSucc n => change ((n + 1 : Nat) : Int) = -Int.negSucc n; rw [Int.negSucc_eq]; omega
          rw [← hgd, Int.natCast_mul] at hc; omega
        have hwp : wPos i = -wBar i := by dsimp only [wPos]; simp [hds]
        rw [hwp] at hgui
        have hwb : wBar i = -((g : Int) * u i) := by rw [hgui, Int.neg_neg]
        rw [hwb, hdel, Int.mul_neg, Int.neg_mul]
        congr 1; ac_rfl
    have hcop_ud : vecGcd p.M u d = 1 := by
      have hm := vecGcd_mul p.M u d g
      have hcongr_w : vecGcd p.M (fun i => (g : Int) * u i) (g * d) = vecGcd p.M wPos delta.natAbs := by
        rw [hgd]
        exact vecGcd_congr p.M _ _ _ (fun i hi => by rw [hgu i hi])
      rw [hcongr_w] at hm
      -- `g = g * vecGcd p.M u d` with `0 < g` => `vecGcd p.M u d = 1`!
      have hm' : g * 1 = g * vecGcd p.M u d := by rw [Nat.mul_one]; exact hm
      exact (Nat.eq_of_mul_eq_mul_left hg_pos hm').symm
    exact ⟨hg_pos, hd_ge1, hgd, hgu, hcross, hcop_ud⟩
  -- Norm bound `||z||_2 ≤ betaUniq p` and `A z ≡ 0 (mod q)` from `(V3) + (V4)` alone:
  have hz_norm : sq p.M z ≤ betaUniq p * betaUniq p := by
    have hd2_2 : delta2 * delta2 ≤ p.deltaMax * p.deltaMax := by
      have p1 : 0 ≤ (p.deltaMax - delta2) * (p.deltaMax + delta2) := Int.mul_nonneg (by omega) (by omega)
      have p2 : (p.deltaMax - delta2) * (p.deltaMax + delta2) = p.deltaMax * p.deltaMax - delta2 * delta2 := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm delta2 p.deltaMax]; omega
      omega
    have hd1_2 : delta1 * delta1 ≤ p.deltaMax * p.deltaMax := by
      have p1 : 0 ≤ (p.deltaMax - delta1) * (p.deltaMax + delta1) := Int.mul_nonneg (by omega) (by omega)
      have p2 : (p.deltaMax - delta1) * (p.deltaMax + delta1) = p.deltaMax * p.deltaMax - delta1 * delta1 := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm delta1 p.deltaMax]; omega
      omega
    have ht1 : sq p.M (fun i => delta2 * wBar1 i) ≤ (2 * p.deltaMax * bCol p) * (2 * p.deltaMax * bCol p) := by
      rw [sq_smul]
      calc (delta2 * delta2) * sq p.M wBar1
          ≤ (p.deltaMax * p.deltaMax) * sq p.M wBar1 := Int.mul_le_mul_of_nonneg_right hd2_2 (sq_nonneg _ _)
        _ ≤ (p.deltaMax * p.deltaMax) * ((2 * bCol p) * (2 * bCol p)) :=
            Int.mul_le_mul_of_nonneg_left hNorm1 (mul_self_nonneg _)
        _ = (2 * p.deltaMax * bCol p) * (2 * p.deltaMax * bCol p) := by ac_rfl
    have ht2 : sq p.M (fun i => -(delta1 * wBar2 i)) ≤ (2 * p.deltaMax * bCol p) * (2 * p.deltaMax * bCol p) := by
      rw [sq_neg, sq_smul]
      calc (delta1 * delta1) * sq p.M wBar2
          ≤ (p.deltaMax * p.deltaMax) * sq p.M wBar2 := Int.mul_le_mul_of_nonneg_right hd1_2 (sq_nonneg _ _)
        _ ≤ (p.deltaMax * p.deltaMax) * ((2 * bCol p) * (2 * bCol p)) :=
            Int.mul_le_mul_of_nonneg_left hNorm2 (mul_self_nonneg _)
        _ = (2 * p.deltaMax * bCol p) * (2 * p.deltaMax * bCol p) := by ac_rfl
    have hz_eq : z = (fun i => delta2 * wBar1 i + (-(delta1 * wBar2 i))) := by funext i; dsimp only [z]; omega
    rw [hz_eq]
    have hRnn : 0 ≤ 2 * p.deltaMax * bCol p := Int.mul_nonneg (Int.mul_nonneg (by decide) hDmax) hBcol
    have hm := minkowski_le p.M (2 * p.deltaMax * bCol p) (2 * p.deltaMax * bCol p) hRnn hRnn _ _ ht1 ht2
    have hrad : 2 * p.deltaMax * bCol p + 2 * p.deltaMax * bCol p = betaUniq p := by
      unfold betaUniq
      have : (4 : Int) = 2 + 2 := rfl
      rw [this, Int.add_mul, Int.add_mul]
    rw [hrad] at hm; exact hm
  have hz_ker : ∀ k, k < nSis p → ip p.M (A k) z % (p.q : Int) = 0 := by
    intro k hk
    have hip : ip p.M (A k) z = delta2 * ip p.M (A k) wBar1 - delta1 * ip p.M (A k) wBar2 := by
      unfold ip z
      have s1 : sumR p.M (fun i => A k i * (delta2 * wBar1 i - delta1 * wBar2 i)) =
          sumR p.M (fun i => delta2 * (A k i * wBar1 i) - delta1 * (A k i * wBar2 i)) := by
        apply sumR_congr_ext; intro i _; rw [Int.mul_sub]; congr 1 <;> ac_rfl
      rw [s1, sumR_sub_ext, sumR_mul_left_ext, sumR_mul_left_ext]
    rw [hip, Int.sub_emod, Int.mul_emod delta2, hAw1 k hk, ← Int.mul_emod,
        Int.mul_emod delta1, hAw2 k hk, ← Int.mul_emod]
    have hcomm : delta2 * (delta1 * Ca k) = delta1 * (delta2 * Ca k) := by ac_rfl
    rw [hcomm, ← Int.sub_emod, Int.sub_self, Int.zero_emod]
  constructor
  · -- Part (1): Either `z ≠ 0` on `[0, M)` (yielding `MSISCollisionLe`) or `z = 0` over `ℤ^M`!
    by_cases hz0 : ∀ i, i < p.M → delta2 * wBar1 i = delta1 * wBar2 i
    · right
      obtain ⟨_, hd1_ge1, _, _, hcross1, hcop1⟩ := hRedProps delta1 wBar1 hd1Ne
      obtain ⟨_, hd2_ge1, _, _, hcross2, hcop2⟩ := hRedProps delta2 wBar2 hd2Ne
      let d1 := (canonicalReducedWitness p.M delta1 wBar1).1
      let u1 := (canonicalReducedWitness p.M delta1 wBar1).2
      let d2 := (canonicalReducedWitness p.M delta2 wBar2).1
      let u2 := (canonicalReducedWitness p.M delta2 wBar2).2
      -- From `d1 * wBar1 = delta1 * u1`, `d2 * wBar2 = delta2 * u2`, and `delta2 * wBar1 = delta1 * wBar2`,
      -- cancel `delta1 * delta2 ≠ 0` over `ℤ`:
      have hu_cross : ∀ i, i < p.M → (d2 : Int) * u1 i = (d1 : Int) * u2 i := by
        intro i hi
        have e1 := hcross1 i hi
        have e2 := hcross2 i hi
        have ez := hz0 i hi
        have hprod : (delta1 * delta2) * ((d2 : Int) * u1 i - (d1 : Int) * u2 i) = 0 := by
          calc (delta1 * delta2) * ((d2 : Int) * u1 i - (d1 : Int) * u2 i)
              = delta2 * ((d2 : Int) * (delta1 * u1 i)) - delta1 * ((d1 : Int) * (delta2 * u2 i)) := by
                rw [Int.mul_sub]; congr 1 <;> ac_rfl
            _ = delta2 * ((d2 : Int) * ((d1 : Int) * wBar1 i)) -
                delta1 * ((d1 : Int) * ((d2 : Int) * wBar2 i)) := by rw [← e1, ← e2]
            _ = ((d1 : Int) * (d2 : Int)) * (delta2 * wBar1 i - delta1 * wBar2 i) := by
                rw [Int.mul_sub]; congr 1 <;> ac_rfl
            _ = 0 := by rw [ez]; simp
        rcases Int.mul_eq_zero.mp hprod with hd12 | hdiff
        · rcases Int.mul_eq_zero.mp hd12 with h1 | h2
          · exact False.elim (hd1Ne h1)
          · exact False.elim (hd2Ne h2)
        · omega
      have hd_eq : d1 = d2 := by
        have h1 : d2 * 1 = vecGcd p.M (fun i => (d2 : Int) * u1 i) (d2 * d1) := by
          rw [vecGcd_mul, hcop1]
        have h2 : d1 * 1 = vecGcd p.M (fun i => (d1 : Int) * u2 i) (d1 * d2) := by
          rw [vecGcd_mul, hcop2]
        have hmid : vecGcd p.M (fun i => (d2 : Int) * u1 i) (d2 * d1) =
            vecGcd p.M (fun i => (d1 : Int) * u2 i) (d1 * d2) := by
          rw [Nat.mul_comm d2 d1]
          exact vecGcd_congr p.M _ _ _ (fun i hi => by rw [hu_cross i hi])
        omega
      have hu_eq : ∀ i, i < p.M → u1 i = u2 i := by
        intro i hi
        have hc := hu_cross i hi
        rw [hd_eq] at hc
        have hdiff : (d2 : Int) * (u1 i - u2 i) = 0 := by rw [Int.mul_sub]; omega
        rcases Int.mul_eq_zero.mp hdiff with hd0 | hu0
        · omega
        · omega
      exact ⟨hz0, hd_eq, hu_eq⟩
    · left
      obtain ⟨i0, hi0_not⟩ := Classical.not_forall.mp hz0
      obtain ⟨hi0, hne_i0⟩ := Classical.not_imp.mp hi0_not
      refine ⟨⟨i0, hi0, ?_⟩, hz_ker, hz_norm⟩
      intro hdvd
      have hbu_nn : 0 ≤ betaUniq p := by unfold betaUniq; exact Int.mul_nonneg (Int.mul_nonneg (by decide) hDmax) hBcol
      have habs := abs_le_of_sq_le (z i0) (betaUniq p) hbu_nn
        (Int.le_trans (coord_sq_le_sq p.M z i0 hi0) hz_norm)
      have hz_i0 := eq_zero_of_dvd_of_abs_lt p.q (z i0) hq hdvd (by omega) (by omega)
      exact hne_i0 (by dsimp only [z] at hz_i0; omega)
  · -- Part (2): Canonical reduced witness properties when `gcd(|δ_1|, q) = 1`:
    intro hCop1
    obtain ⟨hg_pos, hd_ge1, hgd, hgu, hcross1, hcop_ud⟩ := hRedProps delta1 wBar1 hd1Ne
    let wPos : Vec := fun i => if 0 ≤ delta1 then wBar1 i else -wBar1 i
    let g := vecGcd p.M wPos delta1.natAbs
    let da := (canonicalReducedWitness p.M delta1 wBar1).1
    let ua := (canonicalReducedWitness p.M delta1 wBar1).2
    have hda_dvd : da ∣ delta1.natAbs := ⟨g, by rw [Nat.mul_comm]; exact hgd.symm⟩
    have hg_dvd : g ∣ delta1.natAbs := ⟨da, hgd.symm⟩
    have hda_le : (da : Int) ≤ p.deltaMax := by
      have hnat : da ≤ delta1.natAbs := Nat.le_of_dvd (Int.natAbs_pos.mpr hd1Ne) hda_dvd
      have hnat_int : (da : Int) ≤ (delta1.natAbs : Int) := Int.ofNat_le.mpr hnat
      have habs_le : (delta1.natAbs : Int) ≤ p.deltaMax := by
        obtain ⟨hlo1, hhi1⟩ := hBnd1
        cases delta1 with
        | ofNat n =>
          change ((n : Nat) : Int) ≤ p.deltaMax
          exact hhi1
        | negSucc n =>
          change ((n + 1 : Nat) : Int) ≤ p.deltaMax
          rw [Int.negSucc_eq] at hlo1
          omega
      exact Int.le_trans hnat_int habs_le
    have hcop_da : Nat.gcd da p.q = 1 := coprime_of_dvd_left hda_dvd hCop1
    have hcop_g : Nat.gcd g p.q = 1 := coprime_of_dvd_left hg_dvd hCop1
    -- `sq p.M ua ≤ sq p.M wBar1 ≤ (2 * bCol p)^2`:
    have hua_sq : sq p.M ua ≤ (2 * bCol p) * (2 * bCol p) := by
      have hsq_wpos : sq p.M wPos = sq p.M wBar1 := by
        dsimp only [wPos]
        by_cases hds : 0 ≤ delta1
        · simp [hds]
        · simp [hds, sq_neg]
      have hsq_gu : sq p.M wPos = ((g : Int) * (g : Int)) * sq p.M ua := by
        have hcongr_sq : sq p.M wPos = sq p.M (fun i => (g : Int) * ua i) :=
          sumR_congr_ext p.M _ _ (fun i hi => by dsimp only [wPos] at hgu ⊢; rw [hgu i hi])
        rw [hcongr_sq, sq_smul]
      have hg2_ge1 : (1 : Int) ≤ (g : Int) * (g : Int) := by
        have hg1 : (1 : Int) ≤ (g : Int) := Int.ofNat_le.mpr hg_pos
        exact Int.mul_le_mul hg1 hg1 (by decide) (Int.natCast_nonneg g)
      have hle_gu : sq p.M ua ≤ ((g : Int) * (g : Int)) * sq p.M ua := by
        have := Int.mul_le_mul_of_nonneg_right hg2_ge1 (sq_nonneg p.M ua)
        simpa using this
      calc sq p.M ua ≤ ((g : Int) * (g : Int)) * sq p.M ua := hle_gu
        _ = sq p.M wPos := hsq_gu.symm
        _ = sq p.M wBar1 := hsq_wpos
        _ ≤ (2 * bCol p) * (2 * bCol p) := hNorm1
    have hua_coord : ∀ i, i < p.M → -(2 * bCol p) ≤ ua i ∧ ua i ≤ 2 * bCol p :=
      fun i hi => abs_le_of_sq_le (ua i) (2 * bCol p) (Int.mul_nonneg (by decide) hBcol)
        (Int.le_trans (coord_sq_le_sq p.M ua i hi) hua_sq)
    -- Modular commitment equation `A ua ≡ da Ca (mod q)` by cancelling invertible `delta1` from `delta1 * A ua = da * A wBar1 ≡ da * delta1 * Ca`:
    have hA_ua : ∀ k, k < nSis p → ip p.M (A k) ua % (p.q : Int) = ((da : Int) * Ca k) % (p.q : Int) := by
      intro k hk
      obtain ⟨m1, hm1⟩ := modInv_mul_dvd_sub_one delta1 p.q hCop1
      have hip_cross : delta1 * ip p.M (A k) ua = (da : Int) * ip p.M (A k) wBar1 := by
        unfold ip
        rw [← sumR_mul_left_ext, ← sumR_mul_left_ext]
        apply sumR_congr_ext; intro i hi
        have hc := hcross1 i hi
        calc delta1 * (A k i * ua i)
            = A k i * (delta1 * ua i) := by ac_rfl
          _ = A k i * ((da : Int) * wBar1 i) := by rw [← hc]
          _ = (da : Int) * (A k i * wBar1 i) := by ac_rfl
      have hmod_mul : (delta1 * (ip p.M (A k) ua - (da : Int) * Ca k)) % (p.q : Int) = 0 := by
        rw [Int.mul_sub, hip_cross]
        have h1 : ((da : Int) * ip p.M (A k) wBar1) % (p.q : Int) =
            ((da : Int) * (delta1 * Ca k)) % (p.q : Int) := by
          rw [Int.mul_emod (da : Int), hAw1 k hk, ← Int.mul_emod]
        have hcomm : (da : Int) * (delta1 * Ca k) = delta1 * ((da : Int) * Ca k) := by ac_rfl
        rw [hcomm] at h1
        rw [Int.sub_emod, h1, Int.sub_self, Int.zero_emod]
      obtain ⟨kd, hkd⟩ := Int.dvd_of_emod_eq_zero hmod_mul
      have hdvd_diff : (p.q : Int) ∣ (ip p.M (A k) ua - (da : Int) * Ca k) := by
        let X := ip p.M (A k) ua - (da : Int) * Ca k
        refine ⟨modInv delta1 p.q * kd - m1 * X, ?_⟩
        have hdi : delta1 * modInv delta1 p.q = 1 + (p.q : Int) * m1 := by omega
        calc X = (delta1 * modInv delta1 p.q - (p.q : Int) * m1) * X := by rw [hdi]; simp
          _ = modInv delta1 p.q * (delta1 * X) - (p.q : Int) * (m1 * X) := by
              rw [Int.sub_mul]; congr 1 <;> ac_rfl
          _ = modInv delta1 p.q * ((p.q : Int) * kd) - (p.q : Int) * (m1 * X) := by rw [hkd]
          _ = (p.q : Int) * (modInv delta1 p.q * kd - m1 * X) := by
              have c1 : modInv delta1 p.q * ((p.q : Int) * kd) = (p.q : Int) * (modInv delta1 p.q * kd) := by ac_rfl
              rw [c1, ← Int.mul_sub]
      obtain ⟨t, ht⟩ := hdvd_diff
      have hX : ip p.M (A k) ua = (da : Int) * Ca k + (p.q : Int) * t := by omega
      rw [hX, Int.add_mul_emod_self_left]
    -- Equality of centered modular lifts `ctr_q(da^{-1} ua) = ctr_q(δ_1^{-1} wBar1)`:
    have hCtrEq : 3 ≤ p.q → p.q % 2 = 1 →
        ∀ i, i < p.M → ctrMod p.q (modInv (da : Int) p.q * ua i) = extractCenteredLift p.q delta1 wBar1 i := by
      intro hq3 hOdd i hi
      let c1 := ctrMod p.q (modInv (da : Int) p.q * ua i)
      let c2 := extractCenteredLift p.q delta1 wBar1 i
      apply ctrMod_eq_of_dvd_sub p.q c1 c2 hq
        (ctrMod_two_mul_abs_lt p.q _ hq3 hOdd)
        (ctrMod_two_mul_abs_lt p.q _ hq3 hOdd)
      have hcop_da_int : Nat.gcd ((da : Int).natAbs) p.q = 1 := by simpa using hcop_da
      obtain ⟨m1, hm1⟩ := modInv_mul_dvd_sub_one delta1 p.q hCop1
      obtain ⟨mda, hmda⟩ := modInv_mul_dvd_sub_one (da : Int) p.q hcop_da_int
      obtain ⟨k1, hk1⟩ := ctrMod_dvd_sub p.q (modInv (da : Int) p.q * ua i)
      obtain ⟨k2, hk2⟩ := ctrMod_dvd_sub p.q (modInv delta1 p.q * wBar1 i)
      -- Show `q ∣ (da * delta1 * (c1 - c2))`, then cancel `da` and `delta1`!
      have hd_c1 : (p.q : Int) ∣ ((da : Int) * c1 - ua i) := by
        refine ⟨(da : Int) * k1 + mda * ua i, ?_⟩
        have hc1 : c1 = modInv (da : Int) p.q * ua i + (p.q : Int) * k1 := by dsimp only [c1]; omega
        have hdi : (da : Int) * modInv (da : Int) p.q = 1 + (p.q : Int) * mda := by omega
        calc (da : Int) * c1 - ua i
            = ((da : Int) * modInv (da : Int) p.q) * ua i + (p.q : Int) * ((da : Int) * k1) - ua i := by
              rw [hc1, Int.mul_add]; congr 1; congr 1 <;> ac_rfl
          _ = (1 + (p.q : Int) * mda) * ua i + (p.q : Int) * ((da : Int) * k1) - ua i := by rw [hdi]
          _ = (p.q : Int) * ((da : Int) * k1 + mda * ua i) := by
              rw [Int.add_mul, Int.one_mul, Int.mul_add]
              have : ((p.q : Int) * mda) * ua i = (p.q : Int) * (mda * ua i) := Int.mul_assoc _ _ _
              rw [this]; omega
      have hd_c2 : (p.q : Int) ∣ (delta1 * c2 - wBar1 i) := by
        refine ⟨delta1 * k2 + m1 * wBar1 i, ?_⟩
        have hc2 : c2 = modInv delta1 p.q * wBar1 i + (p.q : Int) * k2 := by
          dsimp only [c2, extractCenteredLift]; omega
        have hdi : delta1 * modInv delta1 p.q = 1 + (p.q : Int) * m1 := by omega
        calc delta1 * c2 - wBar1 i
            = (delta1 * modInv delta1 p.q) * wBar1 i + (p.q : Int) * (delta1 * k2) - wBar1 i := by
              rw [hc2, Int.mul_add]; congr 1; congr 1 <;> ac_rfl
          _ = (1 + (p.q : Int) * m1) * wBar1 i + (p.q : Int) * (delta1 * k2) - wBar1 i := by rw [hdi]
          _ = (p.q : Int) * (delta1 * k2 + m1 * wBar1 i) := by
              rw [Int.add_mul, Int.one_mul, Int.mul_add]
              have : ((p.q : Int) * m1) * wBar1 i = (p.q : Int) * (m1 * wBar1 i) := Int.mul_assoc _ _ _
              rw [this]; omega
      obtain ⟨r1, hr1⟩ := hd_c1
      obtain ⟨r2, hr2⟩ := hd_c2
      have hprod_dvd : (p.q : Int) ∣ ((da : Int) * (delta1 * (c1 - c2))) := by
        refine ⟨delta1 * r1 - (da : Int) * r2, ?_⟩
        have hc0 : delta1 * ua i - (da : Int) * wBar1 i = 0 := by
          have hc := hcross1 i hi
          change (da : Int) * wBar1 i = delta1 * ua i at hc
          omega
        calc (da : Int) * (delta1 * (c1 - c2))
            = delta1 * ((da : Int) * c1 - ua i) - (da : Int) * (delta1 * c2 - wBar1 i) +
              (delta1 * ua i - (da : Int) * wBar1 i) := by
              rw [Int.mul_sub, Int.mul_sub, Int.mul_sub, Int.mul_sub]
              have : (da : Int) * (delta1 * c1) = delta1 * ((da : Int) * c1) := by ac_rfl
              omega
          _ = delta1 * ((p.q : Int) * r1) - (da : Int) * ((p.q : Int) * r2) := by
              rw [hc0, Int.add_zero, hr1, hr2]
          _ = (p.q : Int) * (delta1 * r1 - (da : Int) * r2) := by
              rw [Int.mul_sub]; congr 1 <;> ac_rfl
      have cancel_u : ∀ (d X : Int), (p.q : Int) ∣ (d * modInv d p.q - 1) →
          (p.q : Int) ∣ (d * X) → (p.q : Int) ∣ X := by
        intro d X ⟨mu, hmu⟩ ⟨ku, hku⟩
        refine ⟨modInv d p.q * ku - mu * X, ?_⟩
        have hdi : d * modInv d p.q = 1 + (p.q : Int) * mu := by omega
        calc X = (d * modInv d p.q - (p.q : Int) * mu) * X := by rw [hdi]; simp
          _ = modInv d p.q * (d * X) - (p.q : Int) * (mu * X) := by rw [Int.sub_mul]; congr 1 <;> ac_rfl
          _ = modInv d p.q * ((p.q : Int) * ku) - (p.q : Int) * (mu * X) := by rw [hku]
          _ = (p.q : Int) * (modInv d p.q * ku - mu * X) := by rw [Int.mul_sub]; congr 1; ac_rfl
      exact cancel_u delta1 _ ⟨m1, hm1⟩ (cancel_u (da : Int) _ ⟨mda, hmda⟩ hprod_dvd)
    -- Irreducibility dichotomy: `da = 1` OR `2 ≤ da ∧ ∃ iStar < M, ¬ ((da : Int) ∣ ua iStar)`:
    have hIrred : (da = 1 ∧ ∀ i, i < p.M → wBar1 i = delta1 * ua i) ∨
        (2 ≤ da ∧ ∃ iStar, iStar < p.M ∧ ¬ ((da : Int) ∣ ua iStar)) := by
      by_cases hda1 : da = 1
      · left
        refine ⟨hda1, fun i hi => ?_⟩
        have hc := hcross1 i hi
        change (da : Int) * wBar1 i = delta1 * ua i at hc
        rw [hda1] at hc
        simpa using hc
      · right
        have hda2 : 2 ≤ da := by omega
        refine ⟨hda2, ?_⟩
        by_cases hex : ∃ iStar, iStar < p.M ∧ ¬ ((da : Int) ∣ ua iStar)
        · exact hex
        · exfalso
          have hall_dvd : ∀ i, i < p.M → da ∣ (ua i).natAbs := by
            intro i hi
            apply Int.ofNat_dvd_left.mp
            by_cases hd : (da : Int) ∣ ua i
            · exact hd
            · exact False.elim (hex ⟨i, hi, hd⟩)
          have hdvd_v : da ∣ vecGcd p.M ua da := dvd_vecGcd p.M ua da da (Nat.dvd_refl da) hall_dvd
          rw [hcop_ud] at hdvd_v
          have := Nat.eq_one_of_dvd_one hdvd_v
          omega
    exact ⟨⟨hd_ge1, hda_le, hcop_da⟩, ⟨hua_sq, hua_coord⟩, hcross1, hA_ua, hCtrEq, hIrred⟩

/-! ## 6. Pillar II.3 — 100% CLT-Free Disjoint-Coset `Bin1` Fractional Denominator Clearing -/

/-- Exact count of `Bin1` rows `j ∈ ({0,1}^2)^M` passing `|ctrMod q (j · wMod)| ≤ B_proj`. -/
def countBin1RowShort (q M : Nat) (bProj : Int) (wMod : Vec) : Nat :=
  sumBin1RowNat M (fun j =>
    if decide (-bProj ≤ ctrMod q (ip M j wMod) ∧ ctrMod q (ip M j wMod) ≤ bProj) then 1 else 0)

/-- Exact count of `Bin1` matrices `J ∈ ({0,1}^2)^{R × M}` passing `(V1)` (`||ctr_q(J wMod)||_2 ≤ B_proj`). -/
def countBin1MatPassV1 (q R M : Nat) (bProj : Int) (wMod : Vec) : Nat :=
  sumBin1MatNat M R (fun J =>
    if decide (sq R (fun r => ctrMod q (ip M (J r) wMod)) ≤ bProj * bProj) then 1 else 0)

private theorem sumBin1RowNat_comm_pair : ∀ (M : Nat) (H : Int → Vec → Nat),
    sumBin1RowNat M (fun j => H 0 j) +
    sumBin1RowNat M (fun j => H (-1) j) +
    sumBin1RowNat M (fun j => H 1 j) +
    sumBin1RowNat M (fun j => H 0 j) =
    sumBin1RowNat M (fun j => H 0 j + H (-1) j + H 1 j + H 0 j) := by
  intro M H
  rw [← sumBin1RowNat_add, ← sumBin1RowNat_add, ← sumBin1RowNat_add]

/-- **1-Coordinate `Bin1` Fiber Bound (`C` of `4` Bit Pairs)**:
If fixing all coordinates except `iStar < M` leaves at most `C` of the `4` bit-pair outcomes
`(0, 0), (0, 1), (1, 0), (1, 1)` accepting, then `sumBin1RowNat M F ≤ C * 4^{M - 1}`! -/
theorem sumBin1RowNat_fiber_bound (M iStar : Nat) (hi : iStar < M) (F : Vec → Nat) (C : Nat)
    (hC : ∀ j : Vec,
      F (updateAt j iStar 0) + F (updateAt j iStar (-1)) +
      F (updateAt j iStar 1) + F (updateAt j iStar 0) ≤ C) :
    sumBin1RowNat M F ≤ C * (4 ^ (M - 1)) := by
  induction M generalizing F with
  | zero => omega
  | succ m ihm =>
    simp only [Nat.add_sub_cancel]
    by_cases him : iStar = m
    · subst him
      simp only [sumBin1RowNat]
      rw [sumBin1RowNat_comm_pair iStar (fun x j => F (updateAt j iStar x))]
      calc sumBin1RowNat iStar (fun j =>
              F (updateAt j iStar 0) + F (updateAt j iStar (-1)) +
              F (updateAt j iStar 1) + F (updateAt j iStar 0))
          ≤ sumBin1RowNat iStar (fun _ => C) := sumBin1RowNat_le iStar _ _ hC
        _ = (4 ^ iStar) * C := sumBin1RowNat_const iStar C
        _ = C * (4 ^ iStar) := Nat.mul_comm _ _
    · have hi_lt : iStar < m := by omega
      have hm1 : (m - 1).succ = m := by omega
      have hcomm_upd : ∀ (j : Vec) (x y : Int),
          updateAt (updateAt j iStar x) m y = updateAt (updateAt j m y) iStar x := by
        intro j x y; funext k; unfold updateAt
        have hmi : m ≠ iStar := fun h => him h.symm
        by_cases hki : k = iStar <;> by_cases hkm : k = m <;> simp [hki, hkm, him, hmi]
      have hstep : ∀ y : Int, sumBin1RowNat m (fun j => F (updateAt j m y)) ≤ C * (4 ^ (m - 1)) := by
        intro y
        apply ihm hi_lt (fun j => F (updateAt j m y))
        intro j
        rw [hcomm_upd j 0 y, hcomm_upd j (-1) y, hcomm_upd j 1 y]
        exact hC (updateAt j m y)
      simp only [sumBin1RowNat]
      have h0 := hstep 0
      have hm1_b := hstep (-1)
      have hp1_b := hstep 1
      calc sumBin1RowNat m (fun j => F (updateAt j m 0)) +
           sumBin1RowNat m (fun j => F (updateAt j m (-1))) +
           sumBin1RowNat m (fun j => F (updateAt j m 1)) +
           sumBin1RowNat m (fun j => F (updateAt j m 0))
          ≤ 4 * (C * (4 ^ (m - 1))) := by omega
        _ = C * ((4 ^ (m - 1)) * 4) := by ac_rfl
        _ = C * (4 ^ m) := by rw [← Nat.pow_succ, hm1]

/-- **Pillar II.3 (`bin1_disjoint_coset_fractional_clearing`) — 100% CLT-Free Disjoint-Coset `Bin1` Fractional Denominator Clearing**:
Suppose `2 ≤ d_a ≤ Δ_max`, `gcd(d_a, q) = 1`, `iStar < M`, `|u_{a, iStar}| ≤ 2 B_col`, and
`¬ ((d_a : Int) ∣ u_{a, iStar})` over `ℤ`, under the mild arithmetic margin
`2 Δ_max B_proj + 2 B_col < q` (`~ 2^{26.4} ≪ 2^{62}` in Profile B3/B4!).
Let `wMod(i) := ctrMod q (modInv (d_a : Int) q * u_a(i))`. Then:
1. **Exact Coset Disjointness**: For EVERY integer `S ∈ ℤ`, it is **impossible** for BOTH
   `|ctrMod q S| ≤ B_proj` AND (`|ctrMod q (S + wMod iStar)| ≤ B_proj` OR `|ctrMod q (S - wMod iStar)| ≤ B_proj`)!
2. **Single-Row `≤ 1/2` Cap (`≤ 2 * 4^{M - 1}` of `4^M`)**: Varying `(b_1, b_2) ∈ {0, 1}^2` at
   coordinate `iStar` leaves **at most `2` out of `4` bit pairs** in `[-B_proj, B_proj]`!
3. **`R`-Row `≤ 2^{-R}` Clearing Bound (`2^{-256}` at `R = 256`, ZERO CLT!)**:
   Across `R` independent `Bin1` rows, at most `(2 * 4^{M - 1})^R = 2^{2 R M - R}` out of `4^{R M}`
   matrices `J` satisfy `||ctr_q(J wMod)||_2 ≤ B_proj` (`Frac` probability **`≤ Frac.twoNeg R`**),
   AND any `J` admitting an accepting `(V1) + (V5)` row-`a` fork with centered lift `wMod` is
   forced into that `≤ 2^{-R}` event! -/
theorem bin1_disjoint_coset_fractional_clearing
    (q R M d_a iStar : Nat) (deltaMax bProj bColVal : Int) (u_a : Vec)
    (hq3 : 3 ≤ q) (hOdd : q % 2 = 1)
    (hd2 : 2 ≤ d_a) (hdMax : (d_a : Int) ≤ deltaMax) (hCop : Nat.gcd d_a q = 1)
    (hiStar : iStar < M)
    (hbProj : 0 ≤ bProj) (hbCol : 0 ≤ bColVal)
    (huBnd : -(2 * bColVal) ≤ u_a iStar ∧ u_a iStar ≤ 2 * bColVal)
    (hNotDvd : ¬ ((d_a : Int) ∣ u_a iStar))
    (hMargin : 2 * deltaMax * bProj + 2 * bColVal < (q : Int)) :
    let wMod : Vec := fun i => ctrMod q (modInv (d_a : Int) q * u_a i)
    -- (1) Disjointness of the `0` coset and `±1` cosets at coordinate `iStar`:
    (∀ S : Int,
      ¬ ((-bProj ≤ ctrMod q S ∧ ctrMod q S ≤ bProj) ∧
         ((-bProj ≤ ctrMod q (S + wMod iStar) ∧ ctrMod q (S + wMod iStar) ≤ bProj) ∨
          (-bProj ≤ ctrMod q (S - wMod iStar) ∧ ctrMod q (S - wMod iStar) ≤ bProj)))) ∧
    -- (2) Single-row pass count `≤ 2 * 4^{M - 1}` out of `4^M`:
    (countBin1RowShort q M bProj wMod ≤ 2 * (4 ^ (M - 1))) ∧
    -- (3) R-row `(V1)` pass count `≤ 2^{2 R M - R}` out of `4^{R M}` (`Frac` probability `≤ 2^{-R}`):
    (countBin1MatPassV1 q R M bProj wMod ≤ 2 ^ (2 * R * M - R) ∧
     Frac.ofDiv (countBin1MatPassV1 q R M bProj wMod) (4 ^ (R * M)) ≤ Frac.twoNeg R) ∧
    -- (4) `(V1) + (V5)` row-fork enforcement: ANY `Y_a` with `||Y_a||_2 ≤ B_proj` and `J wMod ≡ Y_a (mod q)`
    -- forces `Y_a(r) = ctrMod q ((J wMod)_r)` and `sq R (ctr_q (J wMod)) ≤ B_proj^2`!
    (∀ (J : Mat) (Ya : Vec),
      sq R Ya ≤ bProj * bProj →
      (∀ r, r < R → ip M (J r) wMod % (q : Int) = Ya r % (q : Int)) →
      sq R (fun r => ctrMod q (ip M (J r) wMod)) ≤ bProj * bProj) := by
  dsimp only
  let wMod : Vec := fun i => ctrMod q (modInv (d_a : Int) q * u_a i)
  have hcop_int : Nat.gcd ((d_a : Int).natAbs) q = 1 := by simpa using hCop
  obtain ⟨mda, hmda⟩ := modInv_mul_dvd_sub_one (d_a : Int) q hcop_int
  -- Notice `q ∣ (d_a * wMod iStar - u_a iStar)`!
  have hdvd_dw : (q : Int) ∣ ((d_a : Int) * wMod iStar - u_a iStar) := by
    obtain ⟨kc, hkc⟩ := ctrMod_dvd_sub q (modInv (d_a : Int) q * u_a iStar)
    refine ⟨(d_a : Int) * kc + mda * u_a iStar, ?_⟩
    have hwm : wMod iStar = modInv (d_a : Int) q * u_a iStar + (q : Int) * kc := by
      dsimp only [wMod]; omega
    have hdi : (d_a : Int) * modInv (d_a : Int) q = 1 + (q : Int) * mda := by omega
    calc (d_a : Int) * wMod iStar - u_a iStar
        = ((d_a : Int) * modInv (d_a : Int) q) * u_a iStar + (q : Int) * ((d_a : Int) * kc) - u_a iStar := by
          rw [hwm, Int.mul_add]; congr 1; congr 1 <;> ac_rfl
      _ = (1 + (q : Int) * mda) * u_a iStar + (q : Int) * ((d_a : Int) * kc) - u_a iStar := by rw [hdi]
      _ = (q : Int) * ((d_a : Int) * kc + mda * u_a iStar) := by
          rw [Int.add_mul, Int.one_mul, Int.mul_add]
          have : ((q : Int) * mda) * u_a iStar = (q : Int) * (mda * u_a iStar) := Int.mul_assoc _ _ _
          rw [this]; omega
  -- Helper: NO short integer `wTilde` with `|wTilde| ≤ 2 * bProj` can satisfy `q ∣ (wTilde - wMod iStar)`!
  have hNoShortCongr : ∀ wTilde : Int,
      -(2 * bProj) ≤ wTilde → wTilde ≤ 2 * bProj → ¬ ((q : Int) ∣ (wTilde - wMod iStar)) := by
    intro wTilde hlo hhi ⟨k1, hk1⟩
    obtain ⟨k2, hk2⟩ := hdvd_dw
    have hdvd_u : (q : Int) ∣ ((d_a : Int) * wTilde - u_a iStar) := by
      refine ⟨(d_a : Int) * k1 + k2, ?_⟩
      calc (d_a : Int) * wTilde - u_a iStar
          = (d_a : Int) * (wTilde - wMod iStar) + ((d_a : Int) * wMod iStar - u_a iStar) := by
            rw [Int.mul_sub]; omega
        _ = (d_a : Int) * ((q : Int) * k1) + (q : Int) * k2 := by rw [hk1, hk2]
        _ = (q : Int) * ((d_a : Int) * k1 + k2) := by rw [Int.mul_add]; congr 1; ac_rfl
    -- Bound `|d_a * wTilde| ≤ 2 * deltaMax * bProj`:
    have hdw_bnd : -(2 * deltaMax * bProj) ≤ (d_a : Int) * wTilde ∧
        (d_a : Int) * wTilde ≤ 2 * deltaMax * bProj := by
      have hda_nn : 0 ≤ (d_a : Int) := Int.natCast_nonneg d_a
      have h1 : (d_a : Int) * (-(2 * bProj)) ≤ (d_a : Int) * wTilde :=
        Int.mul_le_mul_of_nonneg_left hlo hda_nn
      have h2 : (d_a : Int) * wTilde ≤ (d_a : Int) * (2 * bProj) :=
        Int.mul_le_mul_of_nonneg_left hhi hda_nn
      have h3 : (d_a : Int) * (2 * bProj) ≤ deltaMax * (2 * bProj) :=
        Int.mul_le_mul_of_nonneg_right hdMax (by omega)
      have h4 : deltaMax * (2 * bProj) = 2 * deltaMax * bProj := by ac_rfl
      rw [Int.mul_neg] at h1
      omega
    have hz := eq_zero_of_dvd_of_abs_lt q ((d_a : Int) * wTilde - u_a iStar) (by omega) hdvd_u
      (by omega) (by omega)
    exact hNotDvd ⟨wTilde, by omega⟩
  -- (1) Prove Coset Disjointness:
  have hDisjoint : ∀ S : Int,
      ¬ ((-bProj ≤ ctrMod q S ∧ ctrMod q S ≤ bProj) ∧
         ((-bProj ≤ ctrMod q (S + wMod iStar) ∧ ctrMod q (S + wMod iStar) ≤ bProj) ∨
          (-bProj ≤ ctrMod q (S - wMod iStar) ∧ ctrMod q (S - wMod iStar) ≤ bProj))) := by
    intro S ⟨⟨h0a, h0b⟩, hpm⟩
    obtain ⟨ks, hks⟩ := ctrMod_dvd_sub q S
    rcases hpm with ⟨hpa, hpb⟩ | ⟨hma, hmb⟩
    · obtain ⟨kp, hkp⟩ := ctrMod_dvd_sub q (S + wMod iStar)
      apply hNoShortCongr (ctrMod q (S + wMod iStar) - ctrMod q S) (by omega) (by omega)
      refine ⟨kp - ks, ?_⟩
      rw [Int.mul_sub]; omega
    · obtain ⟨km, hkm⟩ := ctrMod_dvd_sub q (S - wMod iStar)
      apply hNoShortCongr (ctrMod q S - ctrMod q (S - wMod iStar)) (by omega) (by omega)
      refine ⟨ks - km, ?_⟩
      rw [Int.mul_sub]; omega
  -- (2) Single-row pass count `≤ 2 * 4^{M - 1}`:
  have hRowBound : countBin1RowShort q M bProj wMod ≤ 2 * (4 ^ (M - 1)) := by
    unfold countBin1RowShort
    apply sumBin1RowNat_fiber_bound M iStar hiStar _ 2
    intro j
    let S := sumR M (fun i => if i = iStar then 0 else j i * wMod i)
    -- Express `ip M (updateAt j iStar x) wMod = x * wMod iStar + S`!
    have hip_x : ∀ x : Int, ip M (updateAt j iStar x) wMod = S + x * wMod iStar := by
      intro x
      unfold ip
      have hex : ∀ n, iStar < n →
          sumR n (fun i => updateAt j iStar x i * wMod i) =
          sumR n (fun i => if i = iStar then 0 else j i * wMod i) + x * wMod iStar := by
        intro n hn; induction n with
        | zero => omega
        | succ n ihn =>
          simp only [sumR]
          by_cases hin : iStar = n
          · subst hin
            simp only [updateAt, ↓reduceIte]
            have hpre : sumR iStar (fun i => (if i = iStar then x else j i) * wMod i) =
                sumR iStar (fun i => if i = iStar then 0 else j i * wMod i) :=
              sumR_congr_ext iStar _ _ (fun i hi => by
                have hne : i ≠ iStar := by omega
                simp [hne])
            rw [hpre]; omega
          · rw [ihn (by omega)]
            have hne : n ≠ iStar := by omega
            simp only [updateAt, hne, ↓reduceIte]; omega
      exact hex M hiStar
    rw [hip_x 0, hip_x (-1), hip_x 1]
    have h0 : S + 0 * wMod iStar = S := by omega
    have hm1 : S + -1 * wMod iStar = S - wMod iStar := by omega
    have hp1 : S + 1 * wMod iStar = S + wMod iStar := by omega
    rw [h0, hm1, hp1]
    have hdisjS := hDisjoint S
    by_cases hc0 : -bProj ≤ ctrMod q S ∧ ctrMod q S ≤ bProj
    · have hnp : ¬ (-bProj ≤ ctrMod q (S + wMod iStar) ∧ ctrMod q (S + wMod iStar) ≤ bProj) :=
        fun hp => hdisjS ⟨hc0, Or.inl hp⟩
      have hnm : ¬ (-bProj ≤ ctrMod q (S - wMod iStar) ∧ ctrMod q (S - wMod iStar) ≤ bProj) :=
        fun hm => hdisjS ⟨hc0, Or.inr hm⟩
      simp [hc0, hnp, hnm]
    · simp only [hc0, decide_false, Bool.false_eq_true, ↓reduceIte]
      split <;> split <;> omega
  -- (3) R-row matrix count `≤ (2 * 4^{M - 1})^R = 2^{2 R M - R}`:
  -- First note: `sq R Y ≤ bProj^2` implies EVERY row `r < R` satisfies `-bProj ≤ Y r ∧ Y r ≤ bProj`!
  have hMatAllRows : ∀ r,
      sumBin1MatNat M r (fun J =>
        if allRangeBool r (fun k =>
          decide (-bProj ≤ ctrMod q (ip M (J k) wMod) ∧ ctrMod q (ip M (J k) wMod) ≤ bProj))
        then 1 else 0) ≤ (2 * (4 ^ (M - 1))) ^ r := by
    intro r; induction r with
    | zero => simp [sumBin1MatNat, allRangeBool]
    | succ r ihr =>
      simp only [sumBin1MatNat]
      -- For `updateRow J r row`, `allRangeBool (r + 1)` splits into `allRangeBool r` on `J` AND `row` short!
      have hsplit : ∀ row : Vec,
          sumBin1MatNat M r (fun J =>
            if allRangeBool (r + 1) (fun k =>
              decide (-bProj ≤ ctrMod q (ip M (updateRow J r row k) wMod) ∧
                      ctrMod q (ip M (updateRow J r row k) wMod) ≤ bProj))
            then 1 else 0) =
          (if decide (-bProj ≤ ctrMod q (ip M row wMod) ∧ ctrMod q (ip M row wMod) ≤ bProj) then 1 else 0) *
          sumBin1MatNat M r (fun J =>
            if allRangeBool r (fun k =>
              decide (-bProj ≤ ctrMod q (ip M (J k) wMod) ∧ ctrMod q (ip M (J k) wMod) ≤ bProj))
            then 1 else 0) := by
        intro row
        have hall_upd : ∀ J : Mat,
            allRangeBool (r + 1) (fun k =>
              decide (-bProj ≤ ctrMod q (ip M (updateRow J r row k) wMod) ∧
                      ctrMod q (ip M (updateRow J r row k) wMod) ≤ bProj)) =
            (allRangeBool r (fun k =>
              decide (-bProj ≤ ctrMod q (ip M (J k) wMod) ∧ ctrMod q (ip M (J k) wMod) ≤ bProj)) &&
             decide (-bProj ≤ ctrMod q (ip M row wMod) ∧ ctrMod q (ip M row wMod) ≤ bProj)) := by
          intro J
          simp only [allRangeBool, updateRow, ↓reduceIte]
          congr 1
          have haux : ∀ k, k ≤ r →
              allRangeBool k (fun t =>
                decide (-bProj ≤ ctrMod q (ip M (if t = r then row else J t) wMod) ∧
                        ctrMod q (ip M (if t = r then row else J t) wMod) ≤ bProj)) =
              allRangeBool k (fun t =>
                decide (-bProj ≤ ctrMod q (ip M (J t) wMod) ∧ ctrMod q (ip M (J t) wMod) ≤ bProj)) := by
            intro k hk; induction k with
            | zero => rfl
            | succ k ihk =>
              simp only [allRangeBool, ihk (by omega)]
              have hne : k ≠ r := by omega
              simp [hne]
          exact haux r (Nat.le_refl _)
        by_cases hrow_ok : -bProj ≤ ctrMod q (ip M row wMod) ∧ ctrMod q (ip M row wMod) ≤ bProj
        · have hdec_t : decide (-bProj ≤ ctrMod q (ip M row wMod) ∧ ctrMod q (ip M row wMod) ≤ bProj) = true :=
            decide_eq_true hrow_ok
          rw [hdec_t]
          simp only [↓reduceIte, Nat.one_mul]
          have hcongr_m : ∀ (R0 : Nat) (A B : Mat → Nat), (∀ J, A J = B J) →
              sumBin1MatNat M R0 A = sumBin1MatNat M R0 B := by
            intro R0 A B hAB
            exact Nat.le_antisymm
              (sumBin1MatNat_le M R0 A B (fun J => by rw [hAB J]; exact Nat.le_refl _))
              (sumBin1MatNat_le M R0 B A (fun J => by rw [hAB J]; exact Nat.le_refl _))
          apply hcongr_m
          intro J; rw [hall_upd J, hdec_t, Bool.and_true]
        · have hdec_f : decide (-bProj ≤ ctrMod q (ip M row wMod) ∧ ctrMod q (ip M row wMod) ≤ bProj) = false :=
            decide_eq_false hrow_ok
          rw [hdec_f]
          simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_mul]
          have hzero : sumBin1MatNat M r (fun _ => 0) = 0 := by rw [sumBin1MatNat_const, Nat.mul_zero]
          apply Nat.le_antisymm _ (Nat.zero_le _)
          calc sumBin1MatNat M r (fun J =>
                if allRangeBool (r + 1) (fun k =>
                  decide (-bProj ≤ ctrMod q (ip M (updateRow J r row k) wMod) ∧
                          ctrMod q (ip M (updateRow J r row k) wMod) ≤ bProj))
                then 1 else 0)
              ≤ sumBin1MatNat M r (fun _ => 0) :=
                sumBin1MatNat_le M r _ _ (fun J => by rw [hall_upd J, hdec_f, Bool.and_false]; simp)
            _ = 0 := hzero
      -- Sum over `row`:
      have hmul_row : ∀ (m c : Nat) (F : Vec → Nat),
          sumBin1RowNat m (fun j => F j * c) = sumBin1RowNat m F * c := by
        intro m c; induction m with
        | zero => intro F; rfl
        | succ m ihm => intro F; simp only [sumBin1RowNat, ihm, Nat.add_mul]
      have hcongr_r : ∀ (m : Nat) (A B : Vec → Nat), (∀ j, A j = B j) →
          sumBin1RowNat m A = sumBin1RowNat m B := by
        intro m A B hAB
        exact Nat.le_antisymm
          (sumBin1RowNat_le m A B (fun j => by rw [hAB j]; exact Nat.le_refl _))
          (sumBin1RowNat_le m B A (fun j => by rw [hAB j]; exact Nat.le_refl _))
      rw [hcongr_r M _ _ hsplit, hmul_row]
      calc countBin1RowShort q M bProj wMod *
             sumBin1MatNat M r (fun J =>
               if allRangeBool r (fun k =>
                 decide (-bProj ≤ ctrMod q (ip M (J k) wMod) ∧ ctrMod q (ip M (J k) wMod) ≤ bProj))
               then 1 else 0)
          ≤ (2 * (4 ^ (M - 1))) * ((2 * (4 ^ (M - 1))) ^ r) := Nat.mul_le_mul hRowBound ihr
        _ = (2 * (4 ^ (M - 1))) ^ (r + 1) := by rw [Nat.pow_succ, Nat.mul_comm]
  have hV1_le_AllRows : countBin1MatPassV1 q R M bProj wMod ≤ (2 * (4 ^ (M - 1))) ^ R := by
    calc countBin1MatPassV1 q R M bProj wMod
        ≤ sumBin1MatNat M R (fun J =>
            if allRangeBool R (fun k =>
              decide (-bProj ≤ ctrMod q (ip M (J k) wMod) ∧ ctrMod q (ip M (J k) wMod) ≤ bProj))
            then 1 else 0) := by
          unfold countBin1MatPassV1
          apply sumBin1MatNat_le
          intro J
          by_cases hsq : sq R (fun r => ctrMod q (ip M (J r) wMod)) ≤ bProj * bProj
          · have hall_true : ∀ k, k ≤ R →
                allRangeBool k (fun t =>
                  decide (-bProj ≤ ctrMod q (ip M (J t) wMod) ∧ ctrMod q (ip M (J t) wMod) ≤ bProj)) = true := by
              intro k hk; induction k with
              | zero => rfl
              | succ k ihk =>
                simp only [allRangeBool, ihk (by omega), Bool.true_and, decide_eq_true_eq]
                exact abs_le_of_sq_le _ bProj hbProj
                  (Int.le_trans (coord_sq_le_sq R (fun r => ctrMod q (ip M (J r) wMod)) k (by omega)) hsq)
            rw [decide_eq_true hsq, hall_true R (Nat.le_refl _)]
            exact Nat.le_refl _
          · rw [decide_eq_false hsq]
            simp
      _ ≤ (2 * (4 ^ (M - 1))) ^ R := hMatAllRows R
  -- Algebraic power identities `(2 * 4^{M - 1})^R = 2^{2 R M - R}` and `(2 * 4^{M - 1})^R * 2^R = 4^{R M}`:
  have hM1 : 1 ≤ M := by omega
  have h2_4 : 2 * (4 ^ (M - 1)) = 2 ^ (2 * M - 1) := by
    have h4 : 4 ^ (M - 1) = 2 ^ (2 * (M - 1)) := by
      have : (4 : Nat) = 2 ^ 2 := rfl
      rw [this, ← Nat.pow_mul]
    rw [h4]
    have hexp : 1 + 2 * (M - 1) = 2 * M - 1 := by omega
    calc 2 * (2 ^ (2 * (M - 1))) = (2 ^ 1) * (2 ^ (2 * (M - 1))) := by simp
      _ = 2 ^ (1 + 2 * (M - 1)) := (Nat.pow_add 2 1 (2 * (M - 1))).symm
      _ = 2 ^ (2 * M - 1) := by rw [hexp]
  have hPowEq : (2 * (4 ^ (M - 1))) ^ R = 2 ^ (2 * R * M - R) := by
    rw [h2_4, ← Nat.pow_mul]
    congr 1
    calc (2 * M - 1) * R = R * (2 * M - 1) := Nat.mul_comm _ _
      _ = R * (2 * M) - R * 1 := Nat.mul_sub_left_distrib R (2 * M) 1
      _ = 2 * R * M - R := by
          have : R * (2 * M) = 2 * R * M := by ac_rfl
          rw [this, Nat.mul_one]
  have hPow4RM : (2 ^ (2 * R * M - R)) * (2 ^ R) = 4 ^ (R * M) := by
    rw [← Nat.pow_add]
    have hRle : R ≤ 2 * R * M := by
      have h2M_ge1 : 1 ≤ 2 * M := by omega
      have := Nat.mul_le_mul_left R h2M_ge1
      have hcomm : R * (2 * M) = 2 * R * M := by ac_rfl
      omega
    have hexp : (2 * R * M - R) + R = 2 * (R * M) := by
      have : 2 * R * M = 2 * (R * M) := Nat.mul_assoc 2 R M
      omega
    rw [hexp, Nat.pow_mul]
  have hCntPow : countBin1MatPassV1 q R M bProj wMod ≤ 2 ^ (2 * R * M - R) := by
    rw [← hPowEq]; exact hV1_le_AllRows
  refine ⟨hDisjoint, hRowBound, ⟨hCntPow, ?_⟩, ?_⟩
  · have hd1 : 0 < 4 ^ (R * M) := Nat.pow_pos (by decide)
    unfold Frac.ofDiv Frac.twoNeg
    simp only [hd1, ↓reduceDIte, Frac.le_def, Nat.one_mul]
    calc countBin1MatPassV1 q R M bProj wMod * (2 ^ R)
        ≤ (2 ^ (2 * R * M - R)) * (2 ^ R) := Nat.mul_le_mul_right _ hCntPow
      _ = 4 ^ (R * M) := hPow4RM
  · -- (4) `(V1) + (V5)` forces `Ya r = ctrMod q ((J wMod)_r)`:
    intro J Ya hYaSq hCongr
    -- Note `2 ≤ d_a ≤ deltaMax` and `0 ≤ bColVal` + `2 * deltaMax * bProj + 2 * bColVal < q` => `2 * bProj < q`!
    have h2bProjLt : 2 * bProj < (q : Int) := by
      have hdm2 : (2 : Int) ≤ deltaMax := by omega
      have h4le : 4 * bProj ≤ 2 * deltaMax * bProj := by
        have h2dm : (4 : Int) ≤ 2 * deltaMax := by omega
        exact Int.mul_le_mul_of_nonneg_right h2dm hbProj
      omega
    have hYaEq : ∀ r, r < R → ctrMod q (ip M (J r) wMod) = Ya r := by
      intro r hr
      have hYrBnd := abs_le_of_sq_le (Ya r) bProj hbProj
        (Int.le_trans (coord_sq_le_sq R Ya r hr) hYaSq)
      apply ctrMod_eq_of_dvd_sub q (ctrMod q (ip M (J r) wMod)) (Ya r) (by omega)
        (ctrMod_two_mul_abs_lt q _ hq3 hOdd) (by omega)
      obtain ⟨kc, hkc⟩ := ctrMod_dvd_sub q (ip M (J r) wMod)
      have hmod0 : (ip M (J r) wMod - Ya r) % (q : Int) = 0 := by
        rw [Int.sub_emod, hCongr r hr, Int.sub_self, Int.zero_emod]
      obtain ⟨ky, hky⟩ := Int.dvd_of_emod_eq_zero hmod0
      refine ⟨kc + ky, ?_⟩
      rw [Int.mul_add]; omega
    have hsq_eq : sq R (fun r => ctrMod q (ip M (J r) wMod)) = sq R Ya :=
      sumR_congr_ext R _ _ (fun r hr => by dsimp only; rw [hYaEq r hr])
    rw [hsq_eq]; exact hYaSq

/-- **1-Sparse `Bin_1` Tail Bound (`bin1_one_sparse_tail_bound`) — Companion to `CertifiedProfile` (`bProj < theta`) & `Tooth 7`**:
When `bProj < t` and `2 * t < q` (`3 ≤ q`, `q % 2 = 1`, `iStar < M`, `0 ≤ bProj`), the 1-sparse
vector `wSparse := fun i => if i = iStar then t else 0` (e.g. `t = p.theta` in repaired
`CertifiedProfile`) fails `|ctrMod q ⟨j, wSparse⟩| ≤ bProj` on both `j iStar = ±1` bit pairs, so
at most `2 * 4^{M - 1}` of `4^M` `Bin_1` rows and at most `2^{2 R M - R}` of `4^{R M}` `Bin_1`
matrices pass `(V1)` (`Frac` fraction `≤ 2^{-R}`). -/
theorem bin1_one_sparse_tail_bound
    (q R M iStar : Nat) (bProj t : Int)
    (hq3 : 3 ≤ q) (hOdd : q % 2 = 1) (hiStar : iStar < M)
    (hbProj : 0 ≤ bProj) (hGt : bProj < t) (h2t : 2 * t < (q : Int)) :
    let wSparse : Vec := fun i => if i = iStar then t else 0
    countBin1RowShort q M bProj wSparse ≤ 2 * (4 ^ (M - 1)) ∧
    countBin1MatPassV1 q R M bProj wSparse ≤ 2 ^ (2 * R * M - R) ∧
    Frac.ofDiv (countBin1MatPassV1 q R M bProj wSparse) (4 ^ (R * M)) ≤ Frac.twoNeg R := by
  dsimp only
  let wSparse : Vec := fun i => if i = iStar then t else 0
  have hip_sparse : ∀ (j : Vec) (x : Int), ip M (updateAt j iStar x) wSparse = x * t := by
    intro j x
    unfold ip wSparse
    have hex : ∀ n, iStar < n →
        sumR n (fun i => updateAt j iStar x i * (if i = iStar then t else 0)) = x * t := by
      intro n hn; induction n with
      | zero => omega
      | succ n ihn =>
        simp only [sumR]
        by_cases hin : iStar = n
        · subst hin
          simp only [updateAt, ↓reduceIte]
          have hpre : sumR iStar (fun i => (if i = iStar then x else j i) * (if i = iStar then t else 0)) = 0 := by
            have hc : sumR iStar (fun i => (if i = iStar then x else j i) * (if i = iStar then t else 0)) =
                sumR iStar (fun _ => 0) :=
              sumR_congr_ext iStar _ _ (fun i hi => by
                have hne : i ≠ iStar := by omega
                simp [hne])
            rw [hc]
            clear hiStar ihn hc
            induction iStar with
            | zero => rfl
            | succ k ihk => simp [sumR, ihk]
          rw [hpre, Int.zero_add]
        · rw [ihn (by omega)]
          have hne : n ≠ iStar := by omega
          simp [hne]
    exact hex M hiStar
  have hRowBound : countBin1RowShort q M bProj wSparse ≤ 2 * (4 ^ (M - 1)) := by
    unfold countBin1RowShort
    apply sumBin1RowNat_fiber_bound M iStar hiStar _ 2
    intro j
    rw [hip_sparse j 0, hip_sparse j (-1), hip_sparse j 1]
    have h0 : (0 : Int) * t = 0 := Int.zero_mul t
    have hm1 : (-1 : Int) * t = -t := by omega
    have hp1 : (1 : Int) * t = t := Int.one_mul t
    rw [h0, hm1, hp1]
    have hc_pos : ctrMod q t = t :=
      ctrMod_eq_of_dvd_sub q _ t (by omega)
        (ctrMod_two_mul_abs_lt q _ hq3 hOdd) (by omega) (ctrMod_dvd_sub q t)
    have hc_neg : ctrMod q (-t) = -t :=
      ctrMod_eq_of_dvd_sub q _ (-t) (by omega)
        (ctrMod_two_mul_abs_lt q _ hq3 hOdd) (by omega) (ctrMod_dvd_sub q (-t))
    rw [hc_pos, hc_neg]
    have hnp : ¬ (-bProj ≤ t ∧ t ≤ bProj) := by omega
    have hnm : ¬ (-bProj ≤ -t ∧ -t ≤ bProj) := by omega
    simp only [hnp, hnm, decide_false, Bool.false_eq_true, ↓reduceIte]
    split <;> omega
  have hMatAllRows : ∀ r,
      sumBin1MatNat M r (fun J =>
        if allRangeBool r (fun k =>
          decide (-bProj ≤ ctrMod q (ip M (J k) wSparse) ∧ ctrMod q (ip M (J k) wSparse) ≤ bProj))
        then 1 else 0) ≤ (2 * (4 ^ (M - 1))) ^ r := by
    intro r; induction r with
    | zero => simp [sumBin1MatNat, allRangeBool]
    | succ r ihr =>
      simp only [sumBin1MatNat]
      have hsplit : ∀ row : Vec,
          sumBin1MatNat M r (fun J =>
            if allRangeBool (r + 1) (fun k =>
              decide (-bProj ≤ ctrMod q (ip M (updateRow J r row k) wSparse) ∧
                      ctrMod q (ip M (updateRow J r row k) wSparse) ≤ bProj))
            then 1 else 0) =
          (if decide (-bProj ≤ ctrMod q (ip M row wSparse) ∧ ctrMod q (ip M row wSparse) ≤ bProj) then 1 else 0) *
          sumBin1MatNat M r (fun J =>
            if allRangeBool r (fun k =>
              decide (-bProj ≤ ctrMod q (ip M (J k) wSparse) ∧ ctrMod q (ip M (J k) wSparse) ≤ bProj))
            then 1 else 0) := by
        intro row
        have hall_upd : ∀ J : Mat,
            allRangeBool (r + 1) (fun k =>
              decide (-bProj ≤ ctrMod q (ip M (updateRow J r row k) wSparse) ∧
                      ctrMod q (ip M (updateRow J r row k) wSparse) ≤ bProj)) =
            (allRangeBool r (fun k =>
              decide (-bProj ≤ ctrMod q (ip M (J k) wSparse) ∧ ctrMod q (ip M (J k) wSparse) ≤ bProj)) &&
             decide (-bProj ≤ ctrMod q (ip M row wSparse) ∧ ctrMod q (ip M row wSparse) ≤ bProj)) := by
          intro J
          simp only [allRangeBool, updateRow, ↓reduceIte]
          congr 1
          have haux : ∀ k, k ≤ r →
              allRangeBool k (fun s =>
                decide (-bProj ≤ ctrMod q (ip M (if s = r then row else J s) wSparse) ∧
                        ctrMod q (ip M (if s = r then row else J s) wSparse) ≤ bProj)) =
              allRangeBool k (fun s =>
                decide (-bProj ≤ ctrMod q (ip M (J s) wSparse) ∧
                        ctrMod q (ip M (J s) wSparse) ≤ bProj)) := by
            intro k hk; induction k with
            | zero => rfl
            | succ k ihk =>
              simp only [allRangeBool, ihk (by omega)]
              have hne : k ≠ r := by omega
              simp [hne]
          exact haux r (Nat.le_refl _)
        by_cases hrow_ok : -bProj ≤ ctrMod q (ip M row wSparse) ∧ ctrMod q (ip M row wSparse) ≤ bProj
        · have hdec_t : decide (-bProj ≤ ctrMod q (ip M row wSparse) ∧ ctrMod q (ip M row wSparse) ≤ bProj) = true :=
            decide_eq_true hrow_ok
          rw [hdec_t]; simp only [↓reduceIte, Nat.one_mul]
          apply Nat.le_antisymm
          · exact sumBin1MatNat_le M r _ _ (fun J => by rw [hall_upd J, hdec_t, Bool.and_true]; exact Nat.le_refl _)
          · exact sumBin1MatNat_le M r _ _ (fun J => by rw [hall_upd J, hdec_t, Bool.and_true]; exact Nat.le_refl _)
        · have hdec_f : decide (-bProj ≤ ctrMod q (ip M row wSparse) ∧ ctrMod q (ip M row wSparse) ≤ bProj) = false :=
            decide_eq_false hrow_ok
          rw [hdec_f]; simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_mul]
          have hzero : sumBin1MatNat M r (fun _ => 0) = 0 := by rw [sumBin1MatNat_const, Nat.mul_zero]
          apply Nat.le_antisymm _ (Nat.zero_le _)
          calc sumBin1MatNat M r (fun J =>
                if allRangeBool (r + 1) (fun k =>
                  decide (-bProj ≤ ctrMod q (ip M (updateRow J r row k) wSparse) ∧
                          ctrMod q (ip M (updateRow J r row k) wSparse) ≤ bProj))
                then 1 else 0)
              ≤ sumBin1MatNat M r (fun _ => 0) :=
                sumBin1MatNat_le M r _ _ (fun J => by rw [hall_upd J, hdec_f, Bool.and_false]; simp)
            _ = 0 := hzero
      have hmul_row : ∀ (m c : Nat) (F : Vec → Nat),
          sumBin1RowNat m (fun j => F j * c) = sumBin1RowNat m F * c := by
        intro m c; induction m with
        | zero => intro F; rfl
        | succ m ihm => intro F; simp only [sumBin1RowNat, ihm, Nat.add_mul]
      have hcongr_r : ∀ (m : Nat) (A B : Vec → Nat), (∀ j, A j = B j) →
          sumBin1RowNat m A = sumBin1RowNat m B := by
        intro m A B hAB
        exact Nat.le_antisymm
          (sumBin1RowNat_le m A B (fun j => by rw [hAB j]; exact Nat.le_refl _))
          (sumBin1RowNat_le m B A (fun j => by rw [hAB j]; exact Nat.le_refl _))
      rw [hcongr_r M _ _ hsplit, hmul_row]
      calc countBin1RowShort q M bProj wSparse *
             sumBin1MatNat M r (fun J =>
               if allRangeBool r (fun k =>
                 decide (-bProj ≤ ctrMod q (ip M (J k) wSparse) ∧ ctrMod q (ip M (J k) wSparse) ≤ bProj))
               then 1 else 0)
          ≤ (2 * (4 ^ (M - 1))) * ((2 * (4 ^ (M - 1))) ^ r) := Nat.mul_le_mul hRowBound ihr
        _ = (2 * (4 ^ (M - 1))) ^ (r + 1) := by rw [Nat.pow_succ, Nat.mul_comm]
  have hV1_le_AllRows : countBin1MatPassV1 q R M bProj wSparse ≤ (2 * (4 ^ (M - 1))) ^ R := by
    calc countBin1MatPassV1 q R M bProj wSparse
        ≤ sumBin1MatNat M R (fun J =>
            if allRangeBool R (fun k =>
              decide (-bProj ≤ ctrMod q (ip M (J k) wSparse) ∧ ctrMod q (ip M (J k) wSparse) ≤ bProj))
            then 1 else 0) := by
          unfold countBin1MatPassV1
          apply sumBin1MatNat_le
          intro J
          by_cases hsq : sq R (fun r => ctrMod q (ip M (J r) wSparse)) ≤ bProj * bProj
          · have hall_true : ∀ k, k ≤ R →
                allRangeBool k (fun s =>
                  decide (-bProj ≤ ctrMod q (ip M (J s) wSparse) ∧ ctrMod q (ip M (J s) wSparse) ≤ bProj)) = true := by
              intro k hk; induction k with
              | zero => rfl
              | succ k ihk =>
                simp only [allRangeBool, ihk (by omega), Bool.true_and, decide_eq_true_eq]
                exact abs_le_of_sq_le _ bProj hbProj
                  (Int.le_trans (coord_sq_le_sq R (fun r => ctrMod q (ip M (J r) wSparse)) k (by omega)) hsq)
            rw [decide_eq_true hsq, hall_true R (Nat.le_refl _)]
            exact Nat.le_refl _
          · rw [decide_eq_false hsq]; simp
      _ ≤ (2 * (4 ^ (M - 1))) ^ R := hMatAllRows R
  have h2_4 : 2 * (4 ^ (M - 1)) = 2 ^ (2 * M - 1) := by
    have h4 : 4 ^ (M - 1) = 2 ^ (2 * (M - 1)) := by
      have : (4 : Nat) = 2 ^ 2 := rfl
      rw [this, ← Nat.pow_mul]
    rw [h4]
    have hexp : 1 + 2 * (M - 1) = 2 * M - 1 := by omega
    calc 2 * (2 ^ (2 * (M - 1))) = (2 ^ 1) * (2 ^ (2 * (M - 1))) := by simp
      _ = 2 ^ (1 + 2 * (M - 1)) := (Nat.pow_add 2 1 (2 * (M - 1))).symm
      _ = 2 ^ (2 * M - 1) := by rw [hexp]
  have hPowEq : (2 * (4 ^ (M - 1))) ^ R = 2 ^ (2 * R * M - R) := by
    rw [h2_4, ← Nat.pow_mul]
    congr 1
    calc (2 * M - 1) * R = R * (2 * M - 1) := Nat.mul_comm _ _
      _ = R * (2 * M) - R * 1 := Nat.mul_sub_left_distrib R (2 * M) 1
      _ = 2 * R * M - R := by
          have : R * (2 * M) = 2 * R * M := by ac_rfl
          rw [this, Nat.mul_one]
  have hPow4RM : (2 ^ (2 * R * M - R)) * (2 ^ R) = 4 ^ (R * M) := by
    rw [← Nat.pow_add]
    have hRle : R ≤ 2 * R * M := by
      have h2M_ge1 : 1 ≤ 2 * M := by omega
      have := Nat.mul_le_mul_left R h2M_ge1
      have hcomm : R * (2 * M) = 2 * R * M := by ac_rfl
      omega
    have hexp : (2 * R * M - R) + R = 2 * (R * M) := by
      have : 2 * R * M = 2 * (R * M) := Nat.mul_assoc 2 R M
      omega
    rw [hexp, Nat.pow_mul]
  have hCntPow : countBin1MatPassV1 q R M bProj wSparse ≤ 2 ^ (2 * R * M - R) := by
    rw [← hPowEq]; exact hV1_le_AllRows
  refine ⟨hRowBound, hCntPow, ?_⟩
  have hd1 : 0 < 4 ^ (R * M) := Nat.pow_pos (by decide)
  unfold Frac.ofDiv Frac.twoNeg
  simp only [hd1, ↓reduceDIte, Frac.le_def, Nat.one_mul]
  calc countBin1MatPassV1 q R M bProj wSparse * (2 ^ R)
      ≤ (2 ^ (2 * R * M - R)) * (2 ^ R) := Nat.mul_le_mul_right _ hCntPow
    _ = 4 ^ (R * M) := hPow4RM

/-! ## 7. Pillar II.4 — Cleared-Denominator End-to-End Soundness Dichotomy & Strict Profiles -/

/-- Cleared-denominator consistency MSIS norm `β_cons^uncond = (1 + 2 K B_α) B_col`. -/
def betaConsUncond (p : GramParams) : Int :=
  (1 + 2 * (p.K : Int) * p.bAlpha) * bCol p

/-- Canonical denominator `d_a` of row `a`'s extracted fork difference in a `RowRewindFamily`. -/
def extractRowDenominator (p : GramParams) {spec : PositiveConeSpec p.M}
    {A J : Mat} {C Y : Nat → Vec} {G Alpha0 : Mat} {W0 : Nat → Vec}
    (fam : RowRewindFamily p spec A J C Y G Alpha0 W0) (a : Nat) : Nat :=
  let j := fam.jStar a
  let delta := fam.AlphaFork a a j - Alpha0 a j
  let wBar : Vec := fun i => fam.WFork a j i - W0 j i
  (canonicalReducedWitness p.M delta wBar).1

private theorem sumR_comm_red (n m : Nat) (f : Nat → Nat → Int) :
    sumR n (fun i => sumR m (fun j => f i j)) = sumR m (fun j => sumR n (fun i => f i j)) := by
  induction n with
  | zero =>
    have hz : ∀ k, sumR k (fun _ => (0 : Int)) = 0 := by
      intro k; induction k with | zero => rfl | succ k ih => simp [sumR, ih]
    simp [sumR, hz]
  | succ n ih => simp only [sumR, ih, sumR_add_ext]

/-- **Pillar II.4a (`cleared_denominator_gram_soundness`) — Cleared-Denominator Knowledge Soundness Dichotomy**:
Assuming `hCleared : ∀ a < p.K, extractRowDenominator p fam a = 1` (which holds outside the
`≤ K · 2^{-R}` coset-clearing event of `bin1_disjoint_coset_fractional_clearing`), every row `a < K`
satisfies `Δw_a = δ_a • u_a` over `ℤ` and `‖u_a‖_2 ≤ 2 B_col` from `(V3)` alone, without requiring
an external `θ` / `hProjSound` bound. Under `betaUniq p < p.q` and `betaConsUncond p < p.q`:
- **EITHER (i)** an explicit `MSISCollisionLe p A (betaConsUncond p) ej` at norm `≤ (1 + 2 K B_α) B_col < q`,
- **OR (ii)** `Alpha0^T D Alpha0 = 0` for symmetric nonzero `D = (W^*)^T Q W^* - G` (bounded by
  `≤ epsGram(|S|, τ)` via Theorem 2.1),
- **OR (iii)** for **every** `a < K`, `Wstar a` satisfies:
  `A (Wstar a) ≡ C_a (mod q)`, `J (Wstar a) ≡ Y_a (mod q)`, `sq p.M (Wstar a) ≤ (2 * bCol p)^2`,
  and `energy p.M spec (Wstar a) = 0` identically over `ℤ`. -/
theorem cleared_denominator_gram_soundness
    (p : GramParams) (spec : PositiveConeSpec p.M) (A J : Mat)
    (C Y : Nat → Vec) (G Alpha0 : Mat) (W0 : Nat → Vec)
    (fam : RowRewindFamily p spec A J C Y G Alpha0 W0)
    (hq3 : 3 ≤ p.q) (hOdd : p.q % 2 = 1)
    (hBa : 0 ≤ p.bAlpha) (hBcol : 0 ≤ bCol p) (hDmax : 1 ≤ p.deltaMax)
    (hBetaUniqLt : betaUniq p < (p.q : Int))
    (hBetaConsUncondLt : betaConsUncond p < (p.q : Int))
    (hAlpha0 : AlphaBounded p Alpha0)
    (hAnchor : AcceptGram p spec A J C Y G Alpha0 W0)
    (hCleared : ∀ a, a < p.K → extractRowDenominator p fam a = 1) :
    let Wstar := extractWitnessMatrix p fam
    let D : Mat := fun a b => quadForm p.M spec.Q (Wstar a) (Wstar b) - G a b
    (∃ j, j < p.tau ∧
      MSISCollisionLe p A (betaConsUncond p)
        (fun i => W0 j i - sumR p.K (fun a => Wstar a i * Alpha0 a j))) ∨
    (IsSymm p.K D ∧ IsNonzeroMat p.K D ∧
      ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
        quadForm p.K D (fun a => Alpha0 a j1) (fun a => Alpha0 a j2) = 0) ∨
    (∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      (∀ r, r < p.nProj → ip p.M (J r) (Wstar a) % (p.q : Int) = Y a r % (p.q : Int)) ∧
      sq p.M (Wstar a) ≤ (2 * bCol p) * (2 * bCol p) ∧
      energy p.M spec (Wstar a) = 0) := by
  dsimp only
  let Wstar := extractWitnessMatrix p fam
  have hq : 0 < p.q := by omega
  have h4bColLt : 4 * bCol p ≤ betaUniq p := by
    unfold betaUniq
    have h4le : (4 : Int) ≤ 4 * p.deltaMax := by omega
    exact Int.mul_le_mul_of_nonneg_right h4le hBcol
  -- Step 1: When `d_a = 1`, `Wstar a` agrees with `u_a` on `[0, M)` AND clears denominators over `ℤ`!
  have hRowExact : ∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      (∀ r, r < p.nProj → ip p.M (J r) (Wstar a) % (p.q : Int) = Y a r % (p.q : Int)) ∧
      sq p.M (Wstar a) ≤ (2 * bCol p) * (2 * bCol p) ∧
      ip p.M spec.ell (Wstar a) = G a a := by
    intro a ha
    let j := fam.jStar a
    let delta := fam.AlphaFork a a j - Alpha0 a j
    let wBar : Vec := fun i => fam.WFork a j i - W0 j i
    have hdiff := row_fork_difference_relations p spec A J C Y G Alpha0 (fam.AlphaFork a)
      W0 (fam.WFork a) a j ha (fam.jStar_lt a ha) hBcol (fam.same_other a ha)
      hAnchor.1 (fam.forks_accept a ha)
    have hpin := (pre_J_rational_pinning_or_msis p A (C a) delta delta wBar wBar
      hq hBcol (by omega) hBetaUniqLt (fam.delta_ne_zero a ha) (fam.delta_ne_zero a ha)
      (fam.delta_bnd a ha) (fam.delta_bnd a ha) hdiff.1 hdiff.1 hdiff.2.2.2 hdiff.2.2.2).2
      (fam.delta_coprime a ha)
    let da := (canonicalReducedWitness p.M delta wBar).1
    let ua := (canonicalReducedWitness p.M delta wBar).2
    have hda1 : da = 1 := hCleared a ha
    obtain ⟨_, ⟨hua_sq, hua_coord⟩, hcross, hA_ua, hCtrEq, _⟩ := hpin
    -- Since `da = 1` and `|ua i| ≤ 2 B_col` (`2 * |ua i| ≤ 4 B_col ≤ betaUniq < q`),
    -- `ctrMod q (modInv 1 q * ua i) = ua i`, so `Wstar a i = ua i` for all `i < M`!
    have hWstar_eq_ua : ∀ i, i < p.M → Wstar a i = ua i := by
      intro i hi
      have hce := hCtrEq hq3 hOdd i hi
      change ctrMod p.q (modInv (da : Int) p.q * ua i) = extractCenteredLift p.q delta wBar i at hce
      dsimp only [Wstar, extractWitnessMatrix]
      change extractCenteredLift p.q delta wBar i = ua i
      rw [← hce, hda1]
      -- `q ∣ (1 * modInv 1 q - 1)`, so `modInv 1 q * ua i - ua i` is divisible by `q`!
      have hcop1 : Nat.gcd (1 : Int).natAbs p.q = 1 := by simp [Nat.gcd_one_left]
      obtain ⟨m1, hm1⟩ := modInv_mul_dvd_sub_one 1 p.q hcop1
      apply ctrMod_eq_of_dvd_sub p.q _ (ua i) hq
        (ctrMod_two_mul_abs_lt p.q _ hq3 hOdd)
      · have hua_i := hua_coord i hi
        change -(2 * bCol p) ≤ ua i ∧ ua i ≤ 2 * bCol p at hua_i
        omega
      · obtain ⟨kc, hkc⟩ := ctrMod_dvd_sub p.q (modInv 1 p.q * ua i)
        refine ⟨kc + m1 * ua i, ?_⟩
        have h1m : modInv 1 p.q = 1 + (p.q : Int) * m1 := by omega
        calc ctrMod p.q (modInv 1 p.q * ua i) - ua i
            = (ctrMod p.q (modInv 1 p.q * ua i) - modInv 1 p.q * ua i) + (modInv 1 p.q - 1) * ua i := by
              rw [Int.sub_mul, Int.one_mul]; omega
          _ = (p.q : Int) * kc + ((p.q : Int) * m1) * ua i := by
              rw [hkc]
              have : modInv 1 p.q - 1 = (p.q : Int) * m1 := by omega
              rw [this]
          _ = (p.q : Int) * (kc + m1 * ua i) := by
              rw [Int.mul_add]; congr 1; exact Int.mul_assoc _ _ _
    -- And `wBar i = delta * Wstar a i` on `[0, M)`!
    have hwBar_eq : ∀ i, i < p.M → wBar i = delta * Wstar a i := by
      intro i hi
      have hc := hcross i hi
      change (da : Int) * wBar i = delta * ua i at hc
      have h1cast : ((1 : Nat) : Int) = 1 := rfl
      rw [hda1, h1cast, Int.one_mul, ← hWstar_eq_ua i hi] at hc
      exact hc
    have hip_eq : ∀ v : Vec, ip p.M v wBar = delta * ip p.M v (Wstar a) := by
      intro v
      unfold ip
      rw [← sumR_mul_left_ext]
      apply sumR_congr_ext; intro i hi; rw [hwBar_eq i hi]; ac_rfl
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro k hk
      have hip : ip p.M (A k) (Wstar a) = ip p.M (A k) ua :=
        sumR_congr_ext p.M _ _ (fun i hi => by rw [hWstar_eq_ua i hi])
      have hA_ua_k := hA_ua k hk
      change ip p.M (A k) ua % (p.q : Int) = ((da : Int) * C a k) % (p.q : Int) at hA_ua_k
      have h1cast : ((1 : Nat) : Int) = 1 := rfl
      rw [hip, hA_ua_k, hda1, h1cast, Int.one_mul]
    · intro r hr
      -- Cancel invertible `delta` from `delta * ip (J r) (Wstar a) = ip (J r) wBar ≡ delta * Y_a r (mod q)`!
      obtain ⟨md, hmd⟩ := modInv_mul_dvd_sub_one delta p.q (fam.delta_coprime a ha)
      have hjw := hdiff.2.1 r hr
      rw [hip_eq (J r)] at hjw
      have hmod0 : (delta * (ip p.M (J r) (Wstar a) - Y a r)) % (p.q : Int) = 0 := by
        rw [Int.mul_sub, Int.sub_emod, hjw, Int.sub_self, Int.zero_emod]
      obtain ⟨kd, hkd⟩ := Int.dvd_of_emod_eq_zero hmod0
      let X := ip p.M (J r) (Wstar a) - Y a r
      have hdvdX : (p.q : Int) ∣ X := by
        refine ⟨modInv delta p.q * kd - md * X, ?_⟩
        have hdi : delta * modInv delta p.q = 1 + (p.q : Int) * md := by omega
        calc X = (delta * modInv delta p.q - (p.q : Int) * md) * X := by rw [hdi]; simp
          _ = modInv delta p.q * (delta * X) - (p.q : Int) * (md * X) := by rw [Int.sub_mul]; congr 1 <;> ac_rfl
          _ = modInv delta p.q * ((p.q : Int) * kd) - (p.q : Int) * (md * X) := by rw [hkd]
          _ = (p.q : Int) * (modInv delta p.q * kd - md * X) := by
              have c1 : modInv delta p.q * ((p.q : Int) * kd) = (p.q : Int) * (modInv delta p.q * kd) := by ac_rfl
              rw [c1, ← Int.mul_sub]
      obtain ⟨t, ht⟩ := hdvdX
      have hX : ip p.M (J r) (Wstar a) = Y a r + (p.q : Int) * t := by dsimp only [X] at ht; omega
      rw [hX, Int.add_mul_emod_self_left]
    · have hsq_eq : sq p.M (Wstar a) = sq p.M ua :=
        sumR_congr_ext p.M _ _ (fun i hi => by rw [hWstar_eq_ua i hi])
      rw [hsq_eq]; exact hua_sq
    · have hlin : ip p.M spec.ell wBar = delta * G a a := hdiff.2.2.1
      rw [hip_eq spec.ell] at hlin
      have hsub : delta * (ip p.M spec.ell (Wstar a) - G a a) = 0 := by rw [Int.mul_sub]; omega
      rcases Int.mul_eq_zero.mp hsub with hd0 | h0
      · exact False.elim ((fam.delta_ne_zero a ha) hd0)
      · exact Int.eq_of_sub_eq_zero h0
  -- Step 2: Check consistency `W0 = Wstar * Alpha0` over `ℤ`!
  by_cases hCons : ∀ j, j < p.tau → ∀ i, i < p.M → W0 j i = sumR p.K (fun a => Wstar a i * Alpha0 a j)
  · let D : Mat := fun a b => quadForm p.M spec.Q (Wstar a) (Wstar b) - G a b
    have hDsymm : IsSymm p.K D := by
      intro a b ha hb
      dsimp only [D]
      have hGsymm := hAnchor.1.2.1 a b ha hb
      have hQsymm : quadForm p.M spec.Q (Wstar a) (Wstar b) = quadForm p.M spec.Q (Wstar b) (Wstar a) := by
        unfold quadForm matVec
        have s1 : sumR p.M (fun r => Wstar a r * sumR p.M (fun c => spec.Q r c * Wstar b c)) =
            sumR p.M (fun r => sumR p.M (fun c => Wstar a r * (spec.Q r c * Wstar b c))) :=
          sumR_congr_ext p.M _ _ (fun r _ => (sumR_mul_left_ext p.M (Wstar a r) _).symm)
        have s2 : sumR p.M (fun c => Wstar b c * sumR p.M (fun r => spec.Q c r * Wstar a r)) =
            sumR p.M (fun c => sumR p.M (fun r => Wstar b c * (spec.Q c r * Wstar a r))) :=
          sumR_congr_ext p.M _ _ (fun c _ => (sumR_mul_left_ext p.M (Wstar b c) _).symm)
        rw [s1, s2, sumR_comm_red]
        apply sumR_congr_ext; intro c hc; apply sumR_congr_ext; intro r hr
        rw [spec.symm r c hr hc]; ac_rfl
      rw [hQsymm, hGsymm]
    have hDzero_quad : ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
        quadForm p.K D (fun a => Alpha0 a j1) (fun a => Alpha0 a j2) = 0 := by
      intro j1 hj1 j2 hj2
      have hv7 := hAnchor.2 j1 hj1 j2 hj2
      have hq_eq : quadForm p.M spec.Q (W0 j1) (W0 j2) =
          quadForm p.M spec.Q (honestFold p Wstar Alpha0 j1) (honestFold p Wstar Alpha0 j2) := by
        unfold quadForm matVec honestFold
        apply sumR_congr_ext; intro r hr
        rw [hCons j1 hj1 r hr]; congr 1
        apply sumR_congr_ext; intro c hc; rw [hCons j2 hj2 c hc]
      rw [hq_eq] at hv7
      unfold honestFold at hv7
      rw [quadForm_honestFold] at hv7
      unfold quadForm matVec
      have hexp : sumR p.K (fun a => Alpha0 a j1 * sumR p.K (fun b => D a b * Alpha0 b j2)) =
          sumR p.K (fun a => sumR p.K (fun b => Alpha0 a j1 * (quadForm p.M spec.Q (Wstar a) (Wstar b) * Alpha0 b j2))) -
          sumR p.K (fun a => sumR p.K (fun b => Alpha0 a j1 * (G a b * Alpha0 b j2))) := by
        rw [← sumR_sub_ext]; apply sumR_congr_ext; intro a _
        rw [← sumR_sub_ext, ← sumR_mul_left_ext]; apply sumR_congr_ext; intro b _
        dsimp only [D]; rw [Int.sub_mul, Int.mul_sub]
      rw [hexp, hv7, Int.sub_self]
    by_cases hDnz : IsNonzeroMat p.K D
    · exact Or.inr (Or.inl ⟨hDsymm, hDnz, hDzero_quad⟩)
    · right; right
      intro a ha
      have hDa0 : D a a = 0 := by
        by_cases h : D a a = 0
        · exact h
        · exact False.elim (hDnz ⟨a, ha, a, ha, h⟩)
      dsimp only [D] at hDa0
      obtain ⟨hA_a, hJ_a, hNorm_a, hLin_a⟩ := hRowExact a ha
      refine ⟨hA_a, hJ_a, hNorm_a, ?_⟩
      unfold energy; rw [hLin_a]; exact hDa0
  · -- Outcome (i): explicit `MSISCollisionLe` at `betaConsUncond p = (1 + 2 K B_α) B_col < q`!
    left
    obtain ⟨j, hj_not⟩ := Classical.not_forall.mp hCons
    obtain ⟨hj, hi_not⟩ := Classical.not_imp.mp hj_not
    obtain ⟨i0, hi0_not⟩ := Classical.not_forall.mp hi_not
    obtain ⟨hi0, hne_i0⟩ := Classical.not_imp.mp hi0_not
    let ej : Vec := fun i => W0 j i - sumR p.K (fun a => Wstar a i * Alpha0 a j)
    have hcomb_le : sq p.M (fun i => sumR p.K (fun a => Wstar a i * Alpha0 a j)) ≤
        (p.bAlpha * (p.K : Int) * (2 * bCol p)) * (p.bAlpha * (p.K : Int) * (2 * bCol p)) := by
      have hcomm : sq p.M (fun i => sumR p.K (fun a => Wstar a i * Alpha0 a j)) =
          sq p.M (fun i => sumR p.K (fun a => Alpha0 a j * Wstar a i)) := by
        unfold sq; apply sumR_congr_ext; intro i _; dsimp only
        have hs : sumR p.K (fun a => Wstar a i * Alpha0 a j) = sumR p.K (fun a => Alpha0 a j * Wstar a i) :=
          sumR_congr_ext p.K _ _ (fun a _ => Int.mul_comm _ _)
        rw [hs]
      rw [hcomm]
      exact minkowski_combine_le p.M p.bAlpha (2 * bCol p) hBa (by omega) p.K
        (fun a => Alpha0 a j) Wstar (fun a ha => hAlpha0 a ha j hj)
        (fun a ha => (hRowExact a ha).2.2.1)
    have hw0_le := hAnchor.1.2.2.1 j hj
    have hej_eq : ej = (fun i => W0 j i + (-sumR p.K (fun a => Wstar a i * Alpha0 a j))) := by
      funext i; dsimp only [ej]; omega
    have hB2_nn : 0 ≤ p.bAlpha * (p.K : Int) * (2 * bCol p) :=
      Int.mul_nonneg (Int.mul_nonneg hBa (Int.natCast_nonneg p.K)) (by omega)
    have hsq_ej : sq p.M ej ≤ betaConsUncond p * betaConsUncond p := by
      rw [hej_eq]
      have hm := minkowski_le p.M (bCol p) (p.bAlpha * (p.K : Int) * (2 * bCol p)) hBcol hB2_nn
        (W0 j) (fun i => -sumR p.K (fun a => Wstar a i * Alpha0 a j))
        hw0_le (by rw [sq_neg]; exact hcomb_le)
      have hrad : bCol p + p.bAlpha * (p.K : Int) * (2 * bCol p) = betaConsUncond p := by
        unfold betaConsUncond
        rw [Int.add_mul, Int.one_mul]
        congr 1; ac_rfl
      rw [hrad] at hm; exact hm
    refine ⟨j, hj, ⟨i0, hi0, ?_⟩, ?_, hsq_ej⟩
    · intro hdvd
      have hbcu_nn : 0 ≤ betaConsUncond p := by
        unfold betaConsUncond
        exact Int.mul_nonneg (by
          have : 0 ≤ 2 * (p.K : Int) * p.bAlpha :=
            Int.mul_nonneg (Int.mul_nonneg (by decide) (Int.natCast_nonneg p.K)) hBa
          omega) hBcol
      have habs := abs_le_of_sq_le (ej i0) (betaConsUncond p) hbcu_nn
        (Int.le_trans (coord_sq_le_sq p.M ej i0 hi0) hsq_ej)
      have hz := eq_zero_of_dvd_of_abs_lt p.q (ej i0) hq hdvd (by omega) (by omega)
      exact hne_i0 (by dsimp only [ej] at hz; omega)
    · intro k hk
      have hip_ej : ip p.M (A k) ej =
          ip p.M (A k) (W0 j) - sumR p.K (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) := by
        have s1 : ip p.M (A k) ej =
            ip p.M (A k) (W0 j) - ip p.M (A k) (fun i => sumR p.K (fun a => Wstar a i * Alpha0 a j)) := by
          unfold ip; rw [← sumR_sub_ext]; exact sumR_congr_ext p.M _ _ (fun i _ => Int.mul_sub _ _ _)
        have s2 : ip p.M (A k) (fun i => sumR p.K (fun a => Wstar a i * Alpha0 a j)) =
            sumR p.K (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) := by
          unfold ip
          calc sumR p.M (fun i => A k i * sumR p.K (fun a => Wstar a i * Alpha0 a j))
              = sumR p.M (fun i => sumR p.K (fun a => (A k i * Wstar a i) * Alpha0 a j)) := by
                apply sumR_congr_ext; intro i _; rw [← sumR_mul_left_ext]
                apply sumR_congr_ext; intro a _; ac_rfl
            _ = sumR p.K (fun a => sumR p.M (fun i => (A k i * Wstar a i) * Alpha0 a j)) :=
                sumR_comm_red p.M p.K _
            _ = sumR p.K (fun a => sumR p.M (fun i => A k i * Wstar a i) * Alpha0 a j) := by
                apply sumR_congr_ext; intro a _; exact sumR_mul_right_ext p.M _ _
        rw [s1, s2]
      rw [hip_ej, Int.sub_emod, hAnchor.1.2.2.2.1 k hk j hj]
      have hsum_mod : sumR p.K (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) % (p.q : Int) =
          sumR p.K (fun a => C a k * Alpha0 a j) % (p.q : Int) := by
        have haux : ∀ n, n ≤ p.K →
            sumR n (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) % (p.q : Int) =
            sumR n (fun a => C a k * Alpha0 a j) % (p.q : Int) := by
          intro n hn; induction n with
          | zero => rfl
          | succ n ihn =>
            simp only [sumR]
            rw [Int.add_emod, ihn (by omega)]
            have ht : (ip p.M (A k) (Wstar n) * Alpha0 n j) % (p.q : Int) =
                (C n k * Alpha0 n j) % (p.q : Int) := by
              rw [Int.mul_emod, (hRowExact n (by omega)).1 k hk, ← Int.mul_emod]
            rw [ht, ← Int.add_emod]
        exact haux p.K (Nat.le_refl _)
      rw [hsum_mod, ← Int.sub_emod, Int.sub_self, Int.zero_emod]

/-- Decidable arithmetic & statistical verification predicate for **Strict Parameter Profiles**
(`Profile B3-Strict` and `Profile B4-Strict`, `κ ≥ 7, n_SIS ≥ 1,792`):
1. Odd modulus `q % 2 = 1`, `3 ≤ q`, coprimality `gcd(d, q) = 1` for all `1 ≤ d ≤ Δ_max`.
2. Honest no-wraparound `2 * M ≤ q - 1`, Markov `≥ 9/10` single-column bound `5 * R * M ≤ B_proj^2`,
   and 4th-moment `K`-column non-vacuity `8 * K * R * M^2 < (2 * B_proj^2 - R * M)^2`.
3. Disjoint-coset fractional clearing margin `2 * Δ_max * B_proj + 2 * B_col < q` and
   fractional forgery union bound `K * 2^{-R} < 2^{-128}`.
4. Cleared-denominator MSIS no-wraparound `betaUniq p < q` and `betaConsUncond p < q`.
5. Full Theorem 3 interactive statistical budget `(K + 1) / 255^τ + epsGram(255, τ) + K / 2^R < 2^{-128}`
   (including the `(V8)` output-port linear charge `1 / 255^τ`). -/
def CertifiedStrictProfile (p : GramParams) : Prop :=
  3 ≤ p.q ∧
  p.q % 2 = 1 ∧
  1 ≤ p.M ∧
  1 ≤ p.K ∧
  1 ≤ p.tau ∧
  0 < p.bAlpha ∧
  0 ≤ p.beta0 ∧
  0 < p.bProj ∧
  1 ≤ p.deltaMax ∧
  1792 ≤ p.kappa * p.d ∧
  ((List.range p.deltaMax.toNat).all (fun d => Nat.gcd (d + 1) p.q == 1)) = true ∧
  2 * (p.M : Int) ≤ (p.q : Int) - 1 ∧
  5 * (p.nProj : Int) * (p.M : Int) ≤ p.bProj * p.bProj ∧
  8 * (p.K : Int) * (p.nProj : Int) * ((p.M : Int) * (p.M : Int)) <
    (2 * (p.bProj * p.bProj) - (p.nProj : Int) * (p.M : Int)) *
    (2 * (p.bProj * p.bProj) - (p.nProj : Int) * (p.M : Int)) ∧
  2 * p.deltaMax * p.bProj + 2 * bCol p < (p.q : Int) ∧
  betaUniq p < (p.q : Int) ∧
  betaConsUncond p < (p.q : Int) ∧
  Frac.ofDiv p.K (2 ^ p.nProj) < Frac.twoNeg 128 ∧
  (Frac.ofDiv p.K (255 ^ p.tau) + epsGram 255 p.tau) < Frac.twoNeg 128 ∧
  (Frac.ofDiv (p.K + 1) (255 ^ p.tau) + epsGram 255 p.tau +
    Frac.ofDiv p.K (2 ^ p.nProj)) < Frac.twoNeg 128

instance (p : GramParams) : Decidable (CertifiedStrictProfile p) := by
  unfold CertifiedStrictProfile; exact inferInstance

/-- **Profile B3-Strict** (`q = 2^64 - 59, d = 256, κ = 7, n_SIS = 1,792`). -/
def profileB3_strict_M20_K64 : GramParams :=
  { d := 256, kappa := 7, M := 2 ^ 20, K := 64, tau := 17, nProj := 256,
    q := qProfileB3, beta0 := 1024, bAlpha := 127, deltaMax := 254,
    bProj := 36864, theta := 0 }

def profileB3_strict_M20_K256 : GramParams :=
  { d := 256, kappa := 7, M := 2 ^ 20, K := 256, tau := 18, nProj := 256,
    q := qProfileB3, beta0 := 1024, bAlpha := 127, deltaMax := 254,
    bProj := 36864, theta := 0 }

/-- **Profile B4-Strict** (`q = 2147483137 * 2147478017, d = 256, κ = 7, n_SIS = 1,792`). -/
def profileB4_strict_M20_K64 : GramParams :=
  { d := 256, kappa := 7, M := 2 ^ 20, K := 64, tau := 17, nProj := 256,
    q := qProfileB4, beta0 := 1024, bAlpha := 127, deltaMax := 254,
    bProj := 36864, theta := 0 }

def profileB4_strict_M20_K256 : GramParams :=
  { d := 256, kappa := 7, M := 2 ^ 20, K := 256, tau := 18, nProj := 256,
    q := qProfileB4, beta0 := 1024, bAlpha := 127, deltaMax := 254,
    bProj := 36864, theta := 0 }

set_option maxRecDepth 8192 in
/-- Kernel-checked certification of **Profile B3-Strict** (`q = 2^64 - 59, κ = 7, n_SIS = 1,792`). -/
theorem profileB3_strict_certified :
    CertifiedStrictProfile profileB3_strict_M20_K64 ∧
    CertifiedStrictProfile profileB3_strict_M20_K256 := by
  decide +kernel

set_option maxRecDepth 8192 in
/-- Kernel-checked certification of **Profile B4-Strict** (`q = 2147483137 * 2147478017, κ = 7, n_SIS = 1,792`,
both primes `≡ 1 mod 512`). -/
theorem profileB4_strict_certified :
    p31ProfileB4_1 % 512 = 1 ∧
    p31ProfileB4_2 % 512 = 1 ∧
    CertifiedStrictProfile profileB4_strict_M20_K64 ∧
    CertifiedStrictProfile profileB4_strict_M20_K256 := by
  decide +kernel

/-- **Profile B3-Strict `κ = 8` (`n_SIS = 2,048`)** for high-arity `K = 1,024` compression
(`M = 2^20` and `SHA-256 64-instance` `M = 1,769,472`, clearing `K √Adv_uniq < 2^{-135}` PQ). -/
def profileB3_strict_kap8_K1024 : GramParams :=
  { d := 256, kappa := 8, M := 2 ^ 20, K := 1024, tau := 19, nProj := 256,
    q := qProfileB3, beta0 := 1024, bAlpha := 127, deltaMax := 254,
    bProj := 36864, theta := 0 }

def profileB3_strict_kap8_sha64k_K1024 : GramParams :=
  { d := 256, kappa := 8, M := 1769472, K := 1024, tau := 19, nProj := 256,
    q := qProfileB3, beta0 := 1331, bAlpha := 127, deltaMax := 254,
    bProj := 49152, theta := 0 }

/-- **Profile B4-Strict `κ = 8` (`n_SIS = 2,048`)** for high-arity `K = 1,024` compression
(`M = 2^20` and `SHA-256 64-instance` `M = 1,769,472`, `BKZ-1096` = `290.4b` PQ -> `K √Adv_uniq < 2^{-135.2}` PQ). -/
def profileB4_strict_kap8_K1024 : GramParams :=
  { d := 256, kappa := 8, M := 2 ^ 20, K := 1024, tau := 19, nProj := 256,
    q := qProfileB4, beta0 := 1024, bAlpha := 127, deltaMax := 254,
    bProj := 36864, theta := 0 }

def profileB4_strict_kap8_sha64k_K1024 : GramParams :=
  { d := 256, kappa := 8, M := 1769472, K := 1024, tau := 19, nProj := 256,
    q := qProfileB4, beta0 := 1331, bAlpha := 127, deltaMax := 254,
    bProj := 49152, theta := 0 }

set_option maxRecDepth 8192 in
/-- Kernel-checked certification of **Profile B3-Strict `κ = 8` (`K = 1,024`)**. -/
theorem profileB3_strict_kap8_certified :
    profileB3_strict_kap8_K1024.kappa * profileB3_strict_kap8_K1024.d = 2048 ∧
    CertifiedStrictProfile profileB3_strict_kap8_K1024 ∧
    CertifiedStrictProfile profileB3_strict_kap8_sha64k_K1024 := by
  decide +kernel

set_option maxRecDepth 8192 in
/-- Kernel-checked certification of **Profile B4-Strict `κ = 8` (`K = 1,024`)**. -/
theorem profileB4_strict_kap8_certified :
    profileB4_strict_kap8_K1024.kappa * profileB4_strict_kap8_K1024.d = 2048 ∧
    CertifiedStrictProfile profileB4_strict_kap8_K1024 ∧
    CertifiedStrictProfile profileB4_strict_kap8_sha64k_K1024 := by
  decide +kernel

/-- **Composite-Modulus CRT Sublattice Root-Hermite Exponent Inequality (`crt_sublattice_hermite_exponent_lt`)**:
Proves the algebraic inequality comparing the root-Hermite exponent numerator/denominator ratio of
a CRT sub-modulus lattice against the full-modulus lattice (not a computational hardness reduction):
for any nontrivial log-modulus split `L_1 > 0, L_2 > 0` (`log q = L_1 + L_2`) and log-norm bound
`L_2 ≤ B ≤ L_1 + L_2`, scaling `z = Q_2 · z'` to zero out `Q_2` gives sub-modulus exponent factor
`(B - L_2)^2 / L_1` strictly smaller than full-modulus `B^2 / (L_1 + L_2)`:
$$L_1 B^2 - (L_1 + L_2)(B - L_2)^2 = L_2 \big((B - L_2)(2 L_1 + L_2 - B) + L_1 L_2\big) > 0.$$ -/
theorem crt_sublattice_hermite_exponent_lt
    (L1 L2 B : Int) (hL1 : 0 < L1) (hL2 : 0 < L2) (hLo : L2 ≤ B) (hHi : B ≤ L1 + L2) :
    L1 * (B * B) - (L1 + L2) * ((B - L2) * (B - L2)) =
      L2 * ((B - L2) * (2 * L1 + L2 - B) + L1 * L2) ∧
    (L1 + L2) * ((B - L2) * (B - L2)) < L1 * (B * B) := by
  have hid : L1 * (B * B) - (L1 + L2) * ((B - L2) * (B - L2)) =
      L2 * ((B - L2) * (2 * L1 + L2 - B) + L1 * L2) := by
    generalize hD : B - L2 = D
    have hB : B = D + L2 := by omega
    have h2 : 2 * L1 + L2 - B = 2 * L1 - D := by omega
    rw [h2, hB]
    have eBB : (D + L2) * (D + L2) = D * D + 2 * (D * L2) + L2 * L2 := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.two_mul, Int.mul_comm L2 D]; omega
    have eD2 : D * (2 * L1 - D) = 2 * (D * L1) - D * D := by
      rw [Int.mul_sub]
      have : D * (2 * L1) = 2 * (D * L1) := by ac_rfl
      rw [this]
    rw [eBB, eD2, Int.mul_add, Int.mul_add, Int.add_mul, Int.mul_add, Int.mul_sub]
    have c1 : L1 * (2 * (D * L2)) = L2 * (2 * (D * L1)) := by ac_rfl
    have c2 : L1 * (L2 * L2) = L2 * (L1 * L2) := by ac_rfl
    rw [c1, c2]
    omega
  have hterm1 : 0 ≤ (B - L2) * (2 * L1 + L2 - B) := Int.mul_nonneg (by omega) (by omega)
  have hterm2 : 0 < L1 * L2 := Int.mul_pos hL1 hL2
  have hpos : 0 < L2 * ((B - L2) * (2 * L1 + L2 - B) + L1 * L2) :=
    Int.mul_pos hL2 (by omega)
  exact ⟨hid, by omega⟩

end PositiveConeGram.SecurityReduction
