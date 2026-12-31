import Spliff.FullTransformer

/-!
# The two rounding boundaries of Q20 attention

The inputs are the selected scores and one corresponding column of values.
First each exponential gets its own probability wire. The signed dot uses
those rounded wires and rounds the entire sum once. The rows below are
integer equations on the wires, assuming the products and sums are exact.
-/

namespace Spliff.FullTransformer.Q20

open Circuit

set_option autoImplicit false

-- Use the graph's actual private operations, including its LUT and saturation.
local macro:max "q20% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.FullTransformer
    (`Spliff.FullTransformer.Q20 ++ n.getId)))

def softmaxExp (W : Weights) (scores : Row) : Row :=
  let top := scores.foldl max (-(2^31))
  scores.map fun z => q20% lut W .exp (q20% sub z top)

def softmaxMass (e : Row) : Nat := (e.foldl (· + ·) 0).toNat

/-- One doubled residual per selected position, using the same denominator
throughout. The probability is an unsigned 21-bit Q20 integer. -/
structure ProbabilityRows (e p : Row) : Prop where
  size : p.size = e.size
  mass : 0 < softmaxMass e ∧ softmaxMass e < 2^29
  ratio : ∀ i (hi : i < e.size),
    let n := e[i] * 2^20
    let d := softmaxMass e
    ∃ y : Nat, p[i]'(by omega) = (y : Int) ∧ y < 2^21 ∧ 0 ≤ n ∧
      0 ≤ 2*n + d - 2*(y:Int)*d ∧ 2*n + d - 2*(y:Int)*d < 2*(d:Int)

variable {α : Type} {W : Weights} {tests : List Test} {scores p v : Row}
  {out : α} {y : Int}

/-- Build the graph's chain of `Checked.ratio` constructors. After the first
`i` calls the accumulator is exactly the first `i` probability wires. The
continuation may use the same array for every channel of a head. -/
theorem softmax_checked (rows : ProbabilityRows (softmaxExp W scores) p)
    (k : Row → Program α) (tail : Checked W tests (k p) out) :
    Checked W tests ((q20% softmax W scores).bind k) out := by
  let e := softmaxExp W scores
  let f := fun z : Int => Program.ratio (z * 2^20) (softmaxMass e) .done
  have size : p.size = e.size := rows.size
  have loop (n : Nat) : ∀ i, i + n = e.size →
      Checked W tests ((Array.mapM.map f e i (p.extract 0 i)).bind k) out := by
    induction n with
    | zero =>
      intro i hi
      rw [Array.mapM.map, dite_eq_right (show ¬ i < e.size by omega)]
      change Checked W tests (k (p.extract 0 i)) out
      rw [show i = p.size by omega, Array.extract_size]
      exact tail
    | succ n ih =>
      intro i hi
      have lt : i < e.size := by omega
      rw [Array.mapM.map, dite_eq_left lt]
      change Checked W tests (.ratio (e[i] * 2^20) (softmaxMass e) fun z =>
        (Array.mapM.map f e (i+1) ((p.extract 0 i).push z)).bind k) out
      obtain ⟨a,wire,ha,hn,row⟩ := rows.ratio i lt
      apply Checked.ratio a hn rows.mass ha row
      rw [← wire, Array.push_extract_getElem, Nat.zero_min]
      exact ih (i+1) (by omega)
  change Checked W tests ((e.mapM f).bind k) out
  rw [Array.mapM, Array.emptyWithCapacity_eq]
  simpa only [Array.extract_zero] using loop e.size 0 (Nat.zero_add _)

/-- The two signed comparison products in the saturating branch of `dot`.
When the quotient already fits, both corrections vanish. -/
def ClampRow (q y : Int) : Prop :=
  let lo := q - (-(2^31))
  let hi := (2^31 - 1) - q
  y = q + (if lo < 0 then -1 else 0) * lo - (if hi < 0 then -1 else 0) * hi

theorem clamp_row_iff (q y : Int) :
    ClampRow q y ↔ max (-(2^31)) (min (2^31 - 1) q) = y := by
  unfold ClampRow
  dsimp only
  split <;> split <;> simp only [Int.neg_one_mul, Int.zero_mul] <;> omega

def dotSum (p v : Row) : Int := (Array.zipWith (· * ·) p v).foldl (· + ·) 0

/-- The sign bit of the sum contributes -1 for a negative dividend. This
makes the negative half tie round down, before either endpoint is tested. -/
def DotRow (p v : Row) (y : Int) : Prop :=
  let s := dotSum p v
  p.size = v.size ∧ ∃ q r : Int,
    (0 ≤ r ∧ r < 2^20 ∧ s + 2^19 + (if s < 0 then -1 else 0) = q * 2^20 + r) ∧
    ClampRow q y

private theorem signed_quotient_iff (s q r : Int) :
    (0 ≤ r ∧ r < 2^20 ∧ s + 2^19 + (if s < 0 then -1 else 0) = q * 2^20 + r) ↔
      roundRem .away 20 s = (q,r) := by
  unfold roundRem
  rw [Prod.mk.injEq, Int.ediv_emod_unique (show 0 < ((2^20 : Nat) : Int) by decide)]
  by_cases neg : s < 0 <;> simp [biased, TieRule.adjust, neg] <;> omega

theorem dot_row_iff (p v : Row) (y : Int) :
    DotRow p v y ↔ p.size = v.size ∧ q20% dot20 p v = y := by
  change DotRow p v y ↔ p.size = v.size ∧ roundShift (dotSum p v) 20 = y
  rw [roundRem_away]
  constructor
  · rintro ⟨size,q,r,div,clamp⟩
    rw [(signed_quotient_iff _ _ _).mp div]
    exact ⟨size,(clamp_row_iff _ _).mp clamp⟩
  · rintro ⟨size,eq⟩
    exact ⟨size, (roundRem .away 20 (dotSum p v)).1, (roundRem .away 20 (dotSum p v)).2,
      (signed_quotient_iff _ _ _).mpr rfl, (clamp_row_iff _ _).mpr eq⟩

/-- The two stages compose inside a larger checked graph. -/
theorem attention_checked (prob : ProbabilityRows (softmaxExp W scores) p)
    (dot : DotRow p v y) (k : Int → Program α) (tail : Checked W tests (k y) out) :
    Checked W tests ((q20% softmax W scores).bind fun ps => k (q20% dot20 ps v)) out := by
  apply softmax_checked prob
  rw [((dot_row_iff _ _ _).mp dot).2]
  exact tail

/-- A single selected value column, as used in `gqa`. No matrix projection
or random test occurs between these two rounding boundaries. -/
theorem attention_two_stage (prob : ProbabilityRows (softmaxExp W scores) p)
    (dot : DotRow p v y) :
    ((q20% softmax W scores).bind fun ps => .done (q20% dot20 ps v)).eval W.matrices = y :=
  Checked.sound (tests := []) (by simp [Safe])
    (attention_checked prob dot Program.done (.done y))

/-- Equal weights and raw values 0 and 1 separate the two-stage result
from the Euclidean quotient. Negating the values tests the other half tie. -/
theorem equal_weight_half_ties :
    ProbabilityRows #[1,1] #[524288,524288] ∧
    DotRow #[524288,524288] #[0,1] 1 ∧
    DotRow #[524288,524288] #[0,-1] (-1) ∧
    numerator 2 (fun _ => 1) (fun i => i) / mass 2 (fun _ => 1) = 0 := by
  refine ⟨⟨rfl, by decide, ?_⟩, (dot_row_iff ..).mpr (by decide +kernel),
    (dot_row_iff ..).mpr (by decide +kernel), by decide⟩
  intro i hi
  change i < 2 at hi
  rcases (show i = 0 ∨ i = 1 by omega) with rfl | rfl <;> exact ⟨524288, by decide +revert⟩

end Spliff.FullTransformer.Q20
