import PositiveConeGram.Gates
import PositiveConeGram.SchwartzZippel
import PositiveConeGram.Extraction
import PositiveConeGram.TopLevel
import PositiveConeGram.Reduction

/-!
# `PositiveConeGram.GameExtractor` — Constructive Adversary Rewinding & Interactive Knowledge Soundness

Closes the gap between transcript-family soundness (`RowRewindFamily` supplied as a hypothesis) and
interactive / reprogrammable-oracle knowledge extraction against an arbitrary prover strategy
(`FABLE_PAPER_REVIEW.md` §1.3, §5.3, & P0 #3 Theorem 3):

1. **Row-Fiber Double-Counting on `S^{K × τ}` (`sumOverMat_sumOverVec_setMatRow` & `countAnyIsolatedRow_le`)**:
   Proves directly on `sumOverMat S K tau` that for any acceptance indicator `acc : (Nat → Vec) → Bool`,
   the number of accepting challenge matrices isolated in row `a < K` is at most `|S|^{(K - 1) * τ}`,
   and the number isolated in *any* row `a < K` is at most `K * |S|^{(K - 1) * τ}` (`Frac` `≤ K / |S|^τ`).
2. **Constructive Fork & `RowRewindFamily` Synthesis (`exists_distinct_row_fork` & `buildRowRewindFamily`)**:
   Every non-isolated accepting matrix `M0 ∈ S^{K × τ}` of a deterministic (or coin-fixed) prover
   `P_adv` constructively yields `K` distinct row-rewound accepting challenges `M_fork a` differing
   from `M0` only in row `a`, assembling a valid `RowRewindFamily` (and `PerColPublicIoRowRewindFamily`
   whose forks also pass `(V8)`) from `P_adv`'s own accepting transcripts.
3. **Stage-2 Adversary Knowledge Extraction (`adversary_heavy_accept_extracts_witness_or_msis` &
   `adversary_per_column_public_io_extracts_witness_or_msis`)**:
   Whenever `P_adv`'s acceptance fraction over `S^{K × τ}` strictly exceeds
   `romPerQueryGramError K |S| τ = K / |S|^τ + epsGram(|S|, τ)`, pigeonhole + `extracted_lift_unique_or_msis`
   eliminates both the isolated-row event and the bad-`Alpha` Gram event, outputting **either** an
   explicit short MSIS collision (`≤ β_uniq` or `< β_cons`) **or** an extracted witness matrix
   `Wstar` satisfying `A (Wstar a) ≡ C_a (mod q)` and `E(Wstar a) = 0` (or all per-lane affine gate
   booleanity + `(V8)` public output port equations) across **every** `a < K` — with no external
   `RowRewindFamily` premise and no residual bad-`Alpha` exception branch.
4. **Full Two-Stage `(J, Alpha)` Interactive Knowledge Soundness (`two_stage_adversary_knowledge_soundness`)**:
   For any two-stage interactive prover `(P_round2, P_round3)` whose joint acceptance fraction over
   `({0, 1}^M)^nProj × S^{K × τ}` strictly exceeds `K / 2^nProj + K / |S|^τ + epsGram(|S|, τ)`,
   composes pre-`J` reference extraction with `countBadProjEvent_le_K_mul_twoNeg_R` and Stage-2
   extraction to eliminate `hProjSound`, `BadProjEvent`, and bad-`Alpha` branches simultaneously.
-/

namespace PositiveConeGram.GameExtractor

set_option autoImplicit false

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open PositiveConeGram.Extraction
open PositiveConeGram.TopLevel
open PositiveConeGram.SecurityReduction

/-! ## 1. Row-Wise Operations & Alphabet Membership on `S^{K × τ}` -/

/-- Convert column-major `M : Nat → Vec` (`j ↦ col_j`) into row-major `Mat` (`a ↦ j ↦ M j a`). -/
def matOfCols (M : Nat → Vec) : Mat :=
  fun a j => M j a

/-- Extract row `a` across columns of `M : Nat → Vec` (`j ↦ M j a`). -/
def getMatRow (M : Nat → Vec) (a : Nat) : Vec :=
  fun j => M j a

/-- Overwrite row `a` across columns `0 .. tau - 1` of `M : Nat → Vec` with `rowVec : Vec`. -/
def setMatRow (tau : Nat) (M : Nat → Vec) (a : Nat) (rowVec : Vec) : Nat → Vec :=
  fun j => if j < tau then updateAt (M j) a (rowVec j) else M j

/-- Membership predicate for `v : Vec` drawn from `S^n`. -/
def InAlphabetVec (S : List Int) (n : Nat) (v : Vec) : Prop :=
  ∀ i, i < n → v i ∈ S

/-- Membership predicate for `M : Nat → Vec` drawn from `(S^K)^tau`. -/
def InAlphabetMat (S : List Int) (K tau : Nat) (M : Nat → Vec) : Prop :=
  ∀ j, j < tau → ∀ a, a < K → M j a ∈ S

theorem setMatRow_idem (tau : Nat) (M : Nat → Vec) (a : Nat) (r1 r2 : Vec) :
    setMatRow tau (setMatRow tau M a r1) a r2 = setMatRow tau M a r2 := by
  funext j; funext b
  unfold setMatRow updateAt
  by_cases hj : j < tau <;> by_cases hb : b = a <;> simp [hj, hb]

theorem setMatRow_getMatRow (tau : Nat) (M : Nat → Vec) (a : Nat) :
    setMatRow tau M a (getMatRow M a) = M := by
  funext j; funext b
  unfold setMatRow getMatRow updateAt
  by_cases hj : j < tau
  · by_cases hb : b = a
    · subst hb; simp [hj]
    · simp [hj, hb]
  · simp [hj]

theorem setMatRow_updateCol (t : Nat) (M : Nat → Vec) (col : Vec) (a : Nat) (r : Vec) (x : Int) :
    setMatRow (t + 1) (updateCol M t col) a (updateAt r t x) =
      updateCol (setMatRow t M a r) t (updateAt col a x) := by
  funext j; funext b
  unfold setMatRow updateCol updateAt
  by_cases hjt : j = t
  · subst hjt
    have hlt1 : j < j + 1 := by omega
    simp [hlt1]
  · by_cases hlt0 : j < t
    · have hlt1 : j < t + 1 := by omega
      simp [hjt, hlt0, hlt1]
    · have hnlt1 : ¬ (j < t + 1) := by omega
      simp [hjt, hlt0, hnlt1]

theorem inAlphabetMat_setMatRow {S : List Int} {K tau : Nat} {M : Nat → Vec} {a : Nat} {r : Vec}
    (hM : InAlphabetMat S K tau M) (hr : InAlphabetVec S tau r) :
    InAlphabetMat S K tau (setMatRow tau M a r) := by
  intro j hj b hb
  unfold setMatRow updateAt
  simp only [hj, ↓reduceIte]
  by_cases hba : b = a
  · simp [hba, hr j hj]
  · simp [hba, hM j hj b hb]

theorem alphaBounded_of_inAlphabetMat {p : GramParams} {S : List Int} {M : Nat → Vec}
    (hBndS : ∀ x ∈ S, -p.bAlpha ≤ x ∧ x ≤ p.bAlpha)
    (hM : InAlphabetMat S p.K p.tau M) :
    AlphaBounded p (matOfCols M) := by
  intro a ha j hj
  exact hBndS (M j a) (hM j hj a ha)

/-! ## 2. Basic Finite-Sum Algebra & Row-Fiber Double-Counting on `sumOverMat` -/

private theorem listSumNat_const_ge : ∀ (xs : List Int) (c : Nat),
    listSumNat (xs.map (fun _ => c)) = xs.length * c
  | [], _ => by simp [listSumNat]
  | _ :: xs, c => by
    simp only [List.map_cons, listSumNat, listSumNat_const_ge xs c, List.length_cons,
      Nat.add_mul, Nat.one_mul]
    omega

private theorem listSumNat_map_add_ge : ∀ (xs : List Int) (f g : Int → Nat),
    listSumNat (xs.map (fun x => f x + g x)) = listSumNat (xs.map f) + listSumNat (xs.map g)
  | [], _, _ => rfl
  | x :: xs, f, g => by
    simp only [List.map_cons, listSumNat, listSumNat_map_add_ge xs f g]; omega

private theorem listSumNat_map_le_ge : ∀ (xs : List Int) (f g : Int → Nat),
    (∀ x, f x ≤ g x) → listSumNat (xs.map f) ≤ listSumNat (xs.map g)
  | [], _, _, _ => Nat.le_refl _
  | x :: xs, f, g, h => Nat.add_le_add (h x) (listSumNat_map_le_ge xs f g h)

private theorem listSumNat_map_mul_left_ge : ∀ (xs : List Int) (c : Nat) (f : Int → Nat),
    listSumNat (xs.map (fun x => c * f x)) = c * listSumNat (xs.map f)
  | [], _, _ => by simp [listSumNat]
  | x :: xs, c, f => by
    simp only [List.map_cons, listSumNat, listSumNat_map_mul_left_ge xs c f, Nat.mul_add]

private theorem listSumNat_comm_ge : ∀ (xs ys : List Int) (f : Int → Int → Nat),
    listSumNat (xs.map (fun x => listSumNat (ys.map (fun y => f x y)))) =
    listSumNat (ys.map (fun y => listSumNat (xs.map (fun x => f x y))))
  | [], ys, _ => by
    have hz : ∀ zs : List Int, listSumNat (zs.map (fun _ => 0)) = 0 := by
      intro zs; induction zs with | nil => rfl | cons _ zs ih => simp [listSumNat, ih]
    simp [listSumNat, hz]
  | x :: xs, ys, f => by
    simp only [List.map_cons, listSumNat, listSumNat_comm_ge xs ys f, ← listSumNat_map_add_ge]

private theorem sumOverVec_congr_ge (S : List Int) :
    ∀ (k : Nat) (F G : Vec → Nat), (∀ v, F v = G v) → sumOverVec S k F = sumOverVec S k G
  | 0, F, G, h => h _
  | k + 1, F, G, h => by
    simp only [sumOverVec]
    congr 1
    exact List.map_congr_left (fun x _ => sumOverVec_congr_ge S k _ _ (fun v => h (updateAt v k x)))

private theorem sumOverVec_le_ge (S : List Int) :
    ∀ (k : Nat) (F G : Vec → Nat), (∀ v, F v ≤ G v) → sumOverVec S k F ≤ sumOverVec S k G
  | 0, F, G, h => h _
  | k + 1, F, G, h => by
    simp only [sumOverVec]
    exact listSumNat_map_le_ge S _ _ (fun x => sumOverVec_le_ge S k _ _ (fun v => h (updateAt v k x)))

private theorem sumOverVec_add_ge (S : List Int) :
    ∀ (k : Nat) (F G : Vec → Nat),
      sumOverVec S k (fun v => F v + G v) = sumOverVec S k F + sumOverVec S k G
  | 0, _, _ => rfl
  | k + 1, F, G => by
    simp only [sumOverVec]
    have hmap : S.map (fun x => sumOverVec S k (fun v => F (updateAt v k x) + G (updateAt v k x))) =
        S.map (fun x => sumOverVec S k (fun v => F (updateAt v k x)) +
                        sumOverVec S k (fun v => G (updateAt v k x))) :=
      List.map_congr_left (fun x _ => sumOverVec_add_ge S k _ _)
    rw [hmap, listSumNat_map_add_ge]

private theorem sumOverVec_mul_left_ge (S : List Int) :
    ∀ (k c : Nat) (F : Vec → Nat),
      sumOverVec S k (fun v => c * F v) = c * sumOverVec S k F
  | 0, _, _ => rfl
  | k + 1, c, F => by
    simp only [sumOverVec]
    have hmap : S.map (fun x => sumOverVec S k (fun v => c * F (updateAt v k x))) =
        S.map (fun x => c * sumOverVec S k (fun v => F (updateAt v k x))) :=
      List.map_congr_left (fun x _ => sumOverVec_mul_left_ge S k c _)
    rw [hmap, listSumNat_map_mul_left_ge]

private theorem sumOverVec_const_ge (S : List Int) :
    ∀ (k c : Nat), sumOverVec S k (fun _ => c) = (S.length ^ k) * c
  | 0, c => by simp [sumOverVec]
  | k + 1, c => by
    simp only [sumOverVec]
    have hmap : S.map (fun _ => sumOverVec S k (fun _ => c)) = S.map (fun _ => (S.length ^ k) * c) :=
      List.map_congr_left (fun _ _ => sumOverVec_const_ge S k c)
    rw [hmap, listSumNat_const_ge, Nat.pow_succ]
    ac_rfl

private theorem sumOverVec_comm_listSum_ge (S : List Int) (xs : List Int) :
    ∀ (k : Nat) (F : Vec → Int → Nat),
      sumOverVec S k (fun v => listSumNat (xs.map (fun x => F v x))) =
      listSumNat (xs.map (fun x => sumOverVec S k (fun v => F v x)))
  | 0, _ => rfl
  | k + 1, F => by
    simp only [sumOverVec]
    have hmap : S.map (fun y => sumOverVec S k (fun v => listSumNat (xs.map (fun x => F (updateAt v k y) x)))) =
        S.map (fun y => listSumNat (xs.map (fun x => sumOverVec S k (fun v => F (updateAt v k y) x)))) :=
      List.map_congr_left (fun y _ => sumOverVec_comm_listSum_ge S xs k (fun v x => F (updateAt v k y) x))
    rw [hmap, listSumNat_comm_ge]

private theorem sumOverMat_congr_ge (S : List Int) (K : Nat) :
    ∀ (tau : Nat) (F G : (Nat → Vec) → Nat),
      (∀ M, F M = G M) → sumOverMat S K tau F = sumOverMat S K tau G
  | 0, F, G, h => h _
  | t + 1, F, G, h => by
    simp only [sumOverMat]
    exact sumOverVec_congr_ge S K _ _ (fun col =>
      sumOverMat_congr_ge S K t _ _ (fun M => h (updateCol M t col)))

private theorem sumOverMat_le_ge (S : List Int) (K : Nat) :
    ∀ (tau : Nat) (F G : (Nat → Vec) → Nat),
      (∀ M, F M ≤ G M) → sumOverMat S K tau F ≤ sumOverMat S K tau G
  | 0, F, G, h => h _
  | t + 1, F, G, h => by
    simp only [sumOverMat]
    exact sumOverVec_le_ge S K _ _ (fun col =>
      sumOverMat_le_ge S K t _ _ (fun M => h (updateCol M t col)))

private theorem sumOverMat_add_ge (S : List Int) (K : Nat) :
    ∀ (tau : Nat) (F G : (Nat → Vec) → Nat),
      sumOverMat S K tau (fun M => F M + G M) = sumOverMat S K tau F + sumOverMat S K tau G
  | 0, _, _ => rfl
  | t + 1, F, G => by
    simp only [sumOverMat]
    have h1 : (fun col => sumOverMat S K t (fun M => F (updateCol M t col) + G (updateCol M t col))) =
        (fun col => sumOverMat S K t (fun M => F (updateCol M t col)) +
                    sumOverMat S K t (fun M => G (updateCol M t col))) := by
      funext col; exact sumOverMat_add_ge S K t _ _
    rw [h1, sumOverVec_add_ge]

private theorem sumOverMat_const_ge (S : List Int) (K : Nat) :
    ∀ (tau c : Nat), sumOverMat S K tau (fun _ => c) = (S.length ^ (K * tau)) * c
  | 0, c => by simp [sumOverMat]
  | t + 1, c => by
    simp only [sumOverMat]
    rw [sumOverVec_congr_ge S K _ (fun _ => (S.length ^ (K * t)) * c)
          (fun _ => sumOverMat_const_ge S K t c),
        sumOverVec_const_ge, ← Nat.mul_assoc, ← Nat.pow_add]
    have hexp : K + K * t = K * (t + 1) := by rw [Nat.mul_succ]; omega
    rw [hexp]

private theorem sumOverMat_comm_listSum_ge (S : List Int) (xs : List Int) (K : Nat) :
    ∀ (tau : Nat) (F : (Nat → Vec) → Int → Nat),
      sumOverMat S K tau (fun M => listSumNat (xs.map (fun x => F M x))) =
      listSumNat (xs.map (fun x => sumOverMat S K tau (fun M => F M x)))
  | 0, _ => rfl
  | t + 1, F => by
    simp only [sumOverMat]
    rw [sumOverVec_congr_ge S K _
          (fun col => listSumNat (xs.map (fun x => sumOverMat S K t (fun M => F (updateCol M t col) x))))
          (fun col => sumOverMat_comm_listSum_ge S xs K t (fun M x => F (updateCol M t col) x)),
        sumOverVec_comm_listSum_ge]

/-- 1-column double-counting identity: summing `∑_{x ∈ S} H(updateAt col a x)` over `col ∈ S^k`
(`a < k`) equals `|S| * ∑_{col ∈ S^k} H(col)`. -/
theorem sumOverVec_sum_updateAt (S : List Int) :
    ∀ (k a : Nat), a < k → ∀ (H : Vec → Nat),
      sumOverVec S k (fun col => listSumNat (S.map (fun x => H (updateAt col a x)))) =
      S.length * sumOverVec S k H
  | 0, _, ha, _ => by omega
  | m + 1, a, ha, H => by
    simp only [sumOverVec]
    by_cases ham : a = m
    · subst ham
      have hidem : ∀ (v : Vec) (y x : Int), updateAt (updateAt v a y) a x = updateAt v a x := by
        intro v y x; funext i; unfold updateAt; by_cases hi : i = a <;> simp [hi]
      have hinner : ∀ y : Int,
          sumOverVec S a (fun v => listSumNat (S.map (fun x => H (updateAt (updateAt v a y) a x)))) =
          listSumNat (S.map (fun x => sumOverVec S a (fun v => H (updateAt v a x)))) := by
        intro y
        rw [sumOverVec_congr_ge S a _
              (fun v => listSumNat (S.map (fun x => H (updateAt v a x))))
              (fun v => by
                congr 1
                exact List.map_congr_left (fun x _ => by rw [hidem v y x])),
            sumOverVec_comm_listSum_ge]
      have hmap : S.map (fun y =>
          sumOverVec S a (fun v => listSumNat (S.map (fun x => H (updateAt (updateAt v a y) a x))))) =
          S.map (fun _ => listSumNat (S.map (fun x => sumOverVec S a (fun v => H (updateAt v a x))))) :=
        List.map_congr_left (fun y _ => hinner y)
      rw [hmap, listSumNat_const_ge]
    · have ha_lt : a < m := by omega
      have hcomm : ∀ (v : Vec) (y x : Int),
          updateAt (updateAt v m y) a x = updateAt (updateAt v a x) m y := by
        intro v y x; funext i; unfold updateAt
        have hma : m ≠ a := fun h => ham h.symm
        by_cases hia : i = a <;> by_cases him : i = m <;> simp [hia, him, ham, hma]
      have hinner : ∀ y : Int,
          sumOverVec S m (fun v => listSumNat (S.map (fun x => H (updateAt (updateAt v m y) a x)))) =
          S.length * sumOverVec S m (fun v => H (updateAt v m y)) := by
        intro y
        rw [sumOverVec_congr_ge S m _
              (fun v => listSumNat (S.map (fun x => H (updateAt (updateAt v a x) m y))))
              (fun v => by
                congr 1
                exact List.map_congr_left (fun x _ => by rw [hcomm v y x]))]
        exact sumOverVec_sum_updateAt S m a ha_lt (fun w => H (updateAt w m y))
      have hmap : S.map (fun y =>
          sumOverVec S m (fun v => listSumNat (S.map (fun x => H (updateAt (updateAt v m y) a x))))) =
          S.map (fun y => S.length * sumOverVec S m (fun v => H (updateAt v m y))) :=
        List.map_congr_left (fun y _ => hinner y)
      rw [hmap, listSumNat_map_mul_left_ge]

/-- **Matrix Row-Fiber Double-Counting Identity (`sumOverMat_sumOverVec_setMatRow`)**:
For any `a < K`, `tau : Nat`, and `F : (Nat → Vec) → Nat`,
`∑_{M ∈ S^{K × τ}} ∑_{r ∈ S^τ} F(setMatRow τ M a r) = |S|^τ * ∑_{M ∈ S^{K × τ}} F(M)`. -/
theorem sumOverMat_sumOverVec_setMatRow (S : List Int) (K a : Nat) (ha : a < K) :
    ∀ (tau : Nat) (F : (Nat → Vec) → Nat),
      sumOverMat S K tau (fun M => sumOverVec S tau (fun r => F (setMatRow tau M a r))) =
      (S.length ^ tau) * sumOverMat S K tau F
  | 0, F => by
    have h0 : setMatRow 0 (fun _ _ => 0) a (fun _ => 0) = (fun _ _ => 0) := by
      funext j; unfold setMatRow; simp
    simp only [sumOverMat, sumOverVec, h0, Nat.pow_zero, Nat.one_mul]
  | t + 1, F => by
    simp only [sumOverMat, sumOverVec]
    have hcol : ∀ col : Vec,
        sumOverMat S K t (fun M =>
          listSumNat (S.map (fun x =>
            sumOverVec S t (fun r => F (setMatRow (t + 1) (updateCol M t col) a (updateAt r t x)))))) =
        listSumNat (S.map (fun x =>
          (S.length ^ t) * sumOverMat S K t (fun M => F (updateCol M t (updateAt col a x))))) := by
      intro col
      rw [sumOverMat_comm_listSum_ge]
      congr 1
      apply List.map_congr_left; intro x _
      rw [sumOverMat_congr_ge S K t _
            (fun M => sumOverVec S t (fun r => F (updateCol (setMatRow t M a r) t (updateAt col a x))))
            (fun M => sumOverVec_congr_ge S t _ _ (fun r => by rw [setMatRow_updateCol]))]
      exact sumOverMat_sumOverVec_setMatRow S K a ha t (fun M' => F (updateCol M' t (updateAt col a x)))
    rw [sumOverVec_congr_ge S K _ _ hcol,
        sumOverVec_sum_updateAt S K a ha
          (fun col => (S.length ^ t) * sumOverMat S K t (fun M => F (updateCol M t col))),
        sumOverVec_mul_left_ge, ← Nat.mul_assoc, Nat.mul_comm S.length (S.length ^ t), ← Nat.pow_succ]

/-! ## 3. Isolated-Row-Fiber Counting Bound (`≤ K / |S|^τ`) & Constructive Fork Existence -/

/-- Number of accepting row-`a` replacements `r ∈ S^τ` for a given matrix `M : Nat → Vec`. -/
def rowFiberAcceptCount (S : List Int) (tau : Nat) (acc : (Nat → Vec) → Bool)
    (a : Nat) (M : Nat → Vec) : Nat :=
  sumOverVec S tau (fun r => if acc (setMatRow tau M a r) then 1 else 0)

theorem rowFiberAcceptCount_setMatRow (S : List Int) (tau : Nat) (acc : (Nat → Vec) → Bool)
    (a : Nat) (M : Nat → Vec) (r0 : Vec) :
    rowFiberAcceptCount S tau acc a (setMatRow tau M a r0) = rowFiberAcceptCount S tau acc a M := by
  unfold rowFiberAcceptCount
  exact sumOverVec_congr_ge S tau _ _ (fun r => by rw [setMatRow_idem])

/-- Exact count of accepting matrices `M ∈ S^{K × τ}` that are isolated (`≤ 1` accepting point)
in their row-`a` fiber `S^τ`. -/
def countIsolatedRow (S : List Int) (K tau : Nat) (acc : (Nat → Vec) → Bool) (a : Nat) : Nat :=
  sumOverMat S K tau (fun M =>
    if acc M && decide (rowFiberAcceptCount S tau acc a M ≤ 1) then 1 else 0)

/-- Single-row isolated-fiber bound: at most `|S|^{(K - 1) * τ}` matrices in `S^{K × τ}` accept on
an isolated row-`a` fiber (`a < K`, `1 ≤ |S|`). -/
theorem countIsolatedRow_le (S : List Int) (hPos : 1 ≤ S.length)
    (K tau : Nat) (acc : (Nat → Vec) → Bool) (a : Nat) (ha : a < K) :
    countIsolatedRow S K tau acc a ≤ S.length ^ ((K - 1) * tau) := by
  let F : (Nat → Vec) → Nat := fun M =>
    if acc M && decide (rowFiberAcceptCount S tau acc a M ≤ 1) then 1 else 0
  have hid := sumOverMat_sumOverVec_setMatRow S K a ha tau F
  have hinner_le1 : ∀ M : Nat → Vec,
      sumOverVec S tau (fun r => F (setMatRow tau M a r)) ≤ 1 := by
    intro M
    by_cases hle1 : rowFiberAcceptCount S tau acc a M ≤ 1
    · have heq : sumOverVec S tau (fun r => F (setMatRow tau M a r)) =
          rowFiberAcceptCount S tau acc a M := by
        unfold F rowFiberAcceptCount
        apply sumOverVec_congr_ge S tau
        intro r
        have hinv := rowFiberAcceptCount_setMatRow S tau acc a M r
        unfold rowFiberAcceptCount at hinv hle1
        rw [hinv]
        simp [hle1]
      rw [heq]; exact hle1
    · have hz : sumOverVec S tau (fun r => F (setMatRow tau M a r)) = 0 := by
        rw [sumOverVec_congr_ge S tau _ (fun _ => 0) (fun r => by
              unfold F
              rw [rowFiberAcceptCount_setMatRow, decide_eq_false hle1, Bool.and_false]
              rfl),
            sumOverVec_const_ge, Nat.mul_zero]
      rw [hz]; omega
  have hlhs_le : sumOverMat S K tau (fun M => sumOverVec S tau (fun r => F (setMatRow tau M a r))) ≤
      S.length ^ (K * tau) := by
    calc sumOverMat S K tau (fun M => sumOverVec S tau (fun r => F (setMatRow tau M a r)))
        ≤ sumOverMat S K tau (fun _ => 1) := sumOverMat_le_ge S K tau _ _ hinner_le1
      _ = (S.length ^ (K * tau)) * 1 := sumOverMat_const_ge S K tau 1
      _ = S.length ^ (K * tau) := Nat.mul_one _
  rw [hid] at hlhs_le
  have hpow : S.length ^ (K * tau) = (S.length ^ tau) * (S.length ^ ((K - 1) * tau)) := by
    rw [← Nat.pow_add]
    congr 1
    have hK1 : 1 + (K - 1) = K := by omega
    calc K * tau = (1 + (K - 1)) * tau := by rw [hK1]
      _ = tau + (K - 1) * tau := by rw [Nat.add_mul, Nat.one_mul]
  rw [hpow] at hlhs_le
  exact Nat.le_of_mul_le_mul_left hlhs_le (Nat.pow_pos hPos)

/-- Indicator that `M` accepts (`acc M = true`) yet is isolated (`≤ 1`) in at least one row `a < K`. -/
def anyIsolatedRowBool (S : List Int) (K tau : Nat) (acc : (Nat → Vec) → Bool) (M : Nat → Vec) : Bool :=
  acc M && anyRangeBool K (fun a => decide (rowFiberAcceptCount S tau acc a M ≤ 1))

/-- Indicator that `M` accepts (`acc M = true`) and has `≥ 2` accepting points in EVERY row `a < K`. -/
def nonIsolatedAcceptBool (S : List Int) (K tau : Nat) (acc : (Nat → Vec) → Bool) (M : Nat → Vec) : Bool :=
  acc M && allRangeBool K (fun a => decide (2 ≤ rowFiberAcceptCount S tau acc a M))

def countAnyIsolatedRow (S : List Int) (K tau : Nat) (acc : (Nat → Vec) → Bool) : Nat :=
  sumOverMat S K tau (fun M => if anyIsolatedRowBool S K tau acc M then 1 else 0)

def countNonIsolatedAccept (S : List Int) (K tau : Nat) (acc : (Nat → Vec) → Bool) : Nat :=
  sumOverMat S K tau (fun M => if nonIsolatedAcceptBool S K tau acc M then 1 else 0)

/-- Union bound across all `K` rows: at most `K * |S|^{(K - 1) * τ}` matrices in `S^{K × τ}` accept
on an isolated fiber in any row (`Frac` `≤ K / |S|^τ`). -/
theorem countAnyIsolatedRow_le (S : List Int) (hPos : 1 ≤ S.length)
    (K tau : Nat) (acc : (Nat → Vec) → Bool) :
    countAnyIsolatedRow S K tau acc ≤ K * (S.length ^ ((K - 1) * tau)) ∧
    Frac.ofDiv (countAnyIsolatedRow S K tau acc) (S.length ^ (K * tau)) ≤
      Frac.ofDiv K (S.length ^ tau) := by
  by_cases hK0 : K = 0
  · subst hK0
    have hcnt0 : countAnyIsolatedRow S 0 tau acc = 0 := by
      unfold countAnyIsolatedRow anyIsolatedRowBool
      rw [sumOverMat_congr_ge S 0 tau _ (fun _ => 0) (fun M => by simp [anyRangeBool]),
          sumOverMat_const_ge, Nat.mul_zero]
    rw [hcnt0, Nat.zero_mul]
    refine ⟨Nat.le_refl 0, ?_⟩
    have hd2 : 0 < S.length ^ tau := Nat.pow_pos hPos
    simp [Frac.ofDiv, hd2, Frac.le_def]
  · have hK1 : 1 ≤ K := by omega
    have hPref : ∀ k, k ≤ K →
        sumOverMat S K tau
          (fun M => if acc M && anyRangeBool k (fun a => decide (rowFiberAcceptCount S tau acc a M ≤ 1))
                    then 1 else 0) ≤
        k * (S.length ^ ((K - 1) * tau)) := by
      intro k hk
      induction k with
      | zero =>
        rw [sumOverMat_congr_ge S K tau _ (fun _ => 0) (fun M => by simp [anyRangeBool]),
            sumOverMat_const_ge, Nat.mul_zero, Nat.zero_mul]
        exact Nat.le_refl 0
      | succ m ihm =>
        have hpt : ∀ M : Nat → Vec,
            (if acc M && anyRangeBool (m + 1) (fun a => decide (rowFiberAcceptCount S tau acc a M ≤ 1))
             then 1 else 0) ≤
            (if acc M && anyRangeBool m (fun a => decide (rowFiberAcceptCount S tau acc a M ≤ 1))
             then 1 else 0) +
            (if acc M && decide (rowFiberAcceptCount S tau acc m M ≤ 1) then 1 else 0) := by
          intro M
          have hb : ∀ (a b c : Bool),
              (if a && (b || c) then 1 else 0) ≤ (if a && b then 1 else 0) + (if a && c then 1 else 0) := by
            intro a b c; cases a <;> cases b <;> cases c <;> decide
          exact hb (acc M) (anyRangeBool m (fun a => decide (rowFiberAcceptCount S tau acc a M ≤ 1)))
            (decide (rowFiberAcceptCount S tau acc m M ≤ 1))
        calc sumOverMat S K tau
               (fun M => if acc M && anyRangeBool (m + 1) (fun a => decide (rowFiberAcceptCount S tau acc a M ≤ 1))
                         then 1 else 0)
            ≤ sumOverMat S K tau
                (fun M => (if acc M && anyRangeBool m (fun a => decide (rowFiberAcceptCount S tau acc a M ≤ 1))
                           then 1 else 0) +
                          (if acc M && decide (rowFiberAcceptCount S tau acc m M ≤ 1) then 1 else 0)) :=
                sumOverMat_le_ge S K tau _ _ hpt
          _ = sumOverMat S K tau
                (fun M => if acc M && anyRangeBool m (fun a => decide (rowFiberAcceptCount S tau acc a M ≤ 1))
                          then 1 else 0) +
              countIsolatedRow S K tau acc m :=
                sumOverMat_add_ge S K tau _ _
          _ ≤ m * (S.length ^ ((K - 1) * tau)) + S.length ^ ((K - 1) * tau) :=
                Nat.add_le_add (ihm (by omega)) (countIsolatedRow_le S hPos K tau acc m (by omega))
          _ = (m + 1) * (S.length ^ ((K - 1) * tau)) := by rw [Nat.add_mul, Nat.one_mul]
    have hCnt : countAnyIsolatedRow S K tau acc ≤ K * (S.length ^ ((K - 1) * tau)) :=
      hPref K (Nat.le_refl K)
    refine ⟨hCnt, ?_⟩
    have hd1 : 0 < S.length ^ (K * tau) := Nat.pow_pos hPos
    have hd2 : 0 < S.length ^ tau := Nat.pow_pos hPos
    unfold Frac.ofDiv
    simp only [hd1, hd2, ↓reduceDIte, Frac.le_def]
    have hpow : (S.length ^ ((K - 1) * tau)) * (S.length ^ tau) = S.length ^ (K * tau) := by
      rw [← Nat.pow_add]
      congr 1
      have h1 : (K - 1) * tau + tau = ((K - 1) + 1) * tau := by rw [Nat.add_mul, Nat.one_mul]
      rw [h1]
      have h2 : K - 1 + 1 = K := by omega
      rw [h2]
    calc countAnyIsolatedRow S K tau acc * (S.length ^ tau)
        ≤ (K * (S.length ^ ((K - 1) * tau))) * (S.length ^ tau) := Nat.mul_le_mul_right _ hCnt
      _ = K * ((S.length ^ ((K - 1) * tau)) * (S.length ^ tau)) := Nat.mul_assoc _ _ _
      _ = K * (S.length ^ (K * tau)) := by rw [hpow]

/-- Partition bound: every accepting matrix is either non-isolated in all `K` rows or isolated in
at least one row `a < K`. -/
theorem acceptCount_le_nonIsolated_add_isolated (S : List Int) (K tau : Nat)
    (acc : (Nat → Vec) → Bool) :
    sumOverMat S K tau (fun M => if acc M then 1 else 0) ≤
      countNonIsolatedAccept S K tau acc + countAnyIsolatedRow S K tau acc := by
  unfold countNonIsolatedAccept countAnyIsolatedRow
  rw [← sumOverMat_add_ge]
  apply sumOverMat_le_ge
  intro M
  by_cases hAcc : acc M = true
  · by_cases hAll : allRangeBool K (fun a => decide (2 ≤ rowFiberAcceptCount S tau acc a M)) = true
    · unfold nonIsolatedAcceptBool anyIsolatedRowBool
      rw [hAcc, hAll]
      simp
    · have hAny : anyRangeBool K (fun a => decide (rowFiberAcceptCount S tau acc a M ≤ 1)) = true := by
        rw [anyRangeBool_eq_true_iff]
        have hnot : ¬ ∀ a, a < K → decide (2 ≤ rowFiberAcceptCount S tau acc a M) = true := by
          intro hall
          exact hAll ((allRangeBool_eq_true_iff K _).mpr hall)
        obtain ⟨a, ha_not⟩ := Classical.not_forall.mp hnot
        obtain ⟨ha, hndec⟩ := Classical.not_imp.mp ha_not
        refine ⟨a, ha, decide_eq_true ?_⟩
        by_cases h2 : 2 ≤ rowFiberAcceptCount S tau acc a M
        · exact False.elim (hndec (decide_eq_true h2))
        · omega
      unfold nonIsolatedAcceptBool anyIsolatedRowBool
      rw [hAcc, hAny]
      simp
  · unfold nonIsolatedAcceptBool anyIsolatedRowBool
    cases h : acc M
    · simp
    · exact False.elim (hAcc h)

/-! ### Constructive Witness Extraction from Positive Finite Sums -/

private theorem exists_of_listSumNat_map_pos :
    ∀ (xs : List Int) (f : Int → Nat),
      0 < listSumNat (xs.map f) → ∃ x ∈ xs, 0 < f x
  | [], _, h => by simp [listSumNat] at h
  | x :: xs, f, h => by
    simp only [List.map_cons, listSumNat] at h
    by_cases hfx : 0 < f x
    · exact ⟨x, List.mem_cons_self, hfx⟩
    · have hrest : 0 < listSumNat (xs.map f) := by omega
      obtain ⟨y, hy, hfy⟩ := exists_of_listSumNat_map_pos xs f hrest
      exact ⟨y, List.mem_cons_of_mem x hy, hfy⟩

theorem exists_of_sumOverVec_pos (S : List Int) :
    ∀ (n : Nat) (F : Vec → Nat),
      0 < sumOverVec S n F → ∃ v : Vec, InAlphabetVec S n v ∧ 0 < F v
  | 0, F, h => ⟨fun _ => 0, fun _ hi => by omega, h⟩
  | k + 1, F, h => by
    simp only [sumOverVec] at h
    obtain ⟨x, hxS, hsub⟩ := exists_of_listSumNat_map_pos S _ h
    obtain ⟨v, hvS, hFv⟩ := exists_of_sumOverVec_pos S k (fun v => F (updateAt v k x)) hsub
    refine ⟨updateAt v k x, ?_, hFv⟩
    intro i hi
    unfold updateAt
    by_cases hik : i = k
    · simp [hik, hxS]
    · simp [hik, hvS i (by omega)]

theorem exists_of_sumOverMat_pos (S : List Int) (K : Nat) :
    ∀ (tau : Nat) (F : (Nat → Vec) → Nat),
      0 < sumOverMat S K tau F → ∃ M : Nat → Vec, InAlphabetMat S K tau M ∧ 0 < F M
  | 0, F, h => ⟨fun _ _ => 0, fun _ hj _ _ => by omega, h⟩
  | t + 1, F, h => by
    simp only [sumOverMat] at h
    obtain ⟨col, hcolS, hsub⟩ := exists_of_sumOverVec_pos S K _ h
    obtain ⟨M, hMS, hFM⟩ := exists_of_sumOverMat_pos S K t (fun M => F (updateCol M t col)) hsub
    refine ⟨updateCol M t col, ?_, hFM⟩
    intro j hj a ha
    unfold updateCol
    by_cases hjt : j = t
    · simp [hjt, hcolS a ha]
    · simp [hjt, hMS j (by omega) a ha]

private theorem nodup_listSum_eq_le_one :
    ∀ (xs : List Int), xs.Nodup → ∀ (target : Int),
      listSumNat (xs.map (fun x => if decide (x = target) then 1 else 0)) ≤ 1
  | [], _, _ => Nat.zero_le 1
  | x :: xs, hnd, target => by
    obtain ⟨hx_not_mem, hnd_xs⟩ := List.nodup_cons.mp hnd
    simp only [List.map_cons, listSumNat]
    by_cases hxt : x = target
    · subst hxt
      have hzero : listSumNat (xs.map (fun y => if decide (y = x) then 1 else 0)) = 0 := by
        have hmap : xs.map (fun y => if decide (y = x) then 1 else 0) = xs.map (fun _ => 0) :=
          List.map_congr_left (fun y hy => by
            have hne : y ≠ x := fun heq => hx_not_mem (heq ▸ hy)
            simp [hne])
        rw [hmap, listSumNat_const_ge, Nat.mul_zero]
      rw [hzero]
      simp
    · simp only [hxt, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
      exact nodup_listSum_eq_le_one xs hnd_xs target

/-- Decidable coordinatewise equality indicator on `[0, tau)`. -/
def sameVecBool (tau : Nat) (r0 r : Vec) : Bool :=
  allRangeBool tau (fun j => decide (r j = r0 j))

private theorem sumOverVec_sameVecBool_le_one (S : List Int) (hNodup : S.Nodup) :
    ∀ (tau : Nat) (r0 : Vec),
      sumOverVec S tau (fun r => if sameVecBool tau r0 r then 1 else 0) ≤ 1
  | 0, _ => by simp [sumOverVec, sameVecBool, allRangeBool]
  | t + 1, r0 => by
    simp only [sumOverVec]
    have hpt : ∀ x : Int,
        sumOverVec S t (fun r => if sameVecBool (t + 1) r0 (updateAt r t x) then 1 else 0) ≤
        if decide (x = r0 t) then 1 else 0 := by
      intro x
      by_cases hxt : x = r0 t
      · simp only [hxt, decide_true, ↓reduceIte]
        calc sumOverVec S t (fun r => if sameVecBool (t + 1) r0 (updateAt r t (r0 t)) then 1 else 0)
            ≤ sumOverVec S t (fun r => if sameVecBool t r0 r then 1 else 0) := by
              apply sumOverVec_le_ge
              intro r
              have hsame_eq : sameVecBool (t + 1) r0 (updateAt r t (r0 t)) = sameVecBool t r0 r := by
                unfold sameVecBool
                simp only [allRangeBool]
                have hlast : decide (updateAt r t (r0 t) t = r0 t) = true := by
                  unfold updateAt; simp
                rw [hlast, Bool.and_true, Bool.eq_iff_iff, allRangeBool_eq_true_iff, allRangeBool_eq_true_iff]
                constructor
                · intro h j hj
                  have hne : j ≠ t := by omega
                  have hj_eq := h j hj
                  unfold updateAt at hj_eq
                  simpa [hne] using hj_eq
                · intro h j hj
                  have hne : j ≠ t := by omega
                  unfold updateAt
                  simpa [hne] using h j hj
              rw [hsame_eq]; exact Nat.le_refl _
          _ ≤ 1 := sumOverVec_sameVecBool_le_one S hNodup t r0
      · simp only [hxt, decide_false, Bool.false_eq_true, ↓reduceIte]
        have hz : sumOverVec S t (fun r => if sameVecBool (t + 1) r0 (updateAt r t x) then 1 else 0) = 0 := by
          rw [sumOverVec_congr_ge S t _ (fun _ => 0) (fun r => by
                unfold sameVecBool
                simp only [allRangeBool, updateAt, ↓reduceIte, hxt, decide_false, Bool.and_false]
                rfl),
              sumOverVec_const_ge, Nat.mul_zero]
        omega
    exact Nat.le_trans (listSumNat_map_le_ge S _ _ hpt) (nodup_listSum_eq_le_one S hNodup (r0 t))

/-- **Constructive Distinct Row-Fork Lemma (`exists_distinct_row_fork`)**:
Whenever `S.Nodup` and `2 ≤ rowFiberAcceptCount S tau acc a M`, there exists an accepting row
replacement `rFork ∈ S^τ` differing from row `a` of `M` at some column `jStar < tau`! -/
theorem exists_distinct_row_fork (S : List Int) (hNodup : S.Nodup)
    (tau : Nat) (acc : (Nat → Vec) → Bool) (a : Nat) (M : Nat → Vec)
    (hHeavy : 2 ≤ rowFiberAcceptCount S tau acc a M) :
    ∃ (rFork : Vec) (jStar : Nat),
      InAlphabetVec S tau rFork ∧
      jStar < tau ∧
      rFork jStar ≠ M jStar a ∧
      acc (setMatRow tau M a rFork) = true ∧
      (List.range tau).find? (fun j => rFork j != M j a) = some jStar := by
  let r0 := getMatRow M a
  have hsplit : rowFiberAcceptCount S tau acc a M =
      sumOverVec S tau (fun r => if acc (setMatRow tau M a r) && !sameVecBool tau r0 r then 1 else 0) +
      sumOverVec S tau (fun r => if acc (setMatRow tau M a r) && sameVecBool tau r0 r then 1 else 0) := by
    unfold rowFiberAcceptCount
    rw [← sumOverVec_add_ge]
    apply sumOverVec_congr_ge
    intro r
    cases acc (setMatRow tau M a r) <;> cases sameVecBool tau r0 r <;> rfl
  have hsame_le1 :
      sumOverVec S tau (fun r => if acc (setMatRow tau M a r) && sameVecBool tau r0 r then 1 else 0) ≤ 1 := by
    calc sumOverVec S tau (fun r => if acc (setMatRow tau M a r) && sameVecBool tau r0 r then 1 else 0)
        ≤ sumOverVec S tau (fun r => if sameVecBool tau r0 r then 1 else 0) :=
          sumOverVec_le_ge S tau _ _ (fun r => by
            cases acc (setMatRow tau M a r) <;> cases sameVecBool tau r0 r <;> decide)
      _ ≤ 1 := sumOverVec_sameVecBool_le_one S hNodup tau r0
  have hdiff_pos :
      0 < sumOverVec S tau (fun r => if acc (setMatRow tau M a r) && !sameVecBool tau r0 r then 1 else 0) := by
    omega
  obtain ⟨rFork, hrS, hpos⟩ := exists_of_sumOverVec_pos S tau _ hdiff_pos
  have hboth : (acc (setMatRow tau M a rFork) && !sameVecBool tau r0 rFork) = true := by
    cases h : (acc (setMatRow tau M a rFork) && !sameVecBool tau r0 rFork)
    · rw [h] at hpos; simp at hpos
    · rfl
  obtain ⟨hacc, hnsame⟩ := Bool.and_eq_true_iff.mp hboth
  have hsame_f : sameVecBool tau r0 rFork = false := by
    cases h : sameVecBool tau r0 rFork
    · rfl
    · rw [h] at hnsame; simp at hnsame
  have hnot_all : ¬ ∀ j, j < tau → rFork j = M j a := by
    intro hall
    have ht : sameVecBool tau r0 rFork = true := by
      unfold sameVecBool
      rw [allRangeBool_eq_true_iff]
      intro j hj
      exact decide_eq_true (hall j hj)
    rw [ht] at hsame_f; cases hsame_f
  obtain ⟨j0, hj0_not⟩ := Classical.not_forall.mp hnot_all
  obtain ⟨hj0, hne0⟩ := Classical.not_imp.mp hj0_not
  cases hfind : (List.range tau).find? (fun j => rFork j != M j a) with
  | none =>
    exfalso
    have hf := List.find?_eq_none.mp hfind j0 (List.mem_range.mpr hj0)
    have ht : (rFork j0 != M j0 a) = true := bne_iff_ne.mpr hne0
    rw [ht] at hf; simp at hf
  | some jStar =>
    have hp : (fun j => rFork j != M j a) jStar = true :=
      List.find?_some (p := fun j => rFork j != M j a) hfind
    exact ⟨rFork, jStar, hrS,
      List.mem_range.mp (List.mem_of_find?_eq_some hfind),
      bne_iff_ne.mp hp,
      hacc, hfind⟩

/-! ## 4. Executable Verifier Bridges & Constructive `RowRewindFamily` Synthesis -/

/-- Executable `Bool` check equivalent to `AcceptGram p spec A J C Y G Alpha W'`. -/
def checkGramBool (p : GramParams) (spec : PositiveConeSpec p.M) (A J : Mat)
    (C Y : Nat → Vec) (G Alpha : Mat) (W' : Nat → Vec) : Bool :=
  let v1 := allRangeBool p.K (fun a => decide (sq p.nProj (Y a) ≤ p.bProj * p.bProj))
  let v2 := allRangeBool p.K (fun a => allRangeBool p.K (fun b => decide (G a b = G b a)))
  let v3 := allRangeBool p.tau (fun j => decide (sq p.M (W' j) ≤ bCol p * bCol p))
  let v4 := allRangeBool (nSis p) (fun k => allRangeBool p.tau (fun j =>
    decide (ip p.M (A k) (W' j) % (p.q : Int) = sumR p.K (fun a => C a k * Alpha a j) % (p.q : Int))))
  let v5 := allRangeBool p.nProj (fun r => allRangeBool p.tau (fun j =>
    decide (ip p.M (J r) (W' j) % (p.q : Int) = sumR p.K (fun a => Y a r * Alpha a j) % (p.q : Int))))
  let v6 := allRangeBool p.tau (fun j =>
    decide (ip p.M spec.ell (W' j) = sumR p.K (fun a => G a a * Alpha a j)))
  let v7 := allRangeBool p.tau (fun j1 => allRangeBool p.tau (fun j2 =>
    decide (quadForm p.M spec.Q (W' j1) (W' j2) =
            sumR p.K (fun a => sumR p.K (fun b => Alpha a j1 * (G a b * Alpha b j2))))))
  v1 && v2 && v3 && v4 && v5 && v6 && v7

theorem checkGramBool_eq_true_iff (p : GramParams) (spec : PositiveConeSpec p.M) (A J : Mat)
    (C Y : Nat → Vec) (G Alpha : Mat) (W' : Nat → Vec) :
    checkGramBool p spec A J C Y G Alpha W' = true ↔
      AcceptGram p spec A J C Y G Alpha W' := by
  unfold checkGramBool AcceptGram AcceptV1ToV6 AcceptV1 AcceptV2 IsSymm
    AcceptV3 AcceptV4 AcceptV5 AcceptV6 AcceptV7
  simp only [Bool.and_eq_true, allRangeBool_eq_true_iff, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩
    refine ⟨⟨h1, ?_, h3, ?_, ?_, h6⟩, ?_⟩
    · intro a b ha hb; exact h2 a ha b hb
    · intro k hk j hj; exact h4 k hk j hj
    · intro r hr j hj; exact h5 r hr j hj
    · intro j1 hj1 j2 hj2; exact h7 j1 hj1 j2 hj2
  · rintro ⟨⟨h1, h2, h3, h4, h5, h6⟩, h7⟩
    refine ⟨⟨⟨⟨⟨⟨h1, ?_⟩, h3⟩, ?_⟩, ?_⟩, h6⟩, ?_⟩
    · intro a ha b hb; exact h2 a b ha hb
    · intro k hk j hj; exact h4 k hk j hj
    · intro r hr j hj; exact h5 r hr j hj
    · intro j1 hj1 j2 hj2; exact h7 j1 hj1 j2 hj2

/-- Executable `Bool` check equivalent to `AcceptPerColPublicIoGram` (`(V1)–(V8)`). -/
def checkPerColPublicIoGramBool (p : GramParams) (N nPub : Nat) (L : Mat) (c_col : Nat → Vec)
    (L_pub : Mat) (pubTarget : Nat → Vec)
    (A J : Mat) (C Y : Nat → Vec) (Gaff Alpha : Mat) (W' : Nat → Vec) : Bool :=
  let v1 := allRangeBool p.K (fun a => decide (sq p.nProj (Y a) ≤ p.bProj * p.bProj))
  let v2 := allRangeBool p.K (fun a => allRangeBool p.K (fun b => decide (Gaff a b = Gaff b a)))
  let v3 := allRangeBool p.tau (fun j => decide (sq p.M (W' j) ≤ bCol p * bCol p))
  let v4 := allRangeBool (nSis p) (fun k => allRangeBool p.tau (fun j =>
    decide (ip p.M (A k) (W' j) % (p.q : Int) = sumR p.K (fun a => C a k * Alpha a j) % (p.q : Int))))
  let v5 := allRangeBool p.nProj (fun r => allRangeBool p.tau (fun j =>
    decide (ip p.M (J r) (W' j) % (p.q : Int) = sumR p.K (fun a => Y a r * Alpha a j) % (p.q : Int))))
  let v6 := allRangeBool p.tau (fun j =>
    decide (sumR N (fun r => foldedPerColAffineWire p.M p.K L c_col Alpha W' j r) =
            sumR p.K (fun a => Gaff a a * Alpha a j)))
  let v7 := allRangeBool p.tau (fun j1 => allRangeBool p.tau (fun j2 =>
    decide (ip N (foldedPerColAffineWire p.M p.K L c_col Alpha W' j1)
                 (foldedPerColAffineWire p.M p.K L c_col Alpha W' j2) =
            sumR p.K (fun a => sumR p.K (fun b => Alpha a j1 * (Gaff a b * Alpha b j2))))))
  let v8 := allRangeBool nPub (fun p_idx => allRangeBool p.tau (fun j =>
    decide (ip p.M (L_pub p_idx) (W' j) = sumR p.K (fun a => pubTarget a p_idx * Alpha a j))))
  v1 && v2 && v3 && v4 && v5 && v6 && v7 && v8

theorem checkPerColPublicIoGramBool_eq_true_iff (p : GramParams) (N nPub : Nat)
    (L : Mat) (c_col : Nat → Vec) (L_pub : Mat) (pubTarget : Nat → Vec)
    (A J : Mat) (C Y : Nat → Vec) (Gaff Alpha : Mat) (W' : Nat → Vec) :
    checkPerColPublicIoGramBool p N nPub L c_col L_pub pubTarget A J C Y Gaff Alpha W' = true ↔
      AcceptPerColPublicIoGram p N nPub L c_col L_pub pubTarget A J C Y Gaff Alpha W' := by
  unfold checkPerColPublicIoGramBool AcceptPerColPublicIoGram AcceptPerColV1ToV6
    AcceptV1 AcceptV2 IsSymm AcceptV3 AcceptV4 AcceptV5 AcceptPerColV6 AcceptPerColV7 AcceptV8
  simp only [Bool.and_eq_true, allRangeBool_eq_true_iff, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩
    refine ⟨⟨h1, ?_, h3, ?_, ?_, h6⟩, ?_, ?_⟩
    · intro a b ha hb; exact h2 a ha b hb
    · intro k hk j hj; exact h4 k hk j hj
    · intro r hr j hj; exact h5 r hr j hj
    · intro j1 hj1 j2 hj2; exact h7 j1 hj1 j2 hj2
    · intro p_idx hp j hj; exact h8 p_idx hp j hj
  · rintro ⟨⟨h1, h2, h3, h4, h5, h6⟩, h7, h8⟩
    refine ⟨⟨⟨⟨⟨⟨⟨h1, ?_⟩, h3⟩, ?_⟩, ?_⟩, h6⟩, ?_⟩, ?_⟩
    · intro a ha b hb; exact h2 a b ha hb
    · intro k hk j hj; exact h4 k hk j hj
    · intro r hr j hj; exact h5 r hr j hj
    · intro j1 hj1 j2 hj2; exact h7 j1 hj1 j2 hj2
    · intro p_idx hp j hj; exact h8 p_idx hp j hj

/-- Challenge alphabet admissibility for `S` against `p : GramParams`:
1. `S.Nodup` and `2 ≤ S.length`,
2. Every element of `S` lies in `[-p.bAlpha, p.bAlpha]`,
3. `2 * p.bAlpha ≤ p.deltaMax`, and
4. Every difference magnitude `1 ≤ d ≤ p.deltaMax` is coprime to `p.q`. -/
def ValidChallengeAlphabet (p : GramParams) (S : List Int) : Prop :=
  S.Nodup ∧
  2 ≤ S.length ∧
  (∀ x ∈ S, -p.bAlpha ≤ x ∧ x ≤ p.bAlpha) ∧
  2 * p.bAlpha ≤ p.deltaMax ∧
  (∀ d : Nat, 1 ≤ d → d ≤ p.deltaMax.toNat → Nat.gcd d p.q = 1)

private theorem delta_props_of_alphabet {p : GramParams} {S : List Int}
    (hAlph : ValidChallengeAlphabet p S) {x1 x0 : Int}
    (hx1 : x1 ∈ S) (hx0 : x0 ∈ S) (hne : x1 ≠ x0) :
    x1 - x0 ≠ 0 ∧
    (-p.deltaMax ≤ x1 - x0 ∧ x1 - x0 ≤ p.deltaMax) ∧
    Nat.gcd (x1 - x0).natAbs p.q = 1 := by
  obtain ⟨_, _, hBnd, h2Ba, hCop⟩ := hAlph
  have b1 := hBnd x1 hx1
  have b0 := hBnd x0 hx0
  have hd_ne : x1 - x0 ≠ 0 := by omega
  have hd_bnd : -p.deltaMax ≤ x1 - x0 ∧ x1 - x0 ≤ p.deltaMax := by omega
  refine ⟨hd_ne, hd_bnd, ?_⟩
  apply hCop (x1 - x0).natAbs (Int.natAbs_pos.mpr hd_ne)
  have hdm_nn : 0 ≤ p.deltaMax := by omega
  have habs_le : ((x1 - x0).natAbs : Int) ≤ p.deltaMax := by
    cases h : x1 - x0 with
    | ofNat n =>
      change ((n : Nat) : Int) ≤ p.deltaMax
      have hn : (n : Int) = x1 - x0 := h.symm
      omega
    | negSucc n =>
      change ((n + 1 : Nat) : Int) ≤ p.deltaMax
      rw [Int.negSucc_eq] at h
      omega
  have hdm_eq : ((p.deltaMax.toNat : Nat) : Int) = p.deltaMax := Int.toNat_of_nonneg hdm_nn
  rw [← hdm_eq] at habs_le
  exact Int.ofNat_le.mp habs_le

private theorem sumR_comm_ge (n m : Nat) (f : Nat → Nat → Int) :
    sumR n (fun i => sumR m (fun j => f i j)) = sumR m (fun j => sumR n (fun i => f i j)) := by
  induction n with
  | zero =>
    have hz : ∀ k, sumR k (fun _ => (0 : Int)) = 0 := by
      intro k; induction k with | zero => rfl | succ k ih => simp [sumR, ih]
    simp [sumR, hz]
  | succ n ih => simp only [sumR, ih, sumR_add_ext]

private theorem frac_le_add_right (x y : Frac) : x ≤ x + y := by
  rw [Frac.le_def]
  show x.num * (x.den * y.den) ≤ (x.num * y.den + y.num * x.den) * x.den
  rw [Nat.add_mul]
  have heq : x.num * (x.den * y.den) = x.num * y.den * x.den := by ac_rfl
  rw [heq]
  exact Nat.le_add_right _ _

/-- Synthesize a `RowRewindFamily` directly from any non-isolated accepting challenge matrix `M0`
of a Stage-2 prover `P_adv : Mat → (Nat → Vec)`. -/
noncomputable def buildRowRewindFamily
    (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (G : Mat)
    (P_adv : Mat → (Nat → Vec))
    (hAlph : ValidChallengeAlphabet p S)
    (M0 : Nat → Vec) (hM0 : InAlphabetMat S p.K p.tau M0)
    (hNonIso : nonIsolatedAcceptBool S p.K p.tau
      (fun M => checkGramBool p spec A J C Y G (matOfCols M) (P_adv (matOfCols M))) M0 = true) :
    RowRewindFamily p spec A J C Y G (matOfCols M0) (P_adv (matOfCols M0)) :=
  let acc : (Nat → Vec) → Bool :=
    fun M => checkGramBool p spec A J C Y G (matOfCols M) (P_adv (matOfCols M))
  have hAllHeavy : ∀ a, a < p.K → 2 ≤ rowFiberAcceptCount S p.tau acc a M0 := by
    unfold nonIsolatedAcceptBool at hNonIso
    obtain ⟨_, hall⟩ := Bool.and_eq_true_iff.mp hNonIso
    intro a ha
    exact of_decide_eq_true ((allRangeBool_eq_true_iff p.K _).mp hall a ha)
  let forkData : (a : Nat) → a < p.K →
      { rj : Vec × Nat // InAlphabetVec S p.tau rj.1 ∧ rj.2 < p.tau ∧
        rj.1 rj.2 ≠ M0 rj.2 a ∧ acc (setMatRow p.tau M0 a rj.1) = true } :=
    fun a ha =>
      let hex := exists_distinct_row_fork S hAlph.1 p.tau acc a M0 (hAllHeavy a ha)
      let r := Classical.choose hex
      let hexJ := Classical.choose_spec hex
      let j := Classical.choose hexJ
      let hp := Classical.choose_spec hexJ
      ⟨(r, j), ⟨hp.1, hp.2.1, hp.2.2.1, hp.2.2.2.1⟩⟩
  let rForkOf : Nat → Vec := fun a =>
    if ha : a < p.K then (forkData a ha).1.1 else fun _ => 0
  let jStarOf : Nat → Nat := fun a =>
    if ha : a < p.K then (forkData a ha).1.2 else 0
  let MForkOf : Nat → (Nat → Vec) := fun a => setMatRow p.tau M0 a (rForkOf a)
  { jStar := jStarOf
    AlphaFork := fun a => matOfCols (MForkOf a)
    WFork := fun a => P_adv (matOfCols (MForkOf a))
    jStar_lt := fun a ha => by
      dsimp only [jStarOf]; simp only [ha, ↓reduceDIte]; exact (forkData a ha).2.2.1
    same_other := fun a ha b _ hba => by
      dsimp only [MForkOf, matOfCols, setMatRow, jStarOf]
      simp only [ha, ↓reduceDIte]
      have hj : (forkData a ha).1.2 < p.tau := (forkData a ha).2.2.1
      simp [hj, updateAt, hba]
    delta_ne_zero := fun a ha => by
      dsimp only [MForkOf, matOfCols, setMatRow, jStarOf, rForkOf]
      simp only [ha, ↓reduceDIte]
      have hj : (forkData a ha).1.2 < p.tau := (forkData a ha).2.2.1
      simp only [hj, ↓reduceIte, updateAt]
      exact (delta_props_of_alphabet hAlph
        ((forkData a ha).2.1 _ hj) (hM0 _ hj a ha) (forkData a ha).2.2.2.1).1
    delta_bnd := fun a ha => by
      dsimp only [MForkOf, matOfCols, setMatRow, jStarOf, rForkOf]
      simp only [ha, ↓reduceDIte]
      have hj : (forkData a ha).1.2 < p.tau := (forkData a ha).2.2.1
      simp only [hj, ↓reduceIte, updateAt]
      exact (delta_props_of_alphabet hAlph
        ((forkData a ha).2.1 _ hj) (hM0 _ hj a ha) (forkData a ha).2.2.2.1).2.1
    delta_coprime := fun a ha => by
      dsimp only [MForkOf, matOfCols, setMatRow, jStarOf, rForkOf]
      simp only [ha, ↓reduceDIte]
      have hj : (forkData a ha).1.2 < p.tau := (forkData a ha).2.2.1
      simp only [hj, ↓reduceIte, updateAt]
      exact (delta_props_of_alphabet hAlph
        ((forkData a ha).2.1 _ hj) (hM0 _ hj a ha) (forkData a ha).2.2.2.1).2.2
    forks_accept := fun a ha => by
      have hacc_a : acc (MForkOf a) = true := by
        dsimp only [MForkOf, rForkOf]; simp only [ha, ↓reduceDIte]; exact (forkData a ha).2.2.2.2
      exact ((checkGramBool_eq_true_iff p spec A J C Y G
        (matOfCols (MForkOf a)) (P_adv (matOfCols (MForkOf a)))).mp hacc_a).1 }

/-! ## 5. Black-Box Provenance & Stage-2 Interactive Adversary Knowledge Extraction -/

/-- Black-box provenance predicate certifying that a `RowRewindFamily` on anchor `M0` was obtained
exclusively by querying `P_adv` on `M0 ∈ S^{K × τ}` and `K` row-rewound challenges
`setMatRow p.tau M0 a r ∈ S^{K × τ}` that actually pass `checkGramBool`.
Because every transcript in `fam` must come from an actual accepting query to `P_adv`, Dirichlet
pigeonhole on `A` (`2^M ≫ q^{n_SIS}`) cannot fabricate a `RowRewindFamily` or MSIS collision when
`P_adv` does not produce accepting transcripts. -/
def IsBlackBoxRewindFamily
    (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (G : Mat) (P_adv : Mat → (Nat → Vec))
    (M0 : Nat → Vec)
    (fam : RowRewindFamily p spec A J C Y G (matOfCols M0) (P_adv (matOfCols M0))) : Prop :=
  InAlphabetMat S p.K p.tau M0 ∧
  checkGramBool p spec A J C Y G (matOfCols M0) (P_adv (matOfCols M0)) = true ∧
  ∀ a, a < p.K → ∃ r : Vec,
    InAlphabetVec S p.tau r ∧
    r (fam.jStar a) ≠ M0 (fam.jStar a) a ∧
    (List.range p.tau).find? (fun j => r j != M0 j a) = some (fam.jStar a) ∧
    fam.AlphaFork a = matOfCols (setMatRow p.tau M0 a r) ∧
    fam.WFork a = P_adv (matOfCols (setMatRow p.tau M0 a r)) ∧
    checkGramBool p spec A J C Y G (fam.AlphaFork a) (fam.WFork a) = true

/-- `buildRowRewindFamily` always satisfies `IsBlackBoxRewindFamily`. -/
theorem buildRowRewindFamily_isBlackBox
    (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (G : Mat)
    (P_adv : Mat → (Nat → Vec))
    (hAlph : ValidChallengeAlphabet p S)
    (M0 : Nat → Vec) (hM0 : InAlphabetMat S p.K p.tau M0)
    (hNonIso : nonIsolatedAcceptBool S p.K p.tau
      (fun M => checkGramBool p spec A J C Y G (matOfCols M) (P_adv (matOfCols M))) M0 = true) :
    IsBlackBoxRewindFamily p spec S A J C Y G P_adv M0
      (buildRowRewindFamily p spec S A J C Y G P_adv hAlph M0 hM0 hNonIso) := by
  refine ⟨hM0, ?_, ?_⟩
  · unfold nonIsolatedAcceptBool at hNonIso
    exact (Bool.and_eq_true_iff.mp hNonIso).1
  · intro a ha
    let acc : (Nat → Vec) → Bool :=
      fun M => checkGramBool p spec A J C Y G (matOfCols M) (P_adv (matOfCols M))
    have hAllHeavy : ∀ a', a' < p.K → 2 ≤ rowFiberAcceptCount S p.tau acc a' M0 := by
      unfold nonIsolatedAcceptBool at hNonIso
      obtain ⟨_, hall⟩ := Bool.and_eq_true_iff.mp hNonIso
      intro a' ha'
      exact of_decide_eq_true ((allRangeBool_eq_true_iff p.K _).mp hall a' ha')
    let hex := exists_distinct_row_fork S hAlph.1 p.tau acc a M0 (hAllHeavy a ha)
    let r := Classical.choose hex
    let hexJ := Classical.choose_spec hex
    let j := Classical.choose hexJ
    have hp := Classical.choose_spec hexJ
    refine ⟨r, hp.1, ?_, ?_, ?_, ?_, ?_⟩
    · unfold buildRowRewindFamily; dsimp only; simp only [ha, ↓reduceDIte]
      exact hp.2.2.1
    · unfold buildRowRewindFamily; dsimp only; simp only [ha, ↓reduceDIte]
      exact hp.2.2.2.2
    · unfold buildRowRewindFamily; dsimp only; simp only [ha, ↓reduceDIte]; rfl
    · unfold buildRowRewindFamily; dsimp only; simp only [ha, ↓reduceDIte]; rfl
    · unfold buildRowRewindFamily; dsimp only; simp only [ha, ↓reduceDIte]
      exact hp.2.2.2.1

/-- Explicit cross-multiplied row-`a` uniqueness collision vector `z = δ_2 Δw_1 - δ_1 Δw_2` formed
directly from two `RowRewindFamily` transcript bundles. -/
def uniqCollisionOfFamilies (p : GramParams)
    {spec : PositiveConeSpec p.M} {A J1 J2 : Mat} {C Y1 Y2 : Nat → Vec}
    {G1 G2 Alpha1 Alpha2 : Mat} {W1 W2 : Nat → Vec}
    (fam1 : RowRewindFamily p spec A J1 C Y1 G1 Alpha1 W1)
    (fam2 : RowRewindFamily p spec A J2 C Y2 G2 Alpha2 W2)
    (a : Nat) : Vec :=
  let j1 := fam1.jStar a
  let j2 := fam2.jStar a
  let d1 := fam1.AlphaFork a a j1 - Alpha1 a j1
  let d2 := fam2.AlphaFork a a j2 - Alpha2 a j2
  let wb1 : Vec := fun i => fam1.WFork a j1 i - W1 j1 i
  let wb2 : Vec := fun i => fam2.WFork a j2 i - W2 j2 i
  fun i => d2 * wb1 i - d1 * wb2 i

/-- Explicit column-`j` fold-consistency collision vector `e_j = W0_j - (W^* Alpha0)_j` formed
directly from anchor `(Alpha0, W0)` and `fam`. -/
def consCollisionOfFamily (p : GramParams)
    {spec : PositiveConeSpec p.M} {A J : Mat} {C Y : Nat → Vec}
    {G Alpha0 : Mat} {W0 : Nat → Vec}
    (fam : RowRewindFamily p spec A J C Y G Alpha0 W0)
    (j : Nat) : Vec :=
  let Wstar := extractWitnessMatrix p fam
  fun i => W0 j i - sumR p.K (fun a => Wstar a i * Alpha0 a j)

/-- Exact accepting challenge count of a Stage-2 prover `P_adv : Mat → (Nat → Vec)` over `S^{K × τ}`. -/
def countAdversaryAccept (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (G : Mat) (P_adv : Mat → (Nat → Vec)) : Nat :=
  sumOverMat S p.K p.tau (fun M =>
    if checkGramBool p spec A J C Y G (matOfCols M) (P_adv (matOfCols M)) then 1 else 0)

private theorem frac_ofDiv_add_same_den {a b d : Nat} (hd : 0 < d) :
    Frac.ofDiv (a + b) d ≤ Frac.ofDiv a d + Frac.ofDiv b d := by
  have hdd : 0 < d * d := Nat.mul_pos hd hd
  simp only [Frac.ofDiv, hd, ↓reduceDIte, Frac.le_def]
  show (a + b) * (d * d) ≤ (a * d + b * d) * d
  rw [Nat.add_mul, Nat.add_mul]
  have e1 : a * (d * d) = a * d * d := (Nat.mul_assoc a d d).symm
  have e2 : b * (d * d) = b * d * d := (Nat.mul_assoc b d d).symm
  rw [e1, e2]
  exact Nat.le_refl _

/-- Compare extracted witnesses from any two `RowRewindFamily` instances sharing `(A, C)`:
either they agree across `[0, p.K) × [0, p.M)`, or `extracted_lift_unique_or_msis` yields the
**explicit transcript-derived collision vector** `uniqCollisionOfFamilies p fam1 fam2 a` at norm
`≤ betaUniq p` (no existential erasure of `z`). -/
theorem rewind_families_agree_or_msis
    (p : GramParams) (spec : PositiveConeSpec p.M) (A J1 J2 : Mat)
    (C Y1 Y2 : Nat → Vec) (G1 G2 Alpha1 Alpha2 : Mat) (W1 W2 : Nat → Vec)
    (fam1 : RowRewindFamily p spec A J1 C Y1 G1 Alpha1 W1)
    (fam2 : RowRewindFamily p spec A J2 C Y2 G2 Alpha2 W2)
    (hq3 : 3 ≤ p.q) (hOdd : p.q % 2 = 1) (hBcol : 0 ≤ bCol p) (hDmax : 0 ≤ p.deltaMax)
    (hAnc1 : AcceptV1ToV6 p spec A J1 C Y1 G1 Alpha1 W1)
    (hAnc2 : AcceptV1ToV6 p spec A J2 C Y2 G2 Alpha2 W2) :
    (∃ a, a < p.K ∧
      MSISCollisionLe p A (betaUniq p) (uniqCollisionOfFamilies p fam1 fam2 a)) ∨
    (∀ a, a < p.K → ∀ i, i < p.M →
      extractWitnessMatrix p fam1 a i = extractWitnessMatrix p fam2 a i) := by
  by_cases hEq : ∀ a, a < p.K → ∀ i, i < p.M →
      extractWitnessMatrix p fam1 a i = extractWitnessMatrix p fam2 a i
  · exact Or.inr hEq
  · left
    obtain ⟨a, ha_not⟩ := Classical.not_forall.mp hEq
    obtain ⟨ha, hi_not⟩ := Classical.not_imp.mp ha_not
    have hd1 := row_fork_difference_relations p spec A J1 C Y1 G1 Alpha1 (fam1.AlphaFork a)
      W1 (fam1.WFork a) a (fam1.jStar a) ha (fam1.jStar_lt a ha) hBcol
      (fam1.same_other a ha) hAnc1 (fam1.forks_accept a ha)
    have hd2 := row_fork_difference_relations p spec A J2 C Y2 G2 Alpha2 (fam2.AlphaFork a)
      W2 (fam2.WFork a) a (fam2.jStar a) ha (fam2.jStar_lt a ha) hBcol
      (fam2.same_other a ha) hAnc2 (fam2.forks_accept a ha)
    have huniq := extracted_lift_unique_or_msis p A (C a)
      (fam1.AlphaFork a a (fam1.jStar a) - Alpha1 a (fam1.jStar a))
      (fam2.AlphaFork a a (fam2.jStar a) - Alpha2 a (fam2.jStar a))
      (fun i => fam1.WFork a (fam1.jStar a) i - W1 (fam1.jStar a) i)
      (fun i => fam2.WFork a (fam2.jStar a) i - W2 (fam2.jStar a) i)
      hq3 hOdd hBcol hDmax (fam1.delta_bnd a ha) (fam2.delta_bnd a ha)
      (fam1.delta_coprime a ha) (fam2.delta_coprime a ha) hd1.1 hd2.1 hd1.2.2.2 hd2.2.2.2
    rcases huniq with heq_a | hmsis
    · exact False.elim (hi_not heq_a)
    · exact ⟨a, ha, hmsis⟩

/-- Non-vacuous black-box extraction outcome for a Stage-2 prover `P_adv`:
every witness matrix AND every MSIS collision vector carries explicit `IsBlackBoxRewindFamily`
provenance showing it is algebraically computed from actual accepting queries of `P_adv` on `S^{K × τ}`. -/
inductive Stage2BlackBoxOutcome
    (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (G : Mat) (P_adv : Mat → (Nat → Vec)) : Prop where
  | msisUniq (M1 M2 : Nat → Vec)
      (fam1 : RowRewindFamily p spec A J C Y G (matOfCols M1) (P_adv (matOfCols M1)))
      (fam2 : RowRewindFamily p spec A J C Y G (matOfCols M2) (P_adv (matOfCols M2)))
      (a : Nat)
      (hBB1 : IsBlackBoxRewindFamily p spec S A J C Y G P_adv M1 fam1)
      (hBB2 : IsBlackBoxRewindFamily p spec S A J C Y G P_adv M2 fam2)
      (ha : a < p.K)
      (hCol : MSISCollisionLe p A (betaUniq p) (uniqCollisionOfFamilies p fam1 fam2 a))
  | msisCons (M0 : Nat → Vec)
      (fam0 : RowRewindFamily p spec A J C Y G (matOfCols M0) (P_adv (matOfCols M0)))
      (j : Nat)
      (hBB0 : IsBlackBoxRewindFamily p spec S A J C Y G P_adv M0 fam0)
      (hj : j < p.tau)
      (hCol : MSISCollisionLt p A (betaCons p) (consCollisionOfFamily p fam0 j))
  | witness (M0 : Nat → Vec)
      (fam0 : RowRewindFamily p spec A J C Y G (matOfCols M0) (P_adv (matOfCols M0)))
      (hBB0 : IsBlackBoxRewindFamily p spec S A J C Y G P_adv M0 fam0)
      (hValid : ∀ a, a < p.K →
        (∀ k, k < nSis p →
          ip p.M (A k) (extractWitnessMatrix p fam0 a) % (p.q : Int) = C a k % (p.q : Int)) ∧
        sq p.M (extractWitnessMatrix p fam0 a) < p.theta * p.theta ∧
        energy p.M spec (extractWitnessMatrix p fam0 a) = 0)

/-- **Anti-Vacuity Sanity Theorem (`never_accepting_stage2_blackbox_outcome_false`)**:
Unlike bare `(∃ z, MSISCollisionLe p A β z)` (which is unconditionally `True` whenever `2^M > q^{n_SIS}`
by Dirichlet pigeonhole!), `Stage2BlackBoxOutcome` is **provably `False`** for any prover `P_adv`
that never produces an accepting transcript on `S^{K × τ}`. -/
theorem never_accepting_stage2_blackbox_outcome_false
    (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (G : Mat) (P_adv : Mat → (Nat → Vec))
    (hNever : ∀ M, InAlphabetMat S p.K p.tau M →
      checkGramBool p spec A J C Y G (matOfCols M) (P_adv (matOfCols M)) = false) :
    ¬ Stage2BlackBoxOutcome p spec S A J C Y G P_adv := by
  intro hOut
  cases hOut with
  | msisUniq M1 _ _ _ _ hBB1 _ _ _ =>
    have hf := hNever M1 hBB1.1
    rw [hBB1.2.1] at hf; cases hf
  | msisCons M0 _ _ hBB0 _ _ =>
    have hf := hNever M0 hBB0.1
    rw [hBB0.2.1] at hf; cases hf
  | witness M0 _ hBB0 _ =>
    have hf := hNever M0 hBB0.1
    rw [hBB0.2.1] at hf; cases hf

/-- **Stage-2 Adversary Knowledge-Extraction Theorem (`adversary_heavy_accept_extracts_witness_or_msis`)**:
Given **any** deterministic (or coin-fixed) Stage-2 prover `P_adv : Mat → (Nat → Vec)` after
`(C, J, Y, G)` is fixed: whenever `P_adv`'s acceptance fraction over `S^{K × τ}` strictly exceeds
`romPerQueryGramError p.K S.length p.tau = K / |S|^τ + epsGram(|S|, τ)` and every **black-box
prover-queried** `IsBlackBoxRewindFamily` of `P_adv` has centered lift norm `< θ` (never quantifying
over uncomputable external transcripts!), `P_adv`'s own accepting transcripts construct a
`Stage2BlackBoxOutcome` (`msisUniq`, `msisCons`, or `witness`). -/
theorem adversary_heavy_accept_extracts_witness_or_msis
    (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (G : Mat)
    (P_adv : Mat → (Nat → Vec))
    (hq3 : 3 ≤ p.q) (hOdd : p.q % 2 = 1)
    (hK : 1 ≤ p.K) (hTau : 1 ≤ p.tau)
    (hBa : 0 < p.bAlpha) (hBcol : 0 ≤ bCol p)
    (hth : 0 < p.theta) (hDmax : 0 < p.deltaMax)
    (hNoWrapDenom : p.deltaMax * p.theta + 2 * bCol p < (p.q : Int))
    (hNoWrapCons : betaCons p < (p.q : Int))
    (hAlph : ValidChallengeAlphabet p S)
    (hProjLift : ∀ (M0 : Nat → Vec)
        (fam : RowRewindFamily p spec A J C Y G (matOfCols M0) (P_adv (matOfCols M0))),
        IsBlackBoxRewindFamily p spec S A J C Y G P_adv M0 fam →
        ∀ a, a < p.K → sq p.M (extractWitnessMatrix p fam a) < p.theta * p.theta)
    (hHeavy : romPerQueryGramError p.K S.length p.tau <
      Frac.ofDiv (countAdversaryAccept p spec S A J C Y G P_adv) (S.length ^ (p.K * p.tau))) :
    Stage2BlackBoxOutcome p spec S A J C Y G P_adv := by
  let acc : (Nat → Vec) → Bool :=
    fun M => checkGramBool p spec A J C Y G (matOfCols M) (P_adv (matOfCols M))
  have hm_pos : 1 ≤ S.length := by have := hAlph.2.1; omega
  have hTotPos : 0 < S.length ^ (p.K * p.tau) := Nat.pow_pos hm_pos
  have hIso := countAnyIsolatedRow_le S hm_pos p.K p.tau acc
  have hPart := acceptCount_le_nonIsolated_add_isolated S p.K p.tau acc
  have hNonIsoPos : 0 < countNonIsolatedAccept S p.K p.tau acc := by
    by_cases h0 : countNonIsolatedAccept S p.K p.tau acc = 0
    · exfalso
      have hPart' : countAdversaryAccept p spec S A J C Y G P_adv ≤
          countNonIsolatedAccept S p.K p.tau acc + countAnyIsolatedRow S p.K p.tau acc := hPart
      have hle_iso : countAdversaryAccept p spec S A J C Y G P_adv ≤ countAnyIsolatedRow S p.K p.tau acc := by
        omega
      have hFracLe : Frac.ofDiv (countAdversaryAccept p spec S A J C Y G P_adv) (S.length ^ (p.K * p.tau)) ≤
          romPerQueryGramError p.K S.length p.tau := by
        have h1 : Frac.ofDiv (countAdversaryAccept p spec S A J C Y G P_adv) (S.length ^ (p.K * p.tau)) ≤
            Frac.ofDiv (countAnyIsolatedRow S p.K p.tau acc) (S.length ^ (p.K * p.tau)) := by
          simp only [Frac.ofDiv, hTotPos, ↓reduceDIte, Frac.le_def]
          exact Nat.mul_le_mul_right _ hle_iso
        have h2 := Frac.le_trans h1 hIso.2
        unfold romPerQueryGramError
        exact Frac.le_trans h2 (frac_le_add_right _ _)
      have hlt := Frac.lt_of_le_of_lt hFracLe hHeavy
      rw [Frac.lt_def] at hlt; omega
    · omega
  obtain ⟨M_ref, hMrefS, hMrefPos⟩ := exists_of_sumOverMat_pos S p.K p.tau _ hNonIsoPos
  have hMrefNonIso : nonIsolatedAcceptBool S p.K p.tau acc M_ref = true := by
    cases h : nonIsolatedAcceptBool S p.K p.tau acc M_ref
    · rw [h] at hMrefPos; simp at hMrefPos
    · rfl
  have hMrefAcc : AcceptGram p spec A J C Y G (matOfCols M_ref) (P_adv (matOfCols M_ref)) := by
    unfold nonIsolatedAcceptBool at hMrefNonIso
    exact (checkGramBool_eq_true_iff _ _ _ _ _ _ _ _ _).mp (Bool.and_eq_true_iff.mp hMrefNonIso).1
  let fam_ref := buildRowRewindFamily p spec S A J C Y G P_adv hAlph M_ref hMrefS hMrefNonIso
  have hBB_ref : IsBlackBoxRewindFamily p spec S A J C Y G P_adv M_ref fam_ref :=
    buildRowRewindFamily_isBlackBox p spec S A J C Y G P_adv hAlph M_ref hMrefS hMrefNonIso
  let Wstar_ref := extractWitnessMatrix p fam_ref
  let D_ref : Mat := fun a b => quadForm p.M spec.Q (Wstar_ref a) (Wstar_ref b) - G a b
  by_cases hDnz : IsNonzeroMat p.K D_ref
  · have hDsymm : IsSymm p.K D_ref := by
      intro a b ha hb
      dsimp only [D_ref]
      have hGsymm := hMrefAcc.1.2.1 a b ha hb
      have hQsymm : quadForm p.M spec.Q (Wstar_ref a) (Wstar_ref b) =
          quadForm p.M spec.Q (Wstar_ref b) (Wstar_ref a) := by
        unfold quadForm matVec
        have s1 : sumR p.M (fun r => Wstar_ref a r * sumR p.M (fun c => spec.Q r c * Wstar_ref b c)) =
            sumR p.M (fun r => sumR p.M (fun c => Wstar_ref a r * (spec.Q r c * Wstar_ref b c))) :=
          sumR_congr_ext p.M _ _ (fun r _ => (sumR_mul_left_ext p.M (Wstar_ref a r) _).symm)
        have s2 : sumR p.M (fun c => Wstar_ref b c * sumR p.M (fun r => spec.Q c r * Wstar_ref a r)) =
            sumR p.M (fun c => sumR p.M (fun r => Wstar_ref b c * (spec.Q c r * Wstar_ref a r))) :=
          sumR_congr_ext p.M _ _ (fun c _ => (sumR_mul_left_ext p.M (Wstar_ref b c) _).symm)
        rw [s1, s2, sumR_comm_ge]
        apply sumR_congr_ext; intro c hc; apply sumR_congr_ext; intro r hr
        rw [spec.symm r c hr hc]; ac_rfl
      rw [hQsymm, hGsymm]
    have hGramBnd := (gram_zero_prob_theorem_2_1 S hAlph.1 hAlph.2.1 p.K p.tau hTau D_ref hDsymm hDnz).2
    have hSumFracLe :
        Frac.ofDiv (countAnyIsolatedRow S p.K p.tau acc + countGramZero S p.K p.tau D_ref)
          (S.length ^ (p.K * p.tau)) ≤
        romPerQueryGramError p.K S.length p.tau := by
      unfold romPerQueryGramError
      exact Frac.le_trans (frac_ofDiv_add_same_den hTotPos) (Frac.add_le_add hIso.2 hGramBnd)
    have hStrictCount :
        countAnyIsolatedRow S p.K p.tau acc + countGramZero S p.K p.tau D_ref <
        countAdversaryAccept p spec S A J C Y G P_adv := by
      have hlt := Frac.lt_of_le_of_lt hSumFracLe hHeavy
      simp only [Frac.ofDiv, hTotPos, ↓reduceDIte, Frac.lt_def] at hlt
      by_cases hc : countAnyIsolatedRow S p.K p.tau acc + countGramZero S p.K p.tau D_ref <
          countAdversaryAccept p spec S A J C Y G P_adv
      · exact hc
      · have hge : countAdversaryAccept p spec S A J C Y G P_adv ≤
            countAnyIsolatedRow S p.K p.tau acc + countGramZero S p.K p.tau D_ref := by omega
        have := Nat.mul_le_mul_right (S.length ^ (p.K * p.tau)) hge
        omega
    have hPart' : countAdversaryAccept p spec S A J C Y G P_adv ≤
        countNonIsolatedAccept S p.K p.tau acc + countAnyIsolatedRow S p.K p.tau acc := hPart
    have hGramLtNonIso : countGramZero S p.K p.tau D_ref < countNonIsolatedAccept S p.K p.tau acc := by
      omega
    have hGoodPos : 0 < sumOverMat S p.K p.tau
        (fun M => if nonIsolatedAcceptBool S p.K p.tau acc M && !gramZeroBool p.K p.tau D_ref M
                  then 1 else 0) := by
      by_cases h0 : sumOverMat S p.K p.tau
          (fun M => if nonIsolatedAcceptBool S p.K p.tau acc M && !gramZeroBool p.K p.tau D_ref M
                    then 1 else 0) = 0
      · exfalso
        have hle : countNonIsolatedAccept S p.K p.tau acc ≤
            sumOverMat S p.K p.tau
              (fun M => if nonIsolatedAcceptBool S p.K p.tau acc M && !gramZeroBool p.K p.tau D_ref M
                        then 1 else 0) +
            countGramZero S p.K p.tau D_ref := by
          unfold countNonIsolatedAccept countGramZero
          rw [← sumOverMat_add_ge]
          apply sumOverMat_le_ge
          intro M
          cases nonIsolatedAcceptBool S p.K p.tau acc M <;> cases gramZeroBool p.K p.tau D_ref M <;> decide
        omega
      · omega
    obtain ⟨M0, hM0S, hM0Pos⟩ := exists_of_sumOverMat_pos S p.K p.tau _ hGoodPos
    have hM0Both : (nonIsolatedAcceptBool S p.K p.tau acc M0 && !gramZeroBool p.K p.tau D_ref M0) = true := by
      cases h : (nonIsolatedAcceptBool S p.K p.tau acc M0 && !gramZeroBool p.K p.tau D_ref M0)
      · rw [h] at hM0Pos; simp at hM0Pos
      · rfl
    obtain ⟨hM0NonIso, hNotGram⟩ := Bool.and_eq_true_iff.mp hM0Both
    have hM0Acc : AcceptGram p spec A J C Y G (matOfCols M0) (P_adv (matOfCols M0)) := by
      unfold nonIsolatedAcceptBool at hM0NonIso
      exact (checkGramBool_eq_true_iff _ _ _ _ _ _ _ _ _).mp (Bool.and_eq_true_iff.mp hM0NonIso).1
    let fam0 := buildRowRewindFamily p spec S A J C Y G P_adv hAlph M0 hM0S hM0NonIso
    have hBB0 : IsBlackBoxRewindFamily p spec S A J C Y G P_adv M0 fam0 :=
      buildRowRewindFamily_isBlackBox p spec S A J C Y G P_adv hAlph M0 hM0S hM0NonIso
    let Wstar0 := extractWitnessMatrix p fam0
    rcases rewind_families_agree_or_msis p spec A J J C Y Y G G
        (matOfCols M0) (matOfCols M_ref) (P_adv (matOfCols M0)) (P_adv (matOfCols M_ref))
        fam0 fam_ref hq3 hOdd hBcol (by omega) hM0Acc.1 hMrefAcc.1 with ⟨a, ha, hUniqMsis⟩ | hAgree
    · exact Stage2BlackBoxOutcome.msisUniq M0 M_ref fam0 fam_ref a hBB0 hBB_ref ha hUniqMsis
    · have hMain0 := gram_fold_soundness_or_msis p spec A J C Y G (matOfCols M0) (P_adv (matOfCols M0))
        fam0 (by omega) hK hBa hBcol hth hDmax hNoWrapDenom hNoWrapCons
        (alphaBounded_of_inAlphabetMat hAlph.2.2.1 hM0S) hM0Acc
        (hProjLift M0 fam0 hBB0)
      rcases hMain0 with ⟨j, hj, hConsMsis⟩ | ⟨_, _, hQuad0⟩ | hValid0
      · exact Stage2BlackBoxOutcome.msisCons M0 fam0 j hBB0 hj hConsMsis
      · exfalso
        have hD_eq : ∀ a < p.K, ∀ b < p.K,
            quadForm p.M spec.Q (Wstar0 a) (Wstar0 b) - G a b = D_ref a b := by
          intro a ha b hb
          dsimp only [D_ref]
          congr 1
          unfold quadForm matVec
          apply sumR_congr_ext; intro r hr
          have hra : Wstar0 a r = Wstar_ref a r := hAgree a ha r hr
          rw [hra]
          congr 1
          apply sumR_congr_ext; intro c hc
          have hcb : Wstar0 b c = Wstar_ref b c := hAgree b hb c hc
          rw [hcb]
        have hgz_true : gramZeroBool p.K p.tau D_ref M0 = true := by
          unfold gramZeroBool
          rw [allRangeBool_eq_true_iff]; intro j1 hj1
          rw [allRangeBool_eq_true_iff]; intro j2 hj2
          apply decide_eq_true
          have hq0 := hQuad0 j1 hj1 j2 hj2
          have hqf_congr : quadForm p.K D_ref (M0 j1) (M0 j2) =
              quadForm p.K (fun a b => quadForm p.M spec.Q (Wstar0 a) (Wstar0 b) - G a b)
                (fun a => (matOfCols M0) a j1) (fun a => (matOfCols M0) a j2) := by
            unfold quadForm matVec matOfCols
            apply sumR_congr_ext; intro a ha
            congr 1
            apply sumR_congr_ext; intro b hb
            dsimp only
            rw [← hD_eq a ha b hb]
            rfl
          rw [hqf_congr]
          exact hq0
        rw [hgz_true] at hNotGram; simp at hNotGram
      · exact Stage2BlackBoxOutcome.witness M0 fam0 hBB0 (fun a ha =>
          ⟨(hValid0 a ha).1, (hValid0 a ha).2.2.1, (hValid0 a ha).2.2.2⟩)
  · have hMainRef := gram_fold_soundness_or_msis p spec A J C Y G (matOfCols M_ref) (P_adv (matOfCols M_ref))
      fam_ref (by omega) hK hBa hBcol hth hDmax hNoWrapDenom hNoWrapCons
      (alphaBounded_of_inAlphabetMat hAlph.2.2.1 hMrefS) hMrefAcc
      (hProjLift M_ref fam_ref hBB_ref)
    rcases hMainRef with ⟨j, hj, hConsMsis⟩ | ⟨_, hNzRef, _⟩ | hValidRef
    · exact Stage2BlackBoxOutcome.msisCons M_ref fam_ref j hBB_ref hj hConsMsis
    · exact False.elim (hDnz hNzRef)
    · exact Stage2BlackBoxOutcome.witness M_ref fam_ref hBB_ref (fun a ha =>
        ⟨(hValidRef a ha).1, (hValidRef a ha).2.2.1, (hValidRef a ha).2.2.2⟩)

/-! ### Stage-2 Per-Column Public-I/O + `(V8)` Adversary Knowledge Extraction -/

/-- Synthesize a `PerColPublicIoRowRewindFamily` (whose forks ALSO satisfy `AcceptV8`!) from any
non-isolated accepting challenge matrix `M0` of a Stage-2 prover `P_adv : Mat → (Nat → Vec)`. -/
noncomputable def buildPerColPublicIoRewindFamily
    (p : GramParams) (N nPub : Nat) (L : Mat) (c_col : Nat → Vec)
    (L_pub : Mat) (pubTarget : Nat → Vec) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (Gaff : Mat)
    (P_adv : Mat → (Nat → Vec))
    (hAlph : ValidChallengeAlphabet p S)
    (M0 : Nat → Vec) (hM0 : InAlphabetMat S p.K p.tau M0)
    (hNonIso : nonIsolatedAcceptBool S p.K p.tau
      (fun M => checkPerColPublicIoGramBool p N nPub L c_col L_pub pubTarget
        A J C Y Gaff (matOfCols M) (P_adv (matOfCols M))) M0 = true) :
    { fam : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff (matOfCols M0) (P_adv (matOfCols M0)) //
      ∀ a, a < p.K → AcceptV8 p nPub L_pub pubTarget (fam.AlphaFork a) (fam.WFork a) } :=
  let acc : (Nat → Vec) → Bool :=
    fun M => checkPerColPublicIoGramBool p N nPub L c_col L_pub pubTarget
      A J C Y Gaff (matOfCols M) (P_adv (matOfCols M))
  have hAllHeavy : ∀ a, a < p.K → 2 ≤ rowFiberAcceptCount S p.tau acc a M0 := by
    unfold nonIsolatedAcceptBool at hNonIso
    obtain ⟨_, hall⟩ := Bool.and_eq_true_iff.mp hNonIso
    intro a ha
    exact of_decide_eq_true ((allRangeBool_eq_true_iff p.K _).mp hall a ha)
  let forkData : (a : Nat) → a < p.K →
      { rj : Vec × Nat // InAlphabetVec S p.tau rj.1 ∧ rj.2 < p.tau ∧
        rj.1 rj.2 ≠ M0 rj.2 a ∧ acc (setMatRow p.tau M0 a rj.1) = true } :=
    fun a ha =>
      let hex := exists_distinct_row_fork S hAlph.1 p.tau acc a M0 (hAllHeavy a ha)
      let r := Classical.choose hex
      let hexJ := Classical.choose_spec hex
      let j := Classical.choose hexJ
      let hp := Classical.choose_spec hexJ
      ⟨(r, j), ⟨hp.1, hp.2.1, hp.2.2.1, hp.2.2.2.1⟩⟩
  let rForkOf : Nat → Vec := fun a =>
    if ha : a < p.K then (forkData a ha).1.1 else fun _ => 0
  let jStarOf : Nat → Nat := fun a =>
    if ha : a < p.K then (forkData a ha).1.2 else 0
  let MForkOf : Nat → (Nat → Vec) := fun a => setMatRow p.tau M0 a (rForkOf a)
  ⟨{ jStar := jStarOf
     AlphaFork := fun a => matOfCols (MForkOf a)
     WFork := fun a => P_adv (matOfCols (MForkOf a))
     jStar_lt := fun a ha => by
       dsimp only [jStarOf]; simp only [ha, ↓reduceDIte]; exact (forkData a ha).2.2.1
     same_other := fun a ha b _ hba => by
       dsimp only [MForkOf, matOfCols, setMatRow, jStarOf]
       simp only [ha, ↓reduceDIte]
       have hj : (forkData a ha).1.2 < p.tau := (forkData a ha).2.2.1
       simp [hj, updateAt, hba]
     delta_ne_zero := fun a ha => by
       dsimp only [MForkOf, matOfCols, setMatRow, jStarOf, rForkOf]
       simp only [ha, ↓reduceDIte]
       have hj : (forkData a ha).1.2 < p.tau := (forkData a ha).2.2.1
       simp only [hj, ↓reduceIte, updateAt]
       exact (delta_props_of_alphabet hAlph
         ((forkData a ha).2.1 _ hj) (hM0 _ hj a ha) (forkData a ha).2.2.2.1).1
     delta_bnd := fun a ha => by
       dsimp only [MForkOf, matOfCols, setMatRow, jStarOf, rForkOf]
       simp only [ha, ↓reduceDIte]
       have hj : (forkData a ha).1.2 < p.tau := (forkData a ha).2.2.1
       simp only [hj, ↓reduceIte, updateAt]
       exact (delta_props_of_alphabet hAlph
         ((forkData a ha).2.1 _ hj) (hM0 _ hj a ha) (forkData a ha).2.2.2.1).2.1
     delta_coprime := fun a ha => by
       dsimp only [MForkOf, matOfCols, setMatRow, jStarOf, rForkOf]
       simp only [ha, ↓reduceDIte]
       have hj : (forkData a ha).1.2 < p.tau := (forkData a ha).2.2.1
       simp only [hj, ↓reduceIte, updateAt]
       exact (delta_props_of_alphabet hAlph
         ((forkData a ha).2.1 _ hj) (hM0 _ hj a ha) (forkData a ha).2.2.2.1).2.2
     forks_accept := fun a ha => by
       have hacc_a : acc (MForkOf a) = true := by
         dsimp only [MForkOf, rForkOf]; simp only [ha, ↓reduceDIte]; exact (forkData a ha).2.2.2.2
       exact ((checkPerColPublicIoGramBool_eq_true_iff p N nPub L c_col L_pub pubTarget
         A J C Y Gaff (matOfCols (MForkOf a)) (P_adv (matOfCols (MForkOf a)))).mp hacc_a).1 },
   fun a ha => by
     have hacc_a : acc (MForkOf a) = true := by
       dsimp only [MForkOf, rForkOf]; simp only [ha, ↓reduceDIte]; exact (forkData a ha).2.2.2.2
     exact ((checkPerColPublicIoGramBool_eq_true_iff p N nPub L c_col L_pub pubTarget
       A J C Y Gaff (matOfCols (MForkOf a)) (P_adv (matOfCols (MForkOf a)))).mp hacc_a).2.2⟩

/-- Exact accepting challenge count of a Stage-2 prover `P_adv` for `(V1)–(V8)` (`AcceptPerColPublicIoGram`). -/
def countPerColPublicIoAdversaryAccept (p : GramParams) (N nPub : Nat)
    (L : Mat) (c_col : Nat → Vec) (L_pub : Mat) (pubTarget : Nat → Vec) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (Gaff : Mat) (P_adv : Mat → (Nat → Vec)) : Nat :=
  sumOverMat S p.K p.tau (fun M =>
    if checkPerColPublicIoGramBool p N nPub L c_col L_pub pubTarget
         A J C Y Gaff (matOfCols M) (P_adv (matOfCols M))
    then 1 else 0)

/-- Black-box provenance predicate for `(V1)–(V8)` per-column public-I/O rewind families. -/
def IsBlackBoxPerColRewindFamily
    (p : GramParams) (N nPub : Nat) (L : Mat) (c_col : Nat → Vec)
    (L_pub : Mat) (pubTarget : Nat → Vec) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (Gaff : Mat) (P_adv : Mat → (Nat → Vec))
    (M0 : Nat → Vec)
    (fam : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff (matOfCols M0) (P_adv (matOfCols M0))) : Prop :=
  InAlphabetMat S p.K p.tau M0 ∧
  checkPerColPublicIoGramBool p N nPub L c_col L_pub pubTarget
    A J C Y Gaff (matOfCols M0) (P_adv (matOfCols M0)) = true ∧
  ∀ a, a < p.K → ∃ r : Vec,
    InAlphabetVec S p.tau r ∧
    r (fam.jStar a) ≠ M0 (fam.jStar a) a ∧
    fam.AlphaFork a = matOfCols (setMatRow p.tau M0 a r) ∧
    fam.WFork a = P_adv (matOfCols (setMatRow p.tau M0 a r)) ∧
    checkPerColPublicIoGramBool p N nPub L c_col L_pub pubTarget
      A J C Y Gaff (fam.AlphaFork a) (fam.WFork a) = true

theorem buildPerColPublicIoRewindFamily_isBlackBox
    (p : GramParams) (N nPub : Nat) (L : Mat) (c_col : Nat → Vec)
    (L_pub : Mat) (pubTarget : Nat → Vec) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (Gaff : Mat)
    (P_adv : Mat → (Nat → Vec))
    (hAlph : ValidChallengeAlphabet p S)
    (M0 : Nat → Vec) (hM0 : InAlphabetMat S p.K p.tau M0)
    (hNonIso : nonIsolatedAcceptBool S p.K p.tau
      (fun M => checkPerColPublicIoGramBool p N nPub L c_col L_pub pubTarget
        A J C Y Gaff (matOfCols M) (P_adv (matOfCols M))) M0 = true) :
    IsBlackBoxPerColRewindFamily p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv M0
      (buildPerColPublicIoRewindFamily p N nPub L c_col L_pub pubTarget S
        A J C Y Gaff P_adv hAlph M0 hM0 hNonIso).1 := by
  refine ⟨hM0, ?_, ?_⟩
  · unfold nonIsolatedAcceptBool at hNonIso
    exact (Bool.and_eq_true_iff.mp hNonIso).1
  · intro a ha
    let acc : (Nat → Vec) → Bool :=
      fun M => checkPerColPublicIoGramBool p N nPub L c_col L_pub pubTarget
        A J C Y Gaff (matOfCols M) (P_adv (matOfCols M))
    have hAllHeavy : ∀ a', a' < p.K → 2 ≤ rowFiberAcceptCount S p.tau acc a' M0 := by
      unfold nonIsolatedAcceptBool at hNonIso
      obtain ⟨_, hall⟩ := Bool.and_eq_true_iff.mp hNonIso
      intro a' ha'
      exact of_decide_eq_true ((allRangeBool_eq_true_iff p.K _).mp hall a' ha')
    let hex := exists_distinct_row_fork S hAlph.1 p.tau acc a M0 (hAllHeavy a ha)
    let r := Classical.choose hex
    let hexJ := Classical.choose_spec hex
    have hp := Classical.choose_spec hexJ
    refine ⟨r, hp.1, ?_, ?_, ?_, ?_⟩
    · unfold buildPerColPublicIoRewindFamily; dsimp only; simp only [ha, ↓reduceDIte]
      exact hp.2.2.1
    · unfold buildPerColPublicIoRewindFamily; dsimp only; simp only [ha, ↓reduceDIte]; rfl
    · unfold buildPerColPublicIoRewindFamily; dsimp only; simp only [ha, ↓reduceDIte]; rfl
    · unfold buildPerColPublicIoRewindFamily; dsimp only; simp only [ha, ↓reduceDIte]
      exact hp.2.2.2.1

/-- Explicit cross-multiplied row-`a` uniqueness collision vector for `PerColPublicIoRowRewindFamily`. -/
def uniqCollisionOfPerColFamilies (p : GramParams)
    {N : Nat} {L : Mat} {c_col : Nat → Vec} {A J1 J2 : Mat} {C Y1 Y2 : Nat → Vec}
    {G1 G2 Alpha1 Alpha2 : Mat} {W1 W2 : Nat → Vec}
    (fam1 : PerColPublicIoRowRewindFamily p N L c_col A J1 C Y1 G1 Alpha1 W1)
    (fam2 : PerColPublicIoRowRewindFamily p N L c_col A J2 C Y2 G2 Alpha2 W2)
    (a : Nat) : Vec :=
  let j1 := fam1.jStar a
  let j2 := fam2.jStar a
  let d1 := fam1.AlphaFork a a j1 - Alpha1 a j1
  let d2 := fam2.AlphaFork a a j2 - Alpha2 a j2
  let wb1 : Vec := fun i => fam1.WFork a j1 i - W1 j1 i
  let wb2 : Vec := fun i => fam2.WFork a j2 i - W2 j2 i
  fun i => d2 * wb1 i - d1 * wb2 i

/-- Explicit column-`j` consistency collision vector for `PerColPublicIoRowRewindFamily`. -/
def consCollisionOfPerColFamily (p : GramParams)
    {N : Nat} {L : Mat} {c_col : Nat → Vec} {A J : Mat} {C Y : Nat → Vec}
    {Gaff Alpha0 : Mat} {W0 : Nat → Vec}
    (fam : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff Alpha0 W0)
    (j : Nat) : Vec :=
  let Wstar := extractPerColWitnessMatrix p fam
  fun i => W0 j i - sumR p.K (fun a => Wstar a i * Alpha0 a j)

/-- Non-vacuous black-box extraction outcome for `(V1)–(V8)` per-column public-I/O Stage-2 provers. -/
inductive Stage2PerColBlackBoxOutcome
    (p : GramParams) (N nPub : Nat) (L : Mat) (c_col : Nat → Vec)
    (L_pub : Mat) (pubTarget : Nat → Vec) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (Gaff : Mat) (P_adv : Mat → (Nat → Vec)) : Prop where
  | msisUniq (M1 M2 : Nat → Vec)
      (fam1 : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff (matOfCols M1) (P_adv (matOfCols M1)))
      (fam2 : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff (matOfCols M2) (P_adv (matOfCols M2)))
      (a : Nat)
      (hBB1 : IsBlackBoxPerColRewindFamily p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv M1 fam1)
      (hBB2 : IsBlackBoxPerColRewindFamily p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv M2 fam2)
      (ha : a < p.K)
      (hCol : MSISCollisionLe p A (betaUniq p) (uniqCollisionOfPerColFamilies p fam1 fam2 a))
  | msisCons (M0 : Nat → Vec)
      (fam0 : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff (matOfCols M0) (P_adv (matOfCols M0)))
      (j : Nat)
      (hBB0 : IsBlackBoxPerColRewindFamily p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv M0 fam0)
      (hj : j < p.tau)
      (hCol : MSISCollisionLt p A (betaCons p) (consCollisionOfPerColFamily p fam0 j))
  | witness (M0 : Nat → Vec)
      (fam0 : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff (matOfCols M0) (P_adv (matOfCols M0)))
      (hBB0 : IsBlackBoxPerColRewindFamily p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv M0 fam0)
      (hValid : ∀ a, a < p.K →
        (∀ k, k < nSis p →
          ip p.M (A k) (extractPerColWitnessMatrix p fam0 a) % (p.q : Int) = C a k % (p.q : Int)) ∧
        sq p.M (extractPerColWitnessMatrix p fam0 a) < p.theta * p.theta ∧
        (∀ r, r < N → (perColAffineWire p.M L c_col a (extractPerColWitnessMatrix p fam0 a) r = 0 ∨
                       perColAffineWire p.M L c_col a (extractPerColWitnessMatrix p fam0 a) r = 1)) ∧
        (∀ p_idx, p_idx < nPub →
          ip p.M (L_pub p_idx) (extractPerColWitnessMatrix p fam0 a) = pubTarget a p_idx))

/-- **Stage-2 Per-Column Public-I/O + `(V8)` Adversary Knowledge Extraction
(`adversary_per_column_public_io_extracts_witness_or_msis`)**:
Because the verifier checks `(V1)–(V8)` on every transcript, every accepting fork of `P_adv` also
satisfies `(V8)`, so `per_column_public_io_v8_fork_soundness_or_msis` constructs a non-vacuous
`Stage2PerColBlackBoxOutcome` (with `hProjLift` restricted strictly to `P_adv`'s own accepting
transcripts) whenever `P_adv`'s acceptance rate over `S^{K × τ}` exceeds `K / |S|^τ + epsGram(|S|, τ)`. -/
theorem adversary_per_column_public_io_extracts_witness_or_msis
    (p : GramParams) (N nPub : Nat) (L : Mat) (c_col : Nat → Vec)
    (L_pub : Mat) (pubTarget : Nat → Vec) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (Gaff : Mat)
    (P_adv : Mat → (Nat → Vec))
    (hq3 : 3 ≤ p.q) (hOdd : p.q % 2 = 1)
    (hK : 1 ≤ p.K) (hTau : 1 ≤ p.tau)
    (hBa : 0 < p.bAlpha) (hBcol : 0 ≤ bCol p)
    (hth : 0 < p.theta) (hDmax : 0 < p.deltaMax)
    (hNoWrapDenom : p.deltaMax * p.theta + 2 * bCol p < (p.q : Int))
    (hNoWrapCons : betaCons p < (p.q : Int))
    (hAlph : ValidChallengeAlphabet p S)
    (hProjLift : ∀ (M0 : Nat → Vec)
        (fam : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff (matOfCols M0) (P_adv (matOfCols M0))),
        IsBlackBoxPerColRewindFamily p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv M0 fam →
        ∀ a, a < p.K → sq p.M (extractPerColWitnessMatrix p fam a) < p.theta * p.theta)
    (hHeavy : romPerQueryGramError p.K S.length p.tau <
      Frac.ofDiv (countPerColPublicIoAdversaryAccept p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv)
        (S.length ^ (p.K * p.tau))) :
    Stage2PerColBlackBoxOutcome p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv := by
  let acc : (Nat → Vec) → Bool :=
    fun M => checkPerColPublicIoGramBool p N nPub L c_col L_pub pubTarget
      A J C Y Gaff (matOfCols M) (P_adv (matOfCols M))
  have hm_pos : 1 ≤ S.length := by have := hAlph.2.1; omega
  have hTotPos : 0 < S.length ^ (p.K * p.tau) := Nat.pow_pos hm_pos
  have hIso := countAnyIsolatedRow_le S hm_pos p.K p.tau acc
  have hPart := acceptCount_le_nonIsolated_add_isolated S p.K p.tau acc
  have hNonIsoPos : 0 < countNonIsolatedAccept S p.K p.tau acc := by
    by_cases h0 : countNonIsolatedAccept S p.K p.tau acc = 0
    · exfalso
      have hPart' : countPerColPublicIoAdversaryAccept p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv ≤
          countNonIsolatedAccept S p.K p.tau acc + countAnyIsolatedRow S p.K p.tau acc := hPart
      have hle_iso : countPerColPublicIoAdversaryAccept p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv ≤
          countAnyIsolatedRow S p.K p.tau acc := by
        omega
      have h1 : Frac.ofDiv
          (countPerColPublicIoAdversaryAccept p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv)
          (S.length ^ (p.K * p.tau)) ≤
          Frac.ofDiv (countAnyIsolatedRow S p.K p.tau acc) (S.length ^ (p.K * p.tau)) := by
        simp only [Frac.ofDiv, hTotPos, ↓reduceDIte, Frac.le_def]
        exact Nat.mul_le_mul_right _ hle_iso
      have h2 := Frac.le_trans h1 hIso.2
      have h3 : Frac.ofDiv p.K (S.length ^ p.tau) ≤ romPerQueryGramError p.K S.length p.tau := by
        unfold romPerQueryGramError
        exact frac_le_add_right _ _
      have hlt := Frac.lt_of_le_of_lt (Frac.le_trans h2 h3) hHeavy
      rw [Frac.lt_def] at hlt; omega
    · omega
  obtain ⟨M_ref, hMrefS, hMrefPos⟩ := exists_of_sumOverMat_pos S p.K p.tau _ hNonIsoPos
  have hMrefNonIso : nonIsolatedAcceptBool S p.K p.tau acc M_ref = true := by
    cases h : nonIsolatedAcceptBool S p.K p.tau acc M_ref
    · rw [h] at hMrefPos; simp at hMrefPos
    · rfl
  have hMrefAcc := (checkPerColPublicIoGramBool_eq_true_iff p N nPub L c_col L_pub pubTarget
    A J C Y Gaff (matOfCols M_ref) (P_adv (matOfCols M_ref))).mp
    (Bool.and_eq_true_iff.mp hMrefNonIso).1
  let pack_ref := buildPerColPublicIoRewindFamily p N nPub L c_col L_pub pubTarget S
    A J C Y Gaff P_adv hAlph M_ref hMrefS hMrefNonIso
  let fam_ref := pack_ref.1
  have hBB_ref : IsBlackBoxPerColRewindFamily p N nPub L c_col L_pub pubTarget S
      A J C Y Gaff P_adv M_ref fam_ref :=
    buildPerColPublicIoRewindFamily_isBlackBox p N nPub L c_col L_pub pubTarget S
      A J C Y Gaff P_adv hAlph M_ref hMrefS hMrefNonIso
  let Wstar_ref := extractPerColWitnessMatrix p fam_ref
  let Vstar_ref : Nat → Vec := fun a => perColAffineWire p.M L c_col a (Wstar_ref a)
  let D_ref : Mat := fun a b => ip N (Vstar_ref a) (Vstar_ref b) - Gaff a b
  let specL := wireExpansionSpec p.M N L
  let Gshift : Mat := fun a b => if a = b then Gaff a a - sumR N (c_col a) else Gaff a b
  have hGs : IsSymm p.K Gshift := by
    intro a b ha hb; dsimp only [Gshift]
    by_cases hab : a = b
    · subst hab; simp
    · have hba : b ≠ a := fun h => hab h.symm
      simp [hab, hba, hMrefAcc.1.2.1 a b ha hb]
  have hV6_shift : ∀ (Al : Mat) (W' : Nat → Vec),
      AcceptPerColV6 p N L c_col Gaff Al W' → AcceptV6 p specL.ell Gshift Al W' := by
    intro Al W' hv6 j hj
    have h := hv6 j hj
    unfold foldedPerColAffineWire at h
    rw [sumR_add_ext] at h
    have hL : sumR N (fun r => ip p.M (L r) (W' j)) = ip p.M specL.ell (W' j) := by
      unfold ip specL wireExpansionSpec; dsimp only; rw [sumR_comm_ge]
      apply sumR_congr_ext; intro i _; exact sumR_mul_right_ext N (W' j i) (fun r => L r i)
    have hC : sumR N (fun r => sumR p.K (fun a => c_col a r * Al a j)) =
        sumR p.K (fun a => sumR N (c_col a) * Al a j) := by
      rw [sumR_comm_ge]
      apply sumR_congr_ext; intro a _; exact sumR_mul_right_ext N (Al a j) (c_col a)
    rw [hL, hC] at h
    have hrhs : sumR p.K (fun a => Gshift a a * Al a j) =
        sumR p.K (fun a => Gaff a a * Al a j) - sumR p.K (fun a => sumR N (c_col a) * Al a j) := by
      rw [← sumR_sub_ext]; apply sumR_congr_ext; intro a _
      dsimp only [Gshift]; simp only [↓reduceIte, Int.sub_mul]
    rw [hrhs]; omega
  let toBase16 : ∀ (Al : Mat) (W' : Nat → Vec),
      AcceptPerColV1ToV6 p N L c_col A J C Y Gaff Al W' →
      AcceptV1ToV6 p specL A J C Y Gshift Al W' :=
    fun Al W' h => ⟨h.1, hGs, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, hV6_shift Al W' h.2.2.2.2.2⟩
  let toBaseFam : ∀ (Al : Mat) (W' : Nat → Vec)
      (fam : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff Al W'),
      RowRewindFamily p specL A J C Y Gshift Al W' :=
    fun Al W' fam =>
      { jStar := fam.jStar
        AlphaFork := fam.AlphaFork
        WFork := fam.WFork
        jStar_lt := fam.jStar_lt
        same_other := fam.same_other
        delta_ne_zero := fam.delta_ne_zero
        delta_bnd := fam.delta_bnd
        delta_coprime := fam.delta_coprime
        forks_accept := fun a ha => toBase16 _ _ (fam.forks_accept a ha) }
  by_cases hDnz : IsNonzeroMat p.K D_ref
  · have hDsymm : IsSymm p.K D_ref := by
      intro a b ha hb
      dsimp only [D_ref]
      have hip_s : ip N (Vstar_ref a) (Vstar_ref b) = ip N (Vstar_ref b) (Vstar_ref a) :=
        sumR_congr_ext N _ _ (fun r _ => Int.mul_comm _ _)
      rw [hip_s, hMrefAcc.1.2.1 a b ha hb]
    have hGramBnd := (gram_zero_prob_theorem_2_1 S hAlph.1 hAlph.2.1 p.K p.tau hTau D_ref hDsymm hDnz).2
    have hSumFracLe :
        Frac.ofDiv (countAnyIsolatedRow S p.K p.tau acc + countGramZero S p.K p.tau D_ref)
          (S.length ^ (p.K * p.tau)) ≤
        romPerQueryGramError p.K S.length p.tau := by
      unfold romPerQueryGramError
      exact Frac.le_trans (frac_ofDiv_add_same_den hTotPos) (Frac.add_le_add hIso.2 hGramBnd)
    have hStrictCount :
        countAnyIsolatedRow S p.K p.tau acc + countGramZero S p.K p.tau D_ref <
        countPerColPublicIoAdversaryAccept p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv := by
      have hlt := Frac.lt_of_le_of_lt hSumFracLe hHeavy
      simp only [Frac.ofDiv, hTotPos, ↓reduceDIte, Frac.lt_def] at hlt
      by_cases hc : countAnyIsolatedRow S p.K p.tau acc + countGramZero S p.K p.tau D_ref <
          countPerColPublicIoAdversaryAccept p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv
      · exact hc
      · have hge : countPerColPublicIoAdversaryAccept p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv ≤
            countAnyIsolatedRow S p.K p.tau acc + countGramZero S p.K p.tau D_ref := by omega
        have := Nat.mul_le_mul_right (S.length ^ (p.K * p.tau)) hge
        omega
    have hPart' : countPerColPublicIoAdversaryAccept p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv ≤
        countNonIsolatedAccept S p.K p.tau acc + countAnyIsolatedRow S p.K p.tau acc := hPart
    have hGramLtNonIso : countGramZero S p.K p.tau D_ref < countNonIsolatedAccept S p.K p.tau acc := by
      omega
    have hGoodPos : 0 < sumOverMat S p.K p.tau
        (fun M => if nonIsolatedAcceptBool S p.K p.tau acc M && !gramZeroBool p.K p.tau D_ref M
                  then 1 else 0) := by
      by_cases h0 : sumOverMat S p.K p.tau
          (fun M => if nonIsolatedAcceptBool S p.K p.tau acc M && !gramZeroBool p.K p.tau D_ref M
                    then 1 else 0) = 0
      · exfalso
        have hle : countNonIsolatedAccept S p.K p.tau acc ≤
            sumOverMat S p.K p.tau
              (fun M => if nonIsolatedAcceptBool S p.K p.tau acc M && !gramZeroBool p.K p.tau D_ref M
                        then 1 else 0) +
            countGramZero S p.K p.tau D_ref := by
          unfold countNonIsolatedAccept countGramZero
          rw [← sumOverMat_add_ge]
          apply sumOverMat_le_ge
          intro M
          cases nonIsolatedAcceptBool S p.K p.tau acc M <;> cases gramZeroBool p.K p.tau D_ref M <;> decide
        omega
      · omega
    obtain ⟨M0, hM0S, hM0Pos⟩ := exists_of_sumOverMat_pos S p.K p.tau _ hGoodPos
    have hM0Both : (nonIsolatedAcceptBool S p.K p.tau acc M0 && !gramZeroBool p.K p.tau D_ref M0) = true := by
      cases h : (nonIsolatedAcceptBool S p.K p.tau acc M0 && !gramZeroBool p.K p.tau D_ref M0)
      · rw [h] at hM0Pos; simp at hM0Pos
      · rfl
    obtain ⟨hM0NonIso, hNotGram⟩ := Bool.and_eq_true_iff.mp hM0Both
    have hM0Acc := (checkPerColPublicIoGramBool_eq_true_iff p N nPub L c_col L_pub pubTarget
      A J C Y Gaff (matOfCols M0) (P_adv (matOfCols M0))).mp
      (Bool.and_eq_true_iff.mp hM0NonIso).1
    let pack0 := buildPerColPublicIoRewindFamily p N nPub L c_col L_pub pubTarget S
      A J C Y Gaff P_adv hAlph M0 hM0S hM0NonIso
    let fam0 := pack0.1
    have hBB0 : IsBlackBoxPerColRewindFamily p N nPub L c_col L_pub pubTarget S
        A J C Y Gaff P_adv M0 fam0 :=
      buildPerColPublicIoRewindFamily_isBlackBox p N nPub L c_col L_pub pubTarget S
        A J C Y Gaff P_adv hAlph M0 hM0S hM0NonIso
    let Wstar0 := extractPerColWitnessMatrix p fam0
    rcases rewind_families_agree_or_msis p specL A J J C Y Y Gshift Gshift
        (matOfCols M0) (matOfCols M_ref) (P_adv (matOfCols M0)) (P_adv (matOfCols M_ref))
        (toBaseFam _ _ fam0) (toBaseFam _ _ fam_ref) hq3 hOdd hBcol (by omega)
        (toBase16 _ _ hM0Acc.1) (toBase16 _ _ hMrefAcc.1) with ⟨a, ha, hUniqMsis⟩ | hAgree
    · exact Stage2PerColBlackBoxOutcome.msisUniq M0 M_ref fam0 fam_ref a hBB0 hBB_ref ha hUniqMsis
    · have hMain0 := per_column_public_io_v8_fork_soundness_or_msis p N nPub L c_col L_pub pubTarget
        A J C Y Gaff (matOfCols M0) (P_adv (matOfCols M0)) fam0 pack0.2
        (by omega) hK hBa hBcol hth hDmax hNoWrapDenom hNoWrapCons
        (alphaBounded_of_inAlphabetMat hAlph.2.2.1 hM0S) hM0Acc
        (hProjLift M0 fam0 hBB0)
      rcases hMain0 with ⟨j, hj, hConsMsis⟩ | ⟨_, _, hQuad0⟩ | hValid0
      · exact Stage2PerColBlackBoxOutcome.msisCons M0 fam0 j hBB0 hj hConsMsis
      · exfalso
        have hV_eq : ∀ a < p.K, ∀ r, perColAffineWire p.M L c_col a (Wstar0 a) r = Vstar_ref a r := by
          intro a ha r
          unfold perColAffineWire
          congr 1
          exact sumR_congr_ext p.M _ _ (fun i hi => by
            have heq_i : Wstar0 a i = Wstar_ref a i := hAgree a ha i hi
            rw [heq_i])
        have hD_eq : ∀ a < p.K, ∀ b < p.K,
            ip N (perColAffineWire p.M L c_col a (Wstar0 a))
                 (perColAffineWire p.M L c_col b (Wstar0 b)) - Gaff a b = D_ref a b := by
          intro a ha b hb
          dsimp only [D_ref]
          congr 1
          exact sumR_congr_ext N _ _ (fun r _ => by rw [hV_eq a ha r, hV_eq b hb r])
        have hgz_true : gramZeroBool p.K p.tau D_ref M0 = true := by
          unfold gramZeroBool
          rw [allRangeBool_eq_true_iff]; intro j1 hj1
          rw [allRangeBool_eq_true_iff]; intro j2 hj2
          apply decide_eq_true
          have hq0 := hQuad0 j1 hj1 j2 hj2
          have hqf_congr : quadForm p.K D_ref (M0 j1) (M0 j2) =
              quadForm p.K (fun a b =>
                ip N (perColAffineWire p.M L c_col a (Wstar0 a))
                     (perColAffineWire p.M L c_col b (Wstar0 b)) - Gaff a b)
                (fun a => (matOfCols M0) a j1) (fun a => (matOfCols M0) a j2) := by
            unfold quadForm matVec matOfCols
            apply sumR_congr_ext; intro a ha
            congr 1
            apply sumR_congr_ext; intro b hb
            dsimp only
            rw [← hD_eq a ha b hb]
          rw [hqf_congr]
          exact hq0
        rw [hgz_true] at hNotGram; simp at hNotGram
      · exact Stage2PerColBlackBoxOutcome.witness M0 fam0 hBB0 hValid0
  · have hMainRef := per_column_public_io_v8_fork_soundness_or_msis p N nPub L c_col L_pub pubTarget
      A J C Y Gaff (matOfCols M_ref) (P_adv (matOfCols M_ref)) fam_ref pack_ref.2
      (by omega) hK hBa hBcol hth hDmax hNoWrapDenom hNoWrapCons
      (alphaBounded_of_inAlphabetMat hAlph.2.2.1 hMrefS) hMrefAcc
      (hProjLift M_ref fam_ref hBB_ref)
    rcases hMainRef with ⟨j, hj, hConsMsis⟩ | ⟨_, hNzRef, _⟩ | hValidRef
    · exact Stage2PerColBlackBoxOutcome.msisCons M_ref fam_ref j hBB_ref hj hConsMsis
    · exact False.elim (hDnz hNzRef)
    · exact Stage2PerColBlackBoxOutcome.witness M_ref fam_ref hBB_ref hValidRef

/-! ## 6. Full Two-Stage `(J, Alpha)` Interactive Adversary Knowledge Soundness (Theorem 3) -/

/-- Exact joint accepting count of a two-stage interactive prover `(P_round2, P_round3)` over
`(J, Alpha) ∈ ({0, 1}^M)^nProj × S^{K × τ}`. -/
def countTwoStageAdversaryAccept (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec)) : Nat :=
  sumOverMat bitAlphabet p.M p.nProj (fun J =>
    countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J))

private theorem sumOverMat_mul_right_ge (S : List Int) (K : Nat) :
    ∀ (tau : Nat) (F : (Nat → Vec) → Nat) (c : Nat),
      sumOverMat S K tau (fun M => F M * c) = sumOverMat S K tau F * c
  | 0, _, _ => rfl
  | t + 1, F, c => by
    simp only [sumOverMat]
    have hmul_v : ∀ (k : Nat) (G : Vec → Nat),
        sumOverVec S k (fun v => G v * c) = sumOverVec S k G * c := by
      intro k; induction k with
      | zero => intro G; rfl
      | succ k ihk =>
        intro G; simp only [sumOverVec]
        have hls : ∀ (xs : List Int) (g : Int → Nat),
            listSumNat (xs.map (fun x => g x * c)) = listSumNat (xs.map g) * c := by
          intro xs g; induction xs with
          | nil => simp [listSumNat]
          | cons x xs ih => simp only [List.map_cons, listSumNat, ih, Nat.add_mul]
        have hmap : S.map (fun x => sumOverVec S k (fun v => G (updateAt v k x) * c)) =
            S.map (fun x => sumOverVec S k (fun v => G (updateAt v k x)) * c) :=
          List.map_congr_left (fun x _ => ihk _)
        rw [hmap, hls]
    rw [sumOverVec_congr_ge S K _
          (fun col => sumOverMat S K t (fun M => F (updateCol M t col)) * c)
          (fun col => sumOverMat_mul_right_ge S K t _ c),
        hmul_v]

/-- Non-vacuous black-box extraction outcome for a two-stage binary-projection prover `(P_round2, P_round3)`:
every extracted witness and every MSIS collision is constructed exclusively from actual accepting
transcripts returned by `(P_round2, P_round3)` on challenges `(J, M) ∈ ({0, 1}^M)^nProj × S^{K × τ}`. -/
inductive TwoStageBinaryBlackBoxOutcome
    (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec)) : Prop where
  | msisUniq (J1 J2 : Nat → Vec) (M1 M2 : Nat → Vec)
      (fam1 : RowRewindFamily p spec A J1 C (P_round2 J1).1 (P_round2 J1).2
        (matOfCols M1) (P_round3 J1 (matOfCols M1)))
      (fam2 : RowRewindFamily p spec A J2 C (P_round2 J2).1 (P_round2 J2).2
        (matOfCols M2) (P_round3 J2 (matOfCols M2)))
      (a : Nat)
      (hJ1 : InAlphabetMat bitAlphabet p.M p.nProj J1)
      (hJ2 : InAlphabetMat bitAlphabet p.M p.nProj J2)
      (hBB1 : IsBlackBoxRewindFamily p spec S A J1 C (P_round2 J1).1 (P_round2 J1).2 (P_round3 J1) M1 fam1)
      (hBB2 : IsBlackBoxRewindFamily p spec S A J2 C (P_round2 J2).1 (P_round2 J2).2 (P_round3 J2) M2 fam2)
      (ha : a < p.K)
      (hCol : MSISCollisionLe p A (betaUniq p) (uniqCollisionOfFamilies p fam1 fam2 a))
  | msisCons (J0 : Nat → Vec) (M0 : Nat → Vec)
      (fam0 : RowRewindFamily p spec A J0 C (P_round2 J0).1 (P_round2 J0).2
        (matOfCols M0) (P_round3 J0 (matOfCols M0)))
      (j : Nat)
      (hJ0 : InAlphabetMat bitAlphabet p.M p.nProj J0)
      (hBB0 : IsBlackBoxRewindFamily p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) M0 fam0)
      (hj : j < p.tau)
      (hCol : MSISCollisionLt p A (betaCons p) (consCollisionOfFamily p fam0 j))
  | witness (J0 : Nat → Vec) (M0 : Nat → Vec)
      (fam0 : RowRewindFamily p spec A J0 C (P_round2 J0).1 (P_round2 J0).2
        (matOfCols M0) (P_round3 J0 (matOfCols M0)))
      (hJ0 : InAlphabetMat bitAlphabet p.M p.nProj J0)
      (hBB0 : IsBlackBoxRewindFamily p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) M0 fam0)
      (hValid : ∀ a, a < p.K →
        (∀ k, k < nSis p →
          ip p.M (A k) (extractWitnessMatrix p fam0 a) % (p.q : Int) = C a k % (p.q : Int)) ∧
        sq p.M (extractWitnessMatrix p fam0 a) < p.theta * p.theta ∧
        energy p.M spec (extractWitnessMatrix p fam0 a) = 0)

/-- **Two-Stage Binary-Projection Knowledge Soundness (`two_stage_adversary_knowledge_soundness`)**:
Given **any** deterministic (or coin-fixed) two-stage interactive prover `(P_round2, P_round3)`
after Round-1 commitment `C`, whenever its joint acceptance fraction over
`(J, Alpha) ∈ ({0, 1}^M)^nProj × S^{K × τ}` strictly exceeds
`K / 2^nProj + K / |S|^τ + epsGram(|S|, τ)` (for small-`M` regimes satisfying binary projection
separation `(p.M : Int) * (2 * p.bProj + 1)^2 ≤ p.theta^2` and `4 * p.bProj < p.q`; for large-`M`
`θ`-free `Bin_1` strict profiles `M = 2^{20}`, see `two_stage_bin1_strict_knowledge_soundness` in §7!),
strictly black-box transcripts of `(P_round2, P_round3)` construct `TwoStageBinaryBlackBoxOutcome`
with zero external genie transcripts and zero bare existentials. -/
theorem two_stage_adversary_knowledge_soundness
    (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (hq3 : 3 ≤ p.q) (hOdd : p.q % 2 = 1)
    (hM : 1 ≤ p.M) (hK : 1 ≤ p.K) (hTau : 1 ≤ p.tau)
    (hBa : 0 < p.bAlpha) (hBcol : 0 ≤ bCol p)
    (hbP : 0 ≤ p.bProj) (h4bP : 4 * p.bProj < (p.q : Int))
    (hth : 0 < p.theta) (hDmax : 0 < p.deltaMax)
    (hThetaProj : (p.M : Int) * ((2 * p.bProj + 1) * (2 * p.bProj + 1)) ≤ p.theta * p.theta)
    (hNoWrapDenom : p.deltaMax * p.theta + 2 * bCol p < (p.q : Int))
    (hNoWrapCons : betaCons p < (p.q : Int))
    (hAlph : ValidChallengeAlphabet p S)
    (hJointHeavy :
      Frac.ofDiv p.K (2 ^ p.nProj) + romPerQueryGramError p.K S.length p.tau <
      Frac.ofDiv (countTwoStageAdversaryAccept p spec S A C P_round2 P_round3)
        ((2 ^ (p.M * p.nProj)) * (S.length ^ (p.K * p.tau)))) :
    TwoStageBinaryBlackBoxOutcome p spec S A C P_round2 P_round3 := by
  let NA := S.length ^ (p.K * p.tau)
  let NJ := 2 ^ (p.M * p.nProj)
  let E := romPerQueryGramError p.K S.length p.tau
  have hm_pos : 1 ≤ S.length := by have := hAlph.2.1; omega
  have hNA_pos : 0 < NA := Nat.pow_pos hm_pos
  have hNJ_pos : 0 < NJ := Nat.pow_pos (by decide)
  let heavyJBool : (Nat → Vec) → Bool := fun J =>
    decide (E < Frac.ofDiv (countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J)) NA)
  let countHeavyJ := sumOverMat bitAlphabet p.M p.nProj (fun J => if heavyJBool J then 1 else 0)
  -- Step 1: Prove `p.K * ((2 ^ (p.M - 1)) ^ p.nProj) < countHeavyJ` by Markov/splitting over `J`!
  have hPtJ : ∀ J : Nat → Vec,
      countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) * E.den ≤
        (if heavyJBool J then 1 else 0) * (NA * E.den) + E.num * NA := by
    intro J
    by_cases hH : heavyJBool J = true
    · simp only [hH, ↓reduceIte, Nat.one_mul]
      have hle_tot : countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) ≤ NA := by
        unfold countAdversaryAccept
        calc sumOverMat S p.K p.tau _
            ≤ sumOverMat S p.K p.tau (fun _ => 1) :=
              sumOverMat_le_ge S p.K p.tau _ _ (fun _ => by split <;> decide)
          _ = NA * 1 := sumOverMat_const_ge S p.K p.tau 1
          _ = NA := Nat.mul_one NA
      exact Nat.le_trans (Nat.mul_le_mul_right E.den hle_tot) (Nat.le_add_right _ _)
    · have hHf : heavyJBool J = false := by cases h : heavyJBool J <;> simp_all
      simp only [hHf, Bool.false_eq_true, ↓reduceIte, Nat.zero_mul, Nat.zero_add]
      have hnot_lt : ¬ (E < Frac.ofDiv
          (countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J)) NA) := by
        intro hlt
        have ht : heavyJBool J = true := decide_eq_true hlt
        rw [ht] at hHf; cases hHf
      simp only [Frac.ofDiv, hNA_pos, ↓reduceDIte, Frac.lt_def] at hnot_lt
      omega
  have hJointUpper :
      countTwoStageAdversaryAccept p spec S A C P_round2 P_round3 * E.den ≤
      countHeavyJ * (NA * E.den) + NJ * (E.num * NA) := by
    unfold countTwoStageAdversaryAccept
    rw [← sumOverMat_mul_right_ge]
    calc sumOverMat bitAlphabet p.M p.nProj
           (fun J => countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) * E.den)
        ≤ sumOverMat bitAlphabet p.M p.nProj
            (fun J => (if heavyJBool J then 1 else 0) * (NA * E.den) + E.num * NA) :=
          sumOverMat_le_ge bitAlphabet p.M p.nProj _ _ hPtJ
      _ = countHeavyJ * (NA * E.den) + NJ * (E.num * NA) := by
          have hlen_bit : bitAlphabet.length = 2 := rfl
          rw [sumOverMat_add_ge, sumOverMat_mul_right_ge, sumOverMat_const_ge, hlen_bit]
  have hPowJ : ((2 ^ (p.M - 1)) ^ p.nProj) * (2 ^ p.nProj) = NJ := by
    dsimp only [NJ]
    rw [← Nat.pow_mul, ← Nat.pow_add]
    congr 1
    have h1 : (p.M - 1) * p.nProj + p.nProj = ((p.M - 1) + 1) * p.nProj := by
      rw [Nat.add_mul, Nat.one_mul]
    rw [h1]
    have h2 : p.M - 1 + 1 = p.M := by omega
    rw [h2]
  have hHeavyJ_gt : p.K * ((2 ^ (p.M - 1)) ^ p.nProj) < countHeavyJ := by
    have h2R_pos : 0 < 2 ^ p.nProj := Nat.pow_pos (by decide)
    have hNJNA_pos : 0 < NJ * NA := Nat.mul_pos hNJ_pos hNA_pos
    have hlt := hJointHeavy
    change Frac.ofDiv p.K (2 ^ p.nProj) + E <
      Frac.ofDiv (countTwoStageAdversaryAccept p spec S A C P_round2 P_round3) (NJ * NA) at hlt
    simp only [Frac.ofDiv, h2R_pos, hNJNA_pos, ↓reduceDIte] at hlt
    rw [Frac.lt_def] at hlt
    show p.K * ((2 ^ (p.M - 1)) ^ p.nProj) < countHeavyJ
    by_cases hgt : p.K * ((2 ^ (p.M - 1)) ^ p.nProj) < countHeavyJ
    · exact hgt
    · exfalso
      have hle_hj : countHeavyJ ≤ p.K * ((2 ^ (p.M - 1)) ^ p.nProj) := by omega
      have h1 : countTwoStageAdversaryAccept p spec S A C P_round2 P_round3 * (2 ^ p.nProj * E.den) =
          (countTwoStageAdversaryAccept p spec S A C P_round2 P_round3 * E.den) * (2 ^ p.nProj) := by ac_rfl
      have h2 : (countTwoStageAdversaryAccept p spec S A C P_round2 P_round3 * E.den) * (2 ^ p.nProj) ≤
          (p.K * ((2 ^ (p.M - 1)) ^ p.nProj) * (NA * E.den) + NJ * (E.num * NA)) * (2 ^ p.nProj) :=
        Nat.mul_le_mul_right (2 ^ p.nProj)
          (Nat.le_trans hJointUpper (Nat.add_le_add_right (Nat.mul_le_mul_right _ hle_hj) _))
      have h3 : (p.K * ((2 ^ (p.M - 1)) ^ p.nProj) * (NA * E.den) + NJ * (E.num * NA)) * (2 ^ p.nProj) =
          (p.K * E.den + E.num * (2 ^ p.nProj)) * (NJ * NA) := by
        rw [Nat.add_mul, Nat.add_mul]
        congr 1
        · calc p.K * ((2 ^ (p.M - 1)) ^ p.nProj) * (NA * E.den) * (2 ^ p.nProj)
              = (p.K * E.den) * ((((2 ^ (p.M - 1)) ^ p.nProj) * (2 ^ p.nProj)) * NA) := by ac_rfl
            _ = (p.K * E.den) * (NJ * NA) := by rw [hPowJ]
        · ac_rfl
      change (p.K * E.den + E.num * 2 ^ p.nProj) * (NJ * NA) <
        countTwoStageAdversaryAccept p spec S A C P_round2 P_round3 * (2 ^ p.nProj * E.den) at hlt
      omega
  -- Step 2: Pick a reference heavy `J_ref` to pin a pre-`J` reference witness `Wref`!
  have hHeavyJ_pos : 0 < countHeavyJ := by omega
  obtain ⟨J_ref, hJrefBit, hJrefPos⟩ := exists_of_sumOverMat_pos bitAlphabet p.M p.nProj _ hHeavyJ_pos
  have hJrefHeavy : E < Frac.ofDiv
      (countAdversaryAccept p spec S A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2 (P_round3 J_ref)) NA := by
    cases h : heavyJBool J_ref
    · rw [h] at hJrefPos; simp at hJrefPos
    · exact of_decide_eq_true h
  let acc_Jref : (Nat → Vec) → Bool := fun M =>
    checkGramBool p spec A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2
      (matOfCols M) (P_round3 J_ref (matOfCols M))
  have hNonIsoJref : 0 < countNonIsolatedAccept S p.K p.tau acc_Jref := by
    by_cases h0 : countNonIsolatedAccept S p.K p.tau acc_Jref = 0
    · exfalso
      have hPart' : countAdversaryAccept p spec S A J_ref C
          (P_round2 J_ref).1 (P_round2 J_ref).2 (P_round3 J_ref) ≤
          countNonIsolatedAccept S p.K p.tau acc_Jref + countAnyIsolatedRow S p.K p.tau acc_Jref :=
        acceptCount_le_nonIsolated_add_isolated S p.K p.tau acc_Jref
      have hIso := countAnyIsolatedRow_le S hm_pos p.K p.tau acc_Jref
      have hle_iso : countAdversaryAccept p spec S A J_ref C
          (P_round2 J_ref).1 (P_round2 J_ref).2 (P_round3 J_ref) ≤
          countAnyIsolatedRow S p.K p.tau acc_Jref := by
        omega
      have h1 : Frac.ofDiv (countAdversaryAccept p spec S A J_ref C
          (P_round2 J_ref).1 (P_round2 J_ref).2 (P_round3 J_ref)) NA ≤
          Frac.ofDiv (countAnyIsolatedRow S p.K p.tau acc_Jref) NA := by
        simp only [Frac.ofDiv, hNA_pos, ↓reduceDIte, Frac.le_def]
        exact Nat.mul_le_mul_right _ hle_iso
      have h3 : Frac.ofDiv p.K (S.length ^ p.tau) ≤ E := by
        dsimp only [E]; unfold romPerQueryGramError
        exact frac_le_add_right _ _
      have hlt := Frac.lt_of_le_of_lt (Frac.le_trans (Frac.le_trans h1 hIso.2) h3) hJrefHeavy
      rw [Frac.lt_def] at hlt; omega
    · omega
  obtain ⟨M_Jref, hMJrefS, hMJrefPos⟩ := exists_of_sumOverMat_pos S p.K p.tau _ hNonIsoJref
  have hMJrefNonIso : nonIsolatedAcceptBool S p.K p.tau acc_Jref M_Jref = true := by
    cases h : nonIsolatedAcceptBool S p.K p.tau acc_Jref M_Jref
    · rw [h] at hMJrefPos; simp at hMJrefPos
    · rfl
  have hMJrefAcc : AcceptGram p spec A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2
      (matOfCols M_Jref) (P_round3 J_ref (matOfCols M_Jref)) := by
    unfold nonIsolatedAcceptBool at hMJrefNonIso
    exact (checkGramBool_eq_true_iff _ _ _ _ _ _ _ _ _).mp (Bool.and_eq_true_iff.mp hMJrefNonIso).1
  let fam_Jref := buildRowRewindFamily p spec S A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2
    (P_round3 J_ref) hAlph M_Jref hMJrefS hMJrefNonIso
  have hBB_Jref : IsBlackBoxRewindFamily p spec S A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2
      (P_round3 J_ref) M_Jref fam_Jref :=
    buildRowRewindFamily_isBlackBox p spec S A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2
      (P_round3 J_ref) hAlph M_Jref hMJrefS hMJrefNonIso
  let Wref := extractWitnessMatrix p fam_Jref
  have hWrefCentered : ∀ a, a < p.K → ∀ i, i < p.M →
      -(p.q : Int) < 2 * Wref a i ∧ 2 * Wref a i < (p.q : Int) :=
    fun a _ i _ => ctrMod_two_mul_abs_lt p.q _ hq3 hOdd
  -- Step 3: `countBadProjEvent p Wref ≤ p.K * (2^{M-1})^nProj < countHeavyJ`, so pick heavy `J0` with `¬ BadProjEvent p Wref J0`!
  have hBadProjBnd := (countBadProjEvent_le_K_mul_twoNeg_R p Wref
    (by omega) hM hbP h4bP hWrefCentered hThetaProj).1
  have hGoodJ_pos : 0 < sumOverMat bitAlphabet p.M p.nProj
      (fun J => if heavyJBool J && !badProjEventBool p Wref J then 1 else 0) := by
    by_cases h0 : sumOverMat bitAlphabet p.M p.nProj
        (fun J => if heavyJBool J && !badProjEventBool p Wref J then 1 else 0) = 0
    · exfalso
      have hle : countHeavyJ ≤
          sumOverMat bitAlphabet p.M p.nProj
            (fun J => if heavyJBool J && !badProjEventBool p Wref J then 1 else 0) +
          countBadProjEvent p Wref := by
        dsimp only [countHeavyJ]; unfold countBadProjEvent
        rw [← sumOverMat_add_ge]
        apply sumOverMat_le_ge
        intro J
        cases heavyJBool J <;> cases badProjEventBool p Wref J <;> decide
      omega
    · omega
  obtain ⟨J0, hJ0Bit, hJ0Pos⟩ := exists_of_sumOverMat_pos bitAlphabet p.M p.nProj _ hGoodJ_pos
  have hJ0Both : (heavyJBool J0 && !badProjEventBool p Wref J0) = true := by
    cases h : (heavyJBool J0 && !badProjEventBool p Wref J0)
    · rw [h] at hJ0Pos; simp at hJ0Pos
    · rfl
  obtain ⟨hJ0HeavyBool, hNotBadJ0Bool⟩ := Bool.and_eq_true_iff.mp hJ0Both
  have hJ0Heavy : E < Frac.ofDiv
      (countAdversaryAccept p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0)) NA :=
    of_decide_eq_true hJ0HeavyBool
  have hNotBadJ0 : ¬ BadProjEvent p Wref J0 := by
    intro hbad
    have ht := (badProjEventBool_eq_true_iff p Wref J0).mpr hbad
    rw [ht] at hNotBadJ0Bool; simp at hNotBadJ0Bool
  -- Step 4: Strictly restrict to `IsBlackBoxRewindFamily` transcripts of `P_round3 J0` (NO genie `fam`!):
  by_cases hDisagree : ∃ (M0 : Nat → Vec)
      (fam : RowRewindFamily p spec A J0 C (P_round2 J0).1 (P_round2 J0).2
        (matOfCols M0) (P_round3 J0 (matOfCols M0))),
      IsBlackBoxRewindFamily p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) M0 fam ∧
      ¬ (∀ a, a < p.K → ∀ i, i < p.M → extractWitnessMatrix p fam a i = Wref a i)
  · obtain ⟨M0, fam, hBB0, hNotEq⟩ := hDisagree
    have hAcc0 := (checkGramBool_eq_true_iff _ _ _ _ _ _ _ _ _).mp hBB0.2.1
    rcases rewind_families_agree_or_msis p spec A J0 J_ref C
        (P_round2 J0).1 (P_round2 J_ref).1 (P_round2 J0).2 (P_round2 J_ref).2
        (matOfCols M0) (matOfCols M_Jref) (P_round3 J0 (matOfCols M0)) (P_round3 J_ref (matOfCols M_Jref))
        fam fam_Jref hq3 hOdd hBcol (by omega) hAcc0.1 hMJrefAcc.1 with ⟨a, ha, hUniq⟩ | hEq
    · exact TwoStageBinaryBlackBoxOutcome.msisUniq J0 J_ref M0 M_Jref fam fam_Jref a
        hJ0Bit hJrefBit hBB0 hBB_Jref ha hUniq
    · exact False.elim (hNotEq hEq)
  · have hStage2 := adversary_heavy_accept_extracts_witness_or_msis p spec S A J0 C
      (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0)
      hq3 hOdd hK hTau hBa hBcol hth hDmax hNoWrapDenom hNoWrapCons hAlph
      (fun M0 fam hBB0 a ha => by
        have hAcc0 := (checkGramBool_eq_true_iff _ _ _ _ _ _ _ _ _).mp hBB0.2.1
        have hEqAll : ∀ a', a' < p.K → ∀ i, i < p.M → extractWitnessMatrix p fam a' i = Wref a' i := by
          by_cases he : ∀ a', a' < p.K → ∀ i, i < p.M → extractWitnessMatrix p fam a' i = Wref a' i
          · exact he
          · exact False.elim (hDisagree ⟨M0, fam, hBB0, he⟩)
        have hsq_eq : sq p.M (extractWitnessMatrix p fam a) = sq p.M (Wref a) :=
          sumR_congr_ext p.M _ _ (fun i hi => by rw [hEqAll a ha i hi])
        rw [hsq_eq]
        by_cases hlt_th : sq p.M (Wref a) < p.theta * p.theta
        · exact hlt_th
        · exfalso
          apply hNotBadJ0
          refine ⟨a, ha, by omega, ?_⟩
          rw [allRangeBool_eq_true_iff]
          intro r hr
          let j := fam.jStar a
          let delta := fam.AlphaFork a a j - (matOfCols M0) a j
          let wBar : Vec := fun i => fam.WFork a j i - P_round3 J0 (matOfCols M0) j i
          have hdiff := row_fork_difference_relations p spec A J0 C (P_round2 J0).1 (P_round2 J0).2
            (matOfCols M0) (fam.AlphaFork a) (P_round3 J0 (matOfCols M0)) (fam.WFork a) a j ha
            (fam.jStar_lt a ha) hBcol (fam.same_other a ha) hAcc0.1 (fam.forks_accept a ha)
          obtain ⟨md, hmd⟩ := modInv_mul_dvd_sub_one delta p.q (fam.delta_coprime a ha)
          have hdvd_coord : ∀ i, i < p.M → (p.q : Int) ∣ (delta * Wref a i - wBar i) := by
            intro i hi
            rw [← hEqAll a ha i hi]
            obtain ⟨kc, hkc⟩ := ctrMod_dvd_sub p.q (modInv delta p.q * wBar i)
            refine ⟨delta * kc + md * wBar i, ?_⟩
            have hws : extractWitnessMatrix p fam a i = modInv delta p.q * wBar i + (p.q : Int) * kc := by
              dsimp only [extractWitnessMatrix, extractCenteredLift, j, delta, wBar] at hkc ⊢
              omega
            have hdi : delta * modInv delta p.q = 1 + (p.q : Int) * md := by omega
            calc delta * extractWitnessMatrix p fam a i - wBar i
                = (delta * modInv delta p.q) * wBar i + (p.q : Int) * (delta * kc) - wBar i := by
                  rw [hws, Int.mul_add]; congr 1; congr 1 <;> ac_rfl
              _ = (1 + (p.q : Int) * md) * wBar i + (p.q : Int) * (delta * kc) - wBar i := by rw [hdi]
              _ = (p.q : Int) * (delta * kc + md * wBar i) := by
                  rw [Int.add_mul, Int.one_mul, Int.mul_add]
                  have : ((p.q : Int) * md) * wBar i = (p.q : Int) * (md * wBar i) := Int.mul_assoc _ _ _
                  rw [this]; omega
          have hdvd_ip : (p.q : Int) ∣ (delta * ip p.M (J0 r) (Wref a) - ip p.M (J0 r) wBar) := by
            unfold ip
            rw [← sumR_mul_left_ext, ← sumR_sub_ext]
            have haux : ∀ m, m ≤ p.M →
                (p.q : Int) ∣ sumR m (fun i => delta * (J0 r i * Wref a i) - J0 r i * wBar i) := by
              intro m hm; induction m with
              | zero => exact ⟨0, by simp [sumR]⟩
              | succ m ihm =>
                simp only [sumR]
                obtain ⟨k1, hk1⟩ := ihm (by omega)
                obtain ⟨k2, hk2⟩ := hdvd_coord m (by omega)
                refine ⟨k1 + J0 r m * k2, ?_⟩
                have hterm : delta * (J0 r m * Wref a m) - J0 r m * wBar m =
                    J0 r m * (delta * Wref a m - wBar m) := by
                  have c1 : delta * (J0 r m * Wref a m) = J0 r m * (delta * Wref a m) := by ac_rfl
                  rw [c1, ← Int.mul_sub]
                rw [hterm, hk1, hk2, Int.mul_add]
                congr 1; ac_rfl
            exact haux p.M (Nat.le_refl _)
          obtain ⟨kip, hkip⟩ := hdvd_ip
          have hjw_mod := hdiff.2.1 r hr
          have hdvd_dY : (p.q : Int) ∣ (delta * (ip p.M (J0 r) (Wref a) - (P_round2 J0).1 a r)) := by
            have hmod0 : (ip p.M (J0 r) wBar - delta * (P_round2 J0).1 a r) % (p.q : Int) = 0 := by
              rw [Int.sub_emod, hjw_mod, Int.sub_self, Int.zero_emod]
            obtain ⟨ky, hky⟩ := Int.dvd_of_emod_eq_zero hmod0
            refine ⟨kip + ky, ?_⟩
            rw [Int.mul_sub, Int.mul_add]; omega
          obtain ⟨kd, hkd⟩ := hdvd_dY
          let X := ip p.M (J0 r) (Wref a) - (P_round2 J0).1 a r
          have hdvd_X : (p.q : Int) ∣ X := by
            refine ⟨modInv delta p.q * kd - md * X, ?_⟩
            have hdi : delta * modInv delta p.q = 1 + (p.q : Int) * md := by omega
            calc X = (delta * modInv delta p.q - (p.q : Int) * md) * X := by rw [hdi]; simp
              _ = modInv delta p.q * (delta * X) - (p.q : Int) * (md * X) := by rw [Int.sub_mul]; congr 1 <;> ac_rfl
              _ = modInv delta p.q * ((p.q : Int) * kd) - (p.q : Int) * (md * X) := by rw [hkd]
              _ = (p.q : Int) * (modInv delta p.q * kd - md * X) := by
                  have c1 : modInv delta p.q * ((p.q : Int) * kd) = (p.q : Int) * (modInv delta p.q * kd) := by ac_rfl
                  rw [c1, ← Int.mul_sub]
          obtain ⟨kx, hkx⟩ := hdvd_X
          obtain ⟨kc, hkc⟩ := ctrMod_dvd_sub p.q (ip p.M (J0 r) (Wref a))
          have hYr_bnd := abs_le_of_sq_le ((P_round2 J0).1 a r) p.bProj hbP
            (Int.le_trans (coord_sq_le_sq p.nProj ((P_round2 J0).1 a) r hr) (hAcc0.1.1 a ha))
          have hctr_eq : ctrMod p.q (ip p.M (J0 r) (Wref a)) = (P_round2 J0).1 a r :=
            ctrMod_eq_of_dvd_sub p.q _ ((P_round2 J0).1 a r) (by omega)
              (ctrMod_two_mul_abs_lt p.q _ hq3 hOdd) (by omega)
              ⟨kc + kx, by rw [Int.mul_add]; dsimp only [X] at hkx; omega⟩
          unfold absModIpLeBool
          dsimp only
          rw [hctr_eq]
          exact decide_eq_true hYr_bnd)
      hJ0Heavy
    cases hStage2 with
    | msisUniq M1 M2 fam1 fam2 a hBB1 hBB2 ha hCol =>
      exact TwoStageBinaryBlackBoxOutcome.msisUniq J0 J0 M1 M2 fam1 fam2 a hJ0Bit hJ0Bit hBB1 hBB2 ha hCol
    | msisCons M0 fam0 j hBB0 hj hCol =>
      exact TwoStageBinaryBlackBoxOutcome.msisCons J0 M0 fam0 j hJ0Bit hBB0 hj hCol
    | witness M0 fam0 hBB0 hValid =>
      exact TwoStageBinaryBlackBoxOutcome.witness J0 M0 fam0 hJ0Bit hBB0 hValid

/-! ## 7. `θ`-Free `Bin_1` Strict Two-Stage Knowledge Soundness, Computable Query-Bounded Extractor, & Certified Instantiations -/

/-- Support of a `Bin_1` entry `b_1 - b_2 ∈ {-1, 0, 1}`. -/
def IsBin1Val (x : Int) : Prop := x = -1 ∨ x = 0 ∨ x = 1

/-- Support of a `Bin_1` row vector of width `M`. -/
def IsBin1Row (M : Nat) (j : Vec) : Prop := ∀ i, i < M → IsBin1Val (j i)

/-- Support of an `R × M` `Bin_1` projection matrix `J`. -/
def IsBin1Mat (M R : Nat) (J : Mat) : Prop := ∀ r, r < R → IsBin1Row M (J r)

private theorem sumBin1RowNat_congr_ge : ∀ (M : Nat) (F G : Vec → Nat),
    (∀ j, F j = G j) → sumBin1RowNat M F = sumBin1RowNat M G
  | 0, F, G, h => h _
  | m + 1, F, G, h => by
    simp only [sumBin1RowNat]
    rw [sumBin1RowNat_congr_ge m _ _ (fun j => h _),
        sumBin1RowNat_congr_ge m _ _ (fun j => h _),
        sumBin1RowNat_congr_ge m _ _ (fun j => h _)]

private theorem sumBin1RowNat_add_ge : ∀ (M : Nat) (F G : Vec → Nat),
    sumBin1RowNat M (fun j => F j + G j) = sumBin1RowNat M F + sumBin1RowNat M G
  | 0, _, _ => rfl
  | m + 1, F, G => by
    simp only [sumBin1RowNat, sumBin1RowNat_add_ge m]
    omega

private theorem sumBin1RowNat_le_ge : ∀ (M : Nat) (F G : Vec → Nat),
    (∀ j, F j ≤ G j) → sumBin1RowNat M F ≤ sumBin1RowNat M G
  | 0, _, _, h => h _
  | m + 1, F, G, h => by
    simp only [sumBin1RowNat]
    have h0 := sumBin1RowNat_le_ge m _ _ (fun j => h (updateAt j m 0))
    have hm1 := sumBin1RowNat_le_ge m _ _ (fun j => h (updateAt j m (-1)))
    have hp1 := sumBin1RowNat_le_ge m _ _ (fun j => h (updateAt j m 1))
    omega

private theorem sumBin1RowNat_const_ge : ∀ (M c : Nat),
    sumBin1RowNat M (fun _ => c) = (4 ^ M) * c
  | 0, c => by simp [sumBin1RowNat]
  | m + 1, c => by
    simp only [sumBin1RowNat, sumBin1RowNat_const_ge m c, Nat.pow_succ]
    have : (4 ^ m * 4) * c = 4 * ((4 ^ m) * c) := by ac_rfl
    omega

private theorem sumBin1RowNat_mul_right_ge : ∀ (M : Nat) (F : Vec → Nat) (c : Nat),
    sumBin1RowNat M (fun j => F j * c) = sumBin1RowNat M F * c
  | 0, _, _ => rfl
  | m + 1, F, c => by
    simp only [sumBin1RowNat, sumBin1RowNat_mul_right_ge m, Nat.add_mul]

private theorem exists_of_sumBin1RowNat_pos : ∀ (M : Nat) (F : Vec → Nat),
    0 < sumBin1RowNat M F → ∃ j : Vec, IsBin1Row M j ∧ 0 < F j
  | 0, F, hpos => ⟨fun _ => 0, fun _ hi => by omega, hpos⟩
  | m + 1, F, hpos => by
    simp only [sumBin1RowNat] at hpos
    have hsplit : 0 < sumBin1RowNat m (fun j => F (updateAt j m 0)) ∨
        0 < sumBin1RowNat m (fun j => F (updateAt j m (-1))) ∨
        0 < sumBin1RowNat m (fun j => F (updateAt j m 1)) := by omega
    have hUpd : ∀ (j : Vec) (x : Int), IsBin1Row m j → IsBin1Val x →
        IsBin1Row (m + 1) (updateAt j m x) := by
      intro j x hj hx i hi
      unfold updateAt
      by_cases him : i = m
      · simp [him, hx]
      · simp [him, hj i (by omega)]
    rcases hsplit with h0 | hm1 | hp1
    · obtain ⟨j, hj, hfj⟩ := exists_of_sumBin1RowNat_pos m _ h0
      exact ⟨updateAt j m 0, hUpd j 0 hj (Or.inr (Or.inl rfl)), hfj⟩
    · obtain ⟨j, hj, hfj⟩ := exists_of_sumBin1RowNat_pos m _ hm1
      exact ⟨updateAt j m (-1), hUpd j (-1) hj (Or.inl rfl), hfj⟩
    · obtain ⟨j, hj, hfj⟩ := exists_of_sumBin1RowNat_pos m _ hp1
      exact ⟨updateAt j m 1, hUpd j 1 hj (Or.inr (Or.inr rfl)), hfj⟩

private theorem sumBin1MatNat_congr_ge (M : Nat) : ∀ (R : Nat) (F G : Mat → Nat),
    (∀ J, F J = G J) → sumBin1MatNat M R F = sumBin1MatNat M R G
  | 0, F, G, h => h _
  | r + 1, F, G, h => by
    simp only [sumBin1MatNat]
    exact sumBin1RowNat_congr_ge M _ _ (fun row => sumBin1MatNat_congr_ge M r _ _ (fun J => h _))

private theorem sumBin1MatNat_add_ge (M : Nat) : ∀ (R : Nat) (F G : Mat → Nat),
    sumBin1MatNat M R (fun J => F J + G J) = sumBin1MatNat M R F + sumBin1MatNat M R G
  | 0, _, _ => rfl
  | r + 1, F, G => by
    simp only [sumBin1MatNat]
    rw [sumBin1RowNat_congr_ge M _
          (fun row => sumBin1MatNat M r (fun J => F (updateRow J r row)) +
                      sumBin1MatNat M r (fun J => G (updateRow J r row)))
          (fun row => sumBin1MatNat_add_ge M r _ _),
        sumBin1RowNat_add_ge]

private theorem sumBin1MatNat_le_ge (M : Nat) : ∀ (R : Nat) (F G : Mat → Nat),
    (∀ J, F J ≤ G J) → sumBin1MatNat M R F ≤ sumBin1MatNat M R G
  | 0, _, _, h => h _
  | r + 1, F, G, h => by
    simp only [sumBin1MatNat]
    exact sumBin1RowNat_le_ge M _ _ (fun row => sumBin1MatNat_le_ge M r _ _ (fun J => h _))

private theorem sumBin1MatNat_const_ge (M : Nat) : ∀ (R c : Nat),
    sumBin1MatNat M R (fun _ => c) = (4 ^ (R * M)) * c
  | 0, c => by simp [sumBin1MatNat]
  | r + 1, c => by
    simp only [sumBin1MatNat, sumBin1MatNat_const_ge M r c, sumBin1RowNat_const_ge]
    rw [Nat.add_mul, Nat.one_mul, Nat.pow_add]
    ac_rfl

private theorem sumBin1MatNat_mul_right_ge (M : Nat) : ∀ (R : Nat) (F : Mat → Nat) (c : Nat),
    sumBin1MatNat M R (fun J => F J * c) = sumBin1MatNat M R F * c
  | 0, _, _ => rfl
  | r + 1, F, c => by
    simp only [sumBin1MatNat]
    rw [sumBin1RowNat_congr_ge M _
          (fun row => sumBin1MatNat M r (fun J => F (updateRow J r row)) * c)
          (fun row => sumBin1MatNat_mul_right_ge M r _ c),
        sumBin1RowNat_mul_right_ge]

private theorem exists_of_sumBin1MatNat_pos (M : Nat) : ∀ (R : Nat) (F : Mat → Nat),
    0 < sumBin1MatNat M R F → ∃ J : Mat, IsBin1Mat M R J ∧ 0 < F J
  | 0, F, hpos => ⟨fun _ _ => 0, fun _ hr => by omega, hpos⟩
  | r + 1, F, hpos => by
    simp only [sumBin1MatNat] at hpos
    obtain ⟨row, hrow, hposJ⟩ := exists_of_sumBin1RowNat_pos M _ hpos
    obtain ⟨J, hJ, hf⟩ := exists_of_sumBin1MatNat_pos M r _ hposJ
    refine ⟨updateRow J r row, ?_, hf⟩
    intro k hk
    unfold updateRow
    by_cases hkr : k = r
    · simp [hkr, hrow]
    · simp [hkr, hJ k (by omega)]

/-- Exact joint accepting count of a two-stage interactive prover `(P_round2, P_round3)` over
`(J, Alpha) ∈ Bin_1^{nProj × M} × S^{K × τ}` (`4^{nProj * M} * |S|^{K * τ}` challenge pairs,
weighted according to `({0, 1}^2)^{nProj × M}`). -/
def countTwoStageBin1Accept (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec)) : Nat :=
  sumBin1MatNat p.M p.nProj (fun J =>
    countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J))

/-- Non-vacuous black-box extraction outcome for a two-stage `Bin_1` strict-profile prover
`(P_round2, P_round3)`: every witness matrix and every MSIS collision vector carries explicit
`(IsBin1Mat, IsBlackBoxRewindFamily)` provenance showing it is computed strictly from accepting
oracle queries to `(P_round2, P_round3)` on valid `(Bin_1, S)` challenges, with **zero `θ` / `hThetaProj`
premises** (`sq p.M (Wstar a) ≤ (2 * bCol p)^2`, `betaConsUncond p`). -/
inductive TwoStageBin1BlackBoxOutcome
    (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec)) : Prop where
  | msisUniq (J1 J2 : Mat) (M1 M2 : Nat → Vec)
      (fam1 : RowRewindFamily p spec A J1 C (P_round2 J1).1 (P_round2 J1).2
        (matOfCols M1) (P_round3 J1 (matOfCols M1)))
      (fam2 : RowRewindFamily p spec A J2 C (P_round2 J2).1 (P_round2 J2).2
        (matOfCols M2) (P_round3 J2 (matOfCols M2)))
      (a : Nat)
      (hJ1 : IsBin1Mat p.M p.nProj J1)
      (hJ2 : IsBin1Mat p.M p.nProj J2)
      (hBB1 : IsBlackBoxRewindFamily p spec S A J1 C (P_round2 J1).1 (P_round2 J1).2 (P_round3 J1) M1 fam1)
      (hBB2 : IsBlackBoxRewindFamily p spec S A J2 C (P_round2 J2).1 (P_round2 J2).2 (P_round3 J2) M2 fam2)
      (ha : a < p.K)
      (hCol : MSISCollisionLe p A (betaUniq p) (uniqCollisionOfFamilies p fam1 fam2 a))
  | msisCons (J0 : Mat) (M0 : Nat → Vec)
      (fam0 : RowRewindFamily p spec A J0 C (P_round2 J0).1 (P_round2 J0).2
        (matOfCols M0) (P_round3 J0 (matOfCols M0)))
      (j : Nat)
      (hJ0 : IsBin1Mat p.M p.nProj J0)
      (hBB0 : IsBlackBoxRewindFamily p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) M0 fam0)
      (hj : j < p.tau)
      (hCol : MSISCollisionLe p A (betaConsUncond p) (consCollisionOfFamily p fam0 j))
  | witness (J0 : Mat) (M0 : Nat → Vec)
      (fam0 : RowRewindFamily p spec A J0 C (P_round2 J0).1 (P_round2 J0).2
        (matOfCols M0) (P_round3 J0 (matOfCols M0)))
      (hJ0 : IsBin1Mat p.M p.nProj J0)
      (hBB0 : IsBlackBoxRewindFamily p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) M0 fam0)
      (hValid : ∀ a, a < p.K →
        (∀ k, k < nSis p →
          ip p.M (A k) (extractWitnessMatrix p fam0 a) % (p.q : Int) = C a k % (p.q : Int)) ∧
        (∀ r, r < p.nProj →
          ip p.M (J0 r) (extractWitnessMatrix p fam0 a) % (p.q : Int) = (P_round2 J0).1 a r % (p.q : Int)) ∧
        sq p.M (extractWitnessMatrix p fam0 a) ≤ (2 * bCol p) * (2 * bCol p) ∧
        energy p.M spec (extractWitnessMatrix p fam0 a) = 0)

/-- **Two-Stage Anti-Vacuity Theorem (`never_accepting_two_stage_bin1_outcome_false`)**:
For any `(P_round2, P_round3)` that never produces an accepting transcript on `Bin_1 × S^{K × τ}`,
`TwoStageBin1BlackBoxOutcome` is **provably `False`**, confirming zero Minkowski/Pigeonhole vacuity. -/
theorem never_accepting_two_stage_bin1_outcome_false
    (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (hNever : ∀ J M, IsBin1Mat p.M p.nProj J → InAlphabetMat S p.K p.tau M →
      checkGramBool p spec A J C (P_round2 J).1 (P_round2 J).2
        (matOfCols M) (P_round3 J (matOfCols M)) = false) :
    ¬ TwoStageBin1BlackBoxOutcome p spec S A C P_round2 P_round3 := by
  intro hOut
  cases hOut with
  | msisUniq J1 _ M1 _ _ _ _ hJ1 _ hBB1 _ _ _ =>
    have hf := hNever J1 M1 hJ1 hBB1.1
    rw [hBB1.2.1] at hf; cases hf
  | msisCons J0 M0 _ _ hJ0 hBB0 _ _ =>
    have hf := hNever J0 M0 hJ0 hBB0.1
    rw [hBB0.2.1] at hf; cases hf
  | witness J0 M0 _ hJ0 hBB0 _ =>
    have hf := hNever J0 M0 hJ0 hBB0.1
    rw [hBB0.2.1] at hf; cases hf

/-- **Theorem 3 (`two_stage_bin1_strict_knowledge_soundness`) — `θ`-Free `Bin_1` Strict Two-Stage Interactive Knowledge Soundness**:
For **any** certified strict parameter profile `hStrict : CertifiedStrictProfile p` (e.g.
`profileB3_strict_M20_K256`, `profileB4_strict_M20_K256`, `profileB4_strict_kap8_K1024`) and any
two-stage interactive prover `(P_round2, P_round3)` whose joint acceptance fraction over
`(J, Alpha) ∈ Bin_1^{nProj × M} × S^{K × τ}` strictly exceeds `K / 2^nProj + K / |S|^τ + epsGram(|S|, τ)`:
wiring pre-`J` rational pinning (`pre_J_rational_pinning_or_msis`), disjoint-coset `Bin_1` fractional
denominator clearing (`bin1_disjoint_coset_fractional_clearing`), and `θ`-free cleared-denominator
Gram soundness (`cleared_denominator_gram_soundness`) constructs a **`TwoStageBin1BlackBoxOutcome`**
exclusively from accepting black-box queries to `(P_round2, P_round3)` — with **zero `θ` / `hThetaProj`
premises**, **zero uncomputable genie transcripts**, and **zero bare existentials**. -/
theorem two_stage_bin1_strict_knowledge_soundness
    (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (hStrict : CertifiedStrictProfile p)
    (hAlph : ValidChallengeAlphabet p S)
    (hJointHeavy :
      Frac.ofDiv p.K (2 ^ p.nProj) + romPerQueryGramError p.K S.length p.tau <
      Frac.ofDiv (countTwoStageBin1Accept p spec S A C P_round2 P_round3)
        ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau)))) :
    TwoStageBin1BlackBoxOutcome p spec S A C P_round2 P_round3 := by
  obtain ⟨hq3, hOdd, hM, hK, hTau, hBa, hBeta0, hbProjPos, hDmax, _, _, _, _, _,
          hMargin, hBetaUniqLt, hBetaConsUncondLt, _, _, _⟩ := hStrict
  have hq : 0 < p.q := by omega
  have hbProj : 0 ≤ p.bProj := by omega
  have hBcol : 0 ≤ bCol p := by
    unfold bCol
    exact Int.mul_nonneg (Int.mul_nonneg (by omega) (Int.natCast_nonneg p.K)) hBeta0
  let NA := S.length ^ (p.K * p.tau)
  let NJ := 4 ^ (p.nProj * p.M)
  let E := romPerQueryGramError p.K S.length p.tau
  have hm_pos : 1 ≤ S.length := by have := hAlph.2.1; omega
  have hNA_pos : 0 < NA := Nat.pow_pos hm_pos
  have hNJ_pos : 0 < NJ := Nat.pow_pos (by decide)
  let heavyJBool : Mat → Bool := fun J =>
    decide (E < Frac.ofDiv (countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J)) NA)
  let countHeavyJ := sumBin1MatNat p.M p.nProj (fun J => if heavyJBool J then 1 else 0)
  -- Step 1: Markov split over `sumBin1MatNat p.M p.nProj` proves `p.K * 2^{2 * nProj * M - nProj} < countHeavyJ`!
  have hPtJ : ∀ J : Mat,
      countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) * E.den ≤
        (if heavyJBool J then 1 else 0) * (NA * E.den) + E.num * NA := by
    intro J
    by_cases hH : heavyJBool J = true
    · simp only [hH, ↓reduceIte, Nat.one_mul]
      have hle_tot : countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) ≤ NA := by
        unfold countAdversaryAccept
        calc sumOverMat S p.K p.tau _
            ≤ sumOverMat S p.K p.tau (fun _ => 1) :=
              sumOverMat_le_ge S p.K p.tau _ _ (fun _ => by split <;> decide)
          _ = NA * 1 := sumOverMat_const_ge S p.K p.tau 1
          _ = NA := Nat.mul_one NA
      exact Nat.le_trans (Nat.mul_le_mul_right E.den hle_tot) (Nat.le_add_right _ _)
    · have hHf : heavyJBool J = false := by cases h : heavyJBool J <;> simp_all
      simp only [hHf, Bool.false_eq_true, ↓reduceIte, Nat.zero_mul, Nat.zero_add]
      have hnot_lt : ¬ (E < Frac.ofDiv
          (countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J)) NA) := by
        intro hlt
        have ht : heavyJBool J = true := decide_eq_true hlt
        rw [ht] at hHf; cases hHf
      simp only [Frac.ofDiv, hNA_pos, ↓reduceDIte, Frac.lt_def] at hnot_lt
      omega
  have hJointUpper :
      countTwoStageBin1Accept p spec S A C P_round2 P_round3 * E.den ≤
      countHeavyJ * (NA * E.den) + NJ * (E.num * NA) := by
    unfold countTwoStageBin1Accept
    rw [← sumBin1MatNat_mul_right_ge]
    calc sumBin1MatNat p.M p.nProj
           (fun J => countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) * E.den)
        ≤ sumBin1MatNat p.M p.nProj
            (fun J => (if heavyJBool J then 1 else 0) * (NA * E.den) + E.num * NA) :=
          sumBin1MatNat_le_ge p.M p.nProj _ _ hPtJ
      _ = countHeavyJ * (NA * E.den) + NJ * (E.num * NA) := by
          rw [sumBin1MatNat_add_ge, sumBin1MatNat_mul_right_ge, sumBin1MatNat_const_ge]
  have hPowJ : (2 ^ (2 * p.nProj * p.M - p.nProj)) * (2 ^ p.nProj) = NJ := by
    dsimp only [NJ]
    rw [← Nat.pow_add]
    have hRle : p.nProj ≤ 2 * p.nProj * p.M := by
      have h2M : 1 ≤ 2 * p.M := by omega
      have hm := Nat.mul_le_mul_left p.nProj h2M
      have hc : p.nProj * (2 * p.M) = 2 * p.nProj * p.M := by ac_rfl
      omega
    have hexp : (2 * p.nProj * p.M - p.nProj) + p.nProj = 2 * (p.nProj * p.M) := by
      have : 2 * p.nProj * p.M = 2 * (p.nProj * p.M) := Nat.mul_assoc 2 p.nProj p.M
      omega
    rw [hexp, Nat.pow_mul]
  have hHeavyJ_gt : p.K * (2 ^ (2 * p.nProj * p.M - p.nProj)) < countHeavyJ := by
    have h2R_pos : 0 < 2 ^ p.nProj := Nat.pow_pos (by decide)
    have hNJNA_pos : 0 < NJ * NA := Nat.mul_pos hNJ_pos hNA_pos
    have hlt := hJointHeavy
    change Frac.ofDiv p.K (2 ^ p.nProj) + E <
      Frac.ofDiv (countTwoStageBin1Accept p spec S A C P_round2 P_round3) (NJ * NA) at hlt
    simp only [Frac.ofDiv, h2R_pos, hNJNA_pos, ↓reduceDIte] at hlt
    rw [Frac.lt_def] at hlt
    by_cases hgt : p.K * (2 ^ (2 * p.nProj * p.M - p.nProj)) < countHeavyJ
    · exact hgt
    · exfalso
      have hle_hj : countHeavyJ ≤ p.K * (2 ^ (2 * p.nProj * p.M - p.nProj)) := by omega
      have h1 : countTwoStageBin1Accept p spec S A C P_round2 P_round3 * (2 ^ p.nProj * E.den) =
          (countTwoStageBin1Accept p spec S A C P_round2 P_round3 * E.den) * (2 ^ p.nProj) := by ac_rfl
      have h2 : (countTwoStageBin1Accept p spec S A C P_round2 P_round3 * E.den) * (2 ^ p.nProj) ≤
          (p.K * (2 ^ (2 * p.nProj * p.M - p.nProj)) * (NA * E.den) + NJ * (E.num * NA)) * (2 ^ p.nProj) :=
        Nat.mul_le_mul_right (2 ^ p.nProj)
          (Nat.le_trans hJointUpper (Nat.add_le_add_right (Nat.mul_le_mul_right _ hle_hj) _))
      have h3 : (p.K * (2 ^ (2 * p.nProj * p.M - p.nProj)) * (NA * E.den) + NJ * (E.num * NA)) * (2 ^ p.nProj) =
          (p.K * E.den + E.num * (2 ^ p.nProj)) * (NJ * NA) := by
        rw [Nat.add_mul, Nat.add_mul]
        congr 1
        · calc p.K * (2 ^ (2 * p.nProj * p.M - p.nProj)) * (NA * E.den) * (2 ^ p.nProj)
              = (p.K * E.den) * (((2 ^ (2 * p.nProj * p.M - p.nProj)) * (2 ^ p.nProj)) * NA) := by ac_rfl
            _ = (p.K * E.den) * (NJ * NA) := by rw [hPowJ]
        · ac_rfl
      change (p.K * E.den + E.num * 2 ^ p.nProj) * (NJ * NA) <
        countTwoStageBin1Accept p spec S A C P_round2 P_round3 * (2 ^ p.nProj * E.den) at hlt
      omega
  -- Helper: any heavy `J` has `0 < countNonIsolatedAccept`!
  have hHeavyNonIso : ∀ J : Mat, heavyJBool J = true →
      0 < countNonIsolatedAccept S p.K p.tau (fun M =>
        checkGramBool p spec A J C (P_round2 J).1 (P_round2 J).2 (matOfCols M) (P_round3 J (matOfCols M))) := by
    intro J hHJ
    have hJH : E < Frac.ofDiv
        (countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J)) NA :=
      of_decide_eq_true hHJ
    let accJ : (Nat → Vec) → Bool := fun M =>
      checkGramBool p spec A J C (P_round2 J).1 (P_round2 J).2 (matOfCols M) (P_round3 J (matOfCols M))
    by_cases h0 : countNonIsolatedAccept S p.K p.tau accJ = 0
    · exfalso
      have hPart' : countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) ≤
          countNonIsolatedAccept S p.K p.tau accJ + countAnyIsolatedRow S p.K p.tau accJ :=
        acceptCount_le_nonIsolated_add_isolated S p.K p.tau accJ
      have hIso := countAnyIsolatedRow_le S hm_pos p.K p.tau accJ
      have hle_iso : countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) ≤
          countAnyIsolatedRow S p.K p.tau accJ := by omega
      have h1 : Frac.ofDiv (countAdversaryAccept p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J)) NA ≤
          Frac.ofDiv (countAnyIsolatedRow S p.K p.tau accJ) NA := by
        simp only [Frac.ofDiv, hNA_pos, ↓reduceDIte, Frac.le_def]
        exact Nat.mul_le_mul_right _ hle_iso
      have h3 : Frac.ofDiv p.K (S.length ^ p.tau) ≤ E := by
        dsimp only [E]; unfold romPerQueryGramError; exact frac_le_add_right _ _
      have hlt := Frac.lt_of_le_of_lt (Frac.le_trans (Frac.le_trans h1 hIso.2) h3) hJH
      rw [Frac.lt_def] at hlt
      exact Nat.lt_irrefl _ hlt
    · exact Nat.pos_of_ne_zero h0
  -- Step 2: Pick a reference heavy `Bin_1` matrix `J_ref` and black-box `fam_Jref`!
  have hHeavyJ_pos : 0 < countHeavyJ := by omega
  obtain ⟨J_ref, hJrefBin1, hJrefPos⟩ := exists_of_sumBin1MatNat_pos p.M p.nProj _ hHeavyJ_pos
  have hJrefHeavyBool : heavyJBool J_ref = true := by
    cases h : heavyJBool J_ref
    · rw [h] at hJrefPos; simp at hJrefPos
    · rfl
  let acc_Jref : (Nat → Vec) → Bool := fun M =>
    checkGramBool p spec A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2
      (matOfCols M) (P_round3 J_ref (matOfCols M))
  obtain ⟨M_Jref, hMJrefS, hMJrefPos⟩ :=
    exists_of_sumOverMat_pos S p.K p.tau _ (hHeavyNonIso J_ref hJrefHeavyBool)
  have hMJrefNonIso : nonIsolatedAcceptBool S p.K p.tau acc_Jref M_Jref = true := by
    cases h : nonIsolatedAcceptBool S p.K p.tau acc_Jref M_Jref
    · rw [h] at hMJrefPos; simp at hMJrefPos
    · rfl
  have hMJrefAcc : AcceptGram p spec A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2
      (matOfCols M_Jref) (P_round3 J_ref (matOfCols M_Jref)) := by
    unfold nonIsolatedAcceptBool at hMJrefNonIso
    exact (checkGramBool_eq_true_iff _ _ _ _ _ _ _ _ _).mp (Bool.and_eq_true_iff.mp hMJrefNonIso).1
  let fam_Jref := buildRowRewindFamily p spec S A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2
    (P_round3 J_ref) hAlph M_Jref hMJrefS hMJrefNonIso
  have hBB_Jref : IsBlackBoxRewindFamily p spec S A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2
      (P_round3 J_ref) M_Jref fam_Jref :=
    buildRowRewindFamily_isBlackBox p spec S A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2
      (P_round3 J_ref) hAlph M_Jref hMJrefS hMJrefNonIso
  let Wref := extractWitnessMatrix p fam_Jref
  let daRef : Nat → Nat := fun a => extractRowDenominator p fam_Jref a
  let uaRef : Nat → Vec := fun a =>
    let j := fam_Jref.jStar a
    let delta := fam_Jref.AlphaFork a a j - (matOfCols M_Jref) a j
    let wBar : Vec := fun i => fam_Jref.WFork a j i - P_round3 J_ref (matOfCols M_Jref) j i
    (canonicalReducedWitness p.M delta wBar).2
  let wModRef : Nat → Vec := fun a i => ctrMod p.q (modInv ((daRef a : Nat) : Int) p.q * uaRef a i)
  -- Step 3: Bound `Bin_1` matrices where any fractional reference row (`2 ≤ daRef a`) passes `(V1)`!
  let badFracChunkBool : Nat → Mat → Bool := fun a J =>
    decide (2 ≤ daRef a) &&
    decide (sq p.nProj (fun r => ctrMod p.q (ip p.M (J r) (wModRef a))) ≤ p.bProj * p.bProj)
  let badFracBool : Mat → Bool := fun J => anyRangeBool p.K (fun a => badFracChunkBool a J)
  have hChunkFracBound : ∀ a, a < p.K →
      sumBin1MatNat p.M p.nProj (fun J => if badFracChunkBool a J then 1 else 0) ≤
        2 ^ (2 * p.nProj * p.M - p.nProj) := by
    intro a ha
    by_cases hda2 : 2 ≤ daRef a
    · let j := fam_Jref.jStar a
      let delta := fam_Jref.AlphaFork a a j - (matOfCols M_Jref) a j
      let wBar : Vec := fun i => fam_Jref.WFork a j i - P_round3 J_ref (matOfCols M_Jref) j i
      have hdiffRef := row_fork_difference_relations p spec A J_ref C
        (P_round2 J_ref).1 (P_round2 J_ref).2 (matOfCols M_Jref) (fam_Jref.AlphaFork a)
        (P_round3 J_ref (matOfCols M_Jref)) (fam_Jref.WFork a) a j ha (fam_Jref.jStar_lt a ha)
        hBcol (fam_Jref.same_other a ha) hMJrefAcc.1 (fam_Jref.forks_accept a ha)
      have hpinRef := (pre_J_rational_pinning_or_msis p A (C a) delta delta wBar wBar
        hq hBcol (by omega) hBetaUniqLt (fam_Jref.delta_ne_zero a ha) (fam_Jref.delta_ne_zero a ha)
        (fam_Jref.delta_bnd a ha) (fam_Jref.delta_bnd a ha) hdiffRef.1 hdiffRef.1
        hdiffRef.2.2.2 hdiffRef.2.2.2).2 (fam_Jref.delta_coprime a ha)
      obtain ⟨⟨_, hdaMax, hcop_da⟩, ⟨_, hua_coord⟩, _, _, _, hIrred⟩ := hpinRef
      rcases hIrred with ⟨hda1, _⟩ | ⟨_, iStar, hiStar, hNotDvd⟩
      · change daRef a = 1 at hda1; omega
      · have hclr := bin1_disjoint_coset_fractional_clearing p.q p.nProj p.M (daRef a) iStar
          p.deltaMax p.bProj (bCol p) (uaRef a) hq3 hOdd hda2 hdaMax hcop_da hiStar hbProj hBcol
          (hua_coord iStar hiStar) hNotDvd hMargin
        have hEqSum : sumBin1MatNat p.M p.nProj (fun J => if badFracChunkBool a J then 1 else 0) =
            countBin1MatPassV1 p.q p.nProj p.M p.bProj (wModRef a) := by
          unfold countBin1MatPassV1
          apply sumBin1MatNat_congr_ge
          intro J
          simp only [badFracChunkBool, decide_eq_true hda2, Bool.true_and]
        rw [hEqSum]
        exact hclr.2.2.1.1
    · calc sumBin1MatNat p.M p.nProj (fun J => if badFracChunkBool a J then 1 else 0)
          ≤ sumBin1MatNat p.M p.nProj (fun _ => 0) :=
            sumBin1MatNat_le_ge p.M p.nProj _ _ (fun J => by
              simp only [badFracChunkBool, decide_eq_false hda2, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
              exact Nat.le_refl 0)
        _ = 0 := by rw [sumBin1MatNat_const_ge, Nat.mul_zero]
        _ ≤ 2 ^ (2 * p.nProj * p.M - p.nProj) := Nat.zero_le _
  have hUnionFracBound : ∀ k, k ≤ p.K →
      sumBin1MatNat p.M p.nProj
        (fun J => if anyRangeBool k (fun a => badFracChunkBool a J) then 1 else 0) ≤
      k * (2 ^ (2 * p.nProj * p.M - p.nProj)) := by
    intro k hk; induction k with
    | zero =>
      simp only [anyRangeBool, Bool.false_eq_true, ↓reduceIte, Nat.zero_mul]
      rw [sumBin1MatNat_const_ge, Nat.mul_zero]; exact Nat.le_refl _
    | succ k ihk =>
      have hor : ∀ b1 b2 : Bool, (if b1 || b2 then 1 else 0) ≤ (if b1 then 1 else 0) + (if b2 then 1 else 0) := by
        intro b1 b2; cases b1 <;> cases b2 <;> decide
      calc sumBin1MatNat p.M p.nProj
             (fun J => if anyRangeBool (k + 1) (fun a => badFracChunkBool a J) then 1 else 0)
          ≤ sumBin1MatNat p.M p.nProj
              (fun J => (if anyRangeBool k (fun a => badFracChunkBool a J) then 1 else 0) +
                        (if badFracChunkBool k J then 1 else 0)) :=
            sumBin1MatNat_le_ge p.M p.nProj _ _ (fun J => hor _ _)
        _ = sumBin1MatNat p.M p.nProj (fun J => if anyRangeBool k (fun a => badFracChunkBool a J) then 1 else 0) +
            sumBin1MatNat p.M p.nProj (fun J => if badFracChunkBool k J then 1 else 0) :=
            sumBin1MatNat_add_ge p.M p.nProj _ _
        _ ≤ k * (2 ^ (2 * p.nProj * p.M - p.nProj)) + (2 ^ (2 * p.nProj * p.M - p.nProj)) :=
            Nat.add_le_add (ihk (by omega)) (hChunkFracBound k (by omega))
        _ = (k + 1) * (2 ^ (2 * p.nProj * p.M - p.nProj)) := by rw [Nat.add_mul, Nat.one_mul]
  have hBadLtHeavy :
      sumBin1MatNat p.M p.nProj (fun J => if badFracBool J then 1 else 0) < countHeavyJ :=
    Nat.lt_of_le_of_lt (hUnionFracBound p.K (Nat.le_refl _)) hHeavyJ_gt
  have hGoodJ_pos : 0 < sumBin1MatNat p.M p.nProj
      (fun J => if heavyJBool J && !badFracBool J then 1 else 0) := by
    by_cases h0 : sumBin1MatNat p.M p.nProj
        (fun J => if heavyJBool J && !badFracBool J then 1 else 0) = 0
    · exfalso
      have hle : countHeavyJ ≤
          sumBin1MatNat p.M p.nProj (fun J => if heavyJBool J && !badFracBool J then 1 else 0) +
          sumBin1MatNat p.M p.nProj (fun J => if badFracBool J then 1 else 0) := by
        dsimp only [countHeavyJ]
        rw [← sumBin1MatNat_add_ge]
        apply sumBin1MatNat_le_ge
        intro J; cases heavyJBool J <;> cases badFracBool J <;> decide
      omega
    · omega
  obtain ⟨J0, hJ0Bin1, hJ0Pos⟩ := exists_of_sumBin1MatNat_pos p.M p.nProj _ hGoodJ_pos
  have hJ0Both : (heavyJBool J0 && !badFracBool J0) = true := by
    cases h : (heavyJBool J0 && !badFracBool J0)
    · rw [h] at hJ0Pos; simp at hJ0Pos
    · rfl
  obtain ⟨hJ0HeavyBool, hNotBadFracBool⟩ := Bool.and_eq_true_iff.mp hJ0Both
  have hJ0Heavy : E < Frac.ofDiv
      (countAdversaryAccept p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0)) NA :=
    of_decide_eq_true hJ0HeavyBool
  have hNotBadChunk : ∀ a, a < p.K → badFracChunkBool a J0 = false := by
    intro a ha
    cases hc : badFracChunkBool a J0
    · rfl
    · exfalso
      have hany : badFracBool J0 = true :=
        (anyRangeBool_eq_true_iff p.K (fun a' => badFracChunkBool a' J0)).mpr ⟨a, ha, hc⟩
      rw [hany] at hNotBadFracBool; simp at hNotBadFracBool
  -- Step 4: On heavy `J0`, select ONE actual non-isolated accepting `M0 ∈ S^{K × τ}` of `P_round3 J0`
  -- avoiding the `D_J0 := Wref^T Q Wref - G0` Gram root locus if `D_J0 ≠ 0`!
  let acc_J0 : (Nat → Vec) → Bool := fun M =>
    checkGramBool p spec A J0 C (P_round2 J0).1 (P_round2 J0).2
      (matOfCols M) (P_round3 J0 (matOfCols M))
  let D_J0 : Mat := fun a b => quadForm p.M spec.Q (Wref a) (Wref b) - (P_round2 J0).2 a b
  -- First pick any non-isolated accepting `M_aux` on `J0` just to establish `(P_round2 J0).2` symmetry!
  obtain ⟨M_aux, _, hMauxPos⟩ := exists_of_sumOverMat_pos S p.K p.tau _ (hHeavyNonIso J0 hJ0HeavyBool)
  have hMauxNonIso : nonIsolatedAcceptBool S p.K p.tau acc_J0 M_aux = true := by
    cases h : nonIsolatedAcceptBool S p.K p.tau acc_J0 M_aux
    · rw [h] at hMauxPos; simp at hMauxPos
    · rfl
  have hMauxAcc : AcceptGram p spec A J0 C (P_round2 J0).1 (P_round2 J0).2
      (matOfCols M_aux) (P_round3 J0 (matOfCols M_aux)) :=
    (checkGramBool_eq_true_iff _ _ _ _ _ _ _ _ _).mp (Bool.and_eq_true_iff.mp hMauxNonIso).1
  have hDJ0_symm : IsSymm p.K D_J0 := by
    intro a b ha hb
    dsimp only [D_J0]
    have hQsymm : quadForm p.M spec.Q (Wref a) (Wref b) = quadForm p.M spec.Q (Wref b) (Wref a) := by
      unfold quadForm matVec
      have s1 : sumR p.M (fun r => Wref a r * sumR p.M (fun c => spec.Q r c * Wref b c)) =
          sumR p.M (fun r => sumR p.M (fun c => Wref a r * (spec.Q r c * Wref b c))) :=
        sumR_congr_ext p.M _ _ (fun r _ => (sumR_mul_left_ext p.M (Wref a r) _).symm)
      have s2 : sumR p.M (fun c => Wref b c * sumR p.M (fun r => spec.Q c r * Wref a r)) =
          sumR p.M (fun c => sumR p.M (fun r => Wref b c * (spec.Q c r * Wref a r))) :=
        sumR_congr_ext p.M _ _ (fun c _ => (sumR_mul_left_ext p.M (Wref b c) _).symm)
      rw [s1, s2, sumR_comm_ge]
      apply sumR_congr_ext; intro c hc; apply sumR_congr_ext; intro r hr
      rw [spec.symm r c hr hc]; ac_rfl
    rw [hQsymm, hMauxAcc.1.2.1 a b ha hb]
  -- Unify both `IsNonzeroMat p.K D_J0` and `¬ IsNonzeroMat p.K D_J0` into a single `M0` choice:
  have hPickM0 : ∃ M0 : Nat → Vec,
      InAlphabetMat S p.K p.tau M0 ∧
      nonIsolatedAcceptBool S p.K p.tau acc_J0 M0 = true ∧
      (IsNonzeroMat p.K D_J0 → gramZeroBool p.K p.tau D_J0 M0 = false) := by
    by_cases hDnz : IsNonzeroMat p.K D_J0
    · have hIso := countAnyIsolatedRow_le S hm_pos p.K p.tau acc_J0
      have hPart := acceptCount_le_nonIsolated_add_isolated S p.K p.tau acc_J0
      have hGramBnd := (gram_zero_prob_theorem_2_1 S hAlph.1 hAlph.2.1 p.K p.tau hTau D_J0 hDJ0_symm hDnz).2
      have hSumFracLe :
          Frac.ofDiv (countAnyIsolatedRow S p.K p.tau acc_J0 + countGramZero S p.K p.tau D_J0) NA ≤ E := by
        dsimp only [E, NA]; unfold romPerQueryGramError
        exact Frac.le_trans (frac_ofDiv_add_same_den hNA_pos) (Frac.add_le_add hIso.2 hGramBnd)
      have hStrictCount :
          countAnyIsolatedRow S p.K p.tau acc_J0 + countGramZero S p.K p.tau D_J0 <
          countAdversaryAccept p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) := by
        have hlt := Frac.lt_of_le_of_lt hSumFracLe hJ0Heavy
        simp only [Frac.ofDiv, hNA_pos, ↓reduceDIte, Frac.lt_def] at hlt
        by_cases hc : countAnyIsolatedRow S p.K p.tau acc_J0 + countGramZero S p.K p.tau D_J0 <
            countAdversaryAccept p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0)
        · exact hc
        · have hge : countAdversaryAccept p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) ≤
              countAnyIsolatedRow S p.K p.tau acc_J0 + countGramZero S p.K p.tau D_J0 := by omega
          have := Nat.mul_le_mul_right NA hge
          omega
      have hPart' : countAdversaryAccept p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) ≤
          countNonIsolatedAccept S p.K p.tau acc_J0 + countAnyIsolatedRow S p.K p.tau acc_J0 := hPart
      have hGoodM_pos : 0 < sumOverMat S p.K p.tau
          (fun M => if nonIsolatedAcceptBool S p.K p.tau acc_J0 M && !gramZeroBool p.K p.tau D_J0 M
                    then 1 else 0) := by
        by_cases h0 : sumOverMat S p.K p.tau
            (fun M => if nonIsolatedAcceptBool S p.K p.tau acc_J0 M && !gramZeroBool p.K p.tau D_J0 M
                      then 1 else 0) = 0
        · exfalso
          have hle : countNonIsolatedAccept S p.K p.tau acc_J0 ≤
              sumOverMat S p.K p.tau
                (fun M => if nonIsolatedAcceptBool S p.K p.tau acc_J0 M && !gramZeroBool p.K p.tau D_J0 M
                          then 1 else 0) +
              countGramZero S p.K p.tau D_J0 := by
            unfold countNonIsolatedAccept countGramZero
            rw [← sumOverMat_add_ge]
            apply sumOverMat_le_ge
            intro M; cases nonIsolatedAcceptBool S p.K p.tau acc_J0 M <;> cases gramZeroBool p.K p.tau D_J0 M <;> decide
          omega
        · omega
      obtain ⟨M0, hM0S, hM0Pos⟩ := exists_of_sumOverMat_pos S p.K p.tau _ hGoodM_pos
      have hM0Both : (nonIsolatedAcceptBool S p.K p.tau acc_J0 M0 && !gramZeroBool p.K p.tau D_J0 M0) = true := by
        cases h : (nonIsolatedAcceptBool S p.K p.tau acc_J0 M0 && !gramZeroBool p.K p.tau D_J0 M0)
        · rw [h] at hM0Pos; simp at hM0Pos
        · rfl
      obtain ⟨hNonIso0, hNotGz0⟩ := Bool.and_eq_true_iff.mp hM0Both
      have hGzFalse : gramZeroBool p.K p.tau D_J0 M0 = false := by
        cases h : gramZeroBool p.K p.tau D_J0 M0
        · rfl
        · rw [h] at hNotGz0; simp at hNotGz0
      exact ⟨M0, hM0S, hNonIso0, fun _ => hGzFalse⟩
    · obtain ⟨M0, hM0S, hM0Pos⟩ := exists_of_sumOverMat_pos S p.K p.tau _ (hHeavyNonIso J0 hJ0HeavyBool)
      have hNonIso0 : nonIsolatedAcceptBool S p.K p.tau acc_J0 M0 = true := by
        cases h : nonIsolatedAcceptBool S p.K p.tau acc_J0 M0
        · rw [h] at hM0Pos; simp at hM0Pos
        · rfl
      exact ⟨M0, hM0S, hNonIso0, fun h => False.elim (hDnz h)⟩
  obtain ⟨M0, hM0S, hM0NonIso, hM0NotGz⟩ := hPickM0
  have hM0Acc : AcceptGram p spec A J0 C (P_round2 J0).1 (P_round2 J0).2
      (matOfCols M0) (P_round3 J0 (matOfCols M0)) :=
    (checkGramBool_eq_true_iff _ _ _ _ _ _ _ _ _).mp (Bool.and_eq_true_iff.mp hM0NonIso).1
  let fam0 := buildRowRewindFamily p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2
    (P_round3 J0) hAlph M0 hM0S hM0NonIso
  have hBB0 : IsBlackBoxRewindFamily p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2
      (P_round3 J0) M0 fam0 :=
    buildRowRewindFamily_isBlackBox p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2
      (P_round3 J0) hAlph M0 hM0S hM0NonIso
  -- Step 5: Compare `fam0` (from `P_round3 J0`) against `fam_Jref` (from `P_round3 J_ref`) via
  -- `pre_J_rational_pinning_or_msis`:
  by_cases hCrossCol : ∃ a, a < p.K ∧
      MSISCollisionLe p A (betaUniq p) (uniqCollisionOfFamilies p fam0 fam_Jref a)
  · obtain ⟨a, ha, hCol⟩ := hCrossCol
    exact TwoStageBin1BlackBoxOutcome.msisUniq J0 J_ref M0 M_Jref fam0 fam_Jref a
      hJ0Bin1 hJrefBin1 hBB0 hBB_Jref ha hCol
  · -- Every row `a < p.K` has `(d0 a, u0 a) = (daRef a, uaRef a)` AND `extractWitnessMatrix p fam0 a = Wref a`,
    -- AND `badFracChunkBool a J0 = false` forces `extractRowDenominator p fam0 a = 1`!
    have hPinAll : ∀ a, a < p.K →
        extractRowDenominator p fam0 a = 1 ∧
        (∀ i, i < p.M → extractWitnessMatrix p fam0 a i = Wref a i) := by
      intro a ha
      let j0 := fam0.jStar a
      let jR := fam_Jref.jStar a
      let d0 := fam0.AlphaFork a a j0 - (matOfCols M0) a j0
      let dR := fam_Jref.AlphaFork a a jR - (matOfCols M_Jref) a jR
      let wb0 : Vec := fun i => fam0.WFork a j0 i - P_round3 J0 (matOfCols M0) j0 i
      let wbR : Vec := fun i => fam_Jref.WFork a jR i - P_round3 J_ref (matOfCols M_Jref) jR i
      have hd0_rel := row_fork_difference_relations p spec A J0 C (P_round2 J0).1 (P_round2 J0).2
        (matOfCols M0) (fam0.AlphaFork a) (P_round3 J0 (matOfCols M0)) (fam0.WFork a) a j0 ha
        (fam0.jStar_lt a ha) hBcol (fam0.same_other a ha) hM0Acc.1 (fam0.forks_accept a ha)
      have hdR_rel := row_fork_difference_relations p spec A J_ref C (P_round2 J_ref).1 (P_round2 J_ref).2
        (matOfCols M_Jref) (fam_Jref.AlphaFork a) (P_round3 J_ref (matOfCols M_Jref)) (fam_Jref.WFork a) a jR ha
        (fam_Jref.jStar_lt a ha) hBcol (fam_Jref.same_other a ha) hMJrefAcc.1 (fam_Jref.forks_accept a ha)
      have hpin0R := pre_J_rational_pinning_or_msis p A (C a) d0 dR wb0 wbR
        hq hBcol (by omega) hBetaUniqLt (fam0.delta_ne_zero a ha) (fam_Jref.delta_ne_zero a ha)
        (fam0.delta_bnd a ha) (fam_Jref.delta_bnd a ha) hd0_rel.1 hdR_rel.1
        hd0_rel.2.2.2 hdR_rel.2.2.2
      have hpinRR := (pre_J_rational_pinning_or_msis p A (C a) dR dR wbR wbR
        hq hBcol (by omega) hBetaUniqLt (fam_Jref.delta_ne_zero a ha) (fam_Jref.delta_ne_zero a ha)
        (fam_Jref.delta_bnd a ha) (fam_Jref.delta_bnd a ha) hdR_rel.1 hdR_rel.1
        hdR_rel.2.2.2 hdR_rel.2.2.2).2 (fam_Jref.delta_coprime a ha)
      rcases hpin0R.1 with hCol | ⟨_, hDenEq, hNumEq⟩
      · exact False.elim (hCrossCol ⟨a, ha, hCol⟩)
      · have hCtr0 := (hpin0R.2 (fam0.delta_coprime a ha)).2.2.2.2.1 hq3 hOdd
        have hCtrR := hpinRR.2.2.2.2.1 hq3 hOdd
        have hEqW : ∀ i, i < p.M → extractWitnessMatrix p fam0 a i = Wref a i := by
          intro i hi
          have e0 : ctrMod p.q (modInv (((canonicalReducedWitness p.M d0 wb0).1 : Nat) : Int) p.q *
              (canonicalReducedWitness p.M d0 wb0).2 i) = extractWitnessMatrix p fam0 a i := hCtr0 i hi
          have eR : ctrMod p.q (modInv ((daRef a : Nat) : Int) p.q * uaRef a i) = Wref a i := hCtrR i hi
          rw [hDenEq, hNumEq i hi] at e0
          exact e0.symm.trans eR
        have hEqWmod : ∀ i, i < p.M → wModRef a i = extractWitnessMatrix p fam0 a i := by
          intro i hi
          have eR : wModRef a i = Wref a i := hCtrR i hi
          exact eR.trans (hEqW i hi).symm
        -- Now prove `daRef a = 1` from `badFracChunkBool a J0 = false`!
        have hda_ge1 : 1 ≤ daRef a := hpinRR.1.1
        have hda1 : daRef a = 1 := by
          by_cases h2 : 2 ≤ daRef a
          · exfalso
            obtain ⟨⟨_, hdaMax, hcop_da⟩, ⟨_, hua_coord⟩, _, _, _, hIrred⟩ := hpinRR
            rcases hIrred with ⟨h1, _⟩ | ⟨_, iStar, hiStar, hNotDvd⟩
            · change daRef a = 1 at h1; omega
            · have hclr := bin1_disjoint_coset_fractional_clearing p.q p.nProj p.M (daRef a) iStar
                p.deltaMax p.bProj (bCol p) (uaRef a) hq3 hOdd h2 hdaMax hcop_da hiStar hbProj hBcol
                (hua_coord iStar hiStar) hNotDvd hMargin
              -- Show `ip p.M (J0 r) (wModRef a) % q = (P_round2 J0).1 a r % q` for all `r < p.nProj`!
              obtain ⟨md0, hmd0⟩ := modInv_mul_dvd_sub_one d0 p.q (fam0.delta_coprime a ha)
              have hdvd_coord : ∀ i, i < p.M → (p.q : Int) ∣ (d0 * wModRef a i - wb0 i) := by
                intro i hi
                rw [hEqWmod i hi]
                obtain ⟨kc, hkc⟩ := ctrMod_dvd_sub p.q (modInv d0 p.q * wb0 i)
                refine ⟨d0 * kc + md0 * wb0 i, ?_⟩
                have hws : extractWitnessMatrix p fam0 a i = modInv d0 p.q * wb0 i + (p.q : Int) * kc := by
                  dsimp only [extractWitnessMatrix, extractCenteredLift, j0, d0, wb0] at hkc ⊢
                  omega
                have hdi : d0 * modInv d0 p.q = 1 + (p.q : Int) * md0 := by omega
                calc d0 * extractWitnessMatrix p fam0 a i - wb0 i
                    = (d0 * modInv d0 p.q) * wb0 i + (p.q : Int) * (d0 * kc) - wb0 i := by
                      rw [hws, Int.mul_add]; congr 1; congr 1 <;> ac_rfl
                  _ = (1 + (p.q : Int) * md0) * wb0 i + (p.q : Int) * (d0 * kc) - wb0 i := by rw [hdi]
                  _ = (p.q : Int) * (d0 * kc + md0 * wb0 i) := by
                      rw [Int.add_mul, Int.one_mul, Int.mul_add]
                      have : ((p.q : Int) * md0) * wb0 i = (p.q : Int) * (md0 * wb0 i) := Int.mul_assoc _ _ _
                      rw [this]; omega
              have hCongrJ0 : ∀ r, r < p.nProj →
                  ip p.M (J0 r) (wModRef a) % (p.q : Int) = (P_round2 J0).1 a r % (p.q : Int) := by
                intro r hr
                have hdvd_ip : (p.q : Int) ∣ (d0 * ip p.M (J0 r) (wModRef a) - ip p.M (J0 r) wb0) := by
                  unfold ip
                  rw [← sumR_mul_left_ext, ← sumR_sub_ext]
                  have haux : ∀ m, m ≤ p.M →
                      (p.q : Int) ∣ sumR m (fun i => d0 * (J0 r i * wModRef a i) - J0 r i * wb0 i) := by
                    intro m hm; induction m with
                    | zero => exact ⟨0, by simp [sumR]⟩
                    | succ m ihm =>
                      simp only [sumR]
                      obtain ⟨k1, hk1⟩ := ihm (by omega)
                      obtain ⟨k2, hk2⟩ := hdvd_coord m (by omega)
                      refine ⟨k1 + J0 r m * k2, ?_⟩
                      have hterm : d0 * (J0 r m * wModRef a m) - J0 r m * wb0 m =
                          J0 r m * (d0 * wModRef a m - wb0 m) := by
                        have c1 : d0 * (J0 r m * wModRef a m) = J0 r m * (d0 * wModRef a m) := by ac_rfl
                        rw [c1, ← Int.mul_sub]
                      rw [hterm, hk1, hk2, Int.mul_add]; congr 1; ac_rfl
                  exact haux p.M (Nat.le_refl _)
                obtain ⟨kip, hkip⟩ := hdvd_ip
                have hjw := hd0_rel.2.1 r hr
                have hmod0 : (ip p.M (J0 r) wb0 - d0 * (P_round2 J0).1 a r) % (p.q : Int) = 0 := by
                  rw [Int.sub_emod, hjw, Int.sub_self, Int.zero_emod]
                obtain ⟨ky, hky⟩ := Int.dvd_of_emod_eq_zero hmod0
                have hdvd_dY : (p.q : Int) ∣ (d0 * (ip p.M (J0 r) (wModRef a) - (P_round2 J0).1 a r)) := by
                  refine ⟨kip + ky, ?_⟩; rw [Int.mul_sub, Int.mul_add]; omega
                obtain ⟨kd, hkd⟩ := hdvd_dY
                let X := ip p.M (J0 r) (wModRef a) - (P_round2 J0).1 a r
                have hdvdX : (p.q : Int) ∣ X := by
                  refine ⟨modInv d0 p.q * kd - md0 * X, ?_⟩
                  have hdi : d0 * modInv d0 p.q = 1 + (p.q : Int) * md0 := by omega
                  calc X = (d0 * modInv d0 p.q - (p.q : Int) * md0) * X := by rw [hdi]; simp
                    _ = modInv d0 p.q * (d0 * X) - (p.q : Int) * (md0 * X) := by rw [Int.sub_mul]; congr 1 <;> ac_rfl
                    _ = modInv d0 p.q * ((p.q : Int) * kd) - (p.q : Int) * (md0 * X) := by rw [hkd]
                    _ = (p.q : Int) * (modInv d0 p.q * kd - md0 * X) := by
                        have c1 : modInv d0 p.q * ((p.q : Int) * kd) = (p.q : Int) * (modInv d0 p.q * kd) := by ac_rfl
                        rw [c1, ← Int.mul_sub]
                obtain ⟨tx, htx⟩ := hdvdX
                have hX : ip p.M (J0 r) (wModRef a) = (P_round2 J0).1 a r + (p.q : Int) * tx := by
                  dsimp only [X] at htx; omega
                rw [hX, Int.add_mul_emod_self_left]
              have hSqPass : (sq p.nProj fun r => ctrMod p.q (ip p.M (J0 r) (wModRef a))) ≤ p.bProj * p.bProj :=
                hclr.2.2.2 J0 ((P_round2 J0).1 a) (hM0Acc.1.1 a ha) hCongrJ0
              have hChunkTrue : badFracChunkBool a J0 = true := by
                simp only [badFracChunkBool, decide_eq_true h2, decide_eq_true hSqPass, Bool.and_self]
              rw [hNotBadChunk a ha] at hChunkTrue; cases hChunkTrue
          · omega
        exact ⟨hDenEq.trans hda1, hEqW⟩
    have hCleared0 : ∀ a, a < p.K → extractRowDenominator p fam0 a = 1 :=
      fun a ha => (hPinAll a ha).1
    have hMain0 := cleared_denominator_gram_soundness p spec A J0 C (P_round2 J0).1 (P_round2 J0).2
      (matOfCols M0) (P_round3 J0 (matOfCols M0)) fam0 hq3 hOdd (by omega) hBcol hDmax
      hBetaUniqLt hBetaConsUncondLt (alphaBounded_of_inAlphabetMat hAlph.2.2.1 hM0S) hM0Acc hCleared0
    rcases hMain0 with ⟨j, hj, hConsMsis⟩ | ⟨_, hD0nz, hQuad0⟩ | hValid0
    · exact TwoStageBin1BlackBoxOutcome.msisCons J0 M0 fam0 j hJ0Bin1 hBB0 hj hConsMsis
    · exfalso
      have hD_eq : ∀ a < p.K, ∀ b < p.K,
          quadForm p.M spec.Q (extractWitnessMatrix p fam0 a) (extractWitnessMatrix p fam0 b) -
            (P_round2 J0).2 a b = D_J0 a b := by
        intro a ha b hb
        dsimp only [D_J0]
        congr 1
        unfold quadForm matVec
        apply sumR_congr_ext; intro r hr
        rw [(hPinAll a ha).2 r hr]
        congr 1
        apply sumR_congr_ext; intro c hc
        rw [(hPinAll b hb).2 c hc]
      have hDJ0_nz : IsNonzeroMat p.K D_J0 := by
        obtain ⟨a, ha, b, hb, hne⟩ := hD0nz
        refine ⟨a, ha, b, hb, ?_⟩
        rw [← hD_eq a ha b hb]; exact hne
      have hGzFalse := hM0NotGz hDJ0_nz
      have hGzTrue : gramZeroBool p.K p.tau D_J0 M0 = true := by
        unfold gramZeroBool
        rw [allRangeBool_eq_true_iff]; intro j1 hj1
        rw [allRangeBool_eq_true_iff]; intro j2 hj2
        apply decide_eq_true
        have hq0 := hQuad0 j1 hj1 j2 hj2
        have hqf_congr : quadForm p.K D_J0 (M0 j1) (M0 j2) =
            quadForm p.K (fun a b =>
              quadForm p.M spec.Q (extractWitnessMatrix p fam0 a) (extractWitnessMatrix p fam0 b) -
                (P_round2 J0).2 a b)
              (fun a => (matOfCols M0) a j1) (fun a => (matOfCols M0) a j2) := by
          unfold quadForm matVec matOfCols
          apply sumR_congr_ext; intro a ha; congr 1
          apply sumR_congr_ext; intro b hb; dsimp only
          rw [← hD_eq a ha b hb]; rfl
        rw [hqf_congr]; exact hq0
      rw [hGzTrue] at hGzFalse; cases hGzFalse
    · exact TwoStageBin1BlackBoxOutcome.witness J0 M0 fam0 hJ0Bin1 hBB0 hValid0

/-! ### Computable Query-Bounded Black-Box Extractor (`runTwoStageBin1Extractor`) -/

/-- Output of the computable query-bounded black-box extractor `runTwoStageBin1Extractor`. -/
inductive ExtractorResult (p : GramParams) where
  | abort
  | witness (W : Nat → Vec)
  | msisUniq (z : Vec)
  | msisCons (z : Vec)

/-- Correctness specification of a non-aborting `ExtractorResult`. -/
def extractorGood (p : GramParams) (spec : PositiveConeSpec p.M) (A : Mat) (C : Nat → Vec) :
    ExtractorResult p → Prop
  | .abort      => False
  | .msisUniq z => MSISCollisionLe p A (betaUniq p) z
  | .msisCons z => MSISCollisionLe p A (betaConsUncond p) z
  | .witness W  => ∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (W a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      energy p.M spec (W a) = 0

/-- Executable `Bool` check for `MSISCollisionLe p A beta z` (`0 < p.q`). -/
def msisCollisionLeBool (p : GramParams) (A : Mat) (beta : Int) (z : Vec) : Bool :=
  anyRangeBool p.M (fun i => decide (z i % (p.q : Int) ≠ 0)) &&
  allRangeBool (nSis p) (fun k => decide (ip p.M (A k) z % (p.q : Int) = 0)) &&
  decide (sq p.M z ≤ beta * beta)

theorem msisCollisionLeBool_eq_true_iff (p : GramParams) (A : Mat) (beta : Int) (z : Vec) :
    msisCollisionLeBool p A beta z = true ↔ MSISCollisionLe p A beta z := by
  unfold msisCollisionLeBool MSISCollisionLe
  simp only [Bool.and_eq_true, anyRangeBool_eq_true_iff, allRangeBool_eq_true_iff, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨⟨i, hi, hnz⟩, hker⟩, hsq⟩
    refine ⟨⟨i, hi, ?_⟩, hker, hsq⟩
    intro hdvd
    exact hnz (Int.emod_eq_zero_of_dvd hdvd)
  · rintro ⟨⟨i, hi, hndvd⟩, hker, hsq⟩
    refine ⟨⟨⟨i, hi, ?_⟩, hker⟩, hsq⟩
    intro hmod
    exact hndvd (Int.dvd_of_emod_eq_zero hmod)

/-- Executable `Bool` check verifying `W` opens `C` under `A` mod `q` and satisfies `energy = 0`. -/
def validExtractedWitnessBool (p : GramParams) (spec : PositiveConeSpec p.M)
    (A : Mat) (C : Nat → Vec) (W : Nat → Vec) : Bool :=
  allRangeBool p.K (fun a =>
    allRangeBool (nSis p) (fun k => decide (ip p.M (A k) (W a) % (p.q : Int) = C a k % (p.q : Int))) &&
    decide (energy p.M spec (W a) = 0))

theorem validExtractedWitnessBool_eq_true_iff (p : GramParams) (spec : PositiveConeSpec p.M)
    (A : Mat) (C : Nat → Vec) (W : Nat → Vec) :
    validExtractedWitnessBool p spec A C W = true ↔
      (∀ a, a < p.K →
        (∀ k, k < nSis p → ip p.M (A k) (W a) % (p.q : Int) = C a k % (p.q : Int)) ∧
        energy p.M spec (W a) = 0) := by
  unfold validExtractedWitnessBool
  simp only [allRangeBool_eq_true_iff, Bool.and_eq_true, decide_eq_true_eq]

/-- Computable single-row fork search over `nTry` candidate challenge rows `tries a 0 .. tries a (nTry - 1)`
making at most `nTry` oracle calls to `P_round3 J` (zero `Classical.choose`). -/
def findRowForkComputable (p : GramParams) (spec : PositiveConeSpec p.M)
    (A J : Mat) (C Y : Nat → Vec) (G : Mat)
    (P_round3_J : Mat → (Nat → Vec)) (M : Nat → Vec) (W0 : Nat → Vec)
    (a : Nat) (tries_a : Nat → Vec) : Nat → Option (Int × Vec)
  | 0 => none
  | t + 1 =>
    match findRowForkComputable p spec A J C Y G P_round3_J M W0 a tries_a t with
    | some res => some res
    | none =>
      let r := tries_a t
      match (List.range p.tau).find? (fun j => r j != M j a) with
      | none => none
      | some j =>
        let MF := setMatRow p.tau M a r
        let WF := P_round3_J (matOfCols MF)
        if checkGramBool p spec A J C Y G (matOfCols MF) WF then
          some (r j - M j a, fun i => WF j i - W0 j i)
        else
          none

/-- Helper folding `a` rows of computable single-row fork search. -/
def collectRowForks (p : GramParams) (spec : PositiveConeSpec p.M)
    (A J : Mat) (C Y : Nat → Vec) (G : Mat)
    (P_round3_J : Mat → (Nat → Vec)) (M : Nat → Vec) (W0 : Nat → Vec)
    (tries : Nat → Nat → Vec) (nTry : Nat) : Nat → Option (Nat → Int × Vec)
  | 0 => some (fun _ => (1, fun _ => 0))
  | a + 1 =>
    match collectRowForks p spec A J C Y G P_round3_J M W0 tries nTry a,
          findRowForkComputable p spec A J C Y G P_round3_J M W0 a (tries a) nTry with
    | some prev, some cur => some (fun x => if x = a then cur else prev x)
    | _, _ => none

/-- Computable single-stage extraction pass making at most `1 + p.K * nTry` oracle calls to `P_round3 J`. -/
def runOneStageAttempt (p : GramParams) (spec : PositiveConeSpec p.M)
    (A J : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (M : Nat → Vec) (tries : Nat → Nat → Vec) (nTry : Nat) :
    Option ((Nat → Vec) × (Nat → Int) × (Nat → Vec)) :=
  let YG := P_round2 J
  let W0 := P_round3 J (matOfCols M)
  if checkGramBool p spec A J C YG.1 YG.2 (matOfCols M) W0 then
    match collectRowForks p spec A J C YG.1 YG.2 (P_round3 J) M W0 tries nTry p.K with
    | none => none
    | some forks => some (W0, fun a => (forks a).1, fun a => (forks a).2)
  else
    none

/-- **Computable Query-Bounded Black-Box Two-Stage Extractor (`runTwoStageBin1Extractor`)**:
Executes two bounded rewinding attempts `(J1, M1, tries1)` and `(J2, M2, tries2)` making at most
`2 * (1 + p.K * nTry)` calls to `P_round3` and `2` calls to `P_round2` (100% computable `def`,
zero `Classical.choose`, zero exponential search), returning `ExtractorResult p`. -/
def runTwoStageBin1Extractor (p : GramParams) (spec : PositiveConeSpec p.M)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (J1 J2 : Mat) (M1 M2 : Nat → Vec)
    (tries1 tries2 : Nat → Nat → Vec) (nTry : Nat) : ExtractorResult p :=
  match runOneStageAttempt p spec A J1 C P_round2 P_round3 M1 tries1 nTry,
        runOneStageAttempt p spec A J2 C P_round2 P_round3 M2 tries2 nTry with
  | some (_, delta1, wBar1), some (W2_0, delta2, wBar2) =>
    match (List.range p.K).find? (fun a =>
      let z : Vec := fun i => delta2 a * wBar1 a i - delta1 a * wBar2 a i
      msisCollisionLeBool p A (betaUniq p) z) with
    | some a =>
      .msisUniq (fun i => delta2 a * wBar1 a i - delta1 a * wBar2 a i)
    | none =>
      let Wstar : Nat → Vec := fun a => extractCenteredLift p.q (delta2 a) (wBar2 a)
      match (List.range p.tau).find? (fun j =>
        let ej : Vec := fun i => W2_0 j i - sumR p.K (fun a => Wstar a i * M2 j a)
        msisCollisionLeBool p A (betaConsUncond p) ej) with
      | some j =>
        .msisCons (fun i => W2_0 j i - sumR p.K (fun a => Wstar a i * M2 j a))
      | none =>
        if validExtractedWitnessBool p spec A C Wstar then
          .witness Wstar
        else
          .abort
  | _, _ => .abort

/-- **Unconditional Soundness of the Computable Black-Box Extractor (`runTwoStageBin1Extractor_sound`)**:
Whenever `runTwoStageBin1Extractor` does not return `.abort`, its returned witness or MSIS collision
vector satisfies `extractorGood p spec A C` (computed strictly from `≤ 2 * (1 + p.K * nTry)` oracle calls). -/
theorem runTwoStageBin1Extractor_sound
    (p : GramParams) (spec : PositiveConeSpec p.M)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (J1 J2 : Mat) (M1 M2 : Nat → Vec)
    (tries1 tries2 : Nat → Nat → Vec) (nTry : Nat)
    (hNoAbort : (match runTwoStageBin1Extractor p spec A C P_round2 P_round3 J1 J2 M1 M2 tries1 tries2 nTry with
                 | .abort => false | _ => true) = true) :
    extractorGood p spec A C
      (runTwoStageBin1Extractor p spec A C P_round2 P_round3 J1 J2 M1 M2 tries1 tries2 nTry) := by
  unfold runTwoStageBin1Extractor at hNoAbort ⊢
  cases h1 : runOneStageAttempt p spec A J1 C P_round2 P_round3 M1 tries1 nTry with
  | none => rw [h1] at hNoAbort; simp at hNoAbort
  | some r1 =>
    rw [h1] at hNoAbort
    cases h2 : runOneStageAttempt p spec A J2 C P_round2 P_round3 M2 tries2 nTry with
    | none => rw [h2] at hNoAbort; simp at hNoAbort
    | some r2 =>
      rw [h2] at hNoAbort
      rcases r1 with ⟨W1_0, delta1, wBar1⟩
      rcases r2 with ⟨W2_0, delta2, wBar2⟩
      dsimp only at hNoAbort ⊢
      cases hf1 : (List.range p.K).find? (fun a =>
          msisCollisionLeBool p A (betaUniq p)
            (fun i => delta2 a * wBar1 a i - delta1 a * wBar2 a i)) with
      | some a =>
        simp only [extractorGood]
        exact (msisCollisionLeBool_eq_true_iff _ _ _ _).mp
          (List.find?_some (p := fun a => msisCollisionLeBool p A (betaUniq p)
            (fun i => delta2 a * wBar1 a i - delta1 a * wBar2 a i)) hf1)
      | none =>
        rw [hf1] at hNoAbort
        dsimp only at hNoAbort
        cases hf2 : (List.range p.tau).find? (fun j =>
            msisCollisionLeBool p A (betaConsUncond p)
              (fun i => W2_0 j i - sumR p.K (fun a =>
                extractCenteredLift p.q (delta2 a) (wBar2 a) i * M2 j a))) with
        | some j =>
          simp only [extractorGood]
          exact (msisCollisionLeBool_eq_true_iff _ _ _ _).mp
            (List.find?_some (p := fun j => msisCollisionLeBool p A (betaConsUncond p)
              (fun i => W2_0 j i - sumR p.K (fun a =>
                extractCenteredLift p.q (delta2 a) (wBar2 a) i * M2 j a))) hf2)
        | none =>
          rw [hf2] at hNoAbort
          dsimp only at hNoAbort
          by_cases hv : validExtractedWitnessBool p spec A C
              (fun a => extractCenteredLift p.q (delta2 a) (wBar2 a)) = true
          · simp only [hv, ↓reduceIte, extractorGood]
            exact (validExtractedWitnessBool_eq_true_iff p spec A C _).mp hv
          · have hvf : validExtractedWitnessBool p spec A C
                (fun a => extractCenteredLift p.q (delta2 a) (wBar2 a)) = false := by
              cases h : validExtractedWitnessBool p spec A C
                (fun a => extractCenteredLift p.q (delta2 a) (wBar2 a)) <;> simp_all
            rw [hvf] at hNoAbort; simp at hNoAbort

private theorem find?_some_of_exists {n : Nat} {P : Nat → Bool}
    (hex : ∃ k, k < n ∧ P k = true) :
    ∃ a, (List.range n).find? P = some a := by
  cases hf : (List.range n).find? P with
  | some a => exact ⟨a, rfl⟩
  | none =>
    obtain ⟨k, hk, hPk⟩ := hex
    have hfalse := List.find?_eq_none.mp hf k (List.mem_range.mpr hk)
    rw [hPk] at hfalse; simp at hfalse

/-- If `fam` is an `IsBlackBoxRewindFamily` on `(J, M)`, feeding its `K` fork vectors into `tries` at
trial `0` causes `runOneStageAttempt` (with `nTry = 1`, i.e., `1 + K` queries) to recover the
exact `(delta, wBar)` fork pairs of `fam` on every row `a < p.K`. -/
private theorem runOneStageAttempt_recovers_family
    (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A J : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (M : Nat → Vec)
    (fam : RowRewindFamily p spec A J C (P_round2 J).1 (P_round2 J).2
      (matOfCols M) (P_round3 J (matOfCols M)))
    (hBB : IsBlackBoxRewindFamily p spec S A J C (P_round2 J).1 (P_round2 J).2 (P_round3 J) M fam) :
    ∃ (tries : Nat → Nat → Vec) (deltaOut : Nat → Int) (wBarOut : Nat → Vec),
      (∀ a, a < p.K → InAlphabetVec S p.tau (tries a 0)) ∧
      runOneStageAttempt p spec A J C P_round2 P_round3 M tries 1 =
        some (P_round3 J (matOfCols M), deltaOut, wBarOut) ∧
      (∀ a, a < p.K →
        deltaOut a = fam.AlphaFork a a (fam.jStar a) - (matOfCols M) a (fam.jStar a) ∧
        wBarOut a = (fun i => fam.WFork a (fam.jStar a) i - P_round3 J (matOfCols M) (fam.jStar a) i)) := by
  let rOf : Nat → Vec := fun a =>
    if ha : a < p.K then Classical.choose (hBB.2.2 a ha) else fun _ => 0
  let tries : Nat → Nat → Vec := fun a _ => rOf a
  have hrInS : ∀ a, a < p.K → InAlphabetVec S p.tau (tries a 0) := by
    intro a ha; dsimp only [tries, rOf]; simp only [ha, ↓reduceDIte]
    exact (Classical.choose_spec (hBB.2.2 a ha)).1
  have hRowFind : ∀ a, a < p.K →
      findRowForkComputable p spec A J C (P_round2 J).1 (P_round2 J).2
        (P_round3 J) M (P_round3 J (matOfCols M)) a (tries a) 1 =
        some (fam.AlphaFork a a (fam.jStar a) - (matOfCols M) a (fam.jStar a),
              fun i => fam.WFork a (fam.jStar a) i - P_round3 J (matOfCols M) (fam.jStar a) i) := by
    intro a ha
    obtain ⟨r_a, hrIn, _, hFindEq, hAlphaEq, hWEq, hCheckEq⟩ := hBB.2.2 a ha
    let rc := Classical.choose (hBB.2.2 a ha)
    have hrcSpec :
        InAlphabetVec S p.tau rc ∧
        rc (fam.jStar a) ≠ M (fam.jStar a) a ∧
        (List.range p.tau).find? (fun j => rc j != M j a) = some (fam.jStar a) ∧
        fam.AlphaFork a = matOfCols (setMatRow p.tau M a rc) ∧
        fam.WFork a = P_round3 J (matOfCols (setMatRow p.tau M a rc)) ∧
        checkGramBool p spec A J C (P_round2 J).1 (P_round2 J).2 (fam.AlphaFork a) (fam.WFork a) = true :=
      Classical.choose_spec (hBB.2.2 a ha)
    have hr_eq : rOf a = rc := by dsimp only [rOf, rc]; simp only [ha, ↓reduceDIte]
    have hj : fam.jStar a < p.tau := fam.jStar_lt a ha
    have hAlphaEntry : rc (fam.jStar a) = fam.AlphaFork a a (fam.jStar a) := by
      have h1 := congrFun (congrFun hrcSpec.2.2.2.1 a) (fam.jStar a)
      rw [h1]; simp [matOfCols, setMatRow, hj, updateAt]
    have hCheckMF : checkGramBool p spec A J C (P_round2 J).1 (P_round2 J).2
        (matOfCols (setMatRow p.tau M a rc))
        (P_round3 J (matOfCols (setMatRow p.tau M a rc))) = true := by
      have hW_eq : P_round3 J (fam.AlphaFork a) = fam.WFork a := by
        rw [hrcSpec.2.2.2.1]; exact hrcSpec.2.2.2.2.1.symm
      rw [← hrcSpec.2.2.2.1, hW_eq]; exact hrcSpec.2.2.2.2.2
    unfold findRowForkComputable
    dsimp only [tries]
    rw [hr_eq]
    change (match findRowForkComputable p spec A J C (P_round2 J).1 (P_round2 J).2
                  (P_round3 J) M (P_round3 J (matOfCols M)) a (fun _ => rc) 0 with
            | some res => some res
            | none =>
              match (List.range p.tau).find? (fun j => rc j != M j a) with
              | none => none
              | some j =>
                let MF := setMatRow p.tau M a rc
                let WF := P_round3 J (matOfCols MF)
                if checkGramBool p spec A J C (P_round2 J).1 (P_round2 J).2 (matOfCols MF) WF then
                  some (rc j - M j a, fun i => WF j i - P_round3 J (matOfCols M) j i)
                else none) = _
    dsimp only [findRowForkComputable]
    rw [hrcSpec.2.2.1]
    dsimp only
    rw [hCheckMF]
    simp only [↓reduceIte, hAlphaEntry, ← hrcSpec.2.2.2.2.1]; rfl
  have hCollect : ∀ k, k ≤ p.K →
      ∃ fn : Nat → Int × Vec,
        collectRowForks p spec A J C (P_round2 J).1 (P_round2 J).2
          (P_round3 J) M (P_round3 J (matOfCols M)) tries 1 k = some fn ∧
        (∀ a, a < k →
          fn a = (fam.AlphaFork a a (fam.jStar a) - (matOfCols M) a (fam.jStar a),
                  fun i => fam.WFork a (fam.jStar a) i - P_round3 J (matOfCols M) (fam.jStar a) i)) := by
    intro k hk; induction k with
    | zero => refine ⟨fun _ => (1, fun _ => 0), rfl, fun _ ha => by omega⟩
    | succ k ihk =>
      obtain ⟨fnPrev, hPrevEq, hPrevSpec⟩ := ihk (by omega)
      have hkLt : k < p.K := by omega
      refine ⟨fun x => if x = k then
                (fam.AlphaFork k k (fam.jStar k) - (matOfCols M) k (fam.jStar k),
                 fun i => fam.WFork k (fam.jStar k) i - P_round3 J (matOfCols M) (fam.jStar k) i)
              else fnPrev x, ?_, ?_⟩
      · unfold collectRowForks
        rw [hPrevEq, hRowFind k hkLt]
      · intro a ha
        by_cases hak : a = k
        · subst hak; simp
        · simp [hak, hPrevSpec a (by omega)]
  obtain ⟨fnAll, hAllEq, hAllSpec⟩ := hCollect p.K (Nat.le_refl _)
  refine ⟨tries, fun a => (fnAll a).1, fun a => (fnAll a).2, hrInS, ?_, ?_⟩
  · unfold runOneStageAttempt
    dsimp only
    rw [hBB.2.1]; simp only [↓reduceIte, hAllEq]
  · intro a ha
    dsimp only
    rw [hAllSpec a ha]; exact ⟨rfl, rfl⟩

/-- **Existence of Winning Oracle-Query Coins for the Computable `2(1 + K)`-Query Black-Box Extractor
(`exists_winning_coins_runTwoStageBin1Extractor`)**:
Under `CertifiedStrictProfile p` and `ValidChallengeAlphabet p S`, whenever `(P_round2, P_round3)`
has joint acceptance rate exceeding `K / 2^nProj + K / |S|^τ + epsGram(|S|, τ)`, there exist valid
challenges `(J1, J2, M1, M2, tries1, tries2)` in `Bin_1 × S` such that the **computable,
`Classical.choose`-free** `2 * (1 + p.K)`-query extractor `runTwoStageBin1Extractor ... 1` returns
a non-aborting output satisfying `extractorGood p spec A C`. -/
theorem exists_winning_coins_runTwoStageBin1Extractor
    (p : GramParams) (spec : PositiveConeSpec p.M) (S : List Int)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (hStrict : CertifiedStrictProfile p)
    (hAlph : ValidChallengeAlphabet p S)
    (hJointHeavy :
      Frac.ofDiv p.K (2 ^ p.nProj) + romPerQueryGramError p.K S.length p.tau <
      Frac.ofDiv (countTwoStageBin1Accept p spec S A C P_round2 P_round3)
        ((4 ^ (p.nProj * p.M)) * (S.length ^ (p.K * p.tau)))) :
    ∃ (J1 J2 : Mat) (M1 M2 : Nat → Vec) (tries1 tries2 : Nat → Nat → Vec),
      IsBin1Mat p.M p.nProj J1 ∧ IsBin1Mat p.M p.nProj J2 ∧
      InAlphabetMat S p.K p.tau M1 ∧ InAlphabetMat S p.K p.tau M2 ∧
      (∀ a, a < p.K → InAlphabetVec S p.tau (tries1 a 0) ∧ InAlphabetVec S p.tau (tries2 a 0)) ∧
      extractorGood p spec A C
        (runTwoStageBin1Extractor p spec A C P_round2 P_round3 J1 J2 M1 M2 tries1 tries2 1) := by
  have hOut := two_stage_bin1_strict_knowledge_soundness p spec S A C P_round2 P_round3
    hStrict hAlph hJointHeavy
  cases hOut with
  | msisUniq J1 J2 M1 M2 fam1 fam2 a hJ1 hJ2 hBB1 hBB2 ha hCol =>
    obtain ⟨tries1, d1, wb1, hIn1, hRun1, hSpec1⟩ :=
      runOneStageAttempt_recovers_family p spec S A J1 C P_round2 P_round3 M1 fam1 hBB1
    obtain ⟨tries2, d2, wb2, hIn2, hRun2, hSpec2⟩ :=
      runOneStageAttempt_recovers_family p spec S A J2 C P_round2 P_round3 M2 fam2 hBB2
    refine ⟨J1, J2, M1, M2, tries1, tries2, hJ1, hJ2, hBB1.1, hBB2.1,
      fun a' ha' => ⟨hIn1 a' ha', hIn2 a' ha'⟩, ?_⟩
    apply runTwoStageBin1Extractor_sound
    unfold runTwoStageBin1Extractor
    rw [hRun1, hRun2]
    dsimp only
    obtain ⟨aFound, hFindA⟩ := find?_some_of_exists (n := p.K)
      (P := fun a' => msisCollisionLeBool p A (betaUniq p) (fun i => d2 a' * wb1 a' i - d1 a' * wb2 a' i))
      ⟨a, ha, (msisCollisionLeBool_eq_true_iff _ _ _ _).mpr (by
        have hvec : (fun i => d2 a * wb1 a i - d1 a * wb2 a i) = uniqCollisionOfFamilies p fam1 fam2 a := by
          funext i; rw [(hSpec1 a ha).1, (hSpec1 a ha).2, (hSpec2 a ha).1, (hSpec2 a ha).2]; rfl
        rw [hvec]; exact hCol)⟩
    rw [hFindA]
  | msisCons J0 M0 fam0 j hJ0 hBB0 hj hCol =>
    obtain ⟨tries0, d0, wb0, hIn0, hRun0, hSpec0⟩ :=
      runOneStageAttempt_recovers_family p spec S A J0 C P_round2 P_round3 M0 fam0 hBB0
    refine ⟨J0, J0, M0, M0, tries0, tries0, hJ0, hJ0, hBB0.1, hBB0.1,
      fun a' ha' => ⟨hIn0 a' ha', hIn0 a' ha'⟩, ?_⟩
    apply runTwoStageBin1Extractor_sound
    unfold runTwoStageBin1Extractor
    rw [hRun0]
    dsimp only
    cases hf1 : (List.range p.K).find? (fun a =>
        msisCollisionLeBool p A (betaUniq p) (fun i => d0 a * wb0 a i - d0 a * wb0 a i)) with
    | some _ => rfl
    | none =>
      dsimp only
      have hWstarEq : ∀ a, a < p.K →
          extractCenteredLift p.q (d0 a) (wb0 a) = extractWitnessMatrix p fam0 a := by
        intro a ha
        rw [(hSpec0 a ha).1, (hSpec0 a ha).2]; rfl
      obtain ⟨jFound, hFindJ⟩ := find?_some_of_exists (n := p.tau)
        (P := fun j' => msisCollisionLeBool p A (betaConsUncond p)
          (fun i => P_round3 J0 (matOfCols M0) j' i -
            sumR p.K (fun a => extractCenteredLift p.q (d0 a) (wb0 a) i * M0 j' a)))
        ⟨j, hj, (msisCollisionLeBool_eq_true_iff _ _ _ _).mpr (by
          have hvec : (fun i => P_round3 J0 (matOfCols M0) j i -
              sumR p.K (fun a => extractCenteredLift p.q (d0 a) (wb0 a) i * M0 j a)) =
              consCollisionOfFamily p fam0 j := by
            funext i
            unfold consCollisionOfFamily
            congr 1
            exact sumR_congr_ext p.K _ _ (fun a ha => by rw [hWstarEq a ha]; rfl)
          rw [hvec]; exact hCol)⟩
      rw [hFindJ]
  | witness J0 M0 fam0 hJ0 hBB0 hValid =>
    obtain ⟨tries0, d0, wb0, hIn0, hRun0, hSpec0⟩ :=
      runOneStageAttempt_recovers_family p spec S A J0 C P_round2 P_round3 M0 fam0 hBB0
    refine ⟨J0, J0, M0, M0, tries0, tries0, hJ0, hJ0, hBB0.1, hBB0.1,
      fun a' ha' => ⟨hIn0 a' ha', hIn0 a' ha'⟩, ?_⟩
    apply runTwoStageBin1Extractor_sound
    unfold runTwoStageBin1Extractor
    rw [hRun0]
    dsimp only
    cases hf1 : (List.range p.K).find? (fun a =>
        msisCollisionLeBool p A (betaUniq p) (fun i => d0 a * wb0 a i - d0 a * wb0 a i)) with
    | some _ => rfl
    | none =>
      dsimp only
      have hWstarEq : ∀ a, a < p.K →
          extractCenteredLift p.q (d0 a) (wb0 a) = extractWitnessMatrix p fam0 a := by
        intro a ha
        rw [(hSpec0 a ha).1, (hSpec0 a ha).2]; rfl
      cases hf2 : (List.range p.tau).find? (fun j' =>
          msisCollisionLeBool p A (betaConsUncond p)
            (fun i => P_round3 J0 (matOfCols M0) j' i -
              sumR p.K (fun a => extractCenteredLift p.q (d0 a) (wb0 a) i * M0 j' a))) with
      | some _ => rfl
      | none =>
        dsimp only
        have hvTrue : validExtractedWitnessBool p spec A C
            (fun a => extractCenteredLift p.q (d0 a) (wb0 a)) = true := by
          rw [validExtractedWitnessBool_eq_true_iff]
          intro a ha
          rw [hWstarEq a ha]
          exact ⟨(hValid a ha).1, (hValid a ha).2.2.2⟩
        simp only [hvTrue, ↓reduceIte]

/-! ### Canonical `INT8` Alphabet (`symmBoxList 127`) & Concrete Certified Strict Profile Instantiations -/

/-- Canonical symmetric `INT8` challenge alphabet `[-127, 127]` (`|S| = 255`). -/
def int8ChallengeAlphabet : List Int := symmBoxList 127

set_option maxRecDepth 8192 in
theorem int8ChallengeAlphabet_nodup : int8ChallengeAlphabet.Nodup := by
  decide +kernel

theorem int8ChallengeAlphabet_length : int8ChallengeAlphabet.length = 255 :=
  symmBoxList_length 127

/-- Any `CertifiedStrictProfile` with `bAlpha = 127` and `deltaMax = 254` automatically admits
`int8ChallengeAlphabet` (`[-127, 127]`, `|S| = 255`). -/
theorem validChallengeAlphabet_int8_of_strict (p : GramParams)
    (hStrict : CertifiedStrictProfile p)
    (hBa127 : p.bAlpha = 127) (hDm254 : p.deltaMax = 254) :
    ValidChallengeAlphabet p int8ChallengeAlphabet := by
  refine ⟨int8ChallengeAlphabet_nodup, ?_, ?_, ?_, ?_⟩
  · rw [int8ChallengeAlphabet_length]; decide
  · intro x hx
    unfold int8ChallengeAlphabet at hx
    have hb := (mem_symmBoxList_iff 127 x).mp hx
    rw [hBa127]; exact ⟨hb.1, hb.2⟩
  · rw [hBa127, hDm254]; decide
  · intro d hd1 hdMax
    have hall := hStrict.2.2.2.2.2.2.2.2.2.2.1
    have hmem : d - 1 ∈ List.range p.deltaMax.toNat := by
      rw [List.mem_range]; omega
    have hbeq := List.all_eq_true.mp hall (d - 1) hmem
    have h1 : d - 1 + 1 = d := by omega
    rw [h1] at hbeq
    exact beq_iff_eq.mp hbeq

/-- **Concrete Kernel-Checked Instantiation 1 (`profileB4_strict_M20_K256_two_stage_soundness`)**:
End-to-end two-stage `Bin_1` interactive knowledge soundness concretely instantiated on
`profileB4_strict_M20_K256` (`q = 2147483137 * 2147478017, κ = 7, n_SIS = 1,792, M = 2^{20}, K = 256,
τ = 18, R = 256`) and `int8ChallengeAlphabet` (`|S| = 255`), discharging **every** profile and
alphabet hypothesis via `profileB4_strict_certified` (`decide +kernel`) — proving joint inhabitability
with zero `θ` / `hThetaProj` premises and zero bare existentials. -/
theorem profileB4_strict_M20_K256_two_stage_soundness
    (spec : PositiveConeSpec profileB4_strict_M20_K256.M)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (hJointHeavy :
      let p := profileB4_strict_M20_K256
      Frac.ofDiv p.K (2 ^ p.nProj) + romPerQueryGramError p.K int8ChallengeAlphabet.length p.tau <
      Frac.ofDiv (countTwoStageBin1Accept p spec int8ChallengeAlphabet A C P_round2 P_round3)
        ((4 ^ (p.nProj * p.M)) * (int8ChallengeAlphabet.length ^ (p.K * p.tau)))) :
    TwoStageBin1BlackBoxOutcome profileB4_strict_M20_K256 spec int8ChallengeAlphabet A C P_round2 P_round3 := by
  have hS := profileB4_strict_certified.2.2.2
  have hA := validChallengeAlphabet_int8_of_strict profileB4_strict_M20_K256 hS rfl rfl
  exact two_stage_bin1_strict_knowledge_soundness profileB4_strict_M20_K256 spec
    int8ChallengeAlphabet A C P_round2 P_round3 hS hA hJointHeavy

/-- **Concrete Kernel-Checked Instantiation 2 (`profileB3_strict_M20_K256_two_stage_soundness`)**:
End-to-end two-stage `Bin_1` interactive knowledge soundness concretely instantiated on
`profileB3_strict_M20_K256` (`q = 2^64 - 59, κ = 7, n_SIS = 1,792, M = 2^{20}, K = 256, τ = 18, R = 256`). -/
theorem profileB3_strict_M20_K256_two_stage_soundness
    (spec : PositiveConeSpec profileB3_strict_M20_K256.M)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (hJointHeavy :
      let p := profileB3_strict_M20_K256
      Frac.ofDiv p.K (2 ^ p.nProj) + romPerQueryGramError p.K int8ChallengeAlphabet.length p.tau <
      Frac.ofDiv (countTwoStageBin1Accept p spec int8ChallengeAlphabet A C P_round2 P_round3)
        ((4 ^ (p.nProj * p.M)) * (int8ChallengeAlphabet.length ^ (p.K * p.tau)))) :
    TwoStageBin1BlackBoxOutcome profileB3_strict_M20_K256 spec int8ChallengeAlphabet A C P_round2 P_round3 := by
  have hS := profileB3_strict_certified.2
  have hA := validChallengeAlphabet_int8_of_strict profileB3_strict_M20_K256 hS rfl rfl
  exact two_stage_bin1_strict_knowledge_soundness profileB3_strict_M20_K256 spec
    int8ChallengeAlphabet A C P_round2 P_round3 hS hA hJointHeavy

/-- **Concrete Kernel-Checked Instantiation 3 (`profileB4_strict_kap8_K1024_two_stage_soundness`)**:
End-to-end two-stage `Bin_1` interactive knowledge soundness concretely instantiated on the high-arity
`κ = 8` (`n_SIS = 2,048`) compression profile `profileB4_strict_kap8_K1024` (`K = 1,024, τ = 19`)
and `profileB4_strict_kap8_sha64k_K1024` (`M = 1,769,472, K = 1,024, τ = 19`). -/
theorem profileB4_strict_kap8_K1024_two_stage_soundness
    (spec : PositiveConeSpec profileB4_strict_kap8_K1024.M)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (hJointHeavy :
      let p := profileB4_strict_kap8_K1024
      Frac.ofDiv p.K (2 ^ p.nProj) + romPerQueryGramError p.K int8ChallengeAlphabet.length p.tau <
      Frac.ofDiv (countTwoStageBin1Accept p spec int8ChallengeAlphabet A C P_round2 P_round3)
        ((4 ^ (p.nProj * p.M)) * (int8ChallengeAlphabet.length ^ (p.K * p.tau)))) :
    TwoStageBin1BlackBoxOutcome profileB4_strict_kap8_K1024 spec int8ChallengeAlphabet A C P_round2 P_round3 := by
  have hS := profileB4_strict_kap8_certified.2.1
  have hA := validChallengeAlphabet_int8_of_strict profileB4_strict_kap8_K1024 hS rfl rfl
  exact two_stage_bin1_strict_knowledge_soundness profileB4_strict_kap8_K1024 spec
    int8ChallengeAlphabet A C P_round2 P_round3 hS hA hJointHeavy

theorem profileB4_strict_kap8_sha64k_K1024_two_stage_soundness
    (spec : PositiveConeSpec profileB4_strict_kap8_sha64k_K1024.M)
    (A : Mat) (C : Nat → Vec)
    (P_round2 : Mat → (Nat → Vec) × Mat)
    (P_round3 : Mat → Mat → (Nat → Vec))
    (hJointHeavy :
      let p := profileB4_strict_kap8_sha64k_K1024
      Frac.ofDiv p.K (2 ^ p.nProj) + romPerQueryGramError p.K int8ChallengeAlphabet.length p.tau <
      Frac.ofDiv (countTwoStageBin1Accept p spec int8ChallengeAlphabet A C P_round2 P_round3)
        ((4 ^ (p.nProj * p.M)) * (int8ChallengeAlphabet.length ^ (p.K * p.tau)))) :
    TwoStageBin1BlackBoxOutcome profileB4_strict_kap8_sha64k_K1024 spec int8ChallengeAlphabet A C P_round2 P_round3 := by
  have hS := profileB4_strict_kap8_certified.2.2
  have hA := validChallengeAlphabet_int8_of_strict profileB4_strict_kap8_sha64k_K1024 hS rfl rfl
  exact two_stage_bin1_strict_knowledge_soundness profileB4_strict_kap8_sha64k_K1024 spec
    int8ChallengeAlphabet A C P_round2 P_round3 hS hA hJointHeavy

/-! ### Black-Box Affine Family Producer & Outcome Elimination Bridges -/

/-- Black-box producer for `AffineRowRewindFamily` (`V_a = L w_a + c`, uniform constant offset),
    constructed directly from `buildPerColPublicIoRewindFamily` without assuming any external
    rewind family. -/
noncomputable def buildAffineRewindFamily
    (p : GramParams) (N : Nat) (L : Mat) (c : Vec) (S : List Int)
    (A J : Mat) (C Y : Nat → Vec) (Gaff : Mat)
    (P_adv : Mat → (Nat → Vec))
    (hAlph : ValidChallengeAlphabet p S)
    (M0 : Nat → Vec) (hM0 : InAlphabetMat S p.K p.tau M0)
    (hNonIso : nonIsolatedAcceptBool S p.K p.tau
      (fun M => checkPerColPublicIoGramBool p N 0 L (fun _ => c) (fun _ _ => 0) (fun _ _ => 0)
        A J C Y Gaff (matOfCols M) (P_adv (matOfCols M))) M0 = true) :
    AffineRowRewindFamily p N L c A J C Y Gaff (matOfCols M0) (P_adv (matOfCols M0)) :=
  AffineRowRewindFamily.ofPerColConst p N L c A J C Y Gaff (matOfCols M0) (P_adv (matOfCols M0))
    (buildPerColPublicIoRewindFamily p N 0 L (fun _ => c) (fun _ _ => 0) (fun _ _ => 0)
      S A J C Y Gaff P_adv hAlph M0 hM0 hNonIso).1

/-- Explicit elimination theorem for `Stage2PerColBlackBoxOutcome`, projecting every constructor
    payload into an explicit black-box-verified witness or short Module-SIS collision vector. -/
theorem Stage2PerColBlackBoxOutcome.elim_sound
    {p : GramParams} {N nPub : Nat} {L : Mat} {c_col : Nat → Vec}
    {L_pub : Mat} {pubTarget : Nat → Vec} {S : List Int}
    {A J : Mat} {C Y : Nat → Vec} {Gaff : Mat} {P_adv : Mat → (Nat → Vec)}
    (out : Stage2PerColBlackBoxOutcome p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv) :
    (∃ (M1 M2 : Nat → Vec)
       (fam1 : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff (matOfCols M1) (P_adv (matOfCols M1)))
       (fam2 : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff (matOfCols M2) (P_adv (matOfCols M2)))
       (a : Nat),
       a < p.K ∧
       IsBlackBoxPerColRewindFamily p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv M1 fam1 ∧
       IsBlackBoxPerColRewindFamily p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv M2 fam2 ∧
       MSISCollisionLe p A (betaUniq p) (uniqCollisionOfPerColFamilies p fam1 fam2 a)) ∨
    (∃ (M0 : Nat → Vec)
       (fam0 : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff (matOfCols M0) (P_adv (matOfCols M0)))
       (j : Nat),
       j < p.tau ∧
       IsBlackBoxPerColRewindFamily p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv M0 fam0 ∧
       MSISCollisionLt p A (betaCons p) (consCollisionOfPerColFamily p fam0 j)) ∨
    (∃ (M0 : Nat → Vec)
       (fam0 : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff (matOfCols M0) (P_adv (matOfCols M0))),
       IsBlackBoxPerColRewindFamily p N nPub L c_col L_pub pubTarget S A J C Y Gaff P_adv M0 fam0 ∧
       ∀ a, a < p.K →
         (∀ k, k < nSis p →
           ip p.M (A k) (extractPerColWitnessMatrix p fam0 a) % (p.q : Int) = C a k % (p.q : Int)) ∧
         sq p.M (extractPerColWitnessMatrix p fam0 a) < p.theta * p.theta ∧
         (∀ r, r < N → (perColAffineWire p.M L c_col a (extractPerColWitnessMatrix p fam0 a) r = 0 ∨
                        perColAffineWire p.M L c_col a (extractPerColWitnessMatrix p fam0 a) r = 1)) ∧
         (∀ p_idx, p_idx < nPub →
           ip p.M (L_pub p_idx) (extractPerColWitnessMatrix p fam0 a) = pubTarget a p_idx)) := by
  cases out with
  | msisUniq M1 M2 fam1 fam2 a hBB1 hBB2 ha hCol =>
    exact Or.inl ⟨M1, M2, fam1, fam2, a, ha, hBB1, hBB2, hCol⟩
  | msisCons M0 fam0 j hBB0 hj hCol =>
    exact Or.inr (Or.inl ⟨M0, fam0, j, hj, hBB0, hCol⟩)
  | witness M0 fam0 hBB0 hValid =>
    exact Or.inr (Or.inr ⟨M0, fam0, hBB0, hValid⟩)

/-- Explicit elimination theorem for `TwoStageBinaryBlackBoxOutcome`, projecting every constructor
    payload into an explicit black-box-verified witness or short Module-SIS collision vector. -/
theorem TwoStageBinaryBlackBoxOutcome.elim_sound
    {p : GramParams} {spec : PositiveConeSpec p.M} {S : List Int}
    {A : Mat} {C : Nat → Vec}
    {P_round2 : Mat → (Nat → Vec) × Mat}
    {P_round3 : Mat → Mat → (Nat → Vec)}
    (out : TwoStageBinaryBlackBoxOutcome p spec S A C P_round2 P_round3) :
    (∃ (J1 J2 M1 M2 : Nat → Vec)
       (fam1 : RowRewindFamily p spec A J1 C (P_round2 J1).1 (P_round2 J1).2
         (matOfCols M1) (P_round3 J1 (matOfCols M1)))
       (fam2 : RowRewindFamily p spec A J2 C (P_round2 J2).1 (P_round2 J2).2
         (matOfCols M2) (P_round3 J2 (matOfCols M2)))
       (a : Nat),
       a < p.K ∧
       InAlphabetMat bitAlphabet p.M p.nProj J1 ∧
       InAlphabetMat bitAlphabet p.M p.nProj J2 ∧
       IsBlackBoxRewindFamily p spec S A J1 C (P_round2 J1).1 (P_round2 J1).2 (P_round3 J1) M1 fam1 ∧
       IsBlackBoxRewindFamily p spec S A J2 C (P_round2 J2).1 (P_round2 J2).2 (P_round3 J2) M2 fam2 ∧
       MSISCollisionLe p A (betaUniq p) (uniqCollisionOfFamilies p fam1 fam2 a)) ∨
    (∃ (J0 M0 : Nat → Vec)
       (fam0 : RowRewindFamily p spec A J0 C (P_round2 J0).1 (P_round2 J0).2
         (matOfCols M0) (P_round3 J0 (matOfCols M0)))
       (j : Nat),
       j < p.tau ∧
       InAlphabetMat bitAlphabet p.M p.nProj J0 ∧
       IsBlackBoxRewindFamily p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) M0 fam0 ∧
       MSISCollisionLt p A (betaCons p) (consCollisionOfFamily p fam0 j)) ∨
    (∃ (J0 M0 : Nat → Vec)
       (fam0 : RowRewindFamily p spec A J0 C (P_round2 J0).1 (P_round2 J0).2
         (matOfCols M0) (P_round3 J0 (matOfCols M0))),
       InAlphabetMat bitAlphabet p.M p.nProj J0 ∧
       IsBlackBoxRewindFamily p spec S A J0 C (P_round2 J0).1 (P_round2 J0).2 (P_round3 J0) M0 fam0 ∧
       ∀ a, a < p.K →
         (∀ k, k < nSis p →
           ip p.M (A k) (extractWitnessMatrix p fam0 a) % (p.q : Int) = C a k % (p.q : Int)) ∧
         sq p.M (extractWitnessMatrix p fam0 a) < p.theta * p.theta ∧
         energy p.M spec (extractWitnessMatrix p fam0 a) = 0) := by
  cases out with
  | msisUniq J1 J2 M1 M2 fam1 fam2 a hJ1 hJ2 hBB1 hBB2 ha hCol =>
    exact Or.inl ⟨J1, J2, M1, M2, fam1, fam2, a, ha, hJ1, hJ2, hBB1, hBB2, hCol⟩
  | msisCons J0 M0 fam0 j hJ0 hBB0 hj hCol =>
    exact Or.inr (Or.inl ⟨J0, M0, fam0, j, hj, hJ0, hBB0, hCol⟩)
  | witness J0 M0 fam0 hJ0 hBB0 hValid =>
    exact Or.inr (Or.inr ⟨J0, M0, fam0, hJ0, hBB0, hValid⟩)

end PositiveConeGram.GameExtractor
