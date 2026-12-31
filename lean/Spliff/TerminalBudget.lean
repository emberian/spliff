import Spliff.TerminalBridge
import Spliff.ConfidenceTheorems

/-!
# Binding for decoded Whiteout pairs

The norm on the competing opening is a separate hypothesis. The two
verifier gates bound only the responses. The coefficient bound alone
suffices for a conservative collision radius. A tighter radius can use
an integer convolution inequality for each challenge, stated explicitly
here without identifying it with the verifier's fixed-point DFT test.
-/
namespace Spliff.TerminalBridge

open Spliff.PaperProofs Spliff.SingleRingZeroBridge Spliff.UnifiedProtocol
open Spliff.FastHidingPcs Spliff.ConfidenceTheorems Lean.Grind
open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction

attribute [local instance] Semiring.natCast Ring.intCast
set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

local macro:max "uprot% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.UnifiedProtocol
    (`Spliff.UnifiedProtocol ++ n.getId)))

local macro:max "fast% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.FastHidingPcs
    (`Spliff.FastHidingPcs ++ n.getId)))

/-- Operator inequality in the same coefficient norm as the verifier. -/
def OperatorBound (c : PM.Poly) (cap : Nat) : Prop :=
  ∀ x : PM.Poly, ringSq64 (mulPoly64Int c x) ≤ cap * cap * ringSq64 x

namespace OperatorBound

private theorem natSum_succ (n : Nat) (f : Nat → Nat) :
    fast% natSum (n + 1) f = fast% natSum n f + f n := rfl

private theorem factor (n b x : Nat) : n * (b * b * (n * x)) = n * b * (n * b) * x := by
  ac_rfl

private theorem natSum_fin (n : Nat) (f : Nat → Nat) :
    fast% natSum n f = ((List.finRange n).map fun i => f i.val).sum := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [natSum_succ, ih, List.finRange_succ_last, List.map_append, List.sum_append,
      List.map_map, List.map_singleton, List.sum_singleton]; rfl

/-- Each output uses all 64 inputs once, up to signs. -/
theorem of_coeff {c : PM.Poly} {b : Nat} (hc : ∀ i, (c i).natAbs ≤ b) :
    OperatorBound c (64 * b) := by
  intro x
  have coord (k : Fin 64) :
      (mulPoly64Int c x k).natAbs * (mulPoly64Int c x k).natAbs ≤
        b * b * (64 * ringSq64 x) := by
    let idx (i : Nat) : Fin 64 :=
      ⟨(if i ≤ k.val then k.val - i else k.val + 64 - i) % 64, Nat.mod_lt _ (by decide)⟩
    let a (i : Nat) := (x (idx i)).natAbs
    have hs : (mulPoly64Int c x k).natAbs ≤ b * fast% natSum 64 a := by
      unfold mulPoly64Int
      have aux : ∀ n, (sumR n fun i =>
          let t := c ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * x (idx i)
          if i ≤ k.val then t else -t).natAbs ≤ b * fast% natSum n a := by
        intro n
        induction n with
        | zero => change 0 ≤ b * 0; exact Nat.zero_le _
        | succ n ih =>
          rw [sumR, natSum_succ, Nat.mul_add]
          refine Nat.le_trans (Int.natAbs_add_le ..) (Nat.add_le_add ih ?_)
          dsimp only [a]
          split <;> simp only [Int.natAbs_neg, Int.natAbs_mul] <;>
            exact Nat.mul_le_mul_right _ (hc _)
      exact aux 64
    have hperm : fast% natSum 64 (fun i => a i * a i) = ringSq64 x := by
      rw [natSum_fin]
      let j (i : Fin 64) := idx i.val
      have invol (i : Fin 64) : j (j i) = i := by
        apply Fin.ext
        dsimp only [j, idx]
        split <;> split <;> omega
      exact fast% list_sum_perm_invol (List.finRange 64)
        (fun i => (x i).natAbs * (x i).natAbs) j
        (List.nodup_finRange 64) List.mem_finRange invol
    have sq := fast% natSum_cauchy_schwarz 64 a
    rw [hperm] at sq
    refine Nat.le_trans (Nat.mul_le_mul hs hs) ?_
    rw [Nat.mul_mul_mul_comm]
    exact Nat.mul_le_mul_left _ sq
  have sum := uprot% list_map_sum_const_le (List.finRange 64)
    (fun k => (mulPoly64Int c x k).natAbs * (mulPoly64Int c x k).natAbs)
    _ (fun k _ => coord k)
  rw [List.length_finRange] at sum
  exact Nat.le_trans sum (Nat.le_of_eq (factor 64 b (ringSq64 x)))

theorem vector {c : PM.Poly} {cap n : Nat} (h : OperatorBound c cap)
    (v : Fin n → PM.Poly) :
    vecSq64 (fun i => mulPoly64Int c (v i)) ≤ cap * cap * vecSq64 v := by
  unfold vecSq64
  generalize List.finRange n = indices
  induction indices with
  | nil => simp
  | cons i indices ih =>
    simp only [List.map_cons, List.sum_cons, Nat.mul_add]
    exact Nat.add_le_add (h (v i)) ih

theorem sub {a b : PM.Poly} {cap : Nat} (ha : OperatorBound a cap)
    (hb : OperatorBound b cap) : OperatorBound (fun i => a i - b i) (2 * cap) := by
  intro x
  have sub (k : Fin 64) :
      mulPoly64Int (fun i => a i - b i) x k = mulPoly64Int a x k - mulPoly64Int b x k := by
    unfold mulPoly64Int
    rw [← sumR_sub_ext]
    apply sumR_congr_ext
    intro i _
    dsimp only
    split <;> grind only
  have le : ringSq64 (mulPoly64Int (fun i => a i - b i) x) ≤
      2 * (ringSq64 (mulPoly64Int a x) + ringSq64 (mulPoly64Int b x)) := by
    unfold ringSq64
    apply uprot% list_map_sum_le_two_add
    intro k _
    rw [sub]
    exact uprot% natAbs_sub_sq_le_two _ _
  refine Nat.le_trans le (Nat.le_trans (Nat.mul_le_mul_left 2 (Nat.add_le_add (ha x) (hb x))) ?_)
  rw [← Nat.two_mul, Nat.mul_left_comm 2 (cap * cap)]
  exact Nat.le_of_eq (factor 2 cap (ringSq64 x))

end OperatorBound

/-- Squared radius for a response budget, a difference operator cap,
and an independently bounded competing opening. -/
def collisionBudget (response cap alt : Nat) :=
  2 * (4 * response + cap * cap * alt)

namespace Pair

variable {rank width riceK : Nat} {A : Fin rank → Fin width → R60}
  {T : Fin rank → R60} (p : Pair A T riceK)

/-- Subtract the scaled alternative from one response difference, in ℤ. -/
def gap (a b x : PM.Poly) : PM.Poly :=
  fun k => (a k - b k) - mulPoly64Int p.delta x k

def gapData (x : Fin width → PM.Poly) (j : Fin width) :=
  p.gap (p.left.z j) (p.right.z j) (x j)

def gapError (e : Fin rank → PM.Poly) (r : Fin rank) :=
  p.gap (p.left.residual r) (p.right.residual r) (e r)

private theorem gap_image (a b x : PM.Poly) :
    intToRq P60 64 (p.gap a b x) = fun k =>
      (intToRq P60 64 a k - intToRq P60 64 b k) -
      mulRq P60 64 (intToRq P60 64 p.delta) (intToRq P60 64 x) k := by
  unfold gap
  rw [fast% intToRq_sub, fast% intToRq_sub, uprot% intToRq_mulPoly64Int]

private theorem gap_ne (a b x : PM.Poly)
    (hne : intToRq P60 64 x ≠ mulRq P60 64 p.inverse
      (fun k => intToRq P60 64 a k - intToRq P60 64 b k)) :
    ∃ k, p.gap a b x k ≠ 0 := by
  apply Classical.byContradiction
  intro h
  have hz : intToRq P60 64 (p.gap a b x) = zeroRq P60 64 := by
    have eq : p.gap a b x = fun _ => 0 :=
      funext fun k => Classical.byContradiction fun ne => h ⟨k, ne⟩
    rw [eq]
    funext k
    change Fin.ofNat P60 ((0 % (P60 : Int) + (P60 : Int)).toNat) = 0
    decide
  have hd := congrArg (mulRq P60 64 p.inverse) hz
  rw [p.gap_image, uprot% mulRq_sub_right, ← uprot% mulRq_assoc, p.unit.2.2,
    uprot% mulRq_one_left, uprot% mulRq_zero_right] at hd
  apply hne
  funext k
  have := congrFun hd k
  unfold zeroRq at this
  grind only

private theorem gap_kernel (x : Fin width → PM.Poly) (e : Fin rank → PM.Poly)
    (opened : ∀ r, (fun k => dotR60 (A r) (fun i => intToRq P60 64 (x i)) k +
      intToRq P60 64 (e r) k) = T r) (r : Fin rank) :
    (fun k => dotR60 (A r) (fun i => intToRq P60 64 (p.gapData x i)) k +
      intToRq P60 64 (p.gapError e r) k) = zeroRq P60 64 := by
  have hd := p.difference r
  have hx := congrArg (mulRq P60 64 (intToRq P60 64 p.delta)) (opened r)
  rw [uprot% mulRq_add_right] at hx
  have hg : (fun i => intToRq P60 64 (p.gapData x i)) = fun i k =>
      p.dz i k - mulRq P60 64 (intToRq P60 64 p.delta) (intToRq P60 64 (x i)) k :=
    funext fun i => p.gap_image _ _ _
  have he : intToRq P60 64 (p.gapError e r) = fun k =>
      p.de r k - mulRq P60 64 (intToRq P60 64 p.delta) (intToRq P60 64 (e r)) k :=
    p.gap_image _ _ _
  rw [hg, he, uprot% dotR60_sub, uprot% dotR60_scale]
  funext k
  have hd' := congrFun hd k
  have hx' := congrFun hx k
  unfold zeroRq
  grind only

private theorem gap_bound {cap alt : Nat} (h : OperatorBound p.delta cap)
    (x : Fin width → PM.Poly) (e : Fin rank → PM.Poly) (norm : l2Sq x e ≤ alt) :
    l2Sq (p.gapData x) (p.gapError e) ≤
      collisionBudget (LogUp.responseBound width rank riceK) cap alt := by
  have nx := uprot% vecSq64_sub_le p.left.z p.right.z
  have ne := uprot% vecSq64_sub_le p.left.residual p.right.residual
  have gx : vecSq64 (p.gapData x) ≤
      2 * (vecSq64 (fun i k => p.left.z i k - p.right.z i k) +
        vecSq64 (fun i => mulPoly64Int p.delta (x i))) :=
    uprot% vecSq64_sub_le _ _
  have ge : vecSq64 (p.gapError e) ≤
      2 * (vecSq64 (fun r k => p.left.residual r k - p.right.residual r k) +
        vecSq64 (fun r => mulPoly64Int p.delta (e r))) :=
    uprot% vecSq64_sub_le _ _
  have left := p.norm₁
  have right := p.norm₂
  have combined := Nat.add_le_add (h.vector x) (h.vector e)
  rw [← Nat.mul_add] at combined
  have scaled := Nat.le_trans combined (Nat.mul_le_mul_left (cap * cap) norm)
  unfold collisionBudget l2Sq at *
  omega

/-- The opening and collision clauses use the same decoded pair.
The target is the expanded rounded commitment passed to the verifier. -/
def Binding (alt budget : Nat) : Prop :=
  (∀ r, (fun k => dotR60 (A r) p.witness k + p.error r k) = T r) ∧
  ∀ (x : Fin width → PM.Poly) (e : Fin rank → PM.Poly),
    l2Sq x e ≤ alt →
    (∀ r, (fun k => dotR60 (A r) (fun i => intToRq P60 64 (x i)) k +
      intToRq P60 64 (e r) k) = T r) →
    ((∃ i, intToRq P60 64 (x i) ≠ p.witness i) ∨
      (∃ r, intToRq P60 64 (e r) ≠ p.error r)) →
    ∃ col : LeafWhiteoutMsisCollision rank width A budget,
      col.v1 = p.gapData x ∧ col.v2 = p.gapError e

theorem binding_of_delta (alt : Nat) {cap : Nat} (h : OperatorBound p.delta cap) :
    p.Binding alt (collisionBudget (LogUp.responseBound width rank riceK) cap alt) := by
  refine ⟨p.opens, fun x e norm opened ne => ?_⟩
  refine ⟨⟨p.gapData x, p.gapError e, ?_, p.gap_bound h x e norm, p.gap_kernel x e opened⟩,
    rfl, rfl⟩
  rcases ne with ⟨i, hi⟩ | ⟨r, hr⟩
  · exact .inl ⟨i, p.gap_ne _ _ _ hi⟩
  · exact .inr ⟨r, p.gap_ne _ _ _ hr⟩

/-- Full mod-four lift range, without a further test on the selected pair. -/
theorem binding (alt : Nat) :
    p.Binding alt (collisionBudget (LogUp.responseBound width rank riceK) (64 * 62) alt) :=
  p.binding_of_delta alt (OperatorBound.of_coeff p.unit.1)

theorem binding_of_operator (alt : Nat) {cap : Nat}
    (left : OperatorBound p.left.c cap) (right : OperatorBound p.right.c cap) :
    p.Binding alt (collisionBudget (LogUp.responseBound width rank riceK) (2 * cap) alt) :=
  p.binding_of_delta alt (left.sub right)

end Pair

/-- Even the coefficient-only bound stays within the centered interval
when the alternative meets the response budget at the linked dimensions. -/
theorem centered_budget {width rank riceK : Nat}
    (dim : width + rank ≤ V03.terminalWidth + 26) (k : riceK ≤ 30) :
    let B := LogUp.responseBound width rank riceK
    collisionBudget B (64 * 62) B < (P60 / 2) * (P60 / 2) := by
  intro B
  have bound : B ≤ LogUp.responseBound V03.terminalWidth 26 30 :=
    Nat.mul_le_mul (Nat.mul_le_mul_right 64 (Nat.mul_le_mul_left 2 dim))
      (Nat.pow_le_pow_right (by decide) (Nat.mul_le_mul_left 2 k))
  have fits : let M := LogUp.responseBound V03.terminalWidth 26 30
              collisionBudget M (64 * 62) M < (P60 / 2) * (P60 / 2) := by decide
  dsimp only [collisionBudget] at fits ⊢
  omega

theorem linked_binding (i : Splf60V03LinkedInstance) (v : Splf60V03LinkedVerified i) :
    let B := i.termNormBoundSq
    (ofLinked i v).Binding B (collisionBudget B (64 * 62) B) ∧
    collisionBudget B (64 * 62) B < (P60 / 2) * (P60 / 2) :=
  ⟨(ofLinked i v).binding _, centered_budget v.dimBound v.riceKBound⟩

/-- At each receipt's rank and Rice parameter, give both guarantees for
alternatives bounded by the response gate. The second fits the existing
profile allowance with that receipt's operator cap. It needs a proof of
the convolution inequality on each of the two actual challenges. -/
theorem receipt_binding (r : V03.Receipt) {width : Nat}
    {A : Fin (receiptSpec r).rank → Fin width → R60}
    {T : Fin (receiptSpec r).rank → R60}
    (p : Pair A T (receiptSpec r).riceK) (size : width ≤ V03.terminalWidth) :
    let s := receiptSpec r
    let B := LogUp.responseBound width s.rank s.riceK
    let tight := collisionBudget B (2 * s.cOp) B
    let allowance := (8 * s.cOp) * (8 * s.cOp) * B
    p.Binding B (collisionBudget B (64 * 62) B) ∧
    collisionBudget B (64 * 62) B < (P60 / 2) * (P60 / 2) ∧
    (OperatorBound p.left.c s.cOp → OperatorBound p.right.c s.cOp → p.Binding B tight) ∧
    tight ≤ allowance ∧ allowance < (P60 / 2) * (P60 / 2) := by
  intro s B tight allowance
  have ok : ProfileBudgetOk s := (receipt_budget r).2.1
  obtain ⟨_, pos, _, _, rank, _, _, fit, _⟩ := ok
  have hk : s.riceK ≤ 30 := by
    unfold s
    cases r with
    | coSpliff => decide
    | direct o linked | foldedPm60 o linked => cases linked <;> cases o <;> decide
    | foldedB4 o => cases o <;> decide
  refine ⟨p.binding B, centered_budget (Nat.add_le_add size rank) hk,
    fun hl hr => p.binding_of_operator B hl hr, ?_, ?_⟩
  · have h := Nat.mul_le_mul pos pos
    have factor : ∀ a b : Nat, collisionBudget b (2 * a) b = (8 + 8 * (a * a)) * b ∧
        (8 * a) * (8 * a) = 64 * (a * a) := by
      intro a b
      unfold collisionBudget
      grind only
    unfold tight allowance
    rw [(factor s.cOp B).1, (factor s.cOp B).2]
    exact Nat.mul_le_mul_right B (by omega)
  · have dim : width ≤ s.maxDataRings + 128 := by
      have data : s.maxDataRings = V03.dataRings := (receipt_budget r).2.2.2.2.2.1
      rw [data]
      exact size
    have bound : B ≤ 2 * ((s.maxDataRings + 128 + s.rank) * 64) * 2 ^ (2 * s.riceK) := by
      unfold B LogUp.responseBound
      rw [← Nat.mul_assoc 2 (s.maxDataRings + 128 + s.rank) 64]
      exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _
        (Nat.add_le_add_right dim _)))
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ bound) fit

end Spliff.TerminalBridge
