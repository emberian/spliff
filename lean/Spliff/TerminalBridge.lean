import Spliff.PcsSoundness

/-!
# Terminal summaries and the two-response opening

Work in coefficient order after decoding the Rice values and hint deltas.
The common high bin is a fork hypothesis. The norm gate includes only the
signed response and the reconstructed residual. The public root is the one
passed to the verifier, with any low part accounted for after subtraction.
-/

namespace Spliff.TerminalBridge

open Spliff.PaperProofs Spliff.SingleRingZeroBridge Spliff.UnifiedProtocol
open Spliff.FastHidingPcs Lean.Grind

attribute [local instance] Semiring.natCast Ring.intCast
set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

local macro:max "uprot% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.UnifiedProtocol
    (`Spliff.UnifiedProtocol ++ n.getId)))

variable {rank width riceK data : Nat} {A : Fin rank → Fin width → R60} {T : Fin rank → R60}

/-- Coefficient interpretation of the expanded public root. -/
def rounded (t₁ : Fin rank → R60) (r : Fin rank) : R60 :=
  fun k => ((2 ^ 18 : Nat) : F) * t₁ r k

/-- Inputs determining the response and target in `terminal::OpeningSummary`.
The key, expanded public root and Rice parameter index both responses. -/
structure OpeningSummary (A : Fin rank → Fin width → R60) (T : Fin rank → R60) (riceK : Nat) where
  c : PM.Poly
  z : Fin width → PM.Poly
  hint : Fin rank → PM.Poly

namespace OpeningSummary

variable (s : OpeningSummary A T riceK)

def base (r : Fin rank) : R60 := fun k =>
  dotR60 (A r) (fun j => intToRq P60 64 (s.z j)) k -
    mulRq P60 64 (intToRq P60 64 s.c) (T r) k

def high (r : Fin rank) (k : Fin 64) : Nat :=
  useHintHigh (riceK + 2) (s.base r k) (s.hint r k)

def common (r : Fin rank) : R60 := fun k => ((s.high r k * 2 ^ (riceK + 2) : Nat) : F)

def residual (r : Fin rank) : PM.Poly := fun k =>
  useHintResidual (riceK + 2) (s.base r k) (s.hint r k)

def target (r : Fin rank) : R60 := fun k =>
  s.common r k + mulRq P60 64 (intToRq P60 64 s.c) (T r) k

/-- Derive the target from the reconstructed signed residual. -/
theorem image (r : Fin rank) :
    (fun k => dotR60 (A r) (fun j => intToRq P60 64 (s.z j)) k +
      intToRq P60 64 (s.residual r) k) = s.target r := by
  funext k
  have h : s.base r k + intToRq P60 64 (s.residual r) k = s.common r k :=
    (useHintResidual_spec (riceK + 2) (s.base r k) (s.hint r k)).2
  unfold base at h
  unfold target
  grind only

end OpeningSummary

/-- The subset of the terminal checks used below. Equality of the recovered
high bins and distinct mod-four labels are supplied by the fork. -/
structure Pair (A : Fin rank → Fin width → R60) (T : Fin rank → R60) (riceK : Nat) where
  left : OpeningSummary A T riceK
  right : OpeningSummary A T riceK
  bound₁ : ∀ k, (left.c k).natAbs ≤ 31
  bound₂ : ∀ k, (right.c k).natAbs ≤ 31
  distinct : ∃ k, left.c k % 4 ≠ right.c k % 4
  sameHigh : ∀ r k, left.high r k = right.high r k
  norm₁ : l2Sq left.z left.residual ≤ LogUp.responseBound width rank riceK
  norm₂ : l2Sq right.z right.residual ≤ LogUp.responseBound width rank riceK

namespace Pair

variable (p : Pair A T riceK)

def delta : PM.Poly := fun k => p.left.c k - p.right.c k

def inverse : R60 := invRq P60 3 ZETA16 (intToRq P60 64 p.delta)

theorem unit :
    (∀ i, (p.delta i).natAbs ≤ 62) ∧
    mulRq P60 64 (intToRq P60 64 p.delta) p.inverse = oneRq P60 64 ∧
    mulRq P60 64 p.inverse (intToRq P60 64 p.delta) = oneRq P60 64 :=
  mod4_lift_unit_diff _ _ p.bound₁ p.bound₂ p.distinct

theorem sameCommon (r : Fin rank) : p.left.common r = p.right.common r := by
  funext k
  unfold OpeningSummary.common
  rw [p.sameHigh]

/-- The existing leaf binding bound still requires the additional ≤4 test
on this pair. No part of the common image is charged to either norm. -/
def toWhiteout (size : data ≤ width) (small : ∀ k, (p.delta k).natAbs ≤ 4) :
    WhiteoutResponses rank width data A T (LogUp.responseBound width rank riceK) where
  dataLeWidth := size
  c1 := p.left.c
  c2 := p.right.c
  cNeq := by
    obtain ⟨k, h⟩ := p.distinct
    exact ⟨k, fun e => h (congrArg (· % 4) (Int.sub_eq_zero.mp e))⟩
  cDiffBound := small
  z1_1 := p.left.z
  z1_2 := p.right.z
  z2_1 := p.left.residual
  z2_2 := p.right.residual
  norm1 := p.norm₁
  norm2 := p.norm₂
  common := p.left.common
  eq1 := p.left.image
  eq2 := by
    intro r
    rw [p.sameCommon r]
    exact p.right.image r

def dz (j : Fin width) : R60 := fun k =>
  intToRq P60 64 (p.left.z j) k - intToRq P60 64 (p.right.z j) k

def de (r : Fin rank) : R60 := fun k =>
  intToRq P60 64 (p.left.residual r) k - intToRq P60 64 (p.right.residual r) k

/-- Cancellation in the checked equations holds for the entire lift range. -/
theorem difference (r : Fin rank) :
    (fun k => dotR60 (A r) p.dz k + p.de r k) = mulRq P60 64 (intToRq P60 64 p.delta) (T r) := by
  have h₁ := p.left.image r
  have h₂ := p.right.image r
  unfold OpeningSummary.target at h₁ h₂
  rw [p.sameCommon r] at h₁
  unfold dz de delta
  rw [uprot% dotR60_sub]
  funext k
  rw [uprot% mulDiff]
  have := congrFun h₁ k
  have hr := congrFun h₂ k
  grind only

def witness (j : Fin width) : R60 := mulRq P60 64 p.inverse (p.dz j)

def error (r : Fin rank) : R60 := mulRq P60 64 p.inverse (p.de r)

/-- The rounded opening uses the mod-four unit directly, without the
additional small-pair bound used by `toWhiteout`. -/
theorem opens (r : Fin rank) :
    (fun k => dotR60 (A r) p.witness k + p.error r k) = T r := by
  have h := congrArg (mulRq P60 64 p.inverse) (p.difference r)
  rw [uprot% mulRq_add_right, ← uprot% dotR60_scale, ← uprot% mulRq_assoc, p.unit.2.2,
    uprot% mulRq_one_left] at h
  exact h

theorem toWhiteout_agrees (size : data ≤ width) (small : ∀ k, (p.delta k).natAbs ≤ 4) :
    let fork := p.toWhiteout size small
    fork.witness = p.witness ∧ fork.error = p.error ∧ fork.common = p.left.common :=
  ⟨rfl, rfl, rfl⟩

/-- The correction to the difference is δ · T₀. Its inverse-scaled value
is exactly T₀, so the witness is unchanged. -/
def correction (t₀ : Fin rank → PM.Poly) (r : Fin rank) : PM.Poly :=
  mulPoly64Int p.delta (t₀ r)

theorem opens_full (t₀ : Fin rank → PM.Poly) (r : Fin rank) :
    let low := intToRq P60 64 (t₀ r)
    let adjusted := fun k => p.de r k + intToRq P60 64 (p.correction t₀ r) k
    mulRq P60 64 p.inverse adjusted = (fun k => p.error r k + low k) ∧
    (fun k => dotR60 (A r) p.witness k + mulRq P60 64 p.inverse adjusted k) =
      (fun k => T r k + low k) := by
  intro low adjusted
  have h : mulRq P60 64 p.inverse adjusted = (fun k => p.error r k + low k) := by
    unfold adjusted correction error low
    rw [uprot% intToRq_mulPoly64Int, uprot% mulRq_add_right, ← uprot% mulRq_assoc,
      p.unit.2.2, uprot% mulRq_one_left]
  refine ⟨h, ?_⟩
  rw [h]
  funext k
  have := congrFun (p.opens r) k
  grind only

/-- Norms of the *differences* before division by the challenge. Only the
second estimate includes the correction for an uncompressed commitment. -/
theorem difference_norms (t₀ : Fin rank → PM.Poly) (low : ∀ r k, (t₀ r k).natAbs ≤ 2^17) :
    let x := fun j k => p.left.z j k - p.right.z j k
    let e := fun r k => p.left.residual r k - p.right.residual r k
    let B := LogUp.responseBound width rank riceK
    let C := 64 * (62 * 2^17)
    l2Sq x e ≤ 4 * B ∧
    l2Sq x (fun r k => e r k + p.correction t₀ r k) ≤ 8 * B + 2 * rank * (64 * (C * C)) := by
  intro x e B C
  have hc : ∀ r k, (p.correction t₀ r k).natAbs ≤ C :=
    fun r k => uprot% mulPoly64Int_bound p.delta (t₀ r) 62 (2^17) p.unit.1 (low r) k
  have hx : vecSq64 x ≤ 2 * (vecSq64 p.left.z + vecSq64 p.right.z) :=
    uprot% vecSq64_sub_le p.left.z p.right.z
  have he : vecSq64 e ≤ 2 * (vecSq64 p.left.residual + vecSq64 p.right.residual) :=
    uprot% vecSq64_sub_le p.left.residual p.right.residual
  have ha := uprot% vecSq64_add_le e (p.correction t₀)
  have ht := uprot% vecSq64_bound_const (p.correction t₀) C hc
  have h₁ : l2Sq p.left.z p.left.residual ≤ B := p.norm₁
  have h₂ : l2Sq p.right.z p.right.residual ≤ B := p.norm₂
  unfold l2Sq at h₁ h₂ ⊢
  unfold C at ht ⊢
  omega

end Pair

/-- Project the terminal checks from the existing linked instance, including
the actual hint deltas and their common recovered high bins. -/
def ofLinked (i : Splf60V03LinkedInstance) (v : Splf60V03LinkedVerified i) :
    Pair i.A_term (rounded i.T1_term) i.riceK where
  left := ⟨i.c₁, i.z1Int_1, i.hintDelta_1⟩
  right := ⟨i.c₂, i.z1Int_2, i.hintDelta_2⟩
  bound₁ := v.c1Bound
  bound₂ := v.c2Bound
  distinct := v.mod4Distinct
  sameHigh := v.sameHigh
  norm₁ := v.l2Bound1
  norm₂ := v.l2Bound2

theorem linked_openings (i : Splf60V03LinkedInstance) (v : Splf60V03LinkedVerified i) :
    let p := ofLinked i v
    p.witness = i.xExt ∧
    (∀ r, (fun k => dotR60 (i.A_term r) i.xExt k + p.error r k) = rounded i.T1_term r) ∧
    (∀ r, (fun k => dotR60 (i.A_term r) i.xExt k + p.error r k +
      intToRq P60 64 (i.T0_int r) k) = i.T_true r) := by
  intro p
  refine ⟨rfl, p.opens, fun r => ?_⟩
  funext k
  exact congrArg (· + intToRq P60 64 (i.T0_int r) k) (congrFun (p.opens r) k)

/-! A one-row algebra test. A single carry changes the high bin from
zero to one, contributing exactly 2^56 to each checked norm at k = 26. -/
namespace Example

def sample (c : Int) : OpeningSummary (rank := 1) (width := 1)
    (fun _ _ => zeroRq P60 64) (fun _ => zeroRq P60 64) 26 :=
  ⟨fun _ => c, fun _ _ => 0, fun _ k => if k.val = 0 then 1 else 0⟩

private theorem base_zero (c : Int) (r : Fin 1) (k : Fin 64) : (sample c).base r k = 0 := by
  have hz (j : Fin 1) : intToRq P60 64 ((sample c).z j) = zeroRq P60 64 := by
    funext t
    change Fin.ofNat P60 ((0 % (P60 : Int) + (P60 : Int)).toNat) = 0
    decide
  unfold OpeningSummary.base
  simp only [hz, uprot% mulRq_zero_right]
  change mulRq P60 64 (zeroRq P60 64) (zeroRq P60 64) k + 0 - 0 = 0
  rw [uprot% mulRq_zero_right] <;> rfl

private theorem energy (c : Int) : l2Sq (sample c).z (sample c).residual = 2^56 := by
  have e : (sample c).residual = fun _ k => if k.val = 0 then 2^28 else 0 := by
    funext r k
    unfold OpeningSummary.residual
    rw [base_zero]
    change useHintResidual 28 0 (if k.val = 0 then 1 else 0) = _
    split <;> decide
  rw [e]
  change l2Sq (fun _ : Fin 1 => fun _ => 0)
    (fun _ : Fin 1 => fun k => if k.val = 0 then 2^28 else 0) = 2^56
  decide +kernel

def pair : Pair (rank := 1) (width := 1)
    (fun _ _ => zeroRq P60 64) (fun _ => zeroRq P60 64) 26 where
  left := sample 1
  right := sample (-1)
  bound₁ := fun _ => by change (1 : Int).natAbs ≤ 31; decide
  bound₂ := fun _ => by change (-1 : Int).natAbs ≤ 31; decide
  distinct := ⟨0, by decide⟩
  sameHigh := by
    intro r k
    unfold OpeningSummary.high
    rw [base_zero, base_zero] <;> rfl
  norm₁ := by rw [energy]; decide
  norm₂ := by rw [energy]; decide

theorem nonzero_common :
    let fork := pair.toWhiteout (Nat.le_refl 1) (fun _ => by change (2 : Int).natAbs ≤ 4; decide)
    fork.common 0 0 ≠ 0 ∧ l2Sq fork.z1_1 fork.z2_1 = 2^56 ∧ l2Sq fork.z1_2 fork.z2_2 = 2^56 := by
  intro fork
  refine ⟨?_, energy 1, energy (-1)⟩
  change (sample 1).common 0 0 ≠ 0
  unfold OpeningSummary.common OpeningSummary.high
  rw [base_zero]
  decide

end Example

end Spliff.TerminalBridge
