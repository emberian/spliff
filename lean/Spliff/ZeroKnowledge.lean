import Spliff.ZeroKnowledge.Base
import Spliff.CoSpliff
import Spliff.FastHidingPcs
import Spliff.ConfidenceTheorems
import Spliff.ZeroKnowledge.Grid
import Spliff.ZeroKnowledge.Leaf

/-! # v0.3.0 transcript masking, by receipt and terminal profile

All transcript statements below fix the challenges and use fresh uniform
pads. The terminal sampler identity is for the ideal law. Statistical
root replacement requires the stated collision and source hypotheses.
The Gaussian and dual-MLWE cases start after replacement by uniform
rings. Neither a hardness estimate nor a Fiat-Shamir simulation follows
from the dimension calculations.

`Base` contains the PM60 and historical Fp3 lemmas used by the system
theorems. Keeping this composition above those theorems avoids an import
cycle through UnifiedProtocol, CoSpliff and FastHidingPcs.
-/
namespace Spliff.ZK

open Lean.Grind PositiveConeGram.Gadgets Spliff.SingleRingZeroBridge
open Spliff.UnifiedProtocol Spliff.FastHidingPcs Spliff.V03
open Spliff.ConfidenceTheorems
set_option autoImplicit false
set_option maxRecDepth 8192

/-! The finite sampler compares the upper 100 bits of each independent
128-bit draw with a signed threshold. These lemmas describe the comparison
given the computed thresholds. The ideal law below makes no claim about
the approximation error of the fixed-point series. -/
namespace Q100

/-- Scaled excesses M − 1 and M′ − 1 used by the line and dummy tests. -/
def margins (compact : Bool) : Nat × Nat :=
  if compact then ((1099739136083 - 2^40) * 2^60, (1099511639543 - 2^40) * 2^60)
  else (5 * 2^80, 2^39)

/-- Both arguments to the reciprocal series lie strictly below 2⁻¹². -/
theorem margins_bound (compact : Bool) :
    (margins compact).1 < 2^100 / 2^12 ∧ (margins compact).2 < 2^100 / 2^12 := by
  cases compact <;> decide

def reject (line dummy : Fin (2^128)) (abort dummyThreshold : Int) : Bool :=
  decide ((line.val / 2^28 : Nat) < abort) || decide ((dummy.val / 2^28 : Nat) < dummyThreshold)

theorem reject_iff (line dummy : Fin (2^128)) (abort dummyThreshold : Int) :
    reject line dummy abort dummyThreshold = true ↔
    (line.val : Int) < abort * 2^28 ∨ (dummy.val : Int) < dummyThreshold * 2^28 := by
  simp only [reject, Bool.or_eq_true, decide_eq_true_eq]
  omega

end Q100

/-- A uniform image still has a unique preimage after adding the data.
The preceding computational replacement is an external assumption. -/
def UniformRoot (rank : Nat) : Prop :=
  ∀ data : Fin rank → R60, OnePreimage (fun (u : Fin rank → R60) r k => data r k + u r k)

open V4 in
/-- The two statistical tags use exactly the same three-tie experiment. -/
def StatisticalRoot : Prop :=
  (∀ S : Support, (∃ j, S j) → capacity .threeTies S + 264 ≤ entropy .threeTies S) ∧
  ∀ {K Y : Type} (keys : Sample K) (ys : Sample Y) (salts : Sample (Salt .threeTies)),
    salts.data.Nodup → ∀ τ : Fin 3 → Fin 64 → F, (∀ a ∈ salts.data, Tied .threeTies τ a) →
    2^(condBits .threeTies) ≤ salts.data.length →
    ∀ (m : Rat) (root : K → Salt .threeTies → Y), (∀ y, m * ys.E (hit y) = 1) →
      RootCollisionLaw .threeTies keys m root → distance keys ys salts m root < 1 / size 128

private theorem statistical_root : StatisticalRoot := by
  refine ⟨fun S hn => ?_, @V4.pm60_statistical_hiding .threeTies⟩
  exact (stat_lhl_v4_all_255_slot_characters_bound S hn).2.2.2.2.2.2.1

def TerminalRoot (p : Ordinary) : Prop :=
  match p with
  | .compact | .zeroAbort => UniformRoot (ordinarySpec p).rank
  | .statistical | .statistical72 => StatisticalRoot

open V4 Whiteout in
/-- Ideal accepted Whiteout law, the pinned scalar and actual limb masks.
Only the statistical tags claim a statistical root bound. -/
structure TerminalLaws (p : Ordinary) : Prop where
  simulator : ∀ {R : Type} [Field R] {n : Nat} (d : Target R n) (x : Response n)
    (l : Lines d x) (ρ : R), ρ^64 ≠ 0 → l.accepted ρ = d.simulator
  scalar : ∀ (inner : Fin 64 → F) (m : LinearTail), maskedTie inner m 0 = inner 0
  statisticalTail : ∀ (inner : Fin 64 → F) (hi : Fin 63 → Fin 4 → Fin 8),
    OnePreimage (fun v : LinearTail => fun j : Fin 63 =>
      maskedTie inner (fun i => limbSum (statLimbs (v i).val (hi i))) j.succ)
  compactTail : ∀ inner : Fin 64 → F, OnePreimage (fun v : LinearTail => fun j : Fin 63 =>
    maskedTie inner (fun i => compactSum (v i).val) j.succ)
  root : TerminalRoot p

private theorem terminal_laws (p : Ordinary) : TerminalLaws p := by
  refine ⟨fun d x l ρ h => (whiteout_mod4_irs_zero_tv_simulation d x l ρ h).2.2,
    fun a m => ((linear_tie_zero_ct_mask_hides_nonconstant a).1 m).2,
    fun a => (linear_tie_limb_mask_hides_nonconstant a).2.1,
    fun a => (linear_tie_limb_mask_hides_nonconstant a).2.2, ?_⟩
  cases p with
  | compact | zeroAbort => exact mlwe_block_root_hiding_bijection _
  | statistical | statistical72 => exact statistical_root

/-- The wire values in `links/protocol/mask.rs`. In a first round with
n remaining variables the constant contributes 2^n times its value.
Later rounds send the value at 1 too, fixed by the public sum.
The final challenge must be nonzero to hide v. -/
structure LinkLaws : Prop where
  claim : ∀ v : E4, OnePreimage (fun q => v + q)
  endpoint : ∀ v x : E4, x ≠ 0 → OnePreimage (fun q => (1-x)*v + x*q)
  first : ∀ nodes, Grid.Valid nodes → ∀ (clear wire : E4 → E4) (n : Nat),
    let fits := fun p : E4 × E4 × List E4 =>
      clear 1 + pow2E4 n * p.1 - p.2.1 = wire 1 ∧
      Grid.Sends nodes (fun x => clear x + pow2E4 n*p.1) wire 1 p.2
    ∃ p, fits p ∧ ∀ q, fits q → q = p
  later : ∀ nodes, Grid.Valid nodes → ∀ clear wire : E4 → E4,
    clear 0 + clear 1 = wire 0 + wire 1 →
    let fits := fun p : E4 × List E4 => clear 1 - p.1 = wire 1 ∧ Grid.Sends nodes clear wire 1 p
    ∃ p, fits p ∧ ∀ q, fits q → q = p

private theorem link_laws : LinkLaws := by
  refine ⟨fun v => ?_, fun v x hx => Grid.affine _ x hx, ?_, ?_⟩
  · simpa only [Semiring.one_mul] using Grid.affine v 1 (by decide +kernel)
  · intro nodes h c w n fits
    obtain ⟨p,⟨sum,sent⟩,unique⟩ := Grid.link_first nodes h c w (n+1)
    rw [pow2E4] at sum
    change Grid.Sends nodes (fun x => c x + pow2E4 n * p.1) w 1 p.2 at sent
    have zero := sent.2.1
    refine ⟨p, ⟨by grind only, sent⟩, ?_⟩
    rintro q ⟨one,other⟩
    refine unique q ⟨?_,other⟩
    have := other.2.1
    rw [pow2E4]
    grind only
  · intro nodes h c w sum fits
    obtain ⟨p,sent,unique⟩ := Grid.recover nodes h c w 1 (by decide +kernel)
    have := sent.2.1
    exact ⟨p, ⟨by grind only, sent⟩, fun q hq => unique q hq.2⟩

/-- Rust draws these pads before committing. The direct sumcheck's
fixed-challenge transcript has exactly equal test counts for any two
witnesses. A linked direct receipt additionally uses the E4 link laws. -/
structure DirectLaws (linked : Bool) : Prop where
  slot8 : LibraSlot.ExactMasking (576460752303423289 : Slot.E)
  pads : (∀ hi, OnePreimage (fun v : F => V4.limbSum (V4.statLimbs v.val hi))) ∧
    OnePreimage (fun v : F => V4.compactSum v.val)
  links : linked = true → LinkLaws

private theorem direct_laws (linked : Bool) : DirectLaws linked :=
  ⟨LibraSlot.slot8_masked_sumcheck, ⟨fun hi => (V4.stat_limb_sum_exactly_uniform hi).2,
    V4.compact_limb_sum_exactly_uniform.2⟩, fun _ => link_laws⟩

/-- Rust's ceiling for the worst (one-slot) projection at rank 12. -/
def blindRings (bits : Nat) : Nat := (8 * pcsRank * 60 + 264 + 8*bits - 1) / (8*bits)

def SlotSurplus (S : V4.Support) (bits rings : Nat) : Prop :=
  V4.slots S * 8 * pcsRank * 60 + 264 ≤ V4.slots S * 8 * rings * bits

/-- For any positive digit width the ceiling is necessary on a
singleton support and sufficient simultaneously on all 255 supports. -/
theorem blindRings_le_iff (bits rings : Nat) (hb : 0 < bits) :
    blindRings bits ≤ rings ↔
      ∀ S : V4.Support, (∃ i, S i) → SlotSurplus S bits rings := by
  have ceiling : blindRings bits ≤ rings ↔ 8 * pcsRank * 60 + 264 ≤ 8 * rings * bits := by
    unfold blindRings
    rw [← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul (by omega : 0 < 8 * bits),
      Nat.succ_mul rings (8 * bits), ← Nat.mul_assoc rings, Nat.mul_comm rings 8]
    omega
  rw [ceiling]
  constructor
  · intro h S hn
    have lo : 1 ≤ V4.slots S := (stat_lhl_v4_all_255_slot_characters_bound S hn).2.2.1
    have scaled := Nat.mul_le_mul_left (V4.slots S) h
    rw [Nat.mul_add] at scaled
    simp only [← Nat.mul_assoc] at scaled
    exact Nat.le_trans (Nat.add_le_add_left (Nat.le_mul_of_pos_left 264 lo) _) scaled
  · intro h
    let one : V4.Support := fun i => decide (i.val = 0)
    have hs := h one ⟨0, rfl⟩
    unfold SlotSurplus at hs
    rw [show V4.slots one = 1 by decide +kernel, Nat.one_mul] at hs
    exact hs

/-- Every nonempty support, including singletons. This is an entropy
budget, independent of the distributional assumptions of leftover hashing. -/
theorem folded_root_budget :
    [1, 2, 12, 15, 18].map blindRings = [753, 377, 63, 51, 42] ∧
    ∀ S : V4.Support, (∃ i, S i) →
      SlotSurplus S 1 753 ∧ SlotSurplus S 2 377 ∧ SlotSurplus S 12 63 ∧
      SlotSurplus S 15 51 ∧ SlotSurplus S 18 42 := by
  refine ⟨by decide, fun S hn => ?_⟩
  have h := stat_lhl_v4_all_255_slot_characters_bound S hn
  have lo : 1 ≤ V4.slots S := h.2.2.1
  have hi : V4.slots S ≤ 8 := h.2.2.2.1
  have budget := lhl_root_entropy_surplus_255_slots ⟨V4.slots S - 1, by omega⟩
  dsimp only at budget
  rw [Nat.sub_add_cancel lo] at budget
  exact budget

/-- Number of independent two-bit rings before any packing at the leaf. -/
def foldedBlindRings : Ordinary → Nat
  | .compact | .zeroAbort => 64
  | .statistical | .statistical72 => blindRings 2

/-- The ordinary tree stores one two-bit digit per coefficient. At the
leaf, data and mask images use independent blind vectors in the same
126 key columns. Each vector packs up to three digits per coefficient. -/
def FoldedPacking (p : Ordinary) : Prop :=
  let n := foldedBlindRings p
  let blindStart := 64 + 24
  let maskStart := LEAF_MAX_RINGS_FAST - pcsRank - 30
  PCS_RANK_FAST = pcsRank ∧ R_BLK_FAST = 2048 ∧ MAX_BLOCKS_FAST = 8192 ∧
  LEAF_MAX_RINGS_FAST = 256 ∧ maskStart - blindStart = 126 ∧
  n ≤ blindRings 2 ∧ n ≤ (maskStart - blindStart) * 3 ∧
  (n + 125) / 126 = (if n = 377 then 3 else 1) ∧
  64 + 24 + 126 + 30 + pcsRank = LEAF_MAX_RINGS_FAST ∧ 5 * (6 + 17 + 1) = 30 * 4

open V4 in
/-- LHL for a single folded root. The projection law is a hypothesis
about the source after packing and conditioning on public information.
The key collision bound is separate from the bit count. -/
def FoldedStatisticalRoot (n : Nat) : Prop :=
  ∀ {K A Y T : Type} (keys : Sample K) (ys : Sample Y) (salts : Sample A)
    (m : Rat) (root : K → A → Y) (project : A → Fin 8 → T),
    (∀ y, m * ys.E (hit y) = 1) →
    (∀ x S, (∃ i, S i) → size (slots S * 8 * n * 2) * salts.E (fibre project x S) ≤ 1) →
    (∀ x z, m * keys.E (fun k => hit (root k x) (root k z)) ≤
      size (slots (agree project x z) * 8 * pcsRank * 60)) →
    distance keys ys salts m root < 1 / size 128

set_option exponentiation.threshold 512 in
open V4 in
private theorem folded_statistical_root : FoldedStatisticalRoot 377 := by
  intro K A Y T keys ys salts m root project uniform source collision
  refine statistical_hiding_of_budget (fun S => slots S * 8 * pcsRank * 60)
    (fun S => slots S * 8 * 377 * 2) (by decide) ?_
    keys ys salts m root project uniform source collision
  intro S hn
  have h := (folded_root_budget.2 S hn).2.1
  unfold SlotSurplus at h
  rw [Nat.add_comm] at h
  have gap := Rat.natCast_le_natCast.mpr (Nat.pow_le_pow_right (n := 2) (by decide) h)
  rw [show 264 = 8 + (128 + 128) by decide, Nat.pow_add, Nat.pow_add 2 8, Nat.pow_add 2 128,
    Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_mul] at gap
  exact gap

open V4 in
/-- With a uniform tape of 377 independent two-bit rings, the packed
column bank supplies the source bound. The key family still has to
satisfy the stated collision law. This applies to either fresh bank. -/
theorem packed_leaf_statistical_root {K Y : Type}
    (keys : Sample K) (ys : Sample Y) (salts : Sample Leaf.Blind)
    (nd : salts.data.Nodup) (full : 2^(377*64*2) ≤ salts.data.length)
    (m : Rat) (root : K → Leaf.Blind → Y) (uniform : ∀ y, m * ys.E (hit y) = 1)
    (collision : ∀ x z, m * keys.E (fun k => hit (root k x) (root k z)) ≤
      size (slots (agree Leaf.project x z) * 8 * pcsRank * 60)) :
    distance keys ys salts m root < 1 / size 128 :=
  folded_statistical_root keys ys salts m root Leaf.project uniform
    (Leaf.packed_projection_entropy salts nd full) collision

def FoldedRoot (p : Ordinary) : Prop :=
  match p with
  | .compact | .zeroAbort =>
    foldedBlindRings p = 64 ∧ (foldedBlindRings p - pcsRank) * 64 = 3328 ∧
    pcsRank * 64 = 768 ∧ UniformRoot pcsRank
  | .statistical | .statistical72 =>
    foldedBlindRings p = 377 ∧ FoldedStatisticalRoot (foldedBlindRings p) ∧
    ∀ S : V4.Support, (∃ i, S i) → SlotSurplus S 2 (foldedBlindRings p)

private theorem folded_root (p : Ordinary) : FoldedRoot p := by
  have dims := dual_mlwe_blinding_dimension_certified
  cases p with
  | compact | zeroAbort =>
    exact ⟨rfl, dims.1, dims.2.2.2.2.1, mlwe_block_root_hiding_bijection pcsRank⟩
  | statistical | statistical72 =>
    exact ⟨rfl, folded_statistical_root, fun S hn => (folded_root_budget.2 S hn).2.1⟩

/-- Joint recovery of the quadratic endpoint pad, degree-nine first
round and all degree-five rounds in a non-leaf quaternary layer.
The tail evaluations may depend arbitrarily on the first two pads,
including the prefix contributed by the first round. -/
def QuaternaryLayer : Prop :=
  ∀ (n : Nat) (x w : E4), x ≠ 0 ∧ x ≠ 1 →
  ∀ (first : E4 → E4 → E4) (rest : E4 → E4 × List E4 → Fin n → Eval5)
    (cs : Fin n → E4) (sent : E4) (wire : E4 → E4) (tail : Fin n → Eval5),
  let fits := fun p : E4 × (E4 × List E4) × (Fin n → Pad5) =>
    w + x*(x-1)*p.1 = sent ∧
    Grid.Sends [2,3,4,5,6,7,8,9] (first p.1) wire (pow2E4 n) p.2.1 ∧
    maskedWire5 n (rest p.1 p.2.1) cs p.2.2 = tail
  ∃ p, fits p ∧ ∀ q, fits q → q = p

theorem quaternary_layer_exact : QuaternaryLayer := by
  intro n x w hx first rest cs sent wire tail fits
  have hfac : x*(x-1) ≠ 0 := by
    intro eq
    have := Domain.cancel hx.1 eq
    have := hx.2
    grind only
  obtain ⟨q,hq,uq⟩ := Grid.affine w _ hfac sent
  have nz : pow2E4 n ≠ 0 := by
    intro eq
    have h := pow2E4_mul_powInv2E4 n
    rw [eq, Semiring.zero_mul] at h
    exact (by decide +kernel : (0 : E4) ≠ 1) h
  obtain ⟨m,hm,um⟩ := Grid.recover _ Grid.deployed_grids.2 (first q) wire _ nz
  obtain ⟨t,ht,ut⟩ := (libra5_transcript_exact_bijection n (rest q m) cs).2.2.1 tail
  refine ⟨(q,m,t), ⟨hq,hm,ht⟩, ?_⟩
  rintro ⟨a,b,c⟩ ⟨ha,hb,hc⟩
  have ea : a = q := uq a ha
  subst a
  have eb : b = m := um b hb
  subst b
  exact Prod.ext rfl (Prod.ext rfl (ut c hc))

def paired {A B C D : Type} (f : A → B) (g : A → C → D) (p : A × C) : B × D :=
  (f p.1, g p.1 p.2)

def onEach {I A : Type} (f : I → A → A) (p : I → A) (i : I) : A := f i (p i)

/-- At a leaf the partials use independent pads. Recover them first,
then the degree-five wire, including the extra variable. -/
def LeafMasking : Prop :=
  ∀ (k n : Nat) (x : E4), x ≠ 0 →
  ∀ (w : Fin k → E4) (evals : (Fin k → E4) → Fin n → Eval5) (cs : Fin n → E4),
  Bijective (paired (onEach (fun i q => w i + x*q)) (fun a => maskedWire5 n (evals a) cs))

/-- The second block of transcript messages can depend on all of the
first block's coins. Its own fresh coins are recovered after those. -/
private theorem joint {A B C D : Type} (f : A → B) (g : A → C → D)
    (hf : Bijective f) (hg : ∀ a, Bijective (g a)) :
    Bijective (paired f g) := by
  rintro ⟨u,v⟩
  obtain ⟨a,ha,ua⟩ := hf u
  obtain ⟨b,hb,ub⟩ := hg a v
  refine ⟨(a,b), Prod.ext ha hb, ?_⟩
  rintro ⟨c,d⟩ h
  have eq : c = a := ua c (congrArg Prod.fst h)
  subst c
  exact Prod.ext rfl (ub d (congrArg Prod.snd h))

private theorem pointwise {I A : Type} (f : I → A → A) (h : ∀ i, OnePreimage (f i)) :
    Bijective (onEach f) := by
  intro y
  have each (i) := h i (y i)
  exact ⟨fun i => Classical.choose (each i), funext fun i => (Classical.choose_spec (each i)).1,
    fun p hp => funext fun i => (Classical.choose_spec (each i)).2 (p i) (congrFun hp i)⟩

theorem leaf_masking_exact : LeafMasking := by
  intro k n x hx w evals cs
  exact joint (onEach (fun i q => w i + x*q)) (fun a => maskedWire5 n (evals a) cs)
    (pointwise (fun i q => w i + x*q) (fun i => Grid.affine (w i) x hx))
    (fun a => (libra5_transcript_exact_bijection n (evals a) cs).2.2.1)

/-- The independent coins here are the accepted E4 samples, before
centering, packing and transposition. Later round values may depend on
every sample. The last challenge must be nonzero to hide the partials. -/
def PackedLeafMasking : Prop :=
  ∀ (k n : Nat) (x : E4), x ≠ 0 →
  ∀ (w : Fin k → E4) (evals : (Fin k → E4) → Fin n → Eval5) (cs : Fin n → E4),
  Bijective (paired (onEach (fun i q => w i + x * Leaf.value (Leaf.digit q)))
    (fun a => maskedWire5 n (evals a) cs))

theorem packed_leaf_masking_exact : PackedLeafMasking := by
  intro k n x hx w evals cs
  have eq : (fun i q => w i + x * Leaf.value (Leaf.digit q)) =
      (fun i q => (w i - x*Leaf.bias) + x*q) := by
    funext i q
    rw [Leaf.partial_codec.2.1]
    grind only
  rw [eq]
  exact leaf_masking_exact k n x hx (fun i => w i - x*Leaf.bias) evals cs

/-- The binary specialization in FastHidingPcs. The degree-five first
round contributes its evaluated pad to every later cubic round. -/
def binaryWire (tail : Nat) (x W : E4) (first : E4 → Eval5)
    (rest : E4 → Fin tail → E4 × E4 × E4) (cs : Fin tail → E4)
    (p : E4 × Pad5 × (Fin tail → Pad3)) :=
  let w := first p.1
  let a := fwdM5 p.2.1
  let s := pow2E4 tail
  let sent : Eval5 := (w.1 + s*a.1, w.2.1 + s*a.2.1, w.2.2.1 + s*a.2.2.1,
    w.2.2.2.1 + s*a.2.2.2.1, w.2.2.2.2 + s*a.2.2.2.2)
  let shifted := fun i : Fin tail =>
    let v := rest p.1 i
    let shift := pow2E4 (tail-1-i.val) * evalPad5 p.2.1 x
    (v.1 + shift, v.2.1 + shift, v.2.2 + shift)
  (W + x*(x-1)*p.1, sent, maskedWire3 tail shifted cs p.2.2)

open LibraSlot in
/-- `Masker::send` and `bind` store half of the running mask. Each
two-message quadratic round uses two pads. There is no final pair of
dummy-row openings in this linear reduction. -/
def LinearMasking : Prop :=
  (∀ zero two m a b x : E4,
    msgZero inv2E4 zero m a = zero + inv2E4*m + a ∧
    msgTwo inv2E4 two m a b = two + inv2E4*m - 3*a + (b+b) ∧
    inv2E4 * nextMask inv2E4 m a b x =
      (inv2E4*m + (a*(1-2*x) + b*(x*(x-1)))) * inv2E4) ∧
  ∀ (r : Nat → E4) (w : Witness E4) (i : Nat) (m : E4),
    Bijective (messages inv2E4 r w 0 0 i m)

open LibraSlot in
private theorem linear_masking : LinearMasking := by
  refine ⟨?_, ?_⟩
  · intro zero two m a b x
    unfold msgZero msgTwo nextMask
    grind only
  · intro r w i m wire
    have half : (1+1 : E4) * inv2E4 = 1 := by decide +kernel
    refine ⟨unmask inv2E4 r w 0 0 i m wire,
      messages_unmask inv2E4 half r w 0 0 wire i m, ?_⟩
    intro coins h
    rw [← h, unmask_messages inv2E4 half]

/-- Fixed-challenge hiding laws for the masked PCS. Degree and column tag
are different indices. Both folded families use the same PCS. -/
structure FoldedLaws (p : Ordinary) : Prop where
  cubic : ∀ n w cs, Bijective (maskedWire3 n w cs)
  quintic : ∀ n w cs, Bijective (maskedWire5 n w cs)
  quadratic : LinearMasking
  linear : ∀ (n D : Nat) (hn : 0 < n) (u : Fin n → E4)
      (v : Fin n → Fin (D - 1) → E4) (cs : Fin n → E4) (L W claim : E4),
    let last : Fin n := ⟨n - 1, by omega⟩
    L * W + libraRoundPoly n D u v cs last (cs last) = claim ↔
      L * W = claim - libraMaskR n D u v cs
  fused : ∀ (tail : Nat) (x : E4), x ≠ 0 ∧ x ≠ 1 →
    ∀ (W L β claim : E4) (P : E4 → E4) first rest cs,
      OnePreimage (fun q : E4 => W + x*(x-1)*q) ∧
      (∀ q R sent : E4, (W + x*(x-1)*q = sent ∧ R = claim - L*sent - β*P sent) →
        L*(W + x*(x-1)*q) + β*P (W + x*(x-1)*q) + R = claim) ∧
      Bijective (binaryWire tail x W first rest cs)
  quaternary : QuaternaryLayer
  leaf : LeafMasking
  packedLeaf : PackedLeafMasking
  gram : LinkLaws
  packing : FoldedPacking p
  root : FoldedRoot p

private theorem folded_laws (p : Ordinary) : FoldedLaws p := by
  refine ⟨fun n w cs => (libra3_transcript_exact_bijection n w cs).2.2.1,
    fun n w cs => (libra5_transcript_exact_bijection n w cs).2.2.1,
    linear_masking, zero_sent_val_linear_endpoint, ?_, quaternary_layer_exact, leaf_masking_exact,
    packed_leaf_masking_exact, link_laws, by unfold FoldedPacking; cases p <;> decide, folded_root p⟩
  intro tail x hx W L β claim P first rest cs
  exact (fused_vanish_zero_clear_val_bijection tail x hx W L β claim P first rest cs).2

open CoSpliff CoSpliff.Tag5 V4 in
/-- CoSpliff uses its own rejection experiment. The public coupling
preserves the published pads, box acceptance, accepted responses and
ideal accepted mass. Root and rejected-image bounds are separate. -/
structure CollaborativeLaws : Prop where
  publicView : ∀ {p top beta : Int} (hp : 0 < p) (ht : 0 < top) {m n k : Nat}
      {R : Type} [Field R] (D : (Fin k → Int) → R) (M : R), M ≠ 0 →
    ∀ (shift : (Fin m → Residue p) → Fin k → Int)
      (f g : Fin m → Int) (v w : Fin n → Int),
      (∀ i, -beta ≤ v i ∧ v i ≤ beta) → (∀ i, -beta ≤ w i ∧ w i ≤ beta) →
      let φ := coSpliffCouple hp ht f g v w
      OnePreimage φ ∧ ∀ c : CoSpliffCoins p top m n,
        (∀ j, residue hp (f j + (c.1 j).val) = residue hp (g j + ((φ c).1 j).val)) ∧
        ((∀ i, boxAccepts beta top (v i) (c.2 i).val) ↔
          (∀ i, boxAccepts beta top (w i) ((φ c).2 i).val)) ∧
        ((∀ i, boxAccepts beta top (v i) (c.2 i).val) →
          ∀ i, ((φ c).2 i).val + w i = (c.2 i).val + v i) ∧
        (∀ z, D (maskOf (shift c.1) z) ≠ 0 → D (maskOf (shift (φ c).1) z) ≠ 0 →
          acceptedMass D M (shift c.1) z = acceptedMass D M (shift (φ c).1) z)
  images : ∀ {K : Type} (keys : Sample K) (ys : Sample Image) (m : Rat),
    (∀ y, m * ys.E (hit y) = 1) →
    ∀ (salt masks : Sample Block) (rejected : Rejection masks) (A : K → Fin 26 → Fin 109 → R60)
      (fixedRoot : K → Image) (fixedMask : Disclosure → K → Image),
    CoordinateEntropy salt 13 → CoordinateEntropy masks 30 → SlotCollision keys m (honestImage A) →
    distance keys ys salt m (aggregate (honestImage A) fixedRoot) < 1 / size 128 ∧
    rejectedDistance rejected keys ys m (fun d => aggregate (honestImage A) (fixedMask d)) <
      1 / size 128
  budget : ∀ S : Support, (∃ i, S i) →
    slots S * 8 * 60 * 26 + 264 ≤ slots S * 8 * (109 + 14) * 13

private theorem collaborative_laws : CollaborativeLaws :=
  ⟨@CoSpliff.cospliff_public_transcript_witness_independent,
    @CoSpliff.cospliff_rejected_attempt_and_root_lhl_hiding,
    fun S hn => (CoSpliff.cospliff_tag5_parameters S hn).1⟩

def ReceiptLaws : Receipt → Prop
  | .direct p linked => TerminalLaws p ∧ DirectLaws linked
  | .foldedPm60 p linked => TerminalLaws p ∧ FoldedLaws p ∧ (linked = true → LinkLaws)
  | .foldedB4 p => TerminalLaws p ∧ FoldedLaws p
  | .coSpliff => CollaborativeLaws

/-- v0.3.0 masking guarantees for each non-replay receipt, including
linked direct and PM60 receipts and the separate three-party entry point.
The conclusion certifies the specified masking maps at fixed challenges,
ideal accepted-law equalities, and conditional statistical bounds. It
does not certify sampling by an arbitrary producer, adaptive Fiat-Shamir
simulation, or the 267-bit quantum cost estimate for 64 two-bit rings. -/
theorem spliff_v03_zk_everywhere :
    V03Parameters ∧
    (∀ r : Receipt, ReceiptLayout r ∧ ReceiptLaws r) ∧
    (∀ bits rings, 0 < bits → (blindRings bits ≤ rings ↔
      ∀ S : V4.Support, (∃ i, S i) → SlotSurplus S bits rings)) ∧
    [1, 2, 12, 15, 18].map blindRings = [753, 377, 63, 51, 42] ∧
    ∀ S : V4.Support, (∃ i, S i) →
      SlotSurplus S 1 753 ∧ SlotSurplus S 2 377 ∧ SlotSurplus S 12 63 ∧
      SlotSurplus S 15 51 ∧ SlotSurplus S 18 42 := by
  refine ⟨spliff_v03_deployed_parameters, fun r => ⟨spliff_v03_receipt_layout.1 r, ?_⟩,
    blindRings_le_iff, folded_root_budget⟩
  cases r with
  | direct p linked => exact ⟨terminal_laws p, direct_laws linked⟩
  | foldedPm60 p _ => exact ⟨terminal_laws p, folded_laws p, fun _ => link_laws⟩
  | foldedB4 p => exact ⟨terminal_laws p, folded_laws p⟩
  | coSpliff => exact collaborative_laws

end Spliff.ZK

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.ZK.blindRings_le_iff
  Spliff.ZK.folded_root_budget
  Spliff.ZK.quaternary_layer_exact
  Spliff.ZK.leaf_masking_exact
  Spliff.ZK.spliff_v03_zk_everywhere
