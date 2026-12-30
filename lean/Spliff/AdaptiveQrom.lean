import PositiveConeGram.Reduction
import Spliff.SystemTheorems

/-!
Finite public coins, state restoration and quantum oracle reductions.

The classical experiment is a tree of uniform draws. Equal values can occur
on different elementary outcomes (the two zero encodings in Bin1). A tape
has weight the reciprocal product of the branching factors along that tape.
The quantum experiment uses exact Gaussian rational amplitudes.

The residual game tracks discrepancies under canonical openings. It gives
an upper bound by allowing arbitrary authenticated changes of subcube data
that preserve the claim gap. The leaf verifier embeds directly. For outer
hops the field hypothesis matters. The existing OuterCascade.Hop uses
Fin Q36, so its native challenges require a separate field reduction before
using the Fp3 rate here. The game with fresh = true includes the random
bilinear mixer. With fresh = false, faithful mixing is a condition.

All oracle registers are finite. We sum over the entire function space.
The compressed analysis keeps one orthogonal decomposition per address.
The reprogramming simulator includes both query measurements and the
terminal output branch. The final theorems use the composed CONE1 verifier
with a single binary outer fold. Its mixed port, linear and transpose
equations are authenticated under the inner key, so the additional tail
rate is 2^(-kOut), with no field assumption on the outer ring. These
theorems concern the ideal typed oracle and exact draws. They make no
identification with a particular byte hash, sampler or multi-hop variant.

The final sections give Liu's transfer for a finite dyadic rotation
schedule from principal-plane data, and Chen's verified binary one-hot
measurement interface for the joint-opening proof.
-/

namespace Spliff.AdaptiveQrom

open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction
open PositiveConeGram.SecurityReduction

set_option autoImplicit false

variable {α β : Type}

private theorem plus {a b c d : Rat} (ab : a ≤ b) (cd : c ≤ d) :
    a + c ≤ b + d :=
  Rat.le_trans (Rat.add_le_add_right.mpr ab) (Rat.add_le_add_left.mpr cd)

private theorem rsum_le (l : List α) (f g : α → Rat) (h : ∀ x ∈ l, f x ≤ g x) :
    (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => exact Rat.le_refl
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact plus (h x List.mem_cons_self) (ih fun y hy => h y (List.mem_cons_of_mem _ hy))

private theorem rsum_add (l : List α) (f g : α → Rat) :
    (l.map fun x => f x + g x).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => exact (Rat.add_zero _).symm
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    rw [Rat.add_assoc, Rat.add_left_comm (g x), ← Rat.add_assoc]

private theorem rsum_mul (l : List α) (a : Rat) (f : α → Rat) :
    (l.map fun x => a * f x).sum = a * (l.map f).sum := by
  induction l with
  | nil => exact (Rat.mul_zero _).symm
  | cons x l ih => simp only [List.map_cons, List.sum_cons, ih, Rat.mul_add]

private theorem rsum_const (l : List α) (a : Rat) :
    (l.map fun _ => a).sum = l.length * a := by
  induction l with
  | nil => simp
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons, ih, List.length_cons, Rat.natCast_add,
      Rat.add_mul, Rat.natCast_ofNat, Rat.one_mul, Rat.add_comm a]

def value (e : Frac) : Rat := e.num / (e.den : Rat)

private theorem value_mono {a b : Frac} (h : a ≤ b) : value a ≤ value b := by
  have ha := Rat.natCast_pos.mpr a.pos
  have hb := Rat.natCast_pos.mpr b.pos
  apply Rat.le_of_mul_le_mul_right _ (Rat.mul_pos ha hb)
  unfold value
  rw [← Rat.mul_assoc, Rat.div_mul_cancel (Rat.ne_of_gt ha),
    Rat.mul_comm (a.den : Rat), ← Rat.mul_assoc, Rat.div_mul_cancel (Rat.ne_of_gt hb),
    ← Rat.natCast_mul, ← Rat.natCast_mul]
  exact Rat.natCast_le_natCast.mpr h

def bit (b : Bool) : Rat := if b then 1 else 0

private theorem bit_false : bit false = 0 := rfl

private theorem indicator_sum (l : List α) (f : α → Bool) :
    (l.map fun x => bit (f x)).sum = ((l.filter f).length : Rat) := by
  induction l with
  | nil => rfl
  | cons x l ih =>
    rw [List.map_cons, List.sum_cons, ih]
    cases e : f x <;> simp [e, bit, Rat.zero_add, Rat.add_comm (1 : Rat)]

def avg (l : List α) (f : α → Rat) : Rat := (l.map f).sum / l.length

private theorem avg_mono {l : List α} (pos : 0 < l.length) {f g : α → Rat}
    (h : ∀ x ∈ l, f x ≤ g x) : avg l f ≤ avg l g := by
  unfold avg
  rw [Rat.div_def, Rat.div_def]
  exact Rat.mul_le_mul_of_nonneg_right (rsum_le l f g h)
    (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.natCast_pos.mpr pos)))

private theorem avg_const {l : List α} (pos : 0 < l.length) (a : Rat) :
    avg l (fun _ => a) = a := by
  rw [avg, rsum_const, Rat.mul_comm, Rat.mul_div_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr pos))]

private theorem avg_add (l : List α) (f g : α → Rat) :
    avg l (fun x => f x + g x) = avg l f + avg l g := by
  simp only [avg, rsum_add, Rat.div_def, Rat.add_mul]

/-- Prefixes are stored newest first. The length is the next round index. -/
structure RBRProtocol where
  Msg : Type
  Ch : Type
  r : Nat
  coins : Nat → List Ch
  positive : ∀ i, i < r → 0 < (coins i).length
  doomed : List (Msg × Ch) → Bool
  accept : List (Msg × Ch) → Bool
  badCount : Nat → Nat

namespace RBRProtocol

abbrev Trace (P : RBRProtocol) := List (P.Msg × P.Ch)
abbrev Tree (P : RBRProtocol) := List P.Trace
def Doomed (P : RBRProtocol) (tr : P.Trace) : Prop := P.doomed tr = true
def eps (P : RBRProtocol) (i : Nat) : Rat := P.badCount i / ((P.coins i).length : Rat)
def escape (P : RBRProtocol) (tr : P.Trace) (m : P.Msg) (z : P.Ch) :=
  !(P.doomed ((m,z) :: tr))

structure Sound (P : RBRProtocol) : Prop where
  start : P.Doomed []
  finish : ∀ tr : P.Trace, tr.length = P.r → P.accept tr → ¬ P.Doomed tr
  sparse : ∀ (tr : P.Trace) (m : P.Msg), tr.length < P.r → P.Doomed tr →
    ((P.coins tr.length).filter (P.escape tr m)).length ≤ P.badCount tr.length

def escaped (P : RBRProtocol) (H : P.Tree) := H.any fun tr => !P.doomed tr
def won (P : RBRProtocol) (H : P.Tree) :=
  H.any fun tr => decide (tr.length = P.r) && P.accept tr

end RBRProtocol

variable {P : RBRProtocol} {H : P.Tree} {Q : Nat}

/-- A strategy with private coins fixed. The continuation can depend on the
entire history. Restoring a node never deletes any of the other branches. -/
inductive SRSGame (P : RBRProtocol) : P.Tree → Nat → Type where
  | stop (H : P.Tree) : SRSGame P H 0
  | move {H : P.Tree} {q : Nat} (tr : P.Trace) (old : tr ∈ H) (openRound : tr.length < P.r)
      (m : P.Msg) (next : ∀ z : P.Ch, SRSGame P (((m,z) :: tr) :: H) q) :
      SRSGame P H (q+1)

namespace SRSGame

/-- Nested finite sums divide by the actual fanout at each node. -/
def prob (event : P.Tree → Bool) {H : P.Tree} {Q : Nat} (g : SRSGame P H Q) : Rat :=
  match g with
  | .stop h => bit (event h)
  | .move tr _ _ _ next => avg (P.coins tr.length) fun z => (next z).prob event

/-- Expected sum of the selected per-round rates, including repeated moves. -/
def budget {H : P.Tree} {Q : Nat} (g : SRSGame P H Q) : Rat :=
  match g with
  | .stop _ => 0
  | .move tr _ _ _ next => P.eps tr.length + avg (P.coins tr.length) fun z => (next z).budget

theorem win_le (s : P.Sound) (g : SRSGame P H Q) :
    g.prob P.won ≤ g.prob P.escaped := by
  induction g with
  | stop h =>
    simp only [prob]
    by_cases hw : P.won h
    · obtain ⟨t, ht, ok⟩ := List.any_eq_true.mp hw
      obtain ⟨len, acc⟩ := Bool.and_eq_true_iff.mp ok
      have he : P.escaped h := List.any_eq_true.mpr
        ⟨t, ht, by simpa [RBRProtocol.Doomed] using s.finish t (of_decide_eq_true len) acc⟩
      rw [hw, he]
      exact Rat.le_refl
    · rw [Bool.eq_false_iff.mpr hw]
      cases P.escaped h <;> decide
  | move tr _ hi _ _ ih =>
    simp only [prob]
    exact avg_mono (P.positive _ hi) fun z _ => ih z

theorem escape_le (s : P.Sound) (g : SRSGame P H Q) :
    g.prob P.escaped ≤ bit (P.escaped H) + g.budget := by
  induction g with
  | stop h => rw [prob, budget, Rat.add_zero]; exact Rat.le_refl
  | @move h q tr old hi m next ih =>
    let l := P.coins tr.length
    have pos := P.positive _ hi
    have localStep : avg l (fun z => bit (P.escaped (((m,z) :: tr) :: h))) ≤
        bit (P.escaped h) + P.eps tr.length := by
      by_cases seen : P.escaped h
      · have eq : ∀ z, P.escaped (((m,z) :: tr) :: h) = true := by
          intro z
          unfold RBRProtocol.escaped at *
          simp [List.any_cons, seen]
        simp only [eq, seen]
        rw [avg_const pos]
        have hn : 0 ≤ P.eps tr.length := by
          rw [RBRProtocol.eps, Rat.div_def]
          exact Rat.mul_nonneg Rat.natCast_nonneg
            (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.natCast_pos.mpr pos)))
        simpa only [Rat.add_zero] using (Rat.add_le_add_left (c := bit true)).mpr hn
      · have hd : P.Doomed tr := by
          apply Classical.byContradiction
          intro bad
          exact seen (List.any_eq_true.mpr ⟨tr,old,by simpa [RBRProtocol.Doomed] using bad⟩)
        have eq : ∀ z, P.escaped (((m,z) :: tr) :: h) = P.escape tr m z := by
          intro z
          unfold RBRProtocol.escaped at *
          simp [List.any_cons, Bool.eq_false_iff.mpr seen, RBRProtocol.escape]
        simp only [eq, Bool.eq_false_iff.mpr seen, bit_false, Rat.zero_add]
        rw [avg, indicator_sum, RBRProtocol.eps, Rat.div_def, Rat.div_def]
        exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr (s.sparse tr m hi hd))
          (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.natCast_pos.mpr pos)))
    rw [prob, budget, ← Rat.add_assoc]
    refine Rat.le_trans (avg_mono pos (g := fun z =>
      bit (P.escaped (((m,z) :: tr) :: h)) + (next z).budget) (fun z _ => ih z)) ?_
    rw [avg_add]
    exact Rat.add_le_add_right.mpr localStep

private theorem budget_le (e : Rat) (cap : ∀ i, i < P.r → P.eps i ≤ e)
    (g : SRSGame P H Q) : g.budget ≤ (Q : Rat) * e := by
  induction g with
  | stop _ => simp [budget]
  | @move h q tr _ hi _ _ ih =>
    rw [budget, Rat.natCast_add, Rat.add_mul, Rat.natCast_ofNat, Rat.one_mul, Rat.add_comm _ e]
    refine plus (cap _ hi) (Rat.le_trans (avg_mono (P.positive _ hi)
      (g := fun _ => (q : Rat) * e) (fun z _ => ih z)) ?_)
    rw [avg_const (P.positive _ hi)]
    exact Rat.le_refl

end SRSGame

theorem rbr_implies_adaptive_state_restoration_soundness (s : P.Sound)
    (e : Rat) (cap : ∀ i, i < P.r → P.eps i ≤ e) (g : SRSGame P [[]] Q) :
    g.prob P.won ≤ g.prob P.escaped ∧ g.prob P.escaped ≤ g.budget ∧
    g.budget ≤ (Q : Rat) * e := by
  refine ⟨g.win_le s, ?_, g.budget_le e cap⟩
  have root : P.escaped [[]] = false := by
    simp [RBRProtocol.escaped, show P.doomed [] = true from s.start]
  simpa only [root, bit_false, Rat.zero_add] using g.escape_le s


namespace SRSGame

/-- A fixed list of round indices still allows adaptive messages and rewinds
to any visited node of the scheduled depth. -/
def Follows {H : P.Tree} {Q : Nat} (g : SRSGame P H Q) (is : List Nat) : Prop :=
  match g with
  | .stop _ => is = []
  | .move tr _ _ _ next =>
    ∃ tail, is = tr.length :: tail ∧ ∀ z ∈ P.coins tr.length, (next z).Follows tail

def count (event : P.Tree → Bool) {H : P.Tree} {Q : Nat} (g : SRSGame P H Q) : Nat :=
  match g with
  | .stop h => (event h).toNat
  | .move tr _ _ _ next => ((P.coins tr.length).map fun z => (next z).count event).sum

def volume (P : RBRProtocol) (is : List Nat) := (is.map fun i => (P.coins i).length).prod

private theorem cast_sum (xs : List α) (f : α → Nat) :
    (((xs.map f).sum : Nat) : Rat) = (xs.map fun x => (f x : Rat)).sum := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => simp only [List.map_cons, List.sum_cons, Rat.natCast_add, ih]

theorem tape_count (g : SRSGame P H Q) (event : P.Tree → Bool) (is : List Nat)
    (fixed : g.Follows is) :
    0 < volume P is ∧ g.budget = (is.map P.eps).sum ∧
    g.prob event * volume P is = (g.count event : Rat) := by
  induction g generalizing is with
  | stop h =>
    rw [Follows] at fixed
    subst is
    refine ⟨Nat.one_pos,rfl,?_⟩
    rw [prob,count]
    cases event h <;> simp [bit,volume]
  | @move h q tr old hi m next ih =>
    rw [Follows] at fixed
    obtain ⟨tail,rfl,rest⟩ := fixed
    let l := P.coins tr.length
    have pos : 0 < l.length := P.positive _ hi
    have ind (z : P.Ch) (hz : z ∈ l) := ih z tail (rest z hz)
    obtain ⟨z,hz⟩ := List.exists_mem_of_ne_nil l (List.ne_nil_of_length_pos pos)
    have prod : volume P (tr.length::tail) = l.length * volume P tail := rfl
    refine ⟨by rw [prod]; exact Nat.mul_pos pos (ind z hz).1, ?_, ?_⟩
    · rw [budget, List.map_cons, List.sum_cons]
      congr 1
      calc
        _ = avg l (fun _ => (tail.map P.eps).sum) :=
          congrArg (fun xs : List Rat => xs.sum / l.length)
            (List.map_congr_left fun x hx => (ind x hx).2.1)
        _ = _ := avg_const pos _
    · rw [prob, avg, prod, Rat.natCast_mul, ← Rat.mul_assoc,
        Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr pos)),
        Rat.mul_comm, ← rsum_mul, count, cast_sum]
      exact congrArg List.sum (List.map_congr_left fun x hx =>
        (Rat.mul_comm _ _).trans (ind x hx).2.2)

/-- Literal counting on the product of the scheduled alphabets. -/
theorem product_bound (s : P.Sound) (e : Rat) (cap : ∀ i, i < P.r → P.eps i ≤ e)
    (g : SRSGame P [[]] Q) (is : List Nat) (fixed : g.Follows is) :
    (g.count P.won : Rat) / volume P is ≤ (g.count P.escaped : Rat) / volume P is ∧
    (g.count P.escaped : Rat) / volume P is ≤ (is.map P.eps).sum ∧
    (is.map P.eps).sum ≤ (Q : Rat)*e := by
  obtain ⟨pos,eq,win⟩ := g.tape_count P.won is fixed
  have esc := (g.tape_count P.escaped is fixed).2.2
  have ne := Rat.ne_of_gt (Rat.natCast_pos.mpr pos)
  rw [← win, ← esc, ← eq, Rat.mul_div_cancel ne, Rat.mul_div_cancel ne]
  exact rbr_implies_adaptive_state_restoration_soundness s e cap g

end SRSGame

/-! Exact enumerators for the three public alphabets. -/

private theorem sum_flat (xs : List α) (g : α → List β) (f : β → Nat) :
    ((xs.flatMap g).map f).sum = (xs.map fun x => ((g x).map f).sum).sum := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => simp only [List.flatMap_cons, List.map_append, List.sum_append,
      List.map_cons, List.sum_cons, ih]

private theorem list_sum (xs : List Nat) : xs.sum = listSumNat xs := by
  induction xs <;> simp_all [listSumNat]

def vectors (S : List Int) : Nat → List Vec
  | 0 => [fun _ => 0]
  | k+1 => S.flatMap fun x => (vectors S k).map fun v => updateAt v k x

def matrices (S : List Int) (k : Nat) : Nat → List Mat
  | 0 => [fun _ _ => 0]
  | t+1 => (vectors S k).flatMap fun v => (matrices S k t).map fun A => updateCol A t v

private theorem vec_sum (S : List Int) (k : Nat) (f : Vec → Nat) :
    ((vectors S k).map f).sum = sumOverVec S k f := by
  induction k generalizing f with
  | zero => simp [vectors, sumOverVec]
  | succ k ih =>
    simp only [vectors, sum_flat, List.map_map, Function.comp_def, ih, sumOverVec]
    exact list_sum _

private theorem mat_sum (S : List Int) (k t : Nat) (f : Mat → Nat) :
    ((matrices S k t).map f).sum = sumOverMat S k t f := by
  induction t generalizing f with
  | zero => simp [matrices, sumOverMat]
  | succ t ih => simp only [matrices, sum_flat, List.map_map, Function.comp_def, ih,
      vec_sum, sumOverMat]

private theorem count_map (l : List α) (f : α → Bool) :
    (l.filter f).length = (l.map fun x => if f x then 1 else 0).sum := by
  induction l with
  | nil => rfl
  | cons x l ih => cases e : f x <;> simp [e, ih, Nat.add_comm]

private theorem matrix_count (S : List Int) (k t : Nat) (f : Mat → Bool) :
    ((matrices S k t).filter f).length =
      sumOverMat S k t (fun A => if f A then 1 else 0) := by
  rw [count_map, mat_sum]

private theorem matrix_size (S : List Int) (k t : Nat) :
    (matrices S k t).length = S.length ^ (k*t) := by
  have ones : ∀ l : List Mat, (l.map fun _ => 1).sum = l.length := by
    intro l
    induction l with
    | nil => rfl
    | cons _ _ ih => simp [ih, Nat.add_comm]
  rw [← ones, mat_sum, sumOverMat_total]

def bin : List Int := [0,-1,1,0]

private theorem row_bin (m : Nat) (f : Vec → Nat) :
    sumOverVec bin m f = sumBin1RowNat m f := by
  induction m generalizing f with
  | zero => rfl
  | succ m ih =>
    rw [sumOverVec]
    simp only [ih]
    change listSumNat ([0,-1,1,0].map _) = _
    simp only [List.map_cons, List.map_nil, listSumNat, Nat.add_zero, sumBin1RowNat,
      Nat.add_assoc]

private theorem mat_bin (m r : Nat) (f : Mat → Nat) :
    sumOverMat bin m r f = sumBin1MatNat m r f := by
  induction r generalizing f with
  | zero => rfl
  | succ r ih =>
    simp only [sumOverMat, row_bin, ih, sumBin1MatNat]
    rfl

private theorem no_hits (l : List α) (f : α → Bool) (h : ∀ x, f x = false) :
    (l.filter f).length = 0 := by
  induction l with
  | nil => rfl
  | cons x l ih => simp [h x, ih]

private theorem filter_mono (l : List α) {f g : α → Bool} (h : ∀ a, f a → g a) :
    (l.filter f).length ≤ (l.filter g).length := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons x l ih =>
    have hx := h x
    cases a : f x <;> cases b : g x <;> simp [a,b] at hx ⊢ <;> omega

private theorem filter_or (l : List α) (f g : α → Bool) :
    (l.filter fun a => f a || g a).length ≤ (l.filter f).length + (l.filter g).length := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons x l ih =>
    cases a : f x <;> cases b : g x <;> simp [a,b] <;> omega

def box (B : Nat) := (List.range (2*B+1)).map fun (i : Nat) => (i : Int) - B

private theorem box_nd (B : Nat) : (box B).Nodup := by
  apply List.pairwise_map.mpr
  exact (List.nodup_range (n := 2*B+1)).imp fun {i j} ne eq => ne (by omega)

private theorem pair_nd {γ : Type} {s : List α} {t : List β} (hs : s.Nodup) (ht : t.Nodup)
    (f : α → β → γ) (inj : ∀ a b x y, f a x = f b y → a = b ∧ x = y) :
    (s.flatMap fun a => t.map (f a)).Nodup := by
  apply List.pairwise_flatMap.mpr
  constructor
  · intro a _
    exact List.pairwise_map.mpr (ht.imp fun ne eq => ne (inj a a _ _ eq).2)
  · apply hs.imp
    intro a b ne x hx y hy eq
    obtain ⟨u,_,rfl⟩ := List.mem_map.mp hx
    obtain ⟨v,_,rfl⟩ := List.mem_map.mp hy
    exact ne (inj a b u v eq).1

def fieldCoins : List Fp3 :=
  (List.finRange p).flatMap fun a =>
    ((List.finRange p).flatMap fun b => (List.finRange p).map (Prod.mk b)).map
      fun bc => ⟨a,bc.1,bc.2⟩

private theorem nat_sum_const (l : List α) (k : Nat) :
    (l.map fun _ => k).sum = l.length * k := by
  induction l with
  | nil => simp
  | cons _ _ ih => simp [ih, Nat.succ_mul, Nat.add_comm]

theorem fieldCoins_spec : fieldCoins.Nodup ∧ fieldCoins.length = p^3 := by
  constructor
  · have h := pair_nd (List.nodup_finRange p)
      (pair_nd (List.nodup_finRange p) (List.nodup_finRange p) Prod.mk
        (fun _ _ _ _ eq => Prod.mk.inj eq))
      (fun a bc => Fp3.mk a bc.1 bc.2)
      (fun _ _ _ _ eq => ⟨(Fp3.mk.inj eq).1,Prod.ext (Fp3.mk.inj eq).2.1 (Fp3.mk.inj eq).2.2⟩)
    exact h
  · simp [fieldCoins, List.length_flatMap, nat_sum_const, Nat.pow_succ, Nat.mul_assoc]


/-! A pinned opening has one reduced rational column z/d per commitment.
In the integral case z is the witness itself. The affine map includes
per-column public offsets, as in the per-column leaf verifier. -/

structure Anchor where
  gp : GramParams
  m : Nat
  hops : List Nat
  z : Mat
  den : Nat → Nat
  L : Mat
  offset : Mat
  nPub : Nat
  L_pub : Mat
  pubTarget : Mat

namespace Anchor

def B (a : Anchor) := a.gp.bAlpha.toNat
def V (a : Anchor) (i : Nat) := perColAffineWire a.gp.M a.L a.offset i (a.z i)
def D (a : Anchor) (G : Mat) : Mat := fun i j => ip (2^a.m) (a.V i) (a.V j) - G i j
def linear (a : Anchor) (G : Mat) : Vec := fun i => sumR (2^a.m) (a.V i) - G i i
def integral (a : Anchor) := (List.range a.gp.K).all fun i => decide (a.den i = 1)

def Pinned (a : Anchor) : Prop :=
  3 ≤ a.gp.q ∧ a.gp.q % 2 = 1 ∧ 0 ≤ a.gp.bProj ∧ 0 ≤ bCol a.gp ∧
  2 * 254 * a.gp.bProj + 2 * bCol a.gp < (a.gp.q : Int) ∧
  ∀ i, i < a.gp.K → a.den i ≠ 1 →
    2 ≤ a.den i ∧ a.den i ≤ 254 ∧ Nat.gcd (a.den i) a.gp.q = 1 ∧
    ∃ j, j < a.gp.M ∧ (-(2 * bCol a.gp) ≤ a.z i j ∧ a.z i j ≤ 2 * bCol a.gp) ∧
      ¬ ((a.den i : Int) ∣ a.z i j)

def liftColumn (a : Anchor) (i : Nat) : Vec :=
  fun j => ctrMod a.gp.q (modInv (a.den i) a.gp.q * a.z i j)

/-- For a rational opening it is the modular lift that opens the commitment. -/
def canonical (a : Anchor) (i : Nat) :=
  if a.den i = 1 then a.z i else a.liftColumn i

def pass (a : Anchor) (i : Nat) (J : Mat) : Bool :=
  let w := a.liftColumn i
  decide (a.den i ≠ 1) &&
    decide (sq a.gp.nProj (fun r => ctrMod a.gp.q (ip a.gp.M (J r) w)) ≤
      a.gp.bProj * a.gp.bProj)

def clears (a : Anchor) : Nat → Mat → Bool
  | 0, _ => false
  | k+1, J => a.pass k J || a.clears k J

def js (a : Anchor) := matrices bin a.gp.M a.gp.nProj
def alphas (a : Anchor) := matrices (box a.B) a.gp.K a.gp.tau
def binRate (a : Anchor) : Frac := ⟨a.gp.K, 2^a.gp.nProj, Nat.pow_pos (by decide)⟩
def gramRate (a : Anchor) := epsGramExact (2*a.B+1) a.gp.tau

private theorem col_bound (a : Anchor) (pin : a.Pinned) (i : Nat) (hi : i < a.gp.K) :
    (a.js.filter (a.pass i)).length * 2^a.gp.nProj ≤ a.js.length := by
  by_cases unit : a.den i = 1
  · rw [no_hits _ _ (fun J => by simp [pass, unit]), Nat.zero_mul]; exact Nat.zero_le _
  obtain ⟨hq,odd,bp,bc,margin,cols⟩ := pin
  obtain ⟨lo,hi',cop,j,hj,bd,nd⟩ := cols i hi unit
  have h := (bin1_disjoint_coset_fractional_clearing a.gp.q a.gp.nProj a.gp.M
    (a.den i) j 254 a.gp.bProj (bCol a.gp) (a.z i) hq odd lo (by omega) cop hj
    bp bc bd nd margin).2.2.1.2
  have pos : 0 < 4^(a.gp.nProj*a.gp.M) := Nat.pow_pos (by decide)
  simp only [Frac.ofDiv, pos, ↓reduceDIte, Frac.twoNeg, Frac.le_def, Nat.one_mul,
    countBin1MatPassV1] at h
  rw [js, matrix_count, mat_bin, matrix_size, Nat.mul_comm a.gp.M]
  simp only [pass, decide_eq_true unit, Bool.true_and, show bin.length = 4 from rfl]
  exact h

/-- Any V1 projection consistent modulo q with a fractional column
triggers the counted event. The prover may choose Y after seeing J. -/
theorem projection_clears (a : Anchor) (pin : a.Pinned) (J : Mat)
    (i : Nat) (hi : i < a.gp.K) (frac : a.den i ≠ 1)
    (Y : Vec) (short : sq a.gp.nProj Y ≤ a.gp.bProj * a.gp.bProj)
    (link : ∀ r, r < a.gp.nProj →
      ip a.gp.M (J r) (a.liftColumn i) % (a.gp.q : Int) = Y r % (a.gp.q : Int)) :
    a.clears a.gp.K J := by
  obtain ⟨hq,odd,bp,bc,margin,cols⟩ := pin
  obtain ⟨lo,hi',cop,j,hj,bd,nd⟩ := cols i hi frac
  have h := (bin1_disjoint_coset_fractional_clearing a.gp.q a.gp.nProj a.gp.M
    (a.den i) j 254 a.gp.bProj (bCol a.gp) (a.z i) hq odd lo (by omega) cop hj
    bp bc bd nd margin).2.2.2 J Y short link
  have good : a.pass i J := Bool.and_eq_true_iff.mpr ⟨decide_eq_true frac, decide_eq_true h⟩
  suffices ∀ k, i < k → a.clears k J from this _ hi
  intro k
  induction k with
  | zero => omega
  | succ k ih =>
    intro ik
    rw [clears, Bool.or_eq_true]
    by_cases eq : i = k
    · exact .inl (eq ▸ good)
    · exact .inr (ih (by omega))

theorem bin_bound (a : Anchor) (pin : a.Pinned) :
    (a.js.filter (a.clears a.gp.K)).length * a.binRate.den ≤ a.binRate.num * a.js.length := by
  suffices ∀ k, k ≤ a.gp.K →
      (a.js.filter (a.clears k)).length * 2^a.gp.nProj ≤ k * a.js.length from
    this _ (Nat.le_refl _)
  intro k
  induction k with
  | zero => intro _; rw [no_hits a.js (a.clears 0) (fun J => rfl), Nat.zero_mul, Nat.zero_mul]; exact Nat.le_refl _
  | succ k ih =>
    intro hk
    rw [Nat.succ_mul]
    refine Nat.le_trans (Nat.mul_le_mul_right _ (filter_or a.js (a.pass k) (a.clears k))) ?_
    rw [Nat.add_mul, Nat.add_comm]
    exact Nat.add_le_add (ih (Nat.le_of_succ_le hk)) (a.col_bound pin k hk)

open PositiveConeGram.Gates

private theorem bits_of_diag (n : Nat) (v : Vec) (eq : ip n v v = sumR n v) :
    ∀ r, r < n → v r = 0 ∨ v r = 1 := by
  have aux : ∀ k, 0 ≤ sumR k (fun i => boolDefect (v i)) ∧
      (sumR k (fun i => boolDefect (v i)) = 0 → ∀ i, i < k → v i = 0 ∨ v i = 1) := by
    intro k
    induction k with
    | zero => simp [sumR]
    | succ k ih =>
      rw [sumR]
      have nn := boolDefect_nonneg (v k)
      refine ⟨Int.add_nonneg ih.1 nn, fun hz i hi => ?_⟩
      by_cases e : i = k
      · subst i; exact (boolDefect_eq_zero_iff _).mp (by omega)
      · exact ih.2 (by omega) i (by omega)
  apply (aux n).2
  simp only [boolDefect, Int.mul_sub, Int.mul_one, sumR_sub_ext]
  exact Int.sub_eq_zero.mpr eq

def Invalid (a : Anchor) (G : Mat) : Prop :=
  (∃ i, i < a.gp.K ∧ ∃ r, r < 2^a.m ∧ ¬ (a.V i r = 0 ∨ a.V i r = 1)) ∨
  (∃ i, i < a.gp.K ∧ G i i ≠ ip (2^a.m) (a.V i) (a.V i)) ∨
  (∃ i, i < a.gp.K ∧ ∃ j, j < a.gp.K ∧ ip (2^a.m) (a.V i) (a.V j) ≠ G i j)

private theorem discrepancy (a : Anchor) (G : Mat) (h : a.Invalid G) :
    IsNonzeroMat a.gp.K (a.D G) ∨ IsNonzeroVec a.gp.K (a.linear G) := by
  by_cases bad : IsNonzeroMat a.gp.K (a.D G)
  · exact .inl bad
  have eq (i j : Nat) (hi : i < a.gp.K) (hj : j < a.gp.K) :
      ip (2^a.m) (a.V i) (a.V j) = G i j :=
    Int.sub_eq_zero.mp (Classical.byContradiction fun ne => bad ⟨i,hi,j,hj,ne⟩)
  right
  rcases h with ⟨i,hi,r,hr,nb⟩ | ⟨i,hi,ne⟩ | ⟨i,hi,j,hj,ne⟩
  · refine ⟨i,hi,fun hz => nb (bits_of_diag _ _ ?_ r hr)⟩
    exact (eq i i hi hi).trans (Int.sub_eq_zero.mp hz).symm
  · exact False.elim (ne (eq i i hi hi).symm)
  · exact False.elim (ne (eq i j hi hj))

def linearOK (a : Anchor) (G A : Mat) :=
  allRangeBool a.gp.tau fun j => decide (ip a.gp.K (A j) (a.linear G) = 0)

private theorem linear_rate (n t : Nat) (hn : 2 ≤ n) :
    Frac.ofDiv 1 (n^t) ≤ epsGramExact n t := by
  have ht : 0 < n^t := Nat.pow_pos (by omega)
  have hd : 0 < (n-1) * n^(2*t) := Nat.mul_pos (by omega) (Nat.pow_pos (by omega))
  simp only [epsGramExact, Frac.ofDiv, ht, hd, ↓reduceDIte, Frac.le_def, Nat.one_mul]
  rw [Nat.two_mul t, Nat.pow_add, ← Nat.mul_assoc]
  apply Nat.mul_le_mul_right
  calc
    (n-1) * n^t = (n-1) + (n-1) * (n^t-1) := by
      rw [Nat.mul_sub, Nat.mul_one, Nat.add_sub_of_le (Nat.le_mul_of_pos_right _ ht)]
    _ ≤ _ := Nat.add_le_add_left (Nat.mul_le_mul_right _ (by omega)) _

theorem gram_bound (a : Anchor) (hB : 0 < a.B) (ht : 1 ≤ a.gp.tau)
    (G : Mat) (sym : IsSymm a.gp.K G) (bad : a.Invalid G) :
    (a.alphas.filter fun A => a.linearOK G A && gramZeroBool a.gp.K a.gp.tau (a.D G) A).length
      * a.gramRate.den ≤ a.gramRate.num * a.alphas.length := by
  let S := box a.B
  have size : S.length = 2*a.B+1 := by simp [S,box]
  have hn : 2 ≤ S.length := by omega
  have pos : 0 < S.length^(a.gp.K*a.gp.tau) := Nat.pow_pos (by omega)
  have rate : a.gramRate = epsGramExact S.length a.gp.tau := by rw [size]; rfl
  rw [rate, alphas, matrix_size]
  rcases a.discrepancy G bad with nz | nz
  · have sd : IsSymm a.gp.K (a.D G) := by
      intro i j hi hj
      unfold D
      rw [Leaf.Instance.ip_swap _ (a.V i), sym i j hi hj]
    have bound := (gram_zero_prob_theorem_2_1 S (box_nd _) hn _ _ ht _ sd nz).1
    simp only [Frac.ofDiv, pos, ↓reduceDIte, Frac.le_def] at bound
    refine Nat.le_trans (Nat.mul_le_mul_right _ (filter_mono _ (g :=
      gramZeroBool a.gp.K a.gp.tau (a.D G)) (fun _ h => (Bool.and_eq_true_iff.mp h).2))) ?_
    rw [matrix_count]
    exact bound
  · have bound := Frac.le_trans (countMatLinearZero_le S (box_nd _) (by omega)
      a.gp.K a.gp.tau _ nz).2 (linear_rate _ _ hn)
    simp only [Frac.ofDiv, pos, ↓reduceDIte, Frac.le_def] at bound
    refine Nat.le_trans (Nat.mul_le_mul_right _ (filter_mono _ (g := a.linearOK G)
      (fun _ h => (Bool.and_eq_true_iff.mp h).1))) ?_
    rw [matrix_count]
    exact bound
end Anchor


/-! A round stores the difference between the current claim and its true
subcube sum. Allowing the adversary to choose BOTH low-degree polynomials
with that prescribed difference of endpoint sums only enlarges the game.
Thus this also covers authenticated changes of tables between hops. -/

structure Comparison where
  d : Nat
  sent : Fp3 → Fp3
  truth : Fp3 → Fp3
  small : d ≤ 3
  ds : Degree d sent
  dt : Degree d truth

namespace Comparison

def input (u : Comparison) := (u.sent 0 + u.sent 1) - (u.truth 0 + u.truth 1)
def out (u : Comparison) (x : Fp3) := u.sent x - u.truth x

def quad (m : Nat) (q : Quad Fp3) (f g : Nat → Fp3) : Comparison :=
  ⟨2, q.eval, roundTrue m f g, by decide, q.degree, degree_round m f g⟩

theorem quad_link (m : Nat) (q : Quad Fp3) (f g : Nat → Fp3) (x : Fp3) :
    (quad m q f g).input = (q.eval 0 + q.eval 1) - inner (m+1) f g ∧
    (quad m q f g).out x = q.eval x - inner m (restrictBit x f) (restrictBit x g) := by
  unfold quad input
  simp only [round_sum]
  exact ⟨trivial,rfl⟩

theorem roots (u : Comparison) (h : u.input ≠ 0) :
    (fieldCoins.filter fun x => decide (u.out x = 0)).length ≤ u.d := by
  apply roots_le (degree_sub u.ds u.dt) _ (fieldCoins_spec.1.filter _)
  · exact fun x hx => of_decide_eq_true (List.mem_filter.mp hx).2
  · apply Classical.byContradiction
    intro none
    have eq (x : Fp3) : u.sent x - u.truth x = 0 :=
      Classical.byContradiction fun ne => none ⟨x,ne⟩
    apply h
    have h0 := eq 0
    have h1 := eq 1
    unfold input
    grind only

end Comparison

abbrev FM := Nat → Nat → Fp3
abbrev Mix := List Fp3 × List Fp3

def mixers (t : Nat) := (tuples fieldCoins t).flatMap fun x =>
  (tuples fieldCoins t).map (Prod.mk x)

def contract (t : Nat) (E : FM) (b : Mix) :=
  quadFormField t E (fun j => b.1.getD j 0) (fun k => b.2.getD k 0)

def nonzero (t : Nat) (E : FM) :=
  ∃ j, j < t ∧ ∃ k, k < t ∧ E j k ≠ 0

theorem mixer_count (t : Nat) (E : FM) (ne : nonzero t E) :
    ((mixers t).filter fun b => decide (contract t E b = 0)).length * p^3 ≤
      2 * (mixers t).length := by
  have hp : 0 < fieldCoins.length := by rw [fieldCoins_spec.2]; exact Nat.pow_pos (by decide)
  have h := (domain_bilinear_zero_count_le fieldCoins fieldCoins_spec.1 hp t E ne).2
  have ht : 0 < fieldCoins.length^(2*t) := Nat.pow_pos hp
  simp only [Frac.ofDiv, hp, ht, ↓reduceDIte, Frac.le_def] at h
  have size : (mixers t).length = fieldCoins.length^(2*t) := by
    simp only [mixers, List.length_flatMap, List.length_map, nat_sum_const,
      tuples_size, Nat.two_mul, Nat.pow_add]
  rw [size, ← fieldCoins_spec.2]
  simp only [mixers, List.filter_flatMap, List.filter_map, List.length_flatMap, List.length_map,
    Function.comp_def, contract] at *
  exact h

/-- The mixed gap used by the existing leaf verifier, with signs fixed. -/
theorem leaf_gap (d : Leaf.PerColInstance) (b : Mix) :
    contract d.τ d.embedMat b =
      inner d.m (d.tableFp3 fun i => b.1.getD i 0) (d.tableFp3 fun i => b.2.getD i 0) -
        d.claimFp3 (fun i => b.1.getD i 0) (fun i => b.2.getD i 0) :=
  d.contraction_identity_Fp3 _ _

/-- A field discrepancy is carried through the cascade. A folded matrix can
instead be challenged by a fresh pair of field mixers. -/
inductive Residual where
  | reject
  | gap (v : Fp3)
  | folded (E : FM)

open Classical in
noncomputable def Residual.doom (t : Nat) : Residual → Bool
  | .reject => true
  | .gap v => decide (v ≠ 0)
  | .folded E => decide (nonzero t E)

structure Message where
  G : Mat
  mix : Mix
  poly : Comparison

inductive Coin where
  | mat (A : Mat)
  | pair (b : Mix)
  | point (x : Fp3)

inductive Stage where
  | projection
  | alpha
  | mixing
  | check

def scRate : Frac := ⟨3,p^3,Nat.pow_pos (by decide)⟩

namespace Anchor

/-- The optional extra coin is necessary when a random contraction is
performed. Omitting it conditions the game on faithful contraction. -/
def schedule (fresh : Bool) : Nat → Stage
  | 0 => .projection
  | 1 => .alpha
  | 2 => if fresh then .mixing else .check
  | _+3 => .check

def coins (a : Anchor) : Stage → List Coin
  | .projection => a.js.map Coin.mat
  | .alpha => a.alphas.map Coin.mat
  | .mixing => (mixers a.gp.tau).map Coin.pair
  | .check => fieldCoins.map Coin.point

def rate (a : Anchor) : Stage → Frac
  | .projection => a.binRate
  | .alpha => a.gramRate
  | .mixing => ⟨2,p^3,Nat.pow_pos (by decide)⟩
  | .check => scRate

def foldedField (a : Anchor) (G A : Mat) : FM :=
  fun j k => Leaf.embed (quadForm a.gp.K (a.D G) (A j) (A k))

/-- The pinned columns share the public linear forms. Targets may vary
by column. The same challenge folds the wires and all public ports. -/
def leaf (a : Anchor) (G A : Mat) : Leaf.PerColInstance where
  M := a.gp.M
  K := a.gp.K
  τ := a.gp.tau
  m := a.m
  nPub := a.nPub
  L := a.L
  c_col := a.offset
  L_pub := a.L_pub
  pubTarget := a.pubTarget
  α := fun i j => A j i
  Z := fun j => Leaf.mix a.gp.K a.z (A j)
  G := G

theorem leaf_wires (a : Anchor) (G A : Mat) (j : Nat) :
    (a.leaf G A).V j = Leaf.mix a.gp.K a.V (A j) := by
  funext r
  simp only [leaf, Leaf.PerColInstance.V, foldedPerColAffineWire, Leaf.mix_ip]
  rw [← sumR_add_ext]
  apply sumR_congr_ext
  intro i _
  exact (Int.add_mul _ _ _).symm

theorem leaf_residual (a : Anchor) (G A : Mat) (j k : Nat) :
    (a.leaf G A).residual j k = quadForm a.gp.K (a.D G) (A j) (A k) := by
  rw [Leaf.PerColInstance.residual,leaf_wires,leaf_wires, Leaf.Instance.ip_swap,Leaf.mix_ip]
  simp only [leaf, Leaf.PerColInstance.target, D, quadForm, matVec]
  rw [← sumR_sub_ext]
  apply sumR_congr_ext
  intro i _
  rw [Leaf.Instance.ip_swap,Leaf.mix_ip, sumR_mul_left_ext]
  simp only [Int.sub_mul,sumR_sub_ext]
  grind only

theorem leaf_field (a : Anchor) (G A : Mat) :
    (a.leaf G A).embedMat = a.foldedField G A := by
  funext j k
  exact congrArg Leaf.embed (a.leaf_residual G A j k)

def NoWrap (a : Anchor) (G A : Mat) : Prop :=
  ∀ j, j < a.gp.tau → ∀ k, k < a.gp.tau →
    2 * ((a.leaf G A).residual j k).natAbs < p

theorem noWrap_of_bounds (a : Anchor) (G A : Mat) (bV bG : Nat)
    (hv : ∀ j, j < a.gp.tau → ∀ i, i < 2^a.m → ((a.leaf G A).V j i).natAbs ≤ bV)
    (hg : ∀ i, i < a.gp.K → ∀ j, j < a.gp.K → (G i j).natAbs ≤ bG)
    (ha : ∀ i, i < a.gp.K → ∀ j, j < a.gp.tau → (A j i).natAbs ≤ a.B)
    (lim : 2 * (a.leaf G A).residualEntryBound bV bG a.B < p) : a.NoWrap G A :=
  fun j hj k hk => Nat.lt_of_le_of_lt (Nat.mul_le_mul_left 2
    ((a.leaf G A).residual_entry_bound_of_V2_V3 bV bG a.B hv hg ha j hj k hk)) lim

private theorem all_true (n : Nat) (f : Nat → Bool) (h : ∀ i, i < n → f i) :
    allRangeBool n f := by
  induction n with
  | zero => rfl
  | succ n ih =>
    exact Bool.and_eq_true_iff.mpr
      ⟨ih fun i hi => h i (Nat.lt_succ_of_lt hi),h n (Nat.lt_succ_self _)⟩

theorem lift_fold (a : Anchor) (G A : Mat) (safe : a.NoWrap G A)
    (zero : ¬ nonzero a.gp.tau (a.foldedField G A)) :
    gramZeroBool a.gp.K a.gp.tau (a.D G) A := by
  apply all_true
  intro j hj
  apply all_true
  intro k hk
  have eq : a.foldedField G A j k = 0 :=
    Classical.byContradiction fun ne => zero ⟨j,hj,k,hk,ne⟩
  rw [← a.leaf_field G A] at eq
  exact decide_eq_true ((a.leaf_residual G A j k).symm.trans
    (Leaf.mod_p_lift _ (safe j hj k hk) eq))

theorem v6_linear (a : Anchor) (G A : Mat) (h : (a.leaf G A).checkV6AndPorts) :
    a.linearOK G A := by
  have v6 := allBelow_iff.mp (Bool.and_eq_true_iff.mp h).1
  apply all_true
  intro j hj
  have eq : sumR (2^a.m) ((a.leaf G A).V j) = sumR a.gp.K (fun i => G i i * A j i) :=
    of_decide_eq_true (v6 j hj)
  have mix := Leaf.mix_ip (2^a.m) a.gp.K (fun _ => 1) a.V (A j)
  simp only [ip,Int.one_mul] at mix
  rw [a.leaf_wires,mix] at eq
  apply decide_eq_true
  rw [Leaf.Instance.ip_swap]
  simp only [ip,linear,Int.sub_mul,sumR_sub_ext,eq,Int.sub_self]

def portError (a : Anchor) (r : Nat) : Vec :=
  fun i => ip a.gp.M (a.L_pub r) (a.z i) - a.pubTarget i r

def BadPorts (a : Anchor) := ∃ r, r < a.nPub ∧ IsNonzeroVec a.gp.K (a.portError r)

theorem v8_linear (a : Anchor) (G A : Mat) (h : (a.leaf G A).checkV6AndPorts)
    (r : Nat) (hr : r < a.nPub) :
    allRangeBool a.gp.tau fun j => decide (ip a.gp.K (A j) (a.portError r) = 0) := by
  have ports := allBelow_iff.mp (Bool.and_eq_true_iff.mp h).2
  apply all_true
  intro j hj
  have eq : ip a.gp.M (a.L_pub r) (Leaf.mix a.gp.K a.z (A j)) =
      sumR a.gp.K (fun i => a.pubTarget i r * A j i) :=
    of_decide_eq_true (allBelow_iff.mp (ports r hr) j hj)
  rw [Leaf.mix_ip] at eq
  apply decide_eq_true
  rw [Leaf.Instance.ip_swap]
  simp only [ip, portError, Int.sub_mul, sumR_sub_ext, Int.sub_eq_zero]
  exact eq

/-- Select one bad row before drawing A. All columns must annihilate that
row, so the rate is independent of the number of public ports. -/
theorem port_bound (a : Anchor) (hB : 0 < a.B) (G : Mat) (bad : a.BadPorts) :
    (a.alphas.filter fun A => (a.leaf G A).checkV6AndPorts).length *
      a.gramRate.den ≤ a.gramRate.num * a.alphas.length := by
  obtain ⟨r,hr,nz⟩ := bad
  let S := box a.B
  have size : S.length = 2*a.B+1 := by simp [S,box]
  have hn : 2 ≤ S.length := by omega
  have pos : 0 < S.length^(a.gp.K*a.gp.tau) := Nat.pow_pos (by omega)
  have rate : a.gramRate = epsGramExact S.length a.gp.tau := by rw [size]; rfl
  have bound := Frac.le_trans (countMatLinearZero_le S (box_nd _) (by omega)
      a.gp.K a.gp.tau _ nz).2 (linear_rate _ _ hn)
  simp only [Frac.ofDiv, pos, ↓reduceDIte, Frac.le_def] at bound
  rw [rate, alphas, matrix_size]
  refine Nat.le_trans (Nat.mul_le_mul_right _ (filter_mono _ (g := fun A =>
    allRangeBool a.gp.tau fun j => decide (ip a.gp.K (A j) (a.portError r) = 0))
    (fun A h => a.v8_linear G A h r hr))) ?_
  rw [matrix_count]
  exact bound

open Classical in
/-- This check restricts the experiment to the no-wrap and opening
consistency event. In the short schedule the mixer must also preserve
nonzero residuals. In the long schedule the mixer is priced separately. -/
noncomputable def foldStep (a : Anchor) (fresh : Bool) (m : Message) (A : Mat) : Residual :=
  let E := a.foldedField m.G A
  if a.integral ∧ IsSymm a.gp.K m.G ∧ (a.leaf m.G A).checkV6AndPorts ∧ a.NoWrap m.G A then
    if fresh then .folded E
    else
      let δ := contract a.gp.tau E m.mix
      if ¬ nonzero a.gp.tau E ∨ δ ≠ 0 then .gap (-δ) else .reject
  else .reject

noncomputable def step (a : Anchor) (fresh : Bool) :
    Stage → Residual → Message → Coin → Residual
  | .projection, _, _, .mat J =>
      if a.integral then .gap 1 else if a.clears a.gp.K J then .gap 0 else .reject
  | .alpha, .gap v, m, .mat A =>
      if a.integral then a.foldStep fresh m A else .gap v
  | .mixing, .gap v, _, .pair _ => .gap v
  | .mixing, .folded E, _, .pair b => .gap (-contract a.gp.tau E b)
  | .check, .gap v, m, .point x =>
      if m.poly.input = v then .gap (m.poly.out x) else .reject
  | _, _, _, _ => .reject


def FalseOpening (a : Anchor) : Prop :=
  a.integral → (∃ i, i < a.gp.K ∧ ∃ r, r < 2^a.m ∧ ¬ (a.V i r = 0 ∨ a.V i r = 1)) ∨ a.BadPorts

private theorem fold_escape (a : Anchor) (fresh : Bool) (m : Message) (A : Mat)
    (h : (a.foldStep fresh m A).doom a.gp.tau = false) :
    (a.leaf m.G A).checkV6AndPorts ∧
    (a.linearOK m.G A && gramZeroBool a.gp.K a.gp.tau (a.D m.G) A) = true := by
  classical
  simp only [foldStep] at h
  split at h
  next hv =>
    refine ⟨hv.2.2.1, Bool.and_eq_true_iff.mpr ⟨a.v6_linear _ _ hv.2.2.1,?_⟩⟩
    apply a.lift_fold _ _ hv.2.2.2
    split at h
    · simpa [Residual.doom] using h
    · split at h
      next ok =>
        apply ok.resolve_right
        simp [Residual.doom] at h
        intro ne
        exact ne (by grind only)
      next => contradiction
  next => contradiction

private theorem coin_pos (a : Anchor) (s : Stage) : 0 < (a.coins s).length := by
  have hp : 0 < fieldCoins.length := by rw [fieldCoins_spec.2]; exact Nat.pow_pos (by decide)
  cases s with
  | projection => rw [coins, List.length_map, js, matrix_size]; exact Nat.pow_pos (by decide)
  | alpha =>
    rw [coins, List.length_map, alphas, matrix_size]
    exact Nat.pow_pos (by simp [box])
  | mixing =>
    simp only [coins, List.length_map, mixers, List.length_flatMap, nat_sum_const, tuples_size]
    exact Nat.mul_pos (Nat.pow_pos hp) (Nat.pow_pos hp)
  | check => simpa [coins] using hp

private theorem map_count (xs : List α) (enc : α → Coin) (f : Coin → Bool) :
    ((xs.map enc).filter f).length = (xs.filter fun x => f (enc x)).length := by
  rw [List.filter_map, List.length_map]; rfl

theorem check_count (a : Anchor) (fresh : Bool) (u : Residual) (m : Message)
    (hd : u.doom a.gp.tau) (l : List Fp3)
    (roots : m.poly.input ≠ 0 →
      (l.filter fun x => decide (m.poly.out x = 0)).length ≤ m.poly.d) :
    (l.filter fun x => !(a.step fresh .check u m (.point x)).doom a.gp.tau).length ≤ 3 := by
  cases u with
  | gap v =>
    by_cases he : m.poly.input = v
    · have ne : m.poly.input ≠ 0 := by rw [he]; simpa [Residual.doom] using hd
      refine Nat.le_trans (filter_mono _ ?_) (Nat.le_trans (roots ne) m.poly.small)
      intro x hx
      simpa [step, he, Residual.doom] using hx
    · refine Nat.le_trans (Nat.le_of_eq (no_hits _ _ ?_)) (Nat.zero_le _)
      intro x
      simp [step, he, Residual.doom]
  | _ =>
    refine Nat.le_trans (Nat.le_of_eq (no_hits _ _ ?_)) (Nat.zero_le _)
    intro x
    simp [step, Residual.doom]

private theorem sparse (a : Anchor) (pin : a.Pinned) (hB : 0 < a.B)
    (ht : 1 ≤ a.gp.tau) (bad : a.FalseOpening) (fresh : Bool) (s : Stage)
    (u : Residual) (m : Message) (hd : u.doom a.gp.tau) :
    ((a.coins s).filter fun c => !(a.step fresh s u m c).doom a.gp.tau).length *
      (a.rate s).den ≤ (a.rate s).num * (a.coins s).length := by
  classical
  cases s <;> rw [coins, map_count, List.length_map, rate]
  · refine Nat.le_trans (Nat.mul_le_mul_right _ (filter_mono _ ?_)) (a.bin_bound pin)
    intro J
    have h1 : (1 : Fp3) ≠ 0 := Domain.distinct
    by_cases ok : a.clears a.gp.K J
    · exact fun _ => ok
    · cases h : a.integral <;> simp [step, h, ok, Residual.doom, h1]
  · cases u with
    | gap v =>
      by_cases hi : a.integral
      · by_cases sym : IsSymm a.gp.K m.G
        · rcases bad hi with wires | ports
          · refine Nat.le_trans (Nat.mul_le_mul_right _ (filter_mono _ ?_))
              (a.gram_bound hB ht m.G sym (.inl wires))
            intro A h
            rw [step, ite_eq_left hi, Bool.not_eq_true'] at h
            exact (a.fold_escape fresh m A h).2
          · refine Nat.le_trans (Nat.mul_le_mul_right _ (filter_mono _ ?_))
              (a.port_bound hB m.G ports)
            intro A h
            rw [step, ite_eq_left hi, Bool.not_eq_true'] at h
            exact (a.fold_escape fresh m A h).1
        · apply Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_of_eq (no_hits _ _ ?_)))
          · simp
          intro A
          simp [step, hi, foldStep, sym, Residual.doom]
      · simp only [step, ite_eq_right hi, hd, Bool.not_true]
        rw [no_hits _ (fun _ => false) (fun _ => rfl)]
        simp
    | _ =>
      simp only [step, Residual.doom, Bool.not_true]
      rw [no_hits _ (fun _ => false) (fun _ => rfl)]
      simp
  · cases u with
    | folded E =>
      have ne : nonzero a.gp.tau E := by simpa [Residual.doom] using hd
      refine Nat.le_trans (Nat.mul_le_mul_right _ (filter_mono _ ?_)) (mixer_count _ E ne)
      intro b hb
      simp [step,Residual.doom] at hb
      exact decide_eq_true (by grind only)
    | gap v =>
      simp only [step, hd, Bool.not_true]
      rw [no_hits _ (fun _ => false) (fun _ => rfl)]
      simp
    | reject =>
      simp only [step, Residual.doom, Bool.not_true]
      rw [no_hits _ (fun _ => false) (fun _ => rfl)]
      simp
  · rw [fieldCoins_spec.2]
    exact Nat.mul_le_mul_right _ (a.check_count fresh u m hd fieldCoins m.poly.roots)

theorem challenge_support (a : Anchor) (s : Stage) (c : Coin) (h : c ∈ a.coins s) :
    match c with
    | .mat A => (s = .projection ∧ A ∈ a.js) ∨ (s = .alpha ∧ A ∈ a.alphas)
    | .pair b => s = .mixing ∧ b ∈ mixers a.gp.tau
    | .point x => s = .check ∧ x ∈ fieldCoins := by
  cases s <;> obtain ⟨z,hz,rfl⟩ := List.mem_map.mp h <;> simp [hz]

theorem affine_bits (a : Anchor) (G : Mat) (i : Nat)
    (diag : a.D G i i = 0) (lin : a.linear G i = 0) :
    ∀ r, r < 2^a.m →
      let x := ip a.gp.M (a.L r) (a.z i) + a.offset i r
      x = 0 ∨ x = 1 :=
  bits_of_diag _ (a.V i) ((Int.sub_eq_zero.mp diag).trans (Int.sub_eq_zero.mp lin).symm)

noncomputable def state (a : Anchor) (fresh : Bool) : List (Message × Coin) → Residual
  | [] => .gap 1
  | (m,c)::tr => a.step fresh (schedule fresh tr.length) (a.state fresh tr) m c

def rounds (a : Anchor) (fresh : Bool) := 2 + a.m + a.hops.sum + fresh.toNat

noncomputable def protocol (a : Anchor) (fresh : Bool) : RBRProtocol where
  Msg := Message
  Ch := Coin
  r := a.rounds fresh
  coins i := a.coins (schedule fresh i)
  positive _ _ := a.coin_pos _
  doomed tr := (a.state fresh tr).doom a.gp.tau
  accept tr := match a.state fresh tr with
    | .gap v => decide (v = 0)
    | _ => false
  badCount i :=
    let s := schedule fresh i
    (a.rate s).num * (a.coins s).length / (a.rate s).den

/-- Compile the prefix-only polynomial strategy to a newest-first path.
Only the comparison polynomial changes at each step. -/
def extend (msg : Message) (tr : List (Message × Coin)) (strat : Strategy Fp3)
    (f g : Nat → Fp3) : List Fp3 → List (Message × Coin)
  | [] => tr
  | x::xs =>
    let u := Comparison.quad xs.length (strat []) f g
    extend msg (({msg with poly := u},.point x)::tr)
      (afterRound strat x) (restrictBit x f) (restrictBit x g) xs

theorem passes_path (a : Anchor) (msg : Message) (tr : List (Message × Coin))
    (strat : Strategy Fp3) (f g : Nat → Fp3) (c : Fp3) (rs : List Fp3)
    (phase : 3 ≤ tr.length)
    (link : a.state true tr = .gap (c - inner rs.length f g))
    (ok : passes c strat f g rs) :
    let path := extend msg tr strat f g rs
    path.length = tr.length + rs.length ∧ a.state true path = .gap 0 := by
  induction rs generalizing tr strat f g c with
  | nil =>
    simp only [passes,verifyQuadSumcheck,mle] at ok
    simp only [List.length_nil,inner,Nat.pow_zero,total] at link
    refine ⟨rfl,?_⟩
    rw [extend,link]
    exact congrArg Residual.gap (by grind only)
  | cons x xs ih =>
    let u := Comparison.quad xs.length (strat []) f g
    let tr' := ({msg with poly := u}, Coin.point x)::tr
    obtain ⟨check,rest⟩ := Bool.and_eq_true_iff.mp ok
    have input : u.input = c - inner (xs.length+1) f g :=
      (Comparison.quad_link xs.length (strat []) f g x).1.trans
        (congrArg (· - inner (xs.length+1) f g) (of_decide_eq_true check))
    have stage : schedule true tr.length = .check := by
      obtain ⟨n,hn⟩ := Nat.exists_eq_add_of_le phase
      rw [hn,Nat.add_comm]; rfl
    have next : a.state true tr' =
        .gap ((strat []).eval x - inner xs.length (restrictBit x f) (restrictBit x g)) := by
      unfold tr'
      rw [state,stage,link,List.length_cons,step]
      exact ite_eq_left input
    obtain ⟨sz,endState⟩ := ih tr' (afterRound strat x) (restrictBit x f) (restrictBit x g)
      ((strat []).eval x) (Nat.le_succ_of_le phase) next rest
    refine ⟨sz.trans ?_,endState⟩
    simp only [tr',List.length_cons]; omega

/-- Direct embedding of the per-column verifier on the pinned fold. The
fresh mixer is drawn after the Gram challenge. This lemma stops at the
leaf boundary, allowing further authenticated stages to follow. -/
theorem leaf_path (a : Anchor) (J A : Mat) (msg : Message) (b : Mix)
    (strat : Strategy Fp3) (rs : List Fp3) (len : rs.length = a.m)
    (integers : a.integral) (sym : IsSymm a.gp.K msg.G) (nw : a.NoWrap msg.G A)
    (ok : (a.leaf msg.G A).verifyFp3 (fun i => b.1.getD i 0) (fun i => b.2.getD i 0) strat rs) :
    let d := a.leaf msg.G A
    let tr := [(msg,Coin.pair b),(msg,Coin.mat A),(msg,Coin.mat J)]
    let path := extend msg tr strat (d.tableFp3 fun i => b.1.getD i 0)
      (d.tableFp3 fun i => b.2.getD i 0) rs
    path.length = 3 + a.m ∧ a.state true path = .gap 0 := by
  intro d tr path
  let lam := fun i => b.1.getD i 0
  let mu := fun i => b.2.getD i 0
  obtain ⟨v6,sc⟩ := Bool.and_eq_true_iff.mp ok
  have pass : passes (d.claimFp3 lam mu) strat (d.tableFp3 lam) (d.tableFp3 mu) rs := by
    rw [passes,d.terminalFp3,d.terminalFp3]
    exact sc
  have head : a.state true tr = .gap
      (d.claimFp3 lam mu - inner rs.length (d.tableFp3 lam) (d.tableFp3 mu)) := by
    have folded : a.foldStep true msg A = .folded (a.foldedField msg.G A) := by
      simp only [foldStep,integers,sym,v6,nw,and_self,↓reduceIte]
    have initial : a.state true [(msg,Coin.mat J)] = .gap 1 := by
      rw [state]; exact ite_eq_left integers
    have second : a.state true [(msg,Coin.mat A),(msg,Coin.mat J)] =
        .folded (a.foldedField msg.G A) := by
      rw [state,initial]
      exact (ite_eq_left integers).trans folded
    unfold tr
    rw [state,second]
    change Residual.gap (-contract a.gp.tau (a.foldedField msg.G A) b) = _
    rw [← a.leaf_field, len]
    have con : contract a.gp.tau d.embedMat b =
        inner a.m (d.tableFp3 lam) (d.tableFp3 mu) - d.claimFp3 lam mu := leaf_gap d b
    rw [con]
    exact congrArg Residual.gap (by grind only)
  obtain ⟨sz,done⟩ := a.passes_path msg tr strat _ _ _ rs (Nat.le_refl _) head pass
  rw [len] at sz
  exact ⟨sz,done⟩

theorem check_rounds (a : Anchor) (fresh : Bool) (i : Nat)
    (hi : i < a.m + a.hops.sum) :
    let j := 2 + fresh.toNat + i
    j < (a.protocol fresh).r ∧ schedule fresh j = .check := by
  dsimp only [protocol, rounds]
  constructor
  · omega
  · cases fresh <;> cases i <;> simp [schedule, Nat.add_comm, Nat.add_assoc]

theorem sound (a : Anchor) (pin : a.Pinned) (hB : 0 < a.B)
    (ht : 1 ≤ a.gp.tau) (bad : a.FalseOpening) (fresh : Bool) :
    (a.protocol fresh).Sound := by
  constructor
  · exact decide_eq_true (Domain.distinct (F := Fp3))
  · intro tr _ h
    simp only [RBRProtocol.Doomed, protocol] at h ⊢
    generalize a.state fresh tr = u at h ⊢
    cases u <;> simp [Residual.doom] at h ⊢
    exact h
  · intro tr m _ hd
    let s := schedule fresh tr.length
    exact (Nat.le_div_iff_mul_le (a.rate s).pos).mpr
      (a.sparse pin hB ht bad fresh s (a.state fresh tr) m hd)

def larger (x y : Rat) := if x ≤ y then y else x

private theorem left (x y : Rat) : x ≤ larger x y := by
  unfold larger; split
  · assumption
  · exact Rat.le_refl

private theorem right (x y : Rat) : y ≤ larger x y := by
  unfold larger; split
  · exact Rat.le_refl
  · exact (Rat.le_total (a := x) (b := y)).resolve_left (by assumption)

def maxRate (a : Anchor) :=
  larger (value a.binRate) (larger (value a.gramRate) (value scRate))

theorem eps_rate (a : Anchor) (fresh : Bool) (i : Nat) :
    (a.protocol fresh).eps i ≤ value (a.rate (schedule fresh i)) := by
  let s := schedule fresh i
  let r := a.rate s
  let n := (a.coins s).length
  exact value_mono (a := ⟨r.num * n / r.den, n, a.coin_pos s⟩) (b := r)
    (Nat.div_mul_le_self _ _)

theorem cap (a : Anchor) (fresh : Bool) (i : Nat) :
    (a.protocol fresh).eps i ≤ a.maxRate := by
  refine Rat.le_trans (a.eps_rate fresh i) ?_
  cases schedule fresh i with
  | projection => exact left _ _
  | alpha => exact Rat.le_trans (left _ _) (right _ _)
  | mixing =>
    have h : a.rate .mixing ≤ scRate := Nat.mul_le_mul_right (p^3) (show 2 ≤ 3 by decide)
    exact Rat.le_trans (value_mono h) (Rat.le_trans (right _ _) (right _ _))
  | check => exact Rat.le_trans (right _ _) (right _ _)

end Anchor

/-- The depth affects the transcript type and legal moves only. A fresh
mixer adds one public-coin round with rate at most the sumcheck envelope. -/
theorem spliff_concrete_rbr_state_function_and_bound
    (a : Anchor) (pin : a.Pinned) (hB : 0 < a.B) (ht : 1 ≤ a.gp.tau)
    (bad : a.FalseOpening) (fresh : Bool) (g : SRSGame (a.protocol fresh) [[]] Q) :
    (a.protocol fresh).Sound ∧
    g.prob (a.protocol fresh).won ≤ g.prob (a.protocol fresh).escaped ∧
    g.prob (a.protocol fresh).escaped ≤ (Q : Rat) * a.maxRate := by
  have s := a.sound pin hB ht bad fresh
  obtain ⟨win,budget,cap⟩ := rbr_implies_adaptive_state_restoration_soundness
    s a.maxRate (fun i _ => a.cap fresh i) g
  exact ⟨s,win,Rat.le_trans budget cap⟩


/-! Finite Hilbert spaces over the Gaussian rationals. -/

namespace Quantum

private theorem sq (x : Rat) : 0 ≤ x * x := by
  rcases Rat.nonneg_total x with h | h
  · exact Rat.mul_nonneg h h
  · simpa only [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg] using Rat.mul_nonneg h h

private theorem swap (l : List α) (xs : List β) (f : α → β → Rat) :
    (l.map fun y => (xs.map (f y)).sum).sum =
    (xs.map fun x => (l.map fun y => f y x).sum).sum := by
  induction xs with
  | nil => simp only [List.map_nil,List.sum_nil,rsum_const,Rat.mul_zero]
  | cons x xs ih => simp only [List.map_cons,List.sum_cons,rsum_add,ih]

private theorem twice (x : Rat) (xs : List β) (f : β → Rat) :
    (2*x) * (xs.map f).sum ≤ (xs.map fun i => f i*f i).sum + xs.length * (x*x) := by
  rw [← rsum_mul, ← rsum_const, ← rsum_add]
  apply rsum_le
  intro i _
  rw [Rat.le_iff_sub_nonneg,
    show f i * f i + x*x - 2*x*f i = (f i-x)*(f i-x) by grind only]
  exact sq _

/-- Discrete Cauchy–Schwarz, including signed amplitudes and the empty sum. -/
theorem cauchy (xs : List β) (f : β → Rat) :
    (xs.map f).sum * (xs.map f).sum ≤
      (xs.length : Rat) * (xs.map fun i => f i*f i).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have h := plus ih (twice (f x) xs f)
    have h' := (Rat.add_le_add_right (c := f x*f x)).mpr h
    simp only [List.map_cons, List.sum_cons, List.length_cons, Rat.natCast_add, Rat.natCast_ofNat]
    grind only

variable {γ W X : Type} {N : Nat}

private theorem flat (xs : List α) (g : α → List β) (f : β → Rat) :
    ((xs.flatMap g).map f).sum = (xs.map fun x => ((g x).map f).sum).sum := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => simp only [List.flatMap_cons, List.map_append, List.sum_append,
      List.map_cons, List.sum_cons, ih]

private theorem sum_nn (l : List α) (f : α → Rat) (h : ∀ x, 0 ≤ f x) :
    0 ≤ (l.map f).sum := by
  simpa only [rsum_const, Rat.mul_zero] using
    rsum_le l (fun _ => 0) f (fun x _ => h x)

private theorem term_le (l : List α) (f : α → Rat) (h : ∀ x, 0 ≤ f x) (x : α) (hx : x ∈ l) :
    f x ≤ (l.map f).sum := by
  induction l with
  | nil => contradiction
  | cons y l ih =>
    rw [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp hx with rfl | hx
    · simpa only [Rat.add_zero] using plus (Rat.le_refl (a := f x)) (sum_nn l f h)
    · simpa only [Rat.zero_add] using plus (h y) (ih hx)

private theorem avg_mul (l : List α) (c : Rat) (f : α → Rat) :
    avg l (fun x => c * f x) = c * avg l f := by
  rw [avg, rsum_mul, avg, Rat.div_def, Rat.div_def, Rat.mul_assoc]

private theorem avg_sum (l : List α) (t : List β) (f : α → β → Rat) :
    avg l (fun x => (t.map (f x)).sum) = (t.map fun y => avg l (fun x => f x y)).sum := by
  induction t with
  | nil => simp [avg, rsum_const, Rat.div_def]
  | cons y t ih => simp only [List.map_cons, List.sum_cons, avg_add, ih]

private theorem avg_swap (l : List α) (t : List β) (f : α → β → Rat) :
    avg l (fun x => avg t (f x)) = avg t (fun y => avg l (fun x => f x y)) := by
  simp only [avg, Rat.div_def, Rat.mul_comm _ (_ : Rat)⁻¹, rsum_mul]
  rw [swap l t f, ← Rat.mul_assoc, Rat.mul_comm _ (_ : Rat)⁻¹, Rat.mul_assoc]

private theorem single [DecidableEq α] (l : List α) (nd : l.Nodup) (x : α) (hx : x ∈ l)
    (c : Rat) : (l.map fun y => if y = x then c else 0).sum = c := by
  induction l with
  | nil => contradiction
  | cons y ys ih =>
    obtain ⟨n,d⟩ := List.nodup_cons.mp nd
    rw [List.map_cons,List.sum_cons]
    by_cases eq : y = x
    · subst y
      rw [ite_eq_left rfl, List.map_congr_left (g := fun _ => (0:Rat))
        (fun z hz => ite_eq_right (fun e : z = x => n (e ▸ hz))), rsum_const, Rat.mul_zero, Rat.add_zero]
    · rw [ite_eq_right eq, Rat.zero_add, ih d ((List.mem_cons.mp hx).resolve_left (Ne.symm eq))]

private theorem reindex (l : List α) (nd : l.Nodup) (full : ∀ x, x ∈ l)
    (u v : α → α) (vu : ∀ x, v (u x) = x) (uv : ∀ x, u (v x) = x) (f : α → Rat) :
    (l.map fun x => f (u x)).sum = (l.map f).sum := by
  classical
  let g := fun x y => if y = u x then f (u x) else 0
  have col (y : α) : (l.map fun x => g x y).sum = f y := by
    rw [← single l nd (v y) (full _) (f y)]
    apply congrArg List.sum
    apply List.map_congr_left
    intro x _
    by_cases e : x = v y
    · simp [g,e,uv]
    · exact (ite_eq_right (fun h : y = u x => e (by rw [h,vu]))).trans (ite_eq_right e).symm
  have row (x : α) : (l.map (g x)).sum = f (u x) := single l nd _ (full _) _
  simpa only [row,col] using swap l l g

structure ComplexQ where
  re : Rat
  im : Rat
  deriving DecidableEq

namespace ComplexQ

instance : Zero ComplexQ := ⟨⟨0,0⟩⟩
instance : Add ComplexQ := ⟨fun z w => ⟨z.re + w.re,z.im + w.im⟩⟩
instance : Neg ComplexQ := ⟨fun z => ⟨-z.re,-z.im⟩⟩
instance : Sub ComplexQ := ⟨fun z w => ⟨z.re - w.re,z.im - w.im⟩⟩
instance : Mul ComplexQ := ⟨fun z w =>
  ⟨z.re*w.re - z.im*w.im,z.re*w.im + z.im*w.re⟩⟩

def conj (z : ComplexQ) : ComplexQ := ⟨z.re,-z.im⟩
def scale (c : Rat) (z : ComplexQ) : ComplexQ := ⟨c*z.re,c*z.im⟩
def normSq (z : ComplexQ) := z.re*z.re + z.im*z.im

@[ext] theorem ext {z w : ComplexQ} (h : z.re = w.re) (k : z.im = w.im) : z = w := by
  cases z; cases w; simp_all

@[simp] theorem re_add (z w : ComplexQ) : (z+w).re = z.re+w.re := rfl
@[simp] theorem im_add (z w : ComplexQ) : (z+w).im = z.im+w.im := rfl
@[simp] theorem re_sub (z w : ComplexQ) : (z-w).re = z.re-w.re := rfl
@[simp] theorem im_sub (z w : ComplexQ) : (z-w).im = z.im-w.im := rfl
@[simp] theorem re_neg (z : ComplexQ) : (-z).re = -z.re := rfl
@[simp] theorem im_neg (z : ComplexQ) : (-z).im = -z.im := rfl
@[simp] theorem re_zero : (0 : ComplexQ).re = 0 := rfl
@[simp] theorem im_zero : (0 : ComplexQ).im = 0 := rfl
@[simp] theorem norm_zero : normSq 0 = 0 := by simp [normSq,Rat.add_zero]
@[simp] theorem norm_neg (z : ComplexQ) : normSq (-z) = normSq z := by
  simp [normSq, Rat.neg_mul, Rat.mul_neg]
theorem nn (z : ComplexQ) : 0 ≤ normSq z := Rat.add_nonneg (sq _) (sq _)
theorem eq_zero {z : ComplexQ} (h : normSq z ≤ 0) : z = 0 := by
  have a := sq z.re
  have b := sq z.im
  have aux {r : Rat} (p : 0 ≤ r*r) (q : r*r ≤ 0) :=
    (Rat.mul_eq_zero.mp (Rat.le_antisymm q p)).elim id id
  unfold normSq at h
  exact ext (aux a (by grind only)) (aux b (by grind only))

def sum (l : List α) (f : α → ComplexQ) : ComplexQ :=
  ⟨(l.map fun x => (f x).re).sum, (l.map fun x => (f x).im).sum⟩
def mean (l : List α) (f : α → ComplexQ) : ComplexQ :=
  scale (l.length : Rat)⁻¹ (sum l f)

theorem mean_const {l : List α} (pos : 0 < l.length) (z : ComplexQ) :
    mean l (fun _ => z) = z := by
  have eq (r : Rat) : (l.length : Rat)⁻¹ * (l.map fun _ => r).sum = r := by
    rw [Rat.mul_comm, ← Rat.div_def]
    exact avg_const pos _
  exact ext (eq _) (eq _)

theorem mean_sub (l : List α) (f g : α → ComplexQ) :
    mean l (fun x => f x - g x) = mean l f - mean l g := by
  have eq (p q : α → Rat) : (l.map fun x => p x - q x).sum =
      (l.map p).sum - (l.map q).sum := by
    induction l with
    | nil => simp [Rat.sub_eq_add_neg, Rat.add_zero]
    | cons _ _ ih => simp only [List.map_cons,List.sum_cons,ih]; grind only
  apply ext <;> simp only [mean, scale, sum, re_sub, im_sub, eq] <;> grind only

theorem cauchy_sum (l : List α) (f : α → ComplexQ) :
    normSq (sum l f) ≤ l.length * (l.map fun x => normSq (f x)).sum := by
  simp only [normSq,sum,rsum_add,Rat.mul_add]
  exact plus (cauchy l _) (cauchy l _)

end ComplexQ

abbrev Ket (S : Type) := S → ComplexQ
open ComplexQ

def inner (l : List α) (u v : Ket α) := ComplexQ.sum l fun x => conj (u x) * v x
def normSqVec (l : List α) (v : Ket α) := (l.map fun x => normSq (v x)).sum
def normSqOn (l : List α) (p : α → Bool) (v : Ket α) :=
  (l.map fun x => if p x then normSq (v x) else 0).sum

theorem complex_cauchy_schwarz (l : List α) (t : List β) (v : β → Ket α) :
    normSqVec l (fun x => ComplexQ.sum t fun i => v i x) ≤
    t.length * (t.map fun i => normSqVec l (v i)).sum := by
  refine Rat.le_trans (rsum_le l _ _ (fun x _ => cauchy_sum t (fun i => v i x))) ?_
  rw [rsum_mul, swap l t (fun x i => normSq (v i x))]
  exact Rat.le_refl

def IsUnitary (l : List α) (U : Ket α → Ket α) : Prop :=
  ∀ u v, inner l (U u) (U v) = inner l u v

private def dot (l : List α) (u v : Ket α) :=
  (l.map fun x => (u x).re * (v x).re + (u x).im * (v x).im).sum

private theorem IsUnitary.dot_eq {l : List α} {U : Ket α → Ket α} (h : IsUnitary l U)
    (u v : Ket α) : dot l (U u) (U v) = dot l u v := by
  have e := congrArg ComplexQ.re (h u v)
  change (l.map fun x => (U u x).re*(U v x).re - (-(U u x).im)*(U v x).im).sum =
    (l.map fun x => (u x).re*(v x).re - (-(u x).im)*(v x).im).sum at e
  simpa only [dot, Rat.neg_mul, Rat.sub_eq_add_neg, Rat.neg_neg] using e

theorem IsUnitary.norm {l : List α} {U : Ket α → Ket α} (h : IsUnitary l U)
    (u : Ket α) : normSqVec l (U u) = normSqVec l u := h.dot_eq u u

private theorem dot_comm (l : List α) (u v : Ket α) : dot l u v = dot l v u := by
  unfold dot
  exact congrArg List.sum (List.map_congr_left fun _ _ => by rw [Rat.mul_comm,Rat.mul_comm (u _).im])

private theorem dot_add (l : List α) (u v w : Ket α) :
    dot l u (fun x => v x + w x) = dot l u v + dot l u w := by
  simp only [dot,re_add,im_add,Rat.mul_add,rsum_add]
  grind only

private theorem dot_scale (l : List α) (u v : Ket α) (c : Rat) :
    dot l u (fun x => scale c (v x)) = c * dot l u v := by
  unfold dot scale
  rw [← rsum_mul]
  exact congrArg List.sum (List.map_congr_left fun _ _ => by grind only)

private theorem dot_ext (l : List α) (full : ∀ x, x ∈ l) (u v : Ket α)
    (h : dot l u u = dot l u v) (k : dot l v u = dot l v v) : u = v := by
  have eq : normSqVec l (fun x => u x - v x) = 0 := by
    have d (x : α) : normSq (u x - v x) =
        normSq (u x) + normSq (v x) + (-2)*((u x).re*(v x).re + (u x).im*(v x).im) := by
      simp only [normSq, re_sub, im_sub]; grind only
    simp only [normSqVec,d,rsum_add,rsum_mul]
    rw [← rsum_add l (fun x => (u x).re*(v x).re)]
    change dot l u u + dot l v v + -2 * dot l u v = _
    rw [h,← k,dot_comm l v u]
    grind only
  funext x
  have hz := ComplexQ.eq_zero (Rat.le_trans (term_le l (fun y => normSq (u y-v y))
    (fun _ => nn _) x (full x)) (show normSqVec l (fun x => u x - v x) ≤ 0 by rw [eq]; exact Rat.le_refl))
  apply ext
  · have := congrArg ComplexQ.re hz; simp only [re_sub,re_zero] at this; grind only
  · have := congrArg ComplexQ.im hz; simp only [im_sub,im_zero] at this; grind only

theorem IsUnitary.add {l : List α} {U : Ket α → Ket α} (h : IsUnitary l U)
    (full : ∀ x, x ∈ l) (u v : Ket α) :
    U (fun x => u x + v x) = fun x => U u x + U v x := by
  apply dot_ext l full
  · simp only [h.dot_eq,dot_add]
  · rw [dot_add, dot_comm _ _ (U _), dot_comm _ _ (U u), dot_comm _ _ (U v)]
    simp only [dot_add,h.dot_eq]
    rw [dot_comm l _ u, dot_comm l (fun x => u x + v x) v, dot_add,dot_add]

theorem IsUnitary.smul {l : List α} {U : Ket α → Ket α} (h : IsUnitary l U)
    (full : ∀ x, x ∈ l) (c : Rat) (u : Ket α) :
    U (fun x => scale c (u x)) = fun x => scale c (U u x) := by
  apply dot_ext l full
  · simp only [h.dot_eq,dot_scale]
  · rw [dot_scale, dot_comm _ _ (U _), dot_comm _ _ (U u), dot_scale, dot_scale,
      h.dot_eq, h.dot_eq, dot_comm, dot_scale]

private theorem IsUnitary.zero {l : List α} {U : Ket α → Ket α} (h : IsUnitary l U)
    (full : ∀ x, x ∈ l) : U (fun _ => 0) = fun _ => 0 := by
  simpa only [scale,Rat.zero_mul,show ComplexQ.mk 0 0 = 0 from rfl] using
    h.smul full 0 (fun _ => 0)

private theorem IsUnitary.map_sum {l : List α} {U : Ket α → Ket α} (h : IsUnitary l U)
    (full : ∀ x, x ∈ l) (t : List β) (v : β → Ket α) :
    U (fun x => ComplexQ.sum t fun i => v i x) = fun x => ComplexQ.sum t fun i => U (v i) x := by
  induction t with
  | nil => exact h.zero full
  | cons i t ih =>
    change U (fun x => v i x + ComplexQ.sum t fun j => v j x) =
      fun x => U (v i) x + ComplexQ.sum t fun j => U (v j) x
    rw [h.add full, ih]

theorem IsUnitary.map_mean {l : List α} {U : Ket α → Ket α} (h : IsUnitary l U)
    (full : ∀ x, x ∈ l) (t : List β) (v : β → Ket α) :
    U (fun x => mean t fun i => v i x) = fun x => mean t fun i => U (v i) x := by
  unfold mean
  rw [h.smul full, h.map_sum full]

theorem IsUnitary.sub {l : List α} {U : Ket α → Ket α} (h : IsUnitary l U)
    (full : ∀ x, x ∈ l) (u v : Ket α) :
    U (fun x => u x - v x) = fun x => U u x - U v x := by
  have d (x y : ComplexQ) : x-y = x + scale (-1) y := by
    apply ext <;> simp [scale, Rat.sub_eq_add_neg, Rat.neg_mul]
  simp only [d, h.add full, h.smul full]

/-- A complete finite basis, with no repeated states. -/
class Register (S : Type) where
  elems : List S
  nodup : elems.Nodup
  full : ∀ x, x ∈ elems

def enum (S : Type) [Register S] := Register.elems (S := S)

instance : Register (Fin N) := ⟨List.finRange N, List.nodup_finRange _, List.mem_finRange⟩

instance [Register α] [Register β] : Register (α × β) where
  elems := (enum α).flatMap fun a => (enum β).map (Prod.mk a)
  nodup := pair_nd Register.nodup Register.nodup Prod.mk (fun _ _ _ _ h => Prod.mk.inj h)
  full := fun ⟨x,y⟩ => List.mem_flatMap.mpr
    ⟨x,Register.full _,List.mem_map.mpr ⟨y,Register.full _,rfl⟩⟩

private theorem sum_pair [Register α] [Register β] (f : α × β → Rat) :
    ((enum (α × β)).map f).sum =
    ((enum α).map fun a => ((enum β).map fun b => f (a,b)).sum).sum := by
  change (((enum α).flatMap fun a => (enum β).map (Prod.mk a)).map f).sum = _
  simp only [flat,List.map_map,Function.comp_def]

abbrev Basis (W X : Type) (N : Nat) := W × X × Fin N
abbrev Oracle (X : Type) (N : Nat) := X → Fin N
abbrev State (W X : Type) (N : Nat) := Ket (Basis W X N)

private theorem sub_add (a b : Fin N) : a - b + b = a := by
  apply Fin.ext
  rw [Fin.val_add, Fin.val_sub, Nat.mod_add_mod,
    show N - b.val + a.val + b.val = N + a.val by omega, Nat.add_mod_left, Nat.mod_eq_of_lt a.isLt]

private theorem add_sub (a b : Fin N) : a + b - b = a := by
  apply Fin.ext
  rw [Fin.val_sub, Fin.val_add, Nat.add_mod_mod,
    show N - b.val + (a.val + b.val) = N + a.val by omega, Nat.add_mod_left, Nat.mod_eq_of_lt a.isLt]

private theorem reflect_fin (a b : Fin N) : a - (a - b) = b := by
  have e : a - b + b = b + (a - b) := Fin.ext (by rw [Fin.val_add,Fin.val_add,Nat.add_comm])
  exact (congrArg (fun y => y - (a-b)) ((sub_add a b).symm.trans e)).trans (add_sub _ _)

private theorem shift_sum (z : Fin N) (f : Fin N → Rat) :
    ((enum (Fin N)).map fun y => f (y-z)).sum = ((enum (Fin N)).map f).sum :=
  reindex _ Register.nodup Register.full (· - z) (· + z) (fun _ => sub_add _ _) (fun _ => add_sub _ _) f

/-- The pullback of the permutation (w,x,y) ↦ (w,x,y + H x) modulo N. -/
def qromOracle (H : Oracle X N) (ψ : State W X N) : State W X N :=
  fun s => ψ (s.1,s.2.1,s.2.2 - H s.2.1)

theorem qromOracle_basis (H : Oracle X N) (ψ : State W X N) (w : W) (x : X) (y : Fin N) :
    qromOracle H ψ (w,x,y + H x) = ψ (w,x,y) := by simp [qromOracle,add_sub]

variable [Register W] [Register X]

private theorem shift_basis (H : Oracle X N) (f : Basis W X N → Rat) :
    ((enum (Basis W X N)).map fun s => f (s.1,s.2.1,s.2.2 - H s.2.1)).sum =
    ((enum (Basis W X N)).map f).sum := by
  simp only [sum_pair]
  exact congrArg List.sum (List.map_congr_left fun w _ =>
    congrArg List.sum (List.map_congr_left fun x _ => shift_sum _ (fun y => f (w,x,y))))

theorem qromOracle_isUnitary (H : Oracle X N) :
    IsUnitary (enum (Basis W X N)) (qromOracle H) := by
  intro u v
  exact ext (shift_basis H fun s => (conj (u s) * v s).re)
    (shift_basis H fun s => (conj (u s) * v s).im)

variable [DecidableEq X]
omit [Register X] in
section

def update (H : Oracle X N) (a : X) (z : Fin N) : Oracle X N :=
  fun b => if b = a then z else H b

@[simp] theorem update_at (H : Oracle X N) (a : X) (z : Fin N) :
    update H a z a = z := ite_eq_left rfl

@[simp] theorem update_twice (H : Oracle X N) (a : X) (z t : Fin N) :
    update (update H a z) a t = update H a t := by
  funext b; by_cases e : b = a <;> simp [update,e]

@[simp] theorem update_same (H : Oracle X N) (a : X) : update H a (H a) = H := by
  funext b; by_cases e : b = a <;> simp [update,e]

theorem update_commute (H : Oracle X N) {a b : X} (ne : a ≠ b) (z t : Fin N) :
    update (update H a z) b t = update (update H b t) a z := by
  funext c; by_cases e : c = a <;> simp [update,e,ne]

variable [NeZero N]
private def tables (xs : List X) : List (Oracle X N) :=
  xs.foldr (fun a ts => ts.flatMap fun H => (enum (Fin N)).map (update H a)) [fun _ => 0]

private theorem tables_cons (a : X) (t : List X) :
    tables (N := N) (a::t) = (tables t).flatMap fun H => (enum (Fin N)).map (update H a) := rfl

def allOracles (X : Type) [Register X] [DecidableEq X] (N : Nat) [NeZero N] :=
  tables (N := N) (enum X)

private theorem outside (l : List X) (H : Oracle X N) (h : H ∈ tables l) (a : X)
    (ne : a ∉ l) : H a = 0 := by
  induction l generalizing H with
  | nil => simp only [tables,List.foldr_nil,List.mem_singleton] at h; rw [h]
  | cons b l ih =>
    obtain ⟨G,hG,r⟩ := List.mem_flatMap.mp h
    obtain ⟨z,_,rfl⟩ := List.mem_map.mp r
    simp at ne
    simp [update,ne.1,ih G hG ne.2]

private theorem tables_nd (l : List X) (nd : l.Nodup) : (tables (N := N) l).Nodup := by
  induction l with
  | nil => simp [tables]
  | cons a t ih =>
    obtain ⟨n,d⟩ := List.nodup_cons.mp nd
    apply List.pairwise_flatMap.mpr
    constructor
    · intro H _
      apply List.pairwise_map.mpr
      exact (List.nodup_finRange N).imp fun ne e => ne (by simpa using congrFun e a)
    · apply (ih d).imp_of_mem
      intro G K hg hk ne x hx y hy eq
      obtain ⟨u,_,rfl⟩ := List.mem_map.mp hx
      obtain ⟨v,_,rfl⟩ := List.mem_map.mp hy
      apply ne
      funext b
      by_cases e : b = a
      · rw [e, outside t G hg a n, outside t K hk a n]
      · simpa [update,e] using congrFun eq b

private theorem tables_full (l : List X) (H : Oracle X N) (h : ∀ a, a ∉ l → H a = 0) :
    H ∈ tables l := by
  induction l generalizing H with
  | nil => exact List.mem_singleton.mpr (funext fun a => h a (by simp))
  | cons a t ih =>
    refine List.mem_flatMap.mpr ⟨update H a 0, ih _ ?_,
      List.mem_map.mpr ⟨H a,Register.full _, by simp⟩⟩
    intro b n
    by_cases e : b = a
    · simp [e]
    · simp [update,e,h b (by simp [e,n])]

end

variable [NeZero N]

instance : Register (Oracle X N) where
  elems := allOracles X N
  nodup := tables_nd _ Register.nodup
  full H := tables_full _ H (fun a h => False.elim (h (Register.full a)))

theorem allOracles_length : (allOracles X N).length = N^(enum X).length := by
  suffices ∀ l : List X, (tables (N := N) l).length = N^l.length from this _
  intro l
  induction l with
  | nil => simp [tables]
  | cons _ _ ih =>
    have len : (enum (Fin N)).length = N := List.length_finRange
    simp [tables_cons,List.length_flatMap,nat_sum_const,len,ih,Nat.pow_succ]

private theorem opos : 0 < (allOracles X N).length := by
  rw [allOracles_length]; exact Nat.pow_pos (Nat.pos_of_ne_zero (NeZero.ne N))

private theorem fpos : 0 < (enum (Fin N)).length := by
  change 0 < (List.finRange N).length
  rw [List.length_finRange]; exact Nat.pos_of_ne_zero (NeZero.ne N)

/-- Swapping the challenge with a table entry is an involution of the sample space. -/
theorem oracle_swap (a : X) (f : Oracle X N → Fin N → Rat) :
    avg (allOracles X N) (fun H => avg (enum (Fin N)) (fun z => f (update H a z) (H a))) =
    avg (allOracles X N) (fun H => avg (enum (Fin N)) (f H)) := by
  let swapAt := fun p : Oracle X N × Fin N => (update p.1 a p.2,p.1 a)
  have inv (p) : swapAt (swapAt p) = p := by simp [swapAt]
  have eq := reindex (enum (Oracle X N × Fin N)) Register.nodup Register.full swapAt swapAt inv inv (fun p => f p.1 p.2)
  simp only [sum_pair,swapAt] at eq
  simp only [avg, Rat.div_def, Rat.mul_comm _ (_ : Rat)⁻¹, rsum_mul]
  rw [show allOracles X N = enum (Oracle X N) from rfl, eq]

/-- Reverse chronological lists put the last work unitary at the head. -/
structure Work (W X : Type) [Register W] [Register X] (N : Nat) where
  apply : State W X N → State W X N
  unitary : IsUnitary (enum (Basis W X N)) apply

structure RealQromAlg (W X : Type) [Register W] [Register X] (N : Nat) [NeZero N] where
  psi0 : State W X N
  unit : normSqVec (enum (Basis W X N)) psi0 = 1
  first : Work W X N
  steps : List (Work W X N)

def Work.identity (W X : Type) [Register W] [Register X] (N : Nat) : Work W X N :=
  ⟨id,fun _ _ => rfl⟩

/-- Prepare any computational basis state, then use the given gates. -/
def RealQromAlg.fromBasis [DecidableEq W] (s : Basis W X N)
    (first : Work W X N) (steps : List (Work W X N)) : RealQromAlg W X N where
  psi0 t := if t = s then ⟨1,0⟩ else 0
  unit := by
    have one : normSq ⟨1,0⟩ = 1 := by simp [normSq,Rat.add_zero]
    unfold normSqVec
    simp only [apply_ite normSq,one,norm_zero]
    exact single _ Register.nodup _ (Register.full _) _
  first := first
  steps := steps

def evolve (v : State W X N) (H : Oracle X N) : List (Work W X N) → State W X N
  | [] => v
  | g::t => g.apply (qromOracle H (evolve v H t))

def runQrom (A : RealQromAlg W X N) (H : Oracle X N) :=
  evolve (A.first.apply A.psi0) H A.steps

def winProb (A : RealQromAlg W X N) (win : Oracle X N → Basis W X N → Bool) :=
  avg (allOracles X N) fun H => normSqOn (enum (Basis W X N)) (win H) (runQrom A H)

omit [DecidableEq X] [NeZero N] in
theorem evolve_norm (v : State W X N) (H : Oracle X N) (t : List (Work W X N)) :
    normSqVec (enum (Basis W X N)) (evolve v H t) = normSqVec (enum (Basis W X N)) v := by
  induction t with
  | nil => rfl
  | cons g t ih => rw [evolve,g.unitary.norm,(qromOracle_isUnitary H).norm,ih]

omit [DecidableEq X] in
theorem runQrom_unit (A : RealQromAlg W X N) (H : Oracle X N) :
    normSqVec (enum (Basis W X N)) (runQrom A H) = 1 := by
  rw [runQrom,evolve_norm,A.first.unitary.norm,A.unit]

namespace DFMS

/-! Branches carry subnormalised states. A negative sign is a global
phase. The table used by a slot can already have overrides from other
rounds. The mask intersects all measurements assigned to this slot. -/

structure Slot (W X : Type) [Register W] [Register X] (N : Nat) where
  work : Work W X N
  reply : X → Fin N → Fin N
  keep : X → Bool
  minus : Bool

def original (g : Work W X N) : Slot W X N := ⟨g,fun _ => id,fun _ => true,false⟩

def phase (b : Bool) (z : ComplexQ) := if b then -z else z

def readSlot (g : Slot W X N) (H : Oracle X N) (v : State W X N) : State W X N :=
  let u := qromOracle (fun x => g.reply x (H x)) v
  fun s => if g.keep s.2.1 then phase g.minus (u s) else 0

def exec (v : State W X N) (H : Oracle X N) : List (Slot W X N) → State W X N
  | [] => v
  | g::t => g.work.apply (readSlot g H (exec v H t))

omit [DecidableEq X] [NeZero N] in
theorem exec_original (v : State W X N) (H : Oracle X N) (t : List (Work W X N)) :
    exec v H (t.map original) = evolve v H t := by
  induction t with
  | nil => rfl
  | cons g t ih => rw [List.map_cons,exec,evolve,ih]; rfl

def patch (a : X) (z : Fin N) (g : Slot W X N) : Slot W X N :=
  {g with reply := fun x y => g.reply x (if x = a then z else y)}

def measure (a : X) (neg : Bool) (g : Slot W X N) : Slot W X N :=
  {g with keep := fun x => g.keep x && decide (x = a), minus := xor neg g.minus}

/-- Measure at the last slot (new or old reply), or propagate an earlier
difference through the patched last slot. -/
private def buildBranches (a : X) (z : Fin N) (t : List (Slot W X N)) :
    List (Slot W X N) × List (List (Slot W X N)) :=
  t.foldr (fun g p => (g :: p.1, (measure a false (patch a z g) :: p.1) ::
      (measure a true g :: p.1) :: p.2.map (List.cons (patch a z g)))) ([],[])

def differences (a : X) (z : Fin N) (t : List (Slot W X N)) := (buildBranches a z t).2

omit [NeZero N] in
private theorem diff_cons (a : X) (z : Fin N) (g : Slot W X N) (t : List (Slot W X N)) :
    differences a z (g::t) = (measure a false (patch a z g) :: t) ::
      (measure a true g :: t) :: (differences a z t).map (List.cons (patch a z g)) := by
  have fst : (buildBranches a z t).1 = t := by
    induction t with
    | nil => rfl
    | cons _ _ ih => exact congrArg (List.cons _) ih
  change (measure a false (patch a z g) :: (buildBranches a z t).1) ::
    (measure a true g :: (buildBranches a z t).1) :: _ = _
  rw [fst]; rfl

/-- The terminal measurement runs the unchanged circuit. -/
def branches (a : X) (z : Fin N) (t : List (Slot W X N)) := t :: differences a z t

omit [NeZero N] in
theorem branch_count (a : X) (z : Fin N) (t : List (Slot W X N)) :
    (branches a z t).length = 2*t.length + 1 := by
  unfold branches
  induction t with
  | nil => rfl
  | cons g t ih => simp only [diff_cons,List.length_cons,List.length_map] at *; omega

omit [NeZero N] in
private theorem split_query (a : X) (z : Fin N) (g : Slot W X N) (H : Oracle X N)
    (v w : State W X N) :
    readSlot g (update H a z) (fun s => v s + w s) = fun s =>
      readSlot g H v s + (readSlot (measure a false (patch a z g)) H v s +
        (readSlot (measure a true g) H v s + readSlot (patch a z g) H w s)) := by
  funext s
  by_cases eq : s.2.1 = a <;> try subst a
  all_goals cases k : g.keep s.2.1 <;> cases m : g.minus <;>
    apply ext <;> simp [readSlot,measure,patch,qromOracle,update,phase, *,
      Rat.add_zero,Rat.zero_add] <;> grind only

omit [DecidableEq X] [NeZero N] in
private theorem read_sum (g : Slot W X N) (H : Oracle X N) (l : List β)
    (v : β → State W X N) :
    readSlot g H (fun s => ComplexQ.sum l fun i => v i s) =
    fun s => ComplexQ.sum l fun i => readSlot g H (v i) s := by
  funext s
  induction l with
  | nil =>
    cases k : g.keep s.2.1 <;> cases m : g.minus <;>
      apply ext <;> simp [readSlot,qromOracle,phase,k,m,ComplexQ.sum]
  | cons i t ih =>
    change readSlot g H (fun x => v i x + ComplexQ.sum t fun j => v j x) s =
      readSlot g H (v i) s + ComplexQ.sum t (fun j => readSlot g H (v j) s)
    rw [← ih]
    cases k : g.keep s.2.1 <;> cases m : g.minus <;>
      apply ext <;> simp [readSlot,qromOracle,phase,k,m,Rat.add_zero] <;> grind only

omit [NeZero N] in
/-- The signed telescoping identity, before projecting on any winning
predicate. The unmeasured prefix uses H and the suffix uses H[a ↦ z]. -/
theorem telescope (v : State W X N) (H : Oracle X N) (a : X) (z : Fin N)
    (t : List (Slot W X N)) :
    exec v (update H a z) t =
      fun s => ComplexQ.sum (branches a z t) fun b => exec v H b s := by
  change exec v (update H a z) t =
    fun s => exec v H t s + ComplexQ.sum (differences a z t) fun b => exec v H b s
  induction t with
  | nil =>
    funext s
    apply ext <;> simp [exec,differences,buildBranches,ComplexQ.sum,Rat.add_zero]
  | cons g t ih =>
    rw [exec,ih, split_query a z g H (exec v H t),read_sum]
    rw [g.work.unitary.add Register.full, g.work.unitary.add Register.full,
      g.work.unitary.add Register.full,
      g.work.unitary.map_sum Register.full]
    funext s
    apply ext <;> simp only [diff_cons,ComplexQ.sum,List.map_cons,List.sum_cons,
      List.map_map,Function.comp_def,exec,re_add,im_add,measure,patch]

def weight (s : Basis W X N) (v : State W X N) (t : List (Slot W X N))
    (win : Oracle X N → Bool) :=
  avg (allOracles X N) fun H => if win H then normSq (exec v H t s) else 0

/-- Joint mass for a particular final basis outcome. The addresses are
read from that outcome. Query projections enforce that the measured
addresses agree with it. The terminal choice just reads the outcome.
Each round draws an independent uniform challenge and a uniform slot
choice, including both possible times of the oracle change. -/
def simulate (s : Basis W X N) (v : State W X N) (t : List (Slot W X N))
    (win : Oracle X N → Bool) : List X → Rat
  | [] => weight s v t win
  | a::xs => avg (enum (Fin N)) fun z => avg (branches a z t) fun b =>
      simulate s v b (fun H => win (update H a z)) xs

def loss (q : Nat) : Rat := 2*(q : Rat)+1

private theorem loss_nn (q : Nat) : 0 ≤ loss q :=
  Rat.add_nonneg (Rat.mul_nonneg (by decide) Rat.natCast_nonneg) (by decide)

private theorem one (s : Basis W X N) (v : State W X N) (t : List (Slot W X N))
    (win : Oracle X N → Bool) (a : X) :
    weight s v t win ≤ loss t.length ^ 2 * simulate s v t win [a] := by
  let k := loss t.length
  let F := fun H => if win H then normSq (exec v H t s) else 0
  have swapH : avg (allOracles X N) F =
      avg (enum (Fin N)) (fun z => avg (allOracles X N) fun H => F (update H a z)) := by
    rw [avg_swap]
    simpa only [avg_const fpos] using (oracle_swap a (fun H _ => F H)).symm
  change avg (allOracles X N) F ≤ _
  rw [swapH,simulate,← avg_mul]
  apply avg_mono fpos
  intro z _
  let bs := branches a z t
  let G := fun H b => if win (update H a z) then normSq (exec v H b s) else 0
  have lp : 0 < bs.length := by unfold bs; rw [branch_count]; omega
  have len : (bs.length : Rat) = k := by
    simp only [bs,branch_count,Rat.natCast_add,Rat.natCast_mul,Rat.natCast_ofNat,k,loss]
  change _ ≤ k^2 * avg bs (fun b => avg (allOracles X N) fun H => G H b)
  rw [avg_swap, ← avg_mul]
  apply avg_mono opos
  intro H _
  rw [show k^2 * avg bs (G H) = k * (bs.map (G H)).sum by
    rw [← len, Rat.pow_succ,Rat.pow_one,Rat.mul_assoc, Rat.mul_comm _ (avg _ _), avg,
      Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr lp))]]
  by_cases h : win (update H a z)
  · simp only [F,G,h,↓reduceIte]
    rw [telescope,← len]
    exact cauchy_sum bs _
  · simp only [F,G,h,Bool.false_eq_true,↓reduceIte,rsum_const,Rat.mul_zero]
    exact Rat.le_refl

private theorem many (s : Basis W X N) (v : State W X N) (t : List (Slot W X N))
    (win : Oracle X N → Bool) (xs : List X) :
    weight s v t win ≤ loss t.length ^ (2*xs.length) * simulate s v t win xs := by
  induction xs generalizing t win with
  | nil => simp [simulate]
  | cons a xs ih =>
    refine Rat.le_trans (one s v t win a) ?_
    rw [List.length_cons,Nat.mul_succ,Lean.Grind.Semiring.pow_add,Rat.mul_comm _ (_ ^ 2),
      Rat.mul_assoc]
    apply Rat.mul_le_mul_of_nonneg_left _ (Rat.pow_nonneg (loss_nn _))
    rw [simulate,simulate,← avg_mul]
    apply avg_mono fpos
    intro z _
    rw [← avg_mul]
    apply avg_mono (by rw [branch_count]; omega)
    intro b hb
    have size : b.length = t.length := by
      rcases List.mem_cons.mp hb with rfl | rest
      · rfl
      clear ih hb
      induction t generalizing b with
      | nil => simp [differences,buildBranches] at rest
      | cons g t ih =>
        simp only [diff_cons,List.mem_cons,List.mem_map] at rest
        rcases rest with rfl | rfl | ⟨b,hb,rfl⟩
        · rfl
        · rfl
        · simp [ih b hb]
    rw [simulate,← size]
    exact ih _ _

/-! Physical realisability of the branch sum. Fix all classical coins,
including the choices of measurement times, but leave the measurement
outcomes random. R s r means that outputs s and r have the same history
of measured addresses. Overlapping masks on a common history must use
the same slot. This prevents a choice of gate based on a future output. -/

abbrev Family (W X : Type) [Register W] [Register X] (N : Nat) :=
  Basis W X N → List (Slot W X N)

inductive Causal : Family W X N → (Basis W X N → Basis W X N → Prop) → Prop
  | start : Causal (fun _ => []) (fun _ _ => True)
  | step {t : Family W X N} {R T} (g : Basis W X N → Slot W X N)
      (past : Causal t R) (eqv : Equivalence T)
      (same : ∀ s r, T s r → R s r ∧ g s = g r)
      (overlap : ∀ s r x, R s r → (g s).keep x → (g r).keep x → T s r) :
      Causal (fun s => g s :: t s) T

section
omit [DecidableEq X] [NeZero N]

theorem Causal.equiv {t : Family W X N} {R} (h : Causal t R) : Equivalence R := by
  cases h with
  | start => exact ⟨fun _ => trivial,fun _ => trivial,fun _ _ => trivial⟩
  | step _ _ eqv _ _ => exact eqv

theorem Causal.agree {t : Family W X N} {R} (h : Causal t R)
    (s r) (eq : R s r) : t s = t r := by
  induction h with
  | start => rfl
  | step g _ _ same _ ih => dsimp only; rw [(same s r eq).2, ih (same s r eq).1]

theorem original_causal (t : List (Work W X N)) :
    Causal (fun _ => t.map original) (fun _ _ => True) := by
  induction t with
  | nil => exact .start
  | cons g t ih =>
    exact .step (fun _ => original g) ih ih.equiv (fun _ _ h => ⟨h,rfl⟩)
      (fun _ _ _ h _ _ => h)

omit [Register X] in
private theorem refine_history {R : α → α → Prop} (e : Equivalence R) (a : α → X) :
    Equivalence (fun s r => R s r ∧ a s = a r) :=
  ⟨fun s => ⟨e.refl s,rfl⟩, fun h => ⟨e.symm h.1,h.2.symm⟩,
    fun h k => ⟨e.trans h.1 k.1,h.2.trans k.2⟩⟩

private theorem representatives (R : α → α → Prop) (e : Equivalence R) (l : List α) :
    ∃ us : List α, us.Pairwise (fun x y => ¬R x y) ∧ ∀ s ∈ l, ∃ r ∈ us, R r s := by
  induction l with
  | nil => exact ⟨[],by simp,by simp⟩
  | cons s l ih =>
    obtain ⟨us,nd,cov⟩ := ih
    by_cases h : ∃ r ∈ us, R r s
    · exact ⟨us,nd,fun t ht => (List.mem_cons.mp ht).elim (fun eq => eq.symm ▸ h) (cov t)⟩
    · refine ⟨s::us,List.pairwise_cons.mpr ⟨fun r hr k => h ⟨r,hr,e.symm k⟩,nd⟩,?_⟩
      intro t ht
      rcases List.mem_cons.mp ht with rfl | ht
      · exact ⟨_,List.mem_cons_self,e.refl _⟩
      obtain ⟨r,hr,k⟩ := cov _ ht
      exact ⟨r,List.mem_cons_of_mem _ hr,k⟩

private theorem disjoint_sum (l : List α) (p : α → Prop) [DecidablePred p]
    (sep : l.Pairwise (fun s r => p s → p r → False)) (c : Rat) (hc : 0 ≤ c) :
    (l.map fun s => if p s then c else 0).sum ≤ c := by
  induction l with
  | nil => exact hc
  | cons s l ih =>
    obtain ⟨no,d⟩ := List.pairwise_cons.mp sep
    rw [List.map_cons,List.sum_cons]
    by_cases h : p s
    · rw [ite_eq_left h,List.map_congr_left (g := fun _ => (0:Rat))
        (fun r hr => ite_eq_right (no r hr h)),rsum_const,Rat.mul_zero,Rat.add_zero]
      exact Rat.le_refl
    · rw [ite_eq_right h,Rat.zero_add]; exact ih d

private theorem group_bound {R : α → α → Prop} [DecidableRel R] (e : Equivalence R)
    (l : List α) (f g : α → Rat) (hn : ∀ s, 0 ≤ f s) (cap : Rat)
    (groups : ∀ r, (l.map fun s => if R r s then f s else 0).sum ≤ g r)
    (total : ∀ us : List α, us.Pairwise (fun r s => ¬R r s) → (us.map g).sum ≤ cap) :
    (l.map f).sum ≤ cap := by
  obtain ⟨us,nd,cov⟩ := representatives R e l
  refine Rat.le_trans ?_ (Rat.le_trans (rsum_le us _ _ (fun r _ => groups r)) (total us nd))
  rw [swap]
  apply rsum_le
  intro s hs
  obtain ⟨r,hr,eq⟩ := cov s hs
  have b := term_le us (fun t => if R t s then f s else 0)
    (fun _ => by split; exact hn _; exact Rat.le_refl) r hr
  rwa [ite_eq_left eq] at b

private theorem slot_norm (g : Slot W X N) (H : Oracle X N) (v : State W X N) :
    normSqVec (enum (Basis W X N)) (g.work.apply (readSlot g H v)) =
    ((enum (Basis W X N)).map fun s => if g.keep s.2.1 then normSq (v s) else 0).sum := by
  rw [g.work.unitary.norm,← shift_basis (fun x => g.reply x (H x))]
  apply congrArg List.sum
  apply List.map_congr_left
  intro s _
  cases h : g.keep s.2.1 <;> cases m : g.minus <;>
    simp [readSlot,qromOracle,phase,h,m]

/-- Keep one representative per history. Each projective measurement
splits the incoming mass into disjoint parts. -/
theorem Causal.budget {t : Family W X N} {R} (h : Causal t R)
    (v : State W X N) (H : Oracle X N) (l : List (Basis W X N))
    (nd : l.Pairwise (fun s r => ¬R s r)) :
    (l.map fun s => normSqVec (enum (Basis W X N)) (exec v H (t s))).sum ≤
      normSqVec (enum (Basis W X N)) v := by
  classical
  induction h generalizing l with
  | start =>
    cases l with
    | nil => exact sum_nn _ _ (fun _ => nn _)
    | cons s l =>
      cases l with
      | nil => simp [Rat.add_zero,exec]
      | cons r l => exact False.elim ((List.pairwise_cons.mp nd).1 r List.mem_cons_self trivial)
  | @step t R T g past eqv same overlap ih =>
    refine group_bound past.equiv l _ (fun s => normSqVec _ (exec v H (t s)))
      (fun _ => sum_nn _ _ (fun _ => nn _)) _ ?_ ih
    intro r
    let p := fun x s => R r s ∧ (g s).keep x = true
    have row (s) : (if R r s then normSqVec (enum (Basis W X N))
        (exec v H (g s :: t s)) else 0) =
        ((enum (Basis W X N)).map fun u =>
          if p u.2.1 s then normSq (exec v H (t r) u) else 0).sum := by
      by_cases b : R r s
      · rw [ite_eq_left b,exec,slot_norm,← past.agree r s b]
        simp [p,b]
      · simp [p,b,rsum_const,Rat.mul_zero]
    unfold normSqVec at row
    simp only [row]
    rw [swap]
    apply rsum_le
    intro u _
    apply disjoint_sum _ (p u.2.1) _ _ (nn _)
    exact nd.imp fun {s k} ne hs hk => ne
      (overlap s k _ (past.equiv.trans (past.equiv.symm hs.1) hk.1) hs.2 hk.2)

theorem Causal.output {t : Family W X N} {R} (h : Causal t R)
    (v : State W X N) (H : Oracle X N) :
    ((enum (Basis W X N)).map fun s => normSq (exec v H (t s) s)).sum ≤
      normSqVec (enum (Basis W X N)) v := by
  classical
  refine group_bound h.equiv _ _ (fun r => normSqVec _ (exec v H (t r))) (fun _ => nn _) _
    ?_ (h.budget v H)
  intro r
  apply rsum_le
  intro s _
  split
  · next b => rw [h.agree r s b]; exact Rat.le_refl
  · exact nn _

end

omit [NeZero N] in
/-- A single list of strategies independent of the final outcome.
Measuring a slot refines the history by exactly one address. -/
theorem schedules {t : Family W X N} {R} (h : Causal t R)
    (a : Basis W X N → X) (z : Fin N) :
    ∃ bs : List (Family W X N),
      (∀ s, bs.map (fun b => b s) = differences (a s) z (t s)) ∧
      ∀ b ∈ bs, Causal b (fun s r => R s r ∧ a s = a r) := by
  induction h with
  | start => exact ⟨[],fun _ => rfl,by simp⟩
  | @step t R T g past eqv same overlap ih =>
    obtain ⟨bs,proj,phys⟩ := ih
    let now := fun s => measure (a s) false (patch (a s) z (g s))
    let late := fun s => measure (a s) true (g s)
    let lift := fun (b : Family W X N) s => patch (a s) z (g s) :: b s
    refine ⟨(fun s => now s :: t s) :: (fun s => late s :: t s) :: bs.map lift,?_,?_⟩
    · intro s
      simp only [diff_cons,List.map_cons,List.map_map,Function.comp_def,lift,now,late]
      rw [← proj,List.map_map]; rfl
    · intro b hb
      have inject (s r x) (h : R s r)
          (u : (g s).keep x && decide (x = a s)) (w : (g r).keep x && decide (x = a r)) :
          T s r ∧ a s = a r := by
        obtain ⟨hs,es⟩ := Bool.and_eq_true_iff.mp u
        obtain ⟨hr,er⟩ := Bool.and_eq_true_iff.mp w
        exact ⟨overlap _ _ _ h hs hr,(of_decide_eq_true es).symm.trans (of_decide_eq_true er)⟩
      simp only [List.mem_cons,List.mem_map] at hb
      rcases hb with rfl | rfl | ⟨b,hb,rfl⟩
      · exact .step now past (refine_history eqv a)
          (fun s r k => ⟨(same s r k.1).1,by simp [now,k.2,(same s r k.1).2]⟩) inject
      · exact .step late past (refine_history eqv a)
          (fun s r k => ⟨(same s r k.1).1,by simp [late,k.2,(same s r k.1).2]⟩) inject
      · exact .step (fun s => patch (a s) z (g s)) (phys b hb) (refine_history eqv a)
          (fun s r k => ⟨⟨(same s r k.1).1,k.2⟩,by rw [k.2,(same s r k.1).2]⟩)
          (fun s r x k u w => ⟨overlap s r x k.1 u w,k.2⟩)

private theorem average_bound {l : List α} (pos : 0 < l.length) (f : α → Rat) (c : Rat)
    (le : ∀ x ∈ l, f x ≤ c) : avg l f ≤ c := by
  simpa only [avg_const pos] using avg_mono pos (f := f) (g := fun _ => c) le

private theorem causal_total {t : Family W X N} {R} (h : Causal t R)
    (v : State W X N) (c : Nat) (xs : Basis W X N → List X) (len : ∀ s, (xs s).length = c)
    (win : Oracle X N → Basis W X N → Bool) :
    ((enum (Basis W X N)).map fun s => simulate s v (t s) (fun H => win H s) (xs s)).sum ≤
      normSqVec (enum (Basis W X N)) v := by
  induction c generalizing t R xs win with
  | zero =>
    have empty (s) := List.eq_nil_of_length_eq_zero (len s)
    simp only [empty,simulate,weight]
    rw [← avg_sum (allOracles X N) _ (fun H s => if win H s then normSq (exec v H (t s) s) else 0)]
    apply average_bound opos
    intro H _
    refine Rat.le_trans ?_ (h.output v H)
    apply rsum_le
    intro s _
    split
    · exact Rat.le_refl
    · exact nn _
  | succ c ih =>
    let a := fun s => (xs s).headD s.2.1
    let rest := fun s => (xs s).tail
    have split_xs (s) : xs s = a s :: rest s := by
      have e := len s
      unfold a rest
      cases eq : xs s with
      | nil => simp [eq] at e
      | cons => rfl
    have sz (s) : (rest s).length = c := by
      have e := len s
      rw [split_xs,List.length_cons] at e
      exact Nat.succ.inj e
    let run := fun z (s : Basis W X N) b =>
      simulate s v b (fun H => win (update H (a s) z) s) (rest s)
    let mass := fun z s => avg (branches (a s) z (t s)) (run z s)
    have rewrite_sim (s) : simulate s v (t s) (fun H => win H s) (xs s) =
        avg (enum (Fin N)) (fun z => mass z s) := by
      rw [split_xs,simulate]
    simp only [rewrite_sim]
    rw [← avg_sum _ _ mass]
    apply average_bound fpos
    intro z _
    obtain ⟨bs,proj,phys⟩ := schedules h a z
    have factor (s) : mass z s = avg (t::bs) (fun b => run z s (b s)) := by
      unfold mass branches
      rw [← proj,← List.map_cons (f := fun b : Family W X N => b s)]
      simp only [avg,List.map_map,List.length_map,Function.comp_def]
    change ((enum (Basis W X N)).map (mass z)).sum ≤ _
    rw [List.map_congr_left (fun s _ => factor s)]
    rw [← avg_sum (t::bs) _ (fun b s => run z s (b s))]
    apply average_bound (by simp)
    intro b hb
    let check := fun H s => win (update H (a s) z) s
    rcases List.mem_cons.mp hb with rfl | hb
    · exact ih h rest sz check
    · exact ih (phys b hb) rest sz check

end DFMS

open DFMS

/-- Sum of disjoint joint outcome probabilities. In particular no address
is sampled uniformly in place of measuring the query register. -/
def simulatorProb (A : RealQromAlg W X N) (xs : Basis W X N → List X)
    (win : Oracle X N → Basis W X N → Bool) :=
  ((enum (Basis W X N)).map fun s => simulate s (A.first.apply A.psi0)
    (A.steps.map original) (fun H => win H s) (xs s)).sum

private theorem avg_nn {l : List α} (pos : 0 < l.length) (f : α → Rat) (h : ∀ x, 0 ≤ f x) :
    0 ≤ avg l f := by
  simpa only [avg_const pos] using avg_mono pos (f := fun _ => 0) (g := f) (fun x _ => h x)

theorem simulatorProb_nonneg (A : RealQromAlg W X N) (xs : Basis W X N → List X)
    (win : Oracle X N → Basis W X N → Bool) : 0 ≤ simulatorProb A xs win := by
  apply sum_nn
  intro s
  suffices ∀ (t : List (Slot W X N)) (p : Oracle X N → Bool) (ys : List X),
      0 ≤ simulate s (A.first.apply A.psi0) t p ys from this _ _ _
  intro t p ys
  induction ys generalizing t p with
  | nil =>
    rw [simulate,weight]
    apply avg_nn opos
    intro H
    split
    · exact nn _
    · exact Rat.le_refl
  | cons a ys ih =>
    rw [simulate]
    apply avg_nn fpos
    intro z
    exact avg_nn (by rw [branch_count]; omega) _ (fun b => ih b _)

theorem simulatorProb_le_one (A : RealQromAlg W X N) (c : Nat)
    (xs : Basis W X N → List X) (size : ∀ s, (xs s).length = c)
    (win : Oracle X N → Basis W X N → Bool) : simulatorProb A xs win ≤ 1 := by
  have h := causal_total (original_causal A.steps) (A.first.apply A.psi0) c xs size win
  rw [A.first.unitary.norm,A.unit] at h
  exact h

theorem dfms_multiround_adaptive_measure_and_reprogram (A : RealQromAlg W X N)
    (c : Nat) (xs : Basis W X N → List X) (size : ∀ s, (xs s).length = c)
    (win : Oracle X N → Basis W X N → Bool) :
    winProb A win ≤ (2*(A.steps.length : Rat)+1)^(2*c) * simulatorProb A xs win := by
  unfold winProb normSqOn simulatorProb
  rw [avg_sum,← rsum_mul]
  apply rsum_le
  intro s _
  have h := DFMS.many s (A.first.apply A.psi0) (A.steps.map original) (fun H => win H s) (xs s)
  simp only [weight,exec_original,List.length_map,size,loss] at h
  exact h

theorem dfms_measure_and_reprogram_unconditional (A : RealQromAlg W X N)
    (out : Basis W X N → X) (accept : X → Fin N → Basis W X N → Bool) :
    let win := fun H s => accept (out s) (H (out s)) s
    winProb A win ≤ (2*(A.steps.length : Rat)+1)^2 * simulatorProb A (fun s => [out s]) win :=
  dfms_multiround_adaptive_measure_and_reprogram A 1 (fun s => [out s]) (fun _ => rfl) _

namespace Compressed

/-! Purify by retaining an unnormalised copy of the state for each H.
A uniform average in the squared norm supplies the normalisation. -/

abbrev TableState (X : Type) (N : Nat) (S : Type) := Oracle X N → Ket S

def P0 (a : X) (F : TableState X N α) : TableState X N α :=
  fun H s => mean (enum (Fin N)) fun z => F (update H a z) s

def Pperp (a : X) (F : TableState X N α) : TableState X N α :=
  fun H s => F H s - P0 a F H s

private theorem refresh (a : X) (f : Oracle X N → Rat) :
    avg (allOracles X N) (fun H => avg (enum (Fin N)) (fun z => f (update H a z))) =
      avg (allOracles X N) f := by
  simpa only [avg_const fpos] using oracle_swap a (fun H _ => f H)

omit [Register X] [NeZero N] in
@[simp] theorem P0_update (a : X) (F : TableState X N α) (H : Oracle X N) (z : Fin N) :
    P0 a F (update H a z) = P0 a F H := by funext s; simp [P0]

omit [Register X] in
theorem Pperp_initial (a : X) (v : Ket α) :
    Pperp (N := N) a (fun _ => v) = fun _ _ => 0 := by
  funext H s
  apply ext <;> simp [Pperp,P0,mean_const fpos,Rat.sub_eq_add_neg,Rat.add_neg_cancel]

omit [Register X] in
theorem P0_idem (a : X) (F : TableState X N α) : P0 a (P0 a F) = P0 a F := by
  funext H s
  unfold P0
  simp only [update_twice,mean_const fpos]

omit [Register X] in
theorem P0_perp (a : X) (F : TableState X N α) :
    P0 a (Pperp a F) = fun _ _ => 0 := by
  funext H s
  change mean _ (fun z => F (update H a z) s - P0 a F (update H a z) s) = _
  rw [mean_sub]
  change P0 a F H s - P0 a (P0 a F) H s = _
  rw [P0_idem]
  apply ext <;> simp [Rat.sub_eq_add_neg,Rat.add_neg_cancel]

omit [Register X] in
theorem Pperp_idem (a : X) (F : TableState X N α) : Pperp a (Pperp a F) = Pperp a F := by
  funext H s
  change Pperp a F H s - P0 a (Pperp a F) H s = _
  rw [P0_perp]
  apply ext <;> simp [Rat.sub_eq_add_neg,Rat.add_zero]

private theorem mean_re (l : List α) (v : Ket α) :
    (mean l v).re = avg l (fun x => (v x).re) := by
  simp only [mean,scale,ComplexQ.sum,avg,Rat.div_def,Rat.mul_comm]
private theorem mean_im (l : List α) (v : Ket α) :
    (mean l v).im = avg l (fun x => (v x).im) := by
  simp only [mean,scale,ComplexQ.sum,avg,Rat.div_def,Rat.mul_comm]

omit [Register X] [NeZero N] in
theorem P0_commute {a b : X} (ne : a ≠ b) (F : TableState X N α) :
    P0 a (P0 b F) = P0 b (P0 a F) := by
  funext H s
  apply ext <;> simp only [P0,mean_re,mean_im,update_commute _ ne] <;> rw [avg_swap]

omit [Register X] [NeZero N] in
private theorem P0_sub (a : X) (F G : TableState X N α) :
    P0 a (fun H s => F H s - G H s) = fun H s => P0 a F H s - P0 a G H s := by
  funext H s; exact mean_sub _ _ _

omit [Register X] [NeZero N] in
theorem Pperp_commute {a b : X} (ne : a ≠ b) (F : TableState X N α) :
    Pperp a (Pperp b F) = Pperp b (Pperp a F) := by
  funext H s
  unfold Pperp
  rw [P0_sub, P0_sub, P0_commute ne]
  apply ext <;> simp only [re_sub,im_sub] <;> grind only

private theorem orth_component (a : X) (F G : TableState X N α) (s : α)
    (u v : ComplexQ → Rat)
    (lin : ∀ f : Ket (Fin N), v (mean (enum (Fin N)) f) = avg (enum (Fin N)) fun z => v (f z))
    (zero : v 0 = 0) :
    avg (allOracles X N) (fun H => u (P0 a F H s) * v (Pperp a G H s)) = 0 := by
  rw [← refresh a]
  simp only [P0_update,avg_mul,← lin]
  change avg _ (fun H => u (P0 a F H s) * v (P0 a (Pperp a G) H s)) = _
  simp only [P0_perp,zero,Rat.mul_zero,avg_const opos]

/-- Orthogonality for the complex inner product on the oracle register. -/
theorem P0_orthogonal (a : X) (F G : TableState X N α) (s : α) :
    mean (allOracles X N) (fun H => conj (P0 a F H s) * Pperp a G H s) = 0 := by
  have r := fun u => orth_component a F G s u ComplexQ.re (mean_re _) rfl
  have i := fun u => orth_component a F G s u ComplexQ.im (mean_im _) rfl
  apply ext
  · rw [mean_re]
    change avg _ (fun H => (P0 a F H s).re * (Pperp a G H s).re -
      (-(P0 a F H s).im) * (Pperp a G H s).im) = 0
    simp only [Rat.neg_mul,Rat.sub_eq_add_neg,Rat.neg_neg,avg_add,r ComplexQ.re,
      i ComplexQ.im,Rat.add_zero]
  · rw [mean_im]
    change avg _ (fun H => (P0 a F H s).re * (Pperp a G H s).im +
      (-(P0 a F H s).im) * (Pperp a G H s).re) = 0
    rw [avg_add,i ComplexQ.re,r (fun z => -z.im),Rat.add_zero]

/-- Pythagoras on a single fibre. -/
private theorem variance {l : List α} (pos : 0 < l.length) (v : Ket α) :
    normSq (mean l v) + avg l (fun z => normSq (v z - mean l v)) =
      avg l (fun z => normSq (v z)) := by
  let m := mean l v
  have d (z : α) : normSq (v z - m) = normSq (v z) +
      (normSq m + ((-2*m.re)*(v z).re + (-2*m.im)*(v z).im)) := by
    simp only [normSq,re_sub,im_sub]; grind only
  change normSq m + avg l (fun z => normSq (v z - m)) = _
  simp only [d,avg_add,avg_const pos,avg_mul,← mean_re,← mean_im]
  unfold m normSq
  grind only

private theorem jensen {l : List α} (pos : 0 < l.length) (v : Ket α) :
    normSq (mean l v) ≤ avg l (fun z => normSq (v z)) := by
  rw [← variance pos]
  simpa only [Rat.add_zero] using plus (Rat.le_refl (a := normSq (mean l v)))
    (avg_nn pos (fun z => normSq (v z - mean l v)) (fun _ => nn _))

private theorem diff_le (u v c : ComplexQ) :
    normSq (u-v) ≤ 2*(normSq (u-c) + normSq (v-c)) := by
  have h := nn ((u-c)+(v-c))
  simp only [normSq,re_sub,im_sub,re_add,im_add] at *
  rw [Rat.le_iff_sub_nonneg]
  suffices 2*((u.re-c.re)*(u.re-c.re)+(u.im-c.im)*(u.im-c.im) +
      ((v.re-c.re)*(v.re-c.re)+(v.im-c.im)*(v.im-c.im))) -
      ((u.re-v.re)*(u.re-v.re)+(u.im-v.im)*(u.im-v.im)) =
      (u.re-c.re+(v.re-c.re))*(u.re-c.re+(v.re-c.re))+
      (u.im-c.im+(v.im-c.im))*(u.im-c.im+(v.im-c.im)) by rw [this]; exact h
  grind only

omit [NeZero N] in
private theorem reflect_mean (v : Ket (Fin N)) (y : Fin N) :
    mean (enum (Fin N)) (fun z => v (y-z)) = mean (enum (Fin N)) v := by
  have eq := reindex (enum (Fin N)) Register.nodup Register.full (y-·) (y-·)
    (reflect_fin y) (reflect_fin y)
  apply ext <;> simp only [mean,scale,ComplexQ.sum]
  · exact congrArg _ (eq (fun x => (v x).re))
  · exact congrArg _ (eq (fun x => (v x).im))

/-- For fixed workspace, address and other table entries, write v z y
for the fibre with table entry z and response y. The two means are
the uniform components before and after addition. Subtract their common
constant component before using the two-term square inequality. -/
theorem fibre_bound (v : Fin N → Ket (Fin N)) (z : Fin N) :
    let l := enum (Fin N)
    let m := fun y => mean l fun t => v t y
    let d := fun y => mean l fun t => v t (y-t)
    (l.map fun y => normSq (m (y-z) - d y)).sum ≤
      2 * avg l (fun t => normSqVec l (v t)) := by
  intro l m d
  let c := mean l m
  let r := fun t y => v t y - m y
  have h1 : (l.map fun y => normSq (m (y-z) - c)).sum ≤ normSqVec l m := by
    rw [shift_sum z (fun y => normSq (m y - c))]
    have h := variance (l := l) fpos m
    have le : avg l (fun y => normSq (m y - c)) ≤ avg l (fun y => normSq (m y)) := by
      rw [← h]
      simpa only [Rat.zero_add] using plus (nn c)
        (Rat.le_refl (a := avg l (fun y => normSq (m y - c))))
    unfold avg at le
    rw [Rat.div_def,Rat.div_def] at le
    exact Rat.le_of_mul_le_mul_right le (Rat.inv_pos.mpr (Rat.natCast_pos.mpr fpos))
  have h2 : (l.map fun y => normSq (d y - c)).sum ≤
      avg l (fun t => normSqVec l (r t)) := by
    have eq (y) : d y - c = mean l (fun t => r t (y-t)) := by
      unfold r
      rw [mean_sub,reflect_mean]
    simp only [eq]
    refine Rat.le_trans (rsum_le l _ _ (fun y _ => jensen fpos (fun t => r t (y-t)))) ?_
    rw [← avg_sum l l (fun t y => normSq (r t (y-t)))]
    apply avg_mono fpos
    intro t _
    rw [shift_sum t (fun y => normSq (r t y))]
    exact Rat.le_refl
  have total : normSqVec l m + avg l (fun t => normSqVec l (r t)) =
      avg l (fun t => normSqVec l (v t)) := by
    unfold normSqVec
    rw [avg_sum,avg_sum,← rsum_add]
    exact congrArg List.sum (List.map_congr_left fun y _ => variance fpos (fun t => v t y))
  refine Rat.le_trans (rsum_le l _ _ (fun y _ => diff_le (m (y-z)) (d y) c)) ?_
  rw [rsum_mul,rsum_add,← total]
  exact Rat.mul_le_mul_of_nonneg_left (plus h1 h2) (by decide)

abbrev Lift (W X : Type) (N : Nat) := TableState X N (Basis W X N)
abbrev Flag (X : Type) (N : Nat) := X → Fin N → Bool

def query (F : Lift W X N) : Lift W X N := fun H => qromOracle H (F H)
def work (g : Work W X N) (F : Lift W X N) : Lift W X N := fun H => g.apply (F H)

omit [NeZero N] in
theorem work_commutes (g : Work W X N) (a : X) (F : Lift W X N) :
    P0 a (work g F) = work g (P0 a F) := by
  funext H
  exact (g.unitary.map_mean Register.full (enum (Fin N)) (fun z => F (update H a z))).symm

omit [NeZero N] in
theorem work_perp (g : Work W X N) (a : X) (F : Lift W X N) :
    Pperp a (work g F) = work g (Pperp a F) := by
  funext H
  unfold Pperp
  rw [work_commutes]
  exact (g.unitary.sub Register.full _ _).symm

/-- The commutator with the uniform projection is precisely the new
contribution to the centred amplitude. It vanishes off the query address. -/
def contribution (F : Lift W X N) (a : X) : Lift W X N :=
  fun H s => query (P0 a F) H s - P0 a (query F) H s

omit [Register W] [Register X] [NeZero N] in
theorem off_address (F : Lift W X N) (a : X) (H : Oracle X N)
    (s : Basis W X N) (ne : s.2.1 ≠ a) : contribution F a H s = 0 := by
  apply ext <;> simp [contribution,query,qromOracle,P0,update,ne,
    Rat.sub_eq_add_neg,Rat.add_neg_cancel]

def energy (F : Lift W X N) :=
  avg (allOracles X N) fun H => normSqVec (enum (Basis W X N)) (F H)

/-- Sum of the squared marked components, one copy per address.
This is a potential. The product of a hit mask with Pperp need not
itself be a projection. -/
def marked (hit : Flag X N) (D : X → Lift W X N) :=
  avg (allOracles X N) fun H => ((enum (Basis W X N)).map fun s =>
    ((enum X).map fun a => bit (hit a (H a)) * normSq (D a H s)).sum).sum

def Sparse (hit : Flag X N) (e : Rat) :=
  ∀ a, avg (enum (Fin N)) (fun z => bit (hit a z)) ≤ e

private theorem bit_nn (b : Bool) : 0 ≤ bit b := by cases b <;> decide

omit [Register X] [DecidableEq X] [NeZero N] in
private theorem sparse_mul (hit : Flag X N) {e : Rat} (cap : Sparse hit e)
    (a : X) (r : Rat) (hr : 0 ≤ r) :
    avg (enum (Fin N)) (fun z => bit (hit a z) * r) ≤ e * r := by
  simp only [Rat.mul_comm _ r,avg_mul]
  exact Rat.mul_le_mul_of_nonneg_left (cap a) hr

omit [Register W] in
private theorem slice (F : Lift W X N) (hit : Flag X N) {e : Rat} (cap : Sparse hit e)
    (w : W) (a : X) :
    avg (allOracles X N) (fun H => ((enum (Fin N)).map fun y =>
      bit (hit a (H a)) * normSq (contribution F a H (w,a,y))).sum) ≤
    2*e * avg (allOracles X N) (fun H =>
      ((enum (Fin N)).map fun y => normSq (F H (w,a,y))).sum) := by
  rw [← refresh a, ← refresh a (fun H => ((enum (Fin N)).map fun y =>
    normSq (F H (w,a,y))).sum),← avg_mul]
  apply avg_mono opos
  intro H _
  let l := enum (Fin N)
  let v := fun z y => F (update H a z) (w,a,y)
  let r := avg l (fun t => normSqVec l (v t))
  have hr : 0 ≤ r := avg_nn fpos _ (fun _ => sum_nn l _ (fun _ => nn _))
  change _ ≤ 2*e*r
  rw [show 2*e*r = e*(2*r) by grind only]
  refine Rat.le_trans ?_ (sparse_mul hit cap a _ (Rat.mul_nonneg (by decide) hr))
  apply avg_mono fpos
  intro z _
  rw [update_at,rsum_mul]
  apply Rat.mul_le_mul_of_nonneg_left _ (bit_nn _)
  simp only [contribution,query,qromOracle,P0,update_at,update_twice]
  exact fibre_bound v z

omit [NeZero N] in
private theorem sum_single (a : X) (f : X → Rat) (h : ∀ b, a ≠ b → f b = 0) :
    ((enum X).map f).sum = f a := by
  rw [← single (enum X) Register.nodup a (Register.full _) (f a)]
  apply congrArg List.sum
  apply List.map_congr_left
  intro b _
  by_cases eq : b = a
  · simp [eq]
  · rw [ite_eq_right eq, h b (Ne.symm eq)]

theorem contribution_bound (F : Lift W X N)
    (hit : Flag X N) {e : Rat} (cap : Sparse hit e) :
    marked hit (contribution F) ≤ 2*e * energy F := by
  have reduce (H : Oracle X N) (s : Basis W X N) :
      ((enum X).map fun a => bit (hit a (H a)) * normSq (contribution F a H s)).sum =
      bit (hit s.2.1 (H s.2.1)) * normSq (contribution F s.2.1 H s) :=
    sum_single s.2.1 _ (fun b ne => by rw [off_address F b H s ne,norm_zero,Rat.mul_zero])
  simp only [marked,reduce,energy,normSqVec,sum_pair]
  rw [avg_sum,avg_sum,← rsum_mul]
  apply rsum_le
  intro w _
  rw [avg_sum,avg_sum,← rsum_mul]
  exact rsum_le _ _ _ (fun a _ => slice F hit cap w a)

private theorem marked_turn (hit : Flag X N) (g : Work W X N) (D : X → Lift W X N) :
    marked hit (fun a => work g (query (D a))) = marked hit D := by
  unfold marked
  congr 1
  funext H
  rw [swap,swap (enum (Basis W X N)) (enum X)]
  apply congrArg List.sum
  apply List.map_congr_left
  intro a _
  rw [rsum_mul,rsum_mul]
  exact congrArg _ ((g.unitary.norm _).trans ((qromOracle_isUnitary H).norm (D a H)))

private theorem marked_work (hit : Flag X N) (g : Work W X N) (D : X → Lift W X N) :
    marked hit (fun a => work g (D a)) = marked hit D := by
  unfold marked
  congr 1
  funext H
  rw [swap,swap (enum (Basis W X N)) (enum X)]
  apply congrArg List.sum
  apply List.map_congr_left
  intro a _
  rw [rsum_mul,rsum_mul]
  exact congrArg _ (g.unitary.norm (D a H))

/-- Propagate a separate vector for each time the centred component
could have been created. The sum is coherent, even for repeated queries. -/
private theorem histories (v : State W X N) (unit : normSqVec (enum (Basis W X N)) v = 1)
    (hit : Flag X N) {e : Rat} (cap : Sparse hit e) (t : List (Work W X N)) :
    let F := fun H => evolve v H t
    ∃ ds : List (X → Lift W X N), ds.length = t.length ∧
      (∀ a H s, Pperp a F H s = ComplexQ.sum ds fun D => D a H s) ∧
      ∀ D ∈ ds, marked hit D ≤ 2*e := by
  induction t with
  | nil =>
    refine ⟨[],rfl,?_,by simp⟩
    intro a H s
    change Pperp a (fun _ => v) H s = 0
    rw [Pperp_initial]
  | cons g t ih =>
    obtain ⟨ds,len,eq,bd⟩ := ih
    let F := fun H => evolve v H t
    let new := fun a => work g (contribution F a)
    let old := fun (D : X → Lift W X N) a => work g (query (D a))
    refine ⟨new :: ds.map old,by simp [len],?_,?_⟩
    · intro a H s
      change Pperp a (work g (query F)) H s = _
      have decomp : Pperp a (query F) H = fun u => contribution F a H u +
          ComplexQ.sum ds (fun D => query (D a) H u) := by
        funext u
        let y := (u.1,u.2.1,u.2.2 - H u.2.1)
        change Pperp a (query F) H u = contribution F a H u + ComplexQ.sum ds (fun D => D a H y)
        rw [← eq]
        change query F H u - P0 a (query F) H u =
          (query (P0 a F) H u - P0 a (query F) H u) + (F H y - P0 a F H y)
        change F H y - _ = (P0 a F H y - _) + _
        apply ext <;> simp only [re_sub,im_sub,re_add,im_add] <;> grind only
      rw [work_perp]
      change g.apply (Pperp a (query F) H) s = _
      rw [decomp,g.unitary.add Register.full,g.unitary.map_sum Register.full]
      apply ext <;> simp only [ComplexQ.sum,List.map_cons,List.sum_cons,List.map_map,
        Function.comp_def,re_add,im_add,new,old,work]
    · intro D hD
      rcases List.mem_cons.mp hD with rfl | hD
      · unfold new
        rw [marked_work]
        have b := contribution_bound F hit cap
        simpa only [energy,F,evolve_norm,unit,avg_const opos,Rat.mul_one] using b
      · obtain ⟨D,hd,rfl⟩ := List.mem_map.mp hD
        unfold old
        rw [marked_turn]
        exact bd D hd

private theorem uniform_output (F : Lift W X N) (hit : Flag X N) {e : Rat} (cap : Sparse hit e)
    (out : Basis W X N → X) :
    avg (allOracles X N) (fun H => ((enum (Basis W X N)).map fun s =>
      bit (hit (out s) (H (out s))) * normSq (P0 (out s) F H s)).sum) ≤ e * energy F := by
  unfold energy normSqVec
  rw [avg_sum,avg_sum,← rsum_mul]
  apply rsum_le
  intro s _
  let a := out s
  rw [← refresh a,← refresh a (fun H => normSq (F H s)),← avg_mul]
  apply avg_mono opos
  intro H _
  simp only [show out s = a from rfl,update_at,P0_update]
  refine Rat.le_trans (sparse_mul hit cap a _ (nn _)) ?_
  have hn : 0 ≤ e := Rat.le_trans (avg_nn fpos _ (fun _ => bit_nn _)) (cap a)
  exact Rat.mul_le_mul_of_nonneg_left (jensen fpos _) hn

def selected (hit : Flag X N) (out : Basis W X N → X) (D : X → Lift W X N) :=
  avg (allOracles X N) fun H => ((enum (Basis W X N)).map fun s =>
    bit (hit (out s) (H (out s))) * normSq (D (out s) H s)).sum

private theorem selected_le (hit : Flag X N) (out : Basis W X N → X) (D : X → Lift W X N) :
    selected hit out D ≤ marked hit D := by
  apply avg_mono opos
  intro H _
  apply rsum_le
  intro s _
  exact term_le (enum X) (fun a => bit (hit a (H a)) * normSq (D a H s))
    (fun _ => Rat.mul_nonneg (bit_nn _) (nn _)) (out s) (Register.full _)

theorem compressed_bound (A : RealQromAlg W X N) (hit : Flag X N) {e : Rat}
    (cap : Sparse hit e) (out : Basis W X N → X) :
    winProb A (fun H s => hit (out s) (H (out s))) ≤
      ((A.steps.length : Rat)+1)^2 * (2*e) := by
  have unit := (A.first.unitary.norm A.psi0).trans A.unit
  obtain ⟨ds,len,eq,bd⟩ := histories _ unit hit cap A.steps
  let F := runQrom A
  let ts := (fun a => P0 a F) :: ds
  have sz : (ts.length : Rat) = (A.steps.length : Rat)+1 := by simp [ts,len]
  have dec (a H s) : F H s = ComplexQ.sum ts (fun D => D a H s) := by
    change F H s = P0 a F H s + ComplexQ.sum ds (fun D => D a H s)
    rw [← eq]
    change F H s = P0 a F H s + (F H s - P0 a F H s)
    apply ext <;> simp only [re_add,im_add,re_sub,im_sub] <;> grind only
  have upper (D) (h : D ∈ ts) : selected hit out D ≤ 2*e := by
    rcases List.mem_cons.mp h with rfl | h
    · have b := uniform_output F hit cap out
      have norm : energy F = 1 := by simp only [energy,F,runQrom_unit,avg_const opos]
      rw [norm,Rat.mul_one] at b
      have hn := Rat.le_trans (avg_nn opos _ (fun _ => sum_nn _ _
        (fun _ => Rat.mul_nonneg (bit_nn _) (nn _)))) b
      exact Rat.le_trans b (by grind only)
    · exact Rat.le_trans (selected_le hit out D) (bd D h)
  have sumBd := rsum_le ts (selected hit out) (fun _ => 2*e) upper
  rw [rsum_const] at sumBd
  rw [← sz,Rat.pow_succ,Rat.pow_one,Rat.mul_assoc]
  refine Rat.le_trans ?_ (Rat.mul_le_mul_of_nonneg_left sumBd Rat.natCast_nonneg)
  unfold selected
  rw [← avg_sum,← avg_mul]
  apply avg_mono opos
  intro H _
  rw [swap ts,← rsum_mul]
  apply rsum_le
  intro s _
  let a := out s
  change (if hit a (H a) then normSq (F H s) else 0) ≤ _
  rw [dec a]
  cases h : hit a (H a) <;> simp only [show out s = a from rfl,bit,Bool.false_eq_true,
    ↓reduceIte,Rat.one_mul,Rat.zero_mul,rsum_const,Rat.mul_zero]
  · exact Rat.le_refl
  · exact cauchy_sum ts _

end Compressed
end Quantum

open Quantum Quantum.ComplexQ Quantum.Compressed

variable {W X : Type} {N : Nat} [Register W] [Register X] [DecidableEq X] [NeZero N]

theorem quantum_rbr_step_amplitude_transition_bound (F : Lift W X N)
    (hit : Flag X N) {e : Rat} (cap : Sparse hit e) :
    marked hit (contribution F) ≤ 2*e * energy F :=
  Compressed.contribution_bound F hit cap

theorem zhandry_compressed_oracle_rbr_true_qrom_bound (A : RealQromAlg W X N)
    (hit : Flag X N) {e : Rat} (cap : Sparse hit e) (out : Basis W X N → X) :
    winProb A (fun H s => hit (out s) (H (out s))) ≤
      ((A.steps.length : Rat)+1)^2 * (2*e) :=
  compressed_bound A hit cap out

/-! Uniform decoding of the public coins. A common multiple of the round
alphabet lengths permits one addition oracle. Repetitions are elementary
outcomes, so this also works for non-injective encodings. -/

private def copies (l : List α) (k : Nat) := (List.replicate k l).flatten

private theorem copies_succ (l : List α) (k : Nat) : copies l (k+1) = l ++ copies l k := by
  simp [copies,List.replicate_succ]

private theorem copies_len (l : List α) (k : Nat) : (copies l k).length = l.length * k := by
  induction k with
  | zero => simp [copies]
  | succ k ih => rw [copies_succ,List.length_append,ih,Nat.mul_succ,Nat.add_comm]

private theorem copies_sum (l : List α) (k : Nat) (f : α → Rat) :
    ((copies l k).map f).sum = k * (l.map f).sum := by
  induction k with
  | zero => simp [copies]
  | succ k ih =>
    rw [copies_succ,List.map_append,List.sum_append,ih,Rat.natCast_add,Rat.add_mul,
      Rat.natCast_ofNat,Rat.one_mul,Rat.add_comm]

private theorem get_enum (l : List α) (n : Nat) (h : n = l.length) :
    (enum (Fin n)).map (fun i => l.get (Fin.cast h i)) = l := by
  subst n
  change (List.ofFn (fun i : Fin l.length => i)).map (fun i => l.get i) = l
  rw [List.map_ofFn]; exact List.ofFn_getElem

def decode (l : List α) (k : Nat) (sz : N = l.length * k) (z : Fin N) : α :=
  (copies l k).get (Fin.cast (sz.trans (copies_len l k).symm) z)

theorem decode_uniform (l : List α) (k : Nat) (sz : N = l.length * k)
    (f : α → Rat) : avg (enum (Fin N)) (fun z => f (decode l k sz z)) = avg l f := by
  have pos : 0 < N := Nat.pos_of_ne_zero (NeZero.ne N)
  have hp : 0 < k := Nat.pos_of_ne_zero fun h => by simp [h] at sz; omega
  have len : (enum (Fin N)).length = N := List.length_finRange
  change avg (enum (Fin N)) (f ∘ decode l k sz) = _
  unfold avg decode
  rw [← List.map_map, get_enum, copies_sum,len,sz,Rat.natCast_mul]
  have hl : 0 < (l.length : Rat) := Rat.natCast_pos.mpr
    (Nat.pos_of_ne_zero fun h => by simp [h] at sz; omega)
  have hk := Rat.natCast_pos.mpr hp
  have cancel {x y : Rat} (eq : x * (l.length * (k : Rat)) = y * (l.length * (k : Rat))) :
      x = y := by
    have hn := Rat.ne_of_gt (Rat.mul_pos hl hk)
    rw [← Rat.mul_div_cancel (a := x) hn,eq,Rat.mul_div_cancel hn]
  apply cancel
  rw [Rat.div_mul_cancel (Rat.ne_of_gt (Rat.mul_pos hl hk)),
    ← Rat.mul_assoc, Rat.div_mul_cancel (Rat.ne_of_gt hl),Rat.mul_comm]

/-- An oracle address encodes the full preceding transcript and next
message. Prefixes store the actual addresses as well as decoded coins.
The length is the round tag. Unused addresses may have arbitrary data. -/
structure Experiment (P : RBRProtocol) (W X : Type) [Register W] [Register X]
    (N : Nat) [NeZero N] where
  alg : RealQromAlg W X N
  prior : X → List (X × P.Ch)
  msg : X → P.Msg
  addr : Basis W X N → Nat → X
  claim : Basis W X N → Nat → P.Ch
  repeats : Nat → Nat
  size : ∀ i, i < P.r → N = (P.coins i).length * repeats i

/-- A single response modulus that works for every valid round. -/
def alphabet (P : RBRProtocol) (k : Nat) :=
  ((List.range k).map fun i => (P.coins i).length).prod

theorem alphabet_spec (P : RBRProtocol) (k : Nat) (hk : k ≤ P.r) :
    0 < alphabet P k ∧ ∀ i, i < k → (P.coins i).length ∣ alphabet P k := by
  induction k with
  | zero => simp [alphabet]
  | succ k ih =>
    obtain ⟨pos,dvd⟩ := ih (by omega)
    have eq : alphabet P (k+1) = alphabet P k * (P.coins k).length := by
      simp [alphabet,List.range_succ,List.prod_append]
    rw [eq]
    refine ⟨Nat.mul_pos pos (P.positive k hk),fun i hi => ?_⟩
    by_cases h : i = k
    · subst i; exact Nat.dvd_mul_left _ _
    · exact Nat.dvd_trans (dvd i (by omega)) (Nat.dvd_mul_right _ _)

instance (P : RBRProtocol) : NeZero (alphabet P P.r) :=
  ⟨Nat.ne_of_gt (alphabet_spec P _ (Nat.le_refl _)).1⟩

namespace Experiment

/-- Construct the uniform decoder directly from the protocol. -/
def uniform (P : RBRProtocol) (alg : RealQromAlg W X (alphabet P P.r))
    (prior : X → List (X × P.Ch)) (msg : X → P.Msg)
    (addr : Basis W X (alphabet P P.r) → Nat → X)
    (claim : Basis W X (alphabet P P.r) → Nat → P.Ch) :
    Experiment P W X (alphabet P P.r) where
  alg := alg
  prior := prior
  msg := msg
  addr := addr
  claim := claim
  repeats i := alphabet P P.r / (P.coins i).length
  size i hi := (Nat.mul_div_cancel' ((alphabet_spec P _ (Nat.le_refl _)).2 i hi)).symm

variable (E : Experiment P W X N)

def path (s : Basis W X N) (i : Nat) : List (X × P.Ch) :=
  ((List.range i).map (fun j => (E.addr s j,E.claim s j))).reverse

omit [DecidableEq X] in
theorem path_succ (s : Basis W X N) (i : Nat) :
    E.path s (i+1) = (E.addr s i,E.claim s i) :: E.path s i := by
  simp [path,List.range_succ]

def traceOf (p : List (X × P.Ch)) : P.Trace := p.map fun x => (E.msg x.1,x.2)
def tr (s : Basis W X N) (i : Nat) := E.traceOf (E.path s i)

omit [DecidableEq X] in
@[simp] theorem path_len (s : Basis W X N) (i : Nat) : (E.path s i).length = i := by
  simp [path]

def Valid (H : Oracle X N) (s : Basis W X N) : Prop :=
  ∀ i, (hi : i < P.r) → E.prior (E.addr s i) = E.path s i ∧
    E.claim s i = decode (P.coins i) (E.repeats i) (E.size i hi) (H (E.addr s i))

omit [DecidableEq X] in
theorem tag {H : Oracle X N} {s : Basis W X N} (ok : E.Valid H s)
    {i : Nat} (hi : i < P.r) : (E.prior (E.addr s i)).length = i := by
  rw [(ok i hi).1,path_len]

omit [DecidableEq X] in
theorem separated {H : Oracle X N} {s : Basis W X N} (ok : E.Valid H s)
    {i j : Nat} (hi : i < P.r) (hj : j < P.r) (ne : i ≠ j) :
    E.addr s i ≠ E.addr s j := by
  intro e
  exact ne ((E.tag ok hi).symm.trans ((congrArg (fun x => (E.prior x).length) e).trans (E.tag ok hj)))

theorem later_preserves {H : Oracle X N} {s : Basis W X N} (ok : E.Valid H s)
    {i j : Nat} (lt : i < j) (hj : j < P.r) (z : Fin N) :
    update H (E.addr s j) z (E.addr s i) = H (E.addr s i) :=
  ite_eq_right (E.separated ok (Nat.lt_trans lt hj) hj (Nat.ne_of_lt lt))

omit [DecidableEq X] in
/-- If the simulator reads a later address first, it already knows each
earlier address and the claimed public coin. These can be submitted in
protocol order. Inconsistent guesses are rejected by Valid. -/
theorem prefix_readout {H : Oracle X N} {s : Basis W X N} (ok : E.Valid H s)
    {j : Nat} (hj : j < P.r) :
    (E.prior (E.addr s j)).reverse =
    (List.range j).map (fun i => (E.addr s i,E.claim s i)) := by
  rw [(ok j hj).1]
  simp [path]

open Classical in
noncomputable def success (H : Oracle X N) (s : Basis W X N) :=
  decide (E.Valid H s) && P.accept (E.tr s P.r)

noncomputable def early (cut : Nat) (H : Oracle X N) (s : Basis W X N) :=
  E.success H s && !P.doomed (E.tr s cut)

def hit (cut : Nat) (x : X) (z : Fin N) : Bool :=
  let p := E.prior x
  if h : p.length < P.r then
    decide (cut ≤ p.length) && P.doomed (E.traceOf p) &&
      P.escape (E.traceOf p) (E.msg x)
        (decode (P.coins p.length) (E.repeats p.length) (E.size _ h) z)
  else false

omit [DecidableEq X] in
theorem sparse (sound : P.Sound) (cut : Nat) {e : Rat} (he : 0 ≤ e)
    (cap : ∀ i, i < P.r → cut ≤ i → P.eps i ≤ e) : Sparse (E.hit cut) e := by
  intro x
  let p := E.prior x
  let t := E.traceOf p
  have len : t.length = p.length := List.length_map _
  by_cases hi : p.length < P.r
  · by_cases hd : cut ≤ p.length ∧ P.Doomed t
    · have step := sound.sparse t (E.msg x) (by omega) hd.2
      rw [len] at step
      have eq (z : Fin N) : E.hit cut x z =
          P.escape t (E.msg x) (decode (P.coins p.length) (E.repeats _) (E.size _ hi) z) := by
        simp only [hit,show E.prior x = p from rfl,dite_eq_left hi,decide_eq_true hd.1,
          show P.doomed (E.traceOf p) = true from hd.2,Bool.true_and]
        rfl
      simp only [eq]
      rw [decode_uniform _ _ _ (fun z => bit (P.escape t (E.msg x) z))]
      refine Rat.le_trans ?_ (cap _ hi hd.1)
      rw [avg,indicator_sum,RBRProtocol.eps,Rat.div_def,Rat.div_def]
      exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr step)
        (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.natCast_pos.mpr (P.positive _ hi))))
    · have no : (decide (cut ≤ p.length) && P.doomed (E.traceOf p)) = false := by
        apply Bool.eq_false_iff.mpr
        intro h
        exact hd ⟨of_decide_eq_true (Bool.and_eq_true_iff.mp h).1,(Bool.and_eq_true_iff.mp h).2⟩
      simpa only [hit,show E.prior x = p from rfl,dite_eq_left hi,no,Bool.false_and,bit_false,
        avg_const Quantum.fpos] using he
  · simpa only [hit,show E.prior x = p from rfl,dite_eq_right hi,bit_false,avg_const Quantum.fpos] using he

/-- Selection uses only the output, independent of the table. -/
def witness (s : Basis W X N) : Nat → X
  | 0 => s.2.1
  | i+1 => if P.doomed (E.tr s i) then E.addr s i else witness s i

omit [DecidableEq X] in
private theorem escaped (H : Oracle X N) (s : Basis W X N) (ok : E.Valid H s)
    (cut : Nat) (before : P.Doomed (E.tr s cut)) (n : Nat) (lo : cut ≤ n) (hi : n ≤ P.r)
    (after : ¬ P.Doomed (E.tr s n)) :
    E.hit cut (E.witness s n) (H (E.witness s n)) := by
  induction n with
  | zero => exact False.elim (after (by simpa [Nat.eq_zero_of_le_zero lo] using before))
  | succ n ih =>
    have lt : cut ≤ n := by
      by_cases eq : cut = n+1
      · exact False.elim (after (eq ▸ before))
      · omega
    by_cases d : P.Doomed (E.tr s n)
    · have hd : P.doomed (E.tr s n) = true := d
      have ha : P.escape (E.tr s n) (E.msg (E.addr s n)) (E.claim s n) := by
        unfold RBRProtocol.escape
        rw [Bool.not_eq_true']
        have last : E.tr s (n+1) = (E.msg (E.addr s n),E.claim s n) :: E.tr s n := by
          rw [tr,path_succ]; rfl
        rw [last] at after
        exact Bool.eq_false_iff.mpr after
      rw [witness,ite_eq_left hd]
      unfold hit
      simp only [(ok n hi).1,path_len,show n < P.r from hi,↓reduceDIte,decide_eq_true lt,
        Bool.true_and]
      rw [← (ok n hi).2]
      exact Bool.and_eq_true_iff.mpr ⟨hd,ha⟩
    · unfold RBRProtocol.Doomed at d
      rw [witness,ite_eq_right d]
      exact ih lt (by omega) d

end Experiment

private theorem event_mono (A : RealQromAlg W X N)
    {f g : Oracle X N → Basis W X N → Bool} (h : ∀ H s, f H s → g H s) :
    winProb A f ≤ winProb A g := by
  apply avg_mono Quantum.opos
  intro H _
  apply rsum_le
  intro s _
  by_cases b : f H s
  · rw [ite_eq_left b,ite_eq_left (h H s b)]; exact Rat.le_refl
  · rw [ite_eq_right b]; split
    · exact nn _
    · exact Rat.le_refl

private theorem event_union (A : RealQromAlg W X N)
    {f g k : Oracle X N → Basis W X N → Bool} (h : ∀ H s, f H s → g H s ∨ k H s) :
    winProb A f ≤ winProb A g + winProb A k := by
  unfold winProb normSqOn
  rw [← avg_add]
  apply avg_mono Quantum.opos
  intro H _
  rw [← rsum_add]
  apply rsum_le
  intro s _
  have aux := h H s
  have hn := nn (runQrom A H s)
  cases hf : f H s <;> cases hg : g H s <;> cases hk : k H s <;>
    simp_all only [Bool.false_eq_true,↓reduceIte,Rat.zero_add,Rat.add_zero] <;> grind only

namespace Experiment
variable (E : Experiment P W X N)

theorem verified (sound : P.Sound) (cut : Nat) (lo : cut ≤ P.r)
    {e : Rat} (he : 0 ≤ e) (cap : ∀ i, i < P.r → cut ≤ i → P.eps i ≤ e) :
    winProb E.alg E.success ≤ winProb E.alg (E.early cut) +
      ((E.alg.steps.length : Rat)+1)^2 * (2*e) := by
  have bound := zhandry_compressed_oracle_rbr_true_qrom_bound E.alg (E.hit cut)
    (E.sparse sound cut he cap) (fun s => E.witness s P.r)
  classical
  refine Rat.le_trans (event_union E.alg ?_) (Rat.add_le_add_left.mpr bound)
  intro H s win
  by_cases d : P.Doomed (E.tr s cut)
  · obtain ⟨ok,acc⟩ := Bool.and_eq_true_iff.mp win
    have len : (E.tr s P.r).length = P.r := by simp [tr,traceOf]
    exact .inr (E.escaped H s (of_decide_eq_true ok) cut d _ lo (Nat.le_refl _)
      (sound.finish _ len acc))
  · left
    simp [early,win,Bool.eq_false_iff.mpr d]

theorem straightline (sound : P.Sound) {e : Rat} (he : 0 ≤ e)
    (cap : ∀ i, i < P.r → P.eps i ≤ e) :
    winProb E.alg E.success ≤ ((E.alg.steps.length : Rat)+1)^2 * (2*e) := by
  have vanish : winProb E.alg (E.early 0) = 0 := by
    have h (H s) : E.early 0 H s = false := by
      simp [early,tr,traceOf,path,show P.doomed [] = true from sound.start]
    simp only [winProb,normSqOn,h,Bool.false_eq_true,↓reduceIte,
      rsum_const,Rat.mul_zero,avg_const Quantum.opos]
  simpa only [vanish,Rat.zero_add] using E.verified sound 0 (Nat.zero_le _) he (fun i hi _ => cap i hi)

def targets (cut : Nat) (s : Basis W X N) := (List.range cut).map (E.addr s)

omit [DecidableEq X] in
theorem targets_nodup {H : Oracle X N} {s : Basis W X N} (ok : E.Valid H s)
    {cut : Nat} (lo : cut ≤ P.r) : (E.targets cut s).Nodup := by
  apply List.pairwise_map.mpr
  apply (List.nodup_range (n := cut)).imp_of_mem
  intro i j hi hj ne
  exact E.separated ok (Nat.lt_of_lt_of_le (List.mem_range.mp hi) lo)
    (Nat.lt_of_lt_of_le (List.mem_range.mp hj) lo) ne

/-- This is the probability of the simulator with independently drawn
challenges. A query for a later opening may occur first. Its full prefix
gives the earlier inputs by prefix_readout. On every accepted branch
the round tags are distinct and Valid checks all earlier guesses. -/
noncomputable def openingProbability (cut : Nat) :=
  simulatorProb E.alg (E.targets cut) (E.early cut)

theorem openingProbability_bounds (cut : Nat) :
    0 ≤ E.openingProbability cut ∧ E.openingProbability cut ≤ 1 :=
  ⟨simulatorProb_nonneg E.alg _ _, simulatorProb_le_one E.alg cut (E.targets cut)
    (fun s => by simp [targets]) _⟩

theorem adaptive (sound : P.Sound) (cut : Nat) (lo : cut ≤ P.r)
    {e : Rat} (he : 0 ≤ e) (cap : ∀ i, i < P.r → cut ≤ i → P.eps i ≤ e) :
    winProb E.alg E.success ≤ (2*(E.alg.steps.length : Rat)+1)^(2*cut) *
      E.openingProbability cut + ((E.alg.steps.length : Rat)+1)^2 * (2*e) :=
  Rat.le_trans (E.verified sound cut lo he cap) (Rat.add_le_add_right.mpr
    (dfms_multiround_adaptive_measure_and_reprogram E.alg cut (E.targets cut)
      (fun s => by simp [targets]) (E.early cut)))

end Experiment

/-! The two commitment games. A collision must exhibit two short openings
of the same commitment. On agreement the verifier evaluates the pinned
discrepancy transcript and checks its oracle answers. -/

structure CommitmentKey where
  main : Key
  blind : Mat
  width : Nat
  bound : Nat

def CommitmentKey.Opens (k : CommitmentKey) (n : Nat) (c w r : Vec) : Prop :=
  Small n k.bound w ∧ Small k.width k.bound r ∧
  ∀ j, j < k.main.rows →
    (ip n (k.main.A j) w + ip k.width (k.blind j) r) % (k.main.q : Int) = c j

def CommitmentKey.InjectiveOnShort (k : CommitmentKey) (n : Nat) : Prop :=
  ∀ c w r w' r', k.Opens n c w r → k.Opens n c w' r' →
    (∀ j, j < n → w j = w' j) ∧ (∀ j, j < k.width → r j = r' j)

/-- Basis measurements may include coins for key generation. The reference
opening is fixed before the projection challenge. -/
structure Measurement (Ω : Type) where
  key : Ω → CommitmentKey
  C : Ω → Mat
  refBlind : Ω → Mat
  w : Ω → Mat
  r : Ω → Mat
  win : Ω → Bool

namespace Measurement

def Same (v : Measurement α) (a : Anchor) (x : α) : Prop :=
  ∀ i, i < a.gp.K →
    (∀ j, j < a.gp.M → v.w x i j = a.canonical i j) ∧
    (∀ j, j < (v.key x).width → v.r x i j = v.refBlind x i j)

open Classical in
noncomputable def collision (v : Measurement α) (a : Anchor) (x : α) :=
  v.win x && !decide (v.Same a x)

def OpensBoth (v : Measurement α) (a : Anchor) (x : α) : Prop :=
  ∀ i, i < a.gp.K →
    (v.key x).Opens a.gp.M (v.C x i) (v.w x i) (v.r x i) ∧
    (v.key x).Opens a.gp.M (v.C x i) (a.canonical i) (v.refBlind x i)

variable {fresh : Bool} (v : Measurement (Basis W X N)) (a : Anchor)
    (E : Experiment (a.protocol fresh) W X N)

open Classical in
noncomputable def pairCollision (s : Basis W X N) :=
  v.collision a s && decide (v.OpensBoth a s)

open Classical in
/-- The measured hybrid gives the adversary a win on any valid collision.
The same upper bound applies to any stricter check on that branch. -/
noncomputable def measuredWin (H : Oracle X N) (s : Basis W X N) :=
  v.win s && decide (v.OpensBoth a s) && (!decide (v.Same a s) || E.success H s)

theorem injective_transfer (inj : ∀ s, (v.key s).InjectiveOnShort a.gp.M) :
    winProb E.alg (v.measuredWin a E) ≤ winProb E.alg E.success := by
  classical
  apply event_mono
  intro H s hw
  obtain ⟨ok,check⟩ := Bool.and_eq_true_iff.mp hw
  have pair : v.OpensBoth a s := of_decide_eq_true (Bool.and_eq_true_iff.mp ok).2
  have same : v.Same a s := fun i hi => inj s _ _ _ _ _ (pair i hi).1 (pair i hi).2
  simpa [same] using check

theorem binding_transfer :
    winProb E.alg (v.measuredWin a E) ≤
      winProb E.alg (fun _ => v.pairCollision a) + winProb E.alg E.success := by
  classical
  apply event_union
  intro H s hw
  obtain ⟨ok,check⟩ := Bool.and_eq_true_iff.mp hw
  rcases Bool.or_eq_true_iff.mp check with diff | pass
  · obtain ⟨win,pair⟩ := Bool.and_eq_true_iff.mp ok
    exact .inl (Bool.and_eq_true_iff.mpr ⟨Bool.and_eq_true_iff.mpr ⟨win,diff⟩,pair⟩)
  · exact .inr pass

end Measurement

private theorem frac_nonneg (r : Frac) : 0 ≤ value r := by
  rw [value, Rat.div_def]
  exact Rat.mul_nonneg Rat.natCast_nonneg
    (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.natCast_pos.mpr r.pos)))

private theorem check_cap (a : Anchor) (fresh : Bool) (i : Nat) (hi : 2 ≤ i) :
    (a.protocol fresh).eps i ≤ value scRate := by
  refine Rat.le_trans (a.eps_rate fresh i) ?_
  match i with
  | 0 | 1 => omega
  | 2 =>
    cases fresh
    · exact Rat.le_refl
    · exact value_mono (a := a.rate .mixing) (b := scRate)
        (Nat.mul_le_mul_right (p^3) (show 2 ≤ 3 by decide))
  | _+3 => exact Rat.le_refl


/-- The projection and Gram challenges are the two opening rounds. The
optional mixer and all field checks are covered by the compressed bound.
The opening term is an explicit probability, with no fork sequence. -/
theorem spliff_composed_multiround_qrom_soundness
    (a : Anchor) (pin : a.Pinned) (hB : 0 < a.B) (ht : 1 ≤ a.gp.tau)
    (bad : a.FalseOpening) (fresh : Bool)
    (E : Experiment (a.protocol fresh) W X N) :
    winProb E.alg E.success ≤
      (2*(E.alg.steps.length : Rat)+1)^(2*2) * E.openingProbability 2 +
        ((E.alg.steps.length : Rat)+1)^2 * (2*value scRate) := by
  have lo : 2 ≤ (a.protocol fresh).r := by
    change 2 ≤ a.rounds fresh
    unfold Anchor.rounds; omega
  exact E.adaptive (a.sound pin hB ht bad fresh) 2 lo (frac_nonneg _)
    (fun i _ hi => check_cap a fresh i hi)


/-! The deployed route below never switches keys. Counting applies to the
whole short box, including the blinding coordinates. It characterizes the
capacity obstruction only. A zero matrix can meet the size test and still
identify distinct short inputs. -/
namespace CommitmentKey

def joinVec (n : Nat) (w r : Vec) : Vec := fun i => if i < n then w i else r (i-n)

def joint (k : CommitmentKey) (n : Nat) : Key :=
  { k.main with A := fun j => joinVec n (k.main.A j) (k.blind j) }

private theorem join_ip (n m : Nat) (a b w r : Vec) :
    ip (n+m) (joinVec n a b) (joinVec n w r) = ip n a w + ip m b r := by
  induction m with
  | zero =>
    simp only [ip, Nat.add_zero, sumR, Int.add_zero]
    apply sumR_congr_ext
    intro i hi
    simp [joinVec,hi]
  | succ m ih =>
    unfold ip at *
    rw [Nat.add_succ, sumR, ih, sumR, Int.add_assoc]
    simp [joinVec, Nat.not_lt.mpr (Nat.le_add_right n m)]

theorem packed {k : CommitmentKey} {n : Nat} {c w r : Vec} (h : k.Opens n c w r) :
    Small (n+k.width) k.bound (joinVec n w r) ∧
    ∀ j, j < k.main.rows → (k.joint n).apply (n+k.width) (joinVec n w r) j = c j := by
  constructor
  · intro i hi
    unfold joinVec
    split
    · exact h.1 i ‹_›
    · exact h.2.1 _ (by omega)
  · intro j hj
    unfold Key.apply joint
    simp only [join_ip]
    exact h.2.2 j hj

/-- The exact cardinalities come from enumerating all base-(2b+1) strings
and all base-q images. No entropy or asymptotic estimate is involved. -/
theorem InjectiveOnShort.capacity {k : CommitmentKey} {n : Nat}
    (inj : k.InjectiveOnShort n) (hq : 0 < k.main.q) :
    (2*k.bound+1)^(n+k.width) ≤ k.main.q^k.main.rows := by
  letI : NeZero k.main.q := ⟨Nat.ne_of_gt hq⟩
  let D := Oracle (Fin (n+k.width)) (2*k.bound+1)
  let v (x : D) : Vec := fun i =>
    if h : i < n+k.width then ((x ⟨i,h⟩).val : Int) - k.bound else 0
  let w (x : D) : Vec := v x
  let r (x : D) : Vec := fun j => v x (n+j)
  let c (x : D) : Vec := fun j =>
    (ip n (k.main.A j) (w x) + ip k.width (k.blind j) (r x)) % (k.main.q : Int)
  have sm (x : D) (i : Nat) : (v x i).natAbs ≤ k.bound := by
    unfold v
    split
    · next h => have := (x ⟨i,h⟩).isLt; omega
    · simp
  have valid (x : D) : k.Opens n (c x) (w x) (r x) :=
    ⟨fun i _ => sm x i, fun i _ => sm x (n+i), fun _ _ => rfl⟩
  have pos : 0 < (k.main.q : Int) := by omega
  have range (x : D) (i : Nat) : 0 ≤ c x i ∧ c x i < (k.main.q : Int) :=
    ⟨Int.emod_nonneg _ (by omega), Int.emod_lt_of_pos _ pos⟩
  let f (x : D) : Oracle (Fin k.main.rows) k.main.q := fun j =>
    ⟨(c x j.val).toNat, by have := range x j.val; omega⟩
  have nd : ((enum D).map f).Nodup := by
    apply List.pairwise_map.mpr
    apply (Register.nodup (S := D)).imp
    intro x y ne eq
    have op : k.Opens n (c x) (w y) (r y) := by
      refine ⟨(valid y).1,(valid y).2.1,fun j hj => ?_⟩
      change c y j = c x j
      have e : (c x j).toNat = (c y j).toNat := congrArg Fin.val (congrFun eq ⟨j,hj⟩)
      have := range x j
      have := range y j
      omega
    obtain ⟨hw,hr⟩ := inj _ _ _ _ _ (valid x) op
    apply ne
    funext i
    have e : v x i.val = v y i.val := by
      by_cases hi : i.val < n
      · exact hw _ hi
      · have e := hr (i.val-n) (by omega)
        simpa only [r,Nat.add_sub_of_le (Nat.le_of_not_gt hi)] using e
    simp only [v,i.isLt,↓reduceDIte,Fin.eta] at e
    exact Fin.ext (by omega)
  have le := nd.length_le_of_subset (l₂ := allOracles (Fin k.main.rows) k.main.q)
    (fun _ _ => Register.full _)
  rw [List.length_map,show (enum D).length = (2*k.bound+1)^(n+k.width) by
    rw [show enum D = allOracles (Fin (n+k.width)) (2*k.bound+1) from rfl,
      allOracles_length,show (enum (Fin (n+k.width))).length = _ from List.length_finRange],
    allOracles_length,show (enum (Fin k.main.rows)).length = _ from List.length_finRange] at le
  exact le

theorem InjectiveOnShort.noncompressing {k : CommitmentKey} {M : Nat}
    (inj : k.InjectiveOnShort M) (hq : 0 < k.main.q) :
    (2*k.bound+1)^M ≤ k.main.q^k.main.rows := by
  have h := inj.capacity hq
  rw [Nat.pow_add] at h
  exact Nat.le_trans (Nat.le_mul_of_pos_right _ (Nat.pow_pos (by omega))) h

theorem compressing_excludes_injectivity (k : CommitmentKey) (n : Nat)
    (hq : 0 < k.main.q) (small : k.main.q^k.main.rows < (2*k.bound+1)^(n+k.width)) :
    ¬ k.InjectiveOnShort n := fun inj => Nat.not_le_of_lt small (inj.capacity hq)

/-- Even at equality of the two cardinalities, the zero matrix fails. -/
theorem capacity_not_sufficient :
    let k : CommitmentKey := ⟨⟨3,1,fun _ _ => 0⟩,fun _ _ => 0,0,1⟩
    (2*k.bound+1)^(1+k.width) = k.main.q^k.main.rows ∧ ¬ k.InjectiveOnShort 1 := by
  intro k
  refine ⟨rfl,fun inj => ?_⟩
  have op (x : Int) (hx : x.natAbs ≤ 1) :
      k.Opens 1 (fun _ => 0) (fun _ => x) (fun _ => 0) := by
    refine ⟨fun _ _ => hx,fun _ _ => Nat.zero_le _,fun j _ => ?_⟩
    simp [k,ip,sumR]
  exact (by decide : (0 : Int) ≠ 1)
    ((inj _ _ _ _ _ (op 0 (by decide)) (op 1 (by decide))).1 0 (by decide))

end CommitmentKey


/-! An opening measurement between two parts of a circuit. The record is
private to the experiment. Later work can mix the original opening register
arbitrarily, but acts independently on each record slice. -/
namespace Quantum

variable {D : Nat} [NeZero D]

def recordState (i : Fin D) (s : Basis W X N) : Basis (Fin D × W) X N :=
  ((i,s.1),s.2)

def forget (t : Basis (Fin D × W) X N) : Basis W X N := (t.1.2,t.2)

omit [DecidableEq X] [NeZero N] [NeZero D] in
private theorem record_sum (f : Basis (Fin D × W) X N → Rat) :
    ((enum _).map f).sum =
      ((enum (Fin D)).map fun i =>
        ((enum (Basis W X N)).map fun s => f (recordState i s)).sum).sum := by
  simp only [sum_pair,recordState]

def sliceAt (v : State (Fin D × W) X N) (i : Fin D) : State W X N :=
  fun s => v (recordState i s)

def Work.lift (g : Work W X N) (D : Nat) : Work (Fin D × W) X N where
  apply v t := g.apply (sliceAt v t.1.1) (forget t)
  unitary := by
    intro v w
    have e (i : Fin D) := g.unitary (sliceAt v i) (sliceAt w i)
    apply ComplexQ.ext
    · rw [inner,inner]
      simp only [ComplexQ.sum,record_sum (D := D) (W := W)]
      exact congrArg List.sum (List.map_congr_left fun i _ => congrArg ComplexQ.re (e i))
    · rw [inner,inner]
      simp only [ComplexQ.sum,record_sum (D := D) (W := W)]
      exact congrArg List.sum (List.map_congr_left fun i _ => congrArg ComplexQ.im (e i))

/-- Controlled addition of the computational-basis label, with a clean
record on entry. This is a permutation on the entire enlarged space. -/
def copyLabel (label : Basis W X N → Fin D) : Work (Fin D × W) X N where
  apply v t := v (recordState (t.1.1 - label (forget t)) (forget t))
  unitary := by
    let p (t : Basis (Fin D × W) X N) := recordState (t.1.1 - label (forget t)) (forget t)
    let q (t : Basis (Fin D × W) X N) := recordState (t.1.1 + label (forget t)) (forget t)
    have inv (t) : q (p t) = t := by simp [p,q,recordState,forget,sub_add]
    have rev (t) : p (q t) = t := by simp [p,q,recordState,forget,add_sub]
    intro v w
    exact ComplexQ.ext (reindex _ Register.nodup Register.full p q inv rev
      (fun t => (conj (v t) * w t).re)) (reindex _ Register.nodup Register.full p q inv rev
      (fun t => (conj (v t) * w t).im))

omit [DecidableEq X] [NeZero N] [NeZero D] in
private theorem slice_evolve (v : State (Fin D × W) X N) (H : Oracle X N)
    (gs : List (Work W X N)) (i : Fin D) :
    sliceAt (evolve v H (gs.map (·.lift D))) i = evolve (sliceAt v i) H gs := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    rw [List.map_cons,evolve,evolve,← ih]
    rfl

def RealQromAlg.record (A : RealQromAlg W X N) (D : Nat) [NeZero D] :
    RealQromAlg (Fin D × W) X N where
  psi0 t := if t.1.1 = 0 then A.psi0 (forget t) else 0
  unit := by
    rw [normSqVec,record_sum]
    have e (i : Fin D) :
        normSqVec (enum (Basis W X N)) (fun s => if i = 0 then A.psi0 s else 0) =
          if i = 0 then 1 else 0 := by
      split
      · exact A.unit
      · simp only [normSqVec,norm_zero,rsum_const,Rat.mul_zero]
    change ((enum (Fin D)).map fun i => normSqVec (enum (Basis W X N))
      (fun s => if i = 0 then A.psi0 s else 0)).sum = _
    simp only [e]
    exact single _ Register.nodup _ (Register.full _) _
  first := A.first.lift D
  steps := A.steps.map (·.lift D)

omit [DecidableEq X] [NeZero N] in
theorem evolve_unitary (H : Oracle X N) (gs : List (Work W X N)) :
    IsUnitary (enum (Basis W X N)) (fun v => evolve v H gs) := by
  intro u v
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    change inner _ (evolve u H (g::gs)) (evolve v H (g::gs)) = _
    rw [evolve,evolve,g.unitary,qromOracle_isUnitary,ih]

omit [DecidableEq X] in
private theorem record_run (A : RealQromAlg W X N) (H : Oracle X N) (i : Fin D) :
    sliceAt (runQrom (A.record D) H) i = if i = 0 then runQrom A H else fun _ => 0 := by
  unfold runQrom
  rw [show (A.record D).steps = A.steps.map (·.lift D) from rfl, slice_evolve]
  change evolve (A.first.apply (fun s => if i = 0 then A.psi0 s else 0)) H A.steps = _
  split
  · rfl
  · rw [A.first.unitary.zero Register.full]
    exact (evolve_unitary H A.steps).zero Register.full

def Work.thenDo (f g : Work W X N) : Work W X N :=
  ⟨fun v => g.apply (f.apply v),fun u v => (g.unitary _ _).trans (f.unitary u v)⟩

/-- Steps are stored last gate first. Fuse at the cut, without an extra
query even if the cut precedes the first query. -/
def RealQromAlg.follow (A : RealQromAlg W X N) (g : Work W X N)
    (gs : List (Work W X N)) : RealQromAlg W X N :=
  match A.steps with
  | [] => {A with first := A.first.thenDo g, steps := gs}
  | h::t => {A with steps := gs ++ (h.thenDo g :: t)}

omit [DecidableEq X] in
theorem RealQromAlg.follow_length (A : RealQromAlg W X N) (g : Work W X N)
    (gs : List (Work W X N)) :
    (A.follow g gs).steps.length = gs.length + A.steps.length := by
  unfold follow
  split <;> simp_all

omit [DecidableEq X] in
theorem RealQromAlg.follow_run (A : RealQromAlg W X N) (g : Work W X N)
    (gs : List (Work W X N)) (H : Oracle X N) :
    runQrom (A.follow g gs) H = evolve (g.apply (runQrom A H)) H gs := by
  have app (v : State W X N) (t : List (Work W X N)) :
      evolve v H (gs ++ t) = evolve (evolve v H t) H gs := by
    induction gs with
    | nil => rfl
    | cons _ _ ih => rw [List.cons_append,evolve,evolve,ih]
  unfold follow runQrom
  split
  · next h => rw [h]; rfl
  · next h => rw [h]; exact app _ _

end Quantum

/-- The label indexes the joint (message, randomness) register. The SPLIFF
specialization below checks opening validity and preservation of classical C.
The second unitary stage may include further superposition queries. -/
structure UnruhCollapsingGame (W X : Type) [Register W] [Register X]
    (N D : Nat) [NeZero N] where
  prepare : RealQromAlg W X N
  label : Basis W X N → Fin D
  resume : Work W X N
  later : List (Work W X N)

namespace UnruhCollapsingGame
variable {D : Nat} [NeZero D] (U : UnruhCollapsingGame W X N D)

def A := U.prepare.follow U.resume U.later

def measured := (U.prepare.record D).follow
  ((copyLabel U.label).thenDo (U.resume.lift D)) (U.later.map (·.lift D))

omit [DecidableEq X] in
theorem same_queries : U.measured.steps.length = U.A.steps.length := by
  simp only [A,measured,RealQromAlg.follow_length,RealQromAlg.record,List.length_map]

def project (i : Fin D) (v : State W X N) : State W X N :=
  fun s => if i = U.label s then v s else 0

def suffix (H : Oracle X N) (v : State W X N) :=
  evolve (U.resume.apply v) H U.later

def branch (H : Oracle X N) (i : Fin D) :=
  U.suffix H (U.project i (runQrom U.prepare H))

omit [DecidableEq X] in
theorem measured_amplitude (H : Oracle X N) (i : Fin D) :
    sliceAt (runQrom U.measured H) i = U.branch H i := by
  rw [measured,RealQromAlg.follow_run,slice_evolve]
  have e : sliceAt ((copyLabel U.label).apply (runQrom (U.prepare.record D) H)) i =
      U.project i (runQrom U.prepare H) := by
    funext s
    change sliceAt (runQrom (U.prepare.record D) H) (i - U.label s) s = _
    rw [Quantum.record_run]
    have sub : i - U.label s = 0 ↔ i = U.label s := by
      constructor
      · intro h
        rw [← Quantum.sub_add i (U.label s),h,Fin.zero_add]
      · intro h
        rw [h,Fin.sub_self]
    simp only [sub,project]
    split <;> rfl
  exact congrArg (fun v => U.suffix H v) e

omit [DecidableEq X] [NeZero D] in
theorem coherent_amplitude (H : Oracle X N) :
    runQrom U.A H = fun s => ComplexQ.sum (enum (Fin D)) fun i => U.branch H i s := by
  have decomp (v : State W X N) :
      (fun s => ComplexQ.sum (enum (Fin D)) fun i => U.project i v s) = v := by
    funext s
    apply ComplexQ.ext <;> simp only [ComplexQ.sum,project,apply_ite,re_zero,im_zero] <;>
      exact Quantum.single _ Register.nodup _ (Register.full _) _
  have un : IsUnitary (enum (Basis W X N)) (U.suffix H) :=
    fun u v => ((evolve_unitary H U.later) _ _).trans (U.resume.unitary u v)
  rw [A,RealQromAlg.follow_run]
  exact (congrArg (U.suffix H) (decomp (runQrom U.prepare H)).symm).trans
    (un.map_sum Register.full _ _)


variable (test : Oracle X N → Basis W X N → Bool)

/-- Coherent amplitudes are summed before the Born rule. -/
def unobserved := avg (allOracles X N) fun H =>
  normSqOn (enum (Basis W X N)) (test H) fun s =>
    ComplexQ.sum (enum (Fin D)) fun i => U.branch H i s

/-- Lüders measurement with the outcome forgotten by the distinguisher.
These are unnormalized branches, so there is no postselection factor. -/
def observed := avg (allOracles X N) fun H =>
  ((enum (Fin D)).map fun i =>
    normSqOn (enum (Basis W X N)) (test H) (U.branch H i)).sum

def collapsingAdv := (U.unobserved test - U.observed test).abs

omit [NeZero D] in
theorem unobserved_eq : U.unobserved test = winProb U.A test := by
  simp only [winProb,unobserved,coherent_amplitude]

theorem observed_eq : U.observed test =
    winProb U.measured (fun H s => test H (forget s)) := by
  unfold observed winProb
  apply congrArg (avg _)
  funext H
  rw [normSqOn,Quantum.record_sum]
  simp only [← U.measured_amplitude, sliceAt, normSqOn, forget, recordState]
  rfl

theorem shift :
    winProb U.A test ≤ U.collapsingAdv test +
      winProb U.measured (fun H s => test H (forget s)) ∧
    winProb U.measured (fun H s => test H (forget s)) ≤ U.collapsingAdv test +
      winProb U.A test := by
  rw [← U.unobserved_eq, ← U.observed_eq]
  have bound (x y : Rat) : x ≤ (x-y).abs + y := by
    have le : x-y ≤ (x-y).abs := by
      rcases (Rat.le_total : 0 ≤ x-y ∨ x-y ≤ 0) with h | h
      · rw [Rat.abs_of_nonneg h]; exact Rat.le_refl
      · rw [Rat.abs_of_nonpos h]
        exact Rat.le_trans h (by simpa only [Rat.neg_zero] using Rat.neg_le_neg h)
    simpa only [Rat.sub_add_cancel] using (Rat.add_le_add_right (c := y)).mpr le
  exact ⟨bound _ _,by unfold collapsingAdv; rw [← Rat.abs_neg,Rat.neg_sub]; exact bound _ _⟩

end UnruhCollapsingGame


/-! Fiat–Shamir for the composed, padded CONE1 verifier. The public
statement is fixed for the oracle domain. Matrices J, α and D are stored
by column of the draw (J by projection row). The verifier transposes α
and D. No short opening, residual, truth polynomial or simulator event
is an input to the public verifier. -/
open PositiveConeGram.GameExtractor PositiveConeGram.TopLevel
open Spliff.System Spliff.Circuits

structure FsStatement where
  gp : GramParams
  m : Nat
  kOut : Nat
  bG : Nat
  bV : Nat
  bOuter : Nat
  outerKey : OuterCascade.ModuleKey
  bytes : ByteArray
  shared : Nat → Bool
  input : Nat → Nat → Bool
  output : Nat → Nat → Bool
  key : CommitmentKey
  n : Nat

structure FsFold where
  C : Mat
  J : Mat
  Y : Mat
  G : Mat
  A : Mat
  T : Mat

abbrev History := List (Quad Fp3 × Fp3)

inductive FsInput where
  | projection (C : Mat)
  | gram (C J Y G : Mat)
  | mixer (f : FsFold)
  | check (f : FsFold) (b : Mix) (previous : History) (q : Quad Fp3)
  | outer (f : FsFold) (b : Mix) (rounds : History) (post : Mat)

/-- Only the quadratics along the supplied path are used. History, like
the residual trace, stores the most recent pair first. -/
def history (prev : History) (P : Strategy Fp3) : List Fp3 → History
  | [] => prev
  | x::xs => history ((P [],x)::prev) (afterRound P x) xs

structure FsTranscript where
  f : FsFold
  b : Mix
  qs : Array (Quad Fp3)
  rs : List Fp3
  post : Mat
  D : Mat
  Z : Mat

def FsTranscript.strategy (t : FsTranscript) : Strategy Fp3 :=
  fun prev => t.qs[prev.length]?.getD ⟨0,0,0⟩

def FsTranscript.outerInput (t : FsTranscript) :=
  FsInput.outer t.f t.b (history [] t.strategy t.rs) t.post

def FsTranscript.gramInput (t : FsTranscript) := FsInput.gram t.f.C t.f.J t.f.Y t.f.G

def FsStatement.publicCheck (p : FsStatement) (t : FsTranscript) :=
  verifyComposedSuccinctSpliff p.gp p.m p.kOut p.bG p.bV p.bOuter p.outerKey p.bytes
    p.shared p.input p.output (p.key.joint p.n).A t.f.J t.f.C t.f.Y t.f.G (matOfCols t.f.A)
    t.f.T (fun i => t.b.1.getD i 0) (fun i => t.b.2.getD i 0) t.strategy t.rs t.post
    (matOfCols t.D) t.Z

def FsStatement.projections (p : FsStatement) := matrices bin p.gp.M p.gp.nProj
def FsStatement.folds (p : FsStatement) := matrices (box p.gp.bAlpha.toNat) p.gp.K p.gp.tau
def FsStatement.outerCoins (p : FsStatement) := matrices [0,1] p.gp.tau p.kOut

/-- A common response modulus, for example the product of the five lengths.
Repetitions preserve the double encoding of zero in Bin1. -/
def FsStatement.Fits (p : FsStatement) (N : Nat) :=
  p.projections.length ∣ N ∧ p.folds.length ∣ N ∧ (mixers p.gp.tau).length ∣ N ∧
  fieldCoins.length ∣ N ∧ p.outerCoins.length ∣ N

def FsStatement.answerSize (p : FsStatement) :=
  p.projections.length * p.folds.length * (mixers p.gp.tau).length *
    fieldCoins.length * p.outerCoins.length

theorem FsStatement.answerSize_spec (p : FsStatement) :
    0 < p.answerSize ∧ p.Fits p.answerSize := by
  have field : 0 < fieldCoins.length := by rw [fieldCoins_spec.2]; exact Nat.pow_pos (by decide)
  have mix : 0 < (mixers p.gp.tau).length := by
    simp only [mixers,List.length_flatMap,List.length_map,nat_sum_const,tuples_size]
    exact Nat.mul_pos (Nat.pow_pos field) (Nat.pow_pos field)
  constructor
  · unfold answerSize
    refine Nat.mul_pos (Nat.mul_pos (Nat.mul_pos (Nat.mul_pos ?_ ?_) mix) field) ?_
    · rw [projections,matrix_size]; exact Nat.pow_pos (by decide)
    · rw [folds,matrix_size]; exact Nat.pow_pos (by simp [box])
    · rw [outerCoins,matrix_size]; exact Nat.pow_pos (by decide)
  · have extend {a b : Nat} (c : Nat) (h : a ∣ b) : a ∣ b*c :=
      Nat.dvd_trans h (Nat.dvd_mul_right _ _)
    exact ⟨extend _ (extend _ (extend _ (Nat.dvd_mul_right _ _))),
      extend _ (extend _ (extend _ (Nat.dvd_mul_left _ _))),
      extend _ (extend _ (Nat.dvd_mul_left _ _)),extend _ (Nat.dvd_mul_left _ _),
      Nat.dvd_mul_left _ _⟩

def draw (l : List α) (h : l.length ∣ N) := decode l (N / l.length) (Nat.mul_div_cancel' h).symm

/-- Only reachable, finite encodings have to round-trip. In particular
there is no injection assumption from infinite matrices into a register.
The checked left inverse enforces domain separation and prefix binding. -/
structure FsCodec (X : Type) where
  addr : FsInput → X
  read : X → FsInput

namespace FsCodec
variable (c : FsCodec X) (p : FsStatement) (fit : p.Fits N)

def At (H : Oracle X N) (x : FsInput) (d : Fin N → α) (z : α) :=
  c.read (c.addr x) = x ∧ z = d (H (c.addr x))

def Checks (H : Oracle X N) (f : FsFold) (b : Mix) (prev : History)
    (P : Strategy Fp3) : List Fp3 → Prop
  | [] => True
  | x::xs => c.At H (.check f b prev (P [])) (draw fieldCoins fit.2.2.2.1) x ∧
    Checks H f b ((P [],x)::prev) (afterRound P x) xs

def Linked (H : Oracle X N) (t : FsTranscript) :=
  c.At H (.projection t.f.C) (draw p.projections fit.1) t.f.J ∧
  c.At H t.gramInput (draw p.folds fit.2.1) t.f.A ∧
  c.At H (.mixer t.f) (draw (mixers p.gp.tau) fit.2.2.1) t.b ∧
  c.Checks p fit H t.f t.b [] t.strategy t.rs ∧
  c.At H t.outerInput (draw p.outerCoins fit.2.2.2.2) t.D

omit [Register X] [DecidableEq X] [NeZero N] in
theorem distinct {H : Oracle X N} {t : FsTranscript} (ok : c.Linked p fit H t) :
    c.addr (.projection t.f.C) ≠ c.addr t.gramInput := by
  intro eq
  have h := congrArg c.read eq
  rw [ok.1.1,ok.2.1.1] at h
  cases h

open Classical in
noncomputable def verify (H : Oracle X N) (t : FsTranscript) :=
  decide (c.Linked p fit H t) && (decide (t.qs.size = p.m) && p.publicCheck t)

end FsCodec

/-- The output is a public proof, with the commitment chosen by the
algorithm. The same output decoder is used in both quantum experiments. -/
structure ConcreteFsSpliffGame (W X : Type) [Register W] [Register X]
    (N : Nat) [NeZero N] where
  statement : FsStatement
  fit : statement.Fits N
  codec : FsCodec X
  A : RealQromAlg W X N
  output : Basis W X N → FsTranscript

noncomputable def ConcreteFsSpliffGame.win (G : ConcreteFsSpliffGame W X N)
    (H : Oracle X N) (s : Basis W X N) :=
  G.codec.verify G.statement G.fit H (G.output s)

noncomputable def ConcreteFsSpliffGame.chance (G : ConcreteFsSpliffGame W X N)
    := winProb G.A G.win


/-! The analysis uses one reference opening per C, independent of H.
Every input to a marked predicate is already present in the public prefix.
In particular the binary test row is fixed before sampling D. -/
abbrev Opening := Mat × Mat

namespace FsStatement

variable (p : FsStatement) (d : ConeDesc) (ref : Mat → Opening)

def Opens (C : Mat) (o : Opening) :=
  ∀ i, i < p.gp.K → p.key.Opens p.n (C i) (o.1 i) (o.2 i)

def packOpening (o : Opening) : Mat := fun i => CommitmentKey.joinVec p.n (o.1 i) (o.2 i)

def anchor (C : Mat) : Anchor where
  gp := p.gp
  m := p.m
  hops := []
  z := p.packOpening (ref C)
  den := fun _ => 1
  L := paddedConeLinearOp d p.shared
  offset := fun _ => coneConstVec d p.shared
  nPub := d.ties + d.outputs.length
  L_pub := paddedConePubMatrix d p.shared
  pubTarget := conePubTarget d p.shared p.input p.output

def leaf (f : FsFold) := (p.anchor d ref f.C).leaf f.G f.A
def ell : Vec := fun i => sumR (2^p.m) (fun r => paddedConeLinearOp d p.shared r i)

def off (f : FsFold) : Vec := fun j =>
  sumR (2^p.m) fun r => sumR p.gp.K fun i => coneConstVec d p.shared r * f.A j i

def diag (f : FsFold) : Vec := fun j => sumR p.gp.K fun i => f.G i i * f.A j i

def port (f : FsFold) (r : Nat) : Vec := fun j =>
  sumR p.gp.K fun i => conePubTarget d p.shared p.input p.output i r * f.A j i

def trans (rs : List Fp3) (k : Nat) :=
  PositiveConeGram.Composition.transposeApply (2^p.m) (paddedConeLinearOp d p.shared) (Leaf.weights rs k)

/-- All three classes of integer rows authenticated by the final fold. -/
inductive Row (f : FsFold) (rs : List Fp3) (post : Mat) : Vec → Vec → Prop
  | linear : Row f rs post (p.ell d) (fun j => p.diag f j - p.off d f j)
  | publicPort (r : Nat) (hr : r < d.ties + d.outputs.length) :
      Row f rs post (paddedConePubMatrix d p.shared r) (p.port d f r)
  | transpose (k : Nat) (hk : k < 3) : Row f rs post (p.trans d rs k) (post k)

def terminal (f : FsFold) (rs : List Fp3) (post : Mat) (l : Nat → Fp3) :=
  total p.gp.tau fun j => l j * Leaf.pack (fun k => post k j +
    sumR p.gp.K fun i => f.A j i * ip (2^p.m) (Leaf.weights rs k) (coneConstVec d p.shared))

def rhs (f : FsFold) (r : Nat) : Vec :=
  fun j => sumR p.gp.K fun i => f.C i r * f.A j i

/-- Only consequences needed from the actual composed verifier. It also
checks the outer module key, the J equations and the header bounds. -/
structure PublicFacts (t : FsTranscript) : Prop where
  len : t.rs.length = p.m
  symm : IsSymm p.gp.K t.f.G
  gramBound : ∀ i, i < p.gp.K → ∀ j, j < p.gp.K → (t.f.G i j).natAbs ≤ p.bG
  wireBound : ∀ r, r < 2^p.m →
    sumR p.gp.M (fun i => ((paddedConeLinearOp d p.shared r i).natAbs : Int)) *
      (2 * (p.bOuter : Int)) + (p.gp.K : Int) * p.gp.bAlpha *
        ((coneConstVec d p.shared r).natAbs : Int) ≤ (p.bV : Int)
  margin : 2 * (p.leaf d ref t.f).residualEntryBound p.bV p.bG p.gp.bAlpha.toNat < Spliff.p
  alpha : ∀ i, i < p.gp.K → ∀ j, j < p.gp.tau → (t.f.A j i).natAbs ≤ p.gp.bAlpha.toNat
  sc : let l := fun i => t.b.1.getD i 0
       let r := fun i => t.b.2.getD i 0
       verifyQuadSumcheck ((p.leaf d ref t.f).claimFp3 l r) t.strategy
         (p.terminal d t.f t.rs t.post l) (p.terminal d t.f t.rs t.post r) t.rs
  short : ∀ u, u < p.kOut → Small p.gp.M p.bOuter (t.Z u)
  binds : ∀ u, u < p.kOut → ∀ k, k < nSis p.gp →
    ip p.gp.M ((p.key.joint p.n).A k) (t.Z u) % (p.gp.q : Int) =
      ip p.gp.tau (p.rhs t.f k) (t.D u) % (p.gp.q : Int)
  rows : ∀ u, u < p.kOut → ∀ w y, p.Row d t.f t.rs t.post w y →
    ip p.gp.M w (t.Z u) = ip p.gp.tau y (t.D u)

set_option maxHeartbeats 900000 in
theorem unpack (parsed : decodeCone p.bytes = some d) (t : FsTranscript)
    (ok : p.publicCheck t) : p.PublicFacts d ref t := by
  unfold publicCheck verifyComposedSuccinctSpliff at ok
  rw [parsed] at ok
  simp only [Bool.and_eq_true,decide_eq_true_eq,allRangeBool_eq_true_iff] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨shape,_⟩,_⟩,gram⟩,alpha⟩,wb⟩,margin⟩,sc⟩,outer⟩ := ok
  refine ⟨shape.2.2.2.2,fun i j hi hj => (gram i hi j hj).1,
    fun i hi j hj => (gram i hi j hj).2,wb,margin,alpha,sc,?_,?_,?_⟩
  · intro u hu
    exact (outer u hu).1.1.1.1.1.1
  · intro u hu
    exact (outer u hu).1.1.1.1.2
  · intro u hu w y row
    obtain ⟨⟨⟨_,lin⟩,ports⟩,post⟩ := outer u hu
    cases row with
    | linear =>
      change ip _ _ _ + ip p.gp.tau (p.off d t.f) (t.D u) =
        ip p.gp.tau (p.diag t.f) (t.D u) at lin
      rw [show ip p.gp.tau (fun j => p.diag t.f j - p.off d t.f j) (t.D u) =
          ip p.gp.tau (p.diag t.f) (t.D u) - ip p.gp.tau (p.off d t.f) (t.D u) by
            simp only [ip,Int.sub_mul,sumR_sub_ext], ← lin, Int.add_sub_cancel]
      rfl
    | publicPort r hr => exact ports r hr
    | transpose k hk => exact post k hk

def errorRow (f : FsFold) (w y : Vec) : Vec :=
  fun j => ip p.gp.M w ((p.leaf d ref f).Z j) - y j

def BadRow (f : FsFold) (rs : List Fp3) (post : Mat) :=
  ∃ v, (∃ w y, p.Row d f rs post w y ∧ v = p.errorRow d ref f w y) ∧
    IsNonzeroVec p.gp.tau v

private theorem ell_eq (z : Vec) :
    ip p.gp.M (p.ell d) z = sumR (2^p.m) (fun r => ip p.gp.M (paddedConeLinearOp d p.shared r) z) := by
  let L := paddedConeLinearOp d p.shared
  suffices ∀ n, ip p.gp.M (fun i => sumR n (fun r => L r i)) z =
      sumR n (fun r => ip p.gp.M (L r) z) from this _
  intro n
  induction n with
  | zero =>
    simp only [ip,sumR,Int.zero_mul]
    induction p.gp.M <;> simp_all [sumR]
  | succ n ih =>
    unfold ip at *
    simp only [sumR,Int.add_mul,sumR_add_ext,ih]

theorem authenticated (t : FsTranscript) (facts : p.PublicFacts d ref t)
    (good : ¬p.BadRow d ref t.f t.rs t.post) :
    let a := p.leaf d ref t.f
    a.verifyFp3 (fun i => t.b.1.getD i 0) (fun i => t.b.2.getD i 0) t.strategy t.rs := by
  intro a
  have eq (w y : Vec) (row : p.Row d t.f t.rs t.post w y) (j : Nat) (hj : j < p.gp.tau) :
      ip p.gp.M w (a.Z j) = y j := by
    apply Int.sub_eq_zero.mp
    exact Classical.byContradiction fun ne =>
      good ⟨_,⟨_,_,row,rfl⟩,j,hj,ne⟩
  have term (l : Nat → Fp3) :
      a.linearClaimFp3 l t.rs = p.terminal d t.f t.rs t.post l := by
    have h (j : Nat) (hj : j < p.gp.tau) (k : Nat) (hk : k < 3) :
        ip a.M (PositiveConeGram.Composition.transposeApply (2^p.m) a.L (Leaf.weights t.rs k)) (a.Z j) =
        t.post k j := by
      exact eq _ _ (.transpose k hk) j hj
    unfold Leaf.PerColInstance.linearClaimFp3 terminal
    change total p.gp.tau _ = _
    generalize hu : p.gp.tau = u
    have le : u ≤ p.gp.tau := Nat.le_of_eq hu.symm
    clear hu
    induction u with
    | zero => rfl
    | succ u ih =>
      have hj : u < p.gp.tau := le
      rw [total,total,ih (by omega)]
      congr 2
      apply Fp3.ext <;> simp only [Leaf.pack,h u hj 0 (by decide),h u hj 1 (by decide),
        h u hj 2 (by decide),facts.len] <;> rfl
  rw [Leaf.PerColInstance.verifyFp3,term,term,Bool.and_eq_true]
  refine ⟨?_,facts.sc⟩
  rw [Leaf.PerColInstance.checkV6AndPorts,Bool.and_eq_true,allBelow_iff,allBelow_iff]
  constructor
  · intro j hj
    apply decide_eq_true
    have lin := eq _ _ .linear j hj
    rw [ell_eq] at lin
    change sumR (2^p.m) (fun r => ip p.gp.M (paddedConeLinearOp d p.shared r) (a.Z j) +
      sumR p.gp.K (fun i => coneConstVec d p.shared r * t.f.A j i)) = p.diag t.f j
    rw [sumR_add_ext,lin]
    exact Int.sub_add_cancel _ _
  · intro r hr
    exact allBelow_iff.mpr fun j hj => decide_eq_true (eq _ _ (.publicPort r hr) j hj)


/-- Restrict the reference tables using just the coins already hashed. -/
def restrictHistory (v : Nat → Fp3) : History → Nat → Fp3
  | [] => v
  | (_,x)::prev => restrictBit x (restrictHistory v prev)

def compareAt (f : FsFold) (b : Mix) (prev : History) (q : Quad Fp3) :=
  let a := p.leaf d ref f
  Comparison.quad (p.m - (prev.length+1)) q
    (restrictHistory (a.tableFp3 fun i => b.1.getD i 0) prev)
    (restrictHistory (a.tableFp3 fun i => b.2.getD i 0) prev)

def outerTest (v : Vec) (D : Mat) :=
  allRangeBool p.kOut fun u => decide (ip p.gp.tau (D u) v = 0)

def points (prev : History) := (prev.map Prod.snd).reverse

@[simp] theorem history_points (prev : History) (P : Strategy Fp3) (rs : List Fp3) :
    points (history prev P rs) = points prev ++ rs := by
  induction rs generalizing prev P with
  | nil => simp [history]
  | cons x xs ih => rw [history,ih]; simp [points]

variable (fit : p.Fits N) (c : FsCodec X)

open Classical in
noncomputable def flag : FsInput → Fin N → Bool
  | .mixer f, z =>
    let E := (p.leaf d ref f).embedMat
    if nonzero p.gp.tau E then
      decide (contract p.gp.tau E (draw (mixers p.gp.tau) fit.2.2.1 z) = 0)
    else false
  | .check f b prev q, z =>
    let u := p.compareAt d ref f b prev q
    if u.input ≠ 0 then decide (u.out (draw fieldCoins fit.2.2.2.1 z) = 0) else false
  | .outer f _ prev post, z =>
    if h : p.BadRow d ref f (points prev) post then
      p.outerTest h.choose (draw p.outerCoins fit.2.2.2.2 z)
    else false
  | _, _ => false

def tailRate := Anchor.larger (value scRate) (value (Frac.twoNeg p.kOut))

private theorem draw_bound (l : List α) (h : l.length ∣ N) (test : α → Bool) (r : Frac)
    (cnt : (l.filter test).length * r.den ≤ r.num * l.length) :
    avg (enum (Fin N)) (fun z => bit (test (draw l h z))) ≤ value r := by
  have pos : 0 < l.length :=
    Nat.pos_of_dvd_of_pos h (Nat.pos_of_ne_zero (NeZero.ne _))
  rw [draw,decode_uniform l _ _ (fun y => bit (test y)),avg,indicator_sum]
  exact value_mono (a := ⟨_,l.length,pos⟩) cnt

omit [Register X] [DecidableEq X] in
theorem sparse : Sparse (fun x => p.flag d ref fit (c.read x)) p.tailRate := by
  classical
  intro x
  have no : avg (enum (Fin N)) (fun _ => bit false) ≤ p.tailRate := by
    rw [avg_const Quantum.fpos]
    exact Rat.le_trans (frac_nonneg scRate) (Anchor.left _ _)
  change avg _ (fun z => bit (p.flag d ref fit (c.read x) z)) ≤ _
  cases c.read x with
  | projection | gram => exact no
  | mixer f =>
    let E := (p.leaf d ref f).embedMat
    by_cases ne : nonzero p.gp.tau E
    · simp only [flag,show nonzero p.gp.tau (p.leaf d ref f).embedMat from ne,↓reduceIte]
      exact Rat.le_trans (draw_bound _ fit.2.2.1
        (fun b => decide (contract p.gp.tau E b = 0)) scRate
        (Nat.le_trans (mixer_count _ E ne) (Nat.mul_le_mul_right _ (by decide)))) (Anchor.left _ _)
    · simp only [flag,← show E = (p.leaf d ref f).embedMat from rfl,ite_eq_right ne]
      exact no
  | check f b prev q =>
    let u := p.compareAt d ref f b prev q
    by_cases ne : u.input ≠ 0
    · simp only [flag,← show u = p.compareAt d ref f b prev q from rfl,ite_eq_left ne]
      refine Rat.le_trans (draw_bound _ fit.2.2.2.1 (fun y => decide (u.out y = 0))
        scRate ?_) (Anchor.left _ _)
      rw [fieldCoins_spec.2]
      exact Nat.mul_le_mul_right _ (Nat.le_trans (u.roots ne) u.small)
    · simp only [flag,← show u = p.compareAt d ref f b prev q from rfl,ite_eq_right ne]
      exact no
  | outer f b prev post =>
    by_cases h : p.BadRow d ref f (points prev) post
    · simp only [flag,h,↓reduceDIte]
      refine Rat.le_trans (draw_bound _ fit.2.2.2.2 (p.outerTest h.choose)
        (Frac.twoNeg p.kOut) ?_) (Anchor.right _ _)
      have count := (countMatLinearZero_le [0,1] (by decide) (by decide)
        _ p.kOut _ h.choose_spec.2).2
      have pos (n : Nat) : 0 < 2^n := Nat.pow_pos (by decide)
      simp only [Frac.ofDiv,show ([0,1] : List Int).length = 2 from rfl,pos,↓reduceDIte,Frac.le_def] at count
      rw [outerCoins,matrix_count,matrix_size]
      exact count
    · simp only [flag,h,↓reduceDIte]; exact no

/-- One output-dependent witness works for *all* tables consistent with
the proof. No extra QROM queries may be used to search the proof path. -/
def Marked (t : FsTranscript) :=
  ∃ x, ∀ H, c.Linked p fit H t → p.flag d ref fit (c.read x) (H x)

omit [Register X] [DecidableEq X] [NeZero N] in
private theorem round_mark (f : FsFold) (b : Mix) (prev : History)
    (P : Strategy Fp3) (rs : List Fp3) (z : Fp3)
    (len : prev.length + rs.length = p.m)
    (g h : Nat → Fp3)
    (lg : g = restrictHistory ((p.leaf d ref f).tableFp3 fun i => b.1.getD i 0) prev)
    (lh : h = restrictHistory ((p.leaf d ref f).tableFp3 fun i => b.2.getD i 0) prev)
    (gap : z - Spliff.inner rs.length g h ≠ 0) (ok : passes z P g h rs) :
    ∃ x, ∀ H, c.Checks p fit H f b prev P rs → p.flag d ref fit (c.read x) (H x) := by
  induction rs generalizing prev P z g h with
  | nil =>
    simp only [passes,verifyQuadSumcheck,mle] at ok
    simp only [List.length_nil,Spliff.inner,Nat.pow_zero,total] at gap
    exact False.elim (gap (by grind only))
  | cons y ys ih =>
    obtain ⟨sum,next⟩ := Bool.and_eq_true_iff.mp ok
    let u := Comparison.quad ys.length (P []) g h
    have eq : p.compareAt d ref f b prev (P []) = u := by
      simp only [compareAt,u,lg,lh,show p.m - (prev.length+1) = ys.length by
        rw [List.length_cons] at len; omega]
    have nz : u.input ≠ 0 := by
      rw [show u.input = _ from (Comparison.quad_link ys.length (P []) g h y).1,
        of_decide_eq_true sum]
      exact gap
    by_cases out : u.out y = 0
    · refine ⟨c.addr (.check f b prev (P [])),fun H okH => ?_⟩
      obtain ⟨tag,coin⟩ := okH.1
      rw [tag,flag]
      simp only [eq,ite_eq_left nz,← coin,out,decide_true]
    · rw [show u.out y = _ from (Comparison.quad_link ys.length (P []) g h y).2] at out
      obtain ⟨x,hx⟩ := ih ((P [],y)::prev) (afterRound P y) ((P []).eval y)
        (by simp only [List.length_cons] at *; omega) (restrictBit y g) (restrictBit y h)
        (by rw [lg];rfl) (by rw [lh];rfl) out next
      exact ⟨x,fun H hc => hx H hc.2⟩

omit [Register X] [DecidableEq X] [NeZero N] in
theorem leaf_mark (t : FsTranscript) (facts : p.PublicFacts d ref t)
    (good : ¬p.BadRow d ref t.f t.rs t.post)
    (nz : nonzero p.gp.tau (p.leaf d ref t.f).embedMat) : p.Marked d ref fit c t := by
  let a := p.leaf d ref t.f
  let l := fun i => t.b.1.getD i 0
  let r := fun i => t.b.2.getD i 0
  by_cases zero : contract p.gp.tau a.embedMat t.b = 0
  · refine ⟨c.addr (.mixer t.f), fun H h => ?_⟩
    obtain ⟨tag,coin⟩ := h.2.2.1
    rw [tag,flag]
    simp only [nz,↓reduceIte,← coin]
    exact decide_eq_true zero
  · have sc := (Bool.and_eq_true_iff.mp (p.authenticated d ref t facts good)).2
    have pass : passes (a.claimFp3 l r) t.strategy (a.tableFp3 l) (a.tableFp3 r) t.rs := by
      rw [passes,a.terminalFp3,a.terminalFp3]
      exact sc
    have gap : a.claimFp3 l r - Spliff.inner t.rs.length (a.tableFp3 l) (a.tableFp3 r) ≠ 0 := by
      rw [facts.len]
      have e : contract p.gp.tau a.embedMat t.b =
        Spliff.inner p.m (a.tableFp3 l) (a.tableFp3 r) - a.claimFp3 l r := leaf_gap a t.b
      grind only
    obtain ⟨x,hx⟩ := p.round_mark d ref fit c t.f t.b [] t.strategy t.rs _ (by simp [facts.len])
      _ _ rfl rfl gap pass
    exact ⟨x,fun H h => hx H h.2.2.2.1⟩


/-! Two ways of producing an explicit binding violation. The second
compares the outer response directly with DᵀαᵀW* under the original key.
This avoids assuming a fork extractor for the outer key. -/
def foldBound := p.gp.K * (p.key.bound * p.gp.bAlpha.toNat)
def responseBound := max p.bOuter (p.gp.tau * p.foldBound)

def KeyOK :=
  p.gp.M = p.n + p.key.width ∧ p.key.main.rows = nSis p.gp ∧
  p.key.main.q = p.gp.q ∧ 2*p.key.bound < p.key.main.q ∧
  2*p.responseBound < p.key.main.q

def OpensBoth (C : Mat) (o : Opening) := p.Opens C o ∧ p.Opens C (ref C)

def Same (C : Mat) (o : Opening) :=
  ∀ i, i < p.gp.K → (∀ j, j < p.n → o.1 i j = (ref C).1 i j) ∧
    (∀ j, j < p.key.width → o.2 i j = (ref C).2 i j)

def pairDiff (C : Mat) (o : Opening) (i : Nat) : Vec :=
  fun j => p.packOpening o i j - p.packOpening (ref C) i j

theorem pair_msis (shape : p.KeyOK) (C : Mat) (o : Opening)
    (pair : p.OpensBoth ref C o) (diff : ¬p.Same ref C o) :
    ∃ i, i < p.gp.K ∧
      Collision (p.key.joint p.n) p.gp.M (2*p.key.bound) (p.pairDiff ref C o i) := by
  apply Classical.byContradiction
  intro none
  apply diff
  intro i hi
  obtain ⟨sx,hx⟩ := CommitmentKey.packed (pair.1 i hi)
  obtain ⟨sy,hy⟩ := CommitmentKey.packed (pair.2 i hi)
  rcases opening_unique_or_msis (k := p.key.joint p.n) shape.2.2.2.1 sx sy
      (fun j hj => (hx j hj).trans (hy j hj).symm) with same | col
  · constructor
    · intro j hj
      simpa only [CommitmentKey.joinVec,hj,↓reduceIte] using same j (by omega)
    · intro j hj
      simpa [CommitmentKey.joinVec,Nat.not_lt.mpr (Nat.le_add_right p.n j)]
        using same (p.n+j) (by omega)
  · exact False.elim (none ⟨i,hi,by rw [shape.1]; exact col⟩)

def expected (t : FsTranscript) (u : Nat) :=
  Leaf.mix p.gp.tau (fun j => Leaf.mix p.gp.K (p.packOpening (ref t.f.C)) (t.f.A j)) (t.D u)

def responseDiff (t : FsTranscript) (u : Nat) : Vec :=
  fun i => t.Z u i - p.expected ref t u i

def ResponseCollision (t : FsTranscript) :=
  ∃ u, u < p.kOut ∧
    Collision (p.key.joint p.n) p.gp.M (2*p.responseBound) (p.responseDiff ref t u)

omit [NeZero N] in
private theorem drawn_mem (l : List α) (h : l.length ∣ N) (z : Fin N) : draw l h z ∈ l := by
  have mem : draw l h z ∈ copies l (N / l.length) := List.get_mem _ _
  obtain ⟨m,hm,hz⟩ := List.mem_flatten.mp mem
  exact (List.mem_replicate.mp hm).2 ▸ hz

private theorem binary {m n : Nat} {D : Mat} (h : D ∈ matrices [0,1] m n)
    {j : Nat} (hj : j < n) : Small m 1 (D j) := by
  have vec {k : Nat} {v : Vec} (hv : v ∈ vectors [0,1] k) : Small k 1 v := by
    induction k generalizing v with
    | zero => intro i hi; omega
    | succ k ih =>
      rw [vectors] at hv
      obtain ⟨x,hx,mem⟩ := List.mem_flatMap.mp hv
      obtain ⟨w,hw,rfl⟩ := List.mem_map.mp mem
      intro i hi
      unfold updateAt
      split
      · simp only [List.mem_cons,List.not_mem_nil,or_false] at hx
        rcases hx with rfl | rfl <;> decide
      · exact ih hw i (by omega)
  induction n generalizing D with
  | zero => omega
  | succ n ih =>
    rw [matrices] at h
    obtain ⟨v,hv,mem⟩ := List.mem_flatMap.mp h
    obtain ⟨A,ha,rfl⟩ := List.mem_map.mp mem
    unfold updateCol
    split
    · exact vec hv
    · exact ih ha (by omega)

private theorem expected_short (shape : p.KeyOK) (t : FsTranscript)
    (facts : p.PublicFacts d ref t) (op : p.Opens t.f.C (ref t.f.C))
    (bits : t.D ∈ p.outerCoins) (u : Nat) (hu : u < p.kOut) :
    Small p.gp.M p.responseBound (p.expected ref t u) := by
  intro i hi
  refine Nat.le_trans ?_ (Nat.le_max_right _ _)
  apply Split.sum_abs
  intro j hj
  rw [Int.natAbs_mul]
  refine Nat.le_trans (Nat.mul_le_mul_left _ (binary bits hu j hj)) ?_
  rw [Nat.mul_one]
  apply Split.sum_abs
  intro a ha
  rw [Int.natAbs_mul]
  exact Nat.mul_le_mul ((CommitmentKey.packed (op a ha)).1 i (shape.1 ▸ hi)) (facts.alpha a ha j hj)

private theorem expected_image (shape : p.KeyOK) (t : FsTranscript)
    (op : p.Opens t.f.C (ref t.f.C)) (u k : Nat) (hk : k < p.key.main.rows) :
    (p.key.joint p.n).apply p.gp.M (p.expected ref t u) k =
      ip p.gp.tau (p.rhs t.f k) (t.D u) % (p.gp.q : Int) := by
  unfold Key.apply expected
  rw [Leaf.mix_ip,show (p.key.joint p.n).q = p.gp.q from shape.2.2.1]
  apply Split.mod_sum
  intro j _
  rw [Leaf.mix_ip,Int.mul_emod,Int.mul_emod (p.rhs t.f k j)]
  suffices (sumR p.gp.K fun i =>
      ip p.gp.M ((p.key.joint p.n).A k) (p.packOpening (ref t.f.C) i) * t.f.A j i) %
      (p.gp.q : Int) = p.rhs t.f k j % (p.gp.q : Int) by rw [this]
  apply Split.mod_sum
  intro i hi
  have bind : ip p.gp.M ((p.key.joint p.n).A k) (p.packOpening (ref t.f.C) i) %
      (p.gp.q : Int) = t.f.C i k := by
    rw [shape.1,← shape.2.2.1]
    exact (CommitmentKey.packed (op i hi)).2 k hk
  rw [← bind]
  conv => rhs; rw [Int.mul_emod,Int.emod_emod,← Int.mul_emod]

theorem response_or_msis (shape : p.KeyOK) (t : FsTranscript)
    (facts : p.PublicFacts d ref t) (op : p.Opens t.f.C (ref t.f.C))
    (bits : t.D ∈ p.outerCoins) :
    (∀ u, u < p.kOut → ∀ i, i < p.gp.M → t.Z u i = p.expected ref t u i) ∨
    p.ResponseCollision ref t := by
  by_cases col : p.ResponseCollision ref t
  · exact .inr col
  left
  intro u hu
  have sm : Small p.gp.M p.responseBound (t.Z u) :=
    fun i hi => Nat.le_trans (facts.short u hu i hi) (Nat.le_max_left _ _)
  refine (opening_unique_or_msis (k := p.key.joint p.n) shape.2.2.2.2 sm
    (p.expected_short d ref shape t facts op bits u hu) ?_).resolve_right
    (fun h => col ⟨u,hu,h⟩)
  intro k hk
  rw [p.expected_image ref shape t op u k hk]
  unfold Key.apply
  rw [show (p.key.joint p.n).q = p.gp.q from shape.2.2.1]
  exact facts.binds u hu k (shape.2.1 ▸ hk)

omit [Register X] [DecidableEq X] [NeZero N] in
theorem outer_mark (t : FsTranscript) (facts : p.PublicFacts d ref t)
    (agree : ∀ u, u < p.kOut → ∀ i, i < p.gp.M → t.Z u i = p.expected ref t u i)
    (bad : p.BadRow d ref t.f t.rs t.post) : p.Marked d ref fit c t := by
  classical
  have killed : p.outerTest bad.choose t.D := by
    obtain ⟨w,y,row,eq⟩ := bad.choose_spec.1
    rw [eq,outerTest,allRangeBool_eq_true_iff]
    intro u hu
    have lin := facts.rows u hu _ _ row
    have same : ip p.gp.M w (t.Z u) = ip p.gp.M w (p.expected ref t u) :=
      sumR_congr_ext _ _ _ (fun i hi => congrArg (w i * ·) (agree u hu i hi))
    rw [same,expected,Leaf.mix_ip] at lin
    apply decide_eq_true
    rw [Leaf.Instance.ip_swap]
    simp only [ip,errorRow,Int.sub_mul,sumR_sub_ext,Int.sub_eq_zero]
    exact lin
  refine ⟨c.addr t.outerInput, fun H link => ?_⟩
  obtain ⟨tag,coin⟩ := link.2.2.2.2
  rw [coin] at killed
  rw [tag]
  simp only [FsTranscript.outerInput,flag,history_points,show points [] = [] from rfl,
    List.nil_append,bad,↓reduceDIte]
  exact killed


def Parameters := p.KeyOK ∧ 0 < p.gp.bAlpha.toNat ∧ 1 ≤ p.gp.tau ∧ p.foldBound ≤ 2*p.bOuter

private theorem budget_ip {n b : Nat} (l x : Vec) (h : Small n b x) :
    ((ip n l x).natAbs : Int) ≤ sumR n (fun i => ((l i).natAbs : Int)) * (b : Int) := by
  unfold ip
  induction n with
  | zero => simp [sumR]
  | succ n ih =>
    have prev := ih (fun i hi => h i (by omega))
    have top := Int.mul_le_mul_of_nonneg_left
      (show ((x n).natAbs : Int) ≤ b by have := h n (by omega); omega) (Int.natCast_nonneg (l n).natAbs)
    have add := Int.natAbs_add_le (sumR n (fun i => l i * x i)) (l n * x n)
    rw [sumR,sumR,Int.add_mul]
    rw [Int.natAbs_mul] at add
    omega

/-- Derive the lift from the actual row and Gram bounds checked on the
wire. The canonical fold must fit the verifier's 2 bOuter envelope. -/
theorem safe (params : p.Parameters) (t : FsTranscript) (facts : p.PublicFacts d ref t)
    (op : p.Opens t.f.C (ref t.f.C)) :
    (p.anchor d ref t.f.C).NoWrap t.f.G t.f.A := by
  apply Anchor.noWrap_of_bounds _ _ _ p.bV p.bG _ facts.gramBound facts.alpha facts.margin
  intro j hj r hr
  let a := p.leaf d ref t.f
  let l := paddedConeLinearOp d p.shared r
  let const := coneConstVec d p.shared r
  have folded : Small p.gp.M (2*p.bOuter) (a.Z j) := by
    intro i hi
    refine Nat.le_trans ?_ params.2.2.2
    apply Split.sum_abs
    intro k hk
    rw [Int.natAbs_mul]
    exact Nat.mul_le_mul ((CommitmentKey.packed (op k hk)).1 i (params.1.1 ▸ hi))
      (facts.alpha k hk j hj)
  have lin := budget_ip l _ folded
  rw [Int.natCast_mul,show ((2 : Nat) : Int) = 2 from rfl] at lin
  have ub : sumR p.gp.M (fun i => ((l i).natAbs : Int)) * (2 * (p.bOuter : Int)) +
      (p.gp.K : Int) * p.gp.bAlpha * (const.natAbs : Int) ≤ (p.bV : Int) :=
    facts.wireBound r hr
  have offBound := Split.sum_abs (n := p.gp.K) (b := p.gp.bAlpha.toNat * const.natAbs)
    (f := fun i => const * t.f.A j i) (fun i hi => by
      rw [Int.natAbs_mul,Nat.mul_comm]
      exact Nat.mul_le_mul_right _ (facts.alpha i hi j hj))
  have cast : ((p.gp.K * (p.gp.bAlpha.toNat * const.natAbs) : Nat) : Int) =
      (p.gp.K : Int) * p.gp.bAlpha * (const.natAbs : Int) := by
    have := params.2.1
    rw [Int.natCast_mul,Int.natCast_mul,Int.toNat_of_nonneg (by omega),Int.mul_assoc]
  change (ip p.gp.M l (a.Z j) + sumR p.gp.K (fun i => const * t.f.A j i)).natAbs ≤ p.bV
  refine Nat.le_trans (Int.natAbs_add_le _ _) ?_
  omega

/-- The cut-two event is a zero folded field discrepancy with the linear
and public-port checks satisfied. We retain successful completion as a
separate conjunct when applying measure-and-reprogram. -/
def Cleared (C G A : Mat) :=
  let a := p.anchor d ref C
  IsSymm p.gp.K G ∧ (a.leaf G A).checkV6AndPorts ∧ a.NoWrap G A ∧
    ¬nonzero p.gp.tau (a.leaf G A).embedMat

def PairCollision (C : Mat) (o : Opening) :=
  p.OpensBoth ref C o ∧ ¬p.Same ref C o

def Binding (t : FsTranscript) (o : Opening) :=
  p.PairCollision ref t.f.C o ∨ (p.OpensBoth ref t.f.C o ∧ p.Same ref t.f.C o ∧
    p.ResponseCollision ref t)

theorem binding_witness (shape : p.KeyOK) (t : FsTranscript) (o : Opening)
    (h : p.Binding ref t o) :
    (p.PairCollision ref t.f.C o ∧ ∃ i, i < p.gp.K ∧
      Collision (p.key.joint p.n) p.gp.M (2*p.key.bound) (p.pairDiff ref t.f.C o i)) ∨
    p.ResponseCollision ref t := by
  rcases h with pair | h
  · exact .inl ⟨pair,p.pair_msis ref shape _ _ pair.1 pair.2⟩
  · exact .inr h.2.2

omit [Register X] [DecidableEq X] [NeZero N] in
theorem measured_path (parsed : decodeCone p.bytes = some d) (params : p.Parameters)
    (H : Oracle X N) (t : FsTranscript) (o : Opening) (pair : p.OpensBoth ref t.f.C o)
    (ok : c.verify p fit H t) :
    p.Binding ref t o ∨ (p.Same ref t.f.C o ∧
      (p.Cleared d ref t.f.C t.f.G t.f.A ∨ p.Marked d ref fit c t)) := by
  classical
  by_cases same : p.Same ref t.f.C o
  · obtain ⟨h,check⟩ := Bool.and_eq_true_iff.mp ok
    have link : c.Linked p fit H t := of_decide_eq_true h
    have bits : t.D ∈ p.outerCoins := link.2.2.2.2.2.symm ▸ drawn_mem _ fit.2.2.2.2 _
    have facts := p.unpack d ref parsed t (Bool.and_eq_true_iff.mp check).2
    rcases p.response_or_msis d ref params.1 t facts pair.2 bits with agree | col
    · refine .inr ⟨same,?_⟩
      by_cases bad : p.BadRow d ref t.f t.rs t.post
      · exact .inr (p.outer_mark d ref fit c t facts agree bad)
      by_cases nz : nonzero p.gp.tau (p.leaf d ref t.f).embedMat
      · exact .inr (p.leaf_mark d ref fit c t facts bad nz)
      exact .inl ⟨facts.symm,(Bool.and_eq_true_iff.mp (p.authenticated d ref t facts bad)).1,
        p.safe d ref params t facts pair.2,nz⟩
    · exact .inl (.inr ⟨pair,same,col⟩)
  · exact .inl (.inl ⟨pair,same⟩)


/-- A false public instance has no short opening with all bit wires and
all public ports correct. This predicate is independent of the adversary,
reference selector, oracle, and all proof messages. -/
def FalseStatement := ∀ o : Opening, (∀ i, i < p.gp.K →
    Small p.n p.key.bound (o.1 i) ∧ Small p.key.width p.key.bound (o.2 i)) →
    (p.anchor d (fun _ => o) (fun _ _ => 0)).FalseOpening

/-- The concrete verifier has two input modes. In both modes the witness
must agree with every public input tie. -/
def Satisfies (W : Mat) := ∀ i, i < p.gp.K →
  evalCone d (if witnessInputOnly d then p.input i else p.shared) (p.output i) (W i) = true ∧
  ∀ j, j < d.ties → W i j = boolToInt (p.input i j)

theorem false_of_unsatisfied (pad : d.n ≤ p.gp.M) (rows : d.rows.length = d.n)
    (ties : d.ties ≤ d.n) (height : 2^p.m = p.gp.M)
    (mode : witnessInputOnly d ∨ ∀ i, i < p.gp.K → ∀ j, j < d.ties → p.input i j = p.shared j)
    (unsat : ¬∃ W, p.Satisfies d W) : p.FalseStatement d := by
  intro o _ _
  let a := p.anchor d (fun _ => o) (fun _ _ => 0)
  by_cases ports : a.BadPorts
  · exact .inr ports
  left
  apply Classical.byContradiction
  intro wires
  apply unsat
  refine ⟨p.packOpening o,fun i hi => ?_⟩
  have bits (r : Nat) (hr : r < p.gp.M) : a.V i r = 0 ∨ a.V i r = 1 :=
    Classical.byContradiction fun ne => wires ⟨i,hi,r,height.symm ▸ hr,ne⟩
  have io (r : Nat) (hr : r < a.nPub) :
      ip a.gp.M (a.L_pub r) (a.z i) = a.pubTarget i r :=
    Int.sub_eq_zero.mp (Classical.byContradiction fun ne => ports ⟨r,hr,i,hi,ne⟩)
  obtain ⟨perCol,shared,exactTies⟩ := evalCone_padded_per_col_of_ports d p.gp.M
    p.shared p.input p.output i (p.packOpening o i) pad rows ties bits io
  refine ⟨?_,exactTies⟩
  split
  · exact perCol ‹_›
  · exact shared ((mode.resolve_left (by assumption)) i hi)

def gramRate := epsGramExact (2*p.gp.bAlpha.toNat+1) p.gp.tau

open Classical in
/-- The α relation is only needed for the additional straight-line bound. -/
noncomputable def gramFlag : FsInput → Fin N → Bool
  | .gram C _ _ G, z => decide (p.Opens C (ref C) ∧ p.Cleared d ref C G (draw p.folds fit.2.1 z))
  | _, _ => false

omit [Register X] [DecidableEq X] in
theorem gram_sparse (params : p.Parameters) (bad : p.FalseStatement d) :
    Sparse (fun x => p.gramFlag d ref fit (c.read x)) (value p.gramRate) := by
  classical
  intro x
  have no : avg (enum (Fin N)) (fun _ => bit false) ≤ value p.gramRate := by
    rw [avg_const Quantum.fpos]
    exact frac_nonneg _
  change avg _ (fun z => bit (p.gramFlag d ref fit (c.read x) z)) ≤ _
  cases c.read x with
  | gram C J Y G =>
    let a := p.anchor d ref C
    refine draw_bound p.folds fit.2.1
      (fun A => decide (p.Opens C (ref C) ∧ p.Cleared d ref C G A)) p.gramRate ?_
    by_cases opens : p.Opens C (ref C) ∧ IsSymm p.gp.K G
    · have hf : a.FalseOpening := bad (ref C) fun i hi =>
        ⟨(opens.1 i hi).1,(opens.1 i hi).2.1⟩
      have integral : a.integral := by simp [a,Anchor.integral,anchor]
      rcases hf integral with wire | ports
      · refine Nat.le_trans (Nat.mul_le_mul_right _ (filter_mono _ ?_))
          (a.gram_bound params.2.1 params.2.2.1 G opens.2 (.inl wire))
        intro A hv
        obtain ⟨_,_,v6,safe,nz⟩ := of_decide_eq_true hv
        refine Bool.and_eq_true_iff.mpr ⟨a.v6_linear G A v6,a.lift_fold G A safe ?_⟩
        rw [← a.leaf_field]
        exact nz
      · exact Nat.le_trans (Nat.mul_le_mul_right _ (filter_mono _ fun _ hv =>
          (of_decide_eq_true hv).2.2.1)) (a.port_bound params.2.1 G ports)
    · rw [no_hits]
      · simp
      · intro A
        exact Bool.eq_false_iff.mpr fun hv =>
          opens ⟨(of_decide_eq_true hv).1,(of_decide_eq_true hv).2.1⟩
  | _ => exact no

def fullRate := Anchor.larger (value p.gramRate) p.tailRate

noncomputable def combined (x : X) (z : Fin N) :=
  p.gramFlag d ref fit (c.read x) z || p.flag d ref fit (c.read x) z

omit [Register X] [DecidableEq X] in
theorem combined_sparse (params : p.Parameters) (bad : p.FalseStatement d) :
    Sparse (p.combined d ref fit c) p.fullRate := by
  intro x
  have gram := p.gram_sparse d ref fit c params bad x
  have rest := p.sparse d ref fit c x
  simp only [combined] at *
  generalize c.read x = input at gram rest ⊢
  cases input with
  | gram =>
    simp only [flag,Bool.or_false]
    exact Rat.le_trans gram (Anchor.left _ _)
  | _ =>
    simp only [gramFlag,Bool.false_or]
    exact Rat.le_trans rest (Anchor.right _ _)

end FsStatement

namespace ConcreteFsSpliffGame

variable (G : ConcreteFsSpliffGame W X N) (d : ConeDesc)
    (ref : Mat → Opening) (o : Basis W X N → Opening)

def targets (s : Basis W X N) : List X :=
  [G.codec.addr (.projection (G.output s).f.C),G.codec.addr (G.output s).gramInput]

open Classical in
noncomputable def bindingWin (s : Basis W X N) :=
  decide (G.statement.Binding ref (G.output s) (o s))

noncomputable def msisBinding :=
  winProb G.A (fun _ => G.bindingWin ref o)

def PinnedAt (s : Basis W X N) :=
  G.statement.OpensBoth ref (G.output s).f.C (o s) ∧ G.statement.Same ref (G.output s).f.C (o s)

open Classical in
noncomputable def early (H : Oracle X N) (s : Basis W X N) :=
  let f := (G.output s).f
  G.win H s && decide (G.PinnedAt ref o s ∧ G.statement.Cleared d ref f.C f.G f.A)

/-- The two addresses are H(C) and H(C,J,Y,G). Success also requires a
valid completed public proof and a non-doomed fold at cut = 2. -/
noncomputable def openingProbability :=
  simulatorProb G.A G.targets (G.early d ref o)

theorem opening_bounds :
    0 ≤ G.openingProbability d ref o ∧ G.openingProbability d ref o ≤ 1 :=
  ⟨simulatorProb_nonneg _ _ _, simulatorProb_le_one G.A 2 G.targets (fun _ => rfl) _⟩

open Classical in
noncomputable def location (s : Basis W X N) : X :=
  if h : G.statement.Marked d ref G.fit G.codec (G.output s) then h.choose else s.2.1

noncomputable def late (H : Oracle X N) (s : Basis W X N) :=
  let x := G.location d ref s
  G.statement.flag d ref G.fit (G.codec.read x) (H x)

theorem late_bound :
    winProb G.A (G.late d ref) ≤
      ((G.A.steps.length : Rat)+1)^2 * (2*G.statement.tailRate) :=
  zhandry_compressed_oracle_rbr_true_qrom_bound G.A _
    (G.statement.sparse d ref G.fit G.codec) (G.location d ref)

private theorem support (A : RealQromAlg W X N) {f g : Oracle X N → Basis W X N → Bool}
    (h : ∀ H s, runQrom A H s ≠ 0 → f H s → g H s) : winProb A f ≤ winProb A g := by
  apply avg_mono Quantum.opos
  intro H _
  apply rsum_le
  intro s _
  by_cases zero : runQrom A H s = 0
  · simp only [zero,norm_zero,ite_self]; exact Rat.le_refl
  by_cases win : f H s
  · rw [ite_eq_left win,ite_eq_left (h H s zero win)]; exact Rat.le_refl
  · rw [ite_eq_right win]
    split
    · exact nn _
    · exact Rat.le_refl

/-- The public-to-residual transfer is proved pointwise on the support
of this very circuit. There is no comparison of unrelated probabilities. -/
private theorem split_core (parsed : decodeCone G.statement.bytes = some d)
    (params : G.statement.Parameters) (event : Oracle X N → Basis W X N → Bool)
    (cover : ∀ H s, runQrom G.A H s ≠ 0 → G.win H s →
      (G.statement.OpensBoth ref (G.output s).f.C (o s) ∧
        (G.early d ref o H s → event H s)) ∨ event H s) :
    G.chance ≤ G.msisBinding ref o + (winProb G.A event +
      ((G.A.steps.length : Rat)+1)^2 * (2*G.statement.tailRate)) := by
  classical
  let branch := fun H s => event H s || G.late d ref H s
  have branches : winProb G.A branch ≤ winProb G.A event +
      winProb G.A (G.late d ref) := event_union _ (fun _ _ => Bool.or_eq_true_iff.mp)
  have split : winProb G.A (fun H s => G.bindingWin ref o s || branch H s) ≤
      G.msisBinding ref o + winProb G.A branch := event_union _ (fun _ _ => Bool.or_eq_true_iff.mp)
  refine Rat.le_trans (support G.A ?_) (Rat.le_trans split
    (Rat.add_le_add_left.mpr (Rat.le_trans branches (Rat.add_le_add_left.mpr
      (G.late_bound d ref)))))
  intro H s nz win
  rcases cover H s nz win with ⟨pair,inc⟩ | done
  case inr => exact Bool.or_eq_true_iff.mpr (.inr (Bool.or_eq_true_iff.mpr (.inl done)))
  rcases G.statement.measured_path d ref G.fit G.codec parsed params H (G.output s)
      (o s) pair win with col | ⟨same, cleared | marked⟩
  · exact Bool.or_eq_true_iff.mpr (.inl (decide_eq_true col))
  · exact Bool.or_eq_true_iff.mpr (.inr (Bool.or_eq_true_iff.mpr (.inl
      (inc (Bool.and_eq_true_iff.mpr ⟨win,decide_eq_true ⟨⟨pair,same⟩,cleared⟩⟩)))))
  · refine Bool.or_eq_true_iff.mpr (.inr (Bool.or_eq_true_iff.mpr (.inr ?_)))
    simp only [late,location,marked,↓reduceDIte]
    exact marked.choose_spec H (of_decide_eq_true (Bool.and_eq_true_iff.mp win).1)

theorem split_bound (parsed : decodeCone G.statement.bytes = some d)
    (params : G.statement.Parameters)
    (valid : ∀ H s, runQrom G.A H s ≠ 0 → G.statement.OpensBoth ref (G.output s).f.C (o s)) :
    G.chance ≤ G.msisBinding ref o + (winProb G.A (G.early d ref o) +
      ((G.A.steps.length : Rat)+1)^2 * (2*G.statement.tailRate)) :=
  G.split_core d ref o parsed params _ fun H s nz _ => .inl ⟨valid H s nz,id⟩

theorem dfms_bound :
    winProb G.A (G.early d ref o) ≤
      (2*(G.A.steps.length : Rat)+1)^(2*2) * G.openingProbability d ref o :=
  dfms_multiround_adaptive_measure_and_reprogram G.A 2 G.targets (fun _ => rfl) _

open Classical in
noncomputable def directLocation (s : Basis W X N) :=
  let t := G.output s
  if G.statement.Cleared d ref t.f.C t.f.G t.f.A then G.codec.addr t.gramInput
  else G.location d ref s

/-- Gram, mixer, field and binary challenges have disjoint tags. A
single invocation of the compressed bound therefore pays the largest
density, even when the commitment is chosen adaptively. -/
theorem direct_bound (parsed : decodeCone G.statement.bytes = some d)
    (params : G.statement.Parameters) (bad : G.statement.FalseStatement d)
    (valid : ∀ H s, runQrom G.A H s ≠ 0 → G.statement.OpensBoth ref (G.output s).f.C (o s)) :
    G.chance ≤ G.msisBinding ref o +
      ((G.A.steps.length : Rat)+1)^2 * (2*G.statement.fullRate) := by
  classical
  let hit := fun (H : Oracle X N) s => G.statement.combined d ref G.fit G.codec
    (G.directLocation d ref s) (H (G.directLocation d ref s))
  have split : winProb G.A (fun H s => G.bindingWin ref o s || hit H s) ≤
      G.msisBinding ref o + winProb G.A hit := event_union _ (fun _ _ => Bool.or_eq_true_iff.mp)
  refine Rat.le_trans (support G.A ?_) (Rat.le_trans split (Rat.add_le_add_left.mpr
    (zhandry_compressed_oracle_rbr_true_qrom_bound G.A _
      (G.statement.combined_sparse d ref G.fit G.codec params bad) (G.directLocation d ref))))
  intro H s nz win
  have pair := valid H s nz
  have link : G.codec.Linked G.statement G.fit H (G.output s) :=
    of_decide_eq_true (Bool.and_eq_true_iff.mp win).1
  apply Bool.or_eq_true_iff.mpr
  by_cases clear : G.statement.Cleared d ref (G.output s).f.C (G.output s).f.G (G.output s).f.A
  · right
    obtain ⟨tag,coin⟩ := link.2.1
    simp only [hit,directLocation,clear,↓reduceIte,FsStatement.combined,tag]
    apply Bool.or_eq_true_iff.mpr
    left
    rw [FsTranscript.gramInput,FsStatement.gramFlag]
    exact decide_eq_true ⟨pair.2,coin ▸ clear⟩
  · rcases G.statement.measured_path d ref G.fit G.codec parsed params H (G.output s)
        (o s) pair win with col | ⟨_,path⟩
    · exact .inl (decide_eq_true col)
    · have marked := path.resolve_left clear
      right
      simp only [hit,directLocation,clear,↓reduceIte,FsStatement.combined,location,marked,↓reduceDIte]
      exact Bool.or_eq_true_iff.mpr (.inr (marked.choose_spec H link))

end ConcreteFsSpliffGame


variable {D : Nat} [NeZero D]

namespace FsStatement

variable (p : FsStatement) (read : Fin D → Opening)

open Classical in
/-- An oracle-independent reference. Enumeration is finite but can be
exponential. The query bound does not assert an efficient opening finder. -/
noncomputable def reference (C : Mat) : Opening :=
  read (((enum (Fin D)).find? fun i => decide (p.Opens C (read i))).getD 0)

theorem reference_opens {C : Mat} (i : Fin D) (op : p.Opens C (read i)) :
    p.Opens C (p.reference read C) := by
  classical
  unfold reference
  cases h : (enum (Fin D)).find? (fun j => decide (p.Opens C (read j))) with
  | none => exact False.elim (List.find?_eq_none.mp h i (Register.full _) (decide_eq_true op))
  | some j =>
    have hj := List.find?_some h
    exact of_decide_eq_true hj

end FsStatement

namespace UnruhCollapsingGame
variable (U : UnruhCollapsingGame W X N D) (p : FsStatement)
    (c : FsCodec X) (out : Basis W X N → FsTranscript) (read : Fin D → Opening)

def real (fit : p.Fits N) : ConcreteFsSpliffGame W X N := ⟨p,fit,c,U.A,out⟩

def hybrid (fit : p.Fits N) : ConcreteFsSpliffGame (Fin D × W) X N :=
  ⟨p,fit,c,U.measured,fun s => out (forget s)⟩

def recordOpening (s : Basis (Fin D × W) X N) := read s.1.1

open Classical in
noncomputable def onCommitment (C : Mat) (v : State W X N) : State W X N :=
  fun s => if (out s).f.C = C then v s else 0

/-- Classical C is available at the cut and is retained. This block
condition allows the suffix to use C as classical control. It does not
require it to preserve *any* part of the joint opening register. -/
def KeepsCommitment := ∀ H C v, U.suffix H (onCommitment out C v) =
  onCommitment out C (U.suffix H v)

/-- A valid sender in the joint-opening version of the collapsing game.
Codes refer to the active coordinates only. The second clause rules out
learning additional information from unused padding or a workspace tag. -/
def ValidSender :=
  (∀ H s, runQrom U.prepare H s ≠ 0 → p.Opens (out s).f.C (read (U.label s))) ∧
  (∀ i j, (∀ a, a < p.gp.K →
    (∀ k, k < p.n → (read i).1 a k = (read j).1 a k) ∧
    (∀ k, k < p.key.width → (read i).2 a k = (read j).2 a k)) → i = j)

omit [DecidableEq X] [NeZero D] in
theorem measures_opening (valid : U.ValidSender p out read) (s t : Basis W X N) :
    U.label s = U.label t ↔ ∀ a, a < p.gp.K →
      (∀ k, k < p.n → (read (U.label s)).1 a k = (read (U.label t)).1 a k) ∧
      (∀ k, k < p.key.width → (read (U.label s)).2 a k = (read (U.label t)).2 a k) :=
  ⟨fun h => by rw [h]; exact fun _ _ => ⟨fun _ _ => rfl, fun _ _ => rfl⟩,valid.2 _ _⟩

omit [DecidableEq X] [NeZero D] in
/-- Measuring just C first gives exactly the same amplitude on each
output block. The opening is still coherent within that block. -/
theorem classical_commitment (keep : U.KeepsCommitment out) (H : Oracle X N)
    (s : Basis W X N) :
    U.suffix H (onCommitment out (out s).f.C (runQrom U.prepare H)) s = runQrom U.A H s := by
  rw [keep,A,RealQromAlg.follow_run]
  exact ite_eq_left rfl

omit [DecidableEq X] in
theorem measured_valid (keep : U.KeepsCommitment out) (valid : U.ValidSender p out read)
    (H : Oracle X N) (s : Basis (Fin D × W) X N) (nz : runQrom U.measured H s ≠ 0) :
    p.OpensBoth (p.reference read) (out (forget s)).f.C (recordOpening read s) := by
  classical
  let C := (out (forget s)).f.C
  let v := U.project s.1.1 (runQrom U.prepare H)
  have nonzero : U.suffix H (onCommitment out C v) (forget s) ≠ 0 := by
    rw [keep]
    unfold onCommitment
    rw [ite_eq_left (show (out (forget s)).f.C = C from rfl)]
    change U.branch H s.1.1 (forget s) ≠ 0
    rw [← U.measured_amplitude]
    exact nz
  have op : p.Opens C (read s.1.1) := by
    apply Classical.byContradiction
    intro bad
    have zero : onCommitment out C v = fun _ => 0 := by
      funext t
      unfold onCommitment v project
      split
      next eq =>
        split
        next code =>
          apply Classical.byContradiction
          intro live
          exact bad (eq ▸ code.symm ▸ valid.1 H t live)
        next => rfl
      next => rfl
    rw [zero] at nonzero
    have un : IsUnitary (enum (Basis W X N)) (U.suffix H) :=
      fun u w => ((evolve_unitary H U.later) _ _).trans (U.resume.unitary u w)
    exact nonzero (congrFun (un.zero Register.full) _)
  exact ⟨op,p.reference_opens read _ op⟩

end UnruhCollapsingGame

open UnruhCollapsingGame in
/-- Compressing-key Fiat–Shamir soundness for valid joint-opening senders.
The same finite oracle and the same Q are used throughout. The first
inequality measures and reprograms at cut 2. The second prices the Gram
round directly. No key switch or injectivity premise is used. The
advantages are probabilities of the specified circuits, not hypotheses
on the gap to another verifier. No hardness or efficiency claim is made. -/
theorem spliff_bona_fide_adaptive_qrom_soundness
    (p : FsStatement) (d : ConeDesc) (parsed : decodeCone p.bytes = some d)
    (params : p.Parameters) (bad : p.FalseStatement d)
    (c : FsCodec X) (fit : p.Fits N)
    (U : UnruhCollapsingGame W X N D) (out : Basis W X N → FsTranscript)
    (read : Fin D → Opening) (keep : U.KeepsCommitment out) (valid : U.ValidSender p out read) :
    let real := U.real p c out fit
    let measured := U.hybrid p c out fit
    let Q : Rat := U.A.steps.length
    let ref := p.reference read
    let col := U.collapsingAdv real.win
    let binding := measured.msisBinding ref (recordOpening read)
    let early := measured.openingProbability d ref (recordOpening read)
    real.chance ≤ col + (binding + ((2*Q+1)^(2*2) * early + (Q+1)^2 * (2*p.tailRate))) ∧
    real.chance ≤ col + (binding + (Q+1)^2 * (2*p.fullRate)) := by
  intro real measured Q ref col binding early
  have h := measured.split_bound d ref (recordOpening read) parsed params
    (U.measured_valid p out read keep valid)
  have transfer := Rat.le_trans (U.shift real.win).1 (Rat.add_le_add_left.mpr h)
  have q : measured.A.steps.length = U.A.steps.length := U.same_queries
  have dfms := measured.dfms_bound d ref (recordOpening read)
  have direct := measured.direct_bound d ref (recordOpening read) parsed params bad
    (U.measured_valid p out read keep valid)
  rw [q] at transfer dfms direct
  exact ⟨Rat.le_trans transfer (Rat.add_le_add_left.mpr (Rat.add_le_add_left.mpr
    (Rat.add_le_add_right.mpr dfms))), Rat.le_trans (U.shift real.win).1
    (Rat.add_le_add_left.mpr direct)⟩


namespace ConcreteFsSpliffGame
variable (G : ConcreteFsSpliffGame W X N) (d : ConeDesc)

open Classical in
/-- A mathematical selector for the unrestricted query bound. Its value
off the image is never used to infer binding or opening validity. -/
noncomputable def representative (p : FsStatement) (C : Mat) : Opening :=
  if h : ∃ o, p.Opens C o then h.choose else (fun _ _ => 0,fun _ _ => 0)

open Classical in
/-- For a public-output algorithm there may be no short preimage at all.
Keep precisely those accepted outputs in the simulator, as well as the
ordinary early successes. Collapsing cannot manufacture an opening. -/
noncomputable def publicEarly (H : Oracle X N) (s : Basis W X N) :=
  let f := (G.output s).f
  G.win H s && decide ((¬∃ o, G.statement.Opens f.C o) ∨
    G.statement.Cleared d (representative G.statement) f.C f.G f.A)

/-- Every Q-query adversary, with no cut, classical-register or sender
hypothesis. Here the binding event can only be a response collision since
the same representative occupies both positions of the opening pair. -/
theorem unrestricted (parsed : decodeCone G.statement.bytes = some d)
    (params : G.statement.Parameters) :
    let Q : Rat := G.A.steps.length
    let ref := representative G.statement
    G.chance ≤ G.msisBinding ref (fun s => ref (G.output s).f.C) +
      ((2*Q+1)^(2*2) * simulatorProb G.A G.targets (G.publicEarly d) +
      (Q+1)^2 * (2*G.statement.tailRate)) := by
  classical
  intro Q ref
  refine Rat.le_trans (G.split_core d ref _ parsed params (G.publicEarly d) ?_)
    (Rat.add_le_add_left.mpr (Rat.add_le_add_right.mpr
      (dfms_multiround_adaptive_measure_and_reprogram G.A 2 G.targets (fun _ => rfl) _)))
  intro H s _ win
  by_cases has : ∃ o, G.statement.Opens (G.output s).f.C o
  · have op : G.statement.Opens (G.output s).f.C (ref (G.output s).f.C) := by
      unfold ref representative
      rw [dite_eq_left has]
      exact has.choose_spec
    refine .inl ⟨⟨op,op⟩,fun h => ?_⟩
    exact Bool.and_eq_true_iff.mpr ⟨win,decide_eq_true (.inr
      (of_decide_eq_true (Bool.and_eq_true_iff.mp h).2).2)⟩
  · exact .inr (Bool.and_eq_true_iff.mpr ⟨win,decide_eq_true (.inl has)⟩)

end ConcreteFsSpliffGame

section Noncompressing

private theorem larger_le {x y z : Rat} (hx : x ≤ z) (hy : y ≤ z) :
    Anchor.larger x y ≤ z := by
  unfold Anchor.larger
  split <;> assumption

private theorem full_le (p : FsStatement) (a : Anchor) (profile : p.gp = a.gp)
    (bits : value (Frac.twoNeg p.kOut) ≤ a.maxRate) : p.fullRate ≤ a.maxRate := by
  have gram : p.gramRate = a.gramRate := by rw [FsStatement.gramRate,profile]; rfl
  unfold FsStatement.fullRate FsStatement.tailRate
  rw [gram]
  exact larger_le (Rat.le_trans (Anchor.left _ _) (Anchor.right _ _))
    (larger_le (Rat.le_trans (Anchor.right _ _) (Anchor.right _ _)) bits)

variable {V Y : Type} {M : Nat} [Register V] [Register Y] [DecidableEq Y] [NeZero M]

open UnruhCollapsingGame in
/-- Comparison with the fixed-anchor, injective-mode formula. Only that
mode needs a switch estimate. It has its own key, and the conclusion
exhibits its necessary capacity. The plain bound comes directly from
the concrete theorem above when the binary rate fits the same envelope.
This does not establish an MLWE switch between different key shapes. -/
theorem fixed_anchor_noncompressing_comparison
    (a : Anchor) (pin : a.Pinned) (hB : 0 < a.B) (ht : 1 ≤ a.gp.tau)
    (falseAnchor : a.FalseOpening) (fresh : Bool)
    (dualReal : ConcreteFsSpliffGame V Y M) (dual : Experiment (a.protocol fresh) V Y M)
    (ext : Measurement (Basis V Y M)) (k : CommitmentKey)
    (key : ∀ s, ext.key s = k) (hq : 0 < k.main.q) (inj : k.InjectiveOnShort a.gp.M)
    (mlwe : Rat)
    (switch : dualReal.chance - winProb dual.alg (ext.measuredWin a dual) ≤ mlwe)
    (p : FsStatement) (d : ConeDesc) (parsed : decodeCone p.bytes = some d)
    (params : p.Parameters) (bad : p.FalseStatement d) (profile : p.gp = a.gp)
    (bits : value (Frac.twoNeg p.kOut) ≤ a.maxRate)
    (c : FsCodec X) (fit : p.Fits N)
    (U : UnruhCollapsingGame W X N D) (out : Basis W X N → FsTranscript)
    (read : Fin D → Opening) (keep : U.KeepsCommitment out) (valid : U.ValidSender p out read) :
    let plainReal := U.real p c out fit
    let collapse := U.collapsingAdv plainReal.win
    let msis_binding := (U.hybrid p c out fit).msisBinding (p.reference read) (recordOpening read)
    (2*k.bound+1)^(a.gp.M+k.width) ≤ k.main.q^k.main.rows ∧
    dualReal.chance ≤ mlwe + ((dual.alg.steps.length : Rat)+1)^2 * (2*a.maxRate) ∧
    plainReal.chance ≤ collapse + (msis_binding +
      ((U.A.steps.length : Rat)+1)^2 * (2*a.maxRate)) := by
  intro plainReal collapse msis_binding
  refine ⟨inj.capacity hq,?_,?_⟩
  · have cost : dualReal.chance ≤ mlwe + winProb dual.alg (ext.measuredWin a dual) := by
      simpa only [Rat.sub_add_cancel] using
        (Rat.add_le_add_right (c := winProb dual.alg (ext.measuredWin a dual))).mpr switch
    have hn : 0 ≤ a.maxRate := Rat.le_trans (frac_nonneg a.binRate) (Anchor.left _ _)
    exact Rat.le_trans cost (Rat.add_le_add_left.mpr
      (Rat.le_trans (ext.injective_transfer a dual (fun s => (key s).symm ▸ inj))
        (dual.straightline (a.sound pin hB ht falseAnchor fresh) hn fun i _ => a.cap fresh i)))
  · have h := (spliff_bona_fide_adaptive_qrom_soundness p d parsed params bad c fit
      U out read keep valid).2
    refine Rat.le_trans h (Rat.add_le_add_left.mpr (Rat.add_le_add_left.mpr
      (Rat.mul_le_mul_of_nonneg_left (Rat.mul_le_mul_of_nonneg_left (full_le p a profile bits)
        (by decide)) (Rat.pow_nonneg (Rat.add_nonneg Rat.natCast_nonneg (by decide))))))

end Noncompressing

/-! ## Two-sided rotations (Liu, §3)

The scalar computation starts at the principal-plane decomposition of Lemma 2.
We stop at scale k and send the remaining mass to a dummy branch. No infinite
series or real trigonometric evaluation is needed. -/
namespace Rotation

/-- c = cos(2φ). The second coordinate below is multiplied by sin(2φ)
in the orthonormal basis, so even the endpoints use rational arithmetic. -/
structure Plane where
  c : Rat
  unit : 0 ≤ 1 - c*c

namespace Plane

variable (p : Plane)

def turn (v : Rat × Rat) : Rat × Rat :=
  (p.c*v.1 - (1-p.c*p.c)*v.2, v.1 + p.c*v.2)

def power : Nat → Rat × Rat
  | 0 => (1,0)
  | n+1 => p.turn (power n)

def cos (n : Nat) := (p.power n).1

theorem norm (n : Nat) :
    (p.power n).1 * (p.power n).1 + (1-p.c*p.c)*(p.power n).2*(p.power n).2 = 1 := by
  induction n with
  | zero => rw [power]; dsimp only; grind only
  | succ n ih =>
    rw [power]
    dsimp only [turn]
    grind only

theorem cosine_sq (n : Nat) : p.cos n * p.cos n ≤ 1 := by
  have h := Rat.mul_nonneg p.unit (Quantum.sq (p.power n).2)
  have e := p.norm n
  unfold cos
  grind only

theorem cosine_lo (n : Nat) : -1 ≤ p.cos n := by
  have h := p.cosine_sq n
  have s := Quantum.sq (p.cos n + 1)
  grind only

theorem add (n m : Nat) :
    p.power (n+m) =
      ((p.power n).1*(p.power m).1 - (1-p.c*p.c)*(p.power n).2*(p.power m).2,
       (p.power n).1*(p.power m).2 + (p.power n).2*(p.power m).1) := by
  induction m with
  | zero => rw [Nat.add_zero,power]; apply Prod.ext <;> dsimp only <;> grind only
  | succ m ih =>
    rw [← Nat.add_assoc, power, ih, power]
    apply Prod.ext <;> dsimp only [turn] <;> grind only

/-- Pair the odd harmonics 4j+1 and 4j+3 around 4j+2. -/
theorem pair (j : Nat) :
    (p.cos (2*(2*j)+1) + p.cos (2*(2*j+1)+1)) * (1/2) =
      p.c * (2 * p.cos (2*j+1) * p.cos (2*j+1) - 1) := by
  let m := 2*(2*j)+1
  have neighbors (m : Nat) : (p.cos m + p.cos (m+2)) * (1/2) = p.c * p.cos (m+1) := by
    unfold cos
    simp only [power,turn]
    grind only
  have dbl (n : Nat) : p.cos (n+n) = 2 * p.cos n * p.cos n - 1 := by
    unfold cos
    rw [p.add]
    have h := p.norm n
    dsimp only
    grind only
  rw [show 2*(2*j+1)+1 = m+2 by unfold m; omega, neighbors m,
    show m+1 = (2*j+1)+(2*j+1) by unfold m; omega, dbl]

def success : Rat := (1+p.c)*(1/2)

/-- The forward acceptance probability occurs once on the way in and
again on the way back, for the very same count j. -/
def coherent (j : Nat) : Rat :=
  let a := (1 + p.cos (2*j+1)) * (1/2)
  a*a

end Plane

/-- h independent bits, giving J uniform on [0,2^h). -/
def scale : Nat → (Nat → Rat) → Rat
  | 0, f => f 0
  | h+1, f => scale h (fun j => (f (2*j) + f (2*j+1)) * (1/2))

theorem scale_mono (h : Nat) {f g : Nat → Rat} (le : ∀ j, f j ≤ g j) :
    scale h f ≤ scale h g := by
  induction h generalizing f g with
  | zero => exact le 0
  | succ h ih =>
    rw [scale,scale]
    apply ih
    intro j
    have := le (2*j)
    have := le (2*j+1)
    grind only

theorem scale_const (h : Nat) (a : Rat) : scale h (fun _ => a) = a := by
  induction h with
  | zero => rfl
  | succ h ih =>
    rw [scale, show (a+a)*(1/2) = a by grind only, ih]

theorem scale_affine (h : Nat) (f g : Nat → Rat) (a b c : Rat) :
    scale h (fun j => a + b*f j + c*g j) = a + b*scale h f + c*scale h g := by
  induction h generalizing f g with
  | zero => rfl
  | succ h ih =>
    simp only [scale]
    rw [← ih]
    apply congrArg (scale h)
    funext j
    grind only

theorem scale_mul (h : Nat) (a : Rat) (f : Nat → Rat) :
    scale h (fun j => a * f j) = a * scale h f := by
  simpa only [Rat.zero_add,Rat.add_zero,Rat.zero_mul] using scale_affine h f f 0 a 0


/-- Probability of reaching scale h, before the independent 3/4 stop test. -/
def tail (h : Nat) : Rat := (1/4)^h

theorem tail_nn (h : Nat) : 0 ≤ tail h := Rat.pow_nonneg (by grind only)

theorem tail_next (h : Nat) : tail (h+1) = tail h * (1/4) := Rat.pow_succ _ _

/-- Stop at the first selected scale below k. The tail is a zero-cost
dummy with the same output in both worlds. -/
def draw : Nat → (Nat → Rat) → Rat
  | 0, _ => 0
  | h+1, f => draw h f + 3 * tail (h+1) * scale h f

theorem draw_const (k : Nat) : draw k (fun _ => 1) + tail k = 1 := by
  induction k with
  | zero => rw [draw,tail,Rat.pow_zero,Rat.zero_add]
  | succ k ih => rw [draw, scale_const, tail_next]; grind only

theorem draw_add (k : Nat) (f g : Nat → Rat) (a : Rat) :
    draw k (fun j => a*f j + g j) = a * draw k f + draw k g := by
  have eq (h) : scale h (fun j => a*f j + g j) = a * scale h f + scale h g := by
    simpa only [Rat.zero_add, Rat.one_mul] using scale_affine h f g 0 a 1
  induction k with
  | zero => simp only [draw, Rat.mul_zero, Rat.add_zero]
  | succ k ih => rw [draw, draw, draw, ih, eq]; grind only

namespace Plane
variable (p : Plane)

/-- Normalized second harmonic at the preceding scale. -/
def harmonic : Nat → Rat
  | 0 => 1
  | h+1 => scale h (fun j => 2 * p.cos (2*j+1) * p.cos (2*j+1) - 1)

theorem harmonic_lo (h : Nat) : -1 ≤ p.harmonic h := by
  cases h with
  | zero => rw [harmonic]; grind only
  | succ h =>
    rw [harmonic, ← scale_const h (-1)]
    apply scale_mono
    intro j
    have := Quantum.sq (p.cos (2*j+1))
    grind only

theorem mean_cos (h : Nat) :
    scale h (fun j => p.cos (2*j+1)) = p.c * p.harmonic h := by
  cases h with
  | zero => simp only [scale,cos,power,turn,harmonic]; grind only
  | succ h =>
    rw [scale,harmonic,← scale_mul]
    exact congrArg (scale h) (funext p.pair)

theorem fourth (h : Nat) :
    8 * scale h p.coherent = 3 + 4 * p.c * p.harmonic h + p.harmonic (h+1) := by
  let f := fun j => p.cos (2*j+1)
  let g := fun j => 2*f j*f j-1
  have eq : (fun j => 8 * p.coherent j) = fun j => 3 + 4*f j + 1*g j := by
    funext j
    dsimp only [coherent,g,f]
    grind only
  rw [← scale_mul, eq, scale_affine]
  unfold g f
  rw [mean_cos,harmonic]
  grind only

/-- The finite telescoping estimate keeps the signed boundary harmonic.
The induction increment after cancellation is 6·tail·success·(1+harmonic). -/
private theorem telescope (h : Nat) :
    4*p.success + tail (h+1) * (8*p.success + 3*p.harmonic (h+1) - 3) ≤
      8 * draw (h+1) p.coherent := by
  induction h with
  | zero =>
    have eq := p.fourth 0
    rw [harmonic] at eq
    rw [draw,draw,tail_next,show tail 0 = 1 from Rat.pow_zero _]
    unfold success
    grind only
  | succ h ih =>
    have ok : 0 ≤ p.success := by
      have lo := p.cosine_lo 1
      simp only [cos,power,turn] at lo
      unfold success
      grind only
    have nn := Rat.mul_nonneg (tail_nn (h+1)) (Rat.mul_nonneg ok
      (show 0 ≤ 1+p.harmonic (h+1) by have := p.harmonic_lo (h+1); grind only))
    have eq := congrArg (fun x => tail (h+1) * x) (p.fourth (h+1))
    rw [draw,tail_next (h+1)]
    unfold success at *
    grind only

theorem lower (k : Nat) (hk : 0 < k) :
    p.success * (1/2) - tail k ≤ draw k p.coherent := by
  cases k with
  | zero => contradiction
  | succ h =>
    have ok := p.cosine_lo 1
    simp only [cos,power,turn] at ok
    have nn := Rat.mul_nonneg (tail_nn (h+1))
      (show 0 ≤ 8*p.success + 3*p.harmonic (h+1) + 5 by
        have := p.harmonic_lo (h+1)
        unfold success
        grind only)
    have := p.telescope h
    grind only

end Plane


/-- Both stages together use at most 2(2J+1) response calls. -/
def odd (j : Nat) : Rat := 2*(j : Rat)+1
def calls (j : Nat) := 2*odd j
def squared (j : Nat) := odd j * odd j

theorem scale_calls (h : Nat) : scale (h+1) calls = 2 * scale h calls := by
  rw [scale, ← scale_mul]
  apply congrArg (scale h)
  funext j
  simp only [calls, odd, Rat.natCast_add, Rat.natCast_mul, Rat.natCast_ofNat]
  grind only

theorem scale_squared (h : Nat) :
    scale (h+1) squared = 1 + 4 * scale h squared := by
  have eq : (fun j => (squared (2*j) + squared (2*j+1)) * (1/2)) =
      fun j => 1 + 4*squared j + 0*squared j := by
    funext j
    simp only [squared, odd, Rat.natCast_add, Rat.natCast_mul, Rat.natCast_ofNat]
    grind only
  rw [scale,eq,scale_affine,Rat.zero_mul,Rat.add_zero]

theorem measured_scale (h : Nat) :
    3 * tail (h+1) * scale h squared + tail (h+1) = 1 := by
  induction h with
  | zero =>
    simp only [scale, squared, odd, Rat.natCast_ofNat, tail, Rat.pow_zero,
      Rat.pow_succ]
    grind only
  | succ h ih =>
    rw [scale_squared,tail_next (h+1)]
    grind only

theorem expected_calls (k : Nat) : draw k calls ≤ 3 := by
  have exactCost (h : Nat) :
      draw h calls + (3/2)*tail h*scale h calls = 3 := by
    induction h with
    | zero =>
      simp only [draw,scale,calls,odd,Rat.natCast_ofNat,tail,Rat.pow_zero]
      grind only
    | succ h ih =>
      rw [draw,scale_calls,tail_next]
      grind only
  have nonneg : 0 ≤ scale k calls := by
    rw [← scale_const k 0]
    apply scale_mono
    intro j
    have := Rat.natCast_nonneg (a := j)
    unfold calls odd
    grind only
  have := Rat.mul_nonneg (tail_nn k) nonneg
  have := exactCost k
  grind only

theorem measured (k : Nat) (n : Rat) (f : Nat → Rat)
    (bound : ∀ j, n * f j ≤ squared j) :
    n * draw k f ≤ (k : Rat) := by
  induction k with
  | zero => simp only [draw,Rat.mul_zero,Rat.natCast_ofNat]; exact Rat.le_refl
  | succ k ih =>
    have single := scale_mono k bound
    rw [scale_mul] at single
    have h := Rat.mul_le_mul_of_nonneg_left single (tail_nn (k+1))
    have := measured_scale k
    have := tail_nn (k+1)
    rw [draw,Rat.natCast_add,Rat.natCast_ofNat]
    grind only

theorem tail_bound (k n : Nat) (hk : n ≤ 4^k) : (n : Rat)*tail k ≤ 1 := by
  have eq (h : Nat) : ((4^h : Nat) : Rat) * tail h = 1 := by
    induction h with
    | zero => simp only [Nat.pow_zero,Rat.natCast_ofNat,tail,Rat.pow_zero,Rat.one_mul]
    | succ h ih =>
      rw [Nat.pow_succ,Rat.natCast_mul,Rat.natCast_ofNat,tail_next]
      grind only
  exact (eq k) ▸ Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr hk) (tail_nn k)

/-- Rational weights combine the first-stage classical branches and the
orthogonal principal planes. -/
structure Component where
  mass : Rat
  nn : 0 ≤ mass
  plane : Plane

def mix (ps : List Component) (f : Plane → Rat) : Rat :=
  (ps.map fun p => p.mass * f p.plane).sum

def ccb (ps : List Component) := mix ps Plane.success
def joint (ps : List Component) (j : Nat) := mix ps (fun p => p.coherent j)

theorem coherent_lower (k : Nat) (hk : 0 < k) (ps : List Component)
    (normalized : mix ps (fun _ => 1) = 1) :
    ccb ps * (1/2) - tail k ≤ draw k (joint ps) := by
  suffices ∀ xs, ccb xs * (1/2) - tail k * mix xs (fun _ => 1) ≤ draw k (joint xs) by
    simpa only [normalized,Rat.mul_one] using this ps
  intro xs
  induction xs with
  | nil =>
    have z (h : Nat) : draw h (fun _ => 0) = 0 := by
      induction h with
      | zero => rfl
      | succ h ih => rw [draw,scale_const,ih,Rat.mul_zero,Rat.add_zero]
    change (0 : Rat)*(1/2) - tail k * 0 ≤ draw k (fun _ => 0)
    rw [z]
    grind only
  | cons p ps ih =>
    have bound := Rat.mul_le_mul_of_nonneg_left (p.plane.lower k hk) p.nn
    change (p.mass * p.plane.success + ccb ps) * (1/2) -
        tail k * (p.mass * 1 + mix ps (fun _ => 1)) ≤
      draw k (fun j => p.mass * p.plane.coherent j + joint ps j)
    rw [draw_add]
    grind only

end Rotation


namespace Rotation

/-- Sign (-1)^n in the odd-multiple estimate. -/
def sign : Nat → Rat
  | 0 => 1
  | n+1 => -sign n

private theorem sign_sq (n : Nat) : sign n * sign n = 1 := by
  induction n with
  | zero => rw [sign, Rat.one_mul]
  | succ n ih => rw [sign,Rat.neg_mul,Rat.mul_neg,Rat.neg_neg,ih]

private theorem sign_odd (j : Nat) : sign (2*j+1) = -1 := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [show 2*(j+1)+1 = (2*j+1)+2 by omega, sign, sign, Rat.neg_neg, ih]

namespace Plane

variable (p : Plane)

def lengthSq (a b : Rat) := a*a + (1-p.c*p.c)*b*b

private theorem triangle (n a b u v : Rat) :
    n * p.lengthSq (a+u) (b+v) ≤
      (n+1) * (p.lengthSq a b + n * p.lengthSq u v) := by
  have := Quantum.sq (a - n*u)
  have := Rat.mul_nonneg p.unit (Quantum.sq (b - n*v))
  unfold lengthSq
  grind only

private theorem delta (n : Nat) :
    p.lengthSq ((p.power n).1 - sign n) (p.power n).2 = 2*(1 - sign n*p.cos n) := by
  have := p.norm n
  have := sign_sq n
  unfold lengthSq cos
  grind only

/-- Squared chord from (-1)^n to exp(2inφ), bounded by n times
the single-step chord in length. -/
private theorem chord (n : Nat) :
    2*(1 - sign n*p.cos n) ≤ (n : Rat)*n*(2*(1+p.c)) := by
  induction n with
  | zero => simp only [sign,cos,power,Rat.natCast_ofNat]; grind only
  | succ n ih =>
    by_cases hn : n = 0
    · subst n
      simp only [sign,cos,power,turn]
      grind only
    have pos := Rat.natCast_pos.mpr (Nat.pos_of_ne_zero hn)
    let a := (p.power n).1 - sign n
    let b := (p.power n).2
    let u := sign n * (1 + p.c)
    let v := sign n
    have turnEq : p.lengthSq (p.turn (a,b)).1 (p.turn (a,b)).2 = 2*(1-sign n*p.cos n) := by
      rw [← p.delta]
      dsimp only [turn,lengthSq,a,b]
      grind only
    have unitEq : p.lengthSq u v = 2*(1+p.c) := by
      have := sign_sq n
      unfold lengthSq u v
      grind only
    have stepEq : p.lengthSq ((p.turn (a,b)).1 + u) ((p.turn (a,b)).2 + v) =
        2*(1-sign (n+1)*p.cos (n+1)) := by
      rw [← p.delta, power, sign]
      dsimp only [turn,lengthSq,a,b,u,v]
      grind only
    have h := p.triangle n (p.turn (a,b)).1 (p.turn (a,b)).2 u v
    rw [stepEq,turnEq,unitEq] at h
    have ih' := Rat.mul_le_mul_of_nonneg_left ih (Rat.le_of_lt pos)
    rw [Rat.natCast_add,Rat.natCast_ofNat]
    apply Rat.le_of_mul_le_mul_left _ pos
    grind only

def acceptance (j : Nat) := (1+p.cos (2*j+1)) * (1/2)

theorem amplification (j : Nat) : p.acceptance j ≤ squared j * p.success := by
  have h := p.chord (2*j+1)
  rw [sign_odd] at h
  simp only [Rat.natCast_add,Rat.natCast_mul,Rat.natCast_ofNat] at h
  unfold acceptance squared odd success
  grind only

end Plane

theorem measured_plane (ps : List Component) (j : Nat) :
    mix ps (fun p => p.acceptance j) ≤ squared j * ccb ps := by
  induction ps with
  | nil => change (0 : Rat) ≤ squared j * 0; rw [Rat.mul_zero]; exact Rat.le_refl
  | cons p ps ih =>
    change p.mass * p.plane.acceptance j + mix ps (fun q => q.acceptance j) ≤
      squared j * (p.mass * p.plane.success + ccb ps)
    have := Rat.mul_le_mul_of_nonneg_left (p.plane.amplification j) p.nn
    grind only

end Rotation

open Rotation in
omit [NeZero D] in
/-- The signed gap is averaged *before* taking the absolute value.
The first plane decomposition is shared across j. In the second, project
each measured outcome back into its planes. The readout identity expresses
that each verified outcome fixes one of C uniform challenges. These are
the circuit-side hypotheses of Liu's Lemma 2. No bound on the gap is assumed.

For 2^128 labels take k = 64. Liu's Theorem 1 has a logarithmic additive
correction. The last implication states a constant-factor form above that
explicit threshold. -/
theorem two_sided_rotation_linear_loss_bound
    (C k : Nat) (large : 2 ≤ C) (cover : C ≤ 4^k)
    (U : Nat → UnruhCollapsingGame W X N D)
    (test : Nat → Oracle X N → Basis W X N → Bool)
    (ps : List Component) (post : Nat → List Component)
    (normalized : mix ps (fun _ => 1) = 1)
    (coherent : ∀ j, (U j).unobserved (test j) = joint ps j)
    (projected : ∀ j, (U j).observed (test j) = mix (post j) (fun p => p.acceptance j))
    (readout : ∀ j, (C : Rat) * ccb (post j) = mix (post j) (fun _ => 1))
    (subprob : ∀ j, mix (post j) (fun _ => 1) ≤ 1) :
    let ε := ccb ps
    let adv := (Rotation.draw k (fun j => (U j).unobserved (test j)) -
      Rotation.draw k (fun j => (U j).observed (test j))).abs
    Rotation.draw k calls ≤ 3 ∧
    ε * (1/2) - ((k : Rat)+1) / C ≤ adv ∧
    ((4*(k : Rat)+3) / C ≤ ε → (1/4) * (ε - 1/(C : Rat)) ≤ adv) := by
  intro ε adv
  have hk : 0 < k := by
    cases k with
    | zero => rw [Nat.pow_zero] at cover; omega
    | succ => omega
  have pos : (0 : Rat) < C := Rat.natCast_pos.mpr (by omega)
  have bound (j : Nat) : (C : Rat) * (U j).observed (test j) ≤ squared j := by
    rw [projected]
    have h := Rat.mul_le_mul_of_nonneg_left (measured_plane (post j) j) (Rat.le_of_lt pos)
    rw [← Rat.mul_assoc, Rat.mul_comm (C : Rat) (squared j), Rat.mul_assoc, readout] at h
    have hn : 0 ≤ squared j := Quantum.sq _
    have := Rat.mul_le_mul_of_nonneg_left (subprob j) hn
    grind only
  have r₀ := coherent_lower k hk ps normalized
  have r₁ := measured k C (fun j => (U j).observed (test j)) bound
  have htail := tail_bound k C cover
  have lin : ε * (1/2) - ((k : Rat)+1) / C ≤ adv := by
    unfold adv
    rw [funext coherent]
    have le (a : Rat) : a ≤ a.abs := by
      rcases (Rat.le_total : 0 ≤ a ∨ a ≤ 0) with h | h
      · rw [Rat.abs_of_nonneg h]; exact Rat.le_refl
      · rw [Rat.abs_of_nonpos h]; grind only
    apply Rat.le_trans _ (le _)
    apply Rat.le_of_mul_le_mul_right _ pos
    have r := Rat.mul_le_mul_of_nonneg_right r₀ (Rat.le_of_lt pos)
    have cancel := Rat.div_mul_cancel (a := (k : Rat)+1) (Rat.ne_of_gt pos)
    unfold ε
    grind only
  refine ⟨expected_calls k, lin, ?_⟩
  intro high
  rw [Rat.div_def] at high lin ⊢
  grind only

/-! ## Sparse-input binary linear commitments (Chen, Definition 2.1)

A per-key game identity. Applying a uniform-key LPN assumption requires
averaging the signed experiments over that key law. -/
namespace OneHot

variable {w d rows : Nat}

abbrev Word (w d : Nat) := Fin w → Fin d
abbrev Matrix (rows w d : Nat) := Fin rows → Fin w → Fin d → Fin 2

/-- The classical commitment must retain the whole binary digest. -/
structure Encoding (rows : Nat) where
  write : (Fin rows → Fin 2) → Mat
  read : Mat → Fin rows → Fin 2
  roundtrip : ∀ y, read (write y) = y

def expand (σ : Word w d) (i : Fin w) (j : Fin d) : Fin 2 :=
  if σ i = j then 1 else 0

theorem single_bit (σ : Word w d) (i : Fin w) :
    ∃ j, expand σ i j = 1 ∧ ∀ k, expand σ i k = 1 → k = j := by
  refine ⟨σ i, ite_eq_left rfl, ?_⟩
  intro k h
  by_cases e : σ i = k
  · exact e.symm
  · rw [expand, ite_eq_right e] at h
    contradiction

theorem injective {σ τ : Word w d} (eq : expand σ = expand τ) : σ = τ := by
  funext i
  have h := congrFun (congrFun eq i) (σ i)
  by_cases e : τ i = σ i
  · exact e.symm
  · simp [expand,e] at h

/-- Matrix multiplication over F₂ with one block of columns per symbol. -/
def hash (M : Matrix rows w d) (σ : Word w d) (r : Fin rows) : Fin 2 :=
  ((List.finRange w).map fun i =>
    ((List.finRange d).map fun j => M r i j * expand σ i j).sum).sum

private theorem block (a : Fin d → Fin 2) (z : Fin d) (l : List (Fin d)) (nd : l.Nodup) :
    (l.map fun j => a j * (if z = j then 1 else 0)).sum =
      if z ∈ l then a z else 0 := by
  induction l with
  | nil => simp
  | cons j l ih =>
    obtain ⟨absent,tail⟩ := List.nodup_cons.mp nd
    by_cases e : z = j
    · subst j
      simp only [List.map_cons,List.sum_cons,ih tail,List.mem_cons,absent,true_or,
        ↓reduceIte,Fin.add_zero,Lean.Grind.Semiring.mul_one]
    · simp only [List.map_cons,List.sum_cons,ih tail,List.mem_cons,e,false_or,
        ↓reduceIte,Lean.Grind.Semiring.mul_zero,Fin.zero_add]

theorem selected_columns (M : Matrix rows w d) (σ : Word w d) (r : Fin rows) :
    hash M σ r = ((List.finRange w).map fun i => M r i (σ i)).sum := by
  unfold hash expand
  simp only [block _ _ _ (List.nodup_finRange _),List.mem_finRange,↓reduceIte]

variable (U : UnruhCollapsingGame W X N D) (out : Basis W X N → FsTranscript)
    (M : Matrix rows w d) (code : Fin D → Word w d) (enc : Encoding rows)

open Classical in
/-- Verify the announced commitment and project on a single *expanded*
word. Do not renormalize the surviving amplitudes. -/
noncomputable def branch (H : Oracle X N) (i : Fin D) :=
  U.suffix H fun s =>
    if enc.read (out s).f.C = hash M (code (U.label s)) ∧
        expand (code i) = expand (code (U.label s)) then runQrom U.prepare H s else 0

noncomputable def gap (test : Oracle X N → Basis W X N → Bool) :=
  let b := branch U out M code enc
  let before := avg (allOracles X N) fun H =>
    normSqOn (enum (Basis W X N)) (test H) fun s =>
      ComplexQ.sum (enum (Fin D)) fun i => b H i s
  let after := avg (allOracles X N) fun H =>
    ((enum (Fin D)).map fun i => normSqOn (enum (Basis W X N)) (test H) (b H i)).sum
  before - after

end OneHot

open UnruhCollapsingGame in
/-- If a joint opening is encoded injectively as a one-hot word and its
published commitment is the binary linear hash, Chen's verified gap
prices exactly the measurement in the Fiat–Shamir proof. This does not
identify a PM60 matrix with a binary key. -/
theorem chen_sparse_onehot_hash_collapsing_interface {w d rows : Nat}
    (U : UnruhCollapsingGame W X N D) (out : Basis W X N → FsTranscript)
    (M : OneHot.Matrix rows w d) (code : Fin D → OneHot.Word w d)
    (enc : OneHot.Encoding rows) (inj : ∀ i j, code i = code j → i = j)
    (keep : U.KeepsCommitment out)
    (verified : ∀ H s, runQrom U.prepare H s ≠ 0 →
      (out s).f.C = enc.write (OneHot.hash M (code (U.label s))))
    (test : Oracle X N → Basis W X N → Bool) :
    (∀ H s, U.suffix H (onCommitment out (out s).f.C (runQrom U.prepare H)) s =
      runQrom U.A H s) ∧
    U.collapsingAdv test = (OneHot.gap U out M code enc test).abs ∧
    winProb U.A test ≤ (OneHot.gap U out M code enc test).abs +
      winProb U.measured (fun H s => test H (forget s)) := by
  classical
  have eq : OneHot.branch U out M code enc = U.branch := by
    funext H i
    unfold OneHot.branch UnruhCollapsingGame.branch
    apply congrArg (U.suffix H)
    funext s
    by_cases zero : runQrom U.prepare H s = 0
    · simp [project,zero]
    have same : OneHot.expand (code i) = OneHot.expand (code (U.label s)) ↔ i = U.label s :=
      ⟨fun e => inj _ _ (OneHot.injective e), fun e => by rw [e]⟩
    simp only [project,verified H s zero,enc.roundtrip,true_and,same]
  have congr : U.collapsingAdv test = (OneHot.gap U out M code enc test).abs := by
    unfold OneHot.gap
    rw [eq]
    rfl
  exact ⟨U.classical_commitment out keep, congr, congr ▸ (U.shift test).1⟩

open UnruhCollapsingGame in
/-- Route 2 with the verified one-hot measurement term on the same circuit. -/
theorem onehot_fiat_shamir_bound {w d rows : Nat}
    (p : FsStatement) (desc : ConeDesc) (parsed : decodeCone p.bytes = some desc)
    (params : p.Parameters) (bad : p.FalseStatement desc) (c : FsCodec X) (fit : p.Fits N)
    (U : UnruhCollapsingGame W X N D) (out : Basis W X N → FsTranscript)
    (read : Fin D → Opening) (keep : U.KeepsCommitment out) (valid : U.ValidSender p out read)
    (M : OneHot.Matrix rows w d) (code : Fin D → OneHot.Word w d)
    (enc : OneHot.Encoding rows) (inj : ∀ i j, code i = code j → i = j)
    (agrees : ∀ s i, p.Opens (out s).f.C (read i) →
      (out s).f.C = enc.write (OneHot.hash M (code i))) :
    let real := U.real p c out fit
    let measured := U.hybrid p c out fit
    let binding := measured.msisBinding (p.reference read) (recordOpening read)
    real.chance ≤ (OneHot.gap U out M code enc real.win).abs +
      (binding + ((U.A.steps.length : Rat)+1)^2 * (2*p.fullRate)) := by
  have price := (chen_sparse_onehot_hash_collapsing_interface U out M code enc inj keep
    (fun H s nz => agrees s _ (valid.1 H s nz)) (U.real p c out fit).win).2.1
  have h := (spliff_bona_fide_adaptive_qrom_soundness p desc parsed params bad c fit
    U out read keep valid).2
  rw [price] at h
  exact h

/-! ## `SPLF60` (`P60 = 2^60 - 399`, `Slot8` / `E4`) Unrestricted Adaptive QROM Soundness

Upgrades the adaptive QROM reduction from legacy `Fp3` (`p = 2^61 - 1`, where
`2(Q+1)^2 * 3/p^3 < 2^-128` breaks above `Q = 2^26.2`) to `SPLF60` over
`P60 = 2^60 - 399` and its degree-8 extension `Slot8 = F_{P60^8}` (and degree-4
subfield `E4 = F_{P60^4}`), AND discharges the `¬ ∃ o, Opens C o` branch of
`unrestricted` via two-layer outer/Gram terminal extraction (`PublicFacts.short`,
`.binds`, `.projBinds`) so the bound holds for **all** `Q`-query quantum adversaries
with NO `ValidSender` and NO `KeepsCommitment` restriction.
-/

namespace Splf60

open Spliff.SingleRingZeroBridge
open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction PositiveConeGram.Composition
open PositiveConeGram.SecurityReduction PositiveConeGram.GameExtractor PositiveConeGram.TopLevel
open Spliff.System Spliff.Circuits
attribute [local instance] Lean.Grind.Ring.intCast Lean.Grind.Semiring.natCast

private theorem allRangeBool_congr (n : Nat) {f h : Nat → Bool}
    (eq : ∀ i, i < n → f i = h i) : allRangeBool n f = allRangeBool n h := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [allRangeBool, ih (fun i hi => eq i (by omega)), eq n (Nat.lt_succ_self _)]

/-! ### `P60` Extension Field Enumerators (`E4` and `Slot8`) -/

def e2Coins : List Slot.E2 :=
  (List.finRange P60).flatMap fun a => (List.finRange P60).map fun b => ⟨a, b⟩

def e4Coins : List Slot.E4 :=
  e2Coins.flatMap fun a => e2Coins.map fun b => ⟨a, b⟩

def slot8Coins : List Slot.E :=
  e4Coins.flatMap fun a => e4Coins.map fun b => ⟨a, b⟩

private theorem e2Coins_spec : e2Coins.Nodup ∧ e2Coins.length = P60 ^ 2 := by
  constructor
  · exact pair_nd (List.nodup_finRange P60) (List.nodup_finRange P60) Slot.Double.mk
      (fun _ _ _ _ eq => ⟨congrArg Slot.Double.a eq, congrArg Slot.Double.b eq⟩)
  · simp [e2Coins, List.length_flatMap, nat_sum_const, Nat.pow_succ]

theorem e4Coins_spec : e4Coins.Nodup ∧ e4Coins.length = P60 ^ 4 := by
  constructor
  · exact pair_nd e2Coins_spec.1 e2Coins_spec.1 Slot.Double.mk
      (fun _ _ _ _ eq => ⟨congrArg Slot.Double.a eq, congrArg Slot.Double.b eq⟩)
  · simp only [e4Coins, List.length_flatMap, List.length_map, nat_sum_const, e2Coins_spec.2,
      ← Nat.pow_add]

theorem slot8Coins_spec : slot8Coins.Nodup ∧ slot8Coins.length = P60 ^ 8 := by
  constructor
  · exact pair_nd e4Coins_spec.1 e4Coins_spec.1 Slot.Double.mk
      (fun _ _ _ _ eq => ⟨congrArg Slot.Double.a eq, congrArg Slot.Double.b eq⟩)
  · simp only [slot8Coins, List.length_flatMap, List.length_map, nat_sum_const, e4Coins_spec.2,
      ← Nat.pow_add]

attribute [irreducible] e2Coins e4Coins slot8Coins

/-- Concrete `P60 = 2^60 - 399` extension field interface instantiated for both
    degree-8 `Slot8 = Slot.E` (`|Slot8| = P60^8 ≈ 2^480`) and degree-4 `E4 = Slot.E4`
    (`|E4| = P60^4 ≈ 2^240`). -/
structure Splf60Field (F : Type) [Lean.Grind.CommRing F] [DecidableEq F] [Domain F] where
  deg : Nat
  coins : List F
  coins_nd : coins.Nodup
  coins_pos : 0 < coins.length
  embed : Int → F
  embed_zero : embed 0 = 0
  embed_add : ∀ x y, embed (x + y) = embed x + embed y
  embed_mul : ∀ x y, embed (x * y) = embed x * embed y
  residue : ∀ x : Int, embed x = 0 → x % (P60 : Int) = 0
  component : F → Vec
  pack : Vec → F
  component_pack : ∀ x : F, pack (component x) = x
  pack_add : ∀ u v : Vec, pack (fun k => u k + v k) = pack u + pack v
  pack_scale : ∀ (u : Vec) (y : Int), pack (fun k => u k * y) = pack u * embed y
  pack_congr : ∀ u v : Vec, (∀ k, k < deg → u k = v k) → pack u = pack v

def e4Field : Splf60Field Slot.E4 where
  deg := 4
  coins := e4Coins
  coins_nd := e4Coins_spec.1
  coins_pos := by rw [e4Coins_spec.2]; exact Nat.pow_pos (by decide)
  embed := Slot.embedE4
  embed_zero := Lean.Grind.Ring.intCast_zero
  embed_add := Lean.Grind.Ring.intCast_add
  embed_mul := Lean.Grind.Ring.intCast_mul
  residue := Slot.residueE4
  component := Slot.componentE4
  pack := Slot.packVecE4
  component_pack := Slot.component_packE4
  pack_add := Slot.packVecE4_add
  pack_scale := Slot.packVecE4_scale
  pack_congr := Slot.packVecE4_congr

def slot8Field : Splf60Field Slot.E where
  deg := 8
  coins := slot8Coins
  coins_nd := slot8Coins_spec.1
  coins_pos := by rw [slot8Coins_spec.2]; exact Nat.pow_pos (by decide)
  embed := Slot.embed
  embed_zero := Lean.Grind.Ring.intCast_zero
  embed_add := Lean.Grind.Ring.intCast_add
  embed_mul := Lean.Grind.Ring.intCast_mul
  residue := Slot.residue
  component := Slot.componentSlot8
  pack := Slot.packVecSlot8
  component_pack := Slot.component_packSlot8
  pack_add := Slot.packVecSlot8_add
  pack_scale := Slot.packVecSlot8_scale
  pack_congr := Slot.packVecSlot8_congr

/-! ### Generic `P60` Leaf & Sumcheck Helpers Over `Splf60Field F` -/

section FieldOps

variable {F : Type} [Lean.Grind.CommRing F] [DecidableEq F] [Domain F] (sf : Splf60Field F)

theorem mod_p60_lift (x : Int) (small : 2 * x.natAbs < P60) (h : sf.embed x = 0) : x = 0 :=
  mod_p_zero_lifts_to_Z_of_abs_lt_half P60 x small (sf.residue x h)

def weightF : List F → Nat → F
  | [], _ => 1
  | r :: rs, i => weightF rs (i / 2) * (if i % 2 = 0 then 1 - r else r)

omit [DecidableEq F] [Domain F] in
theorem expand_mleF (f : Nat → F) (rs : List F) :
    mle f rs = total (2 ^ rs.length) (fun i => weightF rs i * f i) := by
  induction rs generalizing f with
  | nil => simp only [mle, List.length_nil, Nat.pow_zero, total, weightF]; grind only
  | cons r rs ih =>
      rw [mle, ih, List.length_cons, Nat.pow_succ, Nat.mul_comm _ 2]
      generalize 2 ^ rs.length = n
      induction n with
      | zero => rfl
      | succ n hn =>
          simp only [Nat.mul_succ, total]
          rw [← hn, weightF, weightF]
          simp only [show 2 * n / 2 = n by omega, show (2 * n + 1) / 2 = n by omega,
            show 2 * n % 2 = 0 by omega, show (2 * n + 1) % 2 = 1 by omega,
            Nat.one_ne_zero, ↓reduceIte, restrictBit]
          grind only

def weightsF (rs : List F) (k : Nat) : Vec := fun i => sf.component (weightF rs i) k

theorem total_linearF (rs : List F) (f : Vec) (n : Nat) :
    total n (fun i => weightF rs i * sf.embed (f i)) = sf.pack (fun k => ip n (weightsF sf rs k) f) := by
  induction n with
  | zero =>
      have hz : sf.pack (fun _ => 0) = 0 := by
        have h := sf.pack_scale (fun _ => 0) 0
        have h0 : (fun _ : Nat => (0 : Int) * 0) = (fun _ => 0) := by funext _; rfl
        rw [h0, sf.embed_zero, Lean.Grind.Semiring.mul_zero] at h
        exact h
      exact hz.symm
  | succ n ih =>
      rw [total, ih]
      change sf.pack (fun k => ip n (weightsF sf rs k) f) + weightF rs n * sf.embed (f n) =
        sf.pack (fun k => ip n (weightsF sf rs k) f + sf.component (weightF rs n) k * f n)
      rw [sf.pack_add (fun k => ip n (weightsF sf rs k) f) (fun k => sf.component (weightF rs n) k * f n),
          sf.pack_scale, sf.component_pack]

theorem inner_intF (f g : Vec) (n : Nat) :
    total n (fun i => sf.embed (f i) * sf.embed (g i)) = sf.embed (ip n f g) := by
  unfold ip
  induction n with
  | zero => exact sf.embed_zero.symm
  | succ n ih => rw [total, ih, sumR, sf.embed_add, sf.embed_mul]

structure ComparisonF (F : Type) [Lean.Grind.CommRing F] where
  d : Nat
  sent : F → F
  truth : F → F
  small : d ≤ 3
  ds : Degree d sent
  dt : Degree d truth

def ComparisonF.input (u : ComparisonF F) := (u.sent 0 + u.sent 1) - (u.truth 0 + u.truth 1)
def ComparisonF.out (u : ComparisonF F) (x : F) := u.sent x - u.truth x

def ComparisonF.quad (m : Nat) (q : Quad F) (f g : Nat → F) : ComparisonF F :=
  ⟨2, q.eval, roundTrue m f g, by decide, q.degree, degree_round m f g⟩

omit [DecidableEq F] [Domain F] in
theorem ComparisonF.quad_link (m : Nat) (q : Quad F) (f g : Nat → F) (x : F) :
    (ComparisonF.quad m q f g).input = (q.eval 0 + q.eval 1) - inner (m + 1) f g ∧
    (ComparisonF.quad m q f g).out x = q.eval x - inner m (restrictBit x f) (restrictBit x g) := by
  unfold ComparisonF.quad ComparisonF.input
  simp only [round_sum]
  exact ⟨trivial, rfl⟩

theorem ComparisonF.roots (u : ComparisonF F) (h : u.input ≠ 0) :
    (sf.coins.filter fun x => decide (u.out x = 0)).length ≤ u.d := by
  apply roots_le (degree_sub u.ds u.dt) _ (sf.coins_nd.filter _)
  · exact fun x hx => of_decide_eq_true (List.mem_filter.mp hx).2
  · apply Classical.byContradiction
    intro none
    have eq (x : F) : u.sent x - u.truth x = 0 :=
      Classical.byContradiction fun ne => none ⟨x, ne⟩
    apply h
    have h0 := eq 0
    have h1 := eq 1
    unfold ComparisonF.input
    grind only

abbrev FMF (F : Type) := Nat → Nat → F
abbrev MixF (F : Type) := List F × List F

def mixersF (t : Nat) : List (MixF F) :=
  (tuples sf.coins t).flatMap fun x => (tuples sf.coins t).map (Prod.mk x)

def contractF (t : Nat) (E : FMF F) (b : MixF F) : F :=
  quadFormField t E (fun j => b.1.getD j 0) (fun k => b.2.getD k 0)

def nonzeroF (t : Nat) (E : FMF F) : Prop :=
  ∃ j, j < t ∧ ∃ k, k < t ∧ E j k ≠ 0

theorem mixer_countF (t : Nat) (E : FMF F) (ne : nonzeroF t E) :
    ((mixersF sf t).filter fun b => decide (contractF t E b = 0)).length * sf.coins.length ≤
      2 * (mixersF sf t).length := by
  have h := (domain_bilinear_zero_count_le sf.coins sf.coins_nd sf.coins_pos t E ne).2
  have ht : 0 < sf.coins.length ^ (2 * t) := Nat.pow_pos sf.coins_pos
  simp only [Frac.ofDiv, sf.coins_pos, ht, ↓reduceDIte, Frac.le_def] at h
  have size : (mixersF sf t).length = sf.coins.length ^ (2 * t) := by
    simp only [mixersF, List.length_flatMap, List.length_map, nat_sum_const,
      tuples_size, Nat.two_mul, Nat.pow_add]
  rw [size]
  simp only [mixersF, List.filter_flatMap, List.filter_map, List.length_flatMap, List.length_map,
    Function.comp_def, contractF] at *
  exact h

def scRate60 : Frac := ⟨3, sf.coins.length, sf.coins_pos⟩

end FieldOps

/-! ### Core Combinatorial Extraction Lemmas (Binary Involution & Alphabet Uniqueness) -/

def flipBit (jStar : Nat) (d : Vec) : Vec :=
  fun j => if j = jStar then 1 - d j else d j

private theorem vec_bin_bits {n : Nat} {v : Vec} (hv : v ∈ vectors [0, 1] n)
    {j : Nat} (hj : j < n) : v j = 0 ∨ v j = 1 := by
  induction n generalizing v with
  | zero => omega
  | succ n ih =>
      rw [vectors] at hv
      obtain ⟨x, hx, hmem⟩ := List.mem_flatMap.mp hv
      obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hmem
      unfold updateAt
      split
      · simp only [List.mem_cons, List.not_mem_nil, or_false] at hx; exact hx
      · exact ih hw (by omega)

private theorem binary_exclusive_vec_count_le (n jStar : Nat) (hj : jStar < n) (P : Vec → Bool)
    (excl : ∀ d ∈ vectors [0, 1] n, P d = true → P (flipBit jStar d) = false) :
    ((vectors [0, 1] n).filter P).length * 2 ≤ (vectors [0, 1] n).length := by
  induction n generalizing P with
  | zero => omega
  | succ n ih =>
      have hlen : (vectors [0, 1] (n + 1)).length = (vectors [0, 1] n).length * 2 := by
        simp only [vectors, List.length_flatMap, List.length_map, List.map_cons, List.map_nil,
          List.sum_cons, List.sum_nil, Nat.add_zero, Nat.mul_two]
      rw [hlen]
      have hsplit : ((vectors [0, 1] (n + 1)).filter P).length =
          ((vectors [0, 1] n).filter (fun v => P (updateAt v n 0))).length +
          ((vectors [0, 1] n).filter (fun v => P (updateAt v n 1))).length := by
        simp only [vectors, List.filter_flatMap, List.length_flatMap, List.filter_map,
          List.length_map, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
        rfl
      rw [hsplit]
      by_cases heq : jStar = n
      · subst jStar
        have hpair : ∀ l : List Vec, (∀ v ∈ l, v ∈ vectors [0, 1] n) →
            (l.filter (fun v => P (updateAt v n 0))).length +
            (l.filter (fun v => P (updateAt v n 1))).length ≤ l.length := by
          intro l hl
          induction l with
          | nil => simp
          | cons v l ihl =>
              have hv := hl v (.head _)
              have hrest := ihl (fun w hw => hl w (.tail _ hw))
              have hmem0 : updateAt v n 0 ∈ vectors [0, 1] (n + 1) :=
                List.mem_flatMap.mpr ⟨0, by simp, List.mem_map.mpr ⟨v, hv, rfl⟩⟩
              have hflip : flipBit n (updateAt v n 0) = updateAt v n 1 := by
                funext j; by_cases e : j = n <;> simp [flipBit, updateAt, e]
              cases hp0 : P (updateAt v n 0)
              · cases hp1 : P (updateAt v n 1) <;> simp [hp0, hp1] <;> omega
              · have hp1 : P (updateAt v n 1) = false := hflip ▸ excl _ hmem0 hp0
                simp [hp0, hp1]; omega
        have hle := hpair (vectors [0, 1] n) (fun _ h => h)
        omega
      · have hlt : jStar < n := by omega
        have hex0 : ∀ v ∈ vectors [0, 1] n, P (updateAt v n 0) = true →
            P (updateAt (flipBit jStar v) n 0) = false := by
          intro v hv hp
          have hmem : updateAt v n 0 ∈ vectors [0, 1] (n + 1) :=
            List.mem_flatMap.mpr ⟨0, by simp, List.mem_map.mpr ⟨v, hv, rfl⟩⟩
          have hcomm : flipBit jStar (updateAt v n 0) = updateAt (flipBit jStar v) n 0 := by
            funext j; by_cases e1 : j = n <;> by_cases e2 : j = jStar <;>
              simp [flipBit, updateAt, e1, e2] at * <;> omega
          exact hcomm ▸ excl _ hmem hp
        have hex1 : ∀ v ∈ vectors [0, 1] n, P (updateAt v n 1) = true →
            P (updateAt (flipBit jStar v) n 1) = false := by
          intro v hv hp
          have hmem : updateAt v n 1 ∈ vectors [0, 1] (n + 1) :=
            List.mem_flatMap.mpr ⟨1, by simp, List.mem_map.mpr ⟨v, hv, rfl⟩⟩
          have hcomm : flipBit jStar (updateAt v n 1) = updateAt (flipBit jStar v) n 1 := by
            funext j; by_cases e1 : j = n <;> by_cases e2 : j = jStar <;>
              simp [flipBit, updateAt, e1, e2] at * <;> omega
          exact hcomm ▸ excl _ hmem hp
        have h0 := ih hlt (fun v => P (updateAt v n 0)) hex0
        have h1 := ih hlt (fun v => P (updateAt v n 1)) hex1
        omega

theorem binary_exclusive_mat_count_le (τ kOut jStar : Nat) (hj : jStar < τ) (P : Vec → Bool)
    (excl : ∀ d ∈ vectors [0, 1] τ, P d = true → P (flipBit jStar d) = false) :
    ((matrices [0, 1] τ kOut).filter (fun D => allRangeBool kOut (fun u => P (D u)))).length *
      2 ^ kOut ≤ (matrices [0, 1] τ kOut).length := by
  have hvec := binary_exclusive_vec_count_le τ jStar hj P excl
  induction kOut with
  | zero => simp [matrices, allRangeBool]
  | succ k ih =>
      have hlen : (matrices [0, 1] τ (k + 1)).length =
          (vectors [0, 1] τ).length * (matrices [0, 1] τ k).length := by
        simp [matrices, List.length_flatMap, nat_sum_const]
      have hfilt : ((matrices [0, 1] τ (k + 1)).filter (fun D => allRangeBool (k + 1) (fun u => P (D u)))).length =
          ((vectors [0, 1] τ).filter P).length *
          ((matrices [0, 1] τ k).filter (fun D => allRangeBool k (fun u => P (D u)))).length := by
        simp only [matrices, List.filter_flatMap, List.length_flatMap, List.filter_map, List.length_map]
        have hrow (v : Vec) : ((matrices [0, 1] τ k).filter
            (fun M => allRangeBool (k + 1) (fun u => P (updateCol M k v u)))).length =
            if P v then ((matrices [0, 1] τ k).filter (fun M => allRangeBool k (fun u => P (M u)))).length else 0 := by
          have heq : (fun M => allRangeBool (k + 1) (fun u => P (updateCol M k v u))) =
              (fun M => allRangeBool k (fun u => P (M u)) && P v) := by
            funext M
            simp only [allRangeBool, updateCol, ↓reduceIte]
            congr 1
            apply allRangeBool_congr k; intro u hu
            simp [Nat.ne_of_lt hu]
          rw [heq]
          cases hp : P v
          · exact no_hits _ _ (fun _ => by simp)
          · simp
        simp only [Function.comp_def, hrow]
        have hsum (l : List Vec) (c : Nat) :
            (l.map (fun v => if P v then c else 0)).sum = (l.filter P).length * c := by
          induction l with
          | nil => simp
          | cons v l ihl => cases hp : P v <;> simp [hp, ihl, Nat.succ_mul] <;> omega
        exact hsum _ _
      rw [hlen, hfilt, Nat.pow_succ]
      calc (((vectors [0, 1] τ).filter P).length *
            ((matrices [0, 1] τ k).filter (fun D => allRangeBool k (fun u => P (D u)))).length) * (2 ^ k * 2)
          = (((vectors [0, 1] τ).filter P).length * 2) *
            (((matrices [0, 1] τ k).filter (fun D => allRangeBool k (fun u => P (D u)))).length * 2 ^ k) := by ac_rfl
        _ ≤ (vectors [0, 1] τ).length * (matrices [0, 1] τ k).length :=
            Nat.mul_le_mul hvec ih

private theorem alphabet_unique_vec_count_le (S : List Int) (nd : S.Nodup) (K aStar : Nat)
    (ha : aStar < K) (Q : Vec → Bool)
    (uniq : ∀ v ∈ vectors S K, ∀ x ∈ S, ∀ y ∈ S, x ≠ y →
      Q (updateAt v aStar x) = true → Q (updateAt v aStar y) = false) :
    ((vectors S K).filter Q).length * S.length ≤ (vectors S K).length := by
  induction K generalizing Q with
  | zero => omega
  | succ K ih =>
      have hlen : (vectors S (K + 1)).length = S.length * (vectors S K).length := by
        simp [vectors, List.length_flatMap, nat_sum_const]
      rw [hlen]
      have hfilt : ((vectors S (K + 1)).filter Q).length =
          (S.map fun x => ((vectors S K).filter (fun v => Q (updateAt v K x))).length).sum := by
        simp only [vectors, List.filter_flatMap, List.length_flatMap, List.filter_map, List.length_map,
          Function.comp_def]
      rw [hfilt]
      by_cases heq : aStar = K
      · subst aStar
        have hswap : ∀ (xs : List Int) (vs : List Vec) (f : Int → Vec → Nat),
            (xs.map fun x => (vs.map fun v => f x v).sum).sum =
            (vs.map fun v => (xs.map fun x => f x v).sum).sum := by
          intro xs vs f
          induction xs with
          | nil =>
              simp only [List.map_nil, List.sum_nil]
              induction vs with
              | nil => rfl
              | cons _ _ ihv =>
                  simp only [List.map_cons, List.sum_cons, Nat.zero_add]
                  exact ihv
          | cons x xs ihx =>
              simp only [List.map_cons, List.sum_cons, ihx]
              have hadd : ∀ (l : List Vec) (g h : Vec → Nat),
                  (l.map fun v => g v + h v).sum = (l.map g).sum + (l.map h).sum := by
                intro l g h; induction l with
                | nil => simp
                | cons _ _ ihl => simp [ihl]; omega
              rw [← hadd]
        have hleOne : ∀ (v : Vec), v ∈ vectors S K →
            (S.filter (fun x => Q (updateAt v K x))).length ≤ 1 := by
          intro v hv
          have hmem (x : Int) (hx : x ∈ S) : updateAt v K x ∈ vectors S (K + 1) :=
            List.mem_flatMap.mpr ⟨x, hx, List.mem_map.mpr ⟨v, hv, rfl⟩⟩
          have haux : ∀ (l : List Int), l.Nodup → (∀ x ∈ l, x ∈ S) →
              (l.filter (fun x => Q (updateAt v K x))).length ≤ 1 := by
            intro l hnd hl
            induction l with
            | nil => simp
            | cons x l ihl =>
                obtain ⟨hxNot, hndL⟩ := List.nodup_cons.mp hnd
                cases hq : Q (updateAt v K x)
                · simp [hq]; exact ihl hndL (fun y hy => hl y (.tail _ hy))
                · simp only [List.filter_cons, hq, ↓reduceIte, List.length_cons]
                  have hrest0' : ∀ (m : List Int), (∀ y ∈ m, y ∈ S ∧ x ≠ y) →
                      (m.filter (fun y => Q (updateAt v K y))).length = 0 := by
                    intro m hm; induction m with
                    | nil => rfl
                    | cons y m ihm =>
                        obtain ⟨hyS, hne⟩ := hm y (.head _)
                        have hupd : updateAt (updateAt v K x) K x = updateAt v K x := by
                          funext j; by_cases e : j = K <;> simp [updateAt, e]
                        have hupdY : updateAt (updateAt v K x) K y = updateAt v K y := by
                          funext j; by_cases e : j = K <;> simp [updateAt, e]
                        have hfalse := uniq (updateAt v K x) (hmem x (hl x (.head _)))
                          x (hl x (.head _)) y hyS hne (hupd.symm ▸ hq)
                        rw [hupdY] at hfalse
                        simp only [List.filter_cons, hfalse, Bool.false_eq_true, ↓reduceIte]
                        exact ihm (fun z hz => hm z (.tail _ hz))
                  rw [hrest0' l (fun y hy => ⟨hl y (.tail _ hy), fun e => hxNot (e ▸ hy)⟩)]
                  exact Nat.le_refl 1
          exact haux S nd (fun _ h => h)
        have htotal : (S.map fun x => ((vectors S K).filter (fun v => Q (updateAt v K x))).length).sum ≤
            (vectors S K).length := by
          simp only [count_map]
          rw [hswap]
          have hsumLe : ∀ (vs : List Vec), (∀ v ∈ vs, v ∈ vectors S K) →
              (vs.map fun v => (S.map fun x => if Q (updateAt v K x) then 1 else 0).sum).sum ≤ vs.length := by
            intro vs hvs
            induction vs with
            | nil => simp
            | cons v vs ihv =>
                simp only [List.map_cons, List.sum_cons, List.length_cons]
                have h1 : (S.map fun x => if Q (updateAt v K x) then 1 else 0).sum ≤ 1 := by
                  rw [← count_map]; exact hleOne v (hvs v (.head _))
                have h2 := ihv (fun w hw => hvs w (.tail _ hw))
                omega
          exact hsumLe (vectors S K) (fun _ h => h)
        calc (S.map fun x => ((vectors S K).filter (fun v => Q (updateAt v K x))).length).sum * S.length
            ≤ (vectors S K).length * S.length := Nat.mul_le_mul_right _ htotal
          _ = S.length * (vectors S K).length := Nat.mul_comm _ _
      · have hlt : aStar < K := by omega
        have hsumLe : ∀ (l : List Int), (∀ x ∈ l, x ∈ S) →
            (l.map fun x => ((vectors S K).filter (fun v => Q (updateAt v K x))).length).sum * S.length ≤
            l.length * (vectors S K).length := by
          intro l hl
          induction l with
          | nil => simp
          | cons x l ihl =>
              have hx := hl x (.head _)
              have huniqX : ∀ v ∈ vectors S K, ∀ a ∈ S, ∀ b ∈ S, a ≠ b →
                  Q (updateAt (updateAt v aStar a) K x) = true →
                  Q (updateAt (updateAt v aStar b) K x) = false := by
                intro v hv a haS b hbS hne hqa
                have hmem : updateAt v K x ∈ vectors S (K + 1) :=
                  List.mem_flatMap.mpr ⟨x, hx, List.mem_map.mpr ⟨v, hv, rfl⟩⟩
                have hcomm (c : Int) : updateAt (updateAt v K x) aStar c = updateAt (updateAt v aStar c) K x := by
                  funext j; by_cases e1 : j = K <;> by_cases e2 : j = aStar <;>
                    simp [updateAt, e1, e2] at * <;> omega
                rw [← hcomm b]
                exact uniq (updateAt v K x) hmem a haS b hbS hne (hcomm a ▸ hqa)
              have h1 := ih hlt (fun v => Q (updateAt v K x)) huniqX
              have h2 := ihl (fun y hy => hl y (.tail _ hy))
              simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.add_mul, Nat.succ_mul]
              omega
        exact hsumLe S (fun _ h => h)

theorem alphabet_unique_mat_count_le (S : List Int) (nd : S.Nodup) (K τ aStar : Nat)
    (ha : aStar < K) (Q : Vec → Bool)
    (uniq : ∀ v ∈ vectors S K, ∀ x ∈ S, ∀ y ∈ S, x ≠ y →
      Q (updateAt v aStar x) = true → Q (updateAt v aStar y) = false) :
    ((matrices S K τ).filter (fun A => allRangeBool τ (fun j => Q (A j)))).length * S.length ^ τ ≤
      (matrices S K τ).length := by
  have hvec := alphabet_unique_vec_count_le S nd K aStar ha Q uniq
  induction τ with
  | zero => simp [matrices, allRangeBool]
  | succ t ih =>
      have hlen : (matrices S K (t + 1)).length = (vectors S K).length * (matrices S K t).length := by
        simp [matrices, List.length_flatMap, nat_sum_const]
      have hfilt : ((matrices S K (t + 1)).filter (fun A => allRangeBool (t + 1) (fun j => Q (A j)))).length =
          ((vectors S K).filter Q).length *
          ((matrices S K t).filter (fun A => allRangeBool t (fun j => Q (A j)))).length := by
        simp only [matrices, List.filter_flatMap, List.length_flatMap, List.filter_map, List.length_map]
        have hrow (v : Vec) : ((matrices S K t).filter
            (fun M => allRangeBool (t + 1) (fun j => Q (updateCol M t v j)))).length =
            if Q v then ((matrices S K t).filter (fun M => allRangeBool t (fun j => Q (M j)))).length else 0 := by
          have heq : (fun M => allRangeBool (t + 1) (fun j => Q (updateCol M t v j))) =
              (fun M => allRangeBool t (fun j => Q (M j)) && Q v) := by
            funext M
            simp only [allRangeBool, updateCol, ↓reduceIte]
            congr 1
            apply allRangeBool_congr t; intro j hj
            simp [Nat.ne_of_lt hj]
          rw [heq]
          cases hq : Q v
          · exact no_hits _ _ (fun _ => by simp)
          · simp
        simp only [Function.comp_def, hrow]
        have hsum (l : List Vec) (c : Nat) :
            (l.map (fun v => if Q v then c else 0)).sum = (l.filter Q).length * c := by
          induction l with
          | nil => simp
          | cons v l ihl => cases hq : Q v <;> simp [hq, ihl, Nat.succ_mul] <;> omega
        exact hsum _ _
      rw [hlen, hfilt, Nat.pow_succ]
      calc (((vectors S K).filter Q).length *
            ((matrices S K t).filter (fun A => allRangeBool t (fun j => Q (A j)))).length) * (S.length ^ t * S.length)
          = (((vectors S K).filter Q).length * S.length) *
            (((matrices S K t).filter (fun A => allRangeBool t (fun j => Q (A j)))).length * S.length ^ t) := by ac_rfl
        _ ≤ (vectors S K).length * (matrices S K t).length := Nat.mul_le_mul hvec ih

/-! ### `SPLF60` Transcript, Verifier, Outer Extraction, and Unrestricted QROM Theorem -/

section Protocol

variable {F : Type} [Lean.Grind.CommRing F] [DecidableEq F] [Domain F] (sf : Splf60Field F)

abbrev HistoryF (F : Type) := List (Quad F × F)

inductive InputF (F : Type) where
  | projection (C : Mat)
  | gram (C J Y G : Mat)
  | mixer (f : FsFold)
  | check (f : FsFold) (b : MixF F) (previous : HistoryF F) (q : Quad F)
  | outer (f : FsFold) (b : MixF F) (rounds : HistoryF F) (post : Mat)

def historyF (prev : HistoryF F) (P : Strategy F) : List F → HistoryF F
  | [] => prev
  | x :: xs => historyF ((P [], x) :: prev) (afterRound P x) xs

def pointsF (prev : HistoryF F) : List F := (prev.map Prod.snd).reverse

omit [Lean.Grind.CommRing F] [DecidableEq F] [Domain F] in
@[simp] theorem historyF_points (prev : HistoryF F) (P : Strategy F) (rs : List F) :
    pointsF (historyF prev P rs) = pointsF prev ++ rs := by
  induction rs generalizing prev P with
  | nil => simp [historyF]
  | cons x xs ih => rw [historyF, ih]; simp [pointsF]

structure TranscriptF (F : Type) where
  f : FsFold
  b : MixF F
  qs : Array (Quad F)
  rs : List F
  post : Mat
  D : Mat
  Z : Mat

def TranscriptF.strategy (t : TranscriptF F) : Strategy F :=
  fun prev => t.qs[prev.length]?.getD ⟨0, 0, 0⟩

def TranscriptF.gramInput (t : TranscriptF F) : InputF F := InputF.gram t.f.C t.f.J t.f.Y t.f.G

def TranscriptF.outerInput (t : TranscriptF F) : InputF F :=
  InputF.outer t.f t.b (historyF [] t.strategy t.rs) t.post

def yRhs (p : FsStatement) (f : FsFold) (r : Nat) : Vec :=
  fun j => sumR p.gp.K fun i => f.Y i r * f.A j i

def transF (p : FsStatement) (d : ConeDesc) (rs : List F) (k : Nat) : Vec :=
  PositiveConeGram.Composition.transposeApply (2 ^ p.m) (paddedConeLinearOp d p.shared)
    (weightsF sf rs k)

def claimF (p : FsStatement) (f : FsFold) (lam mu : Nat → F) : F :=
  quadFormField p.gp.tau
    (fun j k => sf.embed (sumR p.gp.K (fun x => sumR p.gp.K (fun y =>
      f.A j x * (f.G x y * f.A k y)))))
    lam mu

def terminalF (p : FsStatement) (d : ConeDesc) (f : FsFold) (rs : List F) (post : Mat)
    (l : Nat → F) : F :=
  total p.gp.tau fun j => l j * sf.pack (fun k => post k j +
    sumR p.gp.K fun i => f.A j i * ip (2 ^ p.m) (weightsF sf rs k) (coneConstVec d p.shared))

/-- Public `SPLF60` (`P60 = 2^60 - 399`, `Slot8` / `E4`) wire-succinct verifier.
    Checks ALL public equations `(V1)–(V8)`, `P60` no-wrap margin, `F`-sumcheck,
    and outer `{0, 1}`-mixed binding against both the commitment key `K` and `Bin_1` matrix `J`. -/
def verifySplf60 (p : FsStatement) (t : TranscriptF F) : Bool :=
  match decodeCone p.bytes with
  | none => false
  | some d =>
      let L := paddedConeLinearOp d p.shared
      let cVec := coneConstVec d p.shared
      let nPub := d.ties + d.outputs.length
      let L_pub := paddedConePubMatrix d p.shared
      let ell_L := p.ell d
      let lam := fun i => t.b.1.getD i 0
      let mu := fun i => t.b.2.getD i 0
      decide (d.n ≤ p.gp.M ∧ d.rows.length = d.n ∧ d.ties ≤ d.n ∧
              2 ^ p.m = p.gp.M ∧ t.rs.length = p.m ∧ t.qs.size = p.m) &&
      (witnessInputOnly d ||
        allRangeBool p.gp.K (fun a => allRangeBool d.ties (fun j =>
          decide (p.input a j = p.shared j)))) &&
      allRangeBool p.gp.K (fun a => decide (sq p.gp.nProj (t.f.Y a) ≤ p.gp.bProj * p.gp.bProj)) &&
      allRangeBool p.gp.K (fun a => allRangeBool p.gp.K (fun b =>
        decide (t.f.G a b = t.f.G b a ∧ (t.f.G a b).natAbs ≤ p.bG))) &&
      allRangeBool p.gp.K (fun a => allRangeBool p.gp.tau (fun j =>
        decide ((t.f.A j a).natAbs ≤ p.gp.bAlpha.toNat))) &&
      allRangeBool (2 ^ p.m) (fun r =>
        decide (sumR p.gp.M (fun i => ((L r i).natAbs : Int)) * (2 * (p.bOuter : Int)) +
          (p.gp.K : Int) * p.gp.bAlpha * ((cVec r).natAbs : Int) ≤ (p.bV : Int))) &&
      decide (2 * ((2 ^ p.m) * p.bV * p.bV +
        p.gp.K * p.gp.K * p.gp.bAlpha.toNat * p.gp.bAlpha.toNat * p.bG) < P60) &&
      verifyQuadSumcheck (claimF sf p t.f lam mu) t.strategy
        (terminalF sf p d t.f t.rs t.post lam) (terminalF sf p d t.f t.rs t.post mu) t.rs &&
      allRangeBool p.kOut (fun u =>
        allRangeBool p.gp.M (fun i => decide ((t.Z u i).natAbs ≤ p.bOuter)) &&
        allRangeBool (nSis p.gp) (fun k =>
          decide (ip p.gp.M ((p.key.joint p.n).A k) (t.Z u) % (p.gp.q : Int) =
            ip p.gp.tau (p.rhs t.f k) (t.D u) % (p.gp.q : Int))) &&
        allRangeBool p.gp.nProj (fun r =>
          decide (ip p.gp.M (t.f.J r) (t.Z u) % (p.gp.q : Int) =
            ip p.gp.tau (yRhs p t.f r) (t.D u) % (p.gp.q : Int))) &&
        decide (ip p.gp.M ell_L (t.Z u) + ip p.gp.tau (p.off d t.f) (t.D u) =
          ip p.gp.tau (p.diag t.f) (t.D u)) &&
        allRangeBool nPub (fun r =>
          decide (ip p.gp.M (L_pub r) (t.Z u) = ip p.gp.tau (p.port d t.f r) (t.D u))) &&
        allRangeBool sf.deg (fun k =>
          decide (ip p.gp.M (transF sf p d t.rs k) (t.Z u) = ip p.gp.tau (t.post k) (t.D u))))

def FitsF (p : FsStatement) (N : Nat) : Prop :=
  p.projections.length ∣ N ∧ p.folds.length ∣ N ∧ (mixersF sf p.gp.tau).length ∣ N ∧
  sf.coins.length ∣ N ∧ p.outerCoins.length ∣ N

structure CodecF (F X : Type) where
  addr : InputF F → X
  read : X → InputF F

section CodecDef
variable {X : Type} {N : Nat} [NeZero N] (c : CodecF F X) (p : FsStatement) (fit : FitsF sf p N)

def AtF (H : Oracle X N) (x : InputF F) (d : Fin N → α) (z : α) : Prop :=
  c.read (c.addr x) = x ∧ z = d (H (c.addr x))

def ChecksF (H : Oracle X N) (f : FsFold) (b : MixF F) (prev : HistoryF F)
    (P : Strategy F) : List F → Prop
  | [] => True
  | x :: xs => AtF c H (.check f b prev (P [])) (draw sf.coins fit.2.2.2.1) x ∧
      ChecksF H f b ((P [], x) :: prev) (afterRound P x) xs

def LinkedF (H : Oracle X N) (t : TranscriptF F) : Prop :=
  AtF c H (.projection t.f.C) (draw p.projections fit.1) t.f.J ∧
  AtF c H t.gramInput (draw p.folds fit.2.1) t.f.A ∧
  AtF c H (.mixer t.f) (draw (mixersF sf p.gp.tau) fit.2.2.1) t.b ∧
  ChecksF sf c p fit H t.f t.b [] t.strategy t.rs ∧
  AtF c H t.outerInput (draw p.outerCoins fit.2.2.2.2) t.D

open Classical in
noncomputable def verifyLinkF (H : Oracle X N) (t : TranscriptF F) : Bool :=
  decide (LinkedF sf c p fit H t) && verifySplf60 sf p t

end CodecDef

structure ConcreteSplf60Game (F W X : Type) [Lean.Grind.CommRing F] [DecidableEq F] [Domain F]
    [Register W] [Register X] (sf : Splf60Field F) (N : Nat) [NeZero N] where
  statement : FsStatement
  fit : FitsF sf statement N
  codec : CodecF F X
  A : RealQromAlg W X N
  output : Basis W X N → TranscriptF F

noncomputable def ConcreteSplf60Game.win {W X : Type} [Register W] [Register X] {N : Nat} [NeZero N]
    (G : ConcreteSplf60Game F W X sf N) (H : Oracle X N) (s : Basis W X N) : Bool :=
  verifyLinkF sf G.codec G.statement G.fit H (G.output s)

noncomputable def ConcreteSplf60Game.chance {W X : Type} [Register W] [Register X] [DecidableEq X]
    {N : Nat} [NeZero N] (G : ConcreteSplf60Game F W X sf N) : Rat :=
  winProb G.A G.win

/-! ### `SPLF60` PublicFacts, Parameters, and Rates -/

inductive RowF (p : FsStatement) (d : ConeDesc) (f : FsFold) (rs : List F) (post : Mat) :
    Vec → Vec → Prop
  | linear : RowF p d f rs post (p.ell d) (fun j => p.diag f j - p.off d f j)
  | publicPort (r : Nat) (hr : r < d.ties + d.outputs.length) :
      RowF p d f rs post (paddedConePubMatrix d p.shared r) (p.port d f r)
  | transpose (k : Nat) (hk : k < sf.deg) : RowF p d f rs post (transF sf p d rs k) (post k)

structure PublicFacts60 (p : FsStatement) (d : ConeDesc) (t : TranscriptF F) : Prop where
  len : t.rs.length = p.m
  yBound : ∀ a, a < p.gp.K → sq p.gp.nProj (t.f.Y a) ≤ p.gp.bProj * p.gp.bProj
  symm : IsSymm p.gp.K t.f.G
  gramBound : ∀ i, i < p.gp.K → ∀ j, j < p.gp.K → (t.f.G i j).natAbs ≤ p.bG
  wireBound : ∀ r, r < 2 ^ p.m →
    sumR p.gp.M (fun i => ((paddedConeLinearOp d p.shared r i).natAbs : Int)) *
      (2 * (p.bOuter : Int)) + (p.gp.K : Int) * p.gp.bAlpha *
        ((coneConstVec d p.shared r).natAbs : Int) ≤ (p.bV : Int)
  margin60 : 2 * ((2 ^ p.m) * p.bV * p.bV +
    p.gp.K * p.gp.K * p.gp.bAlpha.toNat * p.gp.bAlpha.toNat * p.bG) < P60
  alpha : ∀ i, i < p.gp.K → ∀ j, j < p.gp.tau → (t.f.A j i).natAbs ≤ p.gp.bAlpha.toNat
  sc : let l := fun i => t.b.1.getD i 0
       let r := fun i => t.b.2.getD i 0
       verifyQuadSumcheck (claimF sf p t.f l r) t.strategy
         (terminalF sf p d t.f t.rs t.post l) (terminalF sf p d t.f t.rs t.post r) t.rs
  short : ∀ u, u < p.kOut → Small p.gp.M p.bOuter (t.Z u)
  binds : ∀ u, u < p.kOut → ∀ k, k < nSis p.gp →
    ip p.gp.M ((p.key.joint p.n).A k) (t.Z u) % (p.gp.q : Int) =
      ip p.gp.tau (p.rhs t.f k) (t.D u) % (p.gp.q : Int)
  projBinds : ∀ u, u < p.kOut → ∀ r, r < p.gp.nProj →
    ip p.gp.M (t.f.J r) (t.Z u) % (p.gp.q : Int) =
      ip p.gp.tau (yRhs p t.f r) (t.D u) % (p.gp.q : Int)
  rows : ∀ u, u < p.kOut → ∀ w y, RowF sf p d t.f t.rs t.post w y →
    ip p.gp.M w (t.Z u) = ip p.gp.tau y (t.D u)

set_option maxHeartbeats 900000 in
theorem unpack60 (p : FsStatement) (d : ConeDesc) (parsed : decodeCone p.bytes = some d)
    (t : TranscriptF F) (ok : verifySplf60 sf p t) : PublicFacts60 sf p d t := by
  unfold verifySplf60 at ok
  rw [parsed] at ok
  simp only [Bool.and_eq_true, decide_eq_true_eq, allRangeBool_eq_true_iff] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨shape, _⟩, yb⟩, gram⟩, alpha⟩, wb⟩, margin⟩, sc⟩, outer⟩ := ok
  refine ⟨shape.2.2.2.2.1, yb, fun i j hi hj => (gram i hi j hj).1,
    fun i hi j hj => (gram i hi j hj).2, wb, margin, alpha, sc, ?_, ?_, ?_, ?_⟩
  · intro u hu; exact (outer u hu).1.1.1.1.1
  · intro u hu; exact (outer u hu).1.1.1.1.2
  · intro u hu; exact (outer u hu).1.1.1.2
  · intro u hu w y row
    obtain ⟨⟨⟨⟨⟨_, _⟩, _⟩, lin⟩, ports⟩, post⟩ := outer u hu
    cases row with
    | linear =>
        rw [show ip p.gp.tau (fun j => p.diag t.f j - p.off d t.f j) (t.D u) =
            ip p.gp.tau (p.diag t.f) (t.D u) - ip p.gp.tau (p.off d t.f) (t.D u) by
              simp only [ip, Int.sub_mul, sumR_sub_ext], ← lin, Int.add_sub_cancel]
    | publicPort r hr => exact ports r hr
    | transpose k hk => exact post k hk

/-- Unrestricted-opening parameters for `SPLF60` (`P60 = 2^60 - 399`). -/
def respBoundExt (p : FsStatement) : Nat :=
  max p.bOuter (p.gp.tau * (p.gp.K * (p.gp.bAlpha.toNat * (4 * p.bOuter))))

def msisRadius60 (p : FsStatement) : Nat :=
  max (2 * respBoundExt p) (16 * p.gp.bAlpha.toNat * p.bOuter)

def Parameters60 (p : FsStatement) : Prop :=
  p.gp.M = p.n + p.key.width ∧
  p.key.main.rows = nSis p.gp ∧
  p.key.main.q = p.gp.q ∧
  3 ≤ p.gp.q ∧ p.gp.q % 2 = 1 ∧
  0 ≤ p.gp.bProj ∧
  0 < p.gp.bAlpha.toNat ∧ (p.gp.bAlpha : Int) = (p.gp.bAlpha.toNat : Int) ∧
  1 ≤ p.gp.tau ∧
  (∀ d : Nat, 1 ≤ d → d ≤ 2 * p.gp.bAlpha.toNat → Nat.gcd d p.gp.q = 1) ∧
  2 * ((2 * p.gp.bAlpha.toNat : Nat) : Int) * p.gp.bProj + 4 * (p.bOuter : Int) < (p.gp.q : Int) ∧
  msisRadius60 p < p.gp.q

def binRate60 (p : FsStatement) : Frac := ⟨p.gp.K, 2 ^ p.gp.nProj, Nat.pow_pos (by decide)⟩
def tailRate60 (p : FsStatement) : Rat := Anchor.larger (value (scRate60 sf)) (value (Frac.twoNeg p.kOut))
def fullRate60 (p : FsStatement) : Rat :=
  Anchor.larger (value (binRate60 p)) (Anchor.larger (value p.gramRate) (tailRate60 sf p))

/-- Unbounded integer unsatisfiability predicate (`FalseStatement` over all integer openings `o`,
    automatically implied by `¬ ∃ W, p.Satisfies d W`). -/
def FalseStatementUnbounded (p : FsStatement) (d : ConeDesc) : Prop :=
  ∀ o : Opening, (p.anchor d (fun _ => o) (fun _ _ => 0)).FalseOpening

theorem falseUnbounded_of_unsatisfied (p : FsStatement) (d : ConeDesc)
    (pad : d.n ≤ p.gp.M) (rows : d.rows.length = d.n)
    (ties : d.ties ≤ d.n) (height : 2 ^ p.m = p.gp.M)
    (mode : witnessInputOnly d ∨ ∀ i, i < p.gp.K → ∀ j, j < d.ties → p.input i j = p.shared j)
    (unsat : ¬ ∃ W, p.Satisfies d W) : FalseStatementUnbounded p d := by
  intro o _
  let a := p.anchor d (fun _ => o) (fun _ _ => 0)
  by_cases ports : a.BadPorts
  · exact .inr ports
  left
  apply Classical.byContradiction
  intro wires
  apply unsat
  refine ⟨p.packOpening o, fun i hi => ?_⟩
  have bits (r : Nat) (hr : r < p.gp.M) : a.V i r = 0 ∨ a.V i r = 1 :=
    Classical.byContradiction fun ne => wires ⟨i, hi, r, height.symm ▸ hr, ne⟩
  have io (r : Nat) (hr : r < a.nPub) :
      ip a.gp.M (a.L_pub r) (a.z i) = a.pubTarget i r :=
    Int.sub_eq_zero.mp (Classical.byContradiction fun ne => ports ⟨r, hr, i, hi, ne⟩)
  obtain ⟨perCol, shared, exactTies⟩ := evalCone_padded_per_col_of_ports d p.gp.M
    p.shared p.input p.output i (p.packOpening o i) pad rows ties bits io
  refine ⟨?_, exactTies⟩
  split
  · exact perCol ‹_›
  · exact shared ((mode.resolve_left (by assumption)) i hi)

/-! ### Three-Class Commitment Partition (Discharge of `¬ ∃ o, Opens C o`) -/

def ColOpens (p : FsStatement) (b : Nat) (c : Vec) (d : Nat) (u : Vec) : Prop :=
  Small p.gp.M b u ∧
  ∀ k, k < nSis p.gp → ip p.gp.M ((p.key.joint p.n).A k) u % (p.gp.q : Int) = (d * c k) % (p.gp.q : Int)

def AugColOpens (p : FsStatement) (b : Nat) (J : Mat) (c y : Vec) (d : Nat) (u : Vec) : Prop :=
  ColOpens p b c d u ∧
  ∀ r, r < p.gp.nProj → ip p.gp.M (J r) u % (p.gp.q : Int) = (d * y r) % (p.gp.q : Int)

def ColIntegral (p : FsStatement) (c : Vec) : Prop :=
  ∃ u, ColOpens p (4 * p.bOuter) c 1 u

def ColRational (p : FsStatement) (c : Vec) : Prop :=
  ∃ d u, 1 ≤ d ∧ d ≤ 2 * p.gp.bAlpha.toNat ∧ ColOpens p (4 * p.bOuter) c d u

def AllIntegral (p : FsStatement) (C : Mat) : Prop :=
  ∀ a, a < p.gp.K → ColIntegral p (C a)

def HasFractional (p : FsStatement) (C : Mat) : Prop :=
  ¬ AllIntegral p C ∧ ∀ a, a < p.gp.K → ColRational p (C a)

def NoRational (p : FsStatement) (C : Mat) : Prop :=
  ¬ ∀ a, a < p.gp.K → ColRational p (C a)

def ColOpensVec (p : FsStatement) (b : Nat) (t : Vec) : Prop :=
  ∃ w, Small p.gp.M b w ∧
    ∀ k, k < nSis p.gp → ip p.gp.M ((p.key.joint p.n).A k) w % (p.gp.q : Int) = t k % (p.gp.q : Int)

def AugOpensVec (p : FsStatement) (b : Nat) (J : Mat) (t y : Vec) : Prop :=
  ∃ w, Small p.gp.M b w ∧
    (∀ k, k < nSis p.gp → ip p.gp.M ((p.key.joint p.n).A k) w % (p.gp.q : Int) = t k % (p.gp.q : Int)) ∧
    (∀ r, r < p.gp.nProj → ip p.gp.M (J r) w % (p.gp.q : Int) = y r % (p.gp.q : Int))

def foldColImg (p : FsStatement) (C : Mat) (v : Vec) : Vec :=
  fun k => sumR p.gp.K (fun a => C a k * v a)

def foldProjImg (p : FsStatement) (Y : Mat) (v : Vec) : Vec :=
  fun r => sumR p.gp.K (fun a => Y a r * v a)

def PassRat (p : FsStatement) (d : Nat) (u : Vec) (J : Mat) : Bool :=
  let wMod := fun i => ctrMod p.gp.q (modInv (d : Int) p.gp.q * u i)
  decide (sq p.gp.nProj (fun r => ctrMod p.gp.q (ip p.gp.M (J r) wMod)) ≤ p.gp.bProj * p.gp.bProj)

open Classical in
/-- Canonical integral opening selector for Class III commitments (`AllIntegral p C`). -/
noncomputable def intRef (p : FsStatement) (C : Mat) : Opening :=
  (fun a i => if h : ColIntegral p (C a) then h.choose i else 0,
   fun a i => if h : ColIntegral p (C a) then h.choose (p.n + i) else 0)

theorem intRef_spec (p : FsStatement) (_params : Parameters60 p) {C : Mat} (h : AllIntegral p C)
    {a : Nat} (ha : a < p.gp.K) :
    Small p.gp.M (4 * p.bOuter) (p.packOpening (intRef p C) a) ∧
    ∀ k, k < nSis p.gp →
      ip p.gp.M ((p.key.joint p.n).A k) (p.packOpening (intRef p C) a) % (p.gp.q : Int) = C a k % (p.gp.q : Int) := by
  have hc := h a ha
  have hu := hc.choose_spec
  have heq (i : Nat) (hi : i < p.gp.M) : p.packOpening (intRef p C) a i = hc.choose i := by
    unfold FsStatement.packOpening CommitmentKey.joinVec intRef
    by_cases hlt : i < p.n
    · simp [hlt, hc]
    · have hsub : p.n + (i - p.n) = i := by omega
      simp [hlt, hc, hsub]
  refine ⟨fun i hi => by rw [heq i hi]; exact hu.1 i hi, fun k hk => ?_⟩
  have hip : ip p.gp.M ((p.key.joint p.n).A k) (p.packOpening (intRef p C) a) =
      ip p.gp.M ((p.key.joint p.n).A k) hc.choose :=
    sumR_congr_ext _ _ _ fun i hi => congrArg (_ * ·) (heq i hi)
  rw [hip, hu.2 k hk, show ((1 : Nat) : Int) * C a k = C a k from Int.one_mul _]

open Classical in
/-- Canonical fractional column index and rational witness `(a*, d*, u*)` for Class II. -/
noncomputable def fracColIdx (p : FsStatement) (C : Mat) : Nat :=
  if h : ∃ a, a < p.gp.K ∧ ¬ ColIntegral p (C a) then h.choose else 0

open Classical in
noncomputable def fracWitness (p : FsStatement) (C : Mat) : Nat × Vec :=
  let a := fracColIdx p C
  if h : ColRational p (C a) then (h.choose, h.choose_spec.choose) else (1, fun _ => 0)

private theorem fracWitness_spec (p : FsStatement) (params : Parameters60 p) {C : Mat}
    (hf : HasFractional p C) :
    let a := fracColIdx p C
    let w := fracWitness p C
    a < p.gp.K ∧ ¬ ColIntegral p (C a) ∧
    2 ≤ w.1 ∧ w.1 ≤ 2 * p.gp.bAlpha.toNat ∧ Nat.gcd w.1 p.gp.q = 1 ∧
    ColOpens p (4 * p.bOuter) (C a) w.1 w.2 ∧
    ∃ i, i < p.gp.M ∧ ¬ ((w.1 : Int) ∣ w.2 i) := by
  have hex : ∃ a, a < p.gp.K ∧ ¬ ColIntegral p (C a) := by
    apply Classical.byContradiction; intro h
    exact hf.1 fun a ha => Classical.byContradiction fun hni => h ⟨a, ha, hni⟩
  have haSpec := hex.choose_spec
  have haEq : fracColIdx p C = hex.choose := dite_eq_left hex
  have hrat : ColRational p (C (fracColIdx p C)) := hf.2 _ (haEq ▸ haSpec.1)
  have hwEq : fracWitness p C = (hrat.choose, hrat.choose_spec.choose) := by
    unfold fracWitness; simp only [dite_eq_left hrat]
  obtain ⟨hd1, hdMax, hop⟩ := hrat.choose_spec.choose_spec
  have hcop : Nat.gcd hrat.choose p.gp.q = 1 := params.2.2.2.2.2.2.2.2.2.1 hrat.choose hd1 hdMax
  have hnotDiv : ∃ i, i < p.gp.M ∧ ¬ ((hrat.choose : Int) ∣ hrat.choose_spec.choose i) := by
    apply Classical.byContradiction
    intro hall
    apply haEq ▸ haSpec.2
    let u := hrat.choose_spec.choose
    let d := hrat.choose
    let qv : Vec := fun i => u i / (d : Int)
    have hmul (i : Nat) (hi : i < p.gp.M) : (d : Int) * qv i = u i :=
      Int.mul_ediv_cancel' (Classical.byContradiction fun nd => hall ⟨i, hi, nd⟩)
    refine ⟨qv, fun i hi => ?_, fun k hk => ?_⟩
    · have hu := hop.1 i hi
      have hdiv : (qv i).natAbs ≤ (u i).natAbs := by
        have hm := hmul i hi
        have hda : (d : Int).natAbs * (qv i).natAbs = (u i).natAbs := by
          rw [← Int.natAbs_mul, hm]
        have hdge : 1 ≤ (d : Int).natAbs := by omega
        calc (qv i).natAbs = 1 * (qv i).natAbs := (Nat.one_mul _).symm
          _ ≤ (d : Int).natAbs * (qv i).natAbs := Nat.mul_le_mul_right _ hdge
          _ = (u i).natAbs := hda
      exact Nat.le_trans hdiv hu
    · have hscale : (d : Int) * ip p.gp.M ((p.key.joint p.n).A k) qv =
          ip p.gp.M ((p.key.joint p.n).A k) u := by
        unfold ip; rw [← sumR_mul_left_ext]
        apply sumR_congr_ext; intro i hi; rw [Int.mul_left_comm, hmul i hi]
      have hcong : ((d : Int) * ip p.gp.M ((p.key.joint p.n).A k) qv) % (p.gp.q : Int) =
          ((d : Int) * C (fracColIdx p C) k) % (p.gp.q : Int) := by
        rw [hscale]; exact hop.2 k hk
      have hcopI : Nat.gcd (d : Int).natAbs p.gp.q = 1 := by
        simpa only [Int.natAbs_natCast] using hcop
      obtain ⟨m, hm⟩ := modInv_mul_dvd_sub_one (d : Int) p.gp.q hcopI
      have hinv (z : Int) : modInv (d : Int) p.gp.q * ((d : Int) * z) % (p.gp.q : Int) = z % (p.gp.q : Int) := by
        rw [show modInv (d : Int) p.gp.q * ((d : Int) * z) = z + (p.gp.q : Int) * (m * z) by
          rw [Int.mul_left_comm, ← Int.mul_assoc, show (d : Int) * modInv (d : Int) p.gp.q = 1 + (p.gp.q : Int) * m by omega]
          grind only, Int.add_mul_emod_self_left]
      rw [show ((1 : Nat) : Int) * C (fracColIdx p C) k = C (fracColIdx p C) k from Int.one_mul _,
          ← hinv (ip p.gp.M ((p.key.joint p.n).A k) qv), ← hinv (C (fracColIdx p C) k),
          Int.mul_emod, hcong, ← Int.mul_emod]
  have hd2 : 2 ≤ hrat.choose := by
    obtain ⟨i, _, hnd⟩ := hnotDiv
    by_cases h1 : hrat.choose = 1
    · exfalso
      apply hnd
      have h1z : (hrat.choose : Int) = 1 := by omega
      rw [h1z]
      exact Int.one_dvd _
    · omega
  dsimp only
  rw [hwEq]
  exact ⟨haEq ▸ haSpec.1, haEq ▸ haSpec.2, hd2, hdMax, hcop, hop, hnotDiv⟩

/-- Class II augmented-opening check: whether `(C a*, Y a*)` admits a second short
    rational opening `(d', u')` under `(K, J)`. -/
def AugRationalAt (p : FsStatement) (J : Mat) (c y : Vec) : Prop :=
  ∃ d' u', 1 ≤ d' ∧ d' ≤ 2 * p.gp.bAlpha.toNat ∧ AugColOpens p (4 * p.bOuter) J c y d' u'

/-- Class III expected outer response `Dᵀ Aᵀ intRef(C)`. -/
noncomputable def expectedExt (p : FsStatement) (f : FsFold) (D : Mat) (u : Nat) : Vec :=
  Leaf.mix p.gp.tau (fun j => Leaf.mix p.gp.K (p.packOpening (intRef p f.C)) (f.A j)) (D u)

noncomputable def responseDiffExt (p : FsStatement) (t : TranscriptF F) (u : Nat) : Vec :=
  fun i => t.Z u i - expectedExt p t.f t.D u i

/-- Unrestricted binding violation predicate:
    - Class III (`AllIntegral`): explicit `ResponseCollision` on `t.Z u - expectedExt p t.f t.D u`;
    - Class II (`HasFractional`): `J` cleared the fractional witness, `Y` met `(V1)`, and
      an augmented rational opening `(d', u')` of `(C a*, Y a*)` yields the explicit MSIS
      collision `d* · u' - d' · u*` at radius `16 * B_α * bOuter`;
    - Class I (`NoRational`): **identically `False`** (purely information-theoretic!). -/
def UnrestrictedBinding (p : FsStatement) (t : TranscriptF F) : Prop :=
  (AllIntegral p t.f.C ∧
    ∃ u, u < p.kOut ∧ Collision (p.key.joint p.n) p.gp.M (2 * respBoundExt p) (responseDiffExt p t u)) ∨
  (HasFractional p t.f.C ∧
    ¬ PassRat p (fracWitness p t.f.C).1 (fracWitness p t.f.C).2 t.f.J ∧
    sq p.gp.nProj (t.f.Y (fracColIdx p t.f.C)) ≤ p.gp.bProj * p.gp.bProj ∧
    AugRationalAt p t.f.J (t.f.C (fracColIdx p t.f.C)) (t.f.Y (fracColIdx p t.f.C)))

omit [Lean.Grind.CommRing F] [DecidableEq F] [Domain F] in
/-- Every state satisfying `UnrestrictedBinding` produces a genuine MSIS `Collision`
    of `p.key.joint p.n` at radius `msisRadius60 p`, and on Class I (`NoRational`)
    `UnrestrictedBinding` is identically `False`. -/
theorem unrestrictedBinding_implies_collision (p : FsStatement) (params : Parameters60 p)
    (t : TranscriptF F) (hb : UnrestrictedBinding p t) :
    ∃ z, Collision (p.key.joint p.n) p.gp.M (msisRadius60 p) z := by
  rcases hb with ⟨_, u, _, hcol⟩ | ⟨hf, hnoPass, hyBnd, d', u', hd'1, hd'Max, haug⟩
  · refine ⟨responseDiffExt p t u, hcol.1, hcol.2.1, Int.le_trans hcol.2.2 ?_⟩
    have hle : 2 * respBoundExt p ≤ msisRadius60 p := Nat.le_max_left _ _
    have hsq : ((2 * respBoundExt p : Nat) : Int) * (2 * respBoundExt p) ≤
        ((msisRadius60 p : Nat) : Int) * msisRadius60 p :=
      Int.mul_le_mul (Int.ofNat_le.mpr hle) (Int.ofNat_le.mpr hle)
        (Int.natCast_nonneg _) (Int.natCast_nonneg _)
    have hmul := Int.mul_le_mul_of_nonneg_left hsq (Int.natCast_nonneg p.gp.M)
    grind only
  · obtain ⟨ha, _, hd2, hdMax, hcop, hop, iStar, hiStar, hnd⟩ := fracWitness_spec p params hf
    let d := (fracWitness p t.f.C).1
    let u := (fracWitness p t.f.C).2
    let a := fracColIdx p t.f.C
    have hqPos : 0 < p.gp.q := by have := params.2.2.2.1; omega
    have hcop' : Nat.gcd d' p.gp.q = 1 := params.2.2.2.2.2.2.2.2.2.1 d' hd'1 hd'Max
    have hcoord : -(2 * (2 * (p.bOuter : Int))) ≤ u iStar ∧ u iStar ≤ 2 * (2 * (p.bOuter : Int)) := by
      have hb : (u iStar).natAbs ≤ 4 * p.bOuter := hop.1 iStar hiStar
      omega
    -- By Lemma 1 contrapositive, `J` disagrees with `Y a` on `modImage(d, u)` at some row `r*`!
    have hmargin : 2 * ((2 * p.gp.bAlpha.toNat : Nat) : Int) * p.gp.bProj + 2 * (2 * (p.bOuter : Int)) < (p.gp.q : Int) := by
      have := params.2.2.2.2.2.2.2.2.2.2.1; omega
    have hdisagree : ∃ r, r < p.gp.nProj ∧
        ip p.gp.M (t.f.J r) (fun i => ctrMod p.gp.q (modInv (d : Int) p.gp.q * u i)) % (p.gp.q : Int) ≠
          t.f.Y a r % (p.gp.q : Int) := by
      apply Classical.byContradiction
      intro hall
      have hpass := (bin1_disjoint_coset_fractional_clearing p.gp.q p.gp.nProj p.gp.M d iStar
        (2 * p.gp.bAlpha.toNat : Nat) p.gp.bProj (2 * (p.bOuter : Int)) u params.2.2.2.1
        params.2.2.2.2.1 hd2 (by dsimp only [d]; omega) hcop hiStar params.2.2.2.2.2.1 (by omega) hcoord hnd hmargin).2.2.2
        t.f.J (t.f.Y a) hyBnd (fun r hr => Classical.byContradiction fun hne => hall ⟨r, hr, hne⟩)
      exact hnoPass (decide_eq_true hpass)
    obtain ⟨rStar, hrStar, hneMod⟩ := hdisagree
    let z : Vec := fun i => (d : Int) * u' i - (d' : Int) * u i
    have hzSmall : Small p.gp.M (16 * p.gp.bAlpha.toNat * p.bOuter) z := by
      intro i hi
      have hu1 : (u i).natAbs ≤ 4 * p.bOuter := hop.1 i hi
      have hu2 : (u' i).natAbs ≤ 4 * p.bOuter := haug.1.1 i hi
      have hdLe : d ≤ 2 * p.gp.bAlpha.toNat := hdMax
      have h1 : ((d : Int) * u' i).natAbs ≤ (2 * p.gp.bAlpha.toNat) * (4 * p.bOuter) := by
        rw [Int.natAbs_mul, Int.natAbs_natCast]; exact Nat.mul_le_mul hdLe hu2
      have h2 : ((d' : Int) * u i).natAbs ≤ (2 * p.gp.bAlpha.toNat) * (4 * p.bOuter) := by
        rw [Int.natAbs_mul, Int.natAbs_natCast]; exact Nat.mul_le_mul hd'Max hu1
      have htri : (z i).natAbs ≤ ((d : Int) * u' i).natAbs + ((d' : Int) * u i).natAbs := by
        unfold z; rw [Int.sub_eq_add_neg]; exact Nat.le_trans (Int.natAbs_add_le _ _) (by simp)
      have hcalc : (2 * p.gp.bAlpha.toNat) * (4 * p.bOuter) + (2 * p.gp.bAlpha.toNat) * (4 * p.bOuter) =
          16 * p.gp.bAlpha.toNat * p.bOuter := by grind only
      omega
    have hzSmallR : Small p.gp.M (msisRadius60 p) z :=
      fun i hi => Nat.le_trans (hzSmall i hi) (Nat.le_max_right _ _)
    have hzNotZero : ∃ i, i < p.gp.M ∧ ¬ ((p.key.joint p.n).q : Int) ∣ z i := by
      apply Classical.byContradiction
      intro hall
      have hdivAll : ∀ i, i < p.gp.M → z i % (p.gp.q : Int) = 0 := by
        intro i hi
        have hdvd : (p.gp.q : Int) ∣ z i := by
          have := Classical.byContradiction fun h => hall ⟨i, hi, h⟩
          simpa only [CommitmentKey.joint, params.2.2.1] using this
        exact Int.emod_eq_zero_of_dvd hdvd
      have hipZ : ip p.gp.M (t.f.J rStar) z % (p.gp.q : Int) = 0 := by
        have haux : ∀ m, m ≤ p.gp.M → ip m (t.f.J rStar) z % (p.gp.q : Int) = 0 := by
          intro m hm; induction m with
          | zero => simp [ip, sumR]
          | succ m ihm =>
              unfold ip at ihm ⊢
              rw [sumR, Int.add_emod, ihm (by omega), Int.mul_emod, hdivAll m (by omega),
                  Int.mul_zero, Int.zero_emod, Int.add_zero, Int.zero_emod]
        exact haux p.gp.M (Nat.le_refl _)
      have hlin : ip p.gp.M (t.f.J rStar) z =
          (d : Int) * ip p.gp.M (t.f.J rStar) u' - (d' : Int) * ip p.gp.M (t.f.J rStar) u := by
        unfold ip z
        simp only [Int.mul_sub, sumR_sub_ext, ← sumR_mul_left_ext]
        congr 1 <;> (apply sumR_congr_ext; intro i _; ac_rfl)
      have hcong : ((d : Int) * ip p.gp.M (t.f.J rStar) u') % (p.gp.q : Int) =
          ((d' : Int) * ip p.gp.M (t.f.J rStar) u) % (p.gp.q : Int) :=
        Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr (hlin ▸ hipZ)
      have hu'Eq := haug.2 rStar hrStar
      have hlhs : ((d : Int) * ip p.gp.M (t.f.J rStar) u') % (p.gp.q : Int) =
          ((d : Int) * ((d' : Int) * t.f.Y a rStar)) % (p.gp.q : Int) := by
        rw [Int.mul_emod, hu'Eq, ← Int.mul_emod]
      have hcopI : Nat.gcd (d : Int).natAbs p.gp.q = 1 := by
        simpa only [Int.natAbs_natCast] using hcop
      have hcopI' : Nat.gcd (d' : Int).natAbs p.gp.q = 1 := by
        simpa only [Int.natAbs_natCast] using hcop'
      have hmodImg : ((d : Int) * ip p.gp.M (t.f.J rStar) (fun i => ctrMod p.gp.q (modInv (d : Int) p.gp.q * u i))) % (p.gp.q : Int) =
          ip p.gp.M (t.f.J rStar) u % (p.gp.q : Int) := by
        obtain ⟨m, hm⟩ := modInv_mul_dvd_sub_one (d : Int) p.gp.q hcopI
        have he : (d : Int) * modInv (d : Int) p.gp.q = 1 + (p.gp.q : Int) * m := by omega
        unfold ip; rw [← sumR_mul_left_ext]
        apply Split.mod_sum; intro i _
        have h1 : (d : Int) * (t.f.J rStar i * ctrMod p.gp.q (modInv (d : Int) p.gp.q * u i)) % (p.gp.q : Int) =
            (d : Int) * (t.f.J rStar i * (modInv (d : Int) p.gp.q * u i)) % (p.gp.q : Int) := by
          rw [Int.mul_emod, Int.mul_emod (t.f.J rStar i), ctrMod_emod_eq _ _ hqPos,
              ← Int.mul_emod (t.f.J rStar i), ← Int.mul_emod]
        rw [h1]
        have h2 : (d : Int) * (t.f.J rStar i * (modInv (d : Int) p.gp.q * u i)) =
            t.f.J rStar i * u i + (p.gp.q : Int) * (m * (t.f.J rStar i * u i)) := by
          have : (d : Int) * (t.f.J rStar i * (modInv (d : Int) p.gp.q * u i)) =
              ((d : Int) * modInv (d : Int) p.gp.q) * (t.f.J rStar i * u i) := by ac_rfl
          rw [this, he]; grind only
        rw [h2, Int.add_mul_emod_self_left]
      have hdd : (((d : Int) * (d' : Int)) * t.f.Y a rStar) % (p.gp.q : Int) =
          (((d : Int) * (d' : Int)) * ip p.gp.M (t.f.J rStar) (fun i => ctrMod p.gp.q (modInv (d : Int) p.gp.q * u i))) % (p.gp.q : Int) := by
        rw [Int.mul_assoc, ← hlhs, hcong, Int.mul_comm (d : Int) (d' : Int), Int.mul_assoc,
            Int.mul_emod (d' : Int) ((d : Int) * _), hmodImg, ← Int.mul_emod]
      have cancel1 {c x y : Int} (hc : Nat.gcd c.natAbs p.gp.q = 1)
          (h : (c * x) % (p.gp.q : Int) = (c * y) % (p.gp.q : Int)) :
          x % (p.gp.q : Int) = y % (p.gp.q : Int) := by
        obtain ⟨m, hm⟩ := modInv_mul_dvd_sub_one c p.gp.q hc
        have hi (v : Int) : modInv c p.gp.q * (c * v) % (p.gp.q : Int) = v % (p.gp.q : Int) := by
          rw [show modInv c p.gp.q * (c * v) = v + (p.gp.q : Int) * (m * v) by
            rw [Int.mul_left_comm, ← Int.mul_assoc, show c * modInv c p.gp.q = 1 + (p.gp.q : Int) * m by omega]
            grind only, Int.add_mul_emod_self_left]
        rw [← hi x, ← hi y, Int.mul_emod, h, ← Int.mul_emod]
      have hstep1 := cancel1 hcopI (by simpa only [Int.mul_assoc] using hdd)
      have hstep2 := cancel1 hcopI' hstep1
      exact hneMod hstep2.symm
    refine ⟨z, hzNotZero, ?_, small_sq hzSmallR⟩
    intro k hk
    have hk' : k < nSis p.gp := params.2.1 ▸ hk
    unfold Key.apply
    rw [show (p.key.joint p.n).q = p.gp.q from params.2.2.1]
    have hlinK : ip p.gp.M ((p.key.joint p.n).A k) z =
        (d : Int) * ip p.gp.M ((p.key.joint p.n).A k) u' -
        (d' : Int) * ip p.gp.M ((p.key.joint p.n).A k) u := by
      unfold ip z
      simp only [Int.mul_sub, sumR_sub_ext, ← sumR_mul_left_ext]
      congr 1 <;> (apply sumR_congr_ext; intro i _; ac_rfl)
    rw [hlinK, ← Int.emod_eq_emod_iff_emod_sub_eq_zero,
        Int.mul_emod, haug.1.2 k hk', ← Int.mul_emod,
        Int.mul_emod (d' : Int), hop.2 k hk', ← Int.mul_emod]
    congr 1; ac_rfl

omit [Lean.Grind.CommRing F] [DecidableEq F] [Domain F] in
theorem unrestrictedBinding_false_of_noRational (p : FsStatement) (hB : 0 < p.gp.bAlpha.toNat)
    (t : TranscriptF F) (hno : NoRational p t.f.C) : ¬ UnrestrictedBinding p t := by
  rintro (⟨hall, _⟩ | ⟨hf, _⟩)
  · exact hno fun a ha => ⟨1, (hall a ha).choose, by decide, by omega, (hall a ha).choose_spec⟩
  · exact hno hf.2

/-! ### Leaf & Sumcheck Verification Helpers for Class III (`AllIntegral`) Over `Splf60Field F` -/

def leafF (p : FsStatement) (d : ConeDesc) (ref : Mat → Opening) (f : FsFold) :
    Leaf.PerColInstance := (p.anchor d ref f.C).leaf f.G f.A

def embedMatF (p : FsStatement) (d : ConeDesc) (ref : Mat → Opening) (f : FsFold) : FMF F :=
  fun j k => sf.embed ((leafF p d ref f).residual j k)

def tableF (p : FsStatement) (d : ConeDesc) (ref : Mat → Opening) (f : FsFold) (l : Nat → F) :
    Nat → F :=
  fun i => total p.gp.tau fun j => l j * sf.embed ((leafF p d ref f).V j i)

private theorem contraction_identityF (p : FsStatement) (d : ConeDesc) (ref : Mat → Opening)
    (f : FsFold) (b : MixF F) :
    let l := fun i => b.1.getD i 0
    let r := fun i => b.2.getD i 0
    contractF p.gp.tau (embedMatF sf p d ref f) b =
      inner p.m (tableF sf p d ref f l) (tableF sf p d ref f r) - claimF sf p f l r := by
  intro l r
  let a := leafF p d ref f
  have h1 : inner p.m (tableF sf p d ref f l) (tableF sf p d ref f r) =
      quadFormField p.gp.tau (fun j k => sf.embed (ip (2 ^ p.m) (a.V j) (a.V k))) l r := by
    unfold inner tableF quadFormField
    -- Expand `total (2^m) (fun i => (total τ (l j * V j i)) * (total τ (r k * V k i)))`
    have htotal_add : ∀ (n : Nat) (g h : Nat → F),
        total n (fun i => g i + h i) = total n g + total n h := by
      intro n g h; induction n with
      | zero => simp only [total]; grind only
      | succ n ihn => rw [total, total, total, ihn]; grind only
    have htotal_mul_l : ∀ (n : Nat) (c : F) (g : Nat → F),
        total n (fun i => c * g i) = c * total n g := by
      intro n c g; induction n with
      | zero => simp only [total]; grind only
      | succ n ihn => rw [total, total, ihn]; grind only
    have htotal_mul_r : ∀ (n : Nat) (g : Nat → F) (c : F),
        total n (fun i => g i * c) = total n g * c := by
      intro n g c; induction n with
      | zero => simp only [total]; grind only
      | succ n ihn => rw [total, total, ihn]; grind only
    have htotal_swap : ∀ (m n : Nat) (g : Nat → Nat → F),
        total m (fun i => total n (fun j => g i j)) = total n (fun j => total m (fun i => g i j)) := by
      intro m n g; induction m with
      | zero =>
          simp only [total]
          induction n with
          | zero => rfl
          | succ n ihn => rw [total, ← ihn]; grind only
      | succ m ihm => rw [total, ihm, ← htotal_add]; rfl
    have hexp : ∀ i, total p.gp.tau (fun j => l j * sf.embed (a.V j i)) *
        total p.gp.tau (fun k => r k * sf.embed (a.V k i)) =
        total p.gp.tau (fun j => total p.gp.tau (fun k =>
          l j * (sf.embed (a.V j i) * sf.embed (a.V k i) * r k))) := by
      intro i
      rw [← htotal_mul_r]
      apply congrArg (total p.gp.tau); funext j
      rw [← htotal_mul_l]
      apply congrArg (total p.gp.tau); funext k
      grind only
    change total (2 ^ p.m) (fun i =>
      total p.gp.tau (fun j => l j * sf.embed (a.V j i)) *
      total p.gp.tau (fun k => r k * sf.embed (a.V k i))) = _
    simp only [hexp]
    rw [htotal_swap]
    apply congrArg (total p.gp.tau); funext j
    rw [htotal_swap, ← htotal_mul_l]
    apply congrArg (total p.gp.tau); funext k
    have hpull : total (2 ^ p.m) (fun i => l j * (sf.embed (a.V j i) * sf.embed (a.V k i) * r k)) =
        l j * (total (2 ^ p.m) (fun i => sf.embed (a.V j i) * sf.embed (a.V k i)) * r k) := by
      rw [htotal_mul_l, htotal_mul_r]
    rw [hpull, inner_intF]
  rw [h1]
  unfold contractF embedMatF claimF quadFormField
  have hsub : ∀ (n : Nat) (g h : Nat → F),
      total n (fun i => g i - h i) = total n g - total n h := by
    intro n g h; induction n with
    | zero => simp only [total]; grind only
    | succ n ihn => rw [total, total, total, ihn]; grind only
  rw [← hsub]
  apply congrArg (total p.gp.tau); funext j
  have hres (k : Nat) : sf.embed (a.residual j k) =
      sf.embed (ip (2 ^ p.m) (a.V j) (a.V k)) -
      sf.embed (sumR p.gp.K (fun x => sumR p.gp.K (fun y => f.A j x * (f.G x y * f.A k y)))) := by
    have h0 : a.residual j k + sumR p.gp.K (fun x => sumR p.gp.K (fun y => f.A j x * (f.G x y * f.A k y))) =
        ip (2 ^ p.m) (a.V j) (a.V k) := by
      unfold Leaf.PerColInstance.residual Leaf.PerColInstance.target a leafF
      simp only [FsStatement.anchor, Anchor.leaf]
      exact Int.sub_add_cancel _ _
    have he := congrArg sf.embed h0
    rw [sf.embed_add] at he
    grind only
  have hinnerSub :
      total p.gp.tau (fun k => sf.embed (a.residual j k) * r k) =
      total p.gp.tau (fun k => sf.embed (ip (2 ^ p.m) (a.V j) (a.V k)) * r k) -
      total p.gp.tau (fun k => sf.embed (sumR p.gp.K (fun x => sumR p.gp.K (fun y => f.A j x * (f.G x y * f.A k y)))) * r k) := by
    rw [← hsub]
    apply congrArg (total p.gp.tau); funext k
    rw [hres k]; grind only
  rw [hinnerSub]; grind only

private theorem terminalF_eq_mle (p : FsStatement) (d : ConeDesc) (ref : Mat → Opening)
    (f : FsFold) (rs : List F) (post : Mat) (len : rs.length = p.m)
    (htrans : ∀ k, k < sf.deg → ∀ j, j < p.gp.tau →
      ip p.gp.M (transF sf p d rs k) ((leafF p d ref f).Z j) = post k j)
    (l : Nat → F) :
    mle (tableF sf p d ref f l) rs = terminalF sf p d f rs post l := by
  let a := leafF p d ref f
  rw [expand_mleF, len]
  unfold tableF terminalF
  have htotal_add : ∀ (n : Nat) (g h : Nat → F),
      total n (fun i => g i + h i) = total n g + total n h := by
    intro n g h; induction n with
    | zero => simp only [total]; grind only
    | succ n ihn => rw [total, total, total, ihn]; grind only
  have htotal_mul_l : ∀ (n : Nat) (c : F) (g : Nat → F),
      total n (fun i => c * g i) = c * total n g := by
    intro n c g; induction n with
    | zero => simp only [total]; grind only
    | succ n ihn => rw [total, total, ihn]; grind only
  have htotal_swap : ∀ (m n : Nat) (g : Nat → Nat → F),
      total m (fun i => total n (fun j => g i j)) = total n (fun j => total m (fun i => g i j)) := by
    intro m n g; induction m with
    | zero =>
        simp only [total]
        induction n with
        | zero => rfl
        | succ n ihn => rw [total, ← ihn]; grind only
    | succ m ihm => rw [total, ihm, ← htotal_add]; rfl
  have hinner : total (2 ^ p.m) (fun i => weightF rs i * total p.gp.tau (fun j => l j * sf.embed (a.V j i))) =
      total p.gp.tau (fun j => l j * total (2 ^ p.m) (fun i => weightF rs i * sf.embed (a.V j i))) := by
    have h1 : ∀ i, weightF rs i * total p.gp.tau (fun j => l j * sf.embed (a.V j i)) =
        total p.gp.tau (fun j => l j * (weightF rs i * sf.embed (a.V j i))) := by
      intro i
      rw [← htotal_mul_l]
      apply congrArg (total p.gp.tau); funext j; grind only
    simp only [h1]
    rw [htotal_swap]
    apply congrArg (total p.gp.tau); funext j
    rw [htotal_mul_l]
  rw [hinner]
  have htot : ∀ t, t ≤ p.gp.tau →
      total t (fun j => l j * total (2 ^ p.m) (fun i => weightF rs i * sf.embed (a.V j i))) =
      total t (fun j => l j * sf.pack (fun k => post k j +
        sumR p.gp.K fun i => f.A j i * ip (2 ^ p.m) (weightsF sf rs k) (coneConstVec d p.shared))) := by
    intro t ht; induction t with
    | zero => rfl
    | succ t iht =>
        rw [total, total, iht (by omega)]
        congr 2
        rw [total_linearF sf rs (a.V t) (2 ^ p.m)]
        apply sf.pack_congr; intro k hk
        have htie := a.perCol_transpose_tie_over_Z (2 ^ p.m) (weightsF sf rs k) t
        change ip (2 ^ p.m) (weightsF sf rs k) (a.V t) = _
        rw [htie]
        change ip p.gp.M (transF sf p d rs k) ((leafF p d ref f).Z t) +
          sumR p.gp.K (fun x => f.A t x * ip (2 ^ p.m) (weightsF sf rs k) (coneConstVec d p.shared)) = _
        rw [htrans k hk t (by omega)]
  exact htot p.gp.tau (Nat.le_refl _)

def BadRowF (p : FsStatement) (d : ConeDesc) (ref : Mat → Opening) (f : FsFold)
    (rs : List F) (post : Mat) : Prop :=
  ∃ v, (∃ w y, RowF sf p d f rs post w y ∧ v = p.errorRow d ref f w y) ∧
    IsNonzeroVec p.gp.tau v

def NoWrap60 (p : FsStatement) (d : ConeDesc) (ref : Mat → Opening) (f : FsFold) : Prop :=
  ∀ j, j < p.gp.tau → ∀ k, k < p.gp.tau → 2 * ((leafF p d ref f).residual j k).natAbs < P60

def Cleared60 (p : FsStatement) (d : ConeDesc) (ref : Mat → Opening) (C G A : Mat) : Prop :=
  let a := p.anchor d ref C
  IsSymm p.gp.K G ∧ (a.leaf G A).checkV6AndPorts ∧
  (∀ j, j < p.gp.tau → ∀ k, k < p.gp.tau → 2 * ((a.leaf G A).residual j k).natAbs < P60) ∧
  ¬ nonzeroF p.gp.tau (fun j k => sf.embed ((a.leaf G A).residual j k))

private theorem lift_fold60 (p : FsStatement) (d : ConeDesc) (ref : Mat → Opening)
    (C G A : Mat)
    (nw : ∀ j, j < p.gp.tau → ∀ k, k < p.gp.tau → 2 * (((p.anchor d ref C).leaf G A).residual j k).natAbs < P60)
    (zero : ¬ nonzeroF p.gp.tau (fun j k => sf.embed (((p.anchor d ref C).leaf G A).residual j k))) :
    gramZeroBool p.gp.K p.gp.tau ((p.anchor d ref C).D G) A := by
  let a := p.anchor d ref C
  unfold gramZeroBool
  apply (allRangeBool_eq_true_iff _ _).mpr; intro j hj
  apply (allRangeBool_eq_true_iff _ _).mpr; intro k hk
  have eq : sf.embed ((a.leaf G A).residual j k) = 0 :=
    Classical.byContradiction fun ne => zero ⟨j, hj, k, hk, ne⟩
  exact decide_eq_true ((a.leaf_residual G A j k).symm.trans (mod_p60_lift sf _ (nw j hj k hk) eq))

private theorem safe60 (p : FsStatement) (d : ConeDesc) (ref : Mat → Opening)
    (params : Parameters60 p) (t : TranscriptF F) (facts : PublicFacts60 sf p d t)
    (hSmallZ : ∀ j, j < p.gp.tau → Small p.gp.M (2 * p.bOuter) ((leafF p d ref t.f).Z j)) :
    NoWrap60 p d ref t.f := by
  intro j hj k hk
  let a := leafF p d ref t.f
  have hv : ∀ j', j' < p.gp.tau → ∀ r, r < 2 ^ p.m → (a.V j' r).natAbs ≤ p.bV := by
    intro j' hj' r hr
    let l := paddedConeLinearOp d p.shared r
    let const := coneConstVec d p.shared r
    have hbudget : ((ip p.gp.M l (a.Z j')).natAbs : Int) ≤
        sumR p.gp.M (fun i => ((l i).natAbs : Int)) * (2 * (p.bOuter : Int)) := by
      have aux : ∀ m, m ≤ p.gp.M → ((ip m l (a.Z j')).natAbs : Int) ≤
          sumR m (fun i => ((l i).natAbs : Int)) * (2 * (p.bOuter : Int)) := by
        intro m hm; induction m with
        | zero => simp [ip, sumR]
        | succ m ihm =>
            have prev := ihm (by omega)
            have hzm : (a.Z j' m).natAbs ≤ 2 * p.bOuter := hSmallZ j' hj' m (by omega)
            have top := Int.mul_le_mul_of_nonneg_left
              (show ((a.Z j' m).natAbs : Int) ≤ 2 * (p.bOuter : Int) by omega)
              (Int.natCast_nonneg (l m).natAbs)
            have add := Int.natAbs_add_le (ip m l (a.Z j')) (l m * a.Z j' m)
            unfold ip at prev add ⊢
            rw [sumR, sumR, Int.add_mul]
            rw [Int.natAbs_mul] at add
            omega
      exact aux p.gp.M (Nat.le_refl _)
    have ub : sumR p.gp.M (fun i => ((l i).natAbs : Int)) * (2 * (p.bOuter : Int)) +
        (p.gp.K : Int) * p.gp.bAlpha * (const.natAbs : Int) ≤ (p.bV : Int) :=
      facts.wireBound r hr
    have offBound := Split.sum_abs (n := p.gp.K) (b := p.gp.bAlpha.toNat * const.natAbs)
      (f := fun i => const * t.f.A j' i) (fun i hi => by
        rw [Int.natAbs_mul, Nat.mul_comm]
        exact Nat.mul_le_mul_right _ (facts.alpha i hi j' hj'))
    have cast : ((p.gp.K * (p.gp.bAlpha.toNat * const.natAbs) : Nat) : Int) =
        (p.gp.K : Int) * p.gp.bAlpha * (const.natAbs : Int) := by
      rw [Int.natCast_mul, Int.natCast_mul, ← params.2.2.2.2.2.2.2.1, Int.mul_assoc]
    change (ip p.gp.M l (a.Z j') + sumR p.gp.K (fun i => const * t.f.A j' i)).natAbs ≤ p.bV
    have htri := Int.natAbs_add_le (ip p.gp.M l (a.Z j')) (sumR p.gp.K (fun i => const * t.f.A j' i))
    omega
  exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left 2
    (a.residual_entry_bound_of_V2_V3 p.bV p.bG p.gp.bAlpha.toNat hv facts.gramBound facts.alpha j hj k hk))
    facts.margin60

/-! ### Unified Unrestricted Compressed-Oracle Flag Across All 5 Tags -/

def restrictHistoryF (v : Nat → F) : HistoryF F → Nat → F
  | [] => v
  | (_, x) :: prev => restrictBit x (restrictHistoryF v prev)

noncomputable def compareAtF (p : FsStatement) (d : ConeDesc) (f : FsFold)
    (b : MixF F) (prev : HistoryF F) (q : Quad F) : ComparisonF F :=
  ComparisonF.quad (p.m - (prev.length + 1)) q
    (restrictHistoryF (tableF sf p d (intRef p) f fun i => b.1.getD i 0) prev)
    (restrictHistoryF (tableF sf p d (intRef p) f fun i => b.2.getD i 0) prev)

open Classical in
/-- Unified per-query flag for ALL unrestricted `Q`-query adversaries over `Splf60Field F`:
    - `.projection C`: (Class II) `J` passes `Bin_1` clearing on the canonical fractional witness
      (rate `≤ K / 2^{nProj} = binRate60`).
    - `.gram C J Y G`:
      * Class I (`NoRational C`): every folded column `(C · A)_j` has a `(2 * bOuter)`-short
        opening (rate `≤ |S|^{-τ} ≤ gramRate`).
      * Class II (`HasFractional C`, `¬ PassRat`, `¬ AugRationalAt`): every folded column
        `((C · A)_j, (Y · A)_j)` has an augmented `(2 * bOuter)`-short opening
        (rate `≤ |S|^{-τ} ≤ gramRate`).
      * Class III (`AllIntegral C`): `Cleared60` (rate `≤ gramRate`).
    - `.mixer f` / `.check f b prev q`: (Class III) bilinear mixer or `F`-sumcheck escape
      (rate `≤ 3 / |F| = scRate60`).
    - `.outer f b prev post`:
      * Class I (with some un-openable `(C · A)_{j*}`): `D` admits a `bOuter`-short opening
        of `(C · A · D)_u` for all `u < kOut` (rate `≤ 2^{-kOut}`).
      * Class II (with `¬ PassRat`, `¬ AugRationalAt`, and some un-openable `((C · A)_{j*}, (Y · A)_{j*})`):
        `D` admits an augmented `bOuter`-short opening of `((C · A · D)_u, (Y · A · D)_u)`
        for all `u < kOut` (rate `≤ 2^{-kOut}`).
      * Class III: if some `(leafF.Z j*)` violates `Small (2 * bOuter)`, `D` still keeps
        `expectedExt` inside `Small bOuter` (rate `≤ 2^{-kOut}`); otherwise `BadRowF`
        annihilation (rate `≤ 2^{-kOut}`). -/
noncomputable def unrestrictedFlag {N : Nat} [NeZero N] (p : FsStatement) (d : ConeDesc)
    (fit : FitsF sf p N) : InputF F → Fin N → Bool
  | .projection C, z =>
      if HasFractional p C then
        let w := fracWitness p C
        PassRat p w.1 w.2 (draw p.projections fit.1 z)
      else false
  | .gram C J Y G, z =>
      let A := draw p.folds fit.2.1 z
      if NoRational p C then
        allRangeBool p.gp.tau (fun j => decide (ColOpensVec p (2 * p.bOuter) (foldColImg p C (A j))))
      else if HasFractional p C then
        let a := fracColIdx p C
        let w := fracWitness p C
        if ¬ PassRat p w.1 w.2 J ∧ ¬ AugRationalAt p J (C a) (Y a) then
          allRangeBool p.gp.tau (fun j =>
            decide (AugOpensVec p (2 * p.bOuter) J (foldColImg p C (A j)) (foldProjImg p Y (A j))))
        else false
      else
        decide (AllIntegral p C ∧ Cleared60 sf p d (intRef p) C G A)
  | .mixer f, z =>
      if AllIntegral p f.C then
        let E := embedMatF sf p d (intRef p) f
        if nonzeroF p.gp.tau E then
          decide (contractF p.gp.tau E (draw (mixersF sf p.gp.tau) fit.2.2.1 z) = 0)
        else false
      else false
  | .check f b prev q, z =>
      if AllIntegral p f.C then
        let u := compareAtF sf p d f b prev q
        if u.input ≠ 0 then decide (u.out (draw sf.coins fit.2.2.2.1 z) = 0) else false
      else false
  | .outer f _ prev post, z =>
      let D := draw p.outerCoins fit.2.2.2.2 z
      if NoRational p f.C then
        if ∃ j, j < p.gp.tau ∧ ¬ ColOpensVec p (2 * p.bOuter) (foldColImg p f.C (f.A j)) then
          allRangeBool p.kOut (fun u =>
            decide (ColOpensVec p p.bOuter (fun k => ip p.gp.tau (p.rhs f k) (D u))))
        else false
      else if HasFractional p f.C then
        let a := fracColIdx p f.C
        let w := fracWitness p f.C
        if ¬ PassRat p w.1 w.2 f.J ∧ ¬ AugRationalAt p f.J (f.C a) (f.Y a) ∧
            ∃ j, j < p.gp.tau ∧ ¬ AugOpensVec p (2 * p.bOuter) f.J (foldColImg p f.C (f.A j)) (foldProjImg p f.Y (f.A j)) then
          allRangeBool p.kOut (fun u =>
            decide (AugOpensVec p p.bOuter f.J (fun k => ip p.gp.tau (p.rhs f k) (D u))
              (fun r => ip p.gp.tau (yRhs p f r) (D u))))
        else false
      else if AllIntegral p f.C then
        if hBig : ∃ j, j < p.gp.tau ∧ ∃ i, i < p.gp.M ∧ ¬ (((leafF p d (intRef p) f).Z j i).natAbs ≤ 2 * p.bOuter) then
          let iStar := hBig.choose_spec.2.choose
          allRangeBool p.kOut (fun u =>
            decide ((ip p.gp.tau (fun j => (leafF p d (intRef p) f).Z j iStar) (D u)).natAbs ≤ p.bOuter))
        else if hBad : BadRowF sf p d (intRef p) f (pointsF prev) post then
          p.outerTest hBad.choose D
        else false
      else false

private theorem draw_bound60 {N : Nat} [NeZero N] (l : List α) (h : l.length ∣ N)
    (test : α → Bool) (r : Frac) (cnt : (l.filter test).length * r.den ≤ r.num * l.length) :
    avg (enum (Fin N)) (fun z => bit (test (draw l h z))) ≤ value r := by
  have pos : 0 < l.length := Nat.pos_of_dvd_of_pos h (Nat.pos_of_ne_zero (NeZero.ne _))
  rw [draw, decode_uniform l _ _ (fun y => bit (test y)), avg, indicator_sum]
  exact value_mono (a := ⟨_, l.length, pos⟩) cnt

set_option maxHeartbeats 1600000 in
/-- Exact per-query sparsity of `unrestrictedFlag` across all 5 oracle tags (`≤ fullRate60`). -/
theorem unrestrictedFlag_sparse {X : Type} {N : Nat} [NeZero N]
    (p : FsStatement) (d : ConeDesc) (fit : FitsF sf p N) (c : CodecF F X)
    (params : Parameters60 p) (bad : FalseStatementUnbounded p d) :
    Sparse (fun x => unrestrictedFlag sf p d fit (c.read x)) (fullRate60 sf p) := by
  classical
  intro x
  have hNN : (0 : Rat) ≤ fullRate60 sf p :=
    Rat.le_trans (frac_nonneg (binRate60 p)) (Anchor.left _ _)
  have hNo : avg (enum (Fin N)) (fun _ => bit false) ≤ fullRate60 sf p := by
    rw [avg_const Quantum.fpos]; exact hNN
  have hBinLe : value (binRate60 p) ≤ fullRate60 sf p := Anchor.left _ _
  have hGramLe : value p.gramRate ≤ fullRate60 sf p :=
    Rat.le_trans (Anchor.left _ _) (Anchor.right _ _)
  have hScLe : value (scRate60 sf) ≤ fullRate60 sf p :=
    Rat.le_trans (Anchor.left _ _) (Rat.le_trans (Anchor.right _ _) (Anchor.right _ _))
  have hOutLe : value (Frac.twoNeg p.kOut) ≤ fullRate60 sf p :=
    Rat.le_trans (Anchor.right _ _) (Rat.le_trans (Anchor.right _ _) (Anchor.right _ _))
  have hSlen : (box p.gp.bAlpha.toNat).length = 2 * p.gp.bAlpha.toNat + 1 := by simp [box]
  have hS2 : 2 ≤ (box p.gp.bAlpha.toNat).length := by have := params.2.2.2.2.2.2.1; omega
  have hLinGram : Frac.ofDiv 1 ((box p.gp.bAlpha.toNat).length ^ p.gp.tau) ≤ p.gramRate := by
    have hr : p.gramRate = epsGramExact (box p.gp.bAlpha.toNat).length p.gp.tau := by
      rw [hSlen]; rfl
    rw [hr]
    exact Anchor.linear_rate _ _ hS2
  have hRangeMem : ∀ x ∈ box p.gp.bAlpha.toNat, -(p.gp.bAlpha.toNat : Int) ≤ x ∧ x ≤ p.gp.bAlpha.toNat := by
    intro y hy
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hy
    have hlt := List.mem_range.mp hi
    omega
  change avg _ (fun z => bit (unrestrictedFlag sf p d fit (c.read x) z)) ≤ _
  cases hread : c.read x with
  | projection C =>
      simp only [unrestrictedFlag]
      by_cases hf : HasFractional p C
      · simp only [hf, ↓reduceIte]
        obtain ⟨ha, _, hd2, hdMax, hcop, hop, iStar, hiStar, hnd⟩ := fracWitness_spec p params hf
        let w := fracWitness p C
        have hcoord : -(2 * (2 * (p.bOuter : Int))) ≤ w.2 iStar ∧ w.2 iStar ≤ 2 * (2 * (p.bOuter : Int)) := by
          have hb : (w.2 iStar).natAbs ≤ 4 * p.bOuter := hop.1 iStar hiStar
          omega
        have hmargin : 2 * ((2 * p.gp.bAlpha.toNat : Nat) : Int) * p.gp.bProj + 2 * (2 * (p.bOuter : Int)) < (p.gp.q : Int) := by
          have := params.2.2.2.2.2.2.2.2.2.2.1; omega
        have hbin := (bin1_disjoint_coset_fractional_clearing p.gp.q p.gp.nProj p.gp.M w.1 iStar
          (2 * p.gp.bAlpha.toNat : Nat) p.gp.bProj (2 * (p.bOuter : Int)) w.2 params.2.2.2.1
          params.2.2.2.2.1 hd2 (by dsimp only [w]; omega) hcop hiStar params.2.2.2.2.2.1 (by omega) hcoord hnd hmargin).2.2.1.2
        have hpos4 : 0 < 4 ^ (p.gp.nProj * p.gp.M) := Nat.pow_pos (by decide)
        simp only [Frac.ofDiv, hpos4, ↓reduceDIte, Frac.twoNeg, Frac.le_def, Nat.one_mul,
          countBin1MatPassV1] at hbin
        refine Rat.le_trans (draw_bound60 p.projections fit.1 (PassRat p w.1 w.2) (binRate60 p) ?_) hBinLe
        rw [FsStatement.projections, matrix_count, mat_bin, matrix_size, Nat.mul_comm p.gp.M,
            show bin.length = 4 from rfl]
        have hkPos : 0 < p.gp.K := Nat.lt_of_le_of_lt (Nat.zero_le _) ha
        exact Nat.le_trans hbin (Nat.le_mul_of_pos_left _ hkPos)
      · simp only [hf, ↓reduceIte]; exact hNo
  | gram C J Y G =>
      simp only [unrestrictedFlag]
      by_cases hno : NoRational p C
      · simp only [hno, ↓reduceIte]
        have hex : ∃ a, a < p.gp.K ∧ ¬ ColRational p (C a) := by
          apply Classical.byContradiction; intro h
          exact hno fun a ha => Classical.byContradiction fun hnr => h ⟨a, ha, hnr⟩
        obtain ⟨aStar, haStar, hnoRat⟩ := hex
        let Q : Vec → Bool := fun v => decide (ColOpensVec p (2 * p.bOuter) (foldColImg p C v))
        have huniq : ∀ v ∈ vectors (box p.gp.bAlpha.toNat) p.gp.K,
            ∀ x ∈ box p.gp.bAlpha.toNat, ∀ y ∈ box p.gp.bAlpha.toNat, x ≠ y →
            Q (updateAt v aStar x) = true → Q (updateAt v aStar y) = false := by
          intro v _ x hx y hy hne hqx
          apply Bool.eq_false_iff.mpr; intro hqy
          obtain ⟨wx, hwxS, hwxK⟩ := of_decide_eq_true hqx
          obtain ⟨wy, hwyS, hwyK⟩ := of_decide_eq_true hqy
          have hbx := hRangeMem x hx; have hby := hRangeMem y hy
          have hdiff (w1 w2 : Vec) (z1 z2 : Int) (hgt : z2 < z1)
              (hs1 : Small p.gp.M (2 * p.bOuter) w1) (hs2 : Small p.gp.M (2 * p.bOuter) w2)
              (hk1 : ∀ k, k < nSis p.gp → ip p.gp.M ((p.key.joint p.n).A k) w1 % (p.gp.q : Int) =
                foldColImg p C (updateAt v aStar z1) k % (p.gp.q : Int))
              (hk2 : ∀ k, k < nSis p.gp → ip p.gp.M ((p.key.joint p.n).A k) w2 % (p.gp.q : Int) =
                foldColImg p C (updateAt v aStar z2) k % (p.gp.q : Int))
              (hbd : z1 - z2 ≤ 2 * (p.gp.bAlpha.toNat : Int)) : False := by
            let dNat : Nat := (z1 - z2).toNat
            let uVec : Vec := fun i => w1 i - w2 i
            apply hnoRat
            refine ⟨dNat, uVec, by omega, by omega, fun i hi => ?_, fun k hk => ?_⟩
            · have h1 := hs1 i hi; have h2 := hs2 i hi; dsimp only [uVec]; omega
            · have hsub : ip p.gp.M ((p.key.joint p.n).A k) uVec =
                  ip p.gp.M ((p.key.joint p.n).A k) w1 - ip p.gp.M ((p.key.joint p.n).A k) w2 :=
                ip_difference _ _ _ _
              have himgSub : foldColImg p C (updateAt v aStar z1) k - foldColImg p C (updateAt v aStar z2) k =
                  (dNat : Int) * C aStar k := by
                unfold foldColImg
                rw [← sumR_sub_ext]
                have haux : ∀ m, m ≤ p.gp.K →
                    sumR m (fun a => C a k * updateAt v aStar z1 a - C a k * updateAt v aStar z2 a) =
                    if aStar < m then (dNat : Int) * C aStar k else 0 := by
                  intro m hm; induction m with
                  | zero => simp [sumR]
                  | succ m ihm =>
                      rw [sumR, ihm (by omega)]
                      by_cases eq : m = aStar
                      · subst eq
                        have hnot : ¬ (m < m) := by omega
                        have hlt : m < m + 1 := by omega
                        simp only [hnot, hlt, ↓reduceIte, updateAt, Int.zero_add]
                        have hd : (dNat : Int) = z1 - z2 := by omega
                        rw [hd]; grind only
                      · have hiff : aStar < m + 1 ↔ aStar < m := by omega
                        simp [hiff, updateAt, eq, Int.sub_self, Int.add_zero]
                simpa [haStar] using haux p.gp.K (Nat.le_refl _)
              rw [hsub, Int.sub_emod, hk1 k hk, hk2 k hk, ← Int.sub_emod, himgSub]
          rcases Int.lt_or_gt_of_ne hne with hlt | hgt
          · exact hdiff wy wx y x hlt hwyS hwxS hwyK hwxK (by omega)
          · exact hdiff wx wy x y hgt hwxS hwyS hwxK hwyK (by omega)
        have hcnt := alphabet_unique_mat_count_le (box p.gp.bAlpha.toNat) (box_nd _) p.gp.K p.gp.tau aStar haStar Q huniq
        have hle : ((p.folds.filter (fun A => allRangeBool p.gp.tau (fun j => Q (A j)))).length) *
            p.gramRate.den ≤ p.gramRate.num * p.folds.length := by
          have hpos : 0 < (box p.gp.bAlpha.toNat).length ^ p.gp.tau := Nat.pow_pos (by omega)
          have hlg := hLinGram
          simp only [Frac.ofDiv, hpos, ↓reduceDIte, Frac.le_def, Nat.one_mul] at hlg
          have hmul := Nat.mul_le_mul_right p.gramRate.den hcnt
          have hmul2 := Nat.mul_le_mul_left p.folds.length hlg
          have hpowPos : 0 < (box p.gp.bAlpha.toNat).length ^ p.gp.tau := hpos
          exact Nat.le_of_mul_le_mul_right (by
            calc ((p.folds.filter (fun A => allRangeBool p.gp.tau (fun j => Q (A j)))).length * p.gramRate.den) *
                  (box p.gp.bAlpha.toNat).length ^ p.gp.tau
                = ((p.folds.filter (fun A => allRangeBool p.gp.tau (fun j => Q (A j)))).length *
                  (box p.gp.bAlpha.toNat).length ^ p.gp.tau) * p.gramRate.den := by ac_rfl
              _ ≤ p.folds.length * p.gramRate.den := hmul
              _ ≤ p.folds.length * (p.gramRate.num * (box p.gp.bAlpha.toNat).length ^ p.gp.tau) := hmul2
              _ = (p.gramRate.num * p.folds.length) * (box p.gp.bAlpha.toNat).length ^ p.gp.tau := by ac_rfl) hpowPos
        exact Rat.le_trans (draw_bound60 p.folds fit.2.1
          (fun A => allRangeBool p.gp.tau (fun j => Q (A j))) p.gramRate hle) hGramLe
      · simp only [ite_eq_right hno]
        by_cases hf : HasFractional p C
        · simp only [ite_eq_left hf]
          let aStar := fracColIdx p C
          let w := fracWitness p C
          by_cases hcond : ¬ PassRat p w.1 w.2 J ∧ ¬ AugRationalAt p J (C aStar) (Y aStar)
          · have hcond' : ¬ PassRat p (fracWitness p C).1 (fracWitness p C).2 J ∧
                ¬ AugRationalAt p J (C (fracColIdx p C)) (Y (fracColIdx p C)) := hcond
            simp only [ite_eq_left hcond']
            obtain ⟨haStar, _, _, _, _, _, _, _, _⟩ := fracWitness_spec p params hf
            let Q : Vec → Bool := fun v =>
              decide (AugOpensVec p (2 * p.bOuter) J (foldColImg p C v) (foldProjImg p Y v))
            have huniq : ∀ v ∈ vectors (box p.gp.bAlpha.toNat) p.gp.K,
                ∀ x ∈ box p.gp.bAlpha.toNat, ∀ y ∈ box p.gp.bAlpha.toNat, x ≠ y →
                Q (updateAt v aStar x) = true → Q (updateAt v aStar y) = false := by
              intro v _ x hx y hy hne hqx
              apply Bool.eq_false_iff.mpr; intro hqy
              obtain ⟨wx, hwxS, hwxK, hwxJ⟩ := of_decide_eq_true hqx
              obtain ⟨wy, hwyS, hwyK, hwyJ⟩ := of_decide_eq_true hqy
              have hbx := hRangeMem x hx; have hby := hRangeMem y hy
              have hdiff (w1 w2 : Vec) (z1 z2 : Int) (hgt : z2 < z1)
                  (hs1 : Small p.gp.M (2 * p.bOuter) w1) (hs2 : Small p.gp.M (2 * p.bOuter) w2)
                  (hk1 : ∀ k, k < nSis p.gp → ip p.gp.M ((p.key.joint p.n).A k) w1 % (p.gp.q : Int) =
                    foldColImg p C (updateAt v aStar z1) k % (p.gp.q : Int))
                  (hk2 : ∀ k, k < nSis p.gp → ip p.gp.M ((p.key.joint p.n).A k) w2 % (p.gp.q : Int) =
                    foldColImg p C (updateAt v aStar z2) k % (p.gp.q : Int))
                  (hj1 : ∀ r, r < p.gp.nProj → ip p.gp.M (J r) w1 % (p.gp.q : Int) =
                    foldProjImg p Y (updateAt v aStar z1) r % (p.gp.q : Int))
                  (hj2 : ∀ r, r < p.gp.nProj → ip p.gp.M (J r) w2 % (p.gp.q : Int) =
                    foldProjImg p Y (updateAt v aStar z2) r % (p.gp.q : Int))
                  (hbd : z1 - z2 ≤ 2 * (p.gp.bAlpha.toNat : Int)) : False := by
                let dNat : Nat := (z1 - z2).toNat
                let uVec : Vec := fun i => w1 i - w2 i
                apply hcond.2
                have hfoldSub (M0 : Mat) (idx : Nat) :
                    sumR p.gp.K (fun a => M0 a idx * updateAt v aStar z1 a) -
                    sumR p.gp.K (fun a => M0 a idx * updateAt v aStar z2 a) = (dNat : Int) * M0 aStar idx := by
                  rw [← sumR_sub_ext]
                  have haux : ∀ m, m ≤ p.gp.K →
                      sumR m (fun a => M0 a idx * updateAt v aStar z1 a - M0 a idx * updateAt v aStar z2 a) =
                      if aStar < m then (dNat : Int) * M0 aStar idx else 0 := by
                    intro m hm; induction m with
                    | zero => simp [sumR]
                    | succ m ihm =>
                        rw [sumR, ihm (by omega)]
                        by_cases eq : m = aStar
                        · rw [eq]
                          have hnot : ¬ (aStar < aStar) := by omega
                          have hlt : aStar < aStar + 1 := by omega
                          simp only [hnot, hlt, ↓reduceIte, updateAt, Int.zero_add]
                          have hd : (dNat : Int) = z1 - z2 := by omega
                          rw [hd]; grind only
                        · have hiff : aStar < m + 1 ↔ aStar < m := by omega
                          simp [hiff, updateAt, eq, Int.sub_self, Int.add_zero]
                  have haStar' : aStar < p.gp.K := haStar
                  simpa [haStar'] using haux p.gp.K (Nat.le_refl _)
                refine ⟨dNat, uVec, by omega, by omega, ⟨fun i hi => ?_, fun k hk => ?_⟩, fun r hr => ?_⟩
                · have h1 := hs1 i hi; have h2 := hs2 i hi; dsimp only [uVec]; omega
                · rw [ip_difference, Int.sub_emod, hk1 k hk, hk2 k hk, ← Int.sub_emod]
                  exact congrArg (· % (p.gp.q : Int)) (hfoldSub C k)
                · rw [ip_difference, Int.sub_emod, hj1 r hr, hj2 r hr, ← Int.sub_emod]
                  exact congrArg (· % (p.gp.q : Int)) (hfoldSub Y r)
              rcases Int.lt_or_gt_of_ne hne with hlt | hgt
              · exact hdiff wy wx y x hlt hwyS hwxS hwyK hwxK hwyJ hwxJ (by omega)
              · exact hdiff wx wy x y hgt hwxS hwyS hwxK hwyK hwxJ hwyJ (by omega)
            have hcnt := alphabet_unique_mat_count_le (box p.gp.bAlpha.toNat) (box_nd _) p.gp.K p.gp.tau aStar haStar Q huniq
            have hle : ((p.folds.filter (fun A => allRangeBool p.gp.tau (fun j => Q (A j)))).length) *
                p.gramRate.den ≤ p.gramRate.num * p.folds.length := by
              have hpos : 0 < (box p.gp.bAlpha.toNat).length ^ p.gp.tau := Nat.pow_pos (by omega)
              have hlg := hLinGram
              simp only [Frac.ofDiv, hpos, ↓reduceDIte, Frac.le_def, Nat.one_mul] at hlg
              exact Nat.le_of_mul_le_mul_right (by
                calc ((p.folds.filter (fun A => allRangeBool p.gp.tau (fun j => Q (A j)))).length * p.gramRate.den) *
                      (box p.gp.bAlpha.toNat).length ^ p.gp.tau
                    = ((p.folds.filter (fun A => allRangeBool p.gp.tau (fun j => Q (A j)))).length *
                      (box p.gp.bAlpha.toNat).length ^ p.gp.tau) * p.gramRate.den := by ac_rfl
                  _ ≤ p.folds.length * p.gramRate.den := Nat.mul_le_mul_right _ hcnt
                  _ ≤ p.folds.length * (p.gramRate.num * (box p.gp.bAlpha.toNat).length ^ p.gp.tau) :=
                      Nat.mul_le_mul_left _ hlg
                  _ = (p.gramRate.num * p.folds.length) * (box p.gp.bAlpha.toNat).length ^ p.gp.tau := by ac_rfl) hpos
            exact Rat.le_trans (draw_bound60 p.folds fit.2.1
              (fun A => allRangeBool p.gp.tau (fun j => Q (A j))) p.gramRate hle) hGramLe
          · have hcond' : ¬ (¬ PassRat p (fracWitness p C).1 (fracWitness p C).2 J ∧
                ¬ AugRationalAt p J (C (fracColIdx p C)) (Y (fracColIdx p C))) := hcond
            simp only [ite_eq_right hcond']; exact hNo
        · simp only [ite_eq_right hf]
          let a := p.anchor d (intRef p) C
          refine Rat.le_trans (draw_bound60 p.folds fit.2.1
            (fun A => decide (AllIntegral p C ∧ Cleared60 sf p d (intRef p) C G A)) p.gramRate ?_) hGramLe
          by_cases hok : AllIntegral p C ∧ IsSymm p.gp.K G
          · have hfalse : a.FalseOpening := bad (intRef p C)
            have hint : a.integral := by simp [a, Anchor.integral, FsStatement.anchor]
            rcases hfalse hint with wire | ports
            · refine Nat.le_trans (Nat.mul_le_mul_right _ (filter_mono _ ?_))
                (a.gram_bound params.2.2.2.2.2.2.1 params.2.2.2.2.2.2.2.2.1 G hok.2 (.inl wire))
              intro A hv
              obtain ⟨_, _, v6, nw, nz⟩ := of_decide_eq_true hv
              exact Bool.and_eq_true_iff.mpr ⟨a.v6_linear G A v6, lift_fold60 sf p d (intRef p) C G A nw nz⟩
            · exact Nat.le_trans (Nat.mul_le_mul_right _ (filter_mono _ fun _ hv =>
                (of_decide_eq_true hv).2.2.1)) (a.port_bound params.2.2.2.2.2.2.1 G ports)
          · rw [no_hits]
            · simp
            · intro A
              exact Bool.eq_false_iff.mpr fun hv =>
                hok ⟨(of_decide_eq_true hv).1, (of_decide_eq_true hv).2.1⟩
  | mixer f =>
      simp only [unrestrictedFlag]
      by_cases hi : AllIntegral p f.C
      · simp only [hi, ↓reduceIte]
        let E := embedMatF sf p d (intRef p) f
        by_cases ne : nonzeroF p.gp.tau E
        · simp only [show nonzeroF p.gp.tau (embedMatF sf p d (intRef p) f) from ne, ↓reduceIte]
          have h23 : 2 ≤ (scRate60 sf).num := Nat.le_succ 2
          exact Rat.le_trans (draw_bound60 (mixersF sf p.gp.tau) fit.2.2.1
            (fun b => decide (contractF p.gp.tau E b = 0)) (scRate60 sf)
            (Nat.le_trans (mixer_countF sf _ E ne) (Nat.mul_le_mul_right _ h23))) hScLe
        · simp only [← show E = embedMatF sf p d (intRef p) f from rfl, ite_eq_right ne]; exact hNo
      · simp only [ite_eq_right hi]; exact hNo
  | check f b prev q =>
      simp only [unrestrictedFlag]
      by_cases hi : AllIntegral p f.C
      · simp only [hi, ↓reduceIte]
        let u := compareAtF sf p d f b prev q
        by_cases ne : u.input ≠ 0
        · simp only [← show u = compareAtF sf p d f b prev q from rfl, ite_eq_left ne]
          refine Rat.le_trans (draw_bound60 sf.coins fit.2.2.2.1 (fun y => decide (u.out y = 0))
            (scRate60 sf) ?_) hScLe
          exact Nat.mul_le_mul_right _ (Nat.le_trans (u.roots sf ne) u.small)
        · simp only [← show u = compareAtF sf p d f b prev q from rfl, ite_eq_right ne]; exact hNo
      · simp only [ite_eq_right hi]; exact hNo
  | outer f b prev post =>
      simp only [unrestrictedFlag]
      have hTwoNeg (P : Vec → Bool) (jStar : Nat) (hj : jStar < p.gp.tau)
          (hexcl : ∀ v ∈ vectors [0, 1] p.gp.tau, P v = true → P (flipBit jStar v) = false) :
          avg (enum (Fin N)) (fun z => bit (allRangeBool p.kOut (fun u =>
            P (draw p.outerCoins fit.2.2.2.2 z u)))) ≤ fullRate60 sf p := by
        refine Rat.le_trans (draw_bound60 p.outerCoins fit.2.2.2.2
          (fun D => allRangeBool p.kOut (fun u => P (D u))) (Frac.twoNeg p.kOut) ?_) hOutLe
        unfold FsStatement.outerCoins
        simpa only [Frac.twoNeg, Nat.one_mul] using
          binary_exclusive_mat_count_le p.gp.tau p.kOut jStar hj P hexcl
      have hflipIp (v : Vec) (jStar : Nat) (hj : jStar < p.gp.tau) (dVec : Vec) :
          ip p.gp.tau v (flipBit jStar dVec) - ip p.gp.tau v dVec =
            (1 - 2 * dVec jStar) * v jStar := by
        unfold ip; rw [← sumR_sub_ext]
        have haux : ∀ m, m ≤ p.gp.tau →
            sumR m (fun j => v j * flipBit jStar dVec j - v j * dVec j) =
            if jStar < m then (1 - 2 * dVec jStar) * v jStar else 0 := by
          intro m hm; induction m with
          | zero => simp [sumR]
          | succ m ihm =>
              rw [sumR, ihm (by omega)]
              by_cases eq : m = jStar
              · subst eq
                have hnot : ¬ (m < m) := by omega
                have hlt : m < m + 1 := by omega
                simp only [hnot, hlt, ↓reduceIte, flipBit, Int.zero_add]
                grind only
              · have hiff : jStar < m + 1 ↔ jStar < m := by omega
                simp [hiff, flipBit, eq, Int.sub_self, Int.add_zero]
        simpa [hj] using haux p.gp.tau (Nat.le_refl _)
      by_cases hno : NoRational p f.C
      · simp only [hno, ↓reduceIte]
        by_cases hmiss : ∃ j, j < p.gp.tau ∧ ¬ ColOpensVec p (2 * p.bOuter) (foldColImg p f.C (f.A j))
        · simp only [hmiss, ↓reduceIte]
          obtain ⟨jStar, hjStar, hnotOpen⟩ := hmiss
          apply hTwoNeg (fun dVec => decide (ColOpensVec p p.bOuter (fun k => ip p.gp.tau (p.rhs f k) dVec))) jStar hjStar
          intro dVec hdMem hdOpen
          apply Bool.eq_false_iff.mpr; intro hfOpen
          obtain ⟨w1, hw1S, hw1K⟩ := of_decide_eq_true hdOpen
          obtain ⟨w2, hw2S, hw2K⟩ := of_decide_eq_true hfOpen
          apply hnotOpen
          rcases vec_bin_bits hdMem hjStar with h0 | h1
          · refine ⟨fun i => w2 i - w1 i, fun i hi => by have h1' := hw1S i hi; have h2' := hw2S i hi; dsimp only; omega, fun k hk => ?_⟩
            rw [ip_difference, Int.sub_emod, hw2K k hk, hw1K k hk, ← Int.sub_emod, hflipIp _ jStar hjStar, h0]
            simp [FsStatement.rhs, foldColImg]
          · refine ⟨fun i => w1 i - w2 i, fun i hi => by have h1' := hw1S i hi; have h2' := hw2S i hi; dsimp only; omega, fun k hk => ?_⟩
            rw [ip_difference, Int.sub_emod, hw1K k hk, hw2K k hk, ← Int.sub_emod]
            have hsub := hflipIp (p.rhs f k) jStar hjStar dVec
            rw [h1] at hsub
            have h1eq : (1 - 2 * (1 : Int)) * p.rhs f k jStar = -foldColImg p f.C (f.A jStar) k := by
              unfold FsStatement.rhs foldColImg; grind only
            rw [h1eq] at hsub
            have hneg : ip p.gp.tau (p.rhs f k) dVec - ip p.gp.tau (p.rhs f k) (flipBit jStar dVec) =
                foldColImg p f.C (f.A jStar) k := by omega
            rw [hneg]
        · simp only [ite_eq_right hmiss]; exact hNo
      · simp only [ite_eq_right hno]
        by_cases hf : HasFractional p f.C
        · simp only [ite_eq_left hf]
          let a := fracColIdx p f.C
          let w := fracWitness p f.C
          by_cases hcond : ¬ PassRat p w.1 w.2 f.J ∧ ¬ AugRationalAt p f.J (f.C a) (f.Y a) ∧
              ∃ j, j < p.gp.tau ∧ ¬ AugOpensVec p (2 * p.bOuter) f.J (foldColImg p f.C (f.A j)) (foldProjImg p f.Y (f.A j))
          · have hcond' : ¬ PassRat p (fracWitness p f.C).1 (fracWitness p f.C).2 f.J ∧
                ¬ AugRationalAt p f.J (f.C (fracColIdx p f.C)) (f.Y (fracColIdx p f.C)) ∧
                ∃ j, j < p.gp.tau ∧ ¬ AugOpensVec p (2 * p.bOuter) f.J (foldColImg p f.C (f.A j)) (foldProjImg p f.Y (f.A j)) := hcond
            simp only [ite_eq_left hcond']
            obtain ⟨_, _, jStar, hjStar, hnotOpen⟩ := hcond
            apply hTwoNeg (fun dVec => decide (AugOpensVec p p.bOuter f.J
              (fun k => ip p.gp.tau (p.rhs f k) dVec) (fun r => ip p.gp.tau (yRhs p f r) dVec))) jStar hjStar
            intro dVec hdMem hdOpen
            apply Bool.eq_false_iff.mpr; intro hfOpen
            obtain ⟨w1, hw1S, hw1K, hw1J⟩ := of_decide_eq_true hdOpen
            obtain ⟨w2, hw2S, hw2K, hw2J⟩ := of_decide_eq_true hfOpen
            apply hnotOpen
            rcases vec_bin_bits hdMem hjStar with h0 | h1
            · refine ⟨fun i => w2 i - w1 i, fun i hi => by have h1' := hw1S i hi; have h2' := hw2S i hi; dsimp only; omega,
                fun k hk => ?_, fun r hr => ?_⟩
              · rw [ip_difference, Int.sub_emod, hw2K k hk, hw1K k hk, ← Int.sub_emod, hflipIp _ jStar hjStar, h0]
                simp [FsStatement.rhs, foldColImg]
              · rw [ip_difference, Int.sub_emod, hw2J r hr, hw1J r hr, ← Int.sub_emod, hflipIp _ jStar hjStar, h0]
                simp [yRhs, foldProjImg]
            · refine ⟨fun i => w1 i - w2 i, fun i hi => by have h1' := hw1S i hi; have h2' := hw2S i hi; dsimp only; omega,
                fun k hk => ?_, fun r hr => ?_⟩
              · rw [ip_difference, Int.sub_emod, hw1K k hk, hw2K k hk, ← Int.sub_emod]
                have hsub := hflipIp (p.rhs f k) jStar hjStar dVec; rw [h1] at hsub
                have h1eq : (1 - 2 * (1 : Int)) * p.rhs f k jStar = -foldColImg p f.C (f.A jStar) k := by
                  unfold FsStatement.rhs foldColImg; grind only
                rw [h1eq] at hsub
                have hneg : ip p.gp.tau (p.rhs f k) dVec - ip p.gp.tau (p.rhs f k) (flipBit jStar dVec) =
                    foldColImg p f.C (f.A jStar) k := by omega
                rw [hneg]
              · rw [ip_difference, Int.sub_emod, hw1J r hr, hw2J r hr, ← Int.sub_emod]
                have hsub := hflipIp (yRhs p f r) jStar hjStar dVec; rw [h1] at hsub
                have h1eq : (1 - 2 * (1 : Int)) * yRhs p f r jStar = -foldProjImg p f.Y (f.A jStar) r := by
                  unfold yRhs foldProjImg; grind only
                rw [h1eq] at hsub
                have hneg : ip p.gp.tau (yRhs p f r) dVec - ip p.gp.tau (yRhs p f r) (flipBit jStar dVec) =
                    foldProjImg p f.Y (f.A jStar) r := by omega
                rw [hneg]
          · have hcond' : ¬ (¬ PassRat p (fracWitness p f.C).1 (fracWitness p f.C).2 f.J ∧
                ¬ AugRationalAt p f.J (f.C (fracColIdx p f.C)) (f.Y (fracColIdx p f.C)) ∧
                ∃ j, j < p.gp.tau ∧ ¬ AugOpensVec p (2 * p.bOuter) f.J (foldColImg p f.C (f.A j)) (foldProjImg p f.Y (f.A j))) := hcond
            simp only [ite_eq_right hcond']; exact hNo
        · simp only [ite_eq_right hf]
          by_cases hi : AllIntegral p f.C
          · simp only [hi, ↓reduceIte]
            by_cases hBig : ∃ j, j < p.gp.tau ∧ ∃ i, i < p.gp.M ∧ ¬ (((leafF p d (intRef p) f).Z j i).natAbs ≤ 2 * p.bOuter)
            · simp only [hBig, ↓reduceDIte]
              let jStar := hBig.choose
              have hjStar : jStar < p.gp.tau := hBig.choose_spec.1
              let iStar := hBig.choose_spec.2.choose
              have hgt : ¬ (((leafF p d (intRef p) f).Z jStar iStar).natAbs ≤ 2 * p.bOuter) :=
                hBig.choose_spec.2.choose_spec.2
              apply hTwoNeg (fun dVec =>
                decide ((ip p.gp.tau (fun j => (leafF p d (intRef p) f).Z j iStar) dVec).natAbs ≤ p.bOuter)) jStar hjStar
              intro dVec hdMem hdSmall
              apply Bool.eq_false_iff.mpr; intro hfSmall
              have h1 := of_decide_eq_true hdSmall
              have h2 := of_decide_eq_true hfSmall
              have hsub := hflipIp (fun j => (leafF p d (intRef p) f).Z j iStar) jStar hjStar dVec
              rcases vec_bin_bits hdMem hjStar with h0 | h1b
              · rw [h0] at hsub; apply hgt; omega
              · rw [h1b] at hsub; apply hgt; omega
            · simp only [hBig, ↓reduceDIte]
              by_cases hBad : BadRowF sf p d (intRef p) f (pointsF prev) post
              · simp only [hBad, ↓reduceDIte]
                refine Rat.le_trans (draw_bound60 p.outerCoins fit.2.2.2.2 (p.outerTest hBad.choose)
                  (Frac.twoNeg p.kOut) ?_) hOutLe
                have count := (countMatLinearZero_le [0, 1] (by decide) (by decide)
                  _ p.kOut _ hBad.choose_spec.2).2
                have pos (n : Nat) : 0 < 2 ^ n := Nat.pow_pos (by decide)
                simp only [Frac.ofDiv, show ([0, 1] : List Int).length = 2 from rfl, pos, ↓reduceDIte, Frac.le_def] at count
                rw [FsStatement.outerCoins, matrix_count, matrix_size]
                exact count
              · simp only [hBad, ↓reduceDIte]; exact hNo
          · simp only [ite_eq_right hi]; exact hNo

/-- Output-dependent witness of a compressed-oracle hit across ALL 5 tags. -/
def HitLocation {X : Type} {N : Nat} [NeZero N] (p : FsStatement) (d : ConeDesc)
    (fit : FitsF sf p N) (c : CodecF F X) (t : TranscriptF F) : Prop :=
  ∃ x, ∀ H, LinkedF sf c p fit H t → unrestrictedFlag sf p d fit (c.read x) (H x)

private theorem drawn_mem60 {N : Nat} [NeZero N] (l : List α) (h : l.length ∣ N) (z : Fin N) :
    draw l h z ∈ l := by
  have mem : draw l h z ∈ copies l (N / l.length) := List.get_mem _ _
  obtain ⟨m, hm, hz⟩ := List.mem_flatten.mp mem
  exact (List.mem_replicate.mp hm).2 ▸ hz

private theorem binary60 {m n : Nat} {D : Mat} (h : D ∈ matrices [0, 1] m n)
    {j : Nat} (hj : j < n) : Small m 1 (D j) := by
  induction n generalizing D with
  | zero => omega
  | succ n ih =>
      rw [matrices] at h
      obtain ⟨v, hv, mem⟩ := List.mem_flatMap.mp h
      obtain ⟨A, ha, rfl⟩ := List.mem_map.mp mem
      unfold updateCol
      split
      · intro i hi
        rcases vec_bin_bits hv hi with h0 | h1
        · simp [h0]
        · simp [h1]
      · exact ih ha (by omega)

private theorem round_markF {X : Type} {N : Nat} [NeZero N]
    (p : FsStatement) (d : ConeDesc) (fit : FitsF sf p N) (c : CodecF F X)
    (f : FsFold) (hi : AllIntegral p f.C) (b : MixF F) (prev : HistoryF F)
    (P : Strategy F) (rs : List F) (z : F)
    (len : prev.length + rs.length = p.m)
    (g h : Nat → F)
    (lg : g = restrictHistoryF (tableF sf p d (intRef p) f fun i => b.1.getD i 0) prev)
    (lh : h = restrictHistoryF (tableF sf p d (intRef p) f fun i => b.2.getD i 0) prev)
    (gap : z - Spliff.inner rs.length g h ≠ 0) (ok : passes z P g h rs) :
    ∃ x, ∀ H, ChecksF sf c p fit H f b prev P rs → unrestrictedFlag sf p d fit (c.read x) (H x) := by
  induction rs generalizing prev P z g h with
  | nil =>
      simp only [passes, verifyQuadSumcheck, mle] at ok
      simp only [List.length_nil, Spliff.inner, Nat.pow_zero, total] at gap
      exact False.elim (gap (by grind only))
  | cons y ys ih =>
      obtain ⟨sum, next⟩ := Bool.and_eq_true_iff.mp ok
      let u := ComparisonF.quad ys.length (P []) g h
      have eq : compareAtF sf p d f b prev (P []) = u := by
        simp only [compareAtF, u, lg, lh, show p.m - (prev.length + 1) = ys.length by
          rw [List.length_cons] at len; omega]
      have nz : u.input ≠ 0 := by
        rw [show u.input = _ from (ComparisonF.quad_link ys.length (P []) g h y).1,
            of_decide_eq_true sum]
        exact gap
      by_cases out : u.out y = 0
      · refine ⟨c.addr (.check f b prev (P [])), fun H okH => ?_⟩
        obtain ⟨tag, coin⟩ := okH.1
        rw [tag, unrestrictedFlag]
        simp only [hi, ↓reduceIte, eq, ite_eq_left nz, ← coin, out, decide_true]
      · rw [show u.out y = _ from (ComparisonF.quad_link ys.length (P []) g h y).2] at out
        obtain ⟨x, hx⟩ := ih ((P [], y) :: prev) (afterRound P y) ((P []).eval y)
          (by simp only [List.length_cons] at *; omega) (restrictBit y g) (restrictBit y h)
          (by rw [lg]; rfl) (by rw [lh]; rfl) out next
        exact ⟨x, fun H hc => hx H hc.2⟩

/-- Pointwise discharge for ANY unrestricted transcript `t` accepted by `verifyLinkF`:
    either `UnrestrictedBinding p t` holds (yielding an explicit MSIS collision, and
    identically `False` on Class I `NoRational`), OR `t` deterministically locates a
    `HitLocation` oracle address `x` triggering `unrestrictedFlag`. -/
theorem unrestricted_measured_path {X : Type} {N : Nat} [NeZero N]
    (p : FsStatement) (d : ConeDesc) (fit : FitsF sf p N) (c : CodecF F X)
    (parsed : decodeCone p.bytes = some d) (params : Parameters60 p)
    (H : Oracle X N) (t : TranscriptF F) (ok : verifyLinkF sf c p fit H t) :
    UnrestrictedBinding p t ∨ HitLocation sf p d fit c t := by
  classical
  obtain ⟨hLinkB, hVer⟩ := Bool.and_eq_true_iff.mp ok
  have link : LinkedF sf c p fit H t := of_decide_eq_true hLinkB
  have facts := unpack60 sf p d parsed t hVer
  by_cases hno : NoRational p t.f.C
  · right
    by_cases hall : ∀ j, j < p.gp.tau → ColOpensVec p (2 * p.bOuter) (foldColImg p t.f.C (t.f.A j))
    · refine ⟨c.addr t.gramInput, fun H' link' => ?_⟩
      obtain ⟨tag, coin⟩ := link'.2.1
      rw [tag, TranscriptF.gramInput, unrestrictedFlag]
      rw [ite_eq_left hno]
      change allRangeBool p.gp.tau (fun j =>
        decide (ColOpensVec p (2 * p.bOuter) (foldColImg p t.f.C (draw p.folds fit.2.1 (H' (c.addr t.gramInput)) j)))) = true
      rw [← coin]
      exact (allRangeBool_eq_true_iff _ _).mpr fun j hj => decide_eq_true (hall j hj)
    · have hmiss : ∃ j, j < p.gp.tau ∧ ¬ ColOpensVec p (2 * p.bOuter) (foldColImg p t.f.C (t.f.A j)) := by
        apply Classical.byContradiction; intro h
        exact hall fun j hj => Classical.byContradiction fun hne => h ⟨j, hj, hne⟩
      refine ⟨c.addr t.outerInput, fun H' link' => ?_⟩
      obtain ⟨tag, coin⟩ := link'.2.2.2.2
      rw [tag, TranscriptF.outerInput, unrestrictedFlag]
      rw [ite_eq_left hno, ite_eq_left hmiss]
      change allRangeBool p.kOut (fun u =>
        decide (ColOpensVec p p.bOuter (fun k => ip p.gp.tau (p.rhs t.f k) (draw p.outerCoins fit.2.2.2.2 (H' (c.addr t.outerInput)) u)))) = true
      rw [← coin]
      exact (allRangeBool_eq_true_iff _ _).mpr fun u hu => decide_eq_true ⟨t.Z u, facts.short u hu, facts.binds u hu⟩
  · by_cases hf : HasFractional p t.f.C
    · let a := fracColIdx p t.f.C
      let w := fracWitness p t.f.C
      by_cases hpass : PassRat p w.1 w.2 t.f.J
      · right
        refine ⟨c.addr (.projection t.f.C), fun H' link' => ?_⟩
        obtain ⟨tag, coin⟩ := link'.1
        rw [tag, unrestrictedFlag]
        simp only [ite_eq_left hf, ← coin]
        exact hpass
      · by_cases haug : AugRationalAt p t.f.J (t.f.C a) (t.f.Y a)
        · left
          obtain ⟨ha, _, _, _, _, _, _, _, _⟩ := fracWitness_spec p params hf
          exact .inr ⟨hf, hpass, facts.yBound a ha, haug⟩
        · right
          by_cases hall : ∀ j, j < p.gp.tau →
              AugOpensVec p (2 * p.bOuter) t.f.J (foldColImg p t.f.C (t.f.A j)) (foldProjImg p t.f.Y (t.f.A j))
          · refine ⟨c.addr t.gramInput, fun H' link' => ?_⟩
            obtain ⟨tag, coin⟩ := link'.2.1
            rw [tag, TranscriptF.gramInput, unrestrictedFlag]
            have hcond : ¬ PassRat p w.1 w.2 t.f.J ∧ ¬ AugRationalAt p t.f.J (t.f.C a) (t.f.Y a) := ⟨hpass, haug⟩
            rw [ite_eq_right hno, ite_eq_left hf, ite_eq_left hcond]
            change allRangeBool p.gp.tau (fun j => decide (AugOpensVec p (2 * p.bOuter) t.f.J
              (foldColImg p t.f.C (draw p.folds fit.2.1 (H' (c.addr t.gramInput)) j))
              (foldProjImg p t.f.Y (draw p.folds fit.2.1 (H' (c.addr t.gramInput)) j)))) = true
            rw [← coin]
            exact (allRangeBool_eq_true_iff _ _).mpr fun j hj => decide_eq_true (hall j hj)
          · have hmiss : ∃ j, j < p.gp.tau ∧
                ¬ AugOpensVec p (2 * p.bOuter) t.f.J (foldColImg p t.f.C (t.f.A j)) (foldProjImg p t.f.Y (t.f.A j)) := by
              apply Classical.byContradiction; intro h
              exact hall fun j hj => Classical.byContradiction fun hne => h ⟨j, hj, hne⟩
            refine ⟨c.addr t.outerInput, fun H' link' => ?_⟩
            obtain ⟨tag, coin⟩ := link'.2.2.2.2
            rw [tag, TranscriptF.outerInput, unrestrictedFlag]
            have hcond : ¬ PassRat p w.1 w.2 t.f.J ∧ ¬ AugRationalAt p t.f.J (t.f.C a) (t.f.Y a) ∧
                ∃ j, j < p.gp.tau ∧ ¬ AugOpensVec p (2 * p.bOuter) t.f.J (foldColImg p t.f.C (t.f.A j)) (foldProjImg p t.f.Y (t.f.A j)) :=
              ⟨hpass, haug, hmiss⟩
            rw [ite_eq_right hno, ite_eq_left hf, ite_eq_left hcond]
            change allRangeBool p.kOut (fun u => decide (AugOpensVec p p.bOuter t.f.J
              (fun k => ip p.gp.tau (p.rhs t.f k) (draw p.outerCoins fit.2.2.2.2 (H' (c.addr t.outerInput)) u))
              (fun r => ip p.gp.tau (yRhs p t.f r) (draw p.outerCoins fit.2.2.2.2 (H' (c.addr t.outerInput)) u)))) = true
            rw [← coin]
            exact (allRangeBool_eq_true_iff _ _).mpr fun u hu =>
              decide_eq_true ⟨t.Z u, facts.short u hu, facts.binds u hu, facts.projBinds u hu⟩
    · have hi : AllIntegral p t.f.C := by
        apply Classical.byContradiction; intro hnotInt
        exact hf ⟨hnotInt, Classical.not_not.mp hno⟩
      have hbits : t.D ∈ p.outerCoins := link.2.2.2.2.2.symm ▸ drawn_mem60 _ fit.2.2.2.2 _
      have hexpShort (u : Nat) (hu : u < p.kOut) : Small p.gp.M (respBoundExt p) (expectedExt p t.f t.D u) := by
        intro i hiM
        refine Nat.le_trans ?_ (Nat.le_max_right _ _)
        apply Split.sum_abs; intro j hj
        rw [Int.natAbs_mul]
        refine Nat.le_trans (Nat.mul_le_mul_left _ (binary60 hbits hu j hj)) ?_
        rw [Nat.mul_one]
        apply Split.sum_abs; intro a ha
        rw [Int.natAbs_mul]
        have hopen := (intRef_spec p params hi ha).1 i hiM
        have halp := facts.alpha a ha j hj
        have hmul := Nat.mul_le_mul hopen halp
        simpa only [Nat.mul_comm (4 * p.bOuter)] using hmul
      have hexpImg (u k : Nat) (hk : k < p.key.main.rows) :
          (p.key.joint p.n).apply p.gp.M (expectedExt p t.f t.D u) k =
            ip p.gp.tau (p.rhs t.f k) (t.D u) % (p.gp.q : Int) := by
        unfold Key.apply expectedExt
        rw [Leaf.mix_ip, show (p.key.joint p.n).q = p.gp.q from params.2.2.1]
        apply Split.mod_sum; intro j _
        rw [Leaf.mix_ip, Int.mul_emod, Int.mul_emod (p.rhs t.f k j)]
        suffices (sumR p.gp.K fun a =>
            ip p.gp.M ((p.key.joint p.n).A k) (p.packOpening (intRef p t.f.C) a) * t.f.A j a) %
            (p.gp.q : Int) = p.rhs t.f k j % (p.gp.q : Int) by rw [this]
        apply Split.mod_sum; intro a ha
        have hbind := (intRef_spec p params hi ha).2 k (params.2.1 ▸ hk)
        rw [Int.mul_emod, hbind, ← Int.mul_emod]
      have hresp : (∀ u, u < p.kOut → ∀ i, i < p.gp.M → t.Z u i = expectedExt p t.f t.D u i) ∨
          (∃ u, u < p.kOut ∧ Collision (p.key.joint p.n) p.gp.M (2 * respBoundExt p) (responseDiffExt p t u)) := by
        by_cases hcol : ∃ u, u < p.kOut ∧ Collision (p.key.joint p.n) p.gp.M (2 * respBoundExt p) (responseDiffExt p t u)
        · exact .inr hcol
        left; intro u hu
        have hsmZ : Small p.gp.M (respBoundExt p) (t.Z u) :=
          fun i hiM => Nat.le_trans (facts.short u hu i hiM) (Nat.le_max_left _ _)
        have hltQ : 2 * respBoundExt p < (p.key.joint p.n).q := by
          rw [show (p.key.joint p.n).q = p.gp.q from params.2.2.1]
          exact Nat.lt_of_le_of_lt (Nat.le_max_left _ _) params.2.2.2.2.2.2.2.2.2.2.2
        refine (opening_unique_or_msis (k := p.key.joint p.n) hltQ hsmZ (hexpShort u hu) ?_).resolve_right
          (fun hc => hcol ⟨u, hu, hc⟩)
        intro k hk
        rw [hexpImg u k hk]
        unfold Key.apply
        rw [show (p.key.joint p.n).q = p.gp.q from params.2.2.1]
        exact facts.binds u hu k (params.2.1 ▸ hk)
      rcases hresp with hAgree | hCol
      · right
        by_cases hBig : ∃ j, j < p.gp.tau ∧ ∃ i, i < p.gp.M ∧ ¬ (((leafF p d (intRef p) t.f).Z j i).natAbs ≤ 2 * p.bOuter)
        · refine ⟨c.addr t.outerInput, fun H' link' => ?_⟩
          obtain ⟨tag, coin⟩ := link'.2.2.2.2
          rw [tag, TranscriptF.outerInput, unrestrictedFlag]
          rw [ite_eq_right hno, ite_eq_right hf, ite_eq_left hi, dite_eq_left hBig]
          let iStar := hBig.choose_spec.2.choose
          have hiStar : iStar < p.gp.M := hBig.choose_spec.2.choose_spec.1
          change allRangeBool p.kOut (fun u =>
            decide ((ip p.gp.tau (fun j => (leafF p d (intRef p) t.f).Z j iStar)
              (draw p.outerCoins fit.2.2.2.2 (H' (c.addr t.outerInput)) u)).natAbs ≤ p.bOuter)) = true
          rw [← coin]
          apply (allRangeBool_eq_true_iff _ _).mpr; intro u hu
          have heq : ip p.gp.tau (fun j => (leafF p d (intRef p) t.f).Z j iStar) (t.D u) = t.Z u iStar := by
            rw [hAgree u hu iStar hiStar]
            unfold expectedExt Leaf.mix Split.fold ip leafF FsStatement.anchor Anchor.leaf
            apply sumR_congr_ext; intro j _; rfl
          rw [heq]; exact decide_eq_true (facts.short u hu iStar hiStar)
        · have hSmallZ : ∀ j, j < p.gp.tau → Small p.gp.M (2 * p.bOuter) ((leafF p d (intRef p) t.f).Z j) := by
            intro j hj i hiM
            exact Classical.byContradiction fun hgt => hBig ⟨j, hj, i, hiM, hgt⟩
          by_cases hBad : BadRowF sf p d (intRef p) t.f t.rs t.post
          · have hkilled : p.outerTest hBad.choose t.D := by
              obtain ⟨w, y, row, eq⟩ := hBad.choose_spec.1
              rw [eq, FsStatement.outerTest, allRangeBool_eq_true_iff]
              intro u hu
              have lin := facts.rows u hu _ _ row
              have same : ip p.gp.M w (t.Z u) = ip p.gp.M w (expectedExt p t.f t.D u) :=
                sumR_congr_ext _ _ _ fun i hiM => congrArg (w i * ·) (hAgree u hu i hiM)
              rw [same, expectedExt, Leaf.mix_ip] at lin
              apply decide_eq_true
              rw [Leaf.Instance.ip_swap]
              simp only [ip, FsStatement.errorRow, Int.sub_mul, sumR_sub_ext, Int.sub_eq_zero]
              exact lin
            refine ⟨c.addr t.outerInput, fun H' link' => ?_⟩
            obtain ⟨tag, coin⟩ := link'.2.2.2.2
            rw [tag, TranscriptF.outerInput, unrestrictedFlag]
            have hpts : pointsF (historyF [] t.strategy t.rs) = t.rs := by
              rw [historyF_points]; rfl
            rw [ite_eq_right hno, ite_eq_right hf, ite_eq_left hi, dite_eq_right hBig]
            simp only [hpts, dite_eq_left hBad]
            change p.outerTest hBad.choose (draw p.outerCoins fit.2.2.2.2 (H' (c.addr t.outerInput))) = true
            rw [← coin]
            exact hkilled
          · have hEqRow (w y : Vec) (row : RowF sf p d t.f t.rs t.post w y) (j : Nat) (hj : j < p.gp.tau) :
                ip p.gp.M w ((leafF p d (intRef p) t.f).Z j) = y j :=
              Int.sub_eq_zero.mp (Classical.byContradiction fun ne => hBad ⟨_, ⟨_, _, row, rfl⟩, j, hj, ne⟩)
            by_cases hNz : nonzeroF p.gp.tau (embedMatF sf p d (intRef p) t.f)
            · by_cases hZero : contractF p.gp.tau (embedMatF sf p d (intRef p) t.f) t.b = 0
              · refine ⟨c.addr (.mixer t.f), fun H' link' => ?_⟩
                obtain ⟨tag, coin⟩ := link'.2.2.1
                rw [tag, unrestrictedFlag]
                simp only [ite_eq_left hi, ite_eq_left hNz, ← coin]
                exact decide_eq_true hZero
              · let l := fun i => t.b.1.getD i 0
                let r := fun i => t.b.2.getD i 0
                have hterm (u : Nat → F) :
                    mle (tableF sf p d (intRef p) t.f u) t.rs = terminalF sf p d t.f t.rs t.post u :=
                  terminalF_eq_mle sf p d (intRef p) t.f t.rs t.post facts.len
                    (fun k hk j hj => hEqRow _ _ (.transpose k hk) j hj) u
                have hpass : passes (claimF sf p t.f l r) t.strategy
                    (tableF sf p d (intRef p) t.f l) (tableF sf p d (intRef p) t.f r) t.rs := by
                  rw [passes, hterm l, hterm r]; exact facts.sc
                have hgap : claimF sf p t.f l r -
                    Spliff.inner t.rs.length (tableF sf p d (intRef p) t.f l) (tableF sf p d (intRef p) t.f r) ≠ 0 := by
                  rw [facts.len]
                  have hc := contraction_identityF sf p d (intRef p) t.f t.b
                  grind only
                obtain ⟨x, hx⟩ := round_markF sf p d fit c t.f hi t.b [] t.strategy t.rs _
                  (by simp [facts.len]) _ _ rfl rfl hgap hpass
                exact ⟨x, fun H' link' => hx H' link'.2.2.2.1⟩
            · have hv68 : ((p.anchor d (intRef p) t.f.C).leaf t.f.G t.f.A).checkV6AndPorts = true := by
                rw [Leaf.PerColInstance.checkV6AndPorts, Bool.and_eq_true, allBelow_iff, allBelow_iff]
                constructor
                · intro j hj
                  apply decide_eq_true
                  have lin := hEqRow _ _ .linear j hj
                  rw [FsStatement.ell_eq] at lin
                  change sumR (2 ^ p.m) (fun r => ip p.gp.M (paddedConeLinearOp d p.shared r)
                    ((leafF p d (intRef p) t.f).Z j) +
                    sumR p.gp.K (fun i => coneConstVec d p.shared r * t.f.A j i)) = p.diag t.f j
                  rw [sumR_add_ext, lin]
                  exact Int.sub_add_cancel _ _
                · intro r hr
                  exact allBelow_iff.mpr fun j hj => decide_eq_true (hEqRow _ _ (.publicPort r hr) j hj)
              have hnw := safe60 sf p d (intRef p) params t facts hSmallZ
              have hclr : Cleared60 sf p d (intRef p) t.f.C t.f.G t.f.A :=
                ⟨facts.symm, hv68, hnw, hNz⟩
              refine ⟨c.addr t.gramInput, fun H' link' => ?_⟩
              obtain ⟨tag, coin⟩ := link'.2.1
              rw [tag, TranscriptF.gramInput, unrestrictedFlag]
              rw [ite_eq_right hno, ite_eq_right hf]
              change decide (AllIntegral p t.f.C ∧
                Cleared60 sf p d (intRef p) t.f.C t.f.G (draw p.folds fit.2.1 (H' (c.addr t.gramInput)))) = true
              rw [← coin]
              exact decide_eq_true ⟨hi, hclr⟩
      · left; exact .inl ⟨hi, hCol⟩

open Classical in
noncomputable def ConcreteSplf60Game.unrestrictedBindingProb {W X : Type}
    [Register W] [Register X] [DecidableEq X] {N : Nat} [NeZero N]
    (G : ConcreteSplf60Game F W X sf N) : Rat :=
  winProb G.A (fun _ s => decide (UnrestrictedBinding G.statement (G.output s)))

open Classical in
noncomputable def ConcreteSplf60Game.hitAddr {W X : Type} [Register W] [Register X]
    {N : Nat} [NeZero N] (G : ConcreteSplf60Game F W X sf N) (d : ConeDesc) (s : Basis W X N) : X :=
  if h : HitLocation sf G.statement d G.fit G.codec (G.output s) then h.choose else s.2.1

/-- **Unrestricted `SPLF60` (`P60 = 2^60 - 399`, `Slot8` / `E4`) Adaptive QROM Soundness Theorem**:
    Closes `lean-b.md` Findings `F1`, `F2`, and `F3`:
    Holds for **EVERY** `Q`-query quantum adversary `G` with **NO `ValidSender`**, **NO `KeepsCommitment`**,
    **NO collapsing-game cut**, and **NO unbounded `simulatorProb`**!
    The `¬ ∃ o, Opens C o` branch is completely discharged via two-layer outer/Gram extraction:
    - Every accepting output either triggers `UnrestrictedBinding` (which yields an explicit MSIS
      `Collision` witness of radius `msisRadius60 p`, and is identically `False` on Class I
      `NoRational` commitments!), OR hits `unrestrictedFlag` (bounded by `(Q + 1)^2 * (2 * fullRate60)`
      via Zhandry's compressed-oracle bound). -/
theorem splf60_unrestricted_adaptive_qrom_soundness {W X : Type}
    [Register W] [Register X] [DecidableEq X] {N : Nat} [NeZero N]
    (G : ConcreteSplf60Game F W X sf N) (d : ConeDesc)
    (parsed : decodeCone G.statement.bytes = some d)
    (params : Parameters60 G.statement)
    (bad : FalseStatementUnbounded G.statement d) :
    let Q : Rat := G.A.steps.length
    (∀ s, UnrestrictedBinding G.statement (G.output s) →
      ∃ z, Collision (G.statement.key.joint G.statement.n) G.statement.gp.M (msisRadius60 G.statement) z) ∧
    (∀ s, NoRational G.statement (G.output s).f.C → ¬ UnrestrictedBinding G.statement (G.output s)) ∧
    G.chance ≤ G.unrestrictedBindingProb + (Q + 1) ^ 2 * (2 * fullRate60 sf G.statement) := by
  classical
  intro Q
  refine ⟨fun s hb => unrestrictedBinding_implies_collision G.statement params (G.output s) hb,
    fun s hno => unrestrictedBinding_false_of_noRational G.statement params.2.2.2.2.2.2.1 (G.output s) hno, ?_⟩
  let hitEv : Oracle X N → Basis W X N → Bool := fun H s =>
    unrestrictedFlag sf G.statement d G.fit
      (G.codec.read (ConcreteSplf60Game.hitAddr sf G d s)) (H (ConcreteSplf60Game.hitAddr sf G d s))
  have hComp := zhandry_compressed_oracle_rbr_true_qrom_bound G.A
    (fun x => unrestrictedFlag sf G.statement d G.fit (G.codec.read x))
    (unrestrictedFlag_sparse sf G.statement d G.fit G.codec params bad) (ConcreteSplf60Game.hitAddr sf G d)
  have hUnion : winProb G.A (fun H s =>
      decide (UnrestrictedBinding G.statement (G.output s)) || hitEv H s) ≤
      G.unrestrictedBindingProb + winProb G.A hitEv :=
    event_union G.A (fun _ _ => Bool.or_eq_true_iff.mp)
  refine Rat.le_trans (event_mono G.A ?_) (Rat.le_trans hUnion (Rat.add_le_add_left.mpr hComp))
  intro H s hwin
  apply Bool.or_eq_true_iff.mpr
  rcases unrestricted_measured_path sf G.statement d G.fit G.codec parsed params H (G.output s) hwin with
    hBind | hHit
  · exact .inl (decide_eq_true hBind)
  · right
    simp only [hitEv, ConcreteSplf60Game.hitAddr, hHit, ↓reduceDIte]
    exact hHit.choose_spec H (of_decide_eq_true (Bool.and_eq_true_iff.mp hwin).1)

/-- Corollary directly refuting `lean-b.md` F1's non-openable commitment counterexample
    (`C := fun _ _ => 1` under a key with no short opening): on ANY `Q`-query quantum
    adversary whose outputs lie in `NoRational`, `unrestrictedBindingProb = 0` identically
    and soundness is purely information-theoretic `≤ 2(Q + 1)^2 * fullRate60`! -/
theorem splf60_no_rational_opening_pure_statistical {W X : Type}
    [Register W] [Register X] [DecidableEq X] {N : Nat} [NeZero N]
    (G : ConcreteSplf60Game F W X sf N) (d : ConeDesc)
    (parsed : decodeCone G.statement.bytes = some d)
    (params : Parameters60 G.statement)
    (bad : FalseStatementUnbounded G.statement d)
    (noOpen : ∀ s, NoRational G.statement (G.output s).f.C) :
    let Q : Rat := G.A.steps.length
    G.unrestrictedBindingProb = 0 ∧
    G.chance ≤ (Q + 1) ^ 2 * (2 * fullRate60 sf G.statement) := by
  classical
  have hMain := splf60_unrestricted_adaptive_qrom_soundness sf G d parsed params bad
  have hZero : G.unrestrictedBindingProb = 0 := by
    unfold ConcreteSplf60Game.unrestrictedBindingProb winProb normSqOn
    have hf (s : Basis W X N) : decide (UnrestrictedBinding G.statement (G.output s)) = false :=
      Bool.eq_false_iff.mpr (fun h => hMain.2.1 s (noOpen s) (of_decide_eq_true h))
    simp only [hf, Bool.false_eq_true, ↓reduceIte, rsum_const, Rat.mul_zero, avg_const Quantum.opos]
  refine ⟨hZero, ?_⟩
  simpa only [hZero, Rat.zero_add] using hMain.2.2

/-- **Collapsing-Game `SPLF60` (`Slot8` / `E4`) Adaptive QROM Soundness Theorem**:
    Direct `SPLF60` upgrade of `spliff_bona_fide_adaptive_qrom_soundness` for any
    `UnruhCollapsingGame` (requires NO `ValidSender` either!). -/
theorem splf60_collapsing_adaptive_qrom_soundness {W X : Type} {D : Nat}
    [Register W] [Register X] [DecidableEq X] {N : Nat} [NeZero N] [NeZero D]
    (p : FsStatement) (d : ConeDesc) (parsed : decodeCone p.bytes = some d)
    (params : Parameters60 p) (bad : FalseStatementUnbounded p d)
    (c : CodecF F X) (fit : FitsF sf p N)
    (U : UnruhCollapsingGame W X N D) (out : Basis W X N → TranscriptF F) :
    let real : ConcreteSplf60Game F W X sf N := ⟨p, fit, c, U.A, out⟩
    let measured : ConcreteSplf60Game F (Fin D × W) X sf N := ⟨p, fit, c, U.measured, fun s => out (forget s)⟩
    let Q : Rat := U.A.steps.length
    real.chance ≤ U.collapsingAdv real.win +
      (measured.unrestrictedBindingProb + (Q + 1) ^ 2 * (2 * fullRate60 sf p)) := by
  intro real measured Q
  have h1 := (U.shift real.win).1
  have h2 := (splf60_unrestricted_adaptive_qrom_soundness sf measured d parsed params bad).2.2
  rw [show measured.A.steps.length = U.A.steps.length from U.same_queries] at h2
  exact Rat.le_trans h1 (Rat.add_le_add_left.mpr h2)

end Protocol

/-! ### Explicit Concrete Instantiations & Kernel-Checked `Q = 2^64` Security Certificates -/

/-- Specialized Unrestricted `SPLF60` Adaptive QROM Soundness for **degree-8 `Slot8` (`|Slot8| = P60^8`)**. -/
theorem splf60_slot8_unrestricted_adaptive_qrom_soundness {W X : Type}
    [Register W] [Register X] [DecidableEq X] {N : Nat} [NeZero N]
    (G : ConcreteSplf60Game Slot.E W X slot8Field N) (d : ConeDesc)
    (parsed : decodeCone G.statement.bytes = some d)
    (params : Parameters60 G.statement)
    (bad : FalseStatementUnbounded G.statement d) :
    let Q : Rat := G.A.steps.length
    G.chance ≤ G.unrestrictedBindingProb + (Q + 1) ^ 2 * (2 * fullRate60 slot8Field G.statement) :=
  (splf60_unrestricted_adaptive_qrom_soundness slot8Field G d parsed params bad).2.2

/-- Specialized Unrestricted `SPLF60` Adaptive QROM Soundness for **degree-4 `E4` (`|E4| = P60^4`)**. -/
theorem splf60_e4_unrestricted_adaptive_qrom_soundness {W X : Type}
    [Register W] [Register X] [DecidableEq X] {N : Nat} [NeZero N]
    (G : ConcreteSplf60Game Slot.E4 W X e4Field N) (d : ConeDesc)
    (parsed : decodeCone G.statement.bytes = some d)
    (params : Parameters60 G.statement)
    (bad : FalseStatementUnbounded G.statement d) :
    let Q : Rat := G.A.steps.length
    G.chance ≤ G.unrestrictedBindingProb + (Q + 1) ^ 2 * (2 * fullRate60 e4Field G.statement) :=
  (splf60_unrestricted_adaptive_qrom_soundness e4Field G d parsed params bad).2.2

section NumericCerts
set_option exponentiation.threshold 2048
set_option maxRecDepth 16384

private theorem scRate60_lt_twoNeg {F : Type} [Lean.Grind.CommRing F] [DecidableEq F] [Domain F]
    (sf : Splf60Field F) (L factor exp : Nat) (hL : sf.coins.length = L)
    (h : (factor * 3) * 2 ^ exp < 1 * L) :
    ((factor : Nat) : Frac) * scRate60 sf < Frac.twoNeg exp := by
  rw [Frac.lt_def]
  change (factor * 3) * 2 ^ exp < 1 * (1 * sf.coins.length)
  rw [Nat.one_mul, hL]
  exact h

/-- **Kernel-Checked `Q = 2^64` `Slot8` Sumcheck/Mixer Loss `< 2^{-348} << 2^{-128}`**:
    Directly resolves `lean-b.md` Finding `F2`: whereas legacy `Fp3` (`p = 2^61 - 1`) broke
    above `Q = 2^26.2`, `SPLF60` `Slot8` (`|Slot8| = P60^8 ≈ 2^480`) keeps the quadratic
    compressed-oracle sumcheck loss below `2^{-348}` (more than 220 bits better than `2^{-128}`!)
    even at **`Q = 2^64` quantum random-oracle queries**! -/
theorem splf60_slot8_q64_sumcheck_tail_lt_2neg348 :
    let Q : Nat := 2 ^ 64
    let scLoss : Frac := ((2 * (Q + 1) * (Q + 1) : Nat) : Frac) * scRate60 slot8Field
    scLoss < Frac.twoNeg 348 ∧ scLoss < Frac.twoNeg 128 := by
  have h1 : (2 * (Spliff.PaperProofs.fastPowNat 2 7 64 + 1) *
      (Spliff.PaperProofs.fastPowNat 2 7 64 + 1) * 3) * Spliff.PaperProofs.fastPowNat 2 9 348 <
      1 * Spliff.PaperProofs.fastPowNat P60 4 8 := by decide +kernel
  have h2 : (2 * (Spliff.PaperProofs.fastPowNat 2 7 64 + 1) *
      (Spliff.PaperProofs.fastPowNat 2 7 64 + 1) * 3) * Spliff.PaperProofs.fastPowNat 2 8 128 <
      1 * Spliff.PaperProofs.fastPowNat P60 4 8 := by decide +kernel
  rw [Spliff.PaperProofs.fastPowNat_eq 2 7 64 (by decide),
      Spliff.PaperProofs.fastPowNat_eq 2 9 348 (by decide),
      Spliff.PaperProofs.fastPowNat_eq P60 4 8 (by decide)] at h1
  rw [Spliff.PaperProofs.fastPowNat_eq 2 7 64 (by decide),
      Spliff.PaperProofs.fastPowNat_eq 2 8 128 (by decide),
      Spliff.PaperProofs.fastPowNat_eq P60 4 8 (by decide)] at h2
  exact ⟨scRate60_lt_twoNeg slot8Field (P60 ^ 8) _ 348 slot8Coins_spec.2 h1,
    scRate60_lt_twoNeg slot8Field (P60 ^ 8) _ 128 slot8Coins_spec.2 h2⟩

/-- **Kernel-Checked `Q = 2^54` `E4` Sumcheck/Mixer Loss `< 2^{-128}`** (`|E4| = P60^4 ≈ 2^240`). -/
theorem splf60_e4_q54_sumcheck_tail_lt_2neg128 :
    let Q : Nat := 2 ^ 54
    let scLoss : Frac := ((2 * (Q + 1) * (Q + 1) : Nat) : Frac) * scRate60 e4Field
    scLoss < Frac.twoNeg 128 := by
  have h1 : (2 * (Spliff.PaperProofs.fastPowNat 2 6 54 + 1) *
      (Spliff.PaperProofs.fastPowNat 2 6 54 + 1) * 3) * Spliff.PaperProofs.fastPowNat 2 8 128 <
      1 * Spliff.PaperProofs.fastPowNat P60 3 4 := by decide +kernel
  rw [Spliff.PaperProofs.fastPowNat_eq 2 6 54 (by decide),
      Spliff.PaperProofs.fastPowNat_eq 2 8 128 (by decide),
      Spliff.PaperProofs.fastPowNat_eq P60 3 4 (by decide)] at h1
  exact scRate60_lt_twoNeg e4Field (P60 ^ 4) _ 128 e4Coins_spec.2 h1

/-- **Kernel-Checked `Q = 2^64` `SPLF60` (`Slot8`) Tail, Projection & Full QROM Rate `< 2^{-128}`**:
    At **`Q = 2^64` quantum random-oracle queries**, certifies all four components of `fullRate60`
    simultaneously under `2 * (Q + 1)^2 * r < 2^{-128}`:
    1. `Slot8` sumcheck/mixer loss `< 2^{-348} < 2^{-128}`,
    2. `Bin_1` projection clearing loss at `K = 1024, R = 280` (and `R = 1024`) `< 2^{-128}`,
    3. Outer `{0, 1}` extraction/tail loss at `kOut = 260` `< 2^{-128}`,
    4. Gram fold loss at `B_α = 127` (`|S| = 255`), `τ = 33` `< 2^{-128}`. -/
theorem splf60_slot8_q64_full_qrom_loss_lt_2neg128 :
    let Q : Nat := 2 ^ 64
    let factor : Frac := ((2 * (Q + 1) * (Q + 1) : Nat) : Frac)
    factor * scRate60 slot8Field < Frac.twoNeg 128 ∧
    factor * Frac.ofDiv 1024 (2 ^ 280) < Frac.twoNeg 128 ∧
    factor * Frac.twoNeg 260 < Frac.twoNeg 128 ∧
    factor * epsGramExact 255 33 < Frac.twoNeg 128 := by
  refine ⟨splf60_slot8_q64_sumcheck_tail_lt_2neg348.2, ?_, ?_, ?_⟩
  · have h : (2 * (Spliff.PaperProofs.fastPowNat 2 7 64 + 1) *
        (Spliff.PaperProofs.fastPowNat 2 7 64 + 1) * 1024) * Spliff.PaperProofs.fastPowNat 2 8 128 <
        1 * (1 * Spliff.PaperProofs.fastPowNat 2 9 280) := by decide +kernel
    rw [Spliff.PaperProofs.fastPowNat_eq 2 7 64 (by decide),
        Spliff.PaperProofs.fastPowNat_eq 2 8 128 (by decide),
        Spliff.PaperProofs.fastPowNat_eq 2 9 280 (by decide)] at h
    have hpos : 0 < 2 ^ 280 := Nat.pow_pos (by decide)
    simp only [Frac.ofDiv, hpos, ↓reduceDIte, Frac.lt_def, Frac.twoNeg]
    exact h
  · have h : (2 * (Spliff.PaperProofs.fastPowNat 2 7 64 + 1) *
        (Spliff.PaperProofs.fastPowNat 2 7 64 + 1) * 1) * Spliff.PaperProofs.fastPowNat 2 8 128 <
        1 * (1 * Spliff.PaperProofs.fastPowNat 2 9 260) := by decide +kernel
    rw [Spliff.PaperProofs.fastPowNat_eq 2 7 64 (by decide),
        Spliff.PaperProofs.fastPowNat_eq 2 8 128 (by decide),
        Spliff.PaperProofs.fastPowNat_eq 2 9 260 (by decide)] at h
    exact h
  · have h : (2 * (Spliff.PaperProofs.fastPowNat 2 7 64 + 1) *
        (Spliff.PaperProofs.fastPowNat 2 7 64 + 1) *
        ((255 - 1) + 2 * 255 * (Spliff.PaperProofs.fastPowNat 255 6 33 - 1))) *
        Spliff.PaperProofs.fastPowNat 2 8 128 <
        1 * (1 * ((255 - 1) * Spliff.PaperProofs.fastPowNat 255 7 66)) := by decide +kernel
    rw [Spliff.PaperProofs.fastPowNat_eq 2 7 64 (by decide),
        Spliff.PaperProofs.fastPowNat_eq 2 8 128 (by decide),
        Spliff.PaperProofs.fastPowNat_eq 255 6 33 (by decide),
        Spliff.PaperProofs.fastPowNat_eq 255 7 66 (by decide)] at h
    have hpos : 0 < (255 - 1) * 255 ^ (2 * 33) := Nat.mul_pos (by decide) (Nat.pow_pos (by decide))
    simp only [epsGramExact, Frac.ofDiv, hpos, ↓reduceDIte, Frac.lt_def, Frac.twoNeg]
    exact h

/-- **Kernel-Checked `SPLF60` `Q = 2^64` `Rat` Evaluation for `fullRate60`**:
    Connects the exact `Rat` expression `((Q : Rat) + 1)^2 * (2 * fullRate60 slot8Field p) < 1 / 2^128`
    directly to `splf60_slot8_unrestricted_adaptive_qrom_soundness`! -/
theorem splf60_slot8_q64_rat_bound_lt_2neg128 (p : FsStatement)
    (hK : p.gp.K = 1024) (hR : p.gp.nProj = 280)
    (hB : p.gp.bAlpha.toNat = 127) (hTau : p.gp.tau = 33) (hOut : p.kOut = 260) :
    (((2 ^ 64 : Nat) : Rat) + 1) ^ 2 * (2 * fullRate60 slot8Field p) <
      value (Frac.twoNeg 128) := by
  have hlt (a b : Frac) (h : a < b) : value a < value b := by
    have ha := Rat.natCast_pos.mpr a.pos
    have hb := Rat.natCast_pos.mpr b.pos
    apply Rat.lt_of_mul_lt_mul_right _ (Rat.le_of_lt (Rat.mul_pos ha hb))
    unfold value
    rw [← Rat.mul_assoc, Rat.div_mul_cancel (Rat.ne_of_gt ha),
      Rat.mul_comm (a.den : Rat), ← Rat.mul_assoc, Rat.div_mul_cancel (Rat.ne_of_gt hb),
      ← Rat.natCast_mul, ← Rat.natCast_mul]
    exact Rat.natCast_lt_natCast.mpr h
  have hfac (r : Frac) :
      (((2 ^ 64 : Nat) : Rat) + 1) ^ 2 * (2 * value r) =
      value ((((2 * (2 ^ 64 + 1) * (2 ^ 64 + 1) : Nat) : Frac) * r)) := by
    unfold value
    change (((2 ^ 64 : Nat) : Rat) + 1) ^ 2 * (2 * ((r.num : Rat) / (r.den : Rat))) =
      (((2 * (2 ^ 64 + 1) * (2 ^ 64 + 1) * r.num : Nat) : Rat) / ((1 * r.den : Nat) : Rat))
    rw [Nat.one_mul, Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_add,
      Rat.natCast_ofNat, Rat.natCast_ofNat, Rat.pow_succ, Rat.pow_one, Rat.div_def, Rat.div_def]
    grind only
  obtain ⟨hSc, hBin, hOutB, hGram⟩ := splf60_slot8_q64_full_qrom_loss_lt_2neg128
  have h1 : (((2 ^ 64 : Nat) : Rat) + 1) ^ 2 * (2 * value (scRate60 slot8Field)) < value (Frac.twoNeg 128) := by
    rw [hfac]; exact hlt _ _ hSc
  have h2 : (((2 ^ 64 : Nat) : Rat) + 1) ^ 2 * (2 * value (binRate60 p)) < value (Frac.twoNeg 128) := by
    have hbEq : value (binRate60 p) = value (Frac.ofDiv 1024 (2 ^ 280)) := by
      have hpos : 0 < 2 ^ 280 := Nat.pow_pos (by decide)
      unfold value binRate60 Frac.ofDiv
      simp only [hpos, ↓reduceDIte]
      change (p.gp.K : Rat) / ((2 ^ p.gp.nProj : Nat) : Rat) = (1024 : Rat) / ((2 ^ 280 : Nat) : Rat)
      rw [hK, hR]
      rfl
    rw [hbEq, hfac]; exact hlt _ _ hBin
  have h3 : (((2 ^ 64 : Nat) : Rat) + 1) ^ 2 * (2 * value (Frac.twoNeg p.kOut)) < value (Frac.twoNeg 128) := by
    rw [hOut, hfac]; exact hlt _ _ hOutB
  have h4 : (((2 ^ 64 : Nat) : Rat) + 1) ^ 2 * (2 * value p.gramRate) < value (Frac.twoNeg 128) := by
    have hgEq : p.gramRate = epsGramExact 255 33 := by
      unfold FsStatement.gramRate; rw [hB, hTau]
    rw [hgEq, hfac]; exact hlt _ _ hGram
  have hMulMax (a b : Rat)
      (ha : (((2 ^ 64 : Nat) : Rat) + 1) ^ 2 * (2 * a) < value (Frac.twoNeg 128))
      (hb : (((2 ^ 64 : Nat) : Rat) + 1) ^ 2 * (2 * b) < value (Frac.twoNeg 128)) :
      (((2 ^ 64 : Nat) : Rat) + 1) ^ 2 * (2 * Anchor.larger a b) < value (Frac.twoNeg 128) := by
    unfold Anchor.larger; split <;> assumption
  exact hMulMax _ _ h2 (hMulMax _ _ h4 (hMulMax _ _ h1 h3))

end NumericCerts

end Splf60

end Spliff.AdaptiveQrom

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.AdaptiveQrom.spliff_bona_fide_adaptive_qrom_soundness
  Spliff.AdaptiveQrom.two_sided_rotation_linear_loss_bound
  Spliff.AdaptiveQrom.OneHot.selected_columns
  Spliff.AdaptiveQrom.chen_sparse_onehot_hash_collapsing_interface
  Spliff.AdaptiveQrom.Splf60.e4Coins_spec
  Spliff.AdaptiveQrom.Splf60.slot8Coins_spec
  Spliff.AdaptiveQrom.Splf60.binary_exclusive_mat_count_le
  Spliff.AdaptiveQrom.Splf60.alphabet_unique_mat_count_le
  Spliff.AdaptiveQrom.Splf60.unrestrictedBinding_implies_collision
  Spliff.AdaptiveQrom.Splf60.unrestrictedBinding_false_of_noRational
  Spliff.AdaptiveQrom.Splf60.unrestrictedFlag_sparse
  Spliff.AdaptiveQrom.Splf60.unrestricted_measured_path
  Spliff.AdaptiveQrom.Splf60.splf60_unrestricted_adaptive_qrom_soundness
  Spliff.AdaptiveQrom.Splf60.splf60_no_rational_opening_pure_statistical
  Spliff.AdaptiveQrom.Splf60.splf60_collapsing_adaptive_qrom_soundness
  Spliff.AdaptiveQrom.Splf60.splf60_slot8_unrestricted_adaptive_qrom_soundness
  Spliff.AdaptiveQrom.Splf60.splf60_e4_unrestricted_adaptive_qrom_soundness
  Spliff.AdaptiveQrom.Splf60.splf60_slot8_q64_sumcheck_tail_lt_2neg348
  Spliff.AdaptiveQrom.Splf60.splf60_e4_q54_sumcheck_tail_lt_2neg128
  Spliff.AdaptiveQrom.Splf60.splf60_slot8_q64_full_qrom_loss_lt_2neg128
  Spliff.AdaptiveQrom.Splf60.splf60_slot8_q64_rat_bound_lt_2neg128
