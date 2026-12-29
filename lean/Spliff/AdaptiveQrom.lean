import PositiveConeGram.Reduction
import Spliff.LeafSumcheck

/-!
Finite public coins, state restoration and a conditional quantum reduction.

The classical experiment is a tree of uniform draws. Equal values can occur
on different elementary outcomes (the two zero encodings in Bin1). A tape
has weight the reciprocal product of the branching factors along that tape.
The quantum experiment uses exact rational coordinates in a real basis.

The concrete game tracks discrepancies under canonical openings. It gives
an upper bound by allowing arbitrary authenticated changes of subcube data
that preserve the claim gap. The leaf verifier embeds directly. For outer
hops the field hypothesis matters. The existing OuterCascade.Hop uses
Fin Q36, so its native challenges require a separate field reduction before
using the Fp3 rate here. The game with fresh = true includes the random
bilinear mixer. With fresh = false, faithful mixing is a condition.

The quantum result is a finite transition lemma, conditional on Local.
The last theorem displays the verification, switching, collapsing and
single-fork assumptions explicitly. It does not construct those reductions.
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
def gramRate (a : Anchor) := epsGram (2*a.B+1) a.gp.tau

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
    Frac.ofDiv 1 (n^t) ≤ epsGram n t := by
  have ht : 0 < n^t := Nat.pow_pos (by omega)
  have hd := Nat.mul_pos (show 0 < n-1 by omega) ht
  have step : Frac.ofDiv 1 (n^t) ≤ Frac.ofDiv (2*n) ((n-1)*n^t) := by
    simp only [Frac.ofDiv, ht, hd, ↓reduceDIte, Frac.le_def, Nat.one_mul]
    exact Nat.mul_le_mul_right _ (by omega)
  apply Frac.le_trans step
  unfold epsGram
  -- The second term is nonnegative.
  exact add_right _ _
where
  add_right (x y : Frac) : x ≤ x + y := by
    show x.num * (x.den*y.den) ≤ (x.num*y.den+y.num*x.den)*x.den
    rw [Nat.mul_comm x.den y.den, ← Nat.mul_assoc]
    exact Nat.mul_le_mul_right _ (Nat.le_add_right _ _)

theorem gram_bound (a : Anchor) (hB : 0 < a.B) (ht : 1 ≤ a.gp.tau)
    (G : Mat) (sym : IsSymm a.gp.K G) (bad : a.Invalid G) :
    (a.alphas.filter fun A => a.linearOK G A && gramZeroBool a.gp.K a.gp.tau (a.D G) A).length
      * a.gramRate.den ≤ a.gramRate.num * a.alphas.length := by
  let S := box a.B
  have size : S.length = 2*a.B+1 := by simp [S,box]
  have hn : 2 ≤ S.length := by omega
  have pos : 0 < S.length^(a.gp.K*a.gp.tau) := Nat.pow_pos (by omega)
  have rate : a.gramRate = epsGram S.length a.gp.tau := by rw [size]; rfl
  rw [rate, alphas, matrix_size]
  rcases a.discrepancy G bad with nz | nz
  · have sd : IsSymm a.gp.K (a.D G) := by
      intro i j hi hj
      unfold D
      rw [Leaf.Instance.ip_swap _ (a.V i), sym i j hi hj]
    have bound := (gram_zero_prob_theorem_2_1 S (box_nd _) hn _ _ ht _ sd nz).2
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

/-- The leaf obtained from the pinned columns. In the Gram leg the port
checks are separate, so the leaf here has no additional public rows. -/
def leaf (a : Anchor) (G A : Mat) : Leaf.PerColInstance where
  M := a.gp.M
  K := a.gp.K
  τ := a.gp.tau
  m := a.m
  nPub := 0
  L := a.L
  c_col := a.offset
  L_pub := fun _ _ => 0
  pubTarget := fun _ _ => 0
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

open Classical in
/-- This check restricts the experiment to the no-wrap and opening
consistency event. In the short schedule the mixer must also preserve
nonzero residuals. In the long schedule the mixer is priced separately. -/
noncomputable def foldStep (a : Anchor) (fresh : Bool) (m : Message) (A : Mat) : Residual :=
  let E := a.foldedField m.G A
  if a.integral ∧ IsSymm a.gp.K m.G ∧ a.linearOK m.G A ∧ a.NoWrap m.G A then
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
  a.integral → ∃ i, i < a.gp.K ∧ ∃ r, r < 2^a.m ∧ ¬ (a.V i r = 0 ∨ a.V i r = 1)

private theorem fold_escape (a : Anchor) (fresh : Bool) (m : Message) (A : Mat)
    (h : (a.foldStep fresh m A).doom a.gp.tau = false) :
    IsSymm a.gp.K m.G ∧
    (a.linearOK m.G A && gramZeroBool a.gp.K a.gp.tau (a.D m.G) A) = true := by
  classical
  simp only [foldStep] at h
  split at h
  next hv =>
    refine ⟨hv.2.1, Bool.and_eq_true_iff.mpr ⟨hv.2.2.1,?_⟩⟩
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
        · refine Nat.le_trans (Nat.mul_le_mul_right _ (filter_mono _ ?_))
            (a.gram_bound hB ht m.G sym (.inl (bad hi)))
          intro A h
          rw [step, ite_eq_left hi, Bool.not_eq_true'] at h
          exact (a.fold_escape fresh m A h).2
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
    have linear := a.v6_linear msg.G A v6
    have folded : a.foldStep true msg A = .folded (a.foldedField msg.G A) := by
      simp only [foldStep,integers,sym,linear,nw,and_self,↓reduceIte]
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


/-! Finite real amplitudes represented by rationals. The index includes
both the database and the adversary's workspace. -/

namespace Quantum

abbrev Wave (Ω : Type) := Ω → Rat

def mass (l : List α) (f : Wave α) := (l.map fun x => f x * f x).sum
def mark (b : α → Bool) (f : Wave α) : Wave α := fun x => if b x then f x else 0
def combine (xs : List β) (f : β → Wave α) : Wave α := fun y => (xs.map fun x => f x y).sum

private theorem sq (x : Rat) : 0 ≤ x * x := by
  rcases Rat.nonneg_total x with h | h
  · exact Rat.mul_nonneg h h
  · simpa only [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg] using Rat.mul_nonneg h h

theorem mark_le (l : List α) (b : α → Bool) (f : Wave α) :
    mass l (mark b f) ≤ mass l f := by
  apply rsum_le
  intro x _
  cases h : b x
  · simpa only [mark,h,Bool.false_eq_true,↓reduceIte,Rat.zero_mul] using sq (f x)
  · exact (show _ from by simp only [mark,h,↓reduceIte]; exact Rat.le_refl)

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

private theorem combine_cap (l : List α) (xs : List β) (f : β → Wave α)
    (e : Rat) (h : ∀ x ∈ xs, mass l (f x) ≤ e) :
    mass l (combine xs f) ≤ (xs.length : Rat)^2 * e := by
  refine Rat.le_trans (rsum_le l _ _ (fun y _ => cauchy xs (fun x => f x y))) ?_
  rw [rsum_mul, swap l xs (fun y x => f x y * f x y)]
  have bd := rsum_le xs (fun x => mass l (f x)) (fun _ => e) h
  rw [rsum_const] at bd
  rw [Rat.pow_succ, Rat.pow_one, Rat.mul_assoc]
  exact Rat.mul_le_mul_of_nonneg_left bd Rat.natCast_nonneg

def dot (l : List α) (f g : Wave α) := (l.map fun y => f y * g y).sum

private theorem pythagoras (l : List α) (f g : Wave α) (h : dot l f g = 0) :
    mass l (fun y => f y + g y) = mass l f + mass l g := by
  have eq (y : α) : (f y+g y)*(f y+g y) =
      (f y*f y+g y*g y) + 2*(f y*g y) := by grind only
  unfold dot at h
  simp only [mass, eq, rsum_add, rsum_mul, h, Rat.mul_zero, Rat.add_zero]

private theorem dot_combine (l : List α) (xs : List β) (f : Wave α) (g : β → Wave α) :
    dot l f (combine xs g) = (xs.map fun x => dot l f (g x)).sum := by
  unfold dot combine
  simp only [← rsum_mul]
  exact swap l xs (fun y x => f y * g x y)

private theorem orth_sum (l : List α) (xs : List β) (nd : xs.Nodup) (f : β → Wave α)
    (orth : ∀ x y, x ≠ y → dot l (f x) (f y) = 0) :
    mass l (combine xs f) = (xs.map fun x => mass l (f x)).sum := by
  induction xs with
  | nil => simp only [mass,combine,List.map_nil,List.sum_nil,Rat.mul_zero,rsum_const]
  | cons x xs ih =>
    obtain ⟨n,nd'⟩ := List.nodup_cons.mp nd
    have h : dot l (f x) (combine xs f) = 0 := by
      rw [dot_combine, List.map_congr_left (g := fun _ => (0:Rat))
        (fun y hy => orth x y (fun eq => n (eq ▸ hy))), rsum_const, Rat.mul_zero]
    rw [List.map_cons, List.sum_cons, ← ih nd', ← pythagoras l _ _ h]
    rfl

private theorem scale_mass (l : List α) (c : Rat) (f : Wave α) :
    mass l (fun y => c*f y) = (c*c) * mass l f := by
  unfold mass
  rw [← rsum_mul]
  apply congrArg List.sum
  exact List.map_congr_left fun _ _ => by grind only

private theorem scale_dot (l : List α) (c d : Rat) (f g : Wave α) (h : dot l f g = 0) :
    dot l (fun y => c*f y) (fun y => d*g y) = 0 := by
  have eq (y : α) : c*f y*(d*g y) = (c*d)*(f y*g y) := by grind only
  unfold dot at *
  simp only [eq, rsum_mul, h, Rat.mul_zero]


abbrev Address (P : RBRProtocol) := P.Trace × P.Msg
abbrev Database (P : RBRProtocol) := Address P → Option P.Ch

def hit (a : Address P) (v : Option P.Ch) : Bool :=
  match v with
  | none => false
  | some z => decide (a.1.length < P.r) && P.doomed a.1 && P.escape a.1 a.2 z

open Classical in
noncomputable def flagged (db : α → Database P) (x : α) : Bool :=
  decide (∃ a, hit a (db x a) = true)

def act (l : List α) (k : α → Wave α) (ψ : Wave α) :=
  combine l fun x y => ψ x * k x y

def Orthogonal (l : List α) (k : α → Wave α) : Prop :=
  ∀ ψ, mass l (act l k ψ) = mass l ψ

structure Query (P : RBRProtocol) (Ω : Type) where
  work : Ω → Wave Ω
  ask : Ω → Address P
  col : Ω → Wave Ω

variable {db : α → Database P} {l : List α} {allowed : Nat → Prop}

noncomputable def leak (db : α → Database P) (q : Query P α) (x : α) : Wave α :=
  fun y => if flagged db x then 0 else mark (flagged db) (q.col x) y

/-- Per-basis sampling on the addressed cell, and no change elsewhere.
The final line is an additional coherence condition on projected columns.
Ordinary unitarity alone does not imply it. A fresh write retaining the
input label in a private register has disjoint projected supports. -/
def Local (l : List α) (db : α → Database P) (allowed : Nat → Prop)
    (q : Query P α) : Prop :=
  Orthogonal l q.work ∧ Orthogonal l q.col ∧
  (∀ ψ, act l q.work (mark (flagged db) ψ) = mark (flagged db) (act l q.work ψ)) ∧
  (∀ x y, q.col x y ≠ 0 → ∀ a, a ≠ q.ask x → db y a = db x a) ∧
  (∀ x, flagged db x = false →
    let a := q.ask x
    a.1.length < P.r → P.Doomed a.1 →
      allowed a.1.length ∧
      mass l (mark (fun y => hit a (db y a)) (q.col x)) ≤
        avg (P.coins a.1.length) (fun z => bit (P.escape a.1 a.2 z))) ∧
  (∀ x y, x ≠ y → dot l (leak db q x) (leak db q y) = 0)

/-- A sufficient structural condition for the projected orthogonality
in Local. On newly flagged outputs the input label can be read back.
The requirement is only on transitions across the two subspaces. -/
theorem retained_label (l : List α) (db : α → Database P) (q : Query P α)
    (read : α → α)
    (kept : ∀ x y, flagged db x = false → flagged db y = true →
      q.col x y ≠ 0 → read y = x) :
    ∀ x y, x ≠ y → dot l (leak db q x) (leak db q y) = 0 := by
  have label (x z : α) (nz : leak db q x z ≠ 0) : read z = x := by
    cases hx : flagged db x <;> cases hz : flagged db z <;>
      simp [leak,mark,hx,hz] at nz
    exact kept x z hx hz nz
  intro x y ne
  have disjoint (z : α) : leak db q x z * leak db q y z = 0 := by
    by_cases h : leak db q x z = 0
    · rw [h,Rat.zero_mul]
    by_cases h' : leak db q y z = 0
    · rw [h',Rat.mul_zero]
    exact False.elim (ne ((label x z h).symm.trans (label y z h')))
  simp only [dot, disjoint, rsum_const, Rat.mul_zero]

theorem basis_escape (s : P.Sound) (e : Rat) (he : 0 ≤ e)
    (cap : ∀ i, i < P.r → allowed i → P.eps i ≤ e) (q : Query P α)
    (ok : Local l db allowed q) (x : α) : mass l (leak db q x) ≤ e := by
  classical
  obtain ⟨_,_,_,change,sample,_⟩ := ok
  by_cases zero : ∀ y, leak db q x y = 0
  · simp only [mass,zero,rsum_const,Rat.mul_zero]
    exact he
  have cause (y : α) (hy : leak db q x y ≠ 0) :
      flagged db x = false ∧ hit (q.ask x) (db y (q.ask x)) = true := by
    have fx : flagged db x = false := by
      cases h : flagged db x
      · rfl
      · simp [leak,h] at hy
    have fy : flagged db y = true := by
      cases h : flagged db y
      · simp [leak,mark,h] at hy
      · rfl
    have non : q.col x y ≠ 0 := by simpa [leak,fx,mark,fy] using hy
    obtain ⟨a,ha⟩ := of_decide_eq_true fy
    refine ⟨fx,?_⟩
    by_cases same : a = q.ask x
    · exact same ▸ ha
    rw [change x y non a same] at ha
    have : flagged db x = true := decide_eq_true ⟨a,ha⟩
    rw [fx] at this
    contradiction
  obtain ⟨y,hy⟩ := Classical.not_forall.mp zero
  obtain ⟨fx,hcell⟩ := cause y hy
  let a := q.ask x
  have valid : a.1.length < P.r ∧ P.Doomed a.1 := by
    change hit a (db y a) = true at hcell
    cases h : db y a with
    | none => rw [h] at hcell; contradiction
    | some z =>
      rw [h] at hcell
      obtain ⟨h1,h2⟩ := Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp hcell).1
      exact ⟨of_decide_eq_true h1,h2⟩
  obtain ⟨eligible,bnd⟩ := sample x fx valid.1 valid.2
  refine Rat.le_trans ?_ (Rat.le_trans bnd (Rat.le_trans ?_ (cap _ valid.1 eligible)))
  · apply rsum_le
    intro z _
    by_cases hz : leak db q x z = 0
    · rw [hz,Rat.zero_mul]; exact sq _
    · have fz : flagged db z = true := decide_eq_true ⟨_,(cause z hz).2⟩
      simp only [leak,fx,mark,fz,(cause z hz).2,↓reduceIte,Bool.false_eq_true]
      exact Rat.le_refl
  · rw [avg, indicator_sum, RBRProtocol.eps, Rat.div_def, Rat.div_def]
    exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr (s.sparse a.1 a.2 valid.1 valid.2))
      (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.natCast_pos.mpr (P.positive _ valid.1))))

theorem coherent_escape (nd : l.Nodup) (s : P.Sound) (e : Rat) (he : 0 ≤ e)
    (cap : ∀ i, i < P.r → allowed i → P.eps i ≤ e) (q : Query P α)
    (ok : Local l db allowed q) (ψ : Wave α) (norm : mass l ψ ≤ 1) :
    mass l (act l (leak db q) ψ) ≤ e := by
  have orth := ok.2.2.2.2.2
  unfold act
  rw [orth_sum l l nd _ (fun x y ne => scale_dot l (ψ x) (ψ y) _ _ (orth x y ne))]
  have lim := Rat.mul_le_mul_of_nonneg_left norm he
  rw [Rat.mul_one] at lim
  refine Rat.le_trans ?_ lim
  rw [mass, ← rsum_mul]
  apply rsum_le
  intro x _
  rw [scale_mass, Rat.mul_comm]
  exact Rat.mul_le_mul_of_nonneg_right (basis_escape s e he cap q ok x) (sq _)


def turn (l : List α) (q : Query P α) (ψ : Wave α) := act l q.col (act l q.work ψ)

/-- Reverse chronological order, with the most recent query at the head. -/
def run (l : List α) (ψ : Wave α) : List (Query P α) → Wave α
  | [] => ψ
  | q::qs => turn l q (run l ψ qs)

private theorem act_add (l : List α) (k : α → Wave α) (u v : Wave α) :
    act l k (fun x => u x + v x) = fun y => act l k u y + act l k v y := by
  funext y
  simp only [act, combine, Rat.add_mul, rsum_add]

private theorem act_zero (l : List α) (k : α → Wave α) :
    act l k (fun _ => 0) = fun _ => 0 := by
  funext y
  simp only [act,combine,Rat.zero_mul,rsum_const,Rat.mul_zero]

private theorem propagate (l : List α) (q : Query P α) (b : α → Bool)
    (xs : List (Wave α)) :
    mark b (turn l q (combine xs id)) =
      combine (xs.map fun v => mark b (turn l q v)) id := by
  induction xs with
  | nil =>
    have hz : combine ([] : List (Wave α)) id = fun _ => 0 := rfl
    simp only [hz,List.map_nil,turn,act_zero]
    funext x; simp [mark]
  | cons v xs ih =>
    rw [List.map_cons]
    change mark b (turn l q (fun y => v y + combine xs id y)) =
      fun y => mark b (turn l q v) y + combine (xs.map fun w => mark b (turn l q w)) id y
    rw [← ih]
    simp only [turn,act_add]
    funext x; cases h : b x <;> simp [mark,h,Rat.zero_add]

private theorem split_turn (q : Query P α) (ok : Local l db allowed q) (ψ : Wave α) :
    mark (flagged db) (turn l q ψ) =
      fun y => act l (leak db q) (act l q.work ψ) y +
        mark (flagged db) (turn l q (mark (flagged db) ψ)) y := by
  unfold turn
  rw [ok.2.2.1]
  generalize act l q.work ψ = v
  funext y
  by_cases hy : flagged db y
  · simp only [mark,hy,↓reduceIte,act,combine]
    rw [← rsum_add]
    exact congrArg List.sum (List.map_congr_left fun x _ => by
      cases hx : flagged db x <;> simp [leak,mark,hx,hy,Rat.zero_add,Rat.add_zero])
  · simp only [mark,hy,Bool.false_eq_true,↓reduceIte,act,combine,leak,ite_self,Rat.mul_zero,
      rsum_const,Rat.add_zero]

private theorem histories (nd : l.Nodup) (s : P.Sound) (e : Rat) (he : 0 ≤ e)
    (cap : ∀ i, i < P.r → allowed i → P.eps i ≤ e)
    (ψ : Wave α) (norm : mass l ψ ≤ 1) (init : mark (flagged db) ψ = fun _ => 0)
    (qs : List (Query P α)) (ok : ∀ q ∈ qs, Local l db allowed q) :
    mass l (run l ψ qs) ≤ 1 ∧ ∃ xs : List (Wave α), xs.length = qs.length ∧
      mark (flagged db) (run l ψ qs) = combine xs id ∧ ∀ v ∈ xs, mass l v ≤ e := by
  induction qs with
  | nil => exact ⟨norm, [], rfl, init, by simp⟩
  | cons q qs ih =>
    obtain ⟨norm',xs,len,eq,bd⟩ := ih fun r hr => ok r (List.mem_cons_of_mem _ hr)
    have valid := ok q List.mem_cons_self
    have iso (v : Wave α) : mass l (turn l q v) = mass l v := (valid.2.1 _).trans (valid.1 _)
    let w := act l q.work (run l ψ qs)
    let leakNow := act l (leak db q) w
    let old := fun v => mark (flagged db) (turn l q v)
    rw [run, iso]
    refine ⟨norm',leakNow :: xs.map old, by simp [len], ?_, ?_⟩
    · rw [split_turn q valid, eq, propagate]
      rfl
    · intro v hv
      rcases List.mem_cons.mp hv with h | h
      · subst v
        exact coherent_escape nd s e he cap q valid w (by rw [show mass l w = _ from valid.1 _]; exact norm')
      · obtain ⟨u,hu,rfl⟩ := List.mem_map.mp h
        exact Rat.le_trans (mark_le _ _ _) (by rw [iso]; exact bd u hu)

end Quantum

open Quantum

/-- Orthogonal finite queries with a coherent leak bound. At most one
previously unflagged database coordinate can account for a new hit.
Cauchy–Schwarz is applied to the propagated contributions of all queries. -/
theorem quantum_rbr_step_amplitude_transition_bound
    (s : P.Sound) (l : List α) (nd : l.Nodup) (db : α → Database P)
    (allowed : Nat → Prop) (e : Rat) (he : 0 ≤ e)
    (cap : ∀ i, i < P.r → allowed i → P.eps i ≤ e)
    (ψ : Wave α) (norm : mass l ψ ≤ 1) (init : mark (flagged db) ψ = fun _ => 0)
    (qs : List (Query P α)) (ok : ∀ q ∈ qs, Local l db allowed q) :
    mass l (mark (flagged db) (run l ψ qs)) ≤ (qs.length : Rat)^2 * e := by
  obtain ⟨xs,len,eq,bd⟩ := (histories nd s e he cap ψ norm init qs ok).2
  rw [eq, ← len]
  exact combine_cap _ _ id e bd


namespace Interference

/-! A single four-valued coordinate can already exhibit interference.
Each column of this Walsh matrix puts 1/4 on the marked row. -/

def walsh (x y : Nat) : Rat :=
  if (x = 1 ∧ (y = 1 ∨ y = 3)) ∨ (x = 2 ∧ (y = 2 ∨ y = 3)) ∨
      (x = 3 ∧ (y = 1 ∨ y = 2)) then -(1/2) else 1/2

def start : Wave Nat := fun x => if x = 1 then 3/5 else if x = 2 then 4/5 else 0

def first (x : Nat) := decide (x = 0)

theorem basis_bounds_insufficient :
    let l := [0,1,2,3]
    Orthogonal l walsh ∧
    (∀ x ∈ l, mass l (mark first (walsh x)) = 1/4) ∧
    mass l start = 1 ∧ mass l (mark first start) = 0 ∧
    mass l (mark first (act l walsh start)) = 49/100 ∧ (1:Rat)/4 < 49/100 := by
  intro l
  refine ⟨?_,?_,?_,?_,?_,?_⟩
  · intro f
    simp [l, mass, act, combine, walsh, Rat.add_zero]
    grind only
  · intro x hx
    simp [l] at hx
    rcases hx with rfl | rfl | rfl | rfl <;> simp [l,mass,mark,first,walsh] <;> grind only
  · simp [l,mass,start]; grind only
  · simp [l,mass,mark,first,start,Rat.zero_add]
  · simp [l,mass,act,mark,combine,first,start,walsh]; grind only
  · grind only
end Interference


/-! Relating a measured output to the database. The database is addressed
by the complete prefix and next message. A transcript records only the
suffix starting at cut, so that a separately handled early fork need not
be counted again. -/

def Recorded (D : Database P) (cut : Nat) : P.Trace → Prop
  | [] => True
  | (m,z)::tr => (cut ≤ tr.length → D (tr,m) = some z) ∧ Recorded D cut tr

def boundary (cut : Nat) (tr : P.Trace) : P.Trace := tr.drop (tr.length - cut)

theorem recorded_escape (D : Database P) (cut : Nat) (tr : P.Trace)
    (len : tr.length ≤ P.r) (known : Recorded D cut tr)
    (before : P.Doomed (boundary (P := P) cut tr)) (escaped : ¬ P.Doomed tr) :
    ∃ a, hit a (D a) = true := by
  induction tr with
  | nil => exact False.elim (escaped (by simpa [boundary] using before))
  | cons hd tr ih =>
    obtain ⟨m,z⟩ := hd
    rw [List.length_cons] at len
    by_cases enough : cut ≤ tr.length
    · by_cases old : P.Doomed tr
      · refine ⟨(tr,m), ?_⟩
        rw [known.1 enough]
        have hz : P.doomed ((m,z)::tr) = false := Bool.eq_false_iff.mpr escaped
        simp only [hit, decide_eq_true (show tr.length < P.r from len),
          show P.doomed tr = true from old, RBRProtocol.escape, hz]
        rfl
      · apply ih (by omega) known.2 _ old
        unfold boundary at *
        rw [List.length_cons, show tr.length+1-cut = tr.length-cut+1 by omega,
          List.drop_succ_cons] at before
        exact before
    · unfold boundary at before
      rw [List.length_cons, Nat.sub_eq_zero_of_le (by omega), List.drop_zero] at before
      exact False.elim (escaped before)

structure Experiment (P : RBRProtocol) (Ω : Type) where
  basis : List Ω
  table : Ω → Database P
  initial : Wave Ω
  queries : List (Query P Ω)
  output : Ω → P.Trace

namespace Experiment

def success (E : Experiment P α) (x : α) :=
  decide ((E.output x).length = P.r) && P.accept (E.output x)

def early (E : Experiment P α) (cut : Nat) (x : α) :=
  E.success x && !P.doomed (boundary (P := P) cut (E.output x))

def chance (E : Experiment P α) (event : α → Bool) :=
  mass E.basis (mark event (run E.basis E.initial E.queries))

def Valid (E : Experiment P α) (cut q : Nat) : Prop :=
  E.basis.Nodup ∧ mass E.basis E.initial ≤ 1 ∧
  mark (flagged E.table) E.initial = (fun _ => 0) ∧
  E.queries.length = q + 1 ∧
  (∀ u ∈ E.queries, Local E.basis E.table (fun i => cut ≤ i) u) ∧
  ∀ x ∈ E.basis, E.success x → Recorded (E.table x) cut (E.output x)

theorem verified (E : Experiment P α) (s : P.Sound) (cut q : Nat) (ok : E.Valid cut q)
    (e : Rat) (pos : 0 ≤ e) (cap : ∀ i, i < P.r → cut ≤ i → P.eps i ≤ e) :
    E.chance E.success ≤ E.chance (E.early cut) + ((q : Rat)+1)^2 * e := by
  classical
  obtain ⟨nd,norm,init,n,localQ,records⟩ := ok
  have qrom := quantum_rbr_step_amplitude_transition_bound s E.basis nd E.table
    (fun i => cut ≤ i) e pos cap E.initial norm init E.queries localQ
  rw [n,Rat.natCast_add,Rat.natCast_ofNat] at qrom
  refine Rat.le_trans ?_ (Rat.add_le_add_left.mpr qrom)
  unfold chance mass
  rw [← rsum_add]
  apply rsum_le
  intro x hx
  have nn (f : Wave α) := Quantum.sq (f x)
  by_cases succ : E.success x
  · by_cases u : P.Doomed (boundary (P := P) cut (E.output x))
    · obtain ⟨sz,acc⟩ := Bool.and_eq_true_iff.mp succ
      have len := of_decide_eq_true sz
      have h : flagged E.table x = true := decide_eq_true
        (recorded_escape _ cut _ (Nat.le_of_eq len) (records x hx succ) u
          (s.finish _ len acc))
      simp only [mark,succ,h,↓reduceIte]
      rw [Rat.add_comm]
      exact Rat.le_trans (by rw [Rat.add_zero]; exact Rat.le_refl)
        (Rat.add_le_add_left.mpr (Quantum.sq _))
    · have h : E.early cut x = true := by simpa [early,succ,RBRProtocol.Doomed] using u
      simp only [mark,succ,h,↓reduceIte]
      exact Rat.le_trans (by rw [Rat.add_zero]; exact Rat.le_refl)
        (Rat.add_le_add_left.mpr (Quantum.sq _))
  · rw [show mark E.success _ x = 0 from ite_eq_right succ, Rat.zero_mul]
    exact Rat.add_nonneg (nn _) (nn _)

theorem straightline (E : Experiment P α) (s : P.Sound) (q : Nat) (ok : E.Valid 0 q)
    (e : Rat) (pos : 0 ≤ e) (cap : ∀ i, i < P.r → P.eps i ≤ e) :
    E.chance E.success ≤ ((q : Rat)+1)^2 * e := by
  have zero (x : α) : E.early 0 x = false := by
    simp [early, boundary, show P.doomed [] = true from s.start]
  have vanish : E.chance (E.early 0) = 0 := by
    simp only [chance, mass, mark, zero, Bool.false_eq_true, ↓reduceIte,
      rsum_const,Rat.mul_zero]
  simpa only [vanish,Rat.zero_add] using E.verified s 0 q ok e pos (fun i hi _ => cap i hi)
end Experiment


/-! Conditional reductions. A CRS switch, a measurement of openings, and
a single measure-and-reprogram reduction are cryptographic hypotheses.
Their costs are separate from the finite counting and amplitude arguments. -/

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

/-- Explicit interface to extraction or to the measured-opening reduction.
On a win, both short openings refer to the same commitment. Agreement
must transport the verifier checks to the pinned discrepancy transcript. -/
def Realizes (v : Measurement α) (a : Anchor) {fresh : Bool}
    (E : Experiment (a.protocol fresh) α) : Prop :=
  ∀ x ∈ E.basis, v.win x →
    (∀ i, i < a.gp.K →
      (v.key x).Opens a.gp.M (v.C x i) (v.w x i) (v.r x i) ∧
      (v.key x).Opens a.gp.M (v.C x i) (a.canonical i) (v.refBlind x i)) ∧
    (v.Same a x → E.success x)

theorem injective_transfer (v : Measurement α) (a : Anchor) {fresh : Bool}
    (E : Experiment (a.protocol fresh) α) (link : v.Realizes a E)
    (inj : ∀ x ∈ E.basis, (v.key x).InjectiveOnShort a.gp.M) :
    E.chance v.win ≤ E.chance E.success := by
  apply rsum_le
  intro x hx
  by_cases hw : v.win x
  · obtain ⟨opens,transfer⟩ := link x hx hw
    have ok := transfer fun i hi => inj x hx _ _ _ _ _ (opens i hi).1 (opens i hi).2
    simp only [mark,hw,ok,↓reduceIte]
    exact Rat.le_refl
  · rw [show mark v.win _ x = 0 from ite_eq_right hw, Rat.zero_mul]
    exact Quantum.sq _

theorem binding_transfer (v : Measurement α) (a : Anchor) {fresh : Bool}
    (E : Experiment (a.protocol fresh) α) (link : v.Realizes a E) :
    E.chance v.win ≤ E.chance (v.collision a) + E.chance E.success := by
  classical
  unfold Experiment.chance mass
  rw [← rsum_add]
  apply rsum_le
  intro x hx
  by_cases hw : v.win x
  · by_cases hs : v.Same a x
    · have ok := (link x hx hw).2 hs
      simp only [mark,hw,ok,↓reduceIte]
      rw [Rat.add_comm]
      exact Rat.le_trans (by rw [Rat.add_zero]; exact Rat.le_refl)
        (Rat.add_le_add_left.mpr (Quantum.sq _))
    · have hc : v.collision a x := by simp [collision,hw,hs]
      simp only [mark,hw,hc,↓reduceIte]
      exact Rat.le_trans (by rw [Rat.add_zero]; exact Rat.le_refl)
        (Rat.add_le_add_left.mpr (Quantum.sq _))
  · rw [show mark v.win _ x = 0 from ite_eq_right hw, Rat.zero_mul]
    exact Rat.add_nonneg (Quantum.sq _) (Quantum.sq _)

end Measurement

private theorem frac_nonneg (r : Frac) : 0 ≤ value r := by
  rw [value, Rat.div_def]
  exact Rat.mul_nonneg Rat.natCast_nonneg
    (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.natCast_pos.mpr r.pos)))

/-- Only the first c opening forks are reprogrammed. The one-fork
hypotheses concern successive experiments, including any ordering loss
in those experiments. No sumcheck round enters this induction. -/
theorem reprogram_forks (q c : Nat) (fork : Nat → Rat) (loss : Rat)
    (step : ∀ i, i < c → fork i ≤ (2*(q : Rat)+1)^2 * fork (i+1))
    (last : fork c ≤ loss) :
    fork 0 ≤ (2*(q : Rat)+1)^(2*c) * loss := by
  induction c generalizing loss with
  | zero => simpa using last
  | succ c ih =>
    have one := step c (Nat.lt_succ_self _)
    have prev := ih _ (fun i hi => step i (Nat.lt_succ_of_lt hi)) one
    rw [Nat.mul_succ, Lean.Grind.Semiring.pow_add, Rat.mul_assoc]
    have hn : 0 ≤ 2*(q : Rat)+1 :=
      Rat.add_nonneg (Rat.mul_nonneg (by decide) Rat.natCast_nonneg) (by decide)
    exact Rat.le_trans prev (Rat.mul_le_mul_of_nonneg_left
      (Rat.mul_le_mul_of_nonneg_left last (Rat.pow_nonneg hn)) (Rat.pow_nonneg hn))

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


/-- Dual-mode and plain-CRS bounds for the same pinned instance.
`dualReal` and `plainReal` are real-game success probabilities.
The switch and collapse hypotheses are one-sided distinguishing gaps.
The latter is independent of the cost of an actual short-opening collision.
The final read is included in each experiment's query count. -/
theorem spliff_composed_multiround_qrom_soundness
    (a : Anchor) (pin : a.Pinned) (hB : 0 < a.B) (ht : 1 ≤ a.gp.tau)
    (bad : a.FalseOpening) (fresh : Bool) (qH c : Nat)
    (dual : Experiment (a.protocol fresh) α) (ext : Measurement α)
    (dualReal mlwe : Rat)
    (switch : dualReal - dual.chance ext.win ≤ mlwe)
    (injective : ∀ x ∈ dual.basis, (ext.key x).InjectiveOnShort a.gp.M)
    (extracted : ext.Realizes a dual) (dualValid : dual.Valid 0 qH)
    (plain : Experiment (a.protocol fresh) β) (measured : Measurement β)
    (plainReal collapse binding opening : Rat)
    (collapsing : plainReal - plain.chance measured.win ≤ collapse)
    (shortCollision : plain.chance (measured.collision a) ≤ binding)
    (anchored : measured.Realizes a plain) (plainValid : plain.Valid 2 qH)
    (fork : Nat → Rat) (early : plain.chance (plain.early 2) ≤ fork 0)
    (dfms : ∀ i, i < c → fork i ≤ (2*(qH : Rat)+1)^2 * fork (i+1))
    (interactive : fork c ≤ opening) :
    dualReal ≤ mlwe + ((qH : Rat)+1)^2 * a.maxRate ∧
    plainReal ≤ collapse + (binding + ((2*(qH : Rat)+1)^(2*c) * opening +
      ((qH : Rat)+1)^2 * value scRate)) := by
  have s := a.sound pin hB ht bad fresh
  have hn : 0 ≤ a.maxRate := Rat.le_trans (frac_nonneg a.binRate) (Anchor.left _ _)
  have hybrid {x y z : Rat} (h : x-y ≤ z) : x ≤ z+y := by
    have h' := (Rat.add_le_add_right (c := y)).mpr h
    rwa [Rat.sub_add_cancel] at h'
  constructor
  · refine Rat.le_trans (hybrid switch) (Rat.add_le_add_left.mpr ?_)
    exact Rat.le_trans (ext.injective_transfer a dual extracted injective)
      (dual.straightline s qH dualValid a.maxRate hn (fun i _ => a.cap fresh i))
  · refine Rat.le_trans (hybrid collapsing) (Rat.add_le_add_left.mpr ?_)
    refine Rat.le_trans (measured.binding_transfer a plain anchored) (plus shortCollision ?_)
    have tail := plain.verified s 2 qH plainValid (value scRate) (frac_nonneg _)
      (fun i _ hi => check_cap a fresh i hi)
    exact Rat.le_trans tail (Rat.add_le_add_right.mpr
      (Rat.le_trans early (reprogram_forks qH c fork opening dfms interactive)))

end Spliff.AdaptiveQrom

