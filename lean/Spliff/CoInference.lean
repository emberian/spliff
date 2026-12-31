import Spliff.WholeSystemSecurity
import Spliff.ZeroKnowledge

/-!
# Streaming co-inference

Matrices use zero-based bounded sums. Here n = N and 2^m = M, with zero
padding for an incomplete row cube or a short final epoch. Challenge matrices are lists of columns.
The experiment counts actual tapes with multiplicity, including adaptive choices
of the next committed panel. The last two challenges are independent of the
whole log of sealed folds.

The statistical error concerns the algebraic test on consistent openings.
Binding, the cost of storing the folded log and hiding of the final receipt
are separate from this error. In particular an integer residual divisible by
P60 cannot be detected by any test of its image in E4.
-/

namespace Spliff.CoInference

open Lean.Grind PositiveConeGram.SchwartzZippel

set_option autoImplicit false
set_option maxHeartbeats 800000
set_option maxRecDepth 4096
attribute [local instance] Semiring.natCast Ring.intCast

/-! ## Exact integer fold -/

abbrev Matrix (A : Type) := Nat → Nat → A
abbrev Alpha := List (List Int)

structure Panel where
  X : Matrix Int
  Y : Matrix Int

def mm {A : Type} [CommRing A] (n : Nat) (X Y : Matrix A) : Matrix A :=
  fun i j => total n fun k => X i k * Y k j

def residual (n : Nat) (W : Matrix Int) (e : Panel) (i t : Nat) :=
  e.Y i t - mm n W e.X i t

def coeff (a : Alpha) (t j : Nat) := (a.getD j []).getD t 0

def fold (K : Nat) (e : Panel) (a : Alpha) : Panel :=
  ⟨mm K e.X (coeff a), mm K e.Y (coeff a)⟩

section Sums
variable {A : Type} [CommRing A]

theorem sum_zero (n : Nat) : total n (fun _ => (0 : A)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [total, ih, Semiring.add_zero]

theorem sum_add (n : Nat) (f g : Nat → A) :
    total n f + total n g = total n (fun i => f i + g i) := by
  induction n with
  | zero => simp [total, Semiring.add_zero]
  | succ n ih => simp only [total]; grind only

theorem sum_sub (n : Nat) (f g : Nat → A) :
    total n f - total n g = total n (fun i => f i - g i) := by
  induction n with
  | zero => simp only [total]; grind only
  | succ n ih => simp only [total]; grind only

theorem scale (n : Nat) (s : A) (f : Nat → A) :
    s * total n f = total n (fun i => s * f i) := by
  induction n with
  | zero => exact Semiring.mul_zero _
  | succ n ih => rw [total, Semiring.left_distrib, ih, total]

theorem swap (n m : Nat) (f : Nat → Nat → A) :
    total n (fun i => total m (f i)) = total m (fun j => total n (fun i => f i j)) := by
  induction n with
  | zero => exact (sum_zero m).symm
  | succ n ih => simp only [total, ih, sum_add]

theorem mm_assoc (n k : Nat) (W X Y : Matrix A) :
    mm n W (mm k X Y) = mm k (mm n W X) Y := by
  funext i j
  simp only [mm, scale]
  rw [swap]
  apply total_congr
  intro t _
  rw [CommSemiring.mul_comm (total ..), scale]
  apply total_congr
  intro u _
  grind only

end Sums

theorem epoch_fold_identity (n K : Nat) (W : Matrix Int) (e : Panel) (a : Alpha) :
    residual n W (fold K e a) = mm K (residual n W e) (coeff a) := by
  funext i j
  unfold residual fold
  dsimp only
  rw [mm_assoc]
  unfold mm
  rw [sum_sub]
  apply total_congr
  intro t _
  exact (Int.sub_mul ..).symm

/-! ## Finite challenge spaces and exact counts -/

def alphabet : List Int := (List.range 255).map fun u : Nat => (u : Int) - 127

def masks (K : Nat) := tuples (tuples alphabet K) 18

theorem alphabet_nd : alphabet.Nodup := by
  apply List.pairwise_map.mpr
  exact List.nodup_range.imp fun _ => by omega

private theorem alphabet_size : alphabet.length = 255 := by simp [alphabet]

theorem signed_challenge_support (x : Int) : x ∈ alphabet ↔ -127 ≤ x ∧ x ≤ 127 := by
  simp only [alphabet, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨u,hu,rfl⟩; omega
  · intro h; exact ⟨(x+127).toNat, by omega, by omega⟩

private theorem tuple_length {A : Type} {S : List A} {n : Nat} {xs : List A}
    (h : xs ∈ tuples S n) : xs.length = n := by
  induction n generalizing xs with
  | zero => simp [tuples] at h; simp [h]
  | succ n ih =>
    obtain ⟨_,_,hx⟩ := List.mem_flatMap.mp h
    obtain ⟨t,ht,rfl⟩ := List.mem_map.mp hx
    rw [List.length_cons, ih ht]

theorem subcount {A : Type} (L : List A) (p q : A → Bool)
    (h : ∀ x ∈ L, p x → q x) : (L.filter p).length ≤ (L.filter q).length := by
  have e : (L.filter q).filter p = L.filter p := by
    rw [List.filter_filter]
    apply List.filter_congr
    intro x hx
    cases hp : p x with
    | false => simp
    | true => simp [h x hx hp]
  rw [← e]
  exact List.length_filter_le ..

private theorem all_count {A : Type} (S : List A) (f : A → Bool) (n : Nat) :
    ((tuples S n).filter (fun xs => xs.all f)).length = (S.filter f).length ^ n := by
  induction n with
  | zero => rw [Nat.pow_zero]; rfl
  | succ n ih =>
    rw [tuples, Nat.pow_succ, ← ih]
    clear ih
    generalize tuples S n = T
    induction S with
    | nil => simp
    | cons a s hs =>
      rw [List.flatMap_cons, List.filter_append, List.length_append, hs,
        List.filter_map, List.length_map]
      cases e : f a <;> simp [Function.comp_def, e, Nat.mul_succ, Nat.add_comm]

private theorem tuple_map {A B : Type} (S : List A) (f : A → B) (n : Nat) :
    tuples (S.map f) n = (tuples S n).map (List.map f) := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [tuples, List.flatMap_map, ih, List.map_flatMap, List.map_map]; rfl

theorem repeat_bound {B : Type} [CommRing B] [Domain B] [DecidableEq B]
    (K : Nat) (f : Int → B) (nd : (alphabet.map f).Nodup)
    (v : Nat → B) (nz : ∃ t, t < K ∧ v t ≠ 0)
    (p : Alpha → Bool)
    (collapse : ∀ a, p a → ∀ j, j < 18 →
      total K (fun t => v t * (List.map f (a.getD j [])).getD t 0) = 0) :
    ((masks K).filter p).length * 255 ^ 18 ≤ (masks K).length := by
  let test (xs : List Int) := decide (total K (fun t => v t * (xs.map f).getD t 0) = 0)
  have single : ((tuples alphabet K).filter test).length ≤ 255 ^ (K-1) := by
    have h := domain_linear_zero_count_le _ nd K v nz
    rw [tuple_map, List.filter_map, List.length_map, List.length_map, alphabet_size] at h
    exact h
  have cap := subcount (masks K) p (fun a => a.all test) (by
    intro a ha hp
    apply List.all_eq_true.mpr
    intro col hcol
    obtain ⟨j,hj,rfl⟩ := List.mem_iff_getElem.mp hcol
    have len : a.length = 18 := tuple_length ha
    have e := collapse a hp j (by omega)
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj] at e
    exact decide_eq_true e)
  unfold masks at cap ⊢
  rw [all_count] at cap
  rw [tuples_size, tuples_size, alphabet_size]
  apply Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_trans cap (Nat.pow_le_pow_left single 18)))
  rw [← Nat.mul_pow, ← Nat.pow_succ, show (K-1).succ = K by obtain ⟨t,ht,_⟩ := nz; omega]
  exact Nat.le_refl _

def cheated (m n K : Nat) (W : Matrix Int) (e : Panel) : Bool :=
  decide (∃ i < 2^m, ∃ t < K, e.Y i t ≠ mm n W e.X i t)

def vanished (m n : Nat) (W : Matrix Int) (z : Panel) : Bool :=
  decide (∀ i < 2^m, ∀ j < 18, residual n W z i j = 0)

theorem masks_pos (K : Nat) : 0 < (masks K).length := by
  rw [masks, tuples_size, tuples_size, alphabet_size]
  exact Nat.pow_pos (Nat.pow_pos (by decide))

/-- All eighteen columns must miss the same offending row. This is an
integer statement with no range assumption, valid for every panel width. -/
theorem epoch_fold_preserves_nonzero_cheat (m n K : Nat) (W : Matrix Int) (e : Panel)
    (bad : cheated m n K W e) :
    Frac.ofDiv (((masks K).filter fun a => vanished m n W (fold K e a)).length)
        (masks K).length ≤ Frac.ofDiv 1 (255^18) ∧
    Frac.ofDiv 1 (255^18) < Frac.twoNeg 143 := by
  refine ⟨?_, by decide +kernel⟩
  obtain ⟨i,hi,t,ht,h⟩ := _root_.of_decide_eq_true bad
  rw [Frac.le_def]
  simp only [Frac.ofDiv, dite_eq_left (masks_pos K), dite_eq_left (show 0 < 255^18 by decide), Nat.one_mul]
  apply repeat_bound K id (by simpa using alphabet_nd) (residual n W e i)
    ⟨t,ht,by unfold residual; omega⟩
  intro a ha j hj
  have eq := _root_.of_decide_eq_true ha i hi j hj
  rw [epoch_fold_identity] at eq
  rw [List.map_id]
  exact eq

/-! ## The PM60 field and the lift of a panel -/

open Spliff.SingleRingZeroBridge Slot

private def pairs {A : Type} (z : A) (S : List A) : List (Double z) :=
  S.flatMap fun x => S.map fun y => ⟨x,y⟩

private theorem pairs_nd {A : Type} (z : A) {S : List A} (nd : S.Nodup) :
    (pairs z S).Nodup := by
  apply List.pairwise_flatMap.mpr
  constructor
  · intro a _
    apply List.pairwise_map.mpr
    exact nd.imp fun h he => h (congrArg Double.b he)
  · apply nd.imp
    intro a b h x hx y hy
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp hx
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp hy
    exact fun he => h (congrArg Double.a he)

private theorem pairs_size {A : Type} (z : A) (S : List A) :
    (pairs z S).length = S.length * S.length := by
  rw [pairs, List.length_flatMap]
  simp only [List.length_map]
  have h (n : Nat) (L : List A) : (L.map fun _ => n).sum = L.length * n := by
    induction L <;> simp_all [Nat.succ_mul, Nat.add_comm]
  exact h _ _

private theorem pairs_full {A : Type} (z : A) {S : List A} (h : ∀ x, x ∈ S) :
    ∀ y, y ∈ pairs z S := by
  intro y
  exact List.mem_flatMap.mpr ⟨y.a, h _, List.mem_map.mpr ⟨y.b, h _, rfl⟩⟩

def field : List E4 := pairs (Double.gen z) (pairs z (List.finRange P60))

theorem full_field_draw : field.Nodup ∧ field.length = P60^4 ∧ ∀ x, x ∈ field := by
  refine ⟨pairs_nd _ (pairs_nd _ (List.nodup_finRange _)), ?_,
    pairs_full _ (pairs_full _ List.mem_finRange)⟩
  rw [field, pairs_size, pairs_size, List.length_finRange]
  decide +kernel

theorem cast_total (n : Nat) (f : Nat → Int) :
    embedE4 (total n f) = total n fun i => embedE4 (f i) := by
  unfold embedE4
  induction n with
  | zero => exact Ring.intCast_zero
  | succ n ih => rw [total, Ring.intCast_add, ih, total]

theorem small_inj {x y : Int} (h : (x-y).natAbs < P60)
    (e : embedE4 x = embedE4 y) : x = y := by
  have he : embedE4 (x-y) = 0 := by
    unfold embedE4 at *
    rw [Ring.intCast_sub, e]
    grind only
  have hz := residueE4 _ he
  unfold P60 at h hz
  omega

private theorem signed_nd : (alphabet.map embedE4).Nodup := by
  apply List.pairwise_map.mpr
  apply alphabet_nd.imp_of_mem
  intro x y hx hy h e
  have hx' := (signed_challenge_support _).mp hx
  have hy' := (signed_challenge_support _).mp hy
  exact h (small_inj (by unfold P60; omega) e)

private theorem get_cast (xs : List Int) (j : Nat) :
    (xs.map embedE4).getD j 0 = embedE4 (xs.getD j 0) := by
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map]
  cases xs[j]? with
  | none => exact Ring.intCast_zero.symm
  | some x => rfl

/-- Only the original integer differences need a range check. Products with
the local challenge and the global powers may wrap arbitrarily. -/
def NoWrap (m n K : Nat) (W : Matrix Int) (e : Panel) : Prop :=
  ∀ i, i < 2^m → ∀ t, t < K → (residual n W e i t).natAbs < P60

def flat (m n : Nat) (W : Matrix Int) (z : Panel) : Bool :=
  decide (∀ i < 2^m, ∀ j < 18, embedE4 (residual n W z i j) = 0)

private theorem epoch_field_bound (m n K : Nat) (W : Matrix Int) (e : Panel)
    (safe : NoWrap m n K W e) (bad : cheated m n K W e) :
    ((masks K).filter fun a => flat m n W (fold K e a)).length * 255^18 ≤
      (masks K).length := by
  obtain ⟨i,hi,t,ht,h⟩ := _root_.of_decide_eq_true bad
  apply repeat_bound K embedE4 signed_nd (fun u => embedE4 (residual n W e i u))
  · refine ⟨t,ht,fun hz => h ?_⟩
    apply small_inj (safe i hi t ht)
    unfold residual embedE4 at hz
    rw [Ring.intCast_sub] at hz
    unfold embedE4
    grind only
  · intro a ha j hj
    have eq := _root_.of_decide_eq_true ha i hi j hj
    rw [epoch_fold_identity, mm, cast_total] at eq
    simp only [get_cast, coeff, embedE4, Ring.intCast_mul] at eq ⊢
    exact eq

/-! ## Epoch batching, including zero as a possible challenge -/

def batch (P : Nat) (d : Nat → E4) (γ : E4) := total P fun p => γ^p * d p

private theorem horner (P : Nat) (d : Nat → E4) (x : E4) :
    batch (P+1) d x = d 0 + x * batch P (fun i => d (i+1)) x := by
  induction P with
  | zero => simp only [batch, total, Semiring.pow_zero]; grind only
  | succ P ih =>
    unfold batch at *
    rw [total, ih, total, Semiring.pow_succ]
    grind only

private theorem batch_degree (p : Nat) (d : Nat → E4) : Degree p (batch (p+1) d) := by
  induction p generalizing d with
  | zero =>
    have e : batch 1 d = fun _ => d 0 := by
      funext x; simp only [batch, total, Semiring.pow_zero]; grind only
    rw [e]
    exact degree_const _ _
  | succ p ih =>
    have e : batch (p+1+1) d = fun x =>
        (x - 0) * batch (p+1) (fun i => d (i+1)) x - (-d 0) := by
      funext x; rw [horner]; grind only
    rw [e]
    exact degree_sub (degree_linear (ih _) 0) (degree_const _ _)

/-- Unlike a root bound for nonzero polynomial *functions*, this argument
starts from a nonzero coefficient and also covers P exceeding the field size. -/
private theorem many_roots (P : Nat) (d : Nat → E4) (S : List E4) (nd : S.Nodup)
    (long : P ≤ S.length) (ok : ∀ x ∈ S, batch P d x = 0) :
    ∀ i, i < P → d i = 0 := by
  induction P generalizing d S with
  | zero => intro i hi; omega
  | succ p ih =>
    have h0 : batch (p+1) d 0 = 0 := by
      apply Classical.byContradiction
      exact fun h => Nat.not_le.mpr long (roots_le (batch_degree _ _) S nd ok ⟨0,h⟩)
    rw [horner, Semiring.zero_mul, Semiring.add_zero] at h0
    rintro (_|i) hi
    · exact h0
    apply ih (fun j => d (j+1)) (S.erase 0) (nd.erase 0) _ _ i (by omega)
    · rw [List.length_erase]; split <;> omega
    · intro x hx
      have h := ok x (List.mem_of_mem_erase hx)
      have ne : x ≠ 0 := by intro e; subst x; exact nd.not_mem_erase hx
      rw [horner, h0, show ∀ a : E4, 0 + a = a by intro a; grind only] at h
      exact Domain.cancel ne h

private theorem gamma_count (S : List E4) (nd : S.Nodup) (P : Nat) (d : Nat → E4) (nz : ∃ p, p < P ∧ d p ≠ 0) :
    (S.filter fun γ => decide (batch P d γ = 0)).length ≤ P - 1 := by
  obtain ⟨p,hp,h⟩ := nz
  apply Nat.le_of_not_lt
  intro long
  apply h
  exact many_roots P d _ (nd.filter _) (by omega)
    (fun _ hx => _root_.of_decide_eq_true (List.mem_filter.mp hx).2) p hp

/-! ## A single left opening for the entire log -/

def zeroPanel : Panel := ⟨fun _ _ => 0, fun _ _ => 0⟩

def liftMatrix (W : Matrix Int) : Matrix E4 := fun i j => embedE4 (W i j)

def star (get : Panel → Matrix Int) (zs : List Panel) (γ : E4) : Matrix E4 :=
  fun i j => batch zs.length (fun p => embedE4 (get (zs.getD p zeroPanel) i j)) γ

def discrepancy (n : Nat) (W : Matrix Int) (zs : List Panel) (i j p : Nat) : E4 :=
  embedE4 (residual n W (zs.getD p zeroPanel) i j)

def row (r : List E4) := FastHidingPcs.eqBasisE4 r

/-- V depends only on the committed model and the final row challenge. -/
def weightOpening (W : Matrix Int) (r : List E4) : Nat → E4 :=
  mm (2^r.length) (fun _ => row r) (liftMatrix W) 0

def leftSide (n : Nat) (V : Nat → E4) (zs : List Panel) (γ : E4) (j : Nat) :=
  total n fun k => V k * star Panel.X zs γ k j

def rightSide (zs : List Panel) (γ : E4) (r : List E4) (j : Nat) :=
  total (2^r.length) fun i => row r i * star Panel.Y zs γ i j

def checkOpening (n : Nat) (V : Nat → E4) (zs : List Panel) (γ : E4) (r : List E4) :=
  decide (∀ j : Nat, j < (18 : Nat) → leftSide n V zs γ j = rightSide zs γ r j)

def verify (n : Nat) (W : Matrix Int) (zs : List Panel) (γ : E4) (r : List E4) :=
  checkOpening n (weightOpening W r) zs γ r

private theorem star_sub (n : Nat) (W : Matrix Int) (zs : List Panel)
    (γ : E4) (i j : Nat) :
    star Panel.Y zs γ i j - mm n (liftMatrix W) (star Panel.X zs γ) i j =
      batch zs.length (discrepancy n W zs i j) γ := by
  unfold star batch mm liftMatrix
  simp only [scale]
  rw [swap n zs.length, sum_sub]
  apply total_congr
  intro p _
  unfold discrepancy residual mm
  rw [show ∀ a b, embedE4 (a-b) = embedE4 a - embedE4 b from
    fun _ _ => Ring.intCast_sub .., cast_total]
  have aux (a b : E4) : γ^p * (a-b) = γ^p * a - γ^p * b := by grind only
  rw [aux, scale]
  congr 1
  apply total_congr
  intro k _
  simp only [embedE4, Ring.intCast_mul]
  grind only

/-- Exact two-sided bilinear identity, before any probability bound. -/
theorem two_sided_collapse_identity (n : Nat) (W : Matrix Int) (zs : List Panel)
    (γ : E4) (r : List E4) (j : Nat) :
    rightSide zs γ r j - leftSide n (weightOpening W r) zs γ j =
      mle (fun i => batch zs.length (discrepancy n W zs i j) γ) r := by
  have e : leftSide n (weightOpening W r) zs γ j =
      mm (2^r.length) (fun _ => row r) (mm n (liftMatrix W) (star Panel.X zs γ)) 0 j := by
    rw [mm_assoc]; rfl
  rw [e, mle_eq_total_eqBasis]
  unfold rightSide
  rw [mm, sum_sub]
  apply total_congr
  intro i _
  rw [← star_sub]
  unfold row
  grind only

/-- Completeness even for degenerate challenge draws. -/
theorem honest_folds_accept (n : Nat) (W : Matrix Int) (zs : List Panel)
    (γ : E4) (r : List E4)
    (ok : ∀ z ∈ zs, flat r.length n W z) : verify n W zs γ r = true := by
  apply _root_.decide_eq_true
  intro j hj
  have h := two_sided_collapse_identity n W zs γ r j
  have ez : mle (fun i => batch zs.length (discrepancy n W zs i j) γ) r = 0 := by
    rw [mle_eq_total_eqBasis, ← sum_zero (2^r.length)]
    apply total_congr
    intro i hi
    have hz : batch zs.length (discrepancy n W zs i j) γ = 0 := by
      rw [batch, ← sum_zero zs.length]
      apply total_congr
      intro p hp
      unfold discrepancy
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hp]
      have eq := _root_.of_decide_eq_true (ok zs[p] (List.getElem_mem hp)) i hi j hj
      exact (congrArg (γ^p * ·) eq).trans (Semiring.mul_zero _)
    rw [hz, Semiring.mul_zero]
  grind only

/-- Number of accepting (γ,r) draws for an already sealed log. -/
def finalCount (S : List E4) (m n : Nat) (W : Matrix Int) (zs : List Panel) :=
  (S.map fun γ => ((tuples S m).filter (verify n W zs γ)).length).sum

private theorem final_bound (S : List E4) (nd : S.Nodup) (m n : Nat) (W : Matrix Int) (zs : List Panel)
    (bad : ∃ z ∈ zs, flat m n W z ≠ true) :
    finalCount S m n W zs ≤ (zs.length - 1 + m) * S.length^m := by
  obtain ⟨z,hz,ne⟩ := bad
  have nz : ∃ i, i < 2^m ∧ ∃ j, j < 18 ∧ embedE4 (residual n W z i j) ≠ 0 := by
    apply Classical.byContradiction
    intro h
    exact ne (decide_eq_true (fun i hi j hj =>
      Classical.byContradiction fun e => h ⟨i,hi,j,hj,e⟩))
  obtain ⟨i,hi,j,hj,hnz⟩ := nz
  let d := discrepancy n W zs i j
  let lost (γ : E4) := decide (batch zs.length d γ = 0)
  have cap : (S.filter lost).length ≤ zs.length - 1 := by
    obtain ⟨p,hp,rfl⟩ := List.mem_iff_getElem.mp hz
    apply gamma_count S nd _ d
    refine ⟨p,hp,?_⟩
    unfold d discrepancy
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hp]
    exact hnz
  let cost := fun γ => ((tuples S m).filter (verify n W zs γ)).length
  have step (γ : E4) : cost γ ≤ if lost γ then S.length^m else m * S.length^(m-1) := by
    split
    · rw [← tuples_size]; exact List.length_filter_le ..
    · next h =>
      let f := fun u => batch zs.length (discrepancy n W zs u j) γ
      have at_i : f i ≠ 0 := fun e => h (decide_eq_true e)
      apply Nat.le_trans _ (mle_zero_count_le _ nd m f ⟨i,hi,at_i⟩)
      apply subcount
      intro r _ pass
      unfold verify checkOpening at pass
      rw [decide_eq_true_eq] at pass
      have eq := pass j hj
      apply _root_.decide_eq_true
      unfold f
      rw [← two_sided_collapse_identity, eq]
      grind only
  apply Nat.le_trans (sum_cap S cost lost _ _ step)
  rw [Nat.add_mul]
  apply Nat.add_le_add (Nat.mul_le_mul_right _ cap)
  cases m with
  | zero => simp
  | succ m =>
    rw [Nat.add_sub_cancel, Nat.pow_succ]
    exact Nat.le_of_eq (by ac_rfl)

/-! ## Causal experiment

A strategy sees exactly the previous masks. Its randomness can be fixed
arbitrarily. At each step the current panel is fixed before the next mask.
The mathematical log contains only folds. It can be spooled externally since
γ is not available during the stream. -/

abbrev Play := List Alpha → Panel
def after (play : Play) (a : Alpha) : Play := fun rest => play (a :: rest)

def logFolds (K : Nat) (play : Play) : List Alpha → List Panel
  | [] => []
  | a :: rest => fold K (play []) a :: logFolds K (after play a) rest

def anyCheat (m n K : Nat) (W : Matrix Int) (play : Play) : List Alpha → Bool
  | [] => false
  | a :: rest => cheated m n K W (play []) || anyCheat m n K W (after play a) rest

def missed (m n K : Nat) (W : Matrix Int) (play : Play) (tape : List Alpha) :=
  anyCheat m n K W play tape && (logFolds K play tape).all (flat m n W)

private theorem log_length (K : Nat) (play : Play) (tape : List Alpha) :
    (logFolds K play tape).length = tape.length := by
  induction tape generalizing play <;> simp_all [logFolds]

private theorem missed_count (m n K P : Nat) (W : Matrix Int) (play : Play)
    (safe : ∀ history, NoWrap m n K W (play history)) :
    ((tuples (masks K) P).filter (missed m n K W play)).length * 255^18 ≤
      P * (masks K).length^P := by
  induction P generalizing play with
  | zero => simp [tuples, missed, anyCheat]
  | succ P ih =>
    let T := tuples (masks K) P
    let step (a : Alpha) := cheated m n K W (play []) && flat m n W (fold K (play []) a)
    have localCap : ((masks K).filter step).length * 255^18 ≤ (masks K).length := by
      cases h : cheated m n K W (play []) with
      | false =>
        rw [List.filter_eq_nil_iff.mpr (by intro a _; simp [step,h])]
        simp
      | true =>
        simp only [step,h,Bool.true_and]
        exact epoch_field_bound _ _ _ _ _ (safe []) h
    let cost := fun a => (T.filter (fun rest => missed m n K W play (a :: rest))).length
    have cap (a : Alpha) : cost a * 255^18 ≤
        if step a then (masks K).length^P * 255^18 else P * (masks K).length^P := by
      split
      · apply Nat.mul_le_mul_right
        rw [← tuples_size]
        exact List.length_filter_le ..
      · next h =>
        apply Nat.le_trans _ (ih (after play a) (fun _ => safe _))
        apply Nat.mul_le_mul_right
        apply subcount
        intro rest _ hrest
        simp only [missed, anyCheat, logFolds, List.all_cons, Bool.and_eq_true,
          Bool.or_eq_true] at hrest ⊢
        refine ⟨?_,hrest.2.2⟩
        exact hrest.1.resolve_left fun hc => h (by simp [step,hc,hrest.2.1])
    have hsum := sum_cap (masks K) (fun a => cost a * 255^18) step _ _ cap
    have expand : ((tuples (masks K) (P+1)).filter (missed m n K W play)).length =
        ((masks K).map cost).sum := by
      rw [tuples, List.filter_flatMap, List.length_flatMap]
      simp only [List.filter_map, List.length_map, Function.comp_def, cost, T]
    rw [expand, show ∀ L : List Alpha, (L.map cost).sum * 255^18 =
        (L.map fun a => cost a * 255^18).sum by
      intro L; induction L <;> simp_all only [List.map_nil, List.map_cons, List.sum_nil,
        List.sum_cons, Nat.zero_mul, Nat.add_mul]]
    apply Nat.le_trans hsum
    rw [Nat.succ_mul, Nat.pow_succ (masks K).length P, Nat.add_comm _ ((masks K).length^P * (masks K).length)]
    apply Nat.add_le_add
    · rw [Nat.mul_comm _ (255^18), ← Nat.mul_assoc]
      exact Nat.le_trans (Nat.mul_le_mul_right _ localCap) (Nat.le_of_eq (Nat.mul_comm ..))
    · exact Nat.le_of_eq (by ac_rfl)

/-- Uniform masks followed by an independent pair (γ,r). The counted event
is acceptance AND some false token, with no conditioning on future decisions. -/
def failureFor (S : List E4) (m n K P : Nat) (W : Matrix Int) (play : Play)
    (check : List Alpha → E4 → List E4 → Bool) : Frac :=
  let tapes := tuples (masks K) P
  let cost := fun tape => if anyCheat m n K W play tape then
    (S.map fun γ => ((tuples S m).filter (check tape γ)).length).sum else 0
  Frac.ofDiv (tapes.map cost).sum (tapes.length * (S.length * S.length^m))

def failureUsing (S : List E4) (m n K P : Nat) (W : Matrix Int) (play : Play)
    (log : List Alpha → List Panel) :=
  failureFor S m n K P W play (fun tape => verify n W (log tape))

def failure (S : List E4) (m n K P : Nat) (W : Matrix Int) (play : Play) :=
  failureUsing S m n K P W play (logFolds K play)

private theorem final_size (S : List E4) (m n : Nat) (W : Matrix Int) (zs : List Panel) :
    finalCount S m n W zs ≤ S.length * S.length^m := by
  let f := fun γ => ((tuples S m).filter (verify n W zs γ)).length
  have cap (γ : E4) : f γ ≤ S.length^m := by
    rw [← tuples_size]; exact List.length_filter_le ..
  have aux (l : List E4) : (l.map f).sum ≤ l.length * S.length^m := by
    induction l with
    | nil => simp
    | cons a l ih =>
      rw [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul, Nat.add_comm]
      exact Nat.add_le_add ih (cap a)
  exact aux S

theorem combine {b t q r u v d c : Nat} (ht : 0 < t) (hq : 0 < q)
    (hr : 0 < r) (hd : 0 < d) (localBound : b * d ≤ u * t)
    (bound : c ≤ b * (q*r) + t * (v*r)) :
    Frac.ofDiv c (t * (q*r)) ≤ Frac.ofDiv u d + Frac.ofDiv v q := by
  rw [Frac.le_def]
  simp only [Frac.ofDiv, dite_eq_left hd, dite_eq_left hq, dite_eq_left (Nat.mul_pos ht (Nat.mul_pos hq hr))]
  change c * (d*q) ≤ (u*q + v*d) * (t*(q*r))
  apply Nat.le_trans (Nat.mul_le_mul_right _ bound)
  rw [Nat.add_mul, Nat.add_mul]
  apply Nat.add_le_add
  · calc b * (q*r) * (d*q) = b*d * (q*q*r) := by ac_rfl
         _ ≤ u*t * (q*q*r) := Nat.mul_le_mul_right _ localBound
         _ = _ := by ac_rfl
  · exact Nat.le_of_eq (by ac_rfl)

private theorem sound_over (S : List E4) (nd : S.Nodup) (pos : 0 < S.length)
    (m n K P : Nat) (W : Matrix Int) (play : Play)
    (safe : ∀ history, NoWrap m n K W (play history)) :
    failure S m n K P W play ≤
      Frac.ofDiv P (255^18) + Frac.ofDiv ((P-1)+m) S.length := by
  let T := tuples (masks K) P
  let event := missed m n K W play
  let cost := fun tape => if anyCheat m n K W play tape then
    finalCount S m n W (logFolds K play tape) else 0
  let cap := (P-1+m)*S.length^m
  have bound (tape : List Alpha) (ht : (logFolds K play tape).length = P) :
      cost tape ≤ if event tape then S.length * S.length^m else cap := by
    unfold cost
    split
    · next h =>
      split
      · exact final_size ..
      · next he =>
        have nz : ∃ z ∈ logFolds K play tape, flat m n W z ≠ true := by
          apply Classical.byContradiction
          intro hn
          apply he
          unfold event missed
          rw [Bool.and_eq_true]
          exact ⟨h, List.all_eq_true.mpr
            (fun z hz => Classical.byContradiction fun e => hn ⟨z,hz,e⟩)⟩
        have endBound := final_bound S nd m n W _ nz
        rw [ht] at endBound
        exact endBound
    · exact Nat.zero_le _
  have totalBound : (T.map cost).sum ≤
      (T.filter event).length * (S.length * S.length^m) + T.length * cap := by
    let restricted := fun t => if (logFolds K play t).length = P then cost t else 0
    have heq : T.map cost = T.map restricted := by
      apply List.map_congr_left
      intro a ha; simp [restricted, log_length, tuple_length ha]
    rw [heq]
    apply sum_cap
    intro t
    unfold restricted
    split
    · next h => exact bound t h
    · exact Nat.zero_le _
  have localBound : (T.filter event).length * 255^18 ≤ P * T.length := by
    rw [show T.length = (masks K).length ^ P from tuples_size ..]
    exact missed_count _ _ _ _ _ _ safe
  have hT : 0 < T.length := by rw [show T.length = _ from tuples_size ..]; exact Nat.pow_pos (masks_pos _)
  exact combine hT pos (Nat.pow_pos pos) (by decide) localBound totalBound

/-- For M = 2^m, any number of causal epochs and any width (in particular
K ≤ 1024). A single bound covers the entire vector of 18 final equalities. -/
theorem streaming_coinference_two_sided_collapse_sound
    (m n K P : Nat) (W : Matrix Int) (play : Play)
    (safe : ∀ history, NoWrap m n K W (play history)) :
    failure field m n K P W play ≤
      Frac.ofDiv P (255^18) + Frac.ofDiv ((P-1)+m) (P60^4) := by
  obtain ⟨nd,len,_⟩ := full_field_draw
  rw [← len]
  exact sound_over field nd (by rw [len]; decide) m n K P W play safe

private theorem forced_cheat (m n K : Nat) (W : Matrix Int) (play : Play)
    (tape : List Alpha) (p : Nat) (hp : p < tape.length)
    (bad : ∀ history : List Alpha, history.length = p → cheated m n K W (play history)) :
    anyCheat m n K W play tape = true := by
  induction tape generalizing p play with
  | nil => simp at hp
  | cons a rest ih =>
    rw [anyCheat, Bool.or_eq_true]
    cases p with
    | zero => exact .inl (bad [] rfl)
    | succ p =>
      exact .inr (ih (after play a) p (by simpa using hp)
        fun history h => bad (a :: history) (by simp [h]))

def acceptance (S : List E4) (m n K P : Nat) (W : Matrix Int) (play : Play) :=
  let tapes := tuples (masks K) P
  Frac.ofDiv (tapes.map fun tape => finalCount S m n W (logFolds K play tape)).sum
    (tapes.length * (S.length * S.length^m))

/-- For a fixed session, a single false entry in one epoch suffices to
bound acceptance itself. No range condition is imposed beyond the session. -/
theorem fixed_session_acceptance (m n K P : Nat) (W : Matrix Int) (data : Nat → Panel)
    (safe : ∀ p, p < P → NoWrap m n K W (data p))
    (bad : ∃ p, p < P ∧ ∃ i, i < 2^m ∧ ∃ t, t < K ∧
      (data p).Y i t ≠ mm n W (data p).X i t) :
    let play := fun h : List Alpha => if h.length < P then data h.length else zeroPanel
    acceptance field m n K P W play ≤
      Frac.ofDiv P (255^18) + Frac.ofDiv ((P-1)+m) (P60^4) := by
  intro play
  have range (h : List Alpha) : NoWrap m n K W (play h) := by
    unfold play
    split
    · next hp => exact safe _ hp
    · intro i _ t _
      have hz : mm n W zeroPanel.X i t = 0 := by
        simp only [mm, zeroPanel, Int.mul_zero, sum_zero]
      rw [residual, hz]
      exact (show (0:Int).natAbs < P60 by decide)
  obtain ⟨p,hp,hbad⟩ := bad
  have hit (tape : List Alpha) (len : tape.length = P) :
      anyCheat m n K W play tape = true := by
    apply forced_cheat _ _ _ _ _ _ p (by omega)
    intro h eq
    unfold play
    rw [eq, ite_eq_left hp]
    exact decide_eq_true hbad
  have equal (S : List E4) : acceptance S m n K P W play = failure S m n K P W play := by
    unfold acceptance failure failureUsing failureFor finalCount
    dsimp only
    congr 2
    apply List.map_congr_left
    intro tape ht
    rw [ite_eq_left (hit tape (tuple_length ht))]
  rw [equal]
  exact streaming_coinference_two_sided_collapse_sound _ _ _ _ _ _ range

theorem million_token_error :
    1024 * 1024 = (1048576 : Nat) ∧ 2^16 = (65536 : Nat) ∧
    Frac.ofDiv 1024 (255^18) + Frac.ofDiv ((1024-1)+16) (P60^4) < Frac.twoNeg 130 := by
  decide +kernel

/-! ## Speculative columns

Only sealed panels enter the public transcript. The draft may even have
been multiplied by both CRT keys. No previously released hash is undone. -/

open Spliff.WholeSystemSecurity.ZeroSkip Spliff.SinterVerifier.Splf60V2
open Spliff.UnifiedProtocol (B4_RANK dotR60)

abbrev B4Key (d : Nat) := Fin B4_RANK → Fin 256 → Fin d → Int
abbrev Image := Fin B4_RANK → Fin 256 → Int × Int

def commitColumn {d : Nat} (lo hi : B4Key d) (w : Fin d → Int) : Image :=
  b4Image dense lo hi w ⟨fun _ => true, by simp⟩

def appendColumns {d : Nat} (lo hi : B4Key d) (state : List Image)
    (tokens : List (Fin d → Int)) : List Image :=
  tokens.foldl (fun s w => s ++ [commitColumn lo hi w]) state

def sealPanel (tr : TranscriptV2) (root : List Image → SinterVerifier.Words) (s : List Image) :=
  (root s, tr.absorbRings "folded/u-c".toUTF8 (root s))

private theorem append_eq {d : Nat} (lo hi : B4Key d) (state : List Image)
    (tokens : List (Fin d → Int)) :
    appendColumns lo hi state tokens = state ++ tokens.map (commitColumn lo hi) := by
  induction tokens generalizing state with
  | nil => simp [appendColumns]
  | cons w ws ih =>
    exact (ih (state ++ [commitColumn lo hi w])).trans (by simp)

/-- Both the root and the resumed transcript state agree, for any tree
builder with fixed blinding coins and any starting transcript. -/
theorem b4_column_commit_append_and_rollback {d : Nat} (lo hi : B4Key d)
    (tokens : List (Fin d → Int)) (k : Nat) (hk : k ≤ tokens.length)
    (tr : TranscriptV2) (root : List Image → SinterVerifier.Words) :
    let accepted := appendColumns lo hi [] (tokens.take k)
    let staged := appendColumns lo hi accepted (tokens.drop k)
    staged = tokens.map (commitColumn lo hi) ∧
    staged.take k = accepted ∧ sealPanel tr root (staged.take k) = sealPanel tr root accepted := by
  intro accepted staged
  have complete : staged = tokens.map (commitColumn lo hi) := by
    unfold staged accepted
    rw [append_eq, append_eq, List.nil_append, ← List.map_append, List.take_append_drop]
  have eq : staged.take k = accepted := by
    have len : accepted.length = k := by
      unfold accepted
      rw [append_eq, List.nil_append, List.length_map, List.length_take, Nat.min_eq_left hk]
    unfold staged
    rw [append_eq, List.take_append_of_le_length (Nat.le_of_eq len.symm), ← len, List.take_length]
  exact ⟨complete, eq, congrArg (sealPanel tr root) eq⟩

/-! ## Materialization and replay

The entries below are integers in fixed-size vectors. In particular a log entry
does not contain a function closing over X, Y or the challenge. Only the current
epoch needs live raw witness storage. There are P external records, each with
18(n + 2^m) integers. Replay after γ arrives needs one accumulator per entry. -/

abbrev Snapshot (rows : Nat) := Vector (Vector Int 18) rows

def storeFold (rows : Nat) (X : Matrix Int) : Snapshot rows :=
  Vector.ofFn fun i => Vector.ofFn fun j => X i.val j.val

def record (m n K : Nat) (e : Panel) (a : Alpha) :=
  let z := fold K e a
  (storeFold n z.X, storeFold (2^m) z.Y)

abbrev Buffer (rows K : Nat) := Vector (Vector Int K) rows

def buffer (rows K : Nat) (X : Matrix Int) : Buffer rows K :=
  Vector.ofFn fun i => Vector.ofFn fun t => X i.val t.val

def compress {rows K : Nat} (b : Buffer rows K) (a : Alpha) : Snapshot rows :=
  Vector.ofFn fun i => Vector.ofFn fun j =>
    total K fun t => if h : t < K then b[i.val][t] * coeff a t j.val else 0

private theorem compress_eq (rows K : Nat) (X : Matrix Int) (a : Alpha) :
    compress (buffer rows K X) a = storeFold rows (mm K X (coeff a)) := by
  apply Vector.ext
  intro i hi
  simp only [compress, storeFold, Vector.getElem_ofFn]
  apply Vector.ext
  intro j hj
  simp only [Vector.getElem_ofFn, mm]
  apply total_congr
  intro t ht
  simp only [dite_eq_left ht, buffer, Vector.getElem_ofFn]

/-- The raw inputs to an emission occupy at most 1024(n + M) integer
coordinates, regardless of P. Output is two materialized snapshots. -/
theorem bounded_witness_buffer (m n K : Nat) (hK : K ≤ 1024) (e : Panel) (a : Alpha) :
    (n + 2^m) * K ≤ (n + 2^m) * 1024 ∧
    (compress (buffer n K e.X) a, compress (buffer (2^m) K e.Y) a) = record m n K e a := by
  exact ⟨Nat.mul_le_mul_left _ hK, by rw [compress_eq, compress_eq]; rfl⟩

def replayStar {rows : Nat} (log : List (Snapshot rows)) (γ : E4)
    (i : Fin rows) (j : Fin 18) :=
  log.reverse.foldl (fun acc z => embedE4 z[i.val][j.val] + γ * acc) 0

theorem replay_star_eq (rows : Nat) (get : Panel → Matrix Int) (zs : List Panel)
    (γ : E4) (i : Fin rows) (j : Fin 18) :
    replayStar (zs.map fun z => storeFold rows (get z)) γ i j =
      star get zs γ i.val j.val := by
  rw [replayStar, List.foldl_reverse]
  induction zs with
  | nil => rfl
  | cons z zs ih =>
    rw [List.map_cons, List.foldr_cons, ih]
    simp only [storeFold, Vector.getElem_ofFn, star, List.length_cons, horner,
      List.getD_cons_zero, List.getD_cons_succ]

/-- Appending a materialized output record is sufficient for each epoch.
The external log need not retain any raw panel or local mask. -/
theorem streaming_log_eq (m n K : Nat) (play : Play) (a : Alpha) (rest : List Alpha) :
    let pack := fun z : Panel => (storeFold n z.X, storeFold (2^m) z.Y)
    (logFolds K play (a :: rest)).map pack =
      record m n K (play []) a :: (logFolds K (after play a) rest).map pack := by
  rfl

/-- One concrete sufficient range check for the no-wrap premise. -/
theorem nowrap_of_bounds (m n K : Nat) (W : Matrix Int) (e : Panel) (w x y : Nat)
    (hw : ∀ i, i < 2^m → ∀ k, k < n → (W i k).natAbs ≤ w)
    (hx : ∀ k, k < n → ∀ t, t < K → (e.X k t).natAbs ≤ x)
    (hy : ∀ i, i < 2^m → ∀ t, t < K → (e.Y i t).natAbs ≤ y)
    (room : y + n * (w*x) < P60) : NoWrap m n K W e := by
  intro i hi t ht
  have aux (d : Nat) (hd : d ≤ n) : (mm d W e.X i t).natAbs ≤ d * (w*x) := by
    induction d with
    | zero => simp [mm, total]
    | succ d ih =>
      rw [mm, total, Nat.succ_mul]
      apply Nat.le_trans (Int.natAbs_add_le _ _)
      apply Nat.add_le_add (ih (by omega))
      rw [Int.natAbs_mul]
      exact Nat.mul_le_mul (hw i hi d hd) (hx d hd t ht)
  exact Nat.lt_of_le_of_lt (Nat.le_trans (Int.natAbs_sub_le _ _)
    (Nat.add_le_add (hy i hi t ht) (aux n (Nat.le_refl _)))) room

/-! ## One PM60 model key

A layout decodes the signed and structurally zero weights from a bit-plane
opening. It is fixed with the key. Two bit openings of the pinned image
coincide or differ by a named kernel vector of the key. -/

open Spliff.FastHidingPcs (InnerMsisCollision IsBit1Int)
open Spliff.PaperProofs (intToRq)

abbrev Bits (blocks width : Nat) := Fin blocks → Fin width → Fin 64 → Int

def ModelOpens {blocks width : Nat} (A : Fin 12 → Fin width → R60)
    (T : Fin blocks → Fin 12 → R60) (w : Bits blocks width) :=
  (∀ j i k, IsBit1Int (w j i k)) ∧
  ∀ j r, dotR60 (A r) (fun i => intToRq P60 64 (w j i)) = T j r

/-- On some block, `opened - original` is a nonzero kernel vector of the
key with entries in `[-2, 2]`. -/
def ModelCollision {blocks width : Nat} (A : Fin 12 → Fin width → R60)
    (original opened : Bits blocks width) : Prop :=
  ∃ j, ∃ col : InnerMsisCollision 12 width A 2,
    col.v = fun i k => opened j i k - original j i k

/-- A second bit opening of the pinned image is the model's own, so that it
fixes the entire vector V for all epochs and all 18 equations, or it differs
from the model by the kernel vector of `ModelCollision`. -/
theorem pm60_single_weight_opening
    {blocks width : Nat} {A : Fin 12 → Fin width → R60} {T : Fin blocks → Fin 12 → R60}
    {original opened : Bits blocks width}
    (model : ModelOpens A T original) (proof : ModelOpens A T opened) :
    opened = original ∨ ModelCollision A original opened := by
  by_cases same : opened = original
  · exact .inl same
  right
  have ne : ∃ j i k, opened j i k ≠ original j i k :=
    Classical.byContradiction fun none => same (funext fun j => funext fun i => funext fun k =>
      Classical.byContradiction fun h => none ⟨j, i, k, h⟩)
  obtain ⟨j, i, k, h⟩ := ne
  exact ⟨j, FastHidingPcs.digit_openings_collide (mode := .oneBit) (model.1 j) (proof.1 j)
    (model.2 j) (proof.2 j) ⟨i, k, h⟩⟩

/-- Equal openings never collide, whatever the key. -/
theorem not_modelCollision_self {blocks width : Nat} (A : Fin 12 → Fin width → R60)
    (w : Bits blocks width) : ¬ ModelCollision A w w := by
  rintro ⟨j, col, h⟩
  obtain ⟨i, k, ne⟩ := col.nonzero
  rw [h] at ne
  exact ne (Int.sub_self _)


private theorem map_sum_mono {A : Type} (L : List A) (f g : A → Nat) (h : ∀ a, f a ≤ g a) :
    (L.map f).sum ≤ (L.map g).sum := by
  induction L with
  | nil => exact Nat.le_refl _
  | cons a l ih => exact Nat.add_le_add (h a) ih

private theorem failure_mono (S : List E4) (m n K P : Nat) (W : Matrix Int) (play : Play)
    (f g : List Alpha → E4 → List E4 → Bool)
    (h : ∀ tape γ r, f tape γ r → g tape γ r) :
    failureFor S m n K P W play f ≤ failureFor S m n K P W play g := by
  have mono {x y d : Nat} (le : x ≤ y) : Frac.ofDiv x d ≤ Frac.ofDiv y d := by
    unfold Frac.ofDiv
    split
    · exact Nat.mul_le_mul_right _ le
    · exact Frac.le_refl _
  apply mono
  apply map_sum_mono
  intro tape
  split
  · apply map_sum_mono
    intro γ
    exact subcount _ _ _ (fun r _ => h tape γ r)
  · exact Nat.le_refl _

/-- The opening can depend on every challenge. A failed PCS check returns
none. For an accepted proof the opening interface supplies its bit witness. -/
def checkModel {blocks width : Nat} (decode : Bits blocks width → Matrix Int)
    (submit : List Alpha → E4 → List E4 → Option (Bits blocks width))
    (n K : Nat) (play : Play) (tape : List Alpha) (γ : E4) (r : List E4) : Bool :=
  match submit tape γ r with
  | none => false
  | some w => checkOpening n (weightOpening (decode w) r) (logFolds K play tape) γ r

/-- The opening submitted at these coins is not the model's. -/
noncomputable def strays {blocks width : Nat} (original : Bits blocks width)
    (submit : List Alpha → E4 → List E4 → Option (Bits blocks width))
    (tape : List Alpha) (γ : E4) (r : List E4) : Bool :=
  match submit tape γ r with
  | none => false
  | some w => @decide (w ≠ original) (Classical.propDecidable _)

private theorem filter_or_le {A : Type} (L : List A) (p q : A → Bool) :
    (L.filter fun x => p x || q x).length ≤ (L.filter p).length + (L.filter q).length := by
  induction L with
  | nil => simp
  | cons a l ih =>
    simp only [List.filter_cons]
    cases p a <;> cases q a <;> simp <;> omega

private theorem map_sum_le_add {A : Type} (L : List A) (f g h : A → Nat)
    (le : ∀ a, f a ≤ g a + h a) : (L.map f).sum ≤ (L.map g).sum + (L.map h).sum := by
  induction L with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    have := le a
    omega

private theorem ofDiv_le_add {x y z d : Nat} (h : x ≤ y + z) :
    Frac.ofDiv x d ≤ Frac.ofDiv y d + Frac.ofDiv z d := by
  rw [Frac.le_def]
  by_cases hd : 0 < d
  · simp only [Frac.ofDiv, dite_eq_left hd]
    change x * (d * d) ≤ (y * d + z * d) * d
    calc x * (d * d) ≤ (y + z) * (d * d) := Nat.mul_le_mul_right _ h
      _ = (y * d + z * d) * d := by simp only [Nat.add_mul, Nat.mul_assoc]
  · simp only [Frac.ofDiv, dite_eq_right hd]
    decide

/-- A union of two acceptance events fails at most as often as both together. -/
private theorem failure_union (S : List E4) (m n K P : Nat) (W : Matrix Int) (play : Play)
    (f g : List Alpha → E4 → List E4 → Bool) :
    failureFor S m n K P W play (fun tape γ r => f tape γ r || g tape γ r) ≤
      failureFor S m n K P W play f + failureFor S m n K P W play g := by
  apply ofDiv_le_add
  apply map_sum_le_add
  intro tape
  split
  · apply map_sum_le_add
    intro γ
    exact filter_or_le _ _ _
  · exact Nat.le_refl _

/-- Session bound for the pinned PM60 image. The opening can depend on every
challenge. Acceptance together with a false token has probability at most the
error of the interactive test plus the probability, over the same coins, that
the submitted opening is not the model's. Every such opening differs from the
model by the kernel vector of `ModelCollision`. The caller supplies the opened
views, not a byte-level extractor. -/
theorem pm60_session_sound
    {blocks width : Nat} {A : Fin 12 → Fin width → R60} {T : Fin blocks → Fin 12 → R60}
    (decode : Bits blocks width → Matrix Int) {original : Bits blocks width}
    (model : ModelOpens A T original)
    (submit : List Alpha → E4 → List E4 → Option (Bits blocks width))
    (opened : ∀ tape γ r w, submit tape γ r = some w → ModelOpens A T w)
    (m n K P : Nat) (play : Play)
    (safe : ∀ history, NoWrap m n K (decode original) (play history)) :
    failureFor field m n K P (decode original) play (checkModel decode submit n K play) ≤
        Frac.ofDiv P (255^18) + Frac.ofDiv ((P-1)+m) (P60^4) +
          failureFor field m n K P (decode original) play (strays original submit) ∧
    ∀ tape γ r w, submit tape γ r = some w → w ≠ original → ModelCollision A original w := by
  refine ⟨?_, fun tape γ r w sent ne =>
    (pm60_single_weight_opening model (opened tape γ r w sent)).resolve_left ne⟩
  apply Frac.le_trans _ (Frac.add_le_add
    (streaming_coinference_two_sided_collapse_sound _ _ _ P _ _ safe) (Frac.le_refl _))
  apply Frac.le_trans _ (failure_union field m n K P (decode original) play
    (fun tape => verify n (decode original) (logFolds K play tape)) (strays original submit))
  apply failure_mono
  intro tape γ r
  unfold checkModel strays
  cases h : submit tape γ r with
  | none => simp
  | some w =>
    simp only [Bool.or_eq_true]
    intro pass
    by_cases same : w = original
    · rw [same] at pass
      exact .inl pass
    · exact .inr (@decide_eq_true _ (Classical.propDecidable _) same)

/-! ## Top-k routing, including deterministic tie breaking -/

structure Route (experts k : Nat) where
  score : Fin experts → Int
  b : Fin experts → Int
  cut : Int
  margin : Fin experts → Nat
  bit : ∀ e, b e = 0 ∨ b e = 1
  count : ((List.finRange experts).map b).sum = (k : Int)
  cutoff : ∀ e, (experts : Int) * score e - e.val - cut =
    b e * (2 * (margin e : Int) + 1) - margin e - 1

variable {experts k : Nat}

def active (r : Route experts k) (e : Fin experts) : Bool := decide (r.b e = 1)

private theorem threshold (r : Route experts k) (e : Fin experts) :
    active r e = true ↔ r.cut ≤ (experts : Int) * r.score e - e.val := by
  have h := r.cutoff e
  rcases r.bit e with he | he <;> simp [active, he] at h ⊢ <;> omega

/-- Every selected score dominates every rejected score. Ties go to
the lower index. The count follows from the sum of the binary selectors. -/
theorem route_top_k (r : Route experts k) :
    ((List.finRange experts).filter (active r)).length = k ∧
    ((List.finRange experts).filter (fun e => !active r e)).length = experts - k ∧
    ∀ e f, active r e → active r f = false →
      r.score f < r.score e ∨ (r.score e = r.score f ∧ e.val < f.val) := by
  have counts (l : List (Fin experts)) :
      (l.map r.b).sum = ((l.filter (active r)).length : Int) ∧
      (l.filter (active r)).length + (l.filter (fun e => !active r e)).length = l.length := by
    induction l with
    | nil => simp
    | cons a l ih =>
      rcases r.bit a with h | h <;>
        simp [active, h] at ih ⊢ <;> omega
  have h := counts (List.finRange experts)
  rw [r.count, List.length_finRange] at h
  refine ⟨by omega, by omega, ?_⟩
  intro e f he hf
  have win := (threshold r e).mp he
  have lose : ¬r.cut ≤ (experts : Int) * r.score f - f.val := by
    intro hge
    have := (threshold r f).mpr hge
    simp [hf] at this
  by_cases lt : r.score f < r.score e
  · exact .inl lt
  by_cases eq : r.score e = r.score f
  · rw [eq] at win
    exact .inr ⟨eq,by omega⟩
  have gap := Int.mul_le_mul_of_nonneg_left (show r.score e + 1 ≤ r.score f by omega)
    (show 0 ≤ (experts : Int) by omega)
  rw [Int.mul_add, Int.mul_one] at gap
  omega

theorem moe_eight_of_256 (r : Route 256 8) :
    ((List.finRange 256).filter (fun e => !active r e)).length = 248 ∧
    248 * 100000 = 96875 * (256 : Nat) :=
  ⟨(route_top_k r).2.1, by decide⟩

def gated (routes : Nat → Route experts k) (X : Matrix Int) (e : Fin experts) : Matrix Int :=
  fun i t => (routes t).b e * (X i t + 128)

/-- Branch before touching any coordinate of X or α. The false branch
returns the old accumulator unchanged, including on biased input data. -/
def addColumn (enabled : Bool) (acc : Matrix Int) (x a : Nat → Int) : Matrix Int :=
  if enabled then fun i j => acc i j + (x i + 128) * a j else acc

def skipFold (routes : Nat → Route experts k) (X : Matrix Int) (e : Fin experts)
    (a : Alpha) : Nat → Matrix Int
  | 0 => fun _ _ => 0
  | t+1 => addColumn (active (routes t) e) (skipFold routes X e a t)
      (fun i => X i t) (coeff a t)

theorem deselected_column (routes : Nat → Route experts k) (X : Matrix Int)
    (e : Fin experts) (t : Nat) (off : active (routes t) e = false) :
    (∀ i, gated routes X e i t = 0) ∧
    (∀ acc a, addColumn (active (routes t) e) acc (fun i => X i t) a = acc) ∧
    (∀ a, skipFold routes X e a (t+1) = skipFold routes X e a t) := by
  have h0 : (routes t).b e = 0 := by
    rcases (routes t).bit e with h | h
    · exact h
    · simp [active,h] at off
  exact ⟨fun i => by simp [gated,h0], fun _ _ => by simp [addColumn,off],
    fun _ => by rw [skipFold,off]; rfl⟩

theorem gated_fold_eq (routes : Nat → Route experts k) (X : Matrix Int)
    (e : Fin experts) (a : Alpha) (K : Nat) :
    skipFold routes X e a K = mm K (gated routes X e) (coeff a) := by
  induction K with
  | zero => rfl
  | succ t ih =>
    rw [skipFold, ih]
    funext i j
    rcases (routes t).bit e with h | h <;>
      simp [mm, total, gated, active, addColumn, h]

/-- The plan concerns pre-encoding columns. Applying it to biased or
masked digits themselves would require a fresh proof that they are zero. -/
def gatedPlan (routes : Nat → Route experts k) (X : Matrix Int) (e : Fin experts)
    (K i : Nat) : Plan (fun t : Fin K => gated routes X e i t.val) 0 where
  keep t := active (routes t.val) e
  omitted t h := (deselected_column routes X e t.val h).1 i

/-- A shared receipt encoder receives the folded matrix, all grids and
the squeezed transcript. The same fixed randomness is used in both runs. -/
def receipt (draw : ByteArray → E4) (start : Matrix Int → Arithmetic → TranscriptV2)
    (rounds : Matrix Int → List (Arithmetic → History → ByteArray × List E4))
    (encode : Matrix Int → Arithmetic → History → ByteArray)
    (Z : Matrix Int) (arith : Arithmetic) :=
  encode Z arith (replay arith draw (start Z) (rounds Z))

/-- Equality of the fold, every transcript byte and the entire receipt,
even when future rounds depend on the preceding challenges. -/
theorem moe_zero_skip_bytes (routes : Nat → Route experts k) (X : Matrix Int)
    (e : Fin experts) (a : Alpha) (K : Nat)
    (draw : ByteArray → E4) (start : Matrix Int → Arithmetic → TranscriptV2)
    (rounds : Matrix Int → List (Arithmetic → History → ByteArray × List E4))
    (encode : Matrix Int → Arithmetic → History → ByteArray) :
    let skipped := skipFold routes X e a K
    let full := mm K (gated routes X e) (coeff a)
    skipped = full ∧
    (replay sparse draw (start skipped) (rounds skipped)).transcript =
      (replay dense draw (start full) (rounds full)).transcript ∧
    receipt draw start rounds encode skipped sparse = receipt draw start rounds encode full dense := by
  rw [gated_fold_eq, arithmetic_eq]
  exact ⟨rfl,rfl,rfl⟩

/-! ## Size of one direct hiding receipt

SPLF60 v2 with one table, one masked root, no cascade, and V packed
four E4 values per 120-byte round pair. The public statement (ordered
tokens and epoch boundaries) and the pinned key are separate inputs.
This is a bound from the format and the terminal norm check. It does
not use a statistical estimate of typical Rice compression. -/

def zigzag (x : Int) := if x < 0 then 2*x.natAbs - 1 else 2*x.natAbs
def quotients (s : Nat) (xs : List Int) := (xs.map fun x => zigzag x / s).sum
def normSq (xs : List Int) := (xs.map fun x => x.natAbs * x.natAbs).sum

private theorem two_product (a b : Nat) : 2*a*b ≤ a*a + b*b := by
  have aux (x y : Nat) (h : x ≤ y) : 2*x*y ≤ x*x + y*y := by
    have t := Nat.mul_le_mul_left (y-x) h
    rw [Nat.sub_mul, Nat.sub_mul] at t
    have e := Nat.mul_le_mul_right x h
    have f := Nat.mul_le_mul_right y h
    rw [Nat.mul_comm y x] at e t
    rw [Nat.mul_assoc]
    omega
  rcases Nat.le_total a b with h | h
  · exact aux a b h
  · rw [Nat.mul_right_comm, Nat.add_comm]; exact aux b a h

private theorem rice_bound (s : Nat) (xs : List Int) :
    quotients s xs * (s*s) ≤ normSq xs + xs.length * (s*s) := by
  induction xs with
  | nil => simp [quotients,normSq]
  | cons x xs ih =>
    have zz : zigzag x ≤ 2*x.natAbs := by unfold zigzag; split <;> omega
    have q : (zigzag x / s) * (s*s) ≤ x.natAbs*x.natAbs + s*s := by
      rw [← Nat.mul_assoc]
      exact Nat.le_trans (Nat.mul_le_mul_right s
        (Nat.le_trans (Nat.div_mul_le_self _ _) zz)) (two_product _ _)
    change (zigzag x / s + quotients s xs) * (s*s) ≤
      (x.natAbs*x.natAbs + normSq xs) + (xs.length+1)*(s*s)
    rw [Nat.add_mul, Nat.succ_mul]
    omega

def wireBytes (tag rounds n exceptions : Nat) (xs : List Int) :=
  let rank := profileRank tag
  let b := profileRiceK tag
  let riceBits := xs.length * (b+1) + quotients (2^b) xs
  76 + 48 + 336*rank + 2 + 120*(rounds + 1 + (n+3)/4) + 2 + 1440 + 36 +
    32 + (8*rank + 2 + 2*exceptions) + (riceBits + 7)/8

/-- Sufficient dimensions for the direct profiles CompactZk, ZeroAbortZk
and StatisticalLhlZk. Width counts data *and* masking rings. This theorem
also covers the worst case of a hint exception at every root coefficient. -/
theorem hiding_receipt_size (tag rounds n width exceptions : Nat) (xs : List Int)
    (profile : 1 ≤ tag ∧ tag ≤ 3) (hr : rounds ≤ 20) (hn : n ≤ 48)
    (hw : width ≤ 259) (he : exceptions ≤ 64 * profileRank tag)
    (len : xs.length = width * 64)
    (norm : normSq xs ≤ 2 * (width + profileRank tag) * 64 * 2^(2 * profileRiceK tag)) :
    wireBytes tag rounds n exceptions xs < 90 * 1024 ∧
    (width ≤ 179 → wireBytes tag rounds n exceptions xs < 60 * 1024) := by
  have caps : profileRank tag ≤ 26 ∧ profileRiceK tag ≤ 26 := by
    have ht : tag = 1 ∨ tag = 2 ∨ tag = 3 := by omega
    rcases ht with rfl | rfl | rfl <;> decide
  let s := 2^profileRiceK tag
  have hs : 0 < s := Nat.pow_pos (by decide)
  have bound : quotients s xs ≤ 2 * (width + profileRank tag) * 64 + xs.length := by
    apply Nat.le_of_mul_le_mul_right _ (Nat.mul_pos hs hs)
    rw [Nat.add_mul]
    apply Nat.le_trans (rice_bound s xs)
    apply Nat.add_le_add_right
    rw [Nat.two_mul (profileRiceK tag), Nat.pow_add] at norm
    exact norm
  have bits := Nat.mul_le_mul_left xs.length (Nat.add_le_add_right caps.2 1)
  unfold s at bound
  unfold wireBytes
  dsimp only
  omega

/-! ## One joint check for routed experts -/

structure Routed (experts k : Nat) where
  routes : Nat → Route experts k
  X : Matrix Int
  Y : Matrix Int

/-- The layout assigns an expert and a local input index to each row.
All expert blocks use the same 18 masks and a single model matrix. -/
def packed (layout : Nat → Fin experts × Nat) (u : Routed experts k) : Panel :=
  ⟨fun i => gated u.routes u.X (layout i).1 (layout i).2, u.Y⟩

def packedFold (layout : Nat → Fin experts × Nat) (K : Nat)
    (u : Routed experts k) (a : Alpha) : Panel :=
  ⟨fun i => skipFold u.routes u.X (layout i).1 a K (layout i).2, mm K u.Y (coeff a)⟩

def routedLog (layout : Nat → Fin experts × Nat) (K : Nat)
    (play : List Alpha → Routed experts k) : List Alpha → List Panel
  | [] => []
  | a :: rest => packedFold layout K (play []) a ::
      routedLog layout K (fun history => play (a :: history)) rest

private theorem routed_eq (layout : Nat → Fin experts × Nat) (K : Nat)
    (play : List Alpha → Routed experts k) :
    routedLog layout K play = logFolds K (packed layout ∘ play) := by
  funext tape
  induction tape generalizing play with
  | nil => rfl
  | cons a rest ih =>
    have step : packedFold layout K (play []) a = fold K (packed layout (play [])) a := by
      unfold packedFold
      simp only [gated_fold_eq]
      rfl
    rw [routedLog, step, ih, logFolds]
    rfl

/-- The sparse implementation has the same sealed log and transcript bytes
and inherits the *single* session bound, without a factor for the number of
experts. The receipt encoder can include the entire challenge replay. -/
theorem moe_selection_gated_collapse_sound (m n K P : Nat) (W : Matrix Int)
    (layout : Nat → Fin experts × Nat) (play : List Alpha → Routed experts k)
    (safe : ∀ history, NoWrap m n K W (packed layout (play history))) :
    let full := packed layout ∘ play
    let skipped := routedLog layout K play
    (∀ tape, skipped tape = logFolds K full tape) ∧
    (∀ (emit : List Panel → Arithmetic → ByteArray) tape,
      emit (skipped tape) sparse = emit (logFolds K full tape) dense) ∧
    failureUsing field m n K P W full skipped ≤
      Frac.ofDiv P (255^18) + Frac.ofDiv ((P-1)+m) (P60^4) := by
  rw [routed_eq, arithmetic_eq]
  exact ⟨fun _ => rfl, fun _ _ => rfl,
    streaming_coinference_two_sided_collapse_sound _ _ _ _ _ _ safe⟩

/-! ## Fixed-layout direct closing argument

The bounded application layout commits eight basis states once. An epoch
selects columns of that basis. A repeated visit contributes once for every
occurrence. The distributional assumptions on terminal masking are the
ones in ZK.ReceiptLaws, including fixed challenges and fresh pads. -/

/-- D(Pα) = (DP)α for an arbitrary selection matrix, including repetitions. -/
theorem fold_selected_basis (states K : Nat) (D P : Matrix Int) (a : Alpha) :
    mm states D (mm K P (coeff a)) = mm K (mm states D P) (coeff a) :=
  mm_assoc ..

/-- Bit-plane layout for the finite-context checkpoint. The signed projections
have bits + 10 bits. Each expert uses a selector, a pivot, a margin, four
selected bytes, a ReLU and a product. -/
def basisRings (bits layers : Nat) :=
  let b := bits + 10
  let perLayer := 4*8 + 16*b + (b+3) + 4*(1+1+(b+3)+4*8+7+15) + 4*9
  layers * bits + 8 * ((layers * perLayer + 63) / 64)

/-- One masked, unlinked terminal opening with the V suffix. The sizes
are independent of the number of visits to the eight basis states.
The hiding laws concern the masked proof, with V treated as disclosed. -/
theorem single_hiding_close (p : V03.Ordinary) (bits layers rounds exceptions : Nat)
    (xs : List Int) (profile : p.tag ≤ 3)
    (shape : (bits = 4 ∧ (layers = 1 ∨ layers = 2)) ∨ (bits = 14 ∧ layers = 1))
    (hr : rounds ≤ 20) (he : exceptions ≤ 64 * profileRank p.tag)
    (len : xs.length = (basisRings bits layers + bankWidth p.tag rounds) * 64)
    (norm : normSq xs ≤ 2 * (basisRings bits layers + bankWidth p.tag rounds +
      profileRank p.tag) * 64 * 2^(2 * profileRiceK p.tag)) :
    let r := V03.Receipt.direct p false
    V03.terminalColumns r.columns = some 1 ∧ ZK.ReceiptLaws r ∧
    wireBytes p.tag rounds (24*layers) exceptions xs < 90*1024 ∧
    (layers = 1 → p.tag ≤ 2 → wireBytes p.tag rounds (24*layers) exceptions xs < 60*1024) := by
  intro r
  obtain ⟨layout,laws⟩ := ZK.spliff_v03_zk_everywhere.2.1 r
  have dims : 24 * layers ≤ 48 ∧ basisRings bits layers ≤ 160 ∧
      (layers = 1 → basisRings bits layers ≤ 118) := by
    rcases shape with ⟨rfl,rfl|rfl⟩ | ⟨rfl,rfl⟩ <;> decide
  have pads : 1 ≤ p.tag ∧ bankWidth p.tag rounds ≤ 99 ∧
      (p.tag ≤ 2 → bankWidth p.tag rounds ≤ 59) := by
    cases p <;> simp [V03.Ordinary.tag,bankWidth,profileSecretRings] <;> split <;> omega
  obtain ⟨big,small⟩ := hiding_receipt_size _ _ _ _ _ xs ⟨pads.1,profile⟩ hr dims.1
    (show basisRings bits layers + bankWidth p.tag rounds ≤ 259 by omega) he len norm
  exact ⟨layout.2.2.1, laws, big, fun h g =>
    small (Nat.le_trans (Nat.add_le_add (dims.2.2 h) (pads.2.2 g)) (by decide))⟩

end Spliff.CoInference
