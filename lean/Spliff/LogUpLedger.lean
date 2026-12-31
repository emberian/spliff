import Spliff.PcsSoundness

/-!
# The terminal LogUp linear form

The form in `pcs/layers/logup.rs` combines three equations on the same
unfolded words. Work at the coefficient inner product, after the last
linear sumcheck. The two draws occur after the parent, hidden claim,
ledger and terminal point have been fixed.
-/
namespace Spliff.FastHidingPcs.LogUp.Ledger

open PositiveConeGram.SchwartzZippel Spliff.SingleRingZeroBridge Spliff.UnifiedProtocol
open Lean.Grind
attribute [local instance] Semiring.natCast Ring.intCast

set_option autoImplicit false
set_option maxHeartbeats 600000
set_option maxRecDepth 4096

variable {rank width riceK column n : Nat} {term : Fin rank → Fin width → R60}

private theorem affineTotal (n : Nat) (f g : Nat → E4) (a b : E4) :
    total n (fun i => a * f i + b * g i) = a * total n f + b * total n g := by
  induction n with
  | zero => simp only [total, Semiring.mul_zero, Semiring.add_zero]
  | succ n ih => rw [total, ih, total, total]; grind only

private theorem splitTotal (m n : Nat) (f : Nat → E4) :
    total (m + n) f = total m f + total n (fun i => f (m + i)) := by
  induction n with
  | zero => rw [Nat.add_zero, total, Semiring.add_zero]
  | succ n ih => rw [Nat.add_succ, total, ih, total, Semiring.add_assoc]

/-- The γ term is constant across the *whole* cube, even on padding. -/
private def weigh (r : List E4) (mix : E4) (start : Nat) (xs : List Row) :=
  total xs.length fun i =>
    let x := xs[i]?.getD (0, 0)
    eqBasis r (start + i) * (x.2 + mix * embedF4 x.1)

private theorem weigh_append (r : List E4) (mix : E4) (k : Nat) (xs ys : List Row) :
    weigh r mix k (xs ++ ys) =
      weigh r mix k xs + weigh r mix (k + xs.length) ys := by
  unfold weigh
  rw [List.length_append, splitTotal]
  congr 1
  · apply total_congr
    intro i hi
    rw [List.getElem?_append_left hi]
  · apply total_congr
    intro i _
    rw [List.getElem?_append_right (by omega), Nat.add_sub_cancel_left, Nat.add_assoc]

private theorem weigh_pad (r : List E4) (mix : E4) (k m : Nat) :
    weigh r mix k (List.replicate m (0, 0)) = 0 := by
  unfold weigh
  rw [List.length_replicate]
  refine (total_congr (g := fun _ => (0 : E4)) ?_).trans ?_
  · intro i hi
    rw [List.getElem?_eq_getElem (by simpa using hi)]
    simp only [List.getElem_replicate, Option.getD_some, embedF4_zero,
      Semiring.mul_zero, Semiring.add_zero]
  · induction m with
    | zero => rfl
    | succ m ih => rw [total, ih, Semiring.add_zero]

private theorem weigh_mle (xs : List Row) (γ mix : E4) (r : List E4)
    (dim : xs.length = 2 ^ r.length) :
    mle (fun i => (xs[i]?.getD (0, 0)).2 +
      mix * (γ + embedF4 (xs[i]?.getD (0, 0)).1)) r =
    weigh r mix 0 xs + mix * γ := by
  let f := fun i : Nat => (xs[i]?.getD (0, 0)).2 + mix * embedF4 (xs[i]?.getD (0, 0)).1
  have shift : (fun i : Nat => (xs[i]?.getD (0, 0)).2 +
        mix * (γ + embedF4 (xs[i]?.getD (0, 0)).1)) = fun i => f i + mix * γ := by
    funext i
    unfold f
    grind only
  rw [shift, mle_lin r f (fun _ => γ) mix, mle_const, mle_eq_total_eqBasis]
  simp only [weigh, dim, Nat.zero_add, f]

/-- Low and high planes are adjacent, hence the least significant
coordinate interpolates their respective weights 1 and α. -/
def planeFixed (N : Nat) (α : E4) (r : List E4) : E4 :=
  match r with
  | [] => 0
  | x :: rest => (1 - x + x * α) * total N (eqBasis rest)

private def interleaved (N : Nat) (w : Nat → F) (α : E4) : List Row :=
  (List.range N).flatMap fun i => [(w (2*i), 1), (w (2*i+1), α)]

private theorem interleaved_length (N : Nat) (w : Nat → F) (α : E4) :
    (interleaved N w α).length = 2*N := by
  induction N with
  | zero => rfl
  | succ n ih =>
    unfold interleaved at *
    rw [List.range_succ, List.flatMap_append, List.length_append, ih]
    simp [Nat.mul_succ]

def digitDot (w : Nat → F) (r : List E4) (factor : E4) (N : Nat) :=
  total (2*N) fun i => factor * eqBasis r i * embedF4 (w i)

private theorem weigh_digits (w : Nat → F) (r : List E4) (α mix batch : E4)
    (nonempty : r ≠ []) (N : Nat) :
    batch * weigh r mix 0 (interleaved N w α) =
      batch * planeFixed N α r + digitDot w r (batch * mix) N := by
  cases r with
  | nil => contradiction
  | cons x r =>
    induction N with
    | zero =>
      change batch * 0 = batch * ((1 - x + x * α) * 0) + 0
      grind only
    | succ m ih =>
      have step : interleaved (m+1) w α = interleaved m w α ++
          [(w (2*m), 1), (w (2*m+1), α)] := by
        simp only [interleaved, List.range_succ, List.flatMap_append, List.flatMap_cons,
          List.flatMap_nil, List.append_nil]
      rw [step, weigh_append, interleaved_length, Nat.zero_add, Semiring.left_distrib, ih]
      have pair : weigh (x :: r) mix (2*m) [(w (2*m), 1), (w (2*m+1), α)] =
          eqBasis (x :: r) (2*m) * (1 + mix * embedF4 (w (2*m))) +
          eqBasis (x :: r) (2*m+1) * (α + mix * embedF4 (w (2*m+1))) := by
        simp [weigh, total]
        grind only
      rw [pair]
      unfold digitDot planeFixed
      simp only [show 2*(m+1) = 2*m+1+1 by omega, total]
      simp only [eqBasis, show 2*m % 2 = 0 by omega, show 2*m / 2 = m by omega,
        show (2*m+1) % 2 = 1 by omega, show (2*m+1) / 2 = m by omega, ↓reduceIte,
        show ¬ (1 = 0) by decide]
      grind only

variable (l : Tail term riceK column n)

/-- Histograms occupy one row per bin in the tree. Their linear form
uses two consecutive *words* per bin in the committed vector. -/
private def debits (N bound off : Nat) (a : E4) : List Row :=
  (tableRows bound (fun j : Fin N => l.count (off + j.val))).map
    fun x => (x.1, -a * x.2)

private theorem debits_length (N bound off : Nat) (a : E4) :
    (debits l N bound off a).length = N := by simp [debits, tableRows]

def binValue (bound j : Nat) := embedF4 (Int.cast ((j : Int) - bound))

def binFixed (r : List E4) (mix : E4) (start bound N : Nat) :=
  total N fun j => eqBasis r (start+j) * mix * binValue bound j

def countDot (r : List E4) (batch a : E4) (start off N : Nat) :=
  total N fun j =>
    let w := -(batch * eqBasis r (start+j) * a)
    let k := 2 * (l.logical * 64 + (off+j))
    w * embedF4 (l.words k) + w * embedF4 4096 * embedF4 (l.words (k+1))

private theorem weigh_histogram (r : List E4) (mix batch a : E4) (start off bound N : Nat) :
    batch * weigh r mix start (debits l N bound off a) =
      batch * binFixed r mix start bound N + countDot l r batch a start off N := by
  unfold weigh binFixed countDot
  rw [debits_length]
  generalize h : debits l N bound off a = xs
  have read (j : Nat) (hj : j < N) :
      xs[j]?.getD (0, 0) =
        (Int.cast ((j : Int) - bound), -a * embedF4 (l.count (off+j))) := by
    subst xs
    rw [List.getElem?_eq_getElem (by rw [debits_length]; exact hj)]
    simp [debits, tableRows, entry]
  suffices gen : ∀ m, m ≤ N →
      batch * total m (fun i =>
        let x := xs[i]?.getD (0, 0)
        eqBasis r (start+i) * (x.2 + mix * embedF4 x.1)) =
      batch * binFixed r mix start bound m + countDot l r batch a start off m from
    gen N (Nat.le_refl _)
  intro m
  induction m with
  | zero => intro; simp [binFixed, countDot, total, Semiring.mul_zero, Semiring.add_zero]
  | succ m ih =>
    intro hm
    rw [total, Semiring.left_distrib, ih (by omega), read m (by omega)]
    unfold binFixed countDot
    simp only [total]
    simp only [Tail.count, embedF4_add, embedF4_mul, binValue]
    grind only

def fixed (α γ mix : E4) (point : List E4) :=
  let N := l.logical * 64
  planeFixed N α point + mix * γ +
    binFixed point mix (2*N) 2048 4096 +
    binFixed point mix (2*N + 4096) (highBound l.narrow) (2 * highBound l.narrow)

def lookupDot (α mix : E4) (point : List E4) (batch : E4) :=
  let N := l.logical * 64
  digitDot l.words point (batch * mix) N +
    countDot l point batch 1 (2*N) 0 4096 +
    countDot l point batch α (2*N + 4096) 4096 (2 * highBound l.narrow)

private theorem layout_rows (α : E4) (padding : Nat) :
    l.rows α padding = interleaved (l.logical * 64) l.words α ++
      debits l 4096 2048 0 1 ++
      debits l (2 * highBound l.narrow) (highBound l.narrow) 4096 α ++
      List.replicate padding (0, 0) := by
  simp only [debits, Nat.zero_add]
  rfl

/-- The public term and the digit and histogram weights together give
exactly the mixed numerator and denominator evaluated at the tree point. -/
theorem lookup_identity (α γ mix : E4) (point : List E4) (batch : E4) (padding : Nat)
    (dim : (l.rows α padding).length = 2 ^ point.length) :
    batch * mle (fun i => ((l.rows α padding)[i]?.getD (0, 0)).2 +
        mix * (γ + embedF4 ((l.rows α padding)[i]?.getD (0, 0)).1)) point =
      batch * fixed l α γ mix point + lookupDot l α mix point batch := by
  have ne : point ≠ [] := by
    intro e
    rw [e, l.rows_length, List.length_nil, Nat.pow_zero] at dim
    omega
  rw [weigh_mle _ γ mix point dim, layout_rows]
  simp only [weigh_append, weigh_pad, List.length_append, interleaved_length, debits_length,
    Nat.zero_add, Semiring.add_zero, Semiring.left_distrib]
  rw [weigh_digits _ _ _ _ _ ne, weigh_histogram, weigh_histogram]
  unfold fixed lookupDot
  grind only

/-- The parent weights are on logical coefficient pairs. The parent's
constant shift has already been subtracted from its target. The two pad
vectors are dense coefficients after summing repeated indices in Aff. -/
structure Input where
  parent : Nat → E4
  target : E4
  pads : Nat
  c : E4
  terms : Nat → E4
  weights : Nat → E4
  rhs : E4

def parentDot (s : Input) :=
  total (l.logical * 64) fun i =>
    s.parent i * embedF4 (l.words (2*i)) +
    s.parent i * embedF4 4096 * embedF4 (l.words (2*i+1))

/-- The count bank ends at a ring boundary, even for a partial last ring. -/
def padStart :=
  2 * (l.logical * 64) + ((2 * (4096 + 2 * highBound l.narrow) + 63) / 64) * 64

def padWord (k j : Nat) :=
  embedF4 (l.words (padStart l + 64 * (k / 3) + 20 * (k % 3) + j))

private def basis : Nat → E4
  | 0 => 1
  | 1 => ⟨⟨0, 1⟩, ⟨0, 0⟩⟩
  | 2 => ⟨⟨0, 0⟩, ⟨1, 0⟩⟩
  | _ => ⟨⟨0, 0⟩, ⟨0, 1⟩⟩

/-- The LogUp codec uses five 12-bit digits per extension limb. -/
def padWeight (j : Nat) := basis (j / 5) * embedF4 (4096 ^ (j % 5))

def pad (k : Nat) : E4 := total 20 fun j => padWeight j * padWord l k j

def claim (s : Input) := s.c + total s.pads fun k => s.terms k * pad l k

def ledgerDot (s : Input) := total s.pads fun k => s.weights k * pad l k

/-- Expand `weight_rings` against the committed words. Occupied slots
are disjoint, and every other coefficient has weight zero. -/
def padDot (s : Input) (batch ledger : E4) :=
  total s.pads fun k => total 20 fun j =>
    (s.weights k * ledger - batch * s.terms k) * padWeight j * padWord l k j

private theorem pad_identity (s : Input) (batch ledger : E4) :
    padDot l s batch ledger =
      ledger * ledgerDot l s - batch * (claim l s - s.c) := by
  have distribute (a : E4) (k m : Nat) :
      total m (fun j => a * padWeight j * padWord l k j) =
      a * total m (fun j => padWeight j * padWord l k j) := by
    induction m with
    | zero => rw [total, total, Semiring.mul_zero]
    | succ m ih => rw [total, ih, total]; grind only
  unfold padDot
  refine (total_congr (g := fun k => ledger * (s.weights k * pad l k) +
    (-batch) * (s.terms k * pad l k)) ?_).trans ?_
  · intro k _
    rw [distribute]
    unfold pad
    grind only
  · rw [affineTotal]
    unfold ledgerDot claim
    grind only

/-- Coefficient inner product with Form, including the ledger and the
negative coefficients of the hidden final claim. -/
def Opens (α γ mix : E4) (point : List E4) (s : Input) (batch ledger : E4) : Prop :=
  parentDot l s + lookupDot l α mix point batch + padDot l s batch ledger =
    s.target + batch * (s.c - fixed l α γ mix point) + ledger * s.rhs

/-- Failure of the two-coin linear test. Both coefficients vanish only
when the ledger and lookup equations hold, in which case the parent
stands alone and a false parent cannot pass. -/
def collision (u v w : E4) (p : E4 × E4) :=
  decide ((v ≠ 0 ∨ w ≠ 0) ∧ u + p.1 * v + p.2 * w = 0)

private theorem affine_count (S : List E4) (nd : S.Nodup) (a b : E4) (nz : b ≠ 0)
    (test : E4 → Bool) (h : ∀ x, test x = true → a + x * b = 0) :
    (S.filter test).length ≤ 1 := by
  apply roots_le (degree_affine a b) _ (nd.filter test)
  · exact fun x hx => h x (List.mem_filter.mp hx).2
  · by_cases e : a = 0
    · exact ⟨1, by grind only⟩
    · exact ⟨0, by grind only⟩

/-- Count collisions on the full product. A nonzero ledger coefficient
leaves at most one ledger draw per batch draw. Otherwise at most one
batch draw can work, regardless of the ledger draw. -/
theorem collision_count (S : List E4) (nd : S.Nodup) (u v w : E4) :
    ((draws S).filter (collision u v w)).length ≤ S.length := by
  let cost := fun b => (S.filter fun e => collision u v w (b, e)).length
  have counts : ((draws S).filter (collision u v w)).length = (S.map cost).sum := by
    rw [draws, List.filter_flatMap, List.length_flatMap]
    congr 1
    apply List.map_congr_left
    intro b _
    rw [List.filter_map, List.length_map]
    rfl
  rw [counts]
  by_cases zero : w = 0
  · let test := fun b => decide (v ≠ 0 ∧ u + b * v = 0)
    have cap : (S.filter test).length ≤ 1 := by
      by_cases z : v = 0
      · rw [List.filter_eq_nil_iff.mpr (fun _ _ h => (_root_.of_decide_eq_true h).1 z)]
        exact Nat.zero_le _
      exact affine_count S nd u v z test (fun _ h => (_root_.of_decide_eq_true h).2)
    have bound (b : E4) : cost b ≤ if test b then S.length else 0 := by
      split
      · exact List.length_filter_le ..
      · next no =>
        unfold cost
        apply Nat.le_of_eq
        rw [List.filter_eq_nil_iff.mpr (fun e he c => ?_)]
        · rfl
        · apply no
          simpa [collision, zero, Semiring.mul_zero, Semiring.add_zero, test] using c
    have sum := sum_cap S cost test S.length 0 bound
    rw [Nat.mul_zero, Nat.add_zero] at sum
    exact Nat.le_trans sum (by simpa using Nat.mul_le_mul_right S.length cap)
  · have cap (b : E4) : cost b ≤ if false then 0 else 1 := by
      exact affine_count S nd (u + b*v) w zero _
        (fun _ h => (_root_.of_decide_eq_true h).2)
    simpa using sum_cap S cost (fun _ => false) 0 1 cap

/-- Compute the lookup coefficient with unit batch weight, independently
of the two draws. This formulation does not require a padded row list. -/
def bad (α γ mix : E4) (point : List E4) (s : Input) :=
  collision (parentDot l s - s.target)
    (fixed l α γ mix point + lookupDot l α mix point 1 - claim l s)
    (ledgerDot l s - s.rhs)

def Good (α γ mix : E4) (point : List E4) (s : Input) (batch ledger : E4) : Prop :=
  bad l α γ mix point s (batch, ledger) ≠ true

theorem bad_count (α γ mix : E4) (point : List E4) (s : Input) (S : List E4)
    (nd : S.Nodup) : ((draws S).filter (bad l α γ mix point s)).length ≤ S.length :=
  collision_count S nd _ _ _

theorem unbatch (α γ mix : E4) (point : List E4) (s : Input) (batch ledger : E4)
    (padding : Nat) (dim : (l.rows α padding).length = 2 ^ point.length)
    (opening : Opens l α γ mix point s batch ledger)
    (good : Good l α γ mix point s batch ledger) :
    parentDot l s = s.target ∧ ledgerDot l s = s.rhs ∧
    mle (fun i => ((l.rows α padding)[i]?.getD (0, 0)).2 +
      mix * (γ + embedF4 ((l.rows α padding)[i]?.getD (0, 0)).1)) point = claim l s := by
  have one := lookup_identity l α γ mix point 1 padding dim
  have actual := lookup_identity l α γ mix point batch padding dim
  rw [Semiring.one_mul, Semiring.one_mul] at one
  rw [one] at actual ⊢
  rw [Opens, pad_identity] at opening
  unfold Good bad collision at good
  simp only [Ne, decide_eq_true_eq] at good
  grind only

theorem terminal (α γ mix : E4) (point : List E4) (s : Input) (batch ledger : E4)
    (padding : Nat) (dim : (l.rows α padding).length = 2 ^ point.length)
    (opening : Opens l α γ mix point s batch ledger)
    (good : Good l α γ mix point s batch ledger) :
    mle (fun i => ((l.rows α padding)[i]?.getD (0, 0)).2 +
      mix * (γ + embedF4 ((l.rows α padding)[i]?.getD (0, 0)).1)) point = claim l s :=
  (unbatch l α γ mix point s batch ledger padding dim opening good).2.2

/-! ### Opening the ledger in transcript order

Each nonpublic call to `Ledger::oblige` has a fresh coin. Its affine
equation is already determined at this point. Future equations can
depend on this coin. We track the running residual so that the excluded
coin at each step depends only on this prefix and the current equation.
-/

structure Obligation where
  c : E4
  terms : Nat → E4
  coin : E4

def value (s : Input) (o : Obligation) :=
  o.c + total s.pads fun k => o.terms k * pad l k

def values (s : Input) (os : List Obligation) := os.map (value l s)

def coefficients : List Obligation → Nat → E4
  | [], _ => 0
  | o :: os, k => o.coin * o.terms k + coefficients os k

def rightSide : List Obligation → E4
  | [] => 0
  | o :: os => rightSide os - o.coin * o.c

/-- The ledger pads and target are obtained from the actual affine
equations, with repeated pad indices summed and absent indices zero. -/
def Linked (s : Input) (os : List Obligation) : Prop :=
  (∀ k, k < s.pads → s.weights k = coefficients os k) ∧ s.rhs = rightSide os

def erased (acc residual x : E4) :=
  decide (residual ≠ 0 ∧ acc + x * residual = 0)

theorem erased_count (S : List E4) (nd : S.Nodup) (acc residual : E4) :
    (S.filter (erased acc residual)).length ≤ 1 := by
  by_cases z : residual = 0
  · rw [List.filter_eq_nil_iff.mpr (fun _ _ h => (_root_.of_decide_eq_true h).1 z)]
    exact Nat.zero_le _
  exact affine_count S nd acc residual z _ (fun _ h => (_root_.of_decide_eq_true h).2)

def Clean (s : Input) : E4 → List Obligation → Prop
  | _, [] => True
  | acc, o :: os => erased acc (value l s o) o.coin ≠ true ∧
      Clean s (acc + o.coin * value l s o) os

private def balance (s : Input) (os : List Obligation) :=
  total s.pads (fun k => coefficients os k * pad l k) - rightSide os

private theorem balance_cons (s : Input) (o : Obligation) (os : List Obligation) :
    balance l s (o :: os) = o.coin * value l s o + balance l s os := by
  have linear : total s.pads (fun k => coefficients (o :: os) k * pad l k) =
      o.coin * total s.pads (fun k => o.terms k * pad l k) +
      1 * total s.pads (fun k => coefficients os k * pad l k) := by
    rw [← affineTotal]
    apply total_congr
    intro k _
    rw [coefficients]
    grind only
  unfold balance value
  rw [linear, rightSide]
  grind only

private theorem prefix_zero (s : Input) (os : List Obligation) (acc : E4)
    (clean : Clean l s acc os) (endZero : acc + balance l s os = 0) :
    acc = 0 ∧ ∀ v ∈ values l s os, v = 0 := by
  induction os generalizing acc with
  | nil =>
    have zero (m : Nat) : total m (fun k => coefficients [] k * pad l k) = 0 := by
      induction m with
      | zero => rfl
      | succ m ih => rw [total, ih, coefficients, Semiring.zero_mul, Semiring.add_zero]
    rw [balance, zero, rightSide] at endZero
    exact ⟨by grind only, by simp [values]⟩
  | cons o os ih =>
    rw [Clean] at clean
    rw [balance_cons, ← Semiring.add_assoc] at endZero
    obtain ⟨step, tail⟩ := ih _ clean.2 endZero
    have current : value l s o = 0 := by
      apply Classical.byContradiction
      intro nz
      exact clean.1 (_root_.decide_eq_true ⟨nz, step⟩)
    refine ⟨by grind only, ?_⟩
    intro v hv
    change v ∈ value l s o :: values l s os at hv
    rcases List.mem_cons.mp hv with rfl | h
    · exact current
    · exact tail v h

/-- Recover the separate masked sumcheck equations from the single
opened ledger. The local coin bound is `erased_count`. -/
theorem recover (s : Input) (os : List Obligation) (hlink : Linked s os)
    (hclean : Clean l s 0 os) (hledger : ledgerDot l s = s.rhs) :
    ∀ v ∈ values l s os, v = 0 := by
  refine (prefix_zero l s os 0 hclean ?_).2
  have dot : ledgerDot l s = total s.pads (fun k => coefficients os k * pad l k) := by
    apply total_congr
    intro k hk
    rw [hlink.1 k hk]
  rw [balance, ← dot, hledger, hlink.2]
  grind only

end Spliff.FastHidingPcs.LogUp.Ledger
