import Spliff.PrivateFixture
import Spliff.LinkedLayout
import Spliff.GramCounts
import Spliff.LogUpLedger

/-!
# A private bit copy from one masked link test

For two 129-row tables, `links/protocol.rs` transposes the fixed tie into
two Select × Limbs terms. They share the eight row variables and have
opposite selectors. Consequently one quadratic sumcheck suffices on
the difference of the two columns. All openings here refer to one Z.

We work after opening the pads and the link partials. The quadratic
strategy is expressed with the shift and the zero-sum masks removed.
The last cubic grid, both wire sends and the three batched obligations
remain explicit. There are no Boolean row forks or selector rewinds.
-/
namespace Spliff.WholeSystemSecurity.PrivateBatch

open Lean.Grind PositiveConeGram.SchwartzZippel
open Spliff.SingleRingZeroBridge.Slot PrivateFixture
open Spliff.FastHidingPcs.LogUp.Ledger (collision collision_count)

set_option autoImplicit false
set_option maxHeartbeats 900000
set_option maxRecDepth 8192

def column (Z : Columns) (t : Bool) (i : Nat) : E4 :=
  embedE4 (Z ⟨i % 128, by omega⟩ (64 * (2*t.toNat + i / 128) + 3))

def selector (coin : E4) (i : Nat) : E4 := if i = 128 then coin else 0

def difference (Z : Columns) (i : Nat) := column Z false i - column Z true i

private theorem delta (n k : Nat) (coin : E4) (f : Nat → E4) :
    total n (fun i => (if i = k then coin else 0) * f i) =
      if k < n then coin * f k else 0 := by
  induction n with
  | zero => simp [total]
  | succ n ih =>
    rw [total, ih]
    by_cases e : n = k
    · subst n
      simp [show ∀ x : E4, 0+x=x by intro x; grind only]
    simp only [e, ↓reduceIte, Semiring.zero_mul, Semiring.add_zero,
      show k < n+1 ↔ k < n by omega]

theorem selected (Z : Columns) (coin : E4) :
    inner 8 (selector coin) (difference Z) =
      coin * (embedE4 (Z 0 67) - embedE4 (Z 0 195)) := by
  unfold inner selector
  rw [delta, ite_eq_left (by decide)]
  rfl

private theorem copy_of_zero {Z : Columns} {coin : E4} (nz : coin ≠ 0)
    (left : Table.Bit (Z 0 67)) (right : Table.Bit (Z 0 195))
    (zero : inner 8 (selector coin) (difference Z) = 0) : Copies Z := by
  rw [selected] at zero
  have eq : embedE4 (Z 0 67) = embedE4 (Z 0 195) := by
    have := Domain.cancel nz zero
    grind only
  unfold Copies
  rcases left with h | h <;> rcases right with k | k <;> rw [h,k] at eq ⊢
  · exact False.elim ((by decide : embedE4 0 ≠ embedE4 1) eq)
  · exact False.elim ((by decide : embedE4 1 ≠ embedE4 0) eq)

private theorem split_axis (f : Nat → E4) (rs ts : List E4) :
    mle f (rs ++ ts) = mle (fun j => mle (fun i => f (2^rs.length*j+i)) rs) ts := by
  induction rs generalizing f with
  | nil => simp [mle]
  | cons x rs ih =>
    rw [List.cons_append,mle,ih,List.length_cons,Nat.pow_succ]
    apply congrArg (fun g => mle g ts)
    funext j
    rw [mle]
    apply congrArg (fun g => mle g rs)
    funext i
    unfold restrictBit
    rw [show 2*(2^rs.length*j+i) = 2^rs.length*2*j+2*i by grind only,Nat.add_assoc]

private theorem linear (r : List E4) (f g : Nat → E4) (u v : E4) :
    mle (fun i => u * f i + v * g i) r = u * mle f r + v * mle g r := by
  induction r generalizing f g with
  | nil => rfl
  | cons x r ih =>
    rw [mle, mle, mle, ← ih]
    apply congrArg (fun h => mle h r)
    funext i
    unfold restrictBit
    grind only

/-- One physical partial of `Opening::visit`. The high bit interpolates
the two panels, and the seven low bits interpolate the 128 partials. -/
def panelValue (Z : Columns) (t : Bool) (x : E4) (i : Nat) :=
  (1-x) * column Z t i + x * column Z t (128+i)

def partials (Z : Columns) (x : E4) (uv : E4 × E4) (i : Nat) :=
  uv.1 * panelValue Z false x i + uv.2 * panelValue Z true x i

private theorem panel_open (Z : Columns) (t : Bool) (r : List E4) (x : E4)
    (len : r.length = 7) :
    mle (column Z t) (r ++ [x]) = mle (panelValue Z t x) r := by
  rw [split_axis, len, mle, mle, restrictBit]
  unfold panelValue
  rw [linear]
  simp only [Nat.mul_zero, Nat.zero_add, Nat.mul_one, show (2:Nat)^7 = 128 by decide]
  grind only

theorem partials_open (Z : Columns) (r : List E4) (x : E4) (uv : E4 × E4)
    (len : r.length = 7) :
    mle (partials Z x uv) r =
      uv.1 * mle (column Z false) (r ++ [x]) + uv.2 * mle (column Z true) (r ++ [x]) := by
  rw [panel_open _ _ _ _ len, panel_open _ _ _ _ len]
  exact linear _ _ _ _ _

/-- `last.p` and `last.q` are the pads of the left and right wire sends.
The sends can depend on the extra draw, before the column coins. -/
structure Play where
  rounds : Strategy E4
  last : List E4 → GramCounts.Last E4
  send : List E4 → E4 → E4 × E4

/-- The first ledger coin precedes the eight row draws. Allowing the
whole play to depend on it also allows dependence of later messages. -/
abbrev Prover := E4 → E4 → Play

namespace Play
variable (p : Play)

def root := (p.rounds []).eval 0 + (p.rounds []).eval 1

/-- The selector factor is public and constant in the masking variable.
Use it as its own endpoint pad. The second factor is the wire difference. -/
def game (coin : E4) : GramCounts.Play E4 :=
  ⟨p.rounds, fun r =>
    { p.last r with p := mle (selector coin) r, q := (p.last r).p - (p.last r).q }⟩

def extra (coin : E4) (r : List E4) (x : E4) :=
  let y := p.send r x
  let f := mle (selector coin) r
  (p.last r).clear x - (1-x) * (f*y.1 + (-f)*y.2)

def gaps (Z : Columns) (r : List E4) (x : E4) :=
  let y := p.send r x
  let L := p.last r
  ((1-x)*mle (column Z false) r - (y.1-x*L.p),
   (1-x)*mle (column Z true) r - (y.2-x*L.q))

def target (Z : Columns) (coin : E4) (r : List E4) (x : E4) :=
  let L := (p.game coin).last r
  GramCounts.endpoint (mle (selector coin) r) (mle (difference Z) r) L.p L.q x

theorem extra_sound (Z : Columns) (coin : E4) (r : List E4) (x : E4)
    (e : p.extra coin r x = 0) (g : p.gaps Z r x = (0,0)) :
    (p.last r).clear x = p.target Z coin r x := by
  have diff : mle (difference Z) r = mle (column Z false) r - mle (column Z true) r := by
    rw [show difference Z = fun i => 1 * column Z false i + (-1) * column Z true i by
      funext i; unfold difference; grind only, linear]
    grind only
  have l := congrArg Prod.fst g
  have m := congrArg Prod.snd g
  simp only [gaps] at l m
  simp only [extra] at e
  simp only [target, game, GramCounts.endpoint, GramCounts.blind, diff]
  grind only

end Play

abbrev Pair := E4 × E4
abbrev RowDraw := List E4 × E4
abbrev TailDraw := Pair × Pair
abbrev Draw := Pair × RowDraw × TailDraw

/-- The first sumcheck comparison is charged to the ledger. With its
own root as initial claim the remaining comparisons are the public ones.
The vector z holds unmasked partials. The two affine opens in the last
ledger equation are cleared by the nonzero scalar 1−x. -/
def Opens (Z : Columns) (p : Play) (ca : Pair) (rx : RowDraw) (uv bd : Pair) : Prop :=
  let r := rx.1
  let x := rx.2
  let y := p.send r x
  let L := p.last r
  x ≠ 1 ∧ verifyQuadSumcheck p.root p.rounds L.input 1 r = true ∧
  ∃ (low : List E4) (high : E4) (z : Nat → E4),
    low.length = 7 ∧ r = low ++ [high] ∧
    (∀ i, i < 128 → z i = partials Z high uv i) ∧
    (1-x) * (ca.2 * (-p.root) + bd.1 * p.extra ca.1 r x) +
      bd.2 * ((1-x) * mle z low -
        (uv.1 * (y.1-x*L.p) + uv.2 * (y.2-x*L.q))) = 0

def Check (Z : Columns) (P : Prover) (d : Draw) :=
  Opens Z (P d.1.1 d.1.2) d.1 d.2.1 d.2.2.1 d.2.2.2

def startBad (ca : Pair) := decide (ca.1 = 0) || decide (ca.2 = 0)

private def gramBad {K : Type} [CommRing K] [DecidableEq K]
    (p : GramCounts.Play K) (m : Nat) (f g : Nat → K) (rx : List K × K) :=
  decide (0 ≠ inner m f g) &&
    verifyQuadSumcheck 0 p.rounds (p.last rx.1).input 1 rx.1 &&
    decide ((p.last rx.1).clear rx.2 =
      GramCounts.endpoint (mle f rx.1) (mle g rx.1) (p.last rx.1).p (p.last rx.1).q rx.2)

def rowBad (Z : Columns) (p : Play) (coin : E4) :=
  gramBad (p.game coin) 8 (selector coin) (difference Z)

def columnBad (Z : Columns) (p : Play) (rx : RowDraw) :=
  let g := p.gaps Z rx.1 rx.2
  collision 0 g.1 g.2

def ledgerBad (Z : Columns) (p : Play) (ca : Pair) (rx : RowDraw) (uv : Pair) :=
  let g := p.gaps Z rx.1 rx.2
  collision ((1-rx.2)*ca.2*(-p.root)) ((1-rx.2)*p.extra ca.1 rx.1 rx.2)
    (uv.1*g.1 + uv.2*g.2)

def tailBad (Z : Columns) (p : Play) (ca : Pair) (rx : RowDraw) (t : TailDraw) :=
  columnBad Z p rx t.1 || ledgerBad Z p ca rx t.1 t.2

def laterBad (Z : Columns) (p : Play) (ca : Pair) (d : RowDraw × TailDraw) :=
  rowBad Z p ca.1 d.1 || tailBad Z p ca d.1 d.2

def bad (Z : Columns) (P : Prover) (d : Draw) :=
  startBad d.1 || laterBad Z (P d.1.1 d.1.2) d.1 d.2

private theorem isolate {u v w : E4} {ab : Pair}
    (ok : u + ab.1*v + ab.2*w = 0) (good : collision u v w ab ≠ true) :
    u = 0 ∧ v = 0 ∧ w = 0 := by
  simp only [collision, Ne, decide_eq_true_eq] at good
  grind only

private theorem unbatch {Z : Columns} {p : Play} {ca uv bd : Pair} {rx : RowDraw}
    (ok : Opens Z p ca rx uv bd) (a : ca.2 ≠ 0)
    (col : columnBad Z p rx uv ≠ true)
    (led : ledgerBad Z p ca rx uv bd ≠ true) :
    verifyQuadSumcheck 0 p.rounds (p.last rx.1).input 1 rx.1 = true ∧
      (p.last rx.1).clear rx.2 = p.target Z ca.1 rx.1 rx.2 := by
  obtain ⟨ne, rounds, low, high, z, len, hr, hz, opened⟩ := ok
  have eq : mle z low = uv.1 * mle (column Z false) rx.1 +
      uv.2 * mle (column Z true) rx.1 := by
    rw [hr, ← partials_open Z low high uv len]
    exact (mle_eq_iff low.length z (partials Z high uv)).mpr
      (fun i hi => hz i (by rw [len] at hi; exact hi)) low rfl
  rw [eq] at opened
  have keep : 1-rx.2 ≠ 0 := by grind only
  unfold ledgerBad at led
  obtain ⟨h0,h1,h2⟩ := isolate (by simp only [Play.gaps]; grind only) led
  rw [Semiring.mul_assoc] at h0
  have hneg := Domain.cancel a (Domain.cancel keep h0)
  have root : p.root = 0 := by grind only
  have extra := Domain.cancel keep h1
  unfold columnBad at col
  obtain ⟨_,l,r⟩ := isolate (by grind only) col
  rw [root] at rounds
  exact ⟨rounds,p.extra_sound Z ca.1 rx.1 rx.2 extra (Prod.ext l r)⟩

theorem sound {Z : Columns} {P : Prover} {d : Draw}
    (left : Table.Bit (Z 0 67)) (right : Table.Bit (Z 0 195))
    (ok : Check Z P d) (good : bad Z P d ≠ true) : Copies Z := by
  obtain ⟨ca,rx,uv,bd⟩ := d
  simp only [bad, startBad, laterBad, tailBad, Bool.or_eq_true, Ne, _root_.not_or,
    decide_eq_true_eq] at good
  obtain ⟨⟨coin,a⟩,row,col,led⟩ := good
  obtain ⟨rounds,endpoint⟩ := unbatch ok a col led
  apply copy_of_zero coin left right
  apply Classical.byContradiction
  intro nz
  apply row
  simp only [rowBad, gramBad, Bool.and_eq_true, decide_eq_true_eq]
  exact ⟨⟨Ne.symm nz, rounds⟩, endpoint⟩

private def cross {A B : Type} (xs : List A) (ys : List B) :=
  xs.flatMap fun x => ys.map (Prod.mk x)

private theorem cross_length {A B : Type} (xs : List A) (ys : List B) :
    (cross xs ys).length = xs.length * ys.length := by
  induction xs with
  | nil => simp [cross]
  | cons x xs ih =>
    unfold cross at *
    rw [List.flatMap_cons,List.length_append,List.length_map,ih,List.length_cons,
      Nat.succ_mul,Nat.add_comm]

private theorem cross_bound {A B : Type} (xs : List A) (ys : List B)
    (f : A → Bool) (g : A → B → Bool) (a b : Nat)
    (bound : (xs.filter f).length ≤ a) (each : ∀ x, (ys.filter (g x)).length ≤ b) :
    ((cross xs ys).filter fun d => f d.1 || g d.1 d.2).length ≤
      a * ys.length + xs.length * b := by
  unfold cross
  rw [List.filter_flatMap, List.length_flatMap]
  refine Nat.le_trans (sum_cap xs _ f ys.length b ?_)
    (Nat.add_le_add_right (Nat.mul_le_mul_right _ bound) _)
  intro x
  rw [List.filter_map, List.length_map]
  split
  · exact List.length_filter_le ..
  · next no => simpa [Function.comp_def, no] using each x

variable (S : List E4)

private theorem zero_count (nd : S.Nodup) :
    (S.filter fun x => decide (x = 0)).length ≤ 1 := by
  apply roots_le (degree_affine (0:E4) 1) _ (nd.filter _)
  · intro x hx
    have := _root_.of_decide_eq_true (List.mem_filter.mp hx).2
    grind only
  · exact ⟨1, by rw [Semiring.mul_one,Semiring.add_comm,Semiring.add_zero]; exact Domain.distinct⟩

private def pairs := cross S S
private def rowDraws := cross (tuples S 8) S
private def tails := cross (pairs S) (pairs S)

def draws : List Draw := cross (pairs S) (cross (rowDraws S) (tails S))

theorem draws_length : (draws S).length = S.length^15 := by
  simp only [draws, pairs, rowDraws, tails, cross_length, tuples_size]
  grind only

private theorem hits {A B : Type} (xs : List A) (ys : List B)
    (mismatch : Bool) (first : A → Bool) (last : A → B → Bool) (cap : Nat)
    (bound : mismatch = true →
      (xs.map (fun x => if first x then (ys.filter (last x)).length else 0)).sum ≤ cap) :
    ((cross xs ys).filter fun d => mismatch && first d.1 && last d.1 d.2).length ≤ cap := by
  cases mismatch with
  | false =>
    rw [List.filter_eq_nil_iff.mpr (by intro _ _; simp)]
    exact Nat.zero_le _
  | true =>
    refine Nat.le_trans (Nat.le_of_eq ?_) (bound rfl)
    rw [cross, List.filter_flatMap, List.length_flatMap]
    apply congrArg List.sum
    apply List.map_congr_left
    intro r _
    rw [List.filter_map,List.length_map]
    simp only [Function.comp_def, Bool.true_and]
    cases h : first r
    · rw [List.filter_eq_nil_iff.mpr (by intro _ _; simp)]
      rfl
    · simp

private theorem gram_count {K : Type} [CommRing K] [DecidableEq K] [Domain K]
    (S : List K) (p : GramCounts.Play K) (m : Nat) (f g : Nat → K)
    (nd : S.Nodup) (pos : 0 < S.length) :
    ((cross (tuples S m) S).filter (gramBad p m f g)).length ≤ (2*m+3)*S.length^m := by
  exact hits (tuples S m) S (decide (0 ≠ inner m f g))
    (fun r => verifyQuadSumcheck 0 p.rounds (p.last r).input 1 r)
    (fun r x => decide ((p.last r).clear x =
        GramCounts.endpoint (mle f r) (mle g r) (p.last r).p (p.last r).q x))
    _ (fun h => p.sound S nd pos m 0 f g (_root_.of_decide_eq_true h))

private theorem row_count (Z : Columns) (p : Play) (coin : E4) (nd : S.Nodup)
    (pos : 0 < S.length) :
    ((rowDraws S).filter (rowBad Z p coin)).length ≤ 19 * S.length^8 :=
  gram_count S (p.game coin) 8 (selector coin) (difference Z) nd pos

private theorem tail_count (Z : Columns) (p : Play) (ca : Pair) (rx : RowDraw)
    (nd : S.Nodup) :
    ((tails S).filter (tailBad Z p ca rx)).length ≤ 2 * S.length^3 := by
  refine Nat.le_trans (cross_bound (pairs S) (pairs S) (columnBad Z p rx)
    (ledgerBad Z p ca rx) S.length S.length (collision_count S nd _ _ _)
    (fun _ => collision_count S nd _ _ _)) ?_
  rw [pairs,cross_length]
  grind only

/-- Count over all 15 scalars. The first two draws cost two exceptional
fibers, the eight quadratics and extra cubic cost 19, and the column and
ledger batches each cost one. The last two ledger coins are counted
together since the fixed opening determines the unmasked partials. -/
theorem bad_count (Z : Columns) (P : Prover) (S : List E4) (nd : S.Nodup)
    (pos : 0 < S.length) :
    ((draws S).filter (bad Z P)).length ≤ 23 * S.length^14 := by
  have start : ((pairs S).filter startBad).length ≤ 2*S.length := by
    refine Nat.le_trans (cross_bound S S (fun x => decide (x=0)) (fun _ y => decide (y=0))
      1 1 (zero_count S nd) (fun _ => zero_count S nd)) ?_
    omega
  have later (ca : Pair) :
      ((cross (rowDraws S) (tails S)).filter (laterBad Z (P ca.1 ca.2) ca)).length ≤
        21 * S.length^12 := by
    refine Nat.le_trans (cross_bound (rowDraws S) (tails S)
      (rowBad Z (P ca.1 ca.2) ca.1) (tailBad Z (P ca.1 ca.2) ca) _ _
      (row_count S _ _ _ nd pos) (fun rx => tail_count S _ _ _ rx nd)) ?_
    simp only [tails,pairs,rowDraws,cross_length,tuples_size]
    grind only
  refine Nat.le_trans (cross_bound (pairs S) (cross (rowDraws S) (tails S))
    startBad (fun ca => laterBad Z (P ca.1 ca.2) ca) _ _ start later) ?_
  simp only [tails,pairs,rowDraws,cross_length,tuples_size]
  grind only

end Spliff.WholeSystemSecurity.PrivateBatch
