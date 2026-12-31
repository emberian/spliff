import Spliff.NarrowRange
import Spliff.GramCounts

/-!
# LogUp fraction layers

The verifier in `pcs/layers/logup.rs` begins with a zero claim and a zero
denominator mixer. Each level adds one low bit to the next evaluation point.
Here a fixed bottom table determines all layers. The local exceptional sets
refer to the table and messages fixed before each indicated coin. Relating
these to adaptive openings requires a separate argument.
-/

namespace Spliff.FastHidingPcs.LogUp.Rounds

open Lean.Grind SingleRingZeroBridge
open Spliff.NarrowRange (eq_step)
open Spliff.NarrowRange.Grid (interpolate interpolate_degree weight)

set_option autoImplicit false
set_option maxHeartbeats 600000
set_option maxRecDepth 8192

local macro:max "pcs% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.FastHidingPcs
    (`Spliff.FastHidingPcs ++ n.getId)))

abbrev Node := E4 × E4
abbrev Four := Node × Node
abbrev Table := Nat → Node

def mix (v : Node) (m : E4) := v.1 + m*v.2

def join (v : Four) : Node :=
  (v.1.1*v.2.2 + v.2.1*v.1.2, v.1.2*v.2.2)

def combine (v : Four) (m : E4) := mix v.1 m * v.2.2 + v.2.1 * v.1.2

theorem combine_eq (v : Four) (m : E4) : combine v m = mix (join v) m := by
  unfold combine mix join
  grind only

def pair (T : Table) (i : Nat) : Four := (T (2*i), T (2*i+1))
def up (T : Table) : Table := fun i => join (pair T i)

def eval (T : Table) (r : List E4) (m : E4) := mle (fun i => mix (T i) m) r

def children (T : Table) (r : List E4) : Four :=
  ((mle (fun i => (T (2*i)).1) r, mle (fun i => (T (2*i)).2) r),
   (mle (fun i => (T (2*i+1)).1) r, mle (fun i => (T (2*i+1)).2) r))

def side (a b t : E4) := (1-t)*a+t*b

def next (v : Four) (t m : E4) := side (mix v.1 m) (mix v.2 m) t

theorem eval_cons (T : Table) (r : List E4) (t m : E4) :
    eval T (t::r) m = next (children T r) t m := by
  let g := fun i => mix (T (2*i)) m
  let h := fun i => mix (T (2*i+1)) m
  have e : restrictBit t (fun i => mix (T i) m) = fun i => g i + t*(h i + (-1)*g i) := by
    funext i
    simp only [g,h,restrictBit]
    grind only
  rw [eval, mle, e, mle_lin, mle_lin]
  simp only [g,h,children,next,side,mix,mle_lin]
  grind only

def body (T : Table) (pt : List E4) (m : E4) (r : List E4) :=
  mle (eqBasis pt) r * combine (children T r) m

theorem body_degree (T : Table) (pt : List E4) (m : E4) (pre suf : List E4) :
    Degree 3 (fun x => body T pt m (pre ++ x::suf)) := by
  have d (f : Nat → E4) := pcs% mle_coord_degree_one f pre suf
  unfold body combine mix children
  exact pcs% degree_mul (d _) (pcs% degree_add
    (pcs% degree_mul (pcs% degree_add (d _) (degree_scale (d _) m)) (d _))
    (pcs% degree_mul (d _) (d _)))

private theorem cube (g : E4 → E4 → E4 → E4 → E4 → E4)
    (n : Nat) (e a b c d : Nat → E4) :
    sumcheckTrueSum n (fun r => g (mle e r) (mle a r) (mle b r) (mle c r) (mle d r)) =
    total (2^n) (fun i => g (e i) (a i) (b i) (c i) (d i)) := by
  induction n generalizing e a b c d with
  | zero => simp only [sumcheckTrueSum,mle,Nat.pow_zero,total]; grind only
  | succ n ih =>
    have z (f : Nat → E4) : restrictBit 0 f = fun i => f (2*i) := by
      funext i; unfold restrictBit; grind only
    have o (f : Nat → E4) : restrictBit 1 f = fun i => f (2*i+1) := by
      funext i; unfold restrictBit; grind only
    simp only [sumcheckTrueSum,mle]
    rw [ih, ih, Nat.pow_succ, pcs% total_pairs]
    simp only [z,o]

theorem body_sum (T : Table) (pt : List E4) (m : E4) :
    sumcheckTrueSum pt.length (body T pt m) = eval (up T) pt m := by
  rw [eval, mle_eq_total_eqBasis]
  unfold body children
  rw [cube (fun e a b c d => e * combine ((a,b),(c,d)) m)]
  simp only [combine_eq, up, pair]

def eqPoints : List E4 → List E4 → E4
  | a::as, x::xs => eqPoints as xs * (1-a-x+a*x+a*x)
  | _, _ => 1

theorem eqPoints_mle (pt r : List E4) (len : r.length = pt.length) :
    eqPoints pt r = mle (eqBasis pt) r := by
  induction pt generalizing r with
  | nil => cases r <;> first | rfl | simp at len
  | cons a pt ih =>
    cases r with
    | nil => simp at len
    | cons x r =>
      rw [eqPoints, ih r (by simpa using len)]
      exact (eq_step a x pt r).symm

/-! A grid of four wire words interpolates a cubic. The state shift is
evaluated on the same pads used by the endpoint equation. -/

structure Round where
  grid : Nat → E4
  shift : E4
  u : E4
  v : E4
  w : E4

namespace Round

def asLast (q : Round) : GramCounts.Last E4 :=
  ⟨interpolate 3 q.grid, interpolate_degree 3 q.grid, q.shift, q.u, q.v, q.w, 0, 0⟩

def clear (q : Round) := q.asLast.clear
def sum (q : Round) := q.grid 0 + q.grid 1

theorem degree (q : Round) : Degree 3 q.clear := q.asLast.clear_degree

private theorem endpoints (q : Round) :
    q.asLast.sent 0 = q.grid 0 ∧ q.asLast.sent 1 = q.grid 1 := by
  have h : weight 3 0 0 = 1 ∧ weight 3 1 0 = 0 ∧ weight 3 2 0 = 0 ∧ weight 3 3 0 = 0 ∧
      weight 3 0 1 = 0 ∧ weight 3 1 1 = 1 ∧ weight 3 2 1 = 0 ∧ weight 3 3 1 = 0 := by
    decide +kernel
  obtain ⟨a,b,c,d,e,f,g,h⟩ := h
  simp only [asLast, interpolate, total, a,b,c,d,e,f,g,h, Semiring.mul_zero, Semiring.mul_one,
    Semiring.add_zero]
  grind only

theorem clear_sum (q : Round) :
    q.clear 0 + q.clear 1 = q.sum - (q.shift + q.shift) := by
  unfold clear GramCounts.Last.clear
  rw [q.endpoints.1, q.endpoints.2]
  simp only [sum,GramCounts.Last.mask,asLast]
  grind only

/-- The verifier checks the sum of the next two grid entries against
the preceding public interpolation and halves the evaluated mask. -/
def Follows (q : Round) (x : E4) (p : Round) : Prop :=
  p.sum = q.asLast.sent x ∧ p.shift + p.shift = q.asLast.mask x

theorem linked (q : Round) (x : E4) (p : Round) (link : q.Follows x p) :
    p.clear 0 + p.clear 1 = q.clear x := by
  rw [p.clear_sum,link.1,link.2]; rfl

end Round

/-! The exceptional set for one draw is empty when the two functions
coincide. Both functions must be fixed before the draw. -/

open Classical in
noncomputable def bad (S : List E4) (f g : E4 → E4) : List E4 :=
  if f = g then [] else S.filter fun x => decide (f x = g x)

theorem bad_count (S : List E4) (nd : S.Nodup) {f g : E4 → E4} {d : Nat}
    (df : Degree d f) (dg : Degree d g) : (bad S f g).length ≤ d := by
  unfold bad
  split
  · exact Nat.zero_le _
  · next ne =>
    apply roots_le (degree_sub df dg) _ (nd.filter _)
    · intro x hx
      have he := _root_.of_decide_eq_true (List.mem_filter.mp hx).2
      grind only
    · apply Classical.byContradiction
      intro h
      exact ne (funext fun x => by
        have eq : f x - g x = 0 := Classical.byContradiction fun h' => h ⟨x,h'⟩
        grind only)

theorem reflect {S : List E4} {f g : E4 → E4} {x : E4}
    (mem : x ∈ S) (ok : x ∉ bad S f g) (e : f x = g x) : f = g := by
  by_cases eq : f = g
  · exact eq
  · exact False.elim (ok (by
      rw [bad, ite_eq_right eq]
      exact List.mem_filter.mpr ⟨mem, _root_.decide_eq_true e⟩))

/-- One comparison and its local cost. Only the draw may be chosen after
the two functions have been fixed. -/
structure Test where
  left : E4 → E4
  right : E4 → E4
  cost : Nat
  dl : Degree cost left
  dr : Degree cost right
  draw : E4

def Test.Good (q : Test) (S : List E4) : Prop :=
  q.draw ∈ S ∧ q.draw ∉ bad S q.left q.right

theorem Test.bound (q : Test) (S : List E4) (nd : S.Nodup) :
    (bad S q.left q.right).length ≤ q.cost :=
  bad_count _ nd q.dl q.dr

theorem Test.recover {q : Test} {S : List E4} (good : q.Good S)
    (e : q.left q.draw = q.right q.draw) : q.left = q.right :=
  reflect good.1 good.2 e

abbrev Steps := List (Round × E4)
def start (z : Round) (s : Steps) := (s.headD (z,0)).1

def Links (z : Round) : Steps → Prop
  | [] => True
  | (q,x)::s => q.Follows x (start z s) ∧ Links z s

def ordinary (T : Table) (pt : List E4) (m : E4) (pre : List E4) (n : Nat)
    (q : Round) (x : E4) : Test :=
  ⟨q.clear, sumcheckRoundTrue n (fun rs => body T pt m (pre ++ rs)), 3, q.degree,
    sumcheckTrueSum_degree 3 n _ (fun suf _ => body_degree T pt m pre suf), x⟩

def tests (T : Table) (pt : List E4) (m : E4) : List E4 → Steps → List Test
  | _, [] => []
  | pre, (q,x)::s => ordinary T pt m pre s.length q x :: tests T pt m (pre ++ [x]) s

theorem ordinary_sound (T : Table) (pt : List E4) (m : E4) (z : Round)
    (S pre : List E4) (s : Steps) (links : Links z s)
    (good : ∀ q ∈ tests T pt m pre s, q.Good S)
    (terminal : z.clear 0 + z.clear 1 = body T pt m (pre ++ s.map Prod.snd)) :
    (start z s).clear 0 + (start z s).clear 1 =
      sumcheckTrueSum s.length (fun rs => body T pt m (pre ++ rs)) := by
  induction s generalizing pre with
  | nil => exact terminal
  | cons p s ih =>
    obtain ⟨q,x⟩ := p
    rw [Links] at links
    rw [tests] at good
    have e := ih (pre ++ [x]) links.2 (fun a ha => good a (.tail _ ha))
      (by simpa using terminal)
    rw [q.linked x _ links.1] at e
    have t := good (ordinary T pt m pre s.length q x) (.head _)
    simp only [Test.Good,ordinary] at t
    have atx : q.clear x = sumcheckRoundTrue s.length (fun rs => body T pt m (pre ++ rs)) x := by
      simp only [sumcheckRoundTrue, List.append_assoc, List.cons_append, List.nil_append] at *
      exact e
    have same := reflect t.1 t.2 atx
    change q.clear 0 + q.clear 1 = _
    rw [same]
    rfl

def blind (v p : Four) (x : E4) : Four :=
  ((side v.1.1 p.1.1 x, side v.1.2 p.1.2 x),
   (side v.2.1 p.2.1 x, side v.2.2 p.2.2 x))

def endpoint (e m : E4) (v p : Four) (x : E4) :=
  e*(1-x)*combine (blind v p x) m

theorem side_degree (a b : E4) : Degree 1 (side a b) := by
  rw [show side a b = (fun x => a + x*(b-a)) from funext fun x => by
    unfold side; grind only]
  exact degree_affine _ _

theorem endpoint_degree (e m : E4) (v p : Four) : Degree 3 (endpoint e m v p) := by
  have dx : Degree 1 (fun x : E4 => 1-x) := by
    rw [show (fun x : E4 => 1-x) = side 1 0 from funext fun x => by unfold side; grind only]
    exact side_degree _ _
  unfold endpoint combine mix blind
  exact pcs% degree_mul (degree_scale dx e) (pcs% degree_add
    (pcs% degree_mul (pcs% degree_add (side_degree _ _) (degree_scale (side_degree _ _) m))
      (side_degree _ _)) (pcs% degree_mul (side_degree _ _) (side_degree _ _)))

theorem endpoint_sum (e m : E4) (v p : Four) :
    endpoint e m v p 0 + endpoint e m v p 1 = e * combine v m := by
  have h : blind v p 0 = v := by
    have s (a b : E4) : side a b 0 = a := by unfold side; grind only
    simp only [blind,s]
  unfold endpoint
  rw [h]
  grind only

/-! The side draw tests two affine polynomials, one each for the numerator
and denominator. We charge only one bad set by looking at the numerator
first when it differs. The denominator mixer comes after the side draw. -/

open Classical in
noncomputable def sideTest (v w : Four) (x : E4) : Test :=
  if side v.1.1 v.2.1 = side w.1.1 w.2.1 then
    ⟨side v.1.2 v.2.2, side w.1.2 w.2.2, 1, side_degree _ _, side_degree _ _, x⟩
  else
    ⟨side v.1.1 v.2.1, side w.1.1 w.2.1, 1, side_degree _ _, side_degree _ _, x⟩

theorem next_degree (v : Four) (x : E4) : Degree 1 (next v x) := by
  rw [show next v x = (fun m => side v.1.1 v.2.1 x + m*side v.1.2 v.2.2 x) by
    funext m; unfold next mix side; grind only]
  exact degree_affine _ _

def mixTest (v w : Four) (x m : E4) : Test :=
  ⟨next v x, next w x, 1, next_degree _ _, next_degree _ _, m⟩

private theorem both {a b c d : E4} (h : side a b = side c d) : a = c ∧ b = d := by
  have z := congrFun h 0
  have o := congrFun h 1
  unfold side at z o
  grind only

theorem recover_children {S : List E4} {v w : Four} {x m : E4}
    (hs : (sideTest v w x).Good S) (hm : (mixTest v w x m).Good S)
    (e : next v x m = next w x m) : v = w := by
  have h : next v x = next w x := Test.recover hm e
  have h0 := congrFun h 0
  have h1 := congrFun h 1
  unfold next mix at h0 h1
  have hn : side v.1.1 v.2.1 x = side w.1.1 w.2.1 x := by
    unfold side at h0 ⊢; grind only
  have hd : side v.1.2 v.2.2 x = side w.1.2 w.2.2 x := by
    unfold side at h0 h1 ⊢; grind only
  unfold sideTest at hs
  split at hs
  · next eq =>
    have d : side v.1.2 v.2.2 = side w.1.2 w.2.2 := Test.recover hs hd
    exact Prod.ext (Prod.ext (both eq).1 (both d).1) (Prod.ext (both eq).2 (both d).2)
  · next ne => exact False.elim (ne (Test.recover hs hn))

/-- A claim is an affine form evaluated on the committed pad bank. -/
structure Claim where
  pt : List E4
  mixer : E4
  value : E4

def Claim.TrueAt (c : Claim) (T : Table) : Prop := eval T c.pt c.mixer = c.value

structure Level where
  c0 : E4
  steps : Steps
  extra : Round
  x : E4
  pads : Four
  sent : Four
  child : Four
  t : E4
  denominator : E4

namespace Level

def r (l : Level) := l.steps.map Prod.snd

def output (l : Level) : Claim :=
  ⟨l.t :: l.r, l.denominator, next l.child l.t l.denominator⟩

def first (l : Level) := start l.extra l.steps

/-- Public verifier checks and the semantics of its affine state on the
given pads. The four expressions returned by `blind` are given after
multiplying through by the nonzero common factor `1-x`. -/
structure Public (l : Level) (c : Claim) : Prop where
  length : l.r.length = c.pt.length
  shift : l.first.shift = (2:E4)^c.pt.length * l.c0
  links : Links l.extra l.steps
  extra_draw : l.x ≠ 0 ∧ l.x ≠ 1
  decoded : l.sent = blind l.child l.pads l.x

/-- The initial Boolean sum and final product, in ledger insertion order. -/
def obligations (l : Level) (c : Claim) : List E4 :=
  [c.value - l.first.sum + (2:E4)^(c.pt.length+1) * l.c0,
   l.extra.clear l.x - eqPoints c.pt l.r * (1-l.x) * combine l.sent c.mixer]

structure Checked (l : Level) (c : Claim) : Prop extends l.Public c where
  initial : c.value - l.first.sum + (2:E4)^(c.pt.length+1) * l.c0 = 0
  final : l.extra.clear l.x - eqPoints c.pt l.r * (1-l.x) * combine l.sent c.mixer = 0

theorem Checked.begin {l : Level} {c : Claim} (h : l.Checked c) :
    l.first.clear 0 + l.first.clear 1 = c.value := by
  rw [Round.clear_sum, h.shift]
  have init := h.initial
  rw [Semiring.pow_succ] at init
  grind only

def extraTest (l : Level) (c : Claim) (T : Table) : Test :=
  ⟨l.extra.clear, endpoint (eqPoints c.pt l.r) c.mixer (children T l.r) l.pads,
    3, l.extra.degree, endpoint_degree _ _ _ _, l.x⟩

noncomputable def draws (l : Level) (c : Claim) (T : Table) :=
  tests T c.pt c.mixer [] l.steps ++ [l.extraTest c T,
    sideTest l.child (children T l.r) l.t,
    mixTest l.child (children T l.r) l.t l.denominator]

private theorem child_sound {l : Level} {c : Claim} {S : List E4} {T : Table}
    (good : ∀ q ∈ l.draws c T, q.Good S)
    (out : l.output.TrueAt T) : l.child = children T l.r := by
  simp only [draws,List.mem_append,List.mem_cons,List.not_mem_nil,or_false] at good
  have tie : next l.child l.t l.denominator = next (children T l.r) l.t l.denominator := by
    unfold Claim.TrueAt output at out
    rw [eval_cons] at out
    exact out.symm
  exact recover_children (v := l.child) (w := children T l.r) (x := l.t)
    (m := l.denominator) (good _ (.inr (.inr (.inl rfl)))) (good _ (.inr (.inr (.inr rfl)))) tie

private theorem extra_sound {l : Level} {c : Claim} {S : List E4} {T : Table}
    (h : l.Checked c) (good : ∀ q ∈ l.draws c T, q.Good S)
    (out : l.output.TrueAt T) : l.extra.clear 0 + l.extra.clear 1 = body T c.pt c.mixer l.r := by
  have actual := child_sound good out
  simp only [draws,List.mem_append,List.mem_cons,List.not_mem_nil,or_false] at good
  have ob := h.final
  rw [h.decoded, actual] at ob
  have hx : l.extra.clear l.x =
      endpoint (eqPoints c.pt l.r) c.mixer (children T l.r) l.pads l.x := by
    exact (show ∀ a b : E4, a - b = 0 → a = b by intros; grind only) _ _ ob
  have ex := good (l.extraTest c T) (.inr (.inl rfl))
  simp only [Test.Good, extraTest] at ex
  have last := reflect ex.1 ex.2 hx
  rw [last, endpoint_sum, eqPoints_mle _ _ h.length]
  rfl

theorem sound {l : Level} {c : Claim} {S : List E4} {T : Table}
    (h : l.Checked c) (good : ∀ q ∈ l.draws c T, q.Good S)
    (out : l.output.TrueAt T) : c.TrueAt (up T) := by
  have link := extra_sound h good out
  simp only [draws,List.mem_append] at good
  have ordinary := ordinary_sound T c.pt c.mixer l.extra S [] l.steps h.links
    (fun q hq => good q (.inl hq)) link
  have dim : l.steps.length = c.pt.length := by simpa [r] using h.length
  simp only [dim, List.nil_append] at ordinary
  unfold Claim.TrueAt
  rw [← body_sum]
  exact ordinary.symm.trans h.begin

end Level

/-- Only the leaf receives a terminal opening. Internal values arise
from the same bottom table by combining adjacent fractions. -/
def bottom (γ : E4) (rows : List Row) : Table := fun i =>
  let r := rows[i]?.getD (0,0)
  (r.2, γ + embedF4 r.1)

def layer (T : Table) : Nat → Table
  | 0 => T
  | n+1 => up (layer T n)

def finish : Claim → List Level → Claim
  | c, [] => c
  | _, l::ls => finish l.output ls

def Session : Claim → List Level → Prop
  | _, [] => True
  | c, l::ls => l.Checked c ∧ Session l.output ls

noncomputable def schedule (T : Table) : Claim → List Level → List Test
  | _, [] => []
  | c, l::ls => l.draws c (layer T ls.length) ++ schedule T l.output ls

theorem dimension {c : Claim} {ls : List Level} (ok : Session c ls) :
    (finish c ls).pt.length = c.pt.length + ls.length := by
  induction ls generalizing c with
  | nil => rfl
  | cons l ls ih =>
    rw [Session] at ok
    rw [finish, ih ok.2, Level.output, List.length_cons, List.length_cons, ok.1.length]
    omega

theorem session_sound {c : Claim} {ls : List Level} {T : Table} {S : List E4}
    (ok : Session c ls) (good : ∀ q ∈ schedule T c ls, q.Good S)
    (opening : (finish c ls).TrueAt T) : c.TrueAt (layer T ls.length) := by
  induction ls generalizing c with
  | nil => exact opening
  | cons l ls ih =>
    rw [Session] at ok
    simp only [schedule,List.mem_append] at good
    exact Level.sound ok.1 (fun q hq => good q (.inl hq))
      (ih ok.2 (fun q hq => good q (.inr hq)) opening)

def Public : Claim → List Level → Prop
  | _, [] => True
  | c, l::ls => l.Public c ∧ Public l.output ls

def obligations : Claim → List Level → List E4
  | _, [] => []
  | c, l::ls => l.obligations c ++ obligations l.output ls

theorem session_of_ledger {c : Claim} {ls : List Level} (h : Public c ls)
    (ledger : ∀ v ∈ obligations c ls, v = 0) : Session c ls := by
  induction ls generalizing c with
  | nil => trivial
  | cons l ls ih =>
    rw [Public] at h
    rw [obligations] at ledger
    exact ⟨⟨h.1, ledger _ (List.mem_append_left _ (.head _)),
        ledger _ (List.mem_append_left _ (.tail _ (.head _)))⟩,
      ih h.2 (fun v hv => ledger v (List.mem_append_right _ hv))⟩

def block (rows : List Row) (n i : Nat) :=
  (List.range (2^n)).map fun j => rows[2^n * i + j]?.getD (0,0)

theorem block_succ (rows : List Row) (n i : Nat) :
    block rows (n+1) i = block rows n (2*i) ++ block rows n (2*i+1) := by
  have base : 2^(n+1)*i = 2^n*(2*i) := by rw [Nat.pow_succ,Nat.mul_assoc]
  apply List.ext_getElem (by simp [block,Nat.pow_succ,Nat.mul_two])
  intro j hj hk
  by_cases lo : j < (block rows n (2*i)).length
  · rw [List.getElem_append_left lo]
    simp only [block,List.getElem_map,List.getElem_range,base]
  · rw [List.getElem_append_right (Nat.le_of_not_lt lo)]
    simp only [block,List.getElem_map,List.getElem_range,List.length_map,List.length_range,base] at *
    have hjn : 2^n ≤ j := by simpa [block] using Nat.le_of_not_lt lo
    rw [Nat.mul_add, Nat.mul_one, Nat.add_assoc, Nat.add_sub_of_le hjn]

theorem tree (γ : E4) (rows : List Row) (n i : Nat) :
    FractionTree γ (block rows n i) (layer (bottom γ rows) n i).1
      (layer (bottom γ rows) n i).2 := by
  induction n generalizing i with
  | zero =>
    simp only [block,Nat.pow_zero,Nat.one_mul,List.range_one,List.map_cons,List.map_nil,
      Nat.add_zero,layer,bottom]
    exact FractionTree.input _ _
  | succ n ih =>
    rw [block_succ]
    exact FractionTree.join (ih (2*i)) (ih (2*i+1))

theorem block_full (rows : List Row) (n : Nat) (dim : rows.length = 2^n) :
    block rows n 0 = rows := by
  unfold block
  rw [← dim]
  apply List.ext_getElem (by simp)
  intro i hi hj
  simp [List.getElem?_eq_getElem hj]

def initial : Claim := ⟨[], 0, 0⟩

/-- The terminal claim is a single mixed evaluation, even at depth zero.
No intermediate table openings are supplied. -/
theorem root {γ : E4} {rows : List Row} {ls : List Level} {S : List E4}
    (dim : rows.length = 2^ls.length)
    (checks : Public initial ls)
    (ledger : ∀ v ∈ obligations initial ls, v = 0)
    (good : ∀ q ∈ schedule (bottom γ rows) initial ls, q.Good S)
    (opening : mle (fun i => (rows[i]?.getD (0,0)).2 +
        (finish initial ls).mixer * (γ + embedF4 (rows[i]?.getD (0,0)).1))
        (finish initial ls).pt = (finish initial ls).value) :
    ∃ d, FractionTree γ rows 0 d := by
  have h := session_sound (session_of_ledger checks ledger) good opening
  have t := tree γ rows ls.length 0
  rw [block_full rows _ dim] at t
  simp only [Claim.TrueAt,initial,eval,mle,mix,Semiring.zero_mul,Semiring.add_zero] at h
  rw [h] at t
  exact ⟨_,t⟩

/-- The sum of the local root bounds. This cost covers the GKR challenge
schedule separately from ledger batching and the final linear opening. -/
def cost (qs : List Test) := (qs.map Test.cost).sum

theorem cost_append (a b : List Test) : cost (a ++ b) = cost a + cost b := by
  simp [cost]

theorem tests_cost (T : Table) (pt : List E4) (m : E4) (pre : List E4) (s : Steps) :
    cost (tests T pt m pre s) = 3*s.length := by
  induction s generalizing pre with
  | nil => rfl
  | cons p s ih =>
    obtain ⟨q,x⟩ := p
    rw [tests]
    change 3 + cost (tests T pt m (pre ++ [x]) s) = _
    rw [ih,List.length_cons]; omega

theorem draws_cost (T : Table) {l : Level} {c : Claim} (ok : l.Public c) :
    cost (l.draws c T) = 3*c.pt.length + 5 := by
  rw [Level.draws, cost_append, tests_cost]
  have dim : l.steps.length = c.pt.length := by simpa [Level.r] using ok.length
  rw [dim]
  unfold sideTest
  split <;> rfl

theorem schedule_cost (T : Table) {c : Claim} {ls : List Level} (ok : Public c ls) :
    2*cost (schedule T c ls) =
      6*c.pt.length*ls.length + 7*ls.length + 3*ls.length*ls.length := by
  induction ls generalizing c with
  | nil => simp [schedule,cost]
  | cons l ls ih =>
    rw [Public] at ok
    rw [schedule,cost_append,draws_cost _ ok.1,Nat.mul_add,ih ok.2,Level.output,
      List.length_cons,ok.1.length,List.length_cons]
    grind only

theorem max_cost (T : Table) {ls : List Level} (ok : Public initial ls)
    (cap : ls.length ≤ 19) : cost (schedule T initial ls) ≤ 608 := by
  have h := schedule_cost T ok
  have m := Nat.mul_le_mul (Nat.mul_le_mul_left 3 cap) cap
  simp only [initial,List.length_nil,Nat.mul_zero,Nat.zero_mul] at h ⊢
  omega

end Spliff.FastHidingPcs.LogUp.Rounds

namespace Spliff.WholeSystemSecurity.Radix.LogUp12

open FastHidingPcs FastHidingPcs.LogUp.Rounds SingleRingZeroBridge

set_option autoImplicit false

/-- Construct the existing branch interface with no root hypothesis.
Shape checks and the pole and weight guards remain explicit. -/
theorem checked_of_rounds {tag n : Nat} {keyT : Terminal tag}
    {l : LogUp.Tail keyT riceK column n} {p : E4 × E4} {ls : List Level} {S : List E4}
    (fits : 8*l.logical ≤ 24576) (cols : l.cols = columns l.logical l.narrow)
    (padded : ∀ j, rings l.logical l.narrow * 64 ≤ j → j < l.cols * column * 64 → l.words j = 0)
    (outside : p.1 ≠ embedF4 p.1.a.a) (weight : p.2 ≠ 0)
    (depth : domain l.logical l.narrow = 2^ls.length)
    (checks : Public initial ls) (ledger : ∀ v ∈ obligations initial ls, v = 0)
    (good : ∀ q ∈ schedule (bottom p.1 (l.rows p.2
      (domain l.logical l.narrow - (2*l.logical*64 + bins l.narrow)))) initial ls, q.Good S)
    (opening : (finish initial ls).TrueAt (bottom p.1 (l.rows p.2
      (domain l.logical l.narrow - (2*l.logical*64 + bins l.narrow))))) :
    LeafCheck l p := by
  obtain ⟨d,tree⟩ := root ((padded_length l fits p.2).trans depth) checks ledger good opening
  exact ⟨fits,cols,padded,outside,weight,0,d,0,tree,by decide⟩

end Spliff.WholeSystemSecurity.Radix.LogUp12

namespace Spliff.FastHidingPcs.LogUp.Rounds

open SingleRingZeroBridge
set_option autoImplicit false

/-- The strategy chooses a comparison from the already revealed prefix.
The next coin replaces the placeholder in the chosen test. -/
def path : (List E4 → Test) → List E4 → List Test
  | _, [] => []
  | P, x::xs => { P [] with draw := x } :: path (fun pre => P (x::pre)) xs

open Classical in
noncomputable def missed (S : List E4) (q : Test) (x : E4) :=
  decide (¬ Test.Good { q with draw := x } S)

theorem missed_count (q : Test) (S : List E4) (nd : S.Nodup) :
    (S.filter (missed S q)).length ≤ q.cost := by
  have e : S.filter (missed S q) = bad S q.left q.right := by
    classical
    unfold missed Test.Good bad
    split
    · apply List.filter_eq_nil_iff.mpr
      intro x hx
      simp [hx]
    · apply List.filter_congr
      intro x hx
      simp [hx]
  rw [e]
  exact q.bound S nd

/-- Count any event which requires a failed test on a path of cost at
most B. Rejected tapes impose no requirements on the strategy. -/
theorem adaptive_count (S : List E4) (nd : S.Nodup) (n B : Nat) (P : List E4 → Test)
    (event : List E4 → Bool)
    (need : ∀ xs, event xs = true →
      cost (path P xs) ≤ B ∧ ¬ (∀ q ∈ path P xs, q.Good S)) :
    ((tuples S n).filter event).length * S.length ≤ B * S.length^n := by
  induction n generalizing P B event with
  | zero =>
    have e : event [] ≠ true := fun h => (need [] h).2 (by simp [path])
    simp [tuples,e]
  | succ n ih =>
    let q := P []
    let count (x : E4) := ((tuples S n).filter (fun xs => event (x::xs))).length
    have unfoldCount : ((tuples S (n+1)).filter event).length = (S.map count).sum := by
      simp only [tuples,List.filter_flatMap,List.length_flatMap,List.filter_map,
        List.length_map,Function.comp_def,count]
    rw [unfoldCount]
    by_cases cap : q.cost ≤ B
    · have bound (x : E4) : count x * S.length ≤
          if missed S q x then S.length^(n+1) else (B-q.cost)*S.length^n := by
        split
        · rw [Nat.pow_succ,← tuples_size]
          exact Nat.mul_le_mul_right _ (List.length_filter_le ..)
        · next h =>
          apply ih (B-q.cost) (fun pre => P (x::pre)) (fun xs => event (x::xs))
          intro xs e
          obtain ⟨small,fail⟩ := need (x::xs) e
          rw [path] at small fail
          change q.cost + cost (path (fun pre => P (x::pre)) xs) ≤ B at small
          refine ⟨by omega,fun tail => fail ?_⟩
          have good : Test.Good {q with draw := x} S := by
            apply Classical.byContradiction
            intro hn
            apply h
            unfold missed
            classical
            exact _root_.decide_eq_true hn
          intro test ht
          rcases List.mem_cons.mp ht with rfl | later
          · exact good
          · exact tail _ later
      have mul (l : List E4) :
          (l.map count).sum * S.length = (l.map fun x => count x * S.length).sum := by
        induction l with
        | nil => simp
        | cons x xs hx => simp only [List.map_cons,List.sum_cons,Nat.add_mul,hx]
      rw [mul]
      refine Nat.le_trans (sum_cap S _ _ _ _ bound) ?_
      refine Nat.le_trans (Nat.add_le_add_right
        (Nat.mul_le_mul_right _ (missed_count q S nd)) _) ?_
      have eq : S.length*((B-q.cost)*S.length^n) = (B-q.cost)*S.length^(n+1) := by
        rw [Nat.pow_succ]; ac_rfl
      rw [eq,← Nat.add_mul,Nat.add_sub_of_le cap]
      exact Nat.le_refl _
    · have zero (x : E4) : count x = 0 := by
        unfold count
        rw [List.filter_eq_nil_iff.mpr (by
          intro xs _ h
          have small := (need (x::xs) h).1
          rw [path] at small
          exact cap (Nat.le_trans (Nat.le_add_right _ _) small))]
        rfl
      simp only [show count = (fun _ => 0) from funext zero]
      have sum_zero (l : List E4) : (l.map (fun _ => (0:Nat))).sum = 0 := by
        induction l <;> simp [*]
      rw [sum_zero,Nat.zero_mul]
      exact Nat.zero_le _

/-- For a fixed false root, every accepting tape must hit a comparison
collision. The causal path hypothesis fixes both functions at each prefix,
including pads and tables used to evaluate them, before that coin. -/
theorem false_root_count {γ : E4} {rows : List Row} (falseRoot : ¬ ∃ d, FractionTree γ rows 0 d)
    (S : List E4) (nd : S.Nodup) (n : Nat) (P : List E4 → Test) (accept : List E4 → Bool)
    (plays : ∀ xs, accept xs = true → ∃ ls : List Level,
      ls.length ≤ 19 ∧ rows.length = 2^ls.length ∧ Public initial ls ∧
      (∀ v ∈ obligations initial ls, v = 0) ∧
      (finish initial ls).TrueAt (bottom γ rows) ∧
      schedule (bottom γ rows) initial ls = path P xs) :
    ((tuples S n).filter accept).length * S.length ≤ 608 * S.length^n := by
  apply adaptive_count _ nd _ _ P
  intro xs ok
  obtain ⟨ls,cap,dim,checks,ledger,opening,eq⟩ := plays xs ok
  rw [← eq]
  exact ⟨max_cost _ checks cap, fun good => falseRoot (root dim checks ledger good opening)⟩

end Spliff.FastHidingPcs.LogUp.Rounds
