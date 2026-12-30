import Spliff.Polynomial
import Spliff.Binding
import Spliff.LeafSumcheck
import PositiveConeGram.Gadgets
import PositiveConeGram.TopLevel

open Lean.Grind PositiveConeGram.Gadgets PositiveConeGram.TopLevel
open PositiveConeGram.SchwartzZippel
namespace Spliff.Bus
set_option maxHeartbeats 1000000
section Product
variable {F : Type} [CommRing F]

def product : List F → F → F
  | [], _ => 1
  | a::xs, z => (z-a) * product xs z

theorem product_degree (xs : List F) : Degree xs.length (product xs) := by
  induction xs with
  | nil => exact degree_const _ 1
  | cons a xs ih => exact degree_linear ih a

theorem product_perm {xs ys : List F} (h : xs.Perm ys) (z : F) :
    product xs z = product ys z := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp only [product,ih]
  | swap => simp only [product]; grind only
  | trans _ _ h₁ h₂ => exact h₁.trans h₂

theorem product_diff_degree : ∀ (xs ys : List F),
    1 ≤ xs.length → xs.length = ys.length →
    Degree (xs.length - 1) (fun z => product xs z - product ys z)
  | [], _, h1, _ => by simp at h1
  | [_], [], _, hlen => by simp at hlen
  | [a], [b], _, _ => by
    intro x y
    simp only [product]
    grind only
  | _ :: _ :: _, [], _, hlen => by simp at hlen
  | _ :: _ :: _, [_], _, hlen => by simp at hlen
  | a :: x1 :: xs, b :: y1 :: ys, _, hlen => by
    have hlen' : (x1 :: xs).length = (y1 :: ys).length := by simp at hlen ⊢; omega
    have ih := product_diff_degree (x1 :: xs) (y1 :: ys) (by simp) hlen'
    simp only [List.length_cons, Nat.add_sub_cancel] at ih ⊢
    have hlin := degree_linear ih a
    have hsc := degree_scale (product_degree (y1 :: ys)) (a - b)
    rw [← hlen'] at hsc
    simp only [List.length_cons] at hsc
    have hcomb := degree_sub hlin hsc
    have heq : (fun z => (z - a) * (product (x1 :: xs) z - product (y1 :: ys) z) -
          (a - b) * product (y1 :: ys) z) =
        (fun z => product (a :: x1 :: xs) z - product (b :: y1 :: ys) z) := by
      funext z; simp only [product]; grind only
    rwa [heq] at hcomb

variable [Domain F]

theorem root_mem {xs : List F} {z : F} (h : product xs z = 0) : z ∈ xs := by
  induction xs with
  | nil => exact False.elim (Domain.distinct h)
  | cons a xs ih =>
    by_cases ha : z = a
    · simp [ha]
    · exact .tail _ (ih (Domain.cancel (x:=z-a) (by grind only) h))

/-- Monic leading-term cancellation (`z^n - z^n = 0`) means `n` distinct points already
    uniquely determine the multiset of roots of a degree-`n` monic product (`xs.length ≤ S.length`). -/
theorem product_determines_le [DecidableEq F] (xs ys : List F) (len : xs.length = ys.length)
    (S : List F) (nd : S.Nodup) (many : xs.length ≤ S.length)
    (h : ∀ z ∈ S, product xs z = product ys z) : xs.Perm ys := by
  induction xs generalizing S ys with
  | nil =>
    have : ys = [] := List.eq_nil_of_length_eq_zero len.symm
    subst ys; exact .nil
  | cons x xs ih =>
    have hdeg : Degree xs.length (fun z => product (x :: xs) z - product ys z) := by
      simpa only [List.length_cons, Nat.add_sub_cancel] using
        product_diff_degree (x :: xs) ys (by simp) len
    have eq : product (x::xs) x = product ys x := by
      apply Classical.byContradiction
      intro ne
      have ub := roots_le hdeg S nd
        (fun r hr => by have := h r hr; grind only) ⟨x, by grind only⟩
      simp only [List.length_cons] at many
      omega
    have mem : x ∈ ys := root_mem (by rw [← eq, product]; grind only)
    have perm := List.perm_cons_erase mem
    have len' : xs.length = (ys.erase x).length := by rw [List.length_erase_of_mem mem]; simp at len; omega
    have more : xs.length ≤ (S.erase x).length := by
      have := List.le_length_erase (l := S) (a := x)
      simp only [List.length_cons] at many; omega
    refine (List.Perm.cons x (ih _ len' _ (nd.erase x) more ?_)).trans perm.symm
    intro z hz
    have ne : z ≠ x := fun e => nd.not_mem_erase (e ▸ hz)
    have e := (h z (List.mem_of_mem_erase hz)).trans (product_perm perm z)
    simp only [product] at e
    have diff := Domain.cancel (x:=z-x) (y:=product xs z - product (ys.erase x) z)
      (by grind only) (by grind only)
    grind only

theorem product_determines [DecidableEq F] (xs ys : List F) (len : xs.length = ys.length)
    (S : List F) (nd : S.Nodup) (many : xs.length < S.length)
    (h : ∀ z ∈ S, product xs z = product ys z) : xs.Perm ys :=
  product_determines_le xs ys len S nd (Nat.le_of_lt many) h

/-- Tightened monic grand-product Schwartz–Zippel bound: if `xs` and `ys` have equal length `n`
    and are not permutations of one another, `product xs z = product ys z` holds on at most
    `n - 1` distinct points `z ∈ S` (since leading `z^n` cancels!). -/
theorem product_error [DecidableEq F] (xs ys : List F) (len : xs.length = ys.length)
    (S : List F) (nd : S.Nodup) (hit : F → Bool)
    (eq : ∀ z ∈ S, hit z = true → product xs z = product ys z) :
    xs.Perm ys ∨ (S.filter hit).length ≤ xs.length - 1 := by
  cases xs with
  | nil =>
    have : ys = [] := List.eq_nil_of_length_eq_zero len.symm
    subst ys; exact .inl .nil
  | cons a xs' =>
    by_cases many : (a :: xs').length ≤ (S.filter hit).length
    · exact .inl (product_determines_le (a :: xs') ys len _ (nd.filter hit) many
        (fun z hz => (List.mem_filter.mp hz).elim (eq z)))
    · simp only [List.length_cons, Nat.add_sub_cancel] at many ⊢
      exact .inr (by omega)
end Product

def pin (z : Int) :=
  decide ((2*z = 0 ∨ 2*z = 1) ∧ (-2*z = 0 ∨ -2*z = 1))

theorem pin_iff {z : Int} : pin z = true ↔ z = 0 := by
  simp only [pin,decide_eq_true_eq,two_row_zero_pin_iff]

structure MulTrace where
  digits : Vec
  carry : Vec

def value (x : Fp) : Int := x.val
def limbs (x : Fp) := limb (value x)
def MulTrace.out (w : MulTrace) := evalBase 65536 8 w.digits
def MulTrace.check (w : MulTrace) (x y : Fp) :=
  allBelow 8 fun i => pin (defect 65536 4 (limbs x) (limbs y) w.digits w.carry i)

private theorem eval_limbs (x : Int) : evalBase 65536 4 (limb x) = x := by
  have e := recombine x
  simp only [evalBase,evalPoly,sumR]
  grind only

theorem limb_value (x : Fp) : evalBase 65536 4 (limbs x) = value x :=
  eval_limbs (value x)

theorem mul_sound {x y : Fp} {w : MulTrace} (h : w.check x y = true) :
    w.out = value x * value y := by
  have c : PolyCarry 65536 4 (limbs x) (limbs y) w.digits w.carry :=
    fun i hi => pin_iff.mp (allBelow_iff.mp h i hi)
  have e := polyCarryMul_sound_over_Z c
  rw [limb_value,limb_value] at e
  exact e.symm

def honestMul (x y : Fp) : MulTrace :=
  let d := convolution 4 (limbs x) (limbs y)
  ⟨digits 65536 d, carries 65536 d⟩

private theorem limb_box_of_lt (x : Nat) (hx : x < 2^64) : InBox 65536 4 (limb x) := by
  intro i hi
  have e : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
  rcases e with rfl|rfl|rfl|rfl <;> simp only [limb] <;> omega

theorem limb_box (x : Fp) : InBox 65536 4 (limbs x) :=
  limb_box_of_lt x.val (Nat.lt_trans x.isLt (by decide))

theorem honestMul_ok (x y : Fp) : (honestMul x y).check x y = true := by
  have e := polyCarryMul_complete (by decide : (2 : Int) ≤ 65536) (by decide : 0 < 4)
    (limb_box x) (limb_box y)
  exact allBelow_iff.mpr fun i hi => pin_iff.mpr (e.2.2.2.1 i hi)

def coord (x : Fp3) : Nat → Fp
  | 0 => x.a
  | 1 => x.b
  | _ => x.c

structure Row where
  next : Fp3
  quotient : Vec
  mul : Nat → Nat → MulTrace

def Row.raw (w : Row) (i : Nat) :=
  let t := fun j k => (w.mul j k).out
  match i with
  | 0 => t 0 0 + 5*(t 1 2 + t 2 1)
  | 1 => t 0 1 + t 1 0 + 5*t 2 2
  | _ => t 0 2 + t 1 1 + t 2 0

def Row.check (w : Row) (x y : Fp3) :=
  (allBelow 3 fun i => allBelow 3 fun j => (w.mul i j).check (coord x i) (coord y j)) &&
  allBelow 3 fun i => pin (value (coord w.next i) - w.raw i - p*w.quotient i)

attribute [local instance] Ring.intCast

theorem cast_value (x : Fp) : Int.cast (R:=Fp) (value x) = x := by
  change Fin.ofNat p x.val = x
  exact Fin.ext (Nat.mod_eq_of_lt x.isLt)

def Row.products (w : Row) (x y : Fp3) :=
  allBelow 3 fun i => allBelow 3 fun j => (w.mul i j).check (coord x i) (coord y j)

theorem raw_correct {x y : Fp3} {w : Row} (hm : w.products x y = true)
    (i : Nat) (hi : i < 3) : Int.cast (R:=Fp) (w.raw i) = coord (x*y) i := by
  have m (i j : Nat) (hi : i < 3) (hj : j < 3) :
      Int.cast (R:=Fp) (w.mul i j).out = coord x i * coord y j := by
    rw [mul_sound (allBelow_iff.mp (allBelow_iff.mp hm i hi) j hj),Ring.intCast_mul,cast_value,cast_value]
  rw [Fp3.mul_def]
  have cases : i = 0 ∨ i = 1 ∨ i = 2 := by omega
  rcases cases with rfl | rfl | rfl
  · simp only [Row.raw,Ring.intCast_add,Ring.intCast_mul,m 0 0 (by decide) (by decide),
        m 1 2 (by decide) (by decide),m 2 1 (by decide) (by decide),coord]
    rfl
  · simp only [Row.raw,Ring.intCast_add,Ring.intCast_mul,m 0 1 (by decide) (by decide),
        m 1 0 (by decide) (by decide),m 2 2 (by decide) (by decide),coord]
    rfl
  · simp only [Row.raw,Ring.intCast_add,m 0 2 (by decide) (by decide),
        m 1 1 (by decide) (by decide),m 2 0 (by decide) (by decide),coord]

theorem row_sound {x y : Fp3} {w : Row} (h : w.check x y = true) : w.next = x*y := by
  obtain ⟨hm,hq⟩ := Bool.and_eq_true_iff.mp h
  have q (i : Nat) (hi : i < 3) : coord w.next i = Int.cast (R:=Fp) (w.raw i) := by
    have e := congrArg (Int.cast (R:=Fp)) (pin_iff.mp (allBelow_iff.mp hq i hi))
    rw [Ring.intCast_sub,Ring.intCast_sub,Ring.intCast_mul,cast_value,
      show Int.cast (R:=Fp) (p : Int) = 0 by decide +kernel,Ring.intCast_zero] at e
    grind only
  exact Fp3.ext ((q 0 (by decide)).trans (raw_correct hm _ (by decide)))
    ((q 1 (by decide)).trans (raw_correct hm _ (by decide)))
    ((q 2 (by decide)).trans (raw_correct hm _ (by decide)))

def run (z acc : Fp3) : List Fp3 → List Row → Option Fp3
  | [], [] => some acc
  | a::xs, w::ws => if w.check acc (z-a) then run z w.next xs ws else none
  | _, _ => none

theorem run_sound {z acc out : Fp3} {xs : List Fp3} {ws : List Row}
    (h : run z acc xs ws = some out) : out = acc * product xs z := by
  induction xs generalizing acc ws with
  | nil =>
    cases ws <;> simp_all [run,product,Semiring.mul_one]
  | cons a xs ih =>
    cases ws with
    | nil => simp [run] at h
    | cons w ws =>
      rw [run] at h
      split at h
      · next hw => rw [ih h,row_sound hw,product,Semiring.mul_assoc]
      · contradiction

def makeRow (a b : Fp3) : Row :=
  let w : Row := ⟨a*b,fun _ => 0,fun i j => honestMul (coord a i) (coord b j)⟩
  {w with quotient := fun i => (value (coord w.next i) - w.raw i) / (p:Int)}

def generate (z acc : Fp3) : List Fp3 → List Row
  | [] => []
  | x::xs =>
    let w := makeRow acc (z-x)
    w :: generate z w.next xs

theorem makeRow_ok (x y : Fp3) : (makeRow x y).check x y = true := by
  have good : (makeRow x y).products x y = true :=
    allBelow_iff.mpr (fun _ _ => allBelow_iff.mpr fun _ _ => honestMul_ok _ _)
  apply Bool.and_eq_true_iff.mpr
  refine ⟨good,allBelow_iff.mpr fun i hi => pin_iff.mpr ?_⟩
  let r := value (coord (x*y) i) - (makeRow x y).raw i
  have eq : Int.cast (R:=Fp) r = 0 := by
    unfold r
    rw [Ring.intCast_sub,cast_value,raw_correct good i hi]
    grind only
  change r - p*(r/(p:Int)) = 0
  rw [Int.mul_ediv_cancel_of_dvd (Int.dvd_of_emod_eq_zero (fp_cast_zero r eq)),Int.sub_self]

theorem generate_ok (z acc : Fp3) (xs : List Fp3) :
    run z acc xs (generate z acc xs) = some (acc * product xs z) := by
  induction xs generalizing acc with
  | nil => simp [run,generate,product,Semiring.mul_one]
  | cons a xs ih =>
    simp only [generate,run,makeRow_ok,↓reduceIte,ih,product,← Semiring.mul_assoc]
    rfl

structure Events where
  left : List Fp3
  right : List Fp3

def Events.payload (e : Events) : Vec := fun i =>
  let j := i%6
  let side := if j<3 then e.left else e.right
  value (coord (side[i/6]?.getD 0) (j%3))

def Events.valid (e : Events) (n : Nat) := e.left.length = n ∧ e.right.length = n

theorem coord_inj {x y : Fp3} (h : ∀ i, i < 3 → value (coord x i) = value (coord y i)) :
    x = y := by
  apply Fp3.ext
  · exact Fin.ext (Int.ofNat_inj.mp (h 0 (by decide)))
  · exact Fin.ext (Int.ofNat_inj.mp (h 1 (by decide)))
  · exact Fin.ext (Int.ofNat_inj.mp (h 2 (by decide)))

theorem payload_inj {x y : Events} {n : Nat} (hx : x.valid n) (hy : y.valid n)
    (eq : ∀ i, i < 6*n → x.payload i = y.payload i) : x = y := by
  obtain ⟨xl,xr⟩ := hx
  obtain ⟨yl,yr⟩ := hy
  have l : x.left = y.left := by
    refine List.ext_getElem (xl.trans yl.symm) fun i hi hj => coord_inj fun j hj' => ?_
    have e := eq (6*i+j) (by omega)
    simpa only [Events.payload,show (6*i+j)%6=j by omega,show (6*i+j)/6=i by omega,
      Nat.mod_eq_of_lt hj',hj',↓reduceIte,List.getElem?_eq_getElem hi,List.getElem?_eq_getElem hj,
      Option.getD_some] using e
  have r : x.right = y.right := by
    refine List.ext_getElem (xr.trans yr.symm) fun i hi hj => coord_inj fun j hj' => ?_
    have e := eq (6*i+(3+j)) (by omega)
    simpa only [Events.payload,show (6*i+(3+j))%6=3+j by omega,show (6*i+(3+j))/6=i by omega,
      show (3+j)%3=j by omega,show ¬3+j<3 by omega,↓reduceIte,
      List.getElem?_eq_getElem hi,List.getElem?_eq_getElem hj,Option.getD_some] using e
  cases x; cases y; simp_all

/-- A row commits 3 residues, 3 quotients as signed high and low words,
    and 9 schoolbook products of 8 digits and 7 carries each. -/
def Row.words (w : Row) : List Int :=
  (List.range 3).map (fun j => value (coord w.next j)) ++
  (List.range 3).flatMap (fun i => [w.quotient i % (p:Int),w.quotient i / (p:Int)]) ++
  (List.range 9).flatMap fun i =>
    let m := w.mul (i/3) (i%3)
    (List.range 8).map m.digits ++ (List.range 7).map m.carry

structure Reply where
  events : Events
  a : List Row
  b : List Row
  u₂ : Vec

def Reply.words (t : Reply) := ((t.a ++ t.b).flatMap Row.words).toArray

-- Pass the materialized table to the accessor before partially applying it.
-- Otherwise the compiler can rebuild the entire tape for each digit.
@[noinline] def wordAt (xs : Array Int) (i : Nat) : Int := xs[i]?.getD 0

/-- Follow the first chain forward, then the second backwards, with both
    outside endpoints pinned to 1. The meeting value can be zero. -/
def bus (z : Fp3) (t : Reply) : Bool :=
  match run z 1 t.events.left t.a, run z 1 t.events.right t.b with
  | some a, some b => decide (a = b)
  | _, _ => false

theorem bus_sound {z : Fp3} {t : Reply} (h : bus z t = true) :
    product t.events.left z = product t.events.right z := by
  unfold bus at h
  split at h
  · next a b ea eb =>
    have ha := run_sound ea
    have hb := run_sound eb
    rw [Semiring.one_mul] at ha hb
    exact ha.symm.trans ((_root_.of_decide_eq_true h).trans hb)
  · contradiction

def verify (k₁ k₂ : Key) (n : Nat) (u₁ : Vec) (z : Fp3) (t : Reply) :=
  decide (t.events.left.length = n ∧ t.events.right.length = n) &&
    checkRoot k₁ (6*n) u₁ t.events.payload &&
    checkRoot k₂ (288*n) t.u₂ (wordAt t.words) && bus z t

/-- Only the first root is fixed across challenges. Round-two replies,
    quotients and even the proposed opening of the first root may adapt.
    Every collision disjunct names the exact constructed difference vector
    between `e.payload` and an accepting reply `(P z).events.payload` (zero existential vacuity),
    and the root count is tightened to `n - 1` via monic leading-term cancellation. -/
theorem committedBus_sound {k₁ : Key} (k₂ : Key) {n : Nat} {u₁ : Vec}
    (hq : 131070 < k₁.q) (e : Events) (he : e.valid n)
    (opened : Opens k₁ (6*n) u₁ e.payload) (S : List Fp3) (nd : S.Nodup)
    (P : Fp3 → Reply) :
    e.left.Perm e.right ∨
    (S.filter fun z => verify k₁ k₂ n u₁ z (P z)).length ≤ n - 1 ∨
    ∃ z ∈ S, verify k₁ k₂ n u₁ z (P z) = true ∧
      Collision k₁ (4*(6*n)) 131070
        (fun i => digitDecomp e.payload i - digitDecomp (P z).events.payload i) := by
  by_cases col : ∃ z ∈ S, verify k₁ k₂ n u₁ z (P z) = true ∧
      Collision k₁ (4*(6*n)) 131070
        (fun i => digitDecomp e.payload i - digitDecomp (P z).events.payload i)
  · exact .inr (.inr col)
  have len := he.1.trans he.2.symm
  have h := product_error _ _ len S nd (fun z => verify k₁ k₂ n u₁ z (P z)) (by
    intro z hzMem hz
    have hacc : verify k₁ k₂ n u₁ z (P z) = true := hz
    simp only [verify, Bool.and_eq_true, decide_eq_true_eq, checkRoot_iff] at hz
    rcases roots_bind hq opened hz.1.1.2 with eq | bad
    · rw [payload_inj he hz.1.1.1 eq]
      exact bus_sound hz.2
    · exact False.elim (col ⟨z, hzMem, hacc, bad⟩))
  rw [he.1] at h
  exact h.imp_right Or.inl

/-- Self-contained root extraction without an externally supplied `e : Events`:
    either `≤ n - 1` challenges in `S` accept, OR the first accepting challenge `z₀ ∈ S`
    opens `u₁` to a genuine permutation `(P z₀).events.left.Perm (P z₀).events.right`,
    OR two accepting challenges `z₀, z₁ ∈ S` construct an explicit `k₁` collision vector! -/
theorem committedBus_sound_from_root {k₁ : Key} (k₂ : Key) {n : Nat} {u₁ : Vec}
    (hq : 131070 < k₁.q) (S : List Fp3) (nd : S.Nodup) (P : Fp3 → Reply) :
    (S.filter fun z => verify k₁ k₂ n u₁ z (P z)).length ≤ n - 1 ∨
    (∃ z₀ ∈ S, verify k₁ k₂ n u₁ z₀ (P z₀) = true ∧
      (P z₀).events.valid n ∧ Opens k₁ (6*n) u₁ (P z₀).events.payload ∧
      (P z₀).events.left.Perm (P z₀).events.right) ∨
    (∃ z₀ ∈ S, ∃ z₁ ∈ S,
      verify k₁ k₂ n u₁ z₀ (P z₀) = true ∧ verify k₁ k₂ n u₁ z₁ (P z₁) = true ∧
      Collision k₁ (4*(6*n)) 131070
        (fun i => digitDecomp (P z₀).events.payload i - digitDecomp (P z₁).events.payload i)) := by
  cases hfilt : S.filter (fun z => verify k₁ k₂ n u₁ z (P z)) with
  | nil =>
    left; simp
  | cons z₀ zs =>
    have hz₀_mem_f : z₀ ∈ S.filter (fun z => verify k₁ k₂ n u₁ z (P z)) := by simp [hfilt]
    obtain ⟨hz₀_S, hz₀_acc⟩ := List.mem_filter.mp hz₀_mem_f
    have hz₀_dec := hz₀_acc
    simp only [verify, Bool.and_eq_true, decide_eq_true_eq, checkRoot_iff] at hz₀_dec
    have he₀ : (P z₀).events.valid n := hz₀_dec.1.1.1
    have hop₀ : Opens k₁ (6*n) u₁ (P z₀).events.payload := hz₀_dec.1.1.2
    rcases committedBus_sound k₂ hq (P z₀).events he₀ hop₀ S nd P with hperm | hcnt | ⟨z₁, hz₁_S, hz₁_acc, hcol⟩
    · exact .inr (.inl ⟨z₀, hz₀_S, hz₀_acc, he₀, hop₀, hperm⟩)
    · exact .inl (by rwa [← hfilt])
    · exact .inr (.inr ⟨z₀, hz₀_S, z₁, hz₁_S, hz₀_acc, hz₁_acc, hcol⟩)

/-- Explicit binding of round-two trace words `(t.a, t.b)` under `k₂` (`checkRoot k₂ (288*n) t.u₂`). -/
theorem reply_words_bind_k2 {k₁ k₂ : Key} {n : Nat} {u₁ : Vec} {z z' : Fp3} {t t' : Reply}
    (hq₂ : 131070 < k₂.q)
    (ht : verify k₁ k₂ n u₁ z t = true)
    (ht' : verify k₁ k₂ n u₁ z' t' = true)
    (hu₂ : ∀ r, r < k₂.rows → t.u₂ r = t'.u₂ r) :
    (∀ i, i < 288 * n → wordAt t.words i = wordAt t'.words i) ∨
    Collision k₂ (4 * (288 * n)) 131070
      (fun i => digitDecomp (wordAt t.words) i - digitDecomp (wordAt t'.words) i) := by
  simp only [verify, Bool.and_eq_true, checkRoot_iff] at ht ht'
  have hop : Opens k₂ (288 * n) t.u₂ (wordAt t.words) := ht.1.2
  have hop' : Opens k₂ (288 * n) t.u₂ (wordAt t'.words) :=
    ⟨ht'.1.2.1, fun r hr => (ht'.1.2.2 r hr).trans (hu₂ r hr).symm⟩
  exact roots_bind hq₂ hop hop'

end Spliff.Bus

namespace Spliff.Bus
open PositiveConeGram.Gates PositiveConeGram.Extraction

/-- Little-endian Boolean decomposition. -/
def bitAt (z : Int) : Vec
  | 0 => z%2
  | i+1 => bitAt (z/2) i

def decode : Nat → Vec → Int
  | 0, _ => 0
  | n+1, f => f 0 + 2*decode n (fun i => f (i+1))

theorem bitAt_bool (x : Int) (i : Nat) : bitAt x i = 0 ∨ bitAt x i = 1 := by
  induction i generalizing x with
  | zero => rw [bitAt]; omega
  | succ i ih => exact ih (x/2)

theorem decode_bits (n : Nat) (z : Int) (hz : 0 ≤ z ∧ z < 2^n) : decode n (bitAt z) = z := by
  induction n generalizing z with
  | zero => simp only [Int.pow_zero] at hz; rw [decode]; omega
  | succ n ih =>
    rw [Int.pow_succ] at hz
    change z%2 + 2*decode n (bitAt (z/2)) = z
    rw [ih _ (by omega)]
    omega

theorem decode_scale (n : Nat) (f : Vec) (c : Int) :
    decode n (fun i => f i*c) = decode n f * c := by
  induction n generalizing f with
  | zero => simp [decode]
  | succ n ih =>
    simp only [decode,ih (fun i => f (i+1))]
    grind only

theorem decode_congr (n : Nat) (f g : Vec) (h : ∀ i, i < n → f i = g i) :
    decode n f = decode n g := by
  induction n generalizing f g with
  | zero => rfl
  | succ n ih =>
    rw [decode,decode,h 0 (by omega),ih _ (fun i => g (i+1)) (fun i hi => h _ (by omega))]

/-- Only Boolean rows and linear equality pins appear in this relation.
    Each of the 256 partial products costs one topological AND row. -/
def LimbCone (x y z : Int) : Prop :=
  ∃ a b : Vec, ∃ t : Mat,
    (∀ i, i < 16 → (a i = 0 ∨ a i = 1) ∧ (b i = 0 ∨ b i = 1)) ∧
    pin (decode 16 a - x) = true ∧ pin (decode 16 b - y) = true ∧
    (∀ i, i < 16 → ∀ j, j < 16 → boolDefect (a i + b j - 2*t i j) = 0) ∧
    pin (decode 16 (fun i => decode 16 (t i)) - z) = true

theorem decode_products (a b : Vec) (t : Mat) (n : Nat)
    (ht : ∀ i, i < n → ∀ j, j < n → t i j = a i*b j) :
    decode n (fun i => decode n (t i)) = decode n a * decode n b := by
  rw [← decode_scale]
  apply decode_congr
  intro i hi
  rw [decode_congr n (t i) (fun j => a i * b j) (ht i hi)]
  simp only [Int.mul_comm (a i),decode_scale]

theorem limbCone_iff {x y : Int} (hx : 0 ≤ x ∧ x < 65536) (hy : 0 ≤ y ∧ y < 65536)
    (z : Int) : LimbCone x y z ↔ z = x*y := by
  constructor
  · rintro ⟨a,b,t,h,ax,by',prod,eq⟩
    have e := decode_products a b t 16 fun i hi j hj =>
      ((topological_and_one_row_iff _ _ _ (h i hi).1 (h j hj).2).mp (prod i hi j hj)).1
    rw [pin_iff] at ax by' eq
    rw [show decode 16 a = x by omega,show decode 16 b = y by omega] at e
    omega
  · intro hz
    have a := decode_bits 16 x hx
    have b := decode_bits 16 y hy
    refine ⟨bitAt x,bitAt y,fun i j => bitAt x i * bitAt y j,
      fun i _ => ⟨bitAt_bool x i,bitAt_bool y i⟩,pin_iff.mpr (by omega),pin_iff.mpr (by omega),?_,?_⟩
    · intro i _ j _
      rcases bitAt_bool x i with e|e <;> rcases bitAt_bool y j with f|f <;> simp only [e,f] <;> decide
    · rw [pin_iff,decode_products (bitAt x) (bitAt y) _ 16 (fun _ _ _ _ => rfl),a,b,hz,Int.sub_self]

def diagonal (P : Mat) (k : Nat) :=
  sumR 4 fun i => if i ≤ k ∧ k-i < 4 then P i (k-i) else 0

/-- Four 16-bit limbs on each side. Keep the cone independent of the
field so the top three bits of a full machine word are never discarded. -/
def LimbProductRows (w : MulTrace) (a b : Vec) : Prop :=
  ∃ P : Mat, (∀ i, i < 4 → ∀ j, j < 4 → LimbCone (a i) (b j) (P i j)) ∧
    ∀ k, k < 8 → pin (diagonal P k + incoming w.carry k - w.digits k -
      65536*outgoing 4 w.carry k) = true

private theorem limbProductRows_iff (w : MulTrace) {a b : Vec}
    (ha : InBox 65536 4 a) (hb : InBox 65536 4 b) :
    LimbProductRows w a b ↔ PolyCarry 65536 4 a b w.digits w.carry := by
  constructor
  · rintro ⟨P,h,c⟩ k hk
    have e : diagonal P k = convolution 4 a b k := by
      apply sumR_congr_ext
      intro i hi
      split
      · next h' => exact (limbCone_iff (ha i hi) (hb _ h'.2) _).mp (h _ hi _ h'.2)
      · rfl
    have eq := pin_iff.mp (c k hk)
    rw [e] at eq
    exact eq
  · intro h
    refine ⟨fun i j => a i * b j,fun i hi j hj => ?_,fun k hk => pin_iff.mpr (h k hk)⟩
    exact (limbCone_iff (ha i hi) (hb j hj) _).mpr rfl

def CarryCone (w : MulTrace) (x y : Fp) : Prop := LimbProductRows w (limbs x) (limbs y)

theorem carryCone_iff (w : MulTrace) (x y : Fp) : CarryCone w x y ↔ w.check x y = true := by
  rw [CarryCone,limbProductRows_iff w (limb_box x) (limb_box y)]
  simp only [MulTrace.check,allBelow_iff,pin_iff,PolyCarry]

/-- A full unsigned product, with eight base-65536 digits and seven
bounded carries. Both 64-bit output ports are constrained. -/
def UInt64Product (x y lo hi : UInt64) : Prop :=
  ∃ w : MulTrace, InBox 65536 8 w.digits ∧ InBox (4*65536) 7 w.carry ∧
    LimbProductRows w (limb x.toNat) (limb y.toNat) ∧
    w.out = (lo.toNat : Int) + 2^64 * hi.toNat

theorem uint64Product_iff (x y lo hi : UInt64) :
    UInt64Product x y lo hi ↔ lo = x*y ∧ hi.toNat = x.toNat*y.toNat / 2^64 := by
  have hx := limb_box_of_lt _ x.toNat_lt
  have hy := limb_box_of_lt _ y.toNat_lt
  have eq (w : MulTrace) (h : LimbProductRows w (limb x.toNat) (limb y.toNat)) :
      w.out = ↑(x.toNat*y.toNat : Nat) := by
    have mul := polyCarryMul_sound_over_Z ((limbProductRows_iff w hx hy).mp h)
    rw [eval_limbs,eval_limbs,← Int.natCast_mul] at mul
    exact mul.symm
  rw [← UInt64.toNat_inj, UInt64.toNat_mul]
  constructor
  · rintro ⟨w,_,_,rows,out⟩
    rw [eq w rows] at out
    have := lo.toNat_lt
    omega
  · intro halves
    let d := convolution 4 (limb x.toNat) (limb y.toNat)
    let w : MulTrace := ⟨digits 65536 d,carries 65536 d⟩
    obtain ⟨hd,hc,_,hp,_⟩ := polyCarryMul_complete (by decide) (by decide) hx hy
    have rows := (limbProductRows_iff w hx hy).mpr hp
    refine ⟨w,hd,hc,rows,?_⟩
    rw [eq w rows]
    omega

def RowCone (w : Row) (x y : Fp3) : Prop :=
  (∀ i, i < 3 → ∀ j, j < 3 → CarryCone (w.mul i j) (coord x i) (coord y j)) ∧
    ∀ i, i < 3 → pin (value (coord w.next i) - w.raw i - p*w.quotient i) = true

theorem rowCone_iff (w : Row) (x y : Fp3) : RowCone w x y ↔ w.check x y = true := by
  simp only [RowCone,Row.check,carryCone_iff,Bool.and_eq_true,allBelow_iff]

theorem rowCone_sound {w : Row} {x y : Fp3} (h : RowCone w x y) : w.next = x*y :=
  row_sound ((rowCone_iff ..).mp h)

theorem rowCone_complete (x y : Fp3) : RowCone (makeRow x y) x y :=
  (rowCone_iff ..).mpr (makeRow_ok x y)

def honestReply (k : Key) (z : Fp3) (e : Events) : Reply :=
  let t := Reply.mk e (generate z 1 e.left) (generate z 1 e.right) (fun _ => 0)
  {t with u₂ := k.root (288*e.left.length) (wordAt t.words)}

theorem bus_complete (k : Key) (z : Fp3) (e : Events) (same : e.left.Perm e.right) :
    bus z (honestReply k z e) = true := by
  simp only [bus,honestReply,generate_ok,product_perm same,decide_true]

end Spliff.Bus

namespace Spliff.Bus

/-- The inside of a committed cone proof. In this relation both tapes of
    rows and the event lists may remain private. -/
inductive Chain (z : Fp3) : Fp3 → List Fp3 → List Row → Fp3 → Prop where
  | done (acc : Fp3) : Chain z acc [] [] acc
  | step {w : Row} {acc x xs ws out} :
      RowCone w acc (z-x) → Chain z w.next xs ws out → Chain z acc (x::xs) (w::ws) out

theorem Chain.step_inv {z acc out x : Fp3} {w : Row} {xs : List Fp3} {ws : List Row}
    (h : Chain z acc (x :: xs) (w :: ws) out) :
    RowCone w acc (z - x) ∧ Chain z w.next xs ws out := by
  cases h with
  | step hw htail => exact ⟨hw, htail⟩

theorem chain_iff {z acc t : Fp3} {xs : List Fp3} {ws : List Row} :
    Chain z acc xs ws t ↔ run z acc xs ws = some t := by
  constructor
  · intro h
    induction h with
    | done => rfl
    | step h _ ih => rw [run,ite_eq_left ((rowCone_iff ..).mp h),ih]
  · intro h
    induction xs generalizing acc ws with
    | nil =>
      cases ws with
      | nil => have := Option.some.inj h; subst t; exact .done _
      | cons => contradiction
    | cons x xs ih =>
      cases ws with
      | nil => contradiction
      | cons w ws =>
        rw [run] at h
        split at h
        · next hw => exact .step ((rowCone_iff ..).mpr hw) (ih h)
        · contradiction

def Relation (k₁ k₂ : Key) (n : Nat) (u₁ : Vec) (z : Fp3) (t : Reply) :=
  t.events.valid n ∧ Opens k₁ (6*n) u₁ t.events.payload ∧
  Opens k₂ (288*n) t.u₂ (wordAt t.words) ∧
  ∃ meet, Chain z 1 t.events.left t.a meet ∧ Chain z 1 t.events.right t.b meet

theorem relation_iff (k₁ k₂ : Key) (n : Nat) (u₁ : Vec) (z : Fp3) (t : Reply) :
    Relation k₁ k₂ n u₁ z t ↔ verify k₁ k₂ n u₁ z t = true := by
  simp only [Relation,Events.valid,verify,Bool.and_eq_true,decide_eq_true_eq,checkRoot_iff,
    chain_iff,and_assoc]
  unfold bus
  cases run z 1 t.events.left t.a <;> cases run z 1 t.events.right t.b <;> simp [eq_comm]

/-- Composition rule for a proof system exposing an explicit extracted reply `replyOf z`
    on accepting challenges (zero bare existential `∃ t` or `∃ v`).
    The root count is tightened to `n - 1` via monic cancellation, and the collision
    disjunct constructs the exact difference vector against `e.payload`. -/
theorem private_bus_bound {k₁ : Key} (k₂ : Key) {n : Nat} {u₁ : Vec}
    (hq : 131070 < k₁.q) (e : Events) (he : e.valid n)
    (opened : Opens k₁ (6*n) u₁ e.payload) (S : List Fp3) (nd : S.Nodup)
    (pos : 0 < S.length) (accept : Fp3 → Bool) (replyOf : Fp3 → Reply)
    (extract : ∀ z ∈ S, accept z = true → Relation k₁ k₂ n u₁ z (replyOf z)) :
    e.left.Perm e.right ∨
    Frac.ofDiv (S.filter accept).length S.length ≤ Frac.ofDiv (n - 1) S.length ∨
    ∃ z ∈ S, accept z = true ∧
      Collision k₁ (4*(6*n)) 131070
        (fun i => digitDecomp e.payload i - digitDecomp (replyOf z).events.payload i) := by
  by_cases col : ∃ z ∈ S, accept z = true ∧
      Collision k₁ (4*(6*n)) 131070
        (fun i => digitDecomp e.payload i - digitDecomp (replyOf z).events.payload i)
  · exact .inr (.inr col)
  have eq : ∀ z ∈ S, accept z = true → product e.left z = product e.right z := by
    intro z hz good
    have rel := extract z hz good
    rcases roots_bind hq opened rel.2.1 with h | bad
    · rw [payload_inj he rel.1 h]
      obtain ⟨_, l, r⟩ := rel.2.2.2
      have el := run_sound (chain_iff.mp l)
      have er := run_sound (chain_iff.mp r)
      rw [Semiring.one_mul] at el er
      exact el.symm.trans er
    · exact False.elim (col ⟨z, hz, good, bad⟩)
  rcases product_error _ _ (he.1.trans he.2.symm) S nd accept eq with same | bound
  · exact .inl same
  · rw [he.1] at bound
    right; left
    simp only [Frac.le_def, Frac.ofDiv, pos, ↓reduceDIte]
    exact Nat.mul_le_mul_right _ bound

/-! ## Base-`65536` Polynomial Carry-Cone Modular Reduction (`FastRowCone`)

Replaces `LimbCone`'s `16×16` partial-product bit-blasting (`73,728` AND gates per event)
and `RowCone`'s monolithic `p * quotient` pin (`2p > p`) with `Gadgets.lean`'s base-`65536`
polynomial carry-cone (`PolyCarry 65536 4` for `Fp` products + `PolyCarry 65536 5` for `p * q_pos`
+ 10-limb base-`65536` carry addition `w.raw i = next i + p * q_pos`).
Every linear pin in `FastRowCone` has maximum integer coefficient `2 * 65536 = 131,072 ≪ p`. -/

attribute [local instance] Ring.intCast

def pLimbs : Vec := fun j => if j < 4 then limb (p : Int) j else 0

theorem pLimbs_box : InBox 65536 5 pLimbs := by
  intro j hj
  have hj5 : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 := by omega
  rcases hj5 with rfl | rfl | rfl | rfl | rfl <;> decide +kernel

theorem evalBase_pLimbs : evalBase 65536 5 pLimbs = (p : Int) := by
  decide +kernel

def rawDigit (w : Row) (i k : Nat) : Int :=
  if k < 8 then
    let d := fun j m => (w.mul j m).digits k
    match i with
    | 0 => d 0 0 + 5 * (d 1 2 + d 2 1)
    | 1 => d 0 1 + d 1 0 + 5 * d 2 2
    | _ => d 0 2 + d 1 1 + d 2 0
  else 0

theorem evalBase_rawDigit (w : Row) (i : Nat) :
    evalBase 65536 10 (rawDigit w i) = w.raw i := by
  cases i with
  | zero =>
    simp only [evalBase, evalPoly, sumR, rawDigit, Row.raw, MulTrace.out]
    grind only
  | succ i' =>
    cases i' with
    | zero =>
      simp only [evalBase, evalPoly, sumR, rawDigit, Row.raw, MulTrace.out]
      grind only
    | succ i'' =>
      simp only [evalBase, evalPoly, sumR, rawDigit, Row.raw, MulTrace.out]
      grind only

def nextDigit (w : Row) (i k : Nat) : Int :=
  if k < 4 then limbs (coord w.next i) k else 0

theorem evalBase_nextDigit (w : Row) (i : Nat) :
    evalBase 65536 10 (nextDigit w i) = value (coord w.next i) := by
  rw [← limb_value (coord w.next i)]
  simp only [evalBase, evalPoly, sumR, nextDigit]
  grind only

def outgoingAdd (L : Nat) (κ : Vec) (k : Nat) : Int :=
  if k < L - 1 then κ k else 0

def limbAddDefect (B : Int) (L : Nat) (raw a b κ : Vec) (k : Nat) : Int :=
  raw k + incoming κ k - a k - b k - B * outgoingAdd L κ k

theorem limbAdd_sound {raw a b κ : Vec}
    (h : ∀ k, k < 10 → limbAddDefect 65536 10 raw a b κ k = 0) :
    evalBase 65536 10 raw = evalBase 65536 10 a + evalBase 65536 10 b := by
  have h0 := h 0 (by decide)
  have h1 := h 1 (by decide)
  have h2 := h 2 (by decide)
  have h3 := h 3 (by decide)
  have h4 := h 4 (by decide)
  have h5 := h 5 (by decide)
  have h6 := h 6 (by decide)
  have h7 := h 7 (by decide)
  have h8 := h 8 (by decide)
  have h9 := h 9 (by decide)
  simp only [limbAddDefect, incoming, outgoingAdd, evalBase, evalPoly, sumR] at *
  grind only

def FastMulCone (x y : Fp) (m : MulTrace) : Prop :=
  InBox 65536 8 m.digits ∧ InBox (4 * 65536) 7 m.carry ∧
  ∀ k, k < 8 → pin (defect 65536 4 (limbs x) (limbs y) m.digits m.carry k) = true

structure ModReduceWitness where
  qLimbs : Nat → Vec
  pqDigits : Nat → Vec
  pqCarry : Nat → Vec
  addCarry : Nat → Vec

def FastModReduceCone (w : Row) (mw : ModReduceWitness) (i : Nat) : Prop :=
  InBox 65536 5 (mw.qLimbs i) ∧
  InBox 65536 10 (mw.pqDigits i) ∧
  InBox (5 * 65536) 9 (mw.pqCarry i) ∧
  InBox 16 9 (fun k => mw.addCarry i k + 2) ∧
  (∀ k, k < 10 → pin (defect 65536 5 pLimbs (mw.qLimbs i) (mw.pqDigits i) (mw.pqCarry i) k) = true) ∧
  (∀ k, k < 10 → pin (limbAddDefect 65536 10 (rawDigit w i) (nextDigit w i) (mw.pqDigits i) (mw.addCarry i) k) = true)

def FastRowCone (w : Row) (mw : ModReduceWitness) (x y : Fp3) : Prop :=
  (∀ i, i < 3 → ∀ j, j < 3 → FastMulCone (coord x i) (coord y j) (w.mul i j)) ∧
  (∀ i, i < 3 → FastModReduceCone w mw i)

/-- Every linear pin in `FastRowCone` has maximum integer weight `2 * 65536 = 131,072 < p`
    (with >43 bits of headroom below `p = 2^{61} - 1`), completely eliminating `RowCone`'s `2p` wrap! -/
theorem fastRowCone_max_weight_lt_p : 2 * 65536 < p := by decide +kernel

theorem fastRowCone_sound {w : Row} {mw : ModReduceWitness} {x y : Fp3}
    (h : FastRowCone w mw x y) : w.next = x * y := by
  have hm : w.products x y = true := by
    apply allBelow_iff.mpr; intro i hi
    apply allBelow_iff.mpr; intro j hj
    apply allBelow_iff.mpr; intro k hk
    exact (h.1 i hi j hj).2.2 k hk
  have hcoord : ∀ i, i < 3 → coord w.next i = coord (x * y) i := by
    intro i hi
    obtain ⟨_, _, _, _, hpq, hadd⟩ := h.2 i hi
    have hpqCarry : PolyCarry 65536 5 pLimbs (mw.qLimbs i) (mw.pqDigits i) (mw.pqCarry i) :=
      fun k hk => pin_iff.mp (hpq k hk)
    have hpqEq : evalBase 65536 10 (mw.pqDigits i) = (p : Int) * evalBase 65536 5 (mw.qLimbs i) := by
      have e := (polyCarryMul_sound_over_Z hpqCarry).symm
      rwa [evalBase_pLimbs] at e
    have haddEq : evalBase 65536 10 (rawDigit w i) =
        evalBase 65536 10 (nextDigit w i) + evalBase 65536 10 (mw.pqDigits i) :=
      limbAdd_sound (fun k hk => pin_iff.mp (hadd k hk))
    rw [evalBase_rawDigit, evalBase_nextDigit, hpqEq] at haddEq
    have e := congrArg (Int.cast (R := Fp)) haddEq
    rw [Ring.intCast_add, Ring.intCast_mul, cast_value,
        show Int.cast (R := Fp) (p : Int) = 0 by decide +kernel,
        Semiring.zero_mul, Semiring.add_zero, raw_correct hm i hi] at e
    exact e.symm
  exact Fp3.ext (hcoord 0 (by decide)) (hcoord 1 (by decide)) (hcoord 2 (by decide))

def qLimbs5 (z : Int) (j : Nat) : Int := (z / (65536 ^ j)) % 65536

theorem qLimbs5_box_and_eval (z : Int) (hz0 : 0 ≤ z) (hzTop : z < 65536 ^ 5) :
    InBox 65536 5 (qLimbs5 z) ∧ evalBase 65536 5 (qLimbs5 z) = z := by
  refine ⟨fun j _ => ⟨Int.emod_nonneg _ (by decide), Int.emod_lt_of_pos _ (by decide)⟩, ?_⟩
  simp only [evalBase, evalPoly, sumR, qLimbs5]
  omega

def makeModReduceWitness (x y : Fp3) : ModReduceWitness :=
  let w := makeRow x y
  let qPos : Nat → Int := fun i => w.raw i / (p : Int)
  let qL : Nat → Vec := fun i => qLimbs5 (qPos i)
  let conv : Nat → Vec := fun i => convolution 5 pLimbs (qL i)
  let pqD : Nat → Vec := fun i => digits 65536 (conv i)
  let pqC : Nat → Vec := fun i => carries 65536 (conv i)
  let addC : Nat → Vec := fun i k =>
    (sumR (k + 1) (fun j => (rawDigit w i j - nextDigit w i j - pqD i j) * (65536 ^ j))) /
      (65536 ^ (k + 1))
  ⟨qL, pqD, pqC, addC⟩

theorem fastRowCone_complete (x y : Fp3) :
    FastRowCone (makeRow x y) (makeModReduceWitness x y) x y := by
  let w := makeRow x y
  have hmul : ∀ i, i < 3 → ∀ j, j < 3 → FastMulCone (coord x i) (coord y j) (w.mul i j) := by
    intro i _ j _
    have hc := polyCarryMul_complete (by decide : (2 : Int) ≤ 65536) (by decide : 0 < 4)
      (limb_box (coord x i)) (limb_box (coord y j))
    exact ⟨hc.1, hc.2.1, fun k hk => pin_iff.mpr (hc.2.2.2.1 k hk)⟩
  refine ⟨hmul, fun i hi => ?_⟩
  have hprod_ok : w.products x y = true :=
    allBelow_iff.mpr (fun _ _ => allBelow_iff.mpr fun _ _ => honestMul_ok _ _)
  -- Bound each `w.mul j m` output in `[0, p * p)`:
  have hout_bnd : ∀ j m, j < 3 → m < 3 →
      0 ≤ (w.mul j m).out ∧ (w.mul j m).out < (p : Int) * (p : Int) := by
    intro j m hj hm_lt
    have hs := mul_sound (allBelow_iff.mp (allBelow_iff.mp hprod_ok j hj) m hm_lt)
    rw [hs]
    have hx := (coord x j).isLt
    have hy := (coord y m).isLt
    unfold value
    refine ⟨Int.mul_nonneg (by omega) (by omega), ?_⟩
    exact Int.mul_lt_mul' (by omega) (by omega) (by omega) (by decide)
  have hraw_bnd : 0 ≤ w.raw i ∧ w.raw i < 11 * ((p : Int) * (p : Int)) := by
    have h00 := hout_bnd 0 0 (by decide) (by decide)
    have h12 := hout_bnd 1 2 (by decide) (by decide)
    have h21 := hout_bnd 2 1 (by decide) (by decide)
    have h01 := hout_bnd 0 1 (by decide) (by decide)
    have h10 := hout_bnd 1 0 (by decide) (by decide)
    have h22 := hout_bnd 2 2 (by decide) (by decide)
    have h02 := hout_bnd 0 2 (by decide) (by decide)
    have h11 := hout_bnd 1 1 (by decide) (by decide)
    have h20 := hout_bnd 2 0 (by decide) (by decide)
    have hi3 : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    rcases hi3 with rfl | rfl | rfl <;> simp only [Row.raw] <;> omega
  let qPos := w.raw i / (p : Int)
  have hq_bnd : 0 ≤ qPos ∧ qPos < 65536 ^ 5 := by
    dsimp only [qPos]
    have hp_pos : (0 : Int) < (p : Int) := by decide
    have hq0 : 0 ≤ w.raw i / (p : Int) := Int.ediv_nonneg hraw_bnd.1 (Int.le_of_lt hp_pos)
    have h11p : 11 * (p : Int) ≤ 65536 ^ 5 := by decide +kernel
    have hq1 : w.raw i / (p : Int) < 11 * (p : Int) := by
      apply Int.ediv_lt_of_lt_mul hp_pos
      have : 11 * (p : Int) * (p : Int) = 11 * ((p : Int) * (p : Int)) := by ac_rfl
      omega
    omega
  obtain ⟨hqBox, hqEval⟩ := qLimbs5_box_and_eval qPos hq_bnd.1 hq_bnd.2
  have hpqComp := polyCarryMul_complete (by decide : (2 : Int) ≤ 65536) (by decide : 0 < 5)
    pLimbs_box hqBox
  -- Exact Euclidean division equation `w.raw i = value (coord w.next i) + p * qPos`:
  have hraw_eq : w.raw i = value (coord w.next i) + (p : Int) * qPos := by
    have hcast : Int.cast (R := Fp) (value (coord w.next i) - w.raw i) = 0 := by
      rw [Ring.intCast_sub, cast_value]
      change coord (x * y) i - Int.cast (R := Fp) (w.raw i) = 0
      rw [raw_correct hprod_ok i hi]; grind only
    have hmod0 : (value (coord w.next i) - w.raw i) % (p : Int) = 0 := fp_cast_zero _ hcast
    have hv_lt : 0 ≤ value (coord w.next i) ∧ value (coord w.next i) < (p : Int) :=
      ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr (coord w.next i).isLt⟩
    have hveq : value (coord w.next i) = w.raw i % (p : Int) := by
      have h1 := Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr hmod0
      rwa [Int.emod_eq_of_lt hv_lt.1 hv_lt.2] at h1
    have hdiv := Int.emod_add_mul_ediv (w.raw i) (p : Int)
    dsimp only [qPos]
    omega
  let f : Vec := fun j =>
    rawDigit w i j - nextDigit w i j - (makeModReduceWitness x y).pqDigits i j
  have hf_eval0 : evalBase 65536 10 f = 0 := by
    have hpqVal : evalBase 65536 10 ((makeModReduceWitness x y).pqDigits i) = (p : Int) * qPos := by
      have e := hpqComp.2.2.2.2.symm
      rw [evalBase_pLimbs, hqEval] at e
      exact e
    have hlin : evalBase 65536 10 f =
        evalBase 65536 10 (rawDigit w i) - evalBase 65536 10 (nextDigit w i) -
        evalBase 65536 10 ((makeModReduceWitness x y).pqDigits i) := by
      simp only [evalBase, evalPoly, sumR, f]
      grind only
    rw [hlin, evalBase_rawDigit, evalBase_nextDigit, hpqVal]
    omega
  have hf_range : ∀ j, j < 10 → -2 * 65535 ≤ f j ∧ f j ≤ 11 * 65535 := by
    intro j hj
    dsimp only [f]
    have hpq_j : 0 ≤ (makeModReduceWitness x y).pqDigits i j ∧
        (makeModReduceWitness x y).pqDigits i j < 65536 := hpqComp.1 j hj
    have hnext_j : 0 ≤ nextDigit w i j ∧ nextDigit w i j < 65536 := by
      unfold nextDigit
      split
      · next hlt => exact limb_box (coord w.next i) j hlt
      · decide
    have hraw_j : 0 ≤ rawDigit w i j ∧ rawDigit w i j ≤ 11 * 65535 := by
      unfold rawDigit
      split
      · next hlt =>
        have hd00 := (hmul 0 (by decide) 0 (by decide)).1 j hlt
        have hd12 := (hmul 1 (by decide) 2 (by decide)).1 j hlt
        have hd21 := (hmul 2 (by decide) 1 (by decide)).1 j hlt
        have hd01 := (hmul 0 (by decide) 1 (by decide)).1 j hlt
        have hd10 := (hmul 1 (by decide) 0 (by decide)).1 j hlt
        have hd22 := (hmul 2 (by decide) 2 (by decide)).1 j hlt
        have hd02 := (hmul 0 (by decide) 2 (by decide)).1 j hlt
        have hd11 := (hmul 1 (by decide) 1 (by decide)).1 j hlt
        have hd20 := (hmul 2 (by decide) 0 (by decide)).1 j hlt
        have hi3 : i = 0 ∨ i = 1 ∨ i = 2 := by omega
        rcases hi3 with rfl | rfl | rfl <;> simp only <;> omega
      · decide
    omega
  have haddBox : InBox 16 9 (fun k => (makeModReduceWitness x y).addCarry i k + 2) := by
    intro k hk
    change 0 ≤ (sumR (k + 1) (fun j => f j * (65536 ^ j))) / (65536 ^ (k + 1)) + 2 ∧
           (sumR (k + 1) (fun j => f j * (65536 ^ j))) / (65536 ^ (k + 1)) + 2 < 16
    have f0 := hf_range 0 (by decide); have f1 := hf_range 1 (by decide)
    have f2 := hf_range 2 (by decide); have f3 := hf_range 3 (by decide)
    have f4 := hf_range 4 (by decide); have f5 := hf_range 5 (by decide)
    have f6 := hf_range 6 (by decide); have f7 := hf_range 7 (by decide)
    have f8 := hf_range 8 (by decide)
    have hk9 : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 := by omega
    rcases hk9 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp only [sumR] <;> omega
  have haddPins : ∀ k, k < 10 →
      pin (limbAddDefect 65536 10 (rawDigit w i) (nextDigit w i)
        ((makeModReduceWitness x y).pqDigits i) ((makeModReduceWitness x y).addCarry i) k) = true := by
    intro k hk
    rw [pin_iff]
    have hdef : limbAddDefect 65536 10 (rawDigit w i) (nextDigit w i)
        ((makeModReduceWitness x y).pqDigits i) ((makeModReduceWitness x y).addCarry i) k =
        f k + incoming (fun m => (sumR (m + 1) (fun j => f j * (65536 ^ j))) / (65536 ^ (m + 1))) k -
          65536 * outgoingAdd 10 (fun m => (sumR (m + 1) (fun j => f j * (65536 ^ j))) / (65536 ^ (m + 1))) k := by
      unfold limbAddDefect
      dsimp only [f, w, makeModReduceWitness]
      omega
    rw [hdef]
    simp only [evalBase, evalPoly, sumR] at hf_eval0
    have hk10 : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨ k = 7 ∨ k = 8 ∨ k = 9 := by omega
    rcases hk10 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp only [incoming, outgoingAdd, sumR] <;> omega
  exact ⟨hqBox, hpqComp.1, hpqComp.2.1, haddBox,
    fun k hk => pin_iff.mpr (hpqComp.2.2.2.1 k hk), haddPins⟩

/-! ## `Fp3` Evaluation-Row Linear Functional Tie (`Y_E = E · W mod p`) & LogUp Conservation -/

/-- `Fp3` linear evaluation functional `⟨E, w⟩ = ∑_{i < M} E_i · embed(w_i) ∈ Fp3`. -/
def evalRowFp3 (M : Nat) (E : Nat → Fp3) (w : Vec) : Fp3 :=
  total M (fun i => E i * Leaf.embed (w i))

/-- Verifier check that folded columns `Z_{:,j}` match the folded `Fp3` evaluation-row claims
    `∑_{a < K} embed(α_{a,j}) · Y_E(a)` across all `j < τ`. -/
def checkEvalRowFold (M K τ : Nat) (E : Nat → Fp3) (Y_E : Nat → Fp3) (α Z : Mat) : Bool :=
  allBelow τ (fun j =>
    decide (evalRowFp3 M E (Z j) = total K (fun a => Leaf.embed (α a j) * Y_E a)))

theorem evalRowFp3_fold_identity (M K : Nat) (E : Nat → Fp3) (W : Mat) (α_col : Vec) :
    evalRowFp3 M E (fun i => sumR K (fun a => W a i * α_col a)) =
      total K (fun a => Leaf.embed (α_col a) * evalRowFp3 M E (W a)) := by
  unfold evalRowFp3
  have hembed_sum : ∀ (n : Nat) (g : Vec),
      Leaf.embed (sumR n g) = total n (fun a => Leaf.embed (g a)) := by
    intro n g; induction n with
    | zero => rfl
    | succ n ihn =>
      simp only [sumR, total, ← ihn]
      unfold Leaf.embed
      apply Fp3.ext <;> simp [Fp3.add_def, Ring.intCast_add]
  have hembed_mul : ∀ (x y : Int), Leaf.embed (x * y) = Leaf.embed x * Leaf.embed y := by
    intro x y; unfold Leaf.embed
    apply Fp3.ext <;> simp [Fp3.mul_def, Ring.intCast_mul]
  have hdist_l : ∀ (n : Nat) (c : Fp3) (g : Nat → Fp3),
      c * total n g = total n (fun a => c * g a) := by
    intro n c g; induction n with
    | zero => simp [total, Semiring.mul_zero]
    | succ n ihn => simp only [total, ← ihn]; grind only
  have hcomm : ∀ (n m : Nat) (H : Nat → Nat → Fp3),
      total n (fun i => total m (fun a => H i a)) =
      total m (fun a => total n (fun i => H i a)) := by
    intro n m H; induction n with
    | zero =>
      have hz : ∀ r, total r (fun _ => (0 : Fp3)) = 0 := by
        intro r; induction r with | zero => rfl | succ r ihr => simp [total, ihr, Semiring.add_zero]
      simp [total, hz]
    | succ n ihn =>
      simp only [total, ihn]
      have hadd : ∀ (r : Nat) (A B : Nat → Fp3),
          total r A + total r B = total r (fun a => A a + B a) := by
        intro r A B; induction r with
        | zero => simp [total, Semiring.add_zero]
        | succ r ihr => simp only [total, ← ihr]; grind only
      rw [hadd]
  have h1 : ∀ n, total n (fun i => E i * Leaf.embed (sumR K (fun a => W a i * α_col a))) =
      total n (fun i => total K (fun a => Leaf.embed (α_col a) * (E i * Leaf.embed (W a i)))) := by
    intro n; induction n with
    | zero => rfl
    | succ n ihn =>
      simp only [total, ihn]; congr 1
      rw [hembed_sum, hdist_l]
      have h2 : ∀ t, total t (fun a => E n * Leaf.embed (W a n * α_col a)) =
          total t (fun a => Leaf.embed (α_col a) * (E n * Leaf.embed (W a n))) := by
        intro t; induction t with
        | zero => rfl
        | succ t iht => rw [total, total, iht, hembed_mul]; grind only
      exact h2 K
  rw [h1 M, hcomm M K]
  have h3 : ∀ t, total t (fun a => total M (fun i => Leaf.embed (α_col a) * (E i * Leaf.embed (W a i)))) =
      total t (fun a => Leaf.embed (α_col a) * total M (fun i => E i * Leaf.embed (W a i))) := by
    intro t; induction t with
    | zero => rfl
    | succ t iht => rw [total, total, iht, ← hdist_l]
  exact h3 K

theorem evalRowFold_complete (M K τ : Nat) (E : Nat → Fp3) (Y_E : Nat → Fp3) (W α Z : Mat)
    (hZ : ∀ j, j < τ → ∀ i, i < M → Z j i = sumR K (fun a => W a i * α a j))
    (hY : ∀ a, a < K → Y_E a = evalRowFp3 M E (W a)) :
    checkEvalRowFold M K τ E Y_E α Z = true := by
  unfold checkEvalRowFold
  apply allBelow_iff.mpr; intro j hj
  apply _root_.decide_eq_true
  have hZeq : evalRowFp3 M E (Z j) = evalRowFp3 M E (fun i => sumR K (fun a => W a i * α a j)) := by
    unfold evalRowFp3
    have haux : ∀ n, n ≤ M →
        total n (fun i => E i * Leaf.embed (Z j i)) =
        total n (fun i => E i * Leaf.embed (sumR K (fun a => W a i * α a j))) := by
      intro n hn; induction n with
      | zero => rfl
      | succ n ihn => simp only [total, ihn (by omega), hZ j hj n (by omega)]
    exact haux M (Nat.le_refl _)
  rw [hZeq, evalRowFp3_fold_identity]
  have hYeq : ∀ t, t ≤ K →
      total t (fun a => Leaf.embed (α a j) * evalRowFp3 M E (W a)) =
      total t (fun a => Leaf.embed (α a j) * Y_E a) := by
    intro t ht; induction t with
    | zero => rfl
    | succ t iht => simp only [total, iht (by omega), hY t (by omega)]
  exact hYeq K (Nat.le_refl _)

/-- Single-column Schwartz–Zippel soundness for `Fp3` Evaluation-Row ties over any `Fp3` challenge
    alphabet `S_alpha : List Fp3` (`S_alpha.Nodup`, e.g. `INT8` embedded in `Fp3`):
    if some `a₀ < K` has `Y_E a₀ ≠ evalRowFp3 M E (W a₀)`, at most `|S_alpha|^{K - 1}` column
    challenge vectors `α_col ∈ S_alpha^K` satisfy the folded evaluation-row check! -/
theorem evalRowFold_col_sound (M K : Nat) (E : Nat → Fp3) (Y_E : Nat → Fp3) (W : Mat)
    (hBad : ∃ a, a < K ∧ Y_E a ≠ evalRowFp3 M E (W a))
    (S_alpha : List Fp3) (hnd : S_alpha.Nodup) :
    ((tuples S_alpha K).filter (fun α_col =>
      decide (total K (fun a => α_col.getD a 0 * (Y_E a - evalRowFp3 M E (W a))) = 0))).length ≤
      S_alpha.length ^ (K - 1) := by
  obtain ⟨a₀, ha₀, hne⟩ := hBad
  have hnz : ∃ a, a < K ∧ (Y_E a - evalRowFp3 M E (W a)) ≠ 0 :=
    ⟨a₀, ha₀, by grind only⟩
  have hlin := Spliff.domain_linear_zero_count_le S_alpha hnd K
    (fun a => Y_E a - evalRowFp3 M E (W a)) hnz
  have hcongr : (tuples S_alpha K).filter (fun α_col =>
      decide (total K (fun a => α_col.getD a 0 * (Y_E a - evalRowFp3 M E (W a))) = 0)) =
      (tuples S_alpha K).filter (fun α_col =>
      decide (total K (fun a => (Y_E a - evalRowFp3 M E (W a)) * α_col.getD a 0) = 0)) := by
    apply List.filter_congr; intro α_col _
    have heq : ∀ t, total t (fun a => α_col.getD a 0 * (Y_E a - evalRowFp3 M E (W a))) =
        total t (fun a => (Y_E a - evalRowFp3 M E (W a)) * α_col.getD a 0) := by
      intro t; induction t with | zero => rfl | succ t iht => simp only [total, iht]; grind only
    rw [heq K]
  rw [hcongr]
  exact hlin

/-- `Fp3` LogUp fractional term `m / (z - t)` and fractional sum `∑ m_i / (z - t_i)`. -/
def logUpTerm (z t m : Fp3) : Fp3 := m / (z - t)

def logUpSum (z : Fp3) : List (Fp3 × Fp3) → Fp3
  | [] => 0
  | pm :: xs => logUpTerm z pm.1 pm.2 + logUpSum z xs

/-- Denominator-cleared numerator polynomial `N(z) = (∑_i m_i / (z - t_i)) · ∏_i (z - t_i)`. -/
def logUpClearedNumer : List (Fp3 × Fp3) → Fp3 → Fp3
  | [], _ => 0
  | pm :: xs, z => pm.2 * product (xs.map Prod.fst) z + (z - pm.1) * logUpClearedNumer xs z

theorem logUpClearedNumer_eq (pairs : List (Fp3 × Fp3)) (z : Fp3)
    (hNoPole : ∀ pr ∈ pairs, z ≠ pr.1) :
    logUpSum z pairs * product (pairs.map Prod.fst) z = logUpClearedNumer pairs z := by
  induction pairs with
  | nil => simp [logUpSum, product, logUpClearedNumer, Semiring.zero_mul]
  | cons pm xs ih =>
    have hne : z - pm.1 ≠ 0 := by
      have := hNoPole pm (.head _)
      grind only
    have hdiv : (pm.2 / (z - pm.1)) * (z - pm.1) = pm.2 := Fp3.div_spec pm.2 (z - pm.1) hne
    have ih' := ih (fun pr hpr => hNoPole pr (.tail _ hpr))
    simp only [logUpSum, logUpTerm, List.map_cons, product, logUpClearedNumer]
    calc (pm.2 / (z - pm.1) + logUpSum z xs) * ((z - pm.1) * product (List.map Prod.fst xs) z)
        = ((pm.2 / (z - pm.1)) * (z - pm.1)) * product (List.map Prod.fst xs) z +
          (z - pm.1) * (logUpSum z xs * product (List.map Prod.fst xs) z) := by grind only
      _ = pm.2 * product (List.map Prod.fst xs) z + (z - pm.1) * logUpClearedNumer xs z := by
          rw [hdiv, ih']

theorem logUpClearedNumer_degree : ∀ (pairs : List (Fp3 × Fp3)),
    1 ≤ pairs.length →
    Degree (pairs.length - 1) (logUpClearedNumer pairs)
  | [], h1 => by simp at h1
  | [pm], _ => by
    intro x y
    simp only [logUpClearedNumer, List.map, product]
    grind only
  | pm :: p1 :: xs, _ => by
    have ih := logUpClearedNumer_degree (p1 :: xs) (by simp)
    simp only [List.length_cons, Nat.add_sub_cancel] at ih ⊢
    have hlin := degree_linear ih pm.1
    have hp := degree_scale (product_degree ((p1 :: xs).map Prod.fst)) (-pm.2)
    simp only [List.length_map, List.length_cons] at hp
    have hcomb := degree_sub hlin hp
    have heq : (fun z => (z - pm.1) * logUpClearedNumer (p1 :: xs) z -
          (-pm.2) * product (List.map Prod.fst (p1 :: xs)) z) =
        logUpClearedNumer (pm :: p1 :: xs) := by
      funext z; simp only [logUpClearedNumer, List.map_cons]; grind only
    rwa [heq] at hcomb

theorem product_zero_of_mem (ts : List Fp3) (z : Fp3) (h : z ∈ ts) : product ts z = 0 := by
  induction ts with
  | nil => simp at h
  | cons a xs ih =>
    rcases List.mem_cons.mp h with rfl | htail
    · simp only [product]; grind only
    · simp only [product, ih htail]; grind only

/-- Pole-evaluation non-vanishing lemma: evaluating `logUpClearedNumer pairs` at `t₀` where
    `(t₀, m₀) ∈ pairs` (`m₀ ≠ 0`, distinct keys) isolates `m₀ · ∏_{t ≠ t₀} (t₀ - t) ≠ 0`! -/
theorem logUpClearedNumer_nonzero_at_pole : ∀ (pairs : List (Fp3 × Fp3)) (t₀ m₀ : Fp3),
    (pairs.map Prod.fst).Nodup → (t₀, m₀) ∈ pairs → m₀ ≠ 0 →
    logUpClearedNumer pairs t₀ ≠ 0
  | [], _, _, _, hmem, _ => by simp at hmem
  | pm :: xs, t₀, m₀, hnd, hmem, hm₀ => by
    obtain ⟨hnotmem, hnd_xs⟩ := List.nodup_cons.mp hnd
    rcases List.mem_cons.mp hmem with hhead | htail
    · subst hhead
      simp only [logUpClearedNumer]
      have hprod_nz : product (xs.map Prod.fst) t₀ ≠ 0 :=
        fun hp0 => hnotmem (root_mem hp0)
      intro h0
      have hmul0 : m₀ * product (xs.map Prod.fst) t₀ = 0 := by grind only
      exact hprod_nz (Domain.cancel hm₀ hmul0)
    · have ht₀_mem : t₀ ∈ xs.map Prod.fst := by
        have := List.mem_map_of_mem (f := Prod.fst) htail
        exact this
      have hne : t₀ - pm.1 ≠ 0 := by
        intro heq
        have : t₀ = pm.1 := by grind only
        rw [this] at ht₀_mem
        exact hnotmem ht₀_mem
      have hp0 : product (xs.map Prod.fst) t₀ = 0 := product_zero_of_mem _ _ ht₀_mem
      have ih := logUpClearedNumer_nonzero_at_pole xs t₀ m₀ hnd_xs htail hm₀
      simp only [logUpClearedNumer, hp0]
      intro h0
      have hmul0 : (t₀ - pm.1) * logUpClearedNumer xs t₀ = 0 := by grind only
      exact ih (Domain.cancel hne hmul0)

/-- **Exact `Fp3` LogUp Fractional-Sum Conservation Soundness**:
    For any coalesced list of distinct-key pairs `pairs : List (Fp3 × Fp3)` (`(pairs.map Prod.fst).Nodup`)
    containing at least one unbalanced entry `(t₀, m₀) ∈ pairs` with nonzero net multiplicity `m₀ ≠ 0`,
    `logUpSum z pairs = 0` holds on **at most `pairs.length - 1`** pole-free challenges `z ∈ S`! -/
theorem logUp_zero_count_le (pairs : List (Fp3 × Fp3))
    (hDistinct : (pairs.map Prod.fst).Nodup)
    (hUnbalanced : ∃ t₀ m₀, (t₀, m₀) ∈ pairs ∧ m₀ ≠ 0)
    (S : List Fp3) (hndS : S.Nodup) :
    ((S.filter (fun z =>
      decide ((∀ pr ∈ pairs, z ≠ pr.1) ∧ logUpSum z pairs = 0)))).length ≤
      pairs.length - 1 := by
  obtain ⟨t₀, m₀, hmem, hm₀⟩ := hUnbalanced
  have hlen1 : 1 ≤ pairs.length := by
    cases pairs with
    | nil => simp at hmem
    | cons _ _ => simp
  have hdeg := logUpClearedNumer_degree pairs hlen1
  have hnz_pole := logUpClearedNumer_nonzero_at_pole pairs t₀ m₀ hDistinct hmem hm₀
  refine roots_le hdeg _ (hndS.filter _) ?_ ⟨t₀, hnz_pole⟩
  intro z hz
  obtain ⟨_, hdec⟩ := List.mem_filter.mp hz
  obtain ⟨hNoPole, hSum0⟩ := _root_.of_decide_eq_true hdec
  rw [← logUpClearedNumer_eq pairs z hNoPole, hSum0, Semiring.zero_mul]

end Spliff.Bus
