-- SPDX-License-Identifier: AGPL-3.0-only
import Multiply
import Trjitt.DiscreteExtRegions

set_option autoImplicit false
set_option maxHeartbeats 1600000
set_option maxRecDepth 8192
namespace PM60
open Sinter.Splice Trjitt.Sbpf

abbrev I := Fin 8
abbrev Poly := I → Nat
abbrev Pairs := List (I × I)
def pairs (k : Nat) : Pairs :=
  ((List.finRange 8).flatMap fun i => (List.finRange 8).map (i, ·)).filter
    fun (i,j) => i.val + j.val == k

def sum (x y : Poly) : Pairs → Nat
  | [] => 0
  | (i,j)::t => x i * y j + sum x y t

/-- Coefficients in F_p[X] / (X^8 - ZETA16). -/
def product8 (x y : Poly) (k : I) :=
  (ZETA16 * sum x y (pairs (k.val+8)) + sum x y (pairs k.val)) % P60

def slotAt (b : ByteArray) (off : Nat) : Poly := fun i => value b (off + 8*i.val)

def Canon (x : Poly) := ∀ i, x i < P60

def Slots (o : Off) (f : File) (x y : Poly) : Prop :=
  (∀ i, o i + 64 ≤ f.mem.size) ∧ slotAt f.mem (o 1) = x ∧ slotAt f.mem (o 2) = y ∧
  Canon x ∧ Canon y

def Runs (o : Off) (f : File) (c : Code) (q : File → Prop) :=
  Safe o f c ∧ q (exec o f c)

theorem pack (o : Off) (f : File) (c : Code) (q : File → Prop)
    (a : Safe o f c) (b : q (exec o f c)) : Runs o f c q := ⟨a,b⟩

attribute [local irreducible] product

theorem pair_runs (o : Off) (f : File) (i j : Nat) (h : ValidPair o f i j) :
    Runs o f (product (.pair i j)) (pairPost o f i j) := by
  refine pack o f (product (.pair i j)) (pairPost o f i j) ?_ (pair_run o f i j)
  exact product_safe o f (.pair i j) h

variable {o : Off} {f : File} {x y : Poly}
theorem seq {a b : Code} {q r : File → Prop}
    (u : Runs o f a q) (v : ∀ t, q t → Runs o t b r) : Runs o f (a ++ b) r := by
  have ht := v _ u.2
  exact ⟨safe_cat u.1 ht.1, by rw [exec_cat]; exact ht.2⟩

def mac (i j : I) := product (.pair (8*i.val) (8*j.val)) ++
  (.reg .add 0 1 :: reduce 0)

theorem mac_run (h : Slots o f x y) (a : (f.r 0).toNat < P60) (i j : I) :
    Runs o f (mac i j) (fun t => t.mem = f.mem ∧
      (t.r 0).toNat = ((f.r 0).toNat + x i * y j) % P60) := by
  obtain ⟨b,hx,hy,cx,cy⟩ := h
  have b1 := b 1
  have b2 := b 2
  have valid : ValidPair o f (8*i.val) (8*j.val) := ⟨by omega,by omega,by omega,by omega⟩
  have pr := pair_runs o f (8*i.val) (8*j.val) valid
  unfold mac
  refine seq pr ?_
  rintro t ⟨m,r0,r1⟩
  have good : Safe o t (.reg .add 0 1 :: reduce 0) :=
    And.intro (show ready o t (.reg .add 0 1) from rfl) (reduce_safe o (tick o t (.reg .add 0 1)) 0)
  refine And.intro good ?_
  simp only [exec, reduce, List.foldl_cons, List.foldl_nil, tick, File.put,
    Fin.isValue, Fin.reduceEq, ↓reduceIte, evalAlu64, Option.getD_some]
  refine ⟨m,?_⟩
  change ((t.r 0 + t.r 1) % modulus).toNat = _
  have u : (t.r 1).toNat = x i * y j % P60 := by
    rw [r1, ← hx, ← hy]
    rw [← hx] at cx
    rw [← hy] at cy
    exact mul64_eq (load o f.mem 1 (8*i.val)) (load o f.mem 2 (8*j.val)) (cx i) (cy j)
  rw [UInt64.toNat_mod, UInt64.toNat_add, r0, u, show modulus.toNat = P60 by rfl,
    Nat.mod_eq_of_lt (a := (f.r 0).toNat + x i * y j % P60) (b := 2^64) (by unfold P60 at *; omega), Nat.add_mod_mod]

def dot : Pairs → Code
  | [] => []
  | (i,j)::t => mac i j ++ dot t

theorem dot_run (ps : Pairs) (h : Slots o f x y) (a : (f.r 0).toNat < P60) :
    Runs o f (dot ps) (fun t => t.mem = f.mem ∧
      (t.r 0).toNat = ((f.r 0).toNat + sum x y ps) % P60) := by
  induction ps generalizing f with
  | nil => exact ⟨True.intro,rfl,(Nat.mod_eq_of_lt a).symm⟩
  | cons ij ps ih =>
    obtain ⟨i,j⟩ := ij
    rw [dot]
    refine seq (mac_run h a i j) ?_
    rintro t ⟨m,e⟩
    have ht : Slots o t x y := by unfold Slots; rw [m]; exact h
    have bound : (t.r 0).toNat < P60 := by rw [e]; exact Nat.mod_lt _ (by decide)
    obtain ⟨safe,mem,res⟩ := ih ht bound
    refine ⟨safe,mem.trans m,?_⟩
    rw [res,e,Nat.mod_add_mod,Nat.add_assoc,sum]

def row (k : I) :=
  [.imm .mov 0 0] ++ (dot (pairs (k.val+8)) ++
    (product .twist ++ ([.reg .mov 0 1] ++ dot (pairs k.val))))

theorem row_run (k : I) (h : Slots o f x y) :
    Runs o f (row k) (fun t => t.mem = f.mem ∧ (t.r 0).toNat = product8 x y k) := by
  let g := f.put 0 0
  have hg : Runs o f [.imm .mov 0 0] (· = g) := ⟨⟨rfl,trivial⟩,rfl⟩
  unfold row
  refine seq hg ?_
  intro u0 e0
  subst u0
  refine seq (dot_run (f := g) (pairs (k.val+8)) (o := o) (x := x) (y := y)
    ⟨h.1,h.2⟩ (by change 0 < P60; decide)) ?_
  rintro t ⟨m,e⟩
  change (t.r 0).toNat = (0 + _) % P60 at e
  rw [Nat.zero_add] at e
  have a : (t.r 0).toNat < P60 := by rw [e]; exact Nat.mod_lt _ (by decide)
  have z : Runs o t (product .twist) (fun u => u.mem = t.mem ∧
      u.r 1 = mul64 (t.r 0) (UInt64.ofNat ZETA16)) :=
    ⟨product_safe _ _ .twist trivial,twist_run ..⟩
  refine seq z ?_
  rintro u ⟨m',e'⟩
  have w : Runs o u [.reg .mov 0 1] (fun v => v.mem = u.mem ∧ v.r 0 = u.r 1) :=
    ⟨⟨rfl,trivial⟩,rfl,rfl⟩
  refine seq w ?_
  rintro v ⟨m'',e''⟩
  have mv : v.mem = f.mem := m''.trans (m'.trans m)
  have hv : Slots o v x y := by unfold Slots; rw [mv]; exact h
  have ev : (v.r 0).toNat = ZETA16 * sum x y (pairs (k.val+8)) % P60 := by
    rw [e'',e',mul64_eq _ _ a (by decide),e, show (UInt64.ofNat ZETA16).toNat = ZETA16 by rfl,
        Nat.mod_mul_mod, Nat.mul_comm]
  have bound : (v.r 0).toNat < P60 := by rw [ev]; exact Nat.mod_lt _ (by decide)
  obtain ⟨safe,mem,res⟩ := dot_run (pairs k.val) hv bound
  refine ⟨safe,mem.trans mv,?_⟩
  rw [res,ev,Nat.mod_add_mod,product8]

#trjitt_verify_axioms row_run
end PM60
