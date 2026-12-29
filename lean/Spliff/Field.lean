import Spliff.Prime

open Lean.Grind
namespace Spliff
set_option maxHeartbeats 1200000
attribute [local instance] Semiring.natCast Ring.intCast

class Domain (F : Type) [CommRing F] : Prop where
  cancel : ∀ {x y : F}, x ≠ 0 → x*y = 0 → y = 0
  distinct : (1 : F) ≠ 0

class InvertibleField (F : Type) [CommRing F] where
  inv : F → F
  left : ∀ x, x ≠ 0 → inv x * x = 1
  distinct : (1 : F) ≠ 0

instance {F : Type} [CommRing F] [f : InvertibleField F] : Domain F where
  distinct := f.distinct
  cancel {x y} hn h := by
    have e := congrArg (f.inv x * ·) h
    change f.inv x * (x*y) = f.inv x * 0 at e
    rwa [← Semiring.mul_assoc, f.left x hn, Semiring.one_mul, Semiring.mul_zero] at e

instance : Domain Int where
  distinct := by decide
  cancel h e := (Int.mul_eq_zero.mp e).resolve_left h

instance : InvertibleField Fp := ⟨invFp, invFp_spec, by decide⟩

theorem cube_zero (a : Fp) (h : a^3 = 0) : a = 0 := by
  by_cases ha : a = 0
  · exact ha
  have eq : a*(a*a) = 0 := by grind only
  exact Domain.cancel ha (Domain.cancel ha eq)

theorem no_ratio (a b : Fp) (h : a^3 = 5*b^3) : a = 0 ∧ b = 0 := by
  by_cases hb : b = 0
  · exact ⟨cube_zero a (by grind only), hb⟩
  exfalso
  apply no_cube (invFp b * a)
  have e : (invFp b * a)^3 = invFp b ^ 3 * a^3 := by grind only
  rw [e,h,show invFp b ^ 3 * (5*b^3) = 5*(invFp b*b)^3 by grind only, invFp_spec _ hb]
  decide

@[ext] structure Fp3 where
  a : Fp
  b : Fp
  c : Fp
  deriving DecidableEq, Repr, Inhabited

namespace Fp3

def base (x : Fp) : Fp3 := ⟨x,0,0⟩
instance : Add Fp3 := ⟨fun x y => ⟨x.a+y.a,x.b+y.b,x.c+y.c⟩⟩
instance : Neg Fp3 := ⟨fun x => ⟨-x.a,-x.b,-x.c⟩⟩
instance : Sub Fp3 := ⟨fun x y => x + -y⟩
instance : Mul Fp3 := ⟨fun x y =>
  ⟨x.a*y.a + 5*(x.b*y.c + x.c*y.b),
   x.a*y.b + x.b*y.a + 5*(x.c*y.c),
   x.a*y.c + x.b*y.b + x.c*y.a⟩⟩
instance (n : Nat) : OfNat Fp3 n := ⟨base (OfNat.ofNat n)⟩
instance : NatCast Fp3 := ⟨fun n => base (Nat.cast n)⟩
instance : IntCast Fp3 := ⟨fun n => base (Int.cast n)⟩
instance : SMul Nat Fp3 := ⟨fun n x => Nat.cast n * x⟩
instance : SMul Int Fp3 := ⟨fun n x => Int.cast n * x⟩
def pow (x : Fp3) : Nat → Fp3
  | 0 => 1
  | n+1 => pow x n * x
instance : HPow Fp3 Nat Fp3 := ⟨pow⟩

theorem mul_def (x y : Fp3) : x*y =
  ⟨x.a*y.a + 5*(x.b*y.c + x.c*y.b), x.a*y.b + x.b*y.a + 5*(x.c*y.c),
   x.a*y.c + x.b*y.b + x.c*y.a⟩ := rfl

theorem add_def (x y : Fp3) : x+y = ⟨x.a+y.a,x.b+y.b,x.c+y.c⟩ := rfl
theorem neg_def (x : Fp3) : -x = ⟨-x.a,-x.b,-x.c⟩ := rfl
theorem zero_def : (0 : Fp3) = ⟨0,0,0⟩ := rfl
theorem one_def : (1 : Fp3) = ⟨1,0,0⟩ := rfl

local macro "coords" : tactic =>
  `(tactic| (apply Fp3.ext <;>
    simp only [mul_def, add_def, neg_def, zero_def, one_def, base, Semiring.zero_mul, Semiring.mul_zero, Semiring.add_zero] <;> grind only))

instance : CommRing Fp3 where
  add_assoc _ _ _ := by coords
  add_comm _ _ := by coords
  add_zero _ := by coords
  neg_add_cancel _ := by coords
  mul_assoc _ _ _ := by coords
  mul_comm _ _ := by coords
  mul_one _ := by coords
  one_mul _ := by coords
  right_distrib _ _ _ := by coords
  mul_zero _ := by coords
  left_distrib _ _ _ := by coords
  zero_mul _ := by coords
  pow_zero _ := rfl
  pow_succ _ _ := rfl
  sub_eq_add_neg _ _ := rfl
  ofNat_succ n := by
    change base (OfNat.ofNat (α := Fp) (n+1)) = base (OfNat.ofNat n) + 1
    rw [Semiring.ofNat_succ]; coords
  neg_zsmul i x := by
    change base (Int.cast (-i)) * x = -(base (Int.cast i) * x)
    rw [Ring.intCast_neg]; coords
  intCast_neg i := by
    change base (Int.cast (-i)) = -base (Int.cast i)
    rw [Ring.intCast_neg]; coords

def u : Fp3 := ⟨0,1,0⟩
theorem cubic_relation : u^3 = 5 := by decide +kernel

def norm (x : Fp3) := x.a^3 + 5*x.b^3 + 25*x.c^3 - 15*x.a*x.b*x.c
def adj (x : Fp3) : Fp3 :=
  ⟨x.a*x.a - 5*x.b*x.c, 5*x.c*x.c - x.a*x.b, x.b*x.b - x.a*x.c⟩

theorem adj_mul (x : Fp3) : adj x * x = base (norm x) := by
  unfold adj norm
  coords

theorem norm_nonzero (x : Fp3) (hx : x ≠ 0) : norm x ≠ 0 := by
  intro h
  have e : (adj x).b^3 - 5*(adj x).c^3 = (5*x.c^3-x.b^3)*norm x := by
    simp only [adj,norm]; grind only
  rw [h,Semiring.mul_zero] at e
  have hf := no_ratio (adj x).b (adj x).c (by grind only)
  simp only [adj] at hf
  have hbc := no_ratio x.b x.c (by grind only)
  unfold norm at h
  have ha := cube_zero x.a (by grind only)
  exact hx (Fp3.ext ha hbc.1 hbc.2)

def inv (x : Fp3) := base (invFp (norm x)) * adj x
theorem inv_spec (x : Fp3) (hx : x ≠ 0) : inv x * x = 1 := by
  rw [inv, Semiring.mul_assoc, adj_mul]
  have := invFp_spec _ (norm_nonzero _ hx)
  coords

instance : InvertibleField Fp3 := ⟨inv, inv_spec, by decide⟩
instance : Div Fp3 := ⟨fun x y => x * inv y⟩
theorem div_spec (x y : Fp3) (hy : y ≠ 0) : x / y * y = x := by
  change x * inv y * y = x
  rw [Semiring.mul_assoc,inv_spec y hy,Semiring.mul_one]

end Fp3
end Spliff

namespace Spliff

/-- The divisor formulation of primality used by the carry library. -/
theorem prime_p : 1 < p ∧ ∀ d : Nat, d ∣ p → d = 1 ∨ d = p := by
  refine ⟨by decide,fun d hd => ?_⟩
  have pos : 0 < p := by decide
  have le := Nat.le_of_dvd pos hd
  obtain ⟨k,hk⟩ := hd
  have kle : k ≤ p := Nat.le_of_dvd pos (hk ▸ Nat.dvd_mul_left _ _)
  have h : (Fin.ofNat p d : Fp) * Fin.ofNat p k = 0 := by
    apply Fin.ext
    rw [Fin.val_mul,Fin.val_ofNat,Fin.val_ofNat,← Nat.mul_mod,← hk,Nat.mod_self]
    rfl
  by_cases e : d = p
  · exact Or.inr e
  have ne : (Fin.ofNat p d : Fp) ≠ 0 := by
    intro eq
    have val := congrArg Fin.val eq
    rw [Fin.val_ofNat,Nat.mod_eq_of_lt (by omega)] at val
    change d = 0 at val
    rw [val, Nat.zero_mul] at hk
    omega
  have v := congrArg Fin.val (Domain.cancel ne h)
  rw [Fin.val_ofNat] at v
  change k % p = 0 at v
  have ke : k = p := by
    by_cases he : k < p
    · rw [Nat.mod_eq_of_lt he] at v
      rw [v,Nat.mul_zero] at hk
      omega
    omega
  rw [ke] at hk
  exact Or.inl (Nat.mul_right_cancel pos (hk.symm.trans (Nat.one_mul p).symm))
end Spliff

namespace Spliff
attribute [local instance] Lean.Grind.Ring.intCast
theorem fp_cast_zero (x : Int) (e : Int.cast (R:=Fp) x = 0) : x % (p:Int) = 0 := by
  have t := congrArg (Int.cast (R:=Fp)) (Int.emod_add_mul_ediv x p)
  rw [Ring.intCast_add,Ring.intCast_mul,show Int.cast (R:=Fp) (p:Int) = 0 by decide +kernel,
    Semiring.zero_mul,Semiring.add_zero,e] at t
  have hp : (0:Int) < p := by decide
  have pos := Int.emod_nonneg x (Int.ne_of_gt hp)
  have lt := Int.emod_lt_of_pos x hp
  change Fin.intCast _ = (0 : Fp) at t
  rw [Fin.intCast,ite_eq_left pos] at t
  have val := congrArg Fin.val t
  rw [Fin.val_ofNat,Nat.mod_eq_of_lt (by omega)] at val
  change (x % (p:Int)).natAbs = 0 at val
  omega

end Spliff
