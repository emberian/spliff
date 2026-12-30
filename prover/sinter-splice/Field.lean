-- SPDX-License-Identifier: AGPL-3.0-only
import Trjitt.AxiomGate

set_option autoImplicit false
namespace PM60

abbrev P60 : Nat := 1152921504606846577
abbrev ZETA16 : Nat := 155081206635847819
abbrev radix : Nat := 1048576
abbrev modulus : UInt64 := 1152921504606846577

theorem headroom :
    16 * (2^30 - 1)^2 < 2^64 ∧
    399 * 8 * (2^20 - 1)^2 < 2^52 ∧
    4096 * (399 * 8 * (2^20 - 1)^2) < 2^64 ∧
    2^64 < ZETA16 * (2^20 - 1)^2 ∧
    ZETA16 ^ 8 % P60 = P60 - 1 := by decide +kernel

def low (a : UInt64) := a &&& 1048575
def mid (a : UInt64) := low (a >>> 20)
def high (a : UInt64) := a >>> 40

theorem low_eq (a : UInt64) : (low a).toNat = a.toNat % radix := by
  rw [low, UInt64.toNat_and]
  exact Nat.and_two_pow_sub_one_eq_mod _ 20

theorem shr_eq (a : UInt64) : (a >>> 20).toNat = a.toNat / radix := by
  rw [UInt64.toNat_shiftRight, Nat.shiftRight_eq_div_pow]; rfl

theorem mid_eq (a : UInt64) : (mid a).toNat = a.toNat / radix % radix := by
  rw [mid, low_eq, shr_eq]

theorem high_eq (a : UInt64) : (high a).toNat = a.toNat / 1099511627776 := by
  rw [high, UInt64.toNat_shiftRight, Nat.shiftRight_eq_div_pow]; rfl

theorem digits (a : UInt64) (ha : a.toNat < P60) :
    (low a).toNat < radix ∧ (mid a).toNat < radix ∧ (high a).toNat < radix ∧
    a.toNat = (low a).toNat + radix * (mid a).toNat + 1099511627776 * (high a).toNat := by
  rw [low_eq, mid_eq, high_eq]
  unfold P60 at ha
  unfold radix
  omega

def combine (u v w : UInt64) :=
  let t := w + (v >>> 20)
  (u + (low v <<< 20) + (low t <<< 40) + (t >>> 20) * 399) % modulus

def mul64 (a b : UInt64) :=
  combine ((mid a * high b + high a * mid b) * 399 + low a * low b)
    (high a * high b * 399 + low a * mid b + mid a * low b)
    (low a * high b + mid a * mid b + high a * low b)

private theorem shift20 (a : UInt64) :
    (low a <<< 20).toNat = (a.toNat % radix) * radix := by
  rw [UInt64.toNat_shiftLeft, low_eq, Nat.shiftLeft_eq]
  change (a.toNat % 1048576 * 1048576) % 18446744073709551616 = _
  exact Nat.mod_eq_of_lt (by omega)

private theorem shift40 (a : UInt64) :
    (low a <<< 40).toNat = (a.toNat % radix) * 1099511627776 := by
  rw [UInt64.toNat_shiftLeft, low_eq, Nat.shiftLeft_eq]
  change (a.toNat % 1048576 * 1099511627776) % 18446744073709551616 = _
  exact Nat.mod_eq_of_lt (by omega)

private theorem noWrap {a : Nat} (h : a < 2^64) : a % 2^64 = a := Nat.mod_eq_of_lt h

theorem combine_eq (u v w : UInt64) (hu : u.toNat < 2^50)
    (hv : v.toNat < 2^50) (hw : w.toNat < 2^50) :
    (combine u v w).toNat =
      (u.toNat + radix * v.toNat + 1099511627776 * w.toNat) % P60 := by
  let t := w + (v >>> 20)
  have ht : t.toNat = w.toNat + v.toNat / radix := by
    rw [show t = _ from rfl, UInt64.toNat_add, shr_eq, Nat.mod_eq_of_lt (by unfold radix; omega)]
  change (_ % modulus).toNat = _
  rw [UInt64.toNat_mod, show modulus.toNat = P60 by rfl,
    UInt64.toNat_add, UInt64.toNat_add, UInt64.toNat_add, shift20, shift40,
    UInt64.toNat_mul, shr_eq, show (399 : UInt64).toNat = 399 by rfl, ht]
  unfold radix P60
  clear ht
  simp (disch := omega) only [noWrap]
  have h : u.toNat + 1048576 * v.toNat + 1099511627776 * w.toNat =
      u.toNat + v.toNat % 1048576 * 1048576 +
        (w.toNat + v.toNat / 1048576) % 1048576 * 1099511627776 +
        (w.toNat + v.toNat / 1048576) / 1048576 * 399 +
        1152921504606846577 * ((w.toNat + v.toNat / 1048576) / 1048576) := by omega
  rw [h, Nat.add_mul_mod_self_left]

private theorem expand (a b c d e f : Nat) :
    (a + radix*b + 1099511627776*c) * (d + radix*e + 1099511627776*f) =
      ((b*f+c*e)*399+a*d + radix*(c*f*399+a*e+b*d) + 1099511627776*(a*f+b*e+c*d)) +
      P60*(b*f+c*e+radix*(c*f)) := by
  unfold radix P60
  grind +ring

private theorem small {a b : UInt64} (hx : a.toNat < radix) (hy : b.toNat < radix) :
    a.toNat * b.toNat ≤ 1099511627776 :=
  Nat.mul_le_mul (Nat.le_of_lt hx) (Nat.le_of_lt hy)

theorem mul64_eq (x y : UInt64) (hx : x.toNat < P60) (hy : y.toNat < P60) :
    (mul64 x y).toNat = x.toNat * y.toNat % P60 := by
  obtain ⟨a,b,c,dx⟩ := digits x hx
  obtain ⟨d,e,f,dy⟩ := digits y hy
  have h00 := small a d
  have h01 := small a e
  have h02 := small a f
  have h10 := small b d
  have h11 := small b e
  have h12 := small b f
  have h20 := small c d
  have h21 := small c e
  have h22 := small c f
  unfold mul64
  rw [dx, dy, expand, Nat.add_mul_mod_self_left]
  apply Eq.trans (combine_eq _ _ _ ?_ ?_ ?_)
  · apply congrArg (· % P60)
    simp (disch := omega) only [UInt64.toNat_add, UInt64.toNat_mul, show (399 : UInt64).toNat = 399 by rfl, noWrap]
    <;> rfl
  all_goals
    simp (disch := omega) only [UInt64.toNat_add, UInt64.toNat_mul, show (399 : UInt64).toNat = 399 by rfl, noWrap]
    omega

#trjitt_verify_axioms headroom
#trjitt_verify_axioms digits
#trjitt_verify_axioms combine_eq
#trjitt_verify_axioms mul64_eq
end PM60
