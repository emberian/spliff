import Std

/-!
The exact application summary used by `spliff_apps::payment_accumulator`.
This models the three integer equations after limb recombination.
The statements concern reachability and make no proof-system assumptions.
-/
namespace Spliff.PaymentScan

/-- One or more transfers cannot cause an intermediate balance to wrap.
The constructors use natural numbers and explicitly check the u64 limit. -/
inductive Path : Nat → Nat → Nat → Nat → Nat → Prop
  | stop {d c} (hd : d < 2^64) (hc : c < 2^64) : Path 0 d c d c
  | pay {n d c d' c' v}
    (amount : v = 1 ∨ v = 4 ∨ v = 10)
    (hd : d + v < 2^64)
    (tail : Path n d (c + v) d' c') :
    Path (n+1) (d+v) c d' c'

/-- Unsigned denomination counts and the public boundary of one row. -/
def Row (n d c d' c' : Nat) : Prop :=
  d < 2^64 ∧ c' < 2^64 ∧ ∃ a b e : Nat,
    n = a + b + e ∧ d = d' + a + 4*b + 10*e ∧ c' = c + a + 4*b + 10*e

theorem path_iff_row {n d c d' c' : Nat} : Path n d c d' c' ↔ Row n d c d' c' := by
  constructor
  · intro path
    induction path with
    | stop hd hc => exact ⟨hd, hc, 0, 0, 0, by omega, by omega, by omega⟩
    | pay amount hd _ ih =>
      obtain ⟨_, hc', a, b, e, h₁, h₂, h₃⟩ := ih
      refine ⟨hd, hc', ?_⟩
      rcases amount with h | h | h
      · exact ⟨a+1,b,e,by omega,by omega,by omega⟩
      · exact ⟨a,b+1,e,by omega,by omega,by omega⟩
      · exact ⟨a,b,e+1,by omega,by omega,by omega⟩
  · induction n generalizing d c with
    | zero =>
      rintro ⟨hd, hc', a, b, e, h₁, h₂, h₃⟩
      obtain rfl : d = d' := by omega
      obtain rfl : c = c' := by omega
      exact .stop hd hc'
    | succ n ih =>
      rintro ⟨hd, hc', a, b, e, h₁, h₂, h₃⟩
      by_cases ha : a > 0
      · rw [show d = d - 1 + 1 by omega]
        exact .pay (.inl rfl) (by omega)
          (ih ⟨by omega, hc', a-1,b,e,by omega,by omega,by omega⟩)
      by_cases hb : b > 0
      · rw [show d = d - 4 + 4 by omega]
        exact .pay (.inr (.inl rfl)) (by omega)
          (ih ⟨by omega, hc', a,b-1,e,by omega,by omega,by omega⟩)
      rw [show d = d - 10 + 10 by omega]
      exact .pay (.inr (.inr rfl)) (by omega)
        (ih ⟨by omega, hc', a,b,e-1,by omega,by omega,by omega⟩)

/-- An ordered merge or one sequential extension needs just two valid rows
and the same two balances at their common boundary. -/
theorem pair_reachable {m n d c x y d' c' : Nat}
    (left : Row m d c x y) (right : Row n x y d' c') :
    Path (m+n) d c d' c' := by
  obtain ⟨hd, _, a, b, e, h₁, h₂, h₃⟩ := left
  obtain ⟨_, hc', f, g, k, h₄, h₅, h₆⟩ := right
  exact path_iff_row.mpr ⟨hd,hc',a+f,b+g,e+k,by omega,by omega,by omega⟩

/-- Instantiate the two digit-size inequalities from
`Spliff.Recursion.split_accumulation_step_sound` for the Rust payment fold.
The deployed alphabet contributes at most 64 * 2 to the l1 norm. The
largest accepted residual fits 17 bins of width 2^31. -/
theorem reset_parameters :
    let h := 2^21
    let bound := 17 * 2^31
    let l := 64 * 2
    (1 + l) * h ≤ bound ∧ (1 + l) * bound ≤ 2*h*h - h ∧
    (1 + l) * bound < (2^60 - 399) / 2 ∧
    65 * 64 * ((1 + l) * h)^2 < 2^128 := by
  decide

end Spliff.PaymentScan
