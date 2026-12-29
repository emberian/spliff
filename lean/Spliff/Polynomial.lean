import Spliff.Field
namespace Spliff
open Lean.Grind
variable {F : Type} [CommRing F]

/-- Degree bound via divided differences. This definition needs no division. -/
def Degree : Nat → (F → F) → Prop
  | 0, f => ∀ x y, f x = f y
  | d+1, f => ∀ r, ∃ g, Degree d g ∧ ∀ x, f x - f r = (x-r)*g x

theorem degree_const (d : Nat) (a : F) : Degree d (fun _ => a) := by
  induction d generalizing a with
  | zero => exact fun _ _ => rfl
  | succ d ih => exact fun _ => ⟨_,ih 0,fun _ => by grind only⟩

theorem degree_sub {d : Nat} {f g : F → F} (hf : Degree d f) (hg : Degree d g) :
    Degree d (fun x => f x - g x) := by
  induction d generalizing f g with
  | zero => exact fun x y => by simp only [hf x y,hg x y]
  | succ d ih =>
    intro r
    obtain ⟨u,hu,eu⟩ := hf r
    obtain ⟨v,hv,ev⟩ := hg r
    refine ⟨_,ih hu hv, fun x => ?_⟩
    have := eu x
    have := ev x
    grind only

theorem degree_scale {d : Nat} {f : F → F} (hf : Degree d f) (a : F) :
    Degree d (fun x => a*f x) := by
  induction d generalizing f with
  | zero => exact fun x y => congrArg (a * ·) (hf x y)
  | succ d ih =>
    intro r
    obtain ⟨u,hu,eu⟩ := hf r
    refine ⟨_,ih hu,fun x => ?_⟩
    have := eu x
    grind only

theorem degree_linear {d : Nat} {f : F → F} (hf : Degree d f) (a : F) :
    Degree (d+1) (fun x => (x-a)*f x) := by
  induction d generalizing f with
  | zero =>
    intro r
    refine ⟨_,hf,fun x => ?_⟩
    have := hf x r
    grind only
  | succ d ih =>
    intro r
    obtain ⟨g,hg,eg⟩ := hf r
    refine ⟨_,degree_sub (ih hg) (degree_const _ (-f r)),fun x => ?_⟩
    have := eg x
    grind only
theorem roots_le [Domain F] {d : Nat} {f : F → F} (hf : Degree d f)
    (S : List F) (nd : S.Nodup) (zeros : ∀ x ∈ S, f x = 0)
    (nz : ∃ x, f x ≠ 0) : S.length ≤ d := by
  induction d generalizing f S with
  | zero =>
    cases S with
    | nil => exact Nat.le_refl _
    | cons r s =>
      obtain ⟨z,hz⟩ := nz
      exact False.elim (hz ((hf z r).trans (zeros r (by simp))))
  | succ d ih =>
    cases S with
    | nil => simp
    | cons r s =>
      obtain ⟨g,hg,e⟩ := hf r
      have z := zeros r (by simp)
      obtain ⟨n,ns⟩ := List.nodup_cons.mp nd
      apply Nat.succ_le_succ
      apply ih hg _ ns
      · intro x hx
        have h := e x
        have ex := zeros x (by simp [hx])
        have ne : x ≠ r := by intro eq; subst x; contradiction
        exact Domain.cancel (x := x-r) (by grind only) (by grind only)
      · obtain ⟨x,hx⟩ := nz
        have h := e x
        exact ⟨x,by grind only⟩
end Spliff
