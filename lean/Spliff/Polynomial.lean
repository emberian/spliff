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

theorem degree_affine {K : Type} [CommRing K] (a b : K) :
    Degree 1 (fun x => a + x * b) := by
  intro r
  exact ⟨fun _ => b, degree_const 0 b, fun x => by grind only⟩

/-! ## Little-endian multilinear interpolation -/

def total : Nat → (Nat → F) → F
  | 0, _ => 0
  | n+1, f => total n f + f n

def restrictBit (r : F) (f : Nat → F) (i : Nat) :=
  f (2*i) + r * (f (2*i+1) - f (2*i))

def mle (f : Nat → F) : List F → F
  | [] => f 0
  | r :: rs => mle (restrictBit r f) rs

/-- Little-endian multilinear Lagrange basis `eq(τ, idx)` over any commutative ring `K`. -/
def eqBasis {K : Type} [CommRing K] : List K → Nat → K
  | [], idx => if idx = 0 then 1 else 0
  | r :: rs, idx =>
    (if idx % 2 = 0 then 1 - r else r) * eqBasis rs (idx / 2)

theorem mle_eq_total_eqBasis {K : Type} [CommRing K] (rs : List K) (f : Nat → K) :
    mle f rs = total (2 ^ rs.length) (fun idx => eqBasis rs idx * f idx) := by
  induction rs generalizing f with
  | nil =>
    simp only [mle, List.length_nil, Nat.pow_zero, total, eqBasis, ↓reduceIte]
    grind only
  | cons r rs ih =>
    rw [mle, ih (restrictBit r f), List.length_cons, Nat.pow_succ]
    have pairSum : ∀ n : Nat,
        total n (fun j => eqBasis rs j * restrictBit r f j) =
        total (n * 2) (fun idx => eqBasis (r :: rs) idx * f idx) := by
      intro n; induction n with
      | zero => rfl
      | succ n ihn =>
        have hmul : (n + 1) * 2 = n * 2 + 1 + 1 := by omega
        rw [total, ihn, hmul, total, total]
        have heven : (n * 2) % 2 = 0 ∧ (n * 2) / 2 = n := by omega
        have hodd : (n * 2 + 1) % 2 = 1 ∧ (n * 2 + 1) / 2 = n := by omega
        simp only [eqBasis, heven.1, heven.2, hodd.1, hodd.2, ↓reduceIte,
          show ¬ (1 = 0) by decide, restrictBit]
        grind only
    exact pairSum (2 ^ rs.length)

theorem mle_lin {X : Type} [CommRing X] (rs : List X) (f g : Nat → X) (a : X) :
    mle (fun i => f i + a * g i) rs = mle f rs + a * mle g rs := by
  induction rs generalizing f g with
  | nil => rfl
  | cons r rs ih =>
    simp only [mle]
    rw [← ih]
    congr 1
    funext i
    unfold restrictBit
    grind only

theorem total_congr {n : Nat} {f g : Nat → F} (eq : ∀ i, i < n → f i = g i) :
    total n f = total n g := by
  induction n with
  | zero => rfl
  | succ n ih => rw [total, total, ih (fun i hi => eq i (by omega)), eq _ (by omega)]

theorem mle_mul_const (f : Nat → F) (a : F) (rs : List F) :
    mle (fun i => f i * a) rs = mle f rs * a := by
  induction rs generalizing f with
  | nil => rfl
  | cons x xs ih =>
    rw [mle, mle, ← ih]
    exact congrArg (fun g => mle g xs) (funext fun i => by unfold restrictBit; grind only)

theorem mle_const (a : F) (rs : List F) : mle (fun _ => a) rs = a := by
  induction rs with
  | nil => rfl
  | cons x xs ih =>
    rw [mle, show restrictBit x (fun _ => a) = (fun _ => a) from
      funext fun i => by unfold restrictBit; grind only, ih]

def cubeCorner : Nat → Nat → List F
  | 0, _ => []
  | w+1, j => (if j % 2 = 0 then 0 else 1) :: cubeCorner w (j/2)

theorem cubeCorner_length (w j : Nat) : (cubeCorner (F := F) w j).length = w := by
  induction w generalizing j <;> simp [cubeCorner, *]

theorem mle_cubeCorner (w j : Nat) (hj : j < 2^w) (f : Nat → F) :
    mle f (cubeCorner w j) = f j := by
  induction w generalizing j f with
  | zero =>
    have : j = 0 := by omega
    subst j
    rfl
  | succ w ih =>
    rw [Nat.pow_succ] at hj
    rw [cubeCorner, mle, ih _ (by omega)]
    unfold restrictBit
    split
    · rw [show 2*(j/2) = j by omega]
      grind only
    · rw [show 2*(j/2)+1 = j by omega]
      grind only

/-- Equality at every point is equivalent to equality on the entire padded cube. -/
theorem mle_eq_iff (w : Nat) (f g : Nat → F) :
    (∀ r : List F, r.length = w → mle f r = mle g r) ↔ ∀ i, i < 2^w → f i = g i := by
  constructor
  · intro h i hi
    have e := h (cubeCorner w i) (cubeCorner_length _ _)
    rwa [mle_cubeCorner w i hi, mle_cubeCorner w i hi] at e
  · intro h r hr
    rw [mle_eq_total_eqBasis, mle_eq_total_eqBasis, hr]
    exact total_congr fun i hi => congrArg _ (h i hi)

end Spliff
