import Spliff.ConfidenceTheorems

/-!
# Completeness of the TensorBin1 coordinate guard

Each factor uses the project's exact finite expectation on bit differences.
Symmetrizing a single coordinate gives the even moments through degree eight.
Two Cauchy–Schwarz steps control the fourth moment of the energy of a
correlated vector. Thus the three tensor factors can be conditioned in turn.

The final bound is over a joint experiment with the indicated row marginals
and a supplied response failure bound. It requires no independence between
columns or between the two guards. It concerns the ideal draws, without any
identification of a concrete hash with that distribution.
-/
namespace Spliff.TensorCompleteness
open Spliff.ConfidenceTheorems
open Lean.Grind
set_option autoImplicit false
set_option maxHeartbeats 850000
variable {Ω : Type}

private theorem sq (x : Rat) : 0 ≤ x*x := by
  rcases Rat.nonneg_total x with h | h
  · exact Rat.mul_nonneg h h
  · simpa only [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg] using Rat.mul_nonneg h h

private theorem leSq (x y : Rat) (py : 0 ≤ y) (h : x*x ≤ y*y) : x ≤ y := by
  by_cases hxy : x ≤ y
  · exact hxy
  have pos : 0 < x-y := by grind only
  have ht := Rat.mul_pos pos (show 0 < x+y by grind only)
  rw [show (x-y)*(x+y) = x*x-y*y by grind only] at ht
  grind only

private theorem prodBound (μ : LinExpect Ω) {f g : Ω → Rat} {a b c : Rat}
    (hc : 0 ≤ c) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hf : μ.E (fun w => f w * f w) ≤ c*(a*a))
    (hg : μ.E (fun w => g w * g w) ≤ c*(b*b)) :
    μ.E (fun w => f w * g w) ≤ c*(a*b) := by
  apply leSq _ _ (Rat.mul_nonneg hc (Rat.mul_nonneg ha hb))
  apply Rat.le_trans (μ.cauchy_schwarz f g)
  rw [show c*(a*b)*(c*(a*b)) = (c*(a*a))*(c*(b*b)) by grind only]
  exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right hf (μ.nonneg fun _ => sq _))
    (Rat.mul_le_mul_of_nonneg_left hg (Rat.mul_nonneg hc (sq a)))

private theorem addBound (μ : LinExpect Ω) {f g : Ω → Rat} {a b c : Rat}
    (hc : 0 ≤ c) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hf : μ.E (fun w => f w * f w) ≤ c*(a*a))
    (hg : μ.E (fun w => g w * g w) ≤ c*(b*b)) :
    μ.E (fun w => (f w + g w)*(f w + g w)) ≤ c*((a+b)*(a+b)) := by
  have fg := prodBound μ hc ha hb hf hg
  have eq : (fun w => (f w + g w)*(f w + g w)) =
      fun w => f w*f w + 2*(f w*g w) + g w*g w := funext fun _ => by grind only
  rw [eq, μ.add, μ.add, μ.smul, show c*((a+b)*(a+b)) =
    c*(a*a)+2*(c*(a*b))+c*(b*b) by grind only]
  grind only

private theorem quartic (μ : LinExpect Ω) {f g : Ω → Rat} {a b c : Rat}
    (hc : 0 ≤ c) (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hf : μ.E (fun w => f w ^ 4) ≤ c*a^4)
    (hg : μ.E (fun w => g w ^ 4) ≤ c*b^4) :
    μ.E (fun w => (f w + g w)^4) ≤ c*(a+b)^4 := by
  have p4 (x : Rat) : x^4 = (x*x)*(x*x) := by grind only
  simp only [p4] at hf hg ⊢
  have hab := Rat.mul_nonneg ha hb
  have h := prodBound μ (f:=fun w => f w*f w) (g:=fun w => g w*g w) hc (sq a) (sq b) hf hg
  have hfg : μ.E (fun w => (f w*g w)*(f w*g w)) ≤ c*((a*b)*(a*b)) := by
    rw [show (fun w => (f w*g w)*(f w*g w)) = (fun w => f w*f w*(g w*g w))
      by funext w; grind only, show a*b*(a*b) = a*a*(b*b) by grind only]
    exact h
  have l := addBound μ (f:=fun w => f w*f w) (g:=fun w => f w*g w) hc (sq a) hab hf hfg
  have r := addBound μ (f:=fun w => f w*g w) (g:=fun w => g w*g w) hc hab (sq b) hfg hg
  have u := addBound μ (f:=fun w => f w*f w+f w*g w) (g:=fun w => f w*g w+g w*g w)
    hc (Rat.add_nonneg (sq a) hab) (Rat.add_nonneg hab (sq b)) l r
  have lift (x y : Rat) : (x+y)*(x+y) = (x*x+x*y)+(x*y+y*y) := by grind only
  simp only [lift] at u ⊢
  exact u

abbrev Draw (n : Nat) := Fin n → Fin 4
def dot : {n : Nat} → (Fin n → Rat) → Draw n → Rat
  | 0, _, _ => 0
  | _+1, w, s => w 0 * (bin1Val (s 0) : Rat) + dot (fun i => w i.succ) (fun i => s i.succ)
def energy : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | _+1, w => w 0*w 0 + energy (fun i => w i.succ)

theorem energy_nonneg {n} (w : Fin n → Rat) : 0 ≤ energy w := by
  induction n with
  | zero => simp [energy]
  | succ n ih => exact Rat.add_nonneg (sq _) (ih _)

private theorem step_moment {n} (w : Fin (n+1) → Rat) (k : Nat) :
    (bin1Expect (n+1)).E (fun s => (dot w s)^k) =
    (bin1Expect n).E (fun s =>
      let x := dot (fun i => w i.succ) s
      (1/4 : Rat)*(((x-w 0)^k+x^k)+(x^k+(x+w 0)^k))) := by
  rw [(bin1Expect n).smul, (bin1Expect n).add, (bin1Expect n).add, (bin1Expect n).add]
  change (1/4:Rat)*(((bin1Expect n).E _ + (bin1Expect n).E _)+
      ((bin1Expect n).E _ + (bin1Expect n).E _)) = _
  simp only [dot, Fin.cases_zero, Fin.cases_succ, bin1Val]
  simp [Rat.mul_neg, Rat.sub_eq_add_neg, Rat.add_comm, Rat.zero_add]

private theorem powEven (x : Rat) (k : Nat) : 0 ≤ x^(2*k) := by
  induction k with
  | zero => simp; decide
  | succ k ih =>
    rw [Nat.mul_succ, Rat.pow_succ, Rat.pow_succ, Rat.mul_assoc]
    exact Rat.mul_nonneg ih (sq x)

private theorem stepBounds (x y a b d : Rat) (hy : 0 ≤ y)
    (ha : a ≤ y/2) (hb : b ≤ 3*y^2/4) (hd : d ≤ 15*y^3/8) :
    y/2+x^2/2=(x*x+y)/2 ∧
    3*y^2/4+3*x^2*a+x^4/2 ≤ 3*(x*x+y)^2/4 ∧
    15*y^3/8+(15/2)*x^2*b+(15/2)*x^4*a+x^6/2 ≤ 15*(x*x+y)^3/8 ∧
    105*y^4/16+14*x^2*d+35*x^4*b+14*x^6*a+x^8/2 ≤ 105*(x*x+y)^4/16 := by
  have p := powEven x 1
  have q := powEven x 2
  have z := powEven x 3
  have s := powEven x 4
  have a2 := Rat.mul_le_mul_of_nonneg_left ha p
  have b2 := Rat.mul_le_mul_of_nonneg_left hb p
  have a4 := Rat.mul_le_mul_of_nonneg_left ha q
  have d2 := Rat.mul_le_mul_of_nonneg_left hd p
  have b4 := Rat.mul_le_mul_of_nonneg_left hb q
  have a6 := Rat.mul_le_mul_of_nonneg_left ha z
  have y4 := Rat.mul_nonneg hy q
  have y6 := Rat.mul_nonneg hy z
  have yy4 := Rat.mul_nonneg (sq y) q
  grind only

/-- Normalized second moment and upper bounds for the next three even moments. -/
theorem moments {n : Nat} (w : Fin n → Rat) :
    (bin1Expect n).E (fun s => dot w s ^ 2) = energy w / 2 ∧
    (bin1Expect n).E (fun s => dot w s ^ 4) ≤ 3 * energy w ^ 2 / 4 ∧
    (bin1Expect n).E (fun s => dot w s ^ 6) ≤ 15 * energy w ^ 3 / 8 ∧
    (bin1Expect n).E (fun s => dot w s ^ 8) ≤ 105 * energy w ^ 4 / 16 := by
  induction n with
  | zero =>
    simp only [bin1Expect, bin1ExpectFn, dot, energy]
    grind only
  | succ n ih =>
    let v : Fin n → Rat := fun i => w i.succ
    let x := w 0
    let y := energy v
    let μ := bin1Expect n
    have hnorm : energy w = x*x+y := rfl
    obtain ⟨h2,h4,h6,h8⟩ := ih v
    have h2' : μ.E (fun s => dot v s ^ 2) ≤ y/2 := by
      change (bin1Expect n).E _ ≤ energy v / 2
      rw [h2]
      exact Rat.le_refl
    obtain ⟨r2,r4,r6,r8⟩ := stepBounds x y _ _ _ (energy_nonneg v) h2' h4 h6
    rw [hnorm]
    refine ⟨?_, ?_, ?_, ?_⟩
    · have poly (z : Rat) : (1/4:Rat)*(((z-x)^2+z^2)+(z^2+(z+x)^2)) =
          z^2 + x^2/2 := by grind only
      rw [step_moment]
      change μ.E (fun s => (1/4:Rat)*(((dot v s-x)^2+dot v s^2)+
        (dot v s^2+(dot v s+x)^2))) = _
      simp only [poly, μ.add, μ.const]
      rw [show μ.E _ = y/2 from h2]; exact r2
    · have poly (z : Rat) : (1/4:Rat)*(((z-x)^4+z^4)+(z^4+(z+x)^4)) =
          z^4 + 3*x^2*z^2 + x^4/2 := by grind only
      rw [step_moment]
      change μ.E (fun s => (1/4:Rat)*(((dot v s-x)^4+dot v s^4)+
        (dot v s^4+(dot v s+x)^4))) ≤ _
      simp only [poly, μ.add, μ.smul, μ.const]
      apply Rat.le_trans _ r4
      unfold y μ
      grind only
    · have poly (z : Rat) : (1/4:Rat)*(((z-x)^6+z^6)+(z^6+(z+x)^6)) =
          z^6 + (15/2)*x^2*z^4 + (15/2)*x^4*z^2 + x^6/2 := by grind only
      rw [step_moment]
      change μ.E (fun s => (1/4:Rat)*(((dot v s-x)^6+dot v s^6)+
        (dot v s^6+(dot v s+x)^6))) ≤ _
      simp only [poly, μ.add, μ.smul, μ.const]
      apply Rat.le_trans _ r6
      unfold y μ
      grind only
    · have poly (z : Rat) : (1/4:Rat)*(((z-x)^8+z^8)+(z^8+(z+x)^8)) =
          z^8 + 14*x^2*z^6 + 35*x^4*z^4 + 14*x^6*z^2 + x^8/2 := by grind only
      rw [step_moment]
      change μ.E (fun s => (1/4:Rat)*(((dot v s-x)^8+dot v s^8)+
        (dot v s^8+(dot v s+x)^8))) ≤ _
      simp only [poly, μ.add, μ.smul, μ.const]
      apply Rat.le_trans _ r8
      unfold y μ
      grind only

def mass : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | _+1, w => w 0 + mass (fun i => w i.succ)

theorem mass_nonneg {n} (w : Fin n → Rat) (hw : ∀ i, 0 ≤ w i) : 0 ≤ mass w := by
  induction n with
  | zero => simp [mass]
  | succ n ih => exact Rat.add_nonneg (hw 0) (ih _ (fun i => hw i.succ))

/-- The energy of a random vector. The coordinates can be arbitrarily correlated. -/
private theorem energy_moment (μ : LinExpect Ω) {n : Nat} (v : Fin n → Ω → Rat)
    (a : Fin n → Rat) (ha : ∀ i, 0 ≤ a i) (c : Rat) (hc : 0 ≤ c)
    (h : ∀ i, μ.E (fun w => v i w ^ 8) ≤ c * a i ^ 4) :
    μ.E (fun w => (energy (fun i => v i w))^4) ≤ c * mass a ^ 4 := by
  induction n with
  | zero => simp only [energy, mass, μ.const]; grind only
  | succ n ih =>
    have left : μ.E (fun w => (v 0 w * v 0 w)^4) ≤ c * a 0 ^ 4 := by
      rw [show (fun w => (v 0 w*v 0 w)^4) = (fun w => v 0 w^8) by funext; grind only]
      exact h 0
    let tail := fun (i : Fin n) => a i.succ
    have hn : ∀ i, 0 ≤ tail i := fun i => ha i.succ
    exact quartic μ (f:=fun w => v 0 w*v 0 w)
      (g:=fun w => energy (fun i : Fin n => v i.succ w))
      hc (ha 0) (mass_nonneg tail hn) left
      (ih (fun i => v i.succ) tail hn (fun i => h i.succ))

def joint {Ω' : Type} (μ : LinExpect Ω) (ν : LinExpect Ω') : LinExpect (Ω × Ω') where
  E f := μ.E (fun x => ν.E (fun y => f (x,y)))
  const_one := by simp only [ν.const, μ.const]
  add f g := by simp only [ν.add, μ.add]
  smul c f := by simp only [ν.smul, μ.smul]
  mono h := μ.mono (fun x => ν.mono (fun y => h (x,y)))

private theorem next_moment (μ : LinExpect Ω) {n : Nat} (v : Fin n → Ω → Rat)
    (a : Fin n → Rat) (ha : ∀ i, 0 ≤ a i) (c : Rat) (hc : 0 ≤ c)
    (h : ∀ i, μ.E (fun w => v i w ^ 8) ≤ c * a i ^ 4) :
    (joint μ (bin1Expect n)).E (fun w => dot (fun i => v i w.1) w.2 ^ 8) ≤
        (105/16*c) * mass a ^ 4 := by
  apply Rat.le_trans (μ.mono fun x => (moments (fun i => v i x)).2.2.2)
  rw [show (fun x => 105 * energy (fun i => v i x) ^ 4 / 16) =
    (fun x => 105/16 * energy (fun i => v i x) ^ 4) by funext; grind only]
  rw [μ.smul, Rat.mul_assoc]
  exact Rat.mul_le_mul_of_nonneg_left (energy_moment μ v a ha c hc h) (by grind only)

/-- Three independent Bin1 factors in contraction order. No independence
between entries of the tensor product is assumed. -/
def tensorLaw (a b c : Nat) :=
  joint (joint (bin1Expect a) (bin1Expect b)) (bin1Expect c)

def projection {a b c} (w : Fin c → Fin b → Fin a → Rat)
    (s : (Draw a × Draw b) × Draw c) : Rat :=
  dot (fun i => dot (fun j => dot (w i j) s.1.1) s.1.2) s.2

def weight {a b c} (w : Fin c → Fin b → Fin a → Rat) :=
  mass (fun i => mass (fun j => energy (w i j)))

theorem tensor_eighth {a b c} (w : Fin c → Fin b → Fin a → Rat) :
    (tensorLaw a b c).E (fun s => projection w s ^ 8) ≤
      105^3 * (weight w / 8)^4 := by
  let f := fun i j (s : Draw a) => dot (w i j) s
  let h := fun i j => energy (w i j)
  have hf (i) (j) : (bin1Expect a).E (fun s => f i j s ^ 8) ≤ 105/16 * h i j ^ 4 := by
    rw [show 105/16 * h i j ^ 4 = 105*h i j ^ 4/16 by grind only]
    exact (moments (w i j)).2.2.2
  have hb i := next_moment (bin1Expect a) (f i) (h i) (fun j => energy_nonneg _) (105/16)
    (by grind only) (hf i)
  have hc := next_moment (joint (bin1Expect a) (bin1Expect b))
    (fun i s => dot (fun j => f i j s.1) s.2) (fun i => mass (h i))
    (fun i => mass_nonneg _ (fun j => energy_nonneg _)) (105/16*(105/16)) (by grind only) hb
  rw [show 105^3 * (weight w / 8)^4 = 105/16*(105/16*(105/16))*weight w^4 by grind only]
  exact hc

private theorem expect_energy (μ : LinExpect Ω) {n : Nat} (f : Fin n → Ω → Rat)
    (m : Fin n → Rat) (d : Rat) (h : ∀ i, μ.E (fun w => f i w ^ 2) = m i / d) :
    μ.E (fun w => energy (fun i => f i w)) = mass m / d := by
  induction n with
  | zero => simp only [energy, mass, μ.const]; grind only
  | succ n ih =>
    rw [mass]
    simp only [energy, μ.add]
    have h' := ih (fun i => f i.succ) (fun i => m i.succ) (fun i => h i.succ)
    have h0 := h 0
    rw [show (fun w => f 0 w ^ 2) = (fun w => f 0 w * f 0 w) from funext fun w => by grind only] at h0
    rw [h', h0]
    grind only

private theorem next_second (μ : LinExpect Ω) {n : Nat} (v : Fin n → Ω → Rat)
    (a : Fin n → Rat) (d : Rat) (h : ∀ i, μ.E (fun w => v i w ^ 2) = a i / d) :
    (joint μ (bin1Expect n)).E (fun w => dot (fun i => v i w.1) w.2 ^ 2) =
      mass a / d / 2 := by
  change μ.E (fun w => (bin1Expect n).E (fun s => dot (fun i => v i w) s ^ 2)) = _
  have eq (w : Ω) : (bin1Expect n).E (fun s => dot (fun i => v i w) s ^ 2) =
      (1/2)*energy (fun i => v i w) := by rw [(moments _).1]; grind only
  simp only [eq, μ.smul]
  rw [expect_energy μ v a d h]
  grind only

theorem tensor_second {a b c} (w : Fin c → Fin b → Fin a → Rat) :
    (tensorLaw a b c).E (fun s => projection w s ^ 2) = weight w / 8 := by
  let f := fun i j (s : Draw a) => dot (w i j) s
  let h := fun i j => energy (w i j)
  have hb i := next_second (bin1Expect a) (f i) (h i) 2 (fun j => (moments (w i j)).1)
  have h' (i) : (joint (bin1Expect a) (bin1Expect b)).E
      (fun s => dot (fun j => f i j s.1) s.2 ^ 2) = mass (h i) / 4 := by
    rw [hb i]; grind only
  have hc := next_second (joint (bin1Expect a) (bin1Expect b))
    (fun i s => dot (fun j => f i j s.1) s.2) (fun i => mass (h i)) 4 h'
  rw [show weight w / 8 = weight w / 4 / 2 by grind only]
  exact hc

/-- Scaled Markov bound including the first rejected positive integer.
The negative endpoint -524800 still fits. -/
def rejects (x : Rat) : Rat := if x < -524800 ∨ 523776 ≤ x then 1 else 0

private theorem eighth_mono (x y : Rat) (h : 0 ≤ x) (le : x ≤ y) : x^8 ≤ y^8 := by
  have mul {a b : Rat} (pa : 0 ≤ a) (e : a ≤ b) : a*a ≤ b*b :=
    Rat.le_trans (Rat.mul_le_mul_of_nonneg_left e pa)
      (Rat.mul_le_mul_of_nonneg_right e (Rat.le_trans pa e))
  have l := mul h le
  have m := mul (sq _) l
  have t := mul (sq _) m
  rw [show x^8 = (x*x*(x*x))*(x*x*(x*x)) by grind only,
    show y^8 = (y*y*(y*y))*(y*y*(y*y)) by grind only]
  exact t

theorem guard (x : Rat) : 523776^8 * rejects x ≤ x^8 := by
  unfold rejects
  split
  next bad =>
    rw [Rat.mul_one]
    rcases bad with h|h
    · rw [show x^8 = (-x)^8 by grind only]
      exact eighth_mono _ _ (by grind only) (by grind only)
    · exact eighth_mono _ _ (by grind only) h
  next => rw [Rat.mul_zero]; exact powEven x 4

theorem tensor_tail {a b c} (w : Fin c → Fin b → Fin a → Rat) :
    523776^8 * (tensorLaw a b c).E (fun s => rejects (projection w s)) ≤
      105^3 * (weight w / 8)^4 := by
  rw [← (tensorLaw a b c).smul]
  exact Rat.le_trans ((tensorLaw a b c).mono fun s => guard (projection w s)) (tensor_eighth w)

/-- Boolean disjunction on finite families. No joint independence is needed. -/
def anyHit : {n : Nat} → (Fin n → Bool) → Bool
  | 0, _ => false
  | _+1, f => f 0 || anyHit (fun i => f i.succ)

def ind (b : Bool) : Rat := if b then 1 else 0

private theorem union_pair (μ : LinExpect Ω) (f g : Ω → Bool) :
    μ.E (fun x => ind (f x || g x)) ≤ μ.E (fun x => ind (f x)) + μ.E (fun x => ind (g x)) := by
  rw [← μ.add]
  apply μ.mono
  intro x
  cases f x <;> cases g x <;> simp [ind] <;> grind only

private theorem union_many (μ : LinExpect Ω) {n : Nat} (f : Fin n → Ω → Bool)
    (b : Fin n → Rat) (t : Rat) (ht : 0 ≤ t)
    (bound : ∀ i, t * μ.E (fun x => ind (f i x)) ≤ b i) :
    t * μ.E (fun x => ind (anyHit (fun i => f i x))) ≤ mass b := by
  induction n with
  | zero =>
    simp only [mass, anyHit, μ.const]
    simp [ind]
  | succ n ih =>
    have hb := ih (fun i => f i.succ) (fun i => b i.succ) (fun i => bound i.succ)
    apply Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (union_pair μ (f 0)
      (fun x => anyHit (fun i : Fin n => f i.succ x))) ht)
    rw [mass, Rat.mul_add]
    have h := bound 0
    grind only

private theorem mass_const (n : Nat) (x : Rat) : mass (fun _ : Fin n => x) = n*x := by
  induction n with
  | zero => simp [mass]
  | succ n ih =>
    rw [mass, ih, show ((n+1 : Nat) : Rat) = n + 1 by simp]
    grind only

def failures {a b c k r : Nat} (w : Fin k → Fin c → Fin b → Fin a → Rat)
    (draw : Fin r → (Draw a × Draw b) × Draw c) :=
  anyHit fun i => anyHit fun j =>
    let x := projection (w i) (draw j)
    decide (x < -524800 ∨ 523776 ≤ x)

/-- Folds may share draws across columns and the two guards can be dependent.
The response probability is a separate input, as in the B4 Chernoff theorem. -/
theorem combined_guard {a b c k r : Nat} (μ : LinExpect Ω)
    (w : Fin k → Fin c → Fin b → Fin a → Rat)
    (draw : Ω → Fin r → (Draw a × Draw b) × Draw c)
    (marginal : ∀ j f, μ.E (fun x => f (draw x j)) = (tensorLaw a b c).E f)
    (badZ : Ω → Bool) (rows : Nat)
    (hz : μ.E (fun x => ind (badZ x)) ≤ 18 * (rows : Rat) / 2^35) :
    523776^8 * μ.E (fun x => ind (badZ x || failures w (draw x))) ≤
      523776^8 * (18 * (rows : Rat) / 2^35) +
      mass (fun i => (r : Rat) * (105^3 * (weight (w i) / 8)^4)) := by
  have pos : (0:Rat) ≤ 523776^8 := powEven _ 4
  apply Rat.le_trans (Rat.mul_le_mul_of_nonneg_left
    (union_pair μ badZ (fun x => failures w (draw x))) pos)
  rw [Rat.mul_add]
  have h := Rat.mul_le_mul_of_nonneg_left hz pos
  apply (show ∀ p q : Rat, p ≤ q →
      523776^8 * μ.E (fun x => ind (badZ x)) + p ≤
      523776^8 * (18 * (rows : Rat) / 2^35) + q by intro p q le; grind only)
  unfold failures
  apply union_many μ _ _ _ pos
  intro i
  rw [← mass_const]
  apply union_many μ _ _ _ pos
  intro j
  have eq (t : Rat) : ind (decide (t < -524800 ∨ 523776 ≤ t)) = rejects t := by
    simp [ind, rejects]
  simp only [eq]
  rw [marginal j (fun s => rejects (projection (w i) s))]
  exact tensor_tail (w i)

theorem dot_mean {n} (v : Fin n → Rat) : (bin1Expect n).E (dot v) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have h := step_moment v 1
    have id (y x : Rat) : (1/4 : Rat) * (((y-x)^1+y^1)+(y^1+(y+x)^1)) = y := by grind only
    simp only [id, ih] at h
    simpa only [show ∀ z : Rat, z^1 = z by intro z; grind only] using h

theorem tensor_mean {a b c} (w : Fin c → Fin b → Fin a → Rat) :
    (tensorLaw a b c).E (projection w) = 0 := by
  change (joint (bin1Expect a) (bin1Expect b)).E (fun s =>
    (bin1Expect c).E (dot (fun i => dot (fun j => dot (w i j) s.1) s.2))) = _
  simp only [dot_mean, LinExpect.const]

private theorem energy_binary {n : Nat} (v : Fin n → Rat) (h : ∀ i, v i = 0 ∨ v i = 1) :
    energy v = mass v := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [energy, mass, ih _ (fun i => h i.succ)]
    rcases h 0 with hz|ho <;> grind only

theorem binary_weight {a b c} (w : Fin c → Fin b → Fin a → Rat)
    (hw : ∀ i j k, w i j k = 0 ∨ w i j k = 1) :
    weight w = mass (fun i => mass (fun j => mass (w i j))) := by
  have he (i j) := energy_binary (w i j) (hw i j)
  simp only [weight, he]

/-- Arithmetic guard checks including both endpoints of the signed, biased two-digit code. -/
theorem y_range (v : Int) :
    (0 ≤ v + 512 + 512 * 1024 ∧ v + 512 + 512 * 1024 < 1024^2) ↔
      -524800 ≤ v ∧ v < 523776 := by omega

theorem sigma_bound (h : Nat) (cap : h ≤ 2^20) :
    100^2*h ≤ 8*36204^2 := by omega

end Spliff.TensorCompleteness

open PositiveConeGram.AxiomAudit
#assert_std_axioms
  Spliff.TensorCompleteness.tensor_mean
  Spliff.TensorCompleteness.tensor_second
  Spliff.TensorCompleteness.tensor_eighth
  Spliff.TensorCompleteness.tensor_tail
  Spliff.TensorCompleteness.combined_guard
  Spliff.TensorCompleteness.binary_weight
  Spliff.TensorCompleteness.y_range
  Spliff.TensorCompleteness.sigma_bound
