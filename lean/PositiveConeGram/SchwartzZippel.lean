/-!
# `PositiveConeGram.SchwartzZippel` — Tight Off-Diagonal-Coupled Matrix Gram Bound (Theorem 2.1)

Mechanizes exact nonnegative rational arithmetic (`Frac`, zero floating point) and proves
**Theorem 2.1** (`SECURITY_AUDIT.md` §2) over arbitrary finite integer challenge alphabets
`S : List Int` (`S.Nodup`, `2 ≤ S.length`):

1. **Exact 1-Column & Linear-Coupling Finite Root Bounds over `ℤ`**:
   - `countVec_linear_zero_le`: for nonzero `v` on `[0, K)`, at most `|S|^{K - 1}` vectors `α ∈ S^K`
     satisfy `⟨α, v⟩ = 0` (`≤ 1` root in `S` for the off-diagonal coupling `⟨α_j, D α_{i*}⟩ = 0`!).
   - `countVec_quad_diag_nonzero_le`: when `D_{a,a} ≠ 0`, at most `2 * |S|^{K - 1}` vectors `α ∈ S^K`
     satisfy `α^T D α = 0` (`≤ 2` quadratic roots in `S`).
   - `countVec_quad_offdiag_nonzero_le`: when `∀ a < K, D_{a,a} = 0` and `D_{a,b} ≠ 0` (`a ≠ b`),
     at most `(2 * |S| - 1) * |S|^{K - 2}` vectors `α ∈ S^K` satisfy `α^T D α = 0`
     (`≤ 2|S| - 1` of `|S|^2`).
   - `countVec_kernel_minor2_le`: when `D` has a nonzero `2 × 2` minor (`rank_ℚ(D) ≥ 2`), Cramer's
     `2 × 2` elimination over `ℤ` proves at most `|S|^{K - 2}` vectors `α ∈ S^K` satisfy `D α = 0`.
2. **Theorem 2.1 (`gram_zero_prob_theorem_2_1` & `epsGram_le_closed_form`)**:
   - Rank-1 case (all `2 × 2` minors zero): `countGramZero S K tau D ≤ |S|^{(K - 1) * tau}`
     (`≤ 1 / |S|^tau`).
   - General symmetric nonzero `D` (`rank ≥ 1`, `1 ≤ tau`):
     `Frac.ofDiv (countGramZero S K tau D) (|S|^{K * tau}) ≤ epsGramExact |S| tau ≤ epsGram |S| tau`,
     where `epsGram |S| tau` is the exact cross-multiplied fraction
     `2 / (|S|^tau * (1 - 1/|S|)) + 1 / |S|^{2 * tau}`.
3. **Exact Tightness on `D = [[0, 1], [1, 0]]` (`gram_zero_tight_offdiag_2x2`)**:
   When `0 ∈ S` and `S.Nodup`, `countGramZero S 2 tau offDiag2 = 2 * |S|^tau - 1` out of `|S|^{2 * tau}`!
4. **Certified `128`-Bit Concrete Security (`decide`)**:
   - Symmetric `INT8` (`|S| = 255`) at `tau = 17, K = 64` and `tau = 18, K = 256`:
     `K / |S|^tau + epsGram |S| tau < 2^-128`.
   - Symmetric `INT16` (`|S| = 65535`) at `tau = 9, K = 256`:
     `256 / |S|^9 + epsGram |S| 9 < 2^-128`.
-/

namespace PositiveConeGram.SchwartzZippel

set_option autoImplicit false

/-! ## 1. Exact Nonnegative Rational Fractions (`Frac`, Zero Floating-Point) -/

/-- Exact nonnegative rational `num / den` (`0 < den`), compared by cross-multiplication in `Nat`. -/
structure Frac where
  num : Nat
  den : Nat
  pos : 0 < den := by decide

namespace Frac

instance (n : Nat) : OfNat Frac n := ⟨⟨n, 1, Nat.one_pos⟩⟩
instance : Coe Nat Frac := ⟨fun n => ⟨n, 1, Nat.one_pos⟩⟩

instance : Add Frac :=
  ⟨fun a b => ⟨a.num * b.den + b.num * a.den, a.den * b.den, Nat.mul_pos a.pos b.pos⟩⟩

instance : Mul Frac :=
  ⟨fun a b => ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.pos b.pos⟩⟩

instance : HPow Frac Nat Frac :=
  ⟨fun a k => ⟨a.num ^ k, a.den ^ k, Nat.pow_pos a.pos⟩⟩

/-- Exact fraction `2^(-k) = 1 / 2^k`. -/
def twoNeg (k : Nat) : Frac := ⟨1, 2 ^ k, Nat.pow_pos (by decide)⟩

/-- Exact fraction `n / d` (defaulting to `1` if `d = 0`). -/
def ofDiv (n d : Nat) : Frac :=
  if h : 0 < d then ⟨n, d, h⟩ else ⟨1, 1, Nat.one_pos⟩

instance : LE Frac := ⟨fun a b => a.num * b.den ≤ b.num * a.den⟩
instance : LT Frac := ⟨fun a b => a.num * b.den < b.num * a.den⟩

theorem le_def (a b : Frac) : a ≤ b ↔ a.num * b.den ≤ b.num * a.den := Iff.rfl
theorem lt_def (a b : Frac) : a < b ↔ a.num * b.den < b.num * a.den := Iff.rfl

instance (a b : Frac) : Decidable (a ≤ b) :=
  inferInstanceAs (Decidable (a.num * b.den ≤ b.num * a.den))

instance (a b : Frac) : Decidable (a < b) :=
  inferInstanceAs (Decidable (a.num * b.den < b.num * a.den))

theorem le_refl (a : Frac) : a ≤ a := Nat.le_refl _

theorem le_trans {a b c : Frac} (hab : a ≤ b) (hbc : b ≤ c) : a ≤ c := by
  rw [le_def] at *
  have h1 : a.num * b.den * c.den ≤ b.num * a.den * c.den := Nat.mul_le_mul_right _ hab
  have h2 : b.num * c.den * a.den ≤ c.num * b.den * a.den := Nat.mul_le_mul_right _ hbc
  have h3 : a.num * c.den * b.den ≤ c.num * a.den * b.den := by
    calc a.num * c.den * b.den
        = a.num * b.den * c.den := by ac_rfl
      _ ≤ b.num * a.den * c.den := h1
      _ = b.num * c.den * a.den := by ac_rfl
      _ ≤ c.num * b.den * a.den := h2
      _ = c.num * a.den * b.den := by ac_rfl
  exact Nat.le_of_mul_le_mul_right h3 b.pos

theorem lt_of_le_of_lt {a b c : Frac} (hab : a ≤ b) (hbc : b < c) : a < c := by
  rw [le_def] at hab
  rw [lt_def] at *
  have h1 : a.num * b.den * c.den ≤ b.num * a.den * c.den := Nat.mul_le_mul_right _ hab
  have h2 : b.num * c.den * a.den < c.num * b.den * a.den := Nat.mul_lt_mul_of_pos_right hbc a.pos
  have h3 : a.num * c.den * b.den < c.num * a.den * b.den := by
    calc a.num * c.den * b.den
        = a.num * b.den * c.den := by ac_rfl
      _ ≤ b.num * a.den * c.den := h1
      _ = b.num * c.den * a.den := by ac_rfl
      _ < c.num * b.den * a.den := h2
      _ = c.num * a.den * b.den := by ac_rfl
  by_cases hlt : a.num * c.den < c.num * a.den
  · exact hlt
  · have hge : c.num * a.den ≤ a.num * c.den := by omega
    have h4 : c.num * a.den * b.den ≤ a.num * c.den * b.den := Nat.mul_le_mul_right _ hge
    omega

theorem add_le_add {a b c d : Frac} (hab : a ≤ b) (hcd : c ≤ d) : a + c ≤ b + d := by
  rw [le_def] at *
  show (a.num * c.den + c.num * a.den) * (b.den * d.den) ≤
       (b.num * d.den + d.num * b.den) * (a.den * c.den)
  have h1 : a.num * b.den * (c.den * d.den) ≤ b.num * a.den * (c.den * d.den) :=
    Nat.mul_le_mul_right _ hab
  have h2 : c.num * d.den * (a.den * b.den) ≤ d.num * c.den * (a.den * b.den) :=
    Nat.mul_le_mul_right _ hcd
  calc (a.num * c.den + c.num * a.den) * (b.den * d.den)
      = a.num * b.den * (c.den * d.den) + c.num * d.den * (a.den * b.den) := by
        rw [Nat.add_mul]; congr 1 <;> ac_rfl
    _ ≤ b.num * a.den * (c.den * d.den) + d.num * c.den * (a.den * b.den) := Nat.add_le_add h1 h2
    _ = (b.num * d.den + d.num * b.den) * (a.den * c.den) := by
        rw [Nat.add_mul]; congr 1 <;> ac_rfl

end Frac

/-! ## 2. Exact Closed-Form Fractions `epsGramExact` and `epsGram` -/

/-- Exact geometric-series upper bound from Theorem 2.1 (`|S| = m ≥ 2`):
`1 / m^{2τ} + (2 / m^τ) * (1 - m^{-τ}) / (1 - m^{-1}) = ((m - 1) + 2 m (m^τ - 1)) / ((m - 1) m^{2τ})`. -/
def epsGramExact (m tau : Nat) : Frac :=
  Frac.ofDiv ((m - 1) + 2 * m * (m ^ tau - 1)) ((m - 1) * (m ^ (2 * tau)))

/-- Closed-form envelope `2 / (m^τ * (1 - 1/m)) + 1 / m^{2τ}`, expressed as the exact sum of
`Frac.ofDiv (2 * m) ((m - 1) * (m ^ tau))` and `Frac.ofDiv 1 (m ^ (2 * tau))`. -/
def epsGram (m tau : Nat) : Frac :=
  Frac.ofDiv (2 * m) ((m - 1) * (m ^ tau)) + Frac.ofDiv 1 (m ^ (2 * tau))

theorem epsGramExact_le_epsGram (m tau : Nat) (hm : 2 ≤ m) :
    epsGramExact m tau ≤ epsGram m tau := by
  unfold epsGramExact epsGram
  have hm1 : 0 < m - 1 := by omega
  have hmt : 0 < m ^ tau := Nat.pow_pos (by omega)
  have hm2t : 0 < m ^ (2 * tau) := Nat.pow_pos (by omega)
  have hd1 : 0 < (m - 1) * (m ^ (2 * tau)) := Nat.mul_pos hm1 hm2t
  have hd2 : 0 < (m - 1) * (m ^ tau) := Nat.mul_pos hm1 hmt
  simp only [Frac.ofDiv, hd1, hd2, hm2t, ↓reduceDIte, Frac.le_def]
  show ((m - 1) + 2 * m * (m ^ tau - 1)) * (((m - 1) * m ^ tau) * m ^ (2 * tau)) ≤
       (2 * m * m ^ (2 * tau) + 1 * ((m - 1) * m ^ tau)) * ((m - 1) * m ^ (2 * tau))
  have hpow : m ^ (2 * tau) = m ^ tau * m ^ tau := by
    rw [Nat.two_mul, Nat.pow_add]
  have hsub : m ^ tau - 1 ≤ m ^ tau := Nat.sub_le _ _
  have hnum : (m - 1) + 2 * m * (m ^ tau - 1) ≤ (m - 1) + 2 * m * m ^ tau :=
    Nat.add_le_add_left (Nat.mul_le_mul_left (2 * m) hsub) (m - 1)
  calc ((m - 1) + 2 * m * (m ^ tau - 1)) * (((m - 1) * m ^ tau) * m ^ (2 * tau))
      ≤ ((m - 1) + 2 * m * m ^ tau) * (((m - 1) * m ^ tau) * m ^ (2 * tau)) :=
        Nat.mul_le_mul_right _ hnum
    _ = (2 * m * m ^ (2 * tau) + 1 * ((m - 1) * m ^ tau)) * ((m - 1) * m ^ (2 * tau)) := by
        rw [hpow, Nat.one_mul, Nat.add_mul, Nat.add_mul]
        have t1 : (m - 1) * (((m - 1) * m ^ tau) * (m ^ tau * m ^ tau)) =
            ((m - 1) * m ^ tau) * ((m - 1) * (m ^ tau * m ^ tau)) := by ac_rfl
        have t2 : (2 * m * m ^ tau) * (((m - 1) * m ^ tau) * (m ^ tau * m ^ tau)) =
            (2 * m * (m ^ tau * m ^ tau)) * ((m - 1) * (m ^ tau * m ^ tau)) := by ac_rfl
        rw [t1, t2, Nat.add_comm]

/-! ## 3. Finite Vector & Matrix Spaces `S^K` and `S^{K × τ}` over `ℤ` -/

abbrev Vec := Nat → Int
abbrev Mat := Nat → Nat → Int

def sumR : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumR n f + f n

def ip (K : Nat) (u v : Vec) : Int :=
  sumR K (fun i => u i * v i)

def matVec (K : Nat) (D : Mat) (v : Vec) (r : Nat) : Int :=
  sumR K (fun c => D r c * v c)

def quadForm (K : Nat) (D : Mat) (u v : Vec) : Int :=
  sumR K (fun r => u r * matVec K D v r)

def IsSymm (K : Nat) (D : Mat) : Prop :=
  ∀ i j, i < K → j < K → D i j = D j i

def IsNonzeroMat (K : Nat) (D : Mat) : Prop :=
  ∃ i, i < K ∧ ∃ j, j < K ∧ D i j ≠ 0

def HasNonzero2x2Minor (K : Nat) (D : Mat) : Prop :=
  ∃ r1 r2 c1 c2, r1 < K ∧ r2 < K ∧ c1 < K ∧ c2 < K ∧
    D r1 c1 * D r2 c2 - D r1 c2 * D r2 c1 ≠ 0

def updateAt (v : Vec) (a : Nat) (x : Int) : Vec :=
  fun i => if i = a then x else v i

def updateCol (M : Nat → Vec) (t : Nat) (col : Vec) : Nat → Vec :=
  fun j => if j = t then col else M j

def listSumNat : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSumNat xs

/-- Exact finite sum `∑_{v ∈ S^K} F(v)` over all `K`-tuples drawn from `S`. -/
def sumOverVec (S : List Int) : Nat → (Vec → Nat) → Nat
  | 0, F => F (fun _ => 0)
  | k + 1, F => listSumNat (S.map (fun x => sumOverVec S k (fun v => F (updateAt v k x))))

/-- Exact count `|{v ∈ S^K : P v = true}|`. -/
def countVec (S : List Int) (K : Nat) (P : Vec → Bool) : Nat :=
  sumOverVec S K (fun v => if P v then 1 else 0)

/-- Exact finite sum `∑_{Alpha ∈ (S^K)^tau} F(Alpha)` over all `K × tau` matrices with entries in `S`. -/
def sumOverMat (S : List Int) (K : Nat) : Nat → ((Nat → Vec) → Nat) → Nat
  | 0, F => F (fun _ _ => 0)
  | t + 1, F => sumOverVec S K (fun col => sumOverMat S K t (fun M => F (updateCol M t col)))

/-- Decidable check that `(Alpha^T D Alpha)_{i, j} = 0` for all `i, j < tau`. -/
def allRangeBool : Nat → (Nat → Bool) → Bool
  | 0, _ => true
  | n + 1, p => allRangeBool n p && p n

def gramZeroBool (K tau : Nat) (D : Mat) (Alpha : Nat → Vec) : Bool :=
  allRangeBool tau (fun i => allRangeBool tau (fun j => decide (quadForm K D (Alpha i) (Alpha j) = 0)))

/-- Exact cardinality `|{Alpha ∈ S^{K × tau} : Alpha^T D Alpha = 0}|`. -/
def countGramZero (S : List Int) (K tau : Nat) (D : Mat) : Nat :=
  sumOverMat S K tau (fun Alpha => if gramZeroBool K tau D Alpha then 1 else 0)

/-! ### Basic `sumR`, `listSumNat`, `sumOverVec`, and `sumOverMat` Lemmas -/

private theorem sumR_congr (n : Nat) (f g : Nat → Int) (h : ∀ i, i < n → f i = g i) :
    sumR n f = sumR n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumR]
    rw [ih (fun i hi => h i (by omega)), h n (by omega)]

private theorem sumR_add (n : Nat) (f g : Nat → Int) :
    sumR n (fun i => f i + g i) = sumR n f + sumR n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumR, ih]; omega

private theorem sumR_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    sumR n (fun i => c * f i) = c * sumR n f := by
  induction n with
  | zero => simp [sumR]
  | succ n ih => simp only [sumR, ih, Int.mul_add]

private theorem sumR_mul_right (n : Nat) (c : Int) (f : Nat → Int) :
    sumR n (fun i => f i * c) = sumR n f * c := by
  induction n with
  | zero => simp [sumR]
  | succ n ih => simp only [sumR, ih, Int.add_mul]

private theorem sumR_comm (n m : Nat) (f : Nat → Nat → Int) :
    sumR n (fun i => sumR m (fun j => f i j)) = sumR m (fun j => sumR n (fun i => f i j)) := by
  induction n with
  | zero =>
    have hz : ∀ k, sumR k (fun _ => (0 : Int)) = 0 := by
      intro k; induction k with | zero => rfl | succ k ihk => simp [sumR, ihk]
    simp [sumR, hz]
  | succ n ih =>
    simp only [sumR]
    rw [ih, sumR_add]

/-- Isolate coordinate `a < K` from a finite sum `sumR K f`. -/
private theorem sumR_extract_one (K a : Nat) (ha : a < K) (f : Nat → Int) :
    sumR K f = f a + sumR K (fun i => if i = a then 0 else f i) := by
  induction K with
  | zero => omega
  | succ k ih =>
    simp only [sumR]
    by_cases hak : a = k
    · rw [← hak]
      have hrest : sumR a (fun i => if i = a then 0 else f i) = sumR a f :=
        sumR_congr a _ _ (fun i hi => by
          have hne : i ≠ a := by omega
          simp [hne])
      simp only [↓reduceIte, hrest]
      omega
    · rw [ih (by omega)]
      simp only [show ¬(k = a) by omega, ↓reduceIte]
      omega

/-- Isolate two distinct coordinates `a ≠ b` (`a < K, b < K`) from `sumR K f`. -/
private theorem sumR_extract_two (K a b : Nat) (ha : a < K) (hb : b < K) (hab : a ≠ b)
    (f : Nat → Int) :
    sumR K f = f a + f b + sumR K (fun i => if i = a ∨ i = b then 0 else f i) := by
  rw [sumR_extract_one K a ha f]
  rw [sumR_extract_one K b hb (fun i => if i = a then 0 else f i)]
  have hba : ¬(b = a) := fun h => hab h.symm
  simp only [hba, ↓reduceIte]
  have hrest : sumR K (fun i => if i = b then 0 else if i = a then 0 else f i) =
      sumR K (fun i => if i = a ∨ i = b then 0 else f i) := by
    apply sumR_congr
    intro i _
    by_cases hia : i = a <;> by_cases hib : i = b <;> simp [hia, hib]
  rw [hrest, Int.add_assoc]

private theorem quadForm_eq_ip_matVec (K : Nat) (D : Mat) (u v : Vec) :
    quadForm K D u v = ip K u (matVec K D v) := rfl

private theorem quadForm_symm (K : Nat) (D : Mat) (hSymm : IsSymm K D) (u v : Vec) :
    quadForm K D u v = quadForm K D v u := by
  unfold quadForm matVec
  have h1 : sumR K (fun r => u r * sumR K (fun c => D r c * v c)) =
      sumR K (fun r => sumR K (fun c => u r * (D r c * v c))) :=
    sumR_congr K _ _ (fun r _ => (sumR_mul_left K (u r) _).symm)
  have h2 : sumR K (fun c => v c * sumR K (fun r => D c r * u r)) =
      sumR K (fun c => sumR K (fun r => v c * (D c r * u r))) :=
    sumR_congr K _ _ (fun c _ => (sumR_mul_left K (v c) _).symm)
  rw [h1, h2, sumR_comm]
  apply sumR_congr
  intro c hc
  apply sumR_congr
  intro r hr
  rw [hSymm r c hr hc]
  ac_rfl

private theorem listSumNat_const : ∀ (xs : List Int) (c : Nat),
    listSumNat (xs.map (fun _ => c)) = xs.length * c
  | [], _ => by simp [listSumNat]
  | _ :: xs, c => by
    simp only [List.map_cons, listSumNat, listSumNat_const xs c, List.length_cons, Nat.add_mul,
      Nat.one_mul]
    omega

private theorem listSumNat_le : ∀ {α : Type} (xs : List α) (f g : α → Nat),
    (∀ x ∈ xs, f x ≤ g x) → listSumNat (xs.map f) ≤ listSumNat (xs.map g)
  | _, [], _, _, _ => Nat.le_refl 0
  | _, x :: xs, f, g, h =>
    Nat.add_le_add (h x (List.Mem.head xs))
      (listSumNat_le xs f g (fun y hy => h y (List.Mem.tail x hy)))

private theorem listSumNat_add : ∀ {α : Type} (xs : List α) (f g : α → Nat),
    listSumNat (xs.map (fun x => f x + g x)) = listSumNat (xs.map f) + listSumNat (xs.map g)
  | _, [], _, _ => rfl
  | _, x :: xs, f, g => by
    simp only [List.map_cons, listSumNat, listSumNat_add xs f g]
    omega

private theorem listSumNat_mul_right : ∀ {α : Type} (xs : List α) (f : α → Nat) (c : Nat),
    listSumNat (xs.map (fun x => f x * c)) = listSumNat (xs.map f) * c
  | _, [], _, _ => by simp [listSumNat]
  | _, x :: xs, f, c => by
    simp only [List.map_cons, listSumNat, listSumNat_mul_right xs f c, Nat.add_mul]

private theorem sumOverVec_const (S : List Int) : ∀ (K c : Nat),
    sumOverVec S K (fun _ => c) = c * (S.length ^ K)
  | 0, c => by simp [sumOverVec]
  | k + 1, c => by
    simp only [sumOverVec, sumOverVec_const S k c, listSumNat_const, Nat.pow_succ]
    ac_rfl

theorem countVec_total (S : List Int) (K : Nat) :
    countVec S K (fun _ => true) = S.length ^ K := by
  unfold countVec
  simp [sumOverVec_const]

theorem sumOverMat_total (S : List Int) (K : Nat) : ∀ (tau : Nat),
    sumOverMat S K tau (fun _ => 1) = S.length ^ (K * tau)
  | 0 => by simp [sumOverMat]
  | t + 1 => by
    simp only [sumOverMat, sumOverMat_total S K t, sumOverVec_const, Nat.mul_succ, Nat.pow_add]

private theorem sumOverVec_le (S : List Int) : ∀ (K : Nat) (_F _G : Vec → Nat),
    (∀ v, _F v ≤ _G v) → sumOverVec S K _F ≤ sumOverVec S K _G
  | 0, _, _, h => h _
  | k + 1, _, _, h =>
    listSumNat_le S _ _ (fun x _ => sumOverVec_le S k _ _ (fun v => h (updateAt v k x)))

private theorem sumOverVec_add (S : List Int) : ∀ (K : Nat) (_F _G : Vec → Nat),
    sumOverVec S K (fun v => _F v + _G v) = sumOverVec S K _F + sumOverVec S K _G
  | 0, _, _ => rfl
  | k + 1, F, G => by
    simp only [sumOverVec, sumOverVec_add S k, listSumNat_add]

private theorem sumOverVec_mul_right (S : List Int) : ∀ (K : Nat) (_F : Vec → Nat) (_c : Nat),
    sumOverVec S K (fun v => _F v * _c) = sumOverVec S K _F * _c
  | 0, _, _ => rfl
  | k + 1, F, c => by
    simp only [sumOverVec, sumOverVec_mul_right S k _ c, listSumNat_mul_right]

private theorem sumOverVec_comm_listSum (S : List Int) :
    ∀ (K : Nat) (xs : List Int) (_H : Int → Vec → Nat),
    listSumNat (xs.map (fun y => sumOverVec S K (fun v => _H y v))) =
    sumOverVec S K (fun v => listSumNat (xs.map (fun y => _H y v)))
  | 0, _, _ => rfl
  | k + 1, [], _ => by
    have hz : sumOverVec S (k + 1) (fun _ => 0) = 0 := by rw [sumOverVec_const, Nat.zero_mul]
    simp [listSumNat, hz]
  | k + 1, y :: ys, H => by
    simp only [List.map_cons, listSumNat, sumOverVec_comm_listSum S (k + 1) ys H, ← sumOverVec_add]

private theorem updateAt_comm (v : Vec) {a b : Nat} (hab : a ≠ b) (x y : Int) :
    updateAt (updateAt v a x) b y = updateAt (updateAt v b y) a x := by
  funext i
  unfold updateAt
  have hba : b ≠ a := fun h => hab h.symm
  by_cases hia : i = a <;> by_cases hib : i = b <;> simp [hia, hib, hab, hba]

private theorem sumOverVec_congr (S : List Int) : ∀ (K : Nat) (F G : Vec → Nat),
    (∀ v, F v = G v) → sumOverVec S K F = sumOverVec S K G
  | 0, F, G, h => h _
  | k + 1, F, G, h => by
    simp only [sumOverVec]
    congr 1
    apply List.map_congr_left
    intro x _
    exact sumOverVec_congr S k _ _ (fun v => h (updateAt v k x))

/-- **1-Coordinate Fiber Bound on `S^K`**:
If fixing every coordinate except `a < K` leaves inner sum `∑_{x ∈ S} F(v[a := x]) ≤ C`, then
`sumOverVec S K F ≤ C * |S|^{K - 1}`. -/
theorem sumOverVec_fiber_bound_1 (S : List Int) :
    ∀ (K a : Nat), a < K → ∀ (F : Vec → Nat) (C : Nat),
      (∀ v : Vec, listSumNat (S.map (fun x => F (updateAt v a x))) ≤ C) →
      sumOverVec S K F ≤ C * (S.length ^ (K - 1))
  | 0, _, ha, _, _, _ => by omega
  | k + 1, a, ha, F, C, hC => by
    simp only [Nat.add_sub_cancel]
    by_cases hak : a = k
    · rw [← hak]
      simp only [sumOverVec]
      rw [sumOverVec_comm_listSum]
      calc sumOverVec S a (fun v => listSumNat (S.map (fun x => F (updateAt v a x))))
          ≤ sumOverVec S a (fun _ => C) := sumOverVec_le S a _ _ hC
        _ = C * (S.length ^ a) := sumOverVec_const S a C
    · have hak' : a < k := by omega
      have hk1 : (k - 1).succ = k := by omega
      simp only [sumOverVec]
      have hstep : ∀ x ∈ S,
          sumOverVec S k (fun v => F (updateAt v k x)) ≤ C * (S.length ^ (k - 1)) := by
        intro x _
        apply sumOverVec_fiber_bound_1 S k a hak' (fun v => F (updateAt v k x)) C
        intro v
        have hswap : S.map (fun y => F (updateAt (updateAt v a y) k x)) =
            S.map (fun y => F (updateAt (updateAt v k x) a y)) :=
          List.map_congr_left (fun y _ => by rw [updateAt_comm v (by omega) y x])
        rw [hswap]
        exact hC (updateAt v k x)
      calc listSumNat (S.map (fun x => sumOverVec S k (fun v => F (updateAt v k x))))
          ≤ listSumNat (S.map (fun _ => C * (S.length ^ (k - 1)))) := listSumNat_le S _ _ hstep
        _ = S.length * (C * (S.length ^ (k - 1))) := listSumNat_const S _
        _ = C * (S.length ^ (k - 1) * S.length) := by ac_rfl
        _ = C * (S.length ^ k) := by rw [← Nat.pow_succ, hk1]

/-- **2-Coordinate Fiber Bound on `S^K`**:
If fixing every coordinate except `a ≠ b` (`a, b < K`) leaves inner double sum
`∑_{x ∈ S} ∑_{y ∈ S} F(v[a := x, b := y]) ≤ C`, then `sumOverVec S K F ≤ C * |S|^{K - 2}`. -/
theorem sumOverVec_fiber_bound_2 (S : List Int) :
    ∀ (K a b : Nat), a < K → b < K → a ≠ b → ∀ (F : Vec → Nat) (C : Nat),
      (∀ v : Vec, listSumNat (S.map (fun x =>
        listSumNat (S.map (fun y => F (updateAt (updateAt v a x) b y))))) ≤ C) →
      sumOverVec S K F ≤ C * (S.length ^ (K - 2))
  | 0, _, _, ha, _, _, _, _, _ => by omega
  | 1, _, _, ha, hb, hab, _, _, _ => by omega
  | k + 2, a, b, ha, hb, hab, F, C, hC => by
    let k1 := k + 1
    have hk1_sub1 : k1 - 1 = k := by omega
    have hsub : (k + 2) - 2 = k := by omega
    rw [hsub]
    by_cases hbk : b = k1
    · rw [hbk] at hC
      have hak : a < k1 := by omega
      change listSumNat (S.map (fun y => sumOverVec S k1 (fun v => F (updateAt v k1 y)))) ≤
          C * (S.length ^ k)
      rw [sumOverVec_comm_listSum]
      have h1 := sumOverVec_fiber_bound_1 S k1 a hak
        (fun v => listSumNat (S.map (fun y => F (updateAt v k1 y)))) C hC
      rw [hk1_sub1] at h1
      exact h1
    · by_cases hak : a = k1
      · rw [hak] at hC
        have hbk' : b < k1 := by omega
        change listSumNat (S.map (fun x => sumOverVec S k1 (fun v => F (updateAt v k1 x)))) ≤
            C * (S.length ^ k)
        rw [sumOverVec_comm_listSum]
        have h1 : sumOverVec S k1 (fun v => listSumNat (S.map (fun x => F (updateAt v k1 x)))) ≤
            C * (S.length ^ (k1 - 1)) := by
          apply sumOverVec_fiber_bound_1 S k1 b hbk' _ C
          intro v
          have hswap_xy : ∀ (xs ys : List Int) (G : Int → Int → Nat),
              listSumNat (ys.map (fun y => listSumNat (xs.map (fun x => G x y)))) =
              listSumNat (xs.map (fun x => listSumNat (ys.map (fun y => G x y)))) := by
            intro xs ys G
            induction ys with
            | nil =>
              have hz : ∀ l : List Int, listSumNat (l.map (fun _ => 0)) = 0 := by
                intro l; rw [listSumNat_const]; simp
              simp [listSumNat, hz]
            | cons y ys ihy =>
              simp only [List.map_cons, listSumNat, ihy, ← listSumNat_add]
          rw [hswap_xy S S (fun x y => F (updateAt (updateAt v b y) k1 x))]
          have heq : S.map (fun x => listSumNat (S.map (fun y => F (updateAt (updateAt v b y) k1 x)))) =
              S.map (fun x => listSumNat (S.map (fun y => F (updateAt (updateAt v k1 x) b y)))) :=
            List.map_congr_left (fun x _ => by
              congr 1
              exact List.map_congr_left (fun y _ => by rw [updateAt_comm v (by omega) y x]))
          rw [heq]
          exact hC v
        rw [hk1_sub1] at h1
        exact h1
      · have hak' : a < k1 := by omega
        have hbk' : b < k1 := by omega
        have hk_succ : (k - 1).succ = k := by omega
        change listSumNat (S.map (fun z => sumOverVec S k1 (fun v => F (updateAt v k1 z)))) ≤
            C * (S.length ^ k)
        have hstep : ∀ z ∈ S,
            sumOverVec S k1 (fun v => F (updateAt v k1 z)) ≤ C * (S.length ^ (k1 - 2)) := by
          intro z _
          apply sumOverVec_fiber_bound_2 S k1 a b hak' hbk' hab (fun v => F (updateAt v k1 z)) C
          intro v
          have heq : S.map (fun x => listSumNat (S.map (fun y =>
              F (updateAt (updateAt (updateAt v a x) b y) k1 z)))) =
              S.map (fun x => listSumNat (S.map (fun y =>
              F (updateAt (updateAt (updateAt v k1 z) a x) b y)))) :=
            List.map_congr_left (fun x _ => by
              congr 1
              exact List.map_congr_left (fun y _ => by
                rw [updateAt_comm (updateAt v a x) hbk y z, updateAt_comm v hak x z]))
          rw [heq]
          exact hC (updateAt v k1 z)
        have hk1_sub : k1 - 2 = k - 1 := by omega
        calc listSumNat (S.map (fun z => sumOverVec S k1 (fun v => F (updateAt v k1 z))))
            ≤ listSumNat (S.map (fun _ => C * (S.length ^ (k1 - 2)))) := listSumNat_le S _ _ hstep
          _ = S.length * (C * (S.length ^ (k - 1))) := by rw [hk1_sub, listSumNat_const]
          _ = C * (S.length ^ (k - 1) * S.length) := by ac_rfl
          _ = C * (S.length ^ k) := by rw [← Nat.pow_succ, hk_succ]

/-! ## 4. 1D & 2D Polynomial Root Counting over Nodup Lists in `ℤ` -/

private theorem nodup_count_at_most_one : ∀ (S : List Int) (P : Int → Bool),
    S.Nodup → (∀ x y, P x = true → P y = true → x = y) →
    listSumNat (S.map (fun x => if P x then 1 else 0)) ≤ 1
  | [], _, _, _ => by simp [listSumNat]
  | x :: xs, P, hnd, huniq => by
    obtain ⟨hx_not_mem, hnd_xs⟩ := List.nodup_cons.mp hnd
    simp only [List.map_cons, listSumNat]
    cases hpx : P x
    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
      exact nodup_count_at_most_one xs P hnd_xs huniq
    · simp only [↓reduceIte]
      have hmap : xs.map (fun y => if P y then 1 else 0) = xs.map (fun _ => 0) := by
        apply List.map_congr_left
        intro y hy
        cases hpy : P y
        · rfl
        · have hxy := huniq x y hpx hpy
          subst hxy
          exact False.elim (hx_not_mem hy)
      rw [hmap, listSumNat_const, Nat.mul_zero]
      omega

private theorem nodup_count_at_most_two : ∀ (S : List Int) (P : Int → Bool),
    S.Nodup → (∀ x y z, P x = true → P y = true → P z = true → x = y ∨ x = z ∨ y = z) →
    listSumNat (S.map (fun x => if P x then 1 else 0)) ≤ 2
  | [], _, _, _ => by simp [listSumNat]
  | x :: xs, P, hnd, h3 => by
    obtain ⟨hx_not_mem, hnd_xs⟩ := List.nodup_cons.mp hnd
    simp only [List.map_cons, listSumNat]
    cases hpx : P x
    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
      exact nodup_count_at_most_two xs P hnd_xs h3
    · simp only [↓reduceIte]
      have h1 : listSumNat (xs.map (fun y => if P y then 1 else 0)) ≤ 1 := by
        have hmap_eq : xs.map (fun y => if P y then 1 else 0) =
            xs.map (fun y => if (P y && decide (y ≠ x)) then 1 else 0) := by
          apply List.map_congr_left
          intro y hy
          have hyx : y ≠ x := fun h => hx_not_mem (h ▸ hy)
          simp [hyx]
        rw [hmap_eq]
        apply nodup_count_at_most_one xs (fun y => P y && decide (y ≠ x)) hnd_xs
        intro u v hu hv
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hu hv
        rcases h3 x u v hpx hu.1 hv.1 with hxu | hxv | huv
        · exact False.elim (hu.2 hxu.symm)
        · exact False.elim (hv.2 hxv.symm)
        · exact huv
      omega

/-- A nonzero linear polynomial `a * x + b = 0` (`a ≠ 0`) over `ℤ` has at most `1` root in `S`. -/
theorem linear_roots_le_one (S : List Int) (hNodup : S.Nodup) (a b : Int) (ha : a ≠ 0) :
    listSumNat (S.map (fun x => if decide (a * x + b = 0) then 1 else 0)) ≤ 1 := by
  apply nodup_count_at_most_one S _ hNodup
  intro x y hx hy
  simp only [decide_eq_true_eq] at hx hy
  have hdiff : a * (x - y) = 0 := by rw [Int.mul_sub]; omega
  rcases Int.mul_eq_zero.mp hdiff with ha0 | hxy
  · exact False.elim (ha ha0)
  · omega

/-- A nonzero quadratic polynomial `a * x^2 + b * x + c = 0` (`a ≠ 0`) over `ℤ` has at most `2` roots in `S`. -/
theorem quadratic_roots_le_two (S : List Int) (hNodup : S.Nodup) (a b c : Int) (ha : a ≠ 0) :
    listSumNat (S.map (fun x => if decide (a * (x * x) + b * x + c = 0) then 1 else 0)) ≤ 2 := by
  apply nodup_count_at_most_two S _ hNodup
  intro x y z hx hy hz
  simp only [decide_eq_true_eq] at hx hy hz
  by_cases hxy : x = y
  · exact Or.inl hxy
  · by_cases hxz : x = z
    · exact Or.inr (Or.inl hxz)
    · right; right
      have factor : ∀ u v : Int, a * (u * u) + b * u + c = 0 → a * (v * v) + b * v + c = 0 →
          u ≠ v → a * (u + v) + b = 0 := by
        intro u v hu hv huv
        have hsub : (u - v) * (a * (u + v) + b) =
            (a * (u * u) + b * u + c) - (a * (v * v) + b * v + c) := by
          have e1 : (u - v) * (a * (u + v) + b) = (u - v) * (a * (u + v)) + (u - v) * b :=
            Int.mul_add _ _ _
          have e2 : (u - v) * (a * (u + v)) = a * ((u - v) * (u + v)) := by ac_rfl
          have e3 : (u - v) * (u + v) = u * u - v * v := by
            rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm v u]; omega
          rw [e1, e2, e3, Int.mul_sub, Int.sub_mul, Int.mul_comm u b, Int.mul_comm v b]
          omega
        have h0 : (u - v) * (a * (u + v) + b) = 0 := by rw [hsub, hu, hv]; rfl
        rcases Int.mul_eq_zero.mp h0 with h1 | h2
        · omega
        · exact h2
      have h1 := factor y x hy hx (fun h => hxy h.symm)
      have h2 := factor z x hz hx (fun h => hxz h.symm)
      have hdiff : a * (y - z) = 0 := by
        have : (a * (y + x) + b) - (a * (z + x) + b) = a * (y - z) := by
          rw [Int.mul_add, Int.mul_add, Int.mul_sub]; omega
        omega
      rcases Int.mul_eq_zero.mp hdiff with ha0 | hyz
      · exact False.elim (ha ha0)
      · omega

/-- A nonzero bilinear equation `(2 * d * y + u) * x + (v * y + w) = 0` (`d ≠ 0`) over `ℤ`
has at most `2 * |S| - 1` solutions `(x, y) ∈ S × S`. -/
theorem bilinear_roots_le_two_len_sub_one (S : List Int) (hNodup : S.Nodup) (hPos : 1 ≤ S.length)
    (d u v w : Int) (hd : d ≠ 0) :
    listSumNat (S.map (fun x => listSumNat (S.map (fun y =>
      if decide ((2 * d * y + u) * x + (v * y + w) = 0) then 1 else 0)))) ≤ 2 * S.length - 1 := by
  have hswap : ∀ (xs ys : List Int) (G : Int → Int → Nat),
      listSumNat (xs.map (fun x => listSumNat (ys.map (fun y => G x y)))) =
      listSumNat (ys.map (fun y => listSumNat (xs.map (fun x => G x y)))) := by
    intro xs ys G
    induction xs with
    | nil =>
      have hz : ∀ l : List Int, listSumNat (l.map (fun _ => 0)) = 0 := by
        intro l; rw [listSumNat_const]; simp
      simp [listSumNat, hz]
    | cons x xs ih =>
      simp only [List.map_cons, listSumNat, ih, ← listSumNat_add]
  rw [hswap]
  have hpoint : ∀ y ∈ S,
      listSumNat (S.map (fun x =>
        if decide (((2 * d) * y + u) * x + (v * y + w) = 0) then 1 else 0)) ≤
      1 + (if decide ((2 * d) * y + u = 0) then 1 else 0) * (S.length - 1) := by
    intro y _
    by_cases hdy : (2 * d) * y + u = 0
    · have hle : listSumNat (S.map (fun x =>
          if decide (((2 * d) * y + u) * x + (v * y + w) = 0) then 1 else 0)) ≤
          listSumNat (S.map (fun _ => 1)) :=
        listSumNat_le S _ _ (fun x _ => by split <;> omega)
      rw [listSumNat_const, Nat.mul_one] at hle
      have ht : (if decide ((2 * d) * y + u = 0) then 1 else 0) = 1 := by simp [hdy]
      rw [ht, Nat.one_mul]
      omega
    · have hlin := linear_roots_le_one S hNodup ((2 * d) * y + u) (v * y + w) hdy
      have hf : (if decide ((2 * d) * y + u = 0) then 1 else 0) = 0 := by simp [hdy]
      rw [hf, Nat.zero_mul, Nat.add_zero]
      exact hlin
  have hsum_le := listSumNat_le S _ _ hpoint
  rw [listSumNat_add, listSumNat_const, Nat.mul_one, listSumNat_mul_right] at hsum_le
  have h2d : 2 * d ≠ 0 := by intro h; apply hd; omega
  have hy_roots := linear_roots_le_one S hNodup (2 * d) u h2d
  have hmul : listSumNat (S.map (fun y => if decide ((2 * d) * y + u = 0) then 1 else 0)) * (S.length - 1) ≤
      1 * (S.length - 1) := Nat.mul_le_mul_right (S.length - 1) hy_roots
  omega

/-! ## 5. Vector-Level Bounds on `S^K`: Linear, Diagonal/Off-Diagonal Quadratic, & Rank-`≥ 2` Kernel -/

/-- **Off-Diagonal Linear Coupling Bound (`≤ 1` root in `S`)**:
If `v` is nonzero on `[0, K)` (`∃ a < K, v a ≠ 0`) and `S.Nodup`, then at most `|S|^{K - 1}`
vectors `α ∈ S^K` satisfy `⟨α, v⟩ = 0`. -/
theorem countVec_linear_zero_le (S : List Int) (hNodup : S.Nodup) (K : Nat) (v : Vec)
    (hv : ∃ a, a < K ∧ v a ≠ 0) :
    countVec S K (fun α => decide (ip K α v = 0)) ≤ S.length ^ (K - 1) := by
  obtain ⟨a, ha, hva⟩ := hv
  unfold countVec
  have h := sumOverVec_fiber_bound_1 S K a ha
    (fun α => if decide (ip K α v = 0) then 1 else 0) 1 ?_
  · simpa using h
  · intro α
    let rem := sumR K (fun i => if i = a then 0 else α i * v i)
    have hexpand : ∀ x : Int, ip K (updateAt α a x) v = v a * x + rem := by
      intro x
      unfold ip
      rw [sumR_extract_one K a ha]
      simp only [updateAt, ↓reduceIte]
      have hrest : sumR K (fun i => if i = a then 0 else (if i = a then x else α i) * v i) = rem := by
        apply sumR_congr
        intro i _
        by_cases hia : i = a <;> simp [hia]
      rw [hrest, Int.mul_comm x (v a)]
    have hmap : S.map (fun x => if decide (ip K (updateAt α a x) v = 0) then 1 else 0) =
        S.map (fun x => if decide (v a * x + rem = 0) then 1 else 0) :=
      List.map_congr_left (fun x _ => by rw [hexpand x])
    rw [hmap]
    exact linear_roots_le_one S hNodup (v a) rem hva

/-- **Diagonal Quadratic Root Bound (`D_{a,a} ≠ 0`, `≤ 2` roots in `S`)**:
For symmetric `D` with `a < K` and `D a a ≠ 0`, at most `2 * |S|^{K - 1}` vectors `α ∈ S^K`
satisfy `α^T D α = 0`. -/
theorem countVec_quad_diag_nonzero_le (S : List Int) (hNodup : S.Nodup) (K a : Nat)
    (D : Mat) (hSymm : IsSymm K D) (ha : a < K) (hDaa : D a a ≠ 0) :
    countVec S K (fun α => decide (quadForm K D α α = 0)) ≤ 2 * (S.length ^ (K - 1)) := by
  unfold countVec
  apply sumOverVec_fiber_bound_1 S K a ha _ 2
  intro α
  let B := 2 * sumR K (fun i => if i = a then 0 else D a i * α i)
  let C := sumR K (fun i => if i = a then 0 else α i *
      sumR K (fun j => if j = a then 0 else D i j * α j))
  have hexpand : ∀ x : Int, quadForm K D (updateAt α a x) (updateAt α a x) =
      D a a * (x * x) + B * x + C := by
    intro x
    let u := updateAt α a x
    unfold quadForm matVec
    rw [sumR_extract_one K a ha]
    have hrow_a : u a * sumR K (fun c => D a c * u c) =
        D a a * (x * x) + x * sumR K (fun i => if i = a then 0 else D a i * α i) := by
      have hua : u a = x := by simp [u, updateAt]
      rw [hua, sumR_extract_one K a ha]
      have hrest : sumR K (fun i => if i = a then 0 else D a i * u i) =
          sumR K (fun i => if i = a then 0 else D a i * α i) := by
        apply sumR_congr; intro i _; by_cases hia : i = a <;> simp [u, updateAt, hia]
      rw [hrest, hua, Int.mul_add]
      have : x * (D a a * x) = D a a * (x * x) := by
        rw [← Int.mul_assoc, Int.mul_comm x (D a a), Int.mul_assoc]
      rw [this]
    have hrows_other : sumR K (fun r => if r = a then 0 else u r * sumR K (fun c => D r c * u c)) =
        x * sumR K (fun i => if i = a then 0 else D a i * α i) + C := by
      have hsplit : ∀ r, r < K →
          (if r = a then 0 else u r * sumR K (fun c => D r c * u c)) =
          (if r = a then 0 else (D a r * α r) * x) +
          (if r = a then 0 else α r * sumR K (fun j => if j = a then 0 else D r j * α j)) := by
        intro r hr
        by_cases hra : r = a
        · simp [hra]
        · simp only [hra, ↓reduceIte]
          have hur : u r = α r := by simp [u, updateAt, hra]
          rw [hur, sumR_extract_one K a ha]
          have hua : u a = x := by simp [u, updateAt]
          have hrest : sumR K (fun j => if j = a then 0 else D r j * u j) =
              sumR K (fun j => if j = a then 0 else D r j * α j) := by
            apply sumR_congr; intro j _; by_cases hja : j = a <;> simp [u, updateAt, hja]
          rw [hua, hrest, hSymm r a hr ha, Int.mul_add]
          have : α r * (D a r * x) = (D a r * α r) * x := by
            rw [← Int.mul_assoc, Int.mul_comm (α r) (D a r)]
          rw [this]
      rw [sumR_congr K _ _ hsplit, sumR_add]
      have hlin : sumR K (fun r => if r = a then 0 else (D a r * α r) * x) =
          x * sumR K (fun i => if i = a then 0 else D a i * α i) := by
        have h1 : sumR K (fun r => if r = a then 0 else (D a r * α r) * x) =
            sumR K (fun r => (if r = a then 0 else D a r * α r) * x) :=
          sumR_congr K _ _ (fun r _ => by by_cases hra : r = a <;> simp [hra])
        rw [h1, sumR_mul_right, Int.mul_comm]
      rw [hlin]
    rw [hrow_a, hrows_other]
    have hB : B * x = 2 * (x * sumR K (fun i => if i = a then 0 else D a i * α i)) := by
      dsimp only [B]
      ac_rfl
    omega
  have hmap : S.map (fun x => if decide (quadForm K D (updateAt α a x) (updateAt α a x) = 0) then 1 else 0) =
      S.map (fun x => if decide (D a a * (x * x) + B * x + C = 0) then 1 else 0) :=
    List.map_congr_left (fun x _ => by rw [hexpand x])
  rw [hmap]
  exact quadratic_roots_le_two S hNodup (D a a) B C hDaa

/-- **Zero-Diagonal Off-Diagonal Quadratic Bound (`∀ c, D_{c,c} = 0`, `D_{a,b} ≠ 0`, `≤ 2|S| - 1` of `|S|^2`)**:
At most `(2 * |S| - 1) * |S|^{K - 2}` vectors `α ∈ S^K` satisfy `α^T D α = 0`. -/
theorem countVec_quad_offdiag_nonzero_le (S : List Int) (hNodup : S.Nodup) (hPos : 1 ≤ S.length)
    (K a b : Nat) (D : Mat) (hSymm : IsSymm K D)
    (ha : a < K) (hb : b < K) (hab : a ≠ b)
    (hDa : D a a = 0) (hDb : D b b = 0) (hDab : D a b ≠ 0) :
    countVec S K (fun α => decide (quadForm K D α α = 0)) ≤ (2 * S.length - 1) * (S.length ^ (K - 2)) := by
  unfold countVec
  apply sumOverVec_fiber_bound_2 S K a b ha hb hab _ (2 * S.length - 1)
  intro α
  let U := 2 * sumR K (fun i => if i = a ∨ i = b then 0 else D a i * α i)
  let V := 2 * sumR K (fun i => if i = a ∨ i = b then 0 else D b i * α i)
  let W := sumR K (fun i => if i = a ∨ i = b then 0 else α i *
      sumR K (fun j => if j = a ∨ j = b then 0 else D i j * α j))
  have hexpand : ∀ x y : Int,
      quadForm K D (updateAt (updateAt α a x) b y) (updateAt (updateAt α a x) b y) =
      (2 * D a b * y + U) * x + (V * y + W) := by
    intro x y
    let u := updateAt (updateAt α a x) b y
    have hua : u a = x := by simp [u, updateAt, hab]
    have hub : u b = y := by simp [u, updateAt]
    have huo : ∀ i, i ≠ a → i ≠ b → u i = α i := by
      intro i hia hib; simp [u, updateAt, hia, hib]
    unfold quadForm matVec
    rw [sumR_extract_two K a b ha hb hab]
    have hra : u a * sumR K (fun c => D a c * u c) =
        D a b * (x * y) + x * sumR K (fun i => if i = a ∨ i = b then 0 else D a i * α i) := by
      rw [hua, sumR_extract_two K a b ha hb hab, hDa, hua, hub]
      have hr1 : sumR K (fun i => if i = a ∨ i = b then 0 else D a i * u i) =
          sumR K (fun i => if i = a ∨ i = b then 0 else D a i * α i) := by
        apply sumR_congr; intro i _
        by_cases hia : i = a
        · simp [hia]
        · by_cases hib : i = b
          · simp [hib]
          · simp [hia, hib, huo i hia hib]
      rw [hr1, Int.zero_mul, Int.zero_add, Int.mul_add]
      have : x * (D a b * y) = D a b * (x * y) := by
        rw [← Int.mul_assoc, Int.mul_comm x (D a b), Int.mul_assoc]
      rw [this]
    have hrb : u b * sumR K (fun c => D b c * u c) =
        D a b * (x * y) + y * sumR K (fun i => if i = a ∨ i = b then 0 else D b i * α i) := by
      rw [hub, sumR_extract_two K a b ha hb hab, hDb, hua, hub, hSymm b a hb ha]
      have hr1 : sumR K (fun i => if i = a ∨ i = b then 0 else D b i * u i) =
          sumR K (fun i => if i = a ∨ i = b then 0 else D b i * α i) := by
        apply sumR_congr; intro i _
        by_cases hia : i = a
        · simp [hia]
        · by_cases hib : i = b
          · simp [hib]
          · simp [hia, hib, huo i hia hib]
      rw [hr1, Int.zero_mul, Int.add_zero, Int.mul_add]
      have : y * (D a b * x) = D a b * (x * y) := by ac_rfl
      rw [this]
    have hro : sumR K (fun r => if r = a ∨ r = b then 0 else u r * sumR K (fun c => D r c * u c)) =
        x * sumR K (fun i => if i = a ∨ i = b then 0 else D a i * α i) +
        y * sumR K (fun i => if i = a ∨ i = b then 0 else D b i * α i) + W := by
      have hsplit : ∀ r, r < K →
          (if r = a ∨ r = b then 0 else u r * sumR K (fun c => D r c * u c)) =
          ((if r = a ∨ r = b then 0 else D a r * α r) * x +
           (if r = a ∨ r = b then 0 else D b r * α r) * y) +
          (if r = a ∨ r = b then 0 else α r * sumR K (fun j => if j = a ∨ j = b then 0 else D r j * α j)) := by
        intro r hr
        by_cases hrab : r = a ∨ r = b
        · simp [hrab]
        · have hra' : r ≠ a := fun h => hrab (Or.inl h)
          have hrb' : r ≠ b := fun h => hrab (Or.inr h)
          simp only [hrab, ↓reduceIte]
          rw [huo r hra' hrb', sumR_extract_two K a b ha hb hab, hua, hub,
              hSymm r a hr ha, hSymm r b hr hb]
          have hr1 : sumR K (fun j => if j = a ∨ j = b then 0 else D r j * u j) =
              sumR K (fun j => if j = a ∨ j = b then 0 else D r j * α j) := by
            apply sumR_congr; intro j _
            by_cases hja : j = a
            · simp [hja]
            · by_cases hjb : j = b
              · simp [hjb]
              · simp [hja, hjb, huo j hja hjb]
          rw [hr1, Int.mul_add, Int.mul_add]
          have e1 : α r * (D a r * x) = (D a r * α r) * x := by
            rw [← Int.mul_assoc, Int.mul_comm (α r) (D a r)]
          have e2 : α r * (D b r * y) = (D b r * α r) * y := by
            rw [← Int.mul_assoc, Int.mul_comm (α r) (D b r)]
          rw [e1, e2]
      rw [sumR_congr K _ _ hsplit, sumR_add, sumR_add, sumR_mul_right, sumR_mul_right]
      rw [Int.mul_comm _ x, Int.mul_comm _ y]
    rw [hra, hrb, hro]
    dsimp only [U, V]
    have eU : (2 * D a b * y + 2 * sumR K (fun i => if i = a ∨ i = b then 0 else D a i * α i)) * x =
        2 * (D a b * (x * y)) + 2 * (x * sumR K (fun i => if i = a ∨ i = b then 0 else D a i * α i)) := by
      rw [Int.add_mul]
      have p1 : 2 * D a b * y * x = 2 * (D a b * (x * y)) := by
        simp only [Int.mul_assoc, Int.mul_comm y x]
      have p2 : 2 * sumR K (fun i => if i = a ∨ i = b then 0 else D a i * α i) * x =
          2 * (x * sumR K (fun i => if i = a ∨ i = b then 0 else D a i * α i)) := by
        rw [Int.mul_assoc, Int.mul_comm _ x]
      rw [p1, p2]
    have eV : 2 * sumR K (fun i => if i = a ∨ i = b then 0 else D b i * α i) * y =
        2 * (y * sumR K (fun i => if i = a ∨ i = b then 0 else D b i * α i)) := by
      rw [Int.mul_assoc, Int.mul_comm _ y]
    rw [eU, eV]
    omega
  have hmap : S.map (fun x => listSumNat (S.map (fun y =>
      if decide (quadForm K D (updateAt (updateAt α a x) b y) (updateAt (updateAt α a x) b y) = 0) then 1 else 0))) =
      S.map (fun x => listSumNat (S.map (fun y =>
      if decide ((2 * D a b * y + U) * x + (V * y + W) = 0) then 1 else 0))) :=
    List.map_congr_left (fun x _ => by
      congr 1
      exact List.map_congr_left (fun y _ => by rw [hexpand x y]))
  rw [hmap]
  exact bilinear_roots_le_two_len_sub_one S hNodup hPos (D a b) U V W hDab

/-- **Unified 1-Column Symmetric Quadratic Root Bound**:
For EVERY symmetric nonzero `D` on `[0, K)` (`S.Nodup`), at most `2 * |S|^{K - 1}` vectors
`α ∈ S^K` satisfy `α^T D α = 0`. -/
theorem countVec_quad_symm_nonzero_le (S : List Int) (hNodup : S.Nodup) (K : Nat) (D : Mat)
    (hSymm : IsSymm K D) (hNz : IsNonzeroMat K D) :
    countVec S K (fun α => decide (quadForm K D α α = 0)) ≤ 2 * (S.length ^ (K - 1)) := by
  by_cases hS0 : S.length = 0
  · obtain ⟨a, ha, _, _, _⟩ := hNz
    have hk1 : 1 ≤ K := by omega
    unfold countVec
    cases K with
    | zero => omega
    | succ k =>
      cases S with
      | nil => simp [sumOverVec, listSumNat]
      | cons _ _ => simp at hS0
  · have hPos : 1 ≤ S.length := by omega
    by_cases hdiag : ∃ a, a < K ∧ D a a ≠ 0
    · obtain ⟨a, ha, hDaa⟩ := hdiag
      exact countVec_quad_diag_nonzero_le S hNodup K a D hSymm ha hDaa
    · obtain ⟨a, ha, b, hb, hDab⟩ := hNz
      have hall0 : ∀ c, c < K → D c c = 0 := by
        intro c hc
        by_cases h : D c c = 0
        · exact h
        · exact False.elim (hdiag ⟨c, hc, h⟩)
      have hab : a ≠ b := by
        intro heq; subst heq; exact hDab (hall0 a ha)
      have hk2 : 2 ≤ K := by omega
      have hoff := countVec_quad_offdiag_nonzero_le S hNodup hPos K a b D hSymm ha hb hab
        (hall0 a ha) (hall0 b hb) hDab
      calc countVec S K (fun α => decide (quadForm K D α α = 0))
          ≤ (2 * S.length - 1) * (S.length ^ (K - 2)) := hoff
        _ ≤ (2 * S.length) * (S.length ^ (K - 2)) := Nat.mul_le_mul_right _ (Nat.sub_le _ _)
        _ = 2 * (S.length ^ (K - 2) * S.length) := by ac_rfl
        _ = 2 * (S.length ^ (K - 1)) := by
          rw [← Nat.pow_succ]
          have : (K - 2).succ = K - 1 := by omega
          rw [this]

/-- **Rank-`≥ 2` Kernel Bound via Cramer's `2 × 2` Minor Elimination over `ℤ`**:
When `D` has a nonzero `2 × 2` minor (`HasNonzero2x2Minor K D`) and `S.Nodup`, at most
`|S|^{K - 2}` vectors `α ∈ S^K` satisfy `∀ r < K, (D α)_r = 0`. -/
theorem countVec_kernel_minor2_le (S : List Int) (hNodup : S.Nodup) (K : Nat) (D : Mat)
    (hMinor : HasNonzero2x2Minor K D) :
    countVec S K (fun α => allRangeBool K (fun r => decide (matVec K D α r = 0))) ≤
      S.length ^ (K - 2) := by
  obtain ⟨r1, r2, c1, c2, hr1, hr2, hc1, hc2, hdet⟩ := hMinor
  have hc12 : c1 ≠ c2 := by
    intro heq; subst heq
    have : D r1 c1 * D r2 c1 - D r1 c1 * D r2 c1 = 0 := by omega
    exact hdet this
  unfold countVec
  have h := sumOverVec_fiber_bound_2 S K c1 c2 hc1 hc2 hc12
    (fun α => if allRangeBool K (fun r => decide (matVec K D α r = 0)) then 1 else 0) 1 ?_
  · simpa using h
  · intro α
    -- Helper: `allRangeBool K p = true` implies `p r = true` for every `r < K`
    have hall_get : ∀ (n r : Nat) (p : Nat → Bool), r < n → allRangeBool n p = true → p r = true := by
      intro n
      induction n with
      | zero => intro r _ hr; omega
      | succ n ihn =>
        intro r p hr hall
        simp only [allRangeBool, Bool.and_eq_true] at hall
        by_cases hrn : r = n
        · subst hrn; exact hall.2
        · exact ihn r p (by omega) hall.1
    let R1 := sumR K (fun j => if j = c1 ∨ j = c2 then 0 else D r1 j * α j)
    let R2 := sumR K (fun j => if j = c1 ∨ j = c2 then 0 else D r2 j * α j)
    let det := D r1 c1 * D r2 c2 - D r1 c2 * D r2 c1
    -- For any `(x, y)` making `matVec r1 = 0` and `matVec r2 = 0`:
    -- `det * x + (D r2 c2 * R1 - D r1 c2 * R2) = 0` and `det * y + (D r1 c1 * R2 - D r2 c1 * R1) = 0`!
    have hcramer : ∀ x y : Int,
        allRangeBool K (fun r => decide (matVec K D (updateAt (updateAt α c1 x) c2 y) r = 0)) = true →
        det * x + (D r2 c2 * R1 - D r1 c2 * R2) = 0 ∧
        det * y + (D r1 c1 * R2 - D r2 c1 * R1) = 0 := by
      intro x y hall
      let u := updateAt (updateAt α c1 x) c2 y
      have h1 : matVec K D u r1 = 0 :=
        of_decide_eq_true (hall_get K r1 _ hr1 hall)
      have h2 : matVec K D u r2 = 0 :=
        of_decide_eq_true (hall_get K r2 _ hr2 hall)
      have hexp1 : matVec K D u r1 = D r1 c1 * x + D r1 c2 * y + R1 := by
        unfold matVec
        rw [sumR_extract_two K c1 c2 hc1 hc2 hc12]
        have hu1 : u c1 = x := by simp [u, updateAt, hc12]
        have hu2 : u c2 = y := by simp [u, updateAt]
        have hur : sumR K (fun j => if j = c1 ∨ j = c2 then 0 else D r1 j * u j) = R1 := by
          apply sumR_congr; intro j _
          by_cases hj1 : j = c1
          · simp [hj1]
          · by_cases hj2 : j = c2
            · simp [hj2]
            · simp [u, updateAt, hj1, hj2]
        rw [hu1, hu2, hur]
      have hexp2 : matVec K D u r2 = D r2 c1 * x + D r2 c2 * y + R2 := by
        unfold matVec
        rw [sumR_extract_two K c1 c2 hc1 hc2 hc12]
        have hu1 : u c1 = x := by simp [u, updateAt, hc12]
        have hu2 : u c2 = y := by simp [u, updateAt]
        have hur : sumR K (fun j => if j = c1 ∨ j = c2 then 0 else D r2 j * u j) = R2 := by
          apply sumR_congr; intro j _
          by_cases hj1 : j = c1
          · simp [hj1]
          · by_cases hj2 : j = c2
            · simp [hj2]
            · simp [u, updateAt, hj1, hj2]
        rw [hu1, hu2, hur]
      rw [hexp1] at h1
      rw [hexp2] at h2
      dsimp only [det]
      constructor
      · have eid : D r2 c2 * (D r1 c1 * x + D r1 c2 * y + R1) -
            D r1 c2 * (D r2 c1 * x + D r2 c2 * y + R2) =
            (D r1 c1 * D r2 c2 - D r1 c2 * D r2 c1) * x + (D r2 c2 * R1 - D r1 c2 * R2) := by
          rw [Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add, Int.sub_mul]
          have cA : D r2 c2 * (D r1 c1 * x) = D r1 c1 * D r2 c2 * x := by ac_rfl
          have cB : D r2 c2 * (D r1 c2 * y) = D r1 c2 * (D r2 c2 * y) := by ac_rfl
          have cC : D r1 c2 * (D r2 c1 * x) = D r1 c2 * D r2 c1 * x := by ac_rfl
          rw [cA, cB, cC]
          omega
        have h0 : D r2 c2 * (D r1 c1 * x + D r1 c2 * y + R1) -
            D r1 c2 * (D r2 c1 * x + D r2 c2 * y + R2) = 0 := by rw [h1, h2]; simp
        omega
      · have eid : D r1 c1 * (D r2 c1 * x + D r2 c2 * y + R2) -
            D r2 c1 * (D r1 c1 * x + D r1 c2 * y + R1) =
            (D r1 c1 * D r2 c2 - D r1 c2 * D r2 c1) * y + (D r1 c1 * R2 - D r2 c1 * R1) := by
          rw [Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add, Int.sub_mul]
          have cA : D r1 c1 * (D r2 c1 * x) = D r2 c1 * (D r1 c1 * x) := by ac_rfl
          have cB : D r1 c1 * (D r2 c2 * y) = D r1 c1 * D r2 c2 * y := by ac_rfl
          have cC : D r2 c1 * (D r1 c2 * y) = D r1 c2 * D r2 c1 * y := by ac_rfl
          rw [cA, cB, cC]
          omega
        have h0 : D r1 c1 * (D r2 c1 * x + D r2 c2 * y + R2) -
            D r2 c1 * (D r1 c1 * x + D r1 c2 * y + R1) = 0 := by rw [h1, h2]; simp
        omega
    -- Bound inner sum over `y`, then outer sum over `x`
    have hpt : ∀ x ∈ S,
        listSumNat (S.map (fun y =>
          if allRangeBool K (fun r => decide (matVec K D (updateAt (updateAt α c1 x) c2 y) r = 0)) then 1 else 0)) ≤
        (if decide (det * x + (D r2 c2 * R1 - D r1 c2 * R2) = 0) then 1 else 0) := by
      intro x _
      by_cases hx : det * x + (D r2 c2 * R1 - D r1 c2 * R2) = 0
      · simp only [hx, decide_true, ↓reduceIte]
        have hy_le : listSumNat (S.map (fun y =>
            if allRangeBool K (fun r => decide (matVec K D (updateAt (updateAt α c1 x) c2 y) r = 0)) then 1 else 0)) ≤
            listSumNat (S.map (fun y =>
            if decide (det * y + (D r1 c1 * R2 - D r2 c1 * R1) = 0) then 1 else 0)) := by
          apply listSumNat_le
          intro y _
          by_cases hcond : allRangeBool K (fun r => decide (matVec K D (updateAt (updateAt α c1 x) c2 y) r = 0)) = true
          · have hcy := (hcramer x y hcond).2
            simp [hcond, hcy]
          · simp [hcond]
        exact Nat.le_trans hy_le (linear_roots_le_one S hNodup det _ hdet)
      · simp only [hx, decide_false]
        have hzero : listSumNat (S.map (fun y =>
            if allRangeBool K (fun r => decide (matVec K D (updateAt (updateAt α c1 x) c2 y) r = 0)) then 1 else 0)) ≤
            listSumNat (S.map (fun _ => 0)) := by
          apply listSumNat_le
          intro y _
          by_cases hcond : allRangeBool K (fun r => decide (matVec K D (updateAt (updateAt α c1 x) c2 y) r = 0)) = true
          · exact False.elim (hx (hcramer x y hcond).1)
          · simp [hcond]
        rw [listSumNat_const, Nat.mul_zero] at hzero
        exact hzero
    exact Nat.le_trans (listSumNat_le S _ _ hpt) (linear_roots_le_one S hNodup det _ hdet)

/-! ## 6. Matrix Induction Across `τ` Columns & Theorem 2.1 -/

private theorem allRangeBool_get : ∀ (n i : Nat) (p : Nat → Bool),
    i < n → allRangeBool n p = true → p i = true
  | 0, _, _, hi, _ => by omega
  | n + 1, i, p, hi, h => by
    simp only [allRangeBool, Bool.and_eq_true] at h
    by_cases hin : i = n
    · subst hin; exact h.2
    · exact allRangeBool_get n i p (by omega) h.1

private theorem sumOverMat_le (S : List Int) (K : Nat) :
    ∀ (tau : Nat) (_F _G : (Nat → Vec) → Nat),
    (∀ M, _F M ≤ _G M) → sumOverMat S K tau _F ≤ sumOverMat S K tau _G
  | 0, _, _, h => h _
  | t + 1, _, _, h =>
    sumOverVec_le S K _ _ (fun col => sumOverMat_le S K t _ _ (fun M => h (updateCol M t col)))

private theorem sumOverMat_prod_pred (S : List Int) (K : Nat) (P : Vec → Bool) :
    ∀ (tau : Nat),
    sumOverMat S K tau (fun M => if allRangeBool tau (fun j => P (M j)) then 1 else 0) =
      (countVec S K P) ^ tau
  | 0 => by simp [sumOverMat, allRangeBool]
  | t + 1 => by
    simp only [sumOverMat]
    have hstep : ∀ col : Vec,
        sumOverMat S K t (fun M =>
          if allRangeBool (t + 1) (fun j => P (updateCol M t col j)) then 1 else 0) =
        (if P col then 1 else 0) * ((countVec S K P) ^ t) := by
      intro col
      have hcongr : ∀ M : Nat → Vec,
          allRangeBool (t + 1) (fun j => P (updateCol M t col j)) =
          (allRangeBool t (fun j => P (M j)) && P col) := by
        intro M
        simp only [allRangeBool]
        have hprefix : allRangeBool t (fun j => P (updateCol M t col j)) =
            allRangeBool t (fun j => P (M j)) := by
          have haux : ∀ m, m ≤ t →
              allRangeBool m (fun j => P (updateCol M t col j)) = allRangeBool m (fun j => P (M j)) := by
            intro m hm
            induction m with
            | zero => rfl
            | succ m ihm =>
              simp only [allRangeBool, ihm (by omega)]
              have hmt : m ≠ t := by omega
              simp [updateCol, hmt]
          exact haux t (Nat.le_refl t)
        rw [hprefix]
        simp [updateCol]
      by_cases hp : P col = true
      · have heq : sumOverMat S K t (fun M =>
            if allRangeBool (t + 1) (fun j => P (updateCol M t col j)) then 1 else 0) =
            sumOverMat S K t (fun M => if allRangeBool t (fun j => P (M j)) then 1 else 0) := by
          have h0 := sumOverMat_le S K t
          -- exact equality by funext
          congr; funext M; rw [hcongr M, hp, Bool.and_true]
        rw [heq, sumOverMat_prod_pred S K P t]
        simp [hp]
      · have heq : sumOverMat S K t (fun M =>
            if allRangeBool (t + 1) (fun j => P (updateCol M t col j)) then 1 else 0) =
            sumOverMat S K t (fun _ => 0) := by
          congr; funext M; rw [hcongr M]
          cases hpc : P col
          · simp
          · exact False.elim (hp hpc)
        have hzero_mat : ∀ m, sumOverMat S K m (fun _ => 0) = 0 := by
          intro m
          induction m with
          | zero => rfl
          | succ m ihm => simp [sumOverMat, ihm, sumOverVec_const]
        rw [heq, hzero_mat]
        simp [hp]
    rw [sumOverVec_congr S K _ _ hstep, sumOverVec_mul_right]
    unfold countVec
    rw [Nat.pow_succ, Nat.mul_comm]

/-- **Theorem 2.1 Case A (Rank 1 — All `2 × 2` Minors Zero)**:
When every `2 × 2` minor of symmetric nonzero `D` vanishes, `α^T D α = 0 ↔ (D α)_p = 0` for
a pivot `p < K` with `D_{p,p} ≠ 0`, so `countGramZero S K tau D ≤ |S|^{(K - 1) * tau}`! -/
theorem countGramZero_rank1_le (S : List Int) (hNodup : S.Nodup) (K tau : Nat) (D : Mat)
    (hSymm : IsSymm K D) (hNz : IsNonzeroMat K D) (hNoMinor : ¬ HasNonzero2x2Minor K D) :
    countGramZero S K tau D ≤ S.length ^ ((K - 1) * tau) := by
  have hall_minors : ∀ r1 r2 c1 c2, r1 < K → r2 < K → c1 < K → c2 < K →
      D r1 c1 * D r2 c2 = D r1 c2 * D r2 c1 := by
    intro r1 r2 c1 c2 hr1 hr2 hc1 hc2
    by_cases h : D r1 c1 * D r2 c2 - D r1 c2 * D r2 c1 = 0
    · omega
    · exact False.elim (hNoMinor ⟨r1, r2, c1, c2, hr1, hr2, hc1, hc2, h⟩)
  obtain ⟨p, hp, q, hq, hDpq⟩ := hNz
  have hDpp : D p p ≠ 0 := by
    intro h0
    have hm := hall_minors p q p q hp hq hp hq
    rw [h0, Int.zero_mul, hSymm q p hq hp] at hm
    rcases Int.mul_eq_zero.mp hm.symm with h1 | h2 <;> exact hDpq (by assumption)
  -- `D_{p,p} * (α^T D α) = ((D α)_p)^2`!
  have hquad_iff : ∀ α : Vec, quadForm K D α α = 0 → matVec K D α p = 0 := by
    intro α hq0
    have hid : D p p * quadForm K D α α = matVec K D α p * matVec K D α p := by
      unfold quadForm matVec
      rw [← sumR_mul_left]
      have h1 : sumR K (fun r => D p p * (α r * sumR K (fun c => D r c * α c))) =
          sumR K (fun r => (D p r * α r) * sumR K (fun c => D p c * α c)) := by
        apply sumR_congr
        intro r hr
        have hinner : D p p * sumR K (fun c => D r c * α c) =
            D p r * sumR K (fun c => D p c * α c) := by
          rw [← sumR_mul_left, ← sumR_mul_left]
          apply sumR_congr
          intro c hc
          have hm := hall_minors p r p c hp hr hp hc
          rw [hSymm r p hr hp] at hm
          calc D p p * (D r c * α c) = (D p p * D r c) * α c := (Int.mul_assoc _ _ _).symm
            _ = (D p c * D p r) * α c := by rw [hm]
            _ = D p r * (D p c * α c) := by ac_rfl
        calc D p p * (α r * sumR K (fun c => D r c * α c))
            = α r * (D p p * sumR K (fun c => D r c * α c)) := Int.mul_left_comm _ _ _
          _ = α r * (D p r * sumR K (fun c => D p c * α c)) := by rw [hinner]
          _ = (D p r * α r) * sumR K (fun c => D p c * α c) := by ac_rfl
      rw [h1, ← sumR_mul_right]
    rw [hq0, Int.mul_zero] at hid
    exact (Int.mul_eq_zero.mp hid.symm).elim id id
  -- Every column `j < tau` must satisfy `matVec K D (Alpha j) p = 0`, which is a nonzero linear form!
  have hle_prod : countGramZero S K tau D ≤
      sumOverMat S K tau (fun M =>
        if allRangeBool tau (fun j => decide (ip K (M j) (fun c => D p c) = 0)) then 1 else 0) := by
    unfold countGramZero
    apply sumOverMat_le
    intro M
    by_cases hg : gramZeroBool K tau D M = true
    · have hall : allRangeBool tau (fun j => decide (ip K (M j) (fun c => D p c) = 0)) = true := by
        have haux : ∀ m, m ≤ tau →
            allRangeBool m (fun j => decide (ip K (M j) (fun c => D p c) = 0)) = true := by
          intro m hm
          induction m with
          | zero => rfl
          | succ m ihm =>
            simp only [allRangeBool, Bool.and_eq_true, decide_eq_true_eq]
            refine ⟨ihm (by omega), ?_⟩
            unfold gramZeroBool at hg
            have hrow := allRangeBool_get tau m _ (by omega) hg
            have hdiag := of_decide_eq_true (allRangeBool_get tau m _ (by omega) hrow)
            have hm0 := hquad_iff (M m) hdiag
            unfold matVec at hm0
            unfold ip
            rw [← hm0]
            exact sumR_congr K _ _ (fun c _ => Int.mul_comm _ _)
        exact haux tau (Nat.le_refl tau)
      simp [hg, hall]
    · simp [hg]
  have hprod_eq := sumOverMat_prod_pred S K (fun v => decide (ip K v (fun c => D p c) = 0)) tau
  rw [hprod_eq] at hle_prod
  have hlin := countVec_linear_zero_le S hNodup K (fun c => D p c) ⟨p, hp, hDpp⟩
  calc countGramZero S K tau D
      ≤ (countVec S K (fun α => decide (ip K α (fun c => D p c) = 0))) ^ tau := hle_prod
    _ ≤ (S.length ^ (K - 1)) ^ tau := Nat.pow_le_pow_left hlin tau
    _ = S.length ^ ((K - 1) * tau) := (Nat.pow_mul _ _ _).symm

/-- **Theorem 2.1 Case B (Rank `≥ 2` — Nonzero `2 × 2` Minor)**:
Off-diagonal linear coupling `(Alpha^T D Alpha)_{j, t} = ⟨Alpha_j, D Alpha_t⟩ = 0` yields the
exact recurrence `(m - 1) * N(tau) ≤ (m - 1) * m^{(K - 2) * tau} + 2 * m^{(K - 2) * tau + 1} * (m^tau - 1)`! -/
theorem countGramZero_rank2_nat_bound (S : List Int) (hNodup : S.Nodup) (hLen : 2 ≤ S.length)
    (K : Nat) (D : Mat) (hSymm : IsSymm K D) (hMinor : HasNonzero2x2Minor K D) :
    ∀ (tau : Nat),
      (S.length - 1) * countGramZero S K tau D ≤
        (S.length - 1) * (S.length ^ ((K - 2) * tau)) +
        2 * (S.length ^ ((K - 2) * tau + 1)) * (S.length ^ tau - 1) := by
  have hNz : IsNonzeroMat K D := by
    obtain ⟨r1, r2, c1, c2, hr1, _, hc1, hc2, hdet⟩ := hMinor
    by_cases h11 : D r1 c1 ≠ 0
    · exact ⟨r1, hr1, c1, hc1, h11⟩
    · have h12 : D r1 c2 ≠ 0 := by
        intro h0
        have h11' : D r1 c1 = 0 := by
          by_cases h : D r1 c1 = 0
          · exact h
          · exact False.elim (h11 h)
        rw [h11', h0] at hdet; simp at hdet
      exact ⟨r1, hr1, c2, hc2, h12⟩
  have hk2 : 2 ≤ K := by
    obtain ⟨r1, r2, c1, c2, hr1, hr2, _, _, hdet⟩ := hMinor
    have hr12 : r1 ≠ r2 := by
      intro h; subst h
      rw [Int.mul_comm (D r1 c1) (D r1 c2)] at hdet
      omega
    omega
  intro tau
  induction tau with
  | zero =>
    have hN0 : countGramZero S K 0 D = 1 := rfl
    rw [hN0]
    simp
  | succ t ih =>
    -- Establish 1-step recurrence: `N(t + 1) ≤ m^{K - 2} * N(t) + 2 * m^{(K - 1) * (t + 1)}`
    let m := S.length
    have hrec : countGramZero S K (t + 1) D ≤
        m ^ (K - 2) * countGramZero S K t D + 2 * (m ^ (K - 1)) ^ (t + 1) := by
      unfold countGramZero
      simp only [sumOverMat]
      -- Pointwise bound over `col ∈ S^K`
      have hcol : ∀ col : Vec,
          sumOverMat S K t (fun M => if gramZeroBool K (t + 1) D (updateCol M t col) then 1 else 0) ≤
          (if allRangeBool K (fun r => decide (matVec K D col r = 0)) then 1 else 0) * countGramZero S K t D +
          (if decide (quadForm K D col col = 0) then 1 else 0) * (m ^ (K - 1)) ^ t := by
        intro col
        by_cases hker : allRangeBool K (fun r => decide (matVec K D col r = 0)) = true
        · -- `D col = 0`: every `gramZeroBool K (t + 1)` implies `gramZeroBool K t` on `M`
          have hsub : sumOverMat S K t (fun M => if gramZeroBool K (t + 1) D (updateCol M t col) then 1 else 0) ≤
              countGramZero S K t D := by
            unfold countGramZero
            apply sumOverMat_le
            intro M
            by_cases hg1 : gramZeroBool K (t + 1) D (updateCol M t col) = true
            · have hg0 : gramZeroBool K t D M = true := by
                unfold gramZeroBool at hg1 ⊢
                simp only [allRangeBool, Bool.and_eq_true] at hg1
                have haux : ∀ a, a ≤ t →
                    allRangeBool a (fun i => allRangeBool (t + 1) (fun j =>
                      decide (quadForm K D (updateCol M t col i) (updateCol M t col j) = 0))) = true →
                    allRangeBool a (fun i => allRangeBool t (fun j =>
                      decide (quadForm K D (M i) (M j) = 0))) = true := by
                  intro a ha
                  induction a with
                  | zero => intro _; rfl
                  | succ a iha =>
                    intro hga
                    simp only [allRangeBool, Bool.and_eq_true] at hga ⊢
                    refine ⟨iha (by omega) hga.1, ?_⟩
                    have hrow := hga.2.1
                    have hat : a ≠ t := by omega
                    have haux2 : ∀ b, b ≤ t →
                        allRangeBool b (fun j =>
                          decide (quadForm K D (updateCol M t col a) (updateCol M t col j) = 0)) = true →
                        allRangeBool b (fun j =>
                          decide (quadForm K D (M a) (M j) = 0)) = true := by
                      intro b hb
                      induction b with
                      | zero => intro _; rfl
                      | succ b ihb =>
                        intro hgb
                        simp only [allRangeBool, Bool.and_eq_true] at hgb ⊢
                        have hbt : b ≠ t := by omega
                        refine ⟨ihb (by omega) hgb.1, ?_⟩
                        simpa [updateCol, hat, hbt] using hgb.2
                    exact haux2 t (Nat.le_refl t) hrow
                exact haux t (Nat.le_refl t) hg1.1
              simp [hg1, hg0]
            · simp [hg1]
          simp only [hker, ↓reduceIte, Nat.one_mul]
          omega
        · -- `D col ≠ 0`: pick `r0 < K` with `matVec K D col r0 ≠ 0`
          simp only [hker, Bool.false_eq_true, ↓reduceIte, Nat.zero_mul, Nat.zero_add]
          have hnz_v : ∃ r, r < K ∧ matVec K D col r ≠ 0 := by
            have hnot : ∀ n, allRangeBool n (fun r => decide (matVec K D col r = 0)) ≠ true →
                ∃ r, r < n ∧ matVec K D col r ≠ 0 := by
              intro n
              induction n with
              | zero => intro h; exact False.elim (h rfl)
              | succ n ihn =>
                intro h
                by_cases hn : decide (matVec K D col n = 0) = true
                · obtain ⟨r, hr, hne⟩ := ihn (fun h1 => h (by simp [allRangeBool, h1, hn]))
                  exact ⟨r, by omega, hne⟩
                · exact ⟨n, by omega, fun hz => hn (decide_eq_true hz)⟩
            exact hnot K hker
          by_cases hq0 : quadForm K D col col = 0
          · simp only [hq0, decide_true, ↓reduceIte, Nat.one_mul]
            have hsub : sumOverMat S K t (fun M => if gramZeroBool K (t + 1) D (updateCol M t col) then 1 else 0) ≤
                sumOverMat S K t (fun M =>
                  if allRangeBool t (fun j => decide (ip K (M j) (matVec K D col) = 0)) then 1 else 0) := by
              apply sumOverMat_le
              intro M
              by_cases hg1 : gramZeroBool K (t + 1) D (updateCol M t col) = true
              · have hall_j : allRangeBool t (fun j => decide (ip K (M j) (matVec K D col) = 0)) = true := by
                  unfold gramZeroBool at hg1
                  simp only [allRangeBool, Bool.and_eq_true] at hg1
                  have haux : ∀ b, b ≤ t →
                      allRangeBool b (fun j => decide (ip K (M j) (matVec K D col) = 0)) = true := by
                    intro b hb
                    induction b with
                    | zero => rfl
                    | succ b ihb =>
                      simp only [allRangeBool, Bool.and_eq_true, decide_eq_true_eq]
                      refine ⟨ihb (by omega), ?_⟩
                      have hbt : b ≠ t := by omega
                      have hrow := allRangeBool_get t b _ (by omega) hg1.1
                      simp only [Bool.and_eq_true] at hrow
                      have hval := of_decide_eq_true hrow.2
                      simpa [updateCol, hbt, quadForm_eq_ip_matVec] using hval
                  exact haux t (Nat.le_refl t)
                simp [hg1, hall_j]
              · simp [hg1]
            have hprod_eq := sumOverMat_prod_pred S K (fun v => decide (ip K v (matVec K D col) = 0)) t
            rw [hprod_eq] at hsub
            have hlin := countVec_linear_zero_le S hNodup K (matVec K D col) hnz_v
            exact Nat.le_trans hsub (Nat.pow_le_pow_left hlin t)
          · have hzero_all : ∀ M : Nat → Vec,
                gramZeroBool K (t + 1) D (updateCol M t col) = false := by
              intro M
              by_cases hg1 : gramZeroBool K (t + 1) D (updateCol M t col) = true
              · unfold gramZeroBool at hg1
                simp only [allRangeBool, Bool.and_eq_true] at hg1
                have htt := of_decide_eq_true hg1.2.2
                simp only [updateCol, ↓reduceIte] at htt
                exact False.elim (hq0 htt)
              · cases h : gramZeroBool K (t + 1) D (updateCol M t col)
                · rfl
                · exact False.elim (hg1 h)
            have hzero_mat : ∀ n, sumOverMat S K n (fun _ => 0) = 0 := by
              intro n; induction n with | zero => rfl | succ n ihn => simp [sumOverMat, ihn, sumOverVec_const]
            have heq : sumOverMat S K t (fun M => if gramZeroBool K (t + 1) D (updateCol M t col) then 1 else 0) =
                sumOverMat S K t (fun _ => 0) := by
              congr; funext M; simp [hzero_all M]
            rw [heq, hzero_mat]
            exact Nat.zero_le _
      have hsum := sumOverVec_le S K _ _ hcol
      rw [sumOverVec_add, sumOverVec_mul_right, sumOverVec_mul_right] at hsum
      have hker_bnd := countVec_kernel_minor2_le S hNodup K D hMinor
      have hquad_bnd := countVec_quad_symm_nonzero_le S hNodup K D hSymm hNz
      unfold countVec at hker_bnd hquad_bnd
      calc sumOverVec S K (fun col =>
              sumOverMat S K t (fun M => if gramZeroBool K (t + 1) D (updateCol M t col) then 1 else 0))
          ≤ sumOverVec S K (fun α => if allRangeBool K (fun r => decide (matVec K D α r = 0)) then 1 else 0) *
              countGramZero S K t D +
            sumOverVec S K (fun α => if decide (quadForm K D α α = 0) then 1 else 0) * (m ^ (K - 1)) ^ t := hsum
        _ ≤ m ^ (K - 2) * countGramZero S K t D + (2 * m ^ (K - 1)) * (m ^ (K - 1)) ^ t :=
            Nat.add_le_add (Nat.mul_le_mul_right _ hker_bnd) (Nat.mul_le_mul_right _ hquad_bnd)
        _ = m ^ (K - 2) * countGramZero S K t D + 2 * (m ^ (K - 1)) ^ (t + 1) := by
            rw [Nat.pow_succ]; ac_rfl
    -- Now combine `hrec` with `ih`!
    dsimp only [m] at hrec
    let m := S.length
    have hm1 : 1 ≤ m := by omega
    have hmt1 : 1 ≤ m ^ t := Nat.pow_pos (by omega)
    have hmul_rec : (m - 1) * countGramZero S K (t + 1) D ≤
        m ^ (K - 2) * ((m - 1) * countGramZero S K t D) + (m - 1) * (2 * (m ^ (K - 1)) ^ (t + 1)) := by
      calc (m - 1) * countGramZero S K (t + 1) D
          ≤ (m - 1) * (m ^ (K - 2) * countGramZero S K t D + 2 * (m ^ (K - 1)) ^ (t + 1)) :=
            Nat.mul_le_mul_left (m - 1) hrec
        _ = m ^ (K - 2) * ((m - 1) * countGramZero S K t D) + (m - 1) * (2 * (m ^ (K - 1)) ^ (t + 1)) := by
            rw [Nat.mul_add]; congr 1; ac_rfl
    have hstep2 : m ^ (K - 2) * ((m - 1) * countGramZero S K t D) ≤
        m ^ (K - 2) * ((m - 1) * m ^ ((K - 2) * t) + 2 * m ^ ((K - 2) * t + 1) * (m ^ t - 1)) :=
      Nat.mul_le_mul_left (m ^ (K - 2)) ih
    have hp1 : m ^ (K - 2) * ((m - 1) * m ^ ((K - 2) * t)) =
        (m - 1) * m ^ ((K - 2) * (t + 1)) := by
      rw [Nat.mul_succ, Nat.pow_add]; ac_rfl
    have hp2 : m ^ (K - 2) * (2 * m ^ ((K - 2) * t + 1) * (m ^ t - 1)) =
        2 * m ^ ((K - 2) * (t + 1) + 1) * (m ^ t - 1) := by
      have he : (K - 2) + ((K - 2) * t + 1) = (K - 2) * (t + 1) + 1 := by rw [Nat.mul_succ]; omega
      calc m ^ (K - 2) * (2 * m ^ ((K - 2) * t + 1) * (m ^ t - 1))
          = 2 * (m ^ (K - 2) * m ^ ((K - 2) * t + 1)) * (m ^ t - 1) := by ac_rfl
        _ = 2 * m ^ ((K - 2) * (t + 1) + 1) * (m ^ t - 1) := by rw [← Nat.pow_add, he]
    have hp3 : (m - 1) * (2 * (m ^ (K - 1)) ^ (t + 1)) =
        2 * m ^ ((K - 2) * (t + 1) + 1) * ((m - 1) * m ^ t) := by
      have hk_split : K - 1 = (K - 2) + 1 := by omega
      have hexp : (K - 1) * (t + 1) = ((K - 2) * (t + 1) + 1) + t := by
        rw [hk_split, Nat.add_mul, Nat.one_mul]; omega
      rw [← Nat.pow_mul, hexp, Nat.pow_add]
      ac_rfl
    have hgeom : (m ^ t - 1) + (m - 1) * m ^ t = m ^ (t + 1) - 1 := by
      have hprod : (m - 1) * m ^ t = m ^ (t + 1) - m ^ t := by
        rw [Nat.sub_mul, Nat.one_mul, Nat.pow_succ, Nat.mul_comm (m ^ t) m]
      rw [hprod]
      have hle_pow : m ^ t ≤ m ^ (t + 1) := by
        rw [Nat.pow_succ]
        exact Nat.le_mul_of_pos_right _ hm1
      omega
    calc (m - 1) * countGramZero S K (t + 1) D
        ≤ m ^ (K - 2) * ((m - 1) * m ^ ((K - 2) * t) + 2 * m ^ ((K - 2) * t + 1) * (m ^ t - 1)) +
          (m - 1) * (2 * (m ^ (K - 1)) ^ (t + 1)) := Nat.le_trans hmul_rec (Nat.add_le_add_right hstep2 _)
      _ = (m - 1) * m ^ ((K - 2) * (t + 1)) +
          (2 * m ^ ((K - 2) * (t + 1) + 1) * (m ^ t - 1) +
           2 * m ^ ((K - 2) * (t + 1) + 1) * ((m - 1) * m ^ t)) := by
          rw [Nat.mul_add, hp1, hp2, hp3, Nat.add_assoc]
      _ = (m - 1) * m ^ ((K - 2) * (t + 1)) +
          2 * m ^ ((K - 2) * (t + 1) + 1) * (m ^ (t + 1) - 1) := by
          rw [← Nat.mul_add, hgeom]

/-- **Theorem 2.1 (Tight Off-Diagonal-Coupled Matrix Gram Bound over `S^{K × τ}`)**:
For EVERY symmetric nonzero matrix `D ∈ ℤ^{K × K}`, every nodup alphabet `S : List Int` with
`2 ≤ |S|`, and every `1 ≤ tau`:
`Pr_{Alpha ← S^{K × tau}}[Alpha^T D Alpha = 0] ≤ epsGramExact |S| tau ≤ epsGram |S| tau`. -/
theorem gram_zero_prob_theorem_2_1 (S : List Int) (hNodup : S.Nodup) (hLen : 2 ≤ S.length)
    (K tau : Nat) (hTau : 1 ≤ tau) (D : Mat) (hSymm : IsSymm K D) (hNz : IsNonzeroMat K D) :
    Frac.ofDiv (countGramZero S K tau D) (S.length ^ (K * tau)) ≤ epsGramExact S.length tau ∧
    Frac.ofDiv (countGramZero S K tau D) (S.length ^ (K * tau)) ≤ epsGram S.length tau := by
  let m := S.length
  have hm_pos : 0 < m := by omega
  have hm1_pos : 0 < m - 1 := by omega
  have hd_tot : 0 < m ^ (K * tau) := Nat.pow_pos hm_pos
  have hd_eps : 0 < (m - 1) * (m ^ (2 * tau)) := Nat.mul_pos hm1_pos (Nat.pow_pos hm_pos)
  have hexact : Frac.ofDiv (countGramZero S K tau D) (m ^ (K * tau)) ≤ epsGramExact m tau := by
    unfold epsGramExact
    simp only [Frac.ofDiv, hd_tot, hd_eps, ↓reduceDIte, Frac.le_def]
    by_cases hMinor : HasNonzero2x2Minor K D
    · have hk2 : 2 ≤ K := by
        obtain ⟨r1, r2, c1, c2, hr1, hr2, _, _, hdet⟩ := hMinor
        have : r1 ≠ r2 := by
          intro h; subst h
          rw [Int.mul_comm (D r1 c1) (D r1 c2)] at hdet
          omega
        omega
      have hnat := countGramZero_rank2_nat_bound S hNodup hLen K D hSymm hMinor tau
      -- Multiply `hnat` by `m^{2 * tau}` and note `m^{(K - 2) * tau} * m^{2 * tau} = m^{K * tau}`!
      have hpow_k : (K - 2) * tau + 2 * tau = K * tau := by
        rw [← Nat.add_mul]
        have : K - 2 + 2 = K := by omega
        rw [this]
      calc countGramZero S K tau D * ((m - 1) * m ^ (2 * tau))
          = ((m - 1) * countGramZero S K tau D) * m ^ (2 * tau) := by ac_rfl
        _ ≤ ((m - 1) * m ^ ((K - 2) * tau) + 2 * m ^ ((K - 2) * tau + 1) * (m ^ tau - 1)) * m ^ (2 * tau) :=
            Nat.mul_le_mul_right _ hnat
        _ = ((m - 1) + 2 * m * (m ^ tau - 1)) * (m ^ ((K - 2) * tau) * m ^ (2 * tau)) := by
            rw [Nat.add_mul, Nat.add_mul, Nat.pow_succ]
            congr 1 <;> ac_rfl
        _ = ((m - 1) + 2 * m * (m ^ tau - 1)) * m ^ (K * tau) := by
            rw [← Nat.pow_add, hpow_k]
    · -- Rank 1: `countGramZero ≤ m^{(K - 1) * tau}`, so fraction `≤ 1 / m^tau ≤ epsGramExact m tau`
      have hk1 : 1 ≤ K := by obtain ⟨i, hi, _, _, _⟩ := hNz; omega
      have hnat1 := countGramZero_rank1_le S hNodup K tau D hSymm hNz hMinor
      have hpow_k1 : (K - 1) * tau + tau = K * tau := by
        have : (K - 1) * tau + 1 * tau = (K - 1 + 1) * tau := (Nat.add_mul _ _ _).symm
        rw [Nat.one_mul] at this
        rw [this, Nat.sub_add_cancel hk1]
      -- Show `(m - 1) * m^tau ≤ (m - 1) + 2 * m * (m^tau - 1)` for `tau ≥ 1, m ≥ 2`
      have htau_ge : (m - 1) * m ^ tau ≤ (m - 1) + 2 * m * (m ^ tau - 1) := by
        have hmt_ge : m ≤ m ^ tau := by
          have : m ^ 1 ≤ m ^ tau := Nat.pow_le_pow_right hm_pos hTau
          simpa using this
        have h1 : (m - 1) * m ^ tau ≤ m * m ^ tau := Nat.mul_le_mul_right _ (Nat.sub_le m 1)
        have h2 : m * m ^ tau ≤ (m - 1) + 2 * m * (m ^ tau - 1) := by
          rw [Nat.mul_sub, Nat.mul_one, Nat.two_mul, Nat.add_mul]
          have : 2 * m ≤ m * m ^ tau + (m - 1) := by
            have hmm : 2 * m ≤ m * m := Nat.mul_le_mul_right m hLen
            have hmmt : m * m ≤ m * m ^ tau := Nat.mul_le_mul_left m hmt_ge
            omega
          omega
        exact Nat.le_trans h1 h2
      calc countGramZero S K tau D * ((m - 1) * m ^ (2 * tau))
          ≤ m ^ ((K - 1) * tau) * ((m - 1) * m ^ (2 * tau)) := Nat.mul_le_mul_right _ hnat1
        _ = ((m - 1) * m ^ tau) * (m ^ ((K - 1) * tau) * m ^ tau) := by
            rw [Nat.two_mul, Nat.pow_add]; ac_rfl
        _ = ((m - 1) * m ^ tau) * m ^ (K * tau) := by rw [← Nat.pow_add, hpow_k1]
        _ ≤ ((m - 1) + 2 * m * (m ^ tau - 1)) * m ^ (K * tau) := Nat.mul_le_mul_right _ htau_ge
  exact ⟨hexact, Frac.le_trans hexact (epsGramExact_le_epsGram m tau hLen)⟩

/-! ## 7. Exact Tightness on `D = [[0, 1], [1, 0]]` (`2 * |S|^τ - 1` out of `|S|^{2τ}`) -/

/-- The `2 × 2` zero-diagonal off-diagonal hyperbolic matrix `D = [[0, 1], [1, 0]]`. -/
def offDiag2 : Mat :=
  fun i j => if (i = 0 ∧ j = 1) ∨ (i = 1 ∧ j = 0) then 1 else 0

theorem offDiag2_symm : IsSymm 2 offDiag2 := by
  intro i j _ _
  unfold offDiag2
  by_cases h1 : i = 0 ∧ j = 1 <;> by_cases h2 : i = 1 ∧ j = 0 <;> omega

private theorem quadForm_offDiag2 (u v : Vec) :
    quadForm 2 offDiag2 u v = u 0 * v 1 + u 1 * v 0 := by
  change ((0 + u 0 * ((0 + 0 * v 0) + 1 * v 1)) + u 1 * ((0 + 1 * v 0) + 0 * v 1)) =
      u 0 * v 1 + u 1 * v 0
  simp only [Int.zero_mul, Int.one_mul, Int.zero_add, Int.add_zero]

private theorem nodup_count_eq_zero : ∀ (S : List Int),
    S.Nodup → 0 ∈ S → listSumNat (S.map (fun x => if decide (x = 0) then 1 else 0)) = 1
  | [], _, hmem => by simp at hmem
  | x :: xs, hnd, hmem => by
    obtain ⟨hx_not, hnd_xs⟩ := List.nodup_cons.mp hnd
    simp only [List.map_cons, listSumNat]
    rcases List.mem_cons.mp hmem with rfl | htail
    · simp only [decide_true, ↓reduceIte]
      have hzero : listSumNat (xs.map (fun y => if decide (y = 0) then 1 else 0)) = 0 := by
        have hmap : xs.map (fun y => if decide (y = 0) then 1 else 0) = xs.map (fun _ => 0) := by
          apply List.map_congr_left
          intro y hy
          have hy0 : y ≠ 0 := fun h => hx_not (h ▸ hy)
          simp [hy0]
        rw [hmap, listSumNat_const, Nat.mul_zero]
      omega
    · have hx0 : x ≠ 0 := fun h => hx_not (h ▸ htail)
      have hf : (if decide (x = 0) then 1 else 0) = 0 := by simp [hx0]
      rw [hf, Nat.zero_add]
      exact nodup_count_eq_zero xs hnd_xs htail

/-- **Exact Tightness of Theorem 2.1 on `D = [[0, 1], [1, 0]]`**:
Whenever `S.Nodup` and `0 ∈ S`, `Alpha^T D Alpha = 0` holds iff row 0 of `Alpha` is identically `0`
or row 1 of `Alpha` is identically `0`, giving the **exact** count `2 * |S|^tau - 1` out of `|S|^{2 * tau}`! -/
theorem gram_zero_tight_offdiag_2x2 (S : List Int) (hNodup : S.Nodup) (hZero : 0 ∈ S) (tau : Nat) :
    countGramZero S 2 tau offDiag2 = 2 * (S.length ^ tau) - 1 ∧
    sumOverMat S 2 tau (fun _ => 1) = S.length ^ (2 * tau) := by
  refine ⟨?_, sumOverMat_total S 2 tau⟩
  let row0Zero (t : Nat) (M : Nat → Vec) : Bool := allRangeBool t (fun j => decide (M j 0 = 0))
  let row1Zero (t : Nat) (M : Nat → Vec) : Bool := allRangeBool t (fun j => decide (M j 1 = 0))
  have hiff : ∀ (t : Nat) (M : Nat → Vec),
      gramZeroBool 2 t offDiag2 M = (row0Zero t M || row1Zero t M) := by
    intro t M
    apply Bool.eq_iff_iff.mpr
    constructor
    · intro hg
      unfold gramZeroBool at hg
      by_cases hr0 : row0Zero t M = true
      · simp [hr0]
      · have hex0 : ∃ i, i < t ∧ M i 0 ≠ 0 := by
          have hnot : ∀ n, allRangeBool n (fun j => decide (M j 0 = 0)) ≠ true →
              ∃ i, i < n ∧ M i 0 ≠ 0 := by
            intro n
            induction n with
            | zero => intro h; exact False.elim (h rfl)
            | succ n ihn =>
              intro h
              by_cases hn : decide (M n 0 = 0) = true
              · obtain ⟨i, hi, hne⟩ := ihn (fun h1 => h (by simp [allRangeBool, h1, hn]))
                exact ⟨i, by omega, hne⟩
              · exact ⟨n, by omega, fun hz => hn (decide_eq_true hz)⟩
          exact hnot t hr0
        obtain ⟨i0, hi0, hne0⟩ := hex0
        have hr1 : row1Zero t M = true := by
          have hii := of_decide_eq_true
            (allRangeBool_get t i0 _ hi0 (allRangeBool_get t i0 _ hi0 hg))
          rw [quadForm_offDiag2] at hii
          have hi0_1 : M i0 1 = 0 := by
            have h2 : M i0 0 * (2 * M i0 1) = 0 := by
              rw [Int.two_mul, Int.mul_add]
              rw [Int.mul_comm (M i0 1) (M i0 0)] at hii
              exact hii
            rcases Int.mul_eq_zero.mp h2 with h00 | h10
            · exact False.elim (hne0 h00)
            · omega
          have haux : ∀ n, n ≤ t → allRangeBool n (fun j => decide (M j 1 = 0)) = true := by
            intro n hn
            induction n with
            | zero => rfl
            | succ n ihn =>
              simp only [allRangeBool, Bool.and_eq_true, decide_eq_true_eq]
              refine ⟨ihn (by omega), ?_⟩
              have hij := of_decide_eq_true
                (allRangeBool_get t n _ (by omega) (allRangeBool_get t i0 _ hi0 hg))
              rw [quadForm_offDiag2, hi0_1, Int.zero_mul, Int.add_zero] at hij
              exact (Int.mul_eq_zero.mp hij).elim (fun h => False.elim (hne0 h)) id
          exact haux t (Nat.le_refl t)
        simp [hr1]
    · intro hor
      simp only [Bool.or_eq_true] at hor
      unfold gramZeroBool
      have haux : ∀ a, a ≤ t →
          allRangeBool a (fun i => allRangeBool t (fun j =>
            decide (quadForm 2 offDiag2 (M i) (M j) = 0))) = true := by
        intro a ha
        induction a with
        | zero => rfl
        | succ a iha =>
          simp only [allRangeBool, Bool.and_eq_true]
          refine ⟨iha (by omega), ?_⟩
          have haux2 : ∀ b, b ≤ t →
              allRangeBool b (fun j => decide (quadForm 2 offDiag2 (M a) (M j) = 0)) = true := by
            intro b hb
            induction b with
            | zero => rfl
            | succ b ihb =>
              simp only [allRangeBool, Bool.and_eq_true, decide_eq_true_eq]
              refine ⟨ihb (by omega), ?_⟩
              rw [quadForm_offDiag2]
              rcases hor with hr0 | hr1
              · have ha0 := of_decide_eq_true (allRangeBool_get t a _ (by omega) hr0)
                have hb0 := of_decide_eq_true (allRangeBool_get t b _ (by omega) hr0)
                rw [ha0, hb0]; simp
              · have ha1 := of_decide_eq_true (allRangeBool_get t a _ (by omega) hr1)
                have hb1 := of_decide_eq_true (allRangeBool_get t b _ (by omega) hr1)
                rw [ha1, hb1]; simp
          exact haux2 t (Nat.le_refl t)
      exact haux t (Nat.le_refl t)
  have h1col_r0 : countVec S 2 (fun v => decide (v 0 = 0)) = S.length := by
    unfold countVec
    change listSumNat (S.map (fun x1 => listSumNat (S.map (fun x0 =>
        if decide (updateAt (updateAt (fun _ => 0) 1 x1) 0 x0 0 = 0) then 1 else 0)))) = S.length
    have hinner : ∀ x1 : Int,
        listSumNat (S.map (fun x0 =>
          if decide (updateAt (updateAt (fun _ => 0) 1 x1) 0 x0 0 = 0) then 1 else 0)) = 1 := by
      intro x1
      simpa [updateAt] using nodup_count_eq_zero S hNodup hZero
    have hmap : S.map (fun x1 => listSumNat (S.map (fun x0 =>
        if decide (updateAt (updateAt (fun _ => 0) 1 x1) 0 x0 0 = 0) then 1 else 0))) =
        S.map (fun _ => 1) :=
      List.map_congr_left (fun x1 _ => hinner x1)
    rw [hmap, listSumNat_const, Nat.mul_one]
  have h1col_r1 : countVec S 2 (fun v => decide (v 1 = 0)) = S.length := by
    unfold countVec
    change listSumNat (S.map (fun x1 => sumOverVec S 1 (fun v =>
        if decide (updateAt v 1 x1 1 = 0) then 1 else 0))) = S.length
    rw [sumOverVec_comm_listSum]
    change listSumNat (S.map (fun x0 => listSumNat (S.map (fun x1 =>
        if decide (updateAt (updateAt (fun _ => 0) 0 x0) 1 x1 1 = 0) then 1 else 0)))) = S.length
    have hinner : ∀ x0 : Int,
        listSumNat (S.map (fun x1 =>
          if decide (updateAt (updateAt (fun _ => 0) 0 x0) 1 x1 1 = 0) then 1 else 0)) = 1 := by
      intro x0
      simpa [updateAt] using nodup_count_eq_zero S hNodup hZero
    have hmap : S.map (fun x0 => listSumNat (S.map (fun x1 =>
        if decide (updateAt (updateAt (fun _ => 0) 0 x0) 1 x1 1 = 0) then 1 else 0))) =
        S.map (fun _ => 1) :=
      List.map_congr_left (fun x0 _ => hinner x0)
    rw [hmap, listSumNat_const, Nat.mul_one]
  have h1col_both : countVec S 2 (fun v => decide (v 0 = 0) && decide (v 1 = 0)) = 1 := by
    unfold countVec
    change listSumNat (S.map (fun x1 => listSumNat (S.map (fun x0 =>
        if (decide (updateAt (updateAt (fun _ => 0) 1 x1) 0 x0 0 = 0) &&
            decide (updateAt (updateAt (fun _ => 0) 1 x1) 0 x0 1 = 0)) then 1 else 0)))) = 1
    have hinner : ∀ x1 : Int,
        listSumNat (S.map (fun x0 =>
          if (decide (updateAt (updateAt (fun _ => 0) 1 x1) 0 x0 0 = 0) &&
              decide (updateAt (updateAt (fun _ => 0) 1 x1) 0 x0 1 = 0)) then 1 else 0)) =
        if decide (x1 = 0) then 1 else 0 := by
      intro x1
      by_cases hx1 : x1 = 0
      · subst hx1
        simpa [updateAt] using nodup_count_eq_zero S hNodup hZero
      · have hmap : S.map (fun x0 =>
            if (decide (updateAt (updateAt (fun _ => 0) 1 x1) 0 x0 0 = 0) &&
                decide (updateAt (updateAt (fun _ => 0) 1 x1) 0 x0 1 = 0)) then 1 else 0) =
            S.map (fun _ => 0) :=
          List.map_congr_left (fun x0 _ => by simp [updateAt, hx1])
        rw [hmap, listSumNat_const, Nat.mul_zero]
        simp [hx1]
    have hmap : S.map (fun x1 => listSumNat (S.map (fun x0 =>
        if (decide (updateAt (updateAt (fun _ => 0) 1 x1) 0 x0 0 = 0) &&
            decide (updateAt (updateAt (fun _ => 0) 1 x1) 0 x0 1 = 0)) then 1 else 0))) =
        S.map (fun x1 => if decide (x1 = 0) then 1 else 0) :=
      List.map_congr_left (fun x1 _ => hinner x1)
    rw [hmap]
    exact nodup_count_eq_zero S hNodup hZero
  have sumOverMat_add_eq : ∀ (n : Nat) (F G : (Nat → Vec) → Nat),
      sumOverMat S 2 n (fun M => F M + G M) = sumOverMat S 2 n F + sumOverMat S 2 n G := by
    intro n
    induction n with
    | zero => intros; rfl
    | succ n ihn =>
      intro F G
      simp only [sumOverMat]
      have h1 : (fun col => sumOverMat S 2 n (fun M => F (updateCol M n col) + G (updateCol M n col))) =
          (fun col => sumOverMat S 2 n (fun M => F (updateCol M n col)) +
                      sumOverMat S 2 n (fun M => G (updateCol M n col))) := by
        funext col; exact ihn _ _
      rw [h1, sumOverVec_add]
  have hboth_eq : ∀ M : Nat → Vec,
      (row0Zero tau M && row1Zero tau M) =
      allRangeBool tau (fun j => decide (M j 0 = 0) && decide (M j 1 = 0)) := by
    intro M
    have haux : ∀ n, (allRangeBool n (fun j => decide (M j 0 = 0)) &&
        allRangeBool n (fun j => decide (M j 1 = 0))) =
        allRangeBool n (fun j => decide (M j 0 = 0) && decide (M j 1 = 0)) := by
      intro n
      induction n with
      | zero => rfl
      | succ n ihn =>
        simp only [allRangeBool, ← ihn]
        cases allRangeBool n (fun j => decide (M j 0 = 0)) <;>
        cases allRangeBool n (fun j => decide (M j 1 = 0)) <;>
        cases decide (M n 0 = 0) <;>
        cases decide (M n 1 = 0) <;> rfl
    exact haux tau
  have hinc_exc : countGramZero S 2 tau offDiag2 +
      sumOverMat S 2 tau (fun M =>
        if allRangeBool tau (fun j => decide (M j 0 = 0) && decide (M j 1 = 0)) then 1 else 0) =
      sumOverMat S 2 tau (fun M => if row0Zero tau M then 1 else 0) +
      sumOverMat S 2 tau (fun M => if row1Zero tau M then 1 else 0) := by
    unfold countGramZero
    rw [← sumOverMat_add_eq, ← sumOverMat_add_eq]
    congr; funext M
    rw [hiff tau M, ← hboth_eq M]
    cases row0Zero tau M <;> cases row1Zero tau M <;> rfl
  have hp_both := sumOverMat_prod_pred S 2 (fun v => decide (v 0 = 0) && decide (v 1 = 0)) tau
  have hp_r0 := sumOverMat_prod_pred S 2 (fun v => decide (v 0 = 0)) tau
  have hp_r1 := sumOverMat_prod_pred S 2 (fun v => decide (v 1 = 0)) tau
  dsimp only [row0Zero, row1Zero] at hinc_exc
  rw [hp_both, hp_r0, hp_r1, h1col_r0, h1col_r1, h1col_both, Nat.one_pow] at hinc_exc
  omega

/-! ## 8. Certified 128-Bit Concrete ROM Per-Query Soundness Bounds (`decide`) -/

/-- Combined ROM per-query collision + Gram soundness error `K / |S|^tau + epsGram |S| tau`. -/
def romPerQueryGramError (K m tau : Nat) : Frac :=
  Frac.ofDiv K (m ^ tau) + epsGram m tau

/-- Symmetric `INT8` (`S = [-127, 127]`, `|S| = 255`) at `tau = 17, K = 64`:
`64 / 255^17 + epsGram(255, 17) < 2^-128` (`129.86` bits of soundness). -/
theorem int8_sym_tau17_k64_lt_2neg128 :
    romPerQueryGramError 64 255 17 < Frac.twoNeg 128 := by
  decide

/-- Symmetric `INT8` (`S = [-127, 127]`, `|S| = 255`) at `tau = 18, K = 256`:
`256 / 255^18 + epsGram(255, 18) < 2^-128` (`135.89` bits of soundness). -/
theorem int8_sym_tau18_k256_lt_2neg128 :
    romPerQueryGramError 256 255 18 < Frac.twoNeg 128 := by
  decide

/-- Symmetric `INT16` (`S = [-32767, 32767]`, `|S| = 65535`) at `tau = 9, K = 256`:
`256 / 65535^9 + epsGram(65535, 9) < 2^-128` (`135.99` bits of soundness). -/
theorem int16_sym_tau9_k256_lt_2neg128 :
    romPerQueryGramError 256 65535 9 < Frac.twoNeg 128 := by
  decide

end PositiveConeGram.SchwartzZippel
