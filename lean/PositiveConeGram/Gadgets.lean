import PositiveConeGram.Extraction

/-!
# Integer multiplication, welfare certificates, cuts and replicated Gram matrices

All vectors and sums use the package's finite-prefix conventions. Polynomial
coefficients are little endian. Congruence uses integer Euclidean remainder.
-/

namespace PositiveConeGram.Gadgets

open PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction
set_option autoImplicit false

private theorem sum_zero (n : Nat) : sumR n (fun _ => 0) = 0 := by
  induction n <;> simp_all [sumR]

private theorem sum_mono {n : Nat} {f g : Vec}
    (h : ∀ i, i < n → f i ≤ g i) : sumR n f ≤ sumR n g := by
  induction n with
  | zero => exact Int.le_refl _
  | succ n ih =>
    exact Int.add_le_add (ih fun i hi => h i (by omega)) (h n (by omega))

private theorem sum_swap (n m : Nat) (f : Mat) :
    sumR n (fun i => sumR m (f i)) = sumR m (fun j => sumR n (fun i => f i j)) := by
  induction n with
  | zero => simp [sumR, sum_zero]
  | succ n ih => simp only [sumR, ih, sumR_add_ext]

private theorem sum_const (n : Nat) (d : Int) : sumR n (fun _ => d) = n * d := by
  induction n with
  | zero => simp [sumR]
  | succ n ih => simp [sumR, ih, Int.add_mul]

private def unitAt (i : Nat) (v : Int) (k : Nat) := if k = i then v else 0

private theorem sum_unit (n i : Nat) (hi : i < n) (v : Int) :
    sumR n (unitAt i v) = v := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [sumR]
    by_cases h : n = i
    · subst i
      have e : sumR n (unitAt n v) = 0 := by
        conv => rhs; rw [← sum_zero n]
        apply sumR_congr_ext
        intro k hk
        exact ite_eq_right (by omega)
      rw [e, unitAt, ite_eq_left rfl, Int.zero_add]
    · rw [ih (by omega), unitAt, ite_eq_right h, Int.add_zero]

private theorem sum_head (n : Nat) (f : Vec) :
    sumR (n+1) f = f 0 + sumR n (fun i => f (i+1)) := by
  induction n with
  | zero => simp [sumR]
  | succ n ih => rw [sumR, ih, Int.add_assoc]; rfl

/-! ## Polynomial multiplication and carries -/

def evalPoly (X : Int) (n : Nat) (a : Vec) : Int :=
  sumR n (fun i => a i * X ^ i)

def evalBase (B : Int) (L : Nat) (a : Vec) : Int := evalPoly B L a

def InBox (B : Int) (n : Nat) (a : Vec) : Prop := ∀ i, i < n → 0 ≤ a i ∧ a i < B

/-- One diagonal of the schoolbook multiplication table. -/
def convolution (L : Nat) (a b : Vec) (k : Nat) : Int :=
  sumR L fun i => if i ≤ k ∧ k-i < L then a i * b (k-i) else 0

private theorem sum_window (s len n : Nat) (f : Vec) (h : s + len ≤ n) :
    sumR n (fun k => if s ≤ k ∧ k-s < len then f (k-s) else 0) = sumR len f := by
  induction s generalizing n with
  | zero =>
    obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le (show len ≤ n by omega)
    clear h
    induction d with
    | zero => apply sumR_congr_ext; intro i hi; simp [show i < len by omega]
    | succ d ih =>
      rw [← Nat.add_assoc, sumR, ih, ite_eq_right (by omega), Int.add_zero]
  | succ s ih =>
    cases n with
    | zero => omega
    | succ n =>
      rw [sum_head]
      rw [ite_eq_right (by omega), Int.zero_add]
      simp only [Nat.succ_le_succ_iff, Nat.succ_sub_succ_eq_sub]
      exact ih n (by omega)

private theorem eval_mul (X : Int) (L : Nat) (a b : Vec) :
    evalPoly X (2*L) (convolution L a b) = evalPoly X L a * evalPoly X L b := by
  unfold evalPoly convolution
  simp only [← sumR_mul_right_ext]
  rw [sum_swap]
  apply sumR_congr_ext
  intro i hi
  rw [← sumR_mul_left_ext, ← sum_window i L (2*L) (fun j => a i * X^i * (b j * X^j)) (by omega)]
  apply sumR_congr_ext
  intro k _
  split
  · next h =>
      have hp : X^k = X^i * X^(k-i) := by rw [← Int.pow_add, Nat.add_sub_of_le h.1]
      rw [hp]
      ac_rfl
  · simp

/-- Missing carries at the two endpoints are zero. -/
def incoming (κ : Vec) : Vec
  | 0 => 0
  | k+1 => κ k

def outgoing (L : Nat) (κ : Vec) (k : Nat) : Int :=
  if k < 2*L-1 then κ k else 0

def defect (B : Int) (L : Nat) (a b c κ : Vec) (k : Nat) : Int :=
  convolution L a b k + incoming κ k - c k - B * outgoing L κ k

def PolyCarry (B : Int) (L : Nat) (a b c κ : Vec) : Prop :=
  ∀ k, k < 2*L → defect B L a b c κ k = 0

def residual (B : Int) (L : Nat) (a b c κ : Vec) (X : Int) : Int :=
  evalPoly X L a * evalPoly X L b - evalPoly X (2*L) c -
    (B-X) * evalPoly X (2*L-1) κ

private theorem eval_head (X : Int) (n : Nat) (a : Vec) :
    evalPoly X (n+1) a = a 0 + X * evalPoly X n (fun i => a (i+1)) := by
  unfold evalPoly
  rw [sum_head, ← sumR_mul_left_ext, Int.pow_zero, Int.mul_one]
  congr 1
  apply sumR_congr_ext
  intro i _
  dsimp only
  rw [Int.pow_succ]
  ac_rfl

private theorem eval_carries (X : Int) (L : Nat) (κ : Vec) :
    evalPoly X (2*L) (incoming κ) = X * evalPoly X (2*L-1) κ ∧
    evalPoly X (2*L) (outgoing L κ) = evalPoly X (2*L-1) κ := by
  by_cases h : L = 0
  · subst L; simp [evalPoly, sumR]
  have hn : 2*L = (2*L-1)+1 := by omega
  constructor
  · conv => lhs; rw [hn, eval_head]
    simp [incoming]
  · conv => lhs; rw [hn]; unfold evalPoly; rw [sumR]
    simp only [outgoing, Nat.lt_irrefl, ↓reduceIte, Int.zero_mul, Int.add_zero]
    apply sumR_congr_ext
    intro i hi
    simp [hi]

/-- Exact polynomial expansion, including the coefficient in degree 2L−1. -/
theorem polyCarryMul_expansion (B : Int) (L : Nat) (a b c κ : Vec) (X : Int) :
    residual B L a b c κ X = evalPoly X (2*L) (defect B L a b c κ) := by
  obtain ⟨hin, hout⟩ := eval_carries X L κ
  unfold residual
  rw [← eval_mul, Int.sub_mul, ← hin, ← hout]
  unfold evalPoly defect
  simp only [Int.sub_mul, Int.add_mul, Int.mul_assoc, sumR_sub_ext, sumR_add_ext,
    sumR_mul_left_ext]
  omega

theorem polyCarryMul_polynomial_identity {B : Int} {L : Nat} {a b c κ : Vec}
    (h : PolyCarry B L a b c κ) (X : Int) : residual B L a b c κ X = 0 := by
  rw [polyCarryMul_expansion, evalPoly, ← sum_zero (2*L)]
  apply sumR_congr_ext
  intro i hi
  rw [h i hi, Int.zero_mul]

theorem polyCarryMul_sound_over_Z {B : Int} {L : Nat} {a b c κ : Vec}
    (h : PolyCarry B L a b c κ) :
    evalBase B L a * evalBase B L b = evalBase B (2*L) c := by
  have e := polyCarryMul_polynomial_identity h B
  simp only [residual, Int.sub_self, Int.zero_mul, Int.sub_zero] at e
  unfold evalBase
  omega

private theorem convolution_bound {B : Int} {L : Nat} {a b : Vec}
    (hB : 2 ≤ B) (ha : InBox B L a) (hb : InBox B L b) (k : Nat) :
    0 ≤ convolution L a b k ∧ convolution L a b k ≤ L * ((B-1)*(B-1)) := by
  unfold convolution
  constructor
  · conv => lhs; rw [← sum_zero L]
    apply sum_mono
    intro i hi
    split
    · next h => exact Int.mul_nonneg (ha i hi).1 (hb _ h.2).1
    · exact Int.le_refl _
  · rw [← sum_const]
    apply sum_mono
    intro i hi
    split
    · next h =>
        have hu := ha i hi
        have hv := hb (k-i) h.2
        exact Int.mul_le_mul (by omega) (by omega) hv.1 (by omega)
    · exact Int.mul_nonneg (by omega) (by omega)

private theorem last_diagonal {L : Nat} (a b : Vec) :
    convolution L a b (2*L-1) = 0 := by
  rw [convolution]
  conv => rhs; rw [← sum_zero L]
  apply sumR_congr_ext
  intro i hi
  rw [ite_eq_right (by omega)]

private theorem base_bound {n : Nat} {B : Int} {a : Vec}
    (hB : 2 ≤ B) (ha : InBox B n a) : 0 ≤ evalPoly B n a ∧ evalPoly B n a < B^n := by
  induction n with
  | zero => simp [evalPoly, sumR]
  | succ n ih =>
    obtain ⟨lo,hi⟩ := ih fun i h => ha i (by omega)
    obtain ⟨alo,ahi⟩ := ha n (by omega)
    have hp : 0 ≤ B^n := Int.pow_nonneg (by omega)
    have hz := Int.mul_nonneg alo hp
    have hu := Int.mul_le_mul_of_nonneg_right (show a n ≤ B-1 by omega) hp
    rw [Int.sub_mul, Int.one_mul, Int.mul_comm B] at hu
    change 0 ≤ evalPoly B n a + a n * B^n ∧ evalPoly B n a + a n * B^n < B^n.succ
    rw [Int.pow_succ]
    omega

/-- Carry entering column k. For k > 0 this is κ[k−1]. -/
def carryIn (B : Int) (d : Vec) : Vec
  | 0 => 0
  | k+1 => (d k + carryIn B d k) / B

def digits (B : Int) (d : Vec) (k : Nat) : Int := (d k + carryIn B d k) % B

def carries (B : Int) (d : Vec) (k : Nat) : Int := carryIn B d (k+1)

private theorem carry_bound {B : Int} {L : Nat} {a b : Vec}
    (hB : 2 ≤ B) (hL : 0 < L) (ha : InBox B L a) (hb : InBox B L b) (k : Nat) :
    0 ≤ carryIn B (convolution L a b) k ∧ carryIn B (convolution L a b) k < L*B := by
  have hl : 0 < (L : Int) := by omega
  induction k with
  | zero => exact ⟨Int.le_refl _, Int.mul_pos hl (by omega)⟩
  | succ k ih =>
    rw [carryIn]
    obtain ⟨lo, hi⟩ := convolution_bound hB ha hb k
    refine ⟨Int.ediv_nonneg (by omega) (by omega), Int.ediv_lt_of_lt_mul (by omega) ?_⟩
    have ht : (B-1)*(B-1)+B ≤ B*B := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_one, Int.one_mul]
      omega
    have h := Int.mul_le_mul_of_nonneg_left ht (show 0 ≤ (L : Int) by omega)
    rw [Int.mul_add, ← Int.mul_assoc (L : Int) B B] at h
    omega

private theorem digit_prefix (B : Int) (d : Vec) (n : Nat) :
    evalPoly B n d = evalPoly B n (digits B d) + carryIn B d n * B^n := by
  induction n with
  | zero => simp [evalPoly, sumR, carryIn]
  | succ n ih =>
    have h : digits B d n + B * carryIn B d (n+1) = d n + carryIn B d n :=
      Int.emod_add_mul_ediv _ _
    have t := congrArg (fun z : Int => z * B^n) h
    change evalPoly B n d + d n * B^n =
      evalPoly B n (digits B d) + digits B d n * B^n + carryIn B d (n+1) * B^(n+1)
    rw [Int.pow_succ, ih]
    grind only

private theorem end_carry_zero {B : Int} {L : Nat} {a b : Vec}
    (hB : 2 ≤ B) (hL : 0 < L) (ha : InBox B L a) (hb : InBox B L b) :
    carryIn B (convolution L a b) (2*L) = 0 := by
  let d := convolution L a b
  have hd : InBox B (2*L) (digits B d) :=
    fun _ _ => ⟨Int.emod_nonneg _ (by omega), Int.emod_lt_of_pos _ (by omega)⟩
  have hp : evalPoly B L a * evalPoly B L b < B^(2*L) := by
    obtain ⟨la,ua⟩ := base_bound hB ha
    obtain ⟨lb,ub⟩ := base_bound hB hb
    rw [Nat.two_mul, Int.pow_add]
    exact Int.lt_of_le_of_lt (Int.mul_le_mul_of_nonneg_right (Int.le_of_lt ua) lb)
      (Int.mul_lt_mul_of_pos_left ub (by omega))
  have e := digit_prefix B (convolution L a b) (2*L)
  rw [eval_mul] at e
  have hl := (carry_bound hB hL ha hb (2*L)).1
  have hn := (base_bound hB hd).1
  dsimp only [d] at hn
  by_cases h : carryIn B (convolution L a b) (2*L) = 0
  · exact h
  have ht := Int.mul_le_mul_of_nonneg_right
    (show 1 ≤ carryIn B (convolution L a b) (2*L) by omega)
    (show 0 ≤ B^(2*L) from Int.pow_nonneg (by omega))
  rw [Int.one_mul] at ht
  omega

/-- Explicit witnesses, with the highest output digit tied to the last carry.
The output has exactly 2L slots even when its most significant digits are zero. -/
theorem polyCarryMul_complete {B : Int} {L : Nat} {a b : Vec}
    (hB : 2 ≤ B) (hL : 0 < L) (ha : InBox B L a) (hb : InBox B L b) :
    let d := convolution L a b
    let c := digits B d
    let κ := carries B d
    InBox B (2*L) c ∧ InBox (L*B) (2*L-1) κ ∧ κ (2*L-2) = c (2*L-1) ∧
      PolyCarry B L a b c κ ∧ evalBase B L a * evalBase B L b = evalBase B (2*L) c := by
  let d := convolution L a b
  have e : PolyCarry B L a b (digits B d) (carries B d) := by
    intro k hk
    have hi : incoming (carries B d) k = carryIn B d k := by cases k <;> rfl
    have ho : outgoing L (carries B d) k = carryIn B d (k+1) := by
      unfold outgoing
      split
      · rfl
      · rw [show k+1 = 2*L by omega, end_carry_zero hB hL ha hb]
    rw [defect, hi, ho, digits, carryIn]
    have hh := Int.emod_add_mul_ediv (d k + carryIn B d k) B
    change d k + _ - _ - _ = 0
    omega
  refine ⟨fun _ _ => ⟨Int.emod_nonneg _ (by omega), Int.emod_lt_of_pos _ (by omega)⟩,
    fun i _ => carry_bound hB hL ha hb (i+1), ?_, e, polyCarryMul_sound_over_Z e⟩
  have t := e (2*L-1) (by omega)
  rw [defect, last_diagonal, outgoing, ite_eq_right (by omega),
    show incoming (carries B d) (2*L-1) = carries B d (2*L-2) from by
      conv => lhs; rw [show 2*L-1 = (2*L-2)+1 by omega]
      rfl] at t
  simp only [Int.mul_zero] at t
  change carries B d _ = digits B d _
  omega

/-- The coefficient estimate applies to *arbitrary* in-range committed carries.
In particular it does not assume that the witness is Euclidean or satisfies the rows. -/
theorem polyCarryMul_coeff_bound {B K : Int} {L : Nat} {a b c κ : Vec}
    (hB : 2 ≤ B) (hK : 0 < K) (ha : InBox B L a) (hb : InBox B L b)
    (hc : InBox B (2*L) c) (hk : InBox K (2*L-1) κ) (i : Nat) (hi : i < 2*L) :
    let R := (L : Int) * (B*B) + B*K
    (-R) < defect B L a b c κ i ∧ defect B L a b c κ i < R := by
  have hin : 0 ≤ incoming κ i ∧ incoming κ i < K := by
    cases i with
    | zero => exact ⟨Int.le_refl _, hK⟩
    | succ j => exact hk j (by omega)
  have hout : 0 ≤ outgoing L κ i ∧ outgoing L κ i < K := by
    unfold outgoing
    split
    · next h => exact hk i h
    · exact ⟨Int.le_refl _, hK⟩
  obtain ⟨lo,hi'⟩ := convolution_bound hB ha hb i
  have hd := hc i hi
  have h1 := Int.mul_le_mul_of_nonneg_left
    (Int.mul_le_mul (show B-1 ≤ B by omega) (show B-1 ≤ B by omega)
      (by omega) (by omega)) (show 0 ≤ (L : Int) by omega)
  have h2 := Int.mul_le_mul_of_nonneg_left
    (show outgoing L κ i ≤ K-1 by omega) (show 0 ≤ B by omega)
  rw [Int.mul_sub, Int.mul_one] at h2
  have h3 := Int.mul_nonneg (show 0 ≤ B by omega) hout.1
  have h4 := Int.mul_le_mul_of_nonneg_right (show 1 ≤ B by omega) (show 0 ≤ K by omega)
  rw [Int.one_mul] at h4
  unfold defect
  omega

theorem polyCarryMul_coeff_bound_lifts_from_mod_p {B K p : Int} {L : Nat} {a b c κ : Vec}
    (hB : 2 ≤ B) (hK : 0 < K) (ha : InBox B L a) (hb : InBox B L b)
    (hc : InBox B (2*L) c) (hk : InBox K (2*L-1) κ)
    (hp : 2 * ((L : Int) * (B*B) + B*K) < p)
    (hm : ∀ i, i < 2*L → defect B L a b c κ i % p = 0) :
    PolyCarry B L a b c κ ∧ evalBase B L a * evalBase B L b = evalBase B (2*L) c := by
  have h : PolyCarry B L a b c κ := by
    intro i hi
    have ht := polyCarryMul_coeff_bound hB hK ha hb hc hk i hi
    exact Int.eq_zero_of_dvd_of_natAbs_lt_natAbs
      (Int.dvd_of_emod_eq_zero (hm i hi)) (by omega)
  exact ⟨h, polyCarryMul_sound_over_Z h⟩

def MulProfile (L bits : Nat) : Prop :=
  let B : Int := 2^16
  let K : Int := 2^bits
  L*B ≤ K ∧ 2 * ((L : Int) * (B*B) + B*K) < 2^61-1

instance (L bits : Nat) : Decidable (MulProfile L bits) := by
  unfold MulProfile
  exact inferInstance

/-- Mul64, Mul256 (minimal and deployed widths), and Mul384. -/
theorem polyCarryMul_profiles :
    MulProfile 4 18 ∧ MulProfile 16 20 ∧ MulProfile 16 21 ∧ MulProfile 24 21 := by
  decide +kernel

set_option maxRecDepth 8192 in
set_option maxHeartbeats 2000000 in
/-- Witnesses to the lower width limits. The middle diagonal of the
all-maximal input pair already needs 18, 20 and 21 bits respectively. -/
theorem polyCarryMul_width_witnesses :
    let a : Vec := fun _ => 65535
    let mid := fun L => carries 65536 (convolution L a a) (L-1)
    mid 4 = 262139 ∧ 2^17 ≤ mid 4 ∧
    mid 16 = 1048559 ∧ 2^19 ≤ mid 16 ∧
    mid 24 = 1572839 ∧ 2^20 ≤ mid 24 := by
  decide +kernel

/-- Truncating an honest carry breaks its row. In base four the middle carry
of 15 × 15 is five, which wraps to one in a two-bit register. -/
theorem tooth_polyCarry_undersized_carry_wraps :
    let a : Vec := fun _ => 3
    let d := convolution 2 a a
    let κ := carries 4 d
    κ 1 = 5 ∧ κ 1 % 4 = 1 ∧
      defect 4 2 a a (digits 4 d) (fun i => κ i % 4) 1 ≠ 0 := by
  decide +kernel

/-- A false product in the unrestricted modular relation, with the last carry
still tied. The output 257 has radix-four polynomial 1 + X⁴. Its divided
difference at 4 has constant term 64, here also shifted by 257. -/
theorem tooth_polyCarry_mod_wrap_without_carry_bound :
    ∃ a b c κ : Vec, InBox 4 3 a ∧ InBox 4 3 b ∧ InBox 4 6 c ∧
      κ 4 = c 5 ∧ 257 / 4 < κ 0 ∧
      (∀ X, residual 4 3 a b c κ X % 257 = 0) ∧
      evalBase 4 3 a * evalBase 4 3 b ≠ evalBase 4 6 c := by
  let a : Vec := fun _ => 0
  let c : Vec := fun i => if i = 0 ∨ i = 4 then 1 else 0
  let κ : Vec := fun i => if i = 0 then 64+257 else if i = 1 then 16 else
    if i = 2 then 4 else if i = 3 then 1 else 0
  have h : InBox 4 3 a := fun _ _ => by decide
  refine ⟨a, a, c, κ, h, h, ?_, by decide, by decide, ?_, by decide +kernel⟩
  · intro i _
    unfold c
    split <;> decide
  · intro X
    apply Int.emod_eq_zero_of_dvd
    refine ⟨X-5, ?_⟩
    simp [residual, evalPoly, sumR, a, c, κ]
    grind only

/-! ## Counting roots in a finite challenge set

Remainder modulo zero is the identity in Lean. This lets the integer and
prime-field cases use exactly the same synthetic division proof.
-/

def PrimeModulus (p : Nat) : Prop := 1 < p ∧ ∀ d : Nat, d ∣ p → d = 1 ∨ d = p

private theorem cancel_mod {p : Nat} (hp : p = 0 ∨ PrimeModulus p)
    {u v : Int} (hu : ¬ (p : Int) ∣ u) (h : (p : Int) ∣ u*v) : (p : Int) ∣ v := by
  rcases hp with rfl | hp
  · change ¬ (0 : Int) ∣ u at hu
    change (0 : Int) ∣ u*v at h
    change (0 : Int) ∣ v
    simp only [Int.zero_dvd] at *
    exact (Int.mul_eq_zero.mp h).resolve_left hu
  rcases hp.2 _ (Nat.gcd_dvd_right u.natAbs p) with hc | hc
  · have hinv := modInv_mul_dvd_sub_one u p hc
    have e : v = u*v * modInv u p - (u * modInv u p - 1) * v := by grind only
    rw [e]
    exact Int.dvd_sub (Int.dvd_mul_of_dvd_left h) (Int.dvd_mul_of_dvd_left hinv)
  · have hd := Nat.gcd_dvd_left u.natAbs p
    rw [hc] at hd
    exact False.elim (hu (Int.natAbs_dvd_natAbs.mp hd))

/-- Evaluations of the tails starting at index i. The quotient by X−r
has coefficient i equal to tailAt r n a (i+1). -/
private def tailAt (r : Int) (n : Nat) (a : Vec) (i : Nat) : Int :=
  evalPoly r (n-i) fun j => a (i+j)

private theorem tail_step (r : Int) (n : Nat) (a : Vec) (i : Nat) (hi : i < n) :
    tailAt r n a i = a i + r * tailAt r n a (i+1) := by
  unfold tailAt
  rw [show n-i = n-(i+1)+1 by omega, eval_head]
  simp only [Nat.add_zero, Nat.add_assoc, Nat.add_comm 1]

private theorem synthetic (x r : Int) (D : Nat) (a : Vec) :
    evalPoly x (D+1) a - evalPoly r (D+1) a =
    (x-r) * evalPoly x D (fun i => tailAt r (D+1) a (i+1)) := by
  induction D generalizing a with
  | zero => simp [evalPoly, sumR]
  | succ D ih =>
    rw [eval_head x, eval_head r]
    conv => rhs; rw [eval_head]
    have h := ih (fun i => a (i+1))
    have e : tailAt r (D+1+1) a (0+1) = evalPoly r (D+1) (fun i => a (i+1)) := by
      simp [tailAt, Nat.add_comm 1]
    have t : (fun i => tailAt r (D+1+1) a (i+1+1)) =
        (fun i => tailAt r (D+1) (fun k => a (k+1)) (i+1)) := by
      funext i
      unfold tailAt
      rw [Nat.succ_sub_succ_eq_sub]
      simp only [Nat.add_assoc, Nat.add_comm 1]
    rw [e, t]
    grind only

private theorem quotient_nonzero {p : Nat} {D : Nat} {a : Vec} {r : Int}
    (hr : (p : Int) ∣ evalPoly r (D+1) a)
    (hn : ∃ i, i < D+1 ∧ a i % (p : Int) ≠ 0) :
    ∃ i, i < D ∧ tailAt r (D+1) a (i+1) % (p : Int) ≠ 0 := by
  apply Classical.byContradiction
  intro h
  have ht : ∀ i, i ≤ D+1 → (p : Int) ∣ tailAt r (D+1) a i := by
    intro i hi
    cases i with
    | zero => simpa [tailAt] using hr
    | succ i =>
      by_cases htop : i = D
      · subst i; simp [tailAt, evalPoly, sumR]
      exact Int.dvd_of_emod_eq_zero (Classical.byContradiction fun he =>
        h ⟨i, by omega, he⟩)
  obtain ⟨i,hi,hne⟩ := hn
  have hd := Int.dvd_sub (ht i (by omega))
    (Int.dvd_mul_of_dvd_right (b := r) (ht (i+1) (by omega)))
  rw [tail_step r _ _ i hi, Int.add_sub_cancel] at hd
  exact hne (Int.emod_eq_zero_of_dvd hd)

private theorem roots_length {p : Nat} (hp : p = 0 ∨ PrimeModulus p)
    (D : Nat) (a : Vec) (hn : ∃ i, i < D+1 ∧ a i % (p : Int) ≠ 0)
    (S : List Int) (hs : S.Pairwise (fun x y => x % (p : Int) ≠ y % (p : Int)))
    (hr : ∀ x ∈ S, (p : Int) ∣ evalPoly x (D+1) a) : S.length ≤ D := by
  induction D generalizing S a with
  | zero =>
    obtain ⟨i, hi, hn⟩ := hn
    have hi' : i = 0 := by omega
    subst i
    cases S with
    | nil => exact Nat.le_refl _
    | cons r rs =>
      have h := Int.emod_eq_zero_of_dvd (hr r (by simp))
      simp [evalPoly, sumR] at h
      contradiction
  | succ D ih =>
    cases S with
    | nil => simp
    | cons r rs =>
      obtain ⟨hd, ht⟩ := List.pairwise_cons.mp hs
      have h := hr r (by simp)
      apply Nat.succ_le_succ
      apply ih (fun i => tailAt r (D+2) a (i+1)) (quotient_nonzero h hn) rs ht
      intro x hx
      have he := Int.dvd_sub (hr x (by simp [hx])) h
      rw [synthetic] at he
      apply cancel_mod hp _ he
      intro hdiv
      exact hd x hx (Int.emod_eq_emod_iff_emod_sub_eq_zero.mpr
        (Int.emod_eq_zero_of_dvd hdiv)).symm

/-- At most D roots among distinct residues. Taking p = 0 gives the
integer theorem. The nonzero coefficient may be below degree D. -/
theorem schwartz_zippel_univariate {p : Nat} (hp : p = 0 ∨ PrimeModulus p)
    (D : Nat) (a : Vec) (hn : ∃ i, i < D+1 ∧ a i % (p : Int) ≠ 0)
    (S : List Int) (hs : S.Pairwise (fun x y => x % (p : Int) ≠ y % (p : Int))) :
    (S.filter fun x => evalPoly x (D+1) a % (p : Int) == 0).length ≤ D := by
  apply roots_length hp D a hn _ (hs.filter _)
  intro x hx
  exact Int.dvd_of_emod_eq_zero (eq_of_beq (List.mem_filter.mp hx).2)

theorem schwartz_zippel_over_Z (D : Nat) (a : Vec)
    (hn : ∃ i, i < D+1 ∧ a i ≠ 0) (S : List Int) (hs : S.Nodup) :
    (S.filter fun x => evalPoly x (D+1) a == 0).length ≤ D := by
  simpa using schwartz_zippel_univariate (p := 0) (Or.inl rfl) D a
    (by simpa using hn) S (by simpa [List.Nodup] using hs)

/-- A false integer product with bounded limbs and carries can pass at
most 2L−1 distinct prime-field evaluation points. -/
theorem polyCarryMul_root_bound {p L : Nat} {B K : Int} {a b c κ : Vec}
    (prime : PrimeModulus p) (hL : 0 < L) (hB : 2 ≤ B) (hK : 0 < K)
    (ha : InBox B L a) (hb : InBox B L b) (hc : InBox B (2*L) c)
    (hk : InBox K (2*L-1) κ) (hp : 2 * ((L : Int) * (B*B) + B*K) < p)
    (hbad : evalBase B L a * evalBase B L b ≠ evalBase B (2*L) c)
    (S : List Int) (hs : S.Pairwise (fun x y => x % (p : Int) ≠ y % (p : Int))) :
    (S.filter fun x => residual B L a b c κ x % (p : Int) == 0).length ≤ 2*L-1 := by
  have hn : ∃ i, i < 2*L ∧ defect B L a b c κ i % (p : Int) ≠ 0 := by
    apply Classical.byContradiction
    intro h
    exact hbad (polyCarryMul_coeff_bound_lifts_from_mod_p hB hK ha hb hc hk hp
      (fun i hi => Classical.byContradiction fun he => h ⟨i, hi, he⟩)).2
  have e : 2*L-1+1 = 2*L := by omega
  simpa only [polyCarryMul_expansion, e] using
    schwartz_zippel_univariate (Or.inr prime) (2*L-1) (defect B L a b c κ)
      (by rw [e]; exact hn) S hs

/-! ## Sealed-bid auction

A signed increment in net demand means adding a buy or removing a sale.
All prices, fills and capacities are integral, and the width is explicit.
-/

structure Auction where
  n : Nat
  bits : Nat
  pMax : Int
  q : Vec
  p : Vec
  s : Vec
  pMax_nonneg : 0 ≤ pMax
  width : pMax < 2^bits
  capacity : ∀ i, i < n → 0 ≤ q i
  price : ∀ i, i < n → 0 ≤ p i ∧ p i ≤ pMax
  side : ∀ i, i < n → s i = 1 ∨ s i = -1

namespace Auction

def total (A : Auction) (w x : Vec) : Int :=
  sumR A.n fun i => w i * (A.s i * x i)

def welfare (A : Auction) (x : Vec) : Int := A.total A.p x

def Feasible (A : Auction) (x : Vec) : Prop :=
  (∀ i, i < A.n → 0 ≤ x i ∧ x i ≤ A.q i) ∧ A.total (fun _ => 1) x = 0

def Optimal (A : Auction) (x : Vec) : Prop :=
  A.Feasible x ∧ ∀ y, A.Feasible y → A.welfare y ≤ A.welfare x

def benefit (A : Auction) (P : Int) (i : Nat) := A.s i * (A.p i - P)

/-- The three Boolean tests are the package's integer cone defects.
The other rows express the word-level meaning of the bit checks. -/
structure Regime (bits : Nat) (q x r a b u z : Int) : Prop where
  aBit : Gates.boolDefect a = 0
  bBit : Gates.boolDefect b = 0
  exclusive : Gates.boolDefect (a+b) = 0
  slack : x+u = q
  unused : 0 ≤ u
  shift : r + 2^bits * b = z
  range : 0 ≤ z ∧ z < 2^bits
  full : a = 1 → u = 0
  empty : b = 1 → x = 0
  tie : a = 0 → b = 0 → z = 0

def KKT (A : Auction) (x : Vec) (P : Int) (a b u z : Vec) : Prop :=
  A.Feasible x ∧ (0 ≤ P ∧ P ≤ A.pMax) ∧
    ∀ i, i < A.n → Regime A.bits (A.q i) (x i) (A.benefit P i) (a i) (b i) (u i) (z i)

def Certified (A : Auction) (x : Vec) : Prop :=
  ∃ P a b u z, A.KKT x P a b u z

theorem feasible_zero (A : Auction) : A.Feasible (fun _ => 0) := by
  refine ⟨fun i hi => ⟨Int.le_refl 0, A.capacity i hi⟩, ?_⟩
  unfold total
  have hz : ∀ m, sumR m (fun _ => (0 : Int)) = 0 := by
    intro m; induction m <;> simp_all [sumR]
  simpa only [Int.mul_zero] using hz A.n

theorem regime_best {bits : Nat} {q x r a b u z : Int}
    (h : Regime bits q x r a b u z) {y : Int} (hy : 0 ≤ y ∧ y ≤ q) :
    r * y ≤ r * x := by
  have ha := (Gates.boolDefect_eq_zero_iff a).mp h.aBit
  have hb := (Gates.boolDefect_eq_zero_iff b).mp h.bBit
  have hr := h.shift
  have hz := h.range
  rcases hb with hb | hb
  · rw [hb, Int.mul_zero] at hr
    rcases ha with ha | ha
    · have ht := h.tie ha hb
      rw [show r = 0 by omega, Int.zero_mul, Int.zero_mul]
      exact Int.le_refl _
    · have hf := h.full ha
      have hs := h.slack
      exact Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
  · rw [hb, Int.mul_one] at hr
    have he := h.empty hb
    exact Int.mul_le_mul_of_nonpos_left (by omega) (by omega)

theorem Regime.bounds_and_disjoint {bits : Nat} {q x r a b u z : Int}
    (h : Regime bits q x r a b u z) :
    (a = 0 ∨ a = 1) ∧ (b = 0 ∨ b = 1) ∧ ¬ (a = 1 ∧ b = 1) ∧
    x ≤ q ∧ (∀ y, 0 ≤ y ∧ y ≤ q → r * y ≤ r * x) := by
  have ha := (Gates.boolDefect_eq_zero_iff a).mp h.aBit
  have hb := (Gates.boolDefect_eq_zero_iff b).mp h.bBit
  have hex := (Gates.boolDefect_eq_zero_iff (a + b)).mp h.exclusive
  have hu := h.unused
  have hs := h.slack
  refine ⟨ha, hb, ?_, by omega, fun y hy => regime_best h hy⟩
  rintro ⟨rfl, rfl⟩
  rcases hex with h0 | h1 <;> omega

private theorem reduced_total {A : Auction} {x : Vec} (hx : A.Feasible x) (P : Int) :
    sumR A.n (fun i => A.benefit P i * x i) = A.welfare x := by
  calc
    _ = sumR A.n (fun i => A.p i * (A.s i * x i) - P * (1 * (A.s i * x i))) := by
      apply sumR_congr_ext
      intro i _
      unfold benefit
      grind only
    _ = A.welfare x - P * A.total (fun _ => 1) x := by
      rw [sumR_sub_ext, sumR_mul_left_ext]; rfl
    _ = _ := by rw [hx.2, Int.mul_zero, Int.sub_zero]

theorem kkt_sufficient {A : Auction} {x : Vec} (h : A.Certified x) : A.Optimal x := by
  obtain ⟨P, a, b, u, z, hx, _, hr⟩ := h
  refine ⟨hx, ?_⟩
  intro y hy
  rw [← reduced_total hy P, ← reduced_total hx P]
  exact sum_mono fun i hi => regime_best (hr i hi) (hy.1 i hi)

/-- Admissible orders for a one-unit increase or decrease in signed volume. -/
def up (A : Auction) (x : Vec) (i : Nat) : Prop :=
  (A.s i = 1 ∧ x i < A.q i) ∨ (A.s i = -1 ∧ 0 < x i)

def down (A : Auction) (x : Vec) (i : Nat) : Prop :=
  (A.s i = 1 ∧ 0 < x i) ∨ (A.s i = -1 ∧ x i < A.q i)

instance (A : Auction) (x : Vec) (i : Nat) : Decidable (A.up x i) := by
  unfold up; exact inferInstance

instance (A : Auction) (x : Vec) (i : Nat) : Decidable (A.down x i) := by
  unfold down; exact inferInstance

private def extreme (base : Int) (f : Vec) : Nat → Int
  | 0 => base
  | n+1 => max (extreme base f n) (f n)

private theorem extreme_spec (b : Int) (f : Vec) (n : Nat) :
    b ≤ extreme b f n ∧ (∀ i, i < n → f i ≤ extreme b f n) ∧
    (extreme b f n = b ∨ ∃ i, i < n ∧ extreme b f n = f i) := by
  induction n with
  | zero => simp [extreme]
  | succ n ih =>
    rw [extreme]
    refine ⟨by omega, ?_, ?_⟩
    · intro i hi
      by_cases h : i = n
      · subst i; omega
      have := ih.2.1 i (by omega)
      omega
    · by_cases h : extreme b f n ≤ f n
      · exact Or.inr ⟨n, by omega, by omega⟩
      rcases ih.2.2 with he | ⟨i,hi,he⟩
      · exact Or.inl (by omega)
      · exact Or.inr ⟨i, by omega, by omega⟩

def L_bound (A : Auction) (x : Vec) : Int :=
  extreme 0 (fun i => if A.up x i then A.p i else 0) A.n

def H_bound (A : Auction) (x : Vec) : Int :=
  -extreme (-A.pMax) (fun i => if A.down x i then -A.p i else -A.pMax) A.n

private theorem lower_spec (A : Auction) (x : Vec) :
    0 ≤ A.L_bound x ∧ (∀ i, i < A.n → A.up x i → A.p i ≤ A.L_bound x) ∧
    (A.L_bound x = 0 ∨ ∃ i, i < A.n ∧ A.up x i ∧ A.L_bound x = A.p i) := by
  unfold L_bound
  obtain ⟨lo,le,hit⟩ := extreme_spec 0 (fun i => if A.up x i then A.p i else 0) A.n
  refine ⟨lo, fun i hi hu => ?_, ?_⟩
  · simpa only [ite_eq_left hu] using le i hi
  rcases hit with he | ⟨i,hi,he⟩
  · exact Or.inl he
  by_cases hu : A.up x i
  · rw [ite_eq_left hu] at he; exact Or.inr ⟨i,hi,hu,he⟩
  · rw [ite_eq_right hu] at he; exact Or.inl he

private theorem upper_spec (A : Auction) (x : Vec) :
    A.H_bound x ≤ A.pMax ∧ (∀ i, i < A.n → A.down x i → A.H_bound x ≤ A.p i) ∧
    (A.H_bound x = A.pMax ∨ ∃ i, i < A.n ∧ A.down x i ∧ A.H_bound x = A.p i) := by
  unfold H_bound
  obtain ⟨hi,le,hit⟩ := extreme_spec (-A.pMax)
    (fun i => if A.down x i then -A.p i else -A.pMax) A.n
  refine ⟨by omega, fun i h hd => ?_, ?_⟩
  · have e := le i h
    rw [ite_eq_left hd] at e
    omega
  rcases hit with he | ⟨i,h,he⟩
  · exact Or.inl (by omega)
  by_cases hd : A.down x i
  · rw [ite_eq_left hd] at he; exact Or.inr ⟨i,h,hd,by omega⟩
  · rw [ite_eq_right hd] at he; exact Or.inl (by omega)

private def exchange (A : Auction) (x : Vec) (i j : Nat) : Vec :=
  fun k => x k + unitAt i (A.s i) k - unitAt j (A.s j) k

private theorem exchange_total (A : Auction) (x w : Vec) {i j : Nat}
    (hi : i < A.n) (hj : j < A.n) :
    A.total w (A.exchange x i j) = A.total w x + w i - w j := by
  have effect (k t : Nat) (ht : t < A.n) :
      w k * (A.s k * unitAt t (A.s t) k) = unitAt t (w t) k := by
    by_cases h : k = t
    · subst k
      rcases A.side t ht with e | e <;> simp [unitAt, e]
    · simp [unitAt, h]
  unfold total exchange
  calc
    _ = sumR A.n (fun k => w k * (A.s k * x k) + unitAt i (w i) k - unitAt j (w j) k) := by
      apply sumR_congr_ext
      intro k _
      rw [← effect k i hi, ← effect k j hj]
      grind only
    _ = _ := by rw [sumR_sub_ext, sumR_add_ext, sum_unit _ i hi, sum_unit _ j hj]

private theorem no_crossing {A : Auction} {x : Vec} (opt : A.Optimal x) {i j : Nat}
    (hi : i < A.n) (hj : j < A.n) (hu : A.up x i) (hd : A.down x j) :
    A.p i ≤ A.p j := by
  by_cases e : i = j
  · subst j; exact Int.le_refl _
  have hy : A.Feasible (A.exchange x i j) := by
    constructor
    · intro k hk
      have h := opt.1.1 k hk
      unfold exchange unitAt
      by_cases hki : k = i
      · subst k
        rw [ite_eq_left rfl, ite_eq_right e]
        unfold up at hu
        omega
      rw [ite_eq_right hki]
      by_cases hkj : k = j
      · subst k
        rw [ite_eq_left rfl]
        unfold down at hd
        omega
      rw [ite_eq_right hkj]
      omega
    · rw [exchange_total _ _ _ hi hj, opt.1.2]
      decide
  have he := opt.2 _ hy
  unfold welfare at he
  rw [exchange_total _ _ _ hi hj] at he
  omega

theorem clearing_interval {A : Auction} {x : Vec} (opt : A.Optimal x) :
    A.L_bound x ≤ A.H_bound x := by
  have hp := A.pMax_nonneg
  rcases (lower_spec A x).2.2 with h0 | ⟨i,hi,hu,hl⟩ <;>
    rcases (upper_spec A x).2.2 with hm | ⟨j,hj,hd,hh⟩
  · omega
  · have := A.price j hj; omega
  · have := A.price i hi; omega
  · have := no_crossing opt hi hj hu hd; omega

/-- Build the selector bits and shifted benefit without multiplier variables. -/
private theorem encode_regime (bits : Nat) (q x r : Int)
    (hx : 0 ≤ x ∧ x ≤ q) (hr : -(2^bits) ≤ r ∧ r < 2^bits)
    (hpos : 0 < r → x = q) (hneg : r < 0 → x = 0) :
    Regime bits q x r (if 0 < r then 1 else 0) (if r < 0 then 1 else 0)
      (q-x) (if r < 0 then r + 2^bits else r) := by
  by_cases hp : 0 < r
  · simp only [ite_eq_left hp, ite_eq_right (show ¬ r < 0 by omega)]
    have := hpos hp
    constructor <;> first | decide | omega | simp <;> omega
  by_cases hn : r < 0
  · simp only [ite_eq_right hp, ite_eq_left hn]
    have := hneg hn
    constructor <;> first | decide | omega | simp <;> omega
  · simp only [ite_eq_right hp, ite_eq_right hn]
    constructor <;> first | decide | omega | simp <;> omega

theorem kkt_necessary {A : Auction} {x : Vec} (opt : A.Optimal x) :
    A.L_bound x ≤ A.H_bound x ∧ ∃ a b u z, A.KKT x (A.L_bound x) a b u z := by
  have interval := clearing_interval opt
  obtain ⟨hlo,hu,_⟩ := lower_spec A x
  obtain ⟨hhi,hd,_⟩ := upper_spec A x
  let r := A.benefit (A.L_bound x)
  refine ⟨interval, fun i => if 0 < r i then 1 else 0, fun i => if r i < 0 then 1 else 0,
    fun i => A.q i - x i, fun i => if r i < 0 then r i + 2^A.bits else r i,
    opt.1, ⟨hlo, by omega⟩, ?_⟩
  intro i hi
  have hx := opt.1.1 i hi
  have hw := A.width
  have hp := A.price i hi
  have h1 := hu i hi
  have h2 := hd i hi
  unfold up at h1
  unfold down at h2
  apply encode_regime _ _ _ _ hx
  all_goals
    unfold benefit
    rcases A.side i hi with h | h <;> rw [h] <;> simp only [Int.one_mul, Int.neg_mul] <;> omega

end Auction

theorem kkt_auction_global_welfare_iff (A : Auction) (x : Vec) :
    A.Optimal x ↔ A.Certified x := by
  constructor
  · intro opt
    exact ⟨A.L_bound x, (Auction.kkt_necessary opt).2⟩
  · exact Auction.kkt_sufficient

/-- Even a feasible improvement of a single tick excludes every clearing price. -/
theorem tooth_suboptimal_fill_rejected {A : Auction} {x y : Vec}
    (hy : A.Feasible y) (gap : A.welfare x < A.welfare y) : ¬ A.Certified x := by
  intro h
  exact (Int.not_le.mpr gap) ((Auction.kkt_sufficient h).2 y hy)

private def tickBook : Auction where
  n := 2
  bits := 1
  pMax := 1
  q := fun _ => 1
  p := fun i => if i = 0 then 1 else 0
  s := fun i => if i = 0 then 1 else -1
  pMax_nonneg := by decide
  width := by decide
  capacity := fun _ _ => by decide
  price := by intro i _; split <;> decide
  side := by intro i _; split <;> decide

theorem tooth_one_tick_auction :
    ∃ (A : Auction) (x y : Vec), A.Feasible x ∧ A.Feasible y ∧
      A.welfare y = A.welfare x + 1 ∧ ¬ A.Certified x := by
  have hx : tickBook.Feasible (fun _ => 0) := ⟨fun _ _ => by simp [tickBook], by decide⟩
  have hy : tickBook.Feasible (fun _ => 1) := ⟨fun _ _ => by simp [tickBook], by decide⟩
  exact ⟨tickBook, _, _, hx, hy, by decide, tooth_suboptimal_fill_rejected hy (by decide)⟩

/-! ## Chvátal–Gomory cuts -/

def EuclideanRow (D t q r : Int) : Prop := t = D*q+r ∧ 0 ≤ r ∧ r < D

/-- Both positive and negative weighted coefficients have canonical witnesses. -/
theorem chvatal_gomory_divisions_complete {D : Int} (hD : 0 < D) (t : Int) :
    EuclideanRow D t (t/D) (t%D) := by
  have := Int.emod_add_mul_ediv t D
  exact ⟨by omega, Int.emod_nonneg _ (by omega), Int.emod_lt_of_pos _ hD⟩

def weightedColumn (m : Nat) (A : Mat) (u : Vec) (j : Nat) : Int :=
  sumR m fun r => u r * A r j

private theorem weighted_rows (m n : Nat) (A : Mat) (u x : Vec) :
    sumR n (fun j => weightedColumn m A u j * x j) =
    sumR m (fun r => u r * sumR n (fun j => A r j * x j)) := by
  unfold weightedColumn
  simp only [← sumR_mul_right_ext, ← sumR_mul_left_ext, Int.mul_assoc]
  rw [sum_swap]

/-- Column remainders may be dropped because x is nonnegative.
The RHS can then be rounded down because the new left side is integral. -/
theorem chvatal_gomory_cut_valid_over_Z {m n : Nat} {A : Mat} {u b x q rem : Vec}
    {D qrhs rrhs : Int} (hD : 0 < D)
    (rows : ∀ r, r < m → sumR n (fun j => A r j * x j) ≤ b r)
    (hx : ∀ j, j < n → 0 ≤ x j) (hu : ∀ r, r < m → 0 ≤ u r)
    (cols : ∀ j, j < n → EuclideanRow D (weightedColumn m A u j) (q j) (rem j))
    (rhs : EuclideanRow D (sumR m (fun r => u r * b r)) qrhs rrhs) :
    sumR n (fun j => q j * x j) ≤ qrhs := by
  have scaled : D * sumR n (fun j => q j * x j) ≤ D * qrhs + rrhs := by
    rw [← sumR_mul_left_ext, ← rhs.1]
    calc
      _ ≤ sumR n (fun j => weightedColumn m A u j * x j) := by
        apply sum_mono
        intro j hj
        obtain ⟨e,lo,_⟩ := cols j hj
        rw [← Int.mul_assoc, e]
        exact Int.mul_le_mul_of_nonneg_right (by omega) (hx j hj)
      _ = _ := weighted_rows m n A u x
      _ ≤ _ := sum_mono fun r hr => Int.mul_le_mul_of_nonneg_left (rows r hr) (hu r hr)
  have hrem := rhs.2.2
  by_cases h : sumR n (fun j => q j * x j) ≤ qrhs
  · exact h
  have h1 := Int.mul_le_mul_of_nonneg_left
    (show qrhs + 1 ≤ sumR n (fun j => q j * x j) by omega) (Int.le_of_lt hD)
  rw [Int.mul_add, Int.mul_one] at h1
  omega

/-- With a negative variable the row x ≤ −1 at x = −1 is valid, but
rounding both sides after division by two would demand 0 ≤ −1. -/
theorem tooth_cut_requires_nonnegative_variables :
    ∃ x A b q t : Int, x < 0 ∧ A*x ≤ b ∧ EuclideanRow 2 A q 1 ∧
      EuclideanRow 2 b t 1 ∧ t < q*x := by
  refine ⟨-1, 1, -1, 0, -1, ?_⟩
  unfold EuclideanRow
  decide +kernel

/-! ## Three replicated views

The domain is the actual interval of canonical representatives. Uniform
sampling is modeled by counting each pair of independent masks once.
-/

abbrev Residue (p : Int) := {x : Int // 0 ≤ x ∧ x < p}
abbrev SharePair (p : Int) := Residue p × Residue p

def residue {p : Int} (hp : 0 < p) (x : Int) : Residue p :=
  ⟨x % p, Int.emod_nonneg x (by omega), Int.emod_lt_of_pos x hp⟩

def shareBC {p : Int} (hp : 0 < p) (w : Int) (t : SharePair p) : SharePair p :=
  (t.2, residue hp (w - t.1.val - t.2.val))

def shareCA {p : Int} (hp : 0 < p) (w : Int) (t : SharePair p) : SharePair p :=
  (residue hp (w - t.1.val - t.2.val), t.1)

/-- Every output has precisely one input, expressed without a cardinality library. -/
def OnePreimage {α : Type} (f : α → α) : Prop :=
  ∀ y, ∃ x, f x = y ∧ ∀ z, f z = y → z = x

private theorem one_of_inverse {α : Type} (f g : α → α)
    (hgf : ∀ t, g (f t) = t) (hfg : ∀ t, f (g t) = t) : OnePreimage f := by
  intro y
  refine ⟨g y, hfg y, ?_⟩
  intro z hz
  rw [← hz, hgf]

theorem replicated_3server_pair_bijection {p : Int} (hp : 0 < p) (w : Int) :
    OnePreimage (fun t : SharePair p => t) ∧
    OnePreimage (shareBC hp w) ∧ OnePreimage (shareCA hp w) := by
  have hcb (t : SharePair p) : shareCA hp w (shareBC hp w t) = t := by
    refine Prod.ext (Subtype.ext ?_) rfl
    change (w - t.2.val - (w - t.1.val - t.2.val) % p) % p = t.1.val
    rw [Int.sub_emod_emod, show w - t.2.val - (w - t.1.val - t.2.val) = t.1.val by omega]
    exact Int.emod_eq_of_lt t.1.property.1 t.1.property.2
  have hbc (t : SharePair p) : shareBC hp w (shareCA hp w t) = t := by
    refine Prod.ext rfl (Subtype.ext ?_)
    change (w - (w - t.1.val - t.2.val) % p - t.1.val) % p = t.2.val
    rw [show w - (w - t.1.val - t.2.val) % p - t.1.val =
        w - t.1.val - (w - t.1.val - t.2.val) % p by omega, Int.sub_emod_emod,
      show w - t.1.val - (w - t.1.val - t.2.val) = t.2.val by omega]
    exact Int.emod_eq_of_lt t.2.property.1 t.2.property.2
  exact ⟨fun y => ⟨y,rfl,fun _ h => h⟩, one_of_inverse _ _ hcb hbc,
    one_of_inverse _ _ hbc hcb⟩

def workerView {p : Int} (hp : 0 < p) (w : Int) (worker : Fin 3) : SharePair p → SharePair p :=
  if worker.val = 0 then id else if worker.val = 1 then shareBC hp w else shareCA hp w

def viewCount {p : Int} (hp : 0 < p) (w : Int) (worker : Fin 3) (y : SharePair p) : Int :=
  sumR p.toNat fun i => sumR p.toNat fun j =>
    if workerView hp w worker (residue hp i, residue hp j) = y then 1 else 0

private theorem sum_indicator (n r : Nat) (hr : r < n) :
    sumR n (fun i => if i = r then 1 else 0) = 1 :=
  sum_unit n r hr 1

private theorem residue_index {p : Int} (hp : 0 < p) (a : Residue p) (i : Nat)
    (hi : i < p.toNat) : residue hp i = a ↔ i = a.val.toNat := by
  have ha := a.property
  have e : (residue hp i).val = (i : Int) := Int.emod_eq_of_lt (by omega) (by omega)
  constructor
  · intro h; rw [h] at e; omega
  · intro h; apply Subtype.ext; omega

/-- Each of the p² worker views occurs once for each witness.
The conditional mass is thus 1/p², independently of the witness prior. -/
theorem replicated_single_worker_uniform {p : Int} (hp : 0 < p) (w : Int)
    (worker : Fin 3) (y : SharePair p) : viewCount hp w worker y = 1 := by
  obtain ⟨h0,h1,h2⟩ := replicated_3server_pair_bijection hp w
  have one : OnePreimage (workerView hp w worker) := by
    unfold workerView
    split
    · exact h0
    · split
      · exact h1
      · exact h2
  obtain ⟨⟨a,b⟩,hit,uniq⟩ := one y
  have ha := a.property
  have hb := b.property
  unfold viewCount
  conv => rhs; rw [← sum_indicator p.toNat a.val.toNat (by omega)]
  apply sumR_congr_ext
  intro i hi
  have h (j : Nat) (hj : j < p.toNat) :
      workerView hp w worker (residue hp i, residue hp j) = y ↔
        i = a.val.toNat ∧ j = b.val.toNat := by
    rw [← residue_index hp a i hi, ← residue_index hp b j hj]
    constructor
    · intro he
      exact Prod.mk.inj (uniq _ he)
    · rintro ⟨e1,e2⟩
      rw [e1,e2]
      exact hit
  by_cases hi' : i = a.val.toNat
  · rw [ite_eq_left hi']
    conv => rhs; rw [← sum_indicator p.toNat b.val.toNat (by omega)]
    apply sumR_congr_ext
    intro j hj
    have he := h j hj
    rw [and_iff_right hi'] at he
    simp only [he]
  · rw [ite_eq_right hi']
    conv => rhs; rw [← sum_zero p.toNat]
    apply sumR_congr_ext
    intro j hj
    exact ite_eq_right fun he => hi' ((h j hj).mp he).1

/-- The one-worker restriction matters. The first two adjacent views
recover the witness residue exactly. -/
theorem tooth_two_worker_views_reconstruct {p : Int} (hp : 0 < p)
    (w : Int) (t : SharePair p) :
    (t.1.val + t.2.val + (shareBC hp w t).2.val) % p = w % p := by
  change (t.1.val + t.2.val + (w - t.1.val - t.2.val) % p) % p = w % p
  rw [Int.add_emod_emod, show t.1.val + t.2.val + (w - t.1.val - t.2.val) = w by omega]

/-! ## Replicated Gram reconstruction

As in Extraction, matrices are indexed by column and then by row.
All equalities below hold entrywise, including off-diagonal entries.
-/

def workerGram (N : Nat) (X U : Mat) (j k : Nat) : Int :=
  ip N (X j) (X k) + ip N (X j) (U k) + ip N (U j) (X k)

def traceSum (X Y Z : Mat) : Mat := fun j r => X j r + Y j r + Z j r

theorem replicated_gram_cycle_identity (N : Nat) (X Y Z : Mat) (j k : Nat) :
    workerGram N X Y j k + workerGram N Y Z j k + workerGram N Z X j k =
      ip N (traceSum X Y Z j) (traceSum X Y Z k) := by
  unfold workerGram ip traceSum
  simp only [← sumR_add_ext]
  apply sumR_congr_ext
  intro r _
  grind only

/-- The implementation forms H = Xᵀ(X+2U) before symmetrization. -/
def workerH (N : Nat) (X U : Mat) (j k : Nat) : Int :=
  ip N (X j) (fun r => X k r + 2 * U k r)

theorem workerGram_symmetrize_odd {p : Int} (odd : p % 2 = 1)
    (N : Nat) (X U : Mat) (j k : Nat) :
    ((p+1)/2 * (workerH N X U j k + workerH N X U k j)) % p =
    workerGram N X U j k % p := by
  have he : workerH N X U j k + workerH N X U k j = 2 * workerGram N X U j k := by
    unfold workerH workerGram ip
    simp only [← sumR_add_ext, ← sumR_mul_left_ext]
    apply sumR_congr_ext
    intro r _
    grind only
  rw [he, ← Int.mul_assoc, show (p+1)/2 * 2 = 1+p by omega, Int.add_mul,
    Int.one_mul, Int.add_mul_emod_self_left]

private theorem sum_mod_congr {p : Int} {N : Nat} {f g : Vec}
    (h : ∀ i, i < N → f i % p = g i % p) : sumR N f % p = sumR N g % p := by
  induction N with
  | zero => rfl
  | succ n ih =>
    rw [sumR, sumR, Int.add_emod, Int.add_emod (sumR n g),
      ih (fun i hi => h i (by omega)), h n (by omega)]

def assembledGram (p : Int) (N : Nat) (X Y Z : Mat) (j k : Nat) : Int :=
  (workerGram N X Y j k % p + workerGram N Y Z j k % p + workerGram N Z X j k % p) % p

/-- Reduction is allowed independently at each worker. Only modular
reconstruction of V is required, including any public affine offset. -/
theorem replicated_gram_mod_p {p : Int} {N : Nat} {X Y Z V : Mat}
    (shares : ∀ j r, r < N → traceSum X Y Z j r % p = V j r % p) (j k : Nat) :
    assembledGram p N X Y Z j k = ip N (V j) (V k) % p := by
  unfold assembledGram
  rw [← Int.emod_add_emod, ← Int.add_emod (workerGram N X Y j k) (workerGram N Y Z j k),
    ← Int.add_emod, replicated_gram_cycle_identity]
  apply sum_mod_congr
  intro r hr
  rw [Int.mul_emod, shares j r hr, shares k r hr, ← Int.mul_emod]

/-- Binary traces with fewer than p rows even reconstruct the unreduced Gram. -/
theorem replicated_binary_gram_exact {p : Int} {N : Nat} {X Y Z V : Mat}
    (hN : (N : Int) < p)
    (shares : ∀ j r, r < N → traceSum X Y Z j r % p = V j r % p)
    (bits : ∀ j r, r < N → V j r = 0 ∨ V j r = 1) (j k : Nat) :
    assembledGram p N X Y Z j k = ip N (V j) (V k) := by
  rw [replicated_gram_mod_p shares]
  have ht (r : Nat) (hr : r < N) : 0 ≤ V j r * V k r ∧ V j r * V k r ≤ 1 := by
    rcases bits j r hr with h | h <;> rcases bits k r hr with g | g <;> rw [h,g] <;> decide
  apply Int.emod_eq_of_lt
  · rw [← sum_zero N]
    exact sum_mono fun r hr => (ht r hr).1
  · have hu : ip N (V j) (V k) ≤ sumR N (fun _ => 1) :=
      sum_mono fun r hr => (ht r hr).2
    rw [sum_const, Int.mul_one] at hu
    omega

/-- The actual three shares, with the third drawn from the BC view. -/
def shareTraces {p : Int} (hp : 0 < p) (V : Mat) (masks : Nat → Nat → SharePair p) :
    Mat × Mat × Mat :=
  (fun j r => (masks j r).1.val,
   fun j r => (masks j r).2.val,
   fun j r => (shareBC hp (V j r) (masks j r)).2.val)

/-- From two masks per entry to the three reduced worker contributions.
There is no premise about the distribution or correctness of the masks. -/
theorem replicated_gram_of_shares {p : Int} (hp : 0 < p) (N : Nat) (V : Mat)
    (masks : Nat → Nat → SharePair p) (j k : Nat) :
    let T := shareTraces hp V masks
    assembledGram p N T.1 T.2.1 T.2.2 j k = ip N (V j) (V k) % p := by
  exact replicated_gram_mod_p (X := (shareTraces hp V masks).1)
    (Y := (shareTraces hp V masks).2.1) (Z := (shareTraces hp V masks).2.2)
    (V := V) (N := N) (p := p)
    (fun i r _ => tooth_two_worker_views_reconstruct hp (V i r) (masks i r)) j k

end PositiveConeGram.Gadgets
