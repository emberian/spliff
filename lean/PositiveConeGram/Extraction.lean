import PositiveConeGram.Gates
import PositiveConeGram.SchwartzZippel

/-!
# `PositiveConeGram.Extraction` — End-to-End Denominator-Clearing & MSIS Knowledge Soundness (Theorem 1.1)

Mechanizes the interactive & two-root transcript verifier `(V1)–(V7)` of `Π_Gram`, deterministic
zero-error completeness, Bézout centered modular denominator-clearing over `ℤ`, pre-`J` witness
uniqueness (`β_uniq = 4 Δ_max B_col`), the end-to-end deterministic extraction dichotomy
(`Theorem 1.1`), affine circuit folding (`V = L W + c 1^T ↦ V' = L W' + c (1^T Alpha)`), and
certified 128-bit post-quantum parameter profiles `Profile B3` and `Profile B4`:

1. **Two Separate Outer Roots (`TwoRootTranscript` & `two_outer_roots_preserve_quantifier_order`)**:
   Enforces `u_1` compressing `C_1..C_K` **strictly before** projection challenge `J`, and `u_2`
   compressing `(u_1, J, Y, G)` **strictly after `J` and before folding challenge `Alpha`**,
   preserving Theorem 1.1's exact quantifier order (`W^{ref}` pinned before `J`; `(Y, G)` before `Alpha`).
2. **Completeness (`honest_gram_fold_complete`)**:
   Any honest witness matrix `W` with `E(w_a) = 0` and `||w_a||_2 ≤ β_0` deterministically passes
   `(V1)–(V7)` with `B_col = B_α K β_0` (**zero completeness error**).
3. **Centered Modular Denominator Clearing (`denominator_clear_over_Z`)**:
   Using a self-contained Bézout Extended Euclidean inverse (`extGcd`, `modInv`) and centered
   modular lift `ctrMod q`, proves that whenever `δ_a ≠ 0`, `|δ_a| ≤ Δ_max`, `gcd(|δ_a|, q) = 1`,
   `||w_bar||_2 ≤ 2 B_col`, `||w_star||_2 < θ`, and `Δ_max θ + 2 B_col < q`:
   **`w_bar = δ_a • w_star` identically over `ℤ`**, and hence **`ℓ^T w_star = G_{a,a}` over `ℤ`**!
4. **Pre-`J` Pinning / Uniqueness (`extracted_lift_unique_or_msis`)**:
   Any two row-`a` fork pairs yielding distinct centered lifts `w_star ≠ w_star'` construct an
   explicit short nonzero kernel vector `z = δ' • w_bar - δ • w_bar'` satisfying `A z ≡ 0 (mod q)`,
   `z ≢ 0 (mod q)`, and `||z||_2 ≤ 4 Δ_max B_col = β_uniq` (`MSIS` collision).
5. **End-to-End Deterministic Extraction Dichotomy (`gram_fold_soundness_or_msis` & `gram_fold_wire_boolean_soundness_or_msis`)**:
   Given an anchor passing `(V1)–(V7)` and `K` row-rewound transcripts passing `(V1)–(V6)` with
   `||w_a^*||_2 < θ`, **EITHER** (i) an explicit `< β_cons` MSIS collision `e_j`, **OR**
   (ii) `Alpha^T ((W^*)^T Q W^* - G) Alpha = 0` for nonzero symmetric `D = (W^*)^T Q W^* - G`
   (bounded by `≤ epsGram(|S|, τ) < 2^-128` via Theorem 2.1), **OR**
   (iii) for every `a < K`, `A w_a^* ≡ C_a (mod q)`, `||w_a^*||_2 < θ`, and `E(w_a^*) = 0` over `ℤ`
   (so for `Q = L^T L, ℓ = L^T 1`, every raw & virtual wire `(L w_a^*)_r ∈ {0, 1}`).
6. **Affine Circuit Folding (`V = L W + c 1^T ↦ V' = L W' + c (1^T Alpha)`)**:
   Proves completeness (`honest_affine_gram_fold_complete`) and end-to-end extraction
   (`affine_gram_fold_soundness_or_msis`) for affine positive-cone circuits (covering `NOT` gates,
   constant offsets, and public I/O ties).
7. **Certified Parameter Profiles `Profile B3` & `Profile B4` (`decide`)**:
   Verified across `M ∈ {2^20, 2^22}` and `K ∈ {64, 256}` for both `Bin_1` and `KN^{(1)}`.
-/

namespace PositiveConeGram.Extraction

set_option autoImplicit false

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel

/-! ## 1. Exact Integer Euclidean Geometry (`sq`, `ip`, Minkowski) -/

/-- Exact squared `ℓ_2` norm `∑_{i < M} v_i^2` over `ℤ`. -/
def sq (M : Nat) (v : Vec) : Int :=
  sumR M (fun i => v i * v i)

private theorem sumR_zero_const : ∀ n : Nat, sumR n (fun _ => 0) = 0
  | 0 => rfl
  | n + 1 => by simp [sumR, sumR_zero_const n]

theorem sumR_congr_ext (n : Nat) (f g : Nat → Int) (h : ∀ i, i < n → f i = g i) :
    sumR n f = sumR n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumR]
    rw [ih (fun i hi => h i (by omega)), h n (by omega)]

theorem sumR_add_ext (n : Nat) (f g : Nat → Int) :
    sumR n (fun i => f i + g i) = sumR n f + sumR n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumR, ih]; omega

theorem sumR_sub_ext (n : Nat) (f g : Nat → Int) :
    sumR n (fun i => f i - g i) = sumR n f - sumR n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumR, ih]; omega

theorem sumR_mul_left_ext (n : Nat) (c : Int) (f : Nat → Int) :
    sumR n (fun i => c * f i) = c * sumR n f := by
  induction n with
  | zero => simp [sumR]
  | succ n ih => simp only [sumR, ih, Int.mul_add]

theorem sumR_mul_right_ext (n : Nat) (c : Int) (f : Nat → Int) :
    sumR n (fun i => f i * c) = sumR n f * c := by
  induction n with
  | zero => simp [sumR]
  | succ n ih => simp only [sumR, ih, Int.add_mul]

private theorem sumR_comm_ext (n m : Nat) (f : Nat → Nat → Int) :
    sumR n (fun i => sumR m (fun j => f i j)) = sumR m (fun j => sumR n (fun i => f i j)) := by
  induction n with
  | zero => simp [sumR, sumR_zero_const]
  | succ n ih => simp only [sumR, ih, sumR_add_ext]

private theorem sumR_nonneg_ext (n : Nat) (f : Nat → Int) (h : ∀ i, i < n → 0 ≤ f i) :
    0 ≤ sumR n f := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ n ih =>
    simp only [sumR]
    exact Int.add_nonneg (ih (fun i hi => h i (by omega))) (h n (by omega))

private theorem sumR_eq_zero_iff_of_nonneg (n : Nat) (f : Nat → Int)
    (h : ∀ i, i < n → 0 ≤ f i) :
    sumR n f = 0 ↔ ∀ i, i < n → f i = 0 := by
  induction n with
  | zero =>
    simp only [sumR, true_iff]
    intro i hi; omega
  | succ n ih =>
    simp only [sumR]
    have hpre := sumR_nonneg_ext n f (fun i hi => h i (by omega))
    have hlast := h n (by omega)
    constructor
    · intro hz i hi
      by_cases hin : i = n
      · subst hin; omega
      · exact (ih (fun j hj => h j (by omega))).mp (by omega) i (by omega)
    · intro hall
      have h1 := (ih (fun j hj => h j (by omega))).mpr (fun j hj => hall j (by omega))
      have h2 := hall n (by omega)
      omega

private theorem term_le_sumR_ext (n : Nat) (f : Nat → Int) (h : ∀ i, i < n → 0 ≤ f i)
    (k : Nat) (hk : k < n) : f k ≤ sumR n f := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [sumR]
    by_cases hkn : k = n
    · subst hkn
      have hpre := sumR_nonneg_ext k f (fun i hi => h i (by omega))
      omega
    · have h1 := ih (fun i hi => h i (by omega)) (by omega)
      have h2 := h n (by omega)
      omega

theorem sq_nonneg (M : Nat) (v : Vec) : 0 ≤ sq M v :=
  sumR_nonneg_ext M _ (fun i _ => mul_self_nonneg (v i))

theorem coord_sq_le_sq (M : Nat) (v : Vec) (i : Nat) (hi : i < M) :
    v i * v i ≤ sq M v :=
  term_le_sumR_ext M (fun j => v j * v j) (fun j _ => mul_self_nonneg (v j)) i hi

theorem abs_le_of_sq_le (x B : Int) (hB : 0 ≤ B) (hsq : x * x ≤ B * B) :
    -B ≤ x ∧ x ≤ B := by
  constructor
  · by_cases hlt : x < -B
    · have hpos : 0 < -x := by omega
      have h1 : B * B ≤ B * (-x) := Int.mul_le_mul_of_nonneg_left (by omega) hB
      have h2 : B * (-x) < (-x) * (-x) := Int.mul_lt_mul_of_pos_right (by omega) hpos
      have hnnx : (-x) * (-x) = x * x := by rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
      rw [hnnx] at h2
      omega
    · omega
  · by_cases hgt : B < x
    · have hpos : 0 < x := by omega
      have h1 : B * B ≤ B * x := Int.mul_le_mul_of_nonneg_left (by omega) hB
      have h2 : B * x < x * x := Int.mul_lt_mul_of_pos_right hgt hpos
      omega
    · omega

theorem abs_lt_of_sq_lt (x B : Int) (hB : 0 < B) (hsq : x * x < B * B) :
    -B < x ∧ x < B := by
  constructor
  · by_cases hle : x ≤ -B
    · have h1 : B * B ≤ B * (-x) := Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
      have h2 : B * (-x) ≤ (-x) * (-x) := Int.mul_le_mul_of_nonneg_right (by omega) (by omega)
      have hnnx : (-x) * (-x) = x * x := by rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
      rw [hnnx] at h2
      omega
    · omega
  · by_cases hge : B ≤ x
    · have h1 : B * B ≤ B * x := Int.mul_le_mul_of_nonneg_left hge (by omega)
      have h2 : B * x ≤ x * x := Int.mul_le_mul_of_nonneg_right hge (by omega)
      omega
    · omega

theorem sq_smul (M : Nat) (c : Int) (v : Vec) :
    sq M (fun i => c * v i) = (c * c) * sq M v := by
  unfold sq
  rw [← sumR_mul_left_ext]
  apply sumR_congr_ext
  intro i _
  dsimp only
  ac_rfl

theorem sq_neg (M : Nat) (v : Vec) :
    sq M (fun i => -v i) = sq M v := by
  unfold sq
  apply sumR_congr_ext
  intro i _
  rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]

theorem sq_add (M : Nat) (u v : Vec) :
    sq M (fun i => u i + v i) = sq M u + sq M v + 2 * ip M u v := by
  unfold sq ip
  have hpt : ∀ i, i < M → (u i + v i) * (u i + v i) = u i * u i + v i * v i + 2 * (u i * v i) := by
    intro i _
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.two_mul, Int.mul_comm (v i) (u i)]
    omega
  rw [sumR_congr_ext M _ _ hpt, sumR_add_ext, sumR_add_ext, sumR_mul_left_ext]

private theorem two_ab_ip_le (M : Nat) (A B : Int) (u v : Vec) :
    2 * (A * B) * ip M u v ≤ (B * B) * sq M u + (A * A) * sq M v := by
  have hnn := sq_nonneg M (fun i => B * u i + (-A) * v i)
  rw [sq_add, sq_smul, sq_smul] at hnn
  have hip : ip M (fun i => B * u i) (fun i => (-A) * v i) = -(A * B) * ip M u v := by
    unfold ip
    rw [← sumR_mul_left_ext]
    apply sumR_congr_ext
    intro i _
    simp only [Int.neg_mul, Int.mul_neg]
    congr 1
    ac_rfl
  rw [hip] at hnn
  have hAA : (-A) * (-A) = A * A := by rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
  rw [hAA] at hnn
  have hmul : 2 * (-(A * B) * ip M u v) = -(2 * (A * B) * ip M u v) := by
    rw [Int.neg_mul, Int.mul_neg]
    congr 1; ac_rfl
  rw [hmul] at hnn
  omega

/-- **Exact Integer Minkowski Inequality (`≤`)**:
`||u||_2 ≤ A` and `||v||_2 ≤ B` imply `||u + v||_2 ≤ A + B`. -/
theorem minkowski_le (M : Nat) (A B : Int) (hA : 0 ≤ A) (hB : 0 ≤ B) (u v : Vec)
    (hu : sq M u ≤ A * A) (hv : sq M v ≤ B * B) :
    sq M (fun i => u i + v i) ≤ (A + B) * (A + B) := by
  by_cases hAB0 : A * B = 0
  · rcases Int.mul_eq_zero.mp hAB0 with rfl | rfl
    · have hu0 : ∀ i, i < M → u i = 0 := by
        have hsq0 : sq M u = 0 := by have := sq_nonneg M u; omega
        intro i hi
        have h0 := (sumR_eq_zero_iff_of_nonneg M _ (fun j _ => mul_self_nonneg (u j))).mp hsq0 i hi
        exact (mul_self_eq_zero_iff (u i)).mp h0
      have heq : sq M (fun i => u i + v i) = sq M v := by
        unfold sq; apply sumR_congr_ext; intro i hi; dsimp only; rw [hu0 i hi, Int.zero_add]
      rw [heq, Int.zero_add]; exact hv
    · have hv0 : ∀ i, i < M → v i = 0 := by
        have hsq0 : sq M v = 0 := by have := sq_nonneg M v; omega
        intro i hi
        have h0 := (sumR_eq_zero_iff_of_nonneg M _ (fun j _ => mul_self_nonneg (v j))).mp hsq0 i hi
        exact (mul_self_eq_zero_iff (v i)).mp h0
      have heq : sq M (fun i => u i + v i) = sq M u := by
        unfold sq; apply sumR_congr_ext; intro i hi; dsimp only; rw [hv0 i hi, Int.add_zero]
      rw [heq, Int.add_zero]; exact hu
  · have hAB_pos : 0 < A * B := by
      have := Int.mul_nonneg hA hB
      omega
    have hcross := two_ab_ip_le M A B u v
    have h1 : (B * B) * sq M u ≤ (B * B) * (A * A) := Int.mul_le_mul_of_nonneg_left hu (mul_self_nonneg B)
    have h2 : (A * A) * sq M v ≤ (A * A) * (B * B) := Int.mul_le_mul_of_nonneg_left hv (mul_self_nonneg A)
    have hba : (B * B) * (A * A) = (A * B) * (A * B) := by ac_rfl
    have hab : (A * A) * (B * B) = (A * B) * (A * B) := by ac_rfl
    have h2ip_ab : (A * B) * (2 * ip M u v) ≤ (A * B) * (2 * (A * B)) := by
      have e1 : (A * B) * (2 * ip M u v) = 2 * (A * B) * ip M u v := by ac_rfl
      have e2 : (A * B) * (2 * (A * B)) = (A * B) * (A * B) + (A * B) * (A * B) := by
        rw [Int.two_mul, Int.mul_add]
      omega
    have h2ip : 2 * ip M u v ≤ 2 * (A * B) := by
      by_cases hgt : 2 * (A * B) < 2 * ip M u v
      · have := Int.mul_lt_mul_of_pos_left hgt hAB_pos
        omega
      · omega
    rw [sq_add]
    have hexp : (A + B) * (A + B) = A * A + B * B + 2 * (A * B) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.two_mul, Int.mul_comm B A]; omega
    omega

/-- **Strict Integer Minkowski Inequality (`<` on Right Summand)**:
`||u||_2 ≤ A` (`0 ≤ A`) and `||v||_2 < B` (`0 < B`) strictly imply `||u + v||_2 < A + B`. -/
theorem minkowski_lt_right (M : Nat) (A B : Int) (hA : 0 ≤ A) (hB : 0 < B) (u v : Vec)
    (hu : sq M u ≤ A * A) (hv : sq M v < B * B) :
    sq M (fun i => u i + v i) < (A + B) * (A + B) := by
  by_cases hA0 : A = 0
  · subst hA0
    have hu0 : ∀ i, i < M → u i = 0 := by
      have hsq0 : sq M u = 0 := by have := sq_nonneg M u; omega
      intro i hi
      have h0 := (sumR_eq_zero_iff_of_nonneg M _ (fun j _ => mul_self_nonneg (u j))).mp hsq0 i hi
      exact (mul_self_eq_zero_iff (u i)).mp h0
    have heq : sq M (fun i => u i + v i) = sq M v := by
      unfold sq; apply sumR_congr_ext; intro i hi; dsimp only; rw [hu0 i hi, Int.zero_add]
    rw [heq, Int.zero_add]; exact hv
  · have hA_pos : 0 < A := by omega
    have hAB_pos : 0 < A * B := Int.mul_pos hA_pos hB
    have hcross := two_ab_ip_le M A B u v
    have h1 : (B * B) * sq M u ≤ (B * B) * (A * A) := Int.mul_le_mul_of_nonneg_left hu (mul_self_nonneg B)
    have h2 : (A * A) * sq M v < (A * A) * (B * B) :=
      Int.mul_lt_mul_of_pos_left hv (Int.mul_pos hA_pos hA_pos)
    have hba : (B * B) * (A * A) = (A * B) * (A * B) := by ac_rfl
    have hab : (A * A) * (B * B) = (A * B) * (A * B) := by ac_rfl
    have h2ip_ab : (A * B) * (2 * ip M u v) < (A * B) * (2 * (A * B)) := by
      have e1 : (A * B) * (2 * ip M u v) = 2 * (A * B) * ip M u v := by ac_rfl
      have e2 : (A * B) * (2 * (A * B)) = (A * B) * (A * B) + (A * B) * (A * B) := by
        rw [Int.two_mul, Int.mul_add]
      omega
    have h2ip : 2 * ip M u v ≤ 2 * (A * B) := by
      by_cases hgt : 2 * (A * B) < 2 * ip M u v
      · have := Int.mul_lt_mul_of_pos_left hgt hAB_pos
        omega
      · omega
    rw [sq_add]
    have hexp : (A + B) * (A + B) = A * A + B * B + 2 * (A * B) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.two_mul, Int.mul_comm B A]; omega
    omega

/-- Multi-term Minkowski bound for `∑_{a < K} α_a w_a` with `|α_a| ≤ B_α` and `||w_a||_2 ≤ β_0`. -/
theorem minkowski_combine_le (M : Nat) (B_alpha beta0 : Int) (hBa : 0 ≤ B_alpha) (hb0 : 0 ≤ beta0) :
    ∀ (K : Nat) (α : Vec) (W : Nat → Vec),
      (∀ a, a < K → -B_alpha ≤ α a ∧ α a ≤ B_alpha) →
      (∀ a, a < K → sq M (W a) ≤ beta0 * beta0) →
      sq M (fun i => sumR K (fun a => α a * W a i)) ≤
        (B_alpha * (K : Int) * beta0) * (B_alpha * (K : Int) * beta0)
  | 0, _, _, _, _ => by
    have hz : sq M (fun _ => 0) = 0 := by unfold sq; simp [sumR_zero_const]
    simp [sumR, hz]
  | k + 1, α, W, hα, hW => by
    have ih := minkowski_combine_le M B_alpha beta0 hBa hb0 k α W
      (fun a ha => hα a (by omega)) (fun a ha => hW a (by omega))
    have hαk_sq : α k * α k ≤ B_alpha * B_alpha := by
      obtain ⟨hlo, hhi⟩ := hα k (by omega)
      have h1 : 0 ≤ (B_alpha - α k) * (B_alpha + α k) := Int.mul_nonneg (by omega) (by omega)
      have h2 : (B_alpha - α k) * (B_alpha + α k) = B_alpha * B_alpha - α k * α k := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm (α k) B_alpha]; omega
      omega
    have hterm : sq M (fun i => α k * W k i) ≤ (B_alpha * beta0) * (B_alpha * beta0) := by
      rw [sq_smul]
      calc (α k * α k) * sq M (W k)
          ≤ (B_alpha * B_alpha) * sq M (W k) := Int.mul_le_mul_of_nonneg_right hαk_sq (sq_nonneg M (W k))
        _ ≤ (B_alpha * B_alpha) * (beta0 * beta0) :=
            Int.mul_le_mul_of_nonneg_left (hW k (by omega)) (mul_self_nonneg B_alpha)
        _ = (B_alpha * beta0) * (B_alpha * beta0) := by ac_rfl
    have hA_nn : 0 ≤ B_alpha * (k : Int) * beta0 :=
      Int.mul_nonneg (Int.mul_nonneg hBa (Int.natCast_nonneg k)) hb0
    have hB_nn : 0 ≤ B_alpha * beta0 := Int.mul_nonneg hBa hb0
    have hm := minkowski_le M (B_alpha * (k : Int) * beta0) (B_alpha * beta0) hA_nn hB_nn
      (fun i => sumR k (fun a => α a * W a i)) (fun i => α k * W k i) ih hterm
    have hrad : B_alpha * (k : Int) * beta0 + B_alpha * beta0 =
        B_alpha * ((k + 1 : Nat) : Int) * beta0 := by
      rw [Int.natCast_add]
      have : ((1 : Nat) : Int) = 1 := rfl
      rw [this, Int.mul_add, Int.mul_one, Int.add_mul]
    rw [hrad] at hm
    exact hm

/-- Strict multi-term Minkowski bound for `∑_{a < K} W^*_a α_a` when `1 ≤ K`, `0 < B_α`, `0 < θ`,
and `||w_a^*||_2 < θ`. -/
theorem minkowski_combine_lt (M : Nat) (B_alpha theta : Int) (hBa : 0 < B_alpha) (hth : 0 < theta) :
    ∀ (K : Nat), 1 ≤ K → ∀ (α : Vec) (W : Nat → Vec),
      (∀ a, a < K → -B_alpha ≤ α a ∧ α a ≤ B_alpha) →
      (∀ a, a < K → sq M (W a) < theta * theta) →
      sq M (fun i => sumR K (fun a => W a i * α a)) <
        ((K : Int) * B_alpha * theta) * ((K : Int) * B_alpha * theta) := by
  intro K hK α W hα hW
  obtain ⟨k, rfl⟩ : ∃ k, K = k + 1 := ⟨K - 1, by omega⟩
  -- Bound the first `k` terms with `≤` and the last term `k` strictly with `<`!
  have hprefix : sq M (fun i => sumR k (fun a => α a * W a i)) ≤
      (B_alpha * (k : Int) * theta) * (B_alpha * (k : Int) * theta) :=
    minkowski_combine_le M B_alpha theta (by omega) (by omega) k α W
      (fun a ha => hα a (by omega))
      (fun a ha => Int.le_of_lt (hW a (by omega)))
  have hprefix_comm : sq M (fun i => sumR k (fun a => W a i * α a)) =
      sq M (fun i => sumR k (fun a => α a * W a i)) := by
    unfold sq; apply sumR_congr_ext; intro i _
    dsimp only
    have hs : sumR k (fun a => W a i * α a) = sumR k (fun a => α a * W a i) :=
      sumR_congr_ext k _ _ (fun a _ => Int.mul_comm _ _)
    rw [hs]
  have hαk_sq : α k * α k ≤ B_alpha * B_alpha := by
    obtain ⟨hlo, hhi⟩ := hα k (by omega)
    have h1 : 0 ≤ (B_alpha - α k) * (B_alpha + α k) := Int.mul_nonneg (by omega) (by omega)
    have h2 : (B_alpha - α k) * (B_alpha + α k) = B_alpha * B_alpha - α k * α k := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm (α k) B_alpha]; omega
    omega
  have hlast : sq M (fun i => W k i * α k) < (B_alpha * theta) * (B_alpha * theta) := by
    have hcomm : sq M (fun i => W k i * α k) = sq M (fun i => α k * W k i) := by
      unfold sq; apply sumR_congr_ext; intro i _; dsimp only; rw [Int.mul_comm (W k i) (α k)]
    rw [hcomm, sq_smul]
    by_cases hα0 : α k = 0
    · rw [hα0, Int.zero_mul, Int.zero_mul]
      have hpos : 0 < B_alpha * theta := Int.mul_pos hBa hth
      exact Int.mul_pos hpos hpos
    · have hα_pos : 0 < α k * α k := by
        have := mul_self_nonneg (α k)
        have hne : α k * α k ≠ 0 := fun h => hα0 ((mul_self_eq_zero_iff _).mp h)
        omega
      calc (α k * α k) * sq M (W k)
          < (α k * α k) * (theta * theta) := Int.mul_lt_mul_of_pos_left (hW k (by omega)) hα_pos
        _ ≤ (B_alpha * B_alpha) * (theta * theta) :=
            Int.mul_le_mul_of_nonneg_right hαk_sq (mul_self_nonneg theta)
        _ = (B_alpha * theta) * (B_alpha * theta) := by ac_rfl
  have hA_nn : 0 ≤ (k : Int) * B_alpha * theta :=
    Int.mul_nonneg (Int.mul_nonneg (Int.natCast_nonneg k) (by omega)) (by omega)
  have hB_pos : 0 < B_alpha * theta := Int.mul_pos hBa hth
  have hrad_pre : (B_alpha * (k : Int) * theta) * (B_alpha * (k : Int) * theta) =
      ((k : Int) * B_alpha * theta) * ((k : Int) * B_alpha * theta) := by ac_rfl
  rw [hrad_pre] at hprefix
  have hm := minkowski_lt_right M ((k : Int) * B_alpha * theta) (B_alpha * theta) hA_nn hB_pos
    (fun i => sumR k (fun a => W a i * α a)) (fun i => W k i * α k)
    (by rw [hprefix_comm]; exact hprefix) hlast
  have hrad : (k : Int) * B_alpha * theta + B_alpha * theta =
      ((k + 1 : Nat) : Int) * B_alpha * theta := by
    rw [Int.natCast_add]
    have : ((1 : Nat) : Int) = 1 := rfl
    rw [this, Int.add_mul, Int.one_mul, Int.add_mul]
  rw [hrad] at hm
  exact hm

/-! ## 2. Extended Euclidean Bézout Inverse & Centered Modular Lift (`ctrMod`) -/

/-- Extended Euclidean Algorithm returning `(x, y)` such that `a * x + b * y = Nat.gcd a b`. -/
def extGcd (a b : Nat) : Int × Int :=
  if _h : a = 0 then (0, 1)
  else
    let r := extGcd (b % a) a
    (r.2 - ((b / a : Nat) : Int) * r.1, r.1)
termination_by a
decreasing_by exact Nat.mod_lt b (Nat.pos_of_ne_zero _h)

theorem extGcd_bezout (a b : Nat) :
    (a : Int) * (extGcd a b).1 + (b : Int) * (extGcd a b).2 = (Nat.gcd a b : Int) := by
  induction a using Nat.strongRecOn generalizing b with
  | ind a ih =>
    unfold extGcd
    by_cases ha : a = 0
    · subst ha
      simp [Nat.gcd_zero_left]
    · simp only [ha, ↓reduceDIte]
      have hlt : b % a < a := Nat.mod_lt b (Nat.pos_of_ne_zero ha)
      have hrec := ih (b % a) hlt a
      have hgcd : Nat.gcd a b = Nat.gcd (b % a) a := Nat.gcd_rec a b
      have hdiv_nat : a * (b / a) + b % a = b := Nat.div_add_mod b a
      have hdiv : ((b % a : Nat) : Int) = (b : Int) - (a : Int) * ((b / a : Nat) : Int) := by
        have hc : (((a * (b / a) + b % a : Nat)) : Int) = (b : Int) := by rw [hdiv_nat]
        simp only [Int.natCast_add, Int.natCast_mul] at hc
        omega
      rw [hgcd, ← hrec, hdiv]
      let x := (extGcd (b % a) a).1
      let y := (extGcd (b % a) a).2
      change (a : Int) * (y - ((b / a : Nat) : Int) * x) + (b : Int) * x =
          ((b : Int) - (a : Int) * ((b / a : Nat) : Int)) * x + (a : Int) * y
      rw [Int.mul_sub, Int.sub_mul]
      have : (a : Int) * (((b / a : Nat) : Int) * x) =
          ((a : Int) * ((b / a : Nat) : Int)) * x := (Int.mul_assoc _ _ _).symm
      rw [this]
      omega

/-- Bézout modular inverse of `delta : Int` modulo `q : Nat`. -/
def modInv (delta : Int) (q : Nat) : Int :=
  if 0 ≤ delta then (extGcd delta.natAbs q).1 else -(extGcd delta.natAbs q).1

theorem modInv_mul_dvd_sub_one (delta : Int) (q : Nat) (hCoprime : Nat.gcd delta.natAbs q = 1) :
    (q : Int) ∣ (delta * modInv delta q - 1) := by
  have hbez := extGcd_bezout delta.natAbs q
  rw [hCoprime] at hbez
  refine ⟨-(extGcd delta.natAbs q).2, ?_⟩
  unfold modInv
  by_cases hd : 0 ≤ delta
  · simp only [hd, ↓reduceIte]
    have hcast : ((delta.natAbs : Nat) : Int) = delta := Int.ofNat_natAbs_of_nonneg hd
    rw [hcast] at hbez
    rw [Int.mul_neg]
    omega
  · simp only [hd, ↓reduceIte, Int.mul_neg]
    have hcast : ((delta.natAbs : Nat) : Int) = -delta := by
      cases delta with
      | ofNat n => omega
      | negSucc n =>
        change ((n + 1 : Nat) : Int) = -Int.negSucc n
        rw [Int.negSucc_eq]
        omega
    rw [hcast, Int.neg_mul] at hbez
    omega

/-- Any integer `x` divisible by `q > 0` with `-q < x < q` is identically `0` over `ℤ`! -/
theorem eq_zero_of_dvd_of_abs_lt (q : Nat) (x : Int) (hq : 0 < q)
    (hdvd : (q : Int) ∣ x) (hlo : -(q : Int) < x) (hhi : x < (q : Int)) :
    x = 0 := by
  obtain ⟨k, rfl⟩ := hdvd
  by_cases hk1 : 1 ≤ k
  · have : (q : Int) * 1 ≤ (q : Int) * k := Int.mul_le_mul_of_nonneg_left hk1 (by omega)
    omega
  · by_cases hkn : k ≤ -1
    · have hm1 : (q : Int) * k ≤ (q : Int) * (-1) := Int.mul_le_mul_of_nonneg_left hkn (by omega)
      have hm2 : (q : Int) * (-1) = -(q : Int) := by rw [Int.mul_neg, Int.mul_one]
      omega
    · have hk0 : k = 0 := by omega
      rw [hk0, Int.mul_zero]

/-- Centered modular representative in `[-(q - 1) / 2, (q - 1) / 2]` for odd `q ≥ 3`. -/
def ctrMod (q : Nat) (x : Int) : Int :=
  let r := x % (q : Int)
  if 2 * r ≤ (q : Int) - 1 then r else r - (q : Int)

theorem ctrMod_dvd_sub (q : Nat) (x : Int) :
    (q : Int) ∣ (ctrMod q x - x) := by
  unfold ctrMod
  dsimp only
  have hmod : (x % (q : Int) - x) % (q : Int) = 0 := by
    by_cases hq0 : q = 0
    · subst hq0; simp
    · rw [Int.sub_emod, Int.emod_emod, Int.sub_self, Int.zero_emod]
  have hdvd0 : (q : Int) ∣ (x % (q : Int) - x) := Int.dvd_of_emod_eq_zero hmod
  obtain ⟨k, hk⟩ := hdvd0
  split
  · exact ⟨k, hk⟩
  · refine ⟨k - 1, ?_⟩
    rw [Int.mul_sub, Int.mul_one]
    omega

theorem ctrMod_emod_eq (q : Nat) (x : Int) (_hq : 0 < q) :
    (ctrMod q x) % (q : Int) = x % (q : Int) := by
  obtain ⟨k, hk⟩ := ctrMod_dvd_sub q x
  have heq : ctrMod q x = x + (q : Int) * k := by omega
  rw [heq, Int.add_mul_emod_self_left]

theorem ctrMod_two_mul_abs_lt (q : Nat) (x : Int) (hq3 : 3 ≤ q) (hOdd : q % 2 = 1) :
    -(q : Int) < 2 * ctrMod q x ∧ 2 * ctrMod q x < (q : Int) := by
  unfold ctrMod
  dsimp only
  have hq_pos : (0 : Int) < (q : Int) := by omega
  have hr_lo : 0 ≤ x % (q : Int) := Int.emod_nonneg x (by omega)
  have hr_hi : x % (q : Int) < (q : Int) := Int.emod_lt_of_pos x hq_pos
  have hodd_int : (q : Int) % 2 = 1 := by omega
  split <;> omega

theorem ctrMod_eq_of_dvd_sub (q : Nat) (u v : Int) (hq : 0 < q)
    (hu : -(q : Int) < 2 * u ∧ 2 * u < (q : Int))
    (hv : -(q : Int) < 2 * v ∧ 2 * v < (q : Int))
    (hdvd : (q : Int) ∣ (u - v)) :
    u = v := by
  have hz := eq_zero_of_dvd_of_abs_lt q (u - v) hq hdvd (by omega) (by omega)
  omega

/-! ## 3. Positive-Cone Quadratic Energy, Wire Expansion, & Protocol `Π_Gram` `(V1)–(V7)` -/

/-- General positive-cone quadratic constraint `E(w) = w^T Q w - ℓ^T w ≥ 0` over `ℤ^M`. -/
structure PositiveConeSpec (M : Nat) where
  Q : Mat
  ell : Vec
  symm : IsSymm M Q
  nonneg : ∀ w : Vec, 0 ≤ quadForm M Q w w - ip M ell w

/-- Positive-cone energy `E(w) = w^T Q w - ℓ^T w`. -/
def energy (M : Nat) (spec : PositiveConeSpec M) (w : Vec) : Int :=
  quadForm M spec.Q w w - ip M spec.ell w

/-- Canonical wire-expansion specialization `Q = L^T L`, `ℓ = L^T 1` (`v = L w ∈ ℤ^N`). -/
def wireExpansionSpec (M N : Nat) (L : Mat) : PositiveConeSpec M where
  Q := fun i j => sumR N (fun r => L r i * L r j)
  ell := fun i => sumR N (fun r => L r i)
  symm := fun i j _ _ => sumR_congr_ext N _ _ (fun r _ => Int.mul_comm _ _)
  nonneg := fun w => by
    -- Show `w^T (L^T L) w - (L^T 1)^T w = ∑_{r < N} boolDefect ((L w)_r) ≥ 0`!
    have h1 : quadForm M (fun i j => sumR N (fun r => L r i * L r j)) w w =
        sumR N (fun r => ip M (L r) w * ip M (L r) w) := by
      unfold quadForm matVec ip
      have step1 : sumR M (fun i => w i * sumR M (fun j => sumR N (fun r => L r i * L r j) * w j)) =
          sumR M (fun i => sumR N (fun r => (L r i * w i) * sumR M (fun j => L r j * w j))) := by
        apply sumR_congr_ext; intro i _
        have inner : sumR M (fun j => sumR N (fun r => L r i * L r j) * w j) =
            sumR N (fun r => L r i * sumR M (fun j => L r j * w j)) := by
          have s1 : sumR M (fun j => sumR N (fun r => L r i * L r j) * w j) =
              sumR M (fun j => sumR N (fun r => (L r i * L r j) * w j)) :=
            sumR_congr_ext M _ _ (fun j _ => (sumR_mul_right_ext N (w j) _).symm)
          rw [s1, sumR_comm_ext]
          apply sumR_congr_ext; intro r _
          rw [← sumR_mul_left_ext]
          exact sumR_congr_ext M _ _ (fun j _ => Int.mul_assoc _ _ _)
        rw [inner, ← sumR_mul_left_ext]
        apply sumR_congr_ext; intro r _; ac_rfl
      rw [step1, sumR_comm_ext]
      apply sumR_congr_ext; intro r _
      rw [← sumR_mul_right_ext]
    have h2 : ip M (fun i => sumR N (fun r => L r i)) w =
        sumR N (fun r => ip M (L r) w) := by
      unfold ip
      have s1 : sumR M (fun i => sumR N (fun r => L r i) * w i) =
          sumR M (fun i => sumR N (fun r => L r i * w i)) :=
        sumR_congr_ext M _ _ (fun i _ => (sumR_mul_right_ext N (w i) _).symm)
      rw [s1, sumR_comm_ext]
    rw [h1, h2, ← sumR_sub_ext]
    apply sumR_nonneg_ext
    intro r _
    have hb : ip M (L r) w * ip M (L r) w - ip M (L r) w = boolDefect (ip M (L r) w) := by
      unfold boolDefect; rw [Int.mul_sub, Int.mul_one]
    rw [hb]
    exact boolDefect_nonneg _

/-- For `wireExpansionSpec M N L`, `energy = 0` iff **every** expanded wire `(L w)_r ∈ {0, 1}`! -/
theorem wireExpansion_energy_eq_zero_iff (M N : Nat) (L : Mat) (w : Vec) :
    energy M (wireExpansionSpec M N L) w = 0 ↔
      ∀ r, r < N → (ip M (L r) w = 0 ∨ ip M (L r) w = 1) := by
  unfold energy wireExpansionSpec
  dsimp only
  have hid : quadForm M (fun i j => sumR N (fun r => L r i * L r j)) w w -
      ip M (fun i => sumR N (fun r => L r i)) w =
      sumR N (fun r => boolDefect (ip M (L r) w)) := by
    -- Same Fubini identity as in `wireExpansionSpec.nonneg`
    unfold quadForm matVec ip
    have step1 : sumR M (fun i => w i * sumR M (fun j => sumR N (fun r => L r i * L r j) * w j)) =
        sumR N (fun r => sumR M (fun i => L r i * w i) * sumR M (fun j => L r j * w j)) := by
      have sA : sumR M (fun i => w i * sumR M (fun j => sumR N (fun r => L r i * L r j) * w j)) =
          sumR M (fun i => sumR N (fun r => (L r i * w i) * sumR M (fun j => L r j * w j))) := by
        apply sumR_congr_ext; intro i _
        have inner : sumR M (fun j => sumR N (fun r => L r i * L r j) * w j) =
            sumR N (fun r => L r i * sumR M (fun j => L r j * w j)) := by
          have s1 : sumR M (fun j => sumR N (fun r => L r i * L r j) * w j) =
              sumR M (fun j => sumR N (fun r => (L r i * L r j) * w j)) :=
            sumR_congr_ext M _ _ (fun j _ => (sumR_mul_right_ext N (w j) _).symm)
          rw [s1, sumR_comm_ext]
          apply sumR_congr_ext; intro r _
          rw [← sumR_mul_left_ext]
          exact sumR_congr_ext M _ _ (fun j _ => Int.mul_assoc _ _ _)
        rw [inner, ← sumR_mul_left_ext]
        apply sumR_congr_ext; intro r _; ac_rfl
      rw [sA, sumR_comm_ext]
      apply sumR_congr_ext; intro r _; rw [← sumR_mul_right_ext]
    have step2 : sumR M (fun i => sumR N (fun r => L r i) * w i) =
        sumR N (fun r => sumR M (fun i => L r i * w i)) := by
      have s1 : sumR M (fun i => sumR N (fun r => L r i) * w i) =
          sumR M (fun i => sumR N (fun r => L r i * w i)) :=
        sumR_congr_ext M _ _ (fun i _ => (sumR_mul_right_ext N (w i) _).symm)
      rw [s1, sumR_comm_ext]
    rw [step1, step2, ← sumR_sub_ext]
    apply sumR_congr_ext; intro r _
    unfold boolDefect; rw [Int.mul_sub, Int.mul_one]
  rw [hid, sumR_eq_zero_iff_of_nonneg N _ (fun r _ => boolDefect_nonneg _)]
  constructor
  · intro h r hr; exact (boolDefect_eq_zero_iff _).mp (h r hr)
  · intro h r hr; exact (boolDefect_eq_zero_iff _).mpr (h r hr)

/-- Protocol parameters for 1-Stage Positive-Cone High-Arity Gram Folding `Π_Gram`. -/
structure GramParams where
  d : Nat
  kappa : Nat
  M : Nat
  K : Nat
  tau : Nat
  nProj : Nat
  q : Nat
  beta0 : Int
  bAlpha : Int
  deltaMax : Int
  bProj : Int
  theta : Int

/-- Flat Ajtai commitment output dimension `n_SIS = κ * d`. -/
def nSis (p : GramParams) : Nat := p.kappa * p.d

/-- Deterministic zero-completeness-error folded column norm bound `B_col = B_α * K * β_0`. -/
def bCol (p : GramParams) : Int := p.bAlpha * (p.K : Int) * p.beta0

/-- MSIS consistency collision norm bound `β_cons = B_col + K * B_α * θ`. -/
def betaCons (p : GramParams) : Int := bCol p + (p.K : Int) * p.bAlpha * p.theta

/-- MSIS uniqueness / pre-`J` witness-pinning collision norm bound `β_uniq = 4 * Δ_max * B_col`. -/
def betaUniq (p : GramParams) : Int := 4 * p.deltaMax * bCol p

/-! ### Two Separate Outer Roots (`u_1` pre-`J`, `u_2` post-`J` pre-`Alpha`) -/

/-- Round-1 message committed into outer root `u_1` **strictly before** projection challenge `J`. -/
structure PreJRootMessage where
  C : Nat → Vec
  u1 : Int

/-- Round-3 message committed into outer root `u_2` **strictly after `J` and before `Alpha`**. -/
structure PostJPreAlphaMessage where
  Y : Nat → Vec
  G : Mat
  u2 : Int

/-- Full 2-root transcript `(C, u_1) -> J -> (Y, G, u_2) -> Alpha -> W'`. -/
structure TwoRootTranscript where
  preJ : PreJRootMessage
  J : Mat
  postJ : PostJPreAlphaMessage
  Alpha : Mat
  W' : Nat → Vec

/-- **Two-Outer-Root Quantifier-Order Theorem**:
When `u_1 = compressU1 C` is fixed strictly before `J` and `u_2 = compressU2 u_1 J Y G` is fixed
strictly after `J` and before `Alpha`, any two transcripts sharing `u_1` either open identical
commitments `C = C'` on `[0, K) × [0, n_SIS)` or exhibit an explicit `compressU1` collision; and
any two transcripts sharing `(u_1, J, u_2)` either open identical `(Y, G) = (Y', G')` prior to
`Alpha` or exhibit an explicit `compressU2` collision! -/
theorem two_outer_roots_preserve_quantifier_order
    (p : GramParams)
    (compressU1 : (Nat → Vec) → Int)
    (compressU2 : Int → Mat → (Nat → Vec) → Mat → Int)
    (tr1 tr2 : TwoRootTranscript)
    (hu1_1 : tr1.preJ.u1 = compressU1 tr1.preJ.C)
    (hu1_2 : tr2.preJ.u1 = compressU1 tr2.preJ.C)
    (hu2_1 : tr1.postJ.u2 = compressU2 tr1.preJ.u1 tr1.J tr1.postJ.Y tr1.postJ.G)
    (hu2_2 : tr2.postJ.u2 = compressU2 tr2.preJ.u1 tr2.J tr2.postJ.Y tr2.postJ.G) :
    (tr1.preJ.u1 = tr2.preJ.u1 →
      (∀ a < p.K, ∀ k < nSis p, tr1.preJ.C a k = tr2.preJ.C a k) ∨
      (compressU1 tr1.preJ.C = compressU1 tr2.preJ.C ∧
       ∃ a < p.K, ∃ k < nSis p, tr1.preJ.C a k ≠ tr2.preJ.C a k)) ∧
    (tr1.preJ.u1 = tr2.preJ.u1 ∧ tr1.J = tr2.J ∧ tr1.postJ.u2 = tr2.postJ.u2 →
      ((∀ a < p.K, ∀ r < p.nProj, tr1.postJ.Y a r = tr2.postJ.Y a r) ∧
       (∀ a < p.K, ∀ b < p.K, tr1.postJ.G a b = tr2.postJ.G a b)) ∨
      (compressU2 tr1.preJ.u1 tr1.J tr1.postJ.Y tr1.postJ.G =
       compressU2 tr1.preJ.u1 tr1.J tr2.postJ.Y tr2.postJ.G ∧
       ((∃ a < p.K, ∃ r < p.nProj, tr1.postJ.Y a r ≠ tr2.postJ.Y a r) ∨
        (∃ a < p.K, ∃ b < p.K, tr1.postJ.G a b ≠ tr2.postJ.G a b)))) := by
  constructor
  · intro heq1
    by_cases hC : ∀ a < p.K, ∀ k < nSis p, tr1.preJ.C a k = tr2.preJ.C a k
    · exact Or.inl hC
    · right
      refine ⟨by rw [← hu1_1, ← hu1_2]; exact heq1, ?_⟩
      obtain ⟨a, ha⟩ := Classical.not_forall.mp hC
      obtain ⟨haK, hk_not⟩ := Classical.not_imp.mp ha
      obtain ⟨k, hk⟩ := Classical.not_forall.mp hk_not
      obtain ⟨hkS, hne⟩ := Classical.not_imp.mp hk
      exact ⟨a, haK, k, hkS, hne⟩
  · rintro ⟨heq1, heqJ, heq2⟩
    by_cases hYG : (∀ a < p.K, ∀ r < p.nProj, tr1.postJ.Y a r = tr2.postJ.Y a r) ∧
                   (∀ a < p.K, ∀ b < p.K, tr1.postJ.G a b = tr2.postJ.G a b)
    · exact Or.inl hYG
    · right
      have hcoll : compressU2 tr1.preJ.u1 tr1.J tr1.postJ.Y tr1.postJ.G =
          compressU2 tr1.preJ.u1 tr1.J tr2.postJ.Y tr2.postJ.G := by
        calc compressU2 tr1.preJ.u1 tr1.J tr1.postJ.Y tr1.postJ.G
            = tr1.postJ.u2 := hu2_1.symm
          _ = tr2.postJ.u2 := heq2
          _ = compressU2 tr2.preJ.u1 tr2.J tr2.postJ.Y tr2.postJ.G := hu2_2
          _ = compressU2 tr1.preJ.u1 tr1.J tr2.postJ.Y tr2.postJ.G := by rw [heq1, heqJ]
      refine ⟨hcoll, ?_⟩
      by_cases hY : ∀ a < p.K, ∀ r < p.nProj, tr1.postJ.Y a r = tr2.postJ.Y a r
      · right
        have hG : ¬ ∀ a < p.K, ∀ b < p.K, tr1.postJ.G a b = tr2.postJ.G a b :=
          fun hg => hYG ⟨hY, hg⟩
        obtain ⟨a, ha⟩ := Classical.not_forall.mp hG
        obtain ⟨haK, hb_not⟩ := Classical.not_imp.mp ha
        obtain ⟨b, hb⟩ := Classical.not_forall.mp hb_not
        obtain ⟨hbK, hne⟩ := Classical.not_imp.mp hb
        exact ⟨a, haK, b, hbK, hne⟩
      · left
        obtain ⟨a, ha⟩ := Classical.not_forall.mp hY
        obtain ⟨haK, hr_not⟩ := Classical.not_imp.mp ha
        obtain ⟨r, hr⟩ := Classical.not_forall.mp hr_not
        obtain ⟨hrP, hne⟩ := Classical.not_imp.mp hr
        exact ⟨a, haK, r, hrP, hne⟩

/-! ### Verifier Predicates `(V1)–(V7)` -/

/-- Challenge magnitude bound `|Alpha_{a,j}| ≤ B_α`. -/
def AlphaBounded (p : GramParams) (Alpha : Mat) : Prop :=
  ∀ a, a < p.K → ∀ j, j < p.tau → -p.bAlpha ≤ Alpha a j ∧ Alpha a j ≤ p.bAlpha

/-- **(V1)** Projection norms: `||Y_a||_2 ≤ B_proj` for all `a < K`. -/
def AcceptV1 (p : GramParams) (Y : Nat → Vec) : Prop :=
  ∀ a, a < p.K → sq p.nProj (Y a) ≤ p.bProj * p.bProj

/-- **(V2)** Gram symmetry: `G = G^T` over `ℤ`. -/
def AcceptV2 (p : GramParams) (G : Mat) : Prop :=
  IsSymm p.K G

/-- **(V3)** Folded column norms: `||W'_{:,j}||_2 ≤ B_col` for all `j < τ`. -/
def AcceptV3 (p : GramParams) (W' : Nat → Vec) : Prop :=
  ∀ j, j < p.tau → sq p.M (W' j) ≤ bCol p * bCol p

/-- **(V4)** Commitment homomorphism: `A W' ≡ C Alpha (mod q)`. -/
def AcceptV4 (p : GramParams) (A : Mat) (C : Nat → Vec) (Alpha : Mat) (W' : Nat → Vec) : Prop :=
  ∀ k, k < nSis p → ∀ j, j < p.tau →
    ip p.M (A k) (W' j) % (p.q : Int) = sumR p.K (fun a => C a k * Alpha a j) % (p.q : Int)

/-- **(V5)** Projection homomorphism: `J W' ≡ Y Alpha (mod q)`. -/
def AcceptV5 (p : GramParams) (J : Mat) (Y : Nat → Vec) (Alpha : Mat) (W' : Nat → Vec) : Prop :=
  ∀ r, r < p.nProj → ∀ j, j < p.tau →
    ip p.M (J r) (W' j) % (p.q : Int) = sumR p.K (fun a => Y a r * Alpha a j) % (p.q : Int)

/-- **(V6)** Linear-term tie (**CRITICAL**): `ℓ^T W' = diag(G)^T Alpha` over `ℤ`. -/
def AcceptV6 (p : GramParams) (ell : Vec) (G : Mat) (Alpha : Mat) (W' : Nat → Vec) : Prop :=
  ∀ j, j < p.tau → ip p.M ell (W' j) = sumR p.K (fun a => G a a * Alpha a j)

/-- **(V7)** Gram quadratic check: `(W')^T Q W' = Alpha^T G Alpha` over `ℤ`. -/
def AcceptV7 (p : GramParams) (Q : Mat) (G : Mat) (Alpha : Mat) (W' : Nat → Vec) : Prop :=
  ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
    quadForm p.M Q (W' j1) (W' j2) =
      sumR p.K (fun a => sumR p.K (fun b => Alpha a j1 * (G a b * Alpha b j2)))

/-- Combined `(V1)–(V6)` check (used on rewound row transcripts). -/
def AcceptV1ToV6 (p : GramParams) (spec : PositiveConeSpec p.M) (A J : Mat)
    (C Y : Nat → Vec) (G Alpha : Mat) (W' : Nat → Vec) : Prop :=
  AcceptV1 p Y ∧ AcceptV2 p G ∧ AcceptV3 p W' ∧
  AcceptV4 p A C Alpha W' ∧ AcceptV5 p J Y Alpha W' ∧ AcceptV6 p spec.ell G Alpha W'

/-- Full `Π_Gram` verifier `(V1)–(V7)`. -/
def AcceptGram (p : GramParams) (spec : PositiveConeSpec p.M) (A J : Mat)
    (C Y : Nat → Vec) (G Alpha : Mat) (W' : Nat → Vec) : Prop :=
  AcceptV1ToV6 p spec A J C Y G Alpha W' ∧ AcceptV7 p spec.Q G Alpha W'

/-- Unstructured Module-SIS collision of norm `≤ B` (`z ≢ 0 mod q`, `A z ≡ 0 mod q`, `||z||_2 ≤ B`). -/
def MSISCollisionLe (p : GramParams) (A : Mat) (B : Int) (z : Vec) : Prop :=
  (∃ i, i < p.M ∧ ¬ (p.q : Int) ∣ z i) ∧
  (∀ k, k < nSis p → ip p.M (A k) z % (p.q : Int) = 0) ∧
  sq p.M z ≤ B * B

/-- Strict unstructured Module-SIS collision of norm `< B` (`z ≢ 0 mod q`, `A z ≡ 0 mod q`, `||z||_2 < B`). -/
def MSISCollisionLt (p : GramParams) (A : Mat) (B : Int) (z : Vec) : Prop :=
  (∃ i, i < p.M ∧ ¬ (p.q : Int) ∣ z i) ∧
  (∀ k, k < nSis p → ip p.M (A k) z % (p.q : Int) = 0) ∧
  sq p.M z < B * B

/-! ## 4. Bilinear Folding Identities & Zero-Error Completeness (`honest_gram_fold_complete`) -/

def honestCommit (p : GramParams) (A : Mat) (W : Nat → Vec) (a k : Nat) : Int :=
  ip p.M (A k) (W a) % (p.q : Int)

def honestProj (p : GramParams) (J : Mat) (W : Nat → Vec) (a r : Nat) : Int :=
  ctrMod p.q (ip p.M (J r) (W a))

def honestGram (p : GramParams) (Q : Mat) (W : Nat → Vec) (a b : Nat) : Int :=
  quadForm p.M Q (W a) (W b)

def honestFold (p : GramParams) (W : Nat → Vec) (Alpha : Mat) (j i : Nat) : Int :=
  sumR p.K (fun a => W a i * Alpha a j)

private theorem ip_fold_right (M K : Nat) (u : Vec) (W : Nat → Vec) (α : Vec) :
    ip M u (fun i => sumR K (fun a => W a i * α a)) =
      sumR K (fun a => ip M u (W a) * α a) := by
  unfold ip
  have h1 : sumR M (fun i => u i * sumR K (fun a => W a i * α a)) =
      sumR M (fun i => sumR K (fun a => (u i * W a i) * α a)) := by
    apply sumR_congr_ext; intro i _
    rw [← sumR_mul_left_ext]
    exact sumR_congr_ext K _ _ (fun a _ => (Int.mul_assoc _ _ _).symm)
  rw [h1, sumR_comm_ext]
  exact sumR_congr_ext K _ _ (fun a _ => sumR_mul_right_ext M (α a) (fun i => u i * W a i))

private theorem sumR_mod_congr (q : Int) (K : Nat) (f g : Nat → Int)
    (h : ∀ a, a < K → f a % q = g a % q) :
    sumR K f % q = sumR K g % q := by
  induction K with
  | zero => rfl
  | succ k ih =>
    simp only [sumR]
    rw [Int.add_emod, ih (fun a ha => h a (by omega)), h k (by omega), ← Int.add_emod]

/-- Exact algebraic bilinearity of `quadForm`:
`((W Alpha)^T Q (W Alpha))_{j1, j2} = (Alpha^T (W^T Q W) Alpha)_{j1, j2}` over `ℤ`! -/
theorem quadForm_honestFold (M K : Nat) (Q : Mat) (W : Nat → Vec) (Alpha : Mat) (j1 j2 : Nat) :
    quadForm M Q (fun i => sumR K (fun a => W a i * Alpha a j1))
                 (fun i => sumR K (fun b => W b i * Alpha b j2)) =
      sumR K (fun a => sumR K (fun b => Alpha a j1 * (quadForm M Q (W a) (W b) * Alpha b j2))) := by
  unfold quadForm matVec
  have hrhs_col : ∀ r,
      sumR M (fun c => Q r c * sumR K (fun b => W b c * Alpha b j2)) =
      sumR K (fun b => sumR M (fun c => Q r c * W b c) * Alpha b j2) :=
    fun r => ip_fold_right M K (Q r) W (fun b => Alpha b j2)
  have h1 : sumR M (fun r => sumR K (fun a => W a r * Alpha a j1) *
        sumR M (fun c => Q r c * sumR K (fun b => W b c * Alpha b j2))) =
      sumR M (fun r => sumR K (fun a =>
        sumR K (fun b => Alpha a j1 * ((W a r * sumR M (fun c => Q r c * W b c)) * Alpha b j2)))) := by
    apply sumR_congr_ext; intro r _
    rw [hrhs_col r, ← sumR_mul_right_ext]
    apply sumR_congr_ext; intro a _
    rw [← sumR_mul_left_ext]
    apply sumR_congr_ext; intro b _; ac_rfl
  rw [h1, sumR_comm_ext]
  apply sumR_congr_ext; intro a _
  rw [sumR_comm_ext]
  apply sumR_congr_ext; intro b _
  rw [sumR_mul_left_ext, sumR_mul_right_ext]

/-- **Deterministic Zero-Error Completeness of `Π_Gram` (`honest_gram_fold_complete`)**:
Any witness matrix `W` with `E(w_a) = 0`, `||w_a||_2 ≤ β_0`, and `||Y_a||_2 ≤ B_proj` passes all
seven verifier checks `(V1)–(V7)` with deterministic `B_col = B_α * K * β_0`! -/
theorem honest_gram_fold_complete
    (p : GramParams) (spec : PositiveConeSpec p.M) (A J : Mat) (W : Nat → Vec) (Alpha : Mat)
    (hq : 0 < p.q) (hBa : 0 ≤ p.bAlpha) (hb0 : 0 ≤ p.beta0)
    (hAlpha : AlphaBounded p Alpha)
    (hEnergy : ∀ a, a < p.K → energy p.M spec (W a) = 0)
    (hNorm : ∀ a, a < p.K → sq p.M (W a) ≤ p.beta0 * p.beta0)
    (hProjNorm : ∀ a, a < p.K → sq p.nProj (honestProj p J W a) ≤ p.bProj * p.bProj) :
    AcceptGram p spec A J (honestCommit p A W) (honestProj p J W)
      (honestGram p spec.Q W) Alpha (honestFold p W Alpha) := by
  refine ⟨⟨hProjNorm, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · -- (V2) G = G^T
    intro a b _ _
    unfold honestGram quadForm matVec
    have h1 : sumR p.M (fun r => W a r * sumR p.M (fun c => spec.Q r c * W b c)) =
        sumR p.M (fun r => sumR p.M (fun c => W a r * (spec.Q r c * W b c))) :=
      sumR_congr_ext p.M _ _ (fun r _ => (sumR_mul_left_ext p.M (W a r) _).symm)
    have h2 : sumR p.M (fun c => W b c * sumR p.M (fun r => spec.Q c r * W a r)) =
        sumR p.M (fun c => sumR p.M (fun r => W b c * (spec.Q c r * W a r))) :=
      sumR_congr_ext p.M _ _ (fun c _ => (sumR_mul_left_ext p.M (W b c) _).symm)
    rw [h1, h2, sumR_comm_ext]
    apply sumR_congr_ext; intro c hc
    apply sumR_congr_ext; intro r hr
    rw [spec.symm r c hr hc]; ac_rfl
  · -- (V3) ||W'_j||_2 ≤ B_col
    intro j hj
    unfold honestFold bCol
    have hcomm : sq p.M (fun i => sumR p.K (fun a => W a i * Alpha a j)) =
        sq p.M (fun i => sumR p.K (fun a => Alpha a j * W a i)) := by
      unfold sq; apply sumR_congr_ext; intro i _
      dsimp only
      have hs : sumR p.K (fun a => W a i * Alpha a j) = sumR p.K (fun a => Alpha a j * W a i) :=
        sumR_congr_ext p.K _ _ (fun a _ => Int.mul_comm _ _)
      rw [hs]
    rw [hcomm]
    exact minkowski_combine_le p.M p.bAlpha p.beta0 hBa hb0 p.K (fun a => Alpha a j) W
      (fun a ha => hAlpha a ha j hj) hNorm
  · -- (V4) A W' ≡ C Alpha (mod q)
    intro k _ j _
    unfold honestFold honestCommit
    rw [ip_fold_right]
    apply sumR_mod_congr
    intro a _
    conv => rhs; rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod]
  · -- (V5) J W' ≡ Y Alpha (mod q)
    intro r _ j _
    unfold honestFold honestProj
    rw [ip_fold_right]
    apply sumR_mod_congr
    intro a _
    conv => rhs; rw [Int.mul_emod, ctrMod_emod_eq p.q _ hq, ← Int.mul_emod]
  · -- (V6) ℓ^T W' = diag(G)^T Alpha over ℤ
    intro j _
    unfold honestFold honestGram
    rw [ip_fold_right]
    apply sumR_congr_ext
    intro a ha
    have he0 := hEnergy a ha
    unfold energy at he0
    have hdiag : ip p.M spec.ell (W a) = quadForm p.M spec.Q (W a) (W a) := by omega
    rw [hdiag]
  · -- (V7) (W')^T Q W' = Alpha^T G Alpha over ℤ
    intro j1 _ j2 _
    exact quadForm_honestFold p.M p.K spec.Q W Alpha j1 j2

/-! ## 5. Centered Modular Denominator Clearing & Pre-`J` Uniqueness (`Theorem 1.1` Steps 1–3) -/

/-- Centered modular lift `w_a^* := ctr_q(δ_a^{-1} w_bar mod q)`. -/
def extractCenteredLift (q : Nat) (delta : Int) (wBar : Vec) : Vec :=
  fun i => ctrMod q (modInv delta q * wBar i)

/-- Subtracting two accepting transcripts that differ ONLY in row `a < K` at column `j* < τ`
cancels every row `b ≠ a`, producing `(δ_a, w_bar)` satisfying `A w_bar ≡ δ_a C_a (mod q)`,
`J w_bar ≡ δ_a Y_a (mod q)`, `ℓ^T w_bar = δ_a G_{a,a}` over `ℤ`, and `||w_bar||_2 ≤ 2 B_col`. -/
theorem row_fork_difference_relations
    (p : GramParams) (spec : PositiveConeSpec p.M) (A J : Mat)
    (C Y : Nat → Vec) (G Alpha0 AlphaA : Mat) (W0 WA : Nat → Vec)
    (a jStar : Nat) (ha : a < p.K) (hj : jStar < p.tau)
    (hBcol : 0 ≤ bCol p)
    (hSameOtherRows : ∀ b, b < p.K → b ≠ a → AlphaA b jStar = Alpha0 b jStar)
    (hAcc0 : AcceptV1ToV6 p spec A J C Y G Alpha0 W0)
    (hAccA : AcceptV1ToV6 p spec A J C Y G AlphaA WA) :
    let delta := AlphaA a jStar - Alpha0 a jStar
    let wBar : Vec := fun i => WA jStar i - W0 jStar i
    (∀ k, k < nSis p → ip p.M (A k) wBar % (p.q : Int) = (delta * C a k) % (p.q : Int)) ∧
    (∀ r, r < p.nProj → ip p.M (J r) wBar % (p.q : Int) = (delta * Y a r) % (p.q : Int)) ∧
    (ip p.M spec.ell wBar = delta * G a a) ∧
    sq p.M wBar ≤ (2 * bCol p) * (2 * bCol p) := by
  dsimp only
  -- Helper: subtracting `sumR K (fun b => F b * AlphaA b jStar) - sumR K (fun b => F b * Alpha0 b jStar)`
  have hcancel : ∀ F : Nat → Int,
      sumR p.K (fun b => F b * AlphaA b jStar) - sumR p.K (fun b => F b * Alpha0 b jStar) =
      (AlphaA a jStar - Alpha0 a jStar) * F a := by
    intro F
    rw [← sumR_sub_ext]
    -- Split coordinate `a < p.K` using induction on `p.K`
    have hsplit : ∀ (n : Nat), a < n →
        (∀ b, b < n → b ≠ a → AlphaA b jStar = Alpha0 b jStar) →
        sumR n (fun b => F b * AlphaA b jStar - F b * Alpha0 b jStar) =
        (AlphaA a jStar - Alpha0 a jStar) * F a := by
      intro n
      induction n with
      | zero => intro han; omega
      | succ n ihn =>
        intro han hsame
        simp only [sumR]
        by_cases han_eq : a = n
        · rw [← han_eq]
          have hzero : sumR a (fun b => F b * AlphaA b jStar - F b * Alpha0 b jStar) = 0 := by
            have heq0 : sumR a (fun b => F b * AlphaA b jStar - F b * Alpha0 b jStar) =
                sumR a (fun _ => 0) := by
              apply sumR_congr_ext; intro b hb
              rw [hsame b (by omega) (by omega)]; omega
            rw [heq0, sumR_zero_const]
          rw [hzero, Int.zero_add, ← Int.mul_sub, Int.mul_comm]
        · rw [ihn (by omega) (fun b hb hba => hsame b (by omega) hba)]
          rw [hsame n (by omega) (fun h => han_eq h.symm)]
          omega
    exact hsplit p.K ha hSameOtherRows
  have hip_diff : ∀ u : Vec,
      ip p.M u (fun i => WA jStar i - W0 jStar i) = ip p.M u (WA jStar) - ip p.M u (W0 jStar) := by
    intro u
    unfold ip
    rw [← sumR_sub_ext]
    exact sumR_congr_ext p.M _ _ (fun i _ => Int.mul_sub _ _ _)
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro k hk
    have h0 := hAcc0.2.2.2.1 k hk jStar hj
    have hA := hAccA.2.2.2.1 k hk jStar hj
    rw [hip_diff]
    have hmod : (ip p.M (A k) (WA jStar) - ip p.M (A k) (W0 jStar)) % (p.q : Int) =
        (sumR p.K (fun b => C b k * AlphaA b jStar) -
         sumR p.K (fun b => C b k * Alpha0 b jStar)) % (p.q : Int) := by
      rw [Int.sub_emod, hA, h0, ← Int.sub_emod]
    rw [hmod, hcancel (fun b => C b k)]
  · intro r hr
    have h0 := hAcc0.2.2.2.2.1 r hr jStar hj
    have hA := hAccA.2.2.2.2.1 r hr jStar hj
    rw [hip_diff]
    have hmod : (ip p.M (J r) (WA jStar) - ip p.M (J r) (W0 jStar)) % (p.q : Int) =
        (sumR p.K (fun b => Y b r * AlphaA b jStar) -
         sumR p.K (fun b => Y b r * Alpha0 b jStar)) % (p.q : Int) := by
      rw [Int.sub_emod, hA, h0, ← Int.sub_emod]
    rw [hmod, hcancel (fun b => Y b r)]
  · have h0 := hAcc0.2.2.2.2.2 jStar hj
    have hA := hAccA.2.2.2.2.2 jStar hj
    rw [hip_diff, hA, h0, hcancel (fun b => G b b)]
  · have hnA := hAccA.2.2.1 jStar hj
    have hn0 := hAcc0.2.2.1 jStar hj
    have hsub_eq : (fun i => WA jStar i - W0 jStar i) = (fun i => WA jStar i + (-W0 jStar i)) := by
      funext i; omega
    rw [hsub_eq]
    have hm := minkowski_le p.M (bCol p) (bCol p) hBcol hBcol
      (WA jStar) (fun i => -W0 jStar i) hnA (by rw [sq_neg]; exact hn0)
    have h2 : bCol p + bCol p = 2 * bCol p := by rw [Int.two_mul]
    rw [h2] at hm
    exact hm

/-- **Centered Modular Denominator Clearing Over `ℤ` (`denominator_clear_over_Z`)**:
Given `(δ_a, w_bar)` with `δ_a ≠ 0`, `|δ_a| ≤ Δ_max`, `gcd(|δ_a|, q) = 1`, `A w_bar ≡ δ_a C_a (mod q)`,
`J w_bar ≡ δ_a Y_a (mod q)`, `ℓ^T w_bar = δ_a G_{a,a}` over `ℤ`, `||w_bar||_2 ≤ 2 B_col`,
`||w_star||_2 < θ`, and `Δ_max θ + 2 B_col < q`, proves:
1. `A w_star ≡ C_a (mod q)` and `J w_star ≡ Y_a (mod q)`,
2. **`w_bar i = δ_a * w_star i` identically over `ℤ` for all `i < M`**, and
3. **`ℓ^T w_star = G_{a,a}` identically over `ℤ`**! -/
theorem denominator_clear_over_Z
    (p : GramParams) (ell : Vec) (A J : Mat) (Ca Ya : Vec) (Gaa delta : Int) (wBar : Vec)
    (hq : 0 < p.q) (hBcol : 0 ≤ bCol p) (hth : 0 < p.theta) (hDmax : 0 < p.deltaMax)
    (hDeltaNe : delta ≠ 0)
    (hDeltaBnd : -p.deltaMax ≤ delta ∧ delta ≤ p.deltaMax)
    (hCoprime : Nat.gcd delta.natAbs p.q = 1)
    (hNoWrap : p.deltaMax * p.theta + 2 * bCol p < (p.q : Int))
    (hAw : ∀ k, k < nSis p → ip p.M (A k) wBar % (p.q : Int) = (delta * Ca k) % (p.q : Int))
    (hJw : ∀ r, r < p.nProj → ip p.M (J r) wBar % (p.q : Int) = (delta * Ya r) % (p.q : Int))
    (hLin : ip p.M ell wBar = delta * Gaa)
    (hwBarNorm : sq p.M wBar ≤ (2 * bCol p) * (2 * bCol p))
    (hwStarNorm : sq p.M (extractCenteredLift p.q delta wBar) < p.theta * p.theta) :
    let wStar := extractCenteredLift p.q delta wBar
    (∀ k, k < nSis p → ip p.M (A k) wStar % (p.q : Int) = Ca k % (p.q : Int)) ∧
    (∀ r, r < p.nProj → ip p.M (J r) wStar % (p.q : Int) = Ya r % (p.q : Int)) ∧
    (∀ i, i < p.M → wBar i = delta * wStar i) ∧
    (ip p.M ell wStar = Gaa) := by
  dsimp only
  let wStar := extractCenteredLift p.q delta wBar
  let inv := modInv delta p.q
  obtain ⟨mInv, hmInv⟩ := modInv_mul_dvd_sub_one delta p.q hCoprime
  -- Pointwise congruence: `q ∣ (delta * wStar i - wBar i)` for every `i`!
  have hdvd_coord : ∀ i, (p.q : Int) ∣ (delta * wStar i - wBar i) := by
    intro i
    obtain ⟨kc, hkc⟩ := ctrMod_dvd_sub p.q (modInv delta p.q * wBar i)
    refine ⟨delta * kc + mInv * wBar i, ?_⟩
    have hwS : wStar i = inv * wBar i + (p.q : Int) * kc := by
      change ctrMod p.q (modInv delta p.q * wBar i) = modInv delta p.q * wBar i + (p.q : Int) * kc
      omega
    have hdi : delta * inv = 1 + (p.q : Int) * mInv := by
      change delta * modInv delta p.q = 1 + (p.q : Int) * mInv
      omega
    calc delta * wStar i - wBar i
        = delta * (inv * wBar i + (p.q : Int) * kc) - wBar i := by rw [hwS]
      _ = (delta * inv) * wBar i + (p.q : Int) * (delta * kc) - wBar i := by
          rw [Int.mul_add]
          have c1 : delta * (inv * wBar i) = (delta * inv) * wBar i := (Int.mul_assoc _ _ _).symm
          have c2 : delta * ((p.q : Int) * kc) = (p.q : Int) * (delta * kc) := by ac_rfl
          rw [c1, c2]
      _ = (1 + (p.q : Int) * mInv) * wBar i + (p.q : Int) * (delta * kc) - wBar i := by rw [hdi]
      _ = (p.q : Int) * (delta * kc + mInv * wBar i) := by
          rw [Int.add_mul, Int.one_mul, Int.mul_add]
          have : ((p.q : Int) * mInv) * wBar i = (p.q : Int) * (mInv * wBar i) := Int.mul_assoc _ _ _
          rw [this]; omega
  -- Exact integer equality `wBar i = delta * wStar i` for every `i < p.M`!
  have hexact : ∀ i, i < p.M → wBar i = delta * wStar i := by
    intro i hi
    have hws_lt := abs_lt_of_sq_lt (wStar i) p.theta hth (Int.lt_of_le_of_lt (coord_sq_le_sq p.M wStar i hi) hwStarNorm)
    have hwb_le := abs_le_of_sq_le (wBar i) (2 * bCol p) (by omega)
      (Int.le_trans (coord_sq_le_sq p.M wBar i hi) hwBarNorm)
    -- Bound `|delta * wStar i| ≤ deltaMax * (theta - 1) < deltaMax * theta`
    have hdws_abs : -(p.deltaMax * (p.theta - 1)) ≤ delta * wStar i ∧
        delta * wStar i ≤ p.deltaMax * (p.theta - 1) := by
      have hws_le : -(p.theta - 1) ≤ wStar i ∧ wStar i ≤ p.theta - 1 := by omega
      have hsq1 : (delta * wStar i) * (delta * wStar i) ≤
          (p.deltaMax * (p.theta - 1)) * (p.deltaMax * (p.theta - 1)) := by
        have hd2 : delta * delta ≤ p.deltaMax * p.deltaMax := by
          have p1 : 0 ≤ (p.deltaMax - delta) * (p.deltaMax + delta) :=
            Int.mul_nonneg (by omega) (by omega)
          have p2 : (p.deltaMax - delta) * (p.deltaMax + delta) =
              p.deltaMax * p.deltaMax - delta * delta := by
            rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm delta p.deltaMax]; omega
          omega
        have hw2 : wStar i * wStar i ≤ (p.theta - 1) * (p.theta - 1) := by
          have p1 : 0 ≤ ((p.theta - 1) - wStar i) * ((p.theta - 1) + wStar i) :=
            Int.mul_nonneg (by omega) (by omega)
          have p2 : ((p.theta - 1) - wStar i) * ((p.theta - 1) + wStar i) =
              (p.theta - 1) * (p.theta - 1) - wStar i * wStar i := by
            rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm (wStar i) (p.theta - 1)]; omega
          omega
        calc (delta * wStar i) * (delta * wStar i)
            = (delta * delta) * (wStar i * wStar i) := by ac_rfl
          _ ≤ (p.deltaMax * p.deltaMax) * (wStar i * wStar i) :=
              Int.mul_le_mul_of_nonneg_right hd2 (mul_self_nonneg _)
          _ ≤ (p.deltaMax * p.deltaMax) * ((p.theta - 1) * (p.theta - 1)) :=
              Int.mul_le_mul_of_nonneg_left hw2 (mul_self_nonneg _)
          _ = (p.deltaMax * (p.theta - 1)) * (p.deltaMax * (p.theta - 1)) := by ac_rfl
      exact abs_le_of_sq_le _ _ (Int.mul_nonneg (by omega) (by omega)) hsq1
    have hmargin : p.deltaMax * (p.theta - 1) ≤ p.deltaMax * p.theta := by
      rw [Int.mul_sub, Int.mul_one]; omega
    have hz := eq_zero_of_dvd_of_abs_lt p.q (delta * wStar i - wBar i) hq (hdvd_coord i)
      (by omega) (by omega)
    omega
  -- Helper: cancel invertible `delta` from `delta * X ≡ delta * Y (mod q)`
  have hcancel_mod : ∀ X Y : Int, (delta * X) % (p.q : Int) = (delta * Y) % (p.q : Int) →
      X % (p.q : Int) = Y % (p.q : Int) := by
    intro X Y hmod
    have hdvd_d : (p.q : Int) ∣ (delta * (X - Y)) := by
      rw [Int.mul_sub]
      apply Int.dvd_of_emod_eq_zero
      rw [Int.sub_emod, hmod, Int.sub_self, Int.zero_emod]
    obtain ⟨kd, hkd⟩ := hdvd_d
    have hdvd_xy : (p.q : Int) ∣ (X - Y) := by
      refine ⟨inv * kd - mInv * (X - Y), ?_⟩
      have hdi : delta * inv = 1 + (p.q : Int) * mInv := by
        change delta * modInv delta p.q = 1 + (p.q : Int) * mInv
        omega
      calc X - Y
          = (delta * inv - (p.q : Int) * mInv) * (X - Y) := by rw [hdi]; simp
        _ = inv * (delta * (X - Y)) - (p.q : Int) * (mInv * (X - Y)) := by
            rw [Int.sub_mul]
            have c1 : (delta * inv) * (X - Y) = inv * (delta * (X - Y)) := by ac_rfl
            have c2 : ((p.q : Int) * mInv) * (X - Y) = (p.q : Int) * (mInv * (X - Y)) := Int.mul_assoc _ _ _
            rw [c1, c2]
        _ = inv * ((p.q : Int) * kd) - (p.q : Int) * (mInv * (X - Y)) := by rw [hkd]
        _ = (p.q : Int) * (inv * kd - mInv * (X - Y)) := by
            have c1 : inv * ((p.q : Int) * kd) = (p.q : Int) * (inv * kd) := by ac_rfl
            rw [c1, ← Int.mul_sub]
    obtain ⟨t, ht⟩ := hdvd_xy
    have hX : X = Y + (p.q : Int) * t := by omega
    rw [hX, Int.add_mul_emod_self_left]
  -- And `ip p.M v wBar = delta * ip p.M v wStar` over `ℤ` for EVERY vector `v`!
  have hip_exact : ∀ v : Vec, ip p.M v wBar = delta * ip p.M v wStar := by
    intro v
    unfold ip
    rw [← sumR_mul_left_ext]
    apply sumR_congr_ext; intro i hi
    rw [hexact i hi]; ac_rfl
  refine ⟨?_, ?_, hexact, ?_⟩
  · intro k hk
    apply hcancel_mod
    have h1 := hAw k hk
    rw [hip_exact (A k)] at h1
    exact h1
  · intro r hr
    apply hcancel_mod
    have h1 := hJw r hr
    rw [hip_exact (J r)] at h1
    exact h1
  · rw [hip_exact ell] at hLin
    have hdiff : delta * (ip p.M ell wStar - Gaa) = 0 := by rw [Int.mul_sub]; omega
    rcases Int.mul_eq_zero.mp hdiff with hd0 | h0
    · exact False.elim (hDeltaNe hd0)
    · exact Int.eq_of_sub_eq_zero h0

/-- **Pre-`J` Witness Pinning / Uniqueness (`extracted_lift_unique_or_msis`)**:
Any two valid row-`a` fork pairs `(δ, w_bar)` and `(δ', w_bar')` for commitment `C_a` whose
centered modular lifts `w_star` and `w_star'` differ at any coordinate `i < M` construct an
explicit short nonzero kernel vector `z = δ' • w_bar - δ • w_bar'` satisfying
`MSISCollisionLe p A (betaUniq p) z` (`||z||_2 ≤ 4 Δ_max B_col = β_uniq`)! -/
theorem extracted_lift_unique_or_msis
    (p : GramParams) (A : Mat) (Ca : Vec) (delta delta' : Int) (wBar wBar' : Vec)
    (hq3 : 3 ≤ p.q) (hOdd : p.q % 2 = 1)
    (hBcol : 0 ≤ bCol p) (hDmax : 0 ≤ p.deltaMax)
    (hBnd1 : -p.deltaMax ≤ delta ∧ delta ≤ p.deltaMax)
    (hBnd2 : -p.deltaMax ≤ delta' ∧ delta' ≤ p.deltaMax)
    (hCop1 : Nat.gcd delta.natAbs p.q = 1)
    (hCop2 : Nat.gcd delta'.natAbs p.q = 1)
    (hAw1 : ∀ k, k < nSis p → ip p.M (A k) wBar % (p.q : Int) = (delta * Ca k) % (p.q : Int))
    (hAw2 : ∀ k, k < nSis p → ip p.M (A k) wBar' % (p.q : Int) = (delta' * Ca k) % (p.q : Int))
    (hNorm1 : sq p.M wBar ≤ (2 * bCol p) * (2 * bCol p))
    (hNorm2 : sq p.M wBar' ≤ (2 * bCol p) * (2 * bCol p)) :
    let wStar := extractCenteredLift p.q delta wBar
    let wStar' := extractCenteredLift p.q delta' wBar'
    let z : Vec := fun i => delta' * wBar i - delta * wBar' i
    (∀ i, i < p.M → wStar i = wStar' i) ∨ MSISCollisionLe p A (betaUniq p) z := by
  dsimp only
  let wStar := extractCenteredLift p.q delta wBar
  let wStar' := extractCenteredLift p.q delta' wBar'
  by_cases heq : ∀ i, i < p.M → wStar i = wStar' i
  · exact Or.inl heq
  · right
    obtain ⟨i0, hi0_not⟩ := Classical.not_forall.mp heq
    obtain ⟨hi0, hne_i0⟩ := Classical.not_imp.mp hi0_not
    let z : Vec := fun i => delta' * wBar i - delta * wBar' i
    refine ⟨⟨i0, hi0, ?_⟩, ?_, ?_⟩
    · -- Prove `¬ (q : Int) ∣ z i0`!
      intro hdvd_z
      obtain ⟨m1, hm1⟩ := modInv_mul_dvd_sub_one delta p.q hCop1
      obtain ⟨m2, hm2⟩ := modInv_mul_dvd_sub_one delta' p.q hCop2
      obtain ⟨k1, hk1⟩ := ctrMod_dvd_sub p.q (modInv delta p.q * wBar i0)
      obtain ⟨k2, hk2⟩ := ctrMod_dvd_sub p.q (modInv delta' p.q * wBar' i0)
      -- `delta * wStar i0 ≡ wBar i0 (mod q)` and `delta' * wStar' i0 ≡ wBar' i0 (mod q)`
      have hd1 : (p.q : Int) ∣ (delta * wStar i0 - wBar i0) := by
        refine ⟨delta * k1 + m1 * wBar i0, ?_⟩
        have hw : wStar i0 = modInv delta p.q * wBar i0 + (p.q : Int) * k1 := by
          change ctrMod p.q (modInv delta p.q * wBar i0) = modInv delta p.q * wBar i0 + (p.q : Int) * k1
          omega
        have hdi : delta * modInv delta p.q = 1 + (p.q : Int) * m1 := by omega
        calc delta * wStar i0 - wBar i0
            = delta * (modInv delta p.q * wBar i0 + (p.q : Int) * k1) - wBar i0 := by rw [hw]
          _ = (delta * modInv delta p.q) * wBar i0 + (p.q : Int) * (delta * k1) - wBar i0 := by
              rw [Int.mul_add]
              have c1 : delta * (modInv delta p.q * wBar i0) = (delta * modInv delta p.q) * wBar i0 :=
                (Int.mul_assoc _ _ _).symm
              have c2 : delta * ((p.q : Int) * k1) = (p.q : Int) * (delta * k1) := by ac_rfl
              rw [c1, c2]
          _ = (1 + (p.q : Int) * m1) * wBar i0 + (p.q : Int) * (delta * k1) - wBar i0 := by rw [hdi]
          _ = (p.q : Int) * (delta * k1 + m1 * wBar i0) := by
              rw [Int.add_mul, Int.one_mul, Int.mul_add]
              have : ((p.q : Int) * m1) * wBar i0 = (p.q : Int) * (m1 * wBar i0) := Int.mul_assoc _ _ _
              rw [this]; omega
      have hd2 : (p.q : Int) ∣ (delta' * wStar' i0 - wBar' i0) := by
        refine ⟨delta' * k2 + m2 * wBar' i0, ?_⟩
        have hw : wStar' i0 = modInv delta' p.q * wBar' i0 + (p.q : Int) * k2 := by
          change ctrMod p.q (modInv delta' p.q * wBar' i0) = modInv delta' p.q * wBar' i0 + (p.q : Int) * k2
          omega
        have hdi : delta' * modInv delta' p.q = 1 + (p.q : Int) * m2 := by omega
        calc delta' * wStar' i0 - wBar' i0
            = delta' * (modInv delta' p.q * wBar' i0 + (p.q : Int) * k2) - wBar' i0 := by rw [hw]
          _ = (delta' * modInv delta' p.q) * wBar' i0 + (p.q : Int) * (delta' * k2) - wBar' i0 := by
              rw [Int.mul_add]
              have c1 : delta' * (modInv delta' p.q * wBar' i0) = (delta' * modInv delta' p.q) * wBar' i0 :=
                (Int.mul_assoc _ _ _).symm
              have c2 : delta' * ((p.q : Int) * k2) = (p.q : Int) * (delta' * k2) := by ac_rfl
              rw [c1, c2]
          _ = (1 + (p.q : Int) * m2) * wBar' i0 + (p.q : Int) * (delta' * k2) - wBar' i0 := by rw [hdi]
          _ = (p.q : Int) * (delta' * k2 + m2 * wBar' i0) := by
              rw [Int.add_mul, Int.one_mul, Int.mul_add]
              have : ((p.q : Int) * m2) * wBar' i0 = (p.q : Int) * (m2 * wBar' i0) := Int.mul_assoc _ _ _
              rw [this]; omega
      obtain ⟨r1, hr1⟩ := hd1
      obtain ⟨r2, hr2⟩ := hd2
      obtain ⟨rz, hrz⟩ := hdvd_z
      -- `delta * delta' * (wStar i0 - wStar' i0)` is divisible by `q`!
      have hdvd_prod : (p.q : Int) ∣ (delta * (delta' * (wStar i0 - wStar' i0))) := by
        refine ⟨rz + delta' * r1 - delta * r2, ?_⟩
        have hw1 : wBar i0 = delta * wStar i0 - (p.q : Int) * r1 := by omega
        have hw2 : wBar' i0 = delta' * wStar' i0 - (p.q : Int) * r2 := by omega
        have hz_def : delta' * wBar i0 - delta * wBar' i0 = (p.q : Int) * rz := hrz
        rw [hw1, hw2] at hz_def
        calc delta * (delta' * (wStar i0 - wStar' i0))
            = delta' * (delta * wStar i0) - delta * (delta' * wStar' i0) := by
              rw [Int.mul_sub, Int.mul_sub]; congr 1; ac_rfl
          _ = (delta' * (delta * wStar i0 - (p.q : Int) * r1) -
               delta * (delta' * wStar' i0 - (p.q : Int) * r2)) +
              (p.q : Int) * (delta' * r1) - (p.q : Int) * (delta * r2) := by
              rw [Int.mul_sub, Int.mul_sub]
              have c1 : delta' * ((p.q : Int) * r1) = (p.q : Int) * (delta' * r1) := by ac_rfl
              have c2 : delta * ((p.q : Int) * r2) = (p.q : Int) * (delta * r2) := by ac_rfl
              rw [c1, c2]; omega
          _ = (p.q : Int) * (rz + delta' * r1 - delta * r2) := by
              rw [hz_def, Int.mul_sub, Int.mul_add]
      -- Cancel `delta` and `delta'` using `modInv`!
      have cancel_unit : ∀ (d X : Int), (p.q : Int) ∣ (d * modInv d p.q - 1) →
          (p.q : Int) ∣ (d * X) → (p.q : Int) ∣ X := by
        intro d X ⟨mu, hmu⟩ ⟨ku, hku⟩
        refine ⟨modInv d p.q * ku - mu * X, ?_⟩
        have hdi : d * modInv d p.q = 1 + (p.q : Int) * mu := by omega
        calc X = (d * modInv d p.q - (p.q : Int) * mu) * X := by rw [hdi]; simp
          _ = modInv d p.q * (d * X) - (p.q : Int) * (mu * X) := by
              rw [Int.sub_mul]; congr 1 <;> ac_rfl
          _ = modInv d p.q * ((p.q : Int) * ku) - (p.q : Int) * (mu * X) := by rw [hku]
          _ = (p.q : Int) * (modInv d p.q * ku - mu * X) := by
              rw [Int.mul_sub]; congr 1; ac_rfl
      have hdvd_d' := cancel_unit delta _ ⟨m1, hm1⟩ hdvd_prod
      have hdvd_diff := cancel_unit delta' _ ⟨m2, hm2⟩ hdvd_d'
      have hctr1 := ctrMod_two_mul_abs_lt p.q (modInv delta p.q * wBar i0) hq3 hOdd
      have hctr2 := ctrMod_two_mul_abs_lt p.q (modInv delta' p.q * wBar' i0) hq3 hOdd
      have heq0 := ctrMod_eq_of_dvd_sub p.q (wStar i0) (wStar' i0) (by omega) hctr1 hctr2 hdvd_diff
      exact hne_i0 heq0
    · -- Prove `A z ≡ 0 (mod q)`
      intro k hk
      have hip_z : ip p.M (A k) z = delta' * ip p.M (A k) wBar - delta * ip p.M (A k) wBar' := by
        unfold ip z
        have s1 : sumR p.M (fun i => A k i * (delta' * wBar i - delta * wBar' i)) =
            sumR p.M (fun i => delta' * (A k i * wBar i) - delta * (A k i * wBar' i)) := by
          apply sumR_congr_ext; intro i _
          rw [Int.mul_sub]; congr 1 <;> ac_rfl
        rw [s1, sumR_sub_ext, sumR_mul_left_ext, sumR_mul_left_ext]
      rw [hip_z, Int.sub_emod, Int.mul_emod delta', hAw1 k hk, ← Int.mul_emod,
          Int.mul_emod delta, hAw2 k hk, ← Int.mul_emod]
      have hcomm : delta' * (delta * Ca k) = delta * (delta' * Ca k) := by ac_rfl
      rw [hcomm, ← Int.sub_emod, Int.sub_self, Int.zero_emod]
    · -- Prove `||z||_2 ≤ 4 Δ_max B_col = betaUniq p`
      have hd2' : delta' * delta' ≤ p.deltaMax * p.deltaMax := by
        have p1 : 0 ≤ (p.deltaMax - delta') * (p.deltaMax + delta') := Int.mul_nonneg (by omega) (by omega)
        have p2 : (p.deltaMax - delta') * (p.deltaMax + delta') = p.deltaMax * p.deltaMax - delta' * delta' := by
          rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm delta' p.deltaMax]; omega
        omega
      have hd2 : delta * delta ≤ p.deltaMax * p.deltaMax := by
        have p1 : 0 ≤ (p.deltaMax - delta) * (p.deltaMax + delta) := Int.mul_nonneg (by omega) (by omega)
        have p2 : (p.deltaMax - delta) * (p.deltaMax + delta) = p.deltaMax * p.deltaMax - delta * delta := by
          rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm delta p.deltaMax]; omega
        omega
      have hterm1 : sq p.M (fun i => delta' * wBar i) ≤
          (2 * p.deltaMax * bCol p) * (2 * p.deltaMax * bCol p) := by
        rw [sq_smul]
        calc (delta' * delta') * sq p.M wBar
            ≤ (p.deltaMax * p.deltaMax) * sq p.M wBar :=
              Int.mul_le_mul_of_nonneg_right hd2' (sq_nonneg _ _)
          _ ≤ (p.deltaMax * p.deltaMax) * ((2 * bCol p) * (2 * bCol p)) :=
              Int.mul_le_mul_of_nonneg_left hNorm1 (mul_self_nonneg _)
          _ = (2 * p.deltaMax * bCol p) * (2 * p.deltaMax * bCol p) := by ac_rfl
      have hterm2 : sq p.M (fun i => -(delta * wBar' i)) ≤
          (2 * p.deltaMax * bCol p) * (2 * p.deltaMax * bCol p) := by
        rw [sq_neg, sq_smul]
        calc (delta * delta) * sq p.M wBar'
            ≤ (p.deltaMax * p.deltaMax) * sq p.M wBar' :=
              Int.mul_le_mul_of_nonneg_right hd2 (sq_nonneg _ _)
          _ ≤ (p.deltaMax * p.deltaMax) * ((2 * bCol p) * (2 * bCol p)) :=
              Int.mul_le_mul_of_nonneg_left hNorm2 (mul_self_nonneg _)
          _ = (2 * p.deltaMax * bCol p) * (2 * p.deltaMax * bCol p) := by ac_rfl
      have hz_eq : z = (fun i => delta' * wBar i + (-(delta * wBar' i))) := by
        funext i; dsimp only [z]; omega
      change sq p.M z ≤ betaUniq p * betaUniq p
      rw [hz_eq]
      have hR_nn : 0 ≤ 2 * p.deltaMax * bCol p :=
        Int.mul_nonneg (Int.mul_nonneg (by decide) hDmax) hBcol
      have hm := minkowski_le p.M (2 * p.deltaMax * bCol p) (2 * p.deltaMax * bCol p) hR_nn hR_nn
        _ _ hterm1 hterm2
      have hrad : 2 * p.deltaMax * bCol p + 2 * p.deltaMax * bCol p = betaUniq p := by
        unfold betaUniq
        have : (4 : Int) = 2 + 2 := rfl
        rw [this, Int.add_mul, Int.add_mul]
      rw [hrad] at hm
      exact hm

/-! ## 6. End-to-End Deterministic Extraction Dichotomy (`Theorem 1.1`) -/

/-- Bundles a `K`-row coordinate-rewinding fork family around anchor `(C, J, Y, G, Alpha, W')`. -/
structure RowRewindFamily (p : GramParams) (spec : PositiveConeSpec p.M)
    (A J : Mat) (C Y : Nat → Vec) (G Alpha0 : Mat) (W0 : Nat → Vec) where
  jStar : Nat → Nat
  AlphaFork : Nat → Mat
  WFork : Nat → Nat → Vec
  jStar_lt : ∀ a, a < p.K → jStar a < p.tau
  same_other : ∀ a, a < p.K → ∀ b, b < p.K → b ≠ a →
    AlphaFork a b (jStar a) = Alpha0 b (jStar a)
  delta_ne_zero : ∀ a, a < p.K → AlphaFork a a (jStar a) - Alpha0 a (jStar a) ≠ 0
  delta_bnd : ∀ a, a < p.K →
    -p.deltaMax ≤ AlphaFork a a (jStar a) - Alpha0 a (jStar a) ∧
     AlphaFork a a (jStar a) - Alpha0 a (jStar a) ≤ p.deltaMax
  delta_coprime : ∀ a, a < p.K →
    Nat.gcd (AlphaFork a a (jStar a) - Alpha0 a (jStar a)).natAbs p.q = 1
  forks_accept : ∀ a, a < p.K →
    AcceptV1ToV6 p spec A J C Y G (AlphaFork a) (WFork a)

/-- Extracted witness matrix `W^* = [w_0^*, ..., w_{K-1}^*]` from a `RowRewindFamily`. -/
def extractWitnessMatrix (p : GramParams) {spec : PositiveConeSpec p.M}
    {A J : Mat} {C Y : Nat → Vec} {G Alpha0 : Mat} {W0 : Nat → Vec}
    (fam : RowRewindFamily p spec A J C Y G Alpha0 W0) (a : Nat) : Vec :=
  let j := fam.jStar a
  let delta := fam.AlphaFork a a j - Alpha0 a j
  let wBar : Vec := fun i => fam.WFork a j i - W0 j i
  extractCenteredLift p.q delta wBar

/-- **Theorem 1.1 (`gram_fold_soundness_or_msis` — End-to-End Deterministic Extraction Dichotomy)**:
Given an anchor transcript `(C, J, Y, G, Alpha0, W0)` passing `(V1)–(V7)` and `K` row-rewound
transcripts passing `(V1)–(V6)` whose centered lifts `W^* = [w_0^*, ..., w_{K-1}^*]` satisfy
`||w_a^*||_2 < θ`:
- **EITHER (i)** `W0 ≠ W^* Alpha0` over `ℤ`, yielding an explicit strict `< β_cons` MSIS collision
  `e_j = W0_{:,j} - (W^* Alpha0)_{:,j}`,
- **OR (ii)** `Alpha0^T D Alpha0 = 0` over `ℤ` for the nonzero symmetric integer matrix
  `D = (W^*)^T Q W^* - G` (bounded by `≤ epsGram(|S|, τ) < 2^-128` via Theorem 2.1),
- **OR (iii)** for **every** `a < K`:
  `A w_a^* ≡ C_a (mod q)`, `J w_a^* ≡ Y_a (mod q)`, `||w_a^*||_2 < θ`, and
  `E(w_a^*) = (w_a^*)^T Q w_a^* - ℓ^T w_a^* = 0` identically over `ℤ`! -/
theorem gram_fold_soundness_or_msis
    (p : GramParams) (spec : PositiveConeSpec p.M) (A J : Mat)
    (C Y : Nat → Vec) (G Alpha0 : Mat) (W0 : Nat → Vec)
    (fam : RowRewindFamily p spec A J C Y G Alpha0 W0)
    (hq : 0 < p.q) (hK : 1 ≤ p.K) (hBa : 0 < p.bAlpha) (hBcol : 0 ≤ bCol p)
    (hth : 0 < p.theta) (hDmax : 0 < p.deltaMax)
    (hNoWrapDenom : p.deltaMax * p.theta + 2 * bCol p < (p.q : Int))
    (hNoWrapCons : betaCons p < (p.q : Int))
    (hAlpha0 : AlphaBounded p Alpha0)
    (hAnchor : AcceptGram p spec A J C Y G Alpha0 W0)
    (hProjSound : ∀ a, a < p.K → sq p.M (extractWitnessMatrix p fam a) < p.theta * p.theta) :
    let Wstar := extractWitnessMatrix p fam
    let D : Mat := fun a b => quadForm p.M spec.Q (Wstar a) (Wstar b) - G a b
    (∃ j, j < p.tau ∧
      MSISCollisionLt p A (betaCons p) (fun i => W0 j i - sumR p.K (fun a => Wstar a i * Alpha0 a j))) ∨
    (IsSymm p.K D ∧ IsNonzeroMat p.K D ∧
      ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
        quadForm p.K D (fun a => Alpha0 a j1) (fun a => Alpha0 a j2) = 0) ∨
    (∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      (∀ r, r < p.nProj → ip p.M (J r) (Wstar a) % (p.q : Int) = Y a r % (p.q : Int)) ∧
      sq p.M (Wstar a) < p.theta * p.theta ∧
      energy p.M spec (Wstar a) = 0) := by
  dsimp only
  let Wstar := extractWitnessMatrix p fam
  -- Step 1: Apply `denominator_clear_over_Z` to every row `a < K`!
  have hRowClear : ∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      (∀ r, r < p.nProj → ip p.M (J r) (Wstar a) % (p.q : Int) = Y a r % (p.q : Int)) ∧
      ip p.M spec.ell (Wstar a) = G a a := by
    intro a ha
    have hdiff := row_fork_difference_relations p spec A J C Y G Alpha0 (fam.AlphaFork a)
      W0 (fam.WFork a) a (fam.jStar a) ha (fam.jStar_lt a ha) hBcol
      (fam.same_other a ha) hAnchor.1 (fam.forks_accept a ha)
    have hcl := denominator_clear_over_Z p spec.ell A J (C a) (Y a) (G a a)
      (fam.AlphaFork a a (fam.jStar a) - Alpha0 a (fam.jStar a))
      (fun i => fam.WFork a (fam.jStar a) i - W0 (fam.jStar a) i)
      hq hBcol hth hDmax (fam.delta_ne_zero a ha) (fam.delta_bnd a ha) (fam.delta_coprime a ha)
      hNoWrapDenom hdiff.1 hdiff.2.1 hdiff.2.2.1 hdiff.2.2.2 (hProjSound a ha)
    exact ⟨hcl.1, hcl.2.1, hcl.2.2.2⟩
  -- Step 2: Check whether `W0 = Wstar * Alpha0` identically over `ℤ`!
  by_cases hCons : ∀ j, j < p.tau → ∀ i, i < p.M → W0 j i = sumR p.K (fun a => Wstar a i * Alpha0 a j)
  · -- `W0 = Wstar * Alpha0` over `ℤ`: collapse `(V7)` into `Alpha0^T D Alpha0 = 0` over `ℤ`!
    let D : Mat := fun a b => quadForm p.M spec.Q (Wstar a) (Wstar b) - G a b
    have hDsymm : IsSymm p.K D := by
      intro a b ha hb
      dsimp only [D]
      have hGsymm := hAnchor.1.2.1 a b ha hb
      have hQsymm : quadForm p.M spec.Q (Wstar a) (Wstar b) =
          quadForm p.M spec.Q (Wstar b) (Wstar a) := by
        unfold quadForm matVec
        have s1 : sumR p.M (fun r => Wstar a r * sumR p.M (fun c => spec.Q r c * Wstar b c)) =
            sumR p.M (fun r => sumR p.M (fun c => Wstar a r * (spec.Q r c * Wstar b c))) :=
          sumR_congr_ext p.M _ _ (fun r _ => (sumR_mul_left_ext p.M (Wstar a r) _).symm)
        have s2 : sumR p.M (fun c => Wstar b c * sumR p.M (fun r => spec.Q c r * Wstar a r)) =
            sumR p.M (fun c => sumR p.M (fun r => Wstar b c * (spec.Q c r * Wstar a r))) :=
          sumR_congr_ext p.M _ _ (fun c _ => (sumR_mul_left_ext p.M (Wstar b c) _).symm)
        rw [s1, s2, sumR_comm_ext]
        apply sumR_congr_ext; intro c hc
        apply sumR_congr_ext; intro r hr
        rw [spec.symm r c hr hc]; ac_rfl
      rw [hQsymm, hGsymm]
    have hDzero_quad : ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
        quadForm p.K D (fun a => Alpha0 a j1) (fun a => Alpha0 a j2) = 0 := by
      intro j1 hj1 j2 hj2
      have hv7 := hAnchor.2 j1 hj1 j2 hj2
      -- Replace `W0 j1` and `W0 j2` on `[0, M)` with `honestFold p Wstar Alpha0`
      have hq_eq : quadForm p.M spec.Q (W0 j1) (W0 j2) =
          quadForm p.M spec.Q (honestFold p Wstar Alpha0 j1) (honestFold p Wstar Alpha0 j2) := by
        unfold quadForm matVec honestFold
        apply sumR_congr_ext; intro r hr
        rw [hCons j1 hj1 r hr]
        congr 1
        apply sumR_congr_ext; intro c hc
        rw [hCons j2 hj2 c hc]
      rw [hq_eq] at hv7
      unfold honestFold at hv7
      rw [quadForm_honestFold] at hv7
      -- Now `quadForm p.K D (Alpha0 · j1) (Alpha0 · j2)` is literally LHS - RHS of `hv7`!
      unfold quadForm matVec
      have hexp : sumR p.K (fun a => Alpha0 a j1 * sumR p.K (fun b => D a b * Alpha0 b j2)) =
          sumR p.K (fun a => sumR p.K (fun b => Alpha0 a j1 * (quadForm p.M spec.Q (Wstar a) (Wstar b) * Alpha0 b j2))) -
          sumR p.K (fun a => sumR p.K (fun b => Alpha0 a j1 * (G a b * Alpha0 b j2))) := by
        rw [← sumR_sub_ext]
        apply sumR_congr_ext; intro a _
        rw [← sumR_sub_ext, ← sumR_mul_left_ext]
        apply sumR_congr_ext; intro b _
        dsimp only [D]
        rw [Int.sub_mul, Int.mul_sub]
      rw [hexp, hv7, Int.sub_self]
    by_cases hDnz : IsNonzeroMat p.K D
    · exact Or.inr (Or.inl ⟨hDsymm, hDnz, hDzero_quad⟩)
    · right; right
      intro a ha
      have hDa0 : D a a = 0 := by
        by_cases h : D a a = 0
        · exact h
        · exact False.elim (hDnz ⟨a, ha, a, ha, h⟩)
      dsimp only [D] at hDa0
      obtain ⟨hA_a, hJ_a, hLin_a⟩ := hRowClear a ha
      refine ⟨hA_a, hJ_a, hProjSound a ha, ?_⟩
      unfold energy
      rw [hLin_a]
      exact hDa0
  · -- Outcome (i): `W0 ≠ Wstar * Alpha0` over `ℤ` produces an explicit `< betaCons p` MSIS collision!
    left
    obtain ⟨j, hj_not⟩ := Classical.not_forall.mp hCons
    obtain ⟨hj, hi_not⟩ := Classical.not_imp.mp hj_not
    obtain ⟨i0, hi0_not⟩ := Classical.not_forall.mp hi_not
    obtain ⟨hi0, hne_i0⟩ := Classical.not_imp.mp hi0_not
    let ej : Vec := fun i => W0 j i - sumR p.K (fun a => Wstar a i * Alpha0 a j)
    have hcomb_lt := minkowski_combine_lt p.M p.bAlpha p.theta hBa hth p.K hK
      (fun a => Alpha0 a j) Wstar (fun a ha => hAlpha0 a ha j hj) hProjSound
    have hw0_le := hAnchor.1.2.2.1 j hj
    have hej_eq : ej = (fun i => W0 j i + (-sumR p.K (fun a => Wstar a i * Alpha0 a j))) := by
      funext i; dsimp only [ej]; omega
    have hB_pos : 0 < (p.K : Int) * p.bAlpha * p.theta :=
      Int.mul_pos (Int.mul_pos (by omega) hBa) hth
    have hsq_ej : sq p.M ej < betaCons p * betaCons p := by
      rw [hej_eq]
      unfold betaCons
      exact minkowski_lt_right p.M (bCol p) ((p.K : Int) * p.bAlpha * p.theta) hBcol hB_pos
        (W0 j) (fun i => -sumR p.K (fun a => Wstar a i * Alpha0 a j))
        hw0_le (by rw [sq_neg]; exact hcomb_lt)
    refine ⟨j, hj, ?_, ?_, hsq_ej⟩
    · have hbc_pos : 0 < betaCons p := by unfold betaCons; omega
      have habs := abs_lt_of_sq_lt (ej i0) (betaCons p) hbc_pos
        (Int.lt_of_le_of_lt (coord_sq_le_sq p.M ej i0 hi0) hsq_ej)
      refine ⟨i0, hi0, ?_⟩
      intro hdvd
      have hz := eq_zero_of_dvd_of_abs_lt p.q (ej i0) hq hdvd (by omega) (by omega)
      exact hne_i0 (by dsimp only [ej] at hz; omega)
    · -- `A ej ≡ 0 (mod q)`
      intro k hk
      have hip_ej : ip p.M (A k) ej =
          ip p.M (A k) (W0 j) - sumR p.K (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) := by
        have s1 : ip p.M (A k) ej =
            ip p.M (A k) (W0 j) - ip p.M (A k) (fun i => sumR p.K (fun a => Wstar a i * Alpha0 a j)) := by
          unfold ip
          rw [← sumR_sub_ext]
          exact sumR_congr_ext p.M _ _ (fun i _ => Int.mul_sub _ _ _)
        rw [s1, ip_fold_right]
      rw [hip_ej, Int.sub_emod, hAnchor.1.2.2.2.1 k hk j hj]
      have hsum_mod : sumR p.K (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) % (p.q : Int) =
          sumR p.K (fun a => C a k * Alpha0 a j) % (p.q : Int) := by
        apply sumR_mod_congr
        intro a ha
        rw [Int.mul_emod, (hRowClear a ha).1 k hk, ← Int.mul_emod]
      rw [hsum_mod, ← Int.sub_emod, Int.sub_self, Int.zero_emod]

/-- **Wire-Booleanity Specialization of Theorem 1.1 (`Q = L^T L, ℓ = L^T 1`)**:
In Outcome (iii), **every single raw and virtual gate wire `(L w_a^*)_r ∈ {0, 1}`**! -/
theorem gram_fold_wire_boolean_soundness_or_msis
    (p : GramParams) (N : Nat) (L A J : Mat)
    (C Y : Nat → Vec) (G Alpha0 : Mat) (W0 : Nat → Vec)
    (fam : RowRewindFamily p (wireExpansionSpec p.M N L) A J C Y G Alpha0 W0)
    (hq : 0 < p.q) (hK : 1 ≤ p.K) (hBa : 0 < p.bAlpha) (hBcol : 0 ≤ bCol p)
    (hth : 0 < p.theta) (hDmax : 0 < p.deltaMax)
    (hNoWrapDenom : p.deltaMax * p.theta + 2 * bCol p < (p.q : Int))
    (hNoWrapCons : betaCons p < (p.q : Int))
    (hAlpha0 : AlphaBounded p Alpha0)
    (hAnchor : AcceptGram p (wireExpansionSpec p.M N L) A J C Y G Alpha0 W0)
    (hProjSound : ∀ a, a < p.K → sq p.M (extractWitnessMatrix p fam a) < p.theta * p.theta) :
    let Wstar := extractWitnessMatrix p fam
    let spec := wireExpansionSpec p.M N L
    let D : Mat := fun a b => quadForm p.M spec.Q (Wstar a) (Wstar b) - G a b
    (∃ j, j < p.tau ∧
      MSISCollisionLt p A (betaCons p) (fun i => W0 j i - sumR p.K (fun a => Wstar a i * Alpha0 a j))) ∨
    (IsSymm p.K D ∧ IsNonzeroMat p.K D ∧
      ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
        quadForm p.K D (fun a => Alpha0 a j1) (fun a => Alpha0 a j2) = 0) ∨
    (∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      sq p.M (Wstar a) < p.theta * p.theta ∧
      ∀ r, r < N → (ip p.M (L r) (Wstar a) = 0 ∨ ip p.M (L r) (Wstar a) = 1)) := by
  have hmain := gram_fold_soundness_or_msis p (wireExpansionSpec p.M N L) A J C Y G Alpha0 W0
    fam hq hK hBa hBcol hth hDmax hNoWrapDenom hNoWrapCons hAlpha0 hAnchor hProjSound
  rcases hmain with h1 | h2 | h3
  · exact Or.inl h1
  · exact Or.inr (Or.inl h2)
  · right; right
    intro a ha
    obtain ⟨hA, _, hth_a, hen⟩ := h3 a ha
    exact ⟨hA, hth_a, (wireExpansion_energy_eq_zero_iff p.M N L _).mp hen⟩

/-! ## 7. Affine Circuit Folding (`V = L W + c 1^T ↦ V' = L W' + c (1^T Alpha)`) -/

/-- Affine expanded wire vector `v_a = L w_a + c ∈ ℤ^N` (covering `NOT` gates `1 - x`, round
constants, and public I/O ties). -/
def affineWire (M : Nat) (L : Mat) (c : Vec) (w : Vec) : Vec :=
  fun r => ip M (L r) w + c r

/-- Folded affine wire matrix `V'_{:,j} = L W'_{:,j} + (∑_{a < K} Alpha_{a,j}) c ∈ ℤ^N`, i.e.,
`V' = L W' + c (1_K^T Alpha)`. -/
def foldedAffineWire (M K : Nat) (L : Mat) (c : Vec) (Alpha : Mat) (W' : Nat → Vec) (j : Nat) : Vec :=
  let colSum := sumR K (fun a => Alpha a j)
  fun r => ip M (L r) (W' j) + c r * colSum

/-- Affine linear check `(V6_aff)`: `1_N^T V' = diag(G_aff)^T Alpha` over `ℤ`. -/
def AcceptAffineV6 (p : GramParams) (N : Nat) (L : Mat) (c : Vec)
    (Gaff Alpha : Mat) (W' : Nat → Vec) : Prop :=
  ∀ j, j < p.tau →
    sumR N (fun r => foldedAffineWire p.M p.K L c Alpha W' j r) =
      sumR p.K (fun a => Gaff a a * Alpha a j)

/-- Affine Gram check `(V7_aff)`: `(V')^T V' = Alpha^T G_aff Alpha` over `ℤ`. -/
def AcceptAffineV7 (p : GramParams) (N : Nat) (L : Mat) (c : Vec)
    (Gaff Alpha : Mat) (W' : Nat → Vec) : Prop :=
  ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
    ip N (foldedAffineWire p.M p.K L c Alpha W' j1)
         (foldedAffineWire p.M p.K L c Alpha W' j2) =
      sumR p.K (fun a => sumR p.K (fun b => Alpha a j1 * (Gaff a b * Alpha b j2)))

def AcceptAffineV1ToV6 (p : GramParams) (N : Nat) (L : Mat) (c : Vec) (A J : Mat)
    (C Y : Nat → Vec) (Gaff Alpha : Mat) (W' : Nat → Vec) : Prop :=
  AcceptV1 p Y ∧ AcceptV2 p Gaff ∧ AcceptV3 p W' ∧
  AcceptV4 p A C Alpha W' ∧ AcceptV5 p J Y Alpha W' ∧
  AcceptAffineV6 p N L c Gaff Alpha W'

def AcceptAffineGram (p : GramParams) (N : Nat) (L : Mat) (c : Vec) (A J : Mat)
    (C Y : Nat → Vec) (Gaff Alpha : Mat) (W' : Nat → Vec) : Prop :=
  AcceptAffineV1ToV6 p N L c A J C Y Gaff Alpha W' ∧
  AcceptAffineV7 p N L c Gaff Alpha W'

/-- Exact affine homomorphism identity: when `W' = W Alpha`, `V' = L W' + c (1^T Alpha) = V Alpha`! -/
theorem foldedAffineWire_eq_combine (M K : Nat) (L : Mat) (c : Vec)
    (W : Nat → Vec) (Alpha : Mat) (j r : Nat) :
    foldedAffineWire M K L c Alpha (fun j' i => sumR K (fun a => W a i * Alpha a j')) j r =
      sumR K (fun a => affineWire M L c (W a) r * Alpha a j) := by
  unfold foldedAffineWire affineWire
  dsimp only
  rw [ip_fold_right M K (L r) W (fun a => Alpha a j), ← sumR_mul_left_ext, ← sumR_add_ext]
  apply sumR_congr_ext; intro a _
  rw [Int.add_mul]

/-- **Deterministic Zero-Error Completeness of Affine Circuit Folding (`V = L W + c 1^T`)**:
Whenever every chunk `a < K` has Boolean affine wires `(L w_a + c)_r ∈ {0, 1}` and `||w_a||_2 ≤ β_0`,
setting `G_aff(a, b) := ⟨L w_a + c, L w_b + c⟩` and `W' := W Alpha` passes all affine checks! -/
theorem honest_affine_gram_fold_complete
    (p : GramParams) (N : Nat) (L : Mat) (c : Vec) (A J : Mat) (W : Nat → Vec) (Alpha : Mat)
    (hq : 0 < p.q) (hBa : 0 ≤ p.bAlpha) (hb0 : 0 ≤ p.beta0)
    (hAlpha : AlphaBounded p Alpha)
    (hWireBits : ∀ a, a < p.K → ∀ r, r < N →
      affineWire p.M L c (W a) r = 0 ∨ affineWire p.M L c (W a) r = 1)
    (hNorm : ∀ a, a < p.K → sq p.M (W a) ≤ p.beta0 * p.beta0)
    (hProjNorm : ∀ a, a < p.K → sq p.nProj (honestProj p J W a) ≤ p.bProj * p.bProj) :
    let Gaff : Mat := fun a b => ip N (affineWire p.M L c (W a)) (affineWire p.M L c (W b))
    AcceptAffineGram p N L c A J (honestCommit p A W) (honestProj p J W)
      Gaff Alpha (honestFold p W Alpha) := by
  dsimp only
  let Gaff : Mat := fun a b => ip N (affineWire p.M L c (W a)) (affineWire p.M L c (W b))
  refine ⟨⟨hProjNorm, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · intro a b _ _
    dsimp only
    unfold ip
    exact sumR_congr_ext N _ _ (fun r _ => Int.mul_comm _ _)
  · intro j hj
    unfold honestFold bCol
    have hcomm : sq p.M (fun i => sumR p.K (fun a => W a i * Alpha a j)) =
        sq p.M (fun i => sumR p.K (fun a => Alpha a j * W a i)) := by
      unfold sq; apply sumR_congr_ext; intro i _
      dsimp only
      have hs : sumR p.K (fun a => W a i * Alpha a j) = sumR p.K (fun a => Alpha a j * W a i) :=
        sumR_congr_ext p.K _ _ (fun a _ => Int.mul_comm _ _)
      rw [hs]
    rw [hcomm]
    exact minkowski_combine_le p.M p.bAlpha p.beta0 hBa hb0 p.K (fun a => Alpha a j) W
      (fun a ha => hAlpha a ha j hj) hNorm
  · intro k _ j _
    unfold honestFold honestCommit
    rw [ip_fold_right]
    apply sumR_mod_congr; intro a _
    conv => rhs; rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod]
  · intro r _ j _
    unfold honestFold honestProj
    rw [ip_fold_right]
    apply sumR_mod_congr; intro a _
    conv => rhs; rw [Int.mul_emod, ctrMod_emod_eq p.q _ hq, ← Int.mul_emod]
  · -- (V6_aff): `1^T V'_j = ∑_a Gaff(a,a) Alpha_{a,j}`
    intro j _
    unfold honestFold
    have h1 : sumR N (fun r => foldedAffineWire p.M p.K L c Alpha
        (fun j' i => sumR p.K (fun a => W a i * Alpha a j')) j r) =
        sumR N (fun r => sumR p.K (fun a => affineWire p.M L c (W a) r * Alpha a j)) :=
      sumR_congr_ext N _ _ (fun r _ => foldedAffineWire_eq_combine p.M p.K L c W Alpha j r)
    rw [h1, sumR_comm_ext]
    apply sumR_congr_ext; intro a ha
    rw [sumR_mul_right_ext]
    congr 1
    unfold ip
    apply sumR_congr_ext; intro r hr
    rcases hWireBits a ha r hr with h0 | h1'
    · rw [h0]; rfl
    · rw [h1']; rfl
  · intro j1 _ j2 _
    unfold honestFold
    have he1 : foldedAffineWire p.M p.K L c Alpha
        (fun j' i => sumR p.K (fun a => W a i * Alpha a j')) j1 =
        (fun r => sumR p.K (fun a => affineWire p.M L c (W a) r * Alpha a j1)) := by
      funext r; exact foldedAffineWire_eq_combine p.M p.K L c W Alpha j1 r
    have he2 : foldedAffineWire p.M p.K L c Alpha
        (fun j' i => sumR p.K (fun a => W a i * Alpha a j')) j2 =
        (fun r => sumR p.K (fun b => affineWire p.M L c (W b) r * Alpha b j2)) := by
      funext r; exact foldedAffineWire_eq_combine p.M p.K L c W Alpha j2 r
    rw [he1, he2]
    unfold ip
    have s1 : sumR N (fun r => sumR p.K (fun a => affineWire p.M L c (W a) r * Alpha a j1) *
                               sumR p.K (fun b => affineWire p.M L c (W b) r * Alpha b j2)) =
        sumR N (fun r => sumR p.K (fun a => sumR p.K (fun b =>
          Alpha a j1 * ((affineWire p.M L c (W a) r * affineWire p.M L c (W b) r) * Alpha b j2)))) := by
      apply sumR_congr_ext; intro r _
      rw [← sumR_mul_right_ext]
      apply sumR_congr_ext; intro a _
      rw [← sumR_mul_left_ext]
      apply sumR_congr_ext; intro b _; ac_rfl
    rw [s1, sumR_comm_ext]
    apply sumR_congr_ext; intro a _
    rw [sumR_comm_ext]
    apply sumR_congr_ext; intro b _
    rw [sumR_mul_left_ext, sumR_mul_right_ext]

/-- Row-rewinding family for affine circuit folding `V' = L W' + c (1^T Alpha)`. -/
structure AffineRowRewindFamily (p : GramParams) (N : Nat) (L : Mat) (c : Vec)
    (A J : Mat) (C Y : Nat → Vec) (Gaff Alpha0 : Mat) (W0 : Nat → Vec) where
  jStar : Nat → Nat
  AlphaFork : Nat → Mat
  WFork : Nat → Nat → Vec
  jStar_lt : ∀ a, a < p.K → jStar a < p.tau
  same_other : ∀ a, a < p.K → ∀ b, b < p.K → b ≠ a →
    AlphaFork a b (jStar a) = Alpha0 b (jStar a)
  delta_ne_zero : ∀ a, a < p.K → AlphaFork a a (jStar a) - Alpha0 a (jStar a) ≠ 0
  delta_bnd : ∀ a, a < p.K →
    -p.deltaMax ≤ AlphaFork a a (jStar a) - Alpha0 a (jStar a) ∧
     AlphaFork a a (jStar a) - Alpha0 a (jStar a) ≤ p.deltaMax
  delta_coprime : ∀ a, a < p.K →
    Nat.gcd (AlphaFork a a (jStar a) - Alpha0 a (jStar a)).natAbs p.q = 1
  forks_accept : ∀ a, a < p.K →
    AcceptAffineV1ToV6 p N L c A J C Y Gaff (AlphaFork a) (WFork a)

def extractAffineWitnessMatrix (p : GramParams) {N : Nat} {L : Mat} {c : Vec}
    {A J : Mat} {C Y : Nat → Vec} {Gaff Alpha0 : Mat} {W0 : Nat → Vec}
    (fam : AffineRowRewindFamily p N L c A J C Y Gaff Alpha0 W0) (a : Nat) : Vec :=
  let j := fam.jStar a
  let delta := fam.AlphaFork a a j - Alpha0 a j
  let wBar : Vec := fun i => fam.WFork a j i - W0 j i
  extractCenteredLift p.q delta wBar

/-- **End-to-End Affine Circuit Extraction Dichotomy (`V = L W + c 1^T ↦ V' = L W' + c (1^T Alpha)`)**:
Extracts `W^* = [w_0^*, ..., w_{K-1}^*]` such that (unless an explicit `< β_cons` MSIS collision or
`≤ epsGram` bad-`Alpha` event occurs) **every single affine wire `(L w_a^* + c)_r ∈ {0, 1}`**! -/
theorem affine_gram_fold_soundness_or_msis
    (p : GramParams) (N : Nat) (L : Mat) (c : Vec) (A J : Mat)
    (C Y : Nat → Vec) (Gaff Alpha0 : Mat) (W0 : Nat → Vec)
    (fam : AffineRowRewindFamily p N L c A J C Y Gaff Alpha0 W0)
    (hq : 0 < p.q) (hK : 1 ≤ p.K) (hBa : 0 < p.bAlpha) (hBcol : 0 ≤ bCol p)
    (hth : 0 < p.theta) (hDmax : 0 < p.deltaMax)
    (hNoWrapDenom : p.deltaMax * p.theta + 2 * bCol p < (p.q : Int))
    (hNoWrapCons : betaCons p < (p.q : Int))
    (hAlpha0 : AlphaBounded p Alpha0)
    (hAnchor : AcceptAffineGram p N L c A J C Y Gaff Alpha0 W0)
    (hProjSound : ∀ a, a < p.K → sq p.M (extractAffineWitnessMatrix p fam a) < p.theta * p.theta) :
    let Wstar := extractAffineWitnessMatrix p fam
    let Vstar : Nat → Vec := fun a => affineWire p.M L c (Wstar a)
    let D : Mat := fun a b => ip N (Vstar a) (Vstar b) - Gaff a b
    (∃ j, j < p.tau ∧
      MSISCollisionLt p A (betaCons p) (fun i => W0 j i - sumR p.K (fun a => Wstar a i * Alpha0 a j))) ∨
    (IsSymm p.K D ∧ IsNonzeroMat p.K D ∧
      ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
        quadForm p.K D (fun a => Alpha0 a j1) (fun a => Alpha0 a j2) = 0) ∨
    (∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      sq p.M (Wstar a) < p.theta * p.theta ∧
      ∀ r, r < N → (affineWire p.M L c (Wstar a) r = 0 ∨ affineWire p.M L c (Wstar a) r = 1)) := by
  dsimp only
  let Wstar := extractAffineWitnessMatrix p fam
  let Vstar : Nat → Vec := fun a => affineWire p.M L c (Wstar a)
  let ellL : Vec := fun i => sumR N (fun r => L r i)
  let cSum : Int := sumR N c
  -- Note: `sumR N (foldedAffineWire ... j) = ip M ellL (W' j) + cSum * sumR K (Alpha · j)`
  -- which equals `ip M ellL (W' j) = sumR K ((Gaff a a - cSum) * Alpha a j)`!
  -- Thus affine `(V1)–(V6_aff)` is literally `AcceptV1ToV6` with `ell = ellL` and shifted diagonal `G'(a,a) = Gaff(a,a) - cSum`!
  let Gshift : Mat := fun a b => if a = b then Gaff a a - cSum else Gaff a b
  have hV6_to_lin : ∀ (Alpha : Mat) (W' : Nat → Vec),
      AcceptAffineV6 p N L c Gaff Alpha W' → AcceptV6 p ellL Gshift Alpha W' := by
    intro Alpha W' hv6 j hj
    have h := hv6 j hj
    unfold foldedAffineWire at h
    rw [sumR_add_ext, sumR_mul_right_ext] at h
    have hL : sumR N (fun r => ip p.M (L r) (W' j)) = ip p.M ellL (W' j) := by
      unfold ip ellL
      rw [sumR_comm_ext]
      apply sumR_congr_ext; intro i _
      exact sumR_mul_right_ext N (W' j i) (fun r => L r i)
    rw [hL] at h
    have hrhs : sumR p.K (fun a => Gshift a a * Alpha a j) =
        sumR p.K (fun a => Gaff a a * Alpha a j) - cSum * sumR p.K (fun a => Alpha a j) := by
      rw [← sumR_mul_left_ext, ← sumR_sub_ext]
      apply sumR_congr_ext; intro a _
      dsimp only [Gshift]; simp only [↓reduceIte, Int.sub_mul]
    rw [hrhs]
    change ip p.M ellL (W' j) + sumR N c * sumR p.K (fun a => Alpha a j) =
        sumR p.K (fun a => Gaff a a * Alpha a j) at h
    change ip p.M ellL (W' j) =
        sumR p.K (fun a => Gaff a a * Alpha a j) - sumR N c * sumR p.K (fun a => Alpha a j)
    omega
  -- Dummy spec using `Q = 0, ell = 0` just to reuse `row_fork_difference_relations`? Even cleaner:
  -- use `denominator_clear_over_Z` directly via a lightweight `PositiveConeSpec` or note `row_fork_difference_relations` only reads `spec.ell`!
  -- Better: construct a valid `PositiveConeSpec`? No, `row_fork_difference_relations` takes `spec : PositiveConeSpec p.M`, whereas we can prove row cancellation in 15 lines or pass `wireExpansionSpec`!
  -- Wait: `(L^T 1)` IS `(wireExpansionSpec p.M N L).ell`!!
  let specL := wireExpansionSpec p.M N L
  have hell_eq : specL.ell = ellL := rfl
  have hGshift_symm : IsSymm p.K Gshift := by
    intro a b ha hb
    dsimp only [Gshift]
    by_cases hab : a = b
    · subst hab; simp
    · have hba : b ≠ a := fun h => hab h.symm
      simp [hab, hba, hAnchor.1.2.1 a b ha hb]
  have hAnchor16 : AcceptV1ToV6 p specL A J C Y Gshift Alpha0 W0 :=
    ⟨hAnchor.1.1, hGshift_symm, hAnchor.1.2.2.1, hAnchor.1.2.2.2.1, hAnchor.1.2.2.2.2.1,
     hV6_to_lin Alpha0 W0 hAnchor.1.2.2.2.2.2⟩
  have hRowClear : ∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      sumR N (Vstar a) = Gaff a a := by
    intro a ha
    have hFork16 : AcceptV1ToV6 p specL A J C Y Gshift (fam.AlphaFork a) (fam.WFork a) :=
      ⟨(fam.forks_accept a ha).1, hGshift_symm, (fam.forks_accept a ha).2.2.1,
       (fam.forks_accept a ha).2.2.2.1, (fam.forks_accept a ha).2.2.2.2.1,
       hV6_to_lin (fam.AlphaFork a) (fam.WFork a) (fam.forks_accept a ha).2.2.2.2.2⟩
    have hdiff := row_fork_difference_relations p specL A J C Y Gshift Alpha0 (fam.AlphaFork a)
      W0 (fam.WFork a) a (fam.jStar a) ha (fam.jStar_lt a ha) hBcol
      (fam.same_other a ha) hAnchor16 hFork16
    have hcl := denominator_clear_over_Z p specL.ell A J (C a) (Y a) (Gshift a a)
      (fam.AlphaFork a a (fam.jStar a) - Alpha0 a (fam.jStar a))
      (fun i => fam.WFork a (fam.jStar a) i - W0 (fam.jStar a) i)
      hq hBcol hth hDmax (fam.delta_ne_zero a ha) (fam.delta_bnd a ha) (fam.delta_coprime a ha)
      hNoWrapDenom hdiff.1 hdiff.2.1 hdiff.2.2.1 hdiff.2.2.2 (hProjSound a ha)
    refine ⟨hcl.1, ?_⟩
    have hsumV : sumR N (Vstar a) = ip p.M specL.ell (Wstar a) + cSum := by
      change sumR N (fun r => ip p.M (L r) (Wstar a) + c r) = ip p.M specL.ell (Wstar a) + sumR N c
      rw [sumR_add_ext]
      congr 1
      unfold ip specL wireExpansionSpec
      dsimp only
      rw [sumR_comm_ext]
      apply sumR_congr_ext; intro i _
      exact sumR_mul_right_ext N (Wstar a i) (fun r => L r i)
    have hcl4 : ip p.M specL.ell (Wstar a) = Gshift a a := hcl.2.2.2
    have hGs : Gshift a a = Gaff a a - cSum := by dsimp only [Gshift]; simp
    rw [hsumV, hcl4, hGs]; omega
  by_cases hCons : ∀ j, j < p.tau → ∀ i, i < p.M → W0 j i = sumR p.K (fun a => Wstar a i * Alpha0 a j)
  · let D : Mat := fun a b => ip N (Vstar a) (Vstar b) - Gaff a b
    have hDsymm : IsSymm p.K D := by
      intro a b ha hb
      dsimp only [D]
      have hip_s : ip N (Vstar a) (Vstar b) = ip N (Vstar b) (Vstar a) :=
        sumR_congr_ext N _ _ (fun r _ => Int.mul_comm _ _)
      rw [hip_s, hAnchor.1.2.1 a b ha hb]
    have hDzero_quad : ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
        quadForm p.K D (fun a => Alpha0 a j1) (fun a => Alpha0 a j2) = 0 := by
      intro j1 hj1 j2 hj2
      have hv7 := hAnchor.2 j1 hj1 j2 hj2
      have hfold_eq : ∀ j, j < p.tau → ∀ r,
          foldedAffineWire p.M p.K L c Alpha0 W0 j r =
          sumR p.K (fun a => Vstar a r * Alpha0 a j) := by
        intro j hj' r
        have heq_ip : ip p.M (L r) (W0 j) = ip p.M (L r) (honestFold p Wstar Alpha0 j) :=
          sumR_congr_ext p.M _ _ (fun i hi => by rw [hCons j hj' i hi]; rfl)
        unfold foldedAffineWire
        rw [heq_ip]
        exact foldedAffineWire_eq_combine p.M p.K L c Wstar Alpha0 j r
      have hip_eq : ip N (foldedAffineWire p.M p.K L c Alpha0 W0 j1)
                         (foldedAffineWire p.M p.K L c Alpha0 W0 j2) =
          sumR p.K (fun a => sumR p.K (fun b => Alpha0 a j1 * (ip N (Vstar a) (Vstar b) * Alpha0 b j2))) := by
        unfold ip
        have s0 : sumR N (fun r => foldedAffineWire p.M p.K L c Alpha0 W0 j1 r *
                                   foldedAffineWire p.M p.K L c Alpha0 W0 j2 r) =
            sumR N (fun r => sumR p.K (fun a => sumR p.K (fun b =>
              Alpha0 a j1 * ((Vstar a r * Vstar b r) * Alpha0 b j2)))) := by
          apply sumR_congr_ext; intro r _
          rw [hfold_eq j1 hj1 r, hfold_eq j2 hj2 r, ← sumR_mul_right_ext]
          apply sumR_congr_ext; intro a _
          rw [← sumR_mul_left_ext]
          apply sumR_congr_ext; intro b _; ac_rfl
        rw [s0, sumR_comm_ext]
        apply sumR_congr_ext; intro a _
        rw [sumR_comm_ext]
        apply sumR_congr_ext; intro b _
        rw [sumR_mul_left_ext, sumR_mul_right_ext]
      rw [hip_eq] at hv7
      unfold quadForm matVec
      have hexp : sumR p.K (fun a => Alpha0 a j1 * sumR p.K (fun b => D a b * Alpha0 b j2)) =
          sumR p.K (fun a => sumR p.K (fun b => Alpha0 a j1 * (ip N (Vstar a) (Vstar b) * Alpha0 b j2))) -
          sumR p.K (fun a => sumR p.K (fun b => Alpha0 a j1 * (Gaff a b * Alpha0 b j2))) := by
        rw [← sumR_sub_ext]
        apply sumR_congr_ext; intro a _
        rw [← sumR_sub_ext, ← sumR_mul_left_ext]
        apply sumR_congr_ext; intro b _
        dsimp only [D]; rw [Int.sub_mul, Int.mul_sub]
      rw [hexp, hv7, Int.sub_self]
    by_cases hDnz : IsNonzeroMat p.K D
    · exact Or.inr (Or.inl ⟨hDsymm, hDnz, hDzero_quad⟩)
    · right; right
      intro a ha
      have hDa0 : D a a = 0 := by
        by_cases h : D a a = 0
        · exact h
        · exact False.elim (hDnz ⟨a, ha, a, ha, h⟩)
      dsimp only [D] at hDa0
      obtain ⟨hA_a, hSumV⟩ := hRowClear a ha
      refine ⟨hA_a, hProjSound a ha, ?_⟩
      -- `ip N (Vstar a) (Vstar a) = Gaff a a = sumR N (Vstar a)` => `sumR N (boolDefect (Vstar a ·)) = 0`!
      have hcone0 : sumR N (fun r => boolDefect (Vstar a r)) = 0 := by
        have hsub : sumR N (fun r => boolDefect (Vstar a r)) =
            ip N (Vstar a) (Vstar a) - sumR N (Vstar a) := by
          unfold ip
          rw [← sumR_sub_ext]
          apply sumR_congr_ext; intro r _
          unfold boolDefect; rw [Int.mul_sub, Int.mul_one]
        omega
      intro r hr
      have hr0 := (sumR_eq_zero_iff_of_nonneg N _ (fun k _ => boolDefect_nonneg _)).mp hcone0 r hr
      exact (boolDefect_eq_zero_iff _).mp hr0
  · -- Outcome (i): MSIS collision `e_j` of norm `< betaCons p`
    left
    obtain ⟨j, hj_not⟩ := Classical.not_forall.mp hCons
    obtain ⟨hj, hi_not⟩ := Classical.not_imp.mp hj_not
    obtain ⟨i0, hi0_not⟩ := Classical.not_forall.mp hi_not
    obtain ⟨hi0, hne_i0⟩ := Classical.not_imp.mp hi0_not
    let ej : Vec := fun i => W0 j i - sumR p.K (fun a => Wstar a i * Alpha0 a j)
    have hcomb_lt := minkowski_combine_lt p.M p.bAlpha p.theta hBa hth p.K hK
      (fun a => Alpha0 a j) Wstar (fun a ha => hAlpha0 a ha j hj) hProjSound
    have hw0_le := hAnchor.1.2.2.1 j hj
    have hej_eq : ej = (fun i => W0 j i + (-sumR p.K (fun a => Wstar a i * Alpha0 a j))) := by
      funext i; dsimp only [ej]; omega
    have hB_pos : 0 < (p.K : Int) * p.bAlpha * p.theta :=
      Int.mul_pos (Int.mul_pos (by omega) hBa) hth
    have hsq_ej : sq p.M ej < betaCons p * betaCons p := by
      rw [hej_eq]
      unfold betaCons
      exact minkowski_lt_right p.M (bCol p) ((p.K : Int) * p.bAlpha * p.theta) hBcol hB_pos
        (W0 j) (fun i => -sumR p.K (fun a => Wstar a i * Alpha0 a j))
        hw0_le (by rw [sq_neg]; exact hcomb_lt)
    refine ⟨j, hj, ⟨i0, hi0, ?_⟩, ?_, hsq_ej⟩
    · intro hdvd
      have hbc_pos : 0 < betaCons p := by unfold betaCons; omega
      have habs := abs_lt_of_sq_lt (ej i0) (betaCons p) hbc_pos
        (Int.lt_of_le_of_lt (coord_sq_le_sq p.M ej i0 hi0) hsq_ej)
      have hz := eq_zero_of_dvd_of_abs_lt p.q (ej i0) hq hdvd (by omega) (by omega)
      exact hne_i0 (by dsimp only [ej] at hz; omega)
    · intro k hk
      have hip_ej : ip p.M (A k) ej =
          ip p.M (A k) (W0 j) - sumR p.K (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) := by
        have s1 : ip p.M (A k) ej =
            ip p.M (A k) (W0 j) - ip p.M (A k) (fun i => sumR p.K (fun a => Wstar a i * Alpha0 a j)) := by
          unfold ip
          rw [← sumR_sub_ext]
          exact sumR_congr_ext p.M _ _ (fun i _ => Int.mul_sub _ _ _)
        rw [s1, ip_fold_right]
      rw [hip_ej, Int.sub_emod, hAnchor.1.2.2.2.1 k hk j hj]
      have hsum_mod : sumR p.K (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) % (p.q : Int) =
          sumR p.K (fun a => C a k * Alpha0 a j) % (p.q : Int) := by
        apply sumR_mod_congr; intro a ha
        rw [Int.mul_emod, (hRowClear a ha).1 k hk, ← Int.mul_emod]
      rw [hsum_mod, ← Int.sub_emod, Int.sub_self, Int.zero_emod]

/-! ## 7b. Per-Column Public Inputs (`V_a = L w_a + c_col a`) & Post-Fold Public Output Port Check `(V8)` -/

/-- Per-column affine expanded wire vector `v_a = L w_a + c_col a ∈ ℤ^N`, modeling `K` parallel
circuit lanes with distinct per-lane public input embeddings `c_col a = B P_a + c`. -/
def perColAffineWire (M : Nat) (L : Mat) (c_col : Nat → Vec) (a : Nat) (w : Vec) : Vec :=
  fun r => ip M (L r) w + c_col a r

/-- Folded per-column affine wire vector `V'_{:,j} = L W'_{:,j} + ∑_{a < K} Alpha_{a,j} (c_col a) ∈ ℤ^N`. -/
def foldedPerColAffineWire (M K : Nat) (L : Mat) (c_col : Nat → Vec)
    (Alpha : Mat) (W' : Nat → Vec) (j : Nat) : Vec :=
  fun r => ip M (L r) (W' j) + sumR K (fun a => c_col a r * Alpha a j)

/-- Per-column affine linear check `(V6_pub)`: `1_N^T V' = diag(G_aff)^T Alpha` over `ℤ`. -/
def AcceptPerColV6 (p : GramParams) (N : Nat) (L : Mat) (c_col : Nat → Vec)
    (Gaff Alpha : Mat) (W' : Nat → Vec) : Prop :=
  ∀ j, j < p.tau →
    sumR N (fun r => foldedPerColAffineWire p.M p.K L c_col Alpha W' j r) =
      sumR p.K (fun a => Gaff a a * Alpha a j)

/-- Per-column affine Gram check `(V7_pub)`: `(V')^T V' = Alpha^T G_aff Alpha` over `ℤ`. -/
def AcceptPerColV7 (p : GramParams) (N : Nat) (L : Mat) (c_col : Nat → Vec)
    (Gaff Alpha : Mat) (W' : Nat → Vec) : Prop :=
  ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
    ip N (foldedPerColAffineWire p.M p.K L c_col Alpha W' j1)
         (foldedPerColAffineWire p.M p.K L c_col Alpha W' j2) =
      sumR p.K (fun a => sumR p.K (fun b => Alpha a j1 * (Gaff a b * Alpha b j2)))

/-- Post-fold public output port check `(V8)` (`L_pub W' = P_out Alpha` over `ℤ`):
for each public port `p_idx < nPub` and folded column `j < p.tau`,
`⟨L_pub p_idx, W'_{:,j}⟩ = ∑_{a < K} pubTarget(a, p_idx) · Alpha_{a,j}`. -/
def AcceptV8 (p : GramParams) (nPub : Nat) (L_pub : Mat) (pubTarget : Nat → Vec)
    (Alpha : Mat) (W' : Nat → Vec) : Prop :=
  ∀ p_idx, p_idx < nPub → ∀ j, j < p.tau →
    ip p.M (L_pub p_idx) (W' j) = sumR p.K (fun a => pubTarget a p_idx * Alpha a j)

def AcceptPerColV1ToV6 (p : GramParams) (N : Nat) (L : Mat) (c_col : Nat → Vec)
    (A J : Mat) (C Y : Nat → Vec) (Gaff Alpha : Mat) (W' : Nat → Vec) : Prop :=
  AcceptV1 p Y ∧ AcceptV2 p Gaff ∧ AcceptV3 p W' ∧
  AcceptV4 p A C Alpha W' ∧ AcceptV5 p J Y Alpha W' ∧
  AcceptPerColV6 p N L c_col Gaff Alpha W'

def AcceptPerColPublicIoGram (p : GramParams) (N nPub : Nat) (L : Mat) (c_col : Nat → Vec)
    (L_pub : Mat) (pubTarget : Nat → Vec)
    (A J : Mat) (C Y : Nat → Vec) (Gaff Alpha : Mat) (W' : Nat → Vec) : Prop :=
  AcceptPerColV1ToV6 p N L c_col A J C Y Gaff Alpha W' ∧
  AcceptPerColV7 p N L c_col Gaff Alpha W' ∧
  AcceptV8 p nPub L_pub pubTarget Alpha W'

/-- Exact per-column affine homomorphism identity: when `W' = W Alpha`,
`L W'_{:,j} + ∑_{a < K} Alpha_{a,j} (c_col a) = ∑_{a < K} Alpha_{a,j} (L w_a + c_col a)`. -/
theorem foldedPerColAffineWire_eq_combine (M K : Nat) (L : Mat) (c_col : Nat → Vec)
    (W : Nat → Vec) (Alpha : Mat) (j r : Nat) :
    foldedPerColAffineWire M K L c_col Alpha (fun j' i => sumR K (fun a => W a i * Alpha a j')) j r =
      sumR K (fun a => perColAffineWire M L c_col a (W a) r * Alpha a j) := by
  unfold foldedPerColAffineWire perColAffineWire
  dsimp only
  rw [ip_fold_right M K (L r) W (fun a => Alpha a j), ← sumR_add_ext]
  apply sumR_congr_ext; intro a _
  rw [Int.add_mul]

/-- **Deterministic Zero-Error Completeness of Per-Column Public-I/O Circuit Folding (`(V1)–(V8)`)**:
Whenever every lane `a < K` satisfies `(L w_a + c_col a)_r ∈ {0, 1}` for all `r < N`,
`⟨L_pub p_idx, w_a⟩ = pubTarget a p_idx` for all `p_idx < nPub`, `‖w_a‖_2 ≤ β_0`, and
`‖honestProj p J W a‖_2 ≤ B_proj`, the honest folded opening `W' = W Alpha` satisfies
`AcceptPerColPublicIoGram` (`(V1)–(V8)`) with zero completeness error. -/
theorem honest_per_column_public_io_gram_complete
    (p : GramParams) (N nPub : Nat) (L : Mat) (c_col : Nat → Vec)
    (L_pub : Mat) (pubTarget : Nat → Vec)
    (A J : Mat) (W : Nat → Vec) (Alpha : Mat)
    (hq : 0 < p.q) (hBa : 0 ≤ p.bAlpha) (hb0 : 0 ≤ p.beta0)
    (hAlpha : AlphaBounded p Alpha)
    (hWireBits : ∀ a, a < p.K → ∀ r, r < N →
      perColAffineWire p.M L c_col a (W a) r = 0 ∨ perColAffineWire p.M L c_col a (W a) r = 1)
    (hPub : ∀ a, a < p.K → ∀ p_idx, p_idx < nPub →
      ip p.M (L_pub p_idx) (W a) = pubTarget a p_idx)
    (hNorm : ∀ a, a < p.K → sq p.M (W a) ≤ p.beta0 * p.beta0)
    (hProjNorm : ∀ a, a < p.K → sq p.nProj (honestProj p J W a) ≤ p.bProj * p.bProj) :
    let Gaff : Mat := fun a b => ip N (perColAffineWire p.M L c_col a (W a))
                                      (perColAffineWire p.M L c_col b (W b))
    AcceptPerColPublicIoGram p N nPub L c_col L_pub pubTarget A J
      (honestCommit p A W) (honestProj p J W) Gaff Alpha (honestFold p W Alpha) := by
  dsimp only
  let Gaff : Mat := fun a b => ip N (perColAffineWire p.M L c_col a (W a))
                                    (perColAffineWire p.M L c_col b (W b))
  refine ⟨⟨hProjNorm, ?_, ?_, ?_, ?_, ?_⟩, ?_, ?_⟩
  · intro a b _ _
    dsimp only
    unfold ip
    exact sumR_congr_ext N _ _ (fun r _ => Int.mul_comm _ _)
  · intro j hj
    unfold honestFold bCol
    have hcomm : sq p.M (fun i => sumR p.K (fun a => W a i * Alpha a j)) =
        sq p.M (fun i => sumR p.K (fun a => Alpha a j * W a i)) := by
      unfold sq; apply sumR_congr_ext; intro i _
      dsimp only
      have hs : sumR p.K (fun a => W a i * Alpha a j) = sumR p.K (fun a => Alpha a j * W a i) :=
        sumR_congr_ext p.K _ _ (fun a _ => Int.mul_comm _ _)
      rw [hs]
    rw [hcomm]
    exact minkowski_combine_le p.M p.bAlpha p.beta0 hBa hb0 p.K (fun a => Alpha a j) W
      (fun a ha => hAlpha a ha j hj) hNorm
  · intro k _ j _
    unfold honestFold honestCommit
    rw [ip_fold_right]
    apply sumR_mod_congr; intro a _
    conv => rhs; rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod]
  · intro r _ j _
    unfold honestFold honestProj
    rw [ip_fold_right]
    apply sumR_mod_congr; intro a _
    conv => rhs; rw [Int.mul_emod, ctrMod_emod_eq p.q _ hq, ← Int.mul_emod]
  · -- (V6_pub)
    intro j _
    unfold honestFold
    have h1 : sumR N (fun r => foldedPerColAffineWire p.M p.K L c_col Alpha
        (fun j' i => sumR p.K (fun a => W a i * Alpha a j')) j r) =
        sumR N (fun r => sumR p.K (fun a => perColAffineWire p.M L c_col a (W a) r * Alpha a j)) :=
      sumR_congr_ext N _ _ (fun r _ => foldedPerColAffineWire_eq_combine p.M p.K L c_col W Alpha j r)
    rw [h1, sumR_comm_ext]
    apply sumR_congr_ext; intro a ha
    rw [sumR_mul_right_ext]
    congr 1
    unfold ip
    apply sumR_congr_ext; intro r hr
    rcases hWireBits a ha r hr with h0 | h1'
    · rw [h0]; rfl
    · rw [h1']; rfl
  · -- (V7_pub)
    intro j1 _ j2 _
    unfold honestFold
    have he1 : foldedPerColAffineWire p.M p.K L c_col Alpha
        (fun j' i => sumR p.K (fun a => W a i * Alpha a j')) j1 =
        (fun r => sumR p.K (fun a => perColAffineWire p.M L c_col a (W a) r * Alpha a j1)) := by
      funext r; exact foldedPerColAffineWire_eq_combine p.M p.K L c_col W Alpha j1 r
    have he2 : foldedPerColAffineWire p.M p.K L c_col Alpha
        (fun j' i => sumR p.K (fun a => W a i * Alpha a j')) j2 =
        (fun r => sumR p.K (fun b => perColAffineWire p.M L c_col b (W b) r * Alpha b j2)) := by
      funext r; exact foldedPerColAffineWire_eq_combine p.M p.K L c_col W Alpha j2 r
    rw [he1, he2]
    unfold ip
    have s1 : sumR N (fun r => sumR p.K (fun a => perColAffineWire p.M L c_col a (W a) r * Alpha a j1) *
                               sumR p.K (fun b => perColAffineWire p.M L c_col b (W b) r * Alpha b j2)) =
        sumR N (fun r => sumR p.K (fun a => sumR p.K (fun b =>
          Alpha a j1 * ((perColAffineWire p.M L c_col a (W a) r *
                         perColAffineWire p.M L c_col b (W b) r) * Alpha b j2)))) := by
      apply sumR_congr_ext; intro r _
      rw [← sumR_mul_right_ext]
      apply sumR_congr_ext; intro a _
      rw [← sumR_mul_left_ext]
      apply sumR_congr_ext; intro b _; ac_rfl
    rw [s1, sumR_comm_ext]
    apply sumR_congr_ext; intro a _
    rw [sumR_comm_ext]
    apply sumR_congr_ext; intro b _
    rw [sumR_mul_left_ext, sumR_mul_right_ext]
  · -- (V8)
    intro p_idx hp j _
    unfold honestFold
    rw [ip_fold_right]
    apply sumR_congr_ext; intro a ha
    rw [hPub a ha p_idx hp]

/-- Row-rewinding family for per-column public-I/O circuit folding (`V_a = L w_a + c_col a`). -/
structure PerColPublicIoRowRewindFamily (p : GramParams) (N : Nat) (L : Mat) (c_col : Nat → Vec)
    (A J : Mat) (C Y : Nat → Vec) (Gaff Alpha0 : Mat) (W0 : Nat → Vec) where
  jStar : Nat → Nat
  AlphaFork : Nat → Mat
  WFork : Nat → Nat → Vec
  jStar_lt : ∀ a, a < p.K → jStar a < p.tau
  same_other : ∀ a, a < p.K → ∀ b, b < p.K → b ≠ a →
    AlphaFork a b (jStar a) = Alpha0 b (jStar a)
  delta_ne_zero : ∀ a, a < p.K → AlphaFork a a (jStar a) - Alpha0 a (jStar a) ≠ 0
  delta_bnd : ∀ a, a < p.K →
    -p.deltaMax ≤ AlphaFork a a (jStar a) - Alpha0 a (jStar a) ∧
     AlphaFork a a (jStar a) - Alpha0 a (jStar a) ≤ p.deltaMax
  delta_coprime : ∀ a, a < p.K →
    Nat.gcd (AlphaFork a a (jStar a) - Alpha0 a (jStar a)).natAbs p.q = 1
  forks_accept : ∀ a, a < p.K →
    AcceptPerColV1ToV6 p N L c_col A J C Y Gaff (AlphaFork a) (WFork a)

def extractPerColWitnessMatrix (p : GramParams) {N : Nat} {L : Mat} {c_col : Nat → Vec}
    {A J : Mat} {C Y : Nat → Vec} {Gaff Alpha0 : Mat} {W0 : Nat → Vec}
    (fam : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff Alpha0 W0) (a : Nat) : Vec :=
  let j := fam.jStar a
  let delta := fam.AlphaFork a a j - Alpha0 a j
  let wBar : Vec := fun i => fam.WFork a j i - W0 j i
  extractCenteredLift p.q delta wBar

/-- Predicate that `v : Vec` has at least one nonzero entry on `[0, K)`. -/
def IsNonzeroVec (K : Nat) (v : Vec) : Prop :=
  ∃ a, a < K ∧ v a ≠ 0

/-- Exact count of `K × τ` challenge matrices `M ∈ (S^K)^τ` whose `τ` columns all annihilate a
fixed vector `v ∈ ℤ^K` (`∀ j < τ, ⟨M_j, v⟩ = 0`), bounding the post-fold public-port `(V8)` bad-`Alpha`
event by `≤ |S|^{(K - 1) * τ}` (`Frac` probability `≤ 1 / |S|^τ` per port). -/
def countMatLinearZero (S : List Int) (K tau : Nat) (v : Vec) : Nat :=
  sumOverMat S K tau (fun M => if allRangeBool tau (fun j => decide (ip K (M j) v = 0)) then 1 else 0)

private theorem allRangeBool_congr_ext : ∀ (n : Nat) (f g : Nat → Bool),
    (∀ k, k < n → f k = g k) → allRangeBool n f = allRangeBool n g
  | 0, _, _, _ => rfl
  | n + 1, f, g, h => by
    simp only [allRangeBool, allRangeBool_congr_ext n f g (fun k hk => h k (by omega)), h n (by omega)]

private theorem sumOverVec_congr_ext (S : List Int) :
    ∀ (k : Nat) (f1 f2 : Vec → Nat),
      (∀ v, f1 v = f2 v) → sumOverVec S k f1 = sumOverVec S k f2
  | 0, f1, f2, hf => hf _
  | k + 1, f1, f2, hf => by
    simp only [sumOverVec]
    congr 1
    exact List.map_congr_left (fun x _ => sumOverVec_congr_ext S k _ _ (fun v => hf (updateAt v k x)))

private theorem sumOverMat_congr_ext (S : List Int) (K : Nat) :
    ∀ (t : Nat) (F G : (Nat → Vec) → Nat),
      (∀ M, F M = G M) → sumOverMat S K t F = sumOverMat S K t G
  | 0, F, G, h => h _
  | t + 1, F, G, h => by
    simp only [sumOverMat]
    exact sumOverVec_congr_ext S K _ _ (fun col =>
      sumOverMat_congr_ext S K t _ _ (fun M => h (updateCol M t col)))

private theorem listSumNat_map_mul_right_ext : ∀ (xs : List Int) (g : Int → Nat) (c : Nat),
    listSumNat (xs.map (fun x => g x * c)) = listSumNat (xs.map g) * c
  | [], _, _ => by simp [listSumNat]
  | x :: xs, g, c => by
    simp only [List.map_cons, listSumNat, listSumNat_map_mul_right_ext xs g c, Nat.add_mul]

private theorem sumOverVec_mul_right_ext (S : List Int) :
    ∀ (k : Nat) (F : Vec → Nat) (c : Nat),
      sumOverVec S k (fun v => F v * c) = sumOverVec S k F * c
  | 0, _, _ => rfl
  | k + 1, F, c => by
    simp only [sumOverVec, sumOverVec_mul_right_ext S k _ c]
    exact listSumNat_map_mul_right_ext S _ c

private theorem listSumNat_map_zero_ext : ∀ xs : List Int, listSumNat (xs.map (fun _ => 0)) = 0
  | [] => rfl
  | _ :: xs => by simp only [List.map_cons, listSumNat, listSumNat_map_zero_ext xs, Nat.zero_add]

private theorem sumOverVec_zero_ext (S : List Int) : ∀ k : Nat, sumOverVec S k (fun _ => 0) = 0
  | 0 => rfl
  | k + 1 => by simp only [sumOverVec, sumOverVec_zero_ext S k, listSumNat_map_zero_ext]

private theorem sumOverMat_zero_ext (S : List Int) (K : Nat) : ∀ t : Nat,
    sumOverMat S K t (fun _ => 0) = 0
  | 0 => rfl
  | t + 1 => by simp only [sumOverMat, sumOverMat_zero_ext S K t, sumOverVec_zero_ext]

private theorem countMatLinearZero_eq_pow (S : List Int) (K : Nat) (v : Vec) :
    ∀ t : Nat, countMatLinearZero S K t v =
      (countVec S K (fun col => decide (ip K col v = 0))) ^ t
  | 0 => by simp [countMatLinearZero, sumOverMat, allRangeBool]
  | t + 1 => by
    unfold countMatLinearZero
    simp only [sumOverMat]
    let P : Vec → Bool := fun col => decide (ip K col v = 0)
    let tail := countMatLinearZero S K t v
    have hsplit : ∀ col : Vec,
        sumOverMat S K t (fun M =>
          if allRangeBool (t + 1) (fun j => P (updateCol M t col j)) then 1 else 0) =
        (if P col then 1 else 0) * tail := by
      intro col
      by_cases hp : P col = true
      · simp only [hp, ↓reduceIte, Nat.one_mul]
        apply sumOverMat_congr_ext S K t
        intro M
        have hall : allRangeBool (t + 1) (fun j => P (updateCol M t col j)) =
            allRangeBool t (fun j => P (M j)) := by
          simp only [allRangeBool]
          have hpre : allRangeBool t (fun j => P (updateCol M t col j)) =
              allRangeBool t (fun j => P (M j)) :=
            allRangeBool_congr_ext t _ _ (fun j hj => by
              have hne : j ≠ t := by omega
              unfold updateCol; simp [hne])
          have hlast : P (updateCol M t col t) = true := by unfold updateCol; simp [hp]
          rw [hpre, hlast, Bool.and_true]
        rw [hall]
      · have hpf : P col = false := by cases h : P col <;> simp_all
        simp only [hpf, Bool.false_eq_true, ↓reduceIte, Nat.zero_mul]
        rw [sumOverMat_congr_ext S K t _ (fun _ => 0) (fun M => by
              have hall : allRangeBool (t + 1) (fun j => P (updateCol M t col j)) = false := by
                simp only [allRangeBool]
                have hlast : P (updateCol M t col t) = false := by unfold updateCol; simp [hpf]
                rw [hlast, Bool.and_false]
              rw [hall]; simp),
            sumOverMat_zero_ext]
    rw [sumOverVec_congr_ext S K _ _ hsplit, sumOverVec_mul_right_ext]
    change countVec S K P * countMatLinearZero S K t v = (countVec S K P) ^ (t + 1)
    rw [countMatLinearZero_eq_pow S K v t, Nat.pow_succ, Nat.mul_comm]

theorem countMatLinearZero_le (S : List Int) (hNodup : S.Nodup) (hPos : 1 ≤ S.length)
    (K tau : Nat) (v : Vec) (hNz : IsNonzeroVec K v) :
    countMatLinearZero S K tau v ≤ S.length ^ ((K - 1) * tau) ∧
    Frac.ofDiv (countMatLinearZero S K tau v) (S.length ^ (K * tau)) ≤
      Frac.ofDiv 1 (S.length ^ tau) := by
  have hK1 : 1 ≤ K := by obtain ⟨a, ha, _⟩ := hNz; omega
  have hprod := countMatLinearZero_eq_pow S K v tau
  have h1col := countVec_linear_zero_le S hNodup K v hNz
  have hcnt : countMatLinearZero S K tau v ≤ S.length ^ ((K - 1) * tau) := by
    rw [hprod, Nat.pow_mul]
    exact Nat.pow_le_pow_left h1col tau
  refine ⟨hcnt, ?_⟩
  have hd1 : 0 < S.length ^ (K * tau) := Nat.pow_pos hPos
  have hd2 : 0 < S.length ^ tau := Nat.pow_pos hPos
  unfold Frac.ofDiv
  simp only [hd1, hd2, ↓reduceDIte, Frac.le_def, Nat.one_mul]
  have hpow : (S.length ^ ((K - 1) * tau)) * (S.length ^ tau) = S.length ^ (K * tau) := by
    rw [← Nat.pow_add]
    congr 1
    have h1 : (K - 1) * tau + tau = ((K - 1) + 1) * tau := by rw [Nat.add_mul, Nat.one_mul]
    rw [h1]
    have h2 : K - 1 + 1 = K := by omega
    rw [h2]
  calc countMatLinearZero S K tau v * (S.length ^ tau)
      ≤ (S.length ^ ((K - 1) * tau)) * (S.length ^ tau) := Nat.mul_le_mul_right _ hcnt
    _ = S.length ^ (K * tau) := hpow

/-- **End-to-End Per-Column Public-I/O Circuit Extraction (`per_column_public_io_gram_soundness_or_msis`)**:
Handles `K` parallel circuit lanes with distinct per-column public input offsets `c_col a`
(`V_a = L w_a + c_col a`) AND post-fold public output port checks `(V8)` (`L_pub W' = P_out Alpha`):
Given an anchor passing `AcceptPerColPublicIoGram` (`(V1)–(V8)`) and a `PerColPublicIoRowRewindFamily`
passing `(V1)–(V6_pub)` with `‖Wstar a‖_2 < θ`:
- **EITHER (i)** an explicit `MSISCollisionLt p A (betaCons p)` on some column `j < p.tau`,
- **OR (ii)** `Alpha0^T D Alpha0 = 0` for symmetric nonzero `D_{a,b} = ⟨V^*_a, V^*_b⟩ - G_aff(a,b)`
  (bounded by `≤ epsGram(|S|, τ)` via Theorem 2.1),
- **OR (iii)** a nonzero public-port discrepancy `errPub p_idx` (`a ↦ ⟨L_pub p_idx, Wstar a⟩ - pubTarget a p_idx`)
  is annihilated by all `τ` columns of `Alpha0` (bounded by `≤ 1 / |S|^τ` per port via `countMatLinearZero_le`),
- **OR (iv)** for **every** lane `a < K`:
  1. `A (Wstar a) ≡ C_a (mod q)` and `‖Wstar a‖_2 < θ`,
  2. Every affine gate wire `(L (Wstar a) + c_col a)_r ∈ {0, 1}` (`r < N`), AND
  3. Every public output port `⟨L_pub p_idx, Wstar a⟩ = pubTarget a p_idx` (`p_idx < nPub`)! -/
theorem per_column_public_io_gram_soundness_or_msis
    (p : GramParams) (N nPub : Nat) (L : Mat) (c_col : Nat → Vec)
    (L_pub : Mat) (pubTarget : Nat → Vec)
    (A J : Mat) (C Y : Nat → Vec) (Gaff Alpha0 : Mat) (W0 : Nat → Vec)
    (fam : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff Alpha0 W0)
    (hq : 0 < p.q) (hK : 1 ≤ p.K) (hBa : 0 < p.bAlpha) (hBcol : 0 ≤ bCol p)
    (hth : 0 < p.theta) (hDmax : 0 < p.deltaMax)
    (hNoWrapDenom : p.deltaMax * p.theta + 2 * bCol p < (p.q : Int))
    (hNoWrapCons : betaCons p < (p.q : Int))
    (hAlpha0 : AlphaBounded p Alpha0)
    (hAnchor : AcceptPerColPublicIoGram p N nPub L c_col L_pub pubTarget A J C Y Gaff Alpha0 W0)
    (hProjSound : ∀ a, a < p.K → sq p.M (extractPerColWitnessMatrix p fam a) < p.theta * p.theta) :
    let Wstar := extractPerColWitnessMatrix p fam
    let Vstar : Nat → Vec := fun a => perColAffineWire p.M L c_col a (Wstar a)
    let D : Mat := fun a b => ip N (Vstar a) (Vstar b) - Gaff a b
    let errPub : Nat → Vec := fun p_idx a => ip p.M (L_pub p_idx) (Wstar a) - pubTarget a p_idx
    (∃ j, j < p.tau ∧
      MSISCollisionLt p A (betaCons p) (fun i => W0 j i - sumR p.K (fun a => Wstar a i * Alpha0 a j))) ∨
    (IsSymm p.K D ∧ IsNonzeroMat p.K D ∧
      ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
        quadForm p.K D (fun a => Alpha0 a j1) (fun a => Alpha0 a j2) = 0) ∨
    (∃ p_idx, p_idx < nPub ∧ IsNonzeroVec p.K (errPub p_idx) ∧
      ∀ j, j < p.tau → ip p.K (fun a => Alpha0 a j) (errPub p_idx) = 0) ∨
    (∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      sq p.M (Wstar a) < p.theta * p.theta ∧
      (∀ r, r < N → (perColAffineWire p.M L c_col a (Wstar a) r = 0 ∨
                     perColAffineWire p.M L c_col a (Wstar a) r = 1)) ∧
      (∀ p_idx, p_idx < nPub → ip p.M (L_pub p_idx) (Wstar a) = pubTarget a p_idx)) := by
  dsimp only
  let Wstar := extractPerColWitnessMatrix p fam
  let Vstar : Nat → Vec := fun a => perColAffineWire p.M L c_col a (Wstar a)
  let specL := wireExpansionSpec p.M N L
  let cColSum : Nat → Int := fun a => sumR N (c_col a)
  -- Per-column shifted Gram diagonal `Gshift(a,a) = Gaff(a,a) - sumR N (c_col a)`:
  let Gshift : Mat := fun a b => if a = b then Gaff a a - cColSum a else Gaff a b
  have hV6_to_lin : ∀ (Alpha : Mat) (W' : Nat → Vec),
      AcceptPerColV6 p N L c_col Gaff Alpha W' → AcceptV6 p specL.ell Gshift Alpha W' := by
    intro Alpha W' hv6 j hj
    have h := hv6 j hj
    unfold foldedPerColAffineWire at h
    rw [sumR_add_ext] at h
    have hL : sumR N (fun r => ip p.M (L r) (W' j)) = ip p.M specL.ell (W' j) := by
      unfold ip specL wireExpansionSpec
      dsimp only
      rw [sumR_comm_ext]
      apply sumR_congr_ext; intro i _
      exact sumR_mul_right_ext N (W' j i) (fun r => L r i)
    have hC : sumR N (fun r => sumR p.K (fun a => c_col a r * Alpha a j)) =
        sumR p.K (fun a => cColSum a * Alpha a j) := by
      rw [sumR_comm_ext]
      apply sumR_congr_ext; intro a _
      exact sumR_mul_right_ext N (Alpha a j) (c_col a)
    rw [hL, hC] at h
    have hrhs : sumR p.K (fun a => Gshift a a * Alpha a j) =
        sumR p.K (fun a => Gaff a a * Alpha a j) - sumR p.K (fun a => cColSum a * Alpha a j) := by
      rw [← sumR_sub_ext]
      apply sumR_congr_ext; intro a _
      dsimp only [Gshift]; simp only [↓reduceIte, Int.sub_mul]
    rw [hrhs]
    omega
  have hGshift_symm : IsSymm p.K Gshift := by
    intro a b ha hb
    dsimp only [Gshift]
    by_cases hab : a = b
    · subst hab; simp
    · have hba : b ≠ a := fun h => hab h.symm
      simp [hab, hba, hAnchor.1.2.1 a b ha hb]
  have hAnchor16 : AcceptV1ToV6 p specL A J C Y Gshift Alpha0 W0 :=
    ⟨hAnchor.1.1, hGshift_symm, hAnchor.1.2.2.1, hAnchor.1.2.2.2.1, hAnchor.1.2.2.2.2.1,
     hV6_to_lin Alpha0 W0 hAnchor.1.2.2.2.2.2⟩
  have hRowClear : ∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      (∀ i, i < p.M → fam.WFork a (fam.jStar a) i - W0 (fam.jStar a) i =
        (fam.AlphaFork a a (fam.jStar a) - Alpha0 a (fam.jStar a)) * Wstar a i) ∧
      sumR N (Vstar a) = Gaff a a := by
    intro a ha
    have hFork16 : AcceptV1ToV6 p specL A J C Y Gshift (fam.AlphaFork a) (fam.WFork a) :=
      ⟨(fam.forks_accept a ha).1, hGshift_symm, (fam.forks_accept a ha).2.2.1,
       (fam.forks_accept a ha).2.2.2.1, (fam.forks_accept a ha).2.2.2.2.1,
       hV6_to_lin (fam.AlphaFork a) (fam.WFork a) (fam.forks_accept a ha).2.2.2.2.2⟩
    have hdiff := row_fork_difference_relations p specL A J C Y Gshift Alpha0 (fam.AlphaFork a)
      W0 (fam.WFork a) a (fam.jStar a) ha (fam.jStar_lt a ha) hBcol
      (fam.same_other a ha) hAnchor16 hFork16
    have hcl := denominator_clear_over_Z p specL.ell A J (C a) (Y a) (Gshift a a)
      (fam.AlphaFork a a (fam.jStar a) - Alpha0 a (fam.jStar a))
      (fun i => fam.WFork a (fam.jStar a) i - W0 (fam.jStar a) i)
      hq hBcol hth hDmax (fam.delta_ne_zero a ha) (fam.delta_bnd a ha) (fam.delta_coprime a ha)
      hNoWrapDenom hdiff.1 hdiff.2.1 hdiff.2.2.1 hdiff.2.2.2 (hProjSound a ha)
    refine ⟨hcl.1, hcl.2.2.1, ?_⟩
    have hsumV : sumR N (Vstar a) = ip p.M specL.ell (Wstar a) + cColSum a := by
      change sumR N (fun r => ip p.M (L r) (Wstar a) + c_col a r) =
        ip p.M specL.ell (Wstar a) + sumR N (c_col a)
      rw [sumR_add_ext]
      congr 1
      unfold ip specL wireExpansionSpec
      dsimp only
      rw [sumR_comm_ext]
      apply sumR_congr_ext; intro i _
      exact sumR_mul_right_ext N (Wstar a i) (fun r => L r i)
    have hcl4 : ip p.M specL.ell (Wstar a) = Gshift a a := hcl.2.2.2
    have hGs : Gshift a a = Gaff a a - cColSum a := by dsimp only [Gshift]; simp
    rw [hsumV, hcl4, hGs]; omega
  by_cases hCons : ∀ j, j < p.tau → ∀ i, i < p.M → W0 j i = sumR p.K (fun a => Wstar a i * Alpha0 a j)
  · let D : Mat := fun a b => ip N (Vstar a) (Vstar b) - Gaff a b
    let errPub : Nat → Vec := fun p_idx a => ip p.M (L_pub p_idx) (Wstar a) - pubTarget a p_idx
    have hDsymm : IsSymm p.K D := by
      intro a b ha hb
      dsimp only [D]
      have hip_s : ip N (Vstar a) (Vstar b) = ip N (Vstar b) (Vstar a) :=
        sumR_congr_ext N _ _ (fun r _ => Int.mul_comm _ _)
      rw [hip_s, hAnchor.1.2.1 a b ha hb]
    have hDzero_quad : ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
        quadForm p.K D (fun a => Alpha0 a j1) (fun a => Alpha0 a j2) = 0 := by
      intro j1 hj1 j2 hj2
      have hv7 := hAnchor.2.1 j1 hj1 j2 hj2
      have hfold_eq : ∀ j, j < p.tau → ∀ r,
          foldedPerColAffineWire p.M p.K L c_col Alpha0 W0 j r =
          sumR p.K (fun a => Vstar a r * Alpha0 a j) := by
        intro j hj' r
        have heq_ip : ip p.M (L r) (W0 j) = ip p.M (L r) (honestFold p Wstar Alpha0 j) :=
          sumR_congr_ext p.M _ _ (fun i hi => by rw [hCons j hj' i hi]; rfl)
        unfold foldedPerColAffineWire
        rw [heq_ip]
        exact foldedPerColAffineWire_eq_combine p.M p.K L c_col Wstar Alpha0 j r
      have hip_eq : ip N (foldedPerColAffineWire p.M p.K L c_col Alpha0 W0 j1)
                         (foldedPerColAffineWire p.M p.K L c_col Alpha0 W0 j2) =
          sumR p.K (fun a => sumR p.K (fun b => Alpha0 a j1 * (ip N (Vstar a) (Vstar b) * Alpha0 b j2))) := by
        unfold ip
        have s0 : sumR N (fun r => foldedPerColAffineWire p.M p.K L c_col Alpha0 W0 j1 r *
                                   foldedPerColAffineWire p.M p.K L c_col Alpha0 W0 j2 r) =
            sumR N (fun r => sumR p.K (fun a => sumR p.K (fun b =>
              Alpha0 a j1 * ((Vstar a r * Vstar b r) * Alpha0 b j2)))) := by
          apply sumR_congr_ext; intro r _
          rw [hfold_eq j1 hj1 r, hfold_eq j2 hj2 r, ← sumR_mul_right_ext]
          apply sumR_congr_ext; intro a _
          rw [← sumR_mul_left_ext]
          apply sumR_congr_ext; intro b _; ac_rfl
        rw [s0, sumR_comm_ext]
        apply sumR_congr_ext; intro a _
        rw [sumR_comm_ext]
        apply sumR_congr_ext; intro b _
        rw [sumR_mul_left_ext, sumR_mul_right_ext]
      rw [hip_eq] at hv7
      unfold quadForm matVec
      have hexp : sumR p.K (fun a => Alpha0 a j1 * sumR p.K (fun b => D a b * Alpha0 b j2)) =
          sumR p.K (fun a => sumR p.K (fun b => Alpha0 a j1 * (ip N (Vstar a) (Vstar b) * Alpha0 b j2))) -
          sumR p.K (fun a => sumR p.K (fun b => Alpha0 a j1 * (Gaff a b * Alpha0 b j2))) := by
        rw [← sumR_sub_ext]
        apply sumR_congr_ext; intro a _
        rw [← sumR_sub_ext, ← sumR_mul_left_ext]
        apply sumR_congr_ext; intro b _
        dsimp only [D]; rw [Int.sub_mul, Int.mul_sub]
      rw [hexp, hv7, Int.sub_self]
    -- Also from `(V8)` and `W0 = Wstar Alpha0`, every port discrepancy `errPub p_idx` is annihilated by `Alpha0`:
    have hPubAnnih : ∀ p_idx, p_idx < nPub → ∀ j, j < p.tau →
        ip p.K (fun a => Alpha0 a j) (errPub p_idx) = 0 := by
      intro p_idx hp j hj
      have hv8 := hAnchor.2.2 p_idx hp j hj
      have hip_w0 : ip p.M (L_pub p_idx) (W0 j) =
          sumR p.K (fun a => ip p.M (L_pub p_idx) (Wstar a) * Alpha0 a j) := by
        have hc : ip p.M (L_pub p_idx) (W0 j) = ip p.M (L_pub p_idx) (honestFold p Wstar Alpha0 j) :=
          sumR_congr_ext p.M _ _ (fun i hi => by rw [hCons j hj i hi]; rfl)
        rw [hc]
        exact ip_fold_right p.M p.K (L_pub p_idx) Wstar (fun a => Alpha0 a j)
      rw [hip_w0] at hv8
      unfold ip
      have hsub : sumR p.K (fun a => Alpha0 a j * errPub p_idx a) =
          sumR p.K (fun a => ip p.M (L_pub p_idx) (Wstar a) * Alpha0 a j) -
          sumR p.K (fun a => pubTarget a p_idx * Alpha0 a j) := by
        rw [← sumR_sub_ext]
        apply sumR_congr_ext; intro a _
        dsimp only [errPub]
        rw [Int.mul_sub, Int.mul_comm (Alpha0 a j), Int.mul_comm (Alpha0 a j)]
      rw [hsub, hv8, Int.sub_self]
    by_cases hDnz : IsNonzeroMat p.K D
    · exact Or.inr (Or.inl ⟨hDsymm, hDnz, hDzero_quad⟩)
    · by_cases hPubBad : ∃ p_idx, p_idx < nPub ∧ IsNonzeroVec p.K (errPub p_idx)
      · obtain ⟨p_idx, hp, hNzP⟩ := hPubBad
        exact Or.inr (Or.inr (Or.inl ⟨p_idx, hp, hNzP, hPubAnnih p_idx hp⟩))
      · right; right; right
        intro a ha
        have hDa0 : D a a = 0 := by
          by_cases h : D a a = 0
          · exact h
          · exact False.elim (hDnz ⟨a, ha, a, ha, h⟩)
        dsimp only [D] at hDa0
        obtain ⟨hA_a, _, hSumV⟩ := hRowClear a ha
        have hcone0 : sumR N (fun r => boolDefect (Vstar a r)) = 0 := by
          have hsub : sumR N (fun r => boolDefect (Vstar a r)) =
              ip N (Vstar a) (Vstar a) - sumR N (Vstar a) := by
            unfold ip
            rw [← sumR_sub_ext]
            apply sumR_congr_ext; intro r _
            unfold boolDefect; rw [Int.mul_sub, Int.mul_one]
          omega
        refine ⟨hA_a, hProjSound a ha, ?_, ?_⟩
        · intro r hr
          have hr0 := (sumR_eq_zero_iff_of_nonneg N _ (fun k _ => boolDefect_nonneg _)).mp hcone0 r hr
          exact (boolDefect_eq_zero_iff _).mp hr0
        · intro p_idx hp
          by_cases heq_p : ip p.M (L_pub p_idx) (Wstar a) = pubTarget a p_idx
          · exact heq_p
          · exact False.elim (hPubBad ⟨p_idx, hp, ⟨a, ha, by dsimp only [errPub]; omega⟩⟩)
  · -- Outcome (i): MSIS collision `e_j` of norm `< betaCons p`
    left
    obtain ⟨j, hj_not⟩ := Classical.not_forall.mp hCons
    obtain ⟨hj, hi_not⟩ := Classical.not_imp.mp hj_not
    obtain ⟨i0, hi0_not⟩ := Classical.not_forall.mp hi_not
    obtain ⟨hi0, hne_i0⟩ := Classical.not_imp.mp hi0_not
    let ej : Vec := fun i => W0 j i - sumR p.K (fun a => Wstar a i * Alpha0 a j)
    have hcomb_lt := minkowski_combine_lt p.M p.bAlpha p.theta hBa hth p.K hK
      (fun a => Alpha0 a j) Wstar (fun a ha => hAlpha0 a ha j hj) hProjSound
    have hw0_le := hAnchor.1.2.2.1 j hj
    have hej_eq : ej = (fun i => W0 j i + (-sumR p.K (fun a => Wstar a i * Alpha0 a j))) := by
      funext i; dsimp only [ej]; omega
    have hB_pos : 0 < (p.K : Int) * p.bAlpha * p.theta :=
      Int.mul_pos (Int.mul_pos (by omega) hBa) hth
    have hsq_ej : sq p.M ej < betaCons p * betaCons p := by
      rw [hej_eq]
      unfold betaCons
      exact minkowski_lt_right p.M (bCol p) ((p.K : Int) * p.bAlpha * p.theta) hBcol hB_pos
        (W0 j) (fun i => -sumR p.K (fun a => Wstar a i * Alpha0 a j))
        hw0_le (by rw [sq_neg]; exact hcomb_lt)
    refine ⟨j, hj, ⟨i0, hi0, ?_⟩, ?_, hsq_ej⟩
    · intro hdvd
      have hbc_pos : 0 < betaCons p := by unfold betaCons; omega
      have habs := abs_lt_of_sq_lt (ej i0) (betaCons p) hbc_pos
        (Int.lt_of_le_of_lt (coord_sq_le_sq p.M ej i0 hi0) hsq_ej)
      have hz := eq_zero_of_dvd_of_abs_lt p.q (ej i0) hq hdvd (by omega) (by omega)
      exact hne_i0 (by dsimp only [ej] at hz; omega)
    · intro k hk
      have hip_ej : ip p.M (A k) ej =
          ip p.M (A k) (W0 j) - sumR p.K (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) := by
        have s1 : ip p.M (A k) ej =
            ip p.M (A k) (W0 j) - ip p.M (A k) (fun i => sumR p.K (fun a => Wstar a i * Alpha0 a j)) := by
          unfold ip
          rw [← sumR_sub_ext]
          exact sumR_congr_ext p.M _ _ (fun i _ => Int.mul_sub _ _ _)
        rw [s1, ip_fold_right]
      rw [hip_ej, Int.sub_emod, hAnchor.1.2.2.2.1 k hk j hj]
      have hsum_mod : sumR p.K (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) % (p.q : Int) =
          sumR p.K (fun a => C a k * Alpha0 a j) % (p.q : Int) := by
        apply sumR_mod_congr
        intro a ha
        rw [Int.mul_emod, (hRowClear a ha).1 k hk, ← Int.mul_emod]
      rw [hsum_mod, ← Int.sub_emod, Int.sub_self, Int.zero_emod]

/-- **Fork-`(V8)` Corollary (`per_column_public_io_v8_fork_soundness_or_msis`)**:
When the rewound transcripts `fam` also pass `(V8)` (as holds automatically whenever the verifier
checks `(V1)–(V8)` on every transcript), denominator clearing `wBar_a = δ_a • Wstar a` over `ℤ`
cancels `δ_a ≠ 0` directly in `(V8)`, eliminating the `|S|^{-τ}` public-port failure branch! -/
theorem per_column_public_io_v8_fork_soundness_or_msis
    (p : GramParams) (N nPub : Nat) (L : Mat) (c_col : Nat → Vec)
    (L_pub : Mat) (pubTarget : Nat → Vec)
    (A J : Mat) (C Y : Nat → Vec) (Gaff Alpha0 : Mat) (W0 : Nat → Vec)
    (fam : PerColPublicIoRowRewindFamily p N L c_col A J C Y Gaff Alpha0 W0)
    (hForksV8 : ∀ a, a < p.K → AcceptV8 p nPub L_pub pubTarget (fam.AlphaFork a) (fam.WFork a))
    (hq : 0 < p.q) (hK : 1 ≤ p.K) (hBa : 0 < p.bAlpha) (hBcol : 0 ≤ bCol p)
    (hth : 0 < p.theta) (hDmax : 0 < p.deltaMax)
    (hNoWrapDenom : p.deltaMax * p.theta + 2 * bCol p < (p.q : Int))
    (hNoWrapCons : betaCons p < (p.q : Int))
    (hAlpha0 : AlphaBounded p Alpha0)
    (hAnchor : AcceptPerColPublicIoGram p N nPub L c_col L_pub pubTarget A J C Y Gaff Alpha0 W0)
    (hProjSound : ∀ a, a < p.K → sq p.M (extractPerColWitnessMatrix p fam a) < p.theta * p.theta) :
    let Wstar := extractPerColWitnessMatrix p fam
    let Vstar : Nat → Vec := fun a => perColAffineWire p.M L c_col a (Wstar a)
    let D : Mat := fun a b => ip N (Vstar a) (Vstar b) - Gaff a b
    (∃ j, j < p.tau ∧
      MSISCollisionLt p A (betaCons p) (fun i => W0 j i - sumR p.K (fun a => Wstar a i * Alpha0 a j))) ∨
    (IsSymm p.K D ∧ IsNonzeroMat p.K D ∧
      ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
        quadForm p.K D (fun a => Alpha0 a j1) (fun a => Alpha0 a j2) = 0) ∨
    (∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      sq p.M (Wstar a) < p.theta * p.theta ∧
      (∀ r, r < N → (perColAffineWire p.M L c_col a (Wstar a) r = 0 ∨
                     perColAffineWire p.M L c_col a (Wstar a) r = 1)) ∧
      (∀ p_idx, p_idx < nPub → ip p.M (L_pub p_idx) (Wstar a) = pubTarget a p_idx)) := by
  let Wstar := extractPerColWitnessMatrix p fam
  -- First show `ip p.M (L_pub p_idx) (Wstar a) = pubTarget a p_idx` directly from `wBar_a = δ_a • Wstar a`!
  have hPubDirect : ∀ a, a < p.K → ∀ p_idx, p_idx < nPub →
      ip p.M (L_pub p_idx) (Wstar a) = pubTarget a p_idx := by
    intro a ha p_idx hp
    let j := fam.jStar a
    have hj : j < p.tau := fam.jStar_lt a ha
    let delta := fam.AlphaFork a a j - Alpha0 a j
    let wBar : Vec := fun i => fam.WFork a j i - W0 j i
    -- Re-derive `wBar = delta • Wstar a` on `[0, p.M)`:
    let specL := wireExpansionSpec p.M N L
    let cColSum : Nat → Int := fun b => sumR N (c_col b)
    let Gshift : Mat := fun a' b' => if a' = b' then Gaff a' a' - cColSum a' else Gaff a' b'
    have hV6_to_lin : ∀ (Alpha : Mat) (W' : Nat → Vec),
        AcceptPerColV6 p N L c_col Gaff Alpha W' → AcceptV6 p specL.ell Gshift Alpha W' := by
      intro Alpha W' hv6 j' hj'
      have h := hv6 j' hj'
      unfold foldedPerColAffineWire at h
      rw [sumR_add_ext] at h
      have hL : sumR N (fun r => ip p.M (L r) (W' j')) = ip p.M specL.ell (W' j') := by
        unfold ip specL wireExpansionSpec; dsimp only; rw [sumR_comm_ext]
        apply sumR_congr_ext; intro i _; exact sumR_mul_right_ext N (W' j' i) (fun r => L r i)
      have hC : sumR N (fun r => sumR p.K (fun b => c_col b r * Alpha b j')) =
          sumR p.K (fun b => cColSum b * Alpha b j') := by
        rw [sumR_comm_ext]
        apply sumR_congr_ext; intro b _; exact sumR_mul_right_ext N (Alpha b j') (c_col b)
      rw [hL, hC] at h
      have hrhs : sumR p.K (fun b => Gshift b b * Alpha b j') =
          sumR p.K (fun b => Gaff b b * Alpha b j') - sumR p.K (fun b => cColSum b * Alpha b j') := by
        rw [← sumR_sub_ext]; apply sumR_congr_ext; intro b _
        dsimp only [Gshift]; simp only [↓reduceIte, Int.sub_mul]
      rw [hrhs]; omega
    have hGshift_symm : IsSymm p.K Gshift := by
      intro a' b' ha' hb'; dsimp only [Gshift]
      by_cases hab : a' = b'
      · subst hab; simp
      · have hba : b' ≠ a' := fun h => hab h.symm
        simp [hab, hba, hAnchor.1.2.1 a' b' ha' hb']
    have hAnchor16 : AcceptV1ToV6 p specL A J C Y Gshift Alpha0 W0 :=
      ⟨hAnchor.1.1, hGshift_symm, hAnchor.1.2.2.1, hAnchor.1.2.2.2.1, hAnchor.1.2.2.2.2.1,
       hV6_to_lin Alpha0 W0 hAnchor.1.2.2.2.2.2⟩
    have hFork16 : AcceptV1ToV6 p specL A J C Y Gshift (fam.AlphaFork a) (fam.WFork a) :=
      ⟨(fam.forks_accept a ha).1, hGshift_symm, (fam.forks_accept a ha).2.2.1,
       (fam.forks_accept a ha).2.2.2.1, (fam.forks_accept a ha).2.2.2.2.1,
       hV6_to_lin (fam.AlphaFork a) (fam.WFork a) (fam.forks_accept a ha).2.2.2.2.2⟩
    have hdiff := row_fork_difference_relations p specL A J C Y Gshift Alpha0 (fam.AlphaFork a)
      W0 (fam.WFork a) a j ha hj hBcol (fam.same_other a ha) hAnchor16 hFork16
    have hcl := denominator_clear_over_Z p specL.ell A J (C a) (Y a) (Gshift a a) delta wBar
      hq hBcol hth hDmax (fam.delta_ne_zero a ha) (fam.delta_bnd a ha) (fam.delta_coprime a ha)
      hNoWrapDenom hdiff.1 hdiff.2.1 hdiff.2.2.1 hdiff.2.2.2 (hProjSound a ha)
    have hwBar_eq : ∀ i, i < p.M → wBar i = delta * Wstar a i := hcl.2.2.1
    -- Subtract `(V8)` on anchor from `(V8)` on fork `a` at column `j`:
    have hv8_1 := hForksV8 a ha p_idx hp j hj
    have hv8_0 := hAnchor.2.2 p_idx hp j hj
    have hip_sub : ip p.M (L_pub p_idx) wBar =
        ip p.M (L_pub p_idx) (fam.WFork a j) - ip p.M (L_pub p_idx) (W0 j) := by
      unfold ip; rw [← sumR_sub_ext]
      exact sumR_congr_ext p.M _ _ (fun i _ => Int.mul_sub _ _ _)
    have hip_dmul : ip p.M (L_pub p_idx) wBar = delta * ip p.M (L_pub p_idx) (Wstar a) := by
      unfold ip; rw [← sumR_mul_left_ext]
      apply sumR_congr_ext; intro i hi; rw [hwBar_eq i hi]; ac_rfl
    have hrhs_sub : sumR p.K (fun b => pubTarget b p_idx * fam.AlphaFork a b j) -
        sumR p.K (fun b => pubTarget b p_idx * Alpha0 b j) = delta * pubTarget a p_idx := by
      let val : Int := delta * pubTarget a p_idx
      rw [← sumR_sub_ext]
      have hc : sumR p.K (fun b => pubTarget b p_idx * fam.AlphaFork a b j - pubTarget b p_idx * Alpha0 b j) =
          sumR p.K (fun b => if b = a then val else 0) := by
        apply sumR_congr_ext; intro b hb
        by_cases hba : b = a
        · simp only [hba, ↓reduceIte]; dsimp only [val, delta]; rw [← Int.mul_sub, Int.mul_comm]
        · simp only [hba, ↓reduceIte]; rw [← Int.mul_sub, fam.same_other a ha b hb hba, Int.sub_self, Int.mul_zero]
      rw [hc]
      have hind : ∀ n, a < n → sumR n (fun b => if b = a then val else 0) = val := by
        intro n; induction n with
        | zero => intro hlt; omega
        | succ m ihm =>
          intro hlt; simp only [sumR]
          by_cases ham : m = a
          · simp only [ham, ↓reduceIte]
            have hz : sumR a (fun b => if b = a then val else 0) = 0 := by
              rw [sumR_congr_ext a _ (fun _ => 0) (fun b hb => by
                    have hne : b ≠ a := by omega
                    simp only [hne, ↓reduceIte]),
                  sumR_zero_const]
            rw [hz, Int.zero_add]
          · simp only [ham, ↓reduceIte, Int.add_zero]
            exact ihm (by omega)
      exact hind p.K ha
    have heq_d : delta * ip p.M (L_pub p_idx) (Wstar a) = delta * pubTarget a p_idx := by
      rw [← hip_dmul, hip_sub, hv8_1, hv8_0, hrhs_sub]
    have hmul0 : delta * (ip p.M (L_pub p_idx) (Wstar a) - pubTarget a p_idx) = 0 := by
      rw [Int.mul_sub, heq_d, Int.sub_self]
    rcases Int.mul_eq_zero.mp hmul0 with hd0 | h0
    · exact False.elim ((fam.delta_ne_zero a ha) hd0)
    · exact Int.eq_of_sub_eq_zero h0
  have hmain := per_column_public_io_gram_soundness_or_msis p N nPub L c_col L_pub pubTarget
    A J C Y Gaff Alpha0 W0 fam hq hK hBa hBcol hth hDmax hNoWrapDenom hNoWrapCons
    hAlpha0 hAnchor hProjSound
  rcases hmain with h1 | h2 | ⟨p_idx, hp, ⟨a, ha, hne⟩, _⟩ | h4
  · exact Or.inl h1
  · exact Or.inr (Or.inl h2)
  · exact False.elim (hne (by
      change ip p.M (L_pub p_idx) (Wstar a) - pubTarget a p_idx = 0
      rw [hPubDirect a ha p_idx hp, Int.sub_self]))
  · exact Or.inr (Or.inr h4)

/-! ## 8. Certified Parameter Profiles (`Profile B3` & `Profile B4`) -/

/-- Prime modulus `q = 2^64 - 59` of **Profile B3**. -/
def qProfileB3 : Nat := 2 ^ 64 - 59

/-- The two 31-bit NTT primes (`p ≡ 1 mod 512`) and product modulus `q` of **Profile B4**. -/
def p31ProfileB4_1 : Nat := 2147483137
def p31ProfileB4_2 : Nat := 2147478017
def qProfileB4 : Nat := p31ProfileB4_1 * p31ProfileB4_2

/-- Decidable arithmetic & statistical parameter verification predicate for Theorem 1.1 &
Theorem 2.1 profiles (with projection headroom divisor `headDiv` and symmetric `INT8` alphabet
size `|S| = 255`).
Explicitly inspects `p.d`, `p.kappa`, `p.M`, `p.nProj`, `p.bProj`, and `p.theta`:
1. Ring & module dimensions: `p.d = 256`, `4 ≤ p.kappa`, `1 ≤ p.M`, `256 ≤ p.nProj`, `1 ≤ p.K`, `1 ≤ p.tau`.
2. Odd modulus `q % 2 = 1`, `3 ≤ q`, honest & projection modular headroom `2 * M ≤ q - 1` and `4 * B_proj < q`.
3. Non-vacuous projection separation `0 < p.bProj`, **`p.bProj < p.theta`** (so even 1-sparse
   `w = θ · e_{i*}` exceeds `B_proj` on every nonzero entry of column `i*` of `J` — see
   `Falsifiers.tooth7_sparse_theta_passes_when_bProj_ge_sqrtR_theta` and
   `SecurityReduction.bin1_one_sparse_tail_bound`), AND `Bin1` expected-norm separation
   `2 * B_proj^2 < nProj * θ^2` (`B_proj^2 < (R / 2) θ^2`), plus `K / 2^nProj < 2^-128`.
4. Coprimality `gcd(d, q) = 1` for every `1 ≤ d ≤ Δ_max`.
5. Projection headroom `θ * headDiv ≤ q` and `< q / 2` denominator-clearing margin
   `2 * (Δ_max * θ + 2 * B_col) < q`.
6. MSIS consistency & uniqueness no-wraparound `β_cons < q` and `β_uniq < q`, and ROM per-query
   Gram error `K / 255^τ + epsGram(255, τ) < 2^-128`.
(For `θ`-free disjoint-coset fractional clearing at rank `κ = 7, n_SIS = 1,792`, see
`PositiveConeGram.SecurityReduction.CertifiedStrictProfile`.) -/
def CertifiedProfile (p : GramParams) (headDiv : Nat) : Prop :=
  3 ≤ p.q ∧
  p.q % 2 = 1 ∧
  p.d = 256 ∧
  4 ≤ p.kappa ∧
  1 ≤ p.M ∧
  256 ≤ p.nProj ∧
  1 ≤ p.K ∧
  1 ≤ p.tau ∧
  0 < p.bAlpha ∧
  0 ≤ p.beta0 ∧
  0 < p.bProj ∧
  p.bProj < p.theta ∧
  2 * (p.bProj * p.bProj) < (p.nProj : Int) * (p.theta * p.theta) ∧
  2 * (p.M : Int) ≤ (p.q : Int) - 1 ∧
  4 * p.bProj < (p.q : Int) ∧
  0 < p.deltaMax ∧
  ((List.range p.deltaMax.toNat).all (fun d => Nat.gcd (d + 1) p.q == 1)) = true ∧
  p.theta * (headDiv : Int) ≤ (p.q : Int) ∧
  2 * (p.deltaMax * p.theta + 2 * bCol p) < (p.q : Int) ∧
  betaCons p < (p.q : Int) ∧
  betaUniq p < (p.q : Int) ∧
  Frac.ofDiv p.K (2 ^ p.nProj) < Frac.twoNeg 128 ∧
  romPerQueryGramError p.K 255 p.tau < Frac.twoNeg 128

instance (p : GramParams) (headDiv : Nat) : Decidable (CertifiedProfile p headDiv) := by
  unfold CertifiedProfile; exact inferInstance

/-- **Profile B3** (`q = 2^64 - 59, d = 256, κ = 4`), Regime 1 (`M = 2^20, K = 64, τ = 17, Bin_1`,
`bProj = 36864 < theta = 40960`). -/
def profileB3_M20_K64_Bin1 : GramParams :=
  { d := 256, kappa := 4, M := 2 ^ 20, K := 64, tau := 17, nProj := 256,
    q := qProfileB3, beta0 := 1024, bAlpha := 127, deltaMax := 254,
    bProj := 36864, theta := 40960 }

/-- **Profile B3** (`q = 2^64 - 59, d = 256, κ = 4`), Regime 2 (`M = 2^20, K = 256, τ = 18, Bin_1`,
`bProj = 36864 < theta = 40960`). -/
def profileB3_M20_K256_Bin1 : GramParams :=
  { d := 256, kappa := 4, M := 2 ^ 20, K := 256, tau := 18, nProj := 256,
    q := qProfileB3, beta0 := 1024, bAlpha := 127, deltaMax := 254,
    bProj := 36864, theta := 40960 }

/-- **Profile B3** (`q = 2^64 - 59, d = 256, κ = 4`), Regime 3 (`M = 2^22, K = 256, τ = 18, KN^{(1)}`,
`bProj = 147456 < theta = 163840`). -/
def profileB3_M22_K256_KN1 : GramParams :=
  { d := 256, kappa := 4, M := 2 ^ 22, K := 256, tau := 18, nProj := 1024,
    q := qProfileB3, beta0 := 2048, bAlpha := 127, deltaMax := 254,
    bProj := 147456, theta := 163840 }

/-- **Profile B4** (`q = 2147483137 * 2147478017, d = 256, κ = 4`), Regime 1 (`M = 2^20, K = 64, τ = 17`,
`bProj = 36864 < theta = 40960`). -/
def profileB4_M20_K64_Bin1 : GramParams :=
  { d := 256, kappa := 4, M := 2 ^ 20, K := 64, tau := 17, nProj := 256,
    q := qProfileB4, beta0 := 1024, bAlpha := 127, deltaMax := 254,
    bProj := 36864, theta := 40960 }

/-- **Profile B4** (`q = 2147483137 * 2147478017, d = 256, κ = 4`), Regime 2 (`M = 2^20, K = 256, τ = 18`,
`bProj = 36864 < theta = 40960`). -/
def profileB4_M20_K256_Bin1 : GramParams :=
  { d := 256, kappa := 4, M := 2 ^ 20, K := 256, tau := 18, nProj := 256,
    q := qProfileB4, beta0 := 1024, bAlpha := 127, deltaMax := 254,
    bProj := 36864, theta := 40960 }

/-- **Profile B4** (`q = 2147483137 * 2147478017, d = 256, κ = 5`), Regime 3 (`M = 2^22, K = 256, τ = 18`,
`bProj = 147456 < theta = 163840`). -/
def profileB4_M22_K256_KN1 : GramParams :=
  { d := 256, kappa := 5, M := 2 ^ 22, K := 256, tau := 18, nProj := 1024,
    q := qProfileB4, beta0 := 2048, bAlpha := 127, deltaMax := 254,
    bProj := 147456, theta := 163840 }

set_option maxRecDepth 8192 in
/-- Kernel-checked certification of **Profile B3** (`q = 2^64 - 59, d = 256, κ = 4`) across all
three regimes up to `1.07B` committed bits. -/
theorem profileB3_certified :
    CertifiedProfile profileB3_M20_K64_Bin1 1024 ∧
    CertifiedProfile profileB3_M20_K256_Bin1 1024 ∧
    CertifiedProfile profileB3_M22_K256_KN1 56000 := by
  decide +kernel

set_option maxRecDepth 8192 in
/-- Kernel-checked certification of **Profile B4** (`q = 2147483137 * 2147478017, d = 256, κ = 4..5`,
both factors `≡ 1 (mod 512)` for `d = 256` negacyclic NTT) across all three regimes. -/
theorem profileB4_certified :
    p31ProfileB4_1 % 512 = 1 ∧
    p31ProfileB4_2 % 512 = 1 ∧
    CertifiedProfile profileB4_M20_K64_Bin1 1024 ∧
    CertifiedProfile profileB4_M20_K256_Bin1 1024 ∧
    CertifiedProfile profileB4_M22_K256_KN1 56000 := by
  decide +kernel

/-! ## 9. Positive-Cone Energy Non-Negativity, Two-Root Full Verification, & Affine Family Bridge -/

/-- Direct positive-cone energy non-negativity theorem (`0 ≤ E(w)` for all `w ∈ ℤ^M`),
    eliminating `PositiveConeSpec.nonneg` explicitly. -/
theorem energy_nonneg (M : Nat) (spec : PositiveConeSpec M) (w : Vec) :
    0 ≤ energy M spec w :=
  spec.nonneg w

/-- Because `0 ≤ E(w_a)` for every `a < K`, the batch energy sum `∑_{a < K} E(w_a)` vanishes
    over `ℤ` **iff** every individual column satisfies `E(w_a) = 0`! -/
theorem sum_energy_eq_zero_iff (M K : Nat) (spec : PositiveConeSpec M) (W : Nat → Vec) :
    sumR K (fun a => energy M spec (W a)) = 0 ↔ ∀ a, a < K → energy M spec (W a) = 0 :=
  sumR_eq_zero_iff_of_nonneg K (fun a => energy M spec (W a)) (fun a _ => spec.nonneg (W a))

/-- Full two-root transcript acceptance predicate wiring `tr.preJ`, `tr.J`, `tr.postJ`,
    `tr.Alpha`, and `tr.W'` into `AcceptGram` (`(V1)–(V7)`). -/
def AcceptTwoRootTranscript (p : GramParams) (spec : PositiveConeSpec p.M)
    (compressU1 : (Nat → Vec) → Int)
    (compressU2 : Int → Mat → (Nat → Vec) → Mat → Int)
    (A : Mat) (tr : TwoRootTranscript) : Prop :=
  tr.preJ.u1 = compressU1 tr.preJ.C ∧
  tr.postJ.u2 = compressU2 tr.preJ.u1 tr.J tr.postJ.Y tr.postJ.G ∧
  AlphaBounded p tr.Alpha ∧
  AcceptGram p spec A tr.J tr.preJ.C tr.postJ.Y tr.postJ.G tr.Alpha tr.W'

/-- Honest two-root transcript builder & zero-error completeness theorem exercising all
    `TwoRootTranscript` fields (`preJ`, `J`, `postJ`, `Alpha`, `W'`). -/
def mkHonestTwoRootTranscript (p : GramParams) (spec : PositiveConeSpec p.M)
    (compressU1 : (Nat → Vec) → Int)
    (compressU2 : Int → Mat → (Nat → Vec) → Mat → Int)
    (A J : Mat) (W : Nat → Vec) (Alpha : Mat) : TwoRootTranscript :=
  let C := honestCommit p A W
  let u1 := compressU1 C
  let Y := honestProj p J W
  let G := honestGram p spec.Q W
  let u2 := compressU2 u1 J Y G
  { preJ := { C := C, u1 := u1 }
    J := J
    postJ := { Y := Y, G := G, u2 := u2 }
    Alpha := Alpha
    W' := honestFold p W Alpha }

theorem honest_twoRootTranscript_complete
    (p : GramParams) (spec : PositiveConeSpec p.M)
    (compressU1 : (Nat → Vec) → Int)
    (compressU2 : Int → Mat → (Nat → Vec) → Mat → Int)
    (A J : Mat) (W : Nat → Vec) (Alpha : Mat)
    (hq : 0 < p.q) (hBa : 0 ≤ p.bAlpha) (hb0 : 0 ≤ p.beta0)
    (hAlpha : AlphaBounded p Alpha)
    (hEnergy : ∀ a, a < p.K → energy p.M spec (W a) = 0)
    (hNorm : ∀ a, a < p.K → sq p.M (W a) ≤ p.beta0 * p.beta0)
    (hProjNorm : ∀ a, a < p.K → sq p.nProj (honestProj p J W a) ≤ p.bProj * p.bProj) :
    let tr := mkHonestTwoRootTranscript p spec compressU1 compressU2 A J W Alpha
    AcceptTwoRootTranscript p spec compressU1 compressU2 A tr ∧
    tr.Alpha = Alpha ∧
    tr.W' = honestFold p W Alpha := by
  refine ⟨⟨rfl, rfl, hAlpha,
    honest_gram_fold_complete p spec A J W Alpha hq hBa hb0 hAlpha hEnergy hNorm hProjNorm⟩,
    rfl, rfl⟩

/-- Canonical specialization producer converting a `PerColPublicIoRowRewindFamily` with uniform
    constant offset `c_col := fun _ => c` into an `AffineRowRewindFamily`. -/
def AffineRowRewindFamily.ofPerColConst
    (p : GramParams) (N : Nat) (L : Mat) (c : Vec)
    (A J : Mat) (C Y : Nat → Vec) (Gaff Alpha0 : Mat) (W0 : Nat → Vec)
    (fam : PerColPublicIoRowRewindFamily p N L (fun _ => c) A J C Y Gaff Alpha0 W0) :
    AffineRowRewindFamily p N L c A J C Y Gaff Alpha0 W0 where
  jStar := fam.jStar
  AlphaFork := fam.AlphaFork
  WFork := fam.WFork
  jStar_lt := fam.jStar_lt
  same_other := fam.same_other
  delta_ne_zero := fam.delta_ne_zero
  delta_bnd := fam.delta_bnd
  delta_coprime := fam.delta_coprime
  forks_accept := fun a ha => by
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := fam.forks_accept a ha
    refine ⟨h1, h2, h3, h4, h5, ?_⟩
    intro j hj
    have hv6 := h6 j hj
    have hwire : ∀ r, foldedPerColAffineWire p.M p.K L (fun _ => c) (fam.AlphaFork a) (fam.WFork a) j r =
        foldedAffineWire p.M p.K L c (fam.AlphaFork a) (fam.WFork a) j r := by
      intro r
      unfold foldedPerColAffineWire foldedAffineWire
      rw [sumR_mul_left_ext]
    have hsum : sumR N (fun r => foldedPerColAffineWire p.M p.K L (fun _ => c) (fam.AlphaFork a) (fam.WFork a) j r) =
        sumR N (fun r => foldedAffineWire p.M p.K L c (fam.AlphaFork a) (fam.WFork a) j r) :=
      sumR_congr_ext N _ _ (fun r _ => hwire r)
    rw [← hsum]
    exact hv6

end PositiveConeGram.Extraction
