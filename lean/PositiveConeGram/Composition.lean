import PositiveConeGram.Gates
import PositiveConeGram.SchwartzZippel
import PositiveConeGram.Extraction

/-!
# `PositiveConeGram.Composition` — Streaming, Leaf Contraction, Full-Rank ZK Hiding, Deferred Recursion & Secret-Circuit `4-LUT`

Mechanizes the five composition, hiding, and function-privacy theorems extending `PositiveConeGram`
(`Init`/`Std` only, zero Mathlib, zero `sorry`, zero custom axioms):

1. **Streaming Bit-Plane Norm-Reset Soundness & Compression (`streaming_bit_reset_sound_and_shrinks` & `reset_expands_at_k64_k256`)**:
   - Resets a `τ`-column signed integer accumulator `W_acc ∈ [-2^{b-1}, 2^{b-1})^{M × τ}` into
     `b · τ` bit-plane columns `B ∈ ℤ^{M × (b·τ)}` via `W_acc + 2^{b-1} 1_M 1_τ^T = B P` (where
     `P` is the `(b·τ) × τ` powers-of-2 block gadget matrix).
   - `(a)` Raw Booleanity `(B^T B)_{t,t} = ⟨1_M, B_{:,t}⟩` forces `B_{i,t} ∈ {0, 1}` AND strictly
     resets every carried column norm to `sq M (B t) ≤ M` (`0` norm drift across unbounded
     streaming epochs!), even though `L B_{:,t} ∈ [-2..2]^N` is **not** Boolean (explicit witness
     `bitPlane_L_not_boolean_witness`).
   - `(b)` Reconstructing the shifted affine `L`-Gram from the upper-left `(b·τ) × (b·τ)` submatrix
     `H := (L B)^T (L B)` via `P^T H P` (plus deterministic `-2^{b-1} L 1_M` / `σ_j c` cross terms)
     equals `(L W_acc + c σ^T)^T (L W_acc + c σ^T)` **identically over `ℤ`**, transferring the
     previous epoch's gate obligation `G_acc` with zero loss.
   - `(c)` Exact column-shrinkage regime `b * τ < K` (e.g. `K = 1024, b = 18, τ = 18 => 324 < 1024`),
     plus `reset_expands_at_k64_k256` (`14 * 17 = 238 > 64` and `16 * 18 = 288 > 256`).

2. **Peregrine-Style Leaf Contraction & Transpose Tie Lifting to `ℤ` (`leaf_contraction_and_transpose_tie_lift`)**:
   - `(a)` Exact transpose linear functional identity over `ℤ`:
     `⟨e_r, L W'_{:,j} + σ_j c⟩ = ⟨L^T e_r, W'_{:,j}⟩ + σ_j ⟨e_r, c⟩`.
   - `(b)` Modular-to-`ℤ` exact lifting: if `2 |R| < p` (`|R| < p / 2`), congruence `R ≡ 0 (mod p)`
     lifts to exact equality `R = 0` over `ℤ`.
   - `(c)` For any nonzero residual matrix `E = (V')^T V' - Alpha^T G Alpha ≠ 0`, bilinear contraction
     `a^T E d = 0` (`a, d ← S_leaf^τ`) has failure probability `≤ 2 / |S_leaf|`.

3. **Full-Rank Zero-Knowledge Masked Gram Soundness + Rank-1 Nullspace Leak (`zk_masked_gram_sound_or_msis`, `zk_full_rank_additive_hiding`, & `tooth5_rank1_blinding_nullspace_leak`)**:
   - Masked witness opening `Z = W Alpha + R` with pre-`Alpha` committed `C_R = A R mod q`,
     `Y_R = J R mod q`, `ellR = ℓ^T R`, and `(G, G_cross, G_mask)` satisfying `(V6_zk)`
     `ℓ^T Z = diag(G)^T Alpha + ℓ^T R` and `(V7_zk)`
     `Z^T Q Z = Alpha^T G Alpha + Alpha^T G_cross + G_cross^T Alpha + G_mask`.
   - Row-rewinding `Alpha` cancels `R` (`C_R, Y_R, ellR`) **identically** in `Z'_{:,j*} - Z_{:,j*}`,
     denominator-clearing `w_a^*` over `ℤ` and establishing the full MSIS / bad-`Alpha` / `E(w_a^*) = 0`
     dichotomy (plus inhomogeneous degree-2 root bound `≤ 2 |S|^{K-1}`).
   - Proves exact modular additive hiding bijection & flat witness-independent drowning plateau for
     full-rank `R`, alongside **Tooth 5 (`tooth5_rank1_blinding_nullspace_leak`)** showing any rank-1
     blinding `w_0 α_0^T` at `τ ≥ 2` is annihilated by explicit `v = [α_{0,1}, -α_{0,0}, 0, …] ∈ ker(α_0^T)`,
     leaking `(α_{1,0} α_{0,1} - α_{1,1} α_{0,0}) • w_1` deterministically.

4. **Deferred Fixed-Key Genesis Matrix Batching for Constant-Size Recursion (`deferred_genesis_matrix_batch_sound`)**:
   - Folds `U` child evaluation claims `evalTable M_leaf F_leaf (w_u) = y_u` via `γ ∈ S_γ^U` into ONE
     linear functional `evalTable M_leaf F_leaf (∑_u γ_u w_u) = ∑_u γ_u y_u` with `0` completeness
     error and exact soundness error `≤ 1 / |S_γ|`.

5. **Function-Private Secret-Circuit `4-LUT` Gate (`secLut_nonneg` & `secLut_eq_zero_iff`)**:
   - Proves over **all `(T_g, r) ∈ ℤ^{16} × ℤ^{32}` (including arbitrary negative cheating integers!)**
     via `(1 - T)^2 + T^2 = 1 + 2 b(T)` and exact integer Cauchy–Schwarz that
     `E_secLUT(T_g, r) := 20 * (psi r + 2 * sumBoolDefect T_g) + 2 * ∑_{k < 16} (r_{k,1} (1 - T_{g,k}) + r_{k,0} T_{g,k}) ≥ 0`,
     vanishing **iff** `(∀ k < 16, T_{g,k} ∈ {0, 1}) ∧ IsOneHot r ∧ o* = T_{g, k*}`!
-/

namespace PositiveConeGram.Composition

set_option autoImplicit false

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open PositiveConeGram.Extraction

/-! ## Local Summation & Counting Helpers -/

private theorem sumR_comm_comp (n m : Nat) (f : Nat → Nat → Int) :
    sumR n (fun i => sumR m (fun j => f i j)) = sumR m (fun j => sumR n (fun i => f i j)) := by
  induction n with
  | zero =>
    have hz : ∀ k, sumR k (fun _ => (0 : Int)) = 0 := by
      intro k; induction k with
      | zero => rfl
      | succ k ih => simp [sumR, ih]
    simp [sumR, hz]
  | succ n ih => simp only [sumR, ih, sumR_add_ext]

private theorem sumR_nonneg_comp (n : Nat) (f : Nat → Int) (h : ∀ i, i < n → 0 ≤ f i) :
    0 ≤ sumR n f := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ n ih =>
    simp only [sumR]
    exact Int.add_nonneg (ih (fun i hi => h i (by omega))) (h n (by omega))

private theorem sumR_le_comp (n : Nat) (f g : Nat → Int) (h : ∀ i, i < n → f i ≤ g i) :
    sumR n f ≤ sumR n g := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ n ih =>
    simp only [sumR]
    exact Int.add_le_add (ih (fun i hi => h i (by omega))) (h n (by omega))

private theorem sumR_eq_zero_iff_of_nonneg_comp (n : Nat) (f : Nat → Int)
    (h : ∀ i, i < n → 0 ≤ f i) :
    sumR n f = 0 ↔ ∀ i, i < n → f i = 0 := by
  induction n with
  | zero =>
    simp only [sumR, true_iff]
    intro i hi; omega
  | succ n ih =>
    simp only [sumR]
    have hpre := sumR_nonneg_comp n f (fun i hi => h i (by omega))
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

private theorem sumR_const_one (M : Nat) : sumR M (fun _ => (1 : Int)) = (M : Int) := by
  induction M with
  | zero => rfl
  | succ M ih => simp only [sumR, ih]; omega

private theorem listSumNat_add_comp : ∀ (xs : List Int) (f g : Int → Nat),
    listSumNat (xs.map (fun x => f x + g x)) = listSumNat (xs.map f) + listSumNat (xs.map g)
  | [], _, _ => rfl
  | x :: xs, f, g => by
    simp only [List.map_cons, listSumNat, listSumNat_add_comp xs f g]
    omega

private theorem listSumNat_mul_right_comp : ∀ (xs : List Int) (f : Int → Nat) (c : Nat),
    listSumNat (xs.map (fun x => f x * c)) = listSumNat (xs.map f) * c
  | [], _, _ => by simp [listSumNat]
  | x :: xs, f, c => by
    simp only [List.map_cons, listSumNat, listSumNat_mul_right_comp xs f c, Nat.add_mul]

private theorem listSumNat_le_comp : ∀ (xs : List Int) (f g : Int → Nat),
    (∀ x ∈ xs, f x ≤ g x) → listSumNat (xs.map f) ≤ listSumNat (xs.map g)
  | [], _, _, _ => Nat.le_refl 0
  | x :: xs, f, g, h => by
    simp only [List.map_cons, listSumNat]
    exact Nat.add_le_add (h x (List.Mem.head xs))
      (listSumNat_le_comp xs f g (fun y hy => h y (List.Mem.tail x hy)))

private theorem listSumNat_const_comp : ∀ (xs : List Int) (c : Nat),
    listSumNat (xs.map (fun _ => c)) = xs.length * c
  | [], _ => by simp [listSumNat]
  | _ :: xs, c => by
    simp only [List.map_cons, List.length_cons, listSumNat, listSumNat_const_comp xs c]
    rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]

private theorem sumOverVec_add_comp (S : List Int) :
    ∀ (k : Nat) (F G : Vec → Nat),
      sumOverVec S k (fun v => F v + G v) = sumOverVec S k F + sumOverVec S k G
  | 0, _, _ => rfl
  | k + 1, F, G => by
    simp only [sumOverVec]
    have hmap : S.map (fun x => sumOverVec S k (fun v => F (updateAt v k x) + G (updateAt v k x))) =
        S.map (fun x => sumOverVec S k (fun v => F (updateAt v k x)) +
                        sumOverVec S k (fun v => G (updateAt v k x))) :=
      List.map_congr_left (fun x _ => sumOverVec_add_comp S k _ _)
    rw [hmap, listSumNat_add_comp]

private theorem sumOverVec_mul_right_comp (S : List Int) :
    ∀ (k : Nat) (F : Vec → Nat) (c : Nat),
      sumOverVec S k (fun v => F v * c) = sumOverVec S k F * c
  | 0, _, _ => rfl
  | k + 1, F, c => by
    simp only [sumOverVec]
    have hmap : S.map (fun x => sumOverVec S k (fun v => F (updateAt v k x) * c)) =
        S.map (fun x => sumOverVec S k (fun v => F (updateAt v k x)) * c) :=
      List.map_congr_left (fun x _ => sumOverVec_mul_right_comp S k _ c)
    rw [hmap, listSumNat_mul_right_comp]

private theorem sumOverVec_const_comp (S : List Int) :
    ∀ (k c : Nat), sumOverVec S k (fun _ => c) = c * (S.length ^ k)
  | 0, c => by simp [sumOverVec]
  | k + 1, c => by
    simp only [sumOverVec]
    have hmap : S.map (fun _ => sumOverVec S k (fun _ => c)) =
        S.map (fun _ => c * (S.length ^ k)) :=
      List.map_congr_left (fun _ _ => sumOverVec_const_comp S k c)
    rw [hmap, listSumNat_const_comp, Nat.pow_succ]
    ac_rfl

private theorem sumOverVec_le_comp (S : List Int) :
    ∀ (k : Nat) (F G : Vec → Nat), (∀ v, F v ≤ G v) → sumOverVec S k F ≤ sumOverVec S k G
  | 0, _, _, h => h (fun _ => 0)
  | k + 1, F, G, h => by
    simp only [sumOverVec]
    exact listSumNat_le_comp S _ _ (fun x _ =>
      sumOverVec_le_comp S k _ _ (fun v => h (updateAt v k x)))

private theorem sumOverVec_congr_comp (S : List Int) :
    ∀ (k : Nat) (F G : Vec → Nat), (∀ v, F v = G v) → sumOverVec S k F = sumOverVec S k G
  | 0, _, _, h => h (fun _ => 0)
  | k + 1, F, G, h => by
    simp only [sumOverVec]
    congr 1
    exact List.map_congr_left (fun x _ =>
      sumOverVec_congr_comp S k _ _ (fun v => h (updateAt v k x)))

private theorem sumR_extract_one_comp : ∀ (K a : Nat), a < K → ∀ (f : Nat → Int),
    sumR K f = f a + sumR K (fun i => if i = a then 0 else f i)
  | 0, _, ha, _ => by omega
  | n + 1, a, ha, f => by
    by_cases han : a = n
    · subst han
      simp only [sumR, ↓reduceIte]
      have hr : sumR a (fun i => if i = a then 0 else f i) = sumR a f :=
        sumR_congr_ext a _ _ (fun i hi => by split <;> omega)
      rw [hr]; omega
    · simp only [sumR]
      rw [sumR_extract_one_comp n a (by omega) f]
      have hna : ¬ (n = a) := by omega
      simp only [hna, ↓reduceIte]; omega

private theorem countVec_le_total_comp (S : List Int) (k : Nat) (P : Vec → Bool) :
    countVec S k P ≤ S.length ^ k := by
  unfold countVec
  calc sumOverVec S k (fun v => if P v then 1 else 0)
      ≤ sumOverVec S k (fun _ => 1) := sumOverVec_le_comp S k _ _ (fun v => by cases P v <;> decide)
    _ = S.length ^ k := by rw [sumOverVec_const_comp, Nat.one_mul]

/-! ## 1. Streaming Bit-Plane Norm-Reset Soundness & Compression -/

/-- `(b · τ) × τ` powers-of-2 block gadget matrix `P`:
entry `(t, j)` equals `2^{t % b}` if column `t` belongs to block `j` (`t / b = j`), else `0`. -/
def gadgetPow (b : Nat) (t j : Nat) : Int :=
  if t / b = j then ((2 ^ (t % b) : Nat) : Int) else 0

/-- Signed accumulator centering shift `2^{b - 1}` mapping `[-2^{b-1}, 2^{b-1})` into `[0, 2^b)`. -/
def bitResetShift (b : Nat) : Int :=
  ((2 ^ (b - 1) : Nat) : Int)

/-- Exact bit-plane decomposition equation `W_acc + 2^{b-1} 1_M 1_τ^T = B P` over `ℤ`. -/
def ValidBitDecomposition (M b tau : Nat) (Wacc B : Nat → Vec) : Prop :=
  ∀ j, j < tau → ∀ i, i < M →
    Wacc j i + bitResetShift b = sumR (b * tau) (fun t => B t i * gadgetPow b t j)

/-- Raw Boolean diagonal Gram tie `(B^T B)_{t,t} = ⟨1_M, B_{:,t}⟩` on each bit-plane column `t < b·τ`. -/
def bitPlaneRawGramTie (M b tau : Nat) (B : Nat → Vec) : Prop :=
  ∀ t, t < b * tau → sq M (B t) = sumR M (fun i => B t i)

/-- Upper-left `(b·τ) × (b·τ)` `L`-Gram matrix `H := (L B)^T (L B)` of the bit-plane columns `B`. -/
def bitPlaneLGram (M N : Nat) (L : Mat) (B : Nat → Vec) : Mat :=
  fun t1 t2 => ip N (fun r => ip M (L r) (B t1)) (fun r => ip M (L r) (B t2))

/-- Shifted affine expanded wire column `V_acc(:, j) = L W_acc(:, j) + σ_j c ∈ ℤ^N`. -/
def accAffineWire (M : Nat) (L : Mat) (c σ : Vec) (Wacc : Nat → Vec) (j : Nat) : Vec :=
  fun r => ip M (L r) (Wacc j) + c r * σ j

/-- Deterministic constant-offset vector `d_j = σ_j c - 2^{b-1} (L 1_M) ∈ ℤ^N` for column `j`. -/
def shiftOffsetVec (M b : Nat) (L : Mat) (c σ : Vec) (j : Nat) : Vec :=
  fun r => c r * σ j - ip M (L r) (fun _ => bitResetShift b)

/-- Exact reconstruction of the previous epoch's `τ × τ` affine `L`-Gram `(V_acc)^T V_acc` from
the bit-plane `L`-Gram `H = (L B)^T (L B)` via `P^T H P` plus deterministic `-2^{b-1} L 1_M` /
`σ_j c` cross terms! -/
def reconstructAccAffineGram (M N b tau : Nat) (L : Mat) (c σ : Vec)
    (B : Nat → Vec) (H : Mat) (j1 j2 : Nat) : Int :=
  let d1 := shiftOffsetVec M b L c σ j1
  let d2 := shiftOffsetVec M b L c σ j2
  sumR (b * tau) (fun t1 =>
    sumR (b * tau) (fun t2 => gadgetPow b t1 j1 * (H t1 t2 * gadgetPow b t2 j2))) +
  sumR (b * tau) (fun t1 => gadgetPow b t1 j1 * ip N (fun r => ip M (L r) (B t1)) d2) +
  sumR (b * tau) (fun t2 => gadgetPow b t2 j2 * ip N d1 (fun r => ip M (L r) (B t2))) +
  ip N d1 d2

/-- **Why Raw Booleanity `(B^T B)_{t,t} = ⟨1, B_{:,t}⟩` (Not `L`-Booleanity!) Is Used on Bit-Planes**:
For the 1-row topological `AND` gate `L_and = [[1, 1, -2]]` (`x + y - 2 z`), an individual Boolean
bit-plane column `B_t = [0, 0, 1] ∈ {0, 1}^3` satisfies `(B_t^T B_t) = ⟨1, B_t⟩ = 1`, yet
`(L_and B_t)_0 = -2 ∉ {0, 1}`! -/
theorem bitPlane_L_not_boolean_witness :
    let Land : Mat := fun _ i => match i with | 0 => 1 | 1 => 1 | 2 => -2 | _ => 0
    let Bt : Vec := fun i => if i = 2 then 1 else 0
    (∀ i, i < 3 → Bt i = 0 ∨ Bt i = 1) ∧
    sq 3 Bt = sumR 3 (fun i => Bt i) ∧
    ip 3 (Land 0) Bt = -2 ∧
    boolDefect (ip 3 (Land 0) Bt) = 6 := by
  dsimp only
  refine ⟨?_, by decide, by decide, by decide⟩
  intro i hi
  have hc : i = 0 ∨ i = 1 ∨ i = 2 := by omega
  rcases hc with rfl | rfl | rfl <;> decide

private theorem nat_binary_reconstruct : ∀ (b u : Nat), u < 2 ^ b →
    sumR b (fun s => (((u / (2 ^ s)) % 2 : Nat) : Int) * ((2 ^ s : Nat) : Int)) = (u : Int)
  | 0, u, hu => by
    have hu0 : u = 0 := by simp [Nat.pow_zero] at hu; omega
    subst hu0; rfl
  | b + 1, u, hu => by
    have hsplit : ∀ (n : Nat) (f : Nat → Int),
        sumR (n + 1) f = f 0 + sumR n (fun s => f (s + 1)) := by
      intro n f
      induction n with
      | zero => simp [sumR]
      | succ n ih =>
        calc sumR (n + 1 + 1) f
            = sumR (n + 1) f + f (n + 1) := rfl
          _ = (f 0 + sumR n (fun s => f (s + 1))) + f (n + 1) := by rw [ih]
          _ = f 0 + sumR (n + 1) (fun s => f (s + 1)) := by simp only [sumR]; omega
    rw [hsplit b]
    simp only [Nat.pow_zero, Nat.div_one]
    have hhalf_lt : u / 2 < 2 ^ b := by
      rw [Nat.pow_succ] at hu; omega
    have ih := nat_binary_reconstruct b (u / 2) hhalf_lt
    have htail : sumR b (fun s =>
        (((u / (2 ^ (s + 1))) % 2 : Nat) : Int) * ((2 ^ (s + 1) : Nat) : Int)) =
        2 * sumR b (fun s => ((((u / 2) / (2 ^ s)) % 2 : Nat) : Int) * ((2 ^ s : Nat) : Int)) := by
      rw [← sumR_mul_left_ext]
      apply sumR_congr_ext
      intro s _
      have hdiv : u / (2 ^ (s + 1)) = (u / 2) / (2 ^ s) := by
        rw [Nat.pow_succ, Nat.mul_comm (2 ^ s) 2, ← Nat.div_div_eq_div_mul]
      have hpow : ((2 ^ (s + 1) : Nat) : Int) = 2 * ((2 ^ s : Nat) : Int) := by
        rw [Nat.pow_succ]; push_cast; ac_rfl
      rw [hdiv, hpow]; ac_rfl
    rw [htail, ih]
    omega

private theorem sumR_add_split (m n : Nat) (f : Nat → Int) :
    sumR (m + n) f = sumR m f + sumR n (fun s => f (m + s)) := by
  induction n with
  | zero => simp [sumR]
  | succ n ih =>
    rw [← Nat.add_assoc]
    simp only [sumR, ih]
    omega

private theorem sumR_eq_zero_of_forall_zero (n : Nat) (f : Nat → Int) (h : ∀ i, i < n → f i = 0) :
    sumR n f = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumR, ih (fun i hi => h i (by omega)), h n (by omega), Int.add_zero]

private theorem sumR_block_extract (b tau j : Nat) (hb : 0 < b) (hj : j < tau) (g : Nat → Int) :
    sumR (b * tau) (fun t => g t * gadgetPow b t j) =
      sumR b (fun s => g (b * j + s) * ((2 ^ s : Nat) : Int)) := by
  induction tau with
  | zero => omega
  | succ tau ih =>
    rw [Nat.mul_succ, sumR_add_split (b * tau) b]
    by_cases hjt : j = tau
    · subst hjt
      have hzero : sumR (b * j) (fun t => g t * gadgetPow b t j) = 0 := by
        apply sumR_eq_zero_of_forall_zero
        intro t ht
        have hdiv_lt : t / b < j := Nat.div_lt_of_lt_mul ht
        unfold gadgetPow
        have hne : t / b ≠ j := by omega
        simp [hne]
      rw [hzero, Int.zero_add]
      apply sumR_congr_ext
      intro s hs
      dsimp only [gadgetPow]
      have hdiv : (b * j + s) / b = j := by
        rw [Nat.mul_add_div hb, Nat.div_eq_of_lt hs, Nat.add_zero]
      have hmod : (b * j + s) % b = s := by
        rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hs]
      simp [hdiv, hmod]
    · have hj_lt : j < tau := by omega
      rw [ih hj_lt]
      have hzero : sumR b (fun s => g (b * tau + s) * gadgetPow b (b * tau + s) j) = 0 := by
        apply sumR_eq_zero_of_forall_zero
        intro s hs
        unfold gadgetPow
        have hdiv : (b * tau + s) / b = tau := by
          rw [Nat.mul_add_div hb, Nat.div_eq_of_lt hs, Nat.add_zero]
        have hne : tau ≠ j := by omega
        simp [hdiv, hne]
      rw [hzero, Int.add_zero]

/-- **Completeness of Streaming Signed Bit-Plane Decomposition**:
Every accumulator `W_acc` with entries in `[-2^{b-1}, 2^{b-1})` (`1 ≤ b`) admits an explicit
`{0, 1}` bit-plane matrix `B` satisfying BOTH `bitPlaneRawGramTie` and `ValidBitDecomposition`! -/
theorem honest_signed_bit_decomposition_exists
    (M b tau : Nat) (hb : 1 ≤ b) (Wacc : Nat → Vec)
    (hRange : ∀ j, j < tau → ∀ i, i < M →
      -bitResetShift b ≤ Wacc j i ∧ Wacc j i < bitResetShift b) :
    ∃ B : Nat → Vec,
      (∀ t, t < b * tau → ∀ i, i < M → B t i = 0 ∨ B t i = 1) ∧
      bitPlaneRawGramTie M b tau B ∧
      ValidBitDecomposition M b tau Wacc B := by
  let B : Nat → Vec := fun t i =>
    let u := (Wacc (t / b) i + bitResetShift b).toNat
    (((u / (2 ^ (t % b))) % 2 : Nat) : Int)
  have hBbit : ∀ t i, B t i = 0 ∨ B t i = 1 := by
    intro t i
    dsimp only [B]
    have hm : ((Wacc (t / b) i + bitResetShift b).toNat / (2 ^ (t % b))) % 2 < 2 :=
      Nat.mod_lt _ (by decide)
    omega
  refine ⟨B, fun t _ i _ => hBbit t i, ?_, ?_⟩
  · intro t _
    unfold sq
    apply sumR_congr_ext
    intro i _
    rcases hBbit t i with h | h <;> rw [h] <;> decide
  · intro j hj i hi
    rw [sumR_block_extract b tau j (by omega) hj (fun t => B t i)]
    obtain ⟨hlo, hhi⟩ := hRange j hj i hi
    let u := (Wacc j i + bitResetShift b).toNat
    have hu_eq : (u : Int) = Wacc j i + bitResetShift b := by
      dsimp only [u]; omega
    have hu_lt : u < 2 ^ b := by
      have h2b : 2 * bitResetShift b = ((2 ^ b : Nat) : Int) := by
        unfold bitResetShift
        have hb1 : b = (b - 1) + 1 := by omega
        conv => rhs; rw [hb1, Nat.pow_succ]
        omega
      have : (u : Int) < ((2 ^ b : Nat) : Int) := by omega
      omega
    have hmatch : sumR b (fun s => B (b * j + s) i * ((2 ^ s : Nat) : Int)) =
        sumR b (fun s => (((u / (2 ^ s)) % 2 : Nat) : Int) * ((2 ^ s : Nat) : Int)) := by
      apply sumR_congr_ext
      intro s hs
      dsimp only [B]
      have hdiv : (b * j + s) / b = j := by
        rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt hs, Nat.add_zero]
      have hmod : (b * j + s) % b = s := by
        rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hs]
      rw [hdiv, hmod]
    rw [hmatch, nat_binary_reconstruct b u hu_lt, hu_eq]

/-- **Theorem C.1 (`streaming_bit_reset_sound_and_shrinks`) — Streaming Bit-Plane Norm-Reset Soundness & Compression**:
1. **(a) Raw Booleanity & Zero-Drift Norm Reset**: Enforcing `(B^T B)_{t,t} = ⟨1_M, B_{:,t}⟩` on each
   bit-plane column `t < b · τ` forces `B_{i,t} ∈ {0, 1}` AND bounds **`sq M (B t) ≤ M`** (`0` norm
   drift across unbounded streaming epochs!).
2. **(b) Exact Affine `L`-Gram Transfer Over `ℤ`**: Under `W_acc + 2^{b-1} 1_M 1_τ^T = B P` and
   `H = (L B)^T (L B)`, `reconstructAccAffineGram` (computed from `P^T H P` and deterministic shift
   offsets) equals `(L W_acc + c σ^T)^T (L W_acc + c σ^T)` **identically over `ℤ`**!
3. **(c) Exact Column-Shrinkage Criterion**: Whenever `b * τ < K`, bit-reset strictly compresses `K`
   columns down to `b * τ < K` columns (certified at `K = 1024, b = 18, τ = 18 => 324 < 1024`). -/
theorem streaming_bit_reset_sound_and_shrinks
    (M N b tau K : Nat) (L : Mat) (c σ : Vec) (Wacc B : Nat → Vec)
    (hRaw : bitPlaneRawGramTie M b tau B)
    (hDecomp : ValidBitDecomposition M b tau Wacc B) :
    -- (a) Every bit-plane entry is in `{0, 1}` and every column squared norm is `≤ M`:
    ((∀ t, t < b * tau → ∀ i, i < M → B t i = 0 ∨ B t i = 1) ∧
     (∀ t, t < b * tau → sq M (B t) ≤ (M : Int))) ∧
    -- (b) Reconstructed Gram from `H = (L B)^T (L B)` equals `(L W_acc + c σ^T)^T (L W_acc + c σ^T)` over `ℤ`:
    (∀ j1, j1 < tau → ∀ j2, j2 < tau →
      reconstructAccAffineGram M N b tau L c σ B (bitPlaneLGram M N L B) j1 j2 =
        ip N (accAffineWire M L c σ Wacc j1) (accAffineWire M L c σ Wacc j2)) ∧
    -- (c) Exact compression at `K = 1024, b = 18, τ = 18` (`324 < 1024`, net reduction `700` columns):
    ((b * tau < K → K - b * tau > 0) ∧ (18 * 18 = 324 ∧ 18 * 18 < 1024)) := by
  have hBits : ∀ t, t < b * tau → ∀ i, i < M → B t i = 0 ∨ B t i = 1 := by
    intro t ht
    have htie := hRaw t ht
    have hdef0 : sumR M (fun i => boolDefect (B t i)) = 0 := by
      have hexp : sumR M (fun i => boolDefect (B t i)) = sq M (B t) - sumR M (fun i => B t i) := by
        unfold sq boolDefect
        rw [← sumR_sub_ext]
        apply sumR_congr_ext; intro i _; rw [Int.mul_sub, Int.mul_one]
      rw [hexp, htie]; omega
    have hall0 := (sumR_eq_zero_iff_of_nonneg_comp M _ (fun i _ => boolDefect_nonneg (B t i))).mp hdef0
    intro i hi
    exact (boolDefect_eq_zero_iff (B t i)).mp (hall0 i hi)
  refine ⟨⟨hBits, ?_⟩, ?_, ⟨by omega, by decide⟩⟩
  · intro t ht
    unfold sq
    rw [← sumR_const_one M]
    apply sumR_le_comp
    intro i hi
    rcases hBits t ht i hi with h | h <;> rw [h] <;> decide
  · intro j1 hj1 j2 hj2
    -- Express `accAffineWire M L c σ Wacc j r` as `(∑_{t < b*tau} (L B_t)_r * P_{t,j}) + d_j(r)`!
    have hwire : ∀ j, j < tau → ∀ r,
        accAffineWire M L c σ Wacc j r =
          sumR (b * tau) (fun t => ip M (L r) (B t) * gadgetPow b t j) +
          shiftOffsetVec M b L c σ j r := by
      intro j hj r
      unfold accAffineWire shiftOffsetVec
      -- `ip M (L r) (Wacc j) + ip M (L r) (fun _ => shift) = ip M (L r) (Wacc j + shift)`
      have hadd_shift : ip M (L r) (Wacc j) + ip M (L r) (fun _ => bitResetShift b) =
          sumR (b * tau) (fun t => ip M (L r) (B t) * gadgetPow b t j) := by
        calc ip M (L r) (Wacc j) + ip M (L r) (fun _ => bitResetShift b)
            = sumR M (fun i => L r i * (Wacc j i + bitResetShift b)) := by
                unfold ip; rw [← sumR_add_ext]
                apply sumR_congr_ext; intro i _; rw [Int.mul_add]
          _ = sumR M (fun i => L r i * sumR (b * tau) (fun t => B t i * gadgetPow b t j)) := by
                apply sumR_congr_ext; intro i hi; rw [hDecomp j hj i hi]
          _ = sumR M (fun i => sumR (b * tau) (fun t => (L r i * B t i) * gadgetPow b t j)) := by
                apply sumR_congr_ext; intro i _
                rw [← sumR_mul_left_ext]
                apply sumR_congr_ext; intro t _; ac_rfl
          _ = sumR (b * tau) (fun t => sumR M (fun i => (L r i * B t i) * gadgetPow b t j)) :=
                sumR_comm_comp M (b * tau) _
          _ = sumR (b * tau) (fun t => ip M (L r) (B t) * gadgetPow b t j) := by
                apply sumR_congr_ext; intro t _; dsimp only [ip]
                rw [← sumR_mul_right_ext]
      omega
    -- Expand `ip N (V_acc j1) (V_acc j2) = ip N (S1 + d1) (S2 + d2)` into the 4 bilinear pieces!
    let S1 : Vec := fun r => sumR (b * tau) (fun t1 => ip M (L r) (B t1) * gadgetPow b t1 j1)
    let S2 : Vec := fun r => sumR (b * tau) (fun t2 => ip M (L r) (B t2) * gadgetPow b t2 j2)
    let d1 := shiftOffsetVec M b L c σ j1
    let d2 := shiftOffsetVec M b L c σ j2
    have hip_split : ip N (accAffineWire M L c σ Wacc j1) (accAffineWire M L c σ Wacc j2) =
        ip N S1 S2 + ip N S1 d2 + ip N d1 S2 + ip N d1 d2 := by
      unfold ip
      calc sumR N (fun r => accAffineWire M L c σ Wacc j1 r * accAffineWire M L c σ Wacc j2 r)
          = sumR N (fun r => ((S1 r * S2 r + S1 r * d2 r) + d1 r * S2 r) + d1 r * d2 r) := by
              apply sumR_congr_ext; intro r _
              rw [hwire j1 hj1 r, hwire j2 hj2 r, Int.add_mul, Int.mul_add, Int.mul_add]
              dsimp only [S1, S2, d1, d2]
              omega
        _ = ((sumR N (fun r => S1 r * S2 r) + sumR N (fun r => S1 r * d2 r)) +
              sumR N (fun r => d1 r * S2 r)) + sumR N (fun r => d1 r * d2 r) := by
              rw [sumR_add_ext, sumR_add_ext, sumR_add_ext]
    have hSS : ip N S1 S2 =
        sumR (b * tau) (fun t1 => sumR (b * tau) (fun t2 =>
          gadgetPow b t1 j1 * (bitPlaneLGram M N L B t1 t2 * gadgetPow b t2 j2))) := by
      unfold ip S1 S2 bitPlaneLGram
      calc sumR N (fun r =>
              sumR (b * tau) (fun t1 => sumR M (fun i => L r i * B t1 i) * gadgetPow b t1 j1) *
              sumR (b * tau) (fun t2 => sumR M (fun i => L r i * B t2 i) * gadgetPow b t2 j2))
          = sumR N (fun r => sumR (b * tau) (fun t1 => sumR (b * tau) (fun t2 =>
              gadgetPow b t1 j1 * ((sumR M (fun i => L r i * B t1 i) *
                sumR M (fun i => L r i * B t2 i)) * gadgetPow b t2 j2)))) := by
              apply sumR_congr_ext; intro r _
              rw [← sumR_mul_right_ext]
              apply sumR_congr_ext; intro t1 _
              rw [← sumR_mul_left_ext]
              apply sumR_congr_ext; intro t2 _; ac_rfl
        _ = sumR (b * tau) (fun t1 => sumR N (fun r => sumR (b * tau) (fun t2 =>
              gadgetPow b t1 j1 * ((sumR M (fun i => L r i * B t1 i) *
                sumR M (fun i => L r i * B t2 i)) * gadgetPow b t2 j2)))) :=
              sumR_comm_comp N (b * tau) _
        _ = sumR (b * tau) (fun t1 => sumR (b * tau) (fun t2 => sumR N (fun r =>
              gadgetPow b t1 j1 * ((sumR M (fun i => L r i * B t1 i) *
                sumR M (fun i => L r i * B t2 i)) * gadgetPow b t2 j2)))) := by
              apply sumR_congr_ext; intro t1 _; exact sumR_comm_comp N (b * tau) _
        _ = sumR (b * tau) (fun t1 => sumR (b * tau) (fun t2 =>
              gadgetPow b t1 j1 * (sumR N (fun r =>
                sumR M (fun i => L r i * B t1 i) * sumR M (fun i => L r i * B t2 i)) *
                gadgetPow b t2 j2))) := by
              apply sumR_congr_ext; intro t1 _; apply sumR_congr_ext; intro t2 _
              rw [← sumR_mul_right_ext, ← sumR_mul_left_ext]
    have hSd2 : ip N S1 d2 =
        sumR (b * tau) (fun t1 => gadgetPow b t1 j1 * ip N (fun r => ip M (L r) (B t1)) d2) := by
      unfold ip S1
      calc sumR N (fun r => sumR (b * tau) (fun t1 => sumR M (fun i => L r i * B t1 i) * gadgetPow b t1 j1) * d2 r)
          = sumR N (fun r => sumR (b * tau) (fun t1 =>
              gadgetPow b t1 j1 * (sumR M (fun i => L r i * B t1 i) * d2 r))) := by
              apply sumR_congr_ext; intro r _
              rw [← sumR_mul_right_ext]
              apply sumR_congr_ext; intro t1 _; ac_rfl
        _ = sumR (b * tau) (fun t1 => sumR N (fun r =>
              gadgetPow b t1 j1 * (sumR M (fun i => L r i * B t1 i) * d2 r))) :=
              sumR_comm_comp N (b * tau) _
        _ = sumR (b * tau) (fun t1 => gadgetPow b t1 j1 *
              sumR N (fun r => sumR M (fun i => L r i * B t1 i) * d2 r)) := by
              apply sumR_congr_ext; intro t1 _; exact sumR_mul_left_ext N _ _
    have hd1S : ip N d1 S2 =
        sumR (b * tau) (fun t2 => gadgetPow b t2 j2 * ip N d1 (fun r => ip M (L r) (B t2))) := by
      unfold ip S2
      calc sumR N (fun r => d1 r * sumR (b * tau) (fun t2 => sumR M (fun i => L r i * B t2 i) * gadgetPow b t2 j2))
          = sumR N (fun r => sumR (b * tau) (fun t2 =>
              gadgetPow b t2 j2 * (d1 r * sumR M (fun i => L r i * B t2 i)))) := by
              apply sumR_congr_ext; intro r _
              rw [← sumR_mul_left_ext]
              apply sumR_congr_ext; intro t2 _; ac_rfl
        _ = sumR (b * tau) (fun t2 => sumR N (fun r =>
              gadgetPow b t2 j2 * (d1 r * sumR M (fun i => L r i * B t2 i)))) :=
              sumR_comm_comp N (b * tau) _
        _ = sumR (b * tau) (fun t2 => gadgetPow b t2 j2 *
              sumR N (fun r => d1 r * sumR M (fun i => L r i * B t2 i))) := by
              apply sumR_congr_ext; intro t2 _; exact sumR_mul_left_ext N _ _
    unfold reconstructAccAffineGram
    dsimp only
    rw [hip_split, hSS, hSd2, hd1S]

/-- **Streaming Regime Boundary (`reset_expands_at_k64_k256`)**:
Bit-plane reset expands column count at small folding arities `K = 64` (`14 * 17 = 238 > 64`) and
`K = 256` (`16 * 18 = 288 > 256`), whereas high folding arity `K = 1024` (`18 * 18 = 324 < 1024`)
strictly shrinks column count by `700` columns per epoch! -/
theorem reset_expands_at_k64_k256 :
    (14 * 17 = 238 ∧ 64 < 14 * 17) ∧
    (16 * 18 = 288 ∧ 256 < 16 * 18) ∧
    (18 * 18 = 324 ∧ 18 * 18 < 1024 ∧ 1024 - 18 * 18 = 700) := by
  decide

/-! ## 2. Peregrine-Style Leaf Contraction & Transpose Tie Lifting to `ℤ` -/

/-- Transpose linear operator `L^T e ∈ ℤ^M` for `L ∈ ℤ^{N × M}` and evaluation vector `e ∈ ℤ^N`. -/
def transposeApply (N : Nat) (L : Mat) (e : Vec) : Vec :=
  fun i => sumR N (fun r => L r i * e r)

/-- Exact count of pairs `(a, d) ∈ S_leaf^τ × S_leaf^τ` annihilating `a^T E d = 0`. -/
def countBilinearZero (S : List Int) (tau : Nat) (E : Mat) : Nat :=
  sumOverVec S tau (fun a => countVec S tau (fun d => decide (quadForm tau E a d = 0)))

/-- **Theorem C.2a (`transpose_tie_identity_over_Z`) — Exact Transpose Linear Functional Identity Over `ℤ`**:
`⟨e, L W'_{:,j} + σ_j c⟩ = ⟨L^T e, W'_{:,j}⟩ + σ_j ⟨e, c⟩` identically over `ℤ`. -/
theorem transpose_tie_identity_over_Z
    (M N K : Nat) (L : Mat) (c e : Vec) (Alpha : Mat) (W' : Nat → Vec) (j : Nat) :
    ip N e (foldedAffineWire M K L c Alpha W' j) =
      ip M (transposeApply N L e) (W' j) + (sumR K (fun a => Alpha a j)) * ip N e c := by
  unfold foldedAffineWire transposeApply ip
  dsimp only
  let σj := sumR K (fun a => Alpha a j)
  calc sumR N (fun r => e r * (sumR M (fun i => L r i * W' j i) + c r * σj))
      = sumR N (fun r => e r * sumR M (fun i => L r i * W' j i)) +
        sumR N (fun r => e r * (c r * σj)) := by
          rw [← sumR_add_ext]
          apply sumR_congr_ext; intro r _; rw [Int.mul_add]
    _ = sumR M (fun i => sumR N (fun r => L r i * e r) * W' j i) +
        σj * sumR N (fun r => e r * c r) := by
          congr 1
          · calc sumR N (fun r => e r * sumR M (fun i => L r i * W' j i))
                = sumR N (fun r => sumR M (fun i => (L r i * e r) * W' j i)) := by
                    apply sumR_congr_ext; intro r _
                    rw [← sumR_mul_left_ext]
                    apply sumR_congr_ext; intro i _; ac_rfl
              _ = sumR M (fun i => sumR N (fun r => (L r i * e r) * W' j i)) :=
                    sumR_comm_comp N M _
              _ = sumR M (fun i => sumR N (fun r => L r i * e r) * W' j i) := by
                    apply sumR_congr_ext; intro i _
                    rw [← sumR_mul_right_ext]
          · rw [← sumR_mul_left_ext]
            apply sumR_congr_ext; intro r _; ac_rfl

/-- **Theorem C.2b (`mod_p_zero_lifts_to_Z_of_abs_lt_half`) — Modular-to-`ℤ` Exact Zero Lift (`|R| < p / 2`)**:
Whenever `2 * |R| < p` and `R % p = 0` (i.e. `R ≡ 0 (mod p)`), `R = 0` identically over `ℤ`. -/
theorem mod_p_zero_lifts_to_Z_of_abs_lt_half (p : Nat) (R : Int)
    (h2lt : 2 * R.natAbs < p) (hmod0 : R % (p : Int) = 0) : R = 0 := by
  have hp_pos : 0 < p := by omega
  have hdvd : (p : Int) ∣ R := Int.dvd_of_emod_eq_zero hmod0
  exact eq_zero_of_dvd_of_abs_lt p R hp_pos hdvd (by omega) (by omega)

/-- **Theorem C.2c (`bilinear_contraction_zero_count_le`) — Finite Integer-Alphabet Bilinear Contraction Bound (`≤ 2 / |S_leaf|`)**:
For any duplicate-free finite integer challenge subset `S_leaf ⊂ ℤ` (`|S_leaf| ≥ 1`) and any
nonzero `τ × τ` integer matrix `E` (`∃ j1 < τ, ∃ j2 < τ, E j1 j2 ≠ 0`), at most
`2 * |S_leaf|^{2τ - 1}` of `|S_leaf|^{2τ}` pairs `(a, d) ∈ S_leaf^τ × S_leaf^τ` satisfy
`a^T E d = 0` over `ℤ` (`Frac` fraction `≤ 2 / |S_leaf|`). -/
theorem bilinear_contraction_zero_count_le
    (tau : Nat) (S_leaf : List Int) (E : Mat)
    (hNodup : S_leaf.Nodup) (hPos : 1 ≤ S_leaf.length)
    (hNz : ∃ j1, j1 < tau ∧ ∃ j2, j2 < tau ∧ E j1 j2 ≠ 0) :
    countBilinearZero S_leaf tau E ≤ 2 * (S_leaf.length ^ (2 * tau - 1)) ∧
    Frac.ofDiv (countBilinearZero S_leaf tau E) (S_leaf.length ^ (2 * tau)) ≤
      Frac.ofDiv 2 S_leaf.length := by
  obtain ⟨j1, hj1, j2, hj2, hEj12⟩ := hNz
  have htau_pos : 1 ≤ tau := by omega
  let vOf : Vec → Vec := fun a k => sumR tau (fun j => a j * E j k)
  have hqf_eq : ∀ a d : Vec, quadForm tau E a d = ip tau d (vOf a) := by
    intro a d
    unfold quadForm matVec ip vOf
    calc sumR tau (fun j => a j * sumR tau (fun k => E j k * d k))
        = sumR tau (fun j => sumR tau (fun k => d k * (a j * E j k))) := by
            apply sumR_congr_ext; intro j _
            rw [← sumR_mul_left_ext]
            apply sumR_congr_ext; intro k _; ac_rfl
      _ = sumR tau (fun k => sumR tau (fun j => d k * (a j * E j k))) :=
            sumR_comm_comp tau tau _
      _ = sumR tau (fun k => d k * sumR tau (fun j => a j * E j k)) := by
            apply sumR_congr_ext; intro k _; exact sumR_mul_left_ext tau _ _
  have hpoint : ∀ a : Vec,
      countVec S_leaf tau (fun d => decide (quadForm tau E a d = 0)) ≤
        (if decide (vOf a j2 = 0) then 1 else 0) * (S_leaf.length ^ tau) +
        S_leaf.length ^ (tau - 1) := by
    intro a
    have hcongr_d : countVec S_leaf tau (fun d => decide (quadForm tau E a d = 0)) =
        countVec S_leaf tau (fun d => decide (ip tau d (vOf a) = 0)) := by
      unfold countVec
      exact sumOverVec_congr_comp S_leaf tau _ _ (fun d => by simp only [hqf_eq a d])
    rw [hcongr_d]
    by_cases hv0 : vOf a j2 = 0
    · simp only [hv0, decide_true, ↓reduceIte, Nat.one_mul]
      have htot := countVec_le_total_comp S_leaf tau (fun d => decide (ip tau d (vOf a) = 0))
      omega
    · simp only [hv0, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.zero_mul, Nat.zero_add]
      exact countVec_linear_zero_le S_leaf hNodup tau (vOf a) ⟨j2, hj2, hv0⟩
  have hbad_a : countVec S_leaf tau (fun a => decide (vOf a j2 = 0)) ≤
      S_leaf.length ^ (tau - 1) := by
    exact countVec_linear_zero_le S_leaf hNodup tau (fun j => E j j2) ⟨j1, hj1, hEj12⟩
  have hcount_le : countBilinearZero S_leaf tau E ≤ 2 * (S_leaf.length ^ (2 * tau - 1)) := by
    unfold countBilinearZero
    calc sumOverVec S_leaf tau (fun a => countVec S_leaf tau (fun d => decide (quadForm tau E a d = 0)))
        ≤ sumOverVec S_leaf tau (fun a =>
            (if decide (vOf a j2 = 0) then 1 else 0) * (S_leaf.length ^ tau) +
            S_leaf.length ^ (tau - 1)) := sumOverVec_le_comp S_leaf tau _ _ hpoint
      _ = countVec S_leaf tau (fun a => decide (vOf a j2 = 0)) * (S_leaf.length ^ tau) +
          (S_leaf.length ^ (tau - 1)) * (S_leaf.length ^ tau) := by
            rw [sumOverVec_add_comp, sumOverVec_mul_right_comp, sumOverVec_const_comp]; rfl
      _ ≤ (S_leaf.length ^ (tau - 1)) * (S_leaf.length ^ tau) +
          (S_leaf.length ^ (tau - 1)) * (S_leaf.length ^ tau) :=
            Nat.add_le_add_right (Nat.mul_le_mul_right _ hbad_a) _
      _ = 2 * (S_leaf.length ^ (2 * tau - 1)) := by
            rw [← Nat.pow_add]
            have hexp : (tau - 1) + tau = 2 * tau - 1 := by omega
            rw [hexp, ← Nat.two_mul]
  refine ⟨hcount_le, ?_⟩
  have hden_pos1 : 0 < S_leaf.length ^ (2 * tau) := Nat.pow_pos (by omega)
  have hden_pos2 : 0 < S_leaf.length := by omega
  unfold Frac.ofDiv
  simp only [hden_pos1, hden_pos2, ↓reduceDIte, Frac.le_def]
  calc countBilinearZero S_leaf tau E * S_leaf.length
      ≤ (2 * (S_leaf.length ^ (2 * tau - 1))) * S_leaf.length :=
        Nat.mul_le_mul_right _ hcount_le
    _ = 2 * (S_leaf.length ^ (2 * tau - 1) * S_leaf.length) := by ac_rfl
    _ = 2 * (S_leaf.length ^ (2 * tau)) := by
        rw [← Nat.pow_succ]
        have hs : (2 * tau - 1).succ = 2 * tau := by omega
        rw [hs]

/-! ## 3. Full-Rank Zero-Knowledge Masked Gram Soundness & Rank-1 Nullspace Leak Tooth -/

/-- Masked column norm ceiling `B_col^{ZK} = B_col + B_mask`. -/
def bColZk (p : GramParams) (bMask : Int) : Int :=
  bCol p + bMask

/-- Consistency `MSIS` norm ceiling `β_cons^{ZK} = B_col^{ZK} + K · B_alpha · θ + θ_R`. -/
def betaConsZk (p : GramParams) (bMask thetaR : Int) : Int :=
  bColZk p bMask + (p.K : Int) * p.bAlpha * p.theta + thetaR

def AcceptZkV1 (p : GramParams) (bProjMask : Int) (Y YR : Nat → Vec) : Prop :=
  AcceptV1 p Y ∧ ∀ j, j < p.tau → sq p.nProj (YR j) ≤ bProjMask * bProjMask

def AcceptZkV3 (p : GramParams) (bMask : Int) (Z : Nat → Vec) : Prop :=
  ∀ j, j < p.tau → sq p.M (Z j) ≤ bColZk p bMask * bColZk p bMask

def AcceptZkV4 (p : GramParams) (A : Mat) (C CR : Nat → Vec) (Alpha : Mat) (Z : Nat → Vec) : Prop :=
  ∀ k, k < nSis p → ∀ j, j < p.tau →
    ip p.M (A k) (Z j) % (p.q : Int) =
      (sumR p.K (fun a => C a k * Alpha a j) + CR j k) % (p.q : Int)

def AcceptZkV5 (p : GramParams) (J : Mat) (Y YR : Nat → Vec) (Alpha : Mat) (Z : Nat → Vec) : Prop :=
  ∀ r, r < p.nProj → ∀ j, j < p.tau →
    ip p.M (J r) (Z j) % (p.q : Int) =
      (sumR p.K (fun a => Y a r * Alpha a j) + YR j r) % (p.q : Int)

def AcceptZkV6 (p : GramParams) (ell ellR : Vec) (G Alpha : Mat) (Z : Nat → Vec) : Prop :=
  ∀ j, j < p.tau →
    ip p.M ell (Z j) = sumR p.K (fun a => G a a * Alpha a j) + ellR j

def AcceptZkV7 (p : GramParams) (Q G Gcross Gmask Alpha : Mat) (Z : Nat → Vec) : Prop :=
  ∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
    quadForm p.M Q (Z j1) (Z j2) =
      sumR p.K (fun a => sumR p.K (fun b => Alpha a j1 * (G a b * Alpha b j2))) +
      sumR p.K (fun a => Alpha a j1 * Gcross a j2) +
      sumR p.K (fun a => Gcross a j1 * Alpha a j2) +
      Gmask j1 j2

def AcceptZkV1ToV6 (p : GramParams) (spec : PositiveConeSpec p.M) (bMask bProjMask : Int)
    (A J : Mat) (C CR Y YR : Nat → Vec) (ellR : Vec) (G Alpha : Mat) (Z : Nat → Vec) : Prop :=
  AcceptZkV1 p bProjMask Y YR ∧ AcceptV2 p G ∧ AcceptZkV3 p bMask Z ∧
  AcceptZkV4 p A C CR Alpha Z ∧ AcceptZkV5 p J Y YR Alpha Z ∧
  AcceptZkV6 p spec.ell ellR G Alpha Z

def AcceptZkGram (p : GramParams) (spec : PositiveConeSpec p.M) (bMask bProjMask : Int)
    (A J : Mat) (C CR Y YR : Nat → Vec) (ellR : Vec) (G Gcross Gmask Alpha : Mat)
    (Z : Nat → Vec) : Prop :=
  AcceptZkV1ToV6 p spec bMask bProjMask A J C CR Y YR ellR G Alpha Z ∧
  AcceptZkV7 p spec.Q G Gcross Gmask Alpha Z

/-- **Zero-Error Completeness of Full-Rank Zero-Knowledge Masked Gram Folding (`honest_zk_masked_gram_complete`)**:
For any honest witness `W` (`energy(w_a) = 0`, `‖w_a‖_2 ≤ β_0`) and full-rank mask `R`
(`‖R_j‖_2 ≤ bMask`), setting `Z := W Alpha + R`, `G := W^T Q W`, `G_cross := W^T Q R`,
`G_mask := R^T Q R`, and `ellR_j := ℓ^T R_j` deterministically passes `(V1_zk)–(V7_zk)`! -/
theorem honest_zk_masked_gram_complete
    (p : GramParams) (spec : PositiveConeSpec p.M) (bMask bProjMask : Int)
    (A J : Mat) (W R : Nat → Vec) (Alpha : Mat)
    (hq : 0 < p.q) (hBa : 0 ≤ p.bAlpha) (hb0 : 0 ≤ p.beta0) (hbMask : 0 ≤ bMask)
    (hAlpha : AlphaBounded p Alpha)
    (hCone : ∀ a, a < p.K → energy p.M spec (W a) = 0)
    (hNorm : ∀ a, a < p.K → sq p.M (W a) ≤ p.beta0 * p.beta0)
    (hMaskNorm : ∀ j, j < p.tau → sq p.M (R j) ≤ bMask * bMask)
    (hProjW : ∀ a, a < p.K → sq p.nProj (honestProj p J W a) ≤ p.bProj * p.bProj)
    (hProjR : ∀ j, j < p.tau →
      sq p.nProj (fun r => ctrMod p.q (ip p.M (J r) (R j))) ≤ bProjMask * bProjMask) :
    let C := honestCommit p A W
    let CR : Nat → Vec := fun j k => ip p.M (A k) (R j) % (p.q : Int)
    let Y := honestProj p J W
    let YR : Nat → Vec := fun j r => ctrMod p.q (ip p.M (J r) (R j))
    let ellR : Vec := fun j => ip p.M spec.ell (R j)
    let G := honestGram p spec.Q W
    let Gcross : Mat := fun a j => quadForm p.M spec.Q (W a) (R j)
    let Gmask : Mat := fun j1 j2 => quadForm p.M spec.Q (R j1) (R j2)
    let Z : Nat → Vec := fun j i => honestFold p W Alpha j i + R j i
    AcceptZkGram p spec bMask bProjMask A J C CR Y YR ellR G Gcross Gmask Alpha Z := by
  dsimp only
  have hBase := honest_gram_fold_complete p spec A J W Alpha hq hBa hb0 hAlpha hCone hNorm hProjW
  obtain ⟨⟨hV1, hV2, hV3, hV4, hV5, hV6⟩, hV7⟩ := hBase
  have hbCol_nn : 0 ≤ bCol p := Int.mul_nonneg (Int.mul_nonneg hBa (Int.natCast_nonneg p.K)) hb0
  refine ⟨⟨⟨hV1, hProjR⟩, hV2, ?_, ?_, ?_, ?_⟩, ?_⟩
  · -- (V3_zk) Minkowski bound `‖(W Alpha)_j + R_j‖_2 ≤ B_col + bMask`:
    intro j hj
    exact minkowski_le p.M (bCol p) bMask hbCol_nn hbMask
      (honestFold p W Alpha j) (R j) (hV3 j hj) (hMaskNorm j hj)
  · -- (V4_zk) `A (W' + R) ≡ C Alpha + C_R (mod q)`:
    intro k hk j hj
    have hip_add : ip p.M (A k) (fun i => honestFold p W Alpha j i + R j i) =
        ip p.M (A k) (honestFold p W Alpha j) + ip p.M (A k) (R j) := by
      unfold ip; rw [← sumR_add_ext]
      apply sumR_congr_ext; intro i _; dsimp only; rw [Int.mul_add]
    rw [hip_add, Int.add_emod, hV4 k hk j hj]
    conv => rhs; rw [Int.add_emod, Int.emod_emod, ← Int.add_emod]
    rw [← Int.add_emod]
  · -- (V5_zk) `J (W' + R) ≡ Y Alpha + Y_R (mod q)`:
    intro r hr j hj
    have hip_add : ip p.M (J r) (fun i => honestFold p W Alpha j i + R j i) =
        ip p.M (J r) (honestFold p W Alpha j) + ip p.M (J r) (R j) := by
      unfold ip; rw [← sumR_add_ext]
      apply sumR_congr_ext; intro i _; dsimp only; rw [Int.mul_add]
    rw [hip_add, Int.add_emod, hV5 r hr j hj]
    conv => rhs; rw [Int.add_emod, ctrMod_emod_eq p.q _ hq, ← Int.add_emod]
    rw [← Int.add_emod]
  · -- (V6_zk) `ℓ^T (W' + R) = diag(G)^T Alpha + ℓ^T R`:
    intro j hj
    have hip_add : ip p.M spec.ell (fun i => honestFold p W Alpha j i + R j i) =
        ip p.M spec.ell (honestFold p W Alpha j) + ip p.M spec.ell (R j) := by
      unfold ip; rw [← sumR_add_ext]
      apply sumR_congr_ext; intro i _; dsimp only; rw [Int.mul_add]
    rw [hip_add, hV6 j hj]
  · -- (V7_zk) `(W' + R)^T Q (W' + R) = Alpha^T G Alpha + Alpha^T G_cross + G_cross^T Alpha + G_mask`:
    intro j1 hj1 j2 hj2
    let u1 := honestFold p W Alpha j1
    let u2 := honestFold p W Alpha j2
    have hqf_bilin : quadForm p.M spec.Q (fun i => u1 i + R j1 i) (fun i => u2 i + R j2 i) =
        quadForm p.M spec.Q u1 u2 + quadForm p.M spec.Q u1 (R j2) +
        quadForm p.M spec.Q (R j1) u2 + quadForm p.M spec.Q (R j1) (R j2) := by
      unfold quadForm matVec
      have hr : ∀ v : Vec, ∀ r, sumR p.M (fun c => spec.Q r c * (u2 c + R j2 c)) =
          sumR p.M (fun c => spec.Q r c * u2 c) + sumR p.M (fun c => spec.Q r c * R j2 c) := by
        intro _ r; rw [← sumR_add_ext]
        apply sumR_congr_ext; intro c _; rw [Int.mul_add]
      calc sumR p.M (fun r => (u1 r + R j1 r) * sumR p.M (fun c => spec.Q r c * (u2 c + R j2 c)))
          = sumR p.M (fun r =>
              ((u1 r * sumR p.M (fun c => spec.Q r c * u2 c) +
                u1 r * sumR p.M (fun c => spec.Q r c * R j2 c)) +
               R j1 r * sumR p.M (fun c => spec.Q r c * u2 c)) +
              R j1 r * sumR p.M (fun c => spec.Q r c * R j2 c)) := by
              apply sumR_congr_ext; intro r _
              rw [hr u1 r, Int.add_mul, Int.mul_add, Int.mul_add]; omega
        _ = ((sumR p.M (fun r => u1 r * sumR p.M (fun c => spec.Q r c * u2 c)) +
              sumR p.M (fun r => u1 r * sumR p.M (fun c => spec.Q r c * R j2 c))) +
             sumR p.M (fun r => R j1 r * sumR p.M (fun c => spec.Q r c * u2 c))) +
            sumR p.M (fun r => R j1 r * sumR p.M (fun c => spec.Q r c * R j2 c)) := by
              rw [sumR_add_ext, sumR_add_ext, sumR_add_ext]
    have hcross1 : quadForm p.M spec.Q u1 (R j2) =
        sumR p.K (fun a => Alpha a j1 * quadForm p.M spec.Q (W a) (R j2)) := by
      unfold quadForm u1 honestFold
      calc sumR p.M (fun r => sumR p.K (fun a => W a r * Alpha a j1) * matVec p.M spec.Q (R j2) r)
          = sumR p.M (fun r => sumR p.K (fun a => Alpha a j1 * (W a r * matVec p.M spec.Q (R j2) r))) := by
              apply sumR_congr_ext; intro r _
              rw [← sumR_mul_right_ext]
              apply sumR_congr_ext; intro a _; ac_rfl
        _ = sumR p.K (fun a => sumR p.M (fun r => Alpha a j1 * (W a r * matVec p.M spec.Q (R j2) r))) :=
              sumR_comm_comp p.M p.K _
        _ = sumR p.K (fun a => Alpha a j1 * sumR p.M (fun r => W a r * matVec p.M spec.Q (R j2) r)) := by
              apply sumR_congr_ext; intro a _; exact sumR_mul_left_ext p.M _ _
    have hcross2 : quadForm p.M spec.Q (R j1) u2 =
        sumR p.K (fun a => quadForm p.M spec.Q (W a) (R j1) * Alpha a j2) := by
      -- Use symmetry of `spec.Q`: `R_j1^T Q u2 = u2^T Q R_j1`!
      have hsymm_quad : ∀ x y : Vec, quadForm p.M spec.Q x y = quadForm p.M spec.Q y x := by
        intro x y
        unfold quadForm matVec
        calc sumR p.M (fun r => x r * sumR p.M (fun c => spec.Q r c * y c))
            = sumR p.M (fun r => sumR p.M (fun c => y c * (spec.Q c r * x r))) := by
                apply sumR_congr_ext; intro r hr
                rw [← sumR_mul_left_ext]
                apply sumR_congr_ext; intro c hc
                rw [spec.symm r c hr hc]; ac_rfl
          _ = sumR p.M (fun c => sumR p.M (fun r => y c * (spec.Q c r * x r))) :=
                sumR_comm_comp p.M p.M _
          _ = sumR p.M (fun c => y c * sumR p.M (fun r => spec.Q c r * x r)) := by
                apply sumR_congr_ext; intro c _; exact sumR_mul_left_ext p.M _ _
      rw [hsymm_quad (R j1) u2]
      unfold quadForm u2 honestFold
      calc sumR p.M (fun r => sumR p.K (fun a => W a r * Alpha a j2) * matVec p.M spec.Q (R j1) r)
          = sumR p.M (fun r => sumR p.K (fun a => (W a r * matVec p.M spec.Q (R j1) r) * Alpha a j2)) := by
              apply sumR_congr_ext; intro r _
              rw [← sumR_mul_right_ext]
              apply sumR_congr_ext; intro a _; ac_rfl
        _ = sumR p.K (fun a => sumR p.M (fun r => (W a r * matVec p.M spec.Q (R j1) r) * Alpha a j2)) :=
              sumR_comm_comp p.M p.K _
        _ = sumR p.K (fun a => sumR p.M (fun r => W a r * matVec p.M spec.Q (R j1) r) * Alpha a j2) := by
              apply sumR_congr_ext; intro a _; exact sumR_mul_right_ext p.M _ _
    change quadForm p.M spec.Q (fun i => u1 i + R j1 i) (fun i => u2 i + R j2 i) = _
    rw [hqf_bilin, hV7 j1 hj1 j2 hj2, hcross1, hcross2]

/-- Row-rewind witness family for masked `Π_Gram^{ZK}` (sharing pre-`Alpha` `(C, C_R, Y, Y_R, ellR, G)`). -/
structure ZkRowRewindFamily (p : GramParams) (spec : PositiveConeSpec p.M)
    (bMask bProjMask : Int) (A J : Mat) (C CR Y YR : Nat → Vec) (ellR : Vec)
    (G Alpha0 : Mat) (Z0 : Nat → Vec) where
  jStar : Nat → Nat
  Alpha' : Nat → Mat
  Z' : Nat → Nat → Vec
  hjStar : ∀ a, a < p.K → jStar a < p.tau
  hAccept : ∀ a, a < p.K →
    AcceptZkV1ToV6 p spec bMask bProjMask A J C CR Y YR ellR G (Alpha' a) (Z' a)
  hOtherRows : ∀ a, a < p.K → ∀ b, b < p.K → b ≠ a →
    Alpha' a b (jStar a) = Alpha0 b (jStar a)
  hDeltaNe : ∀ a, a < p.K → Alpha' a a (jStar a) - Alpha0 a (jStar a) ≠ 0
  hDeltaBnd : ∀ a, a < p.K →
    -p.deltaMax ≤ Alpha' a a (jStar a) - Alpha0 a (jStar a) ∧
    Alpha' a a (jStar a) - Alpha0 a (jStar a) ≤ p.deltaMax
  hCoprime : ∀ a, a < p.K →
    Nat.gcd (Alpha' a a (jStar a) - Alpha0 a (jStar a)).natAbs p.q = 1
  hShortLift : ∀ a, a < p.K →
    let delta := Alpha' a a (jStar a) - Alpha0 a (jStar a)
    let wBar : Vec := fun i => Z' a (jStar a) i - Z0 (jStar a) i
    sq p.M (extractCenteredLift p.q delta wBar) < p.theta * p.theta

def extractZkWitnessMatrix (p : GramParams) {spec : PositiveConeSpec p.M}
    {bMask bProjMask : Int} {A J : Mat} {C CR Y YR : Nat → Vec} {ellR : Vec}
    {G Alpha0 : Mat} {Z0 : Nat → Vec}
    (rwFam : ZkRowRewindFamily p spec bMask bProjMask A J C CR Y YR ellR G Alpha0 Z0) :
    Nat → Vec :=
  fun a =>
    let jS := rwFam.jStar a
    let delta := rwFam.Alpha' a a jS - Alpha0 a jS
    let wBar : Vec := fun i => rwFam.Z' a jS i - Z0 jS i
    extractCenteredLift p.q delta wBar

/-- **Inhomogeneous Quadratic Root-Count Bound (`countVec_inhomog_quad_symm_nonzero_le`)**:
Adding linear/constant mask-error shifts `(bVec, c0)` to a nonzero symmetric quadratic form
`α^T D α + ⟨bVec, α⟩ + c0 = 0` (`D = D^T ≠ 0`) still admits at most `2 * |S|^{K - 1}` roots in `S^K`! -/
theorem countVec_inhomog_quad_symm_nonzero_le
    (S : List Int) (hNodup : S.Nodup) (hPos : 1 ≤ S.length) (K : Nat)
    (D : Mat) (bVec : Vec) (c0 : Int) (hSymm : IsSymm K D) (hNz : IsNonzeroMat K D) :
    countVec S K (fun α => decide (quadForm K D α α + ip K bVec α + c0 = 0)) ≤
      2 * (S.length ^ (K - 1)) := by
  have hsum_ext1 : ∀ (a : Nat), a < K → ∀ (f : Nat → Int),
      sumR K f = f a + sumR K (fun i => if i = a then 0 else f i) :=
    fun a ha f => sumR_extract_one_comp K a ha f
  by_cases hDiag : ∃ a, a < K ∧ D a a ≠ 0
  · obtain ⟨a, ha, hDaa⟩ := hDiag
    unfold countVec
    apply sumOverVec_fiber_bound_1 S K a ha _ 2
    intro v
    -- Decompose `quadForm K D (updateAt v a x) (updateAt v a x) + ip K bVec (updateAt v a x) + c0`
    -- into `D a a * (x * x) + B1 * x + C0`!
    let B1 : Int := 2 * sumR K (fun i => if i = a then 0 else D a i * v i) + bVec a
    let C0 : Int := sumR K (fun i => if i = a then 0 else v i *
        sumR K (fun j => if j = a then 0 else D i j * v j)) +
        sumR K (fun i => if i = a then 0 else bVec i * v i) + c0
    have hexp : ∀ x : Int,
        quadForm K D (updateAt v a x) (updateAt v a x) + ip K bVec (updateAt v a x) + c0 =
          D a a * (x * x) + B1 * x + C0 := by
      intro x
      let u := updateAt v a x
      have hu_a : u a = x := by simp [u, updateAt]
      have hu_ne : ∀ i, i ≠ a → u i = v i := fun i hne => by simp [u, updateAt, hne]
      have hip_exp : ip K bVec u = bVec a * x + sumR K (fun i => if i = a then 0 else bVec i * v i) := by
        unfold ip
        rw [hsum_ext1 a ha, hu_a]
        congr 1
        apply sumR_congr_ext; intro i _
        by_cases hia : i = a <;> simp [hia, hu_ne]
      have hqf_exp : quadForm K D u u =
          D a a * (x * x) + (2 * sumR K (fun i => if i = a then 0 else D a i * v i)) * x +
          sumR K (fun i => if i = a then 0 else v i *
            sumR K (fun j => if j = a then 0 else D i j * v j)) := by
        unfold quadForm matVec
        rw [hsum_ext1 a ha]
        have hrow_a : u a * sumR K (fun j => D a j * u j) =
            D a a * (x * x) + sumR K (fun j => if j = a then 0 else D a j * v j) * x := by
          rw [hu_a, hsum_ext1 a ha (fun j => D a j * u j), hu_a]
          have hr : sumR K (fun j => if j = a then 0 else D a j * u j) =
              sumR K (fun j => if j = a then 0 else D a j * v j) :=
            sumR_congr_ext K _ _ (fun j _ => by by_cases hja : j = a <;> simp [hja, hu_ne])
          rw [hr, Int.mul_add]; congr 1; ac_rfl; ac_rfl
        have hrest : sumR K (fun i => if i = a then 0 else u i * sumR K (fun j => D i j * u j)) =
            sumR K (fun i => if i = a then 0 else D a i * v i) * x +
            sumR K (fun i => if i = a then 0 else v i *
              sumR K (fun j => if j = a then 0 else D i j * v j)) := by
          calc sumR K (fun i => if i = a then 0 else u i * sumR K (fun j => D i j * u j))
              = sumR K (fun i => (if i = a then 0 else (D a i * v i) * x) +
                  (if i = a then 0 else v i * sumR K (fun j => if j = a then 0 else D i j * v j))) := by
                  apply sumR_congr_ext; intro i hi
                  by_cases hia : i = a
                  · simp [hia]
                  · simp only [hia, ↓reduceIte, hu_ne i hia]
                    rw [hsum_ext1 a ha (fun j => D i j * u j), hu_a, Int.mul_add]
                    congr 1
                    · rw [hSymm i a hi ha]; ac_rfl
                    · congr 1; apply sumR_congr_ext; intro j _
                      by_cases hja : j = a <;> simp [hja, hu_ne]
            _ = sumR K (fun i => if i = a then 0 else D a i * v i) * x +
                sumR K (fun i => if i = a then 0 else v i *
                  sumR K (fun j => if j = a then 0 else D i j * v j)) := by
                  rw [sumR_add_ext]
                  congr 1
                  rw [← sumR_mul_right_ext]
                  apply sumR_congr_ext; intro i _
                  by_cases hia : i = a <;> simp [hia]
        rw [hrow_a, hrest, Int.two_mul, Int.add_mul]
        omega
      dsimp only [B1, C0]
      change quadForm K D u u + ip K bVec u + c0 = _
      rw [hqf_exp, hip_exp, Int.add_mul]
      omega
    have hmap : S.map (fun x => if decide (quadForm K D (updateAt v a x) (updateAt v a x) +
          ip K bVec (updateAt v a x) + c0 = 0) then 1 else 0) =
        S.map (fun x => if decide (D a a * (x * x) + B1 * x + C0 = 0) then 1 else 0) :=
      List.map_congr_left (fun x _ => by rw [hexp x])
    rw [hmap]
    exact quadratic_roots_le_two S hNodup (D a a) B1 C0 hDaa
  · -- Zero-diagonal case: `∀ c < K, D c c = 0`, and `∃ a < K, ∃ b < K, a ≠ b ∧ D a b ≠ 0`:
    obtain ⟨a, ha, b, hb, hDab⟩ := hNz
    have hab : a ≠ b := by
      intro heq; subst heq; exact hDiag ⟨a, ha, hDab⟩
    have hD_diag0 : ∀ c, c < K → D c c = 0 := by
      intro c hc; by_cases hdc : D c c = 0
      · exact hdc
      · exact False.elim (hDiag ⟨c, hc, hdc⟩)
    have hK2 : 2 ≤ K := by omega
    unfold countVec
    calc sumOverVec S K (fun α => if decide (quadForm K D α α + ip K bVec α + c0 = 0) then 1 else 0)
        ≤ (2 * S.length - 1) * (S.length ^ (K - 2)) := by
            apply sumOverVec_fiber_bound_2 S K a b ha hb hab _ (2 * S.length - 1)
            intro v
            -- Extract `a` and `b` (`D a a = 0`, `D b b = 0`, `D b a = D a b`)!
            let U1 : Int := 2 * sumR K (fun j => if j = a ∨ j = b then 0 else D a j * v j) + bVec a
            let V1 : Int := 2 * sumR K (fun j => if j = a ∨ j = b then 0 else D b j * v j) + bVec b
            let W1 : Int := sumR K (fun i => if i = a ∨ i = b then 0 else v i *
                sumR K (fun j => if j = a ∨ j = b then 0 else D i j * v j)) +
                sumR K (fun i => if i = a ∨ i = b then 0 else bVec i * v i) + c0
            have hsum_ext2 : ∀ f : Nat → Int,
                sumR K f = f a + f b + sumR K (fun i => if i = a ∨ i = b then 0 else f i) := by
              intro f
              rw [hsum_ext1 a ha f, hsum_ext1 b hb (fun i => if i = a then 0 else f i)]
              simp only [hab.symm, ↓reduceIte]
              have hr : sumR K (fun i => if i = b then 0 else if i = a then 0 else f i) =
                  sumR K (fun i => if i = a ∨ i = b then 0 else f i) := by
                apply sumR_congr_ext; intro i _
                by_cases hia : i = a <;> by_cases hib : i = b <;> simp [hia, hib]
              rw [hr]; omega
            have hexp2 : ∀ x y : Int,
                let u := updateAt (updateAt v a x) b y
                quadForm K D u u + ip K bVec u + c0 = (2 * D a b * y + U1) * x + (V1 * y + W1) := by
              intro x y
              let u := updateAt (updateAt v a x) b y
              have hua : u a = x := by simp [u, updateAt, hab]
              have hub : u b = y := by simp [u, updateAt]
              have hune : ∀ i, ¬(i = a ∨ i = b) → u i = v i := by
                intro i h; simp only [not_or] at h; simp [u, updateAt, h.1, h.2]
              have hip2 : ip K bVec u = bVec a * x + bVec b * y +
                  sumR K (fun i => if i = a ∨ i = b then 0 else bVec i * v i) := by
                unfold ip; rw [hsum_ext2, hua, hub]
                congr 1; apply sumR_congr_ext; intro i _
                by_cases hiab : i = a ∨ i = b
                · simp [hiab]
                · simp [hiab, hune i hiab]
              have hqf2 : quadForm K D u u =
                  2 * D a b * y * x +
                  (2 * sumR K (fun j => if j = a ∨ j = b then 0 else D a j * v j)) * x +
                  (2 * sumR K (fun j => if j = a ∨ j = b then 0 else D b j * v j)) * y +
                  sumR K (fun i => if i = a ∨ i = b then 0 else v i *
                    sumR K (fun j => if j = a ∨ j = b then 0 else D i j * v j)) := by
                unfold quadForm matVec
                rw [hsum_ext2]
                have hra : u a * sumR K (fun j => D a j * u j) =
                    D a b * y * x +
                    sumR K (fun j => if j = a ∨ j = b then 0 else D a j * v j) * x := by
                  rw [hua, hsum_ext2 (fun j => D a j * u j), hua, hub, hD_diag0 a ha,
                      Int.zero_mul, Int.zero_add]
                  have hr : sumR K (fun j => if j = a ∨ j = b then 0 else D a j * u j) =
                      sumR K (fun j => if j = a ∨ j = b then 0 else D a j * v j) :=
                    sumR_congr_ext K _ _ (fun j _ => by
                      by_cases hj : j = a ∨ j = b <;> simp [hj, hune])
                  rw [hr, Int.mul_add]; congr 1; ac_rfl; ac_rfl
                have hrb : u b * sumR K (fun j => D b j * u j) =
                    D a b * y * x +
                    sumR K (fun j => if j = a ∨ j = b then 0 else D b j * v j) * y := by
                  rw [hub, hsum_ext2 (fun j => D b j * u j), hua, hub, hD_diag0 b hb,
                      Int.zero_mul, Int.add_zero, hSymm b a hb ha]
                  have hr : sumR K (fun j => if j = a ∨ j = b then 0 else D b j * u j) =
                      sumR K (fun j => if j = a ∨ j = b then 0 else D b j * v j) :=
                    sumR_congr_ext K _ _ (fun j _ => by
                      by_cases hj : j = a ∨ j = b <;> simp [hj, hune])
                  rw [hr, Int.mul_add]; congr 1; ac_rfl; ac_rfl
                have hrest : sumR K (fun i => if i = a ∨ i = b then 0 else u i * sumR K (fun j => D i j * u j)) =
                    sumR K (fun j => if j = a ∨ j = b then 0 else D a j * v j) * x +
                    sumR K (fun j => if j = a ∨ j = b then 0 else D b j * v j) * y +
                    sumR K (fun i => if i = a ∨ i = b then 0 else v i *
                      sumR K (fun j => if j = a ∨ j = b then 0 else D i j * v j)) := by
                  calc sumR K (fun i => if i = a ∨ i = b then 0 else u i * sumR K (fun j => D i j * u j))
                      = sumR K (fun i =>
                          ((if i = a ∨ i = b then 0 else (D a i * v i) * x) +
                           (if i = a ∨ i = b then 0 else (D b i * v i) * y)) +
                          (if i = a ∨ i = b then 0 else v i *
                            sumR K (fun j => if j = a ∨ j = b then 0 else D i j * v j))) := by
                          apply sumR_congr_ext; intro i hi
                          by_cases hiab : i = a ∨ i = b
                          · simp [hiab]
                          · simp only [hiab, ↓reduceIte, hune i hiab]
                            rw [hsum_ext2 (fun j => D i j * u j), hua, hub,
                                Int.mul_add, Int.mul_add]
                            congr 1
                            · congr 1
                              · rw [hSymm i a hi ha]; ac_rfl
                              · rw [hSymm i b hi hb]; ac_rfl
                            · congr 1; apply sumR_congr_ext; intro j _
                              by_cases hj : j = a ∨ j = b <;> simp [hj, hune]
                    _ = sumR K (fun j => if j = a ∨ j = b then 0 else D a j * v j) * x +
                        sumR K (fun j => if j = a ∨ j = b then 0 else D b j * v j) * y +
                        sumR K (fun i => if i = a ∨ i = b then 0 else v i *
                          sumR K (fun j => if j = a ∨ j = b then 0 else D i j * v j)) := by
                          rw [sumR_add_ext, sumR_add_ext]
                          congr 1; congr 1
                          · rw [← sumR_mul_right_ext]; apply sumR_congr_ext; intro i _
                            by_cases hiab : i = a ∨ i = b <;> simp [hiab]
                          · rw [← sumR_mul_right_ext]; apply sumR_congr_ext; intro i _
                            by_cases hiab : i = a ∨ i = b <;> simp [hiab]
                rw [hra, hrb, hrest, Int.two_mul (D a b), Int.add_mul, Int.add_mul,
                    Int.two_mul (sumR K (fun j => if j = a ∨ j = b then 0 else D a j * v j)), Int.add_mul,
                    Int.two_mul (sumR K (fun j => if j = a ∨ j = b then 0 else D b j * v j)), Int.add_mul]
                omega
              change quadForm K D u u + ip K bVec u + c0 = _
              dsimp only [U1, V1, W1]
              rw [hqf2, hip2, Int.add_mul, Int.add_mul,
                  Int.add_mul (2 * sumR K (fun j => if j = a ∨ j = b then 0 else D b j * v j)) (bVec b) y]
              omega
            have hmap : S.map (fun x => listSumNat (S.map (fun y =>
                  if decide (quadForm K D (updateAt (updateAt v a x) b y)
                    (updateAt (updateAt v a x) b y) +
                    ip K bVec (updateAt (updateAt v a x) b y) + c0 = 0) then 1 else 0))) =
                S.map (fun x => listSumNat (S.map (fun y =>
                  if decide ((2 * D a b * y + U1) * x + (V1 * y + W1) = 0) then 1 else 0))) :=
              List.map_congr_left (fun x _ => by
                congr 1; exact List.map_congr_left (fun y _ => by rw [hexp2 x y]))
            rw [hmap]
            exact bilinear_roots_le_two_len_sub_one S hNodup hPos (D a b) U1 V1 W1 hDab
      _ ≤ (2 * S.length) * (S.length ^ (K - 2)) :=
            Nat.mul_le_mul_right _ (by omega)
      _ = 2 * (S.length ^ (K - 2) * S.length) := by ac_rfl
      _ = 2 * (S.length ^ (K - 1)) := by
            rw [← Nat.pow_succ]
            have hk : (K - 2).succ = K - 1 := by omega
            rw [hk]

/-- **Theorem C.3a (`zk_masked_gram_sound_or_msis`) — Full-Rank Zero-Knowledge Masked Gram Soundness**:
Row-rewinding `Alpha` cancels `R` (`C_R, Y_R, ellR`) **identically** in `Z'_{:,j*} - Z_{:,j*}`,
denominator-clearing `W^* = [w_0^* | … | w_{K-1}^*]` over `ℤ`! Given pre-`Alpha` reference mask
opening `R^{ref}` of `C_R` (`A R^{ref}_j ≡ C_{R,j} (mod q)` and `‖R^{ref}_j‖_2 < θ_R`):
- **EITHER (i)** `Z ≠ W^* Alpha0 + R^{ref}` over `ℤ`, yielding an explicit `MSIS` collision
  `e_j = Z_j - (W^* Alpha0)_{:,j} - R^{ref}_j` of norm `< betaConsZk p bMask θ_R < q`;
- **OR (ii)** `D := (W^*)^T Q W^* - G` is symmetric and nonzero on `[K] × [K]`, yet the
  pre-`Alpha`-fixed quadratic-affine matrix polynomial
  `Alpha0^T D Alpha0 + Alpha0^T E_cross + E_cross^T Alpha0 + E_mask = 0` vanishes at `Alpha0`;
- **OR (iii)** for **every** `a < K`, `A w_a^* ≡ C_a (mod q)`, `J w_a^* ≡ Y_a (mod q)`,
  `‖w_a^*‖_2 < θ`, and **`energy M spec w_a^* = 0` over `ℤ`**! -/
theorem zk_masked_gram_sound_or_msis
    (p : GramParams) (spec : PositiveConeSpec p.M) (bMask bProjMask thetaR : Int)
    (A J : Mat) (C CR Y YR : Nat → Vec) (ellR : Vec)
    (G Gcross Gmask Alpha0 : Mat) (Z0 Rref : Nat → Vec)
    (hq : 0 < p.q) (hBa : 0 < p.bAlpha) (hBcolZk : 0 ≤ bColZk p bMask)
    (hth : 0 < p.theta) (hthR : 0 < thetaR) (hDmax : 0 < p.deltaMax)
    (hNoWrapZk : p.deltaMax * p.theta + 2 * bColZk p bMask < (p.q : Int))
    (hConsNoWrapZk : betaConsZk p bMask thetaR < (p.q : Int))
    (hAlpha0 : AlphaBounded p Alpha0)
    (hAnchor : AcceptZkGram p spec bMask bProjMask A J C CR Y YR ellR G Gcross Gmask Alpha0 Z0)
    (hRrefCommit : ∀ j, j < p.tau → ∀ k, k < nSis p →
      ip p.M (A k) (Rref j) % (p.q : Int) = CR j k % (p.q : Int))
    (hRrefNorm : ∀ j, j < p.tau → sq p.M (Rref j) < thetaR * thetaR)
    (rwFam : ZkRowRewindFamily p spec bMask bProjMask A J C CR Y YR ellR G Alpha0 Z0) :
    let Wstar := extractZkWitnessMatrix p rwFam
    let Ecross : Mat := fun a j => quadForm p.M spec.Q (Wstar a) (Rref j) - Gcross a j
    let Emask : Mat := fun j1 j2 => quadForm p.M spec.Q (Rref j1) (Rref j2) - Gmask j1 j2
    (∃ j, j < p.tau ∧
      MSISCollisionLt p A (betaConsZk p bMask thetaR)
        (fun i => Z0 j i - (honestFold p Wstar Alpha0 j i + Rref j i))) ∨
    (let D : Mat := fun a b => quadForm p.M spec.Q (Wstar a) (Wstar b) - G a b
     IsSymm p.K D ∧ IsNonzeroMat p.K D ∧
     (∀ j1, j1 < p.tau → ∀ j2, j2 < p.tau →
       sumR p.K (fun a => sumR p.K (fun b => Alpha0 a j1 * (D a b * Alpha0 b j2))) +
       sumR p.K (fun a => Alpha0 a j1 * Ecross a j2) +
       sumR p.K (fun a => Ecross a j1 * Alpha0 a j2) +
       Emask j1 j2 = 0)) ∨
    (∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      (∀ r, r < p.nProj → ip p.M (J r) (Wstar a) % (p.q : Int) = Y a r % (p.q : Int)) ∧
      sq p.M (Wstar a) < p.theta * p.theta ∧
      energy p.M spec (Wstar a) = 0) := by
  dsimp only
  let Wstar := extractZkWitnessMatrix p rwFam
  obtain ⟨⟨_, hGsymm, hV3_0, hV4_0, hV5_0, hV6_0⟩, hV7_0⟩ := hAnchor
  -- Step 1: Row-rewind difference `wBar_a = Z' a j* - Z0 j*` cancels `CR`, `YR`, and `ellR` IDENTICALLY,
  -- allowing `denominator_clear_over_Z` (via `pZk` with `bCol pZk = bColZk p bMask`) to clear `δ_a`!
  let pZk : GramParams := { p with bAlpha := 1, K := 1, beta0 := bColZk p bMask }
  have hbCol_pZk : bCol pZk = bColZk p bMask := by
    unfold bCol; dsimp only [pZk]; simp
  have hRowClear : ∀ a, a < p.K →
      (∀ k, k < nSis p → ip p.M (A k) (Wstar a) % (p.q : Int) = C a k % (p.q : Int)) ∧
      (∀ r, r < p.nProj → ip p.M (J r) (Wstar a) % (p.q : Int) = Y a r % (p.q : Int)) ∧
      ip p.M spec.ell (Wstar a) = G a a := by
    intro a ha
    let jS := rwFam.jStar a
    have hjS : jS < p.tau := rwFam.hjStar a ha
    let delta := rwFam.Alpha' a a jS - Alpha0 a jS
    let wBar : Vec := fun i => rwFam.Z' a jS i - Z0 jS i
    obtain ⟨_, _, hV3_a, hV4_a, hV5_a, hV6_a⟩ := rwFam.hAccept a ha
    -- Sum difference helper canceling `b ≠ a`:
    have hsum_diff : ∀ f : Nat → Int,
        sumR p.K (fun b => f b * rwFam.Alpha' a b jS) - sumR p.K (fun b => f b * Alpha0 b jS) =
          delta * f a := by
      intro f
      rw [← sumR_sub_ext]
      have hterm : sumR p.K (fun b => f b * rwFam.Alpha' a b jS - f b * Alpha0 b jS) =
          sumR p.K (fun b => if b = a then delta * f a else 0) := by
        apply sumR_congr_ext; intro b hb
        by_cases hba : b = a
        · subst hba; dsimp only [delta]; simp only [↓reduceIte]; rw [Int.sub_mul, Int.mul_comm, Int.mul_comm (Alpha0 b jS)]
        · simp only [hba, ↓reduceIte]
          have hoth := rwFam.hOtherRows a ha b hb hba
          change f b * rwFam.Alpha' a b (rwFam.jStar a) - f b * Alpha0 b (rwFam.jStar a) = 0
          rw [hoth]; omega
      rw [hterm, sumR_extract_one_comp p.K a ha]
      simp only [↓reduceIte]
      have hz : sumR p.K (fun i => if i = a then 0 else if i = a then delta * f a else 0) = 0 :=
        sumR_eq_zero_of_forall_zero p.K _ (fun i _ => by by_cases h : i = a <;> simp [h])
      rw [hz, Int.add_zero]
    -- `CR` cancels identically in `(V4_zk)`:
    have hAw : ∀ k, k < nSis pZk → ip pZk.M (A k) wBar % (pZk.q : Int) = (delta * C a k) % (pZk.q : Int) := by
      intro k hk
      have hk' : k < nSis p := hk
      have hip_sub : ip p.M (A k) wBar = ip p.M (A k) (rwFam.Z' a jS) - ip p.M (A k) (Z0 jS) := by
        unfold ip; rw [← sumR_sub_ext]; apply sumR_congr_ext; intro i _; dsimp only [wBar]; rw [Int.mul_sub]
      change ip p.M (A k) wBar % (p.q : Int) = (delta * C a k) % (p.q : Int)
      rw [hip_sub, Int.sub_emod, hV4_a k hk' jS hjS, hV4_0 k hk' jS hjS, ← Int.sub_emod]
      have hcancel : (sumR p.K (fun b => C b k * rwFam.Alpha' a b jS) + CR jS k) -
          (sumR p.K (fun b => C b k * Alpha0 b jS) + CR jS k) =
          sumR p.K (fun b => C b k * rwFam.Alpha' a b jS) - sumR p.K (fun b => C b k * Alpha0 b jS) := by
        omega
      rw [hcancel, hsum_diff (fun b => C b k)]
    -- `YR` cancels identically in `(V5_zk)`:
    have hJw : ∀ r, r < pZk.nProj → ip pZk.M (J r) wBar % (pZk.q : Int) = (delta * Y a r) % (pZk.q : Int) := by
      intro r hr
      have hip_sub : ip p.M (J r) wBar = ip p.M (J r) (rwFam.Z' a jS) - ip p.M (J r) (Z0 jS) := by
        unfold ip; rw [← sumR_sub_ext]; apply sumR_congr_ext; intro i _; dsimp only [wBar]; rw [Int.mul_sub]
      change ip p.M (J r) wBar % (p.q : Int) = (delta * Y a r) % (p.q : Int)
      rw [hip_sub, Int.sub_emod, hV5_a r hr jS hjS, hV5_0 r hr jS hjS, ← Int.sub_emod]
      have hcancel : (sumR p.K (fun b => Y b r * rwFam.Alpha' a b jS) + YR jS r) -
          (sumR p.K (fun b => Y b r * Alpha0 b jS) + YR jS r) =
          sumR p.K (fun b => Y b r * rwFam.Alpha' a b jS) - sumR p.K (fun b => Y b r * Alpha0 b jS) := by
        omega
      rw [hcancel, hsum_diff (fun b => Y b r)]
    -- `ellR` cancels identically in `(V6_zk)`:
    have hLin : ip pZk.M spec.ell wBar = delta * G a a := by
      have hip_sub : ip p.M spec.ell wBar = ip p.M spec.ell (rwFam.Z' a jS) - ip p.M spec.ell (Z0 jS) := by
        unfold ip; rw [← sumR_sub_ext]; apply sumR_congr_ext; intro i _; dsimp only [wBar]; rw [Int.mul_sub]
      change ip p.M spec.ell wBar = delta * G a a
      rw [hip_sub, hV6_a jS hjS, hV6_0 jS hjS]
      have hcancel : (sumR p.K (fun b => G b b * rwFam.Alpha' a b jS) + ellR jS) -
          (sumR p.K (fun b => G b b * Alpha0 b jS) + ellR jS) =
          sumR p.K (fun b => G b b * rwFam.Alpha' a b jS) - sumR p.K (fun b => G b b * Alpha0 b jS) := by
        omega
      rw [hcancel, hsum_diff (fun b => G b b)]
    -- `‖wBar‖_2 ≤ 2 * bColZk p bMask`:
    have hwBarNorm : sq pZk.M wBar ≤ (2 * bCol pZk) * (2 * bCol pZk) := by
      rw [hbCol_pZk]
      have hm := minkowski_le p.M (bColZk p bMask) (bColZk p bMask) hBcolZk hBcolZk
        (rwFam.Z' a jS) (fun i => -Z0 jS i) (hV3_a jS hjS) (by rw [sq_neg]; exact hV3_0 jS hjS)
      have h2 : bColZk p bMask + bColZk p bMask = 2 * bColZk p bMask := by rw [Int.two_mul]
      rw [h2] at hm
      exact hm
    have hclear := denominator_clear_over_Z pZk spec.ell A J (C a) (Y a) (G a a) delta wBar
      hq (by rw [hbCol_pZk]; exact hBcolZk) hth hDmax (rwFam.hDeltaNe a ha) (rwFam.hDeltaBnd a ha)
      (rwFam.hCoprime a ha) (by rw [hbCol_pZk]; exact hNoWrapZk) hAw hJw hLin hwBarNorm
      (rwFam.hShortLift a ha)
    exact ⟨hclear.1, hclear.2.1, hclear.2.2.2⟩
  -- Step 2: Check whether `Z0 = Wstar * Alpha0 + Rref` on `[0, tau) × [0, M)`!
  by_cases hCons : ∀ j, j < p.tau → ∀ i, i < p.M →
      Z0 j i = honestFold p Wstar Alpha0 j i + Rref j i
  · -- `Z0 = Wstar * Alpha0 + Rref` holds identically over `ℤ`!
    right
    let D : Mat := fun a b => quadForm p.M spec.Q (Wstar a) (Wstar b) - G a b
    let Ecross : Mat := fun a j => quadForm p.M spec.Q (Wstar a) (Rref j) - Gcross a j
    let Emask : Mat := fun j1 j2 => quadForm p.M spec.Q (Rref j1) (Rref j2) - Gmask j1 j2
    have hDsymm : IsSymm p.K D := by
      intro a b ha hb
      dsimp only [D]
      have hQsymm : quadForm p.M spec.Q (Wstar a) (Wstar b) = quadForm p.M spec.Q (Wstar b) (Wstar a) := by
        unfold quadForm matVec
        calc sumR p.M (fun r => Wstar a r * sumR p.M (fun c => spec.Q r c * Wstar b c))
            = sumR p.M (fun r => sumR p.M (fun c => Wstar b c * (spec.Q c r * Wstar a r))) := by
                apply sumR_congr_ext; intro r hr
                rw [← sumR_mul_left_ext]
                apply sumR_congr_ext; intro c hc
                rw [spec.symm r c hr hc]; ac_rfl
          _ = sumR p.M (fun c => sumR p.M (fun r => Wstar b c * (spec.Q c r * Wstar a r))) :=
                sumR_comm_comp p.M p.M _
          _ = sumR p.M (fun c => Wstar b c * sumR p.M (fun r => spec.Q c r * Wstar a r)) := by
                apply sumR_congr_ext; intro c _; exact sumR_mul_left_ext p.M _ _
      rw [hQsymm, hGsymm a b ha hb]
    by_cases hDnz : IsNonzeroMat p.K D
    · left
      refine ⟨hDsymm, hDnz, ?_⟩
      intro j1 hj1 j2 hj2
      -- Expand `quadForm p.M spec.Q (Z0 j1) (Z0 j2)` using `Z0 = honestFold Wstar Alpha0 + Rref`:
      have hqf_eq : quadForm p.M spec.Q (Z0 j1) (Z0 j2) =
          quadForm p.M spec.Q (fun i => honestFold p Wstar Alpha0 j1 i + Rref j1 i)
                              (fun i => honestFold p Wstar Alpha0 j2 i + Rref j2 i) := by
        unfold quadForm matVec
        apply sumR_congr_ext; intro r hr
        rw [hCons j1 hj1 r hr]
        congr 1; apply sumR_congr_ext; intro c hc
        rw [hCons j2 hj2 c hc]
      -- Expand bilinearly just as in completeness:
      let u1 := honestFold p Wstar Alpha0 j1
      let u2 := honestFold p Wstar Alpha0 j2
      have hbilin : quadForm p.M spec.Q (fun i => u1 i + Rref j1 i) (fun i => u2 i + Rref j2 i) =
          sumR p.K (fun a => sumR p.K (fun b =>
            Alpha0 a j1 * (quadForm p.M spec.Q (Wstar a) (Wstar b) * Alpha0 b j2))) +
          sumR p.K (fun a => Alpha0 a j1 * quadForm p.M spec.Q (Wstar a) (Rref j2)) +
          sumR p.K (fun a => quadForm p.M spec.Q (Wstar a) (Rref j1) * Alpha0 a j2) +
          quadForm p.M spec.Q (Rref j1) (Rref j2) := by
        have hsplit : quadForm p.M spec.Q (fun i => u1 i + Rref j1 i) (fun i => u2 i + Rref j2 i) =
            quadForm p.M spec.Q u1 u2 + quadForm p.M spec.Q u1 (Rref j2) +
            quadForm p.M spec.Q (Rref j1) u2 + quadForm p.M spec.Q (Rref j1) (Rref j2) := by
          unfold quadForm matVec
          calc sumR p.M (fun r => (u1 r + Rref j1 r) * sumR p.M (fun c => spec.Q r c * (u2 c + Rref j2 c)))
              = sumR p.M (fun r =>
                  ((u1 r * sumR p.M (fun c => spec.Q r c * u2 c) +
                    u1 r * sumR p.M (fun c => spec.Q r c * Rref j2 c)) +
                   Rref j1 r * sumR p.M (fun c => spec.Q r c * u2 c)) +
                  Rref j1 r * sumR p.M (fun c => spec.Q r c * Rref j2 c)) := by
                  apply sumR_congr_ext; intro r _
                  have hr : sumR p.M (fun c => spec.Q r c * (u2 c + Rref j2 c)) =
                      sumR p.M (fun c => spec.Q r c * u2 c) + sumR p.M (fun c => spec.Q r c * Rref j2 c) := by
                    rw [← sumR_add_ext]; apply sumR_congr_ext; intro c _; rw [Int.mul_add]
                  rw [hr, Int.add_mul, Int.mul_add, Int.mul_add]; omega
            _ = _ := by rw [sumR_add_ext, sumR_add_ext, sumR_add_ext]
        have hu1u2 : quadForm p.M spec.Q u1 u2 =
            sumR p.K (fun a => sumR p.K (fun b =>
              Alpha0 a j1 * (quadForm p.M spec.Q (Wstar a) (Wstar b) * Alpha0 b j2))) :=
          quadForm_honestFold p.M p.K spec.Q Wstar Alpha0 j1 j2
        have hc1 : quadForm p.M spec.Q u1 (Rref j2) =
            sumR p.K (fun a => Alpha0 a j1 * quadForm p.M spec.Q (Wstar a) (Rref j2)) := by
          unfold quadForm u1 honestFold
          calc sumR p.M (fun r => sumR p.K (fun a => Wstar a r * Alpha0 a j1) * matVec p.M spec.Q (Rref j2) r)
              = sumR p.M (fun r => sumR p.K (fun a => Alpha0 a j1 * (Wstar a r * matVec p.M spec.Q (Rref j2) r))) := by
                  apply sumR_congr_ext; intro r _; rw [← sumR_mul_right_ext]
                  apply sumR_congr_ext; intro a _; ac_rfl
            _ = sumR p.K (fun a => sumR p.M (fun r => Alpha0 a j1 * (Wstar a r * matVec p.M spec.Q (Rref j2) r))) :=
                  sumR_comm_comp p.M p.K _
            _ = sumR p.K (fun a => Alpha0 a j1 * sumR p.M (fun r => Wstar a r * matVec p.M spec.Q (Rref j2) r)) := by
                  apply sumR_congr_ext; intro a _; exact sumR_mul_left_ext p.M _ _
        have hc2 : quadForm p.M spec.Q (Rref j1) u2 =
            sumR p.K (fun a => quadForm p.M spec.Q (Wstar a) (Rref j1) * Alpha0 a j2) := by
          have hsymm_q : quadForm p.M spec.Q (Rref j1) u2 = quadForm p.M spec.Q u2 (Rref j1) := by
            unfold quadForm matVec
            calc sumR p.M (fun r => Rref j1 r * sumR p.M (fun c => spec.Q r c * u2 c))
                = sumR p.M (fun r => sumR p.M (fun c => u2 c * (spec.Q c r * Rref j1 r))) := by
                    apply sumR_congr_ext; intro r hr; rw [← sumR_mul_left_ext]
                    apply sumR_congr_ext; intro c hc; rw [spec.symm r c hr hc]; ac_rfl
              _ = sumR p.M (fun c => sumR p.M (fun r => u2 c * (spec.Q c r * Rref j1 r))) :=
                    sumR_comm_comp p.M p.M _
              _ = sumR p.M (fun c => u2 c * sumR p.M (fun r => spec.Q c r * Rref j1 r)) := by
                    apply sumR_congr_ext; intro c _; exact sumR_mul_left_ext p.M _ _
          rw [hsymm_q]
          unfold quadForm u2 honestFold
          calc sumR p.M (fun r => sumR p.K (fun a => Wstar a r * Alpha0 a j2) * matVec p.M spec.Q (Rref j1) r)
              = sumR p.M (fun r => sumR p.K (fun a => (Wstar a r * matVec p.M spec.Q (Rref j1) r) * Alpha0 a j2)) := by
                  apply sumR_congr_ext; intro r _; rw [← sumR_mul_right_ext]
                  apply sumR_congr_ext; intro a _; ac_rfl
            _ = sumR p.K (fun a => sumR p.M (fun r => (Wstar a r * matVec p.M spec.Q (Rref j1) r) * Alpha0 a j2)) :=
                  sumR_comm_comp p.M p.K _
            _ = sumR p.K (fun a => sumR p.M (fun r => Wstar a r * matVec p.M spec.Q (Rref j1) r) * Alpha0 a j2) := by
                  apply sumR_congr_ext; intro a _; exact sumR_mul_right_ext p.M _ _
        rw [hsplit, hu1u2, hc1, hc2]
      have hv7 := hV7_0 j1 hj1 j2 hj2
      rw [hqf_eq, hbilin] at hv7
      -- Subtract RHS of `hv7` from LHS of `hv7`!
      have hd1 : sumR p.K (fun a => sumR p.K (fun b => Alpha0 a j1 * (D a b * Alpha0 b j2))) =
          sumR p.K (fun a => sumR p.K (fun b =>
            Alpha0 a j1 * (quadForm p.M spec.Q (Wstar a) (Wstar b) * Alpha0 b j2))) -
          sumR p.K (fun a => sumR p.K (fun b => Alpha0 a j1 * (G a b * Alpha0 b j2))) := by
        rw [← sumR_sub_ext]; apply sumR_congr_ext; intro a _
        rw [← sumR_sub_ext]; apply sumR_congr_ext; intro b _
        dsimp only [D]; rw [Int.sub_mul, Int.mul_sub]
      have hd2 : sumR p.K (fun a => Alpha0 a j1 * Ecross a j2) =
          sumR p.K (fun a => Alpha0 a j1 * quadForm p.M spec.Q (Wstar a) (Rref j2)) -
          sumR p.K (fun a => Alpha0 a j1 * Gcross a j2) := by
        rw [← sumR_sub_ext]; apply sumR_congr_ext; intro a _; dsimp only [Ecross]; rw [Int.mul_sub]
      have hd3 : sumR p.K (fun a => Ecross a j1 * Alpha0 a j2) =
          sumR p.K (fun a => quadForm p.M spec.Q (Wstar a) (Rref j1) * Alpha0 a j2) -
          sumR p.K (fun a => Gcross a j1 * Alpha0 a j2) := by
        rw [← sumR_sub_ext]; apply sumR_congr_ext; intro a _; dsimp only [Ecross]; rw [Int.sub_mul]
      rw [hd1, hd2, hd3]
      change _ + (quadForm p.M spec.Q (Rref j1) (Rref j2) - Gmask j1 j2) = 0
      omega
    · -- `D = 0` on `[K] × [K]`! Then `(Wstar a)^T Q (Wstar a) = G a a = ℓ^T (Wstar a)`, so `energy = 0`!
      right
      intro a ha
      obtain ⟨hA_a, hJ_a, hLin_a⟩ := hRowClear a ha
      have hDaa0 : quadForm p.M spec.Q (Wstar a) (Wstar a) - G a a = 0 := by
        by_cases h : quadForm p.M spec.Q (Wstar a) (Wstar a) - G a a = 0
        · exact h
        · exact False.elim (hDnz ⟨a, ha, a, ha, h⟩)
      refine ⟨hA_a, hJ_a, rwFam.hShortLift a ha, ?_⟩
      unfold energy
      rw [hLin_a]
      omega
  · -- Branch (i): `∃ j < tau, ∃ i < M, Z0 j i ≠ honestFold Wstar Alpha0 j i + Rref j i` -> MSIS collision!
    left
    have hex : ∃ j, j < p.tau ∧ ∃ i, i < p.M ∧
        Z0 j i ≠ honestFold p Wstar Alpha0 j i + Rref j i := by
      by_cases h : ∃ j, j < p.tau ∧ ∃ i, i < p.M ∧
          Z0 j i ≠ honestFold p Wstar Alpha0 j i + Rref j i
      · exact h
      · exfalso; apply hCons; intro j hj i hi
        by_cases heq : Z0 j i = honestFold p Wstar Alpha0 j i + Rref j i
        · exact heq
        · exact False.elim (h ⟨j, hj, i, hi, heq⟩)
    obtain ⟨j, hj, i0, hi0, hne⟩ := hex
    let ej : Vec := fun i => Z0 j i - (honestFold p Wstar Alpha0 j i + Rref j i)
    -- Bound `‖ej‖_2 < bColZk p bMask + K * B_alpha * θ + θ_R = betaConsZk p bMask thetaR`:
    have hsum_lt : sq p.M (fun i => honestFold p Wstar Alpha0 j i + Rref j i) <
        ((p.K : Int) * p.bAlpha * p.theta + thetaR) * ((p.K : Int) * p.bAlpha * p.theta + thetaR) := by
      by_cases hK0 : p.K = 0
      · have hfold0 : ∀ i, honestFold p Wstar Alpha0 j i = 0 := by
          intro i; unfold honestFold; rw [hK0]; rfl
        have hsq_eq : sq p.M (fun i => honestFold p Wstar Alpha0 j i + Rref j i) = sq p.M (Rref j) := by
          unfold sq; apply sumR_congr_ext; intro i _; dsimp only; rw [hfold0 i, Int.zero_add]
        rw [hsq_eq, hK0]
        simp only [Int.natCast_zero, Int.zero_mul, Int.zero_add]
        exact hRrefNorm j hj
      · have hfold_lt : sq p.M (honestFold p Wstar Alpha0 j) <
            ((p.K : Int) * p.bAlpha * p.theta) * ((p.K : Int) * p.bAlpha * p.theta) :=
          minkowski_combine_lt p.M p.bAlpha p.theta hBa hth p.K (by omega)
            (fun a => Alpha0 a j) Wstar
            (fun a ha => hAlpha0 a ha j hj)
            (fun a ha => rwFam.hShortLift a ha)
        have hKB_pos : 0 < (p.K : Int) * p.bAlpha * p.theta :=
          Int.mul_pos (Int.mul_pos (by omega) hBa) hth
        exact minkowski_lt_right p.M ((p.K : Int) * p.bAlpha * p.theta) thetaR
          (Int.le_of_lt hKB_pos) hthR
          (honestFold p Wstar Alpha0 j) (Rref j)
          (Int.le_of_lt hfold_lt) (hRrefNorm j hj)
    have hej_lt : sq p.M ej < betaConsZk p bMask thetaR * betaConsZk p bMask thetaR := by
      have hKBth_pos : 0 < (p.K : Int) * p.bAlpha * p.theta + thetaR := by
        have h1 : 0 ≤ (p.K : Int) * p.bAlpha * p.theta :=
          Int.mul_nonneg (Int.mul_nonneg (Int.natCast_nonneg p.K) (Int.le_of_lt hBa)) (Int.le_of_lt hth)
        omega
      have hm := minkowski_lt_right p.M (bColZk p bMask) ((p.K : Int) * p.bAlpha * p.theta + thetaR)
        hBcolZk hKBth_pos (Z0 j) (fun i => -(honestFold p Wstar Alpha0 j i + Rref j i))
        (hV3_0 j hj) (by rw [sq_neg]; exact hsum_lt)
      have heq_b : bColZk p bMask + ((p.K : Int) * p.bAlpha * p.theta + thetaR) =
          betaConsZk p bMask thetaR := by unfold betaConsZk; omega
      rw [heq_b] at hm
      exact hm
    have hbCons_pos : 0 < betaConsZk p bMask thetaR := by
      have h1 : 0 ≤ (p.K : Int) * p.bAlpha * p.theta :=
        Int.mul_nonneg (Int.mul_nonneg (Int.natCast_nonneg p.K) (Int.le_of_lt hBa)) (Int.le_of_lt hth)
      unfold betaConsZk; omega
    refine ⟨j, hj, ⟨i0, hi0, ?_⟩, ?_, hej_lt⟩
    · -- `¬ (q ∣ ej i0)` because `ej i0 ≠ 0` and `|ej i0| < betaConsZk < q`!
      intro hdvd
      have hcsq : ej i0 * ej i0 < betaConsZk p bMask thetaR * betaConsZk p bMask thetaR :=
        Int.lt_of_le_of_lt (coord_sq_le_sq p.M ej i0 hi0) hej_lt
      obtain ⟨hlo, hhi⟩ := abs_lt_of_sq_lt (ej i0) (betaConsZk p bMask thetaR) hbCons_pos hcsq
      have hej0 : ej i0 = 0 :=
        eq_zero_of_dvd_of_abs_lt p.q (ej i0) hq hdvd (by omega) (by omega)
      exact hne (by dsimp only [ej] at hej0; omega)
    · -- `A ej ≡ 0 (mod q)`:
      intro k hk
      have hip_ej : ip p.M (A k) ej =
          ip p.M (A k) (Z0 j) -
          (sumR p.K (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) + ip p.M (A k) (Rref j)) := by
        have h1 : ip p.M (A k) ej =
            ip p.M (A k) (Z0 j) - (ip p.M (A k) (honestFold p Wstar Alpha0 j) + ip p.M (A k) (Rref j)) := by
          unfold ip; rw [← sumR_add_ext, ← sumR_sub_ext]
          apply sumR_congr_ext; intro i _; dsimp only [ej]; rw [Int.mul_sub, Int.mul_add]
        have h2 : ip p.M (A k) (honestFold p Wstar Alpha0 j) =
            sumR p.K (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) := by
          unfold ip honestFold
          calc sumR p.M (fun i => A k i * sumR p.K (fun a => Wstar a i * Alpha0 a j))
              = sumR p.M (fun i => sumR p.K (fun a => (A k i * Wstar a i) * Alpha0 a j)) := by
                  apply sumR_congr_ext; intro i _; rw [← sumR_mul_left_ext]
                  apply sumR_congr_ext; intro a _; ac_rfl
            _ = sumR p.K (fun a => sumR p.M (fun i => (A k i * Wstar a i) * Alpha0 a j)) :=
                  sumR_comm_comp p.M p.K _
            _ = sumR p.K (fun a => sumR p.M (fun i => A k i * Wstar a i) * Alpha0 a j) := by
                  apply sumR_congr_ext; intro a _; exact sumR_mul_right_ext p.M _ _
        rw [h1, h2]
      have hsum_mod : sumR p.K (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) % (p.q : Int) =
          sumR p.K (fun a => C a k * Alpha0 a j) % (p.q : Int) := by
        have haux : ∀ n, n ≤ p.K →
            sumR n (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) % (p.q : Int) =
            sumR n (fun a => C a k * Alpha0 a j) % (p.q : Int) := by
          intro n hn
          induction n with
          | zero => rfl
          | succ n ihn =>
            simp only [sumR]
            rw [Int.add_emod, ihn (by omega)]
            have hterm : (ip p.M (A k) (Wstar n) * Alpha0 n j) % (p.q : Int) =
                (C n k * Alpha0 n j) % (p.q : Int) := by
              rw [Int.mul_emod, (hRowClear n (by omega)).1 k hk, ← Int.mul_emod]
            rw [hterm, ← Int.add_emod]
        exact haux p.K (Nat.le_refl _)
      rw [hip_ej, Int.sub_emod, hV4_0 k hk j hj]
      have hrhs_mod : (sumR p.K (fun a => ip p.M (A k) (Wstar a) * Alpha0 a j) +
          ip p.M (A k) (Rref j)) % (p.q : Int) =
          (sumR p.K (fun a => C a k * Alpha0 a j) + CR j k) % (p.q : Int) := by
        rw [Int.add_emod, hsum_mod, hRrefCommit j hj k hk, ← Int.add_emod]
      rw [hrhs_mod, Int.sub_self, Int.zero_emod]

/-- **Perfect Modular Additive Hiding & Flat Integer Drowning Plateau (`zk_full_rank_additive_hiding`)**:
1. Over `[0, B_mod)^{M × τ}` (`B_mod ≥ 1`), `R ↦ (W Alpha + R) mod B_mod` is a strict bijection with
   witness-independent inverse `Z ↦ (Z - W Alpha) mod B_mod`.
2. Over bounded integer boxes `R ∈ [-B_R, B_R]^{M × τ}` with `|(W Alpha)_{i,j}| ≤ B_sig ≤ B_R`,
   every interior response `Z ∈ [-(B_R - B_sig), B_R - B_sig]^{M × τ}` has a **unique valid mask
   preimage `R = Z - W Alpha ∈ [-B_R, B_R]^{M × τ}` for EVERY witness `W`**, guaranteeing flat
   witness-independent rejection-sampled density! -/
theorem zk_full_rank_additive_hiding
    (M K tau Bmod : Nat) (_hBmod : 1 ≤ Bmod) (BR Bsig : Int)
    (W : Nat → Vec) (Alpha : Mat) :
    let WAlpha : Nat → Vec := fun j i => sumR K (fun a => W a i * Alpha a j)
    -- (1) Exact modular two-sided bijection on `[0, B_mod)`:
    ((∀ R : Nat → Vec, (∀ j, j < tau → ∀ i, i < M → 0 ≤ R j i ∧ R j i < (Bmod : Int)) →
        ∀ j, j < tau → ∀ i, i < M →
          (((WAlpha j i + R j i) % (Bmod : Int)) - WAlpha j i) % (Bmod : Int) = R j i) ∧
     (∀ Z : Nat → Vec, (∀ j, j < tau → ∀ i, i < M → 0 ≤ Z j i ∧ Z j i < (Bmod : Int)) →
        ∀ j, j < tau → ∀ i, i < M →
          (WAlpha j i + ((Z j i - WAlpha j i) % (Bmod : Int))) % (Bmod : Int) = Z j i)) ∧
    -- (2) Flat witness-independent interior integer plateau `[-(B_R - B_sig), B_R - B_sig]`:
    ((∀ j, j < tau → ∀ i, i < M → -Bsig ≤ WAlpha j i ∧ WAlpha j i ≤ Bsig) →
     (∀ Z : Nat → Vec,
        (∀ j, j < tau → ∀ i, i < M → -(BR - Bsig) ≤ Z j i ∧ Z j i ≤ BR - Bsig) →
        ∃ R : Nat → Vec,
          (∀ j, j < tau → ∀ i, i < M → -BR ≤ R j i ∧ R j i ≤ BR ∧ WAlpha j i + R j i = Z j i) ∧
          (∀ R' : Nat → Vec, (∀ j, j < tau → ∀ i, i < M → WAlpha j i + R' j i = Z j i) →
            ∀ j, j < tau → ∀ i, i < M → R' j i = R j i))) := by
  dsimp only
  let WAlpha : Nat → Vec := fun j i => sumR K (fun a => W a i * Alpha a j)
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · intro R hR j hj i hi
    obtain ⟨h0, hlt⟩ := hR j hj i hi
    conv => lhs; rw [Int.sub_emod, Int.emod_emod, ← Int.sub_emod]
    have hcancel : WAlpha j i + R j i - WAlpha j i = R j i := by omega
    rw [hcancel]
    exact Int.emod_eq_of_lt h0 hlt
  · intro Z hZ j hj i hi
    obtain ⟨h0, hlt⟩ := hZ j hj i hi
    conv => lhs; rw [Int.add_emod, Int.emod_emod, ← Int.add_emod]
    have hcancel : WAlpha j i + (Z j i - WAlpha j i) = Z j i := by omega
    rw [hcancel]
    exact Int.emod_eq_of_lt h0 hlt
  · intro hSig Z hZ
    refine ⟨fun j i => Z j i - WAlpha j i, ?_, ?_⟩
    · intro j hj i hi
      dsimp only [WAlpha]
      obtain ⟨hs1, hs2⟩ := hSig j hj i hi
      obtain ⟨hz1, hz2⟩ := hZ j hj i hi
      refine ⟨by omega, by omega, by omega⟩
    · intro R' hR' j hj i hi
      dsimp only [WAlpha]
      have h := hR' j hj i hi
      omega

/-- **Tooth 5 (`tooth5_rank1_blinding_nullspace_leak`) — Rank-1 Blinding Leaks Unmasked Secrets at `τ ≥ 2`**:
If a prover blinds only a single rank-1 witness slot `w_0` (`Z = w_0 α_0^T + ∑_{0 ≤ b < K-1} W_pay(b) α_{b+1}^T`)
instead of adding a full-rank `M × τ` mask `R`:
1. At `τ ≥ 2`, the explicit vector `v = [α_{0,1}, -α_{0,0}, 0, …] ∈ ℤ^τ` is **nonzero** whenever
   `(α_{0,0} ≠ 0 ∨ α_{0,1} ≠ 0)` and satisfies **`α_0^T v = 0`** (`v ∈ ker(α_0^T)`).
2. Post-multiplying `Z` by `v` **completely annihilates the blinding vector `w_0`**: for **every**
   pair of blinding vectors `w_0, w_0'` and every coordinate `i < M`,
   `(Z(w_0, W_pay) v)_i = (Z(w_0', W_pay) v)_i` (`0` dependence on `w_0`!).
3. At `K = 2` (1 blinding row `w_0` + 1 secret payload row `w_1`), `(Z v)_i = (α_{1,0} α_{0,1} - α_{1,1} α_{0,0}) · w_1(i)`,
   uniquely exposing `w_1(i)` over `ℤ` whenever the `2 × 2` minor `α_{1,0} α_{0,1} - α_{1,1} α_{0,0} ≠ 0`!
4. By contrast, with a full-rank `M × τ` mask `R`, for any `j* < τ` with `v(j*) ≠ 0`, `(R v)_i` is
   strictly injective in the independent mask column `R_{i, j*}`! -/
theorem tooth5_rank1_blinding_nullspace_leak
    (Kpay tau : Nat) (htau : 2 ≤ tau) (Alpha : Mat)
    (hRow0Nz : Alpha 0 0 ≠ 0 ∨ Alpha 0 1 ≠ 0) :
    let v : Vec := fun j => if j = 0 then Alpha 0 1 else if j = 1 then -Alpha 0 0 else 0
    let Zrank1 : Vec → (Nat → Vec) → Nat → Vec := fun w0 Wpay j i =>
      w0 i * Alpha 0 j + sumR Kpay (fun b => Wpay b i * Alpha (b + 1) j)
    -- (1) Explicit nonzero nullspace vector `v ∈ ker(α_0^T)`:
    ((v 0 ≠ 0 ∨ v 1 ≠ 0) ∧ sumR tau (fun j => Alpha 0 j * v j) = 0) ∧
    -- (2) `Z v` depends ZERO on the rank-1 blinding vector `w_0`:
    (∀ (w0 w0' : Vec) (Wpay : Nat → Vec) (i : Nat),
      sumR tau (fun j => Zrank1 w0 Wpay j i * v j) =
      sumR tau (fun j => Zrank1 w0' Wpay j i * v j)) ∧
    -- (3) For 1 secret payload row (`Kpay = 1`), `(Z v)_i = det2x2 * w_1(i)` leaks `w_1` directly:
    (∀ (w0 w1 : Vec) (i : Nat),
      sumR tau (fun j => (w0 i * Alpha 0 j + w1 i * Alpha 1 j) * v j) =
        (Alpha 1 0 * Alpha 0 1 - Alpha 1 1 * Alpha 0 0) * w1 i) ∧
    -- (4) Full-rank mask `R` injects `R_{i, j*}` into `(R v)_i` whenever `v(j*) ≠ 0`:
    (∀ (jStar : Nat), jStar < tau → v jStar ≠ 0 →
      ∀ (R : Nat → Vec) (i : Nat) (r1 r2 : Int),
        sumR tau (fun j => (if j = jStar then r1 else R j i) * v j) =
        sumR tau (fun j => (if j = jStar then r2 else R j i) * v j) →
        r1 = r2) := by
  dsimp only
  let v : Vec := fun j => if j = 0 then Alpha 0 1 else if j = 1 then -Alpha 0 0 else 0
  -- Evaluate `sumR tau (fun j => f j * v j) = f 0 * Alpha 0 1 + f 1 * (-Alpha 0 0)` for any `f`!
  have hsum_v : ∀ (n : Nat), 2 ≤ n → ∀ (f : Nat → Int),
      sumR n (fun j => f j * v j) = f 0 * Alpha 0 1 + f 1 * (-Alpha 0 0) := by
    intro n hn f
    induction n with
    | zero => omega
    | succ n ihn =>
      by_cases hn2 : n = 1
      · subst hn2
        simp only [sumR, v, ↓reduceIte]
        have : ¬ (1 = 0) := by decide
        simp only [this, ↓reduceIte, Int.zero_add]
      · simp only [sumR]
        rw [ihn (by omega)]
        have h0 : n ≠ 0 := by omega
        have h1 : n ≠ 1 := by omega
        have hv0 : v n = 0 := by dsimp only [v]; simp [h0, h1]
        rw [hv0, Int.mul_zero, Int.add_zero]
  have hker : sumR tau (fun j => Alpha 0 j * v j) = 0 := by
    rw [hsum_v tau htau (fun j => Alpha 0 j)]
    have : Alpha 0 1 * (-Alpha 0 0) = -(Alpha 0 0 * Alpha 0 1) := by
      rw [Int.mul_neg, Int.mul_comm]
    rw [this]; omega
  refine ⟨⟨?_, hker⟩, ?_, ?_, ?_⟩
  · rcases hRow0Nz with h0 | h1
    · right; simp; omega
    · left; simpa using h1
  · intro w0 w0' Wpay i
    have hexp : ∀ u : Vec,
        sumR tau (fun j => (u i * Alpha 0 j + sumR Kpay (fun b => Wpay b i * Alpha (b + 1) j)) * v j) =
        sumR tau (fun j => sumR Kpay (fun b => Wpay b i * Alpha (b + 1) j) * v j) := by
      intro u
      have hlin : sumR tau (fun j => (u i * Alpha 0 j + sumR Kpay (fun b => Wpay b i * Alpha (b + 1) j)) * v j) =
          u i * sumR tau (fun j => Alpha 0 j * v j) +
          sumR tau (fun j => sumR Kpay (fun b => Wpay b i * Alpha (b + 1) j) * v j) := by
        calc sumR tau (fun j => (u i * Alpha 0 j + sumR Kpay (fun b => Wpay b i * Alpha (b + 1) j)) * v j)
            = sumR tau (fun j => (u i * (Alpha 0 j * v j)) +
                sumR Kpay (fun b => Wpay b i * Alpha (b + 1) j) * v j) := by
                apply sumR_congr_ext; intro j _; rw [Int.add_mul, Int.mul_assoc]
          _ = u i * sumR tau (fun j => Alpha 0 j * v j) +
              sumR tau (fun j => sumR Kpay (fun b => Wpay b i * Alpha (b + 1) j) * v j) := by
                rw [sumR_add_ext, sumR_mul_left_ext]
      rw [hlin, hker, Int.mul_zero, Int.zero_add]
    rw [hexp w0, hexp w0']
  · intro w0 w1 i
    rw [hsum_v tau htau (fun j => w0 i * Alpha 0 j + w1 i * Alpha 1 j)]
    rw [Int.add_mul, Int.add_mul, Int.mul_neg, Int.mul_neg, Int.sub_mul]
    have e1 : (w0 i * Alpha 0 0) * Alpha 0 1 = (w0 i * Alpha 0 1) * Alpha 0 0 := by ac_rfl
    have e2 : (w1 i * Alpha 1 0) * Alpha 0 1 = (Alpha 1 0 * Alpha 0 1) * w1 i := by ac_rfl
    have e3 : (w1 i * Alpha 1 1) * Alpha 0 0 = (Alpha 1 1 * Alpha 0 0) * w1 i := by ac_rfl
    rw [e1, e2, e3]
    omega
  · intro jStar hjStar hvNz R i r1 r2 heq
    have hdiff0 : sumR tau (fun j =>
        ((if j = jStar then r1 else R j i) * v j) -
        ((if j = jStar then r2 else R j i) * v j)) = 0 := by
      rw [sumR_sub_ext, heq, Int.sub_self]
    have hsimp : sumR tau (fun j =>
        ((if j = jStar then r1 else R j i) * v j) -
        ((if j = jStar then r2 else R j i) * v j)) = (r1 - r2) * v jStar := by
      have hcongr : sumR tau (fun j =>
          ((if j = jStar then r1 else R j i) * v j) -
          ((if j = jStar then r2 else R j i) * v j)) =
          sumR tau (fun j => if j = jStar then (r1 - r2) * v jStar else 0) := by
        apply sumR_congr_ext; intro j _
        by_cases hj : j = jStar
        · subst hj; simp [Int.sub_mul]
        · simp [hj]
      rw [hcongr, sumR_extract_one_comp tau jStar hjStar]
      simp only [↓reduceIte]
      have hz : sumR tau (fun j => if j = jStar then 0 else if j = jStar then (r1 - r2) * v jStar else 0) = 0 :=
        sumR_eq_zero_of_forall_zero tau _ (fun j _ => by by_cases h : j = jStar <;> simp [h])
      rw [hz, Int.add_zero]
    rw [hsimp] at hdiff0
    rcases Int.mul_eq_zero.mp hdiff0 with hr | hv0
    · omega
    · exact False.elim (hvNz hv0)

/-! ## 4. Deferred Fixed-Key Genesis Matrix Batching for Constant-Size Recursion -/

/-- Evaluation of fixed public genesis matrix/table `F_leaf ∈ ℤ^{M_leaf}` against weight vector `w`. -/
def evalTable (M_leaf : Nat) (F_leaf : Vec) (w : Vec) : Int :=
  ip M_leaf F_leaf w

/-- Out-of-circuit `γ`-batched weight vector `∑_{u < U} γ_u w_u ∈ ℤ^{M_leaf}`. -/
def batchWeights (U : Nat) (γ : Vec) (w : Nat → Vec) : Vec :=
  fun x => sumR U (fun u => γ u * w u x)

/-- Out-of-circuit `γ`-batched scalar target `∑_{u < U} γ_u y_u ∈ ℤ`. -/
def batchClaims (U : Nat) (γ : Vec) (y : Vec) : Int :=
  sumR U (fun u => γ u * y u)

/-- **Theorem C.4 (`deferred_genesis_matrix_batch_sound`) — Deferred Fixed-Key Genesis Matrix Batching**:
1. **Exact Bilinear Homomorphism**: `evalTable M_leaf F_leaf (batchWeights U γ w) = ∑_{u < U} γ_u · evalTable M_leaf F_leaf (w_u)`.
2. **Zero-Error Completeness**: If all `U` recursive children satisfy `evalTable M_leaf F_leaf (w_u) = y_u`,
   the single batched genesis evaluation passes for **every** `γ : Vec`!
3. **Exact Linear-Combination Soundness (`≤ 1 / |S_γ|`)**: If **any** child claim `u* < U` is false
   (`evalTable M_leaf F_leaf (w_{u*}) ≠ y_{u*}`), at most `|S_γ|^{U - 1}` of `|S_γ|^U` challenge
   vectors `γ ∈ S_γ^U` satisfy the batched check (`Frac` probability `≤ 1 / |S_γ|`)! -/
theorem deferred_genesis_matrix_batch_sound
    (M_leaf U : Nat) (F_leaf : Vec) (w : Nat → Vec) (y : Vec) (S_γ : List Int) :
    -- (1) Exact homomorphism:
    (∀ γ : Vec, evalTable M_leaf F_leaf (batchWeights U γ w) =
      sumR U (fun u => γ u * evalTable M_leaf F_leaf (w u))) ∧
    -- (2) Deterministic zero-error completeness:
    ((∀ u, u < U → evalTable M_leaf F_leaf (w u) = y u) →
      ∀ γ : Vec, evalTable M_leaf F_leaf (batchWeights U γ w) = batchClaims U γ y) ∧
    -- (3) Exact finite soundness `≤ 1 / |S_γ|` when any child claim is false:
    (S_γ.Nodup → 1 ≤ S_γ.length → (∃ uStar, uStar < U ∧ evalTable M_leaf F_leaf (w uStar) ≠ y uStar) →
      countVec S_γ U (fun γ =>
        decide (evalTable M_leaf F_leaf (batchWeights U γ w) = batchClaims U γ y)) ≤
        S_γ.length ^ (U - 1) ∧
      Frac.ofDiv (countVec S_γ U (fun γ =>
        decide (evalTable M_leaf F_leaf (batchWeights U γ w) = batchClaims U γ y)))
        (S_γ.length ^ U) ≤ Frac.ofDiv 1 S_γ.length) := by
  have hhom : ∀ γ : Vec, evalTable M_leaf F_leaf (batchWeights U γ w) =
      sumR U (fun u => γ u * evalTable M_leaf F_leaf (w u)) := by
    intro γ
    unfold evalTable batchWeights ip
    calc sumR M_leaf (fun x => F_leaf x * sumR U (fun u => γ u * w u x))
        = sumR M_leaf (fun x => sumR U (fun u => γ u * (F_leaf x * w u x))) := by
            apply sumR_congr_ext; intro x _
            rw [← sumR_mul_left_ext]
            apply sumR_congr_ext; intro u _; ac_rfl
      _ = sumR U (fun u => sumR M_leaf (fun x => γ u * (F_leaf x * w u x))) :=
            sumR_comm_comp M_leaf U _
      _ = sumR U (fun u => γ u * sumR M_leaf (fun x => F_leaf x * w u x)) := by
            apply sumR_congr_ext; intro u _; exact sumR_mul_left_ext M_leaf _ _
  refine ⟨hhom, ?_, ?_⟩
  · intro hvalid γ
    rw [hhom γ]
    unfold batchClaims
    exact sumR_congr_ext U _ _ (fun u hu => by rw [hvalid u hu])
  · intro hNodup hPos ⟨uStar, huStar, hne⟩
    let errVec : Vec := fun u => evalTable M_leaf F_leaf (w u) - y u
    have hrewrite : countVec S_γ U (fun γ =>
        decide (evalTable M_leaf F_leaf (batchWeights U γ w) = batchClaims U γ y)) =
        countVec S_γ U (fun γ => decide (ip U γ errVec = 0)) := by
      unfold countVec
      apply sumOverVec_congr_comp S_γ U
      intro γ
      have hiff : (evalTable M_leaf F_leaf (batchWeights U γ w) = batchClaims U γ y) ↔
          ip U γ errVec = 0 := by
        rw [hhom γ]
        unfold batchClaims ip errVec
        have hsub : sumR U (fun u => γ u * (evalTable M_leaf F_leaf (w u) - y u)) =
            sumR U (fun u => γ u * evalTable M_leaf F_leaf (w u)) - sumR U (fun u => γ u * y u) := by
          rw [← sumR_sub_ext]
          apply sumR_congr_ext; intro u _; rw [Int.mul_sub]
        rw [hsub]
        omega
      by_cases h : ip U γ errVec = 0
      · simp [hiff.mpr h, h]
      · have h2 : ¬ (evalTable M_leaf F_leaf (batchWeights U γ w) = batchClaims U γ y) :=
          fun hc => h (hiff.mp hc)
        simp [h2, h]
    rw [hrewrite]
    have hcnt : countVec S_γ U (fun γ => decide (ip U γ errVec = 0)) ≤ S_γ.length ^ (U - 1) :=
      countVec_linear_zero_le S_γ hNodup U errVec ⟨uStar, huStar, by dsimp only [errVec]; omega⟩
    refine ⟨hcnt, ?_⟩
    have hden1 : 0 < S_γ.length ^ U := Nat.pow_pos (by omega)
    have hden2 : 0 < S_γ.length := by omega
    unfold Frac.ofDiv
    simp only [hden1, hden2, ↓reduceDIte, Frac.le_def, Nat.one_mul]
    calc countVec S_γ U (fun γ => decide (ip U γ errVec = 0)) * S_γ.length
        ≤ (S_γ.length ^ (U - 1)) * S_γ.length := Nat.mul_le_mul_right _ hcnt
      _ = S_γ.length ^ U := by
          rw [← Nat.pow_succ]
          have hu1 : (U - 1).succ = U := by omega
          rw [hu1]

/-! ## 5. Function-Private Secret-Circuit `4-LUT` Gate (`secLut_nonneg` & `secLut_eq_zero_iff`) -/

/-- Bilinear mismatch `∑_{k < 16} (r_{k,1} (1 - T_{g,k}) + r_{k,0} T_{g,k})` of a secret `4-LUT` gate
`(T_g, r) ∈ ℤ^{16} × ℤ^{32}`, where `r_{k,0} = r[2k]` and `r_{k,1} = r[2k + 1]`. -/
def secLutMismatch (Tg : Fin 16 → Int) (r : Fin 32 → Int) : Int :=
  finSum fun k : Fin 16 =>
    r ⟨2 * k.val + 1, by omega⟩ * (1 - Tg k) + r ⟨2 * k.val, by omega⟩ * Tg k

/-- Positive-cone secret-circuit `4-LUT` energy:
`E_secLUT(T_g, r) = 20 * (psi r + 2 * sumBoolDefect T_g) + 2 * ∑_{k < 16} (r_{k,1} (1 - T_{g,k}) + r_{k,0} T_{g,k})`. -/
def secLutEnergy (Tg : Fin 16 → Int) (r : Fin 32 → Int) : Int :=
  20 * (psi (List.ofFn r) + 2 * sumBoolDefect (List.ofFn Tg)) + 2 * secLutMismatch Tg r

private def pairR : {n : Nat} → (Fin (2 * n) → Int) → List Int
  | 0, _ => []
  | n + 1, r =>
    r (Fin.succ 0) :: r 0 ::
      pairR (fun i : Fin (2 * n) => r i.succ.succ)

private def pairV : {n : Nat} → (Fin n → Int) → List Int
  | 0, _ => []
  | n + 1, T =>
    (1 - T 0) :: T 0 :: pairV (fun k : Fin n => T k.succ)

private theorem sqNorm_pairR : ∀ {n : Nat} (r : Fin (2 * n) → Int),
    sqNorm (pairR r) = sqNorm (List.ofFn r)
  | 0, r => by rw [List.ofFn_zero]; rfl
  | n + 1, r => by
    rw [List.ofFn_succ, List.ofFn_succ, pairR]
    simp only [sqNorm, sqNorm_pairR]
    let tailSq := sqNorm (List.ofFn (fun i : Fin (2 * n) => r i.succ.succ))
    change r (Fin.succ 0) * r (Fin.succ 0) + (r 0 * r 0 + tailSq) =
        r 0 * r 0 + (r (Fin.succ 0) * r (Fin.succ 0) + tailSq)
    omega

/-- **Key Identity `(1 - t)^2 + t^2 = 1 + 2 * boolDefect t`** over all `t : Int`! -/
private theorem one_sub_sq_add_sq_eq_one_add_two_boolDefect (t : Int) :
    (1 - t) * (1 - t) + t * t = 1 + 2 * boolDefect t := by
  unfold boolDefect
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_sub]
  simp only [Int.one_mul, Int.mul_one]
  omega

private theorem sqNorm_pairV : ∀ {n : Nat} (T : Fin n → Int),
    sqNorm (pairV T) = (n : Int) + 2 * sumBoolDefect (List.ofFn T)
  | 0, T => by rw [List.ofFn_zero]; rfl
  | n + 1, T => by
    rw [List.ofFn_succ, pairV]
    simp only [sqNorm, sumBoolDefect, sqNorm_pairV]
    have hid := one_sub_sq_add_sq_eq_one_add_two_boolDefect (T 0)
    omega

private theorem finSum_succ_front : ∀ {n : Nat} (g : Fin (n + 1) → Int),
    finSum g = g 0 + finSum (fun k : Fin n => g k.succ)
  | 0, _ => by simp [finSum]
  | n + 1, g => by
    have hdef : finSum g =
        finSum (fun i : Fin (n + 1) => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) +
        g ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ := rfl
    have hrec := finSum_succ_front (fun i : Fin (n + 1) => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    rw [hdef, hrec]
    have hrhs : finSum (fun k : Fin (n + 1) => g k.succ) =
        finSum (fun k : Fin n => g (Fin.succ ⟨k.val, Nat.lt_succ_of_lt k.isLt⟩)) +
        g (Fin.succ ⟨n, Nat.lt_succ_self n⟩) := rfl
    rw [hrhs]
    have h0 : g ⟨(0 : Fin (n + 1)).val, Nat.lt_succ_of_lt (0 : Fin (n + 1)).isLt⟩ = g 0 := by
      congr 1
    have hmid : finSum (fun k : Fin n => g ⟨k.succ.val, Nat.lt_succ_of_lt k.succ.isLt⟩) =
        finSum (fun k : Fin n => g (Fin.succ ⟨k.val, Nat.lt_succ_of_lt k.isLt⟩)) := rfl
    have hlast : g ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ = g (Fin.succ ⟨n, Nat.lt_succ_self n⟩) := rfl
    rw [h0, hmid, hlast]
    omega

private theorem listDot_pairR_pairV : ∀ {n : Nat} (T : Fin n → Int) (r : Fin (2 * n) → Int),
    listDot (pairR r) (pairV T) =
      finSum (fun k : Fin n => r ⟨2 * k.val + 1, by omega⟩ * (1 - T k) + r ⟨2 * k.val, by omega⟩ * T k)
  | 0, _, _ => rfl
  | n + 1, T, r => by
    rw [pairR, pairV, listDot, listDot, listDot_pairR_pairV, finSum_succ_front]
    have h2n : Nat.mul 2 n = 2 * n := rfl
    have htail : finSum (fun k : Fin n =>
        r (Fin.succ (Fin.succ ⟨2 * k.val + 1, by omega⟩)) * (1 - T k.succ) +
        r (Fin.succ (Fin.succ ⟨2 * k.val, by omega⟩)) * T k.succ) =
        finSum (fun k : Fin n =>
          r ⟨2 * k.succ.val + 1, by omega⟩ * (1 - T k.succ) +
          r ⟨2 * k.succ.val, by omega⟩ * T k.succ) := rfl
    have h01 : r (Fin.succ (0 : Fin (2 * n + 1))) =
        r ⟨2 * (0 : Fin (n + 1)).val + 1, by omega⟩ := rfl
    have h00 : r (0 : Fin (2 * (n + 1))) =
        r ⟨2 * (0 : Fin (n + 1)).val, by omega⟩ := rfl
    let tailSum := finSum (fun k : Fin n =>
        r ⟨2 * k.succ.val + 1, by omega⟩ * (1 - T k.succ) +
        r ⟨2 * k.succ.val, by omega⟩ * T k.succ)
    change r ⟨1, by omega⟩ * (1 - T 0) + (r ⟨0, by omega⟩ * T 0 + tailSum) =
        (r ⟨1, by omega⟩ * (1 - T 0) + r ⟨0, by omega⟩ * T 0) + tailSum
    omega

/-- **Strict Gap Lemma (`secLut_ge_four_of_defect`)**:
Over **all** `(T_g, r) ∈ ℤ^{16} × ℤ^{32}` (including arbitrary negative cheating integers!),
whenever `psi r + 2 * sumBoolDefect T_g ≠ 0`, **`4 ≤ secLutEnergy T_g r`**! -/
theorem secLut_ge_four_of_defect (Tg : Fin 16 → Int) (r : Fin 32 → Int)
    (hDef : psi (List.ofFn r) + 2 * sumBoolDefect (List.ofFn Tg) ≠ 0) :
    4 ≤ secLutEnergy Tg r := by
  have hcs := int_cauchy_schwarz (@pairR 16 r) (pairV Tg)
  rw [@listDot_pairR_pairV 16 Tg r, @sqNorm_pairR 16 r, sqNorm_pairV Tg] at hcs
  change secLutMismatch Tg r * secLutMismatch Tg r ≤
      sqNorm (List.ofFn r) * ((16 : Int) + 2 * sumBoolDefect (List.ofFn Tg)) at hcs
  let P := psi (List.ofFn r)
  let B := sumBoolDefect (List.ofFn Tg)
  let M := secLutMismatch Tg r
  let D := P + 2 * B
  have hP_nn : 0 ≤ P := psi_nonneg _
  have hB_nn : 0 ≤ B := sumBoolDefect_nonneg _
  have hP_even : P % 2 = 0 := psi_even _
  have hB_even : B % 2 = 0 := sumBoolDefect_even _
  have hD_ge2 : 2 ≤ D := by dsimp only [D] at *; omega
  have hsqR : sqNorm (List.ofFn r) ≤ P + 1 := sqNorm_le_psi_add_one (List.ofFn r)
  have hM2_le : M * M ≤ (P + 1) * (16 + 2 * B) :=
    Int.le_trans hcs (Int.mul_le_mul_of_nonneg_right hsqR (by omega))
  have hprod_le : (P + 1) * (16 + 2 * B) ≤ (D + 1) * (D + 16) := by
    have h1 : P + 1 ≤ D + 1 := by dsimp only [D]; omega
    have h2 : 16 + 2 * B ≤ D + 16 := by dsimp only [D]; omega
    exact Int.le_trans (Int.mul_le_mul_of_nonneg_right h1 (by omega))
      (Int.mul_le_mul_of_nonneg_left h2 (by omega))
  have h4M2_lt : (2 * M) * (2 * M) < (20 * D - 4) * (20 * D - 4) := by
    have h2M : (2 * M) * (2 * M) = 4 * (M * M) := by ac_rfl
    have hbound : 4 * (M * M) ≤ 4 * ((D + 1) * (D + 16)) := by
      have := Int.le_trans hM2_le hprod_le; omega
    have hgap_poly : ∀ d : Int,
        (20 * d - 4) * (20 * d - 4) - 4 * ((d + 1) * (d + 16)) =
        (d - 2) * (396 * d + 564) + 1080 := by
      intro d
      have e1 : (20 * d - 4) * (20 * d - 4) = 400 * (d * d) - 160 * d + 16 := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
        have : (20 * d) * (20 * d) = 400 * (d * d) := by ac_rfl
        have : (20 * d) * 4 = 80 * d := by ac_rfl
        have : 4 * (20 * d) = 80 * d := by ac_rfl
        omega
      have e2 : 4 * ((d + 1) * (d + 16)) = 4 * (d * d) + 68 * d + 64 := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.one_mul, Int.mul_add]
        omega
      have e3 : (d - 2) * (396 * d + 564) = 396 * (d * d) - 228 * d - 1128 := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add]
        have : d * (396 * d) = 396 * (d * d) := by ac_rfl
        omega
      rw [e1, e2, e3]; omega
    have hgap_id := hgap_poly D
    have hnn_gap : 0 ≤ (D - 2) * (396 * D + 564) := Int.mul_nonneg (by omega) (by omega)
    rw [h2M]; omega
  obtain ⟨hlo, _⟩ := abs_lt_of_sq_lt (2 * M) (20 * D - 4) (by omega) h4M2_lt
  unfold secLutEnergy
  change 4 ≤ 20 * D + 2 * M
  omega

private theorem mem_ofFn_fin {n : Nat} (f : Fin n → Int) (k : Fin n) :
    f k ∈ List.ofFn f :=
  List.mem_ofFn.mpr ⟨k, rfl⟩

private theorem isOneHot_ofFn_exists : ∀ {n : Nat} (f : Fin n → Int),
    IsOneHot (List.ofFn f) →
    (∀ i : Fin n, f i = 0 ∨ f i = 1) ∧ (∃ idx : Fin n, f idx = 1 ∧ ∀ j : Fin n, j ≠ idx → f j = 0)
  | 0, f, h => by rw [List.ofFn_zero] at h; exact False.elim h
  | n + 1, f, h => by
    rw [List.ofFn_succ] at h
    simp only [IsOneHot] at h
    rcases h with ⟨hf0, hall0⟩ | ⟨hf0, htail⟩
    · refine ⟨?_, ⟨0, hf0, ?_⟩⟩
      · intro i
        cases i using Fin.cases with
        | zero => exact Or.inr hf0
        | succ j => exact Or.inl (hall0 _ (mem_ofFn_fin (fun i => f i.succ) j))
      · intro j hj
        cases j using Fin.cases with
        | zero => exact False.elim (hj rfl)
        | succ j' => exact hall0 _ (mem_ofFn_fin (fun i => f i.succ) j')
    · obtain ⟨hbits_tail, ⟨idx, hidx1, hidx0⟩⟩ := isOneHot_ofFn_exists (fun i => f i.succ) htail
      refine ⟨?_, ⟨idx.succ, hidx1, ?_⟩⟩
      · intro i
        cases i using Fin.cases with
        | zero => exact Or.inl hf0
        | succ j => exact hbits_tail j
      · intro j hj
        cases j using Fin.cases with
        | zero => exact hf0
        | succ j' =>
          apply hidx0 j'
          intro heq; apply hj; rw [heq]

private theorem finSum_nonneg_comp : ∀ {n : Nat} (g : Fin n → Int),
    (∀ i : Fin n, 0 ≤ g i) → 0 ≤ finSum g
  | 0, _, _ => Int.le_refl 0
  | n + 1, g, hg =>
    Int.add_nonneg
      (finSum_nonneg_comp (fun i => g ⟨i.val, by omega⟩) (fun i => hg ⟨i.val, by omega⟩))
      (hg ⟨n, by omega⟩)

private theorem finSum_eq_zero_iff_comp : ∀ {n : Nat} (g : Fin n → Int),
    (∀ i : Fin n, 0 ≤ g i) → (finSum g = 0 ↔ ∀ i : Fin n, g i = 0)
  | 0, _, _ => by
    simp only [finSum, true_iff]; intro i; exact Fin.elim0 i
  | n + 1, g, hg => by
    simp only [finSum]
    let gPre : Fin n → Int := fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
    have hgPre : ∀ i : Fin n, 0 ≤ gPre i := fun i => hg ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
    have hpre_nn : 0 ≤ finSum gPre := finSum_nonneg_comp gPre hgPre
    have hlast_nn : 0 ≤ g ⟨n, Nat.lt_succ_self n⟩ := hg ⟨n, Nat.lt_succ_self n⟩
    constructor
    · intro hz i
      by_cases hin : i.val = n
      · have heq : i = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hin
        rw [heq]; dsimp only [gPre] at hpre_nn; omega
      · have hpre0 : finSum gPre = 0 := by dsimp only [gPre] at hpre_nn ⊢; omega
        have hi_lt : i.val < n := by omega
        have := (finSum_eq_zero_iff_comp gPre hgPre).mp hpre0 ⟨i.val, hi_lt⟩
        simpa [gPre] using this
    · intro hall
      have h1 : finSum gPre = 0 :=
        (finSum_eq_zero_iff_comp gPre hgPre).mpr (fun j => hall ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩)
      have h2 := hall ⟨n, Nat.lt_succ_self n⟩
      dsimp only [gPre] at h1
      omega

/-- **Theorem C.5a (`secLut_nonneg`) — Function-Private Secret-Circuit `4-LUT` Nonnegativity**:
For **every** `(T_g, r) ∈ ℤ^{16} × ℤ^{32}` (including arbitrary negative cheating integers!),
`0 ≤ secLutEnergy T_g r`! -/
theorem secLut_nonneg (Tg : Fin 16 → Int) (r : Fin 32 → Int) :
    0 ≤ secLutEnergy Tg r := by
  by_cases hDef : psi (List.ofFn r) + 2 * sumBoolDefect (List.ofFn Tg) = 0
  · have hP_nn := psi_nonneg (List.ofFn r)
    have hB_nn := sumBoolDefect_nonneg (List.ofFn Tg)
    have hP0 : psi (List.ofFn r) = 0 := by omega
    have hB0 : sumBoolDefect (List.ofFn Tg) = 0 := by omega
    have hoh : IsOneHot (List.ofFn r) := (psi_eq_zero_iff_isOneHot _).mp hP0
    obtain ⟨hrBits, _⟩ := isOneHot_ofFn_exists r hoh
    have hTbits_list := (sumBoolDefect_eq_zero_iff (List.ofFn Tg)).mp hB0
    have hTbits : ∀ k : Fin 16, Tg k = 0 ∨ Tg k = 1 :=
      fun k => hTbits_list (Tg k) (mem_ofFn_fin Tg k)
    have hmis_nn : 0 ≤ secLutMismatch Tg r := by
      unfold secLutMismatch
      apply finSum_nonneg_comp
      intro k
      rcases hTbits k with hT | hT <;>
      rcases hrBits ⟨2 * k.val + 1, by omega⟩ with hr1 | hr1 <;>
      rcases hrBits ⟨2 * k.val, by omega⟩ with hr0 | hr0 <;>
      rw [hT, hr1, hr0] <;> decide
    unfold secLutEnergy
    rw [hDef]
    omega
  · have h4 := secLut_ge_four_of_defect Tg r hDef
    omega

/-- **Theorem C.5b (`secLut_eq_zero_iff`) — Function-Private Secret-Circuit `4-LUT` Zero-Characterization**:
Over **all** `(T_g, r) ∈ ℤ^{16} × ℤ^{32}` (including arbitrary negative cheating integers!),
`secLutEnergy T_g r = 0` **iff**:
1. `∀ k : Fin 16, T_g k ∈ {0, 1}` (secret truth table is strictly Boolean),
2. `IsOneHot (List.ofFn r)` (32-slot selector-and-output vector `r` is strictly one-hot), AND
3. At the active one-hot slot `(k*, o*) ∈ [16] × {0, 1}` (`r[2 k* + o*] = 1`), **`o* = T_g(k*)`**! -/
theorem secLut_eq_zero_iff (Tg : Fin 16 → Int) (r : Fin 32 → Int) :
    secLutEnergy Tg r = 0 ↔
      (∀ k : Fin 16, Tg k = 0 ∨ Tg k = 1) ∧
      IsOneHot (List.ofFn r) ∧
      (∃ (kStar : Fin 16) (oStar : Fin 2),
        r ⟨2 * kStar.val + oStar.val, by omega⟩ = 1 ∧ (oStar.val : Int) = Tg kStar) := by
  constructor
  · intro hz
    have hDef0 : psi (List.ofFn r) + 2 * sumBoolDefect (List.ofFn Tg) = 0 := by
      by_cases h : psi (List.ofFn r) + 2 * sumBoolDefect (List.ofFn Tg) = 0
      · exact h
      · have h4 := secLut_ge_four_of_defect Tg r h
        omega
    have hP_nn := psi_nonneg (List.ofFn r)
    have hB_nn := sumBoolDefect_nonneg (List.ofFn Tg)
    have hP0 : psi (List.ofFn r) = 0 := by omega
    have hB0 : sumBoolDefect (List.ofFn Tg) = 0 := by omega
    have hoh : IsOneHot (List.ofFn r) := (psi_eq_zero_iff_isOneHot _).mp hP0
    have hTbits_list := (sumBoolDefect_eq_zero_iff (List.ofFn Tg)).mp hB0
    have hTbits : ∀ k : Fin 16, Tg k = 0 ∨ Tg k = 1 :=
      fun k => hTbits_list (Tg k) (mem_ofFn_fin Tg k)
    obtain ⟨hrBits, ⟨idx, hidx1, _⟩⟩ := isOneHot_ofFn_exists r hoh
    have hmis0 : secLutMismatch Tg r = 0 := by
      unfold secLutEnergy at hz; rw [hDef0] at hz; omega
    have hterm_nn : ∀ k : Fin 16,
        0 ≤ r ⟨2 * k.val + 1, by omega⟩ * (1 - Tg k) + r ⟨2 * k.val, by omega⟩ * Tg k := by
      intro k
      rcases hTbits k with hT | hT <;>
      rcases hrBits ⟨2 * k.val + 1, by omega⟩ with hr1 | hr1 <;>
      rcases hrBits ⟨2 * k.val, by omega⟩ with hr0 | hr0 <;>
      rw [hT, hr1, hr0] <;> decide
    have hall_k0 := (finSum_eq_zero_iff_comp _ hterm_nn).mp hmis0
    let kStar : Fin 16 := ⟨idx.val / 2, by omega⟩
    let oStar : Fin 2 := ⟨idx.val % 2, by omega⟩
    have hidx_eq : (⟨2 * kStar.val + oStar.val, by omega⟩ : Fin 32) = idx := by
      apply Fin.ext; dsimp only [kStar, oStar]; omega
    refine ⟨hTbits, hoh, ⟨kStar, oStar, ?_, ?_⟩⟩
    · rw [hidx_eq]; exact hidx1
    · have hk0 := hall_k0 kStar
      by_cases ho : oStar.val = 0
      · have heq0 : (⟨2 * kStar.val, by omega⟩ : Fin 32) = idx := by
          apply Fin.ext; dsimp only [kStar, oStar] at ho ⊢; omega
        rw [heq0, hidx1, Int.one_mul] at hk0
        rcases hTbits kStar with hT0 | hT1 <;>
        rcases hrBits ⟨2 * kStar.val + 1, by omega⟩ with hr1 | hr1
        · rw [ho]; exact hT0.symm
        · rw [ho]; exact hT0.symm
        · rw [hT1] at hk0; rw [hr1] at hk0; omega
        · rw [hT1] at hk0; rw [hr1] at hk0; omega
      · have ho1 : oStar.val = 1 := by omega
        have heq1 : (⟨2 * kStar.val + 1, by omega⟩ : Fin 32) = idx := by
          apply Fin.ext; dsimp only [kStar, oStar] at ho1 ⊢; omega
        rw [heq1, hidx1, Int.one_mul] at hk0
        rcases hTbits kStar with hT0 | hT1 <;>
        rcases hrBits ⟨2 * kStar.val, by omega⟩ with hr0 | hr0
        · rw [hT0] at hk0; rw [hr0] at hk0; omega
        · rw [hT0] at hk0; rw [hr0] at hk0; omega
        · rw [ho1]; exact hT1.symm
        · rw [ho1]; exact hT1.symm
  · rintro ⟨hTbits, hoh, ⟨kStar, oStar, _hrActive, hoEq⟩⟩
    have hP0 : psi (List.ofFn r) = 0 := (psi_eq_zero_iff_isOneHot _).mpr hoh
    have hB0 : sumBoolDefect (List.ofFn Tg) = 0 := by
      apply (sumBoolDefect_eq_zero_iff (List.ofFn Tg)).mpr
      intro x hx
      obtain ⟨k, hk⟩ := List.mem_ofFn.mp hx
      rw [← hk]
      exact hTbits k
    obtain ⟨_, ⟨idx, hidx1, hidx0⟩⟩ := isOneHot_ofFn_exists r hoh
    have hactive_eq_idx : (⟨2 * kStar.val + oStar.val, by omega⟩ : Fin 32) = idx := by
      by_cases heq : (⟨2 * kStar.val + oStar.val, by omega⟩ : Fin 32) = idx
      · exact heq
      · have h0 := hidx0 ⟨2 * kStar.val + oStar.val, by omega⟩ heq
        omega
    have hmis0 : secLutMismatch Tg r = 0 := by
      apply (finSum_eq_zero_iff_comp _ ?_).mpr
      · intro k
        by_cases hk : k = kStar
        · subst hk
          by_cases ho : oStar.val = 0
          · have hTg0 : Tg k = 0 := by rw [← hoEq, ho]; rfl
            have hr1_0 : r ⟨2 * k.val + 1, by omega⟩ = 0 := by
              apply hidx0
              intro hc
              have := congrArg Fin.val (hc.trans hactive_eq_idx.symm)
              dsimp only at this; omega
            rw [hTg0, hr1_0]; simp
          · have ho1 : oStar.val = 1 := by omega
            have hTg1 : Tg k = 1 := by rw [← hoEq, ho1]; rfl
            have hr0_0 : r ⟨2 * k.val, by omega⟩ = 0 := by
              apply hidx0
              intro hc
              have := congrArg Fin.val (hc.trans hactive_eq_idx.symm)
              dsimp only at this; omega
            rw [hTg1, hr0_0]; simp
        · have hr1_0 : r ⟨2 * k.val + 1, by omega⟩ = 0 := by
            apply hidx0; intro hc
            have := congrArg Fin.val (hc.trans hactive_eq_idx.symm)
            dsimp only at this
            apply hk; apply Fin.ext; omega
          have hr0_0 : r ⟨2 * k.val, by omega⟩ = 0 := by
            apply hidx0; intro hc
            have := congrArg Fin.val (hc.trans hactive_eq_idx.symm)
            dsimp only at this
            apply hk; apply Fin.ext; omega
          rw [hr1_0, hr0_0]; simp
      · intro k
        obtain ⟨hrBits, _⟩ := isOneHot_ofFn_exists r hoh
        rcases hTbits k with hT | hT <;>
        rcases hrBits ⟨2 * k.val + 1, by omega⟩ with hr1 | hr1 <;>
        rcases hrBits ⟨2 * k.val, by omega⟩ with hr0 | hr0 <;>
        rw [hT, hr1, hr0] <;> decide
    unfold secLutEnergy
    rw [hP0, hB0, hmis0]
    decide

/-! ## 6. Constructive Inhabitation Producer for `ZkRowRewindFamily` -/

/-- Unit-step row-`a` perturbation at column `0` (`Alpha0` bumped by `+1` at `(a, 0)`). -/
def bumpRowCol0 (Alpha0 : Mat) (a : Nat) : Mat :=
  fun r c => if r = a ∧ c = 0 then Alpha0 r c + 1 else Alpha0 r c

/-- Constructive producer building a valid `ZkRowRewindFamily` directly from an honest witness `W`,
    full-rank mask `R`, and interior challenge `Alpha0` (`Alpha0 a 0 + 1 ≤ p.bAlpha`),
    proving `ZkRowRewindFamily` is inhabited without assuming any external rewind family. -/
def ZkRowRewindFamily.ofHonestUnitFork
    (p : GramParams) (spec : PositiveConeSpec p.M) (bMask bProjMask : Int)
    (A J : Mat) (W R : Nat → Vec) (Alpha0 : Mat)
    (hq3 : 3 ≤ p.q) (hOdd : p.q % 2 = 1) (hTau : 1 ≤ p.tau)
    (hBa : 0 ≤ p.bAlpha) (hb0 : 0 ≤ p.beta0) (hbMask : 0 ≤ bMask)
    (hDm : 1 ≤ p.deltaMax) (hBetaTheta : p.beta0 < p.theta)
    (hTwoBetaQ : 2 * p.beta0 < (p.q : Int))
    (hAlpha0 : AlphaBounded p Alpha0)
    (hInterior : ∀ a, a < p.K → Alpha0 a 0 + 1 ≤ p.bAlpha)
    (hCone : ∀ a, a < p.K → energy p.M spec (W a) = 0)
    (hNorm : ∀ a, a < p.K → sq p.M (W a) ≤ p.beta0 * p.beta0)
    (hMaskNorm : ∀ j, j < p.tau → sq p.M (R j) ≤ bMask * bMask)
    (hProjW : ∀ a, a < p.K → sq p.nProj (honestProj p J W a) ≤ p.bProj * p.bProj)
    (hProjR : ∀ j, j < p.tau →
      sq p.nProj (fun r => ctrMod p.q (ip p.M (J r) (R j))) ≤ bProjMask * bProjMask) :
    ZkRowRewindFamily p spec bMask bProjMask A J
      (honestCommit p A W)
      (fun j k => ip p.M (A k) (R j) % (p.q : Int))
      (honestProj p J W)
      (fun j r => ctrMod p.q (ip p.M (J r) (R j)))
      (fun j => ip p.M spec.ell (R j))
      (honestGram p spec.Q W)
      Alpha0
      (fun j i => honestFold p W Alpha0 j i + R j i) where
  jStar := fun _ => 0
  Alpha' := fun a => bumpRowCol0 Alpha0 a
  Z' := fun a j i => honestFold p W (bumpRowCol0 Alpha0 a) j i + R j i
  hjStar := fun _ _ => hTau
  hAccept := fun a ha => by
    have hBndA : AlphaBounded p (bumpRowCol0 Alpha0 a) := by
      intro r hr c hc
      unfold bumpRowCol0
      have h0 := hAlpha0 r hr c hc
      have hInt := hInterior a ha
      by_cases hrc : r = a ∧ c = 0
      · obtain ⟨rfl, rfl⟩ := hrc; simp only [and_self, ↓reduceIte]; omega
      · simp only [hrc, ↓reduceIte]; exact h0
    exact (honest_zk_masked_gram_complete p spec bMask bProjMask A J W R
      (bumpRowCol0 Alpha0 a) (by omega) hBa hb0 hbMask hBndA hCone hNorm hMaskNorm hProjW hProjR).1
  hOtherRows := fun a _ b _ hba => by
    unfold bumpRowCol0; simp [hba]
  hDeltaNe := fun a _ => by
    unfold bumpRowCol0; simp only [and_self, ↓reduceIte]; omega
  hDeltaBnd := fun a _ => by
    unfold bumpRowCol0; simp only [and_self, ↓reduceIte]; omega
  hCoprime := fun a _ => by
    have h1 : (bumpRowCol0 Alpha0 a a 0 - Alpha0 a 0).natAbs = 1 := by
      unfold bumpRowCol0; simp only [and_self, ↓reduceIte]; omega
    rw [h1]; exact Nat.gcd_one_left p.q
  hShortLift := fun a ha => by
    have hdelta1 : bumpRowCol0 Alpha0 a a 0 - Alpha0 a 0 = 1 := by
      unfold bumpRowCol0; simp only [and_self, ↓reduceIte]; omega
    have hwBarEq : ∀ i, (honestFold p W (bumpRowCol0 Alpha0 a) 0 i + R 0 i) -
        (honestFold p W Alpha0 0 i + R 0 i) = W a i := by
      intro i
      have hsub : honestFold p W (bumpRowCol0 Alpha0 a) 0 i - honestFold p W Alpha0 0 i =
          sumR p.K (fun r => W r i * (bumpRowCol0 Alpha0 a r 0 - Alpha0 r 0)) := by
        unfold honestFold; rw [← sumR_sub_ext]
        apply sumR_congr_ext; intro r _; rw [Int.mul_sub]
      have hunit : sumR p.K (fun r => W r i * (bumpRowCol0 Alpha0 a r 0 - Alpha0 r 0)) = W a i := by
        rw [sumR_extract_one_comp p.K a ha]
        have h0_rest : sumR p.K (fun r => if r = a then 0 else W r i * (bumpRowCol0 Alpha0 a r 0 - Alpha0 r 0)) =
            sumR p.K (fun _ => 0) := by
          apply sumR_congr_ext; intro r _
          by_cases hra : r = a
          · simp [hra]
          · simp only [hra, ↓reduceIte, bumpRowCol0, false_and]; omega
        have hz0 : ∀ n, sumR n (fun _ => (0 : Int)) = 0 := by intro n; induction n <;> simp_all [sumR]
        rw [h0_rest, hz0, hdelta1]; omega
      omega
    have hLiftEq : ∀ i, i < p.M →
        extractCenteredLift p.q (bumpRowCol0 Alpha0 a a 0 - Alpha0 a 0)
          (fun k => (honestFold p W (bumpRowCol0 Alpha0 a) 0 k + R 0 k) -
                    (honestFold p W Alpha0 0 k + R 0 k)) i = W a i := by
      intro i hi
      unfold extractCenteredLift
      dsimp only
      rw [hdelta1, hwBarEq i]
      have hcop1 : Nat.gcd (1 : Int).natAbs p.q = 1 := Nat.gcd_one_left p.q
      obtain ⟨m1, hm1⟩ := modInv_mul_dvd_sub_one 1 p.q hcop1
      obtain ⟨mc, hmc⟩ := ctrMod_dvd_sub p.q (modInv 1 p.q * W a i)
      have hdvd : (p.q : Int) ∣ (ctrMod p.q (modInv 1 p.q * W a i) - W a i) := by
        refine ⟨mc + m1 * W a i, ?_⟩
        have h1 : (1 : Int) * modInv 1 p.q - 1 = (p.q : Int) * m1 := hm1
        have h2 : ctrMod p.q (modInv 1 p.q * W a i) - modInv 1 p.q * W a i = (p.q : Int) * mc := hmc
        calc ctrMod p.q (modInv 1 p.q * W a i) - W a i
            = (ctrMod p.q (modInv 1 p.q * W a i) - modInv 1 p.q * W a i) +
              ((1 * modInv 1 p.q - 1) * W a i) := by grind only
          _ = (p.q : Int) * mc + ((p.q : Int) * m1) * W a i := by rw [h2, h1]
          _ = (p.q : Int) * (mc + m1 * W a i) := by grind only
      have hw_abs := abs_le_of_sq_le (W a i) p.beta0 hb0
        (Int.le_trans (coord_sq_le_sq p.M (W a) i hi) (hNorm a ha))
      exact ctrMod_eq_of_dvd_sub p.q _ (W a i) (by omega)
        (ctrMod_two_mul_abs_lt p.q _ hq3 hOdd) (by omega) hdvd
    have hsqEq : sq p.M (extractCenteredLift p.q (bumpRowCol0 Alpha0 a a 0 - Alpha0 a 0)
        (fun k => (honestFold p W (bumpRowCol0 Alpha0 a) 0 k + R 0 k) -
                  (honestFold p W Alpha0 0 k + R 0 k))) = sq p.M (W a) := by
      unfold sq
      apply sumR_congr_ext; intro i hi
      rw [hLiftEq i hi]
    dsimp only
    rw [hsqEq]
    have hthSq : p.beta0 * p.beta0 < p.theta * p.theta := by
      have h1 : p.beta0 * p.beta0 ≤ p.beta0 * p.theta :=
        Int.mul_le_mul_of_nonneg_left (by omega) hb0
      have h2 : p.beta0 * p.theta < p.theta * p.theta :=
        Int.mul_lt_mul_of_pos_right hBetaTheta (by omega)
      omega
    exact Int.lt_of_le_of_lt (hNorm a ha) hthSq

end PositiveConeGram.Composition
