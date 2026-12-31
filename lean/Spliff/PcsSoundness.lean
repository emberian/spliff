import Spliff.FastHidingPcs

/-!
# Constructive Gaussian Elimination and Underdetermined PCS Kernel Witness (Tooth 14)

The deployed rank-12 recursive polynomial commitment (`FastHidingPcs`) enforces per-layer
small-digit vanishing checks (`vanish1Bit_eq_zero_iff`, `vanish2Bit_eq_zero_iff`) so every
extracted intermediate witness satisfies `2 * BETA_INF_2BIT_FOLD < P60`.

1. **`exists_nonzero_kernel_linear`**: Constructive Gaussian elimination over `F = Fin P60`
   yields a non-zero kernel vector `v ≠ 0` with `L v = 0` for every linear map `K < N`.
2. **`exists_nonzero_kernel_dotR60`**: Lifts Gaussian elimination to `R_60` ring matrices
   `A_inner : Fin rank → Fin cols → R60` whenever `rank < cols`.
3. **`unbounded_pcs_underdetermined_kernel_witness` (Tooth 14)**: At `PCS_RANK = 12`
   (`12 * 64 = 768` `F`-equations), any linear commitment over `N > 768` unconstrained field
   coordinates (or `cols > 12` unconstrained `R_60` rings, as at depth `L ≥ 4` without per-layer
   vanishing checks where `2 * (2^{15(L-1)} * B_leaf) > P60`) constructively admits `v ≠ 0` with
   `A · (w + v) = A · w`, showing why `FastHidingPcs`'s per-layer vanishing check is essential.
-/

namespace Spliff.PcsSoundness

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open Spliff.PaperProofs
open Spliff.SingleRingZeroBridge
open Spliff.UnifiedProtocol
open Lean.Grind

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 200000

/-! ## Section 1: Constructive Gaussian Elimination over `F = Fin P60` -/

/-- Standard basis vector `e_j` over `F = Fin P60`. -/
def basisVecF {N : Nat} (j : Fin N) : Fin N → F := fun i => if i = j then 1 else 0

/-- Linear combination `∑_{j < N} x_j • B_j` in `Fin M → F`. -/
def linCombF {N M : Nat} (x : Fin N → F) (B : Fin N → Fin M → F) : Fin M → F :=
  fun m => (List.finRange N).foldr (fun j acc => x j * B j m + acc) 0

private theorem linCombF_add {N M : Nat} (x y : Fin N → F) (B : Fin N → Fin M → F) :
    linCombF (fun j => x j + y j) B = fun m => linCombF x B m + linCombF y B m := by
  funext m; unfold linCombF
  induction List.finRange N with
  | nil => simp
  | cons j js ih => simp only [List.foldr_cons, ih]; grind only

private theorem linCombF_smul {N M : Nat} (c : F) (x : Fin N → F) (B : Fin N → Fin M → F) :
    linCombF (fun j => c * x j) B = fun m => c * linCombF x B m := by
  funext m; unfold linCombF
  induction List.finRange N with
  | nil => simp [Semiring.mul_zero]
  | cons j js ih => simp only [List.foldr_cons, ih]; grind only

private theorem map_linCombF {N M K : Nat} (L : (Fin M → F) → (Fin K → F))
    (hadd : ∀ u w, L (fun i => u i + w i) = fun r => L u r + L w r)
    (hsmul : ∀ c u, L (fun i => c * u i) = fun r => c * L u r)
    (x : Fin N → F) (B : Fin N → Fin M → F) :
    L (linCombF x B) = linCombF x (fun j => L (B j)) := by
  have h0 : L (fun _ => 0) = fun _ => 0 := by
    have hs := hsmul 0 (fun _ => 0)
    have hz1 : (fun _ : Fin M => (0 : F) * 0) = (fun _ => 0) := funext fun _ => Semiring.zero_mul 0
    have hz2 : (fun r : Fin K => (0 : F) * L (fun _ => 0) r) = (fun _ => 0) :=
      funext fun _ => Semiring.zero_mul _
    rw [hz1, hz2] at hs; exact hs
  unfold linCombF
  induction List.finRange N with
  | nil => exact h0
  | cons j js ih => simp only [List.foldr_cons]; rw [hadd, hsmul, ih]

private theorem linCombF_kronecker {N M : Nat} (x : Fin N → F) (B : Fin N → Fin M → F)
    (i0 : Fin N) (m0 : Fin M) (hB : ∀ j : Fin N, B j m0 = if j = i0 then 1 else 0) :
    linCombF x B m0 = x i0 := by
  unfold linCombF
  have hpick : ∀ l : List (Fin N), l.Nodup →
      l.foldr (fun j acc => x j * B j m0 + acc) (0 : F) = if i0 ∈ l then x i0 else 0 := by
    intro l; induction l with
    | nil => intro _; rfl
    | cons y ys ihy =>
      intro hndL; obtain ⟨hny, hndYs⟩ := List.nodup_cons.mp hndL
      simp only [List.foldr_cons, List.mem_cons, ihy hndYs, hB y]
      clear hB ihy hndL hndYs
      by_cases hy : y = i0
      · subst hy; rw [ite_eq_left rfl, ite_eq_right hny, ite_eq_left (.inl rfl)]; grind only
      · simp only [hy, show ¬(i0 = y) from fun e => hy e.symm, ↓reduceIte, false_or,
          Semiring.mul_zero]; grind only
  have hp := hpick (List.finRange N) (List.nodup_finRange N)
  rwa [ite_eq_left (List.mem_finRange i0)] at hp

private theorem pivot_cancel_f (a b c : F) (hbc : b * c = 1) : a + (-(a * b)) * c = 0 := by
  have h1 : (-(a * b)) * c = -(a * (b * c)) := by grind only
  rw [h1, hbc]; clear hbc h1; grind only

private theorem ker_extend_last {K N' : Nat} (L : (Fin (N' + 1) → F) → (Fin (K + 1) → F))
    (hadd : ∀ u w, L (fun i => u i + w i) = fun r => L u r + L w r)
    (hsmul : ∀ c u, L (fun i => c * u i) = fun r => c * L u r)
    (x : Fin N' → F) (B : Fin N' → Fin (N' + 1) → F)
    (hpre : (fun r : Fin K => L (linCombF x B) ⟨r.val, Nat.lt_succ_of_lt r.isLt⟩) = fun _ => 0)
    (hlast : ∀ j : Fin N', L (B j) ⟨K, Nat.lt_succ_self K⟩ = 0) :
    L (linCombF x B) = fun _ => 0 := by
  funext r
  by_cases hrK : r.val < K
  · exact congrFun hpre ⟨r.val, hrK⟩
  · have hrEq : r = ⟨K, Nat.lt_succ_self K⟩ := Fin.ext (by have := r.isLt; dsimp only; omega)
    subst hrEq; rw [map_linCombF L hadd hsmul x B]; unfold linCombF
    induction List.finRange N' with
    | nil => rfl
    | cons y ys ihy => simp only [List.foldr_cons, hlast y, Semiring.mul_zero, ihy, Semiring.add_zero]

/-- Constructive Gaussian elimination over `F = Fin P60`: every `F`-linear map
`L : (Fin N → F) → (Fin K → F)` with `K < N` admits a non-zero vector `v` with `L v = 0`. -/
theorem exists_nonzero_kernel_linear :
    ∀ (K N : Nat), K < N →
      ∀ (L : (Fin N → F) → (Fin K → F)),
        (∀ u w, L (fun i => u i + w i) = fun r => L u r + L w r) →
        (∀ c u, L (fun i => c * u i) = fun r => c * L u r) →
        ∃ v : Fin N → F, (∃ i : Fin N, v i ≠ 0) ∧ L v = fun _ => 0
  | 0, N, hKN, _, _, _ =>
    ⟨basisVecF ⟨0, hKN⟩, ⟨⟨0, hKN⟩, by unfold basisVecF; rw [ite_eq_left rfl]; decide⟩,
      funext fun r => Fin.elim0 r⟩
  | _ + 1, 0, hKN, _, _, _ => by omega
  | K + 1, N' + 1, hKN, L, hadd, hsmul => by
    have hlt : K < N' := by omega
    let lastK : Fin (K + 1) := ⟨K, Nat.lt_succ_self K⟩
    by_cases hpiv : ∃ p : Fin (N' + 1), L (basisVecF p) lastK ≠ 0
    · obtain ⟨p, hp⟩ := hpiv
      let invP : F := invFq P60 (L (basisVecF p) lastK)
      have hinvP : invP * L (basisVecF p) lastK = 1 :=
        (invFq_spec P60 (by decide) (by decide) lucas60.2 _ hp).1
      let skipP (j : Fin N') : Fin (N' + 1) :=
        if j.val < p.val then ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩
        else ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩
      have hskipNe (j : Fin N') : skipP j ≠ p := by
        intro h; have hv := congrArg Fin.val h; dsimp only [skipP] at hv
        by_cases hltP : j.val < p.val <;> simp only [hltP, ↓reduceIte] at hv <;> omega
      have hskipInj (j1 j2 : Fin N') (h : skipP j1 = skipP j2) : j1 = j2 := by
        apply Fin.ext; have hv := congrArg Fin.val h; dsimp only [skipP] at hv
        by_cases h1 : j1.val < p.val <;> by_cases h2 : j2.val < p.val <;>
          simp only [h1, h2, ↓reduceIte] at hv <;> omega
      let B (j : Fin N') : Fin (N' + 1) → F :=
        fun i => basisVecF (skipP j) i + (-(L (basisVecF (skipP j)) lastK * invP)) * basisVecF p i
      have hBLast (j : Fin N') : L (B j) lastK = 0 := by
        have h1 := congrFun (hadd (basisVecF (skipP j))
          (fun i => (-(L (basisVecF (skipP j)) lastK * invP)) * basisVecF p i)) lastK
        have h2 := congrFun (hsmul (-(L (basisVecF (skipP j)) lastK * invP)) (basisVecF p)) lastK
        dsimp only [B]; rw [h1, h2]; exact pivot_cancel_f _ _ _ hinvP
      let L' (x : Fin N' → F) (r : Fin K) : F :=
        L (linCombF x B) ⟨r.val, Nat.lt_succ_of_lt r.isLt⟩
      obtain ⟨x, ⟨i0, hxi0⟩, hL'0⟩ := exists_nonzero_kernel_linear K N' hlt L'
        (fun u w => by funext r; dsimp only [L']; rw [linCombF_add, hadd])
        (fun c u => by funext r; dsimp only [L']; rw [linCombF_smul, hsmul])
      refine ⟨linCombF x B, ⟨skipP i0, ?_⟩, ker_extend_last L hadd hsmul x B hL'0 hBLast⟩
      rw [linCombF_kronecker x B i0 (skipP i0)]; exact hxi0
      intro j; dsimp only [B, basisVecF]
      rw [ite_eq_right (hskipNe i0), Semiring.mul_zero, Semiring.add_zero]
      by_cases hji : j = i0
      · subst hji; rw [ite_eq_left rfl, ite_eq_left rfl]
      · rw [ite_eq_right (fun e => hji (hskipInj j i0 e.symm)), ite_eq_right hji]
    · have hall0 : ∀ p : Fin (N' + 1), L (basisVecF p) lastK = 0 :=
        fun p => Classical.byContradiction fun ne => hpiv ⟨p, ne⟩
      let B (j : Fin N') : Fin (N' + 1) → F := basisVecF ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩
      let L' (x : Fin N' → F) (r : Fin K) : F :=
        L (linCombF x B) ⟨r.val, Nat.lt_succ_of_lt r.isLt⟩
      obtain ⟨x, ⟨i0, hxi0⟩, hL'0⟩ := exists_nonzero_kernel_linear K N' hlt L'
        (fun u w => by funext r; dsimp only [L']; rw [linCombF_add, hadd])
        (fun c u => by funext r; dsimp only [L']; rw [linCombF_smul, hsmul])
      let idx0 : Fin (N' + 1) := ⟨i0.val, Nat.lt_succ_of_lt i0.isLt⟩
      refine ⟨linCombF x B, ⟨idx0, ?_⟩,
        ker_extend_last L hadd hsmul x B hL'0 (fun j => hall0 ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩)⟩
      rw [linCombF_kronecker x B i0 idx0]; exact hxi0
      intro j; dsimp only [B, basisVecF, idx0]
      by_cases hji : j = i0
      · subst hji; rw [ite_eq_left rfl, ite_eq_left rfl]
      · have hne : ¬ ((⟨i0.val, Nat.lt_succ_of_lt i0.isLt⟩ : Fin (N' + 1)) =
            ⟨j.val, Nat.lt_succ_of_lt j.isLt⟩) :=
          fun e => hji (Fin.ext (congrArg Fin.val e).symm)
        rw [ite_eq_right hne, ite_eq_right hji]

/-! ## Section 2: Tooth 14 — Underdetermined Rank-12 PCS Kernel Witness without Vanishing Checks -/

private theorem finDotF_add_right {n : Nat} (a x y : Fin n → F) :
    finDotF a (fun j => x j + y j) = finDotF a x + finDotF a y := by
  unfold finDotF
  induction List.finRange n with
  | nil => simp
  | cons j js ih => simp only [List.foldr_cons, ih]; grind only

private theorem finDotF_smul_right {n : Nat} (s : F) (a x : Fin n → F) :
    finDotF a (fun j => s * x j) = s * finDotF a x := by
  unfold finDotF
  induction List.finRange n with
  | nil => simp [Semiring.mul_zero]
  | cons j js ih => simp only [List.foldr_cons, ih]; grind only

private theorem mulRq_add_right_pcs (a x y : R60) :
    mulRq P60 64 a (fun k => x k + y k) = fun k => mulRq P60 64 a x k + mulRq P60 64 a y k := by
  funext k; unfold mulRq; rw [← sumFq_add]
  apply sumFq_congr; intro i hi; clear hi; dsimp only; split <;> grind only

private theorem mulRq_scalar_right_pcs (s : F) (a x : R60) :
    mulRq P60 64 a (fun k => s * x k) = fun k => s * mulRq P60 64 a x k := by
  funext k; unfold mulRq; rw [← sumFq_mul_left]
  apply sumFq_congr; intro i hi; clear hi; dsimp only; split <;> grind only

private theorem dotR60_add_right {width : Nat} (row x y : Fin width → R60) :
    dotR60 row (fun col k => x col k + y col k) =
      fun k => dotR60 row x k + dotR60 row y k := by
  funext k; unfold dotR60
  induction List.finRange width with
  | nil => simp only [List.foldr_nil]; decide
  | cons col ls ih =>
    rw [List.foldr_cons, List.foldr_cons, List.foldr_cons, ih, mulRq_add_right_pcs]; grind only

private theorem dotR60_scalar_right {width : Nat} (s : F) (row x : Fin width → R60) (k : Fin 64) :
    dotR60 row (fun col j => s * x col j) k = s * dotR60 row x k := by
  unfold dotR60
  induction List.finRange width with
  | nil => simp [Semiring.mul_zero]
  | cons col ls ih => rw [List.foldr_cons, List.foldr_cons, mulRq_scalar_right_pcs, ih]; grind only

/-- For any `rank × cols` ring commitment matrix `A_inner` over `R_60` with `rank < cols`,
Gaussian elimination yields an explicit non-zero `v : Fin cols → R60` in `ker(A_inner)`. -/
theorem exists_nonzero_kernel_dotR60 {rank cols : Nat} (hColsGtRank : rank < cols)
    (A_inner : Fin rank → Fin cols → R60) :
    ∃ v : Fin cols → R60,
      (∃ (c : Fin cols) (k : Fin 64), v c k ≠ 0) ∧
      (∀ r : Fin rank, dotR60 (A_inner r) v = zeroRq P60 64) ∧
      (∀ (W_0 : Fin cols → R60) (r : Fin rank),
        dotR60 (A_inner r) (fun c k => W_0 c k + v c k) = dotR60 (A_inner r) W_0) := by
  have hDimLt : rank * 64 < cols * 64 := Nat.mul_lt_mul_of_pos_right hColsGtRank (by decide)
  let unflat (x : Fin (cols * 64) → F) : Fin cols → R60 :=
    fun c k => x ⟨c.val * 64 + k.val, by
      have : (c.val + 1) * 64 ≤ cols * 64 := Nat.mul_le_mul_right 64 c.isLt
      have hk := k.isLt; rw [Nat.succ_mul] at this; omega⟩
  let L (x : Fin (cols * 64) → F) (idx : Fin (rank * 64)) : F :=
    dotR60 (A_inner ⟨idx.val / 64,
        Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))⟩)
      (unflat x) ⟨idx.val % 64, Nat.mod_lt _ (by decide)⟩
  have hLadd (x y : Fin (cols * 64) → F) : L (fun i => x i + y i) = fun idx => L x idx + L y idx := by
    funext idx; dsimp only [L]
    have hunf : unflat (fun i => x i + y i) = fun c k => unflat x c k + unflat y c k := rfl
    rw [hunf, dotR60_add_right]
  have hLsmul (s : F) (x : Fin (cols * 64) → F) : L (fun i => s * x i) = fun idx => s * L x idx := by
    funext idx; exact dotR60_scalar_right s _ (unflat x) _
  obtain ⟨x, ⟨idx0, hnz0⟩, hker0⟩ :=
    exists_nonzero_kernel_linear (rank * 64) (cols * 64) hDimLt L hLadd hLsmul
  let v : Fin cols → R60 := unflat x
  have hkerR (r : Fin rank) : dotR60 (A_inner r) v = zeroRq P60 64 := by
    funext k
    let idx : Fin (rank * 64) := ⟨r.val * 64 + k.val, by
      have : (r.val + 1) * 64 ≤ rank * 64 := Nat.mul_le_mul_right 64 r.isLt
      have hk := k.isLt; rw [Nat.succ_mul] at this; omega⟩
    have h0 := congrFun hker0 idx; dsimp only [L, idx] at h0
    have hdiv : (r.val * 64 + k.val) / 64 = r.val := by have := k.isLt; omega
    have hmod : (r.val * 64 + k.val) % 64 = k.val := by have := k.isLt; omega
    have hrF : (⟨(r.val * 64 + k.val) / 64, by rw [hdiv]; exact r.isLt⟩ : Fin rank) = r := Fin.ext hdiv
    have hkF : (⟨(r.val * 64 + k.val) % 64, by rw [hmod]; exact k.isLt⟩ : Fin 64) = k := Fin.ext hmod
    rw [hrF, hkF] at h0; exact h0
  refine ⟨v, ?_, hkerR, fun W_0 r => ?_⟩
  · refine ⟨⟨idx0.val / 64, Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx0.isLt (Nat.mul_comm _ _))⟩,
      ⟨idx0.val % 64, Nat.mod_lt _ (by decide)⟩, ?_⟩
    dsimp only [v, unflat]
    have heqIdx : (⟨(idx0.val / 64) * 64 + idx0.val % 64,
        by rw [Nat.mul_comm, Nat.div_add_mod]; exact idx0.isLt⟩ : Fin (cols * 64)) = idx0 := by
      apply Fin.ext; dsimp only; rw [Nat.mul_comm, Nat.div_add_mod]
    rwa [heqIdx]
  · rw [dotR60_add_right, hkerR r]; funext k; exact Semiring.add_zero _

/-- Bottom-up extracted norm bound at recursion depth `L` without per-layer vanishing checks. -/
def unboundedPcsExtractedNorm (L B_leaf : Nat) : Nat := 2 ^ (15 * (L - 1)) * B_leaf

/-- **Tooth 14 (`unbounded_pcs_underdetermined_kernel_witness`)**:
At `PCS_RANK = 12` (`12 * 64 = 768` `F`-equations), every `768 × N` linear commitment matrix `A`
with `N > 768` unconstrained `F`-coordinates (and every `12 × cols` `R_60` commitment matrix with
`cols > 12`) constructively admits a non-zero kernel vector `v ≠ 0` leaving commitments invariant;
omitting per-layer small-digit vanishing checks wraps extracted bounds past `P60` at depth `L ≥ 4`
(`B_leaf ≥ 2^{28}`), whereas `FastHidingPcs` holds `2 * BETA_INF_2BIT_FOLD < P60`. -/
theorem unbounded_pcs_underdetermined_kernel_witness :
    (FastHidingPcs.PCS_RANK_FAST = 12 ∧
     FastHidingPcs.PCS_RANK_FAST * 64 = 768 ∧
     FastHidingPcs.PCS_RANK_FAST * 64 < FastHidingPcs.R_BLK_FAST * 64) ∧
    (∀ {N : Nat}, FastHidingPcs.PCS_RANK_FAST * 64 < N →
      ∀ (A : Fin (FastHidingPcs.PCS_RANK_FAST * 64) → Fin N → F),
        ∃ v : Fin N → F,
          (∃ j : Fin N, v j ≠ 0) ∧
          (∀ r : Fin (FastHidingPcs.PCS_RANK_FAST * 64), finDotF (A r) v = 0) ∧
          (∀ (w : Fin N → F) (r : Fin (FastHidingPcs.PCS_RANK_FAST * 64)),
            finDotF (A r) (fun j => w j + v j) = finDotF (A r) w)) ∧
    (∀ {cols : Nat}, FastHidingPcs.PCS_RANK_FAST < cols →
      ∀ (A_inner : Fin FastHidingPcs.PCS_RANK_FAST → Fin cols → R60),
        ∃ v : Fin cols → R60,
          (∃ (c : Fin cols) (k : Fin 64), v c k ≠ 0) ∧
          (∀ r : Fin FastHidingPcs.PCS_RANK_FAST, dotR60 (A_inner r) v = zeroRq P60 64) ∧
          (∀ (W_0 : Fin cols → R60) (r : Fin FastHidingPcs.PCS_RANK_FAST),
            dotR60 (A_inner r) (fun c k => W_0 c k + v c k) = dotR60 (A_inner r) W_0)) ∧
    ((∀ (L B_leaf : Nat), 4 ≤ L → 2 ^ 28 ≤ B_leaf →
        2 ^ (15 * 3) * B_leaf ≤ unboundedPcsExtractedNorm L B_leaf ∧
        P60 / 2 < unboundedPcsExtractedNorm L B_leaf ∧
        P60 < 2 * unboundedPcsExtractedNorm L B_leaf) ∧
     FastHidingPcs.BETA_INF_2BIT_FOLD < P60 / 2 ∧
     2 * FastHidingPcs.BETA_INF_2BIT_FOLD < P60) := by
  refine ⟨⟨rfl, by decide, by decide⟩, ?_, fun hCols A_inner => exists_nonzero_kernel_dotR60 hCols A_inner,
    ⟨?_, by decide, by decide⟩⟩
  · intro N hN A
    let L (x : Fin N → F) (r : Fin (FastHidingPcs.PCS_RANK_FAST * 64)) : F := finDotF (A r) x
    obtain ⟨v, hnz, hker⟩ := exists_nonzero_kernel_linear (FastHidingPcs.PCS_RANK_FAST * 64) N hN L
      (fun x y => by funext r; exact finDotF_add_right (A r) x y)
      (fun c x => by funext r; exact finDotF_smul_right c (A r) x)
    refine ⟨v, hnz, fun r => congrFun hker r, fun w r => ?_⟩
    have hv0 : finDotF (A r) v = 0 := congrFun hker r
    rw [finDotF_add_right (A r) w v, hv0]; exact Semiring.add_zero _
  · intro L B_leaf hL hB; unfold unboundedPcsExtractedNorm
    have hpow : 2 ^ (15 * 3) ≤ 2 ^ (15 * (L - 1)) := Nat.pow_le_pow_right (by decide) (by omega)
    have h1 : 2 ^ (15 * 3) * B_leaf ≤ 2 ^ (15 * (L - 1)) * B_leaf := Nat.mul_le_mul_right B_leaf hpow
    have h2 : 2 ^ (15 * 3) * 2 ^ 28 ≤ 2 ^ (15 * 3) * B_leaf := Nat.mul_le_mul_left _ hB
    have hle : 2 ^ 73 ≤ 2 ^ (15 * (L - 1)) * B_leaf :=
      Nat.le_trans (by decide : 2 ^ 73 ≤ 2 ^ (15 * 3) * 2 ^ 28) (Nat.le_trans h2 h1)
    unfold P60; exact ⟨h1, by omega, by omega⟩

end Spliff.PcsSoundness

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.PcsSoundness.exists_nonzero_kernel_linear
  Spliff.PcsSoundness.exists_nonzero_kernel_dotR60
  Spliff.PcsSoundness.unbounded_pcs_underdetermined_kernel_witness
