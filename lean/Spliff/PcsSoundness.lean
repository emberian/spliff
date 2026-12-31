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

/-! ## LogUp extraction

The single-plane theorem uses the cleared response directly. The
two-plane theorem checks a committed, interleaved vector before its
column fold. Both give the exact planes consumed by the parent fork.
The latter assumes the linear opening tie and the batched fractional
identity from the masked sumchecks. -/

namespace Spliff.FastHidingPcs.LogUp

open PositiveConeGram.SchwartzZippel Spliff.SingleRingZeroBridge Spliff.UnifiedProtocol

set_option autoImplicit false
set_option maxHeartbeats 600000

variable {rank width riceK tableSize n cap depth rangeBound : Nat}
  {term : Fin rank → Fin width → R60} {A : Stepped.Matrix}

/-- Squared norm allowance for a pair of data and identity responses.
The Rice parameter governs the response check, independently of the
signed interval used for the extracted data. -/
def responseBound (width rank riceK : Nat) := 2 * (width + rank) * 64 * 2^(2 * riceK)

/-- Unchecked leaf. Only the first `data` rings enter LogUp. The remaining
key columns, including the auxiliary masks, have no digit constraint. -/
structure Leaf (term : Fin rank → Fin width → R60) (riceK tableSize n : Nat) where
  data : Nat
  offset : Nat
  fits : offset + n ≤ data
  capacity : data + PCS_RANK_FAST ≤ LEAF_RINGS_STEPPED
  root : Fin rank → R60
  fork : WhiteoutResponses rank width data term root (responseBound width rank riceK)
  mult : Fin tableSize → F

namespace Leaf

variable (l : Leaf term riceK tableSize n)

/-- The entries are the cleared *field* coefficients of this very fork. -/
def entries : List F :=
  (List.finRange l.data).flatMap fun i =>
    (List.finRange 64).map (l.fork.witness (i.castLE l.fork.dataLeWidth))

theorem entries_length : l.entries.length = l.data * 64 := by
  rw [entries, List.length_flatMap]
  simp only [List.length_map, List.length_finRange]
  change ((List.finRange l.data).map (Function.const _ 64)).sum = _
  rw [List.map_const, List.sum_replicate_nat, List.length_finRange]

theorem entries_short : l.entries.length < P60 := by
  rw [entries_length]
  have h := l.capacity
  change l.data + 12 ≤ 1152 at h
  unfold P60
  omega

def Accepts (rangeBound : Nat) (γ : E4) : Prop :=
  ∃ mask, check rangeBound l.entries l.mult mask γ = true

def Ranged (rangeBound : Nat) : Prop :=
  ∀ i k, -(rangeBound : Int) ≤ l.fork.signed i k ∧ l.fork.signed i k < (rangeBound : Int)

/-- Keep the half-open bound on every coefficient, including the offset
prefix. A successful draw alone cannot imply this deterministic conclusion. -/
theorem range_except (size : tableSize = 2 * rangeBound) (small : rangeBound ≤ P60 / 2)
    (S : List E4) (nd : S.Nodup) :
    ∃ bad : List E4, bad.Nodup ∧ bad.length ≤ l.data * 64 + tableSize ∧
      ∀ γ ∈ S, γ ∉ bad → l.Accepts rangeBound γ → l.Ranged rangeBound := by
  obtain ⟨bad, unique, count, sound⟩ := LogUp.range_except size small l.entries
    l.entries_short l.mult S nd
  rw [l.entries_length, ← size] at count
  refine ⟨bad, unique, count, ?_⟩
  rintro γ mem good ⟨mask, ok⟩ i k
  apply sound γ mem good mask ok
  exact List.mem_flatMap.mpr ⟨i, List.mem_finRange i,
    List.mem_map_of_mem (List.mem_finRange k)⟩

def planes : Stepped.Planes n :=
  fun i k => layerDigit false (l.fork.signed ⟨l.offset + i.val, by have := l.fits; omega⟩ k)

/-- Supply the legacy extractor's bound using the stronger LogUp result. -/
def toStepped (fits : rangeBound ≤ 16384) (valid : l.Ranged rangeBound) :
    Stepped.Leaf term (responseBound width rank riceK) n :=
  ⟨l.data, l.offset, l.fits, l.capacity, l.root, l.fork, fun i k => by
    have := valid i k
    omega⟩

/-- Exact signed recomposition and opening of the same terminal commitment.
The output planes can be used as either child of a quaternary fork. -/
theorem extract (size : tableSize = 2 * rangeBound) (fits : rangeBound ≤ 16384)
    (S : List E4) (nd : S.Nodup) :
    ∃ bad : List E4, bad.Nodup ∧ bad.length ≤ l.data * 64 + tableSize ∧
      ∀ γ ∈ S, γ ∉ bad → l.Accepts rangeBound γ →
      ∃ valid : l.Ranged rangeBound, Stepped.Valid l.planes ∧
        (∀ i k, DigitMode.twoBit.recomposeFold (l.planes i k) =
          l.fork.signed ⟨l.offset + i.val, by have := l.fits; omega⟩ k) ∧
        (let B := responseBound width rank riceK
         (l.toStepped fits valid).Opened B (2 * (2 * (B + B) + 256 * 256 * B))) := by
  obtain ⟨bad, unique, count, sound⟩ := l.range_except size (Nat.le_trans fits (by decide)) S nd
  refine ⟨bad, unique, count, fun γ mem good ok => ?_⟩
  have valid := sound γ mem good ok
  let leaf := l.toStepped fits valid
  obtain ⟨digits, opened⟩ := leaf.extract (alt := responseBound width rank riceK) (Nat.le_refl _)
  exact ⟨valid, digits, fun i k => (leaf.planes_exact i k).2, opened⟩

end Leaf

/-! ### Interleaved two-plane tail

The range check is on the committed, unfolded columns. The terminal
Whiteout response opens their ring fold. In particular there is
no assumption that a coefficient of that fold is a 12-bit integer. -/

def highBound (narrow : Bool) : Nat := if narrow then 4 else 8

def recompose (lo hi : F) : Int := centeredF60 lo + 4096 * centeredF60 hi + 2048

theorem recompose_range {narrow : Bool} {lo hi : F}
    (low : InRange 2048 lo) (high : InRange (highBound narrow) hi) :
    let b : Int := if narrow then 16384 else 32768;
    -b ≤ recompose lo hi ∧ recompose lo hi < b := by
  cases narrow <;> simp [InRange, highBound, recompose] at * <;> omega

/-- Every signed input in the target interval has a unique low and high
integer digit. In particular the negative endpoint is included. -/
theorem split_exact (x : Int) (narrow : Bool)
    (hx : let b : Int := if narrow then 16384 else 32768; -b ≤ x ∧ x < b) :
    let lo := x % 4096 - 2048;
    let hi := x / 4096;
    -2048 ≤ lo ∧ lo < 2048 ∧ -(highBound narrow : Int) ≤ hi ∧ hi < (highBound narrow : Int) ∧
    lo + 4096 * hi + 2048 = x ∧
    ∀ a b : Int, -2048 ≤ a → a < 2048 → a + 4096 * b + 2048 = x → a = lo ∧ b = hi := by
  refine ⟨?_, ?_, ?_, ?_, ?_, fun a b ha hb h => ?_⟩
  all_goals cases narrow <;> simp [highBound] at * <;> omega

/-! ### Fraction tree used by the masked reduction -/

/-- The relation records the exact input order and both outputs of every
merge. The proof works for any parenthesization of the padded vector. -/
inductive FractionTree (γ : E4) : List Row → E4 → E4 → Prop where
  | input (x : F) (c : E4) : FractionTree γ [(x, c)] c (γ + embedF4 x)
  | join {xs ys : List Row} {a b c d : E4} :
      FractionTree γ xs a b → FractionTree γ ys c d →
      FractionTree γ (xs ++ ys) (a * d + c * b) (b * d)

open Lean.Grind

private theorem sum_append (γ : E4) (xs ys : List Row) :
    fracSum γ (xs ++ ys) = fracSum γ xs + fracSum γ ys := by
  induction xs with
  | nil => rw [List.nil_append, fracSum]; grind only
  | cons x xs ih =>
    cases x
    rw [List.cons_append, fracSum, ih, fracSum]
    grind only

theorem FractionTree.correct {γ a b : E4} {rows : List Row}
    (tree : FractionTree γ rows a b) (outside : γ ≠ embedF4 γ.a.a) :
    b ≠ 0 ∧ a = fracSum γ rows * b := by
  induction tree with
  | input x c =>
    have ne : γ + embedF4 x ≠ 0 := by
      intro e
      have eq : γ = embedF4 (-x) := by rw [embedF4_neg]; grind only
      exact outside (by rw [eq]; rfl)
    refine ⟨ne, ?_⟩
    rw [fracSum, fracSum, Semiring.add_zero, Semiring.mul_assoc,
      (invE4_spec _ ne).1, Semiring.mul_one]
  | join _ _ left right =>
    refine ⟨fun eq => right.1 (Domain.cancel left.1 eq), ?_⟩
    rw [sum_append, left.2, right.2]
    grind only

private def scaleRows (a : E4) (rows : List Row) :=
  rows.map fun r => (r.1, a * r.2)

private theorem sum_scale (γ a : E4) (rows : List Row) :
    fracSum γ (scaleRows a rows) = a * fracSum γ rows := by
  unfold scaleRows
  induction rows with
  | nil => rw [List.map_nil, fracSum, Semiring.mul_zero]
  | cons r rows ih =>
    cases r
    rw [List.map_cons, fracSum, ih, fracSum]
    grind only

private theorem sum_padding (γ : E4) (padding : Nat) :
    fracSum γ (List.replicate padding (0, 0)) = 0 := by
  induction padding with
  | zero => rfl
  | succ n ih =>
    rw [List.replicate_succ, fracSum, ih, Semiring.zero_mul, Semiring.add_zero]

private theorem sum_interleaved (γ α : E4) (low high : Nat → F) (indices : List Nat) :
    fracSum γ (indices.flatMap fun i => [(low i, 1), (high i, α)]) =
      fracSum γ (witnessRows (indices.map low)) +
      α * fracSum γ (witnessRows (indices.map high)) := by
  unfold witnessRows
  induction indices with
  | nil => simp only [List.flatMap_nil, List.map_nil, fracSum]; grind only
  | cons i is ih =>
    simp only [List.flatMap_cons, List.cons_append, List.nil_append, List.map_cons, fracSum, ih]
    grind only

variable {column : Nat}

/-- `words` contains the adjacent low/high pairs followed by two limbs per
histogram count and the pad bank. `logical` includes linear mask rings.
`tie` is the opening equation after the linear reduction. The separate
mask starts after the data prefix, at the blind bank. -/
structure Tail (term : Fin rank → Fin width → R60) (riceK column n : Nat) where
  logical : Nat
  offset : Nat
  fits : offset + n ≤ logical
  short : logical * 64 < P60
  narrow : Bool
  words : Nat → F
  cols : Nat
  positive : 0 < cols
  capacity : 2 * (logical * 64 + 4096 + 2 * highBound narrow) ≤ cols * column * 64
  coins : Fin cols → R60
  root : Fin rank → R60
  fork : WhiteoutResponses rank width column term root (responseBound width rank riceK)
  tie : ∀ i : Fin column, fork.witness (i.castLE fork.dataLeWidth) =
    if cols = 1 then fun k => words (i.val * 64 + k.val)
    else dotR60 coins (fun j t => words ((j.val * column + i.val) * 64 + t.val))

namespace Tail

variable (l : Tail term riceK column n)

def plane (bit : Nat) : List F :=
  (List.range (l.logical * 64)).map fun i => l.words (2 * i + bit)

def count (i : Nat) : F :=
  let j := 2 * (l.logical * 64 + i)
  l.words j + 4096 * l.words (j + 1)

def accept (p : E4 × E4) : Bool :=
  batchCheck 2048 (highBound l.narrow) (l.plane 0) (l.plane 1)
    (fun i : Fin 4096 => l.count i.val)
    (fun i : Fin (2 * highBound l.narrow) => l.count (4096 + i.val)) 0 p.1 p.2

/-- The private tree interleaves digits, debits the low and high histograms
in order, then fills the unused domain with 0/γ. -/
def rows (α : E4) (padding : Nat) : List Row :=
  ((List.range (l.logical * 64)).flatMap fun i =>
    [(l.words (2 * i), 1), (l.words (2 * i + 1), α)]) ++
  scaleRows (-1) (tableRows 2048 (fun i : Fin 4096 => l.count i.val)) ++
  scaleRows (-α) (tableRows (highBound l.narrow)
    (fun i : Fin (2 * highBound l.narrow) => l.count (4096 + i.val))) ++
  List.replicate padding (0, 0)

theorem rows_length (α : E4) (padding : Nat) :
    (l.rows α padding).length =
      2 * l.logical * 64 + (4096 + 2 * highBound l.narrow) + padding := by
  simp only [rows, scaleRows, tableRows, List.length_append, List.length_map, List.length_finRange,
    List.length_flatMap, List.length_cons, List.length_nil, List.length_replicate]
  rw [show ((List.range (l.logical * 64)).map (fun _ => 0 + 1 + 1)).sum = l.logical * 64 * 2 by
    change ((List.range (l.logical * 64)).map (Function.const _ 2)).sum = _
    rw [List.map_const, List.sum_replicate_nat, List.length_range]]
  omega

/-- A vanishing numerator after removing the shared additive pad implies
the weighted residue check, without assuming the tree denominator is a unit. -/
theorem accept_of_root {p : E4 × E4} {padding : Nat} {num den mask : E4}
    (outside : p.1 ≠ embedF4 p.1.a.a) (weight : p.2 ≠ 0)
    (tree : FractionTree p.1 (l.rows p.2 padding) num den)
    (root : num + mask = mask) : l.accept p = true := by
  obtain ⟨nz, eq⟩ := tree.correct outside
  have zero : fracSum p.1 (l.rows p.2 padding) = 0 := by
    apply Domain.cancel nz
    rw [CommSemiring.mul_comm, ← eq]
    grind only
  simp only [rows, sum_append, sum_scale, sum_padding] at zero
  have inter := sum_interleaved p.1 p.2 (fun i => l.words (2 * i))
    (fun i => l.words (2 * i + 1)) (List.range (l.logical * 64))
  rw [inter] at zero
  unfold accept batchCheck
  apply _root_.decide_eq_true
  refine ⟨outside, weight, ?_⟩
  simp only [residual, plane, Nat.add_zero]
  grind only

def Ranged : Prop :=
  (∀ x ∈ l.plane 0, InRange 2048 x) ∧
  (∀ x ∈ l.plane 1, InRange (highBound l.narrow) x)

open Classical in
noncomputable def exceptions (S : List E4) : List (E4 × E4) :=
  if l.Ranged then [] else (draws S).filter l.accept

theorem exceptions_count (S : List E4) (nd : S.Nodup) :
    (l.exceptions S).length ≤ (l.logical * 64 + 4096 + 1) * S.length := by
  unfold exceptions
  split
  · exact Nat.zero_le _
  · next bad =>
    have hb : highBound l.narrow ≤ 8 := by unfold highBound; split <;> decide
    have plen (j : Nat) : (l.plane j).length = l.logical * 64 := by simp [plane]
    have len (j : Nat) : (l.plane j).length < P60 := (plen j).symm ▸ l.short
    have cap := batch_count (show 4096 = 2 * 2048 by decide) (rfl : 2 * highBound l.narrow = _)
      (by decide) (Nat.le_trans hb (by decide)) _ _ (len 0) (len 1)
      (fun i => l.count i.val) (fun i => l.count (4096 + i.val)) (fun _ _ => 0) bad S nd
    rw [plen 0, plen 1, Nat.max_eq_left (by omega)] at cap
    exact cap

theorem range_of_accept {S : List E4} {p : E4 × E4} (mem : p ∈ draws S)
    (ok : l.accept p = true) (good : p ∉ l.exceptions S) : l.Ranged := by
  apply Classical.byContradiction
  intro bad
  apply good
  rw [exceptions, ite_eq_right bad]
  exact List.mem_filter.mpr ⟨mem, ok⟩

def value (i : Nat) : Int := recompose (l.words (2 * i)) (l.words (2 * i + 1))

theorem value_range (checked : l.Ranged) (i : Nat) (lt : i < l.logical * 64) :
    let b : Int := if l.narrow then 16384 else 32768;
    -b ≤ l.value i ∧ l.value i < b := by
  exact recompose_range
    (checked.1 _ (List.mem_map.mpr ⟨i, List.mem_range.mpr lt, by rw [Nat.add_zero]⟩))
    (checked.2 _ (List.mem_map.mpr ⟨i, List.mem_range.mpr lt, rfl⟩))

def parent (i : Fin n) (k : Fin 64) := l.value ((l.offset + i.val) * 64 + k.val)

def planes : Stepped.Planes n := fun i k => layerDigit false (l.parent i k)

theorem planes_exact (checked : l.Ranged) (i : Fin n) (k : Fin 64) :
    (∀ p, p < 8 → IsDigit2Int (l.planes i k p)) ∧
    DigitMode.twoBit.recomposeFold (l.planes i k) = l.parent i k := by
  have h := l.value_range checked ((l.offset + i.val) * 64 + k.val) (by have := l.fits; omega)
  change (let b : Int := if l.narrow then 16384 else 32768;
          -b ≤ l.parent i k ∧ l.parent i k < b) at h
  obtain ⟨hd, _, eq⟩ := layer_digits_exact false (l.parent i k) (by
    cases hn : l.narrow <;> simp [hn] at h ⊢ <;> omega)
  have shift (d : Nat → Int) :
      DigitMode.twoBit.recomposeFold d = recomposeCentered2Bit 8 d + 10922 := by
    simp [DigitMode.recomposeFold, recomposeSigned2Bit, recomposeUnsigned2Bit,
      recomposeCentered2Bit, sumR]
    omega
  exact ⟨hd, (shift _).trans eq⟩

theorem exceptions_error (S : List E4) (nd : S.Nodup) (full : S.length = P60 ^ 4) :
    Frac.ofDiv (l.exceptions S).length (draws S).length ≤
      Frac.ofDiv (l.logical * 64 + 4096 + 1) (P60 ^ 4) := by
  have count := l.exceptions_count S nd
  rw [full] at count
  rw [draws_length, full, Frac.le_def]
  have pos : 0 < P60 ^ 4 := by decide
  simp only [Frac.ofDiv, dite_eq_left pos, dite_eq_left (Nat.mul_pos pos pos)]
  rw [← Nat.mul_assoc]
  exact Nat.mul_le_mul_right _ count

open Spliff.PaperProofs

/-- The same Whiteout pair opens the terminal root. The signed words from
that pair are exactly the folded columns specified in `Tail.tie`. The
quaternary parent sees the recomposed digits before this fold. -/
def Opened : Prop :=
  let f := l.fork
  let B := responseBound width rank riceK
  l.Ranged ∧
  (∀ i k, DigitMode.twoBit.recomposeFold (l.planes i k) = l.parent i k) ∧
  (∀ i, intToRq P60 64 (f.signed i) = f.witness (i.castLE f.dataLeWidth)) ∧
  (∀ r, (fun k => dotR60 (term r) f.witness k + f.error r k) = l.root r) ∧
  (∀ (x : Fin width → Fin 64 → Int) (e : Fin rank → Fin 64 → Int),
    l2Sq x e ≤ B →
    (∀ r, (fun k => dotR60 (term r) (fun i => intToRq P60 64 (x i)) k +
      intToRq P60 64 (e r) k) = l.root r) →
    ((∃ i, intToRq P60 64 (x i) ≠ f.witness i) ∨ (∃ r, intToRq P60 64 (e r) ≠ f.error r)) →
    ∃ col : LeafWhiteoutMsisCollision rank width term (2 * (2 * (B + B) + 256 * 256 * B)),
      col.v1 = f.gapData x ∧ col.v2 = f.gapError e)

theorem extract {S : List E4} {p : E4 × E4} (mem : p ∈ draws S)
    (ok : l.accept p = true) (good : p ∉ l.exceptions S) :
    Stepped.Valid l.planes ∧ l.Opened := by
  have checked := l.range_of_accept mem ok good
  obtain ⟨opened, agree, bind⟩ := whiteout_response_extract l.fork
  exact ⟨fun i k => (l.planes_exact checked i k).1, checked,
    fun i k => (l.planes_exact checked i k).2, agree, opened, fun x e => bind x e _⟩

end Tail

/-- Each leaf has its own pair of lookup draws. The descendant indices
are the parent fork's two actual response vectors. -/
inductive Chain (A : Stepped.Matrix) (term : Fin rank → Fin width → R60) (riceK column : Nat) :
    Nat → Nat → (n : Nat) → Stepped.Planes n → Type where
  | leaf {cap n : Nat} (l : Tail term riceK column n) (p : E4 × E4) :
      Chain A term riceK column cap 0 n l.planes
  | layer {cap depth n : Nat} (s : Stepped.Shape cap n) (f : Stepped.Fork A s)
      (left : ∀ j, Chain A term riceK column s.r depth s.r (f.wDigits1 j))
      (right : ∀ j, Chain A term riceK column s.r depth s.r (f.wDigits2 j)) :
      Chain A term riceK column cap (depth + 1) n (Stepped.readPlanes s f)

namespace Chain

def All (P : ∀ {j}, Tail term riceK column j → E4 × E4 → Prop) :
    ∀ {cap depth n : Nat} {d : Stepped.Planes n}, Chain A term riceK column cap depth n d → Prop
  | _, _, _, _, .leaf l p => P l p
  | _, _, _, _, .layer _ _ left right => (∀ j, (left j).All P) ∧ (∀ j, (right j).All P)

def Extracted :
    ∀ {cap depth n : Nat} {d : Stepped.Planes n}, Chain A term riceK column cap depth n d → Prop
  | _, _, _, _, .leaf l _ => l.Opened
  | _, _, _, _, .layer s f left right =>
    Stepped.Opened s f ∧ (∀ j, (left j).Extracted) ∧ (∀ j, (right j).Extracted)

variable {d : Stepped.Planes n} (chain : Chain A term riceK column cap depth n d)

theorem map_all {P Q : ∀ {j}, Tail term riceK column j → E4 × E4 → Prop}
    (h : chain.All P) (step : ∀ {j} (l : Tail term riceK column j) p, P l p → Q l p) :
    chain.All Q := by
  induction chain with
  | leaf l p => exact step l p h
  | layer _ _ _ _ ih₁ ih₂ => exact ⟨fun j => ih₁ j (h.1 j), fun j => ih₂ j (h.2 j)⟩

/-- Per-leaf exceptions allow distinct draws in different rewinds. The
numerical bound is per fixed leaf, with no independence claim across forks. -/
theorem bottom_up (S : List E4)
    (checks : chain.All fun l p => p ∈ draws S ∧ l.accept p = true)
    (good : chain.All fun l p => p ∉ l.exceptions S) :
    Stepped.Valid d ∧ chain.Extracted := by
  induction chain with
  | leaf l p => exact l.extract checks.1 checks.2 good
  | layer s f left right ih₁ ih₂ =>
    have l j := ih₁ j (checks.1 j) (good.1 j)
    have r j := ih₂ j (checks.2 j) (good.2 j)
    obtain ⟨digits, opened⟩ := Stepped.layer_opened s f (fun j => (l j).1) (fun j => (r j).1)
    exact ⟨digits, opened, fun j => (l j).2, fun j => (r j).2⟩

theorem errors (S : List E4) (nd : S.Nodup) (full : S.length = P60 ^ 4) :
    chain.All fun l _ => Frac.ofDiv (l.exceptions S).length (draws S).length ≤
      Frac.ofDiv (l.logical * 64 + 4096 + 1) (P60 ^ 4) := by
  induction chain with
  | leaf l p => exact l.exceptions_error S nd full
  | layer _ _ _ _ ih₁ ih₂ => exact ⟨ih₁, ih₂⟩

end Chain

end Spliff.FastHidingPcs.LogUp

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.PcsSoundness.exists_nonzero_kernel_linear
  Spliff.PcsSoundness.exists_nonzero_kernel_dotR60
  Spliff.PcsSoundness.unbounded_pcs_underdetermined_kernel_witness
  Spliff.FastHidingPcs.LogUp.Leaf.range_except
  Spliff.FastHidingPcs.LogUp.Leaf.extract
  Spliff.FastHidingPcs.LogUp.recompose_range
  Spliff.FastHidingPcs.LogUp.split_exact
  Spliff.FastHidingPcs.LogUp.FractionTree.correct
  Spliff.FastHidingPcs.LogUp.Tail.rows_length
  Spliff.FastHidingPcs.LogUp.Tail.accept_of_root
  Spliff.FastHidingPcs.LogUp.Tail.exceptions_count
  Spliff.FastHidingPcs.LogUp.Tail.exceptions_error
  Spliff.FastHidingPcs.LogUp.Tail.planes_exact
  Spliff.FastHidingPcs.LogUp.Tail.extract
  Spliff.FastHidingPcs.LogUp.Chain.bottom_up
  Spliff.FastHidingPcs.LogUp.Chain.errors
