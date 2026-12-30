import Spliff.UnifiedProtocol

/-!
# `Spliff.CoSpliff` — Constant-Round Post-Quantum Collaborative Proving (`co-SPLIFF`) & 2-Column Statistical-LHL

Mechanizes the algebraic, privacy, round-complexity, and statistical-hiding foundations of
**3-party Replicated Secret Sharing (`REP3`) collaborative proving (`co-SPLIFF`)** and closes
the **2-column (`columns = 2`) Statistical-LHL 255-subset entropy & TV hiding proof**:

1. **Zero-Communication Local Gram Decomposition (`rep3_local_gram_decomposition`)**:
   Under `REP3` sharing `V = V0 + V1 + V2` of an `N × K` integer matrix (party `p` holds
   `(V_p, V_{(p+1) mod 3})`), the local symmetric cross-term shares
   `G_p = V_pᵀ V_p + V_pᵀ V_{p+1} + V_{p+1}ᵀ V_p` sum elementwise to `Vᵀ V` over `ℤ`
   with `0` length-`N` Beaver triples and `0` `O(N K²)` communication.

2. **Zero-Sum Pairwise PRF Masking & 1-Corruption Perfect Privacy (`rep3_zero_sum_mask_perfect_privacy`)**:
   For pairwise PRF shares `(r01, r12, r20)` and masks `m0 = r01 - r20`, `m1 = r12 - r01`,
   `m2 = r20 - r12`:
   - `m0 + m1 + m2 = 0` gives exact additive reconstruction over both `ℤ` and `ℤ / M ℤ`;
   - Fixing corrupted party `0`'s pair `(r01, r20)`, corrupted share `x0`, and target sum `S`,
     the map `r12 ↦ (m1 + x1, m2 + x2)` is determined uniquely on the line `y1 + y2 = S - y0`
     and induces an explicit two-sided bijection (`OnePreimage`) with a witness-free simulator
     over both `ℤ` and every finite modulus `ℤ / M ℤ` (`0 < M`), proving `0` statistical
     leakage beyond `S` and party `0`'s existing shares.

3. **Zero-Communication Column Folding & REP3 Degree-2 Sumcheck Decomposition
   (`rep3_column_fold_commutes`, `rep3_quadratic_round_poly_decomposition`)**:
   - Local integer column folding `(W0 + W1 + W2) · Alpha = W0·Alpha + W1·Alpha + W2·Alpha`
     shrinks `K → τ` columns locally (`0` communication) while preserving the `REP3` invariant
     and folded Gram consistency `(W α)ᵀ (W α) = αᵀ (Wᵀ W) α`.
   - Over any `CommRing R` (in particular `Slot.E` and `Fp3`), each degree-2 sumcheck round
     polynomial decomposes into `3` local cross-term quadratics (`3` ring elements per party
     per row round, `0` Beaver triples, saving all `log₂ K` column rounds), and verifier
     challenge folding preserves the `REP3` sharing with `0` communication.

4. **Single-Round Deterministic Abort-Free Terminal Opening (`cospliff_abort_free_lhl_opening_completeness`)**:
   Under additive mask sharing `y = y0 + y1 + y2` and witness sharing `x = x0 + x1 + x2`,
   `z_p = y_p + c * x_p` reconstructs `z = y + c * x` and satisfies
   `A_term * (z0 + z1 + z2) ≡ (w0 + w1 + w2) + c * (T0 + T1 + T2) (mod P60)` in **1 single
   deterministic abort-free round** (with per-party verification for in-band fault localization),
   and aggregate norm `‖z0 + z1 + z2‖_∞ ≤ 3 * B_party` fits cleanly inside `StatisticalLhlZk72`
   (both 1-column `k = 26` and 2-column `k = 30`) with zero `P60` wraparound.

5. **2-Column (`columns = 2`) Statistical-LHL 255-Subset Entropy & TV Hiding Proof
   (`stat_lhl_two_col_92_all_255_subsets_bound`, `two_col_92_pm60_statistical_hiding`)**:
   In 2-column `hop`, `2 × 24` root rings + `3` diagonal tie rings + `6` cross-tie rings
   `= 57` released rings (`57 * 8 * s' * 60` capacity bits on a nonempty CRT slot subset of
   size `1 ≤ s' ≤ 8`). With `92` base secret rings + `14` pad/tie mask rings `= 106` uniform
   18-bit rings per column (`2 × 106 = 212` rings total), proves `entropy(s') - capacity(s') ≥ 256 + 8`
   for every nonempty CRT support `S` (`1 ≤ s' ≤ 8`, even deducting all `24` or `36` zeroed
   constant-term tie-mask digits) and closes the full finite statistical LHL total-variation
   bound `TV < 2^{-128}`.
-/

namespace Spliff.CoSpliff

open Lean.Grind
open PositiveConeGram.Gates PositiveConeGram.Gadgets PositiveConeGram.SchwartzZippel
open Spliff.PaperProofs Spliff.SingleRingZeroBridge Spliff.UnifiedProtocol Spliff.ZK

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

/-! ## Common finite-sum helpers over `ℤ` and `CommRing` -/

private theorem finSum_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩), h ⟨n, Nat.lt_succ_self n⟩]

private theorem finSum_add {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    omega

private theorem finSum_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩), Int.mul_add]

private theorem finSum_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩), Int.add_mul]

private theorem finSum_swap {m n : Nat} (f : Fin m → Fin n → Int) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    clear f
    induction n with
    | zero => rfl
    | succ n ihn => simp only [finSum, ← ihn]; rfl
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i j => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ j), ← finSum_add]

private theorem finSum_le {n : Nat} (f g : Fin n → Int) (h : ∀ i, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    have h1 := ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    have h2 := h ⟨n, Nat.lt_succ_self n⟩
    omega

private theorem finSum_const_int (n : Nat) (c : Int) :
    finSum (fun _ : Fin n => c) = (n : Int) * c := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum, ih, Int.natCast_add, Int.add_mul]
    omega

/-! ## 1. Zero-Communication Local `REP3` Gram Matrix Decomposition -/

/-- Exact integer Gram product `(Uᵀ W)_{a, b} = ∑_{i < N} U_{i, a} · W_{i, b}` over `ℤ`. -/
def gramMat {N K : Nat} (U W : Fin N → Fin K → Int) (a b : Fin K) : Int :=
  finSum fun i : Fin N => U i a * W i b

/-- Single-party `REP3` local Gram share computed strictly from the party's replicated share pair
    `(U, W) = (V_p, V_{(p+1) mod 3})`: `G_p = Uᵀ U + Uᵀ W + Wᵀ U`. -/
def rep3LocalGram {N K : Nat} (U W : Fin N → Fin K → Int) (a b : Fin K) : Int :=
  gramMat U U a b + gramMat U W a b + gramMat W U a b

private theorem gramMat_symm_add {N K : Nat} (U W : Fin N → Fin K → Int) (a b : Fin K) :
    gramMat U W a b + gramMat W U a b = gramMat U W b a + gramMat W U b a := by
  have h1 : gramMat U W a b = gramMat W U b a := by
    unfold gramMat
    exact finSum_congr fun i => Int.mul_comm (U i a) (W i b)
  have h2 : gramMat W U a b = gramMat U W b a := by
    unfold gramMat
    exact finSum_congr fun i => Int.mul_comm (W i a) (U i b)
  rw [h1, h2, Int.add_comm]

private theorem rep3LocalGram_symm {N K : Nat} (U W : Fin N → Fin K → Int) (a b : Fin K) :
    rep3LocalGram U W a b = rep3LocalGram U W b a := by
  unfold rep3LocalGram
  have hdiag : gramMat U U a b = gramMat U U b a := by
    unfold gramMat
    exact finSum_congr fun i => Int.mul_comm (U i a) (U i b)
  have hcross := gramMat_symm_add U W a b
  omega

/-- **Zero-Communication Local `REP3` Gram Decomposition (`rep3_local_gram_decomposition`)**:
    For any `N × K` integer matrix shares `V0, V1, V2` with reconstructed matrix `V = V0 + V1 + V2`,
    party `0` (holding `(V0, V1)`), party `1` (holding `(V1, V2)`), and party `2` (holding `(V2, V0)`)
    compute their local Gram shares:
    - `G0 = V0ᵀ V0 + V0ᵀ V1 + V1ᵀ V0`
    - `G1 = V1ᵀ V1 + V1ᵀ V2 + V2ᵀ V1`
    - `G2 = V2ᵀ V2 + V2ᵀ V0 + V0ᵀ V2`
    strictly locally (`0` length-`N` Beaver triples, `0` `O(N K²)` communication), and:
    1. `G0 + G1 + G2 = Vᵀ V` elementwise over `ℤ`;
    2. Each local share `G0, G1, G2` is individually symmetric (`G_p a b = G_p b a`);
    3. Every diagonal entry `G0 a a + G1 a a + G2 a a` equals exact `‖V_{·, a}‖₂²` over `ℤ`. -/
theorem rep3_local_gram_decomposition {N K : Nat} (V0 V1 V2 : Fin N → Fin K → Int) :
    let V : Fin N → Fin K → Int := fun i a => V0 i a + V1 i a + V2 i a
    let G0 := rep3LocalGram V0 V1
    let G1 := rep3LocalGram V1 V2
    let G2 := rep3LocalGram V2 V0
    (∀ a b : Fin K, G0 a b + G1 a b + G2 a b = gramMat V V a b) ∧
    (∀ a b : Fin K, G0 a b = G0 b a ∧ G1 a b = G1 b a ∧ G2 a b = G2 b a) ∧
    (∀ a : Fin K, G0 a a + G1 a a + G2 a a = finSum fun i : Fin N => V i a * V i a) := by
  intro V G0 G1 G2
  have hElem : ∀ a b : Fin K, G0 a b + G1 a b + G2 a b = gramMat V V a b := by
    intro a b
    unfold G0 G1 G2 rep3LocalGram gramMat
    rw [← finSum_add, ← finSum_add, ← finSum_add, ← finSum_add, ← finSum_add,
      ← finSum_add, ← finSum_add, ← finSum_add]
    apply finSum_congr
    intro i
    dsimp only [V]
    grind only
  exact ⟨hElem,
    fun a b => ⟨rep3LocalGram_symm V0 V1 a b, rep3LocalGram_symm V1 V2 a b,
      rep3LocalGram_symm V2 V0 a b⟩,
    fun a => hElem a a⟩

/-! ## 2. Zero-Sum Pairwise PRF Masks & 1-Corruption Semi-Honest Perfect Privacy -/

/-- Party `0`'s zero-sum pairwise PRF mask `m0 = r01 - r20`. -/
def rep3Mask0 (r01 r20 : Int) : Int := r01 - r20

/-- Party `1`'s zero-sum pairwise PRF mask `m1 = r12 - r01`. -/
def rep3Mask1 (r12 r01 : Int) : Int := r12 - r01

/-- Party `2`'s zero-sum pairwise PRF mask `m2 = r20 - r12`. -/
def rep3Mask2 (r20 r12 : Int) : Int := r20 - r12

/-- Witness-free simulator over `ℤ` for corrupted party `0`: given only party `0`'s known values
    `(x0, r01, r20)`, the public output sum `S = x0 + x1 + x2`, and a fresh simulated mask
    coin `r12'`, produces the three broadcast messages `(y0, y1, y2)` with zero access to
    honest shares `(x1, x2)`. -/
def rep3SimBroadcastInt (S x0 r01 r20 r12' : Int) : Int × Int × Int :=
  (x0 + rep3Mask0 r01 r20, r12' - r01, (S - x0) + (r20 - r12'))

/-- Masked 3-party broadcast triple over any finite additive cyclic group `ℤ / M ℤ` (`0 < M`). -/
def rep3BroadcastMod {M : Int} (hM : 0 < M)
    (x0 x1 x2 r01 r12 r20 : Residue M) : Residue M × Residue M × Residue M :=
  (residue hM (x0.val + r01.val - r20.val),
   residue hM (x1.val + r12.val - r01.val),
   residue hM (x2.val + r20.val - r12.val))

/-- Witness-free simulator over `ℤ / M ℤ` (`0 < M`) for corrupted party `0`: depends only on
    `(S, x0, r01, r20)` and fresh simulated coin `r12' : Residue M` (zero access to `x1, x2`). -/
def rep3SimBroadcastMod {M : Int} (hM : 0 < M)
    (S x0 r01 r20 r12' : Residue M) : Residue M × Residue M × Residue M :=
  (residue hM (x0.val + r01.val - r20.val),
   residue hM (r12'.val - r01.val),
   residue hM (S.val - x0.val + r20.val - r12'.val))

private theorem residue_eq_of_mod_eq {M : Int} (hM : 0 < M) {a b : Int}
    (h : a % M = b % M) : residue hM a = residue hM b :=
  Subtype.ext h

private theorem emod_sub_emod_eq {M : Int} (a b : Int) :
    (a - b % M) % M = (a - b) % M := by
  have hd := Int.emod_add_mul_ediv b M
  have h1 : a - b % M = (a - b) + M * (b / M) := by omega
  rw [h1, Int.add_mul_emod_self_left]

private theorem emod_add_emod_eq {M : Int} (a b : Int) :
    (a % M + b) % M = (a + b) % M := by
  have hd := Int.emod_add_mul_ediv a M
  have h1 : a % M + b = (a + b) - M * (a / M) := by omega
  rw [h1, Int.sub_mul_emod_self_left]

private theorem emod_sub_left_emod_eq {M : Int} (a b : Int) :
    (a % M - b) % M = (a - b) % M := by
  have hd := Int.emod_add_mul_ediv a M
  have h1 : a % M - b = (a - b) - M * (a / M) := by omega
  rw [h1, Int.sub_mul_emod_self_left]

private theorem emod_add3_eq {M : Int} (a b c : Int) :
    (a % M + b % M + c % M) % M = (a + b + c) % M := by
  rw [Int.add_emod_emod, Int.add_assoc, emod_add_emod_eq]
  have h1 : a + (b % M + c) = b % M + (a + c) := by omega
  rw [h1, emod_add_emod_eq]
  congr 1; omega

private theorem emod_sub3_eq {M : Int} (a b c : Int) :
    (a % M - b % M - c % M) % M = (a - b - c) % M := by
  rw [emod_sub_emod_eq]
  have h1 : a % M - b % M - c = (a % M - c) - b % M := by omega
  rw [h1, emod_sub_emod_eq]
  have h2 : a % M - c - b = a % M - (b + c) := by omega
  rw [h2, emod_sub_left_emod_eq]
  congr 1; omega

private theorem residue_shift_onePreimage {M : Int} (hM : 0 < M) (c : Int) :
    OnePreimage (fun r : Residue M => residue hM (r.val + c)) := by
  intro y
  refine ⟨residue hM (y.val - c), ?_, ?_⟩
  · apply Subtype.ext
    dsimp only [residue]
    rw [emod_add_emod_eq]
    have h1 : y.val - c + c = y.val := by omega
    rw [h1, Int.emod_eq_of_lt y.property.1 y.property.2]
  · intro z hz
    have hv := congrArg Subtype.val hz
    dsimp only [residue] at hv
    apply Subtype.ext
    dsimp only [residue]
    rw [← hv, emod_sub_left_emod_eq]
    have h1 : z.val + c - c = z.val := by omega
    rw [h1, Int.emod_eq_of_lt z.property.1 z.property.2]

/-- **`REP3` Zero-Sum Masking & 1-Corruption Semi-Honest Perfect Privacy
    (`rep3_zero_sum_mask_perfect_privacy`)**:
    1. **Zero-sum cancellation & exact reconstruction over `ℤ`**:
       `m0 + m1 + m2 = 0` and `(x0 + m0) + (x1 + m1) + (x2 + m2) = x0 + x1 + x2`.
    2. **1-corruption semi-honest perfect simulation (explicit bijection) over `ℤ`**:
       Fixing corrupted party `0`'s known pair `(r01, r20)`, share `x0`, and public sum `S`,
       for every `(x1, x2)` with `x0 + x1 + x2 = S`:
       - `y2 = S - y0 - y1` is uniquely determined by `(S, x0, r01, r20, y1)`;
       - `r12 ↦ m1 + x1` is a bijection (`OnePreimage`) on `ℤ`;
       - `phi : r12 ↦ r12 + x1` is a bijection (`OnePreimage`) mapping the real broadcast
         triple identically to the witness-free simulator `rep3SimBroadcastInt S x0 r01 r20 (phi r12)`.
    3. **1-corruption semi-honest perfect simulation (explicit bijection) over `ℤ / M ℤ` (`0 < M`)**:
       For every finite modulus `M > 0`, exact mod-`M` reconstruction, unique line determination
       `b2 = residue hM (S - b0 - b1)`, explicit bijection `OnePreimage (r12 ↦ b1)`, and explicit
       witness-free simulator bijection `phiM : r12 ↦ (r12 + x1) mod M` matching
       `rep3SimBroadcastMod hM S x0 r01 r20 (phiM r12)` identically! -/
theorem rep3_zero_sum_mask_perfect_privacy :
    -- (1) Zero-sum mask cancellation and exact additive reconstruction over `ℤ`
    (∀ x0 x1 x2 r01 r12 r20 : Int,
      let m0 := rep3Mask0 r01 r20
      let m1 := rep3Mask1 r12 r01
      let m2 := rep3Mask2 r20 r12
      m0 + m1 + m2 = 0 ∧
      (x0 + m0) + (x1 + m1) + (x2 + m2) = x0 + x1 + x2) ∧
    -- (2) 1-corruption perfect simulation (bijection) over `ℤ`
    (∀ S x0 x1 x2 r01 r20 : Int, x0 + x1 + x2 = S →
      (∀ r12 : Int,
        x2 + rep3Mask2 r20 r12 = S - (x0 + rep3Mask0 r01 r20) - (x1 + rep3Mask1 r12 r01)) ∧
      OnePreimage (fun r12 : Int => x1 + rep3Mask1 r12 r01) ∧
      (let phi : Int → Int := fun r12 => r12 + x1
       OnePreimage phi ∧
       ∀ r12 : Int,
         (x0 + rep3Mask0 r01 r20, x1 + rep3Mask1 r12 r01, x2 + rep3Mask2 r20 r12) =
           rep3SimBroadcastInt S x0 r01 r20 (phi r12))) ∧
    -- (3) 1-corruption perfect simulation (bijection) over any finite cyclic group `ℤ / M ℤ`
    (∀ {M : Int} (hM : 0 < M) (x0 x1 x2 r01 r20 : Residue M),
      let S := residue hM (x0.val + x1.val + x2.val)
      (∀ r12 : Residue M,
        let b := rep3BroadcastMod hM x0 x1 x2 r01 r12 r20
        residue hM (b.1.val + b.2.1.val + b.2.2.val) = S ∧
        b.2.2 = residue hM (S.val - b.1.val - b.2.1.val)) ∧
      OnePreimage (fun r12 : Residue M => (rep3BroadcastMod hM x0 x1 x2 r01 r12 r20).2.1) ∧
      (let phiM : Residue M → Residue M := fun r12 => residue hM (r12.val + x1.val)
       OnePreimage phiM ∧
       ∀ r12 : Residue M,
         rep3BroadcastMod hM x0 x1 x2 r01 r12 r20 =
           rep3SimBroadcastMod hM S x0 r01 r20 (phiM r12))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro x0 x1 x2 r01 r12 r20
    unfold rep3Mask0 rep3Mask1 rep3Mask2
    omega
  · intro S x0 x1 x2 r01 r20 hSum
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro r12
      unfold rep3Mask0 rep3Mask1 rep3Mask2
      omega
    · intro y1
      refine ⟨y1 + r01 - x1, ?_, ?_⟩
      · dsimp only [rep3Mask1]; omega
      · intro z hz; dsimp only [rep3Mask1] at hz; omega
    · intro y
      refine ⟨y - x1, by dsimp only; omega, fun z hz => by dsimp only at hz; omega⟩
    · intro r12
      dsimp only [rep3SimBroadcastInt, rep3Mask0, rep3Mask1, rep3Mask2]
      refine Prod.ext rfl (Prod.ext ?_ ?_) <;> (dsimp only; omega)
  · intro M hM x0 x1 x2 r01 r20
    dsimp only
    let S := residue hM (x0.val + x1.val + x2.val)
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro r12
      constructor
      · apply residue_eq_of_mod_eq hM
        dsimp only [rep3BroadcastMod, residue]
        rw [emod_add3_eq]
        congr 1; omega
      · apply residue_eq_of_mod_eq hM
        dsimp only [S, rep3BroadcastMod, residue]
        rw [emod_sub3_eq]
        congr 1; omega
    · have hfn :
          (fun r12 : Residue M => (rep3BroadcastMod hM x0 x1 x2 r01 r12 r20).2.1) =
          (fun r12 : Residue M => residue hM (r12.val + (x1.val - r01.val))) := by
        funext r12
        apply residue_eq_of_mod_eq hM
        congr 1; omega
      rw [hfn]
      exact residue_shift_onePreimage hM (x1.val - r01.val)
    · exact residue_shift_onePreimage hM x1.val
    · intro r12
      unfold rep3BroadcastMod rep3SimBroadcastMod
      refine Prod.ext rfl (Prod.ext ?_ ?_)
      · apply residue_eq_of_mod_eq hM
        dsimp only [residue]
        rw [emod_sub_left_emod_eq]
        congr 1; omega
      · apply residue_eq_of_mod_eq hM
        dsimp only [S, residue]
        rw [emod_sub_emod_eq]
        have h1 :
            ((x0.val + x1.val + x2.val) % M - x0.val + r20.val - (r12.val + x1.val)) % M =
            ((x0.val + x1.val + x2.val) % M + (-x0.val + r20.val - (r12.val + x1.val))) % M := by
          congr 1; omega
        rw [h1, emod_add_emod_eq]
        congr 1; omega

/-- Cyclic symmetry corollary: the identical 1-corruption perfect privacy bijection holds
    regardless of which single party `corrupt ∈ {0, 1, 2}` is corrupted (missing `r12` for
    party `0`, missing `r20` for party `1`, missing `r01` for party `2`). -/
theorem rep3_any_party_corruption_privacy {M : Int} (hM : 0 < M)
    (corrupt : Fin 3) (x0 x1 x2 : Residue M) :
    match corrupt with
    | ⟨0, _⟩ => ∀ r01 r20 : Residue M,
        OnePreimage (fun r12 : Residue M => (rep3BroadcastMod hM x0 x1 x2 r01 r12 r20).2.1)
    | ⟨1, _⟩ => ∀ r01 r12 : Residue M,
        OnePreimage (fun r20 : Residue M => (rep3BroadcastMod hM x0 x1 x2 r01 r12 r20).2.2)
    | ⟨2, _⟩ => ∀ r12 r20 : Residue M,
        OnePreimage (fun r01 : Residue M => (rep3BroadcastMod hM x0 x1 x2 r01 r12 r20).1) := by
  rcases corrupt with ⟨i, hi⟩
  match i, hi with
  | 0, _ =>
    intro r01 r20
    exact (rep3_zero_sum_mask_perfect_privacy.2.2 hM x0 x1 x2 r01 r20).2.1
  | 1, _ =>
    intro r01 r12
    have hfn :
        (fun r20 : Residue M => (rep3BroadcastMod hM x0 x1 x2 r01 r12 r20).2.2) =
        (fun r20 : Residue M => residue hM (r20.val + (x2.val - r12.val))) := by
      funext r20; apply residue_eq_of_mod_eq hM; congr 1; omega
    rw [hfn]
    exact residue_shift_onePreimage hM (x2.val - r12.val)
  | 2, _ =>
    intro r12 r20
    have hfn :
        (fun r01 : Residue M => (rep3BroadcastMod hM x0 x1 x2 r01 r12 r20).1) =
        (fun r01 : Residue M => residue hM (r01.val + (x0.val - r20.val))) := by
      funext r01; apply residue_eq_of_mod_eq hM; congr 1; omega
    rw [hfn]
    exact residue_shift_onePreimage hM (x0.val - r20.val)
  | n + 3, hi => omega

/-! ## 3. Zero-Communication Column Folding & `REP3` Degree-2 Sumcheck Decomposition -/

/-- Exact integer matrix multiplication `(W · Alpha)_{i, j} = ∑_{a < K} W_{i, a} · Alpha_{a, j}`. -/
def matMulInt {N K tau : Nat} (W : Fin N → Fin K → Int) (Alpha : Fin K → Fin tau → Int)
    (i : Fin N) (j : Fin tau) : Int :=
  finSum fun a : Fin K => W i a * Alpha a j

/-- **Zero-Communication Local Column Folding (`rep3_column_fold_commutes`)**:
    For any `N × K` integer witness matrix shares `W0, W1, W2` (`W = W0 + W1 + W2`) and public
    integer fold matrix `Alpha : Fin K → Fin tau → Int`:
    1. `(W0 + W1 + W2) · Alpha = W0·Alpha + W1·Alpha + W2·Alpha` elementwise over `ℤ` (`0`
       communication, shrinking `K → τ` columns locally before any field round!);
    2. The locally folded shares `(Z0, Z1, Z2)` immediately satisfy `REP3` local Gram
       decomposition `G_Z0 + G_Z1 + G_Z2 = Zᵀ Z`;
    3. `Zᵀ Z = Alphaᵀ (Wᵀ W) Alpha`, preserving exact `(V7)` folded Gram consistency! -/
theorem rep3_column_fold_commutes {N K tau : Nat}
    (W0 W1 W2 : Fin N → Fin K → Int) (Alpha : Fin K → Fin tau → Int) :
    let W : Fin N → Fin K → Int := fun i a => W0 i a + W1 i a + W2 i a
    let Z0 := matMulInt W0 Alpha
    let Z1 := matMulInt W1 Alpha
    let Z2 := matMulInt W2 Alpha
    let Z := matMulInt W Alpha
    (∀ (i : Fin N) (j : Fin tau), Z i j = Z0 i j + Z1 i j + Z2 i j) ∧
    (∀ (j k : Fin tau),
      rep3LocalGram Z0 Z1 j k + rep3LocalGram Z1 Z2 j k + rep3LocalGram Z2 Z0 j k =
        gramMat Z Z j k) ∧
    (∀ (j k : Fin tau),
      gramMat Z Z j k =
        finSum fun a : Fin K => finSum fun b : Fin K => Alpha a j * gramMat W W a b * Alpha b k) := by
  intro W Z0 Z1 Z2 Z
  have hComm : ∀ (i : Fin N) (j : Fin tau), Z i j = Z0 i j + Z1 i j + Z2 i j := by
    intro i j
    unfold Z Z0 Z1 Z2 matMulInt
    rw [← finSum_add, ← finSum_add]
    apply finSum_congr
    intro a
    dsimp only [W]
    grind only
  have hGramZ : ∀ j k : Fin tau,
      rep3LocalGram Z0 Z1 j k + rep3LocalGram Z1 Z2 j k + rep3LocalGram Z2 Z0 j k =
        gramMat Z Z j k := by
    have hZeq : Z = fun i j => Z0 i j + Z1 i j + Z2 i j := funext fun i => funext fun j => hComm i j
    rw [hZeq]
    exact (rep3_local_gram_decomposition Z0 Z1 Z2).1
  have hFoldGram : ∀ j k : Fin tau,
      gramMat Z Z j k =
        finSum fun a : Fin K => finSum fun b : Fin K => Alpha a j * gramMat W W a b * Alpha b k := by
    intro j k
    unfold gramMat Z matMulInt
    have hExpand : ∀ i : Fin N,
        (finSum fun a : Fin K => W i a * Alpha a j) * (finSum fun b : Fin K => W i b * Alpha b k) =
        finSum fun a : Fin K => finSum fun b : Fin K => Alpha a j * (W i a * W i b) * Alpha b k := by
      intro i
      rw [← finSum_mul_right]
      apply finSum_congr
      intro a
      rw [← finSum_mul_left]
      apply finSum_congr
      intro b
      grind only
    calc (finSum fun i : Fin N =>
            (finSum fun a : Fin K => W i a * Alpha a j) *
            (finSum fun b : Fin K => W i b * Alpha b k))
        = finSum fun i : Fin N => finSum fun a : Fin K =>
            finSum fun b : Fin K => Alpha a j * (W i a * W i b) * Alpha b k :=
          finSum_congr hExpand
      _ = finSum fun a : Fin K => finSum fun i : Fin N =>
            finSum fun b : Fin K => Alpha a j * (W i a * W i b) * Alpha b k :=
          finSum_swap _
      _ = finSum fun a : Fin K => finSum fun b : Fin K =>
            finSum fun i : Fin N => Alpha a j * (W i a * W i b) * Alpha b k :=
          finSum_congr fun a => finSum_swap _
      _ = finSum fun a : Fin K => finSum fun b : Fin K =>
            Alpha a j * (finSum fun i : Fin N => W i a * W i b) * Alpha b k := by
          apply finSum_congr; intro a
          apply finSum_congr; intro b
          rw [finSum_mul_right, finSum_mul_left]
  exact ⟨hComm, hGramZ, hFoldGram⟩

/-- Finite sum in an arbitrary commutative ring `R` over `Fin n`. -/
def finSumR {R : Type} [CommRing R] : {n : Nat} → (Fin n → R) → R
  | 0, _ => 0
  | n + 1, f => finSumR (fun i : Fin n => f i.castSucc) + f (Fin.last n)

private theorem finSumR_congr {R : Type} [CommRing R] {n : Nat} {f g : Fin n → R}
    (h : ∀ i, f i = g i) : finSumR f = finSumR g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSumR, ih (fun i => h i.castSucc), h (Fin.last n)]

private theorem finSumR_add {R : Type} [CommRing R] {n : Nat} (f g : Fin n → R) :
    finSumR (fun i => f i + g i) = finSumR f + finSumR g := by
  induction n with
  | zero => simp only [finSumR]; grind only
  | succ n ih =>
    simp only [finSumR, ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    grind only

private theorem finSumR_mul_left {R : Type} [CommRing R] {n : Nat} (c : R) (f : Fin n → R) :
    finSumR (fun i => c * f i) = c * finSumR f := by
  induction n with
  | zero => simp only [finSumR]; grind only
  | succ n ih =>
    simp only [finSumR, ih (fun i => f i.castSucc)]
    grind only

/-- Multilinear line interpolation `(1 - t) · lo + t · hi` along the active sumcheck variable. -/
def interpLine {R : Type} [CommRing R] (lo hi t : R) : R :=
  (1 - t) * lo + t * hi

/-- Exact degree-2 univariate round polynomial `∑_{i < M} L(t, i) · R(t, i)` in `Quad R` form
    (`c + t * (b + t * a)`). -/
def pairProdQuad {R : Type} [CommRing R] {M : Nat}
    (L_lo L_hi R_lo R_hi : Fin M → R) : Quad R where
  c := finSumR fun i => L_lo i * R_lo i
  b := finSumR fun i => L_lo i * (R_hi i - R_lo i) + (L_hi i - L_lo i) * R_lo i
  a := finSumR fun i => (L_hi i - L_lo i) * (R_hi i - R_lo i)

/-- Coefficientwise addition of `Quad R` polynomials over any `CommRing R`. -/
def addQuadR {R : Type} [CommRing R] (p q : Quad R) : Quad R where
  c := p.c + q.c
  b := p.b + q.b
  a := p.a + q.a

/-- Party `p`'s local `REP3` sumcheck round quadratic (`3` ring elements `(c_p, b_p, a_p)`),
    computed strictly from `(L_p, L_{p+1})` and `(R_p, R_{p+1})` with `0` Beaver triples. -/
def rep3LocalRoundQuad {R : Type} [CommRing R] {M : Nat}
    (La_lo La_hi Lb_lo Lb_hi Ra_lo Ra_hi Rb_lo Rb_hi : Fin M → R) : Quad R :=
  addQuadR
    (addQuadR (pairProdQuad La_lo La_hi Ra_lo Ra_hi) (pairProdQuad La_lo La_hi Rb_lo Rb_hi))
    (pairProdQuad Lb_lo Lb_hi Ra_lo Ra_hi)

private theorem pairProdQuad_eval {R : Type} [CommRing R] {M : Nat}
    (L_lo L_hi R_lo R_hi : Fin M → R) (t : R) :
    (pairProdQuad L_lo L_hi R_lo R_hi).eval t =
      finSumR (fun i => interpLine (L_lo i) (L_hi i) t * interpLine (R_lo i) (R_hi i) t) := by
  unfold Quad.eval pairProdQuad
  rw [← finSumR_mul_left, ← finSumR_add, ← finSumR_mul_left, ← finSumR_add]
  apply finSumR_congr
  intro i
  unfold interpLine
  grind only

private theorem eval_addQuadR {R : Type} [CommRing R] (p q : Quad R) (t : R) :
    (addQuadR p q).eval t = p.eval t + q.eval t := by
  unfold addQuadR Quad.eval
  grind only

/-- **`REP3` Quadratic Sumcheck Round Polynomial Decomposition (`rep3_quadratic_round_poly_decomposition`)**:
    Over ANY commutative ring `R` (covering `Slot.E`, `Fp3`, and `Fin P60`), for `M` active
    row-sumcheck pairs with `REP3` shares `(L0, L1, L2)` and `(R0, R1, R2)`:
    1. **Pointwise cross-sum identity**: for any evaluation tables `L0, L1, L2, R0, R1, R2 : Fin M → R`,
       `s0 + s1 + s2 = ∑_i (L0 i + L1 i + L2 i) * (R0 i + R1 i + R2 i)` where each `s_p` uses
       only party `p`'s replicated pair (`0` Beaver triples);
    2. **Exact degree-2 round polynomial decomposition**: for all `t : R`,
       `q0.eval t + q1.eval t + q2.eval t = ∑_i L(t, i) * R(t, i)`, AND the `3` univariate
       coefficients `(c, b, a)` decompose additively (`3` field elements broadcast per party per
       row round, saving all `log₂ K` column rounds after local `K → τ` folding);
    3. **Zero-communication challenge folding**: after verifier challenge `r : R`, each party
       folds its own `(L_p, R_p)` locally with `0` communication while preserving the `REP3`
       additive invariant for the next round. -/
theorem rep3_quadratic_round_poly_decomposition {R : Type} [CommRing R] {M : Nat}
    (L0_lo L0_hi L1_lo L1_hi L2_lo L2_hi : Fin M → R)
    (R0_lo R0_hi R1_lo R1_hi R2_lo R2_hi : Fin M → R) :
    let L_lo : Fin M → R := fun i => L0_lo i + L1_lo i + L2_lo i
    let L_hi : Fin M → R := fun i => L0_hi i + L1_hi i + L2_hi i
    let R_lo : Fin M → R := fun i => R0_lo i + R1_lo i + R2_lo i
    let R_hi : Fin M → R := fun i => R0_hi i + R1_hi i + R2_hi i
    let q0 := rep3LocalRoundQuad L0_lo L0_hi L1_lo L1_hi R0_lo R0_hi R1_lo R1_hi
    let q1 := rep3LocalRoundQuad L1_lo L1_hi L2_lo L2_hi R1_lo R1_hi R2_lo R2_hi
    let q2 := rep3LocalRoundQuad L2_lo L2_hi L0_lo L0_hi R2_lo R2_hi R0_lo R0_hi
    let qFull := pairProdQuad L_lo L_hi R_lo R_hi
    -- (1) General pointwise REP3 cross-sum decomposition
    (∀ (A0 A1 A2 B0 B1 B2 : Fin M → R),
      let s0 := finSumR fun i => A0 i * B0 i + A0 i * B1 i + A1 i * B0 i
      let s1 := finSumR fun i => A1 i * B1 i + A1 i * B2 i + A2 i * B1 i
      let s2 := finSumR fun i => A2 i * B2 i + A2 i * B0 i + A0 i * B2 i
      s0 + s1 + s2 = finSumR fun i => (A0 i + A1 i + A2 i) * (B0 i + B1 i + B2 i)) ∧
    -- (2) Exact degree-2 univariate round polynomial decomposition at every `t : R`
    (∀ t : R,
      q0.eval t + q1.eval t + q2.eval t =
        finSumR fun i => interpLine (L_lo i) (L_hi i) t * interpLine (R_lo i) (R_hi i) t) ∧
    -- (3) Exact 3-coefficient (`c, b, a`) additive decomposition
    (q0.c + q1.c + q2.c = qFull.c ∧
     q0.b + q1.b + q2.b = qFull.b ∧
     q0.a + q1.a + q2.a = qFull.a) ∧
    -- (4) Zero-communication local round-folding preserves REP3 sharing
    (∀ (r : R) (i : Fin M),
      interpLine (L0_lo i) (L0_hi i) r + interpLine (L1_lo i) (L1_hi i) r +
        interpLine (L2_lo i) (L2_hi i) r = interpLine (L_lo i) (L_hi i) r ∧
      interpLine (R0_lo i) (R0_hi i) r + interpLine (R1_lo i) (R1_hi i) r +
        interpLine (R2_lo i) (R2_hi i) r = interpLine (R_lo i) (R_hi i) r) := by
  intro L_lo L_hi R_lo R_hi q0 q1 q2 qFull
  have hPoint : ∀ (A0 A1 A2 B0 B1 B2 : Fin M → R),
      (finSumR fun i => A0 i * B0 i + A0 i * B1 i + A1 i * B0 i) +
      (finSumR fun i => A1 i * B1 i + A1 i * B2 i + A2 i * B1 i) +
      (finSumR fun i => A2 i * B2 i + A2 i * B0 i + A0 i * B2 i) =
      finSumR fun i => (A0 i + A1 i + A2 i) * (B0 i + B1 i + B2 i) := by
    intro A0 A1 A2 B0 B1 B2
    rw [← finSumR_add, ← finSumR_add]
    apply finSumR_congr
    intro i
    grind only
  have hFold : ∀ (r : R) (i : Fin M),
      interpLine (L0_lo i) (L0_hi i) r + interpLine (L1_lo i) (L1_hi i) r +
        interpLine (L2_lo i) (L2_hi i) r = interpLine (L_lo i) (L_hi i) r ∧
      interpLine (R0_lo i) (R0_hi i) r + interpLine (R1_lo i) (R1_hi i) r +
        interpLine (R2_lo i) (R2_hi i) r = interpLine (R_lo i) (R_hi i) r := by
    intro r i
    unfold interpLine L_lo L_hi R_lo R_hi
    constructor <;> grind only
  have hEval : ∀ t : R,
      q0.eval t + q1.eval t + q2.eval t =
        finSumR fun i => interpLine (L_lo i) (L_hi i) t * interpLine (R_lo i) (R_hi i) t := by
    intro t
    unfold q0 q1 q2 rep3LocalRoundQuad
    simp only [eval_addQuadR, pairProdQuad_eval]
    have hSum3 : ∀ (a b c : Fin M → R),
        finSumR a + finSumR b + finSumR c = finSumR (fun i => a i + b i + c i) := by
      intro a b c; rw [← finSumR_add, ← finSumR_add]
    rw [hSum3, hSum3, hSum3,
      hPoint
        (fun i => interpLine (L0_lo i) (L0_hi i) t)
        (fun i => interpLine (L1_lo i) (L1_hi i) t)
        (fun i => interpLine (L2_lo i) (L2_hi i) t)
        (fun i => interpLine (R0_lo i) (R0_hi i) t)
        (fun i => interpLine (R1_lo i) (R1_hi i) t)
        (fun i => interpLine (R2_lo i) (R2_hi i) t)]
    apply finSumR_congr
    intro i
    rw [(hFold t i).1, (hFold t i).2]
  have hCoeff :
      q0.c + q1.c + q2.c = qFull.c ∧
      q0.b + q1.b + q2.b = qFull.b ∧
      q0.a + q1.a + q2.a = qFull.a := by
    unfold q0 q1 q2 qFull rep3LocalRoundQuad addQuadR pairProdQuad
    refine ⟨?_, ?_, ?_⟩
    · simp only [← finSumR_add]
      apply finSumR_congr; intro i; unfold L_lo R_lo; grind only
    · simp only [← finSumR_add]
      apply finSumR_congr; intro i; unfold L_lo L_hi R_lo R_hi; grind only
    · simp only [← finSumR_add]
      apply finSumR_congr; intro i; unfold L_lo L_hi R_lo R_hi; grind only
  exact ⟨hPoint, hEval, hCoeff, hFold⟩

/-- Concrete instantiation of `rep3_quadratic_round_poly_decomposition` over both deployed
    SPLIFF sumcheck extension fields `Slot.E = 𝔽_{P60^8}` and `Fp3 = 𝔽_{(2^{61}-1)^3}`. -/
theorem rep3_quadratic_round_poly_SlotE_and_Fp3 {M : Nat} :
    (∀ (L0_lo L0_hi L1_lo L1_hi L2_lo L2_hi R0_lo R0_hi R1_lo R1_hi R2_lo R2_hi : Fin M → Slot.E)
       (t : Slot.E),
      (rep3LocalRoundQuad L0_lo L0_hi L1_lo L1_hi R0_lo R0_hi R1_lo R1_hi).eval t +
      (rep3LocalRoundQuad L1_lo L1_hi L2_lo L2_hi R1_lo R1_hi R2_lo R2_hi).eval t +
      (rep3LocalRoundQuad L2_lo L2_hi L0_lo L0_hi R2_lo R2_hi R0_lo R0_hi).eval t =
      finSumR fun i =>
        interpLine (L0_lo i + L1_lo i + L2_lo i) (L0_hi i + L1_hi i + L2_hi i) t *
        interpLine (R0_lo i + R1_lo i + R2_lo i) (R0_hi i + R1_hi i + R2_hi i) t) ∧
    (∀ (L0_lo L0_hi L1_lo L1_hi L2_lo L2_hi R0_lo R0_hi R1_lo R1_hi R2_lo R2_hi : Fin M → Fp3)
       (t : Fp3),
      (rep3LocalRoundQuad L0_lo L0_hi L1_lo L1_hi R0_lo R0_hi R1_lo R1_hi).eval t +
      (rep3LocalRoundQuad L1_lo L1_hi L2_lo L2_hi R1_lo R1_hi R2_lo R2_hi).eval t +
      (rep3LocalRoundQuad L2_lo L2_hi L0_lo L0_hi R2_lo R2_hi R0_lo R0_hi).eval t =
      finSumR fun i =>
        interpLine (L0_lo i + L1_lo i + L2_lo i) (L0_hi i + L1_hi i + L2_hi i) t *
        interpLine (R0_lo i + R1_lo i + R2_lo i) (R0_hi i + R1_hi i + R2_hi i) t) :=
  ⟨fun L0_lo L0_hi L1_lo L1_hi L2_lo L2_hi R0_lo R0_hi R1_lo R1_hi R2_lo R2_hi =>
     (rep3_quadratic_round_poly_decomposition L0_lo L0_hi L1_lo L1_hi L2_lo L2_hi
       R0_lo R0_hi R1_lo R1_hi R2_lo R2_hi).2.1,
   fun L0_lo L0_hi L1_lo L1_hi L2_lo L2_hi R0_lo R0_hi R1_lo R1_hi R2_lo R2_hi =>
     (rep3_quadratic_round_poly_decomposition L0_lo L0_hi L1_lo L1_hi L2_lo L2_hi
       R0_lo R0_hi R1_lo R1_hi R2_lo R2_hi).2.1⟩

/-! ## 4. Single-Round Deterministic Abort-Free Terminal Opening over `R_60` -/

/-- Exact integer negacyclic polynomial multiplication in `ℤ[X]/(X^{64} + 1)`. -/
def mulPolyInt64 (a b : Fin 64 → Int) : Fin 64 → Int :=
  fun k =>
    finSum fun i : Fin 64 =>
      let j := if i.val ≤ k.val then k.val - i.val else k.val + 64 - i.val
      let term := a i * b ⟨j % 64, Nat.mod_lt _ (by decide)⟩
      if i.val ≤ k.val then term else -term

private def intToFq60 (x : Int) : F :=
  Fin.ofNat P60 ((x % (P60 : Int) + (P60 : Int)).toNat)

private theorem intToFq60_val (x : Int) :
    ((intToFq60 x).val : Int) = x % (P60 : Int) := by
  unfold intToFq60
  have hlo : 0 ≤ x % (P60 : Int) := Int.emod_nonneg x (by unfold P60; decide)
  have hhi : x % (P60 : Int) < (P60 : Int) := Int.emod_lt_of_pos x (by unfold P60; decide)
  change ((((x % (P60 : Int) + (P60 : Int)).toNat) % P60 : Nat) : Int) = x % (P60 : Int)
  unfold P60 at *
  omega

private theorem intToFq60_zero : intToFq60 0 = 0 := by
  decide

private theorem intToFq60_add (a b : Int) :
    intToFq60 (a + b) = intToFq60 a + intToFq60 b := by
  apply Fin.ext
  have ha := intToFq60_val a
  have hb := intToFq60_val b
  have hab := intToFq60_val (a + b)
  have hmod : (a + b) % (P60 : Int) = ((intToFq60 a).val + (intToFq60 b).val) % (P60 : Int) := by
    rw [Int.add_emod, ← ha, ← hb, ← Int.natCast_add]
  have hlt : ((intToFq60 a).val + (intToFq60 b).val) % P60 =
      (((intToFq60 a).val + (intToFq60 b).val : Nat) : Int).toNat % P60 := rfl
  change (intToFq60 (a + b)).val = ((intToFq60 a).val + (intToFq60 b).val) % P60
  unfold P60 at *
  omega

private theorem intToFq60_neg (a : Int) :
    intToFq60 (-a) = -intToFq60 a := by
  have h := intToFq60_add (-a) a
  have hz : -a + a = 0 := by omega
  rw [hz, intToFq60_zero] at h
  grind only

private theorem intToFq60_mul (a b : Int) :
    intToFq60 (a * b) = intToFq60 a * intToFq60 b := by
  apply Fin.ext
  have ha := intToFq60_val a
  have hb := intToFq60_val b
  have hab := intToFq60_val (a * b)
  have hmod : (a * b) % (P60 : Int) = (((intToFq60 a).val * (intToFq60 b).val : Nat) : Int) % (P60 : Int) := by
    rw [Int.mul_emod, ← ha, ← hb, ← Int.natCast_mul]
  change (intToFq60 (a * b)).val = ((intToFq60 a).val * (intToFq60 b).val) % P60
  rw [← Int.natCast_emod] at hmod
  omega

private theorem intToFq60_finSum {n : Nat} (f : Fin n → Int) :
    intToFq60 (finSum f) = sumFq P60 n (fun i => if hi : i < n then intToFq60 (f ⟨i, hi⟩) else 0) := by
  induction n with
  | zero => exact intToFq60_zero
  | succ n ih =>
    rw [finSum, intToFq60_add, sumFq, ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    have hcongr :
        sumFq P60 n (fun i => if hi : i < n then intToFq60 (f ⟨i, Nat.lt_succ_of_lt hi⟩) else 0) =
        sumFq P60 n (fun i => if hi : i < n + 1 then intToFq60 (f ⟨i, hi⟩) else 0) :=
      sumFq_congr P60 fun i hi => by
        have hi' : i < n + 1 := Nat.lt_succ_of_lt hi
        simp [hi, hi']
    rw [hcongr]
    simp

private theorem intToRq_add (a b : Fin 64 → Int) :
    intToRq P60 64 (fun k => a k + b k) = fun k => intToRq P60 64 a k + intToRq P60 64 b k :=
  funext fun k => intToFq60_add (a k) (b k)

private theorem intToRq_mulPolyInt64 (a b : Fin 64 → Int) :
    intToRq P60 64 (mulPolyInt64 a b) = mulRq P60 64 (intToRq P60 64 a) (intToRq P60 64 b) := by
  funext k
  change intToFq60 (mulPolyInt64 a b k) = _
  unfold mulPolyInt64 mulRq
  rw [intToFq60_finSum]
  apply sumFq_congr P60
  intro i hi
  simp only [hi, ↓reduceDIte, Nat.mod_eq_of_lt hi]
  by_cases hle : i ≤ k.val
  · simp only [hle, ↓reduceIte]
    exact intToFq60_mul _ _
  · simp only [hle, ↓reduceIte]
    rw [intToFq60_neg, intToFq60_mul]
    rfl

private theorem mulPolyInt64_add_right (c x y : Fin 64 → Int) :
    mulPolyInt64 c (fun k => x k + y k) = fun k => mulPolyInt64 c x k + mulPolyInt64 c y k := by
  funext k
  unfold mulPolyInt64
  rw [← finSum_add]
  apply finSum_congr
  intro i
  by_cases hle : i.val ≤ k.val
  · simp only [hle, ↓reduceIte]; grind only
  · simp only [hle, ↓reduceIte]; grind only

private def packGen (z : F) (x : Slot.Double (Slot.Double.gen (Slot.Double.gen z))) :
    Tower2 P60 3 :=
  (((x.a.a.a, x.a.a.b), (x.a.b.a, x.a.b.b)), ((x.b.a.a, x.b.a.b), (x.b.b.a, x.b.b.b)))

private def unpackGen (z : F) (u : Tower2 P60 3) :
    Slot.Double (Slot.Double.gen (Slot.Double.gen z)) :=
  ⟨⟨⟨u.1.1.1, u.1.1.2⟩, ⟨u.1.2.1, u.1.2.2⟩⟩, ⟨⟨u.2.1.1, u.2.1.2⟩, ⟨u.2.2.1, u.2.2.2⟩⟩⟩

private theorem packGen_mul (z : F) (x y : Slot.Double (Slot.Double.gen (Slot.Double.gen z))) :
    packGen z (x * y) = towerMul P60 z 3 (packGen z x) (packGen z y) := by
  let p2 : Slot.Double z → Tower2 P60 1 := fun a => (a.a, a.b)
  let p4 : Slot.Double (Slot.Double.gen z) → Tower2 P60 2 := fun a => (p2 a.a, p2 a.b)
  have h2 (a b : Slot.Double z) : p2 (a * b) = towerMul P60 z 1 (p2 a) (p2 b) := rfl
  have a2 (a b : Slot.Double z) : p2 (a + b) = towerAdd P60 1 (p2 a) (p2 b) := rfl
  have y2 (a : Slot.Double z) : p2 (Slot.Double.gen z * a) = towerMulY P60 z 1 (p2 a) := by
    rw [Slot.Double.gen_mul]; rfl
  have h4 (a b : Slot.Double (Slot.Double.gen z)) :
      p4 (a * b) = towerMul P60 z 2 (p4 a) (p4 b) := by
    rw [Slot.Double.mul]; unfold p4; dsimp only; rw [a2, a2, y2, h2, h2, h2, h2]; rfl
  have a4 (a b : Slot.Double (Slot.Double.gen z)) :
      p4 (a + b) = towerAdd P60 2 (p4 a) (p4 b) := rfl
  have y4 (a : Slot.Double (Slot.Double.gen z)) :
      p4 (Slot.Double.gen (Slot.Double.gen z) * a) = towerMulY P60 z 2 (p4 a) := by
    rw [Slot.Double.gen_mul]; unfold p4; dsimp only; rw [y2]; rfl
  rw [Slot.Double.mul]
  change (p4 _, p4 _) = _
  rw [a4, a4, y4, h4, h4, h4, h4]
  rfl

private theorem packGen_unpackGen (z : F) (u : Tower2 P60 3) :
    packGen z (unpackGen z u) = u := rfl

private theorem towerMul_comm_r60 (z : F) (u v : Tower2 P60 3) :
    towerMul P60 z 3 u v = towerMul P60 z 3 v u := by
  have h := congrArg (packGen z) (CommSemiring.mul_comm (unpackGen z u) (unpackGen z v))
  simpa only [packGen_mul, packGen_unpackGen] using h

private theorem towerMul_assoc_r60 (z : F) (u v w : Tower2 P60 3) :
    towerMul P60 z 3 (towerMul P60 z 3 u v) w = towerMul P60 z 3 u (towerMul P60 z 3 v w) := by
  have h := congrArg (packGen z)
    (Semiring.mul_assoc (unpackGen z u) (unpackGen z v) (unpackGen z w))
  simpa only [packGen_mul, packGen_unpackGen] using h

private theorem mulRq_comm_r60 (a b : R60) : mulRq P60 64 a b = mulRq P60 64 b a := by
  have ⟨hleft, _, hmul, _⟩ := p60_eight_slot_splitting 3
  have hslot : rqToSlots P60 8 ZETA16 (mulRq P60 64 a b) =
      rqToSlots P60 8 ZETA16 (mulRq P60 64 b a) := by
    funext j
    have h1 := hmul a b j
    have h2 := hmul b a j
    have ⟨hTS, _⟩ := slotToTower_roundtrip P60 3
    have ⟨_, _, hTm⟩ := towerToSlot_mul_hom P60 (root j) 3
    let sa := slotToTower P60 3 (rqToSlots P60 8 ZETA16 a j)
    let sb := slotToTower P60 3 (rqToSlots P60 8 ZETA16 b j)
    have ha : rqToSlots P60 8 ZETA16 a j = towerToSlot P60 3 sa := (hTS _).symm
    have hb : rqToSlots P60 8 ZETA16 b j = towerToSlot P60 3 sb := (hTS _).symm
    calc rqToSlots P60 8 ZETA16 (mulRq P60 64 a b) j
        = mulSlot P60 8 (root j) (towerToSlot P60 3 sa) (towerToSlot P60 3 sb) := by
          rw [h1, ha, hb]
      _ = towerToSlot P60 3 (towerMul P60 (root j) 3 sa sb) := (hTm sa sb).symm
      _ = towerToSlot P60 3 (towerMul P60 (root j) 3 sb sa) := by rw [towerMul_comm_r60]
      _ = mulSlot P60 8 (root j) (towerToSlot P60 3 sb) (towerToSlot P60 3 sa) := hTm sb sa
      _ = rqToSlots P60 8 ZETA16 (mulRq P60 64 b a) j := by rw [← ha, ← hb, ← h2]
  exact (hleft _).symm.trans ((congrArg (slotsToRq P60 8 ZETA16) hslot).trans (hleft _))

private theorem mulRq_assoc_r60 (a b c : R60) :
    mulRq P60 64 (mulRq P60 64 a b) c = mulRq P60 64 a (mulRq P60 64 b c) := by
  have ⟨hleft, _, hmul, _⟩ := p60_eight_slot_splitting 3
  have hslot : rqToSlots P60 8 ZETA16 (mulRq P60 64 (mulRq P60 64 a b) c) =
      rqToSlots P60 8 ZETA16 (mulRq P60 64 a (mulRq P60 64 b c)) := by
    funext j
    have h1 := (hmul (mulRq P60 64 a b) c j).trans
      (congrArg (fun u => mulSlot P60 8 (root j) u (rqToSlots P60 8 ZETA16 c j)) (hmul a b j))
    have h2 := (hmul a (mulRq P60 64 b c) j).trans
      (congrArg (mulSlot P60 8 (root j) (rqToSlots P60 8 ZETA16 a j)) (hmul b c j))
    have ⟨hTS, _⟩ := slotToTower_roundtrip P60 3
    have ⟨_, _, hTm⟩ := towerToSlot_mul_hom P60 (root j) 3
    let sa := slotToTower P60 3 (rqToSlots P60 8 ZETA16 a j)
    let sb := slotToTower P60 3 (rqToSlots P60 8 ZETA16 b j)
    let sc := slotToTower P60 3 (rqToSlots P60 8 ZETA16 c j)
    have ha : rqToSlots P60 8 ZETA16 a j = towerToSlot P60 3 sa := (hTS _).symm
    have hb : rqToSlots P60 8 ZETA16 b j = towerToSlot P60 3 sb := (hTS _).symm
    have hc : rqToSlots P60 8 ZETA16 c j = towerToSlot P60 3 sc := (hTS _).symm
    calc rqToSlots P60 8 ZETA16 (mulRq P60 64 (mulRq P60 64 a b) c) j
        = mulSlot P60 8 (root j)
            (mulSlot P60 8 (root j) (towerToSlot P60 3 sa) (towerToSlot P60 3 sb))
            (towerToSlot P60 3 sc) := by rw [h1, ha, hb, hc]
      _ = mulSlot P60 8 (root j) (towerToSlot P60 3 (towerMul P60 (root j) 3 sa sb))
            (towerToSlot P60 3 sc) := by rw [← hTm sa sb]
      _ = towerToSlot P60 3 (towerMul P60 (root j) 3 (towerMul P60 (root j) 3 sa sb) sc) :=
          (hTm _ sc).symm
      _ = towerToSlot P60 3 (towerMul P60 (root j) 3 sa (towerMul P60 (root j) 3 sb sc)) := by
          rw [towerMul_assoc_r60]
      _ = mulSlot P60 8 (root j) (towerToSlot P60 3 sa)
            (towerToSlot P60 3 (towerMul P60 (root j) 3 sb sc)) := hTm sa _
      _ = mulSlot P60 8 (root j) (towerToSlot P60 3 sa)
            (mulSlot P60 8 (root j) (towerToSlot P60 3 sb) (towerToSlot P60 3 sc)) := by
          rw [hTm sb sc]
      _ = rqToSlots P60 8 ZETA16 (mulRq P60 64 a (mulRq P60 64 b c)) j := by
          rw [← ha, ← hb, ← hc, ← h2]
  exact (hleft _).symm.trans ((congrArg (slotsToRq P60 8 ZETA16) hslot).trans (hleft _))

private theorem mulRq_add_right_r60 (a x y : R60) :
    mulRq P60 64 a (fun k => x k + y k) = fun k => mulRq P60 64 a x k + mulRq P60 64 a y k := by
  funext k
  unfold mulRq
  rw [← sumFq_add]
  apply congrArg (sumFq P60 64)
  funext i
  dsimp only
  split <;> grind only

private theorem mulRq_zero_right_r60 (a : R60) :
    mulRq P60 64 a (zeroRq P60 64) = zeroRq P60 64 := by
  funext k
  unfold mulRq zeroRq
  have hz : ∀ n, sumFq P60 n (fun _ => (0 : F)) = 0 := by
    intro n; induction n with
    | zero => rfl
    | succ n ih => rw [sumFq, ih]; decide
  have hfun : (fun i =>
      let j := if i ≤ k.val then k.val - i else k.val + 64 - i
      let term := a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * (0 : F)
      if i ≤ k.val then term else -term) = (fun _ => (0 : F)) := by
    funext i; dsimp only; rw [Semiring.mul_zero]; split
    · rfl
    · decide
  rw [hfun, hz]

private theorem dotR60_add_r60 {width : Nat} (row x y : Fin width → R60) :
    dotR60 row (fun col k => x col k + y col k) = fun k => dotR60 row x k + dotR60 row y k := by
  funext k
  unfold dotR60
  have aux : ∀ l : List (Fin width),
      l.foldr (fun col acc => mulRq P60 64 (row col) (fun j => x col j + y col j) k + acc) (0 : F) =
      l.foldr (fun col acc => mulRq P60 64 (row col) (x col) k + acc) (0 : F) +
      l.foldr (fun col acc => mulRq P60 64 (row col) (y col) k + acc) (0 : F) := by
    intro l
    induction l with
    | nil => simp only [List.foldr_nil]; decide
    | cons col ls ih =>
      rw [List.foldr_cons, List.foldr_cons, List.foldr_cons, ih, mulRq_add_right_r60]
      grind only
  exact aux (List.finRange width)

private theorem dotR60_scale_r60 {width : Nat} (s : R60) (row x : Fin width → R60) :
    dotR60 row (fun col => mulRq P60 64 s (x col)) = mulRq P60 64 s (dotR60 row x) := by
  have aux : ∀ l : List (Fin width),
      (fun k => l.foldr (fun col acc => mulRq P60 64 (row col) (mulRq P60 64 s (x col)) k + acc) (0 : F)) =
      mulRq P60 64 s (fun k => l.foldr (fun col acc => mulRq P60 64 (row col) (x col) k + acc) (0 : F)) := by
    intro l
    induction l with
    | nil =>
      funext k
      change (0 : F) = mulRq P60 64 s (zeroRq P60 64) k
      rw [mulRq_zero_right_r60]; rfl
    | cons col ls ih =>
      simp only [List.foldr_cons]
      rw [mulRq_add_right_r60, ← ih]
      funext k
      have hcomm : mulRq P60 64 (row col) (mulRq P60 64 s (x col)) =
          mulRq P60 64 s (mulRq P60 64 (row col) (x col)) := by
        rw [← mulRq_assoc_r60, mulRq_comm_r60 (row col) s, mulRq_assoc_r60]
      rw [hcomm]
  exact aux (List.finRange width)

/-- Deployed `StatisticalLhlZk72` Rice parameter `k`: `26` (1-column) and `30` (2-column). -/
def statLhlZk72Rice (twoCol : Bool) : Nat :=
  if twoCol then 30 else 26

/-- Deployed `StatisticalLhlZk72` per-coordinate infinity-norm bound `12 * 2^k`. -/
def statLhlZk72InfBound (twoCol : Bool) : Nat :=
  12 * 2 ^ (statLhlZk72Rice twoCol)

/-- Deployed `StatisticalLhlZk72` aggregate squared Euclidean norm bound
    `2 * ((width + rank) * 64) * 2^{2k}`. -/
def statLhlZk72L2SqBound (twoCol : Bool) (width rank : Nat) : Nat :=
  2 * ((width + rank) * 64) * 2 ^ (2 * statLhlZk72Rice twoCol)

private theorem sq_natAbs_le_mul {x : Int} {B : Nat} (h : x.natAbs ≤ B) :
    x * x ≤ ((B * B : Nat) : Int) := by
  have h1 : x * x = ((x.natAbs * x.natAbs : Nat) : Int) := by
    cases x with
    | ofNat n => simp
    | negSucc n => simp [Int.negSucc_eq]; grind only
  rw [h1]
  exact Int.ofNat_le.mpr (Nat.mul_le_mul h h)

/-- **Single-Round Abort-Free `co-SPLIFF` Opening Completeness & `StatisticalLhlZk72` Norm Fit
    (`cospliff_abort_free_lhl_opening_completeness`)**:
    Under additive integer mask sharing `y = y0 + y1 + y2` and witness sharing `x = x0 + x1 + x2`,
    each party `p ∈ {0, 1, 2}` computes its single-round response `z_p = y_p + c * x_p`
    deterministically (`0` distributed rejection aborts!). Then:
    1. **Exact integer & `R_60` reconstruction**:
       `zInt0 + zInt1 + zInt2 = yInt + c * xInt` over `ℤ[X]/(X^{64} + 1)`, and its `R_60`
       reduction satisfies `z = z0 + z1 + z2 = y + c * x`;
    2. **Exact 1-round `R_60` (`mod P60`) verification equation**:
       `A_term * (z0 + z1 + z2) = (w0 + w1 + w2) + c * (T0 + T1 + T2)` in `R_60` (`mod P60`),
       AND each party `p`'s individual share satisfies `A_term * z_p = w_p + c * T_p` (enabling
       instant in-band fault localization!);
    3. **Aggregate infinity-norm & squared L2-norm bounds**:
       `‖z0 + z1 + z2‖_∞ ≤ 3 * B_party` and `‖z0 + z1 + z2‖₂² ≤ width * 64 * (3 * B_party)²`;
    4. **`StatisticalLhlZk72` compliance (both 1-col `k = 26` and 2-col `k = 30`)**:
       - Whenever `3 * B_party ≤ statLhlZk72InfBound twoCol`, every coordinate passes the
         `StatisticalLhlZk72` infinity-norm check AND has `< P60 / 2` centered no-wrap margin;
       - Whenever `(3 * B_party)² ≤ 2 * 2^{2k}`, the aggregate L2 squared norm passes the
         full `StatisticalLhlZk72` verifier bound `2 * ((width + rank) * 64) * 2^{2k}`
         deterministically with `0` aborts;
       - Concrete certified operating points for both 1-column (`B_party = 15 * 2^21` for L2+L∞,
         up to `4 * 2^26` for L∞) and 2-column (`B_party = 15 * 2^25` for L2+L∞, up to `4 * 2^30`
         for L∞) `StatisticalLhlZk72`. -/
theorem cospliff_abort_free_lhl_opening_completeness {rank width : Nat}
    (A_term : Fin rank → Fin width → R60)
    (cInt : Fin 64 → Int)
    (xInt0 xInt1 xInt2 yInt0 yInt1 yInt2 : Fin width → Fin 64 → Int)
    (B_party : Nat)
    (hz0 : ∀ col k, (yInt0 col k + mulPolyInt64 cInt (xInt0 col) k).natAbs ≤ B_party)
    (hz1 : ∀ col k, (yInt1 col k + mulPolyInt64 cInt (xInt1 col) k).natAbs ≤ B_party)
    (hz2 : ∀ col k, (yInt2 col k + mulPolyInt64 cInt (xInt2 col) k).natAbs ≤ B_party) :
    let xInt : Fin width → Fin 64 → Int := fun col k => xInt0 col k + xInt1 col k + xInt2 col k
    let yInt : Fin width → Fin 64 → Int := fun col k => yInt0 col k + yInt1 col k + yInt2 col k
    let zInt0 : Fin width → Fin 64 → Int := fun col k => yInt0 col k + mulPolyInt64 cInt (xInt0 col) k
    let zInt1 : Fin width → Fin 64 → Int := fun col k => yInt1 col k + mulPolyInt64 cInt (xInt1 col) k
    let zInt2 : Fin width → Fin 64 → Int := fun col k => yInt2 col k + mulPolyInt64 cInt (xInt2 col) k
    let zInt : Fin width → Fin 64 → Int := fun col k => zInt0 col k + zInt1 col k + zInt2 col k
    let c : R60 := intToRq P60 64 cInt
    let x0 : Fin width → R60 := fun col => intToRq P60 64 (xInt0 col)
    let x1 : Fin width → R60 := fun col => intToRq P60 64 (xInt1 col)
    let x2 : Fin width → R60 := fun col => intToRq P60 64 (xInt2 col)
    let y0 : Fin width → R60 := fun col => intToRq P60 64 (yInt0 col)
    let y1 : Fin width → R60 := fun col => intToRq P60 64 (yInt1 col)
    let y2 : Fin width → R60 := fun col => intToRq P60 64 (yInt2 col)
    let z0 : Fin width → R60 := fun col => intToRq P60 64 (zInt0 col)
    let z1 : Fin width → R60 := fun col => intToRq P60 64 (zInt1 col)
    let z2 : Fin width → R60 := fun col => intToRq P60 64 (zInt2 col)
    let x : Fin width → R60 := fun col => intToRq P60 64 (xInt col)
    let y : Fin width → R60 := fun col => intToRq P60 64 (yInt col)
    let z : Fin width → R60 := fun col => intToRq P60 64 (zInt col)
    let T0 : Fin rank → R60 := fun r => dotR60 (A_term r) x0
    let T1 : Fin rank → R60 := fun r => dotR60 (A_term r) x1
    let T2 : Fin rank → R60 := fun r => dotR60 (A_term r) x2
    let w0 : Fin rank → R60 := fun r => dotR60 (A_term r) y0
    let w1 : Fin rank → R60 := fun r => dotR60 (A_term r) y1
    let w2 : Fin rank → R60 := fun r => dotR60 (A_term r) y2
    -- (1) Exact integer & `R_60` response reconstruction `z0 + z1 + z2 = y + c * x`
    (∀ col k, zInt col k = yInt col k + mulPolyInt64 cInt (xInt col) k) ∧
    (∀ col k,
      z col k = z0 col k + z1 col k + z2 col k ∧
      z col k = y col k + mulRq P60 64 c (x col) k) ∧
    -- (2) Exact 1-round `R_60` (`mod P60`) verification equation + per-party checkability
    (∀ (r : Fin rank) (k : Fin 64),
      dotR60 (A_term r) z k =
        (w0 r k + w1 r k + w2 r k) +
          mulRq P60 64 c (fun j => T0 r j + T1 r j + T2 r j) k ∧
      dotR60 (A_term r) z0 k = w0 r k + mulRq P60 64 c (T0 r) k ∧
      dotR60 (A_term r) z1 k = w1 r k + mulRq P60 64 c (T1 r) k ∧
      dotR60 (A_term r) z2 k = w2 r k + mulRq P60 64 c (T2 r) k) ∧
    -- (3) Aggregate infinity-norm `≤ 3 * B_party` and L2 squared-norm bound
    (∀ col k, (zInt col k).natAbs ≤ 3 * B_party) ∧
    (finSum (fun col : Fin width => finSum (fun k : Fin 64 => zInt col k * zInt col k)) ≤
      ((width * 64 * (3 * B_party) * (3 * B_party) : Nat) : Int)) ∧
    -- (4) `StatisticalLhlZk72` compliance (1-col `k = 26` and 2-col `k = 30`) + centered no-wrap
    (∀ twoCol : Bool,
      (3 * B_party ≤ statLhlZk72InfBound twoCol →
        ∀ col k, (zInt col k).natAbs ≤ statLhlZk72InfBound twoCol ∧
                 (zInt col k).natAbs < P60 / 2) ∧
      ((3 * B_party) * (3 * B_party) ≤ 2 * 2 ^ (2 * statLhlZk72Rice twoCol) →
        finSum (fun col : Fin width => finSum (fun k : Fin 64 => zInt col k * zInt col k)) ≤
          (statLhlZk72L2SqBound twoCol width rank : Int))) ∧
    -- (5) Concrete certified `StatisticalLhlZk72` per-party norm operating points
    (3 * (15 * 2 ^ 21) ≤ statLhlZk72InfBound false ∧
     (3 * (15 * 2 ^ 21)) * (3 * (15 * 2 ^ 21)) ≤ 2 * 2 ^ (2 * statLhlZk72Rice false) ∧
     3 * (15 * 2 ^ 21) < P60 / 2 ∧
     3 * (4 * 2 ^ 26) = statLhlZk72InfBound false ∧
     3 * (4 * 2 ^ 26) < P60 / 2 ∧
     3 * (15 * 2 ^ 25) ≤ statLhlZk72InfBound true ∧
     (3 * (15 * 2 ^ 25)) * (3 * (15 * 2 ^ 25)) ≤ 2 * 2 ^ (2 * statLhlZk72Rice true) ∧
     3 * (15 * 2 ^ 25) < P60 / 2 ∧
     3 * (4 * 2 ^ 30) = statLhlZk72InfBound true ∧
     3 * (4 * 2 ^ 30) < P60 / 2) := by
  intro xInt yInt zInt0 zInt1 zInt2 zInt c x0 x1 x2 y0 y1 y2 z0 z1 z2 x y z T0 T1 T2 w0 w1 w2
  have hZInt : ∀ col k, zInt col k = yInt col k + mulPolyInt64 cInt (xInt col) k := by
    intro col k
    have hmul : mulPolyInt64 cInt (xInt col) k =
        mulPolyInt64 cInt (xInt0 col) k + mulPolyInt64 cInt (xInt1 col) k +
          mulPolyInt64 cInt (xInt2 col) k := by
      have h1 := congrFun (mulPolyInt64_add_right cInt
        (fun j => xInt0 col j + xInt1 col j) (xInt2 col)) k
      have h2 := congrFun (mulPolyInt64_add_right cInt (xInt0 col) (xInt1 col)) k
      dsimp only [xInt]
      rw [h1, h2]
    dsimp only [zInt, zInt0, zInt1, zInt2, yInt]
    omega
  have hZ0Rq : ∀ col, z0 col = fun k => y0 col k + mulRq P60 64 c (x0 col) k := by
    intro col; dsimp only [z0, zInt0, y0, c, x0]
    rw [intToRq_add, intToRq_mulPolyInt64]
  have hZ1Rq : ∀ col, z1 col = fun k => y1 col k + mulRq P60 64 c (x1 col) k := by
    intro col; dsimp only [z1, zInt1, y1, c, x1]
    rw [intToRq_add, intToRq_mulPolyInt64]
  have hZ2Rq : ∀ col, z2 col = fun k => y2 col k + mulRq P60 64 c (x2 col) k := by
    intro col; dsimp only [z2, zInt2, y2, c, x2]
    rw [intToRq_add, intToRq_mulPolyInt64]
  have hZRqSum : ∀ col, z col = fun k => z0 col k + z1 col k + z2 col k := by
    intro col; dsimp only [z, zInt, z0, z1, z2]
    rw [intToRq_add (fun k => zInt0 col k + zInt1 col k) (zInt2 col),
      intToRq_add (zInt0 col) (zInt1 col)]
  have hXRqSum : ∀ col, x col = fun k => x0 col k + x1 col k + x2 col k := by
    intro col; dsimp only [x, xInt, x0, x1, x2]
    rw [intToRq_add (fun k => xInt0 col k + xInt1 col k) (xInt2 col),
      intToRq_add (xInt0 col) (xInt1 col)]
  have hYRqSum : ∀ col, y col = fun k => y0 col k + y1 col k + y2 col k := by
    intro col; dsimp only [y, yInt, y0, y1, y2]
    rw [intToRq_add (fun k => yInt0 col k + yInt1 col k) (yInt2 col),
      intToRq_add (yInt0 col) (yInt1 col)]
  have hZRq : ∀ col, z col = fun k => y col k + mulRq P60 64 c (x col) k := by
    intro col
    have hEq : zInt col = fun k => yInt col k + mulPolyInt64 cInt (xInt col) k :=
      funext fun k => hZInt col k
    dsimp only [z, y, c, x]
    rw [hEq, intToRq_add, intToRq_mulPolyInt64]
  have hVerifyParty : ∀ (r : Fin rank) (xP yP zP : Fin width → R60),
      (∀ col, zP col = fun k => yP col k + mulRq P60 64 c (xP col) k) →
      ∀ k : Fin 64,
        dotR60 (A_term r) zP k = dotR60 (A_term r) yP k + mulRq P60 64 c (dotR60 (A_term r) xP) k := by
    intro r xP yP zP hzp k
    have hfn : zP = fun col j => yP col j + mulRq P60 64 c (xP col) j := funext hzp
    rw [hfn, dotR60_add_r60, dotR60_scale_r60]
  have hVerifyAgg : ∀ (r : Fin rank) (k : Fin 64),
      dotR60 (A_term r) z k =
        (w0 r k + w1 r k + w2 r k) +
          mulRq P60 64 c (fun j => T0 r j + T1 r j + T2 r j) k := by
    intro r k
    have hT : dotR60 (A_term r) x = fun j => T0 r j + T1 r j + T2 r j := by
      have hxEq : x = fun col j => (x0 col j + x1 col j) + x2 col j := funext hXRqSum
      rw [hxEq, dotR60_add_r60 (A_term r) (fun col j => x0 col j + x1 col j) x2,
        dotR60_add_r60 (A_term r) x0 x1]
    have hW : dotR60 (A_term r) y = fun j => w0 r j + w1 r j + w2 r j := by
      have hyEq : y = fun col j => (y0 col j + y1 col j) + y2 col j := funext hYRqSum
      rw [hyEq, dotR60_add_r60 (A_term r) (fun col j => y0 col j + y1 col j) y2,
        dotR60_add_r60 (A_term r) y0 y1]
    have hMain := hVerifyParty r x y z hZRq k
    rw [hMain, hW, hT]
  have hInf : ∀ col k, (zInt col k).natAbs ≤ 3 * B_party := by
    intro col k
    have h1 := Int.natAbs_add_le (zInt0 col k + zInt1 col k) (zInt2 col k)
    have h2 := Int.natAbs_add_le (zInt0 col k) (zInt1 col k)
    have b0 := hz0 col k
    have b1 := hz1 col k
    have b2 := hz2 col k
    dsimp only [zInt, zInt0, zInt1, zInt2] at h1 h2 ⊢
    omega
  have hL2 : finSum (fun col : Fin width => finSum (fun k : Fin 64 => zInt col k * zInt col k)) ≤
      ((width * 64 * (3 * B_party) * (3 * B_party) : Nat) : Int) := by
    have hRow : ∀ col : Fin width,
        finSum (fun k : Fin 64 => zInt col k * zInt col k) ≤
          ((64 * ((3 * B_party) * (3 * B_party)) : Nat) : Int) := by
      intro col
      have hle := finSum_le (fun k : Fin 64 => zInt col k * zInt col k)
        (fun _ => (((3 * B_party) * (3 * B_party) : Nat) : Int))
        (fun k => sq_natAbs_le_mul (hInf col k))
      rw [finSum_const_int, ← Int.natCast_mul] at hle
      exact hle
    have hAll := finSum_le
      (fun col : Fin width => finSum (fun k : Fin 64 => zInt col k * zInt col k))
      (fun _ => ((64 * ((3 * B_party) * (3 * B_party)) : Nat) : Int)) hRow
    rw [finSum_const_int, ← Int.natCast_mul] at hAll
    have hAssoc : width * (64 * ((3 * B_party) * (3 * B_party))) =
        width * 64 * (3 * B_party) * (3 * B_party) := by ac_rfl
    simpa only [hAssoc] using hAll
  refine ⟨hZInt, fun col k => ⟨congrFun (hZRqSum col) k, congrFun (hZRq col) k⟩,
    fun r k => ⟨hVerifyAgg r k, hVerifyParty r x0 y0 z0 hZ0Rq k,
      hVerifyParty r x1 y1 z1 hZ1Rq k, hVerifyParty r x2 y2 z2 hZ2Rq k⟩,
    hInf, hL2, ?_, by decide +kernel⟩
  intro twoCol
  refine ⟨?_, ?_⟩
  · intro hB col k
    have hc := hInf col k
    have hNoWrap : statLhlZk72InfBound twoCol < P60 / 2 := by
      cases twoCol <;> decide
    exact ⟨Nat.le_trans hc hB, Nat.lt_of_le_of_lt (Nat.le_trans hc hB) hNoWrap⟩
  · intro hSq
    have hNat : width * 64 * (3 * B_party) * (3 * B_party) ≤ statLhlZk72L2SqBound twoCol width rank := by
      unfold statLhlZk72L2SqBound
      have hW : width * 64 ≤ (width + rank) * 64 := Nat.mul_le_mul_right 64 (Nat.le_add_right width rank)
      calc width * 64 * (3 * B_party) * (3 * B_party)
          = (width * 64) * ((3 * B_party) * (3 * B_party)) := by ac_rfl
        _ ≤ ((width + rank) * 64) * (2 * 2 ^ (2 * statLhlZk72Rice twoCol)) :=
            Nat.mul_le_mul hW hSq
        _ = 2 * ((width + rank) * 64) * 2 ^ (2 * statLhlZk72Rice twoCol) := by ac_rfl
    exact Int.le_trans hL2 (Int.ofNat_le.mpr hNat)

/-! ## 5. 2-Column (`columns = 2`) Statistical-LHL 255-Subset Entropy & Finite TV Hiding Proof -/

/-- Released `R_60` rings in 2-column `hop`:
    `2 × 24` root rings + `3` diagonal tie rings + `6` cross-tie rings = `57` rings. -/
def twoColReleasedRings : Nat := 2 * 24 + 3 + 6

/-- Uniform 18-bit salt rings per column in 2-column `StatisticalLhlZk`:
    `92` base secret rings + `14` pad/tie mask rings = `106` rings per column. -/
def twoColPerColRings : Nat := 92 + 14

/-- Total uniform 18-bit salt rings across the 2 columns (`2 × 106 = 212` rings). -/
def twoColTotalRings : Nat := 2 * twoColPerColRings

/-- Output capacity in bits on CRT slot subset `S` of size `s'`:
    `57 * 8 * s' * 60 = 27360 * s'`. -/
def twoColCapacity (S : V4.Support) : Nat :=
  twoColReleasedRings * 8 * V4.slots S * 60

/-- Unadjusted 2-column source min-entropy in bits on CRT slot subset `S` of size `s'`:
    `s' * 8 * 212 * 18 = 30528 * s'`. -/
def twoColRawEntropy (S : V4.Support) : Nat :=
  V4.slots S * 8 * twoColTotalRings * 18

/-- Tie-mask-adjusted 2-column source min-entropy after deducting `fixedDigits` zeroed
    18-bit constant-term mask digits (`24` for `2 × 12` deployed mask digits, or `36`
    conservatively covering all `9` diagonal + cross ties × `4` limbs). -/
def twoColEntropy (fixedDigits : Nat) (S : V4.Support) : Nat :=
  twoColRawEntropy S - fixedDigits * 18

set_option exponentiation.threshold 512 in
/-- **2-Column (`columns = 2`) Statistical-LHL 255-Subset Entropy Bound
    (`stat_lhl_two_col_92_all_255_subsets_bound`)**:
    In 2-column `hop`, `2 × 24` root rings + `3` diagonal tie rings + `6` cross-tie rings
    `= 57` released rings (`57 * 8 * s' * 60 = 27360 * s'` capacity bits on any nonempty CRT
    slot subset `S` of size `1 ≤ s' ≤ 8`).
    With `92` base secret rings + `14` pad/tie mask rings `= 106` uniform 18-bit rings per
    column (`2 × 106 = 212` rings total across the 2 columns), proves for EVERY nonempty CRT
    slot subset `S` (`1 ≤ s' ≤ 8`, all `2^8 - 1 = 255` supports):
    - `rawEntropy(s') - capacity(s') = 3168 * s' ≥ 256 + 8`;
    - `entropy24(s') - capacity(s') ≥ 256 + 8` (deducting all `24` deployed constant-term mask digits;
      at `s' = 1`: `30096 - 27360 = 2736 ≥ 264`);
    - `entropy36(s') - capacity(s') ≥ 256 + 8` (conservatively deducting all `36 = 9 × 4` tie mask digits;
      at `s' = 1`: `29880 - 27360 = 2520 ≥ 264`);
    - Exact exponential collision + 255-subset union bound:
      `256 * (2^128 * 2^128) * 2^{capacity(S)} ≤ 2^{entropy36(S)}` (covering `2^{-128}` LHL
      statistical distance + `2^8 > 255` union bound across all 255 nonempty CRT supports!). -/
theorem stat_lhl_two_col_92_all_255_subsets_bound (S : V4.Support) (nonempty : ∃ j, S j) :
    let s' := V4.slots S
    let capacity := twoColCapacity S
    let rawEntropy := twoColRawEntropy S
    let entropy24 := twoColEntropy 24 S
    let entropy36 := twoColEntropy 36 S
    P60 < 2 ^ 60 ∧ 2 ^ 8 - 1 = (255 : Nat) ∧ 1 ≤ s' ∧ s' ≤ 8 ∧
    twoColReleasedRings = 57 ∧ twoColPerColRings = 106 ∧ twoColTotalRings = 212 ∧
    capacity + (256 + 8) ≤ rawEntropy ∧ rawEntropy = capacity + 3168 * s' ∧
    capacity + (256 + 8) ≤ entropy24 ∧
    (s' = 1 → entropy24 = 30096 ∧ capacity = 27360) ∧
    capacity + (256 + 8) ≤ entropy36 ∧
    (s' = 1 → entropy36 = 29880 ∧ capacity = 27360) ∧
    256 * (V4.size 128 * V4.size 128) * V4.size capacity ≤ V4.size entropy36 := by
  intro s' capacity rawEntropy entropy24 entropy36
  obtain ⟨j, hj⟩ := nonempty
  have lo : 1 ≤ s' := List.length_pos_of_mem (List.mem_filter.mpr ⟨List.mem_finRange j, hj⟩)
  have hi : s' ≤ 8 := by simpa [s', V4.slots] using List.length_filter_le S (List.finRange 8)
  have hGap36 : 8 + (128 + 128) + capacity ≤ entropy36 := by
    simp only [capacity, entropy36, twoColEntropy, twoColRawEntropy, twoColCapacity,
      twoColReleasedRings, twoColTotalRings, twoColPerColRings]
    change 8 + (128 + 128) + (2 * 24 + 3 + 6) * 8 * s' * 60 ≤
      s' * 8 * (2 * (92 + 14)) * 18 - 36 * 18
    omega
  have hExp : 256 * (V4.size 128 * V4.size 128) * V4.size capacity ≤ V4.size entropy36 := by
    have h := Rat.natCast_le_natCast.mpr (Nat.pow_le_pow_right (n := 2) (by decide) hGap36)
    rw [Nat.pow_add, Nat.pow_add 2 8, Nat.pow_add 2 128,
      Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_mul] at h
    exact h
  refine ⟨by decide, by decide, lo, hi, rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, hExp⟩
  all_goals
    simp only [capacity, rawEntropy, entropy24, entropy36, twoColEntropy, twoColRawEntropy,
      twoColCapacity, twoColReleasedRings, twoColTotalRings, twoColPerColRings]
    change _
    omega

/-! ### Full Finite Statistical LHL (`TV < 2^{-128}`) for 2-Column 212-Ring Salts -/

/-- Full 2-column salt block: `2 × (92 + 14) = 212` rings of `64` centered 18-bit digits. -/
abbrev TwoColSalt := Fin twoColTotalRings → Fin 64 → V4.Digit

/-- CRT projection of a 2-column 212-ring salt onto the `8` slots of `R_60`. -/
def projectTwoColSalt (a : TwoColSalt) (j : Fin 8) (r : Fin twoColTotalRings) :=
  rqToSlots P60 8 ZETA16 (fun i => V4.center (a r i)) j

private def highTwoColDigits (S : V4.Support) (a : TwoColSalt)
    (r : Fin twoColTotalRings) (i : Fin (64 - 8 * V4.slots S)) : V4.Digit :=
  a r ⟨i.val + 8 * V4.slots S, by omega⟩

private theorem highTwoCol_inj (S : V4.Support) (hn : ∃ i, S i) (a b : TwoColSalt)
    (slot : ∀ j, S j → projectTwoColSalt a j = projectTwoColSalt b j)
    (eq : highTwoColDigits S a = highTwoColDigits S b) : a = b := by
  funext r i
  have e := V4.projection_injective S hn (fun k => V4.center (a r k)) (fun k => V4.center (b r k))
    (fun k hk => by
      let pos : Fin (64 - 8 * V4.slots S) := ⟨k.val - 8 * V4.slots S, by omega⟩
      have h := congrFun (congrFun eq r) pos
      simp only [highTwoColDigits, pos, Nat.sub_add_cancel hk, Fin.eta] at h
      rw [h])
    (fun j hj => congrFun (slot j hj) r)
  exact V4.center_inj (congrFun e i)

private def finTables {A : Type} (xs : List A) : (k : Nat) → List (Fin k → A)
  | 0 => [Fin.elim0]
  | k + 1 => xs.flatMap fun a => (finTables xs k).map fun f => Fin.cases a f

private theorem finTables_mem {A : Type} (xs : List A) (full : ∀ a, a ∈ xs) (k : Nat)
    (t : Fin k → A) : t ∈ finTables xs k := by
  induction k with
  | zero =>
    rw [finTables, List.mem_singleton]
    exact funext fun i => Fin.elim0 i
  | succ k ih =>
    rw [finTables]
    refine List.mem_flatMap.mpr ⟨t 0, full _, List.mem_map.mpr ⟨fun i => t i.succ, ih _, ?_⟩⟩
    funext i
    cases i using Fin.cases <;> rfl

private theorem finTables_length {A : Type} (xs : List A) (k : Nat) :
    (finTables xs k).length = xs.length ^ k := by
  induction k with
  | zero => simp [finTables]
  | succ k ih =>
    have len (l : List A) :
        (l.flatMap fun a => (finTables xs k).map fun f => (Fin.cases a f : Fin (k + 1) → A)).length =
          xs.length ^ k * l.length := by
      induction l with
      | nil => simp
      | cons a l hl =>
        rw [List.flatMap_cons, List.length_append, List.length_map, ih, hl, List.length_cons,
          Nat.mul_succ, Nat.add_comm]
    rw [finTables, len, Nat.pow_succ]

private def allNonemptySupports : List V4.Support :=
  (finTables [false, true] 8).filter fun s => (List.finRange 8).any s

private theorem allNonemptySupports_mem (S : V4.Support) :
    S ∈ allNonemptySupports ↔ ∃ i, S i := by
  rw [allNonemptySupports, List.mem_filter]
  have full : ∀ x : Bool, x ∈ [false, true] := by decide
  simp only [finTables_mem _ full, true_and, List.any_eq_true, List.mem_finRange]

private theorem allNonemptySupports_length : allNonemptySupports.length = 255 := by
  decide +kernel

private theorem list_sum_mul {A : Type} (l : List A) (c : Rat) (f : A → Rat) :
    (l.map fun a => c * f a).sum = c * (l.map f).sum := by
  induction l with
  | nil => exact (Rat.mul_zero c).symm
  | cons a ls ih => simp only [List.map_cons, List.sum_cons, ih, Rat.mul_add]

private theorem list_sum_const {A : Type} (l : List A) (c : Rat) :
    (l.map fun _ => c).sum = (l.length : Rat) * c := by
  induction l with
  | nil => simp
  | cons a ls ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Rat.natCast_add, Rat.natCast_ofNat]
    grind only

private theorem list_sum_le {A : Type} (l : List A) (f g : A → Rat) (h : ∀ a ∈ l, f a ≤ g a) :
    (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => exact Rat.le_refl
  | cons a ls ih =>
    simp only [List.map_cons, List.sum_cons]
    have h1 := h a (.head _)
    have h2 := ih fun b hb => h b (.tail _ hb)
    grind only

private theorem sample_sum_list {A B : Type} (s : V4.Sample A) (l : List B) (f : A → B → Rat) :
    s.E (fun a => (l.map (f a)).sum) = (l.map fun b => s.E fun a => f a b).sum := by
  induction l with
  | nil => simpa using s.const 0
  | cons b bs ih =>
    simp only [List.map_cons, List.sum_cons, s.add, ih]

open Classical in
private theorem twoCol_fibre_count (salts : List TwoColSalt) (nd : salts.Nodup)
    (x : TwoColSalt) (S : V4.Support) (hn : ∃ i, S i) :
    let inClass := fun z => decide (∀ i, S i → projectTwoColSalt x i = projectTwoColSalt z i)
    (salts.filter inClass).length ≤ 2 ^ (18 * (64 - 8 * V4.slots S) * twoColTotalRings) := by
  intro inClass
  let group := salts.filter inClass
  let values := finTables (finTables (List.finRange (2 ^ 18)) (64 - 8 * V4.slots S)) twoColTotalRings
  have distinct : (group.map (highTwoColDigits S)).Nodup := by
    apply List.pairwise_map.mpr
    have aux (l : List TwoColSalt) (nd' : l.Nodup)
        (ok : ∀ a ∈ l, ∀ j, S j → projectTwoColSalt x j = projectTwoColSalt a j) :
        l.Pairwise (fun a b => highTwoColDigits S a ≠ highTwoColDigits S b) := by
      induction l with
      | nil => exact List.Pairwise.nil
      | cons a l ih =>
        have h := List.nodup_cons.mp nd'
        apply List.pairwise_cons.mpr
        refine ⟨fun b hb eq => ?_, ih h.2 (fun b hb => ok b (.tail _ hb))⟩
        exact h.1 ((highTwoCol_inj S hn a b (fun j hj =>
          (ok a List.mem_cons_self j hj).symm.trans (ok b (.tail _ hb) j hj)) eq).symm ▸ hb)
    exact aux group (nd.sublist List.filter_sublist) fun a ha =>
      _root_.of_decide_eq_true (List.mem_filter.mp ha).2
  have bound := distinct.length_le_of_subset (l₂ := values)
    (fun a _ => finTables_mem _ (finTables_mem _ List.mem_finRange _) twoColTotalRings a)
  unfold values at bound
  rw [List.length_map, finTables_length, finTables_length, List.length_finRange,
    ← Nat.pow_mul, ← Nat.pow_mul] at bound
  simpa only [Nat.mul_assoc] using bound

noncomputable section TwoColLhl

open Classical

private theorem twoCol_orthogonal {Y : Type} (ys : V4.Sample Y) (m : Rat)
    (uniform : ∀ y, m * ys.E (V4.hit y) = 1) (a b : Y) :
    ys.E (fun y => V4.signal m a y * V4.signal m b y) = m * V4.hit a b + (-1) := by
  have same (y : Y) : V4.hit a y * V4.hit b y = V4.hit a b * V4.hit a y := by
    unfold V4.hit
    split <;> split <;> split <;> grind only
  have eq : (fun y => V4.signal m a y * V4.signal m b y) =
      fun y => (m * V4.hit a b - 1) * (m * V4.hit a y) + (-1) * (m * V4.hit b y) + 1 := by
    funext y; unfold V4.signal; have := same y; grind only
  rw [eq, ys.add, ys.add, ys.mul, ys.mul, ys.mul, ys.mul, ys.const, uniform, uniform]
  grind only

private theorem twoCol_moment {A K Y : Type} (keys : V4.Sample K) (ys : V4.Sample Y)
    (salts : V4.Sample A) (m : Rat) (hash : K → A → Y)
    (uniform : ∀ y, m * ys.E (V4.hit y) = 1) :
    keys.E (fun k => ys.E fun y => V4.deviation salts m hash k y * V4.deviation salts m hash k y) =
    salts.E (fun x => salts.E fun z => V4.excess keys m hash x z) := by
  have sq (s : V4.Sample A) (f : A → Rat) :
      s.E f * s.E f = s.E (fun x => s.E fun z => f x * f z) := by
    simp only [V4.Sample.mul]
    have eq (x : A) : f x * s.E f = s.E f * f x := Rat.mul_comm _ _
    simp only [eq, V4.Sample.mul]
  have ex {U V : Type} (s : V4.Sample U) (t : V4.Sample V) (f : U → V → V → Rat) :
      s.E (fun i => t.E fun x => t.E fun z => f i x z) =
        t.E (fun x => t.E fun z => s.E fun i => f i x z) := by
    rw [s.commute t]
    apply congrArg t.E
    funext x
    exact s.commute t _
  simp only [V4.deviation, sq]
  simp only [ex ys salts]
  rw [ex keys salts]
  apply congrArg salts.E
  funext x
  apply congrArg salts.E
  funext z
  simp only [twoCol_orthogonal ys m uniform, V4.Sample.add, V4.Sample.mul, V4.Sample.const, V4.excess]

private def twoColCharge {A T : Type} (project : A → Fin 8 → T) (x z : A) (S : V4.Support) : Rat :=
  V4.size (twoColCapacity S) * V4.hit S (V4.agree project x z)

private theorem twoCol_pointwise {A K Y T : Type} (keys : V4.Sample K) (m : Rat) (hash : K → A → Y)
    (project : A → Fin 8 → T) (x z : A)
    (collision : m * keys.E (fun k => V4.hit (hash k x) (hash k z)) ≤
      V4.size (twoColCapacity (V4.agree project x z))) :
    V4.excess keys m hash x z ≤ (allNonemptySupports.map (twoColCharge project x z)).sum := by
  let S := V4.agree project x z
  have nn (l : List V4.Support) : 0 ≤ (l.map (twoColCharge project x z)).sum := by
    rw [← Rat.mul_zero (l.length : Rat), ← list_sum_const]
    apply list_sum_le
    intro t _
    unfold twoColCharge V4.hit
    split
    · rw [Rat.mul_one]; exact Rat.natCast_nonneg
    · rw [Rat.mul_zero]; exact Rat.le_refl
  unfold V4.excess
  by_cases some : ∃ i, S i
  · have mem := (allNonemptySupports_mem S).mpr some
    have part (l : List V4.Support) (hl : S ∈ l) :
        V4.size (twoColCapacity S) ≤ (l.map (twoColCharge project x z)).sum := by
      induction l with
      | nil => contradiction
      | cons t l ih =>
        simp only [List.map_cons, List.sum_cons]
        rcases List.mem_cons.mp hl with rfl | later
        · have val : twoColCharge project x z S = V4.size (twoColCapacity S) := by
            unfold twoColCharge V4.hit
            rw [ite_eq_left (show S = V4.agree project x z from rfl), Rat.mul_one]
          rw [val]
          have := nn l
          grind only
        · have nonneg := nn [t]
          simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Rat.add_zero] at nonneg
          have := ih later
          grind only
    have := part allNonemptySupports mem
    unfold S at *
    grind only
  · have empty : S = fun _ => false := by
      funext i
      cases h : S i with
      | false => rfl
      | true => exact False.elim (some ⟨i, h⟩)
    have ec : V4.size (twoColCapacity (V4.agree project x z)) = 1 := by
      change V4.size (twoColCapacity S) = 1
      rw [empty]
      rw [show twoColCapacity (fun _ => false) = 0 by decide, V4.size, Nat.pow_zero, Rat.natCast_ofNat]
    have := nn allNonemptySupports
    grind only

private theorem twoCol_tangent (q a : Rat) : 2 * q * a.abs ≤ q * q * (a * a) + 1 := by
  have sq (z : Rat) : 0 ≤ z * z := by
    rcases Rat.nonneg_total z with h | h
    · exact Rat.mul_nonneg h h
    · simpa only [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg] using Rat.mul_nonneg h h
  have := sq (q * a.abs - 1)
  rcases (Rat.le_total : 0 ≤ a ∨ a ≤ 0) with h | h
  · rw [Rat.abs_of_nonneg h] at *
    grind only
  · rw [Rat.abs_of_nonpos h] at *
    grind only

/-- **Full Finite Statistical-LHL Hiding for 2-Column 212-Ring `PM60` Salts
    (`two_col_92_pm60_statistical_hiding`)**:
    Combines `V4.projection_injective`, the 212-ring high-digit fibre bound, and
    `stat_lhl_two_col_92_all_255_subsets_bound` across all `255` nonempty CRT supports
    to prove `TV((key, hash(key, salt)), (key, U)) < 2^{-128}` for any 2-column salt
    distribution with `fixed ≤ 36` zeroed constant-term tie mask digits and
    `2^{((212 * 64 - fixed) * 18)} ≤ |salts|`! -/
theorem two_col_92_pm60_statistical_hiding {K Y : Type}
    (keys : V4.Sample K) (ys : V4.Sample Y) (salts : V4.Sample TwoColSalt)
    (nd : salts.data.Nodup)
    (fixed : Nat) (hFixed : fixed ≤ 36)
    (large : 2 ^ ((twoColTotalRings * 64 - fixed) * 18) ≤ salts.data.length)
    (m : Rat) (hash : K → TwoColSalt → Y)
    (uniform : ∀ y, m * ys.E (V4.hit y) = 1)
    (collision : ∀ x z, m * keys.E (fun k => V4.hit (hash k x) (hash k z)) ≤
      V4.size (twoColCapacity (V4.agree projectTwoColSalt x z))) :
    V4.distance keys ys salts m hash < 1 / V4.size 128 := by
  have minEntropy : ∀ (x : TwoColSalt) (S : V4.Support), (∃ i, S i) →
      V4.size (twoColEntropy 36 S) * salts.E (V4.fibre projectTwoColSalt x S) ≤ 1 := by
    intro x S hn
    let bits := twoColEntropy fixed S
    let inClass := fun z => decide (∀ i, S i → projectTwoColSalt x i = projectTwoColSalt z i)
    have count (l : List TwoColSalt) :
        (l.map (V4.fibre projectTwoColSalt x S)).sum = ((l.filter inClass).length : Rat) := by
      induction l with
      | nil => rfl
      | cons z l ih =>
        rw [List.map_cons, List.sum_cons, ih]
        by_cases e : ∀ i, S i → projectTwoColSalt x i = projectTwoColSalt z i
        · have h : inClass z = true := decide_eq_true e
          rw [List.filter_cons_of_pos h, List.length_cons, Rat.natCast_add, Rat.natCast_ofNat,
            V4.fibre, ite_eq_left e, Rat.add_comm]
        · have h : ¬ inClass z = true := fun he => e (_root_.of_decide_eq_true he)
          rw [List.filter_cons_of_neg h, V4.fibre, ite_eq_right e, Rat.zero_add]
    have hBounds := stat_lhl_two_col_92_all_255_subsets_bound S hn
    have hBitsEq : bits + 18 * (64 - 8 * V4.slots S) * twoColTotalRings =
        (twoColTotalRings * 64 - fixed) * 18 := by
      have hlo : 1 ≤ V4.slots S := hBounds.2.2.1
      have hhi : V4.slots S ≤ 8 := hBounds.2.2.2.1
      unfold bits twoColEntropy twoColRawEntropy twoColTotalRings twoColPerColRings
      omega
    have hMonoEnt : twoColEntropy 36 S ≤ bits := by
      unfold bits twoColEntropy twoColRawEntropy twoColTotalRings twoColPerColRings
      omega
    have card : 2 ^ twoColEntropy 36 S * (salts.data.filter inClass).length ≤ salts.data.length := by
      have h1 : 2 ^ twoColEntropy 36 S ≤ 2 ^ bits := Nat.pow_le_pow_right (by decide) hMonoEnt
      calc 2 ^ twoColEntropy 36 S * (salts.data.filter inClass).length
          ≤ 2 ^ bits * (salts.data.filter inClass).length := Nat.mul_le_mul_right _ h1
        _ ≤ 2 ^ bits * 2 ^ (18 * (64 - 8 * V4.slots S) * twoColTotalRings) :=
            Nat.mul_le_mul_left _ (twoCol_fibre_count salts.data nd x S hn)
        _ = 2 ^ (bits + 18 * (64 - 8 * V4.slots S) * twoColTotalRings) := (Nat.pow_add ..).symm
        _ = 2 ^ ((twoColTotalRings * 64 - fixed) * 18) := by rw [hBitsEq]
        _ ≤ salts.data.length := large
    have rate := Rat.natCast_le_natCast.mpr card
    rw [Rat.natCast_mul] at rate
    change V4.size (twoColEntropy 36 S) * ((salts.data.length : Rat)⁻¹ *
      (salts.data.map (V4.fibre projectTwoColSalt x S)).sum) ≤ 1
    rw [count, V4.size]
    have pos := Rat.natCast_pos.mpr salts.pos
    have h := Rat.mul_le_mul_of_nonneg_right rate (Rat.le_of_lt (Rat.inv_pos.mpr pos))
    rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)] at h
    grind only
  let q := V4.size 128
  let B := 256 * (q * q)
  have qpos : 0 < q := Rat.natCast_pos.mpr (Nat.pow_pos (by decide))
  have Bnn : 0 ≤ B := Rat.mul_nonneg (by decide)
    (Rat.mul_nonneg (Rat.le_of_lt qpos) (Rat.le_of_lt qpos))
  have oneSup (x : TwoColSalt) (S : V4.Support) (hn : ∃ i, S i) :
      B * salts.E (fun z => twoColCharge projectTwoColSalt x z S) ≤ 1 := by
    have comp : salts.E (fun z => V4.hit S (V4.agree projectTwoColSalt x z)) ≤
        salts.E (V4.fibre projectTwoColSalt x S) := by
      apply V4.Sample.mono
      intro z
      unfold V4.hit V4.fibre
      split
      next eq =>
        rw [ite_eq_left (show ∀ i, S i → projectTwoColSalt x i = projectTwoColSalt z i from
          fun i h => _root_.of_decide_eq_true
            (show decide (projectTwoColSalt x i = projectTwoColSalt z i) = true from
              (congrFun eq i).symm.trans h))]
        exact Rat.le_refl
      next => split <;> grind only
    have nn : 0 ≤ salts.E (V4.fibre projectTwoColSalt x S) := by
      rw [← salts.const 0]
      apply V4.Sample.mono
      intro z; unfold V4.fibre; split <;> grind only
    unfold twoColCharge
    rw [V4.Sample.mul, ← Rat.mul_assoc]
    have hBud := (stat_lhl_two_col_92_all_255_subsets_bound S hn).2.2.2.2.2.2.2.2.2.2.2.2.2
    exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left comp
      (Rat.mul_nonneg Bnn Rat.natCast_nonneg))
      (Rat.le_trans (Rat.mul_le_mul_of_nonneg_right hBud nn) (minEntropy x S hn))
  have row (x : TwoColSalt) : B * salts.E (V4.excess keys m hash x) ≤ 255 := by
    have h := salts.mono fun z => twoCol_pointwise keys m hash projectTwoColSalt x z (collision x z)
    apply Rat.le_trans (Rat.mul_le_mul_of_nonneg_left h Bnn)
    rw [sample_sum_list, ← list_sum_mul]
    have costs := list_sum_le allNonemptySupports
      (fun S => B * salts.E fun z => twoColCharge projectTwoColSalt x z S) (fun _ => 1)
      (fun S mem => oneSup x S ((allNonemptySupports_mem S).mp mem))
    rw [list_sum_const, allNonemptySupports_length, Rat.natCast_ofNat, Rat.mul_one] at costs
    exact costs
  have variance := salts.mono row
  rw [V4.Sample.mul, V4.Sample.const, ← twoCol_moment keys ys salts m hash uniform] at variance
  have t := keys.mono fun k => ys.mono fun y => twoCol_tangent q (V4.deviation salts m hash k y)
  simp only [V4.Sample.add, V4.Sample.mul, V4.Sample.const] at t
  apply Rat.lt_of_mul_lt_mul_right _ (Rat.le_of_lt qpos)
  rw [Rat.div_mul_cancel (Rat.ne_of_gt qpos)]
  unfold V4.distance
  unfold B at variance
  grind only

end TwoColLhl

end Spliff.CoSpliff
