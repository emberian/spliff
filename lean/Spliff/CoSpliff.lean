import Spliff.UnifiedProtocol

/-!
# `Spliff.CoSpliff` — Three-party `REP3` collaborative proving (`co-SPLIFF`)

The v0.3.0 wire allows `columns ∈ {0, 1, 3, 5}`, encoded as 0, 2, 4, 6.
Three-party direct receipts use profile `CoSpliffZk` (tag 5), one opening
(`columns = 1`), Rice parameter 30 and fewer than 112000 bytes.
Rust uses `spliff/rep3/session/v1` for edge tapes and `spliff/rep3/lift-sign/v1`
for signs. The direct loop caps sumcheck depth at 16 and attempts at 256.
The separate Gram experiment commits under `spliff/rep3/gram/share-commitment/v1`
and absorbs `gram-share-commitments` under `spliff/rep3/gram/v2` before folding.
The algebra below takes the coins and lift as inputs.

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

4. **Linear reconstruction of the opened response (`cospliff_response_reconstruction`)**:
   Under additive mask sharing `y = y0 + y1 + y2` and witness sharing `x = x0 + x1 + x2`,
   `z_p = y_p + c * x_p` reconstructs `z = y + c * x` and the opened sums satisfy
   `A_term * z ≡ (w0 + w1 + w2) + c * (T0 + T1 + T2) (mod P60)`.

4a. **Hidden Gram fold (`rep3_gram_difference_packet_is_tape_only`,
   `rep3_gram_difference_packets_sum_to_zero`)**: the packet a party broadcasts in the folded
   identity check of `co_spliff/gram.rs` equals `alphaᵀ mask alpha + check`, a function of its
   edge tapes alone, and the three packets sum to zero. No function of `G` is opened.

4b. **Exact rejection on the data coordinates (`box_rejection_exact`, `acceptingMasks_eq`)**:
   for shifts `|v_i| ≤ beta` every response in the inner box has exactly one mask, accepted masks
   of two shifts correspond by translation, and `top - 2 beta` of `top` masks are accepted
   whatever the shift is. This is the predicate `co_spliff/direct.rs` evaluates under REP3.

4c. **Pads, local rejection and the composed public view (`limbs_recombine`,
   `three_party_pad_hides`, `rejection_accepted_mass`, `rejection_exact_on_unclamped`,
   `cospliff_public_transcript_witness_independent`, `cospliff_tag5_parameters`)**: one party's
   uniform limb group hides an opened tie or sumcheck value from the other two; a party's
   rejection test opens a short response `z` with mass `D z / M` whatever its secret, where it
   does not clamp; and an explicit bijection of the uniform coins carries the opened ties and
   sumcheck values, the data bit and the data response of one witness to those of any other
   while keeping that mass. The image bounds below are separate.

5. **Exact images** (`cospliff_rejected_attempt_and_root_lhl_hiding`).
   Under the source, rejection and slot collision hypotheses,
   the key-averaged distance to uniform is below `2^-128` for each image.

6. **Historical two-column model (retired) Statistical-LHL 255-Subset Entropy & TV Hiding Proof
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
    finSum f = finSum g := congrArg finSum (funext h)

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

/-- Each tile of `GramShare::triangle` reuses the sum of the two left
components across columns. The identity also holds after reduction modulo 2^32. -/
theorem rep3_local_gram_factored {N K : Nat} (U W : Fin N → Fin K → Int) (a b : Fin K) :
    rep3LocalGram U W a b =
      finSum fun i : Fin N => (U i a + W i a) * U i b + U i a * W i b := by
  unfold rep3LocalGram gramMat
  rw [← finSum_add, ← finSum_add]
  apply finSum_congr
  intro i
  rw [Int.add_mul]
  omega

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
    (h : ∀ i, f i = g i) : finSumR f = finSumR g := congrArg finSumR (funext h)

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

/-! ## 4. Linear reconstruction of the opened response over `R_60` -/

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

/-- **Linear reconstruction of the opened response (`cospliff_response_reconstruction`)**.

    Models `co_spliff/direct.rs`: `Prover::commit` and `Prover::mask` (each party maps its own
    additive component of `x` and of the mask `y` under the public key), `Prover::respond`
    (`z_p = y_p + c x_p`) and `open` (the sum of the three broadcasts). The components are
    arbitrary integer representatives, as the data components are uniform field elements.

    1. `z_0 + z_1 + z_2 = y + c x` over `ℤ[X]/(X^64 + 1)`, and the same in `R_60`;
    2. `A z = (w_0 + w_1 + w_2) + c (T_0 + T_1 + T_2)` in `R_60`, the equation the verifier
       checks on the opened sums.

    Not modelled here: which responses are opened. That is the content of
    `box_rejection_exact` and `cospliff_public_transcript_witness_independent` below. -/
theorem cospliff_response_reconstruction {rank width : Nat}
    (A_term : Fin rank → Fin width → R60)
    (cInt : Fin 64 → Int)
    (xInt0 xInt1 xInt2 yInt0 yInt1 yInt2 : Fin width → Fin 64 → Int) :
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
    (∀ col k, zInt col k = yInt col k + mulPolyInt64 cInt (xInt col) k) ∧
    (∀ col k,
      z col k = z0 col k + z1 col k + z2 col k ∧
      z col k = y col k + mulRq P60 64 c (x col) k) ∧
    (∀ (r : Fin rank) (k : Fin 64),
      dotR60 (A_term r) z k =
        (w0 r k + w1 r k + w2 r k) +
          mulRq P60 64 c (fun j => T0 r j + T1 r j + T2 r j) k) := by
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
    have hfn : z = fun col j => y col j + mulRq P60 64 c (x col) j := funext hZRq
    rw [hfn, dotR60_add_r60, dotR60_scale_r60, hW, hT]
  exact ⟨hZInt, fun col k => ⟨congrFun (hZRqSum col) k, congrFun (hZRq col) k⟩, hVerifyAgg⟩

/-! ## 4a. Hidden Gram fold: a party's broadcast is a function of its tapes -/

/-- `(alphaᵀ G alpha)_{s, t}` for a `K × K` integer matrix `G`. -/
def foldForm {K tau : Nat} (Alpha : Fin K → Fin tau → Int) (G : Fin K → Fin K → Int)
    (s t : Fin tau) : Int :=
  finSum fun a : Fin K => finSum fun b : Fin K => Alpha a s * G a b * Alpha b t

private theorem foldForm_add {K tau : Nat} (Alpha : Fin K → Fin tau → Int)
    (G H : Fin K → Fin K → Int) (s t : Fin tau) :
    foldForm Alpha (fun a b => G a b + H a b) s t =
      foldForm Alpha G s t + foldForm Alpha H s t := by
  unfold foldForm
  rw [← finSum_add]
  apply finSum_congr
  intro a
  rw [← finSum_add]
  apply finSum_congr
  intro b
  grind only

private theorem foldForm_zero {K tau : Nat} (Alpha : Fin K → Fin tau → Int) (s t : Fin tau) :
    foldForm Alpha (fun _ _ => 0) s t = 0 := by
  unfold foldForm
  have inner : ∀ a : Fin K,
      (finSum fun b : Fin K => Alpha a s * (0 : Int) * Alpha b t) = 0 := by
    intro a
    have h : (finSum fun b : Fin K => Alpha a s * (0 : Int) * Alpha b t) =
        finSum fun _ : Fin K => (0 : Int) :=
      finSum_congr fun b => by rw [Int.mul_zero, Int.zero_mul]
    rw [h, finSum_const_int, Int.mul_zero]
  have outer : (finSum fun a : Fin K => finSum fun b : Fin K => Alpha a s * (0 : Int) * Alpha b t) =
      finSum fun _ : Fin K => (0 : Int) := finSum_congr inner
  rw [outer, finSum_const_int, Int.mul_zero]

private theorem gramMat_fold {N K tau : Nat} (U W : Fin N → Fin K → Int)
    (Alpha : Fin K → Fin tau → Int) (s t : Fin tau) :
    gramMat (matMulInt U Alpha) (matMulInt W Alpha) s t = foldForm Alpha (gramMat U W) s t := by
  unfold gramMat matMulInt foldForm
  have hExpand : ∀ i : Fin N,
      (finSum fun a : Fin K => U i a * Alpha a s) * (finSum fun b : Fin K => W i b * Alpha b t) =
      finSum fun a : Fin K => finSum fun b : Fin K => Alpha a s * (U i a * W i b) * Alpha b t := by
    intro i
    rw [← finSum_mul_right]
    apply finSum_congr
    intro a
    rw [← finSum_mul_left]
    apply finSum_congr
    intro b
    grind only
  calc (finSum fun i : Fin N =>
          (finSum fun a : Fin K => U i a * Alpha a s) *
          (finSum fun b : Fin K => W i b * Alpha b t))
      = finSum fun i : Fin N => finSum fun a : Fin K =>
          finSum fun b : Fin K => Alpha a s * (U i a * W i b) * Alpha b t :=
        finSum_congr hExpand
    _ = finSum fun a : Fin K => finSum fun i : Fin N =>
          finSum fun b : Fin K => Alpha a s * (U i a * W i b) * Alpha b t :=
        finSum_swap _
    _ = finSum fun a : Fin K => finSum fun b : Fin K =>
          finSum fun i : Fin N => Alpha a s * (U i a * W i b) * Alpha b t :=
        finSum_congr fun a => finSum_swap _
    _ = finSum fun a : Fin K => finSum fun b : Fin K =>
          Alpha a s * (finSum fun i : Fin N => U i a * W i b) * Alpha b t := by
        apply finSum_congr; intro a
        apply finSum_congr; intro b
        rw [finSum_mul_right, finSum_mul_left]

private theorem foldForm_localGram {N K tau : Nat} (U W : Fin N → Fin K → Int)
    (Alpha : Fin K → Fin tau → Int) (s t : Fin tau) :
    foldForm Alpha (rep3LocalGram U W) s t =
      rep3LocalGram (matMulInt U Alpha) (matMulInt W Alpha) s t := by
  have h1 := foldForm_add Alpha (fun a b => gramMat U U a b + gramMat U W a b) (gramMat W U) s t
  have h2 := foldForm_add Alpha (gramMat U U) (gramMat U W) s t
  have e1 := gramMat_fold U U Alpha s t
  have e2 := gramMat_fold U W Alpha s t
  have e3 := gramMat_fold W U Alpha s t
  show foldForm Alpha (fun a b => gramMat U U a b + gramMat U W a b + gramMat W U a b) s t =
    gramMat (matMulInt U Alpha) (matMulInt U Alpha) s t +
      gramMat (matMulInt U Alpha) (matMulInt W Alpha) s t +
      gramMat (matMulInt W Alpha) (matMulInt U Alpha) s t
  omega

/-- One party's broadcast in the folded identity check, `gram.rs::difference`: its share of
    `alpha_sᵀ G alpha_t` minus its share of `⟨Z_s, Z_t⟩`, plus its zero-sum check mask.
    `U, W` are the party's two components of the matrix, `mask` is the symmetric extension of the
    edge-tape mask on its Gram share (`GramShare::triangle`), and `check` is the edge-tape mask of
    the packet. The Rust computes these integers modulo `2^32`. -/
def gramDifferencePacket {N K tau : Nat} (U W : Fin N → Fin K → Int)
    (Alpha : Fin K → Fin tau → Int) (mask : Fin K → Fin K → Int)
    (check : Fin tau → Fin tau → Int) (s t : Fin tau) : Int :=
  foldForm Alpha (fun a b => rep3LocalGram U W a b + mask a b) s t
    - rep3LocalGram (matMulInt U Alpha) (matMulInt W Alpha) s t + check s t

/-- **The difference packet is a function of the tapes (`rep3_gram_difference_packet_is_tape_only`)**.

    A party's local Gram term folds to its local product term identically, so the packet of
    `gram.rs::difference` equals `alphaᵀ mask alpha + check`: the matrix components cancel. Hence
    two matrices give identical packets for fixed tapes and fixed public Alpha. Rust derives
    Alpha under `spliff/rep3/gram/v2` from nonce commitments under
    `spliff/rep3/gram/share-commitment/v1`. Hiding of those hashes is a separate assumption. -/
theorem rep3_gram_difference_packet_is_tape_only {N K tau : Nat}
    (U W U' W' : Fin N → Fin K → Int) (Alpha : Fin K → Fin tau → Int)
    (mask : Fin K → Fin K → Int) (check : Fin tau → Fin tau → Int) (s t : Fin tau) :
    gramDifferencePacket U W Alpha mask check s t = foldForm Alpha mask s t + check s t ∧
    gramDifferencePacket U W Alpha mask check s t =
      gramDifferencePacket U' W' Alpha mask check s t := by
  have hl := foldForm_add Alpha (rep3LocalGram U W) mask s t
  have hf := foldForm_localGram U W Alpha s t
  have hl' := foldForm_add Alpha (rep3LocalGram U' W') mask s t
  have hf' := foldForm_localGram U' W' Alpha s t
  unfold gramDifferencePacket
  constructor <;> omega

/-- **The three packets cancel (`rep3_gram_difference_packets_sum_to_zero`)**: with zero-sum
    Gram-share masks and zero-sum check masks, the opened sum of `gram.rs::fold_with` is `0`
    at every pair `(s, t)`, which is the test that function applies. -/
theorem rep3_gram_difference_packets_sum_to_zero {N K tau : Nat}
    (V0 V1 V2 : Fin N → Fin K → Int) (Alpha : Fin K → Fin tau → Int)
    (m0 m1 m2 : Fin K → Fin K → Int) (c0 c1 c2 : Fin tau → Fin tau → Int)
    (hm : ∀ a b, m0 a b + m1 a b + m2 a b = 0) (hc : ∀ s t, c0 s t + c1 s t + c2 s t = 0)
    (s t : Fin tau) :
    gramDifferencePacket V0 V1 Alpha m0 c0 s t + gramDifferencePacket V1 V2 Alpha m1 c1 s t +
      gramDifferencePacket V2 V0 Alpha m2 c2 s t = 0 := by
  have p0 := (rep3_gram_difference_packet_is_tape_only V0 V1 V0 V1 Alpha m0 c0 s t).1
  have p1 := (rep3_gram_difference_packet_is_tape_only V1 V2 V1 V2 Alpha m1 c1 s t).1
  have p2 := (rep3_gram_difference_packet_is_tape_only V2 V0 V2 V0 Alpha m2 c2 s t).1
  have a1 := foldForm_add Alpha (fun a b => m0 a b + m1 a b) m2 s t
  have a2 := foldForm_add Alpha m0 m1 s t
  have hz : (fun a b => m0 a b + m1 a b + m2 a b) = fun _ _ => (0 : Int) :=
    funext fun a => funext fun b => hm a b
  rw [hz, foldForm_zero] at a1
  have := hc s t
  omega

/-- The hidden Gram check sends 171 little-endian words for the upper triangle
of 18 folded columns. Reduction to wrapping u32 preserves the fixed-coin identity. -/
theorem gram_packet_word {N K : Nat} (U W : Fin N → Fin K → Int)
    (Alpha : Fin K → Fin 18 → Int) (mask : Fin K → Fin K → Int)
    (check : Fin 18 → Fin 18 → Int) (s t : Fin 18) :
    gramDifferencePacket U W Alpha mask check s t % 2^32 =
      (foldForm Alpha mask s t + check s t) % 2^32 := by
  rw [(rep3_gram_difference_packet_is_tape_only U W U W Alpha mask check s t).1]

/-! ## 4b. Exact rejection on the data coordinates -/

/-- `direct.rs::inner`. A data coordinate has the shared uniform mask `u ∈ [0, top)`
    (`top = 2^DATA_BITS`; the opened value is offset by `top / 2`) and the shift `v = (c W)_i`.
    Its response is opened when it lies in the mask range shrunk by `beta` on both sides. -/
def boxAccepts (beta top v u : Int) : Prop := beta ≤ u + v ∧ u + v < top - beta

instance (beta top v u : Int) : Decidable (boxAccepts beta top v u) := by
  unfold boxAccepts
  exact inferInstance

/-- **Box rejection is exact (`box_rejection_exact`)**, for vectors of any length `n` and shifts
    with `|v_i| ≤ beta`, `|v'_i| ≤ beta`. Models the predicate that `direct.rs::predicate`
    evaluates under REP3 and `data_accept` opens.

    1. Every response `z` in the inner box has exactly one mask in `[0, top)^n`, and that mask is
       accepted: the number of masks opening `z` is `1` whatever the shift is.
    2. An accepted mask for `v` lies in `[0, top)^n`, and translating it by `v - v'` gives a mask
       in range that is accepted for `v'` and opens the same response. With the roles exchanged
       this is its inverse, so the accepted masks of any two shifts correspond one to one. -/
theorem box_rejection_exact {n : Nat} (beta top : Int) (v v' : Fin n → Int)
    (hv : ∀ i, -beta ≤ v i ∧ v i ≤ beta) (hv' : ∀ i, -beta ≤ v' i ∧ v' i ≤ beta) :
    (∀ z : Fin n → Int, (∀ i, beta ≤ z i ∧ z i < top - beta) →
      ∃ u : Fin n → Int, (∀ i, 0 ≤ u i ∧ u i < top) ∧
        (∀ i, boxAccepts beta top (v i) (u i)) ∧ (∀ i, u i + v i = z i) ∧
        ∀ u' : Fin n → Int, (∀ i, u' i + v i = z i) → u' = u) ∧
    (∀ u : Fin n → Int, (∀ i, boxAccepts beta top (v i) (u i)) →
      (∀ i, 0 ≤ u i ∧ u i < top) ∧
      (∀ i, 0 ≤ u i + v i - v' i ∧ u i + v i - v' i < top) ∧
      (∀ i, boxAccepts beta top (v' i) (u i + v i - v' i)) ∧
      (∀ i, (u i + v i - v' i) + v' i = u i + v i)) := by
  constructor
  · intro z hz
    refine ⟨fun i => z i - v i, ?_, ?_, ?_, ?_⟩
    · intro i
      have := hz i
      have := hv i
      show 0 ≤ z i - v i ∧ z i - v i < top
      omega
    · intro i
      have := hz i
      show beta ≤ z i - v i + v i ∧ z i - v i + v i < top - beta
      omega
    · intro i
      show z i - v i + v i = z i
      omega
    · intro u' hu'
      funext i
      have := hu' i
      show u' i = z i - v i
      omega
  · intro u hacc
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro i
      have h : beta ≤ u i + v i ∧ u i + v i < top - beta := hacc i
      have := hv i
      omega
    · intro i
      have h : beta ≤ u i + v i ∧ u i + v i < top - beta := hacc i
      have := hv' i
      omega
    · intro i
      have h : beta ≤ u i + v i ∧ u i + v i < top - beta := hacc i
      show beta ≤ u i + v i - v' i + v' i ∧ u i + v i - v' i + v' i < top - beta
      omega
    · intro i
      omega

private theorem range_filter_interval (lo hi : Nat) : ∀ n : Nat,
    ((List.range n).filter fun u : Nat => decide (lo ≤ u ∧ u < hi)).length =
      min hi n - min lo n := by
  intro n
  induction n with
  | zero => simp
  | succ n ih =>
    have hs : (List.filter (fun u : Nat => decide (lo ≤ u ∧ u < hi)) [n]).length =
        if lo ≤ n ∧ n < hi then 1 else 0 := by
      by_cases hc : lo ≤ n ∧ n < hi
      · have e : (if lo ≤ n ∧ n < hi then 1 else 0) = 1 := by simp [hc]
        rw [e, List.filter_cons_of_pos (by simpa using hc)]
        rfl
      · have e : (if lo ≤ n ∧ n < hi then 1 else 0) = 0 := by simp [hc]
        rw [e, List.filter_cons_of_neg (by simpa using hc)]
        rfl
    rw [List.range_succ, List.filter_append, List.length_append, ih, hs]
    simp only [Nat.min_def]
    repeat' split
    all_goals omega

/-- The number of masks `u ∈ [0, top)` that `boxAccepts` admits for the shift `v`. -/
def acceptingMasks (beta top : Nat) (v : Int) : Nat :=
  ((List.range top).filter fun u : Nat => decide (boxAccepts beta top v u)).length

/-- **The acceptance count does not depend on the shift (`acceptingMasks_eq`)**: for `|v| ≤ beta`
    and `2 beta ≤ top` exactly `top - 2 beta` of the `top` masks are accepted, so a coordinate is
    accepted with probability `1 - 2 beta / top` for every witness. The Rust tests check this
    count for all `|v| ≤ 128` at `top = 2^10` and the rate at `top = 2^26`. -/
theorem acceptingMasks_eq (beta top : Nat) (v : Int)
    (hv : -(beta : Int) ≤ v ∧ v ≤ beta) (ht : 2 * beta ≤ top) :
    acceptingMasks beta top v = top - 2 * beta := by
  unfold acceptingMasks
  have hp : ∀ u ∈ List.range top,
      decide (boxAccepts beta top v u) =
        decide (((beta : Int) - v).toNat ≤ u ∧ u < ((top : Int) - beta - v).toNat) := by
    intro u _
    apply decide_eq_decide.mpr
    unfold boxAccepts
    omega
  rw [List.filter_congr hp, range_filter_interval]
  simp only [Nat.min_def]
  repeat' split
  all_goals omega

/-- The byte carry used by `direct.rs::Predicate` is a bit. Rejection means
that all 18 upper bits of the mask equal this carry. In particular the
carry-save column of weight 256 cannot contain two set bits. -/
theorem tag5_byte_predicate (u v : Int) (hu : 0 ≤ u ∧ u < 2^26) (hv : -128 ≤ v ∧ v ≤ 128) :
    let low := u % 256 + v + 128
    let carry := low / 256
    (0 ≤ low ∧ low < 512) ∧ (carry = 0 ∨ carry = 1) ∧
      (boxAccepts 128 (2^26) v u ↔ u / 256 ≠ 262143 * carry) := by
  intro low carry
  unfold boxAccepts
  dsimp [carry, low]
  omega

/-- The equivalent split at bit nine, with the same accepting-mask count. -/
theorem tag5_predicate (u v : Int) (hu : 0 ≤ u ∧ u < 2^26) (hv : -128 ≤ v ∧ v ≤ 128) :
    let low := u % 512 + v + 128
    let high := u / 512
    (boxAccepts 128 (2^26) v u ↔
      ¬ (high = 0 ∧ low < 256) ∧ ¬ (high = 131071 ∧ 512 ≤ low)) ∧
    acceptingMasks 128 (2^26) v = 67108608 := by
  intro low high
  constructor
  · unfold boxAccepts
    dsimp [low, high]
    omega
  · exact acceptingMasks_eq 128 (2^26) v hv (by decide)

/-! ## 4c. Masks, pads and the composed public view -/

/-- Translation of a residue: of one coordinate of the shared data mask by `(c (W - W'))_i`
    modulo `top`, or of one uniform pad by the change of the value it hides modulo `p`. -/
def shiftResidue {M : Int} (hM : 0 < M) (d : Int) (u : Residue M) : Residue M :=
  residue hM (u.val + d)

private theorem shiftResidue_cancel {M : Int} (hM : 0 < M) (d : Int) (u : Residue M) :
    shiftResidue hM (-d) (shiftResidue hM d u) = u := by
  apply Subtype.ext
  show ((u.val + d) % M + -d) % M = u.val
  have h : (u.val + d) % M + -d = (u.val + d) % M - d := by omega
  rw [h, emod_sub_left_emod_eq]
  have h2 : u.val + d - d = u.val := by omega
  rw [h2, Int.emod_eq_of_lt u.property.1 u.property.2]

private theorem shiftResidue_cancel' {M : Int} (hM : 0 < M) (d : Int) (u : Residue M) :
    shiftResidue hM d (shiftResidue hM (-d) u) = u := by
  have h := shiftResidue_cancel hM (-d) u
  rw [Int.neg_neg] at h
  exact h

private theorem shiftResidue_accepts {beta top : Int} (ht : 0 < top) (v v' : Int)
    (hv' : -beta ≤ v' ∧ v' ≤ beta) (u : Residue top) (h : boxAccepts beta top v u.val) :
    (shiftResidue ht (v - v') u).val = u.val + (v - v') ∧
      boxAccepts beta top v' (shiftResidue ht (v - v') u).val := by
  have h' : beta ≤ u.val + v ∧ u.val + v < top - beta := h
  have hval : (shiftResidue ht (v - v') u).val = u.val + (v - v') := by
    show (u.val + (v - v')) % top = u.val + (v - v')
    exact Int.emod_eq_of_lt (by omega) (by omega)
  refine ⟨hval, ?_⟩
  rw [hval]
  show beta ≤ u.val + (v - v') + v' ∧ u.val + (v - v') + v' < top - beta
  omega

/-- `direct.rs::digits`: the four centered radix-`2^15` limbs of a canonical field element
    recombine, with the weights `sumcheck::DIGITS`, to the element minus a public constant, and
    each limb lies in `[-2^14, 2^14)`. A limb group drawn from a uniform element therefore adds
    a uniform element to the tie coefficient or sumcheck value it masks. -/
theorem limbs_recombine (v : Int) (h0 : 0 ≤ v) (h1 : v < 1152921504606846976) :
    (v % 32768 - 16384) + 32768 * (v / 32768 % 32768 - 16384) +
        1073741824 * (v / 32768 / 32768 % 32768 - 16384) +
        35184372088832 * (v / 32768 / 32768 / 32768 % 32768 - 16384) =
      v - 16384 * (1 + 32768 + 1073741824 + 35184372088832) ∧
    (-16384 ≤ v % 32768 - 16384 ∧ v % 32768 - 16384 < 16384) ∧
    (-16384 ≤ v / 32768 / 32768 / 32768 % 32768 - 16384 ∧
      v / 32768 / 32768 / 32768 % 32768 - 16384 < 16384) := by
  omega

/-- **One uniform contribution hides the opened value (`three_party_pad_hides`)**.

    A tie coefficient or sumcheck value is opened as `w + u_0 + u_1 + u_2 (mod p)`, where `w`
    depends on the witness and `u_q` is party `q`'s limb group (`direct.rs::short_contribution`,
    `pad`), exactly uniform by `limbs_recombine`. Fix two of the three contributions, as known to
    an observer. Then the opened value is a bijective function of the third, and translating the
    third by `w - w'` carries the opening for `w` to the opening for `w'`. One party's pad is
    enough against the other two together, hence against one corrupt party. -/
theorem three_party_pad_hides {p : Int} (hp : 0 < p) (w w' : Int) (u0 u2 : Residue p) :
    OnePreimage (fun u1 : Residue p => residue hp (w + u0.val + u1.val + u2.val)) ∧
    OnePreimage (shiftResidue hp (w - w')) ∧
    ∀ u1 : Residue p,
      residue hp (w + u0.val + u1.val + u2.val) =
        residue hp (w' + u0.val + (shiftResidue hp (w - w') u1).val + u2.val) := by
  refine ⟨?_, ?_, ?_⟩
  · have hfn : (fun u1 : Residue p => residue hp (w + u0.val + u1.val + u2.val)) =
        (fun u1 : Residue p => residue hp (u1.val + (w + u0.val + u2.val))) := by
      funext u1
      apply residue_eq_of_mod_eq hp
      congr 1
      omega
    rw [hfn]
    exact residue_shift_onePreimage hp (w + u0.val + u2.val)
  · exact residue_shift_onePreimage hp (w - w')
  · intro u1
    apply residue_eq_of_mod_eq hp
    show (w + u0.val + u1.val + u2.val) % p =
      (w' + u0.val + (u1.val + (w - w')) % p + u2.val) % p
    have h : w' + u0.val + (u1.val + (w - w')) % p + u2.val =
        (w' + u0.val + u2.val) + (u1.val + (w - w')) % p := by omega
    rw [h, Int.add_emod_emod]
    congr 1
    omega

/-! ### One party's rejection test

`direct.rs::accepts` with `direct.rs::exponent`. A party masks its short vector with `y` of
weight `D y` (the discrete Gaussian of width `2^LOG_SIGMA`), forms `z = y + v` for its shift
`v = c s_p`, and opens `z` with probability `min(1, D z / (M D (z - v)))`:
`exponent` is `|z|^2 - |y|^2 = 2 <y, v> + |v|^2` and `LN_M` is `ln M`. -/

/-- The mask behind the response `z` for the shift `v`. -/
def maskOf {k : Nat} (v z : Fin k → Int) : Fin k → Int := fun i => z i - v i

/-- Mass with which the unclamped test opens `z` under the shift `v`: the weight of the mask
    times the acceptance probability. -/
def acceptedMass {R : Type} [Field R] {k : Nat} (D : (Fin k → Int) → R) (M : R)
    (v z : Fin k → Int) : R :=
  D (maskOf v z) * (D z / (M * D (maskOf v z)))

/-- **Rejection identity (`rejection_accepted_mass`)**, over any field: the mass with which the
    unclamped test opens `z` is `D z / M`, for every shift `v` whose mask has nonzero weight.
    The right-hand side does not mention `v`, so the opened response carries nothing about the
    party's short secret. -/
theorem rejection_accepted_mass {R : Type} [Field R] {k : Nat} (D : (Fin k → Int) → R) (M : R)
    (hM : M ≠ 0) (v z : Fin k → Int) (hD : D (maskOf v z) ≠ 0) :
    acceptedMass D M v z = D z / M := by
  unfold acceptedMass
  generalize D (maskOf v z) = a at hD
  generalize D z = b
  grind

/-- The test as run clamps the acceptance probability at one. -/
def clampedAccept {k : Nat} (D : (Fin k → Int) → Rat) (M : Rat) (v z : Fin k → Int) : Rat :=
  if D z ≤ M * D (maskOf v z) then D z / (M * D (maskOf v z)) else 1

/-- Support on which the likelihood ratio does not exceed one. -/
def Unclamped {k : Nat} (D : (Fin k → Int) → Rat) (M : Rat) (v z : Fin k → Int) : Prop :=
  D z ≤ M * D (maskOf v z)

/-- **The clamped test is exact where it does not clamp (`rejection_exact_on_unclamped`)**: for
    a positive weight `D` and `M > 0`, on `Unclamped` the acceptance probability lies in `[0, 1]`
    and the opened mass is `D z / M`, whatever the shift. -/
theorem rejection_exact_on_unclamped {k : Nat} (D : (Fin k → Int) → Rat) (M : Rat) (hM : 0 < M)
    (hD : ∀ y, 0 < D y) (v z : Fin k → Int) (hu : Unclamped D M v z) :
    0 ≤ clampedAccept D M v z ∧ clampedAccept D M v z ≤ 1 ∧
    D (maskOf v z) * clampedAccept D M v z = D z / M := by
  have den : 0 < M * D (maskOf v z) := Rat.mul_pos hM (hD _)
  have inv := Rat.le_of_lt (Rat.inv_pos.mpr den)
  have hu' : D z ≤ M * D (maskOf v z) := hu
  unfold clampedAccept
  rw [ite_eq_left hu']
  refine ⟨?_, ?_, rejection_accepted_mass D M (Rat.ne_of_gt hM) v z (Rat.ne_of_gt (hD _))⟩
  · rw [Rat.div_def]
    exact Rat.mul_nonneg (Rat.le_of_lt (hD z)) inv
  · rw [Rat.div_def]
    have h := Rat.mul_le_mul_of_nonneg_right hu' inv
    rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt den)] at h
    exact h

/-- The uniform coins behind one public transcript that the public does not see: `m` uniform
    pads (one per opened tie coefficient or sumcheck value, from one honest party) and the
    shared uniform mask of the `n` data coordinates as residues modulo `top`. The parties'
    Gaussian masks are not uniform coins; their law enters through `acceptedMass`. -/
abbrev CoSpliffCoins (p top : Int) (m n : Nat) :=
  (Fin m → Residue p) × (Fin n → Residue top)

/-- The coupling of the uniform coins for two witnesses: translate every pad by the change of
    the value it hides, and every data mask coordinate by the change of its shift. -/
def coSpliffCouple {p top : Int} (hp : 0 < p) (ht : 0 < top) {m n : Nat}
    (f f' : Fin m → Int) (v v' : Fin n → Int) (c : CoSpliffCoins p top m n) :
    CoSpliffCoins p top m n :=
  (fun j => shiftResidue hp (f j - f' j) (c.1 j),
   fun i => shiftResidue ht (v i - v' i) (c.2 i))

private theorem coSpliffCouple_onePreimage {p top : Int} (hp : 0 < p) (ht : 0 < top)
    {m n : Nat} (f f' : Fin m → Int) (v v' : Fin n → Int) :
    OnePreimage (coSpliffCouple hp ht f f' v v') := by
  rintro ⟨yp, ym⟩
  have hA : (fun j => shiftResidue hp (f j - f' j) (shiftResidue hp (-(f j - f' j)) (yp j))) = yp :=
    funext fun j => shiftResidue_cancel' hp (f j - f' j) (yp j)
  have hB : (fun i => shiftResidue ht (v i - v' i) (shiftResidue ht (-(v i - v' i)) (ym i))) = ym :=
    funext fun i => shiftResidue_cancel' ht (v i - v' i) (ym i)
  refine ⟨(fun j => shiftResidue hp (-(f j - f' j)) (yp j),
    fun i => shiftResidue ht (-(v i - v' i)) (ym i)), ?_, ?_⟩
  · show ((fun j => shiftResidue hp (f j - f' j) (shiftResidue hp (-(f j - f' j)) (yp j))),
        (fun i => shiftResidue ht (v i - v' i) (shiftResidue ht (-(v i - v' i)) (ym i)))) =
      (yp, ym)
    rw [hA, hB]
  · rintro ⟨zp, zm⟩ hz
    have hz' : ((fun j => shiftResidue hp (f j - f' j) (zp j)),
        (fun i => shiftResidue ht (v i - v' i) (zm i))) = (yp, ym) := hz
    simp only [Prod.mk.injEq] at hz'
    obtain ⟨h1, h2⟩ := hz'
    have ep : zp = fun j => shiftResidue hp (-(f j - f' j)) (yp j) := by
      funext j
      rw [← congrFun h1 j, shiftResidue_cancel]
    have em : zm = fun i => shiftResidue ht (-(v i - v' i)) (ym i) := by
      funext i
      rw [← congrFun h2 i, shiftResidue_cancel]
    rw [ep, em]

/-- **The public co-SPLIFF view has the same law for every witness
    (`cospliff_public_transcript_witness_independent`)**.

    Fix the public challenge. For a witness, `f j` is the witness-dependent value under pad `j`
    (the unmasked tie coefficient or sumcheck value, after the invertible change of variables of
    `sumcheck::basis` on the two pads of a round) and `v i = (c W)_i` is the shift of data
    coordinate `i`, with `|v i| ≤ beta`. `shortShift` gives a party's shift `c s_p` as a function
    of the pads, which are among its short coordinates. The view consists of
    * the opened ties and sumcheck values `f j + pad_j (mod p)`,
    * the data bit of `direct.rs::data_accept`, and when it is 1 the opened data response,
    * each party's accept bit and, when it accepts, its opened short response `z`.

    For any two witnesses `coSpliffCouple` is a bijection of the uniform coins that carries the
    first three of the first witness to those of the second, and for every short response `z`
    the mass with which a party opens `z` is the same before and after the coupling: both are
    `D z / M` (`rejection_accepted_mass`). So every view with all tests accepting has the same
    mass for both witnesses, and the probability that a party rejects is one minus a sum of
    masses that do not depend on the witness.

    Hypotheses: the shift bounds, which hold because the lift has `‖c‖₁ ≤ 128 = beta` and the
    witness is binary; `M ≠ 0`; and nonzero mask weights.

    Modelling assumptions that remain, none of them proved here:
    * work on the common unclamped region (see `Clamp.gaussian_clamp_tail` below);
    * the mask is drawn with weight exactly `D` and `accepts` compares exactly (`direct.rs`
      documents `2^-110` and `2^-92`);
    * the rejection mass is not formed, since the weights have infinite support;
    * the challenge is a label independent of the coins, not a hash of the mask image;
    * the root `T = A x` and the mask image of a rejected attempt are covered separately and
      conditionally by `cospliff_rejected_attempt_and_root_lhl_hiding`; the rounding hints are
      public functions of the root, the challenge and the opened response;
    * rejected attempts as seen by the parties and hash-dependent interactions. -/
theorem cospliff_public_transcript_witness_independent
    {p top beta : Int} (hp : 0 < p) (ht : 0 < top) {m n k : Nat} {R : Type} [Field R]
    (D : (Fin k → Int) → R) (M : R) (hM : M ≠ 0)
    (shortShift : (Fin m → Residue p) → Fin k → Int)
    (f f' : Fin m → Int) (v v' : Fin n → Int)
    (hv : ∀ i, -beta ≤ v i ∧ v i ≤ beta) (hv' : ∀ i, -beta ≤ v' i ∧ v' i ≤ beta) :
    OnePreimage (coSpliffCouple hp ht f f' v v') ∧
    ∀ c : CoSpliffCoins p top m n,
      (∀ j, residue hp (f j + (c.1 j).val) =
        residue hp (f' j + ((coSpliffCouple hp ht f f' v v' c).1 j).val)) ∧
      ((∀ i, boxAccepts beta top (v i) (c.2 i).val) ↔
        (∀ i, boxAccepts beta top (v' i) ((coSpliffCouple hp ht f f' v v' c).2 i).val)) ∧
      ((∀ i, boxAccepts beta top (v i) (c.2 i).val) →
        ∀ i, ((coSpliffCouple hp ht f f' v v' c).2 i).val + v' i = (c.2 i).val + v i) ∧
      (∀ z : Fin k → Int, D (maskOf (shortShift c.1) z) ≠ 0 →
        D (maskOf (shortShift (coSpliffCouple hp ht f f' v v' c).1) z) ≠ 0 →
        acceptedMass D M (shortShift c.1) z =
          acceptedMass D M (shortShift (coSpliffCouple hp ht f f' v v' c).1) z) := by
  refine ⟨coSpliffCouple_onePreimage hp ht f f' v v', ?_⟩
  intro c
  refine ⟨?_, ⟨?_, ?_⟩, ?_, ?_⟩
  · intro j
    apply residue_eq_of_mod_eq hp
    show (f j + (c.1 j).val) % p = (f' j + ((c.1 j).val + (f j - f' j)) % p) % p
    rw [Int.add_emod_emod]
    congr 1
    omega
  · intro h i
    exact (shiftResidue_accepts ht (v i) (v' i) (hv' i) (c.2 i) (h i)).2
  · intro h i
    have back := (shiftResidue_accepts ht (v' i) (v i) (hv i)
      (shiftResidue ht (v i - v' i) (c.2 i)) (h i)).2
    have e : v' i - v i = -(v i - v' i) := by omega
    rw [e, shiftResidue_cancel] at back
    exact back
  · intro h i
    have hval := (shiftResidue_accepts ht (v i) (v' i) (hv' i) (c.2 i) (h i)).1
    show (shiftResidue ht (v i - v' i) (c.2 i)).val + v' i = (c.2 i).val + v i
    omega
  · intro z h1 h2
    rw [rejection_accepted_mass D M hM _ z h1, rejection_accepted_mass D M hM _ z h2]

/-! ### Clamp probability at the deployed width

Work with finite partial masses, so the result applies to every finite
subset of an unbounded lattice. The only distributional inputs are
normalization and the radial likelihood ratio. A drop of n units of
2σ² increases Gaussian weight by at least (27/10)^n. This is weaker
than the ideal exp(n) ratio and does not specify the sampler. -/
namespace Clamp

abbrev Point (k : Nat) := Fin k → Int

def energy {k : Nat} (y : Point k) := finSum fun i => y i * y i

def inner {k : Nat} (y v : Point k) := finSum fun i => y i * v i

def shift {k : Nat} (v y : Point k) : Point k := fun i => y i + 432 * v i

/-- Negative log threshold before comparison with the random coin.
The Q100 constant is rounded down exactly as in the integer test. -/
def clamps {k : Nat} (v y : Point k) : Prop :=
  (2 * inner y v + energy v) * 2^41 + (865 * 2^100 : Int) / 2592 < 0

theorem energy_drop {k : Nat} {v y : Point k} (cap : 36^2 * energy v ≤ 2^58)
    (bad : clamps v y) : energy (shift v y) + 72 * 2^59 ≤ energy y := by
  have eq : energy (shift v y) = energy y + 864 * inner y v + 186624 * energy v := by
    unfold energy shift inner
    rw [← finSum_mul_left, ← finSum_mul_left, ← finSum_add, ← finSum_add]
    apply finSum_congr
    intro i
    grind only
  unfold clamps at bad
  omega

structure GaussianLaw {k : Nat} (D : Point k → Rat) : Prop where
  nonneg : ∀ x, 0 ≤ D x
  normalized : ∀ xs : List (Point k), xs.Nodup → (xs.map D).sum ≤ 1
  radial : ∀ x y (n : Nat), energy x + n * 2^59 ≤ energy y →
    (27 / 10 : Rat)^n * D y ≤ D x

/-- Translation by 432 v is injective. We charge each heavy-tail mask to
a distinct point of lower energy, without a dimension-dependent factor. -/
theorem gaussian_clamp_tail {k : Nat} {D : Point k → Rat} (law : GaussianLaw D)
    {v : Point k} (cap : 36^2 * energy v ≤ 2^58)
    (xs : List (Point k)) (nd : xs.Nodup) (bad : ∀ y ∈ xs, clamps v y) :
    (xs.map D).sum ≤ 1 / 2^102 := by
  have inj : ∀ x y, shift v x = shift v y → x = y := by
    intro x y h
    funext i
    have e := congrFun h i
    unfold shift at e
    omega
  have nodup : (xs.map (shift v)).Nodup := by
    rw [List.Nodup, List.pairwise_map]
    exact List.Pairwise.imp (fun {a b} ne e => ne (inj a b e)) nd
  have bound : (2^102 : Rat) * (xs.map D).sum ≤ ((xs.map (shift v)).map D).sum := by
    clear nd nodup
    induction xs with
    | nil => simp
    | cons y ys ih =>
      have h := law.radial _ _ 72 (energy_drop cap (bad y (.head _)))
      have hs := Rat.le_trans (Rat.mul_le_mul_of_nonneg_right
        (by decide +kernel : (2^102 : Rat) ≤ (27/10)^72) (law.nonneg y)) h
      simp only [List.map_cons,List.sum_cons,Rat.mul_add]
      have tail := ih (fun z hz => bad z (.tail _ hz))
      grind only
  have h := Rat.le_trans bound (law.normalized _ nodup)
  apply Rat.le_of_mul_le_mul_left _ (by decide : (0:Rat) < 2^102)
  exact Rat.le_trans h (by decide +kernel)

/-- Union over the three local tests, with no independence assumption. -/
theorem attempt_tail {a b c : Rat} (ha : a ≤ 1 / 2^102)
    (hb : b ≤ 1 / 2^102) (hc : c ≤ 1 / 2^102) : a + b + c < 1 / 2^100 := by
  have h : (1 / 2^102 + 1 / 2^102 + 1 / 2^102 : Rat) < 1 / 2^100 := by decide +kernel
  grind only

open Classical in
noncomputable def tailMass {k : Nat} (D : Point k → Rat) (v : Point k)
    (xs : List (Point k)) := ((xs.filter fun y => decide (clamps v y)).map D).sum

/-- All three shift vectors may differ. The finite sets need not be
chosen independently, and may exhaust the lattice in any order. -/
theorem three_party_attempt {k : Nat} {D : Point k → Rat} (law : GaussianLaw D)
    (v : Fin 3 → Point k) (cap : ∀ i, 36^2 * energy (v i) ≤ 2^58)
    (xs : Fin 3 → List (Point k)) (nd : ∀ i, (xs i).Nodup) :
    tailMass D (v 0) (xs 0) + tailMass D (v 1) (xs 1) + tailMass D (v 2) (xs 2) <
      1 / 2^100 := by
  classical
  have bound (i) : tailMass D (v i) (xs i) ≤ 1 / 2^102 := by
    unfold tailMass
    apply gaussian_clamp_tail law (cap i) _ ((nd i).filter _)
    exact fun _ h => of_decide_eq_true (List.mem_filter.mp h).2
  exact attempt_tail (bound 0) (bound 1) (bound 2)

end Clamp

/-- One passive party, numbered zero by cyclic rotation. Its two tapes,
local shares and local randomness are fixed. Each packet uses a fresh
coordinate of the missing edge tape. The simulator needs only the packet
totals and this local state. It samples the honest short responses with
product mass D(z₁)D(z₂)/M² on the common unclamped acceptance set. -/
theorem passive_joint_view {p : Int} (hp : 0 < p) {n k : Nat}
    (localShare x₁ x₂ left right totals : Fin n → Residue p)
    (sums : ∀ i, residue hp ((localShare i).val + (x₁ i).val + (x₂ i).val) = totals i)
    (D : (Fin k → Int) → Rat) (positive : ∀ x, 0 < D x) (M : Rat) (hm : 0 < M)
    (v₁ v₂ z₁ z₂ : Fin k → Int)
    (h₁ : Unclamped D M v₁ z₁) (h₂ : Unclamped D M v₂ z₂) :
    ∃ φ : (Fin n → Residue p) → Fin n → Residue p, OnePreimage φ ∧
      ∀ tape,
        (fun i => rep3BroadcastMod hp (localShare i) (x₁ i) (x₂ i)
          (left i) (tape i) (right i)) =
        (fun i => rep3SimBroadcastMod hp (totals i) (localShare i)
          (left i) (right i) (φ tape i)) ∧
        (D (maskOf v₁ z₁) * clampedAccept D M v₁ z₁) *
        (D (maskOf v₂ z₂) * clampedAccept D M v₂ z₂) = (D z₁ / M) * (D z₂ / M) := by
  let f := fun i (x : Residue p) => residue hp (x.val + (x₁ i).val)
  have sim i := (rep3_zero_sum_mask_perfect_privacy.2.2 hp
    (localShare i) (x₁ i) (x₂ i) (left i) (right i)).2.2
  refine ⟨fun t i => f i (t i), ?_, fun t => ⟨?_, ?_⟩⟩
  · intro y
    have ex (i) : ∃ x, f i x = y i ∧ ∀ z, f i z = y i → z = x := (sim i).1 (y i)
    exact ⟨fun i => Classical.choose (ex i), funext fun i => (Classical.choose_spec (ex i)).1,
      fun z hz => funext fun i => (Classical.choose_spec (ex i)).2 (z i) (congrFun hz i)⟩
  · funext i
    rw [← sums i]
    exact (sim i).2 (t i)
  · rw [(rejection_exact_on_unclamped D M hm positive v₁ z₁ h₁).2.2,
        (rejection_exact_on_unclamped D M hm positive v₂ z₂ h₂).2.2]

/-- Compose the public coupling with the missing-edge bijection. The
simulator uses zero tie and data shifts. Packet totals can depend on every
public opening. The passive party's own state and coins are held fixed.
The two honest parties use independent ideal short masks. -/
theorem accepted_passive_view {p : Int} (hp : 0 < p) {m n k b : Nat}
    (f : Fin m → Int) (v : Fin n → Int) (hv : ∀ i, -128 ≤ v i ∧ v i ≤ 128)
    (D : (Fin k → Int) → Rat) (positive : ∀ x, 0 < D x) (M : Rat) (hm : 0 < M)
    (v₁ v₂ : CoSpliffCoins p (2^26) m n → Fin k → Int)
    (localShare left right : Fin b → Residue p)
    (totals : (Fin m → Residue p) → (Fin n → Int) → (Fin k → Int) → (Fin k → Int) →
      Fin b → Residue p) :
    ∃ ψ : CoSpliffCoins p (2^26) m n → CoSpliffCoins p (2^26) m n, OnePreimage ψ ∧
      ∀ c, let pads := fun j => residue hp (f j + (c.1 j).val)
           let data := fun i => (c.2 i).val + v i
           let simData := fun i => ((ψ c).2 i).val
           pads = (ψ c).1 ∧
           ((∀ i, boxAccepts 128 (2^26) (v i) (c.2 i).val) ↔
             (∀ i, boxAccepts 128 (2^26) 0 (simData i))) ∧
           ((∀ i, boxAccepts 128 (2^26) (v i) (c.2 i).val) →
           ∀ z₁ z₂, Unclamped D M (v₁ c) z₁ → Unclamped D M (v₂ c) z₂ →
           ∀ x₁ x₂ : Fin b → Residue p,
           (∀ i, residue hp ((localShare i).val + (x₁ i).val + (x₂ i).val) =
             totals pads data z₁ z₂ i) →
           ∃ φ : (Fin b → Residue p) → Fin b → Residue p, OnePreimage φ ∧
             ∀ tape, data = simData ∧
               (fun i => rep3BroadcastMod hp (localShare i) (x₁ i) (x₂ i)
                 (left i) (tape i) (right i)) =
               (fun i => rep3SimBroadcastMod hp (totals (ψ c).1 simData z₁ z₂ i)
                 (localShare i) (left i) (right i) (φ tape i)) ∧
               (D (maskOf (v₁ c) z₁) * clampedAccept D M (v₁ c) z₁) *
               (D (maskOf (v₂ c) z₂) * clampedAccept D M (v₂ c) z₂) =
                 (D z₁ / M) * (D z₂ / M)) := by
  let ψ := coSpliffCouple hp (by decide : (0:Int) < 2^26) f (fun _ => 0) v (fun _ => 0)
  obtain ⟨bij,visible⟩ := cospliff_public_transcript_witness_independent hp
    (by decide : (0:Int) < 2^26) D M (Rat.ne_of_gt hm) (fun _ => fun _ => 0)
    f (fun _ => 0) v (fun _ => 0) hv (fun _ => by decide)
  refine ⟨ψ,bij,?_⟩
  intro c pads data simData
  obtain ⟨tie,box,opened,_⟩ := visible c
  have tp : pads = (ψ c).1 := by
    funext j
    have h := tie j
    rw [Int.zero_add] at h
    exact h.trans (Subtype.ext (Int.emod_eq_of_lt ((ψ c).1 j).property.1 ((ψ c).1 j).property.2))
  refine ⟨tp,box,?_⟩
  intro accepted z₁ z₂ h₁ h₂ x₁ x₂ sums
  have dt : data = simData := by
    funext i
    exact (opened accepted i).symm.trans (Int.add_zero _)
  rw [tp,dt] at sums
  obtain ⟨φ,perm,sim⟩ := passive_joint_view hp localShare x₁ x₂ left right _ sums
    D positive M hm _ _ z₁ z₂ h₁ h₂
  exact ⟨φ,perm,fun tape => ⟨dt,sim tape⟩⟩

/-- **Tag-5 parameters as run (`cospliff_tag5_parameters`)**, mirroring the constants of
    `co_spliff/direct.rs` and its tests: on every nonempty set of CRT slots one party's 13-bit
    salt on the 109 free rings and just 14 of the 26 error rings covers the 26-ring root image with
    `256 + 8` bits to spare; the short-norm cap `⌊2^58 / (36 · 24)^2⌋` gives
    `sigma ≥ ALPHA · OPERATOR · ‖s_p‖`; three Gaussians of width `2^29` have variance below
    `2^60`; and the verifier's bound `12 · 2^30` does not wrap modulo `P60`. -/
theorem cospliff_tag5_parameters (S : V4.Support) (nonempty : ∃ j, S j) :
    V4.slots S * 8 * 60 * 26 + (256 + 8) ≤ V4.slots S * 8 * (109 + 14) * 13 ∧
    (2 ^ 58 / (36 * 24 * (36 * 24)) = 386111079164 ∧
      386111079164 * (36 * 24 * (36 * 24)) ≤ 2 ^ 58) ∧
    3 * 2 ^ 58 < 2 ^ 60 ∧ 12 * 2 ^ 30 < P60 / 2 := by
  have hs := stat_lhl_v4_all_255_slot_characters_bound S nonempty
  dsimp only at hs
  obtain ⟨_, _, h1, _, _⟩ := hs
  refine ⟨?_, by decide, by decide, by decide⟩
  simp only [V4.slots]
  omega

/-! ## 5. Tag 5, one opening

The raw source below consists solely of one honest party's 109 free rings
and 26 errors. Fix the other two contributions, data, and pads inside the
image maps. The three ties are side information. Charging their full width
avoids treating deterministic ties as independent random-key hash rows. -/
namespace Tag5
open V4
noncomputable section
open Classical

abbrev Block := Fin (109 + 26) → Fin 64 → F
abbrev Image := Fin 26 → Fin 64 → F

def project (x : Block) (j : Fin 8) (r : Fin (109 + 26)) :=
  rqToSlots P60 8 ZETA16 (x r) j

def mass (s : Sample Block) (p : Block → Prop) : Rat :=
  s.E fun x => if p x then 1 else 0

private theorem mass_mono (s : Sample Block) {p q : Block → Prop} (h : ∀ x, p x → q x) :
    mass s p ≤ mass s q := by
  apply Sample.mono
  intro x
  split <;> split <;> grind only

/-- Coefficients are numbered across the 135 rings before advancing to
the next degree. Dropping the first 8s degrees leaves precisely the high
coefficients used in the slot interpolation lemma. -/
def index (r : Fin (109 + 26)) (i : Fin 64) := i.val * (109 + 26) + r.val

def sameExcept (k : Nat) (a b : Block) : Prop :=
  ∀ r i, index r i ≠ k → a r i = b r i

/-- Conditional point-mass bound for one coefficient, even after revealing
the other coordinates. In each fibre of the other coordinates the event
`p` guesses at most one value. An independent source with maximum atom
2^(-bits) has this property. Marginal entropy alone would not suffice. -/
def CoordinateEntropy (s : Sample Block) (bits : Nat) : Prop :=
  ∀ k, k < 64 * (109 + 26) → ∀ p : Block → Prop,
    (∀ a b, p a → p b → sameExcept k a b → a = b) →
    size bits * mass s p ≤ mass s (fun b => ∃ a, p a ∧ sameExcept k a b)

private def possible (x : Block) (S : Support) (k : Nat) (a : Block) : Prop :=
  ∃ b : Block, (∀ j, S j → project x j = project b j) ∧
    ∀ r i, k ≤ index r i → a r i = b r i

private theorem raw_entropy (s : Sample Block) {bits : Nat} (fresh : CoordinateEntropy s bits)
    (x : Block) (S : Support) (hn : ∃ j, S j) (k : Nat) (hk : k ≤ 8 * slots S * (109+26)) :
    size (k * bits) * s.E (fibre project x S) ≤ mass s (possible x S k) := by
  induction k with
  | zero =>
    rw [Nat.zero_mul, show size 0 = 1 by decide, Rat.one_mul]
    apply Sample.mono
    intro z
    unfold fibre
    split
    · rename_i eq
      rw [ite_eq_left (show possible x S 0 z from ⟨z, eq, fun _ _ _ => rfl⟩)]
      exact Rat.le_refl
    · split <;> grind only
  | succ k ih =>
    have slots_le : slots S ≤ 8 := by
      simpa [slots] using List.length_filter_le S (List.finRange 8)
    have unique : ∀ a b, possible x S k a → possible x S k b → sameExcept k a b → a = b := by
      rintro a b ⟨u, hu, au⟩ ⟨v, hv, bv⟩ eq
      have uv : u = v := by
        funext r
        apply projection_injective S hn
        · intro i hi
          have lt : k < index r i := by unfold index; omega
          exact (au r i (by omega)).symm.trans
            ((eq r i (by omega)).trans (bv r i (by omega)))
        · intro j hj
          exact congrFun ((hu j hj).symm.trans (hv j hj)) r
      subst v
      funext r i
      by_cases h : index r i = k
      · exact (au r i (by omega)).trans (bv r i (by omega)).symm
      · exact eq r i h
    have step := fresh k (by omega) _ unique
    rw [Nat.succ_mul, Nat.add_comm, show size (bits + k*bits) = size bits * size (k*bits) by
      unfold size; rw [Nat.pow_add, Rat.natCast_mul], Rat.mul_assoc]
    apply Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (ih (by omega)) Rat.natCast_nonneg)
    apply Rat.le_trans step
    apply mass_mono
    rintro b ⟨a, ⟨u, hu, au⟩, eq⟩
    exact ⟨u, hu, fun r i hi => (eq r i (by omega)).symm.trans (au r i (by omega))⟩

/-- The 255 supports all have the same worst case at one slot.
Even charging 192 mask-tie coefficients, four outcome bits and 128 bits for conditioning leaves
at least 1024 spare bits above the statistical budget. -/
theorem budgets (S : Support) (hn : ∃ j, S j) :
    let n := 8 * slots S * (109 + 26)
    let cost := slots S * 8 * 60 * 26 + 256 + 8
    cost + 1024 ≤ n * 13 ∧
    cost + 1024 + (3 * 64 * 60 + 4 + 128) ≤ n * 30 ∧
    entropy .threeTies S ≤ n * 13 ∧
    entropy .threeTies S + (3 * 64 * 60 + 4 + 128) ≤ n * 30 := by
  have pos : 0 < slots S := (stat_lhl_v4_all_255_slot_characters_bound S hn).2.2.1
  simp only [entropy, Profile.rings, Profile.ties]
  omega

private theorem projection_entropy_of_leakage (raw seen : Sample Block) {bits loss : Nat}
    (fresh : CoordinateEntropy raw bits) (w : Rat)
    (leak : ∀ p, w * mass seen p ≤ size loss * mass raw p)
    (x : Block) (S : Support) (hn : ∃ j, S j)
    (room : entropy .threeTies S + loss ≤ 8 * slots S * (109+26) * bits) :
    size (entropy .threeTies S) * (w * seen.E (fibre project x S)) ≤ 1 := by
  let p := fun z => ∀ j, S j → project x j = project z j
  have nn : 0 ≤ mass raw p := by
    rw [← raw.const 0]
    apply Sample.mono
    intro z
    split <;> grind only
  have bound := raw_entropy raw fresh x S hn _ (Nat.le_refl _)
  have eq (s : Sample Block) : s.E (fibre project x S) = mass s p := by
    unfold mass
    apply congrArg s.E
    funext z
    unfold fibre p
    split <;> rfl
  rw [eq seen]
  rw [eq raw] at bound
  have pos : 0 ≤ size (entropy .threeTies S) := Rat.natCast_nonneg
  apply Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (leak p) pos)
  rw [← Rat.mul_assoc, show size (entropy .threeTies S) * size loss =
    size (entropy .threeTies S + loss) by unfold size; rw [Nat.pow_add, Rat.natCast_mul]]
  apply Rat.le_trans (Rat.mul_le_mul_of_nonneg_right
    (Rat.natCast_le_natCast.mpr (Nat.pow_le_pow_right (n := 2) (by decide) room)) nn)
  apply Rat.le_trans bound
  rw [← raw.const 1]
  apply Sample.mono
  intro z
  split <;> grind only

/-- Three complete tie rings and four bits of outcome information.
For early exits a bit pattern can encode the stopping stage. -/
abbrev Disclosure := (Fin 3 → Fin 64 → F) × (Fin 4 → Bool)

def labels : Rat := ((P60 ^ (3*64) * 2^4 : Nat) : Rat)

theorem labels_le : labels ≤ size (3*64*60 + 4) := by
  unfold labels size
  apply Rat.natCast_le_natCast.mpr
  decide +kernel

private theorem size_add (a b : Nat) : size (a+b) = size a * size b := by
  unfold size
  rw [Nat.pow_add, Rat.natCast_mul]

/-- A finite distribution of the public disclosure and one party's
remaining masks. The density w is relative to the uniform alphabet,
so observing d has probability w(d)/labels. Zero-probability values
are permitted. The subdistribution on rejection is part of the original
experiment before filtering. Only the total rejection probability needs
a lower bound, regardless of how rare individual disclosures are. -/
structure Rejection (raw : Sample Block) where
  alphabet : Sample Disclosure
  uniform : ∀ d, labels * alphabet.E (hit d) = 1
  w : Disclosure → Rat
  nonneg : ∀ d, 0 ≤ w d
  normalized : alphabet.E w = 1
  given : Disclosure → Sample Block
  probability : Rat
  frequent : 1 ≤ size 128 * probability
  sub : ∀ p, probability * alphabet.E (fun d => w d * mass (given d) p) ≤ mass raw p

private theorem mass_nonneg (s : Sample Block) (p : Block → Prop) : 0 ≤ mass s p := by
  rw [← s.const 0]
  apply Sample.mono
  intro x
  split <;> grind only

/-- Bound the unnormalized mass of a single disclosure. In particular,
no conditional entropy bound on an individual reject bit is assumed. -/
private theorem Rejection.point {raw : Sample Block} (r : Rejection raw)
    (d : Disclosure) (p : Block → Prop) :
    r.w d * mass (r.given d) p ≤ size (3*64*60 + 4 + 128) * mass raw p := by
  let f := fun e => r.w e * mass (r.given e) p
  have nn (e) : 0 ≤ f e := Rat.mul_nonneg (r.nonneg e) (mass_nonneg _ _)
  have part : r.alphabet.E (fun e => f d * hit d e) ≤ r.alphabet.E f := by
    apply Sample.mono
    intro e
    unfold hit
    split
    · rename_i eq; rw [eq, Rat.mul_one]; exact Rat.le_refl
    · rw [Rat.mul_zero]; exact nn _
  rw [Sample.mul] at part
  have total : 0 ≤ r.alphabet.E f := by
    rw [← r.alphabet.const 0]
    exact r.alphabet.mono nn
  have count : 0 ≤ labels := Rat.natCast_nonneg
  have loss : 0 ≤ size 128 := Rat.natCast_nonneg
  calc
    f d = labels * (f d * r.alphabet.E (hit d)) := by
      rw [← Rat.mul_assoc, Rat.mul_comm labels, Rat.mul_assoc, r.uniform, Rat.mul_one]
    _ ≤ size (3*64*60 + 4) * r.alphabet.E f :=
      Rat.le_trans (Rat.mul_le_mul_of_nonneg_left part count)
        (Rat.mul_le_mul_of_nonneg_right labels_le total)
    _ ≤ size (3*64*60 + 4) * (size 128 * mass raw p) := by
      apply Rat.mul_le_mul_of_nonneg_left _ (show 0 ≤ size _ from Rat.natCast_nonneg)
      have h := Rat.mul_le_mul_of_nonneg_right r.frequent total
      rw [Rat.one_mul, Rat.mul_assoc] at h
      exact Rat.le_trans h (Rat.mul_le_mul_of_nonneg_left (r.sub p) loss)
    _ = _ := by rw [← Rat.mul_assoc, ← size_add]

/-- The collision hypothesis is for the 26 keyed image rows only. -/
def SlotCollision {K : Type} (keys : Sample K) (m : Rat) (image : K → Block → Image) : Prop :=
  ∀ x z, m * keys.E (fun k => hit (image k x) (image k z)) ≤
    size (capacity .threeTies (agree project x z))

/-- Restrict the terminal matrix to the free columns of one honest
party. The final 26 rings form the identity block in `Matrix::map`. -/
def honestImage {K : Type} (A : K → Fin 26 → Fin 109 → R60)
    (k : K) (x : Block) : Image :=
  fun r i => dotR60 (A k r) (fun c => x ⟨c.val, by omega⟩) i +
    x ⟨109 + r.val, by omega⟩ i

/-- Add both other parties' images and the fixed data and pad contribution. -/
def aggregate {K : Type} (image : K → Block → Image) (offset : K → Image)
    (k : K) (x : Block) : Image :=
  fun r i => image k x r i + offset k r i

theorem SlotCollision.aggregate {K : Type} {keys : Sample K} {m : Rat}
    {image : K → Block → Image} (law : SlotCollision keys m image) (offset : K → Image) :
    SlotCollision keys m (Tag5.aggregate image offset) := by
  intro x z
  have eq (k : K) :
      Tag5.aggregate image offset k x = Tag5.aggregate image offset k z ↔ image k x = image k z := by
    constructor
    · intro h
      funext r i
      have hi : image k x r i + offset k r i = image k z r i + offset k r i :=
        congrFun (congrFun h r) i
      grind only
    · intro h
      unfold Tag5.aggregate
      rw [h]
  simpa only [hit, eq] using law x z

/-- TV from replacing the image by an independent uniform image while
retaining the disclosure, averaged over the public key and disclosure. -/
def rejectedDistance {K : Type} {raw : Sample Block} (r : Rejection raw)
    (keys : Sample K) (ys : Sample Image) (m : Rat) (mask : Disclosure → K → Block → Image) :=
  r.alphabet.E fun d => r.w d * distance keys ys (r.given d) m (mask d)

end
end Tag5

open Tag5 V4 in
/-- Tag-5 root and rejected mask images. Fix both other parties' contributions
inside the image maps. The rejected experiment is independent of the public
image key, and may correlate the source arbitrarily with all three mask ties
and the accept bits. We charge their entire alphabet plus 128 bits for
conditioning on rejection. The simulator retains the disclosure.
The coordinate laws and slot collision bounds are assumptions. This does
not prove smoothing of the ties, the sampler implementation, or independence
from a challenge derived by hashing the image. -/
theorem cospliff_rejected_attempt_and_root_lhl_hiding {K : Type}
    (keys : Sample K) (ys : Sample Image) (m : Rat)
    (uniform : ∀ y, m * ys.E (hit y) = 1)
    (salt masks : Sample Block) (rejected : Rejection masks)
    (A : K → Fin 26 → Fin 109 → R60)
    (fixedRoot : K → Image) (fixedMask : Disclosure → K → Image)
    (saltBits : CoordinateEntropy salt 13) (maskBits : CoordinateEntropy masks 30)
    (law : SlotCollision keys m (honestImage A)) :
    let root := aggregate (honestImage A) fixedRoot
    let mask := fun d => aggregate (honestImage A) (fixedMask d)
    distance keys ys salt m root < 1 / size 128 ∧
    rejectedDistance rejected keys ys m mask < 1 / size 128 := by
  intro root mask
  constructor
  · apply statistical_hiding .threeTies keys ys salt m root project uniform _ (law.aggregate fixedRoot)
    intro x S hn
    have small := projection_entropy_of_leakage salt salt saltBits 1 (loss := 0)
      (fun p => by rw [show size 0 = 1 by decide]; exact Rat.le_refl)
      x S hn (budgets S hn).2.2.1
    rwa [Rat.one_mul] at small
  · have joint := rejected.alphabet.mono fun d =>
      weighted_hiding_of_budget (rejected.w d) (rejected.nonneg d)
        (capacity .threeTies) (entropy .threeTies) (by decide) (budget .threeTies)
        keys ys (rejected.given d) m (mask d) project uniform
        (fun x S hn => projection_entropy_of_leakage masks (rejected.given d) maskBits
          (rejected.w d) (rejected.point d) x S hn (budgets S hn).2.2.2) (law.aggregate (fixedMask d))
    rw [Sample.mul, Sample.add, Sample.const, rejected.normalized] at joint
    have pos : 0 < size 128 := Rat.natCast_pos.mpr (Nat.pow_pos (by decide))
    apply Rat.lt_of_mul_lt_mul_right _ (Rat.le_of_lt pos)
    rw [Rat.div_mul_cancel (Rat.ne_of_gt pos)]
    unfold rejectedDistance
    grind only

/-! ## 6. Historical two-column entropy calculation

The retired `columns = 2` hop is not a v0.3.0 wire mode. All results
below refer to the earlier single-prover design only. -/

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
    18-bit constant-term mask digits (`24` for `2 × 12` original mask digits, or `36`
    conservatively covering all `9` diagonal + cross ties × `4` limbs). -/
def twoColEntropy (fixedDigits : Nat) (S : V4.Support) : Nat :=
  twoColRawEntropy S - fixedDigits * 18

set_option exponentiation.threshold 512 in
/-- **Historical two-column Statistical-LHL 255-Subset Entropy Bound
    (`stat_lhl_two_col_92_all_255_subsets_bound`)**:
    In 2-column `hop`, `2 × 24` root rings + `3` diagonal tie rings + `6` cross-tie rings
    `= 57` released rings (`57 * 8 * s' * 60 = 27360 * s'` capacity bits on any nonempty CRT
    slot subset `S` of size `1 ≤ s' ≤ 8`).
    With `92` base secret rings + `14` pad/tie mask rings `= 106` uniform 18-bit rings per
    column (`2 × 106 = 212` rings total across the 2 columns), proves for EVERY nonempty CRT
    slot subset `S` (`1 ≤ s' ≤ 8`, all `2^8 - 1 = 255` supports):
    - `rawEntropy(s') - capacity(s') = 3168 * s' ≥ 256 + 8`;
    - `entropy24(s') - capacity(s') ≥ 256 + 8` (deducting all `24` original constant-term mask digits;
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
  exact V4.statistical_hiding_of_budget twoColCapacity (twoColEntropy 36) (by decide)
    (fun S hn => (stat_lhl_two_col_92_all_255_subsets_bound S hn).2.2.2.2.2.2.2.2.2.2.2.2.2)
    keys ys salts m hash projectTwoColSalt uniform minEntropy collision

end TwoColLhl

end Spliff.CoSpliff
