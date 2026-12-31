import Spliff.UnifiedProtocol
import Spliff.DesignLaws
import Spliff.Recursion.Circuit

/-!
# `Spliff.Recursion`: integer facts behind the in-circuit verifier of `recursion.rs`

The circuit in `crates/spliff-apps/src/recursion.rs` and `recursion/lattice.rs` verifies a
single-table, one-column SPLF60 receipt with bit wires, weighted rows and product links.
Sections 2 to 8 study the integer gadgets with the Rust parameters (`P60 = 2^60 - 399`, row `l1` bound `2^42`, coins of magnitude `127`, at most `1024`
columns, carry radix `2^23`, digit width `20`). Sections 9 and 10 study abstract folds.
Section 11 models the public split verifier with abstract hash and proof checks.

1. Sums and bit words: `bitsVal`, `signedVal`, `FitsSigned`, `fitsSigned_iff_signed_bits`.
2. `folded_row_nowrap`, `recursion_stage_row_nowrap`: a linear row on folded wires that
   vanishes modulo `P60` vanishes over the integers (`SparseRow::folded_headroom_ok`,
   `Graph::stage`). `folded_wire_bound`, `folded_row_of_column_rows`.
3. `residue_sound_complete`: `Kernel::residue` turns a congruence modulo `P60` into one exact
   integer identity with a signed quotient, and the quotient width the Rust allocates
   suffices. `small_zero_sound_complete` is the same for `Kernel::small_zero`.
4. `zero_radix23_sound_complete`: `Kernel::zero` splits an exact integer identity into rows
   in radix `2^23` with signed carries; the rows are equivalent to the identity and the carry
   widths the Rust allocates suffice (`radix23_chain_sound`, `radix23_chain_complete`).
5. `lattice_digit_matrix_check`, `lattice_slot_product_check`: the `matrix-dot`,
   `matrix-wrap` and `matrix-image` rows of `lattice` are equivalent to the product equation
   modulo `P60` at one output position of one slot (`digit20_spec`).
6. `squareForm_value`, `wireLinkProduct_exact`, `wireLink_square_single_sound_complete`,
   `wireLink_square_two_limb_unsigned_sound_complete`,
   `wireLink_square_two_limb_signed_sound_complete`, `wireLink_square_i32_sound_complete`,
   `norm_range_check`, `norm_chain_sound_complete`: the squares (including zero-AND
   `WireLink::Product` limb squaring), range rows and running sum of `norm`.
7. `dot60_sound`, `karatsuba3_20_mul_sound_complete`,
   `dot60_wireLink_karatsuba_sound_complete`, `dot60_wireLink_schoolbook_sound_complete`,
   `mul60_limbs_sound_complete`, `dot60_bit_rows`, `dot60_carry_iff`: the six asymmetric links and radix-23 rows
   determine the quotient and canonical remainder. The CRT, Karatsuba and
   schoolbook decompositions are separate arithmetic checks.
8. `ntt16_slot8_mul_sound`: the 16-point product of `Kernel::spectrum` and
   `Kernel::interpolate` equals the product in `F_P60[X]/(X^8 - zeta)`.
9. The norm-reset fold. `norm_reset_honest_fold_invariant`: an honest prover keeps a short
   accumulator witness. `reset_targets_unmix_given_digit_openings`,
   `fold_targets_unmix_given_ring_openings`: two forks unmix the targets when the openings
   are given. `norm_reset_decider_accepts_every_target`: a verifier that checks only the two
   target equations and a final decider does not learn that absorbed claims had short
   openings. No verifier in the reference implementation checks the fold.
10. `tree_conditional_extraction`, `chain_conditional_extraction`: induction given a local
    extraction step. The theorems
    `treeBudget_union_bound` and `chainBudget_union_bound` bound accepting extraction
    failures given unconditional bounds for the individual nodes of a finite run.
    `tree_level_linear_loss` charges extraction and completeness jointly by level.
    `chain_completeness_linear_loss` propagates honest bounded openings to the tip.
11. `Split.verify_iff_opened`, `Split.linear_loss`: the two checks per extension compose
    along the actual public history with one failure charge per pair of proofs.

12. `direct_recursion_circuit_implies_child_acceptance` connects a decoded stage
    assignment and its byte encoding to the unlinked single-table verifier.

The stage semantics use the verifier's BLAKE3 functions and an expanded matrix supplied
by the key. The digest stage uses the emitted sparse rows directly. Other stages are
specified at their arithmetic boundaries. Lowering, extraction from an outer folded
proof, and the separate E4 link prefix are outside the byte-refinement theorem.
-/

namespace Spliff.Recursion

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open Spliff.PaperProofs
open Spliff.SingleRingZeroBridge
open Spliff.UnifiedProtocol

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

/-! ## 1. Integer sums and bit words

Every circuit wire is a bit. `unsigned(e, v, a)` and `signed(e, v, a)` in
`crates/spliff-apps/src/recursion.rs` append the terms of an unsigned and of a
two's complement word to a linear form: `bitsVal` and `signedVal` are their values. -/

/-- Exact finite `Nat` sum over `Fin n`. -/
def finSumNat : {n : Nat} → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => finSumNat (fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩

private theorem finSum_add_rec {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, finSum, finSum,
      ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    omega

private theorem finSum_sub_rec {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, finSum, finSum,
      ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    omega

private theorem finSum_mul_left_rec {n : Nat} (k : Int) (f : Fin n → Int) :
    finSum (fun i => k * f i) = k * finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, finSum, ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩), Int.mul_add]

private theorem finSum_zero_rec (n : Nat) : finSum (fun _ : Fin n => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [finSum, ih]; rfl

private theorem finSum_swap_rec {m n : Nat} (f : Fin m → Fin n → Int) :
    (finSum fun i => finSum fun j => f i j) = finSum fun j => finSum fun i => f i j := by
  induction m with
  | zero =>
    have h : (fun j : Fin n => finSum fun i : Fin 0 => f i j) = fun _ => 0 := by
      funext j; rfl
    rw [h, finSum_zero_rec]; rfl
  | succ m ih =>
    rw [finSum, ih (fun i j => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ j), ← finSum_add_rec]
    apply congrArg; funext j; rfl

private theorem finSum_dvd_rec {n : Nat} (d : Int) (f : Fin n → Int) (h : ∀ i, d ∣ f i) :
    d ∣ finSum f := by
  induction n with
  | zero => exact Int.dvd_zero d
  | succ n ih =>
    rw [finSum]
    exact Int.dvd_add (ih _ (fun i => h _)) (h _)

private theorem finSum_natAbs_le_const {n : Nat} (f : Fin n → Int) (B : Nat)
    (h : ∀ i, (f i).natAbs ≤ B) : (finSum f).natAbs ≤ n * B := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, Nat.succ_mul]
    exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add (ih _ (fun i => h _)) (h _))

private theorem finSumNat_le_const {n : Nat} (f : Fin n → Nat) (B : Nat)
    (h : ∀ i, f i ≤ B) : finSumNat f ≤ n * B := by
  induction n with
  | zero => simp [finSumNat]
  | succ n ih =>
    rw [finSumNat, Nat.succ_mul]
    exact Nat.add_le_add (ih _ (fun i => h _)) (h _)

/-- `|∑ c_i z_i| ≤ (∑ |c_i|) * B` when every `|z_i| ≤ B`. -/
private theorem finSum_mul_natAbs_le {n : Nat} (c z : Fin n → Int) (B : Nat)
    (hz : ∀ i, (z i).natAbs ≤ B) :
    (finSum fun i => c i * z i).natAbs ≤ (finSumNat fun i => (c i).natAbs) * B := by
  induction n with
  | zero => simp [finSum, finSumNat]
  | succ n ih =>
    rw [finSum, finSumNat, Nat.add_mul]
    have hlast : (c ⟨n, Nat.lt_succ_self n⟩ * z ⟨n, Nat.lt_succ_self n⟩).natAbs ≤
        (c ⟨n, Nat.lt_succ_self n⟩).natAbs * B := by
      rw [Int.natAbs_mul]; exact Nat.mul_le_mul_left _ (hz _)
    exact Nat.le_trans (Int.natAbs_add_le _ _)
      (Nat.add_le_add
        (ih (fun i => c ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
          (fun i => z ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => hz _))
        hlast)

private theorem sumR_finSum_swap_rec {n : Nat} (m : Nat) (g : Nat → Fin n → Int) :
    sumR m (fun i => finSum fun w => g i w) = finSum fun w => sumR m fun i => g i w := by
  induction m with
  | zero =>
    have h : (fun w : Fin n => sumR 0 fun i => g i w) = fun _ => 0 := by funext w; rfl
    rw [h, finSum_zero_rec]; rfl
  | succ m ih =>
    rw [sumR, ih, ← finSum_add_rec]
    apply congrArg; funext w; rfl

private theorem natCast_two_pow (k : Nat) : ((2 ^ k : Nat) : Int) = (2 : Int) ^ k := by
  rw [Int.natCast_pow]; rfl

/-- Value of `L` wires read as an unsigned little-endian word (Rust `unsigned(e, v, 1)`). -/
def bitsVal (L : Nat) (s : Fin L → Int) : Int :=
  finSum fun l => (2 : Int) ^ l.val * s l

/-- An `L`-bit unsigned word has a value in `[0, 2^L)`. -/
theorem bitsVal_range (L : Nat) (s : Fin L → Int) (hs : ∀ l, s l = 0 ∨ s l = 1) :
    0 ≤ bitsVal L s ∧ bitsVal L s < 2 ^ L := by
  unfold bitsVal
  induction L with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, Int.pow_succ]
    dsimp only
    have hprev := ih (fun l => s ⟨l.val, Nat.lt_succ_of_lt l.isLt⟩) (fun l => hs _)
    have hlast := hs ⟨n, Nat.lt_succ_self n⟩
    have hpow : (0 : Int) < 2 ^ n := Int.pow_pos (by decide)
    rcases hlast with h0 | h1
    · rw [h0, Int.mul_zero]; omega
    · rw [h1, Int.mul_one]; omega

/-- Every value in `[0, 2^L)` is the value of an `L`-bit unsigned word. -/
theorem bitsVal_complete (L : Nat) (v : Nat) (hv : v < 2 ^ L) :
    ∃ s : Fin L → Int, (∀ l, s l = 0 ∨ s l = 1) ∧ bitsVal L s = (v : Int) := by
  induction L generalizing v with
  | zero =>
    simp at hv; subst hv
    exact ⟨fun i => absurd i.isLt (Nat.not_lt_zero _), fun i => absurd i.isLt (Nat.not_lt_zero _),
      by simp [bitsVal, finSum]⟩
  | succ n ih =>
    let bit := v / 2 ^ n
    let rem := v % 2 ^ n
    have hpowPos : 0 < 2 ^ n := Nat.pow_pos (by decide)
    have hbit : bit = 0 ∨ bit = 1 := by
      have hlt2 : bit < 2 := by
        rw [Nat.pow_succ] at hv
        exact Nat.div_lt_of_lt_mul hv
      cases h : bit with
      | zero => exact Or.inl rfl
      | succ k =>
        rw [h] at hlt2
        have hk : k = 0 := by omega
        subst hk
        exact Or.inr rfl
    have hrem : rem < 2 ^ n := Nat.mod_lt v hpowPos
    obtain ⟨s', hs', hval'⟩ := ih rem hrem
    let s : Fin (n + 1) → Int := fun l =>
      if h : l.val < n then s' ⟨l.val, h⟩ else (bit : Int)
    refine ⟨s, ?_, ?_⟩
    · intro l
      dsimp only [s]
      split
      · exact hs' _
      · rcases hbit with h0 | h1
        · left; omega
        · right; omega
    · unfold bitsVal
      rw [finSum]
      have hpref : (finSum fun l : Fin n => (2 : Int) ^ l.val * s ⟨l.val, Nat.lt_succ_of_lt l.isLt⟩) =
          bitsVal n s' := by
        unfold bitsVal; congr 1; funext l; simp [s, l.isLt]
      have hlast : s ⟨n, Nat.lt_succ_self n⟩ = (bit : Int) := by simp [s]
      rw [hpref, hval', hlast]
      have hdiv : rem + 2 ^ n * bit = v := by
        dsimp only [rem, bit]
        rw [Nat.add_comm]
        exact Nat.div_add_mod v (2 ^ n)
      have hcast : ((rem : Int) + (2 : Int) ^ n * (bit : Int)) = (v : Int) := by
        have h1 : ((rem + 2 ^ n * bit : Nat) : Int) = (v : Int) := congrArg Nat.cast hdiv
        simpa [Int.natCast_add, Int.natCast_mul] using h1
      exact hcast

/-- Value of `n + 1` wires read as a two's complement word (Rust `signed(e, v, 1)`):
the low `n` bits minus `2^n` times the last bit. -/
def signedVal (n : Nat) (s : Fin (n + 1) → Int) : Int :=
  bitsVal n (fun l => s ⟨l.val, Nat.lt_succ_of_lt l.isLt⟩) - 2 ^ n * s ⟨n, Nat.lt_succ_self n⟩

/-- `q` is in the range `[-2^(w-1), 2^(w-1))` of a two's complement word of `w ≥ 1` bits. -/
def FitsSigned (w : Nat) (q : Int) : Prop :=
  -(2 : Int) ^ (w - 1) ≤ q ∧ q < (2 : Int) ^ (w - 1)

/-- The values of the `(n + 1)`-bit two's complement words are exactly the integers that
`FitsSigned (n + 1)` describes. -/
theorem fitsSigned_iff_signed_bits (n : Nat) (q : Int) :
    FitsSigned (n + 1) q ↔
      ∃ s : Fin (n + 1) → Int, (∀ l, s l = 0 ∨ s l = 1) ∧ signedVal n s = q := by
  have hpow : (0 : Int) < 2 ^ n := Int.pow_pos (by decide)
  have hc := natCast_two_pow n
  unfold FitsSigned
  rw [Nat.add_sub_cancel]
  constructor
  · rintro ⟨hlo, hhi⟩
    let σ : Int := if q < 0 then 1 else 0
    have hσ : σ = 0 ∨ σ = 1 := by
      dsimp only [σ]; split
      · exact Or.inr rfl
      · exact Or.inl rfl
    have hrange : 0 ≤ q + 2 ^ n * σ ∧ q + 2 ^ n * σ < 2 ^ n := by
      dsimp only [σ]; split
      · rw [Int.mul_one]; omega
      · rw [Int.mul_zero]; omega
    have hv : (q + 2 ^ n * σ).toNat < 2 ^ n := by omega
    obtain ⟨s', hs', hval⟩ := bitsVal_complete n (q + 2 ^ n * σ).toNat hv
    refine ⟨fun l => if h : l.val < n then s' ⟨l.val, h⟩ else σ, ?_, ?_⟩
    · intro l
      dsimp only
      split
      · exact hs' _
      · exact hσ
    · unfold signedVal
      have hlow : (fun l : Fin n =>
          (fun l : Fin (n + 1) => if h : l.val < n then s' ⟨l.val, h⟩ else σ)
            ⟨l.val, Nat.lt_succ_of_lt l.isLt⟩) = s' := by
        funext l; simp [l.isLt]
      have hlast : (fun l : Fin (n + 1) => if h : l.val < n then s' ⟨l.val, h⟩ else σ)
          ⟨n, Nat.lt_succ_self n⟩ = σ := by simp
      rw [hlow, hlast, hval, Int.toNat_of_nonneg hrange.1]
      omega
  · rintro ⟨s, hs, rfl⟩
    have hr := bitsVal_range n (fun l => s ⟨l.val, Nat.lt_succ_of_lt l.isLt⟩) (fun l => hs _)
    unfold signedVal
    rcases hs ⟨n, Nat.lt_succ_self n⟩ with h0 | h1
    · rw [h0, Int.mul_zero]; omega
    · rw [h1, Int.mul_one]; omega

private theorem natAbs_lt_pow_fits (q : Int) (k : Nat) (h : q.natAbs < 2 ^ k) :
    FitsSigned (k + 1) q := by
  unfold FitsSigned
  rw [Nat.add_sub_cancel, ← natCast_two_pow]
  omega

private theorem fits_natAbs_le (q : Int) (v : Nat) (h : FitsSigned (v + 1) q) :
    q.natAbs ≤ 2 ^ (v + 1) - 1 := by
  unfold FitsSigned at h
  rw [Nat.add_sub_cancel, ← natCast_two_pow] at h
  have hpos : 0 < 2 ^ v := Nat.pow_pos (by decide)
  rw [Nat.pow_succ]
  omega

private theorem p60_lit : (P60 : Int) = 1152921504606846577 := rfl
private theorem p60_half_lit : P60 / 2 = 576460752303423288 := by decide

private theorem eq_zero_of_emod_P60_of_natAbs_lt (x : Int) (hsmall : x.natAbs < P60 / 2)
    (hmod : x % (P60 : Int) = 0) : x = 0 := by
  have hlt : x.natAbs < (P60 : Int).natAbs := by
    rw [Int.natAbs_natCast]
    exact Nat.lt_of_lt_of_le hsmall (Nat.div_le_self _ _)
  exact Int.eq_zero_of_dvd_of_natAbs_lt_natAbs (Int.dvd_of_emod_eq_zero hmod) hlt

/-! ## 2. Folded rows do not wrap modulo `P60`

A folded verifier combines `K` witness columns with coins `alpha ∈ [-127, 127]`
(`crates/spliff-verify/src/links/fold.rs`, `alpha`), so a folded wire has magnitude at most
`127 * K`; `Layout::check_z` tests that bound. `SparseRow::folded_headroom_ok(k)`
(`crates/spliff-core/src/srel.rs`) accepts a linear row only if `l1 * (127 * k) < P60 / 2`,
with `l1` the sum of the absolute coefficients, and `Layout::for_folded` and `folded.rs`
reject a relation with a row that fails it. `Graph::stage`
(`crates/spliff-apps/src/recursion.rs`) asserts `l1 ≤ 2^42` for every row it emits, and
`2^42 * 1024 * 127 < P60 / 2` at compile time. -/

/-- A folded wire `∑_a alpha_a * b_a` over `K` bit columns with `|alpha_a| ≤ 127` has magnitude
at most `127 * K`: the bound that `Layout::check_z` tests. -/
theorem folded_wire_bound {K : Nat} (α b : Fin K → Int)
    (hα : ∀ a, (α a).natAbs ≤ 127) (hb : ∀ a, b a = 0 ∨ b a = 1) :
    (finSum fun a => α a * b a).natAbs ≤ 127 * K := by
  rw [Nat.mul_comm]
  apply finSum_natAbs_le_const
  intro a
  rcases hb a with h | h
  · rw [h, Int.mul_zero]; exact Nat.zero_le _
  · rw [h, Int.mul_one]; exact hα a

/-- A row that holds in every column holds on the folded wires, for any coins. -/
theorem folded_row_of_column_rows {n K : Nat} (c : Fin n → Int) (b : Fin K → Fin n → Int)
    (α : Fin K → Int) (hrow : ∀ a, (finSum fun i => c i * b a i) = 0) :
    (finSum fun i => c i * finSum fun a => α a * b a i) = 0 := by
  have h1 : (fun i => c i * finSum fun a => α a * b a i) =
      fun i => finSum fun a => α a * (c i * b a i) := by
    funext i
    rw [← finSum_mul_left_rec]
    apply congrArg; funext a
    rw [← Int.mul_assoc, ← Int.mul_assoc, Int.mul_comm (c i) (α a)]
  rw [h1, finSum_swap_rec]
  have h2 : (fun a => finSum fun i => α a * (c i * b a i)) = fun _ => 0 := by
    funext a
    rw [finSum_mul_left_rec, hrow a, Int.mul_zero]
  rw [h2, finSum_zero_rec]

/-- **Folded-row no-wrap bound** (`SparseRow::folded_headroom_ok`). If the row's coefficient
`l1` norm times `127 * K` is below `P60 / 2` and every folded wire has magnitude at most
`127 * K`, the integer row value has magnitude below `P60 / 2`. A row that vanishes modulo
`P60` therefore vanishes over the integers. -/
theorem folded_row_nowrap {n : Nat} (c z : Fin n → Int) (K : Nat)
    (hz : ∀ i, (z i).natAbs ≤ 127 * K)
    (hroom : (finSumNat fun i => (c i).natAbs) * (127 * K) < P60 / 2) :
    (finSum fun i => c i * z i).natAbs < P60 / 2 ∧
    ((finSum fun i => c i * z i) % (P60 : Int) = 0 → (finSum fun i => c i * z i) = 0) := by
  have hb : (finSum fun i => c i * z i).natAbs < P60 / 2 :=
    Nat.lt_of_le_of_lt (finSum_mul_natAbs_le c z (127 * K) hz) hroom
  exact ⟨hb, eq_zero_of_emod_P60_of_natAbs_lt _ hb⟩

/-- **The instance at the constants of `Graph::stage`**: `L1 = 2^42`, at most `1024` columns,
coins of magnitude at most `127`. -/
theorem recursion_stage_row_nowrap {n : Nat} (c z : Fin n → Int) (K : Nat) (hK : K ≤ 1024)
    (hc : (finSumNat fun i => (c i).natAbs) ≤ 2 ^ 42)
    (hz : ∀ i, (z i).natAbs ≤ 127 * K) :
    2 ^ 42 * 1024 * 127 < P60 / 2 ∧
    (finSum fun i => c i * z i).natAbs ≤ 2 ^ 42 * 1024 * 127 ∧
    ((finSum fun i => c i * z i) % (P60 : Int) = 0 → (finSum fun i => c i * z i) = 0) := by
  have hconst : 2 ^ 42 * 1024 * 127 < P60 / 2 := by decide
  have hbound : (finSumNat fun i => (c i).natAbs) * (127 * K) ≤ 2 ^ 42 * 1024 * 127 := by
    have h1 := Nat.mul_le_mul hc (Nat.mul_le_mul_left 127 hK)
    have h2 : 2 ^ 42 * (127 * 1024) = 2 ^ 42 * 1024 * 127 := by decide
    exact h2 ▸ h1
  have hrow := folded_row_nowrap c z K hz (Nat.lt_of_le_of_lt hbound hconst)
  exact ⟨hconst, Nat.le_trans (finSum_mul_natAbs_le c z (127 * K) hz) hbound, hrow.2⟩

/-! ## 3. `Kernel::residue`: a congruence modulo `P60` as one exact integer identity

`Kernel::residue(e)` (`crates/spliff-apps/src/recursion.rs`) replaces every weight of
magnitude above `P60 / 2` by its centered representative, allocates a two's complement
quotient of `qbits = floor(log2(max(magnitude / P60, 1))) + 2` wires, where `magnitude` is the
sum of the absolute centered weights, appends `399 * q - 2^60 * q = -P60 * q`, and hands the
form to `Kernel::zero`. `Kernel::small_zero` (`recursion/lattice.rs`) does the same for a
small modulus `m`. -/

/-- `floor(log2(max(magnitude / modulus, 1))) + 2`: the quotient width that
`Kernel::residue` and `Kernel::small_zero` allocate. -/
def quotientBits (magnitude modulus : Nat) : Nat :=
  Nat.log2 (max (magnitude / modulus) 1) + 2

/-- Shared statement of `Kernel::residue` and `Kernel::small_zero`. The weights `c'` are
congruent to `c` modulo `p`. For any wire values the identity `∑ c'_j b_j - p * q = 0` with
any integer `q` gives `∑ c_j b_j ≡ 0`. For bits the converse holds with a unique `q`, and that
`q` fits the allocated width. -/
theorem centered_quotient_check {n : Nat} (p : Nat) (hp : 0 < p) (c c' b : Fin n → Int)
    (hcong : ∀ j, (c' j - c j) % (p : Int) = 0) :
    (∀ q : Int, (finSum fun j => c' j * b j) - (p : Int) * q = 0 →
      (finSum fun j => c j * b j) % (p : Int) = 0) ∧
    ((∀ j, b j = 0 ∨ b j = 1) → (finSum fun j => c j * b j) % (p : Int) = 0 →
      ∃ q : Int,
        FitsSigned (quotientBits (finSumNat fun j => (c' j).natAbs) p) q ∧
        (finSum fun j => c' j * b j) - (p : Int) * q = 0 ∧
        ∀ q' : Int, (finSum fun j => c' j * b j) - (p : Int) * q' = 0 → q' = q) := by
  have hpI : (0 : Int) < (p : Int) := Int.natCast_pos.mpr hp
  have hdiff : (p : Int) ∣ (finSum fun j => c' j * b j) - (finSum fun j => c j * b j) := by
    rw [← finSum_sub_rec]
    apply finSum_dvd_rec
    intro j
    have h1 : c' j * b j - c j * b j = (c' j - c j) * b j := by rw [Int.sub_mul]
    rw [h1]
    exact Int.dvd_trans (Int.dvd_of_emod_eq_zero (hcong j)) (Int.dvd_mul_right _ _)
  constructor
  · intro q hq
    have hS' : (p : Int) ∣ (finSum fun j => c' j * b j) := ⟨q, by omega⟩
    have hS := Int.dvd_sub hS' hdiff
    have he : (finSum fun j => c' j * b j) -
        ((finSum fun j => c' j * b j) - (finSum fun j => c j * b j)) =
        (finSum fun j => c j * b j) := by omega
    rw [he] at hS
    exact Int.emod_eq_zero_of_dvd hS
  · intro hb hS
    have hS' : (p : Int) ∣ (finSum fun j => c' j * b j) := by
      have h := Int.dvd_add (Int.dvd_of_emod_eq_zero hS) hdiff
      have he : (finSum fun j => c j * b j) +
          ((finSum fun j => c' j * b j) - (finSum fun j => c j * b j)) =
          (finSum fun j => c' j * b j) := by omega
      rw [he] at h
      exact h
    obtain ⟨q, hq⟩ := hS'
    have hmag : (finSum fun j => c' j * b j).natAbs ≤
        (finSumNat fun j => (c' j).natAbs) * 1 :=
      finSum_mul_natAbs_le c' b 1 (fun j => by rcases hb j with h | h <;> rw [h] <;> decide)
    rw [Nat.mul_one, hq, Int.natAbs_mul, Int.natAbs_natCast] at hmag
    have hqle : q.natAbs ≤ (finSumNat fun j => (c' j).natAbs) / p :=
      (Nat.le_div_iff_mul_le hp).mpr (Nat.mul_comm p q.natAbs ▸ hmag)
    have hqlt : q.natAbs <
        2 ^ (Nat.log2 (max ((finSumNat fun j => (c' j).natAbs) / p) 1) + 1) :=
      Nat.lt_of_le_of_lt (Nat.le_trans hqle (Nat.le_max_left _ _)) Nat.lt_log2_self
    refine ⟨q, natAbs_lt_pow_fits q _ hqlt, by omega, fun q' hq' => ?_⟩
    have hmul : (p : Int) * q' = (p : Int) * q := by omega
    exact Int.eq_of_mul_eq_mul_left (Int.ne_of_gt hpI) hmul

/-- `codec::centered` (`crates/spliff-core/src/codec.rs`): `x - (x > P60 / 2) * P60` for a
canonical residue `x`. -/
def centered60 (x : Int) : Int :=
  if ((P60 / 2 : Nat) : Int) < x then x - (P60 : Int) else x

/-- The weight loop of `Kernel::residue`:
`if c.unsigned_abs() > P60 / 2 { c = centered(signed60(c)) }`. -/
def residueWeight (c : Int) : Int :=
  if P60 / 2 < c.natAbs then centered60 (c % (P60 : Int)) else c

/-- The centered weight is congruent to the original and has magnitude at most `P60 / 2`. -/
theorem residueWeight_spec (c : Int) :
    (residueWeight c - c) % (P60 : Int) = 0 ∧ (residueWeight c).natAbs ≤ P60 / 2 := by
  unfold residueWeight centered60
  have hnn := Int.emod_nonneg c (show (P60 : Int) ≠ 0 by decide)
  have hlt := Int.emod_lt_of_pos c (show (0 : Int) < (P60 : Int) by decide)
  rw [p60_half_lit]
  rw [p60_lit] at hnn hlt ⊢
  split
  · split
    · constructor
      · apply Int.emod_eq_zero_of_dvd
        exact ⟨-(c / 1152921504606846577) - 1, by omega⟩
      · omega
    · constructor
      · apply Int.emod_eq_zero_of_dvd
        exact ⟨-(c / 1152921504606846577), by omega⟩
      · omega
  · constructor
    · rw [Int.sub_self]; rfl
    · omega

/-- **`Kernel::residue`, soundness and completeness.** `c` are the weights of the form as
passed in, `b` the wire values, `c'` the centered weights, `magnitude` their `l1` norm.

1. For any wire values and any integer `q`, the identity that `Kernel::zero` receives,
   `∑ c'_j b_j + 399 q - 2^60 q = 0`, implies `∑ c_j b_j ≡ 0 (mod P60)`.
2. For bits, if `∑ c_j b_j ≡ 0 (mod P60)` there is exactly one such `q`, and it is in the
   range of a two's complement word of `quotientBits magnitude P60` wires, the width the Rust
   allocates.
3. `magnitude / P60 ≤ n / 2`: after centering the quotient is bounded by the number of terms. -/
theorem residue_sound_complete {n : Nat} (c b : Fin n → Int) :
    let c' : Fin n → Int := fun j => residueWeight (c j)
    let magnitude : Nat := finSumNat fun j => (c' j).natAbs
    (∀ q : Int, (finSum fun j => c' j * b j) + 399 * q - 2 ^ 60 * q = 0 →
      (finSum fun j => c j * b j) % (P60 : Int) = 0) ∧
    ((∀ j, b j = 0 ∨ b j = 1) → (finSum fun j => c j * b j) % (P60 : Int) = 0 →
      ∃ q : Int, FitsSigned (quotientBits magnitude P60) q ∧
        (finSum fun j => c' j * b j) + 399 * q - 2 ^ 60 * q = 0 ∧
        ∀ q' : Int, (finSum fun j => c' j * b j) + 399 * q' - 2 ^ 60 * q' = 0 → q' = q) ∧
    magnitude / P60 ≤ n / 2 := by
  intro c' magnitude
  have h60 : (2 : Int) ^ 60 = 1152921504606846976 := by decide
  have hgen := centered_quotient_check P60 (by decide) c c' b
    (fun j => (residueWeight_spec (c j)).1)
  rw [p60_lit] at hgen
  rw [p60_lit, h60]
  refine ⟨fun q hq => hgen.1 q (by omega), fun hb hS => ?_, ?_⟩
  · obtain ⟨q, hfit, hq, huniq⟩ := hgen.2 hb hS
    exact ⟨q, hfit, by omega, fun q' hq' => huniq q' (by omega)⟩
  · have hle : magnitude ≤ n * (P60 / 2) :=
      finSumNat_le_const _ _ (fun j => (residueWeight_spec (c j)).2)
    rw [p60_half_lit] at hle
    have hP : P60 = 1152921504606846577 := rfl
    rw [hP]
    omega

/-- The weight loop of `Kernel::small_zero`: `(a + m / 2).rem_euclid(m) - m / 2`. -/
def smallWeight (m : Nat) (a : Int) : Int :=
  (a + ((m / 2 : Nat) : Int)) % (m : Int) - ((m / 2 : Nat) : Int)

/-- **`Kernel::small_zero`, soundness and completeness** for a modulus `m > 0`: the same
statement as `residue_sound_complete` with `m` in place of `P60`. -/
theorem small_zero_sound_complete {n : Nat} (m : Nat) (hm : 0 < m) (c b : Fin n → Int) :
    let c' : Fin n → Int := fun j => smallWeight m (c j)
    (∀ q : Int, (finSum fun j => c' j * b j) - (m : Int) * q = 0 →
      (finSum fun j => c j * b j) % (m : Int) = 0) ∧
    ((∀ j, b j = 0 ∨ b j = 1) → (finSum fun j => c j * b j) % (m : Int) = 0 →
      ∃ q : Int,
        FitsSigned (quotientBits (finSumNat fun j => (c' j).natAbs) m) q ∧
        (finSum fun j => c' j * b j) - (m : Int) * q = 0 ∧
        ∀ q' : Int, (finSum fun j => c' j * b j) - (m : Int) * q' = 0 → q' = q) := by
  intro c'
  refine centered_quotient_check m hm c c' b (fun j => ?_)
  apply Int.emod_eq_zero_of_dvd
  have hdm := Int.emod_add_mul_ediv (c j + ((m / 2 : Nat) : Int)) (m : Int)
  refine ⟨-((c j + ((m / 2 : Nat) : Int)) / (m : Int)), ?_⟩
  dsimp only [c', smallWeight]
  rw [Int.mul_neg]
  omega

/-! ## 4. `Kernel::zero`: an exact integer identity in radix `2^23`

`Kernel::zero(e)` splits every coefficient of the form into digits of 23 bits, keeping the
sign of the coefficient, and emits one row per digit position. Row `i` adds the carry of row
`i - 1` and subtracts `2^23` times a new signed carry of
`128 - leading_zeros(l1(row) >> 23) + 1` wires. The last row has no carry out. The split
of a digit into pieces of at most seven bits, which only serves the row encoding, and the
partial sums used for rows of more than 60,000 terms are not modelled. -/

/-- `128 - x.leading_zeros()` for a `u128`: the bit length of `x`. -/
def bitLen (x : Nat) : Nat := if x = 0 then 0 else Nat.log2 x + 1

private theorem lt_two_pow_bitLen (x : Nat) : x < 2 ^ bitLen x := by
  unfold bitLen
  split
  · next h => rw [h]; decide
  · exact Nat.lt_log2_self

/-- Digit `i` in radix `2^23` of the coefficient `k`, with the sign of `k`: the total weight
that `Kernel::zero` gives one term in `digits[i]`. -/
def radixDigit (k : Int) (i : Nat) : Int :=
  k.sign * (((k.natAbs / 2 ^ (23 * i)) % 2 ^ 23 : Nat) : Int)

private theorem nat_radix_sum (x m : Nat) :
    sumR m (fun i => (2 : Int) ^ (23 * i) * (((x / 2 ^ (23 * i)) % 2 ^ 23 : Nat) : Int)) =
      ((x % 2 ^ (23 * m) : Nat) : Int) := by
  induction m with
  | zero => simp [sumR, Nat.mod_one]
  | succ m ih =>
    rw [sumR, ih]
    have h1 : x % 2 ^ (23 * (m + 1)) =
        x % 2 ^ (23 * m) + 2 ^ (23 * m) * (x / 2 ^ (23 * m) % 2 ^ 23) := by
      rw [Nat.mul_succ, Nat.pow_add]
      exact Nat.mod_mul
    rw [h1, Int.natCast_add, Int.natCast_mul, natCast_two_pow]

/-- The signed digits recombine to the coefficient, and each has magnitude below `2^23`. -/
theorem radixDigit_spec (k : Int) (m : Nat) (hk : k.natAbs < 2 ^ (23 * m)) :
    sumR m (fun i => (2 : Int) ^ (23 * i) * radixDigit k i) = k ∧
    ∀ i, (radixDigit k i).natAbs < 2 ^ 23 := by
  constructor
  · have hfun : (fun i => (2 : Int) ^ (23 * i) * radixDigit k i) =
        fun i => k.sign *
          ((2 : Int) ^ (23 * i) * (((k.natAbs / 2 ^ (23 * i)) % 2 ^ 23 : Nat) : Int)) := by
      funext i; unfold radixDigit; ac_rfl
    rw [hfun, PositiveConeGram.Extraction.sumR_mul_left_ext, nat_radix_sum, Nat.mod_eq_of_lt hk]
    exact Int.sign_mul_natAbs k
  · intro i
    unfold radixDigit
    rw [Int.natAbs_mul, Int.natAbs_natCast]
    have hs : k.sign.natAbs ≤ 1 := by
      rcases Int.lt_trichotomy k 0 with h | h | h
      · rw [Int.sign_eq_neg_one_of_neg h]; decide
      · rw [h]; decide
      · rw [Int.sign_eq_one_of_pos h]; decide
    have hd : k.natAbs / 2 ^ (23 * i) % 2 ^ 23 < 2 ^ 23 := Nat.mod_lt _ (by decide)
    exact Nat.lt_of_le_of_lt
      (Nat.le_trans (Nat.mul_le_mul_right _ hs) (Nat.le_of_eq (Nat.one_mul _))) hd

/-- **Soundness of the carry chain.** `D i` is the value of digit row `i` before carries. If
row `i` reads `D i + carry i - 2^23 * carry (i + 1) = 0`, there is no carry into row `0` and
none out of row `m - 1`, then `∑_i 2^(23 i) D i = 0`. The carries may be any integers. -/
theorem radix23_chain_sound (m : Nat) (D carry : Nat → Int)
    (h0 : carry 0 = 0) (hlast : carry m = 0)
    (hrows : ∀ i, i < m → D i + carry i - 2 ^ 23 * carry (i + 1) = 0) :
    sumR m (fun i => (2 : Int) ^ (23 * i) * D i) = 0 := by
  have key : ∀ t, t ≤ m →
      sumR t (fun i => (2 : Int) ^ (23 * i) * D i) = (2 : Int) ^ (23 * t) * carry t := by
    intro t
    induction t with
    | zero => intro _; rw [h0]; simp [sumR]
    | succ t ih =>
      intro ht
      have hrow := hrows t (by omega)
      have hD : D t = 2 ^ 23 * carry (t + 1) - carry t := by omega
      rw [sumR, ih (by omega), hD, Nat.mul_succ, Int.pow_add]
      generalize (2 : Int) ^ (23 * t) = P
      grind
  rw [key m (Nat.le_refl m), hlast, Int.mul_zero]

/-- One row of the chain: a carry out that satisfies the row fits the width
`bitLen (M / 2^23) + 1` that the Rust derives from a bound `M` on the row's `l1` norm. -/
theorem radix23_carry_fits (x carryOut : Int) (M : Nat) (hx : x.natAbs ≤ M)
    (hrow : x - 2 ^ 23 * carryOut = 0) :
    FitsSigned (bitLen (M / 2 ^ 23) + 1) carryOut := by
  apply natAbs_lt_pow_fits
  have h23 : (2 : Int) ^ 23 = 8388608 := by decide
  have h23n : 2 ^ 23 = 8388608 := by decide
  rw [h23] at hrow
  have h1 : carryOut.natAbs ≤ M / 2 ^ 23 := by rw [h23n]; omega
  exact Nat.lt_of_le_of_lt h1 (lt_two_pow_bitLen _)

/-- Carry widths as `Kernel::zero` computes them. `L i` is the `l1` norm of digit row `i`.
Row `i + 1` also holds the wires of the previous carry, a two's complement word of
`w = carryWidth L i` wires whose weights have `l1` norm `2^w - 1`. -/
def carryWidth (L : Nat → Nat) : Nat → Nat
  | 0 => bitLen (L 0 / 2 ^ 23) + 1
  | i + 1 => bitLen ((L (i + 1) + (2 ^ carryWidth L i - 1)) / 2 ^ 23) + 1

private theorem radix_tail_dvd (D : Nat → Int) (t : Nat) :
    ∀ m, t ≤ m → (2 : Int) ^ (23 * t) ∣
      sumR m (fun i => (2 : Int) ^ (23 * i) * D i) -
        sumR t (fun i => (2 : Int) ^ (23 * i) * D i) := by
  intro m
  induction m with
  | zero =>
    intro h
    have ht : t = 0 := by omega
    subst ht
    rw [Int.sub_self]; exact Int.dvd_zero _
  | succ m ih =>
    intro h
    by_cases heq : t = m + 1
    · subst heq; rw [Int.sub_self]; exact Int.dvd_zero _
    · have htm : t ≤ m := by omega
      rw [sumR]
      have hsplit : sumR m (fun i => (2 : Int) ^ (23 * i) * D i) + (2 : Int) ^ (23 * m) * D m -
          sumR t (fun i => (2 : Int) ^ (23 * i) * D i) =
          (sumR m (fun i => (2 : Int) ^ (23 * i) * D i) -
            sumR t (fun i => (2 : Int) ^ (23 * i) * D i)) + (2 : Int) ^ (23 * m) * D m := by
        omega
      rw [hsplit]
      refine Int.dvd_add (ih htm) ?_
      have hpow : (2 : Int) ^ (23 * m) = (2 : Int) ^ (23 * t) * (2 : Int) ^ (23 * (m - t)) := by
        rw [← Int.pow_add]; congr 1; omega
      rw [hpow, Int.mul_assoc]
      exact Int.dvd_mul_right _ _

/-- **Completeness of the carry chain.** If `∑_i 2^(23 i) D i = 0` and `|D i| ≤ L i`, carries
exist that satisfy every row, with no carry out of the last row, and carry `i + 1` fits the
width `carryWidth L i` that the Rust allocates. -/
theorem radix23_chain_complete (m : Nat) (D : Nat → Int) (L : Nat → Nat)
    (hL : ∀ i, (D i).natAbs ≤ L i)
    (hsum : sumR m (fun i => (2 : Int) ^ (23 * i) * D i) = 0) :
    ∃ carry : Nat → Int, carry 0 = 0 ∧ carry m = 0 ∧
      (∀ i, i < m → D i + carry i - 2 ^ 23 * carry (i + 1) = 0) ∧
      (∀ i, i < m → FitsSigned (carryWidth L i) (carry (i + 1))) := by
  let carry : Nat → Int := fun t =>
    sumR t (fun i => (2 : Int) ^ (23 * i) * D i) / (2 : Int) ^ (23 * t)
  have hexact : ∀ t, t ≤ m →
      sumR t (fun i => (2 : Int) ^ (23 * i) * D i) = (2 : Int) ^ (23 * t) * carry t := by
    intro t ht
    have hd := radix_tail_dvd D t m ht
    rw [hsum, Int.zero_sub, Int.dvd_neg] at hd
    exact (Int.mul_ediv_cancel' hd).symm
  have hrows : ∀ i, i < m → D i + carry i - 2 ^ 23 * carry (i + 1) = 0 := by
    intro i hi
    have h1 := hexact (i + 1) (by omega)
    have h2 := hexact i (by omega)
    rw [sumR, h2, Nat.mul_succ, Int.pow_add] at h1
    have hpos : (2 : Int) ^ (23 * i) ≠ 0 := Int.ne_of_gt (Int.pow_pos (by decide))
    have h3 : (2 : Int) ^ (23 * i) * (carry i + D i) =
        (2 : Int) ^ (23 * i) * ((2 : Int) ^ 23 * carry (i + 1)) := by
      rw [Int.mul_add, h1, Int.mul_assoc]
    have h4 := Int.eq_of_mul_eq_mul_left hpos h3
    omega
  have hc0 : carry 0 = 0 := by
    show sumR 0 (fun i => (2 : Int) ^ (23 * i) * D i) / (2 : Int) ^ (23 * 0) = 0
    rw [sumR]; exact Int.zero_ediv _
  have hcm : carry m = 0 := by
    show sumR m (fun i => (2 : Int) ^ (23 * i) * D i) / (2 : Int) ^ (23 * m) = 0
    rw [hsum]; exact Int.zero_ediv _
  refine ⟨carry, hc0, hcm, hrows, ?_⟩
  intro i
  induction i with
  | zero =>
    intro hi
    have hrow : D 0 + carry 0 - 2 ^ 23 * carry 1 = 0 := hrows 0 hi
    rw [hc0] at hrow
    exact radix23_carry_fits (D 0) (carry 1) (L 0) (hL 0) (by omega)
  | succ i ih =>
    intro hi
    have hprev := ih (by omega)
    have hrow := hrows (i + 1) hi
    obtain ⟨v, hv⟩ : ∃ v, carryWidth L i = v + 1 := by
      cases i <;> exact ⟨_, rfl⟩
    have hbound : (D (i + 1) + carry (i + 1)).natAbs ≤
        L (i + 1) + (2 ^ carryWidth L i - 1) := by
      rw [hv] at hprev ⊢
      have h1 := fits_natAbs_le _ v hprev
      have h2 := hL (i + 1)
      omega
    exact radix23_carry_fits (D (i + 1) + carry (i + 1)) (carry (i + 1 + 1)) _ hbound (by omega)

private theorem radix_recombine {n : Nat} (m : Nat) (k b : Fin n → Int)
    (hk : ∀ w, (k w).natAbs < 2 ^ (23 * m)) :
    sumR m (fun i => (2 : Int) ^ (23 * i) * finSum fun w => radixDigit (k w) i * b w) =
      finSum fun w => k w * b w := by
  have h1 : (fun i => (2 : Int) ^ (23 * i) * finSum fun w => radixDigit (k w) i * b w) =
      fun i => finSum fun w => ((2 : Int) ^ (23 * i) * radixDigit (k w) i) * b w := by
    funext i
    rw [← finSum_mul_left_rec]
    apply congrArg; funext w; rw [Int.mul_assoc]
  rw [h1, sumR_finSum_swap_rec]
  apply congrArg; funext w
  rw [PositiveConeGram.Extraction.sumR_mul_right_ext, (radixDigit_spec (k w) m (hk w)).1]

/-- **`Kernel::zero`, soundness and completeness.** `k` are the coefficients of the form,
`b` the wire values, `m` a number of digit rows that covers every coefficient, `D i` the value
of digit row `i` and `L i` its `l1` norm.

1. For any wire values and any integer carries, the `m` rows imply `∑ k_w b_w = 0`.
2. For bits, `∑ k_w b_w = 0` gives carries that satisfy the `m` rows and fit the widths
   `carryWidth L i`. -/
theorem zero_radix23_sound_complete {n : Nat} (m : Nat) (k b : Fin n → Int)
    (hk : ∀ w, (k w).natAbs < 2 ^ (23 * m)) :
    let D : Nat → Int := fun i => finSum fun w => radixDigit (k w) i * b w
    let L : Nat → Nat := fun i => finSumNat fun w => (radixDigit (k w) i).natAbs
    (∀ carry : Nat → Int, carry 0 = 0 → carry m = 0 →
      (∀ i, i < m → D i + carry i - 2 ^ 23 * carry (i + 1) = 0) →
      (finSum fun w => k w * b w) = 0) ∧
    ((∀ w, b w = 0 ∨ b w = 1) → (finSum fun w => k w * b w) = 0 →
      ∃ carry : Nat → Int, carry 0 = 0 ∧ carry m = 0 ∧
        (∀ i, i < m → D i + carry i - 2 ^ 23 * carry (i + 1) = 0) ∧
        (∀ i, i < m → FitsSigned (carryWidth L i) (carry (i + 1)))) := by
  intro D L
  have hrec := radix_recombine m k b hk
  constructor
  · intro carry h0 hlast hrows
    rw [← hrec]
    exact radix23_chain_sound m D carry h0 hlast hrows
  · intro hb hzero
    refine radix23_chain_complete m D L (fun i => ?_) (hrec.trans hzero)
    have h := finSum_mul_natAbs_le (fun w => radixDigit (k w) i) b 1
      (fun w => by rcases hb w with h | h <;> rw [h] <;> decide)
    rw [Nat.mul_one] at h
    exact h

/-! ## 5. The fixed-matrix check in 20-bit digits (`recursion/lattice.rs`)

`lattice` checks `[A | I] (z, e) = u` slot by slot. In the slot with twist `τ`, output
position `i` of a product in `F_P60[X]/(X^8 - τ)` takes `z_(i-j)` for `j ≤ i` and
`τ z_(8+i-j)` otherwise as the factor of `A_j`. The `matrix-wrap` rows supply the twisted
values. Each 60-bit value enters a `matrix-dot` row as one of its three 20-bit digits
(`DIGIT = 20`), weighted by the centered key entry, and the row is closed by
`Kernel::residue`. The `matrix-image` row recombines the three digit sums with weights
`2^(20 d)` against the slot transform of `u - e`. -/

/-- Digit `d` of a 60-bit word: wires `[20 d, 20 (d + 1))`. -/
def digit20 (x : Int) (d : Nat) : Int := (x / 2 ^ (20 * d)) % 2 ^ 20

private theorem digit20_lits (x : Int) :
    digit20 x 0 = x % 1048576 ∧
    digit20 x 1 = x / 1048576 % 1048576 ∧
    digit20 x 2 = x / 1099511627776 % 1048576 := by
  have p20 : (2 : Int) ^ 20 = 1048576 := by decide
  have p20' : (2 : Int) ^ (20 * 1) = 1048576 := by decide
  have p40 : (2 : Int) ^ (20 * 2) = 1099511627776 := by decide
  refine ⟨?_, ?_, ?_⟩
  · show (x / 2 ^ (20 * 0)) % 2 ^ 20 = x % 1048576
    rw [Nat.mul_zero, Int.pow_zero, Int.ediv_one, p20]
  · show (x / 2 ^ (20 * 1)) % 2 ^ 20 = x / 1048576 % 1048576
    rw [p20']
  · show (x / 2 ^ (20 * 2)) % 2 ^ 20 = x / 1099511627776 % 1048576
    rw [p40, p20]

/-- A 60-bit value is `d0 + 2^20 d1 + 2^40 d2` with digits in `[0, 2^20)`, and the digits are
unique. -/
theorem digit20_spec (x : Int) (hlo : 0 ≤ x) (hhi : x < 2 ^ 60) :
    (∀ d, 0 ≤ digit20 x d ∧ digit20 x d < 2 ^ 20) ∧
    digit20 x 0 + 2 ^ 20 * digit20 x 1 + 2 ^ 40 * digit20 x 2 = x ∧
    (∀ d0 d1 d2 : Int, 0 ≤ d0 → d0 < 2 ^ 20 → 0 ≤ d1 → d1 < 2 ^ 20 → 0 ≤ d2 → d2 < 2 ^ 20 →
      d0 + 2 ^ 20 * d1 + 2 ^ 40 * d2 = x →
      d0 = digit20 x 0 ∧ d1 = digit20 x 1 ∧ d2 = digit20 x 2) := by
  obtain ⟨e0, e1, e2⟩ := digit20_lits x
  have p20 : (2 : Int) ^ 20 = 1048576 := by decide
  have p40 : (2 : Int) ^ 40 = 1099511627776 := by decide
  have p60 : (2 : Int) ^ 60 = 1152921504606846976 := by decide
  rw [p60] at hhi
  refine ⟨fun d => ⟨Int.emod_nonneg _ (by decide), Int.emod_lt_of_pos _ (by decide)⟩, ?_, ?_⟩
  · rw [e0, e1, e2, p20, p40]; omega
  · intro d0 d1 d2 h0 h0' h1 h1' h2 h2' hsum
    rw [p20] at h0' h1' h2'
    rw [p20, p40] at hsum
    rw [e0, e1, e2]
    omega

private theorem sub_emod_self_emod (S : Int) : (S - S % (P60 : Int)) % (P60 : Int) = 0 := by
  have h := Int.emod_add_mul_ediv S (P60 : Int)
  have he : S - S % (P60 : Int) = (P60 : Int) * (S / (P60 : Int)) := by omega
  rw [he]; exact Int.mul_emod_right _ _

private theorem digit_recombination_congr (S0 S1 S2 S target : Int)
    (hS : S0 + 2 ^ 20 * S1 + 2 ^ 40 * S2 = S) :
    (∀ p0 p1 p2 : Int,
      (S0 - p0) % (P60 : Int) = 0 → (S1 - p1) % (P60 : Int) = 0 →
      (S2 - p2) % (P60 : Int) = 0 →
      (target - (p0 + 2 ^ 20 * p1 + 2 ^ 40 * p2)) % (P60 : Int) = 0 →
      (target - S) % (P60 : Int) = 0) ∧
    ((target - S) % (P60 : Int) = 0 →
      (target - (S0 % (P60 : Int) + 2 ^ 20 * (S1 % (P60 : Int)) +
        2 ^ 40 * (S2 % (P60 : Int)))) % (P60 : Int) = 0) := by
  have p20 : (2 : Int) ^ 20 = 1048576 := by decide
  have p40 : (2 : Int) ^ 40 = 1099511627776 := by decide
  rw [p20, p40] at hS ⊢
  constructor
  · intro p0 p1 p2 h0 h1 h2 h3
    obtain ⟨a0, h0⟩ := Int.dvd_of_emod_eq_zero h0
    obtain ⟨a1, h1⟩ := Int.dvd_of_emod_eq_zero h1
    obtain ⟨a2, h2⟩ := Int.dvd_of_emod_eq_zero h2
    obtain ⟨a3, h3⟩ := Int.dvd_of_emod_eq_zero h3
    rw [p60_lit] at h0 h1 h2 h3 ⊢
    apply Int.emod_eq_zero_of_dvd
    exact ⟨a3 - a0 - 1048576 * a1 - 1099511627776 * a2, by omega⟩
  · intro h
    obtain ⟨a, h⟩ := Int.dvd_of_emod_eq_zero h
    have d0 := Int.emod_add_mul_ediv S0 (P60 : Int)
    have d1 := Int.emod_add_mul_ediv S1 (P60 : Int)
    have d2 := Int.emod_add_mul_ediv S2 (P60 : Int)
    rw [p60_lit] at h d0 d1 d2 ⊢
    apply Int.emod_eq_zero_of_dvd
    exact ⟨a + S0 / 1152921504606846577 + 1048576 * (S1 / 1152921504606846577) +
      1099511627776 * (S2 / 1152921504606846577), by omega⟩

/-- **The digit rows of the fixed-matrix check.** `a` are the weights of one `matrix-dot`
row (the centered key entries), `v` the 60-bit values whose digits it reads, `target` the
value of the `u - e` terms of the `matrix-image` row, `part d` the 60-bit sum of digit `d`.

1. The three `matrix-dot` congruences and the `matrix-image` congruence imply
   `target ≡ ∑_j a_j v_j (mod P60)`.
2. If `target ≡ ∑_j a_j v_j (mod P60)`, canonical parts exist that satisfy all four. -/
theorem lattice_digit_matrix_check {N : Nat} (a v : Fin N → Int)
    (hv : ∀ j, 0 ≤ v j ∧ v j < 2 ^ 60) (target : Int) :
    (∀ part : Fin 3 → Int,
      (∀ d : Fin 3,
        ((finSum fun j => a j * digit20 (v j) d.val) - part d) % (P60 : Int) = 0) →
      (target - (part 0 + 2 ^ 20 * part 1 + 2 ^ 40 * part 2)) % (P60 : Int) = 0 →
      (target - finSum fun j => a j * v j) % (P60 : Int) = 0) ∧
    ((target - finSum fun j => a j * v j) % (P60 : Int) = 0 →
      ∃ part : Fin 3 → Int, (∀ d, 0 ≤ part d ∧ part d < (P60 : Int)) ∧
        (∀ d : Fin 3,
          ((finSum fun j => a j * digit20 (v j) d.val) - part d) % (P60 : Int) = 0) ∧
        (target - (part 0 + 2 ^ 20 * part 1 + 2 ^ 40 * part 2)) % (P60 : Int) = 0) := by
  have hS : (finSum fun j => a j * digit20 (v j) 0) +
      2 ^ 20 * (finSum fun j => a j * digit20 (v j) 1) +
      2 ^ 40 * (finSum fun j => a j * digit20 (v j) 2) = finSum fun j => a j * v j := by
    rw [← finSum_mul_left_rec, ← finSum_mul_left_rec, ← finSum_add_rec, ← finSum_add_rec]
    apply congrArg; funext j
    have h := (digit20_spec (v j) (hv j).1 (hv j).2).2.1
    generalize digit20 (v j) 0 = d0 at h
    generalize digit20 (v j) 1 = d1 at h
    generalize digit20 (v j) 2 = d2 at h
    rw [← h]
    grind
  have hcore := digit_recombination_congr _ _ _ _ target hS
  constructor
  · intro part hdots himage
    exact hcore.1 (part 0) (part 1) (part 2) (hdots 0) (hdots 1) (hdots 2) himage
  · intro h
    refine ⟨fun d => (finSum fun j => a j * digit20 (v j) d.val) % (P60 : Int),
      fun d => ⟨Int.emod_nonneg _ (by decide), Int.emod_lt_of_pos _ (by decide)⟩,
      fun d => sub_emod_self_emod _, hcore.2 h⟩

/-- **The fixed-matrix check at one output position of one slot.** `cols` is the number of
ring columns, `τ` the twist of the slot, `i` the output position, `A c j` the centered key
entry, `x c p` the slot value of the response and `y c p` its twisted copy, both 60-bit
words. `hwrap` is what the `matrix-wrap` rows enforce, at the positions `p ≥ 1` that a
wrapped term can read. `product` is coefficient `i` of
`∑_c A_c * x_c` in `Z[X]/(X^8 - τ)`, and `target` the slot transform of `u - e` at that
position.

1. The digit rows on the selected values and the recombination row imply
   `target ≡ product (mod P60)`.
2. If `target ≡ product (mod P60)`, canonical parts exist that satisfy those rows. -/
theorem lattice_slot_product_check {cols : Nat} (τ : Int) (i : Fin 8)
    (A x y : Fin cols → Fin 8 → Int)
    (hx : ∀ c p, 0 ≤ x c p ∧ x c p < 2 ^ 60) (hy : ∀ c p, 0 ≤ y c p ∧ y c p < 2 ^ 60)
    (hwrap : ∀ c p, p.val ≠ 0 → (τ * x c p - y c p) % (P60 : Int) = 0) (target : Int) :
    let src : Fin 8 → Fin 8 := fun j => ⟨(8 + i.val - j.val) % 8, Nat.mod_lt _ (by decide)⟩
    let v : Fin cols → Fin 8 → Int := fun c j =>
      if j.val ≤ i.val then x c (src j) else y c (src j)
    let product : Int := finSum fun c => finSum fun j =>
      A c j * (if j.val ≤ i.val then x c (src j) else τ * x c (src j))
    (∀ part : Fin 3 → Int,
      (∀ d : Fin 3,
        ((finSum fun c => finSum fun j => A c j * digit20 (v c j) d.val) - part d) %
          (P60 : Int) = 0) →
      (target - (part 0 + 2 ^ 20 * part 1 + 2 ^ 40 * part 2)) % (P60 : Int) = 0 →
      (target - product) % (P60 : Int) = 0) ∧
    ((target - product) % (P60 : Int) = 0 →
      ∃ part : Fin 3 → Int, (∀ d, 0 ≤ part d ∧ part d < (P60 : Int)) ∧
        (∀ d : Fin 3,
          ((finSum fun c => finSum fun j => A c j * digit20 (v c j) d.val) - part d) %
            (P60 : Int) = 0) ∧
        (target - (part 0 + 2 ^ 20 * part 1 + 2 ^ 40 * part 2)) % (P60 : Int) = 0) := by
  intro src v product
  have hvr : ∀ c j, 0 ≤ v c j ∧ v c j < 2 ^ 60 := by
    intro c j
    dsimp only [v]
    split
    · exact hx c _
    · exact hy c _
  -- the three digit sums recombine to the dot product with the selected values
  have hS : (finSum fun c => finSum fun j => A c j * digit20 (v c j) 0) +
      2 ^ 20 * (finSum fun c => finSum fun j => A c j * digit20 (v c j) 1) +
      2 ^ 40 * (finSum fun c => finSum fun j => A c j * digit20 (v c j) 2) =
      finSum fun c => finSum fun j => A c j * v c j := by
    rw [← finSum_mul_left_rec, ← finSum_mul_left_rec, ← finSum_add_rec, ← finSum_add_rec]
    apply congrArg; funext c
    rw [← finSum_mul_left_rec, ← finSum_mul_left_rec, ← finSum_add_rec, ← finSum_add_rec]
    apply congrArg; funext j
    have h := (digit20_spec (v c j) (hvr c j).1 (hvr c j).2).2.1
    generalize digit20 (v c j) 0 = d0 at h
    generalize digit20 (v c j) 1 = d1 at h
    generalize digit20 (v c j) 2 = d2 at h
    rw [← h]
    grind
  -- the selected values agree with the twisted product modulo `P60`
  have hV : (P60 : Int) ∣ product - finSum fun c => finSum fun j => A c j * v c j := by
    dsimp only [product]
    rw [← finSum_sub_rec]
    apply finSum_dvd_rec; intro c
    rw [← finSum_sub_rec]
    apply finSum_dvd_rec; intro j
    dsimp only [v]
    by_cases hji : j.val ≤ i.val
    · rw [ite_eq_left hji, ite_eq_left hji, Int.sub_self]; exact Int.dvd_zero _
    · have hsrc : (src j).val ≠ 0 := by
        show (8 + i.val - j.val) % 8 ≠ 0
        have := j.isLt
        omega
      rw [ite_eq_right hji, ite_eq_right hji, ← Int.mul_sub]
      exact Int.dvd_trans (Int.dvd_of_emod_eq_zero (hwrap c (src j) hsrc)) (Int.dvd_mul_left _ _)
  have hcore := digit_recombination_congr _ _ _ _ target hS
  constructor
  · intro part hdots himage
    have h1 := hcore.1 (part 0) (part 1) (part 2) (hdots 0) (hdots 1) (hdots 2) himage
    have h2 := Int.dvd_sub (Int.dvd_of_emod_eq_zero h1) hV
    have he : target - (finSum fun c => finSum fun j => A c j * v c j) -
        (product - finSum fun c => finSum fun j => A c j * v c j) = target - product := by
      omega
    rw [he] at h2
    exact Int.emod_eq_zero_of_dvd h2
  · intro h
    have h2 := Int.dvd_add (Int.dvd_of_emod_eq_zero h) hV
    have he : target - product + (product - finSum fun c => finSum fun j => A c j * v c j) =
        target - finSum fun c => finSum fun j => A c j * v c j := by
      omega
    rw [he] at h2
    exact ⟨fun d => (finSum fun c => finSum fun j => A c j * digit20 (v c j) d.val) % (P60 : Int),
      fun d => ⟨Int.emod_nonneg _ (by decide), Int.emod_lt_of_pos _ (by decide)⟩,
      fun d => sub_emod_self_emod _, hcore.2 (Int.emod_eq_zero_of_dvd h2)⟩

/-! ## 6. The norm check (`Kernel::square` and `norm` in `recursion.rs`)

`norm` reads the response and the error as two's complement words of 32 wires, checks each
against a bound that is a multiple of `2^k`, squares each with three 16 × 16 product links
and a signed correction, and carries the
running sum of squares in 72-wire unsigned words, sixteen coordinates per row. The
`norm-bound` row compares the last sum with `cap = 2 * (number of coordinates) * 2^(2k)`. -/

/-- Value of a little-endian word of wires: unsigned, or two's complement when `twos`. -/
def wordVal (twos : Bool) : List Int → Int
  | [] => 0
  | [b] => if twos then -b else b
  | b :: c :: rest => b + 2 * wordVal twos (c :: rest)

private theorem wordVal_cons (twos : Bool) (b : Int) (rest : List Int) (h : rest ≠ []) :
    wordVal twos (b :: rest) = b + 2 * wordVal twos rest := by
  cases rest with
  | nil => exact absurd rfl h
  | cons c r => rfl

private theorem wordVal_false_cons (b : Int) (rest : List Int) :
    wordVal false (b :: rest) = b + 2 * wordVal false rest := by
  cases rest with
  | nil => simp [wordVal]
  | cons c r => rfl

private theorem wordVal_map_mul (twos : Bool) (a : Int) (x : List Int) :
    wordVal twos (x.map fun c => a * c) = a * wordVal twos x := by
  induction x with
  | nil => simp [wordVal]
  | cons b rest ih =>
    cases rest with
    | nil => cases twos <;> simp [wordVal, Int.mul_neg]
    | cons c r =>
      rw [List.map_cons, wordVal_cons twos (a * b) _ (by simp), ih,
        wordVal_cons twos b (c :: r) (by simp)]
      grind

private theorem wordVal_append (twos : Bool) (l h : List Int) (hne : h ≠ []) :
    wordVal twos (l ++ h) = wordVal false l + 2 ^ l.length * wordVal twos h := by
  induction l with
  | nil => simp [wordVal]
  | cons b rest ih =>
    rw [List.cons_append, wordVal_cons twos b (rest ++ h) (by simp [hne]), ih,
      wordVal_false_cons, List.length_cons, Int.pow_succ]
    grind

/-- The form `Kernel::square` appends for a word of at most nine wires, at weight one, with
every AND wire equal to the product of its inputs: bit `j` with weight `4^j` and the AND of
bits `i < j` with weight `±2^(1+i+j)`, negative exactly when `j` is the sign bit. Written by
recursion on the lowest bit `b`: `b`, plus four times the word of the ANDs of `b` with the
higher bits, plus four times the form of the higher bits. -/
def squareBase (twos : Bool) : List Int → Int
  | [] => 0
  | [b] => b
  | b :: c :: rest =>
    b + 4 * wordVal twos ((c :: rest).map fun a => b * a) + 4 * squareBase twos (c :: rest)

/-- On bits the base form is the square of the word. -/
theorem squareBase_eq (twos : Bool) (x : List Int) (hx : ∀ b ∈ x, b = 0 ∨ b = 1) :
    squareBase twos x = wordVal twos x * wordVal twos x := by
  induction x with
  | nil => simp [squareBase, wordVal]
  | cons b rest ih =>
    have hb : b * b = b := by
      rcases hx b List.mem_cons_self with h | h <;> rw [h] <;> decide
    cases rest with
    | nil => cases twos <;> simp [squareBase, wordVal, Int.neg_mul_neg, hb]
    | cons c r =>
      have ih' := ih (fun a ha => hx a (List.mem_cons_of_mem _ ha))
      show b + 4 * wordVal twos ((c :: r).map fun a => b * a) + 4 * squareBase twos (c :: r) =
        (b + 2 * wordVal twos (c :: r)) * (b + 2 * wordVal twos (c :: r))
      rw [wordVal_map_mul, ih']
      grind

/-- The recursion of `Kernel::square(e, x, weight, twos)`. A word of at most nine wires gets
the base form. A longer word `l ++ h`, split at `m = len / 2`, gets a fresh word `sum` whose
value is constrained to `l + h`, and the three recursive calls of the Rust: `l` at weight
`weight - weight * 2^m`, `h` at weight `weight * 2^(2m) - weight * 2^m`, and `sum` at weight
`weight * 2^m`. `SquareForm weight twos x v` says that `v` is the value of the appended form. -/
inductive SquareForm : Int → Bool → List Int → Int → Prop
  | base (weight : Int) (twos : Bool) (x : List Int) (hlen : x.length ≤ 9) :
      SquareForm weight twos x (weight * squareBase twos x)
  | split (weight : Int) (twos : Bool) (l h sum : List Int) (vl vh vs : Int)
      (hlen : 9 < l.length + h.length) (hm : l.length = (l.length + h.length) / 2)
      (hsumBits : ∀ b ∈ sum, b = 0 ∨ b = 1)
      (hsum : wordVal twos sum = wordVal false l + wordVal twos h)
      (hl : SquareForm (weight - weight * 2 ^ l.length) false l vl)
      (hh : SquareForm (weight * 2 ^ (2 * l.length) - weight * 2 ^ l.length) twos h vh)
      (hs : SquareForm (weight * 2 ^ l.length) twos sum vs) :
      SquareForm weight twos (l ++ h) (vl + vh + vs)

/-- **`Kernel::square` appends `weight * x^2`.** For every form the recursion can produce on a
word of bits, with the AND wires equal to products and the `sum` words equal to `l + h`, the
value is `weight` times the square of the word, read as two's complement when `twos`. -/
theorem squareForm_value {weight : Int} {twos : Bool} {x : List Int} {v : Int}
    (hform : SquareForm weight twos x v) (hx : ∀ b ∈ x, b = 0 ∨ b = 1) :
    v = weight * (wordVal twos x * wordVal twos x) := by
  induction hform with
  | base weight twos x hlen => rw [squareBase_eq twos x hx]
  | split weight twos l h sum vl vh vs hlen hm hsumBits hsum hl hh hs ihl ihh ihs =>
    have hne : h ≠ [] := by
      intro he
      rw [he, List.length_nil] at hlen hm
      omega
    rw [ihl (fun b hb => hx b (List.mem_append_left _ hb)),
      ihh (fun b hb => hx b (List.mem_append_right _ hb)), ihs hsumBits, hsum,
      wordVal_append twos l h hne, Nat.two_mul, Int.pow_add]
    generalize (2 : Int) ^ l.length = P
    grind

/-- **`WireLink::Product` exactness over `ℤ`.** For bit widths `a_bits + b_bits ≤ 59`, an
unsigned `a_bits`-bit word `a ∈ [0, 2^a_bits)`, an unsigned `b_bits`-bit word
`b ∈ [0, 2^b_bits)`, and an unsigned `(a_bits + b_bits)`-bit word `p ∈ [0, 2^(a_bits + b_bits))`:
both `a * b` and `p` lie strictly below `2^59 < P60`, so `a * b ≡ p (mod P60)` is equivalent to
exact integer equality `a * b = p`. -/
theorem wireLinkProduct_exact (a_bits b_bits : Nat) (hw : a_bits + b_bits ≤ 59)
    (a b p : Int)
    (ha : 0 ≤ a ∧ a < 2 ^ a_bits) (hb : 0 ≤ b ∧ b < 2 ^ b_bits)
    (hp : 0 ≤ p ∧ p < 2 ^ (a_bits + b_bits)) :
    (0 ≤ a * b ∧ a * b < 2 ^ (a_bits + b_bits) ∧ (2 : Int) ^ (a_bits + b_bits) < (P60 : Int)) ∧
    ((a * b - p) % (P60 : Int) = 0 ↔ a * b = p) := by
  have hmul_nn : 0 ≤ a * b := Int.mul_nonneg ha.1 hb.1
  have hmul_lt : a * b < 2 ^ (a_bits + b_bits) := by
    rw [Int.pow_add]
    exact Int.lt_of_le_of_lt (Int.mul_le_mul_of_nonneg_right (Int.le_of_lt ha.2) hb.1)
      (Int.mul_lt_mul_of_pos_left hb.2 (Int.pow_pos (by decide)))
  have hpow_lt : (2 : Int) ^ (a_bits + b_bits) < (P60 : Int) := by
    have hnat : 2 ^ (a_bits + b_bits) ≤ 2 ^ 59 := Nat.pow_le_pow_right (by decide) hw
    have h59 : 2 ^ 59 < P60 := by decide
    have hlt : 2 ^ (a_bits + b_bits) < P60 := Nat.lt_of_le_of_lt hnat h59
    rw [← natCast_two_pow]
    exact Int.ofNat_lt.mpr hlt
  refine ⟨⟨hmul_nn, hmul_lt, hpow_lt⟩, ?_⟩
  constructor
  · intro hmod
    have hlt : (a * b - p).natAbs < (P60 : Int).natAbs := by
      rw [Int.natAbs_natCast]
      have hP : (0 : Int) < (P60 : Int) := by decide
      omega
    have hz : a * b - p = 0 :=
      Int.eq_zero_of_dvd_of_natAbs_lt_natAbs (Int.dvd_of_emod_eq_zero hmod) hlt
    omega
  · intro heq
    rw [heq, Int.sub_self]
    rfl

/-- **Single `WireLink::Product` squaring (`w ≤ 29`, `w + w ≤ 58 ≤ 59`, zero `AND` gates).**
1. Unsigned `w`-bit word `x ∈ [0, 2^w)`: one `WireLink::Product` gives exact `p = x^2` over `ℤ`.
2. Signed two's complement `w`-bit word (`1 ≤ w ≤ 29`, `FitsSigned w x`): shifting
   `y = x + 2^(w - 1) ∈ [0, 2^w)` and taking one `WireLink::Product` `p ≡ y * y (mod P60)`
   gives exact `p - 2^w * x - 2^(2 * w - 2) = x * x` over `ℤ`, with completeness.
3. Magnitude decomposition (`|x| < 2^29`): for sign bit `s ∈ {0, 1}` and unsigned 29-bit
   magnitude `mag ∈ [0, 2^29)` with `mag - x = 2 * (s * mag)`, one `29 × 29 → 58`
   `WireLink::Product` `p ≡ mag * mag (mod P60)` gives exact `p = x * x` over `ℤ`, with
   completeness. -/
theorem wireLink_square_single_sound_complete :
    (∀ (w : Nat), w ≤ 29 → ∀ (x p : Int),
      0 ≤ x ∧ x < 2 ^ w → 0 ≤ p ∧ p < 2 ^ (w + w) →
      ((x * x - p) % (P60 : Int) = 0 ↔ p = x * x)) ∧
    (∀ (w : Nat), 1 ≤ w → w ≤ 29 → ∀ (x : Int), FitsSigned w x →
      (∀ (y p : Int), 0 ≤ y ∧ y < 2 ^ w → 0 ≤ p ∧ p < 2 ^ (w + w) →
        y - x - 2 ^ (w - 1) = 0 → (y * y - p) % (P60 : Int) = 0 →
        p - 2 ^ w * x - 2 ^ (2 * w - 2) = x * x) ∧
      (∃ (y p : Int), (0 ≤ y ∧ y < 2 ^ w) ∧ (0 ≤ p ∧ p < 2 ^ (w + w)) ∧
        y - x - 2 ^ (w - 1) = 0 ∧ (y * y - p) % (P60 : Int) = 0 ∧
        p - 2 ^ w * x - 2 ^ (2 * w - 2) = x * x)) ∧
    (∀ (x : Int), x.natAbs < 2 ^ 29 →
      (∀ (s mag p : Int), (s = 0 ∨ s = 1) → 0 ≤ mag ∧ mag < 2 ^ 29 → 0 ≤ p ∧ p < 2 ^ 58 →
        mag - x = 2 * (s * mag) → (mag * mag - p) % (P60 : Int) = 0 →
        p = x * x) ∧
      (∃ (s mag p : Int), (s = 0 ∨ s = 1) ∧ (0 ≤ mag ∧ mag < 2 ^ 29) ∧ (0 ≤ p ∧ p < 2 ^ 58) ∧
        mag - x = 2 * (s * mag) ∧ (mag * mag - p) % (P60 : Int) = 0 ∧ p = x * x)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro w hw x p hx hp
    have hex := (wireLinkProduct_exact w w (by omega) x x p hx hx hp).2
    constructor
    · intro h; exact (hex.mp h).symm
    · intro h; exact hex.mpr h.symm
  · intro w hw1 hw29 x hfit
    have hpow_w : (2 : Int) ^ w = 2 * 2 ^ (w - 1) := by
      have hw' : w = (w - 1) + 1 := by omega
      conv => lhs; rw [hw', Int.pow_succ]
      omega
    have hpow_2w : (2 : Int) ^ (2 * w - 2) = 2 ^ (w - 1) * 2 ^ (w - 1) := by
      have he : 2 * w - 2 = (w - 1) + (w - 1) := by omega
      rw [he, Int.pow_add]
    have hfit' : -(2 : Int) ^ (w - 1) ≤ x ∧ x < 2 ^ (w - 1) := hfit
    have hsound : ∀ (y p : Int), 0 ≤ y ∧ y < 2 ^ w → 0 ≤ p ∧ p < 2 ^ (w + w) →
        y - x - 2 ^ (w - 1) = 0 → (y * y - p) % (P60 : Int) = 0 →
        p - 2 ^ w * x - 2 ^ (2 * w - 2) = x * x := by
      intro y p hy hp hyx hmod
      have hp_eq : y * y = p := (wireLinkProduct_exact w w (by omega) y y p hy hy hp).2.mp hmod
      rw [← hp_eq, hpow_w, hpow_2w]
      generalize (2 : Int) ^ (w - 1) = S at hyx ⊢
      grind
    refine ⟨hsound, ?_⟩
    let y : Int := x + 2 ^ (w - 1)
    have hy : 0 ≤ y ∧ y < 2 ^ w := by dsimp only [y]; rw [hpow_w]; omega
    have hpy : 0 ≤ y * y ∧ y * y < 2 ^ (w + w) :=
      let h0 := (wireLinkProduct_exact w w (by omega) y y 0 hy hy ⟨Int.le_refl 0, Int.pow_pos (by decide)⟩).1
      ⟨h0.1, h0.2.1⟩
    refine ⟨y, y * y, hy, hpy, by dsimp only [y]; omega, by rw [Int.sub_self]; rfl, ?_⟩
    exact hsound y (y * y) hy hpy (by dsimp only [y]; omega) (by rw [Int.sub_self]; rfl)
  · intro x hx
    have hsound : ∀ (s mag p : Int), (s = 0 ∨ s = 1) → 0 ≤ mag ∧ mag < 2 ^ 29 →
        0 ≤ p ∧ p < 2 ^ 58 → mag - x = 2 * (s * mag) → (mag * mag - p) % (P60 : Int) = 0 →
        p = x * x := by
      intro s mag p hs hmag hp hrel hmod
      have hp_eq : mag * mag = p :=
        (wireLinkProduct_exact 29 29 (by decide) mag mag p hmag hmag hp).2.mp hmod
      rw [← hp_eq]
      rcases hs with rfl | rfl
      · have : mag = x := by omega
        rw [this]
      · have : mag = -x := by omega
        rw [this, Int.neg_mul_neg]
    refine ⟨hsound, ?_⟩
    let s : Int := if x < 0 then 1 else 0
    let mag : Int := (x.natAbs : Int)
    have hs : s = 0 ∨ s = 1 := by
      dsimp only [s]; split
      · exact Or.inr rfl
      · exact Or.inl rfl
    have hmag : 0 ≤ mag ∧ mag < 2 ^ 29 := by
      dsimp only [mag]
      rw [← natCast_two_pow]
      exact ⟨Int.natCast_nonneg _, Int.ofNat_lt.mpr hx⟩
    have hrel : mag - x = 2 * (s * mag) := by
      dsimp only [s, mag]
      split
      · omega
      · omega
    have hpm : 0 ≤ mag * mag ∧ mag * mag < 2 ^ 58 :=
      let h0 := (wireLinkProduct_exact 29 29 (by decide) mag mag 0 hmag hmag
        ⟨Int.le_refl 0, Int.pow_pos (by decide)⟩).1
      ⟨h0.1, h0.2.1⟩
    refine ⟨s, mag, mag * mag, hs, hmag, hpm, hrel, by rw [Int.sub_self]; rfl, ?_⟩
    exact hsound s mag (mag * mag) hs hmag hpm hrel (by rw [Int.sub_self]; rfl)

/-- **Two-limb unsigned `WireLink::Product` squaring (`m, h_bits ≤ 29`, `3` products, zero `AND`
gates).** Covers unsigned words up to 58 bits (in particular the 38-bit unsigned `limit` of
`challenge-operator` at `m = 19, h_bits = 19`). -/
theorem wireLink_square_two_limb_unsigned_sound_complete (m h_bits : Nat)
    (hm : m ≤ 29) (hh : h_bits ≤ 29) :
    (∀ (l h p_ll p_lh p_hh : Int),
      (0 ≤ l ∧ l < 2 ^ m) → (0 ≤ h ∧ h < 2 ^ h_bits) →
      (0 ≤ p_ll ∧ p_ll < 2 ^ (m + m)) →
      (0 ≤ p_lh ∧ p_lh < 2 ^ (m + h_bits)) →
      (0 ≤ p_hh ∧ p_hh < 2 ^ (h_bits + h_bits)) →
      (l * l - p_ll) % (P60 : Int) = 0 →
      (l * h - p_lh) % (P60 : Int) = 0 →
      (h * h - p_hh) % (P60 : Int) = 0 →
      p_ll + 2 ^ (m + 1) * p_lh + 2 ^ (2 * m) * p_hh = (l + 2 ^ m * h) * (l + 2 ^ m * h)) ∧
    (∀ (x : Int), 0 ≤ x ∧ x < 2 ^ (m + h_bits) →
      ∃ (l h p_ll p_lh p_hh : Int),
        (0 ≤ l ∧ l < 2 ^ m) ∧ (0 ≤ h ∧ h < 2 ^ h_bits) ∧
        l + 2 ^ m * h = x ∧
        (0 ≤ p_ll ∧ p_ll < 2 ^ (m + m)) ∧
        (0 ≤ p_lh ∧ p_lh < 2 ^ (m + h_bits)) ∧
        (0 ≤ p_hh ∧ p_hh < 2 ^ (h_bits + h_bits)) ∧
        (l * l - p_ll) % (P60 : Int) = 0 ∧
        (l * h - p_lh) % (P60 : Int) = 0 ∧
        (h * h - p_hh) % (P60 : Int) = 0 ∧
        p_ll + 2 ^ (m + 1) * p_lh + 2 ^ (2 * m) * p_hh = x * x) := by
  have hsound : ∀ (l h p_ll p_lh p_hh : Int),
      (0 ≤ l ∧ l < 2 ^ m) → (0 ≤ h ∧ h < 2 ^ h_bits) →
      (0 ≤ p_ll ∧ p_ll < 2 ^ (m + m)) →
      (0 ≤ p_lh ∧ p_lh < 2 ^ (m + h_bits)) →
      (0 ≤ p_hh ∧ p_hh < 2 ^ (h_bits + h_bits)) →
      (l * l - p_ll) % (P60 : Int) = 0 →
      (l * h - p_lh) % (P60 : Int) = 0 →
      (h * h - p_hh) % (P60 : Int) = 0 →
      p_ll + 2 ^ (m + 1) * p_lh + 2 ^ (2 * m) * p_hh = (l + 2 ^ m * h) * (l + 2 ^ m * h) := by
    intro l h p_ll p_lh p_hh hl hhr hpll hplh hphh ell elh ehh
    have h1 : l * l = p_ll := (wireLinkProduct_exact m m (by omega) l l p_ll hl hl hpll).2.mp ell
    have h2 : l * h = p_lh := (wireLinkProduct_exact m h_bits (by omega) l h p_lh hl hhr hplh).2.mp elh
    have h3 : h * h = p_hh := (wireLinkProduct_exact h_bits h_bits (by omega) h h p_hh hhr hhr hphh).2.mp ehh
    rw [← h1, ← h2, ← h3, Int.pow_succ, Nat.two_mul, Int.pow_add]
    generalize (2 : Int) ^ m = P
    grind
  refine ⟨hsound, ?_⟩
  intro x hx
  have hpm : (0 : Int) < 2 ^ m := Int.pow_pos (by decide)
  let l : Int := x % 2 ^ m
  let h : Int := x / 2 ^ m
  have hl : 0 ≤ l ∧ l < 2 ^ m :=
    ⟨Int.emod_nonneg x (Int.ne_of_gt hpm), Int.emod_lt_of_pos x hpm⟩
  have hdecomp : l + 2 ^ m * h = x := Int.emod_add_mul_ediv x (2 ^ m)
  have hhr : 0 ≤ h ∧ h < 2 ^ h_bits := by
    have hnn : 0 ≤ h := Int.ediv_nonneg hx.1 (Int.le_of_lt hpm)
    have hlt : h < 2 ^ h_bits := by
      apply Classical.byContradiction
      intro hcon
      have hge : 2 ^ h_bits ≤ h := by omega
      have hmul := Int.mul_le_mul_of_nonneg_left hge (Int.le_of_lt hpm)
      rw [← Int.pow_add] at hmul
      omega
    exact ⟨hnn, hlt⟩
  have hpll : 0 ≤ l * l ∧ l * l < 2 ^ (m + m) :=
    let h0 := (wireLinkProduct_exact m m (by omega) l l 0 hl hl
      ⟨Int.le_refl 0, Int.pow_pos (by decide)⟩).1
    ⟨h0.1, h0.2.1⟩
  have hplh : 0 ≤ l * h ∧ l * h < 2 ^ (m + h_bits) :=
    let h0 := (wireLinkProduct_exact m h_bits (by omega) l h 0 hl hhr
      ⟨Int.le_refl 0, Int.pow_pos (by decide)⟩).1
    ⟨h0.1, h0.2.1⟩
  have hphh : 0 ≤ h * h ∧ h * h < 2 ^ (h_bits + h_bits) :=
    let h0 := (wireLinkProduct_exact h_bits h_bits (by omega) h h 0 hhr hhr
      ⟨Int.le_refl 0, Int.pow_pos (by decide)⟩).1
    ⟨h0.1, h0.2.1⟩
  refine ⟨l, h, l * l, l * h, h * h, hl, hhr, hdecomp, hpll, hplh, hphh,
    by rw [Int.sub_self]; rfl, by rw [Int.sub_self]; rfl, by rw [Int.sub_self]; rfl, ?_⟩
  rw [← hdecomp]
  exact hsound l h (l * l) (l * h) (h * h) hl hhr hpll hplh hphh
    (by rw [Int.sub_self]; rfl) (by rw [Int.sub_self]; rfl) (by rw [Int.sub_self]; rfl)

/-- **Two-limb signed two's complement `WireLink::Product` squaring (`1 ≤ h_bits ≤ 29`,
`m ≤ 29`, `W = m + h_bits`, `3` products, zero `AND` gates).**
Writing `x = l + 2^m * h` with unsigned `l ∈ [0, 2^m)` and two's complement `h` of `h_bits`
bits, shifting the high limb to unsigned `h' = h + 2^(h_bits - 1) ∈ [0, 2^h_bits)` makes
`l + 2^m * h' = x + 2^(W - 1)`. Three `WireLink::Product`s `l*l`, `l*h'`, `h'*h'` then give
exact `x^2 = p_ll + 2^(m+1) p_lh + 2^(2m) p_hh - 2^W x - 2^(2W-2)` over `ℤ`.
Covers full signed 32-bit `i32` in `norm` (`m = 16, h_bits = 16`) and 43-bit signed `v` in
`challenge-operator` (`m = 21, h_bits = 22`). -/
theorem wireLink_square_two_limb_signed_sound_complete (m h_bits : Nat)
    (hh1 : 1 ≤ h_bits) (hm : m ≤ 29) (hh : h_bits ≤ 29) :
    let W := m + h_bits
    (∀ (l h h' p_ll p_lh p_hh : Int),
      (0 ≤ l ∧ l < 2 ^ m) → (0 ≤ h' ∧ h' < 2 ^ h_bits) →
      h' - h - 2 ^ (h_bits - 1) = 0 →
      (0 ≤ p_ll ∧ p_ll < 2 ^ (m + m)) →
      (0 ≤ p_lh ∧ p_lh < 2 ^ (m + h_bits)) →
      (0 ≤ p_hh ∧ p_hh < 2 ^ (h_bits + h_bits)) →
      (l * l - p_ll) % (P60 : Int) = 0 →
      (l * h' - p_lh) % (P60 : Int) = 0 →
      (h' * h' - p_hh) % (P60 : Int) = 0 →
      let x := l + 2 ^ m * h
      p_ll + 2 ^ (m + 1) * p_lh + 2 ^ (2 * m) * p_hh - 2 ^ W * x - 2 ^ (2 * W - 2) = x * x) ∧
    (∀ (x : Int), FitsSigned W x →
      ∃ (l h h' p_ll p_lh p_hh : Int),
        (0 ≤ l ∧ l < 2 ^ m) ∧ FitsSigned h_bits h ∧ (0 ≤ h' ∧ h' < 2 ^ h_bits) ∧
        l + 2 ^ m * h = x ∧ h' - h - 2 ^ (h_bits - 1) = 0 ∧
        (0 ≤ p_ll ∧ p_ll < 2 ^ (m + m)) ∧
        (0 ≤ p_lh ∧ p_lh < 2 ^ (m + h_bits)) ∧
        (0 ≤ p_hh ∧ p_hh < 2 ^ (h_bits + h_bits)) ∧
        (l * l - p_ll) % (P60 : Int) = 0 ∧
        (l * h' - p_lh) % (P60 : Int) = 0 ∧
        (h' * h' - p_hh) % (P60 : Int) = 0 ∧
        p_ll + 2 ^ (m + 1) * p_lh + 2 ^ (2 * m) * p_hh - 2 ^ W * x - 2 ^ (2 * W - 2) = x * x) := by
  intro W
  have huns := wireLink_square_two_limb_unsigned_sound_complete m h_bits hm hh
  have hpow_shift : (2 : Int) ^ m * 2 ^ (h_bits - 1) = 2 ^ (W - 1) := by
    rw [← Int.pow_add]; congr 1; omega
  have hpow_W : (2 : Int) ^ W = 2 * 2 ^ (W - 1) := by
    have hW : W = (W - 1) + 1 := by omega
    conv => lhs; rw [hW, Int.pow_succ]
    omega
  have hpow_2W : (2 : Int) ^ (2 * W - 2) = 2 ^ (W - 1) * 2 ^ (W - 1) := by
    have h2W : 2 * W - 2 = (W - 1) + (W - 1) := by omega
    rw [h2W, Int.pow_add]
  have hsound : ∀ (l h h' p_ll p_lh p_hh : Int),
      (0 ≤ l ∧ l < 2 ^ m) → (0 ≤ h' ∧ h' < 2 ^ h_bits) →
      h' - h - 2 ^ (h_bits - 1) = 0 →
      (0 ≤ p_ll ∧ p_ll < 2 ^ (m + m)) →
      (0 ≤ p_lh ∧ p_lh < 2 ^ (m + h_bits)) →
      (0 ≤ p_hh ∧ p_hh < 2 ^ (h_bits + h_bits)) →
      (l * l - p_ll) % (P60 : Int) = 0 →
      (l * h' - p_lh) % (P60 : Int) = 0 →
      (h' * h' - p_hh) % (P60 : Int) = 0 →
      let x := l + 2 ^ m * h
      p_ll + 2 ^ (m + 1) * p_lh + 2 ^ (2 * m) * p_hh - 2 ^ W * x - 2 ^ (2 * W - 2) = x * x := by
    intro l h h' p_ll p_lh p_hh hl hh' hshift hpll hplh hphh ell elh ehh x
    have hsq := huns.1 l h' p_ll p_lh p_hh hl hh' hpll hplh hphh ell elh ehh
    have hy : l + 2 ^ m * h' = x + 2 ^ (W - 1) := by
      dsimp only [x]
      have hh'eq : h' = h + 2 ^ (h_bits - 1) := by omega
      rw [hh'eq, Int.mul_add, hpow_shift]
      omega
    rw [hsq, hy, hpow_W, hpow_2W]
    generalize (2 : Int) ^ (W - 1) = S
    grind
  refine ⟨hsound, ?_⟩
  intro x hfit
  have hfit' : -(2 : Int) ^ (W - 1) ≤ x ∧ x < 2 ^ (W - 1) := hfit
  have hy_range : 0 ≤ x + 2 ^ (W - 1) ∧ x + 2 ^ (W - 1) < 2 ^ (m + h_bits) := by
    change 0 ≤ x + 2 ^ (W - 1) ∧ x + 2 ^ (W - 1) < 2 ^ W
    rw [hpow_W]; omega
  obtain ⟨l, h', p_ll, p_lh, p_hh, hl, hh', hdecomp, hpll, hplh, hphh, ell, elh, ehh, _⟩ :=
    huns.2 (x + 2 ^ (W - 1)) hy_range
  let h : Int := h' - 2 ^ (h_bits - 1)
  have hh_pow : (2 : Int) ^ h_bits = 2 * 2 ^ (h_bits - 1) := by
    have he : h_bits = (h_bits - 1) + 1 := by omega
    conv => lhs; rw [he, Int.pow_succ]
    omega
  have hh_fit : FitsSigned h_bits h := by
    unfold FitsSigned; dsimp only [h]; omega
  have hx_eq : l + 2 ^ m * h = x := by
    dsimp only [h]
    rw [Int.mul_sub, hpow_shift]
    omega
  have hshift : h' - h - 2 ^ (h_bits - 1) = 0 := by dsimp only [h]; omega
  refine ⟨l, h, h', p_ll, p_lh, p_hh, hl, hh_fit, hh', hx_eq, hshift,
    hpll, hplh, hphh, ell, elh, ehh, ?_⟩
  have hs := hsound l h h' p_ll p_lh p_hh hl hh' hshift hpll hplh hphh ell elh ehh
  simpa only [hx_eq] using hs

/-- **Full signed 32-bit (`i32`) squaring via `3` `16 × 16 → 32`-bit `WireLink::Product`s**
(`norm` in `crates/spliff-apps/src/recursion.rs`, zero `AND` gates). Covers every two's
complement 32-bit coordinate `x ∈ [-2^31, 2^31)` (both response `|z| ≤ 12 * 2^26 < 2^30` and
error `|err| ≤ 56 * 2^25 < 2^31`). -/
theorem wireLink_square_i32_sound_complete :
    (∀ (l h h' p_ll p_lh p_hh : Int),
      (0 ≤ l ∧ l < 2 ^ 16) → (0 ≤ h' ∧ h' < 2 ^ 16) →
      h' - h - 2 ^ 15 = 0 →
      (0 ≤ p_ll ∧ p_ll < 2 ^ 32) → (0 ≤ p_lh ∧ p_lh < 2 ^ 32) → (0 ≤ p_hh ∧ p_hh < 2 ^ 32) →
      (l * l - p_ll) % (P60 : Int) = 0 →
      (l * h' - p_lh) % (P60 : Int) = 0 →
      (h' * h' - p_hh) % (P60 : Int) = 0 →
      let x := l + 2 ^ 16 * h
      p_ll + 2 ^ 17 * p_lh + 2 ^ 32 * p_hh - 2 ^ 32 * x - 2 ^ 62 = x * x) ∧
    (∀ (x : Int), FitsSigned 32 x →
      ∃ (l h h' p_ll p_lh p_hh : Int),
        (0 ≤ l ∧ l < 2 ^ 16) ∧ FitsSigned 16 h ∧ (0 ≤ h' ∧ h' < 2 ^ 16) ∧
        l + 2 ^ 16 * h = x ∧ h' - h - 2 ^ 15 = 0 ∧
        (0 ≤ p_ll ∧ p_ll < 2 ^ 32) ∧ (0 ≤ p_lh ∧ p_lh < 2 ^ 32) ∧ (0 ≤ p_hh ∧ p_hh < 2 ^ 32) ∧
        (l * l - p_ll) % (P60 : Int) = 0 ∧
        (l * h' - p_lh) % (P60 : Int) = 0 ∧
        (h' * h' - p_hh) % (P60 : Int) = 0 ∧
        p_ll + 2 ^ 17 * p_lh + 2 ^ 32 * p_hh - 2 ^ 32 * x - 2 ^ 62 = x * x) :=
  wireLink_square_two_limb_signed_sound_complete 16 16 (by decide) (by decide) (by decide)

/-- In `signed_input32` the new high bit and the sign sum to one. The other
31 bits are shared. The unsigned word therefore has the required bias. -/
theorem norm_sign_bias (lo sign top : Int) (h : top + sign = 1) :
    lo + 2^31 * top = (lo - 2^31 * sign) + 2^31 := by omega

/-- The correction in `Kernel::square` expressed using the biased word
is the same one as in `wireLink_square_two_limb_signed_sound_complete`. -/
theorem biased_square_correction (w : Nat) (hw : w = 32 ∨ w = 43)
    (x u : Int) (hu : u = x + 2^(w-1)) :
    -(2^w * u) + 2^(2*w-2) = -(2^w * x) - 2^(2*w-2) := by
  rcases hw with rfl | rfl <;> omega

/-- The two range rows of `norm` for one coordinate `x = lo + 2^k * hi`, with `lo` the low
`k < 32` wires and `bound` a 6-wire word. The rows `bound + hi = s1` (7-wire slack) and
`32 * bound - 32 * hi - popcount(lo) = s2` (12-wire slack) hold for some slacks if and only if
`-2^k * bound ≤ x ≤ 2^k * bound`. -/
theorem norm_range_check (k : Nat) (hk : k < 32) (lo : Fin k → Int)
    (hlo : ∀ l, lo l = 0 ∨ lo l = 1) (hi bound : Int) (hb0 : 0 ≤ bound) (hb : bound < 64) :
    ((∃ s1 s2 : Int, 0 ≤ s1 ∧ s1 < 2 ^ 7 ∧ 0 ≤ s2 ∧ s2 < 2 ^ 12 ∧
        bound + hi - s1 = 0 ∧ 32 * bound - 32 * hi - finSum lo - s2 = 0) ↔
      (-(2 ^ k * bound) ≤ bitsVal k lo + 2 ^ k * hi ∧
        bitsVal k lo + 2 ^ k * hi ≤ 2 ^ k * bound)) := by
  have hpop : 0 ≤ finSum lo ∧ finSum lo ≤ (k : Int) ∧
      (finSum lo = 0 ↔ bitsVal k lo = 0) := by
    clear hk
    unfold bitsVal
    induction k with
    | zero => simp [finSum]
    | succ n ih =>
      rw [finSum, finSum]
      dsimp only
      have hprev := ih (fun l => lo ⟨l.val, Nat.lt_succ_of_lt l.isLt⟩) (fun l => hlo _)
      have hrange := bitsVal_range n (fun l => lo ⟨l.val, Nat.lt_succ_of_lt l.isLt⟩)
        (fun l => hlo _)
      unfold bitsVal at hrange
      dsimp only at hrange
      have hpow : (0 : Int) < 2 ^ n := Int.pow_pos (by decide)
      rcases hlo ⟨n, Nat.lt_succ_self n⟩ with h0 | h1
      · rw [h0, Int.mul_zero]; omega
      · rw [h1, Int.mul_one]; omega
  obtain ⟨hp0, hpk, hpz⟩ := hpop
  obtain ⟨hv0, hvlt⟩ := bitsVal_range k lo hlo
  have hP : (0 : Int) < 2 ^ k := Int.pow_pos (by decide)
  have h7 : (2 : Int) ^ 7 = 128 := by decide
  have h12 : (2 : Int) ^ 12 = 4096 := by decide
  rw [h7, h12]
  generalize (2 : Int) ^ k = P at *
  generalize bitsVal k lo = v at *
  generalize finSum lo = pop at *
  constructor
  · rintro ⟨s1, s2, h1, _, h3, _, e1, e2⟩
    have hge : 0 ≤ hi + bound := by omega
    have m1 := Int.mul_nonneg (Int.le_of_lt hP) hge
    rw [Int.mul_add] at m1
    refine ⟨by omega, ?_⟩
    by_cases heq : hi = bound
    · subst heq
      have hz : pop = 0 := by omega
      have := hpz.mp hz
      omega
    · have hgap : 1 ≤ bound - hi := by omega
      have m2 := Int.mul_le_mul_of_nonneg_left hgap (Int.le_of_lt hP)
      rw [Int.mul_sub, Int.mul_one] at m2
      omega
  · rintro ⟨hlow, hup⟩
    have hge : 0 ≤ hi + bound := by
      apply Classical.byContradiction
      intro hcon
      have hneg : hi + bound ≤ -1 := by omega
      have m := Int.mul_le_mul_of_nonneg_left hneg (Int.le_of_lt hP)
      rw [Int.mul_add, Int.mul_neg, Int.mul_one] at m
      omega
    have hle : hi ≤ bound := by
      apply Classical.byContradiction
      intro hcon
      have hneg : bound - hi ≤ -1 := by omega
      have m := Int.mul_le_mul_of_nonneg_left hneg (Int.le_of_lt hP)
      rw [Int.mul_sub, Int.mul_neg, Int.mul_one] at m
      omega
    refine ⟨bound + hi, 32 * bound - 32 * hi - pop, by omega, by omega, ?_, by omega,
      by omega, by omega⟩
    by_cases heq : hi = bound
    · subst heq
      have hz : v = 0 := by omega
      have := hpz.mpr hz
      omega
    · omega

private theorem sumR_sq_nonneg_rec (n : Nat) (f : Nat → Int) : 0 ≤ sumR n (fun i => f i * f i) := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ n ih => rw [sumR]; exact Int.add_nonneg ih (mul_self_nonneg _)

/-- **The running sum and the cap of `norm`.** `x i` are the coordinate values and `blocks`
the number of 16-coordinate rows. Accumulators `acc t` that are 72-wire unsigned words, start
at zero and satisfy `acc t + ∑ (16 squares) - acc (t + 1) = 0`, with a 72-wire slack
`cap - acc blocks`, exist if and only if `∑ x_i^2 ≤ cap`. -/
theorem norm_chain_sound_complete (blocks : Nat) (x : Nat → Int) (cap : Nat)
    (hcap : cap < 2 ^ 72) :
    (∃ acc : Nat → Int, acc 0 = 0 ∧
        (∀ t, t ≤ blocks → 0 ≤ acc t ∧ acc t < 2 ^ 72) ∧
        (∀ t, t < blocks →
          acc t + sumR 16 (fun j => x (16 * t + j) * x (16 * t + j)) - acc (t + 1) = 0) ∧
        ∃ slack : Int, 0 ≤ slack ∧ slack < 2 ^ 72 ∧ (cap : Int) - acc blocks - slack = 0) ↔
      sumR (16 * blocks) (fun i => x i * x i) ≤ (cap : Int) := by
  have hstep : ∀ t, sumR (16 * (t + 1)) (fun i => x i * x i) =
      sumR (16 * t) (fun i => x i * x i) +
        sumR 16 (fun j => x (16 * t + j) * x (16 * t + j)) := by
    intro t
    rw [Nat.mul_succ, Split.sum_more]
  have hcapI : (cap : Int) < 2 ^ 72 := by
    rw [← natCast_two_pow]; omega
  constructor
  · rintro ⟨acc, h0, _, hrows, slack, hs0, _, hs⟩
    have hacc : ∀ t, t ≤ blocks → acc t = sumR (16 * t) (fun i => x i * x i) := by
      intro t
      induction t with
      | zero => intro _; rw [h0]; rfl
      | succ t ih =>
        intro ht
        have hrow := hrows t (by omega)
        rw [hstep, ← ih (by omega)]
        omega
    rw [← hacc blocks (Nat.le_refl _)]
    omega
  · intro hle
    have hmono : ∀ t, t ≤ blocks →
        sumR (16 * t) (fun i => x i * x i) ≤ sumR (16 * blocks) (fun i => x i * x i) := by
      intro t ht
      have hsplit : 16 * blocks = 16 * t + 16 * (blocks - t) := by omega
      rw [hsplit, Split.sum_more]
      have := sumR_sq_nonneg_rec (16 * (blocks - t)) (fun j => x (16 * t + j))
      omega
    refine ⟨fun t => sumR (16 * t) (fun i => x i * x i), rfl, fun t ht => ?_, fun t _ => ?_,
      (cap : Int) - sumR (16 * blocks) (fun i => x i * x i), by omega, ?_, ?_⟩
    · have h1 := sumR_sq_nonneg_rec (16 * t) x
      have h2 := hmono t ht
      dsimp only
      omega
    · dsimp only
      rw [hstep]
      omega
    · have h1 := sumR_sq_nonneg_rec (16 * blocks) x
      omega
    · dsimp only
      omega

/-- At the sizes of `norm` the cap fits the 72-wire slack: `cap = 2 * N * 2^(2k)` with a Rice
parameter `k ≤ 26` and fewer than `2^19` coordinates. -/
theorem norm_cap_fits (N k : Nat) (hk : k ≤ 26) (hN : N < 2 ^ 19) :
    2 * N * 2 ^ (2 * k) < 2 ^ 72 := by
  have h1 : 2 ^ (2 * k) ≤ 2 ^ 52 := Nat.pow_le_pow_right (by decide) (by omega)
  have h2 : 2 * N * 2 ^ (2 * k) ≤ 2 * N * 2 ^ 52 := Nat.mul_le_mul_left _ h1
  have h3 : 2 * N * 2 ^ 52 < 2 ^ 72 := by
    have h52 : 2 ^ 52 = 4503599627370496 := by decide
    have h72 : 2 ^ 72 = 4722366482869645213696 := by decide
    have h19 : 2 ^ 19 = 524288 := by decide
    rw [h52, h72]; rw [h19] at hN; omega
  exact Nat.lt_of_le_of_lt h2 h3

/-- Three 16-bit product links in the signed 32-bit branch of `Kernel::square`. -/
def Square32 (x v : Int) : Prop :=
  ∃ l h u ll lu uu : Int,
    (0 ≤ l ∧ l < 2^16) ∧ FitsSigned 16 h ∧ (0 ≤ u ∧ u < 2^16) ∧
    l + 2^16*h = x ∧ u - h - 2^15 = 0 ∧
    (0 ≤ ll ∧ ll < 2^32) ∧ (0 ≤ lu ∧ lu < 2^32) ∧ (0 ≤ uu ∧ uu < 2^32) ∧
    (l*l - ll) % (P60 : Int) = 0 ∧ (l*u - lu) % (P60 : Int) = 0 ∧
    (u*u - uu) % (P60 : Int) = 0 ∧
    ll + 2^17*lu + 2^32*uu - 2^32*x - 2^62 = v

/-- Substituting the product links into every block of the 72-bit norm
accumulator preserves acceptance in both directions, including the final slack. -/
theorem wireLink_norm_iff (blocks k : Nat) (x : Nat → Int) (hk : k ≤ 26)
    (hn : 16 * blocks < 2^19) (hx : ∀ i, i < 16*blocks → FitsSigned 32 (x i)) :
    let cap := 2 * (16 * blocks) * 2^(2*k)
    (∃ v acc : Nat → Int, (∀ i, i < 16*blocks → Square32 (x i) (v i)) ∧
      acc 0 = 0 ∧ (∀ t, t ≤ blocks → 0 ≤ acc t ∧ acc t < 2^72) ∧
      (∀ t, t < blocks → acc t + sumR 16 (fun j => v (16*t+j)) - acc (t+1) = 0) ∧
      ∃ slack : Int, 0 ≤ slack ∧ slack < 2^72 ∧ (cap : Int) - acc blocks - slack = 0) ↔
      sumR (16*blocks) (fun i => x i * x i) ≤ (cap : Int) := by
  intro cap
  rw [← norm_chain_sound_complete blocks x cap (norm_cap_fits _ _ hk hn)]
  constructor
  · rintro ⟨v, acc, links, start, fits, rows, slack⟩
    refine ⟨acc, start, fits, ?_, slack⟩
    intro t ht
    have eq : sumR 16 (fun j => v (16*t+j)) =
        sumR 16 (fun j => x (16*t+j) * x (16*t+j)) := by
      apply PositiveConeGram.Extraction.sumR_congr_ext
      intro j hj
      obtain ⟨l, h, u, ll, lu, uu, hl, _, hu, split, shift, hll, hlu, huu, a, b, c, out⟩ :=
        links (16*t+j) (by omega)
      rw [← out, ← split]
      exact wireLink_square_i32_sound_complete.1 l h u ll lu uu hl hu shift hll hlu huu a b c
    rw [← eq]
    exact rows t ht
  · rintro ⟨acc, rest⟩
    exact ⟨fun i => x i * x i, acc, fun i hi => wireLink_square_i32_sound_complete.2 _ (hx i hi), rest⟩

/-! ## 7. The exact 60-bit dot product (`Kernel::dot60`)

`Kernel::dot60(a, b, y)` proves `∑ a_i b_i = P60 * q + y` over the integers. For 1, 2, 4 or 8
pairs of unsigned 60-bit words the quotient occupies 61, 62, 63 or 64 bits respectively.
The two-term case combines the positive data product and the product of the negated
challenge with the tie at each of the 16 roots. Each pair uses four 30 × 29 and two
30 × 2 products. One radix-2^23
carry chain checks the sum with `399*q - 2^60*q - y`. The CRT, Karatsuba and schoolbook results
below give alternative identities for comparison. -/

/-- Pairwise coprime moduli for the CRT identity. -/
def dot60Moduli : List Nat :=
  [512, 27, 25, 49, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83]

private theorem prod_dvd_of_pairwise_coprime (n : Nat) :
    ∀ l : List Nat, l.Pairwise Nat.Coprime → (∀ m ∈ l, m ∣ n) → l.foldr (· * ·) 1 ∣ n := by
  intro l
  induction l with
  | nil => intro _ _; exact Nat.one_dvd n
  | cons x xs ih =>
    intro hp hd
    obtain ⟨hx, hxs⟩ := List.pairwise_cons.mp hp
    have hcop : Nat.Coprime x (xs.foldr (· * ·) 1) := by
      clear ih hd hxs hp
      induction xs with
      | nil => exact Nat.gcd_one_right x
      | cons y ys ihy =>
        rw [List.foldr_cons]
        exact Nat.Coprime.mul_right (hx y List.mem_cons_self)
          (ihy (fun a ha => hx a (List.mem_cons_of_mem _ ha)))
    rw [List.foldr_cons]
    exact Nat.Coprime.mul_dvd_of_dvd_of_dvd hcop (hd x List.mem_cons_self)
      (ih hxs (fun m hm => hd m (List.mem_cons_of_mem _ hm)))

/-- The 23 moduli are pairwise coprime and their product exceeds `2^124`. -/
theorem dot60_moduli_facts :
    dot60Moduli.Pairwise Nat.Coprime ∧ 2 ^ 124 < dot60Moduli.foldr (· * ·) 1 := by
  constructor <;> decide

/-- An integer of magnitude below `2^124` that vanishes modulo each of the 23 moduli is zero. -/
theorem dot60_crt_exact (x : Int) (hx : x.natAbs < 2 ^ 124)
    (hmod : ∀ m ∈ dot60Moduli, x % (m : Int) = 0) : x = 0 := by
  have hdvd := prod_dvd_of_pairwise_coprime x.natAbs dot60Moduli dot60_moduli_facts.1
    (fun m hm => (Int.natAbs_dvd_natAbs.mpr (Int.dvd_of_emod_eq_zero (hmod m hm)) :
      m ∣ x.natAbs))
  exact Int.natAbs_eq_zero.mp
    (Nat.eq_zero_of_dvd_of_lt hdvd (Nat.lt_trans hx dot60_moduli_facts.2))

/-- **Exactness of the CRT identity.** For at most eight pairs of 60-wire words, a quotient word of
at most 64 wires and a 60-wire `y`, the 23 congruences imply the integer equation. -/
theorem dot60_sound {n : Nat} (hn : n ≤ 8) (a b : Fin n → Int)
    (ha : ∀ i, 0 ≤ a i ∧ a i < 2 ^ 60) (hb : ∀ i, 0 ≤ b i ∧ b i < 2 ^ 60)
    (q y : Int) (hq : 0 ≤ q ∧ q < 2 ^ 64) (hy : 0 ≤ y ∧ y < 2 ^ 60)
    (hmod : ∀ m ∈ dot60Moduli,
      ((finSum fun i => a i * b i) - (P60 : Int) * q - y) % (m : Int) = 0) :
    (finSum fun i => a i * b i) = (P60 : Int) * q + y := by
  have h60 : (2 : Int) ^ 60 = 1152921504606846976 := by decide
  have h64 : (2 : Int) ^ 64 = 18446744073709551616 := by decide
  have h124 : 2 ^ 124 = 21267647932558653966460912964485513216 := by decide
  rw [h60] at hy
  rw [h64] at hq
  have hnn : 0 ≤ finSum fun i => a i * b i :=
    finSum_nonneg _ (fun i => Int.mul_nonneg (ha i).1 (hb i).1)
  have hl1 : (finSumNat fun i => (a i).natAbs) ≤ n * 1152921504606846976 :=
    finSumNat_le_const _ _ (fun i => by have := ha i; rw [h60] at this; omega)
  have hS := finSum_mul_natAbs_le a b 1152921504606846976
    (fun i => by have := hb i; rw [h60] at this; omega)
  have hS2 : (finSum fun i => a i * b i).natAbs ≤
      8 * 1152921504606846976 * 1152921504606846976 :=
    Nat.le_trans hS (Nat.mul_le_mul_right _
      (Nat.le_trans hl1 (Nat.mul_le_mul_right _ hn)))
  have hS3 : 8 * 1152921504606846976 * 1152921504606846976 =
      10633823966279326983230456482242756608 := by decide
  rw [hS3] at hS2
  have hzero := dot60_crt_exact ((finSum fun i => a i * b i) - (P60 : Int) * q - y)
    (by rw [h124, p60_lit]; omega) hmod
  omega

/-- **Exact `60 × 60 → 120` unsigned multiplication via `3 × 20`-bit limbs and `6` Karatsuba
`WireLink::Product`s (`3` of `20 × 20 → 40` and `3` of `21 × 21 → 42`, all `≤ 42 ≤ 59`, zero
`AND` gates).** -/
theorem karatsuba3_20_mul_sound_complete (a b : Int)
    (ha : 0 ≤ a ∧ a < 2 ^ 60) (hb : 0 ≤ b ∧ b < 2 ^ 60) :
    let a0 := digit20 a 0; let a1 := digit20 a 1; let a2 := digit20 a 2
    let b0 := digit20 b 0; let b1 := digit20 b 1; let b2 := digit20 b 2
    (∀ (s01 s02 s12 t01 t02 t12 d0 d1 d2 m01 m02 m12 : Int),
      s01 = a0 + a1 → s02 = a0 + a2 → s12 = a1 + a2 →
      t01 = b0 + b1 → t02 = b0 + b2 → t12 = b1 + b2 →
      (0 ≤ d0 ∧ d0 < 2 ^ 40) → (0 ≤ d1 ∧ d1 < 2 ^ 40) → (0 ≤ d2 ∧ d2 < 2 ^ 40) →
      (0 ≤ m01 ∧ m01 < 2 ^ 42) → (0 ≤ m02 ∧ m02 < 2 ^ 42) → (0 ≤ m12 ∧ m12 < 2 ^ 42) →
      (a0 * b0 - d0) % (P60 : Int) = 0 →
      (a1 * b1 - d1) % (P60 : Int) = 0 →
      (a2 * b2 - d2) % (P60 : Int) = 0 →
      (s01 * t01 - m01) % (P60 : Int) = 0 →
      (s02 * t02 - m02) % (P60 : Int) = 0 →
      (s12 * t12 - m12) % (P60 : Int) = 0 →
      d0 + 2 ^ 20 * (m01 - d0 - d1) + 2 ^ 40 * (m02 - d0 - d2 + d1)
        + 2 ^ 60 * (m12 - d1 - d2) + 2 ^ 80 * d2 = a * b) ∧
    (∃ (s01 s02 s12 t01 t02 t12 d0 d1 d2 m01 m02 m12 : Int),
      (0 ≤ s01 ∧ s01 < 2 ^ 21) ∧ (0 ≤ s02 ∧ s02 < 2 ^ 21) ∧ (0 ≤ s12 ∧ s12 < 2 ^ 21) ∧
      (0 ≤ t01 ∧ t01 < 2 ^ 21) ∧ (0 ≤ t02 ∧ t02 < 2 ^ 21) ∧ (0 ≤ t12 ∧ t12 < 2 ^ 21) ∧
      s01 = a0 + a1 ∧ s02 = a0 + a2 ∧ s12 = a1 + a2 ∧
      t01 = b0 + b1 ∧ t02 = b0 + b2 ∧ t12 = b1 + b2 ∧
      (0 ≤ d0 ∧ d0 < 2 ^ 40) ∧ (0 ≤ d1 ∧ d1 < 2 ^ 40) ∧ (0 ≤ d2 ∧ d2 < 2 ^ 40) ∧
      (0 ≤ m01 ∧ m01 < 2 ^ 42) ∧ (0 ≤ m02 ∧ m02 < 2 ^ 42) ∧ (0 ≤ m12 ∧ m12 < 2 ^ 42) ∧
      (a0 * b0 - d0) % (P60 : Int) = 0 ∧
      (a1 * b1 - d1) % (P60 : Int) = 0 ∧
      (a2 * b2 - d2) % (P60 : Int) = 0 ∧
      (s01 * t01 - m01) % (P60 : Int) = 0 ∧
      (s02 * t02 - m02) % (P60 : Int) = 0 ∧
      (s12 * t12 - m12) % (P60 : Int) = 0 ∧
      d0 + 2 ^ 20 * (m01 - d0 - d1) + 2 ^ 40 * (m02 - d0 - d2 + d1)
        + 2 ^ 60 * (m12 - d1 - d2) + 2 ^ 80 * d2 = a * b) := by
  intro a0 a1 a2 b0 b1 b2
  have haSpec := digit20_spec a ha.1 ha.2
  have hbSpec := digit20_spec b hb.1 hb.2
  have ha0 : 0 ≤ a0 ∧ a0 < 2 ^ 20 := haSpec.1 0
  have ha1 : 0 ≤ a1 ∧ a1 < 2 ^ 20 := haSpec.1 1
  have ha2 : 0 ≤ a2 ∧ a2 < 2 ^ 20 := haSpec.1 2
  have hb0 : 0 ≤ b0 ∧ b0 < 2 ^ 20 := hbSpec.1 0
  have hb1 : 0 ≤ b1 ∧ b1 < 2 ^ 20 := hbSpec.1 1
  have hb2 : 0 ≤ b2 ∧ b2 < 2 ^ 20 := hbSpec.1 2
  have haEq : a0 + 2 ^ 20 * a1 + 2 ^ 40 * a2 = a := haSpec.2.1
  have hbEq : b0 + 2 ^ 20 * b1 + 2 ^ 40 * b2 = b := hbSpec.2.1
  have hp21 : (2 : Int) ^ 21 = 2 * 2 ^ 20 := by decide
  have hs01r : 0 ≤ a0 + a1 ∧ a0 + a1 < 2 ^ 21 := by rw [hp21]; omega
  have hs02r : 0 ≤ a0 + a2 ∧ a0 + a2 < 2 ^ 21 := by rw [hp21]; omega
  have hs12r : 0 ≤ a1 + a2 ∧ a1 + a2 < 2 ^ 21 := by rw [hp21]; omega
  have ht01r : 0 ≤ b0 + b1 ∧ b0 + b1 < 2 ^ 21 := by rw [hp21]; omega
  have ht02r : 0 ≤ b0 + b2 ∧ b0 + b2 < 2 ^ 21 := by rw [hp21]; omega
  have ht12r : 0 ≤ b1 + b2 ∧ b1 + b2 < 2 ^ 21 := by rw [hp21]; omega
  have hsound : ∀ (s01 s02 s12 t01 t02 t12 d0 d1 d2 m01 m02 m12 : Int),
      s01 = a0 + a1 → s02 = a0 + a2 → s12 = a1 + a2 →
      t01 = b0 + b1 → t02 = b0 + b2 → t12 = b1 + b2 →
      (0 ≤ d0 ∧ d0 < 2 ^ 40) → (0 ≤ d1 ∧ d1 < 2 ^ 40) → (0 ≤ d2 ∧ d2 < 2 ^ 40) →
      (0 ≤ m01 ∧ m01 < 2 ^ 42) → (0 ≤ m02 ∧ m02 < 2 ^ 42) → (0 ≤ m12 ∧ m12 < 2 ^ 42) →
      (a0 * b0 - d0) % (P60 : Int) = 0 →
      (a1 * b1 - d1) % (P60 : Int) = 0 →
      (a2 * b2 - d2) % (P60 : Int) = 0 →
      (s01 * t01 - m01) % (P60 : Int) = 0 →
      (s02 * t02 - m02) % (P60 : Int) = 0 →
      (s12 * t12 - m12) % (P60 : Int) = 0 →
      d0 + 2 ^ 20 * (m01 - d0 - d1) + 2 ^ 40 * (m02 - d0 - d2 + d1)
        + 2 ^ 60 * (m12 - d1 - d2) + 2 ^ 80 * d2 = a * b := by
    intro s01 s02 s12 t01 t02 t12 d0 d1 d2 m01 m02 m12
      hs01 hs02 hs12 ht01 ht02 ht12 hd0 hd1 hd2 hm01 hm02 hm12
      ed0 ed1 ed2 em01 em02 em12
    subst hs01 hs02 hs12 ht01 ht02 ht12
    have h0 : a0 * b0 = d0 := (wireLinkProduct_exact 20 20 (by decide) a0 b0 d0 ha0 hb0 hd0).2.mp ed0
    have h1 : a1 * b1 = d1 := (wireLinkProduct_exact 20 20 (by decide) a1 b1 d1 ha1 hb1 hd1).2.mp ed1
    have h2 : a2 * b2 = d2 := (wireLinkProduct_exact 20 20 (by decide) a2 b2 d2 ha2 hb2 hd2).2.mp ed2
    have h3 : (a0 + a1) * (b0 + b1) = m01 :=
      (wireLinkProduct_exact 21 21 (by decide) _ _ m01 hs01r ht01r hm01).2.mp em01
    have h4 : (a0 + a2) * (b0 + b2) = m02 :=
      (wireLinkProduct_exact 21 21 (by decide) _ _ m02 hs02r ht02r hm02).2.mp em02
    have h5 : (a1 + a2) * (b1 + b2) = m12 :=
      (wireLinkProduct_exact 21 21 (by decide) _ _ m12 hs12r ht12r hm12).2.mp em12
    rw [← h0, ← h1, ← h2, ← h3, ← h4, ← h5, ← haEq, ← hbEq]
    have p40 : (2 : Int) ^ 40 = (2 : Int) ^ 20 * 2 ^ 20 := by decide
    have p60 : (2 : Int) ^ 60 = (2 : Int) ^ 20 * 2 ^ 20 * 2 ^ 20 := by decide
    have p80 : (2 : Int) ^ 80 = (2 : Int) ^ 20 * 2 ^ 20 * 2 ^ 20 * 2 ^ 20 := by decide
    rw [p40, p60, p80]
    generalize (2 : Int) ^ 20 = B
    grind
  refine ⟨hsound, ?_⟩
  have hd0 : 0 ≤ a0 * b0 ∧ a0 * b0 < 2 ^ 40 :=
    let h := (wireLinkProduct_exact 20 20 (by decide) a0 b0 0 ha0 hb0
      ⟨Int.le_refl 0, Int.pow_pos (by decide)⟩).1
    ⟨h.1, h.2.1⟩
  have hd1 : 0 ≤ a1 * b1 ∧ a1 * b1 < 2 ^ 40 :=
    let h := (wireLinkProduct_exact 20 20 (by decide) a1 b1 0 ha1 hb1
      ⟨Int.le_refl 0, Int.pow_pos (by decide)⟩).1
    ⟨h.1, h.2.1⟩
  have hd2 : 0 ≤ a2 * b2 ∧ a2 * b2 < 2 ^ 40 :=
    let h := (wireLinkProduct_exact 20 20 (by decide) a2 b2 0 ha2 hb2
      ⟨Int.le_refl 0, Int.pow_pos (by decide)⟩).1
    ⟨h.1, h.2.1⟩
  have hm01 : 0 ≤ (a0 + a1) * (b0 + b1) ∧ (a0 + a1) * (b0 + b1) < 2 ^ 42 :=
    let h := (wireLinkProduct_exact 21 21 (by decide) _ _ 0 hs01r ht01r
      ⟨Int.le_refl 0, Int.pow_pos (by decide)⟩).1
    ⟨h.1, h.2.1⟩
  have hm02 : 0 ≤ (a0 + a2) * (b0 + b2) ∧ (a0 + a2) * (b0 + b2) < 2 ^ 42 :=
    let h := (wireLinkProduct_exact 21 21 (by decide) _ _ 0 hs02r ht02r
      ⟨Int.le_refl 0, Int.pow_pos (by decide)⟩).1
    ⟨h.1, h.2.1⟩
  have hm12 : 0 ≤ (a1 + a2) * (b1 + b2) ∧ (a1 + a2) * (b1 + b2) < 2 ^ 42 :=
    let h := (wireLinkProduct_exact 21 21 (by decide) _ _ 0 hs12r ht12r
      ⟨Int.le_refl 0, Int.pow_pos (by decide)⟩).1
    ⟨h.1, h.2.1⟩
  refine ⟨a0 + a1, a0 + a2, a1 + a2, b0 + b1, b0 + b2, b1 + b2,
    a0 * b0, a1 * b1, a2 * b2, (a0 + a1) * (b0 + b1), (a0 + a2) * (b0 + b2), (a1 + a2) * (b1 + b2),
    hs01r, hs02r, hs12r, ht01r, ht02r, ht12r, rfl, rfl, rfl, rfl, rfl, rfl,
    hd0, hd1, hd2, hm01, hm02, hm12,
    by rw [Int.sub_self]; rfl, by rw [Int.sub_self]; rfl, by rw [Int.sub_self]; rfl,
    by rw [Int.sub_self]; rfl, by rw [Int.sub_self]; rfl, by rw [Int.sub_self]; rfl, ?_⟩
  exact hsound _ _ _ _ _ _ _ _ _ _ _ _ rfl rfl rfl rfl rfl rfl hd0 hd1 hd2 hm01 hm02 hm12
    (by rw [Int.sub_self]; rfl) (by rw [Int.sub_self]; rfl) (by rw [Int.sub_self]; rfl)
    (by rw [Int.sub_self]; rfl) (by rw [Int.sub_self]; rfl) (by rw [Int.sub_self]; rfl)

/-- The six addition hints and six product outputs of the Karatsuba decomposition. -/
structure KaratsubaWires where
  s01 : Int
  s02 : Int
  s12 : Int
  t01 : Int
  t02 : Int
  t12 : Int
  d0 : Int
  d1 : Int
  d2 : Int
  m01 : Int
  m02 : Int
  m12 : Int

def KaratsubaWires.value (w : KaratsubaWires) : Int :=
  w.d0 + 2^20 * (w.m01 - w.d0 - w.d1) + 2^40 * (w.m02 - w.d0 - w.d2 + w.d1)
    + 2^60 * (w.m12 - w.d1 - w.d2) + 2^80 * w.d2

def KaratsubaWires.Valid (w : KaratsubaWires) (a b : Int) : Prop :=
  (0 ≤ w.s01 ∧ w.s01 < 2^21) ∧ (0 ≤ w.s02 ∧ w.s02 < 2^21) ∧ (0 ≤ w.s12 ∧ w.s12 < 2^21) ∧
  (0 ≤ w.t01 ∧ w.t01 < 2^21) ∧ (0 ≤ w.t02 ∧ w.t02 < 2^21) ∧ (0 ≤ w.t12 ∧ w.t12 < 2^21) ∧
  w.s01 = digit20 a 0 + digit20 a 1 ∧ w.s02 = digit20 a 0 + digit20 a 2 ∧
  w.s12 = digit20 a 1 + digit20 a 2 ∧ w.t01 = digit20 b 0 + digit20 b 1 ∧
  w.t02 = digit20 b 0 + digit20 b 2 ∧ w.t12 = digit20 b 1 + digit20 b 2 ∧
  (0 ≤ w.d0 ∧ w.d0 < 2^40) ∧ (0 ≤ w.d1 ∧ w.d1 < 2^40) ∧ (0 ≤ w.d2 ∧ w.d2 < 2^40) ∧
  (0 ≤ w.m01 ∧ w.m01 < 2^42) ∧ (0 ≤ w.m02 ∧ w.m02 < 2^42) ∧ (0 ≤ w.m12 ∧ w.m12 < 2^42) ∧
  (digit20 a 0 * digit20 b 0 - w.d0) % (P60 : Int) = 0 ∧
  (digit20 a 1 * digit20 b 1 - w.d1) % (P60 : Int) = 0 ∧
  (digit20 a 2 * digit20 b 2 - w.d2) % (P60 : Int) = 0 ∧
  (w.s01 * w.t01 - w.m01) % (P60 : Int) = 0 ∧
  (w.s02 * w.t02 - w.m02) % (P60 : Int) = 0 ∧
  (w.s12 * w.t12 - w.m12) % (P60 : Int) = 0

/-- **`Kernel::dot60` via `3 × 20`-bit Karatsuba `WireLink::Product` limbs and `Kernel::zero`
(zero `AND` gates, zero CRT moduli).**
For any `n` with `1 ≤ n ≤ 8` (in particular `n ∈ {1, 2, 4, 8}`) and 60-bit unsigned words
`a i, b i ∈ [0, 2^60)`:
1. **Soundness over `ℤ`**: Given 6 Karatsuba `WireLink::Product`s per pair and the exact integer
   identity that `Kernel::zero` enforces (`∑ karatsuba_i + 399 * q - 2^60 * q - y = 0`), the
   dot product equals `P60 * q + y` **exactly over `ℤ`** (for any integer `q` and `y`).
2. **Completeness & quotient width**: For `q = (∑ a_i b_i) / P60` and `y = (∑ a_i b_i) % P60`,
   `q` fits the `61 + Nat.log2 n` unsigned bits allocated by Rust (`61` for `n = 1`, `63` for
   `n = 4`, `64` for `n = 8`), `y < P60 < 2^60`, and canonical Karatsuba witnesses exist that
   satisfy every `WireLink::Product` congruence and the `Kernel::zero` identity. -/
theorem dot60_wireLink_karatsuba_sound_complete {n : Nat} (hn1 : 1 ≤ n) (hn8 : n ≤ 8)
    (a b : Fin n → Int)
    (ha : ∀ i, 0 ≤ a i ∧ a i < 2 ^ 60) (hb : ∀ i, 0 ≤ b i ∧ b i < 2 ^ 60) :
    (∀ (s01 s02 s12 t01 t02 t12 d0 d1 d2 m01 m02 m12 : Fin n → Int) (q y : Int),
      (∀ i,
        s01 i = digit20 (a i) 0 + digit20 (a i) 1 ∧
        s02 i = digit20 (a i) 0 + digit20 (a i) 2 ∧
        s12 i = digit20 (a i) 1 + digit20 (a i) 2 ∧
        t01 i = digit20 (b i) 0 + digit20 (b i) 1 ∧
        t02 i = digit20 (b i) 0 + digit20 (b i) 2 ∧
        t12 i = digit20 (b i) 1 + digit20 (b i) 2 ∧
        (0 ≤ d0 i ∧ d0 i < 2 ^ 40) ∧ (0 ≤ d1 i ∧ d1 i < 2 ^ 40) ∧ (0 ≤ d2 i ∧ d2 i < 2 ^ 40) ∧
        (0 ≤ m01 i ∧ m01 i < 2 ^ 42) ∧ (0 ≤ m02 i ∧ m02 i < 2 ^ 42) ∧ (0 ≤ m12 i ∧ m12 i < 2 ^ 42) ∧
        (digit20 (a i) 0 * digit20 (b i) 0 - d0 i) % (P60 : Int) = 0 ∧
        (digit20 (a i) 1 * digit20 (b i) 1 - d1 i) % (P60 : Int) = 0 ∧
        (digit20 (a i) 2 * digit20 (b i) 2 - d2 i) % (P60 : Int) = 0 ∧
        (s01 i * t01 i - m01 i) % (P60 : Int) = 0 ∧
        (s02 i * t02 i - m02 i) % (P60 : Int) = 0 ∧
        (s12 i * t12 i - m12 i) % (P60 : Int) = 0) →
      (finSum fun i =>
        d0 i + 2 ^ 20 * (m01 i - d0 i - d1 i) + 2 ^ 40 * (m02 i - d0 i - d2 i + d1 i)
          + 2 ^ 60 * (m12 i - d1 i - d2 i) + 2 ^ 80 * d2 i)
        + 399 * q - 2 ^ 60 * q - y = 0 →
      (finSum fun i => a i * b i) = (P60 : Int) * q + y) ∧
    (let total := finSum fun i => a i * b i
     let q := total / (P60 : Int)
     let y := total % (P60 : Int)
     (0 ≤ q ∧ q < 2 ^ (61 + Nat.log2 n)) ∧
     (0 ≤ y ∧ y < (P60 : Int)) ∧
     (∃ (s01 s02 s12 t01 t02 t12 d0 d1 d2 m01 m02 m12 : Fin n → Int),
       (∀ i,
         (0 ≤ s01 i ∧ s01 i < 2 ^ 21) ∧ (0 ≤ s02 i ∧ s02 i < 2 ^ 21) ∧ (0 ≤ s12 i ∧ s12 i < 2 ^ 21) ∧
         (0 ≤ t01 i ∧ t01 i < 2 ^ 21) ∧ (0 ≤ t02 i ∧ t02 i < 2 ^ 21) ∧ (0 ≤ t12 i ∧ t12 i < 2 ^ 21) ∧
         s01 i = digit20 (a i) 0 + digit20 (a i) 1 ∧
         s02 i = digit20 (a i) 0 + digit20 (a i) 2 ∧
         s12 i = digit20 (a i) 1 + digit20 (a i) 2 ∧
         t01 i = digit20 (b i) 0 + digit20 (b i) 1 ∧
         t02 i = digit20 (b i) 0 + digit20 (b i) 2 ∧
         t12 i = digit20 (b i) 1 + digit20 (b i) 2 ∧
         (0 ≤ d0 i ∧ d0 i < 2 ^ 40) ∧ (0 ≤ d1 i ∧ d1 i < 2 ^ 40) ∧ (0 ≤ d2 i ∧ d2 i < 2 ^ 40) ∧
         (0 ≤ m01 i ∧ m01 i < 2 ^ 42) ∧ (0 ≤ m02 i ∧ m02 i < 2 ^ 42) ∧ (0 ≤ m12 i ∧ m12 i < 2 ^ 42) ∧
         (digit20 (a i) 0 * digit20 (b i) 0 - d0 i) % (P60 : Int) = 0 ∧
         (digit20 (a i) 1 * digit20 (b i) 1 - d1 i) % (P60 : Int) = 0 ∧
         (digit20 (a i) 2 * digit20 (b i) 2 - d2 i) % (P60 : Int) = 0 ∧
         (s01 i * t01 i - m01 i) % (P60 : Int) = 0 ∧
         (s02 i * t02 i - m02 i) % (P60 : Int) = 0 ∧
         (s12 i * t12 i - m12 i) % (P60 : Int) = 0) ∧
       (finSum fun i =>
         d0 i + 2 ^ 20 * (m01 i - d0 i - d1 i) + 2 ^ 40 * (m02 i - d0 i - d2 i + d1 i)
           + 2 ^ 60 * (m12 i - d1 i - d2 i) + 2 ^ 80 * d2 i)
         + 399 * q - 2 ^ 60 * q - y = 0)) := by
  have hP60_eq : (2 : Int) ^ 60 - 399 = (P60 : Int) := by decide
  constructor
  · intro s01 s02 s12 t01 t02 t12 d0 d1 d2 m01 m02 m12 q y hterms hzero
    have hsum :
        (finSum fun i =>
          d0 i + 2 ^ 20 * (m01 i - d0 i - d1 i) + 2 ^ 40 * (m02 i - d0 i - d2 i + d1 i)
            + 2 ^ 60 * (m12 i - d1 i - d2 i) + 2 ^ 80 * d2 i) =
        finSum fun i => a i * b i := by
      apply congrArg; funext i
      obtain ⟨hs01, hs02, hs12, ht01, ht02, ht12, hd0, hd1, hd2, hm01, hm02, hm12,
        ed0, ed1, ed2, em01, em02, em12⟩ := hterms i
      exact (karatsuba3_20_mul_sound_complete (a i) (b i) (ha i) (hb i)).1
        (s01 i) (s02 i) (s12 i) (t01 i) (t02 i) (t12 i)
        (d0 i) (d1 i) (d2 i) (m01 i) (m02 i) (m12 i)
        hs01 hs02 hs12 ht01 ht02 ht12 hd0 hd1 hd2 hm01 hm02 hm12
        ed0 ed1 ed2 em01 em02 em12
    rw [hsum] at hzero
    have hP60_mul : 399 * q - 2 ^ 60 * q = -((P60 : Int) * q) := by
      rw [← hP60_eq]; grind
    omega
  · intro total q y
    have hPpos : (0 : Int) < (P60 : Int) := by decide
    have htot_nn : 0 ≤ total :=
      finSum_nonneg _ (fun i => Int.mul_nonneg (ha i).1 (hb i).1)
    have h60 : (2 : Int) ^ 60 = 1152921504606846976 := by decide
    have htot_le : total ≤ (n : Int) * (1152921504606846975 * 1152921504606846975) := by
      have hterm : ∀ i : Fin n, (a i * b i).natAbs ≤ 1152921504606846975 * 1152921504606846975 := by
        intro i
        have hai := ha i; have hbi := hb i
        rw [h60] at hai hbi
        rw [Int.natAbs_mul]
        exact Nat.mul_le_mul (by omega) (by omega)
      have hnat := finSum_natAbs_le_const (fun i => a i * b i) _ hterm
      omega
    have hq_nn : 0 ≤ q := Int.ediv_nonneg htot_nn (Int.le_of_lt hPpos)
    have hq_lt : q < 2 ^ (61 + Nat.log2 n) := by
      apply (Int.ediv_lt_iff_lt_mul hPpos).mpr
      apply Int.lt_of_le_of_lt htot_le
      have : n = 1 ∨ n = 2 ∨ n = 3 ∨ n = 4 ∨ n = 5 ∨ n = 6 ∨ n = 7 ∨ n = 8 := by omega
      rcases this with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
    have hy_range : 0 ≤ y ∧ y < (P60 : Int) :=
      ⟨Int.emod_nonneg total (Int.ne_of_gt hPpos), Int.emod_lt_of_pos total hPpos⟩
    refine ⟨⟨hq_nn, hq_lt⟩, hy_range, ?_⟩
    have single (i : Fin n) : ∃ w : KaratsubaWires,
        w.Valid (a i) (b i) ∧ w.value = a i * b i := by
      obtain ⟨s, t, u, v, x, z, d, e, f, m, k, l, hs, ht, hu, hv, hx, hz,
        es, et, eu, ev, ex, ez, hd, he, hf, hm, hk, hl, ed, ee, ef, em, ek, el, eq⟩ :=
        (karatsuba3_20_mul_sound_complete _ _ (ha i) (hb i)).2
      exact ⟨⟨s, t, u, v, x, z, d, e, f, m, k, l⟩,
        ⟨hs, ht, hu, hv, hx, hz, es, et, eu, ev, ex, ez, hd, he, hf, hm, hk, hl,
          ed, ee, ef, em, ek, el⟩, eq⟩
    let w i := (single i).choose
    refine ⟨fun i => (w i).s01, fun i => (w i).s02, fun i => (w i).s12,
      fun i => (w i).t01, fun i => (w i).t02, fun i => (w i).t12,
      fun i => (w i).d0, fun i => (w i).d1, fun i => (w i).d2,
      fun i => (w i).m01, fun i => (w i).m02, fun i => (w i).m12,
      fun i => (single i).choose_spec.1, ?_⟩
    change (finSum fun i => (w i).value) + 399 * q - 2^60 * q - y = 0
    have hsum : (finSum fun i => (w i).value) = total :=
      congrArg finSum (funext fun i => (single i).choose_spec.2)
    rw [hsum]
    have hdm := Int.emod_add_mul_ediv total (P60 : Int)
    have hP60_mul : 399 * q - 2 ^ 60 * q = -((P60 : Int) * q) := by
      rw [← hP60_eq]; grind
    dsimp only [q, y] at hP60_mul ⊢
    omega

/-- A bit expansion of a linear form. The expansion can include repeated
wires, as in the two occurrences of the quotient. -/
structure BitRow (value : Int) where
  width : Nat
  rows : Nat
  k : Fin width → Int
  b : Fin width → Int
  bounded : ∀ i, (k i).natAbs < 2^(23*rows)
  bits : ∀ i, b i = 0 ∨ b i = 1
  eval : (finSum fun i => k i * b i) = value

def BitRow.Checked {value : Int} (r : BitRow value) : Prop :=
  let D i := finSum fun j => radixDigit (r.k j) i * r.b j
  let L i := finSumNat fun j => (radixDigit (r.k j) i).natAbs
  ∃ carry : Nat → Int, carry 0 = 0 ∧ carry r.rows = 0 ∧
    (∀ i, i < r.rows → D i + carry i - 2^23 * carry (i+1) = 0) ∧
    ∀ i, i < r.rows → FitsSigned (carryWidth L i) (carry (i+1))

private theorem BitRow.checked_iff {value : Int} (r : BitRow value) : r.Checked ↔ value = 0 := by
  have h := zero_radix23_sound_complete r.rows r.k r.b r.bounded
  exact ⟨fun ⟨c, h0, hm, rows, _⟩ => r.eval.symm.trans (h.1 c h0 hm rows),
    fun eq => h.2 r.bits (r.eval.trans eq)⟩

/-- An expansion into exactly n bit terms and the six radix-23 buckets
allocated by `Kernel::zero` for i128 coefficients. -/
private def Expanded (n : Nat) (v : Int) :=
  ∃ k b : Fin n → Int, (∀ i, (k i).natAbs < 2^(23*6)) ∧
    (∀ i, b i = 0 ∨ b i = 1) ∧ (finSum fun i => k i * b i) = v

private theorem expanded_word {n : Nat} {x : Int} (c : Int) (fit : 0 ≤ x ∧ x < 2^n)
    (hc : c.natAbs * 2^n < 2^(23*6)) : Expanded n (c*x) := by
  have bound : x.toNat < 2^n := by
    rw [← Int.ofNat_lt, Int.toNat_of_nonneg fit.1, natCast_two_pow]
    exact fit.2
  obtain ⟨b, bits, value⟩ := bitsVal_complete _ _ bound
  rw [Int.toNat_of_nonneg fit.1] at value
  refine ⟨fun i => c * 2^i.val, b, fun i => ?_, bits, ?_⟩
  · rw [Int.natAbs_mul, Int.natAbs_pow]
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _
      (Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.le_of_lt i.isLt))) hc
  · simp only [Int.mul_assoc, finSum_mul_left_rec]
    exact congrArg (c * ·) value

private theorem finSum_partition {m n : Nat} (f : Fin (m+n) → Int) :
    finSum f = finSum (fun i => f (i.castAdd n)) + finSum (fun j => f (j.natAdd m)) := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, ih, Int.add_assoc]
    rfl

private theorem Expanded.add {m n : Nat} {x y : Int} (a : Expanded m x) (b : Expanded n y) :
    Expanded (m+n) (x+y) := by
  obtain ⟨k, s, hk, hs, rfl⟩ := a
  obtain ⟨l, t, hl, ht, rfl⟩ := b
  refine ⟨Fin.addCases k l, Fin.addCases s t, ?_, ?_, ?_⟩
  · intro i
    cases i using Fin.addCases with
    | left j => simpa only [Fin.addCases_left] using hk j
    | right j => simpa only [Fin.addCases_right] using hl j
  · intro i
    cases i using Fin.addCases with
    | left j => simpa only [Fin.addCases_left] using hs j
    | right j => simpa only [Fin.addCases_right] using ht j
  · rw [finSum_partition]
    simp only [Fin.addCases_left, Fin.addCases_right]

private theorem expanded_sum {m n : Nat} (f : Fin n → Int) (h : ∀ i, Expanded m (f i)) :
    Expanded (m*n) (finSum f) := by
  induction n with
  | zero => exact ⟨fun _ => 0, fun _ => 0, Fin.elim0, Fin.elim0, rfl⟩
  | succ n ih =>
    rw [Nat.mul_succ, finSum]
    exact (ih _ (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)).add (h _)

/-- Physical outputs of the two rows of three products in `Kernel::mul60_limbs`. -/
structure LimbWires where
  p00 : Int
  p01 : Int
  p02 : Int
  p10 : Int
  p11 : Int
  p12 : Int

def LimbWires.value (w : LimbWires) : Int :=
  1*w.p00 + 2^29*w.p01 + 2^58*w.p02 + 2^30*w.p10 + 2^59*w.p11 + 2^88*w.p12

def LimbLink (width : Nat) (a b p : Int) : Prop :=
  (0 ≤ p ∧ p < 2^width) ∧ (a*b - p) % (P60 : Int) = 0

def LimbWires.Valid (w : LimbWires) (a b : Int) : Prop :=
  let a0 := a % 2^30
  let a1 := a / 2^30
  let b0 := b % 2^29
  let b1 := b / 2^29 % 2^29
  let b2 := b / 2^58
  LimbLink 59 a0 b0 w.p00 ∧ LimbLink 59 a0 b1 w.p01 ∧ LimbLink 32 a0 b2 w.p02 ∧
  LimbLink 59 a1 b0 w.p10 ∧ LimbLink 59 a1 b1 w.p11 ∧ LimbLink 32 a1 b2 w.p12

private theorem limbLink_iff {n : Nat} (hn : 30+n ≤ 59) {a b p : Int}
    (ha : 0 ≤ a ∧ a < 2^30) (hb : 0 ≤ b ∧ b < 2^n) :
    LimbLink (30+n) a b p ↔ a*b = p := by
  constructor
  · rintro ⟨hp, eq⟩
    exact (wireLinkProduct_exact _ _ hn a b p ha hb hp).2.mp eq
  · rintro rfl
    have h := (wireLinkProduct_exact _ _ hn a b 0 ha hb
      ⟨Int.le_refl _, Int.pow_pos (by decide)⟩).1
    exact ⟨⟨h.1, h.2.1⟩, by rw [Int.sub_self]; rfl⟩

/-- The six products include both contributions of the two high bits.
Every link is exact and the split covers every pair of 60-bit words. -/
theorem mul60_limbs_sound_complete (a b : Int)
    (ha : 0 ≤ a ∧ a < 2^60) (hb : 0 ≤ b ∧ b < 2^60) :
    (∀ w : LimbWires, w.Valid a b → w.value = a*b) ∧ (∃ w : LimbWires, w.Valid a b) := by
  let a0 := a % 2^30
  let a1 := a / 2^30
  let b0 := b % 2^29
  let b1 := b / 2^29 % 2^29
  let b2 := b / 2^58
  have ha0 : 0 ≤ a0 ∧ a0 < 2^30 := by omega
  have ha1 : 0 ≤ a1 ∧ a1 < 2^30 := by omega
  have hb0 : 0 ≤ b0 ∧ b0 < 2^29 := by omega
  have hb1 : 0 ≤ b1 ∧ b1 < 2^29 := by omega
  have hb2 : 0 ≤ b2 ∧ b2 < 2^2 := by omega
  have ea : a0 + 2^30*a1 = a := by omega
  have eb : b0 + 2^29*b1 + 2^58*b2 = b := by omega
  have links (w : LimbWires) : w.Valid a b ↔
      a0*b0 = w.p00 ∧ a0*b1 = w.p01 ∧ a0*b2 = w.p02 ∧
      a1*b0 = w.p10 ∧ a1*b1 = w.p11 ∧ a1*b2 = w.p12 := by
    exact and_congr (limbLink_iff (by decide) ha0 hb0)
      (and_congr (limbLink_iff (by decide) ha0 hb1)
      (and_congr (limbLink_iff (by decide) ha0 hb2)
      (and_congr (limbLink_iff (by decide) ha1 hb0)
      (and_congr (limbLink_iff (by decide) ha1 hb1) (limbLink_iff (by decide) ha1 hb2)))))
  constructor
  · intro w valid
    obtain ⟨h0, h1, h2, h3, h4, h5⟩ := (links w).mp valid
    unfold LimbWires.value
    rw [← h0, ← h1, ← h2, ← h3, ← h4, ← h5, ← ea, ← eb]
    grind
  · exact ⟨⟨a0*b0, a0*b1, a0*b2, a1*b0, a1*b1, a1*b2⟩,
      (links _).mpr ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩⟩

private theorem expanded_limbs {a b : Int} {w : LimbWires} (h : w.Valid a b) :
    Expanded (4*59 + 2*32) w.value := by
  obtain ⟨p, q, r, s, t, u⟩ := h
  have a := (expanded_word 1 p.1 (by decide)).add (expanded_word (2^29) q.1 (by decide))
  have b := (a.add (expanded_word (2^58) r.1 (by decide))).add (expanded_word (2^30) s.1 (by decide))
  exact (b.add (expanded_word (2^59) t.1 (by decide))).add (expanded_word (2^88) u.1 (by decide))

/-- Every emitted digit row has room for both signed carries and for
folding 1024 columns. This bound counts all bit terms, even those whose
coefficient has a zero digit in the row under consideration. -/
def BitRow.Headroom {value : Int} (r : BitRow value) : Prop :=
  let L i := finSumNat fun j => (radixDigit (r.k j) i).natAbs
  ∀ i, carryWidth L i ≤ 13 ∧
    let prev := if i = 0 then 0 else 2^carryWidth L (i-1) - 1
    let total := L i + prev + 2^23 * (2^carryWidth L i - 1)
    total ≤ 2^42 ∧ total * (127*1024) < P60 / 2

theorem dot60_row_headroom {value : Int} (r : BitRow value) (hw : r.width ≤ 4076) :
    r.Headroom := by
  let L i := finSumNat fun j => (radixDigit (r.k j) i).natAbs
  have digits (i : Nat) : L i ≤ 4076 * (2^23 - 1) := by
    apply Nat.le_trans _ (Nat.mul_le_mul_right _ hw)
    apply finSumNat_le_const
    intro j
    exact Nat.le_sub_one_of_lt ((radixDigit_spec _ _ (r.bounded j)).2 i)
  have fit (x : Nat) (hx : x < 2^12) : bitLen x + 1 ≤ 13 := by
    unfold bitLen
    split
    · decide
    · next h => exact Nat.succ_le_succ ((Nat.log2_lt h).mpr hx)
  have width (i : Nat) : carryWidth L i ≤ 13 := by
    induction i with
    | zero =>
      rw [carryWidth]
      exact fit _ (Nat.lt_of_le_of_lt (Nat.div_le_div_right (digits 0)) (by decide))
    | succ i ih =>
      rw [carryWidth]
      have h := Nat.pow_le_pow_right (by decide : 0 < 2) ih
      exact fit _ (Nat.lt_of_le_of_lt
        (Nat.div_le_div_right (Nat.add_le_add (digits _) (Nat.sub_le_sub_right h 1))) (by decide))
  intro i
  refine ⟨width i, ?_⟩
  have limit (j : Nat) := Nat.sub_le_sub_right (Nat.pow_le_pow_right (by decide : 0 < 2) (width j)) 1
  have prev : (if i = 0 then 0 else 2^carryWidth L (i-1) - 1) ≤ 2^13 - 1 := by
    split
    · exact Nat.zero_le _
    · exact limit _
  have total := Nat.add_le_add (Nat.add_le_add (digits i) prev) (Nat.mul_le_mul_left (2^23) (limit i))
  exact ⟨Nat.le_trans total (by decide), Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ total) (by decide)⟩

/-- The six shifted products per pair, the two occurrences
of q and the single output word fit the six radix-23 buckets. -/
theorem dot60_bit_rows {n : Nat} (arity : n = 1 ∨ n = 2 ∨ n = 4 ∨ n = 8)
    (a b : Fin n → Int) (w : Fin n → LimbWires) (valid : ∀ i, (w i).Valid (a i) (b i))
    (q y : Int) (hq : 0 ≤ q ∧ q < 2^(61 + Nat.log2 n)) (hy : 0 ≤ y ∧ y < 2^60) :
    ∃ r : BitRow ((finSum fun i => (w i).value) + 399*q - 2^60*q - y),
      r.width = (4*59 + 2*32)*n + 2*(61 + Nat.log2 n) + 60 ∧ r.rows = 6 ∧ r.Headroom := by
  have pairs := expanded_sum _ (fun i => expanded_limbs (valid i))
  have lo := expanded_word 399 hq (by rcases arity with rfl | rfl | rfl | rfl <;> decide)
  have hi := expanded_word (-(2^60)) hq (by rcases arity with rfl | rfl | rfl | rfl <;> decide)
  have last := expanded_word (-1) hy (by decide)
  obtain ⟨k, bits, bound, binary, eq⟩ := ((pairs.add lo).add hi).add last
  let r : BitRow ((finSum fun i => (w i).value) + 399*q - 2^60*q - y) :=
    ⟨_, 6, k, bits, bound, binary, by rw [eq]; omega⟩
  have width : r.width = (4*59 + 2*32)*n + 2*(61 + Nat.log2 n) + 60 := by dsimp [r]; omega
  refine ⟨r, width, rfl, dot60_row_headroom r ?_⟩
  rw [width]
  rcases arity with rfl | rfl | rfl | rfl <;> decide

/-- Six product links per pair and the final carry chain of `Kernel::dot60`. -/
def Dot60Rows {n : Nat} (a b : Fin n → Int) (q y : Int) : Prop :=
  ∃ w : Fin n → LimbWires, (∀ i, (w i).Valid (a i) (b i)) ∧
    (0 ≤ q ∧ q < 2^(61 + Nat.log2 n)) ∧
    ∃ r : BitRow ((finSum fun i => (w i).value) + 399*q - 2^60*q - y),
      r.width = (4*59 + 2*32)*n + 2*(61 + Nat.log2 n) + 60 ∧ r.rows = 6 ∧ r.Headroom ∧ r.Checked

/-- The dot stage alone takes any 60-bit output word. It checks the exact
integer equation, even for an intermediate residue above the modulus. -/
theorem dot60_rows_iff {n : Nat} (arity : n = 1 ∨ n = 2 ∨ n = 4 ∨ n = 8)
    (a b : Fin n → Int) (ha : ∀ i, 0 ≤ a i ∧ a i < 2^60) (hb : ∀ i, 0 ≤ b i ∧ b i < 2^60)
    (q y : Int) (hy : 0 ≤ y ∧ y < 2^60) :
    Dot60Rows a b q y ↔ (0 ≤ q ∧ q < 2^(61 + Nat.log2 n)) ∧
      (finSum fun i => a i * b i) = (P60 : Int) * q + y := by
  have limbs (i : Fin n) := mul60_limbs_sound_complete _ _ (ha i) (hb i)
  have total (w : Fin n → LimbWires) (hw : ∀ i, (w i).Valid (a i) (b i)) :
      (finSum fun i => (w i).value) = finSum fun i => a i * b i :=
    congrArg finSum (funext fun i => (limbs i).1 _ (hw i))
  have modulus : (P60 : Int) = 1152921504606846577 := by decide
  constructor
  · rintro ⟨w, hw, hq, r, _, _, _, checked⟩
    have eq := r.checked_iff.mp checked
    rw [total w hw] at eq
    refine ⟨hq, ?_⟩
    rw [modulus]
    omega
  · rintro ⟨hq, eq⟩
    let w i := (limbs i).2.choose
    have valid (i : Fin n) : (w i).Valid (a i) (b i) := (limbs i).2.choose_spec
    obtain ⟨r, size, rows, room⟩ := dot60_bit_rows arity a b w valid q y hq hy
    refine ⟨w, valid, hq, r, size, rows, room, r.checked_iff.mpr ?_⟩
    rw [total w valid, eq, modulus]
    omega

/-- When the caller requires a canonical output, the quotient and remainder
are both unique. Honest inputs always fit the allocated quotient width. -/
theorem dot60_carry_iff {n : Nat} (arity : n = 1 ∨ n = 2 ∨ n = 4 ∨ n = 8)
    (a b : Fin n → Int) (ha : ∀ i, 0 ≤ a i ∧ a i < 2^60) (hb : ∀ i, 0 ≤ b i ∧ b i < 2^60)
    (q y : Int) (hy : 0 ≤ y ∧ y < (P60 : Int)) :
    Dot60Rows a b q y ↔
    (finSum fun i => a i * b i) / (P60 : Int) = q ∧
    (finSum fun i => a i * b i) % (P60 : Int) = y := by
  rw [dot60_rows_iff arity a b ha hb q y ⟨hy.1, Int.lt_trans hy.2 (by decide)⟩]
  constructor
  · rintro ⟨_, eq⟩
    exact (Int.ediv_emod_unique (by decide : (0 : Int) < P60)).mpr
      ⟨(Int.add_comm ..).trans eq.symm, hy⟩
  · rintro ⟨rfl, rfl⟩
    exact ⟨(dot60_wireLink_karatsuba_sound_complete (by omega) (by omega) a b ha hb).2.1,
      by rw [Int.add_comm, Int.emod_add_mul_ediv]⟩

private theorem schoolbook3_poly_eq (B a0 a1 a2 b0 b1 b2 : Int) :
    a0 * b0
    + B * (a0 * b1 + a1 * b0)
    + B * B * (a0 * b2 + a1 * b1 + a2 * b0)
    + B * B * B * (a1 * b2 + a2 * b1)
    + B * B * B * B * (a2 * b2) =
    (a0 + B * a1 + B * B * a2) * (b0 + B * b1 + B * B * b2) := by
  grind

/-- **`Kernel::dot60` via `9` schoolbook `20 × 20 → 40`-bit `WireLink::Product`s per pair.**
Summing degree-`0..4` base-`2^20` limb columns over `i < n` and equating to `P60 * q + y` over
`ℤ` implies `(∑ a_i b_i) = P60 * q + y` over `ℤ`. -/
theorem dot60_wireLink_schoolbook_sound_complete {n : Nat} (a b : Fin n → Int)
    (ha : ∀ i, 0 ≤ a i ∧ a i < 2 ^ 60) (hb : ∀ i, 0 ≤ b i ∧ b i < 2 ^ 60)
    (p : Fin n → Fin 3 → Fin 3 → Int)
    (hpRange : ∀ i r s, 0 ≤ p i r s ∧ p i r s < 2 ^ 40)
    (hpMod : ∀ i r s, (digit20 (a i) r.val * digit20 (b i) s.val - p i r s) % (P60 : Int) = 0)
    (q y : Int)
    (hzero :
      (finSum fun i =>
        p i 0 0
        + 2 ^ 20 * (p i 0 1 + p i 1 0)
        + 2 ^ 40 * (p i 0 2 + p i 1 1 + p i 2 0)
        + 2 ^ 60 * (p i 1 2 + p i 2 1)
        + 2 ^ 80 * p i 2 2)
      + 399 * q - 2 ^ 60 * q - y = 0) :
    (finSum fun i => a i * b i) = (P60 : Int) * q + y := by
  have hP60_eq : (2 : Int) ^ 60 - 399 = (P60 : Int) := by decide
  have hsum :
      (finSum fun i =>
        p i 0 0
        + 2 ^ 20 * (p i 0 1 + p i 1 0)
        + 2 ^ 40 * (p i 0 2 + p i 1 1 + p i 2 0)
        + 2 ^ 60 * (p i 1 2 + p i 2 1)
        + 2 ^ 80 * p i 2 2) =
      finSum fun i => a i * b i := by
    apply congrArg; funext i
    have haS := digit20_spec (a i) (ha i).1 (ha i).2
    have hbS := digit20_spec (b i) (hb i).1 (hb i).2
    have hpeq : ∀ r s : Fin 3, digit20 (a i) r.val * digit20 (b i) s.val = p i r s := fun r s =>
      (wireLinkProduct_exact 20 20 (by decide) _ _ (p i r s)
        (haS.1 r.val) (hbS.1 s.val) (hpRange i r s)).2.mp (hpMod i r s)
    rw [← hpeq 0 0, ← hpeq 0 1, ← hpeq 1 0, ← hpeq 0 2, ← hpeq 1 1, ← hpeq 2 0,
      ← hpeq 1 2, ← hpeq 2 1, ← hpeq 2 2]
    conv => rhs; rw [← haS.2.1, ← hbS.2.1]
    have p40 : (2 : Int) ^ 40 = (2 : Int) ^ 20 * 2 ^ 20 := by decide
    have p60 : (2 : Int) ^ 60 = (2 : Int) ^ 20 * 2 ^ 20 * 2 ^ 20 := by decide
    have p80 : (2 : Int) ^ 80 = (2 : Int) ^ 20 * 2 ^ 20 * 2 ^ 20 * 2 ^ 20 := by decide
    rw [p40, p60, p80]
    exact schoolbook3_poly_eq (2 ^ 20) (digit20 (a i) 0) (digit20 (a i) 1) (digit20 (a i) 2)
      (digit20 (b i) 0) (digit20 (b i) 1) (digit20 (b i) 2)
  rw [hsum] at hzero
  have hP60_mul : 399 * q - 2 ^ 60 * q = -((P60 : Int) * q) := by
    rw [← hP60_eq]; grind
  omega

/-- Arithmetic headroom for a `Kernel::zero` radix-`2^23` row. With up to
`102` full 23-bit contributions plus an 8-bit carry out, the row
L1 norm stays below `2^32 < 2^42`, and `2^42 * 1024 * 127 < P60 / 2`. -/
theorem dot60_wireLink_l1_headroom :
    102 * (2 ^ 23 - 1) + (2 ^ 8 - 1) * 2 ^ 23 < 2 ^ 32 ∧
    (2 ^ 32 : Nat) < 2 ^ 42 ∧
    2 ^ 42 * 1024 * 127 < P60 / 2 := by
  decide

/-! ## 8. 16-point cyclic NTT `Slot8` multiplication (`Kernel::spectrum`, `Kernel::interpolate`) -/

/-- Primitive 16th root of unity in `𝔽_{P60}` (`ω16^8 = -1`, `ω16^16 = 1`). -/
def ω16 : F := Fin.ofNat P60 ZETA16

/-- Multiplicative inverse of `16` in `𝔽_{P60}` (`P60 = 16 * (2^56 - 25) + 1`). -/
def inv16 : F := Fin.ofNat P60 (P60 - (2 ^ 56 - 25))

private theorem ω16_pow_add (a b : Nat) : ω16 ^ (a + b) = ω16 ^ a * ω16 ^ b := by
  induction b with
  | zero =>
    rw [Nat.add_zero, Lean.Grind.Semiring.pow_zero]
    grind only
  | succ b ih =>
    rw [Nat.add_succ, Lean.Grind.Semiring.pow_succ, Lean.Grind.Semiring.pow_succ, ih]
    grind only

private theorem ω16_pow_mul (a b : Nat) : ω16 ^ (a * b) = (ω16 ^ a) ^ b := by
  induction b with
  | zero =>
    rw [Nat.mul_zero, Lean.Grind.Semiring.pow_zero, Lean.Grind.Semiring.pow_zero]
  | succ b ih =>
    rw [Nat.mul_succ, ω16_pow_add, Lean.Grind.Semiring.pow_succ, ih]

private theorem ω16_pow16 : ω16 ^ 16 = 1 := zeta16_order.2.2.2.2.1

private theorem ω16_pow_mod16 (n : Nat) : ω16 ^ n = ω16 ^ (n % 16) := by
  have hdiv : n = 16 * (n / 16) + n % 16 := (Nat.div_add_mod n 16).symm
  have hone : ∀ k : Nat, (1 : F) ^ k = 1 := by
    intro k; induction k with
    | zero => exact Lean.Grind.Semiring.pow_zero 1
    | succ k ih => rw [Lean.Grind.Semiring.pow_succ, ih]; grind only
  conv => lhs; rw [hdiv]
  rw [ω16_pow_add, ω16_pow_mul, ω16_pow16, hone]
  grind only

private theorem ω16_pow_mul_mod16 (a b : Nat) :
    ω16 ^ (a % 16) * ω16 ^ (b % 16) = ω16 ^ ((a + b) % 16) := by
  rw [← ω16_pow_mod16 a, ← ω16_pow_mod16 b, ← ω16_pow_add, ← ω16_pow_mod16]

/-- Exact 16-point orthogonality over `𝔽_{P60}`: `inv16 * ∑_{t < 16} ω16^{d·t} = δ_{d,0}`. -/
private theorem ntt16_orth :
    ∀ d : Fin 16,
      inv16 * sumFq P60 16 (fun t => ω16 ^ ((d.val * t) % 16)) =
        if d.val = 0 then 1 else 0 := by
  decide +kernel

/-- Dual exponent congruence modulo 16 for the inverse-then-forward 16-point NTT roundtrip. -/
private theorem mod16_dual_exp :
    ∀ m s t : Fin 16,
      (((16 - m.val) % 16) * s.val + m.val * t.val) % 16 =
      (((t.val + (16 - s.val) % 16) % 16) * m.val) % 16 := by
  decide +kernel

private theorem sumFq_zero_fn (n : Nat) : sumFq P60 n (fun _ => (0 : F)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumFq, ih]; decide

private theorem sumFq_ite_eq (n c : Nat) (f : Nat → F) :
    sumFq P60 n (fun j => if j = c then f j else 0) = if c < n then f c else 0 := by
  induction n with
  | zero => simp [sumFq]
  | succ n ih =>
    rw [sumFq, ih]
    by_cases hcn : c = n
    · subst hcn
      have h1 : ¬ (c < c) := Nat.lt_irrefl c
      have h2 : c < c + 1 := Nat.lt_succ_self c
      simp only [h1, h2, ↓reduceIte]
      grind only
    · have hne : ¬ (n = c) := Ne.symm hcn
      have hiff : (c < n + 1) ↔ (c < n) := by omega
      simp only [hne, ↓reduceIte, hiff]
      grind only

/-- 16-point forward cyclic NTT of a zero-padded degree-`< 8` `Slot8` polynomial
(purely linear in `a`: 0 multiplication gates!). -/
def ntt16Eval8 (a : SlotRing P60 8) (t : Fin 16) : F :=
  sumFq P60 8 (fun i => a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((i * t.val) % 16))

/-- 16-point forward cyclic NTT of a length-16 vector `c : Fin 16 → F`. -/
def ntt16Eval16 (c : Fin 16 → F) (t : Fin 16) : F :=
  sumFq P60 16 (fun i => c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((i * t.val) % 16))

/-- 16-point pointwise Hadamard product (ONLY `16` scalar base-field multiplications!). -/
def ntt16Pointwise (a b : SlotRing P60 8) (t : Fin 16) : F :=
  ntt16Eval8 a t * ntt16Eval8 b t

/-- 16-point inverse cyclic NTT recovering coefficient `m ∈ [0, 15]` (purely linear in `y`). -/
def intt16Coeff (y : Fin 16 → F) (m : Fin 16) : F :=
  inv16 * sumFq P60 16 (fun t =>
    y ⟨t % 16, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((((16 - m.val) % 16) * t) % 16))

/-- Public linear folding map from 16 pointwise evaluations to `SlotRing P60 8` modulo
`X^8 - zeta` (purely linear in `y`: 0 nonlinear multiplication gates!). -/
def ntt16Fold (zeta : F) (y : Fin 16 → F) : SlotRing P60 8 :=
  fun k =>
    intt16Coeff y ⟨k.val, Nat.lt_trans k.isLt (by decide)⟩ +
    zeta * intt16Coeff y ⟨k.val + 8, by omega⟩

/-- 16-point cyclic NTT multiplication in `𝔽_{P60}[X]/(X^8 - zeta)` using `16` scalar
multiplications instead of `64` schoolbook products. -/
def ntt16MulSlot (zeta : F) (a b : SlotRing P60 8) : SlotRing P60 8 :=
  ntt16Fold zeta (ntt16Pointwise a b)

private theorem intt16Coeff_pointwise (a b : SlotRing P60 8) (m : Fin 16) :
    intt16Coeff (ntt16Pointwise a b) m =
      sumFq P60 8 (fun i =>
        sumFq P60 8 (fun j =>
          if i + j = m.val then
            a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
          else 0)) := by
  unfold intt16Coeff ntt16Pointwise ntt16Eval8
  have h1 :
      sumFq P60 16 (fun t =>
        (sumFq P60 8 (fun i => a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((i * (t % 16)) % 16)) *
         sumFq P60 8 (fun j => b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((j * (t % 16)) % 16))) *
        ω16 ^ ((((16 - m.val) % 16) * t) % 16)) =
      sumFq P60 16 (fun t =>
        sumFq P60 8 (fun i =>
          sumFq P60 8 (fun j =>
            (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩) *
            ω16 ^ ((((i + j + (16 - m.val) % 16) % 16) * t) % 16)))) := by
    apply sumFq_congr
    intro t ht
    rw [Nat.mod_eq_of_lt ht, ← sumFq_mul_right, ← sumFq_mul_right]
    apply sumFq_congr
    intro i _
    rw [← sumFq_mul_left, ← sumFq_mul_right]
    apply sumFq_congr
    intro j _
    have hexp :
        ω16 ^ ((i * t) % 16) * ω16 ^ ((j * t) % 16) *
          ω16 ^ ((((16 - m.val) % 16) * t) % 16) =
        ω16 ^ ((((i + j + (16 - m.val) % 16) % 16) * t) % 16) := by
      rw [ω16_pow_mul_mod16, ω16_pow_mul_mod16]
      congr 1
      rw [← Nat.add_mul, ← Nat.add_mul, Nat.mul_mod, Nat.mod_eq_of_lt ht]
    calc
      a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((i * t) % 16) *
          (b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((j * t) % 16)) *
          ω16 ^ ((((16 - m.val) % 16) * t) % 16)
        = (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩) *
          (ω16 ^ ((i * t) % 16) * ω16 ^ ((j * t) % 16) *
            ω16 ^ ((((16 - m.val) % 16) * t) % 16)) := by grind only
      _ = (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩) *
          ω16 ^ ((((i + j + (16 - m.val) % 16) % 16) * t) % 16) := by rw [hexp]
  rw [h1, sumFq_swap, ← sumFq_mul_left]
  apply sumFq_congr
  intro i hi
  rw [sumFq_swap, ← sumFq_mul_left]
  apply sumFq_congr
  intro j hj
  rw [sumFq_mul_left]
  have hmulL :
      inv16 * ((a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩) *
        sumFq P60 16 (fun t => ω16 ^ ((((i + j + (16 - m.val) % 16) % 16) * t) % 16))) =
      (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩) *
        (inv16 * sumFq P60 16 (fun t => ω16 ^ ((((i + j + (16 - m.val) % 16) % 16) * t) % 16))) := by
    grind only
  rw [hmulL]
  let d : Fin 16 := ⟨(i + j + (16 - m.val) % 16) % 16, Nat.mod_lt _ (by decide)⟩
  have horth := ntt16_orth d
  change (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩) *
      (inv16 * sumFq P60 16 (fun t => ω16 ^ ((d.val * t) % 16))) = _
  rw [horth]
  have hiff : d.val = 0 ↔ i + j = m.val := by
    dsimp only [d]
    have hm := m.isLt
    omega
  by_cases h0 : d.val = 0
  · have heq : i + j = m.val := hiff.mp h0
    simp only [h0, heq, ↓reduceIte]
    grind only
  · have hne : ¬ (i + j = m.val) := fun h => h0 (hiff.mpr h)
    simp only [h0, hne, ↓reduceIte]
    grind only

/-- **Theorem 4 (`ntt16_slot8_mul_sound`)**:
Over `P60 = 2^60 - 399` (`16 ∣ (P60 - 1)`, primitive 16th root `ω16 = ZETA16`, `ω16^8 = -1`):
1. **Bijective 16-point cyclic NTT/INTT on `𝔽_{P60}^{16}`**: `intt16Coeff ∘ ntt16Eval16 = id`
   and `ntt16Eval16 ∘ intt16Coeff = id`.
2. **Exact degree-`< 15` non-aliasing**: For any `a, b : SlotRing P60 8`, the degree-15
   cyclic coefficient vanishes identically (`intt16Coeff (ntt16Pointwise a b) 15 = 0`).
3. **Exact `Slot8` multiplication recovery**: For any modulus root `zeta : F` — and in
   particular every one of the 8 `R_60` CRT slots `root s = ZETA16^{2s+1}` (`s : Fin 8`) —
   `ntt16MulSlot zeta a b = mulSlot P60 8 zeta a b`.
4. **4× Multiplicative Gate Reduction**: Both `ntt16Eval8` and `ntt16Fold zeta` are `𝔽_{P60}`-linear
   maps, so `mulSlot` factors through **16** scalar base-field multiplications (`ntt16Pointwise`)
   instead of `64` schoolbook products (`4 * 16 = 64`). -/
theorem ntt16_slot8_mul_sound :
    -- (1) Exact 16-point cyclic NTT/INTT bijection
    ((∀ (c : Fin 16 → F) (m : Fin 16), intt16Coeff (ntt16Eval16 c) m = c m) ∧
     (∀ (y : Fin 16 → F) (t : Fin 16), ntt16Eval16 (intt16Coeff y) t = y t)) ∧
    -- (2) Exact degree `≤ 14 < 16` non-aliasing
    (∀ (a b : SlotRing P60 8),
      intt16Coeff (ntt16Pointwise a b) ⟨15, by decide⟩ = 0) ∧
    -- (3) Exact `Slot8` multiplication (general `zeta` and all 8 `R_60` slots `root s`)
    ((∀ (zeta : F) (a b : SlotRing P60 8),
        ntt16MulSlot zeta a b = mulSlot P60 8 zeta a b) ∧
     (∀ (s : Fin 8) (a b : SlotRing P60 8),
        ntt16MulSlot (root s) a b = mulSlot P60 8 (root s) a b)) ∧
    -- (4) Exact linearity of forward `ntt16Eval8` and inverse `ntt16Fold` (`16` mults vs `64`)
    ((∀ (α β : F) (a b : SlotRing P60 8) (t : Fin 16),
        ntt16Eval8 (fun i => α * a i + β * b i) t =
          α * ntt16Eval8 a t + β * ntt16Eval8 b t) ∧
     (∀ (zeta α β : F) (y₁ y₂ : Fin 16 → F) (k : Fin 8),
        ntt16Fold zeta (fun t => α * y₁ t + β * y₂ t) k =
          α * ntt16Fold zeta y₁ k + β * ntt16Fold zeta y₂ k) ∧
     4 * 16 = 64) := by
  have hInvFwd : ∀ (c : Fin 16 → F) (m : Fin 16), intt16Coeff (ntt16Eval16 c) m = c m := by
    intro c m
    unfold intt16Coeff ntt16Eval16
    have h1 :
        sumFq P60 16 (fun t =>
          sumFq P60 16 (fun i => c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((i * (t % 16)) % 16)) *
          ω16 ^ ((((16 - m.val) % 16) * t) % 16)) =
        sumFq P60 16 (fun t =>
          sumFq P60 16 (fun i =>
            c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ *
            ω16 ^ ((((i + (16 - m.val) % 16) % 16) * t) % 16))) := by
      apply sumFq_congr
      intro t ht
      rw [Nat.mod_eq_of_lt ht, ← sumFq_mul_right]
      apply sumFq_congr
      intro i _
      have hexp :
          ω16 ^ ((i * t) % 16) * ω16 ^ ((((16 - m.val) % 16) * t) % 16) =
          ω16 ^ ((((i + (16 - m.val) % 16) % 16) * t) % 16) := by
        rw [ω16_pow_mul_mod16]
        congr 1
        rw [← Nat.add_mul, Nat.mul_mod, Nat.mod_eq_of_lt ht]
      have hassoc :
          c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((i * t) % 16) *
            ω16 ^ ((((16 - m.val) % 16) * t) % 16) =
          c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ *
            (ω16 ^ ((i * t) % 16) * ω16 ^ ((((16 - m.val) % 16) * t) % 16)) := by grind only
      rw [hassoc, hexp]
    rw [h1, sumFq_swap, ← sumFq_mul_left]
    have h2 :
        sumFq P60 16 (fun i =>
          inv16 * sumFq P60 16 (fun t =>
            c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ *
            ω16 ^ ((((i + (16 - m.val) % 16) % 16) * t) % 16))) =
        sumFq P60 16 (fun i =>
          if i = m.val then c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ else 0) := by
      apply sumFq_congr
      intro i hi
      rw [sumFq_mul_left]
      have hcomm :
          inv16 * (c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ *
            sumFq P60 16 (fun t => ω16 ^ ((((i + (16 - m.val) % 16) % 16) * t) % 16))) =
          c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ *
            (inv16 * sumFq P60 16 (fun t => ω16 ^ ((((i + (16 - m.val) % 16) % 16) * t) % 16))) := by
        grind only
      rw [hcomm]
      let d : Fin 16 := ⟨(i + (16 - m.val) % 16) % 16, Nat.mod_lt _ (by decide)⟩
      have horth := ntt16_orth d
      change c ⟨i % 16, Nat.mod_lt _ (by decide)⟩ *
          (inv16 * sumFq P60 16 (fun t => ω16 ^ ((d.val * t) % 16))) = _
      rw [horth]
      have hiff : d.val = 0 ↔ i = m.val := by
        dsimp only [d]; have hm := m.isLt; omega
      by_cases h0 : d.val = 0
      · have heq := hiff.mp h0; simp only [h0, heq, ↓reduceIte]; grind only
      · have hne : ¬ (i = m.val) := fun h => h0 (hiff.mpr h)
        simp only [h0, hne, ↓reduceIte]; grind only
    rw [h2, sumFq_ite_eq, ite_eq_left m.isLt]
    congr 1; apply Fin.ext; exact Nat.mod_eq_of_lt m.isLt
  have hFwdInv : ∀ (y : Fin 16 → F) (t : Fin 16), ntt16Eval16 (intt16Coeff y) t = y t := by
    intro y t
    unfold ntt16Eval16 intt16Coeff
    have h1 :
        sumFq P60 16 (fun m =>
          (inv16 * sumFq P60 16 (fun s =>
            y ⟨s % 16, Nat.mod_lt _ (by decide)⟩ *
            ω16 ^ ((((16 - m % 16) % 16) * s) % 16))) *
          ω16 ^ ((m * t.val) % 16)) =
        sumFq P60 16 (fun m =>
          sumFq P60 16 (fun s =>
            inv16 * (y ⟨s % 16, Nat.mod_lt _ (by decide)⟩ *
              ω16 ^ ((((t.val + (16 - s % 16) % 16) % 16) * m) % 16)))) := by
      apply sumFq_congr
      intro m hm
      rw [Nat.mod_eq_of_lt hm, ← sumFq_mul_left, ← sumFq_mul_right]
      apply sumFq_congr
      intro s hs
      have hfin : (⟨s % 16, Nat.mod_lt _ (by decide)⟩ : Fin 16) = ⟨s, hs⟩ :=
        Fin.ext (Nat.mod_eq_of_lt hs)
      rw [hfin, Nat.mod_eq_of_lt hs]
      have hdual := mod16_dual_exp ⟨m, hm⟩ ⟨s, hs⟩ t
      have hexp :
          ω16 ^ ((((16 - m) % 16) * s) % 16) * ω16 ^ ((m * t.val) % 16) =
          ω16 ^ ((((t.val + (16 - s) % 16) % 16) * m) % 16) := by
        rw [ω16_pow_mul_mod16]
        exact congrArg (fun e => ω16 ^ e) hdual
      have hassoc :
          inv16 * (y ⟨s, hs⟩ * ω16 ^ ((((16 - m) % 16) * s) % 16)) * ω16 ^ ((m * t.val) % 16) =
          inv16 * (y ⟨s, hs⟩ * (ω16 ^ ((((16 - m) % 16) * s) % 16) * ω16 ^ ((m * t.val) % 16))) := by
        grind only
      rw [hassoc, hexp]
    rw [h1, sumFq_swap]
    have h2 :
        sumFq P60 16 (fun s =>
          sumFq P60 16 (fun m =>
            inv16 * (y ⟨s % 16, Nat.mod_lt _ (by decide)⟩ *
              ω16 ^ ((((t.val + (16 - s % 16) % 16) % 16) * m) % 16)))) =
        sumFq P60 16 (fun s =>
          if s = t.val then y ⟨s % 16, Nat.mod_lt _ (by decide)⟩ else 0) := by
      apply sumFq_congr
      intro s hs
      have hfin : (⟨s % 16, Nat.mod_lt _ (by decide)⟩ : Fin 16) = ⟨s, hs⟩ :=
        Fin.ext (Nat.mod_eq_of_lt hs)
      rw [hfin, Nat.mod_eq_of_lt hs, sumFq_mul_left, sumFq_mul_left]
      have hcomm :
          inv16 * (y ⟨s, hs⟩ *
            sumFq P60 16 (fun m => ω16 ^ ((((t.val + (16 - s) % 16) % 16) * m) % 16))) =
          y ⟨s, hs⟩ *
            (inv16 * sumFq P60 16 (fun m => ω16 ^ ((((t.val + (16 - s) % 16) % 16) * m) % 16))) := by
        grind only
      rw [hcomm]
      let d : Fin 16 := ⟨(t.val + (16 - s) % 16) % 16, Nat.mod_lt _ (by decide)⟩
      have horth := ntt16_orth d
      change y ⟨s, hs⟩ * (inv16 * sumFq P60 16 (fun m => ω16 ^ ((d.val * m) % 16))) = _
      rw [horth]
      have hiff : d.val = 0 ↔ s = t.val := by
        dsimp only [d]; have ht := t.isLt; omega
      by_cases h0 : d.val = 0
      · have heq := hiff.mp h0; simp only [h0, heq, ↓reduceIte]; grind only
      · have hne : ¬ (s = t.val) := fun h => h0 (hiff.mpr h)
        simp only [h0, hne, ↓reduceIte]; grind only
    rw [h2, sumFq_ite_eq, ite_eq_left t.isLt]
    congr 1; apply Fin.ext; exact Nat.mod_eq_of_lt t.isLt
  have hDeg15 : ∀ (a b : SlotRing P60 8),
      intt16Coeff (ntt16Pointwise a b) ⟨15, by decide⟩ = 0 := by
    intro a b
    rw [intt16Coeff_pointwise]
    have h0 :
        sumFq P60 8 (fun i => sumFq P60 8 (fun j =>
          if i + j = 15 then
            a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
          else 0)) =
        sumFq P60 8 (fun _ => (0 : F)) := by
      apply sumFq_congr; intro i hi
      have hinner :
          sumFq P60 8 (fun j =>
            if i + j = 15 then
              a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
            else 0) =
          sumFq P60 8 (fun _ => (0 : F)) := by
        apply sumFq_congr; intro j hj
        have hne : i + j ≠ 15 := by omega
        simp [hne]
      rw [hinner, sumFq_zero_fn]
    rw [h0, sumFq_zero_fn]
  have hMulGen : ∀ (zeta : F) (a b : SlotRing P60 8),
      ntt16MulSlot zeta a b = mulSlot P60 8 zeta a b := by
    intro zeta a b
    funext k
    unfold ntt16MulSlot ntt16Fold mulSlot
    rw [intt16Coeff_pointwise, intt16Coeff_pointwise, ← sumFq_mul_left, ← sumFq_add]
    apply sumFq_congr
    intro i hi
    have hlo :
        sumFq P60 8 (fun j =>
          if i + j = k.val then
            a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
          else 0) =
        if i ≤ k.val then
          a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨(k.val - i) % 8, Nat.mod_lt _ (by decide)⟩
        else 0 := by
      by_cases hle : i ≤ k.val
      · have hcongr :
            sumFq P60 8 (fun j =>
              if i + j = k.val then
                a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
              else 0) =
            sumFq P60 8 (fun j =>
              if j = k.val - i then
                a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
              else 0) := by
          apply sumFq_congr; intro j _
          have hiff : i + j = k.val ↔ j = k.val - i := by omega
          by_cases h : j = k.val - i
          · rw [ite_eq_left (hiff.mpr h), ite_eq_left h]
          · rw [ite_eq_right (mt hiff.mp h), ite_eq_right h]
        rw [hcongr, sumFq_ite_eq]
        have hlt : k.val - i < 8 := by have := k.isLt; omega
        simp [hle, hlt]
      · have hz :
            sumFq P60 8 (fun j =>
              if i + j = k.val then
                a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
              else 0) =
            sumFq P60 8 (fun _ => (0 : F)) := by
          apply sumFq_congr; intro j _
          have hne : i + j ≠ k.val := by omega
          simp [hne]
        rw [hz, sumFq_zero_fn, ite_eq_right hle]
    have hhi :
        sumFq P60 8 (fun j =>
          if i + j = k.val + 8 then
            a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
          else 0) =
        if i ≤ k.val then 0
        else a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨(k.val + 8 - i) % 8, Nat.mod_lt _ (by decide)⟩ := by
      by_cases hle : i ≤ k.val
      · have hz :
            sumFq P60 8 (fun j =>
              if i + j = k.val + 8 then
                a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
              else 0) =
            sumFq P60 8 (fun _ => (0 : F)) := by
          apply sumFq_congr; intro j hj
          have hne : i + j ≠ k.val + 8 := by omega
          simp [hne]
        rw [hz, sumFq_zero_fn, ite_eq_left hle]
      · have hcongr :
            sumFq P60 8 (fun j =>
              if i + j = k.val + 8 then
                a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
              else 0) =
            sumFq P60 8 (fun j =>
              if j = k.val + 8 - i then
                a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩
              else 0) := by
          apply sumFq_congr; intro j _
          have hiff : i + j = k.val + 8 ↔ j = k.val + 8 - i := by omega
          by_cases h : j = k.val + 8 - i
          · rw [ite_eq_left (hiff.mpr h), ite_eq_left h]
          · rw [ite_eq_right (mt hiff.mp h), ite_eq_right h]
        rw [hcongr, sumFq_ite_eq]
        have hlt : k.val + 8 - i < 8 := by omega
        simp [hle, hlt]
    rw [hlo, hhi]
    by_cases hle : i ≤ k.val
    · simp only [hle, ↓reduceIte]; grind only
    · simp only [hle, ↓reduceIte]; grind only
  have hLinEval : ∀ (α β : F) (a b : SlotRing P60 8) (t : Fin 16),
      ntt16Eval8 (fun i => α * a i + β * b i) t =
        α * ntt16Eval8 a t + β * ntt16Eval8 b t := by
    intro α β a b t
    unfold ntt16Eval8
    rw [← sumFq_mul_left, ← sumFq_mul_left, ← sumFq_add]
    apply sumFq_congr; intro i _; grind only
  have hLinFold : ∀ (zeta α β : F) (y₁ y₂ : Fin 16 → F) (k : Fin 8),
      ntt16Fold zeta (fun t => α * y₁ t + β * y₂ t) k =
        α * ntt16Fold zeta y₁ k + β * ntt16Fold zeta y₂ k := by
    have hLinIntt : ∀ (α β : F) (y₁ y₂ : Fin 16 → F) (m : Fin 16),
        intt16Coeff (fun t => α * y₁ t + β * y₂ t) m =
          α * intt16Coeff y₁ m + β * intt16Coeff y₂ m := by
      intro α β y₁ y₂ m
      unfold intt16Coeff
      have hsum :
          sumFq P60 16 (fun t =>
            (α * y₁ ⟨t % 16, Nat.mod_lt _ (by decide)⟩ + β * y₂ ⟨t % 16, Nat.mod_lt _ (by decide)⟩) *
            ω16 ^ ((((16 - m.val) % 16) * t) % 16)) =
          α * sumFq P60 16 (fun t =>
            y₁ ⟨t % 16, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((((16 - m.val) % 16) * t) % 16)) +
          β * sumFq P60 16 (fun t =>
            y₂ ⟨t % 16, Nat.mod_lt _ (by decide)⟩ * ω16 ^ ((((16 - m.val) % 16) * t) % 16)) := by
        rw [← sumFq_mul_left, ← sumFq_mul_left, ← sumFq_add]
        apply sumFq_congr; intro t _; grind only
      rw [hsum]; grind only
    intro zeta α β y₁ y₂ k
    unfold ntt16Fold
    rw [hLinIntt, hLinIntt]; grind only
  exact ⟨⟨hInvFwd, hFwdInv⟩, hDeg15, ⟨hMulGen, fun s => hMulGen (root s)⟩,
    ⟨hLinEval, hLinFold, by decide⟩⟩

/-! ## 9. The norm-reset fold: what the honest prover keeps and what a verifier does not learn

The fold combines an accumulator `(U0, W0)` with an absorbed claim `(U1, W1)` under a coin
`q`, splits `W0 + q * W1` into balanced digits in base `2h`, and recombines them under a
second coin `q'`. The public relations between the targets are the two equations of
`AccFoldCheck`. No verifier in the reference implementation checks them.

This section proves three things. An honest prover that holds short openings keeps a short
accumulator witness (`norm_reset_honest_fold_invariant`). Two forks unmix the targets once
openings are GIVEN (`reset_targets_unmix_given_digit_openings`,
`fold_targets_unmix_given_ring_openings`). And a verifier that checks only the two target
equations at each fold and one decider at the end does not learn that the absorbed claims
had short openings (`norm_reset_decider_accepts_every_target`): the equations hold for every
opening, short or not, and the digit split contracts the norm of whatever was absorbed. -/

/-- `l1` norm of a 64-coefficient integer polynomial. -/

def polyL1 (q : Fin 64 → Int) : Nat := finSumNat fun i => (q i).natAbs

/-- Squared Euclidean norm `‖W‖₂²` of a `width × 64` signed integer witness vector over `ℤ`. -/
def normSqVec {width : Nat} (W : Fin width → Fin 64 → Int) : Int :=
  finSum fun col => finSum fun k => W col k * W col k

/-- Lift a `width × 64` signed integer witness vector modulo `P60` into `R_60^{width}`. -/
def vecToR60 {width : Nat} (W : Fin width → Fin 64 → Int) : Fin width → R60 :=
  fun col => intToRq P60 64 (W col)

private theorem finSum_le_const_rec {n : Nat} (f : Fin n → Int) (C : Int)
    (hf : ∀ i, f i ≤ C) : finSum f ≤ (n : Int) * C := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum]
    have hprev := ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => hf _)
    have hlast := hf ⟨n, Nat.lt_succ_self n⟩
    have hmul : ((n + 1 : Nat) : Int) * C = (n : Int) * C + C := by
      rw [Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]
    rw [hmul]
    exact Int.add_le_add hprev hlast

private theorem normSqVec_le_of_inf {width : Nat} (W : Fin width → Fin 64 → Int) (B : Nat)
    (hW : ∀ col k, (W col k).natAbs ≤ B) :
    normSqVec W ≤ ((width * 64 * (B * B) : Nat) : Int) := by
  unfold normSqVec
  have hcol : ∀ col : Fin width,
      (finSum fun k : Fin 64 => W col k * W col k) ≤ ((64 * (B * B) : Nat) : Int) := by
    intro col
    have h1 := finSum_le_const_rec (fun k : Fin 64 => W col k * W col k) ((B * B : Nat) : Int)
      (fun k => by
        have hsq : W col k * W col k = (((W col k).natAbs * (W col k).natAbs : Nat) : Int) := by
          rw [← Int.natAbs_mul_self]
        rw [hsq]
        exact Int.ofNat_le.mpr (Nat.mul_le_mul (hW col k) (hW col k)))
    simpa [Int.natCast_mul] using h1
  have htot := finSum_le_const_rec (fun col : Fin width => finSum fun k : Fin 64 => W col k * W col k)
    ((64 * (B * B) : Nat) : Int) hcol
  have hassoc : (width : Int) * ((64 * (B * B) : Nat) : Int) = ((width * 64 * (B * B) : Nat) : Int) := by
    rw [← Int.natCast_mul, Nat.mul_assoc]
  exact hassoc ▸ htot

private theorem mulPoly64Int_l1_bound (q x : Fin 64 → Int) (L B : Nat)
    (hq : polyL1 q ≤ L) (hx : ∀ j, (x j).natAbs ≤ B) (k : Fin 64) :
    (mulPoly64Int q x k).natAbs ≤ L * B := by
  unfold mulPoly64Int
  have aux : ∀ (n : Nat) (hn : n ≤ 64),
      (sumR n fun i =>
        let j := if i ≤ k.val then k.val - i else k.val + 64 - i
        let term := q ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
        if i ≤ k.val then term else -term).natAbs ≤
      finSumNat (fun i : Fin n => (q ⟨i.val, Nat.lt_of_lt_of_le i.isLt hn⟩).natAbs) * B := by
    intro n
    induction n with
    | zero => intro _; simp [sumR, finSumNat]
    | succ n ih =>
      intro hn
      rw [sumR, finSumNat, Nat.add_mul]
      have htri := Int.natAbs_add_le
        (sumR n fun i =>
          let j := if i ≤ k.val then k.val - i else k.val + 64 - i
          let term := q ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
          if i ≤ k.val then term else -term)
        (let j := if n ≤ k.val then k.val - n else k.val + 64 - n
         let term := q ⟨n % 64, Nat.mod_lt _ (by decide)⟩ * x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
         if n ≤ k.val then term else -term)
      have hprev := ih (Nat.le_of_succ_le hn)
      have hmod : (⟨n % 64, Nat.mod_lt _ (by decide)⟩ : Fin 64) = ⟨n, hn⟩ :=
        Fin.ext (Nat.mod_eq_of_lt hn)
      have hlast :
          (let j := if n ≤ k.val then k.val - n else k.val + 64 - n
           let term := q ⟨n % 64, Nat.mod_lt _ (by decide)⟩ * x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
           if n ≤ k.val then term else -term).natAbs ≤
          (q ⟨n, hn⟩).natAbs * B := by
        dsimp only
        rw [hmod]
        split
        · rw [Int.natAbs_mul]; exact Nat.mul_le_mul_left _ (hx _)
        · rw [Int.natAbs_neg, Int.natAbs_mul]; exact Nat.mul_le_mul_left _ (hx _)
      exact Nat.le_trans htri (Nat.add_le_add hprev hlast)
  exact Nat.le_trans (aux 64 (Nat.le_refl 64)) (Nat.mul_le_mul_right B hq)

/-! ### Self-contained `ℤ → 𝔽_{P60}` and `R_60` linearity helpers -/

private def intToF (x : Int) : F :=
  Fin.ofNat P60 ((x % (P60 : Int) + (P60 : Int)).toNat)

private theorem intToF_val (x : Int) : ((intToF x).val : Int) = x % (P60 : Int) := by
  unfold intToF
  have hp : (0 : Int) < P60 := by decide
  have hnn : 0 ≤ x % (P60 : Int) := Int.emod_nonneg x (by decide)
  change (((x % (P60 : Int) + (P60 : Int)).toNat % P60 : Nat) : Int) = x % (P60 : Int)
  rw [Int.natCast_emod, Int.toNat_of_nonneg (by omega), Int.add_emod_right, Int.emod_emod]

private theorem intToF_zero : intToF 0 = 0 := by decide

private theorem intToF_add (x y : Int) : intToF (x + y) = intToF x + intToF y := by
  apply Fin.ext; apply Int.ofNat.inj
  change ((intToF (x + y)).val : Int) = ((((intToF x).val + (intToF y).val) % P60 : Nat) : Int)
  rw [intToF_val, Int.natCast_emod, Int.natCast_add, intToF_val, intToF_val, ← Int.add_emod]

private theorem intToF_mul (x y : Int) : intToF (x * y) = intToF x * intToF y := by
  apply Fin.ext; apply Int.ofNat.inj
  change ((intToF (x * y)).val : Int) = ((((intToF x).val * (intToF y).val) % P60 : Nat) : Int)
  rw [intToF_val, Int.natCast_emod, Int.natCast_mul, intToF_val, intToF_val, ← Int.mul_emod]

private theorem intToF_neg (x : Int) : intToF (-x) = -intToF x := by
  apply Fin.ext; apply Int.ofNat.inj
  change ((intToF (-x)).val : Int) = (((P60 - (intToF x).val) % P60 : Nat) : Int)
  have hlt := (intToF x).isLt
  rw [intToF_val, Int.natCast_emod, Int.natCast_sub (Nat.le_of_lt hlt), intToF_val]
  have hsub : ((P60 : Int) - x % (P60 : Int)) % (P60 : Int) = (-(x % (P60 : Int))) % (P60 : Int) := by
    have : (P60 : Int) - x % (P60 : Int) = -(x % (P60 : Int)) + 1 * (P60 : Int) := by omega
    rw [this, Int.add_mul_emod_self_right]
  rw [hsub]
  have h1 : x % (P60 : Int) + (P60 : Int) * (x / P60) = x := Int.emod_add_mul_ediv x (P60 : Int)
  have h2 : -x = -(x % (P60 : Int)) + (-(x / (P60 : Int))) * (P60 : Int) := by
    have hmul : (-(x / (P60 : Int))) * (P60 : Int) = -((P60 : Int) * (x / (P60 : Int))) := by
      rw [Int.neg_mul, Int.mul_comm]
    omega
  rw [h2, Int.add_mul_emod_self_right]

private theorem intToF_natCast (n : Nat) : intToF (n : Int) = Fin.ofNat P60 n := by
  apply Fin.ext; apply Int.ofNat.inj
  change ((intToF (n : Int)).val : Int) = ((n % P60 : Nat) : Int)
  rw [intToF_val, Int.natCast_emod]

private theorem intToF_sumR (n : Nat) (f : Nat → Int) :
    intToF (sumR n f) = sumFq P60 n (fun i => intToF (f i)) := by
  induction n with
  | zero => exact intToF_zero
  | succ n ih => rw [sumR, sumFq, intToF_add, ih]

private theorem intToRq_add_rec (a b : Fin 64 → Int) :
    intToRq P60 64 (fun k => a k + b k) = fun k => intToRq P60 64 a k + intToRq P60 64 b k := by
  funext k; exact intToF_add (a k) (b k)

private theorem intToRq_natScale_rec (s : Nat) (a : Fin 64 → Int) :
    intToRq P60 64 (fun k => (s : Int) * a k) =
      fun k => (Fin.ofNat P60 s : F) * intToRq P60 64 a k := by
  funext k
  change intToF ((s : Int) * a k) = (Fin.ofNat P60 s : F) * intToF (a k)
  rw [intToF_mul, intToF_natCast]

private theorem intToRq_mulPoly64Int_rec (a b : Fin 64 → Int) :
    intToRq P60 64 (mulPoly64Int a b) =
      mulRq P60 64 (intToRq P60 64 a) (intToRq P60 64 b) := by
  funext k
  change intToF (mulPoly64Int a b k) = mulRq P60 64 (fun i => intToF (a i)) (fun i => intToF (b i)) k
  unfold mulPoly64Int mulRq
  rw [intToF_sumR]
  apply sumFq_congr; intro i _
  dsimp only
  split
  · exact intToF_mul _ _
  · rw [intToF_neg, intToF_mul]

private def twist2 (z : F) (m k : Nat) : F :=
  if m = k then 1 else if m = k + 8 then z else 0

private def twist3 (z : F) (m k : Nat) : F :=
  if m = k then 1 else if m = k + 8 then z else if m = k + 16 then z * z else 0

private theorem mulSlot_eq_twist2 (z : F) (a b : SlotRing P60 8) (k : Fin 8) :
    mulSlot P60 8 z a b k =
      sumFq P60 8 (fun i => sumFq P60 8 (fun j =>
        a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
          twist2 z (i + j) k.val)) := by
  have hm := congrFun (ntt16_slot8_mul_sound.2.2.1.1 z a b) k
  rw [← hm]
  unfold ntt16MulSlot ntt16Fold
  rw [intt16Coeff_pointwise, intt16Coeff_pointwise, ← sumFq_mul_left, ← sumFq_add]
  apply sumFq_congr; intro i _
  rw [← sumFq_mul_left, ← sumFq_add]
  apply sumFq_congr; intro j _
  unfold twist2
  by_cases h1 : i + j = k.val
  · have h2 : ¬ (i + j = k.val + 8) := by omega
    rw [ite_eq_left h1, ite_eq_right h2, ite_eq_left h1]
    grind only
  · by_cases h2 : i + j = k.val + 8
    · rw [ite_eq_right h1, ite_eq_left h2, ite_eq_right h1, ite_eq_left h2]
      grind only
    · rw [ite_eq_right h1, ite_eq_right h2, ite_eq_right h1, ite_eq_right h2]
      simp only [Lean.Grind.Semiring.mul_zero, Lean.Grind.Semiring.add_zero]

private theorem twist2_contract (z : F) (m l k : Nat) (hm : m < 16) (hl : l < 8) (hk : k < 8) :
    sumFq P60 8 (fun r => twist2 z m r * twist2 z (r + l) k) = twist3 z (m + l) k := by
  by_cases h8 : m < 8
  · have hcongr :
        sumFq P60 8 (fun r => twist2 z m r * twist2 z (r + l) k) =
        sumFq P60 8 (fun r => if r = m then twist2 z (r + l) k else 0) := by
      apply sumFq_congr; intro r _
      unfold twist2
      by_cases hrm : r = m
      · have heq : m = r := hrm.symm
        rw [ite_eq_left heq, ite_eq_left hrm]
        grind only
      · have h1 : ¬ (m = r) := Ne.symm hrm
        have h2 : ¬ (m = r + 8) := by omega
        rw [ite_eq_right h1, ite_eq_right h2, ite_eq_right hrm]
        grind only
    rw [hcongr, sumFq_ite_eq, ite_eq_left h8]
    unfold twist2 twist3
    have hne16 : ¬ (m + l = k + 16) := by omega
    by_cases h1 : m + l = k
    · rw [ite_eq_left h1, ite_eq_left h1]
    · by_cases h2 : m + l = k + 8
      · rw [ite_eq_right h1, ite_eq_left h2, ite_eq_right h1, ite_eq_left h2]
      · rw [ite_eq_right h1, ite_eq_right h2, ite_eq_right h1, ite_eq_right h2, ite_eq_right hne16]
  · have hcongr :
        sumFq P60 8 (fun r => twist2 z m r * twist2 z (r + l) k) =
        sumFq P60 8 (fun r => if r = m - 8 then z * twist2 z (r + l) k else 0) := by
      apply sumFq_congr; intro r hr
      unfold twist2
      by_cases hrm : r = m - 8
      · have h1 : ¬ (m = r) := by omega
        have h2 : m = r + 8 := by omega
        rw [ite_eq_right h1, ite_eq_left h2, ite_eq_left hrm]
      · have h1 : ¬ (m = r) := by omega
        have h2 : ¬ (m = r + 8) := by omega
        rw [ite_eq_right h1, ite_eq_right h2, ite_eq_right hrm]
        grind only
    have hlt8 : m - 8 < 8 := by omega
    rw [hcongr, sumFq_ite_eq, ite_eq_left hlt8]
    unfold twist2 twist3
    have hne0 : ¬ (m + l = k) := by omega
    by_cases h1 : m - 8 + l = k
    · have h1' : m + l = k + 8 := by omega
      rw [ite_eq_left h1, ite_eq_right hne0, ite_eq_left h1']
      grind only
    · have h1' : ¬ (m + l = k + 8) := by omega
      by_cases h2 : m - 8 + l = k + 8
      · have h2' : m + l = k + 16 := by omega
        rw [ite_eq_right h1, ite_eq_left h2, ite_eq_right hne0, ite_eq_right h1', ite_eq_left h2']
      · have h2' : ¬ (m + l = k + 16) := by omega
        rw [ite_eq_right h1, ite_eq_right h2, ite_eq_right hne0, ite_eq_right h1', ite_eq_right h2']
        grind only

private theorem mulSlot_comm_rec (z : F) (a b : SlotRing P60 8) :
    mulSlot P60 8 z a b = mulSlot P60 8 z b a := by
  rw [← ntt16_slot8_mul_sound.2.2.1.1 z a b, ← ntt16_slot8_mul_sound.2.2.1.1 z b a]
  unfold ntt16MulSlot ntt16Pointwise
  congr 1; funext t; grind only

private theorem mulSlot_assoc_rec (z : F) (a b c : SlotRing P60 8) :
    mulSlot P60 8 z (mulSlot P60 8 z a b) c = mulSlot P60 8 z a (mulSlot P60 8 z b c) := by
  funext k
  have hLHS : mulSlot P60 8 z (mulSlot P60 8 z a b) c k =
      sumFq P60 8 (fun i => sumFq P60 8 (fun j => sumFq P60 8 (fun l =>
        a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
          c ⟨l % 8, Nat.mod_lt _ (by decide)⟩ * twist3 z (i + j + l) k.val))) := by
    rw [mulSlot_eq_twist2]
    have hstep :
        sumFq P60 8 (fun r => sumFq P60 8 (fun l =>
          mulSlot P60 8 z a b ⟨r % 8, Nat.mod_lt _ (by decide)⟩ *
            c ⟨l % 8, Nat.mod_lt _ (by decide)⟩ * twist2 z (r + l) k.val)) =
        sumFq P60 8 (fun r => sumFq P60 8 (fun i => sumFq P60 8 (fun j => sumFq P60 8 (fun l =>
          (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
            c ⟨l % 8, Nat.mod_lt _ (by decide)⟩) *
            (twist2 z (i + j) r * twist2 z (r + l) k.val))))) := by
      apply sumFq_congr; intro r hr
      have hfin : (⟨r % 8, Nat.mod_lt _ (by decide)⟩ : Fin 8) = ⟨r, hr⟩ :=
        Fin.ext (Nat.mod_eq_of_lt hr)
      rw [hfin, mulSlot_eq_twist2]
      have hl :
          sumFq P60 8 (fun l =>
            (sumFq P60 8 (fun i => sumFq P60 8 (fun j =>
              a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
                twist2 z (i + j) r))) *
              c ⟨l % 8, Nat.mod_lt _ (by decide)⟩ * twist2 z (r + l) k.val) =
          sumFq P60 8 (fun l => sumFq P60 8 (fun i => sumFq P60 8 (fun j =>
            (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
              c ⟨l % 8, Nat.mod_lt _ (by decide)⟩) *
              (twist2 z (i + j) r * twist2 z (r + l) k.val)))) := by
        apply sumFq_congr; intro l _
        rw [← sumFq_mul_right, ← sumFq_mul_right]
        apply sumFq_congr; intro i _
        rw [← sumFq_mul_right, ← sumFq_mul_right]
        apply sumFq_congr; intro j _; grind only
      rw [hl, sumFq_swap]
      apply sumFq_congr; intro i _
      exact sumFq_swap P60 8 8 _
    rw [hstep, sumFq_swap]
    apply sumFq_congr; intro i hi
    rw [sumFq_swap]
    apply sumFq_congr; intro j hj
    rw [sumFq_swap]
    apply sumFq_congr; intro l hl
    rw [sumFq_mul_left, twist2_contract z (i + j) l k.val (by omega) hl k.isLt]
  have hRHS : mulSlot P60 8 z a (mulSlot P60 8 z b c) k =
      sumFq P60 8 (fun i => sumFq P60 8 (fun j => sumFq P60 8 (fun l =>
        a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
          c ⟨l % 8, Nat.mod_lt _ (by decide)⟩ * twist3 z (i + j + l) k.val))) := by
    rw [mulSlot_eq_twist2]
    apply sumFq_congr; intro i hi
    have hstep :
        sumFq P60 8 (fun r =>
          a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ *
            mulSlot P60 8 z b c ⟨r % 8, Nat.mod_lt _ (by decide)⟩ * twist2 z (i + r) k.val) =
        sumFq P60 8 (fun r => sumFq P60 8 (fun j => sumFq P60 8 (fun l =>
          (a ⟨i % 8, Nat.mod_lt _ (by decide)⟩ * b ⟨j % 8, Nat.mod_lt _ (by decide)⟩ *
            c ⟨l % 8, Nat.mod_lt _ (by decide)⟩) *
            (twist2 z (j + l) r * twist2 z (r + i) k.val)))) := by
      apply sumFq_congr; intro r hr
      have hfin : (⟨r % 8, Nat.mod_lt _ (by decide)⟩ : Fin 8) = ⟨r, hr⟩ :=
        Fin.ext (Nat.mod_eq_of_lt hr)
      rw [hfin, mulSlot_eq_twist2, ← sumFq_mul_left, ← sumFq_mul_right]
      apply sumFq_congr; intro j _
      rw [← sumFq_mul_left, ← sumFq_mul_right]
      apply sumFq_congr; intro l _
      rw [Nat.add_comm i r]; grind only
    rw [hstep, sumFq_swap]
    apply sumFq_congr; intro j hj
    rw [sumFq_swap]
    apply sumFq_congr; intro l hl
    rw [sumFq_mul_left, twist2_contract z (j + l) i k.val (by omega) hi k.isLt,
      show j + l + i = i + j + l by omega]
  exact hLHS.trans hRHS.symm

private theorem mulRq_comm_rec (a b : R60) : mulRq P60 64 a b = mulRq P60 64 b a := by
  have ⟨hleft, _, hmul, _⟩ := p60_eight_slot_splitting 3
  have hslot : rqToSlots P60 8 ZETA16 (mulRq P60 64 a b) =
      rqToSlots P60 8 ZETA16 (mulRq P60 64 b a) := by
    funext j
    rw [hmul a b j, hmul b a j, mulSlot_comm_rec]
  exact (hleft _).symm.trans ((congrArg (slotsToRq P60 8 ZETA16) hslot).trans (hleft _))

private theorem mulRq_assoc_rec (a b c : R60) :
    mulRq P60 64 (mulRq P60 64 a b) c = mulRq P60 64 a (mulRq P60 64 b c) := by
  have ⟨hleft, _, hmul, _⟩ := p60_eight_slot_splitting 3
  have hslot : rqToSlots P60 8 ZETA16 (mulRq P60 64 (mulRq P60 64 a b) c) =
      rqToSlots P60 8 ZETA16 (mulRq P60 64 a (mulRq P60 64 b c)) := by
    funext j
    rw [hmul (mulRq P60 64 a b) c j, hmul a b j, hmul a (mulRq P60 64 b c) j, hmul b c j,
      mulSlot_assoc_rec]
  exact (hleft _).symm.trans ((congrArg (slotsToRq P60 8 ZETA16) hslot).trans (hleft _))

private theorem mulRq_add_right_rec (a x y : R60) :
    mulRq P60 64 a (fun k => x k + y k) = fun k => mulRq P60 64 a x k + mulRq P60 64 a y k := by
  funext k; unfold mulRq; rw [← sumFq_add]
  apply sumFq_congr; intro i _; dsimp only; split <;> grind only

private theorem mulRq_scalar_right_rec (s : F) (a x : R60) :
    mulRq P60 64 a (fun k => s * x k) = fun k => s * mulRq P60 64 a x k := by
  funext k; unfold mulRq; rw [← sumFq_mul_left]
  apply sumFq_congr; intro i _; dsimp only; split <;> grind only

private theorem dotR60_add_rec {width : Nat} (row x y : Fin width → R60) :
    dotR60 row (fun col k => x col k + y col k) =
      fun k => dotR60 row x k + dotR60 row y k := by
  funext k; unfold dotR60
  have aux : ∀ l : List (Fin width),
      l.foldr (fun col acc => mulRq P60 64 (row col) (fun j => x col j + y col j) k + acc) (0 : F) =
      l.foldr (fun col acc => mulRq P60 64 (row col) (x col) k + acc) (0 : F) +
      l.foldr (fun col acc => mulRq P60 64 (row col) (y col) k + acc) (0 : F) := by
    intro l; induction l with
    | nil => simp only [List.foldr_nil]; decide
    | cons col ls ih =>
      rw [List.foldr_cons, List.foldr_cons, List.foldr_cons, ih, mulRq_add_right_rec]
      grind only
  exact aux (List.finRange width)

private theorem dotR60_scalar_rec {width : Nat} (s : F) (row x : Fin width → R60) :
    dotR60 row (fun col k => s * x col k) = fun k => s * dotR60 row x k := by
  funext k; unfold dotR60
  have aux : ∀ l : List (Fin width),
      l.foldr (fun col acc => mulRq P60 64 (row col) (fun j => s * x col j) k + acc) (0 : F) =
      s * l.foldr (fun col acc => mulRq P60 64 (row col) (x col) k + acc) (0 : F) := by
    intro l; induction l with
    | nil => simp only [List.foldr_nil]; grind only
    | cons col ls ih =>
      rw [List.foldr_cons, List.foldr_cons, ih, mulRq_scalar_right_rec]
      grind only
  exact aux (List.finRange width)

private theorem dotR60_scale_rec {width : Nat} (s : R60) (row x : Fin width → R60) :
    dotR60 row (fun col => mulRq P60 64 s (x col)) = mulRq P60 64 s (dotR60 row x) := by
  have aux : ∀ l : List (Fin width),
      (fun k => l.foldr (fun col acc => mulRq P60 64 (row col) (mulRq P60 64 s (x col)) k + acc) (0 : F)) =
      mulRq P60 64 s (fun k => l.foldr (fun col acc => mulRq P60 64 (row col) (x col) k + acc) (0 : F)) := by
    intro l; induction l with
    | nil =>
      funext k
      change (0 : F) = mulRq P60 64 s (fun _ => (0 : F)) k
      unfold mulRq
      have h0 : sumFq P60 64 (fun i =>
          let j := if i ≤ k.val then k.val - i else k.val + 64 - i
          let term := s ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * (0 : F)
          if i ≤ k.val then term else -term) = sumFq P60 64 (fun _ => (0 : F)) := by
        apply sumFq_congr; intro i _; dsimp only; split <;> grind only
      rw [h0, sumFq_zero_fn]
    | cons col ls ih =>
      funext k
      have h1 :
          mulRq P60 64 (row col) (mulRq P60 64 s (x col)) =
          mulRq P60 64 s (mulRq P60 64 (row col) (x col)) := by
        rw [← mulRq_assoc_rec, mulRq_comm_rec (row col) s, mulRq_assoc_rec]
      have h2 := congrFun (mulRq_add_right_rec s
        (mulRq P60 64 (row col) (x col))
        (fun j => ls.foldr (fun c acc => mulRq P60 64 (row c) (x c) j + acc) 0)) k
      simp only [List.foldr_cons]
      rw [congrFun h1 k, congrFun ih k, ← h2]
  exact aux (List.finRange width)

/-! ### Balanced digits in base `2h` -/

/-- Balanced low digit in `[-h, h - 1]` modulo `2h`. -/
def balDigitLo (h : Nat) (x : Int) : Int :=
  (x + (h : Int)) % ((2 * h : Nat) : Int) - (h : Int)

/-- Balanced high quotient `⌊(x + h) / (2h)⌋`. -/
def balDigitHi (h : Nat) (x : Int) : Int :=
  (x + (h : Int)) / ((2 * h : Nat) : Int)

/-- The balanced digits recombine to `x` for every integer `x` and every `h`. -/
private theorem balDigit_recon (h : Nat) (x : Int) :
    balDigitLo h x + ((2 * h : Nat) : Int) * balDigitHi h x = x := by
  unfold balDigitLo balDigitHi
  have hdm := Int.emod_add_mul_ediv (x + (h : Int)) ((2 * h : Nat) : Int)
  omega

/-- **Contraction of the balanced digits.** For an integer of magnitude at most `N`, with no
other assumption, the low digit has magnitude at most `h` and the high digit at most
`(N + h) / (2h)`. -/
theorem balDigit_contraction (h : Nat) (hh : 0 < h) (x : Int) (N : Nat) (hx : x.natAbs ≤ N) :
    balDigitLo h x + ((2 * h : Nat) : Int) * balDigitHi h x = x ∧
    (balDigitLo h x).natAbs ≤ h ∧
    (balDigitHi h x).natAbs ≤ (N + h) / (2 * h) := by
  let d : Int := ((2 * h : Nat) : Int)
  have hd : 0 < d := by dsimp only [d]; omega
  have hd2 : d = 2 * (h : Int) := by dsimp only [d]; omega
  have hnn : 0 ≤ (x + (h : Int)) % d := Int.emod_nonneg _ (by omega)
  have hlt : (x + (h : Int)) % d < d := Int.emod_lt_of_pos _ hd
  refine ⟨balDigit_recon h x, ?_, ?_⟩
  · unfold balDigitLo
    change ((x + (h : Int)) % d - (h : Int)).natAbs ≤ h
    omega
  · unfold balDigitHi
    change ((x + (h : Int)) / d).natAbs ≤ (N + h) / (2 * h)
    have hM := Nat.div_add_mod (N + h) (2 * h)
    have hR := Nat.mod_lt (N + h) (show 0 < 2 * h by omega)
    have hcast : ((2 * h * ((N + h) / (2 * h)) : Nat) : Int) =
        (((N + h) / (2 * h) : Nat) : Int) * d := by
      rw [Int.natCast_mul, Int.mul_comm]
    have hup : (x + (h : Int)) / d < (((N + h) / (2 * h) : Nat) : Int) + 1 := by
      apply Int.ediv_lt_of_lt_mul hd
      rw [Int.add_mul, Int.one_mul, ← hcast]
      omega
    have hlo : -(((N + h) / (2 * h) : Nat) : Int) ≤ (x + (h : Int)) / d := by
      apply Int.le_ediv_of_mul_le hd
      rw [Int.neg_mul, ← hcast]
      omega
    omega

/-- A commitment instance: the target `U ∈ R_60^rank`. -/
structure LatticeAccInst (rank : Nat) where
  U : Fin rank → R60

/-- The decider: `A * W = U` in `R_60^rank` and `‖W‖₂² ≤ B_acc_sq` over the integers. -/
def AccDecides {rank width : Nat} (A : Fin rank → Fin width → R60) (B_acc_sq : Nat)
    (inst : LatticeAccInst rank) (W : Fin width → Fin 64 → Int) : Prop :=
  (∀ r : Fin rank, dotR60 (A r) (vecToR60 W) = inst.U r) ∧
  normSqVec W ≤ (B_acc_sq : Int)

/-- Output of one norm-reset fold. -/
structure NormResetFoldOut (rank width : Nat) where
  T0 : Fin rank → R60
  T1 : Fin rank → R60
  D0 : Fin width → Fin 64 → Int
  D1 : Fin width → Fin 64 → Int
  instNext : LatticeAccInst rank
  WNext : Fin width → Fin 64 → Int

/-- One norm-reset fold as the prover computes it: `W_fold = W0 + q * W1` over the integers,
balanced digits `W_fold = D0 + 2h * D1`, images `T_m = A * D_m`, next target
`U_next = T0 + q' * T1` and next witness `W_next = D0 + q' * D1`. -/
def normResetFold {rank width : Nat}
    (A : Fin rank → Fin width → R60) (h : Nat)
    (_inst0 : LatticeAccInst rank) (W0 : Fin width → Fin 64 → Int)
    (_inst1 : LatticeAccInst rank) (W1 : Fin width → Fin 64 → Int)
    (q q' : PM.Poly) : NormResetFoldOut rank width :=
  let Wfold : Fin width → Fin 64 → Int := fun col k => W0 col k + mulPoly64Int q (W1 col) k
  let D0 : Fin width → Fin 64 → Int := fun col k => balDigitLo h (Wfold col k)
  let D1 : Fin width → Fin 64 → Int := fun col k => balDigitHi h (Wfold col k)
  let T0 : Fin rank → R60 := fun r => dotR60 (A r) (vecToR60 D0)
  let T1 : Fin rank → R60 := fun r => dotR60 (A r) (vecToR60 D1)
  let c' : R60 := intToRq P60 64 q'
  let Unext : Fin rank → R60 := fun r k => T0 r k + mulRq P60 64 c' (T1 r) k
  let Wnext : Fin width → Fin 64 → Int := fun col k => D0 col k + mulPoly64Int q' (D1 col) k
  ⟨T0, T1, D0, D1, ⟨Unext⟩, Wnext⟩

/-- The two target equations of a fold, the only relations between the public targets:
`T0 + 2h * T1 = U0 + c * U1` and `U_next = T0 + c' * T1` in `R_60^rank`. They mention no
witness. -/
def AccFoldCheck {rank : Nat} (h : Nat) (c c' : R60)
    (inst0 inst1 : LatticeAccInst rank) (T0 T1 : Fin rank → R60)
    (instNext : LatticeAccInst rank) : Prop :=
  (∀ r k, T0 r k + (Fin.ofNat P60 (2 * h) : F) * T1 r k =
    inst0.U r k + mulRq P60 64 c (inst1.U r) k) ∧
  (∀ r k, instNext.U r k = T0 r k + mulRq P60 64 c' (T1 r) k)

/-- `T`-fold iteration of `normResetFold` from `(u0, W0)`, absorbing `(uStep t, zStep t)`. -/
def iterNormResetFold {rank width : Nat}
    (A : Fin rank → Fin width → R60) (h : Nat)
    (u0 : LatticeAccInst rank) (W0 : Fin width → Fin 64 → Int)
    (uStep : Nat → LatticeAccInst rank) (zStep : Nat → Fin width → Fin 64 → Int)
    (qStep qReset : Nat → PM.Poly) :
    Nat → LatticeAccInst rank × (Fin width → Fin 64 → Int)
  | 0 => (u0, W0)
  | t + 1 =>
    let prev := iterNormResetFold A h u0 W0 uStep zStep qStep qReset t
    let out := normResetFold A h prev.1 prev.2 (uStep t) (zStep t) (qStep t) (qReset t)
    (out.instNext, out.WNext)

/-- Bound on the next witness after one fold: the accumulator has magnitude at most `N0`, the
absorbed opening at most `N1`, both coins have `l1` norm at most `L`. -/
def resetBound (h L N0 N1 : Nat) : Nat := h + L * ((N0 + L * N1 + h) / (2 * h))

/-- `T`-fold iteration of `resetBound` with absorbed openings of magnitude at most `Nin`. -/
def iterResetBound (h L N0 Nin : Nat) : Nat → Nat
  | 0 => N0
  | t + 1 => resetBound h L (iterResetBound h L N0 Nin t) Nin

private theorem resetBound_mono (h L N0 N0' N1 : Nat) (hle : N0 ≤ N0') :
    resetBound h L N0 N1 ≤ resetBound h L N0' N1 := by
  unfold resetBound
  exact Nat.add_le_add_left (Nat.mul_le_mul_left L (Nat.div_le_div_right (by omega))) h

private theorem iterResetBound_mono (h L N0 N0' Nin : Nat) (hle : N0 ≤ N0') (T : Nat) :
    iterResetBound h L N0 Nin T ≤ iterResetBound h L N0' Nin T := by
  induction T with
  | zero => exact hle
  | succ t ih => exact resetBound_mono h L _ _ Nin ih

/-! ### The two target equations hold for every opening -/

/-- **The equations of a fold do not depend on shortness.** For ANY integer openings `W0`,
`W1` of the two targets, with no norm bound, the fold computed from them satisfies both target
equations, and the next witness opens the next target. -/
theorem norm_reset_equations_hold_for_any_opening {rank width : Nat}
    (A : Fin rank → Fin width → R60) (h : Nat)
    (inst0 inst1 : LatticeAccInst rank) (W0 W1 : Fin width → Fin 64 → Int) (q q' : PM.Poly)
    (hA0 : ∀ r, dotR60 (A r) (vecToR60 W0) = inst0.U r)
    (hA1 : ∀ r, dotR60 (A r) (vecToR60 W1) = inst1.U r) :
    let out := normResetFold A h inst0 W0 inst1 W1 q q'
    AccFoldCheck h (intToRq P60 64 q) (intToRq P60 64 q') inst0 inst1
      out.T0 out.T1 out.instNext ∧
    (∀ r, dotR60 (A r) (vecToR60 out.WNext) = out.instNext.U r) := by
  dsimp only [normResetFold]
  let Wfold : Fin width → Fin 64 → Int := fun col k => W0 col k + mulPoly64Int q (W1 col) k
  let D0 : Fin width → Fin 64 → Int := fun col k => balDigitLo h (Wfold col k)
  let D1 : Fin width → Fin 64 → Int := fun col k => balDigitHi h (Wfold col k)
  let T0 : Fin rank → R60 := fun r => dotR60 (A r) (vecToR60 D0)
  let T1 : Fin rank → R60 := fun r => dotR60 (A r) (vecToR60 D1)
  let c : R60 := intToRq P60 64 q
  let c' : R60 := intToRq P60 64 q'
  let Unext : Fin rank → R60 := fun r k => T0 r k + mulRq P60 64 c' (T1 r) k
  let Wnext : Fin width → Fin 64 → Int := fun col k => D0 col k + mulPoly64Int q' (D1 col) k
  have hCheck1 : ∀ r k,
      T0 r k + (Fin.ofNat P60 (2 * h) : F) * T1 r k =
        inst0.U r k + mulRq P60 64 c (inst1.U r) k := by
    intro r k
    have hLHS :
        (fun j => T0 r j + (Fin.ofNat P60 (2 * h) : F) * T1 r j) =
        dotR60 (A r) (vecToR60 Wfold) := by
      have h1 := dotR60_scalar_rec (Fin.ofNat P60 (2 * h) : F) (A r) (vecToR60 D1)
      have h2 := dotR60_add_rec (A r) (vecToR60 D0)
        (fun col j => (Fin.ofNat P60 (2 * h) : F) * vecToR60 D1 col j)
      have hvec : (fun col j => vecToR60 D0 col j + (Fin.ofNat P60 (2 * h) : F) * vecToR60 D1 col j) =
          vecToR60 Wfold := by
        funext col j
        change intToF (D0 col j) + (Fin.ofNat P60 (2 * h) : F) * intToF (D1 col j) =
          intToF (Wfold col j)
        rw [← balDigit_recon h (Wfold col j), intToF_add, intToF_mul, intToF_natCast]
      rw [← hvec, h2]
      funext j
      exact congrArg (T0 r j + ·) (congrFun h1 j).symm
    have hRHS :
        (fun j => inst0.U r j + mulRq P60 64 c (inst1.U r) j) =
        dotR60 (A r) (vecToR60 Wfold) := by
      have h1 := dotR60_scale_rec c (A r) (vecToR60 W1)
      have h2 := dotR60_add_rec (A r) (vecToR60 W0) (fun col => mulRq P60 64 c (vecToR60 W1 col))
      have hvec : (fun col j => vecToR60 W0 col j + mulRq P60 64 c (vecToR60 W1 col) j) =
          vecToR60 Wfold := by
        funext col
        unfold vecToR60 c
        rw [← intToRq_mulPoly64Int_rec q (W1 col), ← intToRq_add_rec]
      rw [← hA0 r, ← hA1 r, ← h1, ← h2, hvec]
    exact congrFun (hLHS.trans hRHS.symm) k
  have hAnext : ∀ r, dotR60 (A r) (vecToR60 Wnext) = Unext r := by
    intro r
    have h1 := dotR60_scale_rec c' (A r) (vecToR60 D1)
    have h2 := dotR60_add_rec (A r) (vecToR60 D0) (fun col => mulRq P60 64 c' (vecToR60 D1 col))
    have hvec : (fun col j => vecToR60 D0 col j + mulRq P60 64 c' (vecToR60 D1 col) j) =
        vecToR60 Wnext := by
      funext col
      unfold vecToR60 c'
      rw [← intToRq_mulPoly64Int_rec q' (D1 col), ← intToRq_add_rec]
    rw [← hvec, h2]
    funext j
    exact congrArg (T0 r j + ·) (congrFun h1 j)
  exact ⟨⟨hCheck1, fun _ _ => rfl⟩, hAnext⟩

/-- **Contraction of one fold, for arbitrary input norms.** If the accumulator witness has
magnitude at most `N0`, the absorbed opening at most `N1`, and both coins have `l1` norm at
most `L`, the low digits have magnitude at most `h`, the high digits at most
`(N0 + L * N1 + h) / (2h)`, and the next witness at most `resetBound h L N0 N1`. Neither
opening is assumed short. -/
theorem norm_reset_contraction {rank width : Nat}
    (A : Fin rank → Fin width → R60) (h L N0 N1 : Nat) (hh : 0 < h)
    (inst0 inst1 : LatticeAccInst rank) (W0 W1 : Fin width → Fin 64 → Int) (q q' : PM.Poly)
    (hW0 : ∀ col k, (W0 col k).natAbs ≤ N0) (hW1 : ∀ col k, (W1 col k).natAbs ≤ N1)
    (hq : polyL1 q ≤ L) (hq' : polyL1 q' ≤ L) :
    let out := normResetFold A h inst0 W0 inst1 W1 q q'
    (∀ col k, (out.D0 col k).natAbs ≤ h) ∧
    (∀ col k, (out.D1 col k).natAbs ≤ (N0 + L * N1 + h) / (2 * h)) ∧
    (∀ col k, (out.WNext col k).natAbs ≤ resetBound h L N0 N1) := by
  dsimp only [normResetFold]
  have hfold : ∀ col k, (W0 col k + mulPoly64Int q (W1 col) k).natAbs ≤ N0 + L * N1 := by
    intro col k
    have hm := mulPoly64Int_l1_bound q (W1 col) L N1 hq (hW1 col) k
    exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add (hW0 col k) hm)
  have hdig := fun col k =>
    balDigit_contraction h hh (W0 col k + mulPoly64Int q (W1 col) k) (N0 + L * N1) (hfold col k)
  refine ⟨fun col k => (hdig col k).2.1, fun col k => (hdig col k).2.2, fun col k => ?_⟩
  have hm := mulPoly64Int_l1_bound q'
    (fun j => balDigitHi h (W0 col j + mulPoly64Int q (W1 col) j)) L
    ((N0 + L * N1 + h) / (2 * h)) hq' (fun j => (hdig col j).2.2) k
  exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add (hdig col k).2.1 hm)

/-! ### The honest fold keeps its norm -/

/-- **Invariant of the honest fold.** This is a statement about a prover that holds short
openings; it says nothing about a verifier. Let the accumulator witness have magnitude at most
`B_acc` and the absorbed opening at most `B_in`, with coins of `l1` norm at most `L_q`. If
`(1 + L_q) * h ≤ B_acc` and `B_acc + L_q * B_in ≤ 2h² - h`, the fold satisfies both target
equations and the next witness again has magnitude at most `B_acc`, hence squared norm at
most `B_acc_sq` when `width * 64 * B_acc² ≤ B_acc_sq`. -/
theorem norm_reset_honest_fold_invariant {rank width : Nat}
    (A : Fin rank → Fin width → R60) (h L_q B_acc B_in B_acc_sq : Nat)
    (hh : 0 < h) (hInv : (1 + L_q) * h ≤ B_acc)
    (hRoom : B_acc + L_q * B_in ≤ 2 * h * h - h)
    (hSq : width * 64 * (B_acc * B_acc) ≤ B_acc_sq)
    (inst0 inst1 : LatticeAccInst rank) (W0 W1 : Fin width → Fin 64 → Int) (q q' : PM.Poly)
    (hA0 : ∀ r, dotR60 (A r) (vecToR60 W0) = inst0.U r)
    (hA1 : ∀ r, dotR60 (A r) (vecToR60 W1) = inst1.U r)
    (hB0 : ∀ col k, (W0 col k).natAbs ≤ B_acc)
    (hB1 : ∀ col k, (W1 col k).natAbs ≤ B_in)
    (hq : polyL1 q ≤ L_q) (hq' : polyL1 q' ≤ L_q) :
    let out := normResetFold A h inst0 W0 inst1 W1 q q'
    AccFoldCheck h (intToRq P60 64 q) (intToRq P60 64 q') inst0 inst1
      out.T0 out.T1 out.instNext ∧
    (∀ col k, (out.WNext col k).natAbs ≤ B_acc) ∧
    AccDecides A B_acc_sq out.instNext out.WNext := by
  intro out
  have heq := norm_reset_equations_hold_for_any_opening A h inst0 inst1 W0 W1 q q' hA0 hA1
  have hcon := norm_reset_contraction A h L_q B_acc B_in hh inst0 inst1 W0 W1 q q'
    hB0 hB1 hq hq'
  have hhh : h ≤ 2 * h * h := by
    have h2 : 1 * h ≤ (2 * h) * h := Nat.mul_le_mul_right h (by omega)
    omega
  have hdiv : (B_acc + L_q * B_in + h) / (2 * h) ≤ h :=
    Nat.div_le_of_le_mul (by omega)
  have hbound : resetBound h L_q B_acc B_in ≤ B_acc := by
    unfold resetBound
    have h1 : L_q * ((B_acc + L_q * B_in + h) / (2 * h)) ≤ L_q * h := Nat.mul_le_mul_left _ hdiv
    have h2 : h + L_q * h = (1 + L_q) * h := by rw [Nat.add_mul, Nat.one_mul]
    omega
  have hinf : ∀ col k, (out.WNext col k).natAbs ≤ B_acc :=
    fun col k => Nat.le_trans (hcon.2.2 col k) hbound
  have hNorm : normSqVec out.WNext ≤ (B_acc_sq : Int) :=
    Int.le_trans (normSqVec_le_of_inf out.WNext B_acc hinf) (Int.ofNat_le.mpr hSq)
  exact ⟨heq.1, hinf, ⟨heq.2, hNorm⟩⟩

/-- The honest invariant over any number of folds. -/
theorem iter_norm_reset_honest_invariant {rank width : Nat}
    (A : Fin rank → Fin width → R60) (h L_q B_acc B_in B_acc_sq : Nat)
    (hh : 0 < h) (hInv : (1 + L_q) * h ≤ B_acc)
    (hRoom : B_acc + L_q * B_in ≤ 2 * h * h - h)
    (hSq : width * 64 * (B_acc * B_acc) ≤ B_acc_sq)
    (u0 : LatticeAccInst rank) (W0 : Fin width → Fin 64 → Int)
    (uStep : Nat → LatticeAccInst rank) (zStep : Nat → Fin width → Fin 64 → Int)
    (qStep qReset : Nat → PM.Poly)
    (hAcc0 : AccDecides A B_acc_sq u0 W0)
    (hW0 : ∀ col k, (W0 col k).natAbs ≤ B_acc)
    (hStepA : ∀ t r, dotR60 (A r) (vecToR60 (zStep t)) = (uStep t).U r)
    (hStepInf : ∀ t col k, (zStep t col k).natAbs ≤ B_in)
    (hLq : ∀ t, polyL1 (qStep t) ≤ L_q) (hLq' : ∀ t, polyL1 (qReset t) ≤ L_q) (T : Nat) :
    let tip := iterNormResetFold A h u0 W0 uStep zStep qStep qReset T
    (∀ col k, (tip.2 col k).natAbs ≤ B_acc) ∧ AccDecides A B_acc_sq tip.1 tip.2 := by
  induction T with
  | zero => exact ⟨hW0, hAcc0⟩
  | succ t ih =>
    obtain ⟨hPrevInf, hPrevAcc⟩ := ih
    have hStep := norm_reset_honest_fold_invariant A h L_q B_acc B_in B_acc_sq
      hh hInv hRoom hSq
      (iterNormResetFold A h u0 W0 uStep zStep qStep qReset t).1 (uStep t)
      (iterNormResetFold A h u0 W0 uStep zStep qStep qReset t).2 (zStep t)
      (qStep t) (qReset t)
      hPrevAcc.1 (hStepA t) hPrevInf (hStepInf t) (hLq t) (hLq' t)
    exact ⟨hStep.2.1, hStep.2.2⟩

/-- **The parameters the native fold ran** (`h = 2^21`, quinary coins on 64 coefficients with
`l1` norm at most `128`, accumulator and output bound `129 * 2^21 = 270,532,608`, absorbed
openings of magnitude at most `17 * 2^31`):

1. `(1 + 128) * 2^21 = 129 * 2^21`: the output bound is the accumulator bound, `hInv`.
2. `129 * 2^21 + 128 * (17 * 2^31) ≤ 2h² - h`: `hRoom` for an accumulator below the output
   bound and one absorbed opening below the input bound.
3. `129 * (17 * 2^31) ≤ 2h² - h`: the stronger inequality the Rust asserted, with the input
   bound on both sides of the fold.
4. `129 * 2^21 ≤ 17 * 2^31`: an accumulator is itself a legal input.
5. `129 * (17 * 2^31) < P60 / 2`: `W_fold` does not wrap modulo `P60`. -/
theorem norm_reset_parameters_as_run :
    (1 + 128) * 2 ^ 21 = 129 * 2 ^ 21 ∧
    129 * 2 ^ 21 + 128 * (17 * 2 ^ 31) ≤ 2 * 2 ^ 21 * 2 ^ 21 - 2 ^ 21 ∧
    129 * (17 * 2 ^ 31) ≤ 2 * 2 ^ 21 * 2 ^ 21 - 2 ^ 21 ∧
    129 * 2 ^ 21 ≤ 17 * 2 ^ 31 ∧
    129 * (17 * 2 ^ 31) < P60 / 2 := by
  decide

/-- The honest invariant at the parameters the native fold ran. -/
theorem norm_reset_honest_fold_invariant_as_run {rank width : Nat}
    (A : Fin rank → Fin width → R60)
    (inst0 inst1 : LatticeAccInst rank) (W0 W1 : Fin width → Fin 64 → Int) (q q' : PM.Poly)
    (hA0 : ∀ r, dotR60 (A r) (vecToR60 W0) = inst0.U r)
    (hA1 : ∀ r, dotR60 (A r) (vecToR60 W1) = inst1.U r)
    (hB0 : ∀ col k, (W0 col k).natAbs ≤ 129 * 2 ^ 21)
    (hB1 : ∀ col k, (W1 col k).natAbs ≤ 17 * 2 ^ 31)
    (hq : polyL1 q ≤ 128) (hq' : polyL1 q' ≤ 128) :
    let out := normResetFold A (2 ^ 21) inst0 W0 inst1 W1 q q'
    AccFoldCheck (2 ^ 21) (intToRq P60 64 q) (intToRq P60 64 q') inst0 inst1
      out.T0 out.T1 out.instNext ∧
    (∀ col k, (out.WNext col k).natAbs ≤ 129 * 2 ^ 21) ∧
    AccDecides A (width * 64 * (129 * 2 ^ 21 * (129 * 2 ^ 21))) out.instNext out.WNext :=
  norm_reset_honest_fold_invariant A (2 ^ 21) 128 (129 * 2 ^ 21) (17 * 2 ^ 31) _
    (by decide) (by decide) (by decide) (Nat.le_refl _)
    inst0 inst1 W0 W1 q q' hA0 hA1 hB0 hB1 hq hq'

/-! ### Linear unmixing of two forks, given the openings -/

/-- **Unmixing of the reset targets, GIVEN digit openings.** Linear algebra over `R_60`. The
hypotheses include integer vectors `D0`, `D1` of magnitude at most `B_d` that already satisfy
`A * (D0 + c' * D1) = T0 + c' * T1` for two distinct quinary `c'`. The conclusion separates
the two equations and recombines `D0 + 2h * D1`. Nothing here obtains `D0`, `D1` from two
accepting responses: the inverse of a difference of quinary coins is not short. -/
theorem reset_targets_unmix_given_digit_openings {rank width : Nat}
    (A : Fin rank → Fin width → R60)
    (h B_d : Nat) (D0 D1 : Fin width → Fin 64 → Int)
    (T0 T1 U_fold : Fin rank → R60) (q'₀ q'₁ : PM.Poly)
    (hq0 : PM.short q'₀) (hq1 : PM.short q'₁) (hne : q'₀ ≠ q'₁)
    (hD0 : ∀ col k, (D0 col k).natAbs ≤ B_d)
    (hD1 : ∀ col k, (D1 col k).natAbs ≤ B_d)
    (hFold : ∀ r k, T0 r k + (Fin.ofNat P60 (2 * h) : F) * T1 r k = U_fold r k)
    (h2fork : ∀ q' ∈ [q'₀, q'₁],
      let c' := intToRq P60 64 q'
      ∀ r : Fin rank,
        dotR60 (A r) (fun col k => vecToR60 D0 col k + mulRq P60 64 c' (vecToR60 D1 col) k) =
          fun k => T0 r k + mulRq P60 64 c' (T1 r) k) :
    let W_rec : Fin width → Fin 64 → Int :=
      fun col k => D0 col k + ((2 * h : Nat) : Int) * D1 col k
    (∀ r, dotR60 (A r) (vecToR60 D0) = T0 r) ∧
    (∀ r, dotR60 (A r) (vecToR60 D1) = T1 r) ∧
    (∀ r, dotR60 (A r) (vecToR60 W_rec) = U_fold r) ∧
    (∀ col k, (W_rec col k).natAbs ≤ (1 + 2 * h) * B_d) := by
  dsimp only
  obtain ⟨hAT0, hAT1⟩ :=
    (two_column_hop_three_fork_sound
      (fun _ => zeroRq P60 64) (fun _ => zeroRq P60 64)
      (vecToR60 D0) (vecToR60 D1)
      (zeroRq P60 64) (zeroRq P60 64) (zeroRq P60 64)).2.2
      A T0 T1 q'₀ q'₁ hq0 hq1 hne h2fork
  refine ⟨hAT0, hAT1, ?_, ?_⟩
  · intro r
    have h1 := dotR60_scalar_rec (Fin.ofNat P60 (2 * h) : F) (A r) (vecToR60 D1)
    have h2 := dotR60_add_rec (A r) (vecToR60 D0)
      (fun col j => (Fin.ofNat P60 (2 * h) : F) * vecToR60 D1 col j)
    have hvec : vecToR60 (fun col k => D0 col k + ((2 * h : Nat) : Int) * D1 col k) =
        (fun col j => vecToR60 D0 col j + (Fin.ofNat P60 (2 * h) : F) * vecToR60 D1 col j) := by
      funext col
      unfold vecToR60
      rw [intToRq_add_rec, intToRq_natScale_rec]
    rw [hvec, h2]
    funext k
    rw [hAT0 r, congrFun h1 k, hAT1 r, hFold r k]
  · intro col k
    have htri := Int.natAbs_add_le (D0 col k) (((2 * h : Nat) : Int) * D1 col k)
    have hmul : (((2 * h : Nat) : Int) * D1 col k).natAbs ≤ 2 * h * B_d := by
      rw [Int.natAbs_mul, Int.natAbs_natCast]
      exact Nat.mul_le_mul_left (2 * h) (hD1 col k)
    have hsum : B_d + 2 * h * B_d = (1 + 2 * h) * B_d := by rw [Nat.add_mul, Nat.one_mul]
    exact Nat.le_trans htri (hsum ▸ Nat.add_le_add (hD0 col k) hmul)

/-- **Unmixing of the fold targets, GIVEN ring openings.** Linear algebra over `R_60`. The
hypotheses include ring vectors `W0`, `z_step` that already satisfy
`A * (W0 + c * z_step) = U_acc + c * U_step` for two distinct quinary `c`. `W0` and `z_step`
are elements of `R_60^width` with no norm, so the conclusion `A * W0 = U_acc` and
`A * z_step = U_step` binds nothing: for a wide `A` every target has such a preimage. -/
theorem fold_targets_unmix_given_ring_openings {rank width : Nat}
    (A : Fin rank → Fin width → R60)
    (W0 z_step : Fin width → R60) (U_acc w_step T_step : Fin rank → R60)
    (c_step : R60) (q₀ q₁ : PM.Poly)
    (hq0 : PM.short q₀) (hq1 : PM.short q₁) (hne : q₀ ≠ q₁) :
    let U_step : Fin rank → R60 := fun r k => w_step r k + mulRq P60 64 c_step (T_step r) k
    (∀ q ∈ [q₀, q₁],
      let c := intToRq P60 64 q
      ∀ r : Fin rank,
        dotR60 (A r) (fun col k => W0 col k + mulRq P60 64 c (z_step col) k) =
          fun k => U_acc r k + mulRq P60 64 c (U_step r) k) →
    (∀ r, dotR60 (A r) W0 = U_acc r) ∧
    (∀ r, dotR60 (A r) z_step = U_step r) := by
  dsimp only
  intro h2fork
  exact (two_column_hop_three_fork_sound
    (fun _ => zeroRq P60 64) (fun _ => zeroRq P60 64)
    W0 z_step
    (zeroRq P60 64) (zeroRq P60 64) (zeroRq P60 64)).2.2
    A U_acc (fun r k => w_step r k + mulRq P60 64 c_step (T_step r) k)
    q₀ q₁ hq0 hq1 hne h2fork

/-! ### The two target equations and a final decider do not bind absorbed claims

A verifier that checks `AccFoldCheck` at every fold and `AccDecides` once at the end does
not learn that the absorbed targets had short openings. `iter_norm_reset_contraction` shows
that the norm of the accumulator witness contracts geometrically whatever was absorbed.
`identity_block_opens_every_target` shows that for a commitment matrix `[A | I]` every target
has an integer opening of magnitude at most `P60 / 2`.
`norm_reset_decider_accepts_every_target` combines them at the parameters the native fold
ran: one target chosen freely, then three honest folds, and the decider accepts at the bound
`129 * 2^21` of an honest accumulator. -/

/-- The equations hold along any chain of folds built from any openings. For every `T` the
`T`-th accumulator witness opens the `T`-th target and the fold from `T` to `T + 1` satisfies
`AccFoldCheck`. -/
theorem iter_norm_reset_equations_hold_for_any_openings {rank width : Nat}
    (A : Fin rank → Fin width → R60) (h : Nat)
    (u0 : LatticeAccInst rank) (W0 : Fin width → Fin 64 → Int)
    (uStep : Nat → LatticeAccInst rank) (zStep : Nat → Fin width → Fin 64 → Int)
    (qStep qReset : Nat → PM.Poly)
    (hA0 : ∀ r, dotR60 (A r) (vecToR60 W0) = u0.U r)
    (hStepA : ∀ t r, dotR60 (A r) (vecToR60 (zStep t)) = (uStep t).U r) (T : Nat) :
    let prev := iterNormResetFold A h u0 W0 uStep zStep qStep qReset T
    let out := normResetFold A h prev.1 prev.2 (uStep T) (zStep T) (qStep T) (qReset T)
    (∀ r, dotR60 (A r) (vecToR60 prev.2) = prev.1.U r) ∧
    AccFoldCheck h (intToRq P60 64 (qStep T)) (intToRq P60 64 (qReset T)) prev.1 (uStep T)
      out.T0 out.T1 out.instNext := by
  have hopen : ∀ t, ∀ r,
      dotR60 (A r) (vecToR60 (iterNormResetFold A h u0 W0 uStep zStep qStep qReset t).2) =
        (iterNormResetFold A h u0 W0 uStep zStep qStep qReset t).1.U r := by
    intro t
    induction t with
    | zero => exact hA0
    | succ t ih =>
      exact (norm_reset_equations_hold_for_any_opening A h
        (iterNormResetFold A h u0 W0 uStep zStep qStep qReset t).1 (uStep t)
        (iterNormResetFold A h u0 W0 uStep zStep qStep qReset t).2 (zStep t)
        (qStep t) (qReset t) ih (hStepA t)).2
  exact ⟨hopen T, (norm_reset_equations_hold_for_any_opening A h
    (iterNormResetFold A h u0 W0 uStep zStep qStep qReset T).1 (uStep T)
    (iterNormResetFold A h u0 W0 uStep zStep qStep qReset T).2 (zStep T)
    (qStep T) (qReset T) (hopen T) (hStepA T)).1⟩

/-- The norm along any chain of folds. If the first witness has magnitude at most `N0`, the
absorbed openings at most `Nin` and the coins `l1` norm at most `L`, the `T`-th accumulator
witness has magnitude at most `iterResetBound h L N0 Nin T`. `N0` is arbitrary. -/
theorem iter_norm_reset_contraction {rank width : Nat}
    (A : Fin rank → Fin width → R60) (h L N0 Nin : Nat) (hh : 0 < h)
    (u0 : LatticeAccInst rank) (W0 : Fin width → Fin 64 → Int)
    (uStep : Nat → LatticeAccInst rank) (zStep : Nat → Fin width → Fin 64 → Int)
    (qStep qReset : Nat → PM.Poly)
    (hW0 : ∀ col k, (W0 col k).natAbs ≤ N0)
    (hStepInf : ∀ t col k, (zStep t col k).natAbs ≤ Nin)
    (hLq : ∀ t, polyL1 (qStep t) ≤ L) (hLq' : ∀ t, polyL1 (qReset t) ≤ L) (T : Nat) :
    ∀ col k, ((iterNormResetFold A h u0 W0 uStep zStep qStep qReset T).2 col k).natAbs ≤
      iterResetBound h L N0 Nin T := by
  induction T with
  | zero => exact hW0
  | succ t ih =>
    exact (norm_reset_contraction A h L _ Nin hh
      (iterNormResetFold A h u0 W0 uStep zStep qStep qReset t).1 (uStep t)
      (iterNormResetFold A h u0 W0 uStep zStep qStep qReset t).2 (zStep t) (qStep t) (qReset t)
      ih (hStepInf t) (hLq t) (hLq' t)).2.2

/-- **Three folds from any norm below `P60 / 2`.** At `h = 2^21`, coins of `l1` norm at most
`128` and absorbed openings of magnitude at most `17 * 2^31`, three folds bring any starting
magnitude `N ≤ P60 / 2` to at most `129 * 2^21`. -/
theorem reset_bound_three_steps_as_run (N : Nat) (hN : N ≤ P60 / 2) :
    iterResetBound (2 ^ 21) 128 N (17 * 2 ^ 31) 3 ≤ 129 * 2 ^ 21 := by
  refine Nat.le_trans (iterResetBound_mono _ _ _ _ _ hN 3) ?_
  decide

/-- One fold that absorbs an opening of magnitude up to `P60 / 2` into an honest accumulator
leaves a witness of magnitude below `P60 / 2`. -/
theorem reset_bound_after_any_opening_as_run :
    resetBound (2 ^ 21) 128 (129 * 2 ^ 21) (P60 / 2) ≤ P60 / 2 := by
  decide

private theorem mulRq_zero_right_rec (a : R60) :
    mulRq P60 64 a (zeroRq P60 64) = zeroRq P60 64 := by
  funext k
  show mulRq P60 64 a (fun _ => (0 : F)) k = (0 : F)
  unfold mulRq
  have h0 : sumFq P60 64 (fun i =>
      let j := if i ≤ k.val then k.val - i else k.val + 64 - i
      let term := a ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * (0 : F)
      if i ≤ k.val then term else -term) = sumFq P60 64 (fun _ => (0 : F)) := by
    apply sumFq_congr; intro i _; dsimp only; split <;> grind only
  rw [h0, sumFq_zero_fn]

private theorem mulRq_one_left_rec (x : R60) : mulRq P60 64 (oneRq P60 64) x = x := by
  funext k
  unfold mulRq
  have hcongr : sumFq P60 64 (fun i =>
      let j := if i ≤ k.val then k.val - i else k.val + 64 - i
      let term := oneRq P60 64 ⟨i % 64, Nat.mod_lt _ (by decide)⟩ *
        x ⟨j % 64, Nat.mod_lt _ (by decide)⟩
      if i ≤ k.val then term else -term) =
      sumFq P60 64 (fun i => if i = 0 then x k else 0) := by
    apply sumFq_congr
    intro i hi
    dsimp only
    by_cases h0 : i = 0
    · subst h0
      have hk : (⟨(if 0 ≤ k.val then k.val - 0 else k.val + 64 - 0) % 64,
          Nat.mod_lt _ (by decide)⟩ : Fin 64) = k := by
        apply Fin.ext
        show (if 0 ≤ k.val then k.val - 0 else k.val + 64 - 0) % 64 = k.val
        rw [ite_eq_left (Nat.zero_le _)]
        have := k.isLt
        omega
      have hone : oneRq P60 64 ⟨0 % 64, Nat.mod_lt _ (by decide)⟩ = (1 : F) := rfl
      rw [hk, hone, ite_eq_left (Nat.zero_le _), ite_eq_left rfl]
      grind only
    · have hzero : oneRq P60 64 ⟨i % 64, Nat.mod_lt _ (by decide)⟩ = (0 : F) := by
        unfold oneRq
        have hne : ¬ (i % 64 = 0) := by omega
        exact ite_eq_right hne
      rw [hzero, ite_eq_right h0]
      split <;> grind only
  rw [hcongr, sumFq_ite_eq]
  rfl

private theorem foldr_single_rec {α : Type} [DecidableEq α] (c0 : α) (f : α → F)
    (hz : ∀ c, c ≠ c0 → f c = 0) :
    ∀ l : List α, l.Nodup →
      l.foldr (fun c acc => f c + acc) 0 = if c0 ∈ l then f c0 else 0 := by
  intro l
  induction l with
  | nil => intro _; rfl
  | cons x xs ih =>
    intro hnd
    obtain ⟨hx, hxs⟩ := List.nodup_cons.mp hnd
    rw [List.foldr_cons, ih hxs]
    by_cases hxc : x = c0
    · subst hxc
      rw [ite_eq_right hx, ite_eq_left List.mem_cons_self]
      grind only
    · have hmem : (c0 ∈ x :: xs) ↔ (c0 ∈ xs) := by
        rw [List.mem_cons]
        constructor
        · rintro (h | h)
          · exact absurd h.symm hxc
          · exact h
        · exact Or.inr
      rw [hz x hxc]
      by_cases hin : c0 ∈ xs
      · rw [ite_eq_left hin, ite_eq_left (hmem.mpr hin)]
        grind only
      · rw [ite_eq_right hin, ite_eq_right (fun h => hin (hmem.mp h))]
        decide

private theorem intToF_centered (x : F) : intToF (centered60 (x.val : Int)) = x := by
  apply Fin.ext
  have hv := intToF_val (centered60 (x.val : Int))
  have hlt : x.val < 1152921504606846577 := x.isLt
  have hc : centered60 (x.val : Int) % (P60 : Int) = (x.val : Int) := by
    unfold centered60
    rw [p60_lit, p60_half_lit]
    split <;> omega
  exact Int.ofNat.inj (hv.trans hc)

/-- **With an identity block every target has an integer opening.** If the last `rank`
columns of `A` are the identity, every `u ∈ R_60^rank` equals `A * X` for an integer vector
`X` of magnitude at most `P60 / 2`: zero on the first `cols` columns and the centered
representative of `u` on the last `rank`. -/
theorem identity_block_opens_every_target {cols rank : Nat}
    (A : Fin rank → Fin (cols + rank) → R60)
    (hId : ∀ r r' : Fin rank,
      A r (Fin.natAdd cols r') = if r = r' then oneRq P60 64 else zeroRq P60 64)
    (u : Fin rank → R60) :
    ∃ X : Fin (cols + rank) → Fin 64 → Int,
      (∀ r, dotR60 (A r) (vecToR60 X) = u r) ∧
      (∀ col k, (X col k).natAbs ≤ P60 / 2) := by
  let X : Fin (cols + rank) → Fin 64 → Int := fun col k =>
    if hc : cols ≤ col.val then
      centered60 ((u ⟨col.val - cols, by have := col.isLt; omega⟩ k).val : Int)
    else 0
  have hXhi : ∀ r' : Fin rank, vecToR60 X (Fin.natAdd cols r') = u r' := by
    intro r'
    funext k
    show intToF (X (Fin.natAdd cols r') k) = u r' k
    have hc : cols ≤ (Fin.natAdd cols r').val := Nat.le_add_right _ _
    have hidx : (⟨(Fin.natAdd cols r').val - cols,
        by have := r'.isLt; show cols + r'.val - cols < rank; omega⟩ : Fin rank) = r' :=
      Fin.ext (by show cols + r'.val - cols = r'.val; omega)
    show intToF (if hc : cols ≤ (Fin.natAdd cols r').val then
      centered60 ((u ⟨(Fin.natAdd cols r').val - cols, _⟩ k).val : Int) else 0) = u r' k
    rw [dite_eq_left hc, hidx]
    exact intToF_centered _
  have hXlo : ∀ col : Fin (cols + rank), ¬ cols ≤ col.val → vecToR60 X col = zeroRq P60 64 := by
    intro col hc
    funext k
    show intToF (if hc : cols ≤ col.val then _ else 0) = (0 : F)
    rw [dite_eq_right hc]
    exact intToF_zero
  refine ⟨X, fun r => ?_, fun col k => ?_⟩
  · funext k
    unfold dotR60
    have hz : ∀ col : Fin (cols + rank), col ≠ Fin.natAdd cols r →
        mulRq P60 64 (A r col) (vecToR60 X col) k = 0 := by
      intro col hne
      by_cases hc : cols ≤ col.val
      · have hcol : col = Fin.natAdd cols ⟨col.val - cols, by have := col.isLt; omega⟩ :=
          Fin.ext (by show col.val = cols + (col.val - cols); omega)
        have hr : ¬ (r = ⟨col.val - cols, by have := col.isLt; omega⟩) := by
          intro he
          apply hne
          rw [hcol, ← he]
        rw [hcol, hId, ite_eq_right hr, mulRq_comm_rec, mulRq_zero_right_rec]
        rfl
      · rw [hXlo col hc, mulRq_zero_right_rec]
        rfl
    rw [foldr_single_rec (Fin.natAdd cols r)
      (fun col => mulRq P60 64 (A r col) (vecToR60 X col) k) hz _ (List.nodup_finRange _),
      ite_eq_left (List.mem_finRange _)]
    show mulRq P60 64 (A r (Fin.natAdd cols r)) (vecToR60 X (Fin.natAdd cols r)) k = u r k
    rw [hId, ite_eq_left rfl, hXhi, mulRq_one_left_rec]
  · show (if hc : cols ≤ col.val then _ else 0 : Int).natAbs ≤ P60 / 2
    split
    · have hlt : (u ⟨col.val - cols, by have := col.isLt; omega⟩ k).val < 1152921504606846577 :=
        (u ⟨col.val - cols, by have := col.isLt; omega⟩ k).isLt
      unfold centered60
      rw [p60_lit, p60_half_lit]
      split <;> omega
    · exact Nat.zero_le _

/-- **A claim with any opening is absorbed and the decider accepts.** Parameters as run:
`h = 2^21`, coins of `l1` norm at most `128`. `(acc, Wacc)` is an honest accumulator of
magnitude at most `129 * 2^21`. `claim` is a target with an integer opening `X` of magnitude
up to `P60 / 2`: `X` is not assumed short. After the fold that absorbs `claim` and three
folds of honest openings of magnitude at most `17 * 2^31`, for all coins:

1. the fold that absorbed `claim` satisfies `AccFoldCheck`;
2. each of the three later folds satisfies `AccFoldCheck`;
3. the final witness has magnitude at most `129 * 2^21`, the bound of an honest accumulator;
4. the decider `AccDecides` accepts the final accumulator at the honest squared-norm bound. -/
theorem norm_reset_decider_accepts_unopened_claim {rank width : Nat}
    (A : Fin rank → Fin width → R60)
    (acc : LatticeAccInst rank) (Wacc : Fin width → Fin 64 → Int)
    (hAcc : ∀ r, dotR60 (A r) (vecToR60 Wacc) = acc.U r)
    (hAccInf : ∀ col k, (Wacc col k).natAbs ≤ 129 * 2 ^ 21)
    (claim : LatticeAccInst rank) (X : Fin width → Fin 64 → Int)
    (hX : ∀ r, dotR60 (A r) (vecToR60 X) = claim.U r)
    (hXInf : ∀ col k, (X col k).natAbs ≤ P60 / 2)
    (uStep : Nat → LatticeAccInst rank) (zStep : Nat → Fin width → Fin 64 → Int)
    (hStepA : ∀ t r, dotR60 (A r) (vecToR60 (zStep t)) = (uStep t).U r)
    (hStepInf : ∀ t col k, (zStep t col k).natAbs ≤ 17 * 2 ^ 31)
    (q q' : PM.Poly) (qStep qReset : Nat → PM.Poly)
    (hq : polyL1 q ≤ 128) (hq' : polyL1 q' ≤ 128)
    (hqs : ∀ t, polyL1 (qStep t) ≤ 128) (hqr : ∀ t, polyL1 (qReset t) ≤ 128) :
    let forged := normResetFold A (2 ^ 21) acc Wacc claim X q q'
    let chain := iterNormResetFold A (2 ^ 21) forged.instNext forged.WNext
      uStep zStep qStep qReset
    AccFoldCheck (2 ^ 21) (intToRq P60 64 q) (intToRq P60 64 q') acc claim
      forged.T0 forged.T1 forged.instNext ∧
    (∀ t, t < 3 →
      let out := normResetFold A (2 ^ 21) (chain t).1 (chain t).2 (uStep t) (zStep t)
        (qStep t) (qReset t)
      AccFoldCheck (2 ^ 21) (intToRq P60 64 (qStep t)) (intToRq P60 64 (qReset t))
        (chain t).1 (uStep t) out.T0 out.T1 out.instNext) ∧
    (∀ col k, ((chain 3).2 col k).natAbs ≤ 129 * 2 ^ 21) ∧
    AccDecides A (width * 64 * (129 * 2 ^ 21 * (129 * 2 ^ 21))) (chain 3).1 (chain 3).2 := by
  intro forged chain
  have hfe := norm_reset_equations_hold_for_any_opening A (2 ^ 21) acc claim Wacc X q q' hAcc hX
  have hfc := norm_reset_contraction A (2 ^ 21) 128 (129 * 2 ^ 21) (P60 / 2) (by decide)
    acc claim Wacc X q q' hAccInf hXInf hq hq'
  have hforgedInf : ∀ col k, (forged.WNext col k).natAbs ≤ P60 / 2 :=
    fun col k => Nat.le_trans (hfc.2.2 col k) reset_bound_after_any_opening_as_run
  have heqs := iter_norm_reset_equations_hold_for_any_openings A (2 ^ 21)
    forged.instNext forged.WNext uStep zStep qStep qReset hfe.2 hStepA
  have hcon := iter_norm_reset_contraction A (2 ^ 21) 128 (P60 / 2) (17 * 2 ^ 31) (by decide)
    forged.instNext forged.WNext uStep zStep qStep qReset hforgedInf hStepInf hqs hqr 3
  have hinf : ∀ col k, ((chain 3).2 col k).natAbs ≤ 129 * 2 ^ 21 :=
    fun col k => Nat.le_trans (hcon col k)
      (reset_bound_three_steps_as_run (P60 / 2) (Nat.le_refl _))
  refine ⟨hfe.1, fun t _ => (heqs t).2, hinf, (heqs 3).1, ?_⟩
  exact normSqVec_le_of_inf (chain 3).2 (129 * 2 ^ 21) hinf

/-- **With an identity block the decider accepts after ANY target is absorbed.** For a
commitment matrix whose last `rank` columns are the identity, every target `claim`, whether
or not it has a short opening, has a prover opening `X` for which the fold that absorbs it and
three later honest folds satisfy every `AccFoldCheck`, and the decider accepts the final
accumulator at the bound of an honest one. Acceptance by the two target equations and a final
decider therefore carries no information about `claim`. -/
theorem norm_reset_decider_accepts_every_target {cols rank : Nat}
    (A : Fin rank → Fin (cols + rank) → R60)
    (hId : ∀ r r' : Fin rank,
      A r (Fin.natAdd cols r') = if r = r' then oneRq P60 64 else zeroRq P60 64)
    (acc : LatticeAccInst rank) (Wacc : Fin (cols + rank) → Fin 64 → Int)
    (hAcc : ∀ r, dotR60 (A r) (vecToR60 Wacc) = acc.U r)
    (hAccInf : ∀ col k, (Wacc col k).natAbs ≤ 129 * 2 ^ 21)
    (claim : LatticeAccInst rank)
    (uStep : Nat → LatticeAccInst rank) (zStep : Nat → Fin (cols + rank) → Fin 64 → Int)
    (hStepA : ∀ t r, dotR60 (A r) (vecToR60 (zStep t)) = (uStep t).U r)
    (hStepInf : ∀ t col k, (zStep t col k).natAbs ≤ 17 * 2 ^ 31)
    (q q' : PM.Poly) (qStep qReset : Nat → PM.Poly)
    (hq : polyL1 q ≤ 128) (hq' : polyL1 q' ≤ 128)
    (hqs : ∀ t, polyL1 (qStep t) ≤ 128) (hqr : ∀ t, polyL1 (qReset t) ≤ 128) :
    ∃ X : Fin (cols + rank) → Fin 64 → Int,
      (∀ r, dotR60 (A r) (vecToR60 X) = claim.U r) ∧
      let forged := normResetFold A (2 ^ 21) acc Wacc claim X q q'
      let chain := iterNormResetFold A (2 ^ 21) forged.instNext forged.WNext
        uStep zStep qStep qReset
      AccFoldCheck (2 ^ 21) (intToRq P60 64 q) (intToRq P60 64 q') acc claim
        forged.T0 forged.T1 forged.instNext ∧
      (∀ t, t < 3 →
        let out := normResetFold A (2 ^ 21) (chain t).1 (chain t).2 (uStep t) (zStep t)
          (qStep t) (qReset t)
        AccFoldCheck (2 ^ 21) (intToRq P60 64 (qStep t)) (intToRq P60 64 (qReset t))
          (chain t).1 (uStep t) out.T0 out.T1 out.instNext) ∧
      (∀ col k, ((chain 3).2 col k).natAbs ≤ 129 * 2 ^ 21) ∧
      AccDecides A ((cols + rank) * 64 * (129 * 2 ^ 21 * (129 * 2 ^ 21)))
        (chain 3).1 (chain 3).2 := by
  obtain ⟨X, hX, hXInf⟩ := identity_block_opens_every_target A hId claim.U
  exact ⟨X, hX, norm_reset_decider_accepts_unopened_claim A acc Wacc hAcc hAccInf claim X hX hXInf
    uStep zStep hStepA hStepInf q q' qStep qReset hq hq' hqs hqr⟩

/-! ## 10. Abstract conditional composition lemmas

Section 11 instantiates the chain interface by replay of the two proofs at each height.
The probabilistic lemmas take per-node failure bounds and allow correlated runs. -/

/-- A proof system on a `K`-ary tree of statements. -/
structure TreeScheme (K : Nat) where
  Stmt : Type
  Wit : Type
  Proof : Type
  VK : Type
  Rel : Stmt → Wit → Prop
  /-- Relation between a node statement and its `K` child statements. -/
  AggStmt : Stmt → (Fin K → Stmt) → Prop
  Verify : VK → Stmt → Proof → Bool

/-- Number of internal nodes `∑_{j < d} K^j` of a `K`-ary tree of depth `d`. -/
def geomNodes (K : Nat) : Nat → Nat
  | 0 => 0
  | d + 1 => 1 + K * geomNodes K d

/-- Exact equality `geomNodes K d = ∑_{j < d} K^j`. -/
theorem geomNodes_eq_sum_pow (K d : Nat) :
    geomNodes K d = (List.range d).foldr (fun j acc => K ^ j + acc) 0 := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [geomNodes, ih]
    have hshift : ∀ n, K * (List.range n).foldr (fun j acc => K ^ j + acc) 0 =
        (List.range n).foldr (fun j acc => K ^ (j + 1) + acc) 0 := by
      intro n
      have aux : ∀ l : List Nat, K * l.foldr (fun j acc => K ^ j + acc) 0 =
          l.foldr (fun j acc => K ^ (j + 1) + acc) 0 := by
        intro l
        induction l with
        | nil => simp
        | cons x xs ihx =>
          simp only [List.foldr_cons, Nat.mul_add, ihx, Nat.pow_succ, Nat.mul_comm (K ^ x) K]
      exact aux (List.range n)
    have hstep : ∀ n,
        1 + (List.range n).foldr (fun j acc => K ^ (j + 1) + acc) 0 =
        (List.range (n + 1)).foldr (fun j acc => K ^ j + acc) 0 := by
      intro n
      induction n with
      | zero => simp
      | succ n ihn =>
        have hfold_snoc : ∀ (l : List Nat) (a : Nat) (f : Nat → Nat),
            (l ++ [a]).foldr (fun j acc => f j + acc) 0 =
            l.foldr (fun j acc => f j + acc) 0 + f a := by
          intro l a f
          induction l with
          | nil => simp
          | cons x xs ihl => simp only [List.cons_append, List.foldr_cons, ihl, Nat.add_assoc]
        rw [List.range_succ, List.range_succ, hfold_snoc, hfold_snoc, ← Nat.add_assoc, ihn]
    rw [hshift d, hstep d]

/-- Closed-form geometric identity `(K - 1) * geomNodes K d + 1 = K ^ d` for `1 ≤ K`. -/
theorem geomNodes_closed (K d : Nat) (hK : 1 ≤ K) :
    (K - 1) * geomNodes K d + 1 = K ^ d := by
  induction d with
  | zero => simp [geomNodes]
  | succ d ih =>
    rw [geomNodes, Nat.mul_add, Nat.mul_one, Nat.pow_succ, Nat.mul_comm (K ^ d) K]
    have hmul : (K - 1) * (K * geomNodes K d) = K * ((K - 1) * geomNodes K d) := by ac_rfl
    have hKmul : K * ((K - 1) * geomNodes K d + 1) = K * K ^ d := congrArg (K * ·) ih
    rw [Nat.mul_add, Nat.mul_one] at hKmul
    omega

/-- Depth-`d` statement-tree binding predicate: `TreeBound P d root leaves` states that
`root` is related through `AggStmt` to the `K^d` leaf statements `leaves`. -/
def TreeBound {K : Nat} (P : TreeScheme K) :
    (d : Nat) → P.Stmt → (Fin (K ^ d) → P.Stmt) → Prop
  | 0, root, leaves => root = leaves ⟨0, by simp⟩
  | d + 1, root, leaves =>
    ∃ childStmts : Fin K → P.Stmt,
      P.AggStmt root childStmts ∧
      ∀ k : Fin K,
        TreeBound P d (childStmts k) (fun i =>
          leaves ⟨k.val * K ^ d + i.val, by
            have hk := k.isLt; have hi := i.isLt
            rw [Nat.pow_succ, Nat.mul_comm (K ^ d) K]
            have h1 : (k.val + 1) * K ^ d ≤ K * K ^ d := Nat.mul_le_mul_right (K ^ d) hk
            rw [Nat.add_mul, Nat.one_mul] at h1
            omega⟩)

/-- The expression `geomNodes K d * ε_outer + K^d * ε_leaf`: one term per internal node and
one per leaf of a depth-`d` tree. -/
def treeBudget (K d : Nat) (ε_outer ε_leaf : Frac) : Frac :=
  ((geomNodes K d : Nat) : Frac) * ε_outer + ((K ^ d : Nat) : Frac) * ε_leaf

/-- **Conditional extraction on a `K`-ary tree.** Assume that an
accepting leaf proof gives a witness or `BreakLeaf`, and that an accepting proof at level
`j + 1` gives `K` accepting child proofs at level `j` or `BreakOuter j`. Then by induction on
the depth, an accepting root at depth `d` gives witnesses for `K^d` leaf statements bound to
the root by `TreeBound`, or one of the assumed exceptions. `BreakLeaf` and `BreakOuter` are
arbitrary predicates. -/
theorem tree_conditional_extraction {K : Nat} (P : TreeScheme K)
    (vk : Nat → P.VK)
    (BreakLeaf : P.Stmt → P.Proof → Prop)
    (BreakOuter : Nat → P.Stmt → P.Proof → Prop)
    (hLeafExt : ∀ s π, P.Verify (vk 0) s π = true →
      (∃ w : P.Wit, P.Rel s w) ∨ BreakLeaf s π)
    (hStepExt : ∀ j s π, P.Verify (vk (j + 1)) s π = true →
      (∃ (cs : Fin K → P.Stmt) (cπ : Fin K → P.Proof),
        P.AggStmt s cs ∧ ∀ k : Fin K, P.Verify (vk j) (cs k) (cπ k) = true) ∨
      BreakOuter j s π) :
    ∀ (d : Nat) (rootStmt : P.Stmt) (rootProof : P.Proof),
      P.Verify (vk d) rootStmt rootProof = true →
      (∃ (leafStmts : Fin (K ^ d) → P.Stmt) (leafWits : Fin (K ^ d) → P.Wit),
          TreeBound P d rootStmt leafStmts ∧
          ∀ i : Fin (K ^ d), P.Rel (leafStmts i) (leafWits i)) ∨
      (∃ s π, BreakLeaf s π) ∨
      (∃ j, j < d ∧ ∃ s π, BreakOuter j s π) := by
  intro d
  induction d with
  | zero =>
    intro s π hok
    rcases hLeafExt s π hok with ⟨w, hw⟩ | hbrk
    · left
      refine ⟨fun _ => s, fun _ => w, rfl, fun _ => hw⟩
    · exact .inr (.inl ⟨s, π, hbrk⟩)
  | succ d ih =>
    intro s π hok
    rcases hStepExt d s π hok with ⟨cs, cπ, hagg, hchildren⟩ | hbrk
    · -- Apply IH to each of the `K` children
      have hch : ∀ k : Fin K,
          (∃ (ls : Fin (K ^ d) → P.Stmt) (lw : Fin (K ^ d) → P.Wit),
            TreeBound P d (cs k) ls ∧ ∀ i, P.Rel (ls i) (lw i)) ∨
          (∃ s' π', BreakLeaf s' π') ∨
          (∃ j, j < d ∧ ∃ s' π', BreakOuter j s' π') :=
        fun k => ih (cs k) (cπ k) (hchildren k)
      by_cases hbreak : (∃ s' π', BreakLeaf s' π') ∨ (∃ j, j < d ∧ ∃ s' π', BreakOuter j s' π')
      · rcases hbreak with hbl | ⟨j, hjd, hbo⟩
        · exact .inr (.inl hbl)
        · exact .inr (.inr ⟨j, Nat.lt_succ_of_lt hjd, hbo⟩)
      · left
        have hall : ∀ k : Fin K,
            ∃ (ls : Fin (K ^ d) → P.Stmt) (lw : Fin (K ^ d) → P.Wit),
              TreeBound P d (cs k) ls ∧ ∀ i, P.Rel (ls i) (lw i) := by
          intro k
          rcases hch k with hgood | hbl | hbo
          · exact hgood
          · exact False.elim (hbreak (.inl hbl))
          · exact False.elim (hbreak (.inr hbo))
        -- Assemble `K` child arrays of length `K^d` into one array of length `K^{d+1}`
        by_cases h0 : K = 0
        · subst h0
          refine ⟨fun i => absurd i.isLt (by simp), fun i => absurd i.isLt (by simp),
            ⟨cs, hagg, fun k => absurd k.isLt (Nat.not_lt_zero _)⟩,
            fun i => absurd i.isLt (by simp)⟩
        have hKpos : 0 < K := Nat.pos_of_ne_zero h0
        have hKdPos : 0 < K ^ d := Nat.pow_pos hKpos
        let childS (k : Fin K) : Fin (K ^ d) → P.Stmt := (hall k).choose
        let childW (k : Fin K) : Fin (K ^ d) → P.Wit := (hall k).choose_spec.choose
        have hChildSpec (k : Fin K) :
            TreeBound P d (cs k) (childS k) ∧ ∀ i, P.Rel (childS k i) (childW k i) :=
          (hall k).choose_spec.choose_spec
        let leafStmts : Fin (K ^ (d + 1)) → P.Stmt := fun idx =>
          let k : Fin K := ⟨idx.val / K ^ d,
            Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.pow_succ K d))⟩
          let i : Fin (K ^ d) := ⟨idx.val % K ^ d, Nat.mod_lt _ hKdPos⟩
          childS k i
        let leafWits : Fin (K ^ (d + 1)) → P.Wit := fun idx =>
          let k : Fin K := ⟨idx.val / K ^ d,
            Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.pow_succ K d))⟩
          let i : Fin (K ^ d) := ⟨idx.val % K ^ d, Nat.mod_lt _ hKdPos⟩
          childW k i
        refine ⟨leafStmts, leafWits, ⟨cs, hagg, fun k => ?_⟩, fun idx => (hChildSpec _).2 _⟩
        have heq : (fun i : Fin (K ^ d) =>
            leafStmts ⟨k.val * K ^ d + i.val, by
              have hk := k.isLt; have hi := i.isLt
              rw [Nat.pow_succ, Nat.mul_comm (K ^ d) K]
              have h1 : (k.val + 1) * K ^ d ≤ K * K ^ d := Nat.mul_le_mul_right (K ^ d) hk
              rw [Nat.add_mul, Nat.one_mul] at h1; omega⟩) = childS k := by
          funext i
          dsimp only [leafStmts]
          have hdiv : (k.val * K ^ d + i.val) / K ^ d = k.val := by
            rw [Nat.add_comm, Nat.add_mul_div_right _ _ hKdPos, Nat.div_eq_of_lt i.isLt, Nat.zero_add]
          have hmod : (k.val * K ^ d + i.val) % K ^ d = i.val := by
            rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt i.isLt]
          have hkEq : (⟨(k.val * K ^ d + i.val) / K ^ d, by
              have h1 : (k.val + 1) * K ^ d ≤ K * K ^ d := Nat.mul_le_mul_right (K ^ d) k.isLt
              rw [Nat.add_mul, Nat.one_mul] at h1
              have hi := i.isLt
              have hcomm : K * K ^ d = K ^ d * K := Nat.mul_comm _ _
              exact Nat.div_lt_of_lt_mul (by omega)⟩ : Fin K) = k := Fin.ext hdiv
          have hiEq : (⟨(k.val * K ^ d + i.val) % K ^ d, Nat.mod_lt _ hKdPos⟩ : Fin (K ^ d)) = i :=
            Fin.ext hmod
          rw [hkEq, hiEq]
        rw [heq]
        exact (hChildSpec k).1
    · exact .inr (.inr ⟨d, Nat.lt_succ_self d, s, π, hbrk⟩)

/-- **Arithmetic on the definition `treeBudget`.** These are
identities and inequalities between the rational expressions.

1. `treeBudget K (d + 1) a b` equals `a + K * treeBudget K d a b`.
2. If `a ≤ e` and `b ≤ e` then `treeBudget K d a b ≤ geomNodes K (d + 1) * e`.
3. `treeBudget K d e 0 ≤ geomNodes K d * e`.
4. Numerals: `16^4 = 65536`, `geomNodes 16 4 = 4369`, and
   `treeBudget 16 4 2^-150 2^-150 < 2^-133`. -/
theorem treeBudget_arithmetic (K : Nat) :
    (∀ (d : Nat) (ε_outer ε_leaf ε_step : Frac),
      Frac.eqv (treeBudget K (d + 1) ε_outer ε_leaf)
        (ε_outer + ((K : Nat) : Frac) * treeBudget K d ε_outer ε_leaf) ∧
      (ε_outer ≤ ε_step → ε_leaf ≤ ε_step →
        treeBudget K d ε_outer ε_leaf ≤ ((geomNodes K (d + 1) : Nat) : Frac) * ε_step) ∧
      treeBudget K d ε_step 0 ≤ ((geomNodes K d : Nat) : Frac) * ε_step) ∧
    (16 ^ 4 = 65536 ∧ geomNodes 16 4 = 4369 ∧
      treeBudget 16 4 (Frac.twoNeg 150) (Frac.twoNeg 150) < Frac.twoNeg 133) := by
  refine ⟨?_, ?_⟩
  · intro d ε_outer ε_leaf ε_step
    refine ⟨?_, ?_, ?_⟩
    · -- Exact `Frac.eqv` recurrence for `treeBudget K (d + 1)`
      unfold treeBudget Frac.eqv
      simp only [geomNodes, Nat.pow_succ, HAdd.hAdd, Add.add, HMul.hMul, Mul.mul]
      -- Pure `Nat` polynomial identity in `ε_outer.{num,den}`, `ε_leaf.{num,den}`, `K`, `geomNodes K d`, `K^d`
      have hL :
          ((1 + K * geomNodes K d) * ε_outer.num * (1 * ε_leaf.den) +
            K ^ d * K * ε_leaf.num * (1 * ε_outer.den)) *
            (ε_outer.den * (1 * (1 * ε_outer.den * (1 * ε_leaf.den)))) =
          (ε_outer.num * (1 * (1 * ε_outer.den * (1 * ε_leaf.den))) +
            K * (geomNodes K d * ε_outer.num * (1 * ε_leaf.den) +
              K ^ d * ε_leaf.num * (1 * ε_outer.den)) * ε_outer.den) *
            (1 * ε_outer.den * (1 * ε_leaf.den)) := by
        simp only [Nat.one_mul, Nat.add_mul, Nat.mul_add]
        have t1 : ε_outer.num * ε_leaf.den * (ε_outer.den * (ε_outer.den * ε_leaf.den)) =
            ε_outer.num * (ε_outer.den * ε_leaf.den) * (ε_outer.den * ε_leaf.den) := by ac_rfl
        have t2 : K * geomNodes K d * ε_outer.num * ε_leaf.den * (ε_outer.den * (ε_outer.den * ε_leaf.den)) =
            K * (geomNodes K d * ε_outer.num * ε_leaf.den) * ε_outer.den * (ε_outer.den * ε_leaf.den) := by
          ac_rfl
        have t3 : K ^ d * K * ε_leaf.num * ε_outer.den * (ε_outer.den * (ε_outer.den * ε_leaf.den)) =
            K * (K ^ d * ε_leaf.num * ε_outer.den) * ε_outer.den * (ε_outer.den * ε_leaf.den) := by
          ac_rfl
        rw [t1, t2, t3, Nat.add_assoc]
      exact hL
    · -- Unified single-parameter bound: `treeBudget K d ε_outer ε_leaf ≤ geomNodes K (d + 1) * ε_step`
      intro ho hl
      have h1 : treeBudget K d ε_outer ε_leaf ≤
          ((geomNodes K d : Nat) : Frac) * ε_step + ((K ^ d : Nat) : Frac) * ε_step :=
        Frac.add_le_add (Frac.mul_le_mul (Frac.le_refl _) ho)
          (Frac.mul_le_mul (Frac.le_refl _) hl)
      have hsumEq : geomNodes K d + K ^ d = geomNodes K (d + 1) := by
        have h1' := geomNodes_eq_sum_pow K d
        have h2' := geomNodes_eq_sum_pow K (d + 1)
        have hsnoc : ∀ (l : List Nat) (a : Nat),
            (l ++ [a]).foldr (fun j acc => K ^ j + acc) 0 =
            l.foldr (fun j acc => K ^ j + acc) 0 + K ^ a := by
          intro l a; induction l with
          | nil => simp
          | cons x xs ih => simp only [List.cons_append, List.foldr_cons, ih, Nat.add_assoc]
        rw [h1', h2', List.range_succ, hsnoc]
      have h2 : ((geomNodes K d : Nat) : Frac) * ε_step + ((K ^ d : Nat) : Frac) * ε_step ≤
          ((geomNodes K (d + 1) : Nat) : Frac) * ε_step := by
        rw [← hsumEq, Frac.le_def]
        change (geomNodes K d * ε_step.num * (1 * ε_step.den) +
            K ^ d * ε_step.num * (1 * ε_step.den)) * (1 * ε_step.den) ≤
          ((geomNodes K d + K ^ d) * ε_step.num) * (1 * ε_step.den * (1 * ε_step.den))
        simp only [Nat.one_mul, Nat.add_mul]
        exact Nat.le_of_eq (by congr 1 <;> ac_rfl)
      exact Frac.le_trans h1 h2
    · -- Internal-only aggregation (`ε_leaf = 0`): `treeBudget K d ε_step 0 ≤ geomNodes K d * ε_step`
      unfold treeBudget
      rw [Frac.le_def]
      change (geomNodes K d * ε_step.num * (1 * 1) + K ^ d * 0 * (1 * ε_step.den)) * (1 * ε_step.den) ≤
        (geomNodes K d * ε_step.num) * (1 * ε_step.den * (1 * 1))
      simp only [Nat.mul_zero, Nat.zero_mul, Nat.add_zero, Nat.mul_one, Nat.one_mul]
      exact Nat.le_of_eq (by ac_rfl)
  · -- numerals at `K = 16`, `d = 4`
    refine ⟨by decide, by decide, ?_⟩
    unfold treeBudget Frac.twoNeg
    rw [Frac.lt_def]
    change (geomNodes 16 4 * 1 * (1 * 2 ^ 150) + 16 ^ 4 * 1 * (1 * 2 ^ 150)) * 2 ^ 133 <
      1 * (1 * 2 ^ 150 * (1 * 2 ^ 150))
    have hcoeff : geomNodes 16 4 + 16 ^ 4 = 69905 := by decide
    have hlt17 : 69905 < 2 ^ 17 := by decide
    have h150 : 2 ^ 17 * 2 ^ 133 = 2 ^ 150 := by rw [← Nat.pow_add]
    have hL : (geomNodes 16 4 * 1 * (1 * 2 ^ 150) + 16 ^ 4 * 1 * (1 * 2 ^ 150)) * 2 ^ 133 =
        69905 * 2 ^ 133 * 2 ^ 150 := by
      simp only [Nat.mul_one, Nat.one_mul]
      rw [← Nat.add_mul, hcoeff]
    have hR : 1 * (1 * 2 ^ 150 * (1 * 2 ^ 150)) = (2 ^ 17 * 2 ^ 133) * 2 ^ 150 := by
      simp only [Nat.one_mul, h150]
    rw [hL, hR]
    exact Nat.mul_lt_mul_of_pos_right
      (Nat.mul_lt_mul_of_pos_right hlt17 (Nat.pow_pos (by decide)))
      (Nat.pow_pos (by decide))

/-- A sequence of verified transitions and an accumulator opening. -/
structure ChainScheme (rank width : Nat) where
  State : Type
  Wit : Type
  StepProof : Type
  AccProof : Type
  A : Fin rank → Fin width → R60
  B_acc_sq : Nat
  s0 : State
  StepRel : State → State → Wit → Prop
  StepVerify : Nat → State → LatticeAccInst rank → StepProof → Bool
  AccVerify : LatticeAccInst rank → AccProof → Bool

/-- A tip of the abstract chain: an accumulator instance and two proofs. -/
structure ChainTipReceipt {rank width : Nat} (I : ChainScheme rank width) where
  accInst : LatticeAccInst rank
  stepProof : I.StepProof
  accProof : I.AccProof

/-- Tip predicate of the abstract chain: both abstract verifiers accept. -/
def TipVerify {rank width : Nat} (I : ChainScheme rank width)
    (T : Nat) (s_tip : I.State) (r : ChainTipReceipt I) : Bool :=
  I.StepVerify T s_tip r.accInst r.stepProof && I.AccVerify r.accInst r.accProof

/-- A chain of states `s_0, ..., s_T` from `I.s0` to `s_tip` with a witness for each step. -/
def ValidChain {rank width : Nat} (I : ChainScheme rank width)
    (T : Nat) (s_tip : I.State)
    (states : Fin (T + 1) → I.State) (wits : Fin T → I.Wit) : Prop :=
  states ⟨0, Nat.zero_lt_succ T⟩ = I.s0 ∧
  states ⟨T, Nat.lt_succ_self T⟩ = s_tip ∧
  ∀ t : Fin T,
    I.StepRel (states ⟨t.val, Nat.lt_succ_of_lt t.isLt⟩)
              (states ⟨t.val + 1, Nat.succ_lt_succ t.isLt⟩)
              (wits t)

/-- The expression `(T + 1) * (ε_step + ε_acc)`. -/
def chainBudget (T : Nat) (ε_step ε_acc : Frac) : Frac :=
  ((T + 1 : Nat) : Frac) * (ε_step + ε_acc)

/-- **Conditional extraction on a chain.** Assume that an
accepting accumulator proof gives a witness the decider accepts or `BreakAcc`, that an
accepting step at height `0` with such a witness has state `I.s0` or `BreakStep 0`, and that
an accepting step at height `t + 1` with such a witness gives a previous state, a step
witness, an accepting step at height `t` AND a previous accumulator witness that the decider
accepts at the same bound, or `BreakStep` or `BreakMsis`. That last assumption is the one the
norm-reset fold does not provide (`norm_reset_decider_accepts_every_target`). Then by induction
on the height, an accepting tip at height `T` gives a `ValidChain` or one of the assumed
exceptions. The `Break…` predicates are arbitrary. -/
theorem chain_conditional_extraction {rank width : Nat}
    (I : ChainScheme rank width)
    (BreakAcc : LatticeAccInst rank → I.AccProof → Prop)
    (BreakStep : Nat → I.State → LatticeAccInst rank → I.StepProof → Prop)
    (BreakMsis : Nat → LatticeAccInst rank → Prop)
    (hAccExt : ∀ u α, I.AccVerify u α = true →
      (∃ W, AccDecides I.A I.B_acc_sq u W) ∨ BreakAcc u α)
    (hBaseExt : ∀ s u π W,
      I.StepVerify 0 s u π = true → AccDecides I.A I.B_acc_sq u W →
      s = I.s0 ∨ BreakStep 0 s u π)
    (hStepExt : ∀ t s u π W,
      I.StepVerify (t + 1) s u π = true → AccDecides I.A I.B_acc_sq u W →
      (∃ s_prev w_curr u_prev π_prev W_prev,
        I.StepRel s_prev s w_curr ∧
        I.StepVerify t s_prev u_prev π_prev = true ∧
        AccDecides I.A I.B_acc_sq u_prev W_prev) ∨
      BreakStep (t + 1) s u π ∨ BreakMsis (t + 1) u) :
    ∀ (T : Nat) (s_tip : I.State) (r : ChainTipReceipt I),
      TipVerify I T s_tip r = true →
      (∃ (states : Fin (T + 1) → I.State) (wits : Fin T → I.Wit)
         (W_tip : Fin width → Fin 64 → Int),
        ValidChain I T s_tip states wits ∧
        AccDecides I.A I.B_acc_sq r.accInst W_tip) ∨
      BreakAcc r.accInst r.accProof ∨
      (∃ t, t ≤ T ∧ ∃ s u π, BreakStep t s u π) ∨
      (∃ t, t ≤ T ∧ ∃ u, BreakMsis t u) := by
  have hInd : ∀ (T : Nat) (s : I.State) (u : LatticeAccInst rank)
      (π : I.StepProof) (W : Fin width → Fin 64 → Int),
      I.StepVerify T s u π = true → AccDecides I.A I.B_acc_sq u W →
      (∃ (states : Fin (T + 1) → I.State) (wits : Fin T → I.Wit),
        ValidChain I T s states wits) ∨
      (∃ t, t ≤ T ∧ ∃ s' u' π', BreakStep t s' u' π') ∨
      (∃ t, t ≤ T ∧ ∃ u', BreakMsis t u') := by
    intro T
    induction T with
    | zero =>
      intro s u π W hVer hAcc
      rcases hBaseExt s u π W hVer hAcc with rfl | hB
      · left
        refine ⟨fun _ => I.s0, fun t => absurd t.isLt (Nat.not_lt_zero _),
          rfl, rfl, fun t => absurd t.isLt (Nat.not_lt_zero _)⟩
      · right; left; exact ⟨0, Nat.le_refl 0, s, u, π, hB⟩
    | succ t ih =>
      intro s u π W hVer hAcc
      rcases hStepExt t s u π W hVer hAcc with
        ⟨s_prev, w_curr, u_prev, π_prev, W_prev, hRel, hVerP, hAccP⟩ | hBStep | hBMsis
      · rcases ih s_prev u_prev π_prev W_prev hVerP hAccP with
          ⟨stPrev, wtPrev, h0, hEnd, hTrans⟩ | ⟨t', ht', hb⟩ | ⟨t', ht', hb⟩
        · left
          let states : Fin (t + 2) → I.State := fun idx =>
            if hlt : idx.val < t + 1 then stPrev ⟨idx.val, hlt⟩ else s
          let wits : Fin (t + 1) → I.Wit := fun idx =>
            if hlt : idx.val < t then wtPrev ⟨idx.val, hlt⟩ else w_curr
          refine ⟨states, wits, ?_, ?_, ?_⟩
          · dsimp only [states]; rw [dite_eq_left (Nat.zero_lt_succ t)]; exact h0
          · dsimp only [states]; rw [dite_eq_right (Nat.lt_irrefl (t + 1))]
          · intro j
            dsimp only [states, wits]
            by_cases hjt : j.val < t
            · have hj1 : j.val < t + 1 := Nat.lt_succ_of_lt hjt
              have hj2 : j.val + 1 < t + 1 := Nat.succ_lt_succ hjt
              rw [dite_eq_left hj1, dite_eq_left hj2, dite_eq_left hjt]
              exact hTrans ⟨j.val, hjt⟩
            · have hjeq : j.val = t := by have := j.isLt; omega
              have hj1 : j.val < t + 1 := j.isLt
              have hj2 : ¬ (j.val + 1 < t + 1) := by omega
              rw [dite_eq_left hj1, dite_eq_right hj2, dite_eq_right hjt]
              have hfin : (⟨j.val, hj1⟩ : Fin (t + 1)) = ⟨t, Nat.lt_succ_self t⟩ := Fin.ext hjeq
              rw [hfin, hEnd]
              exact hRel
        · right; left; exact ⟨t', Nat.le_succ_of_le ht', hb⟩
        · right; right; exact ⟨t', Nat.le_succ_of_le ht', hb⟩
      · right; left; exact ⟨t + 1, Nat.le_refl _, s, u, π, hBStep⟩
      · right; right; exact ⟨t + 1, Nat.le_refl _, u, hBMsis⟩
  intro T s_tip r hTip
  unfold TipVerify at hTip
  obtain ⟨hStepV, hAccV⟩ := Bool.and_eq_true_iff.mp hTip
  rcases hAccExt r.accInst r.accProof hAccV with ⟨W_tip, hAccDec⟩ | hBAcc
  · rcases hInd T s_tip r.accInst r.stepProof W_tip hStepV hAccDec with
      ⟨states, wits, hChain⟩ | hBS | hBM
    · exact Or.inl ⟨states, wits, W_tip, hChain, hAccDec⟩
    · exact Or.inr (Or.inr (Or.inl hBS))
    · exact Or.inr (Or.inr (Or.inr hBM))
  · exact Or.inr (Or.inl hBAcc)

/-- **Arithmetic on the definition `chainBudget`.**

1. `chainBudget (T + 1) a b` equals `chainBudget T a b + (a + b)`, and
   `chainBudget T a b ≤ (T + 1) * e` whenever `a + b ≤ e`.
2. Numerals: if `a + b ≤ 2^-160` then `chainBudget 10^9 a b < 2^-130`, and `2^-130 < 2^-128`. -/
theorem chainBudget_arithmetic :
    (∀ (T : Nat) (ε_step ε_acc : Frac),
      Frac.eqv (chainBudget (T + 1) ε_step ε_acc) (chainBudget T ε_step ε_acc + (ε_step + ε_acc)) ∧
      (∀ ε_slot : Frac, ε_step + ε_acc ≤ ε_slot →
        chainBudget T ε_step ε_acc ≤ ((T + 1 : Nat) : Frac) * ε_slot)) ∧
    (∀ (ε_step ε_acc : Frac), ε_step + ε_acc ≤ Frac.twoNeg 160 →
      chainBudget 1000000000 ε_step ε_acc < Frac.twoNeg 130 ∧
      Frac.twoNeg 130 < Frac.twoNeg 128) := by
  refine ⟨?_, ?_⟩
  · intro T ε_step ε_acc
    refine ⟨?_, ?_⟩
    · unfold chainBudget Frac.eqv
      let S := ε_step + ε_acc
      change ((T + 1 + 1) * S.num) * (1 * S.den * S.den) =
        ((T + 1) * S.num * S.den + S.num * (1 * S.den)) * (1 * S.den)
      simp only [Nat.one_mul, Nat.add_mul]
      repeat rw [Nat.mul_assoc]
    · intro ε_slot hle
      unfold chainBudget
      exact Frac.mul_le_mul (Frac.le_refl _) hle
  · intro ε_step ε_acc hle
    have h1 : chainBudget 1000000000 ε_step ε_acc ≤
        ((1000000001 : Nat) : Frac) * Frac.twoNeg 160 :=
      Frac.mul_le_mul (Frac.le_refl _) hle
    have h2 : ((1000000001 : Nat) : Frac) * Frac.twoNeg 160 < Frac.twoNeg 130 := by
      unfold Frac.twoNeg
      rw [Frac.lt_def]
      change (1000000001 * 1) * 2 ^ 130 < 1 * (1 * 2 ^ 160)
      have hlt30 : 1000000001 < 2 ^ 30 := by decide
      have h160 : 2 ^ 30 * 2 ^ 130 = 2 ^ 160 := by rw [← Nat.pow_add]
      simp only [Nat.mul_one, Nat.one_mul]
      rw [← h160]
      exact Nat.mul_lt_mul_of_pos_right hlt30 (Nat.pow_pos (by decide))
    have h3 : Frac.twoNeg 130 < Frac.twoNeg 128 := by
      unfold Frac.twoNeg
      rw [Frac.lt_def]
      change 1 * 2 ^ 128 < 1 * 2 ^ 130
      have h130 : 2 ^ 2 * 2 ^ 128 = 2 ^ 130 := by rw [← Nat.pow_add]
      simp only [Nat.one_mul]
      rw [← h130]
      have hlt : 1 * 2 ^ 128 < 2 ^ 2 * 2 ^ 128 :=
        Nat.mul_lt_mul_of_pos_right (by decide) (Nat.pow_pos (by decide))
      simpa only [Nat.one_mul] using hlt
    have hlt130 : chainBudget 1000000000 ε_step ε_acc < Frac.twoNeg 130 := by
      rw [Frac.le_def] at h1
      rw [Frac.lt_def] at h2 ⊢
      let a := chainBudget 1000000000 ε_step ε_acc
      let b := ((1000000001 : Nat) : Frac) * Frac.twoNeg 160
      let c := Frac.twoNeg 130
      have hmul1 : a.num * b.den * c.den ≤ b.num * a.den * c.den :=
        Nat.mul_le_mul_right c.den h1
      have hmul2 : b.num * c.den * a.den < c.num * b.den * a.den :=
        Nat.mul_lt_mul_of_pos_right h2 a.pos
      have hcomm1 : b.num * a.den * c.den = b.num * c.den * a.den := by ac_rfl
      rw [← hcomm1] at hmul2
      have hltAll : a.num * b.den * c.den < c.num * b.den * a.den :=
        Nat.lt_of_le_of_lt hmul1 hmul2
      have hcommL : a.num * b.den * c.den = (a.num * c.den) * b.den := by ac_rfl
      have hcommR : c.num * b.den * a.den = (c.num * a.den) * b.den := by ac_rfl
      rw [hcommL, hcommR] at hltAll
      exact Nat.lt_of_mul_lt_mul_right hltAll
    exact ⟨hlt130, h3⟩

/-! ### Failure probabilities in a finite experiment

A draw is an entire execution, including the adversary and all extractor coins.
Repeating a draw in the list gives it proportionally more mass. The same draw
is used at every node, so the events may be arbitrarily correlated. -/
section
variable {Ω : Type} (coins : List Ω) (live : 0 < coins.length)

open Classical in
noncomputable def failureProbability (bad : Ω → Prop) : Frac :=
  Frac.ofDiv (coins.filter (fun ω => decide (bad ω))).length coins.length

include live

private theorem failureMono {a b : Ω → Prop} (h : ∀ ω, a ω → b ω) :
    failureProbability coins a ≤ failureProbability coins b := by
  classical
  apply Frac.ofDiv_le_ofDiv_same_den live
  have sub : coins.filter (fun ω => decide (a ω)) =
      (coins.filter (fun ω => decide (b ω))).filter (fun ω => decide (a ω)) := by
    rw [List.filter_filter]
    apply List.filter_congr
    intro ω _
    by_cases ha : a ω
    · simp [ha, h ω ha]
    · simp [ha]
  rw [sub]
  exact List.filter_sublist.length_le


private theorem splitFailure {bad left right : Ω → Prop}
    (cover : ∀ ω, bad ω → left ω ∨ right ω) :
    failureProbability coins bad ≤
      failureProbability coins left + failureProbability coins right := by
  classical
  have count (xs : List Ω) :
      (xs.filter (fun ω => decide (bad ω))).length ≤
        (xs.filter (fun ω => decide (left ω))).length +
        (xs.filter (fun ω => decide (right ω))).length := by
    induction xs with
    | nil => exact Nat.le_refl 0
    | cons x xs ih =>
      have hx := cover x
      by_cases hb : bad x <;> by_cases hl : left x <;> by_cases hr : right x
      all_goals simp [hb, hl, hr] at hx ⊢ <;> omega
  unfold failureProbability
  exact Frac.le_trans (Frac.ofDiv_le_ofDiv_same_den live (count coins))
    ((Frac.eqv_iff_le_and_ge _ _).mp (Frac.ofDiv_add_same_den _ _ _ live)).2

private theorem nodeUnion (n : Nat) (fail : Nat → Ω → Prop) (ε : Frac)
    (localBound : ∀ i, i < n → failureProbability coins (fail i) ≤ ε) :
    failureProbability coins (fun ω => ∃ i, i < n ∧ fail i ω) ≤ (n : Frac) * ε := by
  classical
  induction n with
  | zero =>
    have hf : ∀ xs : List Ω, xs.filter (fun _ => false) = [] := by
      intro xs; induction xs with
      | nil => rfl
      | cons _ _ ih => exact ih
    simp [failureProbability, Frac.ofDiv, live, Frac.le_def, hf coins]
  | succ n ih =>
    have cover (ω : Ω) : (∃ i, i < n + 1 ∧ fail i ω) →
        (∃ i, i < n ∧ fail i ω) ∨ fail n ω := by
      rintro ⟨i, hi, hf⟩
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with lt | rfl
      · exact .inl ⟨i, lt, hf⟩
      · exact .inr hf
    apply Frac.le_trans (splitFailure coins live cover)
    apply Frac.le_trans (Frac.add_le_add (ih fun i hi => localBound i (by omega))
      (localBound n (Nat.lt_succ_self n)))
    rw [Frac.le_def]
    change (n * ε.num * ε.den + ε.num * (1 * ε.den)) * (1 * ε.den) ≤
      ((n + 1) * ε.num) * (1 * ε.den * ε.den)
    simp only [Nat.one_mul, Nat.add_mul, Nat.mul_assoc]
    exact Nat.le_refl _

/-- Probability of accepting a root with no related family of leaf witnesses.
Each local extraction exception must be charged to a node in the corresponding
finite level class. The scheme may depend on the draw, e.g. to restrict
verification to the nodes reached in that execution. -/
theorem treeBudget_union_bound {K : Nat} (scheme : Ω → TreeScheme K)
    (vk : ∀ ω, Nat → (scheme ω).VK)
    (d : Nat) (s : ∀ ω, (scheme ω).Stmt) (π : ∀ ω, (scheme ω).Proof)
    (outer leaf : Nat → Ω → Prop) (εo εl : Frac)
    (ho : ∀ i, i < geomNodes K d → failureProbability coins (outer i) ≤ εo)
    (hl : ∀ i, i < K^d → failureProbability coins (leaf i) ≤ εl)
    (leafExt : ∀ ω a p, (scheme ω).Verify (vk ω 0) a p = true →
      (∃ w, (scheme ω).Rel a w) ∨ ∃ i, i < K^d ∧ leaf i ω)
    (stepExt : ∀ ω j a p, (scheme ω).Verify (vk ω (j+1)) a p = true →
      (∃ (cs : Fin K → (scheme ω).Stmt) (cp : Fin K → (scheme ω).Proof),
          (scheme ω).AggStmt a cs ∧ ∀ k : Fin K, (scheme ω).Verify (vk ω j) (cs k) (cp k) = true) ∨
        ∃ i, i < geomNodes K d ∧ outer i ω) :
    failureProbability coins (fun ω => (scheme ω).Verify (vk ω d) (s ω) (π ω) = true ∧
      ¬ ∃ (ls : Fin (K^d) → (scheme ω).Stmt) (ws : Fin (K^d) → (scheme ω).Wit),
        TreeBound (scheme ω) d (s ω) ls ∧ ∀ i : Fin (K^d), (scheme ω).Rel (ls i) (ws i)) ≤
      treeBudget K d εo εl := by
  apply Frac.le_trans _ (Frac.add_le_add (nodeUnion coins live _ _ _ ho)
    (nodeUnion coins live _ _ _ hl))
  apply splitFailure coins live
  rintro ω ⟨ok, absent⟩
  rcases tree_conditional_extraction (scheme ω) (vk ω) (fun _ _ => ∃ i, i < K^d ∧ leaf i ω)
      (fun _ _ _ => ∃ i, i < geomNodes K d ∧ outer i ω)
      (leafExt ω) (stepExt ω) d (s ω) (π ω) ok with good | ⟨_, _, h⟩ | ⟨_, _, _, _, h⟩
  · exact False.elim (absent good)
  · exact .inr h
  · exact .inl h

/-- Probability of accepting a tip without a valid chain and a bounded tip opening.
An accumulator event includes either a failed opening or a failed unfolding
at the corresponding height. -/
theorem chainBudget_union_bound {rank width : Nat} (scheme : Ω → ChainScheme rank width)
    (T : Nat) (s : ∀ ω, (scheme ω).State) (r : ∀ ω, ChainTipReceipt (scheme ω))
    (step acc : Nat → Ω → Prop) (εs εa : Frac)
    (hs : ∀ i, i ≤ T → failureProbability coins (step i) ≤ εs)
    (ha : ∀ i, i ≤ T → failureProbability coins (acc i) ≤ εa)
    (accExt : ∀ ω u α, (scheme ω).AccVerify u α = true →
      (∃ W, AccDecides (scheme ω).A (scheme ω).B_acc_sq u W) ∨ acc T ω)
    (baseExt : ∀ ω a u p W, (scheme ω).StepVerify 0 a u p = true → AccDecides (scheme ω).A (scheme ω).B_acc_sq u W →
      a = (scheme ω).s0 ∨ step 0 ω)
    (stepExt : ∀ ω t a u p W, (scheme ω).StepVerify (t+1) a u p = true → AccDecides (scheme ω).A (scheme ω).B_acc_sq u W →
      (∃ b w v q V, (scheme ω).StepRel b a w ∧ (scheme ω).StepVerify t b v q = true ∧
        AccDecides (scheme ω).A (scheme ω).B_acc_sq v V) ∨ step (t+1) ω ∨ acc (t+1) ω) :
    failureProbability coins (fun ω => TipVerify (scheme ω) T (s ω) (r ω) = true ∧
      ¬ ∃ states wits W, ValidChain (scheme ω) T (s ω) states wits ∧
        AccDecides (scheme ω).A (scheme ω).B_acc_sq (r ω).accInst W) ≤ chainBudget T εs εa := by
  have localBound (i : Nat) (hi : i < T + 1) :
      failureProbability coins (fun ω => step i ω ∨ acc i ω) ≤ εs + εa :=
    Frac.le_trans (splitFailure coins live (fun _ h => h))
      (Frac.add_le_add (hs i (Nat.le_of_lt_succ hi)) (ha i (Nat.le_of_lt_succ hi)))
  have cover (ω : Ω) (ok : TipVerify (scheme ω) T (s ω) (r ω) = true)
      (absent : ¬ ∃ states wits W, ValidChain (scheme ω) T (s ω) states wits ∧
        AccDecides (scheme ω).A (scheme ω).B_acc_sq (r ω).accInst W) :
      ∃ i, i < T + 1 ∧ (step i ω ∨ acc i ω) := by
    rcases chain_conditional_extraction (scheme ω) (fun _ _ => acc T ω) (fun i _ _ _ => step i ω)
        (fun i _ => acc i ω) (accExt ω) (baseExt ω) (stepExt ω) T (s ω) (r ω) ok with
      good | h | ⟨i, hi, _, _, _, h⟩ | ⟨i, hi, _, h⟩
    · exact False.elim (absent good)
    · exact ⟨T, Nat.lt_succ_self _, .inr h⟩
    · exact ⟨i, Nat.lt_succ_of_le hi, .inl h⟩
    · exact ⟨i, Nat.lt_succ_of_le hi, .inr h⟩
  apply Frac.le_trans _ (nodeUnion coins live (T+1) (fun i ω => step i ω ∨ acc i ω)
    (εs + εa) localBound)
  exact failureMono coins live (fun ω h => cover ω h.1 h.2)

/-- The relation of a root to the witnesses at all its leaves. -/
def TreeWitness {K : Nat} (P : TreeScheme K) (d : Nat) (s : P.Stmt) :=
  ∃ (ls : Fin (K^d) → P.Stmt) (ws : Fin (K^d) → P.Wit),
    TreeBound P d s ls ∧ ∀ i, P.Rel (ls i) (ws i)

omit live in
/-- Local honest provers compose upwards for any arity, including the
empty family. The flattened leaf indices are exactly those of `TreeBound`. -/
theorem tree_conditional_completeness {K : Nat} (P : TreeScheme K) (vk : Nat → P.VK)
    (leaf : ∀ s w, P.Rel s w → ∃ π, P.Verify (vk 0) s π = true)
    (d : Nat) (step : ∀ j, j < d → ∀ s cs, P.AggStmt s cs →
      (∀ k, ∃ π, P.Verify (vk j) (cs k) π = true) → ∃ π, P.Verify (vk (j+1)) s π = true)
    (s : P.Stmt) (h : TreeWitness P d s) : ∃ π, P.Verify (vk d) s π = true := by
  induction d generalizing s with
  | zero =>
    obtain ⟨ls, ws, eq, rel⟩ := h
    rw [TreeBound] at eq
    rw [eq]
    exact leaf _ _ (rel _)
  | succ d ih =>
    obtain ⟨ls, ws, bound, rel⟩ := h
    rw [TreeBound] at bound
    obtain ⟨cs, agg, children⟩ := bound
    apply step d (Nat.lt_succ_self _) s cs agg
    intro k
    apply ih (fun j hj => step j (Nat.lt_succ_of_lt hj))
    refine ⟨_, fun i => ws ⟨k.val * K^d + i.val, ?_⟩, children k, fun i => rel _⟩
    rw [Nat.pow_succ, Nat.mul_comm (K^d)]
    have hk := Nat.mul_le_mul_right (K^d) k.isLt
    rw [Nat.succ_mul] at hk
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left i.isLt _) hk

/-- Linear depth loss when one event covers an entire level. If only
per-node estimates are known, use `treeBudget_union_bound` instead.
Both directions use the same draw and pay for each level only once. -/
theorem tree_level_linear_loss {K : Nat} (scheme : Ω → TreeScheme K)
    (vk : ∀ ω, Nat → (scheme ω).VK) (d : Nat) (bad : Nat → Ω → Prop) (ε : Frac)
    (bound : ∀ j, j ≤ d → failureProbability coins (bad j) ≤ ε)
    (leaf : ∀ ω, ¬ bad 0 ω → ∀ s,
      (∃ π, (scheme ω).Verify (vk ω 0) s π = true) ↔ ∃ w, (scheme ω).Rel s w)
    (step : ∀ ω j, j < d → ¬ bad (j+1) ω → ∀ s,
      (∃ π, (scheme ω).Verify (vk ω (j+1)) s π = true) ↔
        ∃ cs, (scheme ω).AggStmt s cs ∧ ∀ k, ∃ π, (scheme ω).Verify (vk ω j) (cs k) π = true) :
    failureProbability coins (fun ω => ∃ s, ¬ ((∃ π, (scheme ω).Verify (vk ω d) s π = true) ↔
      TreeWitness (scheme ω) d s)) ≤ ((d+1 : Nat) : Frac) * ε := by
  apply Frac.le_trans _ (nodeUnion coins live (d+1) bad ε (fun j hj => bound j (Nat.le_of_lt_succ hj)))
  apply failureMono coins live
  rintro ω ⟨s, fail⟩
  apply Classical.byContradiction
  intro none
  have good (j : Nat) (hj : j ≤ d) : ¬ bad j ω := fun h => none ⟨j, Nat.lt_succ_of_le hj, h⟩
  have base := leaf ω (good 0 (Nat.zero_le _))
  apply fail
  constructor
  · rintro ⟨π, ok⟩
    have extract := tree_conditional_extraction (scheme ω) (vk ω) (fun _ _ => False)
      (fun j _ _ => d ≤ j) (fun a p h => .inl ((base a).mp ⟨p, h⟩))
    have ext (j : Nat) (a : (scheme ω).Stmt) (p : (scheme ω).Proof)
        (h : (scheme ω).Verify (vk ω (j+1)) a p = true) :
        (∃ (cs : Fin K → (scheme ω).Stmt) (cp : Fin K → (scheme ω).Proof),
          (scheme ω).AggStmt a cs ∧ ∀ k, (scheme ω).Verify (vk ω j) (cs k) (cp k) = true) ∨
          d ≤ j := by
      by_cases hj : j < d
      · obtain ⟨cs, agg, child⟩ := (step ω j hj (good (j+1) hj) a).mp ⟨p, h⟩
        exact .inl ⟨cs, fun k => (child k).choose, agg, fun k => (child k).choose_spec⟩
      · exact .inr (Nat.le_of_not_lt hj)
    rcases extract ext d s π ok with done | ⟨_, _, h⟩ | ⟨j, hj, _, _, h⟩
    · exact done
    · exact False.elim h
    · exact False.elim (Nat.not_le_of_gt hj h)
  · intro witness
    exact tree_conditional_completeness (scheme ω) (vk ω)
      (fun a w h => (base a).mpr ⟨w, h⟩)
      d (fun j hj a cs agg child => (step ω j hj (good (j+1) hj) a).mpr ⟨cs, agg, child⟩)
      s witness

/-- An intermediate honest step keeps a bounded opening, without producing
an accumulator proof until the tip. -/
def ChainReady {rank width : Nat} (I : ChainScheme rank width) (t : Nat) (s : I.State) :=
  ∃ u p W, I.StepVerify t s u p = true ∧ AccDecides I.A I.B_acc_sq u W

/-- The forward counterpart of `chainBudget_union_bound`. The failure at
height zero includes initialization, and the last height also includes the
final accumulator proof. An execution may reuse coins across all heights. -/
theorem chain_completeness_linear_loss {rank width : Nat} (scheme : Ω → ChainScheme rank width)
    (T : Nat) (bad : Nat → Ω → Prop) (ε : Frac)
    (bound : ∀ i, i ≤ T → failureProbability coins (bad i) ≤ ε)
    (base : ∀ ω, ¬ bad 0 ω → ChainReady (scheme ω) 0 (scheme ω).s0)
    (step : ∀ ω t, t < T → ¬ bad (t+1) ω → ∀ s s' w, (scheme ω).StepRel s s' w →
      ChainReady (scheme ω) t s → ChainReady (scheme ω) (t+1) s')
    (close : ∀ ω, ¬ bad T ω → ∀ u W, AccDecides (scheme ω).A (scheme ω).B_acc_sq u W →
      ∃ α, (scheme ω).AccVerify u α = true) :
    failureProbability coins (fun ω => ∃ s states wits,
      ValidChain (scheme ω) T s states wits ∧ ¬ ∃ r, TipVerify (scheme ω) T s r = true) ≤
      ((T+1 : Nat) : Frac) * ε := by
  apply Frac.le_trans _ (nodeUnion coins live (T+1) bad ε (fun i hi => bound i (Nat.le_of_lt_succ hi)))
  apply failureMono coins live
  rintro ω ⟨s, states, wits, ⟨start, finish, valid⟩, missing⟩
  apply Classical.byContradiction
  intro none
  have good (i : Nat) (hi : i ≤ T) : ¬ bad i ω := fun h => none ⟨i, Nat.lt_succ_of_le hi, h⟩
  have reach (t : Nat) (ht : t ≤ T) :
      ChainReady (scheme ω) t (states ⟨t, Nat.lt_succ_of_le ht⟩) := by
    induction t with
    | zero =>
      rw [start]
      exact base ω (good 0 (Nat.zero_le _))
    | succ t ih =>
      exact step ω t ht (good _ ht) _ _ _ (valid ⟨t, ht⟩) (ih (Nat.le_of_succ_le ht))
  have last := reach T (Nat.le_refl _)
  rw [finish] at last
  obtain ⟨u, p, W, ok, dec⟩ := last
  obtain ⟨α, acc⟩ := close ω (good _ (Nat.le_refl _)) u W dec
  exact missing ⟨⟨u, p, α⟩, Bool.and_eq_true_iff.mpr ⟨ok, acc⟩⟩

end

/-! ## 11. Split receipts and incremental verification

The two verifier functions include their respective keys and the selected profile.
The hash functions stand for BLAKE3 on the entire statement and on pairs of digests.
Both proof statements contain the same old and new depths. -/
namespace Split

abbrev Digest := Vector UInt8 32

def openingDomain := "spliff/pm60/split-opening/v2...."
def linkDomain := "spliff/pm60/private-split/v2...."

example : openingDomain.utf8ByteSize = 32 ∧ linkDomain.utf8ByteSize = 32 := by decide

/-- The transcript absorbs each labelled byte string with kind 1. The last argument
names the digest squeeze. The signed coordinates are serialized in little-endian order. -/
abbrev Transcript := String → Digest → List (String × List UInt8) → String → Digest

def jointLink (tr : Transcript) (key : Digest) (profile : UInt8)
    (z err boundary : List UInt8) : Digest :=
  let opening := tr openingDomain key [("profile", [profile]), ("z", z), ("error", err)] "opening"
  tr linkDomain key [("profile", [profile]), ("boundary", boundary ++ opening.toList)] "link"

structure Head where
  step : Digest
  matrix : Digest
  state : Digest
  depth : Nat
  deriving DecidableEq

def genesis : Head :=
  let zero : Digest := Vector.replicate 32 0
  ⟨zero, zero, zero, 0⟩

structure Hashes where
  tag : ByteArray → Digest
  combine : Digest → Digest → Digest

def advance (h : Hashes) (prev : Head) (tag : ByteArray) (link state : Digest) : Head :=
  ⟨h.combine (h.combine prev.step (h.tag tag)) link, h.combine prev.matrix link, state, prev.depth+1⟩

def transition (h : Hashes) (prev : Head) (tag : ByteArray) (link : Digest) : Head :=
  advance h prev tag link (h.combine prev.state (h.tag tag))

def heights (prev next : Head) : Digest :=
  Vector.ofFn fun i => if i.val < 8 then (prev.depth >>> (8*i.val)).toUInt8
    else if i.val < 16 then (next.depth >>> (8*(i.val-8))).toUInt8 else 0

/-- Public rows are 192 and 128 bytes, including two little-endian u64s
and sixteen padding bytes. -/
def extensionRows (key : Digest) (prev next : Head) : List Digest × List Digest :=
  ([key, prev.step, next.step, prev.state, next.state, heights prev next],
   [key, prev.matrix, next.matrix, heights prev next])

/-- A fixed nonempty batch publishes two 64-byte rows and carries no application state. -/
def batchRows (h : Hashes) (key : Digest) (items : List (ByteArray × Digest)) :
    List Digest × List Digest :=
  let out := items.foldl (fun prev item => advance h prev item.1 item.2 prev.state) genesis
  ([key, out.step], [key, out.matrix])

structure Extension where
  link : Digest
  state : Digest
  stepProof : ByteArray
  matrixProof : ByteArray

abbrev Check := List Digest → ByteArray → Bool

def validTransition (h : Hashes) (prev : Head) (tag : ByteArray) (e : Extension) : Bool :=
  decide (prev.depth + 1 < 2^64 ∧ (prev.depth = 0 → prev = genesis) ∧
    e.state = h.combine prev.state (h.tag tag))

theorem transition_bound {h : Hashes} {prev : Head} {tag : ByteArray} {e : Extension}
    (ok : validTransition h prev tag e = true) :
    (prev.depth = 0 → prev = genesis) ∧
    advance h prev tag e.link e.state = transition h prev tag e.link ∧
    (transition h prev tag e.link).depth = prev.depth+1 ∧ prev.depth+1 < 2^64 := by
  obtain ⟨small, base, state⟩ := of_decide_eq_true ok
  exact ⟨base, congrArg (advance h prev tag e.link) state, rfl, small⟩

def verifyHistory (h : Hashes) (key : Digest) (step matrix : Check) :
    Head → List ByteArray → List Extension → Option Head
  | prev, [], [] => some prev
  | prev, tag :: tags, e :: es =>
    let next := advance h prev tag e.link e.state
    let rows := extensionRows key prev next
    if validTransition h prev tag e && (step rows.1 e.stepProof && matrix rows.2 e.matrixProof) then
      verifyHistory h key step matrix next tags es
    else none
  | _, _, _ => none

/-- Checking a history from genesis consumes exactly one extension per tag. -/
theorem verified_length (h : Hashes) (key : Digest) (step matrix : Check)
    (prev out : Head) (tags : List ByteArray) (es : List Extension)
    (ok : verifyHistory h key step matrix prev tags es = some out) :
    tags.length = es.length := by
  induction tags generalizing prev es with
  | nil => cases es <;> simp_all [verifyHistory]
  | cons tag tags ih =>
    cases es with
    | nil => simp [verifyHistory] at ok
    | cons e es =>
      simp only [verifyHistory] at ok
      split at ok
      · exact congrArg Nat.succ (ih _ _ ok)
      · contradiction

theorem verified_depth (h : Hashes) (key : Digest) (step matrix : Check)
    (prev out : Head) (tags : List ByteArray) (es : List Extension)
    (ok : verifyHistory h key step matrix prev tags es = some out) :
    out.depth = prev.depth + tags.length := by
  induction tags generalizing prev es with
  | nil => cases es <;> simp_all [verifyHistory]
  | cons tag tags ih =>
    cases es with
    | nil => simp [verifyHistory] at ok
    | cons e es =>
      simp only [verifyHistory] at ok
      split at ok
      · have htail := ih _ _ ok
        simp only [advance, List.length_cons] at htail ⊢
        omega
      · contradiction

/-- The crossing consists of the packed boundary followed by the private
opening digest. A disagreement gives a collision for distinct byte strings. -/
def linkHash (tr : Transcript) (key : Digest) (profile : UInt8) (u : List UInt8) :=
  tr linkDomain key [("profile", [profile]), ("boundary", u)] "link"

def LinkCollision (tr : Transcript) (key : Digest) (profile : UInt8) (link : Digest) :=
  ∃ u v, u ≠ v ∧ linkHash tr key profile u = link ∧ linkHash tr key profile v = link

theorem link_binding {tr : Transcript} {key link : Digest} {profile : UInt8} {u v : List UInt8}
    (a : linkHash tr key profile u = link) (b : linkHash tr key profile v = link)
    (safe : ¬LinkCollision tr key profile link) : u = v :=
  Classical.byContradiction fun ne => safe ⟨u, v, ne, a, b⟩

/-- The two checks use the same public link but open their private crossings
separately. The boundary includes the commitment to the signed opening. -/
structure Scheme where
  tr : Transcript
  profile : UInt8
  hashes : Hashes
  key : Digest
  step : Check
  matrix : Check
  stepOpens : List Digest → ByteArray → List UInt8 → Prop
  matrixOpens : List Digest → ByteArray → List UInt8 → Prop

variable (P : Scheme)

def Opened : Head → List ByteArray → List Extension → Head → Prop
  | h, [], [], tip => h = tip
  | h, tag :: tags, e :: es, tip =>
    let next := advance P.hashes h tag e.link e.state
    let rows := extensionRows P.key h next
    (validTransition P.hashes h tag e = true ∧
      ∃ u, linkHash P.tr P.key P.profile u = e.link ∧
        P.stepOpens rows.1 e.stepProof u ∧ P.matrixOpens rows.2 e.matrixProof u) ∧
    Opened next tags es tip
  | _, _, _, _ => False

/-- Local extraction and completeness refer to the reached public rows.
Only a collision at this particular link is excluded. -/
def Local (h : Head) (tag : ByteArray) (e : Extension) : Prop :=
  let next := advance P.hashes h tag e.link e.state
  let s := (extensionRows P.key h next).1
  let m := (extensionRows P.key h next).2
  (P.step s e.stepProof = true ↔ ∃ u, linkHash P.tr P.key P.profile u = e.link ∧
    P.stepOpens s e.stepProof u) ∧
  (P.matrix m e.matrixProof = true ↔ ∃ v, linkHash P.tr P.key P.profile v = e.link ∧
    P.matrixOpens m e.matrixProof v) ∧
  ¬ LinkCollision P.tr P.key P.profile e.link

/-- The local assumptions only concern the input pair and its actual prefix. -/
def Checks : Head → List ByteArray → List Extension → Nat → Prop
  | h, t :: _, e :: _, 0 => Local P h t e
  | h, t :: ts, e :: es, i+1 => Checks (advance P.hashes h t e.link e.state) ts es i
  | _, _, _, _ => True

theorem verify_iff_opened (h : Head) (tags : List ByteArray) (es : List Extension) (tip : Head)
    (good : ∀ i, i < tags.length → Checks P h tags es i) :
    verifyHistory P.hashes P.key P.step P.matrix h tags es = some tip ↔ Opened P h tags es tip := by
  induction tags generalizing h es with
  | nil => cases es <;> simp [verifyHistory, Opened]
  | cons tag tags ih =>
    cases es with
    | nil => simp [verifyHistory, Opened]
    | cons e es =>
      obtain ⟨step, matrix, bind⟩ := good 0 (Nat.zero_lt_succ _)
      have tail := ih (advance P.hashes h tag e.link e.state) es (fun i hi => good (i+1) (Nat.succ_lt_succ hi))
      rw [verifyHistory, Opened]
      dsimp only
      split
      · next ok =>
        obtain ⟨state, checks⟩ := Bool.and_eq_true_iff.mp ok
        obtain ⟨hs, hm⟩ := Bool.and_eq_true_iff.mp checks
        obtain ⟨u, lu, hu⟩ := step.mp hs
        obtain ⟨v, lv, hv⟩ := matrix.mp hm
        obtain rfl := link_binding lu lv bind
        exact ⟨fun a => ⟨⟨state, u, lu, hu, hv⟩, tail.mp a⟩, fun a => tail.mpr a.2⟩
      · next bad =>
        refine ⟨by simp, ?_⟩
        rintro ⟨⟨state, u, lu, hu, hv⟩, _⟩
        exact False.elim (bad (Bool.and_eq_true_iff.mpr ⟨state, Bool.and_eq_true_iff.mpr
          ⟨step.mpr ⟨u, lu, hu⟩, matrix.mpr ⟨u, lu, hv⟩⟩⟩))

/-- Joint extraction and completeness loss for the actual two-proof history.
The bound is per extension, including link disagreement. No independence
between heights, between proofs, or between openings is needed. -/
theorem linear_loss {Ω : Type} (coins : List Ω) (live : 0 < coins.length)
    (tags : List ByteArray) (ext : Ω → List Extension) (ε : Frac)
    (localBound : ∀ i, i < tags.length →
      failureProbability coins (fun ω => ¬ Checks P genesis tags (ext ω) i) ≤ ε) :
    failureProbability coins (fun ω => ∃ tip,
      ¬ (verifyHistory P.hashes P.key P.step P.matrix genesis tags (ext ω) = some tip ↔
        Opened P genesis tags (ext ω) tip)) ≤ (tags.length : Frac) * ε := by
  apply Frac.le_trans _ (nodeUnion coins live _ _ _ localBound)
  apply failureMono coins live
  rintro ω ⟨tip, bad⟩
  exact Classical.byContradiction fun none => bad (verify_iff_opened P _ _ _ _
    (fun i hi => Classical.byContradiction fun h => none ⟨i, hi, h⟩))


/-- The public matrix-chain digest embeds into one ring by zero extension.
This is an interface for the public cursor. The two folded proof verifications
are performed at every height by `verifyHistory`. -/
def cursorWitness (d : Digest) : Fin 1 → Fin 64 → Int :=
  fun _ i => if hi : i.val < 32 then (d[i.val].toNat : Int) else 0

def cursorMatrix : Fin 1 → Fin 1 → R60 := fun _ _ => oneRq P60 64
def cursorBound : Nat := 1*64*(255*255)
def cursor (d : Digest) : LatticeAccInst 1 :=
  ⟨fun r => dotR60 (cursorMatrix r) (vecToR60 (cursorWitness d))⟩

theorem cursor_decides (d : Digest) :
    AccDecides cursorMatrix cursorBound (cursor d) (cursorWitness d) := by
  refine ⟨fun _ => rfl, normSqVec_le_of_inf _ 255 ?_⟩
  intro col k
  unfold cursorWitness
  split
  · next hi =>
    have h := (d[k.val]).toNat_lt
    simp only [Int.natAbs_natCast]
    omega
  · decide

def sameRing (a b : R60) : Bool := decide (∀ i : Fin 64, a i = b i)

theorem sameRing_iff (a b : R60) : sameRing a b = true ↔ a = b := by
  unfold sameRing
  rw [decide_eq_true_eq]
  exact ⟨funext, fun e i => congrFun e i⟩

def checkCursor (acc : LatticeAccInst 1) (d : Digest) :=
  sameRing (acc.U 0) ((cursor d).U 0)

theorem checkCursor_sound (acc : LatticeAccInst 1) (d : Digest)
    (ok : checkCursor acc d = true) :
    AccDecides cursorMatrix cursorBound acc (cursorWitness d) := by
  rw [checkCursor, sameRing_iff] at ok
  refine ⟨fun r => ?_, (cursor_decides d).2⟩
  have hr : r = 0 := Fin.ext (by omega)
  rw [hr, ok]
  exact (cursor_decides d).1 0

def replay (t : Nat) (tip : Head) (tags : List ByteArray)
    (acc : LatticeAccInst 1) (es : List Extension) : Bool :=
  decide (tags.length = t ∧
    verifyHistory P.hashes P.key P.step P.matrix genesis tags es = some tip) &&
    sameRing (acc.U 0) ((cursor tip.matrix).U 0)

theorem replay_iff (t : Nat) (tip : Head) (tags : List ByteArray)
    (acc : LatticeAccInst 1) (es : List Extension) :
    replay P t tip tags acc es = true ↔
    (tags.length = t ∧ verifyHistory P.hashes P.key P.step P.matrix genesis tags es = some tip) ∧
    acc.U 0 = (cursor tip.matrix).U 0 := by
  rw [replay, Bool.and_eq_true_iff, decide_eq_true_eq, sameRing_iff]

/-- The verifier takes the ordered statements from the relying party.
The proof contains the complete extension list, starting at genesis. -/
def historyScheme : ChainScheme 1 1 where
  State := Head × List ByteArray
  Wit := ByteArray × Extension
  StepProof := List Extension
  AccProof := Digest
  A := cursorMatrix
  B_acc_sq := cursorBound
  s0 := (genesis, [])
  StepRel := fun prev next w =>
    next.2 = prev.2 ++ [w.1] ∧
    verifyHistory P.hashes P.key P.step P.matrix prev.1 [w.1] [w.2] = some next.1
  StepVerify := fun t state acc es => replay P t state.1 state.2 acc es
  AccVerify := checkCursor

theorem history_step_sound (t : Nat) (tip : Head) (tags : List ByteArray)
    (acc : LatticeAccInst 1) (es : List Extension)
    (ok : (historyScheme P).StepVerify t (tip, tags) acc es = true) :
    verifyHistory P.hashes P.key P.step P.matrix genesis tags es = some tip ∧
    tip.depth = t ∧ es.length = t ∧ acc.U 0 = (cursor tip.matrix).U 0 := by
  obtain ⟨⟨count, run⟩, bind⟩ := (replay_iff P t tip tags acc es).mp ok
  have depth := verified_depth _ _ _ _ _ _ _ _ run
  have len := verified_length _ _ _ _ _ _ _ _ run
  exact ⟨run, by simpa [genesis, count] using depth, len.symm.trans count, bind⟩

theorem history_acc_sound (acc : LatticeAccInst 1) (d : Digest)
    (ok : (historyScheme P).AccVerify acc d = true) :
    AccDecides cursorMatrix cursorBound acc (cursorWitness d) := by
  simp only [historyScheme] at ok
  exact checkCursor_sound acc d ok

theorem history_base (tip : Head) (tags : List ByteArray) (acc : LatticeAccInst 1)
    (es : List Extension) (ok : (historyScheme P).StepVerify 0 (tip, tags) acc es = true) :
    tip = genesis ∧ tags = [] ∧ es = [] := by
  obtain ⟨run, _, len, _⟩ := history_step_sound P _ _ _ _ _ ok
  have empty := List.eq_nil_of_length_eq_zero len
  subst es
  cases tags with
  | nil => exact ⟨(Option.some.inj run).symm, rfl, rfl⟩
  | cons => simp [verifyHistory] at run

/-- Split a successful nonempty replay at its last verified extension. -/
theorem history_last (start tip : Head) (tags : List ByteArray) (es : List Extension)
    (run : verifyHistory P.hashes P.key P.step P.matrix start tags es = some tip)
    (nonempty : tags ≠ []) :
    ∃ prev ts proof tag e, tags = ts ++ [tag] ∧ es = proof ++ [e] ∧
      verifyHistory P.hashes P.key P.step P.matrix start ts proof = some prev ∧
      verifyHistory P.hashes P.key P.step P.matrix prev [tag] [e] = some tip := by
  induction tags generalizing start es with
  | nil => contradiction
  | cons x xs ih =>
    cases es with
    | nil => simp [verifyHistory] at run
    | cons y ys =>
      by_cases empty : xs = []
      · subst xs
        have len := verified_length _ _ _ _ _ _ _ _ run
        have nil : ys = [] := by simpa using len.symm
        subst ys
        exact ⟨start, [], [], x, y, rfl, rfl, rfl, run⟩
      rw [verifyHistory] at run
      dsimp only at run
      split at run
      · next yes =>
        obtain ⟨prev, ts, proof, tag, e, a, b, first, last⟩ := ih _ _ run empty
        refine ⟨prev, x::ts, y::proof, tag, e, congrArg (List.cons x) a,
          congrArg (List.cons y) b, ?_, last⟩
        rw [verifyHistory]
        dsimp only
        rw [ite_eq_left yes]
        exact first
      · contradiction

/-- Instantiate all three local implications of chain composition. The
witnesses here are the verified proof pairs, with private opening extraction
accounted for separately by `verify_iff_opened` and `linear_loss`. -/
theorem history_valid (t : Nat) (tip : (historyScheme P).State)
    (r : ChainTipReceipt (historyScheme P)) (ok : TipVerify (historyScheme P) t tip r = true) :
    ∃ states wits W, ValidChain (historyScheme P) t tip states wits ∧
      AccDecides cursorMatrix cursorBound r.accInst W := by
  have acc : ∀ u d, (historyScheme P).AccVerify u d = true →
      (∃ W, AccDecides (historyScheme P).A (historyScheme P).B_acc_sq u W) ∨ False := by
    intro u d hd
    exact Or.inl ⟨cursorWitness d, history_acc_sound P u d hd⟩
  have result := chain_conditional_extraction (historyScheme P)
    (fun _ _ => False) (fun _ _ _ _ => False) (fun _ _ => False) acc
    (by
      rintro ⟨head, tags⟩ u proof _ hp _
      obtain ⟨hg, ht, _⟩ := history_base P head tags u proof hp
      exact Or.inl (Prod.ext hg ht))
    (by
      rintro n ⟨head, tags⟩ u proof _ hp _
      obtain ⟨⟨len, run⟩, _⟩ := (replay_iff P (n+1) head tags u proof).mp hp
      obtain ⟨prev, ts, es, tag, e, a, _, first, last⟩ :=
        history_last P genesis head tags proof run (by intro he; simp [he] at len)
      have count : ts.length = n := by simpa [a] using len
      exact Or.inl ⟨(prev,ts), (tag,e), cursor prev.matrix, es, cursorWitness prev.matrix,
        ⟨a, last⟩, (replay_iff P n prev ts _ es).mpr ⟨⟨count, first⟩, rfl⟩,
        cursor_decides prev.matrix⟩)
    t tip r ok
  rcases result with good | bad | ⟨_, _, _, _, _, bad⟩ | ⟨_, _, _, bad⟩
  · exact good
  · contradiction
  · contradiction
  · contradiction

end Split

/-! ## 12. Single-table direct receipts -/

open Spliff.SinterVerifier Spliff.SinterVerifier.Splf60V2

def transformedSlot (a : Words) (s : Fin 8) : SlotRing P60 8 :=
  fun r => Fin.ofNat P60 (atW (transform a 0) (8*s.val+r.val)).toNat

theorem ring_transform_stage (a : Words) (f : Rq P60 64)
    (len : 64 ≤ a.size) (enc : ∀ i : Fin 64, (atW a i.val).toNat = (f i).val)
    (s : Fin 8) :
    transformedSlot a s = rqToSlots P60 8 ZETA16 f (Leaf.slotIndex s) := by
  funext r
  have h := Leaf.transform_spec a 0 f len (by simpa using enc) s r
  simp only [Nat.zero_add] at h
  apply Fin.ext
  unfold transformedSlot
  rw [h]
  exact Nat.mod_eq_of_lt (Fin.isLt _)

/-- The slot index in memory is bit reversed. The same twist is used
by the 16-point cyclic convolution and by the ring decomposition. -/
theorem ring_transform_ntt16 (a b : Words) (f g : Rq P60 64)
    (la : 64 ≤ a.size) (lb : 64 ≤ b.size)
    (ea : ∀ i : Fin 64, (atW a i.val).toNat = (f i).val)
    (eb : ∀ i : Fin 64, (atW b i.val).toNat = (g i).val) (s : Fin 8) :
    ntt16MulSlot (root (Leaf.slotIndex s)) (transformedSlot a s) (transformedSlot b s) =
      mulSlot P60 8 (root (Leaf.slotIndex s)) (rqToSlots P60 8 ZETA16 f (Leaf.slotIndex s))
        (rqToSlots P60 8 ZETA16 g (Leaf.slotIndex s)) := by
  rw [ring_transform_stage a f la ea, ring_transform_stage b g lb eb,
    ntt16_slot8_mul_sound.2.2.1.2]

theorem direct_residue_rows (x : Int) (rows : Direct.ResidueRows x) :
    x % 1152921504606846577 = 0 := by
  obtain ⟨m, D, carry, q, value, start, finish, digits⟩ := rows
  rw [radix23_chain_sound m D carry start finish digits] at value
  omega

/-- Receipt bytes must encode the same private assignment as the parent.
The projected forms and targets are computed from the table, public bits,
endpoint pair and transcript draws. No external projection is supplied. -/
theorem direct_recursion_circuit_implies_child_acceptance
    {p : Direct.Program} {stmt proof : ByteArray} {oracle : Direct.Oracle} {w : Direct.Trace}
    (rows : Direct.Circuit p stmt oracle w) (encoding : Direct.Encoding w proof)
    (ro : Direct.Matches oracle) :
    Splf60V2Acceptance p.key (Direct.receiptProjection p stmt proof).1
      (Direct.receiptProjection p stmt proof).2 proof := by
  rw [Direct.projection_from_bytes rows encoding ro, Direct.copy_sound rows.projected,
    Direct.copy_sound rows.targets]
  exact verifySplf60V2_sound (beq_iff_eq.mpr (Direct.circuit_verifies rows encoding ro direct_residue_rows))

end Spliff.Recursion

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.Recursion.Direct.digest_rows_sound
  Spliff.Recursion.Direct.route_sound
  Spliff.Recursion.Direct.nonce_rows_sound
  Spliff.Recursion.Direct.copy_sound
  Spliff.Recursion.Direct.transform_rows_sound
  Spliff.Recursion.Direct.ring_rows_sound
  Spliff.Recursion.Direct.canonical_sound
  Spliff.Recursion.Direct.tie_constants_sound
  Spliff.Recursion.Direct.operator_sound
  Spliff.Recursion.Direct.rounds_sound
  Spliff.Recursion.Direct.mixes_sound
  Spliff.Recursion.Direct.matrix_sound
  Spliff.Recursion.Direct.replay_rounds
  Spliff.Recursion.Direct.replay_mixes
  Spliff.Recursion.Direct.projection_from_bytes
  Spliff.Recursion.direct_residue_rows
  Spliff.Recursion.Direct.residual_norm
  Spliff.Recursion.Direct.circuit_verifies
  Spliff.Recursion.ring_transform_stage
  Spliff.Recursion.ring_transform_ntt16
  Spliff.Recursion.direct_recursion_circuit_implies_child_acceptance
  Spliff.Recursion.Split.verified_length
  Spliff.Recursion.Split.verified_depth
  Spliff.Recursion.Split.transition_bound
  Spliff.Recursion.Split.link_binding
  Spliff.Recursion.Split.cursor_decides
  Spliff.Recursion.Split.history_step_sound
  Spliff.Recursion.Split.history_acc_sound
  Spliff.Recursion.Split.history_base
  Spliff.Recursion.Split.history_last
  Spliff.Recursion.Split.history_valid
  Spliff.Recursion.bitsVal_range
  Spliff.Recursion.bitsVal_complete
  Spliff.Recursion.fitsSigned_iff_signed_bits
  Spliff.Recursion.folded_wire_bound
  Spliff.Recursion.folded_row_of_column_rows
  Spliff.Recursion.folded_row_nowrap
  Spliff.Recursion.recursion_stage_row_nowrap
  Spliff.Recursion.centered_quotient_check
  Spliff.Recursion.residueWeight_spec
  Spliff.Recursion.residue_sound_complete
  Spliff.Recursion.small_zero_sound_complete
  Spliff.Recursion.radixDigit_spec
  Spliff.Recursion.radix23_chain_sound
  Spliff.Recursion.radix23_carry_fits
  Spliff.Recursion.radix23_chain_complete
  Spliff.Recursion.zero_radix23_sound_complete
  Spliff.Recursion.digit20_spec
  Spliff.Recursion.lattice_digit_matrix_check
  Spliff.Recursion.lattice_slot_product_check
  Spliff.Recursion.squareBase_eq
  Spliff.Recursion.squareForm_value
  Spliff.Recursion.wireLinkProduct_exact
  Spliff.Recursion.wireLink_square_single_sound_complete
  Spliff.Recursion.wireLink_square_two_limb_unsigned_sound_complete
  Spliff.Recursion.wireLink_square_two_limb_signed_sound_complete
  Spliff.Recursion.wireLink_square_i32_sound_complete
  Spliff.Recursion.norm_sign_bias
  Spliff.Recursion.biased_square_correction
  Spliff.Recursion.norm_range_check
  Spliff.Recursion.norm_chain_sound_complete
  Spliff.Recursion.wireLink_norm_iff
  Spliff.Recursion.norm_cap_fits
  Spliff.Recursion.dot60_moduli_facts
  Spliff.Recursion.dot60_crt_exact
  Spliff.Recursion.dot60_sound
  Spliff.Recursion.karatsuba3_20_mul_sound_complete
  Spliff.Recursion.dot60_wireLink_karatsuba_sound_complete
  Spliff.Recursion.dot60_wireLink_schoolbook_sound_complete
  Spliff.Recursion.dot60_wireLink_l1_headroom
  Spliff.Recursion.dot60_row_headroom
  Spliff.Recursion.mul60_limbs_sound_complete
  Spliff.Recursion.dot60_bit_rows
  Spliff.Recursion.dot60_rows_iff
  Spliff.Recursion.dot60_carry_iff
  Spliff.Recursion.ntt16_slot8_mul_sound
  Spliff.Recursion.balDigit_contraction
  Spliff.Recursion.norm_reset_equations_hold_for_any_opening
  Spliff.Recursion.norm_reset_contraction
  Spliff.Recursion.norm_reset_honest_fold_invariant
  Spliff.Recursion.iter_norm_reset_honest_invariant
  Spliff.Recursion.norm_reset_parameters_as_run
  Spliff.Recursion.norm_reset_honest_fold_invariant_as_run
  Spliff.Recursion.reset_targets_unmix_given_digit_openings
  Spliff.Recursion.fold_targets_unmix_given_ring_openings
  Spliff.Recursion.iter_norm_reset_equations_hold_for_any_openings
  Spliff.Recursion.iter_norm_reset_contraction
  Spliff.Recursion.reset_bound_three_steps_as_run
  Spliff.Recursion.reset_bound_after_any_opening_as_run
  Spliff.Recursion.identity_block_opens_every_target
  Spliff.Recursion.norm_reset_decider_accepts_unopened_claim
  Spliff.Recursion.norm_reset_decider_accepts_every_target
  Spliff.Recursion.geomNodes_eq_sum_pow
  Spliff.Recursion.geomNodes_closed
  Spliff.Recursion.tree_conditional_extraction
  Spliff.Recursion.treeBudget_arithmetic
  Spliff.Recursion.chain_conditional_extraction
  Spliff.Recursion.chainBudget_arithmetic
  Spliff.Recursion.treeBudget_union_bound
  Spliff.Recursion.chainBudget_union_bound
  Spliff.Recursion.tree_conditional_completeness
  Spliff.Recursion.tree_level_linear_loss
  Spliff.Recursion.chain_completeness_linear_loss
  Spliff.Recursion.Split.verify_iff_opened
  Spliff.Recursion.Split.linear_loss
