import Spliff.UnifiedProtocol
import Spliff.Srel.Weighted
import PositiveConeGram.Falsifiers

/-!
# `Spliff.DesignLaws` — Seven Semantic Design Laws, Converses & Falsifiability Teeth (`Tooth 8..12`)

Crystallizes the seven guiding architectural invariants of SPLIFF v0.3 together with
constructive counterexamples ("teeth") showing that each design boundary is sharp,
continuing the falsifiability tradition of `PositiveConeGram.Falsifiers` (`tooth1..tooth7`):

1. **Law 1 & Tooth 8** (`cone_monotone_composition_iff`, `tooth8_finite_char_defect_and_onehot_collapse`):
   Characteristic-zero exclusivity & cancellation-free additive composition of Boolean defects
   over `ℤ`, vs. explicit modular cancellation witnesses for every finite modulus `p ≥ 2`
   (including multi-hot `[1, 1, 1]` collapse at `p = 2`).
2. **Law 2 & Tooth 9** (`v8_row_independent_headroom_vs_v7_row_ceiling`, `tooth9_quadratic_v7_onehot_epoch_wrap`):
   Row-height-independent linear `(V8)` integer headroom (`< P60 / 2` for all `N : Nat` up to
   `w ≤ 16, K ≤ 1024`), vs. the exact quadratic `(V7)` wraparound cliff (`N_max = 8256` at
   `w = 8, K = 128, B_alpha = 127`, exceeding `P60 / 2` at `N = 8257` with modular wrap ambiguity).
3. **Law 3** (`scalar_fold_minimal_partial_state`):
   Scalar integer folding `Z = W * Alpha` updates arbitrary row linear functionals over `Slot.E`
   with `w_upd = 1` field element per column, whereas any summary `H : R_60 → Fin m → F`
   recovering monomial constant-term evaluations `(X^s · w)_0` for `s < k` requires `m ≥ k`
   (`m ≥ 64` for full `R_60`, a `64×` information-theoretic separation).
4. **Law 4, Tooth 10 & Tooth 11** (`tooth10_r60_zero_divisor_above_unit_horizon`,
   `tooth11_bimodal_sign_asymmetry_and_chain_ring_roots`):
   Sharpness of the `||f||_∞ ≤ 63` unit horizon in `R_60` via an explicit 8-term zero-divisor
   with `||f_zd||_∞ = 132` (`mulRq P60 64 f_zd g_zd = 0` and universal non-invertibility);
   bimodal revealed-sign posterior asymmetry (Whiteout §4.6); and `2^k > 2` quadratic roots of
   `X^2 = 0` in the chain ring `ℤ / 2^{2k}ℤ` (`k ≥ 2`).
5. **Law 5 & Tooth 12** (`minimal_constant_term_ties_iff`, `tooth12_single_tie_2_pow_60_ceiling`):
   Exact `1 / P60^t` kernel density for `t` independent constant-term projections over `F_{P60}^n`,
   proving `2^128 ≤ P60^t ↔ 3 ≤ t` (`t = 3` is minimal), while `t = 1` has forgery rate `> 2^{-60}`.
6. **Law 6** (`heterogeneous_schedule_invariance`):
   `CompositeEngine` work-stealing schedule & arrival-permutation invariance across `D`
   heterogeneous devices for both canonical-order transcript digests and associative-commutative
   folded accumulators `(G_global, Y_global, Z)`.
7. **Law 7** (`grief_repellent_fault_localization`, `flat_continuation_chain_soundness`):
   General `(t, N)` linear share-folding grief-repellence (honest shares are never accused;
   any aggregate mismatch pinpoints a corrupt share in-band) and zero-gap `C`-chunk flat
   continuation reachability (`Reach C S_0 S_C` or an explicit hash collision).
-/

namespace Spliff.DesignLaws

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open Spliff.PaperProofs
open Spliff.SingleRingZeroBridge
open Spliff.UnifiedProtocol
open Lean.Grind

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

/-! ## Law 1 & Tooth 8: Characteristic-Zero Exclusivity & Monotone Defect Composition -/

private theorem tableDefect_nonneg (tbl : List (List Int)) :
    0 ≤ (tbl.map sumBoolDefect).sum := by
  induction tbl with
  | nil => decide
  | cons col rest ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Int.add_nonneg (sumBoolDefect_nonneg col) ih

private theorem tableDefect_eq_zero_iff (tbl : List (List Int)) :
    (tbl.map sumBoolDefect).sum = 0 ↔ ∀ col ∈ tbl, ∀ x ∈ col, x = 0 ∨ x = 1 := by
  induction tbl with
  | nil => simp
  | cons col rest ih =>
    simp only [List.map_cons, List.sum_cons, List.mem_cons]
    have h1 := sumBoolDefect_nonneg col
    have h2 := tableDefect_nonneg rest
    constructor
    · intro hz c hc
      have hcol0 : sumBoolDefect col = 0 := by omega
      have hrest0 : (rest.map sumBoolDefect).sum = 0 := by omega
      rcases hc with rfl | hmem
      · exact (sumBoolDefect_eq_zero_iff c).mp hcol0
      · exact ih.mp hrest0 c hmem
    · intro hall
      have hcol0 := (sumBoolDefect_eq_zero_iff col).mpr (hall col (.inl rfl))
      have hrest0 := ih.mpr (fun c hc => hall c (.inr hc))
      omega

/-- **Law 1 (`cone_monotone_composition_iff`)**:
Over `ℤ`, summing positive-cone Boolean defects `x * (x - 1)` across an arbitrary
hierarchy of shards, tables, and columns is nonnegative and cancellation-free:
the total defect vanishes iff every coordinate of every column of every table in
every shard lies in `{0, 1}`. -/
theorem cone_monotone_composition_iff (shards : List (List (List Int))) :
    0 ≤ (shards.map fun tbl => (tbl.map sumBoolDefect).sum).sum ∧
    ((shards.map fun tbl => (tbl.map sumBoolDefect).sum).sum = 0 ↔
      ∀ tbl ∈ shards, ∀ col ∈ tbl, ∀ x ∈ col, x = 0 ∨ x = 1) := by
  induction shards with
  | nil => simp
  | cons tbl rest ih =>
    simp only [List.map_cons, List.sum_cons, List.mem_cons]
    have h1 := tableDefect_nonneg tbl
    have h2 := ih.1
    refine ⟨Int.add_nonneg h1 h2, ?_⟩
    constructor
    · intro hz t ht
      have ht0 : (tbl.map sumBoolDefect).sum = 0 := by omega
      have hr0 : (rest.map fun u => (u.map sumBoolDefect).sum).sum = 0 := by omega
      rcases ht with rfl | hmem
      · exact (tableDefect_eq_zero_iff t).mp ht0
      · exact ih.2.mp hr0 t hmem
    · intro hall
      have ht0 := (tableDefect_eq_zero_iff tbl).mpr (hall tbl (.inl rfl))
      have hr0 := ih.2.mpr (fun t ht => hall t (.inr ht))
      omega

private theorem sumBoolDefect_replicate (n : Nat) (a : Int) :
    sumBoolDefect (List.replicate n a) = (n : Int) * boolDefect a := by
  induction n with
  | zero => simp [sumBoolDefect]
  | succ n ih =>
    simp only [List.replicate_succ, sumBoolDefect, ih, Int.natCast_add, Int.add_mul]
    omega

/-- **Tooth 8 (`tooth8_finite_char_defect_and_onehot_collapse`)**:
Positivity-based Boolean defect aggregation fails in **every** finite characteristic `p ≥ 2`:
1. At `p = 2`: `boolDefect x % 2 = 0` for every integer `x`, AND the multi-hot bit vector
   `e = [1, 1, 1]` passes the linear mod-2 one-hot check `e.sum % 2 = 1` while failing
   `IsOneHot e` (`e.sum = 3 ≠ 1`).
2. For every `p ≥ 3`: the non-empty witness `w = List.replicate p 2` has every entry
   strictly non-Boolean modulo `p` (`x % p ≠ 0 ∧ x % p ≠ 1`) and strictly positive integer
   defect `sumBoolDefect w = 2 * p > 0`, yet cancels completely modulo `p`
   (`(sumBoolDefect w) % p = 0`). -/
theorem tooth8_finite_char_defect_and_onehot_collapse (p : Nat) (_hp : 2 ≤ p) :
    -- (a) Characteristic-2 collapse: every integer passes `boolDefect mod 2`, and `[1,1,1]` breaks mod-2 one-hot
    ((∀ x : Int, boolDefect x % 2 = 0) ∧
     let e : List Int := [1, 1, 1]
     (∀ x ∈ e, x = 0 ∨ x = 1) ∧ e.sum % 2 = 1 ∧ e.sum ≠ 1 ∧ ¬ IsOneHot e) ∧
    -- (b) Every modulus `p ≥ 3`: explicit witness with all entries non-Boolean mod `p` yet total defect `≡ 0 (mod p)`
    (3 ≤ p →
      ∃ w : List Int,
        w.length = p ∧
        (∀ x ∈ w, x % (p : Int) ≠ 0 ∧ x % (p : Int) ≠ 1) ∧
        0 < sumBoolDefect w ∧
        sumBoolDefect w % (p : Int) = 0) := by
  refine ⟨⟨boolDefect_even, ?_, by decide, by decide, ?_⟩, ?_⟩
  · intro x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl <;> exact .inr rfl
  · intro hoh
    rcases hoh with ⟨_, hrest⟩ | ⟨h0, _⟩
    · have := hrest 1 (.head _)
      omega
    · omega
  · intro hp3
    refine ⟨List.replicate p 2, List.length_replicate, ?_, ?_, ?_⟩
    · intro x hx
      have h2 : x = 2 := (List.mem_replicate.mp hx).2
      subst h2
      have hmod : (2 : Int) % (p : Int) = 2 := Int.emod_eq_of_lt (by decide) (by omega)
      omega
    · rw [sumBoolDefect_replicate]
      change 0 < (p : Int) * 2
      omega
    · rw [sumBoolDefect_replicate]
      change ((p : Int) * 2) % (p : Int) = 0
      exact Int.mul_emod_right (p : Int) 2

/-! ## Law 2 & Tooth 9: Linear `(V8)` Row-Height Independence vs. Quadratic `(V7)` Wrap Cliff -/

private theorem finSum_natAbs_le {n : Nat} (f : Fin n → Int) :
    (finSum f).natAbs ≤ finSum (fun i => ((f i).natAbs : Int)) := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, finSum]
    have h1 := Int.natAbs_add_le (finSum fun i : Fin n => f i.castSucc) (f (Fin.last n))
    have h2 := ih (fun i => f i.castSucc)
    simp only [Fin.castSucc, Fin.castAdd, Fin.castLE, Fin.last] at *
    omega

private theorem finSum_const_le {n : Nat} (f : Fin n → Int) (B : Nat)
    (hf : ∀ i, (f i).natAbs ≤ B) :
    (finSum f).natAbs ≤ n * B := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, Nat.succ_mul]
    have h1 := Int.natAbs_add_le
      (finSum fun i : Fin n => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (f ⟨n, Nat.lt_succ_self n⟩)
    have h2 := ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => hf _)
    have h3 := hf ⟨n, Nat.lt_succ_self n⟩
    omega

private theorem finSum_mul_bound {n : Nat} (a b : Fin n → Int) (B : Nat)
    (hb : ∀ i, (b i).natAbs ≤ B) :
    ((finSum fun i => a i * b i).natAbs : Int) ≤
      (finSum fun i => ((a i).natAbs : Int)) * (B : Int) := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, finSum, Int.add_mul]
    have h1 := Int.natAbs_add_le
      (finSum fun i : Fin n => a ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ * b ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (a ⟨n, Nat.lt_succ_self n⟩ * b ⟨n, Nat.lt_succ_self n⟩)
    have h2 := ih (fun i => a ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (fun i => b ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => hb _)
    have h3 : ((a ⟨n, Nat.lt_succ_self n⟩ * b ⟨n, Nat.lt_succ_self n⟩).natAbs : Int) ≤
        ((a ⟨n, Nat.lt_succ_self n⟩).natAbs : Int) * (B : Int) := by
      rw [Int.natAbs_mul, Int.natCast_mul]
      exact Int.mul_le_mul_of_nonneg_left (Int.ofNat_le.mpr (hb ⟨n, Nat.lt_succ_self n⟩))
        (Int.natCast_nonneg _)
    omega

/-- **Law 2 (`v8_row_independent_headroom_vs_v7_row_ceiling`)**:
The table height does not enter this row bound. For any chunk bit-width `w ≤ 16`,
any column count `K ≤ 1024`, and any fold alphabet bound `B_alpha ≤ 127`:
1. Placing a width-`w` one-hot or linear port check `O_r W = U_r`
   (`||O_r||_1 + |U_r| ≤ 2^w + 1`) into `(V8)` yields folded integer residual
   `|(O_r Z - U_r (1ᵀ α))| ≤ (2^w + 1) * K * B_alpha < P60 / 2` — **strictly independent
   of `N`**, so congruence modulo `P60` lifts unconditionally to exact equality over `ℤ`.
2. In the flat `d = 1` `(V8)` regime (`w ≤ 8`), `2^w ≤ 256` fits in a single `B4` ring
   (`B4_N = 256`). The arithmetic bound at `K = 256` leaves `> 35` bits of linear
   headroom (`(2^w + 1) * 256 * 127 < 2^24 < P60 / 2`). -/
theorem v8_row_independent_headroom_vs_v7_row_ceiling
    (M K w : Nat) (B_alpha : Nat)
    (hw : w ≤ 16) (hK : K ≤ 1024) (hB : B_alpha ≤ 127)
    (O_r : Fin M → Int) (U_r : Int)
    (W : Fin M → Fin K → Int) (hW : ∀ m a, W m a = 0 ∨ W m a = 1)
    (Alpha : Fin K → Int) (hA : ∀ a, (Alpha a).natAbs ≤ B_alpha)
    (hL1 : finSum (fun m => ((O_r m).natAbs : Int)) + (U_r.natAbs : Int) ≤ (2 ^ w + 1 : Nat)) :
    let Z : Fin M → Int := fun m => finSum fun a => W m a * Alpha a
    let alphaSum : Int := finSum Alpha
    let res : Int := (finSum fun m => O_r m * Z m) - U_r * alphaSum
    res.natAbs ≤ (2 ^ w + 1) * K * B_alpha ∧
    res.natAbs < P60 / 2 ∧
    (res % (P60 : Int) = 0 → res = 0) ∧
    (w ≤ 8 → 2 ^ w ≤ 256 ∧ (2 ^ w + 1) * 256 * 127 < 2 ^ 24) := by
  intro Z alphaSum res
  have hZ : ∀ m, (Z m).natAbs ≤ K * B_alpha := by
    intro m
    apply finSum_const_le
    intro a
    rw [Int.natAbs_mul]
    rcases hW m a with h0 | h1
    · simp [h0]
    · simp [h1, hA a]
  have hAS : alphaSum.natAbs ≤ K * B_alpha := finSum_const_le Alpha B_alpha hA
  have hdot := finSum_mul_bound O_r Z (K * B_alpha) hZ
  have hU : ((U_r * alphaSum).natAbs : Int) ≤ (U_r.natAbs : Int) * ((K * B_alpha : Nat) : Int) := by
    rw [Int.natAbs_mul, Int.natCast_mul]
    exact Int.mul_le_mul_of_nonneg_left (Int.ofNat_le.mpr hAS) (Int.natCast_nonneg _)
  have hres_int : (res.natAbs : Int) ≤ ((2 ^ w + 1) * K * B_alpha : Nat) := by
    have htri := Int.natAbs_sub_le (finSum fun m => O_r m * Z m) (U_r * alphaSum)
    have hsum : ((finSum fun m => O_r m * Z m).natAbs : Int) + ((U_r * alphaSum).natAbs : Int) ≤
        (finSum (fun m => ((O_r m).natAbs : Int)) + (U_r.natAbs : Int)) *
          ((K * B_alpha : Nat) : Int) := by
      rw [Int.add_mul]; omega
    have hstep := Int.mul_le_mul_of_nonneg_right hL1 (Int.natCast_nonneg (K * B_alpha))
    have hcast : (((2 ^ w + 1 : Nat) : Int) * ((K * B_alpha : Nat) : Int)) =
        (((2 ^ w + 1) * K * B_alpha : Nat) : Int) := by
      rw [← Int.natCast_mul, Nat.mul_assoc]
    omega
  have hres : res.natAbs ≤ (2 ^ w + 1) * K * B_alpha := Int.ofNat_le.mp hres_int
  have hpow : 2 ^ w ≤ 2 ^ 16 := Nat.pow_le_pow_right (by decide) hw
  have hcap : (2 ^ w + 1) * K * B_alpha ≤ (2 ^ 16 + 1) * 1024 * 127 := by
    have h1 : (2 ^ w + 1) * K ≤ (2 ^ 16 + 1) * 1024 :=
      Nat.mul_le_mul (Nat.add_le_add_right hpow 1) hK
    exact Nat.mul_le_mul h1 hB
  have hlt : res.natAbs < P60 / 2 := by
    have hnum : (2 ^ 16 + 1) * 1024 * 127 < P60 / 2 := by decide
    omega
  refine ⟨hres, hlt, ?_, ?_⟩
  · intro hmod
    have hdvd : (P60 : Int) ∣ res := Int.dvd_of_emod_eq_zero hmod
    exact Int.eq_zero_of_dvd_of_natAbs_lt_natAbs hdvd (by unfold P60 at *; omega)
  · intro hw8
    have h28 : 2 ^ w ≤ 2 ^ 8 := Nat.pow_le_pow_right (by decide) hw8
    have h256 : 2 ^ w ≤ 256 := h28
    refine ⟨h256, ?_⟩
    have : (2 ^ w + 1) * 256 * 127 ≤ (256 + 1) * 256 * 127 := by
      exact Nat.mul_le_mul_right 127 (Nat.mul_le_mul_right 256 (Nat.add_le_add_right h256 1))
    have hlt24 : (256 + 1) * 256 * 127 < 2 ^ 24 := by decide
    omega

/-- **Tooth 9 (`tooth9_quadratic_v7_onehot_epoch_wrap`)**:
In sharp contrast to Law 2's row-independent `(V8)` headroom, encoding a width-8 one-hot
constraint `2 * (∑_{v < 2^8} e_v - 1) ∈ {0, 1}` inside quadratic `(V7)` gives worst-case
folded row magnitude `B_V = 2 * (2^8 + 1) * 128 * 127 = 8,355,584`, whose `N`-row Gram
accumulation `N * B_V^2` hits an exact wraparound cliff at `N_max = 8,256`:
1. `8256 * B_V^2 < P60 / 2` (fits),
2. `8257 * B_V^2 > P60 / 2` (wraps past the signed half-modulus!),
3. At `N = 8257`, `g_true = 8257 * B_V^2` and `g_cheat = g_true - P60` are two distinct
   integers with `g_true % P60 = g_cheat % P60` and `|g_cheat| < P60 / 2 < g_true`, breaking
   unique centered lifting from `P60` to `ℤ`! -/
theorem tooth9_quadratic_v7_onehot_epoch_wrap :
    let B_V : Nat := 2 * (2 ^ 8 + 1) * 128 * 127
    let gTrue : Int := (8257 : Int) * (B_V : Int) * (B_V : Int)
    let gCheat : Int := gTrue - (P60 : Int)
    B_V = 8355584 ∧
    8256 * (B_V * B_V) < P60 / 2 ∧
    P60 / 2 < 8257 * (B_V * B_V) ∧
    gTrue ≠ gCheat ∧
    gTrue % (P60 : Int) = gCheat % (P60 : Int) ∧
    gCheat.natAbs < P60 / 2 ∧
    (P60 / 2 : Int) < gTrue := by
  decide +kernel

/-! ## Law 3: Scalar-Fold State Minimality (`w_upd = 1` vs. Negacyclic Ring-Fold `w_upd ≥ k`) -/

/-- Exact base-`q` positional encoding `(Fin n → Fin q) ≃ Fin (q ^ n)` (no list enumeration). -/
private def encodeFin (q : Nat) (hq : 0 < q) : (n : Nat) → (Fin n → Fin q) → Fin (q ^ n)
  | 0, _ => ⟨0, by simp⟩
  | n + 1, f =>
    let rest := encodeFin q hq n (fun i => f i.castSucc)
    let last := f (Fin.last n)
    ⟨rest.val + q ^ n * last.val, by
      have hr := rest.isLt
      have hl := last.isLt
      have hcomm : q ^ n * q = q * q ^ n := Nat.mul_comm _ _
      rw [Nat.pow_succ]
      have h1 : q ^ n * last.val + q ^ n ≤ q ^ n * q := by
        rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ hl
      omega⟩

private theorem encodeFin_inj (q : Nat) (hq : 0 < q) :
    ∀ (n : Nat) (f g : Fin n → Fin q), encodeFin q hq n f = encodeFin q hq n g → f = g
  | 0, f, g, _ => funext fun i => absurd i.isLt (Nat.not_lt_zero _)
  | n + 1, f, g, heq => by
    have hval := congrArg Fin.val heq
    dsimp only [encodeFin] at hval
    have hpos : 0 < q ^ n := Nat.pow_pos hq
    have hrf := (encodeFin q hq n (fun i => f i.castSucc)).isLt
    have hrg := (encodeFin q hq n (fun i => g i.castSucc)).isLt
    have hmod : (encodeFin q hq n (fun i => f i.castSucc)).val =
        (encodeFin q hq n (fun i => g i.castSucc)).val := by
      have h1 := congrArg (· % q ^ n) hval
      rw [Nat.add_mul_mod_self_left, Nat.add_mul_mod_self_left,
        Nat.mod_eq_of_lt hrf, Nat.mod_eq_of_lt hrg] at h1
      exact h1
    have hdiv : (f (Fin.last n)).val = (g (Fin.last n)).val := by
      have h2 : q ^ n * (f (Fin.last n)).val = q ^ n * (g (Fin.last n)).val := by omega
      exact Nat.eq_of_mul_eq_mul_left hpos h2
    have hpre := encodeFin_inj q hq n (fun i => f i.castSucc) (fun i => g i.castSucc) (Fin.ext hmod)
    funext i
    by_cases hi : i.val < n
    · have hcast : (⟨i.val, hi⟩ : Fin n).castSucc = i := Fin.ext rfl
      rw [← hcast]
      exact congrFun hpre ⟨i.val, hi⟩
    · have hlast : i = Fin.last n := Fin.ext (by have := i.isLt; simp [Fin.last]; omega)
      rw [hlast]
      exact Fin.ext hdiv

/-- Exact pigeonhole principle on `Fin a → Fin b` without enumerating elements. -/
private theorem fin_injective_le : ∀ {a b : Nat} (f : Fin a → Fin b),
    (∀ x y, f x = f y → x = y) → a ≤ b
  | 0, _, _, _ => Nat.zero_le _
  | a + 1, 0, f, _ => absurd (f ⟨0, Nat.succ_pos a⟩).isLt (Nat.not_lt_zero _)
  | a + 1, b + 1, f, hinj => by
    let piv := f (Fin.last a)
    let g : Fin a → Fin b := fun i =>
      let y := f i.castSucc
      if h : y.val < piv.val then ⟨y.val, by have := piv.isLt; omega⟩
      else ⟨y.val - 1, by
        have hne : y ≠ piv := fun eq => by
          have := hinj i.castSucc (Fin.last a) eq
          have hlt := i.isLt
          have hv := congrArg Fin.val this
          simp [Fin.castSucc, Fin.last] at hv
          omega
        have hvy : y.val ≠ piv.val := fun e => hne (Fin.ext e)
        have := y.isLt
        omega⟩
    have hginj : ∀ x y : Fin a, g x = g y → x = y := by
      intro x y hxy
      have hv := congrArg Fin.val hxy
      dsimp only [g] at hv
      have hxne : (f x.castSucc).val ≠ piv.val := fun e => by
        have hEq := hinj x.castSucc (Fin.last a) (Fin.ext e)
        have hlt := x.isLt
        have h0 := congrArg Fin.val hEq
        simp [Fin.castSucc, Fin.last] at h0; omega
      have hyne : (f y.castSucc).val ≠ piv.val := fun e => by
        have hEq := hinj y.castSucc (Fin.last a) (Fin.ext e)
        have hlt := y.isLt
        have h0 := congrArg Fin.val hEq
        simp [Fin.castSucc, Fin.last] at h0; omega
      have heq : (f x.castSucc).val = (f y.castSucc).val := by
        split at hv <;> split at hv <;> dsimp only at hv <;> omega
      have hcast := hinj x.castSucc y.castSucc (Fin.ext heq)
      exact Fin.ext (by simpa [Fin.castSucc] using congrArg Fin.val hcast)
    exact Nat.succ_le_succ (fin_injective_le g hginj)

/-- Negacyclic monomial `X^s` in `R_60` (`s < 64`). -/
def monomialRq (s : Nat) : R60 :=
  fun i => if i.val = s then 1 else 0

private theorem sumFq_single_64 (f : Nat → F) (s : Nat) (hs : s < 64)
    (hzero : ∀ i, i < 64 → i ≠ s → f i = 0) :
    sumFq P60 64 f = f s := by
  have aux : ∀ n, n ≤ 64 →
      sumFq P60 n f = if s < n then f s else 0 := by
    intro n hn
    induction n with
    | zero => simp [sumFq]
    | succ n ih =>
      rw [sumFq, ih (by omega)]
      by_cases hsn : s = n
      · subst hsn
        simp only [Nat.lt_irrefl, ↓reduceIte, Nat.lt_succ_self]
        grind only
      · have hfn : f n = 0 := hzero n (by omega) (fun e => hsn e.symm)
        rw [hfn]
        by_cases hlt : s < n
        · simp only [hlt, show s < n + 1 by omega, ↓reduceIte]
          grind only
        · simp only [hlt, show ¬(s < n + 1) by omega, ↓reduceIte]
          decide
  simpa [hs] using aux 64 (Nat.le_refl 64)

private theorem monomial_mul_const_term (s : Nat) (hs : s < 64) (w : R60) :
    mulRq P60 64 (monomialRq s) w 0 =
      if h0 : s = 0 then w 0 else -w ⟨64 - s, by omega⟩ := by
  unfold mulRq
  rw [sumFq_single_64 _ s hs]
  · simp only [Fin.val_zero]
    by_cases h0 : s = 0
    · subst h0
      simp [monomialRq, Semiring.one_mul]
    · have hle : ¬(s ≤ 0) := by omega
      have hms : s % 64 = s := Nat.mod_eq_of_lt hs
      have hmj : (64 - s) % 64 = 64 - s := Nat.mod_eq_of_lt (by omega)
      simp only [h0, hle, ↓reduceIte, ↓reduceDIte, Nat.zero_add, hms, hmj, monomialRq,
        Semiring.one_mul]
  · intro i hi hne
    have hmi : i % 64 = i := Nat.mod_eq_of_lt hi
    simp only [monomialRq, hmi, hne, ↓reduceIte, Semiring.zero_mul]
    split <;> decide

section ScalarFoldRing
attribute [local instance] Semiring.natCast Ring.intCast

private theorem finFold_mul_left {R : Type} [CommRing R] {n : Nat} (c : R) (f : Fin n → R) :
    (List.finRange n).foldr (fun i acc => c * f i + acc) (0 : R) =
      c * (List.finRange n).foldr (fun i acc => f i + acc) (0 : R) := by
  have aux : ∀ l : List (Fin n),
      l.foldr (fun i acc => c * f i + acc) (0 : R) =
      c * l.foldr (fun i acc => f i + acc) (0 : R) := by
    intro l
    induction l with
    | nil => simp only [List.foldr_nil]; grind only
    | cons x xs ih => simp only [List.foldr_cons, ih]; grind only
  exact aux (List.finRange n)

private theorem finFold_swap {R : Type} [CommRing R] {m n : Nat} (f : Fin m → Fin n → R) :
    (List.finRange m).foldr (fun i acc =>
      (List.finRange n).foldr (fun j acc2 => f i j + acc2) (0 : R) + acc) (0 : R) =
    (List.finRange n).foldr (fun j acc2 =>
      (List.finRange m).foldr (fun i acc => f i j + acc) (0 : R) + acc2) (0 : R) := by
  have aux : ∀ (l₁ : List (Fin m)) (l₂ : List (Fin n)),
      l₁.foldr (fun i acc => l₂.foldr (fun j acc2 => f i j + acc2) (0 : R) + acc) (0 : R) =
      l₂.foldr (fun j acc2 => l₁.foldr (fun i acc => f i j + acc) (0 : R) + acc2) (0 : R) := by
    intro l₁ l₂
    induction l₁ with
    | nil =>
      simp only [List.foldr_nil]
      induction l₂ with
      | nil => rfl
      | cons y ys ihy =>
        simp only [List.foldr_cons]
        rw [← ihy]
        grind only
    | cons x xs ih =>
      simp only [List.foldr_cons, ih]
      clear ih
      induction l₂ with
      | nil => simp only [List.foldr_nil]; grind only
      | cons y ys ihy =>
        simp only [List.foldr_cons]
        rw [← ihy]
        grind only
  exact aux (List.finRange m) (List.finRange n)

private theorem intCast_foldr {R : Type} [CommRing R] {n : Nat} (f : Fin n → Int) :
    (Int.cast ((List.finRange n).foldr (fun i acc => f i + acc) 0) : R) =
      (List.finRange n).foldr (fun i acc => (Int.cast (f i) : R) + acc) (0 : R) := by
  have aux : ∀ l : List (Fin n),
      (Int.cast (l.foldr (fun i acc => f i + acc) 0) : R) =
      l.foldr (fun i acc => (Int.cast (f i) : R) + acc) (0 : R) := by
    intro l
    induction l with
    | nil => exact Ring.intCast_zero
    | cons x xs ih =>
      simp only [List.foldr_cons, Ring.intCast_add, ih]
  exact aux (List.finRange n)

private theorem scalar_fold_commRing {R : Type} [CommRing R] {M K tau : Nat}
    (ℓ : Fin M → R) (W : Fin K → Fin M → Int) (Alpha : Fin K → Fin tau → Int) (j : Fin tau) :
    (List.finRange M).foldr (fun r acc =>
      ℓ r * (Int.cast ((List.finRange K).foldr (fun a acc2 => W a r * Alpha a j + acc2) 0) : R) + acc)
      (0 : R) =
    (List.finRange K).foldr (fun a acc =>
      (Int.cast (Alpha a j) : R) *
        (List.finRange M).foldr (fun r acc2 => ℓ r * (Int.cast (W a r) : R) + acc2) (0 : R) + acc)
      (0 : R) := by
  have hstep (r : Fin M) :
      ℓ r * (Int.cast ((List.finRange K).foldr (fun a acc => W a r * Alpha a j + acc) 0) : R) =
      (List.finRange K).foldr (fun a acc =>
        (Int.cast (Alpha a j) : R) * (ℓ r * (Int.cast (W a r) : R)) + acc) (0 : R) := by
    rw [intCast_foldr, ← finFold_mul_left]
    have aux : ∀ l : List (Fin K),
        l.foldr (fun a acc => ℓ r * (Int.cast (W a r * Alpha a j) : R) + acc) (0 : R) =
        l.foldr (fun a acc =>
          (Int.cast (Alpha a j) : R) * (ℓ r * (Int.cast (W a r) : R)) + acc) (0 : R) := by
      intro l
      induction l with
      | nil => rfl
      | cons x xs _ =>
        simp only [List.foldr_cons, Ring.intCast_mul]
        grind only
    exact aux (List.finRange K)
  have hcongr : ∀ l : List (Fin M),
      l.foldr (fun r acc =>
        ℓ r * (Int.cast ((List.finRange K).foldr (fun a acc2 => W a r * Alpha a j + acc2) 0) : R) + acc)
        (0 : R) =
      l.foldr (fun r acc =>
        (List.finRange K).foldr (fun a acc2 =>
          (Int.cast (Alpha a j) : R) * (ℓ r * (Int.cast (W a r) : R)) + acc2) (0 : R) + acc)
        (0 : R) := by
    intro l
    induction l with
    | nil => rfl
    | cons r rs ih => simp only [List.foldr_cons, hstep r, ih]
  rw [hcongr (List.finRange M), finFold_swap]
  have hpull : ∀ l : List (Fin K),
      l.foldr (fun a acc =>
        (List.finRange M).foldr (fun r acc2 =>
          (Int.cast (Alpha a j) : R) * (ℓ r * (Int.cast (W a r) : R)) + acc2) (0 : R) + acc)
        (0 : R) =
      l.foldr (fun a acc =>
        (Int.cast (Alpha a j) : R) *
          (List.finRange M).foldr (fun r acc2 => ℓ r * (Int.cast (W a r) : R) + acc2) (0 : R) + acc)
        (0 : R) := by
    intro l
    induction l with
    | nil => rfl
    | cons a as _ => simp only [List.foldr_cons, finFold_mul_left]
  exact hpull (List.finRange K)

end ScalarFoldRing

/-- **Law 3 (`scalar_fold_minimal_partial_state`)**:
1. **Scalar integer folding (`w_upd = 1`)**: For any row linear functional `ℓ : Fin M → E`,
   witness columns `W : Fin K → Fin M → Int`, and scalar fold matrix `Alpha : Fin K → Fin tau → Int`,
   storing a single scalar partial `z_a = ⟨ℓ, W_a⟩ ∈ E` per column (`w_upd = 1`) recovers the
   exact folded evaluation `⟨ℓ, (W · Alpha)_j⟩ = ∑_a Alpha_{a,j} · z_a` for every `j < tau`.
2. **Negacyclic ring-fold lower bound (`w_upd ≥ k`, `k = 64` for full `R_60`)**: For any
   `k ≤ 64`, any (even nonlinear!) summary map `H : R_60 → (Fin m → F)` from which a decoder
   recovers the constant-term evaluation `(X^s · w)_0` for every monomial challenge `s < k`
   must satisfy `k ≤ m` (yielding `m ≥ 64` for `k = 64`, a `64×` separation from `w_upd = 1`). -/
theorem scalar_fold_minimal_partial_state :
    -- (1) Positive law: scalar fold updates any row functional with `w_upd = 1` element per column
    (∀ {M K tau : Nat} (ℓ : Fin M → Slot.E) (W : Fin K → Fin M → Int)
       (Alpha : Fin K → Fin tau → Int) (j : Fin tau),
      let zPart : Fin K → Slot.E := fun a =>
        (List.finRange M).foldr (fun r acc => ℓ r * Slot.embed (W a r) + acc) 0
      let Z : Fin M → Int := fun r =>
        (List.finRange K).foldr (fun a acc => W a r * Alpha a j + acc) 0
      (List.finRange M).foldr (fun r acc => ℓ r * Slot.embed (Z r) + acc) 0 =
        (List.finRange K).foldr (fun a acc => Slot.embed (Alpha a j) * zPart a + acc) 0) ∧
    -- (2) Converse: any `R_60` summary supporting `k ≤ 64` monomial constant-term evaluations requires `m ≥ k`
    (∀ {k m : Nat}, k ≤ 64 → ∀ (H : R60 → (Fin m → F))
       (decode : Fin k → (Fin m → F) → F),
      (∀ (w : R60) (s : Fin k),
        decode s (H w) = mulRq P60 64 (monomialRq s.val) w 0) →
      k ≤ m) := by
  constructor
  · intro M K tau ℓ W Alpha j
    exact scalar_fold_commRing (R := Slot.E) ℓ W Alpha j
  · intro k m hk H decode hrec
    -- Embed `Fin k → F` into the `k` coordinates `{0} ∪ {64 - s : 1 ≤ s < k}` of `R_60`
    let embedSub (v : Fin k → F) : R60 := fun idx =>
      if h0 : idx.val = 0 then
        if hk0 : 0 < k then v ⟨0, hk0⟩ else 0
      else if hhi : 64 - idx.val < k then
        -v ⟨64 - idx.val, hhi⟩
      else 0
    have hinj : ∀ u v : Fin k → F, H (embedSub u) = H (embedSub v) → u = v := by
      intro u v hHv
      funext s
      have hs64 : s.val < 64 := Nat.lt_of_lt_of_le s.isLt hk
      have heq := congrArg (decode s) hHv
      rw [hrec (embedSub u) s, hrec (embedSub v) s,
        monomial_mul_const_term s.val hs64, monomial_mul_const_term s.val hs64] at heq
      by_cases hs0 : s.val = 0
      · have hspos : 0 < k := by have := s.isLt; omega
        simp only [hs0, ↓reduceDIte, embedSub, hspos] at heq
        have hsf : s = ⟨0, hspos⟩ := Fin.ext hs0
        rw [hsf]
        exact heq
      · simp only [hs0, ↓reduceDIte] at heq
        have hnz : 64 - s.val ≠ 0 := by omega
        have hsub : 64 - (64 - s.val) = s.val := by omega
        have hlt : 64 - (64 - s.val) < k := by rw [hsub]; exact s.isLt
        have hu : embedSub u ⟨64 - s.val, by omega⟩ = -u s := by
          unfold embedSub
          simp only [hnz, ↓reduceDIte, hlt]
          exact congrArg (fun x => -u x) (Fin.ext hsub)
        have hv : embedSub v ⟨64 - s.val, by omega⟩ = -v s := by
          unfold embedSub
          simp only [hnz, ↓reduceDIte, hlt]
          exact congrArg (fun x => -v x) (Fin.ext hsub)
        rw [hu, hv] at heq
        grind only
    -- Lift injection `(Fin k → F) ↪ (Fin m → F)` to `Fin (P60^k) ↪ Fin (P60^m)`
    have hqPos : 0 < P60 := by decide
    let dec : Fin (P60 ^ k) → (Fin k → F) := fun idx s =>
      ⟨(idx.val / P60 ^ s.val) % P60, Nat.mod_lt _ hqPos⟩
    have hdec_inj : ∀ x y : Fin (P60 ^ k), dec x = dec y → x = y := by
      -- Prove positional uniqueness by induction on `k`
      have aux : ∀ (n : Nat) (x y : Nat), x < P60 ^ n → y < P60 ^ n →
          (∀ s : Fin n, (x / P60 ^ s.val) % P60 = (y / P60 ^ s.val) % P60) → x = y := by
        intro n
        induction n with
        | zero => intro x y hx hy _; simp at hx hy; omega
        | succ n ih =>
          intro x y hx hy hall
          have h0 := hall ⟨0, Nat.succ_pos n⟩
          simp only [Nat.pow_zero, Nat.div_one] at h0
          have hqx : x / P60 < P60 ^ n := by
            rw [Nat.pow_succ, Nat.mul_comm] at hx
            exact Nat.div_lt_of_lt_mul hx
          have hqy : y / P60 < P60 ^ n := by
            rw [Nat.pow_succ, Nat.mul_comm] at hy
            exact Nat.div_lt_of_lt_mul hy
          have hdiv := ih (x / P60) (y / P60) hqx hqy (fun s => by
            have hs := hall ⟨s.val + 1, Nat.succ_lt_succ s.isLt⟩
            simpa only [Nat.pow_succ, Nat.mul_comm (P60 ^ s.val) P60, Nat.div_div_eq_div_mul] using hs)
          rw [← Nat.div_add_mod x P60, ← Nat.div_add_mod y P60, hdiv, h0]
      intro x y hxy
      exact Fin.ext (aux k x.val y.val x.isLt y.isLt (fun s => congrArg Fin.val (congrFun hxy s)))
    let phi : Fin (P60 ^ k) → Fin (P60 ^ m) := fun idx =>
      encodeFin P60 hqPos m (H (embedSub (dec idx)))
    have hphi_inj : ∀ x y, phi x = phi y → x = y := fun x y hxy =>
      hdec_inj x y (hinj _ _ (encodeFin_inj P60 hqPos m _ _ hxy))
    have hpowLe : P60 ^ k ≤ P60 ^ m := fin_injective_le phi hphi_inj
    apply Classical.byContradiction
    intro hgt
    have hlt : m < k := by omega
    have hstrict : P60 ^ m < P60 ^ k := Nat.pow_lt_pow_right (by decide : 1 < P60) hlt
    omega

/-! ## Law 4, Tooth 10 & Tooth 11: Sharpness of `R_60` Unit Horizon, Bimodal Sign Leak & Chain-Ring Roots -/

/-- 8D LLL-discovered short zero-divisor coefficients in `ℤ[X^8] ⊂ R_60` (`||f_zd||_∞ = 132`):
`f_zd(X) = -63 - 132 X^8 - 71 X^{16} + 38 X^{24} - 27 X^{32} - 94 X^{40} - 110 X^{48} + 48 X^{56}`
satisfies `f_zd(ζ_16) ≡ 0 (mod P60)`, hence `(X^8 - ζ_16) ∣ f_zd(X)` in `F_{P60}[X]`. -/
def zdCoeff8 : Fin 8 → Int
  | ⟨0, _⟩ => -63
  | ⟨1, _⟩ => -132
  | ⟨2, _⟩ => -71
  | ⟨3, _⟩ => 38
  | ⟨4, _⟩ => -27
  | ⟨5, _⟩ => -94
  | ⟨6, _⟩ => -110
  | ⟨7, _⟩ => 48

/-- Sparse 64-coefficient integer lift of the short zero-divisor (`||zdPolyInt||_∞ = 132`). -/
def zdPolyInt : Fin 64 → Int :=
  fun i => if i.val % 8 = 0 then zdCoeff8 ⟨i.val / 8, by have := i.isLt; omega⟩ else 0

/-- Short zero-divisor `f_zd ∈ R_60`. -/
def f_zd : R60 := intToRq P60 64 zdPolyInt

/-- Explicit nonzero cofactor `g_zd(X) = (X^{64} + 1) / (X^8 - ζ_16) = ∑_{i < 8} ζ_16^{7 - i} X^{8i} ∈ R_60`. -/
def g_zd : R60 :=
  fun i => if i.val % 8 = 0 then (Fin.ofNat P60 ZETA16 : F) ^ (7 - i.val / 8) else 0

/-- **Law 4 & Tooth 10 (`tooth10_r60_zero_divisor_above_unit_horizon`)**:
Pairs the positive Lyubashevsky–Seiler unit horizon (`||h||_∞ ≤ 63 → unit in R_60`) with
a constructive, kernel-checked **short zero-divisor** `f_zd ∈ R_60` of infinity norm
`||f_zd||_∞ = 132` (just `2.1×` above `63`):
1. Every nonzero `h : Fin 64 → Int` with `||h||_∞ ≤ 63` is a two-sided unit in `R_60`;
2. `||zdPolyInt||_∞ = 132` (`∀ i, |zdPolyInt i| ≤ 132` and `|zdPolyInt 8| = 132`);
3. Both `f_zd` and `g_zd` are nonzero in `R_60`, yet `mulRq P60 64 f_zd g_zd = zeroRq P60 64`;
4. `f_zd` has NO inverse in `R_60` (`∀ u : R60, mulRq P60 64 f_zd u ≠ oneRq P60 64`). -/
theorem tooth10_r60_zero_divisor_above_unit_horizon :
    -- (1) Positive unit horizon: `||h||_∞ ≤ 63` forces invertibility in `R_60`
    (∀ (h : Fin 64 → Int), (∃ i, h i ≠ 0) → (∀ i, (h i).natAbs ≤ 63) →
      let f := intToRq P60 64 h
      let u := invRq P60 3 ZETA16 f
      mulRq P60 64 f u = oneRq P60 64 ∧ mulRq P60 64 u f = oneRq P60 64) ∧
    -- (2) Short zero-divisor norm `||zdPolyInt||_∞ = 132`
    ((∀ i : Fin 64, (zdPolyInt i).natAbs ≤ 132) ∧ (zdPolyInt ⟨8, by decide⟩).natAbs = 132) ∧
    -- (3) Explicit nonzero zero-divisor pair `f_zd * g_zd = 0` in `R_60`
    (f_zd ≠ zeroRq P60 64 ∧ g_zd ≠ zeroRq P60 64 ∧ mulRq P60 64 f_zd g_zd = zeroRq P60 64) ∧
    -- (4) Universal non-invertibility of `f_zd` in `R_60`
    (∀ u : R60, mulRq P60 64 f_zd u ≠ oneRq P60 64) := by
  have hf_nz : f_zd 0 ≠ 0 := by decide +kernel
  have hg_nz : g_zd ⟨56, by decide⟩ ≠ 0 := by decide +kernel
  have hprod : ∀ k : Fin 64, mulRq P60 64 f_zd g_zd k = 0 := by decide +kernel
  have hslot0 : ∀ r : Fin 8, rqToSlots P60 8 ZETA16 f_zd 0 r = 0 := by decide +kernel
  refine ⟨fun h nz bd => (p60_lyubashevsky_seiler 3 h nz bd).2,
    ⟨by decide +kernel, by decide⟩,
    ⟨fun eq => hf_nz (congrFun eq 0), fun eq => hg_nz (congrFun eq ⟨56, by decide⟩),
     funext hprod⟩, ?_⟩
  intro u heq
  have ⟨_, _, hmul, _⟩ := p60_eight_slot_splitting 3
  have hm := hmul f_zd u 0
  have h0 : rqToSlots P60 8 ZETA16 f_zd 0 = zeroSlot P60 8 := funext hslot0
  have hzero_mul : mulSlot P60 8 (root 0) (zeroSlot P60 8) (rqToSlots P60 8 ZETA16 u 0) 0 = 0 := by
    unfold mulSlot zeroSlot
    have hz : ∀ n, sumFq P60 n (fun _ => (0 : F)) = 0 := by
      intro n; induction n with
      | zero => rfl
      | succ n ihn => rw [sumFq, ihn]; decide
    have hfun : (fun i =>
        let j := if i ≤ (0 : Fin 8).val then (0 : Fin 8).val - i else (0 : Fin 8).val + 8 - i
        let term := (0 : F) * rqToSlots P60 8 ZETA16 u 0 ⟨j % 8, Nat.mod_lt _ (by decide)⟩
        if i ≤ (0 : Fin 8).val then term else root 0 * term) = (fun _ => (0 : F)) := by
      funext i; dsimp only; rw [Semiring.zero_mul]; split
      · rfl
      · exact Semiring.mul_zero _
    rw [hfun, hz]
  have hone : rqToSlots P60 8 ZETA16 (oneRq P60 64) 0 0 = 1 := by decide +kernel
  have hcontra : (1 : F) = 0 := by
    rw [← hone, ← heq]
    have h1 := congrFun hm 0
    rw [h0, hzero_mul] at h1
    exact h1
  exact (by decide : (1 : F) ≠ 0) hcontra

private theorem sqNorm_sub_ne_add {n : Nat} (z s : Fin n → Int)
    (hip : finSum (fun i => z i * s i) ≠ 0) :
    finSum (fun i => (z i - s i) * (z i - s i)) ≠
      finSum (fun i => (z i + s i) * (z i + s i)) := by
  have hid : ∀ k (u v : Fin k → Int),
      finSum (fun i => (u i + v i) * (u i + v i)) -
      finSum (fun i => (u i - v i) * (u i - v i)) =
      4 * finSum (fun i => u i * v i) := by
    intro k
    induction k with
    | zero => intros; simp [finSum]
    | succ k ih =>
      intro u v
      rw [finSum, finSum, finSum, Int.mul_add]
      have hprev := ih (fun i => u ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
        (fun i => v ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      grind only
  intro heq
  have h := hid n z s
  rw [heq, Int.sub_self] at h
  omega

/-- **Tooth 11 (`tooth11_bimodal_sign_asymmetry_and_chain_ring_roots`)**:
1. **Bimodal revealed-sign leakage (Whiteout §4.6)**: For any strictly radially decreasing
   positive density `w : Int → Rat` (`∀ a b, 0 ≤ a → a < b → w b < w a`, e.g. discrete
   Gaussian `exp(-r / 2σ^2)`) and any response `z` with nonzero inner product `⟨z, s⟩ ≠ 0`
   against the secret shift `s = c x`, the posterior sign probabilities
   `p_+ = w(||z - s||^2) / (w(||z - s||^2) + w(||z + s||^2))` and `p_- = 1 - p_+` are
   **strictly unequal** (`p_+ ≠ p_-`), leaking `sign(⟨z, c x⟩)` whenever `b ∈ {±1}` is revealed.
2. **Chain-ring quadratic root blowup (`ℤ / 2^{2k}ℤ`, Kosters `2612.08110`)**: For every
   `k : Nat`, the degree-2 polynomial `X^2 = 0` over `ℤ / 2^{2k}ℤ` has at least `2^k`
   distinct roots (`m · 2^k` for `m < 2^k`), strictly exceeding `2` for every `k ≥ 2`
   (contrasting with `≤ 2` roots in `Slot8 = F_{P60^8}`). -/
theorem tooth11_bimodal_sign_asymmetry_and_chain_ring_roots :
    -- (a) Bimodal revealed-sign posterior asymmetry
    (∀ {n : Nat} (w : Int → Rat), (∀ r, 0 ≤ r → 0 < w r) →
       (∀ a b, 0 ≤ a → a < b → w b < w a) →
       ∀ (z s : Fin n → Int),
       finSum (fun i => z i * s i) ≠ 0 →
       let rMinus := finSum (fun i => (z i - s i) * (z i - s i))
       let rPlus := finSum (fun i => (z i + s i) * (z i + s i))
       w rMinus / (w rMinus + w rPlus) ≠ w rPlus / (w rMinus + w rPlus)) ∧
    -- (b) Chain-ring `ℤ / 2^{2k}ℤ` has `2^k` distinct roots of `X^2 = 0` (`2^k > 2` for `k ≥ 2`)
    (∀ k : Nat,
      let rootOf (m : Fin (2 ^ k)) : Fin (2 ^ (2 * k)) :=
        ⟨m.val * 2 ^ k, by
          have hm := m.isLt
          rw [Nat.two_mul, Nat.pow_add]
          exact Nat.mul_lt_mul_of_pos_right hm (Nat.pow_pos (by decide))⟩
      (∀ m₁ m₂, rootOf m₁ = rootOf m₂ → m₁ = m₂) ∧
      (∀ m : Fin (2 ^ k), ((rootOf m).val * (rootOf m).val) % (2 ^ (2 * k)) = 0) ∧
      (2 ≤ k → 2 < 2 ^ k)) := by
  constructor
  · intro n w hwPos hwDec z s hip
    dsimp only
    have hnn : ∀ k (f : Fin k → Int), 0 ≤ finSum (fun i => f i * f i) := by
      intro k
      induction k with
      | zero => intros; simp [finSum]
      | succ k ih =>
        intro f; rw [finSum]
        exact Int.add_nonneg (ih (fun i => f i.castSucc)) (mul_self_nonneg _)
    let rM := finSum (fun i => (z i - s i) * (z i - s i))
    let rP := finSum (fun i => (z i + s i) * (z i + s i))
    have hne := sqNorm_sub_ne_add z s hip
    have hrM : 0 ≤ rM := hnn n (fun i => z i - s i)
    have hrP : 0 ≤ rP := hnn n (fun i => z i + s i)
    have hwNe : w rM ≠ w rP := by
      by_cases hlt : rM < rP
      · exact Rat.ne_of_gt (hwDec rM rP hrM hlt)
      · have hgt : rP < rM := by omega
        exact Rat.ne_of_lt (hwDec rP rM hrP hgt)
    have hsumPos : 0 < w rM + w rP := by
      have hp1 := hwPos rM hrM
      have hp2 := hwPos rP hrP
      grind only
    intro heq
    have hmul := congrArg (· * (w rM + w rP)) heq
    rw [Rat.div_mul_cancel (Rat.ne_of_gt hsumPos), Rat.div_mul_cancel (Rat.ne_of_gt hsumPos)] at hmul
    exact hwNe hmul
  · intro k
    refine ⟨?_, ?_, ?_⟩
    · intro m₁ m₂ heq
      have hv := congrArg Fin.val heq
      dsimp only at hv
      exact Fin.ext (Nat.eq_of_mul_eq_mul_right (Nat.pow_pos (by decide : 0 < 2)) hv)
    · intro m
      dsimp only
      have hsq : m.val * 2 ^ k * (m.val * 2 ^ k) = (m.val * m.val) * 2 ^ (2 * k) := by
        rw [Nat.two_mul, Nat.pow_add]; ac_rfl
      rw [hsq, Nat.mul_mod_left]
    · intro hk2
      have h4 : 2 ^ 2 ≤ 2 ^ k := Nat.pow_le_pow_right (by decide) hk2
      omega

/-! ## Law 5 & Tooth 12: Minimal Constant-Term Projection Multiplicity (`t = 3`) -/

private theorem finDotF_extract_local {n : Nat} (a b : Fin n → F) (i0 : Fin n) :
    finDotF a b = a i0 * b i0 + finDotF a (fun j => if j = i0 then 0 else b j) := by
  have aux : ∀ l : List (Fin n), l.Nodup →
      l.foldr (fun i acc => a i * b i + acc) 0 =
        (if i0 ∈ l then a i0 * b i0 else 0) +
        l.foldr (fun i acc => a i * (if i = i0 then 0 else b i) + acc) 0 := by
    intro l
    induction l with
    | nil => intro _; simp [Semiring.add_zero]
    | cons x xs ih =>
      intro nd
      obtain ⟨hx, hnd⟩ := List.nodup_cons.mp nd
      simp only [List.foldr_cons, List.mem_cons]
      rw [ih hnd]
      by_cases heq : x = i0
      · subst x; simp only [true_or, ↓reduceIte, hx, Semiring.mul_zero]
      · have hne : ¬(i0 = x) := fun h => heq h.symm
        simp only [hne, false_or, heq, ↓reduceIte]
        grind only
  simpa [finDotF, List.mem_finRange] using aux (List.finRange n) (List.nodup_finRange n)

private theorem finDotF_pivot_iff {n : Nat} (δ m : Fin n → F)
    (i0 : Fin n) (hδ : δ i0 ≠ 0) :
    finDotF δ m = 0 ↔
      m i0 = -(finDotF δ (fun j => if j = i0 then 0 else m j)) * invFq P60 (δ i0) := by
  have hinv := (invFq_spec P60 (by decide) (by decide) lucas60.2 (δ i0) hδ).1
  rw [finDotF_extract_local δ m i0]
  let rem := finDotF δ (fun j => if j = i0 then 0 else m j)
  change δ i0 * m i0 + rem = 0 ↔ m i0 = -rem * invFq P60 (δ i0)
  constructor
  · intro h
    have h1 : δ i0 * m i0 = -rem := by grind only
    have h2 : invFq P60 (δ i0) * (δ i0 * m i0) = invFq P60 (δ i0) * (-rem) :=
      congrArg (invFq P60 (δ i0) * ·) h1
    rw [← Semiring.mul_assoc, hinv, Semiring.one_mul] at h2
    grind only
  · intro hm
    rw [hm]
    have h1 : δ i0 * (-rem * invFq P60 (δ i0)) = -rem * (invFq P60 (δ i0) * δ i0) := by grind only
    rw [h1, hinv, Semiring.mul_one]
    grind only

private theorem frac_pow_ratio_gen (q t n : Nat) (hq : 0 < q) (hn : 1 ≤ n) :
    Frac.eqv (Frac.ofDiv (q ^ (t * (n - 1))) (q ^ (t * n))) (Frac.ofDiv 1 (q ^ t)) := by
  have h1 : 0 < q ^ (t * n) := Nat.pow_pos hq
  have h2 : 0 < q ^ t := Nat.pow_pos hq
  unfold Frac.eqv Frac.ofDiv
  rw [dite_eq_left h1, dite_eq_left h2]
  dsimp only
  rw [Nat.one_mul, ← Nat.pow_add]
  have hexp : t * (n - 1) + t = t * n := by
    have : t * (n - 1) + t * 1 = t * (n - 1 + 1) := (Nat.mul_add ..).symm
    rw [Nat.mul_one, Nat.sub_add_cancel hn] at this
    exact this
  rw [hexp]

private theorem p60_pow_ge_2_128_iff (q t : Nat)
    (hlo : 7 * 2 ^ 57 ≤ q) (hhi : q < 2 ^ 60) :
    2 ^ 128 ≤ q ^ t ↔ 3 ≤ t := by
  have hpos : 0 < q := Nat.lt_of_lt_of_le (by decide : 0 < 7 * 2 ^ 57) hlo
  constructor
  · intro hge
    apply Classical.byContradiction
    intro hlt3
    have hcases : t = 0 ∨ t = 1 ∨ t = 2 := by omega
    rcases hcases with rfl | rfl | rfl
    · simp at hge
    · rw [Nat.pow_one] at hge
      have : 2 ^ 60 < 2 ^ 128 := Nat.pow_lt_pow_right (by decide) (by decide)
      omega
    · have hq2 : q ^ 2 < (2 ^ 60) ^ 2 := by
        rw [Nat.pow_two, Nat.pow_two]
        exact Nat.mul_lt_mul'' hhi hhi
      have h120 : (2 ^ 60) ^ 2 = 2 ^ 120 := by rw [← Nat.pow_mul]
      have hlt : 2 ^ 120 < 2 ^ 128 := Nat.pow_lt_pow_right (by decide) (by decide)
      omega
  · intro ht3
    have hcube : 2 ^ 179 < q ^ 3 := by
      have h1 : (7 * 2 ^ 57) ^ 3 ≤ q ^ 3 := Nat.pow_le_pow_left hlo 3
      have h2 : 2 ^ 179 < (7 * 2 ^ 57) ^ 3 := by
        rw [Nat.mul_pow, ← Nat.pow_mul]
        have h179 : 2 ^ 179 = 256 * 2 ^ 171 := by
          rw [show (256 : Nat) = 2 ^ 8 by decide, ← Nat.pow_add]
        rw [h179]
        exact Nat.mul_lt_mul_of_pos_right (by decide : 256 < 7 ^ 3) (Nat.pow_pos (by decide))
      exact Nat.lt_of_lt_of_le h2 h1
    have hmono : q ^ 3 ≤ q ^ t := Nat.pow_le_pow_right hpos ht3
    have h128 : 2 ^ 128 ≤ 2 ^ 179 := Nat.pow_le_pow_right (by decide) (by decide)
    omega

/-- **Law 5 (`minimal_constant_term_ties_iff`)**:
For ANY number of constant-term tie rings `t : Nat`, ANY dimension `n ≥ 1`, and ANY nonzero
residual `δ : Fin n → F`:
1. The kernel `MultiLinearKernel t n δ` of `t` independent projections is in explicit
   two-sided bijection with `Fin t → Fin (n - 1) → F` (exact ratio `1 / P60^t`),
2. `2^128 ≤ P60^t ↔ 3 ≤ t` — certifying `t = 3` (`TIES = 3` in `spliff-core/src/wire.rs`) as
   uniquely minimal for 128-bit constant-term projection soundness over `P60`. -/
theorem minimal_constant_term_ties_iff (t n : Nat) (hn : 1 ≤ n)
    (δ : Fin n → F) (hnz : ∃ i, δ i ≠ 0) :
    (∃ (fwd : MultiLinearKernel t n δ → (Fin t → Fin (n - 1) → F))
       (bwd : (Fin t → Fin (n - 1) → F) → MultiLinearKernel t n δ),
       (∀ x, bwd (fwd x) = x) ∧ (∀ y, fwd (bwd y) = y)) ∧
    Frac.eqv (Frac.ofDiv (P60 ^ (t * (n - 1))) (P60 ^ (t * n))) (Frac.ofDiv 1 (P60 ^ t)) ∧
    (2 ^ 128 ≤ P60 ^ t ↔ 3 ≤ t) := by
  obtain ⟨i0, hδ⟩ := hnz
  let skip (j : Fin (n - 1)) : Fin n :=
    if h : j.val < i0.val then ⟨j.val, by have := j.isLt; omega⟩
    else ⟨j.val + 1, by have := j.isLt; omega⟩
  have hskip_ne (j : Fin (n - 1)) : skip j ≠ i0 := by
    unfold skip
    split <;> intro eq <;> have h := congrArg Fin.val eq <;> dsimp only at h <;> omega
  let unskip (k : Fin n) (hne : k ≠ i0) : Fin (n - 1) :=
    if h : k.val < i0.val then ⟨k.val, by have := i0.isLt; omega⟩
    else ⟨k.val - 1, by
      have hv : k.val ≠ i0.val := fun e => hne (Fin.ext e)
      have := k.isLt; omega⟩
  have hskip_unskip (k : Fin n) (hne : k ≠ i0) : skip (unskip k hne) = k := by
    have hv : k.val ≠ i0.val := fun e => hne (Fin.ext e)
    unfold skip unskip
    by_cases hlt : k.val < i0.val
    · simp [hlt]
    · have hge : ¬(k.val - 1 < i0.val) := by omega
      apply Fin.ext
      simp only [hlt, ↓reduceDIte, hge]
      omega
  have hunskip_skip (j : Fin (n - 1)) : unskip (skip j) (hskip_ne j) = j := by
    unfold skip unskip
    by_cases hlt : j.val < i0.val
    · simp [hlt]
    · have hge : ¬(j.val + 1 < i0.val) := by omega
      apply Fin.ext
      simp only [hlt, ↓reduceDIte, hge]
      omega
  let fwd : MultiLinearKernel t n δ → (Fin t → Fin (n - 1) → F) := fun M r j => M.1 r (skip j)
  let fillRow (row : Fin (n - 1) → F) : Fin n → F := fun k =>
    if h : k = i0 then
      -(finDotF δ (fun j => if hj : j = i0 then 0 else row (unskip j hj))) * invFq P60 (δ i0)
    else row (unskip k h)
  have hfill_zero (row : Fin (n - 1) → F) :
      (fun j => if j = i0 then 0 else fillRow row j) =
      (fun j => if hj : j = i0 then 0 else row (unskip j hj)) := by
    funext j; by_cases hj : j = i0 <;> simp [fillRow, hj]
  have hfill_ker (row : Fin (n - 1) → F) : finDotF δ (fillRow row) = 0 := by
    rw [finDotF_pivot_iff δ (fillRow row) i0 hδ, hfill_zero]
    simp [fillRow]
  let bwd : (Fin t → Fin (n - 1) → F) → MultiLinearKernel t n δ :=
    fun Y => ⟨fun r => fillRow (Y r), fun r => hfill_ker (Y r)⟩
  refine ⟨⟨fwd, bwd, ?_, ?_⟩, frac_pow_ratio_gen P60 t n (by decide) hn,
    p60_pow_ge_2_128_iff P60 t (by decide) (by decide)⟩
  · intro M
    apply Subtype.ext
    funext r k
    by_cases hk : k = i0
    · subst k
      have hm := (finDotF_pivot_iff δ (M.1 r) i0 hδ).mp (M.2 r)
      change fillRow (fwd M r) i0 = M.1 r i0
      rw [hm]
      simp only [fillRow, ↓reduceDIte]
      apply congrArg (fun v => -v * invFq P60 (δ i0))
      apply congrArg (finDotF δ)
      funext j
      by_cases hj : j = i0
      · simp [hj]
      · simp [hj, fwd, hskip_unskip j hj]
    · change fillRow (fwd M r) k = M.1 r k
      simp only [fillRow, hk, ↓reduceDIte, fwd, hskip_unskip k hk]
  · intro Y
    funext r j
    change fillRow (Y r) (skip j) = Y r j
    simp only [fillRow, hskip_ne j, ↓reduceDIte, hunskip_skip j]

/-- **Tooth 12 (`tooth12_single_tie_2_pow_60_ceiling`)**:
With a single tie ring (`t = 1`) over 24 base-field `Slot8` equations, ANY nonzero forged
residual `δ : Fin 24 → F` escapes detection with exact probability `1 / P60 > 2^{-60}`
(closing Fable §3.1 S-1: `t = 1` falls 68 bits short of 128-bit security, whereas `t = 3`
achieves `1 / P60^3 < 2^{-179}`). -/
theorem tooth12_single_tie_2_pow_60_ceiling (δ : Fin 24 → F) (hnz : ∃ i, δ i ≠ 0) :
    (∃ (fwd : MultiLinearKernel 1 24 δ → (Fin 1 → Fin 23 → F))
       (bwd : (Fin 1 → Fin 23 → F) → MultiLinearKernel 1 24 δ),
       (∀ x, bwd (fwd x) = x) ∧ (∀ y, fwd (bwd y) = y)) ∧
    Frac.eqv (Frac.ofDiv (P60 ^ 23) (P60 ^ 24)) (Frac.ofDiv 1 P60) ∧
    Frac.twoNeg 60 < Frac.ofDiv 1 P60 ∧
    Frac.ofDiv 1 (P60 ^ 3) < Frac.twoNeg 179 := by
  obtain ⟨hbij, hrat, _⟩ := minimal_constant_term_ties_iff 1 24 (by decide) δ hnz
  refine ⟨hbij, by simpa using hrat, ?_, (three_ring_constant_term_projection_sound δ hnz).2.2⟩
  have hpos : 0 < P60 := by decide
  unfold Frac.twoNeg Frac.ofDiv
  rw [dite_eq_left hpos, Frac.lt_def]
  dsimp only
  decide

/-! ## Law 6: Heterogeneous Work-Stealing Schedule & Arrival-Permutation Invariance -/

/-- Canonical index-ordered extraction from an arbitrary arrival stream of `(panelIdx, output)` pairs. -/
def canonicalOrder {PanelOut : Type} (B : Nat) (defaultOut : PanelOut)
    (arrivals : List (Fin B × PanelOut)) : List PanelOut :=
  (List.finRange B).map fun b =>
    match arrivals.find? (fun p => p.1 == b) with
    | some (_, out) => out
    | none => defaultOut

private theorem find_perm_exec {PanelOut : Type} {B : Nat} (exec : Fin B → PanelOut)
    (arrivals : List (Fin B × PanelOut))
    (hperm : (arrivals.map Prod.fst).Perm (List.finRange B))
    (hexec : ∀ p ∈ arrivals, p.2 = exec p.1) (b : Fin B) :
    arrivals.find? (fun p => p.1 == b) = some (b, exec b) := by
  have hmem : b ∈ arrivals.map Prod.fst := hperm.symm.subset (List.mem_finRange b)
  obtain ⟨p, hpMem, hpFst⟩ := List.mem_map.mp hmem
  cases hfind : arrivals.find? (fun q => q.1 == b) with
  | none =>
    have hnone := List.find?_eq_none.mp hfind p hpMem
    simp [hpFst] at hnone
  | some q =>
    have hqMem := List.mem_of_find?_eq_some hfind
    have hqEq : q.1 = b := by
      have hsat := List.find?_some hfind
      exact beq_iff_eq.mp hsat
    have hqSnd : q.2 = exec b := by rw [← hqEq]; exact hexec q hqMem
    exact congrArg some (Prod.ext hqEq hqSnd)

private theorem foldr_perm_ac {α : Type} (op : α → α → α) (zero : α)
    (hcomm : ∀ x y, op x y = op y x) (hassoc : ∀ x y z, op (op x y) z = op x (op y z))
    {l₁ l₂ : List α} (hp : l₁.Perm l₂) :
    l₁.foldr op zero = l₂.foldr op zero := by
  induction hp with
  | nil => rfl
  | cons x _ ih => simp only [List.foldr_cons, ih]
  | swap x y l =>
    simp only [List.foldr_cons]
    rw [← hassoc, hcomm y x, hassoc]
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

/-- **Law 6 (`heterogeneous_schedule_invariance`)**:
Given `B` panels executed deterministically by `exec : Fin B → PanelOut` across ANY
assignment `owner₁, owner₂ : Fin B → Fin D` of panels to `D` heterogeneous devices
(CPU, GPU, NPU, AMX) and ANY two asynchronous work-stealing arrival streams `arr₁, arr₂`
whose panel indices permute `List.finRange B`:
1. Canonical-index reduction (`canonicalOrder`) produces the **exact same** ordered list
   `(List.finRange B).map exec` (guaranteeing identical non-commutative transcript digests
   `T_table` across every device topology and arrival order);
2. Any associative-commutative fold `(op, zero)` (covering additive `G_global`, `Y_global`,
   and `Z`) reduces directly on the raw arrival stream to the exact canonical sum! -/
theorem heterogeneous_schedule_invariance {PanelOut : Type} (B D : Nat)
    (defaultOut : PanelOut) (exec : Fin B → PanelOut)
    (run : Fin D → Fin B → PanelOut) (owner₁ owner₂ : Fin B → Fin D)
    (correct : ∀ device b, run device b = exec b)
    (arr₁ arr₂ : List (Fin B × PanelOut))
    (hperm₁ : (arr₁.map Prod.fst).Perm (List.finRange B))
    (hperm₂ : (arr₂.map Prod.fst).Perm (List.finRange B))
    (hrun₁ : ∀ p ∈ arr₁, p.2 = run (owner₁ p.1) p.1)
    (hrun₂ : ∀ p ∈ arr₂, p.2 = run (owner₂ p.1) p.1) :
    canonicalOrder B defaultOut arr₁ = (List.finRange B).map exec ∧
    canonicalOrder B defaultOut arr₁ = canonicalOrder B defaultOut arr₂ ∧
    ∀ (op : PanelOut → PanelOut → PanelOut) (zero : PanelOut),
      (∀ x y, op x y = op y x) → (∀ x y z, op (op x y) z = op x (op y z)) →
      (arr₁.map Prod.snd).foldr op zero = ((List.finRange B).map exec).foldr op zero ∧
      (arr₁.map Prod.snd).foldr op zero = (arr₂.map Prod.snd).foldr op zero := by
  have hexec₁ : ∀ p ∈ arr₁, p.2 = exec p.1 :=
    fun p hp => (hrun₁ p hp).trans (correct _ _)
  have hexec₂ : ∀ p ∈ arr₂, p.2 = exec p.1 :=
    fun p hp => (hrun₂ p hp).trans (correct _ _)
  have hcanon (arr : List (Fin B × PanelOut))
      (hp : (arr.map Prod.fst).Perm (List.finRange B))
      (he : ∀ p ∈ arr, p.2 = exec p.1) :
      canonicalOrder B defaultOut arr = (List.finRange B).map exec := by
    unfold canonicalOrder
    apply List.map_congr_left
    intro b _
    rw [find_perm_exec exec arr hp he b]
  have hc1 := hcanon arr₁ hperm₁ hexec₁
  have hc2 := hcanon arr₂ hperm₂ hexec₂
  have hsnd (arr : List (Fin B × PanelOut))
      (hp : (arr.map Prod.fst).Perm (List.finRange B))
      (he : ∀ p ∈ arr, p.2 = exec p.1) :
      (arr.map Prod.snd).Perm ((List.finRange B).map exec) := by
    have heq : arr.map Prod.snd = (arr.map Prod.fst).map exec := by
      rw [List.map_map]
      apply List.map_congr_left
      intro p hpMem
      exact he p hpMem
    rw [heq]
    exact hp.map exec
  refine ⟨hc1, hc1.trans hc2.symm, fun op zero hcomm hassoc => ?_⟩
  have hf1 := foldr_perm_ac op zero hcomm hassoc (hsnd arr₁ hperm₁ hexec₁)
  have hf2 := foldr_perm_ac op zero hcomm hassoc (hsnd arr₂ hperm₂ hexec₂)
  exact ⟨hf1, hf1.trans hf2.symm⟩

/-! ## Law 7: Grief-Repellent `(t, N)` Fault Localization & Zero-Gap Flat Continuation Chain -/

/-- Linear modular commitment `(A · z) mod q` on `Fin m` rows and `Fin n` columns. -/
def linCommitMod {m n : Nat} (q : Int) (A : Fin m → Fin n → Int) (z : Fin n → Int)
    (r : Fin m) : Int :=
  (finSum fun c => A r c * z c) % q

/-- Individual share verification predicate for participant `i : Fin N`. -/
def checkShare {m n N : Nat} (q : Int) (A : Fin m → Fin n → Int)
    (C : Fin N → Fin m → Int) (Z : Fin N → Fin n → Int) (i : Fin N) : Prop :=
  ∀ r : Fin m, linCommitMod q A (Z i) r = C i r % q

private theorem finSum_add_int {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, finSum, finSum,
      ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) (fun i => g ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]
    omega

private theorem finSum_mul_left_int {n : Nat} (k : Int) (f : Fin n → Int) :
    finSum (fun i => k * f i) = k * finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    rw [finSum, finSum, ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩), Int.mul_add]

private theorem finSum_zero_int {n : Nat} : finSum (fun _ : Fin n => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [finSum, ih]; rfl

/-- **Law 7a (`grief_repellent_fault_localization`)**:
For arbitrary `(t, N)` threshold quorum `S : List (Fin N)` (`1 ≤ t ≤ S.length`, `S.Nodup`)
and arbitrary linear weights `λ : Fin N → Int` aggregating shares
`Z_agg = ∑_{i ∈ S} λ_i Z_i` and commitments `C_agg = (∑_{i ∈ S} λ_i C_i) mod q`:
1. **`nonempty_bounded_quorum`**: `1 ≤ S.length ∧ S.length ≤ N` (ruling out empty-quorum vacuity
   and bounding quorum cardinality by the committee size `N`);
2. **`honest_never_accused`**: Any participant `i : Fin N` who computed an exact integer linear
   commitment `∀ r, ∑_c A_{r,c} Z_{i,c} = C_{i,r}` over `ℤ` passes `checkShare q A C Z i` modulo `q`
   regardless of arbitrary Byzantine behavior by other parties;
3. **`corrupt_always_pinpointed`**: Whenever the aggregate modular opening fails
   (`∃ r, linCommitMod q A Z_agg r ≠ C_agg r`), there exists an explicitly identifiable
   corrupt participant `i ∈ S` failing `checkShare q A C Z i` in-band;
4. **`quorum_honest_survivor`**: Whenever at least `N - t + 1` distinct parties in `Fin N` pass
   `checkShare` (at most `t - 1` Byzantine faults), pigeonhole overlap on `Fin N` guarantees
   that `S` also contains at least one honest participant `h ∈ S` passing `checkShare`! -/
theorem grief_repellent_fault_localization {m n N t : Nat}
    (ht : 1 ≤ t) (q : Int) (A : Fin m → Fin n → Int)
    (S : List (Fin N)) (hS : t ≤ S.length) (hNodup : S.Nodup)
    (lam : Fin N → Int) (C : Fin N → Fin m → Int) (Z : Fin N → Fin n → Int) :
    let Z_agg : Fin n → Int := fun c => (S.map fun i => lam i * Z i c).sum
    let C_agg : Fin m → Int := fun r => (S.map fun i => lam i * C i r).sum % q
    -- (1) Non-empty committee-bounded quorum (`1 ≤ S.length ≤ N`)
    (1 ≤ S.length ∧ S.length ≤ N) ∧
    -- (2) Honest integer-committed share always passes modular `checkShare`
    (∀ i : Fin N, (∀ r : Fin m, (finSum fun c => A r c * Z i c) = C i r) →
      checkShare q A C Z i) ∧
    -- (3) Any aggregate mismatch pinpoints a real corrupt share in `S`
    ((∃ r : Fin m, linCommitMod q A Z_agg r ≠ C_agg r) →
      ∃ i ∈ S, ¬ checkShare q A C Z i) ∧
    -- (4) Under `≤ t - 1` faults (`≥ N - t + 1` honest parties), `S` retains an honest share
    (∀ honest : List (Fin N), honest.Nodup → N - t + 1 ≤ honest.length →
      (∀ h ∈ honest, checkShare q A C Z h) →
      ∃ h ∈ S, h ∈ honest ∧ checkShare q A C Z h) := by
  intro Z_agg C_agg
  -- Helper: any duplicate-free list over `Fin N` has length `≤ N`
  have nodup_len_le_N : ∀ L : List (Fin N), L.Nodup → L.length ≤ N := by
    intro L hnd
    simpa using hnd.length_le_of_subset (l₂ := List.finRange N) (fun x _ => List.mem_finRange x)
  refine ⟨⟨Nat.le_trans ht hS, nodup_len_le_N S hNodup⟩, ?_, ?_, ?_⟩
  · intro i hInt r
    unfold linCommitMod
    exact congrArg (· % q) (hInt r)
  · intro hbad
    -- Homomorphic aggregation over any list `L` of valid shares
    have hhom : ∀ L : List (Fin N), (∀ i ∈ L, checkShare q A C Z i) →
        ∀ r : Fin m,
          linCommitMod q A (fun c => (L.map fun i => lam i * Z i c).sum) r =
          (L.map fun i => lam i * C i r).sum % q := by
      intro L
      induction L with
      | nil =>
        intro _ r
        simp only [List.map_nil, List.sum_nil, linCommitMod]
        have hz : (fun c : Fin n => A r c * (0 : Int)) = (fun _ => 0) :=
          funext fun _ => Int.mul_zero _
        rw [hz, finSum_zero_int]
      | cons i rest ih =>
        intro hall r
        have hi := hall i (.head _) r
        have hrest := ih (fun j hj => hall j (.tail _ hj)) r
        simp only [List.map_cons, List.sum_cons, linCommitMod] at hi hrest ⊢
        have hsplit : (finSum fun c => A r c * (lam i * Z i c + (rest.map fun j => lam j * Z j c).sum)) =
            lam i * (finSum fun c => A r c * Z i c) +
            (finSum fun c => A r c * (rest.map fun j => lam j * Z j c).sum) := by
          have h1 : (fun c : Fin n => A r c * (lam i * Z i c + (rest.map fun j => lam j * Z j c).sum)) =
              (fun c => lam i * (A r c * Z i c) + A r c * (rest.map fun j => lam j * Z j c).sum) := by
            funext c
            rw [Int.mul_add, ← Int.mul_assoc, Int.mul_comm (A r c) (lam i), Int.mul_assoc]
          rw [h1, finSum_add_int, finSum_mul_left_int]
        rw [hsplit, Int.add_emod, Int.mul_emod, hi, ← Int.mul_emod, hrest, ← Int.add_emod]
    apply Classical.byContradiction
    intro hno
    have hall : ∀ i ∈ S, checkShare q A C Z i := fun i hi =>
      Classical.byContradiction fun hfail => hno ⟨i, hi, hfail⟩
    obtain ⟨r, hne⟩ := hbad
    exact hne (hhom S hall r)
  · intro honest hHonNodup hHonLen hHonOk
    apply Classical.byContradiction
    intro hDisj
    have hndApp : (S ++ honest).Nodup := by
      have aux : ∀ L : List (Fin N), L.Nodup → (∀ x ∈ L, x ∉ honest) → (L ++ honest).Nodup := by
        intro L; induction L with
        | nil => intro _ _; simpa using hHonNodup
        | cons a as iha =>
          intro hndL hdis
          obtain ⟨hna, hndAs⟩ := List.nodup_cons.mp hndL
          rw [List.cons_append, List.nodup_cons]
          refine ⟨fun hmem => ?_, iha hndAs (fun x hx => hdis x (.tail _ hx))⟩
          rcases List.mem_append.mp hmem with hInAs | hInHon
          · exact hna hInAs
          · exact hdis a (.head _) hInHon
      exact aux S hNodup (fun x hx hInHon => hDisj ⟨x, hx, hInHon, hHonOk x hInHon⟩)
    have hBound := nodup_len_le_N (S ++ honest) hndApp
    rw [List.length_append] at hBound
    omega

/-- Inductive `C`-step reachability relation for flat continuation chains. -/
inductive Reach {State : Type} (Step : State → State → Prop) : Nat → State → State → Prop
  | zero (s : State) : Reach Step 0 s s
  | succ {k : Nat} {s₀ s₁ s₂ : State} :
      Reach Step k s₀ s₁ → Step s₁ s₂ → Reach Step (k + 1) s₀ s₂

/-- **Law 7b (`flat_continuation_chain_soundness`)**:
In v0.3.0 there is no `ContinuationSpec` wire mode. The split chain in
`recursion/split/chain.rs` extends the supplied head by one child.
The verifier checks each extension from genesis. This abstract lemma
requires all `C` transitions and their matching endpoint digests.
Given the transitions
`Step (stStart i) (stEnd i)` and digest chain `dig : Fin (C + 1) → Digest` linking
`H S_0 = dig 0`, `H (stStart i) = dig i`, `H (stEnd i) = dig (i + 1)`, and
`H S_C = dig C`:
EITHER `Reach Step C S_0 S_C` holds globally with zero gaps,
OR there exists an explicit `H`-collision witness `(u, v)` with `u ≠ v ∧ H u = H v`. -/
theorem flat_continuation_chain_soundness {State Digest : Type}
    (Step : State → State → Prop) (H : State → Digest)
    (C : Nat) (S_0 S_C : State)
    (stStart stEnd : Fin C → State) (dig : Fin (C + 1) → Digest)
    (hstep : ∀ i : Fin C, Step (stStart i) (stEnd i))
    (hstart : ∀ i : Fin C, H (stStart i) = dig ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    (hend : ∀ i : Fin C, H (stEnd i) = dig ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)
    (hinit : H S_0 = dig ⟨0, Nat.succ_pos C⟩)
    (hfinal : H S_C = dig ⟨C, Nat.lt_succ_self C⟩) :
    Reach Step C S_0 S_C ∨ ∃ u v : State, u ≠ v ∧ H u = H v := by
  by_cases hcol : ∃ u v : State, u ≠ v ∧ H u = H v
  · exact .inr hcol
  · left
    have hinj : ∀ u v : State, H u = H v → u = v := fun u v heq =>
      Classical.byContradiction fun hne => hcol ⟨u, v, hne, heq⟩
    -- Prove reachability prefix for every `k ≤ C` from `S_0` to any state `s` with `H s = dig k`
    have hpref : ∀ (k : Nat) (hk : k ≤ C) (s : State),
        H s = dig ⟨k, Nat.lt_succ_of_le hk⟩ → Reach Step k S_0 s := by
      intro k
      induction k with
      | zero =>
        intro hk s hs
        have heq : S_0 = s := hinj S_0 s (hinit.trans hs.symm)
        subst heq
        exact Reach.zero S_0
      | succ k ih =>
        intro hk s hs
        let idx : Fin C := ⟨k, by omega⟩
        have hprev : Reach Step k S_0 (stStart idx) :=
          ih (by omega) (stStart idx) (hstart idx)
        have hlast : stEnd idx = s := hinj (stEnd idx) s ((hend idx).trans hs.symm)
        rw [← hlast]
        exact Reach.succ hprev (hstep idx)
    exact hpref C (Nat.le_refl C) S_C hfinal

/-! ## Tooth 13 — Why Rademacher Tensor Projections Fail on Half-Integers (`mod 2` Blindspot) -/

/-- Explicit `2 × 2` all-ones half-integer witness `u / 2` (`u i j = 1`, `ν = 2`). -/
def tooth13Witness : Fin 2 → Fin 2 → Int := fun _ _ => 1

/-- **Tooth 13 (`tooth13_rademacher_tensor_mod2_blindspot`)**:
Rademacher `{-1, +1}` factors CANNOT be used inside a tensor fractional-clearing projection
`J = s₁ ⊗ s₂ ⊗ b₃`:
- For the explicit `2 × 2` witness `u i j = 1` (denominator `ν = 2`, so `¬ (2 ∣ u 0 0)`),
  the bilinear inner product factors as `(s₁ 0 + s₁ 1) * (s₂ 0 + s₂ 1)`.
- Because every sum of two `±1` signs is even (`∈ {-2, 0, +2}`), for **EVERY** pair of
  Rademacher sign vectors `s₁, s₂ : Fin 2 → Int` (`s₁ i ∈ {-1, 1}`, `s₂ j ∈ {-1, 1}`) and
  **EVERY** `b₃ ∈ {-1, 0, 1}`:
  1. `4 ∣ (∑ i, ∑ j, s₁ i * s₂ j * u i j) * b₃` (and hence `2 ∣ ...` with probability **100%**!),
  2. `|((∑ i, ∑ j, s₁ i * s₂ j * u i j) * b₃) / 2| ≤ 2` (passing any `(V1)` norm check `B_proj ≥ 2`
     with probability **100%** across ANY number `R` of independent rows!), and
  3. For every odd modulus `q ≥ 5` with `2 * inv2 ≡ 1 (mod q)`, the modular projection
     `((inner * inv2) % q) = ((inner / 2) % q)` exhibits ZERO modular wraparound!

By contrast, `Spliff.ConfidenceTheorems.tensor_bin1_fractional_clearing` proves that replacing
every factor with `Bin1 ∈ {-1, 0, +1}` (probabilities `1/4, 1/2, 1/4`) restores exponential
fractional clearing (`≤ (3/4)^R` for 2-tensors and `≤ (7/8)^R` for 3-tensors). -/
theorem tooth13_rademacher_tensor_mod2_blindspot :
    let u := tooth13Witness
    ¬ ((2 : Int) ∣ u ⟨0, by decide⟩ ⟨0, by decide⟩) ∧
    (∀ (s₁ s₂ : Fin 2 → Int) (b₃ : Int),
      (∀ i, s₁ i = -1 ∨ s₁ i = 1) →
      (∀ j, s₂ j = -1 ∨ s₂ j = 1) →
      (b₃ = -1 ∨ b₃ = 0 ∨ b₃ = 1) →
      let inner := (finSum fun i : Fin 2 => finSum fun j : Fin 2 => s₁ i * s₂ j * u i j) * b₃
      (4 : Int) ∣ inner ∧
      (2 : Int) ∣ inner ∧
      (inner / 2).natAbs ≤ 2 ∧
      (∀ (q : Nat) (inv2 : Int), 5 ≤ q → (2 * inv2) % (q : Int) = 1 % (q : Int) →
        (inner * inv2) % (q : Int) = (inner / 2) % (q : Int))) := by
  dsimp only
  refine ⟨by decide, ?_⟩
  intro s₁ s₂ b₃ hs1 hs2 hb3
  dsimp only [tooth13Witness]
  have hsum :
      (finSum fun i : Fin 2 => finSum fun j : Fin 2 => s₁ i * s₂ j * (1 : Int)) =
      (s₁ ⟨0, by decide⟩ + s₁ ⟨1, by decide⟩) * (s₂ ⟨0, by decide⟩ + s₂ ⟨1, by decide⟩) := by
    simp only [finSum, Int.zero_add, Int.mul_one]
    grind only
  rw [hsum]
  have hvals :
      (s₁ ⟨0, by decide⟩ + s₁ ⟨1, by decide⟩) * (s₂ ⟨0, by decide⟩ + s₂ ⟨1, by decide⟩) * b₃ = -4 ∨
      (s₁ ⟨0, by decide⟩ + s₁ ⟨1, by decide⟩) * (s₂ ⟨0, by decide⟩ + s₂ ⟨1, by decide⟩) * b₃ = 0 ∨
      (s₁ ⟨0, by decide⟩ + s₁ ⟨1, by decide⟩) * (s₂ ⟨0, by decide⟩ + s₂ ⟨1, by decide⟩) * b₃ = 4 := by
    rcases hs1 ⟨0, by decide⟩ with h10 | h10 <;>
    rcases hs1 ⟨1, by decide⟩ with h11 | h11 <;>
    rcases hs2 ⟨0, by decide⟩ with h20 | h20 <;>
    rcases hs2 ⟨1, by decide⟩ with h21 | h21 <;>
    rcases hb3 with h3 | h3 | h3 <;>
    simp only [h10, h11, h20, h21, h3] <;> decide
  rcases hvals with h | h | h <;> rw [h]
  · refine ⟨by decide, by decide, by decide, fun q inv2 _ hinv => ?_⟩
    have hmul : (-4 : Int) * inv2 = (-2 : Int) * (2 * inv2) := by omega
    rw [hmul, Int.mul_emod, hinv, ← Int.mul_emod, Int.mul_one]
    rfl
  · refine ⟨by decide, by decide, by decide, fun q inv2 _ _ => ?_⟩
    simp only [Int.zero_mul, Int.zero_ediv]
  · refine ⟨by decide, by decide, by decide, fun q inv2 _ hinv => ?_⟩
    have hmul : (4 : Int) * inv2 = (2 : Int) * (2 * inv2) := by omega
    rw [hmul, Int.mul_emod, hinv, ← Int.mul_emod, Int.mul_one]
    rfl

/-- In the v0.3.0 SREL codec opcode 6 packs a population count of
1..31 inputs. The maximal 15- and 31-input groups each use one integer
row with no AND constraint. The largest shift is also the exponent
of the fourth balanced digit of a 60-bit Gram entry stored in a u64.
The prover admits entries below P60 / 2. Recomposition works for the
entire 60-bit range. -/
def V03IntegerLayout : Prop :=
  V03.gramDigits = 4 ∧ Srel.Weighted.MAX_SHIFT = 45 ∧
  Srel.Weighted.MAX_SHIFT = 15 * (V03.gramDigits - 1) ∧
  Srel.popcountWidth 15 = 4 ∧ Srel.popcountWidth 31 = 5 ∧
  (∀ dst xs, Srel.Write.op (.popCount dst xs) = (do
    guard (0 < xs.size && xs.size ≤ 31)
    Srel.Write.byte 6
    Srel.Write.byte xs.size.toUInt8
    Srel.Write.u32 dst
    Srel.Write.putList Srel.Write.u32 xs.toList)) ∧
  (∀ xs ys : List Bool, 1 ≤ xs.length ∧ xs.length ≤ 31 →
    ys.length = Srel.popcountWidth xs.length →
    (ys = Srel.popcountForward xs ↔
      ((xs.map Bool.toNat).sum : Int) - (Srel.countValue ys : Int) = 0)) ∧
  (∀ g : UInt64, g.toNat < P60 / 2 → g.toNat < 2^60) ∧
  (∀ g : UInt64, g.toNat < 2^60 →
    let x := (g.toNat : Int)
    x = x % 32768 - 16384 + 32768 * ((x / 32768) % 32768 - 16384) +
      1073741824 * ((x / 1073741824) % 32768 - 16384) +
      35184372088832 * ((x / 35184372088832) % 32768 - 16384) +
      16384*(1 + 32768 + 1073741824 + 35184372088832))

theorem spliff_v03_integer_layout : V03IntegerLayout := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, fun _ _ => rfl, Srel.popcount_forward_iff_matrix, ?_, ?_⟩
  · intro g hg; unfold P60 at hg; omega
  intro g hg
  exact gram_four_digits g.toNat (by omega)

end Spliff.DesignLaws

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.DesignLaws.spliff_v03_integer_layout
  Spliff.DesignLaws.cone_monotone_composition_iff
  Spliff.DesignLaws.tooth8_finite_char_defect_and_onehot_collapse
  Spliff.DesignLaws.v8_row_independent_headroom_vs_v7_row_ceiling
  Spliff.DesignLaws.tooth9_quadratic_v7_onehot_epoch_wrap
  Spliff.DesignLaws.scalar_fold_minimal_partial_state
  Spliff.DesignLaws.tooth10_r60_zero_divisor_above_unit_horizon
  Spliff.DesignLaws.tooth11_bimodal_sign_asymmetry_and_chain_ring_roots
  Spliff.DesignLaws.minimal_constant_term_ties_iff
  Spliff.DesignLaws.tooth12_single_tie_2_pow_60_ceiling
  Spliff.DesignLaws.heterogeneous_schedule_invariance
  Spliff.DesignLaws.grief_repellent_fault_localization
  Spliff.DesignLaws.flat_continuation_chain_soundness
  Spliff.DesignLaws.tooth13_rademacher_tensor_mod2_blindspot
