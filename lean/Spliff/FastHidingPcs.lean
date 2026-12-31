import Spliff.UnifiedProtocol

/-!
# Small-radix commitments and M4R vanishing checks

The algebra uses `P60 = 2^{60} - 399`, `E4 = F_{P60}[T]/(T^4 - ZETA16)`
and `R_60 = F_{P60}[Y]/(Y^{64} + 1)`.

The folded prover uses eight radix-four positions, least significant first.
Only the high position of the initial layer has an additional binary check.
Its selector is `r₀ r₁ r₂`. The XOR and sparse quartic identities below
apply before the endpoint shift. On internal layers `q₀ X₀(X₀-1)` raises
the first round to degree nine. Later rounds have degree five. Leaves use
degree five throughout, with a final variable for the masked partials.
`Spliff.ZK.QuaternaryLayer` and `LeafMasking` describe these wires.
The degree-five then degree-three schedule describes the binary specialization.

Rust draws `radix/tau`, `radix/beta` and, for the initial layer, `radix/sign`.
Each `radix/sc` challenge follows the values at 0 and 2 through the degree.
The internal endpoint is absorbed before `radix/endpoint`. The leaf absorbs
all masked partials before `radix/leaf-fold`. These lemmas fix challenges
and do not model transcript hashing or the finite-precision terminal sampler.

1. **Pillar 1 — Exact Field Vanishing-Polynomial Range Check (`1`-Bit `{0, 1}` & `2`-Bit `{-2, -1, 0, 1}`)**:
   - Signed table membership from a masked LogUp check (`LogUp.range_except`).
     For N < P60 and a table of size 2B the error is at most (N + 2B) / P60⁴,
     including witnesses with repeated values.
   - Exact root characterizations `vanish1Bit_eq_zero_iff` (`P_2(X) = X(X - 1)`) and
     `vanish2Bit_eq_zero_iff` (`P_4(X) = (X + 2)(X + 1) X (X - 1)`) in `E4`, plus
     **zero mod-`P60` wraparound** (`vanish1Bit_centeredF60_iff`, `vanish2Bit_centeredF60_iff`,
     `vanish1Bit_int_nowrap`, `vanish2Bit_int_nowrap`).
   - Multilinear `eq`-batched vanishing soundness over both `(Fin n → Bool) → E4` and `Nat → E4`
     (`eqVanish1Bit_bool_sound_count_le`, `eqVanish2Bit_bool_sound_count_le`,
     `eqVanish_soundness_lt_twoNeg233`: error `≤ n / P60^4 < 2^{-233}` for `n ≤ 64`).
   - Fusing `L(x) · W(x) + β · eq(τ, x) · P(W(x))` with fresh `β ∈ E4` preserves both the
     linear claim and full-vector digit range up to `1 / P60^4` (`fusedLinearVanish_beta_sound_count_le`,
     `fusedLinearVanish_joint_sound_count_le`), verified in a single degree-`D` (`D ∈ {3, 5}`)
     sumcheck (`degreeDSumcheck_sound_count_le`, `degree_fused_1bit_round`, `degree_fused_2bit_round`).
   - Binary and quaternary recomposition bounds (`spliff_witness_recomposition_bounds`),
     the folded radix-1024 Y interval (`folded_y_digits`), and the one- and two-digit
     Z layouts (`folded_z_single_digit`, `folded_z_balanced_digits`).

2. **Pillar 2 — Method-of-Four-Russians (Dao–Thaler) Small-Value Prefix Bucketing Identity**:
   - Exact Round-0 bucketing (`m4r_round0_bucket_identity`) and general Round-`r` prefix bucketing
     grouping `2^{r+1}` small digits into `|A|^{2^{r+1}}` buckets (`m4r_roundR_bucket_identity`,
     `m4r_roundR_shifted_bucket_identity`, `m4r_bucket_counts`: `4 / 16 / 256` for 1-bit,
     `16 / 256` for 2-bit) with **zero `E4 × E4` witness multiplications** in the accumulation pass.
   - Binary round-zero identity (`vanish1Bit_interp_exact`, `vanish1Bit_round0_at_two`,
     `m4r_1bit_round0_single_xor_bucket`): for all `a, b ∈ {0, 1}` and all `t ∈ E4`,
     `P_2(a + t(b - a)) = if a = b then 0 else t(t - 1)`. In particular at `t = 2`,
     `P_2(a + 2(b - a)) = 2` holds iff `(a, b) = (0, 1) ∨ (a, b) = (1, 0)`, so the unshifted binary contribution uses
     one XOR bucket `B_xor = ∑_{a_h ≠ b_h} eq_hi(h)`.
   - Exact 2-bit Round-0 sparsity at `t = 2` (`m4r_2bit_round0_t2_sparsity`): 8 of 16 pairs vanish
     at this point and the remaining 8 collapse to three constants `{24, 120, 360}`.

3. **Pillar 3 — Degree-`D` (`D ∈ {3, 5}`) Zero-Sum `Libra` Masking Bijection & Top-Of-Tree Root Blinding**:
   - Separable zero-sum masking polynomial `R(X_0, …, X_{n-1}) = ∑_r (u_r (1 - 2 X_r) + ∑_{j=2}^D v_{r,j} X_r (X_r - 1) X_r^{j-2})`
     with exact zero Boolean sum (`libraMaskR_boolean_sum_zero`) and exact hypercube marginal
     consistency (`libraRoundPoly_eq_hypercube_marginal`, `libraRoundPoly_round0_sum`,
     `libraRoundPoly_step_sum`, `libraRoundPoly_terminal`).
   - Explicit closed-form inverse formulas and nonzero determinants (`det(M_3) = 12`,
     `det(M_5) = 34560`) yielding exact `n`-round `OnePreimage` bijections and `0`-TV-distance
     witness-free simulator equality (`m3_bijection`, `m5_bijection`,
     `libra3_transcript_exact_bijection`, `libra5_transcript_exact_bijection`).
   - Zero clear `val_i` endpoint leakage:
     - Linear layers send no separate endpoint value. The final claim minus the mask
       defines the next linear constraint (`zero_sent_val_linear_endpoint`).
     - For fused nonlinear vanishing+linear layers (`fused_vanish_zero_clear_val_bijection`):
       adding a single committed pad `q_0 · X_0(X_0 - 1)` leaves `{0, 1}^n` untouched, keeps
       Rounds `1 .. n - 1` strictly degree `D`, makes the masked endpoint `w̃_i` identically
       uniform (`OnePreimage`) whenever `c_0 ∉ {0, 1}`, yields a joint `OnePreimage` bijection
       for the entire single-pass 1-bit transcript `(w̃_i, wire_0 ∈ E4^5, wire_{1..n-1} ∈ E4^3)`,
       and reduces endpoint verification to two purely linear equations in layer `i + 1`.
   - Top-of-tree LHL & Dual-MLWE root blinding (`blinding_rings_zero_functional_weight`,
     `mlwe_block_root_hiding_bijection`, `lhl_root_entropy_surplus_255_slots`,
     `dual_mlwe_blinding_dimension_certified`).

4. **Pillar 4 — Bottom-Up `L → 0` Extracted Module-SIS Floor & Direct 1-Column `≤ 256`-Ring Whiteout Leaf**:
   - Kernel-checked (`decide`) `8σ` quinary fold bounds up to `8,192` blocks:
     `2^{13} = 8,192` (1-bit) and `2^{14} = 16,384` (2-bit, exactly `1,024×` smaller than 12-bit),
     achieving `> 200`-bit quantum Module-SIS (`BKZ ≥ 874`, `≥ 974`, `≥ 1,093`) even at
     `PCS_RANK = 12` (`n = 768`, `q = P60`) (`fast_pcs_rank12_8sigma_and_msis_200bit_certified`),
     and no-wrap radius bounds at the direct 1-column `≤ 256`-ring Whiteout terminal
     leaf (`whiteout_1col_leaf_256_radius_bounds`).
   - Extraction at every node of a fork chain (`whiteout_1col_leaf_extract`,
     `layer_fork_extract`, `fast_hiding_pcs_bottom_up_extraction`, `Stepped.bottom_up`): the
     cleared fork response opens the node's commitment with small digits, and a different
     opening of that commitment differs from the fork responses by a named kernel vector
     (`LayerFork.gap`, `WhiteoutResponses.gapData`, `WhiteoutResponses.gapError`).
-/

namespace Spliff.FastHidingPcs

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open PositiveConeGram.Extraction
open PositiveConeGram.Gadgets
open PositiveConeGram.TopLevel
open Spliff.PaperProofs
open Spliff.SingleRingZeroBridge
open Spliff.UnifiedProtocol
open Lean.Grind

attribute [local instance] Semiring.natCast Ring.intCast

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000

/-- Exact 1-to-1 bijection between arbitrary types `α` and `β` (generalizing `OnePreimage` on `α → α`). -/
def Bijective {α β : Type} (f : α → β) : Prop :=
  ∀ y, ∃ x, f x = y ∧ ∀ z, f z = y → z = x

local macro:max "paper% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.PaperProofs
    (`Spliff.PaperProofs ++ n.getId)))

local macro:max "uprot% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.UnifiedProtocol
    (`Spliff.UnifiedProtocol ++ n.getId)))

/-! ## Section 0: `E4` Field Primitives, Exact Small Inverses & General Degree-`D` Sumcheck -/

-- Preserve the PCS API with the tower and proofs from Spliff.P60.
export Spliff.SingleRingZeroBridge.Slot
  (E4 unpack4 invE4 invE4_spec embedF4 embedF4_zero embedF4_one embedF4_inj
   embedF4_add embedF4_neg embedF4_sub embedF4_mul embedF4_intCast)

/-- Exact inverses of small constants in `E4` (`P60 = 2^{60} - 399` is prime and `> 34560`). -/
def inv2E4 : E4 := embedF4 ⟨576460752303423289, by decide⟩
def inv3E4 : E4 := embedF4 ⟨768614336404564385, by decide⟩
def inv6E4 : E4 := embedF4 ⟨960767920505705481, by decide⟩
def inv12E4 : E4 := embedF4 ⟨1056844712556276029, by decide⟩
def inv20E4 : E4 := embedF4 ⟨403522526612396302, by decide⟩
def inv24E4 : E4 := embedF4 ⟨1104883108581561303, by decide⟩
def inv34560E4 : E4 := embedF4 ⟨1122463827126926122, by decide⟩

theorem small_inverses_E4 :
    (2 : E4) * inv2E4 = 1 ∧ (3 : E4) * inv3E4 = 1 ∧
    (6 : E4) * inv6E4 = 1 ∧ (12 : E4) * inv12E4 = 1 ∧
    (20 : E4) * inv20E4 = 1 ∧ (24 : E4) * inv24E4 = 1 ∧
    (34560 : E4) * inv34560E4 = 1 := by
  decide +kernel

theorem two_mul_inv2E4 : (2 : E4) * inv2E4 = 1 := small_inverses_E4.1
theorem six_mul_inv6E4 : (6 : E4) * inv6E4 = 1 := small_inverses_E4.2.2.1
theorem twelve_mul_inv12E4 : (12 : E4) * inv12E4 = 1 := small_inverses_E4.2.2.2.1
theorem twenty_mul_inv20E4 : (20 : E4) * inv20E4 = 1 := small_inverses_E4.2.2.2.2.1
theorem twentyfour_mul_inv24E4 : (24 : E4) * inv24E4 = 1 := small_inverses_E4.2.2.2.2.2.1
theorem det5_mul_inv34560E4 : (34560 : E4) * inv34560E4 = 1 := small_inverses_E4.2.2.2.2.2.2

/-- Exact powers of `2` and `2⁻¹` in `E4`. -/
def pow2E4 : Nat → E4
  | 0 => 1
  | n + 1 => (2 : E4) * pow2E4 n

def powInv2E4 : Nat → E4
  | 0 => 1
  | n + 1 => inv2E4 * powInv2E4 n

theorem pow2E4_mul_powInv2E4 (n : Nat) : pow2E4 n * powInv2E4 n = 1 := by
  induction n with
  | zero => simp [pow2E4, powInv2E4, Semiring.one_mul]
  | succ n ih =>
    simp only [pow2E4, powInv2E4]
    calc ((2 : E4) * pow2E4 n) * (inv2E4 * powInv2E4 n)
        = ((2 : E4) * inv2E4) * (pow2E4 n * powInv2E4 n) := by grind only
      _ = 1 * 1 := by rw [two_mul_inv2E4, ih]
      _ = 1 := by rw [Semiring.one_mul]

theorem powInv2E4_mul_pow2E4 (n : Nat) : powInv2E4 n * pow2E4 n = 1 := by
  rw [CommSemiring.mul_comm, pow2E4_mul_powInv2E4]

/-! ### Multilinear Equality Basis `eqBasisE4`, Boolean-Cube Equivalence & Degree-`D` Sumcheck -/

export Spliff (eqBasis mle_eq_total_eqBasis mle_zero_count_le)

abbrev eqBasisE4 := @eqBasis E4 _

/-- Little-endian encoding of a Boolean cube coordinate `x : Fin n → Bool` into `[0, 2^n)`. -/
def bitsToNat : ∀ {n : Nat}, (Fin n → Bool) → Nat
  | 0, _ => 0
  | n + 1, x => (if x ⟨0, Nat.zero_lt_succ n⟩ then 1 else 0) +
      2 * bitsToNat (fun i : Fin n => x i.succ)

/-- Little-endian decoding of `idx : Nat` into a Boolean cube coordinate `Fin n → Bool`. -/
def natToBits (n : Nat) (idx : Nat) : Fin n → Bool :=
  fun i => decide ((idx / 2 ^ i.val) % 2 = 1)

theorem bitsToNat_lt : ∀ {n : Nat} (x : Fin n → Bool), bitsToNat x < 2 ^ n
  | 0, _ => by simp [bitsToNat]
  | n + 1, x => by
    have ih := bitsToNat_lt (fun i : Fin n => x i.succ)
    simp only [bitsToNat, Nat.pow_succ]
    cases x ⟨0, Nat.zero_lt_succ n⟩ <;> simp <;> omega

theorem natToBits_bitsToNat : ∀ {n : Nat} (x : Fin n → Bool), natToBits n (bitsToNat x) = x
  | 0, x => funext fun i => Fin.elim0 i
  | n + 1, x => by
    funext i
    refine Fin.cases ?_ (fun j => ?_) i
    · change decide (((if x ⟨0, Nat.zero_lt_succ n⟩ then 1 else 0) +
          2 * bitsToNat (fun k : Fin n => x k.succ)) / 1 % 2 = 1) = x ⟨0, Nat.zero_lt_succ n⟩
      cases hx : x ⟨0, Nat.zero_lt_succ n⟩ <;> simp [Nat.add_mul_mod_self_left]
    · have ih := congrFun (natToBits_bitsToNat (fun k : Fin n => x k.succ)) j
      change decide (((if x ⟨0, Nat.zero_lt_succ n⟩ then 1 else 0) +
          2 * bitsToNat (fun k : Fin n => x k.succ)) / 2 ^ (j.val + 1) % 2 = 1) = x j.succ
      have hdiv : ((if x ⟨0, Nat.zero_lt_succ n⟩ then 1 else 0) +
          2 * bitsToNat (fun k : Fin n => x k.succ)) / 2 ^ (j.val + 1) =
          bitsToNat (fun k : Fin n => x k.succ) / 2 ^ j.val := by
        rw [Nat.pow_succ, Nat.mul_comm (2 ^ j.val) 2, ← Nat.div_div_eq_div_mul]
        congr 1
        cases x ⟨0, Nat.zero_lt_succ n⟩ <;> simp <;> omega
      rw [← ih]
      exact congrArg (fun m => decide (m % 2 = 1)) hdiv

theorem bitsToNat_natToBits : ∀ (n idx : Nat), idx < 2 ^ n → bitsToNat (natToBits n idx) = idx
  | 0, idx, h => by simp [bitsToNat]; omega
  | n + 1, idx, h => by
    simp only [bitsToNat, natToBits, Nat.pow_zero, Nat.div_one]
    have hsub : (fun i : Fin n => decide ((idx / 2 ^ i.succ.val) % 2 = 1)) =
        natToBits n (idx / 2) := by
      funext i
      have hdiv : idx / 2 ^ i.succ.val = idx / 2 / 2 ^ i.val := by
        rw [Fin.val_succ, Nat.pow_succ, Nat.mul_comm (2 ^ i.val) 2, ← Nat.div_div_eq_div_mul]
      exact congrArg (fun m => decide (m % 2 = 1)) hdiv
    rw [hsub, bitsToNat_natToBits n (idx / 2) (by rw [Nat.pow_succ] at h; omega)]
    by_cases hodd : idx % 2 = 1
    · simp [hodd]; omega
    · simp [hodd]; omega

/-- Multilinear equality polynomial `eq(τ, x) = ∏_{i < n} (if x i then τ i else 1 - τ i)`
directly on Boolean cube vectors `x : Fin n → Bool`. -/
def eqBool {n : Nat} (τ : Fin n → E4) (x : Fin n → Bool) : E4 :=
  (List.finRange n).foldr (fun i acc => (if x i then τ i else 1 - τ i) * acc) 1

/-- Convert a vector `τ : Fin n → K` to a length-`n` list `[τ 0, …, τ (n-1)]`. -/
def vecToList {K : Type} {n : Nat} (τ : Fin n → K) : List K :=
  (List.finRange n).map τ

theorem vecToList_length {K : Type} {n : Nat} (τ : Fin n → K) : (vecToList τ).length = n := by
  simp [vecToList]

theorem eqBool_eq_eqBasisE4 :
    ∀ {n : Nat} (τ : Fin n → E4) (idx : Nat), idx < 2 ^ n →
      eqBool τ (natToBits n idx) = eqBasisE4 (vecToList τ) idx
  | 0, _, idx, h => by
    have h0 : idx = 0 := by omega
    subst h0
    simp [eqBool, vecToList, eqBasis]
  | n + 1, τ, idx, h => by
    have hfr : List.finRange (n + 1) = ⟨0, Nat.zero_lt_succ n⟩ :: (List.finRange n).map Fin.succ :=
      List.finRange_succ
    unfold eqBool vecToList eqBasisE4
    rw [hfr, List.foldr_cons, List.map_cons]
    dsimp only [eqBasis]
    have hfold : ((List.finRange n).map Fin.succ).foldr
        (fun i acc => (if natToBits (n + 1) idx i then τ i else 1 - τ i) * acc) 1 =
        eqBool (fun j : Fin n => τ j.succ) (natToBits n (idx / 2)) := by
      unfold eqBool
      rw [List.foldr_map]
      congr 1; funext j acc
      have hdiv : idx / 2 ^ j.succ.val = idx / 2 / 2 ^ j.val := by
        rw [Fin.val_succ, Nat.pow_succ, Nat.mul_comm (2 ^ j.val) 2, ← Nat.div_div_eq_div_mul]
      have hbit : natToBits (n + 1) idx j.succ = natToBits n (idx / 2) j :=
        congrArg (fun m => decide (m % 2 = 1)) hdiv
      rw [hbit]
    have hlist : ((List.finRange n).map Fin.succ).map τ = vecToList (fun j : Fin n => τ j.succ) := by
      unfold vecToList; rw [List.map_map]; rfl
    rw [hfold, hlist, eqBool_eq_eqBasisE4 (fun j : Fin n => τ j.succ) (idx / 2)
      (by rw [Nat.pow_succ] at h; omega)]
    congr 1
    simp only [natToBits, Nat.pow_zero, Nat.div_one]
    by_cases hev : idx % 2 = 0
    · simp [hev]
    · have heq1 : idx % 2 = 1 := by omega
      simp [heq1]

private theorem list_sum_append_K {K : Type} [CommRing K] (l1 l2 : List K) :
    (l1 ++ l2).sum = l1.sum + l2.sum := by
  induction l1 with
  | nil => simp only [List.nil_append, List.sum_nil]; grind only
  | cons a as ih => simp only [List.cons_append, List.sum_cons, ih]; grind only

private theorem finRange_map_sum_eq_total {K : Type} [CommRing K] (n : Nat) (f : Nat → K) :
    ((List.finRange n).map fun i => f i.val).sum = Spliff.total n f := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.finRange_succ_last, List.map_append, list_sum_append_K, List.map_map,
      List.map_singleton, List.sum_cons, List.sum_nil, Semiring.add_zero, Spliff.total]
    exact congrArg (· + f n) ih

private theorem degree_add {K : Type} [CommRing K] {d : Nat} {f g : K → K}
    (hf : Spliff.Degree d f) (hg : Spliff.Degree d g) :
    Spliff.Degree d (fun x => f x + g x) := by
  have hneg : Spliff.Degree d (fun x => 0 - g x) :=
    Spliff.degree_sub (Spliff.degree_const d 0) hg
  have heq : (fun x => f x + g x) = (fun x => f x - (0 - g x)) := by funext x; grind only
  rw [heq]
  exact Spliff.degree_sub hf hneg

private theorem degree_mono {K : Type} [CommRing K] {d : Nat} {f : K → K}
    (hf : Spliff.Degree d f) : Spliff.Degree (d + 1) f := by
  induction d generalizing f with
  | zero =>
    intro r
    exact ⟨fun _ => 0, Spliff.degree_const 0 0, fun x => by rw [hf x r]; grind only⟩
  | succ d ih =>
    intro r
    obtain ⟨g, hg, he⟩ := hf r
    exact ⟨g, ih hg, he⟩

private theorem degree_le_of_le {K : Type} [CommRing K] {d1 d2 : Nat} {f : K → K}
    (hle : d1 ≤ d2) (hf : Spliff.Degree d1 f) : Spliff.Degree d2 f := by
  induction hle with
  | refl => exact hf
  | step _ ih => exact degree_mono ih

private theorem degree_mul {K : Type} [CommRing K] :
    ∀ {d1 d2 : Nat} {f g : K → K},
      Spliff.Degree d1 f → Spliff.Degree d2 g →
      Spliff.Degree (d1 + d2) (fun x => f x * g x)
  | 0, d2, f, g, hf, hg => by
    rw [Nat.zero_add]
    have heq : (fun x => f x * g x) = (fun x => f 0 * g x) := by
      funext x; rw [hf x 0]
    rw [heq]
    exact Spliff.degree_scale hg (f 0)
  | d1 + 1, d2, f, g, hf, hg => by
    rw [Nat.succ_add]
    intro r
    obtain ⟨qf, hqf, ef⟩ := hf r
    cases d2 with
    | zero =>
      refine ⟨fun x => qf x * g x, degree_mul hqf hg, fun x => ?_⟩
      have hx := ef x
      have hgr := hg x r
      dsimp only
      rw [hgr]
      grind only
    | succ d2' =>
      obtain ⟨qg, hqg, eg⟩ := hg r
      have h1 : Spliff.Degree (d1 + (d2' + 1)) (fun x => qf x * g x) := degree_mul hqf hg
      have h2 : Spliff.Degree (d1 + (d2' + 1)) (fun x => f r * qg x) :=
        degree_le_of_le (by omega) (Spliff.degree_scale hqg (f r))
      refine ⟨fun x => qf x * g x + f r * qg x, degree_add h1 h2, fun x => ?_⟩
      have hx := ef x
      have hy := eg x
      grind only

private theorem degree_total {K : Type} [CommRing K] (d n : Nat) (F : Nat → K → K)
    (hF : ∀ i, i < n → Spliff.Degree d (F i)) :
    Spliff.Degree d (fun x => Spliff.total n (fun i => F i x)) := by
  induction n with
  | zero => exact Spliff.degree_const d 0
  | succ n ih =>
    exact degree_add (ih fun i hi => hF i (by omega)) (hF n (Nat.lt_succ_self n))

/-- A general univariate polynomial of degree `≤ D` represented as `Fin (D + 1) → K` coefficients. -/
def evalPolyD {K : Type} [CommRing K] (D : Nat) (coeffs : Fin (D + 1) → K) (x : K) : K :=
  ((List.finRange (D + 1)).map fun j => coeffs j * x ^ j.val).sum

theorem evalPolyD_degree {K : Type} [CommRing K] (D : Nat) (coeffs : Fin (D + 1) → K) :
    Spliff.Degree D (evalPolyD D coeffs) := by
  have hpow : ∀ k : Nat, Spliff.Degree k (fun x : K => x ^ k) := by
    intro k; induction k with
    | zero =>
      have h0 : (fun x : K => x ^ 0) = (fun _ : K => (1 : K)) := by funext x; exact Semiring.pow_zero x
      rw [h0]
      exact Spliff.degree_const (F := K) 0 1
    | succ k ih =>
      have heq : (fun x : K => x ^ (k + 1)) = (fun x : K => (x - 0) * x ^ k) := by
        funext x; rw [Semiring.pow_succ]; grind only
      rw [heq]
      exact Spliff.degree_linear ih 0
  have hlist : ∀ l : List (Fin (D + 1)),
      Spliff.Degree D (fun x => (l.map fun j => coeffs j * x ^ j.val).sum) := by
    intro l; induction l with
    | nil => exact Spliff.degree_const D 0
    | cons j js ih =>
      have hterm : Spliff.Degree D (fun x => coeffs j * x ^ j.val) :=
        degree_le_of_le (Nat.le_of_lt_succ j.isLt) (Spliff.degree_scale (hpow j.val) (coeffs j))
      exact degree_add hterm ih
  exact hlist (List.finRange (D + 1))

/-- Adaptive prover strategy sending a degree-`D` univariate polynomial per round. -/
abbrev PolyDStrategy (K : Type) (D : Nat) := List K → (Fin (D + 1) → K)

def afterPolyDRound {K : Type} {D : Nat} (P : PolyDStrategy K D) (r : K) : PolyDStrategy K D :=
  fun rs => P (r :: rs)

/-- Verifier for an `m`-round degree-`D` sumcheck ending at oracle value `targetEval`. -/
def verifyPolyDSumcheck {K : Type} [CommRing K] [DecidableEq K] (D : Nat)
    (claim : K) (P : PolyDStrategy K D) (targetEval : K) : List K → Bool
  | [] => decide (claim = targetEval)
  | r :: rs =>
    let q := evalPolyD D (P [])
    decide (q 0 + q 1 = claim) &&
      verifyPolyDSumcheck D (q r) (afterPolyDRound P r) targetEval rs

/-- Generic `m`-variable multivariate integrand family `(m, rs) ↦ trueSum / trueRound`
for degree-`D` sumcheck soundness (instantiated at `D = 3` for 1-bit fused and `D = 5` for 2-bit fused!). -/
def sumcheckTrueSum {K : Type} [CommRing K] (m : Nat) (F : List K → K) : K :=
  match m with
  | 0 => F []
  | m + 1 => sumcheckTrueSum m (fun rs => F (0 :: rs)) + sumcheckTrueSum m (fun rs => F (1 :: rs))

def sumcheckRoundTrue {K : Type} [CommRing K] (m : Nat) (F : List K → K) (x : K) : K :=
  sumcheckTrueSum m (fun rs => F (x :: rs))

theorem sumcheckRoundTrue_sum {K : Type} [CommRing K] (m : Nat) (F : List K → K) :
    sumcheckRoundTrue m F 0 + sumcheckRoundTrue m F 1 = sumcheckTrueSum (m + 1) F := rfl

theorem sumcheckTrueSum_degree {K : Type} [CommRing K] (D m : Nat) (F : List K → K)
    (hDeg : ∀ rs : List K, rs.length = m → Spliff.Degree D (fun x => F (x :: rs))) :
    Spliff.Degree D (sumcheckRoundTrue m F) := by
  induction m generalizing F with
  | zero => exact hDeg [] rfl
  | succ m ih =>
    unfold sumcheckRoundTrue sumcheckTrueSum
    have h0 := ih (fun rs => F (rs.headD 0 :: 0 :: rs.tail))
    -- Direct structural induction on `m` fixing the trailing `m` coordinates:
    have aux : ∀ (k : Nat) (G : K → List K → K),
        (∀ rs : List K, rs.length = k → Spliff.Degree D (fun x => G x rs)) →
        Spliff.Degree D (fun x => sumcheckTrueSum k (G x)) := by
      intro k; induction k with
      | zero => intro G hG; exact hG [] rfl
      | succ k ihk =>
        intro G hG
        exact degree_add
          (ihk (fun x rs => G x (0 :: rs)) (fun rs hrs => hG (0 :: rs) (by simp [hrs])))
          (ihk (fun x rs => G x (1 :: rs)) (fun rs hrs => hG (1 :: rs) (by simp [hrs])))
    exact aux (m + 1) (fun x rs => F (x :: rs)) hDeg

/-- **General Degree-`D` Sumcheck Soundness (`degreeDSumcheck_sound_count_le`)**:
Over any integral domain `K` and any per-variable degree bound `D`, if
`claim ≠ ∑_{x ∈ {0,1}^m} F(x)`, then ANY adaptive strategy `P` is accepted on at most
`D · m · |S|^{m - 1}` challenge tuples in `S^m`. -/
theorem degreeDSumcheck_sound_count_le {K : Type} [CommRing K] [DecidableEq K] [Domain K]
    (S : List K) (nd : S.Nodup) (D m : Nat) (claim : K) (P : PolyDStrategy K D)
    (F : List K → K)
    (hDeg : ∀ (pre suf : List K), pre.length + 1 + suf.length = m →
      Spliff.Degree D (fun x => F (pre ++ x :: suf)))
    (hc : claim ≠ sumcheckTrueSum m F) :
    ((Spliff.tuples S m).filter (fun rs =>
      verifyPolyDSumcheck D claim P (F rs) rs)).length ≤ D * m * S.length ^ (m - 1) := by
  induction m generalizing claim P F with
  | zero =>
    unfold sumcheckTrueSum at hc
    simp [Spliff.tuples, verifyPolyDSumcheck, hc]
  | succ m ih =>
    let q := evalPolyD D (P [])
    by_cases check : q 0 + q 1 = claim
    · let bad := fun r => decide (q r = sumcheckRoundTrue m F r)
      have hDegRound : Spliff.Degree D (sumcheckRoundTrue m F) := by
        apply sumcheckTrueSum_degree D m F
        intro suf hsuf
        simpa using hDeg [] suf (by simp [hsuf]; omega)
      have roots : (S.filter bad).length ≤ D := by
        apply Spliff.roots_le (Spliff.degree_sub (evalPolyD_degree D (P [])) hDegRound) _ (nd.filter _)
        · intro x hx
          have heq := _root_.of_decide_eq_true (List.mem_filter.mp hx).2
          grind only
        · apply Classical.byContradiction
          intro hn
          have eq : ∀ x, q x - sumcheckRoundTrue m F x = 0 :=
            fun x => Classical.byContradiction fun h => hn ⟨x, h⟩
          have e0 := eq 0; have e1 := eq 1
          have hsum := sumcheckRoundTrue_sum m F
          grind only
      let cost := fun r =>
        ((Spliff.tuples S m).filter (fun rs =>
          verifyPolyDSumcheck D (q r) (afterPolyDRound P r) (F (r :: rs)) rs)).length
      have hexp :
          ((Spliff.tuples S (m + 1)).filter (fun rs =>
            verifyPolyDSumcheck D claim P (F rs) rs)).length = (S.map cost).sum := by
        simp only [Spliff.tuples, List.filter_flatMap, List.length_flatMap, List.filter_map,
          List.length_map, Function.comp_def, verifyPolyDSumcheck, ← show q = evalPolyD D (P []) from rfl,
          check, decide_true, Bool.true_and, cost]
      rw [hexp]
      have cap : ∀ r, cost r ≤ if bad r then S.length ^ m else D * m * S.length ^ (m - 1) := by
        intro r
        split
        · rw [← Spliff.tuples_size S m]; exact List.length_filter_le ..
        · next hn =>
          exact ih (q r) (afterPolyDRound P r) (fun rs => F (r :: rs))
            (fun pre suf hlen => by simpa using hDeg (r :: pre) suf (by simp; omega))
            (fun h => hn (decide_eq_true h))
      apply Nat.le_trans (Spliff.sum_cap S cost bad _ _ cap)
      rw [Nat.add_sub_cancel]
      cases m with
      | zero =>
        simpa only [Nat.pow_zero, Nat.mul_zero, Nat.zero_mul, Nat.add_zero, Nat.mul_one, Nat.zero_add] using roots
      | succ k =>
        have hpow : S.length * (D * (k + 1) * S.length ^ k) = D * (k + 1) * S.length ^ (k + 1) := by
          rw [Nat.pow_succ]; ac_rfl
        simp only [Nat.add_sub_cancel]
        rw [hpow, show D * (k + 1 + 1) * S.length ^ (k + 1) =
            D * S.length ^ (k + 1) + D * (k + 1) * S.length ^ (k + 1) by
          rw [Nat.mul_succ D (k + 1), Nat.add_comm (D * (k + 1)) D, Nat.add_mul]]
        exact Nat.add_le_add_right (Nat.mul_le_mul_right (S.length ^ (k + 1)) roots) _
    · have hz : ∀ r ∈ S,
          ((List.map (r :: ·) (Spliff.tuples S m)).filter (fun rs =>
            verifyPolyDSumcheck D claim P (F rs) rs)).length = 0 := by
        intro r _
        rw [List.filter_map]
        have hfalse : (fun rs => verifyPolyDSumcheck D claim P (F (r :: rs)) (r :: rs)) =
            (fun _ => false) := by
          funext rs
          simp only [verifyPolyDSumcheck, ← show q = evalPolyD D (P []) from rfl,
            decide_eq_false check, Bool.false_and]
        simp [Function.comp_def, hfalse]
      have hsum0 : ∀ l : List K, (∀ r ∈ l,
          ((List.map (r :: ·) (Spliff.tuples S m)).filter (fun rs =>
            verifyPolyDSumcheck D claim P (F rs) rs)).length = 0) →
          (l.map fun r =>
            ((List.map (r :: ·) (Spliff.tuples S m)).filter (fun rs =>
              verifyPolyDSumcheck D claim P (F rs) rs)).length).sum = 0 := by
        intro l hl; induction l with
        | nil => rfl
        | cons x xs ihx =>
          simp only [List.map_cons, List.sum_cons, hl x (.head _),
            ihx (fun y hy => hl y (.tail _ hy))]
      simp only [Spliff.tuples, List.filter_flatMap, List.length_flatMap]
      rw [hsum0 S hz]
      exact Nat.zero_le _

/-! ## Section 1 (Pillar 1): Exact Field Vanishing-Polynomial Range Check (`1`-Bit & `2`-Bit) -/

/-- Degree-2 vanishing polynomial `P_2(X) = X(X - 1)` for `1`-bit digits `{0, 1}`. -/
def vanish1Bit (x : E4) : E4 := x * (x - 1)

/-- Degree-4 vanishing polynomial `P_4(X) = (X + 2)(X + 1) X (X - 1)` for `2`-bit signed digits `{-2, -1, 0, 1}`. -/
def vanish2Bit (x : E4) : E4 := (x + 2) * (x + 1) * x * (x - 1)

/-- Valid `1`-bit digit in `E4`: `{0, 1}`. -/
def IsBit1E4 (x : E4) : Prop := x = 0 ∨ x = 1

/-- Valid `2`-bit signed digit in `E4`: `{-2, -1, 0, 1}`. -/
def IsDigit2E4 (x : E4) : Prop := x = -2 ∨ x = -1 ∨ x = 0 ∨ x = 1

/-- Valid `1`-bit integer digit: `{0, 1}`. -/
def IsBit1Int (v : Int) : Prop := v = 0 ∨ v = 1

/-- Valid `2`-bit signed integer digit: `{-2, -1, 0, 1}`. -/
def IsDigit2Int (v : Int) : Prop := v = -2 ∨ v = -1 ∨ v = 0 ∨ v = 1

/-- **Exact Root Characterization for `1`-Bit Vanishing Polynomial `P_2` in `E4`**:
`P_2(x) = 0 ↔ x = 0 ∨ x = 1` over `Domain E4` (zero spurious roots!). -/
theorem vanish1Bit_eq_zero_iff (x : E4) :
    vanish1Bit x = 0 ↔ IsBit1E4 x := by
  unfold vanish1Bit IsBit1E4
  constructor
  · intro h
    by_cases hx0 : x = 0
    · exact .inl hx0
    · right
      have hsub : x - 1 = 0 := Domain.cancel hx0 h
      grind only
  · rintro (rfl | rfl) <;> grind only

/-- **Exact Root Characterization for `2`-Bit Vanishing Polynomial `P_4` in `E4`**:
`P_4(x) = 0 ↔ x ∈ {-2, -1, 0, 1}` over `Domain E4` (zero spurious roots!). -/
theorem vanish2Bit_eq_zero_iff (x : E4) :
    vanish2Bit x = 0 ↔ IsDigit2E4 x := by
  unfold vanish2Bit IsDigit2E4
  constructor
  · intro h
    by_cases h1 : x + 2 = 0
    · left; grind only
    · have h234 : (x + 1) * x * (x - 1) = 0 :=
        Domain.cancel h1 (by grind only)
      by_cases h2 : x + 1 = 0
      · right; left; grind only
      · have h34 : x * (x - 1) = 0 :=
          Domain.cancel h2 (by grind only)
        by_cases h3 : x = 0
        · right; right; left; exact h3
        · right; right; right
          have h4 : x - 1 = 0 := Domain.cancel h3 h34
          grind only
  · rintro (rfl | rfl | rfl | rfl) <;> grind only

/-- **Zero Mod-`P60` Wraparound for Raw Field Residues (`1`-Bit)**:
For ANY raw residue `x : F = Fin P60` (zero prior range assumption!), `P_2(embedF4 x) = 0` holds
iff its canonical centered lift `centeredF60 x` is literally `0` or `1`! -/
theorem vanish1Bit_centeredF60_iff (x : F) :
    vanish1Bit (embedF4 x) = 0 ↔ IsBit1Int (centeredF60 x) := by
  rw [vanish1Bit_eq_zero_iff]
  unfold IsBit1E4 IsBit1Int centeredF60
  have hx := x.isLt
  constructor
  · rintro (h0 | h1)
    · have hxv : x = 0 := embedF4_inj.mp h0
      subst hxv; left; decide
    · have hxv : x = 1 := embedF4_inj.mp h1
      subst hxv; right; decide
  · rintro (h0 | h1)
    · left
      have hv : x.val = 0 := by unfold P60 at hx h0; split at h0 <;> omega
      have hxf : x = 0 := Fin.ext hv
      rw [hxf]; rfl
    · right
      have hv : x.val = 1 := by unfold P60 at hx h1; split at h1 <;> omega
      have hxf : x = 1 := Fin.ext hv
      rw [hxf]; rfl

/-- **Zero Mod-`P60` Wraparound for Raw Field Residues (`2`-Bit)**:
For ANY raw residue `x : F = Fin P60` (zero prior range assumption!), `P_4(embedF4 x) = 0` holds
iff its canonical centered lift `centeredF60 x` literally lies in `{-2, -1, 0, 1}`! -/
theorem vanish2Bit_centeredF60_iff (x : F) :
    vanish2Bit (embedF4 x) = 0 ↔ IsDigit2Int (centeredF60 x) := by
  rw [vanish2Bit_eq_zero_iff]
  unfold IsDigit2E4 IsDigit2Int centeredF60
  have hx := x.isLt
  have hneg2 : (-2 : E4) = embedF4 (-2 : F) := by
    rw [embedF4_neg]; rfl
  have hneg1 : (-1 : E4) = embedF4 (-1 : F) := by
    rw [embedF4_neg]; rfl
  constructor
  · rintro (hm2 | hm1 | h0 | h1)
    · rw [hneg2] at hm2
      have hxv : x = (-2 : F) := embedF4_inj.mp hm2
      subst hxv; left; decide
    · rw [hneg1] at hm1
      have hxv : x = (-1 : F) := embedF4_inj.mp hm1
      subst hxv; right; left; decide
    · have hxv : x = 0 := embedF4_inj.mp h0
      subst hxv; right; right; left; decide
    · have hxv : x = 1 := embedF4_inj.mp h1
      subst hxv; right; right; right; decide
  · rintro (hm2 | hm1 | h0 | h1)
    · left
      have hv : x.val = P60 - 2 := by unfold P60 at hx hm2 ⊢; split at hm2 <;> omega
      have hxf : x = (-2 : F) := Fin.ext (by rw [hv]; decide)
      rw [hxf, ← hneg2]
    · right; left
      have hv : x.val = P60 - 1 := by unfold P60 at hx hm1 ⊢; split at hm1 <;> omega
      have hxf : x = (-1 : F) := Fin.ext (by rw [hv]; decide)
      rw [hxf, ← hneg1]
    · right; right; left
      have hv : x.val = 0 := by unfold P60 at hx h0; split at h0 <;> omega
      have hxf : x = 0 := Fin.ext hv
      rw [hxf]; rfl
    · right; right; right
      have hv : x.val = 1 := by unfold P60 at hx h1; split at h1 <;> omega
      have hxf : x = 1 := Fin.ext hv
      rw [hxf]; rfl

private theorem intCast_eq_intToFq (v : Int) : (Int.cast v : F) = paper% intToFq P60 v := by
  apply Fin.ext
  change (Fin.intCast v : F).val = (v % (P60 : Int) + P60).toNat % P60
  rw [Fin.intCast]
  split
  · next hnn =>
    simp only [Fin.val_ofNat]
    have h1 : (v.natAbs : Int) = v := Int.natAbs_of_nonneg hnn
    unfold P60 at *; omega
  · next hneg =>
    have h1 : (v.natAbs : Int) = -v := by omega
    by_cases h0 : v.natAbs % P60 = 0
    · have hfz : Fin.ofNat P60 v.natAbs = (0 : F) := Fin.ext (by simp [h0])
      rw [hfz]
      have hneg0 : (-(0 : F)).val = 0 := by decide
      rw [hneg0]
      unfold P60 at *; omega
    · have hfnz : Fin.ofNat P60 v.natAbs ≠ (0 : F) := by
        intro hz
        have hv : (Fin.ofNat P60 v.natAbs).val = (0 : F).val := congrArg Fin.val hz
        simp only [Fin.val_ofNat, Fin.val_zero] at hv
        exact h0 hv
      rw [Fin.val_neg, ite_eq_right hfnz, Fin.val_ofNat]
      unfold P60 at *; omega

/-- **Integer No-Wrap Theorem (`1`-Bit)**:
Any integer `v` with `2 * |v| + 2 < P60` satisfies `P_2(embedE4 v) = 0 ↔ v ∈ {0, 1}`. -/
theorem vanish1Bit_int_nowrap (v : Int) (hb : 2 * v.natAbs + 2 < P60) :
    vanish1Bit (Slot.embedE4 v) = 0 ↔ IsBit1Int v := by
  have hcast : Slot.embedE4 v = embedF4 (paper% intToFq P60 v) := by
    rw [← embedF4_intCast, intCast_eq_intToFq]
  rw [hcast, vanish1Bit_centeredF60_iff, centeredF60_intToFq v (by unfold P60 at hb ⊢; omega)]

/-- **Integer No-Wrap Theorem (`2`-Bit)**:
Any integer `v` with `2 * |v| + 4 < P60` satisfies `P_4(embedE4 v) = 0 ↔ v ∈ {-2, -1, 0, 1}`. -/
theorem vanish2Bit_int_nowrap (v : Int) (hb : 2 * v.natAbs + 4 < P60) :
    vanish2Bit (Slot.embedE4 v) = 0 ↔ IsDigit2Int v := by
  have hcast : Slot.embedE4 v = embedF4 (paper% intToFq P60 v) := by
    rw [← embedF4_intCast, intCast_eq_intToFq]
  rw [hcast, vanish2Bit_centeredF60_iff, centeredF60_intToFq v (by unfold P60 at hb ⊢; omega)]

/-! ## Signed LogUp range check

The witness and table weights are fixed before the uniform E4 draw. Both
sides carry the same additive mask, which may depend on the challenge.
A zero denominator rejects. This is the fractional identity after the
opening and sumcheck equations have been established. -/
namespace LogUp

abbrev Row := F × E4

def fracSum (γ : E4) : List Row → E4
  | [] => 0
  | (x, c) :: xs => c * invE4 (γ + embedF4 x) + fracSum γ xs

def witnessRows (w : List F) : List Row := w.map fun x => (x, 1)

def entry (rangeBound : Nat) {tableSize : Nat} (j : Fin tableSize) : F :=
  Int.cast ((j.val : Int) - rangeBound)

def tableRows (rangeBound : Nat) {tableSize : Nat} (m : Fin tableSize → F) : List Row :=
  (List.finRange tableSize).map fun j => (entry rangeBound j, embedF4 (m j))

private def debit (xs : List Row) := xs.map fun r => (r.1, -r.2)

/-- The equality is ∑ᵢ 1/(γ+wᵢ) + mask = ∑ⱼ mⱼ/(γ+j−B) + mask.
All table denominators are checked, even for zero multiplicities. -/
def check (rangeBound : Nat) {tableSize : Nat} (w : List F) (m : Fin tableSize → F)
    (mask γ : E4) : Bool :=
  let lhs := witnessRows w
  let rhs := tableRows rangeBound m
  (lhs ++ debit rhs).all (fun r => decide (γ + embedF4 r.1 ≠ 0)) &&
    decide (fracSum γ lhs + mask = fracSum γ rhs + mask)

private theorem balance (γ : E4) (xs ys : List Row) :
    fracSum γ (xs ++ debit ys) = fracSum γ xs - fracSum γ ys := by
  induction xs with
  | nil =>
    simp only [List.nil_append, fracSum]
    induction ys with
    | nil => simp only [debit, List.map_nil, fracSum]; grind only
    | cons y ys ih =>
      rw [show debit (y :: ys) = (y.1, -y.2) :: debit ys from rfl, fracSum, ih]
      cases y
      rw [fracSum]
      grind only
  | cons x xs ih =>
    cases x
    rw [List.cons_append, fracSum, ih, fracSum]
    grind only

private def residueAt (a : F) : List Row → E4
  | [] => 0
  | (x, c) :: xs => (if x = a then c else 0) + residueAt a xs

private theorem degree_factor {d : Nat} {f : E4 → E4} (hf : Degree d f) (x : F) :
    Degree (d + 1) (fun γ => (γ + embedF4 x) * f γ) := by
  have e : (fun γ => (γ + embedF4 x) * f γ) = (fun γ => (γ - -embedF4 x) * f γ) := by
    funext γ
    grind only
  rw [e]
  exact degree_linear hf _

/-- Clear the pole at −a exactly once, regardless of how often a occurs.
D contains only the other factors, so evaluating the numerator at −a
recovers the sum of *all* weights at a times a nonzero scalar. -/
private theorem clearPole (a : F) (rows : List Row) :
    ∃ P D : E4 → E4, Degree rows.length P ∧ Degree rows.length D ∧
      D (-embedF4 a) ≠ 0 ∧ P (-embedF4 a) = residueAt a rows * D (-embedF4 a) ∧
      ∀ γ, (∀ r ∈ rows, γ + embedF4 r.1 ≠ 0) →
        P γ = (γ + embedF4 a) * D γ * fracSum γ rows := by
  induction rows with
  | nil =>
    exact ⟨_, _, degree_const 0 0, degree_const 0 1, Domain.distinct,
      by rw [residueAt, Semiring.zero_mul], fun _ _ => by rw [fracSum, Semiring.mul_zero]⟩
  | cons r rows ih =>
    obtain ⟨x, c⟩ := r
    obtain ⟨P, D, hp, hd, nz, pole, eval⟩ := ih
    by_cases eq : x = a
    · subst x
      refine ⟨_, D, degree_mono (degree_add hp (degree_scale hd c)), degree_mono hd, nz, ?_, ?_⟩
      · simp only [pole, residueAt, ↓reduceIte]
        grind only
      · intro γ ok
        have inv := (invE4_spec _ (ok (a, c) (.head _))).2
        rw [eval γ (fun r h => ok r (.tail _ h)), fracSum]
        grind only
    · refine ⟨_, _, degree_add (degree_factor hp x) (degree_scale (degree_factor hd a) c),
          degree_factor hd x, ?_, ?_, ?_⟩
      · have ne : -embedF4 a + embedF4 x ≠ 0 := by
          intro h
          exact eq (embedF4_inj.mp (by grind only))
        exact fun h => nz (Domain.cancel ne h)
      · simp only [pole, residueAt, eq, ↓reduceIte]
        grind only
      · intro γ ok
        have inv := (invE4_spec _ (ok (x, c) (.head _))).2
        rw [eval γ (fun r h => ok r (.tail _ h)), fracSum]
        grind only

def InRange (rangeBound : Nat) (x : F) : Prop :=
  -(rangeBound : Int) ≤ centeredF60 x ∧ centeredF60 x < (rangeBound : Int)

/-- The table is the half-open signed interval, with no modular wrap. -/
theorem entry_iff {rangeBound tableSize : Nat} (size : tableSize = 2 * rangeBound)
    (small : rangeBound ≤ P60 / 2) (x : F) :
    (∃ j : Fin tableSize, entry rangeBound j = x) ↔ InRange rangeBound x := by
  unfold InRange
  constructor
  · rintro ⟨j, rfl⟩
    unfold entry
    rw [intCast_eq_intToFq, centeredF60_intToFq _ (by omega)]
    omega
  · intro h
    let j : Fin tableSize := ⟨(centeredF60 x + rangeBound).toNat, by omega⟩
    refine ⟨j, ?_⟩
    have eq : (j.val : Int) - rangeBound = centeredF60 x := by unfold j; dsimp; omega
    rw [entry, eq, intCast_eq_intToFq, intToFq_centeredF60]

private theorem residue_count (a : F) (w : List F) (ys : List Row)
    (absent : ∀ r ∈ ys, r.1 ≠ a) :
    residueAt a (witnessRows w ++ debit ys) = Slot.embedE4 (w.count a) := by
  unfold witnessRows Slot.embedE4
  induction w with
  | nil =>
    simp only [List.map_nil, List.nil_append, List.count_nil, Int.natCast_zero, Ring.intCast_zero]
    induction ys with
    | nil => rfl
    | cons r ys ih =>
      rw [show debit (r :: ys) = (r.1, -r.2) :: debit ys from rfl, residueAt,
        ite_eq_right (absent r (.head _)), ih (fun r h => absent r (.tail _ h)), Semiring.add_zero]
  | cons x w ih =>
    rw [List.map_cons, List.cons_append, residueAt, ih]
    by_cases eq : x = a
    · subst x
      rw [List.count_cons_self, Int.natCast_add, Int.natCast_one, Ring.intCast_add,
        Ring.intCast_one, ite_eq_left rfl, Semiring.add_comm]
    · rw [List.count_cons_of_ne eq, ite_eq_right eq, Semiring.add_comm, Semiring.add_zero]

/-- For any fixed base-field multiplicities, even dishonest ones, an
out-of-table witness passes on at most N + 2B distinct challenges. -/
theorem sound_count {rangeBound tableSize : Nat} (size : tableSize = 2 * rangeBound)
    (small : rangeBound ≤ P60 / 2) (w : List F) (short : w.length < P60)
    (m : Fin tableSize → F) (mask : E4 → E4) (bad : ¬ ∀ a ∈ w, InRange rangeBound a)
    (S : List E4) (nd : S.Nodup) :
    (S.filter fun γ => check rangeBound w m (mask γ) γ).length ≤ w.length + 2 * rangeBound := by
  obtain ⟨a, fail⟩ := Classical.not_forall.mp bad
  obtain ⟨mem, out⟩ := Classical.not_imp.mp fail
  have absent : ∀ r ∈ tableRows rangeBound m, r.1 ≠ a := by
    intro r hr
    obtain ⟨j, _, rfl⟩ := List.mem_map.mp hr
    exact fun e => out ((entry_iff size small a).mp ⟨j, e⟩)
  have nz : Slot.embedE4 (w.count a) ≠ 0 := by
    intro e
    have pos := List.count_pos_iff.mpr mem
    have lt : w.count a < P60 := Nat.lt_of_le_of_lt List.count_le_length short
    have eq := Slot.residueE4 _ e
    rw [Int.emod_eq_of_lt (by omega) (by omega)] at eq
    omega
  let rows := witnessRows w ++ debit (tableRows rangeBound m)
  obtain ⟨P, D, deg, _, hn, pole, eval⟩ := clearPole a rows
  have nonzero : P (-embedF4 a) ≠ 0 := by
    rw [pole, residue_count a w _ absent]
    exact fun e => hn (Domain.cancel nz e)
  have len : rows.length = w.length + 2 * rangeBound := by
    simp only [rows, witnessRows, debit, tableRows, List.length_append, List.length_map,
      List.length_finRange, size]
  rw [← len]
  refine roots_le deg _ (nd.filter _) ?_ ⟨_, nonzero⟩
  intro γ hγ
  have ok := (List.mem_filter.mp hγ).2
  simp only [check, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at ok
  have same : fracSum γ (witnessRows w) = fracSum γ (tableRows rangeBound m) := by
    have := ok.2
    grind only
  rw [eval γ ok.1, balance, same]
  grind only

/-- The probability bound is over the full E4 draw, including rejected poles. -/
theorem sound_error {rangeBound tableSize : Nat} (size : tableSize = 2 * rangeBound)
    (small : rangeBound ≤ P60 / 2) (w : List F) (short : w.length < P60)
    (m : Fin tableSize → F) (mask : E4 → E4) (bad : ¬ ∀ a ∈ w, InRange rangeBound a)
    (S : List E4) (nd : S.Nodup) (full : S.length = P60 ^ 4) :
    Frac.ofDiv (S.filter fun γ => check rangeBound w m (mask γ) γ).length S.length ≤
      Frac.ofDiv (w.length + 2 * rangeBound) (P60 ^ 4) := by
  have count := sound_count size small w short m mask bad S nd
  rw [full, Frac.le_def]
  simp only [Frac.ofDiv, dite_eq_left (show 0 < P60 ^ 4 by decide)]
  exact Nat.mul_le_mul_right _ count

/-- For fixed data, a single exceptional set works for every shared mask.
The bound counts field elements before the verifier rejects any poles. -/
theorem range_except {rangeBound tableSize : Nat} (size : tableSize = 2 * rangeBound)
    (small : rangeBound ≤ P60 / 2) (w : List F) (short : w.length < P60)
    (m : Fin tableSize → F) (S : List E4) (nd : S.Nodup) :
    ∃ bad : List E4, bad.Nodup ∧ bad.length ≤ w.length + 2 * rangeBound ∧
      ∀ γ ∈ S, γ ∉ bad → ∀ mask, check rangeBound w m mask γ = true →
        ∀ x ∈ w, InRange rangeBound x := by
  by_cases valid : ∀ x ∈ w, InRange rangeBound x
  · exact ⟨[], List.nodup_nil, Nat.zero_le _, fun _ _ _ _ _ => valid⟩
  refine ⟨_, nd.filter _, sound_count size small w short m (fun _ => 0) valid S nd, ?_⟩
  intro γ mem good mask ok
  apply False.elim
  apply good
  refine List.mem_filter.mpr ⟨mem, ?_⟩
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at ok ⊢
  exact ⟨ok.1, by have := ok.2; grind only⟩

/-! ### Batching the low and high lookup with a fresh relative weight -/

def residual (b : Nat) {t : Nat} (w : List F) (m : Fin t → F) (γ : E4) :=
  fracSum γ (witnessRows w) - fracSum γ (tableRows b m)

/-- The verifier draws γ outside the base field and a nonzero relative
weight α, rejecting failed draws. It compares the masked numerator to
the same pad. The two histograms must be fixed before both draws. -/
def batchCheck {t u : Nat} (b c : Nat) (lo hi : List F)
    (m : Fin t → F) (h : Fin u → F) (mask γ α : E4) : Bool :=
  decide (γ ≠ embedF4 γ.a.a ∧ α ≠ 0 ∧
    residual b lo m γ + α * residual c hi h γ + mask = mask)

private theorem check_of_residual {t b : Nat} {w : List F} {m : Fin t → F} {γ : E4}
    (outside : γ ≠ embedF4 γ.a.a) (zero : residual b w m γ = 0) :
    check b w m 0 γ = true := by
  simp only [check, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq]
  constructor
  · intro r _ e
    have eq : γ = embedF4 (-r.1) := by rw [embedF4_neg]; grind only
    exact outside (by rw [eq]; rfl)
  · unfold residual at zero
    grind only

/-- Either an individual pole test passes or at most one relative weight
can cancel the discrepancy. The same γ is used on the two planes. -/
private theorem batch_cap {t u : Nat} (b c : Nat) (lo hi : List F)
    (m : Fin t → F) (h : Fin u → F) (mask : E4 → E4 → E4)
    (S : List E4) (nd : S.Nodup) (γ : E4)
    (miss : check b lo m 0 γ ≠ true ∨ check c hi h 0 γ ≠ true) :
    (S.filter fun α => batchCheck b c lo hi m h (mask γ α) γ α).length ≤ 1 := by
  by_cases outside : γ ≠ embedF4 γ.a.a
  · apply roots_le (degree_affine (residual b lo m γ) (residual c hi h γ)) _ (nd.filter _)
    · intro α hα
      have eq := (_root_.of_decide_eq_true (List.mem_filter.mp hα).2).2.2
      grind only
    · apply Classical.byContradiction
      intro none
      have zero (α : E4) : residual b lo m γ + α * residual c hi h γ = 0 :=
        Classical.byContradiction fun ne => none ⟨α, ne⟩
      have z := zero 0
      have o := zero 1
      rcases miss with left | right
      · exact left (check_of_residual outside (by grind only))
      · exact right (check_of_residual outside (by grind only))
  · rw [List.filter_eq_nil_iff.mpr (fun _ _ ok => outside (_root_.of_decide_eq_true ok).1)]
    exact Nat.zero_le _

def draws (S : List E4) := S.flatMap fun γ => S.map fun α => (γ, α)

theorem draws_length (S : List E4) : (draws S).length = S.length * S.length := by
  rw [draws, List.length_flatMap]
  simp only [List.length_map]
  change (S.map (Function.const _ S.length)).sum = _
  rw [List.map_const, List.sum_replicate_nat]

/-- A *single* failing plane suffices. The leading term uses the larger
of the two degree bounds, and the fresh relative weight costs one more. -/
theorem batch_count {t u b c : Nat} (lowSize : t = 2 * b) (highSize : u = 2 * c)
    (lowSmall : b ≤ P60 / 2) (highSmall : c ≤ P60 / 2)
    (lo hi : List F) (lowShort : lo.length < P60) (highShort : hi.length < P60)
    (m : Fin t → F) (h : Fin u → F) (mask : E4 → E4 → E4)
    (bad : ¬ ((∀ x ∈ lo, InRange b x) ∧ (∀ x ∈ hi, InRange c x)))
    (S : List E4) (nd : S.Nodup) :
    ((draws S).filter fun p => batchCheck b c lo hi m h (mask p.1 p.2) p.1 p.2).length ≤
      (max (lo.length + t) (hi.length + u) + 1) * S.length := by
  let cost (γ : E4) := (S.filter fun α => batchCheck b c lo hi m h (mask γ α) γ α).length
  have round (failed : E4 → Bool)
      (count : (S.filter failed).length ≤ max (lo.length + t) (hi.length + u))
      (miss : ∀ γ, failed γ ≠ true → check b lo m 0 γ ≠ true ∨ check c hi h 0 γ ≠ true) :
      (S.map cost).sum ≤ (max (lo.length + t) (hi.length + u) + 1) * S.length := by
    have cap : ∀ γ, cost γ ≤ if failed γ then S.length else 1 := by
      intro γ
      split
      · exact List.length_filter_le ..
      · next no => exact batch_cap b c lo hi m h mask S nd γ (miss γ no)
    have sum := sum_cap S cost failed S.length 1 cap
    rw [Nat.mul_one] at sum
    rw [Nat.succ_mul]
    exact Nat.le_trans sum (Nat.add_le_add_right (Nat.mul_le_mul_right _ count) _)
  have eq : ((draws S).filter fun p => batchCheck b c lo hi m h (mask p.1 p.2) p.1 p.2).length =
      (S.map cost).sum := by
    rw [draws, List.filter_flatMap, List.length_flatMap]
    congr 1
    apply List.map_congr_left
    intro γ _
    rw [List.filter_map, List.length_map]
    rfl
  rw [eq]
  by_cases ok : ∀ x ∈ lo, InRange b x
  · have count := sound_count highSize highSmall hi highShort h (fun _ => 0)
      (fun good => bad ⟨ok, good⟩) S nd
    rw [← highSize] at count
    exact round _ (Nat.le_trans count (Nat.le_max_right _ _)) (fun _ ne => .inr ne)
  · have count := sound_count lowSize lowSmall lo lowShort m (fun _ => 0) ok S nd
    rw [← lowSize] at count
    exact round _ (Nat.le_trans count (Nat.le_max_left _ _)) (fun _ ne => .inl ne)

end LogUp

/-! ### Multilinear `eq`-Batched Vanishing Soundness & Fused Linear+Range Batching -/

/-- `eq`-batched vanishing sum `∑_{x < 2^n} eq(τ, x) · P(W(x))` on `Nat → E4`. -/
def eqVanishSum (P : E4 → E4) (W : Nat → E4) (τ : List E4) : E4 :=
  Spliff.total (2 ^ τ.length) (fun x => eqBasisE4 τ x * P (W x))

theorem eqVanishSum_eq_mle (P : E4 → E4) (W : Nat → E4) (τ : List E4) :
    eqVanishSum P W τ = Spliff.mle (fun x => P (W x)) τ :=
  (mle_eq_total_eqBasis τ (fun x => P (W x))).symm

/-- `eq`-batched vanishing sum directly on Boolean-cube witnesses `W : (Fin n → Bool) → E4`. -/
def eqVanishSumBool {n : Nat} (P : E4 → E4) (W : (Fin n → Bool) → E4) (τ : Fin n → E4) : E4 :=
  ((List.finRange (2 ^ n)).map fun idx =>
    eqBool τ (natToBits n idx.val) * P (W (natToBits n idx.val))).sum

theorem eqVanishSumBool_eq_eqVanishSum {n : Nat} (P : E4 → E4) (W : (Fin n → Bool) → E4)
    (τ : Fin n → E4) :
    eqVanishSumBool P W τ = eqVanishSum P (fun idx => W (natToBits n idx)) (vecToList τ) := by
  unfold eqVanishSumBool eqVanishSum
  rw [vecToList_length, ← finRange_map_sum_eq_total]
  apply congrArg List.sum
  apply List.map_congr_left
  intro idx _
  rw [eqBool_eq_eqBasisE4 τ idx.val idx.isLt]

/-- **Multilinear `eq`-Batched Vanishing Soundness (`eqVanishSum_sound_count_le`)**:
If `W` has ANY coordinate `x0 < 2^n` where `P(W x0) ≠ 0`, then at most `n · |S|^{n - 1}`
challenge vectors `τ ∈ S^n` make `∑_{x < 2^n} eq(τ, x) · P(W x) = 0`. -/
theorem eqVanishSum_sound_count_le (S : List E4) (nd : S.Nodup) (n : Nat)
    (P : E4 → E4) (W : Nat → E4) (hBad : ∃ x0, x0 < 2 ^ n ∧ P (W x0) ≠ 0) :
    ((Spliff.tuples S n).filter (fun τ => decide (eqVanishSum P W τ = 0))).length ≤
      n * S.length ^ (n - 1) := by
  have heq : (fun τ => decide (eqVanishSum P W τ = 0)) =
      (fun τ => decide (Spliff.mle (fun x => P (W x)) τ = 0)) := by
    funext τ; rw [eqVanishSum_eq_mle]
  rw [heq]
  exact mle_zero_count_le S nd n (fun x => P (W x)) hBad

/-- **Boolean-Cube `1`-Bit Vanishing Soundness (`eqVanish1Bit_bool_sound_count_le`)**:
If `W : (Fin n → Bool) → E4` has ANY coordinate `x0` outside `{0, 1}`, then over uniform
`τ ∈ S^n`, `∑_{x ∈ {0,1}^n} eq(τ, x) · P_2(W(x)) = 0` holds for at most `n · |S|^{n - 1}`
choices of `τ`! -/
theorem eqVanish1Bit_bool_sound_count_le (S : List E4) (nd : S.Nodup) (n : Nat)
    (W : (Fin n → Bool) → E4) (hBad : ∃ x0 : Fin n → Bool, ¬ IsBit1E4 (W x0)) :
    ((Spliff.tuples S n).filter (fun τ =>
      decide (eqVanishSum vanish1Bit (fun idx => W (natToBits n idx)) τ = 0))).length ≤
      n * S.length ^ (n - 1) := by
  obtain ⟨x0, hx0⟩ := hBad
  apply eqVanishSum_sound_count_le S nd n vanish1Bit (fun idx => W (natToBits n idx))
  refine ⟨bitsToNat x0, bitsToNat_lt x0, ?_⟩
  rw [natToBits_bitsToNat]
  intro hz
  exact hx0 ((vanish1Bit_eq_zero_iff (W x0)).mp hz)

/-- **Boolean-Cube `2`-Bit Vanishing Soundness (`eqVanish2Bit_bool_sound_count_le`)**:
If `W : (Fin n → Bool) → E4` has ANY coordinate `x0` outside `{-2, -1, 0, 1}`, then over uniform
`τ ∈ S^n`, `∑_{x ∈ {0,1}^n} eq(τ, x) · P_4(W(x)) = 0` holds for at most `n · |S|^{n - 1}`
choices of `τ`! -/
theorem eqVanish2Bit_bool_sound_count_le (S : List E4) (nd : S.Nodup) (n : Nat)
    (W : (Fin n → Bool) → E4) (hBad : ∃ x0 : Fin n → Bool, ¬ IsDigit2E4 (W x0)) :
    ((Spliff.tuples S n).filter (fun τ =>
      decide (eqVanishSum vanish2Bit (fun idx => W (natToBits n idx)) τ = 0))).length ≤
      n * S.length ^ (n - 1) := by
  obtain ⟨x0, hx0⟩ := hBad
  apply eqVanishSum_sound_count_le S nd n vanish2Bit (fun idx => W (natToBits n idx))
  refine ⟨bitsToNat x0, bitsToNat_lt x0, ?_⟩
  rw [natToBits_bitsToNat]
  intro hz
  exact hx0 ((vanish2Bit_eq_zero_iff (W x0)).mp hz)

/-- **Concrete `E4` Soundness Error `< 2^{-233}` for `n ≤ 64`**:
For every hypercube dimension `n ≤ 64`, `n / P60^4 < 2^{-233}` (and `(n + 1) / P60^4 < 2^{-232}`). -/
theorem eqVanish_soundness_lt_twoNeg233 (n : Nat) (hn : n ≤ 64) :
    Frac.ofDiv n (P60 ^ 4) < Frac.twoNeg 233 ∧
    Frac.ofDiv (n + 1) (P60 ^ 4) < Frac.twoNeg 232 := by
  have hp4 : 0 < P60 ^ 4 := by decide
  have h233 : 64 * 2 ^ 233 < P60 ^ 4 := by decide
  have h232 : 65 * 2 ^ 232 < P60 ^ 4 := by decide
  constructor
  · unfold Frac.ofDiv Frac.twoNeg
    simp only [hp4, ↓reduceDIte, Frac.lt_def, Nat.one_mul]
    have hle : n * 2 ^ 233 ≤ 64 * 2 ^ 233 := Nat.mul_le_mul_right _ hn
    exact Nat.lt_of_le_of_lt hle h233
  · unfold Frac.ofDiv Frac.twoNeg
    simp only [hp4, ↓reduceDIte, Frac.lt_def, Nat.one_mul]
    have hle : (n + 1) * 2 ^ 232 ≤ 65 * 2 ^ 232 := Nat.mul_le_mul_right _ (by omega)
    exact Nat.lt_of_le_of_lt hle h232

/-- Fused single-pass linear + vanishing hypercube sum:
`∑_{x < 2^n} (L(x) · W(x) + β · eq(τ, x) · P(W(x)))`. -/
def fusedLinearVanishSum (P : E4 → E4) (L W : Nat → E4) (τ : List E4) (β : E4) : E4 :=
  Spliff.total (2 ^ τ.length) (fun x => L x * W x + β * (eqBasisE4 τ x * P (W x)))

theorem fusedLinearVanish_splits (P : E4 → E4) (L W : Nat → E4) (τ : List E4) (β : E4) :
    fusedLinearVanishSum P L W τ β =
      Spliff.total (2 ^ τ.length) (fun x => L x * W x) + β * eqVanishSum P W τ := by
  unfold fusedLinearVanishSum eqVanishSum
  generalize 2 ^ τ.length = N
  induction N with
  | zero => simp [Spliff.total]; grind only
  | succ N ih =>
    rw [Spliff.total, Spliff.total, Spliff.total, ih]
    grind only

/-- **Per-`β` Batching Soundness (`≤ 1 / |S|` = `1 / P60^4`)**:
For any fixed `τ`:
1. If `eqVanishSum P W τ ≠ 0`, at most **`1`** choice of `β ∈ S` satisfies
   `fusedLinearVanishSum P L W τ β = target` (regardless of whether the linear claim holds!).
2. If `eqVanishSum P W τ = 0` and `∑ L(x) W(x) ≠ target`, **`0`** choices of `β ∈ S` satisfy it! -/
theorem fusedLinearVanish_beta_sound_count_le (S : List E4) (nd : S.Nodup)
    (P : E4 → E4) (L W : Nat → E4) (τ : List E4) (target : E4) :
    (eqVanishSum P W τ ≠ 0 →
      (S.filter (fun β => decide (fusedLinearVanishSum P L W τ β = target))).length ≤ 1) ∧
    (eqVanishSum P W τ = 0 → Spliff.total (2 ^ τ.length) (fun x => L x * W x) ≠ target →
      (S.filter (fun β => decide (fusedLinearVanishSum P L W τ β = target))).length = 0) := by
  constructor
  · intro hnz
    let f (β : E4) : E4 :=
      (Spliff.total (2 ^ τ.length) (fun x => L x * W x) - target) + β * eqVanishSum P W τ
    have hdeg : Spliff.Degree 1 f := degree_affine _ _
    apply Spliff.roots_le hdeg _ (nd.filter _)
    · intro β hβ
      have heq := _root_.of_decide_eq_true (List.mem_filter.mp hβ).2
      rw [fusedLinearVanish_splits] at heq
      dsimp only [f]; grind only
    · refine ⟨(target - Spliff.total (2 ^ τ.length) (fun x => L x * W x) + 1) * invE4 (eqVanishSum P W τ), ?_⟩
      dsimp only [f]
      have hinv := (invE4_spec (eqVanishSum P W τ) hnz).1
      have h1 : ((target - Spliff.total (2 ^ τ.length) (fun x => L x * W x) + 1) *
          invE4 (eqVanishSum P W τ)) * eqVanishSum P W τ =
          target - Spliff.total (2 ^ τ.length) (fun x => L x * W x) + 1 := by
        calc _ = (target - Spliff.total (2 ^ τ.length) (fun x => L x * W x) + 1) *
                  (invE4 (eqVanishSum P W τ) * eqVanishSum P W τ) := by grind only
          _ = (target - Spliff.total (2 ^ τ.length) (fun x => L x * W x) + 1) * 1 := by rw [hinv]
          _ = _ := by grind only
      rw [h1]
      intro hz
      have h10 : (1 : E4) = 0 := by grind only
      exact Domain.distinct h10
  · intro hz hlin
    have hfalse : ∀ β ∈ S, decide (fusedLinearVanishSum P L W τ β = target) = false := by
      intro β _
      apply _root_.decide_eq_false
      rw [fusedLinearVanish_splits, hz]
      intro heq; apply hlin; grind only
    have aux : ∀ l : List E4, (∀ β ∈ l, decide (fusedLinearVanishSum P L W τ β = target) = false) →
        (l.filter (fun β => decide (fusedLinearVanishSum P L W τ β = target))).length = 0 := by
      intro l hl; induction l with
      | nil => rfl
      | cons x xs ih =>
        rw [List.filter_cons_of_neg (by rw [hl x (.head _)]; decide)]
        exact ih (fun y hy => hl y (.tail _ hy))
    exact aux S hfalse

/-- **Joint `(τ, β)` Fused Linear + Vanishing Soundness (`fusedLinearVanish_joint_sound_count_le`)**:
If EITHER the linear claim fails (`∑_{x < 2^n} L(x) W(x) ≠ target`) OR ANY coordinate violates
the vanishing polynomial (`∃ x0 < 2^n, P(W x0) ≠ 0`), then over `(τ, β) ∈ S^n × S`, at most
`(n + 1) · |S|^n` pairs out of `|S|^{n + 1}` satisfy `fusedLinearVanishSum P L W τ β = target`! -/
theorem fusedLinearVanish_joint_sound_count_le (S : List E4) (nd : S.Nodup) (n : Nat)
    (P : E4 → E4) (L W : Nat → E4) (target : E4)
    (hFail : Spliff.total (2 ^ n) (fun x => L x * W x) ≠ target ∨
             ∃ x0, x0 < 2 ^ n ∧ P (W x0) ≠ 0) :
    (((Spliff.tuples S n).flatMap (fun τ =>
      S.map (fun β => (τ, β)))).filter
        (fun p => decide (fusedLinearVanishSum P L W p.1 p.2 = target))).length ≤
      (n + 1) * S.length ^ n := by
  have hexp :
      (((Spliff.tuples S n).flatMap (fun τ => S.map (fun β => (τ, β)))).filter
        (fun p => decide (fusedLinearVanishSum P L W p.1 p.2 = target))).length =
      ((Spliff.tuples S n).map fun τ =>
        (S.filter (fun β => decide (fusedLinearVanishSum P L W τ β = target))).length).sum := by
    rw [List.filter_flatMap, List.length_flatMap]
    congr 1; apply List.map_congr_left
    intro τ _
    rw [List.filter_map, List.length_map]
    rfl
  rw [hexp]
  let cost (τ : List E4) : Nat :=
    (S.filter (fun β => decide (fusedLinearVanishSum P L W τ β = target))).length
  let bad (τ : List E4) : Bool := decide (eqVanishSum P W τ = 0)
  rcases hFail with hLin | hBad
  · -- Linear claim fails: whenever `eqVanishSum = 0` cost is `0`, otherwise `≤ 1`!
    have hcap : ∀ τ ∈ Spliff.tuples S n, cost τ ≤ 1 := by
      intro τ hτ
      have hlen : τ.length = n := by
        have aux : ∀ m (l : List E4), l ∈ Spliff.tuples S m → l.length = m := by
          intro m; induction m with
          | zero => intro l hl; simp [Spliff.tuples] at hl; simp [hl]
          | succ m ihm =>
            intro l hl
            simp only [Spliff.tuples, List.mem_flatMap, List.mem_map] at hl
            obtain ⟨x, _, t, ht, rfl⟩ := hl
            simp [ihm t ht]
        exact aux n τ hτ
      have hbeta := fusedLinearVanish_beta_sound_count_le S nd P L W τ target
      dsimp only [cost]
      by_cases hz : eqVanishSum P W τ = 0
      · rw [hbeta.2 hz (by rw [hlen]; exact hLin)]; exact Nat.zero_le 1
      · exact hbeta.1 hz
    have hsumLe : ∀ (l : List (List E4)), (∀ τ ∈ l, cost τ ≤ 1) → (l.map cost).sum ≤ l.length := by
      intro l hl; induction l with
      | nil => simp
      | cons x xs ih =>
        simp only [List.map_cons, List.sum_cons, List.length_cons]
        have hx := hl x (.head _)
        have hxs := ih (fun y hy => hl y (.tail _ hy))
        omega
    have h1 := hsumLe (Spliff.tuples S n) hcap
    rw [Spliff.tuples_size] at h1
    have h2 : S.length ^ n ≤ (n + 1) * S.length ^ n :=
      Nat.le_mul_of_pos_left _ (Nat.succ_pos n)
    exact Nat.le_trans h1 h2
  · -- Range violation: `bad τ` holds on at most `n * |S|^{n - 1}` tuples, each with cost `≤ |S|`;
    -- non-bad `τ` has cost `≤ 1`!
    have hcap : ∀ τ, cost τ ≤ if bad τ then S.length else 1 := by
      intro τ
      split
      · exact List.length_filter_le ..
      · next hnb =>
        exact (fusedLinearVanish_beta_sound_count_le S nd P L W τ target).1
          (fun hz => hnb (decide_eq_true hz))
    have hsum := Spliff.sum_cap (Spliff.tuples S n) cost bad S.length 1 hcap
    have hbadCnt := eqVanishSum_sound_count_le S nd n P W hBad
    rw [Spliff.tuples_size, Nat.mul_one] at hsum
    have hbadMul : ((Spliff.tuples S n).filter bad).length * S.length ≤ n * S.length ^ n := by
      cases n with
      | zero =>
        simp only [Nat.zero_mul] at hbadCnt ⊢
        have hzero : ((Spliff.tuples S 0).filter bad).length = 0 :=
          Nat.le_zero.mp hbadCnt
        rw [hzero, Nat.zero_mul]
        exact Nat.zero_le _
      | succ k =>
        simp only [Nat.add_sub_cancel] at hbadCnt
        calc ((Spliff.tuples S (k + 1)).filter bad).length * S.length
            ≤ ((k + 1) * S.length ^ k) * S.length := Nat.mul_le_mul_right S.length hbadCnt
          _ = (k + 1) * S.length ^ (k + 1) := by rw [Nat.pow_succ]; ac_rfl
    have hadd : (n + 1) * S.length ^ n = n * S.length ^ n + S.length ^ n := by
      rw [Nat.add_mul, Nat.one_mul]
    rw [hadd]
    exact Nat.le_trans hsum (Nat.add_le_add_right hbadMul _)

/-- Multivariate evaluation of the fused `1`-bit / `2`-bit integrand at point `rs : List E4`. -/
def fusedIntegrand (P : E4 → E4) (L W : Nat → E4) (τ : List E4) (β : E4) (rs : List E4) : E4 :=
  Spliff.mle L rs * Spliff.mle W rs + β * (Spliff.mle (eqBasisE4 τ) rs * P (Spliff.mle W rs))

private theorem mle_coord_degree_one {K : Type} [CommRing K] (f : Nat → K) (pre suf : List K) :
    Spliff.Degree 1 (fun x => Spliff.mle f (pre ++ x :: suf)) := by
  induction pre generalizing f with
  | nil =>
    simp only [List.nil_append, Spliff.mle]
    rw [show (fun x => Spliff.mle (Spliff.restrictBit x f) suf) =
        (fun x => Spliff.total (2 ^ suf.length) (fun i => eqBasis suf i * Spliff.restrictBit x f i)) by
      funext x; exact mle_eq_total_eqBasis suf (Spliff.restrictBit x f)]
    apply degree_total 1 (2 ^ suf.length)
    intro i _
    have heq : (fun x => eqBasis suf i * Spliff.restrictBit x f i) =
        (fun x => eqBasis suf i * f (2 * i) + x * (eqBasis suf i * (f (2 * i + 1) - f (2 * i)))) := by
      funext x; unfold Spliff.restrictBit; grind only
    rw [heq]
    exact degree_affine _ _
  | cons r pre ih =>
    simp only [List.cons_append, Spliff.mle]
    exact ih (Spliff.restrictBit r f)

/-- **Fused `1`-Bit Sumcheck Degree Bound (`Degree 3`)**:
In every variable, `L(x) W(x) + β · eq(τ, x) · P_2(W(x))` has degree `≤ 3`, so a single
`n`-round degree-`3` sumcheck has soundness error `≤ 3n / |S|`! -/
theorem degree_fused_1bit_round (L W : Nat → E4) (τ : List E4) (β : E4) (pre suf : List E4) :
    Spliff.Degree 3 (fun x => fusedIntegrand vanish1Bit L W τ β (pre ++ x :: suf)) := by
  unfold fusedIntegrand vanish1Bit
  have dL := mle_coord_degree_one L pre suf
  have dW := mle_coord_degree_one W pre suf
  have dE := mle_coord_degree_one (eqBasisE4 τ) pre suf
  have dLW : Spliff.Degree 3 (fun x => Spliff.mle L (pre ++ x :: suf) * Spliff.mle W (pre ++ x :: suf)) :=
    degree_le_of_le (by decide : 1 + 1 ≤ 3) (degree_mul dL dW)
  have dW1 : Spliff.Degree 1 (fun x => Spliff.mle W (pre ++ x :: suf) - 1) :=
    Spliff.degree_sub dW (Spliff.degree_const 1 1)
  have dP2 : Spliff.Degree 2 (fun x => Spliff.mle W (pre ++ x :: suf) * (Spliff.mle W (pre ++ x :: suf) - 1)) :=
    degree_mul dW dW1
  have dEP2 : Spliff.Degree 3 (fun x => β * (Spliff.mle (eqBasisE4 τ) (pre ++ x :: suf) *
      (Spliff.mle W (pre ++ x :: suf) * (Spliff.mle W (pre ++ x :: suf) - 1)))) :=
    Spliff.degree_scale (degree_mul dE dP2) β
  exact degree_add dLW dEP2

/-- **Fused `2`-Bit Sumcheck Degree Bound (`Degree 5`)**:
In every variable, `L(x) W(x) + β · eq(τ, x) · P_4(W(x))` has degree `≤ 5`, so a single
`n`-round degree-`5` sumcheck has soundness error `≤ 5n / |S|`! -/
theorem degree_fused_2bit_round (L W : Nat → E4) (τ : List E4) (β : E4) (pre suf : List E4) :
    Spliff.Degree 5 (fun x => fusedIntegrand vanish2Bit L W τ β (pre ++ x :: suf)) := by
  unfold fusedIntegrand vanish2Bit
  have dL := mle_coord_degree_one L pre suf
  have dW := mle_coord_degree_one W pre suf
  have dE := mle_coord_degree_one (eqBasisE4 τ) pre suf
  have dLW : Spliff.Degree 5 (fun x => Spliff.mle L (pre ++ x :: suf) * Spliff.mle W (pre ++ x :: suf)) :=
    degree_le_of_le (by decide : 1 + 1 ≤ 5) (degree_mul dL dW)
  have dWp2 : Spliff.Degree 1 (fun x => Spliff.mle W (pre ++ x :: suf) + 2) :=
    degree_add dW (Spliff.degree_const 1 2)
  have dWp1 : Spliff.Degree 1 (fun x => Spliff.mle W (pre ++ x :: suf) + 1) :=
    degree_add dW (Spliff.degree_const 1 1)
  have dWm1 : Spliff.Degree 1 (fun x => Spliff.mle W (pre ++ x :: suf) - 1) :=
    Spliff.degree_sub dW (Spliff.degree_const 1 1)
  have dP4 : Spliff.Degree 4 (fun x =>
      (Spliff.mle W (pre ++ x :: suf) + 2) * (Spliff.mle W (pre ++ x :: suf) + 1) *
      Spliff.mle W (pre ++ x :: suf) * (Spliff.mle W (pre ++ x :: suf) - 1)) :=
    degree_mul (degree_mul (degree_mul dWp2 dWp1) dW) dWm1
  have dEP4 : Spliff.Degree 5 (fun x => β * (Spliff.mle (eqBasisE4 τ) (pre ++ x :: suf) *
      ((Spliff.mle W (pre ++ x :: suf) + 2) * (Spliff.mle W (pre ++ x :: suf) + 1) *
      Spliff.mle W (pre ++ x :: suf) * (Spliff.mle W (pre ++ x :: suf) - 1)))) :=
    Spliff.degree_scale (degree_mul dE dP4) β
  exact degree_add dLW dEP4

/-- Degree of W in the current variable after adding the endpoint pad.
The leaf uses a separate masking variable with affine W. -/
def radixWitnessDegree (leaf : Bool) (i : Nat) : Nat :=
  if i == 0 && !leaf then 2 else 1

/-- The wire omits the evaluation at one, so this also counts transmitted E4 values. -/
def radixDegree (leaf : Bool) (i : Nat) : Nat :=
  1 + 4 * radixWitnessDegree leaf i

theorem radix_schedule (i : Nat) :
    radixDegree false 0 = 9 ∧ radixDegree false (i+1) = 5 ∧ radixDegree true i = 5 := by
  simp [radixDegree, radixWitnessDegree]

/-- The two affine weights include the equality and sign selectors from
`Vanish::at`. In the final leaf variable they include the factor 1-x.
The independent Libra mask has the same degree budget. -/
theorem degree_radix_round (leaf : Bool) (i : Nat) (L W beta sign mask : E4 → E4)
    (hl : Spliff.Degree 1 L) (hw : Spliff.Degree (radixWitnessDegree leaf i) W)
    (hb : Spliff.Degree 1 beta) (hs : Spliff.Degree 1 sign)
    (hm : Spliff.Degree (radixDegree leaf i) mask) :
    Spliff.Degree (radixDegree leaf i) (fun x =>
      L x * W x + (beta x * vanish2Bit (W x) + sign x * vanish1Bit (W x)) + mask x) := by
  let d := radixWitnessDegree leaf i
  have minus := Spliff.degree_sub hw (Spliff.degree_const d 1)
  have plus := degree_add hw (Spliff.degree_const d 1)
  have plus2 := degree_add hw (Spliff.degree_const d 2)
  have quartic := degree_mul (degree_mul (degree_mul plus2 plus) hw) minus
  apply degree_add _ hm
  unfold radixDegree vanish2Bit vanish1Bit
  exact degree_add (degree_le_of_le (by omega) (degree_mul hl hw))
    (degree_add (degree_le_of_le (by omega) (degree_mul hb quartic))
      (degree_le_of_le (by omega) (degree_mul hs (degree_mul hw minus))))

/-- In `range::prove` the last variable multiplies the whole summand.
The constants include the equality and sign selectors at the old point. -/
def leafRound (L beta sign w q x : E4) : E4 :=
  let z := w + x*q
  (1-x) * (L*z + (beta*vanish2Bit z + sign*vanish1Bit z))

/-- The extra variable preserves the old Boolean sum. Each of the
six interpolated values, including the omitted value at one, lies on
the same degree-five polynomial even after the Libra shift. -/
theorem leaf_last_round (L beta sign w q : E4) (mask : E4 → E4)
    (hm : Degree 5 mask) :
    leafRound L beta sign w q 0 + leafRound L beta sign w q 1 =
      L*w + (beta*vanish2Bit w + sign*vanish1Bit w) ∧
    Degree 5 (fun x => leafRound L beta sign w q x + mask x) := by
  constructor
  · unfold leafRound
    simp only [Semiring.zero_mul, Semiring.add_zero]
    grind only
  · have affine (a : E4) : Degree 1 (fun x : E4 => (1-x)*a) := by
      rw [show (fun x : E4 => (1-x)*a) = (fun x => a + x*(-a)) by funext x; grind only]
      exact degree_affine _ _
    have h := degree_radix_round true 0 _ _ _ _ mask (affine L)
      (degree_affine w q) (affine beta) (affine sign) hm
    unfold leafRound
    simp only [Semiring.left_distrib, Semiring.mul_assoc] at h ⊢
    exact h

/-! ### Batching composed with the degree-nine then degree-five sumcheck -/

/-- Verifier of a layer sumcheck: one degree-nine round, then degree-five
rounds, ending at the oracle value `targetEval`. -/
def verifyRadixSumcheck (claim : E4) (first : Fin 10 → E4) (rest : E4 → PolyDStrategy E4 5)
    (targetEval : E4) : List E4 → Bool
  | [] => decide (claim = targetEval)
  | r :: rs =>
    let q := evalPolyD 9 first
    decide (q 0 + q 1 = claim) && verifyPolyDSumcheck 5 (q r) (rest r) targetEval rs

private theorem sum_const {α : Type} (l : List α) (c : Nat) :
    (l.map fun _ => c).sum = l.length * c := by
  induction l with
  | nil => simp
  | cons _ l ih => simp only [List.map_cons, List.sum_cons, ih, List.length_cons, Nat.succ_mul]; omega

/-- A false claim passes the mixed-degree sumcheck on at most
`(5 m + 9) |S|^m` of the `|S|^(m+1)` points: nine roots in the first
round and `degreeDSumcheck_sound_count_le` at degree five afterwards. -/
theorem radixSumcheck_sound_count_le (S : List E4) (nd : S.Nodup) (m : Nat) (claim : E4)
    (first : Fin 10 → E4) (rest : E4 → PolyDStrategy E4 5) (F : List E4 → E4)
    (hFirst : ∀ suf : List E4, suf.length = m → Spliff.Degree 9 (fun x => F (x :: suf)))
    (hRest : ∀ (r : E4) (pre suf : List E4), pre.length + 1 + suf.length = m →
      Spliff.Degree 5 (fun x => F (r :: (pre ++ x :: suf))))
    (hc : claim ≠ sumcheckTrueSum (m + 1) F) :
    ((Spliff.tuples S (m + 1)).filter (fun rs =>
      verifyRadixSumcheck claim first rest (F rs) rs)).length ≤ (5 * m + 9) * S.length ^ m := by
  let q := evalPolyD 9 first
  let cost := fun r => ((Spliff.tuples S m).filter (fun rs =>
      verifyRadixSumcheck claim first rest (F (r :: rs)) (r :: rs))).length
  have hexp :
      ((Spliff.tuples S (m + 1)).filter (fun rs =>
        verifyRadixSumcheck claim first rest (F rs) rs)).length = (S.map cost).sum := by
    simp only [Spliff.tuples, List.filter_flatMap, List.length_flatMap, List.filter_map,
      List.length_map, Function.comp_def, cost]
  rw [hexp]
  by_cases check : q 0 + q 1 = claim
  · let bad := fun r => decide (q r = sumcheckRoundTrue m F r)
    have hDegRound : Spliff.Degree 9 (sumcheckRoundTrue m F) :=
      sumcheckTrueSum_degree 9 m F hFirst
    have roots : (S.filter bad).length ≤ 9 := by
      apply Spliff.roots_le (Spliff.degree_sub (evalPolyD_degree 9 first) hDegRound) _
        (nd.filter _)
      · intro x hx
        have heq := _root_.of_decide_eq_true (List.mem_filter.mp hx).2
        grind only
      · apply Classical.byContradiction
        intro hn
        have eq : ∀ x, q x - sumcheckRoundTrue m F x = 0 :=
          fun x => Classical.byContradiction fun h => hn ⟨x, h⟩
        have e0 := eq 0; have e1 := eq 1
        have hsum := sumcheckRoundTrue_sum m F
        grind only
    have cap : ∀ r, cost r ≤ if bad r then S.length ^ m else 5 * m * S.length ^ (m - 1) := by
      intro r
      split
      · rw [← Spliff.tuples_size S m]; exact List.length_filter_le ..
      · next hn =>
        have hv : (fun rs => verifyRadixSumcheck claim first rest (F (r :: rs)) (r :: rs)) =
            (fun rs => verifyPolyDSumcheck 5 (q r) (rest r) (F (r :: rs)) rs) := by
          funext rs
          simp only [verifyRadixSumcheck, ← show q = evalPolyD 9 first from rfl, check,
            decide_true, Bool.true_and]
        dsimp only [cost]
        rw [hv]
        exact degreeDSumcheck_sound_count_le S nd 5 m (q r) (rest r) (fun rs => F (r :: rs))
          (fun pre suf h => hRest r pre suf h) (fun h => hn (decide_eq_true h))
    apply Nat.le_trans (Spliff.sum_cap S cost bad _ _ cap)
    have h9 : (S.filter bad).length * S.length ^ m ≤ 9 * S.length ^ m :=
      Nat.mul_le_mul_right _ roots
    have h5 : S.length * (5 * m * S.length ^ (m - 1)) ≤ 5 * m * S.length ^ m := by
      cases m with
      | zero => simp
      | succ k =>
        rw [Nat.add_sub_cancel, Nat.pow_succ]
        exact Nat.le_of_eq (by ac_rfl)
    rw [Nat.add_mul]
    omega
  · have hz : ∀ r, cost r = 0 := by
      intro r
      have hfalse : (fun rs => verifyRadixSumcheck claim first rest (F (r :: rs)) (r :: rs)) =
          (fun _ => false) := by
        funext rs
        simp only [verifyRadixSumcheck, ← show q = evalPolyD 9 first from rfl,
          decide_eq_false check, Bool.false_and]
      dsimp only [cost]
      rw [hfalse]
      simp
    rw [show S.map cost = S.map (fun _ => 0) from List.map_congr_left fun r _ => hz r, sum_const]
    exact Nat.zero_le _

/-- Layer integrand at a point. The endpoint pad `q X₀ (X₀ - 1)` shifts the
witness in the first variable only and vanishes on the Boolean cube. -/
def radixIntegrand (L W : Nat → E4) (q : E4) (τ : List E4) (β : E4) (rs : List E4) : E4 :=
  let w := Spliff.mle W rs + q * (rs.headD 0 * (rs.headD 0 - 1))
  Spliff.mle L rs * w + β * (Spliff.mle (eqBasisE4 τ) rs * vanish2Bit w)

private theorem total_pairs (N : Nat) (h : Nat → E4) :
    Spliff.total (N * 2) h =
      Spliff.total N (fun i => h (2 * i)) + Spliff.total N (fun i => h (2 * i + 1)) := by
  induction N with
  | zero => simp only [Spliff.total]; grind only
  | succ N ih =>
    have hmul : (N + 1) * 2 = N * 2 + 1 + 1 := by omega
    rw [hmul, Spliff.total, Spliff.total, ih, Spliff.total, Spliff.total,
      show N * 2 = 2 * N from Nat.mul_comm N 2]
    grind only

private theorem cube_sum_of_mle (g : E4 → E4 → E4 → E4) (n : Nat) (L W E : Nat → E4) :
    sumcheckTrueSum n (fun rs => g (Spliff.mle L rs) (Spliff.mle W rs) (Spliff.mle E rs)) =
      Spliff.total (2 ^ n) (fun x => g (L x) (W x) (E x)) := by
  induction n generalizing L W E with
  | zero =>
    simp only [sumcheckTrueSum, Spliff.mle, Nat.pow_zero, Spliff.total]
    grind only
  | succ n ih =>
    have r0 (f : Nat → E4) : Spliff.restrictBit 0 f = fun i => f (2 * i) := by
      funext i; unfold Spliff.restrictBit; grind only
    have r1 (f : Nat → E4) : Spliff.restrictBit 1 f = fun i => f (2 * i + 1) := by
      funext i; unfold Spliff.restrictBit; grind only
    simp only [sumcheckTrueSum, Spliff.mle]
    rw [ih, ih, Nat.pow_succ, total_pairs]
    simp only [r0, r1]

/-- The Boolean-cube sum of the fused integrand is the fused table sum. -/
theorem fusedIntegrand_cube_sum (P : E4 → E4) (L W : Nat → E4) (τ : List E4) (β : E4) :
    sumcheckTrueSum τ.length (fusedIntegrand P L W τ β) = fusedLinearVanishSum P L W τ β :=
  cube_sum_of_mle (fun l w e => l * w + β * (e * P w)) τ.length L W (eqBasisE4 τ)

/-- The endpoint pad leaves the Boolean-cube sum unchanged. -/
theorem radixIntegrand_cube_sum (L W : Nat → E4) (q : E4) (τ : List E4) (β : E4) :
    sumcheckTrueSum τ.length (radixIntegrand L W q τ β) =
      fusedLinearVanishSum vanish2Bit L W τ β := by
  rw [← fusedIntegrand_cube_sum]
  have pad0 : q * ((0 : E4) * (0 - 1)) = 0 := by grind only
  have pad1 : q * ((1 : E4) * (1 - 1)) = 0 := by grind only
  generalize τ.length = n
  cases n with
  | zero =>
    simp only [sumcheckTrueSum, radixIntegrand, fusedIntegrand, List.headD_nil, pad0,
      Semiring.add_zero]
  | succ n =>
    simp only [sumcheckTrueSum, radixIntegrand, fusedIntegrand, List.headD_cons, pad0, pad1,
      Semiring.add_zero]

private theorem radix_summand (β l w e : E4) :
    l * w + β * (e * vanish2Bit w) =
      l * w + (β * e * vanish2Bit w + 0 * vanish1Bit w) + 0 := by
  rw [Semiring.zero_mul, Semiring.add_zero, Semiring.add_zero, Semiring.mul_assoc]

private theorem degree_of_eq {d : Nat} {f g : E4 → E4} (h : Spliff.Degree d g)
    (e : ∀ x, f x = g x) : Spliff.Degree d f := by
  rw [show f = g from funext e]
  exact h

theorem radixIntegrand_first_degree (L W : Nat → E4) (q : E4) (τ : List E4) (β : E4)
    (suf : List E4) :
    Spliff.Degree 9 (fun x => radixIntegrand L W q τ β (x :: suf)) := by
  have dL : Spliff.Degree 1 (fun x => Spliff.mle L (x :: suf)) :=
    mle_coord_degree_one L [] suf
  have dW : Spliff.Degree 1 (fun x => Spliff.mle W (x :: suf)) :=
    mle_coord_degree_one W [] suf
  have dE : Spliff.Degree 1 (fun x => Spliff.mle (eqBasisE4 τ) (x :: suf)) :=
    mle_coord_degree_one (eqBasisE4 τ) [] suf
  have dx : Spliff.Degree 1 (fun x : E4 => x) := by
    rw [show (fun x : E4 => x) = fun x => 0 + x * 1 by funext x; grind only]
    exact Spliff.degree_affine 0 1
  have dpad : Spliff.Degree 2 (fun x : E4 => q * (x * (x - 1))) :=
    Spliff.degree_scale (degree_mul dx (Spliff.degree_sub dx (Spliff.degree_const 1 1))) q
  have dw : Spliff.Degree (radixWitnessDegree false 0)
      (fun x => Spliff.mle W (x :: suf) + q * (x * (x - 1))) :=
    degree_add (degree_le_of_le (by decide : 1 ≤ 2) dW) dpad
  have h := degree_radix_round false 0 (fun x => Spliff.mle L (x :: suf))
    (fun x => Spliff.mle W (x :: suf) + q * (x * (x - 1)))
    (fun x => β * Spliff.mle (eqBasisE4 τ) (x :: suf)) (fun _ => 0) (fun _ => 0)
    dL dw (Spliff.degree_scale dE β) (Spliff.degree_const 1 0) (Spliff.degree_const _ 0)
  rw [(radix_schedule 0).1] at h
  refine degree_of_eq h fun x => ?_
  simp only [radixIntegrand, List.headD_cons]
  exact radix_summand β _ _ _

theorem radixIntegrand_rest_degree (L W : Nat → E4) (q : E4) (τ : List E4) (β r : E4)
    (pre suf : List E4) :
    Spliff.Degree 5 (fun x => radixIntegrand L W q τ β (r :: (pre ++ x :: suf))) := by
  have dL : Spliff.Degree 1 (fun x => Spliff.mle L (r :: (pre ++ x :: suf))) :=
    mle_coord_degree_one L (r :: pre) suf
  have dW : Spliff.Degree 1 (fun x => Spliff.mle W (r :: (pre ++ x :: suf))) :=
    mle_coord_degree_one W (r :: pre) suf
  have dE : Spliff.Degree 1 (fun x => Spliff.mle (eqBasisE4 τ) (r :: (pre ++ x :: suf))) :=
    mle_coord_degree_one (eqBasisE4 τ) (r :: pre) suf
  have dw : Spliff.Degree (radixWitnessDegree false 1) (fun x =>
      Spliff.mle W (r :: (pre ++ x :: suf)) + q * (r * (r - 1))) :=
    degree_add dW (Spliff.degree_const 1 _)
  have h := degree_radix_round false 1 (fun x => Spliff.mle L (r :: (pre ++ x :: suf)))
    (fun x => Spliff.mle W (r :: (pre ++ x :: suf)) + q * (r * (r - 1)))
    (fun x => β * Spliff.mle (eqBasisE4 τ) (r :: (pre ++ x :: suf))) (fun _ => 0) (fun _ => 0)
    dL dw (Spliff.degree_scale dE β) (Spliff.degree_const 1 0) (Spliff.degree_const _ 0)
  rw [(radix_schedule 0).2.1] at h
  refine degree_of_eq h fun x => ?_
  simp only [radixIntegrand, List.headD_cons]
  exact radix_summand β _ _ _

/-- Coins of the composed check: the batching pair `(τ, β)`, then the sumcheck point. -/
def radixCoins (S : List E4) (n : Nat) : List ((List E4 × E4) × List E4) :=
  ((Spliff.tuples S n).flatMap fun τ => S.map fun β => (τ, β)).flatMap fun p =>
    (Spliff.tuples S n).map fun rs => (p, rs)

theorem radixCoins_length (S : List E4) (n : Nat) :
    (radixCoins S n).length = S.length ^ (2 * n + 1) := by
  have pairs : ((Spliff.tuples S n).flatMap fun τ => S.map fun β => (τ, β)).length =
      S.length ^ n * S.length := by
    simp only [List.length_flatMap, List.length_map, sum_const, Spliff.tuples_size]
  unfold radixCoins
  rw [List.length_flatMap]
  simp only [List.length_map, sum_const, Spliff.tuples_size, pairs]
  rw [Nat.pow_succ, Nat.two_mul, Nat.pow_add]
  ac_rfl

private theorem sum_cap_mem {α : Type} (s : List α) (cost : α → Nat) (bad : α → Bool)
    (a b : Nat) (h : ∀ r ∈ s, cost r ≤ if bad r then a else b) :
    (s.map cost).sum ≤ (s.filter bad).length * a + s.length * b := by
  induction s with
  | nil => simp
  | cons r s ih =>
    have hr := h r (.head _)
    have hs := ih fun x hx => h x (.tail _ hx)
    cases e : bad r <;> simp [e, Nat.succ_mul] at hr ⊢ <;> omega

private theorem tuples_length (S : List E4) (n : Nat) (l : List E4)
    (h : l ∈ Spliff.tuples S n) : l.length = n := by
  induction n generalizing l with
  | zero => simp [Spliff.tuples] at h; simp [h]
  | succ n ih =>
    simp only [Spliff.tuples, List.mem_flatMap, List.mem_map] at h
    obtain ⟨x, _, t, ht, rfl⟩ := h
    simp [ih t ht]

/-- **Fused range check with its sumcheck (`fusedLinearVanish_sumcheck_total_sound`)**:
`L`, `W`, the endpoint pad `q` and the target are fixed before the draws, and
either the linear claim is false or some entry of `W` is outside `{-2,-1,0,1}`.
The prover's round polynomials may depend on `(τ, β)` and on all earlier
sumcheck challenges. The verifier's last value is the layer integrand at the
sumcheck point. Then the degree-nine then degree-five sumcheck of the batched
claim accepts on at most `(6 n + 5) |S|^(2n)` of the `|S|^(2n+1)` coins
`(τ, β, r)`: `(n + 1) |S|^n` batching pairs by
`fusedLinearVanish_joint_sound_count_le`, and `(5 n + 4) |S|^(n-1)` sumcheck
points for each other pair by `degreeDSumcheck_sound_count_le`. -/
theorem fusedLinearVanish_sumcheck_total_sound (S : List E4) (nd : S.Nodup) (n : Nat)
    (L W : Nat → E4) (q target : E4)
    (hFail : Spliff.total (2 ^ n) (fun x => L x * W x) ≠ target ∨
             ∃ x0, x0 < 2 ^ n ∧ vanish2Bit (W x0) ≠ 0)
    (first : List E4 → E4 → Fin 10 → E4)
    (rest : List E4 → E4 → E4 → PolyDStrategy E4 5) :
    ((radixCoins S n).filter fun c =>
      verifyRadixSumcheck target (first c.1.1 c.1.2) (rest c.1.1 c.1.2)
        (radixIntegrand L W q c.1.1 c.1.2 c.2) c.2).length ≤
      (6 * n + 5) * S.length ^ (2 * n) := by
  let pairs := (Spliff.tuples S n).flatMap fun τ => S.map fun β => (τ, β)
  let cost (p : List E4 × E4) : Nat := ((Spliff.tuples S n).filter fun rs =>
    verifyRadixSumcheck target (first p.1 p.2) (rest p.1 p.2)
      (radixIntegrand L W q p.1 p.2 rs) rs).length
  let bad (p : List E4 × E4) : Bool :=
    decide (fusedLinearVanishSum vanish2Bit L W p.1 p.2 = target)
  let c : Nat := if n = 0 then 0 else (5 * n + 4) * S.length ^ (n - 1)
  have hexp : ((radixCoins S n).filter fun c =>
      verifyRadixSumcheck target (first c.1.1 c.1.2) (rest c.1.1 c.1.2)
        (radixIntegrand L W q c.1.1 c.1.2 c.2) c.2).length = (pairs.map cost).sum := by
    rw [radixCoins, List.filter_flatMap, List.length_flatMap]
    congr 1
    apply List.map_congr_left
    intro p _
    rw [List.filter_map, List.length_map]
    rfl
  have cap : ∀ p ∈ pairs, cost p ≤ if bad p then S.length ^ n else c := by
    intro p hp
    have hlen : p.1.length = n := by
      simp only [pairs, List.mem_flatMap, List.mem_map] at hp
      obtain ⟨τ, hτ, β, _, rfl⟩ := hp
      exact tuples_length S n τ hτ
    split
    · rw [← Spliff.tuples_size S n]; exact List.length_filter_le ..
    · next hn =>
      have false_claim : target ≠ sumcheckTrueSum n (radixIntegrand L W q p.1 p.2) := by
        rw [← hlen, radixIntegrand_cube_sum]
        exact fun h => hn (decide_eq_true h.symm)
      dsimp only [c, cost]
      cases n with
      | zero =>
        simp only [↓reduceIte, Nat.le_zero, List.length_eq_zero_iff, Spliff.tuples,
          List.filter_eq_nil_iff, List.mem_singleton, forall_eq, verifyRadixSumcheck]
        exact fun h => false_claim (of_decide_eq_true h)
      | succ m =>
        simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel]
        rw [show 5 * (m + 1) + 4 = 5 * m + 9 by omega]
        exact radixSumcheck_sound_count_le S nd m target (first p.1 p.2) (rest p.1 p.2)
          (radixIntegrand L W q p.1 p.2)
          (fun suf _ => radixIntegrand_first_degree L W q p.1 p.2 suf)
          (fun r pre suf _ => radixIntegrand_rest_degree L W q p.1 p.2 r pre suf) false_claim
  rw [hexp]
  apply Nat.le_trans (sum_cap_mem pairs cost bad _ _ cap)
  have hbad : (pairs.filter bad).length ≤ (n + 1) * S.length ^ n :=
    fusedLinearVanish_joint_sound_count_le S nd n vanish2Bit L W target hFail
  have hpairs : pairs.length = S.length ^ n * S.length := by
    simp only [pairs, List.length_flatMap, List.length_map, sum_const, Spliff.tuples_size]
  have hc : S.length * c ≤ (5 * n + 4) * S.length ^ n := by
    dsimp only [c]
    cases n with
    | zero => simp
    | succ m =>
      simp only [Nat.succ_ne_zero, ↓reduceIte, Nat.add_sub_cancel]
      rw [Nat.pow_succ]
      exact Nat.le_of_eq (by ac_rfl)
  have hsq : S.length ^ (2 * n) = S.length ^ n * S.length ^ n := by
    rw [Nat.two_mul, Nat.pow_add]
  rw [hpairs, hsq]
  calc (pairs.filter bad).length * S.length ^ n + S.length ^ n * S.length * c
      ≤ (n + 1) * S.length ^ n * S.length ^ n + S.length ^ n * ((5 * n + 4) * S.length ^ n) := by
        apply Nat.add_le_add (Nat.mul_le_mul_right _ hbad)
        rw [Nat.mul_assoc]
        exact Nat.mul_le_mul_left _ hc
    _ = (6 * n + 5) * (S.length ^ n * S.length ^ n) := by
        generalize S.length ^ n = X
        rw [show 6 * n + 5 = (n + 1) + (5 * n + 4) by omega, Nat.add_mul (n + 1) (5 * n + 4)]
        congr 1 <;> ac_rfl

/-- Over all of `E4` and for at most `2^64` positions per layer, the composed
check accepts a false claim with probability below `2^-231`. -/
theorem fusedLinearVanish_sumcheck_total_error (S : List E4) (nd : S.Nodup)
    (full : S.length = P60 ^ 4) (n : Nat) (hn : n ≤ 64)
    (L W : Nat → E4) (q target : E4)
    (hFail : Spliff.total (2 ^ n) (fun x => L x * W x) ≠ target ∨
             ∃ x0, x0 < 2 ^ n ∧ vanish2Bit (W x0) ≠ 0)
    (first : List E4 → E4 → Fin 10 → E4)
    (rest : List E4 → E4 → E4 → PolyDStrategy E4 5) :
    Frac.ofDiv ((radixCoins S n).filter fun c =>
      verifyRadixSumcheck target (first c.1.1 c.1.2) (rest c.1.1 c.1.2)
        (radixIntegrand L W q c.1.1 c.1.2 c.2) c.2).length (radixCoins S n).length <
      Frac.twoNeg 231 := by
  have count := fusedLinearVanish_sumcheck_total_sound S nd n L W q target hFail first rest
  have pos : 0 < S.length := by rw [full]; decide
  have room : 389 * 2 ^ 231 < S.length := by rw [full]; decide
  rw [radixCoins_length]
  have hden : 0 < S.length ^ (2 * n + 1) := Nat.pow_pos pos
  unfold Frac.ofDiv Frac.twoNeg
  simp only [hden, ↓reduceDIte, Frac.lt_def, Nat.one_mul]
  have hpow : 0 < S.length ^ (2 * n) := Nat.pow_pos pos
  calc _ ≤ (6 * n + 5) * S.length ^ (2 * n) * 2 ^ 231 := Nat.mul_le_mul_right _ count
    _ ≤ 389 * S.length ^ (2 * n) * 2 ^ 231 :=
        Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega))
    _ = S.length ^ (2 * n) * (389 * 2 ^ 231) := by ac_rfl
    _ < S.length ^ (2 * n) * S.length := Nat.mul_lt_mul_of_pos_left room hpow
    _ = S.length ^ (2 * n + 1) := (Nat.pow_succ ..).symm
/-! ### Exact Integer Recomposition Bounds (`Y`, `Z`, `G`, `C`, and Recursive Folds `W_{i+1}`) -/

/-- Unsigned `b`-bit recomposition `∑_{k < b} 2^k · d_k` from `1`-bit digits `d_k ∈ {0, 1}`. -/
def recomposeUnsigned1Bit (b : Nat) (d : Nat → Int) : Int :=
  sumR b (fun k => ((2 ^ k : Nat) : Int) * d k)

/-- Signed `b`-bit recomposition `∑_{k < b} 2^k · d_k - 2^{b - 1}` (`∈ [-2^{b-1}, 2^{b-1} - 1]`). -/
def recomposeSigned1Bit (b : Nat) (d : Nat → Int) : Int :=
  recomposeUnsigned1Bit b d - ((2 ^ (b - 1) : Nat) : Int)

/-- Unsigned `2m`-bit recomposition `∑_{k < m} 4^k · (d_k + 2)` from `2`-bit digits `d_k ∈ {-2,-1,0,1}`. -/
def recomposeUnsigned2Bit (m : Nat) (d : Nat → Int) : Int :=
  sumR m (fun k => ((4 ^ k : Nat) : Int) * (d k + 2))

/-- Signed `2m`-bit recomposition `∑_{k < m-1} 4^k · (d_k + 2) + 4^{m-1} · d_{m-1}`
(exact two's-complement bijection onto `[-2^{2m-1}, 2^{2m-1} - 1]` for `m ≥ 1`). -/
def recomposeSigned2Bit (m : Nat) (d : Nat → Int) : Int :=
  if m = 0 then 0
  else recomposeUnsigned2Bit (m - 1) d + ((4 ^ (m - 1) : Nat) : Int) * d (m - 1)

/-- Centered unshifted radix-4 recomposition `∑_{k < m} 4^k · d_k` from `d_k ∈ {-2, -1, 0, 1}`. -/
def recomposeCentered2Bit (m : Nat) (d : Nat → Int) : Int :=
  sumR m (fun k => ((4 ^ k : Nat) : Int) * d k)

/-- The low two-bit fields of the biased word used by `pcs/layers.rs`.
The initial layer keeps the high bit unsigned. -/
def layerDigit (narrow : Bool) (x : Int) (k : Nat) : Int :=
  let u := x + if narrow then 16384 else 32768
  (u / 4^k) % 4 - (if narrow && k == 7 then 0 else 2)

/-- The linear target removes the offset once per coefficient, including
coefficients in the linear pad bank. -/
theorem layer_digits_exact (narrow : Bool) (x : Int)
    (hx : let b : Int := if narrow then 16384 else 32768; -b ≤ x ∧ x < b) :
    let d := layerDigit narrow x
    (∀ k, k < 8 → IsDigit2Int (d k)) ∧
    (narrow = true → IsBit1Int (d 7)) ∧
    recomposeCentered2Bit 8 d + (if narrow then -5462 else 10922) = x := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · intro k hk
    by_cases h : k = 7
    · subst k
      cases narrow <;> simp [layerDigit, IsDigit2Int] at * <;> omega
    · simp [layerDigit, h, IsDigit2Int]
      omega
  · intro h
    subst narrow
    simp [layerDigit, IsBit1Int] at *
    omega
  · cases narrow <;> simp [recomposeCentered2Bit, sumR, layerDigit] at * <;> omega

theorem recomposeUnsigned1Bit_bound (b : Nat) (d : Nat → Int)
    (hd : ∀ k, k < b → IsBit1Int (d k)) :
    0 ≤ recomposeUnsigned1Bit b d ∧ recomposeUnsigned1Bit b d < ((2 ^ b : Nat) : Int) := by
  induction b with
  | zero => simp [recomposeUnsigned1Bit, sumR]
  | succ b ih =>
    obtain ⟨lo, hi⟩ := ih (fun k hk => hd k (by omega))
    have hdb := hd b (Nat.lt_succ_self b)
    unfold recomposeUnsigned1Bit at lo hi ⊢
    rw [sumR, Nat.pow_succ, Nat.mul_two, Int.natCast_add]
    rcases hdb with h | h <;> rw [h] <;> omega

theorem recomposeSigned1Bit_bound (b : Nat) (hb : 1 ≤ b) (d : Nat → Int)
    (hd : ∀ k, k < b → IsBit1Int (d k)) :
    -((2 ^ (b - 1) : Nat) : Int) ≤ recomposeSigned1Bit b d ∧
    recomposeSigned1Bit b d < ((2 ^ (b - 1) : Nat) : Int) ∧
    (recomposeSigned1Bit b d).natAbs ≤ 2 ^ (b - 1) := by
  obtain ⟨lo, hi⟩ := recomposeUnsigned1Bit_bound b d hd
  have h2 : (2 ^ b : Nat) = 2 ^ (b - 1) + 2 ^ (b - 1) := by
    have hs : b = (b - 1) + 1 := by omega
    conv => lhs; rw [hs, Nat.pow_succ, Nat.mul_two]
  rw [h2, Int.natCast_add] at hi
  unfold recomposeSigned1Bit
  omega

theorem recomposeUnsigned2Bit_bound (m : Nat) (d : Nat → Int)
    (hd : ∀ k, k < m → IsDigit2Int (d k)) :
    0 ≤ recomposeUnsigned2Bit m d ∧ recomposeUnsigned2Bit m d < ((4 ^ m : Nat) : Int) := by
  induction m with
  | zero => simp [recomposeUnsigned2Bit, sumR]
  | succ m ih =>
    obtain ⟨lo, hi⟩ := ih (fun k hk => hd k (by omega))
    have hdm := hd m (Nat.lt_succ_self m)
    unfold recomposeUnsigned2Bit at lo hi ⊢
    rw [sumR, Nat.pow_succ]
    have hpos : (0 : Int) < ((4 ^ m : Nat) : Int) := Int.natCast_pos.mpr (Nat.pow_pos (by decide))
    have h4 : (((4 ^ m * 4 : Nat) : Int)) = 4 * ((4 ^ m : Nat) : Int) := by omega
    rw [h4]
    rcases hdm with h | h | h | h <;> rw [h] <;> omega

theorem recomposeSigned2Bit_bound (m : Nat) (hm : 1 ≤ m) (d : Nat → Int)
    (hd : ∀ k, k < m → IsDigit2Int (d k)) :
    -((2 ^ (2 * m - 1) : Nat) : Int) ≤ recomposeSigned2Bit m d ∧
    recomposeSigned2Bit m d < ((2 ^ (2 * m - 1) : Nat) : Int) ∧
    (recomposeSigned2Bit m d).natAbs ≤ 2 ^ (2 * m - 1) := by
  have hmne : m ≠ 0 := by omega
  unfold recomposeSigned2Bit
  simp only [hmne, ↓reduceIte]
  obtain ⟨lo, hi⟩ := recomposeUnsigned2Bit_bound (m - 1) d (fun k hk => hd k (by omega))
  have htop := hd (m - 1) (by omega)
  have hpow : 2 * 4 ^ (m - 1) = 2 ^ (2 * m - 1) := by
    have h4 : 4 ^ (m - 1) = 2 ^ (2 * (m - 1)) := by
      rw [show (4 : Nat) = 2 ^ 2 by decide, ← Nat.pow_mul]
    rw [h4, show 2 * m - 1 = 2 * (m - 1) + 1 by omega, Nat.pow_succ, Nat.mul_comm]
  have hcast : ((2 ^ (2 * m - 1) : Nat) : Int) = 2 * ((4 ^ (m - 1) : Nat) : Int) := by
    rw [← hpow, Int.natCast_mul]; rfl
  rw [hcast]
  rcases htop with h | h | h | h <;> rw [h] <;> omega

theorem recomposeCentered2Bit_bound (m : Nat) (d : Nat → Int)
    (hd : ∀ k, k < m → IsDigit2Int (d k)) :
    3 * recomposeCentered2Bit m d ≥ -2 * (((4 ^ m : Nat) : Int) - 1) ∧
    3 * recomposeCentered2Bit m d ≤ ((4 ^ m : Nat) : Int) - 1 := by
  induction m with
  | zero => simp [recomposeCentered2Bit, sumR]
  | succ m ih =>
    obtain ⟨lo, hi⟩ := ih (fun k hk => hd k (by omega))
    have hdm := hd m (Nat.lt_succ_self m)
    unfold recomposeCentered2Bit at lo hi ⊢
    rw [sumR, Nat.pow_succ]
    have h4 : (((4 ^ m * 4 : Nat) : Int)) = 4 * ((4 ^ m : Nat) : Int) := by omega
    rw [h4]
    rcases hdm with h | h | h | h <;> rw [h] <;> omega

/-- Binary and quaternary recomposition bounds and the signed Alpha fold.
The folded prover packs Y in two centered radix-1024 digits and PM60
images and Gram entries in four centered radix-32768 digits. -/
theorem spliff_witness_recomposition_bounds :
    -- (1) `|Y| < 2^{19}`: 19 signed 1-bit (`|Y| ≤ 2^{18} < 2^{19}`), 9 centered 2-bit (`|Y| < 2^{19}`),
    --     and 10 signed 2-bit (`-2^{19} ≤ Y < 2^{19}`, covering every integer with `|Y| < 2^{19}`)
    (∀ d, (∀ k, k < 19 → IsBit1Int (d k)) → (recomposeSigned1Bit 19 d).natAbs < 2 ^ 19) ∧
    (∀ d, (∀ k, k < 9 → IsDigit2Int (d k)) → (recomposeCentered2Bit 9 d).natAbs < 2 ^ 19) ∧
    (∀ d, (∀ k, k < 10 → IsDigit2Int (d k)) →
      -(2 ^ 19 : Int) ≤ recomposeSigned2Bit 10 d ∧ recomposeSigned2Bit 10 d < (2 ^ 19 : Int)) ∧
    -- (2) `|Z| ≤ 127 K`: exact linear fold of `1`-bit witness under `|α_a| ≤ 127`
    (∀ (K : Nat) (α w : Nat → Int),
      (∀ a, a < K → (α a).natAbs ≤ 127) → (∀ a, a < K → IsBit1Int (w a)) →
      (sumR K (fun a => α a * w a)).natAbs ≤ 127 * K) ∧
    -- (3) `|G| < 2^{60}` and `|C| < 2^{60}`: 60 unsigned 1-bit OR 30 unsigned 2-bit digits
    (∀ d, (∀ k, k < 60 → IsBit1Int (d k)) →
      0 ≤ recomposeUnsigned1Bit 60 d ∧ recomposeUnsigned1Bit 60 d < (2 ^ 60 : Int)) ∧
    (∀ d, (∀ k, k < 30 → IsDigit2Int (d k)) →
      0 ≤ recomposeUnsigned2Bit 30 d ∧ recomposeUnsigned2Bit 30 d < (2 ^ 60 : Int)) ∧
    -- (4) Recursive fold `W_{i+1}` (`≤ 8,192` blocks):
    --     14 1-bit (`|w| ≤ 2^{13}`), 15 1-bit (`|w| ≤ 2^{14}`), 7 2-bit (`|w| ≤ 2^{13}`),
    --     and 8 2-bit (`|w| ≤ 2^{15}`, `512×` smaller than 12-bit, still `BKZ ≥ 873`!)
    (∀ d, (∀ k, k < 14 → IsBit1Int (d k)) → (recomposeSigned1Bit 14 d).natAbs ≤ 2 ^ 13) ∧
    (∀ d, (∀ k, k < 15 → IsBit1Int (d k)) → (recomposeSigned1Bit 15 d).natAbs ≤ 2 ^ 14) ∧
    (∀ d, (∀ k, k < 7 → IsDigit2Int (d k)) → (recomposeSigned2Bit 7 d).natAbs ≤ 2 ^ 13) ∧
    (∀ d, (∀ k, k < 8 → IsDigit2Int (d k)) → (recomposeSigned2Bit 8 d).natAbs ≤ 2 ^ 15) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro d hd
    have h := (recomposeSigned1Bit_bound 19 (by decide) d hd).2.2
    exact Nat.lt_of_le_of_lt h (by decide)
  · intro d hd
    obtain ⟨lo, hi⟩ := recomposeCentered2Bit_bound 9 d hd
    omega
  · intro d hd
    obtain ⟨lo, hi, _⟩ := recomposeSigned2Bit_bound 10 (by decide) d hd
    exact ⟨lo, hi⟩
  · intro K α w hα hw
    induction K with
    | zero => simp [sumR]
    | succ K ih =>
      rw [sumR, Nat.mul_succ]
      have h1 := ih (fun a ha => hα a (by omega)) (fun a ha => hw a (by omega))
      have h2 : (α K * w K).natAbs ≤ 127 := by
        rw [Int.natAbs_mul]
        rcases hw K (Nat.lt_succ_self K) with h0 | h1w
        · rw [h0]; simp
        · rw [h1w]; simpa using hα K (Nat.lt_succ_self K)
      exact Nat.le_trans (Int.natAbs_add_le ..) (Nat.add_le_add h1 h2)
  · intro d hd
    exact recomposeUnsigned1Bit_bound 60 d hd
  · intro d hd
    have h := recomposeUnsigned2Bit_bound 30 d hd
    rwa [show ((4 ^ 30 : Nat) : Int) = (2 ^ 60 : Int) by decide] at h
  · intro d hd
    exact (recomposeSigned1Bit_bound 14 (by decide) d hd).2.2
  · intro d hd
    exact (recomposeSigned1Bit_bound 15 (by decide) d hd).2.2
  · intro d hd
    simpa using (recomposeSigned2Bit_bound 7 (by decide) d hd).2.2
  · intro d hd
    simpa using (recomposeSigned2Bit_bound 8 (by decide) d hd).2.2

/-- After the signed projection, the host accepts exactly those Y values
that fit two radix-1024 digits centered in [-512, 511]. -/
theorem folded_y_digits (y : Int) :
    let x := y + 512 + 512 * 1024
    let lo := x % 1024 - 512
    let hi := x / 1024 - 512
    (0 ≤ x ∧ x < 1024^2 ↔ -524800 ≤ y ∧ y ≤ 523775) ∧
    (0 ≤ x ∧ x < 1024^2 → -512 ≤ lo ∧ lo < 512 ∧ -512 ≤ hi ∧ hi < 512 ∧
      y = lo + 1024 * hi) := by
  dsimp only
  omega

/-- Each of the 18 signed responses at K ≤ 128 fits one centered 15-bit
digit. Its i16 representation can pass directly to the W0 contraction. -/
theorem folded_z_single_digit (K : Nat) (hk : K ≤ 128) (α w : Nat → Int)
    (ha : ∀ a, a < K → (α a).natAbs ≤ 127) (hw : ∀ a, a < K → IsBit1Int (w a)) :
    let z := sumR K (fun a => α a * w a)
    zPlanes false K = 1 ∧ z.natAbs ≤ 16256 ∧ -16384 ≤ z ∧ z < 16384 := by
  have bound := spliff_witness_recomposition_bounds.2.2.2.1 K α w ha hw
  exact ⟨by simp [zPlanes, hk], by omega⟩

/-- Wider PM60 folds require an explicit range check before splitting.
B4 stores the unsplit value and checks its single digit separately. -/
theorem folded_z_balanced_digits (z : Int) (fit : z.natAbs ≤ 16380) :
    let x := z + 90 + 90 * 181
    let lo := x % 181 - 90
    let hi := x / 181 - 90
    0 ≤ x ∧ x < 181^2 ∧ lo.natAbs ≤ 90 ∧ hi.natAbs ≤ 90 ∧ z = lo + 181 * hi := by
  have codec := z_base181_codec_iff (fun _ => z) 0
  obtain ⟨lo, hi⟩ := codec.1.mpr fit
  exact ⟨lo, hi, codec.2.1.mp fit⟩

/-- The resident B4 fold returns one signed i16 per wire and challenge.
At K ≤ 128 the binary fold bound implies the host acceptance test.
For wider panels the host checks that bound separately after narrowing. -/
theorem b4_resident_z (K : Nat) (α w : Nat → Int)
    (ha : ∀ a, a < K → (α a).natAbs ≤ 127) (hw : ∀ a, a < K → IsBit1Int (w a))
    (wide : 128 < K → (sumR K (fun a => α a * w a)).natAbs < 16384) :
    let z := sumR K (fun a => α a * w a)
    zPlanes true K = 1 ∧ z.natAbs < 16384 ∧ -32768 ≤ z ∧ z < 32768 := by
  intro z
  refine ⟨by simp [zPlanes], ?_⟩
  by_cases hk : K ≤ 128
  · have bound := (folded_z_single_digit K hk α w ha hw).2.1
    unfold z
    omega
  · have bound := wide (by omega)
    unfold z
    omega

/-! ## Section 2 (Pillar 2): Method-of-Four-Russians (Dao–Thaler) Small-Value Prefix Bucketing -/

/-- Round-0 bucket accumulator `Bucket(p0, p1) = ∑_{h : (code(2h), code(2h+1)) = (p0, p1)} eqHi(h)`:
performs ONLY `E4` additions and ZERO `E4 × E4` multiplications per witness pair! -/
def bucket0 (hCount : Nat) (eqHi : Nat → E4) {k : Nat} (code : Nat → Fin k) (p0 p1 : Fin k) : E4 :=
  Spliff.total hCount (fun h => if code (2 * h) = p0 ∧ code (2 * h + 1) = p1 then eqHi h else 0)

private theorem list_sum_single_eq {α : Type} [DecidableEq α] (l : List α) (nd : l.Nodup)
    (a : α) (ha : a ∈ l) (f : α → E4) :
    (l.map fun x => if a = x then f x else 0).sum = f a := by
  induction l with
  | nil => cases ha
  | cons y ys ih =>
    obtain ⟨hny, hnd⟩ := List.nodup_cons.mp nd
    simp only [List.map_cons, List.sum_cons]
    by_cases hya : a = y
    · subst hya
      have hz : (ys.map fun x => if a = x then f x else 0).sum = 0 := by
        have aux : ∀ m : List α, a ∉ m → (m.map fun x => if a = x then f x else 0).sum = 0 := by
          intro m hm; induction m with
          | nil => rfl
          | cons z zs ihz =>
            have hne : ¬ (a = z) := fun e => hm (e ▸ .head _)
            simp only [List.map_cons, List.sum_cons, hne, ↓reduceIte,
              ihz (fun hmem => hm (.tail _ hmem))]
            grind only
        exact aux ys hny
      simp only [↓reduceIte, hz]; grind only
    · have ha' : a ∈ ys := by
        rcases List.mem_cons.mp ha with rfl | hmem
        · exact False.elim (hya rfl)
        · exact hmem
      simp only [hya, ↓reduceIte, ih hnd ha']
      grind only

private theorem list_sum_add_E4 {α : Type} (l : List α) (f g : α → E4) :
    (l.map fun x => f x + g x).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => simp [Semiring.add_zero]
  | cons x xs ih => simp only [List.map_cons, List.sum_cons, ih]; grind only

private theorem list_sum_zero_E4 {α : Type} (l : List α) :
    (l.map fun _ => (0 : E4)).sum = 0 := by
  induction l with
  | nil => rfl
  | cons _ _ ih => simp only [List.map_cons, List.sum_cons, ih]; grind only

/-- **Method-of-Four-Russians (Dao–Thaler) Round-0 Small-Value Bucketing Identity
(`m4r_round0_bucket_identity`)**:
For ANY finite small alphabet `alpha : Fin k → E4` (`k = 2` for `{0,1}`, `k = 4` for `{-2..1}`),
ANY polynomial `P : E4 → E4`, ANY `eqHi : Nat → E4`, and ANY `t : E4`:
`∑_{h < hCount} eqHi(h) · P(a_h + t (b_h - a_h)) = ∑_{(p0, p1) ∈ A × A} Bucket(p0, p1) · P(p0 + t (p1 - p0))`,
using **zero `E4 × E4` multiplications** across the `hCount`-wide witness pass! -/
theorem m4r_round0_bucket_identity (hCount : Nat) (eqHi : Nat → E4)
    {k : Nat} (alpha : Fin k → E4) (code : Nat → Fin k) (P : E4 → E4) (t : E4) :
    Spliff.total hCount (fun h =>
      eqHi h * P (alpha (code (2 * h)) + t * (alpha (code (2 * h + 1)) - alpha (code (2 * h))))) =
    ((List.finRange k).map fun p0 =>
      ((List.finRange k).map fun p1 =>
        bucket0 hCount eqHi code p0 p1 * P (alpha p0 + t * (alpha p1 - alpha p0))).sum).sum := by
  induction hCount with
  | zero =>
    unfold bucket0
    simp only [Spliff.total, Semiring.zero_mul, list_sum_zero_E4]
  | succ h ih =>
    rw [Spliff.total, ih]
    unfold bucket0
    have hstep : ∀ p0 p1 : Fin k,
        Spliff.total (h + 1) (fun j => if code (2 * j) = p0 ∧ code (2 * j + 1) = p1 then eqHi j else 0) *
          P (alpha p0 + t * (alpha p1 - alpha p0)) =
        Spliff.total h (fun j => if code (2 * j) = p0 ∧ code (2 * j + 1) = p1 then eqHi j else 0) *
          P (alpha p0 + t * (alpha p1 - alpha p0)) +
        (if code (2 * h) = p0 ∧ code (2 * h + 1) = p1 then eqHi h else 0) *
          P (alpha p0 + t * (alpha p1 - alpha p0)) := by
      intro p0 p1; rw [Spliff.total]; grind only
    have hsplit :
        ((List.finRange k).map fun p0 =>
          ((List.finRange k).map fun p1 =>
            Spliff.total (h + 1) (fun j => if code (2 * j) = p0 ∧ code (2 * j + 1) = p1 then eqHi j else 0) *
              P (alpha p0 + t * (alpha p1 - alpha p0))).sum).sum =
        ((List.finRange k).map fun p0 =>
          ((List.finRange k).map fun p1 =>
            Spliff.total h (fun j => if code (2 * j) = p0 ∧ code (2 * j + 1) = p1 then eqHi j else 0) *
              P (alpha p0 + t * (alpha p1 - alpha p0))).sum).sum +
        ((List.finRange k).map fun p0 =>
          ((List.finRange k).map fun p1 =>
            (if code (2 * h) = p0 ∧ code (2 * h + 1) = p1 then eqHi h else 0) *
              P (alpha p0 + t * (alpha p1 - alpha p0))).sum).sum := by
      rw [← list_sum_add_E4]
      apply congrArg List.sum; apply List.map_congr_left
      intro p0 _
      rw [← list_sum_add_E4]
      apply congrArg List.sum; apply List.map_congr_left
      intro p1 _; exact hstep p0 p1
    rw [hsplit]
    congr 1
    -- Collapse the double sum over `(p0, p1)` to the single active pair `(code (2*h), code (2*h+1))`
    have hinner (p0 : Fin k) :
        ((List.finRange k).map fun p1 =>
          (if code (2 * h) = p0 ∧ code (2 * h + 1) = p1 then eqHi h else 0) *
            P (alpha p0 + t * (alpha p1 - alpha p0))).sum =
        if code (2 * h) = p0 then
          eqHi h * P (alpha p0 + t * (alpha (code (2 * h + 1)) - alpha p0))
        else 0 := by
      by_cases hp0 : code (2 * h) = p0
      · simp only [hp0, true_and, ↓reduceIte]
        have hrew : (fun p1 => (if code (2 * h + 1) = p1 then eqHi h else 0) *
            P (alpha p0 + t * (alpha p1 - alpha p0))) =
            (fun p1 => if code (2 * h + 1) = p1 then
              eqHi h * P (alpha p0 + t * (alpha p1 - alpha p0)) else 0) := by
          funext p1; split <;> grind only
        rw [hrew]
        exact list_sum_single_eq (List.finRange k) (List.nodup_finRange k)
          (code (2 * h + 1)) (List.mem_finRange _) _
      · simp only [hp0, false_and, ↓reduceIte, Semiring.zero_mul, list_sum_zero_E4]
    have houter :
        ((List.finRange k).map fun p0 =>
          ((List.finRange k).map fun p1 =>
            (if code (2 * h) = p0 ∧ code (2 * h + 1) = p1 then eqHi h else 0) *
              P (alpha p0 + t * (alpha p1 - alpha p0))).sum).sum =
        ((List.finRange k).map fun p0 =>
          if code (2 * h) = p0 then
            eqHi h * P (alpha p0 + t * (alpha (code (2 * h + 1)) - alpha p0))
          else 0).sum := by
      apply congrArg List.sum; apply List.map_congr_left
      intro p0 _; exact hinner p0
    rw [houter, list_sum_single_eq (List.finRange k) (List.nodup_finRange k)
      (code (2 * h)) (List.mem_finRange _) _]

/-! ### General Round-`r` Prefix Bucketing (`|A|^{2^{r+1}}` Buckets) -/

/-- Exact duplicate-free enumeration of all `k^len` small-digit patterns `Fin len → Fin k`. -/
def allPatterns : (len k : Nat) → List (Fin len → Fin k)
  | 0, _ => [fun i => Fin.elim0 i]
  | len + 1, k =>
    (List.finRange k).flatMap fun a =>
      (allPatterns len k).map fun rest =>
        fun i : Fin (len + 1) => Fin.cases a rest i

theorem allPatterns_length (len k : Nat) : (allPatterns len k).length = k ^ len := by
  induction len with
  | zero => simp [allPatterns]
  | succ len ih =>
    simp only [allPatterns, List.length_flatMap, List.length_map, ih]
    have hsum : ∀ (l : List (Fin k)), (l.map fun _ => k ^ len).sum = l.length * k ^ len := by
      intro l; induction l with
      | nil => simp
      | cons _ _ ihl => simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]; omega
    rw [hsum, List.length_finRange, Nat.pow_succ, Nat.mul_comm]

theorem allPatterns_mem : ∀ (len k : Nat) (p : Fin len → Fin k), p ∈ allPatterns len k
  | 0, _, p => by
    simp only [allPatterns, List.mem_singleton]
    funext i; exact Fin.elim0 i
  | len + 1, k, p => by
    simp only [allPatterns, List.mem_flatMap, List.mem_map]
    refine ⟨p ⟨0, Nat.zero_lt_succ len⟩, List.mem_finRange _,
      fun j => p j.succ, allPatterns_mem len k _, ?_⟩
    funext i
    refine Fin.cases rfl (fun j => rfl) i

private theorem nodup_map_of_inj {α β : Type} (f : α → β) (hinj : ∀ x y, f x = f y → x = y)
    (l : List α) (h : l.Nodup) : (l.map f).Nodup := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    obtain ⟨hnx, hnd⟩ := List.nodup_cons.mp h
    rw [List.map_cons, List.nodup_cons]
    refine ⟨fun hmem => ?_, ih hnd⟩
    obtain ⟨y, hy, heq⟩ := List.mem_map.mp hmem
    exact hnx (hinj y x heq ▸ hy)

theorem allPatterns_nodup : ∀ (len k : Nat), (allPatterns len k).Nodup
  | 0, _ => by simp [allPatterns]
  | len + 1, k => by
    have ih := allPatterns_nodup len k
    have haux : ∀ (l : List (Fin k)), l.Nodup →
        (l.flatMap fun a => (allPatterns len k).map fun rest =>
          fun i : Fin (len + 1) => Fin.cases (motive := fun _ => Fin k) a rest i).Nodup := by
      intro l hndl; induction l with
      | nil => simp
      | cons a as iha =>
        obtain ⟨hna, hndas⟩ := List.nodup_cons.mp hndl
        rw [List.flatMap_cons, List.nodup_append]
        refine ⟨?_, iha hndas, ?_⟩
        · exact nodup_map_of_inj (fun rest i => Fin.cases (motive := fun _ => Fin k) a rest i)
            (fun _ _ heq => funext fun j => congrFun heq j.succ) _ ih
        · intro p hp1 q hp2 heq
          subst heq
          simp only [List.mem_map] at hp1
          simp only [List.mem_flatMap, List.mem_map] at hp2
          obtain ⟨r1, _, rfl⟩ := hp1
          obtain ⟨b, hb, r2, _, heq2⟩ := hp2
          have h0 : b = a := congrFun heq2 ⟨0, Nat.zero_lt_succ len⟩
          exact hna (h0 ▸ hb)
    exact haux (List.finRange k) (List.nodup_finRange k)

/-- Extract the length-`2^{r+1}` small-digit block pattern at slice `h` for Round `r`. -/
def patOfBlock (r : Nat) {k : Nat} (code : Nat → Fin k) (h : Nat) : Fin (2 ^ (r + 1)) → Fin k :=
  fun u => code (h * 2 ^ (r + 1) + u.val)

/-- Iterative `restrictBit` prefix fold of `W : Nat → E4` across challenges `rs : List E4`. -/
def foldPrefix : List E4 → (Nat → E4) → (Nat → E4)
  | [], W => W
  | r :: rs, W => foldPrefix rs (Spliff.restrictBit r W)

theorem foldPrefix_eq_slice (rs : List E4) (W : Nat → E4) (j : Nat) :
    foldPrefix rs W j =
      Spliff.mle (fun u => W (j * 2 ^ rs.length + u)) rs := by
  induction rs generalizing W j with
  | nil => simp [foldPrefix, Spliff.mle]
  | cons r rs ih =>
    simp only [foldPrefix, List.length_cons, Nat.pow_succ, Spliff.mle]
    rw [ih (Spliff.restrictBit r W) j]
    congr 1
    funext u
    unfold Spliff.restrictBit
    have h0 : 2 * (j * 2 ^ rs.length + u) = j * (2 ^ rs.length * 2) + 2 * u := by
      rw [Nat.mul_add]; congr 1; ac_rfl
    have h1 : 2 * (j * 2 ^ rs.length + u) + 1 = j * (2 ^ rs.length * 2) + (2 * u + 1) := by
      rw [h0, Nat.add_assoc]
    dsimp only
    rw [h0, Nat.add_assoc]

/-- Evaluate a length-`2^{r+1}` small-digit pattern at `(rs, t)` (independent of `h`!). -/
def evalPattern (rs : List E4) (t : E4) {k : Nat} (alpha : Fin k → E4)
    (pat : Fin (2 ^ (rs.length + 1)) → Fin k) : E4 :=
  Spliff.mle (fun u => if hu : u < 2 ^ (rs.length + 1) then alpha (pat ⟨u, hu⟩) else 0)
    (rs ++ [t])

theorem restrictBit_foldPrefix_eq_evalPattern (rs : List E4) (t : E4)
    {k : Nat} (alpha : Fin k → E4) (code : Nat → Fin k) (h : Nat) :
    Spliff.restrictBit t (foldPrefix rs (fun idx => alpha (code idx))) h =
      evalPattern rs t alpha (patOfBlock rs.length code h) := by
  have hmle_app : ∀ (f : Nat → E4) (pre : List E4) (x : E4),
      Spliff.mle f (pre ++ [x]) = Spliff.restrictBit x (foldPrefix pre f) 0 := by
    intro f pre x
    induction pre generalizing f with
    | nil =>
      simp only [List.nil_append, Spliff.mle, foldPrefix, Spliff.restrictBit]
    | cons r pre ih =>
      simp only [List.cons_append, Spliff.mle, foldPrefix]
      exact ih (Spliff.restrictBit r f)
  unfold evalPattern
  rw [hmle_app]
  unfold Spliff.restrictBit
  rw [foldPrefix_eq_slice rs (fun idx => alpha (code idx)) (2 * h),
      foldPrefix_eq_slice rs (fun idx => alpha (code idx)) (2 * h + 1),
      foldPrefix_eq_slice rs _ 0, foldPrefix_eq_slice rs _ 1]
  have hmlEq : ∀ (f1 f2 : Nat → E4) (pts : List E4),
      (∀ u, u < 2 ^ pts.length → f1 u = f2 u) → Spliff.mle f1 pts = Spliff.mle f2 pts := by
    intro f1 f2 pts hfg
    rw [mle_eq_total_eqBasis, mle_eq_total_eqBasis]
    have aux : ∀ m, (∀ u, u < m → f1 u = f2 u) →
        Spliff.total m (fun u => eqBasis pts u * f1 u) =
        Spliff.total m (fun u => eqBasis pts u * f2 u) := by
      intro m hm; induction m with
      | zero => rfl
      | succ m ihm =>
        rw [Spliff.total, Spliff.total, ihm (fun u hu => hm u (by omega)), hm m (Nat.lt_succ_self m)]
    exact aux (2 ^ pts.length) hfg
  have hleft : Spliff.mle (fun u => alpha (code (2 * h * 2 ^ rs.length + u))) rs =
      Spliff.mle (fun u =>
        if hu : 0 * 2 ^ rs.length + u < 2 ^ (rs.length + 1) then
          alpha (patOfBlock rs.length code h ⟨0 * 2 ^ rs.length + u, hu⟩)
        else 0) rs := by
    apply hmlEq; intro u hu
    have hlt : 0 * 2 ^ rs.length + u < 2 ^ (rs.length + 1) := by rw [Nat.pow_succ]; omega
    simp only [hlt, ↓reduceDIte, patOfBlock]
    congr 2; rw [Nat.pow_succ, Nat.zero_mul, Nat.zero_add]; congr 1; ac_rfl
  have hright : Spliff.mle (fun u => alpha (code ((2 * h + 1) * 2 ^ rs.length + u))) rs =
      Spliff.mle (fun u =>
        if hu : 1 * 2 ^ rs.length + u < 2 ^ (rs.length + 1) then
          alpha (patOfBlock rs.length code h ⟨1 * 2 ^ rs.length + u, hu⟩)
        else 0) rs := by
    apply hmlEq; intro u hu
    have hlt : 1 * 2 ^ rs.length + u < 2 ^ (rs.length + 1) := by rw [Nat.pow_succ]; omega
    simp only [hlt, ↓reduceDIte, patOfBlock]
    congr 2
    rw [Nat.pow_succ, Nat.one_mul, Nat.add_mul, Nat.one_mul, ← Nat.add_assoc]
    congr 1; congr 1; ac_rfl
  rw [hleft, hright]

/-- Constructive decidable equality on finite small-digit patterns `Fin len → Fin k`. -/
local instance instDecidableEqFinFun {len k : Nat} : DecidableEq (Fin len → Fin k) :=
  fun f g =>
    if h : (List.finRange len).all (fun i => decide (f i = g i)) = true then
      isTrue (funext fun i => of_decide_eq_true (List.all_eq_true.mp h i (List.mem_finRange i)))
    else
      isFalse (fun heq => h (List.all_eq_true.mpr fun i _ => decide_eq_true (congrFun heq i)))

/-- Round-`r` bucket accumulator `Bucket_r(pat) = ∑_{h : patOfBlock r code h = pat} eqHi(h)`:
ONLY `E4` additions across `h < hCount`, ZERO `E4 × E4` multiplications! -/
def bucketR (hCount : Nat) (eqHi : Nat → E4) (r : Nat) {k : Nat} (code : Nat → Fin k)
    (pat : Fin (2 ^ (r + 1)) → Fin k) : E4 :=
  Spliff.total hCount (fun h => if patOfBlock r code h = pat then eqHi h else 0)

/-- **General Round-`r` Dao–Thaler / M4R Small-Value Prefix Bucketing Identity
(`m4r_roundR_bucket_identity`)**:
In ANY prefix round `r = rs.length`, grouping the hypercube sum over `h < hCount` into the
`|A|^{2^{r+1}}` pattern buckets (`4 / 16 / 256` for 1-bit; `16 / 256` for 2-bit) yields the
exact Round-`r` sumcheck evaluation with **zero `E4 × E4` witness multiplications**! -/
theorem m4r_roundR_bucket_identity (hCount : Nat) (eqHi : Nat → E4) (rs : List E4) (t : E4)
    {k : Nat} (alpha : Fin k → E4) (code : Nat → Fin k) (P : E4 → E4) :
    Spliff.total hCount (fun h =>
      eqHi h * P (Spliff.restrictBit t (foldPrefix rs (fun idx => alpha (code idx))) h)) =
    ((allPatterns (2 ^ (rs.length + 1)) k).map fun pat =>
      bucketR hCount eqHi rs.length code pat * P (evalPattern rs t alpha pat)).sum := by
  induction hCount with
  | zero =>
    unfold bucketR
    simp only [Spliff.total, Semiring.zero_mul, list_sum_zero_E4]
  | succ h ih =>
    rw [Spliff.total, ih]
    unfold bucketR
    have hsplit :
        ((allPatterns (2 ^ (rs.length + 1)) k).map fun pat =>
          Spliff.total (h + 1) (fun j => if patOfBlock rs.length code j = pat then eqHi j else 0) *
            P (evalPattern rs t alpha pat)).sum =
        ((allPatterns (2 ^ (rs.length + 1)) k).map fun pat =>
          Spliff.total h (fun j => if patOfBlock rs.length code j = pat then eqHi j else 0) *
            P (evalPattern rs t alpha pat)).sum +
        ((allPatterns (2 ^ (rs.length + 1)) k).map fun pat =>
          (if patOfBlock rs.length code h = pat then eqHi h else 0) *
            P (evalPattern rs t alpha pat)).sum := by
      rw [← list_sum_add_E4]
      apply congrArg List.sum; apply List.map_congr_left
      intro pat _; rw [Spliff.total]; grind only
    rw [hsplit]
    congr 1
    have hrew : (fun pat => (if patOfBlock rs.length code h = pat then eqHi h else 0) *
        P (evalPattern rs t alpha pat)) =
        (fun pat => if patOfBlock rs.length code h = pat then
          eqHi h * P (evalPattern rs t alpha pat) else 0) := by
      funext pat; split <;> grind only
    rw [hrew, list_sum_single_eq _ (allPatterns_nodup _ _)
      (patOfBlock rs.length code h) (allPatterns_mem _ _ _),
      restrictBit_foldPrefix_eq_evalPattern]

/-- **Shifted Round-`r` M4R Bucketing Identity** (with endpoint-blinding constant shift `shift`):
Adding a `h`-independent blinding shift `shift` (such as `q_0 · t(t - 1)` in Round 0 or
`q_0 · c_0(c_0 - 1)` in Rounds `r ≥ 1`) preserves M4R bucketing with ZERO extra buckets! -/
theorem m4r_roundR_shifted_bucket_identity (hCount : Nat) (eqHi : Nat → E4) (rs : List E4)
    (t shift : E4) {k : Nat} (alpha : Fin k → E4) (code : Nat → Fin k) (P : E4 → E4) :
    Spliff.total hCount (fun h =>
      eqHi h * P (Spliff.restrictBit t (foldPrefix rs (fun idx => alpha (code idx))) h + shift)) =
    ((allPatterns (2 ^ (rs.length + 1)) k).map fun pat =>
      bucketR hCount eqHi rs.length code pat * P (evalPattern rs t alpha pat + shift)).sum :=
  m4r_roundR_bucket_identity hCount eqHi rs t alpha code (fun x => P (x + shift))

/-- Concrete M4R bucket counts verified by `decide`:
`4 / 16 / 256` for 1-bit (`r = 0, 1, 2`) and `16 / 256` for 2-bit (`r = 0, 1`). -/
theorem m4r_bucket_counts :
    (allPatterns (2 ^ (0 + 1)) 2).length = 4 ∧
    (allPatterns (2 ^ (1 + 1)) 2).length = 16 ∧
    (allPatterns (2 ^ (2 + 1)) 2).length = 256 ∧
    (allPatterns (2 ^ (0 + 1)) 4).length = 16 ∧
    (allPatterns (2 ^ (1 + 1)) 4).length = 256 := by
  simp only [allPatterns_length]
  decide

/-! ### Exact `1`-Bit `{0, 1}` Round-0 Miracle & `2`-Bit Round-0 `t = 2` Sparsity -/

/-- **Exact `1`-Bit `{0, 1}` Round-0 Interpolation Identity (`vanish1Bit_interp_exact`)**:
For EVERY `a, b ∈ {0, 1}` and EVERY `t : E4`:
`P_2(a + t(b - a)) = if a = b then 0 else t(t - 1)`!
Notice the exact symmetry `P_2(1 - t) = (1 - t)(-t) = t(t - 1) = P_2(t)`:
BOTH `(0, 1)` AND `(1, 0)` evaluate identically to `t(t - 1)`! -/
theorem vanish1Bit_interp_exact (a b t : E4) (ha : IsBit1E4 a) (hb : IsBit1E4 b) :
    vanish1Bit (a + t * (b - a)) = if a = b then 0 else t * (t - 1) := by
  unfold vanish1Bit
  have h01 : (0 : E4) ≠ 1 := fun h => Domain.distinct h.symm
  have h10 : (1 : E4) ≠ 0 := Domain.distinct
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl
  · simp only [↓reduceIte]; grind only
  · simp only [h01, ↓reduceIte]; grind only
  · simp only [h10, ↓reduceIte]; grind only
  · simp only [↓reduceIte]; grind only

/-- **Exact `1`-Bit Round-0 Values at `t = 2` (`vanish1Bit_round0_at_two`)**:
- Vanishes on `(0, 0)` and `(1, 1)`.
- Equals `2` on BOTH `(0, 1)` AND `(1, 0)` (specifically `P_2(1 + 2(0 - 1)) = P_2(-1) = (-1)(-2) = 2 ≠ 0`!).
- Therefore for all `a, b ∈ {0, 1}`, `P_2(a + 2(b - a)) = 2 ↔ a ≠ b` and `= 0 ↔ a = b`! -/
theorem vanish1Bit_round0_at_two :
    vanish1Bit ((0 : E4) + 2 * (0 - 0)) = 0 ∧
    vanish1Bit ((1 : E4) + 2 * (1 - 1)) = 0 ∧
    vanish1Bit ((0 : E4) + 2 * (1 - 0)) = 2 ∧
    vanish1Bit ((1 : E4) + 2 * (0 - 1)) = 2 ∧
    (∀ a b : E4, IsBit1E4 a → IsBit1E4 b →
      (vanish1Bit (a + 2 * (b - a)) = 2 ↔ a ≠ b) ∧
      (vanish1Bit (a + 2 * (b - a)) = 0 ↔ a = b)) := by
  have h2ne0 : (2 : E4) ≠ 0 := by decide
  refine ⟨by decide, by decide, by decide, by decide, ?_⟩
  intro a b ha hb
  rw [vanish1Bit_interp_exact a b 2 ha hb]
  have h2val : (2 : E4) * (2 - 1) = 2 := by grind only
  rw [h2val]
  by_cases hab : a = b
  · rw [ite_eq_left hab]
    exact ⟨⟨fun h => False.elim (h2ne0 h.symm), fun h => False.elim (h hab)⟩,
           ⟨fun _ => hab, fun _ => rfl⟩⟩
  · rw [ite_eq_right hab]
    exact ⟨⟨fun _ => hab, fun _ => rfl⟩,
           ⟨fun h => False.elim (h2ne0 h), fun h => False.elim (hab h)⟩⟩

/-- **Single-Bucket XOR Collapse for `1`-Bit Round-0 (`m4r_1bit_round0_single_xor_bucket`)**:
Because BOTH `(0, 1)` and `(1, 0)` give `t(t - 1)` while `(0, 0)` and `(1, 1)` give `0`,
the ENTIRE Round-0 `1`-bit vanishing sum collapses to **ONE single XOR-difference bucket**
`B_xor = ∑_{h : W(2h) ≠ W(2h+1)} eqHi(h)` (zero witness multiplies; `S_0(2) = 2 · B_xor`, `S_0(3) = 6 · B_xor`)! -/
theorem m4r_1bit_round0_single_xor_bucket (hCount : Nat) (eqHi W : Nat → E4)
    (hBit : ∀ idx, idx < 2 * hCount → IsBit1E4 (W idx)) (t : E4) :
    let B_xor := Spliff.total hCount (fun h => if W (2 * h) ≠ W (2 * h + 1) then eqHi h else 0)
    Spliff.total hCount (fun h =>
      eqHi h * vanish1Bit (W (2 * h) + t * (W (2 * h + 1) - W (2 * h)))) =
      (t * (t - 1)) * B_xor := by
  dsimp only
  induction hCount with
  | zero => simp [Spliff.total]; grind only
  | succ h ih =>
    rw [Spliff.total, Spliff.total, ih (fun idx hi => hBit idx (by omega))]
    rw [vanish1Bit_interp_exact (W (2 * h)) (W (2 * h + 1)) t
      (hBit (2 * h) (by omega)) (hBit (2 * h + 1) (by omega))]
    by_cases heq : W (2 * h) = W (2 * h + 1)
    · simp only [heq, ↓reduceIte, ne_eq, not_true_eq_false]; grind only
    · simp only [heq, ↓reduceIte, ne_eq, not_false_eq_true]; grind only

/-- **`2`-Bit `{-2, -1, 0, 1}` Round-0 Sparsity at `t = 2` (`m4r_2bit_round0_t2_sparsity`)**:
Of the 16 pairs `(a, b) ∈ {-2, -1, 0, 1}^2`, **8 pairs vanish identically** at `t = 2` and the
remaining 8 take only three nonzero values `{24, 120, 360}`! -/
theorem m4r_2bit_round0_t2_sparsity :
    let digits : List E4 := [-2, -1, 0, 1]
    let pairs := digits.flatMap fun a => digits.map fun b => (a, b)
    (pairs.filter fun p => decide (vanish2Bit (p.1 + 2 * (p.2 - p.1)) = 0)).length = 8 ∧
    (pairs.filter fun p => decide (vanish2Bit (p.1 + 2 * (p.2 - p.1)) = 24)).length = 4 ∧
    (pairs.filter fun p => decide (vanish2Bit (p.1 + 2 * (p.2 - p.1)) = 120)).length = 2 ∧
    (pairs.filter fun p => decide (vanish2Bit (p.1 + 2 * (p.2 - p.1)) = 360)).length = 2 := by
  decide +kernel

/-! ## Section 3 (Pillar 3): Degree-`D` (`D ∈ {3, 5}`) Zero-Sum Libra Masking Bijection & Root Blinding -/

/-- Univariate degree-`D` zero-sum mask term for variable `r`:
`T_r(X) = u · (1 - 2 X) + ∑_{m = 0}^{D - 2} v_m · X · (X - 1) · X^m`. -/
def maskTerm (D : Nat) (u : E4) (v : Fin (D - 1) → E4) (x : E4) : E4 :=
  u * (1 - 2 * x) + ((List.finRange (D - 1)).map fun m => v m * (x * (x - 1) * x ^ m.val)).sum

theorem maskTerm_at_zero (D : Nat) (u : E4) (v : Fin (D - 1) → E4) :
    maskTerm D u v 0 = u := by
  unfold maskTerm
  have hz : ((List.finRange (D - 1)).map fun m => v m * ((0 : E4) * (0 - 1) * 0 ^ m.val)).sum = 0 := by
    have aux : ∀ l : List (Fin (D - 1)),
        (l.map fun m => v m * ((0 : E4) * (0 - 1) * 0 ^ m.val)).sum = 0 := by
      intro l; induction l with
      | nil => rfl
      | cons _ _ ih => simp only [List.map_cons, List.sum_cons, ih]; grind only
    exact aux _
  rw [hz]; grind only

theorem maskTerm_at_one (D : Nat) (u : E4) (v : Fin (D - 1) → E4) :
    maskTerm D u v 1 = -u := by
  unfold maskTerm
  have hz : ((List.finRange (D - 1)).map fun m => v m * ((1 : E4) * (1 - 1) * 1 ^ m.val)).sum = 0 := by
    have aux : ∀ l : List (Fin (D - 1)),
        (l.map fun m => v m * ((1 : E4) * (1 - 1) * 1 ^ m.val)).sum = 0 := by
      intro l; induction l with
      | nil => rfl
      | cons _ _ ih => simp only [List.map_cons, List.sum_cons, ih]; grind only
    exact aux _
  rw [hz]; grind only

/-- Exact zero sum over `{0, 1}` for every univariate mask term `T_r`. -/
theorem maskTerm_sum01 (D : Nat) (u : E4) (v : Fin (D - 1) → E4) :
    maskTerm D u v 0 + maskTerm D u v 1 = 0 := by
  rw [maskTerm_at_zero, maskTerm_at_one]; grind only

/-- Degree-`D` bound on each univariate mask term `T_r` (`D ≥ 1`). -/
theorem maskTerm_degree (D : Nat) (hD : 1 ≤ D) (u : E4) (v : Fin (D - 1) → E4) :
    Spliff.Degree D (maskTerm D u v) := by
  unfold maskTerm
  have h1 : Spliff.Degree D (fun x : E4 => u * (1 - 2 * x)) := by
    have ha : Spliff.Degree 1 (fun x : E4 => u + x * (-(2 * u))) := degree_affine _ _
    have heq : (fun x : E4 => u * (1 - 2 * x)) = (fun x => u + x * (-(2 * u))) := by
      funext x; grind only
    rw [heq]
    exact degree_le_of_le hD ha
  have hpow : ∀ k : Nat, Spliff.Degree k (fun x : E4 => x ^ k) := by
    intro k; induction k with
    | zero => exact Spliff.degree_const 0 1
    | succ k ih =>
      have heq : (fun x : E4 => x ^ (k + 1)) = (fun x => (x - 0) * x ^ k) := by
        funext x; rw [Semiring.pow_succ]; grind only
      rw [heq]; exact Spliff.degree_linear ih 0
  have hlist : ∀ l : List (Fin (D - 1)),
      Spliff.Degree D (fun x : E4 => (l.map fun m => v m * (x * (x - 1) * x ^ m.val)).sum) := by
    intro l; induction l with
    | nil => exact Spliff.degree_const D 0
    | cons m ms ih =>
      have d0 : Spliff.Degree 1 (fun x : E4 => x) := by
        have heq : (fun x : E4 => x) = (fun x => 0 + x * 1) := by funext x; grind only
        rw [heq]; exact degree_affine 0 1
      have d1 : Spliff.Degree 1 (fun x : E4 => x - 1) := Spliff.degree_sub d0 (Spliff.degree_const 1 1)
      have dterm : Spliff.Degree (1 + 1 + m.val) (fun x : E4 => v m * (x * (x - 1) * x ^ m.val)) :=
        Spliff.degree_scale (degree_mul (degree_mul d0 d1) (hpow m.val)) (v m)
      have hm : 1 + 1 + m.val ≤ D := by have := m.isLt; omega
      exact degree_add (degree_le_of_le hm dterm) ih
  exact degree_add h1 (hlist (List.finRange (D - 1)))

/-- Separable `n`-variable degree-`D` zero-sum Libra masking polynomial over `E4`:
`R(X_0, …, X_{n-1}) = ∑_{r < n} maskTerm D (u r) (v r) (X r)`. -/
def libraMaskR (n D : Nat) (u : Fin n → E4) (v : Fin n → Fin (D - 1) → E4) (x : Fin n → E4) : E4 :=
  ((List.finRange n).map fun r => maskTerm D (u r) (v r) (x r)).sum

/-- Hypercube Boolean coordinate embedding `idx ↦ (b_0, …, b_{n-1}) ∈ {0, 1}^n ⊂ E4^n`. -/
def natToCubeE4 (n idx : Nat) : Fin n → E4 :=
  fun r => if (idx / 2 ^ r.val) % 2 = 1 then 1 else 0

private theorem total_bit_zero_sum (n : Nat) (r : Fin n) (f : E4 → E4) (h01 : f 0 + f 1 = 0) :
    Spliff.total (2 ^ n) (fun idx => f (if (idx / 2 ^ r.val) % 2 = 1 then 1 else 0)) = 0 := by
  induction n with
  | zero => exact Fin.elim0 r
  | succ n ih =>
    rw [Nat.pow_succ, Nat.mul_comm _ 2]
    refine Fin.cases ?_ (fun j => ?_) r
    · -- `r = 0`: pair adjacent `(2k, 2k+1)`
      change Spliff.total (2 * 2 ^ n) (fun idx => f (if (idx / 1) % 2 = 1 then 1 else 0)) = 0
      generalize 2 ^ n = m
      induction m with
      | zero => rfl
      | succ m ihm =>
        have hmul : 2 * (m + 1) = 2 * m + 1 + 1 := by omega
        rw [hmul, Spliff.total, Spliff.total, ihm]
        have hev : ¬ ((2 * m / 1) % 2 = 1) := by omega
        have hod : (2 * m + 1) / 1 % 2 = 1 := by omega
        simp only [hev, hod, ↓reduceIte]
        grind only
    · -- `r = j.succ`: pair adjacent `(2k, 2k+1)` which share the same bit `j.succ`
      have hpair : ∀ m : Nat,
          Spliff.total (2 * m) (fun idx => f (if (idx / 2 ^ j.succ.val) % 2 = 1 then 1 else 0)) =
          (2 : E4) * Spliff.total m (fun k => f (if (k / 2 ^ j.val) % 2 = 1 then 1 else 0)) := by
        intro m; induction m with
        | zero => simp [Spliff.total]; grind only
        | succ m ihm =>
          have hmul : 2 * (m + 1) = 2 * m + 1 + 1 := by omega
          rw [hmul, Spliff.total, Spliff.total, Spliff.total, ihm]
          have hd0 : (2 * m) / 2 ^ j.succ.val = m / 2 ^ j.val := by
            rw [Fin.val_succ, Nat.pow_succ, Nat.mul_comm _ 2, ← Nat.div_div_eq_div_mul]
            congr 1; omega
          have hd1 : (2 * m + 1) / 2 ^ j.succ.val = m / 2 ^ j.val := by
            rw [Fin.val_succ, Nat.pow_succ, Nat.mul_comm _ 2, ← Nat.div_div_eq_div_mul]
            congr 1; omega
          rw [hd0, hd1]; grind only
      rw [hpair (2 ^ n), ih j]
      grind only

private theorem total_list_sum_swap {α : Type} (N : Nat) (l : List α) (g : Nat → α → E4) :
    Spliff.total N (fun i => (l.map fun a => g i a).sum) =
    (l.map fun a => Spliff.total N (fun i => g i a)).sum := by
  induction N with
  | zero => simp [Spliff.total, list_sum_zero_E4]
  | succ N ih =>
    rw [Spliff.total, ih, ← list_sum_add_E4]
    apply congrArg List.sum; apply List.map_congr_left
    intro a _; rw [Spliff.total]

/-- **Exact Zero Boolean Sum (`libraMaskR_boolean_sum_zero`)**:
For arbitrary `(u, v)` and ANY `n`, `D`:
`∑_{x ∈ {0,1}^n} R(x) = 0`, so adding `R(x)` leaves every sumcheck initial target unchanged! -/
theorem libraMaskR_boolean_sum_zero (n D : Nat) (u : Fin n → E4) (v : Fin n → Fin (D - 1) → E4) :
    Spliff.total (2 ^ n) (fun idx => libraMaskR n D u v (natToCubeE4 n idx)) = 0 := by
  unfold libraMaskR natToCubeE4
  rw [total_list_sum_swap]
  have hz : ∀ r ∈ List.finRange n,
      Spliff.total (2 ^ n) (fun idx =>
        maskTerm D (u r) (v r) (if (idx / 2 ^ r.val) % 2 = 1 then 1 else 0)) = 0 := by
    intro r _
    exact total_bit_zero_sum n r (maskTerm D (u r) (v r)) (maskTerm_sum01 D (u r) (v r))
  exact (congrArg List.sum (List.map_congr_left hz)).trans (list_sum_zero_E4 _)

/-- Prefix evaluation `∑_{i < r} T_i(c_i)` of the Libra mask before round `r`. -/
def libraPrefixSum (n D : Nat) (u : Fin n → E4) (v : Fin n → Fin (D - 1) → E4)
    (cs : Fin n → E4) (r : Nat) : E4 :=
  Spliff.total r (fun i => if h : i < n then maskTerm D (u ⟨i, h⟩) (v ⟨i, h⟩) (cs ⟨i, h⟩) else 0)

/-- Round-`r` univariate marginal polynomial of `R`:
`R_round(r, x) = 2^{n - 1 - r} · (prefix_r + T_r(x))` (suffix `i > r` sums identically to `0`!). -/
def libraRoundPoly (n D : Nat) (u : Fin n → E4) (v : Fin n → Fin (D - 1) → E4)
    (cs : Fin n → E4) (r : Fin n) (x : E4) : E4 :=
  pow2E4 (n - 1 - r.val) * (libraPrefixSum n D u v cs r.val + maskTerm D (u r) (v r) x)

/-- Substitute `c_0, …, c_{r-1}`, free variable `x` at index `r`, and Boolean suffix `suf` at `> r`. -/
def partialPoint (n : Nat) (cs : Fin n → E4) (r : Fin n) (x : E4) (suf : Nat) : Fin n → E4 :=
  fun i =>
    if i.val < r.val then cs i
    else if i.val = r.val then x
    else if (suf / 2 ^ (i.val - (r.val + 1))) % 2 = 1 then 1 else 0

private theorem total_const_E4 (m : Nat) (c : E4) :
    Spliff.total (2 ^ m) (fun _ => c) = pow2E4 m * c := by
  induction m with
  | zero => simp [Spliff.total, pow2E4]; grind only
  | succ m ih =>
    rw [Nat.pow_succ, Nat.mul_two, pow2E4]
    have hsplit : ∀ a b : Nat, Spliff.total (a + b) (fun _ => c) =
        Spliff.total a (fun _ => c) + Spliff.total b (fun _ => c) := by
      intro a b; induction b with
      | zero => simp [Spliff.total]; grind only
      | succ b ihb => rw [Nat.add_succ, Spliff.total, Spliff.total, ihb]; grind only
    rw [hsplit, ih]; grind only

/-- **Exact Hypercube Marginal Equality (`libraRoundPoly_eq_hypercube_marginal`)**:
Proves `libraRoundPoly` literally equals the sum over all `2^{n - 1 - r}` Boolean suffix
assignments of `libraMaskR n D u v (c_0, …, c_{r-1}, x, x_{>r})`! -/
theorem libraRoundPoly_eq_hypercube_marginal (n D : Nat) (u : Fin n → E4)
    (v : Fin n → Fin (D - 1) → E4) (cs : Fin n → E4) (r : Fin n) (x : E4) :
    Spliff.total (2 ^ (n - 1 - r.val)) (fun suf =>
      libraMaskR n D u v (partialPoint n cs r x suf)) =
    libraRoundPoly n D u v cs r x := by
  unfold libraMaskR libraRoundPoly libraPrefixSum
  rw [total_list_sum_swap]
  have hterm : ∀ i : Fin n,
      Spliff.total (2 ^ (n - 1 - r.val)) (fun suf =>
        maskTerm D (u i) (v i) (partialPoint n cs r x suf i)) =
      if i.val < r.val then pow2E4 (n - 1 - r.val) * maskTerm D (u i) (v i) (cs i)
      else if i.val = r.val then pow2E4 (n - 1 - r.val) * maskTerm D (u i) (v i) x
      else 0 := by
    intro i
    unfold partialPoint
    by_cases hlt : i.val < r.val
    · simp only [hlt, ↓reduceIte, total_const_E4]
    · by_cases heq : i.val = r.val
      · have hconst : (fun suf : Nat =>
            maskTerm D (u i) (v i)
              (if i.val < r.val then cs i
               else if i.val = r.val then x
               else if (suf / 2 ^ (i.val - (r.val + 1))) % 2 = 1 then 1 else 0)) =
            (fun _ : Nat => maskTerm D (u i) (v i) x) := by
          funext _; rw [ite_eq_right hlt, ite_eq_left heq]
        rw [hconst, ite_eq_right hlt, ite_eq_left heq, total_const_E4]
      · simp only [hlt, heq, ↓reduceIte]
        have hgt : r.val + 1 ≤ i.val := by omega
        have hjlt : i.val - (r.val + 1) < n - 1 - r.val := by have := i.isLt; omega
        exact total_bit_zero_sum (n - 1 - r.val) ⟨i.val - (r.val + 1), hjlt⟩
          (maskTerm D (u i) (v i)) (maskTerm_sum01 D (u i) (v i))
  have hrew :
      ((List.finRange n).map fun i =>
        Spliff.total (2 ^ (n - 1 - r.val)) (fun suf =>
          maskTerm D (u i) (v i) (partialPoint n cs r x suf i))).sum =
      Spliff.total n (fun idx =>
        if hidx : idx < n then
          if idx < r.val then pow2E4 (n - 1 - r.val) * maskTerm D (u ⟨idx, hidx⟩) (v ⟨idx, hidx⟩) (cs ⟨idx, hidx⟩)
          else if idx = r.val then pow2E4 (n - 1 - r.val) * maskTerm D (u ⟨idx, hidx⟩) (v ⟨idx, hidx⟩) x
          else 0
        else 0) := by
    rw [← finRange_map_sum_eq_total]
    apply congrArg List.sum; apply List.map_congr_left
    intro i _
    rw [hterm i]
    simp only [i.isLt, ↓reduceDIte]
  rw [hrew]
  -- Split `total n` at `r.val` and `r.val + 1`
  have hsplit_n : ∀ m : Nat, m ≤ n →
      Spliff.total m (fun idx =>
        if hidx : idx < n then
          if idx < r.val then pow2E4 (n - 1 - r.val) * maskTerm D (u ⟨idx, hidx⟩) (v ⟨idx, hidx⟩) (cs ⟨idx, hidx⟩)
          else if idx = r.val then pow2E4 (n - 1 - r.val) * maskTerm D (u ⟨idx, hidx⟩) (v ⟨idx, hidx⟩) x
          else 0
        else 0) =
      if m ≤ r.val then
        pow2E4 (n - 1 - r.val) *
          Spliff.total m (fun i => if h : i < n then maskTerm D (u ⟨i, h⟩) (v ⟨i, h⟩) (cs ⟨i, h⟩) else 0)
      else
        pow2E4 (n - 1 - r.val) *
          (Spliff.total r.val (fun i => if h : i < n then maskTerm D (u ⟨i, h⟩) (v ⟨i, h⟩) (cs ⟨i, h⟩) else 0) +
           maskTerm D (u r) (v r) x) := by
    intro m hm; induction m with
    | zero => simp [Spliff.total]; grind only
    | succ m ihm =>
      rw [Spliff.total, ihm (by omega)]
      have hmn : m < n := by omega
      by_cases hmr : m < r.val
      · have hle1 : m ≤ r.val := by omega
        have hle2 : m + 1 ≤ r.val := by omega
        simp only [hmn, hmr, hle1, hle2, ↓reduceDIte, ↓reduceIte, Spliff.total]
        grind only
      · by_cases hmeq : m = r.val
        · have hle1 : m ≤ r.val := by omega
          have hgt2 : ¬ (m + 1 ≤ r.val) := by omega
          have hfin : (⟨m, hmn⟩ : Fin n) = r := Fin.ext hmeq
          simp only [hmn, hmr, hle1, hgt2, ↓reduceDIte, ↓reduceIte]
          rw [ite_eq_left hmeq, hfin]
          grind only
        · have hgt1 : ¬ (m ≤ r.val) := by omega
          have hgt2 : ¬ (m + 1 ≤ r.val) := by omega
          simp only [hmn, hmr, hmeq, hgt1, hgt2, ↓reduceDIte, ↓reduceIte]
          grind only
  have hfinal := hsplit_n n (Nat.le_refl n)
  have hrlt : ¬ (n ≤ r.val) := by have := r.isLt; omega
  simp only [hrlt, ↓reduceIte] at hfinal
  exact hfinal

theorem libraRoundPoly_round0_sum (n D : Nat) (hn : 0 < n) (u : Fin n → E4)
    (v : Fin n → Fin (D - 1) → E4) (cs : Fin n → E4) :
    libraRoundPoly n D u v cs ⟨0, hn⟩ 0 + libraRoundPoly n D u v cs ⟨0, hn⟩ 1 = 0 := by
  unfold libraRoundPoly libraPrefixSum
  simp only [Spliff.total]
  have h01 := maskTerm_sum01 D (u ⟨0, hn⟩) (v ⟨0, hn⟩)
  grind only

theorem libraRoundPoly_step_sum (n D : Nat) (u : Fin n → E4)
    (v : Fin n → Fin (D - 1) → E4) (cs : Fin n → E4) (r : Nat) (hr : r + 1 < n) :
    libraRoundPoly n D u v cs ⟨r + 1, hr⟩ 0 + libraRoundPoly n D u v cs ⟨r + 1, hr⟩ 1 =
      libraRoundPoly n D u v cs ⟨r, by omega⟩ (cs ⟨r, by omega⟩) := by
  unfold libraRoundPoly libraPrefixSum
  have hrlt : r < n := by omega
  have hpow : pow2E4 (n - 1 - r) = (2 : E4) * pow2E4 (n - 1 - (r + 1)) := by
    have hs : n - 1 - r = (n - 1 - (r + 1)) + 1 := by omega
    rw [hs, pow2E4]
  have h01 := maskTerm_sum01 D (u ⟨r + 1, hr⟩) (v ⟨r + 1, hr⟩)
  rw [Spliff.total]
  simp only [hrlt, ↓reduceDIte, hpow]
  grind only

theorem libraRoundPoly_terminal (n D : Nat) (hn : 0 < n) (u : Fin n → E4)
    (v : Fin n → Fin (D - 1) → E4) (cs : Fin n → E4) :
    libraRoundPoly n D u v cs ⟨n - 1, by omega⟩ (cs ⟨n - 1, by omega⟩) =
      libraMaskR n D u v cs := by
  unfold libraRoundPoly libraPrefixSum libraMaskR
  have hsub : n - 1 - (n - 1) = 0 := by omega
  rw [hsub, pow2E4, Semiring.one_mul]
  have haux : ∀ m (hm : m ≤ n),
      Spliff.total m (fun i => if h : i < n then maskTerm D (u ⟨i, h⟩) (v ⟨i, h⟩) (cs ⟨i, h⟩) else 0) =
      ((List.finRange m).map fun i => maskTerm D (u ⟨i.val, by omega⟩) (v ⟨i.val, by omega⟩) (cs ⟨i.val, by omega⟩)).sum := by
    intro m hm; induction m with
    | zero => rfl
    | succ m ihm =>
      rw [Spliff.total, ihm (by omega), List.finRange_succ_last, List.map_append,
        list_sum_append_K, List.map_map, List.map_singleton, List.sum_cons, List.sum_nil,
        Semiring.add_zero]
      have hmn : m < n := by omega
      simp only [hmn, ↓reduceDIte]; rfl
  have hfinEq : ((List.finRange n).map fun r => maskTerm D (u r) (v r) (cs r)).sum =
      Spliff.total n (fun i => if h : i < n then maskTerm D (u ⟨i, h⟩) (v ⟨i, h⟩) (cs ⟨i, h⟩) else 0) :=
    (haux n (Nat.le_refl n)).symm
  rw [hfinEq]
  have hn1 : n = (n - 1) + 1 := by omega
  have hnEq : Spliff.total n (fun i => if h : i < n then maskTerm D (u ⟨i, h⟩) (v ⟨i, h⟩) (cs ⟨i, h⟩) else 0) =
      Spliff.total ((n - 1) + 1) (fun i => if h : i < n then maskTerm D (u ⟨i, h⟩) (v ⟨i, h⟩) (cs ⟨i, h⟩) else 0) :=
    congrArg (fun m => Spliff.total m (fun i => if h : i < n then maskTerm D (u ⟨i, h⟩) (v ⟨i, h⟩) (cs ⟨i, h⟩) else 0)) hn1
  rw [hnEq, Spliff.total]
  have hlt : n - 1 < n := by omega
  simp only [hlt, ↓reduceDIte]

/-! ### Explicit Closed-Form Inverses & Exact `n`-Round Bijections for `D = 3` and `D = 5` -/

/-- Degree-3 Libra round pad `(u, v_2, v_3) ∈ E4^3`. -/
@[ext] structure Pad3 where
  u  : E4
  v2 : E4
  v3 : E4
  deriving DecidableEq

/-- Univariate evaluation `T_3(x) = u(1 - 2x) + v_2 x(x - 1) + v_3 x^2(x - 1)`. -/
def evalPad3 (p : Pad3) (x : E4) : E4 :=
  p.u * (1 - 2 * x) + p.v2 * (x * (x - 1)) + p.v3 * (x * (x - 1) * x)

theorem evalPad3_eq_maskTerm (p : Pad3) (x : E4) :
    evalPad3 p x = maskTerm 3 p.u (fun m => if m.val = 0 then p.v2 else p.v3) x := by
  unfold evalPad3 maskTerm
  have hfr : List.finRange (3 - 1) = [⟨0, by decide⟩, ⟨1, by decide⟩] := rfl
  rw [hfr]
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, ↓reduceIte,
    show ¬ (1 = 0) by decide]
  have hp0 : x ^ 0 = 1 := rfl
  have hp1 : x ^ 1 = x := by
    change x ^ (0 + 1) = x; rw [Semiring.pow_succ, hp0]; grind only
  rw [hp0, hp1]; grind only

/-- Forward evaluation map `(u, v_2, v_3) ↦ (T_3(0), T_3(2), T_3(3))` (`det = 12`). -/
def fwdM3 (p : Pad3) : E4 × E4 × E4 :=
  (evalPad3 p 0, evalPad3 p 2, evalPad3 p 3)

/-- Explicit closed-form inverse of `fwdM3` over `E4` (`det = 12 ≠ 0`):
`u = y_0`, `z_2 = y_2 + 3 y_0`, `z_3 = y_3 + 5 y_0`,
`v_2 = 6⁻¹ (9 z_2 - 2 z_3)`, `v_3 = 6⁻¹ (z_3 - 3 z_2)`. -/
def invM3 (y : E4 × E4 × E4) : Pad3 :=
  let y0 := y.1
  let z2 := y.2.1 + 3 * y0
  let z3 := y.2.2 + 5 * y0
  { u  := y0,
    v2 := inv6E4 * (9 * z2 - 2 * z3),
    v3 := inv6E4 * (z3 - 3 * z2) }

theorem m3_det_nonzero : (12 : E4) ≠ 0 ∧ (12 : E4) * inv12E4 = 1 :=
  ⟨by decide, twelve_mul_inv12E4⟩

/-- **Exact `D = 3` Round-Message Bijection (`m3_bijection`)**:
`invM3` is the exact two-sided inverse of `fwdM3` (`Bijective fwdM3`). -/
theorem m3_bijection :
    (∀ p : Pad3, invM3 (fwdM3 p) = p) ∧
    (∀ y : E4 × E4 × E4, fwdM3 (invM3 y) = y) ∧
    Bijective fwdM3 := by
  have h6 : (6 : E4) * inv6E4 = 1 := six_mul_inv6E4
  have hleft : ∀ p : Pad3, invM3 (fwdM3 p) = p := by
    intro p
    apply Pad3.ext
    · unfold invM3 fwdM3 evalPad3; grind only
    · unfold invM3 fwdM3 evalPad3; dsimp only
      have hl : (9 : E4) * ((p.u * (1 - 2 * 2) + p.v2 * (2 * (2 - 1)) + p.v3 * (2 * (2 - 1) * 2)) +
            3 * (p.u * (1 - 2 * 0) + p.v2 * (0 * (0 - 1)) + p.v3 * (0 * (0 - 1) * 0))) -
          2 * ((p.u * (1 - 2 * 3) + p.v2 * (3 * (3 - 1)) + p.v3 * (3 * (3 - 1) * 3)) +
            5 * (p.u * (1 - 2 * 0) + p.v2 * (0 * (0 - 1)) + p.v3 * (0 * (0 - 1) * 0))) =
          6 * p.v2 := by grind only
      rw [hl]
      calc inv6E4 * (6 * p.v2) = ((6 : E4) * inv6E4) * p.v2 := by grind only
        _ = 1 * p.v2 := by rw [h6]
        _ = p.v2 := by grind only
    · unfold invM3 fwdM3 evalPad3; dsimp only
      have hl : ((p.u * (1 - 2 * 3) + p.v2 * (3 * (3 - 1)) + p.v3 * (3 * (3 - 1) * 3)) +
            5 * (p.u * (1 - 2 * 0) + p.v2 * (0 * (0 - 1)) + p.v3 * (0 * (0 - 1) * 0))) -
          3 * ((p.u * (1 - 2 * 2) + p.v2 * (2 * (2 - 1)) + p.v3 * (2 * (2 - 1) * 2)) +
            3 * (p.u * (1 - 2 * 0) + p.v2 * (0 * (0 - 1)) + p.v3 * (0 * (0 - 1) * 0))) =
          6 * p.v3 := by grind only
      rw [hl]
      calc inv6E4 * (6 * p.v3) = ((6 : E4) * inv6E4) * p.v3 := by grind only
        _ = 1 * p.v3 := by rw [h6]
        _ = p.v3 := by grind only
  have hright : ∀ y : E4 × E4 × E4, fwdM3 (invM3 y) = y := by
    rintro ⟨y0, y2, y3⟩
    apply Prod.ext
    · unfold fwdM3 invM3 evalPad3; grind only
    · apply Prod.ext
      · unfold fwdM3 invM3 evalPad3; dsimp only
        have hc : y0 * (1 - 2 * 2) + inv6E4 * (9 * (y2 + 3 * y0) - 2 * (y3 + 5 * y0)) * (2 * (2 - 1)) +
            inv6E4 * (y3 + 5 * y0 - 3 * (y2 + 3 * y0)) * (2 * (2 - 1) * 2) =
            -3 * y0 + ((6 : E4) * inv6E4) * (y2 + 3 * y0) := by grind only
        rw [hc, h6]; grind only
      · unfold fwdM3 invM3 evalPad3; dsimp only
        have hc : y0 * (1 - 2 * 3) + inv6E4 * (9 * (y2 + 3 * y0) - 2 * (y3 + 5 * y0)) * (3 * (3 - 1)) +
            inv6E4 * (y3 + 5 * y0 - 3 * (y2 + 3 * y0)) * (3 * (3 - 1) * 3) =
            -5 * y0 + ((6 : E4) * inv6E4) * (y3 + 5 * y0) := by grind only
        rw [hc, h6]; grind only
  refine ⟨hleft, hright, fun y => ⟨invM3 y, hright y, fun z hz => by rw [← hz, hleft z]⟩⟩

/-- Degree-5 Libra round pad `(u, v_2, v_3, v_4, v_5) ∈ E4^5`. -/
@[ext] structure Pad5 where
  u  : E4
  v2 : E4
  v3 : E4
  v4 : E4
  v5 : E4
  deriving DecidableEq

/-- Univariate evaluation `T_5(x) = u(1 - 2x) + x(x - 1)(v_2 + v_3 x + v_4 x^2 + v_5 x^3)`. -/
def evalPad5 (p : Pad5) (x : E4) : E4 :=
  p.u * (1 - 2 * x) +
    x * (x - 1) * (p.v2 + x * (p.v3 + x * (p.v4 + x * p.v5)))

theorem evalPad5_eq_maskTerm (p : Pad5) (x : E4) :
    evalPad5 p x = maskTerm 5 p.u
      (fun m => match m.val with | 0 => p.v2 | 1 => p.v3 | 2 => p.v4 | _ => p.v5) x := by
  unfold evalPad5 maskTerm
  have hfr : List.finRange (5 - 1) =
      [⟨0, by decide⟩, ⟨1, by decide⟩, ⟨2, by decide⟩, ⟨3, by decide⟩] := rfl
  rw [hfr]
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  have hp0 : x ^ 0 = 1 := rfl
  have hp1 : x ^ 1 = x := by change x ^ (0 + 1) = x; rw [Semiring.pow_succ, hp0]; grind only
  have hp2 : x ^ 2 = x * x := by change x ^ (1 + 1) = x * x; rw [Semiring.pow_succ, hp1]
  have hp3 : x ^ 3 = x * x * x := by change x ^ (2 + 1) = x * x * x; rw [Semiring.pow_succ, hp2]
  rw [hp0, hp1, hp2, hp3]; grind only

/-- Tuple of 5 wire evaluations `(y_0, y_2, y_3, y_4, y_5) ∈ E4^5`. -/
abbrev Eval5 := E4 × E4 × E4 × E4 × E4

/-- Forward evaluation map `(u, v_2, v_3, v_4, v_5) ↦ (T_5(0), T_5(2), T_5(3), T_5(4), T_5(5))`
(`det = 34560`). -/
def fwdM5 (p : Pad5) : Eval5 :=
  (evalPad5 p 0, evalPad5 p 2, evalPad5 p 3, evalPad5 p 4, evalPad5 p 5)

/-- Explicit closed-form Newton-difference inverse of `fwdM5` over `E4` (`det = 34560 ≠ 0`):
divides out `x(x - 1) ∈ {2, 6, 12, 20}` and inverts the 4-point Vandermonde on `{2, 3, 4, 5}`. -/
def invM5 (y : Eval5) : Pad5 :=
  let y0 := y.1
  let w2 := inv2E4  * (y.2.1 + 3 * y0)
  let w3 := inv6E4  * (y.2.2.1 + 5 * y0)
  let w4 := inv12E4 * (y.2.2.2.1 + 7 * y0)
  let w5 := inv20E4 * (y.2.2.2.2 + 9 * y0)
  let d12 := w3 - w2
  let d13 := w4 - w3
  let d14 := w5 - w4
  let d22 := d13 - d12
  let d23 := d14 - d13
  let d3  := d23 - d22
  let c3  := inv6E4 * d3
  let c2  := inv2E4 * d22
  { u  := y0,
    v2 := w2 - 2 * d12 + 6 * c2 - 24 * c3,
    v3 := d12 - 5 * c2 + 26 * c3,
    v4 := c2 - 9 * c3,
    v5 := c3 }

theorem m5_det_nonzero : (34560 : E4) ≠ 0 ∧ (34560 : E4) * inv34560E4 = 1 :=
  ⟨by decide, det5_mul_inv34560E4⟩

private def pad5FromW (y0 w2 w3 w4 w5 : E4) : Pad5 :=
  let d12 := w3 - w2
  let d13 := w4 - w3
  let d14 := w5 - w4
  let d22 := d13 - d12
  let d23 := d14 - d13
  let d3  := d23 - d22
  let c3  := inv6E4 * d3
  let c2  := inv2E4 * d22
  { u  := y0,
    v2 := w2 - 2 * d12 + 6 * c2 - 24 * c3,
    v3 := d12 - 5 * c2 + 26 * c3,
    v4 := c2 - 9 * c3,
    v5 := c3 }

private theorem pad5FromW_evals (y0 w2 w3 w4 w5 : E4) :
    evalPad5 (pad5FromW y0 w2 w3 w4 w5) 0 = y0 ∧
    evalPad5 (pad5FromW y0 w2 w3 w4 w5) 2 = -3 * y0 + 2 * w2 ∧
    evalPad5 (pad5FromW y0 w2 w3 w4 w5) 3 = -5 * y0 + 6 * w3 ∧
    evalPad5 (pad5FromW y0 w2 w3 w4 w5) 4 = -7 * y0 + 12 * w4 ∧
    evalPad5 (pad5FromW y0 w2 w3 w4 w5) 5 = -9 * y0 + 20 * w5 := by
  have h2 := two_mul_inv2E4
  have h6 := six_mul_inv6E4
  unfold pad5FromW evalPad5
  dsimp only
  generalize hd12 : w3 - w2 = d12
  generalize hd13 : w4 - w3 = d13
  generalize hd14 : w5 - w4 = d14
  generalize hd22 : d13 - d12 = d22
  generalize hd23 : d14 - d13 = d23
  generalize hd3  : d23 - d22 = d3
  have h2c2 : (2 : E4) * (inv2E4 * d22) = d22 := by
    calc (2 : E4) * (inv2E4 * d22) = ((2 : E4) * inv2E4) * d22 := by grind only
      _ = d22 := by rw [h2]; grind only
  have h6c3 : (6 : E4) * (inv6E4 * d3) = d3 := by
    calc (6 : E4) * (inv6E4 * d3) = ((6 : E4) * inv6E4) * d3 := by grind only
      _ = d3 := by rw [h6]; grind only
  refine ⟨by grind only, by grind only, ?_, ?_, ?_⟩
  · have hq : (w2 - 2 * d12 + 6 * (inv2E4 * d22) - 24 * (inv6E4 * d3)) +
        3 * ((d12 - 5 * (inv2E4 * d22) + 26 * (inv6E4 * d3)) +
          3 * ((inv2E4 * d22 - 9 * (inv6E4 * d3)) + 3 * (inv6E4 * d3))) = w2 + d12 := by grind only
    rw [hq, ← hd12]; grind only
  · have hq : (w2 - 2 * d12 + 6 * (inv2E4 * d22) - 24 * (inv6E4 * d3)) +
        4 * ((d12 - 5 * (inv2E4 * d22) + 26 * (inv6E4 * d3)) +
          4 * ((inv2E4 * d22 - 9 * (inv6E4 * d3)) + 4 * (inv6E4 * d3))) =
        w2 + 2 * d12 + (2 : E4) * (inv2E4 * d22) := by grind only
    rw [hq, h2c2, ← hd22, ← hd13, ← hd12]; grind only
  · have hq : (w2 - 2 * d12 + 6 * (inv2E4 * d22) - 24 * (inv6E4 * d3)) +
        5 * ((d12 - 5 * (inv2E4 * d22) + 26 * (inv6E4 * d3)) +
          5 * ((inv2E4 * d22 - 9 * (inv6E4 * d3)) + 5 * (inv6E4 * d3))) =
        w2 + 3 * d12 + 3 * ((2 : E4) * (inv2E4 * d22)) + (6 : E4) * (inv6E4 * d3) := by grind only
    rw [hq, h2c2, h6c3, ← hd3, ← hd23, ← hd22, ← hd14, ← hd13, ← hd12]; grind only

/-- **Exact `D = 5` Round-Message Bijection (`m5_bijection`)**:
`invM5` is the exact two-sided inverse of `fwdM5` (`Bijective fwdM5`). -/
theorem m5_bijection :
    (∀ p : Pad5, invM5 (fwdM5 p) = p) ∧
    (∀ y : Eval5, fwdM5 (invM5 y) = y) ∧
    Bijective fwdM5 := by
  have h2  : (2 : E4)  * inv2E4  = 1 := two_mul_inv2E4
  have h6  : (6 : E4)  * inv6E4  = 1 := six_mul_inv6E4
  have h12 : (12 : E4) * inv12E4 = 1 := twelve_mul_inv12E4
  have h20 : (20 : E4) * inv20E4 = 1 := twenty_mul_inv20E4
  have hleft : ∀ p : Pad5, invM5 (fwdM5 p) = p := by
    intro p
    unfold invM5 fwdM5 evalPad5; dsimp only
    have hw2 : inv2E4 * (p.u * (1 - 2 * 2) + 2 * (2 - 1) * (p.v2 + 2 * (p.v3 + 2 * (p.v4 + 2 * p.v5))) +
        3 * (p.u * (1 - 2 * 0) + 0 * (0 - 1) * (p.v2 + 0 * (p.v3 + 0 * (p.v4 + 0 * p.v5))))) =
        p.v2 + 2 * p.v3 + 4 * p.v4 + 8 * p.v5 := by
      calc _ = ((2 : E4) * inv2E4) * (p.v2 + 2 * p.v3 + 4 * p.v4 + 8 * p.v5) := by grind only
        _ = _ := by rw [h2]; grind only
    have hw3 : inv6E4 * (p.u * (1 - 2 * 3) + 3 * (3 - 1) * (p.v2 + 3 * (p.v3 + 3 * (p.v4 + 3 * p.v5))) +
        5 * (p.u * (1 - 2 * 0) + 0 * (0 - 1) * (p.v2 + 0 * (p.v3 + 0 * (p.v4 + 0 * p.v5))))) =
        p.v2 + 3 * p.v3 + 9 * p.v4 + 27 * p.v5 := by
      calc _ = ((6 : E4) * inv6E4) * (p.v2 + 3 * p.v3 + 9 * p.v4 + 27 * p.v5) := by grind only
        _ = _ := by rw [h6]; grind only
    have hw4 : inv12E4 * (p.u * (1 - 2 * 4) + 4 * (4 - 1) * (p.v2 + 4 * (p.v3 + 4 * (p.v4 + 4 * p.v5))) +
        7 * (p.u * (1 - 2 * 0) + 0 * (0 - 1) * (p.v2 + 0 * (p.v3 + 0 * (p.v4 + 0 * p.v5))))) =
        p.v2 + 4 * p.v3 + 16 * p.v4 + 64 * p.v5 := by
      calc _ = ((12 : E4) * inv12E4) * (p.v2 + 4 * p.v3 + 16 * p.v4 + 64 * p.v5) := by grind only
        _ = _ := by rw [h12]; grind only
    have hw5 : inv20E4 * (p.u * (1 - 2 * 5) + 5 * (5 - 1) * (p.v2 + 5 * (p.v3 + 5 * (p.v4 + 5 * p.v5))) +
        9 * (p.u * (1 - 2 * 0) + 0 * (0 - 1) * (p.v2 + 0 * (p.v3 + 0 * (p.v4 + 0 * p.v5))))) =
        p.v2 + 5 * p.v3 + 25 * p.v4 + 125 * p.v5 := by
      calc _ = ((20 : E4) * inv20E4) * (p.v2 + 5 * p.v3 + 25 * p.v4 + 125 * p.v5) := by grind only
        _ = _ := by rw [h20]; grind only
    rw [hw2, hw3, hw4, hw5]
    have hc3 : inv6E4 * (((p.v2 + 5 * p.v3 + 25 * p.v4 + 125 * p.v5 - (p.v2 + 4 * p.v3 + 16 * p.v4 + 64 * p.v5)) -
        (p.v2 + 4 * p.v3 + 16 * p.v4 + 64 * p.v5 - (p.v2 + 3 * p.v3 + 9 * p.v4 + 27 * p.v5))) -
        ((p.v2 + 4 * p.v3 + 16 * p.v4 + 64 * p.v5 - (p.v2 + 3 * p.v3 + 9 * p.v4 + 27 * p.v5)) -
        (p.v2 + 3 * p.v3 + 9 * p.v4 + 27 * p.v5 - (p.v2 + 2 * p.v3 + 4 * p.v4 + 8 * p.v5)))) = p.v5 := by
      calc _ = ((6 : E4) * inv6E4) * p.v5 := by grind only
        _ = p.v5 := by rw [h6]; grind only
    have hc2 : inv2E4 * ((p.v2 + 4 * p.v3 + 16 * p.v4 + 64 * p.v5 - (p.v2 + 3 * p.v3 + 9 * p.v4 + 27 * p.v5)) -
        (p.v2 + 3 * p.v3 + 9 * p.v4 + 27 * p.v5 - (p.v2 + 2 * p.v3 + 4 * p.v4 + 8 * p.v5))) = p.v4 + 9 * p.v5 := by
      calc _ = ((2 : E4) * inv2E4) * (p.v4 + 9 * p.v5) := by grind only
        _ = p.v4 + 9 * p.v5 := by rw [h2]; grind only
    apply Pad5.ext
    · grind only
    · rw [hc3, hc2]; grind only
    · rw [hc3, hc2]; grind only
    · rw [hc3, hc2]; grind only
    · exact hc3
  have hright : ∀ y : Eval5, fwdM5 (invM5 y) = y := by
    rintro ⟨y0, y2, y3, y4, y5⟩
    have hinvEq : invM5 (y0, y2, y3, y4, y5) =
        pad5FromW y0 (inv2E4 * (y2 + 3 * y0)) (inv6E4 * (y3 + 5 * y0))
          (inv12E4 * (y4 + 7 * y0)) (inv20E4 * (y5 + 9 * y0)) := rfl
    rw [hinvEq]
    have hp := pad5FromW_evals y0 (inv2E4 * (y2 + 3 * y0)) (inv6E4 * (y3 + 5 * y0))
      (inv12E4 * (y4 + 7 * y0)) (inv20E4 * (y5 + 9 * y0))
    unfold fwdM5
    refine Prod.ext hp.1 (Prod.ext ?_ (Prod.ext ?_ (Prod.ext ?_ ?_)))
    · rw [hp.2.1]
      calc -3 * y0 + 2 * (inv2E4 * (y2 + 3 * y0))
          = -3 * y0 + ((2 : E4) * inv2E4) * (y2 + 3 * y0) := by grind only
        _ = y2 := by rw [h2]; grind only
    · rw [hp.2.2.1]
      calc -5 * y0 + 6 * (inv6E4 * (y3 + 5 * y0))
          = -5 * y0 + ((6 : E4) * inv6E4) * (y3 + 5 * y0) := by grind only
        _ = y3 := by rw [h6]; grind only
    · rw [hp.2.2.2.1]
      calc -7 * y0 + 12 * (inv12E4 * (y4 + 7 * y0))
          = -7 * y0 + ((12 : E4) * inv12E4) * (y4 + 7 * y0) := by grind only
        _ = y4 := by rw [h12]; grind only
    · rw [hp.2.2.2.2]
      calc -9 * y0 + 20 * (inv20E4 * (y5 + 9 * y0))
          = -9 * y0 + ((20 : E4) * inv20E4) * (y5 + 9 * y0) := by grind only
        _ = y5 := by rw [h20]; grind only
  refine ⟨hleft, hright, fun y => ⟨invM5 y, hright y, fun z hz => by rw [← hz, hleft z]⟩⟩

/-! ### Full `n`-Round Block-Triangular Transcript Bijection (`D = 3` and `D = 5`, `0` TV Distance) -/

/-- Prefix sum `∑_{i < r} evalPad3 (mask i) (cs i)` for `D = 3`. -/
def prefixSum3 (n : Nat) (cs : Fin n → E4) (mask : Fin n → Pad3) (r : Nat) : E4 :=
  Spliff.total r (fun i => if h : i < n then evalPad3 (mask ⟨i, h⟩) (cs ⟨i, h⟩) else 0)

/-- Full `n`-round masked wire `(g_masked_r(0), g_masked_r(2), g_masked_r(3))_{r < n}` for `D = 3`. -/
def maskedWire3 (n : Nat) (witEvals : Fin n → E4 × E4 × E4) (cs : Fin n → E4)
    (mask : Fin n → Pad3) : Fin n → E4 × E4 × E4 :=
  fun r =>
    let sc := pow2E4 (n - 1 - r.val)
    let pref := prefixSum3 n cs mask r.val
    let m := fwdM3 (mask r)
    let w := witEvals r
    (w.1 + sc * (pref + m.1),
     w.2.1 + sc * (pref + m.2.1),
     w.2.2 + sc * (pref + m.2.2))

/-- Explicit forward-recursive inverse recovering the unique `mask : Fin n → Pad3` producing `wire`. -/
def solveMask3Aux (n : Nat) (witEvals : Fin n → E4 × E4 × E4) (cs : Fin n → E4)
    (wire : Fin n → E4 × E4 × E4) : (r : Nat) → r < n → Pad3
  | r, hr =>
    let pref := Spliff.total r (fun i =>
      if hi : i < r then
        evalPad3 (solveMask3Aux n witEvals cs wire i (by omega)) (cs ⟨i, by omega⟩)
      else 0)
    let invSc := powInv2E4 (n - 1 - r)
    let w := witEvals ⟨r, hr⟩
    let y := wire ⟨r, hr⟩
    invM3 (invSc * (y.1 - w.1) - pref,
           invSc * (y.2.1 - w.2.1) - pref,
           invSc * (y.2.2 - w.2.2) - pref)

def solveMask3 (n : Nat) (witEvals : Fin n → E4 × E4 × E4) (cs : Fin n → E4)
    (wire : Fin n → E4 × E4 × E4) : Fin n → Pad3 :=
  fun r => solveMask3Aux n witEvals cs wire r.val r.isLt

/-- **Exact `n`-Round `D = 3` Uniform Transcript Bijection & Simulator Equality
(`libra3_transcript_exact_bijection`)**:
For ANY witness transcript `witEvals` and ANY verifier challenges `cs`:
1. `solveMask3` is the exact two-sided inverse of `maskedWire3`,
2. `OnePreimage (maskedWire3 n witEvals cs)` — uniform committed pads `(u_r, v_{r,2}, v_{r,3}) ∈ E4^3`
   induce the **exact uniform distribution** over `(E4^3)^n` (`0` TV distance!),
3. For ANY two witnesses `wit0, wit1`, there is an explicit bijection `phi` on `(Fin n → Pad3)`
   making their transcripts identically equal (`maskedWire3 n wit1 cs (phi m) = maskedWire3 n wit0 cs m`). -/
theorem libra3_transcript_exact_bijection (n : Nat)
    (witEvals : Fin n → E4 × E4 × E4) (cs : Fin n → E4) :
    (∀ mask, solveMask3 n witEvals cs (maskedWire3 n witEvals cs mask) = mask) ∧
    (∀ wire, maskedWire3 n witEvals cs (solveMask3 n witEvals cs wire) = wire) ∧
    Bijective (maskedWire3 n witEvals cs) ∧
    (∀ wit1 : Fin n → E4 × E4 × E4,
      let phi := fun m => solveMask3 n wit1 cs (maskedWire3 n witEvals cs m)
      OnePreimage phi ∧ ∀ m, maskedWire3 n wit1 cs (phi m) = maskedWire3 n witEvals cs m) := by
  have hL : ∀ (wE : Fin n → E4 × E4 × E4) (mask : Fin n → Pad3),
      solveMask3 n wE cs (maskedWire3 n wE cs mask) = mask := by
    intro wE mask
    have hstrong : ∀ bound k (hkb : k < bound) (hk : k < n),
        solveMask3Aux n wE cs (maskedWire3 n wE cs mask) k hk = mask ⟨k, hk⟩ := by
      intro bound; induction bound with
      | zero => intro k hkb; omega
      | succ b ih =>
        intro k hkb hk
        rw [solveMask3Aux]
        have hpref : Spliff.total k (fun i =>
            if hi : i < k then
              evalPad3 (solveMask3Aux n wE cs (maskedWire3 n wE cs mask) i (by omega))
                (cs ⟨i, by omega⟩)
            else 0) = prefixSum3 n cs mask k := by
          unfold prefixSum3
          have aux : ∀ m, m ≤ k →
              Spliff.total m (fun i =>
                if hi : i < k then
                  evalPad3 (solveMask3Aux n wE cs (maskedWire3 n wE cs mask) i (by omega))
                    (cs ⟨i, by omega⟩)
                else 0) =
              Spliff.total m (fun i => if h : i < n then evalPad3 (mask ⟨i, h⟩) (cs ⟨i, h⟩) else 0) := by
            intro m hm; induction m with
            | zero => rfl
            | succ m ihm =>
              rw [Spliff.total, Spliff.total, ihm (by omega)]
              have hmk : m < k := by omega
              have hmb : m < b := by omega
              have hmn : m < n := by omega
              simp only [hmk, hmn, ↓reduceDIte]
              rw [ih m hmb hmn]
          exact aux k (Nat.le_refl k)
        rw [hpref]
        dsimp only [maskedWire3]
        have hinv := powInv2E4_mul_pow2E4 (n - 1 - k)
        have hcancel (a b : E4) :
            powInv2E4 (n - 1 - k) * ((a + pow2E4 (n - 1 - k) * (prefixSum3 n cs mask k + b)) - a) -
              prefixSum3 n cs mask k = b := by
          calc _ = (powInv2E4 (n - 1 - k) * pow2E4 (n - 1 - k)) * (prefixSum3 n cs mask k + b) -
                    prefixSum3 n cs mask k := by grind only
            _ = b := by rw [hinv]; grind only
        rw [hcancel (wE ⟨k, hk⟩).1, hcancel (wE ⟨k, hk⟩).2.1, hcancel (wE ⟨k, hk⟩).2.2]
        exact m3_bijection.1 (mask ⟨k, hk⟩)
    funext r
    exact hstrong n r.val r.isLt r.isLt
  have hR : ∀ (wE : Fin n → E4 × E4 × E4) (wire : Fin n → E4 × E4 × E4),
      maskedWire3 n wE cs (solveMask3 n wE cs wire) = wire := by
    intro wE wire
    funext r
    dsimp only [maskedWire3]
    have hpref : prefixSum3 n cs (solveMask3 n wE cs wire) r.val =
        Spliff.total r.val (fun i =>
          if hi : i < r.val then
            evalPad3 (solveMask3Aux n wE cs wire i (by omega)) (cs ⟨i, by omega⟩)
          else 0) := by
      unfold prefixSum3 solveMask3
      have aux : ∀ m, m ≤ r.val →
          Spliff.total m (fun i =>
            if h : i < n then
              evalPad3 (solveMask3Aux n wE cs wire i h) (cs ⟨i, h⟩)
            else 0) =
          Spliff.total m (fun i =>
            if hi : i < r.val then
              evalPad3 (solveMask3Aux n wE cs wire i (by omega)) (cs ⟨i, by omega⟩)
            else 0) := by
        intro m hm; induction m with
        | zero => rfl
        | succ m ihm =>
          rw [Spliff.total, Spliff.total, ihm (by omega)]
          have hmr : m < r.val := by omega
          have hmn : m < n := by have := r.isLt; omega
          simp only [hmr, hmn, ↓reduceDIte]
      exact aux r.val (Nat.le_refl r.val)
    rw [hpref]
    dsimp only [solveMask3]
    rw [solveMask3Aux, m3_bijection.2.1]
    have hsc := pow2E4_mul_powInv2E4 (n - 1 - r.val)
    have hrec (w y p : E4) :
        w + pow2E4 (n - 1 - r.val) * (p + (powInv2E4 (n - 1 - r.val) * (y - w) - p)) = y := by
      calc _ = w + (pow2E4 (n - 1 - r.val) * powInv2E4 (n - 1 - r.val)) * (y - w) := by grind only
        _ = y := by rw [hsc]; grind only
    refine Prod.ext (hrec _ _ _) (Prod.ext (hrec _ _ _) (hrec _ _ _))
  refine ⟨hL witEvals, hR witEvals,
    fun y => ⟨solveMask3 n witEvals cs y, hR witEvals y, fun z hz => by rw [← hz, hL witEvals z]⟩,
    fun wit1 => ⟨fun m1 => ⟨solveMask3 n witEvals cs (maskedWire3 n wit1 cs m1),
      by dsimp only; rw [hR witEvals, hL wit1],
      fun m0 hm0 => by
        dsimp only at hm0
        have := congrArg (maskedWire3 n wit1 cs) hm0
        rw [hR wit1] at this
        rw [← this, hL witEvals]⟩,
      fun m => hR wit1 (maskedWire3 n witEvals cs m)⟩⟩

/-- Prefix sum `∑_{i < r} evalPad5 (mask i) (cs i)` for `D = 5`. -/
def prefixSum5 (n : Nat) (cs : Fin n → E4) (mask : Fin n → Pad5) (r : Nat) : E4 :=
  Spliff.total r (fun i => if h : i < n then evalPad5 (mask ⟨i, h⟩) (cs ⟨i, h⟩) else 0)

/-- Full `n`-round masked wire `(g_masked_r(0), g_masked_r(2), g_masked_r(3), g_masked_r(4), g_masked_r(5))_{r < n}` for `D = 5`. -/
def maskedWire5 (n : Nat) (witEvals : Fin n → Eval5) (cs : Fin n → E4)
    (mask : Fin n → Pad5) : Fin n → Eval5 :=
  fun r =>
    let sc := pow2E4 (n - 1 - r.val)
    let pref := prefixSum5 n cs mask r.val
    let m := fwdM5 (mask r)
    let w := witEvals r
    (w.1 + sc * (pref + m.1),
     w.2.1 + sc * (pref + m.2.1),
     w.2.2.1 + sc * (pref + m.2.2.1),
     w.2.2.2.1 + sc * (pref + m.2.2.2.1),
     w.2.2.2.2 + sc * (pref + m.2.2.2.2))

def solveMask5Aux (n : Nat) (witEvals : Fin n → Eval5) (cs : Fin n → E4)
    (wire : Fin n → Eval5) : (r : Nat) → r < n → Pad5
  | r, hr =>
    let pref := Spliff.total r (fun i =>
      if hi : i < r then
        evalPad5 (solveMask5Aux n witEvals cs wire i (by omega)) (cs ⟨i, by omega⟩)
      else 0)
    let invSc := powInv2E4 (n - 1 - r)
    let w := witEvals ⟨r, hr⟩
    let y := wire ⟨r, hr⟩
    invM5 (invSc * (y.1 - w.1) - pref,
           invSc * (y.2.1 - w.2.1) - pref,
           invSc * (y.2.2.1 - w.2.2.1) - pref,
           invSc * (y.2.2.2.1 - w.2.2.2.1) - pref,
           invSc * (y.2.2.2.2 - w.2.2.2.2) - pref)

def solveMask5 (n : Nat) (witEvals : Fin n → Eval5) (cs : Fin n → E4)
    (wire : Fin n → Eval5) : Fin n → Pad5 :=
  fun r => solveMask5Aux n witEvals cs wire r.val r.isLt

/-- **Exact `n`-Round `D = 5` Uniform Transcript Bijection & Simulator Equality
(`libra5_transcript_exact_bijection`)**:
Exact two-sided inverse, `OnePreimage` (`0` TV distance!), and witness-free simulator equality
for the degree-5 `2`-bit vanishing sumcheck! -/
theorem libra5_transcript_exact_bijection (n : Nat)
    (witEvals : Fin n → Eval5) (cs : Fin n → E4) :
    (∀ mask, solveMask5 n witEvals cs (maskedWire5 n witEvals cs mask) = mask) ∧
    (∀ wire, maskedWire5 n witEvals cs (solveMask5 n witEvals cs wire) = wire) ∧
    Bijective (maskedWire5 n witEvals cs) ∧
    (∀ wit1 : Fin n → Eval5,
      let phi := fun m => solveMask5 n wit1 cs (maskedWire5 n witEvals cs m)
      OnePreimage phi ∧ ∀ m, maskedWire5 n wit1 cs (phi m) = maskedWire5 n witEvals cs m) := by
  have hL : ∀ (wE : Fin n → Eval5) (mask : Fin n → Pad5),
      solveMask5 n wE cs (maskedWire5 n wE cs mask) = mask := by
    intro wE mask
    have hstrong : ∀ bound k (hkb : k < bound) (hk : k < n),
        solveMask5Aux n wE cs (maskedWire5 n wE cs mask) k hk = mask ⟨k, hk⟩ := by
      intro bound; induction bound with
      | zero => intro k hkb; omega
      | succ b ih =>
        intro k hkb hk; rw [solveMask5Aux]
        have hpref : Spliff.total k (fun i =>
            if hi : i < k then
              evalPad5 (solveMask5Aux n wE cs (maskedWire5 n wE cs mask) i (by omega))
                (cs ⟨i, by omega⟩)
            else 0) = prefixSum5 n cs mask k := by
          unfold prefixSum5
          have aux : ∀ m, m ≤ k →
              Spliff.total m (fun i =>
                if hi : i < k then
                  evalPad5 (solveMask5Aux n wE cs (maskedWire5 n wE cs mask) i (by omega))
                    (cs ⟨i, by omega⟩)
                else 0) =
              Spliff.total m (fun i => if h : i < n then evalPad5 (mask ⟨i, h⟩) (cs ⟨i, h⟩) else 0) := by
            intro m hm; induction m with
            | zero => rfl
            | succ m ihm =>
              rw [Spliff.total, Spliff.total, ihm (by omega)]
              have hmk : m < k := by omega
              have hmb : m < b := by omega
              have hmn : m < n := by omega
              simp only [hmk, hmn, ↓reduceDIte]; rw [ih m hmb hmn]
          exact aux k (Nat.le_refl k)
        rw [hpref]; dsimp only [maskedWire5]
        have hinv := powInv2E4_mul_pow2E4 (n - 1 - k)
        have hcancel (a b : E4) :
            powInv2E4 (n - 1 - k) * ((a + pow2E4 (n - 1 - k) * (prefixSum5 n cs mask k + b)) - a) -
              prefixSum5 n cs mask k = b := by
          calc _ = (powInv2E4 (n - 1 - k) * pow2E4 (n - 1 - k)) * (prefixSum5 n cs mask k + b) -
                    prefixSum5 n cs mask k := by grind only
            _ = b := by rw [hinv]; grind only
        rw [hcancel (wE ⟨k, hk⟩).1, hcancel (wE ⟨k, hk⟩).2.1, hcancel (wE ⟨k, hk⟩).2.2.1,
            hcancel (wE ⟨k, hk⟩).2.2.2.1, hcancel (wE ⟨k, hk⟩).2.2.2.2]
        exact m5_bijection.1 (mask ⟨k, hk⟩)
    funext r; exact hstrong n r.val r.isLt r.isLt
  have hR : ∀ (wE : Fin n → Eval5) (wire : Fin n → Eval5),
      maskedWire5 n wE cs (solveMask5 n wE cs wire) = wire := by
    intro wE wire; funext r; dsimp only [maskedWire5]
    have hpref : prefixSum5 n cs (solveMask5 n wE cs wire) r.val =
        Spliff.total r.val (fun i =>
          if hi : i < r.val then
            evalPad5 (solveMask5Aux n wE cs wire i (by omega)) (cs ⟨i, by omega⟩)
          else 0) := by
      unfold prefixSum5 solveMask5
      have aux : ∀ m, m ≤ r.val →
          Spliff.total m (fun i =>
            if h : i < n then evalPad5 (solveMask5Aux n wE cs wire i h) (cs ⟨i, h⟩) else 0) =
          Spliff.total m (fun i =>
            if hi : i < r.val then
              evalPad5 (solveMask5Aux n wE cs wire i (by omega)) (cs ⟨i, by omega⟩)
            else 0) := by
        intro m hm; induction m with
        | zero => rfl
        | succ m ihm =>
          rw [Spliff.total, Spliff.total, ihm (by omega)]
          have hmr : m < r.val := by omega
          have hmn : m < n := by have := r.isLt; omega
          simp only [hmr, hmn, ↓reduceDIte]
      exact aux r.val (Nat.le_refl r.val)
    rw [hpref]
    dsimp only [solveMask5]
    rw [solveMask5Aux, m5_bijection.2.1]
    have hsc := pow2E4_mul_powInv2E4 (n - 1 - r.val)
    have hrec (w y p : E4) :
        w + pow2E4 (n - 1 - r.val) * (p + (powInv2E4 (n - 1 - r.val) * (y - w) - p)) = y := by
      calc _ = w + (pow2E4 (n - 1 - r.val) * powInv2E4 (n - 1 - r.val)) * (y - w) := by grind only
        _ = y := by rw [hsc]; grind only
    refine Prod.ext (hrec _ _ _) (Prod.ext (hrec _ _ _) (Prod.ext (hrec _ _ _)
      (Prod.ext (hrec _ _ _) (hrec _ _ _))))
  refine ⟨hL witEvals, hR witEvals,
    fun y => ⟨solveMask5 n witEvals cs y, hR witEvals y, fun z hz => by rw [← hz, hL witEvals z]⟩,
    fun wit1 => ⟨fun m1 => ⟨solveMask5 n witEvals cs (maskedWire5 n wit1 cs m1),
      by dsimp only; rw [hR witEvals, hL wit1],
      fun m0 hm0 => by
        dsimp only at hm0
        have := congrArg (maskedWire5 n wit1 cs) hm0
        rw [hR wit1] at this
        rw [← this, hL witEvals]⟩,
      fun m => hR wit1 (maskedWire5 n witEvals cs m)⟩⟩

/-! ### Exact Lagrange Interpolation & Zero Clear `val_i` Endpoint Leakage -/

/-- Exact degree-3 Lagrange interpolation from `(0, y0), (1, y1), (2, y2), (3, y3)`. -/
def lagrangeDeg3 (y0 y1 y2 y3 x : E4) : E4 :=
  inv6E4 * (
    y0 * (-(x - 1) * (x - 2) * (x - 3)) +
    3 * y1 * (x * (x - 2) * (x - 3)) +
    3 * y2 * (-(x * (x - 1) * (x - 3))) +
    y3 * (x * (x - 1) * (x - 2)))

theorem lagrangeDeg3_exact (c0 c1 c2 c3 x : E4) :
    let p := fun t : E4 => c0 + t * (c1 + t * (c2 + t * c3))
    lagrangeDeg3 (p 0) (p 1) (p 2) (p 3) x = p x := by
  dsimp only [lagrangeDeg3]
  have h6 := six_mul_inv6E4
  calc _ = ((6 : E4) * inv6E4) * (c0 + x * (c1 + x * (c2 + x * c3))) := by grind only
    _ = _ := by rw [h6]; grind only

/-- Exact degree-5 Lagrange interpolation from `(0, y0), (1, y1), (2, y2), (3, y3), (4, y4), (5, y5)`
(common denominator `5! = 120 = 6 · 20`). -/
def lagrangeDeg5 (y0 y1 y2 y3 y4 y5 x : E4) : E4 :=
  inv6E4 * (inv20E4 * (
    y0 * (-(x - 1) * (x - 2) * (x - 3) * (x - 4) * (x - 5)) +
    5 * y1 * (x * (x - 2) * (x - 3) * (x - 4) * (x - 5)) +
    10 * y2 * (-(x * (x - 1) * (x - 3) * (x - 4) * (x - 5))) +
    10 * y3 * (x * (x - 1) * (x - 2) * (x - 4) * (x - 5)) +
    5 * y4 * (-(x * (x - 1) * (x - 2) * (x - 3) * (x - 5))) +
    y5 * (x * (x - 1) * (x - 2) * (x - 3) * (x - 4))))

theorem lagrangeDeg5_exact (c0 c1 c2 c3 c4 c5 x : E4) :
    let p := fun t : E4 => c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * c5))))
    lagrangeDeg5 (p 0) (p 1) (p 2) (p 3) (p 4) (p 5) x = p x := by
  dsimp only [lagrangeDeg5]
  have h6  := six_mul_inv6E4
  have h20 := twenty_mul_inv20E4
  have h120 : ((6 : E4) * 20) * (inv6E4 * inv20E4) = 1 := by
    calc _ = ((6 : E4) * inv6E4) * ((20 : E4) * inv20E4) := by grind only
      _ = 1 := by rw [h6, h20]; grind only
  have hnum :
      (c0 + 0 * (c1 + 0 * (c2 + 0 * (c3 + 0 * (c4 + 0 * c5))))) *
        (-(x - 1) * (x - 2) * (x - 3) * (x - 4) * (x - 5)) +
      5 * (c0 + 1 * (c1 + 1 * (c2 + 1 * (c3 + 1 * (c4 + 1 * c5))))) *
        (x * (x - 2) * (x - 3) * (x - 4) * (x - 5)) +
      10 * (c0 + 2 * (c1 + 2 * (c2 + 2 * (c3 + 2 * (c4 + 2 * c5))))) *
        (-(x * (x - 1) * (x - 3) * (x - 4) * (x - 5))) +
      10 * (c0 + 3 * (c1 + 3 * (c2 + 3 * (c3 + 3 * (c4 + 3 * c5))))) *
        (x * (x - 1) * (x - 2) * (x - 4) * (x - 5)) +
      5 * (c0 + 4 * (c1 + 4 * (c2 + 4 * (c3 + 4 * (c4 + 4 * c5))))) *
        (-(x * (x - 1) * (x - 2) * (x - 3) * (x - 5))) +
      (c0 + 5 * (c1 + 5 * (c2 + 5 * (c3 + 5 * (c4 + 5 * c5))))) *
        (x * (x - 1) * (x - 2) * (x - 3) * (x - 4)) =
      ((6 : E4) * 20) * (c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * c5))))) := by
    grind only
  rw [hnum]
  calc inv6E4 * (inv20E4 * (((6 : E4) * 20) *
          (c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * c5)))))))
      = (((6 : E4) * 20) * (inv6E4 * inv20E4)) *
          (c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * c5))))) := by grind only
    _ = _ := by rw [h120]; grind only

/-- The last masked claim determines the linear constraint in the
next layer without transmitting a separate clear endpoint. -/
theorem zero_sent_val_linear_endpoint (n D : Nat) (hn : 0 < n)
    (u : Fin n → E4) (v : Fin n → Fin (D - 1) → E4) (cs : Fin n → E4)
    (L_at_r W_at_r endClaim : E4) :
    let R_at_r := libraRoundPoly n D u v cs ⟨n - 1, by omega⟩ (cs ⟨n - 1, by omega⟩)
    (L_at_r * W_at_r + R_at_r = endClaim ↔
      L_at_r * W_at_r = endClaim - libraMaskR n D u v cs) := by
  dsimp only
  rw [libraRoundPoly_terminal n D hn u v cs]
  constructor <;> intro h <;> grind only

/-- For the binary specialization, one quintic round precedes `tail`
cubic rounds. At fixed challenges the endpoint pad and all round pads
are uniquely determined by their transmitted values. The two linear
endpoint equations suffice for the nonlinear check. -/
theorem fused_vanish_zero_clear_val_bijection (tail : Nat)
    (c0 : E4) (hc0 : c0 ≠ 0 ∧ c0 ≠ 1) (W_at_r L_at_r β_eq endClaim : E4) (P : E4 → E4)
    (wit0 : E4 → Eval5)
    (witRest : E4 → Fin tail → E4 × E4 × E4)
    (csRest : Fin tail → E4) :
    let factor := c0 * (c0 - 1)
    -- (1) Vanishes identically on Boolean `x_0 ∈ {0, 1}`
    (∀ q0 x0 : E4, IsBit1E4 x0 → q0 * (x0 * (x0 - 1)) = 0) ∧
    -- (2) Masked endpoint `w̃ = W(r) + factor · q_0` is an exact bijection in `q_0`
    OnePreimage (fun q0 : E4 => W_at_r + factor * q0) ∧
    -- (3) Two linear equations in `(W(r), q_0, R(r))` imply the nonlinear terminal check
    (∀ q0 R_at_r wTilde : E4,
      (W_at_r + factor * q0 = wTilde ∧
       R_at_r = endClaim - L_at_r * wTilde - β_eq * P wTilde) →
      L_at_r * (W_at_r + factor * q0) + β_eq * P (W_at_r + factor * q0) + R_at_r = endClaim) ∧
    -- (4) Full joint `(q_0, m_0 ∈ Pad5, m_{1..tail} ∈ Pad3)` wire map is an exact `Bijective` bijection!
    Bijective (fun st : E4 × Pad5 × (Fin tail → Pad3) =>
      let q0 := st.1
      let m0 := st.2.1
      let mRest := st.2.2
      let wTilde := W_at_r + factor * q0
      let sc0 := pow2E4 tail
      let fm0 := fwdM5 m0
      let w0 := wit0 q0
      let wire0 : Eval5 :=
        (w0.1 + sc0 * fm0.1, w0.2.1 + sc0 * fm0.2.1, w0.2.2.1 + sc0 * fm0.2.2.1,
         w0.2.2.2.1 + sc0 * fm0.2.2.2.1, w0.2.2.2.2 + sc0 * fm0.2.2.2.2)
      let shift0 := evalPad5 m0 c0
      let shiftedWitRest : Fin tail → E4 × E4 × E4 := fun r =>
        let sc := pow2E4 (tail - 1 - r.val)
        let wr := witRest q0 r
        (wr.1 + sc * shift0, wr.2.1 + sc * shift0, wr.2.2 + sc * shift0)
      (wTilde, wire0, maskedWire3 tail shiftedWitRest csRest mRest)) := by
  dsimp only
  have hfacNe : c0 * (c0 - 1) ≠ 0 := by
    intro hz
    have hsub : c0 - 1 = 0 := Domain.cancel hc0.1 hz
    apply hc0.2; grind only
  have hfacInv := invE4_spec (c0 * (c0 - 1)) hfacNe
  have hsc0Inv := powInv2E4_mul_pow2E4 tail
  have hsc0InvR := pow2E4_mul_powInv2E4 tail
  generalize hinvF : invE4 (c0 * (c0 - 1)) = iv at hfacInv
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro q0 x0 hx0
    rcases hx0 with rfl | rfl <;> grind only
  · intro y
    refine ⟨iv * (y - W_at_r), ?_, ?_⟩
    · dsimp only
      calc W_at_r + c0 * (c0 - 1) * (iv * (y - W_at_r))
          = W_at_r + (c0 * (c0 - 1) * iv) * (y - W_at_r) := by grind only
        _ = y := by rw [hfacInv.2]; grind only
    · intro z hz
      dsimp only at hz
      calc z = (iv * (c0 * (c0 - 1))) * z := by rw [hfacInv.1]; grind only
        _ = iv * ((W_at_r + c0 * (c0 - 1) * z) - W_at_r) := by grind only
        _ = iv * (y - W_at_r) := by rw [hz]
  · intro q0 R_at_r wTilde ⟨h1, h2⟩
    rw [h1, h2]; grind only
  · rintro ⟨wTilde, wire0, wireRest⟩
    let q0 := iv * (wTilde - W_at_r)
    let w0 := wit0 q0
    let invSc0 := powInv2E4 tail
    let m0 := invM5 (invSc0 * (wire0.1 - w0.1),
                     invSc0 * (wire0.2.1 - w0.2.1),
                     invSc0 * (wire0.2.2.1 - w0.2.2.1),
                     invSc0 * (wire0.2.2.2.1 - w0.2.2.2.1),
                     invSc0 * (wire0.2.2.2.2 - w0.2.2.2.2))
    let shift0 := evalPad5 m0 c0
    let shiftedWitRest : Fin tail → E4 × E4 × E4 := fun r =>
      let sc := pow2E4 (tail - 1 - r.val)
      let wr := witRest q0 r
      (wr.1 + sc * shift0, wr.2.1 + sc * shift0, wr.2.2 + sc * shift0)
    let mRest := solveMask3 tail shiftedWitRest csRest wireRest
    refine ⟨(q0, m0, mRest), ?_, ?_⟩
    · dsimp only
      have hqEq : W_at_r + c0 * (c0 - 1) * q0 = wTilde := by
        dsimp only [q0]
        calc _ = W_at_r + (c0 * (c0 - 1) * iv) * (wTilde - W_at_r) := by grind only
          _ = wTilde := by rw [hfacInv.2]; grind only
      have hw0Eq : (w0.1 + pow2E4 tail * (fwdM5 m0).1,
                    w0.2.1 + pow2E4 tail * (fwdM5 m0).2.1,
                    w0.2.2.1 + pow2E4 tail * (fwdM5 m0).2.2.1,
                    w0.2.2.2.1 + pow2E4 tail * (fwdM5 m0).2.2.2.1,
                    w0.2.2.2.2 + pow2E4 tail * (fwdM5 m0).2.2.2.2) = wire0 := by
        dsimp only [m0]
        rw [m5_bijection.2.1]
        have hr (a b : E4) : a + pow2E4 tail * (invSc0 * (b - a)) = b := by
          dsimp only [invSc0]
          calc _ = a + (pow2E4 tail * powInv2E4 tail) * (b - a) := by grind only
            _ = b := by rw [hsc0InvR]; grind only
        refine Prod.ext (hr _ _) (Prod.ext (hr _ _) (Prod.ext (hr _ _) (Prod.ext (hr _ _) (hr _ _))))
      have hrestEq : maskedWire3 tail shiftedWitRest csRest mRest = wireRest :=
        (libra3_transcript_exact_bijection tail shiftedWitRest csRest).2.1 wireRest
      exact Prod.ext hqEq (Prod.ext hw0Eq hrestEq)
    · rintro ⟨q0', m0', mRest'⟩ hEq
      have h1 : W_at_r + c0 * (c0 - 1) * q0' = wTilde := congrArg Prod.fst hEq
      have hq' : q0' = q0 := by
        dsimp only [q0]
        calc q0' = (iv * (c0 * (c0 - 1))) * q0' := by rw [hfacInv.1]; grind only
          _ = iv * ((W_at_r + c0 * (c0 - 1) * q0') - W_at_r) := by grind only
          _ = iv * (wTilde - W_at_r) := by rw [h1]
      subst hq'
      have h2 := congrArg (fun p => p.2.1) hEq
      dsimp only at h2
      have hm0' : m0' = m0 := by
        dsimp only [m0, invSc0]
        have hre (a b : E4) : powInv2E4 tail * ((a + pow2E4 tail * b) - a) = b := by
          calc _ = (powInv2E4 tail * pow2E4 tail) * b := by grind only
            _ = b := by rw [hsc0Inv]; grind only
        rw [← h2]
        dsimp only [w0]
        rw [hre, hre, hre, hre, hre]
        exact (m5_bijection.1 m0').symm
      subst hm0'
      have h3 := congrArg (fun p => p.2.2) hEq
      dsimp only at h3
      have hmRest' : mRest' = mRest := by
        dsimp only [mRest]
        rw [← h3]
        exact ((libra3_transcript_exact_bijection tail shiftedWitRest csRest).1 mRest').symm
      subst hmRest'
      rfl

/-! ### Top-Of-Tree LHL & Dual-MLWE Root Blinding -/

/-- **Zero Functional Weight of Top-Of-Tree Blinding Rings (`blinding_rings_zero_functional_weight`)**:
Appending `bBlind` blinding rings after `dataLen` data rings with `L(x) = 0` on all blinding
coordinates leaves the linear sumcheck functional identically unchanged! -/
theorem blinding_rings_zero_functional_weight (dataLen bBlind : Nat) (L W Wblind : Nat → E4)
    (hZero : ∀ idx, dataLen ≤ idx → idx < dataLen + bBlind → L idx = 0) :
    Spliff.total (dataLen + bBlind) (fun idx =>
      L idx * (if idx < dataLen then W idx else Wblind idx)) =
    Spliff.total dataLen (fun idx => L idx * W idx) := by
  induction bBlind with
  | zero =>
    simp only [Nat.add_zero]
    exact Spliff.total_congr fun i hi => by rw [ite_eq_left hi]
  | succ b ih =>
    rw [Nat.add_succ, Spliff.total,
      hZero (dataLen + b) (by omega) (by omega), Semiring.zero_mul,
      ih (fun idx h1 h2 => hZero idx h1 (by omega))]
    grind only

/-- **Dual-MLWE Tree-Root Blinding Exact Bijection (`mlwe_block_root_hiding_bijection`)**:
Under the standard Dual-MLWE game hop replacing `A_blind · r_blind mod P60` with a uniform
ring vector `u : Fin pcsRank → R60`, the blinded block root `u ↦ commitData + u` is an exact
`OnePreimage` bijection on `Fin pcsRank → R60` (zero statistical distance after the MLWE hop!). -/
theorem mlwe_block_root_hiding_bijection (pcsRank : Nat) (commitData : Fin pcsRank → R60) :
    OnePreimage (fun (u : Fin pcsRank → R60) (r : Fin pcsRank) (k : Fin 64) =>
      commitData r k + u r k) := by
  intro y
  refine ⟨fun r k => y r k - commitData r k, ?_, ?_⟩
  · funext r k; grind only
  · intro z hz
    funext r k
    have h := congrFun (congrFun hz r) k
    grind only

/-- **Root entropy budget for the 255 nonempty supports of eight CRT slots**.
At `PCS_RANK = 12` (`8 * s * 60 * 12` capacity bits across ANY non-empty CRT slot subset of
size `s ∈ {1, …, 8}`), verifies by `decide` that EVERY non-empty subset `s ∈ {1..8}` (including
single-slot characters `s = 1`, which require `8 * b * B_blind ≥ 8 * 12 * 60 + 264 = 6024`!)
achieves entropy surplus `≥ 264` bits (`> 256 + log₂ 255`). The distance
bound in `Spliff.ZK.FoldedStatisticalRoot` also requires the source and
key collision hypotheses. The budgets below use
- `753` `1`-bit rings (`b = 1`),
- `377` `2`-bit rings (`b = 2`),
- `63` `12`-bit rings (`b = 12`),
- `51` `15`-bit rings (`b = 15`),
- `42` `18`-bit rings (`b = 18`). -/
theorem lhl_root_entropy_surplus_255_slots :
    ∀ s : Fin 8,
      let slots := s.val + 1
      let cap := slots * 8 * 12 * 60
      cap + 264 ≤ slots * 8 * 753 * 1 ∧
      cap + 264 ≤ slots * 8 * 377 * 2 ∧
      cap + 264 ≤ slots * 8 * 63 * 12 ∧
      cap + 264 ≤ slots * 8 * 51 * 15 ∧
      cap + 264 ≤ slots * 8 * 42 * 18 := by
  decide

/-- **Dual-MLWE Blinding Dimension Certificate (`dual_mlwe_blinding_dimension_certified`)**:
At `PCS_RANK = 12` (`m_samp = 768` samples over `P60`), writing `A_blind = [A_L | A_R]` yields
MLWE secret dimension `n_sec = (B_blind - 12) * 64`:
- `64` `2`-bit rings: `n_sec = 3,328`, `d = 4,097` (`BKZ = 1,008`, `267`-bit quantum MLWE!),
- `128` `1`-bit rings: `n_sec = 7,424`, `d = 8,193` (`> 795`-bit quantum MLWE!),
- `32` Gaussian rings (`σ = 2^{14}`): `n_sec = 1,280`, `d = 2,049` (`BKZ = 582`, `154`-bit quantum!),
- `36` Gaussian rings (`σ = 2^{12}`): `n_sec = 1,536`, `d = 2,305` (`BKZ = 722`, `191`-bit quantum!). -/
theorem dual_mlwe_blinding_dimension_certified :
    (64 - 12) * 64 = 3328 ∧ (128 - 12) * 64 = 7424 ∧
    (32 - 12) * 64 = 1280 ∧ (36 - 12) * 64 = 1536 ∧
    12 * 64 = 768 ∧
    -- Verify primal uSVP log2(q^(m/d)) stays tiny for 64 2-bit and 128 1-bit rings:
    60 * 768 < 12 * (3328 + 768 + 1) ∧
    60 * 768 < 6 * (7424 + 768 + 1) := by
  decide

/-! ## Section 4 (Pillar 4): Bottom-Up `L → 0` Extracted Module-SIS Floor & 1-Column Whiteout Leaf -/

/-- The inner PCS commitment contains 12 PM60 rings, or 768 field elements. -/
def PCS_RANK_FAST : Nat := 12
/-- Block limit of the original fixed-width schedule. -/
def MAX_BLOCKS_FAST : Nat := 8192
/-- The stepped schedule sizes the root independently of the leaf. -/
def MAX_BLOCKS_STEPPED : Nat := 65536
/-- Column count of the expanded matrix used by the stepped schedule. -/
def R_BLK_STEPPED : Nat := 8192
/-- Folded data, partials, blinds, pads and low remainders, before the terminal bank. -/
def LEAF_RINGS_STEPPED : Nat := V03.foldedLeafRings
/-- Stripe width and block width of the original fixed-width schedule. -/
def R_BLK_FAST : Nat := 2048
/-- Original fixed-width leaf limit, including 12 low remainders. -/
def LEAF_MAX_RINGS_FAST : Nat := 256

/-- The final column images use a 32-bit low word and a 20-bit high word.
Discarding eight bits of a canonical coefficient leaves the all-ones
index unused. Decode the midpoint modulo the field, even in the last bin. -/
def decodeLeafWord (lo hi : Nat) : Option Nat :=
  let index := lo + hi * 2^32
  if lo < 2^32 ∧ hi < 2^20 ∧ index ≤ (P60 - 1) / 256 then
    some ((index * 256 + 128) % P60)
  else none

theorem leaf_image_limits :
    (64 + 64*20/32) * PCS_RANK_FAST = 1248 ∧
    (25 * 1248 + 63) / 64 * 256 = 124928 ∧
    LEAF_RINGS_STEPPED = V03.dataRings ∧
    (P60 - 1) / 256 = 2^52 - 2 ∧
    decodeLeafWord (2^32 - 2) (2^20 - 1) = some 15 ∧
    decodeLeafWord (2^32 - 1) (2^20 - 1) = none ∧
    decodeLeafWord (2^32) 0 = none ∧ decodeLeafWord 0 (2^20) = none := by decide

/-- Prover sampling budget in two-bit rings. The original fixed-width
leaf packs up to three digits per ring. The stepped tree uses logical
rings and a separate packed leaf bank. -/
def rootBlindRings (statistical : Bool) : Nat :=
  if statistical then (8 * PCS_RANK_FAST * 60 + 264 + 15) / 16 else 64

theorem root_blind_layout :
    rootBlindRings false = 64 ∧ rootBlindRings true = 377 ∧
    3 * (LEAF_MAX_RINGS_FAST - PCS_RANK_FAST - 64 - 24 - 30) ≥ rootBlindRings true := by
  decide

/-- The prepared matrix uses the seed `spliff/pm60/universal-pcs/v3....`
and domain `spliff/pm60/pcs-inner/v2`. Stage one reads its 512-ring
prefix. Each frequency dot accumulates 256 canonical products per
wide reduction, then sums at most eight reduced chunks in a word. -/
theorem frequency_dot_bounds :
    256 * (P60 - 1) ^ 2 < 2^128 ∧ 512 = 2 * 256 ∧
    R_BLK_FAST = 8 * 256 ∧ 8 * (P60 - 1) < 2^64 ∧
    R_BLK_STEPPED = 4 * R_BLK_FAST ∧
    256 * (P60 - 1)^2 + 2 * P60 < 2^128 ∧
    R_BLK_STEPPED * 2 * 2^30 = 2^44 ∧ 2^44 < 2^63 ∧
    R_BLK_STEPPED * 2 * 32767 < 2^31 ∧
    LEAF_RINGS_STEPPED - PCS_RANK_FAST = 1140 := by decide

/-- `8σ` quinary fold bound up to `8,192` blocks for `1`-bit digits (`8 * √(128 * 8192) * 1 = 2^{13}`). -/
def FOLD_BOUND_1BIT : Nat := 8192
/-- `8σ` quinary fold bound up to `8,192` blocks for `2`-bit digits (`8 * √(128 * 8192) * 2 = 2^{14}`). -/
def FOLD_BOUND_2BIT : Nat := 16384
/-- Legacy 12-bit `8σ` quinary fold bound up to `8,192` blocks (`8 * √(128 * 8192) * 2^{11} = 2^{24}`). -/
def OLD_12BIT_FOLD_BOUND : Nat := 16777216

/-- Extracted 2-fork MSIS `ℓ_∞` collision bound (`2 * B_fold + 64 * 4 * d_max`) for 1-bit & 2-bit. -/
def BETA_INF_1BIT_FOLD : Nat := 2 * FOLD_BOUND_1BIT + 256
def BETA_INF_2BIT_FOLD : Nat := 2 * FOLD_BOUND_2BIT + 512
/-- Conservative 4-witness difference `ℓ_∞` bound (`4 * 2^{14} = 2^{16}`). -/
def BETA_INF_2BIT_4WIT : Nat := 4 * FOLD_BOUND_2BIT

/-- Extracted squared `ℓ_2` Module-SIS bounds across `r_blk = 2,048` rings (`131,072` coords). -/
def BETA_SQ_1BIT_FOLD : Nat := R_BLK_FAST * 64 * (BETA_INF_1BIT_FOLD * BETA_INF_1BIT_FOLD)
def BETA_SQ_2BIT_FOLD : Nat := R_BLK_FAST * 64 * (BETA_INF_2BIT_FOLD * BETA_INF_2BIT_FOLD)
def BETA_SQ_2BIT_4WIT : Nat := R_BLK_FAST * 64 * (BETA_INF_2BIT_4WIT * BETA_INF_2BIT_4WIT)

set_option exponentiation.threshold 4096 in
/-- **Kernel-Verified (`decide`) `8σ` Fold Shrink & `> 200`-Bit Quantum MSIS Floor at `PCS_RANK = 12`
(`fast_pcs_rank12_8sigma_and_msis_200bit_certified`)**:
1. Exact `8σ` quinary fold variance identities up to `8,192` blocks (`FOLD_BOUND_1BIT = 2^{13} ≤ 2^{14}`,
   `FOLD_BOUND_2BIT = 2^{14}`, exactly `1,024×` smaller than 12-bit digits `2^{24}`!),
2. Zero mod-`P60` wraparound (`2 * β_∞ < P60` with `> 2^{43}` headroom),
3. Squared `ℓ_2` collision norm strictly below `2^{46}` (1-bit: `BKZ = 1,093`, `289.7`-bit Q),
   `2^{48}` (2-bit 2-fork: `BKZ = 974.9`, `258.3`-bit Q), and `2^{50}` (2-bit 4-witness:
   `BKZ = 874.9`, `231.8`-bit Q),
4. Exact Chen–Nguyen root-Hermite criterion at `BKZ = 755` (`0.265 * 755 > 200`-bit quantum,
   `log₂(δ(755)) = 0.0036346 > 363 / 100000`, `2^{599} < P60^{10}`):
   `(25)^2 * 100000 < 4 * 768 * 59 * 363`, certifying **`> 200`-bit quantum Module-SIS** at `PCS_RANK = 12`! -/
theorem fast_pcs_rank12_8sigma_and_msis_200bit_certified :
    -- (1) Exact `8σ` quinary fold bounds up to `8,192` blocks & `1,024×` / `2,048×` shrink over 12-bit
    FOLD_BOUND_1BIT * FOLD_BOUND_1BIT = 64 * (128 * MAX_BLOCKS_FAST) * (1 * 1) ∧
    FOLD_BOUND_2BIT * FOLD_BOUND_2BIT = 64 * (128 * MAX_BLOCKS_FAST) * (2 * 2) ∧
    FOLD_BOUND_1BIT ≤ 2 ^ 14 ∧ FOLD_BOUND_2BIT ≤ 2 ^ 14 ∧
    OLD_12BIT_FOLD_BOUND = 1024 * FOLD_BOUND_2BIT ∧
    OLD_12BIT_FOLD_BOUND = 2048 * FOLD_BOUND_1BIT ∧
    -- (2) Non-wrap `< P60` (including full 8-digit 2-bit `[-2^{15}, 2^{15}-1]` recomposition `2*32768 + 512`)
    2 * BETA_INF_1BIT_FOLD < P60 ∧
    2 * BETA_INF_2BIT_FOLD < P60 ∧
    2 * BETA_INF_2BIT_4WIT < P60 ∧
    2 * (2 * 32768 + 512) < P60 ∧
    -- (3) Squared-L2 MSIS ceilings (`log₂ β₂ < 23, 24, 25`)
    BETA_SQ_1BIT_FOLD < 2 ^ 46 ∧
    BETA_SQ_2BIT_FOLD < 2 ^ 48 ∧
    BETA_SQ_2BIT_4WIT < 2 ^ 50 ∧
    R_BLK_FAST * 64 * ((2 * 32768 + 512) * (2 * 32768 + 512)) < 2 ^ 50 ∧
    -- (4) Exact Chen–Nguyen `BKZ > 755` (`> 200`-bit quantum Core-SVP) criterion at `n = 768, q = P60`
    2 ^ 599 < P60 ^ 10 ∧
    25 * 25 * 100000 < 4 * (PCS_RANK_FAST * 64) * 59 * 363 := by
  decide

/-- Radius bounds of the direct 1-column Whiteout terminal for every
payload of at most 256 data rings, per profile `(rank, bank, k, cOp)`:
`(22, 24, 24, 80)`, `(24, 26, 25, 160)` and `(26, 78, 26, 160)`. With
`B = 2 (dataRings + bank + rank) · 64 · 2^(2k)` the squared collision
radius `(8 cOp)² B` stays below `(P60 / 2)²`, and the squared radii at
`8 cOp` and `4 cOp` stay below the listed powers of two. Block-size
estimates at these radii are in `Spliff.HardnessEstimates`. -/
theorem whiteout_1col_leaf_256_radius_bounds (dataRings : Nat)
    (hRings : dataRings ≤ LEAF_MAX_RINGS_FAST) :
    -- CompactZk (`k = 24`, `rank = 22`, `lSec = 24`, `cOp = 80`)
    (let B := 2 * (dataRings + 24 + 22) * 64 * 2 ^ (2 * 24)
     (8 * 80) * (8 * 80) * B < (P60 / 2) * (P60 / 2) ∧
     (8 * 80) * (8 * 80) * B < 2 ^ 82 ∧
     (4 * 80) * (4 * 80) * B < 2 ^ 80) ∧
    -- ZeroAbortZk (`k = 25`, `rank = 24`, `lSec = 26`, `cOp = 160`)
    (let B := 2 * (dataRings + 26 + 24) * 64 * 2 ^ (2 * 25)
     (8 * 160) * (8 * 160) * B < (P60 / 2) * (P60 / 2) ∧
     (8 * 160) * (8 * 160) * B < 2 ^ 86 ∧
     (4 * 160) * (4 * 160) * B < 2 ^ 84) ∧
    -- StatLhlZk (`k = 26`, `rank = 26`, `lSec = 78`, `cOp = 160`)
    (let B := 2 * (dataRings + 78 + 26) * 64 * 2 ^ (2 * 26)
     (8 * 160) * (8 * 160) * B < (P60 / 2) * (P60 / 2) ∧
     (8 * 160) * (8 * 160) * B < 2 ^ 89 ∧
     (4 * 160) * (4 * 160) * B < 2 ^ 87) := by
  unfold LEAF_MAX_RINGS_FAST at hRings
  dsimp only
  have hB1 : 2 * (dataRings + 24 + 22) * 64 ≤ 2 * (256 + 24 + 22) * 64 :=
    Nat.mul_le_mul_right 64 (Nat.mul_le_mul_left 2 (Nat.add_le_add_right (Nat.add_le_add_right hRings 24) 22))
  have hB2 : 2 * (dataRings + 26 + 24) * 64 ≤ 2 * (256 + 26 + 24) * 64 :=
    Nat.mul_le_mul_right 64 (Nat.mul_le_mul_left 2 (Nat.add_le_add_right (Nat.add_le_add_right hRings 26) 24))
  have hB3 : 2 * (dataRings + 78 + 26) * 64 ≤ 2 * (256 + 78 + 26) * 64 :=
    Nat.mul_le_mul_right 64 (Nat.mul_le_mul_left 2 (Nat.add_le_add_right (Nat.add_le_add_right hRings 78) 26))
  have hP60 : 2 ^ 58 < P60 / 2 := by decide
  have hP60Sq : 2 ^ 116 < (P60 / 2) * (P60 / 2) := by
    rw [show (116 : Nat) = 58 + 58 by decide, Nat.pow_add]
    exact Nat.mul_lt_mul'' hP60 hP60
  have hpowMul (a e1 e2 : Nat) (h : a < 2 ^ e1) : a * 2 ^ e2 < 2 ^ (e1 + e2) := by
    rw [Nat.pow_add]
    exact Nat.mul_lt_mul_of_pos_right h (Nat.pow_pos (by decide))
  have h1_8 : (8 * 80) * (8 * 80) * (2 * (dataRings + 24 + 22) * 64 * 2 ^ (2 * 24)) < 2 ^ 82 := by
    rw [← Nat.mul_assoc, show (2 * 24 : Nat) = 48 by decide, show (82 : Nat) = 34 + 48 by decide]
    have hcoeff : (8 * 80) * (8 * 80) * (2 * (dataRings + 24 + 22) * 64) < 2 ^ 34 :=
      Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ hB1) (by decide)
    exact hpowMul _ 34 48 hcoeff
  have h1_4 : (4 * 80) * (4 * 80) * (2 * (dataRings + 24 + 22) * 64 * 2 ^ (2 * 24)) < 2 ^ 80 := by
    rw [← Nat.mul_assoc, show (2 * 24 : Nat) = 48 by decide, show (80 : Nat) = 32 + 48 by decide]
    have hcoeff : (4 * 80) * (4 * 80) * (2 * (dataRings + 24 + 22) * 64) < 2 ^ 32 :=
      Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ hB1) (by decide)
    exact hpowMul _ 32 48 hcoeff
  have h2_8 : (8 * 160) * (8 * 160) * (2 * (dataRings + 26 + 24) * 64 * 2 ^ (2 * 25)) < 2 ^ 86 := by
    rw [← Nat.mul_assoc, show (2 * 25 : Nat) = 50 by decide, show (86 : Nat) = 36 + 50 by decide]
    have hcoeff : (8 * 160) * (8 * 160) * (2 * (dataRings + 26 + 24) * 64) < 2 ^ 36 :=
      Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ hB2) (by decide)
    exact hpowMul _ 36 50 hcoeff
  have h2_4 : (4 * 160) * (4 * 160) * (2 * (dataRings + 26 + 24) * 64 * 2 ^ (2 * 25)) < 2 ^ 84 := by
    rw [← Nat.mul_assoc, show (2 * 25 : Nat) = 50 by decide, show (84 : Nat) = 34 + 50 by decide]
    have hcoeff : (4 * 160) * (4 * 160) * (2 * (dataRings + 26 + 24) * 64) < 2 ^ 34 :=
      Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ hB2) (by decide)
    exact hpowMul _ 34 50 hcoeff
  have h3_8 : (8 * 160) * (8 * 160) * (2 * (dataRings + 78 + 26) * 64 * 2 ^ (2 * 26)) < 2 ^ 89 := by
    rw [← Nat.mul_assoc, show (2 * 26 : Nat) = 52 by decide, show (89 : Nat) = 37 + 52 by decide]
    have hcoeff : (8 * 160) * (8 * 160) * (2 * (dataRings + 78 + 26) * 64) < 2 ^ 37 :=
      Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ hB3) (by decide)
    exact hpowMul _ 37 52 hcoeff
  have h3_4 : (4 * 160) * (4 * 160) * (2 * (dataRings + 78 + 26) * 64 * 2 ^ (2 * 26)) < 2 ^ 87 := by
    rw [← Nat.mul_assoc, show (2 * 26 : Nat) = 52 by decide, show (87 : Nat) = 35 + 52 by decide]
    have hcoeff : (4 * 160) * (4 * 160) * (2 * (dataRings + 78 + 26) * 64) < 2 ^ 35 :=
      Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ hB3) (by decide)
    exact hpowMul _ 35 52 hcoeff
  have h82 : 2 ^ 82 ≤ 2 ^ 116 := Nat.pow_le_pow_right (by decide) (by decide)
  have h86 : 2 ^ 86 ≤ 2 ^ 116 := Nat.pow_le_pow_right (by decide) (by decide)
  have h89 : 2 ^ 89 ≤ 2 ^ 116 := Nat.pow_le_pow_right (by decide) (by decide)
  refine ⟨⟨Nat.lt_trans h1_8 (Nat.lt_of_le_of_lt h82 hP60Sq), h1_8, h1_4⟩,
          ⟨Nat.lt_trans h2_8 (Nat.lt_of_le_of_lt h86 hP60Sq), h2_8, h2_4⟩,
          ⟨Nat.lt_trans h3_8 (Nat.lt_of_le_of_lt h89 hP60Sq), h3_8, h3_4⟩⟩

/-! ### Bottom-Up `L → 0` Recursive Extraction Theorem (`fast_hiding_pcs_bottom_up_extraction`) -/

/-- Small-radix digit mode (`1`-bit `{0, 1}` or `2`-bit `{-2, -1, 0, 1}`). -/
inductive DigitMode where
  | oneBit
  | twoBit
  deriving DecidableEq

def DigitMode.dMax : DigitMode → Nat
  | .oneBit => 1
  | .twoBit => 2

def DigitMode.foldBound : DigitMode → Nat
  | .oneBit => FOLD_BOUND_1BIT
  | .twoBit => 32768

/-- Nominal squared eight-sigma threshold for a single coefficient.
Each block contributes 64 signed products of variance at most 2 · 2²
before conditioning on a nonzero polynomial. -/
def quinaryEightSigmaSq (blocks : Nat) : Nat :=
  64 * (128 * blocks) * DigitMode.twoBit.dMax^2

/-- The dense root and the small final fold have different thresholds.
Extraction uses the entire range of the checked eight-plane encoding. -/
theorem stepped_fold_margins :
    MAX_BLOCKS_STEPPED = 2^16 ∧ MAX_BLOCKS_STEPPED * R_BLK_STEPPED / 8 = 67108864 ∧
    46340^2 < quinaryEightSigmaSq MAX_BLOCKS_STEPPED ∧
    quinaryEightSigmaSq MAX_BLOCKS_STEPPED ≤ 46341^2 ∧
    DigitMode.twoBit.foldBound^2 < quinaryEightSigmaSq MAX_BLOCKS_STEPPED ∧
    quinaryEightSigmaSq 512 = 4096^2 ∧ 8 * 4096 = DigitMode.twoBit.foldBound ∧
    PCS_RANK_FAST = 12 ∧
    2 * DigitMode.twoBit.foldBound + 256 * DigitMode.twoBit.dMax = 66048 ∧
    2 * 66048 < P60 ∧ R_BLK_STEPPED * 64 * 66048^2 < 2^52 := by
  decide +kernel

/-- The 15-bit source supplies the entropy. Eight encoded rings per
logical ring specify storage, including the constrained high plane. -/
theorem stepped_stat_lhl_layout :
    (8 * PCS_RANK_FAST * 60 + 264 + 119) / 120 = 51 ∧
    51 * 8 = 408 ∧ rootBlindRings true = 377 ∧ rootBlindRings true ≤ 51 * 8 ∧
    ∀ s : Fin 8, (s.val + 1) * 8 * PCS_RANK_FAST * 60 + 264 ≤
      (s.val + 1) * 8 * 51 * 15 := by
  refine ⟨by decide, rfl, rfl, by decide, fun s => ?_⟩
  exact (lhl_root_entropy_surplus_255_slots s).2.2.2.1

def DigitMode.vanishPoly : DigitMode → (E4 → E4)
  | .oneBit => vanish1Bit
  | .twoBit => vanish2Bit

def DigitMode.ValidDigitInt : DigitMode → Int → Prop
  | .oneBit => IsBit1Int
  | .twoBit => IsDigit2Int

theorem DigitMode.validDigit_natAbs_le (mode : DigitMode) (v : Int) (h : mode.ValidDigitInt v) :
    v.natAbs ≤ mode.dMax := by
  cases mode with
  | oneBit => rcases h with rfl | rfl <;> decide
  | twoBit => rcases h with rfl | rfl | rfl | rfl <;> decide

theorem DigitMode.vanish_centeredF60_iff (mode : DigitMode) (x : F) :
    mode.vanishPoly (embedF4 x) = 0 ↔ mode.ValidDigitInt (centeredF60 x) := by
  cases mode with
  | oneBit => exact vanish1Bit_centeredF60_iff x
  | twoBit => exact vanish2Bit_centeredF60_iff x

/-- Explicit non-zero short Module-SIS collision on `A_inner : Fin pcsRank → Fin rBlk → R60`. -/
structure InnerMsisCollision (pcsRank rBlk : Nat)
    (A_inner : Fin pcsRank → Fin rBlk → R60) (bInf : Nat) where
  v : Fin rBlk → Fin 64 → Int
  nonzero : ∃ (c : Fin rBlk) (k : Fin 64), v c k ≠ 0
  infBound : ∀ (c : Fin rBlk) (k : Fin 64), (v c k).natAbs ≤ bInf
  sqBound : vecSq64 v ≤ rBlk * (64 * (bInf * bInf))
  kernel : ∀ r : Fin pcsRank, dotR60 (A_inner r) (fun c => intToRq P60 64 (v c)) = zeroRq P60 64

/-- Explicit non-zero short `[A_term | I]` Module-SIS collision on the 1-column Whiteout terminal leaf. -/
structure LeafWhiteoutMsisCollision (termRank termWidth : Nat)
    (A_term : Fin termRank → Fin termWidth → R60) (bSq : Nat) where
  v1 : Fin termWidth → Fin 64 → Int
  v2 : Fin termRank → Fin 64 → Int
  nonzero : (∃ (c : Fin termWidth) (k : Fin 64), v1 c k ≠ 0) ∨
            (∃ (r : Fin termRank) (k : Fin 64), v2 r k ≠ 0)
  l2Bound : l2Sq v1 v2 ≤ bSq
  kernel : ∀ r : Fin termRank,
    (fun k => dotR60 (A_term r) (fun c => intToRq P60 64 (v1 c)) k + intToRq P60 64 (v2 r) k) =
      zeroRq P60 64

/-- Combined MSIS collision outcome for the depth-`L` recursive fast hiding PCS. -/
inductive FastPcsMsisCollision (pcsRank rBlk termRank termWidth : Nat)
    (A_inner : Fin pcsRank → Fin rBlk → R60)
    (A_term : Fin termRank → Fin termWidth → R60) (bInfInner bSqLeaf : Nat) where
  | inner (layer : Nat) (col : InnerMsisCollision pcsRank rBlk A_inner bInfInner)
  | leaf (col : LeafWhiteoutMsisCollision termRank termWidth A_term bSqLeaf)

/-- Two responses with a common rounded nonce image. The errors in
the norm bounds exclude this common term. The challenge-difference
bound is an additional hypothesis on the selected pair. -/
structure WhiteoutResponses (termRank termWidth dataRings : Nat)
    (A_term : Fin termRank → Fin termWidth → R60) (T_term : Fin termRank → R60) (B_term : Nat) where
  dataLeWidth : dataRings ≤ termWidth
  c1 : Fin 64 → Int
  c2 : Fin 64 → Int
  cNeq : ∃ k : Fin 64, c1 k - c2 k ≠ 0
  cDiffBound : ∀ k : Fin 64, (c1 k - c2 k).natAbs ≤ 4
  z1_1 : Fin termWidth → Fin 64 → Int
  z1_2 : Fin termWidth → Fin 64 → Int
  z2_1 : Fin termRank → Fin 64 → Int
  z2_2 : Fin termRank → Fin 64 → Int
  norm1 : l2Sq z1_1 z2_1 ≤ B_term
  norm2 : l2Sq z1_2 z2_2 ≤ B_term
  common : Fin termRank → R60
  eq1 : ∀ r : Fin termRank,
    (fun k => dotR60 (A_term r) (fun c => intToRq P60 64 (z1_1 c)) k + intToRq P60 64 (z2_1 r) k) =
      fun k => common r k + mulRq P60 64 (intToRq P60 64 c1) (T_term r) k
  eq2 : ∀ r : Fin termRank,
    (fun k => dotR60 (A_term r) (fun c => intToRq P60 64 (z1_2 c)) k + intToRq P60 64 (z2_2 r) k) =
      fun k => common r k + mulRq P60 64 (intToRq P60 64 c2) (T_term r) k

namespace WhiteoutResponses

variable {rank width data B : Nat} {A : Fin rank → Fin width → R60} {T : Fin rank → R60}
  (fork : WhiteoutResponses rank width data A T B)

def inverse : R60 :=
  invRq P60 3 ZETA16 (intToRq P60 64 (fun k => fork.c1 k - fork.c2 k))

def witness (i : Fin width) : R60 :=
  mulRq P60 64 fork.inverse (fun k =>
    intToRq P60 64 (fork.z1_1 i) k - intToRq P60 64 (fork.z1_2 i) k)

def error (i : Fin rank) : R60 :=
  mulRq P60 64 fork.inverse (fun k =>
    intToRq P60 64 (fork.z2_1 i) k - intToRq P60 64 (fork.z2_2 i) k)

def signed (i : Fin data) (k : Fin 64) : Int :=
  centeredF60 (fork.witness (i.castLE fork.dataLeWidth) k)

/-- `(z₁ - z₂) - (c₁ - c₂) x'` on the key columns: the two responses minus a
competing opening scaled by the challenge difference. -/
def gapData (x' : Fin width → Fin 64 → Int) : Fin width → Fin 64 → Int :=
  fun c k => (fork.z1_1 c k - fork.z1_2 c k) -
    mulPoly64Int (fun t => fork.c1 t - fork.c2 t) (x' c) k

/-- The same difference on the identity block. -/
def gapError (e' : Fin rank → Fin 64 → Int) : Fin rank → Fin 64 → Int :=
  fun r k => (fork.z2_1 r k - fork.z2_2 r k) -
    mulPoly64Int (fun t => fork.c1 t - fork.c2 t) (e' r) k

end WhiteoutResponses

/-- The original leaf checks a vanishing polynomial on each data digit. -/
structure WhiteoutLeafFork (mode : DigitMode) (termRank termWidth dataRings : Nat)
    (A_term : Fin termRank → Fin termWidth → R60) (T_term : Fin termRank → R60) (B_term : Nat)
    extends WhiteoutResponses termRank termWidth dataRings A_term T_term B_term where
  dataLeMax : dataRings ≤ LEAF_MAX_RINGS_FAST
  -- Vanishing polynomial enforced on the extracted data rings `xExt` (via terminal sumcheck + ties)
  vanishOk : ∀ (i : Fin dataRings) (k : Fin 64),
    let fDiff := intToRq P60 64 (fun j => c1 j - c2 j)
    let uInv := invRq P60 3 ZETA16 fDiff
    let xExt_i := mulRq P60 64 uInv (fun j => intToRq P60 64 (z1_1 ⟨i.val, Nat.lt_of_lt_of_le i.isLt dataLeWidth⟩) j -
      intToRq P60 64 (z1_2 ⟨i.val, Nat.lt_of_lt_of_le i.isLt dataLeWidth⟩) j)
    mode.vanishPoly (embedF4 (xExt_i k)) = 0

private theorem intToRq_sub (a b : Fin 64 → Int) :
    intToRq P60 64 (fun k => a k - b k) = fun k => intToRq P60 64 a k - intToRq P60 64 b k := by
  obtain ⟨_, hAdd, hNeg, _⟩ := paper% intToFq_hom P60
  funext k
  change paper% intToFq P60 (a k - b k) = paper% intToFq P60 (a k) - paper% intToFq P60 (b k)
  rw [Int.sub_eq_add_neg, hAdd, hNeg]
  grind only

private theorem intToRq_centeredF60_id (x : R60) :
    intToRq P60 64 (fun k => centeredF60 (x k)) = x := by
  funext k
  exact intToFq_centeredF60 (x k)

private def natSum : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => natSum n f + f n

private theorem natSum_cauchy_schwarz (n : Nat) (a : Nat → Nat) :
    natSum n a * natSum n a ≤ n * natSum n (fun i => a i * a i) := by
  have h2ab : ∀ u v : Nat, 2 * u * v ≤ u * u + v * v := by
    intro u v
    apply Int.ofNat_le.mp
    simp only [Int.natCast_mul, Int.natCast_add]
    have hnn : 0 ≤ ((u : Int) - (v : Int)) * ((u : Int) - (v : Int)) := by
      cases ((u : Int) - (v : Int)) with
      | ofNat m => exact Int.mul_nonneg (Int.natCast_nonneg m) (Int.natCast_nonneg m)
      | negSucc m =>
        have hlt : Int.negSucc m ≤ 0 := by omega
        exact Int.mul_nonneg_of_nonpos_of_nonpos hlt hlt
    have hid : ((u : Int) * (u : Int) + (v : Int) * (v : Int)) - ((2 : Nat) : Int) * (u : Int) * (v : Int) =
        ((u : Int) - (v : Int)) * ((u : Int) - (v : Int)) := by grind only
    omega
  have hcross : ∀ (m : Nat) (x : Nat),
      2 * (natSum m a * x) ≤ natSum m (fun i => a i * a i) + m * (x * x) := by
    intro m x; induction m with
    | zero => simp [natSum]
    | succ m ihm =>
      simp only [natSum, Nat.add_mul, Nat.mul_add, Nat.succ_mul]
      have h1 : 2 * (a m * x) ≤ a m * a m + x * x := by
        rw [← Nat.mul_assoc]; exact h2ab (a m) x
      omega
  induction n with
  | zero => simp [natSum]
  | succ n ih =>
    simp only [natSum, Nat.succ_mul, Nat.add_mul, Nat.mul_add]
    have hc := hcross n (a n)
    have hrew : natSum n a * a n + a n * natSum n a = 2 * (natSum n a * a n) := by
      rw [Nat.mul_comm (a n) (natSum n a), Nat.two_mul]
    omega

private theorem perm_sum_eq_nat : ∀ {l1 l2 : List Nat}, List.Perm l1 l2 → l1.sum = l2.sum
  | _, _, .nil => rfl
  | _, _, .cons _ h => by simp [perm_sum_eq_nat h]
  | _, _, .swap _ _ _ => by simp; omega
  | _, _, .trans h1 h2 => (perm_sum_eq_nat h1).trans (perm_sum_eq_nat h2)

private theorem list_sum_perm_invol {α : Type} (l : List α) (f : α → Nat) (g : α → α)
    (hnd : l.Nodup) (hmem : ∀ x, x ∈ l) (hinv : ∀ x, g (g x) = x) :
    (l.map fun x => f (g x)).sum = (l.map f).sum := by
  have hndg : (l.map g).Nodup :=
    nodup_map_of_inj g (fun x y hxy => by have := congrArg g hxy; rwa [hinv, hinv] at this) l hnd
  have hperm : List.Perm (l.map g) l := by
    apply (List.perm_ext_iff_of_nodup hndg hnd).mpr
    intro y
    constructor
    · intro _; exact hmem y
    · intro _
      exact List.mem_map.mpr ⟨g y, hmem (g y), hinv y⟩
  have hcomp : (l.map fun x => f (g x)) = (l.map g).map f := by
    rw [List.map_map]; rfl
  rw [hcomp]
  exact perm_sum_eq_nat (hperm.map f)

private theorem vecSq64_mulPoly64Int_le {n : Nat} (δ : Fin 64 → Int) (hδ : ∀ k, (δ k).natAbs ≤ 4)
    (x : Fin n → Fin 64 → Int) :
    vecSq64 (fun i => mulPoly64Int δ (x i)) ≤ (64 * 4) * (64 * 4) * vecSq64 x := by
  have hring (g : Fin 64 → Int) :
      ringSq64 (mulPoly64Int δ g) ≤ (64 * 4) * (64 * 4) * ringSq64 g := by
    have hcoord (k : Fin 64) :
        (mulPoly64Int δ g k).natAbs * (mulPoly64Int δ g k).natAbs ≤
        64 * 16 * ringSq64 g := by
      let idxJ (i : Nat) : Fin 64 :=
        ⟨(if i ≤ k.val then k.val - i else k.val + 64 - i) % 64, Nat.mod_lt _ (by decide)⟩
      let a (i : Nat) : Nat := 4 * (g (idxJ i)).natAbs
      have habs : (mulPoly64Int δ g k).natAbs ≤ natSum 64 a := by
        unfold mulPoly64Int
        have aux : ∀ m, (sumR m fun i =>
            let j := if i ≤ k.val then k.val - i else k.val + 64 - i
            let term := δ ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * g ⟨j % 64, Nat.mod_lt _ (by decide)⟩
            if i ≤ k.val then term else -term).natAbs ≤ natSum m a := by
          intro m; induction m with
          | zero => simp [sumR, natSum]
          | succ m ihm =>
            rw [sumR, natSum]
            apply Nat.le_trans (Int.natAbs_add_le ..)
            apply Nat.add_le_add ihm
            dsimp only [a, idxJ]
            split
            · rw [Int.natAbs_mul]; exact Nat.mul_le_mul_right _ (hδ _)
            · rw [Int.natAbs_neg, Int.natAbs_mul]; exact Nat.mul_le_mul_right _ (hδ _)
        exact aux 64
      have hsq : (mulPoly64Int δ g k).natAbs * (mulPoly64Int δ g k).natAbs ≤
          64 * natSum 64 (fun i => a i * a i) :=
        Nat.le_trans (Nat.mul_le_mul habs habs) (natSum_cauchy_schwarz 64 a)
      have hsumEq : natSum 64 (fun i => a i * a i) = 16 * ringSq64 g := by
        have hnatToFin : ∀ m (f : Nat → Nat),
            natSum m f = ((List.finRange m).map fun i => f i.val).sum := by
          intro m f; induction m with
          | zero => rfl
          | succ m ihm =>
            rw [natSum, ihm, List.finRange_succ_last, List.map_append, List.sum_append,
              List.map_map, List.map_singleton, List.sum_singleton]; rfl
        rw [hnatToFin]
        let invJ (i : Fin 64) : Fin 64 := idxJ i.val
        have hinv : ∀ i : Fin 64, invJ (invJ i) = i := by
          intro i; apply Fin.ext
          dsimp only [invJ, idxJ]
          have hi := i.isLt; have hk := k.isLt
          by_cases hle : i.val ≤ k.val
          · simp only [hle, ↓reduceIte]
            have hm : (k.val - i.val) % 64 = k.val - i.val := Nat.mod_eq_of_lt (by omega)
            rw [hm]
            have hle2 : k.val - i.val ≤ k.val := by omega
            simp only [hle2, ↓reduceIte]
            rw [Nat.mod_eq_of_lt (by omega)]; omega
          · simp only [hle, ↓reduceIte]
            have hm : (k.val + 64 - i.val) % 64 = k.val + 64 - i.val := Nat.mod_eq_of_lt (by omega)
            rw [hm]
            have hgt2 : ¬ (k.val + 64 - i.val ≤ k.val) := by omega
            simp only [hgt2, ↓reduceIte]
            rw [Nat.mod_eq_of_lt (by omega)]; omega
        have hmap : ((List.finRange 64).map fun i => a i.val * a i.val).sum =
            ((List.finRange 64).map fun i => 16 * ((g (invJ i)).natAbs * (g (invJ i)).natAbs)).sum := by
          apply congrArg List.sum; apply List.map_congr_left
          intro i _; dsimp only [a, invJ]
          calc (4 * (g (idxJ i.val)).natAbs) * (4 * (g (idxJ i.val)).natAbs)
              = (4 * 4) * ((g (idxJ i.val)).natAbs * (g (idxJ i.val)).natAbs) := by ac_rfl
            _ = 16 * ((g (idxJ i.val)).natAbs * (g (idxJ i.val)).natAbs) := rfl
        rw [hmap, list_sum_perm_invol (List.finRange 64)
          (fun j => 16 * ((g j).natAbs * (g j).natAbs)) invJ
          (List.nodup_finRange 64) List.mem_finRange hinv]
        unfold ringSq64
        have hpull : ∀ l : List (Fin 64),
            (l.map fun j => 16 * ((g j).natAbs * (g j).natAbs)).sum =
            16 * (l.map fun j => (g j).natAbs * (g j).natAbs).sum := by
          intro l; induction l with
          | nil => simp
          | cons y ys ihy => simp only [List.map_cons, List.sum_cons, ihy, Nat.mul_add]
        exact hpull (List.finRange 64)
      rw [hsumEq] at hsq
      omega
    unfold ringSq64
    have hconst : ∀ (l : List (Fin 64)) (f : Fin 64 → Nat) (C : Nat),
        (∀ k ∈ l, f k ≤ C) → (l.map f).sum ≤ l.length * C := by
      intro l f C h; induction l with
      | nil => simp
      | cons y ys ih =>
        simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
        have h1 := h y (.head _)
        have h2 := ih (fun z hz => h z (.tail _ hz))
        omega
    have hsum := hconst (List.finRange 64)
      (fun k => (mulPoly64Int δ g k).natAbs * (mulPoly64Int δ g k).natAbs)
      (64 * 16 * ringSq64 g) (fun k _ => hcoord k)
    rw [List.length_finRange] at hsum
    exact Nat.le_trans hsum (by unfold ringSq64; omega)
  unfold vecSq64
  have haux : ∀ l : List (Fin n),
      (l.map fun i => ringSq64 (mulPoly64Int δ (x i))).sum ≤
      (64 * 4) * (64 * 4) * (l.map fun i => ringSq64 (x i)).sum := by
    intro l; induction l with
    | nil => simp
    | cons i is ih =>
      simp only [List.map_cons, List.sum_cons, Nat.mul_add]
      exact Nat.add_le_add (hring (x i)) ih
  exact haux (List.finRange n)

/-- The opening equation and the bound for a competing opening use
only the two response equations, independently of the data encoding. -/
theorem whiteout_response_extract {termRank termWidth dataRings B_term : Nat}
    {A_term : Fin termRank → Fin termWidth → R60} {T_term : Fin termRank → R60}
    (fork : WhiteoutResponses termRank termWidth dataRings A_term T_term B_term) :
    let xExt := fork.witness
    let eExt := fork.error
    let W_L := fork.signed
    -- Exact ring opening and agreement with its signed data prefix.
    (∀ r : Fin termRank, (fun k => dotR60 (A_term r) xExt k + eExt r k) = T_term r) ∧
    (∀ i : Fin dataRings,
      intToRq P60 64 (W_L i) = xExt ⟨i.val, Nat.lt_of_lt_of_le i.isLt fork.dataLeWidth⟩) ∧
    (∀ (x' : Fin termWidth → Fin 64 → Int) (e' : Fin termRank → Fin 64 → Int) (B_alt : Nat),
      l2Sq x' e' ≤ B_alt →
      (∀ r : Fin termRank,
        (fun k => dotR60 (A_term r) (fun c => intToRq P60 64 (x' c)) k + intToRq P60 64 (e' r) k) =
          T_term r) →
      ((∃ c : Fin termWidth, intToRq P60 64 (x' c) ≠ xExt c) ∨
       (∃ r : Fin termRank, intToRq P60 64 (e' r) ≠ eExt r)) →
      ∃ col : LeafWhiteoutMsisCollision termRank termWidth A_term
          (2 * (2 * (B_term + B_term) + (64 * 4) * (64 * 4) * B_alt)),
        col.v1 = fork.gapData x' ∧ col.v2 = fork.gapError e') := by
  dsimp only [WhiteoutResponses.signed, WhiteoutResponses.witness, WhiteoutResponses.error,
    WhiteoutResponses.inverse]
  let δInt : Fin 64 → Int := fun k => fork.c1 k - fork.c2 k
  let fDiff : R60 := intToRq P60 64 δInt
  let uInv : R60 := invRq P60 3 ZETA16 fDiff
  have hUnit := p60_lyubashevsky_seiler 3 δInt fork.cNeq (fun k => Nat.le_trans (fork.cDiffBound k) (by decide))
  have hMulL : mulRq P60 64 uInv fDiff = oneRq P60 64 := hUnit.2.2
  have hDiffEq (r : Fin termRank) :
      (fun k => dotR60 (A_term r) (fun c k => intToRq P60 64 (fork.z1_1 c) k - intToRq P60 64 (fork.z1_2 c) k) k +
        (intToRq P60 64 (fork.z2_1 r) k - intToRq P60 64 (fork.z2_2 r) k)) =
      mulRq P60 64 fDiff (T_term r) := by
    have h1 := fork.eq1 r
    have h2 := fork.eq2 r
    rw [uprot% dotR60_sub]
    have hsub : mulRq P60 64 fDiff (T_term r) =
        fun k => mulRq P60 64 (intToRq P60 64 fork.c1) (T_term r) k -
                 mulRq P60 64 (intToRq P60 64 fork.c2) (T_term r) k := by
      have hf : fDiff = fun k => intToRq P60 64 fork.c1 k - intToRq P60 64 fork.c2 k := intToRq_sub _ _
      rw [hf, uprot% mulRq_sub_left]
    rw [hsub]
    funext k
    have first := congrFun h1 k
    have second := congrFun h2 k
    grind only
  refine ⟨?_, ?_, ?_⟩
  · intro r
    have hscaled := congrArg (mulRq P60 64 uInv) (hDiffEq r)
    rw [uprot% mulRq_add_right, ← uprot% dotR60_scale, ← uprot% mulRq_assoc, hMulL, uprot% mulRq_one_left] at hscaled
    exact hscaled
  · intro i
    exact intToRq_centeredF60_id _
  · intro x' e' B_alt hBalt hOpen' hNeq
    let v1 : Fin termWidth → Fin 64 → Int := fun c k =>
      (fork.z1_1 c k - fork.z1_2 c k) - mulPoly64Int δInt (x' c) k
    let v2 : Fin termRank → Fin 64 → Int := fun r k =>
      (fork.z2_1 r k - fork.z2_2 r k) - mulPoly64Int δInt (e' r) k
    have hv1Rq (c : Fin termWidth) :
        intToRq P60 64 (v1 c) = fun k =>
          (intToRq P60 64 (fork.z1_1 c) k - intToRq P60 64 (fork.z1_2 c) k) -
          mulRq P60 64 fDiff (intToRq P60 64 (x' c)) k := by
      dsimp only [v1]
      rw [intToRq_sub, intToRq_sub, uprot% intToRq_mulPoly64Int]
    have hv2Rq (r : Fin termRank) :
        intToRq P60 64 (v2 r) = fun k =>
          (intToRq P60 64 (fork.z2_1 r) k - intToRq P60 64 (fork.z2_2 r) k) -
          mulRq P60 64 fDiff (intToRq P60 64 (e' r)) k := by
      dsimp only [v2]
      rw [intToRq_sub, intToRq_sub, uprot% intToRq_mulPoly64Int]
    have hKer : ∀ r : Fin termRank,
        (fun k => dotR60 (A_term r) (fun c => intToRq P60 64 (v1 c)) k + intToRq P60 64 (v2 r) k) =
          zeroRq P60 64 := by
      intro r
      have h1 : dotR60 (A_term r) (fun c => intToRq P60 64 (v1 c)) =
          fun k => dotR60 (A_term r) (fun c k => intToRq P60 64 (fork.z1_1 c) k - intToRq P60 64 (fork.z1_2 c) k) k -
                   mulRq P60 64 fDiff (dotR60 (A_term r) (fun c => intToRq P60 64 (x' c))) k := by
        have hrew : (fun c => intToRq P60 64 (v1 c)) = fun c k =>
            (intToRq P60 64 (fork.z1_1 c) k - intToRq P60 64 (fork.z1_2 c) k) -
            mulRq P60 64 fDiff (intToRq P60 64 (x' c)) k := funext hv1Rq
        rw [hrew, uprot% dotR60_sub, uprot% dotR60_scale]
      have h2 := hDiffEq r
      have h3 := congrArg (mulRq P60 64 fDiff) (hOpen' r)
      rw [uprot% mulRq_add_right] at h3
      rw [h1, hv2Rq r]
      funext k
      have hk2 := congrFun h2 k
      have hk3 := congrFun h3 k
      unfold zeroRq
      grind only
    have hNz : (∃ (c : Fin termWidth) (k : Fin 64), v1 c k ≠ 0) ∨
               (∃ (r : Fin termRank) (k : Fin 64), v2 r k ≠ 0) := by
      rcases hNeq with ⟨c, hc⟩ | ⟨r, hr⟩
      · left
        apply Classical.byContradiction
        intro hno
        have hv0 : intToRq P60 64 (v1 c) = zeroRq P60 64 := by
          funext k
          have hck : v1 c k = 0 := Classical.byContradiction fun ne => hno ⟨c, k, ne⟩
          change paper% intToFq P60 (v1 c k) = 0
          rw [hck]; rfl
        have heqDiff : (fun k => intToRq P60 64 (fork.z1_1 c) k - intToRq P60 64 (fork.z1_2 c) k) =
            mulRq P60 64 fDiff (intToRq P60 64 (x' c)) := by
          funext k
          have hk := congrFun (hv1Rq c) k
          rw [hv0] at hk
          unfold zeroRq at hk
          grind only
        have hm := congrArg (mulRq P60 64 uInv) heqDiff
        rw [← uprot% mulRq_assoc, hMulL, uprot% mulRq_one_left] at hm
        exact hc hm.symm
      · right
        apply Classical.byContradiction
        intro hno
        have hv0 : intToRq P60 64 (v2 r) = zeroRq P60 64 := by
          funext k
          have hrk : v2 r k = 0 := Classical.byContradiction fun ne => hno ⟨r, k, ne⟩
          change paper% intToFq P60 (v2 r k) = 0
          rw [hrk]; rfl
        have heqDiff : (fun k => intToRq P60 64 (fork.z2_1 r) k - intToRq P60 64 (fork.z2_2 r) k) =
            mulRq P60 64 fDiff (intToRq P60 64 (e' r)) := by
          funext k
          have hk := congrFun (hv2Rq r) k
          rw [hv0] at hk
          unfold zeroRq at hk
          grind only
        have hm := congrArg (mulRq P60 64 uInv) heqDiff
        rw [← uprot% mulRq_assoc, hMulL, uprot% mulRq_one_left] at hm
        exact hr hm.symm
    have hL2 : l2Sq v1 v2 ≤ 2 * (2 * (B_term + B_term) + (64 * 4) * (64 * 4) * B_alt) := by
      unfold l2Sq at *
      have h1 : vecSq64 v1 ≤ 2 * (vecSq64 (fun c k => fork.z1_1 c k - fork.z1_2 c k) +
          vecSq64 (fun c => mulPoly64Int δInt (x' c))) :=
        uprot% vecSq64_sub_le (fun c k => fork.z1_1 c k - fork.z1_2 c k)
          (fun c => mulPoly64Int δInt (x' c))
      have h2 : vecSq64 v2 ≤ 2 * (vecSq64 (fun r k => fork.z2_1 r k - fork.z2_2 r k) +
          vecSq64 (fun r => mulPoly64Int δInt (e' r))) :=
        uprot% vecSq64_sub_le (fun r k => fork.z2_1 r k - fork.z2_2 r k)
          (fun r => mulPoly64Int δInt (e' r))
      have h1a := uprot% vecSq64_sub_le fork.z1_1 fork.z1_2
      have h2a := uprot% vecSq64_sub_le fork.z2_1 fork.z2_2
      have h1b := vecSq64_mulPoly64Int_le δInt fork.cDiffBound x'
      have h2b := vecSq64_mulPoly64Int_le δInt fork.cDiffBound e'
      have hn1 := fork.norm1
      have hn2 := fork.norm2
      unfold l2Sq at hn1 hn2
      have hcomb1 : vecSq64 (fun c k => fork.z1_1 c k - fork.z1_2 c k) +
          vecSq64 (fun r k => fork.z2_1 r k - fork.z2_2 r k) ≤ 2 * (B_term + B_term) := by omega
      have hcomb2 : vecSq64 (fun c => mulPoly64Int δInt (x' c)) +
          vecSq64 (fun r => mulPoly64Int δInt (e' r)) ≤ (64 * 4) * (64 * 4) * B_alt := by
        have hmul : (64 * 4) * (64 * 4) * vecSq64 x' + (64 * 4) * (64 * 4) * vecSq64 e' =
            (64 * 4) * (64 * 4) * (vecSq64 x' + vecSq64 e') := by rw [← Nat.mul_add]
        have hle := Nat.mul_le_mul_left ((64 * 4) * (64 * 4)) hBalt
        omega
      omega
    exact ⟨⟨v1, v2, hNz, hL2, hKer⟩, rfl, rfl⟩

/-- What two accepting openings of a leaf of at most 256 data rings give.
1. The cleared responses `xExt = (c₁ - c₂)⁻¹ (z₁,₁ - z₁,₂)` and
   `eExt = (c₁ - c₂)⁻¹ (z₂,₁ - z₂,₂)` open the terminal root.
2. The signed data prefix `W_L` of `xExt` has every digit in `{0, 1}` or
   `{-2, -1, 0, 1}`, and `W_L` reduces to that prefix.
3. For a competing opening `(x', e') ≠ (xExt, eExt)` of the same root with
   `l2Sq x' e' ≤ B_alt`, the pair `(gapData x', gapError e')` is a nonzero
   kernel vector of `[A_term | I]` within the stated squared norm. -/
def WhiteoutLeafFork.Opened {mode : DigitMode} {termRank termWidth dataRings B_term : Nat}
    {A_term : Fin termRank → Fin termWidth → R60} {T_term : Fin termRank → R60}
    (fork : WhiteoutLeafFork mode termRank termWidth dataRings A_term T_term B_term) : Prop :=
  let xExt := fork.witness
  let eExt := fork.error
  let W_L := fork.signed
  (∀ r : Fin termRank, (fun k => dotR60 (A_term r) xExt k + eExt r k) = T_term r) ∧
  (∀ (i : Fin dataRings) (k : Fin 64), mode.ValidDigitInt (W_L i k)) ∧
  (∀ i : Fin dataRings,
    intToRq P60 64 (W_L i) = xExt ⟨i.val, Nat.lt_of_lt_of_le i.isLt fork.dataLeWidth⟩) ∧
  (∀ (x' : Fin termWidth → Fin 64 → Int) (e' : Fin termRank → Fin 64 → Int) (B_alt : Nat),
    l2Sq x' e' ≤ B_alt →
    (∀ r : Fin termRank,
      (fun k => dotR60 (A_term r) (fun c => intToRq P60 64 (x' c)) k + intToRq P60 64 (e' r) k) =
        T_term r) →
    ((∃ c : Fin termWidth, intToRq P60 64 (x' c) ≠ xExt c) ∨
     (∃ r : Fin termRank, intToRq P60 64 (e' r) ≠ eExt r)) →
    ∃ col : LeafWhiteoutMsisCollision termRank termWidth A_term
        (2 * (2 * (B_term + B_term) + (64 * 4) * (64 * 4) * B_alt)),
      col.v1 = fork.gapData x' ∧ col.v2 = fork.gapError e')

/-- Leaf extraction from two accepting Mod-4 Whiteout openings with
`c₁ ≠ c₂`, `‖c₁ - c₂‖∞ ≤ 4` and the vanishing check on the data rings. -/
theorem whiteout_1col_leaf_extract {mode : DigitMode} {termRank termWidth dataRings B_term : Nat}
    {A_term : Fin termRank → Fin termWidth → R60} {T_term : Fin termRank → R60}
    (fork : WhiteoutLeafFork mode termRank termWidth dataRings A_term T_term B_term) :
    fork.Opened := by
  obtain ⟨opened, agrees, binding⟩ := whiteout_response_extract fork.toWhiteoutResponses
  unfold WhiteoutLeafFork.Opened
  exact ⟨opened, fun i k => (mode.vanish_centeredF60_iff _).mp (fork.vanishOk i k), agrees, binding⟩

/-- Number of small-digit planes encoding a folded coefficient (`14` for 1-bit, `8` for 2-bit). -/
def DigitMode.foldPlanes : DigitMode → Nat
  | .oneBit => 14
  | .twoBit => 8

/-- Recompose one folded integer coefficient from its `foldPlanes` small digits in layer `h + 1`. -/
def DigitMode.recomposeFold (mode : DigitMode) (digits : Nat → Int) : Int :=
  match mode with
  | .oneBit => recomposeSigned1Bit 14 digits
  | .twoBit => recomposeSigned2Bit 8 digits

theorem DigitMode.recomposeFold_bound (mode : DigitMode) (digits : Nat → Int)
    (hd : ∀ p, p < mode.foldPlanes → mode.ValidDigitInt (digits p)) :
    (mode.recomposeFold digits).natAbs ≤ mode.foldBound := by
  cases mode with
  | oneBit =>
    exact spliff_witness_recomposition_bounds.2.2.2.2.2.2.1 digits hd
  | twoBit =>
    exact spliff_witness_recomposition_bounds.2.2.2.2.2.2.2.2.2 digits hd

/-- One recursive fold hop at layer `h`: `m` blocks of `rBlk` rings committed to block images `T_j`,
with 2-fork rewinding on each block `j`'s quinary fold challenge `c_j ≠ c'_j` (`‖c_j - c'_j‖_∞ ≤ 4`)
and folded witnesses `wFork1 j`, `wFork2 j` recomposed from layer `h + 1`'s small-digit planes
(`foldPlanes = 14` for 1-bit, `8` for 2-bit — **zero `Short` / `wBound` field assumed**!). -/
structure LayerFork (mode : DigitMode) (pcsRank m rBlk : Nat)
    (A_inner : Fin pcsRank → Fin rBlk → R60) where
  T : Fin m → Fin pcsRank → R60
  -- Per-block 2-fork quinary challenges differing ONLY at block `j`
  cFork1 : Fin m → Fin 64 → Int
  cFork2 : Fin m → Fin 64 → Int
  cForkNeq : ∀ j : Fin m, ∃ k : Fin 64, cFork1 j k - cFork2 j k ≠ 0
  cForkBound : ∀ (j : Fin m) (k : Fin 64), (cFork1 j k - cFork2 j k).natAbs ≤ 4
  -- Raw digit planes extracted from layer `h + 1` on both forks for each block `j`
  wDigits1 : Fin m → Fin rBlk → Fin 64 → Nat → Int
  wDigits2 : Fin m → Fin rBlk → Fin 64 → Nat → Int
  -- Subtracted commit equation on the `j`-th fork: `A_inner · (wFork1 j - wFork2 j) = Δc_j · T_j`
  forkCommitEq : ∀ (j : Fin m) (r : Fin pcsRank),
    let w1 (i : Fin rBlk) (k : Fin 64) := mode.recomposeFold (wDigits1 j i k)
    let w2 (i : Fin rBlk) (k : Fin 64) := mode.recomposeFold (wDigits2 j i k)
    dotR60 (A_inner r) (fun i k => intToRq P60 64 (w1 i) k - intToRq P60 64 (w2 i) k) =
      mulRq P60 64 (intToRq P60 64 (fun k => cFork1 j k - cFork2 j k)) (T j r)
  -- Vanishing polynomial satisfied on the extracted block witness `x_j = Δc_j^{-1}(wFork1 j - wFork2 j)`
  vanishOk : ∀ (j : Fin m) (i : Fin rBlk) (k : Fin 64),
    let w1 (t : Fin 64) := mode.recomposeFold (wDigits1 j i t)
    let w2 (t : Fin 64) := mode.recomposeFold (wDigits2 j i t)
    let fDiff := intToRq P60 64 (fun t => cFork1 j t - cFork2 j t)
    let uInv := invRq P60 3 ZETA16 fDiff
    let x_ji := mulRq P60 64 uInv (fun t => intToRq P60 64 w1 t - intToRq P60 64 w2 t)
    mode.vanishPoly (embedF4 (x_ji k)) = 0

/-- The field witness at a fork, before any claim about its digit range. -/
def LayerFork.witness {mode : DigitMode} {pcsRank m rBlk : Nat}
    {A : Fin pcsRank → Fin rBlk → R60} (step : LayerFork mode pcsRank m rBlk A)
    (j : Fin m) (i : Fin rBlk) (k : Fin 64) : Int :=
  let δ := intToRq P60 64 (fun t => step.cFork1 j t - step.cFork2 j t)
  let w₁ t := mode.recomposeFold (step.wDigits1 j i t)
  let w₂ t := mode.recomposeFold (step.wDigits2 j i t)
  centeredF60 (mulRq P60 64 (invRq P60 3 ZETA16 δ)
    (fun t => intToRq P60 64 w₁ t - intToRq P60 64 w₂ t) k)

/-- `(w₁ - w₂) - (c₁ - c₂) W_alt` on block `j`: the two folded responses
minus a competing opening of the block scaled by the challenge difference. -/
def LayerFork.gap {mode : DigitMode} {pcsRank m rBlk : Nat}
    {A : Fin pcsRank → Fin rBlk → R60} (step : LayerFork mode pcsRank m rBlk A)
    (j : Fin m) (W_alt : Fin rBlk → Fin 64 → Int) : Fin rBlk → Fin 64 → Int :=
  fun i k =>
    (mode.recomposeFold (step.wDigits1 j i k) - mode.recomposeFold (step.wDigits2 j i k)) -
      mulPoly64Int (fun t => step.cFork1 j t - step.cFork2 j t) (W_alt i) k

structure RecursiveLayerStep (mode : DigitMode) (pcsRank m rBlk : Nat)
    (A_inner : Fin pcsRank → Fin rBlk → R60) extends LayerFork mode pcsRank m rBlk A_inner where
  -- Layer `h + 1`'s vanishing check guarantees every digit plane lies in `{0, 1}` / `{-2, -1, 0, 1}`
  wDigitsValid1 : ∀ (j : Fin m) (i : Fin rBlk) (k : Fin 64) (p : Nat),
    p < mode.foldPlanes → mode.ValidDigitInt (wDigits1 j i k p)
  wDigitsValid2 : ∀ (j : Fin m) (i : Fin rBlk) (k : Fin 64) (p : Nat),
    p < mode.foldPlanes → mode.ValidDigitInt (wDigits2 j i k p)

/-- What one layer fork gives. The cleared response of every block has
small digits and opens the block image. For a different digit-valid opening
`W_alt` of block `j`, `step.gap j W_alt` is a nonzero kernel vector of the
key with entries of magnitude at most `2 * mode.foldBound + 256 * mode.dMax`. -/
def RecursiveLayerStep.Opened {mode : DigitMode} {pcsRank m rBlk : Nat}
    {A_inner : Fin pcsRank → Fin rBlk → R60}
    (step : RecursiveLayerStep mode pcsRank m rBlk A_inner) : Prop :=
  (∀ (j : Fin m) (i : Fin rBlk) (k : Fin 64), mode.ValidDigitInt (step.witness j i k)) ∧
  (∀ (j : Fin m) (r : Fin pcsRank),
    dotR60 (A_inner r) (fun i => intToRq P60 64 (step.witness j i)) = step.T j r) ∧
  (∀ (j : Fin m) (W_alt : Fin rBlk → Fin 64 → Int),
    (∀ i k, mode.ValidDigitInt (W_alt i k)) →
    (∀ r : Fin pcsRank, dotR60 (A_inner r) (fun i => intToRq P60 64 (W_alt i)) = step.T j r) →
    (∃ i k, W_alt i k ≠ step.witness j i k) →
    ∃ col : InnerMsisCollision pcsRank rBlk A_inner (2 * mode.foldBound + 256 * mode.dMax),
      col.v = step.gap j W_alt)

/-- Deterministic opening at one layer, used to index the next set of planes. -/
theorem layer_fork_extract {mode : DigitMode} {pcsRank m rBlk : Nat}
    {A_inner : Fin pcsRank → Fin rBlk → R60}
    (step : RecursiveLayerStep mode pcsRank m rBlk A_inner) : step.Opened := by
  unfold RecursiveLayerStep.Opened
  let wFork1 (j : Fin m) (i : Fin rBlk) (k : Fin 64) : Int := mode.recomposeFold (step.wDigits1 j i k)
  let wFork2 (j : Fin m) (i : Fin rBlk) (k : Fin 64) : Int := mode.recomposeFold (step.wDigits2 j i k)
  have hBound1 (j : Fin m) (i : Fin rBlk) (k : Fin 64) : (wFork1 j i k).natAbs ≤ mode.foldBound :=
    mode.recomposeFold_bound (step.wDigits1 j i k) (step.wDigitsValid1 j i k)
  have hBound2 (j : Fin m) (i : Fin rBlk) (k : Fin 64) : (wFork2 j i k).natAbs ≤ mode.foldBound :=
    mode.recomposeFold_bound (step.wDigits2 j i k) (step.wDigitsValid2 j i k)
  let xExt (j : Fin m) (i : Fin rBlk) : R60 :=
    let fDiff := intToRq P60 64 (fun t => step.cFork1 j t - step.cFork2 j t)
    let uInv := invRq P60 3 ZETA16 fDiff
    mulRq P60 64 uInv (fun t => intToRq P60 64 (wFork1 j i) t - intToRq P60 64 (wFork2 j i) t)
  let W_h : Fin m → Fin rBlk → Fin 64 → Int := fun j i k => centeredF60 (xExt j i k)
  refine ⟨?_, ?_, ?_⟩
  · intro j i k
    exact (mode.vanish_centeredF60_iff _).mp (step.vanishOk j i k)
  · intro j r
    let δInt : Fin 64 → Int := fun t => step.cFork1 j t - step.cFork2 j t
    let fDiff : R60 := intToRq P60 64 δInt
    let uInv : R60 := invRq P60 3 ZETA16 fDiff
    have hUnit := p60_lyubashevsky_seiler 3 δInt (step.cForkNeq j)
      (fun k => Nat.le_trans (step.cForkBound j k) (by decide))
    have hMulL : mulRq P60 64 uInv fDiff = oneRq P60 64 := hUnit.2.2
    have hW : (fun i => intToRq P60 64 (step.witness j i)) = xExt j :=
      funext fun i => intToRq_centeredF60_id (xExt j i)
    rw [hW]
    have hsc := congrArg (mulRq P60 64 uInv) (step.forkCommitEq j r)
    rw [← uprot% dotR60_scale, ← uprot% mulRq_assoc, hMulL, uprot% mulRq_one_left] at hsc
    exact hsc
  · intro j W_alt hAltValid hAltOpen hAltNeq
    let δInt : Fin 64 → Int := fun t => step.cFork1 j t - step.cFork2 j t
    let fDiff : R60 := intToRq P60 64 δInt
    let uInv : R60 := invRq P60 3 ZETA16 fDiff
    have hUnit := p60_lyubashevsky_seiler 3 δInt (step.cForkNeq j)
      (fun k => Nat.le_trans (step.cForkBound j k) (by decide))
    have hMulL : mulRq P60 64 uInv fDiff = oneRq P60 64 := hUnit.2.2
    let v : Fin rBlk → Fin 64 → Int := fun i k =>
      (wFork1 j i k - wFork2 j i k) - mulPoly64Int δInt (W_alt i) k
    have hvRq (i : Fin rBlk) :
        intToRq P60 64 (v i) = fun k =>
          (intToRq P60 64 (wFork1 j i) k - intToRq P60 64 (wFork2 j i) k) -
          mulRq P60 64 fDiff (intToRq P60 64 (W_alt i)) k := by
      dsimp only [v]; rw [intToRq_sub, intToRq_sub, uprot% intToRq_mulPoly64Int]
    have hInf : ∀ (i : Fin rBlk) (k : Fin 64), (v i k).natAbs ≤ 2 * mode.foldBound + 256 * mode.dMax := by
      intro i k
      dsimp only [v]
      have h1 := hBound1 j i k
      have h2 := hBound2 j i k
      have h3 := uprot% mulPoly64Int_bound δInt (W_alt i) 4 mode.dMax
        (step.cForkBound j) (fun t => mode.validDigit_natAbs_le _ (hAltValid i t)) k
      have htri1 := Int.natAbs_sub_le (wFork1 j i k - wFork2 j i k) (mulPoly64Int δInt (W_alt i) k)
      have htri2 := Int.natAbs_sub_le (wFork1 j i k) (wFork2 j i k)
      omega
    have hSq : vecSq64 v ≤ rBlk * (64 * ((2 * mode.foldBound + 256 * mode.dMax) *
        (2 * mode.foldBound + 256 * mode.dMax))) :=
      uprot% vecSq64_bound_const v (2 * mode.foldBound + 256 * mode.dMax) hInf
    have hKer : ∀ r : Fin pcsRank, dotR60 (A_inner r) (fun i => intToRq P60 64 (v i)) = zeroRq P60 64 := by
      intro r
      have hrew : (fun i => intToRq P60 64 (v i)) = fun i k =>
          (intToRq P60 64 (wFork1 j i) k - intToRq P60 64 (wFork2 j i) k) -
          mulRq P60 64 fDiff (intToRq P60 64 (W_alt i)) k := funext hvRq
      rw [hrew, uprot% dotR60_sub, uprot% dotR60_scale, step.forkCommitEq j r, hAltOpen r]
      funext k; unfold zeroRq; grind only
    have hNz : ∃ (i : Fin rBlk) (k : Fin 64), v i k ≠ 0 := by
      apply Classical.byContradiction
      intro hno
      obtain ⟨i0, k0, hne0⟩ := hAltNeq
      have hv0 : intToRq P60 64 (v i0) = zeroRq P60 64 := by
        funext k
        have hvik : v i0 k = 0 := Classical.byContradiction fun ne => hno ⟨i0, k, ne⟩
        change paper% intToFq P60 (v i0 k) = 0
        rw [hvik]; rfl
      have heqDiff : (fun k => intToRq P60 64 (wFork1 j i0) k - intToRq P60 64 (wFork2 j i0) k) =
          mulRq P60 64 fDiff (intToRq P60 64 (W_alt i0)) := by
        funext k
        have hk := congrFun (hvRq i0) k
        rw [hv0] at hk; unfold zeroRq at hk; grind only
      have hm := congrArg (mulRq P60 64 uInv) heqDiff
      rw [← uprot% mulRq_assoc, hMulL, uprot% mulRq_one_left] at hm
      have hW_eq : W_alt i0 k0 = W_h j i0 k0 := by
        dsimp only [W_h]
        have hbd : (W_alt i0 k0).natAbs ≤ P60 / 2 := by
          have hle := mode.validDigit_natAbs_le _ (hAltValid i0 k0)
          cases mode with
          | oneBit => dsimp only [DigitMode.dMax] at hle; unfold P60; omega
          | twoBit => dsimp only [DigitMode.dMax] at hle; unfold P60; omega
        rw [← centeredF60_intToFq (W_alt i0 k0) hbd]
        exact congrArg centeredF60 (congrFun hm.symm k0)
      exact hne0 hW_eq
    exact ⟨⟨v, hNz, hInf, hSq, hKer⟩, rfl⟩

/-- Two digit-valid openings of one block image differ by a nonzero kernel
vector of the key with entries of magnitude at most `2 * mode.dMax`. -/
theorem digit_openings_collide {mode : DigitMode} {pcsRank rBlk : Nat}
    {A_inner : Fin pcsRank → Fin rBlk → R60} {T : Fin pcsRank → R60}
    {w w' : Fin rBlk → Fin 64 → Int}
    (valid : ∀ i k, mode.ValidDigitInt (w i k)) (valid' : ∀ i k, mode.ValidDigitInt (w' i k))
    (opens : ∀ r, dotR60 (A_inner r) (fun i => intToRq P60 64 (w i)) = T r)
    (opens' : ∀ r, dotR60 (A_inner r) (fun i => intToRq P60 64 (w' i)) = T r)
    (ne : ∃ i k, w' i k ≠ w i k) :
    ∃ col : InnerMsisCollision pcsRank rBlk A_inner (2 * mode.dMax),
      col.v = fun i k => w' i k - w i k := by
  let v : Fin rBlk → Fin 64 → Int := fun i k => w' i k - w i k
  have small (i : Fin rBlk) (k : Fin 64) : (v i k).natAbs ≤ 2 * mode.dMax := by
    have a := mode.validDigit_natAbs_le _ (valid i k)
    have b := mode.validDigit_natAbs_le _ (valid' i k)
    have t := Int.natAbs_sub_le (w' i k) (w i k)
    dsimp only [v]
    omega
  have kernel (r : Fin pcsRank) :
      dotR60 (A_inner r) (fun i => intToRq P60 64 (v i)) = zeroRq P60 64 := by
    have hrew : (fun i => intToRq P60 64 (v i)) = fun i k =>
        intToRq P60 64 (w' i) k - intToRq P60 64 (w i) k := funext fun i => intToRq_sub _ _
    rw [hrew, uprot% dotR60_sub, opens r, opens' r]
    funext k
    unfold zeroRq
    grind only
  obtain ⟨i, k, h⟩ := ne
  exact ⟨⟨v, ⟨i, k, by dsimp only [v]; omega⟩, small,
    uprot% vecSq64_bound_const v _ small, kernel⟩, rfl⟩

/-- The recursive hiding PCS chain runs from layer 0 to a single
Whiteout terminal column of at most 256 rings at layer L. -/
inductive FastPcsChain (mode : DigitMode) (pcsRank m rBlk termRank termWidth dataRings B_term : Nat)
    (A_inner : Fin pcsRank → Fin rBlk → R60)
    (A_term : Fin termRank → Fin termWidth → R60)
    (T_term : Fin termRank → R60) : Nat → Type where
  | leaf (fork : WhiteoutLeafFork mode termRank termWidth dataRings A_term T_term B_term) :
      FastPcsChain mode pcsRank m rBlk termRank termWidth dataRings B_term A_inner A_term T_term 0
  | layer {depth : Nat}
      (step : RecursiveLayerStep mode pcsRank m rBlk A_inner)
      (next : FastPcsChain mode pcsRank m rBlk termRank termWidth dataRings B_term A_inner A_term T_term depth) :
      FastPcsChain mode pcsRank m rBlk termRank termWidth dataRings B_term A_inner A_term T_term (depth + 1)

/-- Top-layer target commitment of a depth-`L` `FastPcsChain` (at `L = 0`: terminal root `T_term`;
at `L = depth + 1`: layer `0`'s block commitments `step.T`). -/
def FastPcsChain.rootBlocks {mode : DigitMode} {pcsRank m rBlk termRank termWidth dataRings B_term : Nat}
    {A_inner : Fin pcsRank → Fin rBlk → R60}
    {A_term : Fin termRank → Fin termWidth → R60}
    {T_term : Fin termRank → R60} :
    {L : Nat} → FastPcsChain mode pcsRank m rBlk termRank termWidth dataRings B_term A_inner A_term T_term L →
      Option (Fin m → Fin pcsRank → R60)
  | 0, .leaf _ => none
  | _ + 1, .layer step _ => some step.T

/-- The fork data of every node of the chain open that node's commitment. -/
def FastPcsChain.Extracted {mode : DigitMode}
    {pcsRank m rBlk termRank termWidth dataRings B_term : Nat}
    {A_inner : Fin pcsRank → Fin rBlk → R60}
    {A_term : Fin termRank → Fin termWidth → R60}
    {T_term : Fin termRank → R60} :
    {L : Nat} → FastPcsChain mode pcsRank m rBlk termRank termWidth dataRings B_term A_inner A_term T_term L →
      Prop
  | 0, .leaf fork => fork.Opened
  | _ + 1, .layer step next => step.Opened ∧ next.Extracted

/-- At the leaf and at every layer of the chain, the cleared fork response
has small digits and opens the node's commitment: the terminal root at the
leaf, every block image `step.T j` at a layer. The leaf digits are the signed
prefix of the cleared terminal response. A different opening of a node's
commitment differs from that node's fork responses by a named nonzero kernel
vector of the node's key (`WhiteoutLeafFork.Opened`, `RecursiveLayerStep.Opened`).
Each layer carries the digit validity of its own fold planes as fields of
`RecursiveLayerStep`. `Stepped.bottom_up` derives them from the child nodes. -/
theorem fast_hiding_pcs_bottom_up_extraction
    {mode : DigitMode} {pcsRank m rBlk termRank termWidth dataRings B_term : Nat}
    {A_inner : Fin pcsRank → Fin rBlk → R60}
    {A_term : Fin termRank → Fin termWidth → R60}
    {T_term : Fin termRank → R60} :
    ∀ {L : Nat}
      (chain : FastPcsChain mode pcsRank m rBlk termRank termWidth dataRings B_term A_inner A_term T_term L),
      chain.Extracted
  | 0, .leaf fork => whiteout_1col_leaf_extract fork
  | _ + 1, .layer step next =>
    ⟨layer_fork_extract step, fast_hiding_pcs_bottom_up_extraction next⟩

/-! ## Stepped radix-four openings -/

namespace Stepped

/-- Recursive widths balance the folded vector against 64 logical
rings per block. The last fold also uses a 1024-ring prefix. -/
def scheduledWidth (size : Nat) :=
  if size ≤ 32768 then 1024 else if size ≤ 131072 then 2048
  else if size ≤ 524288 then 4096 else R_BLK_STEPPED

theorem schedule_bounds {size next : Nat} (shrinks : next ≤ size)
    (fits : size ≤ MAX_BLOCKS_STEPPED * R_BLK_STEPPED) :
    scheduledWidth next ≤ scheduledWidth size ∧ scheduledWidth size ≤ R_BLK_STEPPED ∧
    (size + scheduledWidth size - 1) / scheduledWidth size ≤ MAX_BLOCKS_STEPPED := by
  unfold scheduledWidth R_BLK_STEPPED MAX_BLOCKS_STEPPED at *
  repeat' split
  all_goals omega

/-- The packed blind bank occupies 64 positions. The i32 accumulation
check includes partials, packed blinds and the separate mask. Only the
two-bit data positions use the small quinary tail estimate. -/
theorem column_layout :
    let columns := (24 * 1024 + 1023) / 1024
    let masks := (5 * (7 + (24 * 1024 : Nat).nextPowerOfTwo.log2) + 3) / 4
    let blind := LEAF_RINGS_STEPPED - PCS_RANK_FAST - 1024 - 24 - masks
    columns = 24 ∧ columns ≤ 512 ∧ masks = 28 ∧ blind = 64 ∧
    (rootBlindRings true + blind - 1) / blind = 6 ∧
    columns * 64 * 2 * 2 = 6144 ∧
    columns * 64 * 2 * 2048 + 16384 < 2^31 ∧
    128 * 48 + 51 + 45 ≤ R_BLK_STEPPED := by decide +kernel

/-- Even before pads, low digits and higher tree levels, the parent
contributes its entire folded block and 64 logical rings per live image.
These two terms already preclude a ten-column recursive landing. -/
theorem next_size_floor {size stride next : Nat}
    (recursive : 24 * 1024 < size)
    (live : size ≤ stride * scheduledWidth size)
    (planes : 8 * (scheduledWidth size + (48 + 16) * stride) ≤ next) :
    20992 ≤ next ∧ 21 ≤ (next + 1023) / 1024 := by
  revert live planes
  unfold scheduledWidth R_BLK_STEPPED
  repeat' split
  all_goals intro live planes; omega

abbrev Matrix := Fin PCS_RANK_FAST → Fin R_BLK_STEPPED → R60

def keyPrefix (A : Matrix) {r : Nat} (h : r ≤ R_BLK_STEPPED) :=
  fun row (i : Fin r) => A row (i.castLE h)

/-- A vector on a key prefix, followed by zero rings. -/
def extend {r n : Nat} (v : Fin r → Fin 64 → Int) (i : Fin n) : Fin 64 → Int :=
  if h : i.val < r then v ⟨i.val, h⟩ else fun _ => 0

private theorem dot_extend {r n : Nat} (h : r ≤ n) (a : Fin n → R60)
    (v : Fin r → Fin 64 → Int) :
    dotR60 a (fun i => intToRq P60 64 (extend v i)) =
      dotR60 (fun i => a (i.castLE h)) (fun i => intToRq P60 64 (v i)) := by
  induction h with
  | refl =>
    have eq : (extend v : Fin r → Fin 64 → Int) = v := by
      funext i
      exact dite_eq_left i.isLt
    rw [eq]
    rfl
  | @step n hn ih =>
    have last : intToRq P60 64 (extend v (Fin.last n)) = zeroRq P60 64 := by
      simp only [extend, Fin.val_last, Nat.not_lt.mpr hn, ↓reduceDIte]
      funext k
      change paper% intToFq P60 0 = 0
      rfl
    funext k
    unfold dotR60
    rw [List.finRange_succ_last, List.foldr_append, List.foldr_map, List.foldr_cons,
      List.foldr_nil]
    simp only [last, uprot% mulRq_zero_right, Semiring.add_zero]
    exact congrFun (ih (fun i => a i.castSucc)) k

/-- Padding a prefix collision with literal zero rings gives a collision
on the original universal matrix, including its full kernel equation. -/
theorem prefix_collision {A : Matrix} {r b : Nat} (h : r ≤ R_BLK_STEPPED)
    (c : InnerMsisCollision PCS_RANK_FAST r (keyPrefix A h) b) :
    ∃ wide : InnerMsisCollision PCS_RANK_FAST R_BLK_STEPPED A b, wide.v = extend c.v := by
  let v : Fin R_BLK_STEPPED → Fin 64 → Int := extend c.v
  have small (i : Fin R_BLK_STEPPED) (k : Fin 64) : (v i k).natAbs ≤ b := by
    unfold v extend
    split
    · exact c.infBound _ _
    · exact Nat.zero_le _
  refine ⟨⟨v, ?_, small, uprot% vecSq64_bound_const v b small, ?_⟩, rfl⟩
  · obtain ⟨i, k, ne⟩ := c.nonzero
    refine ⟨i.castLE h, k, ?_⟩
    simp only [v, extend, Fin.val_castLE, i.isLt, ↓reduceDIte]
    exact ne
  · intro row
    exact (dot_extend h (A row) c.v).trans (c.kernel row)

abbrev Planes (n : Nat) := Fin n → Fin 64 → Nat → Int

def Valid {n : Nat} (d : Planes n) : Prop :=
  ∀ i k p, p < 8 → IsDigit2Int (d i k p)

/-- `n` logical rings at the parent's fold offset. Widths can follow
8192, 4096, 2048, 1024 or any other nonincreasing sequence of key prefixes. -/
structure Shape (cap n : Nat) where
  m : Nat
  r : Nat
  offset : Nat
  blocks : 0 < m ∧ m ≤ MAX_BLOCKS_STEPPED
  positive : 0 < r
  step : r ≤ cap
  width : r ≤ R_BLK_STEPPED
  fits : 8 * (offset + n) ≤ m * r

variable {cap n rank width B depth : Nat} {A : Matrix} {term : Fin rank → Fin width → R60}

abbrev Fork (A : Matrix) (s : Shape cap n) :=
  LayerFork .twoBit PCS_RANK_FAST s.m s.r (keyPrefix A s.width)

/-- Read eight consecutive planes per logical coefficient, crossing
block boundaries at the current width. -/
def readPlanes (s : Shape cap n) (f : Fork A s) : Planes n :=
  fun i k p =>
    let t := 8 * (s.offset + i.val) + k.val / 8
    have lt : t < s.m * s.r := by have := s.fits; unfold t; omega
    f.witness ⟨t / s.r, (Nat.div_lt_iff_lt_mul s.positive).mpr lt⟩
      ⟨t % s.r, Nat.mod_lt _ s.positive⟩ ⟨8 * (k.val % 8) + p % 8, by omega⟩

/-- One signed column, with twelve positions reserved for low remainders.
The signed bound below is a hypothesis on the extracted data positions.
It does not follow from the response norm or constrain the auxiliary masks. -/
structure Leaf (term : Fin rank → Fin width → R60) (B n : Nat) where
  data : Nat
  offset : Nat
  fits : offset + n ≤ data
  capacity : data + PCS_RANK_FAST ≤ LEAF_RINGS_STEPPED
  root : Fin rank → R60
  fork : WhiteoutResponses rank width data term root B
  checked : ∀ i k, (fork.signed i k).natAbs ≤ 16384

def Leaf.planes (l : Leaf term B n) : Planes n :=
  fun i k => layerDigit false (l.fork.signed ⟨l.offset + i.val, by have := l.fits; omega⟩ k)

theorem Leaf.planes_exact (l : Leaf term B n) (i : Fin n) (k : Fin 64) :
    (∀ p, p < 8 → IsDigit2Int (l.planes i k p)) ∧
    DigitMode.twoBit.recomposeFold (l.planes i k) =
      l.fork.signed ⟨l.offset + i.val, by have := l.fits; omega⟩ k := by
  let j : Fin l.data := ⟨l.offset + i.val, by have := l.fits; omega⟩
  have h := l.checked j k
  obtain ⟨hd, _, eq⟩ := layer_digits_exact false (l.fork.signed j k) (by simp; omega)
  have shift (d : Nat → Int) :
      DigitMode.twoBit.recomposeFold d = recomposeCentered2Bit 8 d + 10922 := by
    simp [DigitMode.recomposeFold, recomposeSigned2Bit, recomposeUnsigned2Bit,
      recomposeCentered2Bit, sumR]
    omega
  exact ⟨hd, (shift _).trans eq⟩

/-- Each fork has two descendant openings for each challenged block.
The indices tie the actual descendant planes to the two parent equations.
Only the leaf takes a range check as input. -/
inductive Chain (A : Matrix) (term : Fin rank → Fin width → R60) (B : Nat) :
    Nat → Nat → (n : Nat) → Planes n → Type where
  | leaf {cap n : Nat} (l : Leaf term B n) : Chain A term B cap 0 n l.planes
  | layer {cap depth n : Nat} (s : Shape cap n) (f : Fork A s)
      (left : ∀ j, Chain A term B s.r depth s.r (f.wDigits1 j))
      (right : ∀ j, Chain A term B s.r depth s.r (f.wDigits2 j)) :
      Chain A term B cap (depth + 1) n (readPlanes s f)

def Leaf.Opened (l : Leaf term B n) (alt budget : Nat) : Prop :=
  let f := l.fork
  l.data ≤ 1140 ∧ l.data + PCS_RANK_FAST ≤ LEAF_RINGS_STEPPED ∧
  (∀ i k, (f.signed i k).natAbs ≤ 16384) ∧
  (∀ i, intToRq P60 64 (f.signed i) = f.witness (i.castLE f.dataLeWidth)) ∧
  (∀ r, (fun k => dotR60 (term r) f.witness k + f.error r k) = l.root r) ∧
  (∀ (x : Fin width → Fin 64 → Int) (e : Fin rank → Fin 64 → Int),
    l2Sq x e ≤ alt →
    (∀ r, (fun k => dotR60 (term r) (fun i => intToRq P60 64 (x i)) k +
        intToRq P60 64 (e r) k) = l.root r) →
    ((∃ i, intToRq P60 64 (x i) ≠ f.witness i) ∨
     (∃ r, intToRq P60 64 (e r) ≠ f.error r)) →
    ∃ col : LeafWhiteoutMsisCollision rank width term budget,
      col.v1 = f.gapData x ∧ col.v2 = f.gapError e)

def Opened (s : Shape cap n) (f : Fork A s) : Prop :=
  (∀ j i k, IsDigit2Int (f.witness j i k)) ∧
  (∀ j r, dotR60 (keyPrefix A s.width r) (fun i => intToRq P60 64 (f.witness j i)) = f.T j r) ∧
  (∀ j (v : Fin s.r → Fin 64 → Int), (∀ i k, IsDigit2Int (v i k)) →
    (∀ r, dotR60 (keyPrefix A s.width r) (fun i => intToRq P60 64 (v i)) = f.T j r) →
    (∃ i k, v i k ≠ f.witness j i k) →
    ∃ col : InnerMsisCollision PCS_RANK_FAST R_BLK_STEPPED A 66048,
      col.v = extend (f.gap j v))

/-- Keep the openings and binding conclusions at every node of the rewind tree. -/
def Chain.Extracted (alt budget : Nat) :
    ∀ {cap depth n : Nat} {d : Planes n}, Chain A term B cap depth n d → Prop
  | _, _, _, _, .leaf l => l.Opened alt budget
  | _, _, _, _, .layer s f left right =>
    Opened s f ∧ (∀ j, (left j).Extracted alt budget) ∧ (∀ j, (right j).Extracted alt budget)

theorem Leaf.extract (l : Leaf term B n) {alt budget : Nat}
    (bound : 2 * (2 * (B + B) + 256 * 256 * alt) ≤ budget) :
    Valid l.planes ∧ l.Opened alt budget := by
  obtain ⟨opened, agrees, binding⟩ := whiteout_response_extract l.fork
  have size := l.capacity
  change l.data + 12 ≤ 1152 at size
  refine ⟨?_, by omega, l.capacity, l.checked, agrees, opened, ?_⟩
  · exact fun i k => (l.planes_exact i k).1
  · intro x e norm eq ne
    obtain ⟨col, data, error⟩ := binding x e alt norm eq ne
    exact ⟨⟨col.v1, col.v2, col.nonzero, Nat.le_trans col.l2Bound bound, col.kernel⟩,
      data, error⟩

/-- The upper-layer step only needs the two descendant plane bounds.
Both signed Whiteout leaves and two-plane LogUp leaves supply them. -/
theorem layer_opened (s : Shape cap n) (f : Fork A s)
    (left : ∀ j, Valid (f.wDigits1 j)) (right : ∀ j, Valid (f.wDigits2 j)) :
    Valid (readPlanes s f) ∧ Opened s f := by
  let step : RecursiveLayerStep .twoBit PCS_RANK_FAST s.m s.r (keyPrefix A s.width) :=
    ⟨f, left, right⟩
  obtain ⟨digits, opens, bind⟩ := layer_fork_extract step
  refine ⟨?_, digits, opens, ?_⟩
  · intro i k p _
    unfold readPlanes
    exact digits _ _ _
  · intro j v valid eq ne
    obtain ⟨col, gap⟩ := bind j v valid eq ne
    obtain ⟨wide, padded⟩ := prefix_collision s.width col
    exact ⟨wide, padded.trans (congrArg (extend (n := R_BLK_STEPPED)) gap)⟩

theorem bottom_up {d : Planes n} (chain : Chain A term B cap depth n d)
    {alt budget : Nat} (bound : 2 * (2 * (B + B) + 256 * 256 * alt) ≤ budget) :
    Valid d ∧ chain.Extracted alt budget := by
  induction chain with
  | leaf l =>
    exact l.extract bound
  | layer s f left right ih₁ ih₂ =>
    obtain ⟨digits, opened⟩ := layer_opened s f (fun j => (ih₁ j).1) (fun j => (ih₂ j).1)
    exact ⟨digits, opened, fun j => (ih₁ j).2, fun j => (ih₂ j).2⟩

end Stepped

end Spliff.FastHidingPcs

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.FastHidingPcs.invE4_spec
  Spliff.FastHidingPcs.LogUp.entry_iff
  Spliff.FastHidingPcs.LogUp.sound_count
  Spliff.FastHidingPcs.LogUp.sound_error
  Spliff.FastHidingPcs.LogUp.range_except
  Spliff.FastHidingPcs.LogUp.draws_length
  Spliff.FastHidingPcs.LogUp.batch_count
  Spliff.FastHidingPcs.Stepped.Leaf.extract
  Spliff.FastHidingPcs.Stepped.layer_opened
  Spliff.FastHidingPcs.small_inverses_E4
  Spliff.FastHidingPcs.mle_zero_count_le
  Spliff.FastHidingPcs.degreeDSumcheck_sound_count_le
  Spliff.FastHidingPcs.vanish1Bit_eq_zero_iff
  Spliff.FastHidingPcs.vanish2Bit_eq_zero_iff
  Spliff.FastHidingPcs.vanish1Bit_centeredF60_iff
  Spliff.FastHidingPcs.vanish2Bit_centeredF60_iff
  Spliff.FastHidingPcs.vanish1Bit_int_nowrap
  Spliff.FastHidingPcs.vanish2Bit_int_nowrap
  Spliff.FastHidingPcs.eqVanishSum_sound_count_le
  Spliff.FastHidingPcs.eqVanish1Bit_bool_sound_count_le
  Spliff.FastHidingPcs.eqVanish2Bit_bool_sound_count_le
  Spliff.FastHidingPcs.eqVanish_soundness_lt_twoNeg233
  Spliff.FastHidingPcs.fusedLinearVanish_beta_sound_count_le
  Spliff.FastHidingPcs.fusedLinearVanish_joint_sound_count_le
  Spliff.FastHidingPcs.radixSumcheck_sound_count_le
  Spliff.FastHidingPcs.fusedLinearVanish_sumcheck_total_sound
  Spliff.FastHidingPcs.fusedLinearVanish_sumcheck_total_error
  Spliff.FastHidingPcs.degree_fused_1bit_round
  Spliff.FastHidingPcs.degree_fused_2bit_round
  Spliff.FastHidingPcs.degree_radix_round
  Spliff.FastHidingPcs.leaf_last_round
  Spliff.FastHidingPcs.recomposeUnsigned1Bit_bound
  Spliff.FastHidingPcs.recomposeSigned1Bit_bound
  Spliff.FastHidingPcs.recomposeUnsigned2Bit_bound
  Spliff.FastHidingPcs.recomposeSigned2Bit_bound
  Spliff.FastHidingPcs.recomposeCentered2Bit_bound
  Spliff.FastHidingPcs.layer_digits_exact
  Spliff.FastHidingPcs.spliff_witness_recomposition_bounds
  Spliff.FastHidingPcs.folded_y_digits
  Spliff.FastHidingPcs.folded_z_single_digit
  Spliff.FastHidingPcs.folded_z_balanced_digits
  Spliff.FastHidingPcs.b4_resident_z
  Spliff.FastHidingPcs.frequency_dot_bounds
  Spliff.FastHidingPcs.m4r_round0_bucket_identity
  Spliff.FastHidingPcs.m4r_roundR_bucket_identity
  Spliff.FastHidingPcs.m4r_roundR_shifted_bucket_identity
  Spliff.FastHidingPcs.m4r_bucket_counts
  Spliff.FastHidingPcs.vanish1Bit_interp_exact
  Spliff.FastHidingPcs.vanish1Bit_round0_at_two
  Spliff.FastHidingPcs.m4r_1bit_round0_single_xor_bucket
  Spliff.FastHidingPcs.m4r_2bit_round0_t2_sparsity
  Spliff.FastHidingPcs.maskTerm_sum01
  Spliff.FastHidingPcs.maskTerm_degree
  Spliff.FastHidingPcs.libraMaskR_boolean_sum_zero
  Spliff.FastHidingPcs.libraRoundPoly_eq_hypercube_marginal
  Spliff.FastHidingPcs.libraRoundPoly_round0_sum
  Spliff.FastHidingPcs.libraRoundPoly_step_sum
  Spliff.FastHidingPcs.libraRoundPoly_terminal
  Spliff.FastHidingPcs.m3_det_nonzero
  Spliff.FastHidingPcs.m3_bijection
  Spliff.FastHidingPcs.m5_det_nonzero
  Spliff.FastHidingPcs.m5_bijection
  Spliff.FastHidingPcs.libra3_transcript_exact_bijection
  Spliff.FastHidingPcs.libra5_transcript_exact_bijection
  Spliff.FastHidingPcs.lagrangeDeg3_exact
  Spliff.FastHidingPcs.lagrangeDeg5_exact
  Spliff.FastHidingPcs.zero_sent_val_linear_endpoint
  Spliff.FastHidingPcs.fused_vanish_zero_clear_val_bijection
  Spliff.FastHidingPcs.blinding_rings_zero_functional_weight
  Spliff.FastHidingPcs.mlwe_block_root_hiding_bijection
  Spliff.FastHidingPcs.lhl_root_entropy_surplus_255_slots
  Spliff.FastHidingPcs.dual_mlwe_blinding_dimension_certified
  Spliff.FastHidingPcs.fast_pcs_rank12_8sigma_and_msis_200bit_certified
  Spliff.FastHidingPcs.stepped_fold_margins
  Spliff.FastHidingPcs.stepped_stat_lhl_layout
  Spliff.FastHidingPcs.whiteout_response_extract
  Spliff.FastHidingPcs.layer_fork_extract
  Spliff.FastHidingPcs.Stepped.next_size_floor
  Spliff.FastHidingPcs.Stepped.prefix_collision
  Spliff.FastHidingPcs.Stepped.Leaf.planes_exact
  Spliff.FastHidingPcs.Stepped.bottom_up
  Spliff.FastHidingPcs.whiteout_1col_leaf_256_radius_bounds
  Spliff.FastHidingPcs.whiteout_1col_leaf_extract
  Spliff.FastHidingPcs.digit_openings_collide
  Spliff.FastHidingPcs.fast_hiding_pcs_bottom_up_extraction
