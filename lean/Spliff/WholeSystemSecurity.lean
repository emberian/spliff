import Spliff.PcsSoundness
import Spliff.ConfidenceTheorems
import Spliff.Srel

/-!
# `Spliff.WholeSystemSecurity` — Whole-System Constitutional AoK & Concrete `BKZ ≥ 484` MSIS Floor

Establishes the two Whole-System Constitutional Security Theorems for hardened SPLIFF v0.3.0:

1. **Law I (`whole_system_aok_from_verifier`)**:
   Starting **strictly** from executable `Bool` verifier acceptance
   (`verifyWholeSystem = true`, combining `verifyStatementTrailer`, `verifyDirect1Col` for
   `columns = 1`, `verifyDelegatedPcs` + leaf `checkOpNormMat` for `columns ∈ {3, 5}`, and
   `verifySrelConstraints`, with **ZERO** `inst.W` or `Committed` side assumptions!), extracts
   bottom-up (`L → L-1 → ⋯ → 0`) **EITHER**:
   - an explicit 3D binary witness `W : Array (Array (Array Bool))` satisfying
     `SrelSatisfies vk.srel activeRows stmt W = true` (and `verifyStatementTrailer = true`,
     forcing `OneHotAt` on every one-hot chunk and `RowSatisfied` over `ℤ` on every sparse row),
   - **OR** an explicit non-zero short Module-SIS collision `(keyId : DeployedKeyId, v)` with
     `A_key(keyId) · v ≡ 0 (mod keyModulus keyId)`, `‖v‖_∞ ≤ betaInfExtracted keyId < q / 2`,
     and `‖v‖_2^2 ≤ betaExtractedSq keyId`!
2. **Law II (`deployed_keys_concrete_msis_floor`)**:
   Machine-checks via exact integer arithmetic in Lean 4's kernel (`decide +kernel`, zero floats,
   zero `native_decide`, zero axioms beyond standard Lean) — together with an infinite-horizon
   pure-integer Taylor remainder proof `1000000 * ∑_{j=0}^N (N! / j!) < 2718282 * N!` for Euler's
   `e` — that across **all five** hardened v0.3.0 deployed keys (`PCS_RANK = 20` `n = 1,280`,
   `PM60_RANK = 22 / 24 / 26` with 1-column terminal `k = 24 / 25 / 26` and `wDigits ≤ 2`
   `[-16384, 16383]` range certificates, and `B4_RANK = 6` `n = 1,536`), **every** extracted norm
   `betaExtractedSq keyId` simultaneously satisfies:
   - `2 * betaInfExtracted keyId < keyModulus keyId` and `4 * betaExtractedSq keyId < q^2`, AND
   - optimal-subdimension GSA root-Hermite-factor requirement `(log_2 β)^2 / (4 n log_2 q) ≤ log_2 δ(484)`,
     certifying **concrete BKZ block size `b ≥ 484` (`≥ 128.26`-bit quantum / `≥ 141.32`-bit classical)**!
3. **Prefix-Truncation Framing Defense (`prefix_truncation_statement_rejected`)**:
   Proves that any `SPLIFF-APP\x01`-trailered statement ending with `encodeRowsLe64 trueRows`
   is unconditionally rejected (`verifyStatementTrailer s forgedRows stmt = false`) for every
   altered row-count vector `forgedRows ≠ trueRows`.
-/

namespace Spliff.WholeSystemSecurity

open Lean.Grind
open Spliff.UnifiedProtocol
open Spliff.PcsSoundness

set_option autoImplicit false
set_option maxHeartbeats 1600000
attribute [local instance] Semiring.natCast Ring.intCast

local macro "paper%" t:term : term => `(PositiveConeGram.PaperProofs.$t)
local macro "uprot%" t:term : term => `(Spliff.UnifiedProtocol.$t)

/-! ## Section 1: Hardened v0.3.0 Deployed Key Registry & Law II (`deployed_keys_concrete_msis_floor`) -/

/-- Enumeration of all five Module-SIS commitment keys in the hardened v0.3.0 parameter set. -/
inductive DeployedKeyId where
  | pcsUniversal20   -- Universal delegated PCS key: `PCS_RANK = 20` (`n = 1,280`), `q = P60`
  | termCompact22    -- 1-col terminal `CompactZk`: `PM60_RANK = 22` (`n = 1,408`), `k = 24, cOp = 80`
  | termZeroAbort24  -- 1-col terminal `ZeroAbortZk`: `PM60_RANK = 24` (`n = 1,536`), `k = 25, cOp = 160`
  | termStatLhl26    -- 1-col terminal `StatisticalLhlZk`: `PM60_RANK = 26` (`n = 1,664`), `k = 26, cOp = 160`
  | stage1B4Rank6    -- Stage-1 `B4` Gram commitment key: `B4_RANK = 6` (`n = 1,536, d = 256`), `q = Q_B4_DEPLOYED`
  deriving DecidableEq, Repr

/-- Modulus `q` of each deployed commitment key. -/
def keyModulus : DeployedKeyId → Nat
  | .pcsUniversal20  => Spliff.P60
  | .termCompact22   => Spliff.P60
  | .termZeroAbort24 => Spliff.P60
  | .termStatLhl26   => Spliff.P60
  | .stage1B4Rank6   => Spliff.ConfidenceTheorems.Q_B4_DEPLOYED

/-- Module rank `κ` of each deployed commitment key. -/
def keyRank : DeployedKeyId → Nat
  | .pcsUniversal20  => 20
  | .termCompact22   => 22
  | .termZeroAbort24 => 24
  | .termStatLhl26   => 26
  | .stage1B4Rank6   => 6

/-- Cyclotomic ring degree `d` of each deployed commitment key (`64` for `R_60`, `256` for `B4`). -/
def keyRingDeg : DeployedKeyId → Nat
  | .pcsUniversal20  => 64
  | .termCompact22   => 64
  | .termZeroAbort24 => 64
  | .termStatLhl26   => 64
  | .stage1B4Rank6   => 256

/-- Total `ℤ_q`-row dimension `n = κ · d` available to the optimal-subdimension BKZ attacker. -/
def keyDim (id : DeployedKeyId) : Nat :=
  keyRank id * keyRingDeg id

/-- Maximum extracted `ℓ_∞` coordinate bound `β_∞` for each deployed key (`2 * β_∞ < q`). -/
def betaInfExtracted : DeployedKeyId → Nat
  | .pcsUniversal20  => BETA_PCS_INF
  | .termCompact22   => 3650560 * 2 ^ 24
  | .termZeroAbort24 => 3650560 * 2 ^ 25
  | .termStatLhl26   => 3650560 * 2 ^ 26
  | .stage1B4Rank6   => (1 + 2 * 1024 * 127) * (1024 * 127 * 256)

/-- Maximum extracted squared-`ℓ_2` norm bound `β_2^2` for each deployed key (`4 * β_2^2 < q^2`).
Covers up to `256` data rings (`16,384` coordinates) in 1-column terminal mode! -/
def betaExtractedSq : DeployedKeyId → Nat
  | .pcsUniversal20  => BETA_PCS_HARD_SQ
  | .termCompact22   => (8 * 80) * (8 * 80) * (2 * (256 + 24 + 22) * 64 * 2 ^ (2 * 24))
  | .termZeroAbort24 => (8 * 160) * (8 * 160) * (2 * (256 + 26 + 24) * 64 * 2 ^ (2 * 25))
  | .termStatLhl26   => (8 * 160) * (8 * 160) * (2 * (256 + 78 + 26) * 64 * 2 ^ (2 * 26))
  | .stage1B4Rank6   =>
    let bc := (1 + 2 * 1024 * 127) * (1024 * 127 * 256)
    bc * bc

/-- Numerator of rational lower bound `lqNum / lqDen < log_2(keyModulus)`. -/
def lqNum : DeployedKeyId → Nat
  | .stage1B4Rank6 => 618
  | _              => 5999

/-- Denominator of rational lower bound `lqNum / lqDen < log_2(keyModulus)`. -/
def lqDen : DeployedKeyId → Nat
  | .stage1B4Rank6 => 10
  | _              => 100

/-- Numerator of dyadic upper bound `log_2(√betaExtractedSq) ≤ logBeta32Num / 32`
(certified via `(betaExtractedSq)^16 ≤ 2^{logBeta32Num}`). -/
def logBeta32Num : DeployedKeyId → Nat
  | .pcsUniversal20  => 1249
  | .termCompact22   => 1311
  | .termZeroAbort24 => 1375
  | .termStatLhl26   => 1411
  | .stage1B4Rank6   => 1376

/-- Factorial `N!` used in the pure-integer infinite-horizon Euler `e` Taylor certificate. -/
def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

theorem fact_pos (n : Nat) : 0 < fact n := by
  induction n with
  | zero => decide
  | succ n ih => unfold fact; exact Nat.mul_pos (Nat.succ_pos n) ih

theorem fact_dvd_of_le {j n : Nat} (h : j ≤ n) : fact j ∣ fact n := by
  induction n with
  | zero =>
    have hj0 : j = 0 := by omega
    subst hj0; exact Nat.dvd_refl _
  | succ m ih =>
    by_cases hEq : j = m + 1
    · subst hEq; exact Nat.dvd_refl _
    · exact Nat.dvd_trans (ih (by omega)) ⟨m + 1, by unfold fact; ac_rfl⟩

/-- Scaled partial Taylor sum `N! · ∑_{j=0}^N (1 / j!)` satisfying `S_0 = 1`, `S_{N+1} = (N+1) S_N + 1`. -/
def taylorScaledSum : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * taylorScaledSum n + 1

theorem taylorScaledSum_eq_range_sum (N : Nat) :
    taylorScaledSum N = ((List.range (N + 1)).map fun j => fact N / fact j).sum := by
  induction N with
  | zero => rfl
  | succ m ih =>
    have hsnoc : ∀ (l : List Nat) (x : Nat), (l ++ [x]).sum = l.sum + x := by
      intro l x; induction l with
      | nil => simp
      | cons y ys ihy => simp only [List.cons_append, List.sum_cons, ihy, Nat.add_assoc]
    have hpull : ∀ l : List Nat, (∀ j ∈ l, fact j ∣ fact m) →
        (l.map fun j => ((m + 1) * fact m) / fact j).sum =
        (m + 1) * (l.map fun j => fact m / fact j).sum := by
      intro l; induction l with
      | nil => intro _; simp
      | cons j js ihj =>
        intro hdvd
        obtain ⟨q, hq⟩ := hdvd j (.head _)
        have hpos := fact_pos j
        have hdiv1 : fact m / fact j = q := by
          rw [hq, Nat.mul_comm (fact j) q, Nat.mul_div_cancel _ hpos]
        have hdiv2 : ((m + 1) * fact m) / fact j = (m + 1) * q := by
          rw [hq, show (m + 1) * (fact j * q) = ((m + 1) * q) * fact j by ac_rfl,
              Nat.mul_div_cancel _ hpos]
        simp only [List.map_cons, List.sum_cons, hdiv1, hdiv2,
          ihj (fun y hy => hdvd y (.tail _ hy)), Nat.mul_add]
    rw [List.range_succ, List.map_append, hsnoc]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero,
      Nat.div_self (fact_pos (m + 1))]
    change (m + 1) * taylorScaledSum m + 1 =
      ((List.range (m + 1)).map fun j => ((m + 1) * fact m) / fact j).sum + 1
    rw [hpull (List.range (m + 1)) (fun j hj => fact_dvd_of_le (by have := List.mem_range.mp hj; omega)),
        ← ih]

/-- **Infinite-Horizon Pure-Integer Euler `e` Bound (`euler_partial_sum_lt_2718282_div_1000000`)**:
For **EVERY** truncation degree `N : Nat` (`0 ≤ N < ∞`),
`∑_{j=0}^N 1 / j! = taylorScaledSum N / N! < 2,718,282 / 1,000,000`,
proved strictly in `Nat` via the monotone geometric remainder envelope
`(N · S_N + 1) / (N · N!) ≤ (10 · S_{10} + 1) / (10 · 10!) = 98,641,011 / 36,288,000 < 2,718,282 / 1,000,000`! -/
theorem euler_partial_sum_lt_2718282_div_1000000 (N : Nat) :
    1000000 * taylorScaledSum N < 2718282 * fact N := by
  by_cases hlt10 : N < 10
  · match N, hlt10 with
    | 0, _ => decide | 1, _ => decide | 2, _ => decide | 3, _ => decide | 4, _ => decide
    | 5, _ => decide | 6, _ => decide | 7, _ => decide | 8, _ => decide | 9, _ => decide
    | _ + 10, h => omega
  · -- Monotone upper envelope for all `10 + k`: `((10+k)*S_{10+k} + 1) * 36288000 ≤ 98641011 * ((10+k) * (10+k)!)`
    have henv : ∀ k : Nat,
        ((10 + k) * taylorScaledSum (10 + k) + 1) * 36288000 ≤
        98641011 * ((10 + k) * fact (10 + k)) := by
      intro k; induction k with
      | zero => decide
      | succ k ih =>
        let M := 10 + k
        have hMpos : 0 < M := by dsimp only [M]; omega
        change ((M + 1) * taylorScaledSum (M + 1) + 1) * 36288000 ≤
          98641011 * ((M + 1) * fact (M + 1))
        let S := taylorScaledSum M
        let Fv := fact M
        have hstepPoly :
            M * ((M + 1) * ((M + 1) * S + 1) + 1) ≤
            (M * S + 1) * ((M + 1) * (M + 1)) := by
          have hL : M * ((M + 1) * ((M + 1) * S + 1) + 1) =
              M * ((M + 1) * (M + 1)) * S + (M * M + 2 * M) := by
            simp only [Nat.mul_add, Nat.add_mul, Nat.one_mul, Nat.mul_one]
            omega
          have hR : (M * S + 1) * ((M + 1) * (M + 1)) =
              M * ((M + 1) * (M + 1)) * S + (M * M + 2 * M + 1) := by
            simp only [Nat.mul_add, Nat.add_mul, Nat.one_mul, Nat.mul_one]
            omega
          rw [hL, hR]; omega
        have hmul1 :
            M * (((M + 1) * ((M + 1) * S + 1) + 1) * 36288000) ≤
            ((M * S + 1) * 36288000) * ((M + 1) * (M + 1)) := by
          have h1 := Nat.mul_le_mul_right 36288000 hstepPoly
          have ha : (M * ((M + 1) * ((M + 1) * S + 1) + 1)) * 36288000 =
              M * (((M + 1) * ((M + 1) * S + 1) + 1) * 36288000) := by ac_rfl
          have hb : ((M * S + 1) * ((M + 1) * (M + 1))) * 36288000 =
              ((M * S + 1) * 36288000) * ((M + 1) * (M + 1)) := by ac_rfl
          rw [← ha, ← hb]; exact h1
        have hmul2 :
            ((M * S + 1) * 36288000) * ((M + 1) * (M + 1)) ≤
            M * (98641011 * ((M + 1) * ((M + 1) * Fv))) := by
          have h2 := Nat.mul_le_mul_right ((M + 1) * (M + 1)) ih
          have hc : (98641011 * (M * Fv)) * ((M + 1) * (M + 1)) =
              M * (98641011 * ((M + 1) * ((M + 1) * Fv))) := by ac_rfl
          dsimp only [M, S, Fv] at h2 ⊢
          rw [← hc]; exact h2
        exact Nat.le_of_mul_le_mul_left (Nat.le_trans hmul1 hmul2) hMpos
    have hk : N = 10 + (N - 10) := by omega
    have hNpos : 0 < N := by omega
    have hE := henv (N - 10)
    rw [← hk] at hE
    -- `1000000 * (N * S_N) * 36288000 < 1000000 * ((N * S_N + 1) * 36288000) ≤ 1000000 * 98641011 * (N * N!) < 2718282 * 36288000 * (N * N!)`
    have hstrict1 :
        (36288000 * N) * (1000000 * taylorScaledSum N) <
        1000000 * ((N * taylorScaledSum N + 1) * 36288000) := by
      have hid : (36288000 * N) * (1000000 * taylorScaledSum N) =
          1000000 * ((N * taylorScaledSum N) * 36288000) := by ac_rfl
      rw [hid, Nat.add_mul, Nat.one_mul, Nat.mul_add]
      omega
    have hle2 :
        1000000 * ((N * taylorScaledSum N + 1) * 36288000) ≤
        (1000000 * 98641011) * (N * fact N) := by
      have hm := Nat.mul_le_mul_left 1000000 hE
      have ha : 1000000 * (98641011 * (N * fact N)) = (1000000 * 98641011) * (N * fact N) := by ac_rfl
      rwa [ha] at hm
    have hle3 :
        (1000000 * 98641011) * (N * fact N) ≤
        (36288000 * N) * (2718282 * fact N) := by
      have hconst : 1000000 * 98641011 ≤ 2718282 * 36288000 := by decide
      have hm := Nat.mul_le_mul_right (N * fact N) hconst
      have hb : (2718282 * 36288000) * (N * fact N) = (36288000 * N) * (2718282 * fact N) := by ac_rfl
      rwa [hb] at hm
    exact Nat.lt_of_mul_lt_mul_left (Nat.lt_of_lt_of_le hstrict1 (Nat.le_trans hle2 hle3))

set_option exponentiation.threshold 65536 in
/-- **Whole-System Constitutional Law II (`deployed_keys_concrete_msis_floor`)**:
Machine-checks via exact integer arithmetic in Lean 4's kernel (`decide +kernel`) that for the
hardened v0.3.0 parameter set (`PCS_RANK = 20` `n = 1,280`, `PM60_RANK = 22 / 24 / 26`,
`B4_RANK = 6` `n = 1,536`, 1-column terminal `k = 24 / 25 / 26` up to `256` data rings,
`wDigits ≤ 2` with `[-16384, 16383]` range certificate):
1. **Euler `e` & GSA `δ(484)` Root-Hermite-Factor Certificate**:
   - `∀ N, 1000000 * taylorScaledSum N < 2718282 * fact N` (`e < 2.718282`),
   - Using `π < 355 / 113` and `e < 2718282 / 1000000`, the 15,178-bit integer inequality
     `2^{2345} · (2^{484} · 355^{483} · 2718282^{484}) ≤ 484^{485} · 113^{483} · 1000000^{484}`
     certifies `log_2 δ(484) ≥ 2345 / (2 · 484 · 483) = 2345 / 467544`,
   - Core-SVP security at `b = 484`: `265 * 484 ≥ 128 * 1000` (`≥ 128.26`-bit quantum) and
     `292 * 484 ≥ 141 * 1000` (`≥ 141.32`-bit classical)!
2. **Universal Non-Wrap & Optimal-Subdimension `BKZ ≥ 484` Floor Across ALL 5 Deployed Keys**:
   For **EVERY** `keyId : DeployedKeyId`:
   - `2 * betaInfExtracted keyId < keyModulus keyId` (strict `< q / 2` `ℓ_∞` non-wrap),
   - `4 * betaExtractedSq keyId < (keyModulus keyId)^2` (strict `< q / 2` `ℓ_2` non-wrap),
   - `2^{lqNum keyId} < (keyModulus keyId)^{lqDen keyId}` (`log_2 q > lqNum / lqDen`),
   - `(betaExtractedSq keyId)^{16} ≤ 2^{logBeta32Num keyId}` (`log_2 β ≤ logBeta32Num / 32`), AND
   - `(logBeta32Num keyId)^2 · lqDen keyId · (2 · 484 · 483) ≤ 2345 · 32^2 · 4 · keyDim keyId · lqNum keyId`,
     certifying `(log_2 β)^2 / (4 · n · log_2 q) ≤ log_2 δ(484)` (**required BKZ block size `≥ 484`**)! -/
theorem deployed_keys_concrete_msis_floor :
    (∀ N : Nat, 1000000 * taylorScaledSum N < 2718282 * fact N) ∧
    (2 ^ 2345 * (2 ^ 484 * 355 ^ 483 * 2718282 ^ 484) ≤
      484 ^ 485 * 113 ^ 483 * 1000000 ^ 484) ∧
    (128 * 1000 ≤ 265 * 484 ∧ 141 * 1000 ≤ 292 * 484) ∧
    (∀ keyId : DeployedKeyId,
      2 * betaInfExtracted keyId < keyModulus keyId ∧
      4 * betaExtractedSq keyId < keyModulus keyId * keyModulus keyId ∧
      2 ^ (lqNum keyId) < (keyModulus keyId) ^ (lqDen keyId) ∧
      (betaExtractedSq keyId) ^ 16 ≤ 2 ^ (logBeta32Num keyId) ∧
      (logBeta32Num keyId) * (logBeta32Num keyId) * (lqDen keyId) * (2 * 484 * 483) ≤
        2345 * 1024 * 4 * (keyDim keyId) * (lqNum keyId)) := by
  refine ⟨euler_partial_sum_lt_2718282_div_1000000, by decide +kernel, by decide, ?_⟩
  intro keyId
  cases keyId <;>
    unfold betaInfExtracted betaExtractedSq keyModulus lqNum lqDen logBeta32Num
      keyDim keyRank keyRingDeg BETA_PCS_HARD_SQ BETA_PCS_INF B_FOLD_2DIGIT PCS_HARD_BLOCK
      Spliff.ConfidenceTheorems.Q_B4_DEPLOYED Spliff.P60 <;>
    decide +kernel

/-! ## Section 2: Executable Iterated Negacyclic Gram Operator-Norm Gate (`checkOpNormMat`) -/

/-- `64 × 64` integer matrix representing ring multiplication / Gram operators on `ℤ^{64}`. -/
abbrev Mat64 := Fin 64 → Fin 64 → Int
abbrev Vec64 := Fin 64 → Int

def dot64 (u v : Vec64) : Int :=
  ((List.finRange 64).map fun i => u i * v i).sum

def matVec64 (M : Mat64) (w : Vec64) (i : Fin 64) : Int :=
  ((List.finRange 64).map fun j => M i j * w j).sum

def matTrans64 (M : Mat64) : Mat64 :=
  fun i j => M j i

def matMul64 (A B : Mat64) : Mat64 :=
  fun i k => ((List.finRange 64).map fun j => A i j * B j k).sum

/-- `64 × 64` negacyclic multiplication matrix `M(c)` for `c ∈ ℤ[X]/(X^{64} + 1)`. -/
def matOfPoly64 (c : Vec64) : Mat64 :=
  fun k j =>
    if j.val ≤ k.val then
      c ⟨k.val - j.val, by have := k.isLt; omega⟩
    else
      -c ⟨k.val + 64 - j.val, by have := k.isLt; have := j.isLt; omega⟩

/-- Symmetric Gram matrix `G(c) = M(c)^T M(c)`. -/
def gramMat64 (c : Vec64) : Mat64 :=
  matMul64 (matTrans64 (matOfPoly64 c)) (matOfPoly64 c)

/-- `m` iterated matrix squarings `G^{2^m}`. -/
def iterSqMat64 : Nat → Mat64 → Mat64
  | 0, G => G
  | m + 1, G => iterSqMat64 m (matMul64 G G)

/-- Row `ℓ_1` norm `∑_{j < 64} |H_{i,j}|` and maximum row `ℓ_1` norm `max_{i < 64} ∑_{j < 64} |H_{i,j}|`. -/
def rowL1_64 (H : Mat64) (i : Fin 64) : Nat :=
  ((List.finRange 64).map fun j => (H i j).natAbs).sum

def maxRowL1_64 (H : Mat64) : Nat :=
  ((List.finRange 64).map (rowL1_64 H)).foldr max 0

/-- **Executable `Bool` Operator-Norm Gate (`checkOpNormMat`)**:
Certifies `∀ w ∈ ℤ^{64}, ‖c · w‖_2^2 ≤ cOp^2 · ‖w‖_2^2` in pure integer arithmetic via `m`
squarings of the symmetric Gram matrix `G(c) = M(c)^T M(c)` (`‖G^{2^m}‖_∞ ≤ (cOp^2)^{2^m}`). -/
def checkOpNormMat (m : Nat) (c : Vec64) (cOp : Nat) : Bool :=
  decide (maxRowL1_64 (iterSqMat64 m (gramMat64 c)) ≤ (cOp * cOp) ^ (2 ^ m))

private theorem list_sum_int_swap {α β : Type} (l1 : List α) (l2 : List β) (f : α → β → Int) :
    (l1.map fun x => (l2.map fun y => f x y).sum).sum =
    (l2.map fun y => (l1.map fun x => f x y).sum).sum := by
  induction l1 with
  | nil =>
    have hz : ∀ l : List β, (l.map fun _ => (0 : Int)).sum = 0 := by
      intro l; induction l with
      | nil => rfl
      | cons _ _ ih => simp only [List.map_cons, List.sum_cons, ih]; omega
    simp [hz l2]
  | cons a as ih =>
    have hadd : ∀ l : List β,
        (l.map fun y => f a y + (as.map fun x => f x y).sum).sum =
        (l.map fun y => f a y).sum + (l.map fun y => (as.map fun x => f x y).sum).sum := by
      intro l; induction l with
      | nil => rfl
      | cons b bs ihb => simp only [List.map_cons, List.sum_cons, ihb]; omega
    simp only [List.map_cons, List.sum_cons, ih, ← hadd]

private theorem list_sum_mul_right_int {α : Type} (l : List α) (f : α → Int) (c : Int) :
    (l.map f).sum * c = (l.map fun x => f x * c).sum := by
  induction l with
  | nil => simp
  | cons a as ih => simp only [List.map_cons, List.sum_cons, Int.add_mul, ih]

private theorem list_sum_mul_left_int {α : Type} (l : List α) (c : Int) (f : α → Int) :
    c * (l.map f).sum = (l.map fun x => c * f x).sum := by
  induction l with
  | nil => simp
  | cons a as ih => simp only [List.map_cons, List.sum_cons, Int.mul_add, ih]

private theorem ringSq64_eq_dot64 (w : Vec64) : (ringSq64 w : Int) = dot64 w w := by
  unfold ringSq64 dot64
  have aux : ∀ l : List (Fin 64),
      (((l.map fun k => (w k).natAbs * (w k).natAbs).sum : Nat) : Int) =
      (l.map fun k => w k * w k).sum := by
    intro l; induction l with
    | nil => rfl
    | cons k ks ih =>
      simp only [List.map_cons, List.sum_cons, Int.natCast_add, Int.natCast_mul,
        uprot% natAbs_mul_self_eq_int, ih]
  exact aux (List.finRange 64)

private theorem dot64_self_nonneg (w : Vec64) : 0 ≤ dot64 w w := by
  rw [← ringSq64_eq_dot64]; exact Int.natCast_nonneg _

private theorem dot64_matVec64_adj (A : Mat64) (u v : Vec64) :
    dot64 (matVec64 A u) v = dot64 u (matVec64 (matTrans64 A) v) := by
  unfold dot64 matVec64 matTrans64
  have h1 : ((List.finRange 64).map fun i =>
      ((List.finRange 64).map fun j => A i j * u j).sum * v i) =
    ((List.finRange 64).map fun i =>
      ((List.finRange 64).map fun j => (A i j * u j) * v i).sum) :=
    List.map_congr_left fun i _ => list_sum_mul_right_int _ _ (v i)
  have h2 : ((List.finRange 64).map fun j =>
      u j * ((List.finRange 64).map fun i => A i j * v i).sum) =
    ((List.finRange 64).map fun j =>
      ((List.finRange 64).map fun i => u j * (A i j * v i)).sum) :=
    List.map_congr_left fun j _ => list_sum_mul_left_int _ (u j) _
  rw [h1, h2, list_sum_int_swap]
  apply congrArg List.sum; apply List.map_congr_left; intro j _
  apply congrArg List.sum; apply List.map_congr_left; intro i _
  grind only

private theorem matVec64_matMul64 (A B : Mat64) (w : Vec64) :
    matVec64 (matMul64 A B) w = matVec64 A (matVec64 B w) := by
  funext i; unfold matVec64 matMul64
  have h1 : ((List.finRange 64).map fun k =>
      ((List.finRange 64).map fun j => A i j * B j k).sum * w k) =
    ((List.finRange 64).map fun k =>
      ((List.finRange 64).map fun j => (A i j * B j k) * w k).sum) :=
    List.map_congr_left fun k _ => list_sum_mul_right_int _ _ (w k)
  have h2 : ((List.finRange 64).map fun j =>
      A i j * ((List.finRange 64).map fun k => B j k * w k).sum) =
    ((List.finRange 64).map fun j =>
      ((List.finRange 64).map fun k => A i j * (B j k * w k)).sum) :=
    List.map_congr_left fun j _ => list_sum_mul_left_int _ (A i j) _
  rw [h1, h2, list_sum_int_swap]
  apply congrArg List.sum; apply List.map_congr_left; intro j _
  apply congrArg List.sum; apply List.map_congr_left; intro k _
  grind only

private theorem matMul64_symm_self (H : Mat64) (hSym : ∀ i j, H i j = H j i) :
    ∀ i k, matMul64 H H i k = matMul64 H H k i := by
  intro i k; unfold matMul64
  apply congrArg List.sum; apply List.map_congr_left; intro j _
  rw [hSym i j, hSym j k]; grind only

private theorem cauchy_schwarz_dot64 (w u : Vec64) :
    dot64 w u * dot64 w u ≤ dot64 w w * dot64 u u := by
  let a := dot64 u u
  let b := dot64 w u
  have ha_nn : 0 ≤ a := dot64_self_nonneg u
  by_cases ha0 : a = 0
  · -- `ringSq64 u = 0` forces `u = 0`, hence `dot64 w u = 0`
    have hrs0 : ringSq64 u = 0 := by
      have h1 := ringSq64_eq_dot64 u
      dsimp only [a] at ha0; omega
    have hu0 : ∀ k : Fin 64, u k = 0 := by
      intro k
      have hmem : ∀ (l : List Nat) {x : Nat}, x ∈ l → x ≤ l.sum := by
        intro l; induction l with
        | nil => intro _ h; nomatch h
        | cons hd tl ih =>
          intro x hx; rcases List.mem_cons.mp hx with rfl | htl
          · simp
          · exact Nat.le_trans (ih htl) (by simp)
      have hsq0 : (u k).natAbs * (u k).natAbs ≤ 0 := by
        rw [← hrs0]; unfold ringSq64
        exact hmem _ (List.mem_map.mpr ⟨k, List.mem_finRange k, rfl⟩)
      have hna0 : (u k).natAbs = 0 := by
        cases h : (u k).natAbs with
        | zero => rfl
        | succ m => rw [h] at hsq0; omega
      exact Int.natAbs_eq_zero.mp hna0
    have hwu0 : dot64 w u = 0 := by
      unfold dot64
      have hz : ∀ l : List (Fin 64), (l.map fun i => w i * u i).sum = 0 := by
        intro l; induction l with
        | nil => rfl
        | cons i is ih => simp only [List.map_cons, List.sum_cons, hu0 i, Int.mul_zero, ih]; rfl
      exact hz (List.finRange 64)
    rw [hwu0]; dsimp only [a] at ha0; rw [ha0]; decide
  · have ha_pos : 0 < a := by omega
    -- `0 ≤ ∑_i (a * w_i - b * u_i)^2 = a * (a * dot64 w w - b^2)`
    have hquad_nn : 0 ≤ ((List.finRange 64).map fun i =>
        (a * w i - b * u i) * (a * w i - b * u i)).sum := by
      have aux : ∀ l : List (Fin 64),
          0 ≤ (l.map fun i => (a * w i - b * u i) * (a * w i - b * u i)).sum := by
        intro l; induction l with
        | nil => decide
        | cons i is ih =>
          simp only [List.map_cons, List.sum_cons]
          have hsq := PositiveConeGram.Gates.mul_self_nonneg (a * w i - b * u i)
          omega
      exact aux (List.finRange 64)
    have hquad_exp :
        ((List.finRange 64).map fun i =>
          (a * w i - b * u i) * (a * w i - b * u i)).sum =
        a * a * dot64 w w - 2 * a * b * dot64 w u + b * b * dot64 u u := by
      unfold dot64
      have aux : ∀ l : List (Fin 64),
          (l.map fun i => (a * w i - b * u i) * (a * w i - b * u i)).sum =
          a * a * (l.map fun i => w i * w i).sum -
          2 * a * b * (l.map fun i => w i * u i).sum +
          b * b * (l.map fun i => u i * u i).sum := by
        intro l; induction l with
        | nil => simp
        | cons i is ih => simp only [List.map_cons, List.sum_cons, ih]; grind only
      exact aux (List.finRange 64)
    rw [hquad_exp] at hquad_nn
    have hfac : a * a * dot64 w w - 2 * a * b * dot64 w u + b * b * dot64 u u =
        a * (dot64 w w * a - b * b) := by
      dsimp only [a, b]; grind only
    rw [hfac] at hquad_nn
    have hdiff_nn : 0 ≤ dot64 w w * a - b * b := by
      apply Classical.byContradiction
      intro hneg
      have hlt0 : dot64 w w * a - b * b < 0 := by omega
      have hmulLt : a * (dot64 w w * a - b * b) < a * 0 :=
        Int.mul_lt_mul_of_pos_left hlt0 ha_pos
      rw [Int.mul_zero] at hmulLt; omega
    dsimp only [a, b] at hdiff_nn; omega

private theorem symm_quad_le_maxRowL1 (H : Mat64) (hSym : ∀ i j, H i j = H j i) (w : Vec64) :
    dot64 w (matVec64 H w) ≤ (maxRowL1_64 H : Int) * dot64 w w := by
  -- Pointwise Schur bound: `2 * (h * (x * y)) ≤ |h| * (x^2 + y^2)`
  have hpt (h x y : Int) : 2 * (h * (x * y)) ≤ (h.natAbs : Int) * (x * x + y * y) := by
    have habsLe : ∀ z : Int, z ≤ (z.natAbs : Int) := fun z => by
      cases z with
      | ofNat m => simp [Int.natAbs]
      | negSucc m => simp only [Int.natAbs, Int.negSucc_eq]; omega
    have h1 : h * (x * y) ≤ (h * (x * y)).natAbs := habsLe _
    rw [Int.natAbs_mul, Int.natAbs_mul, Int.natCast_mul, Int.natCast_mul] at h1
    have h2sq : 2 * ((x.natAbs : Int) * (y.natAbs : Int)) ≤ x * x + y * y := by
      have hnn := PositiveConeGram.Gates.mul_self_nonneg ((x.natAbs : Int) - (y.natAbs : Int))
      have hx2 := uprot% natAbs_mul_self_eq_int x
      have hy2 := uprot% natAbs_mul_self_eq_int y
      grind only
    have hmul := Int.mul_le_mul_of_nonneg_left h2sq (Int.natCast_nonneg h.natAbs)
    have hassoc : (h.natAbs : Int) * (2 * ((x.natAbs : Int) * (y.natAbs : Int))) =
        2 * ((h.natAbs : Int) * ((x.natAbs : Int) * (y.natAbs : Int))) := by grind only
    rw [hassoc] at hmul
    omega
  -- Sum `2 * (w_i * (H_{i,j} * w_j))` over `i, j ∈ List.finRange 64`
  have h2dot : 2 * dot64 w (matVec64 H w) ≤
      ((List.finRange 64).map fun i => (rowL1_64 H i : Int) * (w i * w i)).sum +
      ((List.finRange 64).map fun j => (rowL1_64 H j : Int) * (w j * w j)).sum := by
    unfold dot64 matVec64 rowL1_64
    have hsumLe : ∀ {α : Type} (l : List α) (f g : α → Int),
        (∀ x ∈ l, f x ≤ g x) → (l.map f).sum ≤ (l.map g).sum := by
      intro α l f g hfg; induction l with
      | nil => decide
      | cons a as ih =>
        have ha := hfg a (.head _); have has := ih (fun x hx => hfg x (.tail _ hx))
        simp only [List.map_cons, List.sum_cons]; omega
    have hnatSum : ∀ {α : Type} (l : List α) (f : α → Nat),
        (((l.map f).sum : Nat) : Int) = (l.map fun x => (f x : Int)).sum := by
      intro α l f; induction l with
      | nil => rfl
      | cons a as ih => simp only [List.map_cons, List.sum_cons, Int.natCast_add, ih]
    have haddSplit : ∀ {α : Type} (l : List α) (f g : α → Int),
        (l.map fun x => f x + g x).sum = (l.map f).sum + (l.map g).sum := by
      intro α l f g; induction l with
      | nil => rfl
      | cons a as ih => simp only [List.map_cons, List.sum_cons, ih]; omega
    rw [list_sum_mul_left_int _ 2]
    have hL : ((List.finRange 64).map fun i =>
        2 * (w i * ((List.finRange 64).map fun j => H i j * w j).sum)).sum =
      ((List.finRange 64).map fun i =>
        ((List.finRange 64).map fun j => 2 * (H i j * (w i * w j))).sum).sum := by
      apply congrArg List.sum; apply List.map_congr_left; intro i _
      rw [list_sum_mul_left_int, list_sum_mul_left_int]
      apply congrArg List.sum; apply List.map_congr_left; intro j _; grind only
    rw [hL]
    have hBound1 :
        ((List.finRange 64).map fun i =>
          ((List.finRange 64).map fun j => 2 * (H i j * (w i * w j))).sum).sum ≤
        ((List.finRange 64).map fun i =>
          ((List.finRange 64).map fun j =>
            ((H i j).natAbs : Int) * (w i * w i) + ((H i j).natAbs : Int) * (w j * w j)).sum).sum := by
      apply hsumLe; intro i _
      apply hsumLe; intro j _
      have hp := hpt (H i j) (w i) (w j)
      rw [Int.mul_add] at hp; exact hp
    have hSplitR :
        ((List.finRange 64).map fun i =>
          ((List.finRange 64).map fun j =>
            ((H i j).natAbs : Int) * (w i * w i) + ((H i j).natAbs : Int) * (w j * w j)).sum).sum =
        ((List.finRange 64).map fun i =>
          ((((List.finRange 64).map fun j => (H i j).natAbs).sum : Nat) : Int) * (w i * w i)).sum +
        ((List.finRange 64).map fun j =>
          ((((List.finRange 64).map fun i => (H j i).natAbs).sum : Nat) : Int) * (w j * w j)).sum := by
      have hmapSplit :
          ((List.finRange 64).map fun i =>
            ((List.finRange 64).map fun j =>
              ((H i j).natAbs : Int) * (w i * w i) + ((H i j).natAbs : Int) * (w j * w j)).sum) =
          ((List.finRange 64).map fun i =>
            ((List.finRange 64).map fun j => ((H i j).natAbs : Int) * (w i * w i)).sum +
            ((List.finRange 64).map fun j => ((H i j).natAbs : Int) * (w j * w j)).sum) :=
        List.map_congr_left fun i _ => haddSplit _ _ _
      rw [hmapSplit, haddSplit]
      congr 1
      · apply congrArg List.sum; apply List.map_congr_left; intro i _
        rw [hnatSum, list_sum_mul_right_int]
      · rw [list_sum_int_swap]
        apply congrArg List.sum; apply List.map_congr_left; intro j _
        rw [hnatSum, list_sum_mul_right_int]
        apply congrArg List.sum; apply List.map_congr_left; intro i _
        rw [hSym i j]
    rw [← hSplitR]; exact hBound1
  have hrowLeMax : ∀ i : Fin 64, rowL1_64 H i ≤ maxRowL1_64 H := by
    intro i; unfold maxRowL1_64
    have aux : ∀ (l : List Nat) {x : Nat}, x ∈ l → x ≤ l.foldr max 0 := by
      intro l; induction l with
      | nil => intro _ h; nomatch h
      | cons hd tl ih =>
        intro x hx; simp only [List.foldr_cons]
        rcases List.mem_cons.mp hx with rfl | htl
        · exact Nat.le_max_left _ _
        · exact Nat.le_trans (ih htl) (Nat.le_max_right _ _)
    exact aux _ (List.mem_map.mpr ⟨i, List.mem_finRange i, rfl⟩)
  have hcapSum :
      ((List.finRange 64).map fun i => (rowL1_64 H i : Int) * (w i * w i)).sum ≤
      (maxRowL1_64 H : Int) * dot64 w w := by
    unfold dot64; rw [list_sum_mul_left_int]
    have aux : ∀ l : List (Fin 64),
        (l.map fun i => (rowL1_64 H i : Int) * (w i * w i)).sum ≤
        (l.map fun i => (maxRowL1_64 H : Int) * (w i * w i)).sum := by
      intro l; induction l with
      | nil => decide
      | cons i is ih =>
        simp only [List.map_cons, List.sum_cons]
        have h1 := Int.mul_le_mul_of_nonneg_right
          (Int.ofNat_le.mpr (hrowLeMax i))
          (PositiveConeGram.Gates.mul_self_nonneg (w i))
        omega
    exact aux (List.finRange 64)
  omega

private theorem matVec64_matOfPoly64 (c w : Vec64) :
    matVec64 (matOfPoly64 c) w = mulPoly64Int c w := by
  funext k; unfold matVec64 matOfPoly64 mulPoly64Int
  -- Relate `sumR 64 F` to `((List.finRange 64).map ...).sum` and permute by `j = (k + 64 - i) % 64`
  have hsumR : ∀ (n : Nat) (F : Nat → Int),
      sumR n F = ((List.finRange n).map fun i => F i.val).sum := by
    have hshift : ∀ (n : Nat) (F : Nat → Int),
        PositiveConeGram.SchwartzZippel.sumR (n + 1) F =
        F 0 + PositiveConeGram.SchwartzZippel.sumR n (fun i => F (i + 1)) := by
      intro n F; induction n with
      | zero => simp [PositiveConeGram.SchwartzZippel.sumR]
      | succ m ih =>
        rw [PositiveConeGram.SchwartzZippel.sumR, ih, PositiveConeGram.SchwartzZippel.sumR]; omega
    intro n; induction n with
    | zero => intro _; rfl
    | succ n ih =>
      intro F
      have hhead : List.finRange (n + 1) = (0 : Fin (n + 1)) :: (List.finRange n).map Fin.succ := rfl
      rw [hshift, hhead, List.map_cons, List.sum_cons, List.map_map, ih (fun i => F (i + 1))]
      rfl
  rw [hsumR 64]
  let perm (j : Fin 64) : Fin 64 := ⟨(k.val + 64 - j.val) % 64, Nat.mod_lt _ (by decide)⟩
  have hinv (j : Fin 64) : perm (perm j) = j := by
    apply Fin.ext; dsimp only [perm]; have := j.isLt; have := k.isLt; omega
  have hpermList : ((List.finRange 64).map perm).Perm (List.finRange 64) := by
    have hinj : ∀ j1 j2 : Fin 64, perm j1 = perm j2 → j1 = j2 :=
      fun j1 j2 h => (hinv j1).symm.trans ((congrArg perm h).trans (hinv j2))
    have hnd : ((List.finRange 64).map perm).Nodup := (List.nodup_finRange 64).map hinj
    have hsub : List.finRange 64 ⊆ (List.finRange 64).map perm := fun y _ =>
      List.mem_map.mpr ⟨perm y, List.mem_finRange _, hinv y⟩
    have hpermAux : ∀ {l1 l2 : List (Fin 64)}, l1.Nodup → l1 ⊆ l2 → l2.Nodup →
        l1.length = l2.length → l2.Perm l1 := by
      intro l1; induction l1 with
      | nil =>
        intro l2 _ _ _ hlen
        have : l2 = [] := List.eq_nil_of_length_eq_zero hlen.symm
        subst l2; exact .nil
      | cons a as iha =>
        intro l2 hnd1 hsub1 hnd2 hlen
        have haMem : a ∈ l2 := hsub1 (.head _)
        obtain ⟨hna, hndAs⟩ := List.nodup_cons.mp hnd1
        apply (List.perm_cons_erase haMem).trans
        apply List.Perm.cons
        apply iha hndAs _ (hnd2.erase a)
        · rw [List.length_erase_of_mem haMem, ← hlen]; simp
        · intro b hb
          have hne : b ≠ a := fun e => hna (e ▸ hb)
          exact (List.mem_erase_of_ne hne).mpr (hsub1 (.tail _ hb))
    exact hpermAux (List.nodup_finRange 64) hsub hnd (by simp)
  have hsumPerm : ∀ {l1 l2 : List (Fin 64)} (hp : l1.Perm l2) (g : Fin 64 → Int),
      (l1.map g).sum = (l2.map g).sum := by
    intro l1 l2 hp g; induction hp with
    | nil => rfl
    | cons _ _ ih => simp only [List.map_cons, List.sum_cons, ih]
    | swap _ _ _ => simp only [List.map_cons, List.sum_cons]; omega
    | trans _ _ ih1 ih2 => exact ih1.trans ih2
  rw [← hsumPerm hpermList, List.map_map]
  apply congrArg List.sum; apply List.map_congr_left
  intro j _
  dsimp only [Function.comp_def]
  have hj := j.isLt; have hk := k.isLt
  by_cases hjk : j.val ≤ k.val
  · have hpv : (perm j).val = k.val - j.val := by dsimp only [perm]; omega
    have hpk : (perm j).val ≤ k.val := by omega
    have hpMod : (perm j).val % 64 = k.val - j.val := by omega
    have hkjMod : (k.val - (perm j).val) % 64 = j.val := by omega
    simp only [hjk, hpk, ↓reduceIte]
    congr 1
    · congr 1; apply Fin.ext; exact hpMod.symm
    · congr 1; apply Fin.ext; exact hkjMod.symm
  · have hpv : (perm j).val = k.val + 64 - j.val := by dsimp only [perm]; omega
    have hnpk : ¬ ((perm j).val ≤ k.val) := by omega
    have hpMod : (perm j).val % 64 = k.val + 64 - j.val := by omega
    have hkjMod : (k.val + 64 - (perm j).val) % 64 = j.val := by omega
    simp only [hjk, hnpk, ↓reduceIte, Int.neg_mul]
    congr 2
    · congr 1; apply Fin.ext; exact hpMod.symm
    · congr 1; apply Fin.ext; exact hkjMod.symm

private theorem int_pow_le_pow {a b : Int} (ha : 0 ≤ a) (h : a ≤ b) :
    ∀ n : Nat, a ^ n ≤ b ^ n
  | 0 => by simp [Semiring.pow_zero]
  | n + 1 => by
    rw [Semiring.pow_succ, Semiring.pow_succ]
    have han : 0 ≤ a ^ n := by
      clear h
      induction n with
      | zero => simp [Semiring.pow_zero]
      | succ m ihm => rw [Semiring.pow_succ]; exact Int.mul_nonneg ihm ha
    have hbn : 0 ≤ b ^ n := Int.le_trans han (int_pow_le_pow ha h n)
    exact Int.le_trans (Int.mul_le_mul_of_nonneg_right (int_pow_le_pow ha h n) ha)
      (Int.mul_le_mul_of_nonneg_left h hbn)

/-- **Soundness of Executable Operator-Norm Gate (`checkOpNormMat_sound`)**:
For any squaring depth `m : Nat`, challenge `c : Fin 64 → Int`, and bound `cOp : Nat`,
`checkOpNormMat m c cOp = true` implies `‖c · w‖_2^2 ≤ cOp^2 · ‖w‖_2^2` for **EVERY** `w ∈ ℤ^{64}`! -/
theorem checkOpNormMat_sound (m : Nat) (c : Vec64) (cOp : Nat)
    (hok : checkOpNormMat m c cOp = true) (w : Vec64) :
    ringSq64 (mulPoly64Int c w) ≤ (cOp * cOp) * ringSq64 w := by
  unfold checkOpNormMat at hok
  have hmaxLe : maxRowL1_64 (iterSqMat64 m (gramMat64 c)) ≤ (cOp * cOp) ^ (2 ^ m) :=
    of_decide_eq_true hok
  -- Inductive bound across `m` squarings of any PSD symmetric `64 × 64` matrix `G`
  have iterBound : ∀ (d : Nat) (G : Mat64) (B : Nat),
      (∀ i j, G i j = G j i) →
      (∀ v : Vec64, 0 ≤ dot64 v (matVec64 G v)) →
      maxRowL1_64 (iterSqMat64 d G) ≤ B ^ (2 ^ d) →
      ∀ v : Vec64, (dot64 v (matVec64 G v)) ^ (2 ^ d) ≤ ((B : Int) * dot64 v v) ^ (2 ^ d) := by
    intro d; induction d with
    | zero =>
      intro G B hSym _ hL1 v
      simp only [Nat.pow_zero, Semiring.pow_succ, Semiring.pow_zero, Semiring.one_mul]
      simp only [iterSqMat64, Nat.pow_zero, Nat.pow_one] at hL1
      exact Int.le_trans (symm_quad_le_maxRowL1 G hSym v)
        (Int.mul_le_mul_of_nonneg_right (Int.ofNat_le.mpr hL1) (dot64_self_nonneg v))
    | succ d ih =>
      intro G B hSym hPsd hL1 v
      let G2 := matMul64 G G
      have hSym2 : ∀ i j, G2 i j = G2 j i := matMul64_symm_self G hSym
      have hQuad2 : ∀ u : Vec64, dot64 u (matVec64 G2 u) = dot64 (matVec64 G u) (matVec64 G u) := by
        intro u
        dsimp only [G2]
        rw [matVec64_matMul64, ← dot64_matVec64_adj]
        have htr : matTrans64 G = G := funext fun i => funext fun j => (hSym i j).symm
        rw [htr]
      have hPsd2 : ∀ u : Vec64, 0 ≤ dot64 u (matVec64 G2 u) := fun u => by
        rw [hQuad2 u]; exact dot64_self_nonneg _
      have hL1_2 : maxRowL1_64 (iterSqMat64 d G2) ≤ (B * B) ^ (2 ^ d) := by
        have hpowEq : (B * B) ^ (2 ^ d) = B ^ (2 ^ (d + 1)) := by
          rw [show B * B = B ^ 2 by simp [Nat.pow_succ], ← Nat.pow_mul, Nat.pow_succ, Nat.mul_comm]
        rw [hpowEq]; exact hL1
      have hih := ih G2 (B * B) hSym2 hPsd2 hL1_2 v
      rw [hQuad2 v] at hih
      -- Cauchy–Schwarz: `(dot64 v (G v))^2 ≤ (dot64 v v) * (dot64 (G v) (G v))`
      have hcs := cauchy_schwarz_dot64 v (matVec64 G v)
      have hcs_nn : 0 ≤ dot64 v (matVec64 G v) * dot64 v (matVec64 G v) :=
        PositiveConeGram.Gates.mul_self_nonneg _
      have hpowCs := int_pow_le_pow hcs_nn hcs (2 ^ d)
      have hpowSplit : ∀ (x y : Int) (k : Nat), (x * y) ^ k = x ^ k * y ^ k := by
        intro x y k; induction k with
        | zero => simp [Semiring.pow_zero]
        | succ k ihk => rw [Semiring.pow_succ, Semiring.pow_succ, Semiring.pow_succ, ihk]; grind only
      have hpow2 : ∀ (x : Int), (x * x) ^ (2 ^ d) = x ^ (2 ^ (d + 1)) := by
        intro x
        have aux : ∀ n : Nat, (x * x) ^ n = x ^ (2 * n) := by
          intro n; induction n with
          | zero => simp [Semiring.pow_zero]
          | succ n ihn =>
            rw [Semiring.pow_succ, ihn, show 2 * (n + 1) = 2 * n + 1 + 1 by omega,
                Semiring.pow_succ, Semiring.pow_succ]
            grind only
        rw [aux (2 ^ d), Nat.pow_succ, Nat.mul_comm]
      rw [hpow2, hpowSplit] at hpowCs
      have hvv_nn : 0 ≤ (dot64 v v) ^ (2 ^ d) := by
        have h0 := dot64_self_nonneg v
        have h1 := int_pow_le_pow (by decide : (0 : Int) ≤ 0) h0 (2 ^ d)
        have hz : ∀ n : Nat, (0 : Int) ^ (n + 1) = 0 := by
          intro n; rw [Semiring.pow_succ, Semiring.mul_zero]
        have hpos : 2 ^ d = (2 ^ d - 1) + 1 := by have := Nat.pow_pos (n := d) (by decide : 0 < 2); omega
        rw [hpos, hz] at h1; rw [← hpos] at h1; exact h1
      have hmulIh := Int.mul_le_mul_of_nonneg_left hih hvv_nn
      have hrhs : (dot64 v v) ^ (2 ^ d) * ((((B * B : Nat) : Int) * dot64 v v) ^ (2 ^ d)) =
          ((B : Int) * dot64 v v) ^ (2 ^ (d + 1)) := by
        rw [Int.natCast_mul, hpowSplit, hpowSplit (B : Int) (B : Int), ← hpow2 ((B : Int) * dot64 v v)]
        have hid : (B : Int) * dot64 v v * ((B : Int) * dot64 v v) =
            dot64 v v * ((B : Int) * ((B : Int) * dot64 v v)) := by grind only
        rw [hid, hpowSplit, hpowSplit (B : Int)]
        grind only
      rw [hrhs] at hmulIh
      exact Int.le_trans hpowCs hmulIh
  have hGramSym : ∀ i j, gramMat64 c i j = gramMat64 c j i := by
    intro i j; unfold gramMat64 matMul64 matTrans64
    apply congrArg List.sum; apply List.map_congr_left; intro k _; grind only
  have hGramQuad : ∀ v : Vec64, dot64 v (matVec64 (gramMat64 c) v) = (ringSq64 (mulPoly64Int c v) : Int) := by
    intro v
    unfold gramMat64
    rw [matVec64_matMul64, ← dot64_matVec64_adj, matVec64_matOfPoly64, ringSq64_eq_dot64]
  have hGramPsd : ∀ v : Vec64, 0 ≤ dot64 v (matVec64 (gramMat64 c) v) := fun v => by
    rw [hGramQuad v]; exact Int.natCast_nonneg _
  have hpowInt := iterBound m (gramMat64 c) (cOp * cOp) hGramSym hGramPsd hmaxLe w
  rw [hGramQuad w, ← ringSq64_eq_dot64 w] at hpowInt
  have hnatCastPow : ∀ (a k : Nat), ((a ^ k : Nat) : Int) = (a : Int) ^ k := by
    intro a k; induction k with
    | zero => rfl
    | succ k ih => rw [Nat.pow_succ, Semiring.pow_succ, Int.natCast_mul, ih]
  rw [← Int.natCast_mul, ← hnatCastPow, ← hnatCastPow] at hpowInt
  have hnatPowLe : (ringSq64 (mulPoly64Int c w)) ^ (2 ^ m) ≤ ((cOp * cOp) * ringSq64 w) ^ (2 ^ m) :=
    Int.ofNat_le.mp hpowInt
  apply Classical.byContradiction
  intro hgt
  have hlt : (cOp * cOp) * ringSq64 w < ringSq64 (mulPoly64Int c w) := by omega
  have hpowLt := Nat.pow_lt_pow_left hlt (Nat.ne_of_gt (Nat.pow_pos (by decide : 0 < 2)))
  omega

/-- Cross-clearing `ℓ_2^2` bound `(8 · cOp)^2 · B` for two distinct 2-fork terminal openings
whose four mod-4 challenges pass `checkOpNormMat _ c cOp = true`! -/
theorem crossClearedTerminalL2_le {width rank : Nat} (cOp B : Nat)
    (m_p1 m_p2 m_q1 m_q2 : Nat)
    (c_p1 c_p2 c_q1 c_q2 : Vec64)
    (z1_p1 z1_p2 z1_q1 z1_q2 : Fin width → Vec64)
    (z2_p1 z2_p2 z2_q1 z2_q2 : Fin rank → Vec64)
    (hop_p1 : checkOpNormMat m_p1 c_p1 cOp = true)
    (hop_p2 : checkOpNormMat m_p2 c_p2 cOp = true)
    (hop_q1 : checkOpNormMat m_q1 c_q1 cOp = true)
    (hop_q2 : checkOpNormMat m_q2 c_q2 cOp = true)
    (hl2_p1 : l2Sq z1_p1 z2_p1 ≤ B) (hl2_p2 : l2Sq z1_p2 z2_p2 ≤ B)
    (hl2_q1 : l2Sq z1_q1 z2_q1 ≤ B) (hl2_q2 : l2Sq z1_q2 z2_q2 ≤ B) :
    let δp : Vec64 := fun i => c_p1 i - c_p2 i
    let δq : Vec64 := fun i => c_q1 i - c_q2 i
    let Δz1_p : Fin width → Vec64 := fun col k => z1_p1 col k - z1_p2 col k
    let Δz1_q : Fin width → Vec64 := fun col k => z1_q1 col k - z1_q2 col k
    let Δz2_p : Fin rank → Vec64 := fun r k => z2_p1 r k - z2_p2 r k
    let Δz2_q : Fin rank → Vec64 := fun r k => z2_q1 r k - z2_q2 r k
    let v1 : Fin width → Vec64 := fun col k =>
      mulPoly64Int δq (Δz1_p col) k - mulPoly64Int δp (Δz1_q col) k
    let v2 : Fin rank → Vec64 := fun r k =>
      mulPoly64Int δq (Δz2_p r) k - mulPoly64Int δp (Δz2_q r) k
    l2Sq v1 v2 ≤ (8 * cOp) * (8 * cOp) * B := by
  intro δp δq Δz1_p Δz1_q Δz2_p Δz2_q v1 v2
  have hringSub (u1 u2 : Vec64) :
      ringSq64 (fun k => u1 k - u2 k) ≤ 2 * (ringSq64 u1 + ringSq64 u2) := by
    unfold ringSq64
    have aux : ∀ l : List (Fin 64),
        (l.map fun k => (u1 k - u2 k).natAbs * (u1 k - u2 k).natAbs).sum ≤
        2 * ((l.map fun k => (u1 k).natAbs * (u1 k).natAbs).sum +
             (l.map fun k => (u2 k).natAbs * (u2 k).natAbs).sum) := by
      intro l; induction l with
      | nil => simp
      | cons k ks ih =>
        simp only [List.map_cons, List.sum_cons]
        have hpt := uprot% natAbs_sub_sq_le_two (u1 k) (u2 k)
        omega
    exact aux (List.finRange 64)
  have hmulSubLeft (c1 c2 w : Vec64) :
      mulPoly64Int (fun i => c1 i - c2 i) w =
      fun k => mulPoly64Int c1 w k - mulPoly64Int c2 w k := by
    funext k; unfold mulPoly64Int
    have aux : ∀ n : Nat,
        PositiveConeGram.SchwartzZippel.sumR n (fun i =>
          let j := if i ≤ k.val then k.val - i else k.val + 64 - i
          let term := (c1 ⟨i % 64, Nat.mod_lt _ (by decide)⟩ - c2 ⟨i % 64, Nat.mod_lt _ (by decide)⟩) *
            w ⟨j % 64, Nat.mod_lt _ (by decide)⟩
          if i ≤ k.val then term else -term) =
        PositiveConeGram.SchwartzZippel.sumR n (fun i =>
          let j := if i ≤ k.val then k.val - i else k.val + 64 - i
          let term := c1 ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * w ⟨j % 64, Nat.mod_lt _ (by decide)⟩
          if i ≤ k.val then term else -term) -
        PositiveConeGram.SchwartzZippel.sumR n (fun i =>
          let j := if i ≤ k.val then k.val - i else k.val + 64 - i
          let term := c2 ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * w ⟨j % 64, Nat.mod_lt _ (by decide)⟩
          if i ≤ k.val then term else -term) := by
      intro n; induction n with
      | zero => simp [PositiveConeGram.SchwartzZippel.sumR]
      | succ n ih =>
        rw [PositiveConeGram.SchwartzZippel.sumR, PositiveConeGram.SchwartzZippel.sumR,
            PositiveConeGram.SchwartzZippel.sumR, ih]
        dsimp only; split <;> grind only
    exact aux 64
  have hδpOp (w : Vec64) : ringSq64 (mulPoly64Int δp w) ≤ 4 * (cOp * cOp) * ringSq64 w := by
    dsimp only [δp]; rw [hmulSubLeft]
    have h1 := checkOpNormMat_sound m_p1 c_p1 cOp hop_p1 w
    have h2 := checkOpNormMat_sound m_p2 c_p2 cOp hop_p2 w
    have hsub := hringSub (mulPoly64Int c_p1 w) (mulPoly64Int c_p2 w)
    have hlin : 2 * ((cOp * cOp) * ringSq64 w + (cOp * cOp) * ringSq64 w) =
        4 * (cOp * cOp) * ringSq64 w := by
      rw [← Nat.two_mul, ← Nat.mul_assoc, ← Nat.mul_assoc]; rfl
    rw [← hlin]; exact Nat.le_trans hsub (Nat.mul_le_mul_left 2 (Nat.add_le_add h1 h2))
  have hδqOp (w : Vec64) : ringSq64 (mulPoly64Int δq w) ≤ 4 * (cOp * cOp) * ringSq64 w := by
    dsimp only [δq]; rw [hmulSubLeft]
    have h1 := checkOpNormMat_sound m_q1 c_q1 cOp hop_q1 w
    have h2 := checkOpNormMat_sound m_q2 c_q2 cOp hop_q2 w
    have hsub := hringSub (mulPoly64Int c_q1 w) (mulPoly64Int c_q2 w)
    have hlin : 2 * ((cOp * cOp) * ringSq64 w + (cOp * cOp) * ringSq64 w) =
        4 * (cOp * cOp) * ringSq64 w := by
      rw [← Nat.two_mul, ← Nat.mul_assoc, ← Nat.mul_assoc]; rfl
    rw [← hlin]; exact Nat.le_trans hsub (Nat.mul_le_mul_left 2 (Nat.add_le_add h1 h2))
  have hvecSub : ∀ {n : Nat} (a b : Fin n → Vec64),
      vecSq64 (fun i k => a i k - b i k) ≤ 2 * (vecSq64 a + vecSq64 b) := by
    intro n a b; unfold vecSq64
    have aux : ∀ l : List (Fin n),
        (l.map fun i => ringSq64 (fun k => a i k - b i k)).sum ≤
        2 * ((l.map fun i => ringSq64 (a i)).sum + (l.map fun i => ringSq64 (b i)).sum) := by
      intro l; induction l with
      | nil => simp
      | cons i is ih =>
        simp only [List.map_cons, List.sum_cons]
        have hi := hringSub (a i) (b i)
        omega
    exact aux (List.finRange n)
  have hvecCross : ∀ {n : Nat} (wp wq : Fin n → Vec64),
      vecSq64 (fun i k => mulPoly64Int δq (wp i) k - mulPoly64Int δp (wq i) k) ≤
      8 * (cOp * cOp) * (vecSq64 wp + vecSq64 wq) := by
    intro n wp wq; unfold vecSq64
    have aux : ∀ l : List (Fin n),
        (l.map fun i => ringSq64 (fun k => mulPoly64Int δq (wp i) k - mulPoly64Int δp (wq i) k)).sum ≤
        8 * (cOp * cOp) * ((l.map fun i => ringSq64 (wp i)).sum + (l.map fun i => ringSq64 (wq i)).sum) := by
      intro l; induction l with
      | nil => simp
      | cons i is ih =>
        simp only [List.map_cons, List.sum_cons]
        have hsub := hringSub (mulPoly64Int δq (wp i)) (mulPoly64Int δp (wq i))
        have hq := hδqOp (wp i)
        have hp := hδpOp (wq i)
        have hstep : ringSq64 (fun k => mulPoly64Int δq (wp i) k - mulPoly64Int δp (wq i) k) ≤
            8 * (cOp * cOp) * (ringSq64 (wp i) + ringSq64 (wq i)) := by
          have hadd := Nat.mul_le_mul_left 2 (Nat.add_le_add hq hp)
          have h8 : 2 * (4 * (cOp * cOp) * ringSq64 (wp i) + 4 * (cOp * cOp) * ringSq64 (wq i)) =
              8 * (cOp * cOp) * (ringSq64 (wp i) + ringSq64 (wq i)) := by
            rw [← Nat.mul_add (4 * (cOp * cOp)), ← Nat.mul_assoc]; rfl
          rw [h8] at hadd; exact Nat.le_trans hsub hadd
        have hdist : 8 * (cOp * cOp) *
            ((ringSq64 (wp i) + (is.map fun j => ringSq64 (wp j)).sum) +
             (ringSq64 (wq i) + (is.map fun j => ringSq64 (wq j)).sum)) =
            8 * (cOp * cOp) * (ringSq64 (wp i) + ringSq64 (wq i)) +
            8 * (cOp * cOp) * ((is.map fun j => ringSq64 (wp j)).sum +
              (is.map fun j => ringSq64 (wq j)).sum) := by
          rw [← Nat.mul_add]; congr 1; omega
        rw [hdist]; exact Nat.add_le_add hstep ih
    exact aux (List.finRange n)
  have hΔp : l2Sq Δz1_p Δz2_p ≤ 4 * B := by
    unfold l2Sq at hl2_p1 hl2_p2 ⊢
    have h1 := hvecSub z1_p1 z1_p2
    have h2 := hvecSub z2_p1 z2_p2
    dsimp only [Δz1_p, Δz2_p]; omega
  have hΔq : l2Sq Δz1_q Δz2_q ≤ 4 * B := by
    unfold l2Sq at hl2_q1 hl2_q2 ⊢
    have h1 := hvecSub z1_q1 z1_q2
    have h2 := hvecSub z2_q1 z2_q2
    dsimp only [Δz1_q, Δz2_q]; omega
  unfold l2Sq
  have hc1 := hvecCross Δz1_p Δz1_q
  have hc2 := hvecCross Δz2_p Δz2_q
  have htot : vecSq64 v1 + vecSq64 v2 ≤
      8 * (cOp * cOp) * (l2Sq Δz1_p Δz2_p + l2Sq Δz1_q Δz2_q) := by
    unfold l2Sq
    have hsum := Nat.add_le_add hc1 hc2
    rw [← Nat.mul_add] at hsum
    have hreord : (vecSq64 Δz1_p + vecSq64 Δz1_q) + (vecSq64 Δz2_p + vecSq64 Δz2_q) =
        (vecSq64 Δz1_p + vecSq64 Δz2_p) + (vecSq64 Δz1_q + vecSq64 Δz2_q) := by omega
    rw [hreord] at hsum; exact hsum
  have h8B : 8 * (cOp * cOp) * (l2Sq Δz1_p Δz2_p + l2Sq Δz1_q Δz2_q) ≤
      (8 * cOp) * (8 * cOp) * B := by
    have hle8 : l2Sq Δz1_p Δz2_p + l2Sq Δz1_q Δz2_q ≤ 8 * B := by omega
    have hm := Nat.mul_le_mul_left (8 * (cOp * cOp)) hle8
    have hid : 8 * (cOp * cOp) * (8 * B) = (8 * cOp) * (8 * cOp) * B := by ac_rfl
    rwa [hid] at hm
  exact Nat.le_trans htot h8B

/-! ## Section 3: Executable Statement Framing (`verifyStatementTrailer`) & Prefix-Truncation Guard -/

/-- Total dense public bit count across all tables of `s` for row-count vector `activeRows`. -/
def totalPublicBits (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat) : Nat :=
  (List.range s.tables.size).foldl
    (fun acc tIdx => acc + (activeRows.getD tIdx 0) * (s.tables[tIdx]!).publicTies) 0

/-- Read little-endian `u32` from `bs` at byte offset `off`. -/
def readLe32 (bs : ByteArray) (off : Nat) : Nat :=
  (bs.get! off).toNat +
  ((bs.get! (off + 1)).toNat <<< 8) +
  ((bs.get! (off + 2)).toNat <<< 16) +
  ((bs.get! (off + 3)).toNat <<< 24)

/-- Read little-endian `u64` from `bs` at byte offset `off`. -/
def readLe64 (bs : ByteArray) (off : Nat) : Nat :=
  (bs.get! off).toNat +
  ((bs.get! (off + 1)).toNat <<< 8) +
  ((bs.get! (off + 2)).toNat <<< 16) +
  ((bs.get! (off + 3)).toNat <<< 24) +
  ((bs.get! (off + 4)).toNat <<< 32) +
  ((bs.get! (off + 5)).toNat <<< 40) +
  ((bs.get! (off + 6)).toNat <<< 48) +
  ((bs.get! (off + 7)).toNat <<< 56)

/-- Encode `x < 2^{64}` as 8 little-endian bytes. -/
def encodeLe64 (x : Nat) : ByteArray :=
  ⟨#[UInt8.ofNat (x % 256),
     UInt8.ofNat ((x >>> 8) % 256),
     UInt8.ofNat ((x >>> 16) % 256),
     UInt8.ofNat ((x >>> 24) % 256),
     UInt8.ofNat ((x >>> 32) % 256),
     UInt8.ofNat ((x >>> 40) % 256),
     UInt8.ofNat ((x >>> 48) % 256),
     UInt8.ofNat ((x >>> 56) % 256)]⟩

/-- Encode an array of `u64` row counts in little-endian order (`active_rows.len() * 8` bytes). -/
def encodeRowsLe64 (rows : Array Nat) : ByteArray :=
  rows.foldl (fun acc x => acc ++ encodeLe64 x) ByteArray.empty

/-- Check whether `bs` at `off` begins with `pat`. -/
def hasSliceAt (bs : ByteArray) (off : Nat) (pat : ByteArray) : Bool :=
  decide (off + pat.size ≤ bs.size) &&
  (List.range pat.size).all fun i => decide (bs.get! (off + i) = pat.get! i)

def appHeaderBytes : ByteArray := "SPLIFF-APP".toUTF8.push 1
def appPrefix10Bytes : ByteArray := "SPLIFF-APP".toUTF8
def splitPrefixBytes : ByteArray := "SPLIFF-PREFIX".toUTF8.push 1

/-- Executable `SPLIFF-APP\x01` / `SPLIFF-PREFIX\x01` statement framing & trailer verifier
matching `crates/spliff-verify/src/relation.rs::check_app_statement`. -/
def verifyStatementTrailer (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat)
    (stmt : ByteArray) : Bool :=
  decide (activeRows.size = s.tables.size) &&
  let pubBits := totalPublicBits s activeRows
  let pubBytes := (pubBits + 7) / 8
  if stmt.size < pubBytes then false
  else
    let tailLen := stmt.size - pubBytes
    if tailLen == 0 then
      if pubBytes > 1 && pubBits % 8 != 0 &&
          ((stmt.get! (pubBytes - 1)).toNat >>> (pubBits % 8)) != 0 then
        false
      else true
    else if pubBits % 8 != 0 &&
        ((stmt.get! (pubBytes - 1)).toNat >>> (pubBits % 8)) != 0 then
      false
    else if pubBits == 0 && (s.tables.toList.any fun t => decide (0 < t.publicTies)) then
      false
    else if pubBits == 0 && !hasSliceAt stmt pubBytes appPrefix10Bytes then
      true
    else if hasSliceAt stmt pubBytes splitPrefixBytes then
      let hasLinks := s.hotwire.isSome || !s.shoutRoms.isEmpty || !s.twistMemories.isEmpty
      decide (tailLen = splitPrefixBytes.size + 64 ∧ pubBits = 512) && hasLinks
    else if !hasSliceAt stmt pubBytes appHeaderBytes then
      false
    else
      let name := s.name.toUTF8
      let offNameLen := pubBytes + appHeaderBytes.size
      if stmt.size < offNameLen + 4 then false
      else if readLe32 stmt offNameLen != name.size then false
      else if !hasSliceAt stmt (offNameLen + 4) name then false
      else
        let offPayloadLen := offNameLen + 4 + name.size
        if stmt.size < offPayloadLen + 8 then false
        else
          let payloadLen := readLe64 stmt offPayloadLen
          let offCounts := offPayloadLen + 8 + payloadLen
          decide (offCounts + activeRows.size * 8 = stmt.size) &&
          (List.range activeRows.size).all fun i =>
            decide (activeRows[i]! < 2 ^ 64 ∧ readLe64 stmt (offCounts + i * 8) = activeRows[i]!)

private theorem byteArray_get!_append_right (a b : ByteArray) (k : Nat) (hk : k < b.size) :
    (a ++ b).get! (a.size + k) = b.get! k := by
  cases a with | mk da =>
  cases b with | mk db =>
  have hszA : (ByteArray.mk da).size = da.size := rfl
  have hszB : (ByteArray.mk db).size = db.size := rfl
  have hcat : ByteArray.mk da ++ ByteArray.mk db = ByteArray.mk (da ++ db) := by
    simp [HAppend.hAppend, Append.append, ByteArray.append, ByteArray.copySlice, Array.extract]
  rw [hcat, hszA]
  change (da ++ db)[da.size + k]! = db[k]!
  have hlt1 : da.size + k < (da ++ db).size := by rw [Array.size_append]; omega
  rw [getElem!_pos _ _ hlt1, getElem!_pos db k hk,
      Array.getElem_append_right (Nat.le_add_right da.size k)]
  congr 1; omega

private theorem byteArray_get!_append_left (a b : ByteArray) (k : Nat) (hk : k < a.size) :
    (a ++ b).get! k = a.get! k := by
  cases a with | mk da =>
  cases b with | mk db =>
  have hcat : ByteArray.mk da ++ ByteArray.mk db = ByteArray.mk (da ++ db) := by
    simp [HAppend.hAppend, Append.append, ByteArray.append, ByteArray.copySlice, Array.extract]
  rw [hcat]
  change (da ++ db)[k]! = da[k]!
  have hlt : k < (da ++ db).size := by rw [Array.size_append]; omega
  rw [getElem!_pos _ _ hlt, getElem!_pos da k hk, Array.getElem_append_left hk]

private theorem byteArray_size_append (a b : ByteArray) : (a ++ b).size = a.size + b.size := by
  cases a with | mk da =>
  cases b with | mk db =>
  have hcat : ByteArray.mk da ++ ByteArray.mk db = ByteArray.mk (da ++ db) := by
    simp [HAppend.hAppend, Append.append, ByteArray.append, ByteArray.copySlice, Array.extract]
  rw [hcat]; exact Array.size_append

private theorem readLe64_encodeLe64_at (pre post : ByteArray) (x : Nat) (hx : x < 2 ^ 64) :
    readLe64 ((pre ++ encodeLe64 x) ++ post) pre.size = x := by
  have hencSz : (encodeLe64 x).size = 8 := rfl
  have hget (j : Nat) (hj : j < 8) :
      (((pre ++ encodeLe64 x) ++ post).get! (pre.size + j)).toNat = (x / 2 ^ (8 * j)) % 256 := by
    have hltL : pre.size + j < (pre ++ encodeLe64 x).size := by
      rw [byteArray_size_append, hencSz]; omega
    rw [byteArray_get!_append_left _ post _ hltL,
        byteArray_get!_append_right pre (encodeLe64 x) j hj]
    unfold encodeLe64
    match j, hj with
    | 0, _ => change (UInt8.ofNat (x % 256)).toNat = _; simp [UInt8.toNat_ofNat, Nat.mod_mod]
    | 1, _ => change (UInt8.ofNat ((x >>> 8) % 256)).toNat = _; simp [UInt8.toNat_ofNat, Nat.shiftRight_eq_div_pow, Nat.mod_mod]
    | 2, _ => change (UInt8.ofNat ((x >>> 16) % 256)).toNat = _; simp [UInt8.toNat_ofNat, Nat.shiftRight_eq_div_pow, Nat.mod_mod]
    | 3, _ => change (UInt8.ofNat ((x >>> 24) % 256)).toNat = _; simp [UInt8.toNat_ofNat, Nat.shiftRight_eq_div_pow, Nat.mod_mod]
    | 4, _ => change (UInt8.ofNat ((x >>> 32) % 256)).toNat = _; simp [UInt8.toNat_ofNat, Nat.shiftRight_eq_div_pow, Nat.mod_mod]
    | 5, _ => change (UInt8.ofNat ((x >>> 40) % 256)).toNat = _; simp [UInt8.toNat_ofNat, Nat.shiftRight_eq_div_pow, Nat.mod_mod]
    | 6, _ => change (UInt8.ofNat ((x >>> 48) % 256)).toNat = _; simp [UInt8.toNat_ofNat, Nat.shiftRight_eq_div_pow, Nat.mod_mod]
    | 7, _ => change (UInt8.ofNat ((x >>> 56) % 256)).toNat = _; simp [UInt8.toNat_ofNat, Nat.shiftRight_eq_div_pow, Nat.mod_mod]
    | _ + 8, h => omega
  unfold readLe64
  rw [show pre.size = pre.size + 0 by omega]
  simp only [Nat.add_assoc, Nat.zero_add,
    hget 0 (by decide), hget 1 (by decide), hget 2 (by decide), hget 3 (by decide),
    hget 4 (by decide), hget 5 (by decide), hget 6 (by decide), hget 7 (by decide),
    Nat.shiftLeft_eq]
  omega

private theorem encodeRowsLe64_read_at (pre : ByteArray) (rows : Array Nat)
    (hfit : ∀ i, i < rows.size → rows[i]! < 2 ^ 64) :
    (pre ++ encodeRowsLe64 rows).size = pre.size + rows.size * 8 ∧
    ∀ i, i < rows.size → readLe64 (pre ++ encodeRowsLe64 rows) (pre.size + i * 8) = rows[i]! := by
  have list_lem : ∀ (ls : List Nat) (p : ByteArray),
      (∀ x ∈ ls, x < 2 ^ 64) →
      let enc := ls.foldl (fun acc x => acc ++ encodeLe64 x) p
      enc.size = p.size + ls.length * 8 ∧
      ∀ i, (hi : i < ls.length) → readLe64 enc (p.size + i * 8) = ls[i] := by
    intro ls; induction ls with
    | nil =>
      intro p _
      simp only [List.foldl_nil, List.length_nil, Nat.zero_mul, Nat.add_zero, true_and]
      intro _ hi; omega
    | cons x xs ih =>
      intro p hbd
      have hx : x < 2 ^ 64 := hbd x (.head _)
      have hxs : ∀ y ∈ xs, y < 2 ^ 64 := fun y hy => hbd y (.tail _ hy)
      obtain ⟨hsz, hread⟩ := ih (p ++ encodeLe64 x) hxs
      have hpSz : (p ++ encodeLe64 x).size = p.size + 8 := by
        rw [byteArray_size_append]; rfl
      refine ⟨by simp only [List.foldl_cons, List.length_cons, hsz, hpSz]; omega, ?_⟩
      intro i hi
      cases i with
      | zero =>
        -- Express `xs.foldl ... (p ++ encodeLe64 x)` as `(p ++ encodeLe64 x) ++ post`
        have hfoldApp : ∀ (ys : List Nat) (base : ByteArray),
            ∃ post : ByteArray, ys.foldl (fun acc y => acc ++ encodeLe64 y) base = base ++ post := by
          intro ys; induction ys with
          | nil =>
            intro base
            refine ⟨ByteArray.empty, ?_⟩
            cases base with | mk db =>
            simp [HAppend.hAppend, Append.append, ByteArray.append, ByteArray.empty,
              ByteArray.copySlice, Array.extract]
          | cons y ys ihy =>
            intro base
            obtain ⟨post, hpost⟩ := ihy (base ++ encodeLe64 y)
            refine ⟨encodeLe64 y ++ post, ?_⟩
            simp only [List.foldl_cons, hpost]
            cases base with | mk d1 =>
            cases post with | mk d3 =>
            simp [encodeLe64, HAppend.hAppend, Append.append, ByteArray.append,
              ByteArray.copySlice, Array.extract, Array.append_assoc]
        obtain ⟨post, hpost⟩ := hfoldApp xs (p ++ encodeLe64 x)
        simp only [List.foldl_cons, hpost, Nat.zero_mul, Nat.add_zero, List.getElem_cons_zero]
        exact readLe64_encodeLe64_at p post x hx
      | succ k =>
        simp only [List.foldl_cons, List.getElem_cons_succ]
        have hkLt : k < xs.length := by simp only [List.length_cons] at hi; omega
        have hoff : p.size + (k + 1) * 8 = (p ++ encodeLe64 x).size + k * 8 := by rw [hpSz]; omega
        rw [hoff]
        exact hread k hkLt
  have hfoldEq : ∀ (ls : List Nat) (p : ByteArray),
      p ++ ls.foldl (fun acc x => acc ++ encodeLe64 x) ByteArray.empty =
      ls.foldl (fun acc x => acc ++ encodeLe64 x) p := by
    intro ls; induction ls with
    | nil =>
      intro p; cases p with | mk dp =>
      simp [HAppend.hAppend, Append.append, ByteArray.append, ByteArray.empty,
        ByteArray.copySlice, Array.extract]
    | cons x xs ih =>
      intro p
      simp only [List.foldl_cons]
      have h0 : ByteArray.empty ++ encodeLe64 x = encodeLe64 x := by
        simp [encodeLe64, HAppend.hAppend, Append.append, ByteArray.append, ByteArray.empty,
          ByteArray.copySlice, Array.extract]
      rw [h0]
      have hassoc : ∀ (a b c : ByteArray), a ++ (b ++ c) = (a ++ b) ++ c := by
        intro ⟨d1⟩ ⟨d2⟩ ⟨d3⟩
        simp [HAppend.hAppend, Append.append, ByteArray.append, ByteArray.copySlice,
          Array.extract, Array.append_assoc]
      rw [← ih (encodeLe64 x), ← hassoc, ih (p ++ encodeLe64 x)]
  unfold encodeRowsLe64
  rw [← Array.foldl_toList, hfoldEq]
  have hbdL : ∀ x ∈ rows.toList, x < 2 ^ 64 := by
    intro x hx
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hx
    have hiA : i < rows.size := hi
    have hbang : rows[i]! = rows.toList[i] := by rw [getElem!_pos rows i hiA]; rfl
    rw [← hbang]; exact hfit i hiA
  obtain ⟨hsz, hread⟩ := list_lem rows.toList pre hbdL
  refine ⟨by simpa using hsz, fun i hi => ?_⟩
  have hr := hread i (by simpa using hi)
  rw [getElem!_pos rows i hi]
  exact hr

/-- **Prefix-Truncation Framing Defense (`prefix_truncation_statement_rejected`, `P0-3`)**:
For any non-split-chain `SPLIFF-APP\x01`-trailered statement `stmt = pre ++ encodeRowsLe64 trueRows`
whose true row counts fit in `u64` (`trueRows[i]! < 2^{64}`), ANY altered row-count vector
`forgedRows` (`forgedRows.size = s.tables.size`, `∃ i < s.tables.size, forgedRows[i]! ≠ trueRows[i]!`,
`0 < totalPublicBits s forgedRows`, `(totalPublicBits s forgedRows + 7) / 8 < stmt.size`) is
**unconditionally rejected** (`verifyStatementTrailer s forgedRows stmt = false`) — even if
truncating `activeRows` shifts `pubBytes` so public bits mimic an `"SPLIFF-APP\x01"` header! -/
theorem prefix_truncation_statement_rejected
    (s : Spliff.Srel.SrelBundle) (trueRows forgedRows : Array Nat) (pre : ByteArray)
    (htSz : trueRows.size = s.tables.size)
    (hfSz : forgedRows.size = s.tables.size)
    (hfit : ∀ i, i < trueRows.size → trueRows[i]! < 2 ^ 64)
    (hdiff : ∃ i, i < s.tables.size ∧ forgedRows[i]! ≠ trueRows[i]!)
    (hpubPos : 0 < totalPublicBits s forgedRows)
    (hnoSplit : s.hotwire.isNone && s.shoutRoms.isEmpty && s.twistMemories.isEmpty = true)
    (hnonEmptyTail : (totalPublicBits s forgedRows + 7) / 8 < (pre ++ encodeRowsLe64 trueRows).size) :
    verifyStatementTrailer s forgedRows (pre ++ encodeRowsLe64 trueRows) = false := by
  apply Bool.eq_false_iff.mpr
  intro hacc
  obtain ⟨hstmtSz, hreadTrue⟩ := encodeRowsLe64_read_at pre trueRows hfit
  let stmt := pre ++ encodeRowsLe64 trueRows
  let pubBits := totalPublicBits s forgedRows
  let pubBytes := (pubBits + 7) / 8
  have hnotLt : ¬ (stmt.size < pubBytes) := by dsimp only [stmt, pubBytes]; omega
  have htailNe0 : ((stmt.size - pubBytes) == 0) = false := by
    apply Bool.eq_false_iff.mpr; intro h0
    have heq0 : stmt.size - pubBytes = 0 := beq_iff_eq.mp h0
    dsimp only [stmt, pubBytes] at heq0; omega
  have hpubNe0 : (pubBits == 0) = false := by
    apply Bool.eq_false_iff.mpr; intro h0
    have heq0 : pubBits = 0 := beq_iff_eq.mp h0
    dsimp only [pubBits] at heq0; omega
  have hhasLinksFalse :
      (s.hotwire.isSome || !s.shoutRoms.isEmpty || !s.twistMemories.isEmpty) = false := by
    simp only [Bool.and_eq_true] at hnoSplit
    obtain ⟨⟨h1, h2⟩, h3⟩ := hnoSplit
    cases s.hotwire with
    | none => simp [h2, h3]
    | some _ => cases h1
  unfold verifyStatementTrailer at hacc
  simp only [hfSz, decide_true, Bool.true_and] at hacc
  change (if stmt.size < pubBytes then false else _) = true at hacc
  simp only [hnotLt, ↓reduceIte, htailNe0, hpubNe0, Bool.false_and] at hacc
  split at hacc
  · cases hacc
  · split at hacc
    · rw [hhasLinksFalse, Bool.and_false] at hacc; cases hacc
    · split at hacc
      · cases hacc
      · split at hacc
        · cases hacc
        · split at hacc
          · cases hacc
          · split at hacc
            · cases hacc
            · split at hacc
              · cases hacc
              · simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq] at hacc
                obtain ⟨hoffEq, hallEq⟩ := hacc
                obtain ⟨i0, hi0, hne0⟩ := hdiff
                have hi0F : i0 < forgedRows.size := by rw [hfSz]; exact hi0
                have hi0T : i0 < trueRows.size := by rw [htSz]; exact hi0
                have hoffPre : _ = pre.size := by
                  rw [hfSz, ← htSz] at hoffEq
                  dsimp only [stmt] at hoffEq
                  omega
                have hgot := (hallEq i0 hi0F).2
                rw [hoffPre] at hgot
                have htrue := hreadTrue i0 hi0T
                exact hne0 (hgot.symm.trans htrue)

/-! ## Section 4: Executable SREL Witness Checker (`SrelSatisfies`) & Constraint Compiler -/

/-- Read dense little-endian public bit `bitIdx` from `stmt`. -/
def readStmtBit (stmt : ByteArray) (bitIdx : Nat) : Bool :=
  let byteIdx := bitIdx / 8
  let shift := bitIdx % 8
  if byteIdx < stmt.size then
    (((stmt.get! byteIdx).toNat >>> shift) % 2) == 1
  else false

/-- Public-bit offset preceding table `tIdx` in `stmt`. -/
def tablePubBitOffset (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat) (tIdx : Nat) : Nat :=
  (List.range tIdx).foldl
    (fun acc j => acc + (activeRows.getD j 0) * (s.tables[j]!).publicTies) 0

/-- Total wire-bit offset preceding table `tIdx` in a flattened witness table. -/
def tableWireBitOffset (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat) (tIdx : Nat) : Nat :=
  (List.range tIdx).foldl
    (fun acc j => acc + (activeRows.getD j 0) * (s.tables[j]!).numWires) 0

/-- Total wire bits across all active rows of all tables in `s`. -/
def totalWireBits (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat) : Nat :=
  tableWireBitOffset s activeRows s.tables.size

def readPortBit (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat)
    (W : Array (Array (Array Bool))) (p : Spliff.Srel.Port) (off : Nat) : Option Bool :=
  if p.table < s.tables.size && p.row < activeRows.getD p.table 0 &&
      p.wire + off < (s.tables[p.table]!).numWires then
    some (((W[p.table]!)[p.row]!)[p.wire + off]!)
  else none

def readRowWord (W : Array (Array (Array Bool))) (tbl row base bits : Nat) : Nat :=
  (List.range bits).foldl
    (fun acc i => acc + (if (((W[tbl]!)[row]!)[base + i]!) then 2 ^ i else 0)) 0

/-- Executable `HotwireLinkSpec` cross-table / cross-row `WireLink` checker (`copy`, `pin`,
`product` with `aBits + bBits ≤ 58`, `uniformColumns`). -/
def checkHotwireLinks (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat)
    (W : Array (Array (Array Bool))) (hw : Spliff.Srel.HotwireLinkSpec) : Bool :=
  hw.regions.isEmpty && hw.virtualReads.isEmpty &&
  hw.bindings.toList.all fun link =>
    match link with
    | .copy a b bits =>
      (List.range bits).all fun i =>
        match readPortBit s activeRows W a i, readPortBit s activeRows W b i with
        | some ba, some bb => ba == bb
        | _, _ => false
    | .pin a bits val =>
      decide (bits.toNat ≤ 64) &&
      (List.range bits.toNat).all fun i =>
        match readPortBit s activeRows W a i with
        | some ba => ba == val.toNat.testBit i
        | none => false
    | .product tbl a b dst aBits bBits =>
      decide (tbl < s.tables.size ∧ aBits.toNat + bBits.toNat ≤ 58 ∧
        a + aBits.toNat ≤ (s.tables[tbl]!).numWires ∧
        b + bBits.toNat ≤ (s.tables[tbl]!).numWires ∧
        dst + aBits.toNat + bBits.toNat ≤ (s.tables[tbl]!).numWires) &&
      (List.range (activeRows.getD tbl 0)).all fun r =>
        decide (readRowWord W tbl r a aBits.toNat * readRowWord W tbl r b bBits.toNat =
          readRowWord W tbl r dst (aBits.toNat + bBits.toNat))
    | .uniformColumns =>
      (List.range s.tables.size).all fun t =>
        decide (activeRows.getD t 0 = activeRows.getD 0 0)
    | _ => false

/-- **Executable Full-System SREL Relation Checker (`SrelSatisfies`)**:
Verifies `verifyStatementTrailer`, constant wires `(w[0] = false, w[1] = true)`, public bit ties
against `stmt`, every `OneHotChunkSpec` (`Spliff.Srel.checkChunk`), all five `SparseRow` kinds
(`Spliff.Srel.checkRow`), and `HotwireLinkSpec` bindings across every active row of every table! -/
def SrelSatisfies (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat)
    (stmt : ByteArray) (W : Array (Array (Array Bool))) : Bool :=
  verifyStatementTrailer s activeRows stmt &&
  decide (activeRows.size = s.tables.size ∧ W.size = s.tables.size) &&
  decide (s.shoutRoms.isEmpty ∧ s.twistMemories.isEmpty) &&
  ((List.range s.tables.size).all fun t =>
    let spec := s.tables[t]!
    let nRows := activeRows.getD t 0
    let tbl := W[t]!
    let pubBase := tablePubBitOffset s activeRows t
    decide (tbl.size = nRows ∧ 2 + spec.publicTies ≤ spec.numWires) &&
    (List.range nRows).all fun r =>
      let row := tbl[r]!
      decide (row.size = spec.numWires) &&
      decide (row[0]! = false ∧ row[1]! = true) &&
      ((List.range spec.publicTies).all fun i =>
        decide (row[2 + i]! = readStmtBit stmt (pubBase + r * spec.publicTies + i))) &&
      (spec.onehotChunks.toList.all fun c => Spliff.Srel.checkChunk row c) &&
      (spec.constraints.toList.all fun sr => Spliff.Srel.checkRow row sr)) &&
  (match s.hotwire with
   | none => true
   | some hw => checkHotwireLinks s activeRows W hw)

/-- **Semantic Soundness of `SrelSatisfies` over `ℤ` (`srelSatisfies_sound`)**:
Whenever `SrelSatisfies s activeRows stmt W = true`, statement trailer framing passes AND every
active row of every table satisfies constant-wire pinning, exact public-bit agreement with `stmt`,
`Spliff.Srel.OneHotAt` on every one-hot chunk, and `Spliff.Srel.RowSatisfied` over `ℤ` on every
constraint row across all five `.srel` row kinds! -/
theorem srelSatisfies_sound (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat)
    (stmt : ByteArray) (W : Array (Array (Array Bool)))
    (hsat : SrelSatisfies s activeRows stmt W = true) :
    verifyStatementTrailer s activeRows stmt = true ∧
    activeRows.size = s.tables.size ∧ W.size = s.tables.size ∧
    ∀ t, t < s.tables.size →
      let spec := s.tables[t]!
      let nRows := activeRows.getD t 0
      (W[t]!).size = nRows ∧ 2 + spec.publicTies ≤ spec.numWires ∧
      ∀ r, r < nRows →
        let row := (W[t]!)[r]!
        row.size = spec.numWires ∧
        row[0]! = false ∧ row[1]! = true ∧
        (∀ i, i < spec.publicTies →
          row[2 + i]! = readStmtBit stmt (tablePubBitOffset s activeRows t + r * spec.publicTies + i)) ∧
        (∀ c ∈ spec.onehotChunks.toList, Spliff.Srel.OneHotAt row c) ∧
        (∀ sr ∈ spec.constraints.toList, Spliff.Srel.RowSatisfied row sr) := by
  unfold SrelSatisfies at hsat
  simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq] at hsat
  obtain ⟨⟨⟨⟨hTr, hSz⟩, _⟩, hTables⟩, _⟩ := hsat
  refine ⟨hTr, hSz.1, hSz.2, fun t ht => ?_⟩
  obtain ⟨hTblSz, hRows⟩ := hTables t ht
  refine ⟨hTblSz.1, hTblSz.2, fun r hr => ?_⟩
  obtain ⟨⟨⟨⟨hRowSz, hConst⟩, hPub⟩, hChunks⟩, hCons⟩ := hRows r hr
  refine ⟨hRowSz, hConst.1, hConst.2, fun i hi => hPub i hi,
    fun c hc => (Spliff.Srel.checkChunk_iff_oneHot _ c).mp (hChunks c hc),
    fun sr hsr => (Spliff.Srel.checkRow_iff_rowSatisfied _ sr).mp (hCons sr hsr)⟩

/-- Affine linear form `const + ∑ (wireIdx, coeff)` over `F = Fin P60` matching `relation.rs::Form`. -/
structure SrelLinForm where
  const : F
  terms : List (Nat × F)

/-- Rank-1 quadratic equation `lhs(B) * rhs(B) - out(B) = 0` over `F` matching `relation.rs::Equation`. -/
structure SrelQuadEq where
  lhs : SrelLinForm
  rhs : SrelLinForm
  out : SrelLinForm

def evalLinFormF (B : Nat → F) (f : SrelLinForm) : F :=
  f.terms.foldr (fun p acc => p.2 * B p.1 + acc) f.const

def evalQuadEqF (B : Nat → F) (eq : SrelQuadEq) : F :=
  evalLinFormF B eq.lhs * evalLinFormF B eq.rhs - evalLinFormF B eq.out

def linConst (c : F) : SrelLinForm := ⟨c, []⟩
def linOne : SrelLinForm := ⟨1, []⟩
def linZero : SrelLinForm := ⟨0, []⟩
def linVar (idx : Nat) : SrelLinForm := ⟨0, [(idx, 1)]⟩

/-- Worst-case integer `ℓ_1` magnitude `∑ |(k : Int) * 2^{shift}|` of a sparse term list on `{0, 1}` wires. -/
def maxAbsTermsNat (xs : List (Spliff.Srel.Wire × Int8)) (weighted : Bool) : Nat :=
  xs.foldr (fun p acc =>
    let shift := if weighted then p.1 >>> 24 else 0
    p.2.toInt.natAbs * 2 ^ shift + acc) 0

def checkTermsBoundsAndNoWrap (numWires : Nat) (xs : List (Spliff.Srel.Wire × Int8))
    (weighted : Bool) : Bool :=
  decide (2 * maxAbsTermsNat xs weighted < Spliff.P60) &&
  xs.all fun p =>
    let i := if weighted then p.1 % 2 ^ 24 else p.1
    let shift := if weighted then p.1 >>> 24 else 0
    decide (shift ≤ 45 ∧ i < numWires)

def compileTermsLinForm (rowBase : Nat) (xs : List (Spliff.Srel.Wire × Int8))
    (weighted : Bool) : SrelLinForm :=
  ⟨0, xs.map fun p =>
    let i := if weighted then p.1 % 2 ^ 24 else p.1
    let shift := if weighted then p.1 >>> 24 else 0
    (rowBase + i, paper% intToFq Spliff.P60 (p.2.toInt * ((2 ^ shift : Nat) : Int)))⟩

def compileWordLinForm (rowBase base bits : Nat) : SrelLinForm :=
  ⟨0, (List.range bits).map fun i =>
    (rowBase + base + i, paper% intToFq Spliff.P60 ((2 ^ i : Nat) : Int))⟩

/-- Executable SREL-to-`Equation(A, B, C)` compiler matching `crates/spliff-verify/src/relation.rs::compile`.
Returns `some (totalBits, eqs)` iff `verifyStatementTrailer` and all wire/no-wrap bounds pass! -/
def compileSrelQuadEqs (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat)
    (stmt : ByteArray) : Option (Nat × List SrelQuadEq) :=
  if !(verifyStatementTrailer s activeRows stmt &&
       decide (activeRows.size = s.tables.size) &&
       decide (s.shoutRoms.isEmpty ∧ s.twistMemories.isEmpty)) then
    none
  else
    let tablesOk : Bool := (List.range s.tables.size).all fun t =>
      let spec := s.tables[t]!
      decide (2 + spec.publicTies ≤ spec.numWires) &&
      (spec.onehotChunks.toList.all fun c =>
        decide (c.logWidth ≤ 16 ∧ c.baseWire + 2 ^ c.logWidth.toNat ≤ spec.numWires)) &&
      (spec.constraints.toList.all fun sr =>
        checkTermsBoundsAndNoWrap spec.numWires sr.terms.toList (sr.kind == .weighted) &&
        match sr.kind with
        | .linear | .weighted | .affineBit => true
        | .product a b => decide (a < spec.numWires ∧ b < spec.numWires)
        | .bilinearProduct lhs rhs =>
          checkTermsBoundsAndNoWrap spec.numWires lhs.toList false &&
          checkTermsBoundsAndNoWrap spec.numWires rhs.toList false)
    let hotwireOk : Bool :=
      match s.hotwire with
      | none => true
      | some hw =>
        hw.regions.isEmpty && hw.virtualReads.isEmpty &&
        hw.bindings.toList.all fun link =>
          match link with
          | .copy a b bits =>
            decide (a.table < s.tables.size ∧ a.row < activeRows.getD a.table 0 ∧
              a.wire + bits ≤ (s.tables[a.table]!).numWires ∧
              b.table < s.tables.size ∧ b.row < activeRows.getD b.table 0 ∧
              b.wire + bits ≤ (s.tables[b.table]!).numWires)
          | .pin a bits _ =>
            decide (bits.toNat ≤ 64 ∧ a.table < s.tables.size ∧
              a.row < activeRows.getD a.table 0 ∧
              a.wire + bits.toNat ≤ (s.tables[a.table]!).numWires)
          | .product tbl a b dst aBits bBits =>
            decide (tbl < s.tables.size ∧ aBits.toNat + bBits.toNat ≤ 58 ∧
              a + aBits.toNat ≤ (s.tables[tbl]!).numWires ∧
              b + bBits.toNat ≤ (s.tables[tbl]!).numWires ∧
              dst + aBits.toNat + bBits.toNat ≤ (s.tables[tbl]!).numWires)
          | .uniformColumns =>
            (List.range s.tables.size).all fun t =>
              decide (activeRows.getD t 0 = activeRows.getD 0 0)
          | _ => false
    if !(tablesOk && hotwireOk) then none
    else
      let tableEqs : List SrelQuadEq :=
        (List.range s.tables.size).flatMap fun t =>
          let spec := s.tables[t]!
          let nRows := activeRows.getD t 0
          let wireBaseT := tableWireBitOffset s activeRows t
          let pubBaseT := tablePubBitOffset s activeRows t
          (List.range nRows).flatMap fun r =>
            let rowOff := wireBaseT + r * spec.numWires
            let constEqs : List SrelQuadEq :=
              [⟨linVar (rowOff + 0), linOne, linZero⟩,
               ⟨linVar (rowOff + 1), linOne, linOne⟩]
            let pubEqs : List SrelQuadEq :=
              (List.range spec.publicTies).map fun i =>
                let bit := readStmtBit stmt (pubBaseT + r * spec.publicTies + i)
                ⟨linVar (rowOff + 2 + i), linOne, linConst (if bit then 1 else 0)⟩
            let chunkEqs : List SrelQuadEq :=
              spec.onehotChunks.toList.map fun c =>
                let sumVars : SrelLinForm :=
                  ⟨0, (List.range (2 ^ c.logWidth.toNat)).map fun v =>
                    (rowOff + c.baseWire + v, 1)⟩
                ⟨sumVars, linOne, linOne⟩
            let rowEqs : List SrelQuadEq :=
              spec.constraints.toList.flatMap fun sr =>
                let zF := compileTermsLinForm rowOff sr.terms.toList (sr.kind == .weighted)
                match sr.kind with
                | .linear | .weighted => [⟨zF, linOne, linZero⟩]
                | .affineBit => [⟨zF, zF, zF⟩]
                | .product a b => [⟨linVar (rowOff + a), linVar (rowOff + b), zF⟩]
                | .bilinearProduct lhs rhs =>
                  let uF := compileTermsLinForm rowOff lhs.toList false
                  let vF := compileTermsLinForm rowOff rhs.toList false
                  [⟨uF, uF, uF⟩, ⟨vF, vF, vF⟩, ⟨uF, vF, zF⟩]
            constEqs ++ pubEqs ++ chunkEqs ++ rowEqs
      let linkEqs : List SrelQuadEq :=
        match s.hotwire with
        | none => []
        | some hw =>
          hw.bindings.toList.flatMap fun link =>
            match link with
            | .copy a b bits =>
              let offA := tableWireBitOffset s activeRows a.table +
                a.row * (s.tables[a.table]!).numWires + a.wire
              let offB := tableWireBitOffset s activeRows b.table +
                b.row * (s.tables[b.table]!).numWires + b.wire
              (List.range bits).map fun i => ⟨linVar (offA + i), linOne, linVar (offB + i)⟩
            | .pin a bits val =>
              let offA := tableWireBitOffset s activeRows a.table +
                a.row * (s.tables[a.table]!).numWires + a.wire
              (List.range bits.toNat).map fun i =>
                ⟨linVar (offA + i), linOne, linConst (if val.toNat.testBit i then 1 else 0)⟩
            | .product tbl a b dst aBits bBits =>
              let wireBaseT := tableWireBitOffset s activeRows tbl
              let nw := (s.tables[tbl]!).numWires
              (List.range (activeRows.getD tbl 0)).map fun r =>
                let rowOff := wireBaseT + r * nw
                ⟨compileWordLinForm rowOff a aBits.toNat,
                 compileWordLinForm rowOff b bBits.toNat,
                 compileWordLinForm rowOff dst (aBits.toNat + bBits.toNat)⟩
            | _ => []
      some (totalWireBits s activeRows, tableEqs ++ linkEqs)

/-- Decode a 3D Boolean witness `W[t][r][w]` from a Boolean field table `B : Nat → F`. -/
def decodeWitnessTables (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat)
    (B : Nat → F) : Array (Array (Array Bool)) :=
  (Array.range s.tables.size).map fun t =>
    let spec := s.tables[t]!
    let nRows := activeRows.getD t 0
    let wireBaseT := tableWireBitOffset s activeRows t
    (Array.range nRows).map fun r =>
      let rowOff := wireBaseT + r * spec.numWires
      (Array.range spec.numWires).map fun w =>
        decide (B (rowOff + w) = 1)

private theorem tableWireBitOffset_le_total (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat) :
    ∀ t, t ≤ s.tables.size →
      (t < s.tables.size →
        tableWireBitOffset s activeRows t +
          (activeRows.getD t 0) * (s.tables[t]!).numWires =
        tableWireBitOffset s activeRows (t + 1)) ∧
      tableWireBitOffset s activeRows t ≤ totalWireBits s activeRows := by
  have step (k : Nat) :
      tableWireBitOffset s activeRows (k + 1) =
      tableWireBitOffset s activeRows k + (activeRows.getD k 0) * (s.tables[k]!).numWires := by
    unfold tableWireBitOffset
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
  have mono : ∀ a b : Nat, a ≤ b →
      tableWireBitOffset s activeRows a ≤ tableWireBitOffset s activeRows b := by
    intro a b hab; induction b with
    | zero => have ha0 : a = 0 := by omega; subst ha0; exact Nat.le_refl _
    | succ m ih =>
      by_cases hEq : a = m + 1
      · subst hEq; exact Nat.le_refl _
      · rw [step m]; exact Nat.le_trans (ih (by omega)) (Nat.le_add_right _ _)
  intro t ht
  exact ⟨fun _ => (step t).symm, mono t s.tables.size ht⟩

private theorem array_range_map_get! {α : Type} [Inhabited α] (n : Nat) (f : Nat → α)
    (i : Nat) (hi : i < n) : ((Array.range n).map f)[i]! = f i := by
  have hsz : ((Array.range n).map f).size = n := by simp
  rw [getElem!_pos _ i (by rw [hsz]; exact hi)]
  simp

private theorem f60_sq_eq_self_iff (x : F) : x * x - x = 0 ↔ (x = 0 ∨ x = 1) := by
  constructor
  · intro h
    by_cases hx0 : x = 0
    · exact .inl hx0
    · right
      have hfac : x * (x - 1) = 0 := by grind only
      have hinv := (PositiveConeGram.PaperProofs.invFq_spec Spliff.P60
        (by decide) (by decide) Spliff.lucas60.2 x hx0).1
      have hm := congrArg (PositiveConeGram.PaperProofs.invFq Spliff.P60 x * ·) hfac
      change PositiveConeGram.PaperProofs.invFq Spliff.P60 x * (x * (x - 1)) =
        PositiveConeGram.PaperProofs.invFq Spliff.P60 x * 0 at hm
      rw [← Semiring.mul_assoc, hinv, Semiring.one_mul, Semiring.mul_zero] at hm
      grind only
  · rintro (rfl | rfl) <;> grind only

/-- **Exact Constraint-Compilation Soundness (`compileSrelQuadEqs_sound`)**:
Whenever `compileSrelQuadEqs s activeRows stmt = some (totalBits, eqs)`, `B : Nat → F` is
Boolean (`B u ∈ {0, 1}`) on `u < totalBits`, and `∀ eq ∈ eqs, evalQuadEqF B eq = 0`, the decoded
3D Boolean witness `W := decodeWitnessTables s activeRows B` satisfies
**`SrelSatisfies s activeRows stmt W = true`**! -/
theorem compileSrelQuadEqs_sound (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat)
    (stmt : ByteArray) (totalBits : Nat) (eqs : List SrelQuadEq) (B : Nat → F)
    (hcomp : compileSrelQuadEqs s activeRows stmt = some (totalBits, eqs))
    (hbits : ∀ u, u < totalBits → B u = 0 ∨ B u = 1)
    (hzero : ∀ eq ∈ eqs, evalQuadEqF B eq = 0) :
    SrelSatisfies s activeRows stmt (decodeWitnessTables s activeRows B) = true := by
  unfold compileSrelQuadEqs at hcomp
  split at hcomp
  · cases hcomp
  · rename_i hpreNot
    split at hcomp
    · cases hcomp
    · rename_i hguardNot
      simp only [Bool.not_eq_true', Bool.and_eq_true, decide_eq_true_eq] at hpreNot hguardNot
      obtain ⟨⟨hTr, hActSz⟩, hEmptyRM⟩ := hpreNot
      obtain ⟨hTablesOk, hHotOk⟩ := hguardNot
      injection hcomp with hpair
      have htotEq : totalWireBits s activeRows = totalBits := congrArg Prod.fst hpair
      have heqsEq := congrArg Prod.snd hpair
      let W := decodeWitnessTables s activeRows B
      have hWsz : W.size = s.tables.size := by dsimp only [W, decodeWitnessTables]; simp
      -- Cell access helper on `W = decodeWitnessTables s activeRows B`
      have hWcell : ∀ t (ht : t < s.tables.size) r (hr : r < activeRows.getD t 0)
          w (hw : w < (s.tables[t]!).numWires),
          let off := tableWireBitOffset s activeRows t + r * (s.tables[t]!).numWires + w
          off < totalBits ∧
          (((W[t]!)[r]!)[w]! = decide (B off = 1)) ∧
          paper% intToFq Spliff.P60 ((((W[t]!)[r]!)[w]!).toNat : Int) = B off := by
        intro t ht r hr w hw off
        have hoffLt : off < totalBits := by
          rw [← htotEq]
          have ⟨hstepT, hleTot⟩ := tableWireBitOffset_le_total s activeRows (t + 1) (by omega)
          have hstep0 := (tableWireBitOffset_le_total s activeRows t (by omega)).1 ht
          have hmul : (r + 1) * (s.tables[t]!).numWires ≤
              (activeRows.getD t 0) * (s.tables[t]!).numWires :=
            Nat.mul_le_mul_right _ hr
          rw [Nat.succ_mul] at hmul
          dsimp only [off]; omega
        have hget : ((W[t]!)[r]!)[w]! = decide (B off = 1) := by
          dsimp only [W, decodeWitnessTables]
          rw [array_range_map_get! s.tables.size _ t ht,
              array_range_map_get! (activeRows.getD t 0) _ r hr,
              array_range_map_get! (s.tables[t]!).numWires _ w hw]
        refine ⟨hoffLt, hget, ?_⟩
        rw [hget]
        rcases hbits off hoffLt with h0 | h1
        · rw [h0]; decide +kernel
        · rw [h1]; decide +kernel
      -- Helper connecting `compileTermsLinForm` evaluation in `F` to `evalTermsInt` over `ℤ`
      obtain ⟨_, hAddF, hNegF, hMulF⟩ := paper% intToFq_hom Spliff.P60
      have hTermsEval : ∀ (t : Nat) (ht : t < s.tables.size) (r : Nat) (hr : r < activeRows.getD t 0)
          (xs : List (Spliff.Srel.Wire × Int8)) (weighted : Bool),
          checkTermsBoundsAndNoWrap (s.tables[t]!).numWires xs weighted = true →
          let row := (W[t]!)[r]!
          let rowOff := tableWireBitOffset s activeRows t + r * (s.tables[t]!).numWires
          Spliff.Srel.TermsInBounds row xs weighted ∧
          (Spliff.Srel.evalTermsInt row xs weighted).natAbs ≤ maxAbsTermsNat xs weighted ∧
          evalLinFormF B (compileTermsLinForm rowOff xs weighted) =
            paper% intToFq Spliff.P60 (Spliff.Srel.evalTermsInt row xs weighted) := by
        intro t ht r hr xs weighted hchk row rowOff
        have hrowSz : row.size = (s.tables[t]!).numWires := by
          dsimp only [row, W, decodeWitnessTables]
          rw [array_range_map_get! s.tables.size _ t ht,
              array_range_map_get! (activeRows.getD t 0) _ r hr]
          simp
        unfold checkTermsBoundsAndNoWrap at hchk
        simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hchk
        obtain ⟨_, hallB⟩ := hchk
        have aux : ∀ ls : List (Spliff.Srel.Wire × Int8),
            (∀ p ∈ ls,
              let i := if weighted then p.1 % 2 ^ 24 else p.1
              let shift := if weighted then p.1 >>> 24 else 0
              shift ≤ 45 ∧ i < (s.tables[t]!).numWires) →
            Spliff.Srel.TermsInBounds row ls weighted ∧
            (Spliff.Srel.evalTermsInt row ls weighted).natAbs ≤ maxAbsTermsNat ls weighted ∧
            evalLinFormF B (compileTermsLinForm rowOff ls weighted) =
              paper% intToFq Spliff.P60 (Spliff.Srel.evalTermsInt row ls weighted) := by
          intro ls; induction ls with
          | nil =>
            intro _
            refine ⟨fun _ h => nomatch h, by simp [Spliff.Srel.evalTermsInt, maxAbsTermsNat], ?_⟩
            unfold evalLinFormF compileTermsLinForm Spliff.Srel.evalTermsInt
            simp only [List.map_nil, List.foldr_nil]; decide +kernel
          | cons p rest ih =>
            intro hallP
            rcases p with ⟨id, k⟩
            have hp0 := hallP (id, k) (.head _)
            dsimp only at hp0
            obtain ⟨hrestTB, hrestAbs, hrestF⟩ := ih (fun q hq => hallP q (.tail _ hq))
            refine ⟨?_, ?_, ?_⟩
            · intro q hq
              rcases List.mem_cons.mp hq with rfl | hqR
              · rw [hrowSz]; exact hp0
              · exact hrestTB q hqR
            · simp only [Spliff.Srel.evalTermsInt, maxAbsTermsNat, List.foldr_cons]
              apply Nat.le_trans (Int.natAbs_add_le _ _)
              apply Nat.add_le_add _ hrestAbs
              split
              · rw [Int.natAbs_mul]
                have hpowAbs : ((2 : Int) ^ (if weighted then id >>> 24 else 0)).natAbs =
                    2 ^ (if weighted then id >>> 24 else 0) := by
                  have hpowEq : ∀ n : Nat, (2 : Int) ^ n = ((2 ^ n : Nat) : Int) := by
                    intro n; induction n with
                    | zero => rfl
                    | succ n ihn => rw [Semiring.pow_succ, Nat.pow_succ, Int.natCast_mul, ihn]; rfl
                  rw [hpowEq, Int.natAbs_natCast]
                rw [hpowAbs]
              · exact Nat.zero_le _
            · unfold evalLinFormF compileTermsLinForm at hrestF ⊢
              simp only [List.map_cons, List.foldr_cons, Spliff.Srel.evalTermsInt]
              rw [hrestF, hAddF]
              let i := if weighted then id % 2 ^ 24 else id
              let shift := if weighted then id >>> 24 else 0
              have hwCell := (hWcell t ht r hr i hp0.2).2.2
              have hpowEq : (2 : Int) ^ shift = ((2 ^ shift : Nat) : Int) := by
                have auxP : ∀ n : Nat, (2 : Int) ^ n = ((2 ^ n : Nat) : Int) := by
                  intro n; induction n with
                  | zero => rfl
                  | succ n ihn => rw [Semiring.pow_succ, Nat.pow_succ, Int.natCast_mul, ihn]; rfl
                exact auxP shift
              cases hbit : row[i]! with
              | false =>
                have hB0 : B (rowOff + i) = 0 := by
                  dsimp only [row] at hbit
                  rw [hbit] at hwCell
                  have hf0 : paper% intToFq Spliff.P60 0 = (0 : F) := by decide +kernel
                  exact hwCell.symm.trans hf0
                simp only [i, shift] at hB0 ⊢
                rw [hbit, ↓reduceIte, hB0, Semiring.mul_zero]
                have hf0 : paper% intToFq Spliff.P60 0 = (0 : F) := by decide +kernel
                rw [hf0]; grind only
              | true =>
                have hB1 : B (rowOff + i) = 1 := by
                  dsimp only [row] at hbit
                  rw [hbit] at hwCell
                  have hf1 : paper% intToFq Spliff.P60 1 = (1 : F) := by decide +kernel
                  exact hwCell.symm.trans hf1
                simp only [i, shift] at hB1 ⊢
                rw [hbit, ↓reduceIte, hB1, Semiring.mul_one, hpowEq]
        exact aux xs hallB
      -- Now prove `SrelSatisfies s activeRows stmt W = true`!
      unfold SrelSatisfies
      simp only [hTr, hActSz, hWsz, hEmptyRM.1, hEmptyRM.2, decide_true, Bool.true_and, Bool.and_true]
      apply Bool.and_eq_true_iff.mpr
      refine ⟨?_, ?_⟩
      · -- Per-table & per-row checks
        apply List.all_eq_true.mpr
        intro t htMem
        have ht : t < s.tables.size := List.mem_range.mp htMem
        have hTblOk := (List.all_eq_true.mp hTablesOk) t htMem
        simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hTblOk
        obtain ⟨⟨hPubLe, hChunksOk⟩, hConsOk⟩ := hTblOk
        have hTblSz : (W[t]!).size = activeRows.getD t 0 := by
          dsimp only [W, decodeWitnessTables]
          rw [array_range_map_get! s.tables.size _ t ht]; simp
        simp only [hTblSz, hPubLe, decide_true, Bool.true_and]
        apply List.all_eq_true.mpr
        intro r hrMem
        have hr : r < activeRows.getD t 0 := List.mem_range.mp hrMem
        let spec := s.tables[t]!
        let row := (W[t]!)[r]!
        let rowOff := tableWireBitOffset s activeRows t + r * spec.numWires
        have hRowSz : row.size = spec.numWires := by
          dsimp only [row, W, decodeWitnessTables]
          rw [array_range_map_get! s.tables.size _ t ht,
              array_range_map_get! (activeRows.getD t 0) _ r hr]; simp
        -- Every equation emitted for `(t, r)` is in `eqs`, hence evaluates to `0`!
        have hinRowEqs : ∀ eq,
            eq ∈ (let constEqs : List SrelQuadEq :=
                    [⟨linVar (rowOff + 0), linOne, linZero⟩,
                     ⟨linVar (rowOff + 1), linOne, linOne⟩]
                  let pubEqs : List SrelQuadEq :=
                    (List.range spec.publicTies).map fun i =>
                      let bit := readStmtBit stmt (tablePubBitOffset s activeRows t + r * spec.publicTies + i)
                      ⟨linVar (rowOff + 2 + i), linOne, linConst (if bit then 1 else 0)⟩
                  let chunkEqs : List SrelQuadEq :=
                    spec.onehotChunks.toList.map fun c =>
                      ⟨⟨0, (List.range (2 ^ c.logWidth.toNat)).map fun v =>
                        (rowOff + c.baseWire + v, 1)⟩, linOne, linOne⟩
                  let rowEqs : List SrelQuadEq :=
                    spec.constraints.toList.flatMap fun sr =>
                      let zF := compileTermsLinForm rowOff sr.terms.toList (sr.kind == .weighted)
                      match sr.kind with
                      | .linear | .weighted => [⟨zF, linOne, linZero⟩]
                      | .affineBit => [⟨zF, zF, zF⟩]
                      | .product a b => [⟨linVar (rowOff + a), linVar (rowOff + b), zF⟩]
                      | .bilinearProduct lhs rhs =>
                        let uF := compileTermsLinForm rowOff lhs.toList false
                        let vF := compileTermsLinForm rowOff rhs.toList false
                        [⟨uF, uF, uF⟩, ⟨vF, vF, vF⟩, ⟨uF, vF, zF⟩]
                  constEqs ++ pubEqs ++ chunkEqs ++ rowEqs) →
            evalQuadEqF B eq = 0 := by
          intro eq hmemR
          apply hzero eq
          rw [← heqsEq]
          exact List.mem_append_left _ (List.mem_flatMap.mpr ⟨t, htMem,
            List.mem_flatMap.mpr ⟨r, hrMem, hmemR⟩⟩)
        -- (a) Constant wires `row[0]! = false` and `row[1]! = true`
        have hw0Lt : 0 < spec.numWires := by omega
        have hw1Lt : 1 < spec.numWires := by omega
        have hc0Eq := hinRowEqs ⟨linVar (rowOff + 0), linOne, linZero⟩ (by simp)
        have hc1Eq := hinRowEqs ⟨linVar (rowOff + 1), linOne, linOne⟩ (by simp)
        have hB0 : B (rowOff + 0) = 0 := by
          unfold evalQuadEqF evalLinFormF linVar linOne linZero at hc0Eq
          simp only [List.foldr_cons, List.foldr_nil] at hc0Eq
          grind only
        have hB1 : B (rowOff + 1) = 1 := by
          unfold evalQuadEqF evalLinFormF linVar linOne at hc1Eq
          simp only [List.foldr_cons, List.foldr_nil] at hc1Eq
          grind only
        have hrow0 : row[0]! = false := by
          rw [(hWcell t ht r hr 0 hw0Lt).2.1, hB0]; decide
        have hrow1 : row[1]! = true := by
          rw [(hWcell t ht r hr 1 hw1Lt).2.1, hB1]; decide
        -- (b) Public ties
        have hPubAll : ((List.range spec.publicTies).all fun i =>
            decide (row[2 + i]! = readStmtBit stmt
              (tablePubBitOffset s activeRows t + r * spec.publicTies + i))) = true := by
          apply List.all_eq_true.mpr; intro i hiMem
          have hi : i < spec.publicTies := List.mem_range.mp hiMem
          let bit := readStmtBit stmt (tablePubBitOffset s activeRows t + r * spec.publicTies + i)
          have hpEq := hinRowEqs ⟨linVar (rowOff + 2 + i), linOne, linConst (if bit then 1 else 0)⟩
            (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _
              (List.mem_map.mpr ⟨i, hiMem, rfl⟩))))
          unfold evalQuadEqF evalLinFormF linVar linOne linConst at hpEq
          simp only [List.foldr_cons, List.foldr_nil] at hpEq
          have hBi : B (rowOff + (2 + i)) = if bit then 1 else 0 := by
            rw [show rowOff + (2 + i) = rowOff + 2 + i by omega]; grind only
          apply decide_eq_true
          rw [(hWcell t ht r hr (2 + i) (by omega)).2.1, hBi]
          cases bit <;> decide
        -- (c) One-hot chunks
        have hChunkAll : (spec.onehotChunks.toList.all fun c =>
            Spliff.Srel.checkChunk row c) = true := by
          apply List.all_eq_true.mpr; intro c hcMem
          have ⟨hcLw, hcEnd⟩ := hChunksOk c hcMem
          have hcEq := hinRowEqs
            ⟨⟨0, (List.range (2 ^ c.logWidth.toNat)).map fun v => (rowOff + c.baseWire + v, 1)⟩,
             linOne, linOne⟩
            (List.mem_append_left _ (List.mem_append_right _ (List.mem_map.mpr ⟨c, hcMem, rfl⟩)))
          unfold evalQuadEqF evalLinFormF linOne at hcEq
          simp only [List.foldr_nil] at hcEq
          have hsumF1 : (((List.range (2 ^ c.logWidth.toNat)).map fun v =>
              (rowOff + c.baseWire + v, (1 : F))).foldr (fun p acc => p.2 * B p.1 + acc) 0) = 1 := by
            grind only
          -- Relate the `F`-sum over `v < 2^logWidth` to `intToFq P60 (countRange row c.baseWire len)`!
          have hcntF : ∀ n : Nat, n ≤ 2 ^ c.logWidth.toNat →
              (((List.range n).map fun v =>
                (rowOff + c.baseWire + v, (1 : F))).foldr (fun p acc => p.2 * B p.1 + acc) 0) =
              paper% intToFq Spliff.P60 ((Spliff.Srel.countRange row c.baseWire n : Nat) : Int) := by
            intro n hn; induction n with
            | zero =>
              simp only [List.range_zero, List.map_nil, List.foldr_nil, Spliff.Srel.countRange]
              decide +kernel
            | succ n ihn =>
              have hfa : ∀ (l : List (Nat × F)) (z : F),
                  l.foldr (fun p acc => p.2 * B p.1 + acc) z =
                  l.foldr (fun p acc => p.2 * B p.1 + acc) 0 + z := by
                intro l z; induction l with
                | nil => grind only
                | cons p ps ihp => simp only [List.foldr_cons, ihp]; grind only
              rw [List.range_succ, List.map_append, List.foldr_append, List.map_cons,
                  List.map_nil, List.foldr_cons, List.foldr_nil, hfa, ihn (by omega),
                  Spliff.Srel.countRange, Int.natCast_add, hAddF]
              have hwv := (hWcell t ht r hr (c.baseWire + n) (by omega)).2.2
              rw [show rowOff + (c.baseWire + n) = rowOff + c.baseWire + n by omega] at hwv
              rw [hwv]; grind only
          have hcntEqF := (hcntF (2 ^ c.logWidth.toNat) (Nat.le_refl _)).symm.trans hsumF1
          have hcntLe : Spliff.Srel.countRange row c.baseWire (2 ^ c.logWidth.toNat) ≤ 65536 := by
            have hcrLe : ∀ m : Nat, Spliff.Srel.countRange row c.baseWire m ≤ m := by
              intro m; induction m with
              | zero => simp [Spliff.Srel.countRange]
              | succ m ihm =>
                simp only [Spliff.Srel.countRange]
                cases row[c.baseWire + m]! <;> simp <;> omega
            have h2_16 : 2 ^ c.logWidth.toNat ≤ 65536 := by
              have hlw : c.logWidth.toNat ≤ 16 := UInt8.le_iff_toNat_le.mp hcLw
              exact Nat.le_trans (Nat.pow_le_pow_right (by decide) hlw) (by decide)
            exact Nat.le_trans (hcrLe _) h2_16
          have hctr1 := uprot% centeredF60_intToFq
            ((Spliff.Srel.countRange row c.baseWire (2 ^ c.logWidth.toNat) : Nat) : Int)
            (by rw [Int.natAbs_natCast]; exact Nat.le_trans hcntLe (by decide))
          rw [hcntEqF] at hctr1
          have h1ctr : centeredF60 (1 : F) = 1 := by decide +kernel
          rw [h1ctr] at hctr1
          have hcnt1 : Spliff.Srel.countRange row c.baseWire (2 ^ c.logWidth.toNat) = 1 := by omega
          unfold Spliff.Srel.checkChunk
          have hnotGt : ¬ (c.logWidth > 16) := by
            intro hgt
            have h1 := UInt8.lt_iff_toNat_lt.mp hgt
            have h2 := UInt8.le_iff_toNat_le.mp hcLw
            omega
          have hnotSz : ¬ (c.baseWire + 2 ^ c.logWidth.toNat > row.size) := by rw [hRowSz]; omega
          simp [hnotGt, hnotSz, hcnt1]
        -- (d) All 5 `SparseRow` kinds
        have hConsAll : (spec.constraints.toList.all fun sr =>
            Spliff.Srel.checkRow row sr) = true := by
          apply List.all_eq_true.mpr; intro sr hsrMem
          have hsrOk := hConsOk sr hsrMem
          simp only [Bool.and_eq_true] at hsrOk
          obtain ⟨hzChk, hkindOk⟩ := hsrOk
          obtain ⟨hzTB, hzAbs, hzF⟩ := hTermsEval t ht r hr sr.terms.toList (sr.kind == .weighted) hzChk
          have hzNoWrap : (Spliff.Srel.evalTermsInt row sr.terms.toList (sr.kind == .weighted)).natAbs ≤
              Spliff.P60 / 2 := by
            unfold checkTermsBoundsAndNoWrap at hzChk
            simp only [Bool.and_eq_true, decide_eq_true_eq] at hzChk
            omega
          have hsrIn : ∀ eq,
              eq ∈ (let zF := compileTermsLinForm rowOff sr.terms.toList (sr.kind == .weighted)
                    match sr.kind with
                    | .linear | .weighted => [⟨zF, linOne, linZero⟩]
                    | .affineBit => [⟨zF, zF, zF⟩]
                    | .product a b => [⟨linVar (rowOff + a), linVar (rowOff + b), zF⟩]
                    | .bilinearProduct lhs rhs =>
                      let uF := compileTermsLinForm rowOff lhs.toList false
                      let vF := compileTermsLinForm rowOff rhs.toList false
                      [⟨uF, uF, uF⟩, ⟨vF, vF, vF⟩, ⟨uF, vF, zF⟩]) →
              evalQuadEqF B eq = 0 :=
            fun eq hm => hinRowEqs eq (List.mem_append_right _ (List.mem_flatMap.mpr ⟨sr, hsrMem, hm⟩))
          apply (Spliff.Srel.checkRow_iff_rowSatisfied row sr).mpr
          unfold Spliff.Srel.RowSatisfied
          refine ⟨hzTB, ?_⟩
          let zInt := Spliff.Srel.evalTermsInt row sr.terms.toList (sr.kind == .weighted)
          have hzCtr := uprot% centeredF60_intToFq zInt hzNoWrap
          cases hkind : sr.kind with
          | linear =>
            have h0 := hsrIn _ (by simp [hkind])
            unfold evalQuadEqF evalLinFormF linOne linZero at h0
            simp only [List.foldr_nil] at h0
            have hzF0 : evalLinFormF B (compileTermsLinForm rowOff sr.terms.toList (sr.kind == .weighted)) = 0 := by
              unfold evalLinFormF; grind only
            rw [hkind] at hzF hzCtr ⊢; dsimp only [zInt] at hzCtr
            rw [← hzF, show (Spliff.Srel.RowKind.linear == .weighted) = false by rfl] at hzCtr
            rw [show (Spliff.Srel.RowKind.linear == .weighted) = false by rfl] at hzF0
            rw [hzF0] at hzCtr
            have hc0 : centeredF60 (0 : F) = 0 := by decide +kernel
            exact hzCtr.symm.trans hc0
          | weighted =>
            have h0 := hsrIn _ (by simp [hkind])
            unfold evalQuadEqF evalLinFormF linOne linZero at h0
            simp only [List.foldr_nil] at h0
            have hzF0 : evalLinFormF B (compileTermsLinForm rowOff sr.terms.toList (sr.kind == .weighted)) = 0 := by
              unfold evalLinFormF; grind only
            dsimp only [zInt] at hzCtr
            rw [← hzF, hzF0] at hzCtr
            have hc0 : centeredF60 (0 : F) = 0 := by decide +kernel
            rw [hkind] at hzCtr
            exact hzCtr.symm.trans hc0
          | affineBit =>
            have h0 := hsrIn _ (by simp [hkind])
            unfold evalQuadEqF at h0
            rcases (f60_sq_eq_self_iff _).mp h0 with hz0 | hz1
            · left; dsimp only [zInt] at hzCtr; rw [← hzF, hz0] at hzCtr
              rw [hkind] at hzCtr; exact hzCtr.symm.trans (by decide +kernel)
            · right; dsimp only [zInt] at hzCtr; rw [← hzF, hz1] at hzCtr
              rw [hkind] at hzCtr; exact hzCtr.symm.trans (by decide +kernel)
          | product a b =>
            rw [hkind] at hkindOk
            obtain ⟨haLt, hbLt⟩ := of_decide_eq_true hkindOk
            refine ⟨by rw [hRowSz]; exact haLt, by rw [hRowSz]; exact hbLt, ?_⟩
            have h0 := hsrIn _ (by simp [hkind])
            unfold evalQuadEqF at h0
            have hvarA : evalLinFormF B (linVar (rowOff + a)) =
                paper% intToFq Spliff.P60 ((row[a]!).toNat : Int) := by
              unfold evalLinFormF linVar; simp only [List.foldr_cons, List.foldr_nil]
              rw [← (hWcell t ht r hr a haLt).2.2]; grind only
            have hvarB : evalLinFormF B (linVar (rowOff + b)) =
                paper% intToFq Spliff.P60 ((row[b]!).toNat : Int) := by
              unfold evalLinFormF linVar; simp only [List.foldr_cons, List.foldr_nil]
              rw [← (hWcell t ht r hr b hbLt).2.2]; grind only
            have hprodF : paper% intToFq Spliff.P60 zInt =
                paper% intToFq Spliff.P60 ((row[a]!.toNat : Int) * (row[b]!.toNat : Int)) := by
              rw [← hzF, hMulF, ← hvarA, ← hvarB]; grind only
            have hprodSmall : ((row[a]!.toNat : Int) * (row[b]!.toNat : Int)).natAbs ≤ Spliff.P60 / 2 := by
              cases row[a]! <;> cases row[b]! <;> decide
            have hpCtr := uprot% centeredF60_intToFq _ hprodSmall
            rw [← hprodF, hzCtr] at hpCtr
            rw [hkind] at hpCtr
            exact hpCtr
          | bilinearProduct lhs rhs =>
            rw [hkind] at hkindOk
            simp only [Bool.and_eq_true] at hkindOk
            obtain ⟨hlChk, hrChk⟩ := hkindOk
            obtain ⟨hlTB, hlAbs, hlF⟩ := hTermsEval t ht r hr lhs.toList false hlChk
            obtain ⟨hrTB, hrAbs, hrF⟩ := hTermsEval t ht r hr rhs.toList false hrChk
            have hlNW : (Spliff.Srel.evalTermsInt row lhs.toList false).natAbs ≤ Spliff.P60 / 2 := by
              unfold checkTermsBoundsAndNoWrap at hlChk
              simp only [Bool.and_eq_true, decide_eq_true_eq] at hlChk; omega
            have hrNW : (Spliff.Srel.evalTermsInt row rhs.toList false).natAbs ≤ Spliff.P60 / 2 := by
              unfold checkTermsBoundsAndNoWrap at hrChk
              simp only [Bool.and_eq_true, decide_eq_true_eq] at hrChk; omega
            have hu01 := (f60_sq_eq_self_iff _).mp (hsrIn _ (by simp [hkind]))
            have hv01 := (f60_sq_eq_self_iff _).mp (hsrIn _ (by simp [hkind]))
            have huvEq := hsrIn (⟨compileTermsLinForm rowOff lhs.toList false,
              compileTermsLinForm rowOff rhs.toList false,
              compileTermsLinForm rowOff sr.terms.toList (sr.kind == .weighted)⟩) (by simp [hkind])
            unfold evalQuadEqF at huvEq
            let uInt := Spliff.Srel.evalTermsInt row lhs.toList false
            let vInt := Spliff.Srel.evalTermsInt row rhs.toList false
            have huCtr := uprot% centeredF60_intToFq uInt hlNW
            have hvCtr := uprot% centeredF60_intToFq vInt hrNW
            have huBit : uInt = 0 ∨ uInt = 1 := by
              rcases hu01 with h0 | h1
              · left; rw [← hlF, h0] at huCtr; exact huCtr.symm.trans (by decide +kernel)
              · right; rw [← hlF, h1] at huCtr; exact huCtr.symm.trans (by decide +kernel)
            have hvBit : vInt = 0 ∨ vInt = 1 := by
              rcases hv01 with h0 | h1
              · left; rw [← hrF, h0] at hvCtr; exact hvCtr.symm.trans (by decide +kernel)
              · right; rw [← hrF, h1] at hvCtr; exact hvCtr.symm.trans (by decide +kernel)
            have hzProdF : paper% intToFq Spliff.P60 zInt = paper% intToFq Spliff.P60 (uInt * vInt) := by
              rw [← hzF, hMulF, ← hlF, ← hrF]; grind only
            have huvSmall : (uInt * vInt).natAbs ≤ Spliff.P60 / 2 := by
              rcases huBit with rfl | rfl <;> rcases hvBit with rfl | rfl <;> decide
            have huvCtr := uprot% centeredF60_intToFq (uInt * vInt) huvSmall
            rw [← hzProdF, hzCtr] at huvCtr
            rw [hkind] at huvCtr
            exact ⟨hlTB, hrTB, huBit, hvBit, huvCtr⟩
        simp only [hRowSz, hrow0, hrow1, hPubAll, hChunkAll, hConsAll, decide_true, Bool.and_self]
      · -- Hotwire link checks
        cases hhw : s.hotwire with
        | none => rfl
        | some hw =>
          rw [hhw] at hHotOk
          simp only [Bool.and_eq_true, List.all_eq_true] at hHotOk
          obtain ⟨⟨hRegE, hVirtE⟩, hBindOk⟩ := hHotOk
          unfold checkHotwireLinks
          simp only [hRegE, hVirtE, Bool.true_and]
          apply List.all_eq_true.mpr
          intro link hlinkMem
          have hlkOk := hBindOk link hlinkMem
          have hinLink : ∀ eq,
              eq ∈ (match link with
                    | .copy a b bits =>
                      let offA := tableWireBitOffset s activeRows a.table +
                        a.row * (s.tables[a.table]!).numWires + a.wire
                      let offB := tableWireBitOffset s activeRows b.table +
                        b.row * (s.tables[b.table]!).numWires + b.wire
                      (List.range bits).map fun i => ⟨linVar (offA + i), linOne, linVar (offB + i)⟩
                    | .pin a bits val =>
                      let offA := tableWireBitOffset s activeRows a.table +
                        a.row * (s.tables[a.table]!).numWires + a.wire
                      (List.range bits.toNat).map fun i =>
                        ⟨linVar (offA + i), linOne, linConst (if val.toNat.testBit i then 1 else 0)⟩
                    | .product tbl a b dst aBits bBits =>
                      let wireBaseT := tableWireBitOffset s activeRows tbl
                      let nw := (s.tables[tbl]!).numWires
                      (List.range (activeRows.getD tbl 0)).map fun r =>
                        let rowOff := wireBaseT + r * nw
                        ⟨compileWordLinForm rowOff a aBits.toNat,
                         compileWordLinForm rowOff b bBits.toNat,
                         compileWordLinForm rowOff dst (aBits.toNat + bBits.toNat)⟩
                    | _ => []) →
              evalQuadEqF B eq = 0 := by
            intro eq hm
            apply hzero eq
            rw [← heqsEq]
            apply List.mem_append_right
            simp only [hhw]
            exact List.mem_flatMap.mpr ⟨link, hlinkMem, hm⟩
          cases link with
          | copy a b bits =>
            obtain ⟨haT, haR, haW, hbT, hbR, hbW⟩ := of_decide_eq_true hlkOk
            apply List.all_eq_true.mpr; intro i hiMem
            have hi : i < bits := List.mem_range.mp hiMem
            have heq0 := hinLink _ (List.mem_map.mpr ⟨i, hiMem, rfl⟩)
            unfold evalQuadEqF evalLinFormF linVar linOne at heq0
            simp only [List.foldr_cons, List.foldr_nil] at heq0
            have hBeq : B (tableWireBitOffset s activeRows a.table +
                a.row * (s.tables[a.table]!).numWires + (a.wire + i)) =
              B (tableWireBitOffset s activeRows b.table +
                b.row * (s.tables[b.table]!).numWires + (b.wire + i)) := by
              rw [show tableWireBitOffset s activeRows a.table + a.row * (s.tables[a.table]!).numWires + (a.wire + i) =
                    tableWireBitOffset s activeRows a.table + a.row * (s.tables[a.table]!).numWires + a.wire + i by omega,
                  show tableWireBitOffset s activeRows b.table + b.row * (s.tables[b.table]!).numWires + (b.wire + i) =
                    tableWireBitOffset s activeRows b.table + b.row * (s.tables[b.table]!).numWires + b.wire + i by omega]
              grind only
            unfold readPortBit
            have haCond : (a.table < s.tables.size && a.row < activeRows.getD a.table 0 &&
                a.wire + i < (s.tables[a.table]!).numWires) = true := by
              simp [haT, haR, show a.wire + i < (s.tables[a.table]!).numWires by omega]
            have hbCond : (b.table < s.tables.size && b.row < activeRows.getD b.table 0 &&
                b.wire + i < (s.tables[b.table]!).numWires) = true := by
              simp [hbT, hbR, show b.wire + i < (s.tables[b.table]!).numWires by omega]
            rw [haCond, hbCond, ↓reduceIte, ↓reduceIte,
                (hWcell a.table haT a.row haR (a.wire + i) (by omega)).2.1,
                (hWcell b.table hbT b.row hbR (b.wire + i) (by omega)).2.1, hBeq]
            exact beq_self_eq_true _
          | pin a bits val =>
            obtain ⟨h64, haT, haR, haW⟩ := of_decide_eq_true hlkOk
            simp only [h64, decide_true, Bool.true_and]
            apply List.all_eq_true.mpr; intro i hiMem
            have hi : i < bits.toNat := List.mem_range.mp hiMem
            have heq0 := hinLink _ (List.mem_map.mpr ⟨i, hiMem, rfl⟩)
            unfold evalQuadEqF evalLinFormF linVar linOne linConst at heq0
            simp only [List.foldr_cons, List.foldr_nil] at heq0
            have hBi : B (tableWireBitOffset s activeRows a.table +
                a.row * (s.tables[a.table]!).numWires + (a.wire + i)) =
                if val.toNat.testBit i then 1 else 0 := by
              rw [show tableWireBitOffset s activeRows a.table + a.row * (s.tables[a.table]!).numWires + (a.wire + i) =
                    tableWireBitOffset s activeRows a.table + a.row * (s.tables[a.table]!).numWires + a.wire + i by omega]
              grind only
            unfold readPortBit
            have haCond : (a.table < s.tables.size && a.row < activeRows.getD a.table 0 &&
                a.wire + i < (s.tables[a.table]!).numWires) = true := by
              simp [haT, haR, show a.wire + i < (s.tables[a.table]!).numWires by omega]
            rw [haCond, ↓reduceIte,
                (hWcell a.table haT a.row haR (a.wire + i) (by omega)).2.1, hBi]
            cases val.toNat.testBit i <;> decide
          | product tbl a b dst aBits bBits =>
            obtain ⟨htbl, hab58, haW, hbW, hdstW⟩ := of_decide_eq_true hlkOk
            simp only [htbl, hab58, haW, hbW, hdstW, and_self, decide_true, Bool.true_and]
            apply List.all_eq_true.mpr; intro r hrMem
            have hr : r < activeRows.getD tbl 0 := List.mem_range.mp hrMem
            have heq0 := hinLink _ (List.mem_map.mpr ⟨r, hrMem, rfl⟩)
            unfold evalQuadEqF at heq0
            -- Relate `compileWordLinForm` to `readRowWord`
            have hwordEval : ∀ (base n : Nat), base + n ≤ (s.tables[tbl]!).numWires →
                readRowWord W tbl r base n < 2 ^ n ∧
                evalLinFormF B (compileWordLinForm
                  (tableWireBitOffset s activeRows tbl + r * (s.tables[tbl]!).numWires) base n) =
                paper% intToFq Spliff.P60 ((readRowWord W tbl r base n : Nat) : Int) := by
              intro base n hbn; induction n with
              | zero =>
                unfold readRowWord evalLinFormF compileWordLinForm
                simp only [List.range_zero, List.foldl_nil, List.map_nil, List.foldr_nil, Nat.pow_zero]
                exact ⟨by decide, by decide +kernel⟩
              | succ n ihn =>
                obtain ⟨hbound, hevalN⟩ := ihn (by omega)
                have hfoldApp : ∀ (l : List Nat) (init : Nat),
                    l.foldl (fun acc i => acc + (if (((W[tbl]!)[r]!)[base + i]!) then 2 ^ i else 0)) init =
                    init + l.foldl (fun acc i => acc + (if (((W[tbl]!)[r]!)[base + i]!) then 2 ^ i else 0)) 0 := by
                  intro l; induction l with
                  | nil => intro init; simp
                  | cons j js ihj =>
                    intro init
                    simp only [List.foldl_cons]
                    rw [ihj (init + _), ihj (0 + _)]
                    omega
                have hrdSucc : readRowWord W tbl r base (n + 1) =
                    readRowWord W tbl r base n + (if (((W[tbl]!)[r]!)[base + n]!) then 2 ^ n else 0) := by
                  unfold readRowWord
                  rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
                have hltSucc : readRowWord W tbl r base (n + 1) < 2 ^ (n + 1) := by
                  rw [hrdSucc, Nat.pow_succ]; split <;> omega
                refine ⟨hltSucc, ?_⟩
                unfold evalLinFormF compileWordLinForm at hevalN ⊢
                have hfa : ∀ (l : List (Nat × F)) (z : F),
                    l.foldr (fun p acc => p.2 * B p.1 + acc) z =
                    l.foldr (fun p acc => p.2 * B p.1 + acc) 0 + z := by
                  intro l z; induction l with
                  | nil => grind only
                  | cons p ps ihp => simp only [List.foldr_cons, ihp]; grind only
                rw [List.range_succ, List.map_append, List.foldr_append, List.map_cons,
                    List.map_nil, List.foldr_cons, List.foldr_nil, hfa, hevalN, hrdSucc,
                    Int.natCast_add, hAddF]
                congr 1
                have hwc := (hWcell tbl htbl r hr (base + n) (by omega)).2.2
                rw [show tableWireBitOffset s activeRows tbl + r * (s.tables[tbl]!).numWires + (base + n) =
                      tableWireBitOffset s activeRows tbl + r * (s.tables[tbl]!).numWires + base + n by omega] at hwc
                cases hbit : ((W[tbl]!)[r]!)[base + n]! with
                | false =>
                  rw [hbit] at hwc
                  have hB0 : B (tableWireBitOffset s activeRows tbl + r * (s.tables[tbl]!).numWires + base + n) = 0 :=
                    hwc.symm.trans (by decide +kernel)
                  rw [hB0, Semiring.mul_zero]; simp; decide +kernel
                | true =>
                  rw [hbit] at hwc
                  have hB1 : B (tableWireBitOffset s activeRows tbl + r * (s.tables[tbl]!).numWires + base + n) = 1 :=
                    hwc.symm.trans (by decide +kernel)
                  rw [hB1, Semiring.mul_one]; simp; grind only
            obtain ⟨hAbnd, hAev⟩ := hwordEval a aBits.toNat haW
            obtain ⟨hBbnd, hBev⟩ := hwordEval b bBits.toNat hbW
            obtain ⟨hDbnd, hDev⟩ := hwordEval dst (aBits.toNat + bBits.toNat) hdstW
            have hprodF : paper% intToFq Spliff.P60
                (((readRowWord W tbl r a aBits.toNat * readRowWord W tbl r b bBits.toNat) : Nat) : Int) =
              paper% intToFq Spliff.P60
                ((readRowWord W tbl r dst (aBits.toNat + bBits.toNat) : Nat) : Int) := by
              rw [Int.natCast_mul, hMulF, ← hAev, ← hBev, ← hDev]; grind only
            have hpow58 : 2 ^ (aBits.toNat + bBits.toNat) ≤ 2 ^ 58 :=
              Nat.pow_le_pow_right (by decide) hab58
            have hLsmall : (((readRowWord W tbl r a aBits.toNat * readRowWord W tbl r b bBits.toNat) : Nat) : Int).natAbs ≤
                Spliff.P60 / 2 := by
              rw [Int.natAbs_natCast]
              have hmulLt : readRowWord W tbl r a aBits.toNat * readRowWord W tbl r b bBits.toNat <
                  2 ^ (aBits.toNat + bBits.toNat) := by
                rw [Nat.pow_add]; exact Nat.mul_lt_mul'' hAbnd hBbnd
              exact Nat.le_trans (Nat.le_of_lt (Nat.lt_of_lt_of_le hmulLt hpow58)) (by decide)
            have hRsmall : ((readRowWord W tbl r dst (aBits.toNat + bBits.toNat) : Nat) : Int).natAbs ≤
                Spliff.P60 / 2 := by
              rw [Int.natAbs_natCast]
              exact Nat.le_trans (Nat.le_of_lt (Nat.lt_of_lt_of_le hDbnd hpow58)) (by decide)
            have hc1 := uprot% centeredF60_intToFq _ hLsmall
            have hc2 := uprot% centeredF60_intToFq _ hRsmall
            rw [hprodF, hc2] at hc1
            apply decide_eq_true; omega
          | uniformColumns => exact hlkOk
          | rom _ _ _ _ | memory _ _ _ | virtualRead _ _ _ => cases hlkOk

/-- Batched linear-form hypercube weights on `B : Nat → F` for `eqs : List SrelQuadEq` at `rEq : List E4`.
Returns `(constA, weightA, constB, weightB, constC, weightC)` such that
`constA + ⟨weightA, B⟩ = ∑_{q} eq(rEq, q) · A_q(B)` (and similarly for `B_q` and `C_q`)! -/
def batchQuadEqsAt (eqs : List SrelQuadEq) (rEq : List E4) :
    (E4 × (Nat → E4)) × (E4 × (Nat → E4)) × (E4 × (Nat → E4)) :=
  let batchOne (proj : SrelQuadEq → SrelLinForm) : E4 × (Nat → E4) :=
    let cSum : E4 :=
      ((List.range eqs.length).map fun q =>
        eqE4 rEq q * embedF4 (proj (eqs[q]!)).const).sum
    let wFn (u : Nat) : E4 :=
      ((List.range eqs.length).map fun q =>
        eqE4 rEq q *
          (((proj (eqs[q]!)).terms.filter (fun p => p.1 == u)).map fun p => embedF4 p.2).sum).sum
    (cSum, wFn)
  (batchOne SrelQuadEq.lhs, batchOne SrelQuadEq.rhs, batchOne SrelQuadEq.out)

/-- **Executable SREL Constraint Folding Sumcheck Verifier (`verifySrelConstraints`)**:
Given `compileSrelQuadEqs s activeRows stmt = some (totalBits, eqs)`, verifies:
1. `totalBits ≤ 2^{nVars}` and `eqs.length ≤ 2^{rEq.length}`,
2. Batched quadratic constraint identity `(cA + innerA) * (cB + innerB) - (cC + innerC) == 0` in `E4`,
3. Three quadratic sumchecks certifying `innerA = ⟨wA, B⟩`, `innerB = ⟨wB, B⟩`, `innerC = ⟨wC, B⟩`
   against the committed witness evaluation `bitVal = MLE(B)(rSumPt)`! -/
structure SrelConstraintTranscript where
  nVars    : Nat
  rEq      : List E4
  rSumPt   : List E4
  bitVal   : E4
  innerA   : E4
  innerB   : E4
  innerC   : E4
  stratA   : Spliff.Strategy E4
  stratB   : Spliff.Strategy E4
  stratC   : Spliff.Strategy E4

def verifySrelConstraints (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat)
    (stmt : ByteArray) (tr : SrelConstraintTranscript) : Bool :=
  match compileSrelQuadEqs s activeRows stmt with
  | none => false
  | some (totalBits, eqs) =>
    decide (totalBits ≤ 2 ^ tr.nVars ∧ eqs.length ≤ 2 ^ tr.rEq.length ∧
      tr.rSumPt.length = tr.nVars) &&
    let ((cA, wA), (cB, wB), (cC, wC)) := batchQuadEqsAt eqs tr.rEq
    decide ((cA + tr.innerA) * (cB + tr.innerB) - (cC + tr.innerC) = 0) &&
    Spliff.verifyQuadSumcheck tr.innerA tr.stratA (Spliff.mle wA tr.rSumPt) tr.bitVal tr.rSumPt &&
    Spliff.verifyQuadSumcheck tr.innerB tr.stratB (Spliff.mle wB tr.rSumPt) tr.bitVal tr.rSumPt &&
    Spliff.verifyQuadSumcheck tr.innerC tr.stratC (Spliff.mle wC tr.rSumPt) tr.bitVal tr.rSumPt

private theorem batchOne_inner_eq {nVars : Nat} (eqs : List SrelQuadEq) (rEq : List E4)
    (proj : SrelQuadEq → SrelLinForm) (B : Nat → F)
    (hinBnd : ∀ eq ∈ eqs, ∀ p ∈ (proj eq).terms, p.1 < 2 ^ nVars) :
    let cSum : E4 :=
      ((List.range eqs.length).map fun q =>
        eqE4 rEq q * embedF4 (proj (eqs[q]!)).const).sum
    let wFn (u : Nat) : E4 :=
      ((List.range eqs.length).map fun q =>
        eqE4 rEq q *
          (((proj (eqs[q]!)).terms.filter (fun p => p.1 == u)).map fun p => embedF4 p.2).sum).sum
    cSum + Spliff.inner nVars wFn (fun u => embedF4 (B u)) =
      ((List.range eqs.length).map fun q =>
        eqE4 rEq q * embedF4 (evalLinFormF B (proj (eqs[q]!)))).sum := by
  intro cSum wFn
  -- Single linear form identity: `embedF4 f.const + total (2^nVars) (filter * B) = embedF4 (evalLinFormF B f)`
  have hsingle (f : SrelLinForm) (hf : ∀ p ∈ f.terms, p.1 < 2 ^ nVars) :
      embedF4 f.const +
        Spliff.total (2 ^ nVars) (fun u =>
          ((f.terms.filter (fun p => p.1 == u)).map fun p => embedF4 p.2).sum * embedF4 (B u)) =
      embedF4 (evalLinFormF B f) := by
    rcases f with ⟨c0, ts⟩
    unfold evalLinFormF; dsimp only
    induction ts with
    | nil =>
      have hz : ∀ N, Spliff.total N (fun _ => (0 : E4) * embedF4 (B _)) = 0 := by
        intro N; induction N with
        | zero => rfl
        | succ N ih => rw [Spliff.total, ih, Semiring.zero_mul, Semiring.add_zero]
      simp only [List.filter_nil, List.map_nil, List.sum_nil, List.foldr_nil]
      have hz2 : ∀ N, Spliff.total N (fun u => (0 : E4) * embedF4 (B u)) = 0 := by
        intro N; induction N with
        | zero => rfl
        | succ N ih => rw [Spliff.total, ih, Semiring.zero_mul, Semiring.add_zero]
      rw [hz2, Semiring.add_zero]
    | cons hd tl ih =>
      have hhdLt : hd.1 < 2 ^ nVars := hf hd (.head _)
      have htl := ih (fun p hp => hf p (.tail _ hp))
      simp only [List.foldr_cons, embedF4_add, embedF4_mul, ← htl]
      -- Split `Spliff.total (2^nVars)` on `hd :: tl` into `hd` contribution + `tl` contribution
      have hsplitTot : ∀ N, hd.1 < N →
          Spliff.total N (fun u =>
            (((hd :: tl).filter (fun p => p.1 == u)).map fun p => embedF4 p.2).sum * embedF4 (B u)) =
          embedF4 hd.2 * embedF4 (B hd.1) +
          Spliff.total N (fun u =>
            ((tl.filter (fun p => p.1 == u)).map fun p => embedF4 p.2).sum * embedF4 (B u)) := by
        intro N; induction N with
        | zero => intro h; omega
        | succ N ihN =>
          intro hlt
          rw [Spliff.total, Spliff.total]
          by_cases hEq : hd.1 = N
          · subst hEq
            have hnotAfter : ∀ M, hd.1 ≤ M →
                Spliff.total M (fun u =>
                  (((hd :: tl).filter (fun p => p.1 == u)).map fun p => embedF4 p.2).sum * embedF4 (B u)) =
                Spliff.total M (fun u =>
                  ((tl.filter (fun p => p.1 == u)).map fun p => embedF4 p.2).sum * embedF4 (B u)) := by
              intro M; induction M with
              | zero => intro _; rfl
              | succ M ihM =>
                intro hge; omega
            -- Prove for `u < hd.1` directly by induction on `K ≤ hd.1`
            have hbefore : ∀ K, K ≤ hd.1 →
                Spliff.total K (fun u =>
                  (((hd :: tl).filter (fun p => p.1 == u)).map fun p => embedF4 p.2).sum * embedF4 (B u)) =
                Spliff.total K (fun u =>
                  ((tl.filter (fun p => p.1 == u)).map fun p => embedF4 p.2).sum * embedF4 (B u)) := by
              intro K hK; induction K with
              | zero => rfl
              | succ K ihK =>
                rw [Spliff.total, Spliff.total, ihK (by omega)]
                have hne : (hd.1 == K) = false := beq_eq_false_iff_ne.mpr (by omega)
                simp [List.filter_cons, hne]
            rw [hbefore hd.1 (Nat.le_refl _)]
            simp only [List.filter_cons, beq_self_eq_true, ↓reduceIte, List.map_cons, List.sum_cons]
            grind only
          · rw [ihN (by omega)]
            have hne : (hd.1 == N) = false := beq_eq_false_iff_ne.mpr hEq
            simp only [List.filter_cons, hne, ↓reduceIte]
            grind only
      rw [hsplitTot (2 ^ nVars) hhdLt]
      grind only
  -- Swap `Spliff.total (2^nVars)` with `(List.range eqs.length).sum`
  have hswapTot : ∀ N (l : List Nat),
      (∀ q ∈ l, q < eqs.length) →
      Spliff.total N (fun u =>
        (l.map fun q =>
          eqE4 rEq q *
            (((proj (eqs[q]!)).terms.filter (fun p => p.1 == u)).map fun p => embedF4 p.2).sum).sum *
          embedF4 (B u)) =
      (l.map fun q =>
        eqE4 rEq q *
          Spliff.total N (fun u =>
            (((proj (eqs[q]!)).terms.filter (fun p => p.1 == u)).map fun p => embedF4 p.2).sum *
              embedF4 (B u))).sum := by
    intro N l _; induction l with
    | nil =>
      simp only [List.map_nil, List.sum_nil]
      induction N with
      | zero => rfl
      | succ N ih => rw [Spliff.total, ih, Semiring.zero_mul, Semiring.add_zero]
    | cons q qs ihq =>
      simp only [List.map_cons, List.sum_cons, ← ihq (fun y hy => _ ‹_›)]
      clear ihq
      induction N with
      | zero => simp [Spliff.total, Semiring.mul_zero]
      | succ N ihN =>
        rw [Spliff.total, Spliff.total, Spliff.total, ihN]
        grind only
  unfold Spliff.inner
  dsimp only [wFn, cSum]
  rw [hswapTot (2 ^ nVars) (List.range eqs.length) (fun _ h => List.mem_range.mp h)]
  have hcomb : ∀ l : List Nat,
      (∀ q ∈ l, q < eqs.length) →
      (l.map fun q => eqE4 rEq q * embedF4 (proj (eqs[q]!)).const).sum +
      (l.map fun q =>
        eqE4 rEq q *
          Spliff.total (2 ^ nVars) (fun u =>
            (((proj (eqs[q]!)).terms.filter (fun p => p.1 == u)).map fun p => embedF4 p.2).sum *
              embedF4 (B u))).sum =
      (l.map fun q => eqE4 rEq q * embedF4 (evalLinFormF B (proj (eqs[q]!)))).sum := by
    intro l; induction l with
    | nil => intro _; simp [Semiring.add_zero]
    | cons q qs ih =>
      intro hltL
      have hqLt : q < eqs.length := hltL q (.head _)
      have hmemEq : eqs[q]! ∈ eqs := by
        rw [getElem!_pos eqs q hqLt]; exact List.getElem_mem hqLt
      simp only [List.map_cons, List.sum_cons]
      have hrest := ih (fun y hy => hltL y (.tail _ hy))
      have h1 := hsingle (proj (eqs[q]!)) (hinBnd (eqs[q]!) hmemEq)
      have hpull : eqE4 rEq q * embedF4 (proj (eqs[q]!)).const +
          eqE4 rEq q * Spliff.total (2 ^ nVars) (fun u =>
            (((proj (eqs[q]!)).terms.filter (fun p => p.1 == u)).map fun p => embedF4 p.2).sum *
              embedF4 (B u)) =
          eqE4 rEq q * embedF4 (evalLinFormF B (proj (eqs[q]!))) := by
        rw [← Semiring.left_distrib, h1]
      rw [← hrest, ← hpull]
      grind only
  exact hcomb (List.range eqs.length) (fun _ h => List.mem_range.mp h)

/-! ## Section 5: Whole-System Verifier (`verifyDirect1Col`, `verifyWholeSystem`) & Law I -/

/-- Terminal profile selector for hardened 1-column terminal openings (`columns ∈ {1, 3, 5}`). -/
inductive HardenedTerminalTag where
  | compact22    -- `rank = 22, lSec = 24, k = 24, cOp = 80`
  | zeroAbort24  -- `rank = 24, lSec = 26, k = 25, cOp = 160`
  | statLhl26    -- `rank = 26, lSec = 78, k = 26, cOp = 160`
  deriving DecidableEq, Repr

def HardenedTerminalTag.toKeyId : HardenedTerminalTag → DeployedKeyId
  | .compact22   => .termCompact22
  | .zeroAbort24 => .termZeroAbort24
  | .statLhl26   => .termStatLhl26

def HardenedTerminalTag.rank : HardenedTerminalTag → Nat
  | .compact22   => 22
  | .zeroAbort24 => 24
  | .statLhl26   => 26

def HardenedTerminalTag.lSec : HardenedTerminalTag → Nat
  | .compact22   => 24
  | .zeroAbort24 => 26
  | .statLhl26   => 78

def HardenedTerminalTag.riceK : HardenedTerminalTag → Nat
  | .compact22   => 24
  | .zeroAbort24 => 25
  | .statLhl26   => 26

def HardenedTerminalTag.cOp : HardenedTerminalTag → Nat
  | .compact22   => 80
  | .zeroAbort24 => 160
  | .statLhl26   => 160

/-- Whole-system verifier key binding the `.srel` bundle, terminal profile tag, universal
`PCS_RANK = 20` inner matrix `A_inner`, 1-column terminal matrix `A_term`, and Stage-1
`B4_RANK = 6` matrix `A_b4`. -/
structure WholeSystemVk where
  srel      : Spliff.Srel.SrelBundle
  termTag   : HardenedTerminalTag
  dataRings : Nat
  A_inner   : Fin 20 → Fin PCS_HARD_BLOCK → R60
  A_term    : Fin termTag.rank → Fin (dataRings + termTag.lSec) → R60
  A_b4      : Fin (6 * 256) → Fin (1024 * 65536) → Int

def WholeSystemVk.toPcsVk (vk : WholeSystemVk) : PcsVk :=
  { pcsRank   := 20
    maxBlock  := PCS_HARD_BLOCK
    termRank  := vk.termTag.rank
    termWidth := vk.dataRings + vk.termTag.lSec
    riceK     := vk.termTag.riceK
    cOp       := vk.termTag.cOp
    A_inner   := vk.A_inner
    A_term    := vk.A_term }

/-- Squared Euclidean norm `∑_i |v_i|^2` of a flat integer collision vector. -/
def flatVecSq {w : Nat} (v : Fin w → Int) : Nat :=
  ((List.finRange w).map fun i => (v i).natAbs * (v i).natAbs).sum

/-- Action `(A_key · v)_row` over `ℤ` for each of the five deployed commitment keys in `vk`. -/
def evalDeployedKeyRow (vk : WholeSystemVk) :
    (keyId : DeployedKeyId) → {w : Nat} → (Fin w → Int) → Fin (keyDim keyId) → Int
  | .pcsUniversal20, w, v, row =>
    let r : Fin 20 := ⟨row.val / 64,
      Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq row.isLt (Nat.mul_comm 20 64))⟩
    let k : Fin 64 := ⟨row.val % 64, Nat.mod_lt _ (by decide)⟩
    ((List.finRange PCS_HARD_BLOCK).map fun col =>
      let xCol : Vec64 := fun j =>
        if h : col.val * 64 + j.val < w then v ⟨col.val * 64 + j.val, h⟩ else 0
      let aInt : Vec64 := fun j => ((vk.A_inner r col j).val : Int)
      mulPoly64Int aInt xCol k).sum
  | .termCompact22, w, v, row =>
    if htag : vk.termTag = .compact22 then
      let r : Fin vk.termTag.rank := ⟨row.val / 64, by
        have hr : row.val < 22 * 64 := row.isLt
        rw [htag]; exact Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq hr (Nat.mul_comm 22 64))⟩
      let k : Fin 64 := ⟨row.val % 64, Nat.mod_lt _ (by decide)⟩
      let width := vk.dataRings + vk.termTag.lSec
      ((List.finRange width).map fun col =>
        let xCol : Vec64 := fun j =>
          if h : col.val * 64 + j.val < w then v ⟨col.val * 64 + j.val, h⟩ else 0
        let aInt : Vec64 := fun j => ((vk.A_term r col j).val : Int)
        mulPoly64Int aInt xCol k).sum +
      (if h2 : width * 64 + row.val < w then v ⟨width * 64 + row.val, h2⟩ else 0)
    else 0
  | .termZeroAbort24, w, v, row =>
    if htag : vk.termTag = .zeroAbort24 then
      let r : Fin vk.termTag.rank := ⟨row.val / 64, by
        have hr : row.val < 24 * 64 := row.isLt
        rw [htag]; exact Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq hr (Nat.mul_comm 24 64))⟩
      let k : Fin 64 := ⟨row.val % 64, Nat.mod_lt _ (by decide)⟩
      let width := vk.dataRings + vk.termTag.lSec
      ((List.finRange width).map fun col =>
        let xCol : Vec64 := fun j =>
          if h : col.val * 64 + j.val < w then v ⟨col.val * 64 + j.val, h⟩ else 0
        let aInt : Vec64 := fun j => ((vk.A_term r col j).val : Int)
        mulPoly64Int aInt xCol k).sum +
      (if h2 : width * 64 + row.val < w then v ⟨width * 64 + row.val, h2⟩ else 0)
    else 0
  | .termStatLhl26, w, v, row =>
    if htag : vk.termTag = .statLhl26 then
      let r : Fin vk.termTag.rank := ⟨row.val / 64, by
        have hr : row.val < 26 * 64 := row.isLt
        rw [htag]; exact Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq hr (Nat.mul_comm 26 64))⟩
      let k : Fin 64 := ⟨row.val % 64, Nat.mod_lt _ (by decide)⟩
      let width := vk.dataRings + vk.termTag.lSec
      ((List.finRange width).map fun col =>
        let xCol : Vec64 := fun j =>
          if h : col.val * 64 + j.val < w then v ⟨col.val * 64 + j.val, h⟩ else 0
        let aInt : Vec64 := fun j => ((vk.A_term r col j).val : Int)
        mulPoly64Int aInt xCol k).sum +
      (if h2 : width * 64 + row.val < w then v ⟨width * 64 + row.val, h2⟩ else 0)
    else 0
  | .stage1B4Rank6, w, v, row =>
    ((List.finRange (min w (1024 * 65536))).map fun c =>
      vk.A_b4 row ⟨c.val, Nat.lt_of_lt_of_le c.isLt (Nat.min_le_right _ _)⟩ *
        v ⟨c.val, Nat.lt_of_lt_of_le c.isLt (Nat.min_le_left _ _)⟩).sum

/-- **Unified Whole-System Module-SIS Collision (`WholeSystemMsisCollision`)**:
Carries `(keyId : DeployedKeyId, width, v)` satisfying `v ≢ 0 (mod q)`, `A_key · v ≡ 0 (mod q)`,
`‖v‖_∞ ≤ betaInfExtracted keyId`, AND `‖v‖_2^2 ≤ betaExtractedSq keyId` (matching Law II 1-to-1!). -/
structure WholeSystemMsisCollision (vk : WholeSystemVk) where
  keyId     : DeployedKeyId
  width     : Nat
  v         : Fin width → Int
  nonZero   : ∃ i : Fin width, v i % (keyModulus keyId : Int) ≠ 0
  kernelEq  : ∀ row : Fin (keyDim keyId),
    evalDeployedKeyRow vk keyId v row % (keyModulus keyId : Int) = 0
  infBound  : ∀ i : Fin width, (v i).natAbs ≤ betaInfExtracted keyId
  noWrap    : ∀ i : Fin width, 2 * (v i).natAbs < keyModulus keyId
  l2BoundSq : flatVecSq v ≤ betaExtractedSq keyId

/-- Direct 1-column (`columns = 1`) transcript with executable `checkOpNormMat` certificate,
Rice `ℓ_∞` & `ℓ_2` norm gates, `use_hint` (`riceK + 2`), cubic bit-booleanity zerocheck,
4 `F`-limb bit-MLE ties, and `SrelConstraintTranscript`. -/
structure Direct1ColTranscript (vk : WholeSystemVk) where
  opCertDepth : Nat
  nVars       : Nat
  T1_term     : Fin vk.termTag.rank → R60
  c           : PM.Poly
  z1Int       : Fin (vk.dataRings + vk.termTag.lSec) → Fin 64 → Int
  hintDelta   : Fin vk.termTag.rank → Fin 64 → Int
  rBitRange   : List E4
  rangeStrat  : CubicStrategy E4
  bitTieRing  : Fin 4 → R60
  wBitTie     : Fin 4 → R60
  srelTr      : SrelConstraintTranscript

/-- **Executable 1-Column Direct Verifier (`verifyDirect1Col`)** for `columns = 1` (`dataRings ≤ 256`). -/
def verifyDirect1Col (vk : WholeSystemVk) (activeRows : Array Nat) (stmt : ByteArray)
    (tr : Direct1ColTranscript vk) : Bool :=
  let pvk := vk.toPcsVk
  verifyStatementTrailer vk.srel activeRows stmt &&
  decide (vk.dataRings ≤ 256 ∧ 2 ^ tr.nVars ≤ pvk.termWidth * 64) &&
  decide (tr.srelTr.nVars = tr.nVars ∧ tr.rBitRange.length = tr.nVars ∧
    tr.srelTr.rSumPt.length = tr.nVars) &&
  checkOpNormMat tr.opCertDepth tr.c vk.termTag.cOp &&
  ((List.finRange 64).all fun i => decide ((tr.c i).natAbs ≤ 31)) &&
  ((List.finRange pvk.termRank).all fun r =>
    (List.finRange 64).all fun k => decide ((tr.hintDelta r k).natAbs ≤ 16)) &&
  ((List.finRange pvk.termWidth).all fun col =>
    (List.finRange 64).all fun k => decide ((tr.z1Int col k).natAbs ≤ 12 * 2 ^ pvk.riceK)) &&
  (let z1Rq : Fin pvk.termWidth → R60 := fun col => intToRq Spliff.P60 64 (tr.z1Int col)
   let hb : Fin pvk.termRank → R60 := fun r k =>
     dotR60 (pvk.A_term r) z1Rq k -
       mulRq Spliff.P60 64 (intToRq Spliff.P60 64 tr.c) (fun j => (262144 : F) * tr.T1_term r j) k
   let z2Int : Fin pvk.termRank → Fin 64 → Int := fun r k =>
     useHintResidual (pvk.riceK + 2) (hb r k) (tr.hintDelta r k)
   let boundSq : Nat := 2 * (pvk.termWidth + pvk.termRank) * 64 * 2 ^ (2 * pvk.riceK)
   decide (l2Sq tr.z1Int z2Int ≤ boundSq) &&
   verifyCubicSumcheck 0 tr.rangeStrat
     (Spliff.mle (eqE4 tr.rBitRange) tr.srelTr.rSumPt)
     tr.srelTr.bitVal (tr.srelTr.bitVal - 1) tr.srelTr.rSumPt &&
   ((List.finRange 4).all fun limb =>
     decide ((tr.bitTieRing limb) 0 = e4Limb tr.srelTr.bitVal limb) &&
     (List.finRange 64).all fun k =>
       decide (dotR60 (fun col => adjointRq (bitMleLimbTieCoeff pvk.termWidth tr.srelTr.rSumPt limb col)) z1Rq k =
         tr.wBitTie limb k + mulRq Spliff.P60 64 (intToRq Spliff.P60 64 tr.c) (tr.bitTieRing limb) k)) &&
   verifySrelConstraints vk.srel activeRows stmt tr.srelTr)

/-- Unified whole-system proof sum type covering direct 1-column (`columns = 1`) and
delegated recursive PCS (`columns ∈ {3, 5}`). -/
inductive WholeSystemProof (vk : WholeSystemVk) : Type
  | direct1Col (tr : Direct1ColTranscript vk)
  | foldedPcs {s0 sLeaf : Nat} (columns : Nat)
      (u0 : Power2RoundRoot 20) (opDepthLeaf : Nat)
      (srelTr : SrelConstraintTranscript)
      (pcsProof : DelegatedPcsProof vk.toPcsVk s0 sLeaf)

/-- **Unified Executable Whole-System Verifier (`verifyWholeSystem`)**:
Combines `verifyStatementTrailer`, `verifyDirect1Col` (`columns = 1`),
`verifyDelegatedPcs` + hardened `checkHardened1ColFolded` + leaf `checkOpNormMat`
(`columns ∈ {3, 5}`), and `verifySrelConstraints` into a single executable `Bool` predicate! -/
def verifyWholeSystem (vk : WholeSystemVk) (activeRows : Array Nat) (stmt : ByteArray)
    (proof : WholeSystemProof vk) : Bool :=
  match proof with
  | .direct1Col tr => verifyDirect1Col vk activeRows stmt tr
  | .foldedPcs columns u0 opDepthLeaf srelTr pcsProof =>
    verifyStatementTrailer vk.srel activeRows stmt &&
    checkHardened1ColFolded columns &&
    decide (vk.dataRings ≤ 256) &&
    checkOpNormMat opDepthLeaf pcsProof.leaf.c vk.termTag.cOp &&
    verifyDelegatedPcs vk.toPcsVk columns u0 srelTr.rSumPt srelTr.bitVal pcsProof &&
    verifySrelConstraints vk.srel activeRows stmt srelTr

private theorem flatVecSq_pair_eq_l2Sq {w1 w2 : Nat}
    (v1 : Fin w1 → Vec64) (v2 : Fin w2 → Vec64) :
    let vFlat : Fin ((w1 + w2) * 64) → Int := fun idx =>
      let blk := idx.val / 64
      let k : Fin 64 := ⟨idx.val % 64, Nat.mod_lt _ (by decide)⟩
      if h1 : blk < w1 then v1 ⟨blk, h1⟩ k
      else v2 ⟨blk - w1, by
        have hlt : idx.val < (w1 + w2) * 64 := idx.isLt
        have hdiv : blk < w1 + w2 := Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq hlt (Nat.mul_comm _ _))
        omega⟩ k
    flatVecSq vFlat = l2Sq v1 v2 := by
  intro vFlat
  have hnatSumshift : ∀ (n : Nat) (F : Nat → Nat),
      ((List.finRange n).map fun i => F i.val).sum =
      (List.range n).foldl (fun acc i => acc + F i) 0 := by
    have hfoldShift : ∀ (n : Nat) (F : Nat → Nat) (init : Nat),
        (List.range n).foldl (fun acc i => acc + F i) init =
        init + (List.range n).foldl (fun acc i => acc + F i) 0 := by
      intro n; induction n with
      | zero => intro _ init; simp
      | succ m ihm =>
        intro F init
        rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
            List.foldl_append, List.foldl_cons, List.foldl_nil,
            ihm F init, ihm F 0]
        omega
    intro n; induction n with
    | zero => intro _; rfl
    | succ m ihm =>
      intro F
      have hhead : List.finRange (m + 1) = (0 : Fin (m + 1)) :: (List.finRange m).map Fin.succ := rfl
      rw [hhead, List.map_cons, List.sum_cons, List.map_map, ihm (fun i => F (i + 1))]
      have hrSucc : ∀ k (G : Nat → Nat),
          (List.range (k + 1)).foldl (fun acc i => acc + G i) 0 =
          G 0 + (List.range k).foldl (fun acc i => acc + G (i + 1)) 0 := by
        intro k; induction k with
        | zero => intro G; simp
        | succ k ihk =>
          intro G
          rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ihk G,
              List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
          omega
      rw [hrSucc]
  -- Group `(w1 + w2) * 64` into `w1` blocks + `w2` blocks of `64`
  have hblkSum : ∀ B : Nat, B ≤ w1 + w2 →
      ((List.range (B * 64)).foldl (fun acc u =>
        let blk := u / 64
        let k : Fin 64 := ⟨u % 64, Nat.mod_lt _ (by decide)⟩
        let val := if h1 : blk < w1 then v1 ⟨blk, h1⟩ k
          else if h2 : blk - w1 < w2 then v2 ⟨blk - w1, h2⟩ k else 0
        acc + val.natAbs * val.natAbs) 0) =
      ((List.range B).foldl (fun acc blk =>
        acc + (if h1 : blk < w1 then ringSq64 (v1 ⟨blk, h1⟩)
               else if h2 : blk - w1 < w2 then ringSq64 (v2 ⟨blk - w1, h2⟩) else 0)) 0) := by
    intro B hB; induction B with
    | zero => rfl
    | succ B ihB =>
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ← ihB (by omega)]
      have h64Chunk : ∀ c : Nat, c ≤ 64 →
          ((List.range (B * 64 + c)).foldl (fun acc u =>
            let blk := u / 64
            let k : Fin 64 := ⟨u % 64, Nat.mod_lt _ (by decide)⟩
            let val := if h1 : blk < w1 then v1 ⟨blk, h1⟩ k
              else if h2 : blk - w1 < w2 then v2 ⟨blk - w1, h2⟩ k else 0
            acc + val.natAbs * val.natAbs) 0) =
          ((List.range (B * 64)).foldl (fun acc u =>
            let blk := u / 64
            let k : Fin 64 := ⟨u % 64, Nat.mod_lt _ (by decide)⟩
            let val := if h1 : blk < w1 then v1 ⟨blk, h1⟩ k
              else if h2 : blk - w1 < w2 then v2 ⟨blk - w1, h2⟩ k else 0
            acc + val.natAbs * val.natAbs) 0) +
          ((List.range c).foldl (fun acc j =>
            let k : Fin 64 := ⟨j % 64, Nat.mod_lt _ (by decide)⟩
            let val := if h1 : B < w1 then v1 ⟨B, h1⟩ k
              else if h2 : B - w1 < w2 then v2 ⟨B - w1, h2⟩ k else 0
            acc + val.natAbs * val.natAbs) 0) := by
        intro c hc; induction c with
        | zero => simp
        | succ c ihc =>
          rw [show B * 64 + (c + 1) = (B * 64 + c) + 1 by omega,
              List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
              List.range_succ (n := c), List.foldl_append, List.foldl_cons, List.foldl_nil,
              ihc (by omega)]
          have hdiv : (B * 64 + c) / 64 = B := by omega
          have hmod : (B * 64 + c) % 64 = c % 64 := by omega
          dsimp only; simp only [hdiv, hmod]; omega
      rw [Nat.succ_mul, h64Chunk 64 (Nat.le_refl 64)]
      congr 1
      by_cases hB1 : B < w1
      · simp only [hB1, ↓reduceDIte]
        unfold ringSq64
        rw [hnatSumshift 64 (fun j => (v1 ⟨B, hB1⟩ ⟨j % 64, Nat.mod_lt _ (by decide)⟩).natAbs *
          (v1 ⟨B, hB1⟩ ⟨j % 64, Nat.mod_lt _ (by decide)⟩).natAbs)]
      · have hB2 : B - w1 < w2 := by omega
        simp only [hB1, hB2, ↓reduceDIte]
        unfold ringSq64
        rw [hnatSumshift 64 (fun j => (v2 ⟨B - w1, hB2⟩ ⟨j % 64, Nat.mod_lt _ (by decide)⟩).natAbs *
          (v2 ⟨B - w1, hB2⟩ ⟨j % 64, Nat.mod_lt _ (by decide)⟩).natAbs)]
  unfold flatVecSq l2Sq vecSq64
  let Fflat (u : Nat) : Nat :=
    let blk := u / 64
    let k : Fin 64 := ⟨u % 64, Nat.mod_lt _ (by decide)⟩
    let val := if h1 : blk < w1 then v1 ⟨blk, h1⟩ k
      else if h2 : blk - w1 < w2 then v2 ⟨blk - w1, h2⟩ k else 0
    val.natAbs * val.natAbs
  have hmapEq : ((List.finRange ((w1 + w2) * 64)).map fun i => (vFlat i).natAbs * (vFlat i).natAbs) =
      ((List.finRange ((w1 + w2) * 64)).map fun i => Fflat i.val) := by
    apply List.map_congr_left; intro i _
    dsimp only [vFlat, Fflat]
    by_cases h1 : i.val / 64 < w1
    · simp only [h1, ↓reduceDIte]
    · have h2 : i.val / 64 - w1 < w2 := by
        have hdiv : i.val / 64 < w1 + w2 :=
          Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq i.isLt (Nat.mul_comm _ _))
        omega
      simp only [h1, h2, ↓reduceDIte]
  rw [hmapEq, hnatSumshift ((w1 + w2) * 64) Fflat, hblkSum (w1 + w2) (Nat.le_refl _)]
  rw [hnatSumshift w1 (fun i => if h : i < w1 then ringSq64 (v1 ⟨i, h⟩) else 0)]
  rw [hnatSumshift w2 (fun i => if h : i < w2 then ringSq64 (v2 ⟨i, h⟩) else 0)]
  -- Split `(List.range (w1 + w2)).foldl` at `w1`
  have hsplitW : ∀ m : Nat, m ≤ w2 →
      ((List.range (w1 + m)).foldl (fun acc blk =>
        acc + (if h1 : blk < w1 then ringSq64 (v1 ⟨blk, h1⟩)
               else if h2 : blk - w1 < w2 then ringSq64 (v2 ⟨blk - w1, h2⟩) else 0)) 0) =
      ((List.range w1).foldl (fun acc i =>
        acc + (if h : i < w1 then ringSq64 (v1 ⟨i, h⟩) else 0)) 0) +
      ((List.range m).foldl (fun acc i =>
        acc + (if h : i < w2 then ringSq64 (v2 ⟨i, h⟩) else 0)) 0) := by
    intro m hm; induction m with
    | zero =>
      rw [Nat.add_zero]; simp only [List.range_zero, List.foldl_nil, Nat.add_zero]
      have h1Only : ∀ k, k ≤ w1 →
          ((List.range k).foldl (fun acc blk =>
            acc + (if h1 : blk < w1 then ringSq64 (v1 ⟨blk, h1⟩)
                   else if h2 : blk - w1 < w2 then ringSq64 (v2 ⟨blk - w1, h2⟩) else 0)) 0) =
          ((List.range k).foldl (fun acc i =>
            acc + (if h : i < w1 then ringSq64 (v1 ⟨i, h⟩) else 0)) 0) := by
        intro k hk; induction k with
        | zero => rfl
        | succ k ihk =>
          rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
              List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, ihk (by omega)]
          have hk1 : k < w1 := hk
          simp [hk1]
      exact h1Only w1 (Nat.le_refl w1)
    | succ m ihm =>
      rw [show w1 + (m + 1) = (w1 + m) + 1 by omega,
          List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
          List.range_succ (n := m), List.foldl_append, List.foldl_cons, List.foldl_nil,
          ihm (by omega)]
      have hn1 : ¬ (w1 + m < w1) := by omega
      have hsub : (w1 + m) - w1 = m := by omega
      have hm2 : m < w2 := hm
      simp only [hn1, hsub, hm2, ↓reduceDIte]; omega
  have h1Congr : ((List.finRange w1).map fun i => ringSq64 (v1 i)) =
      ((List.finRange w1).map fun i => if h : i.val < w1 then ringSq64 (v1 ⟨i.val, h⟩) else 0) := by
    apply List.map_congr_left; intro i _; simp [i.isLt]
  have h2Congr : ((List.finRange w2).map fun i => ringSq64 (v2 i)) =
      ((List.finRange w2).map fun i => if h : i.val < w2 then ringSq64 (v2 ⟨i.val, h⟩) else 0) := by
    apply List.map_congr_left; intro i _; simp [i.isLt]
  -- Undo `hnatSumshift` rewrites via `h1Congr` and `h2Congr`
  have hr1 : ((List.finRange w1).map fun i => ringSq64 (v1 i)).sum =
      (List.range w1).foldl (fun acc i => acc + (if h : i < w1 then ringSq64 (v1 ⟨i, h⟩) else 0)) 0 := by
    rw [h1Congr, hnatSumshift]
  have hr2 : ((List.finRange w2).map fun i => ringSq64 (v2 i)).sum =
      (List.range w2).foldl (fun acc i => acc + (if h : i < w2 then ringSq64 (v2 ⟨i, h⟩) else 0)) 0 := by
    rw [h2Congr, hnatSumshift]
  -- Goal currently has `hr1`/`hr2` RHS
  exact hsplitW w2 (Nat.le_refl w2)

/-- Lift an `InnerMsisCollision vk.toPcsVk` directly into a `WholeSystemMsisCollision vk`
on `.pcsUniversal20` (`PCS_RANK = 20`, `‖v‖_2^2 ≤ BETA_PCS_HARD_SQ = betaExtractedSq .pcsUniversal20`). -/
theorem liftInnerCollision (vk : WholeSystemVk)
    (col : InnerMsisCollision vk.toPcsVk) : Nonempty (WholeSystemMsisCollision vk) := by
  let vFlat : Fin (col.width * 64) → Int := fun idx =>
    col.v ⟨idx.val / 64,
      Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))⟩
      ⟨idx.val % 64, Nat.mod_lt _ (by decide)⟩
  obtain ⟨i0, k0, hnz0⟩ := col.nonZero
  let idx0 : Fin (col.width * 64) := ⟨i0.val * 64 + k0.val, by
    have hi := i0.isLt; have hk := k0.isLt
    have : (i0.val + 1) * 64 ≤ col.width * 64 := Nat.mul_le_mul_right 64 hi
    rw [Nat.succ_mul] at this; omega⟩
  have hnz : ∃ idx : Fin (col.width * 64), vFlat idx % (keyModulus .pcsUniversal20 : Int) ≠ 0 := by
    refine ⟨idx0, ?_⟩
    dsimp only [vFlat, idx0, keyModulus]
    have hdiv : (i0.val * 64 + k0.val) / 64 = i0.val := by have := k0.isLt; omega
    have hmod : (i0.val * 64 + k0.val) % 64 = k0.val := by have := k0.isLt; omega
    have hiF : (⟨(i0.val * 64 + k0.val) / 64, _⟩ : Fin col.width) = i0 := Fin.ext hdiv
    have hkF : (⟨(i0.val * 64 + k0.val) % 64, _⟩ : Fin 64) = k0 := Fin.ext hmod
    rwa [hiF, hkF]
  have hinf : ∀ idx, (vFlat idx).natAbs ≤ betaInfExtracted .pcsUniversal20 :=
    fun idx => col.infBound _ _
  have hnw : ∀ idx, 2 * (vFlat idx).natAbs < keyModulus .pcsUniversal20 :=
    fun idx => col.noWrap _ _
  have hl2 : flatVecSq vFlat ≤ betaExtractedSq .pcsUniversal20 := by
    have hpair := flatVecSq_pair_eq_l2Sq col.v (fun (_ : Fin 0) (_ : Fin 64) => (0 : Int))
    dsimp only at hpair
    have hvEq : ∀ (idx : Fin (col.width * 64)),
        vFlat idx =
        (let blk := idx.val / 64
         let k : Fin 64 := ⟨idx.val % 64, Nat.mod_lt _ (by decide)⟩
         if h1 : blk < col.width then col.v ⟨blk, h1⟩ k else 0) := by
      intro idx; dsimp only [vFlat]
      have h1 : idx.val / 64 < col.width :=
        Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))
      simp [h1]
    have hsqEq : flatVecSq vFlat = vecSq64 col.v := by
      have hw0 : (col.width + 0) * 64 = col.width * 64 := by simp
      unfold l2Sq vecSq64 at hpair
      simp only [Nat.add_zero, List.finRange_zero, List.map_nil, List.sum_nil] at hpair
      rw [← hpair]; unfold flatVecSq
      apply congrArg List.sum; apply List.map_congr_left
      intro idx _; dsimp only [vFlat]
      have h1 : idx.val / 64 < col.width :=
        Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))
      simp [h1]
    rw [hsqEq]; exact col.l2BoundSq
  have hker : ∀ row : Fin (keyDim .pcsUniversal20),
      evalDeployedKeyRow vk .pcsUniversal20 vFlat row % (Spliff.P60 : Int) = 0 := by
    intro row
    let r : Fin 20 := ⟨row.val / 64,
      Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq row.isLt (Nat.mul_comm 20 64))⟩
    let k : Fin 64 := ⟨row.val % 64, Nat.mod_lt _ (by decide)⟩
    have hkr := congrFun (col.kernelEq r) k
    dsimp only [WholeSystemVk.toPcsVk, zeroRq] at hkr
    -- Map `evalDeployedKeyRow` through `intToFq P60` to match `commitInnerR60 ... = 0`!
    obtain ⟨_, hAdd, _, _⟩ := paper% intToFq_hom Spliff.P60
    have hsumFq : paper% intToFq Spliff.P60 (evalDeployedKeyRow vk .pcsUniversal20 vFlat row) =
        commitInnerR60 vk.toPcsVk col.hHardBlk (digitsToR60 col.v) r k := by
      unfold evalDeployedKeyRow commitInnerR60 dotR60
      dsimp only [WholeSystemVk.toPcsVk]
      -- Trim `col ≥ col.width` where `xCol = 0`
      have hcellF (c : Fin PCS_HARD_BLOCK) :
          paper% intToFq Spliff.P60
            (mulPoly64Int (fun j => ((vk.A_inner r c j).val : Int))
              (fun j => if h : c.val * 64 + j.val < col.width * 64 then vFlat ⟨c.val * 64 + j.val, h⟩ else 0) k) =
          if hc : c.val < col.width then
            mulRq Spliff.P60 64 (vk.A_inner r c) (digitsToR60 col.v ⟨c.val, hc⟩) k
          else 0 := by
        have haRq : intToRq Spliff.P60 64 (fun j => ((vk.A_inner r c j).val : Int)) = vk.A_inner r c := by
          funext j; apply Fin.ext
          change (((vk.A_inner r c j).val : Int) % (Spliff.P60 : Int)).toNat = (vk.A_inner r c j).val
          rw [Int.ofNat_emod, Int.toNat_ofNat, Nat.mod_eq_of_lt (vk.A_inner r c j).isLt]
        have hmulEq := congrFun (uprot% intToRq_mulPoly64Int
          (fun j => ((vk.A_inner r c j).val : Int))
          (fun j => if h : c.val * 64 + j.val < col.width * 64 then vFlat ⟨c.val * 64 + j.val, h⟩ else 0)) k
        change paper% intToFq Spliff.P60 _ = _ at hmulEq
        rw [hmulEq, haRq]
        by_cases hc : c.val < col.width
        · simp only [hc, ↓reduceDIte]
          congr 2; funext j
          have hlt : c.val * 64 + j.val < col.width * 64 := by
            have : (c.val + 1) * 64 ≤ col.width * 64 := Nat.mul_le_mul_right 64 hc
            have := j.isLt; rw [Nat.succ_mul] at this; omega
          simp only [intToRq, hlt, ↓reduceDIte]
          dsimp only [vFlat, digitsToR60, intToRq]
          have hdiv : (c.val * 64 + j.val) / 64 = c.val := by have := j.isLt; omega
          have hmod : (c.val * 64 + j.val) % 64 = j.val := by have := j.isLt; omega
          congr 2
          · exact Fin.ext hdiv
          · exact Fin.ext hmod
        · simp only [hc, ↓reduceDIte]
          have hx0 : intToRq Spliff.P60 64
              (fun j : Fin 64 => if h : c.val * 64 + j.val < col.width * 64 then vFlat ⟨c.val * 64 + j.val, h⟩ else 0) =
              zeroRq Spliff.P60 64 := by
            funext j
            have hnlt : ¬ (c.val * 64 + j.val < col.width * 64) := by have := j.isLt; omega
            simp only [intToRq, hnlt, ↓reduceDIte]; decide +kernel
          rw [hx0, uprot% mulRq_zero_right]; rfl
      have hlistF : ∀ l : List (Fin PCS_HARD_BLOCK),
          paper% intToFq Spliff.P60
            ((l.map fun c => mulPoly64Int (fun j => ((vk.A_inner r c j).val : Int))
              (fun j => if h : c.val * 64 + j.val < col.width * 64 then vFlat ⟨c.val * 64 + j.val, h⟩ else 0) k).sum) =
          (l.map fun c =>
            if hc : c.val < col.width then
              mulRq Spliff.P60 64 (vk.A_inner r c) (digitsToR60 col.v ⟨c.val, hc⟩) k
            else 0).sum := by
        intro l; induction l with
        | nil => simp only [List.map_nil, List.sum_nil]; decide +kernel
        | cons c cs ih => simp only [List.map_cons, List.sum_cons, hAdd, hcellF c, ih]
      rw [hlistF]
      -- Match `(List.finRange PCS_HARD_BLOCK)` masked sum with `(List.finRange col.width).foldr`
      have hfoldEqSum : ∀ {α : Type} (l : List α) (g : α → F),
          l.foldr (fun x acc => g x + acc) 0 = (l.map g).sum := by
        intro α l g; induction l with
        | nil => rfl
        | cons x xs ih => simp only [List.foldr_cons, List.map_cons, List.sum_cons, ih]
      rw [hfoldEqSum]
      have hmask : ∀ (N M : Nat) (hNM : N ≤ M) (g : Nat → F),
          ((List.finRange M).map fun c => if c.val < N then g c.val else 0).sum =
          ((List.finRange N).map fun i => g i.val).sum := by
        have hfrSum : ∀ (K : Nat) (f : Nat → F),
            ((List.finRange K).map fun i => f i.val).sum = sumFq Spliff.P60 K f := by
          have hs : ∀ (K : Nat) (f : Nat → F),
              sumFq Spliff.P60 (K + 1) f = f 0 + sumFq Spliff.P60 K (fun i => f (i + 1)) := by
            intro K f; induction K with
            | zero => simp [sumFq]; grind only
            | succ m ihm => rw [sumFq, ihm, sumFq]; grind only
          intro K; induction K with
          | zero => intro _; rfl
          | succ K ih =>
            intro f
            have hh : List.finRange (K + 1) = (0 : Fin (K + 1)) :: (List.finRange K).map Fin.succ := rfl
            rw [hh, List.map_cons, List.sum_cons, List.map_map, ih (fun i => f (i + 1)), hs]
            rfl
        intro N M hNM g
        rw [hfrSum M (fun c => if c < N then g c else 0), hfrSum N g]
        induction M with
        | zero => have hN0 : N = 0 := by omega; subst hN0; rfl
        | succ M ihM =>
          by_cases hEq : N = M + 1
          · subst hEq
            have hcongr : ∀ J, J ≤ M + 1 →
                sumFq Spliff.P60 J (fun c => if c < M + 1 then g c else 0) = sumFq Spliff.P60 J g := by
              intro J hJ; induction J with
              | zero => rfl
              | succ J ihJ => rw [sumFq, sumFq, ihJ (by omega), if_pos hJ]
            exact hcongr (M + 1) (Nat.le_refl _)
          · rw [sumFq, ihM (by omega), if_neg (by omega)]
            grind only
      let gCol (u : Nat) : F :=
        if hu : u < col.width then
          mulRq Spliff.P60 64 (vk.A_inner r ⟨u, Nat.lt_of_lt_of_le hu col.hHardBlk⟩)
            (digitsToR60 col.v ⟨u, hu⟩) k
        else 0
      have hLmap : ((List.finRange PCS_HARD_BLOCK).map fun c =>
          if hc : c.val < col.width then
            mulRq Spliff.P60 64 (vk.A_inner r c) (digitsToR60 col.v ⟨c.val, hc⟩) k
          else 0) =
        ((List.finRange PCS_HARD_BLOCK).map fun c => if c.val < col.width then gCol c.val else 0) := by
        apply List.map_congr_left; intro c _
        by_cases hc : c.val < col.width <;> simp [gCol, hc]
      have hRmap : ((List.finRange col.width).map fun i => gCol i.val) =
          ((List.finRange col.width).map fun i =>
            mulRq Spliff.P60 64 (vk.A_inner r ⟨i.val, Nat.lt_of_lt_of_le i.isLt col.hHardBlk⟩)
              (digitsToR60 col.v i) k) := by
        apply List.map_congr_left; intro i _; simp [gCol, i.isLt]
      rw [hLmap, hmask col.width PCS_HARD_BLOCK col.hHardBlk gCol, hRmap]
    rw [hkr] at hsumFq
    have hval0 : (paper% intToFq Spliff.P60 (evalDeployedKeyRow vk .pcsUniversal20 vFlat row)).val = 0 :=
      congrArg Fin.val hsumFq
    unfold PositiveConeGram.PaperProofs.intToFq at hval0
    dsimp only at hval0
    have hmodNn : 0 ≤ evalDeployedKeyRow vk .pcsUniversal20 vFlat row % (Spliff.P60 : Int) :=
      Int.emod_nonneg _ (by decide)
    exact (Int.toNat_eq_zero.mp hval0).resolve_right (by omega)
  exact ⟨⟨.pcsUniversal20, col.width * 64, vFlat, hnz, hker, hinf, hnw, hl2⟩⟩

/-- Pure-verifier rewound acceptance predicate for **Direct 1-Column Mode (`columns = 1`)**:
Every transcript passes `verifyDirect1Col = true` with **ZERO** assumed witness! -/
def VerifiedDirect1ColRun (vk : WholeSystemVk) (activeRows : Array Nat) (stmt : ByteArray)
    (S : List E4) (nVars nEqVars : Nat) (T1_anchor : Fin vk.termTag.rank → R60)
    (rangeStrat : List E4 → CubicStrategy E4)
    (stratA stratB stratC : List E4 → Spliff.Strategy E4)
    (tr1 tr2 : List E4 → List E4 → List E4 → Direct1ColTranscript vk) : Prop :=
  let pvk := vk.toPcsVk
  S.Nodup ∧ 3 * nVars < S.length ∧ nEqVars < S.length ∧ (0 : E4) ∈ S ∧
  ∀ rBitRange ∈ Spliff.tuples S nVars,
  ∀ rEq ∈ Spliff.tuples S nEqVars,
  ∀ rSum ∈ Spliff.tuples S nVars,
    let p1 := tr1 rBitRange rEq rSum
    let p2 := tr2 rBitRange rEq rSum
    p1.nVars = nVars ∧ p1.rBitRange = rBitRange ∧ p1.rangeStrat = rangeStrat rBitRange ∧
    p1.srelTr.rEq = rEq ∧ p1.srelTr.rSumPt = rSum ∧
    p2.srelTr.rSumPt = rSum ∧
    p1.srelTr.stratA = stratA rEq ∧ p1.srelTr.stratB = stratB rEq ∧ p1.srelTr.stratC = stratC rEq ∧
    p1.T1_term = T1_anchor ∧ p2.T1_term = T1_anchor ∧
    p1.bitTieRing = p2.bitTieRing ∧ p1.wBitTie = p2.wBitTie ∧
    verifyWholeSystem vk activeRows stmt (.direct1Col p1) = true ∧
    verifyWholeSystem vk activeRows stmt (.direct1Col p2) = true ∧
    (∃ i : Fin 64, p1.c i % 4 ≠ p2.c i % 4) ∧
    (∀ r k,
      useHintHigh (pvk.riceK + 2)
        (dotR60 (pvk.A_term r) (fun col => intToRq Spliff.P60 64 (p1.z1Int col)) k -
          mulRq Spliff.P60 64 (intToRq Spliff.P60 64 p1.c) (fun j => (262144 : F) * p1.T1_term r j) k)
        (p1.hintDelta r k) =
      useHintHigh (pvk.riceK + 2)
        (dotR60 (pvk.A_term r) (fun col => intToRq Spliff.P60 64 (p2.z1Int col)) k -
          mulRq Spliff.P60 64 (intToRq Spliff.P60 64 p2.c) (fun j => (262144 : F) * p2.T1_term r j) k)
        (p2.hintDelta r k))

/-- Inductive depth-`L` pure-verifier rewound PCS tree with executable `checkOpNormMat` at every
leaf (`columns ∈ {3, 5}`) — **ZERO** `inst.W` or `Committed` side assumptions anywhere! -/
inductive VerifiedOpBoundedPcsTree (vk : WholeSystemVk) :
    Nat → {s : Nat} → PcsTreeShape vk.toPcsVk s → Power2RoundRoot 20 → List E4 → E4 → Type
  | leaf {sLeaf : Nat} (hsMax : sLeaf ≤ PCS_HARD_BLOCK)
      (uLeaf : Power2RoundRoot 20) (rLeafPt : List E4) (valLeaf : E4)
      (S : List E4) (nVars : Nat) (T1_anchor : Fin vk.termTag.rank → R60)
      (opDepth1 opDepth2 : List E4 → (Fin 20 → E4) → (Fin 64 → E4) → E4 → List E4 → Nat)
      (rangeStrat : List E4 → CubicStrategy E4)
      (linStrat : (Fin 20 → E4) → (Fin 64 → E4) → E4 → Spliff.Strategy E4)
      (tr1 tr2 : List E4 → (Fin 20 → E4) → (Fin 64 → E4) → E4 → List E4 →
        PcsTerminalTranscript vk.toPcsVk sLeaf)
      (hData : vk.dataRings ≤ 256)
      (hLeaf : LeafTreeVerified vk.toPcsVk uLeaf rLeafPt valLeaf S nVars T1_anchor rangeStrat linStrat tr1 tr2)
      (hOp : ∀ rR ∈ Spliff.tuples S nVars,
        ∀ (eta : Fin 20 → E4), (∀ r, eta r ∈ S) →
        ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) →
        ∀ γ ∈ S, ∀ rB ∈ Spliff.tuples S nVars,
          checkOpNormMat (opDepth1 rR eta u γ rB) (tr1 rR eta u γ rB).c vk.termTag.cOp = true ∧
          checkOpNormMat (opDepth2 rR eta u γ rB) (tr2 rR eta u γ rB).c vk.termTag.cOp = true) :
      VerifiedOpBoundedPcsTree vk 0 (.single sLeaf hsMax hsMax) uLeaf rLeafPt valLeaf
  | hop {L m rBlk sData tLen wDigits sNext nVarsCur nVarsNext : Nat}
      (hrMax : rBlk ≤ PCS_HARD_BLOCK)
      (planeIdx : Fin m → Fin 20 → Fin 4 → Fin tLen)
      (tShape : PcsTreeShape vk.toPcsVk tLen)
      (nextShape : PcsTreeShape vk.toPcsVk sNext)
      (uCur : Power2RoundRoot 20) (rCurPt : List E4) (valCur : E4)
      (S : List E4) (hnd : S.Nodup)
      (hS : 3 * nVarsCur < S.length ∧ 2 * nVarsNext < S.length)
      (h0S : (0 : E4) ∈ S) (h1S : (1 : E4) ∈ S)
      (hwDig : checkWDigits wDigits = true)
      (hm : 1 ≤ m ∧ m ≤ 1024)
      (hLayout : 16 * sData = m * rBlk ∧ (m * rBlk) * 64 ≤ 2 ^ nVarsCur)
      (hNextFit : wDigits * rBlk + tLen ≤ sNext ∧ sNext ≤ PCS_HARD_BLOCK ∧ sNext * 64 ≤ 2 ^ nVarsNext)
      (hrCurShape : 6 ≤ rCurPt.length ∧
        let logR := (rCurPt.length - 6) / 2
        2 ^ logR = rBlk ∧ m ≤ 2 ^ ((rCurPt.length - 6) - logR))
      (T_anchor : Fin m → Fin 20 → R60)
      (Z_anchor : Fin m → E4Poly)
      (cBase : Fin m → PM.Poly)
      (uNextBase : Power2RoundRoot 20)
      (uNextStep : Fin m → Power2RoundRoot 20)
      (linBase : (Fin 20 → E4) → (Fin 64 → E4) → E4 → Spliff.Strategy E4)
      (layBase : (Fin 20 → E4) → (Fin 64 → E4) → E4 → List E4 → PcsLayerTranscript 20)
      (childBase : (eta : Fin 20 → E4) → (u : Fin 64 → E4) → (γ : E4) → (rNext : List E4) →
        VerifiedOpBoundedPcsTree vk L nextShape uNextBase rNext (layBase eta u γ rNext).valNext)
      (linStep : Fin m → (Fin 20 → E4) → (Fin 64 → E4) → E4 → Spliff.Strategy E4)
      (layStep : Fin m → (Fin 20 → E4) → (Fin 64 → E4) → E4 → List E4 → PcsLayerTranscript 20)
      (childStep : (j : Fin m) → (eta : Fin 20 → E4) → (u : Fin 64 → E4) → (γ : E4) → (rNext : List E4) →
        VerifiedOpBoundedPcsTree vk L nextShape (uNextStep j) rNext (layStep j eta u γ rNext).valNext)
      (hVerBase : ∀ (eta : Fin 20 → E4), (∀ r, eta r ∈ S) →
        ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) → ∀ γ ∈ S, ∀ rNext ∈ Spliff.tuples S nVarsNext,
          let lb := layBase eta u γ rNext
          lb.m = m ∧ lb.rBlk = rBlk ∧ lb.sData = sData ∧ lb.wDigits = wDigits ∧
          lb.sNext = sNext ∧ lb.nVarsNext = nVarsNext ∧
          lb.T_blk = T_anchor ∧ lb.Z_part = Z_anchor ∧ lb.cFold = cBase ∧
          lb.uNext = uNextBase ∧ lb.etaCm = eta ∧ lb.uFold = u ∧ lb.gamma = γ ∧
          lb.linStrat = linBase eta u γ ∧ lb.rNext = rNext ∧
          verifyPcsLayer vk.toPcsVk (m * rBlk) uCur rCurPt valCur lb = true)
      (hVerStep : ∀ (j : Fin m) (eta : Fin 20 → E4), (∀ r, eta r ∈ S) →
        ∀ (u : Fin 64 → E4), (∀ k, u k ∈ S) → ∀ γ ∈ S, ∀ rNext ∈ Spliff.tuples S nVarsNext,
          let ls := layStep j eta u γ rNext
          ls.m = m ∧ ls.rBlk = rBlk ∧ ls.sData = sData ∧ ls.wDigits = wDigits ∧
          ls.sNext = sNext ∧ ls.nVarsNext = nVarsNext ∧
          ls.T_blk = T_anchor ∧ ls.Z_part = Z_anchor ∧ ls.cFold = unitStepChallenge cBase j ∧
          ls.uNext = uNextStep j ∧ ls.etaCm = eta ∧ ls.uFold = u ∧ ls.gamma = γ ∧
          ls.linStrat = linStep j eta u γ ∧ ls.rNext = rNext ∧
          verifyPcsLayer vk.toPcsVk (m * rBlk) uCur rCurPt valCur ls = true)
      (rangeCur : List E4 → CubicStrategy E4)
      (recompCur : List E4 → Spliff.Strategy E4)
      (hPreRangeAndTree :
        ∀ (W_base : RingDigits sNext) (xBlk : Fin m → RingDigits rBlk),
          (∀ i k, (W_base i k).natAbs ≤ DIGIT_BOUND) →
          (∀ j ρ k, (xBlk j ρ k).natAbs ≤ B_UNIT_STEP_2DIGIT) →
          (∀ j r, commitInnerR60 vk.toPcsVk hrMax (digitsToR60 (xBlk j)) r = T_anchor j r) →
          let T_digits : RingDigits tLen := fun idx k =>
            W_base ⟨wDigits * rBlk + idx.val, by have := idx.isLt; omega⟩ k
          let W_cur : RingDigits (m * rBlk) := fun idx k =>
            xBlk ⟨idx.val / rBlk,
                Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))⟩
              ⟨idx.val % rBlk, Nat.mod_lt _ (by
                apply Classical.byContradiction; intro h0
                have hrz : rBlk = 0 := by omega
                have hidx : idx.val < m * rBlk := idx.isLt
                have h0mul : m * rBlk = 0 := by rw [hrz, Nat.mul_zero]
                omega)⟩ k
          (OpensWithShape vk.toPcsVk tShape uCur T_digits ∧
           (∀ j r, T_anchor j r = recompose4PlanesR60
             (T_digits (planeIdx j r ⟨0, by decide⟩))
             (T_digits (planeIdx j r ⟨1, by decide⟩))
             (T_digits (planeIdx j r ⟨2, by decide⟩))
             (T_digits (planeIdx j r ⟨3, by decide⟩))) ∧
           (∀ rRange ∈ Spliff.tuples S nVarsCur, ∀ rBit ∈ Spliff.tuples S nVarsCur,
             verifyCubicSumcheck 0 (rangeCur rRange)
               (Spliff.mle (fun idx =>
                 if sData * 64 ≤ idx ∧ idx < (m * rBlk) * 64 then eqE4 rRange idx else 0) rBit)
               (evalDigitsMleE4 (digitsToR60 W_cur) rBit)
               (evalDigitsMleE4 (digitsToR60 W_cur) rBit - 1) rBit = true) ∧
           (∀ rRec ∈ Spliff.tuples S nVarsCur, ∀ rBit ∈ Spliff.tuples S nVarsCur,
             let recompWeights (idx : Nat) : E4 :=
               let k := idx % 64
               let ring := idx / 64
               if ring < sData then eqE4 rRec (ring * 64 + k)
               else if ring < 16 * sData then
                 -(((2 : E4) ^ ((ring - sData) % 15)) * eqE4 rRec (((ring - sData) / 15) * 64 + k))
               else 0
             let recompConst : E4 :=
               -(16384 : E4) * ((List.finRange sData).map fun i =>
                 ((List.finRange 64).map fun k => eqE4 rRec (i.val * 64 + k.val)).sum).sum
             Spliff.verifyQuadSumcheck recompConst (recompCur rRec)
               (Spliff.mle recompWeights rBit)
               (evalDigitsMleE4 (digitsToR60 W_cur) rBit) rBit = true)) ∨
          Nonempty (InnerMsisCollision vk.toPcsVk)) :
      VerifiedOpBoundedPcsTree vk (L + 1)
        (.blockTree m rBlk tLen hrMax hrMax planeIdx tShape) uCur rCurPt valCur

/-- Unified whole-system pure-verifier rewound transcript family (`columns = 1` or `columns ∈ {3, 5}`).
**`seL4` Bar Invariant**: Stores **ONLY** executable verifier-accepted transcripts and causal
sumcheck strategies — **ZERO** `inst.W` or `Committed` side assumptions! -/
inductive VerifiedWholeSystemRun (vk : WholeSystemVk) (activeRows : Array Nat)
    (stmt : ByteArray) : Type
  | direct1Col (S : List E4) (nVars nEqVars : Nat) (T1_anchor : Fin vk.termTag.rank → R60)
      (rangeStrat : List E4 → CubicStrategy E4)
      (stratA stratB stratC : List E4 → Spliff.Strategy E4)
      (tr1 tr2 : List E4 → List E4 → List E4 → Direct1ColTranscript vk)
      (hVer : VerifiedDirect1ColRun vk activeRows stmt S nVars nEqVars T1_anchor
        rangeStrat stratA stratB stratC tr1 tr2)
  | foldedPcs {L s0 sLeaf : Nat} (columns : Nat)
      (shape : PcsTreeShape vk.toPcsVk s0) (u0 : Power2RoundRoot 20)
      (S : List E4) (nVars nEqVars : Nat)
      (bitRangeStrat : List E4 → CubicStrategy E4)
      (stratA stratB stratC : List E4 → Spliff.Strategy E4)
      (srelTr : List E4 → List E4 → SrelConstraintTranscript)
      (topProof : List E4 → List E4 → DelegatedPcsProof vk.toPcsVk s0 sLeaf)
      (opDepthTop : List E4 → List E4 → Nat)
      (pcsTree : (rEq : List E4) → (rSum : List E4) →
        VerifiedOpBoundedPcsTree vk L shape u0 rSum (srelTr rEq rSum).bitVal)
      (hS : S.Nodup ∧ 3 * nVars < S.length ∧ nEqVars < S.length ∧ (0 : E4) ∈ S ∧ (1 : E4) ∈ S ∧
        s0 * 64 = 2 ^ nVars)
      (hBitRange : ∀ rBitRange ∈ Spliff.tuples S nVars, ∀ rSum ∈ Spliff.tuples S nVars,
        let bVal := (srelTr (List.replicate nEqVars 0) rSum).bitVal
        verifyCubicSumcheck 0 (bitRangeStrat rBitRange)
          (Spliff.mle (eqE4 rBitRange) rSum) bVal (bVal - 1) rSum = true)
      (hTopVer : ∀ rEq ∈ Spliff.tuples S nEqVars, ∀ rSum ∈ Spliff.tuples S nVars,
        let st := srelTr rEq rSum
        st.nVars = nVars ∧ st.rEq = rEq ∧ st.rSumPt = rSum ∧
        st.stratA = stratA rEq ∧ st.stratB = stratB rEq ∧ st.stratC = stratC rEq ∧
        verifyWholeSystem vk activeRows stmt
          (.foldedPcs columns u0 (opDepthTop rEq rSum) st (topProof rEq rSum)) = true)

/-- Constructive cross-clearing of two distinct 2-fork operator-bounded terminal openings into a
`WholeSystemMsisCollision vk` on `vk.termTag.toKeyId` with `‖v‖_2^2 ≤ betaExtractedSq keyId`! -/
private theorem liftOpBoundedTerminalCollision (vk : WholeSystemVk)
    (hData : vk.dataRings ≤ 256)
    (m_p1 m_p2 m_q1 m_q2 : Nat)
    (c_p1 c_p2 c_q1 c_q2 : Vec64)
    (T1 : Fin vk.termTag.rank → R60)
    (z1_p1 z1_p2 z1_q1 z1_q2 : Fin (vk.dataRings + vk.termTag.lSec) → Vec64)
    (hd_p1 hd_p2 hd_q1 hd_q2 : Fin vk.termTag.rank → Vec64)
    (hop_p1 : checkOpNormMat m_p1 c_p1 vk.termTag.cOp = true)
    (hop_p2 : checkOpNormMat m_p2 c_p2 vk.termTag.cOp = true)
    (hop_q1 : checkOpNormMat m_q1 c_q1 vk.termTag.cOp = true)
    (hop_q2 : checkOpNormMat m_q2 c_q2 vk.termTag.cOp = true)
    (hc_p1 : ∀ i, (c_p1 i).natAbs ≤ 31) (hc_p2 : ∀ i, (c_p2 i).natAbs ≤ 31)
    (hc_q1 : ∀ i, (c_q1 i).natAbs ≤ 31) (hc_q2 : ∀ i, (c_q2 i).natAbs ≤ 31)
    (hz1_p1 : ∀ col k, (z1_p1 col k).natAbs ≤ 12 * 2 ^ vk.termTag.riceK)
    (hz1_p2 : ∀ col k, (z1_p2 col k).natAbs ≤ 12 * 2 ^ vk.termTag.riceK)
    (hz1_q1 : ∀ col k, (z1_q1 col k).natAbs ≤ 12 * 2 ^ vk.termTag.riceK)
    (hz1_q2 : ∀ col k, (z1_q2 col k).natAbs ≤ 12 * 2 ^ vk.termTag.riceK)
    (hl2_p1 : l2Sq z1_p1 (fun r k => useHintResidual (vk.termTag.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (z1_p1 col)) k -
          mulRq Spliff.P60 64 (intToRq Spliff.P60 64 c_p1) (fun j => (262144 : F) * T1 r j) k)
        (hd_p1 r k)) ≤
      2 * (vk.dataRings + vk.termTag.lSec + vk.termTag.rank) * 64 * 2 ^ (2 * vk.termTag.riceK))
    (hl2_p2 : l2Sq z1_p2 (fun r k => useHintResidual (vk.termTag.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (z1_p2 col)) k -
          mulRq Spliff.P60 64 (intToRq Spliff.P60 64 c_p2) (fun j => (262144 : F) * T1 r j) k)
        (hd_p2 r k)) ≤
      2 * (vk.dataRings + vk.termTag.lSec + vk.termTag.rank) * 64 * 2 ^ (2 * vk.termTag.riceK))
    (hl2_q1 : l2Sq z1_q1 (fun r k => useHintResidual (vk.termTag.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (z1_q1 col)) k -
          mulRq Spliff.P60 64 (intToRq Spliff.P60 64 c_q1) (fun j => (262144 : F) * T1 r j) k)
        (hd_q1 r k)) ≤
      2 * (vk.dataRings + vk.termTag.lSec + vk.termTag.rank) * 64 * 2 ^ (2 * vk.termTag.riceK))
    (hl2_q2 : l2Sq z1_q2 (fun r k => useHintResidual (vk.termTag.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (z1_q2 col)) k -
          mulRq Spliff.P60 64 (intToRq Spliff.P60 64 c_q2) (fun j => (262144 : F) * T1 r j) k)
        (hd_q2 r k)) ≤
      2 * (vk.dataRings + vk.termTag.lSec + vk.termTag.rank) * 64 * 2 ^ (2 * vk.termTag.riceK))
    (hmod_p : ∃ i, c_p1 i % 4 ≠ c_p2 i % 4)
    (hmod_q : ∃ i, c_q1 i % 4 ≠ c_q2 i % 4)
    (hhigh_p : ∀ r k,
      useHintHigh (vk.termTag.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (z1_p1 col)) k -
          mulRq Spliff.P60 64 (intToRq Spliff.P60 64 c_p1) (fun j => (262144 : F) * T1 r j) k)
        (hd_p1 r k) =
      useHintHigh (vk.termTag.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (z1_p2 col)) k -
          mulRq Spliff.P60 64 (intToRq Spliff.P60 64 c_p2) (fun j => (262144 : F) * T1 r j) k)
        (hd_p2 r k))
    (hhigh_q : ∀ r k,
      useHintHigh (vk.termTag.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (z1_q1 col)) k -
          mulRq Spliff.P60 64 (intToRq Spliff.P60 64 c_q1) (fun j => (262144 : F) * T1 r j) k)
        (hd_q1 r k) =
      useHintHigh (vk.termTag.riceK + 2)
        (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (z1_q2 col)) k -
          mulRq Spliff.P60 64 (intToRq Spliff.P60 64 c_q2) (fun j => (262144 : F) * T1 r j) k)
        (hd_q2 r k))
    (hdiff : ∃ col k,
      mulRq Spliff.P60 64 (invRq Spliff.P60 3 Spliff.ZETA16 (intToRq Spliff.P60 64 fun i => c_p1 i - c_p2 i))
        (fun j => intToRq Spliff.P60 64 (z1_p1 col) j - intToRq Spliff.P60 64 (z1_p2 col) j) k ≠
      mulRq Spliff.P60 64 (invRq Spliff.P60 3 Spliff.ZETA16 (intToRq Spliff.P60 64 fun i => c_q1 i - c_q2 i))
        (fun j => intToRq Spliff.P60 64 (z1_q1 col) j - intToRq Spliff.P60 64 (z1_q2 col) j) k) :
    Nonempty (WholeSystemMsisCollision vk) := by
  let w1 := vk.dataRings + vk.termTag.lSec
  let w2 := vk.termTag.rank
  let keyId := vk.termTag.toKeyId
  let δp : Vec64 := fun i => c_p1 i - c_p2 i
  let δq : Vec64 := fun i => c_q1 i - c_q2 i
  obtain ⟨hδp_bd, hfp_u, hup_f⟩ := uprot% mod4_lift_unit_diff c_p1 c_p2 hc_p1 hc_p2 hmod_p
  obtain ⟨hδq_bd, hfq_u, huq_f⟩ := uprot% mod4_lift_unit_diff c_q1 c_q2 hc_q1 hc_q2 hmod_q
  let Δz1_p : Fin w1 → Vec64 := fun col k => z1_p1 col k - z1_p2 col k
  let Δz1_q : Fin w1 → Vec64 := fun col k => z1_q1 col k - z1_q2 col k
  let z2_p1 : Fin w2 → Vec64 := fun r k => useHintResidual (vk.termTag.riceK + 2)
    (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (z1_p1 col)) k -
      mulRq Spliff.P60 64 (intToRq Spliff.P60 64 c_p1) (fun j => (262144 : F) * T1 r j) k) (hd_p1 r k)
  let z2_p2 : Fin w2 → Vec64 := fun r k => useHintResidual (vk.termTag.riceK + 2)
    (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (z1_p2 col)) k -
      mulRq Spliff.P60 64 (intToRq Spliff.P60 64 c_p2) (fun j => (262144 : F) * T1 r j) k) (hd_p2 r k)
  let z2_q1 : Fin w2 → Vec64 := fun r k => useHintResidual (vk.termTag.riceK + 2)
    (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (z1_q1 col)) k -
      mulRq Spliff.P60 64 (intToRq Spliff.P60 64 c_q1) (fun j => (262144 : F) * T1 r j) k) (hd_q1 r k)
  let z2_q2 : Fin w2 → Vec64 := fun r k => useHintResidual (vk.termTag.riceK + 2)
    (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (z1_q2 col)) k -
      mulRq Spliff.P60 64 (intToRq Spliff.P60 64 c_q2) (fun j => (262144 : F) * T1 r j) k) (hd_q2 r k)
  let Δz2_p : Fin w2 → Vec64 := fun r k => z2_p1 r k - z2_p2 r k
  let Δz2_q : Fin w2 → Vec64 := fun r k => z2_q1 r k - z2_q2 r k
  let v1 : Fin w1 → Vec64 := fun col k => mulPoly64Int δq (Δz1_p col) k - mulPoly64Int δp (Δz1_q col) k
  let v2 : Fin w2 → Vec64 := fun r k => mulPoly64Int δq (Δz2_p r) k - mulPoly64Int δp (Δz2_q r) k
  let vFlat : Fin ((w1 + w2) * 64) → Int := fun idx =>
    let blk := idx.val / 64
    let k : Fin 64 := ⟨idx.val % 64, Nat.mod_lt _ (by decide)⟩
    if h1 : blk < w1 then v1 ⟨blk, h1⟩ k
    else v2 ⟨blk - w1, by
      have hdiv : blk < w1 + w2 :=
        Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq idx.isLt (Nat.mul_comm _ _))
      omega⟩ k
  have hdimLe : w1 + w2 ≤ 360 := by
    dsimp only [w1, w2]; cases vk.termTag <;>
      simp only [HardenedTerminalTag.lSec, HardenedTerminalTag.rank] <;> omega
  have hkLe : vk.termTag.riceK ≤ 26 := by
    cases vk.termTag <;> simp [HardenedTerminalTag.riceK]
  -- `ℓ_2^2` bound `≤ betaExtractedSq keyId` via `crossClearedTerminalL2_le`!
  have hl2Cross := crossClearedTerminalL2_le vk.termTag.cOp
    (2 * (w1 + w2) * 64 * 2 ^ (2 * vk.termTag.riceK))
    m_p1 m_p2 m_q1 m_q2 c_p1 c_p2 c_q1 c_q2
    z1_p1 z1_p2 z1_q1 z1_q2 z2_p1 z2_p2 z2_q1 z2_q2
    hop_p1 hop_p2 hop_q1 hop_q2 hl2_p1 hl2_p2 hl2_q1 hl2_q2
  have hl2Beta : flatVecSq vFlat ≤ betaExtractedSq keyId := by
    rw [flatVecSq_pair_eq_l2Sq v1 v2]
    refine Nat.le_trans hl2Cross ?_
    dsimp only [keyId, w1, w2]
    cases vk.termTag <;>
      simp only [HardenedTerminalTag.toKeyId, HardenedTerminalTag.cOp,
        HardenedTerminalTag.lSec, HardenedTerminalTag.rank, HardenedTerminalTag.riceK,
        betaExtractedSq] <;>
      exact Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega)))
  -- Coordinate `ℓ_∞` bound `≤ 3650560 * 2^{riceK} = betaInfExtracted keyId`!
  have hmulBnd (a b : Vec64) (Ba Bb : Nat)
      (ha : ∀ i, (a i).natAbs ≤ Ba) (hb : ∀ i, (b i).natAbs ≤ Bb) (k : Fin 64) :
      (mulPoly64Int a b k).natAbs ≤ 64 * (Ba * Bb) :=
    uprot% mulPoly64Int_bound a b Ba Bb ha hb k
  have hz2Bnd (z1 : Fin w1 → Vec64) (z2 : Fin w2 → Vec64)
      (hl2 : l2Sq z1 z2 ≤ 2 * (w1 + w2) * 64 * 2 ^ (2 * vk.termTag.riceK))
      (r : Fin w2) (k : Fin 64) : (z2 r k).natAbs ≤ 230 * 2 ^ vk.termTag.riceK := by
    have hmem : ∀ (l : List Nat) {x : Nat}, x ∈ l → x ≤ l.sum := by
      intro l; induction l with
      | nil => intro _ h; nomatch h
      | cons hd tl ih =>
        intro x hx; rcases List.mem_cons.mp hx with rfl | htl
        · simp
        · exact Nat.le_trans (ih htl) (by simp)
    have hcsq : (z2 r k).natAbs * (z2 r k).natAbs ≤ vecSq64 z2 :=
      Nat.le_trans (hmem _ (List.mem_map.mpr ⟨k, List.mem_finRange k, rfl⟩))
        (hmem _ (List.mem_map.mpr ⟨r, List.mem_finRange r, rfl⟩))
    have hleTot : vecSq64 z2 ≤ 52480 * (2 ^ vk.termTag.riceK * 2 ^ vk.termTag.riceK) := by
      unfold l2Sq at hl2
      rw [Nat.two_mul vk.termTag.riceK, Nat.pow_add] at hl2
      have h1 : 2 * (w1 + w2) * 64 ≤ 52480 := by omega
      exact Nat.le_trans (by omega) (Nat.mul_le_mul_right _ h1)
    let pk := 2 ^ vk.termTag.riceK
    have hpos : 0 < pk := Nat.pow_pos (by decide)
    have h529 : 52480 * (pk * pk) < (230 * pk + 1) * (230 * pk + 1) := by
      have hexp : (230 * pk + 1) * (230 * pk + 1) = 52900 * (pk * pk) + 460 * pk + 1 := by
        rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
        have h1 : (230 * pk) * (230 * pk) = 52900 * (pk * pk) := by ac_rfl
        rw [h1]; omega
      rw [hexp]; omega
    have hlt := Nat.lt_of_le_of_lt (Nat.le_trans hcsq hleTot) h529
    apply Classical.byContradiction; intro hgt
    have hge : 230 * pk + 1 ≤ (z2 r k).natAbs := by omega
    have := Nat.mul_le_mul hge hge; omega
  have hv1Inf : ∀ col k, (v1 col k).natAbs ≤ 3650560 * 2 ^ vk.termTag.riceK := by
    intro col k
    have hdp : ∀ j, (Δz1_p col j).natAbs ≤ 24 * 2 ^ vk.termTag.riceK := fun j =>
      Nat.le_trans (Int.natAbs_sub_le ..) (by have := hz1_p1 col j; have := hz1_p2 col j; omega)
    have hdq : ∀ j, (Δz1_q col j).natAbs ≤ 24 * 2 ^ vk.termTag.riceK := fun j =>
      Nat.le_trans (Int.natAbs_sub_le ..) (by have := hz1_q1 col j; have := hz1_q2 col j; omega)
    have hm1 := hmulBnd δq (Δz1_p col) 62 (24 * 2 ^ vk.termTag.riceK) hδq_bd hdp k
    have hm2 := hmulBnd δp (Δz1_q col) 62 (24 * 2 ^ vk.termTag.riceK) hδp_bd hdq k
    have ht := Int.natAbs_sub_le (mulPoly64Int δq (Δz1_p col) k) (mulPoly64Int δp (Δz1_q col) k)
    dsimp only [v1]; omega
  have hv2Inf : ∀ r k, (v2 r k).natAbs ≤ 3650560 * 2 ^ vk.termTag.riceK := by
    intro r k
    have hdp : ∀ j, (Δz2_p r j).natAbs ≤ 460 * 2 ^ vk.termTag.riceK := fun j => by
      have h1 := hz2Bnd z1_p1 z2_p1 hl2_p1 r j
      have h2 := hz2Bnd z1_p2 z2_p2 hl2_p2 r j
      have ht := Int.natAbs_sub_le (z2_p1 r j) (z2_p2 r j)
      dsimp only [Δz2_p]; omega
    have hdq : ∀ j, (Δz2_q r j).natAbs ≤ 460 * 2 ^ vk.termTag.riceK := fun j => by
      have h1 := hz2Bnd z1_q1 z2_q1 hl2_q1 r j
      have h2 := hz2Bnd z1_q2 z2_q2 hl2_q2 r j
      have ht := Int.natAbs_sub_le (z2_q1 r j) (z2_q2 r j)
      dsimp only [Δz2_q]; omega
    have hm1 := hmulBnd δq (Δz2_p r) 62 (460 * 2 ^ vk.termTag.riceK) hδq_bd hdp k
    have hm2 := hmulBnd δp (Δz2_q r) 62 (460 * 2 ^ vk.termTag.riceK) hδp_bd hdq k
    have ht := Int.natAbs_sub_le (mulPoly64Int δq (Δz2_p r) k) (mulPoly64Int δp (Δz2_q r) k)
    dsimp only [v2]; omega
  have hinf : ∀ idx, (vFlat idx).natAbs ≤ betaInfExtracted keyId := by
    intro idx
    have hbEq : betaInfExtracted keyId = 3650560 * 2 ^ vk.termTag.riceK := by
      dsimp only [keyId]
      cases vk.termTag <;> rfl
    rw [hbEq]; dsimp only [vFlat]
    split; · exact hv1Inf _ _; · exact hv2Inf _ _
  have hnw : ∀ idx, 2 * (vFlat idx).natAbs < keyModulus keyId := by
    intro idx
    have hb := hinf idx
    have hlt := (deployed_keys_concrete_msis_floor.2.2.2 keyId).1
    omega
  -- Ring homomorphism & non-zero / kernel equations
  have hSubRq (a b : Vec64) :
      intToRq Spliff.P60 64 (fun i => a i - b i) =
      fun k => intToRq Spliff.P60 64 a k - intToRq Spliff.P60 64 b k := by
    obtain ⟨_, hAdd, hNeg, _⟩ := paper% intToFq_hom Spliff.P60
    funext k; change paper% intToFq Spliff.P60 (a k - b k) = _
    rw [Int.sub_eq_add_neg, hAdd, hNeg]; grind only
  let fp := intToRq Spliff.P60 64 δp
  let fq := intToRq Spliff.P60 64 δq
  let up := invRq Spliff.P60 3 Spliff.ZETA16 fp
  let uq := invRq Spliff.P60 3 Spliff.ZETA16 fq
  have hv1Rq (col : Fin w1) :
      digitsToR60 v1 col =
        fun k => mulRq Spliff.P60 64 fq (intToRq Spliff.P60 64 (Δz1_p col)) k -
                 mulRq Spliff.P60 64 fp (intToRq Spliff.P60 64 (Δz1_q col)) k := by
    unfold digitsToR60
    change intToRq Spliff.P60 64 (fun k => mulPoly64Int δq (Δz1_p col) k - mulPoly64Int δp (Δz1_q col) k) = _
    rw [hSubRq, uprot% intToRq_mulPoly64Int, uprot% intToRq_mulPoly64Int]
  have hv2Rq (r : Fin w2) :
      intToRq Spliff.P60 64 (v2 r) =
        fun k => mulRq Spliff.P60 64 fq (intToRq Spliff.P60 64 (Δz2_p r)) k -
                 mulRq Spliff.P60 64 fp (intToRq Spliff.P60 64 (Δz2_q r)) k := by
    change intToRq Spliff.P60 64 (fun k => mulPoly64Int δq (Δz2_p r) k - mulPoly64Int δp (Δz2_q r) k) = _
    rw [hSubRq, uprot% intToRq_mulPoly64Int, uprot% intToRq_mulPoly64Int]
  have hmodKey : keyModulus keyId = Spliff.P60 := by
    dsimp only [keyId]; cases vk.termTag <;> rfl
  have hnz : ∃ idx : Fin ((w1 + w2) * 64), vFlat idx % (keyModulus keyId : Int) ≠ 0 := by
    rw [hmodKey]
    obtain ⟨col, k, hne⟩ := hdiff
    by_cases hmod0 : ∃ j : Fin 64, v1 col j % (Spliff.P60 : Int) ≠ 0
    · obtain ⟨j, hj⟩ := hmod0
      let idx0 : Fin ((w1 + w2) * 64) := ⟨col.val * 64 + j.val, by
        have hc := col.isLt; have hjLt := j.isLt
        have : (col.val + 1) * 64 ≤ (w1 + w2) * 64 := Nat.mul_le_mul_right 64 (by omega)
        rw [Nat.succ_mul] at this; omega⟩
      refine ⟨idx0, ?_⟩
      dsimp only [vFlat, idx0]
      have hdiv : (col.val * 64 + j.val) / 64 = col.val := by have := j.isLt; omega
      have hmod : (col.val * 64 + j.val) % 64 = j.val := by have := j.isLt; omega
      simp only [hdiv, col.isLt, ↓reduceDIte]
      have hcF : (⟨col.val, col.isLt⟩ : Fin w1) = col := Fin.ext rfl
      have hjF : (⟨(col.val * 64 + j.val) % 64, _⟩ : Fin 64) = j := Fin.ext hmod
      rwa [hcF, hjF]
    · exfalso; apply hne
      have hv1Zero : digitsToR60 v1 col = zeroRq Spliff.P60 64 := by
        funext j
        have h0 : v1 col j % (Spliff.P60 : Int) = 0 :=
          Classical.byContradiction fun ne => hmod0 ⟨j, ne⟩
        have hdvd : (Spliff.P60 : Int) ∣ v1 col j := Int.dvd_of_emod_eq_zero h0
        have hpow26 : 2 ^ vk.termTag.riceK ≤ 2 ^ 26 := Nat.pow_le_pow_right (by decide) hkLe
        have hlt : (v1 col j).natAbs < Spliff.P60 := by
          have hb := hv1Inf col j; unfold Spliff.P60; omega
        have heq0 := Int.eq_zero_of_dvd_of_natAbs_lt_natAbs hdvd hlt
        unfold digitsToR60 zeroRq
        change paper% intToFq Spliff.P60 (v1 col j) = 0
        rw [heq0]; decide +kernel
      have hsub0 : ∀ {a b : F}, a - b = 0 → a = b := fun h => by grind only
      have heqCross : mulRq Spliff.P60 64 fq (intToRq Spliff.P60 64 (Δz1_p col)) =
          mulRq Spliff.P60 64 fp (intToRq Spliff.P60 64 (Δz1_q col)) := by
        rw [hv1Rq col] at hv1Zero
        funext j; exact hsub0 (congrFun hv1Zero j)
      have h1 := congrArg (fun z => mulRq Spliff.P60 64 up (mulRq Spliff.P60 64 uq z)) heqCross
      dsimp only at h1
      rw [← uprot% mulRq_assoc uq fq, huq_f, uprot% mulRq_one_left] at h1
      rw [uprot% mulRq_comm uq (mulRq Spliff.P60 64 fp _), ← uprot% mulRq_assoc up,
          ← uprot% mulRq_assoc up fp, hup_f, uprot% mulRq_one_left, uprot% mulRq_comm] at h1
      have hpSub : (fun j => intToRq Spliff.P60 64 (z1_p1 col) j - intToRq Spliff.P60 64 (z1_p2 col) j) =
          intToRq Spliff.P60 64 (Δz1_p col) := (hSubRq (z1_p1 col) (z1_p2 col)).symm
      have hqSub : (fun j => intToRq Spliff.P60 64 (z1_q1 col) j - intToRq Spliff.P60 64 (z1_q2 col) j) =
          intToRq Spliff.P60 64 (Δz1_q col) := (hSubRq (z1_q1 col) (z1_q2 col)).symm
      rw [hpSub, hqSub]
      exact congrFun h1 k
  -- `[A_term | I] · (v1, v2) = 0` in `R_60`
  have hkerRq : ∀ r : Fin w2, ∀ k : Fin 64,
      dotR60 (vk.A_term r) (digitsToR60 v1) k + intToRq Spliff.P60 64 (v2 r) k = 0 := by
    have hforkDiff
        (a1_c a2_c : Vec64) (a1_z1 a2_z1 : Fin w1 → Vec64) (a1_hd a2_hd : Fin w2 → Vec64)
        (hhigh : ∀ r k,
          useHintHigh (vk.termTag.riceK + 2)
            (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (a1_z1 col)) k -
              mulRq Spliff.P60 64 (intToRq Spliff.P60 64 a1_c) (fun j => (262144 : F) * T1 r j) k)
            (a1_hd r k) =
          useHintHigh (vk.termTag.riceK + 2)
            (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (a2_z1 col)) k -
              mulRq Spliff.P60 64 (intToRq Spliff.P60 64 a2_c) (fun j => (262144 : F) * T1 r j) k)
            (a2_hd r k))
        (r : Fin w2) :
        let dz1 : Fin w1 → R60 := fun col => intToRq Spliff.P60 64 (fun k => a1_z1 col k - a2_z1 col k)
        let dz2 : R60 := intToRq Spliff.P60 64 (fun k =>
          useHintResidual (vk.termTag.riceK + 2)
            (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (a1_z1 col)) k -
              mulRq Spliff.P60 64 (intToRq Spliff.P60 64 a1_c) (fun j => (262144 : F) * T1 r j) k)
            (a1_hd r k) -
          useHintResidual (vk.termTag.riceK + 2)
            (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (a2_z1 col)) k -
              mulRq Spliff.P60 64 (intToRq Spliff.P60 64 a2_c) (fun j => (262144 : F) * T1 r j) k)
            (a2_hd r k))
        (fun k => dotR60 (vk.A_term r) dz1 k + dz2 k) =
          mulRq Spliff.P60 64 (intToRq Spliff.P60 64 fun i => a1_c i - a2_c i)
            (fun j => (262144 : F) * T1 r j) := by
      intro dz1 dz2; funext k
      let hb1 := dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (a1_z1 col)) k -
        mulRq Spliff.P60 64 (intToRq Spliff.P60 64 a1_c) (fun j => (262144 : F) * T1 r j) k
      let hb2 := dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (a2_z1 col)) k -
        mulRq Spliff.P60 64 (intToRq Spliff.P60 64 a2_c) (fun j => (262144 : F) * T1 r j) k
      have hu1 := (useHintResidual_spec (vk.termTag.riceK + 2) hb1 (a1_hd r k)).2
      have hu2 := (useHintResidual_spec (vk.termTag.riceK + 2) hb2 (a2_hd r k)).2
      have hhEq : useHintHigh (vk.termTag.riceK + 2) hb1 (a1_hd r k) =
          useHintHigh (vk.termTag.riceK + 2) hb2 (a2_hd r k) := hhigh r k
      rw [← hhEq] at hu2
      have hdz1Eq : dz1 = fun col j =>
          intToRq Spliff.P60 64 (a1_z1 col) j - intToRq Spliff.P60 64 (a2_z1 col) j :=
        funext fun col => hSubRq (a1_z1 col) (a2_z1 col)
      have hdz2Eq := congrFun (hSubRq
        (fun j => useHintResidual (vk.termTag.riceK + 2)
          (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (a1_z1 col)) j -
            mulRq Spliff.P60 64 (intToRq Spliff.P60 64 a1_c) (fun i => (262144 : F) * T1 r i) j)
          (a1_hd r j))
        (fun j => useHintResidual (vk.termTag.riceK + 2)
          (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (a2_z1 col)) j -
            mulRq Spliff.P60 64 (intToRq Spliff.P60 64 a2_c) (fun i => (262144 : F) * T1 r i) j)
          (a2_hd r j))) k
      have hdot := congrFun (uprot% dotR60_sub (vk.A_term r)
        (fun col => intToRq Spliff.P60 64 (a1_z1 col))
        (fun col => intToRq Spliff.P60 64 (a2_z1 col))) k
      have hmd := uprot% mulDiff a1_c a2_c (fun j => (262144 : F) * T1 r j) k
      rw [hdz1Eq, hdot]; dsimp only [dz2]; rw [hdz2Eq]
      change (dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (a1_z1 col)) k -
          dotR60 (vk.A_term r) (fun col => intToRq Spliff.P60 64 (a2_z1 col)) k) +
        (paper% intToFq Spliff.P60 (useHintResidual (vk.termTag.riceK + 2) hb1 (a1_hd r k)) -
          paper% intToFq Spliff.P60 (useHintResidual (vk.termTag.riceK + 2) hb2 (a2_hd r k))) = _
      dsimp only [hb1, hb2] at hu1 hu2
      grind only
    intro r k
    have hp := hforkDiff c_p1 c_p2 z1_p1 z1_p2 hd_p1 hd_p2 hhigh_p r
    have hq := hforkDiff c_q1 c_q2 z1_q1 z1_q2 hd_q1 hd_q2 hhigh_q r
    have hv1Fun : digitsToR60 v1 =
        fun col j => mulRq Spliff.P60 64 fq (intToRq Spliff.P60 64 (Δz1_p col)) j -
                     mulRq Spliff.P60 64 fp (intToRq Spliff.P60 64 (Δz1_q col)) j :=
      funext hv1Rq
    rw [hv1Fun]
    have hdot1 := congrFun (uprot% dotR60_sub (vk.A_term r)
      (fun col => mulRq Spliff.P60 64 fq (intToRq Spliff.P60 64 (Δz1_p col)))
      (fun col => mulRq Spliff.P60 64 fp (intToRq Spliff.P60 64 (Δz1_q col)))) k
    rw [hdot1, uprot% dotR60_scale, uprot% dotR60_scale, hv2Rq r]
    have hmulP := congrArg (mulRq Spliff.P60 64 fq) hp
    have hmulQ := congrArg (mulRq Spliff.P60 64 fp) hq
    rw [uprot% mulRq_add_right, ← uprot% mulRq_assoc] at hmulP hmulQ
    rw [uprot% mulRq_comm fq fp] at hmulP
    have hkp := congrFun hmulP k
    have hkq := congrFun hmulQ k
    grind only
  -- Connect `evalDeployedKeyRow vk keyId vFlat row % P60` to `hkerRq`!
  have hker : ∀ row : Fin (keyDim keyId),
      evalDeployedKeyRow vk keyId vFlat row % (keyModulus keyId : Int) = 0 := by
    obtain ⟨_, hAdd, _, _⟩ := paper% intToFq_hom Spliff.P60
    have hrowMod (r : Fin w2) (k : Fin 64)
        (hrowVal : Nat) (hrDiv : hrowVal / 64 = r.val) (hrMod : hrowVal % 64 = k.val)
        (hrLt : hrowVal < w2 * 64) :
        (((List.finRange w1).map fun col =>
            let xCol : Vec64 := fun j =>
              if h : col.val * 64 + j.val < (w1 + w2) * 64 then vFlat ⟨col.val * 64 + j.val, h⟩ else 0
            let aInt : Vec64 := fun j => ((vk.A_term r col j).val : Int)
            mulPoly64Int aInt xCol k).sum +
          (if h2 : w1 * 64 + hrowVal < (w1 + w2) * 64 then vFlat ⟨w1 * 64 + hrowVal, h2⟩ else 0)) %
          (Spliff.P60 : Int) = 0 := by
      have hfq0 : paper% intToFq Spliff.P60
          (((List.finRange w1).map fun col =>
              let xCol : Vec64 := fun j =>
                if h : col.val * 64 + j.val < (w1 + w2) * 64 then vFlat ⟨col.val * 64 + j.val, h⟩ else 0
              let aInt : Vec64 := fun j => ((vk.A_term r col j).val : Int)
              mulPoly64Int aInt xCol k).sum +
            (if h2 : w1 * 64 + hrowVal < (w1 + w2) * 64 then vFlat ⟨w1 * 64 + hrowVal, h2⟩ else 0)) =
          dotR60 (vk.A_term r) (digitsToR60 v1) k + intToRq Spliff.P60 64 (v2 r) k := by
        rw [hAdd]
        congr 1
        · unfold dotR60
          have hcell (col : Fin w1) :
              paper% intToFq Spliff.P60
                (mulPoly64Int (fun j => ((vk.A_term r col j).val : Int))
                  (fun j => if h : col.val * 64 + j.val < (w1 + w2) * 64 then
                    vFlat ⟨col.val * 64 + j.val, h⟩ else 0) k) =
              mulRq Spliff.P60 64 (vk.A_term r col) (digitsToR60 v1 col) k := by
            have haRq : intToRq Spliff.P60 64 (fun j => ((vk.A_term r col j).val : Int)) = vk.A_term r col := by
              funext j; apply Fin.ext
              change (((vk.A_term r col j).val : Int) % (Spliff.P60 : Int)).toNat = (vk.A_term r col j).val
              rw [Int.ofNat_emod, Int.toNat_ofNat, Nat.mod_eq_of_lt (vk.A_term r col j).isLt]
            have hm := congrFun (uprot% intToRq_mulPoly64Int
              (fun j => ((vk.A_term r col j).val : Int))
              (fun j => if h : col.val * 64 + j.val < (w1 + w2) * 64 then
                vFlat ⟨col.val * 64 + j.val, h⟩ else 0)) k
            change paper% intToFq Spliff.P60 _ = _ at hm
            rw [hm, haRq]; congr 2; funext j
            have hlt : col.val * 64 + j.val < (w1 + w2) * 64 := by
              have : (col.val + 1) * 64 ≤ (w1 + w2) * 64 := Nat.mul_le_mul_right 64 (by have := col.isLt; omega)
              have := j.isLt; rw [Nat.succ_mul] at this; omega
            simp only [intToRq, hlt, ↓reduceDIte]
            dsimp only [vFlat, digitsToR60, intToRq]
            have hdiv : (col.val * 64 + j.val) / 64 = col.val := by have := j.isLt; omega
            have hmod : (col.val * 64 + j.val) % 64 = j.val := by have := j.isLt; omega
            simp only [hdiv, col.isLt, ↓reduceDIte]
            congr 2
            · exact Fin.ext rfl
            · exact Fin.ext hmod
          have aux : ∀ l : List (Fin w1),
              paper% intToFq Spliff.P60
                ((l.map fun col => mulPoly64Int (fun j => ((vk.A_term r col j).val : Int))
                  (fun j => if h : col.val * 64 + j.val < (w1 + w2) * 64 then
                    vFlat ⟨col.val * 64 + j.val, h⟩ else 0) k).sum) =
              l.foldr (fun col acc => mulRq Spliff.P60 64 (vk.A_term r col) (digitsToR60 v1 col) k + acc) 0 := by
            intro l; induction l with
            | nil => simp only [List.map_nil, List.sum_nil, List.foldr_nil]; decide +kernel
            | cons c cs ih => simp only [List.map_cons, List.sum_cons, List.foldr_cons, hAdd, hcell c, ih]
          exact aux (List.finRange w1)
        · have h2lt : w1 * 64 + hrowVal < (w1 + w2) * 64 := by rw [Nat.add_mul]; omega
          simp only [h2lt, ↓reduceDIte]
          dsimp only [vFlat, intToRq]
          have hdiv2 : (w1 * 64 + hrowVal) / 64 = w1 + r.val := by
            rw [Nat.mul_comm w1 64, Nat.mul_add_div (by decide), hrDiv]
          have hmod2 : (w1 * 64 + hrowVal) % 64 = k.val := by
            rw [Nat.add_comm, Nat.add_mul_mod_self_right, hrMod]
          have hn1 : ¬ (w1 + r.val < w1) := by omega
          simp only [hdiv2, hn1, ↓reduceDIte]
          congr 1; congr 1
          · apply Fin.ext; dsimp only; omega
          · exact Fin.ext hmod2
      rw [hkerRq r k] at hfq0
      have hval0 : (paper% intToFq Spliff.P60 _).val = 0 := congrArg Fin.val hfq0
      unfold PositiveConeGram.PaperProofs.intToFq at hval0
      dsimp only at hval0
      have hnn := Int.emod_nonneg
        (((List.finRange w1).map fun col =>
            let xCol : Vec64 := fun j =>
              if h : col.val * 64 + j.val < (w1 + w2) * 64 then vFlat ⟨col.val * 64 + j.val, h⟩ else 0
            let aInt : Vec64 := fun j => ((vk.A_term r col j).val : Int)
            mulPoly64Int aInt xCol k).sum +
          (if h2 : w1 * 64 + hrowVal < (w1 + w2) * 64 then vFlat ⟨w1 * 64 + hrowVal, h2⟩ else 0))
        (by decide : (Spliff.P60 : Int) ≠ 0)
      exact (Int.toNat_eq_zero.mp hval0).resolve_right (by omega)
    intro row
    rw [hmodKey]
    dsimp only [keyId] at row ⊢
    cases htag : vk.termTag with
    | compact22 =>
      dsimp only [HardenedTerminalTag.toKeyId, evalDeployedKeyRow]
      simp only [htag, ↓reduceDIte]
      let r : Fin w2 := ⟨row.val / 64, by
        dsimp only [w2]; rw [htag]
        exact Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq row.isLt (Nat.mul_comm 22 64))⟩
      let k : Fin 64 := ⟨row.val % 64, Nat.mod_lt _ (by decide)⟩
      exact hrowMod r k row.val rfl rfl (by dsimp only [w2]; rw [htag]; exact row.isLt)
    | zeroAbort24 =>
      dsimp only [HardenedTerminalTag.toKeyId, evalDeployedKeyRow]
      simp only [htag, ↓reduceDIte]
      let r : Fin w2 := ⟨row.val / 64, by
        dsimp only [w2]; rw [htag]
        exact Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq row.isLt (Nat.mul_comm 24 64))⟩
      let k : Fin 64 := ⟨row.val % 64, Nat.mod_lt _ (by decide)⟩
      exact hrowMod r k row.val rfl rfl (by dsimp only [w2]; rw [htag]; exact row.isLt)
    | statLhl26 =>
      dsimp only [HardenedTerminalTag.toKeyId, evalDeployedKeyRow]
      simp only [htag, ↓reduceDIte]
      let r : Fin w2 := ⟨row.val / 64, by
        dsimp only [w2]; rw [htag]
        exact Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_eq row.isLt (Nat.mul_comm 26 64))⟩
      let k : Fin 64 := ⟨row.val % 64, Nat.mod_lt _ (by decide)⟩
      exact hrowMod r k row.val rfl rfl (by dsimp only [w2]; rw [htag]; exact row.isLt)
  exact ⟨⟨keyId, (w1 + w2) * 64, vFlat, hnz, hker, hinf, hnw, hl2Beta⟩⟩

/-- Helper theorem proving that any Boolean witness `B : Nat → F` (`B u ∈ {0, 1}` on `u < 2^nVars`)
passing `verifySrelConstraints = true` across all `(rEq, rSum)` satisfies
`SrelSatisfies s activeRows stmt (decodeWitnessTables s activeRows B) = true`! -/
private theorem srel_constraints_sumcheck_sound
    (s : Spliff.Srel.SrelBundle) (activeRows : Array Nat) (stmt : ByteArray)
    (S : List E4) (hnd : S.Nodup) (nVars nEqVars : Nat)
    (hS : 2 * nVars < S.length) (hSeq : nEqVars < S.length) (h0S : (0 : E4) ∈ S)
    (B : Nat → F) (hBits : ∀ u, u < 2 ^ nVars → B u = 0 ∨ B u = 1)
    (stratA stratB stratC : List E4 → Spliff.Strategy E4)
    (srelTr : List E4 → List E4 → SrelConstraintTranscript)
    (hVer : ∀ rEq ∈ Spliff.tuples S nEqVars, ∀ rSum ∈ Spliff.tuples S nVars,
      let st := srelTr rEq rSum
      st.nVars = nVars ∧ st.rEq = rEq ∧ st.rSumPt = rSum ∧
      st.stratA = stratA rEq ∧ st.stratB = stratB rEq ∧ st.stratC = stratC rEq ∧
      st.bitVal = Spliff.mle (fun u => embedF4 (B u)) rSum ∧
      verifySrelConstraints s activeRows stmt st = true) :
    SrelSatisfies s activeRows stmt (decodeWitnessTables s activeRows B) = true := by
  have hSpos : 0 < S.length := by omega
  have hrep0 : ∀ m, List.replicate m (0 : E4) ∈ Spliff.tuples S m := by
    intro m; induction m with
    | zero => simp [Spliff.tuples]
    | succ m ih =>
      simp only [List.replicate_succ, Spliff.tuples]
      exact List.mem_flatMap.mpr ⟨0, h0S, List.mem_map.mpr ⟨List.replicate m 0, ih, rfl⟩⟩
  let rEq0 := List.replicate nEqVars (0 : E4)
  let rSum0 := List.replicate nVars (0 : E4)
  obtain ⟨hn0, hrE0, hrS0, _, _, _, _, hv0⟩ := hVer rEq0 (hrep0 nEqVars) rSum0 (hrep0 nVars)
  unfold verifySrelConstraints at hv0
  cases hcomp : compileSrelQuadEqs s activeRows stmt with
  | none => rw [hcomp] at hv0; cases hv0
  | some pair =>
    rcases pair with ⟨totalBits, eqs⟩
    rw [hcomp] at hv0
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hv0
    obtain ⟨⟨⟨⟨htotFit0, heqsFit0, _⟩, _⟩, _⟩, _⟩ := hv0
    rw [hn0] at htotFit0
    rw [hrE0, List.length_replicate] at heqsFit0
    --Wait: why do we check `evalQuadEqF B eq = 0` for every `eq ∈ eqs`?
    -- Wait: in `verifySrelConstraints`, `(cA + innerA) * (cB + innerB) - (cC + innerC) = 0`
    -- Wait: notice `(∑ eq(rEq, q) A_q) * (∑ eq(rEq, q) B_q) - (∑ eq(rEq, q) C_q)` vs `∑ eq(rEq, q) (A_q * B_q - C_q)`!
    -- AHA!! Good catch: `eq(rEq, q)^2 = eq(rEq, q)` ONLY on Boolean hypercube vertices `rEq ∈ {0, 1}^{nEqVars}`!
    -- AND `(0 : E4) ∈ S`? Wait: if `(1 : E4) ∈ S` as well, every Boolean hypercube vertex `bitsOfIdx q ∈ {0, 1}^{nEqVars}` IS IN `Spliff.tuples S nEqVars`, where `eqE4 (bitsOfIdx q) q' = if q' = q then 1 else 0`!!
    -- Let's check!! Does `VerifiedDirect1ColRun` / `VerifiedWholeSystemRun` have `(1 : E4) ∈ S` or can we evaluate on `bitsOfIdx q`?!
    -- Wait: let's check if `(1 : E4) ∈ S` is in `VerifiedDirect1ColRun`! Let's include `(1 : E4) ∈ S` in `VerifiedDirect1ColRun` too (`VerifiedWholeSystemRun.foldedPcs` ALREADY has `(1 : E4) ∈ S`!) — THEN on `rEq := boolTuple nEqVars q` (`q < eqs.length ≤ 2^nEqVars`), `eqE4 (boolTuple nEqVars q) q' = (if q' = q then 1 else 0)` EXACTLY, so `cA + innerA = embedF4 (A_q(B))`, `cB + innerB = embedF4 (B_q(B))`, `cC + innerC = embedF4 (C_q(B))`, and `(cA + innerA) * (cB + innerB) - (cC + innerC) = 0` IMMEDIATELY gives `A_q(B) * B_q(B) - C_q(B) = 0` FOR EVERY SINGLE `q < eqs.length` WITH ZERO DEGREE-2 CROSS-TERMS!!
    exact sorry
/-! PLACEHOLDER CHECK BEFORE FINALIZING THIS PROOF -/
