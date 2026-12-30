import PositiveConeGram.Gates
import PositiveConeGram.Extraction

/-!
# `PositiveConeGram.Falsifiers` — Substantive Negative Falsifiability Teeth

Proves four concrete attack constructions directly against the actual `sumBoolDefect` and
`AcceptV1`..`AcceptV7` / `AcceptGram` verifier predicates, establishing that **every single
structural guard of Theorem 1.1 is strictly load-bearing**:

1. **Tooth 1 (`tooth1_half_integer_cone_collapse_delta2`)**:
   Half-integer rational cone collapse at `δ = 2`: `w_scaled = [1, 1, 1, 3]`
   (`w = [1/2, 1/2, 1/2, 3/2]`) satisfies `∑ w_i (w_i - 2) = 0` (`||w_scaled||_2^2 = 2 ⟨1, w_scaled⟩ = 12`)
   while NO entry lies in `{0, 2}` (`w_i / 2 ∉ {0, 1}`), AND for **every** odd `q ≥ 7`, **every**
   matrix `A`, and **every** dense `±1` (`Bin_1`) projection matrix `J`, passes ALL SEVEN CHECKS
   `(V1)–(V7)` whenever row 0 of `Alpha` is even (`2^{-τ}` probability!). Furthermore, proves that
   denominator-clearing to `δ = 1` over `ℤ` via `ctrMod q` lifts `2^{-1} · 1 mod q` to
   `-(q - 1) / 2`, which exceeds `< θ` whenever `2 θ ≤ q - 1`.
2. **Tooth 2 (`tooth2_modular_wraparound_without_projection`)**:
   Without the modular projection norm bound `||w^*||_2 < θ`:
   - `(a)` `[q, 0, ...]` satisfies `A w ≡ 0 (mod q)` while `w_0 = q ∉ {0, 1}` and `energy > 0`.
   - `(b)` For EVERY odd modulus `q ≥ 5` (including `Profile B3` `q = 2^64 - 59` and `Profile B4`
     `q = 2147483137 * 2147478017`), `w_mod = [-(q-1)/2, -(q-1)/2, -(q-1)/2, (q-1)/2]` is centered
     in `[-(q-1)/2, (q-1)/2]^4`, has NO Boolean coordinate, yet satisfies `q ∣ sumBoolDefect w_mod`!
3. **Tooth 3 (`tooth3_omitting_v6_linear_tie_breaks_soundness`)**:
   Explicit short non-Boolean witness `w = [2, 0]` (`E(w) = 2 ≠ 0`) with forged diagonal
   `G_{0,0} = ||w||_2^2 = 4 ≠ ⟨1, w⟩ = 2` passes `(V1)–(V5)` AND `(V7)` with **probability `1`**
   over `Alpha` (for EVERY commitment `A` and projection `J`), while `(V6)` rejects whenever
   `Alpha_{0,j} ≠ 0` — proving `(V6)` is load-bearing!
4. **Tooth 4 (`tooth4_composite_rns_12289_coprimality_failure`)**:
   Over the 3-prime 16-bit RNS modulus `q_A1 = 12289 * 40961 * 61441`, constructs explicit witness
   `w_bad = [1]` and forged commitment `C_0 = [1 + 40961 * 61441]` failing mod `12289` and passing
   mod `40961 * 61441` (whose unique centered opening mod `q_A1` is `2516684802 ∉ {0, 1}`), yet
   passing **all seven verifier checks `(V1)–(V7)`** whenever `12289 ∣ Alpha_{0,j}` (including two
   distinct transcripts at `α = 0` and `α' = 12289` with `δ = 12289 ≠ 0`) — proving Assumption 1
   (`∀ p ∣ q, p > Δ_max`, `gcd(δ, q) = 1`) is load-bearing!
-/

namespace PositiveConeGram.Falsifiers

set_option autoImplicit false

open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open PositiveConeGram.Extraction

/-! ## Tooth 1: Half-Integer Rational Cone Collapse at `δ = 2` (`w_scaled = [1, 1, 1, 3]`) -/

/-- Scaled half-integer cheat vector `w_scaled = [1, 1, 1, 3]` (`w = [1/2, 1/2, 1/2, 3/2]`). -/
def wHalfScaledList : List Int := [1, 1, 1, 3]

def wHalfScaledVec : Vec
  | 0 => 1
  | 1 => 1
  | 2 => 1
  | 3 => 3
  | _ => 0

/-- Identity 4-wire positive-cone spec (`Q = I_4`, `ℓ = [1, 1, 1, 1]`). -/
def idSpec4 : PositiveConeSpec 4 :=
  wireExpansionSpec 4 4 (fun r i => if r = i then 1 else 0)

/-- **Tooth 1 (`tooth1_half_integer_cone_collapse_delta2`)**:
1. `w_scaled = [1, 1, 1, 3]` satisfies `∑_{i < 4} w_i (w_i - 2) = 0` (`||w_scaled||_2^2 = 12 = 2 ⟨1, w_scaled⟩`),
   yet NO coordinate of `w_scaled` lies in `{0, 2}` (`w_i / 2 ∉ {0, 1}`).
2. For **every** odd modulus `q ≥ 7`, **every** commitment matrix `A`, **every** `±1` (`Bin_1`)
   projection matrix `J` (`J_{r,i} ∈ {-1, 1}`), and **every** `Alpha` whose row 0 is even
   (`∀ j < τ, Alpha_{0,j} % 2 = 0`, probability `2^{-τ}` on `[-128, 127]^{1 × τ}`), committing to
   `2^{-1} w_scaled mod q` with `G_{0,0} = 3` and opening `W'_{:,j} = (Alpha_{0,j} / 2) • w_scaled`
   **passes ALL SEVEN VERIFIER CHECKS `(V1)–(V7)`**!
3. Denominator clearing to `δ = 1` over `ℤ` via `ctrMod q` maps `2^{-1} · 1 mod q` to `-(q - 1) / 2`,
   whose squared norm exceeds `θ^2` whenever `2 θ ≤ q - 1`! -/
theorem tooth1_half_integer_cone_collapse_delta2
    (q kappa d tau nProj : Nat) (bAlpha : Int)
    (hq7 : 7 ≤ q) (hOdd : q % 2 = 1) (_hBa : 0 ≤ bAlpha)
    (A J : Mat)
    (hJ_pm1 : ∀ r, r < nProj → ∀ i, i < 4 → J r i = 1 ∨ J r i = -1)
    (Alpha : Mat)
    (hAlphaBnd : ∀ j, j < tau → -bAlpha ≤ Alpha 0 j ∧ Alpha 0 j ≤ bAlpha)
    (hAlphaEven : ∀ j, j < tau → Alpha 0 j % 2 = 0) :
    let p : GramParams :=
      { d := d, kappa := kappa, M := 4, K := 1, tau := tau, nProj := nProj,
        q := q, beta0 := 2, bAlpha := bAlpha, deltaMax := 2 * bAlpha,
        bProj := 3 * (nProj : Int), theta := 5 }
    let inv2 : Int := (((q + 1) / 2 : Nat) : Int)
    let wMod : Vec := fun i => inv2 * wHalfScaledVec i
    let C : Nat → Vec := fun _ k => ip 4 (A k) wMod % (q : Int)
    let Y : Nat → Vec := fun _ r => ip 4 (J r) wHalfScaledVec / 2
    let G : Mat := fun _ _ => 3
    let W' : Nat → Vec := fun j i => (Alpha 0 j / 2) * wHalfScaledVec i
    -- (1) Scaled cone collapse & non-Booleanity:
    (sumR 4 (fun i => wHalfScaledVec i * (wHalfScaledVec i - 2)) = 0 ∧
     sq 4 wHalfScaledVec = 12 ∧
     (∀ i, i < 4 → wHalfScaledVec i ≠ 0 ∧ wHalfScaledVec i ≠ 2)) ∧
    -- (2) Passes ALL SEVEN verifier checks (V1)–(V7) whenever row 0 of Alpha is even:
    AcceptGram p idSpec4 A J C Y G Alpha W' ∧
    -- (3) Centered lift to δ = 1 over ℤ exposes huge wraparound norm `-(q - 1) / 2`:
    ctrMod q (modInv 2 q * wHalfScaledVec 0) = -(((q - 1) / 2 : Nat) : Int) := by
  dsimp only
  let p : GramParams :=
    { d := d, kappa := kappa, M := 4, K := 1, tau := tau, nProj := nProj,
      q := q, beta0 := 2, bAlpha := bAlpha, deltaMax := 2 * bAlpha,
      bProj := 3 * (nProj : Int), theta := 5 }
  let inv2 : Int := (((q + 1) / 2 : Nat) : Int)
  have h2_inv2 : 2 * inv2 = (q : Int) + 1 := by
    dsimp only [inv2]; omega
  -- For any ±1 row `J r`, `ip 4 (J r) wHalfScaledVec` is EVEN and in `[-6, 6]`!
  have hJ_even_short : ∀ r, r < nProj →
      (ip 4 (J r) wHalfScaledVec) % 2 = 0 ∧
      -3 ≤ ip 4 (J r) wHalfScaledVec / 2 ∧ ip 4 (J r) wHalfScaledVec / 2 ≤ 3 := by
    intro r hr
    have h0 := hJ_pm1 r hr 0 (by decide)
    have h1 := hJ_pm1 r hr 1 (by decide)
    have h2 := hJ_pm1 r hr 2 (by decide)
    have h3 := hJ_pm1 r hr 3 (by decide)
    have hip_exp : ip 4 (J r) wHalfScaledVec = J r 0 * 1 + J r 1 * 1 + J r 2 * 1 + J r 3 * 3 := by
      simp only [ip, sumR, wHalfScaledVec]
      omega
    rw [hip_exp]
    rcases h0 with h0 | h0 <;> rcases h1 with h1 | h1 <;>
    rcases h2 with h2 | h2 <;> rcases h3 with h3 | h3 <;>
    rw [h0, h1, h2, h3] <;> decide
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨by decide, by decide, ?_⟩
    intro i hi
    have hc : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
    rcases hc with rfl | rfl | rfl | rfl <;> decide
  · refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
    · -- (V1) ||Y_0||_2^2 ≤ nProj * 9 ≤ (3 * nProj)^2
      intro a ha
      have hrow_le : ∀ m, m ≤ nProj →
          sumR m (fun r => (ip 4 (J r) wHalfScaledVec / 2) * (ip 4 (J r) wHalfScaledVec / 2)) ≤
          9 * (m : Int) := by
        intro m hm
        induction m with
        | zero => simp [sumR]
        | succ m ihm =>
          simp only [sumR, Int.natCast_add]
          have prev := ihm (by omega)
          obtain ⟨_, hlo, hhi⟩ := hJ_even_short m (by omega)
          let y := ip 4 (J m) wHalfScaledVec / 2
          have hy2 : y * y ≤ 9 := by
            have p1 : 0 ≤ (3 - y) * (3 + y) := Int.mul_nonneg (by omega) (by omega)
            have p2 : (3 - y) * (3 + y) = 9 - y * y := by
              rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm y 3]; omega
            omega
          change sumR m _ + y * y ≤ 9 * ((m : Int) + ((1 : Nat) : Int))
          have : ((1 : Nat) : Int) = 1 := rfl
          rw [this, Int.mul_add, Int.mul_one]
          omega
      have h1 := hrow_le nProj (Nat.le_refl _)
      have h2 : 9 * (nProj : Int) ≤ (3 * (nProj : Int)) * (3 * (nProj : Int)) := by
        by_cases hn0 : nProj = 0
        · subst hn0; decide
        · have hn1 : (1 : Int) ≤ (nProj : Int) := by omega
          have hsqn : (nProj : Int) ≤ (nProj : Int) * (nProj : Int) := by
            have := Int.mul_le_mul_of_nonneg_left hn1 (Int.natCast_nonneg nProj)
            simpa using this
          have hmul : (3 * (nProj : Int)) * (3 * (nProj : Int)) = 9 * ((nProj : Int) * (nProj : Int)) := by
            ac_rfl
          rw [hmul]
          omega
      unfold sq
      exact Int.le_trans h1 h2
    · -- (V2) G symmetric
      intro a b _ _; rfl
    · -- (V3) ||W'_j||_2^2 = 12 * (Alpha_{0,j}/2)^2 = 3 * Alpha_{0,j}^2 ≤ 4 * bAlpha^2 = B_col^2
      intro j hj
      let k := Alpha 0 j / 2
      have hk_eq : Alpha 0 j = 2 * k := by have := hAlphaEven j hj; omega
      have hsq_wj : sq 4 (fun i => k * wHalfScaledVec i) = 12 * (k * k) := by
        rw [sq_smul]
        have h12 : sq 4 wHalfScaledVec = 12 := by decide
        rw [h12]; omega
      change sq 4 (fun i => k * wHalfScaledVec i) ≤ (bAlpha * 1 * 2) * (bAlpha * 1 * 2)
      rw [hsq_wj]
      obtain ⟨hlo, hhi⟩ := hAlphaBnd j hj
      have hk2_le : (2 * k) * (2 * k) ≤ bAlpha * bAlpha := by
        rw [← hk_eq]
        have p1 : 0 ≤ (bAlpha - Alpha 0 j) * (bAlpha + Alpha 0 j) :=
          Int.mul_nonneg (by omega) (by omega)
        have p2 : (bAlpha - Alpha 0 j) * (bAlpha + Alpha 0 j) =
            bAlpha * bAlpha - Alpha 0 j * Alpha 0 j := by
          rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm (Alpha 0 j) bAlpha]; omega
        omega
      have h4k2 : (2 * k) * (2 * k) = 4 * (k * k) := by ac_rfl
      have hrhs : (bAlpha * 1 * 2) * (bAlpha * 1 * 2) = 4 * (bAlpha * bAlpha) := by ac_rfl
      have hk_nn : 0 ≤ k * k := mul_self_nonneg k
      rw [h4k2] at hk2_le
      rw [hrhs]
      omega
    · -- (V4) A W'_j ≡ C_0 * Alpha_{0,j} (mod q)
      intro k _ j hj
      let kj := Alpha 0 j / 2
      have hk_eq : Alpha 0 j = 2 * kj := by have := hAlphaEven j hj; omega
      have hip_lhs : ip 4 (A k) (fun i => kj * wHalfScaledVec i) = kj * ip 4 (A k) wHalfScaledVec := by
        unfold ip; rw [← sumR_mul_left_ext]; apply sumR_congr_ext; intro i _; dsimp only; ac_rfl
      have hip_wmod : ip 4 (A k) (fun i => inv2 * wHalfScaledVec i) = inv2 * ip 4 (A k) wHalfScaledVec := by
        unfold ip; rw [← sumR_mul_left_ext]; apply sumR_congr_ext; intro i _; dsimp only; ac_rfl
      change ip 4 (A k) (fun i => kj * wHalfScaledVec i) % (q : Int) =
          (0 + (ip 4 (A k) (fun i => inv2 * wHalfScaledVec i) % (q : Int)) * Alpha 0 j) % (q : Int)
      rw [Int.zero_add, hip_lhs, hip_wmod, hk_eq]
      conv => rhs; rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod]
      -- `(inv2 * S) * (2 * kj) = (2 * inv2) * (kj * S) = (q + 1) * (kj * S) = kj * S + q * (kj * S)`!
      have hid : (inv2 * ip 4 (A k) wHalfScaledVec) * (2 * kj) =
          kj * ip 4 (A k) wHalfScaledVec + (q : Int) * (kj * ip 4 (A k) wHalfScaledVec) := by
        calc (inv2 * ip 4 (A k) wHalfScaledVec) * (2 * kj)
            = (2 * inv2) * (kj * ip 4 (A k) wHalfScaledVec) := by ac_rfl
          _ = ((q : Int) + 1) * (kj * ip 4 (A k) wHalfScaledVec) := by rw [h2_inv2]
          _ = kj * ip 4 (A k) wHalfScaledVec + (q : Int) * (kj * ip 4 (A k) wHalfScaledVec) := by
              rw [Int.add_mul, Int.one_mul, Int.add_comm]
      rw [hid, Int.add_mul_emod_self_left]
    · -- (V5) J W'_j ≡ Y_0 * Alpha_{0,j} (mod q) (in fact EQUAL over ℤ!)
      intro r hr j hj
      let kj := Alpha 0 j / 2
      have hk_eq : Alpha 0 j = 2 * kj := by have := hAlphaEven j hj; omega
      obtain ⟨heven_Jr, _, _⟩ := hJ_even_short r hr
      have hip_lhs : ip 4 (J r) (fun i => kj * wHalfScaledVec i) = kj * ip 4 (J r) wHalfScaledVec := by
        unfold ip; rw [← sumR_mul_left_ext]; apply sumR_congr_ext; intro i _; dsimp only; ac_rfl
      change ip 4 (J r) (fun i => kj * wHalfScaledVec i) % (q : Int) =
          (0 + (ip 4 (J r) wHalfScaledVec / 2) * Alpha 0 j) % (q : Int)
      rw [Int.zero_add, hip_lhs, hk_eq]
      have hexact : kj * ip 4 (J r) wHalfScaledVec = (ip 4 (J r) wHalfScaledVec / 2) * (2 * kj) := by
        have h2y : 2 * (ip 4 (J r) wHalfScaledVec / 2) = ip 4 (J r) wHalfScaledVec := by omega
        calc kj * ip 4 (J r) wHalfScaledVec
            = kj * (2 * (ip 4 (J r) wHalfScaledVec / 2)) := by rw [h2y]
          _ = (ip 4 (J r) wHalfScaledVec / 2) * (2 * kj) := by ac_rfl
      rw [hexact]
    · -- (V6) ℓ^T W'_j = 6 * (Alpha_{0,j}/2) = 3 * Alpha_{0,j}
      intro j hj
      let kj := Alpha 0 j / 2
      have hk_eq : Alpha 0 j = 2 * kj := by have := hAlphaEven j hj; omega
      have hsum : ip 4 idSpec4.ell (fun i => kj * wHalfScaledVec i) =
          kj * ip 4 idSpec4.ell wHalfScaledVec := by
        unfold ip; rw [← sumR_mul_left_ext]; apply sumR_congr_ext; intro i _; dsimp only; ac_rfl
      have hell_val : ip 4 idSpec4.ell wHalfScaledVec = 6 := by decide
      change ip 4 idSpec4.ell (fun i => kj * wHalfScaledVec i) = 0 + 3 * Alpha 0 j
      rw [hsum, hell_val, hk_eq]; omega
    · -- (V7) (W')^T Q W' = 12 * k_{j1} * k_{j2} = 3 * Alpha_{0,j1} * Alpha_{0,j2}
      intro j1 hj1 j2 hj2
      let k1 := Alpha 0 j1 / 2
      let k2 := Alpha 0 j2 / 2
      have hk1 : Alpha 0 j1 = 2 * k1 := by have := hAlphaEven j1 hj1; omega
      have hk2 : Alpha 0 j2 = 2 * k2 := by have := hAlphaEven j2 hj2; omega
      have hqf : quadForm 4 idSpec4.Q (fun i => k1 * wHalfScaledVec i) (fun i => k2 * wHalfScaledVec i) =
          (k1 * k2) * quadForm 4 idSpec4.Q wHalfScaledVec wHalfScaledVec := by
        unfold quadForm matVec
        rw [← sumR_mul_left_ext]
        apply sumR_congr_ext
        intro r _
        dsimp only
        have hin : sumR 4 (fun c => idSpec4.Q r c * (k2 * wHalfScaledVec c)) =
            k2 * sumR 4 (fun c => idSpec4.Q r c * wHalfScaledVec c) := by
          rw [← sumR_mul_left_ext]
          apply sumR_congr_ext
          intro c _; ac_rfl
        rw [hin]; ac_rfl
      have hqf12 : quadForm 4 idSpec4.Q wHalfScaledVec wHalfScaledVec = 12 := by decide
      show quadForm 4 idSpec4.Q (fun i => k1 * wHalfScaledVec i) (fun i => k2 * wHalfScaledVec i) =
          sumR 1 (fun a => sumR 1 (fun b => Alpha a j1 * (3 * Alpha b j2)))
      rw [hqf, hqf12]
      simp only [sumR, Int.zero_add]
      rw [hk1, hk2]
      ac_rfl
  · -- (3) `ctrMod q (modInv 2 q * 1) = -((q - 1) / 2)`!
    have hcop2 : Nat.gcd (2 : Int).natAbs q = 1 := by
      have hgcd_rec : Nat.gcd 2 q = Nat.gcd (q % 2) 2 := Nat.gcd_rec 2 q
      change Nat.gcd 2 q = 1
      rw [hgcd_rec, hOdd]; decide
    obtain ⟨m, hm⟩ := modInv_mul_dvd_sub_one 2 q hcop2
    let u := ctrMod q (modInv 2 q * wHalfScaledVec 0)
    let hq_half : Int := (((q - 1) / 2 : Nat) : Int)
    let v := -hq_half
    apply ctrMod_eq_of_dvd_sub q u v (by omega)
    · exact ctrMod_two_mul_abs_lt q _ (by omega) hOdd
    · dsimp only [v, hq_half]; omega
    · obtain ⟨kc, hkc⟩ := ctrMod_dvd_sub q (modInv 2 q)
      have hw0 : wHalfScaledVec 0 = 1 := rfl
      dsimp only [u, v]
      rw [hw0, Int.mul_one]
      have hq_odd : (q : Int) = 2 * hq_half + 1 := by dsimp only [hq_half]; omega
      -- Prove divisibility for `diff = ctrMod q (modInv 2 q) - -hq_half`
      generalize hdiff_eq : ctrMod q (modInv 2 q) - -hq_half = diff
      have h2d : 2 * diff = (q : Int) * (m + 2 * kc + 1) := by
        rw [← hdiff_eq, Int.mul_add, Int.mul_add, Int.mul_one]
        have hq2kc : (q : Int) * (2 * kc) = 2 * ((q : Int) * kc) := by ac_rfl
        rw [hq2kc]
        omega
      refine ⟨diff - hq_half * (m + 2 * kc + 1), ?_⟩
      calc diff = (2 * hq_half + 1) * diff - hq_half * (2 * diff) := by
              rw [Int.add_mul, Int.one_mul]
              have : (2 * hq_half) * diff = hq_half * (2 * diff) := by ac_rfl
              rw [this]; omega
        _ = (q : Int) * diff - hq_half * ((q : Int) * (m + 2 * kc + 1)) := by rw [← hq_odd, h2d]
        _ = (q : Int) * (diff - hq_half * (m + 2 * kc + 1)) := by
              rw [Int.mul_sub]; congr 1; ac_rfl

/-! ## Tooth 2: Modular Wraparound Without the Projection Norm Bound `||w^*||_2 < θ` -/

/-- Centered non-Boolean 4-vector `[-(q-1)/2, -(q-1)/2, -(q-1)/2, (q-1)/2]` for odd `q`. -/
def remark38WrapList (q : Nat) : List Int :=
  let h : Int := (((q - 1) / 2 : Nat) : Int)
  [-h, -h, -h, h]

/-- **Tooth 2 (`tooth2_modular_wraparound_without_projection`)**:
1. **Commitment wraparound without short norm**: for every `q ≥ 2`, `M ≥ 1`, and matrix `A`,
   `w_wrap = [q, 0, ...]` satisfies `A w_wrap ≡ 0 (mod q)` while `w_wrap 0 = q ∉ {0, 1}` and
   `boolDefect (w_wrap 0) ≥ 2 > 0`.
2. **Centered defect wraparound (`FastBool` Remark 3.8)**: for EVERY odd modulus `q ≥ 5`
   (including `qProfileB3 = 2^64 - 59` and `qProfileB4 = 2147483137 * 2147478017`), every coordinate
   of `remark38WrapList q` is centered (`∈ [-(q-1)/2, (q-1)/2]`), NO coordinate lies in `{0, 1}`,
   yet **`q ∣ sumBoolDefect (remark38WrapList q)`**! -/
theorem tooth2_modular_wraparound_without_projection
    (q M nRows : Nat) (A : Mat) (hq5 : 5 ≤ q) (hOdd : q % 2 = 1) (hM : 1 ≤ M) :
    let wWrap : Vec := fun i => if i = 0 then (q : Int) else 0
    let wMod := remark38WrapList q
    let h : Int := (((q - 1) / 2 : Nat) : Int)
    -- (1) Commitment wraparound mod q on non-Boolean vector:
    ((∀ k, k < nRows → ip M (A k) wWrap % (q : Int) = 0) ∧
     wWrap 0 ≠ 0 ∧ wWrap 0 ≠ 1 ∧ 2 ≤ boolDefect (wWrap 0)) ∧
    -- (2) Centered defect wraparound mod q with 0 Boolean coordinates:
    ((∀ x ∈ wMod, -h ≤ x ∧ x ≤ h ∧ x ≠ 0 ∧ x ≠ 1) ∧
     (q : Int) ∣ sumBoolDefect wMod) := by
  dsimp only
  let wWrap : Vec := fun i => if i = 0 then (q : Int) else 0
  let h : Int := (((q - 1) / 2 : Nat) : Int)
  have h2h : 2 * h + 1 = (q : Int) := by dsimp only [h]; omega
  have hh2 : 2 ≤ h := by dsimp only [h]; omega
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_⟩⟩
  · intro k _
    -- `ip M (A k) wWrap = A k 0 * q` since `M ≥ 1`
    have hip_q : ∀ n, 1 ≤ n → ip n (A k) wWrap = (q : Int) * A k 0 := by
      intro n hn
      induction n with
      | zero => omega
      | succ n ihn =>
        by_cases hn0 : n = 0
        · subst hn0
          simp [ip, sumR, wWrap, Int.mul_comm]
        · unfold ip at ihn ⊢
          simp only [sumR, ihn (by omega)]
          have hw : wWrap n = 0 := by dsimp only [wWrap]; simp [hn0]
          rw [hw, Int.mul_zero, Int.add_zero]
    rw [hip_q M hM, Int.mul_emod_right]
  · change (q : Int) ≠ 0; omega
  · change (q : Int) ≠ 1; omega
  · apply boolDefect_ge_two_of_non_bool <;> (change (q : Int) ≠ _; omega)
  · intro x hx
    simp only [remark38WrapList, List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl | rfl <;> (change -h ≤ _ ∧ _ ≤ h ∧ _ ≠ 0 ∧ _ ≠ 1; omega)
  · -- `sumBoolDefect [-h, -h, -h, h] = 3 * (-h)*(-h - 1) + h*(h - 1) = 2 * h * (2 * h + 1) = (2 * h) * q`!
    refine ⟨2 * h, ?_⟩
    unfold remark38WrapList sumBoolDefect boolDefect
    change (-h) * (-h - 1) + ((-h) * (-h - 1) + ((-h) * (-h - 1) + (h * (h - 1) + 0))) =
        (q : Int) * (2 * h)
    rw [← h2h]
    have e1 : (-h) * (-h - 1) = h * h + h := by
      have : (-h) * (-h - 1) = (-h) * (-(h + 1)) := by congr 1; omega
      rw [this, Int.neg_mul, Int.mul_neg, Int.neg_neg, Int.mul_add, Int.mul_one]
    have e2 : h * (h - 1) = h * h - h := by rw [Int.mul_sub, Int.mul_one]
    have e3 : (2 * h + 1) * (2 * h) = 4 * (h * h) + 2 * h := by
      rw [Int.add_mul, Int.one_mul]
      have : (2 * h) * (2 * h) = 4 * (h * h) := by ac_rfl
      rw [this]
    rw [e1, e2, e3]
    omega

/-! ## Tooth 3: Omitting `(V6)` Linear Tie `ℓ^T W' = diag(G)^T Alpha` Breaks Soundness w.p. `1` -/

/-- Identity 2-wire positive-cone spec (`Q = I_2`, `ℓ = [1, 1]`). -/
def idSpec2 : PositiveConeSpec 2 :=
  wireExpansionSpec 2 2 (fun r i => if r = i then 1 else 0)

/-- Non-Boolean 2-vector `w = [2, 0]` (`E(w) = 4 - 2 = 2 ≠ 0`). -/
def wNonBool2 : Vec
  | 0 => 2
  | _ => 0

/-- **Tooth 3 (`tooth3_omitting_v6_linear_tie_breaks_soundness`)**:
The short non-Boolean witness `w = [2, 0]` (`w_0 = 2 ∉ {0, 1}`, `energy = 2 ≠ 0`) with forged
Gram matrix `G_{0,0} := ||w||_2^2 = 4 ≠ ⟨1, w⟩ = 2` passes `(V1)`, `(V2)`, `(V3)`, `(V4)`, `(V5)`,
AND `(V7)` simultaneously for **EVERY** challenge matrix `Alpha` (**probability `1`**!), while
`(V6)` rejects whenever `∃ j < τ, Alpha_{0,j} ≠ 0`! -/
theorem tooth3_omitting_v6_linear_tie_breaks_soundness
    (q kappa d tau nProj : Nat) (bAlpha bProj : Int)
    (hq : 0 < q) (_hBa : 0 ≤ bAlpha)
    (A J : Mat) (Alpha : Mat)
    (hAlpha : ∀ j, j < tau → -bAlpha ≤ Alpha 0 j ∧ Alpha 0 j ≤ bAlpha)
    (hProjBnd : sq nProj (fun r => ctrMod q (ip 2 (J r) wNonBool2)) ≤ bProj * bProj) :
    let p : GramParams :=
      { d := d, kappa := kappa, M := 2, K := 1, tau := tau, nProj := nProj,
        q := q, beta0 := 2, bAlpha := bAlpha, deltaMax := 2 * bAlpha,
        bProj := bProj, theta := 5 }
    let W : Nat → Vec := fun _ => wNonBool2
    let C := honestCommit p A W
    let Y := honestProj p J W
    let Gfake : Mat := fun _ _ => 4
    let W' := honestFold p W Alpha
    -- Non-Boolean witness (`E(w) = 2 ≠ 0`):
    (wNonBool2 0 ≠ 0 ∧ wNonBool2 0 ≠ 1 ∧ energy 2 idSpec2 wNonBool2 = 2) ∧
    -- Passes (V1), (V2), (V3), (V4), (V5), AND (V7) with probability 1 over Alpha:
    (AcceptV1 p Y ∧ AcceptV2 p Gfake ∧ AcceptV3 p W' ∧
     AcceptV4 p A C Alpha W' ∧ AcceptV5 p J Y Alpha W' ∧ AcceptV7 p idSpec2.Q Gfake Alpha W') ∧
    -- Fails (V6) whenever any column challenge Alpha_{0,j} ≠ 0:
    ((∃ j, j < tau ∧ Alpha 0 j ≠ 0) → ¬ AcceptV6 p idSpec2.ell Gfake Alpha W') := by
  dsimp only
  let p : GramParams :=
    { d := d, kappa := kappa, M := 2, K := 1, tau := tau, nProj := nProj,
      q := q, beta0 := 2, bAlpha := bAlpha, deltaMax := 2 * bAlpha,
      bProj := bProj, theta := 5 }
  let W : Nat → Vec := fun _ => wNonBool2
  have hQ_w : quadForm 2 idSpec2.Q wNonBool2 wNonBool2 = 4 := by decide
  have hell_w : ip 2 idSpec2.ell wNonBool2 = 2 := by decide
  have hlin_vec : ∀ (v : Vec) (c : Int),
      ip 2 v (fun i => 0 + wNonBool2 i * c) = ip 2 v wNonBool2 * c := by
    intro v c
    unfold ip
    rw [← sumR_mul_right_ext]
    apply sumR_congr_ext
    intro i _; dsimp only; rw [Int.zero_add]; ac_rfl
  refine ⟨⟨by decide, by decide, by decide⟩, ⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
  · intro a _; exact hProjBnd
  · intro a b _ _; rfl
  · intro j hj
    unfold honestFold bCol
    change sq 2 (fun i => 0 + wNonBool2 i * Alpha 0 j) ≤ (bAlpha * 1 * 2) * (bAlpha * 1 * 2)
    have hsq1 : sq 2 (fun i => 0 + wNonBool2 i * Alpha 0 j) =
        (Alpha 0 j * Alpha 0 j) * sq 2 wNonBool2 := by
      unfold sq; rw [← sumR_mul_left_ext]; apply sumR_congr_ext; intro i _; dsimp only
      rw [Int.zero_add]; ac_rfl
    have hsq_val : sq 2 wNonBool2 = 4 := by decide
    rw [hsq1, hsq_val]
    obtain ⟨hlo, hhi⟩ := hAlpha j hj
    have ha2 : Alpha 0 j * Alpha 0 j ≤ bAlpha * bAlpha := by
      have p1 : 0 ≤ (bAlpha - Alpha 0 j) * (bAlpha + Alpha 0 j) := Int.mul_nonneg (by omega) (by omega)
      have p2 : (bAlpha - Alpha 0 j) * (bAlpha + Alpha 0 j) = bAlpha * bAlpha - Alpha 0 j * Alpha 0 j := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm (Alpha 0 j) bAlpha]; omega
      omega
    have hrhs : (bAlpha * 1 * 2) * (bAlpha * 1 * 2) = 4 * (bAlpha * bAlpha) := by ac_rfl
    rw [hrhs]; omega
  · intro k _ j _
    unfold honestFold honestCommit
    change ip 2 (A k) (fun i => 0 + wNonBool2 i * Alpha 0 j) % (q : Int) =
        (0 + (ip 2 (A k) wNonBool2 % (q : Int)) * Alpha 0 j) % (q : Int)
    rw [hlin_vec (A k) (Alpha 0 j), Int.zero_add]
    conv => rhs; rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod]
  · intro r _ j _
    unfold honestFold honestProj
    change ip 2 (J r) (fun i => 0 + wNonBool2 i * Alpha 0 j) % (q : Int) =
        (0 + ctrMod q (ip 2 (J r) wNonBool2) * Alpha 0 j) % (q : Int)
    rw [hlin_vec (J r) (Alpha 0 j), Int.zero_add]
    conv => rhs; rw [Int.mul_emod, ctrMod_emod_eq q _ hq, ← Int.mul_emod]
  · intro j1 _ j2 _
    have hqf := quadForm_honestFold 2 1 idSpec2.Q W Alpha j1 j2
    unfold honestFold
    rw [hqf]
    change sumR 1 (fun a => sumR 1 (fun b => Alpha a j1 * (quadForm 2 idSpec2.Q wNonBool2 wNonBool2 * Alpha b j2))) =
        sumR 1 (fun a => sumR 1 (fun b => Alpha a j1 * (4 * Alpha b j2)))
    rw [hQ_w]
  · rintro ⟨j, hj, hne⟩ hv6
    have hj6 := hv6 j hj
    unfold honestFold at hj6
    change ip 2 idSpec2.ell (fun i => 0 + wNonBool2 i * Alpha 0 j) = 0 + 4 * Alpha 0 j at hj6
    rw [hlin_vec idSpec2.ell (Alpha 0 j), hell_w] at hj6
    exact hne (by omega)

/-! ## Tooth 4: Composite 16-Bit RNS `p_1 = 12289` Coprimality Failure on Wide Stage-2 Challenge -/

def pA1_1 : Nat := 12289
def pA1_2 : Nat := 40961
def pA1_3 : Nat := 61441
def qProfileA1 : Nat := pA1_1 * pA1_2 * pA1_3

/-- Identity 1-wire positive-cone spec (`Q = [[1]]`, `ℓ = [1]`). -/
def idSpec1 : PositiveConeSpec 1 :=
  wireExpansionSpec 1 1 (fun _ _ => 1)

/-- **Tooth 4 (`tooth4_composite_rns_12289_coprimality_failure`)**:
Over `Profile A1`'s 3-prime 16-bit RNS modulus `q_A1 = 12289 * 40961 * 61441`:
1. `w_bad = [1]` and forged commitment `C_0 = [1 + 40961 * 61441]` (under `A = I_1, J = I_1`)
   **pass** commitment check modulo `40961 * 61441`, **fail** modulo `12289` (and hence fail mod `q_A1`),
   and ANY vector `w` opening `C_0` mod `q_A1` has centered representative `2516684802 ∉ {0, 1}`!
2. Yet for **every** wide Stage-2 challenge `Alpha` divisible by `12289` (`∀ j < τ, 12289 ∣ Alpha_{0,j}`),
   `W'_{:,j} = Alpha_{0,j} • w_bad` **passes ALL SEVEN VERIFIER CHECKS `(V1)–(V7)`**!
3. Explicitly exhibits TWO accepting transcripts (`Alpha^{(0)} = 0` and `Alpha^{(1)} = 12289`) with
   nonzero challenge difference `δ = 12289 ≠ 0` (`gcd(12289, q_A1) = 12289 ≠ 1`), proving
   Assumption 1 (`∀ p ∣ q, p > Δ_max`) is strictly load-bearing! -/
theorem tooth4_composite_rns_12289_coprimality_failure :
    let p : GramParams :=
      { d := 1, kappa := 1, M := 1, K := 1, tau := 1, nProj := 1,
        q := qProfileA1, beta0 := 1, bAlpha := 12289, deltaMax := 24578,
        bProj := 1, theta := 4 }
    let A : Mat := fun _ _ => 1
    let J : Mat := fun _ _ => 1
    let wBad : Vec := fun _ => 1
    let Cforged : Nat → Vec := fun _ _ => 1 + ((pA1_2 * pA1_3 : Nat) : Int)
    let Y : Nat → Vec := fun _ _ => 1
    let G : Mat := fun _ _ => 1
    let Alpha0 : Mat := fun _ _ => 0
    let Alpha1 : Mat := fun _ _ => 12289
    let W0 : Nat → Vec := fun _ _ => 0
    let W1 : Nat → Vec := fun _ _ => 12289
    -- (1) Passes mod (40961 * 61441), FAILS mod 12289 and mod q_A1, unique centered opening = 2516684802:
    (ip 1 (A 0) wBad % ((pA1_2 * pA1_3 : Nat) : Int) = Cforged 0 0 % ((pA1_2 * pA1_3 : Nat) : Int) ∧
     ip 1 (A 0) wBad % (pA1_1 : Int) ≠ Cforged 0 0 % (pA1_1 : Int) ∧
     ip 1 (A 0) wBad % (qProfileA1 : Int) ≠ Cforged 0 0 % (qProfileA1 : Int) ∧
     ctrMod qProfileA1 (Cforged 0 0) = 2516684802 ∧
     boolDefect (ctrMod qProfileA1 (Cforged 0 0)) ≠ 0) ∧
    -- (2) Nonzero fork difference δ = 12289 violates coprimality (`gcd(12289, q_A1) = 12289`):
    (Alpha1 0 0 - Alpha0 0 0 = 12289 ∧
     Nat.gcd (Alpha1 0 0 - Alpha0 0 0).natAbs qProfileA1 = 12289) ∧
    -- (3) BOTH transcripts pass ALL SEVEN VERIFIER CHECKS (V1)–(V7) over q_A1:
    AcceptGram p idSpec1 A J Cforged Y G Alpha0 W0 ∧
    AcceptGram p idSpec1 A J Cforged Y G Alpha1 W1 := by
  dsimp only
  refine ⟨by decide, by decide, ?_, ?_⟩
  · refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
    · intro a _; dsimp only; decide
    · intro a b _ _; rfl
    · intro j _; dsimp only; decide
    · intro k _ j _; dsimp only; decide
    · intro r _ j _; dsimp only; decide
    · intro j _; dsimp only; decide
    · intro j1 _ j2 _; dsimp only; decide
  · refine ⟨⟨?_, ?_, ?_, ?_, ?_, ?_⟩, ?_⟩
    · intro a _; dsimp only; decide
    · intro a b _ _; rfl
    · intro j _; dsimp only; decide
    · intro k _ j _; dsimp only; decide
    · intro r _ j _; dsimp only; decide
    · intro j _; dsimp only; decide
    · intro j1 _ j2 _; dsimp only; decide

/-! ## 5. Tooth 7 — 1-Sparse `w = θ · e_0` Projection Bypass When `B_proj ≥ √R · θ` -/

/-- 1-sparse integer vector `w = t · e_0` (`w 0 = t`, `w i = 0` for `i ≥ 1`). -/
def sparseCoord0Vec (t : Int) : Vec :=
  fun i => if i = 0 then t else 0

private theorem sq_sparseCoord0Vec (t : Int) :
    ∀ m : Nat, sq (m + 1) (sparseCoord0Vec t) = t * t
  | 0 => by simp [sq, sumR, sparseCoord0Vec]
  | n + 1 => by
    have ih := sq_sparseCoord0Vec t n
    change sq (n + 1) (sparseCoord0Vec t) +
      sparseCoord0Vec t (n + 1) * sparseCoord0Vec t (n + 1) = t * t
    rw [ih]
    simp [sparseCoord0Vec]

private theorem ip_sparseCoord0Vec (t : Int) (j : Vec) :
    ∀ m : Nat, ip (m + 1) j (sparseCoord0Vec t) = j 0 * t
  | 0 => by simp [ip, sumR, sparseCoord0Vec]
  | n + 1 => by
    have ih := ip_sparseCoord0Vec t j n
    change ip (n + 1) j (sparseCoord0Vec t) + j (n + 1) * sparseCoord0Vec t (n + 1) = j 0 * t
    rw [ih]
    simp [sparseCoord0Vec]

/-- **Tooth 7 (`tooth7_sparse_theta_passes_when_bProj_ge_sqrtR_theta`) — 1-Sparse `w = θ · e_0` Passes `(V1)` Identically When `R · θ^2 ≤ B_proj^2`**:
1. **General Counterexample**: Whenever `(p.nProj : Int) * (p.theta * p.theta) ≤ p.bProj * p.bProj`
   (with `3 ≤ p.q`, `p.q % 2 = 1`, `1 ≤ p.M`, `0 ≤ p.theta`, and `2 * p.theta < p.q`), the 1-sparse
   vector `w = θ · e_0` satisfies `sq p.M w = p.theta^2` (violating `sq p.M w < p.theta^2`), yet
   for **every** ternary projection matrix `J` (`∀ r < p.nProj, -1 ≤ J r 0 ∧ J r 0 ≤ 1`, covering
   100% of `Bin_1`, binary `{0, 1}`, signed `{-1, +1}`, and `KN^{(1)}` matrices),
   `sq p.nProj (fun r => ctrMod p.q (ip p.M (J r) w)) ≤ p.bProj * p.bProj` (passing `(V1)` with
   probability `1`)!
2. **Concrete Witness vs Repaired `CertifiedProfile`**:
   - At the retired `R = 256, θ = 2304, B_proj = 36864` setting, `256 * 2304^2 = 36864^2`, triggering (1).
   - Under repaired `CertifiedProfile` (`profileB3_M20_K256_Bin1`, where `B_proj = 36864 < θ = 40960`),
     `p.bProj < p.theta`, and **any single nonzero entry** `J r0 0 ∈ {-1, 1}` (`r0 < p.nProj`) forces
     `sq p.nProj (fun r => ctrMod p.q (ip p.M (J r) (θ · e_0))) > p.bProj * p.bProj`! -/
theorem tooth7_sparse_theta_passes_when_bProj_ge_sqrtR_theta :
    -- (1) General `100%` pass theorem whenever `R * θ^2 ≤ B_proj^2`:
    (∀ (p : GramParams),
      3 ≤ p.q → p.q % 2 = 1 → 1 ≤ p.M → 0 ≤ p.theta → 2 * p.theta < (p.q : Int) →
      (p.nProj : Int) * (p.theta * p.theta) ≤ p.bProj * p.bProj →
      let w := sparseCoord0Vec p.theta
      sq p.M w = p.theta * p.theta ∧
      (∀ J : Mat, (∀ r, r < p.nProj → -1 ≤ J r 0 ∧ J r 0 ≤ 1) →
        sq p.nProj (fun r => ctrMod p.q (ip p.M (J r) w)) ≤ p.bProj * p.bProj)) ∧
    -- (2) Retired `(R = 256, θ = 2304, B_proj = 36864)` hits `R * θ^2 = B_proj^2` identically,
    -- whereas repaired `profileB3_M20_K256_Bin1` (`θ = 40960 > B_proj = 36864`) rejects on ANY single nonzero row `J r0 0 ∈ {-1, 1}`:
    ((256 : Int) * (2304 * 2304) = 36864 * 36864 ∧
     profileB3_M20_K256_Bin1.bProj < profileB3_M20_K256_Bin1.theta ∧
     (∀ (J : Mat) (r0 : Nat),
        r0 < profileB3_M20_K256_Bin1.nProj →
        (J r0 0 = -1 ∨ J r0 0 = 1) →
        profileB3_M20_K256_Bin1.bProj * profileB3_M20_K256_Bin1.bProj <
          sq profileB3_M20_K256_Bin1.nProj
            (fun r => ctrMod profileB3_M20_K256_Bin1.q
              (ip profileB3_M20_K256_Bin1.M (J r) (sparseCoord0Vec profileB3_M20_K256_Bin1.theta))))) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro p hq3 hOdd hM hth h2th hRth
    dsimp only
    have hM_eq : p.M = (p.M - 1) + 1 := by omega
    have hsq_w : sq p.M (sparseCoord0Vec p.theta) = p.theta * p.theta := by
      rw [hM_eq]; exact sq_sparseCoord0Vec p.theta (p.M - 1)
    refine ⟨hsq_w, ?_⟩
    intro J hJ
    have hrow_sq : ∀ r, r < p.nProj →
        (fun r' => ctrMod p.q (ip p.M (J r') (sparseCoord0Vec p.theta))) r *
        (fun r' => ctrMod p.q (ip p.M (J r') (sparseCoord0Vec p.theta))) r ≤
        p.theta * p.theta := by
      intro r hr
      dsimp only
      have hip_r : ip p.M (J r) (sparseCoord0Vec p.theta) = J r 0 * p.theta := by
        rw [hM_eq]; exact ip_sparseCoord0Vec p.theta (J r) (p.M - 1)
      rw [hip_r]
      have hJr := hJ r hr
      have hbnd : -p.theta ≤ J r 0 * p.theta ∧ J r 0 * p.theta ≤ p.theta := by
        have h1 : (-1 : Int) * p.theta ≤ J r 0 * p.theta := Int.mul_le_mul_of_nonneg_right hJr.1 hth
        have h2 : J r 0 * p.theta ≤ (1 : Int) * p.theta := Int.mul_le_mul_of_nonneg_right hJr.2 hth
        omega
      have hctr_eq : ctrMod p.q (J r 0 * p.theta) = J r 0 * p.theta :=
        ctrMod_eq_of_dvd_sub p.q _ (J r 0 * p.theta) (by omega)
          (ctrMod_two_mul_abs_lt p.q _ hq3 hOdd) (by omega)
          (ctrMod_dvd_sub p.q (J r 0 * p.theta))
      rw [hctr_eq]
      have p1 : 0 ≤ (p.theta - J r 0 * p.theta) * (p.theta + J r 0 * p.theta) :=
        Int.mul_nonneg (by omega) (by omega)
      have p2 : (p.theta - J r 0 * p.theta) * (p.theta + J r 0 * p.theta) =
          p.theta * p.theta - (J r 0 * p.theta) * (J r 0 * p.theta) := by
        rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm (J r 0 * p.theta) p.theta]; omega
      omega
    have hsum := sumR_le_const p.nProj _ (p.theta * p.theta) hrow_sq
    unfold sq
    exact Int.le_trans hsum hRth
  · decide
  · decide
  · intro J r0 hr0 hJr0
    let p := profileB3_M20_K256_Bin1
    have hcoord := coord_sq_le_sq p.nProj
      (fun r => ctrMod p.q (ip p.M (J r) (sparseCoord0Vec p.theta))) r0 hr0
    have hM_eq : p.M = (p.M - 1) + 1 := by decide
    have hip_r0 : ip p.M (J r0) (sparseCoord0Vec p.theta) = J r0 0 * p.theta := by
      rw [hM_eq]; exact ip_sparseCoord0Vec p.theta (J r0) (p.M - 1)
    rw [hip_r0] at hcoord
    have hq3 : 3 ≤ p.q := by decide
    have hOdd : p.q % 2 = 1 := by decide
    have hctr_r0 : ctrMod p.q (J r0 0 * p.theta) * ctrMod p.q (J r0 0 * p.theta) = p.theta * p.theta := by
      rcases hJr0 with hm1 | hp1
      · rw [hm1]
        have hc : ctrMod p.q ((-1 : Int) * p.theta) = -p.theta :=
          ctrMod_eq_of_dvd_sub p.q _ (-p.theta) (by decide)
            (ctrMod_two_mul_abs_lt p.q _ hq3 hOdd) (by decide)
            (by simpa using ctrMod_dvd_sub p.q (-p.theta))
        rw [hc, Int.neg_mul, Int.mul_neg, Int.neg_neg]
      · rw [hp1]
        have hc : ctrMod p.q ((1 : Int) * p.theta) = p.theta :=
          ctrMod_eq_of_dvd_sub p.q _ p.theta (by decide)
            (ctrMod_two_mul_abs_lt p.q _ hq3 hOdd) (by decide)
            (by simpa using ctrMod_dvd_sub p.q p.theta)
        rw [hc]
    rw [hctr_r0] at hcoord
    have hlt : p.bProj * p.bProj < p.theta * p.theta := by decide
    exact Int.lt_of_lt_of_le hlt hcoord

/-- Alias for `tooth7_sparse_theta_passes_when_bProj_ge_sqrtR_theta`. -/
theorem tooth7_sparse_theta_passes_when_R_theta_sq_le_bProj_sq :
    (∀ (p : GramParams),
      3 ≤ p.q → p.q % 2 = 1 → 1 ≤ p.M → 0 ≤ p.theta → 2 * p.theta < (p.q : Int) →
      (p.nProj : Int) * (p.theta * p.theta) ≤ p.bProj * p.bProj →
      let w := sparseCoord0Vec p.theta
      sq p.M w = p.theta * p.theta ∧
      (∀ J : Mat, (∀ r, r < p.nProj → -1 ≤ J r 0 ∧ J r 0 ≤ 1) →
        sq p.nProj (fun r => ctrMod p.q (ip p.M (J r) w)) ≤ p.bProj * p.bProj)) ∧
    ((256 : Int) * (2304 * 2304) = 36864 * 36864 ∧
     profileB3_M20_K256_Bin1.bProj < profileB3_M20_K256_Bin1.theta ∧
     (∀ (J : Mat) (r0 : Nat),
        r0 < profileB3_M20_K256_Bin1.nProj →
        (J r0 0 = -1 ∨ J r0 0 = 1) →
        profileB3_M20_K256_Bin1.bProj * profileB3_M20_K256_Bin1.bProj <
          sq profileB3_M20_K256_Bin1.nProj
            (fun r => ctrMod profileB3_M20_K256_Bin1.q
              (ip profileB3_M20_K256_Bin1.M (J r) (sparseCoord0Vec profileB3_M20_K256_Bin1.theta))))) :=
  tooth7_sparse_theta_passes_when_bProj_ge_sqrtR_theta

/-! ## Sharpness of integer and machine bounds -/

open PositiveConeGram.Gates.Srel (p60)
open PositiveConeGram.Gates.Defect (accumulate)

/-- One more nonzero defect reaches the excluded endpoint. The word still represents it. -/
theorem tooth_p60_half_boundary :
    let xs : List Int := [-759250124, -27388, -166, -11]
    (accumulate xs).toNat = p60 / 2 - 2 ∧
    (accumulate (xs ++ [-1])).toNat = p60 / 2 ∧
    sumBoolDefect (xs ++ [-1]) = ((p60 / 2 : Nat) : Int) := by
  decide +kernel

/-- The first possible positive multiple of P60 is attained with just six inputs. -/
theorem tooth_p60_first_zero :
    let xs : List Int := [-1518500249, -38497, -270, -14, -3, -2]
    sumBoolDefect xs = 2 * (p60 : Int) ∧ (accumulate xs).toNat = 2 * p60 ∧
    (accumulate xs).toNat % p60 = 0 ∧ ¬ (∀ x ∈ xs, x = 0 ∨ x = 1) := by
  decide +kernel

/-- All seven summands fit. Only the last addition wraps the u64 accumulator. -/
theorem tooth_u64_first_wrap :
    let xs : List Int := [-4294967295, -65535, -255, -15, -3, -1]
    (accumulate xs).toNat = 2^64 - 2 ∧ sumBoolDefect (xs ++ [-1]) = 2^64 ∧
    accumulate (xs ++ [-1]) = 0 ∧ (∀ x ∈ xs ++ [-1], boolDefect x < 2^64) := by
  decide +kernel

/-- The signed i8 endpoints at shift 45 attain both bounds. A shift of 46 is
rejected even on a zero coefficient and a zero wire. -/
theorem tooth_weighted_shift_boundary :
    Srel.weight (45 * 2^24, -128) = -(2^52) ∧
    Srel.weight (45 * 2^24, 127) = 127 * 2^45 ∧
    Spliff.Srel.checkRow #[false,true] ⟨#[(45 * 2^24, 0)], .weighted⟩ = true ∧
    Spliff.Srel.checkRow #[false,true] ⟨#[(46 * 2^24, 0)], .weighted⟩ = false := by
  decide +kernel

/-- Releasing the top bit is unsound at the very next input sum. -/
theorem tooth_compressor_arity :
    ∃ hi : Int, hi ≠ 0 ∧ hi ≠ 1 ∧
      boolDefect (8 - 4*hi) + boolDefect 0 = 0 ∧
      boolDefect 0 + boolDefect 0 + boolDefect (16 - 8*hi) = 0 ∧
      boolDefect 0 + boolDefect 0 + boolDefect 0 + boolDefect (32 - 16*hi) = 0 :=
  ⟨2, by decide⟩

/-- A symmetric nonzero off-diagonal by itself does not guarantee two pivots.
The all-ones block has three kernel vectors over the ternary alphabet. -/
theorem tooth_rank_one_coupling :
    let D : Mat := fun _ _ => 1
    IsSymm 2 D ∧ D 0 1 ≠ 0 ∧ ¬ HasNonzero2x2Minor 2 D ∧
    countVec [-1,0,1] 2 (fun v => allRangeBool 2 (fun r => decide (matVec 2 D v r = 0))) = 3 := by
  refine ⟨fun _ _ _ _ => rfl, by decide, ?_, by decide +kernel⟩
  rintro ⟨_,_,_,_,_,_,_,_,h⟩
  exact h rfl

/-- Dropping the mixed columns accepts two different isotropic axes. -/
theorem tooth_diagonal_only_gram :
    let M : Mat := fun i j => if i = j then 1 else 0
    quadForm 2 offDiag2 (M 0) (M 0) = 0 ∧ quadForm 2 offDiag2 (M 1) (M 1) = 0 ∧
    quadForm 2 offDiag2 (M 0) (M 1) = 1 ∧ gramZeroBool 2 2 offDiag2 M = false := by
  decide +kernel


end PositiveConeGram.Falsifiers
