import Spliff.LeafSumcheck
import Spliff.P60
import PositiveConeGram.TopLevel
import PositiveConeGram.Gadgets

/-!
# SPLIFF hiding, simulation, and PM60 masks

## The shipped protocol (PM60)

1. **Whiteout lifts and the mod-4 sampler** (`whiteout_mod4_challenge_unit_in_R60`,
   `whiteout_mod4_irs_zero_tv_simulation`). Bounded lifts give units. The 64 mass
   transfers of `Lines.step` compose to `ρ^64` times the target law: a field
   identity. Its reading as a sub-Markov chain, the constant acceptance mass and
   the transfer to the fixed-point sampler of
   `crates/spliff-prover/src/terminal.rs` are in `Spliff.ConfidenceTheorems`.
2. **Mask limbs** (`V4.stat_limb_sum_exactly_uniform`,
   `V4.compact_limb_sum_exactly_uniform`, `linear_tie_limb_mask_hides_nonconstant`).
   Each four-limb group that `uniform_groups` writes has a sum that is exactly
   uniform modulo `P60`, so the 63 non-constant coefficients of a tie ring are a
   one-time pad of the witness part.
3. **Statistical tags** (`V4.pm60_statistical_hiding`). The root alone is the hash
   and the tie rings are leakage: given the ties, (key, root) is within `2^-128`
   of (key, uniform), under a collision law for the key family that is a
   hypothesis here.
4. **Libra masking of the direct sumcheck**
   (`LibraSlot.masked_sumcheck_pad_bijection`,
   `LibraSlot.masked_sumcheck_exact_zero_knowledge`). For fixed challenges the pads
   and the transcript of `crates/spliff-prover/src/sumcheck.rs::prove_masked`
   determine each other, for every witness.

## An earlier design (sections 1 to 7)

Sections 1 to 7 are about a protocol the Rust does not run: a sumcheck over the
cubic extension of `2^61 - 1` with three mask coefficients per round and
nonce-masked terminal evaluations, a box-rejection response, and a commitment
hidden by a one-time pad of uniform residues. They are kept as statements about
that model. None of them is a statement about the PM60 prover, and the Module-LWE
step they mention is not modeled: the pad is uniform by definition.
-/

namespace Spliff.ZK

open Lean.Grind _root_.PositiveConeGram.SchwartzZippel _root_.PositiveConeGram.Extraction
  _root_.PositiveConeGram.Gadgets _root_.PositiveConeGram.TopLevel
set_option autoImplicit false
set_option maxHeartbeats 1500000

/-! ## Earlier design, sections 1 to 7 (`Fp3` Libra, box rejection, uniform-pad commitment)

Not the shipped protocol: see the module header. -/

/-! ## 1. Invertible Powers of `2` in `Fp3` (`p = 2^{61} - 1` is odd) -/

/-- Exact multiplicative inverse of `2` in `Fp3`: `(p + 1) / 2 = 2^{60}`. -/
def inv2Fp3 : Fp3 := ⟨⟨(p + 1) / 2, by decide⟩, 0, 0⟩

theorem two_mul_inv2Fp3 : (2 : Fp3) * inv2Fp3 = 1 := by
  decide +kernel

theorem inv2Fp3_mul_two : inv2Fp3 * (2 : Fp3) = 1 := by
  decide +kernel

def pow2Fp3 : Nat → Fp3
  | 0 => 1
  | n + 1 => (2 : Fp3) * pow2Fp3 n

def powInv2Fp3 : Nat → Fp3
  | 0 => 1
  | n + 1 => inv2Fp3 * powInv2Fp3 n

theorem pow2Fp3_mul_powInv2Fp3 (n : Nat) : pow2Fp3 n * powInv2Fp3 n = 1 := by
  induction n with
  | zero => simp [pow2Fp3, powInv2Fp3, Semiring.one_mul]
  | succ n ih =>
    simp only [pow2Fp3, powInv2Fp3]
    calc ((2 : Fp3) * pow2Fp3 n) * (inv2Fp3 * powInv2Fp3 n)
        = ((2 : Fp3) * inv2Fp3) * (pow2Fp3 n * powInv2Fp3 n) := by grind only
      _ = 1 * 1 := by rw [two_mul_inv2Fp3, ih]
      _ = 1 := by rw [Semiring.one_mul]

theorem powInv2Fp3_mul_pow2Fp3 (n : Nat) : powInv2Fp3 n * pow2Fp3 n = 1 := by
  rw [CommSemiring.mul_comm, pow2Fp3_mul_powInv2Fp3]

/-! ## 2. Quadratic Polynomial Arithmetic (`Quad.eval q r = q.c + r * (q.b + r * q.a)`) -/

def addQuad (p1 p2 : Quad Fp3) : Quad Fp3 :=
  { c := p1.c + p2.c, b := p1.b + p2.b, a := p1.a + p2.a }

def subQuad (p1 p2 : Quad Fp3) : Quad Fp3 :=
  { c := p1.c - p2.c, b := p1.b - p2.b, a := p1.a - p2.a }

def zeroQuad : Quad Fp3 := { c := 0, b := 0, a := 0 }

theorem eval_addQuad (x : Fp3) (p1 p2 : Quad Fp3) :
    (addQuad p1 p2).eval x = p1.eval x + p2.eval x := by
  simp only [addQuad, Quad.eval]; grind only

theorem eval_subQuad (x : Fp3) (p1 p2 : Quad Fp3) :
    (subQuad p1 p2).eval x = p1.eval x - p2.eval x := by
  simp only [subQuad, Quad.eval]; grind only

theorem quad_sum01 (q : Quad Fp3) :
    q.eval 0 + q.eval 1 = (2 : Fp3) * q.c + q.b + q.a := by
  simp only [Quad.eval]; grind only

/-- A `d`-round sumcheck transcript `(claim, quads)` over fixed verifier challenges `rs : Nat → Fp3`. -/
structure SumcheckTranscript (d : Nat) where
  claim : Fp3
  quads : Nat → Quad Fp3

/-- Canonical equality of `d`-round sumcheck transcripts (comparing `claim` and rounds `0 .. d - 1`). -/
def TranscriptEq (d : Nat) (t1 t2 : SumcheckTranscript d) : Prop :=
  t1.claim = t2.claim ∧ ∀ k, k < d → t1.quads k = t2.quads k

/-- Verifier algebraic consistency predicate on a `d`-round sumcheck transcript (`d ≥ 1`):
    round `0` sums to `claim`, and for each `k + 1 < d`, round `k + 1` sums to `(quads k).eval (rs k)`. -/
def ValidSumcheckChain (d : Nat) (rs : Nat → Fp3) (t : SumcheckTranscript d) : Prop :=
  (0 < d → (t.quads 0).eval 0 + (t.quads 0).eval 1 = t.claim) ∧
  (∀ k, k + 1 < d → (t.quads (k + 1)).eval 0 + (t.quads (k + 1)).eval 1 = (t.quads k).eval (rs k))

/-- Key rigidity lemma: in any two valid sumcheck chains over the same challenges `rs`, if their
    claimed sum `claim` AND all `(b_k, a_k)` linear/quadratic coefficients agree for `k < d`,
    then their constant terms `c_k` (and thus full `Quad`s!) agree identically across all `k < d`! -/
theorem validSumcheckChain_determined_by_claim_and_ba (d : Nat) (rs : Nat → Fp3)
    (t1 t2 : SumcheckTranscript d)
    (hv1 : ValidSumcheckChain d rs t1) (hv2 : ValidSumcheckChain d rs t2)
    (hClaim : t1.claim = t2.claim)
    (hBA : ∀ k, k < d → (t1.quads k).b = (t2.quads k).b ∧ (t1.quads k).a = (t2.quads k).a) :
    TranscriptEq d t1 t2 := by
  refine ⟨hClaim, ?_⟩
  intro k hk
  induction k with
  | zero =>
    have h0_1 := hv1.1 hk
    have h0_2 := hv2.1 hk
    rw [quad_sum01] at h0_1 h0_2
    obtain ⟨hb0, ha0⟩ := hBA 0 hk
    have h2c : (2 : Fp3) * (t1.quads 0).c = (2 : Fp3) * (t2.quads 0).c := by
      have : (2 : Fp3) * (t1.quads 0).c + (t1.quads 0).b + (t1.quads 0).a =
             (2 : Fp3) * (t2.quads 0).c + (t2.quads 0).b + (t2.quads 0).a := by
        rw [h0_1, h0_2, hClaim]
      rw [hb0, ha0] at this
      grind only
    have hc : (t1.quads 0).c = (t2.quads 0).c := by
      calc (t1.quads 0).c
          = (inv2Fp3 * (2 : Fp3)) * (t1.quads 0).c := by rw [inv2Fp3_mul_two, Semiring.one_mul]
        _ = inv2Fp3 * ((2 : Fp3) * (t1.quads 0).c) := by grind only
        _ = inv2Fp3 * ((2 : Fp3) * (t2.quads 0).c) := by rw [h2c]
        _ = (inv2Fp3 * (2 : Fp3)) * (t2.quads 0).c := by grind only
        _ = (t2.quads 0).c := by rw [inv2Fp3_mul_two, Semiring.one_mul]
    cases hq1 : t1.quads 0; cases hq2 : t2.quads 0
    simp only [hq1, hq2] at hc hb0 ha0
    subst hc hb0 ha0; rfl
  | succ k ih =>
    have hprev := ih (by omega)
    have hs1 := hv1.2 k hk
    have hs2 := hv2.2 k hk
    rw [quad_sum01] at hs1 hs2
    obtain ⟨hbk, hak⟩ := hBA (k + 1) hk
    have h2c : (2 : Fp3) * (t1.quads (k + 1)).c = (2 : Fp3) * (t2.quads (k + 1)).c := by
      have : (2 : Fp3) * (t1.quads (k + 1)).c + (t1.quads (k + 1)).b + (t1.quads (k + 1)).a =
             (2 : Fp3) * (t2.quads (k + 1)).c + (t2.quads (k + 1)).b + (t2.quads (k + 1)).a := by
        rw [hs1, hs2, hprev]
      rw [hbk, hak] at this
      grind only
    have hc : (t1.quads (k + 1)).c = (t2.quads (k + 1)).c := by
      calc (t1.quads (k + 1)).c
          = (inv2Fp3 * (2 : Fp3)) * (t1.quads (k + 1)).c := by rw [inv2Fp3_mul_two, Semiring.one_mul]
        _ = inv2Fp3 * ((2 : Fp3) * (t1.quads (k + 1)).c) := by grind only
        _ = inv2Fp3 * ((2 : Fp3) * (t2.quads (k + 1)).c) := by rw [h2c]
        _ = (inv2Fp3 * (2 : Fp3)) * (t2.quads (k + 1)).c := by grind only
        _ = (t2.quads (k + 1)).c := by rw [inv2Fp3_mul_two, Semiring.one_mul]
    cases hq1 : t1.quads (k + 1); cases hq2 : t2.quads (k + 1)
    simp only [hq1, hq2] at hc hbk hak
    subst hc hbk hak; rfl

/-! ## 3. Libra Univariate-Sum Mask `R(X_0, …, X_{d-1}) = ∑_{k < d} u_k(X_k)` over `Fp3` -/

/-- `3d` field mask coefficients `u_k(X) = c_k + b_k X + a_k X^2` (`k < d`). -/
abbrev LibraMask := Nat → Quad Fp3

/-- Hypercube sum of `R(X_0, …, X_{d-1})` over `{0, 1}^d`:
    `∑_{x ∈ {0,1}^d} R(x) = 2^{d - 1} ∑_{j < d} (u_j(0) + u_j(1))` (for `d ≥ 1`). -/
def libraTotalSum (d : Nat) (mask : LibraMask) : Fp3 :=
  if d = 0 then 0
  else pow2Fp3 (d - 1) * total d (fun j => (mask j).eval 0 + (mask j).eval 1)

/-- Suffix hypercube sum `∑_{j = k + 1}^{d - 1} (u_j(0) + u_j(1))`. -/
def suffixSum01 (d : Nat) (mask : LibraMask) (k : Nat) : Fp3 :=
  total (d - (k + 1)) (fun t => (mask (k + 1 + t)).eval 0 + (mask (k + 1 + t)).eval 1)

theorem suffixSum01_split (d : Nat) (mask : LibraMask) (k : Nat) (hk : k + 1 < d) :
    suffixSum01 d mask k =
      ((mask (k + 1)).eval 0 + (mask (k + 1)).eval 1) + suffixSum01 d mask (k + 1) := by
  unfold suffixSum01
  have hlen : d - (k + 1) = (d - (k + 2)) + 1 := by omega
  have hshift : ∀ (m : Nat) (f : Nat → Fp3),
      total (m + 1) f = f 0 + total m (fun t => f (t + 1)) := by
    intro m f; induction m with
    | zero => dsimp [total]; grind only
    | succ m ih =>
      change total (m + 1) f + f (m + 1) = f 0 + (total m (fun t => f (t + 1)) + f (m + 1))
      rw [ih]
      grind only
  rw [hlen, hshift]
  congr 1
  have hcong : ∀ m, total m (fun t => (mask (k + 1 + (t + 1))).eval 0 + (mask (k + 1 + (t + 1))).eval 1) =
      total m (fun t => (mask (k + 2 + t)).eval 0 + (mask (k + 2 + t)).eval 1) := by
    intro m; induction m with
    | zero => rfl
    | succ m ih =>
      simp only [total, ih]
      have heq : k + 1 + (m + 1) = k + 2 + m := by omega
      rw [heq]
  exact hcong (d - (k + 2))

/-- Round-`k` univariate polynomial `∑_{x_{>k} ∈ {0,1}^{d-1-k}} R(r_0,…,r_{k-1}, X, x_{>k})`. -/
def libraRoundQuad (d : Nat) (mask : LibraMask) (rs : Nat → Fp3) (k : Nat) : Quad Fp3 :=
  if _hk : k < d then
    let scale := pow2Fp3 (d - 1 - k)
    let prefixVal := total k (fun j => (mask j).eval (rs j))
    let suffixVal := if k + 1 < d then pow2Fp3 (d - 2 - k) * suffixSum01 d mask k else 0
    { c := scale * ((mask k).c + prefixVal) + suffixVal,
      b := scale * (mask k).b,
      a := scale * (mask k).a }
  else zeroQuad

theorem libraRoundQuad_round0_sum (d : Nat) (hd : 0 < d) (mask : LibraMask) (rs : Nat → Fp3) :
    (libraRoundQuad d mask rs 0).eval 0 + (libraRoundQuad d mask rs 0).eval 1 =
      libraTotalSum d mask := by
  rw [quad_sum01]
  unfold libraRoundQuad libraTotalSum
  have hd_ne : d ≠ 0 := by omega
  simp only [hd, hd_ne, ↓reduceDIte, ↓reduceIte, Nat.sub_zero, total, Semiring.add_zero]
  by_cases h1 : 1 < d
  · simp only [h1, ↓reduceIte]
    have hpow : pow2Fp3 (d - 1) = (2 : Fp3) * pow2Fp3 (d - 2) := by
      have hs : d - 1 = (d - 2) + 1 := by omega
      rw [hs, pow2Fp3]
    have htot_split : total d (fun j => (mask j).eval 0 + (mask j).eval 1) =
        ((mask 0).eval 0 + (mask 0).eval 1) + suffixSum01 d mask 0 := by
      unfold suffixSum01
      have hshift : ∀ (m : Nat) (f : Nat → Fp3),
          total (m + 1) f = f 0 + total m (fun t => f (1 + t)) := by
        intro m f; induction m with
        | zero => dsimp [total]; grind only
        | succ m ih =>
          change total (m + 1) f + f (m + 1) = f 0 + (total m (fun t => f (1 + t)) + f (1 + m))
          rw [ih]
          have : 1 + m = m + 1 := by omega
          rw [this]; grind only
      have hd1 : d = (d - 1) + 1 := by omega
      conv => lhs; rw [hd1]
      rw [hshift]
    rw [htot_split, quad_sum01 (mask 0), hpow]
    grind only
  · have hd1 : d = 1 := by omega
    subst hd1
    simp only [Nat.lt_irrefl, ↓reduceIte, Nat.sub_self, pow2Fp3, total, quad_sum01]
    grind only

theorem libraRoundQuad_step_sum (d : Nat) (mask : LibraMask) (rs : Nat → Fp3)
    (k : Nat) (hk : k + 1 < d) :
    (libraRoundQuad d mask rs (k + 1)).eval 0 + (libraRoundQuad d mask rs (k + 1)).eval 1 =
      (libraRoundQuad d mask rs k).eval (rs k) := by
  rw [quad_sum01]
  have hk0 : k < d := by omega
  unfold libraRoundQuad
  simp only [hk0, hk, ↓reduceDIte, ↓reduceIte]
  have hpow_k : pow2Fp3 (d - 1 - k) = (2 : Fp3) * pow2Fp3 (d - 2 - k) := by
    have hs : d - 1 - k = (d - 2 - k) + 1 := by omega
    rw [hs, pow2Fp3]
  have hd_sub : d - 1 - (k + 1) = d - 2 - k := by omega
  rw [hd_sub, suffixSum01_split d mask k hk, quad_sum01 (mask (k + 1))]
  by_cases hk2 : k + 1 + 1 < d
  · simp only [hk2, ↓reduceIte]
    have hpow_k2 : pow2Fp3 (d - 2 - k) = (2 : Fp3) * pow2Fp3 (d - 2 - (k + 1)) := by
      have hs : d - 2 - k = (d - 2 - (k + 1)) + 1 := by omega
      rw [hs, pow2Fp3]
    rw [hpow_k, hpow_k2]
    simp only [total, Quad.eval]
    grind only
  · simp only [hk2, ↓reduceIte]
    have hsuf0 : suffixSum01 d mask (k + 1) = 0 := by
      unfold suffixSum01
      have : d - (k + 1 + 1) = 0 := by omega
      rw [this]; rfl
    rw [hsuf0, hpow_k]
    simp only [total, Quad.eval]
    grind only

/-- Full `d`-round sumcheck transcript generated strictly by the Libra mask `mask`. -/
def libraMaskTranscript (d : Nat) (mask : LibraMask) (rs : Nat → Fp3) : SumcheckTranscript d :=
  { claim := libraTotalSum d mask,
    quads := fun k => libraRoundQuad d mask rs k }

theorem libraMaskTranscript_valid (d : Nat) (mask : LibraMask) (rs : Nat → Fp3) :
    ValidSumcheckChain d rs (libraMaskTranscript d mask rs) :=
  ⟨fun hd => libraRoundQuad_round0_sum d hd mask rs,
   fun k hk => libraRoundQuad_step_sum d mask rs k hk⟩

/-- Terminal evaluation of the Libra mask at `(r_0, …, r_{d-1})` (`d ≥ 1`). -/
def evalLibraMaskAtPoint (d : Nat) (mask : LibraMask) (rs : Nat → Fp3) : Fp3 :=
  total d (fun j => (mask j).eval (rs j))

theorem libraRoundQuad_terminal (d : Nat) (hd : 0 < d) (mask : LibraMask) (rs : Nat → Fp3) :
    (libraRoundQuad d mask rs (d - 1)).eval (rs (d - 1)) = evalLibraMaskAtPoint d mask rs := by
  unfold libraRoundQuad evalLibraMaskAtPoint
  have hlt : d - 1 < d := by omega
  have hnot : ¬ (d - 1 + 1 < d) := by omega
  have hsub : d - 1 - (d - 1) = 0 := by omega
  simp only [hlt, hnot, ↓reduceDIte, ↓reduceIte, hsub, pow2Fp3]
  have hd1 : d = (d - 1) + 1 := by omega
  conv => rhs; rw [hd1]
  simp only [total, Quad.eval]
  grind only

/-- Libra-masked sumcheck transcript combining any witness transcript `wit` with `mask`. -/
def maskTranscript (d : Nat) (wit : SumcheckTranscript d) (mask : LibraMask) (rs : Nat → Fp3) :
    SumcheckTranscript d :=
  { claim := wit.claim + libraTotalSum d mask,
    quads := fun k => addQuad (wit.quads k) (libraRoundQuad d mask rs k) }

theorem maskTranscript_valid (d : Nat) (rs : Nat → Fp3) (wit : SumcheckTranscript d)
    (hWit : ValidSumcheckChain d rs wit) (mask : LibraMask) :
    ValidSumcheckChain d rs (maskTranscript d wit mask rs) := by
  have hM := libraMaskTranscript_valid d mask rs
  refine ⟨fun hd => ?_, fun k hk => ?_⟩
  · simp only [maskTranscript, eval_addQuad]
    have h1 := hWit.1 hd
    have h2 := hM.1 hd
    simp only [libraMaskTranscript] at h2
    grind only
  · simp only [maskTranscript, eval_addQuad]
    have h1 := hWit.2 k hk
    have h2 := hM.2 k hk
    simp only [libraMaskTranscript] at h2
    grind only

/-! ## 4. Explicit Witness-Free Simulator & Zero-Distance Bijection Theorem -/

/-- The all-zero witness transcript (zero access to `W`, `V`, or `G`!). -/
def zeroWitnessTranscript (d : Nat) : SumcheckTranscript d :=
  { claim := 0, quads := fun _ => zeroQuad }

theorem zeroWitnessTranscript_valid (d : Nat) (rs : Nat → Fp3) :
    ValidSumcheckChain d rs (zeroWitnessTranscript d) := by
  refine ⟨fun _ => by simp [zeroWitnessTranscript, zeroQuad, Quad.eval]; grind only,
          fun _ _ => by simp [zeroWitnessTranscript, zeroQuad, Quad.eval]; grind only⟩

/-- **Witness-Free Sumcheck Simulator (`simLibraSumcheck`)**:
    Samples `mask : LibraMask` uniformly from `(Quad Fp3)^d` with **zero witness input**
    and outputs `libraMaskTranscript d mask rs`! -/
def simLibraSumcheck (d : Nat) (mask : LibraMask) (rs : Nat → Fp3) : SumcheckTranscript d :=
  libraMaskTranscript d mask rs

/-- **Explicit Mask-Space Bijection `shiftLibraMask d wit₀ wit₁`**:
    Maps mask coins `m` under witness transcript `wit₀` to the unique mask coins `m'` under
    witness transcript `wit₁` that keep free fiber constant coins `(m 1).c, …, (m (d-1)).c` fixed
    and produce the **exact same masked sumcheck transcript**! -/
def shiftLibraMask (d : Nat) (wit₀ wit₁ : SumcheckTranscript d) (m : LibraMask) : LibraMask :=
  fun k =>
    if _hk : k < d then
      let invScale := powInv2Fp3 (d - 1 - k)
      let db := invScale * ((wit₀.quads k).b - (wit₁.quads k).b)
      let da := invScale * ((wit₀.quads k).a - (wit₁.quads k).a)
      let b' := (m k).b + db
      let a' := (m k).a + da
      if k = 0 then
        let sumDeltaBA := total d (fun j =>
          let invS := powInv2Fp3 (d - 1 - j)
          invS * ((wit₀.quads j).b - (wit₁.quads j).b) +
          invS * ((wit₀.quads j).a - (wit₁.quads j).a))
        let dc0 := inv2Fp3 * (powInv2Fp3 (d - 1) * (wit₀.claim - wit₁.claim) - sumDeltaBA)
        { c := (m 0).c + dc0, b := b', a := a' }
      else
        { c := (m k).c, b := b', a := a' }
    else m k

/-- **Two-Sided Bijection Theorem (`shiftLibraMask_inv`)**:
    `shiftLibraMask d wit₁ wit₀` is the **exact pointwise inverse** of
    `shiftLibraMask d wit₀ wit₁` on ALL `m : LibraMask` (`OnePreimage`, exact 1-to-1 bijection
    on `(Quad Fp3)^d`)! -/
theorem shiftLibraMask_inv (d : Nat) (wit₀ wit₁ : SumcheckTranscript d) (m : LibraMask) :
    shiftLibraMask d wit₁ wit₀ (shiftLibraMask d wit₀ wit₁ m) = m := by
  funext k
  unfold shiftLibraMask
  by_cases hk : k < d
  · simp only [hk, ↓reduceDIte]
    by_cases hk0 : k = 0
    · subst hk0
      simp only [↓reduceIte]
      have hsum_cancel :
          total d (fun j =>
            powInv2Fp3 (d - 1 - j) * ((wit₀.quads j).b - (wit₁.quads j).b) +
            powInv2Fp3 (d - 1 - j) * ((wit₀.quads j).a - (wit₁.quads j).a)) +
          total d (fun j =>
            powInv2Fp3 (d - 1 - j) * ((wit₁.quads j).b - (wit₀.quads j).b) +
            powInv2Fp3 (d - 1 - j) * ((wit₁.quads j).a - (wit₀.quads j).a)) = 0 := by
        have haux : ∀ n,
            total n (fun j =>
              powInv2Fp3 (d - 1 - j) * ((wit₀.quads j).b - (wit₁.quads j).b) +
              powInv2Fp3 (d - 1 - j) * ((wit₀.quads j).a - (wit₁.quads j).a)) +
            total n (fun j =>
              powInv2Fp3 (d - 1 - j) * ((wit₁.quads j).b - (wit₀.quads j).b) +
              powInv2Fp3 (d - 1 - j) * ((wit₁.quads j).a - (wit₀.quads j).a)) = 0 := by
          intro n; induction n with
          | zero => simp [total, Semiring.add_zero]
          | succ n ihn =>
            simp only [total]
            have hterm :
                (powInv2Fp3 (d - 1 - n) * ((wit₀.quads n).b - (wit₁.quads n).b) +
                 powInv2Fp3 (d - 1 - n) * ((wit₀.quads n).a - (wit₁.quads n).a)) +
                (powInv2Fp3 (d - 1 - n) * ((wit₁.quads n).b - (wit₀.quads n).b) +
                 powInv2Fp3 (d - 1 - n) * ((wit₁.quads n).a - (wit₀.quads n).a)) = 0 := by
              grind only
            calc _ = (total n (fun j =>
                        powInv2Fp3 (d - 1 - j) * ((wit₀.quads j).b - (wit₁.quads j).b) +
                        powInv2Fp3 (d - 1 - j) * ((wit₀.quads j).a - (wit₁.quads j).a)) +
                      total n (fun j =>
                        powInv2Fp3 (d - 1 - j) * ((wit₁.quads j).b - (wit₀.quads j).b) +
                        powInv2Fp3 (d - 1 - j) * ((wit₁.quads j).a - (wit₀.quads j).a))) +
                     ((powInv2Fp3 (d - 1 - n) * ((wit₀.quads n).b - (wit₁.quads n).b) +
                       powInv2Fp3 (d - 1 - n) * ((wit₀.quads n).a - (wit₁.quads n).a)) +
                      (powInv2Fp3 (d - 1 - n) * ((wit₁.quads n).b - (wit₀.quads n).b) +
                       powInv2Fp3 (d - 1 - n) * ((wit₁.quads n).a - (wit₀.quads n).a))) := by grind only
              _ = 0 + 0 := by rw [ihn, hterm]
              _ = 0 := by rw [Semiring.add_zero]
        exact haux d
      have hdc0_cancel :
          inv2Fp3 * (powInv2Fp3 (d - 1) * (wit₀.claim - wit₁.claim) -
            total d (fun j =>
              powInv2Fp3 (d - 1 - j) * ((wit₀.quads j).b - (wit₁.quads j).b) +
              powInv2Fp3 (d - 1 - j) * ((wit₀.quads j).a - (wit₁.quads j).a))) +
          inv2Fp3 * (powInv2Fp3 (d - 1) * (wit₁.claim - wit₀.claim) -
            total d (fun j =>
              powInv2Fp3 (d - 1 - j) * ((wit₁.quads j).b - (wit₀.quads j).b) +
              powInv2Fp3 (d - 1 - j) * ((wit₁.quads j).a - (wit₀.quads j).a))) = 0 := by
        calc _ = inv2Fp3 * ((powInv2Fp3 (d - 1) * (wit₀.claim - wit₁.claim) +
                             powInv2Fp3 (d - 1) * (wit₁.claim - wit₀.claim)) -
                  (total d (fun j =>
                    powInv2Fp3 (d - 1 - j) * ((wit₀.quads j).b - (wit₁.quads j).b) +
                    powInv2Fp3 (d - 1 - j) * ((wit₀.quads j).a - (wit₁.quads j).a)) +
                   total d (fun j =>
                    powInv2Fp3 (d - 1 - j) * ((wit₁.quads j).b - (wit₀.quads j).b) +
                    powInv2Fp3 (d - 1 - j) * ((wit₁.quads j).a - (wit₀.quads j).a)))) := by grind only
          _ = inv2Fp3 * ((powInv2Fp3 (d - 1) * (wit₀.claim - wit₁.claim) +
                          powInv2Fp3 (d - 1) * (wit₁.claim - wit₀.claim)) - 0) := by rw [hsum_cancel]
          _ = 0 := by grind only
      cases hm0 : m 0
      dsimp only at hdc0_cancel ⊢
      congr 1 <;> grind only
    · simp only [hk0, ↓reduceIte]
      cases hmk : m k
      simp only
      congr 1 <;> grind only
  · simp only [hk, ↓reduceDIte]

/-- **Statistical Zero-Knowledge Sumcheck Hiding Theorem (`libra_sumcheck_witness_indistinguishable`)**:
    For ANY two valid `d`-round witness sumcheck transcripts `wit₀, wit₁` (`d ≥ 1`) over challenges `rs`,
    the bijection `shiftLibraMask d wit₀ wit₁` satisfies:
    1. `OnePreimage (shiftLibraMask d wit₀ wit₁)` (exact 1-to-1 bijection on `(Quad Fp3)^d`), and
    2. **Exact Transcript Identity**: for every mask `m : LibraMask`,
       `TranscriptEq d (maskTranscript d wit₀ m rs) (maskTranscript d wit₁ (shiftLibraMask d wit₀ wit₁ m) rs)`!
    Consequently, for uniform `m ∈ (Quad Fp3)^d`, the Libra-masked sumcheck transcript distribution has
    **statistical distance `0`** between ANY two witnesses `W₀, W₁`! -/
theorem libra_sumcheck_witness_indistinguishable (d : Nat) (hd : 0 < d) (rs : Nat → Fp3)
    (wit₀ wit₁ : SumcheckTranscript d)
    (hv₀ : ValidSumcheckChain d rs wit₀) (hv₁ : ValidSumcheckChain d rs wit₁) :
    OnePreimage (shiftLibraMask d wit₀ wit₁) ∧
    (∀ m : LibraMask,
      TranscriptEq d
        (maskTranscript d wit₀ m rs)
        (maskTranscript d wit₁ (shiftLibraMask d wit₀ wit₁ m) rs)) := by
  refine ⟨?_, ?_⟩
  · intro y
    refine ⟨shiftLibraMask d wit₁ wit₀ y, shiftLibraMask_inv d wit₁ wit₀ y, ?_⟩
    intro z hz
    rw [← hz, shiftLibraMask_inv d wit₀ wit₁ z]
  · intro m
    let m' := shiftLibraMask d wit₀ wit₁ m
    apply validSumcheckChain_determined_by_claim_and_ba d rs
      (maskTranscript d wit₀ m rs) (maskTranscript d wit₁ m' rs)
      (maskTranscript_valid d rs wit₀ hv₀ m)
      (maskTranscript_valid d rs wit₁ hv₁ m')
    · -- Prove `wit₀.claim + libraTotalSum d m = wit₁.claim + libraTotalSum d m'`:
      simp only [maskTranscript, libraTotalSum]
      have hd_ne : d ≠ 0 := by omega
      simp only [hd_ne, ↓reduceIte]
      let deltaBA : Nat → Fp3 := fun j =>
        powInv2Fp3 (d - 1 - j) * ((wit₀.quads j).b - (wit₁.quads j).b) +
        powInv2Fp3 (d - 1 - j) * ((wit₀.quads j).a - (wit₁.quads j).a)
      let dc0 : Fp3 := inv2Fp3 * (powInv2Fp3 (d - 1) * (wit₀.claim - wit₁.claim) - total d deltaBA)
      have htot_diff : ∀ n, n ≤ d → 0 < n →
          total n (fun j => (m' j).eval 0 + (m' j).eval 1) =
          total n (fun j => (m j).eval 0 + (m j).eval 1) + (2 : Fp3) * dc0 + total n deltaBA := by
        intro n hn hnpos
        induction n with
        | zero => omega
        | succ n ihn =>
          cases n with
          | zero =>
            simp only [total, quad_sum01, m', shiftLibraMask, hd, ↓reduceDIte, ↓reduceIte, deltaBA, dc0]
            grind only
          | succ n' =>
            have ih' := ihn (by omega) (by omega)
            change total (n' + 1) (fun j => (m' j).eval 0 + (m' j).eval 1) +
                   ((m' (n' + 1)).eval 0 + (m' (n' + 1)).eval 1) =
                 total (n' + 1) (fun j => (m j).eval 0 + (m j).eval 1) +
                   ((m (n' + 1)).eval 0 + (m (n' + 1)).eval 1) +
                   (2 : Fp3) * dc0 + (total (n' + 1) deltaBA + deltaBA (n' + 1))
            rw [ih']
            have hlt : n' + 1 < d := by omega
            have hne0 : n' + 1 ≠ 0 := by omega
            rw [quad_sum01 (m' (n' + 1)), quad_sum01 (m (n' + 1))]
            simp only [m', shiftLibraMask, hlt, ↓reduceDIte, hne0, ↓reduceIte, deltaBA]
            grind only
      rw [htot_diff d (Nat.le_refl _) hd]
      have h2_dc0 : (2 : Fp3) * dc0 + total d deltaBA =
          powInv2Fp3 (d - 1) * (wit₀.claim - wit₁.claim) := by
        dsimp only [dc0]
        calc (2 : Fp3) * (inv2Fp3 * (powInv2Fp3 (d - 1) * (wit₀.claim - wit₁.claim) - total d deltaBA)) +
               total d deltaBA
            = ((2 : Fp3) * inv2Fp3) * (powInv2Fp3 (d - 1) * (wit₀.claim - wit₁.claim) - total d deltaBA) +
               total d deltaBA := by grind only
          _ = 1 * (powInv2Fp3 (d - 1) * (wit₀.claim - wit₁.claim) - total d deltaBA) +
               total d deltaBA := by rw [two_mul_inv2Fp3]
          _ = powInv2Fp3 (d - 1) * (wit₀.claim - wit₁.claim) := by grind only
      have hassoc : total d (fun j => (m j).eval 0 + (m j).eval 1) + (2 : Fp3) * dc0 + total d deltaBA =
          total d (fun j => (m j).eval 0 + (m j).eval 1) + ((2 : Fp3) * dc0 + total d deltaBA) := by
        grind only
      rw [hassoc, h2_dc0]
      calc wit₀.claim + pow2Fp3 (d - 1) * total d (fun j => (m j).eval 0 + (m j).eval 1)
          = wit₁.claim + pow2Fp3 (d - 1) * total d (fun j => (m j).eval 0 + (m j).eval 1) +
            (pow2Fp3 (d - 1) * powInv2Fp3 (d - 1)) * (wit₀.claim - wit₁.claim) := by
              rw [pow2Fp3_mul_powInv2Fp3]; grind only
        _ = wit₁.claim + pow2Fp3 (d - 1) *
              (total d (fun j => (m j).eval 0 + (m j).eval 1) +
               powInv2Fp3 (d - 1) * (wit₀.claim - wit₁.claim)) := by grind only
    · -- Prove `(b_k, a_k)` match for all `k < d`:
      intro k hk
      simp only [maskTranscript, addQuad, libraRoundQuad, hk, ↓reduceDIte, m', shiftLibraMask]
      have hscale : pow2Fp3 (d - 1 - k) * powInv2Fp3 (d - 1 - k) = 1 :=
        pow2Fp3_mul_powInv2Fp3 (d - 1 - k)
      by_cases hk0 : k = 0
      · simp only [hk0, ↓reduceIte]
        have hs0 : pow2Fp3 (d - 1 - 0) * powInv2Fp3 (d - 1 - 0) = 1 := pow2Fp3_mul_powInv2Fp3 _
        constructor
        · calc (wit₀.quads 0).b + pow2Fp3 (d - 1 - 0) * (m 0).b
              = (wit₁.quads 0).b + pow2Fp3 (d - 1 - 0) * (m 0).b +
                (pow2Fp3 (d - 1 - 0) * powInv2Fp3 (d - 1 - 0)) * ((wit₀.quads 0).b - (wit₁.quads 0).b) := by
                  rw [hs0]; grind only
            _ = _ := by grind only
        · calc (wit₀.quads 0).a + pow2Fp3 (d - 1 - 0) * (m 0).a
              = (wit₁.quads 0).a + pow2Fp3 (d - 1 - 0) * (m 0).a +
                (pow2Fp3 (d - 1 - 0) * powInv2Fp3 (d - 1 - 0)) * ((wit₀.quads 0).a - (wit₁.quads 0).a) := by
                  rw [hs0]; grind only
            _ = _ := by grind only
      · simp only [hk0, ↓reduceIte]
        constructor
        · calc (wit₀.quads k).b + pow2Fp3 (d - 1 - k) * (m k).b
              = (wit₁.quads k).b + pow2Fp3 (d - 1 - k) * (m k).b +
                (pow2Fp3 (d - 1 - k) * powInv2Fp3 (d - 1 - k)) * ((wit₀.quads k).b - (wit₁.quads k).b) := by
                  rw [hscale]; grind only
            _ = _ := by grind only
        · calc (wit₀.quads k).a + pow2Fp3 (d - 1 - k) * (m k).a
              = (wit₁.quads k).a + pow2Fp3 (d - 1 - k) * (m k).a +
                (pow2Fp3 (d - 1 - k) * powInv2Fp3 (d - 1 - k)) * ((wit₀.quads k).a - (wit₁.quads k).a) := by
                  rw [hscale]; grind only
            _ = _ := by grind only

/-- **Exact Witness-Free Sumcheck Simulator Theorem (`libra_simulator_exact_bijection`)**:
    Instantiating `wit₁ := zeroWitnessTranscript d` shows that the witness-free simulator
    `simLibraSumcheck d · rs` has an **exact 1-to-1 mask bijection** (`OnePreimage`) with the real
    Libra-masked prover `maskTranscript d wit · rs` for **every** valid witness transcript `wit`! -/
theorem libra_simulator_exact_bijection (d : Nat) (hd : 0 < d) (rs : Nat → Fp3)
    (wit : SumcheckTranscript d) (hv : ValidSumcheckChain d rs wit) :
    let phi := shiftLibraMask d wit (zeroWitnessTranscript d)
    OnePreimage phi ∧
    (∀ m : LibraMask,
      TranscriptEq d (maskTranscript d wit m rs) (simLibraSumcheck d (phi m) rs)) := by
  have h0 := zeroWitnessTranscript_valid d rs
  obtain ⟨hone, heq⟩ := libra_sumcheck_witness_indistinguishable d hd rs wit (zeroWitnessTranscript d) hv h0
  refine ⟨hone, fun m => ?_⟩
  obtain ⟨hc, hq⟩ := heq m
  refine ⟨?_, fun k hk => ?_⟩
  · dsimp only [maskTranscript, zeroWitnessTranscript, simLibraSumcheck, libraMaskTranscript] at hc ⊢
    grind only
  · have hqk := hq k hk
    have hzero_add : ∀ (q : Quad Fp3), addQuad zeroQuad q = q := by
      intro q; cases q; dsimp only [addQuad, zeroQuad]; congr 1 <;> grind only
    dsimp only [maskTranscript, zeroWitnessTranscript, simLibraSumcheck, libraMaskTranscript] at hqk ⊢
    rw [hqk]
    exact hzero_add _

/-! ## 5. Homomorphic MLWE Commitment Blinding Compatibility -/

/-- Blinded Ajtai/Module-LWE commitment `Com(w; r) = (A w + A_blind r) mod q`. -/
def blindedCom (q M M_blind : Nat) (A A_blind : Mat) (w r : Vec) : Vec :=
  fun row => (ip M (A row) w + ip M_blind (A_blind row) r) % (q : Int)

/-- **Homomorphic `INT8` Folding Compatibility of Blinded Commitments (`blindedCom_fold_homomorphic`)**:
    Folding `K` blinded witness commitments `C_a = Com(W_a; R_a)` with `INT8` matrix `α` equals
    `Com(W α; R α)` modulo `q` identically across every row, preserving `(V4)` under folded
    blinding randomness `R' = R α`! -/
theorem blindedCom_fold_homomorphic (q M M_blind K : Nat) (A A_blind W R_blind α : Mat)
    (j row : Nat) :
    let Z_j : Vec := fun i => sumR K (fun a => W a i * α a j)
    let R'_j : Vec := fun i => sumR K (fun a => R_blind a i * α a j)
    sumR K (fun a => blindedCom q M M_blind A A_blind (W a) (R_blind a) row * α a j) % (q : Int) =
      blindedCom q M M_blind A A_blind Z_j R'_j row := by
  intro Z_j R'_j
  unfold blindedCom
  have hmod : sumR K (fun a => ((ip M (A row) (W a) + ip M_blind (A_blind row) (R_blind a)) % (q : Int)) * α a j) % (q : Int) =
      sumR K (fun a => (ip M (A row) (W a) + ip M_blind (A_blind row) (R_blind a)) * α a j) % (q : Int) := by
    apply Split.mod_sum
    intro a _
    rw [Int.mul_emod, Int.emod_emod, ← Int.mul_emod]
  rw [hmod]
  congr 1
  have hlin : sumR K (fun a => (ip M (A row) (W a) + ip M_blind (A_blind row) (R_blind a)) * α a j) =
      sumR K (fun a => ip M (A row) (W a) * α a j) +
      sumR K (fun a => ip M_blind (A_blind row) (R_blind a) * α a j) := by
    rw [← sumR_add_ext]
    apply sumR_congr_ext; intro a _; grind only
  have hip_fold : ∀ (m : Nat) (v : Vec) (X : Mat),
      sumR K (fun a => ip m v (X a) * α a j) = ip m v (fun i => sumR K (fun a => X a i * α a j)) := by
    intro m v X
    unfold ip
    induction m with
    | zero =>
      have hz : ∀ n, sumR n (fun _ => (0 : Int)) = 0 := by
        intro n; induction n <;> simp_all [sumR]
      simp [sumR, hz]
    | succ m ihm =>
      simp only [sumR, Int.add_mul, sumR_add_ext, ihm]
      congr 1
      calc sumR K (fun a => v m * X a m * α a j)
          = sumR K (fun a => v m * (X a m * α a j)) :=
            sumR_congr_ext K _ _ (fun _ _ => by ac_rfl)
        _ = v m * sumR K (fun a => X a m * α a j) :=
            sumR_mul_left_ext K (v m) _
  rw [hlin, hip_fold M (A row) W, hip_fold M_blind (A_blind row) R_blind]

/-- Under the standard Module-LWE game hop replacing `A_blind s + e mod q` with a uniform residue
    vector `u ∈ [0, q)^{nRows}`, adding `A w` modulo `q` (`padResidue`) is an **exact bijection**
    on canonical residue vectors (`OnePreimage`) for **every** witness `w`, proving `0` statistical
    distance after the MLWE hop (tight reduction advantage = `Adv_MLWE`)! -/
def padResidue {q : Int} (hq : 0 < q) (A_val : Int) (u : Residue q) : Residue q :=
  residue hq (A_val + u.val)

def unpadResidue {q : Int} (hq : 0 < q) (A_val : Int) (c : Residue q) : Residue q :=
  residue hq (c.val - A_val)

theorem mlwe_uniform_pad_bijection {q : Int} (hq : 0 < q) (nRows M : Nat) (A : Mat) (w : Vec) :
    OnePreimage (fun (u : Fin nRows → Residue q) =>
      fun (r : Fin nRows) => padResidue hq (ip M (A r.val) w) (u r)) := by
  let fwd := fun (u : Fin nRows → Residue q) (r : Fin nRows) =>
    padResidue hq (ip M (A r.val) w) (u r)
  let inv := fun (c : Fin nRows → Residue q) (r : Fin nRows) =>
    unpadResidue hq (ip M (A r.val) w) (c r)
  have h_inv_fwd : ∀ u, inv (fwd u) = u := by
    intro u; funext r; apply Subtype.ext
    dsimp only [fwd, inv, padResidue, unpadResidue, residue]
    have hu := (u r).property
    have h1 : ((ip M (A r.val) w + (u r).val) % q - ip M (A r.val) w) % q = (u r).val % q := by
      have hd := Int.emod_add_mul_ediv (ip M (A r.val) w + (u r).val) q
      have : (ip M (A r.val) w + (u r).val) % q - ip M (A r.val) w =
          (u r).val - q * ((ip M (A r.val) w + (u r).val) / q) := by omega
      rw [this, Int.sub_mul_emod_self_left]
    rw [h1, Int.emod_eq_of_lt hu.1 hu.2]
  have h_fwd_inv : ∀ c, fwd (inv c) = c := by
    intro c; funext r; apply Subtype.ext
    dsimp only [fwd, inv, padResidue, unpadResidue, residue]
    have hc := (c r).property
    have h1 : (ip M (A r.val) w + ((c r).val - ip M (A r.val) w) % q) % q = (c r).val % q := by
      rw [Int.add_emod_emod]
      have : ip M (A r.val) w + ((c r).val - ip M (A r.val) w) = (c r).val := by omega
      rw [this]
    rw [h1, Int.emod_eq_of_lt hc.1 hc.2]
  intro y
  refine ⟨inv y, h_fwd_inv y, ?_⟩
  intro z hz
  rw [← hz, h_inv_fwd z]

/-! ## 6. Box rejection, terminal masking and hybrid accounting -/

/-- Exact `Frac` advantage of a binary distinguisher `D : View → Bool` between two finite sample
    spaces `realCoins` and `simCoins` of equal size (`|realCoins| = |simCoins| > 0`), measured as
    `|(count_real(D = true) - count_sim(D = true))| / |coins|`! -/
def distAdv {Coin View : Type} (coins : List Coin) (realView simView : Coin → View)
    (D : View → Bool) : Frac :=
  let cReal := (coins.filter (fun c => D (realView c))).length
  let cSim  := (coins.filter (fun c => D (simView c))).length
  let diff  := if cSim ≤ cReal then cReal - cSim else cSim - cReal
  Frac.ofDiv diff coins.length

private theorem nat_abs_diff_triangle (a b c : Nat) :
    (if c ≤ a then a - c else c - a) ≤
      (if b ≤ a then a - b else b - a) + (if c ≤ b then b - c else c - b) := by
  by_cases hca : c ≤ a <;> by_cases hba : b ≤ a <;> by_cases hcb : c ≤ b <;>
    simp only [hca, hba, hcb, ↓reduceIte] <;> omega

/-- Triangle inequality for finite-domain distinguishing advantage across an intermediate hybrid! -/
theorem distAdv_triangle {Coin View : Type} (coins : List Coin) (hPos : 0 < coins.length)
    (v0 hyb v1 : Coin → View) (D : View → Bool) :
    distAdv coins v0 v1 D ≤ distAdv coins v0 hyb D + distAdv coins hyb v1 D := by
  unfold distAdv Frac.ofDiv
  simp only [hPos, ↓reduceDIte]
  rw [Frac.le_def]
  change (if (coins.filter (fun c => D (v1 c))).length ≤ (coins.filter (fun c => D (v0 c))).length
          then (coins.filter (fun c => D (v0 c))).length - (coins.filter (fun c => D (v1 c))).length
          else (coins.filter (fun c => D (v1 c))).length - (coins.filter (fun c => D (v0 c))).length) *
         (coins.length * coins.length) ≤
         ((if (coins.filter (fun c => D (hyb c))).length ≤ (coins.filter (fun c => D (v0 c))).length
           then (coins.filter (fun c => D (v0 c))).length - (coins.filter (fun c => D (hyb c))).length
           else (coins.filter (fun c => D (hyb c))).length - (coins.filter (fun c => D (v0 c))).length) *
            coins.length +
          (if (coins.filter (fun c => D (v1 c))).length ≤ (coins.filter (fun c => D (hyb c))).length
           then (coins.filter (fun c => D (hyb c))).length - (coins.filter (fun c => D (v1 c))).length
           else (coins.filter (fun c => D (v1 c))).length - (coins.filter (fun c => D (hyb c))).length) *
            coins.length) * coins.length
  have htri := nat_abs_diff_triangle
    (coins.filter (fun c => D (v0 c))).length
    (coins.filter (fun c => D (hyb c))).length
    (coins.filter (fun c => D (v1 c))).length
  rw [← Nat.add_mul, ← Nat.mul_assoc]
  exact Nat.mul_le_mul_right coins.length (Nat.mul_le_mul_right coins.length htri)

/-- The box sampler uses the coordinate bound `‖s‖∞ ≤ bShift ≤ bMask`.
    The scalar inequality `12 * bShift ≤ sigma` is carried as a parameter check.
    The box law does not use `sigma`. Gaussian rejection separately requires
    `σ ≥ 12 ‖s‖₂` for the whole shift and uses `M_rej = exp(1 + 1/288) ≈ 2.728`. -/
def CertifiedRejectionRegime (bShift sigma bMask : Nat) : Prop :=
  12 * bShift ≤ sigma ∧ bShift ≤ bMask

theorem production_rejection_regime_certified :
    -- At `K = 256, bAlpha = 127`, per-coordinate shift `|s| ≤ 32512`, `σ = 390144 = 12 * 32512`:
    CertifiedRejectionRegime 32512 390144 4194304 := by
  unfold CertifiedRejectionRegime; decide +kernel

/-- Mask a terminal evaluation with an independent additive field nonce. -/
def maskTerminalEval (v_wit eta : Fp3) : Fp3 := v_wit + eta

def shiftTerminalNonce (v0 v1 eta : Fp3) : Fp3 := eta + (v0 - v1)

theorem shiftTerminalNonce_bijection (v0 v1 : Fp3) :
    OnePreimage (shiftTerminalNonce v0 v1) ∧
    ∀ eta : Fp3, maskTerminalEval v0 eta = maskTerminalEval v1 (shiftTerminalNonce v0 v1 eta) := by
  refine ⟨?_, fun eta => by unfold maskTerminalEval shiftTerminalNonce; grind only⟩
  intro y
  refine ⟨shiftTerminalNonce v1 v0 y, ?_, ?_⟩
  · unfold shiftTerminalNonce; grind only
  · intro z hz; rw [← hz]; unfold shiftTerminalNonce; grind only

/-- Dimension check only. For a systematic map `[I | D]`, the identity
    block supplies surjectivity and fixing the tail gives a bijection on the
    pivot coordinates (see `OuterCascade.systematic_fibres` and
    `OuterCascade.systematic_inverse`). Dimensions alone give no rank or
    distributional guarantee for an arbitrary pad map. -/
def CertifiedSurjectiveBlindingRank (nRows M_blind : Nat) : Prop :=
  nRows < M_blind

theorem production_blinding_rank_certified :
    -- At `κ = 7, d = 256` (`nRows = 1792`), `M_blind = 2 * 1792 = 3584 > 1792`;
    -- at `κ = 8, d = 256` (`nRows = 2048`), `M_blind = 2 * 2048 = 4096 > 2048`:
    CertifiedSurjectiveBlindingRank 1792 3584 ∧
    CertifiedSurjectiveBlindingRank 2048 4096 := by
  unfold CertifiedSurjectiveBlindingRank; decide +kernel

/-! ## 7. Concrete product-coin simulator for the box model -/

/-- Canonical finite-domain randomness tuple for the concrete zero-knowledge prover, MLWE hybrid,
    and witness-free simulator `Sim_ZK`. -/
structure ConcreteZkCoin (q : Int) (nRows d tau M : Nat) where
  pad   : Fin nRows → Residue q
  libra : Fin d → Quad Fp3
  etaL  : Fp3
  etaR  : Fp3
  box   : Fin tau → Fin M → Int

/-- Concrete wire view emitted on rejection-sampling acceptance (`Option ConcreteZkView`:
    `none` denotes a rejection-sampling abort; `some v` denotes an accepted transcript). -/
structure ConcreteZkView (q : Int) (nRows d tau M : Nat) where
  com         : Fin nRows → Residue q
  scClaim     : Fp3
  scQuads     : Fin d → Quad Fp3
  maskedTermL : Fp3
  maskedTermR : Fp3
  zTail       : Fin tau → Fin M → Int

namespace ConcreteZkCoin

def toLibraMask {q : Int} {nRows d tau M : Nat}
    (c : ConcreteZkCoin q nRows d tau M) : LibraMask :=
  fun k => if hk : k < d then c.libra ⟨k, hk⟩ else zeroQuad

theorem ext_coin {q : Int} {nRows d tau M : Nat}
    {c1 c2 : ConcreteZkCoin q nRows d tau M}
    (h1 : c1.pad = c2.pad) (h2 : c1.libra = c2.libra)
    (h3 : c1.etaL = c2.etaL) (h4 : c1.etaR = c2.etaR) (h5 : c1.box = c2.box) :
    c1 = c2 := by
  cases c1; cases c2; simp only at *; subst h1 h2 h3 h4 h5; rfl

end ConcreteZkCoin

namespace ConcreteZkView

theorem ext_view {q : Int} {nRows d tau M : Nat}
    {v1 v2 : ConcreteZkView q nRows d tau M}
    (h1 : v1.com = v2.com) (h2 : v1.scClaim = v2.scClaim) (h3 : v1.scQuads = v2.scQuads)
    (h4 : v1.maskedTermL = v2.maskedTermL) (h5 : v1.maskedTermR = v2.maskedTermR)
    (h6 : v1.zTail = v2.zTail) :
    v1 = v2 := by
  cases v1; cases v2; simp only at *; subst h1 h2 h3 h4 h5 h6; rfl

/-- Explicit field-projection specification for `ConcreteZkView`. -/
theorem fields_spec {q : Int} {nRows d tau M : Nat}
    (v : ConcreteZkView q nRows d tau M) :
    ConcreteZkView.mk v.com v.scClaim v.scQuads v.maskedTermL v.maskedTermR v.zTail = v := by
  cases v; rfl

end ConcreteZkView

/-- Computable `ℓ_∞` box predicate on `Fin tau → Fin M → Int`. -/
def inFinBoxBool {tau M : Nat} (B : Int) (z : Fin tau → Fin M → Int) : Bool :=
  (List.finRange tau).all (fun j =>
    (List.finRange M).all (fun i => decide (-B ≤ z j i ∧ z j i ≤ B)))

theorem inFinBoxBool_iff {tau M : Nat} (B : Int) (z : Fin tau → Fin M → Int) :
    inFinBoxBool B z = true ↔ ∀ (j : Fin tau) (i : Fin M), -B ≤ z j i ∧ z j i ≤ B := by
  unfold inFinBoxBool
  simp only [List.all_eq_true, List.mem_finRange, decide_eq_true_eq, true_implies]

/-- Folded witness shift `(W0 α)_{j, i}` on `Fin tau × Fin M`. -/
def foldedShiftFin (K tau M : Nat) (Alpha : Mat) (W0 : Nat → Vec) :
    Fin tau → Fin M → Int :=
  fun j i => sumR K (fun a => W0 a i.val * Alpha a j.val)

/-- **Hybrid 0 (Real Prover View Constructor)**:
    Uses MLWE pseudorandom pad `mlwePad c.pad`, real witness `w, W0, wit, termL, termR`,
    and aborts (`none`) unless `W0 α + c.box` lies in the interior box `[-(bMask - bShift), bMask - bShift]`. -/
def mkRealZkView {q : Int} (hq : 0 < q) (nRows M d tau K : Nat)
    (mlwePad : (Fin nRows → Residue q) → (Fin nRows → Residue q))
    (A : Mat) (w : Vec) (rs : Nat → Fp3)
    (wit : SumcheckTranscript d) (termL termR : Fp3)
    (bMask bShift : Nat) (Alpha : Mat) (W0 : Nat → Vec)
    (c : ConcreteZkCoin q nRows d tau M) : Option (ConcreteZkView q nRows d tau M) :=
  let zCand : Fin tau → Fin M → Int :=
    fun j i => foldedShiftFin K tau M Alpha W0 j i + c.box j i
  if inFinBoxBool ((bMask : Int) - (bShift : Int)) zCand then
    let sc := maskTranscript d wit c.toLibraMask rs
    some
      { com         := fun r => padResidue hq (ip M (A r.val) w) (mlwePad c.pad r)
        scClaim     := sc.claim
        scQuads     := fun k => sc.quads k.val
        maskedTermL := maskTerminalEval termL c.etaL
        maskedTermR := maskTerminalEval termR c.etaR
        zTail       := zCand }
  else none

/-- Exact `(V4)` linear/commitment homomorphism of `foldedShiftFin` and any accepted `mkRealZkView`
    response `v.zTail`: projecting `v.zTail j` against any commitment/functional row `u` equals
    `∑_{a < K} ⟨u, W0 a⟩ · α_{a, j} + ⟨u, c.box j⟩`! -/
theorem mkRealZkView_zTail_linear_homomorphic
    {q : Int} (hq : 0 < q) (nRows M d tau K : Nat)
    (mlwePad : (Fin nRows → Residue q) → (Fin nRows → Residue q))
    (A : Mat) (w : Vec) (rs : Nat → Fp3)
    (wit : SumcheckTranscript d) (termL termR : Fp3)
    (bMask bShift : Nat) (Alpha : Mat) (W0 : Nat → Vec)
    (c : ConcreteZkCoin q nRows d tau M)
    (v : ConcreteZkView q nRows d tau M)
    (hAcc : mkRealZkView hq nRows M d tau K mlwePad A w rs wit termL termR bMask bShift Alpha W0 c = some v)
    (u : Vec) (j : Fin tau) :
    sumR M (fun i => if hi : i < M then u i * v.zTail j ⟨i, hi⟩ else 0) =
      sumR K (fun a => ip M u (W0 a) * Alpha a j.val) +
      sumR M (fun i => if hi : i < M then u i * c.box j ⟨i, hi⟩ else 0) := by
  unfold mkRealZkView at hAcc
  dsimp only at hAcc
  split at hAcc
  · injection hAcc with hv
    rw [← hv]
    dsimp only
    have hShiftIp : ∀ k0,
        sumR M (fun i => if hi : i < M then u i * sumR k0 (fun a => W0 a i * Alpha a j.val) else 0) =
          sumR k0 (fun a => ip M u (W0 a) * Alpha a j.val) := by
      intro k0; induction k0 with
      | zero =>
        have hz : ∀ m0, m0 ≤ M →
            sumR m0 (fun i => if hi : i < M then u i * (0 : Int) else 0) = 0 := by
          intro m0 hm0; induction m0 with
          | zero => rfl
          | succ m1 ihm1 =>
            have hlt : m1 < M := by omega
            rw [sumR, ihm1 (by omega)]
            simp [hlt]
        simpa [sumR] using hz M (Nat.le_refl M)
      | succ k1 ihk =>
        simp only [sumR]
        rw [← ihk]
        have hstep : ∀ m0, m0 ≤ M →
            sumR m0 (fun i => if hi : i < M then u i * (sumR k1 (fun a => W0 a i * Alpha a j.val) + W0 k1 i * Alpha k1 j.val) else 0) =
            sumR m0 (fun i => if hi : i < M then u i * sumR k1 (fun a => W0 a i * Alpha a j.val) else 0) +
            sumR m0 (fun i => u i * W0 k1 i) * Alpha k1 j.val := by
          intro m0 hm0; induction m0 with
          | zero => simp [sumR]
          | succ m1 ihm1 =>
            have hlt : m1 < M := by omega
            rw [sumR, sumR, sumR, ihm1 (by omega)]
            simp only [hlt, ↓reduceDIte, Int.mul_add, Int.add_mul, Int.mul_assoc]
            omega
        exact hstep M (Nat.le_refl M)
    have hAddBox : ∀ m0, m0 ≤ M →
        sumR m0 (fun i => if hi : i < M then u i * (foldedShiftFin K tau M Alpha W0 j ⟨i, hi⟩ + c.box j ⟨i, hi⟩) else 0) =
        sumR m0 (fun i => if hi : i < M then u i * sumR K (fun a => W0 a i * Alpha a j.val) else 0) +
        sumR m0 (fun i => if hi : i < M then u i * c.box j ⟨i, hi⟩ else 0) := by
      intro m0 hm0; induction m0 with
      | zero => simp [sumR]
      | succ m1 ihm1 =>
        have hlt : m1 < M := by omega
        rw [sumR, sumR, sumR, ihm1 (by omega)]
        simp only [hlt, ↓reduceDIte, foldedShiftFin, Int.mul_add]
        omega
    rw [hAddBox M (Nat.le_refl M), hShiftIp K]
  · cases hAcc

/-- **Hybrid 1 (Uniform-Pad Hybrid View Constructor)**:
    Replaces `mlwePad c.pad` with uniform residue pad `c.pad` directly. -/
def mkHyb1UniformPadView {q : Int} (hq : 0 < q) (nRows M d tau K : Nat)
    (A : Mat) (w : Vec) (rs : Nat → Fp3)
    (wit : SumcheckTranscript d) (termL termR : Fp3)
    (bMask bShift : Nat) (Alpha : Mat) (W0 : Nat → Vec)
    (c : ConcreteZkCoin q nRows d tau M) : Option (ConcreteZkView q nRows d tau M) :=
  mkRealZkView hq nRows M d tau K id A w rs wit termL termR bMask bShift Alpha W0 c

/-- **Hybrid 2 (Witness-Free Simulator `Sim_ZK` View Constructor)**:
    Takes **ZERO** witness arguments (`w, W0, wit, termL, termR` do not appear at all!):
    emits `c.pad` directly, runs `simLibraSumcheck d c.toLibraMask rs` on the all-zero witness,
    emits `0 + c.etaL` and `0 + c.etaR`, and accepts `c.box` iff it lies in the interior box
    `[-(bMask - bShift), bMask - bShift]`. -/
def mkSimZkView {q : Int} {nRows M d tau : Nat}
    (rs : Nat → Fp3) (bMask bShift : Nat)
    (c : ConcreteZkCoin q nRows d tau M) : Option (ConcreteZkView q nRows d tau M) :=
  if inFinBoxBool ((bMask : Int) - (bShift : Int)) c.box then
    let sc := simLibraSumcheck d c.toLibraMask rs
    some
      { com         := c.pad
        scClaim     := sc.claim
        scQuads     := fun k => sc.quads k.val
        maskedTermL := maskTerminalEval 0 c.etaL
        maskedTermR := maskTerminalEval 0 c.etaR
        zTail       := c.box }
  else none

/-- Forward product bijection mapping Hybrid-1 coins to Simulator coins. -/
def phiConcreteZkCoin {q : Int} (hq : 0 < q) (nRows M d tau K : Nat)
    (A : Mat) (w : Vec) (wit : SumcheckTranscript d) (termL termR : Fp3)
    (Alpha : Mat) (W0 : Nat → Vec)
    (c : ConcreteZkCoin q nRows d tau M) : ConcreteZkCoin q nRows d tau M :=
  let shiftedMask := shiftLibraMask d wit (zeroWitnessTranscript d) c.toLibraMask
  { pad   := fun r => padResidue hq (ip M (A r.val) w) (c.pad r)
    libra := fun k => shiftedMask k.val
    etaL  := shiftTerminalNonce termL 0 c.etaL
    etaR  := shiftTerminalNonce termR 0 c.etaR
    box   := fun j i => foldedShiftFin K tau M Alpha W0 j i + c.box j i }

/-- Two-sided inverse mapping Simulator coins back to Hybrid-1 coins. -/
def psiConcreteZkCoin {q : Int} (hq : 0 < q) (nRows M d tau K : Nat)
    (A : Mat) (w : Vec) (wit : SumcheckTranscript d) (termL termR : Fp3)
    (Alpha : Mat) (W0 : Nat → Vec)
    (c' : ConcreteZkCoin q nRows d tau M) : ConcreteZkCoin q nRows d tau M :=
  let unshiftedMask := shiftLibraMask d (zeroWitnessTranscript d) wit c'.toLibraMask
  { pad   := fun r => unpadResidue hq (ip M (A r.val) w) (c'.pad r)
    libra := fun k => unshiftedMask k.val
    etaL  := shiftTerminalNonce 0 termL c'.etaL
    etaR  := shiftTerminalNonce 0 termR c'.etaR
    box   := fun j i => c'.box j i - foldedShiftFin K tau M Alpha W0 j i }

private theorem toLibraMask_phi_eq {q : Int} (hq : 0 < q) (nRows M d tau K : Nat)
    (A : Mat) (w : Vec) (wit : SumcheckTranscript d) (termL termR : Fp3)
    (Alpha : Mat) (W0 : Nat → Vec)
    (c : ConcreteZkCoin q nRows d tau M) :
    (phiConcreteZkCoin hq nRows M d tau K A w wit termL termR Alpha W0 c).toLibraMask =
      shiftLibraMask d wit (zeroWitnessTranscript d) c.toLibraMask := by
  funext k
  unfold ConcreteZkCoin.toLibraMask phiConcreteZkCoin
  dsimp only
  by_cases hk : k < d
  · simp only [hk, ↓reduceDIte]
    rfl
  · simp only [hk, ↓reduceDIte]
    unfold shiftLibraMask
    simp [hk]

private theorem toLibraMask_psi_eq {q : Int} (hq : 0 < q) (nRows M d tau K : Nat)
    (A : Mat) (w : Vec) (wit : SumcheckTranscript d) (termL termR : Fp3)
    (Alpha : Mat) (W0 : Nat → Vec)
    (c' : ConcreteZkCoin q nRows d tau M) :
    (psiConcreteZkCoin hq nRows M d tau K A w wit termL termR Alpha W0 c').toLibraMask =
      shiftLibraMask d (zeroWitnessTranscript d) wit c'.toLibraMask := by
  funext k
  unfold ConcreteZkCoin.toLibraMask psiConcreteZkCoin
  dsimp only
  by_cases hk : k < d
  · simp only [hk, ↓reduceDIte]
    rfl
  · simp only [hk, ↓reduceDIte]
    unfold shiftLibraMask
    simp [hk]

/-- Exact two-sided round-trip identity `(psi ∘ phi = id)` and `(phi ∘ psi = id)` on all
    `ConcreteZkCoin` tuples! -/
theorem concrete_zk_coin_bijection_roundtrip {q : Int} (hq : 0 < q) (nRows M d tau K : Nat)
    (A : Mat) (w : Vec) (wit : SumcheckTranscript d) (termL termR : Fp3)
    (Alpha : Mat) (W0 : Nat → Vec) :
    (∀ c, psiConcreteZkCoin hq nRows M d tau K A w wit termL termR Alpha W0
            (phiConcreteZkCoin hq nRows M d tau K A w wit termL termR Alpha W0 c) = c) ∧
    (∀ c', phiConcreteZkCoin hq nRows M d tau K A w wit termL termR Alpha W0
            (psiConcreteZkCoin hq nRows M d tau K A w wit termL termR Alpha W0 c') = c') := by
  have hUnpadPad : ∀ (a : Int) (u : Residue q), unpadResidue hq a (padResidue hq a u) = u := by
    intro a u; apply Subtype.ext
    dsimp only [padResidue, unpadResidue, residue]
    have hd := Int.emod_add_mul_ediv (a + u.val) q
    have h1 : (a + u.val) % q - a = u.val - q * ((a + u.val) / q) := by omega
    rw [h1, Int.sub_mul_emod_self_left, Int.emod_eq_of_lt u.property.1 u.property.2]
  have hPadUnpad : ∀ (a : Int) (v : Residue q), padResidue hq a (unpadResidue hq a v) = v := by
    intro a v; apply Subtype.ext
    dsimp only [padResidue, unpadResidue, residue]
    rw [Int.add_emod_emod]
    have h1 : a + (v.val - a) = v.val := by omega
    rw [h1, Int.emod_eq_of_lt v.property.1 v.property.2]
  constructor
  · intro c
    apply ConcreteZkCoin.ext_coin
    · funext r; exact hUnpadPad _ _
    · funext k
      have hm := toLibraMask_phi_eq hq nRows M d tau K A w wit termL termR Alpha W0 c
      dsimp only [psiConcreteZkCoin]
      rw [hm, shiftLibraMask_inv]
      unfold ConcreteZkCoin.toLibraMask
      simp [k.isLt]
    · dsimp only [psiConcreteZkCoin, phiConcreteZkCoin, shiftTerminalNonce]; grind only
    · dsimp only [psiConcreteZkCoin, phiConcreteZkCoin, shiftTerminalNonce]; grind only
    · funext j i; dsimp only [psiConcreteZkCoin, phiConcreteZkCoin]; omega
  · intro c'
    apply ConcreteZkCoin.ext_coin
    · funext r; exact hPadUnpad _ _
    · funext k
      have hm := toLibraMask_psi_eq hq nRows M d tau K A w wit termL termR Alpha W0 c'
      dsimp only [phiConcreteZkCoin]
      rw [hm, shiftLibraMask_inv]
      unfold ConcreteZkCoin.toLibraMask
      simp [k.isLt]
    · dsimp only [psiConcreteZkCoin, phiConcreteZkCoin, shiftTerminalNonce]; grind only
    · dsimp only [psiConcreteZkCoin, phiConcreteZkCoin, shiftTerminalNonce]; grind only
    · funext j i; dsimp only [psiConcreteZkCoin, phiConcreteZkCoin]; omega

private theorem nodup_length_le_of_subset {α : Type} :
    ∀ (xs ys : List α), xs.Nodup → (∀ x ∈ xs, x ∈ ys) → xs.length ≤ ys.length
  | [], _, _, _ => Nat.zero_le _
  | a :: xs, ys, hnd, hsub => by
    obtain ⟨ha_not_mem, hnd_xs⟩ := List.nodup_cons.mp hnd
    obtain ⟨s, t, rfl⟩ := List.mem_iff_append.mp (hsub a (.head _))
    have hsub' : ∀ x ∈ xs, x ∈ s ++ t := by
      intro x hx
      have hmem := hsub x (.tail _ hx)
      rw [List.mem_append, List.mem_cons] at hmem
      rw [List.mem_append]
      rcases hmem with hs | rfl | ht
      · exact .inl hs
      · exact False.elim (ha_not_mem hx)
      · exact .inr ht
    have ih := nodup_length_le_of_subset xs (s ++ t) hnd_xs hsub'
    simp only [List.length_cons, List.length_append] at ih ⊢
    omega

private theorem nodup_map_of_left_inv {α β : Type} {f : α → β} {g : β → α}
    (hinv : ∀ x, g (f x) = x) : ∀ {xs : List α}, xs.Nodup → (xs.map f).Nodup
  | [], _ => List.Pairwise.nil
  | a :: xs, hnd => by
    obtain ⟨ha, htail⟩ := List.nodup_cons.mp hnd
    apply List.nodup_cons.mpr
    refine ⟨?_, nodup_map_of_left_inv hinv htail⟩
    intro hmem
    obtain ⟨x, hx, hfx⟩ := List.mem_map.mp hmem
    have heq : x = a := by rw [← hinv x, hfx, hinv a]
    exact ha (heq ▸ hx)

private theorem filter_length_add_neg {α : Type} (p : α → Bool) :
    ∀ (xs : List α), (xs.filter p).length + (xs.filter (fun x => !p x)).length = xs.length
  | [] => rfl
  | a :: xs => by
    have ih := filter_length_add_neg p xs
    cases hp : p a <;> simp [hp] <;> omega

/-- Complete duplicate-free enumeration predicate for the finite randomness box
    `(Fin nRows → Residue q) × (Fin d → Quad Fp3) × Fp3^2 × [-bMask, bMask]^{tau × M}`. -/
def ValidFullZkCoinSpace {q : Int} {nRows d tau M : Nat} (bMask : Nat)
    (coins : List (ConcreteZkCoin q nRows d tau M)) : Prop :=
  0 < coins.length ∧
  coins.Nodup ∧
  ∀ c : ConcreteZkCoin q nRows d tau M,
    c ∈ coins ↔ inFinBoxBool (bMask : Int) c.box = true

/-- **PROVED (Zero-Assumption) Exact Count Equality Between Hybrid 1 and `Sim_ZK`
    (`hyb1_sim_exact_filter_count_eq`)**:
    For **every** valid witness `(w, W0, wit, termL, termR)` and **every** distinguisher
    `D : Option (ConcreteZkView q nRows d tau M) → Bool` (even distinguishers inspecting rejection
    aborts `none` vs accepted transcripts `some view`!), the exact accepting coin count of
    `mkHyb1UniformPadView` equals that of the **witness-free simulator `mkSimZkView`**! -/
theorem hyb1_sim_exact_filter_count_eq
    {q : Int} (hq : 0 < q) (nRows M d tau K : Nat) (hd : 0 < d)
    (A : Mat) (w : Vec) (rs : Nat → Fp3)
    (wit : SumcheckTranscript d) (hv : ValidSumcheckChain d rs wit)
    (termL termR : Fp3)
    (bMask bShift : Nat)
    (Alpha : Mat) (W0 : Nat → Vec)
    (hShift : ∀ (j : Fin tau) (i : Fin M),
      -(bShift : Int) ≤ foldedShiftFin K tau M Alpha W0 j i ∧
      foldedShiftFin K tau M Alpha W0 j i ≤ (bShift : Int))
    (coins : List (ConcreteZkCoin q nRows d tau M))
    (hCoins : ValidFullZkCoinSpace bMask coins)
    (D : Option (ConcreteZkView q nRows d tau M) → Bool) :
    (coins.filter (fun c => D (mkHyb1UniformPadView hq nRows M d tau K A w rs wit termL termR bMask bShift Alpha W0 c))).length =
    (coins.filter (fun c => D (mkSimZkView rs bMask bShift c))).length := by
  obtain ⟨_, hNodup, hMemIff⟩ := hCoins
  let phi := phiConcreteZkCoin hq nRows M d tau K A w wit termL termR Alpha W0
  let psi := psiConcreteZkCoin hq nRows M d tau K A w wit termL termR Alpha W0
  obtain ⟨hPsiPhi, hPhiPsi⟩ :=
    concrete_zk_coin_bijection_roundtrip hq nRows M d tau K A w wit termL termR Alpha W0
  have hLib := (libra_simulator_exact_bijection d hd rs wit hv).2
  have hTL  := (shiftTerminalNonce_bijection termL 0).2
  have hTR  := (shiftTerminalNonce_bijection termR 0).2
  -- First prove the equality for any distinguisher `D0` with `D0 none = false`:
  have hForNoneFalse : ∀ (D0 : Option (ConcreteZkView q nRows d tau M) → Bool),
      D0 none = false →
      (coins.filter (fun c => D0 (mkHyb1UniformPadView hq nRows M d tau K A w rs wit termL termR bMask bShift Alpha W0 c))).length =
      (coins.filter (fun c => D0 (mkSimZkView rs bMask bShift c))).length := by
    intro D0 hD0_none
    let pHyb : ConcreteZkCoin q nRows d tau M → Bool :=
      fun c => D0 (mkHyb1UniformPadView hq nRows M d tau K A w rs wit termL termR bMask bShift Alpha W0 c)
    let pSim : ConcreteZkCoin q nRows d tau M → Bool :=
      fun c => D0 (mkSimZkView rs bMask bShift c)
    -- View preservation on accepted Hybrid-1 coins:
    have hViewEq : ∀ c : ConcreteZkCoin q nRows d tau M,
        inFinBoxBool ((bMask : Int) - (bShift : Int))
          (fun j i => foldedShiftFin K tau M Alpha W0 j i + c.box j i) = true →
        mkHyb1UniformPadView hq nRows M d tau K A w rs wit termL termR bMask bShift Alpha W0 c =
          mkSimZkView rs bMask bShift (phi c) := by
      intro c hAcc
      have hPhiBox : (phi c).box = fun j i => foldedShiftFin K tau M Alpha W0 j i + c.box j i := rfl
      unfold mkHyb1UniformPadView mkRealZkView mkSimZkView
      dsimp only
      rw [hPhiBox, hAcc]
      simp only [↓reduceIte, Option.some.injEq]
      have hMaskEq := toLibraMask_phi_eq hq nRows M d tau K A w wit termL termR Alpha W0 c
      have hTr := hLib c.toLibraMask
      apply ConcreteZkView.ext_view
      · rfl
      · dsimp only [phi]; rw [hMaskEq]; exact hTr.1
      · funext k; dsimp only [phi]; rw [hMaskEq]; exact hTr.2 k.val k.isLt
      · exact hTL c.etaL
      · exact hTR c.etaR
      · rfl
    -- Forward inclusion: `((coins.filter pHyb).map phi) ⊆ coins.filter pSim`
    have hLe1 : (coins.filter pHyb).length ≤ (coins.filter pSim).length := by
      have hMapLen : ((coins.filter pHyb).map phi).length = (coins.filter pHyb).length :=
        List.length_map _
      rw [← hMapLen]
      apply nodup_length_le_of_subset _ _
        (nodup_map_of_left_inv hPsiPhi (hNodup.filter pHyb))
      intro c' hc'
      obtain ⟨c, hc_filt, rfl⟩ := List.mem_map.mp hc'
      obtain ⟨hc_mem, hpHyb⟩ := List.mem_filter.mp hc_filt
      -- `pHyb c = true` with `D0 none = false` forces interior acceptance:
      have hAcc : inFinBoxBool ((bMask : Int) - (bShift : Int))
          (fun j i => foldedShiftFin K tau M Alpha W0 j i + c.box j i) = true := by
        dsimp only [pHyb, mkHyb1UniformPadView, mkRealZkView] at hpHyb
        cases h : inFinBoxBool ((bMask : Int) - (bShift : Int))
            (fun j i => foldedShiftFin K tau M Alpha W0 j i + c.box j i) with
        | true => rfl
        | false => rw [h] at hpHyb; simp [hD0_none] at hpHyb
      have hInFull : inFinBoxBool (bMask : Int) (phi c).box = true := by
        rw [inFinBoxBool_iff] at hAcc ⊢
        intro j i
        have h1 := hAcc j i
        dsimp only [phi, phiConcreteZkCoin]
        omega
      apply List.mem_filter.mpr
      refine ⟨(hMemIff (phi c)).mpr hInFull, ?_⟩
      dsimp only [pSim]
      rw [← hViewEq c hAcc]
      exact hpHyb
    -- Backward inclusion: `((coins.filter pSim).map psi) ⊆ coins.filter pHyb`
    have hLe2 : (coins.filter pSim).length ≤ (coins.filter pHyb).length := by
      have hMapLen : ((coins.filter pSim).map psi).length = (coins.filter pSim).length :=
        List.length_map _
      rw [← hMapLen]
      apply nodup_length_le_of_subset _ _
        (nodup_map_of_left_inv hPhiPsi (hNodup.filter pSim))
      intro c hc
      obtain ⟨c', hc'_filt, rfl⟩ := List.mem_map.mp hc
      obtain ⟨_, hpSim⟩ := List.mem_filter.mp hc'_filt
      have hAccSim : inFinBoxBool ((bMask : Int) - (bShift : Int)) c'.box = true := by
        dsimp only [pSim, mkSimZkView] at hpSim
        cases h : inFinBoxBool ((bMask : Int) - (bShift : Int)) c'.box with
        | true => rfl
        | false => rw [h] at hpSim; simp [hD0_none] at hpSim
      have hPsiInFull : inFinBoxBool (bMask : Int) (psi c').box = true := by
        rw [inFinBoxBool_iff] at hAccSim ⊢
        intro j i
        have h1 := hAccSim j i
        have h2 := hShift j i
        dsimp only [psi, psiConcreteZkCoin]
        omega
      have hAccPsi : inFinBoxBool ((bMask : Int) - (bShift : Int))
          (fun j i => foldedShiftFin K tau M Alpha W0 j i + (psi c').box j i) = true := by
        have heq : (fun j i => foldedShiftFin K tau M Alpha W0 j i + (psi c').box j i) = c'.box := by
          funext j i; dsimp only [psi, psiConcreteZkCoin]; omega
        rw [heq]; exact hAccSim
      apply List.mem_filter.mpr
      refine ⟨(hMemIff (psi c')).mpr hPsiInFull, ?_⟩
      dsimp only [pHyb]
      rw [hViewEq (psi c') hAccPsi]
      have hpp : phi (psi c') = c' := hPhiPsi c'
      rw [hpp]
      exact hpSim
    exact Nat.le_antisymm hLe1 hLe2
  by_cases hDn : D none = false
  · exact hForNoneFalse D hDn
  · have hDneg : (fun v => !D v) none = false := by
      cases h : D none <;> simp_all
    have hNegEq := hForNoneFalse (fun v => !D v) hDneg
    have hSum1 := filter_length_add_neg
      (fun c => D (mkHyb1UniformPadView hq nRows M d tau K A w rs wit termL termR bMask bShift Alpha W0 c)) coins
    have hSum2 := filter_length_add_neg
      (fun c => D (mkSimZkView rs bMask bShift c)) coins
    omega

/-- For the finite box view, including aborts, the uniform-pad hybrid and
    the simulator have identical counts. The remaining advantage is exactly
    that of distinguishing the supplied pad map from a uniform pad in this
    view. Instantiation with a Module-LWE distribution requires a separate
    computational assumption and a choice of map and randomness. -/
theorem concrete_zk_simulator_mlwe_reduction
    {q : Int} (hq : 0 < q) (nRows M d tau K : Nat)
    (hd : 0 < d)
    (mlwePad : (Fin nRows → Residue q) → (Fin nRows → Residue q))
    (A : Mat) (w : Vec) (rs : Nat → Fp3)
    (wit : SumcheckTranscript d) (hv : ValidSumcheckChain d rs wit)
    (termL termR : Fp3)
    (bMask bShift : Nat)
    (Alpha : Mat) (W0 : Nat → Vec)
    (hShift : ∀ (j : Fin tau) (i : Fin M),
      -(bShift : Int) ≤ foldedShiftFin K tau M Alpha W0 j i ∧
      foldedShiftFin K tau M Alpha W0 j i ≤ (bShift : Int))
    (coins : List (ConcreteZkCoin q nRows d tau M))
    (hCoins : ValidFullZkCoinSpace bMask coins)
    (D : Option (ConcreteZkView q nRows d tau M) → Bool) :
    (∀ c v u j,
      mkRealZkView hq nRows M d tau K mlwePad A w rs wit termL termR bMask bShift Alpha W0 c = some v →
      sumR M (fun i => if hi : i < M then u i * v.zTail j ⟨i, hi⟩ else 0) =
        sumR K (fun a => ip M u (W0 a) * Alpha a j.val) +
        sumR M (fun i => if hi : i < M then u i * c.box j ⟨i, hi⟩ else 0)) ∧
    (coins.filter (fun c => D (mkHyb1UniformPadView hq nRows M d tau K A w rs wit termL termR bMask bShift Alpha W0 c))).length =
      (coins.filter (fun c => D (mkSimZkView rs bMask bShift c))).length ∧
    distAdv coins
        (mkRealZkView hq nRows M d tau K mlwePad A w rs wit termL termR bMask bShift Alpha W0)
        (mkSimZkView rs bMask bShift) D =
      distAdv coins
        (mkRealZkView hq nRows M d tau K mlwePad A w rs wit termL termR bMask bShift Alpha W0)
        (mkHyb1UniformPadView hq nRows M d tau K A w rs wit termL termR bMask bShift Alpha W0) D := by
  have hCountEq := hyb1_sim_exact_filter_count_eq hq nRows M d tau K hd A w rs wit hv
    termL termR bMask bShift Alpha W0 hShift coins hCoins D
  have hDistEq : distAdv coins
      (mkRealZkView hq nRows M d tau K mlwePad A w rs wit termL termR bMask bShift Alpha W0)
      (mkSimZkView rs bMask bShift) D =
    distAdv coins
      (mkRealZkView hq nRows M d tau K mlwePad A w rs wit termL termR bMask bShift Alpha W0)
      (mkHyb1UniformPadView hq nRows M d tau K A w rs wit termL termR bMask bShift Alpha W0) D := by
    unfold distAdv
    dsimp only
    rw [hCountEq]
  refine ⟨fun c v u j hAcc =>
      mkRealZkView_zTail_linear_homomorphic hq nRows M d tau K mlwePad A w rs wit termL termR
        bMask bShift Alpha W0 c v hAcc u j,
    hCountEq, hDistEq⟩

/-- Hybrid bound for the earlier box model. The Libra bijection, terminal
nonce translations and the count of accepted boxes give zero cost for the
second hop, including distinguishers which inspect aborts. Only the first
hop depends on the supplied pad sampler. -/
theorem full_zk_mlwe_libra_rejection_reduction
    {q : Int} (hq : 0 < q) (nRows M d tau K : Nat)
    (hd : 0 < d)
    (mlwePad : (Fin nRows → Residue q) → (Fin nRows → Residue q))
    (A : Mat) (w : Vec) (rs : Nat → Fp3)
    (wit : SumcheckTranscript d) (hv : ValidSumcheckChain d rs wit)
    (termL termR : Fp3)
    (bMask bShift : Nat)
    (Alpha : Mat) (W0 : Nat → Vec)
    (hShift : ∀ (j : Fin tau) (i : Fin M),
      -(bShift : Int) ≤ foldedShiftFin K tau M Alpha W0 j i ∧
      foldedShiftFin K tau M Alpha W0 j i ≤ (bShift : Int))
    (coins : List (ConcreteZkCoin q nRows d tau M))
    (hCoins : ValidFullZkCoinSpace bMask coins)
    (D : Option (ConcreteZkView q nRows d tau M) → Bool) :
    let real := mkRealZkView hq nRows M d tau K mlwePad A w rs wit termL termR bMask bShift Alpha W0
    let hybrid := mkHyb1UniformPadView hq nRows M d tau K A w rs wit termL termR bMask bShift Alpha W0
    distAdv coins real (mkSimZkView rs bMask bShift) D ≤ distAdv coins real hybrid D := by
  intro real hybrid
  have counts := hyb1_sim_exact_filter_count_eq hq nRows M d tau K hd A w rs wit hv
    termL termR bMask bShift Alpha W0 hShift coins hCoins D
  apply Frac.le_trans (distAdv_triangle coins hCoins.1 real hybrid _ D)
  generalize distAdv coins real hybrid D = cost
  unfold distAdv hybrid
  simp only [counts, Nat.le_refl, ↓reduceIte, Nat.sub_self]
  unfold Frac.ofDiv
  simp only [hCoins.1, ↓reduceDIte]
  rw [Frac.le_def]
  change (cost.num * coins.length + 0 * cost.den) * cost.den ≤
    cost.num * (cost.den * coins.length)
  rw [Nat.zero_mul, Nat.add_zero, Nat.mul_assoc, Nat.mul_comm coins.length]
  exact Nat.le_refl _

/-! ## PM60 challenge lifts and linear openings -/

open Spliff.SingleRingZeroBridge Spliff.PaperProofs

namespace Whiteout

abbrev Label := Fin 64 → Fin 4
abbrev Lift := Fin 64 → Int

def Lifts (b : Label) (c : Lift) : Prop := ∀ j, c j % 4 = (b j).val

theorem different_labels {b₁ b₂ : Label} {c₁ c₂ : Lift}
    (h₁ : Lifts b₁ c₁) (h₂ : Lifts b₂ c₂) (ne : b₁ ≠ b₂) : c₁ ≠ c₂ := by
  rintro rfl
  apply ne
  funext j
  apply Fin.ext
  have := h₁ j
  have := h₂ j
  omega

end Whiteout

open Whiteout

/-- The public lift check is separate from sampling. Distinct labels imply distinct
lifts by `different_labels`. Even distinct lifts of the same label are covered. -/
theorem whiteout_mod4_challenge_unit_in_R60 {b₁ b₂ : Label} {c₁ c₂ : Lift}
    (h₁ : Lifts b₁ c₁) (h₂ : Lifts b₂ c₂) (ne : c₁ ≠ c₂)
    (small : ∀ j, (c₁ j).natAbs ≤ 31 ∧ (c₂ j).natAbs ≤ 31) :
    let δ := fun i => c₁ i - c₂ i
    let f := intToRq P60 64 δ
    let u := invRq P60 3 ZETA16 f
    4^64 = (2^128 : Nat) ∧
    (∀ i, δ i % 4 = ((b₁ i).val - ((b₂ i).val : Int)) % 4) ∧
    (∃ i, δ i ≠ 0) ∧ (∀ i, (δ i).natAbs ≤ 62) ∧ 62 ≤ (63 : Nat) ∧
    (∀ j, rqToSlots P60 8 ZETA16 f j ≠ zeroSlot P60 8) ∧
    mulRq P60 64 f u = oneRq P60 64 ∧ mulRq P60 64 u f = oneRq P60 64 := by
  intro δ f u
  have nz : ∃ i, δ i ≠ 0 := by
    apply Classical.byContradiction
    intro bad
    exact ne (funext fun i => Int.sub_eq_zero.mp (Classical.byContradiction fun h => bad ⟨i,h⟩))
  have bd (i) : (δ i).natAbs ≤ 62 := by
    have := small i
    unfold δ
    omega
  refine ⟨by decide, ?_, nz, bd, by decide,
    p60_lyubashevsky_seiler 3 δ nz (fun i => Nat.le_trans (bd i) (by decide))⟩
  intro i
  unfold δ
  rw [Int.sub_emod, h₁ i, h₂ i]

abbrev LinearTail := Fin 63 → F

def linearMask (m : LinearTail) : Fin 64 → F := Fin.cases 0 m

def maskedTie (inner : Fin 64 → F) (m : LinearTail) (j : Fin 64) : F :=
  inner j + linearMask m j

/-- A uniform vector of 63 residues gives every joint tail exactly one preimage,
for every fixed inner product polynomial. Only the scalar is public. The prover
does not sample the tail directly: `linear_tie_limb_mask_hides_nonconstant` shows
that the limb masks of `crates/spliff-prover/src/terminal.rs::blind` are such a tail. -/
theorem linear_tie_zero_ct_mask_hides_nonconstant (inner : Fin 64 → F) :
    (∀ m, linearMask m 0 = 0 ∧ maskedTie inner m 0 = inner 0) ∧
    OnePreimage (fun m : LinearTail => fun j : Fin 63 => maskedTie inner m j.succ) := by
  refine ⟨fun m => ⟨rfl, Fin.add_zero _⟩, ?_⟩
  intro t
  refine ⟨fun j => t j - inner j.succ, ?_, ?_⟩
  · funext j
    change inner j.succ + (t j - inner j.succ) = t j
    grind only
  · intro m eq
    funext j
    have e : inner j.succ + m j = t j := congrFun eq j
    rw [← e]
    grind only

/-- Integer budget of the leftover-hash argument across the 255 nonempty slot
supports. The historical single-tie profile has 64 secret and 24 error rings and a
root of rank 24. Both three-tie tags have 78 secret and 26 error rings and a root
of rank 26 (`crates/spliff-core/src/codec.rs::TerminalProfile`). For a support of
`s` slots, `bits` is the entropy of the salt projection after the pinned constant
digits are removed, `leak` is what the tie coefficients in the projection can
reveal (one field element of at most 60 bits each), and `capacity` counts the root
rows of the projection. What is left after the leakage covers the root with
`2·128 + 8` bits to spare. -/
theorem stat_lhl_v4_all_255_slot_characters_bound (S : Fin 8 → Bool) (nonempty : ∃ j, S j) :
    let s := ((List.finRange 8).filter S).length
    let bits := s * 8 * (64 + 24) * 18 - 4 * 18
    let leak := 1 * (s * 8 * 60)
    let capacity := s * 8 * 60 * 24
    let threeBits := s * 8 * (78 + 26) * 18 - 12 * 18
    let threeLeak := 3 * (s * 8 * 60)
    let threeCapacity := s * 8 * 60 * 26
    P60 < 2^60 ∧ 2^8 - 1 = (255 : Nat) ∧ 1 ≤ s ∧ s ≤ 8 ∧
    capacity + 264 ≤ bits - leak ∧
    (s = 1 → bits - leak = 12120 ∧ capacity + 264 = 11784) ∧
    threeCapacity + 264 ≤ threeBits - threeLeak ∧
    (s = 1 → threeBits - threeLeak = 13320 ∧ threeCapacity + 264 = 12744) := by
  intro s bits leak capacity threeBits threeLeak threeCapacity
  obtain ⟨j,hj⟩ := nonempty
  have lo : 0 < s := List.length_pos_of_mem (List.mem_filter.mpr ⟨List.mem_finRange j,hj⟩)
  have hi : s ≤ 8 := by simpa using List.length_filter_le S (List.finRange 8)
  refine ⟨by decide, by decide, lo, hi, ?_⟩
  unfold bits leak capacity threeBits threeLeak threeCapacity
  omega

/-! ## Whiteout, Definition 2.5 and Theorem 2.7

Keep the mass field abstract so that the Gaussian weights need not be rational.
The identities use the line CDF increments. The analytic envelopes in Lemma 2.6
are separately needed to implement these weights as probabilities.
-/

namespace Whiteout

abbrev Response (n : Nat) := Fin n → Lift
abbrev Point (n : Nat) := Lift × Response n

variable {n : Nat}

def rotate (x : Response n) (j : Fin 64) : Response n := fun a i =>
  if h : j.val ≤ i.val then x a ⟨i.val - j.val, by omega⟩
  else -x a ⟨i.val + 64 - j.val, by omega⟩

def shift (x : Response n) (j : Fin 64) (t : Int) (p : Point n) : Point n :=
  (fun i => if i = j then p.1 i + t else p.1 i,
   fun a i => p.2 a i + t * rotate x j a i)

def mask (x : Response n) (p : Point n) : Response n := fun a i =>
  p.2 a i - ((List.finRange 64).map fun j => p.1 j * rotate x j a i).sum

theorem shift_add (x : Response n) (j : Fin 64) (s t : Int) (p : Point n) :
    shift x j t (shift x j s p) = shift x j (s+t) p := by
  apply Prod.ext
  · funext i
    simp only [shift]
    split <;> omega
  · funext a i
    simp only [shift, Int.add_mul, Int.add_assoc]

theorem shift_zero (x : Response n) (j : Fin 64) (p : Point n) :
    shift x j 0 p = p := by simp [shift]

private theorem update_sum (l : List (Fin 64)) (nd : l.Nodup) (j : Fin 64)
    (c v : Lift) (t : Int) :
    (l.map fun i => (if i = j then c i + t else c i) * v i).sum =
      (l.map fun i => c i * v i).sum + if j ∈ l then t * v j else 0 := by
  induction l with
  | nil => simp
  | cons k l ih =>
    obtain ⟨absent,tail⟩ := List.nodup_cons.mp nd
    by_cases eq : k = j
    · subst k
      simp only [List.map_cons,List.sum_cons,ih tail,absent,List.mem_cons,true_or,
        ↓reduceIte,Int.add_mul]
      omega
    · simp only [List.map_cons,List.sum_cons,ih tail,eq,List.mem_cons,Ne.symm eq,
        false_or,↓reduceIte,Int.add_assoc]

theorem shift_mask (x : Response n) (j : Fin 64) (t : Int) (p : Point n) :
    mask x (shift x j t p) = mask x p := by
  funext a i
  unfold mask
  dsimp only [shift]
  rw [update_sum _ (List.nodup_finRange _) j p.1 (fun k => rotate x k a i) t,
    ite_eq_left (List.mem_finRange j)]
  omega

def labelAt (b : Label) (k : Nat) : Label := fun i => if i.val < k then b i else 0

theorem shift_cancel (x : Response n) (j : Fin 64) (s t : Int) (hst : s + t = 0)
    (p : Point n) : shift x j t (shift x j s p) = p := by
  rw [shift_add, hst, shift_zero]

theorem shift_inj (x : Response n) (j : Fin 64) (t : Int) (p q : Point n)
    (e : shift x j t p = shift x j t q) : p = q := by
  have h := congrArg (shift x j (-t)) e
  rwa [shift_cancel x j t (-t) (by omega), shift_cancel x j t (-t) (by omega)] at h

theorem shift_four_ne (x : Response n) (j : Fin 64) (p : Point n) : shift x j 4 p ≠ p := by
  intro e
  have h := congrFun (congrArg Prod.fst e) j
  simp only [shift, ↓reduceIte] at h
  omega

/-- A move of size `t ≡ b j (mod 4)` at position `j` carries lifts of the first
`j` residues to lifts of the first `j + 1`, and back. -/
theorem lifts_shift (x : Response n) (b : Label) (j : Fin 64) (t : Int)
    (ht : t % 4 = ((b j).val : Int)) (p : Point n) :
    Lifts (labelAt b (j.val+1)) (shift x j t p).1 ↔ Lifts (labelAt b j.val) p.1 := by
  constructor <;> intro h i <;> have hi := h i <;>
    simp only [labelAt, shift] at hi ⊢ <;> by_cases e : i = j
  all_goals
    first
    | subst i
      simp only [Nat.lt_irrefl, Nat.lt_succ_self, ↓reduceIte, Fin.val_zero] at hi ⊢
      omega
    | have : i.val ≠ j.val := fun he => e (Fin.ext he)
      simpa only [e, ↓reduceIte, show i.val < j.val+1 ↔ i.val < j.val by omega] using hi

/-- Either move of the one-dimensional sampler, including the stay for residue zero. -/
def path (x : Response n) (b : Label) (minus : Fin 64 → Bool) (p : Point n) :
    Nat → Point n
  | 0 => p
  | k+1 =>
    let q := path x b minus p k
    if h : k < 64 then
      let j : Fin 64 := ⟨k,h⟩
      let r : Int := (b j).val
      shift x j (if minus j && r != 0 then r-4 else r) q
    else q

theorem path_spec (x : Response n) (b : Label) (minus : Fin 64 → Bool) (p : Point n)
    (start : Lifts (labelAt b 0) p.1) (k : Nat) (hk : k ≤ 64) :
    mask x (path x b minus p k) = mask x p ∧
    Lifts (labelAt b k) (path x b minus p k).1 := by
  induction k with
  | zero => exact ⟨rfl,start⟩
  | succ k ih =>
    have lt : k < 64 := hk
    obtain ⟨inv,lift⟩ := ih (by omega)
    rw [path, dite_eq_left lt, shift_mask, inv]
    refine ⟨rfl, ?_⟩
    intro i
    have old := lift i
    simp only [labelAt] at old
    simp only [labelAt,shift]
    by_cases e : i = (⟨k,lt⟩ : Fin 64)
    · subst i
      simp only [Nat.lt_irrefl, Nat.lt_succ_self, ↓reduceIte,Fin.val_zero] at old ⊢
      have := (b ⟨k,lt⟩).isLt
      split <;> omega
    · have : i.val ≠ k := fun h => e (Fin.ext h)
      simpa only [e, ↓reduceIte, show i.val < k+1 ↔ i.val < k by omega] using old

variable {R : Type} [Field R]

/-- `norm b` is the reciprocal lift partition function. The response law is
already normalized. Neither law depends on the secret. -/
structure Target (R : Type) [Field R] (n : Nat) where
  lift : Lift → R
  gaussian : Response n → R
  norm : Label → R
  live : ∀ c z, lift c * gaussian z ≠ 0
  norm_ne : ∀ b, norm b ≠ 0

def Target.weight (d : Target R n) (p : Point n) := d.lift p.1 * d.gaussian p.2

open Classical in
noncomputable def Target.law (d : Target R n) (b : Label) (p : Point n) : R :=
  if Lifts b p.1 then d.norm b * d.weight p else 0

/-- Unnormalized mass strictly below the point on its residue line, and
the ratio Ωᵣ/Ω₀. Only a one-step CDF difference and periodicity are used. -/
structure Lines (d : Target R n) (x : Response n) where
  lower : Fin 64 → Point n → R
  ratio : Fin 64 → Fin 4 → Point n → R
  increment : ∀ j p, lower j (shift x j 4 p) = lower j p + d.weight p
  periodic : ∀ j r p, ratio j r (shift x j 4 p) = ratio j r p
  stay : ∀ j p, ratio j 0 p = 1

variable {d : Target R n} {x : Response n}

/-- The two outgoing probabilities before multiplying by 1/M. -/
def Lines.left (l : Lines d x) (j : Fin 64) (r : Fin 4) (p : Point n) :=
  (l.lower j (shift x j r.val p) - l.ratio j r p * l.lower j p) / d.weight p

def Lines.right (l : Lines d x) (j : Fin 64) (r : Fin 4) (p : Point n) :=
  l.ratio j r p - l.left j r p

theorem Lines.zero_residue (l : Lines d x) (j : Fin 64) (p : Point n) :
    l.left j 0 p = 0 ∧ l.right j 0 p = 1 := by
  simp only [Lines.right,Lines.left,Fin.val_zero,Int.ofNat_zero,shift_zero,l.stay,
    Field.div_eq_mul_inv]
  constructor <;> grind only

private theorem left_mass (l : Lines d x) (j : Fin 64) (r : Fin 4) (p : Point n) :
    d.weight p * l.left j r p =
      l.lower j (shift x j r.val p) - l.ratio j r p * l.lower j p := by
  unfold Lines.left
  rw [Field.div_eq_mul_inv, CommSemiring.mul_comm (d.weight p), Semiring.mul_assoc,
    Field.inv_mul_cancel (show d.weight p ≠ 0 from d.live _ _), Semiring.mul_one]

/-- The incoming mass from the two adjacent sources telescopes (Lemma 2.6). -/
theorem Lines.incoming (l : Lines d x) (j : Fin 64) (r : Fin 4) (p : Point n) :
    d.weight p * l.right j r p +
      d.weight (shift x j 4 p) * l.left j r (shift x j 4 p) =
    d.weight (shift x j r.val p) := by
  unfold Lines.right
  rw [Ring.sub_eq_add_neg, Semiring.left_distrib, Ring.mul_neg, left_mass, left_mass,
    l.periodic, shift_add, Int.add_comm 4, ← shift_add, l.increment, l.increment]
  grind only

open Classical in
/-- `ρ = 1/(M M')`. The ratio of reciprocal partition functions is θ₀/θᵣ,
the residue correction from the independent dummy test. The argument is
the subprobability law, so an abort contributes no mass at the next step. -/
noncomputable def Lines.step (l : Lines d x) (ρ : R) (b : Label) (j : Fin 64)
    (μ : Point n → R) (q : Point n) : R :=
  if Lifts (labelAt b (j.val+1)) q.1 then
    let r := b j
    let p := shift x j (-(r.val : Int)) q
    let p' := shift x j 4 p
    ρ * (d.norm (labelAt b (j.val+1)) / d.norm (labelAt b j.val)) *
      (μ p * l.right j r p + μ p' * l.left j r p')
  else 0

open Classical in
/-- `Lines.step` written out. The two sources of `q` are `q - r` and `q - r + 4`
on its line. -/
theorem Lines.step_eq (l : Lines d x) (ρ : R) (b : Label) (j : Fin 64)
    (μ : Point n → R) (q : Point n) :
    l.step ρ b j μ q =
      if Lifts (labelAt b (j.val+1)) q.1 then
        ρ * (d.norm (labelAt b (j.val+1)) / d.norm (labelAt b j.val)) *
          (μ (shift x j (-((b j).val : Int)) q) *
              l.right j (b j) (shift x j (-((b j).val : Int)) q) +
           μ (shift x j 4 (shift x j (-((b j).val : Int)) q)) *
              l.left j (b j) (shift x j 4 (shift x j (-((b j).val : Int)) q)))
      else 0 := rfl

private theorem sources (b : Label) (j : Fin 64) (q : Point n)
    (hq : Lifts (labelAt b (j.val+1)) q.1) :
    let p := shift x j (-((b j).val : Int)) q
    Lifts (labelAt b j.val) p.1 ∧ Lifts (labelAt b j.val) (shift x j 4 p).1 := by
  intro p
  constructor <;> intro i <;> have h := hq i <;>
    simp only [labelAt,p,shift] at h ⊢ <;> by_cases e : i = j
  all_goals
    first
    | subst i
      simp only [Nat.lt_irrefl,Nat.lt_succ_self,↓reduceIte,Fin.val_zero] at h ⊢
      omega
    | have : i.val ≠ j.val := fun he => e (Fin.ext he)
      simpa only [e,↓reduceIte,show i.val < j.val+1 ↔ i.val < j.val by omega] using h

private theorem scale_step (a b c u v w s t ρ : R) (hb : b ≠ 0) (flow : u*s + v*t = w) :
    ρ * (c / b) * (a * (b*u) * s + a * (b*v) * t) = a * ρ * (c*w) := by
  rw [← flow, Field.div_eq_mul_inv]
  calc
    _ = a * ρ * (c * (u*s + v*t)) * (b * b⁻¹) := by grind only
    _ = _ := by rw [Field.mul_inv_cancel hb, Semiring.mul_one]

theorem Lines.step_law (l : Lines d x) (a ρ : R) (b : Label) (j : Fin 64) (q : Point n) :
    l.step ρ b j (fun p => a * d.law (labelAt b j.val) p) q =
      a * ρ * d.law (labelAt b (j.val+1)) q := by
  classical
  by_cases hq : Lifts (labelAt b (j.val+1)) q.1
  · let p := shift x j (-((b j).val : Int)) q
    obtain ⟨hp,hp'⟩ := sources (x := x) b j q hq
    have flow := l.incoming j (b j) p
    have back : shift x j (b j).val p = q := by
      unfold p
      rw [shift_add,show -((b j).val : Int) + (b j).val = 0 by omega,shift_zero]
    rw [back] at flow
    simp only [Lines.step, Target.law, hq, hp, hp', ↓reduceIte]
    exact scale_step _ _ _ _ _ _ _ _ _ (d.norm_ne _) flow
  · simp only [Lines.step,Target.law,hq,↓reduceIte,Semiring.mul_zero]

noncomputable def Lines.run (l : Lines d x) (ρ : R) (b : Label) : Nat → Point n → R
  | 0 => d.law (labelAt b 0)
  | k+1 => if h : k < 64 then l.step ρ b ⟨k,h⟩ (l.run ρ b k) else l.run ρ b k

theorem Lines.run_law (l : Lines d x) (ρ : R) (b : Label) (k : Nat) (hk : k ≤ 64) :
    l.run ρ b k = fun p => ρ^k * d.law (labelAt b k) p := by
  induction k with
  | zero => simp only [Lines.run, Semiring.pow_zero, Semiring.one_mul]
  | succ k ih =>
    have lt : k < 64 := hk
    rw [Lines.run,dite_eq_left lt,ih (by omega),Semiring.pow_succ]
    exact funext (l.step_law _ _ b ⟨k,lt⟩)

theorem label_done (b : Label) : labelAt b 64 = b := by
  funext j
  exact ite_eq_left j.isLt

/-- Joint law, conditional on the sampler succeeding. Public norm checks
performed after sampling must be applied identically to the simulator. -/
noncomputable def Lines.accepted (l : Lines d x) (ρ : R) (v : Label × Point n) : R :=
  ((4^64 : R)⁻¹ * l.run ρ v.1 64 v.2) / (ρ^64)

noncomputable def Target.simulator (d : Target R n) (v : Label × Point n) : R :=
  (4^64 : R)⁻¹ * d.law v.1 v.2

end Whiteout

/-- The algebraic core of Whiteout, Thm. 2.7, over any field: 64 applications of
`Lines.step` to the target law of the zero label give `ρ^64` times the target law
of the label, and each path keeps the mask. The line functions `lower` and `ratio`
may depend on the secret; `Target.simulator` does not.

This is a field identity. Nothing here says that `left` and `right` are
probabilities or that the weights are summable, and the identity also holds for
line data with negative `left`. Its reading as a statement about laws, with the
order hypotheses and the sub-Markov property of the step, is
`Spliff.ConfidenceTheorems.whiteout_mod4_irs_subMarkov_simulation`; the transfer
to the fixed-point sampler of `crates/spliff-prover/src/terminal.rs` is
`Spliff.ConfidenceTheorems.finite_precision_irs_tv_bound`. -/
theorem whiteout_mod4_irs_zero_tv_simulation {R : Type} [Field R] {n : Nat}
    (d : Target R n) (x : Response n) (l : Lines d x) (ρ : R) (live : ρ^64 ≠ 0) :
    (∀ b minus p, Lifts (labelAt b 0) p.1 →
      mask x (path x b minus p 64) = mask x p ∧ Lifts b (path x b minus p 64).1) ∧
    (∀ b p, l.run ρ b 64 p = ρ^64 * d.law b p) ∧
    l.accepted ρ = d.simulator := by
  have raw (b : Label) (p : Point n) : l.run ρ b 64 p = ρ^64 * d.law b p := by
    rw [l.run_law ρ b 64 (by decide), label_done]
  refine ⟨fun b minus p hp => ?_, raw, ?_⟩
  · simpa only [label_done] using path_spec x b minus p hp 64 (by decide)
  · funext v
    rw [Lines.accepted, Target.simulator, raw, Field.div_eq_mul_inv,
      CommSemiring.mul_comm (ρ^64), ← Semiring.mul_assoc, Semiring.mul_assoc _ (ρ^64),
      Field.mul_inv_cancel live, Semiring.mul_one]

/-! ## Finite leftover hashing for the V4 slot budget

The hash is the root alone. Charge a pair of salts to its actual slot agreement
set; the collision allowance per agreeing slot covers the root rows of the profile.
The tie rings are leakage on the salt: the entropy of a projection is counted after
removing the pinned mask digits and the tie coefficients that lie in it.
-/
namespace V4

abbrev Support := Fin 8 → Bool

def slots (S : Support) := ((List.finRange 8).filter S).length

inductive Profile
  | oneTie
  | threeTies

def Profile.rank : Profile → Nat
  | .oneTie => 24
  | .threeTies => 26

def Profile.rings : Profile → Nat
  | .oneTie => 64 + 24
  | .threeTies => 78 + 26

def Profile.ties : Profile → Nat
  | .oneTie => 1
  | .threeTies => 3

variable (P : Profile)

/-- Bits of root in an `s`-slot projection. -/
def capacity (S : Support) := slots S * 8 * 60 * P.rank
/-- Bits of salt in an `s`-slot projection, given the ties. -/
def entropy (S : Support) :=
  slots S * 8 * P.rings * 18 - P.ties*4*18 - P.ties * (slots S * 8 * 60)
def size (b : Nat) : Rat := ((2^b : Nat) : Rat)

set_option exponentiation.threshold 512 in
theorem budget (S : Support) (hn : ∃ i, S i) :
    256 * (size 128 * size 128) * size (capacity P S) ≤ size (entropy P S) := by
  have hs := stat_lhl_v4_all_255_slot_characters_bound S hn
  have gap : 8 + (128 + 128) + capacity P S ≤ entropy P S := by
    dsimp only at hs
    cases P <;> simp only [entropy, capacity, slots, Profile.rank, Profile.rings, Profile.ties] <;> omega
  have h := Rat.natCast_le_natCast.mpr (Nat.pow_le_pow_right (n := 2) (by decide) gap)
  rw [Nat.pow_add, Nat.pow_add 2 8, Nat.pow_add 2 128,
    Rat.natCast_mul,Rat.natCast_mul,Rat.natCast_mul] at h
  exact h

variable {A B K Y T : Type}

private def total (l : List A) (f : A → Rat) := (l.map f).sum

private theorem cons (a : A) (l : List A) (f : A → Rat) :
    total (a::l) f = f a + total l f := by simp [total]

private theorem total_add (l : List A) (f g : A → Rat) :
    total l (fun a => f a + g a) = total l f + total l g := by
  induction l with
  | nil => exact (Rat.add_zero _).symm
  | cons _ _ ih => rw [cons,cons,cons,ih]; grind only

private theorem total_mul (l : List A) (c : Rat) (f : A → Rat) :
    total l (fun a => c * f a) = c * total l f := by
  induction l with
  | nil => exact (Rat.mul_zero _).symm
  | cons _ _ ih => rw [cons,cons,ih,Rat.mul_add]

private theorem total_const (l : List A) (c : Rat) :
    total l (fun _ => c) = (l.length : Rat) * c := by
  induction l with
  | nil => simp [total]
  | cons _ _ ih => rw [cons,ih,List.length_cons,Rat.natCast_add,Rat.natCast_ofNat]; grind only

private theorem total_le (l : List A) (f g : A → Rat) (h : ∀ a ∈ l, f a ≤ g a) :
    total l f ≤ total l g := by
  induction l with
  | nil => exact Rat.le_refl
  | cons a l ih =>
    rw [cons,cons]
    have := h a List.mem_cons_self
    have := ih fun b hb => h b (List.mem_cons_of_mem _ hb)
    grind only

private theorem swap (l : List A) (r : List B) (f : A → B → Rat) :
    total l (fun a => total r (f a)) = total r (fun b => total l (fun a => f a b)) := by
  induction l with
  | nil =>
    change 0 = total r (fun _ => 0)
    rw [total_const,Rat.mul_zero]
  | cons _ _ ih => simp only [cons,total_add,ih]

/-- Repetitions in an elementary sample space represent multiplicity. -/
structure Sample (A : Type) where
  data : List A
  pos : 0 < data.length

namespace Sample

variable (s : Sample A)

def E (f : A → Rat) : Rat := (s.data.length : Rat)⁻¹ * total s.data f

theorem const (c : Rat) : s.E (fun _ => c) = c := by
  rw [E,total_const,← Rat.mul_assoc,Rat.inv_mul_cancel _ (Rat.ne_of_gt
    (Rat.natCast_pos.mpr s.pos)),Rat.one_mul]

theorem add (f g : A → Rat) : s.E (fun x => f x + g x) = s.E f + s.E g := by
  simp only [E,total_add,Rat.mul_add]

theorem mul (c : Rat) (f : A → Rat) : s.E (fun x => c * f x) = c * s.E f := by
  rw [E,total_mul,E]
  grind only

theorem mono {f g : A → Rat} (h : ∀ x, f x ≤ g x) : s.E f ≤ s.E g :=
  Rat.mul_le_mul_of_nonneg_left (total_le _ _ _ fun x _ => h x)
    (Rat.le_of_lt (Rat.inv_pos.mpr (Rat.natCast_pos.mpr s.pos)))

theorem commute (r : Sample B) (f : A → B → Rat) :
    s.E (fun a => r.E (f a)) = r.E (fun b => s.E (fun a => f a b)) := by
  simp only [E,total_mul]
  rw [swap s.data r.data f]
  grind only

theorem sum (r : List B) (f : A → B → Rat) :
    s.E (fun a => total r (f a)) = total r (fun b => s.E (fun a => f a b)) := by
  rw [E,swap,← total_mul]
  rfl

end Sample

noncomputable section

open Classical in
def hit (a b : A) : Rat := if a = b then 1 else 0

def signal (m : Rat) (a y : Y) : Rat := m * hit a y + (-1)

private theorem orthogonal (ys : Sample Y) (m : Rat)
    (uniform : ∀ y, m * ys.E (hit y) = 1) (a b : Y) :
    ys.E (fun y => signal m a y * signal m b y) = m * hit a b + (-1) := by
  have same (y : Y) : hit a y * hit b y = hit a b * hit a y := by
    unfold hit
    split <;> split <;> split <;> grind only
  have eq : (fun y => signal m a y * signal m b y) =
      fun y => (m*hit a b - 1)*(m*hit a y) + (-1)*(m*hit b y) + 1 := by
    funext y
    unfold signal
    have := same y
    grind only
  rw [eq,ys.add,ys.add,ys.mul,ys.mul,ys.mul,ys.mul,ys.const,uniform,uniform]
  grind only

def excess (keys : Sample K) (m : Rat) (hash : K → A → Y) (x z : A) :=
  m * keys.E (fun k => hit (hash k x) (hash k z)) + (-1)

def deviation (salts : Sample A) (m : Rat) (hash : K → A → Y) (k : K) (y : Y) :=
  salts.E fun x => signal m (hash k x) y

/-- TV of (seed, hash) from (seed, uniform), as half the mean absolute
deviation of the density relative to the uniform output law. -/
def distance (keys : Sample K) (ys : Sample Y) (salts : Sample A) (m : Rat)
    (hash : K → A → Y) :=
  (1/2 : Rat) * keys.E (fun k => ys.E fun y => (deviation salts m hash k y).abs)

private theorem square (s : Sample A) (f : A → Rat) :
    s.E f * s.E f = s.E (fun x => s.E fun z => f x * f z) := by
  simp only [Sample.mul]
  have eq (x : A) : f x * s.E f = s.E f * f x := Rat.mul_comm _ _
  simp only [eq, Sample.mul]

private theorem exchange (s : Sample A) (t : Sample B) (f : A → B → B → Rat) :
    s.E (fun i => t.E fun x => t.E fun z => f i x z) =
      t.E (fun x => t.E fun z => s.E fun i => f i x z) := by
  rw [s.commute t]
  apply congrArg t.E
  funext x
  exact s.commute t _

private theorem moment (keys : Sample K) (ys : Sample Y) (salts : Sample A) (m : Rat)
    (hash : K → A → Y) (uniform : ∀ y, m * ys.E (hit y) = 1) :
    keys.E (fun k => ys.E fun y => deviation salts m hash k y * deviation salts m hash k y) =
    salts.E (fun x => salts.E fun z => excess keys m hash x z) := by
  simp only [deviation,square]
  simp only [exchange ys salts]
  rw [exchange keys salts]
  apply congrArg salts.E
  funext x
  apply congrArg salts.E
  funext z
  simp only [orthogonal ys m uniform,Sample.add,Sample.mul,Sample.const,excess]

open Classical in
def agree (project : A → Fin 8 → T) (x z : A) : Support :=
  fun i => decide (project x i = project z i)

private def charge (cap : Support → Nat) (project : A → Fin 8 → T) (x z : A) (S : Support) :=
  size (cap S) * hit S (agree project x z)

private theorem pointwise (cap : Support → Nat) (cap0 : cap (fun _ => false) = 0)
    (keys : Sample K) (m : Rat) (hash : K → A → Y)
    (project : A → Fin 8 → T) (x z : A)
    (collision : m * keys.E (fun k => hit (hash k x) (hash k z)) ≤
      size (cap (agree project x z)))
    (ss : List Support) (covers : ∀ S, (∃ i, S i) → S ∈ ss) :
    excess keys m hash x z ≤ total ss (charge cap project x z) := by
  let S := agree project x z
  have nn (l : List Support) : 0 ≤ total l (charge cap project x z) := by
    rw [← Rat.mul_zero (l.length : Rat), ← total_const]
    apply total_le
    intro t _
    unfold charge hit
    split
    · rw [Rat.mul_one]; exact Rat.natCast_nonneg
    · rw [Rat.mul_zero]; exact Rat.le_refl
  unfold excess
  by_cases some : ∃ i, S i
  · have mem := covers S some
    have part (l : List Support) (hl : S ∈ l) : size (cap S) ≤ total l (charge cap project x z) := by
      induction l with
      | nil => contradiction
      | cons t l ih =>
        rw [cons]
        rcases List.mem_cons.mp hl with eq | later
        · subst t
          have val : charge cap project x z S = size (cap S) := by
            unfold charge hit
            rw [ite_eq_left (show S = agree project x z from rfl), Rat.mul_one]
          rw [val]
          have := nn l
          grind only
        · have nonneg := nn [t]
          rw [cons,show total [] (charge cap project x z) = 0 from rfl,Rat.add_zero] at nonneg
          have := ih later
          grind only
    have := part ss mem
    unfold S at *
    grind only
  · have empty : S = fun _ => false := by
      funext i
      cases h : S i with
      | false => rfl
      | true => exact False.elim (some ⟨i,h⟩)
    have ec : size (cap (agree project x z)) = 1 := by
      change size (cap S) = 1
      rw [empty]
      rw [cap0, size, Nat.pow_zero,Rat.natCast_ofNat]
    have := nn ss
    grind only

private def tables {A : Type} (xs : List A) : (k : Nat) → List (Fin k → A)
  | 0 => [Fin.elim0]
  | k+1 => xs.flatMap fun a => (tables xs k).map fun f => Fin.cases a f

private theorem tables_mem {A : Type} (xs : List A) (full : ∀ a, a ∈ xs) (k : Nat)
    (t : Fin k → A) : t ∈ tables xs k := by
  induction k with
  | zero =>
    rw [tables,List.mem_singleton]
    exact funext fun i => Fin.elim0 i
  | succ k ih =>
    rw [tables]
    refine List.mem_flatMap.mpr ⟨t 0,full _,List.mem_map.mpr ⟨fun i => t i.succ,ih _,?_⟩⟩
    funext i
    cases i using Fin.cases <;> rfl

private theorem tables_length {A : Type} (xs : List A) (k : Nat) :
    (tables xs k).length = xs.length^k := by
  induction k with
  | zero => simp [tables]
  | succ k ih =>
    have len (l : List A) :
        (l.flatMap fun a => (tables xs k).map fun f => (Fin.cases a f : Fin (k+1) → A)).length =
          xs.length^k * l.length := by
      induction l with
      | nil => simp
      | cons a l hl =>
        rw [List.flatMap_cons,List.length_append,List.length_map,ih,hl,List.length_cons,
          Nat.mul_succ,Nat.add_comm]
    rw [tables,len,Nat.pow_succ]

private def supports := (tables [false,true] 8).filter fun s => (List.finRange 8).any s

private theorem support_mem (S : Support) : S ∈ supports ↔ ∃ i, S i := by
  rw [supports,List.mem_filter]
  have full : ∀ x : Bool, x ∈ [false,true] := by decide
  simp only [tables_mem _ full, true_and, List.any_eq_true, List.mem_finRange]

private theorem support_count : supports.length = 255 := by decide +kernel

open Classical in
/-- Probability of agreement on S, allowing additional equal slots. -/
def fibre (project : A → Fin 8 → T) (x : A) (S : Support) (z : A) : Rat :=
  if ∀ i, S i → project x i = project z i then 1 else 0

private theorem one_support (cap ent : Support → Nat) (salts : Sample A)
    (project : A → Fin 8 → T) (x : A) (S : Support)
    (bud : 256 * (size 128 * size 128) * size (cap S) ≤ size (ent S))
    (w : Rat) (hw : 0 ≤ w)
    (small : size (ent S) * (w * salts.E (fibre project x S)) ≤ 1) :
    (w * (256 * (size 128 * size 128))) * salts.E (fun z => charge cap project x z S) ≤ 1 := by
  classical
  have comp : salts.E (fun z => hit S (agree project x z)) ≤ salts.E (fibre project x S) := by
    apply Sample.mono
    intro z
    unfold hit fibre
    split
    next eq =>
      rw [ite_eq_left (show ∀ i, S i → project x i = project z i from fun i h =>
        of_decide_eq_true (show decide (project x i = project z i) = true from (congrFun eq i).symm.trans h))]
      exact Rat.le_refl
    next => split <;> grind only
  have nn : 0 ≤ salts.E (fibre project x S) := by
    rw [← salts.const 0]
    apply Sample.mono
    intro z
    unfold fibre
    split <;> grind only
  unfold charge
  rw [Sample.mul, Rat.mul_assoc w, ← Rat.mul_assoc (256 * _)]
  have pos (b) : 0 ≤ size b := Rat.natCast_nonneg
  rw [← Rat.mul_assoc, Rat.mul_comm (size (ent S)) w, Rat.mul_assoc] at small
  apply Rat.le_trans _ small
  apply Rat.mul_le_mul_of_nonneg_left _ hw
  exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left comp
    (Rat.mul_nonneg (Rat.mul_nonneg (by decide) (Rat.mul_nonneg (pos _) (pos _))) (pos _)))
    (Rat.mul_le_mul_of_nonneg_right bud nn)

private theorem tangent (q a : Rat) : 2*q*a.abs ≤ q*q*(a*a) + 1 := by
  have sq (z : Rat) : 0 ≤ z*z := by
    rcases Rat.nonneg_total z with h | h
    · exact Rat.mul_nonneg h h
    · simpa only [Rat.neg_mul,Rat.mul_neg,Rat.neg_neg] using Rat.mul_nonneg h h
  have := sq (q*a.abs-1)
  rcases (Rat.le_total : 0 ≤ a ∨ a ≤ 0) with h | h
  · rw [Rat.abs_of_nonneg h] at *
    grind only
  · rw [Rat.abs_of_nonpos h] at *
    grind only

/-- Weighted LHL for one value of a public disclosure. Multiplying both
the fibre probability and the TV contribution by the likelihood ratio
`w` lets us sum over disclosures without any lower bound on their mass. -/
theorem weighted_hiding_of_budget (w : Rat) (hw : 0 ≤ w) (cap ent : Support → Nat)
    (cap0 : cap (fun _ => false) = 0)
    (bud : ∀ S, (∃ i, S i) → 256 * (size 128 * size 128) * size (cap S) ≤ size (ent S))
    (keys : Sample K) (ys : Sample Y) (salts : Sample A)
    (m : Rat) (hash : K → A → Y) (project : A → Fin 8 → T)
    (uniform : ∀ y, m * ys.E (hit y) = 1)
    (minEntropy : ∀ x S, (∃ i, S i) → size (ent S) * (w * salts.E (fibre project x S)) ≤ 1)
    (collision : ∀ x z, m * keys.E (fun k => hit (hash k x) (hash k z)) ≤
      size (cap (agree project x z))) :
    2 * size 128 * (w * distance keys ys salts m hash) ≤ 255 / 256 + w := by
  let q := size 128
  let B := w * (256 * (q*q))
  have qpos : 0 < q := Rat.natCast_pos.mpr (Nat.pow_pos (by decide))
  have Bnn : 0 ≤ B := Rat.mul_nonneg hw (Rat.mul_nonneg (by decide)
    (Rat.mul_nonneg (Rat.le_of_lt qpos) (Rat.le_of_lt qpos)))
  have row (x : A) : B * salts.E (excess keys m hash x) ≤ 255 := by
    have h := salts.mono fun z => pointwise cap cap0 keys m hash project x z (collision x z)
      supports (fun S => (support_mem S).mpr)
    apply Rat.le_trans (Rat.mul_le_mul_of_nonneg_left h Bnn)
    rw [Sample.sum,← total_mul]
    have costs := total_le supports
      (fun S => B * salts.E (fun z => charge cap project x z S)) (fun _ => 1)
      (fun S mem => one_support cap ent salts project x S (bud S ((support_mem S).mp mem)) w hw
        (minEntropy x S ((support_mem S).mp mem)))
    rw [total_const,support_count,Rat.natCast_ofNat,Rat.mul_one] at costs
    exact costs
  have variance := salts.mono row
  rw [Sample.mul,Sample.const,← moment keys ys salts m hash uniform] at variance
  have t := keys.mono fun k => ys.mono fun y => tangent q (deviation salts m hash k y)
  simp only [Sample.add,Sample.mul,Sample.const] at t
  have tw := Rat.mul_le_mul_of_nonneg_left t hw
  unfold distance
  unfold B at variance
  change 2 * q * _ ≤ _
  grind only

/-- Finite statistical LHL with a public key, for any integer budget. `cap S`
bounds the bits of hash output in the slots `S`, `ent S` the min-entropy of the
projection of the source onto `S`: the source may be any finite sample, with
repetitions for multiplicity, and `minEntropy` asks that no value of a projection
has probability above `2^-(ent S)`. The hypotheses concern the output alphabet,
the source and the key family separately. No computational hypothesis occurs. -/
theorem statistical_hiding_of_budget (cap ent : Support → Nat)
    (cap0 : cap (fun _ => false) = 0)
    (bud : ∀ S, (∃ i, S i) → 256 * (size 128 * size 128) * size (cap S) ≤ size (ent S))
    (keys : Sample K) (ys : Sample Y) (salts : Sample A)
    (m : Rat) (hash : K → A → Y) (project : A → Fin 8 → T)
    (uniform : ∀ y, m * ys.E (hit y) = 1)
    (minEntropy : ∀ x S, (∃ i, S i) → size (ent S) * salts.E (fibre project x S) ≤ 1)
    (collision : ∀ x z, m * keys.E (fun k => hit (hash k x) (hash k z)) ≤
      size (cap (agree project x z))) :
    distance keys ys salts m hash < 1 / size 128 := by
  have h := weighted_hiding_of_budget 1 (by decide) cap ent cap0 bud keys ys salts m hash
    project uniform (fun x S hn => by rw [Rat.one_mul]; exact minEntropy x S hn) collision
  have pos : 0 < size 128 := Rat.natCast_pos.mpr (Nat.pow_pos (by decide))
  apply Rat.lt_of_mul_lt_mul_right _ (Rat.le_of_lt pos)
  rw [Rat.div_mul_cancel (Rat.ne_of_gt pos)]
  grind only

/-- The budget of a profile: `capacity P` against `entropy P`. -/
theorem statistical_hiding (keys : Sample K) (ys : Sample Y) (salts : Sample A)
    (m : Rat) (hash : K → A → Y) (project : A → Fin 8 → T)
    (uniform : ∀ y, m * ys.E (hit y) = 1)
    (minEntropy : ∀ x S, (∃ i, S i) → size (entropy P S) * salts.E (fibre project x S) ≤ 1)
    (collision : ∀ x z, m * keys.E (fun k => hit (hash k x) (hash k z)) ≤
      size (capacity P (agree project x z))) :
    distance keys ys salts m hash < 1 / size 128 :=
  statistical_hiding_of_budget (capacity P) (entropy P) (by cases P <;> decide) (budget P)
    keys ys salts m hash project uniform minEntropy collision

end

/-! ### Projection entropy from the PM60 CRT -/

private theorem degree_add {d : Nat} {f g : F → F} (a : Degree d f) (b : Degree d g) :
    Degree d (fun x => f x + g x) := by
  have eq : (fun x => f x + g x) = (fun x => f x - (0 - g x)) := by
    funext x
    grind only
  rw [eq]
  exact degree_sub a (degree_sub (degree_const d 0) b)

private theorem power_degree (d n : Nat) (h : n ≤ d) : Degree d (fun x : F => x^n) := by
  induction n generalizing d with
  | zero => simp only [Semiring.pow_zero]; exact degree_const _ _
  | succ n ih =>
    cases d with
    | zero => omega
    | succ d =>
      have eq : (fun x : F => x^(n+1)) = (fun x : F => (x-0)*x^n) := by
        funext x
        rw [Semiring.pow_succ]
        grind only
      rw [eq]
      exact degree_linear (ih d (by omega)) _

private theorem short_degree (a b : Nat → F) (d n : Nat)
    (high : ∀ i, d < i → i < n → a i = b i) :
    Degree d (fun x : F => sumFq P60 n (fun i => x^i * a i) -
      sumFq P60 n (fun i => x^i * b i)) := by
  induction n with
  | zero =>
    change Degree d (fun _ : F => (0:F)-0)
    exact degree_const _ _
  | succ n ih =>
    let lower := fun x : F => sumFq P60 n (fun i => x^i * a i) -
      sumFq P60 n (fun i => x^i * b i)
    have deg : Degree d lower := ih fun i hi hn => high i hi (by omega)
    have eq : (fun x : F => sumFq P60 (n+1) (fun i => x^i * a i) -
        sumFq P60 (n+1) (fun i => x^i * b i)) =
        fun x => lower x + (a n - b n)*x^n := by
      funext x
      rw [sumFq,sumFq]
      unfold lower
      grind only
    rw [eq]
    apply degree_add deg
    by_cases h : n ≤ d
    · exact degree_scale (power_degree d n h) _
    · have e : (fun x : F => (a n - b n)*x^n) = fun _ => 0 := by
        funext x
        rw [high n (by omega) (by omega)]
        grind only
      rw [e]
      exact degree_const _ _

/-- Fix coefficients from position 8s onwards. The remaining 8s are
determined by the s selected slot values. -/
theorem projection_injective (S : Support) (hn : ∃ i, S i)
    (a b : Rq P60 64) (high : ∀ i : Fin 64, 8 * slots S ≤ i.val → a i = b i)
    (agreeS : ∀ j, S j → rqToSlots P60 8 ZETA16 a j = rqToSlots P60 8 ZETA16 b j) :
    a = b := by
  letI : InvertibleField F := ⟨invFq P60, fun x h =>
    (invFq_spec P60 (by decide) (by decide) lucas60.2 x h).1, by decide⟩
  let indices := (List.finRange 8).filter S
  have nd : (indices.map root).Nodup := by
    have distinct : ∀ i j, i ≠ j → root i ≠ root j := by decide +kernel
    exact List.pairwise_map.mpr (((List.nodup_finRange 8).sublist List.filter_sublist).imp
      (fun {i j} h => distinct i j h))
  have positive : 0 < slots S := (stat_lhl_v4_all_255_slot_characters_bound S hn).2.2.1
  have allSlots : rqToSlots P60 8 ZETA16 a = rqToSlots P60 8 ZETA16 b := by
    funext j r
    let idx := fun i : Nat => (⟨(i%8)*8+r.val,by have := Nat.mod_lt i (by decide : 0 < 8); omega⟩ : Fin 64)
    let f := fun x : F => sumFq P60 8 (fun i => x^i * a (idx i)) -
      sumFq P60 8 (fun i => x^i * b (idx i))
    have hf : Degree (slots S - 1) f := short_degree _ _ _ _ (by
      intro i hi hi'
      apply high
      simp only [idx,Nat.mod_eq_of_lt hi']
      omega)
    have zeros : ∀ y ∈ indices.map root, f y = 0 := by
      intro y hy
      obtain ⟨t,ht,rfl⟩ := List.mem_map.mp hy
      change rqToSlots P60 8 ZETA16 a t r - rqToSlots P60 8 ZETA16 b t r = 0
      rw [agreeS t (List.mem_filter.mp ht).2]
      grind only
    have z : f (root j) = 0 := by
      apply Classical.byContradiction
      intro nz
      have small := roots_le hf _ nd zeros ⟨root j,nz⟩
      rw [List.length_map] at small
      change slots S ≤ slots S - 1 at small
      omega
    change rqToSlots P60 8 ZETA16 a j r - rqToSlots P60 8 ZETA16 b j r = 0 at z
    grind only
  have back := (p60_eight_slot_splitting 3).1
  exact (back a).symm.trans ((congrArg (slotsToRq P60 8 ZETA16) allSlots).trans (back b))

abbrev Digit := Fin (2^18)
abbrev Salt := Fin P.rings → Fin 64 → Digit

def center (a : Digit) : F := ⟨a.val,by have := a.isLt; unfold P60; omega⟩ - (131072 : F)

theorem center_inj {a b : Digit} (eq : center a = center b) : a = b := by
  have eq' : (⟨a.val, by have := a.isLt; unfold P60; omega⟩ : F) =
      ⟨b.val,by have := b.isLt; unfold P60; omega⟩ := by
    unfold center at eq
    grind only
  exact Fin.ext (congrArg (fun x : F => x.val) eq')

/-! ### Mask limbs: four short digits with an exactly uniform sum

`crates/spliff-prover/src/terminal.rs::uniform_groups` draws a residue `v` uniform
on `[0, P60)` (60 random bits, rejected when at least `P60`) and writes its four
radix-`2^15` digits into a group of four limbs. A tie row reads the group with the
weights `DIGITS = [1, 2^15, 2^30, 2^45]`
(`crates/spliff-verify/src/sumcheck.rs::masked_row`), and so does
`crates/spliff-prover/src/sumcheck.rs::pad`. -/

section Limbs

open Fin.NatCast

/-- A group of four, by its entries. -/
def quad {α : Type} (a b c d : α) (l : Fin 4) : α :=
  match l.val with
  | 0 => a
  | 1 => b
  | 2 => c
  | _ => d

theorem quad_ext {α : Type} (f g : Fin 4 → α) (h0 : f 0 = g 0) (h1 : f 1 = g 1)
    (h2 : f 2 = g 2) (h3 : f 3 = g 3) : f = g := by
  funext l
  match l with
  | ⟨0,_⟩ => exact h0
  | ⟨1,_⟩ => exact h1
  | ⟨2,_⟩ => exact h2
  | ⟨3,_⟩ => exact h3
  | ⟨n+4,h⟩ => omega

/-- High three bits and low fifteen bits of an 18-bit digit. -/
def high (a : Digit) : Nat := a.val / 32768
def low (a : Digit) : Nat := a.val % 32768

theorem high_lt (a : Digit) : high a < 8 := by
  have := a.isLt
  unfold high
  omega

/-- The residue held in the low bits of a group. -/
def lowResidue (g : Fin 4 → Digit) : Nat :=
  low (g 0) + 32768 * low (g 1) + 1073741824 * low (g 2) + 35184372088832 * low (g 3)

/-- The twelve high bits of a group, with the weights of their limbs. -/
def highPart (g : Fin 4 → Digit) : Nat :=
  high (g 0) + 32768 * high (g 1) + 1073741824 * high (g 2) + 35184372088832 * high (g 3)

/-- Value of a group in the field, `Σ_l 2^(15 l) · limb_l` with centered limbs. -/
def limbSum (g : Fin 4 → Digit) : F :=
  center (g 0) + 32768 * center (g 1) + 1073741824 * center (g 2) +
    35184372088832 * center (g 3)

/-- Translation of a group sum by its high bits and by the centering. -/
def highShift (h : Nat) : F := 32768 * (h : F) - 131072 * 35185445863425

theorem natCast_val (v : F) : ((v.val : Nat) : F) = v := by
  apply Fin.ext
  rw [Fin.val_natCast]
  exact Nat.mod_eq_of_lt v.isLt

theorem natCast_inj {a b : Nat} (ha : a < P60) (hb : b < P60) (e : (a : F) = (b : F)) :
    a = b := by
  have h := congrArg Fin.val e
  rw [Fin.val_natCast, Fin.val_natCast, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at h
  exact h

private theorem center_split (a : Digit) :
    center a = 32768 * ((high a : Nat) : F) + ((low a : Nat) : F) - 131072 := by
  have c : center a = ((a.val : Nat) : F) - 131072 := by
    unfold center
    congr 1
    apply Fin.ext
    rw [Fin.val_natCast]
    exact (Nat.mod_eq_of_lt (by have := a.isLt; unfold P60; omega)).symm
  have e : a.val = 32768 * high a + low a := (Nat.div_add_mod a.val 32768).symm
  have s : ((a.val : Nat) : F) = 32768 * ((high a : Nat) : F) + ((low a : Nat) : F) := by
    rw [e]
    grind only
  rw [c, s]

private theorem limb_ring_identity {R : Type} [CommRing R] (l0 l1 l2 l3 h0 h1 h2 h3 : R) :
    (32768 * h0 + l0 - 131072) + 32768 * (32768 * h1 + l1 - 131072) +
      1073741824 * (32768 * h2 + l2 - 131072) + 35184372088832 * (32768 * h3 + l3 - 131072) =
    (l0 + 32768 * l1 + 1073741824 * l2 + 35184372088832 * l3) +
      (32768 * (h0 + 32768 * h1 + 1073741824 * h2 + 35184372088832 * h3) -
        131072 * 35185445863425) := by
  grind only

/-- A group sum is its low residue plus a term that depends on the high bits only. -/
theorem limbSum_eq (g : Fin 4 → Digit) :
    limbSum g = ((lowResidue g : Nat) : F) + highShift (highPart g) := by
  have s₁ : ((lowResidue g : Nat) : F) = ((low (g 0) : Nat) : F) +
      32768 * ((low (g 1) : Nat) : F) + 1073741824 * ((low (g 2) : Nat) : F) +
      35184372088832 * ((low (g 3) : Nat) : F) := by
    unfold lowResidue
    grind only
  have s₂ : ((highPart g : Nat) : F) = ((high (g 0) : Nat) : F) +
      32768 * ((high (g 1) : Nat) : F) + 1073741824 * ((high (g 2) : Nat) : F) +
      35184372088832 * ((high (g 3) : Nat) : F) := by
    unfold highPart
    grind only
  unfold limbSum highShift
  rw [center_split, center_split, center_split, center_split, s₁, s₂]
  exact limb_ring_identity _ _ _ _ _ _ _ _

/-- A limb with high bits `h` and the low fifteen bits of `n`. -/
def mkLimb (h : Fin 8) (n : Nat) : Digit :=
  ⟨h.val * 32768 + n % 32768, by
    have := h.isLt
    have := Nat.mod_lt n (show 0 < 32768 by decide)
    omega⟩

theorem high_mkLimb (h : Fin 8) (n : Nat) : high (mkLimb h n) = h.val := by
  have := h.isLt
  change (h.val * 32768 + n % 32768) / 32768 = h.val
  omega

theorem low_mkLimb (h : Fin 8) (n : Nat) : low (mkLimb h n) = n % 32768 := by
  change (h.val * 32768 + n % 32768) % 32768 = n % 32768
  omega

/-- Statistical tags (`blind`, `|old, digit| (old & !32767) | digit`): limb `l`
keeps its three high bits `hi l` and takes the `l`-th radix-`2^15` digit of the
residue `v` in its low fifteen bits. -/
def statLimbs (v : Nat) (hi : Fin 4 → Fin 8) : Fin 4 → Digit :=
  quad (mkLimb (hi 0) v) (mkLimb (hi 1) (v / 32768)) (mkLimb (hi 2) (v / 1073741824))
    (mkLimb (hi 3) (v / 35184372088832))

theorem lowResidue_statLimbs (v : Nat) (hv : v < 2^60) (hi : Fin 4 → Fin 8) :
    lowResidue (statLimbs v hi) = v := by
  change low (mkLimb (hi 0) v) + 32768 * low (mkLimb (hi 1) (v / 32768)) +
    1073741824 * low (mkLimb (hi 2) (v / 1073741824)) +
    35184372088832 * low (mkLimb (hi 3) (v / 35184372088832)) = v
  rw [low_mkLimb, low_mkLimb, low_mkLimb, low_mkLimb]
  omega

theorem highPart_statLimbs (v : Nat) (hi : Fin 4 → Fin 8) :
    highPart (statLimbs v hi) = (hi 0).val + 32768 * (hi 1).val +
      1073741824 * (hi 2).val + 35184372088832 * (hi 3).val := by
  change high (mkLimb (hi 0) v) + 32768 * high (mkLimb (hi 1) (v / 32768)) +
    1073741824 * high (mkLimb (hi 2) (v / 1073741824)) +
    35184372088832 * high (mkLimb (hi 3) (v / 35184372088832)) = _
  rw [high_mkLimb, high_mkLimb, high_mkLimb, high_mkLimb]

/-- The limbs determine the residue and the high bits. -/
theorem statLimbs_injective (v v' : Nat) (hv : v < 2^60) (hv' : v' < 2^60)
    (hi hi' : Fin 4 → Fin 8) (e : statLimbs v hi = statLimbs v' hi') : v = v' ∧ hi = hi' := by
  have r := congrArg lowResidue e
  rw [lowResidue_statLimbs v hv, lowResidue_statLimbs v' hv'] at r
  have h (l : Fin 4) : high (statLimbs v hi l) = high (statLimbs v' hi' l) := by rw [e]
  have h0 : high (mkLimb (hi 0) v) = high (mkLimb (hi' 0) v') := h 0
  have h1 : high (mkLimb (hi 1) (v / 32768)) = high (mkLimb (hi' 1) (v' / 32768)) := h 1
  have h2 : high (mkLimb (hi 2) (v / 1073741824)) =
      high (mkLimb (hi' 2) (v' / 1073741824)) := h 2
  have h3 : high (mkLimb (hi 3) (v / 35184372088832)) =
      high (mkLimb (hi' 3) (v' / 35184372088832)) := h 3
  rw [high_mkLimb, high_mkLimb] at h0 h1 h2 h3
  exact ⟨r, quad_ext hi hi' (Fin.ext h0) (Fin.ext h1) (Fin.ext h2) (Fin.ext h3)⟩

/-- Every group whose low residue is below `P60` is written by `uniform_groups`:
it is `statLimbs` of its own residue and high bits. -/
theorem statLimbs_surjective (g : Fin 4 → Digit) :
    statLimbs (lowResidue g) (fun l => ⟨high (g l), high_lt (g l)⟩) = g := by
  have b0 := Nat.mod_lt (g 0).val (show 0 < 32768 by decide)
  have b1 := Nat.mod_lt (g 1).val (show 0 < 32768 by decide)
  have b2 := Nat.mod_lt (g 2).val (show 0 < 32768 by decide)
  have b3 := Nat.mod_lt (g 3).val (show 0 < 32768 by decide)
  apply quad_ext <;> apply Fin.ext
  · change high (g 0) * 32768 + lowResidue g % 32768 = (g 0).val
    unfold lowResidue high low; omega
  · change high (g 1) * 32768 + lowResidue g / 32768 % 32768 = (g 1).val
    unfold lowResidue high low; omega
  · change high (g 2) * 32768 + lowResidue g / 1073741824 % 32768 = (g 2).val
    unfold lowResidue high low; omega
  · change high (g 3) * 32768 + lowResidue g / 35184372088832 % 32768 = (g 3).val
    unfold lowResidue high low; omega

/-- **Exactly uniform mask sums, statistical tags.** For every choice of the twelve
high bits, the group sum is the residue translated by a constant, so the map from
the residue `v ∈ [0, P60)` to the sum is a bijection of the field: a uniform `v`
gives an exactly uniform sum, independent of the high bits. -/
theorem stat_limb_sum_exactly_uniform (hi : Fin 4 → Fin 8) :
    (∀ v : F, limbSum (statLimbs v.val hi) =
      v + highShift ((hi 0).val + 32768 * (hi 1).val + 1073741824 * (hi 2).val +
        35184372088832 * (hi 3).val)) ∧
    OnePreimage (fun v : F => limbSum (statLimbs v.val hi)) := by
  have sum (v : F) : limbSum (statLimbs v.val hi) =
      v + highShift ((hi 0).val + 32768 * (hi 1).val + 1073741824 * (hi 2).val +
        35184372088832 * (hi 3).val) := by
    rw [limbSum_eq, lowResidue_statLimbs v.val (by have := v.isLt; unfold P60 at this; omega),
      highPart_statLimbs, natCast_val]
  refine ⟨sum, fun y => ⟨y - highShift ((hi 0).val + 32768 * (hi 1).val +
    1073741824 * (hi 2).val + 35184372088832 * (hi 3).val), ?_, fun z hz => ?_⟩⟩
  · change limbSum (statLimbs _ hi) = y
    rw [sum]
    grind only
  · have e : limbSum (statLimbs z.val hi) = y := hz
    rw [sum] at e
    grind only

/-- The four radix-`2^15` digits of `v`, and the value of a digit tuple. -/
def digits15 (v : Nat) : Fin 4 → Fin 32768 :=
  quad ⟨v % 32768, Nat.mod_lt _ (by decide)⟩ ⟨v / 32768 % 32768, Nat.mod_lt _ (by decide)⟩
    ⟨v / 1073741824 % 32768, Nat.mod_lt _ (by decide)⟩
    ⟨v / 35184372088832 % 32768, Nat.mod_lt _ (by decide)⟩

def value15 (d : Fin 4 → Fin 32768) : Nat :=
  (d 0).val + 32768 * (d 1).val + 1073741824 * (d 2).val + 35184372088832 * (d 3).val

/-- Radix-`2^15` digits are a bijection between `[0, 2^60)` and digit tuples, hence
between `[0, P60)` and the tuples of value below `P60`. -/
theorem digits15_bijection :
    (∀ v, v < 2^60 → value15 (digits15 v) = v) ∧
    (∀ d, value15 d < 2^60 ∧ digits15 (value15 d) = d) := by
  refine ⟨fun v hv => ?_, fun d => ?_⟩
  · change v % 32768 + 32768 * (v / 32768 % 32768) + 1073741824 * (v / 1073741824 % 32768) +
      35184372088832 * (v / 35184372088832 % 32768) = v
    omega
  · have b0 := (d 0).isLt
    have b1 := (d 1).isLt
    have b2 := (d 2).isLt
    have b3 := (d 3).isLt
    refine ⟨by unfold value15; omega, ?_⟩
    apply quad_ext <;> apply Fin.ext
    · change value15 d % 32768 = (d 0).val
      unfold value15; omega
    · change value15 d / 32768 % 32768 = (d 1).val
      unfold value15; omega
    · change value15 d / 1073741824 % 32768 = (d 2).val
      unfold value15; omega
    · change value15 d / 35184372088832 % 32768 = (d 3).val
      unfold value15; omega

/-- `CompactZk` and `ZeroAbortZk` (`blind`, `|_, digit| digit - 16384`): limb `l`
is the `l`-th radix-`2^15` digit of the residue `v`, minus `16384`. -/
def compactSum (v : Nat) : F :=
  (((digits15 v 0).val : Nat) : F) - 16384 +
    32768 * ((((digits15 v 1).val : Nat) : F) - 16384) +
    1073741824 * ((((digits15 v 2).val : Nat) : F) - 16384) +
    35184372088832 * ((((digits15 v 3).val : Nat) : F) - 16384)

/-- **Exactly uniform mask sums, `CompactZk` and `ZeroAbortZk`.** The group sum is
the residue minus the constant `16384 · (2^60 - 1)/(2^15 - 1) = 16384 · 35185445863425`,
so a uniform residue `v ∈ [0, P60)` gives an exactly uniform sum. -/
theorem compact_limb_sum_exactly_uniform :
    (∀ v : F, compactSum v.val = v - 16384 * 35185445863425) ∧
    OnePreimage (fun v : F => compactSum v.val) := by
  have sum (v : F) : compactSum v.val = v - 16384 * 35185445863425 := by
    have e : v.val % 32768 + 32768 * (v.val / 32768 % 32768) +
        1073741824 * (v.val / 1073741824 % 32768) +
        35184372088832 * (v.val / 35184372088832 % 32768) = v.val := by
      have := v.isLt
      unfold P60 at this
      omega
    have c : ((v.val % 32768 + 32768 * (v.val / 32768 % 32768) +
        1073741824 * (v.val / 1073741824 % 32768) +
        35184372088832 * (v.val / 35184372088832 % 32768) : Nat) : F) = v := by
      rw [e]
      exact natCast_val v
    have s : ((v.val % 32768 + 32768 * (v.val / 32768 % 32768) +
        1073741824 * (v.val / 1073741824 % 32768) +
        35184372088832 * (v.val / 35184372088832 % 32768) : Nat) : F) =
        ((v.val % 32768 : Nat) : F) + 32768 * ((v.val / 32768 % 32768 : Nat) : F) +
        1073741824 * ((v.val / 1073741824 % 32768 : Nat) : F) +
        35184372088832 * ((v.val / 35184372088832 % 32768 : Nat) : F) := by
      grind only
    have hv := c.symm.trans s
    change ((v.val % 32768 : Nat) : F) - 16384 +
      32768 * (((v.val / 32768 % 32768 : Nat) : F) - 16384) +
      1073741824 * (((v.val / 1073741824 % 32768 : Nat) : F) - 16384) +
      35184372088832 * (((v.val / 35184372088832 % 32768 : Nat) : F) - 16384) = _
    generalize ((v.val % 32768 : Nat) : F) = d0 at hv ⊢
    generalize ((v.val / 32768 % 32768 : Nat) : F) = d1 at hv ⊢
    generalize ((v.val / 1073741824 % 32768 : Nat) : F) = d2 at hv ⊢
    generalize ((v.val / 35184372088832 % 32768 : Nat) : F) = d3 at hv ⊢
    grind only
  refine ⟨sum, fun y => ⟨y + 16384 * 35185445863425, ?_, fun z hz => ?_⟩⟩
  · change compactSum _ = y
    rw [sum]
    grind only
  · have e : compactSum z.val = y := hz
    rw [sum] at e
    grind only

/-- The pinned constant coefficient: four limbs of value zero sum to zero. -/
theorem limbSum_pinned : limbSum (fun _ => (⟨131072, by decide⟩ : Digit)) = 0 := by
  decide +kernel

/-- A group is determined by its high bits, its sum, and a low residue below `P60`. -/
theorem tied_group_unique (g h : Fin 4 → Digit) (hi : ∀ l, high (g l) = high (h l))
    (rg : lowResidue g < P60) (rh : lowResidue h < P60) (sum : limbSum g = limbSum h) :
    g = h := by
  have hp : highPart g = highPart h := by
    unfold highPart
    rw [hi 0, hi 1, hi 2, hi 3]
  rw [limbSum_eq, limbSum_eq, hp] at sum
  have c : ((lowResidue g : Nat) : F) = ((lowResidue h : Nat) : F) := by grind only
  have e := natCast_inj rg rh c
  have g0 := Nat.mod_lt (g 0).val (show 0 < 32768 by decide)
  have g1 := Nat.mod_lt (g 1).val (show 0 < 32768 by decide)
  have g2 := Nat.mod_lt (g 2).val (show 0 < 32768 by decide)
  have g3 := Nat.mod_lt (g 3).val (show 0 < 32768 by decide)
  have k0 := Nat.mod_lt (h 0).val (show 0 < 32768 by decide)
  have k1 := Nat.mod_lt (h 1).val (show 0 < 32768 by decide)
  have k2 := Nat.mod_lt (h 2).val (show 0 < 32768 by decide)
  have k3 := Nat.mod_lt (h 3).val (show 0 < 32768 by decide)
  have i0 := hi 0
  have i1 := hi 1
  have i2 := hi 2
  have i3 := hi 3
  unfold lowResidue low at e
  unfold high at i0 i1 i2 i3
  apply quad_ext <;> apply Fin.ext <;> omega

end Limbs

def projectSalt (a : Salt P) (j : Fin 8) (r : Fin P.rings) :=
  rqToSlots P60 8 ZETA16 (fun i => center (a r i)) j

def highDigits (S : Support) (a : Salt P) (r : Fin P.rings) (i : Fin (64-8*slots S)) :=
  a r ⟨i.val+8*slots S,by omega⟩

private theorem high_inj (S : Support) (hn : ∃ i, S i) (a b : Salt P)
    (slot : ∀ j, S j → projectSalt P a j = projectSalt P b j)
    (eq : highDigits P S a = highDigits P S b) : a = b := by
  funext r i
  have e := projection_injective S hn (fun k => center (a r k)) (fun k => center (b r k))
    (fun k hk => by
      let pos : Fin (64-8*slots S) := ⟨k.val-8*slots S,by omega⟩
      have h := congrFun (congrFun eq r) pos
      simp only [highDigits,pos,Nat.sub_add_cancel hk,Fin.eta] at h
      rw [h])
    (fun j hj => congrFun (slot j hj) r)
  exact center_inj (congrFun e i)

/-- A fibre is bounded by the number of possible high digit tables if
the projected slots and the table together determine the entire sample.
The table dimensions refer to source digits, even when several digits
are packed into one ring coefficient before projection. -/
theorem fibre_entropy {α β : Type} {m n d : Nat} (salts : Sample α)
    (nd : salts.data.Nodup) (project : α → Fin 8 → β) (x : α) (S : Support)
    (code : α → Fin m → Fin n → Fin (2^d))
    (inj : ∀ a b, (∀ j, S j → project a j = project b j) → code a = code b → a = b)
    (bits : Nat) (large : 2^(bits + d*n*m) ≤ salts.data.length) :
    size bits * salts.E (fibre project x S) ≤ 1 := by
  classical
  let inClass := fun z => decide (∀ i, S i → project x i = project z i)
  let group := salts.data.filter inClass
  let values := tables (tables (List.finRange (2^d)) n) m
  have distinct : (group.map code).Nodup := by
    apply List.pairwise_map.mpr
    have aux (l : List α) (nd' : l.Nodup) (ok : ∀ a ∈ l, ∀ j, S j → project x j = project a j) :
        l.Pairwise (fun a b => code a ≠ code b) := by
      induction l with
      | nil => exact List.Pairwise.nil
      | cons a l ih =>
        have h := List.nodup_cons.mp nd'
        apply List.pairwise_cons.mpr
        refine ⟨fun b hb eq => ?_,ih h.2 (fun b hb => ok b (.tail _ hb))⟩
        exact h.1 ((inj a b (fun j hj =>
          (ok a List.mem_cons_self j hj).symm.trans (ok b (.tail _ hb) j hj)) eq).symm ▸ hb)
    exact aux group (nd.sublist List.filter_sublist) fun a ha =>
      of_decide_eq_true (List.mem_filter.mp ha).2
  have bound := distinct.length_le_of_subset (l₂ := values)
    (fun a _ => tables_mem _ (tables_mem _ List.mem_finRange _) m a)
  unfold values at bound
  rw [List.length_map,tables_length,tables_length,List.length_finRange,
    ← Nat.pow_mul, ← Nat.pow_mul] at bound
  have count (l : List α) :
      (l.map (fibre project x S)).sum = ((l.filter inClass).length : Rat) := by
    induction l with
    | nil => rfl
    | cons z l ih =>
      rw [List.map_cons,List.sum_cons,ih]
      by_cases e : ∀ i, S i → project x i = project z i
      · have h : inClass z = true := decide_eq_true e
        rw [List.filter_cons_of_pos h,List.length_cons,Rat.natCast_add,Rat.natCast_ofNat,
          fibre,ite_eq_left e,Rat.add_comm]
      · have h : ¬ inClass z = true := fun he => e (of_decide_eq_true he)
        rw [List.filter_cons_of_neg h,fibre,ite_eq_right e,Rat.zero_add]
  have card : 2^bits * (salts.data.filter inClass).length ≤ salts.data.length := by
    apply Nat.le_trans (Nat.mul_le_mul_left _ bound)
    rw [← Nat.pow_add, ← Nat.mul_assoc]
    exact large
  have rate := Rat.natCast_le_natCast.mpr card
  rw [Rat.natCast_mul] at rate
  change size bits * ((salts.data.length : Rat)⁻¹ *
    (salts.data.map (fibre project x S)).sum) ≤ 1
  rw [count, size]
  have pos := Rat.natCast_pos.mpr salts.pos
  have h := Rat.mul_le_mul_of_nonneg_right rate (Rat.le_of_lt (Rat.inv_pos.mpr pos))
  rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)] at h
  grind only

/-- The projection min-entropy bound follows by counting high digits.
The full 88-ring box gives 12672s bits. Each fixed mask digit
costs at most 18 bits. -/
theorem projection_entropy (salts : Sample (Salt P)) (nd : salts.data.Nodup)
    (fixed : Nat) (hf : fixed ≤ 12) (large : 2^((P.rings*64-fixed)*18) ≤ salts.data.length)
    (x : Salt P) (S : Support) (hn : ∃ i, S i) :
    size (slots S * 8 * P.rings * 18 - fixed*18) * salts.E (fibre (projectSalt P) x S) ≤ 1 := by
  refine fibre_entropy salts nd (projectSalt P) x S (highDigits P S) (high_inj P S hn) _ ?_
  have e : slots S * 8 * P.rings * 18 - fixed*18 + 18 * (64 - 8*slots S) * P.rings =
      (P.rings*64-fixed)*18 := by
    have bounds := stat_lhl_v4_all_255_slot_characters_bound S hn
    dsimp only at bounds
    unfold slots
    cases P <;> simp only [Profile.rings] <;> omega
  rw [e]
  exact large

/-! ### Salt entropy given the ties

The three tie rings are leakage on the salt. Tie `t` publishes, at each non-constant
coefficient `i`, the sum of the four limbs that rings `4t .. 4t+3` hold at `i`, plus a
function of the witness and the pad rings
(`crates/spliff-verify/src/sumcheck.rs::masked_row`, `MASK_RINGS`, `LIMBS`). Given
those sums the salt is uniform on the salts consistent with them: in each tied group
only the twelve high bits remain free. -/

theorem mask_rings_le : 4 * P.ties ≤ P.rings := by cases P <;> decide

/-- The four limbs of tie `t` at coefficient `i`. -/
def tieGroup (a : Salt P) (t : Fin P.ties) (i : Fin 64) (l : Fin 4) : Digit :=
  a ⟨4 * t.val + l.val, by
    have := mask_rings_le P
    have := t.isLt
    have := l.isLt
    omega⟩ i

/-- The salt is consistent with the mask values `τ`: at every non-constant
coefficient each tie group is one that `uniform_groups` writes (low residue below
`P60`) and its sum is the given field element. -/
def Tied (τ : Fin P.ties → Fin 64 → F) (a : Salt P) : Prop :=
  ∀ (t : Fin P.ties) (i : Fin 64), i.val ≠ 0 →
    lowResidue (tieGroup P a t i) < P60 ∧ limbSum (tieGroup P a t i) = τ t i

/-- The twelve high bits of a group as one symbol. -/
def high12 (g : Fin 4 → Digit) : Fin (2^12) :=
  ⟨high (g 0) + 8 * high (g 1) + 64 * high (g 2) + 512 * high (g 3), by
    have := high_lt (g 0)
    have := high_lt (g 1)
    have := high_lt (g 2)
    have := high_lt (g 3)
    omega⟩

private theorem high12_inj (g h : Fin 4 → Digit) (e : high12 g = high12 h) (l : Fin 4) :
    high (g l) = high (h l) := by
  have v : high (g 0) + 8 * high (g 1) + 64 * high (g 2) + 512 * high (g 3) =
      high (h 0) + 8 * high (h 1) + 64 * high (h 2) + 512 * high (h 3) := congrArg Fin.val e
  have := high_lt (g 0)
  have := high_lt (g 1)
  have := high_lt (g 2)
  have := high_lt (g 3)
  have := high_lt (h 0)
  have := high_lt (h 1)
  have := high_lt (h 2)
  have := high_lt (h 3)
  match l with
  | ⟨0,_⟩ => change high (g 0) = high (h 0); omega
  | ⟨1,_⟩ => change high (g 1) = high (h 1); omega
  | ⟨2,_⟩ => change high (g 2) = high (h 2); omega
  | ⟨3,_⟩ => change high (g 3) = high (h 3); omega
  | ⟨n+4,hl⟩ => omega

/-- What remains free above the first `8 s` coefficients once the ties are fixed:
twelve bits per tied group, and every digit of the other rings. -/
def maskCode (S : Support) (a : Salt P) (t : Fin P.ties) (i : Fin (64-8*slots S)) :
    Fin (2^12) :=
  high12 (tieGroup P a t ⟨i.val+8*slots S,by omega⟩)

def restCode (S : Support) (a : Salt P) (r : Fin (P.rings - 4*P.ties))
    (i : Fin (64-8*slots S)) : Digit :=
  a ⟨4*P.ties + r.val,by have := r.isLt; omega⟩ ⟨i.val+8*slots S,by omega⟩

private theorem tied_high (S : Support) (hn : ∃ i, S i) (τ : Fin P.ties → Fin 64 → F)
    (a b : Salt P) (ta : Tied P τ a) (tb : Tied P τ b)
    (em : maskCode P S a = maskCode P S b) (er : restCode P S a = restCode P S b) :
    highDigits P S a = highDigits P S b := by
  have positive : 0 < slots S := (stat_lhl_v4_all_255_slot_characters_bound S hn).2.2.1
  have le := mask_rings_le P
  funext r i
  change a r ⟨i.val+8*slots S,by omega⟩ = b r ⟨i.val+8*slots S,by omega⟩
  by_cases hr : r.val < 4 * P.ties
  · have ht : r.val / 4 < P.ties := by omega
    have nz : (⟨i.val+8*slots S,by omega⟩ : Fin 64).val ≠ 0 := by
      change i.val + 8*slots S ≠ 0
      omega
    have ha := ta ⟨r.val / 4,ht⟩ ⟨i.val+8*slots S,by omega⟩ nz
    have hb := tb ⟨r.val / 4,ht⟩ ⟨i.val+8*slots S,by omega⟩ nz
    have code : high12 (tieGroup P a ⟨r.val / 4,ht⟩ ⟨i.val+8*slots S,by omega⟩) =
        high12 (tieGroup P b ⟨r.val / 4,ht⟩ ⟨i.val+8*slots S,by omega⟩) :=
      congrFun (congrFun em ⟨r.val / 4,ht⟩) i
    have geq := tied_group_unique _ _ (high12_inj _ _ code) ha.1 hb.1 (ha.2.trans hb.2.symm)
    have hr' : r = ⟨4 * (r.val / 4) + r.val % 4,by omega⟩ :=
      Fin.ext (by change r.val = 4 * (r.val / 4) + r.val % 4; omega)
    rw [hr']
    exact congrFun geq ⟨r.val % 4,by omega⟩
  · have hr' : r = ⟨4 * P.ties + (r.val - 4 * P.ties),by have := r.isLt; omega⟩ :=
      Fin.ext (by change r.val = 4 * P.ties + (r.val - 4 * P.ties); omega)
    rw [hr']
    exact congrFun (congrFun er ⟨r.val - 4 * P.ties,by have := r.isLt; omega⟩) i

private def pairs {α β : Type} (xs : List α) (ys : List β) : List (α × β) :=
  xs.flatMap fun a => ys.map fun b => (a,b)

private theorem pairs_mem {α β : Type} (xs : List α) (ys : List β) (a : α) (b : β)
    (ha : a ∈ xs) (hb : b ∈ ys) : (a,b) ∈ pairs xs ys :=
  List.mem_flatMap.mpr ⟨a,ha,List.mem_map.mpr ⟨b,hb,rfl⟩⟩

private theorem pairs_length {α β : Type} (xs : List α) (ys : List β) :
    (pairs xs ys).length = xs.length * ys.length := by
  induction xs with
  | nil => simp [pairs]
  | cons a l ih =>
    unfold pairs at ih ⊢
    rw [List.flatMap_cons,List.length_append,List.length_map,ih,List.length_cons,
      Nat.succ_mul,Nat.add_comm]

open Classical in
private theorem tied_fibre_count (salts : List (Salt P)) (nd : salts.Nodup)
    (τ : Fin P.ties → Fin 64 → F) (tied : ∀ a ∈ salts, Tied P τ a)
    (x : Salt P) (S : Support) (hn : ∃ i, S i) :
    let inClass := fun z => decide (∀ i, S i → projectSalt P x i = projectSalt P z i)
    (salts.filter inClass).length ≤
      2^(12 * (64 - 8*slots S) * P.ties + 18 * (64 - 8*slots S) * (P.rings - 4*P.ties)) := by
  intro inClass
  let group := salts.filter inClass
  let code := fun a : Salt P => (maskCode P S a, restCode P S a)
  let values := pairs (tables (tables (List.finRange (2^12)) (64-8*slots S)) P.ties)
    (tables (tables (List.finRange (2^18)) (64-8*slots S)) (P.rings - 4*P.ties))
  have distinct : (group.map code).Nodup := by
    apply List.pairwise_map.mpr
    have aux (l : List (Salt P)) (nd' : l.Nodup)
        (ok : ∀ a ∈ l, (∀ j, S j → projectSalt P x j = projectSalt P a j) ∧ Tied P τ a) :
        l.Pairwise (fun a b => code a ≠ code b) := by
      induction l with
      | nil => exact List.Pairwise.nil
      | cons a l ih =>
        have h := List.nodup_cons.mp nd'
        apply List.pairwise_cons.mpr
        refine ⟨fun b hb eq => ?_,ih h.2 (fun b hb => ok b (.tail _ hb))⟩
        have oa := ok a List.mem_cons_self
        have ob := ok b (.tail _ hb)
        have hd := tied_high P S hn τ a b oa.2 ob.2 (congrArg Prod.fst eq) (congrArg Prod.snd eq)
        exact h.1 ((high_inj P S hn a b (fun j hj =>
          (oa.1 j hj).symm.trans (ob.1 j hj)) hd).symm ▸ hb)
    exact aux group (nd.sublist List.filter_sublist) fun a ha =>
      ⟨_root_.of_decide_eq_true (List.mem_filter.mp ha).2,tied a (List.mem_filter.mp ha).1⟩
  have bound := distinct.length_le_of_subset (l₂ := values)
    (fun c _ => pairs_mem _ _ c.1 c.2
      (tables_mem _ (tables_mem _ List.mem_finRange _) P.ties c.1)
      (tables_mem _ (tables_mem _ List.mem_finRange _) (P.rings - 4*P.ties) c.2))
  unfold values at bound
  rw [List.length_map,pairs_length,tables_length,tables_length,tables_length,tables_length,
    List.length_finRange,List.length_finRange,← Nat.pow_mul,← Nat.pow_mul,← Nat.pow_mul,
    ← Nat.pow_mul,← Nat.pow_add] at bound
  simpa only [Nat.mul_assoc] using bound

/-- Base-two logarithm, less one, of the number of salts consistent with given tie
values: each of the `63` non-constant coefficients of a tie leaves `2^12` groups,
the constant coefficients of the mask rings are pinned, and the other rings are free.
One bit is given up because the groups of the other bank rings are also drawn by
`uniform_groups`, which leaves `P60 · 2^12` of the `2^72` values of a group
(`tied_support_size`). -/
def condBits := (P.rings - 4*P.ties) * 64 * 18 + P.ties * 63 * 12 - 1

/-- The count behind `condBits`, for a bank whose non-mask rings hold sixteen
`uniform_groups` groups each and whose `rank` error rings are free. -/
theorem tied_support_size :
    2^(condBits P) ≤ (2^12)^(63 * P.ties) *
      (P60 * 2^12)^(16 * (P.rings - P.rank - 4*P.ties)) * (2^18)^(64 * P.rank) := by
  cases P <;> decide +kernel

/-- **Projection entropy of the salt given the ties.** For a duplicate-free support
of at least `2^condBits` salts, all consistent with the tie values `τ`, an `s`-slot
projection of the salt has collision probability at most `2^-(entropy P S)`:
the unconditional `144 s` bits per ring, less the fixed constants, less
`ties · 8 s · 60` bits for the tie coefficients that lie in the projection. -/
theorem tied_projection_entropy (salts : Sample (Salt P)) (nd : salts.data.Nodup)
    (τ : Fin P.ties → Fin 64 → F) (tied : ∀ a ∈ salts.data, Tied P τ a)
    (large : 2^(condBits P) ≤ salts.data.length)
    (x : Salt P) (S : Support) (hn : ∃ i, S i) :
    size (entropy P S) * salts.E (fibre (projectSalt P) x S) ≤ 1 := by
  classical
  let inClass := fun z => decide (∀ i, S i → projectSalt P x i = projectSalt P z i)
  have count (l : List (Salt P)) :
      (l.map (fibre (projectSalt P) x S)).sum = ((l.filter inClass).length : Rat) := by
    induction l with
    | nil => rfl
    | cons z l ih =>
      rw [List.map_cons,List.sum_cons,ih]
      by_cases e : ∀ i, S i → projectSalt P x i = projectSalt P z i
      · have h : inClass z = true := decide_eq_true e
        rw [List.filter_cons_of_pos h,List.length_cons,Rat.natCast_add,Rat.natCast_ofNat,
          fibre,ite_eq_left e,Rat.add_comm]
      · have h : ¬ inClass z = true := fun he => e (of_decide_eq_true he)
        rw [List.filter_cons_of_neg h,fibre,ite_eq_right e,Rat.zero_add]
  have e : entropy P S + (12 * (64 - 8*slots S) * P.ties +
      18 * (64 - 8*slots S) * (P.rings - 4*P.ties)) ≤ condBits P := by
    have bounds := stat_lhl_v4_all_255_slot_characters_bound S hn
    dsimp only at bounds
    unfold entropy condBits slots
    cases P <;> simp only [Profile.rings,Profile.ties] <;> omega
  have card : 2^(entropy P S) * (salts.data.filter inClass).length ≤ salts.data.length := by
    apply Nat.le_trans (Nat.mul_le_mul_left _ (tied_fibre_count P salts.data nd τ tied x S hn))
    rw [← Nat.pow_add]
    exact Nat.le_trans (Nat.pow_le_pow_right (by decide) e) large
  have rate := Rat.natCast_le_natCast.mpr card
  rw [Rat.natCast_mul] at rate
  change size (entropy P S) * ((salts.data.length : Rat)⁻¹ *
    (salts.data.map (fibre (projectSalt P) x S)).sum) ≤ 1
  rw [count, size]
  have pos := Rat.natCast_pos.mpr salts.pos
  have h := Rat.mul_le_mul_of_nonneg_right rate (Rat.le_of_lt (Rat.inv_pos.mpr pos))
  rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)] at h
  grind only

/-- Collision law of the root for the key family: two salts whose slot projections
agree exactly on `S` collide with probability at most `2^(capacity P S) / m`,
`m` the number of root values. For a uniform key `[A | I]` this holds because the
key is independent across the eight CRT slots and each slot is a field: on a slot
where the salts differ the root difference is uniform or never zero, and on a slot
where they agree it is zero. That argument is not formalized here; the law is a
hypothesis on the key family. -/
def RootCollisionLaw {K Y : Type} (keys : Sample K) (m : Rat) (root : K → Salt P → Y) :
    Prop :=
  ∀ x z, m * keys.E (fun k => hit (root k x) (root k z)) ≤
    size (capacity P (agree (projectSalt P) x z))

/-- **PM60 statistical hiding of the root given the ties.** `salts` is the law of the
salt conditioned on the three tie rings: uniform on a duplicate-free support of at
least `2^condBits` salts, each consistent with the tie values `τ`
(`crates/spliff-prover/src/terminal.rs::blind`, statistical tags, after
`uniform_groups`). `root k` is the commitment root as a function of the salt for the
key `k`; the witness and the pad rings are fixed inside it. Under `RootCollisionLaw`
the key-averaged distance of (key, root) from (key, uniform) is below `2^-128`, for
every value `τ` of the ties, hence also on average over the ties.

The tie rings themselves are not part of the hash: their non-constant coefficients
are exactly uniform (`stat_limb_sum_exactly_uniform`,
`linear_tie_limb_mask_hides_nonconstant`). Pad rings and the two-column bank are not
modeled here. -/
theorem pm60_statistical_hiding {K Y : Type}
    (keys : Sample K) (ys : Sample Y) (salts : Sample (Salt P))
    (nd : salts.data.Nodup) (τ : Fin P.ties → Fin 64 → F)
    (tied : ∀ a ∈ salts.data, Tied P τ a)
    (large : 2^(condBits P) ≤ salts.data.length)
    (m : Rat) (root : K → Salt P → Y)
    (uniform : ∀ y, m * ys.E (hit y) = 1)
    (collision : RootCollisionLaw P keys m root) :
    distance keys ys salts m root < 1 / size 128 :=
  statistical_hiding P keys ys salts m root (projectSalt P) uniform
    (tied_projection_entropy P salts nd τ tied large) collision

end V4

private theorem sub_eq_add_zero_sub {R : Type} [CommRing R] (v c : R) : v - c = v + (0 - c) := by
  grind only

open V4 in
/-- **The tie mask the prover builds is an exactly uniform tail.** The first clause
is the pinned constant coefficient. For the statistical tags and every choice of
the high bits, and for `CompactZk` and `ZeroAbortZk`, the map from the 63 residues
that `uniform_groups` draws to the 63 published non-constant tie coefficients is a
bijection of `F^63`, whatever the inner product `inner`. This discharges the
uniform-tail premise of `linear_tie_zero_ct_mask_hides_nonconstant` for the masks
of `crates/spliff-prover/src/terminal.rs::blind`. -/
theorem linear_tie_limb_mask_hides_nonconstant (inner : Fin 64 → F) :
    limbSum (fun _ => (⟨131072, by decide⟩ : Digit)) = 0 ∧
    (∀ hi : Fin 63 → Fin 4 → Fin 8,
      OnePreimage (fun v : LinearTail => fun j : Fin 63 =>
        maskedTie inner (fun i => limbSum (statLimbs (v i).val (hi i))) j.succ)) ∧
    OnePreimage (fun v : LinearTail => fun j : Fin 63 =>
      maskedTie inner (fun i => compactSum (v i).val) j.succ) := by
  have shifted (g : Fin 63 → F → F) (c : Fin 63 → F) (hg : ∀ j v, g j v = v + c j) :
      OnePreimage (fun v : LinearTail => fun j : Fin 63 =>
        maskedTie inner (fun i => g i (v i)) j.succ) := by
    intro t
    refine ⟨fun j => t j - inner j.succ - c j, ?_, ?_⟩
    · funext j
      change inner j.succ + g j (t j - inner j.succ - c j) = t j
      rw [hg]
      grind only
    · intro v eq
      funext j
      have e : inner j.succ + g j (v j) = t j := congrFun eq j
      rw [hg] at e
      grind only
  refine ⟨limbSum_pinned, fun hi => ?_, ?_⟩
  · exact shifted (fun j v => limbSum (statLimbs v.val (hi j))) _
      (fun j v => (stat_limb_sum_exactly_uniform (hi j)).1 v)
  · exact shifted (fun _ v => compactSum v.val) (fun _ => 0 - 16384 * 35185445863425)
      (fun _ v => (compact_limb_sum_exactly_uniform.1 v).trans (sub_eq_add_zero_sub _ _))

/-! ## Libra masking of the direct sumcheck

Model of `crates/spliff-prover/src/sumcheck.rs::prove_masked` at fixed challenges,
over any commutative ring in which `2` and the two dummy equality weights are
invertible (`Slot8`, `E4`). The table has `2^n` rows; rows `2^n - 2` and `2^n - 1`
are the dummy rows `(padA, 0, 0)` and `(0, padB, 0)`. Round `i` sends

  `(zero_i + half_i + u_i, two_i + half_i + 2 (v_i - u_i) - u_i)`,

where `zero_i`, `two_i` are the values at `0` and `2` of the round polynomial of
the unmasked table, `half_i` is half the mask evaluation carried from the earlier
rounds, and `u_i (1 - 2X) + v_i X (X - 1)` is the fresh mask on the basis of
`crates/spliff-verify/src/sumcheck.rs::basis`. The final pair `(a, b)` is sent in
the clear. -/

namespace LibraSlot

variable {E : Type} [CommRing E]

/-- What a witness contributes once the challenges are fixed. `zero i A B` and
`two i A B` are the values at `0` and `2` of the round-`i` polynomial of the
unmasked table with dummy pads `A`, `B`; they may depend on the witness, the row
weights, the earlier challenges and both pads in any way. `left` and `right` are
the witness rows' part of the final multiplicands. -/
structure Witness (E : Type) where
  zero : Nat → E → E → E
  two : Nat → E → E → E
  left : E
  right : E

/-- Pads: `(u_i, v_i)` for each round, then `padA` and `padB`. -/
abbrev Pads (E : Type) := List (E × E) × E × E

/-- Transcript: the two sent values of each round, then the final pair `(a, b)`. -/
abbrev Transcript (E : Type) := List (E × E) × E × E

/-- `zero + half + u` with `half = mask / 2`. -/
def msgZero (inv2 zero m u : E) : E := zero + inv2 * m + u

/-- `two + half + d + d - u` with `d = v - u`. -/
def msgTwo (inv2 two m u v : E) : E := two + inv2 * m + (v - u) + (v - u) - u

/-- The mask evaluation `half + u (1 - 2c) + v c (c - 1)` at the challenge `c`. -/
def nextMask (inv2 m u v c : E) : E := inv2 * m + u * (1 - (c + c)) + v * (c * (c - 1))

def padU (inv2 zero m s : E) : E := s - zero - inv2 * m

def padV (inv2 two m u t : E) : E := inv2 * (t - two - inv2 * m + u + u + u)

theorem padU_msgZero (inv2 zero m u : E) : padU inv2 zero m (msgZero inv2 zero m u) = u := by
  unfold padU msgZero
  grind only

theorem msgZero_padU (inv2 zero m s : E) : msgZero inv2 zero m (padU inv2 zero m s) = s := by
  unfold padU msgZero
  grind only

theorem padV_msgTwo (inv2 : E) (h2 : (1 + 1) * inv2 = 1) (two m u v : E) :
    padV inv2 two m u (msgTwo inv2 two m u v) = v := by
  unfold padV msgTwo
  grind only

theorem msgTwo_padV (inv2 : E) (h2 : (1 + 1) * inv2 = 1) (two m u t : E) :
    msgTwo inv2 two m u (padV inv2 two m u t) = t := by
  unfold padV msgTwo
  grind only

/-- The round messages from round `i` on, given the mask evaluation `m` carried in. -/
def messages (inv2 : E) (r : Nat → E) (w : Witness E) (A B : E) :
    Nat → E → List (E × E) → List (E × E)
  | _, _, [] => []
  | i, m, (u, v) :: ps =>
    (msgZero inv2 (w.zero i A B) m u, msgTwo inv2 (w.two i A B) m u v) ::
      messages inv2 r w A B (i+1) (nextMask inv2 m u v (r i)) ps

/-- The pads that produce given round messages, round by round. -/
def unmask (inv2 : E) (r : Nat → E) (w : Witness E) (A B : E) :
    Nat → E → List (E × E) → List (E × E)
  | _, _, [] => []
  | i, m, (s, t) :: ms =>
    (padU inv2 (w.zero i A B) m s,
        padV inv2 (w.two i A B) m (padU inv2 (w.zero i A B) m s) t) ::
      unmask inv2 r w A B (i+1)
        (nextMask inv2 m (padU inv2 (w.zero i A B) m s)
          (padV inv2 (w.two i A B) m (padU inv2 (w.zero i A B) m s) t) (r i)) ms

theorem messages_length (inv2 : E) (r : Nat → E) (w : Witness E) (A B : E)
    (ps : List (E × E)) : ∀ i m, (messages inv2 r w A B i m ps).length = ps.length := by
  induction ps with
  | nil => intro i m; rfl
  | cons p ps ih =>
    intro i m
    obtain ⟨u, v⟩ := p
    simp only [messages, List.length_cons, ih]

theorem unmask_length (inv2 : E) (r : Nat → E) (w : Witness E) (A B : E)
    (ms : List (E × E)) : ∀ i m, (unmask inv2 r w A B i m ms).length = ms.length := by
  induction ms with
  | nil => intro i m; rfl
  | cons p ms ih =>
    intro i m
    obtain ⟨s, t⟩ := p
    simp only [unmask, List.length_cons, ih]

theorem unmask_messages (inv2 : E) (h2 : (1 + 1) * inv2 = 1) (r : Nat → E) (w : Witness E)
    (A B : E) (ps : List (E × E)) :
    ∀ i m, unmask inv2 r w A B i m (messages inv2 r w A B i m ps) = ps := by
  induction ps with
  | nil => intro i m; rfl
  | cons p ps ih =>
    intro i m
    obtain ⟨u, v⟩ := p
    simp only [messages, unmask]
    rw [padU_msgZero, padV_msgTwo inv2 h2, ih]

theorem messages_unmask (inv2 : E) (h2 : (1 + 1) * inv2 = 1) (r : Nat → E) (w : Witness E)
    (A B : E) (ms : List (E × E)) :
    ∀ i m, messages inv2 r w A B i m (unmask inv2 r w A B i m ms) = ms := by
  induction ms with
  | nil => intro i m; rfl
  | cons p ms ih =>
    intro i m
    obtain ⟨s, t⟩ := p
    simp only [unmask, messages]
    rw [msgZero_padU, msgTwo_padV inv2 h2, ih]

/-- `r_1 ⋯ r_k`. -/
def suffixProd (r : Nat → E) : Nat → E
  | 0 => 1
  | k+1 => suffixProd r k * r (k+1)

/-- Equality weight of row `2^n - 2` at the point `r` (low bit first, as
`crates/spliff-verify/src/sumcheck.rs::cube`): `(1 - r_0) r_1 ⋯ r_{n-1}`. -/
def weightA (r : Nat → E) (n : Nat) : E := (1 - r 0) * suffixProd r (n - 1)

/-- Equality weight of row `2^n - 1`: `r_0 r_1 ⋯ r_{n-1}`. -/
def weightB (r : Nat → E) (n : Nat) : E := r 0 * suffixProd r (n - 1)

/-- The transcript of an `n`-round masked sumcheck from the pads. -/
def transcript (inv2 : E) (r : Nat → E) (n : Nat) (w : Witness E) (p : Pads E) :
    Transcript E :=
  (messages inv2 r w p.2.1 p.2.2 0 0 p.1,
    w.left + weightA r n * p.2.1, w.right + weightB r n * p.2.2)

/-- The pads from the transcript: the final pair gives the two dummy pads, and then
each round gives its two pads. -/
def recover (inv2 : E) (r : Nat → E) (ia ib : E) (w : Witness E) (t : Transcript E) :
    Pads E :=
  (unmask inv2 r w ((t.2.1 - w.left) * ia) ((t.2.2 - w.right) * ib) 0 0 t.1,
    (t.2.1 - w.left) * ia, (t.2.2 - w.right) * ib)

/-- **The pads and the transcript determine each other.** For fixed challenges whose
two dummy equality weights are units, with `2` a unit, and for every witness, the
map from the pads `((u_i, v_i)_i, padA, padB)` to the transcript
`((zero_i, two_i)_i, a, b)` has the two-sided inverse `recover` and keeps the number
of rounds. -/
theorem masked_sumcheck_pad_bijection (inv2 : E) (h2 : (1 + 1) * inv2 = 1) (r : Nat → E)
    (n : Nat) (ia ib : E) (ha : weightA r n * ia = 1) (hb : weightB r n * ib = 1)
    (w : Witness E) :
    (∀ p, recover inv2 r ia ib w (transcript inv2 r n w p) = p) ∧
    (∀ t, transcript inv2 r n w (recover inv2 r ia ib w t) = t) ∧
    (∀ p, (transcript inv2 r n w p).1.length = p.1.length) ∧
    (∀ t, (recover inv2 r ia ib w t).1.length = t.1.length) := by
  refine ⟨fun p => ?_, fun t => ?_, fun p => messages_length inv2 r w _ _ _ 0 0,
    fun t => unmask_length inv2 r w _ _ _ 0 0⟩
  · obtain ⟨ps, A, B⟩ := p
    have eA : (w.left + weightA r n * A - w.left) * ia = A := by
      generalize weightA r n = wa at ha ⊢
      grind only
    have eB : (w.right + weightB r n * B - w.right) * ib = B := by
      generalize weightB r n = wb at hb ⊢
      grind only
    dsimp only [recover, transcript]
    rw [eA, eB, unmask_messages inv2 h2]
  · obtain ⟨ms, a, b⟩ := t
    have ea : w.left + weightA r n * ((a - w.left) * ia) = a := by
      generalize weightA r n = wa at ha ⊢
      grind only
    have eb : w.right + weightB r n * ((b - w.right) * ib) = b := by
      generalize weightB r n = wb at hb ⊢
      grind only
    dsimp only [recover, transcript]
    rw [messages_unmask inv2 h2, ea, eb]

private theorem filter_count_of_bijection {α : Type} (coins : List α) (nd : coins.Nodup)
    (σ τ : α → α) (hτσ : ∀ c, τ (σ c) = c) (hστ : ∀ c, σ (τ c) = c)
    (hσ : ∀ c ∈ coins, σ c ∈ coins) (hτ : ∀ c ∈ coins, τ c ∈ coins) (g : α → Bool) :
    (coins.filter (fun c => g (σ c))).length = (coins.filter g).length := by
  apply Nat.le_antisymm
  · have h := nodup_length_le_of_subset ((coins.filter (fun c => g (σ c))).map σ)
      (coins.filter g) (nodup_map_of_left_inv hτσ (nd.sublist List.filter_sublist))
      (fun y hy => by
        obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hy
        obtain ⟨m, gc⟩ := List.mem_filter.mp hc
        exact List.mem_filter.mpr ⟨hσ c m, gc⟩)
    rwa [List.length_map] at h
  · have h := nodup_length_le_of_subset ((coins.filter g).map τ)
      (coins.filter (fun c => g (σ c))) (nodup_map_of_left_inv hστ (nd.sublist List.filter_sublist))
      (fun y hy => by
        obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hy
        obtain ⟨m, gc⟩ := List.mem_filter.mp hc
        exact List.mem_filter.mpr ⟨hτ c m, by rw [hστ]; exact gc⟩)
    rwa [List.length_map] at h

/-- **Exact zero knowledge of the masked sumcheck transcript, honest verifier.**
Fix the challenges `r_0, …, r_{n-1}` so that the two dummy equality weights and `2`
are units. Let `coins` list every pad tuple of `n` rounds exactly once (uniform
pads over a finite `E`). Then for any two witnesses and any test `D` of the
transcript, the same number of pad tuples pass: the transcript has the same law
for both. Taking the second witness to be zero gives a simulator that needs no
witness.

The pads are the limb sums that `uniform_groups` makes exactly uniform
(`V4.stat_limb_sum_exactly_uniform`, `V4.compact_limb_sum_exactly_uniform`), eight
per `Slot8`. Not covered: challenges derived from the transcript by Fiat-Shamir,
and the terminal opening that ties the pads to the commitment. -/
theorem masked_sumcheck_exact_zero_knowledge (inv2 : E) (h2 : (1 + 1) * inv2 = 1)
    (r : Nat → E) (n : Nat) (ia ib : E) (ha : weightA r n * ia = 1)
    (hb : weightB r n * ib = 1) (w₀ w₁ : Witness E)
    (coins : List (Pads E)) (nd : coins.Nodup) (full : ∀ p, p ∈ coins ↔ p.1.length = n)
    (D : Transcript E → Bool) :
    (coins.filter (fun p => D (transcript inv2 r n w₀ p))).length =
      (coins.filter (fun p => D (transcript inv2 r n w₁ p))).length := by
  obtain ⟨l₀, r₀, len₀, back₀⟩ := masked_sumcheck_pad_bijection inv2 h2 r n ia ib ha hb w₀
  obtain ⟨l₁, r₁, len₁, back₁⟩ := masked_sumcheck_pad_bijection inv2 h2 r n ia ib ha hb w₁
  have same : (fun p => D (transcript inv2 r n w₀ p)) =
      fun p => D (transcript inv2 r n w₁ (recover inv2 r ia ib w₁ (transcript inv2 r n w₀ p))) := by
    funext p
    rw [r₁]
  rw [same]
  exact filter_count_of_bijection coins nd
    (fun p => recover inv2 r ia ib w₁ (transcript inv2 r n w₀ p))
    (fun p => recover inv2 r ia ib w₀ (transcript inv2 r n w₁ p))
    (fun p => by rw [r₁, l₀]) (fun p => by rw [r₀, l₁])
    (fun p hp => (full _).mpr (by rw [back₁, len₀]; exact (full p).mp hp))
    (fun p hp => (full _).mpr (by rw [back₀, len₁]; exact (full p).mp hp))
    (fun p => D (transcript inv2 r n w₁ p))

/-- `P60.div_ceil(2)`, the scalar by which the Rust halves a `Slot8`, is the inverse
of `2` in the base field, so `2` is a unit in every extension of it. -/
theorem half_P60 : (1 + 1 : F) * (⟨576460752303423289, by decide⟩ : F) = 1 := by
  decide +kernel

/-- At fixed challenges, all tests of the round messages and the two
terminal values have equal counts for any two witnesses. -/
def ExactMasking (half : E) : Prop :=
  ∀ (r : Nat → E) (n : Nat) (ia ib : E), weightA r n * ia = 1 → weightB r n * ib = 1 →
    ∀ (w₀ w₁ : Witness E) (coins : List (Pads E)), coins.Nodup →
      (∀ p, p ∈ coins ↔ p.1.length = n) → ∀ D : Transcript E → Bool,
        (coins.filter (fun p => D (transcript half r n w₀ p))).length =
        (coins.filter (fun p => D (transcript half r n w₁ p))).length

/-- Direct sumcheck over the eight-limb P60 tower. -/
theorem slot8_masked_sumcheck :
    ExactMasking (576460752303423289 : Slot.E) :=
  masked_sumcheck_exact_zero_knowledge _ (by decide +kernel)

/-- Four-limb specialization of the same masking law. This requires
the two dummy rows and uniform pads, even for a folded application. -/
theorem e4_masked_sumcheck :
    ExactMasking (576460752303423289 : Slot.E4) :=
  masked_sumcheck_exact_zero_knowledge _ (by decide +kernel)

end LibraSlot

end Spliff.ZK
