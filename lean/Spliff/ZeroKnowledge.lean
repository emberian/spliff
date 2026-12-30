import Spliff.LeafSumcheck
import Spliff.P60
import PositiveConeGram.TopLevel
import PositiveConeGram.Gadgets

/-!
# SPLIFF hiding, simulation, and PM60 masks

1. **Libra Univariate-Sum Masking over `Fp3` (`libra_sumcheck_witness_indistinguishable` &
   `libra_simulator_exact_bijection`)**:
   Masks a `d`-round quadratic sumcheck over `Fp3` with the degree-2 separable polynomial
   `R(X_0, …, X_{d-1}) = ∑_{k < d} (c_k + b_k X_k + a_k X_k^2)`.
   - Proves exact sumcheck round-sum consistency of the hypercube-marginalized round quadratics
     `libraRoundQuad d mask rs k` (`libraRoundQuad_round0_sum`, `libraRoundQuad_step_sum`,
     `libraRoundQuad_terminal`).
   - Constructs an **explicit two-sided bijection** `shiftLibraMask d wit₀ wit₁` on `(Quad Fp3)^d`
     mapping the mask coins under witness `wit₀` to mask coins producing the **exact same transcript**
     under any other witness `wit₁` (including the all-zero witness used by the witness-free
     simulator `simLibraSumcheck`!), proving **exact statistical distance `0`** (zero Hamming-weight
     or Gram-overlap `G_{a,b}` leakage!).

2. **Homomorphic MLWE Commitment Blinding Compatibility (`blindedCom_fold_homomorphic` &
   `mlwe_uniform_pad_bijection`)**:
   - Proves `Com(w; r) = (A w + A_blind r) mod q` is additively homomorphic across `INT8` Gram
     folding (`Z = W α`, `R' = R_blind α`), preserving `(V4)` with folded randomness `R'`.
   - Proves that under the MLWE game hop replacing `A_blind s + e mod q` with uniform `u ∈ ℤ_q^n`,
     the blinded commitment / outer-root payload `(A w + u) mod q` is an exact witness-independent
     bijection on `[0, q)^n` (`OnePreimage`) for the modeled pad.

3. **PM60**. Whiteout's bounded lifts give units, and the one-dimensional
   mass transfers compose to its accepted joint law. The linear tie uses
   an independent uniform tail. The V4 leftover-hash argument counts CRT
   projection fibres and makes the key-family collision law explicit.
-/

namespace Spliff.ZK

open Lean.Grind _root_.PositiveConeGram.SchwartzZippel _root_.PositiveConeGram.Extraction
  _root_.PositiveConeGram.Gadgets _root_.PositiveConeGram.TopLevel
set_option autoImplicit false
set_option maxHeartbeats 1500000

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

/-- Combine the individual bijections and box bounds. The final comparison
    assumes equality of the hybrid and simulator counts for the supplied
    views. The concrete box construction below proves this equality. -/
theorem full_zk_mlwe_libra_rejection_reduction
    {q : Int} (hq : 0 < q) (nRows M M_blind d : Nat)
    (hRank : CertifiedSurjectiveBlindingRank nRows M_blind) (hd : 0 < d)
    (A : Mat) (w : Vec) (rs : Nat → Fp3)
    (wit : SumcheckTranscript d) (hv : ValidSumcheckChain d rs wit)
    (termL termR : Fp3)
    (tau K bMask bShift sigma : Nat) (hRej : CertifiedRejectionRegime bShift sigma bMask)
    (Alpha : Mat) (W0 : Nat → Vec) (Z_acc : Nat → Vec)
    (hShift0 : InBoxMat M tau (bShift : Int) (fun j i => sumR K (fun a => W0 a i * Alpha a j)))
    (hInt : InBoxMat M tau ((bMask : Int) - (bShift : Int)) Z_acc)
    {Coin View : Type} (coins : List Coin) (hPos : 0 < coins.length)
    (realTranscript hybMlweTranscript simTranscript : Coin → View)
    (hSimEqHyb : ∀ D : View → Bool,
      (coins.filter (fun c => D (hybMlweTranscript c))).length =
      (coins.filter (fun c => D (simTranscript c))).length)
    (D : View → Bool) :
    let phiPad := fun (u : Fin nRows → Residue q) (r : Fin nRows) =>
      padResidue hq (ip M (A r.val) w) (u r)
    let phiLibra := shiftLibraMask d wit (zeroWitnessTranscript d)
    let phiTermL := shiftTerminalNonce termL 0
    let phiTermR := shiftTerminalNonce termR 0
    -- (0) Blinding dimensions:
    nRows < M_blind ∧
    -- (1) Commitment pad after MLWE hop is an exact bijection:
    OnePreimage phiPad ∧
    -- (2) Libra sumcheck round polynomials have exact 1-to-1 bijection with witness-free `simLibraSumcheck`:
    (OnePreimage phiLibra ∧
      ∀ m : LibraMask, TranscriptEq d (maskTranscript d wit m rs) (simLibraSumcheck d (phiLibra m) rs)) ∧
    -- (3) Terminal sumcheck evaluations `(termL + η_L, termR + η_R)` have exact 1-to-1 bijection with `(0 + η'_L, 0 + η'_R)`:
    (OnePreimage phiTermL ∧ ∀ eta, maskTerminalEval termL eta = maskTerminalEval 0 (phiTermL eta)) ∧
    (OnePreimage phiTermR ∧ ∀ eta, maskTerminalEval termR eta = maskTerminalEval 0 (phiTermR eta)) ∧
    -- (4) Scalar parameter check and box membership of both preimages:
    (12 * bShift ≤ sigma ∧
      InBoxMat M tau (bMask : Int) (fun j i => Z_acc j i - sumR K (fun a => W0 a i * Alpha a j)) ∧
      InBoxMat M tau (bMask : Int) Z_acc) ∧
    -- (5) Advantage under the supplied equality of hybrid and simulator counts:
    distAdv coins realTranscript simTranscript D ≤ distAdv coins realTranscript hybMlweTranscript D := by
  have hPad := mlwe_uniform_pad_bijection hq nRows M A w
  have hLib := libra_simulator_exact_bijection d hd rs wit hv
  have hTL := shiftTerminalNonce_bijection termL 0
  have hTR := shiftTerminalNonce_bijection termR 0
  have hIntBox := hvzk_interior_box_pointwise_uniform M tau K bMask bShift hRej.2
    Alpha W0 W0 Z_acc hShift0 hShift0 hInt
  refine ⟨hRank, hPad, hLib, hTL, hTR, ⟨hRej.1, hIntBox.1, hIntBox.2.2.2.2.2.2.1⟩, ?_⟩
  have hTri := distAdv_triangle coins hPos realTranscript hybMlweTranscript simTranscript D
  apply Frac.le_trans hTri
  have hadd0 : ∀ (f : Frac), f + Frac.ofDiv 0 coins.length ≤ f := by
    intro f
    unfold Frac.ofDiv
    simp only [hPos, ↓reduceDIte]
    rw [Frac.le_def]
    change (f.num * coins.length + 0 * f.den) * f.den ≤ f.num * (f.den * coins.length)
    simp only [Nat.zero_mul, Nat.add_zero]
    have heq : f.num * coins.length * f.den = f.num * (f.den * coins.length) := by ac_rfl
    rw [heq]; exact Nat.le_refl _
  have hhyb0 : distAdv coins hybMlweTranscript simTranscript D = Frac.ofDiv 0 coins.length := by
    unfold distAdv
    dsimp only
    rw [hSimEqHyb D]
    simp only [Nat.le_refl, ↓reduceIte, Nat.sub_self]
  rw [hhyb0]
  exact hadd0 _

/-! ## 7. Assumption-Free Concrete Product-Coin HVZK Simulator Reduction (No `hSimEqHyb` Premise) -/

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
    {q : Int} (hq : 0 < q) (nRows M M_blind d tau K : Nat)
    (hRank : CertifiedSurjectiveBlindingRank nRows M_blind) (hd : 0 < d)
    (mlwePad : (Fin nRows → Residue q) → (Fin nRows → Residue q))
    (A : Mat) (w : Vec) (rs : Nat → Fp3)
    (wit : SumcheckTranscript d) (hv : ValidSumcheckChain d rs wit)
    (termL termR : Fp3)
    (bMask bShift sigma : Nat) (hRej : CertifiedRejectionRegime bShift sigma bMask)
    (Alpha : Mat) (W0 : Nat → Vec)
    (hShift : ∀ (j : Fin tau) (i : Fin M),
      -(bShift : Int) ≤ foldedShiftFin K tau M Alpha W0 j i ∧
      foldedShiftFin K tau M Alpha W0 j i ≤ (bShift : Int))
    (coins : List (ConcreteZkCoin q nRows d tau M))
    (hCoins : ValidFullZkCoinSpace bMask coins)
    (D : Option (ConcreteZkView q nRows d tau M) → Bool) :
    nRows < M_blind ∧
    12 * bShift ≤ sigma ∧
    bShift ≤ bMask ∧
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
        (mkHyb1UniformPadView hq nRows M d tau K A w rs wit termL termR bMask bShift Alpha W0) D ∧
    distAdv coins
        (mkRealZkView hq nRows M d tau K mlwePad A w rs wit termL termR bMask bShift Alpha W0)
        (mkSimZkView rs bMask bShift) D ≤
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
  refine ⟨hRank, hRej.1, hRej.2,
    fun c v u j hAcc =>
      mkRealZkView_zTail_linear_homomorphic hq nRows M d tau K mlwePad A w rs wit termL termR
        bMask bShift Alpha W0 c v hAcc u j,
    hCountEq, hDistEq, ?_⟩
  rw [hDistEq, Frac.le_def]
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

/-- A fresh uniform vector of 63 residues gives every joint tail exactly one
preimage, for every fixed inner product polynomial. Only the scalar is public. -/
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

/-- The historical single-tie profile uses 64 secret and 24 error rings.
Both three-tie tags use 78 secret and 26 error rings. Deduct all twelve
fixed constant coefficients even on a single-slot support. -/
theorem stat_lhl_v4_all_255_slot_characters_bound (S : Fin 8 → Bool) (nonempty : ∃ j, S j) :
    let s := ((List.finRange 8).filter S).length
    let bits := s * 8 * (64 + 24) * 18
    let capacity := s * 8 * 60 * (24 + 1)
    let threeBits := s * 8 * (78 + 26) * 18 - 12 * 18
    let threeCapacity := s * 8 * 60 * (26 + 3)
    P60 < 2^60 ∧ 2^8 - 1 = (255 : Nat) ∧ 1 ≤ s ∧ s ≤ 8 ∧
    capacity + 256 ≤ bits ∧ bits = capacity + 672 * s ∧
    (s = 1 → bits = 12672 ∧ capacity + 256 = 12256) ∧
    threeCapacity + 256 ≤ threeBits ∧
    (s = 1 → threeBits = 14760 ∧ threeCapacity + 256 = 14176) := by
  intro s bits capacity threeBits threeCapacity
  obtain ⟨j,hj⟩ := nonempty
  have lo : 0 < s := List.length_pos_of_mem (List.mem_filter.mpr ⟨List.mem_finRange j,hj⟩)
  have hi : s ≤ 8 := by simpa using List.length_filter_le S (List.finRange 8)
  refine ⟨by decide, by decide, lo, hi, ?_⟩
  unfold bits capacity threeBits threeCapacity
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

/-- Pointwise equality of the *joint* laws gives zero total variation. This
is for a uniform independent label and the IRS acceptance event of Thm 2.7.
The line CDFs may depend on the witness, the simulator cannot. -/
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

Charge a pair of salts to its actual slot agreement set. The collision
allowance per agreeing slot covers the profile’s commitment rows and every tie.
Deduct the entropy of all fixed mask digits even in the smallest projection.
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

def capacity (S : Support) := slots S * 8 * 60 * (P.rank + P.ties)
def entropy (S : Support) := slots S * 8 * P.rings * 18 - P.ties*4*18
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

private def charge (project : A → Fin 8 → T) (x z : A) (S : Support) :=
  size (capacity P S) * hit S (agree project x z)

private theorem pointwise (keys : Sample K) (m : Rat) (hash : K → A → Y)
    (project : A → Fin 8 → T) (x z : A)
    (collision : m * keys.E (fun k => hit (hash k x) (hash k z)) ≤
      size (capacity P (agree project x z)))
    (ss : List Support) (covers : ∀ S, (∃ i, S i) → S ∈ ss) :
    excess keys m hash x z ≤ total ss (charge P project x z) := by
  let S := agree project x z
  have nn (l : List Support) : 0 ≤ total l (charge P project x z) := by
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
    have part (l : List Support) (hl : S ∈ l) : size (capacity P S) ≤ total l (charge P project x z) := by
      induction l with
      | nil => contradiction
      | cons t l ih =>
        rw [cons]
        rcases List.mem_cons.mp hl with eq | later
        · subst t
          have val : charge P project x z S = size (capacity P S) := by
            unfold charge hit
            rw [ite_eq_left (show S = agree project x z from rfl), Rat.mul_one]
          rw [val]
          have := nn l
          grind only
        · have nonneg := nn [t]
          rw [cons,show total [] (charge P project x z) = 0 from rfl,Rat.add_zero] at nonneg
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
    have ec : size (capacity P (agree project x z)) = 1 := by
      change size (capacity P S) = 1
      rw [empty]
      rw [show capacity P (fun _ => false) = 0 by cases P <;> decide, size, Nat.pow_zero,Rat.natCast_ofNat]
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

private theorem one_support (salts : Sample A) (project : A → Fin 8 → T)
    (x : A) (S : Support) (hn : ∃ i, S i)
    (small : size (entropy P S) * salts.E (fibre project x S) ≤ 1) :
    (256 * (size 128 * size 128)) * salts.E (fun z => charge P project x z S) ≤ 1 := by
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
  rw [Sample.mul, ← Rat.mul_assoc]
  have pos (b) : 0 ≤ size b := Rat.natCast_nonneg
  exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left comp
    (Rat.mul_nonneg (Rat.mul_nonneg (by decide) (Rat.mul_nonneg (pos _) (pos _))) (pos _)))
    (Rat.le_trans (Rat.mul_le_mul_of_nonneg_right (budget P S hn) nn) small)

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

/-- Finite statistical LHL with a public key. The hypotheses concern
the output alphabet, the salt projections and the key family separately.
In particular no computational indistinguishability hypothesis occurs. -/
theorem statistical_hiding (keys : Sample K) (ys : Sample Y) (salts : Sample A)
    (m : Rat) (hash : K → A → Y) (project : A → Fin 8 → T)
    (uniform : ∀ y, m * ys.E (hit y) = 1)
    (minEntropy : ∀ x S, (∃ i, S i) → size (entropy P S) * salts.E (fibre project x S) ≤ 1)
    (collision : ∀ x z, m * keys.E (fun k => hit (hash k x) (hash k z)) ≤
      size (capacity P (agree project x z))) :
    distance keys ys salts m hash < 1 / size 128 := by
  let q := size 128
  let B := 256 * (q*q)
  have qpos : 0 < q := Rat.natCast_pos.mpr (Nat.pow_pos (by decide))
  have Bnn : 0 ≤ B := Rat.mul_nonneg (by decide)
    (Rat.mul_nonneg (Rat.le_of_lt qpos) (Rat.le_of_lt qpos))
  have row (x : A) : B * salts.E (excess keys m hash x) ≤ 255 := by
    have h := salts.mono fun z => pointwise P keys m hash project x z (collision x z)
      supports (fun S => (support_mem S).mpr)
    apply Rat.le_trans (Rat.mul_le_mul_of_nonneg_left h Bnn)
    rw [Sample.sum,← total_mul]
    have costs := total_le supports
      (fun S => B * salts.E (fun z => charge P project x z S)) (fun _ => 1)
      (fun S mem => one_support P salts project x S ((support_mem S).mp mem)
        (minEntropy x S ((support_mem S).mp mem)))
    rw [total_const,support_count,Rat.natCast_ofNat,Rat.mul_one] at costs
    exact costs
  have variance := salts.mono row
  rw [Sample.mul,Sample.const,← moment keys ys salts m hash uniform] at variance
  have t := keys.mono fun k => ys.mono fun y => tangent q (deviation salts m hash k y)
  simp only [Sample.add,Sample.mul,Sample.const] at t
  apply Rat.lt_of_mul_lt_mul_right _ (Rat.le_of_lt qpos)
  rw [Rat.div_mul_cancel (Rat.ne_of_gt qpos)]
  unfold distance
  unfold B at variance
  grind only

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

open Classical in
private theorem fibre_count (salts : List (Salt P)) (nd : salts.Nodup)
    (x : Salt P) (S : Support) (hn : ∃ i, S i) :
    let inClass := fun z => decide (∀ i, S i → projectSalt P x i = projectSalt P z i)
    (salts.filter inClass).length ≤ 2^(18 * (64 - 8*slots S) * P.rings) := by
  intro inClass
  let group := salts.filter inClass
  let values := tables (tables (List.finRange (2^18)) (64-8*slots S)) P.rings
  have distinct : (group.map (highDigits P S)).Nodup := by
    apply List.pairwise_map.mpr
    have aux (l : List (Salt P)) (nd' : l.Nodup) (ok : ∀ a ∈ l, ∀ j, S j → projectSalt P x j = projectSalt P a j) :
        l.Pairwise (fun a b => highDigits P S a ≠ highDigits P S b) := by
      induction l with
      | nil => exact List.Pairwise.nil
      | cons a l ih =>
        have h := List.nodup_cons.mp nd'
        apply List.pairwise_cons.mpr
        refine ⟨fun b hb eq => ?_,ih h.2 (fun b hb => ok b (.tail _ hb))⟩
        exact h.1 ((high_inj P S hn a b (fun j hj =>
          (ok a List.mem_cons_self j hj).symm.trans (ok b (.tail _ hb) j hj)) eq).symm ▸ hb)
    exact aux group (nd.sublist List.filter_sublist) fun a ha =>
      of_decide_eq_true (List.mem_filter.mp ha).2
  have bound := distinct.length_le_of_subset (l₂ := values)
    (fun a _ => tables_mem _ (tables_mem _ List.mem_finRange _) P.rings a)
  unfold values at bound
  rw [List.length_map,tables_length,tables_length,List.length_finRange,
    ← Nat.pow_mul, ← Nat.pow_mul] at bound
  simpa only [Nat.mul_assoc] using bound

/-- The projection min-entropy bound follows by counting high digits.
The full 88-ring box gives 12672s bits. Each fixed mask digit
costs at most 18 bits. -/
theorem projection_entropy (salts : Sample (Salt P)) (nd : salts.data.Nodup)
    (fixed : Nat) (hf : fixed ≤ 12) (large : 2^((P.rings*64-fixed)*18) ≤ salts.data.length)
    (x : Salt P) (S : Support) (hn : ∃ i, S i) :
    size (slots S * 8 * P.rings * 18 - fixed*18) * salts.E (fibre (projectSalt P) x S) ≤ 1 := by
  classical
  let bits := slots S * 8 * P.rings * 18 - fixed*18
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
  have e : bits + 18 * (64 - 8*slots S) * P.rings = (P.rings*64-fixed)*18 := by
    have bounds := stat_lhl_v4_all_255_slot_characters_bound S hn
    dsimp only at bounds
    unfold bits slots
    cases P <;> simp only [Profile.rings] <;> omega
  have card : 2^bits * (salts.data.filter inClass).length ≤ salts.data.length := by
    apply Nat.le_trans (Nat.mul_le_mul_left _ (fibre_count P salts.data nd x S hn))
    rw [← Nat.pow_add,e]
    exact large
  have rate := Rat.natCast_le_natCast.mpr card
  rw [Rat.natCast_mul] at rate
  change size bits * ((salts.data.length : Rat)⁻¹ *
    (salts.data.map (fibre (projectSalt P) x S)).sum) ≤ 1
  rw [count, size]
  have pos := Rat.natCast_pos.mpr salts.pos
  have h := Rat.mul_le_mul_of_nonneg_right rate (Rat.le_of_lt (Rat.inv_pos.mpr pos))
  rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)] at h
  grind only

/-- PM60 statistical hiding for families satisfying the slot collision
law, averaged over the public seed. -/
theorem pm60_statistical_hiding {K Y : Type}
    (keys : Sample K) (ys : Sample Y) (salts : Sample (Salt P))
    (nd : salts.data.Nodup) (large : 2^((P.rings*64-P.ties*4)*18) ≤ salts.data.length)
    (m : Rat) (hash : K → Salt P → Y)
    (uniform : ∀ y, m * ys.E (hit y) = 1)
    (collision : ∀ x z, m * keys.E (fun k => hit (hash k x) (hash k z)) ≤
      size (capacity P (agree (projectSalt P) x z))) :
    distance keys ys salts m hash < 1 / size 128 :=
  statistical_hiding P keys ys salts m hash (projectSalt P) uniform
    (projection_entropy P salts nd (P.ties*4) (by cases P <;> decide) large) collision

end V4

end Spliff.ZK
