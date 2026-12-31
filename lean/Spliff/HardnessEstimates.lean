import Spliff.WholeSystemSecurity

/-!
# Root-Hermite estimates for the commitment keys

A Module-SIS key with `n` equations modulo `q` is estimated with the
Chen–Nguyen root-Hermite factor

  `δ(b) = ((π b)^(1/b) · b / (2 π e))^(1 / (2 (b - 1)))`.

BKZ with block size `b` is taken to find a vector of Euclidean norm
`2^(2 √(n · log₂ q · log₂ δ(b)))` in the kernel lattice. Block size `b`
*does not reach* a radius `β` when `(log₂ β)² < 4 n log₂ q log₂ δ(b)`,
and *reaches* it when the opposite inequality holds. Core-SVP exponents
are `0.292 b` classical and `0.265 b` quantum.

The theorems below are integer inequalities. They bound `log₂ β` to a
hundredth of a bit, `log₂ q` to a hundredth of a bit and `log₂ δ(b)` to
`10⁻⁶`. The values of `δ` are tabulated in `logDelta6`. They are
numerical constants computed outside Lean, and no theorem relates them
to the real function.

These are estimates in a heuristic cost model. They are not reductions,
and they are not lower bounds on the cost of an attack.
-/

namespace Spliff.HardnessEstimates

open Spliff.SinterVerifier.Splf60V2 Spliff.FastHidingPcs Spliff.WholeSystemSecurity
open PositiveConeGram.Extraction PositiveConeGram.SecurityReduction
open Spliff.SingleRingZeroBridge (P60)

set_option autoImplicit false

/-- `⌊10⁶ · log₂ δ(b)⌋` at the block sizes used in this file, and zero
elsewhere. A zero entry satisfies neither `Unreached` nor `Reached`. -/
def logDelta6 (b : Nat) : Nat :=
  ([(304, 6908), (306, 6877), (401, 5723), (403, 5704), (426, 5488), (428, 5470),
    (477, 5069), (479, 5054), (484, 5017), (486, 5002), (490, 4973), (492, 4959),
    (505, 4868), (506, 4861), (507, 4854), (508, 4847), (540, 4640), (541, 4634),
    (784, 3534), (786, 3527), (872, 3264), (875, 3256), (958, 3041), (960, 3036)].lookup b).getD 0

/-- Block size `b` does not reach the squared radius `sq` on a key with
`n` equations modulo `q`. Here `a / 100` is an upper bound on `log₂ √sq`
and `t / 100` a lower bound on `log₂ q`. -/
abbrev Unreached (n q sq b : Nat) : Prop :=
  ∃ a t, sq ^ 50 < 2 ^ a ∧ 2 ^ t < q ^ 100 ∧ a * a * 10000 < 4 * n * t * logDelta6 b

/-- Block size `b` reaches the squared radius `sq`. Here `a / 100` is a
lower bound on `log₂ √sq` and `t / 100` an upper bound on `log₂ q`. -/
abbrev Reached (n q sq b : Nat) : Prop :=
  ∃ a t, 2 ^ a ≤ sq ^ 50 ∧ q ^ 100 ≤ 2 ^ t ∧ 0 < logDelta6 b ∧
    4 * n * t * (logDelta6 b + 1) ≤ a * a * 10000

/-- A floor for one radius holds for every smaller radius on the same key. -/
theorem Unreached.mono {n q sq sq' b : Nat} (le : sq' ≤ sq) (h : Unreached n q sq b) :
    Unreached n q sq' b := by
  obtain ⟨a, t, radius, rest⟩ := h
  exact ⟨a, t, Nat.lt_of_le_of_lt (Nat.pow_le_pow_left le 50) radius, rest⟩

/-- Squared collision radius of a terminal key. Two accepted responses
for each of two challenge pairs give a kernel vector of norm at most
`8 · cOp · √B`, where `B = 2 (width + rank) · 64 · 2^(2k)` is the
verifier's bound on one response. `width` counts every column before
the identity block, including the bank. -/
def terminalSq (cOp width rank k : Nat) : Nat :=
  (8 * cOp) ^ 2 * (2 * (width + rank) * 64 * 2 ^ (2 * k))

/-- Squared norm bound of the difference of two accepted responses. -/
def rewoundSq (width rank k : Nat) : Nat :=
  4 * (2 * (width + rank) * 64 * 2 ^ (2 * k))

theorem terminalSq_mono {cOp width width' rank k : Nat} (le : width' ≤ width) :
    terminalSq cOp width' rank k ≤ terminalSq cOp width rank k := by
  unfold terminalSq
  exact Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _
    (Nat.mul_le_mul_left _ (Nat.add_le_add_right le _))))

/-! ## Direct terminal keys -/

/-- A direct opening of 256 data rings and the bank of a relation
without sumcheck rounds. -/
def directTerminalSq (tag : Nat) : Nat :=
  terminalSq (profileMaxOp tag) (256 + bankWidth tag 0) (profileRank tag) (profileRiceK tag)

def directFloor (tag : Nat) : Nat :=
  if tag = 1 then 490 else if tag = 2 then 484 else 505

/-- Direct terminal keys of ranks 22, 24, 26 and 26 at the collision
radius `8 · cOp · √B` of a 256-ring opening. Block sizes 490, 484, 505
and 505 do not reach it (`0.265 b` is 129.8, 128.2, 133.8 and 133.8),
and each of them plus two does. The budget covers the direct entry of
the key table. Root-Hermite estimate, not a reduction. -/
theorem direct_terminal_root_hermite_bracket (tag : Nat) (lo : 1 ≤ tag) (hi : tag ≤ 4) :
    keyDim (terminalKey tag) = 64 * profileRank tag ∧ keyModulus (terminalKey tag) = P60 ∧
    betaExtractedSq (terminalKey tag) ≤ directTerminalSq tag ∧
    Unreached (keyDim (terminalKey tag)) P60 (directTerminalSq tag) (directFloor tag) ∧
    Reached (keyDim (terminalKey tag)) P60 (directTerminalSq tag) (directFloor tag + 2) := by
  have cases : tag = 1 ∨ tag = 2 ∨ tag = 3 ∨ tag = 4 := by omega
  rcases cases with rfl | rfl | rfl | rfl
  · exact ⟨by decide +kernel, by decide +kernel, by decide +kernel,
      ⟨4097, 5999, by decide +kernel⟩, ⟨4096, 6000, by decide +kernel⟩⟩
  · exact ⟨by decide +kernel, by decide +kernel, by decide +kernel,
      ⟨4298, 5999, by decide +kernel⟩, ⟨4297, 6000, by decide +kernel⟩⟩
  · exact ⟨by decide +kernel, by decide +kernel, by decide +kernel,
      ⟨4407, 5999, by decide +kernel⟩, ⟨4406, 6000, by decide +kernel⟩⟩
  · exact ⟨by decide +kernel, by decide +kernel, by decide +kernel,
      ⟨4407, 5999, by decide +kernel⟩, ⟨4406, 6000, by decide +kernel⟩⟩

/-- The same floors for every direct opening of at most 256 data rings. -/
theorem direct_terminal_root_hermite_floor (tag data : Nat) (lo : 1 ≤ tag) (hi : tag ≤ 4)
    (small : data ≤ 256) :
    Unreached (64 * profileRank tag) P60
      (terminalSq (profileMaxOp tag) (data + bankWidth tag 0) (profileRank tag) (profileRiceK tag))
      (directFloor tag) := by
  obtain ⟨dim, _, _, floor, _⟩ := direct_terminal_root_hermite_bracket tag lo hi
  rw [dim] at floor
  exact floor.mono (terminalSq_mono (Nat.add_le_add_right small _))

/-! ## Folded terminal keys -/

def foldedFloor (tag : Nat) : Nat :=
  if tag = 1 then 401 else if tag = 2 then 426 else 477

/-- Folded receipts open the 1152-ring column and the bank under the
terminal key of the same tag, at Rice parameter 26. At the collision
radius `8 · cOp · √B` block sizes 401, 426, 477 and 477 do not reach
the budget (`0.265 b` is 106.2, 112.8, 126.4 and 126.4), and each of
them plus two does. The budget is `terminalSq` at the deployed width
and rank, so another width or rank is an instance of the same
function. Root-Hermite estimate, not a reduction. -/
theorem folded_terminal_root_hermite_bracket (tag : Nat) (lo : 1 ≤ tag) (hi : tag ≤ 4) :
    Radix.foldedTerminalSq tag =
      terminalSq (profileMaxOp tag) (LEAF_RINGS_STEPPED + bankWidth tag 0) (profileRank tag) 26 ∧
    Unreached (64 * profileRank tag) P60 (Radix.foldedTerminalSq tag) (foldedFloor tag) ∧
    Reached (64 * profileRank tag) P60 (Radix.foldedTerminalSq tag) (foldedFloor tag + 2) := by
  have cases : tag = 1 ∨ tag = 2 ∨ tag = 3 ∨ tag = 4 := by omega
  rcases cases with rfl | rfl | rfl | rfl
  · exact ⟨rfl, ⟨4395, 5999, by decide +kernel⟩, ⟨4394, 6000, by decide +kernel⟩⟩
  · exact ⟨rfl, ⟨4495, 5999, by decide +kernel⟩, ⟨4494, 6000, by decide +kernel⟩⟩
  · exact ⟨rfl, ⟨4497, 5999, by decide +kernel⟩, ⟨4496, 6000, by decide +kernel⟩⟩
  · exact ⟨rfl, ⟨4497, 5999, by decide +kernel⟩, ⟨4496, 6000, by decide +kernel⟩⟩

/-! ## Leaf commitment key -/

/-- Difference of two accepted folded responses. Its leading 1152 rings
are the column that the leaf key maps. -/
def leafRewoundSq (tag : Nat) : Nat :=
  rewoundSq (LEAF_RINGS_STEPPED + bankWidth tag 0) (profileRank tag) 26

/-- The rank-12 key that commits the leaf columns, at the norm of the
difference of two accepted terminal responses. The terminal bounds the
auxiliary rings and the low remainders of the column by nothing
smaller. Block size 304 does not reach that radius (`0.265 b` is 80.5)
and block size 306 does. The radius is `rewoundSq` at the deployed
width and terminal rank. Root-Hermite estimate, not a reduction. -/
theorem leaf_key_rewound_root_hermite_bracket (tag : Nat) (lo : 1 ≤ tag) (hi : tag ≤ 4) :
    keyDim .pcsUniversal12 = 64 * PCS_RANK_FAST ∧ keyModulus .pcsUniversal12 = P60 ∧
    (8 * profileMaxOp tag) ^ 2 * leafRewoundSq tag = 4 * Radix.foldedTerminalSq tag ∧
    Unreached (keyDim .pcsUniversal12) P60 (leafRewoundSq tag) 304 ∧
    Reached (keyDim .pcsUniversal12) P60 (leafRewoundSq tag) 306 := by
  have cases : tag = 1 ∨ tag = 2 ∨ tag = 3 ∨ tag = 4 := by omega
  rcases cases with rfl | rfl | rfl | rfl
  · exact ⟨by decide +kernel, rfl, by decide +kernel,
      ⟨3563, 5999, by decide +kernel⟩, ⟨3562, 6000, by decide +kernel⟩⟩
  · exact ⟨by decide +kernel, rfl, by decide +kernel,
      ⟨3563, 5999, by decide +kernel⟩, ⟨3562, 6000, by decide +kernel⟩⟩
  · exact ⟨by decide +kernel, rfl, by decide +kernel,
      ⟨3565, 5999, by decide +kernel⟩, ⟨3564, 6000, by decide +kernel⟩⟩
  · exact ⟨by decide +kernel, rfl, by decide +kernel,
      ⟨3565, 5999, by decide +kernel⟩, ⟨3564, 6000, by decide +kernel⟩⟩

/-! ## Stage-one key -/

/-- The folded B4 parameters at 1024 columns and `M = 2^20`. -/
def stage1Params : GramParams := Spliff.ConfidenceTheorems.deployedB4GramParams 1024

/-- The stage-one key of rank 6 over the degree-256 ring, 1536
equations modulo the product of the two B4 primes. At the consistency
radius `betaConsUncond` block size 540 does not reach (`0.265 b` is
143.1) and 541 does. At the uniqueness radius `betaUniq` block size 958
does not reach. At the larger radius of the key table block size 506
does not reach (`0.265 b` is 134.0) and 508 does. Root-Hermite
estimate, not a reduction. -/
theorem stage1_rank6_root_hermite_bracket :
    stage1Params.d * stage1Params.kappa = keyDim .stage1B4Rank6 ∧
    stage1Params.q = keyModulus .stage1B4Rank6 ∧
    Unreached (keyDim .stage1B4Rank6) stage1Params.q ((betaConsUncond stage1Params).toNat ^ 2) 540 ∧
    Reached (keyDim .stage1B4Rank6) stage1Params.q ((betaConsUncond stage1Params).toNat ^ 2) 541 ∧
    Unreached (keyDim .stage1B4Rank6) stage1Params.q ((betaUniq stage1Params).toNat ^ 2) 958 ∧
    Reached (keyDim .stage1B4Rank6) stage1Params.q ((betaUniq stage1Params).toNat ^ 2) 960 ∧
    (betaConsUncond stage1Params).toNat ^ 2 ≤ betaExtractedSq .stage1B4Rank6 ∧
    Unreached (keyDim .stage1B4Rank6) stage1Params.q (betaExtractedSq .stage1B4Rank6) 506 ∧
    Reached (keyDim .stage1B4Rank6) stage1Params.q (betaExtractedSq .stage1B4Rank6) 508 := by
  exact ⟨by decide +kernel, by decide +kernel,
    ⟨4200, 6189, by decide +kernel⟩, ⟨4199, 6190, by decide +kernel⟩,
    ⟨3400, 6189, by decide +kernel⟩, ⟨3399, 6190, by decide +kernel⟩,
    by decide +kernel,
    ⟨4298, 6189, by decide +kernel⟩, ⟨4297, 6190, by decide +kernel⟩⟩

/-! ## Block commitment key -/

/-- The rank-12 block key at the collision bound of the stepped
extraction, `2 · 32768 + 512` per coefficient. Over the 8192 columns of
the wide layers block size 784 does not reach (`0.265 b` is 207.7) and
786 does. Over the 2048 columns of a tree stripe block size 872 does
not reach (`0.265 b` is 231.0) and 875 does. Root-Hermite estimate,
not a reduction. -/
theorem pcs_rank12_root_hermite_bracket :
    keyDim .pcsUniversal12 = 64 * PCS_RANK_FAST ∧ keyModulus .pcsUniversal12 = P60 ∧
    betaInfExtracted .pcsUniversal12 = 2 * 32768 + 512 ∧
    betaExtractedSq .pcsUniversal12 = R_BLK_STEPPED * 64 * (2 * 32768 + 512) ^ 2 ∧
    Unreached (keyDim .pcsUniversal12) P60 (betaExtractedSq .pcsUniversal12) 784 ∧
    Reached (keyDim .pcsUniversal12) P60 (betaExtractedSq .pcsUniversal12) 786 ∧
    Unreached (keyDim .pcsUniversal12) P60 (R_BLK_FAST * 64 * (2 * 32768 + 512) ^ 2) 872 ∧
    Reached (keyDim .pcsUniversal12) P60 (R_BLK_FAST * 64 * (2 * 32768 + 512) ^ 2) 875 := by
  exact ⟨by decide +kernel, rfl, by decide +kernel, by decide +kernel,
    ⟨2552, 5999, by decide +kernel⟩, ⟨2551, 6000, by decide +kernel⟩,
    ⟨2452, 5999, by decide +kernel⟩, ⟨2451, 6000, by decide +kernel⟩⟩

end Spliff.HardnessEstimates

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.HardnessEstimates.Unreached.mono
  Spliff.HardnessEstimates.terminalSq_mono
  Spliff.HardnessEstimates.direct_terminal_root_hermite_bracket
  Spliff.HardnessEstimates.direct_terminal_root_hermite_floor
  Spliff.HardnessEstimates.folded_terminal_root_hermite_bracket
  Spliff.HardnessEstimates.leaf_key_rewound_root_hermite_bracket
  Spliff.HardnessEstimates.stage1_rank6_root_hermite_bracket
  Spliff.HardnessEstimates.pcs_rank12_root_hermite_bracket
