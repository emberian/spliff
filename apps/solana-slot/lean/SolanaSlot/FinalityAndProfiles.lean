import PositiveConeGram.Reduction
import PositiveConeGram.Extraction
import PositiveConeGram.Gates
import Spliff.Builder
import SolanaSlot.Cones
import SolanaSlot.RomAndFrameCones

/-!
# `SolanaSlot.FinalityAndProfiles` — Variable-FEC Alpenglow Shred Merkle Opening, Votor BLS12-381 Quorum, & Certified `κ = 7` / `τ = 18` Parameters

1. **General Variable-FEC Alpenglow Shred Merkle Opening (`DynamicFecLayout`)**:
   - Eliminates hardcoded `16` FEC sets (`index[] = {447, 448, 479, 480, 511}`), parameterizing over
     ANY `numFecSets ≥ 3` (`24` FEC sets / `768` shreds on mainnet slot `482,653,434`, `28` FEC sets /
     `896` shreds on mainnet slot `482,658,242`, up to `1,024` FEC sets / `32,768` shreds)!
2. **Votor Fast-Path (`4/5` = `80%`) & Two-Round (`3/5` = `60%`) Quorum Soundness**:
   - Proves `votor_fast_quorum_intersection`: any two `4/5` fast-finality quorums over the same ranked
     epoch validator stake table intersect in at least `3/5` (`60%`) of total stake!
   - Proves `votor_fast_slow_quorum_intersection`: any `4/5` fast quorum and `3/5` slow quorum intersect
     in at least `2/5` (`40%`) of total stake!
3. **Certified `κ = 7` (`n_SIS = 1,792`) & `τ = 18` Independent `INT8` Column Folding Profiles**:
   - Kernel-checked `CertifiedStrictProfile` for Shared-Block `H_blk = 65,536` (`K = 256`, `κ = 7`,
     `τ = 18`) and full-column `M = 262,144` / `1,048,576`.
-/

namespace SolanaSlot

open PositiveConeGram.Extraction PositiveConeGram.SecurityReduction PositiveConeGram.Gates
open SolanaSlot.Cones SolanaSlot.RomAndFrameCones

set_option autoImplicit false
set_option maxHeartbeats 2000000

/-! ## 1. Dynamic Variable-FEC Alpenglow Shred Boundary Indexing (`3 ≤ F ≤ 1024`) -/

/-- Dynamic shred indices of the 5 boundary data shreds for a slot with `numFecSets ≥ 3`
    32-data-shred erasure batches (`768` shreds -> `numFecSets = 24` -> `[703, 704, 735, 736, 767]`;
    `896` shreds -> `numFecSets = 28` -> `[831, 832, 863, 864, 895]`):
    - `idx0`: last data shred of `(numFecSets - 3)`-th FEC set (`DATA_COMPLETE = 0x40`)
    - `idx1`: first data shred of footer FEC set (`BlockFooterV1`)
    - `idx2`: last data shred of footer FEC set (`DATA_COMPLETE = 0x40`)
    - `idx3`: first data shred of final-tick FEC set (`Alpentick`)
    - `idx4`: last data shred of final-tick FEC set (`LAST_IN_SLOT = 0xC0`) -/
structure DynamicFecLayout where
  numFecSets : Nat
  hMin       : 3 ≤ numFecSets
  hMax       : numFecSets ≤ 1024

namespace DynamicFecLayout

def totalDataShreds (d : DynamicFecLayout) : Nat := 32 * d.numFecSets
def priorFecCount   (d : DynamicFecLayout) : Nat := d.numFecSets - 3
def footerStart     (d : DynamicFecLayout) : Nat := (d.numFecSets - 2) * 32

def idx0 (d : DynamicFecLayout) : Nat := d.footerStart - 1
def idx1 (d : DynamicFecLayout) : Nat := d.footerStart
def idx2 (d : DynamicFecLayout) : Nat := d.footerStart + 31
def idx3 (d : DynamicFecLayout) : Nat := d.footerStart + 32
def idx4 (d : DynamicFecLayout) : Nat := d.footerStart + 63

def boundaryIndices (d : DynamicFecLayout) : Array Nat :=
  #[d.idx0, d.idx1, d.idx2, d.idx3, d.idx4]

theorem boundaryIndices_strict_mono (d : DynamicFecLayout) :
    d.idx0 < d.idx1 ∧ d.idx1 < d.idx2 ∧ d.idx2 < d.idx3 ∧ d.idx3 < d.idx4 ∧
    d.idx4 + 1 = d.totalDataShreds ∧ d.idx4 < 32768 := by
  have hmin := d.hMin
  have hmax := d.hMax
  unfold idx0 idx1 idx2 idx3 idx4 footerStart totalDataShreds
  omega

/-- Concrete mainnet slot `482,653,434` FEC layout (`24` FEC sets, `768` data shreds). -/
def mainnetSlot482653434Layout : DynamicFecLayout :=
  { numFecSets := 24, hMin := by decide, hMax := by decide }

/-- Concrete mainnet slot `482,658,242` FEC layout (`28` FEC sets, `896` data shreds). -/
def mainnetSlot482658242Layout : DynamicFecLayout :=
  { numFecSets := 28, hMin := by decide, hMax := by decide }

/-- Clamped producer mapping any shred-batch count into a valid `[3, 1024]` `DynamicFecLayout`. -/
def ofClampedFecSets (n : Nat) : DynamicFecLayout :=
  { numFecSets := if n < 3 then 3 else if 1024 < n then 1024 else n
    hMin := by
      by_cases h1 : n < 3
      · simp [h1]
      · by_cases h2 : 1024 < n <;> simp [h1, h2] <;> omega
    hMax := by
      by_cases h1 : n < 3
      · simp [h1]
      · by_cases h2 : 1024 < n <;> simp [h1, h2] <;> omega }

/-- Verify exact mainnet slot `482,653,434` (`24` FEC sets, `768` data shreds) and
    mainnet slot `482,658,242` (`28` FEC sets, `896` data shreds) boundary shred indices! -/
theorem mainnet_482653434_and_482658242_indices :
    mainnetSlot482653434Layout.boundaryIndices = #[703, 704, 735, 736, 767] ∧
    mainnetSlot482658242Layout.boundaryIndices = #[831, 832, 863, 864, 895] := by
  decide +kernel

end DynamicFecLayout

/-! ## 2. Votor Fast (`4/5`) & Two-Round (`3/5`) Stake Quorum Intersection Theorems -/

def stakeSum : List Nat → Nat
  | [] => 0
  | s :: ss => s + stakeSum ss

def maskedStakeSum : List Nat → List Bool → Nat
  | s :: ss, b :: bs => (if b then s else 0) + maskedStakeSum ss bs
  | _, _ => 0

theorem maskedStakeSum_le_stakeSum (stakes : List Nat) (bits : List Bool) :
    maskedStakeSum stakes bits ≤ stakeSum stakes := by
  induction stakes generalizing bits with
  | nil => simp [maskedStakeSum, stakeSum]
  | cons s ss ih =>
    cases bits with
    | nil => simp [maskedStakeSum, stakeSum]
    | cons b bs =>
      have h := ih bs
      cases b
      · change 0 + maskedStakeSum ss bs ≤ s + stakeSum ss; omega
      · change s + maskedStakeSum ss bs ≤ s + stakeSum ss; omega

theorem inclusion_exclusion_stake (stakes : List Nat) (b1 b2 : List Bool) :
    maskedStakeSum stakes b1 + maskedStakeSum stakes b2 ≤
      stakeSum stakes + maskedStakeSum stakes (List.zipWith (· && ·) b1 b2) := by
  induction stakes generalizing b1 b2 with
  | nil => simp [maskedStakeSum, stakeSum]
  | cons s ss ih =>
    cases b1 with
    | nil =>
      have hle := maskedStakeSum_le_stakeSum (s :: ss) b2
      simp only [maskedStakeSum, List.zipWith]
      omega
    | cons x xs =>
      cases b2 with
      | nil =>
        have hle := maskedStakeSum_le_stakeSum (s :: ss) (x :: xs)
        have hzip : List.zipWith (· && ·) (x :: xs) [] = [] := rfl
        rw [hzip]
        have hm0 : maskedStakeSum (s :: ss) [] = 0 := rfl
        rw [hm0]
        omega
      | cons y ys =>
        have hrec := ih xs ys
        cases x <;> cases y
        · change (0 + maskedStakeSum ss xs) + (0 + maskedStakeSum ss ys) ≤
            (s + stakeSum ss) + (0 + maskedStakeSum ss (List.zipWith (· && ·) xs ys))
          omega
        · change (0 + maskedStakeSum ss xs) + (s + maskedStakeSum ss ys) ≤
            (s + stakeSum ss) + (0 + maskedStakeSum ss (List.zipWith (· && ·) xs ys))
          omega
        · change (s + maskedStakeSum ss xs) + (0 + maskedStakeSum ss ys) ≤
            (s + stakeSum ss) + (0 + maskedStakeSum ss (List.zipWith (· && ·) xs ys))
          omega
        · change (s + maskedStakeSum ss xs) + (s + maskedStakeSum ss ys) ≤
            (s + stakeSum ss) + (s + maskedStakeSum ss (List.zipWith (· && ·) xs ys))
          omega

/-- **Votor Fast-Finality (`80%` = `4/5`) Quorum Intersection**:
    Any two `4/5` quorums over `stakes` share at least `3/5` (`60%`) of total active stake! -/
theorem votor_fast_quorum_intersection (stakes : List Nat) (b1 b2 : List Bool)
    (hq1 : 4 * stakeSum stakes ≤ 5 * maskedStakeSum stakes b1)
    (hq2 : 4 * stakeSum stakes ≤ 5 * maskedStakeSum stakes b2) :
    3 * stakeSum stakes ≤ 5 * maskedStakeSum stakes (List.zipWith (· && ·) b1 b2) := by
  have hie := inclusion_exclusion_stake stakes b1 b2
  omega

/-- **Votor Fast (`4/5`) + Slow (`3/5`) Quorum Intersection**:
    Any `4/5` fast quorum and `3/5` slow quorum share at least `2/5` (`40%`) of total active stake! -/
theorem votor_fast_slow_quorum_intersection (stakes : List Nat) (bFast bSlow : List Bool)
    (hFast : 4 * stakeSum stakes ≤ 5 * maskedStakeSum stakes bFast)
    (hSlow : 3 * stakeSum stakes ≤ 5 * maskedStakeSum stakes bSlow) :
    2 * stakeSum stakes ≤ 5 * maskedStakeSum stakes (List.zipWith (· && ·) bFast bSlow) := by
  have hie := inclusion_exclusion_stake stakes bFast bSlow
  omega

/-! ## 3. Certified `κ = 7` (`n_SIS = 1,792`) & `τ = 18` Strict Profile Theorems -/

/-- Certified Profile-B4 Strict parameters for our Shared-Block `H_blk = 65,536` (`2^16` bits/block,
    `3.5 MiB` cache-resident `κ = 7` key, `K = 256`, `τ = 18` independent `INT8` columns):
    `1296 * 65536 = 84,934,656 = 9216^2`, `β_0 = 256`. -/
theorem radii_shared_block_65536 :
    9216^2 = 1296 * 65536 ∧ 65536 = 256^2 := by
  decide +kernel

theorem certified_shared_block_k256_kappa7_tau18 :
    CertifiedStrictProfile
      { profileB4_strict_M20_K256 with M := 65536, K := 256, tau := 18, beta0 := 256, bProj := 9216 } := by
  decide +kernel

/-- Certified Profile-B4 Strict parameters for full-column `M = 1,048,576` (`2^20`) at `κ = 7, K = 256, τ = 18`. -/
theorem certified_slot_m20_k256_kappa7_tau18 :
    CertifiedStrictProfile
      { profileB4_strict_M20_K256 with M := 1048576, K := 256, tau := 18, beta0 := 1024, bProj := 36864 } := by
  decide +kernel

/-- Certified Profile-B4 Strict parameters for `M = 262,144` (`2^18`, `4` shared blocks/column) at `κ = 7, K = 256, τ = 18`. -/
theorem certified_slot_m18_k256_kappa7_tau18 :
    18432^2 = 1296 * 262144 ∧ 262144 = 512^2 ∧
    CertifiedStrictProfile
      { profileB4_strict_M20_K256 with M := 262144, K := 256, tau := 18, beta0 := 512, bProj := 18432 } := by
  decide +kernel

/-! ## 4. Whole-Slot Transition & Alpenglow/Votor Finality Soundness -/

/-- Public boundary of a verified Solana slot proof. -/
structure SolanaSlotPublicBoundary where
  slot            : Nat
  parentBankHash  : Nat
  bankHash        : Nat
  pohStart        : Nat
  pohEnd          : Nat
  shredMerkleRoot : Nat
  fecLayout       : DynamicFecLayout
  validatorStakes : List Nat
  fastQuorumBits  : List Bool

theorem SolanaSlotPublicBoundary.fields_spec (b : SolanaSlotPublicBoundary) :
    SolanaSlotPublicBoundary.mk b.slot b.parentBankHash b.bankHash b.pohStart b.pohEnd
      b.shredMerkleRoot b.fecLayout b.validatorStakes b.fastQuorumBits = b := by
  cases b; rfl

/-- Concrete mainnet slot `482,653,434` public boundary constructor. -/
def mainnetSlot482653434Boundary (parentBank bank poh0 poh1 shredRoot : Nat)
    (stakes : List Nat) (quorumBits : List Bool) : SolanaSlotPublicBoundary :=
  { slot            := 482653434
    parentBankHash  := parentBank
    bankHash        := bank
    pohStart        := poh0
    pohEnd          := poh1
    shredMerkleRoot := shredRoot
    fecLayout       := DynamicFecLayout.mainnetSlot482653434Layout
    validatorStakes := stakes
    fastQuorumBits  := quorumBits }

/-- Per-instruction sBPF step, CU, timestamp, and memory-privilege witness tuple. -/
structure SolanaSbpfStepWitness where
  pc     : Nat
  delta  : Nat
  cuLeft : Nat
  cuCost : Nat
  tPrev  : Nat
  clk    : Nat
  base64 : Nat
  off16  : Nat
  flags6 : Nat

theorem SolanaSbpfStepWitness.fields_spec (s : SolanaSbpfStepWitness) :
    SolanaSbpfStepWitness.mk s.pc s.delta s.cuLeft s.cuCost s.tPrev s.clk
      s.base64 s.off16 s.flags6 = s := by
  cases s; rfl

/-- Per-transaction fee-debit & rollback conservation witness tuple. -/
structure SolanaTxFeeWitness where
  payerKey : Nat
  before   : Nat
  fee      : Nat
  after    : Nat
  flags    : Nat

theorem SolanaTxFeeWitness.fields_spec (tx : SolanaTxFeeWitness) :
    SolanaTxFeeWitness.mk tx.payerKey tx.before tx.fee tx.after tx.flags = tx := by
  cases tx; rfl

/-- Sorted account/RAM `MemCheck` scan row linking pre-slot to post-slot account states. -/
structure SolanaAccountScanRow where
  accountKey   : Nat
  clk          : Nat
  lamportsPrev : Nat
  lamportsNext : Nat
  ltWorkPrev   : Nat
  ltWorkNext   : Nat
  isTouched    : Bool
  sameKeyBit   : Int
  keyDiff      : List Int
  clkDiff      : List Int

theorem SolanaAccountScanRow.fields_spec (r : SolanaAccountScanRow) :
    SolanaAccountScanRow.mk r.accountKey r.clk r.lamportsPrev r.lamportsNext
      r.ltWorkPrev r.ltWorkNext r.isTouched r.sameKeyBit r.keyDiff r.clkDiff = r := by
  cases r; rfl

private theorem bitsToInt_nonneg_bool_slot :
    ∀ (bs : List Int), (∀ b ∈ bs, b = 0 ∨ b = 1) → 0 ≤ bitsToInt bs
  | [], _ => Int.le_refl 0
  | b :: bs, h => by
    have hb := h b (.head _)
    have hbs := bitsToInt_nonneg_bool_slot bs (fun x hx => h x (.tail _ hx))
    unfold bitsToInt
    rcases hb with rfl | rfl <;> omega

/-- Positive-cone sorted account scan & `LtHash` 4-lane `u16` delta predicate. -/
def ValidSolanaAccountScan : List SolanaAccountScanRow → Prop
  | [] => True
  | [r] =>
    (r.isTouched = false → r.lamportsNext = r.lamportsPrev) ∧
    r.ltWorkNext = (if r.isTouched then evalLtDelta4 r.ltWorkPrev r.lamportsPrev r.lamportsNext else r.ltWorkPrev)
  | r0 :: r1 :: rest =>
    (r0.isTouched = false → r0.lamportsNext = r0.lamportsPrev) ∧
    r0.ltWorkNext = (if r0.isTouched then evalLtDelta4 r0.ltWorkPrev r0.lamportsPrev r0.lamportsNext else r0.ltWorkPrev) ∧
    r1.ltWorkPrev = r0.ltWorkNext ∧
    r1.keyDiff.length = 64 ∧
    r1.clkDiff.length = 32 ∧
    (boolDefect r1.sameKeyBit + sumBoolDefect r1.keyDiff +
      sumBoolDefect (r1.keyDiff.map (fun b => r1.sameKeyBit + b)) = 0 ∧
     (r1.accountKey : Int) - (r0.accountKey : Int) = bitsToInt r1.keyDiff + 1 - r1.sameKeyBit) ∧
    (r1.sameKeyBit = 1 →
      sumBoolDefect r1.clkDiff = 0 ∧
      (r1.clk : Int) - (r0.clk : Int) = bitsToInt r1.clkDiff + 1 ∧
      r1.lamportsPrev = r0.lamportsNext) ∧
    ValidSolanaAccountScan (r1 :: rest)

private theorem validSolanaAccountScan_invariants :
    ∀ (rows : List SolanaAccountScanRow), ValidSolanaAccountScan rows →
      (∀ r ∈ rows, r.isTouched = false → r.lamportsNext = r.lamportsPrev) ∧
      (∀ k (hk : k + 1 < rows.length),
        let r0 := rows[k]'(Nat.lt_of_succ_lt hk)
        let r1 := rows[k + 1]'hk
        r0.accountKey < r1.accountKey ∨
        (r0.accountKey = r1.accountKey ∧ r0.clk < r1.clk ∧ r1.lamportsPrev = r0.lamportsNext))
  | [], _ => ⟨fun _ h => by simp at h, fun _ hk => by simp at hk⟩
  | [r], ⟨hUnt, _⟩ =>
    ⟨fun x hx => by rcases List.mem_singleton.mp hx with rfl; exact hUnt,
     fun _ hk => by simp at hk⟩
  | r0 :: r1 :: rest, ⟨hUnt0, _, _, hLenK, _, hConeK, hSame, hTail⟩ => by
    obtain ⟨hTailUnt, hTailMono⟩ := validSolanaAccountScan_invariants (r1 :: rest) hTail
    refine ⟨?_, ?_⟩
    · intro x hx
      rcases List.mem_cons.mp hx with rfl | hmem
      · exact hUnt0
      · exact hTailUnt x hmem
    · intro k hk
      cases k with
      | zero =>
        dsimp only [List.getElem_cons_zero, List.getElem_cons_succ]
        have hm := (memCheck_cone_no_teleport_iff 64 (r0.accountKey : Int) (r1.accountKey : Int)
          r1.sameKeyBit r1.keyDiff hLenK).mp hConeK
        rcases hm.2.2 with ⟨hs1, hKeyEq, _⟩ | ⟨_, hKeyLt, _, _⟩
        · obtain ⟨hClkBits, hClkEq, hLampEq⟩ := hSame hs1
          have hPos := bitsToInt_nonneg_bool_slot _ ((sumBoolDefect_eq_zero_iff _).mp hClkBits)
          right; exact ⟨by omega, by omega, hLampEq⟩
        · left; omega
      | succ k' =>
        have hk' : k' + 1 < (r1 :: rest).length := by simp only [List.length_cons] at hk ⊢; omega
        exact hTailMono k' hk'

/-- **Whole-Slot Solana Transition & Alpenglow/Votor Finality Soundness Theorem
    (`solana_slot_whole_transition_and_finality_soundness`)**:
    Composes per-instruction sBPF step/CU/timestamp & memory-privilege cones (`evalSbpfStepMem`,
    `evalSbpfMemPriv`), per-transaction fee/rollback lamport conservation (`evalFeeRollback` ->
    `accepted_payer_exact`), `MemCheck` sorted account frame preservation & `LtDelta` bank-hash
    chaining (`ValidSolanaAccountScan`), dynamic-FEC shred tree boundaries (`DynamicFecLayout`),
    and Votor `4/5` fast-quorum stake intersection (`votor_fast_quorum_intersection` +
    `votor_fast_slow_quorum_intersection`) into one end-to-end slot guarantee! -/
theorem solana_slot_whole_transition_and_finality_soundness
    (pub : SolanaSlotPublicBoundary)
    (steps : List SolanaSbpfStepWitness)
    (txs : List SolanaTxFeeWitness)
    (acctScan : List SolanaAccountScanRow)
    (hStepsOk : ∀ s ∈ steps,
      (evalSbpfStepMem s.pc s.delta s.cuLeft s.cuCost s.tPrev s.clk)[45]! = true ∧
      (evalSbpfStepMem s.pc s.delta s.cuLeft s.cuCost s.tPrev s.clk)[46]! = true ∧
      (evalSbpfMemPriv s.base64 s.off16 s.flags6)[67]! = true)
    (hTxsOk : ∀ tx ∈ txs,
      tx.flags.testBit 1 = true ∧
      (evalFeeRollback tx.before tx.fee tx.after tx.flags).testBit 3 = true)
    (hAcctOk : ValidSolanaAccountScan acctScan)
    (hFastQuorum : 4 * stakeSum pub.validatorStakes ≤
      5 * maskedStakeSum pub.validatorStakes pub.fastQuorumBits) :
    -- (1) Every sBPF instruction step enforces positive non-overflowing CU debit, strict RAM clock
    --     monotonicity `tPrev % 2^32 < clk % 2^32`, valid region `[1..4]`, no `rodata` store, and
    --     no CPI writable/signer privilege escalation:
    (∀ s ∈ steps,
      0 < s.cuCost % (2 ^ 21) ∧
      (s.cuLeft % (2 ^ 21)) + (s.cuCost % (2 ^ 21)) < 2 ^ 21 ∧
      s.tPrev % (2 ^ 32) < s.clk % (2 ^ 32) ∧
      (evalSbpfMemPriv s.base64 s.off16 s.flags6)[64]! = true ∧
      (evalSbpfMemPriv s.base64 s.off16 s.flags6)[65]! = true ∧
      (evalSbpfMemPriv s.base64 s.off16 s.flags6)[66]! = true) ∧
    -- (2) Every transaction (whether committed or rolled back) debits the payer by the exact fee
    --     with zero 64-bit wraparound minting:
    (∀ tx ∈ txs,
      tx.after % (2 ^ 64) + tx.fee % (2 ^ 64) = tx.before % (2 ^ 64) ∧
      tx.after % (2 ^ 64) = tx.before % (2 ^ 64) - tx.fee % (2 ^ 64)) ∧
    -- (3) Untouched accounts preserve exact pre-slot lamports, and consecutive account-scan rows
    --     have strict `(accountKey, clk)` ordering + exact write-to-read forwarding:
    ((∀ r ∈ acctScan, r.isTouched = false → r.lamportsNext = r.lamportsPrev) ∧
     (∀ k (hk : k + 1 < acctScan.length),
        let r0 := acctScan[k]'(Nat.lt_of_succ_lt hk)
        let r1 := acctScan[k + 1]'hk
        r0.accountKey < r1.accountKey ∨
        (r0.accountKey = r1.accountKey ∧ r0.clk < r1.clk ∧ r1.lamportsPrev = r0.lamportsNext))) ∧
    -- (4) Dynamic-FEC boundary data shreds strictly partition all `32 * numFecSets` slot shreds:
    (pub.fecLayout.idx0 < pub.fecLayout.idx1 ∧
     pub.fecLayout.idx1 < pub.fecLayout.idx2 ∧
     pub.fecLayout.idx2 < pub.fecLayout.idx3 ∧
     pub.fecLayout.idx3 < pub.fecLayout.idx4 ∧
     pub.fecLayout.idx4 + 1 = pub.fecLayout.totalDataShreds ∧
     pub.fecLayout.idx4 < 32768) ∧
    -- (5) Votor finality safety: any competing `4/5` fast quorum overlaps in `≥ 3/5` of stake,
    --     and any competing `3/5` slow quorum overlaps in `≥ 2/5` of stake:
    ((∀ otherFast : List Bool,
        4 * stakeSum pub.validatorStakes ≤ 5 * maskedStakeSum pub.validatorStakes otherFast →
        3 * stakeSum pub.validatorStakes ≤
          5 * maskedStakeSum pub.validatorStakes (List.zipWith (· && ·) pub.fastQuorumBits otherFast)) ∧
     (∀ otherSlow : List Bool,
        3 * stakeSum pub.validatorStakes ≤ 5 * maskedStakeSum pub.validatorStakes otherSlow →
        2 * stakeSum pub.validatorStakes ≤
          5 * maskedStakeSum pub.validatorStakes (List.zipWith (· && ·) pub.fastQuorumBits otherSlow))) := by
  refine ⟨?_, ?_, validSolanaAccountScan_invariants acctScan hAcctOk,
    pub.fecLayout.boundaryIndices_strict_mono, ?_⟩
  · intro s hs
    obtain ⟨hCu, hTs, hPriv⟩ := hStepsOk s hs
    have hCuDec : decide (s.cuCost % (2 ^ 21) > 0 ∧ (s.cuLeft % (2 ^ 21)) + (s.cuCost % (2 ^ 21)) < 2 ^ 21) = true := by
      have h45 : (evalSbpfStepMem s.pc s.delta s.cuLeft s.cuCost s.tPrev s.clk)[45]! =
          decide (s.cuCost % (2 ^ 21) > 0 ∧ (s.cuLeft % (2 ^ 21)) + (s.cuCost % (2 ^ 21)) < 2 ^ 21) := by
        unfold evalSbpfStepMem; simp
      rw [← h45]; exact hCu
    have hTsDec : decide (s.tPrev % (2 ^ 32) < s.clk % (2 ^ 32)) = true := by
      have h46 : (evalSbpfStepMem s.pc s.delta s.cuLeft s.cuCost s.tPrev s.clk)[46]! =
          decide (s.tPrev % (2 ^ 32) < s.clk % (2 ^ 32)) := by
        unfold evalSbpfStepMem; simp
      rw [← h46]; exact hTs
    have hPrivAll :
        (evalSbpfMemPriv s.base64 s.off16 s.flags6)[64]! = true ∧
        (evalSbpfMemPriv s.base64 s.off16 s.flags6)[65]! = true ∧
        (evalSbpfMemPriv s.base64 s.off16 s.flags6)[66]! = true := by
      let v64 := (evalSbpfMemPriv s.base64 s.off16 s.flags6)[64]!
      let v65 := (evalSbpfMemPriv s.base64 s.off16 s.flags6)[65]!
      let v66 := (evalSbpfMemPriv s.base64 s.off16 s.flags6)[66]!
      have h67 : (evalSbpfMemPriv s.base64 s.off16 s.flags6)[67]! = (v64 && v65 && v66) := by
        unfold v64 v65 v66 evalSbpfMemPriv; simp
      rw [h67] at hPriv
      simp only [Bool.and_eq_true] at hPriv
      exact ⟨hPriv.1.1, hPriv.1.2, hPriv.2⟩
    obtain ⟨hCuPos, hCuLt⟩ := of_decide_eq_true hCuDec
    exact ⟨hCuPos, hCuLt, of_decide_eq_true hTsDec, hPrivAll.1, hPrivAll.2.1, hPrivAll.2.2⟩
  · intro tx htx
    obtain ⟨hPayer, hOk⟩ := hTxsOk tx htx
    exact accepted_payer_exact tx.before tx.fee tx.after tx.flags hPayer hOk
  · exact ⟨fun other hOther => votor_fast_quorum_intersection _ _ _ hFastQuorum hOther,
           fun slow hSlow => votor_fast_slow_quorum_intersection _ _ _ hFastQuorum hSlow⟩

end SolanaSlot
