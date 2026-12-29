import ZkEvm.ConeAbi
import Spliff.CommittedBus

namespace ZkEvm

open Spliff
open Lean.Grind
open PositiveConeGram.SchwartzZippel

set_option autoImplicit false

/-!
# `ZkEvm.BusSpec` — Single-Source Osaka zkEVM `CommittedBus` Port & Tuple Algebra

Defines the canonical domain-separated `BusChannel` taxonomy across all Osaka zkEVM tables, together
with base-`2^{16}` limb packing into `Fp3` polynomials `(tag + ∑_{i} limb_i · γ^{i+1})` and its
mechanized Schwartz–Zippel collision bound (`packTupleFp3_collision_le`).
-/

/-- Domain-separated bus channel tags across the Single-Source Osaka zkEVM. -/
inductive BusChannel where
  | bytecodeRomFetch   -- `(codeHash, pc) -> (op, isJumpdest, imm256)`
  | bytecodeSeq        -- sequential `(romRowIdx, codeHash, pc, pushRem, spongeId)`
  | rwTablePort        -- `(tag, ctxOrAddr, key, txId, clk, isWrite, valPrev, valCurr, isCold, origVal)`
  | rwTableSeq         -- sequential `(rwRowIdx, prevKeyTuple, prevValCurr, prevOrigVal)`
  | worldBoundary      -- `(isFinal, tag, addr, slotKey, value)` between `RwTable` and `MptRlp`
  | revertUndo         -- LIFO `(frameId, undoSeq, tag, addr, key, txId, valPrev, valCurr)`
  | callFramePort      -- `(frameId, parentId, caller, recipient, codeAddr, value, isStatic, gas, status, effRevert)`
  | callBufferByte     -- `(frameId, isReturn, byteIdx, byteVal)` connecting parent RAM <-> child calldata/returndata/precompiles
  | opcodeMetaLut      -- `(opByte, metaPackedBits)` static 256-entry Osaka table
  | aluMulDivMod       -- `(aluOp, a256, b256, m256, out256)`
  | expStepSeq         -- multi-row `(expId, bitIdx, baseSq, acc, expRem)`
  | keccakSpongePort   -- `(hashId, byteLen, digest256)`
  | keccakSpongeByte   -- `(hashId, byteIdx, byteVal)` streaming bytes from RAM / ROM / RLP into sponge
  | keccakSpongeSeq    -- sequential `(hashId, blockIdx, state1600)`
  | keccakPermPort     -- `(stateIn1600, stateOut1600)` between `KeccakSponge` and `Keccak-f[1600]`
  | sha256BlockPort    -- `(shaId, blockIdx, iv256, block512, out256)`
  | secp256k1Port      -- `(isTxOrAuth, enforceLowS, msgHash256, vBit, r256, s256, validBit, addr160)`
  | blsKzgPort         -- `(versionedHash256, z256, y256, comm384, proof384, validBit)`
  | mptChildBus        -- `(side, trieId, absPrefix, prefixLen, childDigest)` inside opened MPT
  | mptTerminalBus     -- `(trieId, isLeafTerm, absPrefixOrKey, prefixLen, digestOrValHash)` frame condition!
  | txReceiptSeq       -- sequential `(txIdx, cumGas, logsBloom2048, txRootAcc, rcptRootAcc)`
  | logBloomPort       -- `(txId, logSeq, addr160, topicCount, t0, t1, t2, t3, dataHash)`
  | blockhashWindow    -- `(blockNumber, blockHash256)` across the 256-block header chain
  | stepStateSeq       -- sequential `(frameId, txId, clk, pc, sp, gasLeft, memWords)`
  | stackRwPort        -- fast stack `(frameId, txId, stackIdx, clk, isWrite, val256)`
  | stackRwSeq         -- sequential `(frameId, txId, stackIdx, clk, valCurr)`
  | mul256Port         -- dedicated `(a256, b256, lo256, hi256)`
  | secpModPort        -- dedicated `(q256, dLo256, dHi256)`
  deriving Repr, DecidableEq

namespace BusChannel

def toNat : BusChannel → Nat
  | .bytecodeRomFetch => 1
  | .bytecodeSeq      => 2
  | .rwTablePort      => 3
  | .rwTableSeq       => 4
  | .worldBoundary    => 5
  | .revertUndo       => 6
  | .callFramePort    => 7
  | .callBufferByte   => 8
  | .opcodeMetaLut    => 9
  | .aluMulDivMod     => 10
  | .expStepSeq       => 11
  | .keccakSpongePort => 12
  | .keccakSpongeByte => 13
  | .keccakSpongeSeq  => 14
  | .keccakPermPort   => 15
  | .sha256BlockPort  => 16
  | .secp256k1Port    => 17
  | .blsKzgPort       => 18
  | .mptChildBus      => 19
  | .mptTerminalBus   => 20
  | .txReceiptSeq     => 21
  | .logBloomPort     => 22
  | .blockhashWindow  => 23
  | .stepStateSeq     => 24
  | .stackRwPort      => 25
  | .stackRwSeq       => 26
  | .mul256Port       => 27
  | .secpModPort      => 28

theorem toNat_inj {a b : BusChannel} (h : a.toNat = b.toNat) : a = b := by
  cases a <;> cases b <;> first | rfl | contradiction

theorem toNat_lt_p (c : BusChannel) : c.toNat < p := by
  cases c <;> decide

end BusChannel

/-- Evaluate a tuple `(tag, limbs)` as a univariate polynomial in `Fp3` at mixer `γ ∈ Fp3`:
    `P_{(tag, limbs)}(γ) = xs[0] + γ * (xs[1] + γ * (xs[2] + ...))`. -/
def evalTupleHorner : List Fp3 → Fp3 → Fp3
  | [], _ => 0
  | x :: xs, γ => x + γ * evalTupleHorner xs γ

def encodeBusEventFp3 (ch : BusChannel) (limbs16 : List Nat) (γ : Fp3) : Fp3 :=
  evalTupleHorner (Fp3.base (Fin.ofNat p ch.toNat) :: limbs16.map (fun w => Fp3.base (Fin.ofNat p w))) γ

theorem evalTupleHorner_degree (xs : List Fp3) : Degree xs.length (evalTupleHorner xs) := by
  induction xs with
  | nil => exact degree_const 0 0
  | cons x xs ih =>
    have h1 := degree_sub (degree_linear ih 0) (degree_const (xs.length + 1) (-x))
    have hfun : (fun γ => (γ - 0) * evalTupleHorner xs γ - -x) = evalTupleHorner (x :: xs) := by
      funext γ; simp only [evalTupleHorner]; grind only
    rwa [hfun] at h1

/-- Descending distinct nonzero points `(k + 1)` in `Fp ⊂ Fp3` for `0 ≤ k < n`. -/
private def nzFieldPts : Nat → List Fp3
  | 0 => []
  | k + 1 => Fp3.base (Fin.ofNat p (k + 1)) :: nzFieldPts k

private theorem nzFieldPts_length : ∀ n : Nat, (nzFieldPts n).length = n
  | 0 => rfl
  | k + 1 => by simp [nzFieldPts, nzFieldPts_length k]

private theorem nzFieldPts_val_bound :
    ∀ (n : Nat) (z : Fp3), z ∈ nzFieldPts n → ∃ j, j < n ∧ z = Fp3.base (Fin.ofNat p (j + 1))
  | 0, _, hz => by simp [nzFieldPts] at hz
  | k + 1, z, hz => by
    simp only [nzFieldPts, List.mem_cons] at hz
    rcases hz with rfl | hmem
    · exact ⟨k, Nat.lt_succ_self k, rfl⟩
    · obtain ⟨j, hj, rfl⟩ := nzFieldPts_val_bound k z hmem
      exact ⟨j, Nat.lt_succ_of_lt hj, rfl⟩

private theorem nzFieldPts_nodup : ∀ (n : Nat), n < p → (nzFieldPts n).Nodup
  | 0, _ => List.Pairwise.nil
  | k + 1, hlt => by
    simp only [nzFieldPts]
    apply List.nodup_cons.mpr
    refine ⟨?_, nzFieldPts_nodup k (by omega)⟩
    intro hmem
    obtain ⟨j, hj, heq⟩ := nzFieldPts_val_bound k _ hmem
    have hf : Fin.ofNat p (k + 1) = Fin.ofNat p (j + 1) := congrArg Fp3.a heq
    have hv : (k + 1) % p = (j + 1) % p := congrArg Fin.val hf
    rw [Nat.mod_eq_of_lt hlt, Nat.mod_eq_of_lt (by omega)] at hv
    omega

private theorem nzFieldPts_ne_zero {n : Nat} (hn : n < p) {z : Fp3}
    (hz : z ∈ nzFieldPts n) : z ≠ 0 := by
  obtain ⟨j, hj, rfl⟩ := nzFieldPts_val_bound n z hz
  intro h0
  have hf : Fin.ofNat p (j + 1) = (0 : Fp) := congrArg Fp3.a h0
  have hv : (j + 1) % p = 0 := congrArg Fin.val hf
  rw [Nat.mod_eq_of_lt (by omega)] at hv
  omega

/-- Two distinct equal-length `Fp3` coefficient lists (with `length < p`) define distinct
    polynomials over `Fp3`. -/
theorem exists_point_ne_of_list_ne :
    ∀ (xs ys : List Fp3), xs.length = ys.length → xs.length < p → xs ≠ ys →
      ∃ r : Fp3, evalTupleHorner xs r - evalTupleHorner ys r ≠ 0
  | [], [], _, _, hne => False.elim (hne rfl)
  | [], _ :: _, hlen, _, _ => by simp at hlen
  | _ :: _, [], hlen, _, _ => by simp at hlen
  | x :: xs, y :: ys, hlen, hlt, hne => by
    by_cases hxy : x = y
    · subst hxy
      have htail_ne : xs ≠ ys := fun h => hne (by rw [h])
      have htail_len : xs.length = ys.length := by simp at hlen; exact hlen
      have htail_lt : xs.length < p := by simp at hlt; omega
      obtain ⟨r, hr⟩ := exists_point_ne_of_list_ne xs ys htail_len htail_lt htail_ne
      by_cases hr0 : r = 0
      · subst hr0
        let d := fun z => evalTupleHorner xs z - evalTupleHorner ys z
        have hd_deg : Degree xs.length d := by
          have hd_ys : Degree xs.length (evalTupleHorner ys) := by
            rw [htail_len]; exact evalTupleHorner_degree ys
          exact degree_sub (evalTupleHorner_degree xs) hd_ys
        let pts := nzFieldPts (xs.length + 1)
        have hpts_lt : xs.length + 1 < p := by simp at hlt; exact hlt
        have hnd : pts.Nodup := nzFieldPts_nodup _ hpts_lt
        have hnot_all : ∃ z ∈ pts, d z ≠ 0 := by
          apply Classical.byContradiction
          intro hall
          have hub := roots_le hd_deg pts hnd
            (fun z hz => Classical.byContradiction fun hnz => hall ⟨z, hz, hnz⟩)
            ⟨0, hr⟩
          have hplen : pts.length = xs.length + 1 := nzFieldPts_length _
          omega
        obtain ⟨z, hz_mem, hdz⟩ := hnot_all
        have hznz : z ≠ 0 := nzFieldPts_ne_zero hpts_lt hz_mem
        refine ⟨z, ?_⟩
        simp only [evalTupleHorner]
        intro heq0
        have hmul : z * d z = 0 := by unfold d; grind only
        exact hdz (Domain.cancel hznz hmul)
      · refine ⟨r, ?_⟩
        simp only [evalTupleHorner]
        intro hz
        have hmul : r * (evalTupleHorner xs r - evalTupleHorner ys r) = 0 := by grind only
        exact hr (Domain.cancel hr0 hmul)
    · refine ⟨0, ?_⟩
      simp only [evalTupleHorner]
      intro hz
      apply hxy
      grind only

private theorem map_fin_ofNat_inj :
    ∀ (l1 l2 : List Nat),
      l1.length = l2.length →
      (∀ w ∈ l1, w < 65536) →
      (∀ w ∈ l2, w < 65536) →
      l1.map (fun w => Fp3.base (Fin.ofNat p w)) = l2.map (fun w => Fp3.base (Fin.ofNat p w)) →
      l1 = l2
  | [], [], _, _, _, _ => rfl
  | [], _ :: _, hlen, _, _, _ => by simp at hlen
  | _ :: _, [], hlen, _, _, _ => by simp at hlen
  | a :: as, b :: bs, hlen, hb1, hb2, hm => by
    simp only [List.map_cons, List.cons.injEq] at hm
    have ha_lt : a < p := Nat.lt_trans (hb1 a (List.Mem.head _)) (by decide)
    have hb_lt : b < p := Nat.lt_trans (hb2 b (List.Mem.head _)) (by decide)
    have hf : Fin.ofNat p a = Fin.ofNat p b := congrArg Fp3.a hm.1
    have hv : a % p = b % p := congrArg Fin.val hf
    rw [Nat.mod_eq_of_lt ha_lt, Nat.mod_eq_of_lt hb_lt] at hv
    subst hv
    congr 1
    exact map_fin_ofNat_inj as bs (by simp at hlen; exact hlen)
      (fun w hw => hb1 w (List.Mem.tail _ hw))
      (fun w hw => hb2 w (List.Mem.tail _ hw)) hm.2

/-- **Bus Tuple Compression Collision Bound**:
    For any two distinct `(ch₁, limbs₁) ≠ (ch₂, limbs₂)` with equal limb count `L` (`L + 1 < p`)
    and `limbs < 65536` (`< p`), at most `L + 1` challenges `γ` in any duplicate-free challenge set
    `S : List Fp3` cause `encodeBusEventFp3 ch₁ limbs₁ γ = encodeBusEventFp3 ch₂ limbs₂ γ`. -/
theorem packTupleFp3_collision_le (ch₁ ch₂ : BusChannel) (limbs₁ limbs₂ : List Nat)
    (hlen : limbs₁.length = limbs₂.length)
    (hsmall : limbs₁.length + 1 < p)
    (hCell₁ : ∀ w ∈ limbs₁, w < 65536)
    (hCell₂ : ∀ w ∈ limbs₂, w < 65536)
    (hne : ch₁ ≠ ch₂ ∨ limbs₁ ≠ limbs₂)
    (S : List Fp3) (hnd : S.Nodup) :
    (S.filter (fun γ => decide (encodeBusEventFp3 ch₁ limbs₁ γ = encodeBusEventFp3 ch₂ limbs₂ γ))).length
      ≤ limbs₁.length + 1 := by
  let xs := Fp3.base (Fin.ofNat p ch₁.toNat) :: limbs₁.map (fun w => Fp3.base (Fin.ofNat p w))
  let ys := Fp3.base (Fin.ofNat p ch₂.toNat) :: limbs₂.map (fun w => Fp3.base (Fin.ofNat p w))
  have hxs_len : xs.length = limbs₁.length + 1 := by simp [xs]
  have hys_len : ys.length = limbs₁.length + 1 := by simp [ys, hlen]
  have hxy_ne : xs ≠ ys := by
    intro heq
    have hinj := List.cons.inj heq
    have hch : ch₁ = ch₂ := by
      have hf : Fin.ofNat p ch₁.toNat = Fin.ofNat p ch₂.toNat := congrArg Fp3.a hinj.1
      have hv : ch₁.toNat % p = ch₂.toNat % p := congrArg Fin.val hf
      rw [Nat.mod_eq_of_lt ch₁.toNat_lt_p, Nat.mod_eq_of_lt ch₂.toNat_lt_p] at hv
      exact BusChannel.toNat_inj hv
    have hlimbs : limbs₁ = limbs₂ := map_fin_ofNat_inj limbs₁ limbs₂ hlen hCell₁ hCell₂ hinj.2
    rcases hne with hc | hl
    · exact hc hch
    · exact hl hlimbs
  have hdeg : Degree (limbs₁.length + 1) (fun γ => evalTupleHorner xs γ - evalTupleHorner ys γ) := by
    have dx : Degree (limbs₁.length + 1) (evalTupleHorner xs) := by
      rw [← hxs_len]; exact evalTupleHorner_degree xs
    have dy : Degree (limbs₁.length + 1) (evalTupleHorner ys) := by
      rw [← hys_len]; exact evalTupleHorner_degree ys
    exact degree_sub dx dy
  have hnz := exists_point_ne_of_list_ne xs ys (hxs_len.trans hys_len.symm)
    (by rw [hxs_len]; exact hsmall) hxy_ne
  apply roots_le hdeg _ (hnd.filter _)
  · intro r hr
    have heq := _root_.of_decide_eq_true (List.mem_filter.mp hr).2
    unfold encodeBusEventFp3 at heq
    change evalTupleHorner xs r = evalTupleHorner ys r at heq
    grind only
  · exact hnz

end ZkEvm
