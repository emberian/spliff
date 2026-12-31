import Spliff.SinterVerifier

/-! # Standalone folded SPLF60 v2 wire format

Mode bytes 4 and 6 select the two folded families. The table, root, round
and tie encodings coincide with direct receipts. Each cascade ring has 64
little-endian 32-bit high parts. No direct-mode byte cap or direct matrix
round count applies here.

The verifier supplies the terminal ring count computed from the statement
and folded schedule. Decoding ends at the Rice norm check, before applying
the carry hint to a recovered image or checking the nonce.
-/

namespace Spliff.SinterVerifier.Splf60V2
set_option autoImplicit false
set_option maxRecDepth 4096
set_option maxHeartbeats 800000

structure ParsedFoldedV2 extends ParsedSplf60V2 where
  cascadeCommitments : Words

namespace FoldedWire

def rootStart (b : ByteArray) := 76 + 48 * read16 b 74
def rank (b : ByteArray) := profileRank (b.get! 72).toNat
def roundCountAt (b : ByteArray) := rootStart b + rank b * 336
def roundCount (b : ByteArray) := read16 b (roundCountAt b)
def cascadeCountAt (b : ByteArray) := roundCountAt b + 2 + 120 * roundCount b
def cascadeCount (b : ByteArray) := read16 b (cascadeCountAt b)
def tieStart (b : ByteArray) := cascadeCountAt b + 2 + 256 * cascadeCount b
def nonceStart (b : ByteArray) := tieStart b + 1440
def responseStart (b : ByteArray) := nonceStart b + 36
def responseLen (b : ByteArray) := (read32 b (nonceStart b + 32)).toNat

def roots (b : ByteArray) : Words :=
  unpackRootGroups b (rank b * 16) (rootStart b) (Array.emptyWithCapacity (rank b * 64))

def cascade (b : ByteArray) : Words :=
  Array.ofFn fun i : Fin (cascadeCount b * 64) =>
    (read32 b (cascadeCountAt b + 2 + i.val * 4)).toUInt64

end FoldedWire

open FoldedWire

/-- Check the three length-prefixed sections before reading their payloads.
Validate the response length before allocating decoded arrays. -/
def parseFoldedV2 (b : ByteArray) : Option ParsedFoldedV2 := do
  guard (76 ≤ b.size)
  guard (ByteArray.beq (b.extract 0 8) splf60Magic)
  let tag := (b.get! 72).toNat
  guard (1 ≤ tag ∧ tag ≤ 4)
  let columns ← decodeColumns (b.get! 73).toNat
  guard (columns = 3 ∨ columns = 5)
  let n := read16 b 74
  guard (1 ≤ n ∧ roundCountAt b + 2 ≤ b.size)
  guard (cascadeCountAt b + 2 ≤ b.size)
  guard (responseStart b ≤ b.size)
  guard (responseStart b + responseLen b = b.size)
  let tables ← parseTablesV2 b n 0 76 (Array.emptyWithCapacity n)
  let rounds ← parseSumcheckPairsV2 b (roundCount b) (roundCountAt b + 2)
    (Array.emptyWithCapacity (roundCount b))
  let ties ← unpackFieldPairs b 96 (tieStart b) (Array.emptyWithCapacity 192)
  return ⟨⟨b.extract 8 40, b.extract 40 72, tag, columns, tables, roots b, rounds,
    cascadeCount b, ties, b.extract (nonceStart b) (nonceStart b + 32),
    b.extract (responseStart b) b.size⟩, cascade b⟩

structure FoldedTerminalV2 where
  lift : Array Int
  hint : ByteArray
  rice : ByteArray
  z : Array Int
  normZ : Nat

def foldedNormBound (tag width : Nat) := 2 * (width + profileRank tag) * 64 * 2^52

/-- Width counts all response rings, including the terminal bank.
Both folded families use k = 26, even with a compact profile. -/
def decodeFoldedTerminalV2 (p : ParsedFoldedV2) (width : Nat) : Option FoldedTerminalV2 := do
  guard (p.schnorrDigest.size = 32)
  guard (bankWidth p.profileTag 0 < width)
  let (lift, rest) ← unpackLiftV2 p.schnorrDigest p.riceResponse
  guard (operatorBoundDirectV2 lift (profileMaxOp p.profileTag))
  let (hint, rice) ← splitHintV2 rest (profileRank p.profileTag)
  let (z, normZ) ← riceUnpackV2 rice (width * 64) 26 (12 * 2^26)
    (foldedNormBound p.profileTag width)
  return ⟨lift, hint, rice, z, normZ⟩

/-- Exact bindings to the input slices and shared decoders as well as
canonical coordinates. The full section size identity uses the returned
arrays, independently of the reader's internal offsets. -/
structure FoldedFraming (b : ByteArray) (p : ParsedFoldedV2) : Prop where
  magic : b.extract 0 8 = splf60Magic
  vk : p.vkDigest = b.extract 8 40
  stmt : p.statementDigest = b.extract 40 72
  profile : p.profileTag = (b.get! 72).toNat
  tag : 1 ≤ p.profileTag ∧ p.profileTag ≤ 4
  mode : (b.get! 73).toNat = p.columns + 1
  family : p.columns = 3 ∨ p.columns = 5
  tables : parseTablesV2 b (read16 b 74) 0 76 (Array.emptyWithCapacity (read16 b 74)) =
    some p.tables
  tableCount : p.tables.size = read16 b 74
  nonempty : 1 ≤ p.tables.size
  summary : ∀ i, i < p.tables.size → p.tables[i]!.tableIdx = i ∧ p.tables[i]!.packRows ≠ 0
  root : p.rootCommitment = roots b
  rootSize : p.rootCommitment.size = profileRank p.profileTag * 64
  rootHigh : ∀ i, i < p.rootCommitment.size → (atW p.rootCommitment i).toNat < 2^42
  rounds : parseSumcheckPairsV2 b (roundCount b) (roundCountAt b + 2)
    (Array.emptyWithCapacity (roundCount b)) = some p.sumcheckRounds
  roundSize : p.sumcheckRounds.size = roundCount b
  roundFields : ∀ i, i < p.sumcheckRounds.size →
    Leaf.Has p.sumcheckRounds[i]!.1 (Leaf.read p.sumcheckRounds[i]!.1) ∧
    Leaf.Has p.sumcheckRounds[i]!.2 (Leaf.read p.sumcheckRounds[i]!.2)
  count : p.cascadeCount = cascadeCount b
  cascadeSize : p.cascadeCommitments.size = p.cascadeCount * 64
  cascadeWord : ∀ i, i < p.cascadeCommitments.size →
    (atW p.cascadeCommitments i).toNat =
      (read32 b (cascadeCountAt b + 2 + i * 4)).toNat ∧
    (atW p.cascadeCommitments i).toNat < 2^32
  ties : unpackFieldPairs b 96 (tieStart b) (Array.emptyWithCapacity 192) =
    some p.linearTieRings
  tieSize : p.linearTieRings.size = 192
  tieFields : Canonical p.linearTieRings 192
  nonce : p.schnorrDigest = b.extract (nonceStart b) (nonceStart b + 32)
  nonceSize : p.schnorrDigest.size = 32
  response : p.riceResponse = b.extract (responseStart b) b.size
  responseSize : p.riceResponse.size = responseLen b
  consumed : b.size = 76 + 48 * p.tables.size + 336 * profileRank p.profileTag +
    2 + 120 * p.sumcheckRounds.size + 2 + 256 * p.cascadeCount + 1440 + 36 + p.riceResponse.size

-- Share the direct parser's inductive decoding lemmas.
local macro:max "wireLemma% " n:ident : term =>
  pure (Lean.mkIdentFrom n (Lean.mkPrivateNameCore `Spliff.SinterVerifier
    (`Spliff.SinterVerifier.Splf60V2 ++ n.getId)))

private theorem guardStep {α : Type} {P : Prop} [Decidable P] {f : Unit → Option α} {x : α} :
    (guard P >>= f) = some x ↔ P ∧ f () = some x := by
  by_cases hp : P <;> simp [guard, hp, bind, pure, failure]

private theorem bindStep {α β : Type} {x : Option α} {k : α → Option β} {y : β} :
    (x >>= k) = some y ↔ ∃ a, x = some a ∧ k a = some y :=
  Option.bind_eq_some_iff

private theorem cascade_word (b : ByteArray) (i : Nat) (hi : i < (cascade b).size) :
    (atW (cascade b) i).toNat = (read32 b (cascadeCountAt b + 2 + i * 4)).toNat ∧
    (atW (cascade b) i).toNat < 2^32 := by
  have h : atW (cascade b) i = (cascade b)[i] := by
    simp only [atW, Array.get!Internal, Array.getD, dite_eq_left hi]
    rfl
  rw [h]
  simp only [cascade, Array.getElem_ofFn, UInt32.toNat_toUInt64]
  exact ⟨trivial, UInt32.toNat_lt _⟩

theorem parseFoldedV2_sound {b : ByteArray} {p : ParsedFoldedV2}
    (ok : parseFoldedV2 b = some p) : FoldedFraming b p := by
  unfold parseFoldedV2 at ok
  obtain ⟨_, ok⟩ := guardStep.mp ok
  obtain ⟨magic, ok⟩ := guardStep.mp ok
  obtain ⟨tag, ok⟩ := guardStep.mp ok
  obtain ⟨columns, mode, ok⟩ := bindStep.mp ok
  obtain ⟨family, ok⟩ := guardStep.mp ok
  obtain ⟨hn, ok⟩ := guardStep.mp ok
  obtain ⟨_, ok⟩ := guardStep.mp ok
  obtain ⟨htail, ok⟩ := guardStep.mp ok
  obtain ⟨consumed, ok⟩ := guardStep.mp ok
  obtain ⟨tables, ht, ok⟩ := bindStep.mp ok
  obtain ⟨rounds, hr, ok⟩ := bindStep.mp ok
  obtain ⟨ties, hl, out⟩ := bindStep.mp ok
  dsimp only [Pure.pure] at out
  injection out with out
  subst p
  obtain ⟨nt, bounds⟩ := wireLemma% parseTablesV2_sound b _ _ _
    (Array.emptyWithCapacity (read16 b 74)) tables (fun i hi => by simp at hi) rfl ht
  obtain ⟨nr, fields⟩ := wireLemma% parseSumcheckPairsV2_sound b _ _
    (Array.emptyWithCapacity (roundCount b)) rounds (fun i hi => by simp at hi) hr
  obtain ⟨nl, canonical⟩ := wireLemma% unpackFieldPairs_sound b _ _
    (Array.emptyWithCapacity 192) ties (fun i hi => by simp at hi) hl
  obtain ⟨ns, high⟩ := wireLemma% unpackRootGroups_bounds b (rank b * 16) (rootStart b)
    (Array.emptyWithCapacity (rank b * 64)) (fun i hi => by simp at hi)
  have tableSize : tables.size = read16 b 74 := by simpa using nt
  have roundSize : rounds.size = roundCount b := by simpa using nr
  have tieSize : ties.size = 192 := by simpa using nl
  have rootSize : (roots b).size = rank b * 64 := by
    unfold roots
    rw [ns]
    change 0 + 4 * (rank b * 16) = rank b * 64
    omega
  have wireMode : (b.get! 73).toNat = columns + 1 := by
    have := (decodeColumns_spec _ _).mp mode
    omega
  have tailSize : (b.extract (responseStart b) b.size).size = responseLen b := by
    rw [ByteArray.size_extract]
    omega
  refine ⟨beq_iff_eq.mp magic, rfl, rfl, rfl, tag, wireMode, family, ht, tableSize,
    ?_, bounds, rfl, rootSize, high, hr, roundSize, fields, rfl, Array.size_ofFn,
    cascade_word b, hl, tieSize, tieSize ▸ canonical, rfl, ?_, rfl, tailSize, ?_⟩
  · exact tableSize.symm ▸ hn.1
  · change (b.extract (nonceStart b) (nonceStart b + 32)).size = _
    rw [ByteArray.size_extract]
    unfold responseStart at htail
    omega
  · dsimp only
    rw [tableSize, roundSize, tailSize, Nat.mul_comm 336]
    exact consumed.symm

structure FoldedDecoding (p : ParsedFoldedV2) (width : Nat) (t : FoldedTerminalV2) : Prop where
  widthOk : bankWidth p.profileTag 0 < width
  decoded : ∃ rest, unpackLiftV2 p.schnorrDigest p.riceResponse = some (t.lift, rest) ∧
    splitHintV2 rest (profileRank p.profileTag) = some (t.hint, t.rice)
  consumed : p.riceResponse.size = 32 + t.hint.size + t.rice.size
  liftSize : t.lift.size = 64
  liftCoeffs : ∀ i, i < 64 → (-31 : Int) ≤ t.lift[i]! ∧ t.lift[i]! ≤ 31 ∧
    t.lift[i]! % 4 = mod4Label p.schnorrDigest i
  unit : (∃ i : Fin 64, liftPoly t.lift i ≠ 0) → IsUnitChallengeV2 t.lift
  operator : operatorBoundDirectV2 t.lift (profileMaxOp p.profileTag) = true
  rice : riceUnpackV2 t.rice (width * 64) 26 (12 * 2^26)
    (foldedNormBound p.profileTag width) = some (t.z, t.normZ)
  zSize : t.z.size = width * 64
  zCoeffs : ∀ x ∈ t.z.toList, x.natAbs ≤ 12 * 2^26
  energy : t.normZ = energyInt t.z
  norm : t.normZ ≤ foldedNormBound p.profileTag width

private theorem liftConsumed {d b rest : ByteArray} {c : Array Int}
    (h : unpackLiftV2 d b = some (c, rest)) : b.size = 32 + rest.size := by
  unfold unpackLiftV2 at h
  split at h
  · cases h
  · dsimp only at h
    split at h
    · cases h
    · simp only [Option.some.injEq, Prod.mk.injEq] at h
      rw [← h.2, ByteArray.size_extract]
      omega

private theorem hintConsumed {b hint rice : ByteArray} {r : Nat}
    (h : splitHintV2 b r = some (hint, rice)) : b.size = hint.size + rice.size := by
  unfold splitHintV2 at h
  dsimp only at h
  split at h
  · cases h
  · split at h
    · cases h
    · rename_i bounds
      simp only [Bool.or_eq_true, decide_eq_true_eq] at bounds
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      rw [← h.1, ← h.2, ByteArray.size_extract, ByteArray.size_extract]
      omega

theorem decodeFoldedTerminalV2_sound {p : ParsedFoldedV2} {width : Nat} {t : FoldedTerminalV2}
    (ok : decodeFoldedTerminalV2 p width = some t) : FoldedDecoding p width t := by
  unfold decodeFoldedTerminalV2 at ok
  obtain ⟨_, ok⟩ := guardStep.mp ok
  obtain ⟨hw, ok⟩ := guardStep.mp ok
  obtain ⟨⟨c, rest⟩, hl, ok⟩ := bindStep.mp ok
  obtain ⟨hop, ok⟩ := guardStep.mp ok
  obtain ⟨⟨hint, rice⟩, hh, ok⟩ := bindStep.mp ok
  obtain ⟨⟨z, norm⟩, hr, out⟩ := bindStep.mp ok
  dsimp only [Pure.pure] at out
  injection out with out
  subst t
  obtain ⟨lc, coeffs, unit⟩ := unpackLiftV2_sound hl
  obtain ⟨lz, zs, energy, bound⟩ := riceUnpackV2_sound hr
  refine ⟨hw, ⟨rest, hl, hh⟩, ?_, lc, coeffs, unit, hop, hr, lz, zs, energy, bound⟩
  rw [liftConsumed hl, hintConsumed hh, Nat.add_assoc]

/-- Recover the precise terminal coefficients from the two slices of the
original receipt using the column-dependent parameters in the core codec. -/
theorem folded_terminal_agreement {b : ByteArray} {p : ParsedFoldedV2} {width : Nat}
    {t : FoldedTerminalV2} (parsed : parseFoldedV2 b = some p)
    (decoded : decodeFoldedTerminalV2 p width = some t) :
    let tag := (b.get! 72).toNat
    let k := receiptRiceK tag p.columns
    k = 26 ∧ ∃ rest,
      unpackLiftV2 (b.extract (nonceStart b) (nonceStart b + 32))
        (b.extract (responseStart b) b.size) = some (t.lift, rest) ∧
      splitHintV2 rest (profileRank tag) = some (t.hint, t.rice) ∧
      riceUnpackV2 t.rice (width * 64) k (12 * 2^k)
        (2 * (width + profileRank tag) * 64 * 2^(2*k)) = some (t.z, energyInt t.z) := by
  have f := parseFoldedV2_sound parsed
  have d := decodeFoldedTerminalV2_sound decoded
  have hk : receiptRiceK p.profileTag p.columns = 26 := by
    rcases f.family with hc | hc <;> simp [hc, receiptRiceK]
  obtain ⟨rest, hl, hh⟩ := d.decoded
  dsimp only
  rw [← f.profile, hk, ← f.nonce, ← f.response, ← d.energy]
  exact ⟨rfl, rest, hl, hh, d.rice⟩

end Spliff.SinterVerifier.Splf60V2
