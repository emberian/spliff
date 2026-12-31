import Spliff.FoldedPrefix
import Spliff.FoldedWire
import Spliff.FoldedComposition
import Spliff.OperatorCertificate

/-!
# Folded receipt inputs computed from serialized data

The layout supplies arity, first-layer image count and terminal width.
The decoder binds the public bytes, executes the prefix through the Gram
draws, and applies both the fixed-point gate and the exact integer check to
the decoded challenge. This procedure supplies inputs to the opening checks.
-/

namespace Spliff.FoldedBinding
open Spliff.SinterVerifier Spliff.SinterVerifier.Splf60V2
open Spliff.WholeSystemSecurity Spliff.TerminalBridge

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

structure View where
  relation : Srel.SrelBundle
  receipt : ParsedFoldedV2
  terminal : FoldedTerminalV2
  draws : FoldedPrefix.Trace

def read (rel stmt raw : ByteArray) (k w0 width : Nat) : Option View := do
  let receipt ← parseFoldedV2 raw
  guard (receipt.vkDigest = Blake3.hash rel ∧ receipt.statementDigest = Blake3.hash stmt)
  let s ← Srel.decodeSrel rel
  guard (verifyStatementTrailer s (receipt.tables.map (·.activeRows.toNat)) stmt)
  let draws ← FoldedPrefix.replay s receipt.columns receipt.profileTag receipt.vkDigest
    receipt.statementDigest receipt.tables receipt.cascadeCommitments k w0 receipt.sumcheckRounds
  let term ← decodeFoldedTerminalV2 receipt width
  guard (OperatorCertificate.check (liftPoly term.lift) (profileMaxOp receipt.profileTag))
  return ⟨s,receipt,term,draws⟩

structure Bound (rel stmt raw : ByteArray) (k w0 width : Nat) (v : View) : Prop where
  relation : Srel.decodeSrel rel = some v.relation
  parsed : parseFoldedV2 raw = some v.receipt
  framing : FoldedFraming raw v.receipt
  hashes : v.receipt.vkDigest = Blake3.hash rel ∧ v.receipt.statementDigest = Blake3.hash stmt
  statement : verifyStatementTrailer v.relation (v.receipt.tables.map (·.activeRows.toNat)) stmt
  replay : FoldedPrefix.replay v.relation v.receipt.columns v.receipt.profileTag
    v.receipt.vkDigest v.receipt.statementDigest v.receipt.tables v.receipt.cascadeCommitments
    k w0 v.receipt.sumcheckRounds = some v.draws
  challenges : FoldedPrefix.ChallengeShape v.draws k
  decoded : decodeFoldedTerminalV2 v.receipt width = some v.terminal
  decoding : FoldedDecoding v.receipt width v.terminal
  operator : OperatorBound (liftPoly v.terminal.lift) (profileMaxOp v.receipt.profileTag)

private theorem guard_ok {α : Type} {P : Prop} [Decidable P] {f : Unit → Option α} {x : α} :
    (guard P >>= f) = some x ↔ P ∧ f () = some x := by
  by_cases hp : P <;> simp [guard, hp, bind, pure, failure]

theorem read_sound {rel stmt raw : ByteArray} {k w0 width : Nat} {v : View}
    (h : read rel stmt raw k w0 width = some v) : Bound rel stmt raw k w0 width v := by
  unfold read at h
  obtain ⟨receipt,parsed,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨hashes,h⟩ := guard_ok.mp h
  obtain ⟨s,relation,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨statement,h⟩ := guard_ok.mp h
  obtain ⟨draws,replay,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨term,decoded,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨op,h⟩ := guard_ok.mp h
  cases h
  exact ⟨relation,parsed,parseFoldedV2_sound parsed,hashes,statement,replay,
    (FoldedPrefix.replay_exact replay).1,decoded,decodeFoldedTerminalV2_sound decoded,
    (OperatorCertificate.check_iff ..).mp op⟩

/-- Reconstruct the high bin from the decoded signed response and the
row-major terminal key. The identity block contributes only through the
hint. Folded roots are expanded before subtracting the challenge product. -/
def View.base (v : View) (key : Words) (width : Nat) : Words :=
  let rank := profileRank v.receipt.profileTag
  let z := intsToSlotRingsAux v.terminal.z width 0 (Array.emptyWithCapacity (width*64))
  let c := intsToSlotRingsAux v.terminal.lift 1 0 (Array.emptyWithCapacity 64)
  let t := expandRootsAll v.receipt.rootCommitment rank 0 (Array.emptyWithCapacity (rank*64))
  recoverRowsV2 key z t c width rank width

/-- The terminal anchor and three factored tie images come from the PCS
reduction. Neither the high bin nor the omitted error is supplied. -/
def View.finish (v : View) (key : Words) (width : Nat) (anchor : ByteArray)
    (ties : Words) : Option (Words × Nat) := do
  let tag := v.receipt.profileTag
  let rank := profileRank tag
  guard (key.size = rank*width*64 ∧ anchor.size = 32 ∧ ties.size = 192)
  let (hi,err) ← useHintV2 (v.base key width) v.terminal.hint rank 28
  let norm := v.terminal.normZ + err
  guard (norm ≤ foldedNormBound tag width)
  guard (nonceV2 anchor hi ties = v.receipt.schnorrDigest)
  return (hi,norm)

theorem finish_sound {rel stmt raw anchor : ByteArray} {k w0 width norm : Nat}
    {v : View} {key ties hi : Words}
    (readOK : read rel stmt raw k w0 width = some v)
    (ok : v.finish key width anchor ties = some (hi,norm)) :
    let tag := v.receipt.profileTag
    let rank := profileRank tag
    hi.size = rank*64 ∧ (∀ j, j < rank*64 → (atW hi j).toNat < 2^32) ∧
    norm = energyInt v.terminal.z + hintEnergy (v.base key width) hi 28 (rank*64) ∧
    norm ≤ foldedNormBound tag width ∧
    nonceV2 anchor hi ties =
      raw.extract (FoldedWire.nonceStart raw) (FoldedWire.nonceStart raw + 32) := by
  have bound := read_sound readOK
  unfold View.finish at ok
  dsimp only at ok
  obtain ⟨_,ok⟩ := guard_ok.mp ok
  obtain ⟨⟨high,err⟩,hint,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨hn,ok⟩ := guard_ok.mp ok
  obtain ⟨digest,ok⟩ := guard_ok.mp ok
  obtain ⟨sz,highBound,energy⟩ := useHintV2_sound (by decide) hint
  cases ok
  exact ⟨sz,highBound,by rw [bound.decoding.energy,energy],hn,
    digest.trans bound.framing.nonce⟩

open ReceiptLayout LinkedLayout Folded Radix Radix.LogUp12
open UnifiedProtocol PositiveConeGram.Gates

/-- Use the concrete geometry checked by ReceiptLayout.generated. The two
copy endpoints are public here; compare the statement bits directly. -/
def linked (rel stmt raw : ByteArray) : Option View := do
  let v ← read rel stmt raw 1024 FastHidingPcs.PCS_RANK_FAST (encoded 2)
  guard (v.relation = bundle ∧ v.receipt.columns = 3 ∧ v.receipt.profileTag = 2 ∧
    v.receipt.tables.map (·.activeRows.toNat) = #[2049,1025] ∧ v.draws.logJ = 19 ∧
    readStmtBit stmt 16775168 = readStmtBit stmt 50336767)
  return v

def View.alpha (v : View) (r : Fin foldedTau) (a : Fin 1024) : Int :=
  v.draws.alpha[a.val * 18 + r.val]!

def View.projection (v : View) :=
  FoldedPrefix.tensor v.draws.tensorSeed 19 (by decide)

structure Linked (rel stmt raw : ByteArray) (v : View) : Prop where
  checked : Bound rel stmt raw 1024 FastHidingPcs.PCS_RANK_FAST (encoded 2) v
  relation : v.relation = bundle
  mode : v.receipt.columns = 3
  tag : v.receipt.profileTag = 2
  framed : verifyStatementTrailer bundle #[2049,1025] stmt
  copy : readStmtBit stmt 16775168 = readStmtBit stmt 50336767
  dimension : v.draws.logJ = v.projection.logM
  alpha : ∀ r a, -127 ≤ v.alpha r a ∧ v.alpha r a ≤ 127

theorem linked_sound {rel stmt raw : ByteArray} {v : View}
    (h : linked rel stmt raw = some v) : Linked rel stmt raw v := by
  unfold linked at h
  obtain ⟨u,readOK,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨⟨relation,mode,tag,rows,dim,copy⟩,h⟩ := guard_ok.mp h
  cases h
  have checked := read_sound readOK
  have framed := checked.statement
  rw [relation, rows] at framed
  refine ⟨checked,relation,mode,tag,framed,copy,dim,?_⟩
  intro r a
  have lim : r.val < 18 := r.isLt
  have idx : a.val * 18 + r.val < v.draws.alpha.size := by
    rw [checked.challenges.2.1]
    omega
  unfold View.alpha
  rw [getElem!_pos v.draws.alpha (a.val * 18 + r.val) idx]
  exact checked.challenges.2.2.1 _ (Array.getElem_mem idx)

/-- Public-instance validity from serialized inputs alone. This concrete
relation has only public wires. It needs neither a private extractor nor
a zero-knowledge claim to reconstruct those rows. -/
theorem public_rows {rel stmt raw : ByteArray} {v : View}
    (h : linked rel stmt raw = some v) :
    (grid stmt).BundleValid (compactPanels (readStmtBit stmt)) (dense (LinkedLayout.honest (readStmtBit stmt))) := by
  have ok := linked_sound h
  exact honest_bundle stmt v.projection ok.framed ok.copy

private theorem check_from_public {pub : Nat → Bool} {Z : Columns}
    (rows : Exact pub Z) (eq : pub 16775168 = pub 50336767) : LinkCheck Z := by
  have l := rows false 2 (by decide) 0 2 (by decide)
  have r := rows true 1 (by decide) 0 2 (by decide)
  change Z 0 131074 = (pub 16775168).toNat at l
  change Z 0 327682 = (pub 50336767).toNat at r
  rw [eq] at l
  exact ⟨1,0,0,0,by decide,check_of_copy (l.trans r.symm) 0 0⟩

/-- The checks on the openings now use the actual tensor seed and signed
challenges derived from the bytes. The supplied trees and their checks
are additional evidence, and are not computed by the prefix decoder. -/
theorem opened_rows {rel stmt raw : ByteArray} {v : View}
    (h : linked rel stmt raw = some v) {depth : Nat} {A : Matrix} {term : Terminal 2}
    {key : Key} {budget : Nat} {T : Option (Fin 1024) → Roots 897}
    (rng gram fold : ∀ a, Root A term depth (T a))
    (good : ∀ a, (rng a).GoodDraws ∧ (gram a).GoodDraws ∧ (fold a).GoodDraws)
    (sign : ∀ a, SignCheck (rng a).step.witness)
    (pads : ∀ r a, Padded r (fold a).step.witness)
    (checks : ∀ r, ∀ b : KeyBlock, b.Live →
      FoldCheck .pcsUniversal12 key 32768 budget
        ((segments b r).readout fun a => (fold a).step.witness)
        (v.alpha r) ((segments b r).z (fold none).step.witness))
    (fields : ∀ r, FieldBasisChecks (panels (readStmtBit stmt)) v.projection
      ((globalSegments ⟨false,0,0⟩ r).readout fun a => (gram a).step.witness)) :
    (let w := fun a => (rng a).step.witness
     let first := (globalSegments ⟨false,0,0⟩ firstResponse).readout w
     (grid stmt).BundleValid (compactPanels (readStmtBit stmt)) (dense first.Z) ∧
     ∀ r, let s := globalSegments ⟨false,0,0⟩ r
          s.z (w none) = mix (s.readout w).Z (v.alpha r)) ∨
    Nonempty (Radix.Collision A 2 (encoded 2) (Radix.LogUp12.bound 2) term) ∨
    Nonempty (WholeSystemMsisCollision .pcsUniversal12 key 32768) := by
  have ok := linked_sound h
  by_cases col : Nonempty (Radix.Collision A 2 (encoded 2) (Radix.LogUp12.bound 2) term)
  · exact .inr (.inl col)
  have range (a) : Ranged (gram a).step.witness := by
    have root := (rng a).extract (good a).1
    rw [(root.2.resolve_right col) _ ((gram a).extract (good a).2.1).1]
    exact fun u i k => narrow_range _ (fun _ _ => root.1.1 u i _) (sign a u i k)
  have bs := field_basis (readStmtBit stmt) v.projection _ range fields firstResponse
  have exactRows := exact_of_basis bs (basis_extraction bs).1
  have copy := check_from_public exactRows ok.copy
  apply (linked_field_receipt stmt ok.framed v.alpha v.projection rfl rng gram fold
    good sign pads checks fields copy).imp_left
  intro valid
  exact ⟨valid.2.1, fun r => (valid.2.2 r).2.2.2.2⟩

end Spliff.FoldedBinding
