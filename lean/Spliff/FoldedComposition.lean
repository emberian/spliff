import Spliff.FieldLayout
import Spliff.LinkedLayout
import Spliff.LogUpRounds
import Spliff.LogUpLedger
import Spliff.RewindBridge

/-!
# From the masked leaf to the mixed-key receipt

There are two different interfaces. The masked leaf takes one opened
coefficient equation on the same words as the lookup and the ledger.
The receipt takes compatible rewind trees and separated field checks.
Neither constructs the rewinds by parsing an accepting byte string.
-/
namespace Spliff.WholeSystemSecurity.Radix.LogUp12
open FastHidingPcs FastHidingPcs.LogUp SingleRingZeroBridge
open LogUp.Rounds
open Spliff.AdaptiveQrom.Splf60 (e4Coins)

set_option autoImplicit false
set_option maxHeartbeats 800000

/-- The opening point dimension follows from the public schedule, before
using the ledger to establish any unmasked sumcheck identity. -/
theorem public_dimension {c : Claim} {ls : List Level} (ok : Public c ls) :
    (finish c ls).pt.length = c.pt.length + ls.length := by
  induction ls generalizing c with
  | nil => rfl
  | cons l ls ih =>
    rw [Public] at ok
    rw [finish, ih ok.2, Level.output, List.length_cons, List.length_cons, ok.1.length]
    omega

variable {tag n : Nat} {keyT : Terminal tag}

/-- The equality of obligations and the last claim identify the pads used
in both descriptions. They do not say that any obligation vanishes. -/
structure SessionEvidence (l : Tail keyT riceK column n) (p : E4 × E4) where
  levels : List Level
  input : Ledger.Input
  os : List Ledger.Obligation
  batch : E4
  ledger : E4
  fits : 8*l.logical ≤ 24576
  cols : l.cols = columns l.logical l.narrow
  padded : ∀ j, rings l.logical l.narrow * 64 ≤ j → j < l.cols * column * 64 → l.words j = 0
  outside : p.1 ≠ embedF4 p.1.a.a
  weight : p.2 ≠ 0
  depth : domain l.logical l.narrow = 2^levels.length
  publicChecks : Public initial levels
  linked : Ledger.Linked input os
  values : Ledger.values l input os = obligations initial levels
  last : Ledger.claim l input = (finish initial levels).value
  opened : Ledger.Opens l p.2 p.1 (finish initial levels).mixer
    (finish initial levels).pt input batch ledger
  separation : Ledger.Good l p.2 p.1 (finish initial levels).mixer
    (finish initial levels).pt input batch ledger
  clean : Ledger.Clean l input 0 os
  rounds : ∀ q ∈ schedule (bottom p.1 (l.rows p.2
      (domain l.logical l.narrow - (2*l.logical*64 + bins l.narrow)))) initial levels, q.Good e4Coins

theorem SessionEvidence.sound {l : Tail keyT riceK column n} {p : E4 × E4}
    (h : SessionEvidence l p) :
    LeafCheck l p ∧ Ledger.parentDot l h.input = h.input.target := by
  have dim := public_dimension h.publicChecks
  simp only [initial, List.length_nil, Nat.zero_add] at dim
  have bound := (padded_length l h.fits p.2).trans h.depth
  rw [← dim] at bound
  obtain ⟨parent, ledger, endClaim⟩ :=
    Ledger.unbatch l p.2 p.1 _ _ _ _ _ _ bound h.opened h.separation
  have all := Ledger.recover l h.input h.os h.linked h.clean ledger
  rw [h.values] at all
  rw [h.last] at endClaim
  exact ⟨checked_of_rounds h.fits h.cols h.padded h.outside h.weight h.depth
    h.publicChecks all h.rounds endClaim, parent⟩

variable {A : Matrix} {depth : Nat} {d : Stepped.Planes n}

def Sessions (c : Branch A keyT depth d) : Prop :=
  c.All fun l p => Nonempty (SessionEvidence l p)

theorem session_checks (c : Branch A keyT depth d) (sessions : Sessions c) : Checks c := by
  apply c.map_all (P := fun l p => Nonempty (SessionEvidence l p)) sessions
  intro j l p h
  obtain ⟨s⟩ := h
  exact s.sound.1

/-- Both branches use coefficient openings and public round checks.
No branch is supplied a vanishing fraction numerator as an input. -/
def rootOfSessions {m : Nat} {T : Roots m}
    (step : LayerFork .twoBit 12 m R_BLK_STEPPED A) (root : step.T = T)
    (left : ∀ j, Branch A keyT depth (step.wDigits1 j))
    (right : ∀ j, Branch A keyT depth (step.wDigits2 j))
    (sessions : ∀ j, Sessions (left j) ∧ Sessions (right j)) :
    Root A keyT depth T :=
  ⟨step, root, left, right, fun j =>
    ⟨session_checks _ (sessions j).1, session_checks _ (sessions j).2⟩⟩

end Spliff.WholeSystemSecurity.Radix.LogUp12


namespace Spliff.WholeSystemSecurity.LinkedLayout
open PositiveConeGram.SchwartzZippel SingleRingZeroBridge
open ReceiptLayout Folded Radix Radix.LogUp12 UnifiedProtocol PositiveConeGram.Gates

set_option autoImplicit false
set_option maxHeartbeats 1200000
set_option maxRecDepth 8192

/-- The same authenticated W0 provides (a) the signed digits, (b) the
public and copy wires and Gram matrix, and (c) all eighteen responses.
The full-width forks, sign, padding, V4, field selector checks, and link
forks remain inputs. The Gram words are read canonically modulo P60. -/
theorem linked_field_receipt {tag depth : Nat} {A : Matrix} {term : Terminal tag}
    {key : Key} {bound : Nat} (stmt : ByteArray)
    (framed : verifyStatementTrailer bundle #[2049,1025] stmt)
    (α : Fin foldedTau → Fin 1024 → Int) (j : TensorBin1) (width : j.logM = 19)
    {T : Option (Fin 1024) → Roots 897}
    (rng gram fold : ∀ a, Root A term depth (T a))
    (good : ∀ a, (rng a).GoodDraws ∧ (gram a).GoodDraws ∧ (fold a).GoodDraws)
    (sign : ∀ a, SignCheck (rng a).step.witness)
    (pads : ∀ r a, Padded r (fold a).step.witness)
    (checks : ∀ r, ∀ b : KeyBlock, b.Live →
      FoldCheck .pcsUniversal12 key 32768 bound
        ((segments b r).readout fun a => (fold a).step.witness)
        (α r) ((segments b r).z (fold none).step.witness))
    (fields : ∀ r, FieldBasisChecks (panels (readStmtBit stmt)) j
      ((globalSegments ⟨false,0,0⟩ r).readout fun a => (gram a).step.witness))
    (copy : LinkCheck ((globalSegments ⟨false,0,0⟩ firstResponse).readout
      fun a => (gram a).step.witness).Z) :
    (let v := fun a => (rng a).step.witness
     let first := (globalSegments ⟨false,0,0⟩ firstResponse).readout v
     let ps := panels (readStmtBit stmt)
     (∀ a, Radix.Opens A (T a) (v a) ∧ Ranged (v a)) ∧
     (grid stmt).BundleValid (compactPanels (readStmtBit stmt)) (dense first.Z) ∧
     ∀ r, let s := globalSegments ⟨false,0,0⟩ r
          let o := s.readout v
          TablesValid ps o.Z ∧
          (∀ q ∈ ps, ∀ a i, i < q.table.numWires →
            localWires q (o.Z a) i = localWires q (first.Z a) i) ∧
          (∀ a k, o.Y a k = ip (2^19) (j.entry k) (o.Z a)) ∧
          (∀ a b, o.G a b % (P60 : Int) = listDot (V ps (o.Z a)) (V ps (o.Z b))) ∧
          s.z (v none) = mix o.Z (α r)) ∨
    Nonempty (Radix.Collision A tag (encoded tag) (Radix.LogUp12.bound tag) term) ∨
    Nonempty (WholeSystemMsisCollision .pcsUniversal12 key 32768) := by
  by_cases col : Nonempty (Radix.Collision A tag (encoded tag) (Radix.LogUp12.bound tag) term)
  · exact .inr (.inl col)
  let v := fun a => (rng a).step.witness
  have root (a) := (rng a).extract (good a).1
  have eG : (fun a => (gram a).step.witness) = v :=
    funext fun a => ((root a).2.resolve_right col) _ ((gram a).extract (good a).2.1).1
  have eZ (a) : (fold a).step.witness = v a :=
    ((root a).2.resolve_right col) _ ((fold a).extract (good a).2.2).1
  rw [eG] at fields copy
  have range (a) : Ranged (v a) :=
    fun u i k => narrow_range (planes (v a) u i k)
      (fun _ _ => (root a).1.1 u i _) (sign a u i k)
  have v4 (r) (b : KeyBlock) (live : b.Live) :
      FoldCheck .pcsUniversal12 key 32768 bound
        ((segments b r).readout v) (α r) ((segments b r).z (v none)) := by
    have h := checks r b live
    rw [funext eZ, eZ none] at h
    exact h
  have p (r) (a) : Padded r (v a) := eZ a ▸ pads r a
  rcases mixed_field_sound (readStmtBit stmt) α v j width range p v4 fields with ok | bad
  · have bs := field_basis (readStmtBit stmt) j v range fields
    have bundleOk := linked_bundle stmt framed (bs firstResponse) copy
    left
    refine ⟨fun a => ⟨(root a).1, range a⟩, bundleOk, ?_⟩
    intro r
    have same := same_witness (bs r) (bs firstResponse)
    exact ⟨(ok r).1, same, (ok r).2⟩
  · exact .inr (.inr bad)

open PositiveConeGram.Extraction PositiveConeGram.GameExtractor
open PositiveConeGram.SecurityReduction Spliff.InteractiveRewinding RewindBridge Spliff.PaperProofs PositiveConeGram.TopLevel

/-- A clear resampling game can target the very same linked statement.
The compiler, tensor and projections must match the game. No selector
challenge transcripts are inputs on this route. This implication alone
does not construct a clear game from the six key images. -/
theorem linked_checked_output (params : GramParams)
    (g : InteractiveResamplingGame { params with K := 1024 })
    [ProjectionLaw { params with K := 1024 }] {S : List Int} {A W : Mat}
    {c : Coins} {j : TensorBin1} (stmt : ByteArray)
    (shape : Compiles g (panels (readStmtBit stmt))) (strict : Strict { params with K := 1024 })
    (alphabet : ChallengeAlphabet { params with K := 1024 } S)
    (hc : c ∈ (attempts S g A).support)
    (draw : TensorDraw { params with K := 1024 } c.J j)
    (result : checked g A c = some W)
    (framed : verifyStatementTrailer bundle #[2049,1025] stmt)
    (link : LinkCheck (fun a => W a.val)) :
    (grid stmt).BundleValid (compactPanels (readStmtBit stmt)) (dense (fun a => W a.val)) ∧
    Responses { params with K := 1024 } (transcript g A c) W := by
  obtain ⟨_,_,basis,same⟩ := checked_output shape strict alphabet hc draw result
  have valid := linked_bundle stmt framed basis link
  exact ⟨valid,same⟩

end Spliff.WholeSystemSecurity.LinkedLayout

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.WholeSystemSecurity.Radix.LogUp12.SessionEvidence.sound
  Spliff.WholeSystemSecurity.Radix.LogUp12.session_checks
  Spliff.WholeSystemSecurity.LinkedLayout.linked_field_receipt
  Spliff.WholeSystemSecurity.LinkedLayout.linked_checked_output
