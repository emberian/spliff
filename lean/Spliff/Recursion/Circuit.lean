import Spliff.Recursion.Stages

namespace Spliff.Recursion.Direct
open Spliff.SinterVerifier Spliff.SinterVerifier.Splf60V2 Spliff.Srel

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000

/-- Fixed inputs to key generation. The expanded matrix is trusted verifier
key material, as it is in the byte verifier. -/
structure Program where
  key : Words
  name : String
  table : TableSpec
  rows : Nat
  profile : Nat

/-- Values at the boundaries of the direct stages and of the byte decoder. -/
structure Trace where
  receipt : ParsedSplf60V2
  coins : Challenges
  claim : Words
  tr2 : TranscriptV2
  tr4 : TranscriptV2
  linear : Array Words
  rhs : Words
  lift : Array Int
  rest : ByteArray
  hint : ByteArray
  rice : ByteArray
  z : Array Int
  err : Array Int
  normZ : Nat
  normHint : Nat
  high : Words
  base : Words
  slotsC : Words
  slotsZ : Words
  roots : Words
  tie : Words
  routing : Routing

def Trace.width (w : Trace) := w.linear[0]!.size / 64
def Trace.rounds (w : Trace) := w.receipt.sumcheckRounds.size - 1
def Trace.last (w : Trace) := w.receipt.sumcheckRounds[w.rounds]!
def Trace.rank (w : Trace) := profileRank w.receipt.profileTag
def Trace.k (w : Trace) := profileRiceK w.receipt.profileTag
def Trace.bound (w : Trace) := 2 * (w.width + w.rank) * 64 * 2^(2*w.k)
def Trace.computed (w : Trace) (key : Words) :=
  recoverRowsV2 key w.slotsZ w.roots w.slotsC (key.size / (26*64)) w.rank w.width
def Trace.anchor (w : Trace) :=
  ((w.tr4.absorbRings "linear".toUTF8 w.receipt.linearTieRings).squeezeDigest "terminal".toUTF8).1
def Trace.projected (w : Trace) (p : Program) (stmt : ByteArray) :=
  projection p.table p.rows p.profile stmt w.coins w.last w.claim

/-- Encoding is a separate premise. The parent carries the decoded values,
so a claim about *particular bytes* must also tie those bytes to the witness. -/
structure Encoding (w : Trace) (proof : ByteArray) : Prop where
  parse : parseSplf60V2 proof = some w.receipt
  lift : unpackLiftV2 w.receipt.schnorrDigest w.receipt.riceResponse = some (w.lift, w.rest)
  splitHint : splitHintV2 w.rest w.rank = some (w.hint, w.rice)
  rice : riceUnpackV2 w.rice (w.width*64) w.k (12*2^w.k) w.bound = some (w.z, w.normZ)
  residual : Residuals w.base w.high w.err (w.k+2) (w.rank*64)
  hint : useHintV2 w.base w.hint w.rank (w.k+2) = some (w.high, w.normHint)

/-- Single-table stage semantics for the unlinked byte verifier. All consumers
of a value refer to the same trace, including challenge, tie and digest wires. -/
structure Circuit (p : Program) (stmt : ByteArray) (oracle : Oracle) (w : Trace) : Prop where
  keyPin : ∃ raw, encodeSrel {name := p.name, tables := #[p.table]} = some raw ∧
    w.receipt.vkDigest = Blake3.hash raw
  stmtPin : w.receipt.statementDigest = Blake3.hash stmt
  profile : w.receipt.profileTag = p.profile
  columns : w.receipt.columns = 1
  unlinked : p.table.onehotChunks.isEmpty = true
  single : w.receipt.tables.size = 1
  table : w.receipt.tables[0]!.tableIdx = 0
  active : w.receipt.tables[0]!.activeRows.toNat = p.rows
  arity : w.linear.size = 3
  minRounds : 3 ≤ w.receipt.sumcheckRounds.size
  count : w.rounds = Nat.log2 ((bindRows p.table p.rows stmt).length + 1) + 1
  summaries : w.receipt.tables.any invalidDirectSummary = false
  lengths : ∀ i, i < 3 → w.linear[i]!.size = w.width * 64
  minWidth : bankWidth w.receipt.profileTag w.rounds < w.width
  maxWidth : w.width ≤ 208 + bankWidth w.receipt.profileTag w.rounds
  alignment : p.key.size % (26*64) = 0
  stride : w.width ≤ p.key.size / (26*64)
  gamma : w.coins.gamma = oracle (beginTranscriptV2 w.receipt) "rows".toUTF8
  gammaSize : w.coins.gamma.size = 8
  pointLength : w.coins.point.length = w.rounds
  roundsRows : Rounds oracle w.receipt.sumcheckRounds w.claim w.tr2 w.coins.point 0
    (Array.replicate 8 0) ((beginTranscriptV2 w.receipt).drawSlot8 "rows".toUTF8).2
  mixLength : w.coins.mixes.length = 9
  mixes : Mixes oracle w.tr4 w.coins.mixes ((w.tr2.absorbSlot8 w.last.1).absorbSlot8 w.last.2)
  projected : Copies (w.projected p stmt).1 w.linear
  targets : Copies (w.projected p stmt).2 w.rhs
  constants : TieConstants w.receipt.linearTieRings w.rhs
  operator : OperatorRows w.lift (profileMaxOp w.receipt.profileTag)
  zSlots : RingRows w.z w.width 0 (Array.emptyWithCapacity (w.width*64)) w.slotsZ
  cSlots : RingRows w.lift 1 0 (Array.emptyWithCapacity 64) w.slotsC
  roots : Copies (expandRootsAll w.receipt.rootCommitment w.rank 0
    (Array.emptyWithCapacity (w.rank*64))) w.roots
  matrix : MatrixRows (w.computed p.key) w.base w.high w.err (w.k+2)
  zRange : ∀ x ∈ w.z.toList, x.natAbs ≤ 12*2^w.k
  errRange : ∀ x ∈ w.err.toList, x.natAbs ≤ 56*2^w.k
  norm : energyInt w.z + squares w.err (w.rank*64) ≤ w.bound
  tie : Copies (tieNoncesV2 w.linear w.slotsZ w.receipt.linearTieRings w.slotsC w.width) w.tie
  nonce : nonceV2 w.anchor w.high w.tie = w.routing.read w.routing.nonce
  challenge : w.routing.read w.routing.challenge = w.receipt.schnorrDigest
  digest : DigestRows w.routing

/-- Recover the terminal projection without access to the parent's witness.
Unused on a parse failure, where acceptance is impossible. -/
def receiptProjection (p : Program) (stmt proof : ByteArray) : Array Words × Words :=
  match parseSplf60V2 proof with
  | none => (#[], #[])
  | some r =>
    let tr := beginTranscriptV2 r
    let (gamma, tr1) := tr.drawSlot8 "rows".toUTF8
    let n := r.sumcheckRounds.size - 1
    let (point,claim,tr2) := replayRounds r.sumcheckRounds n 0 (Array.replicate 8 0) tr1
    let last := r.sumcheckRounds[n]!
    let mixes := replayMixes 9 ((tr2.absorbSlot8 last.1).absorbSlot8 last.2)
    projection p.table p.rows p.profile stmt ⟨gamma, point, mixes⟩ last claim

theorem projection_from_bytes {p : Program} {stmt proof : ByteArray} {oracle : Oracle} {w : Trace}
    (h : Circuit p stmt oracle w) (enc : Encoding w proof) (ro : Matches oracle) :
    receiptProjection p stmt proof = w.projected p stmt := by
  have rounds := replay_rounds ro h.roundsRows
  rw [h.pointLength] at rounds
  unfold Trace.rounds at rounds
  have mixes := replay_mixes ro h.mixes
  rw [h.mixLength] at mixes
  unfold Trace.last Trace.rounds at mixes
  have gamma := h.gamma
  rw [ro] at gamma
  rw [receiptProjection, enc.parse]
  dsimp only
  rw [rounds]
  dsimp only
  rw [mixes, ← gamma]
  rfl

theorem circuit_verifies {p : Program} {stmt proof : ByteArray} {oracle : Oracle} {w : Trace}
    (h : Circuit p stmt oracle w) (enc : Encoding w proof) (ro : Matches oracle) :
    (∀ x, ResidueRows x → x % 1152921504606846577 = 0) →
    verifySplf60V2 p.key w.linear w.rhs proof = true := by
  intro reduce
  have g := h.gammaSize
  rw [h.gamma, ro] at g
  have sc := rounds_sound ro h.roundsRows
  rw [h.pointLength] at sc
  have mx := mixes_sound ro h.mixes
  rw [h.mixLength] at mx
  have hd : w.k+2 ≤ 60 := by
    unfold Trace.k profileRiceK
    repeat' split
    all_goals decide
  have norm : w.normZ + w.normHint ≤ w.bound := by
    rw [(riceUnpackV2_sound enc.rice).2.2.1, (useHintV2_sound hd enc.hint).2.2,
      residual_norm enc.residual]
    exact h.norm
  have nonce := h.nonce.trans ((nonce_rows_sound h.digest).trans h.challenge)
  rw [verifySplf60V2, enc.parse]
  dsimp only
  split
  · next bad =>
    simp only [Bool.or_eq_true, bne_iff_ne, decide_eq_true_eq, h.summaries, h.arity] at bad
    exact False.elim (bad.elim (fun e => e.elim (fun ne => ne rfl) (Nat.not_lt.mpr h.minRounds)) Bool.false_ne_true)
  split
  · next bad =>
    simp only [Bool.or_eq_true, bne_iff_ne, decide_eq_true_eq] at bad
    exact False.elim (bad.elim (fun e => e.elim (fun e => e.elim (fun e => e.elim
      (fun e => e.elim (fun ne => ne (h.lengths 0 (by decide))) (fun ne => ne (h.lengths 1 (by decide))))
      (fun ne => ne (h.lengths 2 (by decide)))) (Nat.not_le.mpr h.minWidth))
      (Nat.not_lt.mpr h.maxWidth)) (fun ne => ne h.alignment))
  split
  · next bad => exact False.elim (Nat.not_lt.mpr h.stride bad)
  rw [tie_constants_sound h.constants]
  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, g, bne_self_eq_false]
  unfold Trace.rounds at sc
  unfold Trace.last Trace.rounds at mx
  rw [sc]
  dsimp only
  rw [mx]
  dsimp only
  rw [enc.lift]
  dsimp only
  rw [operator_sound h.operator]
  have sp := enc.splitHint
  have ri := enc.rice
  have hint := enc.hint
  have z := ring_rows_sound h.zSlots
  have roots := copy_sound h.roots
  have mat := matrix_sound reduce h.matrix
  have tie := copy_sound h.tie
  simp only [Trace.bound, Trace.computed, Trace.rank, Trace.width, Trace.k] at sp ri hint z roots mat tie
  simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, sp, ri]
  rw [z, ring_rows_sound h.cSlots, roots, mat, hint]
  dsimp only
  split
  · next bad => exact False.elim (Nat.not_lt.mpr norm bad)
  rw [tie]
  exact beq_iff_eq.mpr (congrArg ByteArray.data nonce)

end Spliff.Recursion.Direct
