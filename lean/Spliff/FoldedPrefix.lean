import Spliff.B4Domain

/-! # Replay the standalone folded transcript through the Gram challenges

This is a prefix reader. Its inputs include the verifier's K and W0 root
length. It consumes the decoded cascade and packed E4 pairs in wire order.
For links it implements the masked one-copy schedule of ReceiptLayout.
No sumcheck equation is accepted by replaying its transcript alone.
-/
namespace Spliff.FoldedPrefix
open Spliff.SinterVerifier Spliff.SinterVerifier.Splf60V2
open Spliff.WholeSystemSecurity.Folded B4Domain
set_option autoImplicit false
set_option maxRecDepth 4096

/-- One keyed XOF shared by all three axes, with consecutive little-endian
bit pairs inside each byte. Only the requested factor entry is evaluated. -/
def bitPair (seed : ByteArray) (i : Nat) : Bool × Bool :=
  let block := xofKeyedEmpty seed (i / 256)
  let word := Blake3.get block (i / 16 % 16)
  let x := word >>> (2 * (i % 16)).toUInt32
  (x &&& 1 != 0, x &&& 2 != 0)

def tensor (seed : ByteArray) (logJ : Nat) (h : logJ ≤ 38) : TensorBin1 :=
  let l₃ := logJ / 3
  let l₂ := (logJ - l₃) / 2
  let n₁ := 2^(logJ - l₃ - l₂)
  let n₂ := 2^l₂
  let n₃ := 2^l₃
  ⟨logJ, h, fun axis r i =>
    bitPair seed (match axis.val with
      | 0 => r.val * n₁ + i
      | 1 => 768 * n₁ + r.val * n₂ + i
      | _ => 768 * (n₁+n₂) + r.val * n₃ + i)⟩

/-- t_bits + p_bits + w_bits_max. The minimum wire allocation is one ring. -/
def logJ (s : Srel.SrelBundle) (ts : Array TableSummaryV2) : Nat :=
  ceilLog ts.size + ceilLog (ts.foldl (fun m t => max m t.numPanels.toNat) 1) +
    ceilLog (s.tables.foldl (fun m t => max m t.numWires) 64)

/-- Flatten keyed blocks in reader order. A successful sample only
depends on bytes up to the last retained value. -/
def stream (seed : ByteArray) (blocks : Nat) : List UInt8 :=
  (List.range blocks).flatMap fun i =>
    (Blake3.output (xofKeyedEmpty seed i) 16 (ByteArray.emptyWithCapacity 64)).data.toList

def selectAlpha (n : Nat) (bytes : List UInt8) : Option (Array Int) :=
  let kept := bytes.filter (· != 255)
  if n ≤ kept.length then some (((kept.take n).map fun b => (b.toNat : Int) - 127).toArray)
  else none

/-- Additional XOF blocks cover rejection. Fail closed on exhaustion,
without completing a short sample with zeroes or resampling other entries. -/
def alpha (seed : ByteArray) (k : Nat) : Option (Array Int) :=
  selectAlpha (18*k) (stream seed ((18*k+63)/64 + 16))

private def limbBlock (seed : ByteArray) (i : Nat) : List UInt64 :=
  let w := xofKeyedEmpty seed i
  ((List.range 8).map (candidate w)).filter (· < SinterVerifier.p)

/-- Rust draw_limbs::<4> accepts the first four canonical masked
little-endian words. It has a fresh keyed stream for every E4. -/
def limbs (seed : ByteArray) : Option Words :=
  let first := limbBlock seed 0
  let good := if 4 ≤ first.length then first else
    first ++ (List.range 15).flatMap (fun i => limbBlock seed (i+1))
  if 4 ≤ good.length then some (good.take 4).toArray else none

def draw (tr : TranscriptV2) (label : String) : Option (Words × TranscriptV2) := do
  let (seed,tr) := tr.squeezeDigest label.toUTF8
  return (← limbs seed, tr)

/-- The limb XOF is local. For coins consumed only by the link equations
the only transcript change is the framed squeeze itself. -/
def advance (tr : TranscriptV2) (label : String) : TranscriptV2 :=
  (tr.squeezeDigest label.toUTF8).2

def draws (label : String) : Nat → TranscriptV2 → Array Words →
    Option (Array Words × TranscriptV2)
  | 0, tr, acc => some (acc,tr)
  | n+1, tr, acc => do
    let (v,tr) ← draw tr label
    draws label n tr (acc.push v)

abbrev Rounds := Array (Words × Words)

/-- E4Cursor::next_e4 reads four elements out of each pair of Slot8s. -/
def readE4 (rounds : Rounds) (i : Nat) : Option Words := do
  let pair ← rounds[i/4]?
  let slot := if i / 2 % 2 == 0 then pair.1 else pair.2
  guard (slot.size == 8)
  let off := (i % 2) * 4
  let v := slot.extract off (off+4)
  guard (v.all (· < SinterVerifier.p))
  return v

def absorbMany (rounds : Rounds) : Nat → Nat → TranscriptV2 → Option TranscriptV2
  | 0, _, tr => some tr
  | n+1, i, tr => do
    let e ← readE4 rounds i
    absorbMany rounds n (i+1) (tr.absorbE4 e)

def rowRounds (rounds : Rounds) : Nat → Nat → TranscriptV2 → Option TranscriptV2
  | 0, _, tr => some tr
  | n+1, i, tr => do
    let tr ← absorbMany rounds 3 i tr
    let tr := if i == 0 then advance tr "oblige" else tr
    rowRounds rounds n (i+3) (advance tr "variable")

/-- One fixed one-bit copy across different tables. The first quadratic
round enters the ledger, then the cubic masking grid, two blinded limbs,
two column coins and K partials precede the last ledger coin. -/
def copyTranscript (rounds : Rounds) (n k : Nat) (tr : TranscriptV2) :
    Option TranscriptV2 := do
  let tr := tr.absorbBytes "links/e4/hiding/v1".toUTF8 ByteArray.empty
  let tr := (List.range n).foldl (fun t _ => advance t "tau") tr
  let tr := advance tr "fixed-tie"
  let tr := (tr.absorbBytes "sumcheck".toUTF8 "row".toUTF8).absorbU64 n.toUInt64
  let tr := ((tr.absorbU64 2).absorbE4 #[0,0,0,0]).absorbU64 3
  let tr ← rowRounds rounds n 0 tr
  let tr ← absorbMany rounds 4 (3*n) tr
  let tr ← absorbMany rounds 2 (3*n+4) (advance tr "variable")
  let tr := advance (advance (advance tr "oblige") "column-batch") "column-batch"
  let tr ← absorbMany rounds k (3*n+6) tr
  return advance tr "oblige"

def links (s : Srel.SrelBundle) (ts : Array TableSummaryV2) (k : Nat)
    (rounds : Rounds) (tr : TranscriptV2) : Option TranscriptV2 := do
  guard (s.twistMemories.isEmpty && s.shoutRoms.isEmpty)
  if !linked s then return tr
  let hw ← s.hotwire
  let [.copy a b 1] := hw.bindings.toList | none
  guard (hw.regions.isEmpty && hw.virtualReads.isEmpty && ts.size == 2 &&
    a.table == 0 && b.table == 1)
  let t ← ts[0]?
  let u ← ts[1]?
  guard (a.row < t.activeRows.toNat && b.row < u.activeRows.toNat)
  copyTranscript rounds (ceilLog (longest ts.toList)) k tr

structure Trace where
  stage1 : ByteArray
  tensorSeed : ByteArray
  logJ : Nat
  alphaSeed : ByteArray
  alpha : Array Int
  lam : Array Words
  mu : Array Words
  diag : Words
  afterGram : TranscriptV2

def rankWords := FastHidingPcs.PCS_RANK_FAST * 64

/-- The caller passes the entire cascade, including the initial C root.
Only B4 consumes a separate Z root. Use exactly the W0 root span, since
a small leaf can carry multiple images. -/
def afterStage (s : Srel.SrelBundle) (columns : Nat) (ts : Array TableSummaryV2)
    (roots : Words) (k w0Rings : Nat) (rounds : Rounds) (first : ByteArray × TranscriptV2) :
    Option Trace := do
  let j := logJ s ts
  guard (j ≤ 38)
  let (tensorSeed,tr) := first.2.squeezeDigest "tensor-bin1/v3".toUTF8
  let tr ← links s ts k rounds tr
  let tr := tr.absorbRings "folded/u-ygz".toUTF8 (roots.extract rankWords (2*rankWords))
  let (alphaSeed,tr) := tr.squeezeDigest "shared-alpha".toUTF8
  let a ← alpha alphaSeed k
  let tr := if columns == 5 then
    tr.absorbRings "folded/u-z".toUTF8 (roots.extract (2*rankWords) (3*rankWords)) else tr
  let start := if columns == 5 then 3*rankWords else 2*rankWords
  let tr := tr.absorbRings "folded/u-0".toUTF8 (roots.extract start (start+64*w0Rings))
  guard (tr.buf.size + 4096 ≤ 262144)
  let (lam,tr) ← draws "folded/gram-lam" 18 tr #[]
  let (mu,tr) ← draws "folded/gram-mu" 18 tr #[]
  let (diag,tr) ← draw tr "folded/gram-diag"
  return ⟨first.1,tensorSeed,j,alphaSeed,a,lam,mu,diag,tr⟩

/-- Recover the public arity for unlinked single-table B4 and PM60,
and the explicit wide or ordinary PM60 multi-table schedule. -/
def expectedK (s : Srel.SrelBundle) (columns : Nat) (ts : Array TableSummaryV2) :
    Option Nat := do
  let long := longest ts.toList
  if verifierWide s ts then return 1024
  if columns == 5 then
    guard (single s)
    return 2 ^ min 10 (ceilLog long)
  guard (columns == 3)
  return 2 ^ min 7 (ceilLog long)

def shapeChecks (s : Srel.SrelBundle) (columns : Nat)
    (ts : Array TableSummaryV2) (roots : Words) (k w0Rings : Nat) : Option Unit := do
  guard (s.tables.size == ts.size && 0 < k && k ≤ 1024 && 0 < w0Rings)
  guard (expectedK s columns ts == some k)
  guard ((ts.zipIdx).all fun (t,i) => t.tableIdx == i && t.packRows == 1 &&
    0 < t.activeRows.toNat && t.activeRows.toNat ≤ 2^30 &&
    t.numPanels.toNat == panels t.activeRows.toNat k)
  guard (columns != 5 || eligible s ts)
  let stop := (if columns == 5 then 3 else 2)*rankWords + 64*w0Rings
  guard (stop ≤ roots.size && (roots.extract 0 stop).all fun x => x.toNat < 2^32)

def replay (s : Srel.SrelBundle) (columns tag : Nat) (vk stmt : ByteArray)
    (ts : Array TableSummaryV2) (roots : Words) (k w0Rings : Nat) (rounds : Rounds) :
    Option Trace := do
  shapeChecks s columns ts roots k w0Rings
  let first ← stageOne columns (verifierWide s ts) tag vk stmt ts (roots.extract 0 rankWords)
  afterStage s columns ts roots k w0Rings rounds first

/-- Diagnostic parity packet: three 32-byte digests, signed row-major
alpha as two's-complement bytes, and 37 E4s as little-endian u64 limbs. -/
def packet (t : Trace) : ByteArray :=
  let b := t.stage1 ++ t.tensorSeed ++ t.alphaSeed ++ ByteArray.mk (t.alpha.map fun x => (x % 256).toNat.toUInt8)
  (t.lam ++ t.mu ++ #[t.diag]).foldl (fun b e => writeWords e 4 0 b) b

/-! ## Rejection order and transcript invariants -/

/-- Refill granularity cannot affect a completed alpha sample. A later
block contributes only after all previously accepted bytes. -/
theorem alpha_stable {n : Nat} {bytes : List UInt8} {a : Array Int}
    (ok : selectAlpha n bytes = some a) (suffix : List UInt8) :
    selectAlpha n (bytes ++ suffix) = some a := by
  simp only [selectAlpha] at ok ⊢
  split at ok
  · rename_i enough
    rw [List.filter_append, ite_eq_left (by rw [List.length_append]; omega),
      List.take_append_of_le_length enough]
    exact ok
  · contradiction

theorem alpha_exact {seed : ByteArray} {k : Nat} {a : Array Int}
    (ok : alpha seed k = some a) :
    a.size = 18*k ∧ (∀ x ∈ a, -127 ≤ x ∧ x ≤ 127) ∧
    ∀ extra, selectAlpha (18*k) (stream seed (((18*k+63)/64 + 16) + extra)) = some a := by
  refine ⟨?_, ?_, fun extra => ?_⟩
  · simp only [alpha,selectAlpha] at ok
    split at ok
    · rename_i h
      cases ok
      simp [Nat.min_eq_left h]
    · contradiction
  · simp only [alpha,selectAlpha] at ok
    split at ok
    · cases ok
      intro x hx
      obtain ⟨b,hb,rfl⟩ := List.mem_map.mp (List.mem_toArray.mp hx)
      have ne := (List.mem_filter.mp (List.mem_of_mem_take hb)).2
      have h255 : b.toNat ≠ 255 := fun h => (bne_iff_ne.mp ne)
        (UInt8.toNat_inj.mp h)
      have := b.toNat_lt
      omega
    · contradiction
  · unfold stream
    rw [List.range_add,List.flatMap_append]
    exact alpha_stable ok _

def Canonical (v : Words) : Prop := v.size = 4 ∧ ∀ x ∈ v, x < SinterVerifier.p

private theorem limbBlock_lt (seed : ByteArray) (i : Nat) :
    ∀ x ∈ limbBlock seed i, x < SinterVerifier.p :=
  fun _ hx => of_decide_eq_true (List.mem_filter.mp hx).2

/-- Every successful E4 consumes four canonical limbs, in first-accepted
order even if the first 64-byte block supplied fewer than four. -/
theorem limbs_exact {seed : ByteArray} {v : Words} (ok : limbs seed = some v) :
    Canonical v ∧ ∀ rest : List UInt64,
      v.toList = (((List.range 16).flatMap (limbBlock seed)) ++ rest).take 4 := by
  let first := limbBlock seed 0
  let more := (List.range 15).flatMap (fun i => limbBlock seed (i+1))
  have blocks : (List.range 16).flatMap (limbBlock seed) = first ++ more := by
    rw [show 16 = 1+15 from rfl,List.range_add,List.flatMap_append,List.flatMap_map]
    simp [first,more,Nat.add_comm]
  let used := if 4 ≤ first.length then first else first ++ more
  change (if 4 ≤ used.length then some (used.take 4).toArray else none) = some v at ok
  split at ok
  · rename_i enough
    cases ok
    refine ⟨⟨by simp [Nat.min_eq_left enough], ?_⟩, ?_⟩
    · intro x hx
      have h := List.mem_of_mem_take (List.mem_toArray.mp hx)
      unfold used at h
      split at h
      · exact limbBlock_lt _ _ x h
      · rcases List.mem_append.mp h with h | h
        · exact limbBlock_lt _ _ x h
        · obtain ⟨i,_,hi⟩ := List.mem_flatMap.mp h
          exact limbBlock_lt _ _ x hi
    · intro rest
      rw [List.toList_toArray,blocks]
      unfold used at enough ⊢
      split
      · rename_i h
        rw [List.append_assoc,List.take_append_of_le_length h]
      · rename_i h
        rw [ite_eq_right h] at enough
        rw [List.take_append_of_le_length enough]
  · contradiction

theorem draw_exact {tr out : TranscriptV2} {tag : String} {v : Words}
    (ok : draw tr tag = some (v,out)) : Canonical v ∧ out = advance tr tag := by
  simp only [draw,bind,Option.bind] at ok
  split at ok
  · contradiction
  · rename_i x hx
    cases ok
    exact ⟨(limbs_exact hx).1,rfl⟩

def batchState (tag : String) (n : Nat) (tr : TranscriptV2) : TranscriptV2 :=
  (List.replicate n tag).foldl advance tr

theorem draws_exact {tr out : TranscriptV2} {tag : String} {n : Nat} {xs ys : Array Words}
    (ok : draws tag n tr xs = some (ys,out)) (init : ∀ v ∈ xs, Canonical v) :
    ys.size = xs.size + n ∧ (∀ v ∈ ys, Canonical v) ∧ out = batchState tag n tr := by
  induction n generalizing tr xs with
  | zero =>
    rw [draws] at ok
    cases ok
    exact ⟨rfl,init,rfl⟩
  | succ n ih =>
    rw [draws] at ok
    cases h : draw tr tag with
    | none => simp [h] at ok
    | some pair =>
      obtain ⟨v,next⟩ := pair
      obtain ⟨valid,rfl⟩ := draw_exact h
      simp only [h,bind,Option.bind] at ok
      obtain ⟨count,all,state⟩ := ih ok (by
        intro w hw
        rcases Array.mem_push.mp hw with hw | rfl
        · exact init w hw
        · exact valid)
      rw [Array.size_push] at count
      refine ⟨by omega,all,?_⟩
      simpa only [batchState,List.replicate_succ,List.foldl_cons] using state

/-- Absorptions skipped by PM60 must also be skipped in the preimage
of every Gram challenge. This split is independent of the wide label. -/
def gramStart (columns : Nat) (roots : Words) (w0Rings : Nat)
    (tr : TranscriptV2) : TranscriptV2 :=
  if columns == 5 then
    (tr.absorbRings "folded/u-z".toUTF8 (roots.extract (2*rankWords) (3*rankWords))).absorbRings
      "folded/u-0".toUTF8 (roots.extract (3*rankWords) (3*rankWords+64*w0Rings))
  else
    tr.absorbRings "folded/u-0".toUTF8 (roots.extract (2*rankWords) (2*rankWords+64*w0Rings))

def ChallengeShape (t : Trace) (k : Nat) : Prop :=
  t.logJ ≤ 38 ∧ t.alpha.size = 18*k ∧ (∀ x ∈ t.alpha, -127 ≤ x ∧ x ≤ 127) ∧
  t.lam.size = 18 ∧ t.mu.size = 18 ∧ (∀ v ∈ t.lam, Canonical v) ∧
  (∀ v ∈ t.mu, Canonical v) ∧ Canonical t.diag

theorem afterStage_exact {s : Srel.SrelBundle} {columns : Nat} {ts : Array TableSummaryV2}
    {roots : Words} {k w0Rings : Nat} {rounds : Rounds} {first : ByteArray × TranscriptV2}
    {t : Trace} (ok : afterStage s columns ts roots k w0Rings rounds first = some t) :
    let j := first.2.squeezeDigest "tensor-bin1/v3".toUTF8
    t.stage1 = first.1 ∧ t.tensorSeed = j.1 ∧ t.logJ = logJ s ts ∧ ChallengeShape t k ∧
    ∃ linkState, links s ts k rounds j.2 = some linkState ∧
      let y := linkState.absorbRings "folded/u-ygz".toUTF8 (roots.extract rankWords (2*rankWords))
      let a := y.squeezeDigest "shared-alpha".toUTF8
      t.alphaSeed = a.1 ∧ alpha a.1 k = some t.alpha ∧
      t.afterGram = advance (batchState "folded/gram-mu" 18
        (batchState "folded/gram-lam" 18 (gramStart columns roots w0Rings a.2)))
          "folded/gram-diag" := by
  simp only [afterStage, bind, Option.bind_eq_some_iff] at ok
  obtain ⟨_,hj,link,hl,a,ha,_,_,⟨lam,tr₁⟩,h₁,⟨mu,tr₂⟩,h₂,⟨diag,tr₃⟩,h₃,h⟩ := ok
  cases h
  have hlog : logJ s ts ≤ 38 := by
    by_cases h : logJ s ts ≤ 38
    · exact h
    · simp [guard,h] at hj
  obtain ⟨lenA,bound,_⟩ := alpha_exact ha
  obtain ⟨lenL,allL,stateL⟩ := draws_exact h₁ (by simp)
  obtain ⟨lenM,allM,stateM⟩ := draws_exact h₂ (by simp)
  obtain ⟨valid,stateD⟩ := draw_exact h₃
  refine ⟨rfl,rfl,rfl,⟨hlog,lenA,bound,lenL,lenM,allL,allM,valid⟩,link,hl,rfl,ha,?_⟩
  dsimp only
  rw [stateD,stateM,stateL]
  unfold gramStart
  split <;> rfl

/-- A completed prefix includes the digest checked against *all* summaries.
This also recovers the executable tensor from its public transcript and
certifies the shape of every field draw supplied to the Gram equations. -/
theorem replay_exact {s : Srel.SrelBundle} {columns tag : Nat} {vk stmt : ByteArray}
    {ts : Array TableSummaryV2} {roots : Words} {k w0Rings : Nat} {rounds : Rounds}
    {t : Trace} (ok : replay s columns tag vk stmt ts roots k w0Rings rounds = some t) :
    ChallengeShape t k ∧ t.logJ = logJ s ts ∧
    ∃ tr, stageOne columns (verifierWide s ts) tag vk stmt ts (roots.extract 0 rankWords)
        = some (t.stage1,tr) ∧
      t.tensorSeed = (tr.squeezeDigest "tensor-bin1/v3".toUTF8).1 ∧
      afterStage s columns ts roots k w0Rings rounds (t.stage1,tr) = some t := by
  simp only [replay,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨_,_,⟨digest,tr⟩,stage,h⟩ := ok
  obtain ⟨d,j,l,shape,_⟩ := afterStage_exact h
  exact ⟨shape,l,tr,by rw [d]; exact stage,j,by rw [d]; exact h⟩

/-- On summaries stamped by the prover the reader continues from the
prover's state, with no digest-equality premise. The shape checks remain
executable and either reject early or select the same continuation. -/
theorem replay_generated {d : Schedule} {ts : Array TableSummaryV2} (h : Legal d ts)
    (profile : V03.Ordinary) (vk stmt : ByteArray) (roots : Words)
    (w0Rings : Nat) (rounds : Rounds) (hv : vk.size = 32) (hs : stmt.size = 32)
    (hu : (roots.extract 0 rankWords).size = rankWords)
    (hw : ((roots.extract 0 rankWords).all fun v => v.toNat < 2^32) = true) :
    let first := firstStage d profile vk stmt ts (roots.extract 0 rankWords)
    let sent := stamp ts first.1
    let c := (d.receipt profile).columns
    replay d.bundle c (d.receipt profile).tag vk stmt sent roots (d.k ts) w0Rings rounds =
      (shapeChecks d.bundle c sent roots (d.k ts) w0Rings).bind (fun _ =>
        afterStage d.bundle c sent roots (d.k ts) w0Rings rounds first) := by
  have eq := (stage_one_agreement h profile vk stmt (roots.extract 0 rankWords) hv hs hu hw).1
  intro first sent c
  unfold sent first c replay
  simp only [eq,bind,Option.bind]

/-- Future wire messages do not influence the copy-link transcript.
The cutoff counts individual E4s, even inside a partially used Slot8. -/
def Agree (xs ys : Rounds) (i len : Nat) : Prop :=
  ∀ j, i ≤ j → j < i+len → readE4 xs j = readE4 ys j

private theorem many_agree {xs ys : Rounds} {i len : Nat} (same : Agree xs ys i len)
    (tr : TranscriptV2) : absorbMany xs len i tr = absorbMany ys len i tr := by
  induction len generalizing i tr with
  | zero => rfl
  | succ len ih =>
    rw [absorbMany,absorbMany,same i (by omega) (by omega)]
    cases readE4 ys i with
    | none => rfl
    | some v =>
      exact ih (i := i+1) (fun j hj h => same j (by omega) (by omega)) (tr.absorbE4 v)

private theorem rows_agree {xs ys : Rounds} {i n : Nat} (same : Agree xs ys i (3*n))
    (tr : TranscriptV2) : rowRounds xs n i tr = rowRounds ys n i tr := by
  induction n generalizing i tr with
  | zero => rfl
  | succ n ih =>
    have start : Agree xs ys i 3 := fun j hj he => same j hj (by omega)
    rw [rowRounds,rowRounds,many_agree start]
    cases absorbMany ys 3 i tr with
    | none => rfl
    | some u =>
      exact ih (i := i+3) (fun j hj he => same j (by omega) (by omega))
        (advance (if i == 0 then advance u "oblige" else u) "variable")

theorem copy_prefix {xs ys : Rounds} {n k : Nat} (same : Agree xs ys 0 (3*n+6+k))
    (tr : TranscriptV2) : copyTranscript xs n k tr = copyTranscript ys n k tr := by
  have rows : Agree xs ys 0 (3*n) := fun j hj he => same j hj (by omega)
  have cubic : Agree xs ys (3*n) 4 := fun j hj he => same j (by omega) (by omega)
  have blind : Agree xs ys (3*n+4) 2 := fun j hj he => same j (by omega) (by omega)
  have col : Agree xs ys (3*n+6) k := fun j hj he => same j (by omega) (by omega)
  simp only [copyTranscript,rows_agree rows,many_agree cubic,many_agree blind,many_agree col]

end Spliff.FoldedPrefix
open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.FoldedPrefix.alpha_exact
  Spliff.FoldedPrefix.limbs_exact
  Spliff.FoldedPrefix.afterStage_exact
  Spliff.FoldedPrefix.replay_exact
  Spliff.FoldedPrefix.replay_generated
  Spliff.FoldedPrefix.copy_prefix
