import Spliff.WholeSystemSecurity
import Spliff.ZeroKnowledge

/-! # Standalone folded transcript dispatch

The prover knows its schedule. The ordinary verifier reconstructs the
wide flag from the wire summaries before rechecking every panel count.
For B4 an automatic choice can itself require the wide domain. Conversely
an unlinked K=1024 schedule still uses the original domain.

We model the public cost and headroom tests as functions. Agreement is
uniform in both, including ties and every possible headroom backoff.
The projected PM60 entry point has a separate retry policy.
-/

namespace Spliff.WholeSystemSecurity.Folded.B4Domain
open Spliff.SinterVerifier Spliff.SinterVerifier.Splf60V2 Spliff.V03
set_option autoImplicit false

inductive Family where
  | pm60 | b4
  deriving DecidableEq

def Family.columns : Family → Nat
  | .pm60 => 3
  | .b4 => 5

/-- The Gram-only uniform-columns binding does not enable link sumchecks. -/
def linked (s : Srel.SrelBundle) : Bool :=
  match s.hotwire with
  | none => false
  | some hw => !hw.regions.isEmpty || !hw.virtualReads.isEmpty ||
      hw.bindings.any (· != .uniformColumns)

def uniform (s : Srel.SrelBundle) : Bool :=
  match s.hotwire with
  | none => false
  | some hw => hw.bindings.any (· == .uniformColumns)

def single (s : Srel.SrelBundle) : Bool := s.tables.size == 1 && !linked s

/-- The preliminary B4 bundle eligibility test. The later layout checks
also bound the sum of active lengths, headroom, offsets and stack sizes. -/
def eligible (s : Srel.SrelBundle) (ts : Array TableSummaryV2) : Bool :=
  ts.size == s.tables.size && !ts.isEmpty &&
    (!(single s) || (s.twistMemories.isEmpty && s.shoutRoms.isEmpty)) &&
    (s.tables.zip ts).all fun (spec,t) =>
      let n := t.activeRows.toNat
      1 ≤ n && 2 ≤ spec.numWires &&
      if single s then n ≤ 65536 && spec.numWires ≤ 131072
      else n ≤ 2^30 && spec.numWires ≤ 524288

def longest : List TableSummaryV2 → Nat
  | [] => 0
  | t :: ts => max t.activeRows.toNat (longest ts)

private theorem long_iff (ts : List TableSummaryV2) :
    512 < longest ts ↔ ∃ t ∈ ts, 512 < t.activeRows.toNat := by
  induction ts with
  | nil => simp [longest]
  | cons t ts ih => simp [longest, ← ih]; omega

def ceilLog (n : Nat) : Nat := if n ≤ 1 then 0 else (n-1).log2 + 1

private theorem short_log {n : Nat} (h : n ≤ 512) : ceilLog n ≤ 9 := by
  unfold ceilLog
  split
  · decide
  · have := (Nat.log2_lt (n := n-1) (k := 9) (by omega)).mpr (by omega)
    omega

/-- Exponents 5 through 10 in order. A strict improvement keeps the
first minimizer, as in Rust min_by_key. Below 32 use the cap itself. -/
def best (cost : Nat → Nat) (cap : Nat) : Nat :=
  [6,7,8,9,10].foldl (fun a b =>
    if b ≤ cap ∧ cost (2^b) < cost (2^a) then b else a) (min 5 cap)

private theorem best_le (cost : Nat → Nat) (cap : Nat) : best cost cap ≤ cap := by
  suffices ∀ (xs : List Nat) (a : Nat), a ≤ cap →
      xs.foldl (fun a b => if b ≤ cap ∧ cost (2^b) < cost (2^a) then b else a) a ≤ cap from
    this _ _ (Nat.min_le_right ..)
  intro xs
  induction xs with
  | nil => exact fun _ h => h
  | cons b bs ih =>
    intro a ha
    rw [List.foldl_cons]
    apply ih
    split <;> omega

/-- At most three halvings take K=1024 down to 128. -/
def backoff (room : Nat → Bool) : Nat → Nat → Nat
  | 0, a => a
  | fuel+1, a => if 7 < a && !room (2^a) then backoff room fuel (a-1) else a

private theorem backoff_le (room : Nat → Bool) (fuel a : Nat) : backoff room fuel a ≤ a := by
  induction fuel generalizing a with
  | zero => exact Nat.le_refl _
  | succ fuel ih =>
    rw [backoff]
    split
    · exact Nat.le_trans (ih _) (Nat.sub_le ..)
    · exact Nat.le_refl _

structure Schedule where
  family : Family
  bundle : Srel.SrelBundle
  explicitWide : Bool
  cost : Nat → Nat
  room : Nat → Bool

def Schedule.exponent (d : Schedule) (ts : Array TableSummaryV2) : Nat :=
  if d.explicitWide then 10 else
  let e := ceilLog (longest ts.toList)
  match d.family with
  | .pm60 => min 7 e
  | .b4 =>
    let cap := min 10 e
    if single d.bundle then cap else
    backoff d.room 3 (if uniform d.bundle then cap else best d.cost cap)

def Schedule.k (d : Schedule) (ts : Array TableSummaryV2) : Nat := 2 ^ d.exponent ts

/-- All tables have positive active length after layout validation. -/
def panels (n k : Nat) : Nat := (n-1) / k + 1

structure Legal (d : Schedule) (ts : Array TableSummaryV2) : Prop where
  nonempty : ts.isEmpty = false
  count : ts.size = d.bundle.tables.size
  b4 : d.family = .b4 → eligible d.bundle ts = true
  wide : d.explicitWide = true → linked d.bundle = true ∧ 512 < longest ts.toList
  shape : ∀ t ∈ ts.toList, 0 < t.activeRows.toNat ∧ t.packRows = 1 ∧
    t.numPanels.toNat = panels t.activeRows.toNat (d.k ts)

def Schedule.proverWide (d : Schedule) (ts : Array TableSummaryV2) : Bool :=
  match d.family with
  | .pm60 => d.explicitWide
  | .b4 => d.k ts == 1024 && linked d.bundle

def verifierWide (s : Srel.SrelBundle) (ts : Array TableSummaryV2) : Bool :=
  linked s && ts.toList.any fun t =>
    512 < t.activeRows.toNat && t.numPanels.toNat == panels t.activeRows.toNat 1024

private theorem arity {d : Schedule} {ts : Array TableSummaryV2} (h : Legal d ts) :
    d.k ts ≤ 512 ∨ d.k ts = 1024 ∧ 512 < longest ts.toList := by
  by_cases req : d.explicitWide = true
  · exact .inr ⟨by simp [Schedule.k, Schedule.exponent,req], (h.wide req).2⟩
  have bound : d.exponent ts ≤ min 10 (ceilLog (longest ts.toList)) := by
    simp only [Schedule.exponent, ite_eq_right req]
    split
    · omega
    · split
      · exact Nat.le_refl _
      · apply Nat.le_trans (backoff_le ..)
        split
        · exact Nat.le_refl _
        · exact best_le ..
  unfold Schedule.k
  by_cases small : d.exponent ts ≤ 9
  · exact .inl (Nat.pow_le_pow_right (by decide : 0 < 2) small)
  · have e : d.exponent ts = 10 := by omega
    refine .inr ⟨by rw [e], ?_⟩
    by_cases short : longest ts.toList ≤ 512
    · have := short_log short
      omega
    · omega

theorem panel_distinguishes {n k : Nat} (hn : 512 < n) (hk : 0 < k) (h : k ≤ 512) :
    panels n 1024 < panels n k := by
  have := Nat.div_le_div_left (a := n-1) h hk
  unfold panels
  omega

/-- The verifier can infer the domain from *any* large table. No cost
oracle, explicit-wide request bit or link flag is carried in the proof. -/
theorem infer_wide {d : Schedule} {ts : Array TableSummaryV2} (h : Legal d ts) :
    verifierWide d.bundle ts = (d.k ts == 1024 && linked d.bundle) := by
  apply Bool.eq_iff_iff.mpr
  simp only [verifierWide, Bool.and_eq_true, List.any_eq_true, decide_eq_true_eq, beq_iff_eq]
  constructor
  · rintro ⟨hl,t,ht,hn,hp⟩
    refine ⟨?_,hl⟩
    rcases arity h with small | large
    · have kp : 0 < d.k ts := Nat.pow_pos (by decide : 0 < 2)
      have lt := panel_distinguishes hn kp small
      rw [← (h.shape t ht).2.2, hp] at lt
      omega
    · exact large.1
  · rintro ⟨hk,hl⟩
    have long : 512 < longest ts.toList := by
      rcases arity h with small | large
      · omega
      · exact large.2
    obtain ⟨t,ht,hn⟩ := (long_iff _).mp long
    exact ⟨hl,t,ht,hn,by rw [(h.shape t ht).2.2,hk]⟩

theorem wide_agreement {d : Schedule} {ts : Array TableSummaryV2} (h : Legal d ts) :
    verifierWide d.bundle ts = d.proverWide ts := by
  rw [infer_wide h]
  cases f : d.family with
  | b4 => simp [Schedule.proverWide, f]
  | pm60 =>
    simp only [Schedule.proverWide, f]
    cases req : d.explicitWide with
    | true => simp [Schedule.k, Schedule.exponent, req, (h.wide req).1]
    | false =>
      have small : d.exponent ts ≤ 7 := by
        simp only [Schedule.exponent,req,f,Bool.false_eq_true, ↓reduceIte]
        exact Nat.min_le_left ..
      have bound : d.k ts ≤ 128 := Nat.pow_le_pow_right (by decide : 0 < 2) small
      simp [show d.k ts ≠ 1024 by omega]

/-- The prover's four domain constants, independently of the verifier's
column decoding in stageOneDomain. -/
def label : Family → Bool → String
  | .pm60, false => "folded/hiding/v6"
  | .pm60, true => "folded/hiding/v6/k1024"
  | .b4, false => "folded/b4/hiding/v4"
  | .b4, true => "folded/b4/hiding/v4/linked/k1024"

theorem domain_agreement {d : Schedule} {ts : Array TableSummaryV2} (h : Legal d ts) :
    stageOneDomain d.family.columns (verifierWide d.bundle ts) =
      some (label d.family (d.proverWide ts)) := by
  rw [wide_agreement h]
  cases d.family <;> cases d.proverWide ts <;> rfl

/-- Preserve link status outside the legacy Receipt projection, which
forgets it for B4. The E4 masking laws are independent of the column key. -/
def Schedule.receipt (d : Schedule) (p : Ordinary) : Receipt :=
  match d.family with
  | .pm60 => .foldedPm60 p (linked d.bundle)
  | .b4 => .foldedB4 p

theorem masking (d : Schedule) (p : Ordinary) :
    ReceiptLayout (d.receipt p) ∧ (d.receipt p).columns = d.family.columns ∧
    (d.receipt p).tag = p.tag ∧ ZK.TerminalLaws p ∧ ZK.FoldedLaws p ∧
    (linked d.bundle = true → ZK.LinkLaws) := by
  have all := ZK.spliff_v03_zk_everywhere.2.1
  refine ⟨(all _).1, ?_, ?_, ?_⟩
  · cases d with | mk family _ _ _ _ => cases family <;> rfl
  · cases d with | mk family _ _ _ _ => cases family <;> rfl
  · cases d.family with
    | pm60 => exact (all (.foldedPm60 p (linked d.bundle))).2
    | b4 =>
      have both : ZK.TerminalLaws p ∧ ZK.FoldedLaws p := (all (.foldedB4 p)).2
      exact ⟨both.1,both.2,(all (.foldedPm60 p (linked d.bundle))).2.2.2⟩

def absorbTable (tr : TranscriptV2) (t : TableSummaryV2) : TranscriptV2 :=
  (tr.absorbU64 t.tableIdx.toUInt64).absorbU64 t.activeRows

/-- Standalone prover through the commitment root. Only the index and
active length of each table enter here, before the digest is filled in. -/
def beforeSqueeze (f : Family) (wide : Bool) (p : Ordinary) (vk stmt : ByteArray)
    (ts : Array TableSummaryV2) (uc : Words) : TranscriptV2 :=
  let tr := (TranscriptV2.new beginDomain vk).absorbBytes (label f wide).toUTF8
    (ByteArray.mk #[p.tag.toUInt8, f.columns.toUInt8])
  let tr := (tr.absorbBytes "statement".toUTF8 stmt).absorbU64 ts.size.toUInt64
  (ts.foldl absorbTable tr).absorbRings "folded/u-c".toUTF8 uc

def firstStage (d : Schedule) (p : Ordinary) (vk stmt : ByteArray)
    (ts : Array TableSummaryV2) (uc : Words) : ByteArray × TranscriptV2 :=
  (beforeSqueeze d.family (d.proverWide ts) p vk stmt ts uc).squeezeDigest
    "folded/stage1".toUTF8

def stamp (ts : Array TableSummaryV2) (digest : ByteArray) : Array TableSummaryV2 :=
  ts.map fun t => { t with stage1Digest := digest }

private theorem stamp_wide (s : Srel.SrelBundle) (ts : Array TableSummaryV2)
    (digest : ByteArray) : verifierWide s (stamp ts digest) = verifierWide s ts := by
  simp [verifierWide,stamp,List.any_map,Function.comp_def]

private theorem stamp_prefix (f : Family) (wide : Bool) (p : Ordinary) (vk stmt : ByteArray)
    (ts : Array TableSummaryV2) (uc : Words) (digest : ByteArray) :
    beforeSqueeze f wide p vk stmt (stamp ts digest) uc = beforeSqueeze f wide p vk stmt ts uc := by
  simp only [beforeSqueeze,stamp,Array.foldl_map]
  rw [Array.size_map]
  rfl

private theorem stamp_ok (ts : Array TableSummaryV2) (digest : ByteArray) :
    ((stamp ts digest).all fun t => ByteArray.beq t.stage1Digest digest) = true := by
  rw [Array.all_eq_true]
  intro i hi
  apply beq_iff_eq.mpr
  simp [stamp]

private theorem checked (f : Family) (wide : Bool) (p : Ordinary) (vk stmt : ByteArray)
    (ts : Array TableSummaryV2) (uc : Words) (hv : vk.size = 32) (hs : stmt.size = 32)
    (hn : ts.isEmpty = false) (hu : uc.size = FastHidingPcs.PCS_RANK_FAST * 64)
    (hw : (uc.all fun v => v.toNat < 2^32) = true)
    (hd : stageOneDomain f.columns wide = some (label f wide)) :
    let result := (beforeSqueeze f wide p vk stmt ts uc).squeezeDigest "folded/stage1".toUTF8
    stageOne f.columns wide p.tag vk stmt (stamp ts result.1) uc = some result := by
  intro result
  have tag : 1 ≤ p.tag ∧ p.tag ≤ 4 := by cases p <;> decide
  have nonempty : (stamp ts result.1).isEmpty = false := by
    simpa [stamp,Array.isEmpty] using hn
  unfold stageOne
  rw [hw]
  simp only [tag.1,tag.2,decide_true,hv,hs,nonempty,hu,hd,beq_self_eq_true,
    Bool.not_false,Bool.true_and,guard,↓reduceIte,bind,pure,Option.bind]
  have eq := stamp_prefix f wide p vk stmt ts uc result.1
  unfold beforeSqueeze absorbTable at eq
  rw [eq]
  change (if ((stamp ts result.1).all fun t => ByteArray.beq t.stage1Digest result.1) = true
    then some () else (none : Option Unit)).bind (fun _ => some result) = some result
  rw [stamp_ok,ite_eq_left rfl]
  rfl

/-- Fill every stage-one digest as the prover does, infer width again
from the stamped summaries, then run the actual Lean stage-one verifier.
The returned state as well as the digest agree. -/
theorem stage_one_agreement {d : Schedule} {ts : Array TableSummaryV2} (h : Legal d ts)
    (p : Ordinary) (vk stmt : ByteArray) (uc : Words) (hv : vk.size = 32) (hs : stmt.size = 32)
    (hu : uc.size = FastHidingPcs.PCS_RANK_FAST * 64)
    (hw : (uc.all fun v => v.toNat < 2^32) = true) :
    let result := firstStage d p vk stmt ts uc
    let sent := stamp ts result.1
    stageOne (d.receipt p).columns (verifierWide d.bundle sent) (d.receipt p).tag vk stmt sent uc =
      some result ∧ (linked d.bundle = true → ZK.LinkLaws) := by
  intro result sent
  obtain ⟨_,cols,tag,_,_,links⟩ := masking d p
  refine ⟨?_,links⟩
  unfold sent
  rw [cols,tag,stamp_wide,wide_agreement h]
  apply checked _ _ p vk stmt ts uc hv hs h.nonempty hu hw
  simpa only [wide_agreement h] using domain_agreement h

private theorem append_size (b c : ByteArray) :
    (ByteArray.append b c).size = b.size + c.size := ByteArray.size_append

private theorem put_size (b : ByteArray) (x : UInt64) : (put64 b x).size = b.size + 8 := by
  simp only [put64,put32,ByteArray.size_push]

private theorem frame_size (tr : TranscriptV2) (kind : UInt8) (l : ByteArray) (n : Nat) :
    (tr.frame kind l n).buf.size = tr.buf.size + l.size + 17 := by
  simp only [TranscriptV2.frame,put_size,append_size,ByteArray.size_push]
  omega

private theorem words_size (uc : Words) (n i : Nat) (b : ByteArray) :
    (writeWords uc n i b).size = b.size + 8*n := by
  induction n generalizing i b with
  | zero => simp [writeWords]
  | succ n ih =>
    rw [writeWords,ih,put_size]
    omega

private theorem tables_size (ts : Array TableSummaryV2) (tr : TranscriptV2) :
    (ts.foldl absorbTable tr).buf.size = tr.buf.size + 50 * ts.size := by
  rw [← Array.foldl_toList, ← Array.length_toList]
  induction ts.toList generalizing tr with
  | nil => simp
  | cons t ts ih =>
    rw [List.foldl_cons, ih, List.length_cons]
    simp only [absorbTable, TranscriptV2.absorbU64,put_size,frame_size,ByteArray.size_empty]
    omega

/-- The exact buffer given to hashKeyed by TranscriptV2.squeezeDigest. -/
def digestInput (f : Family) (wide : Bool) (p : Ordinary) (vk stmt : ByteArray)
    (ts : Array TableSummaryV2) (uc : Words) : ByteArray :=
  ((beforeSqueeze f wide p vk stmt ts uc).frame 5 "folded/stage1".toUTF8 32).buf

/-- With the same public inputs and column root, the wide B4 preimage
contains thirteen extra bytes. No assumption about the hash is needed. -/
theorem b4_inputs_distinct (p : Ordinary) (vk stmt : ByteArray)
    (ts : Array TableSummaryV2) (uc : Words) :
    digestInput .b4 true p vk stmt ts uc ≠ digestInput .b4 false p vk stmt ts uc := by
  intro h
  have size := congrArg ByteArray.size h
  have diff : (label .b4 true).toUTF8.size = (label .b4 false).toUTF8.size + 13 := by decide
  simp only [digestInput,beforeSqueeze,TranscriptV2.absorbRings,words_size,frame_size,
    tables_size,TranscriptV2.absorbU64,put_size,TranscriptV2.absorbBytes,append_size,diff] at size
  omega

end Spliff.WholeSystemSecurity.Folded.B4Domain

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.WholeSystemSecurity.Folded.B4Domain.infer_wide
  Spliff.WholeSystemSecurity.Folded.B4Domain.domain_agreement
  Spliff.WholeSystemSecurity.Folded.B4Domain.masking
  Spliff.WholeSystemSecurity.Folded.B4Domain.stage_one_agreement
  Spliff.WholeSystemSecurity.Folded.B4Domain.b4_inputs_distinct
