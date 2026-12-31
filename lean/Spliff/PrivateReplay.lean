import Spliff.PrivateFixture

/-! # Public replay for the two private product tables

The only statement data are the public product bits and the application
frame. The copy is on a private input. The reader consumes the masked
link messages from the receipt and checks the public interpolation chain.
The first sum and the two endpoint obligations require opened pads.
-/
namespace Spliff.WholeSystemSecurity.PrivateFixture
open Spliff.SingleRingZeroBridge Spliff.SingleRingZeroBridge.Slot
open Spliff.SinterVerifier Spliff.SinterVerifier.Splf60V2 Spliff.FoldedPrefix
open PositiveConeGram.SchwartzZippel Lean.Grind
set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

/-- The low bit of the polynomial exponent selects the outer pair. -/
def field (w : Words) : E4 :=
  let f := fun i => Fin.ofNat P60 (atW w i).toNat
  ⟨⟨f 0, f 2⟩,⟨f 1, f 3⟩⟩

def coin (tr : TranscriptV2) (tag : String) : Option (E4 × TranscriptV2) := do
  let (w,tr) ← draw tr tag
  return (field w,tr)

/-- Read packed messages while absorbing the original words. -/
def collect (rs : Rounds) : Nat → Nat → TranscriptV2 → Array E4 → Option (Array E4 × TranscriptV2)
  | 0, _, tr, acc => some (acc,tr)
  | n+1, i, tr, acc => do
    let w ← readE4 rs i
    collect rs n (i+1) (tr.absorbE4 w) (acc.push (field w))

structure MaskedRow where
  values : Array E4
  x : E4

def MaskedRow.sum (r : MaskedRow) : E4 := r.values[0]?.getD 0 + r.values[1]?.getD 0

/-- Newton form at 0,1,2, as in links/protocol.rs. -/
def MaskedRow.poly (r : MaskedRow) : Quad E4 :=
  let a := r.values[0]?.getD 0
  let b := r.values[1]?.getD 0
  let c := r.values[2]?.getD 0
  let slope := b-a
  let q := (c-b-slope)*FastHidingPcs.inv2E4
  ⟨a,slope-q,q⟩

def MaskedRow.value (r : MaskedRow) := r.poly.eval r.x

/-- The first sum enters the ledger. All subsequent sums must equal
the running value, including the first two entries of the cubic grid. -/
def chain : List MaskedRow → E4 → Bool
  | [], _ => true
  | r::rs, last =>
    decide (r.value = (match rs with | [] => last | q::_ => q.sum)) && chain rs last

private def firstCoin (i : Nat) (tr : TranscriptV2) : Option (E4 × TranscriptV2) :=
  if i == 0 then coin tr "oblige" else some (0,tr)

def readRows (rs : Rounds) : Nat → Nat → TranscriptV2 →
    Option (List MaskedRow × E4 × TranscriptV2)
  | 0, _, tr => some ([],0,tr)
  | n+1, i, tr => do
    let (grid,tr) ← collect rs 3 i tr #[]
    let (ob,tr) ← firstCoin i tr
    let (x,tr) ← coin tr "variable"
    let (rest,_,tr) ← readRows rs n (i+3) tr
    return (⟨grid,x⟩::rest,ob,tr)

structure LinkData where
  tau : Array E4
  fixedTie : E4
  oblige1 : E4
  rows : List MaskedRow
  cubic : Array E4
  extra : E4
  send : E4 × E4
  columns : E4 × E4
  partials : Array E4
  oblige2 : E4
  oblige3 : E4
  finalState : TranscriptV2

/-- Challenge order of the one-copy game. The first ledger draw occurs
after the first grid and before its variable. -/
def LinkData.draw (d : LinkData) :=
  ((d.fixedTie,d.oblige1), (d.rows.map MaskedRow.x,d.extra), d.columns, (d.oblige2,d.oblige3))

def LinkData.cubicSum (d : LinkData) := d.cubic[0]?.getD 0 + d.cubic[1]?.getD 0

def LinkData.cubicAt (d : LinkData) :=
  NarrowRange.Grid.interpolate 3 (fun i => d.cubic[i]?.getD 0)

def readCopy (rs : Rounds) (tr : TranscriptV2) : Option LinkData := do
  let tr := tr.absorbBytes "links/e4/hiding/v1".toUTF8 ByteArray.empty
  let (tau,tr) ← draws "tau" 8 tr #[]
  let (fixedTie,tr) ← coin tr "fixed-tie"
  let tr := (tr.absorbBytes "sumcheck".toUTF8 "row".toUTF8).absorbU64 (8:Nat).toUInt64
  let tr := ((tr.absorbU64 2).absorbE4 #[0,0,0,0]).absorbU64 3
  let (rows,ob1,tr) ← readRows rs 8 0 tr
  let (cubic,tr) ← collect rs 4 24 tr #[]
  let (extra,tr) ← coin tr "variable"
  let (sent,tr) ← collect rs 2 28 tr #[]
  let (ob2,tr) ← coin tr "oblige"
  let (u,tr) ← coin tr "column-batch"
  let (v,tr) ← coin tr "column-batch"
  let (partials,tr) ← collect rs 128 30 tr #[]
  let (ob3,tr) ← coin tr "oblige"
  return ⟨tau.map field,fixedTie,ob1,rows,cubic,extra,(sent[0]?.getD 0,sent[1]?.getD 0),
    (u,v),partials,ob2,ob3,tr⟩

structure PrivateView where
  view : FoldedBinding.View
  linkData : LinkData

def PrivateView.alpha (v : PrivateView) (r : Fin 18) (a : Fin 128) :=
  v.view.draws.alpha[a.val * 18 + r.val]!

def PrivateView.projection (v : PrivateView) :=
  tensor v.view.draws.tensorSeed 8 (by decide)

def readPrivate (rel stmt raw : ByteArray) : Option PrivateView := do
  let v ← FoldedBinding.read rel stmt raw 128 12 660
  let p := v.receipt
  guard (v.relation = bundle ∧ p.columns = 3 ∧ p.profileTag = 2 ∧
    p.tables.map (·.activeRows.toNat) = #[129,129] ∧ v.draws.logJ = 8)
  let first ← Folded.stageOne p.columns (Folded.B4Domain.verifierWide v.relation p.tables)
    p.profileTag p.vkDigest p.statementDigest p.tables (p.cascadeCommitments.extract 0 rankWords)
  let d ← readCopy p.sumcheckRounds (advance first.2 "tensor-bin1/v3")
  guard (chain d.rows d.cubicSum ∧ d.extra ≠ 0 ∧ d.extra ≠ 1)
  return ⟨v,d⟩

/-- Consecutive messages decoded from exactly the verifier's E4 cursor. -/
def Wire (rs : Rounds) : Nat → List E4 → Prop
  | _, [] => True
  | i, x::xs => (∃ w, readE4 rs i = some w ∧ x = field w) ∧ Wire rs (i+1) xs

def Grids (rs : Rounds) : Nat → List MaskedRow → Prop
  | _, [] => True
  | i, q::qs => q.values.size = 3 ∧ Wire rs i q.values.toList ∧ Grids rs (i+3) qs

theorem coin_state {tr out : TranscriptV2} {tag : String} {x : E4}
    (ok : coin tr tag = some (x,out)) :
    out = advance tr tag ∧ ∃ w, draw tr tag = some (w,out) ∧ x = field w := by
  unfold coin at ok
  obtain ⟨⟨w,u⟩,h,ok⟩ := Option.bind_eq_some_iff.mp ok
  cases ok
  exact ⟨(draw_exact h).2,w,h,rfl⟩

theorem collect_spec {rs : Rounds} {tr out : TranscriptV2} {acc vs : Array E4} {n i : Nat}
    (ok : collect rs n i tr acc = some (vs,out)) :
    absorbMany rs n i tr = some out ∧ vs.size = acc.size + n ∧
      ∃ xs, vs.toList = acc.toList ++ xs ∧ Wire rs i xs := by
  induction n generalizing i tr acc with
  | zero =>
    rw [collect] at ok
    cases ok
    exact ⟨rfl,rfl,[],by simp,trivial⟩
  | succ n ih =>
    rw [collect] at ok
    obtain ⟨w,h,rest⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨state,len,xs,eq,wire⟩ := ih rest
    rw [Array.size_push] at len
    refine ⟨?_,by omega,field w :: xs,?_,⟨w,h,rfl⟩,wire⟩
    · rw [absorbMany,h]
      exact state
    · simpa using eq

private theorem from_empty {rs : Rounds} {tr out : TranscriptV2} {vs : Array E4} {n i : Nat}
    (ok : collect rs n i tr #[] = some (vs,out)) :
    absorbMany rs n i tr = some out ∧ vs.size = n ∧ Wire rs i vs.toList := by
  obtain ⟨state,len,xs,eq,wire⟩ := collect_spec ok
  exact ⟨state,by simpa using len,by rw [eq]; exact wire⟩

theorem rows_spec {rs : Rounds} {tr out : TranscriptV2} {rows : List MaskedRow}
    {ob : E4} {n i : Nat} (ok : readRows rs n i tr = some (rows,ob,out)) :
    rowRounds rs n i tr = some out ∧ rows.length = n ∧ Grids rs i rows := by
  induction n generalizing i tr rows ob with
  | zero =>
    rw [readRows] at ok
    cases ok
    exact ⟨rfl,rfl,trivial⟩
  | succ n ih =>
    rw [readRows] at ok
    obtain ⟨⟨g,t₀⟩,hg,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨o,t₁⟩,ho,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨x,t₂⟩,hx,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨rest,o',t₃⟩,hr,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    obtain ⟨state,len,wire⟩ := from_empty hg
    obtain ⟨tail,size,grids⟩ := ih hr
    have step : t₁ = if i == 0 then advance t₀ "oblige" else t₀ := by
      unfold firstCoin at ho
      split at ho
      · rename_i h
        rw [ite_eq_left h]
        exact (coin_state ho).1
      · rename_i h
        rw [ite_eq_right h]
        cases ho
        rfl
    refine ⟨?_,by simp [size],len,wire,grids⟩
    rw [rowRounds,state]
    rw [(coin_state hx).1,step] at tail
    exact tail

structure CopyShape (rs : Rounds) (d : LinkData) : Prop where
  tau : d.tau.size = 8
  count : d.rows.length = 8
  grids : Grids rs 0 d.rows
  cubicSize : d.cubic.size = 4
  cubic : Wire rs 24 d.cubic.toList
  send : Wire rs 28 [d.send.1,d.send.2]
  countZ : d.partials.size = 128
  partials : Wire rs 30 d.partials.toList

private theorem pair_wire {rs : Rounds} {sent : Array E4} (len : sent.size = 2)
    (h : Wire rs 28 sent.toList) :
    Wire rs 28 [sent[0]?.getD 0,sent[1]?.getD 0] := by
  rw [← Array.getElem?_toList, ← Array.getElem?_toList]
  have size : sent.toList.length = 2 := by simpa
  generalize sent.toList = xs at *
  match xs with
  | [a,b] => exact h
  | [] | [_] | _::_::_::_ => simp at size

theorem readCopy_sound {rs : Rounds} {tr : TranscriptV2} {d : LinkData}
    (ok : readCopy rs tr = some d) :
    CopyShape rs d ∧ copyTranscript rs 8 128 tr = some d.finalState := by
  unfold readCopy at ok
  obtain ⟨⟨tau,t₁⟩,hτ,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨fixed,t₂⟩,hf,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨rows,o₁,t₃⟩,hr,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨cubic,t₄⟩,hc,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨extra,t₅⟩,he,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨sent,t₆⟩,hs,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨o₂,t₇⟩,ho₂,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨u,t₈⟩,hu,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨v,t₉⟩,hv,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨partials,t₁₀⟩,hp,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨o₃,t₁₁⟩,ho₃,ok⟩ := Option.bind_eq_some_iff.mp ok
  cases ok
  obtain ⟨tauSize,_,tauState⟩ := draws_exact hτ (by simp)
  obtain ⟨rowsState,len,grids⟩ := rows_spec hr
  obtain ⟨cubicState,cl,cw⟩ := from_empty hc
  obtain ⟨sentState,sl,sw⟩ := from_empty hs
  obtain ⟨partialsState,pl,pw⟩ := from_empty hp
  refine ⟨⟨by simpa using tauSize,len,grids,cl,cw,pair_wire sl sw,pl,pw⟩,?_⟩
  have tauEq : t₁ = (List.range 8).foldl (fun t _ => advance t "tau")
      (tr.absorbBytes "links/e4/hiding/v1".toUTF8 ByteArray.empty) := tauState
  rw [(coin_state hf).1,tauEq] at rowsState
  rw [(coin_state he).1] at sentState
  rw [(coin_state hv).1,(coin_state hu).1,(coin_state ho₂).1] at partialsState
  simp only [copyTranscript,rowsState,bind,Option.bind]
  rw [show 3 * 8 = (24:Nat) from rfl,cubicState]
  dsimp only
  rw [show 24 + 4 = (28:Nat) from rfl,sentState]
  dsimp only
  rw [show 24 + 6 = (30:Nat) from rfl,partialsState, (coin_state ho₃).1]
  rfl

private theorem links_eq {ts : Array TableSummaryV2} (rows : ts.map (·.activeRows.toNat) = #[129,129])
    (rs : Rounds) (tr : TranscriptV2) :
    links bundle ts 128 rs tr = copyTranscript rs 8 128 tr := by
  have h := congrArg Array.toList rows
  rw [Array.toList_map] at h
  change _ = [129,129] at h
  obtain ⟨a,as',eq,ha,h⟩ := List.map_eq_cons_iff.mp h
  obtain ⟨b,bs,eq',hb,h⟩ := List.map_eq_cons_iff.mp h
  rw [eq',List.map_eq_nil_iff.mp h] at eq
  have ht : ts = #[a,b] := Array.toList_inj.mp eq
  rw [ht]
  change a.activeRows.toNat = 129 at ha
  change b.activeRows.toNat = 129 at hb
  simp [links, bundle, Folded.B4Domain.linked, link, guard, bind, Option.bind, pure,
    Folded.B4Domain.longest,ha,hb]
  rfl

def PrivateView.CoinBinding (v : PrivateView) : Prop :=
  let p := v.view.receipt
  ∃ tr, Folded.stageOne p.columns (Folded.B4Domain.verifierWide v.view.relation p.tables)
    p.profileTag p.vkDigest p.statementDigest p.tables (p.cascadeCommitments.extract 0 rankWords)
        = some (v.view.draws.stage1,tr) ∧
    readCopy p.sumcheckRounds (advance tr "tensor-bin1/v3") = some v.linkData ∧
    links v.view.relation p.tables 128 p.sumcheckRounds (advance tr "tensor-bin1/v3") =
      some v.linkData.finalState ∧
    v.view.draws.alphaSeed =
      ((v.linkData.finalState.absorbRings "folded/u-ygz".toUTF8
        (p.cascadeCommitments.extract rankWords (2*rankWords))).squeezeDigest "shared-alpha".toUTF8).1

structure PrivateRead (rel stmt raw : ByteArray) (v : PrivateView) : Prop where
  checked : FoldedBinding.Bound rel stmt raw 128 12 660 v.view
  relation : v.view.relation = bundle
  mode : v.view.receipt.columns = 3
  tag : v.view.receipt.profileTag = 2
  rows : v.view.receipt.tables.map (·.activeRows.toNat) = #[129,129]
  framed : verifyStatementTrailer bundle #[129,129] stmt
  dimension : v.view.draws.logJ = v.projection.logM
  alpha : ∀ r a, -127 ≤ v.alpha r a ∧ v.alpha r a ≤ 127
  wire : CopyShape v.view.receipt.sumcheckRounds v.linkData
  coins : v.CoinBinding
  publicChecks : chain v.linkData.rows v.linkData.cubicSum
  nonzero : v.linkData.extra ≠ 0
  notOne : v.linkData.extra ≠ 1

private theorem guard_ok {α : Type} {P : Prop} [Decidable P] {f : Unit → Option α} {x : α} :
    (guard P >>= f) = some x ↔ P ∧ f () = some x := by
  by_cases hp : P <;> simp [guard, hp, bind, pure, failure]

theorem readPrivate_sound {rel stmt raw : ByteArray} {v : PrivateView}
    (ok : readPrivate rel stmt raw = some v) : PrivateRead rel stmt raw v := by
  unfold readPrivate at ok
  obtain ⟨b,hb,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨hr,hc,ht,rows,dim⟩,ok⟩ := guard_ok.mp ok
  obtain ⟨first,hf,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨d,hd,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨sums,nz,ne⟩,ok⟩ := guard_ok.mp ok
  cases ok
  have checked := FoldedBinding.read_sound hb
  have framed := checked.statement
  rw [hr,rows] at framed
  obtain ⟨shape,ending⟩ := readCopy_sound hd
  refine ⟨checked,hr,hc,ht,rows,framed,dim,?_,shape,?_,sums,nz,ne⟩
  · intro r a
    have idx : a.val * 18 + r.val < b.draws.alpha.size := by
      rw [checked.challenges.2.1]
      omega
    exact (by
      change -127 ≤ b.draws.alpha[a.val * 18 + r.val]! ∧ b.draws.alpha[a.val * 18 + r.val]! ≤ 127
      rw [getElem!_pos b.draws.alpha (a.val * 18 + r.val) idx]
      exact checked.challenges.2.2.1 _ (Array.getElem_mem idx))
  · obtain ⟨_,_,tr,stage,_,rest⟩ := replay_exact checked.replay
    rw [stage] at hf
    cases hf
    obtain ⟨_,_,_,_,state,linksOK,alphaSeed,_⟩ := afterStage_exact rest
    have eq : links b.relation b.receipt.tables 128 b.receipt.sumcheckRounds
        (advance tr "tensor-bin1/v3") = some d.finalState := by
      rw [hr,links_eq rows]
      exact ending
    have same : state = d.finalState := Option.some.inj (linksOK.symm.trans eq)
    rw [same] at alphaSeed
    exact ⟨tr,stage,hd,eq,alphaSeed⟩

/-! ## From a masked path to the clear quadratic sumcheck

Pads are additional opening data. In Session::begin the constant pad
starts with weight 256. Each row allocates two pads, the two sends use
17 and 18, and the cubic uses 19 through 21. Partial pads start at 22.
-/

def rowMask (s u v x : E4) := s + u*(1-(x+x)) + v*(x*(x-1))

def clearRow (q : Quad E4) (s u v : E4) : Quad E4 :=
  ⟨q.c-s-u, q.b+u+u+v, q.a-v⟩

theorem clearRow_eval (q : Quad E4) (s u v x : E4) :
    (clearRow q s u v).eval x = q.eval x - rowMask s u v x := by
  simp only [clearRow,Quad.eval,rowMask]
  grind only

theorem MaskedRow.endpoints (q : MaskedRow) :
    q.poly.eval 0 + q.poly.eval 1 = q.sum := by
  simp only [MaskedRow.poly,MaskedRow.sum,Quad.eval]
  grind only

def OpensRows (pad : Nat → E4) (lastShift : E4) :
    List MaskedRow → Nat → E4 → Strategy E4 → Prop
  | [], _, s, _ => s = lastShift
  | q::qs, i, s, P =>
    P [] = clearRow q.poly s (pad i) (pad (i+1)) ∧
    OpensRows pad lastShift qs (i+2)
      (rowMask s (pad i) (pad (i+1)) q.x * FastHidingPcs.inv2E4) (afterRound P q.x)

structure LinkData.Opened (d : LinkData) (pad : Nat → E4) (P : Strategy E4)
    (L : GramCounts.Last E4) : Prop where
  rows : OpensRows pad L.shift d.rows 1 (256 * pad 0) P
  sent : L.sent = d.cubicAt
  u : L.u = pad 19
  v : L.v = pad 20
  w : L.w = pad 21
  left : L.p = pad 17
  right : L.q = pad 18

private def start (last : E4) : List MaskedRow → E4
  | [] => last
  | q::_ => q.sum

private theorem clear_path {pad : Nat → E4} {shift last : E4} {qs : List MaskedRow}
    {i : Nat} {s : E4} {P : Strategy E4} (opened : OpensRows pad shift qs i s P)
    (checks : chain qs last) :
    verifyQuadSumcheck (start last qs - (s+s)) P (last - (shift+shift)) 1
      (qs.map MaskedRow.x) = true := by
  induction qs generalizing i s P with
  | nil =>
    change s = shift at opened
    simp [verifyQuadSumcheck,opened,start,Semiring.mul_one]
  | cons q qs ih =>
    obtain ⟨first,rest⟩ := opened
    have cons : chain (q::qs) last = (decide (q.value = start last qs) && chain qs last) := by
      cases qs <;> rfl
    rw [cons,Bool.and_eq_true] at checks
    obtain ⟨point,tail⟩ := checks
    have step : q.poly.eval q.x = start last qs := of_decide_eq_true point
    have endpoints := q.endpoints
    have twice (m : E4) : m * FastHidingPcs.inv2E4 + m * FastHidingPcs.inv2E4 = m := by
      have := FastHidingPcs.two_mul_inv2E4
      grind only
    rw [List.map_cons,verifyQuadSumcheck,Bool.and_eq_true,decide_eq_true_eq]
    constructor
    · rw [first,clearRow_eval,clearRow_eval,start]
      unfold rowMask
      grind only
    · have next := ih rest tail
      rw [twice] at next
      rw [first,clearRow_eval,step]
      exact next

open NarrowRange.Grid in
theorem LinkData.cubic_sum (d : LinkData) : d.cubicAt 0 + d.cubicAt 1 = d.cubicSum := by
  have h : weight 3 0 0 = 1 ∧ weight 3 1 0 = 0 ∧ weight 3 2 0 = 0 ∧ weight 3 3 0 = 0 ∧
      weight 3 0 1 = 0 ∧ weight 3 1 1 = 1 ∧ weight 3 2 1 = 0 ∧ weight 3 3 1 = 0 := by
    decide +kernel
  obtain ⟨a,b,c,e,f,g,h,i⟩ := h
  simp only [cubicAt,cubicSum,interpolate,total,a,b,c,e,f,g,h,i,Semiring.mul_zero,
    Semiring.mul_one,Semiring.add_zero]
  grind only

theorem PrivateRead.sumcheck {rel stmt raw : ByteArray} {v : PrivateView}
    (h : PrivateRead rel stmt raw v) {pad : Nat → E4} {P : Strategy E4} {L : GramCounts.Last E4}
    (opened : v.linkData.Opened pad P L) :
    verifyQuadSumcheck ((P []).eval 0 + (P []).eval 1) P L.input 1
      v.linkData.draw.2.1.1 = true := by
  have root : (P []).eval 0 + (P []).eval 1 =
      start v.linkData.cubicSum v.linkData.rows - (256 * pad 0 + 256 * pad 0) := by
    have count := h.wire.count
    have rows := opened.rows
    cases eq : v.linkData.rows with
    | nil => simp [eq] at count
    | cons q qs =>
      rw [eq] at rows
      have hp := q.endpoints
      rw [rows.1,clearRow_eval,clearRow_eval,start]
      unfold rowMask
      grind only
  rw [root,GramCounts.Last.input,opened.sent,LinkData.cubic_sum]
  exact clear_path opened.rows h.publicChecks

end Spliff.WholeSystemSecurity.PrivateFixture

open PositiveConeGram.AxiomAudit in
#assert_std_axioms
  Spliff.WholeSystemSecurity.PrivateFixture.readCopy_sound
  Spliff.WholeSystemSecurity.PrivateFixture.readPrivate_sound
  Spliff.WholeSystemSecurity.PrivateFixture.PrivateRead.sumcheck
