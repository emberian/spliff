import PositiveConeGram.Gates
import PositiveConeGram.TopLevel
import Spliff.Builder
import Std.Data.HashMap

namespace ZkEvm

open PositiveConeGram.Gates
open PositiveConeGram.TopLevel
open PositiveConeGram.SchwartzZippel

set_option autoImplicit false
set_option maxHeartbeats 1000000

/-!
# `ZkEvm.ConeAbi` — Single-Source Verified Positive-Cone Circuit IR, Binary `CONE1`/`ZMETA1` Codec & Sequential Bus Uniqueness

Eliminates handwritten C++ circuit twins (`[P0-6]`) and `opaque` unverified `Code` twins (`[P0-5]`):
1. Pure transparent `Cone1Desc` with exact validation predicate `Cone1Desc.wf` matching every bound
   in `generic_cone_check.cpp` (`n, inputs, outputs < 65536`, `2 + inputs + n < 65536`,
   `1 ≤ op.length ≤ 9`, `0 < src < base + i`, `k ∈ [-128, 127]`, `k ≠ 0`).
2. Executable `encodeCone1` and `decodeCone1` with mechanized well-formedness `decodeCone1_wf`,
   `decodeU32LE_pushU32LE` / `decodeI8_encodeI8` roundtrips, and trailing-byte rejection
   `decodeCone1_rejects_trailing`.
3. Pure transparent `ZCircuit` monadic builder emitting `Cone1Desc` + `ZMetaDesc` (nonlinear witness
   gate schedule + `CommittedBus` port wires + `PolyCarry` port wires) together with gate/word
   positive-cone soundness theorems over `ℤ`.
4. Sequential `CommittedBus` state-chain uniqueness theorem `seqLink_perm_exact_counts`: multiset
   permutation + `idx_next = idx + 1` over `ℕ` forces a unique cycle-free `N`-step trace from
   `(0, init)` to `(N, final)` with `rows.length = N`.
-/

/-- Canonical `CONE1` affine positive-cone circuit descriptor. -/
structure Cone1Desc where
  key     : String
  n       : Nat
  inputs  : Nat
  ties    : Nat
  rows    : Array Nat
  outputs : Array Nat
  ops     : Array (List (Nat × Int))
  deriving Repr, DecidableEq

namespace Cone1Desc

def base (d : Cone1Desc) : Nat := 2 + d.inputs + d.n

def totalWires (d : Cone1Desc) : Nat := d.base + d.ops.size

def validKey (s : String) : Bool :=
  let bs := s.toUTF8
  decide (0 < bs.size) && (List.range bs.size).all (fun i =>
    (if h : i < bs.size then bs[i] else 0) != 10)

def validTerm (limit : Nat) (t : Nat × Int) : Bool :=
  decide (0 < t.1 ∧ t.1 < limit ∧ -128 ≤ t.2 ∧ t.2 ≤ 127 ∧ t.2 ≠ 0)

def validOpAt (baseIdx idx : Nat) (op : List (Nat × Int)) : Bool :=
  decide (1 ≤ op.length ∧ op.length ≤ 9) && op.all (validTerm (baseIdx + idx))

/-- Strict well-formedness predicate matching `generic_cone_check.cpp`. -/
def wf (d : Cone1Desc) : Bool :=
  validKey d.key &&
  decide (d.n < 65536 ∧ d.inputs < 65536 ∧ 2 + d.inputs + d.n < 65536 ∧
          d.outputs.size < 65536 ∧ d.inputs + d.outputs.size ≤ 65536 ∧
          d.ties ≤ Nat.min d.inputs d.n ∧ d.rows.size = d.n ∧ d.ops.size ≤ 1000000) &&
  d.rows.all (fun id => decide (id < d.totalWires)) &&
  d.outputs.all (fun id => decide (id < d.totalWires)) &&
  (List.range d.ops.size).all (fun i => validOpAt d.base i (d.ops.getD i []))

/-- Pure integer evaluation of all wires `0 .. totalWires - 1` on `(pub, w)`. -/
def evalTable (d : Cone1Desc) (pub w : Nat → Int) : Array Int := Id.run do
  let mut mem : Array Int := #[0, 1]
  for i in [:d.inputs] do
    mem := mem.push (pub i)
  for i in [:d.n] do
    mem := mem.push (w i)
  for op in d.ops do
    let mut acc : Int := 0
    for (src, k) in op do
      acc := acc + k * mem.getD src 0
    mem := mem.push acc
  return mem

def evalWire (d : Cone1Desc) (pub w : Nat → Int) (id : Nat) : Int :=
  (d.evalTable pub w).getD id 0

/-- Whole-descriptor positive-cone satisfaction over `ℤ`. -/
def Sat (d : Cone1Desc) (pub w : Nat → Int) : Prop :=
  (∀ j, j < d.ties → w j = pub j) ∧
  (∀ i, i < d.n → w i = 0 ∨ w i = 1) ∧
  (∀ r, r < d.rows.size →
    let v := d.evalWire pub w (d.rows.getD r 0)
    v = 0 ∨ v = 1)

end Cone1Desc

/-! ## Binary `CONE1` Serializer & Canonical Parser -/

def byteAt (b : ByteArray) (i : Nat) : UInt8 :=
  if h : i < b.size then b[i] else 0

def pushU32LE (b : ByteArray) (n : Nat) : ByteArray :=
  (((b.push (UInt8.ofNat (n % 256))).push (UInt8.ofNat ((n / 256) % 256))).push
    (UInt8.ofNat ((n / 65536) % 256))).push (UInt8.ofNat ((n / 16777216) % 256))

def readU32LE (b : ByteArray) (pos : Nat) : Option (Nat × Nat) :=
  if pos + 4 ≤ b.size then
    let b0 := (byteAt b pos).toNat
    let b1 := (byteAt b (pos + 1)).toNat
    let b2 := (byteAt b (pos + 2)).toNat
    let b3 := (byteAt b (pos + 3)).toNat
    some (b0 + 256 * b1 + 65536 * b2 + 16777216 * b3, pos + 4)
  else none

def encodeI8 (k : Int) : UInt8 :=
  if k < 0 then UInt8.ofNat (Int.toNat (k + 256)) else UInt8.ofNat (Int.toNat k)

def decodeI8 (b : UInt8) : Int :=
  let v := b.toNat
  if v ≥ 128 then (v : Int) - 256 else (v : Int)

theorem decodeI8_encodeI8 (k : Int) (hlo : -128 ≤ k) (hhi : k ≤ 127) :
    decodeI8 (encodeI8 k) = k := by
  unfold decodeI8 encodeI8
  by_cases hneg : k < 0
  · simp only [hneg, ↓reduceIte]
    have hnat : (UInt8.ofNat (Int.toNat (k + 256))).toNat = Int.toNat (k + 256) := by
      change (Int.toNat (k + 256)) % 256 = Int.toNat (k + 256)
      omega
    rw [hnat]; omega
  · simp only [hneg, ↓reduceIte]
    have hnat : (UInt8.ofNat (Int.toNat k)).toNat = Int.toNat k := by
      change (Int.toNat k) % 256 = Int.toNat k
      omega
    rw [hnat]; omega

def encodeCone1 (d : Cone1Desc) : ByteArray := Id.run do
  let mut b := ("CONE1 " ++ d.key ++ "\n").toUTF8
  for v in [d.n, d.inputs, d.outputs.size, d.ties, d.ops.size] do
    b := pushU32LE b v
  for r in d.rows do
    b := pushU32LE b r
  for o in d.outputs do
    b := pushU32LE b o
  for op in d.ops do
    b := b.push (UInt8.ofNat op.length)
    for (src, k) in op do
      b := (pushU32LE b src).push (encodeI8 k)
  return b

private def readU32Array : Nat → ByteArray → Nat → Array Nat → Option (Array Nat × Nat)
  | 0, _, pos, acc => some (acc, pos)
  | k + 1, bs, pos, acc =>
    match readU32LE bs pos with
    | none => none
    | some (v, pos') => readU32Array k bs pos' (acc.push v)

private def readTerms : Nat → ByteArray → Nat → List (Nat × Int) → Option (List (Nat × Int) × Nat)
  | 0, _, pos, acc => some (acc.reverse, pos)
  | k + 1, bs, pos, acc =>
    match readU32LE bs pos with
    | none => none
    | some (src, pos1) =>
      if pos1 < bs.size then
        let scale := decodeI8 (byteAt bs pos1)
        readTerms k bs (pos1 + 1) ((src, scale) :: acc)
      else none

private def readOps : Nat → ByteArray → Nat → Array (List (Nat × Int)) →
    Option (Array (List (Nat × Int)) × Nat)
  | 0, _, pos, acc => some (acc, pos)
  | k + 1, bs, pos, acc =>
    if pos < bs.size then
      let len := (byteAt bs pos).toNat
      match readTerms len bs (pos + 1) [] with
      | none => none
      | some (terms, pos') => readOps k bs pos' (acc.push terms)
    else none

private def findNewline (bs : ByteArray) (pos : Nat) (fuel : Nat) : Option Nat :=
  match fuel with
  | 0 => none
  | f + 1 =>
    if pos < bs.size then
      if byteAt bs pos == 10 then some pos else findNewline bs (pos + 1) f
    else none

/-- Parse the prefix of a `CONE1` byte stream, returning `(desc, endPos)`. -/
def decodeCone1Prefix (bs : ByteArray) : Option (Cone1Desc × Nat) :=
  if bs.size < 7 then none
  else if bs.extract 0 6 != "CONE1 ".toUTF8 then none
  else
    match findNewline bs 6 (bs.size - 6) with
    | none => none
    | some nlPos =>
      match String.fromUTF8? (bs.extract 6 nlPos) with
      | none => none
      | some key =>
        match readU32LE bs (nlPos + 1) with
        | none => none
        | some (n, p1) =>
          match readU32LE bs p1 with
          | none => none
          | some (inputs, p2) =>
            match readU32LE bs p2 with
            | none => none
            | some (q, p3) =>
              match readU32LE bs p3 with
              | none => none
              | some (ties, p4) =>
                match readU32LE bs p4 with
                | none => none
                | some (count, p5) =>
                  if !(n < 65536 && inputs < 65536 && 2 + inputs + n < 65536 && q < 65536 &&
                       inputs + q ≤ 65536 && ties ≤ Nat.min inputs n && count ≤ 1000000) then none
                  else
                    match readU32Array n bs p5 #[] with
                    | none => none
                    | some (rows, p6) =>
                      match readU32Array q bs p6 #[] with
                      | none => none
                      | some (outputs, p7) =>
                        match readOps count bs p7 #[] with
                        | none => none
                        | some (ops, p8) =>
                          let d : Cone1Desc := ⟨key, n, inputs, ties, rows, outputs, ops⟩
                          if d.wf then some (d, p8) else none

/-- Strict canonical `CONE1` parser rejecting malformed headers, out-of-range fields, and trailing bytes. -/
def decodeCone1 (bs : ByteArray) : Option Cone1Desc :=
  match decodeCone1Prefix bs with
  | some (d, endPos) => if endPos == bs.size then some d else none
  | none => none

theorem decodeCone1Prefix_wf {bs : ByteArray} {d : Cone1Desc} {p8 : Nat}
    (h : decodeCone1Prefix bs = some (d, p8)) : d.wf = true := by
  unfold decodeCone1Prefix at h
  repeat (split at h <;> try contradiction)
  dsimp only at h
  split at h
  · rename_i hwf
    have hinj := (Prod.mk.inj (Option.some.inj h)).1
    rw [← hinj]
    exact hwf
  · contradiction

theorem decodeCone1_wf {bs : ByteArray} {d : Cone1Desc} (h : decodeCone1 bs = some d) :
    d.wf = true := by
  unfold decodeCone1 at h
  cases hp : decodeCone1Prefix bs with
  | none => rw [hp] at h; contradiction
  | some pair =>
    rw [hp] at h
    rcases pair with ⟨d', p8⟩
    dsimp only at h
    split at h
    · have hinj := Option.some.inj h
      rw [← hinj]
      exact decodeCone1Prefix_wf hp
    · contradiction

theorem decodeCone1_endPos_eq_size {bs : ByteArray} {d : Cone1Desc}
    (h : decodeCone1 bs = some d) : decodeCone1Prefix bs = some (d, bs.size) := by
  unfold decodeCone1 at h
  cases hp : decodeCone1Prefix bs with
  | none => rw [hp] at h; contradiction
  | some pair =>
    rw [hp] at h
    rcases pair with ⟨d', p8⟩
    dsimp only at h
    split at h
    · rename_i heq
      have hp8 : p8 = bs.size := eq_of_beq heq
      have hd : d' = d := Option.some.inj h
      subst hp8; subst hd; rfl
    · contradiction

/-! ## Companion Nonlinear Witness Schedule & Bus / Poly-Carry Port Metadata (`ZMETA1`) -/

inductive GateStep where
  | inputHint (hintSlot : Nat)
  | andGate   (a b : Nat)
  | fullAdder (a b c : Nat)
  | skip7     (a b c d e f g : Nat)
  deriving Repr, DecidableEq

structure BusPort where
  busTag     : Nat
  isSend     : Bool
  multWires  : Array Nat
  bitWires   : Array Nat
  deriving Repr, DecidableEq

inductive PolyKind where
  | mul256
  | secpModulus
  | mul384
  deriving Repr, DecidableEq

def PolyKind.toNat : PolyKind → Nat
  | .mul256 => 0
  | .secpModulus => 1
  | .mul384 => 2

structure PolyPort where
  kind       : PolyKind
  enableWire : Nat
  aWires     : Array Nat
  bWires     : Array Nat
  qWires     : Array Nat
  rWires     : Array Nat
  carryWires : Array Nat
  deriving Repr, DecidableEq

structure ZMetaDesc where
  key       : String
  hintCount : Nat
  gates     : Array GateStep
  busPorts  : Array BusPort
  polyPorts : Array PolyPort
  deriving Repr, DecidableEq

def encodeZMeta (m : ZMetaDesc) : ByteArray := Id.run do
  let mut b := ("ZMETA1 " ++ m.key ++ "\n").toUTF8
  for v in [m.hintCount, m.gates.size, m.busPorts.size, m.polyPorts.size] do
    b := pushU32LE b v
  for g in m.gates do
    match g with
    | .inputHint s =>
      b := pushU32LE (b.push 0) s
    | .andGate x y =>
      b := pushU32LE (pushU32LE (b.push 1) x) y
    | .fullAdder x y z =>
      b := pushU32LE (pushU32LE (pushU32LE (b.push 2) x) y) z
    | .skip7 x y z w v f g7 =>
      b := b.push 3
      for u in [x, y, z, w, v, f, g7] do
        b := pushU32LE b u
  for p in m.busPorts do
    b := pushU32LE b p.busTag
    b := b.push (if p.isSend then 1 else 0)
    b := pushU32LE b p.multWires.size
    for mw in p.multWires do b := pushU32LE b mw
    b := pushU32LE b p.bitWires.size
    for w in p.bitWires do b := pushU32LE b w
  for p in m.polyPorts do
    b := b.push (UInt8.ofNat p.kind.toNat)
    b := pushU32LE b p.enableWire
    for arr in [p.aWires, p.bWires, p.qWires, p.rWires, p.carryWires] do
      b := pushU32LE b arr.size
      for w in arr do b := pushU32LE b w
  return b

/-! ## Pure Transparent `ZCircuit` Builder -/

inductive SymWire where
  | constFalse
  | constTrue
  | pubIn  (idx : Nat)
  | witBit (idx : Nat)
  | opOut  (idx : Nat)
  deriving Repr, DecidableEq, Inhabited, Hashable

def SymWire.resolve (inputs n : Nat) : SymWire → Nat
  | .constFalse => 0
  | .constTrue  => 1
  | .pubIn i    => 2 + i
  | .witBit i   => 2 + inputs + i
  | .opOut i    => 2 + inputs + n + i

structure SymBusPort where
  busTag     : Nat
  isSend     : Bool
  multWires  : Array SymWire
  bitWires   : Array SymWire
  deriving Repr, DecidableEq

structure SymPolyPort where
  kind       : PolyKind
  enableWire : SymWire
  aWires     : Array SymWire
  bWires     : Array SymWire
  qWires     : Array SymWire
  rWires     : Array SymWire
  carryWires : Array SymWire
  deriving Repr, DecidableEq

inductive SymGateStep where
  | inputHint (hintSlot : Nat)
  | andGate   (a b : SymWire)
  | fullAdder (a b c : SymWire)
  | skip7     (a b c d e f g : SymWire)
  deriving Repr, DecidableEq

/-- Symbolic IDs stay fixed while the public and witness arrays grow. -/
def SymWire.rank : SymWire → Nat
  | .constFalse => 0
  | .constTrue => 1
  | .pubIn i => 3 * i + 2
  | .witBit i => 3 * i + 3
  | .opOut i => 3 * i + 4

abbrev AdderKey := SymWire × SymWire × SymWire
abbrev CountResult := SymWire × SymWire × SymWire
abbrev CountCache := Std.HashMap (List SymWire) CountResult
abbrev AdderCache := Std.HashMap AdderKey (SymWire × SymWire)
abbrev AffineCache := Std.HashMap (List (SymWire × Int)) SymWire

structure ZCircuit where
  inputs    : Nat := 0
  ties      : Nat := 0
  nWit      : Nat := 0
  hintCount : Nat := 0
  ops       : Array (List (SymWire × Int)) := #[]
  rows      : Array SymWire := #[]
  outputs   : Array SymWire := #[]
  gates     : Array SymGateStep := #[]
  busPorts  : Array SymBusPort := #[]
  polyPorts : Array SymPolyPort := #[]
  adders    : AdderCache := ∅
  affine    : AffineCache := ∅
  counts    : CountCache := ∅
  deriving Repr

abbrev ZBuild := StateM ZCircuit
abbrev BitWord := Array SymWire

namespace ZCircuit

def finalize (c : ZCircuit) : ZCircuit := Id.run do
  let mut res := c
  while res.nWit < res.rows.size do
    res := { res with
      nWit := res.nWit + 1
      gates := res.gates.push (.andGate .constFalse .constFalse) }
  while res.rows.size < res.nWit do
    res := { res with rows := res.rows.push .constFalse }
  return res

def toCone1 (key : String) (raw : ZCircuit) : Cone1Desc :=
  let c := raw.finalize
  let resId := SymWire.resolve c.inputs c.nWit
  let mergeTerms (ts : List (Nat × Int)) : List (Nat × Int) :=
    ts.foldl (fun acc (id, k) =>
      if id == 0 || k == 0 then acc
      else match acc.find? (fun p => p.1 == id) with
        | none => acc ++ [(id, k)]
        | some _ =>
          (acc.map (fun (i, v) => if i == id then (i, v + k) else (i, v))).filter (fun p => p.2 != 0)
    ) []
  let ops := c.ops.map fun op =>
    let m := mergeTerms (op.map fun (w, k) => (resId w, k))
    if m.isEmpty then [(1, 1)]
    else m
  { key := key
    n := c.nWit
    inputs := c.inputs
    ties := c.ties
    rows := c.rows.map resId
    outputs := c.outputs.map resId
    ops := ops }

def toZMeta (key : String) (raw : ZCircuit) : ZMetaDesc :=
  let c := raw.finalize
  let resId := SymWire.resolve c.inputs c.nWit
  { key := key
    hintCount := c.hintCount
    gates := c.gates.map fun g =>
      match g with
      | .inputHint s => .inputHint s
      | .andGate a b => .andGate (resId a) (resId b)
      | .fullAdder a b d => .fullAdder (resId a) (resId b) (resId d)
      | .skip7 a b d e f g1 g2 =>
        .skip7 (resId a) (resId b) (resId d) (resId e) (resId f) (resId g1) (resId g2)
    busPorts := c.busPorts.map fun p =>
      { busTag := p.busTag, isSend := p.isSend, multWires := p.multWires.map resId,
        bitWires := p.bitWires.map resId }
    polyPorts := c.polyPorts.map fun p =>
      { kind := p.kind, enableWire := resId p.enableWire,
        aWires := p.aWires.map resId, bWires := p.bWires.map resId,
        qWires := p.qWires.map resId, rWires := p.rWires.map resId,
        carryWires := p.carryWires.map resId } }

end ZCircuit

/-! ## Core Positive-Cone Gate & Word Gadgets (`ZBuild`) + Soundness Theorems -/

def zConst (b : Bool) : SymWire := if b then .constTrue else .constFalse

/-- Intern exact coefficient lists. The hash only indexes a bucket, equality checks every term. -/
private def internAffine (terms : List (SymWire × Int)) : ZBuild SymWire := fun c =>
  match c.affine[terms]? with
  | some w => (w, c)
  | none =>
    let w := SymWire.opOut c.ops.size
    (w, { c with ops := c.ops.push terms, affine := c.affine.insert terms w })

def AffineCache.Valid (cache : AffineCache) (ops : Array (List (SymWire × Int))) : Prop :=
  ∀ (ts : List (SymWire × Int)) (w : SymWire), cache[ts]? = some w → ∃ i, w = .opOut i ∧ ops[i]? = some ts

theorem internAffine_valid (ts : List (SymWire × Int)) (c : ZCircuit)
    (hc : AffineCache.Valid c.affine c.ops) :
    let (w, d) := internAffine ts c
    (∃ i, w = .opOut i ∧ d.ops[i]? = some ts) ∧ AffineCache.Valid d.affine d.ops := by
  unfold internAffine
  cases h : c.affine[ts]? with
  | some w => exact ⟨hc _ _ h, hc⟩
  | none =>
    refine ⟨⟨c.ops.size, rfl, by simp⟩, ?_⟩
    intro us v hv
    simp only [Std.HashMap.getElem?_insert, beq_iff_eq] at hv
    split at hv
    · next h => exact ⟨c.ops.size, (Option.some.inj hv).symm, by simp [h]⟩
    · obtain ⟨i, rfl, hi⟩ := hc _ _ hv
      have hlt := (Array.getElem?_eq_some_iff.mp hi).choose
      exact ⟨i, rfl, by rw [Array.getElem?_push, ite_eq_right (Nat.ne_of_lt hlt)]; exact hi⟩

def zEmitOp (terms : List (SymWire × Int)) : ZBuild SymWire := fun c =>
  let merged : List (SymWire × Int) :=
    terms.foldl (fun acc (w, k) =>
      if w == .constFalse || k == 0 then acc
      else match acc.find? (fun p => p.1 == w) with
        | none => acc ++ [(w, k)]
        | some _ =>
          (acc.map (fun (u, v) => if u == w then (u, v + k) else (u, v))).filter (fun p => p.2 != 0)
    ) []
  match merged with
  | [] => (.constFalse, c)
  | [(w, 1)] => (w, c)
  | _ => internAffine merged c

def zAddConeRow (w : SymWire) : ZBuild Unit := fun c =>
  ((), { c with rows := c.rows.push w })

def zHintBit : ZBuild SymWire := fun c =>
  let w := SymWire.witBit c.nWit
  let h := c.hintCount
  (w, { c with
    nWit := c.nWit + 1
    hintCount := h + 1
    rows := c.rows.push w
    gates := c.gates.push (.inputHint h) })

def zHintWord (width : Nat) : ZBuild BitWord := do
  let mut out := Array.mkEmpty width
  for _ in [:width] do
    out := out.push (← zHintBit)
  return out

def zTiedPublicBit : ZBuild SymWire := fun c =>
  let idx := c.inputs
  let w := SymWire.witBit c.nWit
  (w, { c with
    inputs := idx + 1
    ties := c.ties + 1
    nWit := c.nWit + 1
    hintCount := c.hintCount + 1
    rows := c.rows.push w
    gates := c.gates.push (.inputHint c.hintCount) })

/-- Recognize exactly the affine expression emitted by `zNot`. -/
private def negArg? (c : ZCircuit) : SymWire → Option SymWire
  | .opOut i =>
    match c.ops[i]? with
    | some [(.constTrue, 1), (w, -1)] => some w
    | _ => none
  | _ => none

def zNot (a : SymWire) : ZBuild SymWire := fun c =>
  match a with
  | .constFalse => (.constTrue, c)
  | .constTrue  => (.constFalse, c)
  | _ =>
    match negArg? c a with
    | some w => (w, c)
    | none => internAffine [(.constTrue, 1), (a, -1)] c

private def complements (a b : SymWire) : ZBuild Bool := fun c =>
  (negArg? c a == some b || negArg? c b == some a, c)

private def orderPair (a b : SymWire) : SymWire × SymWire :=
  if a.rank ≤ b.rank then (a,b) else (b,a)

private def adderKey (a b d : SymWire) : AdderKey :=
  let (lo, hi) := orderPair a b
  let (mid, last) := orderPair hi d
  let (first, second) := orderPair lo mid
  (first, second, last)

theorem adderKey_sum (v : SymWire → Int) (a b d : SymWire) :
    let (x,y,z) := adderKey a b d
    v x + v y + v z = v a + v b + v d := by
  have pair (x y : SymWire) :
      v (orderPair x y).1 + v (orderPair x y).2 = v x + v y := by
    unfold orderPair
    split <;> simp [Int.add_comm]
  simp only [adderKey]
  rw [pair, Int.add_assoc, pair, ← Int.add_assoc, pair]

/-- Both kinds of adder share the same carry and parity cache. A zero first input
    denotes a half-adder. Each miss appends one gate, one virtual sum and one row. -/
private def cachedAdder (k : AdderKey) : ZBuild (SymWire × SymWire) := fun c =>
  match c.adders[k]? with
  | some result => (result, c)
  | none =>
    let (a,b,d) := k
    let carry := SymWire.witBit c.nWit
    let sum := SymWire.opOut c.ops.size
    let half := a == .constFalse
    let gate := if half then SymGateStep.andGate b d else .fullAdder a b d
    let terms : List (SymWire × Int) := [(b,1), (d,1), (carry,-2)]
    let op := if half then terms else (a,1) :: terms
    ((carry, sum), { c with
      nWit := c.nWit + 1
      gates := c.gates.push gate
      ops := c.ops.push op
      rows := c.rows.push sum
      adders := c.adders.insert k (carry, sum) })

def AdderCache.Valid (cache : AdderCache) (v : SymWire → Int) : Prop :=
  ∀ (k : AdderKey) (r : SymWire × SymWire), cache[k]? = some r →
    v r.1 = majInt (v k.1) (v k.2.1) (v k.2.2) ∧
    v r.2 = xor3Int (v k.1) (v k.2.1) (v k.2.2)

theorem empty_caches_valid (v : SymWire → Int) :
    AdderCache.Valid ∅ v ∧ AffineCache.Valid ∅ #[] := by
  simp [AdderCache.Valid, AffineCache.Valid]

/-- For an assignment to the append-only wires, a hit reuses the original proof
    of both outputs. On a miss the single new parity row establishes the invariant. -/
theorem cachedAdder_sound (c : ZCircuit) (v : SymWire → Int) (k : AdderKey)
    (hc : AdderCache.Valid c.adders v)
    (ha : v k.1 = 0 ∨ v k.1 = 1) (hb : v k.2.1 = 0 ∨ v k.2.1 = 1)
    (hd : v k.2.2 = 0 ∨ v k.2.2 = 1)
    (fresh : c.adders[k]? = none →
      v (.opOut c.ops.size) = v k.1 + v k.2.1 + v k.2.2 - 2 * v (.witBit c.nWit) ∧
      boolDefect (v (.opOut c.ops.size)) = 0) :
    let (r, next) := cachedAdder k c
    (v r.1 = majInt (v k.1) (v k.2.1) (v k.2.2) ∧
     v r.2 = xor3Int (v k.1) (v k.2.1) (v k.2.2)) ∧ AdderCache.Valid next.adders v := by
  unfold cachedAdder
  cases h : c.adders[k]? with
  | some r => exact ⟨hc _ _ h, hc⟩
  | none =>
    obtain ⟨he, hr⟩ := fresh h
    rw [he] at hr
    obtain ⟨hcarry, _, hsum⟩ := (topological_full_adder_one_row_iff _ _ _ _ ha hb hd).mp hr
    refine ⟨⟨hcarry, he.trans hsum⟩, ?_⟩
    intro k' r hr'
    simp only [Std.HashMap.getElem?_insert, beq_iff_eq] at hr'
    split at hr'
    · next heq => subst k'; cases Option.some.inj hr'; exact ⟨hcarry, he.trans hsum⟩
    · exact hc _ _ hr'

theorem adderKey_result (v : SymWire → Int) (a b d : SymWire) :
    let (x,y,z) := adderKey a b d
    (majInt (v x) (v y) (v z), xor3Int (v x) (v y) (v z)) =
    (majInt (v a) (v b) (v d), xor3Int (v a) (v b) (v d)) := by
  exact congrArg (fun n : Int => (n / 2, n % 2)) (adderKey_sum v a b d)

theorem cachedAdder_hit (c : ZCircuit) (k : AdderKey) (r : SymWire × SymWire)
    (h : c.adders[k]? = some r) : cachedAdder k c = (r, c) := by
  simp [cachedAdder, h]

/-- Strip input negations before interning the product. All four polarities
    use the same nonlinear witness. Only materialize the requested affine output. -/
private def binaryGate (wantXor : Bool) (a b : SymWire) : ZBuild SymWire := do
  if a == .constFalse then return if wantXor then b else .constFalse
  if b == .constFalse then return if wantXor then a else .constFalse
  if a == .constTrue then
    if wantXor then return ← zNot b
    return b
  if b == .constTrue then
    if wantXor then return ← zNot a
    return a
  if a == b then return if wantXor then .constFalse else a
  let (na, nb) ← fun c => ((negArg? c a, negArg? c b), c)
  let x := na.getD a
  let y := nb.getD b
  if x == y then return zConst wantXor
  let (lo, hi) := orderPair x y
  let (p, s) ← cachedAdder (.constFalse, lo, hi)
  if wantXor then
    if na.isSome == nb.isSome then return s
    return ← zNot s
  match na, nb with
  | none, none => return p
  | some _, none => zEmitOp [(y,1), (p,-1)]
  | none, some _ => zEmitOp [(x,1), (p,-1)]
  | some _, some _ => zEmitOp [(.constTrue,1), (lo,-1), (hi,-1), (p,1)]

def zAnd (a b : SymWire) : ZBuild SymWire := binaryGate false a b

/-- Keep the carry in the witness even for a constant one input. This
    makes OR available directly as maj(1,x,y) and stops long chains of
    affine carries in subtractions with a zero-extended subtrahend. -/
def zDirectAdder (a b c : SymWire) : ZBuild (SymWire × SymWire) :=
  cachedAdder (adderKey a b c)

def zXor (a b : SymWire) : ZBuild SymWire := binaryGate true a b

def zOr (a b : SymWire) : ZBuild SymWire := do
  if a == .constTrue || b == .constTrue then return .constTrue
  if a == .constFalse || a == b then return b
  if b == .constFalse then return a
  if ← complements a b then return .constTrue
  let (lo, hi) := orderPair a b
  zEmitOp [(lo,1), (hi,1), (← zAnd lo hi,-1)]

def zAndXorOr (a b : SymWire) : ZBuild (SymWire × SymWire × SymWire) := do
  return (← zAnd a b, ← zXor a b, ← zOr a b)

def zEqBit (a b : SymWire) : ZBuild SymWire := do
  zNot (← zXor a b)

theorem and_negated_inputs (x y : Int) (hx : x = 0 ∨ x = 1) (hy : y = 0 ∨ y = 1) :
    (1 - x) * y = y - x * y ∧ x * (1 - y) = x - x * y ∧
    (1 - x) * (1 - y) = 1 - x - y + x * y ∧
    xorInt (1 - x) y = 1 - xorInt x y ∧ xorInt (1 - x) (1 - y) = xorInt x y := by
  rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> decide

theorem and_xor_or_cone_iff (a b z : Int) (ha : a = 0 ∨ a = 1) (hb : b = 0 ∨ b = 1) :
    boolDefect (a + b - 2 * z) = 0 ↔
      (z = a * b ∧ (z = 0 ∨ z = 1) ∧
       a + b - 2 * z = xorInt a b ∧
       a + b - z = (if a = 1 ∨ b = 1 then 1 else 0)) := by
  rw [topological_and_one_row_iff a b z ha hb]
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> omega

def zFullAdder (a b cin : SymWire) : ZBuild (SymWire × SymWire) := do
  let (x,y,z) := adderKey a b cin
  if x == .constFalse then return (← zAnd y z, ← zXor y z)
  if x == .constTrue then return (← zOr y z, ← zEqBit y z)
  if x == y then return (x,z)
  if y == z then return (y,x)
  if ← complements x y then return (z, ← zNot z)
  if ← complements x z then return (y, ← zNot y)
  if ← complements y z then return (x, ← zNot x)
  cachedAdder (x,y,z)

theorem fullAdder_folds (x y : Int) (hx : x = 0 ∨ x = 1) (hy : y = 0 ∨ y = 1) :
    (majInt 0 x y, xor3Int 0 x y) = (x*y, xorInt x y) ∧
    (majInt 1 x y, xor3Int 1 x y) = (x+y-x*y, 1-xorInt x y) ∧
    (majInt x x y, xor3Int x x y) = (x,y) ∧
    (majInt x (1-x) y, xor3Int x (1-x) y) = (y,1-y) := by
  rcases hx with rfl | rfl <;> rcases hy with rfl | rfl <;> decide

/-- Each cached counter represents the three binary digits of its input sum. -/
def CountCache.Valid (cache : CountCache) (v : SymWire → Int) : Prop :=
  ∀ (xs : List SymWire) (r : CountResult), cache[xs]? = some r →
    let n := (xs.map v).sum
    v r.1 = n / 2 % 2 ∧ v r.2.1 = n / 4 ∧ v r.2.2 = n % 2

theorem CountCache.valid_insert (cache : CountCache) (v : SymWire → Int)
    (ok : CountCache.Valid cache v) (xs : List SymWire) (l h u : SymWire)
    (hn : 0 ≤ (xs.map v).sum ∧ (xs.map v).sum ≤ 7)
    (hu : v u = (xs.map v).sum - 2 * v l - 4 * v h)
    (rows : boolDefect (v u) + boolDefect (v l) = 0) :
    CountCache.Valid (cache.insert xs (l,h,u)) v := by
  intro ys r hit
  simp only [Std.HashMap.getElem?_insert, beq_iff_eq] at hit
  split at hit
  · next heq =>
    subst ys
    cases Option.some.inj hit
    rw [hu] at rows
    obtain ⟨_, _, _, _, parity, low, high⟩ :=
      (five_input_skip_adder_two_row_iff _ _ _ hn).mp rows
    exact ⟨low, high, hu.trans parity⟩
  · exact ok _ _ hit

private def count7 (a b c d e f g : SymWire) : ZBuild (SymWire × SymWire × SymWire) := do
  let (low, high) ← fun st =>
    let l := SymWire.witBit st.nWit
    let h := SymWire.witBit (st.nWit + 1)
    ((l, h), { st with nWit := st.nWit + 2, gates := st.gates.push (.skip7 a b c d e f g) })
  let unit ← zEmitOp [(a, 1), (b, 1), (c, 1), (d, 1), (e, 1), (f, 1), (g, 1), (low, -2), (high, -4)]
  return (low, high, unit)

def zSkip7 (a b c d e f g : SymWire) : ZBuild (SymWire × SymWire × SymWire) := do
  let key := [a,b,c,d,e,f,g]
  let live := key.filter (· != .constFalse)
  if live.length ≤ 3 then
    let (l,u) ← zFullAdder (live.getD 0 .constFalse) (live.getD 1 .constFalse)
      (live.getD 2 .constFalse)
    return (l, .constFalse, u)
  if live.all (· == .constTrue) then
    return (zConst (live.length.testBit 1), zConst (live.length.testBit 2), zConst (live.length.testBit 0))
  if let some result := (← get).counts[key]? then return result
  let (low, high, unit) ← count7 a b c d e f g
  zAddConeRow low
  zAddConeRow unit
  let result := (low, high, unit)
  modify fun st => { st with counts := st.counts.insert key result }
  return result

def zMux (sel t f : SymWire) : ZBuild SymWire := do
  if t == f then return t
  if sel == .constTrue then return t
  if sel == .constFalse then return f
  if t == .constTrue && f == .constFalse then return sel
  if t == .constFalse && f == .constTrue then return ← zNot sel
  if f == .constFalse || f == sel then return ← zAnd sel t
  if t == .constFalse || (← complements sel t) then return ← zAnd (← zNot sel) f
  if t == .constTrue || t == sel then return ← zOr sel f
  if f == .constTrue || (← complements sel f) then return ← zOr (← zNot sel) t
  if ← complements t f then return ← zXor sel f
  let p ← zAnd sel t
  let q ← zAnd (← zNot sel) f
  zEmitOp [(p, 1), (q, 1)]

theorem mux_folds (s x : Bool) :
    (if s then true else false) = s ∧ (if s then false else true) = !s ∧
    (if s then x else false) = (s && x) ∧ (if s then false else x) = (!s && x) ∧
    (if s then true else x) = (s || x) ∧ (if s then x else true) = (!s || x) ∧
    (if s then !x else x) = (s ^^ x) := by
  cases s <;> cases x <;> decide

theorem mux_cone_sound (sel t f p q : Int)
    (hs : sel = 0 ∨ sel = 1) (ht : t = 0 ∨ t = 1) (hf : f = 0 ∨ f = 1)
    (hp : boolDefect (sel + t - 2 * p) = 0)
    (hq : boolDefect ((1 - sel) + f - 2 * q) = 0) :
    p + q = (if sel = 1 then t else f) ∧ (p + q = 0 ∨ p + q = 1) := by
  have hns : 1 - sel = 0 ∨ 1 - sel = 1 := by rcases hs with rfl | rfl <;> omega
  have hp' := (topological_and_one_row_iff sel t p hs ht).mp hp
  have hq' := (topological_and_one_row_iff (1 - sel) f q hns hf).mp hq
  rcases hs with rfl | rfl <;> rcases ht with rfl | rfl <;> rcases hf with rfl | rfl <;> omega

def zAssertEq (a b : SymWire) : ZBuild Unit := do
  if a == b then return ()
  zAddConeRow (← zEmitOp [(a, 2), (b, -2)])

theorem assertEq_one_row_iff (a b : Int) : boolDefect (2 * a - 2 * b) = 0 ↔ a = b := by
  rw [boolDefect_eq_zero_iff]
  omega

theorem assertEq_two_row_iff (a b : Int) :
    (boolDefect (2 * a - 2 * b) = 0 ∧ boolDefect (-2 * a + 2 * b) = 0) ↔ a = b := by
  rw [boolDefect_eq_zero_iff, boolDefect_eq_zero_iff]
  have h := two_row_zero_pin_iff (a - b)
  have e1 : 2 * (a - b) = 2 * a - 2 * b := by omega
  have e2 : -2 * (a - b) = -2 * a + 2 * b := by omega
  rw [e1, e2] at h
  rw [h]
  omega

def zAssertZeroWhen (en d : SymWire) : ZBuild Unit := do
  if en == .constFalse || d == .constFalse then return ()
  if ← complements en d then return ()
  if en == .constTrue then
    zAssertEq d .constFalse
  else if d == .constTrue || en == d then
    zAssertEq en .constFalse
  else
    let sum ← zEmitOp [(en, 1), (d, 1)]
    zAddConeRow sum

theorem assertZeroWhen_cone_iff (en d : Int) (hen : en = 0 ∨ en = 1) (hd : d = 0 ∨ d = 1) :
    boolDefect (en + d) = 0 ↔ (en = 1 → d = 0) := by
  rw [boolDefect_eq_zero_iff]
  rcases hen with rfl | rfl <;> rcases hd with rfl | rfl <;> omega

def zAssertEqWhen (en a b : SymWire) : ZBuild Unit := do
  if en == .constFalse || a == b then return ()
  if en == .constTrue then return ← zAssertEq a b
  let d ← zXor a b
  zAssertZeroWhen en d

/-- Three shifted rows encode a guarded zero test on the population count.
    With the guard set, all three digits must be nonpositive. Their weighted
    sum is nonnegative, so each digit, and thus every input bit, is zero. -/
theorem guarded_count7_iff (en n l h : Int) (hen : en = 0 ∨ en = 1)
    (hn : 0 ≤ n ∧ n ≤ 7) :
    (boolDefect (en + (n - 2*l - 4*h)) = 0 ∧ boolDefect (en + l) = 0 ∧
     boolDefect (en + h) = 0) ↔
    ((en = 1 → n = 0) ∧ l = n / 2 % 2 ∧ h = n / 4) := by
  simp only [boolDefect_eq_zero_iff]
  omega

theorem guarded_count3_iff (en n l : Int) (hen : en = 0 ∨ en = 1)
    (hn : 0 ≤ n ∧ n ≤ 3) :
    (boolDefect (en + n - 2*l) = 0 ∧ boolDefect (en + l) = 0) ↔
    ((en = 1 → n = 0) ∧ l = n / 2) := by
  simp only [boolDefect_eq_zero_iff]
  omega

private def zAssertZerosWhen (en : SymWire) (xs : BitWord) : ZBuild Unit := do
  if en == .constFalse then return ()
  let ds := xs.filter (· != .constFalse)
  if ds.contains .constTrue then return ← zAssertEq en .constFalse
  for i in [:ds.size:7] do
    if i + 3 < ds.size then
      let (l,h,u) ← count7 ds[i]! ds[i+1]! ds[i+2]! ds[i+3]!
        (ds.getD (i+4) .constFalse) (ds.getD (i+5) .constFalse) (ds.getD (i+6) .constFalse)
      for digit in [u,l,h] do
        zAddConeRow (← zEmitOp [(en,1), (digit,1)])
    else if i + 3 == ds.size then
      let a := ds[i]!
      let b := ds[i+1]!
      let d := ds[i+2]!
      let l ← fun c =>
        (SymWire.witBit c.nWit, { c with nWit := c.nWit + 1, gates := c.gates.push (.fullAdder a b d) })
      zAddConeRow (← zEmitOp [(en,1), (a,1), (b,1), (d,1), (l,-2)])
      zAddConeRow (← zEmitOp [(en,1), (l,1)])
    else
      for j in [i:ds.size] do zAssertZeroWhen en ds[j]!

def zPinBit (a : SymWire) (target : Bool) : ZBuild Unit :=
  zAssertEq a (zConst target)

def zMarkOutput (a : SymWire) : ZBuild Unit := fun c =>
  ((), { c with outputs := c.outputs.push a })

def zEmitBusPort (busTag : Nat) (isSend : Bool) (en : SymWire) (bits : Array SymWire) : ZBuild Unit :=
  fun c => ((), { c with busPorts := c.busPorts.push ⟨busTag, isSend, #[en], bits⟩ })

def zEmitBusLookupTablePort (busTag : Nat) (isActive : SymWire) (multWord : BitWord)
    (bits : Array SymWire) : ZBuild Unit := do
  -- Enforce `¬isActive → multWord == 0` so inactive padding rows contribute 0 multiplicity!
  let inactive ← zNot isActive
  zAssertZerosWhen inactive multWord
  fun c => ((), { c with busPorts := c.busPorts.push ⟨busTag, true, multWord, bits⟩ })

def zEmitPolyPort (kind : PolyKind) (en : SymWire)
    (a b q r carry : Array SymWire) : ZBuild Unit :=
  fun c => ((), { c with polyPorts := c.polyPorts.push ⟨kind, en, a, b, q, r, carry⟩ })

/-! ## Multi-Bit Word Gadgets (`BitWord`, Little-Endian) -/

def zConstWord (width val : Nat) : BitWord :=
  (Array.range width).map (fun i => zConst (val.testBit i))

/-- Sum mutually exclusive indicators with at most nine terms per affine op. -/
def zDisjointSum (xs : BitWord) : ZBuild SymWire := do
  let mut acc := SymWire.constFalse
  for i in [:xs.size:8] do
    let chunk := xs.extract i (i+8)
    acc ← zEmitOp ((acc,1) :: chunk.toList.map (fun b => (b,1)))
  return acc

/-- Little-endian one-hot decoder. Each split costs one product, since the
    two children partition their parent. -/
def zDecode (xs : BitWord) : ZBuild BitWord := do
  let mut hits : BitWord := #[.constTrue]
  for b in xs do
    let mut lo := Array.mkEmpty hits.size
    let mut hi := Array.mkEmpty hits.size
    for h in hits do
      let p ← zAnd h b
      hi := hi.push p
      lo := lo.push (← zEmitOp [(h,1), (p,-1)])
    hits := lo ++ hi
  return hits

theorem split_product_iff (a b : Int) (hb : b = 0 ∨ b = 1) :
    (a - a*b, a*b) = if b = 1 then (0,a) else (a,0) := by
  rcases hb with rfl | rfl <;> simp

def zNotWord (x : BitWord) : ZBuild BitWord :=
  x.mapM zNot

def zAndWord (x y : BitWord) : ZBuild BitWord := do
  let n := Nat.min x.size y.size
  let mut out := Array.mkEmpty n
  for i in [:n] do
    out := out.push (← zAnd x[i]! y[i]!)
  return out

def zXorWord (x y : BitWord) : ZBuild BitWord := do
  let n := Nat.min x.size y.size
  let mut out := Array.mkEmpty n
  for i in [:n] do
    out := out.push (← zXor x[i]! y[i]!)
  return out

def zOrWord (x y : BitWord) : ZBuild BitWord := do
  let n := Nat.min x.size y.size
  let mut out := Array.mkEmpty n
  for i in [:n] do
    out := out.push (← zOr x[i]! y[i]!)
  return out

def zMuxWord (sel : SymWire) (t f : BitWord) : ZBuild BitWord := do
  let n := Nat.min t.size f.size
  if sel == .constTrue || t == f then return t.extract 0 n
  if sel == .constFalse then return f.extract 0 n
  let mut out := Array.mkEmpty n
  for i in [:n] do
    out := out.push (← zMux sel t[i]! f[i]!)
  return out

def zAddWord (x y : BitWord) (cin : SymWire := .constFalse) (direct : Bool := false) :
    ZBuild (SymWire × BitWord) := do
  let n := Nat.min x.size y.size
  if n == 0 then return (cin, #[])
  if x == y then return (x[n-1]!, #[cin] ++ x.extract 0 (n-1))
  if cin == .constFalse then
    if y.all (· == .constFalse) then return (.constFalse, x.extract 0 n)
    if x.all (· == .constFalse) then return (.constFalse, y.extract 0 n)
  let mut carry := cin
  let mut out := Array.mkEmpty n
  for i in [:n] do
    let (c, s) ← if direct then zDirectAdder x[i]! y[i]! carry else zFullAdder x[i]! y[i]! carry
    carry := c
    out := out.push s
  return (carry, out)

def zSubWord (x y : BitWord) : ZBuild (SymWire × BitWord) := do
  if x == y then return (.constTrue, zConstWord x.size 0)
  if y.all (· == .constFalse) then return (.constTrue, x.extract 0 (min x.size y.size))
  let ny ← zNotWord y
  zAddWord x ny .constTrue

private def zeroSmall (x : BitWord) : ZBuild SymWire := do
  let mut acc : SymWire := .constTrue
  for b in x do
    acc ← zAnd acc (← zNot b)
  return acc

/-- For byte decoders, share both nibble comparisons. For wide words each
    seven-input counter replaces seven bits by three with the same zero test. -/
def zIsZeroWord (x : BitWord) : ZBuild SymWire := do
  if x.contains .constTrue then return .constFalse
  if x.size == 8 then
    return ← zAnd (← zeroSmall (x.extract 0 4)) (← zeroSmall (x.extract 4 8))
  let mut pending : BitWord := #[]
  for b in x do
    if b != .constFalse then
      pending := pending.push b
      if pending.size == 7 then
        let (l,h,u) ← zSkip7 pending[0]! pending[1]! pending[2]! pending[3]!
          pending[4]! pending[5]! pending[6]!
        pending := #[l,h,u]
  zeroSmall pending

def zEqWord (x y : BitWord) : ZBuild SymWire := do
  if x == y then return .constTrue
  let d ← zXorWord x y
  zIsZeroWord d

/-- Across a run of constant zero bits, a borrow survives only when the
    corresponding input slice is zero. Across ones, avoiding a borrow
    requires the entire slice to be ones and no incoming borrow. -/
private def ltConstant (x y : BitWord) : ZBuild SymWire := do
  let n := min x.size y.size
  let mut start := 0
  let mut borrow := SymWire.constFalse
  for i in [:n] do
    if i + 1 == n || y[i]! != y[i+1]! then
      let slice := x.extract start (i+1)
      if y[i]! == .constFalse then
        borrow ← zAnd borrow (← zIsZeroWord slice)
      else
        borrow ← zOr borrow (← zNot (← zIsZeroWord (← zNotWord slice)))
      start := i+1
  return borrow

def zLtWord (x y : BitWord) : ZBuild SymWire := do
  if x == y || y.all (· == .constFalse) then return .constFalse
  if x.all (· == .constFalse) then
    return ← zNot (← zIsZeroWord (y.extract 0 (min x.size y.size)))
  if y.size > 16 && y.all (fun b => b == .constTrue || b == .constFalse) then
    return ← ltConstant x y
  let (ge, _) ← zSubWord x y
  zNot ge

def zSltWord (x y : BitWord) : ZBuild SymWire := do
  let n := Nat.min x.size y.size
  if n == 0 then return .constFalse
  let mut xs := x.extract 0 n
  let mut ys := y.extract 0 n
  let xm ← zNot xs[n - 1]!
  let ym ← zNot ys[n - 1]!
  xs := xs.set! (n - 1) xm
  ys := ys.set! (n - 1) ym
  zLtWord xs ys

def zAssertEqWord (x y : BitWord) : ZBuild Unit := do
  let n := Nat.min x.size y.size
  for i in [:n] do
    zAssertEq x[i]! y[i]!

def zAssertEqWordWhen (en : SymWire) (x y : BitWord) : ZBuild Unit := do
  if en == .constFalse || x == y then return ()
  if en == .constTrue then return ← zAssertEqWord x y
  zAssertZerosWhen en (← zXorWord x y)

def zAssertMonoLeWhen (en : SymWire) (prev curr : BitWord) : ZBuild SymWire := do
  let (ge, diff) ← zSubWord curr prev
  let notGe ← zNot ge
  zAssertZeroWhen en notGe
  zIsZeroWord diff

/-! ## Word-Level Ripple-Carry Arithmetic Equivalence Theorem over `ℤ` -/

theorem ripple_add_bitsToInt :
    ∀ (xs ys carries sums : List Int) (cin : Int),
      xs.length = ys.length →
      carries.length = xs.length →
      sums.length = xs.length →
      (cin = 0 ∨ cin = 1) →
      (∀ b ∈ xs, b = 0 ∨ b = 1) →
      (∀ b ∈ ys, b = 0 ∨ b = 1) →
      (∀ i, i < xs.length →
        let cPrev := if i = 0 then cin else carries.getD (i - 1) 0
        carries.getD i 0 = majInt (xs.getD i 0) (ys.getD i 0) cPrev ∧
        sums.getD i 0 = (xs.getD i 0) + (ys.getD i 0) + cPrev - 2 * (carries.getD i 0)) →
      let cout := match carries.getLast? with | some c => c | none => cin
      bitsToInt xs + bitsToInt ys + cin =
        bitsToInt sums + ((2 ^ xs.length : Nat) : Int) * cout := by
  intro xs
  induction xs with
  | nil =>
    intro ys carries sums cin hy hc hs _ _ _ _
    cases ys with
    | nil =>
      cases carries with
      | nil =>
        cases sums with
        | nil => simp [bitsToInt]
        | cons => simp at hs
      | cons => simp at hc
    | cons => simp at hy
  | cons x xs ih =>
    intro ys carries sums cin hy hc hs hcin hxs hys hstep
    cases ys with
    | nil => simp at hy
    | cons y ys =>
      cases carries with
      | nil => simp at hc
      | cons c0 cs =>
        cases sums with
        | nil => simp at hs
        | cons s0 ss =>
          have hx0 : x = 0 ∨ x = 1 := hxs x (List.Mem.head _)
          have hy0 : y = 0 ∨ y = 1 := hys y (List.Mem.head _)
          have h0 := hstep 0 (by simp)
          simp only [↓reduceIte, List.getD_cons_zero] at h0
          have hc0_bit : c0 = 0 ∨ c0 = 1 := by
            rw [h0.1]; unfold majInt
            rcases hx0 with rfl | rfl <;> rcases hy0 with rfl | rfl <;> rcases hcin with rfl | rfl <;> decide
          have htail := ih ys cs ss c0
            (by simp at hy; exact hy)
            (by simp at hc; exact hc)
            (by simp at hs; exact hs)
            hc0_bit
            (fun b hb => hxs b (List.Mem.tail _ hb))
            (fun b hb => hys b (List.Mem.tail _ hb))
            (fun i hi => by
              have hsi := hstep (i + 1) (by simp; omega)
              have hne : i + 1 ≠ 0 := Nat.succ_ne_zero i
              simp only [hne, ↓reduceIte, Nat.add_sub_cancel, List.getD_cons_succ] at hsi
              cases i with
              | zero => simpa [List.getD_cons_zero] using hsi
              | succ j => simpa [List.getD_cons_succ] using hsi)
          have hlast_eq : (match (c0 :: cs).getLast? with | some c => c | none => cin) =
              (match cs.getLast? with | some c => c | none => c0) := by
            cases cs <;> rfl
          simp only [hlast_eq, bitsToInt, List.length_cons, Nat.pow_succ, Int.natCast_mul]
          have h2 : ((2 : Nat) : Int) = 2 := rfl
          rw [h2]
          grind only

/-! ## Sequential `CommittedBus` State-Chain Uniqueness Theorem (`seqLink_perm_exact_counts`) -/

structure SeqTransition (S : Type) where
  idx  : Nat
  pre  : S
  post : S
  deriving DecidableEq, Repr

def countAtIdx {S : Type} (k : Nat) (xs : List (Nat × S)) : Nat :=
  (xs.filter (fun p => decide (p.1 = k))).length

theorem countAtIdx_perm {S : Type} [DecidableEq S] (k : Nat) {xs ys : List (Nat × S)}
    (hp : xs.Perm ys) : countAtIdx k xs = countAtIdx k ys := by
  unfold countAtIdx
  exact (hp.filter (fun p => decide (p.1 = k))).length_eq

theorem countAtIdx_append {S : Type} (k : Nat) (xs ys : List (Nat × S)) :
    countAtIdx k (xs ++ ys) = countAtIdx k xs + countAtIdx k ys := by
  unfold countAtIdx
  rw [List.filter_append, List.length_append]

private theorem countAtIdx_map_succ {S : Type} (k : Nat) (rows : List (SeqTransition S)) :
    countAtIdx (k + 1) (rows.map (fun r => (r.idx + 1, r.post))) =
      (rows.filter (fun r => decide (r.idx = k))).length := by
  induction rows with
  | nil => rfl
  | cons r rs ih =>
    unfold countAtIdx at *
    simp only [List.map_cons, List.filter_cons]
    have heq : decide (r.idx + 1 = k + 1) = decide (r.idx = k) := by
      by_cases h : r.idx = k <;> simp [h]
    rw [heq]
    cases decide (r.idx = k) <;> simp [ih]

private theorem countAtIdx_zero_map_succ {S : Type} (rows : List (SeqTransition S)) :
    countAtIdx 0 (rows.map (fun r => (r.idx + 1, r.post))) = 0 := by
  induction rows with
  | nil => rfl
  | cons r rs ih =>
    unfold countAtIdx at *
    simp only [List.map_cons, List.filter_cons, Nat.succ_ne_zero, decide_false, Bool.false_eq_true,
      ↓reduceIte]
    exact ih

private theorem countAtIdx_map_pre {S : Type} (k : Nat) (rows : List (SeqTransition S)) :
    countAtIdx k (rows.map (fun r => (r.idx, r.pre))) =
      (rows.filter (fun r => decide (r.idx = k))).length := by
  induction rows with
  | nil => rfl
  | cons r rs ih =>
    unfold countAtIdx at *
    simp only [List.map_cons, List.filter_cons]
    cases decide (r.idx = k) <;> simp [ih]

private theorem filter_lt_add_filter_eq_length {S : Type} (M : Nat) :
    ∀ (rows : List (SeqTransition S)),
      (∀ r ∈ rows, r.idx < M + 1) →
      (rows.filter (fun r => decide (r.idx < M))).length +
      (rows.filter (fun r => decide (r.idx = M))).length = rows.length
  | [], _ => rfl
  | r :: rs, h => by
    have hr : r.idx < M + 1 := h r (List.Mem.head _)
    have ih := filter_lt_add_filter_eq_length M rs (fun x hx => h x (List.Mem.tail _ hx))
    simp only [List.filter_cons, List.length_cons]
    by_cases hlt : r.idx < M
    · have hne : ¬ (r.idx = M) := by omega
      simp [hlt, hne]; omega
    · have heq : r.idx = M := by omega
      simp [heq]; omega

private theorem filter_filter_eq_of_lt {S : Type} (M k : Nat) (hk : k < M) :
    ∀ (rows : List (SeqTransition S)),
      ((rows.filter (fun r => decide (r.idx < M))).filter (fun r => decide (r.idx = k))) =
        rows.filter (fun r => decide (r.idx = k))
  | [] => rfl
  | r :: rs => by
    simp only [List.filter_cons]
    by_cases hlt : r.idx < M
    · simp only [hlt, decide_true, ↓reduceIte, List.filter_cons]
      rw [filter_filter_eq_of_lt M k hk rs]
    · have hne : ¬ (r.idx = k) := by omega
      simp only [hlt, decide_false, Bool.false_eq_true, ↓reduceIte, hne]
      exact filter_filter_eq_of_lt M k hk rs

private theorem sum_filter_lengths_below {S : Type} :
    ∀ (M : Nat) (rows : List (SeqTransition S)),
      (∀ r ∈ rows, r.idx < M) →
      ((List.range M).map (fun k => (rows.filter (fun r => decide (r.idx = k))).length)).sum =
        rows.length
  | 0, rows, h => by
    cases rows with
    | nil => rfl
    | cons r _ =>
      have := h r (List.Mem.head _)
      omega
  | M + 1, rows, h => by
    rw [List.range_succ, List.map_append, List.sum_append, List.map_cons, List.map_nil,
        List.sum_cons, List.sum_nil, Nat.add_zero]
    let lo := rows.filter (fun r => decide (r.idx < M))
    have hlo : ∀ r ∈ lo, r.idx < M := by
      intro r hr
      exact of_decide_eq_true (List.mem_filter.mp hr).2
    have ih := sum_filter_lengths_below M lo hlo
    have hmap_eq : (List.range M).map (fun k => (rows.filter (fun r => decide (r.idx = k))).length) =
        (List.range M).map (fun k => (lo.filter (fun r => decide (r.idx = k))).length) := by
      apply List.map_congr_left
      intro k hk
      have hk_lt : k < M := List.mem_range.mp hk
      dsimp only [lo]
      rw [filter_filter_eq_of_lt M k hk_lt rows]
    rw [hmap_eq, ih]
    exact filter_lt_add_filter_eq_length M rows h

private theorem sum_ones_range : ∀ (N : Nat), ((List.range N).map (fun _ => (1 : Nat))).sum = N
  | 0 => rfl
  | N + 1 => by
    rw [List.range_succ, List.map_append, List.sum_append, sum_ones_range N]
    simp

/-- **Sequential `CommittedBus` Index-Exactness Theorem**:
    If `[(0, sInit)] ++ rows.map (fun r => (r.idx + 1, r.post))` is a permutation of
    `rows.map (fun r => (r.idx, r.pre)) ++ [(N, sFinal)]`, then:
    1. For every `k < N`, **exactly one** row in `rows` has `r.idx = k` (`length = 1`),
    2. For every `k ≥ N`, **zero** rows in `rows` have `r.idx = k` (`length = 0`),
    3. `rows.length = N` (zero stray cycles, zero duplicate steps, zero skipped steps!). -/
theorem seqLink_perm_exact_counts {S : Type} [DecidableEq S]
    (N : Nat) (sInit sFinal : S) (rows : List (SeqTransition S))
    (hPerm : List.Perm ((0, sInit) :: rows.map (fun r => (r.idx + 1, r.post)))
                       (rows.map (fun r => (r.idx, r.pre)) ++ [(N, sFinal)])) :
    (∀ k, (rows.filter (fun r => decide (r.idx = k))).length = if k < N then 1 else 0) ∧
    rows.length = N := by
  have hCount : ∀ k, (rows.filter (fun r => decide (r.idx = k))).length = if k < N then 1 else 0 := by
    intro k
    induction k with
    | zero =>
      have hc := countAtIdx_perm 0 hPerm
      rw [show ((0, sInit) :: rows.map (fun r => (r.idx + 1, r.post))) =
          [(0, sInit)] ++ rows.map (fun r => (r.idx + 1, r.post)) from rfl] at hc
      rw [countAtIdx_append, countAtIdx_append, countAtIdx_zero_map_succ, countAtIdx_map_pre] at hc
      have h1 : countAtIdx 0 [(0, sInit)] = 1 := by unfold countAtIdx; simp
      by_cases hN : 0 < N
      · have h2 : countAtIdx 0 [(N, sFinal)] = 0 := by
          unfold countAtIdx; simp [show N ≠ 0 by omega]
        rw [h1, h2] at hc
        simp [hN]; omega
      · have hN0 : N = 0 := by omega
        subst hN0
        have h2 : countAtIdx 0 [(0, sFinal)] = 1 := by unfold countAtIdx; simp
        rw [h1, h2] at hc
        have hnot : ¬ (0 < 0) := by omega
        simp only [hnot, ↓reduceIte]
        omega
    | succ k ih =>
      have hc := countAtIdx_perm (k + 1) hPerm
      rw [show ((0, sInit) :: rows.map (fun r => (r.idx + 1, r.post))) =
          [(0, sInit)] ++ rows.map (fun r => (r.idx + 1, r.post)) from rfl] at hc
      rw [countAtIdx_append, countAtIdx_append, countAtIdx_map_succ, countAtIdx_map_pre] at hc
      have h0 : countAtIdx (k + 1) [(0, sInit)] = 0 := by unfold countAtIdx; simp
      rw [h0, ih] at hc
      by_cases hkN : k + 1 < N
      · have hk_lt : k < N := by omega
        have hfin : countAtIdx (k + 1) [(N, sFinal)] = 0 := by
          unfold countAtIdx; simp [show N ≠ k + 1 by omega]
        rw [hfin] at hc
        simp only [hk_lt, hkN, ↓reduceIte] at hc ⊢
        omega
      · by_cases hkEq : k + 1 = N
        · have hk_lt : k < N := by omega
          have hfin : countAtIdx (k + 1) [(N, sFinal)] = 1 := by
            unfold countAtIdx; simp [hkEq.symm]
          rw [hfin] at hc
          simp only [hk_lt, hkN, ↓reduceIte] at hc ⊢
          omega
        · have hk_nlt : ¬ (k < N) := by omega
          have hfin : countAtIdx (k + 1) [(N, sFinal)] = 0 := by
            unfold countAtIdx; simp [show N ≠ k + 1 by omega]
          rw [hfin] at hc
          simp only [hk_nlt, hkN, ↓reduceIte] at hc ⊢
          omega
  have hBound : ∀ r ∈ rows, r.idx < N := by
    intro r hr
    have hmem : r ∈ rows.filter (fun x => decide (x.idx = r.idx)) :=
      List.mem_filter.mpr ⟨hr, by simp⟩
    have hpos : 0 < (rows.filter (fun x => decide (x.idx = r.idx))).length :=
      List.length_pos_of_mem hmem
    rw [hCount r.idx] at hpos
    by_cases hlt : r.idx < N
    · exact hlt
    · simp [hlt] at hpos
  have hSum := sum_filter_lengths_below N rows hBound
  have hMapOnes : (List.range N).map (fun k => (rows.filter (fun r => decide (r.idx = k))).length) =
      (List.range N).map (fun _ => (1 : Nat)) := by
    apply List.map_congr_left
    intro k hk
    rw [hCount k, ite_eq_left (List.mem_range.mp hk)]
  rw [hMapOnes, sum_ones_range N] at hSum
  exact ⟨hCount, hSum.symm⟩

/-! ## Lowering & Structural Specification Theorems for `Cone1Desc`, `ZMetaDesc`, and `ZCircuit` -/

theorem Cone1Desc.wf_spec {d : Cone1Desc} (h : d.wf = true) :
    Cone1Desc.validKey d.key = true ∧
    d.n < 65536 ∧
    d.inputs < 65536 ∧
    d.outputs.size < 65536 ∧
    d.rows.size = d.n ∧
    d.ops.size ≤ 1000000 ∧
    d.totalWires = 2 + d.inputs + d.n + d.ops.size := by
  unfold Cone1Desc.wf at h
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨hKey, hbnd⟩, _⟩, _⟩, _⟩ := h
  exact ⟨hKey, hbnd.1, hbnd.2.1, hbnd.2.2.2.1, hbnd.2.2.2.2.2.2.1, hbnd.2.2.2.2.2.2.2, rfl⟩

theorem SymWire.resolve_spec (inputs n : Nat) (w : SymWire) :
    match w with
    | .constFalse => w.resolve inputs n = 0
    | .constTrue  => w.resolve inputs n = 1
    | .pubIn i    => w.resolve inputs n = 2 + i
    | .witBit i   => w.resolve inputs n = 2 + inputs + i
    | .opOut i    => w.resolve inputs n = 2 + inputs + n + i := by
  cases w <;> rfl

def SymGateStep.resolve (inputs n : Nat) : SymGateStep → GateStep
  | .inputHint s => .inputHint s
  | .andGate a b => .andGate (a.resolve inputs n) (b.resolve inputs n)
  | .fullAdder a b d => .fullAdder (a.resolve inputs n) (b.resolve inputs n) (d.resolve inputs n)
  | .skip7 a b d e f g1 g2 =>
      .skip7 (a.resolve inputs n) (b.resolve inputs n) (d.resolve inputs n)
        (e.resolve inputs n) (f.resolve inputs n) (g1.resolve inputs n) (g2.resolve inputs n)

def GateStep.ValidRefs (hintCount totalWires : Nat) : GateStep → Prop
  | .inputHint s => s < hintCount
  | .andGate a b => a < totalWires ∧ b < totalWires
  | .fullAdder a b d => a < totalWires ∧ b < totalWires ∧ d < totalWires
  | .skip7 a b d e f g1 g2 =>
      a < totalWires ∧ b < totalWires ∧ d < totalWires ∧ e < totalWires ∧
      f < totalWires ∧ g1 < totalWires ∧ g2 < totalWires

theorem SymGateStep.validRefs_resolve_iff (inputs n hintCount totalWires : Nat) (sg : SymGateStep) :
    (sg.resolve inputs n).ValidRefs hintCount totalWires ↔
      match sg with
      | .inputHint s => s < hintCount
      | .andGate a b => a.resolve inputs n < totalWires ∧ b.resolve inputs n < totalWires
      | .fullAdder a b d =>
          a.resolve inputs n < totalWires ∧ b.resolve inputs n < totalWires ∧
          d.resolve inputs n < totalWires
      | .skip7 a b d e f g1 g2 =>
          a.resolve inputs n < totalWires ∧ b.resolve inputs n < totalWires ∧
          d.resolve inputs n < totalWires ∧ e.resolve inputs n < totalWires ∧
          f.resolve inputs n < totalWires ∧ g1.resolve inputs n < totalWires ∧
          g2.resolve inputs n < totalWires := by
  cases sg <;> rfl

theorem GateStep.validRefs_elim {hintCount totalWires : Nat} {g : GateStep}
    (h : g.ValidRefs hintCount totalWires) :
    (∃ s, g = .inputHint s ∧ s < hintCount) ∨
    (∃ a b, g = .andGate a b ∧ a < totalWires ∧ b < totalWires) ∨
    (∃ a b d, g = .fullAdder a b d ∧ a < totalWires ∧ b < totalWires ∧ d < totalWires) ∨
    (∃ a b d e f g1 g2, g = .skip7 a b d e f g1 g2 ∧
      a < totalWires ∧ b < totalWires ∧ d < totalWires ∧ e < totalWires ∧
      f < totalWires ∧ g1 < totalWires ∧ g2 < totalWires) := by
  cases g with
  | inputHint s => exact Or.inl ⟨s, rfl, h⟩
  | andGate a b => exact Or.inr (Or.inl ⟨a, b, rfl, h⟩)
  | fullAdder a b d => exact Or.inr (Or.inr (Or.inl ⟨a, b, d, rfl, h⟩))
  | skip7 a b d e f g1 g2 => exact Or.inr (Or.inr (Or.inr ⟨a, b, d, e, f, g1, g2, rfl, h⟩))

def SymBusPort.resolve (inputs n : Nat) (p : SymBusPort) : BusPort :=
  { busTag := p.busTag
    isSend := p.isSend
    multWires := p.multWires.map (SymWire.resolve inputs n)
    bitWires := p.bitWires.map (SymWire.resolve inputs n) }

theorem SymBusPort.resolve_fields (inputs n : Nat) (p : SymBusPort) :
    (p.resolve inputs n).busTag = p.busTag ∧
    (p.resolve inputs n).isSend = p.isSend ∧
    (p.resolve inputs n).multWires = p.multWires.map (SymWire.resolve inputs n) ∧
    (p.resolve inputs n).bitWires = p.bitWires.map (SymWire.resolve inputs n) :=
  ⟨rfl, rfl, rfl, rfl⟩

def SymPolyPort.resolve (inputs n : Nat) (p : SymPolyPort) : PolyPort :=
  { kind := p.kind
    enableWire := p.enableWire.resolve inputs n
    aWires := p.aWires.map (SymWire.resolve inputs n)
    bWires := p.bWires.map (SymWire.resolve inputs n)
    qWires := p.qWires.map (SymWire.resolve inputs n)
    rWires := p.rWires.map (SymWire.resolve inputs n)
    carryWires := p.carryWires.map (SymWire.resolve inputs n) }

theorem SymPolyPort.resolve_fields (inputs n : Nat) (p : SymPolyPort) :
    (p.resolve inputs n).kind = p.kind ∧
    (p.resolve inputs n).enableWire = p.enableWire.resolve inputs n ∧
    (p.resolve inputs n).aWires = p.aWires.map (SymWire.resolve inputs n) ∧
    (p.resolve inputs n).bWires = p.bWires.map (SymWire.resolve inputs n) ∧
    (p.resolve inputs n).qWires = p.qWires.map (SymWire.resolve inputs n) ∧
    (p.resolve inputs n).rWires = p.rWires.map (SymWire.resolve inputs n) ∧
    (p.resolve inputs n).carryWires = p.carryWires.map (SymWire.resolve inputs n) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem ZCircuit.toCone1_and_toZMeta_fields (key : String) (raw : ZCircuit) :
    let fc := raw.finalize
    let resId := SymWire.resolve fc.inputs fc.nWit
    let d := raw.toCone1 key
    let m := raw.toZMeta key
    d.key = key ∧
    d.n = fc.nWit ∧
    d.inputs = fc.inputs ∧
    d.ties = fc.ties ∧
    d.rows = fc.rows.map resId ∧
    d.outputs = fc.outputs.map resId ∧
    d.ops.size = fc.ops.size ∧
    m.key = key ∧
    m.hintCount = fc.hintCount ∧
    m.gates = fc.gates.map (SymGateStep.resolve fc.inputs fc.nWit) ∧
    m.busPorts = fc.busPorts.map (SymBusPort.resolve fc.inputs fc.nWit) ∧
    m.polyPorts = fc.polyPorts.map (SymPolyPort.resolve fc.inputs fc.nWit) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, rfl, rfl, rfl, rfl, rfl⟩
  exact Array.size_map ..

end ZkEvm
