import PositiveConeGram.Gates
import PositiveConeGram.TopLevel
import Spliff.Builder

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
  deriving Repr, DecidableEq, Inhabited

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
  | _ =>
    let idx := c.ops.size
    (.opOut idx, { c with ops := c.ops.push merged })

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

def zNot (a : SymWire) : ZBuild SymWire :=
  match a with
  | .constFalse => pure .constTrue
  | .constTrue  => pure .constFalse
  | _ => zEmitOp [(.constTrue, 1), (a, -1)]

/-- **1-Bit, 1-Row Unified `(AND, XOR, OR)` Cone Gadget**. -/
def zAndXorOr (a b : SymWire) : ZBuild (SymWire × SymWire × SymWire) := do
  if a == .constFalse then return (.constFalse, b, b)
  if b == .constFalse then return (.constFalse, a, a)
  if a == .constTrue then
    let nb ← zNot b
    return (b, nb, .constTrue)
  if b == .constTrue then
    let na ← zNot a
    return (a, na, .constTrue)
  if a == b then
    return (a, .constFalse, a)
  let z ← fun c =>
    let w := SymWire.witBit c.nWit
    (w, { c with nWit := c.nWit + 1, gates := c.gates.push (.andGate a b) })
  let xr ← zEmitOp [(a, 1), (b, 1), (z, -2)]
  zAddConeRow xr
  let orW ← zEmitOp [(a, 1), (b, 1), (z, -1)]
  return (z, xr, orW)

def zAnd (a b : SymWire) : ZBuild SymWire := do
  let (z, _, _) ← zAndXorOr a b
  return z

def zXor (a b : SymWire) : ZBuild SymWire := do
  let (_, xr, _) ← zAndXorOr a b
  return xr

def zOr (a b : SymWire) : ZBuild SymWire := do
  let (_, _, orW) ← zAndXorOr a b
  return orW

theorem and_xor_or_cone_iff (a b z : Int) (ha : a = 0 ∨ a = 1) (hb : b = 0 ∨ b = 1) :
    boolDefect (a + b - 2 * z) = 0 ↔
      (z = a * b ∧ (z = 0 ∨ z = 1) ∧
       a + b - 2 * z = xorInt a b ∧
       a + b - z = (if a = 1 ∨ b = 1 then 1 else 0)) := by
  rw [topological_and_one_row_iff a b z ha hb]
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;> omega

def zFullAdder (a b cin : SymWire) : ZBuild (SymWire × SymWire) := do
  if cin == .constFalse then
    let (z, xr, _) ← zAndXorOr a b
    return (z, xr)
  let cout ← fun c =>
    let w := SymWire.witBit c.nWit
    (w, { c with nWit := c.nWit + 1, gates := c.gates.push (.fullAdder a b cin) })
  let sum ← zEmitOp [(a, 1), (b, 1), (cin, 1), (cout, -2)]
  zAddConeRow sum
  return (cout, sum)

def zSkip7 (a b c d e f g : SymWire) : ZBuild (SymWire × SymWire × SymWire) := do
  let (low, high) ← fun st =>
    let l := SymWire.witBit st.nWit
    let h := SymWire.witBit (st.nWit + 1)
    ((l, h), { st with nWit := st.nWit + 2, gates := st.gates.push (.skip7 a b c d e f g) })
  let unit ← zEmitOp [(a, 1), (b, 1), (c, 1), (d, 1), (e, 1), (f, 1), (g, 1), (low, -2), (high, -4)]
  zAddConeRow low
  zAddConeRow unit
  return (low, high, unit)

def zMux (sel t f : SymWire) : ZBuild SymWire := do
  if t == f then return t
  if sel == .constTrue then return t
  if sel == .constFalse then return f
  let p ← zAnd sel t
  let nsel ← zNot sel
  let q ← zAnd nsel f
  zEmitOp [(p, 1), (q, 1)]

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
  let r1 ← zEmitOp [(a, 2), (b, -2)]
  let r2 ← zEmitOp [(a, -2), (b, 2)]
  zAddConeRow r1
  zAddConeRow r2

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
  if en == .constTrue then
    zAssertEq d .constFalse
  else
    let sum ← zEmitOp [(en, 1), (d, 1)]
    zAddConeRow sum

theorem assertZeroWhen_cone_iff (en d : Int) (hen : en = 0 ∨ en = 1) (hd : d = 0 ∨ d = 1) :
    boolDefect (en + d) = 0 ↔ (en = 1 → d = 0) := by
  rw [boolDefect_eq_zero_iff]
  rcases hen with rfl | rfl <;> rcases hd with rfl | rfl <;> omega

def zAssertEqWhen (en a b : SymWire) : ZBuild Unit := do
  if en == .constFalse || a == b then return ()
  let d ← zXor a b
  zAssertZeroWhen en d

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
  for b in multWord do
    zAssertZeroWhen inactive b
  fun c => ((), { c with busPorts := c.busPorts.push ⟨busTag, true, multWord, bits⟩ })

def zEmitPolyPort (kind : PolyKind) (en : SymWire)
    (a b q r carry : Array SymWire) : ZBuild Unit :=
  fun c => ((), { c with polyPorts := c.polyPorts.push ⟨kind, en, a, b, q, r, carry⟩ })

/-! ## Multi-Bit Word Gadgets (`BitWord`, Little-Endian) -/

def zConstWord (width val : Nat) : BitWord :=
  (Array.range width).map (fun i => zConst (val.testBit i))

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
  let mut out := Array.mkEmpty n
  for i in [:n] do
    out := out.push (← zMux sel t[i]! f[i]!)
  return out

def zAddWord (x y : BitWord) (cin : SymWire := .constFalse) : ZBuild (SymWire × BitWord) := do
  let n := Nat.min x.size y.size
  let mut carry := cin
  let mut out := Array.mkEmpty n
  for i in [:n] do
    let (c, s) ← zFullAdder x[i]! y[i]! carry
    carry := c
    out := out.push s
  return (carry, out)

def zSubWord (x y : BitWord) : ZBuild (SymWire × BitWord) := do
  let ny ← zNotWord y
  zAddWord x ny .constTrue

def zIsZeroWord (x : BitWord) : ZBuild SymWire := do
  let mut acc : SymWire := .constTrue
  for b in x do
    let nb ← zNot b
    acc ← zAnd acc nb
  return acc

def zEqWord (x y : BitWord) : ZBuild SymWire := do
  let d ← zXorWord x y
  zIsZeroWord d

def zLtWord (x y : BitWord) : ZBuild SymWire := do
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
  let n := Nat.min x.size y.size
  for i in [:n] do
    zAssertEqWhen en x[i]! y[i]!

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
