import Std

/-!
# SREL version 1

From the Lean directory run `lake env lean --run Spliff/Srel.lean ../srel`.
Pass a second directory to also write the unrolled bit-plane functions.
Indices are natural numbers internally. Encoding rejects lengths and indices
that do not fit their Rust fields. The binary codec is independent of the
per-table limit imposed by the forward checker.
-/
namespace Spliff.Srel
set_option autoImplicit false

abbrev Wire := Nat

inductive BitSliceOp where
  | hint (dst index : Nat)
  | and (dst a b : Wire)
  | xor (dst a b : Wire)
  | not (dst a : Wire)
  | maj3 (dst a b c : Wire)
  | skipAdd (lo hi : Wire) (inputs : Vector Wire 7)
  | popCount (dst : Wire) (inputs : Array Wire)
  deriving DecidableEq

structure OneHotChunkSpec where
  baseWire : Wire
  logWidth : UInt8
  deriving DecidableEq

/-- Canonical row tags. Weighted terms pack the shift in the high byte
    of the index. Both encoders reject shifts above 45. -/
inductive RowKind where
  | linear
  | product (a b : Wire)
  | affineBit
  | weighted
  | bilinearProduct (lhs rhs : Array (Wire × Int8))
  deriving DecidableEq, BEq

structure SparseRow where
  terms : Array (Wire × Int8)
  kind : RowKind := .linear
  deriving DecidableEq

structure TableSpec where
  name : String
  numWires : Nat := 2
  publicTies : Nat := 0
  numHints : Nat := 0
  onehotChunks : Array OneHotChunkSpec := #[]
  constraints : Array SparseRow := #[]
  forwardSchedule : Array BitSliceOp := #[]
  deriving DecidableEq

structure ShoutRomSpec where
  name : String
  logEntries : UInt8
  valueCols : Array (Array Int64)
  readerTable : Nat
  addrChunks : Array OneHotChunkSpec
  virtualOutId : Nat
  deriving DecidableEq

structure TwistMemSpec where
  name : String
  logCells : UInt8
  blockWords : Nat
  accessorTable : Nat
  addrChunks : Array OneHotChunkSpec
  deltaWires : Array (Wire × Int64)
  deriving DecidableEq

structure VirtualOperandSpec where
  sourceTable : Nat
  targetSpace : Nat
  wordOffset : Nat
  deriving DecidableEq

structure Region where
  table : Nat
  chunks : Array OneHotChunkSpec
  startWires : Array Wire
  endWires : Array Wire
  deriving DecidableEq

structure Port where
  table : Nat
  row : Nat
  wire : Wire
  deriving DecidableEq

inductive WireLink where
  | copy (a b : Port) (bits : Nat)
  | pin (a : Port) (bits : UInt8) (value : UInt64)
  | rom (index column : Nat) (wire : Wire) (bits : UInt8)
  | memory (index : Nat) (wire : Wire) (bits : UInt8)
  | product (table : Nat) (a b dst : Wire) (aBits bBits : UInt8)
  | virtualRead (index : Nat) (dst : Port) (bits : Nat)
  deriving DecidableEq

structure HotwireLinkSpec where
  regions : Array Region
  virtualReads : Array VirtualOperandSpec
  bindings : Array WireLink := #[]
  deriving DecidableEq

structure SrelBundle where
  name : String
  tables : Array TableSpec
  shoutRoms : Array ShoutRomSpec := #[]
  twistMemories : Array TwistMemSpec := #[]
  hotwire : Option HotwireLinkSpec := none
  deriving DecidableEq

def magic : ByteArray := ⟨#[83, 82, 69, 76, 1, 0, 0, 0]⟩

namespace Write
abbrev Put := StateT ByteArray Option Unit

def byte (x : UInt8) : Put := modify (·.push x)

def le (n x : Nat) : Put := do
  let mut v := x
  for _ in [:n] do
    byte v.toUInt8
    v := v >>> 8
  guard (v == 0)

abbrev u32 := le 4
abbrev u16 := le 2
def i64 (x : Int64) := le 8 x.toUInt64.toNat

def str (s : String) : Put := do
  let bs := s.toUTF8
  u32 bs.size
  modify (· ++ bs)

def vec {α : Type} (put : α → Put) (xs : Array α) : Put := do
  u32 xs.size
  for x in xs do put x

def opt {α : Type} (put : α → Put) : Option α → Put
  | none => byte 0
  | some x => do byte 1; put x

def chunks := vec fun (c : OneHotChunkSpec) => do
  u32 c.baseWire
  byte c.logWidth

def terms (xs : Array (Wire × Int8)) (weighted := false) : Put := do
  u16 xs.size
  for (w,k) in xs do
    guard (w < 2^32-1 && (!weighted || (w >>> 24) ≤ 45))
    u32 w
    byte k.toUInt8

def row (r : SparseRow) : Put := do
  terms r.terms (r.kind == .weighted)
  match r.kind with
  | .linear => byte 0
  | .product a b => do byte 1; u32 a; u32 b
  | .affineBit => byte 2
  | .weighted => byte 3
  | .bilinearProduct a b => do byte 4; terms a; terms b

def op : BitSliceOp → Put
  | .hint d i => do byte 0; u32 d; u32 i
  | .and d a b => do byte 1; u32 d; u32 a; u32 b
  | .xor d a b => do byte 2; u32 d; u32 a; u32 b
  | .not d a => do byte 3; u32 d; u32 a
  | .maj3 d a b c => do byte 4; u32 d; u32 a; u32 b; u32 c
  | .skipAdd lo hi xs => do
    byte 5
    u32 lo
    u32 hi
    for x in xs.toArray do u32 x
  | .popCount dst xs => do
    guard (0 < xs.size && xs.size ≤ 31)
    byte 6
    byte xs.size.toUInt8
    u32 dst
    for x in xs do u32 x

def table (t : TableSpec) : Put := do
  str t.name
  u32 t.numWires
  u32 t.publicTies
  u32 t.numHints
  chunks t.onehotChunks
  vec row t.constraints
  vec op t.forwardSchedule

def rom (x : ShoutRomSpec) : Put := do
  str x.name
  byte x.logEntries
  vec (vec i64) x.valueCols
  u16 x.readerTable
  chunks x.addrChunks
  u16 x.virtualOutId

def mem (x : TwistMemSpec) : Put := do
  str x.name
  byte x.logCells
  u16 x.blockWords
  u16 x.accessorTable
  chunks x.addrChunks
  vec (fun (w,k) => do u32 w; i64 k) x.deltaWires

def port (p : Port) : Put := do
  u16 p.table
  u32 p.row
  u32 p.wire

def binding : WireLink → Put
  | .copy a b n => do byte 0; port a; port b; u16 n
  | .pin a n v => do byte 1; port a; byte n; le 8 v.toNat
  | .rom i j w n => do byte 2; u16 i; u16 j; u32 w; byte n
  | .memory i w n => do byte 3; u16 i; u32 w; byte n
  | .product t a b dst m n => do byte 4; u16 t; u32 a; u32 b; u32 dst; byte m; byte n
  | .virtualRead i dst n => do byte 6; u32 i; port dst; u16 n

def links (hw : HotwireLinkSpec) : Put := do
  byte (if hw.bindings.isEmpty then 1 else 2)
  vec (fun r => do
    u16 r.table
    chunks r.chunks
    vec u32 r.startWires
    vec u32 r.endWires) hw.regions
  vec (fun v => do
    u16 v.sourceTable
    u16 v.targetSpace
    u16 v.wordOffset) hw.virtualReads
  unless hw.bindings.isEmpty do vec binding hw.bindings

def bundle (s : SrelBundle) : Put := do
  str s.name
  vec table s.tables
  vec rom s.shoutRoms
  vec mem s.twistMemories
  match s.hotwire with
  | none => byte 0
  | some hw => links hw

end Write

def encodeSrel (s : SrelBundle) : Option ByteArray :=
  ((Write.bundle s).run magic).map Prod.snd

namespace Read
abbrev Get := ReaderT ByteArray (StateT Nat Option)

def take (n : Nat) : Get ByteArray := do
  let bs ← read
  let i ← get
  guard (i+n ≤ bs.size)
  set (i+n)
  return bs.extract i (i+n)

def le (n : Nat) : Get Nat := do
  let bs ← read
  let i ← get
  guard (i+n ≤ bs.size)
  let mut x := 0
  for k in [:n] do
    x := x + (bs[i+k]!.toNat <<< (8*k))
  set (i+n)
  return x

def byte : Get UInt8 := do return (← le 1).toUInt8
abbrev u16 := le 2
abbrev u32 := le 4
def i64 : Get Int64 := do return (← le 8).toUInt64.toInt64

def str : Get String := do
  let some s := String.fromUTF8? (← take (← u32)) | failure
  return s

/-- Every vector element in this format consumes at least one byte. -/
def many {α : Type} (n : Nat) (elem : Get α) : Get (Array α) := do
  guard ((← get) + n ≤ (← read).size)
  let mut xs := #[]
  for _ in [:n] do xs := xs.push (← elem)
  return xs

def vec {α : Type} (elem : Get α) : Get (Array α) := do many (← u32) elem

def opt {α : Type} (elem : Get α) : Get (Option α) := do
  match ← byte with
  | 0 => return none
  | 1 => return some (← elem)
  | _ => failure

def chunks : Get (Array OneHotChunkSpec) := vec do return ⟨← u32, ← byte⟩

def readTerms : Get (Array (Wire × Int8)) := do
  let terms ← many (← u16) do return (← u32, (← byte).toInt8)
  guard (terms.all fun t => t.1 < 2^32-1)
  return terms

def row : Get SparseRow := do
  let terms ← readTerms
  match ← byte with
  | 0 => return ⟨terms,.linear⟩
  | 1 => return ⟨terms,.product (← u32) (← u32)⟩
  | 2 => return ⟨terms,.affineBit⟩
  | 3 =>
    guard (terms.all fun t => (t.1 >>> 24) ≤ 45)
    return ⟨terms,.weighted⟩
  | 4 => return ⟨terms,.bilinearProduct (← readTerms) (← readTerms)⟩
  | _ => failure

def op : Get BitSliceOp := do
  match ← byte with
  | 0 => return .hint (← u32) (← u32)
  | 1 => return .and (← u32) (← u32) (← u32)
  | 2 => return .xor (← u32) (← u32) (← u32)
  | 3 => return .not (← u32) (← u32)
  | 4 => return .maj3 (← u32) (← u32) (← u32) (← u32)
  | 5 => return .skipAdd (← u32) (← u32) #v[← u32, ← u32, ← u32, ← u32, ← u32, ← u32, ← u32]
  | 6 =>
    let n := (← byte).toNat
    guard (0 < n && n ≤ 31)
    return .popCount (← u32) (← many n u32)
  | _ => failure

def table : Get TableSpec := do
  return ⟨← str, ← u32, ← u32, ← u32, ← chunks, ← vec row, ← vec op⟩

def rom : Get ShoutRomSpec := do
  return ⟨← str, ← byte, ← vec (vec i64), ← u16, ← chunks, ← u16⟩

def mem : Get TwistMemSpec := do
  return ⟨← str, ← byte, ← u16, ← u16, ← chunks, ← vec (do return (← u32, ← i64))⟩

def port : Get Port := do return ⟨← u16, ← u32, ← u32⟩

def binding : Get WireLink := do
  match ← byte with
  | 0 => return .copy (← port) (← port) (← u16)
  | 1 => return .pin (← port) (← byte) (← le 8).toUInt64
  | 2 => return .rom (← u16) (← u16) (← u32) (← byte)
  | 3 => return .memory (← u16) (← u32) (← byte)
  | 4 => return .product (← u16) (← u32) (← u32) (← u32) (← byte) (← byte)
  | 6 => return .virtualRead (← u32) (← port) (← u16)
  | _ => failure

def links : Get (Option HotwireLinkSpec) := do
  let tag ← byte
  if tag == 0 then return none
  guard (tag == 1 || tag == 2)
  let regions : Array Region ← vec do return ⟨← u16, ← chunks, ← vec u32, ← vec u32⟩
  let reads : Array VirtualOperandSpec ← vec do return ⟨← u16, ← u16, ← u16⟩
  let edges ← if tag == 2 then vec binding else pure #[]
  guard (tag == 1 || !edges.isEmpty)
  return some ⟨regions, reads, edges⟩

def bundle : Get SrelBundle := do
  guard ((← take 8) == magic)
  return ⟨← str, ← vec table, ← vec rom, ← vec mem, ← links⟩
end Read

def decodeSrel (raw : ByteArray) : Option SrelBundle := do
  let (s, n) ← (Read.bundle.run raw).run 0
  guard (n == raw.size)
  return s

/-- Only emit bytes that decode to the entire source value. -/
def checkedEncode (s : SrelBundle) : Option ByteArray := do
  let bs ← encodeSrel s
  guard (decodeSrel bs = some s)
  return bs

theorem checkedEncode_roundtrip {s : SrelBundle} {bs : ByteArray}
    (h : checkedEncode s = some bs) :
    encodeSrel s = some bs ∧ decodeSrel bs = some s := by
  unfold checkedEncode at h
  cases e : encodeSrel s with
  | none => simp [e] at h
  | some out =>
    by_cases ok : decodeSrel out = some s
    · simp [e, ok, guard] at h
      subst out
      exact ⟨rfl, ok⟩
    · simp [e, ok, guard] at h
      contradiction

/-! ## Schedule and matrix -/

/-- A half/full adder can use SkipAdd with each operand entered twice.
    General SkipAdd returns bits 1 and 2 of a seven-bit population count. -/
def skip {α : Type} (maj xor3 : α → α → α → α) (v : Vector α 7) : α × α :=
  let x := maj v[0] v[1] v[2]
  let y := maj v[3] v[4] v[5]
  let z := maj (xor3 v[0] v[1] v[2]) (xor3 v[3] v[4] v[5]) v[6]
  (xor3 x y z, maj x y z)

def majority (a b c : Bool) := (a && b) ^^ ((a ^^ b) && c)

theorem skip_correct (a b c d e f g : Bool) :
    let n := a.toNat + b.toNat + c.toNat + d.toNat + e.toNat + f.toNat + g.toNat
    skip majority (fun p q r => p ^^ q ^^ r) #v[a,b,c,d,e,f,g] =
      (n / 2 % 2 == 1, n / 4 == 1) := by
  decide +revert +kernel

def popcountWidth (n : Nat) := if n ≤ 15 then 4 else 5

def countBits : Nat → Nat → List Bool
  | 0, _ => []
  | k+1, n => (n % 2 == 1) :: countBits k (n / 2)

def popcountForward (xs : List Bool) : List Bool :=
  countBits (popcountWidth xs.length) (xs.map Bool.toNat).sum

/-- Value of the physical output terms of the linear row, LSB first. -/
def countValue : List Bool → Nat
  | [] => 0
  | x :: xs => x.toNat + 2 * countValue xs

private theorem countBits_iff (ys : List Bool) (n : Nat) (h : n < 2^ys.length) :
    ys = countBits ys.length n ↔ n = countValue ys := by
  induction ys generalizing n with
  | nil => simp at h; simp [countBits, countValue, h]
  | cons y ys ih =>
    rw [List.length_cons, Nat.pow_succ] at h
    have step := ih (n / 2) (by omega)
    simp only [List.length_cons, countBits, List.cons.injEq, step, countValue]
    cases y <;> simp <;> omega

private theorem popcount_le_length (xs : List Bool) :
    (xs.map Bool.toNat).sum ≤ xs.length := by
  induction xs with
  | nil => simp
  | cons b bs ih => cases b <;> simp <;> omega

/-- The actual schedule outputs are the unique assignment satisfying the
single integer row. The width is fixed by the encoded arity. -/
theorem popcount_forward_iff_matrix (xs ys : List Bool)
    (arity : 1 ≤ xs.length ∧ xs.length ≤ 31)
    (width : ys.length = popcountWidth xs.length) :
    ys = popcountForward xs ↔
    ((xs.map Bool.toNat).sum : Int) - (countValue ys : Int) = 0 := by
  have h : (xs.map Bool.toNat).sum < 2^ys.length := by
    have := popcount_le_length xs
    rw [width, popcountWidth]
    split <;> omega
  unfold popcountForward
  rw [← width, countBits_iff ys _ h]
  omega

private def BitSliceOp.inputs : BitSliceOp → List Wire
  | .hint .. => []
  | .and _ a b | .xor _ a b => [a,b]
  | .not _ a => [a]
  | .maj3 _ a b c => [a,b,c]
  | .skipAdd _ _ v => v.toArray.toList
  | .popCount _ v => v.toList

private def BitSliceOp.outputs : BitSliceOp → List Wire
  | .hint d _ | .and d .. | .xor d .. | .not d _ | .maj3 d .. => [d]
  | .skipAdd lo hi _ => [lo,hi]
  | .popCount d v => (List.range (popcountWidth v.size)).map (d + ·)

/-- A reused plane must have a final XOR-zero and a matching linear
    zero pin. All other wires are single-assignment. The two outputs
    of SkipAdd are simultaneous, even when they reuse input planes. -/
def checkSchedule (t : TableSpec) : Bool := Id.run do
  if t.numWires < 2 + t.publicTies || t.numWires > 524288 then return false
  let mut ready := Array.replicate t.numWires false
  let mut scratch := Array.replicate t.numWires false
  for i in [:2+t.publicTies] do ready := ready.set! i true
  for k in [:min t.constraints.size t.forwardSchedule.size] do
    let some (.xor d 0 0) := t.forwardSchedule[t.forwardSchedule.size-1-k]? | break
    let some ⟨terms,.linear⟩ := t.constraints[t.constraints.size-1-k]? | break
    if terms != #[(d,1)] then break
    if d ≥ t.numWires then return false
    scratch := scratch.set! d true
  for op in t.forwardSchedule do
    if let .hint _ i := op then
      if i ≥ t.numHints then return false
    if let .popCount _ v := op then
      if v.isEmpty || v.size > 31 then return false
    for i in op.inputs do
      if ready[i]? != some true then return false
    if let .skipAdd lo hi _ := op then
      if lo == hi then return false
    for d in op.outputs do
      if d < 2+t.publicTies || d ≥ t.numWires || (ready[d]! && !scratch[d]!) then return false
      ready := ready.set! d true
  return ready.all id

def runForward (t : TableSpec) (pub hints : Array Bool) : Option (Array Bool) := do
  guard (pub.size == t.publicTies && hints.size == t.numHints && checkSchedule t)
  let mut w := Array.replicate t.numWires false
  w := w.set! 1 true
  for i in [:pub.size] do w := w.set! (2+i) pub[i]!
  for op in t.forwardSchedule do
    match op with
    | .hint d i => w := w.set! d hints[i]!
    | .and d a b => w := w.set! d (w[a]! && w[b]!)
    | .xor d a b => w := w.set! d (w[a]! ^^ w[b]!)
    | .not d a => w := w.set! d (!w[a]!)
    | .maj3 d a b c => w := w.set! d (majority w[a]! w[b]! w[c]!)
    | .popCount d v =>
      let bits := popcountForward (v.toList.map fun i => w[i]!)
      for (b,j) in bits.zipIdx do w := w.set! (d+j) b
    | .skipAdd lo hi v =>
      let (x,y) := skip majority (fun a b c => a ^^ b ^^ c) (v.map fun i => w[i]!)
      w := (w.set! lo x).set! hi y
  return w

def checkChunk (w : Array Bool) (c : OneHotChunkSpec) : Bool := Id.run do
  if c.logWidth > 16 then return false
  let stop := c.baseWire + 2^c.logWidth.toNat
  if stop > w.size then return false
  let mut count := 0
  for i in [c.baseWire:stop] do count := count + w[i]!.toNat
  return count == 1

/-- Reject missing references even for terms with a zero coefficient. -/
def evalTerms (w : Array Bool) (xs : Array (Wire × Int8)) (weighted := false) : Option Int := do
  let mut value : Int := 0
  for (id,k) in xs do
    let (i,shift) := if weighted then (id % 2^24,id >>> 24) else (id,0)
    guard (shift ≤ 45)
    if ← w[i]? then value := value + k.toInt * 2^shift
  return value

def checkRow (w : Array Bool) (r : SparseRow) : Bool :=
  match evalTerms w r.terms (r.kind == .weighted) with
  | none => false
  | some z =>
    match r.kind with
    | .linear | .weighted => z == 0
    | .affineBit => z == 0 || z == 1
    | .product a b =>
      match w[a]?, w[b]? with
      | some x, some y => z == (x && y).toNat
      | _, _ => false
    | .bilinearProduct a b =>
      match evalTerms w a, evalTerms w b with
      | some u, some v => (u == 0 || u == 1) && (v == 0 || v == 1) && z == u * v
      | _, _ => false

def checkForwardSatisfiesMatrix (t : TableSpec) (pub hints : Array Bool) : Bool :=
  match runForward t pub hints with
  | none => false
  | some w => t.onehotChunks.all (checkChunk w) && t.constraints.all (checkRow w)

theorem checkForwardSatisfiesMatrix_iff (t : TableSpec) (pub hints : Array Bool) :
    checkForwardSatisfiesMatrix t pub hints = true ↔
      ∃ w, runForward t pub hints = some w ∧
        (∀ i (h : i < t.onehotChunks.size), checkChunk w t.onehotChunks[i] = true) ∧
        (∀ i (h : i < t.constraints.size), checkRow w t.constraints[i] = true) := by
  cases h : runForward t pub hints <;> simp [checkForwardSatisfiesMatrix, h, Array.all_eq_true]

namespace Build

abbrev Gen := StateM TableSpec

def startTable (name : String) (n ties : Nat) : TableSpec :=
  { name, numWires := n+2+ties, numHints := n, publicTies := ties
    forwardSchedule := (Array.range n).map fun i => .hint (2+ties+i) i }

end Build
end Spliff.Srel
