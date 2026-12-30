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

/-- Rust SparseRow packs a 24-bit wire index and an 8-bit exponent. -/
abbrev Weighted.MAX_SHIFT : Nat := 45

def Weighted.packTerm (i : Wire) (k : Int8) (j : Nat) : Wire × Int8 :=
  (i + 2^24*j, k)

/-- A doubled population moves the low two sum bits to SkipAdd's two ports. -/
def fullInputs {α : Type} (a b c zero : α) : Vector α 7 := #v[a,a,b,b,c,c,zero]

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
  | uniformColumns
  | virtualRead (index : Nat) (dst : Port) (bits : Nat)
  | copyStride (a b : Port) (bits count srcStep dstStep : Nat)
  | pinStride (a : Port) (bits : UInt8) (value : UInt64) (count step : Nat)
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

/-! ## Wire well-formedness predicates (exact bit-width, table/port, and `MAX_SHIFT = 45` bounds) -/

def TermWF (weighted : Bool) (t : Wire × Int8) : Prop :=
  t.1 < 2^32 - 1 ∧ (weighted = true → (t.1 >>> 24) ≤ Weighted.MAX_SHIFT)

def TermsWF (weighted : Bool) (xs : Array (Wire × Int8)) : Prop :=
  xs.size < 2^16 ∧ ∀ t ∈ xs.toList, TermWF weighted t

def OneHotChunkSpec.WellFormed (c : OneHotChunkSpec) : Prop :=
  c.baseWire < 2^32

def ChunksWF (cs : Array OneHotChunkSpec) : Prop :=
  cs.size < 2^32 ∧ ∀ c ∈ cs.toList, c.WellFormed

def RowKind.WellFormed : RowKind → Prop
  | .linear => True
  | .product a b => a < 2^32 - 1 ∧ b < 2^32 - 1
  | .affineBit => True
  | .weighted => True
  | .bilinearProduct a b => TermsWF false a ∧ TermsWF false b

def SparseRow.WellFormed (r : SparseRow) : Prop :=
  TermsWF (r.kind == .weighted) r.terms ∧ r.kind.WellFormed

def BitSliceOp.WellFormed : BitSliceOp → Prop
  | .hint d i => d < 2^32 ∧ i < 2^32
  | .and d a b => d < 2^32 ∧ a < 2^32 ∧ b < 2^32
  | .xor d a b => d < 2^32 ∧ a < 2^32 ∧ b < 2^32
  | .not d a => d < 2^32 ∧ a < 2^32
  | .maj3 d a b c => d < 2^32 ∧ a < 2^32 ∧ b < 2^32 ∧ c < 2^32
  | .skipAdd lo hi xs => lo < 2^32 ∧ hi < 2^32 ∧ ∀ i : Fin 7, xs[i] < 2^32
  | .popCount dst xs => 0 < xs.size ∧ xs.size ≤ 31 ∧ dst < 2^32 ∧ ∀ x ∈ xs.toList, x < 2^32

def TableSpec.WellFormed (t : TableSpec) : Prop :=
  t.name.toUTF8.size < 2^32 ∧
  t.numWires < 2^32 ∧
  t.publicTies < 2^32 ∧
  t.numHints < 2^32 ∧
  ChunksWF t.onehotChunks ∧
  (t.constraints.size < 2^32 ∧ ∀ r ∈ t.constraints.toList, r.WellFormed) ∧
  (t.forwardSchedule.size < 2^32 ∧ ∀ o ∈ t.forwardSchedule.toList, o.WellFormed)

def ShoutRomSpec.WellFormed (x : ShoutRomSpec) : Prop :=
  x.name.toUTF8.size < 2^32 ∧
  (x.valueCols.size < 2^32 ∧ ∀ col ∈ x.valueCols.toList, col.size < 2^32) ∧
  x.readerTable < 2^16 ∧
  ChunksWF x.addrChunks ∧
  x.virtualOutId < 2^16

def TwistMemSpec.WellFormed (x : TwistMemSpec) : Prop :=
  x.name.toUTF8.size < 2^32 ∧
  x.blockWords < 2^16 ∧
  x.accessorTable < 2^16 ∧
  ChunksWF x.addrChunks ∧
  (x.deltaWires.size < 2^32 ∧ ∀ p ∈ x.deltaWires.toList, p.1 < 2^32)

def VirtualOperandSpec.WellFormed (v : VirtualOperandSpec) : Prop :=
  v.sourceTable < 2^16 ∧ v.targetSpace < 2^16 ∧ v.wordOffset < 2^16

def Region.WellFormed (r : Region) : Prop :=
  r.table < 2^16 ∧
  ChunksWF r.chunks ∧
  (r.startWires.size < 2^32 ∧ ∀ w ∈ r.startWires.toList, w < 2^32) ∧
  (r.endWires.size < 2^32 ∧ ∀ w ∈ r.endWires.toList, w < 2^32)

def Port.WellFormed (p : Port) : Prop :=
  p.table < 2^16 ∧ p.row < 2^32 ∧ p.wire < 2^32

def WireLink.WellFormed : WireLink → Prop
  | .copy a b n => a.WellFormed ∧ b.WellFormed ∧ n < 2^16
  | .pin a _ _ => a.WellFormed
  | .rom i j w _ => i < 2^16 ∧ j < 2^16 ∧ w < 2^32
  | .memory i w _ => i < 2^16 ∧ w < 2^32
  | .product t a b dst _ _ => t < 2^16 ∧ a < 2^32 ∧ b < 2^32 ∧ dst < 2^32
  | .uniformColumns => True
  | .virtualRead i dst n => i < 2^32 ∧ dst.WellFormed ∧ n < 2^16
  | .copyStride a b n count da db =>
    a.WellFormed ∧ b.WellFormed ∧ n < 2^16 ∧ count < 2^16 ∧ da < 2^32 ∧ db < 2^32
  | .pinStride a _ _ count da => a.WellFormed ∧ count < 2^16 ∧ da < 2^32

def HotwireLinkSpec.WellFormed (hw : HotwireLinkSpec) : Prop :=
  (hw.regions.size < 2^32 ∧ ∀ r ∈ hw.regions.toList, r.WellFormed) ∧
  (hw.virtualReads.size < 2^32 ∧ ∀ v ∈ hw.virtualReads.toList, v.WellFormed) ∧
  (hw.bindings.size < 2^32 ∧ ∀ b ∈ hw.bindings.toList, b.WellFormed)

def SrelBundle.WellFormed (s : SrelBundle) : Prop :=
  s.name.toUTF8.size < 2^32 ∧
  (s.tables.size < 2^32 ∧ ∀ t ∈ s.tables.toList, t.WellFormed) ∧
  (s.shoutRoms.size < 2^32 ∧ ∀ r ∈ s.shoutRoms.toList, r.WellFormed) ∧
  (s.twistMemories.size < 2^32 ∧ ∀ m ∈ s.twistMemories.toList, m.WellFormed) ∧
  (∀ hw, s.hotwire = some hw → hw.WellFormed)

namespace Write
abbrev Put := StateT ByteArray Option Unit

def byte (x : UInt8) : Put := modify (·.push x)

def le : Nat → Nat → Put
  | 0, x => guard (x == 0)
  | n + 1, x => do
    byte x.toUInt8
    le n (x >>> 8)

abbrev u32 := le 4
abbrev u16 := le 2
def i64 (x : Int64) := le 8 x.toUInt64.toNat

def str (s : String) : Put := do
  let bs := s.toUTF8
  u32 bs.size
  modify (· ++ bs)

def putList {α : Type} (put : α → Put) : List α → Put
  | [] => pure ()
  | x :: xs => do put x; putList put xs

def vec {α : Type} (put : α → Put) (xs : Array α) : Put := do
  u32 xs.size
  putList put xs.toList

def opt {α : Type} (put : α → Put) : Option α → Put
  | none => byte 0
  | some x => do byte 1; put x

def chunk (c : OneHotChunkSpec) : Put := do
  u32 c.baseWire
  byte c.logWidth

def chunks := vec chunk

def term (weighted : Bool) (t : Wire × Int8) : Put := do
  guard (t.1 < 2^32 - 1 && (!weighted || (t.1 >>> 24) ≤ Weighted.MAX_SHIFT))
  u32 t.1
  byte t.2.toUInt8

def terms (xs : Array (Wire × Int8)) (weighted := false) : Put := do
  u16 xs.size
  putList (term weighted) xs.toList

/-- The all-ones wire word is reserved in ordinary terms and product factors. -/
def factor (x : Nat) : Put := do
  guard (x < 2^32 - 1)
  u32 x

def row (r : SparseRow) : Put := do
  terms r.terms (r.kind == .weighted)
  match r.kind with
  | .linear => byte 0
  | .product a b => do byte 1; factor a; factor b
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
    u32 xs[0]; u32 xs[1]; u32 xs[2]; u32 xs[3]; u32 xs[4]; u32 xs[5]; u32 xs[6]
  | .popCount dst xs => do
    guard (0 < xs.size && xs.size ≤ 31)
    byte 6
    byte xs.size.toUInt8
    u32 dst
    putList u32 xs.toList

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

def deltaWire (p : Wire × Int64) : Put := do
  u32 p.1
  i64 p.2

def mem (x : TwistMemSpec) : Put := do
  str x.name
  byte x.logCells
  u16 x.blockWords
  u16 x.accessorTable
  chunks x.addrChunks
  vec deltaWire x.deltaWires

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
  | .uniformColumns => byte 5
  | .virtualRead i dst n => do byte 6; u32 i; port dst; u16 n
  | .copyStride a b n count da db => do
    byte 7; port a; port b; u16 n; u16 count; u32 da; u32 db
  | .pinStride a n v count da => do
    byte 8; port a; byte n; le 8 v.toNat; u16 count; u32 da

def region (r : Region) : Put := do
  u16 r.table
  chunks r.chunks
  vec u32 r.startWires
  vec u32 r.endWires

def vread (v : VirtualOperandSpec) : Put := do
  u16 v.sourceTable
  u16 v.targetSpace
  u16 v.wordOffset

def links (hw : HotwireLinkSpec) : Put := do
  byte (if hw.bindings.isEmpty then 1 else 2)
  vec region hw.regions
  vec vread hw.virtualReads
  unless hw.bindings.isEmpty do vec binding hw.bindings

def optLinks : Option HotwireLinkSpec → Put
  | none => byte 0
  | some hw => links hw

def bundle (s : SrelBundle) : Put := do
  str s.name
  vec table s.tables
  vec rom s.shoutRoms
  vec mem s.twistMemories
  optLinks s.hotwire

end Write

def encodeSrel (s : SrelBundle) : Option ByteArray :=
  ((Write.bundle s).run magic).map Prod.snd

namespace Read
abbrev Get := ReaderT ByteArray (StateT Nat Option)

def take (n : Nat) : Get ByteArray := do
  let bs ← read
  let i ← get
  guard (i + n ≤ bs.size)
  set (i + n)
  return bs.extract i (i + n)

def leAt (bs : ByteArray) : Nat → Nat → Nat
  | 0, _ => 0
  | n + 1, i => bs[i]!.toNat + 256 * leAt bs n (i + 1)

def le (n : Nat) : Get Nat := do
  let bs ← read
  let i ← get
  guard (i + n ≤ bs.size)
  set (i + n)
  return leAt bs n i

def byte : Get UInt8 := do return (← le 1).toUInt8
abbrev u16 := le 2
abbrev u32 := le 4
def i64 : Get Int64 := do return (← le 8).toUInt64.toInt64

def str : Get String := do
  let some s := String.fromUTF8? (← take (← u32)) | failure
  return s

def manyAux {α : Type} (elem : Get α) : Nat → Array α → Get (Array α)
  | 0, acc => pure acc
  | n + 1, acc => do
    let x ← elem
    manyAux elem n (acc.push x)

/-- Every vector element in this format consumes at least one byte. -/
def many {α : Type} (n : Nat) (elem : Get α) : Get (Array α) := do
  guard ((← get) + n ≤ (← read).size)
  manyAux elem n #[]

def vec {α : Type} (elem : Get α) : Get (Array α) := do many (← u32) elem

def opt {α : Type} (elem : Get α) : Get (Option α) := do
  match ← byte with
  | 0 => return none
  | 1 => return some (← elem)
  | _ => failure

def chunk : Get OneHotChunkSpec := do return ⟨← u32, ← byte⟩

def chunks : Get (Array OneHotChunkSpec) := vec chunk

def rawTerm : Get (Wire × Int8) := do return (← u32, (← byte).toInt8)

def readTerms : Get (Array (Wire × Int8)) := do
  let terms ← many (← u16) rawTerm
  guard (terms.all fun t => t.1 < 2^32 - 1)
  return terms

def factor : Get Nat := do
  let x ← u32
  guard (x < 2^32 - 1)
  return x

def row : Get SparseRow := do
  let terms ← readTerms
  match ← byte with
  | 0 => return ⟨terms, .linear⟩
  | 1 => return ⟨terms, .product (← factor) (← factor)⟩
  | 2 => return ⟨terms, .affineBit⟩
  | 3 =>
    guard (terms.all fun t => (t.1 >>> 24) ≤ Weighted.MAX_SHIFT)
    return ⟨terms, .weighted⟩
  | 4 => return ⟨terms, .bilinearProduct (← readTerms) (← readTerms)⟩
  | _ => failure

def op : Get BitSliceOp := do
  match ← byte with
  | 0 => return .hint (← u32) (← u32)
  | 1 => return .and (← u32) (← u32) (← u32)
  | 2 => return .xor (← u32) (← u32) (← u32)
  | 3 => return .not (← u32) (← u32)
  | 4 => return .maj3 (← u32) (← u32) (← u32) (← u32)
  | 5 => do
    let lo ← u32; let hi ← u32
    let x0 ← u32; let x1 ← u32; let x2 ← u32; let x3 ← u32
    let x4 ← u32; let x5 ← u32; let x6 ← u32
    return .skipAdd lo hi #v[x0, x1, x2, x3, x4, x5, x6]
  | 6 =>
    let n := (← byte).toNat
    guard (0 < n && n ≤ 31)
    return .popCount (← u32) (← many n u32)
  | _ => failure

def table : Get TableSpec := do
  return ⟨← str, ← u32, ← u32, ← u32, ← chunks, ← vec row, ← vec op⟩

def rom : Get ShoutRomSpec := do
  return ⟨← str, ← byte, ← vec (vec i64), ← u16, ← chunks, ← u16⟩

def deltaWire : Get (Wire × Int64) := do return (← u32, ← i64)

def mem : Get TwistMemSpec := do
  return ⟨← str, ← byte, ← u16, ← u16, ← chunks, ← vec deltaWire⟩

def port : Get Port := do return ⟨← u16, ← u32, ← u32⟩

private def both {α β : Type} (a : Get α) (b : Get β) : Get (α × β) := do
  let x ← a
  let y ← b
  return (x, y)

private def copyRun := both port (both port (both u16 (both u16 (both u32 u32))))
private def pinRun := both port (both byte (both (do return (← le 8).toUInt64) (both u16 u32)))

def binding : Get WireLink := do
  match ← byte with
  | 0 => return .copy (← port) (← port) (← u16)
  | 1 => return .pin (← port) (← byte) (← le 8).toUInt64
  | 2 => return .rom (← u16) (← u16) (← u32) (← byte)
  | 3 => return .memory (← u16) (← u32) (← byte)
  | 4 => return .product (← u16) (← u32) (← u32) (← u32) (← byte) (← byte)
  | 5 => return .uniformColumns
  | 6 => return .virtualRead (← u32) (← port) (← u16)
  | 7 =>
    let (a, b, n, count, da, db) ← copyRun
    return .copyStride a b n count da db
  | 8 =>
    let (a, n, v, count, da) ← pinRun
    return .pinStride a n v count da
  | _ => failure

def region : Get Region := do return ⟨← u16, ← chunks, ← vec u32, ← vec u32⟩

def vread : Get VirtualOperandSpec := do return ⟨← u16, ← u16, ← u16⟩

def links : Get (Option HotwireLinkSpec) := do
  let tag ← byte
  if tag == 0 then return none
  guard (tag == 1 || tag == 2)
  let regions ← vec region
  let reads ← vec vread
  let edges ← if tag == 2 then vec binding else pure #[]
  guard (tag == 1 || !edges.isEmpty)
  return some ⟨regions, reads, edges⟩

def bundleBody : Get SrelBundle := do
  return ⟨← str, ← vec table, ← vec rom, ← vec mem, ← links⟩

def bundle : Get SrelBundle := do
  guard ((← take 8) == magic)
  bundleBody
end Read

def decodeSrel (raw : ByteArray) : Option SrelBundle := do
  let (s, n) ← (Read.bundle.run raw).run 0
  guard (n == raw.size)
  return s

/-! ## Unconditional Codec Roundtrip & Canonicality Proofs -/

section CodecProofs

set_option maxHeartbeats 1200000

private theorem ba_push_eq (a : ByteArray) (b : UInt8) :
    a.push b = a ++ ByteArray.mk #[b] := by
  apply ByteArray.ext
  simp [ByteArray.data_push, ByteArray.data_append]

private theorem ba_get!_eq (a : ByteArray) (i : Nat) (h : i < a.size) :
    a[i]! = a[i] :=
  getElem!_pos a i h

private theorem ba_get!_append_left (a b : ByteArray) (i : Nat) (h : i < a.size) :
    (a ++ b)[i]! = a[i]! := by
  have h1 : i < (a ++ b).size := by rw [ByteArray.size_append]; omega
  rw [ba_get!_eq (a ++ b) i h1, ba_get!_eq a i h, ByteArray.getElem_append_left h]

private theorem ba_get!_append_right (a b : ByteArray) (i : Nat) (h1 : a.size ≤ i)
    (h2 : i < a.size + b.size) :
    (a ++ b)[i]! = b[i - a.size]! := by
  have h3 : i < (a ++ b).size := by rw [ByteArray.size_append]; omega
  have h4 : i - a.size < b.size := by omega
  rw [ba_get!_eq (a ++ b) i h3, ba_get!_eq b (i - a.size) h4, ByteArray.getElem_append_right h1]

private theorem ba_extract_append_exact (a b c : ByteArray) :
    (a ++ b ++ c).extract a.size (a.size + b.size) = b := by
  apply ByteArray.ext
  apply Array.ext
  · change ((a ++ b ++ c).extract a.size (a.size + b.size)).size = b.size
    rw [ByteArray.size_extract, ByteArray.size_append, ByteArray.size_append]
    omega
  · intro i hi1 hi2
    have hlt : i < ((a ++ b ++ c).extract a.size (a.size + b.size)).size := hi1
    have hltb : i < b.size := hi2
    change ((a ++ b ++ c).extract a.size (a.size + b.size))[i] = b[i]
    rw [ByteArray.getElem_extract hlt]
    have h1 : a.size + i < (a ++ b).size := by rw [ByteArray.size_append]; omega
    rw [ByteArray.getElem_append_left h1]
    rw [ByteArray.getElem_append_right (by omega : a.size ≤ a.size + i)]
    simp

private theorem ba_extract_append_extract (bs : ByteArray) (i j k : Nat)
    (hij : i ≤ j) (hjk : j ≤ k) (hk : k ≤ bs.size) :
    bs.extract i j ++ bs.extract j k = bs.extract i k := by
  apply ByteArray.ext
  apply Array.ext
  · change (bs.extract i j ++ bs.extract j k).size = (bs.extract i k).size
    rw [ByteArray.size_append, ByteArray.size_extract, ByteArray.size_extract, ByteArray.size_extract]
    omega
  · intro idx hi1 hi2
    have h1 : idx < (bs.extract i j ++ bs.extract j k).size := hi1
    have h2 : idx < (bs.extract i k).size := hi2
    change (bs.extract i j ++ bs.extract j k)[idx] = (bs.extract i k)[idx]
    rw [ByteArray.getElem_extract h2]
    have hsz1 : (bs.extract i j).size = j - i := by rw [ByteArray.size_extract]; omega
    have hsz2 : (bs.extract j k).size = k - j := by rw [ByteArray.size_extract]; omega
    have hszk : (bs.extract i k).size = k - i := by rw [ByteArray.size_extract]; omega
    by_cases hlt : idx < (bs.extract i j).size
    · rw [ByteArray.getElem_append_left hlt, ByteArray.getElem_extract hlt]
    · have hge : (bs.extract i j).size ≤ idx := Nat.le_of_not_lt hlt
      rw [ByteArray.getElem_append_right hge]
      have hlt2 : idx - (bs.extract i j).size < (bs.extract j k).size := by omega
      rw [ByteArray.getElem_extract hlt2]
      congr 1
      omega

private theorem ba_extract_full (bs : ByteArray) : bs.extract 0 bs.size = bs := by
  apply ByteArray.ext
  apply Array.ext
  · change (bs.extract 0 bs.size).size = bs.size
    rw [ByteArray.size_extract]; omega
  · intro i hi1 _
    have h1 : i < (bs.extract 0 bs.size).size := hi1
    change (bs.extract 0 bs.size)[i] = bs[i]
    rw [ByteArray.getElem_extract h1]
    simp

private theorem ba_extract_single (bs : ByteArray) (i : Nat) (hi : i < bs.size) :
    bs.extract i (i + 1) = ByteArray.mk #[bs[i]!] := by
  apply ByteArray.ext
  apply Array.ext
  · change (bs.extract i (i + 1)).size = (ByteArray.mk #[bs[i]!]).size
    rw [ByteArray.size_extract]
    change min (i + 1) bs.size - i = 1
    omega
  · intro idx hi1 hi2
    have hidx : idx = 0 := by simp at hi2; omega
    subst hidx
    have h1 : 0 < (bs.extract i (i + 1)).size := hi1
    change (bs.extract i (i + 1))[0] = bs[i]!
    rw [ByteArray.getElem_extract h1, ba_get!_eq bs i hi]
    simp

private theorem ba_extract_empty (bs : ByteArray) (i : Nat) :
    bs.extract i i = ByteArray.empty := by
  apply ByteArray.ext
  apply Array.ext
  · change (bs.extract i i).size = ByteArray.empty.size
    rw [ByteArray.size_extract, ByteArray.size_empty]; omega
  · intro idx hi1 _
    change idx < (bs.extract i i).size at hi1
    rw [ByteArray.size_extract] at hi1
    omega

/-! ### Monad evaluation helpers for `Write.Put` and `Read.Get` -/

private theorem run_bind_put {α β : Type} (m : StateT ByteArray Option α)
    (f : α → StateT ByteArray Option β) (buf : ByteArray) :
    (m >>= f).run buf = (m.run buf).bind (fun p => (f p.1).run p.2) := rfl

private theorem run_put_pure {α : Type} (a : α) (buf : ByteArray) :
    (pure a : StateT ByteArray Option α).run buf = some (a, buf) := rfl

private theorem run_bind_get {α β : Type} (m : Read.Get α) (f : α → Read.Get β)
    (bs : ByteArray) (i : Nat) :
    ((m >>= f).run bs).run i = ((m.run bs).run i).bind (fun p => ((f p.1).run bs).run p.2) := rfl

private theorem run_get_pure {α : Type} (a : α) (bs : ByteArray) (i : Nat) :
    ((pure a : Read.Get α).run bs).run i = some (a, i) := rfl

private theorem run_get_read (bs : ByteArray) (i : Nat) :
    ((read : Read.Get ByteArray).run bs).run i = some (bs, i) := rfl

private theorem run_get_get (bs : ByteArray) (i : Nat) :
    ((get : Read.Get Nat).run bs).run i = some (i, i) := rfl

private theorem run_get_set (j : Nat) (bs : ByteArray) (i : Nat) :
    ((set j : Read.Get Unit).run bs).run i = some ((), j) := rfl

private theorem run_put_byte (b : UInt8) (buf : ByteArray) :
    (Write.byte b).run buf = some ((), buf ++ ByteArray.mk #[b]) := by
  change some ((), buf.push b) = some ((), buf ++ ByteArray.mk #[b])
  rw [ba_push_eq]

private theorem run_put_guard (p : Prop) [Decidable p] (buf : ByteArray) :
    (guard p : Write.Put).run buf = if p then some ((), buf) else none := by
  by_cases h : p <;> simp [guard, h] <;> rfl

private theorem run_get_guard (p : Prop) [Decidable p] (bs : ByteArray) (i : Nat) :
    ((guard p : Read.Get Unit).run bs).run i = if p then some ((), i) else none := by
  by_cases h : p <;> simp [guard, h] <;> rfl

private theorem run_get_take (n : Nat) (bs : ByteArray) (i : Nat) :
    ((Read.take n).run bs).run i =
      if i + n ≤ bs.size then some (bs.extract i (i + n), i + n) else none := by
  unfold Read.take
  simp only [run_bind_get, run_get_read, run_get_get, run_get_set, run_get_guard, run_get_pure,
    Option.bind_some]
  by_cases h : i + n ≤ bs.size <;> simp [h]

private theorem run_get_le (n : Nat) (bs : ByteArray) (i : Nat) :
    ((Read.le n).run bs).run i =
      if i + n ≤ bs.size then some (Read.leAt bs n i, i + n) else none := by
  unfold Read.le
  simp only [run_bind_get, run_get_read, run_get_get, run_get_set, run_get_guard, run_get_pure,
    Option.bind_some]
  by_cases h : i + n ≤ bs.size <;> simp [h]

private theorem run_get_many (n : Nat) {α : Type} (elem : Read.Get α) (bs : ByteArray) (i : Nat) :
    ((Read.many n elem).run bs).run i =
      if i + n ≤ bs.size then ((Read.manyAux elem n #[]).run bs).run i else none := by
  unfold Read.many
  simp only [run_bind_get, run_get_read, run_get_get, run_get_guard, Option.bind_some]
  by_cases h : i + n ≤ bs.size <;> simp [h]

/-- Exact roundtrip + canonicality contract for a `(Write.Put, Read.Get)` pair. -/
private structure CodecLaw {α : Type} (put : α → Write.Put) (get : Read.Get α)
    (wf : α → Prop) (minBytes : Nat) : Prop where
  write_of_wf : ∀ x, wf x → ∃ chunk : ByteArray,
    minBytes ≤ chunk.size ∧
    ∀ buf, (put x).run buf = some ((), buf ++ chunk)
  wf_of_write : ∀ x buf out, (put x).run buf = some ((), out) → wf x
  read_write : ∀ x buf out tail,
    (put x).run buf = some ((), out) →
    (get.run (out ++ tail)).run buf.size = some (x, out.size)
  write_read : ∀ bs i x j,
    (get.run bs).run i = some (x, j) →
    i + minBytes ≤ j ∧ j ≤ bs.size ∧ wf x ∧
    ∀ buf, (put x).run buf = some ((), buf ++ bs.extract i j)

private theorem put_run_det {α : Type} {put : α → Write.Put} {get : Read.Get α}
    {wf : α → Prop} {m : Nat} (L : CodecLaw put get wf m)
    {x : α} {buf out : ByteArray} (h : (put x).run buf = some ((), out)) :
    ∃ chunk : ByteArray, m ≤ chunk.size ∧ out = buf ++ chunk ∧
      ∀ buf', (put x).run buf' = some ((), buf' ++ chunk) := by
  have hwf := L.wf_of_write x buf out h
  obtain ⟨chunk, hsz, hrun⟩ := L.write_of_wf x hwf
  have heq : some ((), buf ++ chunk) = some ((), out) := (hrun buf).symm.trans h
  simp only [Option.some.injEq, Prod.mk.injEq, true_and] at heq
  exact ⟨chunk, hsz, heq.symm, hrun⟩

private theorem CodecLaw.iff_wf {α : Type} {put : α → Write.Put} {get : Read.Get α}
    {wf wf' : α → Prop} {m : Nat} (L : CodecLaw put get wf m) (hiff : ∀ x, wf x ↔ wf' x) :
    CodecLaw put get wf' m where
  write_of_wf x h := L.write_of_wf x ((hiff x).mpr h)
  wf_of_write x b o h := (hiff x).mp (L.wf_of_write x b o h)
  read_write := L.read_write
  write_read bs i x j h := by
    obtain ⟨h1, h2, h3, h4⟩ := L.write_read bs i x j h
    exact ⟨h1, h2, (hiff x).mp h3, h4⟩

private theorem CodecLaw.congr {α : Type}
    {put₁ put₂ : α → Write.Put} {get₁ get₂ : Read.Get α} {wf : α → Prop} {m : Nat}
    (L : CodecLaw put₁ get₁ wf m)
    (hp : ∀ x buf, (put₁ x).run buf = (put₂ x).run buf)
    (hg : ∀ bs i, (get₁.run bs).run i = (get₂.run bs).run i) :
    CodecLaw put₂ get₂ wf m where
  write_of_wf x h := by
    obtain ⟨c, hs, hr⟩ := L.write_of_wf x h
    exact ⟨c, hs, fun buf => by rw [← hp]; exact hr buf⟩
  wf_of_write x b o h := L.wf_of_write x b o (by rw [hp]; exact h)
  read_write x b o t h := by rw [← hg]; exact L.read_write x b o t (by rw [hp]; exact h)
  write_read bs i x j h := by
    obtain ⟨h1, h2, h3, h4⟩ := L.write_read bs i x j (by rw [hg]; exact h)
    exact ⟨h1, h2, h3, fun buf => by rw [← hp]; exact h4 buf⟩

private theorem CodecLaw.seq {α β : Type}
    {putA : α → Write.Put} {getA : Read.Get α} {wfA : α → Prop} {mA : Nat}
    {putB : β → Write.Put} {getB : Read.Get β} {wfB : β → Prop} {mB : Nat}
    (LA : CodecLaw putA getA wfA mA) (LB : CodecLaw putB getB wfB mB) :
    CodecLaw
      (fun p : α × β => do putA p.1; putB p.2)
      (do let a ← getA; let b ← getB; return (a, b))
      (fun p => wfA p.1 ∧ wfB p.2) (mA + mB) where
  write_of_wf p hp := by
    obtain ⟨cA, hszA, hA⟩ := LA.write_of_wf p.1 hp.1
    obtain ⟨cB, hszB, hB⟩ := LB.write_of_wf p.2 hp.2
    refine ⟨cA ++ cB, by rw [ByteArray.size_append]; omega, fun buf => ?_⟩
    rw [run_bind_put, hA buf, Option.bind_some, hB (buf ++ cA), ByteArray.append_assoc]
  wf_of_write p buf out h := by
    rw [run_bind_put] at h
    cases hA : (putA p.1).run buf with
    | none => rw [hA] at h; cases h
    | some mid =>
      rcases mid with ⟨⟨⟩, mid⟩
      rw [hA, Option.bind_some] at h
      exact ⟨LA.wf_of_write p.1 buf mid hA, LB.wf_of_write p.2 mid out h⟩
  read_write p buf out tail h := by
    rw [run_bind_put] at h
    cases hA : (putA p.1).run buf with
    | none => rw [hA] at h; cases h
    | some mid =>
      rcases mid with ⟨⟨⟩, mid⟩
      rw [hA, Option.bind_some] at h
      obtain ⟨cB, _, hmid, _⟩ := put_run_det LB h
      have heq : out ++ tail = mid ++ (cB ++ tail) := by rw [hmid, ByteArray.append_assoc]
      rw [run_bind_get, heq, LA.read_write p.1 buf mid (cB ++ tail) hA, Option.bind_some]
      rw [run_bind_get, ← heq, LB.read_write p.2 mid out tail h, Option.bind_some]
      rfl
  write_read bs i p k h := by
    rw [run_bind_get] at h
    cases hA : (getA.run bs).run i with
    | none => rw [hA] at h; cases h
    | some rA =>
      rcases rA with ⟨a, j⟩
      rw [hA, Option.bind_some, run_bind_get] at h
      cases hB : (getB.run bs).run j with
      | none => rw [hB] at h; cases h
      | some rB =>
        rcases rB with ⟨b, k'⟩
        rw [hB, Option.bind_some] at h
        change some ((a, b), k') = some (p, k) at h
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hi1, hj1, hwfA, hputA⟩ := LA.write_read bs i a j hA
        obtain ⟨hj2, hk2, hwfB, hputB⟩ := LB.write_read bs j b k' hB
        refine ⟨by omega, hk2, ⟨hwfA, hwfB⟩, fun buf => ?_⟩
        rw [run_bind_put, hputA buf, Option.bind_some, hputB, ByteArray.append_assoc,
          ba_extract_append_extract bs i j k' (by omega) (by omega) hk2]

private theorem CodecLaw.bij {α β : Type}
    {putA : α → Write.Put} {getA : Read.Get α} {wfA : α → Prop} {m : Nat}
    (LA : CodecLaw putA getA wfA m)
    (toA : β → α) (ofA : α → β)
    (h1 : ∀ b, ofA (toA b) = b) (h2 : ∀ a, wfA a → toA (ofA a) = a) :
    CodecLaw (fun b => putA (toA b)) (do return ofA (← getA)) (fun b => wfA (toA b)) m where
  write_of_wf b hb := LA.write_of_wf (toA b) hb
  wf_of_write b buf out h := LA.wf_of_write (toA b) buf out h
  read_write b buf out tail h := by
    rw [run_bind_get, LA.read_write (toA b) buf out tail h, Option.bind_some]
    change some (ofA (toA b), out.size) = some (b, out.size)
    rw [h1]
  write_read bs i b j h := by
    rw [run_bind_get] at h
    cases hA : (getA.run bs).run i with
    | none => rw [hA] at h; cases h
    | some rA =>
      rcases rA with ⟨a, j'⟩
      rw [hA, Option.bind_some] at h
      change some (ofA a, j') = some (b, j) at h
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      obtain ⟨h1', h2', hwfA, hputA⟩ := LA.write_read bs i a j' hA
      have hto : toA (ofA a) = a := h2 a hwfA
      exact ⟨h1', h2', hto.symm ▸ hwfA, fun buf => by rw [hto]; exact hputA buf⟩

/-- Step helper for sequential `read_write` / `write_read` chains. -/
private theorem step_rw {α β : Type}
    {putA : α → Write.Put} {getA : Read.Get α} {wfA : α → Prop} {mA : Nat}
    (LA : CodecLaw putA getA wfA mA)
    {a : α} {buf mid out tail : ByteArray} {k : α → Read.Get β}
    (hA : (putA a).run buf = some ((), mid))
    (hsuf : ∃ c, out = mid ++ c) :
    ((getA >>= k).run (out ++ tail)).run buf.size =
      ((k a).run (out ++ tail)).run mid.size := by
  obtain ⟨c, rfl⟩ := hsuf
  rw [run_bind_get, ByteArray.append_assoc, LA.read_write a buf mid (c ++ tail) hA,
    Option.bind_some, ← ByteArray.append_assoc]

private theorem step_put_combine {α β : Type}
    {putA : α → Write.Put} {putB : β → Write.Put} {a : α} {b : β}
    {bs : ByteArray} {i k j : Nat}
    (hik : i ≤ k) (hkj : k ≤ j) (hj : j ≤ bs.size)
    (hA : ∀ buf, (putA a).run buf = some ((), buf ++ bs.extract i k))
    (hB : ∀ buf, (putB b).run buf = some ((), buf ++ bs.extract k j)) :
    ∀ buf, (do putA a; putB b).run buf = some ((), buf ++ bs.extract i j) := by
  intro buf
  rw [run_bind_put, hA buf, Option.bind_some, hB, ByteArray.append_assoc,
    ba_extract_append_extract bs i k j hik hkj hj]

/-! ### Base Laws: `le`, `byte`, `u16`, `u32`, `u64`, `i64`, `int8`, `str` -/

private theorem leAt_lt (bs : ByteArray) :
    ∀ (n i : Nat), Read.leAt bs n i < 2 ^ (8 * n)
  | 0, _ => by simp [Read.leAt]
  | n + 1, i => by
    simp only [Read.leAt]
    have h1 : bs[i]!.toNat < 256 := UInt8.toNat_lt bs[i]!
    have h2 := leAt_lt bs n (i + 1)
    have hpow : 2 ^ (8 * (n + 1)) = 256 * 2 ^ (8 * n) := by
      rw [Nat.mul_add, Nat.pow_add, Nat.mul_comm]
    omega

private theorem le_write_of_lt : ∀ (n x : Nat), x < 2 ^ (8 * n) →
    ∃ chunk : ByteArray, chunk.size = n ∧
      (∀ buf, (Write.le n x).run buf = some ((), buf ++ chunk)) ∧
      Read.leAt chunk n 0 = x
  | 0, x, hx => by
    have hx0 : x = 0 := by simp at hx; omega
    subst hx0
    refine ⟨ByteArray.empty, rfl, fun buf => ?_, rfl⟩
    simp only [Write.le, run_put_guard, beq_self_eq_true, ↓reduceIte, ByteArray.append_empty]
  | n + 1, x, hx => by
    have hpow : 2 ^ (8 * (n + 1)) = 256 * 2 ^ (8 * n) := by
      rw [Nat.mul_add, Nat.pow_add, Nat.mul_comm]
    have hshift : x >>> 8 = x / 256 := by rw [Nat.shiftRight_eq_div_pow]
    have hlt : x >>> 8 < 2 ^ (8 * n) := by omega
    obtain ⟨c, hsz, hrun, hread⟩ := le_write_of_lt n (x >>> 8) hlt
    have hsz1 : (ByteArray.mk #[x.toUInt8]).size = 1 := rfl
    refine ⟨ByteArray.mk #[x.toUInt8] ++ c, ?_, ?_, ?_⟩
    · rw [ByteArray.size_append, hsz1, hsz]; omega
    · intro buf
      simp only [Write.le]
      rw [run_bind_put, run_put_byte, Option.bind_some, hrun, ByteArray.append_assoc]
    · simp only [Read.leAt]
      have h0 : (ByteArray.mk #[x.toUInt8] ++ c)[0]! = x.toUInt8 := by
        rw [ba_get!_append_left (ByteArray.mk #[x.toUInt8]) c 0 (by omega)]; rfl
      have hshift_read : ∀ (k off : Nat), off + k ≤ c.size →
          Read.leAt (ByteArray.mk #[x.toUInt8] ++ c) k (1 + off) = Read.leAt c k off := by
        intro k
        induction k with
        | zero => intro _ _; rfl
        | succ k ih =>
          intro off hoff
          simp only [Read.leAt]
          have hb : (ByteArray.mk #[x.toUInt8] ++ c)[1 + off]! = c[off]! := by
            have := ba_get!_append_right (ByteArray.mk #[x.toUInt8]) c (1 + off)
              (by omega) (by omega)
            simpa [hsz1] using this
          rw [hb, show 1 + off + 1 = 1 + (off + 1) by omega, ih (off + 1) (by omega)]
      rw [h0, hshift_read n 0 (by omega), hread, hshift]
      have hmod : x.toUInt8.toNat = x % 256 := by
        rw [Nat.toUInt8, UInt8.toNat_ofNat']
      omega

private theorem le_wf_of_write : ∀ (n x : Nat) (buf out : ByteArray),
    (Write.le n x).run buf = some ((), out) → x < 2 ^ (8 * n)
  | 0, x, buf, out, h => by
    simp only [Write.le, run_put_guard, beq_iff_eq] at h
    split at h
    · rename_i hx; subst hx; decide
    · cases h
  | n + 1, x, buf, out, h => by
    simp only [Write.le] at h
    rw [run_bind_put, run_put_byte, Option.bind_some] at h
    have hsub := le_wf_of_write n (x >>> 8) _ out h
    have hshift : x >>> 8 = x / 256 := by rw [Nat.shiftRight_eq_div_pow]
    have hpow : 2 ^ (8 * (n + 1)) = 256 * 2 ^ (8 * n) := by
      rw [Nat.mul_add, Nat.pow_add, Nat.mul_comm]
    omega

private theorem leAt_shift_append (a c t : ByteArray) :
    ∀ (k off : Nat), off + k ≤ c.size →
      Read.leAt (a ++ c ++ t) k (a.size + off) = Read.leAt c k off
  | 0, _, _ => rfl
  | k + 1, off, h => by
    simp only [Read.leAt]
    have h1 : a.size + off < (a ++ c).size := by rw [ByteArray.size_append]; omega
    rw [ba_get!_append_left (a ++ c) t (a.size + off) h1,
      ba_get!_append_right a c (a.size + off) (by omega) (by omega)]
    simp only [Nat.add_sub_cancel_left]
    rw [show a.size + off + 1 = a.size + (off + 1) by omega,
      leAt_shift_append a c t k (off + 1) (by omega)]

private theorem le_write_extract (bs : ByteArray) :
    ∀ (n i : Nat), i + n ≤ bs.size →
      ∀ buf, (Write.le n (Read.leAt bs n i)).run buf = some ((), buf ++ bs.extract i (i + n))
  | 0, i, _, buf => by
    simp only [Read.leAt, Write.le, run_put_guard, beq_self_eq_true, ↓reduceIte, Nat.add_zero,
      ba_extract_empty, ByteArray.append_empty]
  | n + 1, i, h, buf => by
    simp only [Read.leAt, Write.le]
    rw [run_bind_put, run_put_byte, Option.bind_some]
    have h0 : bs[i]!.toNat < 256 := UInt8.toNat_lt bs[i]!
    have hbyte_val : (bs[i]!.toNat + 256 * Read.leAt bs n (i + 1)).toUInt8 = bs[i]! := by
      apply UInt8.toNat_inj.mp
      rw [Nat.toUInt8, UInt8.toNat_ofNat']
      change (bs[i]!.toNat + 256 * Read.leAt bs n (i + 1)) % 256 = bs[i]!.toNat
      omega
    have hshift : (bs[i]!.toNat + 256 * Read.leAt bs n (i + 1)) >>> 8 = Read.leAt bs n (i + 1) := by
      rw [Nat.shiftRight_eq_div_pow]
      change (bs[i]!.toNat + 256 * Read.leAt bs n (i + 1)) / 256 = Read.leAt bs n (i + 1)
      omega
    rw [hbyte_val, hshift, ← ba_extract_single bs i (by omega),
      le_write_extract bs n (i + 1) (by omega), ByteArray.append_assoc,
      ba_extract_append_extract bs i (i + 1) (i + 1 + n) (by omega) (by omega) (by omega),
      show i + 1 + n = i + (n + 1) by omega]

private theorem le_law (n : Nat) :
    CodecLaw (Write.le n) (Read.le n) (fun x => x < 2 ^ (8 * n)) n where
  write_of_wf x hx := by
    obtain ⟨c, hsz, hrun, _⟩ := le_write_of_lt n x hx
    exact ⟨c, by omega, hrun⟩
  wf_of_write := le_wf_of_write n
  read_write x buf out tail h := by
    have hx := le_wf_of_write n x buf out h
    obtain ⟨c, hsz, hrun, hread⟩ := le_write_of_lt n x hx
    have hout : out = buf ++ c := by
      have := (hrun buf).symm.trans h
      simp only [Option.some.injEq, Prod.mk.injEq, true_and] at this
      exact this.symm
    subst hout
    have hle : buf.size + n ≤ (buf ++ c ++ tail).size := by
      simp only [ByteArray.size_append]; omega
    simp only [run_get_le, hle, ↓reduceIte]
    have hsh := leAt_shift_append buf c tail n 0 (by omega)
    rw [Nat.add_zero] at hsh
    rw [hsh, hread, ByteArray.size_append, hsz]
  write_read bs i x j h := by
    rw [run_get_le] at h
    split at h
    · rename_i hle
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      exact ⟨Nat.le_refl _, hle, leAt_lt bs n i, le_write_extract bs n i hle⟩
    · cases h

private theorem byte_law : CodecLaw Write.byte Read.byte (fun _ => True) 1 := by
  have L := (le_law 1).bij UInt8.toNat Nat.toUInt8
    (fun b => by apply UInt8.toNat_inj.mp; rw [Nat.toUInt8, UInt8.toNat_ofNat', Nat.mod_eq_of_lt (UInt8.toNat_lt b)])
    (fun a ha => by rw [Nat.toUInt8, UInt8.toNat_ofNat', Nat.mod_eq_of_lt ha])
  have heq_put : ∀ b buf, (Write.le 1 b.toNat).run buf = (Write.byte b).run buf := by
    intro b buf
    have h1 : b.toNat.toUInt8 = b := by
      apply UInt8.toNat_inj.mp
      rw [Nat.toUInt8, UInt8.toNat_ofNat', Nat.mod_eq_of_lt (UInt8.toNat_lt b)]
    have h2 : b.toNat >>> 8 = 0 := by
      rw [Nat.shiftRight_eq_div_pow]; have := UInt8.toNat_lt b; omega
    simp only [Write.le, run_bind_put, h1, h2, run_put_byte, Option.bind_some,
      run_put_guard, beq_self_eq_true, ↓reduceIte]
  exact (L.congr heq_put (fun _ _ => rfl)).iff_wf (fun b => ⟨fun _ => trivial, fun _ => UInt8.toNat_lt b⟩)

private theorem u16_law : CodecLaw Write.u16 Read.u16 (fun x => x < 2^16) 2 :=
  (le_law 2).iff_wf (fun _ => Iff.rfl)

private theorem u32_law : CodecLaw Write.u32 Read.u32 (fun x => x < 2^32) 4 :=
  (le_law 4).iff_wf (fun _ => Iff.rfl)

private theorem u64_law :
    CodecLaw (fun v : UInt64 => Write.le 8 v.toNat) (do return (← Read.le 8).toUInt64)
      (fun _ => True) 8 :=
  ((le_law 8).bij UInt64.toNat Nat.toUInt64
    (fun v => by
      apply UInt64.toNat_inj.mp
      rw [Nat.toUInt64, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (UInt64.toNat_lt v)])
    (fun a ha => by
      rw [Nat.toUInt64, UInt64.toNat_ofNat', Nat.mod_eq_of_lt ha])).iff_wf
    (fun v => ⟨fun _ => trivial, fun _ => UInt64.toNat_lt v⟩)

private theorem i64_law : CodecLaw Write.i64 Read.i64 (fun _ => True) 8 := by
  have h1 : ∀ x : Int64, x.toUInt64.toInt64 = x := fun x => by cases x; rfl
  have h2 : ∀ v : UInt64, v.toInt64.toUInt64 = v := fun v => by cases v; rfl
  have L := (le_law 8).bij (fun x : Int64 => x.toUInt64.toNat) (fun n => n.toUInt64.toInt64)
    (fun x => by
      have : x.toUInt64.toNat.toUInt64 = x.toUInt64 := by
        apply UInt64.toNat_inj.mp
        rw [Nat.toUInt64, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (UInt64.toNat_lt x.toUInt64)]
      rw [this, h1])
    (fun a ha => by rw [h2, Nat.toUInt64, UInt64.toNat_ofNat', Nat.mod_eq_of_lt ha])
  exact L.iff_wf (fun x => ⟨fun _ => trivial, fun _ => UInt64.toNat_lt x.toUInt64⟩)

private theorem int8_law :
    CodecLaw (fun k : Int8 => Write.byte k.toUInt8) (do return (← Read.byte).toInt8) (fun _ => True) 1 := by
  have h1 : ∀ k : Int8, k.toUInt8.toInt8 = k := fun k => by cases k; rfl
  have h2 : ∀ b : UInt8, b.toInt8.toUInt8 = b := fun b => by cases b; rfl
  exact (byte_law.bij Int8.toUInt8 UInt8.toInt8 h1 (fun b _ => h2 b)).iff_wf (fun _ => Iff.rfl)

private theorem str_law :
    CodecLaw Write.str Read.str (fun s => s.toUTF8.size < 2^32) 4 where
  write_of_wf s hs := by
    obtain ⟨cLen, hsz, hLen⟩ := u32_law.write_of_wf s.toUTF8.size hs
    refine ⟨cLen ++ s.toUTF8, by rw [ByteArray.size_append]; omega, fun buf => ?_⟩
    simp only [Write.str, run_bind_put]
    rw [hLen buf, Option.bind_some]
    change some ((), (buf ++ cLen) ++ s.toUTF8) = some ((), buf ++ (cLen ++ s.toUTF8))
    rw [ByteArray.append_assoc]
  wf_of_write s buf out h := by
    simp only [Write.str, run_bind_put] at h
    cases hL : (Write.u32 s.toUTF8.size).run buf with
    | none => rw [hL] at h; cases h
    | some mid =>
      rcases mid with ⟨⟨⟩, mid⟩
      exact u32_law.wf_of_write s.toUTF8.size buf mid hL
  read_write s buf out tail h := by
    simp only [Write.str, run_bind_put] at h
    cases hL : (Write.u32 s.toUTF8.size).run buf with
    | none => rw [hL] at h; cases h
    | some mid =>
      rcases mid with ⟨⟨⟩, mid⟩
      rw [hL, Option.bind_some] at h
      change some ((), mid ++ s.toUTF8) = some ((), out) at h
      simp only [Option.some.injEq, Prod.mk.injEq, true_and] at h
      subst h
      have h1 : (mid ++ s.toUTF8) ++ tail = mid ++ (s.toUTF8 ++ tail) := ByteArray.append_assoc ..
      simp only [Read.str, run_bind_get]
      rw [h1, u32_law.read_write s.toUTF8.size buf mid (s.toUTF8 ++ tail) hL, Option.bind_some]
      have hle : mid.size + s.toUTF8.size ≤ (mid ++ (s.toUTF8 ++ tail)).size := by
        simp only [ByteArray.size_append]; omega
      simp only [run_get_take, hle, ↓reduceIte, Option.bind_some]
      rw [← h1, ba_extract_append_exact mid s.toUTF8 tail]
      have hutf : String.fromUTF8? s.toUTF8 = some s := by
        simp [String.fromUTF8?, String.toUTF8, String.fromUTF8, s.isValidUTF8]
      rw [hutf, ByteArray.size_append]
      rfl
  write_read bs i s j h := by
    simp only [Read.str, run_bind_get] at h
    cases hL : (Read.u32.run bs).run i with
    | none => rw [hL] at h; cases h
    | some rL =>
      rcases rL with ⟨n, k⟩
      rw [hL, Option.bind_some, run_get_take] at h
      split at h
      · rename_i hkn
        rw [Option.bind_some] at h
        cases hu : String.fromUTF8? (bs.extract k (k + n)) with
        | none => rw [hu] at h; cases h
        | some s' =>
          rw [hu] at h
          change some (s', k + n) = some (s, j) at h
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          rcases h with ⟨rfl, rfl⟩
          have hsbytes : s'.toUTF8 = bs.extract k (k + n) := by
            simp only [String.fromUTF8?] at hu
            split at hu
            · simp only [Option.some.injEq] at hu; subst hu; rfl
            · cases hu
          have hnsz : s'.toUTF8.size = n := by
            rw [hsbytes, ByteArray.size_extract]; omega
          obtain ⟨hi1, _, hnlt, hputL⟩ := u32_law.write_read bs i n k hL
          refine ⟨by omega, hkn, hnsz.symm ▸ hnlt, fun buf => ?_⟩
          simp only [Write.str, run_bind_put, hnsz]
          rw [hputL buf, Option.bind_some]
          change some ((), buf ++ bs.extract i k ++ s'.toUTF8) = _
          rw [hsbytes, ByteArray.append_assoc,
            ba_extract_append_extract bs i k (k + n) (by omega) (by omega) hkn]
      · cases h

/-! ### Generic List / Vector / Array Laws -/

private theorem putList_write_of_wf {α : Type}
    {put : α → Write.Put} {get : Read.Get α} {wf : α → Prop} {m : Nat}
    (L : CodecLaw put get wf m) :
    ∀ xs : List α, (∀ x ∈ xs, wf x) →
      ∃ chunk : ByteArray, xs.length * m ≤ chunk.size ∧
        ∀ buf, (Write.putList put xs).run buf = some ((), buf ++ chunk)
  | [], _ =>
    ⟨ByteArray.empty, by simp, fun buf => by
      change some ((), buf) = some ((), buf ++ ByteArray.empty)
      rw [ByteArray.append_empty]⟩
  | x :: xs, hall => by
    obtain ⟨c1, hs1, hr1⟩ := L.write_of_wf x (hall x (List.Mem.head _))
    obtain ⟨c2, hs2, hr2⟩ := putList_write_of_wf L xs (fun y hy => hall y (List.Mem.tail _ hy))
    refine ⟨c1 ++ c2, by rw [ByteArray.size_append, List.length_cons, Nat.succ_mul]; omega,
      fun buf => ?_⟩
    simp only [Write.putList, run_bind_put]
    rw [hr1 buf, Option.bind_some, hr2 (buf ++ c1), ByteArray.append_assoc]

private theorem putList_wf_of_write {α : Type}
    {put : α → Write.Put} {get : Read.Get α} {wf : α → Prop} {m : Nat}
    (L : CodecLaw put get wf m) :
    ∀ xs : List α, ∀ buf out, (Write.putList put xs).run buf = some ((), out) →
      ∀ x ∈ xs, wf x
  | [], _, _, _, _, hx => by cases hx
  | x :: xs, buf, out, h, y, hy => by
    simp only [Write.putList, run_bind_put] at h
    cases h1 : (put x).run buf with
    | none => rw [h1] at h; cases h
    | some mid =>
      rcases mid with ⟨⟨⟩, mid⟩
      rw [h1, Option.bind_some] at h
      rcases List.mem_cons.mp hy with rfl | hmem
      · exact L.wf_of_write y buf mid h1
      · exact putList_wf_of_write L xs mid out h y hmem

private theorem putList_det {α : Type}
    {put : α → Write.Put} {get : Read.Get α} {wf : α → Prop} {m : Nat}
    (L : CodecLaw put get wf m)
    {xs : List α} {buf out : ByteArray} (h : (Write.putList put xs).run buf = some ((), out)) :
    ∃ chunk : ByteArray, xs.length * m ≤ chunk.size ∧ out = buf ++ chunk := by
  have hwf := putList_wf_of_write L xs buf out h
  obtain ⟨c, hsz, hrun⟩ := putList_write_of_wf L xs hwf
  have heq := (hrun buf).symm.trans h
  simp only [Option.some.injEq, Prod.mk.injEq, true_and] at heq
  exact ⟨c, hsz, heq.symm⟩

private theorem manyAux_read_write {α : Type}
    {put : α → Write.Put} {get : Read.Get α} {wf : α → Prop} {m : Nat}
    (L : CodecLaw put get wf m) :
    ∀ xs : List α, ∀ buf out tail acc,
      (Write.putList put xs).run buf = some ((), out) →
      ((Read.manyAux get xs.length acc).run (out ++ tail)).run buf.size =
        some (acc ++ xs.toArray, out.size)
  | [], buf, out, tail, acc, h => by
    change some ((), buf) = some ((), out) at h
    simp only [Option.some.injEq, Prod.mk.injEq, true_and] at h
    subst h
    change some (acc, buf.size) = some (acc ++ #[], buf.size)
    simp
  | x :: xs, buf, out, tail, acc, h => by
    simp only [Write.putList, run_bind_put] at h
    cases h1 : (put x).run buf with
    | none => rw [h1] at h; cases h
    | some mid =>
      rcases mid with ⟨⟨⟩, mid⟩
      rw [h1, Option.bind_some] at h
      obtain ⟨c2, _, hc2⟩ := putList_det L h
      simp only [List.length_cons, Read.manyAux]
      rw [step_rw L h1 ⟨c2, hc2⟩, manyAux_read_write L xs mid out tail (acc.push x) h]
      congr 2
      apply Array.ext'
      simp [Array.toList_append]

private theorem manyAux_write_read {α : Type}
    {put : α → Write.Put} {get : Read.Get α} {wf : α → Prop} {m : Nat}
    (L : CodecLaw put get wf m) :
    ∀ n : Nat, ∀ bs i acc xs j,
      i ≤ bs.size →
      ((Read.manyAux get n acc).run bs).run i = some (xs, j) →
      ∃ suffix : List α, suffix.length = n ∧ xs = acc ++ suffix.toArray ∧
        i + n * m ≤ j ∧ j ≤ bs.size ∧ (∀ x ∈ suffix, wf x) ∧
        ∀ buf, (Write.putList put suffix).run buf = some ((), buf ++ bs.extract i j)
  | 0, bs, i, acc, xs, j, hi_le, h => by
    change some (acc, i) = some (xs, j) at h
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    refine ⟨[], rfl, by simp, by omega, hi_le, (fun _ hx => nomatch hx), fun buf => ?_⟩
    change some ((), buf) = some ((), buf ++ bs.extract i i)
    rw [ba_extract_empty, ByteArray.append_empty]
  | n + 1, bs, i, acc, xs, j, _, h => by
    simp only [Read.manyAux, run_bind_get] at h
    cases h1 : (get.run bs).run i with
    | none => rw [h1] at h; cases h
    | some r1 =>
      rcases r1 with ⟨x, k⟩
      rw [h1, Option.bind_some] at h
      obtain ⟨hi1, hk1, hwf1, hput1⟩ := L.write_read bs i x k h1
      obtain ⟨suf, hlen, hxs, hk2, hj2, hwf2, hput2⟩ :=
        manyAux_write_read L n bs k (acc.push x) xs j hk1 h
      refine ⟨x :: suf, by simp [hlen], ?_, by rw [Nat.succ_mul]; omega, hj2, ?_,
        step_put_combine (by omega) (by omega) hj2 hput1 hput2⟩
      · rw [hxs]; apply Array.ext'; simp [Array.toList_append]
      · intro y hy
        rcases List.mem_cons.mp hy with rfl | hm
        · exact hwf1
        · exact hwf2 y hm

private theorem many_fixed_read_write {α : Type}
    {put : α → Write.Put} {get : Read.Get α} {wf : α → Prop} {m : Nat}
    (L : CodecLaw put get wf m) (hm : 1 ≤ m)
    (xs : Array α) (buf out tail : ByteArray)
    (h : (Write.putList put xs.toList).run buf = some ((), out)) :
    ((Read.many xs.size get).run (out ++ tail)).run buf.size = some (xs, out.size) := by
  obtain ⟨c, hsz, hc⟩ := putList_det L h
  have hle : buf.size + xs.size ≤ (out ++ tail).size := by
    rw [hc, ByteArray.size_append, ByteArray.size_append]
    have h1 : xs.size ≤ xs.toList.length * m := by
      have : xs.toList.length = xs.size := Array.length_toList
      rw [this]; exact Nat.le_mul_of_pos_right xs.size (by omega)
    omega
  simp only [run_get_many, hle, ↓reduceIte]
  have hma := manyAux_read_write L xs.toList buf out tail #[] h
  have hlen : xs.toList.length = xs.size := Array.length_toList
  rw [hlen] at hma
  simpa using hma

private theorem many_fixed_write_read {α : Type}
    {put : α → Write.Put} {get : Read.Get α} {wf : α → Prop} {m : Nat}
    (L : CodecLaw put get wf m)
    (n : Nat) (bs : ByteArray) (i : Nat) (xs : Array α) (j : Nat)
    (h : ((Read.many n get).run bs).run i = some (xs, j)) :
    xs.size = n ∧ i + n * m ≤ j ∧ j ≤ bs.size ∧ (∀ x ∈ xs.toList, wf x) ∧
    ∀ buf, (Write.putList put xs.toList).run buf = some ((), buf ++ bs.extract i j) := by
  rw [run_get_many] at h
  split at h
  · rename_i hle
    obtain ⟨suf, hlen, hxs, h1, h2, h3, h4⟩ := manyAux_write_read L n bs i #[] xs j (by omega) h
    have hxs' : xs = suf.toArray := by simpa using hxs
    subst hxs'
    refine ⟨by simpa using hlen, h1, h2, by simpa using h3, fun buf => by simpa using h4 buf⟩
  · cases h

private theorem prefixed_vec_law {α : Type} (lenBytes : Nat)
    {put : α → Write.Put} {get : Read.Get α} {wf : α → Prop} {m : Nat}
    (L : CodecLaw put get wf m) (hm : 1 ≤ m) :
    CodecLaw
      (fun xs : Array α => do Write.le lenBytes xs.size; Write.putList put xs.toList)
      (do Read.many (← Read.le lenBytes) get)
      (fun xs => xs.size < 2 ^ (8 * lenBytes) ∧ ∀ x ∈ xs.toList, wf x) lenBytes where
  write_of_wf xs hxs := by
    obtain ⟨c1, hsz1, h1⟩ := (le_law lenBytes).write_of_wf xs.size hxs.1
    obtain ⟨c2, _, h2⟩ := putList_write_of_wf L xs.toList hxs.2
    refine ⟨c1 ++ c2, by rw [ByteArray.size_append]; omega, fun buf => ?_⟩
    rw [run_bind_put, h1 buf, Option.bind_some, h2 (buf ++ c1), ByteArray.append_assoc]
  wf_of_write xs buf out h := by
    rw [run_bind_put] at h
    cases h1 : (Write.le lenBytes xs.size).run buf with
    | none => rw [h1] at h; cases h
    | some mid =>
      rcases mid with ⟨⟨⟩, mid⟩
      rw [h1, Option.bind_some] at h
      exact ⟨(le_law lenBytes).wf_of_write xs.size buf mid h1,
        putList_wf_of_write L xs.toList mid out h⟩
  read_write xs buf out tail h := by
    rw [run_bind_put] at h
    cases h1 : (Write.le lenBytes xs.size).run buf with
    | none => rw [h1] at h; cases h
    | some mid =>
      rcases mid with ⟨⟨⟩, mid⟩
      rw [h1, Option.bind_some] at h
      obtain ⟨c2, _, hc2⟩ := putList_det L h
      rw [step_rw (le_law lenBytes) h1 ⟨c2, hc2⟩]
      exact many_fixed_read_write L hm xs mid out tail h
  write_read bs i xs j h := by
    rw [run_bind_get] at h
    cases h1 : ((Read.le lenBytes).run bs).run i with
    | none => rw [h1] at h; cases h
    | some r1 =>
      rcases r1 with ⟨n, k⟩
      rw [h1, Option.bind_some] at h
      obtain ⟨hi1, _, hnlt, hput1⟩ := (le_law lenBytes).write_read bs i n k h1
      obtain ⟨hsz, hk2, hj2, hwf2, hput2⟩ := many_fixed_write_read L n bs k xs j h
      refine ⟨by omega, hj2, ⟨hsz.symm ▸ hnlt, hwf2⟩, ?_⟩
      rw [hsz]
      exact step_put_combine (by omega) (by omega) hj2 hput1 hput2

private theorem vec_law {α : Type}
    {put : α → Write.Put} {get : Read.Get α} {wf : α → Prop} {m : Nat}
    (L : CodecLaw put get wf m) (hm : 1 ≤ m) :
    CodecLaw (Write.vec put) (Read.vec get)
      (fun xs => xs.size < 2^32 ∧ ∀ x ∈ xs.toList, wf x) 4 :=
  (prefixed_vec_law 4 L hm).iff_wf (fun _ => Iff.rfl)

/-! ### Struct & Record Laws (built via `CodecLaw.seq` + `CodecLaw.bij`) -/

private theorem bind_get_assoc {α β γ : Type} (m : Read.Get α) (f : α → Read.Get β)
    (g : β → Read.Get γ) (bs : ByteArray) (i : Nat) :
    (((m >>= f) >>= g).run bs).run i = ((m >>= fun x => f x >>= g).run bs).run i := by
  simp only [run_bind_get]; cases (m.run bs).run i <;> rfl

private theorem chunk_law :
    CodecLaw Write.chunk Read.chunk OneHotChunkSpec.WellFormed 5 := by
  have L := (u32_law.seq byte_law).bij
    (fun c : OneHotChunkSpec => (c.baseWire, c.logWidth))
    (fun p => ⟨p.1, p.2⟩) (fun c => by cases c; rfl) (fun p _ => by cases p; rfl)
  refine (L.congr (fun _ _ => rfl) ?_).iff_wf (fun _ => by simp [OneHotChunkSpec.WellFormed])
  intro bs i
  simp only [Read.chunk, run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]

private theorem chunks_law : CodecLaw Write.chunks Read.chunks ChunksWF 4 :=
  (vec_law chunk_law (by decide)).iff_wf (fun _ => Iff.rfl)

private theorem rawTerm_law :
    CodecLaw (fun t : Wire × Int8 => do Write.u32 t.1; Write.byte t.2.toUInt8)
      Read.rawTerm (fun t => t.1 < 2^32) 5 :=
  (u32_law.seq int8_law).congr (fun _ _ => rfl)
    (fun bs i => by simp only [Read.rawTerm, run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
  |>.iff_wf (fun _ => by simp)

private theorem term_write_eq_raw (weighted : Bool) (t : Wire × Int8) (h : TermWF weighted t)
    (buf : ByteArray) :
    (Write.term weighted t).run buf = (do Write.u32 t.1; Write.byte t.2.toUInt8).run buf := by
  have hg : (t.1 < 2^32 - 1 && (!weighted || (t.1 >>> 24) ≤ Weighted.MAX_SHIFT)) = true := by
    cases weighted with
    | false => simp [h.1]
    | true => simp [h.1, h.2 rfl]
  simp only [Write.term, run_bind_put, run_put_guard, hg, ↓reduceIte, Option.bind_some]

private theorem putList_term_eq_raw (weighted : Bool) :
    ∀ xs : List (Wire × Int8), (∀ t ∈ xs, TermWF weighted t) →
      ∀ buf, (Write.putList (Write.term weighted) xs).run buf =
        (Write.putList (fun t : Wire × Int8 => do Write.u32 t.1; Write.byte t.2.toUInt8) xs).run buf
  | [], _, _ => rfl
  | x :: xs, hall, buf => by
    simp only [Write.putList]
    rw [run_bind_put, run_bind_put, term_write_eq_raw weighted x (hall x (List.Mem.head _)) buf]
    cases (do Write.u32 x.1; Write.byte x.2.toUInt8).run buf with
    | none => rfl
    | some p => exact putList_term_eq_raw weighted xs (fun y hy => hall y (List.Mem.tail _ hy)) p.2

private theorem putList_term_wf (weighted : Bool) :
    ∀ xs : List (Wire × Int8), ∀ buf out,
      (Write.putList (Write.term weighted) xs).run buf = some ((), out) →
      ∀ t ∈ xs, TermWF weighted t
  | [], _, _, _, _, hx => by cases hx
  | x :: xs, buf, out, h, y, hy => by
    simp only [Write.putList, Write.term, run_bind_put, run_put_guard] at h
    split at h
    · rename_i hg
      have hwf_x : TermWF weighted x := by
        simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true',
          decide_eq_true_eq] at hg
        refine ⟨hg.1, fun hw => ?_⟩
        rcases hg.2 with hnw | hle
        · rw [hw] at hnw; cases hnw
        · exact hle
      rw [Option.bind_some] at h
      cases h1 : (Write.u32 x.1).run buf with
      | none => rw [h1] at h; cases h
      | some m1 =>
        rw [h1, Option.bind_some] at h
        cases h2 : (Write.byte x.2.toUInt8).run m1.2 with
        | none => rw [h2] at h; cases h
        | some m2 =>
          rw [h2, Option.bind_some] at h
          rcases List.mem_cons.mp hy with rfl | hmem
          · exact hwf_x
          · exact putList_term_wf weighted xs m2.2 out h y hmem
    · cases h

private theorem terms_write_eq_raw (weighted : Bool) (xs : Array (Wire × Int8))
    (h : TermsWF weighted xs) (buf : ByteArray) :
    (Write.terms xs weighted).run buf =
      (do Write.u16 xs.size
          Write.putList (fun t : Wire × Int8 => do Write.u32 t.1; Write.byte t.2.toUInt8) xs.toList).run buf := by
  simp only [Write.terms, run_bind_put]
  cases (Write.u16 xs.size).run buf with
  | none => rfl
  | some p => exact putList_term_eq_raw weighted xs.toList h.2 p.2

private theorem terms_wf_of_write (weighted : Bool) (xs : Array (Wire × Int8))
    (buf out : ByteArray) (h : (Write.terms xs weighted).run buf = some ((), out)) :
    TermsWF weighted xs := by
  simp only [Write.terms, run_bind_put] at h
  cases h1 : (Write.u16 xs.size).run buf with
  | none => rw [h1] at h; cases h
  | some mid =>
    rcases mid with ⟨⟨⟩, mid⟩
    rw [h1, Option.bind_some] at h
    exact ⟨u16_law.wf_of_write xs.size buf mid h1, putList_term_wf weighted xs.toList mid out h⟩

private theorem terms_law :
    CodecLaw (fun xs => Write.terms xs false) Read.readTerms (TermsWF false) 2 := by
  have Lraw := prefixed_vec_law 2 rawTerm_law (by decide)
  have hrt_eq : ∀ bs i,
      (Read.readTerms.run bs).run i =
      (((do Read.many (← Read.u16) Read.rawTerm).run bs).run i).bind fun p =>
        if (p.1.all fun t => t.1 < 2^32 - 1) = true then some (p.1, p.2) else none := by
    intro bs i
    simp only [Read.readTerms, run_bind_get, Option.bind_assoc]
    congr 1; funext p
    congr 1; funext q
    rw [run_get_guard]
    split
    · rfl
    · rfl
  refine {
    write_of_wf := fun xs hxs => by
      have hraw : xs.size < 2 ^ (8 * 2) ∧ ∀ t ∈ xs.toList, t.1 < 2^32 :=
        ⟨hxs.1, fun t ht => Nat.lt_trans (hxs.2 t ht).1 (by decide)⟩
      obtain ⟨c, hsz, hrun⟩ := Lraw.write_of_wf xs hraw
      exact ⟨c, hsz, fun buf => by rw [terms_write_eq_raw false xs hxs]; exact hrun buf⟩
    wf_of_write := terms_wf_of_write false
    read_write := fun xs buf out tail h => by
      have hwf := terms_wf_of_write false xs buf out h
      rw [terms_write_eq_raw false xs hwf] at h
      have hread := Lraw.read_write xs buf out tail h
      have hall : (xs.all fun t => t.1 < 2^32 - 1) = true := by
        rw [Array.all_eq_true]
        intro i hi
        simp [(hwf.2 xs[i] (Array.getElem_mem_toList hi)).1]
      rw [hrt_eq, hread, Option.bind_some]
      simp [hall]
    write_read := fun bs i xs j h => by
      rw [hrt_eq] at h
      cases h1 : ((do Read.many (← Read.u16) Read.rawTerm).run bs).run i with
      | none => rw [h1] at h; cases h
      | some r1 =>
        rcases r1 with ⟨ts, k⟩
        rw [h1, Option.bind_some] at h
        split at h
        · rename_i hall
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          rcases h with ⟨rfl, rfl⟩
          obtain ⟨hi1, hk1, hwfraw, hput⟩ := Lraw.write_read bs i ts k h1
          have hwf : TermsWF false ts := by
            refine ⟨hwfraw.1, fun t ht => ⟨?_, fun hc => by cases hc⟩⟩
            obtain ⟨idx, hidx, rfl⟩ := List.mem_iff_getElem.mp ht
            have hidx' : idx < ts.size := by simpa using hidx
            rw [Array.getElem_toList]
            simpa using Array.all_eq_true.mp hall idx hidx'
          refine ⟨hi1, hk1, hwf, fun buf => ?_⟩
          rw [terms_write_eq_raw false ts hwf]
          exact hput buf
        · cases h
  }

/-- Clean helper for `Write.byte tag >> putP` + `Read.byte >>= ...` tagged payload branches. -/
private theorem tagged_write_of_wf (tag : UInt8) {α : Type}
    {putP : α → Write.Put} {getP : Read.Get α} {wfP : α → Prop} {m : Nat}
    (LP : CodecLaw putP getP wfP m) {x : α} (hx : wfP x) :
    ∃ chunk : ByteArray, 1 + m ≤ chunk.size ∧
      ∀ buf, (do Write.byte tag; putP x).run buf = some ((), buf ++ chunk) := by
  obtain ⟨cp, hsz, hp⟩ := LP.write_of_wf x hx
  have h1 : (ByteArray.mk #[tag]).size = 1 := rfl
  refine ⟨ByteArray.mk #[tag] ++ cp, by rw [ByteArray.size_append, h1]; omega, fun buf => ?_⟩
  rw [run_bind_put, run_put_byte, Option.bind_some, hp, ByteArray.append_assoc]

private theorem tagged_wf_of_write (tag : UInt8) {α : Type}
    {putP : α → Write.Put} {getP : Read.Get α} {wfP : α → Prop} {m : Nat}
    (LP : CodecLaw putP getP wfP m) {x : α} {buf out : ByteArray}
    (h : (do Write.byte tag; putP x).run buf = some ((), out)) : wfP x := by
  rw [run_bind_put, run_put_byte, Option.bind_some] at h
  exact LP.wf_of_write x _ out h

private theorem tagged_read_write (tag : UInt8) {α β : Type}
    {putP : α → Write.Put} {getP : Read.Get α} {wfP : α → Prop} {m : Nat}
    (LP : CodecLaw putP getP wfP m) {x : α} {buf out tail : ByteArray}
    (h : (do Write.byte tag; putP x).run buf = some ((), out))
    (branch : UInt8 → Read.Get β) (f : α → β)
    (hbr : ∀ bs k, ((branch tag).run bs).run k = (((do return f (← getP)).run bs).run k)) :
    ((Read.byte >>= branch).run (out ++ tail)).run buf.size = some (f x, out.size) := by
  rw [run_bind_put] at h
  have htag : (Write.byte tag).run buf = some ((), buf ++ ByteArray.mk #[tag]) := run_put_byte tag buf
  rw [htag, Option.bind_some] at h
  obtain ⟨cp, _, hc, _⟩ := put_run_det LP h
  rw [step_rw byte_law htag ⟨cp, hc⟩, hbr, run_bind_get, LP.read_write x _ out tail h, Option.bind_some]
  rfl

private theorem tagged_write_read (tag : UInt8) {α : Type}
    {putP : α → Write.Put} {getP : Read.Get α} {wfP : α → Prop} {m : Nat}
    (LP : CodecLaw putP getP wfP m) {bs : ByteArray} {i k j : Nat} {x : α}
    (ht : (Read.byte.run bs).run i = some (tag, k))
    (hp : (getP.run bs).run k = some (x, j)) :
    i + (1 + m) ≤ j ∧ j ≤ bs.size ∧ wfP x ∧
    ∀ buf, (do Write.byte tag; putP x).run buf = some ((), buf ++ bs.extract i j) := by
  obtain ⟨h1, _, _, hpt⟩ := byte_law.write_read bs i tag k ht
  obtain ⟨h2, hj, hwf, hpp⟩ := LP.write_read bs k x j hp
  exact ⟨by omega, hj, hwf, step_put_combine (by omega) (by omega) hj hpt hpp⟩

private theorem factor_law :
    CodecLaw Write.factor Read.factor (fun x => x < 2^32 - 1) 4 where
  write_of_wf x hx := by
    obtain ⟨c, hs, hc⟩ := u32_law.write_of_wf x (by omega)
    refine ⟨c, hs, fun buf => ?_⟩
    simp only [Write.factor, run_bind_put, run_put_guard, hx, ↓reduceIte, Option.bind_some, hc]
  wf_of_write x buf out h := by
    simp only [Write.factor, run_bind_put, run_put_guard] at h
    split at h
    · assumption
    · cases h
  read_write x buf out tail h := by
    simp only [Write.factor, run_bind_put, run_put_guard] at h
    split at h
    · rename_i hx
      simp only [Read.factor, run_bind_get, u32_law.read_write x buf out tail h,
        Option.bind_some, run_get_guard, hx, ↓reduceIte, run_get_pure]
    · cases h
  write_read bs i x j h := by
    simp only [Read.factor, run_bind_get] at h
    cases hr : (Read.u32.run bs).run i with
    | none => rw [hr] at h; cases h
    | some pair =>
      rcases pair with ⟨v, k⟩
      simp only [hr, Option.bind_some, run_get_guard] at h
      split at h
      · rename_i hv
        change some (v, k) = some (x, j) at h
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
        obtain ⟨lo, hi, _, hw⟩ := u32_law.write_read bs i _ _ hr
        refine ⟨lo, hi, hv, fun buf => ?_⟩
        simp only [Write.factor, run_bind_put, run_put_guard, hv, ↓reduceIte, Option.bind_some, hw]
      · cases h

private theorem row_law : CodecLaw Write.row Read.row SparseRow.WellFormed 3 := by
  have Lprod := factor_law.seq factor_law
  have Lbilin := terms_law.seq terms_law
  have hprod_get : ∀ bs k (ts : Array (Wire × Int8)),
      ((do return SparseRow.mk ts (.product (← Read.factor) (← Read.factor))).run bs).run k =
      ((do let p ← (do let a ← Read.factor; let b ← Read.factor; return (a, b))
           return SparseRow.mk ts (.product p.1 p.2)).run bs).run k := by
    intro bs k ts
    simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
  have hbilin_get : ∀ bs k (ts : Array (Wire × Int8)),
      ((do return SparseRow.mk ts (.bilinearProduct (← Read.readTerms) (← Read.readTerms))).run bs).run k =
      ((do let p ← (do let a ← Read.readTerms; let b ← Read.readTerms; return (a, b))
           return SparseRow.mk ts (.bilinearProduct p.1 p.2)).run bs).run k := by
    intro bs k ts
    simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
  refine {
    write_of_wf := fun r hr => by
      have hwfT : TermsWF (r.kind == RowKind.weighted) r.terms := hr.1
      have hwfF : TermsWF false r.terms := ⟨hwfT.1, fun t ht => ⟨(hwfT.2 t ht).1, fun h => by cases h⟩⟩
      obtain ⟨cT, hszT, hT⟩ := terms_law.write_of_wf r.terms hwfF
      have hTw : ∀ buf, (Write.terms r.terms (r.kind == RowKind.weighted)).run buf = some ((), buf ++ cT) := by
        intro buf
        rw [terms_write_eq_raw (r.kind == RowKind.weighted) r.terms hwfT, ← terms_write_eq_raw false r.terms hwfF]
        exact hT buf
      cases hk : r.kind with
      | linear =>
        refine ⟨cT ++ ByteArray.mk #[0], by rw [ByteArray.size_append]; change 3 ≤ cT.size + 1; omega, fun buf => ?_⟩
        simp only [Write.row, hk, run_bind_put]
        have hT' := hTw buf; rw [hk] at hT'
        rw [hT', Option.bind_some, run_put_byte, ByteArray.append_assoc]
      | affineBit =>
        refine ⟨cT ++ ByteArray.mk #[2], by rw [ByteArray.size_append]; change 3 ≤ cT.size + 1; omega, fun buf => ?_⟩
        simp only [Write.row, hk, run_bind_put]
        have hT' := hTw buf; rw [hk] at hT'
        rw [hT', Option.bind_some, run_put_byte, ByteArray.append_assoc]
      | weighted =>
        refine ⟨cT ++ ByteArray.mk #[3], by rw [ByteArray.size_append]; change 3 ≤ cT.size + 1; omega, fun buf => ?_⟩
        simp only [Write.row, hk, run_bind_put]
        have hT' := hTw buf; rw [hk] at hT'
        rw [hT', Option.bind_some, run_put_byte, ByteArray.append_assoc]
      | product a b =>
        have hrk : a < 2^32 - 1 ∧ b < 2^32 - 1 := by
          unfold SparseRow.WellFormed RowKind.WellFormed at hr; rw [hk] at hr; exact hr.2
        obtain ⟨cp, hszp, hp⟩ := tagged_write_of_wf 1 Lprod (x := (a, b)) hrk
        refine ⟨cT ++ cp, by rw [ByteArray.size_append]; omega, fun buf => ?_⟩
        simp only [Write.row, hk, run_bind_put]
        have hT' := hTw buf; rw [hk] at hT'
        rw [hT', Option.bind_some]
        have hp' := hp (buf ++ cT)
        simp only [run_bind_put] at hp' ⊢
        rw [hp', ByteArray.append_assoc]
      | bilinearProduct a b =>
        have hrk : TermsWF false a ∧ TermsWF false b := by
          unfold SparseRow.WellFormed RowKind.WellFormed at hr; rw [hk] at hr; exact hr.2
        obtain ⟨cp, hszp, hp⟩ := tagged_write_of_wf 4 Lbilin (x := (a, b)) hrk
        refine ⟨cT ++ cp, by rw [ByteArray.size_append]; omega, fun buf => ?_⟩
        simp only [Write.row, hk, run_bind_put]
        have hT' := hTw buf; rw [hk] at hT'
        rw [hT', Option.bind_some]
        have hp' := hp (buf ++ cT)
        simp only [run_bind_put] at hp' ⊢
        rw [hp', ByteArray.append_assoc]
    wf_of_write := fun r buf out h => by
      simp only [Write.row, run_bind_put] at h
      cases hT : (Write.terms r.terms (r.kind == RowKind.weighted)).run buf with
      | none => rw [hT] at h; cases h
      | some mT =>
        rcases mT with ⟨⟨⟩, mT⟩; rw [hT, Option.bind_some] at h
        refine ⟨terms_wf_of_write _ r.terms buf mT hT, ?_⟩
        cases hk : r.kind with
        | linear | affineBit | weighted => trivial
        | product a b =>
          rw [hk] at h
          exact tagged_wf_of_write 1 Lprod (x := (a, b)) h
        | bilinearProduct a b =>
          rw [hk] at h
          exact tagged_wf_of_write 4 Lbilin (x := (a, b)) h
    read_write := fun r buf out tail h => by
      simp only [Write.row, run_bind_put] at h
      cases hT : (Write.terms r.terms (r.kind == RowKind.weighted)).run buf with
      | none => rw [hT] at h; cases h
      | some mT =>
        rcases mT with ⟨⟨⟩, mT⟩; rw [hT, Option.bind_some] at h
        have hwfT := terms_wf_of_write _ r.terms buf mT hT
        have hwfF : TermsWF false r.terms := ⟨hwfT.1, fun t ht => ⟨(hwfT.2 t ht).1, fun h => by cases h⟩⟩
        have hTF : (Write.terms r.terms false).run buf = some ((), mT) := by
          rw [terms_write_eq_raw false r.terms hwfF, ← terms_write_eq_raw (r.kind == RowKind.weighted) r.terms hwfT]
          exact hT
        cases hk : r.kind with
        | linear =>
          rw [hk] at h
          obtain ⟨c0, _, hm0, _⟩ := put_run_det byte_law h
          simp only [Read.row]
          rw [step_rw terms_law hTF ⟨c0, hm0⟩, step_rw byte_law h ⟨ByteArray.empty, ByteArray.append_empty.symm⟩]
          cases r; simp at hk; subst hk; rfl
        | affineBit =>
          rw [hk] at h
          obtain ⟨c2, _, hm2, _⟩ := put_run_det byte_law h
          simp only [Read.row]
          rw [step_rw terms_law hTF ⟨c2, hm2⟩, step_rw byte_law h ⟨ByteArray.empty, ByteArray.append_empty.symm⟩]
          cases r; simp at hk; subst hk; rfl
        | weighted =>
          rw [hk] at h hwfT
          obtain ⟨c3, _, hm3, _⟩ := put_run_det byte_law h
          have hall : (r.terms.all fun t => (t.1 >>> 24) ≤ Weighted.MAX_SHIFT) = true := by
            rw [Array.all_eq_true]; intro idx hidx
            simp [(hwfT.2 r.terms[idx] (Array.getElem_mem_toList hidx)).2 rfl]
          simp only [Read.row]
          rw [step_rw terms_law hTF ⟨c3, hm3⟩, step_rw byte_law h ⟨ByteArray.empty, ByteArray.append_empty.symm⟩]
          simp only [run_bind_get, run_get_guard, hall, ↓reduceIte, Option.bind_some]
          cases r; simp at hk; subst hk; rfl
        | product a b =>
          rw [hk] at h
          have hwfP := tagged_wf_of_write 1 Lprod (x := (a, b)) h
          obtain ⟨cp, _, hcp⟩ := tagged_write_of_wf 1 Lprod (x := (a, b)) hwfP
          have hdet : out = mT ++ cp := by
            have := (hcp mT).symm.trans h; simp only [Option.some.injEq, Prod.mk.injEq, true_and] at this; exact this.symm
          cases r; simp at hk; subst hk
          simp only [Read.row]
          rw [step_rw terms_law hTF ⟨cp, hdet⟩]
          exact tagged_read_write 1 Lprod (x := (a, b)) h _ (fun p => SparseRow.mk _ (.product p.1 p.2))
            (fun bs k => hprod_get bs k _)
        | bilinearProduct a b =>
          rw [hk] at h
          have hwfB := tagged_wf_of_write 4 Lbilin (x := (a, b)) h
          obtain ⟨cp, _, hcp⟩ := tagged_write_of_wf 4 Lbilin (x := (a, b)) hwfB
          have hdet : out = mT ++ cp := by
            have := (hcp mT).symm.trans h; simp only [Option.some.injEq, Prod.mk.injEq, true_and] at this; exact this.symm
          cases r; simp at hk; subst hk
          simp only [Read.row]
          rw [step_rw terms_law hTF ⟨cp, hdet⟩]
          exact tagged_read_write 4 Lbilin (x := (a, b)) h _ (fun p => SparseRow.mk _ (.bilinearProduct p.1 p.2))
            (fun bs k => hbilin_get bs k _)
    write_read := fun bs i r j h => by
      simp only [Read.row, run_bind_get] at h
      cases hT : (Read.readTerms.run bs).run i with
      | none => rw [hT] at h; cases h
      | some rT =>
        rcases rT with ⟨ts, k1⟩; rw [hT, Option.bind_some] at h
        cases htag : (Read.byte.run bs).run k1 with
        | none => rw [htag] at h; cases h
        | some rt =>
          rcases rt with ⟨tag, k2⟩; rw [htag, Option.bind_some] at h; dsimp only at h
          obtain ⟨hi1, hk1, hwfT, hputT⟩ := terms_law.write_read bs i ts k1 hT
          obtain ⟨hk2lo, hk2hi, _, hputTag⟩ := byte_law.write_read bs k1 tag k2 htag
          split at h
          · change some (SparseRow.mk ts .linear, k2) = some (r, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            exact ⟨by omega, hk2hi, ⟨hwfT, trivial⟩,
              step_put_combine (by omega) (by omega) hk2hi hputT hputTag⟩
          · rw [hprod_get bs k2 ts, run_bind_get] at h
            cases hp : ((do let a ← Read.factor; let b ← Read.factor; return (a, b)).run bs).run k2 with
            | none => rw [hp] at h; cases h
            | some rp =>
              rcases rp with ⟨⟨a, b⟩, k4⟩; rw [hp, Option.bind_some] at h
              change some (SparseRow.mk ts (.product a b), k4) = some (r, j) at h
              simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
              obtain ⟨hpl, hph, hwp, hpp⟩ := tagged_write_read 1 Lprod htag hp
              exact ⟨by omega, hph, ⟨hwfT, hwp⟩,
                step_put_combine (by omega) (by omega) hph hputT hpp⟩
          · change some (SparseRow.mk ts .affineBit, k2) = some (r, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            exact ⟨by omega, hk2hi, ⟨hwfT, trivial⟩,
              step_put_combine (by omega) (by omega) hk2hi hputT hputTag⟩
          · rw [run_bind_get, run_get_guard] at h
            split at h
            · rename_i hall
              rw [Option.bind_some] at h
              change some (SparseRow.mk ts .weighted, k2) = some (r, j) at h
              simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
              have hwfW : TermsWF true ts := by
                refine ⟨hwfT.1, fun t ht => ⟨(hwfT.2 t ht).1, fun _ => ?_⟩⟩
                obtain ⟨idx, hidx, rfl⟩ := List.mem_iff_getElem.mp ht
                have hidx' : idx < ts.size := by simpa using hidx
                rw [Array.getElem_toList]
                simpa using Array.all_eq_true.mp hall idx hidx'
              have hputW : ∀ buf, (Write.terms ts true).run buf = some ((), buf ++ bs.extract i k1) := by
                intro buf
                rw [terms_write_eq_raw true ts hwfW, ← terms_write_eq_raw false ts hwfT]
                exact hputT buf
              exact ⟨by omega, hk2hi, ⟨hwfW, trivial⟩,
                step_put_combine (by omega) (by omega) hk2hi hputW hputTag⟩
            · cases h
          · rw [hbilin_get bs k2 ts, run_bind_get] at h
            cases hp : ((do let a ← Read.readTerms; let b ← Read.readTerms; return (a, b)).run bs).run k2 with
            | none => rw [hp] at h; cases h
            | some rp =>
              rcases rp with ⟨⟨a, b⟩, k4⟩; rw [hp, Option.bind_some] at h
              change some (SparseRow.mk ts (.bilinearProduct a b), k4) = some (r, j) at h
              simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
              obtain ⟨hpl, hph, hwp, hpp⟩ := tagged_write_read 4 Lbilin htag hp
              exact ⟨by omega, hph, ⟨hwfT, hwp⟩,
                step_put_combine (by omega) (by omega) hph hputT hpp⟩
          · cases h
  }

private theorem u32_seq2 :
    CodecLaw (fun p : Nat × Nat => do Write.u32 p.1; Write.u32 p.2)
      (do return (← Read.u32, ← Read.u32)) (fun p => p.1 < 2^32 ∧ p.2 < 2^32) 8 :=
  u32_law.seq u32_law

private theorem u32_seq3 :
    CodecLaw (fun p : Nat × Nat × Nat => do Write.u32 p.1; Write.u32 p.2.1; Write.u32 p.2.2)
      (do let a ← Read.u32; let b ← Read.u32; let c ← Read.u32; return (a, b, c))
      (fun p => p.1 < 2^32 ∧ p.2.1 < 2^32 ∧ p.2.2 < 2^32) 12 :=
  (u32_law.seq u32_seq2).congr (fun _ _ => rfl)
    (fun bs i => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])

private theorem u32_seq4 :
    CodecLaw
      (fun p : Nat × Nat × Nat × Nat => do
        Write.u32 p.1; Write.u32 p.2.1; Write.u32 p.2.2.1; Write.u32 p.2.2.2)
      (do let a ← Read.u32; let b ← Read.u32; let c ← Read.u32; let d ← Read.u32; return (a, b, c, d))
      (fun p => p.1 < 2^32 ∧ p.2.1 < 2^32 ∧ p.2.2.1 < 2^32 ∧ p.2.2.2 < 2^32) 16 :=
  (u32_law.seq u32_seq3).congr (fun _ _ => rfl)
    (fun bs i => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])

private theorem u32_vec7_law :
    CodecLaw
      (fun xs : Vector Wire 7 => do
        Write.u32 xs[0]; Write.u32 xs[1]; Write.u32 xs[2]; Write.u32 xs[3];
        Write.u32 xs[4]; Write.u32 xs[5]; Write.u32 xs[6])
      (do return #v[← Read.u32, ← Read.u32, ← Read.u32, ← Read.u32, ← Read.u32, ← Read.u32, ← Read.u32])
      (fun xs => ∀ i : Fin 7, xs[i] < 2^32) 28 := by
  have L := u32_law.seq (u32_law.seq (u32_law.seq (u32_law.seq (u32_law.seq (u32_law.seq u32_law)))))
  let toT := fun (xs : Vector Wire 7) => (xs[0], xs[1], xs[2], xs[3], xs[4], xs[5], xs[6])
  let ofT := fun (p : Nat × Nat × Nat × Nat × Nat × Nat × Nat) =>
    #v[p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2.1, p.2.2.2.2.2.2]
  have h1 : ∀ xs : Vector Wire 7, ofT (toT xs) = xs := by
    intro xs; apply Vector.ext; intro i hi
    have hc : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 := by omega
    rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl
  have L' := L.bij toT ofT h1 (fun p _ => by rcases p with ⟨a, b, c, d, e, f, g⟩; rfl)
  refine (L'.congr (fun _ _ => rfl)
    (fun bs i => by simp only [ofT, run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])).iff_wf ?_
  intro xs; constructor
  · intro h i; rcases i with ⟨i, hi⟩
    have hc : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 := by omega
    rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact h.1
    · exact h.2.1
    · exact h.2.2.1
    · exact h.2.2.2.1
    · exact h.2.2.2.2.1
    · exact h.2.2.2.2.2.1
    · exact h.2.2.2.2.2.2
  · intro h
    exact ⟨h ⟨0, by decide⟩, h ⟨1, by decide⟩, h ⟨2, by decide⟩, h ⟨3, by decide⟩,
      h ⟨4, by decide⟩, h ⟨5, by decide⟩, h ⟨6, by decide⟩⟩

private theorem skipAdd_payload_law :
    CodecLaw
      (fun p : Wire × Wire × Vector Wire 7 => do
        Write.u32 p.1; Write.u32 p.2.1;
        Write.u32 p.2.2[0]; Write.u32 p.2.2[1]; Write.u32 p.2.2[2]; Write.u32 p.2.2[3];
        Write.u32 p.2.2[4]; Write.u32 p.2.2[5]; Write.u32 p.2.2[6])
      (do let lo ← Read.u32; let hi ← Read.u32
          let x0 ← Read.u32; let x1 ← Read.u32; let x2 ← Read.u32; let x3 ← Read.u32
          let x4 ← Read.u32; let x5 ← Read.u32; let x6 ← Read.u32
          return (lo, hi, #v[x0, x1, x2, x3, x4, x5, x6]))
      (fun p => p.1 < 2^32 ∧ p.2.1 < 2^32 ∧ ∀ i : Fin 7, p.2.2[i] < 2^32) 36 :=
  (u32_law.seq (u32_law.seq u32_vec7_law)).congr (fun _ _ => rfl)
    (fun bs i => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])

private theorem popCount_payload_law :
    CodecLaw
      (fun p : Wire × Array Wire => do
        guard (0 < p.2.size && p.2.size ≤ 31)
        Write.byte p.2.size.toUInt8; Write.u32 p.1; Write.putList Write.u32 p.2.toList)
      (do let n := (← Read.byte).toNat
          guard (0 < n && n ≤ 31)
          return (← Read.u32, ← Read.many n Read.u32))
      (fun p => 0 < p.2.size ∧ p.2.size ≤ 31 ∧ p.1 < 2^32 ∧ ∀ x ∈ p.2.toList, x < 2^32) 5 where
  write_of_wf p hp := by
    obtain ⟨hpos, hle, hdst, hxs⟩ := hp
    obtain ⟨cd, hsd, hd⟩ := u32_law.write_of_wf p.1 hdst
    obtain ⟨cl, _, hl⟩ := putList_write_of_wf u32_law p.2.toList hxs
    have hg : (0 < p.2.size && p.2.size ≤ 31) = true := by simp [hpos, hle]
    have h1 : (ByteArray.mk #[p.2.size.toUInt8]).size = 1 := rfl
    refine ⟨ByteArray.mk #[p.2.size.toUInt8] ++ cd ++ cl,
      by rw [ByteArray.size_append, ByteArray.size_append, h1]; omega, fun buf => ?_⟩
    simp only [run_bind_put, run_put_guard, hg, ↓reduceIte, Option.bind_some, run_put_byte, hd, hl,
      ByteArray.append_assoc]
  wf_of_write p buf out h := by
    rw [run_bind_put, run_put_guard] at h
    split at h
    · rename_i hg
      have hbnds : 0 < p.2.size ∧ p.2.size ≤ 31 := by simpa using hg
      rw [Option.bind_some, run_bind_put, run_put_byte, Option.bind_some, run_bind_put] at h
      cases hd : (Write.u32 p.1).run (buf ++ ByteArray.mk #[p.2.size.toUInt8]) with
      | none => rw [hd] at h; cases h
      | some m =>
        rcases m with ⟨⟨⟩, m⟩; rw [hd, Option.bind_some] at h
        exact ⟨hbnds.1, hbnds.2, u32_law.wf_of_write p.1 _ m hd,
          putList_wf_of_write u32_law p.2.toList m out h⟩
    · cases h
  read_write p buf out tail h := by
    rw [run_bind_put, run_put_guard] at h
    split at h
    · rename_i hg
      have hbnds : 0 < p.2.size ∧ p.2.size ≤ 31 := by simpa using hg
      rw [Option.bind_some, run_bind_put] at h
      have hn : (Write.byte p.2.size.toUInt8).run buf =
          some ((), buf ++ ByteArray.mk #[p.2.size.toUInt8]) := run_put_byte _ buf
      rw [hn, Option.bind_some, run_bind_put] at h
      cases hd : (Write.u32 p.1).run (buf ++ ByteArray.mk #[p.2.size.toUInt8]) with
      | none => rw [hd] at h; cases h
      | some m =>
        rcases m with ⟨⟨⟩, m⟩; rw [hd, Option.bind_some] at h
        obtain ⟨cd, _, hmd, _⟩ := put_run_det u32_law hd
        obtain ⟨cl, _, hml⟩ := putList_det u32_law h
        have hn_eq : p.2.size.toUInt8.toNat = p.2.size := by
          rw [Nat.toUInt8, UInt8.toNat_ofNat']; exact Nat.mod_eq_of_lt (by omega)
        rw [step_rw byte_law hn ⟨cd ++ cl, by rw [hml, hmd, ByteArray.append_assoc]⟩, hn_eq]
        rw [run_bind_get, run_get_guard]
        simp only [hg, ↓reduceIte, Option.bind_some]
        rw [step_rw u32_law hd ⟨cl, hml⟩, run_bind_get,
          many_fixed_read_write u32_law (by decide) p.2 m out tail h, Option.bind_some]
        rfl
    · cases h
  write_read bs i p j h := by
    rw [run_bind_get] at h
    cases hnb : (Read.byte.run bs).run i with
    | none => rw [hnb] at h; cases h
    | some rnb =>
      rcases rnb with ⟨nb, k1⟩; rw [hnb, Option.bind_some, run_bind_get, run_get_guard] at h
      split at h
      · rename_i hg
        rw [Option.bind_some, run_bind_get] at h
        cases hd : (Read.u32.run bs).run k1 with
        | none => rw [hd] at h; cases h
        | some rd =>
          rcases rd with ⟨dst, k2⟩; rw [hd, Option.bind_some, run_bind_get] at h
          cases hm : ((Read.many nb.toNat Read.u32).run bs).run k2 with
          | none => rw [hm] at h; cases h
          | some rm =>
            rcases rm with ⟨xs, k3⟩; rw [hm, Option.bind_some] at h
            change some ((dst, xs), k3) = some (p, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨hnlo, _, _, hputN⟩ := byte_law.write_read bs i nb k1 hnb
            obtain ⟨hdlo, _, hwd, hputD⟩ := u32_law.write_read bs k1 dst k2 hd
            obtain ⟨hsz, hmlo, hmhi, hwxs, hputXs⟩ := many_fixed_write_read u32_law nb.toNat bs k2 xs k3 hm
            have hbnds : 0 < xs.size ∧ xs.size ≤ 31 := by rw [hsz]; simpa using hg
            have hgx : (0 < xs.size && xs.size ≤ 31) = true := by simp [hbnds.1, hbnds.2]
            have hnb_eq : xs.size.toUInt8 = nb := by
              apply UInt8.toNat_inj.mp
              rw [hsz, Nat.toUInt8, UInt8.toNat_ofNat', Nat.mod_eq_of_lt (UInt8.toNat_lt nb)]
            refine ⟨by omega, hmhi, ⟨hbnds.1, hbnds.2, hwd, hwxs⟩, fun buf => ?_⟩
            simp only [run_bind_put, run_put_guard, hgx, ↓reduceIte, Option.bind_some, hnb_eq]
            exact step_put_combine (by omega) (by omega) hmhi hputN
              (step_put_combine (by omega) (by omega) hmhi hputD hputXs) buf
      · cases h

private theorem op_law : CodecLaw Write.op Read.op BitSliceOp.WellFormed 1 := by
  have hpop_eq : ∀ dst xs buf,
      (Write.op (.popCount dst xs)).run buf =
      (do Write.byte 6; guard (0 < xs.size && xs.size ≤ 31)
          Write.byte xs.size.toUInt8; Write.u32 dst; Write.putList Write.u32 xs.toList).run buf := by
    intro dst xs buf
    simp only [Write.op, run_bind_put, run_put_guard, run_put_byte]
    split <;> simp
  refine {
    write_of_wf := fun o ho => by
      cases o with
      | hint d i =>
        obtain ⟨c, hsz, hc⟩ := tagged_write_of_wf 0 u32_seq2 (x := (d, i)) ho; exact ⟨c, by omega, hc⟩
      | and d a b =>
        obtain ⟨c, hsz, hc⟩ := tagged_write_of_wf 1 u32_seq3 (x := (d, a, b)) ho; exact ⟨c, by omega, hc⟩
      | xor d a b =>
        obtain ⟨c, hsz, hc⟩ := tagged_write_of_wf 2 u32_seq3 (x := (d, a, b)) ho; exact ⟨c, by omega, hc⟩
      | not d a =>
        obtain ⟨c, hsz, hc⟩ := tagged_write_of_wf 3 u32_seq2 (x := (d, a)) ho; exact ⟨c, by omega, hc⟩
      | maj3 d a b c =>
        obtain ⟨c, hsz, hc⟩ := tagged_write_of_wf 4 u32_seq4 (x := (d, a, b, c)) ho; exact ⟨c, by omega, hc⟩
      | skipAdd lo hi xs =>
        obtain ⟨c, hsz, hc⟩ := tagged_write_of_wf 5 skipAdd_payload_law (x := (lo, hi, xs)) ho; exact ⟨c, by omega, hc⟩
      | popCount dst xs =>
        obtain ⟨c, hsz, hc⟩ := tagged_write_of_wf 6 popCount_payload_law (x := (dst, xs)) ho
        exact ⟨c, by omega, fun buf => by rw [hpop_eq]; exact hc buf⟩
    wf_of_write := fun o buf out h => by
      cases o with
      | hint d i => simp only [Write.op] at h; exact tagged_wf_of_write 0 u32_seq2 (x := (d, i)) h
      | and d a b => simp only [Write.op] at h; exact tagged_wf_of_write 1 u32_seq3 (x := (d, a, b)) h
      | xor d a b => simp only [Write.op] at h; exact tagged_wf_of_write 2 u32_seq3 (x := (d, a, b)) h
      | not d a => simp only [Write.op] at h; exact tagged_wf_of_write 3 u32_seq2 (x := (d, a)) h
      | maj3 d a b c => simp only [Write.op] at h; exact tagged_wf_of_write 4 u32_seq4 (x := (d, a, b, c)) h
      | skipAdd lo hi xs => simp only [Write.op] at h; exact tagged_wf_of_write 5 skipAdd_payload_law (x := (lo, hi, xs)) h
      | popCount dst xs => rw [hpop_eq] at h; exact tagged_wf_of_write 6 popCount_payload_law (x := (dst, xs)) h
    read_write := fun o buf out tail h => by
      cases o with
      | hint d i =>
        simp only [Write.op] at h
        exact tagged_read_write 0 u32_seq2 (x := (d, i)) h _ (fun p => BitSliceOp.hint p.1 p.2)
          (fun bs k => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
      | and d a b =>
        simp only [Write.op] at h
        exact tagged_read_write 1 u32_seq3 (x := (d, a, b)) h _ (fun p => BitSliceOp.and p.1 p.2.1 p.2.2)
          (fun bs k => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
      | xor d a b =>
        simp only [Write.op] at h
        exact tagged_read_write 2 u32_seq3 (x := (d, a, b)) h _ (fun p => BitSliceOp.xor p.1 p.2.1 p.2.2)
          (fun bs k => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
      | not d a =>
        simp only [Write.op] at h
        exact tagged_read_write 3 u32_seq2 (x := (d, a)) h _ (fun p => BitSliceOp.not p.1 p.2)
          (fun bs k => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
      | maj3 d a b c =>
        simp only [Write.op] at h
        exact tagged_read_write 4 u32_seq4 (x := (d, a, b, c)) h _ (fun p => BitSliceOp.maj3 p.1 p.2.1 p.2.2.1 p.2.2.2)
          (fun bs k => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
      | skipAdd lo hi xs =>
        simp only [Write.op] at h
        exact tagged_read_write 5 skipAdd_payload_law (x := (lo, hi, xs)) h _ (fun p => BitSliceOp.skipAdd p.1 p.2.1 p.2.2)
          (fun bs k => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
      | popCount dst xs =>
        rw [hpop_eq] at h
        exact tagged_read_write 6 popCount_payload_law (x := (dst, xs)) h _ (fun p => BitSliceOp.popCount p.1 p.2)
          (fun bs k => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
    write_read := fun bs i o j h => by
      simp only [Read.op, run_bind_get] at h
      cases htag : (Read.byte.run bs).run i with
      | none => rw [htag] at h; cases h
      | some rt =>
        rcases rt with ⟨tag, k0⟩; rw [htag, Option.bind_some] at h; dsimp only at h
        split at h
        · have h' : ((do return BitSliceOp.hint (← Read.u32) (← Read.u32)).run bs).run k0 =
              ((do let p ← (do return (← Read.u32, ← Read.u32)); return BitSliceOp.hint p.1 p.2).run bs).run k0 := by
            simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
          rw [h', run_bind_get] at h
          cases hp : ((do return (← Read.u32, ← Read.u32)).run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨d, idx⟩, k1⟩; rw [hp, Option.bind_some] at h
            change some (BitSliceOp.hint d idx, k1) = some (o, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨h1, h2, h3, h4⟩ := tagged_write_read 0 u32_seq2 htag hp
            exact ⟨by omega, h2, h3, h4⟩
        · have h' : ((do return BitSliceOp.and (← Read.u32) (← Read.u32) (← Read.u32)).run bs).run k0 =
              ((do let p ← (do let a ← Read.u32; let b ← Read.u32; let c ← Read.u32; return (a, b, c))
                   return BitSliceOp.and p.1 p.2.1 p.2.2).run bs).run k0 := by
            simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
          rw [h', run_bind_get] at h
          cases hp : ((do let a ← Read.u32; let b ← Read.u32; let c ← Read.u32; return (a, b, c)).run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨d, a, b⟩, k1⟩; rw [hp, Option.bind_some] at h
            change some (BitSliceOp.and d a b, k1) = some (o, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨h1, h2, h3, h4⟩ := tagged_write_read 1 u32_seq3 htag hp
            exact ⟨by omega, h2, h3, h4⟩
        · have h' : ((do return BitSliceOp.xor (← Read.u32) (← Read.u32) (← Read.u32)).run bs).run k0 =
              ((do let p ← (do let a ← Read.u32; let b ← Read.u32; let c ← Read.u32; return (a, b, c))
                   return BitSliceOp.xor p.1 p.2.1 p.2.2).run bs).run k0 := by
            simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
          rw [h', run_bind_get] at h
          cases hp : ((do let a ← Read.u32; let b ← Read.u32; let c ← Read.u32; return (a, b, c)).run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨d, a, b⟩, k1⟩; rw [hp, Option.bind_some] at h
            change some (BitSliceOp.xor d a b, k1) = some (o, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨h1, h2, h3, h4⟩ := tagged_write_read 2 u32_seq3 htag hp
            exact ⟨by omega, h2, h3, h4⟩
        · have h' : ((do return BitSliceOp.not (← Read.u32) (← Read.u32)).run bs).run k0 =
              ((do let p ← (do return (← Read.u32, ← Read.u32)); return BitSliceOp.not p.1 p.2).run bs).run k0 := by
            simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
          rw [h', run_bind_get] at h
          cases hp : ((do return (← Read.u32, ← Read.u32)).run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨d, a⟩, k1⟩; rw [hp, Option.bind_some] at h
            change some (BitSliceOp.not d a, k1) = some (o, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨h1, h2, h3, h4⟩ := tagged_write_read 3 u32_seq2 htag hp
            exact ⟨by omega, h2, h3, h4⟩
        · have h' : ((do return BitSliceOp.maj3 (← Read.u32) (← Read.u32) (← Read.u32) (← Read.u32)).run bs).run k0 =
              ((do let p ← (do let a ← Read.u32; let b ← Read.u32; let c ← Read.u32; let d ← Read.u32; return (a, b, c, d))
                   return BitSliceOp.maj3 p.1 p.2.1 p.2.2.1 p.2.2.2).run bs).run k0 := by
            simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
          rw [h', run_bind_get] at h
          cases hp : ((do let a ← Read.u32; let b ← Read.u32; let c ← Read.u32; let d ← Read.u32; return (a, b, c, d)).run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨d, a, b, c⟩, k1⟩; rw [hp, Option.bind_some] at h
            change some (BitSliceOp.maj3 d a b c, k1) = some (o, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨h1, h2, h3, h4⟩ := tagged_write_read 4 u32_seq4 htag hp
            exact ⟨by omega, h2, h3, h4⟩
        · have h' : ((do let lo ← Read.u32; let hi ← Read.u32
                         let x0 ← Read.u32; let x1 ← Read.u32; let x2 ← Read.u32; let x3 ← Read.u32
                         let x4 ← Read.u32; let x5 ← Read.u32; let x6 ← Read.u32
                         return BitSliceOp.skipAdd lo hi #v[x0, x1, x2, x3, x4, x5, x6]).run bs).run k0 =
              ((do let p ← (do let lo ← Read.u32; let hi ← Read.u32
                               let x0 ← Read.u32; let x1 ← Read.u32; let x2 ← Read.u32; let x3 ← Read.u32
                               let x4 ← Read.u32; let x5 ← Read.u32; let x6 ← Read.u32
                               return (lo, hi, #v[x0, x1, x2, x3, x4, x5, x6]))
                   return BitSliceOp.skipAdd p.1 p.2.1 p.2.2).run bs).run k0 := by
            simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
          rw [h', run_bind_get] at h
          cases hp : ((do let lo ← Read.u32; let hi ← Read.u32
                          let x0 ← Read.u32; let x1 ← Read.u32; let x2 ← Read.u32; let x3 ← Read.u32
                          let x4 ← Read.u32; let x5 ← Read.u32; let x6 ← Read.u32
                          return (lo, hi, #v[x0, x1, x2, x3, x4, x5, x6])).run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨lo, hi, v⟩, k1⟩; rw [hp, Option.bind_some] at h
            change some (BitSliceOp.skipAdd lo hi v, k1) = some (o, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨h1, h2, h3, h4⟩ := tagged_write_read 5 skipAdd_payload_law htag hp
            exact ⟨by omega, h2, h3, h4⟩
        · have h' : ((do let n := (← Read.byte).toNat; guard (0 < n && n ≤ 31)
                         return BitSliceOp.popCount (← Read.u32) (← Read.many n Read.u32)).run bs).run k0 =
              ((do let p ← (do let n := (← Read.byte).toNat; guard (0 < n && n ≤ 31)
                               return (← Read.u32, ← Read.many n Read.u32))
                   return BitSliceOp.popCount p.1 p.2).run bs).run k0 := by
            simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
          rw [h', run_bind_get] at h
          cases hp : ((do let n := (← Read.byte).toNat; guard (0 < n && n ≤ 31)
                          return (← Read.u32, ← Read.many n Read.u32)).run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨dst, xs⟩, k1⟩; rw [hp, Option.bind_some] at h
            change some (BitSliceOp.popCount dst xs, k1) = some (o, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨h1, h2, h3, h4⟩ := tagged_write_read 6 popCount_payload_law htag hp
            exact ⟨by omega, h2, h3, fun buf => by rw [hpop_eq]; exact h4 buf⟩
        · cases h
  }

private theorem table_law : CodecLaw Write.table Read.table TableSpec.WellFormed 28 := by
  have L := str_law.seq (u32_law.seq (u32_law.seq (u32_law.seq
    (chunks_law.seq ((vec_law row_law (by decide)).seq (vec_law op_law (by decide)))))))
  let toT := fun (t : TableSpec) =>
    (t.name, t.numWires, t.publicTies, t.numHints, t.onehotChunks, t.constraints, t.forwardSchedule)
  let ofT := fun (p : String × Nat × Nat × Nat × Array OneHotChunkSpec ×
      Array SparseRow × Array BitSliceOp) =>
    TableSpec.mk p.1 p.2.1 p.2.2.1 p.2.2.2.1 p.2.2.2.2.1 p.2.2.2.2.2.1 p.2.2.2.2.2.2
  have L' := L.bij toT ofT (fun t => by cases t; rfl) (fun p _ => by
    rcases p with ⟨a, b, c, d, e, f, g⟩; rfl)
  exact (L'.congr (fun _ _ => rfl) (fun bs i => by
    simp only [Read.table, ofT, run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])).iff_wf
    (fun _ => by simp [toT, TableSpec.WellFormed, and_assoc])

private theorem rom_law : CodecLaw Write.rom Read.rom ShoutRomSpec.WellFormed 17 := by
  have Lcols := vec_law (vec_law i64_law (by decide)) (by decide)
  have L := str_law.seq (byte_law.seq (Lcols.seq (u16_law.seq (chunks_law.seq u16_law))))
  let toR := fun (x : ShoutRomSpec) =>
    (x.name, x.logEntries, x.valueCols, x.readerTable, x.addrChunks, x.virtualOutId)
  let ofR := fun (p : String × UInt8 × Array (Array Int64) × Nat × Array OneHotChunkSpec × Nat) =>
    ShoutRomSpec.mk p.1 p.2.1 p.2.2.1 p.2.2.2.1 p.2.2.2.2.1 p.2.2.2.2.2
  have L' := L.bij toR ofR (fun x => by cases x; rfl) (fun p _ => by
    rcases p with ⟨a, b, c, d, e, f⟩; rfl)
  exact (L'.congr (fun _ _ => rfl) (fun bs i => by
    simp only [Read.rom, ofR, run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])).iff_wf
    (fun _ => by simp [toR, ShoutRomSpec.WellFormed, and_assoc])

private theorem deltaWire_law :
    CodecLaw Write.deltaWire Read.deltaWire (fun p => p.1 < 2^32) 12 :=
  (u32_law.seq i64_law).congr (fun _ _ => rfl)
    (fun bs i => by simp only [Read.deltaWire, run_bind_get])
  |>.iff_wf (fun _ => by simp)

private theorem mem_law : CodecLaw Write.mem Read.mem TwistMemSpec.WellFormed 17 := by
  have L := str_law.seq (byte_law.seq (u16_law.seq (u16_law.seq
    (chunks_law.seq (vec_law deltaWire_law (by decide))))))
  let toM := fun (x : TwistMemSpec) =>
    (x.name, x.logCells, x.blockWords, x.accessorTable, x.addrChunks, x.deltaWires)
  let ofM := fun (p : String × UInt8 × Nat × Nat × Array OneHotChunkSpec × Array (Wire × Int64)) =>
    TwistMemSpec.mk p.1 p.2.1 p.2.2.1 p.2.2.2.1 p.2.2.2.2.1 p.2.2.2.2.2
  have L' := L.bij toM ofM (fun x => by cases x; rfl) (fun p _ => by
    rcases p with ⟨a, b, c, d, e, f⟩; rfl)
  exact (L'.congr (fun _ _ => rfl) (fun bs i => by
    simp only [Read.mem, ofM, run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])).iff_wf
    (fun _ => by simp [toM, TwistMemSpec.WellFormed])

private theorem port_law : CodecLaw Write.port Read.port Port.WellFormed 10 := by
  have L := u16_law.seq (u32_law.seq u32_law)
  let toP := fun (p : Port) => (p.table, p.row, p.wire)
  let ofP := fun (t : Nat × Nat × Nat) => Port.mk t.1 t.2.1 t.2.2
  have L' := L.bij toP ofP (fun p => by cases p; rfl) (fun t _ => by rcases t with ⟨a, b, c⟩; rfl)
  exact (L'.congr (fun _ _ => rfl) (fun bs i => by
    simp only [Read.port, ofP, run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])).iff_wf
    (fun _ => by simp [toP, Port.WellFormed])

private theorem binding_law : CodecLaw Write.binding Read.binding WireLink.WellFormed 1 := by
  have L0 := port_law.seq (port_law.seq u16_law)
  have L1 := port_law.seq (byte_law.seq u64_law)
  have L2 := u16_law.seq (u16_law.seq (u32_law.seq byte_law))
  have L3 := u16_law.seq (u32_law.seq byte_law)
  have L4 := u16_law.seq (u32_law.seq (u32_law.seq (u32_law.seq (byte_law.seq byte_law))))
  have L6 := u32_law.seq (port_law.seq u16_law)
  have L7 := port_law.seq (port_law.seq (u16_law.seq (u16_law.seq (u32_law.seq u32_law))))
  have L8 := port_law.seq (byte_law.seq (u64_law.seq (u16_law.seq u32_law)))
  refine {
    write_of_wf := fun b hb => by
      cases b with
      | copy a c n =>
        obtain ⟨ch, hs, hc⟩ := tagged_write_of_wf 0 L0 (x := (a, c, n)) hb; exact ⟨ch, by omega, hc⟩
      | pin a n v =>
        obtain ⟨ch, hs, hc⟩ := tagged_write_of_wf 1 L1 (x := (a, n, v)) ⟨hb, trivial, trivial⟩; exact ⟨ch, by omega, hc⟩
      | rom i j w n =>
        obtain ⟨ch, hs, hc⟩ := tagged_write_of_wf 2 L2 (x := (i, j, w, n)) ⟨hb.1, hb.2.1, hb.2.2, trivial⟩; exact ⟨ch, by omega, hc⟩
      | memory i w n =>
        obtain ⟨ch, hs, hc⟩ := tagged_write_of_wf 3 L3 (x := (i, w, n)) ⟨hb.1, hb.2, trivial⟩; exact ⟨ch, by omega, hc⟩
      | product t a c dst m n =>
        obtain ⟨ch, hs, hc⟩ := tagged_write_of_wf 4 L4 (x := (t, a, c, dst, m, n)) ⟨hb.1, hb.2.1, hb.2.2.1, hb.2.2.2, trivial, trivial⟩
        exact ⟨ch, by omega, hc⟩
      | uniformColumns => exact byte_law.write_of_wf 5 trivial
      | virtualRead i dst n =>
        obtain ⟨ch, hs, hc⟩ := tagged_write_of_wf 6 L6 (x := (i, dst, n)) hb; exact ⟨ch, by omega, hc⟩
      | copyStride a c n count da db =>
        obtain ⟨ch, hs, hc⟩ := tagged_write_of_wf 7 L7 (x := (a, c, n, count, da, db)) hb
        exact ⟨ch, by omega, hc⟩
      | pinStride a n v count da =>
        obtain ⟨ch, hs, hc⟩ := tagged_write_of_wf 8 L8 (x := (a, n, v, count, da))
          ⟨hb.1, trivial, trivial, hb.2⟩
        exact ⟨ch, by omega, hc⟩
    wf_of_write := fun b buf out h => by
      cases b with
      | copy a c n => simp only [Write.binding] at h; exact tagged_wf_of_write 0 L0 (x := (a, c, n)) h
      | pin a n v => simp only [Write.binding] at h; exact (tagged_wf_of_write 1 L1 (x := (a, n, v)) h).1
      | rom i j w n =>
        simp only [Write.binding] at h
        have hw := tagged_wf_of_write 2 L2 (x := (i, j, w, n)) h; exact ⟨hw.1, hw.2.1, hw.2.2.1⟩
      | memory i w n =>
        simp only [Write.binding] at h
        have hw := tagged_wf_of_write 3 L3 (x := (i, w, n)) h; exact ⟨hw.1, hw.2.1⟩
      | product t a c dst m n =>
        simp only [Write.binding] at h
        have hw := tagged_wf_of_write 4 L4 (x := (t, a, c, dst, m, n)) h
        exact ⟨hw.1, hw.2.1, hw.2.2.1, hw.2.2.2.1⟩
      | uniformColumns => trivial
      | virtualRead i dst n =>
        simp only [Write.binding] at h; exact tagged_wf_of_write 6 L6 (x := (i, dst, n)) h
      | copyStride a c n count da db =>
        exact tagged_wf_of_write 7 L7 (x := (a, c, n, count, da, db)) h
      | pinStride a n v count da =>
        have hw := tagged_wf_of_write 8 L8 (x := (a, n, v, count, da)) h
        exact ⟨hw.1, hw.2.2.2⟩
    read_write := fun b buf out tail h => by
      cases b with
      | copy a c n =>
        simp only [Write.binding] at h
        exact tagged_read_write 0 L0 (x := (a, c, n)) h _ (fun p => WireLink.copy p.1 p.2.1 p.2.2)
          (fun bs k => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
      | pin a n v =>
        simp only [Write.binding] at h
        exact tagged_read_write 1 L1 (x := (a, n, v)) h _ (fun p => WireLink.pin p.1 p.2.1 p.2.2)
          (fun bs k => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
      | rom i j w n =>
        simp only [Write.binding] at h
        exact tagged_read_write 2 L2 (x := (i, j, w, n)) h _ (fun p => WireLink.rom p.1 p.2.1 p.2.2.1 p.2.2.2)
          (fun bs k => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
      | memory i w n =>
        simp only [Write.binding] at h
        exact tagged_read_write 3 L3 (x := (i, w, n)) h _ (fun p => WireLink.memory p.1 p.2.1 p.2.2)
          (fun bs k => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
      | product t a c dst m n =>
        simp only [Write.binding] at h
        exact tagged_read_write 4 L4 (x := (t, a, c, dst, m, n)) h _ (fun p => WireLink.product p.1 p.2.1 p.2.2.1 p.2.2.2.1 p.2.2.2.2.1 p.2.2.2.2.2)
          (fun bs k => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
      | uniformColumns =>
        simp only [Read.binding, run_bind_get]
        rw [byte_law.read_write 5 buf out tail h, Option.bind_some]; rfl
      | virtualRead i dst n =>
        simp only [Write.binding] at h
        exact tagged_read_write 6 L6 (x := (i, dst, n)) h _ (fun p => WireLink.virtualRead p.1 p.2.1 p.2.2)
          (fun bs k => by simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])
      | copyStride a c n count da db =>
        exact tagged_read_write 7 L7 (x := (a, c, n, count, da, db)) h _
          (fun p => WireLink.copyStride p.1 p.2.1 p.2.2.1 p.2.2.2.1 p.2.2.2.2.1 p.2.2.2.2.2)
          (fun _ _ => rfl)
      | pinStride a n v count da =>
        exact tagged_read_write 8 L8 (x := (a, n, v, count, da)) h _
          (fun p => WireLink.pinStride p.1 p.2.1 p.2.2.1 p.2.2.2.1 p.2.2.2.2)
          (fun _ _ => rfl)
    write_read := fun bs i b j h => by
      simp only [Read.binding, run_bind_get] at h
      cases htag : (Read.byte.run bs).run i with
      | none => rw [htag] at h; cases h
      | some rt =>
        rcases rt with ⟨tag, k0⟩; rw [htag, Option.bind_some] at h; dsimp only at h
        split at h
        · have h' : ((do return WireLink.copy (← Read.port) (← Read.port) (← Read.u16)).run bs).run k0 =
              ((do let p ← (do let a ← Read.port; let c ← (do let b ← Read.port; let n ← Read.u16; return (b, n)); return (a, c))
                   return WireLink.copy p.1 p.2.1 p.2.2).run bs).run k0 := by
            simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
          rw [h', run_bind_get] at h
          cases hp : ((do let a ← Read.port; let c ← (do let b ← Read.port; let n ← Read.u16; return (b, n)); return (a, c)).run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨a, c, n⟩, k1⟩; rw [hp, Option.bind_some] at h
            change some (WireLink.copy a c n, k1) = some (b, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨h1, h2, h3, h4⟩ := tagged_write_read 0 L0 htag hp
            exact ⟨by omega, h2, h3, h4⟩
        · have h' : ((do return WireLink.pin (← Read.port) (← Read.byte) (← Read.le 8).toUInt64).run bs).run k0 =
              ((do let p ← (do let a ← Read.port; let c ← (do let n ← Read.byte; let v ← (do return (← Read.le 8).toUInt64); return (n, v)); return (a, c))
                   return WireLink.pin p.1 p.2.1 p.2.2).run bs).run k0 := by
            simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
          rw [h', run_bind_get] at h
          cases hp : ((do let a ← Read.port; let c ← (do let n ← Read.byte; let v ← (do return (← Read.le 8).toUInt64); return (n, v)); return (a, c)).run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨a, n, v⟩, k1⟩; rw [hp, Option.bind_some] at h
            change some (WireLink.pin a n v, k1) = some (b, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨h1, h2, h3, h4⟩ := tagged_write_read 1 L1 htag hp
            exact ⟨by omega, h2, h3.1, h4⟩
        · have h' : ((do return WireLink.rom (← Read.u16) (← Read.u16) (← Read.u32) (← Read.byte)).run bs).run k0 =
              ((do let p ← (do let a ← Read.u16; let b ← (do let c ← Read.u16; let d ← (do let e ← Read.u32; let f ← Read.byte; return (e, f)); return (c, d)); return (a, b))
                   return WireLink.rom p.1 p.2.1 p.2.2.1 p.2.2.2).run bs).run k0 := by
            simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
          rw [h', run_bind_get] at h
          cases hp : ((do let a ← Read.u16; let b ← (do let c ← Read.u16; let d ← (do let e ← Read.u32; let f ← Read.byte; return (e, f)); return (c, d)); return (a, b)).run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨idx, col, w, n⟩, k1⟩; rw [hp, Option.bind_some] at h
            change some (WireLink.rom idx col w n, k1) = some (b, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨h1, h2, h3, h4⟩ := tagged_write_read 2 L2 htag hp
            exact ⟨by omega, h2, ⟨h3.1, h3.2.1, h3.2.2.1⟩, h4⟩
        · have h' : ((do return WireLink.memory (← Read.u16) (← Read.u32) (← Read.byte)).run bs).run k0 =
              ((do let p ← (do let a ← Read.u16; let c ← (do let w ← Read.u32; let n ← Read.byte; return (w, n)); return (a, c))
                   return WireLink.memory p.1 p.2.1 p.2.2).run bs).run k0 := by
            simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
          rw [h', run_bind_get] at h
          cases hp : ((do let a ← Read.u16; let c ← (do let w ← Read.u32; let n ← Read.byte; return (w, n)); return (a, c)).run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨idx, w, n⟩, k1⟩; rw [hp, Option.bind_some] at h
            change some (WireLink.memory idx w n, k1) = some (b, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨h1, h2, h3, h4⟩ := tagged_write_read 3 L3 htag hp
            exact ⟨by omega, h2, ⟨h3.1, h3.2.1⟩, h4⟩
        · have h' : ((do return WireLink.product (← Read.u16) (← Read.u32) (← Read.u32) (← Read.u32) (← Read.byte) (← Read.byte)).run bs).run k0 =
              ((do let p ← (do let t ← Read.u16; let r1 ← (do let a ← Read.u32; let r2 ← (do let c ← Read.u32; let r3 ← (do let dst ← Read.u32; let r4 ← (do let m ← Read.byte; let n ← Read.byte; return (m, n)); return (dst, r4)); return (c, r3)); return (a, r2)); return (t, r1))
                   return WireLink.product p.1 p.2.1 p.2.2.1 p.2.2.2.1 p.2.2.2.2.1 p.2.2.2.2.2).run bs).run k0 := by
            simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
          rw [h', run_bind_get] at h
          cases hp : ((do let t ← Read.u16; let r1 ← (do let a ← Read.u32; let r2 ← (do let c ← Read.u32; let r3 ← (do let dst ← Read.u32; let r4 ← (do let m ← Read.byte; let n ← Read.byte; return (m, n)); return (dst, r4)); return (c, r3)); return (a, r2)); return (t, r1)).run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨t, a, c, dst, m, n⟩, k1⟩; rw [hp, Option.bind_some] at h
            change some (WireLink.product t a c dst m n, k1) = some (b, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨h1, h2, h3, h4⟩ := tagged_write_read 4 L4 htag hp
            exact ⟨by omega, h2, ⟨h3.1, h3.2.1, h3.2.2.1, h3.2.2.2.1⟩, h4⟩
        · change some (WireLink.uniformColumns, k0) = some (b, j) at h
          simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
          obtain ⟨h1, h2, _, h4⟩ := byte_law.write_read bs i 5 k0 htag
          exact ⟨h1, h2, trivial, h4⟩
        · have h' : ((do return WireLink.virtualRead (← Read.u32) (← Read.port) (← Read.u16)).run bs).run k0 =
              ((do let p ← (do let idx ← Read.u32; let c ← (do let dst ← Read.port; let n ← Read.u16; return (dst, n)); return (idx, c))
                   return WireLink.virtualRead p.1 p.2.1 p.2.2).run bs).run k0 := by
            simp only [run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some]
          rw [h', run_bind_get] at h
          cases hp : ((do let idx ← Read.u32; let c ← (do let dst ← Read.port; let n ← Read.u16; return (dst, n)); return (idx, c)).run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨idx, dst, n⟩, k1⟩; rw [hp, Option.bind_some] at h
            change some (WireLink.virtualRead idx dst n, k1) = some (b, j) at h
            simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
            obtain ⟨h1, h2, h3, h4⟩ := tagged_write_read 6 L6 htag hp
            exact ⟨by omega, h2, h3, h4⟩
        · rw [run_bind_get] at h
          cases hp : (Read.copyRun.run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨a, c, n, count, da, db⟩, k1⟩
            rw [hp, Option.bind_some] at h
            change some (WireLink.copyStride a c n count da db, k1) = some (b, j) at h
            obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
            obtain ⟨lo, hi, wf, hw⟩ := tagged_write_read 7 L7 htag hp
            exact ⟨by omega, hi, wf, hw⟩
        · rw [run_bind_get] at h
          cases hp : (Read.pinRun.run bs).run k0 with
          | none => rw [hp] at h; cases h
          | some rp =>
            rcases rp with ⟨⟨a, n, v, count, da⟩, k1⟩
            rw [hp, Option.bind_some] at h
            change some (WireLink.pinStride a n v count da, k1) = some (b, j) at h
            obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
            obtain ⟨lo, hi, wf, hw⟩ := tagged_write_read 8 L8 htag hp
            exact ⟨by omega, hi, ⟨wf.1, wf.2.2.2⟩, hw⟩
        · cases h
  }

private theorem region_law : CodecLaw Write.region Read.region Region.WellFormed 14 := by
  have Lu := vec_law u32_law (by decide)
  have L := u16_law.seq (chunks_law.seq (Lu.seq Lu))
  let toR := fun (r : Region) => (r.table, r.chunks, r.startWires, r.endWires)
  let ofR := fun (p : Nat × Array OneHotChunkSpec × Array Wire × Array Wire) =>
    Region.mk p.1 p.2.1 p.2.2.1 p.2.2.2
  have L' := L.bij toR ofR (fun r => by cases r; rfl) (fun p _ => by rcases p with ⟨a, b, c, d⟩; rfl)
  exact (L'.congr (fun _ _ => rfl) (fun bs i => by
    simp only [Read.region, ofR, run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])).iff_wf
    (fun _ => by simp [toR, Region.WellFormed, and_assoc])

private theorem vread_law : CodecLaw Write.vread Read.vread VirtualOperandSpec.WellFormed 6 := by
  have L := u16_law.seq (u16_law.seq u16_law)
  let toV := fun (v : VirtualOperandSpec) => (v.sourceTable, v.targetSpace, v.wordOffset)
  let ofV := fun (p : Nat × Nat × Nat) => VirtualOperandSpec.mk p.1 p.2.1 p.2.2
  have L' := L.bij toV ofV (fun v => by cases v; rfl) (fun p _ => by rcases p with ⟨a, b, c⟩; rfl)
  exact (L'.congr (fun _ _ => rfl) (fun bs i => by
    simp only [Read.vread, ofV, run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])).iff_wf
    (fun _ => by simp [toV, VirtualOperandSpec.WellFormed])

private theorem optLinks_law :
    CodecLaw Write.optLinks Read.links (fun o => ∀ hw, o = some hw → hw.WellFormed) 1 := by
  have Lreg := vec_law region_law (by decide)
  have Lvr := vec_law vread_law (by decide)
  have Lbd := vec_law binding_law (by decide)
  refine {
    write_of_wf := fun o ho => by
      cases o with
      | none => exact byte_law.write_of_wf 0 trivial
      | some hw =>
        have hwf := ho hw rfl
        obtain ⟨c1, _, h1⟩ := Lreg.write_of_wf hw.regions hwf.1
        obtain ⟨c2, _, h2⟩ := Lvr.write_of_wf hw.virtualReads hwf.2.1
        by_cases hemp : hw.bindings.isEmpty
        · refine ⟨ByteArray.mk #[1] ++ c1 ++ c2, by rw [ByteArray.size_append, ByteArray.size_append]; change 1 ≤ 1 + c1.size + c2.size; omega, fun buf => ?_⟩
          simp only [Write.optLinks, Write.links, hemp, ↓reduceIte, run_bind_put, run_put_byte,
            Option.bind_some, h1, h2, run_put_pure, ByteArray.append_assoc]
        · have hempf : hw.bindings.isEmpty = false := Bool.eq_false_iff.mpr hemp
          obtain ⟨cb, _, hb⟩ := Lbd.write_of_wf hw.bindings hwf.2.2
          refine ⟨ByteArray.mk #[2] ++ c1 ++ c2 ++ cb, by simp only [ByteArray.size_append]; change 1 ≤ 1 + c1.size + c2.size + cb.size; omega, fun buf => ?_⟩
          simp only [Write.optLinks, Write.links, hempf, Bool.false_eq_true, ↓reduceIte,
            run_bind_put, run_put_byte, Option.bind_some, h1, h2, hb, ByteArray.append_assoc]
    wf_of_write := fun o buf out h => by
      intro hw heq; subst heq
      simp only [Write.optLinks, Write.links, run_bind_put, run_put_byte, Option.bind_some] at h
      cases h1 : (Write.vec Write.region hw.regions).run (buf ++ ByteArray.mk #[if hw.bindings.isEmpty then 1 else 2]) with
      | none => rw [h1] at h; cases h
      | some m1 =>
        rcases m1 with ⟨⟨⟩, m1⟩; rw [h1, Option.bind_some] at h
        cases h2 : (Write.vec Write.vread hw.virtualReads).run m1 with
        | none => rw [h2] at h; cases h
        | some m2 =>
          rcases m2 with ⟨⟨⟩, m2⟩; rw [h2, Option.bind_some] at h
          refine ⟨Lreg.wf_of_write _ _ m1 h1, Lvr.wf_of_write _ m1 m2 h2, ?_⟩
          by_cases hemp : hw.bindings.isEmpty
          · have hsz : hw.bindings.size = 0 := by simpa [Array.isEmpty] using hemp
            have hlist : hw.bindings.toList = [] := by
              cases hl : hw.bindings.toList with
              | nil => rfl
              | cons _ _ =>
                have : hw.bindings.toList.length = hw.bindings.size := Array.length_toList
                rw [hl, hsz] at this; cases this
            exact ⟨by omega, fun b hb => by rw [hlist] at hb; cases hb⟩
          · have hempf : hw.bindings.isEmpty = false := Bool.eq_false_iff.mpr hemp
            simp only [hempf, Bool.false_eq_true, ↓reduceIte] at h
            exact Lbd.wf_of_write _ m2 out h
    read_write := fun o buf out tail h => by
      cases o with
      | none =>
        simp only [Read.links, run_bind_get]
        rw [byte_law.read_write 0 buf out tail h, Option.bind_some]; rfl
      | some hw =>
        simp only [Write.optLinks, Write.links, run_bind_put] at h
        by_cases hemp : hw.bindings.isEmpty
        · simp only [hemp, ↓reduceIte] at h
          have hbind_eq : hw.bindings = #[] := by
            apply Array.ext'
            cases hl : hw.bindings.toList with
            | nil => rfl
            | cons _ _ =>
              have hsz : hw.bindings.size = 0 := by simpa [Array.isEmpty] using hemp
              have : hw.bindings.toList.length = hw.bindings.size := Array.length_toList
              rw [hl, hsz] at this; cases this
          have ht : (Write.byte 1).run buf = some ((), buf ++ ByteArray.mk #[1]) := run_put_byte 1 buf
          rw [ht, Option.bind_some] at h
          cases h1 : (Write.vec Write.region hw.regions).run (buf ++ ByteArray.mk #[1]) with
          | none => rw [h1] at h; cases h
          | some m1 =>
            rcases m1 with ⟨⟨⟩, m1⟩; rw [h1, Option.bind_some] at h
            cases h2 : (Write.vec Write.vread hw.virtualReads).run m1 with
            | none => rw [h2] at h; cases h
            | some m2 =>
              rcases m2 with ⟨⟨⟩, m2⟩; rw [h2, Option.bind_some] at h
              change some ((), m2) = some ((), out) at h
              simp only [Option.some.injEq, Prod.mk.injEq, true_and] at h; subst h
              obtain ⟨c1, _, hm1, _⟩ := put_run_det Lreg h1
              obtain ⟨c2, _, hm2, _⟩ := put_run_det Lvr h2
              simp only [Read.links]
              rw [step_rw byte_law ht ⟨c1 ++ c2, by rw [hm2, hm1, ByteArray.append_assoc]⟩]
              simp only [show ((1 : UInt8) == 0) = false from rfl, Bool.false_eq_true, ↓reduceIte]
              rw [run_bind_get, run_get_guard]
              simp only [show ((1 : UInt8) == 1 || (1 : UInt8) == 2) = true from rfl, ↓reduceIte,
                Option.bind_some]
              rw [step_rw Lreg h1 ⟨c2, hm2⟩,
                step_rw Lvr h2 ⟨ByteArray.empty, ByteArray.append_empty.symm⟩]
              simp only [show ((1 : UInt8) == 2) = false from rfl, Bool.false_eq_true, ↓reduceIte]
              rw [run_bind_get, run_get_pure, Option.bind_some, run_bind_get, run_get_guard]
              simp only [show ((1 : UInt8) == 1 || !(#[] : Array WireLink).isEmpty) = true from rfl,
                ↓reduceIte, Option.bind_some, run_get_pure]
              cases hw; simp at hbind_eq; subst hbind_eq; rfl
        · have hempf : hw.bindings.isEmpty = false := Bool.eq_false_iff.mpr hemp
          simp only [hempf, Bool.false_eq_true, ↓reduceIte] at h
          have ht : (Write.byte 2).run buf = some ((), buf ++ ByteArray.mk #[2]) := run_put_byte 2 buf
          rw [ht, Option.bind_some] at h
          cases h1 : (Write.vec Write.region hw.regions).run (buf ++ ByteArray.mk #[2]) with
          | none => rw [h1] at h; cases h
          | some m1 =>
            rcases m1 with ⟨⟨⟩, m1⟩; rw [h1, Option.bind_some] at h
            cases h2 : (Write.vec Write.vread hw.virtualReads).run m1 with
            | none => rw [h2] at h; cases h
            | some m2 =>
              rcases m2 with ⟨⟨⟩, m2⟩; rw [h2, Option.bind_some] at h
              obtain ⟨c1, _, hm1, _⟩ := put_run_det Lreg h1
              obtain ⟨c2, _, hm2, _⟩ := put_run_det Lvr h2
              obtain ⟨cb, _, hmb, _⟩ := put_run_det Lbd h
              have hne : (!hw.bindings.isEmpty) = true := by rw [hempf]; rfl
              simp only [Read.links]
              rw [step_rw byte_law ht ⟨c1 ++ c2 ++ cb, by rw [hmb, hm2, hm1]; simp only [ByteArray.append_assoc]⟩]
              simp only [show ((2 : UInt8) == 0) = false from rfl, Bool.false_eq_true, ↓reduceIte]
              rw [run_bind_get, run_get_guard]
              simp only [show ((2 : UInt8) == 1 || (2 : UInt8) == 2) = true from rfl, ↓reduceIte,
                Option.bind_some]
              rw [step_rw Lreg h1 ⟨c2 ++ cb, by rw [hmb, hm2, ByteArray.append_assoc]⟩,
                step_rw Lvr h2 ⟨cb, hmb⟩]
              simp only [show ((2 : UInt8) == 2) = true from rfl, ↓reduceIte]
              rw [step_rw Lbd h ⟨ByteArray.empty, ByteArray.append_empty.symm⟩,
                run_bind_get, run_get_guard]
              simp only [show ((2 : UInt8) == 1) = false from rfl, hne, Bool.false_or, ↓reduceIte,
                Option.bind_some, run_get_pure]
    write_read := fun bs i o j h => by
      simp only [Read.links, run_bind_get] at h
      cases htag : (Read.byte.run bs).run i with
      | none => rw [htag] at h; cases h
      | some rt =>
        rcases rt with ⟨tag, k0⟩; rw [htag, Option.bind_some] at h
        obtain ⟨hi0, hk0, _, hputTag⟩ := byte_law.write_read bs i tag k0 htag
        by_cases h0 : tag = 0
        · subst h0
          simp only [beq_self_eq_true, ↓reduceIte] at h
          change some (none, k0) = some (o, j) at h
          simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
          exact ⟨hi0, hk0, (fun _ he => nomatch he), hputTag⟩
        · have h0b : (tag == 0) = false := beq_false_of_ne h0
          simp only [h0b, Bool.false_eq_true, ↓reduceIte, run_bind_get, run_get_guard] at h
          split at h
          · rename_i h12
            rw [Option.bind_some] at h
            cases hr : ((Read.vec Read.region).run bs).run k0 with
            | none => rw [hr] at h; cases h
            | some rr =>
              rcases rr with ⟨regs, k1⟩; rw [hr, Option.bind_some] at h
              cases hv : ((Read.vec Read.vread).run bs).run k1 with
              | none => rw [hv] at h; cases h
              | some rv =>
                rcases rv with ⟨vrs, k2⟩; rw [hv, Option.bind_some] at h
                obtain ⟨h1lo, _, hwr, hpr⟩ := Lreg.write_read bs k0 regs k1 hr
                obtain ⟨h2lo, h2hi, hwv, hpv⟩ := Lvr.write_read bs k1 vrs k2 hv
                by_cases ht1 : tag = 1
                · subst ht1
                  simp only [show ((1 : UInt8) == 2) = false from rfl, Bool.false_eq_true,
                    ↓reduceIte, run_bind_get, run_get_pure, Option.bind_some, run_get_guard,
                    show ((1 : UInt8) == 1 || !(#[] : Array WireLink).isEmpty) = true from rfl] at h
                  change some (some ⟨regs, vrs, #[]⟩, k2) = some (o, j) at h
                  simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
                  refine ⟨by omega, h2hi, fun hw he => ?_, fun buf => ?_⟩
                  · simp only [Option.some.injEq] at he; subst he
                    exact ⟨hwr, hwv, ⟨by simp, fun _ hb => nomatch hb⟩⟩
                  · simp only [Write.optLinks, Write.links, Array.isEmpty_empty, ↓reduceIte,
                      run_bind_put]
                    rw [hputTag buf, Option.bind_some, hpr, Option.bind_some, hpv,
                      Option.bind_some, run_put_pure, ByteArray.append_assoc, ByteArray.append_assoc,
                      ba_extract_append_extract bs k0 k1 k2 (by omega) (by omega) h2hi,
                      ba_extract_append_extract bs i k0 k2 (by omega) (by omega) h2hi]
                · have ht2 : tag = 2 := by
                    simp only [Bool.or_eq_true, beq_iff_eq] at h12
                    exact h12.resolve_left ht1
                  subst ht2
                  simp only [beq_self_eq_true, ↓reduceIte, run_bind_get] at h
                  cases hb : ((Read.vec Read.binding).run bs).run k2 with
                  | none => rw [hb] at h; cases h
                  | some rb =>
                    rcases rb with ⟨edges, k3⟩; rw [hb, Option.bind_some, run_get_guard] at h
                    split at h
                    · rename_i hne
                      rw [Option.bind_some] at h
                      change some (some ⟨regs, vrs, edges⟩, k3) = some (o, j) at h
                      simp only [Option.some.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
                      obtain ⟨h3lo, h3hi, hwb, hpb⟩ := Lbd.write_read bs k2 edges k3 hb
                      have hemp_f : edges.isEmpty = false := by
                        simp only [show ((2 : UInt8) == 1) = false from rfl, Bool.false_or] at hne
                        cases hc : edges.isEmpty <;> simp_all
                      refine ⟨by omega, h3hi, fun hw he => ?_, fun buf => ?_⟩
                      · simp only [Option.some.injEq] at he; subst he
                        exact ⟨hwr, hwv, hwb⟩
                      · simp only [Write.optLinks, Write.links, hemp_f, Bool.false_eq_true,
                          ↓reduceIte, run_bind_put]
                        rw [hputTag buf, Option.bind_some, hpr, Option.bind_some,
                          hpv, Option.bind_some, hpb,
                          ByteArray.append_assoc, ByteArray.append_assoc, ByteArray.append_assoc,
                          ba_extract_append_extract bs k1 k2 k3 (by omega) (by omega) h3hi,
                          ba_extract_append_extract bs k0 k1 k3 (by omega) (by omega) h3hi,
                          ba_extract_append_extract bs i k0 k3 (by omega) (by omega) h3hi]
                    · cases h
          · cases h
  }

private theorem bundleBody_law :
    CodecLaw Write.bundle Read.bundleBody SrelBundle.WellFormed 17 := by
  have L := str_law.seq ((vec_law table_law (by decide)).seq
    ((vec_law rom_law (by decide)).seq ((vec_law mem_law (by decide)).seq optLinks_law)))
  let toB := fun (s : SrelBundle) => (s.name, s.tables, s.shoutRoms, s.twistMemories, s.hotwire)
  let ofB := fun (p : String × Array TableSpec × Array ShoutRomSpec ×
      Array TwistMemSpec × Option HotwireLinkSpec) =>
    SrelBundle.mk p.1 p.2.1 p.2.2.1 p.2.2.2.1 p.2.2.2.2
  have L' := L.bij toB ofB (fun s => by cases s; rfl) (fun p _ => by
    rcases p with ⟨a, b, c, d, e⟩; rfl)
  exact (L'.congr (fun _ _ => rfl) (fun bs i => by
    simp only [Read.bundleBody, ofB, run_bind_get, run_get_pure, Option.bind_assoc, Option.bind_some])).iff_wf
    (fun _ => by simp [toB, SrelBundle.WellFormed, and_assoc])

end CodecProofs

/-- `encodeSrel s` succeeds if and only if `s` satisfies all wire well-formedness bounds. -/
theorem encodeSrel_isSome_iff (s : SrelBundle) :
    (encodeSrel s).isSome ↔ s.WellFormed := by
  unfold encodeSrel
  constructor
  · intro h
    cases he : (Write.bundle s).run magic with
    | none => rw [he] at h; cases h
    | some p => exact bundleBody_law.wf_of_write s magic p.2 (by rcases p with ⟨⟨⟩, out⟩; exact he)
  · intro hwf
    obtain ⟨c, _, hc⟩ := bundleBody_law.write_of_wf s hwf
    rw [hc magic]; rfl

/-- Unconditional codec roundtrip: any byte stream emitted by `encodeSrel` decodes back to `s`. -/
theorem encodeSrel_roundtrip {s : SrelBundle} {bs : ByteArray}
    (h : encodeSrel s = some bs) :
    decodeSrel bs = some s := by
  unfold encodeSrel at h
  cases he : (Write.bundle s).run magic with
  | none => rw [he] at h; cases h
  | some p =>
    rcases p with ⟨⟨⟩, out⟩
    rw [he] at h
    simp only [Option.map_some, Option.some.injEq] at h; subst h
    obtain ⟨chunk, _, hout, _⟩ := put_run_det bundleBody_law he
    have h8 : 0 + 8 ≤ out.size := by
      rw [hout, ByteArray.size_append]; change 0 + 8 ≤ 8 + chunk.size; omega
    have hmag : out.extract 0 8 = magic := by
      have := ba_extract_append_exact ByteArray.empty magic chunk
      rw [ByteArray.empty_append] at this
      simpa [hout, show magic.size = 8 from rfl] using this
    have hbody := bundleBody_law.read_write s magic out ByteArray.empty he
    rw [ByteArray.append_empty] at hbody
    have hread : (Read.bundle.run out).run 0 = some (s, out.size) := by
      simp only [Read.bundle, run_bind_get, run_get_take, h8, ↓reduceIte, Option.bind_some,
        Nat.zero_add, hmag, run_get_guard, beq_self_eq_true]
      rw [show (8 : Nat) = magic.size from rfl, hbody]
    unfold decodeSrel
    rw [hread]
    simp [guard, bind, pure]

/-- Unconditional roundtrip on well-formed `.srel` bundles (`decodeSrel` left-inverts `encodeSrel`). -/
theorem decodeSrel_encodeSrel {s : SrelBundle} (hwf : s.WellFormed) :
    (encodeSrel s).bind decodeSrel = some s := by
  obtain ⟨c, _, hc⟩ := bundleBody_law.write_of_wf s hwf
  have he : encodeSrel s = some (magic ++ c) := by unfold encodeSrel; rw [hc magic]; rfl
  rw [he, Option.bind_some]
  exact encodeSrel_roundtrip he

/-- Explicit existential form of unconditional roundtrip on well-formed bundles. -/
theorem decodeSrel_encodeSrel_wf {s : SrelBundle} (hwf : s.WellFormed) :
    ∃ bs, encodeSrel s = some bs ∧ decodeSrel bs = some s := by
  obtain ⟨c, _, hc⟩ := bundleBody_law.write_of_wf s hwf
  have he : encodeSrel s = some (magic ++ c) := by unfold encodeSrel; rw [hc magic]; rfl
  exact ⟨magic ++ c, he, encodeSrel_roundtrip he⟩

/-- Canonicality: every byte stream accepted by `decodeSrel` re-encodes to the exact same bytes
    and denotes a well-formed `SrelBundle`. -/
theorem encodeSrel_decodeSrel {bs : ByteArray} {s : SrelBundle}
    (h : decodeSrel bs = some s) :
    encodeSrel s = some bs ∧ s.WellFormed := by
  unfold decodeSrel at h
  cases hrb : (Read.bundle.run bs).run 0 with
  | none => rw [hrb] at h; cases h
  | some p =>
    rcases p with ⟨s', n⟩
    rw [hrb] at h
    have hnsz : n = bs.size ∧ s' = s := by
      by_cases hn : n = bs.size
      · simp [guard, hn, bind, pure] at h
        exact ⟨hn, h⟩
      · simp [guard, hn, bind, failure] at h
    rcases hnsz with ⟨rfl, rfl⟩
    simp only [Read.bundle, run_bind_get, run_get_take] at hrb
    split at hrb
    · rename_i h8
      rw [Option.bind_some, Nat.zero_add, run_get_guard] at hrb
      split at hrb
      · rename_i hmag
        rw [Option.bind_some] at hrb
        have hmageq : bs.extract 0 8 = magic := beq_iff_eq.mp hmag
        obtain ⟨_, _, hwf, hput⟩ := bundleBody_law.write_read bs 8 s' bs.size hrb
        refine ⟨?_, hwf⟩
        unfold encodeSrel
        rw [hput magic, ← hmageq,
          ba_extract_append_extract bs 0 8 bs.size (by decide) (by omega) (Nat.le_refl _),
          ba_extract_full bs]
        rfl
      · cases hrb
    · cases hrb

/-- Canonicality implies injectivity of `decodeSrel`: no two distinct byte arrays decode to the
    same `SrelBundle`. -/
theorem decodeSrel_inj {b₁ b₂ : ByteArray} {s : SrelBundle}
    (h₁ : decodeSrel b₁ = some s) (h₂ : decodeSrel b₂ = some s) :
    b₁ = b₂ := by
  have e₁ := (encodeSrel_decodeSrel h₁).1
  have e₂ := (encodeSrel_decodeSrel h₂).1
  exact Option.some.inj (e₁.symm.trans e₂)

/-- Roundtrip implies injectivity of `encodeSrel`. -/
theorem encodeSrel_inj {s₁ s₂ : SrelBundle} {bs : ByteArray}
    (h₁ : encodeSrel s₁ = some bs) (h₂ : encodeSrel s₂ = some bs) :
    s₁ = s₂ := by
  have d₁ := encodeSrel_roundtrip h₁
  have d₂ := encodeSrel_roundtrip h₂
  exact Option.some.inj (d₁.symm.trans d₂)

/-- Verified encoder (no runtime re-decode guard; roundtrip is proved unconditionally by
    `encodeSrel_roundtrip`). -/
def checkedEncode (s : SrelBundle) : Option ByteArray :=
  encodeSrel s

theorem checkedEncode_roundtrip {s : SrelBundle} {bs : ByteArray}
    (h : checkedEncode s = some bs) :
    encodeSrel s = some bs ∧ decodeSrel bs = some s :=
  ⟨h, encodeSrel_roundtrip h⟩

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

/-- The shared SHA, BLAKE3 and VM full adder, with the constant-zero plane. -/
theorem skip_full (a b c : Bool) :
    let (s, co) := skip majority (fun p q r => p ^^ q ^^ r) (fullInputs a b c false)
    s.toNat + 2 * co.toNat = a.toNat + b.toNat + c.toNat := by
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

def BitSliceOp.inputs : BitSliceOp → List Wire
  | .hint .. => []
  | .and _ a b | .xor _ a b => [a,b]
  | .not _ a => [a]
  | .maj3 _ a b c => [a,b,c]
  | .skipAdd _ _ v => v.toArray.toList
  | .popCount _ v => v.toList

def BitSliceOp.outputs : BitSliceOp → List Wire
  | .hint d _ | .and d .. | .xor d .. | .not d _ | .maj3 d .. => [d]
  | .skipAdd lo hi _ => [lo,hi]
  | .popCount d v => (List.range (popcountWidth v.size)).map (d + ·)

private def checkOpInputs (ready : Array Bool) : List Wire → Bool
  | [] => true
  | i :: is => (ready[i]? == some true) && checkOpInputs ready is

private def checkOpOutputs (numWires publicTies : Nat) (scratch : Array Bool) :
    List Wire → Array Bool → Option (Array Bool)
  | [], ready => some ready
  | d :: ds, ready =>
    if d < 2 + publicTies || d ≥ numWires || (ready[d]! && !scratch[d]!) then none
    else checkOpOutputs numWires publicTies scratch ds (ready.set! d true)

private def opPrecheck (numHints : Nat) (ready : Array Bool) (op : BitSliceOp) : Bool :=
  let hintOk := match op with | .hint _ i => i < numHints | _ => true
  let popOk := match op with | .popCount _ v => !v.isEmpty && v.size ≤ 31 | _ => true
  let skipOk := match op with | .skipAdd lo hi _ => lo != hi | _ => true
  hintOk && popOk && skipOk && checkOpInputs ready op.inputs

private def checkOpList (numWires publicTies numHints : Nat) (scratch : Array Bool) :
    List BitSliceOp → Array Bool → Option (Array Bool)
  | [], ready => some ready
  | op :: ops, ready =>
    if !opPrecheck numHints ready op then none
    else
      match checkOpOutputs numWires publicTies scratch op.outputs ready with
      | none => none
      | some ready' => checkOpList numWires publicTies numHints scratch ops ready'

private def initReadyAux : Nat → Array Bool → Array Bool
  | 0, r => r
  | n + 1, r => initReadyAux n (r.set! n true)

private def collectScratchAux (t : TableSpec) (limit k : Nat) (scratch : Array Bool) :
    Option (Array Bool) :=
  if k < limit then
    match t.forwardSchedule[t.forwardSchedule.size - 1 - k]?,
          t.constraints[t.constraints.size - 1 - k]? with
    | some (.xor d 0 0), some ⟨terms, .linear⟩ =>
      if terms != #[(d, 1)] then some scratch
      else if d ≥ t.numWires then none
      else collectScratchAux t limit (k + 1) (scratch.set! d true)
    | _, _ => some scratch
  else some scratch
termination_by limit - k

/-- Runtime schedule validation on tables within the B4 layout. Rust permits
    reusing any private plane and leaves untouched planes at zero. -/
def checkRuntimeSchedule (t : TableSpec) : Bool :=
  if t.numWires < 2 + t.publicTies || t.numWires > 524288 then false
  else
    let ready := initReadyAux (2 + t.publicTies) (Array.replicate t.numWires false)
    (checkOpList t.numWires t.publicTies t.numHints (Array.replicate t.numWires true)
      t.forwardSchedule.toList ready).isSome

/-- The emitter additionally requires every plane to be initialized.
    A reused plane must have a final XOR-zero and a matching linear
    zero pin. All other wires are single-assignment. The two outputs
    of SkipAdd are simultaneous, even when they reuse input planes. -/
def checkSchedule (t : TableSpec) : Bool :=
  if t.numWires < 2 + t.publicTies || t.numWires > 524288 then false
  else
    let ready := initReadyAux (2 + t.publicTies) (Array.replicate t.numWires false)
    let limit := min t.constraints.size t.forwardSchedule.size
    match collectScratchAux t limit 0 (Array.replicate t.numWires false) with
    | none => false
    | some scratch =>
      match checkOpList t.numWires t.publicTies t.numHints scratch t.forwardSchedule.toList ready with
      | none => false
      | some ready' => ready'.all id

private def writeBits (d : Wire) : Nat → List Bool → Array Bool → Array Bool
  | _, [], w => w
  | j, b :: bs, w => writeBits d (j + 1) bs (w.set! (d + j) b)

def execOp (hints : Array Bool) (w : Array Bool) : BitSliceOp → Array Bool
  | .hint d i => w.set! d hints[i]!
  | .and d a b => w.set! d (w[a]! && w[b]!)
  | .xor d a b => w.set! d (w[a]! ^^ w[b]!)
  | .not d a => w.set! d (!w[a]!)
  | .maj3 d a b c => w.set! d (majority w[a]! w[b]! w[c]!)
  | .popCount d v =>
    writeBits d 0 (popcountForward (v.toList.map fun i => w[i]!)) w
  | .skipAdd lo hi v =>
    let (x, y) := skip majority (fun a b c => a ^^ b ^^ c) (v.map fun i => w[i]!)
    (w.set! lo x).set! hi y

private def execOps (hints : Array Bool) : List BitSliceOp → Array Bool → Array Bool
  | [], w => w
  | op :: ops, w => execOps hints ops (execOp hints w op)

private def setPubAux (pub : Array Bool) : Nat → Array Bool → Array Bool
  | 0, w => w
  | n + 1, w => setPubAux pub n (w.set! (2 + n) pub[n]!)

private def runForwardWith (validate : TableSpec → Bool) (t : TableSpec)
    (pub hints : Array Bool) : Option (Array Bool) := do
  guard (pub.size == t.publicTies && hints.size == t.numHints && validate t)
  let w0 := (Array.replicate t.numWires false).set! 1 true
  let w1 := setPubAux pub pub.size w0
  return execOps hints t.forwardSchedule.toList w1

/-- Forward execution with the emitter's initialization and scratch checks. -/
def runForward := runForwardWith checkSchedule

/-- Forward execution with the private-plane reuse allowed by the Rust evaluator. -/
def runRuntimeForward := runForwardWith checkRuntimeSchedule

private def countRange (w : Array Bool) (base : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => countRange w base n + w[base + n]!.toNat

private def countRangeAux (w : Array Bool) (base : Nat) : Nat → Nat → Nat
  | 0, acc => acc
  | n + 1, acc => countRangeAux w base n (w[base + n]!.toNat + acc)

private theorem countRangeAux_spec (w : Array Bool) (base n acc : Nat) :
    countRangeAux w base n acc = countRange w base n + acc := by
  induction n generalizing acc with
  | zero => simp [countRangeAux, countRange]
  | succ n ih => rw [countRangeAux, ih, countRange, Nat.add_assoc]

def checkChunk (w : Array Bool) (c : OneHotChunkSpec) : Bool :=
  if c.logWidth > 29 then false
  else
    let len := 2 ^ c.logWidth.toNat
    if c.baseWire + len > w.size then false
    else countRangeAux w c.baseWire len 0 == 1

private def evalTermsAux (w : Array Bool) (weighted : Bool) :
    List (Wire × Int8) → Int → Option Int
  | [], acc => some acc
  | (id, k) :: rest, acc =>
    let i := if weighted then id % 2^24 else id
    let shift := if weighted then id >>> 24 else 0
    if shift ≤ Weighted.MAX_SHIFT then
      match w[i]? with
      | none => none
      | some b =>
        evalTermsAux w weighted rest (if b then acc + k.toInt * 2^shift else acc)
    else none

/-- Reject missing references even for terms with a zero coefficient. -/
def evalTerms (w : Array Bool) (xs : Array (Wire × Int8)) (weighted := false) : Option Int :=
  evalTermsAux w weighted xs.toList 0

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

/-- `TableSpec::checked_row` for tables in the B4 layout. -/
def checkedRow (t : TableSpec) (pub hints : Array Bool) : Option (Array Bool) :=
  match runRuntimeForward t pub hints with
  | none => none
  | some w =>
    if t.onehotChunks.all (checkChunk w) && t.constraints.all (checkRow w) then some w else none

/-! ## Semantic Integer Characterization of Rows, One-Hot Chunks, and Forward Execution -/

/-- Wire reference & shift bounds for a list of `(wire_or_packed, coeff)` terms. -/
def TermsInBounds (w : Array Bool) (xs : List (Wire × Int8)) (weighted : Bool) : Prop :=
  ∀ t ∈ xs,
    let i := if weighted then t.1 % 2^24 else t.1
    let shift := if weighted then t.1 >>> 24 else 0
    shift ≤ Weighted.MAX_SHIFT ∧ i < w.size

/-- Exact integer linear form `∑_{(id, k) ∈ xs} k * 2^shift * w[i]`. -/
def evalTermsInt (w : Array Bool) (xs : List (Wire × Int8)) (weighted : Bool) : Int :=
  match xs with
  | [] => 0
  | (id, k) :: rest =>
    let i := if weighted then id % 2^24 else id
    let shift := if weighted then id >>> 24 else 0
    (if w[i]! then k.toInt * (2 : Int)^shift else 0) + evalTermsInt w rest weighted

private theorem evalTermsAux_iff (w : Array Bool) (weighted : Bool) :
    ∀ (xs : List (Wire × Int8)) (acc z : Int),
      evalTermsAux w weighted xs acc = some z ↔
        TermsInBounds w xs weighted ∧ z = acc + evalTermsInt w xs weighted
  | [], acc, z => by
    simp only [evalTermsAux, TermsInBounds, evalTermsInt, List.not_mem_nil, false_implies,
      implies_true, true_and, Int.add_zero, Option.some.injEq, eq_comm]
  | (id, k) :: rest, acc, z => by
    simp only [evalTermsAux, evalTermsInt]
    by_cases hsh : (if weighted then id >>> 24 else 0) ≤ Weighted.MAX_SHIFT
    · simp only [hsh, ↓reduceIte]
      by_cases hi : (if weighted then id % 2^24 else id) < w.size
      · have hget : w[if weighted then id % 2^24 else id]? =
            some w[if weighted then id % 2^24 else id] := getElem?_pos w _ hi
        have hbang : w[if weighted then id % 2^24 else id]! =
            w[if weighted then id % 2^24 else id] := getElem!_pos w _ hi
        rw [hget, hbang, evalTermsAux_iff w weighted rest]
        constructor
        · rintro ⟨hrest, hz⟩
          refine ⟨fun t ht => ?_, ?_⟩
          · rcases List.mem_cons.mp ht with rfl | hm
            · exact ⟨hsh, hi⟩
            · exact hrest t hm
          · cases hb : w[if weighted then id % 2^24 else id] <;> simp [hb] at hz ⊢ <;> omega
        · rintro ⟨hall, hz⟩
          refine ⟨fun t ht => hall t (List.Mem.tail _ ht), ?_⟩
          cases hb : w[if weighted then id % 2^24 else id] <;> simp [hb] at hz ⊢ <;> omega
      · rw [getElem?_neg w _ hi]
        simp only [reduceCtorEq, false_iff, not_and]
        intro hall _
        exact hi (hall (id, k) (List.Mem.head _)).2
    · simp only [hsh, ↓reduceIte, reduceCtorEq, false_iff, not_and]
      intro hall _
      exact hsh (hall (id, k) (List.Mem.head _)).1

theorem evalTerms_eq_some_iff (w : Array Bool) (xs : Array (Wire × Int8)) (weighted : Bool)
    (z : Int) :
    evalTerms w xs weighted = some z ↔
      TermsInBounds w xs.toList weighted ∧ z = evalTermsInt w xs.toList weighted := by
  unfold evalTerms
  rw [evalTermsAux_iff w weighted xs.toList 0 z, Int.zero_add]

/-- Exact one-hot predicate for a `OneHotChunkSpec` inside a Boolean wire vector `w`. -/
def OneHotAt (w : Array Bool) (c : OneHotChunkSpec) : Prop :=
  c.logWidth ≤ 29 ∧
  c.baseWire + 2 ^ c.logWidth.toNat ≤ w.size ∧
  ∃ v, v < 2 ^ c.logWidth.toNat ∧ w[c.baseWire + v]! = true ∧
    ∀ j, j < 2 ^ c.logWidth.toNat → j ≠ v → w[c.baseWire + j]! = false

private theorem countRange_eq_zero_iff (w : Array Bool) (base : Nat) :
    ∀ n : Nat, countRange w base n = 0 ↔ ∀ j, j < n → w[base + j]! = false
  | 0 => by simp [countRange]
  | n + 1 => by
    simp only [countRange]
    have ih := countRange_eq_zero_iff w base n
    constructor
    · intro h j hj
      have h0 : countRange w base n = 0 := by omega
      have hn : w[base + n]!.toNat = 0 := by omega
      by_cases hjn : j = n
      · subst hjn; cases hb : w[base + j]! <;> simp_all
      · exact ih.mp h0 j (by omega)
    · intro hall
      have h0 := ih.mpr (fun j hj => hall j (by omega))
      have hn := hall n (Nat.lt_succ_self n)
      rw [h0, hn]; rfl

private theorem countRange_eq_one_iff (w : Array Bool) (base : Nat) :
    ∀ n : Nat, countRange w base n = 1 ↔
      ∃ v, v < n ∧ w[base + v]! = true ∧ ∀ j, j < n → j ≠ v → w[base + j]! = false
  | 0 => by simp [countRange]
  | n + 1 => by
    simp only [countRange]
    have ih0 := countRange_eq_zero_iff w base n
    have ih1 := countRange_eq_one_iff w base n
    cases hb : w[base + n]! with
    | false =>
      simp only [Bool.toNat_false, Nat.add_zero]
      rw [ih1]
      constructor
      · rintro ⟨v, hv, hvt, hrest⟩
        refine ⟨v, by omega, hvt, fun j hj hne => ?_⟩
        by_cases hjn : j = n
        · subst hjn; exact hb
        · exact hrest j (by omega) hne
      · rintro ⟨v, hv, hvt, hrest⟩
        have hvn : v ≠ n := fun h => by subst h; rw [hb] at hvt; cases hvt
        exact ⟨v, by omega, hvt, fun j hj hne => hrest j (by omega) hne⟩
    | true =>
      simp only [Bool.toNat_true]
      constructor
      · intro h
        have h0 : countRange w base n = 0 := by omega
        exact ⟨n, Nat.lt_succ_self n, hb, fun j hj _ => ih0.mp h0 j (by omega)⟩
      · rintro ⟨v, hv, hvt, hrest⟩
        have hvn : v = n := by
          by_cases heq : v = n
          · exact heq
          · have := hrest n (Nat.lt_succ_self n) (Ne.symm heq)
            rw [hb] at this; cases this
        subst hvn
        have h0 := ih0.mpr (fun j hj => hrest j (by omega) (by omega))
        omega

theorem checkChunk_iff_oneHot (w : Array Bool) (c : OneHotChunkSpec) :
    checkChunk w c = true ↔ OneHotAt w c := by
  unfold checkChunk OneHotAt
  by_cases hlw : c.logWidth > 29
  · have hnotle : ¬ c.logWidth ≤ 29 := by
      rw [UInt8.le_iff_toNat_le]
      have : (29 : UInt8).toNat < c.logWidth.toNat := UInt8.lt_iff_toNat_lt.mp hlw
      omega
    simp only [hlw, ↓reduceIte, Bool.false_eq_true, false_iff, not_and]
    intro hle; exact absurd hle hnotle
  · have hle : c.logWidth ≤ 29 := by
      rw [UInt8.le_iff_toNat_le]
      have : ¬ (29 : UInt8).toNat < c.logWidth.toNat := fun h => hlw (UInt8.lt_iff_toNat_lt.mpr h)
      omega
    simp only [hlw, ↓reduceIte]
    by_cases hsz : c.baseWire + 2 ^ c.logWidth.toNat > w.size
    · simp only [hsz, ↓reduceIte, Bool.false_eq_true, false_iff, not_and]
      intro _ hle2; exact absurd hle2 (Nat.not_le.mpr hsz)
    · have hszle : c.baseWire + 2 ^ c.logWidth.toNat ≤ w.size := Nat.le_of_not_lt hsz
      simp only [hsz, ↓reduceIte, beq_iff_eq, hle, hszle, true_and]
      rw [countRangeAux_spec, Nat.add_zero]
      exact countRange_eq_one_iff w c.baseWire (2 ^ c.logWidth.toNat)

/-- Semantic integer matrix satisfaction for ALL FIVE `.srel` row kinds over `ℤ`. -/
def RowSatisfied (w : Array Bool) (r : SparseRow) : Prop :=
  TermsInBounds w r.terms.toList (r.kind == .weighted) ∧
  let z := evalTermsInt w r.terms.toList (r.kind == .weighted)
  match r.kind with
  | .linear => z = 0
  | .weighted => z = 0
  | .affineBit => z = 0 ∨ z = 1
  | .product a b => a < w.size ∧ b < w.size ∧ z = (w[a]!.toNat : Int) * (w[b]!.toNat : Int)
  | .bilinearProduct lhs rhs =>
    TermsInBounds w lhs.toList false ∧ TermsInBounds w rhs.toList false ∧
    let u := evalTermsInt w lhs.toList false
    let v := evalTermsInt w rhs.toList false
    (u = 0 ∨ u = 1) ∧ (v = 0 ∨ v = 1) ∧ z = u * v

/-- Executable `checkRow` is equivalent to semantic `RowSatisfied` over `ℤ` for all five row kinds. -/
theorem checkRow_iff_rowSatisfied (w : Array Bool) (r : SparseRow) :
    checkRow w r = true ↔ RowSatisfied w r := by
  rcases r with ⟨terms, kind⟩
  unfold checkRow RowSatisfied
  cases he : evalTerms w terms (kind == .weighted) with
  | none =>
    simp only [Bool.false_eq_true, false_iff, not_and]
    intro htb _
    have hsome := (evalTerms_eq_some_iff w terms (kind == .weighted)
      (evalTermsInt w terms.toList (kind == .weighted))).mpr ⟨htb, rfl⟩
    rw [he] at hsome; cases hsome
  | some z =>
    obtain ⟨htb, hz⟩ := (evalTerms_eq_some_iff w terms (kind == .weighted) z).mp he
    subst hz
    simp only [htb, true_and]
    cases kind with
    | linear | weighted | affineBit => simp
    | product a b =>
      dsimp only
      by_cases ha : a < w.size
      · by_cases hb : b < w.size
        · rw [getElem?_pos w a ha, getElem?_pos w b hb, getElem!_pos w a ha, getElem!_pos w b hb]
          simp only [ha, hb, true_and, beq_iff_eq]
          cases w[a] <;> cases w[b] <;> simp
        · rw [getElem?_neg w b hb]
          cases w[a]? <;> simp [hb]
      · rw [getElem?_neg w a ha]; simp [ha]
    | bilinearProduct lhs rhs =>
      dsimp only
      cases hu : evalTerms w lhs false with
      | none =>
        simp only [Bool.false_eq_true, false_iff, not_and]
        intro hl _
        have hs := (evalTerms_eq_some_iff w lhs false (evalTermsInt w lhs.toList false)).mpr ⟨hl, rfl⟩
        rw [hu] at hs; cases hs
      | some u =>
        obtain ⟨hl, rfl⟩ := (evalTerms_eq_some_iff w lhs false u).mp hu
        cases hv : evalTerms w rhs false with
        | none =>
          simp only [Bool.false_eq_true, false_iff, not_and]
          intro _ hr _
          have hs := (evalTerms_eq_some_iff w rhs false (evalTermsInt w rhs.toList false)).mpr ⟨hr, rfl⟩
          rw [hv] at hs; cases hs
        | some v =>
          obtain ⟨hr, rfl⟩ := (evalTerms_eq_some_iff w rhs false v).mp hv
          simp only [hl, hr, true_and, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, and_assoc]

private theorem writeBits_size (d : Wire) :
    ∀ j bs (w : Array Bool), (writeBits d j bs w).size = w.size
  | _, [], _ => rfl
  | j, b :: bs, w => by simp [writeBits, writeBits_size d (j + 1) bs, Array.set!]

private theorem writeBits_get_lt (d : Wire) :
    ∀ j bs (w : Array Bool) (k : Nat), k < d → (writeBits d j bs w)[k]! = w[k]!
  | _, [], _, _, _ => rfl
  | j, b :: bs, w, k, hkd => by
    rw [writeBits, writeBits_get_lt d (j + 1) bs _ k hkd]
    by_cases hk : k < w.size
    · have hk' : k < (w.setIfInBounds (d + j) b).size := by simp [hk]
      have hne : d + j ≠ k := by unfold Wire at *; omega
      simp only [Array.set!]
      rw [getElem!_pos _ k hk', getElem!_pos w k hk, Array.getElem_setIfInBounds hk]
      simp [hne]
    · rw [getElem!_neg _ k (by simp [Array.set!, hk]), getElem!_neg w k hk]

private theorem execOp_size (hints : Array Bool) (w : Array Bool) (op : BitSliceOp) :
    (execOp hints w op).size = w.size := by
  cases op <;> simp [execOp, Array.set!, writeBits_size]

private theorem execOp_get_lt (hints : Array Bool) (w : Array Bool) (op : BitSliceOp)
    (bound k : Nat) (hk : k < bound) (hout : ∀ d ∈ op.outputs, bound ≤ d) :
    (execOp hints w op)[k]! = w[k]! := by
  have set_ne : ∀ (a : Array Bool) (idx : Nat) (v : Bool), idx ≠ k → (a.set! idx v)[k]! = a[k]! := by
    intro a idx v hne
    by_cases hka : k < a.size
    · have hka' : k < (a.set! idx v).size := by simp [Array.set!, hka]
      rw [getElem!_pos _ k hka', getElem!_pos a k hka]
      simpa [Array.set!, hne] using
        Array.getElem_setIfInBounds (xs := a) (i := idx) (j := k) (a := v) hka
    · rw [getElem!_neg _ k (by simp [Array.set!, hka]), getElem!_neg a k hka]
  cases op with
  | hint d i | and d a b | xor d a b | not d a | maj3 d a b c =>
    have hd := hout d (by simp [BitSliceOp.outputs])
    exact set_ne w d _ (by omega)
  | skipAdd lo hi v =>
    have hlo := hout lo (by simp [BitSliceOp.outputs])
    have hhi := hout hi (by simp [BitSliceOp.outputs])
    simp only [execOp]
    rw [set_ne _ hi _ (by omega), set_ne _ lo _ (by omega)]
  | popCount d v =>
    have hpos : 0 < popcountWidth v.size := by unfold popcountWidth; split <;> decide
    have hd : bound ≤ d := by
      have hmem : d ∈ BitSliceOp.outputs (.popCount d v) := by
        simp only [BitSliceOp.outputs, List.mem_map, List.mem_range]
        exact ⟨0, hpos, Nat.add_zero d⟩
      exact hout d hmem
    simp only [execOp]
    exact writeBits_get_lt d 0 _ w k (by omega)

private theorem execOps_size (hints : Array Bool) :
    ∀ ops (w : Array Bool), (execOps hints ops w).size = w.size
  | [], _ => rfl
  | op :: ops, w => by rw [execOps, execOps_size hints ops, execOp_size]

private theorem execOps_get_lt (hints : Array Bool) (bound k : Nat) (hk : k < bound) :
    ∀ ops (w : Array Bool), (∀ op ∈ ops, ∀ d ∈ op.outputs, bound ≤ d) →
      (execOps hints ops w)[k]! = w[k]!
  | [], _, _ => rfl
  | op :: ops, w, hall => by
    rw [execOps, execOps_get_lt hints bound k hk ops _ (fun o ho => hall o (List.Mem.tail _ ho)),
      execOp_get_lt hints w op bound k hk (hall op (List.Mem.head _))]

private theorem checkOpOutputs_bounds (numWires publicTies : Nat) (scratch : Array Bool) :
    ∀ ds ready ready',
      checkOpOutputs numWires publicTies scratch ds ready = some ready' →
      ∀ d ∈ ds, 2 + publicTies ≤ d ∧ d < numWires
  | [], _, _, _, _, hx => by cases hx
  | d :: ds, ready, ready', h, x, hx => by
    simp only [checkOpOutputs] at h
    split at h
    · cases h
    · rename_i hbad
      rcases List.mem_cons.mp hx with rfl | hmem
      · simp only [Bool.or_eq_true, decide_eq_true_eq, ge_iff_le, not_or, Nat.not_lt,
          Nat.not_le] at hbad
        exact ⟨hbad.1.1, hbad.1.2⟩
      · exact checkOpOutputs_bounds numWires publicTies scratch ds _ ready' h x hmem

private theorem checkOpList_outputs_bounds (numWires publicTies numHints : Nat) (scratch : Array Bool) :
    ∀ ops ready ready',
      checkOpList numWires publicTies numHints scratch ops ready = some ready' →
      ∀ op ∈ ops, ∀ d ∈ op.outputs, 2 + publicTies ≤ d ∧ d < numWires
  | [], _, _, _, _, hx => by cases hx
  | op :: ops, ready, ready', h, o, ho => by
    simp only [checkOpList] at h
    by_cases hpre : (!opPrecheck numHints ready op) = true
    · simp [hpre] at h
    · have hpref : (!opPrecheck numHints ready op) = false := by
        cases hc : (!opPrecheck numHints ready op) <;> simp_all
      simp only [hpref, Bool.false_eq_true, ↓reduceIte] at h
      cases hout : checkOpOutputs numWires publicTies scratch op.outputs ready with
      | none => rw [hout] at h; cases h
      | some r' =>
        rw [hout] at h
        rcases List.mem_cons.mp ho with rfl | hmem
        · exact checkOpOutputs_bounds numWires publicTies scratch o.outputs ready r' hout
        · exact checkOpList_outputs_bounds numWires publicTies numHints scratch ops r' ready' h o hmem

private theorem setPubAux_size (pub : Array Bool) :
    ∀ n (w : Array Bool), (setPubAux pub n w).size = w.size
  | 0, _ => rfl
  | n + 1, w => by rw [setPubAux, setPubAux_size pub n]; simp [Array.set!]

private theorem setPubAux_get_lt2 (pub : Array Bool) (k : Nat) (hk : k < 2) :
    ∀ n (w : Array Bool), (setPubAux pub n w)[k]! = w[k]!
  | 0, _ => rfl
  | n + 1, w => by
    rw [setPubAux, setPubAux_get_lt2 pub k hk n]
    by_cases hkw : k < w.size
    · have hkw' : k < (w.set! (2 + n) pub[n]!).size := by simp [Array.set!, hkw]
      rw [getElem!_pos _ k hkw', getElem!_pos w k hkw]
      simpa [Array.set!, show 2 + n ≠ k by omega] using
        Array.getElem_setIfInBounds (xs := w) (i := 2 + n) (j := k) (a := pub[n]!) hkw
    · rw [getElem!_neg _ k (by simp [Array.set!, hkw]), getElem!_neg w k hkw]

private theorem setPubAux_get_pub (pub : Array Bool) :
    ∀ n (w : Array Bool) (i : Nat), i < n → 2 + i < w.size →
      (setPubAux pub n w)[2 + i]! = pub[i]!
  | 0, _, _, hi, _ => by omega
  | n + 1, w, i, hi, hsz => by
    rw [setPubAux]
    by_cases hin : i = n
    · subst hin
      have hgt : ∀ m (a : Array Bool), m ≤ i → (setPubAux pub m a)[2 + i]! = a[2 + i]! := by
        intro m
        induction m with
        | zero => intro _ _; rfl
        | succ m ih =>
          intro a hle
          rw [setPubAux, ih _ (by omega)]
          by_cases h2 : 2 + i < a.size
          · have h2' : 2 + i < (a.setIfInBounds (2 + m) pub[m]!).size := by simp [h2]
            have hne : m ≠ i := by omega
            simp only [Array.set!]
            rw [getElem!_pos _ (2 + i) h2', getElem!_pos a (2 + i) h2, Array.getElem_setIfInBounds h2]
            simp [hne]
          · rw [getElem!_neg _ (2 + i) (by simp [Array.set!, h2]), getElem!_neg a (2 + i) h2]
      rw [hgt i _ (Nat.le_refl _)]
      have h2' : 2 + i < (w.setIfInBounds (2 + i) pub[i]!).size := by simp [hsz]
      simp only [Array.set!]
      rw [getElem!_pos _ (2 + i) h2', Array.getElem_setIfInBounds hsz]
      simp
    · exact setPubAux_get_pub pub n (w.set! (2 + n) pub[n]!) i (by omega) (by simp [Array.set!, hsz])

private theorem checkSchedule_invariants (t : TableSpec) (h : checkSchedule t = true) :
    2 + t.publicTies ≤ t.numWires ∧
    ∀ op ∈ t.forwardSchedule.toList, ∀ d ∈ op.outputs, 2 + t.publicTies ≤ d ∧ d < t.numWires := by
  unfold checkSchedule at h
  split at h
  · cases h
  · rename_i hnb
    dsimp only at h
    have hge : 2 + t.publicTies ≤ t.numWires := by
      simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, Nat.not_lt] at hnb
      exact hnb.1
    cases hsc : collectScratchAux t (min t.constraints.size t.forwardSchedule.size) 0
        (Array.replicate t.numWires false) with
    | none => rw [hsc] at h; cases h
    | some scratch =>
      rw [hsc] at h
      dsimp only at h
      cases hops : checkOpList t.numWires t.publicTies t.numHints scratch
          t.forwardSchedule.toList (initReadyAux (2 + t.publicTies) (Array.replicate t.numWires false)) with
      | none => rw [hops] at h; cases h
      | some ready' =>
        exact ⟨hge, checkOpList_outputs_bounds t.numWires t.publicTies t.numHints scratch
          t.forwardSchedule.toList _ ready' hops⟩

/-- Structural witness invariants guaranteed by `runForward t pub hints = some w`:
    exact wire count, fixed constants `w[0] = 0`, `w[1] = 1`, and unmodified public tie wires
    `w[2 + i] = pub[i]`. -/
theorem runForward_invariants {t : TableSpec} {pub hints w : Array Bool}
    (h : runForward t pub hints = some w) :
    pub.size = t.publicTies ∧ hints.size = t.numHints ∧ checkSchedule t = true ∧
    w.size = t.numWires ∧ w[0]! = false ∧ w[1]! = true ∧
    ∀ i, i < pub.size → w[2 + i]! = pub[i]! := by
  unfold runForward runForwardWith at h
  by_cases hg : (pub.size == t.publicTies && hints.size == t.numHints && checkSchedule t) = true
  · simp [guard, hg, bind, pure] at h
    subst h
    simp only [Bool.and_eq_true, beq_iff_eq] at hg
    obtain ⟨⟨hpub, hhints⟩, hsched⟩ := hg
    obtain ⟨hge, houts⟩ := checkSchedule_invariants t hsched
    have hout_ge : ∀ op ∈ t.forwardSchedule.toList, ∀ d ∈ op.outputs, 2 + t.publicTies ≤ d :=
      fun op hop d hd => (houts op hop d hd).1
    have hrep_sz : (Array.replicate t.numWires false).size = t.numWires := Array.size_replicate ..
    have hw0_sz : ((Array.replicate t.numWires false).setIfInBounds 1 true).size = t.numWires := by
      simp
    have hw0_0 : ((Array.replicate t.numWires false).setIfInBounds 1 true)[0]! = false := by
      have h0 : 0 < ((Array.replicate t.numWires false).setIfInBounds 1 true).size := by omega
      rw [getElem!_pos _ 0 h0, Array.getElem_setIfInBounds (by omega)]
      simp
    have hw0_1 : ((Array.replicate t.numWires false).setIfInBounds 1 true)[1]! = true := by
      have h1 : 1 < ((Array.replicate t.numWires false).setIfInBounds 1 true).size := by omega
      rw [getElem!_pos _ 1 h1, Array.getElem_setIfInBounds (by omega)]
      simp
    refine ⟨hpub, hhints, hsched, ?_, ?_, ?_, ?_⟩
    · rw [execOps_size, setPubAux_size, hw0_sz]
    · rw [execOps_get_lt hints (2 + t.publicTies) 0 (by omega) _ _ hout_ge,
        setPubAux_get_lt2 pub 0 (by decide), hw0_0]
    · rw [execOps_get_lt hints (2 + t.publicTies) 1 (by omega) _ _ hout_ge,
        setPubAux_get_lt2 pub 1 (by decide), hw0_1]
    · intro i hi
      rw [execOps_get_lt hints (2 + t.publicTies) (2 + i) (by omega) _ _ hout_ge]
      exact setPubAux_get_pub pub pub.size _ i hi (by omega)
  · have hgf : (pub.size == t.publicTies && hints.size == t.numHints && checkSchedule t) = false := by
      cases hc : (pub.size == t.publicTies && hints.size == t.numHints && checkSchedule t) <;> simp_all
    simp [guard, hgf, bind, failure] at h

/-- Full semantic equivalence for `checkForwardSatisfiesMatrix`:
    acceptance holds if and only if forward execution succeeds with witness `w` preserving
    constants `w[0] = 0`, `w[1] = 1` and all public ties `w[2 + i] = pub[i]`, every one-hot
    chunk satisfies `OneHotAt w c`, and every constraint row satisfies the exact integer
    semantics `RowSatisfied w r` across all five `.srel` row kinds. -/
theorem checkForwardSatisfiesMatrix_sem_iff (t : TableSpec) (pub hints : Array Bool) :
    checkForwardSatisfiesMatrix t pub hints = true ↔
      ∃ w, runForward t pub hints = some w ∧
        w.size = t.numWires ∧ w[0]! = false ∧ w[1]! = true ∧
        (∀ i, i < pub.size → w[2 + i]! = pub[i]!) ∧
        (∀ i (h : i < t.onehotChunks.size), OneHotAt w t.onehotChunks[i]) ∧
        (∀ i (h : i < t.constraints.size), RowSatisfied w t.constraints[i]) := by
  cases h : runForward t pub hints with
  | none => simp [checkForwardSatisfiesMatrix, h]
  | some w =>
    have hinv := runForward_invariants h
    simp only [checkForwardSatisfiesMatrix, h, Bool.and_eq_true, Array.all_eq_true,
      Option.some.injEq, exists_eq_left']
    constructor
    · rintro ⟨hch, hrow⟩
      exact ⟨hinv.2.2.2.1, hinv.2.2.2.2.1, hinv.2.2.2.2.2.1, hinv.2.2.2.2.2.2,
        fun i hi => (checkChunk_iff_oneHot w t.onehotChunks[i]).mp (hch i hi),
        fun i hi => (checkRow_iff_rowSatisfied w t.constraints[i]).mp (hrow i hi)⟩
    · rintro ⟨_, _, _, _, hch, hrow⟩
      exact ⟨fun i hi => (checkChunk_iff_oneHot w t.onehotChunks[i]).mpr (hch i hi),
        fun i hi => (checkRow_iff_rowSatisfied w t.constraints[i]).mpr (hrow i hi)⟩

theorem checkForwardSatisfiesMatrix_iff (t : TableSpec) (pub hints : Array Bool) :
    checkForwardSatisfiesMatrix t pub hints = true ↔
      ∃ w, runForward t pub hints = some w ∧
        (∀ i (h : i < t.onehotChunks.size), checkChunk w t.onehotChunks[i] = true) ∧
        (∀ i (h : i < t.constraints.size), checkRow w t.constraints[i] = true) := by
  cases h : runForward t pub hints <;> simp [checkForwardSatisfiesMatrix, h, Array.all_eq_true]

/-- The runtime evaluator returns exactly the generated row that passes
the one-hot and integer checks, including rows with reused private wires. -/
theorem checkedRow_iff (t : TableSpec) (pub hints w : Array Bool) :
    checkedRow t pub hints = some w ↔
      runRuntimeForward t pub hints = some w ∧
      (∀ i (h : i < t.onehotChunks.size), OneHotAt w t.onehotChunks[i]) ∧
      (∀ i (h : i < t.constraints.size), RowSatisfied w t.constraints[i]) := by
  cases h : runRuntimeForward t pub hints with
  | none => simp [checkedRow, h]
  | some v =>
    simp only [checkedRow, h, Option.some.injEq]
    split
    · rename_i ok
      simp only [Bool.and_eq_true, Array.all_eq_true, checkChunk_iff_oneHot,
        checkRow_iff_rowSatisfied] at ok
      exact ⟨fun e => ⟨Option.some.inj e, Option.some.inj e ▸ ok⟩,
        fun ⟨e, _⟩ => congrArg some e⟩
    · rename_i bad
      simp only [Bool.and_eq_true, Array.all_eq_true, checkChunk_iff_oneHot,
        checkRow_iff_rowSatisfied] at bad
      constructor
      · intro e
        cases e
      · rintro ⟨rfl, ok⟩
        exact False.elim (bad ok)

namespace Build

abbrev Gen := StateM TableSpec

def startTable (name : String) (n ties : Nat) : TableSpec :=
  { name, numWires := n+2+ties, numHints := n, publicTies := ties
    forwardSchedule := (Array.range n).map fun i => .hint (2+ties+i) i }

end Build
end Spliff.Srel
