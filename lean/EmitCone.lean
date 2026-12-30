import Spliff.Blake3
import Spliff.Rv64
open Spliff.Circuits PositiveConeGram.TopLevel

namespace Emit
def require (ok : Bool) (what : String) : IO Unit :=
  unless ok do throw (IO.userError what)

/-- Evaluate the affine program on the certified witness. Check each bit and
    both kinds of public tie before writing any bytes. -/
def check {s : Shape} (run : Word × Machine s) (expected : Array Nat) (width : Nat) : IO Unit := do
  let a := run.2
  let d := a.code
  require (a.m == s.slots && d.rows.size == a.m && d.outputs.size == width*expected.size &&
    run.1.size == d.outputs.size) s!"dimensions {a.m} {s.slots} {d.rows.size} {d.outputs.size} {width} {expected.size} {run.1.size}"
  let mut mem : Array Int := #[0,1]
  for i in [:s.inputs] do mem := mem.push (boolToInt (s.sample i))
  for b in a.trace.bits do mem := mem.push (boolToInt b)
  for j in [:s.ties] do
    require (mem[s.wire j]! == mem[2+j]!) s!"input tie {j}"
  for op in d.ops do
    require (!op.isEmpty && op.length ≤ 9) "wrong arity"
    let mut v := 0
    for (i,k) in op do
      require (0 < i && i < mem.size && k.toInt8.toInt == k) "invalid affine term"
      v := v + k * mem[i]!
    require (v == 0 || v == 1) s!"non-Boolean intermediate {mem.size}"
    mem := mem.push v
  for r in d.rows do
    require (r < mem.size && (mem[r]! == 0 || mem[r]! == 1)) "invalid row"
  require (kat run expected width) "DAG witness disagrees with reference"
  for j in [:d.outputs.size] do
    let bit := unpack expected width j
    let id := d.outputs[j]!
    require (id < mem.size && mem[id]! == boolToInt bit) s!"output bit {j}"

def encode {s : Shape} (key : String) (a : Machine s) : ByteArray :=
  encodeCone (ConeDesc.ofMachine key a)

def emit {s : Shape} (dir : System.FilePath) (name key : String) (run : Word × Machine s)
    (expected : Array Nat) (width : Nat) : IO Unit := do
  check run expected width
  let bytes := encode key run.2
  require (decodeCone bytes == some (ConeDesc.ofMachine key run.2)) "CONE1 round trip"
  IO.FS.writeBinFile (dir / (name ++ ".cone")) bytes
  IO.println s!"{name} KAT OK, {run.2.m} bits, {run.2.code.rows.size} rows, {bytes.size} bytes"

/-- Solve each weighted sum with its new slots initially zero. Once the
last row gives the total, fill bits 1 through n and replay the group.
Horner temporaries may be signed, so check Booleanity at the rows. -/
def checkCompact (d : ConeDesc) (p : Compact.Public) (expected : Array Nat) : IO Unit := do
  let rows := d.rows.toArray
  let ops := d.ops.toArray
  require (d.inputs == 768 && d.ties == d.inputs && d.n == rows.size &&
    d.ties + ops.size == d.n && d.outputs.length == 256 && expected.size == 8) "compact dimensions"
  let mut mem : Array Int := #[0,1]
  for i in [:d.inputs] do mem := mem.push (boolToInt (p i))
  let wb := mem.size
  for i in [:d.n] do mem := mem.push (if i < d.ties then mem[2+i]! else 0)
  let base := mem.size
  let mut start := 0
  for i in [:ops.size] do
    let op := ops[i]!
    require (!op.isEmpty && op.length ≤ 9) "compact arity"
    for (r,k) in op do
      require (0 < r && r < mem.size && k != 0 && k.toInt8.toInt == k) "compact affine term"
    let total := evalOpTerm (fun r => mem[r]!) op
    mem := mem.push total
    if rows[d.ties+i]! == base+i then
      require (0 ≤ total && total.toNat < 2^(i-start+2)) "compact sum overflow"
      for j in [start:i+1] do
        mem := mem.set! (wb+d.ties+j) (boolToInt (total.toNat.testBit (j-start+1)))
      for j in [start:i+1] do
        let v := evalOpTerm (fun r => mem[r]!) ops[j]!
        mem := mem.set! (base+j) v
      start := i+1
    else
      require (rows[d.ties+i]! == wb+d.ties+i) "compact slot order"
  require (start == ops.size) "unfinished compact sum"
  for i in [:d.ties] do
    require (rows[i]! == wb+i && mem[wb+i]! == mem[2+i]!) "compact input tie"
  for r in rows do
    require (r < mem.size && (mem[r]! == 0 || mem[r]! == 1)) "compact row"
  for r in d.outputs, j in [:256] do
    require (r < mem.size && mem[r]! == boolToInt (unpack expected 32 j)) s!"compact output bit {j}"

def emitCompact (dir : System.FilePath) (d : ConeDesc)
    (tests : List (Compact.Public × Array Nat)) : IO Unit := do
  let bytes := encodeCone d
  require (decodeCone bytes == some d) "compact CONE1 round trip"
  for (p,expected) in tests do checkCompact d p expected
  IO.FS.writeBinFile (dir / (d.key ++ ".cone")) bytes
  IO.println s!"{d.key} KAT OK, {d.n} bits, {d.rows.length} rows, {bytes.size} bytes"

/-- Hash the actual CONE1 encoding with the same compression model used for the
    compact known answers. No external hash program or platform-specific SDK. -/
def digest (data : ByteArray) : String := Id.run do
  let mut bytes := data.push 128
  while bytes.size % 64 != 56 do bytes := bytes.push 0
  for j in [:8] do bytes := bytes.push ((8*data.size) >>> (8*(7-j))).toUInt8
  let mut h := iv.map (BitVec.ofNat 32)
  for i in [:bytes.size/64] do
    let mut block := h
    for j in [:16] do
      let mut x := 0
      for k in [:4] do x := 256*x + bytes[i*64+4*j+k]!.toNat
      block := block.push (BitVec.ofNat 32 x)
    h := Compact.Sha.compress block
  let mut hex := ""
  for x in h do
    for j in [:8] do
      let d := (x.toNat >>> (4*(7-j))) % 16
      hex := hex.push (Char.ofNat (if d < 10 then 48+d else 87+d))
  return hex

namespace Bitsliced

def preamble := r#"#pragma once
// Generated by emit-cone. One independent instance per bit of Word.
// Word{} is zero. Pass disjoint arrays of inputs, n, n and outputs words.
#if defined(__clang__) && defined(__CUDA__)
#define SPLIFF_CONE_FN __attribute__((host, device)) inline
#elif defined(__CUDACC__)
#define SPLIFF_CONE_FN __host__ __device__ inline
#else
#define SPLIFF_CONE_FN inline
#endif
namespace spliff_bitsliced {
template<class Word> struct digits { Word sum, carry; };
template<class Word> SPLIFF_CONE_FN digits<Word> add(Word a, Word b) {
  return {a ^ b, a & b};
}
template<class Word> SPLIFF_CONE_FN digits<Word> add(Word a, Word b, Word c) {
  const Word t = a ^ b;
  return {t ^ c, (a & b) | (t & c)};
}
"#

/-- Resolve only previously exported Boolean wires. Signed Horner temporaries
    are deliberately left unnamed and cannot escape their group. -/
def source (refs : Array String) (id : Nat) : IO String := do
  let s := refs[id]?.getD ""
  require (!s.isEmpty) s!"unavailable Boolean source {id}"
  return s

/-- Reduce one column at a time. Each 3:2 compressor puts its sum at the
    back of this column and its carry in the next one. A final pair needs
    only a half adder. The first digit is the virtual unit, the rest are W. -/
def group (refs : Array String) (first : Nat) (cols : Array Op) : IO String := do
  let mut body := "  {\n"
  let mut carries := #[]
  let mut serial := 0
  for bit in [:cols.size+1] do
    let mut xs := #[]
    for (id,k) in cols[bit]?.getD [] do
      require (k == 1) "non-unit column input"
      xs := xs.push (← source refs id)
    xs := xs ++ carries
    carries := #[]
    let mut i := 0
    while i+1 < xs.size do
      let three := i+2 < xs.size
      let c := if three then ", " ++ xs[i+2]! else ""
      let t := s!"t{serial}"
      body := body ++ s!"    const auto {t} = add({xs[i]!}, {xs[i+1]!}{c});\n"
      xs := xs.push (t ++ ".sum")
      carries := carries.push (t ++ ".carry")
      serial := serial+1
      i := i + (if three then 3 else 2)
    let dst := if bit == 0 then s!"v[{first+cols.size-1}]" else s!"w[{first+bit-1}]"
    body := body ++ s!"    {dst} = {xs[i]?.getD "Word{}"};\n"
  require carries.isEmpty "column overflow"
  if cols.size > 1 then
    body := body ++ s!"    for (unsigned j=0; j<{cols.size-1}; ++j) v[{first}+j] = w[{first}+j];\n"
  return body ++ "  }\n"

/-- Invert the exact Horner chain from Compact.gate. The final row of each
    group names its unit, all preceding rows name successive witness slots. -/
def weighted (ops : Array Op) (start last base slot : Nat) : IO (Array Op) := do
  let mut cols := #[]
  for b in [:last-start+1] do
    let j := last-b
    let mut op := ops[j]!
    if j > start then
      require (op.head? == some (base+j-1,2)) "broken Horner link"
      op := op.drop 1
    require (op.head? == some (slot+b,-2)) "wrong weighted slot"
    cols := cols.push (op.drop 1)
  return cols

/-- The ordinary builder emits carries last, dropping literal zero operands.
    Skip7 has the same column reduction with one additional empty column. -/
def standard (op : Op) (slot : Nat) : IO (Array Op) := do
  let skip := op.getLast? == some (slot+1,-4)
  let terms := if skip then op.dropLast else op
  require (terms.getLast? == some (slot,-2)) "wrong carry slot"
  return if skip then #[terms.dropLast, []] else #[terms.dropLast]

def signature := "(const Word* p, Word* w, Word* v) {\n  (void)p;\n"

def kernel (name : String) (d : ConeDesc) (compact : Bool) : IO String := do
  let rows := d.rows.toArray
  let ops := d.ops.toArray
  let wb := 2+d.inputs
  let base := wb+d.n
  let mut refs := Array.replicate (base+ops.size) ""
  refs := refs.set! 0 "Word{}" |>.set! 1 "(~Word{})"
  for i in [:d.inputs] do refs := refs.set! (2+i) s!"p[{i}]"
  for i in [:d.ties] do
    require (rows[i]! == wb+i) "wrong tied row"
    refs := refs.set! (wb+i) s!"w[{i}]"
  let mut code := s!"namespace {name} \{\ninline constexpr unsigned inputs={d.inputs}, n={d.n}, outputs={d.outputs.length};\n"
  code := code ++ s!"inline constexpr char cone_sha256[] = \"{digest (encodeCone d)}\";\n"
  let mut run := ""
  if d.ties > 0 then
    run := s!"  for (unsigned j=0; j<{d.ties}; ++j) w[j] = v[j] = p[j];\n"
  let mut first := d.ties
  let mut j := 0
  let mut blockEnd := 0
  while j < ops.size do
    -- Keep the optimizer's live range bounded even for large descriptors.
    if first >= blockEnd then
      if blockEnd > 0 then code := code ++ "}\n"
      let fn := s!"part{first}"
      code := code ++ s!"template<class Word> SPLIFF_CONE_FN void {fn}" ++ signature
      run := run ++ s!"  {fn}(p, w, v);\n"
      blockEnd := first + 192
    let op := ops[j]!
    if !compact then
      -- Inline complement and disjoint choice. Neither consumes a slot.
      match op with
      | [(1,1),(a,-1)] =>
        refs := refs.set! (base+j) ("(~" ++ (← source refs a) ++ ")")
        j := j+1
        continue
      | [(a,1),(b,1)] =>
        refs := refs.set! (base+j) ("(" ++ (← source refs a) ++ " | " ++ (← source refs b) ++ ")")
        j := j+1
        continue
      | _ => pure ()
    let start := j
    if compact then
      while j < ops.size && rows[d.ties+j]? != some (base+j) do j := j+1
      require (j < ops.size) "unfinished Horner group"
    let cols ← if compact then weighted ops start j base (wb+first) else standard op (wb+first)
    let last := first+cols.size-1
    require (rows[last]? == some (base+j)) "wrong virtual row"
    for i in [first:last] do require (rows[i]! == wb+i) "wrong slot row"
    code := code ++ (← group refs first cols)
    for i in [first:last+1] do refs := refs.set! (wb+i) s!"w[{i}]"
    refs := refs.set! (base+j) s!"v[{last}]"
    first := last+1
    j := j+1
  require (first == d.n && blockEnd > 0) "incomplete witness"
  code := code ++ "}\ntemplate<class Word> SPLIFF_CONE_FN void eval(const Word* p, Word* w, Word* v, Word* out) {\n" ++ run
  for r in d.outputs, i in [:d.outputs.length] do
    code := code ++ s!"  out[{i}] = {← source refs r};\n"
  return code ++ "}\n}\n"

end Bitsliced

structure Options where
  compact : Bool := false
  outDir : Option System.FilePath := none
  headerDir : Option System.FilePath := none

def options (o : Options) : List String → IO Options
  | [] => pure o
  | "--compact" :: xs => options {o with compact := true} xs
  | "--out-dir" :: dir :: xs => options {o with outDir := some dir} xs
  | "--emit-bitsliced" :: dir :: xs => options {o with headerDir := some dir} xs
  | _ => throw (IO.userError "usage: emit-cone [--compact] [--out-dir PATH] [--emit-bitsliced PATH]")

end Emit

def main (args : List String) : IO Unit := do
  let o ← Emit.options {} args
  let dir := o.outDir.getD (o.headerDir.getD "emitted")
  IO.FS.createDirAll dir
  let mut header := Emit.Bitsliced.preamble
  if o.compact then
    let ones := fun _ : Nat => true
    let zero := fun _ : Nat => false
    let sha := sha256CompactCone
    let blake := blake3CompactCone
    Emit.emitCompact dir sha [((shaShape "abc").sample,abc),
      ((shaShape "").sample,evalSha256Pure ""), (ones,sha256CompactReference ones)]
    Emit.emitCompact dir blake [(blake3KatInput,blake3KatHash),
      (zero,blake3Reference zero), (ones,blake3Reference ones)]
    if o.headerDir.isNone then return
    header := header ++ (← Emit.Bitsliced.kernel "sha256_compact" sha true)
    header := header ++ (← Emit.Bitsliced.kernel "blake3_compact" blake true)
  else
    let sha := shaRun "abc"
    Emit.emit dir "sha256" "sha256" sha (evalSha256Pure "abc") 32
    let empty := shaRun ""
    Emit.check empty (evalSha256Pure "") 32
    Emit.require (Emit.encode "sha256" empty.2 == Emit.encode "sha256" sha.2) "input-dependent bytes"
    let blake := blake3Run blake3KatInput
    Emit.emit dir "blake3" "blake3" blake blake3KatHash 32
    let zero := blake3Run (fun _ => false)
    Emit.check zero (blake3Reference (fun _ => false)) 32
    Emit.require (Emit.encode "blake3" zero.2 == Emit.encode "blake3" blake.2)
      "input-dependent BLAKE3 bytes"
    if o.headerDir.isSome then
      header := header ++ (← Emit.Bitsliced.kernel "sha256" (ConeDesc.ofMachine "sha256" sha.2) false)
      header := header ++ (← Emit.Bitsliced.kernel "blake3" (ConeDesc.ofMachine "blake3" blake.2) false)
  let simon := simonRun plain
  Emit.emit dir "simon128" "simon" simon cipher 64
  let rv := rvRun (unpack #[0xffffffffffffffff,0x123456789abcdef,0x7777777777777777] 64)
  Emit.emit dir "rv64im" rvKey rv #[0x7777776864606467] 64
  if let some dest := o.headerDir then
    header := header ++ (← Emit.Bitsliced.kernel "simon128" (ConeDesc.ofMachine "simon" simon.2) false)
    header := header ++ (← Emit.Bitsliced.kernel "rv64im" (ConeDesc.ofMachine rvKey rv.2) false)
    IO.FS.createDirAll dest
    IO.FS.writeFile (dest / "emitted_cones_bitsliced.hpp") (header ++ "}\n#undef SPLIFF_CONE_FN\n")
