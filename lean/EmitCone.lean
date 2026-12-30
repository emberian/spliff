import Spliff.Blake3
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
end Emit

def main (args : List String) : IO Unit := do
  let compact := args.head? == some "--compact"
  let args := if compact then args.drop 1 else args
  let dir : System.FilePath ← match args with
    | [] => pure "emitted"
    | ["--out-dir",d] => pure d
    | _ => throw (IO.userError "usage: emit-cone [--compact] [--out-dir PATH]")
  IO.FS.createDirAll dir
  if compact then
    let ones := fun _ : Nat => true
    let zero := fun _ : Nat => false
    Emit.emitCompact dir sha256CompactCone [((shaShape "abc").sample,abc),
      ((shaShape "").sample,evalSha256Pure ""), (ones,sha256CompactReference ones)]
    Emit.emitCompact dir blake3CompactCone [(blake3KatInput,blake3KatHash),
      (zero,blake3Reference zero), (ones,blake3Reference ones)]
    return
  let sha := shaRun "abc"
  Emit.emit dir "sha256" "sha256" sha (evalSha256Pure "abc") 32
  let empty := shaRun ""
  Emit.check empty (evalSha256Pure "") 32
  Emit.require (Emit.encode "sha256" empty.2 == Emit.encode "sha256" sha.2) "input-dependent bytes"
  Emit.emit dir "simon128" "simon" (simonRun plain) cipher 64
  let blake := blake3Run blake3KatInput
  Emit.emit dir "blake3" "blake3" blake blake3KatHash 32
  let zero := blake3Run (fun _ => false)
  Emit.check zero (blake3Reference (fun _ => false)) 32
  Emit.require (Emit.encode "blake3" zero.2 == Emit.encode "blake3" blake.2)
    "input-dependent BLAKE3 bytes"
