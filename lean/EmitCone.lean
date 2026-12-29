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
end Emit

def main (args : List String) : IO Unit := do
  let dir : System.FilePath ← match args with
    | [] => pure "emitted"
    | ["--out-dir",d] => pure d
    | _ => throw (IO.userError "usage: emit-cone [--out-dir PATH]")
  IO.FS.createDirAll dir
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
