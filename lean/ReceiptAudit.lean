import Spliff.SinterVerifier

open Spliff.SinterVerifier

private def readWords (path : System.FilePath) : IO Words := do
  let bytes ← IO.FS.readBinFile path
  unless bytes.size % 8 == 0 do throw <| IO.userError s!"unaligned file {path}"
  return load bytes 0 (bytes.size / 8)

/-- Reuse the public projection and key of each original proof for its negative controls. -/
def main (args : List String) : IO Unit := do
  let [dir] := args | throw <| IO.userError "expected a fixture directory"
  for tag in [1:5] do
    let file := fun (name : String) => System.FilePath.mk dir / s!"{tag}-{name}"
    let key ← readWords (file "key")
    let rhs ← readWords (file "rhs")
    let rows ← (Array.range 3).mapM fun i => readWords (file s!"row{i}")
    let proof ← IO.FS.readBinFile (file "receipt")
    unless proof.size > 73 && proof[72]!.toNat == tag &&
        sinterVerifySplf60V2 key rows rhs proof do
      throw <| IO.userError s!"Lean rejected Rust receipt {tag}"
    for i in [:25] do
      let mutated ← IO.FS.readBinFile (file s!"flip{i}")
      let pos := (proof.size - 1) * i / 24
      let expected := proof.set! pos (proof[pos]! ^^^ (1 <<< (i % 8).toUInt8))
      unless ByteArray.beq expected mutated do throw <| IO.userError "wrong bit mutation"
      if sinterVerifySplf60V2 key rows rhs mutated then
        throw <| IO.userError s!"Lean accepted mutation {i} of receipt {tag}"
    IO.println s!"tag {tag} accepted, 25 mutations rejected"
