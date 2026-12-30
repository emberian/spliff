import Spliff.Srel.Codec

/-! Check an externally emitted bundle against the Lean codec and forward
    schedule rules. This needs no proof or witness. -/
open Spliff.Srel

def main (paths : List String) : IO Unit := do
  if paths.isEmpty then throw (IO.userError "expected one or more .srel files")
  for path in paths do
    let data ← IO.FS.readBinFile path
    let some s := decodeSrel data | throw (IO.userError s!"invalid bundle {path}")
    unless encodeSrel s == some data do
      throw (IO.userError s!"noncanonical bundle {s.name}")
    for t in s.tables do
      unless checkSchedule t do
        throw (IO.userError s!"invalid forward schedule in {s.name}/{t.name}")
    let edges := s.hotwire.map (·.bindings.size) |>.getD 0
    IO.println s!"{s.name} passed with {s.tables.size} tables and {edges} bindings"
