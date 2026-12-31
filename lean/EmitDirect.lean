import Spliff.Recursion.Digest

/-- Regenerate the stage consumed by the Rust direct verifier. -/
def main (args : List String) : IO Unit := do
  let [dir] := args | throw (IO.userError "expected an output directory")
  let some data := Spliff.Srel.encodeSrel Spliff.Recursion.Direct.digestBundle
    | throw (IO.userError "invalid digest table")
  IO.FS.writeBinFile (System.FilePath.mk dir / "direct-digest.srel") data
