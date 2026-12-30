-- SPDX-License-Identifier: AGPL-3.0-only
import Native
open PM60.Native Sinter.Splice

def main (args : List String) : IO Unit := do
  let [dir] := args | throw (IO.userError "expected output directory")
  IO.FS.createDirAll dir
  for (arch,bytes,d,s) in [("x64", image.x64, (allocated.xv 0).val, (allocated.xv 1).val),
                          ("arm64", image.arm64, (allocated.av 0).toNat, (allocated.av 1).toNat)] do
    IO.FS.writeBinFile (dir ++ "/" ++ arch ++ ".bin") (Image.binary bytes)
    IO.println s!"{arch}  dst={d}  src={s}  bytes={bytes.length}"
