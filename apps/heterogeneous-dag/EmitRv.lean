import Spliff.Rv64
open Spliff.Circuits

/-! Writes the `CONE1` descriptor of the RV64IM basic block of `Spliff.Rv64`. The
bytes are `encodeCone` of the certified builder run, for which
`rv64im_sound_over_Z` and `rv64im_round_trip` hold on every input.

    cd lean && lake build Spliff.Rv64 && lake env lean --run ../apps/heterogeneous-dag/EmitRv.lean OUT -/

def require (ok : Bool) (what : String) : IO Unit :=
  unless ok do throw (IO.userError what)

def descriptor (x y z : Nat) : IO ByteArray := do
  let run := rvRun (unpack #[x, y, z] 64)
  let d := ConeDesc.ofMachine rvKey run.2
  require (kat run #[rvReference x y z] 64) "builder run disagrees with the RV64IM reference"
  let bytes := encodeCone d
  require (decodeCone bytes == some d) "CONE1 round trip"
  return bytes

def main (args : List String) : IO Unit := do
  let bytes ← descriptor 0xffffffffffffffff 0x123456789abcdef 0x7777777777777777
  require (bytes == (← descriptor 17 91 13)) "input-dependent descriptor"
  IO.FS.writeBinFile (args.headD "rv64im.cone") bytes
