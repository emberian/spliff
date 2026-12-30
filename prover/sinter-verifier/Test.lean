import Spliff.SinterVerifier

open Spliff.SinterVerifier

#print axioms Spliff.SinterVerifier.add_spec
#print axioms Spliff.SinterVerifier.sub_spec
#print axioms Spliff.SinterVerifier.mul_spec
#print axioms Spliff.SinterVerifier.Leaf.product_ok
#print axioms Spliff.SinterVerifier.Leaf.transform_spec
#print axioms Spliff.SinterVerifier.Leaf.sound
#print axioms Spliff.SinterVerifier.sinterVerifyPm60_sound
#print axioms Spliff.SinterVerifier.PublicPath.sound
#print axioms Spliff.SinterVerifier.PublicPath.check_iff
#print axioms Spliff.SinterVerifier.PublicPath.oneBit_accepts
#print axioms Spliff.SinterVerifier.shared_sound
#print axioms Spliff.SinterVerifier.shared_v6
#print axioms Spliff.SinterVerifier.response_norm

def requireTrue (ok : Bool) (what : String) : IO Unit :=
  unless ok do throw (IO.userError what)

-- Independent forward evaluation in Int, with arbitrary (non-bit)
-- sources. Check the dot product identity including all affine wires.
def checkAdjoint (path : System.FilePath) : IO Unit := do
  let raw ← IO.FS.readBinFile path
  let some d := Spliff.Circuits.decodeCone raw | throw (IO.userError "descriptor")
  let base := 2+d.inputs+d.n
  let mut mem : Array Int := #[]
  let q : Int := p.toNat
  for i in [:base] do
    mem := mem.push ((i*i + 17*i + 37 : Nat) % q)
  for op in d.ops do
    let mut v := 0
    for (src, scale) in op do v := v + scale*mem[src]!
    mem := mem.push (v % q)
  let mut weights : Words := #[]
  let mut lhs := 0
  for r in d.rows ++ (List.range d.ties).map (2+d.inputs+·) ++ d.outputs do
    let w : Nat := p.toNat - (weights.size+11)^2
    weights := weights.push w.toUInt64
    lhs := lhs + (w : Int)*mem[r]!
  let some adj := evalConeAdjoint raw weights | throw (IO.userError "transpose")
  let mut rhs := 0
  for i in [:base] do rhs := rhs + (adj[i]!.toNat : Int)*mem[i]!
  requireTrue (lhs % q == rhs % q) "transpose identity"
  requireTrue (evalConeAdjoint raw (weights.push 0)).isNone "weight count"
  IO.println s!"{path.fileName.getD ""} transpose OK"

def checkTransform : IO Unit := do
  let f := (Array.range 64).map fun j => p - (j*j+1).toUInt64
  let slots := transform f 0
  let exps := #[1,9,5,13,3,11,7,15]
  for s in [:8] do
    let w := zeta.toNat ^ exps[s]! % p.toNat
    for i in [:8] do
      let mut v := 0
      for j in [:8] do
        v := (v + f[8*j+i]!.toNat * w^j) % p.toNat
      requireTrue (slots[8*s+i]!.toNat == v) "slot reduction"

open Spliff.SingleRingZeroBridge.PM in
def checkPublic : IO Unit := do
  let first : Challenge oneBit.B := .basis ⟨0, by decide⟩
  let second : Challenge 2 := .basis 0
  let check := PublicPath.check oneBit oneBitTree.header 1 (oneBitTree.reply 1)
  requireTrue (check [1] first second .one) "public path"
  requireTrue (!check [] first second .one) "missing sumcheck point"

-- Known answers from the vendored BLAKE3 reference, including a tree
-- with eleven chunks and a partial final block.
def checkHash : IO Unit := do
  requireTrue (Blake3.hash .empty == ByteArray.mk #[
    175,19,73,185,245,249,161,166,160,64,77,234,54,220,201,73,
    155,203,37,201,173,193,18,183,204,154,147,202,228,31,50,98]) "empty hash"
  let b := ByteArray.mk ((Array.range 10813).map fun i => (i%251).toUInt8)
  requireTrue (Blake3.hash b == ByteArray.mk #[
    228,220,196,156,230,200,159,211,21,249,10,31,126,185,235,222,
    14,13,38,173,28,230,150,246,107,195,237,105,209,136,33,210]) "tree hash"

def checkRice : IO Unit := do
  let zero := buffer (4096*37/8)
  requireTrue ((response zero).size == 4096) "canonical Rice"
  requireTrue ((response (zero.push 0)).isEmpty) "extra Rice byte"
  requireTrue ((response (zero.set! 4 240 |>.set! 5 255 |>.set! 6 255 |>.set! 7 31)).isEmpty)
    "unary overflow"
  let maxNeg := ((zero.push 0).push 0).push 0
  let maxNeg := (Array.range 7).foldl (fun b i => b.set! i 255) maxNeg
  let z := response (maxNeg.set! 7 15)
  requireTrue (z.size == 4096 && z[0]! == p - 25 * 2^35) "maximum negative"
  let padded := (zero.set! 4 16).push 0
  requireTrue ((response padded).size == 4096) "zero padding"
  requireTrue ((response (padded.set! zero.size 128)).isEmpty) "nonzero padding"
  -- 2048 copies of +2^37, then 2048 zeros, attain 2^85 exactly.
  let mut exactBound := buffer (2048*(41+37)/8)
  for i in [:2048] do
    for j in [:4] do
      let bit := 41*i+36+j
      exactBound := exactBound.set! (bit/8) (exactBound[bit/8]! ||| (1 <<< (bit%8).toUInt8))
  let z := response exactBound
  requireTrue (z.size == 4096 && energy z == 2^85) "inclusive energy bound"
  requireTrue ((response (exactBound.set! (2048*41/8) 1)).isEmpty) "energy one above bound"

def checkReceipt (key : Words) (file : System.FilePath) : IO Unit := do
  let pin ← IO.FS.readBinFile (file.withExtension "pin")
  let raw ← IO.FS.readBinFile file
  let check := verifyWithKey key pin
  requireTrue (check raw) "valid receipt"
  -- Inspect the leaf separately. With the original pin any changed
  -- transcript prefix would already be rejected by the pin comparison.
  let alter := fun (i : Nat) => raw.set! i (raw[i]! ^^^ 1)
  let mask := lastOffset raw + 128
  requireTrue (!leafOK (alter mask)) "modified final mask"
  let noncanonical := (Array.range 8).foldl (fun b i => b.set! (136+i) 255) raw
  requireTrue (!leafOK noncanonical) "noncanonical round coefficient"
  requireTrue (!check (alter (digestOffset raw))) "modified implicit digest"
  let i := raw.size - 1
  requireTrue (!check (alter i)) "modified response"
  IO.println s!"{file.fileName.getD ""} Lean receipt OK"

def main (args : List String) : IO Unit := do
  if let "--receipts" :: paths := args then
    requireTrue (!paths.isEmpty) "expected receipt paths"
    let key := terminalKey Blake3.keyTag
    for path in paths do checkReceipt key path
    return
  checkTransform
  checkPublic
  checkHash
  checkRice
  for arg in args do checkAdjoint arg
