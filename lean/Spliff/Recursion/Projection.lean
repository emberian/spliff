import Spliff.SinterVerifier
import Spliff.Recursion.Digest

namespace Spliff.Recursion.Direct
open Spliff.SinterVerifier Spliff.SinterVerifier.Splf60V2 Spliff.Srel

set_option autoImplicit false

/-- Sparse rank-one equations after row binding. Constants are separate
from physical wires 0 and 1, which themselves have equality rows. -/
structure Form where
  terms : List (Nat × UInt64) := []
  constant : UInt64 := 0
  deriving Inhabited

abbrev Equation := Form × Form × Form

def var (i : Nat) : Form := { terms := [(i,1)] }
def unitForm : Form := { constant := 1 }
def equal (i : Nat) (b : UInt64) : Equation := (var i, unitForm, { constant := b })

def form (base : Nat) (weighted : Bool) (terms : Array (Wire × Int8)) : Form :=
  { terms := terms.toList.map fun (w,k) =>
      let j := if weighted then w >>> 24 else 0
      let atWire := if weighted then w % (2^24) else w
      (base + atWire, intToField60 (k.toInt * 2^j)) }

def factorRows (terms : Array (Wire × Int8)) (x : Form) : List Equation :=
  match terms.toList with
  | [] | [(_,1)] | [(1,1),(_,-1)] => []
  | _ => [(x,x,x)]

def compileGate (base : Nat) (row : SparseRow) : List Equation :=
  let z := form base (row.kind == .weighted) row.terms
  match row.kind with
  | .linear | .weighted => [(z, unitForm, {})]
  | .affineBit => [(z,z,z)]
  | .product a b => [(var (base+a), var (base+b), z)]
  | .bilinearProduct lhs rhs =>
    let x := form base false lhs
    let y := form base false rhs
    factorRows lhs x ++ factorRows rhs y ++ [(x,y,z)]

def bindRows (t : TableSpec) (rows : Nat) (stmt : ByteArray) : List Equation :=
  (List.range rows).flatMap fun r =>
    let base := r * t.numWires
    let bools := (List.range (t.numWires-2)).map fun j =>
      let x := var (base + 2 + j)
      ({ x with constant := Spliff.SinterVerifier.p - 1 }, x, ({} : Form))
    let ties := (List.range t.publicTies).map fun j =>
      let b := r*t.publicTies+j
      equal (base+2+j) (((stmt.get! (b/8)).toNat >>> (b%8)) % 2).toUInt64
    let ports := t.onehotChunks.toList.map fun chunk =>
      let xs := (List.range (2^chunk.logWidth.toNat)).map fun i =>
        (base + chunk.baseWire + i, (1 : UInt64))
      (({terms := xs} : Form), unitForm, unitForm)
    [equal base 0, equal (base+1) 1] ++ bools ++ ties ++ ports ++
      t.constraints.toList.flatMap (compileGate base)

def one : Words := #[1,0,0,0,0,0,0,0]
def zero : Words := Array.replicate 8 0

/-- Low variable first, including the two unweighted endpoint positions. -/
def eqAt : List Words → Nat → Words
  | [], _ => one
  | x :: xs, i => product (if i % 2 == 0 then minus one x else x) (eqAt xs (i/2))

def dot (x y : Words) : UInt64 :=
  (List.range 8).foldl (fun a i => add a (mul (atW x i) (atW y i))) 0

def transpose (acc : Words × UInt64) (x : Form) (weight : UInt64) : Words × UInt64 :=
  (x.terms.foldl (fun a (i,k) => a.set! i (add (atW a i) (mul weight k))) acc.1,
   sub acc.2 (mul weight x.constant))

def adjoint (xs : Words) : Words :=
  transform ((Array.range 64).map fun i =>
    if i == 0 then atW xs 0 else sub 0 (xs[64-i]?.getD 0)) 0

def transposeProduct (m x : Words) := (product m.reverse x).reverse

def padRing (a b : Words) : Words :=
  let v := a ++ b
  adjoint ((Array.range 64).map fun i => mul (atW v (i/4)) (1 <<< (15*(i%4)).toUInt64))

def pads (point : List Words) (l r o : Words) : List Words :=
  let basis := point.zipIdx.map fun (x,i) =>
    let scale := (List.range (point.length - (i+1))).foldl (fun a _ => mul a inv2) 1
    let mask := fun u => transposeProduct (minus zero o) (scaleSlot u scale)
    padRing (mask (minus one (plus x x))) (mask (product x (minus x one)))
  let n := 2^point.length
  basis ++ [padRing (transposeProduct l (eqAt point (n-2))) (transposeProduct r (eqAt point (n-1)))]

structure Challenges where
  gamma : Words
  point : List Words
  mixes : List Words

/-- The three projected adjoints are functions of the compiled equations,
the endpoint pair, and the actual sequence of transcript draws. -/
def project (eqs : List Equation) (coords bank : Nat) (coins : Challenges)
    (a b claim : Words) (j : Nat) : Words × UInt64 :=
  let l := coins.mixes[3*j]!
  let r := coins.mixes[3*j+1]!
  let o := coins.mixes[3*j+2]!
  let c := minus (product a b) claim
  let target := add (dot l a) (add (dot r b) (dot o c))
  let (_, data, rhs) := eqs.zipIdx.foldl (fun (power,acc) (row,i) =>
    let e := eqAt coins.point i
    let w := product e power
    let acc := transpose acc row.1 (dot l w)
    let acc := transpose acc row.2.1 (dot r e)
    (product power coins.gamma, transpose acc row.2.2 (dot o w)))
    (one, Array.replicate coords 0, target)
  let rings := (coords+63)/64
  let raw := (Array.range rings).flatMap fun i => adjoint (data.extract (64*i) (64*i+64))
  let mask := (Array.range (12*64)).map fun i =>
    if i/256 == j && i%8 == 0 then (1 : UInt64) <<< (15*(i/64%4)).toUInt64 else 0
  let pad := (pads coins.point l r o).toArray.flatMap id
  (raw ++ mask ++ pad ++ Array.replicate ((bank-12-coins.point.length-1)*64) 0, rhs)

def projection (t : TableSpec) (rows profile : Nat) (stmt : ByteArray)
    (coins : Challenges) (last : Words × Words) (claim : Words) : Array Words × Words :=
  let proj := (Array.range 3).map (project (bindRows t rows stmt) (t.numWires*rows)
    (bankWidth profile coins.point.length) coins last.1 last.2 claim)
  (proj.map Prod.fst, proj.map Prod.snd)

end Spliff.Recursion.Direct
