import Spliff.CommittedBus
import Spliff.LeafSumcheck

open Spliff PositiveConeGram.SchwartzZippel PositiveConeGram.Extraction

namespace Tests
def require (ok : Bool) (name : String) : IO Unit :=
  unless ok do throw (IO.userError s!"failed {name}")

def x : Fp3 := ⟨7,11,13⟩
def y : Fp3 := ⟨17,19,23⟩
def z : Fp3 := ⟨29,31,37⟩

def fieldAndLeaf : IO Unit := do
  for a in [x,y,z,x-y,Fp3.u,x*y+z] do
    require (a / a == 1 && (x / a) * a == x) "inverse"
  let f := fun i => if i%2 == 0 then x else y
  let g := fun i => if i < 2 then y else z
  let P := honest 2 f g
  let c := inner 2 f g
  let S := [0,1,x,y,z]
  let rs := [z,x]
  require (accepted S 2 c P f g == 25 && accepted S 2 (c+1) P f g == 0) "sumcheck counts"
  let qs := #[P [],P [z]]
  require (verifyTranscript 2 c qs rs (mle f rs) (mle g rs)) "honest transcript"
  require (!verifyTranscript 2 c qs rs (mle f rs) (mle g rs+1)) "terminal mutation"
  require (!verifyTranscript 2 c (qs.push (P [])) rs (mle f rs) (mle g rs)) "extra message"
  let v : Mat := fun i j => (i:Int)-2*j
  let d : Leaf.Instance := ⟨4,2,2,2,v,fun i => (i:Int)+1,v,v,v⟩
  let a : Vec := fun i => i+1
  require (mle (d.table a) rs == d.linearClaim a rs) "transposed affine terminal"
  IO.println "Field and leaf OK"

-- Tiny deterministic matrices exercise wiring and rejection, with no hardness claim.
def key (k : Nat) : Key := ⟨qProfileB4,2,fun i j => ((i+1)*(j+2)+k : Nat)⟩

open Spliff.Bus in
def busTest : IO Unit := do
  let e : Events := ⟨[x,y,x],[y,x,x]⟩
  let t := honestReply (key 2) z e
  let u := (key 1).root 18 e.payload
  require (verify (key 1) (key 2) 3 u z t) "committed permutation"
  require (!verify (key 1) (key 2) 3 (fun i => u i+1) z t) "round one root"
  require (!verify (key 1) (key 2) 3 u z {t with u₂ := fun i => t.u₂ i + 1}) "round two root"
  require (bus x (honestReply (key 2) x e)) "zero factor"
  require (!bus z (honestReply (key 2) z {e with right := [y,y,x]})) "multiplicity"
  -- Non-permutation `[x, y, y]` vs `[x, z, z]` shares a zero factor ONLY at pole `ζ = x`:
  let nonPerm : Events := ⟨[x,y,y],[x,z,z]⟩
  require (bus x (honestReply (key 2) x nonPerm)) "non-permutation zero factor at pole"
  require (!bus (x + 1) (honestReply (key 2) (x + 1) nonPerm)) "non-permutation rejected off pole"
  let w := makeRow (x-y) (y-z)
  let q := w.quotient
  require (w.check (x-y) (y-z)) "cubic carry"
  require (!({w with quotient := fun i => q i+1} : Row).check (x-y) (y-z)) "quotient"
  let m := w.mul 0 1
  require (!({m with carry := fun i => m.carry i + 1} : MulTrace).check (x-y).a (y-z).b) "carry"
  IO.println "Committed bus OK"

open Spliff.Split in
def splitTest : IO Unit := do
  let l : Layer := ⟨4,4,2,key 1,2,fun i j => (i:Int)-j⟩
  let p : Plan := ⟨l,2,2,2,key 2,rfl,by decide,by decide,by decide,by decide⟩
  let o : Roots := ⟨key 3,key 4,4⟩
  let G : Vec := fun i => (i:Int)*i
  let Z : Mat := fun i j => (i:Int)+j-4
  let W := reshape 4 2 Z
  let α : Mat := fun i j => (i:Int)+2*j-1
  let β : Mat := fun i j => if i = 0 ∧ j = 0 then 127 else (i:Int)-2*j+1
  let T := l.observe W
  let U := p.second.observe (p.w₃ W α)
  let leaf := p.z₃ W α β
  let a := preJ o l T
  let b := postJ o l T G
  let c := preJ o p.second U
  let d := postJ o p.second U G
  let check := p.verify 8 o o a b c d T U
  require (check G G α β leaf) "split-fold"
  require (!check (fun i => G i+1) G α β leaf) "Gram binding"
  require (!check G G α β (fun j i => leaf j i+1)) "terminal opening"
  require (!p.verifyCore 8 T (fun i j => U i j+1) α β leaf) "intermediate projection"
  require (!p.verifyCore 8 T U α (fun _ _ => 128) leaf) "INT8 range"
  -- Signed unit-step recovery (including upper INT8 boundary `β 0 0 = 127`, where `δ = -1`)
  -- plus general non-unit INT8 difference `δ = -7`:
  let β7 : Nat → Mat := fun row r col =>
    if r = row ∧ col = 0 then β row 0 - 7 else β r col
  for j in [:4] do
    let βStep := signedUnitStep β j
    let δ1 := βStep j 0 - β j 0
    let wb1 : Vec := fun i => p.z₃ W α βStep 0 i - leaf 0 i
    let rec1 := extractCenteredLift p.inner₂.q δ1 wb1
    let δ7 := β7 j j 0 - β j 0
    let wb7 : Vec := fun i => p.z₃ W α (β7 j) 0 i - leaf 0 i
    let rec7 := extractCenteredLift p.inner₂.q δ7 wb7
    for i in [:2] do
      require (rec1 i == p.w₃ W α j i) "signed unit fork recovery (boundary 127)"
      require (rec7 i == p.w₃ W α j i) "general INT8 delta fork recovery"
  IO.println "Split-fold OK"
open Spliff.Split in
def composition : IO Unit := do
  let I : Mat := fun i j => if i = j then 1 else 0
  let W : Mat := fun i j => (3*i:Int)-j
  let L : Mat := fun i j => (2*i:Int)+j-3
  let c : Vec := fun i => (i:Int)-1
  let V := foldedAffineWire 4 2 L c I W
  let G : Mat := fun j k => ip 4 (V j) (V k)
  let d : Leaf.Instance := ⟨4,2,2,2,L,c,I,W,G⟩
  let a : Vec := fun i => (i:Int)+1
  let b : Vec := fun i => (2*i:Int)-1
  let rs := [x,y]
  let P := honest 2 (d.table a) (d.table b)
  require (d.verify a b P rs) "Gram to sumcheck"
  let J : Mat := fun r i => d.rowWeight rs (r/2) (2*(r%2)+i)
  let l : Layer := ⟨2,4,2,key 5,6,J⟩
  let plan : Plan := ⟨l,2,1,2,key 6,rfl,by decide,by decide,by decide,by decide⟩
  let slices := reshape 2 2 W
  let T := l.observe slices
  let vals := fun k b j => T (2*b+j) (l.key.rows+(2*k+b))
  require (verifyQuadSumcheck (d.claim a b) P (d.fromBlocks a rs 2 vals)
    (d.fromBlocks b rs 2 vals) rs) "sumcheck to projected blocks"
  let α : Mat := fun i j => (i:Int)+j-2
  let β : Mat := fun i j => (i:Int)-2*j
  let U := plan.second.observe (plan.w₃ slices α)
  require (plan.verifyCore 3 T U α β (plan.z₃ slices α β)) "transpose to split-fold"
  IO.println "Gram, sumcheck, transpose and two-hop opening OK"
end Tests

def main : IO Unit := do
  Tests.fieldAndLeaf
  Tests.busTest
  Tests.splitTest
  Tests.composition
