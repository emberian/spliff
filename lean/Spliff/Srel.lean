import PositiveConeGram.Gates
import Spliff.Srel.Weighted
import Spliff.Srel.Vm
import Spliff.Rv64

/-!
Run `lake env lean --run Spliff/Srel.lean ../srel` after `lake build`.
The optional second directory receives unrolled kernels. Osaka depends on
the core library, so run its own Lake package after the core emitters.
-/
namespace Spliff.Srel
set_option autoImplicit false

open PositiveConeGram.Gates in
/-- The executable tag-4 check on three in-range forms is precisely
    vanishing of the integer cone on their signed evaluations. -/
theorem checkRow_bilinear_iff (w : Array Bool) (a b out : Array (Wire × Int8)) (u v z : Int)
    (ha : evalTerms w a = some u) (hb : evalTerms w b = some v)
    (hz : evalTerms w out = some z) :
    checkRow w ⟨out,.bilinearProduct a b⟩ = true ↔
      boolDefect u + boolDefect v + boolDefect z + boolDefect (u + v - 2*z) = 0 := by
  rw [bilinear_product_cone_iff]
  have tag : (RowKind.bilinearProduct a b == RowKind.weighted) = false := rfl
  simp [checkRow, tag, ha, hb, hz, and_assoc]

/-- A compact permutation boundary checks the previous χ product on
    the output side of a three-input adder. Here x already includes ι. -/
theorem chi_theta_iff (x y z d w m : Int)
    (hw : w = 0 ∨ w = 1) :
    w + 2*m - x - d = (1-y)*z ↔
      w = (x + (1-y)*z + d) % 2 ∧ m = (x + (1-y)*z + d) / 2 := by
  omega

/-- A single column quotient recovers the fifth θ bit and certifies
    pre-θ column parity. Adding 1 + (1-d) to the count cancels d
    in the fifth product equation. -/
theorem theta_column (s c d q : Int) (hc : c = 0 ∨ c = 1) :
    let w := c + 2*q - s - 2 + d
    (s + w + 5*d) % 2 = c ∧ w - d = c + 2*q - s - 2 := by
  omega

/-! ## Lowering the certified builder's ordinary affine program -/

namespace Build
open Circuits

private def emit (mk : Wire → BitSliceOp) (width := 1) : Gen Wire := do
  let d := (← get).numWires
  modify fun t => {t with numWires := d+width, forwardSchedule := t.forwardSchedule.push (mk d)}
  return d

private def row (terms : Array (Wire × Int8)) (kind : RowKind := .linear) :
    Gen Unit := modify fun t => {t with constraints := t.constraints.push ⟨terms,kind⟩}

private def inv (a : Wire) : Gen Wire := do
  let d ← emit (.not · a)
  row #[(1,1),(a,-1),(d,-1)]
  return d

private def product (a b : Wire) : Gen Wire := do
  let d ← emit (.and · a b)
  row #[(d,1)] (.product a b)
  return d

/-- Doubling the three inputs moves the sum and carry to bits 1 and 2.
    One linear row uniquely fixes both Boolean results. -/
private def add3 (a b c : Wire) : Gen (Wire × Wire) := do
  let d ← emit (fun d => .skipAdd d (d+1) #v[a,a,b,b,c,c,0]) 2
  row #[(a,1),(b,1),(c,1),(d,-1),(d+1,-2)]
  return (d,d+1)

private def parity3 (a b c : Wire) : Gen Wire := do return (← add3 a b c).1

private def adder7 (xs : Array Wire) : Gen (Wire × Wire × Wire) := do
  let v := Vector.ofFn fun i : Fin 7 => xs.getD i.val 0
  let d ← emit (fun d => .skipAdd d (d+1) v) 2
  let x ← parity3 v[0] v[1] v[2]
  let y ← if xs.size ≤ 4 then pure v[3] else parity3 v[3] v[4] v[5]
  let z ← if xs.size ≤ 6 then emit (.xor · x y) else parity3 x y v[6]
  row ((xs.map (·,1)) ++ #[(z,-1),(d,-2),(d+1,-4)])
  return (z,d,d+1)

/-- The choice bit is g + e*f - e*g. If f and g differ, the third
    vote (e XOR g) selects f when e is set. -/
theorem choose_correct (e f g : Bool) :
    let d := majority f g (e ^^ g)
    d = (if e then f else g) ∧
      (d.toNat : Int) - g.toNat + (e && g).toNat = (e && f).toNat := by
  decide +revert +kernel

private def chooseBit (e f g : Wire) : Gen Wire := do
  let eg ← product e g
  let x ← emit (.xor · e g)
  row #[(e,1),(g,1),(eg,-2),(x,-1)]
  let d ← emit (.maj3 · f g x)
  row #[(d,1),(g,-1),(eg,1)] (.product e f)
  return d

/-- Recognize all four operations of Circuits.choose. The elided
    intermediates remain unavailable to subsequent operations. -/
private def choiceAt (ops : Array Op) (i slot temp : Nat) : Option (Wire × Wire × Wire) := do
  let [(e,1),(f,1),(p,-2)] ← ops[i]? | none
  let [(1,1),(x,-1)] ← ops[i+1]? | none
  let [(n,1),(g,1),(q,-2)] ← ops[i+2]? | none
  let [(u,1),(v,1)] ← ops[i+3]? | none
  guard (p == slot && x == e && n == temp+1 && q == slot+1 && u == p && v == q)
  return (e,f,g)

def publish (out : Array Wire) : Gen Unit := do
  for a in out, i in [:out.size] do row #[(a,1),(2+i,-1)]

private def lookup (refs : Array (Option Wire)) (k : Nat) : Except String Wire :=
  match refs[k]?.join with
  | some x => .ok x
  | none => .error s!"undefined builder wire {k}"

def lower (name : String) (d : ConeDesc) : Except String TableSpec := do
  let first := 2+d.inputs
  let base := first+d.n
  let ties := d.outputs.length
  let mut t := startTable name d.inputs ties
  unless d.ties ≤ d.inputs && d.ties ≤ d.n do throw "invalid ties"
  let mut refs : Array (Option Wire) := Array.replicate base none
  for i in [:first] do refs := refs.set! i (some (if i < 2 then i else i+ties))
  for i in [:d.ties] do refs := refs.set! (first+i) (some (2+ties+i))
  let mut used := Array.replicate (base+d.ops.length) false
  for i in d.outputs do
    unless i < used.size do throw "invalid output"
    used := used.set! i true
  for op in d.ops do
    for (i,k) in op do
      unless i < used.size do throw "invalid source"
      if k == 1 || k == -1 then used := used.set! i true
  let mut slot := first+d.ties
  let ops := d.ops.toArray
  for op in ops, i in [:ops.size] do
    if base+i < refs.size then continue
    if let some (e,f,g) := choiceAt ops i slot refs.size then
      let (w,next) := (chooseBit (← lookup refs e) (← lookup refs f) (← lookup refs g)).run t
      t := next
      refs := refs ++ #[none,none,none,some w]
      slot := slot+2
      continue
    match op with
    | [(1,1),(a,-1)] =>
      let (w,next) := (inv (← lookup refs a)).run t
      t := next
      refs := refs.push (some w)
    | _ =>
      let two := op.getLast? == some (slot+1,-4)
      let terms := if two then op.dropLast else op
      unless terms.getLast? == some (slot,-2) do throw "unexpected carry slot"
      let mut xs := #[]
      for (a,k) in terms.dropLast do
        unless k == 1 do throw "unexpected adder coefficient"
        xs := xs.push (← lookup refs a)
      if two then
        unless xs.size ≤ 7 do throw "skip adder arity"
        let ((s,lo,hi),next) := (adder7 xs).run t
        t := next
        refs := ((refs.set! slot (some lo)).set! (slot+1) (some hi)).push (some s)
        slot := slot+2
      else
        unless xs.size ≤ 3 do throw "full adder arity"
        if xs.size == 2 && !used[refs.size]! then
          let (p,next) := (product xs[0]! xs[1]!).run t
          t := next
          refs := (refs.set! slot (some p)).push none
        else
          let ((s,c),next) := (add3 (xs.getD 0 0) (xs.getD 1 0) (xs.getD 2 0)).run t
          t := next
          refs := (refs.set! slot (some c)).push (some s)
        slot := slot+1
  unless slot == base do throw "incomplete slot layout"
  let out ← d.outputs.toArray.mapM (lookup refs)
  return ((publish out).run t).2

/-! ## Keccak-f[1600]

One permutation is a chain of 24 rows. Hints are the input state, 24
round selectors, output state and the cycle pointer in 2+2+1 bits.
The last row alone exposes its result. The constants use the lane
ordering in ZkEvm/KeccakSponge.lean. -/

private def keccakRC : Array UInt64 := #[
  0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
  0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
  0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
  0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
  0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
  0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008
]

/-- Rotation offsets `rot[x + 5*y]` for `Keccak-f[1600]`. -/
private def keccakRot : Array Nat := #[
   0,  1, 62, 28, 27,
  36, 44,  6, 55, 20,
   3, 10, 43, 25, 39,
  41, 45, 15, 21,  8,
  18,  2, 61, 56, 14
]

private def keccakRound (base : Wire) : Gen (Array Wire) := do
  let input := fun p i => base+64*p+i
  let mut col := #[]
  for x in [:5] do
    for i in [:64] do
      let z ← parity3 (input x i) (input (x+5) i) (input (x+10) i)
      col := col.push (← parity3 z (input (x+15) i) (input (x+20) i))
  let mut b := Array.replicate 1600 0
  for x in [:5] do
    for y in [:5] do
      let p := x+5*y
      let q := y+5*((2*x+3*y)%5)
      for i in [:64] do
        let z ← parity3 (input p i) col[64*((x+4)%5)+i]! col[64*((x+1)%5)+(i+63)%64]!
        b := b.set! (64*q+(i+keccakRot[p]!)%64) z
  let mut out := #[]
  for p in [:25] do
    let lane := fun x i => b[64*(5*(p/5)+x%5)+i]!
    for i in [:64] do
      let z ← product (← inv (lane (p+1) i)) (lane (p+2) i)
      let mut rc := 0
      if p == 0 then
        for r in [:24] do
          if keccakRC[r]!.toNat.testBit i then
            let bit := base+1600+r
            if rc == 0 then rc := bit
            else
              let u ← emit (.xor · rc bit)
              row #[(u,1),(rc,-1),(bit,-1)]
              rc := u
      out := out.push (← parity3 (lane p i) z rc)
  return out

private def keccakProgram : Gen (Region × Array Wire) := do
  let base := 1602
  let sel := base+1600
  let dst := sel+24
  row (((Array.range 24).map fun i => (sel+i,1)).push (1,-1))
  let out ← keccakRound base
  for i in [:1600] do
    row #[(out[i]!,1),(dst+i,-1)]
    row #[(2+i,1)] (.product (dst+i) (sel+23))
  let prev ← inv sel
  let next ← inv (sel+23)
  let mut starts := #[]
  let mut ends := #[]
  for i in [:1600] do
    starts := starts.push (← product (base+i) prev)
    ends := ends.push (← product (dst+i) next)
  for i in [:24] do
    starts := starts.push (sel+i)
    ends := ends.push (sel+(i+23)%24)
  let addr := (← get).numWires
  for i in [:10] do
    let _ ← emit (.hint · (3224+i))
  let chunks : Array OneHotChunkSpec := #[⟨addr,2⟩,⟨addr+4,2⟩,⟨addr+8,1⟩]
  modify fun t => {t with onehotChunks := chunks, numHints := 3234}
  -- Pin the selector to the decoded cycle. This also excludes 24..31.
  let mut eq := (Array.range 24).map fun i => (sel+i,i.toInt8)
  for c in chunks, scale in #[1,4,16] do
    for v in [:2^c.logWidth.toNat] do
      eq := eq.push (c.baseWire+v,-(v*scale).toInt8)
  row eq
  return (⟨0,chunks,starts,ends⟩,out)

def keccak : SrelBundle × Array Wire :=
  let ((region,out),t) := keccakProgram.run (startTable "keccak_round" 3224 1600)
  ({name := "keccak", tables := #[t], hotwire := some ⟨#[region],#[],#[]⟩},out)

end Build
end Spliff.Srel

namespace Spliff.Srel
set_option autoImplicit false

/-! ## Unrolled bit-plane kernels

Each invocation handles up to 32 independent rows. Public inputs, hints,
wires and active masks are disjoint arrays, with one contiguous group of
planes per invocation. Dispatch one GPU thread per group. -/
namespace Codegen
inductive Target where
  | rust | cuda | metal | glsl
  deriving BEq

private def headText : Target → String
  | .rust => r#"#[inline(always)]
fn maj(a:u32, b:u32, c:u32) -> u32 { (a & b) ^ ((a ^ b) & c) }
#[inline(always)]
fn xor3(a:u32, b:u32, c:u32) -> u32 { a ^ b ^ c }
"#
  | .cuda => r#"using uint = unsigned int;
__device__ __forceinline__ uint maj(uint a, uint b, uint c) {
  uint r;
  asm("lop3.b32 %0,%1,%2,%3,0xe8;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
__device__ __forceinline__ uint xor3(uint a, uint b, uint c) {
  uint r;
  asm("lop3.b32 %0,%1,%2,%3,0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
}
extern "C" __global__ void srel_eval(uint *w, const uint *p, const uint *h, const uint *masks) {
  uint g = blockIdx.x * blockDim.x + threadIdx.x;
"#
  | .metal => r#"#include <metal_stdlib>
using namespace metal;
inline uint maj(uint a, uint b, uint c) { return (a & b) ^ ((a ^ b) & c); }
inline uint xor3(uint a, uint b, uint c) { return a ^ b ^ c; }
kernel void srel_eval(device uint *w [[buffer(0)]], device const uint *p [[buffer(1)]],
  device const uint *h [[buffer(2)]], device const uint *masks [[buffer(3)]],
  uint g [[thread_position_in_grid]]) {
"#
  | .glsl => r#"#version 450
layout(local_size_x=1) in;
layout(std430,binding=0) buffer Wires { uint w[]; };
layout(std430,binding=1) readonly buffer PublicInputs { uint p[]; };
layout(std430,binding=2) readonly buffer Hints { uint h[]; };
layout(std430,binding=3) readonly buffer Masks { uint masks[]; };
uint maj(uint a, uint b, uint c) { return (a & b) ^ ((a ^ b) & c); }
uint xor3(uint a, uint b, uint c) { return a ^ b ^ c; }
void main() {
  uint g = gl_GlobalInvocationID.x;
"#

private def ref (target : Target) (arr : String) (i : Nat) :=
  if target == .rust then s!"{arr}[{i}]" else s!"{arr}[b{arr}+{i}u]"

private def assign (target : Target) (d : Wire) (rhs : String) :=
  s!"  {ref target "w" d} = {rhs};\n"

private def stmt (target : Target) (op : BitSliceOp) : String :=
  let w := ref target "w"
  let put := assign target
  let maj := fun a b c : String => s!"maj({a}, {b}, {c})"
  let xor3 := fun a b c : String => s!"xor3({a}, {b}, {c})"
  match op with
  | .hint d i => put d s!"{ref target "h" i} & live"
  | .and d a b => put d s!"{w a} & {w b}"
  | .xor d a b => put d s!"{w a} ^ {w b}"
  | .not d a => put d s!"live ^ {w a}"
  | .maj3 d a b c => put d (maj (w a) (w b) (w c))
  | .popCount d v => Id.run do
    -- Keep all intermediate planes local until every source has been read.
    let decl := if target == .rust then "let " else "uint "
    let n := popcountWidth v.size
    let mut bits := Array.replicate n (w 0)
    let mut body := "  {\n"
    for i in [:v.size] do
      let mut carry := w v[i]!
      for j in [:n] do
        let x := bits[j]!
        let sum := s!"s{i}_{j}"
        let next := s!"c{i}_{j}"
        body := body ++ s!"    {decl}{sum} = {x} ^ {carry};\n"
        if j+1 < n then body := body ++ s!"    {decl}{next} = {x} & {carry};\n"
        carry := next
        bits := bits.set! j sum
    for j in [:n] do body := body ++ put (d+j) bits[j]!
    return body ++ "  }\n"
  | .skipAdd lo hi v =>
    let (x,y) := if v[0] == v[1] && v[2] == v[3] && v[4] == v[5] && v[6] == 0 then
        (xor3 (w v[0]) (w v[2]) (w v[4]), maj (w v[0]) (w v[2]) (w v[4]))
      else skip maj xor3 (v.map w)
    if v.toArray.contains lo then
      let tmp := if target == .rust then "let sum = " else "uint sum = "
      "  { " ++ tmp ++ x ++ ";\n" ++ put hi y ++ put lo "sum" ++ "  }\n"
    else put lo x ++ put hi y

private def args := "(w: &mut [u32], p: &[u32], h: &[u32], live: u32)"

def emit (target : Target) (t : TableSpec) : Option String := do
  guard (checkSchedule t)
  let mut code := headText target
  let mut body := ""
  let mut calls := ""
  if target != .rust then
    code := code ++ s!"  uint live = masks[g];\n  uint bw = g*{t.numWires}u;\n" ++
      s!"  uint bp = g*{t.publicTies}u;\n  uint bh = g*{t.numHints}u;\n"
  body := body ++ assign target 0 "0" ++ assign target 1 "live"
  for i in [:t.publicTies] do
    body := body ++ assign target (2+i) s!"{ref target "p" i} & live"
  for op in t.forwardSchedule, i in [:t.forwardSchedule.size] do
    body := body ++ stmt target op
    if target == .rust && i%256 == 255 then
      let f := s!"part_{i/256}"
      code := code ++ "#[allow(unused_variables)]\nfn " ++ f ++ args ++ " {\n" ++ body ++ "}\n"
      calls := calls ++ s!"  {f}(w, p, h, live);\n"
      body := ""
  if target == .rust then
    code := code ++ "pub fn srel_eval" ++ args ++ " {\n" ++ calls
  return code ++ body ++ "}\n"

end Codegen

def emitRustBitSlice := Codegen.emit .rust
def emitCudaLop3 := Codegen.emit .cuda
def emitMetal := Codegen.emit .metal
def emitGlsl := Codegen.emit .glsl

end Spliff.Srel

namespace Spliff.Srel.Emit
open Circuits
set_option autoImplicit false

private def require (ok : Bool) (msg : String) : IO Unit :=
  unless ok do throw (IO.userError msg)

private def bits (n : Nat) (f : Nat → Bool) := (Array.range n).map f

private def check (t : TableSpec) (pub hints : Array Bool) : IO Unit := do
  require (checkForwardSatisfiesMatrix t pub hints) s!"{t.name}: matrix or known answer"
  require (!checkForwardSatisfiesMatrix t (pub.set! 0 (!pub[0]!)) hints)
    s!"{t.name}: unconstrained output"

/-- Keccak-f[1600] applied to the all-zero state, lanes x+5*y. -/
private def zeroPermutation : Array Nat := #[
  0xf1258f7940e1dde7, 0x84d5ccf933c0478a, 0xd598261ea65aa9ee, 0xbd1547306f80494d,
  0x8b284e056253d057, 0xff97a42d7f8e6fd4, 0x90fee5a0a44647c4, 0x8c5bda0cd6192e76,
  0xad30a6f71b19059c, 0x30935ab7d08ffc64, 0xeb5aa93f2317d635, 0xa9a6e6260d712103,
  0x81a57c16dbcf555f, 0x43b831cd0347c826, 0x01f22f1a11a5569f, 0x05e5635a21d9ae61,
  0x64befef28cc970f2, 0x613670957bc46611, 0xb87c5a554fd00ecb, 0x8c3ee88a1ccf32c8,
  0x940c7922ae3a2614, 0x1841f924a2c509e4, 0x16f53526e70465c2, 0x75f644e97f30a13b,
  0xeaf1ff7b5ceca249]

private def checkKeccak (t : TableSpec) (hw : HotwireLinkSpec) (out : Array Wire) : IO Unit := do
  let some link := hw.regions[0]? | throw (IO.userError "missing Keccak region")
  let zero := Array.replicate 1600 false
  let mut state := zero
  let mut prev := zero ++ bits 24 (· == 0)
  for r in [:24] do
    let head := state ++ bits 24 (· == r)
    let ptr := bits 4 (· == r%4) ++ bits 4 (· == r/4%4) ++ bits 2 (· == r/16)
    let some w := runForward t zero (head ++ zero ++ ptr) | throw (IO.userError "Keccak schedule")
    state := out.map fun i => w[i]!
    let pub := if r == 23 then bits 1600 (unpack zeroPermutation 64) else zero
    let hints := head ++ state ++ ptr
    check t pub hints
    let some actual := runForward t pub hints | throw (IO.userError "Keccak row")
    require (prev == link.startWires.map (fun i => actual[i]!)) s!"Keccak link {r}"
    prev := link.endWires.map fun i => actual[i]!
  require (prev == zero ++ bits 24 (· == 0)) "Keccak cycle closure"

private def write (dir : System.FilePath) (kernels : Option System.FilePath)
    (s : SrelBundle) (stem := s.name) : IO Unit := do
  let some bytes := checkedEncode s | throw (IO.userError s!"{s.name}: round trip")
  IO.FS.writeBinFile (dir / (stem ++ ".srel")) bytes
  for t in s.tables do
    IO.println s!"{s.name}/{t.name}: {t.numWires} wires, {t.constraints.size} equations, {t.onehotChunks.size} one-hot chunks"
    if let some dst := kernels then
      for (ext,gen) in [("rs",emitRustBitSlice),("cu",emitCudaLop3),
          ("metal",emitMetal),("comp",emitGlsl)] do
        let some code := gen t | throw (IO.userError s!"{t.name}: code generation")
        IO.FS.writeFile (dst / (t.name ++ "." ++ ext)) code

private def circuit (dir : System.FilePath) (kernels : Option System.FilePath)
    (name : String) (d : ConeDesc) (width : Nat)
    (cases : List ((Nat → Bool) × Array Nat)) : IO Unit := do
  let t ← IO.ofExcept (Build.lower d.key d)
  for (input,expected) in cases do
    check t (bits (width*expected.size) (unpack expected width)) (bits d.inputs input)
  write dir kernels {name, tables := #[t]}

private def selfTest : IO Unit := do
  let t : TableSpec := {
    name := "test", numWires := 5, publicTies := 1
    forwardSchedule := #[.not 4 2, .and 3 4 1],
    onehotChunks := #[⟨2,1⟩], constraints := #[⟨#[(3,1)],.product 4 1⟩] }
  let gate : SparseRow := ⟨#[(3,1)],.bilinearProduct #[(1,1),(2,-1)] #[(1,1)]⟩
  let productTable := {t with constraints := #[gate]}
  require (checkForwardSatisfiesMatrix productTable #[true] #[] &&
    checkForwardSatisfiesMatrix productTable #[false] #[] &&
    (checkedEncode {name := "product", tables := #[productTable]}).isSome)
    "bilinear product"
  require (!checkRow #[false,true] ⟨#[],.bilinearProduct #[(1,2)] #[]⟩ &&
    !checkRow #[false,true] ⟨#[],.bilinearProduct #[] #[(2,0)]⟩)
    "invalid factor"
  let valid := fun (ops : Array BitSliceOp) => checkSchedule {t with forwardSchedule := ops}
  require (checkForwardSatisfiesMatrix t #[true] #[]) "out-of-order wire numbers"
  require (!valid #[.not 4 2, .not 4 2, .not 3 2] && !valid #[.not 3 4, .not 4 2] &&
    !valid #[.and 3 1 1] && !valid #[.hint 3 0, .not 4 2] &&
    !valid #[.not 2 1, .not 4 2, .not 3 1] &&
    !valid #[.skipAdd 3 3 #v[1,1,1,1,1,1,1], .not 4 1]) "invalid SSA accepted"
  let scratch : TableSpec := {
    name := "temporary", numWires := 4
    forwardSchedule := #[.xor 2 1 0,.skipAdd 2 3 #v[2,2,1,1,0,0,0],.xor 2 0 0]
    constraints := #[⟨#[(3,1),(1,-1)],.linear⟩,⟨#[(2,1)],.linear⟩] }
  require (checkForwardSatisfiesMatrix scratch #[] #[] &&
    !checkSchedule {scratch with constraints := #[]}) "unbound scratch"
  let full : SrelBundle := {
    name := "λ", tables := #[t]
    shoutRoms := #[⟨"R",1,#[#[10,-20]],0,t.onehotChunks,42⟩]
    twistMemories := #[⟨"M",5,2,0,t.onehotChunks,#[(2,-9223372036854775808),(3,7)]⟩]
    hotwire := some ⟨#[⟨0,t.onehotChunks,#[2],#[3]⟩],#[⟨0,0,1⟩],#[]⟩ }
  let some bs := checkedEncode full | throw (IO.userError "full SREL round trip")
  require ((decodeSrel (bs.push 0)).isNone && (decodeSrel (bs.extract 0 (bs.size-1))).isNone &&
    (decodeSrel (bs.set! 12 255)).isNone && (decodeSrel (bs.set! 4 2)).isNone)
    "malformed frame accepted"
  for id in [35*2^24,2^32-1] do
    let bad := {t with constraints := #[⟨#[(id,1)],.weighted⟩]}
    require ((encodeSrel {full with tables := #[bad]}).isNone) "invalid weight"
  require ((encodeSrel {full with tables := #[{t with numHints := 2^32}]}).isNone)
    "oversized u32 accepted"

def run (dir : System.FilePath) (kernels : Option System.FilePath) : IO Unit := do
  selfTest
  IO.FS.createDirAll dir
  if let some path := kernels then IO.FS.createDirAll path
  let emit := circuit dir kernels
  for (name,t,model,kat,answer) in
      [("sha256",Weighted.sha256,sha256CompactReference,(shaShape "abc").sample,abc),
       ("blake3",Weighted.blake3,blake3Reference,blake3KatInput,blake3KatHash)] do
    check t (bits 256 (unpack answer 32)) (bits 768 kat)
    for input in [(shaShape "").sample,fun _ => false,fun _ => true,fun i => i % 7 < 3] do
      check t (bits 256 (unpack (model input) 32)) (bits 768 input)
    write dir kernels {name, tables := #[t]}
  emit "simon128" (ConeDesc.ofMachine "simon128" (simonRun plain).2) 64 [(plain,cipher)]
  let input := unpack #[0xffffffffffffffff,0x123456789abcdef,0x7777777777777777] 64
  -- Retain the certified mul-add-xor regression independently of the guest.
  let alu ← IO.ofExcept (Build.lower rvKey (ConeDesc.ofMachine rvKey (rvRun input).2))
  check alu (bits 64 (unpack #[0x7777776864606467] 64)) (bits 192 input)
  check alu (bits 64 (unpack #[rvReference 5 7 11] 64)) (bits 192 (unpack #[5,7,11] 64))
  let code ← IO.FS.readBinFile "../crates/spliff-apps/guest/sha256_guest.bin"
  let some vm := Vm.rv64im code | throw (IO.userError "bad RV64IM image")
  require (Vm.checkTables vm) "RV64IM schedule or address row"
  write dir kernels vm "rv64im"
  let (s,out) := Build.keccak
  let some t := s.tables[0]? | throw (IO.userError "missing Keccak table")
  let some hw := s.hotwire | throw (IO.userError "missing Keccak links")
  checkKeccak t hw out
  write dir kernels s
  let path := (← IO.FS.realPath dir) / "osaka_evm.srel"
  for args in [#["build","ZkEvm"],#["env","lean","--run","EmitOsakaSrel.lean",path.toString]] do
    let child ← IO.Process.spawn {cmd := "lake", args, cwd := some "../apps/evm-block/lean"}
    require ((← child.wait) == 0) "Osaka emission failed"

end Spliff.Srel.Emit

def main (args : List String) : IO Unit := do
  match args with
  | [] => Spliff.Srel.Emit.run "../srel" none
  | [dir] => Spliff.Srel.Emit.run dir none
  | [dir,kernels] => Spliff.Srel.Emit.run dir (some kernels)
  | _ => throw (IO.userError "usage: lean --run Spliff/Srel.lean [output-dir [kernel-dir]]")
