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

/-- The six-link multiplier and the ripple-based descriptor accept
exactly the same results for the MUL, ADD, XOR basic block. -/
theorem rv64im_rows_iff_cone (x y z result : UInt64) :
    Vm.MulAddXorRows x y z result ↔ Circuits.RvAccepts x y z result :=
  (Vm.mulAddXorRows_iff ..).trans (Circuits.rv64im_uint64_iff ..).symm

namespace Weighted
open Circuits.Blake3 (W)

/-- Each serial adder consumes the preceding low word and retains its
own carry. This groups the bit-sliced schedule by adder instead of column. -/
def serial (x : W) : List W → W × List Bool
  | [] => (x,[])
  | y :: ys =>
    let r := Vm.ripple32 x y
    let tail := serial r.1 ys
    (tail.1, r.2 :: tail.2)

private theorem serial_spec (x : W) (xs : List W) :
    let r := serial x xs
    r.1.toNat + 2^32 * (r.2.map Bool.toNat).sum = ((x::xs).map BitVec.toNat).sum ∧
      (r.2.map Bool.toNat).sum ≤ xs.length := by
  induction xs generalizing x with
  | nil => simp [serial]
  | cons y ys ih =>
    have rest := ih (Vm.ripple32 x y).1
    have step := Vm.ripple32_spec x y
    have := (Vm.ripple32 x y).2.toNat_le
    simp only [serial,List.map_cons,List.sum_cons,List.length_cons] at rest ⊢
    omega

/-- The final word and population of the serial SkipAdd carries are
uniquely fixed by the integer equation, including for public outputs. -/
theorem serial_iff (x : W) (xs : List W) (out : W) (overflow : Nat) :
    let r := serial x xs
    (↑((x::xs).map BitVec.toNat).sum : Int) - out.toNat - 2^32 * overflow = 0 ↔
      out = r.1 ∧ overflow = (r.2.map Bool.toNat).sum := by
  have := (serial_spec x xs).1
  have := out.isLt
  have := (serial x xs).1.isLt
  dsimp only
  rw [← BitVec.toNat_inj]
  omega

theorem byteCarries_iff_serial (n : Nat) (x : W) (xs : List W) (out : W)
    (arity : xs.length + 1 ≤ 2^n) :
    ByteCarries n (x::xs) out ↔ out = (serial x xs).1 := by
  rw [← sumRow_iff_byteCarries n (x::xs) out arity]
  simp only [SumRow,Circuits.Compact.weight_bits _ _ (BitVec.isLt _)]
  constructor
  · rintro ⟨c,h⟩
    exact ((serial_iff x xs out c.toNat).mp h).1
  · intro h
    have bound := (serial_spec x xs).2
    let c := ((serial x xs).2.map Bool.toNat).sum
    have hc : c < 2^n := Nat.lt_of_le_of_lt bound arity
    exact ⟨BitVec.ofNatLT c hc, (serial_iff x xs out c).mpr ⟨h,rfl⟩⟩

end Weighted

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
  let d ← emit (fun d => .skipAdd d (d+1) (fullInputs a b c 0)) 2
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

/-- Recover the product from the low bit and carry of the keyed sum. -/
theorem simonBit_iff (x y b z key dst m : Bool) :
    let k : Int := if key then -2 else 2
    let p := (x.toNat : Int) + y.toNat + k*b.toNat + k*z.toNat -
      k*dst.toNat - 2*k*m.toNat - (if key then 2 else 0)
    (p = 0 ∨ p = 1) ↔
      (dst.toNat : Int) + 2*m.toNat = (b.toNat : Int) + z.toNat + ((x && y) ^^ key).toNat := by
  decide +revert +kernel

private def simonProgramCompact : Gen Unit := do
  let tmp := 258
  modify fun t => {t with numWires := tmp+1}
  let mut a := (Array.range 64).map fun i => 130+i
  let mut b := (Array.range 64).map fun i => 194+i
  for key in Circuits.keys, r in [:68] do
    let mut next := #[]
    for j in [:64] do
      let x := a[(j+63)%64]!
      let y := a[(j+56)%64]!
      let z := a[(j+62)%64]!
      let w := (← get).numWires
      let dst := if r < 66 then w else 2+64*(67-r)+j
      let carry := if r < 66 then w+1 else w
      let flip := key.testBit j
      modify fun t => {t with numWires := carry+1, forwardSchedule := t.forwardSchedule.push (.and tmp x y)}
      if flip then modify fun t => {t with forwardSchedule := t.forwardSchedule.push (.not tmp tmp)}
      let op := BitSliceOp.skipAdd (if r < 66 then dst else tmp) carry (fullInputs b[j]! z tmp 0)
      modify fun t => {t with forwardSchedule := t.forwardSchedule.push op}
      let k : Int8 := if flip then -2 else 2
      let ts := #[(x,1),(y,1),(b[j]!,k),(z,k),(dst,-k),(carry,-2*k)]
      row (if flip then ts.push (1,-2) else ts) .affineBit
      next := next.push dst
    b := a
    a := next
  modify fun t => {t with forwardSchedule := t.forwardSchedule.push (.xor tmp 0 0)}
  row #[(tmp,1)]

def simonCompact := (simonProgramCompact.run (startTable "simon128" 128 128)).2

/-! ## Keccak-f[1600]

One permutation is a chain of 24 rows. Hints are the input state, 24
round selectors and the cycle pointer in 2+2+1 bits.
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

private def scratchOp (instr : BitSliceOp) : Gen Unit :=
  modify fun t => { t with forwardSchedule := t.forwardSchedule.push instr }

/-- A subset sum of one-hot indicators equals their XOR. -/
private def selected (tmp : Wire) (xs : Array Wire) : Gen Wire := do
  let mut v := 0
  for x in xs do
    if v == 0 then v := x
    else
      scratchOp (.xor tmp v x)
      v := tmp
  return v

private def keccakRound (base tmp : Wire) : Gen (Array Wire) := do
  let input := fun p i => base+64*p+i
  let mut col := #[]
  for x in [:5] do
    for i in [:64] do
      let bits := (Array.range 5).map fun y => input (x+5*y) i
      let d ← emit (fun d => .skipAdd d (d+1) (Vector.ofFn fun j => bits.getD j.val 0)) 2
      let mut v := bits[0]!
      for j in [1:4] do
        scratchOp (.xor tmp v bits[j]!)
        v := tmp
      let parity ← emit (.xor · v bits[4]!)
      row (bits.map (·,1) ++ #[(parity,-1),(d,-2),(d+1,-4)])
      col := col.push parity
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
      let x := lane p i
      let y := lane (p+1) i
      let z := lane (p+2) i
      scratchOp (.not tmp y)
      scratchOp (.and tmp tmp z)
      let mut bits := #[]
      if p == 0 then
        for r in [:24] do
          if keccakRC[r]!.toNat.testBit i then bits := bits.push (base+1600+r)
      let rc ← selected (tmp+1) bits
      let w ← emit (fun w => .skipAdd w (w+1) (fullInputs x tmp rc 0)) 2
      -- w + 2m - x - rc is the χ product. Checking its parity
      -- against (1-y) and z pins the product and both adder outputs.
      row (#[(1,1),(y,-1),(z,1),(w,-2),(w+1,-4),(x,2)] ++ bits.map (·,2)) .affineBit
      out := out.push w
  return out

private def roundDigit (tmp sel offset bit : Nat) : Gen Wire := do
  let ids := ((Array.range 24).filter fun r => ((r+offset)%24).testBit bit).map (sel+·)
  let sum ← selected tmp ids
  let d ← emit (.xor · sum 0)
  row ((ids.map (·,1)).push (d,-1))
  return d

private def keccakProgram : Gen (Region × Array Wire) := do
  let base := 1602
  let sel := base+1600
  let tmp := (← get).numWires
  modify fun t => {t with numWires := tmp+2}
  row (((Array.range 24).map fun i => (sel+i,1)).push (1,-1))
  let out ← keccakRound base tmp
  let prev ← inv sel
  let mut starts := #[]
  let mut ends := #[]
  for i in [:1600] do
    let a := base+i
    let u := out[i]!
    let pub := 2+i
    let first ← emit (fun w => .skipAdd tmp w (fullInputs a prev 0 0))
    row #[(a,1),(prev,1),(first,-2)] .affineBit
    row #[(u,1),(sel+23,1),(pub,-2)] .affineBit
    let last ← emit (.xor · u pub)
    row #[(u,1),(pub,-1),(last,-1)]
    starts := starts.push first
    ends := ends.push last
  -- Five bits distinguish all 24 phases and wrap 23 back to zero.
  for i in [:5] do
    starts := starts.push (← roundDigit tmp sel 0 i)
    ends := ends.push (← roundDigit tmp sel 1 i)
  let addr := (← get).numWires
  for i in [:10] do
    let _ ← emit (.hint · (1624+i))
  let chunks : Array OneHotChunkSpec := #[⟨addr,2⟩,⟨addr+4,2⟩,⟨addr+8,1⟩]
  modify fun t => {t with onehotChunks := chunks, numHints := 1634}
  -- Pin the selector to the decoded cycle. This also excludes 24..31.
  let mut eq := (Array.range 24).map fun i => (sel+i,i.toInt8)
  for c in chunks, scale in #[1,4,16] do
    for v in [:2^c.logWidth.toNat] do
      eq := eq.push (c.baseWire+v,-(v*scale).toInt8)
  row eq
  for d in [tmp,tmp+1] do
    scratchOp (.xor d 0 0)
    row #[(d,1)]
  return (⟨0,chunks,starts,ends⟩,out)

def keccak : SrelBundle × Array Wire :=
  let ((region,out),t) := keccakProgram.run (startTable "keccak_round" 1624 1600)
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

/-! ### Certified emission

A case supplies public ties and hints to the *same table* that will be
encoded. Include a negative test for each case, changing a public bit,
an address selector, or a fixed opcode bit. These are local executions.
In particular the VM rows do not assert that the guest trace is valid. -/

structure Example where
  pub : Array Bool
  hints : Array Bool
  deriving Inhabited

private def Example.mutate (e : Example) (t : TableSpec) : Example :=
  if !e.pub.isEmpty then {e with pub := e.pub.set! 0 (!e.pub[0]!)}
  else
    let i := (t.onehotChunks[0]?.map (·.baseWire - 2)).getD 0
    {e with hints := e.hints.set! i (!e.hints[i]!)}

private def Example.test (t : TableSpec) (e : Example) : Bool :=
  let bad := e.mutate t
  checkForwardSatisfiesMatrix t e.pub e.hints &&
    !checkForwardSatisfiesMatrix t bad.pub bad.hints

/-- A positive execution and a refuted mutation. The witness satisfies
the integer interpretation of each emitted row, including weighted rows. -/
def Satisfies (t : TableSpec) (e : Example) : Prop :=
  checkForwardSatisfiesMatrix t e.pub e.hints = true ∧
  checkForwardSatisfiesMatrix t (e.mutate t).pub (e.mutate t).hints = false ∧
  ∃ w, runForward t e.pub e.hints = some w ∧
    w.size = t.numWires ∧ w[0]! = false ∧ w[1]! = true ∧
    (∀ i, i < e.pub.size → w[2+i]! = e.pub[i]!) ∧
    (∀ i (h : i < t.onehotChunks.size), OneHotAt w t.onehotChunks[i]) ∧
    (∀ i (h : i < t.constraints.size), RowSatisfied w t.constraints[i])

structure Plan where
  bundle : SrelBundle
  cases : TableSpec → List Example

def Plan.check (p : Plan) : Bool :=
  !p.bundle.tables.isEmpty && p.bundle.tables.all fun t =>
    let es := p.cases t
    !t.constraints.isEmpty && !es.isEmpty && es.all (Example.test t)

def Plan.encode (p : Plan) : Option ByteArray :=
  if p.check then checkedEncode p.bundle else none

def Plan.Correct (p : Plan) (bytes : ByteArray) : Prop :=
  decodeSrel bytes = some p.bundle ∧ p.bundle.WellFormed ∧
  p.bundle.tables.isEmpty = false ∧
  ∀ t ∈ p.bundle.tables, t.constraints.isEmpty = false ∧
    (p.cases t).isEmpty = false ∧ ∀ e ∈ p.cases t, Satisfies t e

theorem Plan.encode_correct {p : Plan} {bytes : ByteArray} (h : p.encode = some bytes) :
    p.Correct bytes := by
  unfold Plan.encode at h
  split at h
  · rename_i checked
    have dec := (checkedEncode_roundtrip h).2
    obtain ⟨hne, tables⟩ := Bool.and_eq_true_iff.mp checked
    refine ⟨dec, (encodeSrel_decodeSrel dec).2, (by simpa using hne), ?_⟩
    rw [Array.all_eq_true] at tables
    intro t ht
    obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.mp ht
    have row := tables i hi
    simp only [Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true] at row
    refine ⟨row.1.1, row.1.2, ?_⟩
    intro e he
    have pass := row.2 e he
    simp only [Example.test, Bool.and_eq_true, Bool.not_eq_true'] at pass
    exact ⟨pass.1, pass.2, (checkForwardSatisfiesMatrix_sem_iff _ _ _).mp pass.1⟩
  · contradiction

private def hashPlan (name : String) (t : TableSpec) (model : (Nat → Bool) → Array Nat)
    (kat : Nat → Bool) (answer : Array Nat) : Plan :=
  let extra : List (Nat → Bool) := [(shaShape "").sample, fun _ => false,
    fun _ => true, fun i => i % 7 < 3]
  let mk := fun input digest => Example.mk (bits 256 (unpack digest 32)) (bits 768 input)
  ⟨{name, tables := #[t]}, fun _ => mk kat answer :: extra.map fun x => mk x (model x)⟩

/-- Local ISA examples use the specialized shift amount or memory lane.
    The exit row supplies the pinned digest and a zero return register. -/
private def vmExample (t : TableSpec) : Example := Id.run do
  if !t.onehotChunks.isEmpty then return ⟨#[], Vm.smokeHints t⟩
  if t.name == "exit" then
    let digest := #[0x241a51831a2ec40f,0x57af8dc2efbf8dab,0x8e249ad33d2032e6,0xd98250da66a4d7d9]
    return ⟨bits 256 (unpack digest 64) ++ bits 2368 (· == 16), bits 9 (fun _ => false)⟩
  for (op,offset) in Vm.kernelKeys do
    if t.name == Vm.kernelName op offset then
      let x := if op == 0x67 then 65536 else if Vm.immediateShift op then 0 else offset
      let z := if op == 0x67 then 65540 else if op == 0x17 then 65536 else 0
      let h := bits t.numHints fun i =>
        if i < 12 then op.testBit i
        else if i < 44 && Vm.immediateShift op then offset.testBit (i-12)
        else if 50 ≤ i && i < 114 then x.testBit (i-50)
        else if 184 ≤ i && i < 248 then z.testBit (i-184)
        else i == 257 && op != 0x67
      return ⟨#[], h⟩
  return ⟨#[], #[]⟩

private def keccakCases (t : TableSpec) (hw : HotwireLinkSpec) (out : Array Wire) : Except String (List Example) := do
  let some link := hw.regions[0]? | throw "missing Keccak region"
  let zero := Array.replicate 1600 false
  let mut rows := #[]
  let mut state := zero
  let mut prev := zero ++ Array.replicate 5 false
  for r in [:24] do
    let head := state ++ bits 24 (· == r)
    let ptr := bits 4 (· == r%4) ++ bits 4 (· == r/4%4) ++ bits 2 (· == r/16)
    let pub := if r == 23 then bits 1600 (unpack zeroPermutation 64) else zero
    let hints := head ++ ptr
    rows := rows.push (Example.mk pub hints)
    let some actual := runForward t pub hints | throw "Keccak row"
    state := out.map fun i => actual[i]!
    unless prev == link.startWires.map (fun i => actual[i]!) do throw s!"Keccak link {r}"
    prev := link.endWires.map fun i => actual[i]!
  unless prev == zero ++ Array.replicate 5 false do throw "Keccak cycle closure"
  return rows.toList

inductive Generator where
  | sha256 | blake3 | simon128 | keccak | rv64im (guest : ByteArray)

def prepare : Generator → Except String Plan
  | .sha256 => .ok (hashPlan "sha256" Weighted.sha256 sha256CompactReference
      (shaShape "abc").sample abc)
  | .blake3 => .ok (hashPlan "blake3" Weighted.blake3 blake3Reference blake3KatInput blake3KatHash)
  | .simon128 =>
    .ok ⟨{name := "simon128", tables := #[Build.simonCompact]}, fun _ =>
      [⟨bits (64*cipher.size) (unpack cipher 64), bits 128 plain⟩]⟩
  | .keccak => do
    let (s,out) := Build.keccak
    let some t := s.tables[0]? | throw "missing Keccak table"
    let some hw := s.hotwire | throw "missing Keccak links"
    let rows ← keccakCases t hw out
    return ⟨s, fun _ => rows⟩
  | .rv64im code => do
    let some vm := Vm.rv64im code | throw "bad RV64IM image"
    return ⟨vm, fun t => [vmExample t]⟩

/-- The only path from a core generator to the file writer. -/
def generate (g : Generator) : Except String (Plan × ByteArray) :=
  match prepare g with
  | .error err => .error err
  | .ok p =>
    match p.encode with
    | none => .error s!"{p.bundle.name}: encoding or matrix check failed"
    | some bytes => .ok (p, bytes)

/-- For all five generators, including any supplied guest, successful
generation gives a well-formed decoded bundle and nonempty forward
executions satisfying every table. This does not quantify over arbitrary
hints or prove functional equivalence to the hash or ISA specification. -/
theorem emitted_bundle_correct (g : Generator) {p : Plan} {bytes : ByteArray}
    (h : generate g = .ok (p, bytes)) :
    prepare g = .ok p ∧ p.Correct bytes := by
  unfold generate at h
  split at h
  · contradiction
  · rename_i plan hp
    split at h
    · contradiction
    · rename_i bs he
      cases h
      exact ⟨hp, Plan.encode_correct he⟩

/-- A consumer decoding emitted bytes obtains a well-formed bundle.
Every table, including ISA kernels with no address selectors, has a
valid schedule and at least one satisfying execution of the right arity. -/
theorem emitted_table_forward_satisfies_matrix (g : Generator) {p : Plan}
    {bytes : ByteArray} (h : generate g = .ok (p, bytes)) :
    ∃ s : SrelBundle, decodeSrel bytes = some s ∧ s.WellFormed ∧ s.tables.isEmpty = false ∧
      ∀ t ∈ s.tables, checkSchedule t = true ∧
        ∃ pub hints : Array Bool, pub.size = t.publicTies ∧ hints.size = t.numHints ∧
          checkForwardSatisfiesMatrix t pub hints = true := by
  obtain ⟨_, dec, wf, ne, tables⟩ := emitted_bundle_correct g h
  refine ⟨p.bundle, dec, wf, ne, ?_⟩
  intro t ht
  obtain ⟨_, present, tested⟩ := tables t ht
  cases casesEq : p.cases t with
  | nil => rw [casesEq] at present; contradiction
  | cons e es =>
    have pass := tested e (by rw [casesEq]; exact .head _)
    obtain ⟨w, hw, _⟩ := pass.2.2
    obtain ⟨pub, hints, schedule, _⟩ := runForward_invariants hw
    exact ⟨schedule, e.pub, e.hints, pub, hints, pass.1⟩

private def write (dir : System.FilePath) (kernels : Option System.FilePath)
    (g : Generator) : IO Unit := do
  let (plan,bytes) ← IO.ofExcept (generate g)
  let s := plan.bundle
  let stem := match g with | .rv64im _ => "rv64im" | _ => s.name
  IO.FS.writeBinFile (dir / (stem ++ ".srel")) bytes
  for t in s.tables do
    IO.println s!"{s.name}/{t.name}: {t.numWires} wires, {t.constraints.size} equations, {t.onehotChunks.size} one-hot chunks"
    if let some dst := kernels then
      for (ext,gen) in [("rs",emitRustBitSlice),("cu",emitCudaLop3),
          ("metal",emitMetal),("comp",emitGlsl)] do
        let some code := gen t | throw (IO.userError s!"{t.name}: code generation")
        IO.FS.writeFile (dst / (t.name ++ "." ++ ext)) code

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
  for id in [(Weighted.MAX_SHIFT+1)*2^24,2^32-1] do
    let bad := {t with constraints := #[⟨#[(id,1)],.weighted⟩]}
    require ((encodeSrel {full with tables := #[bad]}).isNone) "invalid weight"
  require ((encodeSrel {full with tables := #[{t with numHints := 2^32}]}).isNone)
    "oversized u32 accepted"

def run (dir : System.FilePath) (kernels : Option System.FilePath) : IO Unit := do
  selfTest
  IO.FS.createDirAll dir
  if let some path := kernels then IO.FS.createDirAll path
  let emit := write dir kernels
  emit .sha256
  emit .blake3
  emit .simon128
  let input := unpack #[0xffffffffffffffff,0x123456789abcdef,0x7777777777777777] 64
  -- Retain the certified mul-add-xor regression independently of the guest.
  let alu ← IO.ofExcept (Build.lower rvKey (ConeDesc.ofMachine rvKey (rvRun input).2))
  check alu (bits 64 (unpack #[0x7777776864606467] 64)) (bits 192 input)
  check alu (bits 64 (unpack #[rvReference 5 7 11] 64)) (bits 192 (unpack #[5,7,11] 64))
  let code ← IO.FS.readBinFile "../crates/spliff-apps/guest/sha256_guest.bin"
  emit (.rv64im code)
  emit .keccak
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
