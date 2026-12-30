import Spliff.Srel.Codec
import Spliff.Blake3

/-! Weighted SHA-256 and BLAKE3 compression, in the order used by
    spliff-apps/src/hashes/compact.rs. The executable plane of a bit
    may be temporary. Only its affine expansion enters the matrix. -/
namespace Spliff.Srel.Weighted
open Build
set_option autoImplicit false

abbrev Terms := Array (Wire × Int8)

structure Bit where
  plane : Wire
  terms : Terms
  deriving Inhabited

abbrev Word := Array Bit

def physical (w : Wire) : Bit := ⟨w,#[(w,1)]⟩
def constant (x : Nat) : Word := (Array.range 32).map fun i => physical (x.testBit i).toNat
def source (i : Nat) : Word := (Array.range 32).map fun j => physical (258+32*i+j)
def tmp (i : Nat) := 1026+i

private def wire : Gen Wire := do
  let d := (← get).numWires
  modify fun t => { t with numWires := d+1 }
  return d

private def op (instr : BitSliceOp) : Gen Unit :=
  modify fun t => { t with forwardSchedule := t.forwardSchedule.push instr }

private def row (kind : RowKind) (terms : Terms) : Gen Unit :=
  modify fun t => { t with constraints := t.constraints.push ⟨terms,kind⟩ }

private def product (a b : Wire) : Gen Wire := do
  let d ← wire
  op (.and d a b)
  row (.product a b) #[(d,1)]
  return d

private def full (lo hi a b c : Wire) : Gen Unit :=
  op (.skipAdd lo hi #v[a,a,b,b,c,c,0])

/-- The doubled seven-input gate computes the two bits of a full adder. -/
theorem full_sum (a b c : Bool) :
    let n := a.toNat + b.toNat + c.toNat
    (2*n / 2 % 2) + 2 * (2*n / 4) = n := by
  decide +revert +kernel

/-- High-byte shift limit, shared with the SREL encoder and Rust SparseRow. -/
abbrev MAX_SHIFT : Nat := 45

def packTerm (i : Wire) (k : Int8) (j : Nat) : Wire × Int8 := (i + 2^24*j,k)

theorem packTerm_spec (i j : Nat) (k : Int8) (hi : i < 2^24) (hj : j ≤ MAX_SHIFT) :
    let id := (packTerm i k j).1
    id < 2^32-1 ∧ id % 2^24 = i ∧ id / 2^24 = j := by
  unfold MAX_SHIFT at hj
  change i + 16777216*j < 4294967295 ∧
    (i + 16777216*j) % 16777216 = i ∧ (i + 16777216*j) / 16777216 = j
  omega

/-- A weighted row fixes both the low word and the overflow, including
    when the low word is supplied by the public statement. -/
theorem weighted_sum_iff (total result overflow : Int) (lo : 0 ≤ result)
    (hi : result < 2^32) :
    total - result - 2^32 * overflow = 0 ↔
      result = total % (2^32) ∧ overflow = total / (2^32) := by
  omega

/-- Each serial addition contributes exactly one carry of weight 2^32.
    Keep the population of these carries, including both overflow bits
    of SkipAdd when summing six or seven words. -/
private def sum (xs : Array Word) (out : Option Wire := none) : Gen Word := do
  let n := xs.size-1
  let mut terms := #[]
  let mut carry := Array.replicate 7 0
  let mut result := #[]
  for j in [:32] do
    let dst ← match out with
      | none => wire
      | some base => pure (base+j)
    let mut a := xs[0]![j]!.plane
    for i in [:n] do
      let lo := if i+1 == n && out.isNone then dst else tmp 0
      let hi := tmp (i+1)
      full lo hi a xs[i+1]![j]!.plane carry[i]!
      a := lo
      carry := carry.set! i hi
    for w in xs do
      for (i,k) in w[j]!.terms do terms := terms.push (packTerm i k j)
    terms := terms.push (packTerm dst (-1) j)
    result := result.push (physical dst)
  let lo ← wire
  if n ≤ 3 then
    let hi ← if n == 1 then pure (tmp 0) else wire
    full lo hi carry[0]! carry[1]! carry[2]!
    if n > 1 then terms := terms.push (packTerm hi (-1) 33)
  else
    let x ← wire
    let y ← wire
    op (.skipAdd x y (Vector.ofFn fun i => carry[i.val]!))
    let mut a := carry[0]!
    for i in [1:n] do
      let dst := if i+1 == n then lo else tmp 0
      op (.xor dst a carry[i]!)
      a := dst
    terms := terms.push (packTerm x (-1) 33) |>.push (packTerm y (-1) 34)
  row .weighted (terms.push (packTerm lo (-1) 32))
  return result

private def sigma (x : Word) (u v r : Nat) (shift : Bool) (start : Nat) : Gen Word := do
  let mut word := #[]
  for i in [:32] do
    let a := x[(i+u)%32]!.plane
    let b := x[(i+v)%32]!.plane
    let c := if shift && i+r ≥ 32 then 0 else x[(i+r)%32]!.plane
    let d := tmp (start+i)
    let m ← wire
    full d m a b c
    let terms : Terms := #[(a,1),(b,1),(c,1),(m,-2)]
    row .affineBit terms
    word := word.push (Bit.mk d terms)
  return word

private def sha : Gen Unit := do
  let mut m := (Array.range 16).map fun i => source (8+i)
  for i in [16:64] do
    let s ← sigma m[i-15]! 7 18 3 true 8
    let t ← sigma m[i-2]! 17 19 10 true 40
    m := m.push (← sum #[m[i-16]!,s,m[i-7]!,t])
  let mut v := (Array.range 8).map source
  for k in Circuits.rc, w in m do
    let s ← sigma v[4]! 6 11 25 false 8
    let t ← sigma v[0]! 2 13 22 false 40
    let mut maj := #[]
    for i in [:32] do
      let a := v[0]![i]!.plane
      let b := v[1]![i]!.plane
      let c := v[2]![i]!.plane
      let d ← wire
      op (.maj3 d a b c)
      row .affineBit #[(a,1),(b,1),(c,1),(d,-2)]
      maj := maj.push (physical d)
    let mut ch := #[]
    for i in [:32] do
      let e := v[4]![i]!.plane
      let f := v[5]![i]!.plane
      let g := v[6]![i]!.plane
      let ef ← product e f
      let eg ← product e g
      let d := tmp (72+i)
      op (.xor (tmp 0) e g)
      op (.maj3 d f g (tmp 0))
      ch := ch.push (Bit.mk d #[(g,1),(ef,1),(eg,-1)])
    let base := #[v[7]!,s,ch,constant k,w]
    let a ← sum (base ++ #[t,maj])
    let e ← sum (base.push v[3]!)
    v := #[a,v[0]!,v[1]!,v[2]!,e,v[4]!,v[5]!,v[6]!]
  for i in [:8] do
    let _ ← sum #[source i,v[i]!] (some (2+32*i))

private def parity (a b : Bit) (plane : Wire) : Gen Bit := do
  let x := a.plane
  let y := b.plane
  let mut terms := a.terms ++ b.terms
  if x == 0 || y == 0 then
    terms := terms.filter fun t => t.1 != 0
  else if x == 1 || y == 1 then
    let old := if x == 1 then b else a
    terms := (old.terms.map fun (w,k) => (w,-k)).push (1,1)
  else
    let dst ← wire
    op (.and dst x y)
    terms := terms.push (dst,-2)
    row .affineBit terms
  op (.xor plane x y)
  return ⟨plane,terms⟩

private def rotate (v : Array Word) (i j r : Nat) : Gen Word := do
  let start := 8 + (i/8*4+i%4)*32
  let mut w := #[]
  for k in [:32] do
    let old := v[i]![k]!
    let d := if tmp 0 ≤ old.plane && old.plane < tmp 264 then old.plane else tmp (start+k)
    w := w.push (← parity old v[j]![k]! d)
  return (Array.range 32).map fun k => w[(k+r)%32]!

private def blake : Gen Unit := do
  let mut v := (Array.range 8).map source ++ (Circuits.iv.extract 0 4).map constant ++
    #[0,0,64,11].map constant
  let mut m := (Array.range 16).map fun i => source (i+8)
  for _ in [:7] do
    for i in [:8] do
      let a := i%4
      let b := 4+(a+i/4)%4
      let c := 8+(a+2*(i/4))%4
      let d := 12+(a+3*(i/4))%4
      for (k,p,q) in [(0,16,12),(1,8,7)] do
        v := v.set! a (← sum #[v[a]!,v[b]!,m[2*i+k]!])
        v := v.set! d (← rotate v d a p)
        v := v.set! c (← sum #[v[c]!,v[d]!])
        v := v.set! b (← rotate v b c q)
    m := (Array.range 16).map fun i => m[Circuits.Blake3.perm i]!
  for i in [:256] do
    let bit ← parity v[i/32]![i%32]! v[8+i/32]![i%32]! (tmp 0)
    row .linear (bit.terms.push (2+i,-1))

private def build (name : String) (temps : Nat) (body : Gen Unit) : TableSpec :=
  let t := startTable (name ++ "-weighted") 768 256
  let program : Gen Unit := do
    body
    for i in [:temps] do
      op (.xor (tmp i) 0 0)
      row .linear #[(tmp i,1)]
  (program.run {t with numWires := tmp temps}).2

def sha256 := build "sha256" 104 sha
def blake3 := build "blake3" 264 blake

end Spliff.Srel.Weighted
