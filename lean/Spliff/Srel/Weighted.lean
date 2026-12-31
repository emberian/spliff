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

private def full (lo hi a b c : Wire) : Gen Unit :=
  op (.skipAdd lo hi (fullInputs a b c 0))

/-- The doubled seven-input gate computes the two bits of a full adder. -/
theorem full_sum (a b c : Bool) :
    let n := a.toNat + b.toNat + c.toNat
    (2*n / 2 % 2) + 2 * (2*n / 4) = n := by
  decide +revert +kernel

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

abbrev Column := Nat × List (Wire × Int8)

def packColumns (xs : List Column) : List (Wire × Int8) :=
  xs.flatMap fun (j,ts) => ts.map fun (i,k) => packTerm i k j

/-- All input expansions precede the negative result term in each
column. The overflow ports carry offsets relative to bit 32. -/
def sumColumns (xs : List Word) (dst : Nat → Wire) (high : List (Nat × Wire)) : List Column :=
  (List.range 32).map (fun j =>
    (j,(xs.flatMap fun x => x[j]!.terms.toList) ++ [(dst j,-1)])) ++
  high.map fun (j,i) => (32+j,[(i,(-1 : Int8))])

def packedSumRow (xs : List Word) (dst : Nat → Wire) (high : List (Nat × Wire)) : SparseRow :=
  ⟨(packColumns (sumColumns xs dst high)).toArray,.weighted⟩

/-- Each serial addition contributes exactly one carry of weight 2^32.
    Keep the population of these carries, including both overflow bits
    of SkipAdd when summing up to eight words. -/
private def sum (xs : Array Word) (out : Option Wire := none) (shared : Nat := 0) :
    Gen Word := do
  let n := xs.size-1
  let mut high := []
  let mut carry := (Array.range 7).map fun i => if i < shared then tmp (i+1) else 0
  let mut result := #[]
  for j in [:32] do
    let dst ← match out with
      | none => wire
      | some base => pure (base+j)
    let mut a := if shared == 0 then xs[0]![j]!.plane else tmp (8+j)
    for i in [shared:n] do
      let lo := if i+1 != n then tmp 0 else if out.isSome then tmp 72 else dst
      let hi := tmp (i+1)
      full lo hi a xs[i+1]![j]!.plane carry[i]!
      a := lo
      carry := carry.set! i hi
    result := result.push (physical dst)
  let lo ← wire
  if n ≤ 3 then
    let hi ← if n == 1 then pure (tmp 0) else wire
    full lo hi carry[0]! carry[1]! carry[2]!
    if n > 1 then high := [(1,hi)]
  else
    let x ← wire
    let y ← wire
    op (.skipAdd x y (Vector.ofFn fun i => carry[i.val]!))
    let mut a := carry[0]!
    for i in [1:n] do
      let dst := if i+1 == n then lo else tmp 0
      op (.xor dst a carry[i]!)
      a := dst
    high := [(1,x),(2,y)]
  let equation := packedSumRow xs.toList (fun j => result[j]!.plane) (high ++ [(0,lo)])
  modify fun t => { t with constraints := t.constraints.push equation }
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
  for k in Circuits.rc, w in m, round in [:64] do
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
      let eg ← wire
      let d ← wire
      full (tmp 0) eg e g 0
      op (.maj3 d f g (tmp 0))
      row .affineBit #[(e,1),(g,1),(eg,-2)]
      row .affineBit #[(e,1),(f,1),(g,2),(eg,-2),(d,-2)]
      ch := ch.push (physical d)
    let base := #[v[7]!,s,ch,constant k,w]
    -- Overwrite Σ1 with the shared low word. Both weighted equations
    -- retain the original terms and count the four common carries.
    for j in [:32] do
      let mut low := v[7]![j]!.plane
      for i in [1:5] do
        let high := tmp i
        let dst := if i == 4 then s[j]!.plane else tmp 0
        full dst high low base[i]![j]!.plane (if j == 0 then 0 else high)
        low := dst
    if round == 63 then
      let _ ← sum (base ++ #[t,maj,source 0]) (some 2) 4
      let _ ← sum (base ++ #[v[3]!,source 4]) (some 130) 4
      for i in [1,2,3,5,6,7] do
        let _ ← sum #[source i,v[i-1]!] (some (2+32*i))
    else
      let a ← sum (base ++ #[t,maj]) none 4
      let e ← sum (base.push v[3]!) none 4
      v := #[a,v[0]!,v[1]!,v[2]!,e,v[4]!,v[5]!,v[6]!]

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
    full plane dst x y 0
    terms := terms.push (dst,-2)
    row .affineBit terms
    return ⟨plane,terms⟩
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

/-- Four columns followed by four diagonals, in compact.rs order. -/
def laneIndices (i : Nat) : Nat × Nat × Nat × Nat :=
  let a := i%4
  (a, 4+(a+i/4)%4, 8+(a+2*(i/4))%4, 12+(a+3*(i/4))%4)

private def blake : Gen Unit := do
  let mut v := (Array.range 8).map source ++ (Circuits.iv.extract 0 4).map constant ++
    #[0,0,64,11].map constant
  let mut m := (Array.range 16).map fun i => source (i+8)
  for round in [:7] do
    for i in [:8] do
      let (a,b,c,d) := laneIndices i
      for (k,p,q) in [(0,16,12),(1,8,7)] do
        v := v.set! a (← sum #[v[a]!,v[b]!,m[2*i+k]!])
        v := v.set! d (← rotate v d a p)
        v := v.set! c (← sum #[v[c]!,v[d]!])
        unless round == 6 && i >= 4 && k == 1 do
          v := v.set! b (← rotate v b c q)
    m := (Array.range 16).map fun i => m[Circuits.Blake3.perm i]!
  for i in [:256] do
    let lane := i/32
    let j := i%32
    let r := (j+7)%32
    let (a,b,c) := if lane < 4 then
        (v[lane]![j]!,v[8+lane]![j]!,Bit.mk 0 #[])
      else
        (v[lane]![r]!,v[8+(lane+1)%4]![r]!,v[8+lane]![j]!)
    let carry ← wire
    full (tmp 0) carry a.plane b.plane c.plane
    row .linear (a.terms ++ b.terms ++ c.terms ++ #[(carry,-2),(2+i,-1)])

private def build (name : String) (temps : Nat) (body : Gen Unit) : TableSpec :=
  let t := startTable (name ++ "-weighted") 768 256
  let program : Gen Unit := do
    body
    for i in [:temps] do
      op (.xor (tmp i) 0 0)
      row .linear #[(tmp i,1)]
  (program.run {t with numWires := tmp temps}).2

def sha256 := build "sha256" 73 sha
def blake3 := build "blake3" 264 blake

/-! ## Integer semantics of the compact rows

After scratch planes are cleared, only the affine expansion of a virtual
bit remains in a row. The following lemma evaluates these expansions in
the same order as the emitter, including repeated wires and signed terms. -/

private theorem eval_column (w : Array Bool) (j : Nat) (hj : j ≤ MAX_SHIFT)
    (ts rest : List (Wire × Int8)) (ht : ∀ t ∈ ts, t.1 < 2^24 ∧ t.1 < w.size) :
    TermsInBounds w rest true →
    let xs := (ts.map fun (i,k) => packTerm i k j) ++ rest
    TermsInBounds w xs true ∧
      evalTermsInt w xs true = evalTermsInt w ts false * 2^j + evalTermsInt w rest true := by
  intro hr
  induction ts with
  | nil => simp [evalTermsInt, hr]
  | cons t ts ih =>
    obtain ⟨i,k⟩ := t
    obtain ⟨hi,hw⟩ := ht _ (List.mem_cons_self ..)
    obtain ⟨_,lo,top⟩ := packTerm_spec i j k hi hj
    have sh : (packTerm i k j).1 >>> 24 = j := by rw [Nat.shiftRight_eq_div_pow,top]
    obtain ⟨hb,he⟩ := ih (fun t h => ht t (List.mem_cons_of_mem _ h))
    simp only [List.map_cons,List.cons_append]
    constructor
    · simp only [TermsInBounds,List.forall_mem_cons,↓reduceIte,lo,sh,hj,hw,true_and]
      exact hb
    · change (if w[(packTerm i k j).1 % 2^24]! then k.toInt * (2 : Int)^((packTerm i k j).1 >>> 24) else 0) + _ = _
      rw [lo,sh,he]
      simp only [evalTermsInt, ↓reduceIte, Bool.false_eq_true, Int.pow_zero,
        Int.mul_one,Int.add_mul,Int.add_assoc]
      cases w[i]! <;> simp

theorem checkRow_columns_iff (w : Array Bool) (xs : List Column)
    (h : ∀ x ∈ xs, x.1 ≤ MAX_SHIFT ∧ ∀ t ∈ x.2, t.1 < 2^24 ∧ t.1 < w.size) :
    checkRow w ⟨(packColumns xs).toArray,.weighted⟩ = true ↔
      (xs.map fun x => evalTermsInt w x.2 false * 2^x.1).sum = 0 := by
  have ev : TermsInBounds w (packColumns xs) true ∧
      evalTermsInt w (packColumns xs) true =
        (xs.map fun x => evalTermsInt w x.2 false * 2^x.1).sum := by
    induction xs with
    | nil => exact ⟨(fun _ h => nomatch h), rfl⟩
    | cons x xs ih =>
      obtain ⟨j,ts⟩ := x
      obtain ⟨hj,ht⟩ := h _ (List.mem_cons_self ..)
      obtain ⟨hb,he⟩ := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
      obtain ⟨ok,eq⟩ := eval_column w j hj ts (packColumns xs) ht hb
      rw [he] at eq
      exact ⟨ok,eq⟩
  rw [checkRow_iff_rowSatisfied]
  change TermsInBounds w (packColumns xs).toArray.toList true ∧
    evalTermsInt w (packColumns xs).toArray.toList true = 0 ↔ _
  rw [List.toList_toArray,ev.2,and_iff_right ev.1]

open Circuits.Blake3 (W)
open Circuits
open PositiveConeGram.TopLevel (boolToInt)

/-- A physical or virtual input is interpreted through its signed terms,
never through an overwritten temporary plane. -/
def Represents (w : Array Bool) (x : Weighted.Word) (v : W) : Prop :=
  x.size = 32 ∧ ∀ j, j < 32 →
    evalTermsInt w x[j]!.terms.toList false = (v.toNat.testBit j).toNat

inductive Inputs (w : Array Bool) : List Weighted.Word → List W → Prop
  | nil : Inputs w [] []
  | cons {x v xs vs} : Represents w x v → Inputs w xs vs → Inputs w (x::xs) (v::vs)

private theorem eval_append (w : Array Bool) (xs ys : List (Wire × Int8)) :
    evalTermsInt w (xs ++ ys) false = evalTermsInt w xs false + evalTermsInt w ys false := by
  induction xs with
  | nil => simp [evalTermsInt]
  | cons t ts ih => cases t; simp only [List.cons_append,evalTermsInt,ih,Int.add_assoc]

private theorem negative (w : Array Bool) (i : Wire) :
    evalTermsInt w [(i,-1)] false = -(w[i]!.toNat : Int) := by
  cases h : w[i]! <;> simp [evalTermsInt,h]

private theorem eval_inputs (w : Array Bool) (xs : List Weighted.Word) (vs : List W)
    (inputs : Inputs w xs vs) (j : Nat) (hj : j < 32) :
    evalTermsInt w (xs.flatMap fun x => x[j]!.terms.toList) false =
      ↑((vs.map fun v => (v.toNat.testBit j).toNat).sum : Nat) := by
  induction inputs with
  | nil => rfl
  | cons h _ ih => rw [List.flatMap_cons,eval_append,h.2 j hj,ih,List.map_cons,
      List.sum_cons,Int.natCast_add]

private theorem prefix_step (vs : List W) (j : Nat) :
    (vs.map fun v => v.toNat % 2^(j+1)).sum =
      (vs.map fun v => v.toNat % 2^j).sum +
      2^j * (vs.map fun v => (v.toNat.testBit j).toNat).sum := by
  induction vs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.map_cons,List.sum_cons,ih]
    rw [Nat.mod_pow_succ,Nat.toNat_testBit x.toNat j,Nat.mul_add]
    omega

private theorem eval_low (w : Array Bool) (xs : List Weighted.Word) (vs : List W)
    (dst : Nat → Wire) (out : W) (inputs : Inputs w xs vs)
    (outputs : ∀ j, j < 32 → w[dst j]! = out.toNat.testBit j) (k : Nat) (hk : k ≤ 32) :
    ((List.range k).map fun j =>
      evalTermsInt w ((xs.flatMap fun x => x[j]!.terms.toList) ++ [(dst j,-1)]) false * 2^j).sum =
    ↑((vs.map fun v => v.toNat % 2^k).sum : Nat) - ↑(out.toNat % 2^k : Nat) := by
  induction k with
  | zero =>
    have empty : (vs.map fun _ => (0 : Nat)).sum = 0 := by
      clear inputs
      induction vs <;> simp_all
    simp [empty,Nat.mod_one]
  | succ k ih =>
    rw [List.range_succ,List.map_append,List.sum_append,List.map_singleton,List.sum_singleton,
      ih (by omega),eval_append,negative,outputs k hk,eval_inputs w xs vs inputs k hk,
      prefix_step,Nat.mod_pow_succ,Nat.toNat_testBit,Int.mul_comm _ (2^k)]
    simp only [Int.natCast_add,Int.natCast_mul,Int.natCast_pow,show ((2 : Nat) : Int) = 2 by rfl,Int.mul_add,Int.mul_neg]
    omega

def overflowValue (w : Array Bool) (high : List (Nat × Wire)) : Nat :=
  (high.map fun p => 2^p.1 * w[p.2]!.toNat).sum

private theorem eval_high (w : Array Bool) (high : List (Nat × Wire)) :
    (high.map fun p => evalTermsInt w [(p.2,-1)] false * 2^(32+p.1)).sum =
      -(2^32 * (overflowValue w high : Int)) := by
  induction high with
  | nil => simp [overflowValue]
  | cons p ps ih =>
    simp only [overflowValue,List.map_cons,List.sum_cons,negative,Int.pow_add,
      Int.natCast_add,Int.natCast_mul,Int.natCast_pow,show ((2 : Nat) : Int) = 2 by rfl,Int.mul_add,Int.neg_mul] at ih ⊢
    rw [ih,Int.mul_comm _ ((2:Int)^32 * 2^p.1),Int.mul_assoc]
    omega

/-- Executable check of the very row appended by sum. For any assignment
to the input expansions and output ports, it pins the low word and the
overflow quotient. The order of the high wires can be 1,2,0 as in Rust. -/
theorem checkRow_sum_iff (w : Array Bool) (xs : List Weighted.Word) (vs : List W)
    (dst : Nat → Wire) (out : W) (high : List (Nat × Wire))
    (inputs : Inputs w xs vs)
    (outputs : ∀ j, j < 32 → w[dst j]! = out.toNat.testBit j)
    (bounds : ∀ x ∈ sumColumns xs dst high, x.1 ≤ MAX_SHIFT ∧
      ∀ t ∈ x.2, t.1 < 2^24 ∧ t.1 < w.size) :
    checkRow w (packedSumRow xs dst high) = true ↔
      out = BitVec.ofNat 32 (vs.map BitVec.toNat).sum ∧
      overflowValue w high = (vs.map BitVec.toNat).sum / 2^32 := by
  rw [packedSumRow,checkRow_columns_iff w _ bounds]
  simp only [sumColumns,List.map_append,List.sum_append,List.map_map,Function.comp_def]
  rw [eval_low w xs vs dst out inputs outputs 32 (by decide),eval_high,
    Nat.mod_eq_of_lt out.isLt]
  have low : (fun v : W => v.toNat % 2^32) = BitVec.toNat := funext fun v => Nat.mod_eq_of_lt v.isLt
  rw [low,← BitVec.toNat_inj,BitVec.toNat_ofNat]
  have := out.isLt
  omega

/-- Exactly the overflow wires of sum, at shifts 32 through 32+n-1.
For two, three/four and five through eight inputs, n is respectively 1, 2 and 3. -/
def SumRow (n total : Nat) (out : W) : Prop :=
  ∃ carry : BitVec n, (total : Int) -
    Compact.weight 32 (fun i => boolToInt (out.toNat.testBit i)) -
    2^32 * Compact.weight n (fun i => boolToInt (carry.toNat.testBit i)) = 0

theorem sumRow_iff (n total : Nat) (out : W) (h : total < 2^n * 2^32) :
    SumRow n total out ↔ out = BitVec.ofNat 32 total := by
  have lt := out.isLt
  have bound : total / 2^32 < 2^n := (Nat.div_lt_iff_lt_mul (by decide)).mpr h
  simp only [SumRow, Compact.weight_bits _ _ (BitVec.isLt _), ← BitVec.toNat_inj,
    BitVec.toNat_ofNat]
  constructor
  · rintro ⟨c,eq⟩
    omega
  · intro eq
    refine ⟨BitVec.ofNat n (total / 2^32), ?_⟩
    rw [BitVec.toNat_ofNat,Nat.mod_eq_of_lt bound]
    omega

/-- Sum of one byte column before importing the previous carry. -/
def byteTotal (xs : List W) (j : Nat) : Nat :=
  (xs.map fun x => x.toNat / 256^j % 256).sum

private theorem byteTotal_le (xs : List W) (j : Nat) : byteTotal xs j ≤ 255 * xs.length := by
  induction xs with
  | nil => simp [byteTotal]
  | cons x xs ih =>
    simp only [byteTotal,List.map_cons,List.sum_cons,List.length_cons] at ih ⊢
    omega

private theorem byteTotal_eq (xs : List W) :
    (xs.map BitVec.toNat).sum =
      byteTotal xs 0 + 256*byteTotal xs 1 + 65536*byteTotal xs 2 + 16777216*byteTotal xs 3 := by
  induction xs with
  | nil => simp [byteTotal]
  | cons x xs ih =>
    have := x.isLt
    simp only [byteTotal,List.map_cons,List.sum_cons] at ih ⊢
    omega

def ByteRow (xs : List W) (out : W) (j cin cout : Nat) : Prop :=
  (byteTotal xs j : Int) + cin - ↑(out.toNat / 256^j % 256 : Nat) - 256*cout = 0

/-- The same carry width suffices at all four byte boundaries. Only
the final carry is physically stored in the weighted relation. -/
def ByteCarries (n : Nat) (xs : List W) (out : W) : Prop :=
  ∃ a b c d : Fin (2^n), ByteRow xs out 0 0 a ∧ ByteRow xs out 1 a b ∧
    ByteRow xs out 2 b c ∧ ByteRow xs out 3 c d

theorem sumRow_iff_byteCarries (n : Nat) (xs : List W) (out : W) (arity : xs.length ≤ 2^n) :
    SumRow n (xs.map BitVec.toNat).sum out ↔ ByteCarries n xs out := by
  have := out.isLt
  have split := byteTotal_eq xs
  simp only [SumRow,Compact.weight_bits _ _ (BitVec.isLt _),ByteCarries,ByteRow]
  constructor
  · rintro ⟨d,eq⟩
    let a := byteTotal xs 0 / 256
    let b := (byteTotal xs 1 + a) / 256
    let c := (byteTotal xs 2 + b) / 256
    have ha : a < 2^n := by have := byteTotal_le xs 0; omega
    have hb : b < 2^n := by have := byteTotal_le xs 1; omega
    have hc : c < 2^n := by have := byteTotal_le xs 2; omega
    refine ⟨⟨a,ha⟩,⟨b,hb⟩,⟨c,hc⟩,⟨d.toNat,d.isLt⟩,?_⟩
    dsimp only [a,b,c]
    omega
  · rintro ⟨a,b,c,d,h₀,h₁,h₂,h₃⟩
    refine ⟨BitVec.ofFin d,?_⟩
    rw [show (BitVec.ofFin d).toNat = d.val from rfl]
    omega

/-- The low overflow bit is the XOR chain. SkipAdd supplies shifts 33
and 34. Unused positions of the seven-plane input are zero. -/
theorem skip_overflow (a b c d e f g : Bool) :
    let (x,y) := skip majority (fun p q r => p ^^ q ^^ r) #v[a,b,c,d,e,f,g]
    (a ^^ b ^^ c ^^ d ^^ e ^^ f ^^ g).toNat + 2*x.toNat + 4*y.toNat =
      a.toNat + b.toNat + c.toNat + d.toNat + e.toNat + f.toNat + g.toNat := by
  decide +revert +kernel

def affine (a b c m : Bool) : Int :=
  (a.toNat : Int) + b.toNat + c.toNat - 2*m.toNat

/-- One affine-bit test fixes Maj3 and the virtual parity simultaneously. -/
theorem affine_iff (a b c m : Bool) :
    Compact.IsBit (affine a b c m) ↔
      m = majority a b c ∧ affine a b c m = (a ^^ b ^^ c).toNat := by
  unfold Compact.IsBit
  decide +revert +kernel

def ParityRow (a b c z : Bool) : Prop :=
  ∃ m : Bool, affine a b c m = z.toNat

private theorem parity_iff (a b c z : Bool) :
    ParityRow a b c z ↔ z = (a ^^ b ^^ c) := by
  unfold ParityRow
  decide +revert +kernel

def ChoiceRows (e f g z : Bool) : Prop :=
  ∃ eg : Bool, Compact.IsBit (affine e g false eg) ∧
    Compact.IsBit ((e.toNat : Int) + f.toNat + 2*g.toNat - 2*eg.toNat - 2*z.toNat)

theorem choiceRows_iff (e f g z : Bool) :
    ChoiceRows e f g z ↔ z = majority f g (e ^^ g) := by
  unfold ChoiceRows Compact.IsBit
  decide +revert +kernel

/-- Adding the IV inside the final branch preserves the low word. -/
theorem feedForward_iff (total : Nat) (iv out : W) (h : total < 7 * 2^32) :
    SumRow 3 (total + iv.toNat) out ↔ out = BitVec.ofNat 32 total + iv := by
  have := iv.isLt
  rw [sumRow_iff _ _ _ (by omega), BitVec.ofNat_add, BitVec.ofNat_toNat, BitVec.setWidth_eq]

/-- After rotating the first two inputs, feed-forward needs a single carry. -/
theorem digestParity_iff (a b c z : Bool) :
    (∃ m : Bool, affine a b c m = z.toNat) ↔ z = ((a ^^ b) ^^ c) :=
  parity_iff ..

private theorem word_ext (x y : W) :
    (∀ i, i < 32 → x.getLsbD i = y.getLsbD i) ↔ x = y :=
  ⟨BitVec.eq_of_getLsbD_eq, fun h i _ => congrArg (·.getLsbD i) h⟩

def SigmaRows (u v r : Nat) (shift : Bool) (x z : W) : Prop :=
  ∀ i, i < 32 → ParityRow (x.getLsbD ((i+u)%32)) (x.getLsbD ((i+v)%32))
    (if shift then x.getLsbD (r+i) else x.getLsbD ((i+r)%32)) (z.getLsbD i)

theorem sigmaRows_iff (u v r : Nat) (shift : Bool) (x z : W) :
    SigmaRows u v r shift x z ↔ z = Compact.Sha.sigma u v r shift x := by
  rw [← word_ext]
  unfold SigmaRows
  refine forall_congr' fun i => forall_congr' fun hi => ?_
  cases shift <;> simp only [parity_iff,Compact.Sha.sigma,BitVec.getLsbD_xor,
    Compact.rotated _ _ _ hi, BitVec.getLsbD_ushiftRight, ↓reduceIte, Bool.false_eq_true]

def MajRows (a b c m : W) : Prop :=
  ∀ i, i < 32 → Compact.IsBit (affine (a.getLsbD i) (b.getLsbD i) (c.getLsbD i) (m.getLsbD i))

private theorem majRows_iff (a b c m : W) : MajRows a b c m ↔ m = Compact.Sha.maj a b c := by
  have vote (p q r z : Bool) : Compact.IsBit (affine p q r z) ↔
      z = ((p && q) || (p && r) || (q && r)) := by
    rw [affine_iff]
    decide +revert +kernel
  rw [← word_ext]
  simp only [MajRows, vote, Compact.Sha.maj, BitVec.getLsbD_or, BitVec.getLsbD_and]

def ChRows (e f g z : W) : Prop :=
  ∀ i, i < 32 → ChoiceRows (e.getLsbD i) (f.getLsbD i) (g.getLsbD i) (z.getLsbD i)

private theorem chRows_iff (e f g z : W) : ChRows e f g z ↔ z = Compact.Sha.ch e f g := by
  have vote (p q r : Bool) : majority q r (p ^^ r) = ((p && q) ^^ (!p && r)) := by
    decide +revert +kernel
  rw [← word_ext]
  unfold ChRows
  refine forall_congr' fun i => forall_congr' fun hi => ?_
  simp only [choiceRows_iff,vote,Compact.Sha.ch,BitVec.getLsbD_xor,BitVec.getLsbD_and,
    BitVec.getLsbD_not,decide_eq_true hi,Bool.true_and]

/-! ## SHA-256

Both branch sums consume the same five words. In particular there is
no intermediate T1 wire whose correctness the verifier must assume. -/

def ShaStepRows (a b c d e f g h k w na ne : W) : Prop :=
  ∃ s t m ch : W,
    SigmaRows 6 11 25 false e s ∧ SigmaRows 2 13 22 false a t ∧
    MajRows a b c m ∧ ChRows e f g ch ∧
    let base := h.toNat + s.toNat + ch.toNat + k.toNat + w.toNat
    SumRow 3 (base + t.toNat + m.toNat) na ∧ SumRow 3 (base + d.toNat) ne

private theorem branches_iff (h s ch k w t m d na ne : W) :
    let base := h.toNat + s.toNat + ch.toNat + k.toNat + w.toNat
    (SumRow 3 (base + t.toNat + m.toNat) na ∧ SumRow 3 (base + d.toNat) ne) ↔
      na = h + s + ch + k + w + (t + m) ∧ ne = d + (h + s + ch + k + w) := by
  have := h.isLt
  have := s.isLt
  have := ch.isLt
  have := k.isLt
  have := w.isLt
  have := t.isLt
  have := m.isLt
  have := d.isLt
  dsimp only
  rw [sumRow_iff _ _ _ (by omega),sumRow_iff _ _ _ (by omega),Nat.add_assoc _ t.toNat,
    Nat.add_comm _ d.toNat]
  simp only [BitVec.ofNat_add,BitVec.ofNat_toNat,BitVec.setWidth_eq]

private theorem shaStep_iff (a b c d e f g h k w na ne : W) :
    ShaStepRows a b c d e f g h k w na ne ↔
      let t := h + Compact.Sha.sigma 6 11 25 false e + Compact.Sha.ch e f g + k + w
      na = t + (Compact.Sha.sigma 2 13 22 false a + Compact.Sha.maj a b c) ∧
      ne = d + t := by
  simp only [ShaStepRows,sigmaRows_iff,majRows_iff,chRows_iff,exists_and_left,exists_eq_left]
  exact branches_iff ..

/-- The two new registers for arbitrary UInt32 state, constant and message
word. The other six output registers are just wire references. -/
theorem sha256_step_iff (a b c d e f g h k w na ne : UInt32) :
    ShaStepRows a.toBitVec b.toBitVec c.toBitVec d.toBitVec e.toBitVec f.toBitVec
      g.toBitVec h.toBitVec k.toBitVec w.toBitVec na.toBitVec ne.toBitVec ↔
    let rot := fun (x : UInt32) r => UInt32.ofBitVec (x.toBitVec.rotateRight r)
    let s := rot e 6 ^^^ rot e 11 ^^^ rot e 25
    let t := rot a 2 ^^^ rot a 13 ^^^ rot a 22
    let ch := (e &&& f) ^^^ (~~~e &&& g)
    let m := (a &&& b) ||| (a &&& c) ||| (b &&& c)
    let t1 := h + s + ch + k + w
    na = t1 + (t + m) ∧ ne = d + t1 := by
  dsimp only
  rw [← UInt32.toBitVec_inj (a := na), ← UInt32.toBitVec_inj (a := ne)]
  exact shaStep_iff ..

abbrev ShaState := Array W × Array W

def ShaRoundRows (i : Nat) (s out : ShaState) : Prop :=
  let v := Compact.Sha.read s.2
  ∃ na ne, ShaStepRows (v 0) (v 1) (v 2) (v 3) (v 4) (v 5) (v 6) (v 7)
      (BitVec.ofNat 32 (rc[i]?.getD 0)) (Compact.Sha.read s.1 (i+8)) na ne ∧
    out = (s.1, #[na,v 0,v 1,v 2,ne,v 4,v 5,v 6])

theorem sha256_round_iff (i : Nat) (s out : ShaState) :
    ShaRoundRows i s out ↔ out = Compact.Sha.round i s := by
  simp only [ShaRoundRows,shaStep_iff,and_assoc,exists_and_left,exists_eq_left,Compact.Sha.round]

/-! ## BLAKE3

For a virtual XOR the affine-bit condition fixes the product. The same
equation covers the constant cases by taking m = 0 or m = the other bit.
Rotation acts on references after the XOR. -/

def XorRotateRows (r : Nat) (a b z : W) : Prop :=
  ∀ i, i < 32 → let j := (i+r)%32
    ParityRow (a.getLsbD j) (b.getLsbD j) false (z.getLsbD i)

theorem xorRotateRows_iff (r : Nat) (a b z : W) :
    XorRotateRows r a b z ↔ z = (a ^^^ b).rotateRight r := by
  rw [← word_ext]
  unfold XorRotateRows
  refine forall_congr' fun i => forall_congr' fun hi => ?_
  simp only [parity_iff, Bool.xor_false, Compact.rotated _ _ _ hi,BitVec.getLsbD_xor]

abbrev Quad := (W × W) × (W × W)

def HalfRows (r t : Nat) (a b c d x : W) (out : Quad) : Prop :=
  ∃ na nd nc nb : W,
    SumRow 2 (a.toNat + b.toNat + x.toNat) na ∧ XorRotateRows r d na nd ∧
    SumRow 1 (c.toNat + nd.toNat) nc ∧ XorRotateRows t b nc nb ∧
    out = ((na,nb),(nc,nd))

private theorem two_iff (x y z : W) :
    SumRow 1 (x.toNat + y.toNat) z ↔ z = x + y := by
  rw [sumRow_iff _ _ _ (by have := x.isLt; have := y.isLt; omega)]
  simp only [BitVec.ofNat_add,BitVec.ofNat_toNat,BitVec.setWidth_eq]

private theorem three_iff (a b x z : W) :
    SumRow 2 (a.toNat + b.toNat + x.toNat) z ↔ z = a + b + x := by
  rw [sumRow_iff _ _ _ (by have := a.isLt; have := b.isLt; have := x.isLt; omega)]
  simp only [BitVec.ofNat_add,BitVec.ofNat_toNat,BitVec.setWidth_eq]

private theorem half_iff (r t : Nat) (a b c d x : W) (out : Quad) :
    HalfRows r t a b c d x out ↔
      let na := a + b + x
      let nd := (d ^^^ na).rotateRight r
      let nc := c + nd
      out = ((na,(b ^^^ nc).rotateRight t),(nc,nd)) := by
  simp only [HalfRows,three_iff,two_iff,xorRotateRows_iff,exists_and_left,exists_eq_left]

def GRows (a b c d x y : W) (out : Quad) : Prop :=
  ∃ v, HalfRows 16 12 a b c d x v ∧ HalfRows 8 7 v.1.1 v.1.2 v.2.1 v.2.2 y out

theorem blake3_g_iff (a b c d x y : W) (out : Quad) :
    GRows a b c d x y out ↔ out = Blake3.g a b c d x y := by
  simp only [GRows,half_iff,exists_eq_left,Blake3.g]

def MixRows (i : Nat) (s out : Blake3.State) : Prop :=
  let (a,b,c,d) := laneIndices i
  let v := s.1
  ∃ z, GRows (Blake3.read v a) (Blake3.read v b) (Blake3.read v c) (Blake3.read v d)
      (Blake3.read s.2 (2*i)) (Blake3.read s.2 (2*i+1)) z ∧
    out = ((((v.setIfInBounds a z.1.1).setIfInBounds b z.1.2).setIfInBounds c z.2.1).setIfInBounds d z.2.2, s.2)

private theorem mix_iff (i : Nat) (hi : i < 8) (s out : Blake3.State) :
    MixRows i s out ↔ out = Blake3.mix i s := by
  have lanes : ∀ j : Fin 8, laneIndices j = Blake3.lanes j := by decide +kernel
  simp only [MixRows,show laneIndices i = Blake3.lanes i from lanes ⟨i,hi⟩,
    blake3_g_iff,exists_eq_left,Blake3.mix]

/-- Sequential composition hides the internal states but retains every row. -/
def Steps {α : Type} (step : Nat → α → α → Prop) (start : α) : Nat → α → Prop
  | 0, out => out = start
  | n+1, out => ∃ v, Steps step start n v ∧ step n v out

private theorem steps_iff {α : Type} (step : Nat → α → α → Prop) (f : Nat → α → α)
    (s : α) (n : Nat) (h : ∀ i, i < n → ∀ x y, step i x y ↔ y = f i x) (out : α) :
    Steps step s n out ↔ out = Fragment.iterate f s n := by
  induction n generalizing out with
  | zero => rfl
  | succ n ih =>
    simp only [Steps,ih (fun i hi => h i (by omega)),exists_eq_left,
      h n (Nat.lt_succ_self n), Fragment.iterate_succ]

def BlakeRoundRows (s out : Blake3.State) : Prop :=
  ∃ v, Steps MixRows s 8 v ∧
    out = (v.1, Array.ofFn fun i : Fin 16 => Blake3.read s.2 (Blake3.perm i))

theorem blake3_round_iff (s out : Blake3.State) :
    BlakeRoundRows s out ↔ out = Blake3.round s := by
  simp only [BlakeRoundRows,steps_iff MixRows Blake3.mix s 8 mix_iff,
    exists_eq_left,Blake3.round]

/-- Both halves of G with the native wrapping additions and rotations. -/
theorem blake3_g_uint32_iff (a b c d x y va vb vc vd : UInt32) :
    GRows a.toBitVec b.toBitVec c.toBitVec d.toBitVec x.toBitVec y.toBitVec
      ((va.toBitVec,vb.toBitVec),(vc.toBitVec,vd.toBitVec)) ↔
    let rot := fun (u : UInt32) r => UInt32.ofBitVec (u.toBitVec.rotateRight r)
    let a := a + b + x
    let d := rot (d ^^^ a) 16
    let c := c + d
    let b := rot (b ^^^ c) 12
    let a := a + b + y
    let d := rot (d ^^^ a) 8
    let c := c + d
    let b := rot (b ^^^ c) 7
    va = a ∧ vb = b ∧ vc = c ∧ vd = d := by
  simp only [blake3_g_iff,Blake3.g,Prod.mk.injEq,and_assoc,← UInt32.toBitVec_inj]
  rfl

/-! ## Composition through feed-forward

The SHA bank keeps the eight chaining words before the message schedule.
These are word-level row relations. They quantify over all intermediate
words and all public output words, independently of the emission examples. -/

def ExpandRows (i : Nat) (w out : Array W) : Prop :=
  let x := Compact.Sha.read w
  ∃ s t z, SigmaRows 7 18 3 true (x (i+9)) s ∧ SigmaRows 17 19 10 true (x (i+22)) t ∧
    SumRow 2 ((x (i+8)).toNat + s.toNat + (x (i+17)).toNat + t.toNat) z ∧
    out = w.push z

private theorem four_iff (a b c d z : W) :
    SumRow 2 (a.toNat + b.toNat + c.toNat + d.toNat) z ↔ z = a + b + c + d := by
  rw [sumRow_iff _ _ _ (by
    have := a.isLt
    have := b.isLt
    have := c.isLt
    have := d.isLt
    omega)]
  simp only [BitVec.ofNat_add,BitVec.ofNat_toNat,BitVec.setWidth_eq]

theorem sha256_expand_iff (i : Nat) (w out : Array W) :
    ExpandRows i w out ↔ out = Compact.Sha.expand i w := by
  simp only [ExpandRows,sigmaRows_iff,four_iff,exists_and_left,exists_eq_left,Compact.Sha.expand]

def DigestRows (rows : Fin 8 → W → Prop) (out : Array W) : Prop :=
  ∃ z : Fin 8 → W, (∀ i, rows i (z i)) ∧ out = Array.ofFn z

private theorem digest_iff (rows : Fin 8 → W → Prop) (f : Fin 8 → W)
    (h : ∀ i z, rows i z ↔ z = f i) (out : Array W) :
    DigestRows rows out ↔ out = Array.ofFn f := by
  constructor
  · rintro ⟨z,hz,rfl⟩
    exact congrArg Array.ofFn (funext fun i => (h i _).mp (hz i))
  · exact fun e => ⟨f,fun i => (h i _).mpr rfl,e⟩

def ShaCompressionRows (input out : Array W) : Prop :=
  ∃ w s, Steps ExpandRows input 48 w ∧ Steps ShaRoundRows (w,input) 64 s ∧
    DigestRows (fun i => SumRow 1
      ((Compact.Sha.read s.2 i).toNat + (Compact.Sha.read input i).toNat)) out

theorem sha256_compress_iff (input out : Array W) :
    ShaCompressionRows input out ↔ out = Compact.Sha.compress input := by
  simp only [ShaCompressionRows,
    steps_iff ExpandRows Compact.Sha.expand input 48 (fun i _ => sha256_expand_iff i),
    steps_iff ShaRoundRows Compact.Sha.round _ 64 (fun i _ => sha256_round_iff i),
    exists_and_left,exists_eq_left]
  unfold Compact.Sha.compress
  apply digest_iff
  intro i z
  exact two_iff ..

def BlakeCompressionRows (input out : Array W) : Prop :=
  ∃ s, Steps (fun _ => BlakeRoundRows) (Blake3.initial input) 7 s ∧
    DigestRows (fun i => XorRotateRows 0
      (Blake3.read s.1 i) (Blake3.read s.1 (8+i.val))) out

theorem blake3_compress_iff (input out : Array W) :
    BlakeCompressionRows input out ↔ out = Blake3.compress input := by
  simp only [BlakeCompressionRows,
    steps_iff (fun _ => BlakeRoundRows) (fun _ => Blake3.round) _ 7 (fun _ _ => blake3_round_iff),
    exists_eq_left]
  unfold Blake3.compress
  apply digest_iff
  intro i z
  rw [xorRotateRows_iff,Compact.rotateRight_zero]

/-- Public output agreement is restricted to the 256 declared wires.
Each descriptor and its weighted equations have the same output relation. -/
def OutputRows (rows : Array W → Array W → Prop) (p out : Compact.Public) : Prop :=
  ∃ digest, rows (Compact.decode p) digest ∧
    ∀ i, i < 256 → out i = unpack (digest.map BitVec.toNat) 32 i

theorem sha256_rows_iff_cone (p out : Compact.Public) :
    OutputRows ShaCompressionRows p out ↔ ∃ w, evalCone sha256CompactCone p out w = true := by
  rw [(sha256Compact_certified p).accepts_iff]
  simp only [OutputRows,sha256_compress_iff,exists_eq_left,sha256CompactReference]

theorem blake3_rows_iff_cone (p out : Compact.Public) :
    OutputRows BlakeCompressionRows p out ↔ ∃ w, evalCone blake3CompactCone p out w = true := by
  rw [(blake3Compact_certified p).accepts_iff]
  simp only [OutputRows,blake3_compress_iff,exists_eq_left,blake3Reference,Blake3.decode]

end Spliff.Srel.Weighted
