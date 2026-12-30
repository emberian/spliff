import Spliff.Circuits

namespace Spliff.Circuits
open PositiveConeGram.TopLevel PositiveConeGram.SchwartzZippel
open Route Fragment

/-! BLAKE3 compression for one full root block. The public port contains
eight chaining words and sixteen message words, least significant bit first.
The result is the first eight words of the compression output. -/

namespace Blake3
abbrev W := BitVec 32
abbrev State := Array W × Array W

/-- BLAKE3 G on a column or diagonal, using wrapping 32-bit arithmetic. -/
def g (a b c d x y : W) : (W × W) × (W × W) :=
  let a := a + b + x
  let d := (d ^^^ a).rotateRight 16
  let c := c + d
  let b := (b ^^^ c).rotateRight 12
  let a := a + b + y
  let d := (d ^^^ a).rotateRight 8
  let c := c + d
  let b := (b ^^^ c).rotateRight 7
  ((a, b), (c, d))

def lanes (i : Nat) : Nat × Nat × Nat × Nat :=
  #[(0,4,8,12), (1,5,9,13), (2,6,10,14), (3,7,11,15),
    (0,5,10,15), (1,6,11,12), (2,7,8,13), (3,4,9,14)][i]?.getD (0,0,0,0)

def perm (i : Nat) : Nat :=
  #[2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8][i]?.getD 0

def read (v : Array W) (i : Nat) := v[i]?.getD 0

def mix (i : Nat) (s : State) : State :=
  let (a,b,c,d) := lanes i
  let v := s.1
  let ((va,vb),(vc,vd)) := g (read v a) (read v b) (read v c) (read v d)
    (read s.2 (2*i)) (read s.2 (2*i+1))
  ((((v.setIfInBounds a va).setIfInBounds b vb).setIfInBounds c vc).setIfInBounds d vd, s.2)

def round (s : State) : State :=
  ((iterate mix s 8).1, Array.ofFn fun i : Fin 16 => read s.2 (perm i))

/-- IV[0..4], low and high counter, block length and CHUNK_START | CHUNK_END | ROOT. -/
def params : Array W := #[0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0,0,64,11]

def initial (words : Array W) : State :=
  (Array.ofFn fun i : Fin 16 => if i.val < 8 then read words i else read params (i.val-8),
   Array.ofFn fun i : Fin 16 => read words (8+i.val))

def compress (words : Array W) : Array W :=
  let v := (iterate (fun _ => round) (initial words) 7).1
  Array.ofFn fun i : Fin 8 => read v i ^^^ read v (8+i.val)

/-! The port below exposes an exact 32-bit value to the model. A circuit
can supply such a value only by proving that all 32 physical wires agree. -/

abbrev w32 : Port where
  R := Word
  V := W
  rel a x y := wordP.rel a x ⟨32, y.toNat⟩
  mono h _ _ v := wordP.mono h v

abbrev two := pair w32 w32
abbrev regs := many w32
abbrev stateP := pair regs regs
variable {X Y : Port} {n : Nat}

def asBits (r : Route X w32) : Route X wordP :=
  ⟨r.refs, fun y => ⟨32, (r.vals y).toNat⟩, r.ok⟩

def wires (f : Fin 32 → Route X bit) (value : X.V → W)
    (agree : ∀ y i, (f i).vals y = (value y).toNat.testBit i) : Route X w32 where
  refs x := Array.ofFn fun i : Fin 32 => (f i).refs x
  vals := value
  ok z := by
    refine ⟨Array.size_ofFn, fun i hi => ?_, ?_⟩
    · exact (BitVec.testBit_toNat _).trans (BitVec.getLsbD_of_ge _ _ hi)
    · intro i hi
      rw [Array.size_ofFn] at hi
      rw [Array.getElem_ofFn, ← agree _ ⟨i,hi⟩]
      exact (f ⟨i,hi⟩).ok z

def constant (x : W) : Route X w32 :=
  wires (fun i => constBit (x.toNat.testBit i)) (fun _ => x) (fun _ _ => rfl)

def narrow (r : Route X wordP) : Route X w32 :=
  wires (fun i => r.wire i) (fun y => BitVec.ofNat 32 (r.vals y).data) (by
    rintro y ⟨i,hi⟩
    simp only [wire, BitVec.toNat_ofNat, Nat.testBit_mod_two_pow, decide_eq_true hi, Bool.true_and])

def rotate (k : Nat) : Route w32 w32 :=
  wires (fun i => (asBits here).wire ((i.val+k)%32)) (fun x => x.rotateRight k) (by
    rintro x ⟨i,hi⟩
    change x.toNat.testBit ((i+k)%32) = (x.rotateRight k).toNat.testBit i
    rw [BitVec.testBit_toNat, BitVec.testBit_toNat, BitVec.getLsbD_rotateRight]
    split
    · congr 1; omega
    · rw [decide_eq_true hi, Bool.true_and]
      congr 1; omega)

def wordOp (f : Fragment n X wordP) (op : X.V → W)
    (h : ∀ y, f.model y = ⟨32, (op y).toNat⟩) : Fragment n X w32 where
  run := f.run
  model := op
  sound a x y hl v := by
    obtain ⟨b,m,e,r⟩ := f.sound a x y hl v
    rw [h] at r
    exact ⟨b,m,e,r⟩

/-- In a ripple sum, the carry and the bits already written account for
exactly the low parts of the two operands. -/
private theorem rippleStep (x y c : Bool) (p : Nat) :
    (xor (xor x y) c).toNat * p + ((x && y) || (x && c) || (y && c)).toNat * (p * 2) =
    c.toNat * p + x.toNat * p + y.toNat * p := by
  cases x <;> cases y <;> cases c <;> simp <;> omega

private theorem low_succ (x i : Nat) :
    x % 2 ^ (i+1) = x % 2 ^ i + (x.testBit i).toNat * 2 ^ i := by
  rw [Nat.mod_pow_succ, Nat.toNat_testBit, Nat.mul_comm]

theorem plus2_model (x y : W) :
    plus2.model (⟨32, x.toNat⟩, ⟨32, y.toNat⟩) = ⟨32, (x+y).toNat⟩ := by
  let step (i : Nat) (z : Bool × Bits) : Bool × Bits :=
    let a := x.toNat.testBit i
    let b := y.toNat.testBit i
    let c := z.1
    ((a && b) || (a && c) || (b && c), z.2.push (xor (xor a b) c))
  let acc := iterate step (false, ⟨0,0⟩)
  have inv (i : Nat) : (acc i).2.size = i ∧ (acc i).2.data < 2 ^ i ∧
      (acc i).2.data + (acc i).1.toNat * 2 ^ i = x.toNat % 2 ^ i + y.toNat % 2 ^ i := by
    induction i with
    | zero => simp [acc, iterate, Nat.mod_one]
    | succ i ih =>
      obtain ⟨sz,lt,eq⟩ := ih
      have next : acc (i+1) = step i (acc i) := rfl
      rw [next]
      have push (b : Bool) : ((acc i).2.push b).data = (acc i).2.data + b.toNat * 2 ^ i := by
        simp only [Bits.push, sz]
        rw [Nat.or_comm, ← Nat.shiftLeft_add_eq_or_of_lt lt, Nat.shiftLeft_eq, Nat.add_comm]
      dsimp only [step]
      refine ⟨congrArg Nat.succ sz, ?_, ?_⟩
      all_goals rw [push, Nat.pow_succ]
      · cases xor (xor (x.toNat.testBit i) (y.toNat.testBit i)) (acc i).1 <;> simp <;> omega
      · rw [Nat.add_assoc, rippleStep]
        rw [← Nat.pow_succ, low_succ, low_succ]
        omega
  obtain ⟨sz,lt,eq⟩ := inv 32
  rw [Nat.mod_eq_of_lt x.isLt, Nat.mod_eq_of_lt y.isLt] at eq
  have dt := congrArg (· % 2 ^ 32) eq
  rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt lt, ← BitVec.toNat_add] at dt
  change (acc 32).2 = _
  exact congr (congrArg Bits.mk sz) dt

def add : Fragment 32 two w32 :=
  wordOp (plus2.feed ((asBits here.fst).both (asBits here.snd)))
    (fun p => p.1 + p.2) (fun _ => plus2_model _ _)

private theorem pack_word (x : W) : pack x.toNat.testBit 32 = ⟨32, x.toNat⟩ := by
  obtain ⟨sz,fit,lo⟩ := pack_spec x.toNat.testBit 32
  suffices h : (pack x.toNat.testBit 32).data = x.toNat by
    have eq := congr (congrArg Bits.mk sz) h
    exact eq
  refine Nat.eq_of_testBit_eq fun i => ?_
  by_cases hi : i < 32
  · exact lo i hi
  · rw [fit i (by omega), BitVec.testBit_toNat, BitVec.getLsbD_of_ge x i (by omega)]

/-- XOR is the parity output of a full adder with zero carry. Emit all
32 rows in increasing bit order before routing a right rotation. -/
def xorWord : Fragment 32 two w32 :=
  let a := asBits (here (X := two)).fst
  let b := asBits (here (X := two)).snd
  let f (i : Nat) := (adder.feed ((a.wire i).three (b.wire i) (constBit false))).map here.snd
  wordOp (tabulate f 32) (fun p => p.1 ^^^ p.2) (by
    rintro ⟨x,y⟩
    have eq (k : Nat) : (tabulate f k).model (x,y) = pack (x ^^^ y).toNat.testBit k := by
      induction k with
      | zero => rfl
      | succ i ih =>
        change ((tabulate f i).model (x,y)).push (xor (xor (x.toNat.testBit i)
          (y.toNat.testBit i)) false) = _
        rw [ih, pack_succ, BitVec.toNat_xor, Nat.testBit_xor, Bool.xor_false]
    exact (eq 32).trans (pack_word _))

def xorRot (k : Nat) := xorWord.map (rotate k)

/-! Each half of G uses three ripple additions and two XOR words.
The two separate additions in a+b+m preserve the native row and carry order. -/
abbrev quad := pair two two
abbrev halfIn := pair quad w32

def half (r t : Nat) : Fragment 160 halfIn quad :=
  let p := here (X := halfIn)
  let ab := add.feed p.fst.fst
  let a := ab.keep.seq (add.feed (here.snd.both here.fst.snd))
  let d := (xorRot r).feed (here.fst.fst.snd.snd.both here.snd : Route (pair halfIn w32) two)
  let ad := a.keep.seq d.keep
  let c := add.feed (here.fst.fst.fst.snd.fst.both here.snd :
    Route (pair (pair halfIn w32) w32) two)
  let adc := ad.seq c.keep
  let b := (xorRot t).feed (here.fst.fst.fst.fst.fst.snd.both here.snd :
    Route (pair (pair (pair halfIn w32) w32) w32) two)
  (adc.seq b.keep).map ((here.fst.fst.fst.snd.both here.snd).both
    (here.fst.snd.both here.fst.fst.snd))

def gCircuit : Fragment 320 (pair quad two) quad :=
  let first := (half 16 12).feed (here.fst.both here.snd.fst : Route (pair quad two) halfIn)
  first.keep.seq ((half 8 7).feed (here.snd.both here.fst.snd.snd))

theorem g_model (a b c d x y : W) :
    gCircuit.model (((a,b),(c,d)), (x,y)) = g a b c d x y := rfl

def collect (k : Nat) (f : Nat → Route X w32) : Route X regs where
  refs x := Array.ofFn fun i : Fin k => (f i).refs x
  vals y := Array.ofFn fun i : Fin k => (f i).vals y
  ok z := by
    refine ⟨by simp, ?_⟩
    intro i hi hj
    simp only [Array.getElem_ofFn]
    exact (f i).ok z

def reg (v : Route X regs) (i : Nat) := v.get i (constant 0)

def write (v : Route X regs) (i : Nat) (w : Route X w32) : Route X regs where
  refs x := (v.refs x).setIfInBounds i (w.refs x)
  vals y := (v.vals y).setIfInBounds i (w.vals y)
  ok z := by
    obtain ⟨sz,h⟩ := v.ok z
    refine ⟨by simp only [Array.size_setIfInBounds, sz], ?_⟩
    intro j hj hk
    simp only [Array.size_setIfInBounds] at hj hk
    rw [Array.getElem_setIfInBounds hj, Array.getElem_setIfInBounds hk]
    split
    · exact w.ok z
    · exact h j hj hk

def mixCircuit (i : Nat) : Fragment 320 stateP stateP :=
  let (a,b,c,d) := lanes i
  let v := reg (here (X := stateP)).fst
  let m := reg (here (X := stateP)).snd
  let args := ((v a).both (v b)).both ((v c).both (v d))
  let f := gCircuit.feed (args.both ((m (2*i)).both (m (2*i+1))))
  let z := here (X := pair stateP quad)
  let ab := write (write z.fst.fst a z.snd.fst.fst) b z.snd.fst.snd
  let cd := write (write ab c z.snd.snd.fst) d z.snd.snd.snd
  f.keep.map (cd.both z.fst.snd)

theorem mix_model (i : Nat) (s : State) : (mixCircuit i).model s = mix i s := by
  dsimp only [mixCircuit, keep, Fragment.map, fork, feed, Fragment.seq, Route.pure,
    here, Route.fst, Route.snd, both, reg, Route.get, constant, wires, write, id]
  rw [g_model]
  rfl

def roundCircuit : Fragment 2560 stateP stateP :=
  (loop mixCircuit 8).keep.map
    (here.snd.fst.both (collect 16 fun i => reg here.fst.snd (perm i)))

theorem round_model (s : State) : roundCircuit.model s = round s := by
  have h : (fun i => (mixCircuit i).model) = mix := funext fun i => funext (mix_model i)
  dsimp only [roundCircuit, loop, keep, Fragment.map, fork, Fragment.seq, Route.pure,
    here, Route.fst, Route.snd, both, id]
  rw [h]
  rfl

def inputs : Route bank regs := collect 24 fun i => narrow (here.word i)

def initCircuit : Route regs stateP :=
  let v := collect 16 fun i => if i < 8 then reg (here (X := regs)) i
    else constant (read params (i-8))
  v.both (collect 16 fun i => reg here (8+i))

theorem init_model (x : Array W) : initCircuit.vals x = initial x := by
  unfold initCircuit initial
  simp only [both, collect]
  refine congrArg (fun a => (Array.ofFn a, _)) ?_
  funext i
  split <;> rfl

def feedForward : Fragment 256 regs regs :=
  scan nil (fun i =>
    let v := reg (here (X := pair regs regs)).fst
    (xorWord.feed ((v i).both (v (8+i)))).keep.map (here.fst.snd.push here.snd)) 8

theorem feedForward_model (v : Array W) : feedForward.model v =
    Array.ofFn fun i : Fin 8 => read v i ^^^ read v (8+i.val) := by
  let f (i : Nat) (a : Array W) := a.push (read v i ^^^ read v (8+i))
  have eq (k : Nat) : iterate f #[] k =
      Array.ofFn fun i : Fin k => read v i ^^^ read v (8+i.val) := by
    induction k with
    | zero => exact Array.ofFn_zero.symm
    | succ k ih => rw [iterate_succ, ih, Array.ofFn_succ (n := k)]; rfl
  exact eq 8

def compression : Fragment 18176 regs regs :=
  ((loop (fun _ => roundCircuit) 7).feed initCircuit).map here.fst |>.seq feedForward

theorem compression_model (words : Array W) : compression.model words = compress words := by
  have h : roundCircuit.model = round := funext round_model
  dsimp only [compression, loop, feed, Fragment.map, Fragment.seq, Route.pure, Route.fst, here, id]
  rw [h, init_model, feedForward_model]
  rfl

/-- Concatenate the eight feed-forward words in little-endian order.
This is a permutation of references and costs no witness slots. -/
def digest : Route regs wordP where
  refs x := Array.ofFn fun i : Fin 256 => (x[i.val/32]?.getD #[])[i.val%32]?.getD 0
  vals v := pack (unpack (v.map BitVec.toNat) 32) 256
  ok z := by
    obtain ⟨sz,fit,lo⟩ := pack_spec (unpack (z.val.2.map BitVec.toNat) 32) 256
    refine ⟨Array.size_ofFn.trans sz.symm, fit, ?_⟩
    intro i hi
    rw [Array.size_ofFn] at hi
    rw [Array.getElem_ofFn, lo i hi]
    obtain ⟨sz',rel⟩ := z.property.2
    simp only [unpack, Array.getElem?_map]
    by_cases hx : i/32 < z.val.1.size
    · have hy : i/32 < z.val.2.size := sz' ▸ hx
      obtain ⟨len,_,live⟩ := rel _ hx hy
      have lt : i%32 < z.val.1[i/32].size := len.symm ▸ Nat.mod_lt _ (by decide)
      rw [Array.getElem?_eq_getElem hx, Array.getElem?_eq_getElem hy, Option.getD_some,
        Array.getElem?_eq_getElem lt]
      exact live _ lt
    · rw [Array.getElem?_eq_none (Nat.le_of_not_lt hx),
        Array.getElem?_eq_none (show z.val.2.size ≤ i/32 by omega)]
      simpa using z.property.1.zero

def decode (pub : Nat → Bool) : Array W :=
  Array.ofFn fun i : Fin 24 => BitVec.ofNat 32 (pack (fun j => pub (32*i.val+j)) 32).data

end Blake3

def blake3Reference (pub : Nat → Bool) : Array Nat :=
  (Blake3.compress (Blake3.decode pub)).map BitVec.toNat

theorem blake3Reference_size (pub : Nat → Bool) : (blake3Reference pub).size = 8 := by
  simp only [blake3Reference, Blake3.compress, Array.size_map, Array.size_ofFn]

def blake3Shape (pub : Nat → Bool) : Shape := ⟨768,18944,768,pub⟩
def blake3Body : Fragment 18176 bank wordP :=
  (Blake3.compression.feed Blake3.inputs).map Blake3.digest

def blake3Run (pub : Nat → Bool) : Word × Machine (blake3Shape pub) :=
  program true 32 24 blake3Body (start (blake3Shape pub))

theorem blake3Body_model (pub : Nat → Bool) :
    blake3Body.model (inputBank (blake3Shape pub) 32 24) =
      pack (unpack (blake3Reference pub) 32) 256 := by
  have h : Blake3.inputs.vals (inputBank (blake3Shape pub) 32 24) = Blake3.decode pub := by
    unfold Blake3.inputs Blake3.decode
    simp only [Blake3.collect, Blake3.narrow, Blake3.wires, word, Route.get, here,
      id, inputBank, Array.getElem?_ofFn, Fin.isLt, ↓reduceDIte, Option.getD_some]
    rfl
  dsimp only [blake3Body, Fragment.map, Fragment.seq, Route.pure, feed]
  rw [h, Blake3.compression_model]
  rfl

theorem blake3Program_certified (pub : Nat → Bool) :
    Certificate (blake3Run pub) (blake3Body.model (inputBank (blake3Shape pub) 32 24)) := by
  unfold blake3Run
  exact program_certificate (blake3Shape pub) true 32 24 blake3Body rfl rfl
    (show 768 ≤ 18944 by decide) (show 768 + 18176 = 18944 by decide)

theorem blake3Cone_certified (pub : Nat → Bool) : CodeInvariant (blake3Run pub).2 :=
  (blake3Program_certified pub).inv

theorem blake3_agrees (pub : Nat → Bool) :
    Agrees (blake3Run pub) pub (blake3Reference pub) 32 := by
  apply (blake3Program_certified pub).kat_true
  rw [blake3Body_model]
  obtain ⟨sz,_,lo⟩ := pack_spec (unpack (blake3Reference pub) 32) 256
  simp only [matchesBits, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    List.mem_range, beq_iff_eq, sz, blake3Reference_size]
  exact ⟨trivial,lo⟩

namespace Blake3

/-! The encoder runs the builder on a test vector. Prove that changing any
public bits changes only the witness, never the emitted code or references. -/

variable {p q : Nat → Bool} {a : Machine (blake3Shape p)} {b : Machine (blake3Shape q)}

private structure Same (a : Machine (blake3Shape p)) (b : Machine (blake3Shape q)) : Prop where
  count : a.m = b.m
  code : a.code = b.code
  ids : a.cells.map Cell.id = b.cells.map Cell.id

private theorem Same.size (h : Same a b) : a.cells.size = b.cells.size := by
  simpa using congrArg Array.size h.ids

private theorem read_id {s : Shape} (m : Machine s) (i : Ref) :
    (m.read i).id = (m.cells.map Cell.id)[i]?.getD 0 := by
  by_cases hi : i < m.cells.size <;> simp [Machine.read, Cell.load, lit, hi]

private theorem Same.read (h : Same a b) (i : Ref) : (a.read i).id = (b.read i).id := by
  rw [read_id, h.ids, read_id]

private theorem Same.literal (h : Same a b) (x : Bool) :
    Same (literal x a).2 (literal x b).2 := by
  exact ⟨h.count, h.code, by simp only [Circuits.literal, Machine.save, Array.map_push, h.ids, lit]⟩

private theorem Same.input (h : Same a b) : Same (input a).2 (input b).2 := by
  constructor <;> simp only [Circuits.input, Machine.next, Machine.step, Machine.save, Array.map_push,
    h.ids, h.count, h.code, Shape.wire] <;> rfl

private theorem same_load (p q : Nat → Bool) (n : Nat) :
    Same (loadInputs (blake3Shape p) true n) (loadInputs (blake3Shape q) true n) := by
  induction n with
  | zero =>
    have h : Same (start (blake3Shape p)) (start (blake3Shape q)) := ⟨rfl,rfl,by simp [start]⟩
    exact (h.literal false).literal true
  | succ _ ih => exact ih.input

private theorem Same.publish (h : Same a b) (r : Word) :
    Same (publish a r) (publish b r) :=
  ⟨h.count, by simp only [Circuits.publish,Machine.withOutputs,h.read,h.code], h.ids⟩

variable {n m : Nat} {X Y Z : Port}

private def Stable (f : Fragment n X Y) : Prop :=
  ∀ {p q : Nat → Bool} {a : Machine (blake3Shape p)} {b : Machine (blake3Shape q)},
    Same a b → ∀ x, (f.run x a).1 = (f.run x b).1 ∧ Same (f.run x a).2 (f.run x b).2

private theorem stable_adder : Stable adder := by
  intro p q a b h x
  refine ⟨by simp only [adder,fa,h.size], ?_⟩
  constructor <;> simp only [adder, fa, Machine.next, Machine.step, Machine.save, Array.map_push,
    h.read, h.ids, h.count, h.code, Shape.wire, Shape.temp] <;> rfl

private theorem stable_pure (r : Route X Y) : Stable r.pure :=
  fun h _ => ⟨rfl,h⟩

private theorem stable_feed {f : Fragment n Y Z} (r : Route X Y) (h : Stable f) :
    Stable (f.feed r) := fun hab x => h hab (r.refs x)

private theorem stable_seq {f : Fragment n X Y} {g : Fragment m Y Z}
    (hf : Stable f) (hg : Stable g) : Stable (f.seq g) := by
  intro p q a b h x
  obtain ⟨e,v⟩ := hf h x
  change (g.run (f.run x a).1 (f.run x a).2).1 = (g.run (f.run x b).1 (f.run x b).2).1 ∧
    Same (g.run (f.run x a).1 (f.run x a).2).2 (g.run (f.run x b).1 (f.run x b).2).2
  rw [e]
  exact hg v _

private theorem stable_map {f : Fragment n X Y} (r : Route Y Z) (hf : Stable f) :
    Stable (f.map r) := stable_seq hf (stable_pure r)

private theorem stable_keep {f : Fragment n X Y} (hf : Stable f) : Stable f.keep := by
  intro p q a b h x
  obtain ⟨e,v⟩ := hf h x
  exact ⟨congrArg (Prod.mk x) e, v⟩

private theorem stable_loop {f : Nat → Fragment n X X} (k : Nat) (h : ∀ i, Stable (f i)) :
    Stable (loop f k) := by
  induction k with
  | zero => exact fun h _ => ⟨rfl,h⟩
  | succ k ih =>
    intro p q a b hab x
    rw [loop_run_succ,loop_run_succ]
    exact stable_seq ih (h k) hab x

private theorem stable_scan (init : Route X Y) {step : Nat → Fragment n (pair X Y) Y}
    (k : Nat) (h : ∀ i, Stable (step i)) : Stable (scan init step k) := by
  let body (i : Nat) := (step i).keep.map (here.fst.fst.both here.snd)
  have hs : ∀ i, Stable (body i) := fun i => stable_map _ (stable_keep (h i))
  intro p q a b hab x
  exact stable_map here.snd (stable_feed (here.both init) (stable_loop k hs)) hab x

private theorem stable_wordOp {f : Fragment n X wordP} (op : X.V → W) (eq)
    (hf : Stable f) : Stable (wordOp f op eq) := fun h x => hf h x

private theorem stable_add : Stable add := by
  unfold add
  apply stable_wordOp
  apply stable_feed
  apply stable_map
  apply stable_scan
  intro i
  exact stable_map _ (stable_keep (stable_feed _ stable_adder))

private theorem stable_xor : Stable xorWord := by
  unfold xorWord
  apply stable_wordOp
  unfold tabulate
  apply stable_scan
  intro i
  exact stable_map _ (stable_keep (stable_feed _ (stable_map _ (stable_feed _ stable_adder))))

private theorem stable_half (r t : Nat) : Stable (half r t) := by
  unfold half xorRot
  apply stable_map
  apply stable_seq
  · apply stable_seq
    · apply stable_seq
      · exact stable_keep (stable_seq (stable_keep (stable_feed _ stable_add)) (stable_feed _ stable_add))
      · exact stable_keep (stable_feed _ (stable_map _ stable_xor))
    · exact stable_keep (stable_feed _ stable_add)
  · exact stable_keep (stable_feed _ (stable_map _ stable_xor))

private theorem stable_mix (i : Nat) : Stable (mixCircuit i) := by
  have g : Stable gCircuit :=
    stable_seq (stable_keep (stable_feed _ (stable_half 16 12))) (stable_feed _ (stable_half 8 7))
  unfold mixCircuit
  split
  apply stable_map
  apply stable_keep
  apply stable_feed
  exact g

private theorem stable_body : Stable blake3Body := by
  have r : Stable roundCircuit := stable_map _ (stable_keep (stable_loop 8 stable_mix))
  have ff : Stable feedForward := stable_scan _ 8 fun _ =>
    stable_map _ (stable_keep (stable_feed _ stable_xor))
  have c : Stable compression :=
    stable_seq (stable_map _ (stable_feed _ (stable_loop 7 (fun _ => r)))) ff
  unfold blake3Body
  apply stable_map
  apply stable_feed
  exact c

private theorem same_program (p q : Nat → Bool) (body : Fragment n bank wordP)
    (h : Stable body) :
    Same (program true 32 24 body (start (blake3Shape p))).2
      (program true 32 24 body (start (blake3Shape q))).2 := by
  obtain ⟨e,v⟩ := h (same_load p q 768) (refBank 32 24)
  change Same (publish _ (body.run _ (loadInputs (blake3Shape p) true 768)).1)
    (publish _ (body.run _ (loadInputs (blake3Shape q) true 768)).1)
  rw [e]
  exact v.publish _

theorem same_descriptor (p q : Nat → Bool) :
    ConeDesc.ofMachine "blake3" (blake3Run p).2 = ConeDesc.ofMachine "blake3" (blake3Run q).2 := by
  have h : Same (blake3Run p).2 (blake3Run q).2 := same_program p q blake3Body stable_body
  simp only [ConeDesc.ofMachine,h.count,h.code]
  rfl

end Blake3

/-- Official unkeyed test_vectors.json case input_len = 64. Bytes 00..3f
follow the IV, and the first 32 digest bytes are grouped as LE words.
https://github.com/BLAKE3-team/BLAKE3/blob/master/test_vectors/test_vectors.json -/
def blake3KatInput (i : Nat) : Bool :=
  if i < 256 then unpack iv 32 i else ((i-256)/8).testBit (i%8)

def blake3KatHash : Array Nat :=
  #[0x4171ed4e, 0xd45c4aea, 0x6b6088b7, 0xe2463fd2,
    0xac9caf12, 0x7ddcaceb, 0xc76d4c1f, 0x981b51f2]

/-- The single descriptor encoded by EmitCone, independent of the verifier's input. -/
def blake3Cone : ConeDesc := ConeDesc.ofMachine "blake3" (blake3Run blake3KatInput).2

/-- Every accepting integer witness is the Boolean DAG trace and every
public output bit agrees with the 32-bit compression function. -/
theorem blake3_sound_over_Z (pub out : Nat → Bool) (w : Vec)
    (sat : evalCone blake3Cone pub out w = true) :
    ExactRun (blake3Run pub) out w ∧
      ∀ i, i < 256 → out i = unpack (blake3Reference pub) 32 i := by
  rw [blake3Cone, Blake3.same_descriptor blake3KatInput pub] at sat
  have cert := blake3Program_certified pub
  have run := cert.sound "blake3" out w sat
  refine ⟨run, fun i hi => ?_⟩
  obtain ⟨sz,_,live⟩ := cert.values
  rw [blake3Body_model] at sz live
  obtain ⟨len,_,lo⟩ := pack_spec (unpack (blake3Reference pub) 32) 256
  have lt : i < (blake3Run pub).1.size := by rwa [sz, len]
  exact (run.2.2.2 i lt).trans ((live i lt).2.trans (lo i hi))

/-- The converse also holds. Only the committed slots and 256 output
bits are constrained, since both functions have unused tails. -/
theorem blake3_iff (pub out : Nat → Bool) (w : Vec) :
    evalCone blake3Cone pub out w = true ↔
      Pinned (blake3Run pub) w out (unpack (blake3Reference pub) 32) 256 := by
  rw [blake3Cone, Blake3.same_descriptor blake3KatInput pub]
  have h := kat_iff_pinned (blake3Program_certified pub) (show 768 ≤ 18944 by decide)
    "blake3" (blake3_agrees pub) w out
  rw [blake3Reference_size] at h
  exact h

theorem blake3_complete (pub : Nat → Bool) :
    evalCone blake3Cone pub (unpack (blake3Reference pub) 32)
      (witnessOfDag (blake3Run pub).2.dag pub) = true :=
  (blake3_iff ..).2 ⟨fun _ _ => rfl, fun _ _ => rfl⟩

theorem blake3_round_trip (pub : Nat → Bool) :
    let out := unpack (blake3Reference pub) 32
    let w := witnessOfDag (blake3Run pub).2.dag pub
    evalCone blake3Cone pub out w = true ∧ ExactRun (blake3Run pub) out w :=
  ⟨blake3_complete pub, (blake3_sound_over_Z pub _ _ (blake3_complete pub)).1⟩

set_option maxRecDepth 10000 in
set_option maxHeartbeats 2000000 in
theorem blake3_reference_kat : blake3Reference blake3KatInput = blake3KatHash := by
  decide +kernel

theorem blake3_kat_true : Agrees (blake3Run blake3KatInput) blake3KatInput blake3KatHash 32 := by
  rw [← blake3_reference_kat]
  exact blake3_agrees _

theorem blake3_descriptor_kat :
    let a := (blake3Run blake3KatInput).2
    evalCone blake3Cone blake3KatInput (unpack blake3KatHash 32)
      (witnessOfDag a.dag blake3KatInput) = true := by
  rw [← blake3_reference_kat]
  exact blake3_complete blake3KatInput

end Spliff.Circuits

namespace Spliff.Circuits.Compact
open Fragment (iterate iterate_succ)

def Route.write {X : Port} (v : Route X regs) (i : Nat) (w : Route X word) : Route X regs where
  refs x := (v.refs x).setIfInBounds i (w.refs x)
  vals y := (v.vals y).setIfInBounds i (w.vals y)
  ok := by
    intro cap p a x y z
    obtain ⟨sz,h⟩ := v.ok z
    refine ⟨by simp only [Array.size_setIfInBounds,sz],fun j hj hk => ?_⟩
    simp only [Array.size_setIfInBounds] at hj hk
    rw [Array.getElem_setIfInBounds hj,Array.getElem_setIfInBounds hk]
    split
    · exact w.ok z
    · exact h j hj hk

namespace Blake

abbrev two := pair word word
abbrev quad := pair two two
abbrev halfIn := pair quad word
abbrev state := pair regs regs

def xorRot (k : Nat) : Block 32 two word :=
  let x := here (X := two)
  lanes (fun i =>
    let j := (i+k)%32
    (adder.feed ((x.fst.atBit j).three (x.snd.atBit j) (Route.lit false))).map here.snd)
    (fun p => (p.1 ^^^ p.2).rotateRight k) (by
      intro y i hi
      simp only [Block.map,Block.seq,Route.pure,Route.snd,Block.feed,adder,Route.three,
        Route.both,Route.lit,Route.atBit_val,Route.fst,x,here,id,Bool.xor_false,
        BitVec.testBit_toNat,rotated _ _ _ hi,BitVec.getLsbD_xor])

/-- Each half of G spends 33 slots on the three-word sum and 32 each on
the two XORs and the other addition. -/
def half (r t : Nat) : Block 129 halfIn quad :=
  let p := here (X := halfIn)
  let a := plus3 p.fst.fst.fst p.fst.fst.snd p.snd
  let d := (xorRot r).feed (here.fst.fst.snd.snd.both here.snd : Route (pair halfIn word) two)
  let ad := a.keep.seq d.keep
  let z := here (X := pair (pair halfIn word) word)
  let c := plus2 z.fst.fst.fst.snd.fst z.snd
  let adc := ad.seq c.keep
  let y := here (X := pair (pair (pair halfIn word) word) word)
  let b := (xorRot t).feed (y.fst.fst.fst.fst.fst.snd.both y.snd)
  (adc.seq b.keep).map ((here.fst.fst.fst.snd.both here.snd).both
    (here.fst.snd.both here.fst.fst.snd))

def g : Block 258 (pair quad two) quad :=
  let first := (half 16 12).feed (here.fst.both here.snd.fst : Route (pair quad two) halfIn)
  first.keep.seq ((half 8 7).feed (here.snd.both here.fst.snd.snd))

theorem g_model (a b c d x y : W) :
    g.model (((a,b),(c,d)), (x,y)) = Blake3.g a b c d x y := rfl

def mix (i : Nat) : Block 258 state state :=
  let (a,b,c,d) := Blake3.lanes i
  let v := (here (X := state)).fst.reg
  let m := (here (X := state)).snd.reg
  let args := ((v a).both (v b)).both ((v c).both (v d))
  let f := g.feed (args.both ((m (2*i)).both (m (2*i+1))))
  let z := here (X := pair state quad)
  let ab := (z.fst.fst.write a z.snd.fst.fst).write b z.snd.fst.snd
  let cd := (ab.write c z.snd.snd.fst).write d z.snd.snd.snd
  f.keep.map (cd.both z.fst.snd)

theorem mix_model (i : Nat) (s : Blake3.State) : (mix i).model s = Blake3.mix i s := by
  dsimp only [mix,Block.keep,Block.map,Block.feed,Block.seq,Route.pure,
    here,Route.fst,Route.snd,Route.both,Route.reg,Route.write,id]
  rw [g_model]
  rfl

def round : Block 2064 state state :=
  (Block.loop mix 8).keep.map
    (here.snd.fst.both (Route.collect 16 fun i => here.fst.snd.reg (Blake3.perm i)))

theorem round_model (s : Blake3.State) : round.model s = Blake3.round s := by
  have h : (fun i => (mix i).model) = Blake3.mix := funext fun i => funext (mix_model i)
  dsimp only [round,Block.loop,Block.keep,Block.map,Block.seq,Route.pure,
    here,Route.fst,Route.snd,Route.both,id]
  rw [h]
  rfl

def init : Route regs state :=
  let v := Route.collect 16 fun i => if i < 8 then (here (X := regs)).reg i
    else Route.constant (Blake3.read Blake3.params (i-8))
  v.both (Route.collect 16 fun i => here.reg (8+i))

theorem init_model (x : Array W) : init.vals x = Blake3.initial x := by
  unfold init Blake3.initial
  simp only [Route.both,Route.collect]
  refine congrArg (fun a => (Array.ofFn a,_)) ?_
  funext i
  split <;> rfl

def finish : Block 256 regs regs :=
  let step (i : Nat) : Block 32 state state :=
    let v := (here (X := state)).fst.reg
    ((xorRot 0).feed ((v i).both (v (8+i)))).keep.map
      (here.fst.fst.both (here.fst.snd.push here.snd))
  ((Block.loop step 8).feed (here.both Route.nil)).map here.snd

theorem finish_model (v : Array W) : finish.model v =
    Array.ofFn fun i : Fin 8 => Blake3.read v i ^^^ Blake3.read v (8+i.val) := by
  let f (i : Nat) (s : Blake3.State) :=
    (s.1,s.2.push (Blake3.read s.1 i ^^^ Blake3.read s.1 (8+i)))
  have eq (k : Nat) : iterate f (v,#[]) k =
      (v,Array.ofFn fun i : Fin k => Blake3.read v i ^^^ Blake3.read v (8+i.val)) := by
    induction k with
    | zero => rw [Array.ofFn_zero]; rfl
    | succ k ih => rw [iterate_succ,ih,Array.ofFn_succ (n := k)]; rfl
  have xor_eq (x : two.V) : (xorRot 0).model x = x.1 ^^^ x.2 := by
    change (x.1 ^^^ x.2).rotateRight 0 = _
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    rw [rotated _ _ _ hi,Nat.add_zero,Nat.mod_eq_of_lt hi]
  dsimp only [finish,Block.map,Block.seq,Block.keep,Block.feed,Block.loop,Route.pure,
    Route.both,Route.fst,Route.snd,Route.push,Route.nil,here,id,Route.reg]
  simp only [xor_eq]
  exact congrArg Prod.snd (eq 8)

def body : Block 14704 regs regs :=
  ((Block.loop (fun _ => round) 7).feed init).map here.fst |>.seq finish

theorem body_model (words : Array W) : body.model words = Blake3.compress words := by
  have h : round.model = Blake3.round := funext round_model
  dsimp only [body,Block.loop,Block.feed,Block.map,Block.seq,Route.pure,Route.fst,here,id]
  rw [h,init_model,finish_model]
  rfl

end Blake
end Spliff.Circuits.Compact

namespace Spliff.Circuits

def blake3CompactBody : Compact.Block 14704 Compact.regs Compact.regs :=
  Compact.Blake.body.withModel Blake3.compress Compact.Blake.body_model

def blake3CompactCone := Compact.descriptor "blake3-compact" blake3CompactBody

theorem blake3Compact_certified (p : Compact.Public) :
    Compact.Certified blake3CompactCone p (blake3Reference p) := by
  apply Compact.certified "blake3-compact" blake3CompactBody
  exact Array.size_ofFn

theorem blake3Compact_size : blake3CompactCone.n = 15472 ∧
    blake3CompactCone.rows.length = 15472 :=
  ⟨rfl,(blake3Compact_certified (fun _ => false)).1⟩

theorem blake3Compact_kat :
    Compact.Certified blake3CompactCone blake3KatInput blake3KatHash := by
  rw [← blake3_reference_kat]
  exact blake3Compact_certified _

end Spliff.Circuits
