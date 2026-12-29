import Spliff.Builder
namespace Spliff.Circuits
open PositiveConeGram.TopLevel

def rc : Array Nat := #[
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]
def iv : Array Nat := #[0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                        0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19]

def blockWords (msg : String) : Array Nat := Id.run do
  let bytes := msg.toUTF8
  let mut w := #[]
  for i in [:16] do
    let mut a := 0
    for j in [:4] do
      let k := 4*i+j
      let b := if h : k < bytes.size then bytes[k].toNat else
        if k = bytes.size then 128 else if k ≥ 56 then
          ((8*bytes.size) >>> (8*(63-k))) % 256 else 0
      a := a*256+b
    w := w.push a
  return w

def ror (width x k : Nat) := (x >>> k) ||| ((x <<< (width-k)) % (2^width))

/-- Pure one-block word reference, for messages of at most 55 bytes. -/
def evalSha256Pure (msg : String) : Array Nat := Id.run do
  if msg.toUTF8.size > 55 then return #[]
  let mut w := blockWords msg
  let rr := ror 32
  for i in [16:64] do
    let x := w[i-15]!
    let y := w[i-2]!
    let s := rr x 7 ^^^ rr x 18 ^^^ (x >>> 3)
    let t := rr y 17 ^^^ rr y 19 ^^^ (y >>> 10)
    w := w.push ((w[i-16]! + s + w[i-7]! + t) % (2^32))
  let mut v := iv
  for i in [:64] do
    let a := v[0]!
    let b := v[1]!
    let c := v[2]!
    let e := v[4]!
    let ch := (e &&& v[5]!) ^^^ ((0xffffffff ^^^ e) &&& v[6]!)
    let maj := (a &&& b) ^^^ (a &&& c) ^^^ (b &&& c)
    let t := v[7]! + (rr e 6 ^^^ rr e 11 ^^^ rr e 25) + ch + rc[i]! + w[i]!
    let u := (rr a 2 ^^^ rr a 13 ^^^ rr a 22) + maj
    v := #[(t+u) % (2^32),a,b,c,(v[3]!+t) % (2^32),e,v[5]!,v[6]!]
  return (Array.range 8).map fun i => (iv[i]! + v[i]!) % (2^32)

def abc : Array Nat := #[0xba7816bf,0x8f01cfea,0x414140de,0x5dae2223,
                         0xb00361a3,0x96177a9c,0xb410ff61,0xf20015ad]

def keys : Array Nat := Id.run do
  let mut k := #[0x0706050403020100,0x0f0e0d0c0b0a0908]
  for i in [:66] do
    let x := k[i+1]!
    let b := (0x17369f885192c0ef5 >>> i) % 2
    k := k.push (k[i]! ^^^ ror 64 x 3 ^^^ ror 64 x 4 ^^^ 0xfffffffffffffffc ^^^ b)
  return k

def unpack (w : Array Nat) (width i : Nat) :=
  (w[i/width]?.getD 0).testBit (i%width)
def shaShape (msg : String) : Shape := ⟨768,27648,768,unpack (iv ++ blockWords msg) 32⟩
def simonShape (pub : Nat → Bool) : Shape := ⟨128,8704,0,pub⟩
def plain := unpack #[0x6373656420737265,0x6c6c657661727420] 64
def cipher : Array Nat := #[0x49681b1e1e54fe3f,0x65aa832af84e0bbc]

open PositiveConeGram.SchwartzZippel PositiveConeGram.Gates
variable {s : Shape}

/-! Each fragment has a fixed slot cost, a small Boolean interpreter and a
builder. The simulation below tracks physical wires across later allocations.
Only the Boolean interpreter needs to reduce in the kernel for a test vector. -/

def Live (a : Machine s) (r : Ref) (v : Bool) :=
  r < a.cells.size ∧ (a.read r).v = v

def Extends (a b : Machine s) := ∀ r v, Live a r v → Live b r v

private theorem Extends.trans {a b c : Machine s} (h : Extends a b) (k : Extends b c) :
    Extends a c := fun r v hv => k r v (h r v hv)

private theorem live_iff (a : Machine s) (i : Ref) (v : Bool) :
    Live a i v ↔ (a.cells[i]?).map Cell.value = some v := by
  by_cases h : i < a.cells.size
  · simp [Live, Machine.read, Cell.load, h]
  · simp [Live, h]

structure Ready (a : Machine s) (bound := s.ties) : Prop where
  inv : CodeInvariant a
  cover : ∀ i, FreshInputs a.dag i = false → i < s.ties
  rows : a.code.rows.size = a.m
  empty : a.code.outputs.toList = []
  accepted : evalDag a.dag s.sample = true
  filled : bound ≤ a.m
  tied : ∀ i, i < a.m → i < s.ties → witnessOfDag a.dag s.sample i = boolToInt (s.sample i)
  zero : Live a 0 false
  one : Live a 1 true

structure Port where
  R : Type
  V : Type
  rel : {s : Shape} → Machine s → R → V → Prop
  mono : ∀ {s : Shape} {a b : Machine s}, Extends a b → ∀ {x y}, rel a x y → rel b x y

abbrev bit : Port := ⟨Ref, Bool, Live, fun {_ _ _} h {_ _} v => h _ _ v⟩

abbrev pair (X Y : Port) : Port where
  R := X.R × Y.R
  V := X.V × Y.V
  rel a x y := X.rel a x.1 y.1 ∧ Y.rel a x.2 y.2
  mono h _ _ v := ⟨X.mono h v.1, Y.mono h v.2⟩

abbrev many (X : Port) : Port where
  R := Array X.R
  V := Array X.V
  rel a x y := x.size = y.size ∧ ∀ i (hi : i < x.size) (hj : i < y.size), X.rel a x[i] y[i]
  mono h _ _ v := ⟨v.1, fun i hi hj => X.mono h (v.2 i hi hj)⟩

structure Bits where
  size : Nat
  data : Nat
  deriving Inhabited

def Bits.push (v : Bits) (b : Bool) : Bits :=
  ⟨v.size+1, v.data ||| (b.toNat <<< v.size)⟩

def Bits.append (v w : Bits) : Bits :=
  ⟨v.size+w.size, v.data ||| (w.data <<< v.size)⟩

def Bits.Fits (v : Bits) := ∀ i, v.size ≤ i → v.data.testBit i = false

private theorem Bits.push_lt (v : Bits) (b : Bool) (i : Nat) (h : i < v.size) :
    (v.push b).data.testBit i = v.data.testBit i := by
  simp [push,Nat.testBit_or,Nat.testBit_shiftLeft,Nat.not_le.mpr h]

private theorem Bits.Fits.last {v : Bits} (h : v.Fits) (b : Bool) :
    (v.push b).data.testBit v.size = b := by
  simp [push,Nat.testBit_or,Nat.testBit_shiftLeft,h _ (Nat.le_refl _)]
  cases b <;> rfl

private theorem Bits.Fits.push {v : Bits} (h : v.Fits) (b : Bool) : (v.push b).Fits := by
  intro i hi
  change v.size+1 ≤ i at hi
  obtain ⟨k,hk⟩ := Nat.exists_eq_succ_of_ne_zero (show i-v.size ≠ 0 by omega)
  simp only [Bits.push,Nat.testBit_or,Nat.testBit_shiftLeft,h i (by omega),hk,Nat.testBit_succ]
  cases b <;> simp

abbrev wordP : Port where
  R := Word
  V := Bits
  rel a x y := x.size = y.size ∧ y.Fits ∧ ∀ i (hi : i < x.size), Live a x[i] (y.data.testBit i)
  mono h _ _ v := ⟨v.1,v.2.1,fun i hi => h _ _ (v.2.2 i hi)⟩

abbrev bank := many wordP

/-- Valid inputs to a route. Constants and empty banks do not inspect
the source, while wire selectors can rely on its bounds. -/
abbrev Arguments (X : Port) (a : Machine s) :=
  {z : X.R × X.V // Ready a ∧ X.rel a z.1 z.2}

structure Route (X Y : Port) where
  refs : X.R → Y.R
  vals : X.V → Y.V
  ok : ∀ {s : Shape} {a : Machine s} (z : Arguments X a), Y.rel a (refs z.val.1) (vals z.val.2)

variable {X Y Z U : Port} {n m : Nat}

def here : Route X X := ⟨id, id, fun z => z.property.2⟩

namespace Route
def fst (r : Route X (pair Y Z)) : Route X Y :=
  ⟨fun x => (r.refs x).1, fun y => (r.vals y).1, fun z => (r.ok z).1⟩
def snd (r : Route X (pair Y Z)) : Route X Z :=
  ⟨fun x => (r.refs x).2, fun y => (r.vals y).2, fun z => (r.ok z).2⟩
def both (r : Route X Y) (t : Route X Z) : Route X (pair Y Z) :=
  ⟨fun x => (r.refs x,t.refs x), fun y => (r.vals y,t.vals y), fun z => ⟨r.ok z,t.ok z⟩⟩
def constBit (b : Bool) : Route X bit :=
  ⟨fun _ => b.toNat, fun _ => b, fun z => by cases b; exact z.property.1.zero; exact z.property.1.one⟩
def nil : Route X (many Y) :=
  ⟨fun _ => #[], fun _ => #[], fun _ => ⟨rfl, by simp⟩⟩
def get (r : Route X (many Y)) (i : Nat) (d : Route X Y) : Route X Y :=
  ⟨fun x => (r.refs x)[i]?.getD (d.refs x), fun y => (r.vals y)[i]?.getD (d.vals y), by
    intro s a z
    obtain ⟨sz,hr⟩ := r.ok z
    by_cases hi : i < (r.refs z.val.1).size
    · have hj : i < (r.vals z.val.2).size := sz ▸ hi
      rw [Array.getElem?_eq_getElem hi, Array.getElem?_eq_getElem hj]
      exact hr i hi hj
    · rw [Array.getElem?_eq_none (Nat.le_of_not_lt hi),
          Array.getElem?_eq_none (show (r.vals z.val.2).size ≤ i by omega)]
      exact d.ok z⟩
def empty : Route X wordP :=
  ⟨fun _ => #[], fun _ => ⟨0,0⟩, fun _ =>
     ⟨rfl,fun i _ => Nat.zero_testBit i, by simp⟩⟩

def wire (r : Route X wordP) (i : Nat) : Route X bit :=
  ⟨fun x => (r.refs x)[i]?.getD 0, fun y => (r.vals y).data.testBit i, by
    intro s a z
    obtain ⟨sz,fit,hr⟩ := r.ok z
    by_cases hi : i < (r.refs z.val.1).size
    · rw [Array.getElem?_eq_getElem hi]; exact hr i hi
    · rw [Array.getElem?_eq_none (Nat.le_of_not_lt hi),fit i (by omega)]
      exact z.property.1.zero⟩

def word (r : Route X bank) (i : Nat) := r.get i empty

def snoc (r : Route X wordP) (t : Route X bit) : Route X wordP :=
  ⟨fun x => (r.refs x).push (t.refs x), fun y => (r.vals y).push (t.vals y), by
    intro s a z
    obtain ⟨sz,fit,hr⟩ := r.ok z
    refine ⟨by simp [Bits.push,sz],fit.push _,?_⟩
    intro i hi
    rw [Array.getElem_push]
    split
    · next lt =>
      rw [Bits.push_lt _ _ _ (by omega)]
      exact hr _ lt
    · simp only [Array.size_push] at hi
      rw [show i = (r.vals z.val.2).size by omega,fit.last]
      exact t.ok z⟩

def push (r : Route X (many Y)) (t : Route X Y) : Route X (many Y) :=
  ⟨fun x => (r.refs x).push (t.refs x), fun y => (r.vals y).push (t.vals y), by
    intro s a z
    obtain ⟨sz,hr⟩ := r.ok z
    refine ⟨by simp [sz], ?_⟩
    intro i hi hj
    rw [Array.getElem_push, Array.getElem_push]
    split <;> split
    · exact hr i _ _
    · omega
    · omega
    · exact t.ok z⟩
def append (r t : Route X wordP) : Route X wordP :=
  ⟨fun x => r.refs x ++ t.refs x, fun y => (r.vals y).append (t.vals y), by
    intro s a z
    obtain ⟨sz,fr,hr⟩ := r.ok z
    obtain ⟨st,ft,ht⟩ := t.ok z
    refine ⟨by simp [Bits.append,sz,st],?_,?_⟩
    · intro i hi
      simp only [Bits.append] at hi
      simp [Bits.append,Nat.testBit_or,Nat.testBit_shiftLeft,fr i (by omega),ft (i-(r.vals z.val.2).size) (by omega)]
    · intro i hi
      rw [Array.getElem_append]
      split
      · next lt =>
        simp only [Bits.append,Nat.testBit_or,Nat.testBit_shiftLeft,
          decide_eq_false (show ¬ i ≥ (r.vals z.val.2).size by omega), Bool.false_and,Bool.or_false]
        exact hr _ lt
      · next ge =>
        simp only [Bits.append,Nat.testBit_or,Nat.testBit_shiftLeft,
          decide_eq_true (show i ≥ (r.vals z.val.2).size by omega),fr i (by omega),Bool.true_and,Bool.false_or]
        simp only [sz]
        apply ht⟩
end Route

structure Fragment (n : Nat) (X Y : Port) where
  run : {s : Shape} → X.R → Build s Y.R
  model : X.V → Y.V
  sound : ∀ {s : Shape} (a : Machine s) (x : X.R) (y : X.V),
    (Ready a ∧ a.m + n ≤ s.slots) → X.rel a x y →
    let z := run x a
    Ready z.2 ∧ z.2.m = a.m + n ∧ Extends a z.2 ∧ Y.rel z.2 z.1 (model y)

def Route.pure (r : Route X Y) : Fragment 0 X Y where
  run x := Pure.pure (r.refs x)
  model := r.vals
  sound _ x y h v := ⟨h.1,rfl,fun _ _ hv => hv,r.ok ⟨(x,y),h.1,v⟩⟩

namespace Fragment
def feed (f : Fragment n Y Z) (r : Route X Y) : Fragment n X Z where
  run x := f.run (r.refs x)
  model y := f.model (r.vals y)
  sound a x y h v := f.sound a _ _ h (r.ok ⟨(x,y),h.1,v⟩)

def seq (f : Fragment n X Y) (g : Fragment m Y Z) : Fragment (n+m) X Z where
  run x := do g.run (← f.run x)
  model y := g.model (f.model y)
  sound a x y hl v := by
    obtain ⟨h,l⟩ := hl
    obtain ⟨b,sz,e,w⟩ := f.sound a x y ⟨h,by omega⟩ v
    obtain ⟨c,sz',e',u⟩ := g.sound _ _ _ ⟨b,by omega⟩ w
    exact ⟨c,sz'.trans (by rw [sz, Nat.add_assoc]),e.trans e',u⟩

def fork (f : Fragment n X Y) (g : Fragment m X Z) : Fragment (n+m) X (pair Y Z) where
  run x := do return (← f.run x, ← g.run x)
  model y := (f.model y,g.model y)
  sound a x y hl v := by
    obtain ⟨h,l⟩ := hl
    obtain ⟨b,sz,e,w⟩ := f.sound a x y ⟨h,by omega⟩ v
    obtain ⟨c,sz',e',u⟩ := g.sound _ _ _ ⟨b,by omega⟩ (X.mono e v)
    exact ⟨c,sz'.trans (by rw [sz, Nat.add_assoc]),e.trans e',Y.mono e' w,u⟩

def map (f : Fragment n X Y) (r : Route Y Z) : Fragment n X Z := f.seq r.pure
def keep (f : Fragment n X Y) : Fragment n X (pair X Y) := f.fork here.pure |>.map
  (here.snd.both here.fst)

private def loopAux (f : Nat → Fragment n X X) : (k : Nat) → Fragment (n*k) X X
  | 0 => here.pure
  | k+1 => (loopAux f k).seq (f k)

def iterate {α : Type} (step : Nat → α → α) (x : α) : Nat → α
  | 0 => x
  | i+1 => step i (iterate step x i)

def loop (f : Nat → Fragment n X X) (k : Nat) : Fragment (n*k) X X :=
  { loopAux f k with
    model := fun y => iterate (fun i => (f i).model) y k
    sound := by
      intro s a x y hl v
      obtain ⟨h,l⟩ := hl
      have eq : iterate (fun i => (f i).model) y k = (loopAux f k).model y := by
        clear l
        induction k with
        | zero => rfl
        | succ i ih => rw [iterate,ih]; rfl
      dsimp only
      rw [eq]
      exact (loopAux f k).sound a x y ⟨h,l⟩ v }
end Fragment

private theorem grows {a b : Machine s}
    (h : ∀ i, i < a.cells.size → b.cells[i]? = a.cells[i]?) : Extends a b := by
  intro r v hr
  rw [live_iff,h r hr.1]
  exact (live_iff ..).mp hr

private theorem grew {a b : Machine s}
    (ha : Ready a) (e : Extends a b) (inv : CodeInvariant b)
    (le : a.m ≤ b.m) (rows : b.code.rows.size = b.m)
    (empty : b.code.outputs.toList = [])
    (fresh : FreshInputs b.dag = FreshInputs a.dag)
    (ev : evalDag b.dag s.sample = evalDag a.dag s.sample)
    (tie : ∀ i, i < a.m → witnessOfDag b.dag s.sample i = witnessOfDag a.dag s.sample i) :
    Ready b := by
  refine ⟨inv,by rw [fresh]; exact ha.cover,rows,empty,ev.trans ha.accepted,
    Nat.le_trans ha.filled le,?_,e _ _ ha.zero,e _ _ ha.one⟩
  intro i _ hi
  have lt := Nat.lt_of_lt_of_le hi ha.filled
  exact (tie i lt).trans (ha.tied i lt hi)

abbrev triple := pair bit (pair bit bit)
abbrev seven := pair triple (pair bit triple)

def adder : Fragment 1 triple (pair bit bit) where
  run x := fa x.1 x.2.1 x.2.2
  model x := ((x.1 && x.2.1) || (x.1 && x.2.2) || (x.2.1 && x.2.2), xor (xor x.1 x.2.1) x.2.2)
  sound a x y hl v := by
    obtain ⟨h,l⟩ := hl
    obtain ⟨inv,sz⟩ := codeInvariant_fa x.1 x.2.1 x.2.2 h.inv l
    have e : Extends a (fa x.1 x.2.1 x.2.2 a).2 := by
      apply grows
      intro i hi
      simp only [fa,Machine.next,Machine.save,Machine.step,Array.getElem?_push,Array.size_push,
        Nat.ne_of_lt hi,Nat.ne_of_lt (Nat.lt_succ_of_lt hi),↓reduceIte]
    refine ⟨grew h e inv (by rw [sz]; omega) ?_ h.empty rfl rfl ?_,sz,e,?_,?_⟩
    · change (a.code.rows.push _).size = a.m+1
      rw [Array.size_push,h.rows]
    · intro i hi
      change witnessOfDag (.fullAdder a.dag _ _ _) _ _ = _
      simp [witnessOfDag,hi]
    · apply (live_iff ..).mpr
      simp only [fa,Machine.next,Machine.save,Machine.step,Array.getElem?_push,Array.size_push,
        Nat.ne_of_lt (Nat.lt_succ_self _),↓reduceIte,Option.map_some,v.1.2,v.2.1.2,v.2.2.2]
    · apply (live_iff ..).mpr
      simp only [fa,Machine.next,Machine.save,Machine.step,Array.getElem?_push,Array.size_push,
        ↓reduceIte,Option.map_some,v.1.2,v.2.1.2,v.2.2.2]

def skipAdder : Fragment 2 seven triple where
  run x := skip x.1.1 x.1.2.1 x.1.2.2 x.2.1 x.2.2.1 x.2.2.2.1 x.2.2.2.2
  model x :=
    let c := sum7Bool x.1.1 x.1.2.1 x.1.2.2 x.2.1 x.2.2.1 x.2.2.2.1 x.2.2.2.2
    (c / 2 % 2 == 1, c / 4 == 1, c % 2 == 1)
  sound a x y hl v := by
    obtain ⟨h,l⟩ := hl
    obtain ⟨inv,sz⟩ := codeInvariant_skip x.1.1 x.1.2.1 x.1.2.2 x.2.1 x.2.2.1 x.2.2.2.1 x.2.2.2.2 h.inv l
    have e : Extends a (skip x.1.1 x.1.2.1 x.1.2.2 x.2.1 x.2.2.1 x.2.2.2.1 x.2.2.2.2 a).2 := by
      apply grows
      intro i hi
      simp only [skip,Machine.save,Machine.step,Array.getElem?_push,Array.size_push,
        Nat.ne_of_lt hi,Nat.ne_of_lt (Nat.lt_succ_of_lt hi),
        Nat.ne_of_lt (Nat.lt_succ_of_lt (Nat.lt_succ_of_lt hi)),↓reduceIte]
    refine ⟨grew h e inv (by rw [sz]; omega) ?_ h.empty rfl rfl ?_,sz,e,?_,?_,?_⟩
    · change ((a.code.rows.push _).push _).size = a.m+2
      rw [Array.size_push,Array.size_push,h.rows]
    · intro i hi
      change witnessOfDag (.skipAdder7 a.dag _ _ _ _ _ _ _) _ _ = _
      simp [witnessOfDag,hi]
    all_goals
      apply (live_iff ..).mpr
      simp only [skip,Machine.save,Machine.step,Array.getElem?_push,Array.size_push,
        Nat.ne_of_lt (Nat.lt_succ_self _), Nat.ne_of_lt (Nat.lt_succ_of_lt (Nat.lt_succ_self _)),
        ↓reduceIte,Option.map_some,v.1.1.2,v.1.2.1.2,v.1.2.2.2,v.2.1.2,v.2.2.1.2,
        v.2.2.2.1.2,v.2.2.2.2.2]

def choice : Fragment 2 triple bit where
  run x := choose x.1 x.2.1 x.2.2
  model x := (x.1 && x.2.1) || (!x.1 && x.2.2)
  sound a x y hl v := by
    obtain ⟨h,l⟩ := hl
    obtain ⟨inv,sz⟩ := codeInvariant_choose x.1 x.2.1 x.2.2 h.inv l
    have e : Extends a (choose x.1 x.2.1 x.2.2 a).2 := by
      apply grows
      intro i hi
      simp only [choose,Machine.next,Machine.save,Machine.step,Array.getElem?_push,Array.size_push,
        Nat.ne_of_lt hi,Nat.ne_of_lt (Nat.lt_succ_of_lt hi),
        Nat.ne_of_lt (Nat.lt_succ_of_lt (Nat.lt_succ_of_lt hi)),↓reduceIte]
    refine ⟨grew h e inv (by rw [sz]; omega) ?_ h.empty rfl rfl ?_,sz,e,?_⟩
    · change ((a.code.rows.push _).push _).size = a.m+2
      rw [Array.size_push,Array.size_push,h.rows]
    · intro i hi
      change witnessOfDag (.andGate (.andGate a.dag _ _) _ _) _ _ = _
      simp [witnessOfDag,hi,Nat.lt_succ_of_lt hi]
    · apply (live_iff ..).mpr
      simp only [choose,Machine.next,Machine.save,Machine.step,Array.getElem?_push_size,
        Option.map_some,v.1.2,v.2.1.2,v.2.2.2]

def negate : Fragment 0 bit bit where
  run := complement
  model x := !x
  sound a x y hl v := by
    have h := hl.1
    obtain ⟨inv,sz⟩ := codeInvariant_complement x h.inv
    have e : Extends a (complement x a).2 := by
      apply grows
      intro i hi
      simp only [complement,Machine.save,Array.getElem?_push,Nat.ne_of_lt hi,↓reduceIte]
    refine ⟨grew h e inv (Nat.le_refl _) h.rows h.empty rfl rfl (fun _ _ => rfl),sz,e,?_⟩
    apply (live_iff ..).mpr
    simp only [complement,Machine.save,Array.getElem?_push_size,Option.map_some,v.2]

open Route Fragment

private def scanAux (init : Route X Y) (step : Nat → Fragment n (pair X Y) Y) (k : Nat) :
    Fragment (n*k) X Y :=
  let body (i : Nat) := (step i).keep.map (here.fst.fst.both here.snd)
  (loop body k).feed (here.both init) |>.map here.snd

def scan (init : Route X Y) (step : Nat → Fragment n (pair X Y) Y) (k : Nat) :
    Fragment (n*k) X Y :=
  { scanAux init step k with
    model := fun y => iterate (fun i z => (step i).model (y,z)) (init.vals y) k
    sound := by
      intro s a x y hl v
      obtain ⟨h,l⟩ := hl
      let body (i : Nat) := (step i).keep.map (here.fst.fst.both here.snd)
      have eq : (loop body k).model (y,init.vals y) =
          (y,iterate (fun i z => (step i).model (y,z)) (init.vals y) k) := by
        clear l
        induction k with
        | zero => rfl
        | succ i ih =>
          change (body i).model ((loop body i).model (y,init.vals y)) = _
          rw [ih]
          rfl
      have em := congrArg Prod.snd eq
      dsimp only at em ⊢
      rw [← em]
      exact (scanAux init step k).sound a x y ⟨h,l⟩ v }

def tabulate (step : Nat → Fragment n X bit) (k : Nat) : Fragment (n*k) X wordP :=
  scan empty (fun i => ((step i).feed here.fst).keep.map (here.fst.snd.snoc here.snd)) k

def Route.three (x y z : Route X bit) : Route X triple := x.both (y.both z)

def sigma (u v r : Nat) (shift := false) : Fragment 32 wordP wordP :=
  tabulate (fun i =>
    let x : Route wordP wordP := here
    let z := if shift && i+r ≥ 32 then constBit false else x.wire ((i+r)%32)
    (adder.feed ((x.wire ((i+u)%32)).three (x.wire ((i+v)%32)) z)).map here.snd) 32

abbrev twoWords := pair wordP wordP
abbrev fourWords := pair twoWords twoWords

def plus2 : Fragment 32 twoWords wordP :=
  let step (i : Nat) : Fragment 1 (pair twoWords (pair bit wordP)) (pair bit wordP) :=
    let a := here (X := pair twoWords (pair bit wordP))
    let f := adder.feed ((a.fst.fst.wire i).three (a.fst.snd.wire i) a.snd.fst)
    f.keep.map (here.snd.fst.both (here.fst.snd.snd.snoc here.snd.snd))
  (scan ((constBit false).both empty) step 32).map here.snd

def plus5 (k : Nat) : Fragment 64 fourWords wordP :=
  let step (i : Nat) : Fragment 2 (pair fourWords (pair triple wordP)) (pair triple wordP) :=
    let a := here (X := pair fourWords (pair triple wordP))
    let w := a.fst
    let f := skipAdder.feed (((w.fst.fst.wire i).three (w.fst.snd.wire i) (w.snd.fst.wire i)).both
      ((w.snd.snd.wire i).both ((constBit (k.testBit i)).both (a.snd.fst.fst.both a.snd.fst.snd.fst))))
    f.keep.map ((here.snd.fst.three here.fst.snd.fst.snd.snd here.snd.snd.fst).both
      (here.fst.snd.snd.snoc here.snd.snd.snd))
  let z := constBit false (X := fourWords)
  (scan ((z.three z z).both empty) step 32).map here.snd

def expandWord (i : Nat) : Fragment 128 bank bank :=
  let w := here (X := bank)
  let x := (sigma 7 18 3 true).feed (w.word (i+9))
  let y := (sigma 17 19 10 true).feed (w.word (i+22))
  let f := (x.fork y).keep.seq ((plus5 0).feed
    (((here.fst.word (i+8)).both here.snd.fst).both ((here.fst.word (i+17)).both here.snd.snd)))
  f.keep.map (here.fst.push here.snd)

abbrev shaState := pair bank bank

def shaT (i : Nat) : Fragment 160 shaState wordP :=
  let v := (here (X := shaState)).snd
  let x := (sigma 6 11 25).feed (v.word 4)
  let ch := tabulate (fun j => choice.feed
    (((v.word 4).wire j).three ((v.word 5).wire j) ((v.word 6).wire j))) 32
  (x.fork ch).keep.seq ((plus5 (rc[i]?.getD 0)).feed
    (((here.fst.snd.word 7).both here.snd.fst).both (here.snd.snd.both (here.fst.fst.word (i+8)))))

def shaU : Fragment 96 shaState wordP :=
  let v := (here (X := shaState)).snd
  let y := (sigma 2 13 22).feed (v.word 0)
  let maj := tabulate (fun j => (adder.feed
    (((v.word 0).wire j).three ((v.word 1).wire j) ((v.word 2).wire j))).map here.fst) 32
  (y.fork maj).seq plus2

def shaRound (i : Nat) : Fragment 320 shaState shaState :=
  let tu := ((shaT i).fork shaU).keep
  let next := tu.seq ((plus2.feed ((here.fst.snd.word 3).both here.snd.fst)).fork
    (plus2.feed here.snd))
  let z := here (X := pair shaState twoWords)
  let v := z.fst.snd
  let newV := (((((((nil.push z.snd.snd).push (v.word 0)).push (v.word 1)).push (v.word 2)).push
    z.snd.fst).push (v.word 4)).push (v.word 5)).push (v.word 6)
  next.keep.map (z.fst.fst.both newV)

def shaBody : Fragment 26880 bank wordP :=
  let initial := (loop expandWord 48).keep.map (here.snd.both here.fst)
  let finish := scan (X := shaState) (Y := wordP) empty (fun i =>
    (plus2.feed ((here.fst.snd.word i).both (here.fst.fst.word i))).keep.map
      (here.fst.snd.append here.snd)) 8
  (initial.seq (loop shaRound 64)).seq finish

def simonRound (i : Nat) : Fragment 128 twoWords twoWords :=
  let k := keys[i]?.getD 0
  let bitStep (j : Nat) : Fragment 2 twoWords bit :=
    let a := (here (X := twoWords)).fst
    let p := (adder.feed ((a.wire ((j+63)%64)).three (a.wire ((j+56)%64)) (constBit false))).map here.fst
    let f := p.keep.seq (adder.feed ((here.fst.snd.wire j).three here.snd (here.fst.fst.wire ((j+62)%64))))
    (f.map here.snd).seq (if k.testBit j then negate else here.pure)
  (tabulate bitStep 64).fork here.fst.pure

def simonBody : Fragment 8704 bank wordP :=
  ((loop simonRound 68).feed ((here.word 0).both (here.word 1))).map (here.fst.append here.snd)

def pack (f : Nat → Bool) : Nat → Bits
  | 0 => ⟨0,0⟩
  | n+1 => (pack f n).push (f n)

def inputBank (s : Shape) (width count : Nat) : Array Bits :=
  Array.ofFn fun i : Fin count => pack (fun j => s.sample (width*i.val+j)) width

def matchesBits (bits : Bits) (expected : Array Nat) (width : Nat) : Bool :=
  decide (bits.size = expected.size*width) &&
    (List.range bits.size).all fun i => bits.data.testBit i == unpack expected width i

theorem pack_spec (f : Nat → Bool) (n : Nat) :
    (pack f n).size = n ∧ (pack f n).Fits ∧ ∀ i, i < n → (pack f n).data.testBit i = f i := by
  induction n with
  | zero => exact ⟨rfl,fun i _ => Nat.zero_testBit i,by simp⟩
  | succ n ih =>
    rw [pack]
    refine ⟨by simp [Bits.push,ih.1],ih.2.1.push _,?_⟩
    intro i hi
    by_cases lt : i < n
    · rw [Bits.push_lt _ _ _ (by rwa [ih.1]),ih.2.2 i lt]
    · have eq : i = n := by omega
      subst i
      simpa only [ih.1] using ih.2.1.last (f n)

/-- Physical refs 0 and 1 are reserved for the two literals. The public
input path saves cells without allocating slots. -/
def loadFrom (init : Machine s) (tied : Bool) : Nat → Machine s
  | 0 => (literal true (literal false init).2).2
  | i+1 => ((if tied then input else publicBit i) (loadFrom init tied i)).2

abbrev loadInputs (s : Shape) := loadFrom (start s)

private theorem load_spec (tied : Bool) (n : Nat) (hn : n ≤ s.inputs)
    (ht : s.ties = if tied then s.inputs else 0) (hs : s.inputs ≤ s.slots) :
    let a := loadInputs s tied n
    Ready a 0 ∧ a.m = (if tied then n else 0) ∧ a.cells.size = 2+n ∧
    ∀ i, i < n → Live a (2+i) (s.sample i) := by
  induction n with
  | zero =>
    have inv := (codeInvariant_literal true (codeInvariant_literal false (codeInvariant_start s)).1).1
    refine ⟨⟨inv,?_,rfl,rfl,rfl,Nat.zero_le _,?_,⟨show 0 < 2 from by decide,rfl⟩,?_⟩,
      by cases tied <;> rfl,rfl,by simp⟩
    · intro i hi; cases hi
    · intro i hi; exact False.elim (Nat.not_lt_zero _ hi)
    · exact ⟨show 1 < 2 from by decide,rfl⟩
  | succ n ih =>
    obtain ⟨h,sz,cs,hv⟩ := ih (by omega)
    let a := loadInputs s tied n
    have prev (b : Machine s) (ext : Extends a b) (last : Live b a.cells.size (s.sample n)) :
        ∀ i, i < n+1 → Live b (2+i) (s.sample i) := by
      intro i hi
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with lt|rfl
      · exact ext _ _ (hv i lt)
      · rw [← cs]; exact last
    cases tied with
    | false =>
      let b := (publicBit n (loadInputs s false n)).2
      have e : Extends (loadInputs s false n) b := by
        apply grows; intro i hi
        simp only [b,publicBit,Machine.save,Array.getElem?_push,Nat.ne_of_lt hi,↓reduceIte]
      refine ⟨⟨(codeInvariant_publicBit hn h.inv).1,h.cover,h.rows,h.empty,h.accepted,
        Nat.zero_le _,h.tied,e _ _ h.zero,e _ _ h.one⟩,sz,?_,prev b e ?_⟩
      · change ((loadInputs s false n).cells.push _).size = _
        rw [Array.size_push,cs, Nat.add_assoc]
      · apply (live_iff ..).mpr
        simp only [a,b,publicBit,Machine.save,lit,Array.getElem?_push_size,Option.map_some]
    | true =>
      let b := (input (loadInputs s true n)).2
      have e : Extends (loadInputs s true n) b := by
        apply grows; intro i hi
        simp only [b,input,Machine.next,Machine.step,Machine.save,Array.getElem?_push,Nat.ne_of_lt hi,↓reduceIte]
      simp only [↓reduceIte] at sz ht
      have inv := (codeInvariant_input h.inv (by omega)).1
      refine ⟨⟨inv,?_,?_,h.empty,h.accepted,Nat.zero_le _,?_,e _ _ h.zero,e _ _ h.one⟩,
        congrArg Nat.succ sz,?_,prev b e ?_⟩
      · intro i hi
        change FreshInputs (.inputBit (loadInputs s true n).dag (loadInputs s true n).m) i = false at hi
        simp only [FreshInputs] at hi
        split at hi
        · omega
        · exact h.cover i hi
      · change ((loadInputs s true n).code.rows.push _).size = (loadInputs s true n).m+1
        rw [Array.size_push,h.rows]
      · intro i hi hit
        change i < (loadInputs s true n).m+1 at hi
        change witnessOfDag (.inputBit (loadInputs s true n).dag (loadInputs s true n).m) _ _ = _
        simp only [witnessOfDag]
        split
        · next lt => exact h.tied i lt hit
        · have eq : i = (loadInputs s true n).m := by omega
          simp [eq]
      · change ((loadInputs s true n).cells.push _).size = _
        rw [Array.size_push,cs, Nat.add_assoc]
      · apply (live_iff ..).mpr
        simp only [a,b,input,Machine.next,Machine.save,Machine.step,Array.getElem?_push_size,
          Option.map_some,sz]

def refBank (width count : Nat) : Array Word :=
  Array.ofFn fun i : Fin count => Array.ofFn fun j : Fin width => 2+(width*i.val+j.val)

private theorem inputBank_rel (a : Machine s) (width count : Nat)
    (live : ∀ i, i < width*count → Live a (2+i) (s.sample i)) :
    bank.rel a (refBank width count) (inputBank s width count) := by
  constructor
  · simp [refBank,inputBank]
  intro i hi hj
  simp only [refBank,inputBank,Array.size_ofFn] at hi hj
  simp only [refBank,inputBank,Array.getElem_ofFn]
  obtain ⟨sz,hf,hg⟩ := pack_spec (fun j => s.sample (width*i+j)) width
  refine ⟨by rw [Array.size_ofFn,sz],hf,?_⟩
  intro j hj
  rw [Array.size_ofFn] at hj
  rw [hg j hj]
  apply live
  have le := Nat.mul_le_mul_left width hi
  rw [Nat.mul_succ] at le
  omega

def publish (a : Machine s) (out : Word) : Machine s :=
  {a with code := {a.code with outputs := out.map fun r => (a.read r).id}}

private theorem publish_inv {a : Machine s} (h : CodeInvariant a) (out : Word) :
    CodeInvariant (publish a out) := by
  refine ⟨h.1,h.2.1,h.2.2.1,?_,h.2.2.2.2⟩
  intro o ho
  simp only [publish,Array.toList_map,List.mem_map] at ho
  obtain ⟨r,_,rfl⟩ := ho
  exact (read_code_sound h r).1

def program (tied : Bool) (width count : Nat) (body : Fragment n bank wordP) : Build s Word :=
  fun init =>
    let z := body.run (refBank width count) (loadFrom init tied s.inputs)
    (z.1,publish z.2 z.1)

structure Certificate (run : Word × Machine s) (bits : Bits) : Prop where
  inv : CodeInvariant run.2
  slots : run.2.m = s.slots
  cover : ∀ i, FreshInputs run.2.dag i = false → i < s.ties
  outputs : run.2.code.outputs.toList = run.1.toList.map fun r => (run.2.read r).id
  values : wordP.rel run.2 run.1 bits
  rows : run.2.code.rows.size = run.2.m
  accepted : evalDag run.2.dag s.sample = true
  tied : ∀ i, i < s.ties → witnessOfDag run.2.dag s.sample i = boolToInt (s.sample i)

theorem program_certificate (s : Shape) (tied : Bool) (width count : Nat)
    (body : Fragment n bank wordP) (ht : s.ties = if tied then s.inputs else 0)
    (hc : width*count = s.inputs) (hs : s.inputs ≤ s.slots) (cost : s.ties + n = s.slots) :
    Certificate (program tied width count body (start s)) (body.model (inputBank s width count)) := by
  obtain ⟨h,sz,_,hv⟩ := load_spec tied s.inputs (Nat.le_refl _) ht hs
  have size := sz.trans ht.symm
  have init : Ready (loadInputs s tied s.inputs) := { h with filled := Nat.le_of_eq size.symm }
  obtain ⟨b,m',_,v⟩ := body.sound _ _ _ ⟨init,by rw [size,cost]; exact Nat.le_refl _⟩
    (inputBank_rel _ width count (by rw [hc]; exact hv))
  refine ⟨publish_inv b.inv _,m'.trans (by rw [size,cost]),b.cover,?_,v,b.rows,b.accepted,?_⟩
  · exact Array.toList_map
  · intro i hi
    exact b.tied i (Nat.lt_of_lt_of_le hi b.filled) hi

def shaProgram : Build s Word := program true 32 24 shaBody
def simonProgram : Build s Word := program false 64 2 simonBody
def shaRun (msg : String) : Word × Machine (shaShape msg) := shaProgram (start (shaShape msg))
def simonRun (pub : Nat → Bool) : Word × Machine (simonShape pub) := simonProgram (start (simonShape pub))

theorem shaProgram_certified (msg : String) :
    Certificate (shaRun msg) (shaBody.model (inputBank (shaShape msg) 32 24)) := by
  unfold shaRun shaProgram
  exact program_certificate (shaShape msg) true 32 24 shaBody rfl rfl (show 768 ≤ 27648 by decide)
    (show 768+26880 = 27648 by decide)

theorem simonProgram_certified (pub : Nat → Bool) :
    Certificate (simonRun pub) (simonBody.model (inputBank (simonShape pub) 64 2)) := by
  unfold simonRun simonProgram
  exact program_certificate (simonShape pub) false 64 2 simonBody rfl rfl (show 128 ≤ 8704 by decide)
    (Nat.zero_add _)

def dagOf (a : Machine s) := a.dag
def sha256ConeDag := dagOf (shaRun "abc").2
def simon128ConeDag (pub : Nat → Bool) := dagOf (simonRun pub).2

theorem machine_wf (a : Machine s) : WfDag (dagOf a) ∧ DistinctInputs (dagOf a) := ⟨a.wf,a.dist⟩

theorem sha256ConeDag_wf : WfDag sha256ConeDag ∧ DistinctInputs sha256ConeDag :=
  machine_wf (shaRun "abc").2
theorem simon128ConeDag_wf (pub : Nat → Bool) :
    WfDag (simon128ConeDag pub) ∧ DistinctInputs (simon128ConeDag pub) :=
  machine_wf (simonRun pub).2

def outputValues (run : Word × Machine s) := run.1.map fun i => (run.2.read i).v

theorem output_agrees (run : Word × Machine s) (j : Nat) (hj : j < run.1.size) :
    (run.2.read run.1[j]).w.expr.eval (witnessOfDag run.2.dag s.sample) =
      boolToInt ((outputValues run)[j]'(by simp [outputValues,hj])) := by
  simp only [outputValues,Array.getElem_map]
  exact cached_wire ..

private theorem machine_witness (a : Machine s) (i : Nat) (h : i < a.trace.bits.size) :
    witnessOfDag (dagOf a) s.sample i = boolToInt a.trace.bits[i] := a.trace.ok i h

theorem sha256_witness (i : Nat) (h : i < (shaRun "abc").2.trace.bits.size) :
    witnessOfDag sha256ConeDag (shaShape "abc").sample i =
      boolToInt (shaRun "abc").2.trace.bits[i] := machine_witness (shaRun "abc").2 i h

theorem simon128_witness (pub : Nat → Bool) (i : Nat) (h : i < (simonRun pub).2.trace.bits.size) :
    witnessOfDag (simon128ConeDag pub) pub i =
      boolToInt (simonRun pub).2.trace.bits[i] := machine_witness (simonRun pub).2 i h

set_option maxRecDepth 10000 in
set_option maxHeartbeats 2000000 in
theorem abc_reference : evalSha256Pure "abc" = abc := by decide +kernel

def kat (run : Word × Machine s) (expected : Array Nat) (width : Nat) : Bool :=
  decide (run.1.size = expected.size*width) &&
  (List.range run.1.size).all fun j =>
    decide ((run.2.read (run.1[j]?.getD 0)).v = unpack expected width j)

def Agrees (run : Word × Machine s) (env : Nat → Bool) (expected : Array Nat) (width : Nat) :=
  run.1.size = expected.size*width ∧
  ∀ j (h : j < run.1.size), (run.2.read run.1[j]).w.expr.eval (witnessOfDag run.2.dag env) =
    boolToInt (unpack expected width j)

theorem kat_iff (run : Word × Machine s) (expected : Array Nat) (width : Nat) :
    kat run expected width = true ↔ Agrees run s.sample expected width := by
  simp only [kat,Agrees,Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true,List.mem_range]
  refine and_congr_right fun _ => ⟨?_,?_⟩
  · intro h j hj
    have e := h j hj
    rw [Array.getElem?_eq_getElem hj,Option.getD_some] at e
    rw [cached_wire,e]
  · intro h j hj
    have e := h j hj
    rw [cached_wire] at e
    rw [Array.getElem?_eq_getElem hj,Option.getD_some]
    have inj : ∀ x y, boolToInt x = boolToInt y → x = y := by
      intro x y; cases x <;> cases y <;> decide
    exact inj _ _ e

theorem sha256_kat_agreement :
    kat (shaRun "abc") (evalSha256Pure "abc") 32 = true ↔
    Agrees (shaRun "abc") (shaShape "abc").sample abc 32 := by
  rw [abc_reference]
  exact kat_iff ..

theorem simon128_kat_agreement :
    kat (simonRun plain) cipher 64 = true ↔ Agrees (simonRun plain) plain cipher 64 :=
  kat_iff ..

variable {run : Word × Machine s} {bits : Bits}

theorem Certificate.kat_true (h : Certificate run bits)
    {expected : Array Nat} {width : Nat} (ok : matchesBits bits expected width = true) :
    Agrees run s.sample expected width := by
  simp only [matchesBits, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true,
    List.mem_range, beq_iff_eq] at ok
  refine ⟨h.values.1.trans ok.1, fun j hj => ?_⟩
  rw [cached_wire, (h.values.2.2 j hj).2,ok.2 j (h.values.1 ▸ hj)]

def ExactRun (run : Word × Machine s) (out : Nat → Bool) (w : Vec) :=
  (∀ i, i < s.slots → w i = 0 ∨ w i = 1) ∧
  (∀ i, i < s.slots → w i = witnessOfDag run.2.dag s.sample i) ∧
  evalDag run.2.dag s.sample = true ∧
  ∀ j (hj : j < run.1.size), out j = (run.2.read run.1[j]).v

theorem Certificate.sound (h : Certificate run bits) (key : String)
    (out : Nat → Bool) (w : Vec)
    (sat : evalCone (ConeDesc.ofMachine key run.2) s.sample out w = true) :
    ExactRun run out w := by
  obtain ⟨hb,hw,he,ho⟩ :=
    evalCone_sound_over_Z key h.inv h.slots h.cover run.1 h.outputs out w sat
  exact ⟨fun i hi => hb i (h.slots.symm ▸ hi),fun i hi => hw i (h.slots.symm ▸ hi),he,ho⟩

theorem Certificate.complete (h : Certificate run bits) (key : String) :
    evalCone (ConeDesc.ofMachine key run.2) s.sample bits.data.testBit
      (witnessOfDag run.2.dag s.sample) = true :=
  evalCone_complete key h.inv h.slots h.rows h.accepted h.tied run.1 h.outputs _
    (fun i hi => (h.values.2.2 i hi).2.symm)

def Quadratic (d : ConeDesc) (pub : Nat → Bool) (w : Vec) :=
  (∀ r ∈ d.rows, boolDefect (d.evalWire pub w r) = 0) ∧
  ∀ i, i < d.ties → w i = boolToInt (pub i)

/-- Even before any claimed output is supplied, the input ties and row
quadratics force the entire trace and all the serialized output wires. -/
theorem Certificate.quadratic (h : Certificate run bits) (key : String) (w : Vec)
    (sat : Quadratic (ConeDesc.ofMachine key run.2) s.sample w) :
    (∀ i, i < s.slots → w i = witnessOfDag run.2.dag s.sample i) ∧
    (ConeDesc.ofMachine key run.2).outputs.map
      ((ConeDesc.ofMachine key run.2).evalWire s.sample w) =
      (outputValues run).toList.map boolToInt := by
  have e : (ConeDesc.ofMachine key run.2).evalWire s.sample w =
      evalCodeWire s.inputs s.slots run.2.code s.sample w := by
    funext i
    simp only [ConeDesc.evalWire,ConeDesc.ofMachine,evalCodeWire,h.slots]
  have rows := sat.1
  rw [e] at rows
  obtain ⟨_,hw,_,hr⟩ := machine_code_compileDag_sound_over_Z h.inv h.cover w
    (fun i hi => (boolDefect_eq_zero_iff _).mp (rows i hi)) sat.2
  refine ⟨fun i hi => hw i (h.slots.symm ▸ hi),?_⟩
  rw [e]
  simp only [ConeDesc.ofMachine,h.outputs,List.map_map,outputValues,Array.toList_map,
    Function.comp_def,hr]

theorem sha256_sound_over_Z (msg : String) (out : Nat → Bool) (w : Vec)
    (sat : evalCone (ConeDesc.ofMachine "sha256" (shaRun msg).2) (shaShape msg).sample out w = true) :
    ExactRun (shaRun msg) out w :=
  (shaProgram_certified msg).sound "sha256" out w sat

theorem simon128_sound_over_Z (pub out : Nat → Bool) (w : Vec)
    (sat : evalCone (ConeDesc.ofMachine "simon" (simonRun pub).2) pub out w = true) :
    ExactRun (simonRun pub) out w :=
  (simonProgram_certified pub).sound "simon" out w sat

set_option maxRecDepth 30000 in
set_option maxHeartbeats 8000000 in
theorem simonBits :
    matchesBits (simonBody.model (inputBank (simonShape plain) 64 2)) cipher 64 = true := by
  dsimp only [simonBody, simonRound, adder, tabulate, scan, Fragment.loop, keep,
    Fragment.map, fork, feed, Fragment.seq, Route.pure, here, Route.fst, Route.snd,
    both, three, constBit, empty, word, wire, snoc, Route.append, id]
  decide +kernel

set_option maxRecDepth 30000 in
set_option maxHeartbeats 16000000 in
theorem shaBits :
    matchesBits (shaBody.model (inputBank (shaShape "abc") 32 24)) abc 32 = true := by
  dsimp only [shaBody, shaRound, shaT, shaU, expandWord,
    plus2, plus5, sigma, adder, skipAdder, choice, tabulate, scan, Fragment.loop, keep,
    Fragment.map, fork, feed, Fragment.seq, Route.pure, here, Route.fst, Route.snd,
    both, three, constBit, nil, empty, word, wire, push, snoc, Route.append, id]
  decide +kernel

theorem sha256_abc_kat_true : Agrees (shaRun "abc") (shaShape "abc").sample abc 32 :=
  (shaProgram_certified "abc").kat_true shaBits

theorem simon128_kat_true : Agrees (simonRun plain) plain cipher 64 :=
  (simonProgram_certified plain).kat_true simonBits

private theorem accepted_quadratic {d : ConeDesc} {x y : Nat → Bool} {w : Vec}
    (sat : evalCone d x y w = true) : Quadratic d x w := by
  simp only [evalCone,Bool.and_eq_true,List.all_eq_true,List.mem_range,decide_eq_true_eq] at sat
  exact ⟨fun r hr => (boolDefect_eq_zero_iff _).mpr (sat.1.1.2 r hr),sat.1.2⟩

/-- Run the descriptor on the canonical witness, then apply both soundness
theorems to the resulting acceptance and the individual row quadratics. -/
theorem sha256_round_trip (msg : String) :
    let a := shaRun msg
    let d := ConeDesc.ofMachine "sha256" a.2
    let x := (shaShape msg).sample
    let w := witnessOfDag a.2.dag x
    let out := (shaBody.model (inputBank (shaShape msg) 32 24)).data.testBit
    evalCone d x out w = true ∧ ExactRun a out w ∧
    d.outputs.map (d.evalWire x w) = (outputValues a).toList.map boolToInt :=
  ⟨(shaProgram_certified msg).complete "sha256",
   sha256_sound_over_Z msg _ _ ((shaProgram_certified msg).complete "sha256"),
   ((shaProgram_certified msg).quadratic "sha256" _
     (accepted_quadratic ((shaProgram_certified msg).complete "sha256"))).2⟩

theorem simon128_round_trip (pub : Nat → Bool) :
    let a := simonRun pub
    let d := ConeDesc.ofMachine "simon" a.2
    let w := witnessOfDag a.2.dag pub
    let out := (simonBody.model (inputBank (simonShape pub) 64 2)).data.testBit
    evalCone d pub out w = true ∧ ExactRun a out w ∧
    d.outputs.map (d.evalWire pub w) = (outputValues a).toList.map boolToInt :=
  ⟨(simonProgram_certified pub).complete "simon",
   simon128_sound_over_Z pub _ _ ((simonProgram_certified pub).complete "simon"),
   ((simonProgram_certified pub).quadratic "simon" _
     (accepted_quadratic ((simonProgram_certified pub).complete "simon"))).2⟩

private theorem kat_accepts {expected : Array Nat} {width : Nat}
    (cert : Certificate run bits) (key : String) (ok : Agrees run s.sample expected width) :
    evalCone (ConeDesc.ofMachine key run.2) s.sample (unpack expected width)
      (witnessOfDag run.2.dag s.sample) = true := by
  apply evalCone_complete key cert.inv cert.slots cert.rows cert.accepted cert.tied run.1 cert.outputs
  intro j hj
  have e := ok.2 j hj
  rw [cached_wire] at e
  revert e
  cases (run.2.read run.1[j]).v <;> cases unpack expected width j <;> decide

/-- These tests pin the public output of the descriptor itself, in
addition to checking the reference values of the returned wires. -/
theorem sha256_abc_descriptor :
    let w := witnessOfDag (shaRun "abc").2.dag (shaShape "abc").sample
    evalCone (ConeDesc.ofMachine "sha256" (shaRun "abc").2) (shaShape "abc").sample
      (unpack abc 32) w = true ∧ ExactRun (shaRun "abc") (unpack abc 32) w :=
  ⟨kat_accepts (shaProgram_certified "abc") "sha256" sha256_abc_kat_true,
   (shaProgram_certified "abc").sound "sha256" _ _
     (kat_accepts (shaProgram_certified "abc") "sha256" sha256_abc_kat_true)⟩

theorem simon128_descriptor :
    let w := witnessOfDag (simonRun plain).2.dag plain
    evalCone (ConeDesc.ofMachine "simon" (simonRun plain).2) plain
      (unpack cipher 64) w = true ∧ ExactRun (simonRun plain) (unpack cipher 64) w :=
  ⟨kat_accepts (simonProgram_certified plain) "simon" simon128_kat_true,
   (simonProgram_certified plain).sound "simon" _ _
     (kat_accepts (simonProgram_certified plain) "simon" simon128_kat_true)⟩

theorem sha256_trace_boolean (i : Fin (shaRun "abc").2.trace.bits.size) :
    boolDefect (witnessOfDag sha256ConeDag (shaShape "abc").sample i.val) = 0 :=
  (boolDefect_eq_zero_iff _).mpr
    ((sha256_witness i.val i.isLt).symm ▸ boolToInt_bit (shaRun "abc").2.trace.bits[i.val])

theorem simon128_trace_boolean (pub : Nat → Bool) (i : Fin (simonRun pub).2.trace.bits.size) :
    boolDefect (witnessOfDag (simon128ConeDag pub) pub i.val) = 0 :=
  (boolDefect_eq_zero_iff _).mpr
    ((simon128_witness pub i.val i.isLt).symm ▸ boolToInt_bit (simonRun pub).2.trace.bits[i.val])

theorem output_boolean (a : Word × Machine s) (j : Fin a.1.size) :
    boolDefect ((a.2.read a.1[j.val]).w.expr.eval (witnessOfDag a.2.dag s.sample)) = 0 := by
  rw [output_agrees a j.val j.isLt]
  exact (boolDefect_eq_zero_iff _).mpr (boolToInt_bit _)

/-- Equality is deliberately restricted to the committed slots and public
port range. The total functions used by the interpreter have unused tails. -/
def Pinned (run : Word × Machine s) (w : Vec) (out expected : Nat → Bool) (size : Nat) :=
  (∀ i, i < s.slots → w i = witnessOfDag run.2.dag s.sample i) ∧
  (∀ j, j < size → out j = expected j)

private theorem kat_iff_pinned {expected : Array Nat} {width : Nat}
    (cert : Certificate run bits) (bound : s.ties ≤ s.slots) (key : String) (ok : Agrees run s.sample expected width)
    (w : Vec) (out : Nat → Bool) :
    evalCone (ConeDesc.ofMachine key run.2) s.sample out w = true ↔
      Pinned run w out (unpack expected width) (expected.size*width) := by
  let d := ConeDesc.ofMachine key run.2
  let canonical := witnessOfDag run.2.dag s.sample
  have known := kat_accepts cert key ok
  constructor
  · intro sat
    have actual := cert.sound key out w sat
    have reference := cert.sound key _ _ known
    refine ⟨actual.2.1,fun j hj => ?_⟩
    have lt : j < run.1.size := by rwa [ok.1]
    exact (actual.2.2.2 j lt).trans (reference.2.2.2 j lt).symm
  · rintro ⟨hw,ho⟩
    have mem : baseWireMem s.inputs run.2.m s.sample w =
        baseWireMem s.inputs run.2.m s.sample canonical := by
      funext i
      unfold baseWireMem
      rw [cert.slots]
      split
      · rfl
      split
      · rfl
      split
      · rfl
      split
      · exact hw _ (by omega)
      · rfl
    have ev : d.evalWire s.sample w = d.evalWire s.sample canonical := by
      unfold ConeDesc.evalWire d ConeDesc.ofMachine
      simp only [mem]
    have len : d.outputs.length = expected.size*width := by
      simp only [d,ConeDesc.ofMachine,cert.outputs,List.length_map,Array.length_toList,ok.1]
    change evalCone d s.sample (unpack expected width) canonical = true at known
    change evalCone d s.sample out w = true
    simp only [evalCone,Bool.and_eq_true,List.all_eq_true,List.mem_range,decide_eq_true_eq] at known ⊢
    refine ⟨⟨⟨known.1.1.1,?_⟩,?_⟩,?_⟩
    · rw [ev]; exact known.1.1.2
    · intro j hj
      have lt : j < s.slots := Nat.lt_of_lt_of_le hj bound
      rw [hw j lt]
      exact known.1.2 j hj
    · intro j hj
      rw [ev,ho j (by rwa [← len])]
      exact known.2 j hj

theorem sha256_abc_iff (w : Vec) (out : Nat → Bool) :
    evalCone (ConeDesc.ofMachine "sha256" (shaRun "abc").2) (shaShape "abc").sample out w = true ↔
    Pinned (shaRun "abc") w out (unpack abc 32) 256 :=
  kat_iff_pinned (shaProgram_certified "abc") (show 768 ≤ 27648 by decide) "sha256"
    sha256_abc_kat_true w out

theorem simon128_plain_iff (w : Vec) (out : Nat → Bool) :
    evalCone (ConeDesc.ofMachine "simon" (simonRun plain).2) plain out w = true ↔
    Pinned (simonRun plain) w out (unpack cipher 64) 128 :=
  kat_iff_pinned (simonProgram_certified plain) (Nat.zero_le _) "simon"
    simon128_kat_true w out

end Spliff.Circuits
