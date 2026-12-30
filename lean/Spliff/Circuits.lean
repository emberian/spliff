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

private def loopAux (f : Nat → Fragment n X X) (k : Nat) : Fragment (n*k) X X :=
  Nat.dfold k (α := fun i _ => Fragment (n*i) X X) (fun i _ acc => acc.seq (f i)) here.pure

private theorem loopAux_succ (f : Nat → Fragment n X X) (k : Nat) :
    loopAux f (k+1) = (loopAux f k).seq (f k) := by
  unfold loopAux
  rw [Nat.dfold_succ]

def iterate {α : Type} (step : Nat → α → α) (x : α) (n : Nat) : α :=
  n.fold (fun i _ => step i) x

theorem iterate_succ {α : Type} (step : Nat → α → α) (x : α) (i : Nat) :
    iterate step x (i+1) = step i (iterate step x i) := rfl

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
        | succ i ih => rw [iterate_succ,ih,loopAux_succ]; rfl
      dsimp only
      rw [eq]
      exact (loopAux f k).sound a x y ⟨h,l⟩ v }

theorem loop_run_succ (f : Nat → Fragment n X X) (k : Nat) (x : X.R) (a : Machine s) :
    (loop f (k+1)).run x a = ((loop f k).seq (f k)).run x a := by
  change (loopAux f (k+1)).run x a = _
  rw [loopAux_succ]
  rfl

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

def pack (f : Nat → Bool) (n : Nat) : Bits :=
  iterate (fun i b => b.push (f i)) ⟨0,0⟩ n

theorem pack_succ (f : Nat → Bool) (n : Nat) : pack f (n+1) = (pack f n).push (f n) := rfl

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
    rw [pack_succ]
    refine ⟨by simp [Bits.push,ih.1],ih.2.1.push _,?_⟩
    intro i hi
    by_cases lt : i < n
    · rw [Bits.push_lt _ _ _ (by rwa [ih.1]),ih.2.2 i lt]
    · have eq : i = n := by omega
      subst i
      simpa only [ih.1] using ih.2.1.last (f n)

/-- Physical refs 0 and 1 are reserved for the two literals. The public
input path saves cells without allocating slots. -/
def loadFrom (init : Machine s) (tied : Bool) (n : Nat) : Machine s :=
  iterate (fun i a => ((if tied then input else publicBit i) a).2)
    (literal true (literal false init).2).2 n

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

/-- Collect the IDs while reading the old machine, then update it once. -/
@[noinline] def Machine.withOutputs (a : Machine s) (ids : Array Nat) : Machine s :=
  {a with code := {a.code with outputs := ids}}

def publish (a : Machine s) (out : Word) : Machine s :=
  a.withOutputs (out.map fun r => (a.read r).id)

private theorem publish_inv {a : Machine s} (h : CodeInvariant a) (out : Word) :
    CodeInvariant (publish a out) := by
  refine ⟨h.1,h.2.1,h.2.2.1,?_,h.2.2.2.2⟩
  intro o ho
  simp only [publish,Machine.withOutputs,Array.toList_map,List.mem_map] at ho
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

theorem kat_iff_pinned {expected : Array Nat} {width : Nat}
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

namespace Spliff.Circuits.Compact
open PositiveConeGram.TopLevel PositiveConeGram.SchwartzZippel
open Fragment (iterate iterate_succ)
variable {n : Nat} {X : Port}

def Block.loop (f : Nat → Block n X X) (k : Nat) : Block (n*k) X X where
  run cap x a := (List.range k).foldl (fun z i => (f i).run cap z.1 z.2) (x,a)
  model x := iterate (fun i => (f i).model) x k
  sound := by
    intro cap p a x y h l v
    induction k with
    | zero => exact ⟨h,rfl,fun _ _ hv => hv,v⟩
    | succ k ih =>
      rw [Nat.mul_succ] at l
      obtain ⟨b,sz,e,w⟩ := ih (by omega)
      obtain ⟨c,sz',e',u⟩ := (f k).sound b (by omega) w
      simp only [List.range_succ, List.foldl_append, List.foldl_cons,List.foldl_nil,iterate_succ]
      exact ⟨c,sz'.trans (by rw [sz,Nat.mul_succ,Nat.add_assoc]),fun i t d => e' i t (e i t d),u⟩

private def packLanes (body : Block n X (many bit)) (op : X.V → W)
    (eq : ∀ y, body.model y = Array.ofFn fun i : Fin 32 => (op y).toNat.testBit i) :
    Block n X word where
  run cap x a :=
    let z := body.run cap x a
    let bits := z.1
    (fun i => bits[i]?.getD 0,z.2)
  model := op
  sound := by
    intro cap p a x y h l v
    obtain ⟨g,sz,e,len,out⟩ := body.sound h l v
    refine ⟨g,sz,e,fun i hi => ?_⟩
    rw [eq y] at len out
    rw [Array.size_ofFn] at len
    have hx : i < (body.run cap x a).1.size := by omega
    have bit := out i hx (by rwa [Array.size_ofFn])
    rw [Array.getElem_ofFn] at bit
    dsimp only
    rw [Array.getElem?_eq_getElem hx]
    exact bit

/-- Form a word from independent bit lanes. Rotations can be folded into the
lane indices, with no materialized permutation. -/
def lanes (f : Nat → Block n X bit) (op : X.V → W)
    (agree : ∀ y i, i < 32 → (f i).model y = (op y).toNat.testBit i) :
    Block (n*32) X word :=
  let step (i : Nat) : Block n (pair X (many bit)) (pair X (many bit)) :=
    ((f i).feed here.fst).keep.map (here.fst.fst.both (here.fst.snd.push here.snd))
  let body := ((Block.loop step 32).feed (here.both Route.nil)).map here.snd
  packLanes body op (by
      intro y
      have eq (k : Nat) : iterate (fun i => (step i).model) (y,#[]) k =
          (y,Array.ofFn fun i : Fin k => (f i).model y) := by
        induction k with
        | zero => rw [Array.ofFn_zero]; rfl
        | succ k ih => rw [iterate_succ,ih,Array.ofFn_succ (n := k)]; rfl
      dsimp only [body,Block.map,Block.seq,Route.pure,Route.snd,Block.feed,Block.loop,
        Route.both,here,Route.nil,id]
      rw [eq]
      exact congrArg Array.ofFn (funext fun i => agree y i i.isLt))

def Route.collect (k : Nat) (f : Nat → Route X word) : Route X regs where
  refs x := Array.ofFn fun i : Fin k => (f i).refs x
  vals y := Array.ofFn fun i : Fin k => (f i).vals y
  ok := by
    intro cap p a x y v
    refine ⟨by simp,fun i hi hj => ?_⟩
    simp only [Array.getElem_ofFn]
    exact (f i).ok v

def inputs : Array word.R :=
  Array.ofFn fun i : Fin 24 => fun j => slot (32*i.val+j)

def decode (p : Public) : Array W :=
  Array.ofFn fun i : Fin 24 => BitVec.ofNat 32 (pack (fun j => p (32*i.val+j)) 32).data

def startCode : Code := {rows := Array.ofFn fun i : Fin 768 => slot i}

theorem initial_good (p : Public) {cap : Nat} (h : 768 ≤ cap) : Good cap p startCode := by
  have row (r : Nat) (hr : r ∈ startCode.rows.toList) : ∃ i, i < 768 ∧ slot i = r := by
    simp only [startCode,Array.toList_ofFn,List.mem_ofFn] at hr
    obtain ⟨i,hi⟩ := hr
    exact ⟨i,i.isLt,hi⟩
  constructor
  · intro r hr
    obtain ⟨i,hi,rfl⟩ := row _ hr
    change 770+i < 770+cap+0
    omega
  · refine ⟨fun i => boolToInt (p i),fun i _ => ?_,fun w => ?_⟩
    · cases p i <;> simp [IsBit,boolToInt]
    · rw [show startCode.rows.size = 768 by simp [startCode]]
      refine ⟨fun hw => hw.1,fun hw => ⟨hw,?_⟩⟩
      intro r hr
      obtain ⟨i,hi,rfl⟩ := row _ hr
      rw [show mem cap startCode p w (slot i) = w i from
        evalCodeWire_slot 768 cap startCode p w i (by omega),hw _ hi]
      cases p i <;> simp [IsBit,boolToInt]

theorem initial_inputs (p : Public) {cap : Nat} (h : 768 ≤ cap) :
    regs.rel (Known cap p startCode) inputs (decode p) := by
  refine ⟨by simp [inputs,decode],fun i hi hj j hj' => ?_⟩
  unfold inputs at hi ⊢
  have left := Array.getElem_ofFn (α := word.R)
    (f := fun k : Fin 24 => fun j => slot (32*k.val+j)) (i := i) hi
  rw [left]
  simp only [decode,Array.getElem_ofFn,BitVec.toNat_ofNat,
    Nat.testBit_mod_two_pow,decide_eq_true hj',Bool.true_and]
  simp only [Array.size_ofFn] at hi
  have lt : 32*i+j < 768 := by omega
  rw [(pack_spec _ 32).2.2 _ hj']
  refine ⟨?_,fun w hw => ?_⟩
  · change 770+(32*i+j) < 770+cap+0
    omega
  · exact (evalCodeWire_slot 768 cap startCode p w _ (show 32*i+j < cap by omega)).trans (hw.1 _ lt)

def descriptor (key : String) (f : Block n regs regs) : ConeDesc :=
  let z := f.run (768+n) inputs startCode
  let out := Array.ofFn fun i : Fin 256 => (z.1[i.val/32]?.getD (fun _ => 0)) (i.val%32)
  ⟨key,768+n,768,768,z.2.rows.toList,out.toList,z.2.ops.toList⟩

/-- For every public input the same descriptor has exactly one acceptable
trace on the committed prefix. Its 256 outputs agree with the word model. -/
def Certified (d : ConeDesc) (p : Public) (expected : Array Nat) : Prop :=
  d.rows.length = d.n ∧ d.outputs.length = 256 ∧
  ∃ trace : Vec, (∀ i, i < d.n → IsBit (trace i)) ∧
    ∀ out w, evalCone d p out w = true ↔
      (∀ i, i < d.n → w i = trace i) ∧ ∀ j, j < 256 → out j = unpack expected 32 j

/-- Hide the trace of a certified descriptor and keep the full output port. -/
theorem Certified.accepts_iff {d : ConeDesc} {p : Public} {expected : Array Nat}
    (h : Certified d p expected) (out : Public) :
    (∃ w, evalCone d p out w = true) ↔ ∀ i, i < 256 → out i = unpack expected 32 i := by
  obtain ⟨_,_,trace,_,accept⟩ := h
  constructor
  · rintro ⟨w,hw⟩
    exact ((accept out w).mp hw).2
  · exact fun bits => ⟨trace,(accept out trace).mpr ⟨fun _ _ => rfl,bits⟩⟩

private theorem output_get (key : String) (f : Block n regs regs) (j : Nat) (hj : j < 256) :
    (descriptor key f).outputs.getD j 0 =
      ((f.run (768+n) inputs startCode).1[j/32]?.getD (fun _ => 0)) (j%32) := by
  simp only [descriptor,List.getD_eq_getElem?_getD,Array.getElem?_toList,
    Array.getElem?_ofFn,hj,↓reduceDIte,Option.getD_some]

theorem certified (key : String) (f : Block n regs regs) (p : Public)
    (len : (f.model (decode p)).size = 8) :
    Certified (descriptor key f) p ((f.model (decode p)).map BitVec.toNat) := by
  let cap := 768+n
  let z := f.run cap inputs startCode
  let d := descriptor key f
  have bound : 768 ≤ cap := by unfold cap; omega
  obtain ⟨g,sz,_,size,live⟩ := f.sound (initial_good p bound)
    (by simp [startCode,cap]) (initial_inputs p bound)
  have rows : z.2.rows.size = cap := sz.trans (by simp [startCode,cap])
  have count : d.rows.length = d.n := Array.length_toList.trans rows
  have width : d.outputs.length = 256 := by simp only [d,descriptor,Array.length_toList, Array.size_ofFn]
  obtain ⟨t,bits,sat⟩ := g.exactTrace
  rw [rows] at sat bits
  refine ⟨count,width,t,bits,fun out w => ?_⟩
  change evalCone d p out w = true ↔ (∀ i, i < cap → w i = t i) ∧ _
  rw [← sat w]
  have output (hw : Sat cap z.2 p w) (j : Nat) (hj : j < 256) :
      d.evalWire p w (d.outputs.getD j 0) =
        boolToInt (unpack ((f.model (decode p)).map BitVec.toNat) 32 j) := by
    have hy : j/32 < (f.model (decode p)).size := by omega
    have hx : j/32 < z.1.size := by rw [size]; exact hy
    have eq := (live _ hx hy (j%32) (by omega)).2 w hw
    have wire : d.outputs.getD j 0 = (z.1[j/32]?.getD (fun _ => 0)) (j%32) :=
      output_get key f j hj
    rw [wire,Array.getElem?_eq_getElem hx]
    simp only [Option.getD_some,unpack,Array.getElem?_map,Array.getElem?_eq_getElem hy,Option.map_some]
    exact eq
  simp only [evalCone,Bool.and_eq_true,decide_eq_true_eq,List.all_eq_true,
    List.mem_range,count,width]
  constructor
  · rintro ⟨⟨⟨_,hr⟩,ht⟩,ho⟩
    have hw : Sat cap z.2 p w := ⟨ht,hr⟩
    refine ⟨hw,fun j hj => ?_⟩
    have eq := (ho j hj).symm.trans (output hw j hj)
    exact (show ∀ a b, boolToInt a = boolToInt b → a = b by
      intro a b; cases a <;> cases b <;> decide) _ _ eq
  · rintro ⟨hw,ho⟩
    exact ⟨⟨⟨trivial,hw.2⟩,hw.1⟩,fun j hj => (output hw j hj).trans (by rw [ho j hj])⟩

theorem Route.atBit_val (r : Route X word) (y : X.V) (i : Nat) :
    (r.atBit i).vals y = (r.vals y).toNat.testBit i := by
  unfold atBit
  split
  · rfl
  · next h =>
    rw [BitVec.testBit_toNat,BitVec.getLsbD_of_ge _ _ (Nat.le_of_not_lt h)]
    rfl

theorem rotated (x : W) (k i : Nat) (hi : i < 32) :
    (x.rotateRight k).getLsbD i = x.getLsbD ((i+k)%32) := by
  rw [BitVec.getLsbD_rotateRight]
  split
  · congr 1; omega
  · rw [decide_eq_true hi,Bool.true_and]
    congr 1; omega

theorem rotateRight_zero (x : W) : x.rotateRight 0 = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  rw [rotated _ _ _ hi,Nat.add_zero,Nat.mod_eq_of_lt hi]

namespace Sha

def sigma (u v r : Nat) (shift : Bool) (x : W) : W :=
  x.rotateRight u ^^^ x.rotateRight v ^^^ (if shift then x >>> r else x.rotateRight r)

def ch (e f g : W) := (e &&& f) ^^^ ((~~~e) &&& g)
def maj (a b c : W) := (a &&& b) ||| (a &&& c) ||| (b &&& c)
def read (v : Array W) (i : Nat) := v[i]?.getD 0

def expand (i : Nat) (w : Array W) : Array W :=
  w.push (read w (i+8) + sigma 7 18 3 true (read w (i+9)) +
    read w (i+17) + sigma 17 19 10 true (read w (i+22)))

def round (i : Nat) (s : Array W × Array W) : Array W × Array W :=
  let v := read s.2
  let t := v 7 + sigma 6 11 25 false (v 4) + ch (v 4) (v 5) (v 6) +
    BitVec.ofNat 32 (rc[i]?.getD 0) + read s.1 (i+8)
  let u := sigma 2 13 22 false (v 0) + maj (v 0) (v 1) (v 2)
  (s.1, #[t+u,v 0,v 1,v 2,v 3+t,v 4,v 5,v 6])

def compress (input : Array W) : Array W :=
  let w := iterate expand input 48
  let v := (iterate round (w,input) 64).2
  Array.ofFn fun i : Fin 8 => read v i + read input i

def sigmaBlock (u v r : Nat) (shift : Bool) (x : Route X word) : Block 32 X word :=
  lanes (fun i =>
    let z := x.atBit (if shift then r+i else (i+r)%32)
    (adder.feed ((x.atBit ((i+u)%32)).three (x.atBit ((i+v)%32)) z)).map here.snd)
    (fun y => sigma u v r shift (x.vals y)) (by
      intro y i hi
      dsimp only [Block.map,Block.seq,Route.pure,Route.snd,here,Block.feed,adder,
        Route.three,Route.both,id]
      cases shift <;> simp only [sigma,Route.atBit_val,BitVec.testBit_toNat,
        BitVec.getLsbD_xor,rotated _ _ _ hi,BitVec.getLsbD_ushiftRight,↓reduceIte,Bool.false_eq_true])

def majority (a b c : Route X word) : Block 32 X word :=
  lanes (fun i => (adder.feed ((a.atBit i).three (b.atBit i) (c.atBit i))).map here.fst)
    (fun y => maj (a.vals y) (b.vals y) (c.vals y)) (by
      intro y i _
      simp only [Block.map,Block.seq,Route.pure,Route.fst,here,Block.feed,adder,
        Route.three,Route.both,id,maj,Route.atBit_val,BitVec.testBit_toNat,
        BitVec.getLsbD_or,BitVec.getLsbD_and])

private theorem choice_vote (e f g : Bool) :
    let vote := xor (xor e f) true
    ((f && g) || (f && vote) || (g && vote)) = xor (e && f) (!e && g) := by
  cases e <;> cases f <;> cases g <;> rfl

/-- Equal alternatives determine the majority. When they differ, the third
vote is XNOR(e,f), which selects f if e is set and g otherwise. -/
def choice (e f g : Route X word) : Block 64 X word :=
  lanes (fun i =>
    let eq := (adder.feed ((e.atBit i).three (f.atBit i) (Route.lit true))).map here.snd
    let fg := ((f.atBit i).both (g.atBit i)).pure
    ((fg.fork eq).seq (adder.feed (here.fst.fst.three here.fst.snd here.snd))).map here.fst)
    (fun y => ch (e.vals y) (f.vals y) (g.vals y)) (by
      intro y i hi
      dsimp only [Block.map,Block.seq,Block.fork,Route.pure,Route.fst,Route.snd,here,
        Block.feed,adder,Route.three,Route.both,Route.lit,id]
      simp only [ch,Route.atBit_val,BitVec.testBit_toNat,
        BitVec.getLsbD_xor,BitVec.getLsbD_and,BitVec.getLsbD_not,decide_eq_true hi,Bool.true_and]
      exact choice_vote _ _ _)

def schedule (i : Nat) : Block 97 regs regs :=
  let w := (here (X := regs)).reg
  let s := sigmaBlock 7 18 3 true (w (i+9))
  let t := sigmaBlock 17 19 10 true (w (i+22))
  let z := here (X := pair regs (pair word word))
  let terms := ((((z.fst.reg (i+8)).term.add z.snd.fst.term).add
    (z.fst.reg (i+17)).term).add z.snd.snd.term)
  let next := (s.fork t).keep.seq (terms.sum 33 (by decide) (by decide))
  next.keep.map (here.fst.push here.snd)

theorem schedule_model (i : Nat) (w : Array W) : (schedule i).model w = expand i w := by
  simp only [schedule,expand,read,Block.map,Block.keep,Block.seq,Block.fork,Route.pure,
    Route.push,Route.fst,Route.snd,here,Route.reg,id,Terms.sum,Terms.add,Route.term,
    BitVec.ofNat_add,BitVec.ofNat_toNat,BitVec.setWidth_eq]
  rfl

abbrev state := pair regs regs
abbrev pairW := pair word word

/-- Share the five terms of T1 across two sums. T1 need never be
decomposed on its own. Each branch fits in 35 bits including overflow. -/
def step (i : Nat) : Block 228 state state :=
  let v := (here (X := state)).snd.reg
  let s := (sigmaBlock 6 11 25 false (v 4)).fork (choice (v 4) (v 5) (v 6))
  let t := (sigmaBlock 2 13 22 false (v 0)).fork (majority (v 0) (v 1) (v 2))
  let z := here (X := pair state (pair pairW pairW))
  let k := Route.constant (X := pair state (pair pairW pairW)) (BitVec.ofNat 32 (rc[i]?.getD 0))
  let common := (((((z.fst.snd.reg 7).term.add z.snd.fst.fst.term).add
    z.snd.fst.snd.term).add k.term).add (z.fst.fst.reg (i+8)).term)
  let a := (common.add (z.snd.snd.fst.term.add z.snd.snd.snd.term)).sum 34 (by decide) (by decide)
  let e := ((z.fst.snd.reg 3).term.add common).sum 34 (by decide) (by decide)
  let next := (s.fork t).keep.seq (a.fork e)
  let y := here (X := pair state pairW)
  let r := y.fst.snd.reg
  let front := (((Route.nil.push y.snd.fst).push (r 0)).push (r 1)).push (r 2)
  let out := (((front.push y.snd.snd).push (r 4)).push (r 5)).push (r 6)
  next.keep.map (y.fst.fst.both out)

theorem step_model (i : Nat) (s : Array W × Array W) : (step i).model s = round i s := by
  simp only [step,round,read,Block.map,Block.keep,Block.seq,Block.fork,Route.pure,Route.both,
    Route.nil,Route.push,Route.fst,Route.snd,here,Route.reg,Route.constant,id,
    Terms.sum,Terms.add,Route.term,BitVec.ofNat_add,BitVec.ofNat_toNat,BitVec.setWidth_eq]
  rfl

def finish : Block 256 state regs :=
  let step (i : Nat) : Block 32 (pair state regs) (pair state regs) :=
    let z := here (X := pair state regs)
    (plus2 (z.fst.snd.reg i) (z.fst.fst.reg i)).keep.map
      (here.fst.fst.both (here.fst.snd.push here.snd))
  ((Block.loop step 8).feed (here.both Route.nil)).map here.snd

theorem finish_model (s : Array W × Array W) :
    finish.model s = Array.ofFn fun i : Fin 8 => read s.2 i + read s.1 i := by
  let f (i : Nat) (v : (Array W × Array W) × Array W) :=
    (v.1,v.2.push (read v.1.2 i + read v.1.1 i))
  have eq (k : Nat) : iterate f (s,#[]) k =
      (s,Array.ofFn fun i : Fin k => read s.2 i + read s.1 i) := by
    induction k with
    | zero => rw [Array.ofFn_zero]; rfl
    | succ k ih => rw [iterate_succ,ih,Array.ofFn_succ (n := k)]; rfl
  dsimp only [finish,Block.map,Block.seq,Block.keep,Block.feed,Block.loop,Route.pure,
    Route.both,Route.fst,Route.snd,Route.push,Route.nil,here,id,plus2,Block.withModel,Route.reg]
  exact congrArg Prod.snd (eq 8)

def body : Block 19504 regs regs :=
  let init := (Block.loop schedule 48).keep.map (here.snd.both here.fst)
  (init.seq (Block.loop step 64)).keep.seq (finish.feed (here.fst.both here.snd.snd))

theorem body_model (v : Array W) : body.model v = compress v := by
  have sc : (fun i => (schedule i).model) = expand := funext fun i => funext (schedule_model i)
  have st : (fun i => (step i).model) = round := funext fun i => funext (step_model i)
  dsimp only [body,Block.map,Block.keep,Block.seq,Block.feed,Block.loop,Route.pure,Route.both,Route.fst,
    Route.snd,here,id]
  rw [sc,st,finish_model]
  rfl

end Sha
end Spliff.Circuits.Compact

namespace Spliff.Circuits

def sha256CompactBody : Compact.Block 19504 Compact.regs Compact.regs :=
  Compact.Sha.body.withModel Compact.Sha.compress Compact.Sha.body_model

def sha256CompactCone := Compact.descriptor "sha256-compact" sha256CompactBody

/-- One compression, with the same arbitrary eight chaining words and
sixteen message words as the native descriptor. -/
def sha256CompactReference (p : Compact.Public) :=
  (Compact.Sha.compress (Compact.decode p)).map BitVec.toNat

theorem sha256Compact_certified (p : Compact.Public) :
    Compact.Certified sha256CompactCone p (sha256CompactReference p) := by
  apply Compact.certified "sha256-compact" sha256CompactBody
  exact Array.size_ofFn

theorem sha256Compact_size : sha256CompactCone.n = 20272 ∧
    sha256CompactCone.rows.length = 20272 :=
  ⟨rfl,(sha256Compact_certified (fun _ => false)).1⟩

set_option maxRecDepth 10000 in
set_option maxHeartbeats 2000000 in
theorem sha256Compact_abc :
    Compact.Certified sha256CompactCone (shaShape "abc").sample abc := by
  have eq : sha256CompactReference (shaShape "abc").sample = abc := by decide +kernel
  rw [← eq]
  exact sha256Compact_certified _

end Spliff.Circuits
